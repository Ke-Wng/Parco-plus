#include "gpu_compactor.h"
#include "gpu_compactor_internal.hpp"
#include "merge_and_dedup.hpp"
#include "gds_io.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>
#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/filling.hpp>
#include <cudf/groupby.hpp>
#include <cudf/interop.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/merge.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/device_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/error.hpp>
#include <kvikio/cufile/driver.hpp>

using namespace gpu_compactor::detail;
using namespace gpu_compactor::gds;

namespace {
uint64_t column_device_bytes(cudf::column_view const& column) {
  uint64_t bytes = column.nullable()
                       ? static_cast<uint64_t>(cudf::bitmask_allocation_size_bytes(column.size()))
                       : 0;
  if (cudf::is_fixed_width(column.type())) {
    bytes += static_cast<uint64_t>(column.size()) * cudf::size_of(column.type());
  }
  for (cudf::size_type i = 0; i < column.num_children(); ++i) {
    bytes += column_device_bytes(column.child(i));
  }
  return bytes;
}

class PeakMemoryResource final : public rmm::mr::device_memory_resource {
 public:
  explicit PeakMemoryResource(rmm::mr::device_memory_resource* upstream) : upstream_(upstream) {}

  [[nodiscard]] size_t peak_bytes() const { return peak_.load(); }
  [[nodiscard]] size_t current_bytes() const { return current_.load(); }
  [[nodiscard]] size_t failed_allocation_bytes() const { return failed_.load(); }
  [[nodiscard]] size_t failed_current_bytes() const { return failed_current_.load(); }

 private:
  void* do_allocate(std::size_t bytes, rmm::cuda_stream_view stream) override {
    try {
      auto* ptr = upstream_->allocate(stream, bytes);
      auto const current = current_.fetch_add(bytes) + bytes;
      auto peak = peak_.load();
      while (peak < current && !peak_.compare_exchange_weak(peak, current)) {}
      return ptr;
    } catch (...) {
      failed_.store(std::max(failed_.load(), bytes));
      failed_current_.store(current_.load());
      throw;
    }
  }

  void do_deallocate(void* ptr, std::size_t bytes, rmm::cuda_stream_view stream) noexcept override {
    upstream_->deallocate(stream, ptr, bytes);
    current_.fetch_sub(bytes);
  }

  bool do_is_equal(rmm::mr::device_memory_resource const& other) const noexcept override {
    return this == &other;
  }

  rmm::mr::device_memory_resource* upstream_;
  std::atomic<size_t> current_{0};
  std::atomic<size_t> peak_{0};
  std::atomic<size_t> failed_{0};
  std::atomic<size_t> failed_current_{0};
};

}  // namespace

struct PreparedSelection {
  GpuRowGroupRange range;
  uint8_t has_override_sequence;
  uint64_t override_sequence;
  std::unique_ptr<CachedParquetSource> source;
};

struct GpuPartitionReadState {
  bool merge_free = false;
  rmm::cuda_stream prefetch_stream{};
  std::vector<PreparedSelection> selections;
  std::shared_ptr<PartitionIoStats> io_stats = std::make_shared<PartitionIoStats>();
  GpuGdsContextState* context = nullptr;
  std::optional<std::string> pk_start;
  std::optional<std::string> pk_end;
  std::string time_column_name;
  int time_idx = -1;
  int pk_idx = -1;
  int seq_idx = -1;
  int op_idx = -1;
  std::vector<std::string> output_column_names;
  std::vector<std::optional<bool>> output_column_nullability;
};

struct GpuPartitionResultState {
  std::shared_ptr<StreamingWriteSession> write_session;
  std::unique_ptr<GpuTagInvertedResultState> tag_inverted;
  GpuCompactionResult result{};
  int64_t write_open_ms = 0;
  uint64_t partition_peak_memory_bytes = 0;
  uint64_t failed_allocation_bytes = 0;
  uint64_t physical_read_bytes = 0;
  uint64_t reused_read_bytes = 0;
  int64_t io_cache_misses = 0;
  uint64_t read_staging_peak_bytes = 0;
};

int gpu_gds_context_create(const GpuCompactionInput* inputs,
                           size_t num_inputs,
                           uint64_t read_slot_capacity,
                           uint64_t write_slot_capacity,
                           const GpuCompactionOptions* options,
                           GpuGdsContextHandle* out_handle,
                           char* err_buf,
                           size_t err_buf_len) {
  if (out_handle) { *out_handle = nullptr; }
  try {
    if (!inputs || num_inputs == 0 || !out_handle || !options) {
      throw std::runtime_error("invalid GDS context arguments");
    }
    if (read_slot_capacity < GDS_READ_SLAB_BYTES ||
        write_slot_capacity < GDS_WRITE_SLAB_BYTES + GDS_ALIGNMENT - 1) {
      throw std::runtime_error("GDS read/write slot capacity is too small");
    }
    auto const io_mode = options->io_mode;
    if (io_mode != static_cast<int32_t>(IoMode::Gds) &&
        io_mode != static_cast<int32_t>(IoMode::HostStaged)) {
      throw std::runtime_error("invalid GPU I/O mode");
    }
    auto const mode = static_cast<IoMode>(io_mode);
    if (mode == IoMode::Gds) {
      kvikio::DriverProperties properties;
      if (!properties.is_gds_available()) {
        throw std::runtime_error("GDS is unavailable on this host");
      }
    }

    auto context = std::make_unique<GpuGdsContextState>();
    context->io_mode = mode;
    context->prefetch = options->prefetch != 0;
    context->read_slab_pool = std::make_shared<GdsReadSlabPool>(read_slot_capacity, mode);
    context->write_drain_service =
        std::make_shared<GdsWriteDrainService>(write_slot_capacity, mode);
    context->pipeline_memory_resource = rmm::mr::get_current_device_resource();
    context->files.reserve(num_inputs);
    for (size_t input_idx = 0; input_idx < num_inputs; ++input_idx) {
      auto const& input = inputs[input_idx];
      GdsInputFile file;
      file.path = from_path(input.path_ptr, input.path_len);
      file.has_override_sequence = input.has_override_sequence;
      file.override_sequence = input.override_sequence;
      file.handle = std::make_unique<kvikio::FileHandle>(
          file.path, "r", kvikio::FileHandle::m644,
          mode == IoMode::Gds ? kvikio::CompatMode::OFF : kvikio::CompatMode::ON);
      if (mode == IoMode::Gds && file.handle->get_compat_mode_manager().is_compat_mode_preferred()) {
        throw std::runtime_error("strict GDS input handle entered compatibility mode");
      }
      context->files.push_back(std::move(file));
    }
    *out_handle = context.release();
    return 0;
  } catch (std::exception const& error) {
    write_error(err_buf, err_buf_len, error.what());
    return -1;
  }
}

void gpu_gds_context_destroy(GpuGdsContextHandle handle) {
  delete static_cast<GpuGdsContextState*>(handle);
}

int gpu_partition_read(GpuGdsContextHandle context_handle,
                       const GpuRowGroupRange* selections,
                       size_t num_selections,
                       const GpuInputByteRange* byte_ranges,
                       size_t num_byte_ranges,
                       const GpuPartitionKeyRange* key_range,
                       const GpuCompactionOptions* options,
                       GpuPartitionReadHandle* out_handle,
                       GpuCompactionProfile* profile,
                       char* err_buf,
                       size_t err_buf_len) {
  if (out_handle) { *out_handle = nullptr; }
  if (profile) { std::memset(profile, 0, sizeof(*profile)); }
  try {
    auto const started = std::chrono::steady_clock::now();
    auto* context = static_cast<GpuGdsContextState*>(context_handle);
    if (!context || !selections || num_selections == 0 || !byte_ranges ||
        num_byte_ranges == 0 || !options || !out_handle) {
      throw std::runtime_error("invalid partition read arguments");
    }
    auto state = std::make_unique<GpuPartitionReadState>();
    state->context = context;
    state->merge_free = key_range && key_range->merge_free != 0;
    state->selections.reserve(num_selections);
    state->time_column_name = from_path(
        reinterpret_cast<const char*>(options->time_index_column_name_ptr),
        options->time_index_column_name_len);
    state->output_column_names = split_lines(from_path(
        reinterpret_cast<const char*>(options->output_column_names_ptr),
        options->output_column_names_len));
    if (state->time_column_name.empty() || state->output_column_names.empty()) {
      throw std::runtime_error("partition read schema options are empty");
    }
    if (key_range && key_range->has_start != 0) {
      state->pk_start = std::string(reinterpret_cast<char const*>(key_range->start_ptr),
                                    key_range->start_len);
    }
    if (key_range && key_range->has_end != 0) {
      state->pk_end = std::string(reinterpret_cast<char const*>(key_range->end_ptr),
                                  key_range->end_len);
    }

    uint64_t physical_read_bytes = 0;
    uint64_t reused_read_bytes = 0;
    int64_t read_host_pread_us = 0;
    size_t prefetch_bytes = 0;
    for (size_t range_idx = 0; range_idx < num_byte_ranges; ++range_idx) {
      auto const& range = byte_ranges[range_idx];
      if (range.host_memory == 0 && context->prefetch) {
        if (range.length > std::numeric_limits<size_t>::max() - prefetch_bytes) {
          throw std::runtime_error("partition prefetch size overflow");
        }
        prefetch_bytes += range.length;
      }
    }
    std::shared_ptr<rmm::device_buffer> prefetch_buffer;
    try {
      prefetch_buffer = std::make_shared<rmm::device_buffer>(
          prefetch_bytes,
          state->prefetch_stream.view(),
          context->pipeline_memory_resource);
    } catch (rmm::out_of_memory const&) {
      if (profile) {
        // Read is recoverable only when this requested device buffer is the
        // allocation that failed. Other read and host allocation errors remain fatal.
        profile->failure_phase = 2;
        profile->failed_allocation_bytes = prefetch_bytes;
      }
      throw;
    }
    size_t prefetch_offset = 0;
    std::vector<std::vector<std::shared_ptr<PrefetchedReadRange>>> prefetched_by_file(
        context->files.size());
    for (size_t range_idx = 0; range_idx < num_byte_ranges; ++range_idx) {
      auto const& range = byte_ranges[range_idx];
      if (range.input_index >= context->files.size() || range.length == 0) {
        throw std::runtime_error("partition byte range is invalid");
      }
      auto& file = context->files[range.input_index];
      auto const file_size = file.handle->nbytes();
      if (range.offset > file_size || range.length > file_size - range.offset) {
        throw std::runtime_error("partition byte range exceeds input file");
      }
      if (range.host_memory != 0) {
        auto const cached = std::find_if(
            file.host_blocks.begin(), file.host_blocks.end(), [&](auto const& block) {
              return range.offset >= block.offset && range.length <= block.data->size() &&
                     range.offset - block.offset <= block.data->size() - range.length;
            });
        if (cached != file.host_blocks.end()) {
          reused_read_bytes += range.length;
        } else {
          auto buffer = std::make_shared<std::vector<uint8_t>>(range.length);
          auto const host_read_started = std::chrono::steady_clock::now();
          pread_exact(file.handle->fd(false), range.offset, buffer->data(), buffer->size());
          read_host_pread_us += std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now() - host_read_started)
                                    .count();
          file.host_blocks.push_back(HostRangeBlock{static_cast<size_t>(range.offset), buffer});
          physical_read_bytes += range.length;
        }
        continue;
      }

      if (!context->prefetch) { continue; }
      prefetched_by_file[range.input_index].push_back(
          context->read_slab_pool->prefetch(*file.handle,
                                            file_size,
                                            range.offset,
                                            range.length,
                                            prefetch_buffer,
                                            prefetch_offset,
                                            state->prefetch_stream.view(),
                                            state->io_stats));
      prefetch_offset += range.length;
    }

    std::set<size_t> selected_inputs;
    for (size_t selection_idx = 0; selection_idx < num_selections; ++selection_idx) {
      auto const& selection = selections[selection_idx];
      if (selection.input_index >= context->files.size()) {
        throw std::runtime_error("partition input index out of range");
      }
      selected_inputs.insert(selection.input_index);
    }
    for (auto input_idx : selected_inputs) {
      ensure_parquet_host_metadata(
          context->files[input_idx], physical_read_bytes, read_host_pread_us);
    }
    for (size_t selection_idx = 0; selection_idx < num_selections; ++selection_idx) {
      auto const& selection = selections[selection_idx];
      auto& file = context->files[selection.input_index];
      PreparedSelection prepared;
      prepared.range = selection;
      prepared.has_override_sequence = file.has_override_sequence;
      prepared.override_sequence = file.override_sequence;
      prepared.source = std::make_unique<CachedParquetSource>(
          file.handle->nbytes(),
          file.handle.get(),
          file.host_blocks,
          prefetched_by_file[selection.input_index],
          state->io_stats,
          context->read_slab_pool);
      state->selections.push_back(std::move(prepared));
    }
    state->io_stats->physical_read_bytes.fetch_add(physical_read_bytes);
    state->io_stats->reused_read_bytes.fetch_add(reused_read_bytes);
    state->io_stats->host_read_bytes.fetch_add(physical_read_bytes);
    state->io_stats->host_reused_read_bytes.store(reused_read_bytes);
    if (profile) {
      std::memset(profile, 0, sizeof(*profile));
      profile->read_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - started)
                             .count();
      profile->physical_read_bytes = state->io_stats->physical_read_bytes.load();
      profile->reused_read_bytes = state->io_stats->reused_read_bytes.load();
      profile->read_host_pread_ms = read_host_pread_us / 1000;
      profile->gds_read = context->io_mode == IoMode::Gds;
      profile->read_staging_peak_bytes = context->read_slab_pool->staging_peak();
      profile->host_read_bytes = physical_read_bytes;
      profile->host_reused_read_bytes = reused_read_bytes;
      profile->gds_read_bytes = state->io_stats->gds_read_bytes.load();
      profile->host_staged_read_bytes = state->io_stats->host_staged_read_bytes.load();
      profile->read_gds_service_us = state->io_stats->gds_service_us.load();
      profile->read_pool_wait_us = state->io_stats->read_pool_wait_us.load();
      profile->read_physical_chunk_count =
          state->io_stats->read_physical_chunk_count.load();
      profile->prefetch_gds_service_us =
          state->io_stats->prefetch_gds_service_us.load();
      profile->demand_gds_service_us = state->io_stats->demand_gds_service_us.load();
      profile->prefetch_pool_wait_us = state->io_stats->prefetch_pool_wait_us.load();
      profile->prefetch_bytes = state->io_stats->prefetch_bytes.load();
      profile->read_pool_capacity_bytes = context->read_slab_pool->capacity();
      profile->total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - started)
                              .count();
      profile->other_ms = profile->total_ms - profile->read_ms;
    }
    *out_handle = state.release();
    return 0;
  } catch (std::exception const& error) {
    write_error(err_buf, err_buf_len, error.what());
    return -1;
  }
}

int gpu_partition_compute(GpuPartitionReadHandle read_handle,
                          const GpuCompactionOutput* output,
                          const GpuCompactionOptions* options,
                          GpuPartitionResultHandle* out_handle,
                          GpuCompactionProfile* profile,
                          char* err_buf,
                          size_t err_buf_len) {
  if (out_handle) { *out_handle = nullptr; }
  auto read_state = std::unique_ptr<GpuPartitionReadState>(
      static_cast<GpuPartitionReadState*>(read_handle));
  std::unique_ptr<PeakMemoryResource> memory_resource;
  int32_t failure_phase = 0;
  try {
    auto const started = std::chrono::steady_clock::now();
    if (!read_state || !output || !options || !out_handle) {
      throw std::runtime_error("invalid partition compute arguments");
    }
    memory_resource =
        std::make_unique<PeakMemoryResource>(read_state->context->pipeline_memory_resource);
    CurrentMemoryResourceGuard memory_guard(memory_resource.get());
    std::vector<std::unique_ptr<cudf::table>> tables;
    tables.reserve(read_state->selections.size());
    auto const input_materialize_started = std::chrono::steady_clock::now();
    for (size_t selection_idx = 0; selection_idx < read_state->selections.size(); ++selection_idx) {
      auto& selection = read_state->selections[selection_idx];
      CUDF_EXPECTS(
          selection.range.row_offset <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
          "partition row offset exceeds int64 range");
      CUDF_EXPECTS(
          selection.range.num_rows <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
          "partition row count exceeds int64 range");
      auto reader_options =
          cudf::io::parquet_reader_options::builder(cudf::io::source_info{selection.source.get()})
              .use_arrow_schema(true)
              .skip_rows(static_cast<int64_t>(selection.range.row_offset))
              .num_rows(static_cast<int64_t>(selection.range.num_rows))
              .build();
      auto table_with_metadata = cudf::io::read_parquet(reader_options);
      auto table = std::move(table_with_metadata.tbl);
      auto const& metadata = table_with_metadata.metadata;
      if (selection_idx == 0) {
        read_state->time_idx = find_top_level_column_idx(metadata, read_state->time_column_name);
        read_state->pk_idx = find_top_level_column_idx(metadata, "__primary_key");
        read_state->seq_idx = find_top_level_column_idx(metadata, "__sequence");
        read_state->op_idx = find_top_level_column_idx(metadata, "__op_type");
        if (read_state->time_idx < 0 || read_state->pk_idx < 0 ||
            read_state->seq_idx < 0 || read_state->op_idx < 0) {
          throw std::runtime_error("failed to resolve partition compaction columns");
        }
        if (metadata.schema_info.size() != read_state->output_column_names.size()) {
          throw std::runtime_error("partition input/output schema column count mismatch");
        }
        for (auto const& column_info : metadata.schema_info) {
          read_state->output_column_nullability.push_back(column_info.is_nullable);
        }
      }
      if (selection.has_override_sequence != 0 && table->num_rows() > 0) {
        auto const seq_column = table->view().column(read_state->seq_idx);
        auto min_scalar = cudf::reduce(
            seq_column, *cudf::make_min_aggregation<cudf::reduce_aggregation>(), seq_column.type());
        auto max_scalar = cudf::reduce(
            seq_column, *cudf::make_max_aggregation<cudf::reduce_aggregation>(), seq_column.type());
        auto const min_value =
            dynamic_cast<cudf::scalar_type_t<uint64_t>*>(min_scalar.get())->value();
        auto const max_value =
            dynamic_cast<cudf::scalar_type_t<uint64_t>*>(max_scalar.get())->value();
        if (min_value == 0 && max_value == 0) {
          auto sequence_scalar = make_u64_scalar(seq_column.type(), selection.override_sequence);
          auto columns = table->release();
          columns[read_state->seq_idx] =
              cudf::make_column_from_scalar(*sequence_scalar, seq_column.size());
          table = std::make_unique<cudf::table>(std::move(columns));
        }
      }
      auto time_filtered = apply_time_range(table->view(), read_state->time_idx, options);
      GpuPartitionKeyRange key_range{};
      if (read_state->pk_start) {
        key_range.start_ptr = reinterpret_cast<uint8_t const*>(read_state->pk_start->data());
        key_range.start_len = read_state->pk_start->size();
        key_range.has_start = 1;
      }
      if (read_state->pk_end) {
        key_range.end_ptr = reinterpret_cast<uint8_t const*>(read_state->pk_end->data());
        key_range.end_len = read_state->pk_end->size();
        key_range.has_end = 1;
      }
      tables.push_back(apply_pk_range(
          time_filtered->view(), read_state->pk_idx, &key_range));
    }
    cudf::get_default_stream().synchronize();
    auto const input_materialize_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - input_materialize_started)
            .count();
    std::vector<cudf::table_view> views;
    views.reserve(tables.size());
    for (auto const& table : tables) { views.push_back(table->view()); }

    gpu_compactor::merge_and_dedup_profile merge_profile{};
    auto merge_result = gpu_compactor::merge_and_dedup_compaction_tables(
        views,
        read_state->pk_idx,
        read_state->time_idx,
        read_state->seq_idx,
        read_state->op_idx,
        to_merge_backend(options->merge_backend),
        &merge_profile,
        options->tag_index_mode == 1,
        read_state->merge_free);
    // The merged table and retained PK mapping own their buffers. Release
    // decoded inputs before output filtering and Parquet encoding allocate more.
    views.clear();
    tables.clear();
    auto compacted = std::move(merge_result.table);
    if (options->filter_deleted != 0) {
      auto delete_scalar = make_u8_scalar(
          compacted->view().column(read_state->op_idx).type(), options->delete_op_type);
      auto keep_mask = cudf::binary_operation(
          compacted->view().column(read_state->op_idx),
          *delete_scalar,
          cudf::binary_operator::NOT_EQUAL,
          cudf::data_type{cudf::type_id::BOOL8});
      compacted = cudf::apply_boolean_mask(compacted->view(), keep_mask->view());
      if (merge_result.output_global_pk_ids) {
        auto filtered_ids = cudf::apply_boolean_mask(
            cudf::table_view{{merge_result.output_global_pk_ids->view()}}, keep_mask->view());
        auto columns = filtered_ids->release();
        merge_result.output_global_pk_ids = std::move(columns.front());
      }
    }

    auto result_state = std::make_unique<GpuPartitionResultState>();
    int64_t encode_ms = 0;
    int64_t index_build_ms = 0;
    uint64_t index_peak_memory_bytes = 0;
    uint64_t index_phase_peak_memory_bytes = 0;
    uint64_t index_shared_retained_bytes = 0;
    uint64_t merge_peak_memory_bytes = memory_resource->peak_bytes();
    auto const table = compacted->view();
    if (table.num_rows() > 0) {
      result_state->result.num_rows = static_cast<uint64_t>(table.num_rows());
      auto const row_group_size = std::max<uint64_t>(1, options->row_group_size);
      result_state->result.num_row_groups =
          (result_state->result.num_rows + row_group_size - 1) / row_group_size;
      result_state->result.num_series = count_series(table, read_state->pk_idx);
      auto const time_column = table.column(read_state->time_idx);
      auto [min_scalar, max_scalar] = compute_minmax(time_column);
      result_state->result.min_ts = scalar_time_to_i64(*min_scalar, time_column.type());
      result_state->result.max_ts = scalar_time_to_i64(*max_scalar, time_column.type());
      result_state->result.ts_unit = is_timestamp_type(time_column.type())
                                          ? time_unit_from_type(time_column.type())
                                          : options->output_time_range_unit;

      auto output_metadata = cudf::io::table_input_metadata{table};
      if (output_metadata.column_metadata.size() != read_state->output_column_names.size()) {
        throw std::runtime_error("partition output schema column count mismatch");
      }
      for (size_t column_idx = 0; column_idx < output_metadata.column_metadata.size(); ++column_idx) {
        output_metadata.column_metadata[column_idx].set_name(
            read_state->output_column_names[column_idx]);
        if (read_state->output_column_nullability[column_idx].has_value()) {
          output_metadata.column_metadata[column_idx].set_nullability(
              *read_state->output_column_nullability[column_idx]);
        }
        if (static_cast<int>(column_idx) == read_state->pk_idx) {
          output_metadata.column_metadata[column_idx].set_output_as_binary(true);
        }
      }
      std::vector<std::map<std::string, std::string>> key_value_metadata;
      if (options->metadata_json_ptr && options->metadata_json_len > 0) {
        key_value_metadata.push_back({{
            "greptime:metadata",
            std::string(reinterpret_cast<const char*>(options->metadata_json_ptr),
                        options->metadata_json_len)}});
      }
      auto const output_path = from_path(output->parquet_path_ptr, output->parquet_path_len);
      auto const open_started = std::chrono::steady_clock::now();
      auto const write_stream = cudf::get_default_stream();
      auto write_session = std::make_shared<StreamingWriteSession>(
          output_path,
          read_state->context->write_drain_service,
          write_stream, options->write_coalescing != 0);
      result_state->write_open_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                        std::chrono::steady_clock::now() - open_started)
                                        .count();
      StreamingParquetSink sink(write_session);
      auto builder = cudf::io::parquet_writer_options::builder(
                         cudf::io::sink_info{&sink}, table)
                         .row_group_size_rows(static_cast<cudf::size_type>(options->row_group_size))
                         .utc_timestamps(false)
                         .metadata(output_metadata);
      auto write_options = !key_value_metadata.empty()
                               ? builder.key_value_metadata(key_value_metadata)
                               : builder;
      auto const encode_started = std::chrono::steady_clock::now();
      cudf::io::write_parquet(write_options, write_stream);
      write_session->seal();
      write_stream.synchronize();
      result_state->result.parquet_file_size = sink.bytes_written();
      result_state->write_session = std::move(write_session);
      encode_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - encode_started)
                      .count();

      merge_peak_memory_bytes = memory_resource->peak_bytes();

      if (options->tag_index_mode != 0) {
        failure_phase = 1;
        auto const index_started = std::chrono::steady_clock::now();
        auto tag_inverted = std::make_unique<GpuTagInvertedResultState>();
        std::optional<cudf::column_view> retained_pk_keys, retained_pk_ids;
        if (options->tag_index_mode == 1) {
          if (!merge_result.global_pk_keys || !merge_result.output_global_pk_ids) {
            throw std::runtime_error("fused index requires the compaction primary-key mapping");
          }
          retained_pk_keys = merge_result.global_pk_keys->view();
          retained_pk_ids = merge_result.output_global_pk_ids->view();
          index_shared_retained_bytes =
              column_device_bytes(*retained_pk_keys) + column_device_bytes(*retained_pk_ids);
        }
        auto const index_phase_base_bytes = memory_resource->current_bytes();
        PeakMemoryResource index_memory_resource(memory_resource.get());
        {
          CurrentMemoryResourceGuard index_memory_guard(&index_memory_resource);
          build_tag_inverted_grouped(table,
                                     read_state->pk_idx,
                                     retained_pk_keys ? &*retained_pk_keys : nullptr,
                                     retained_pk_ids ? &*retained_pk_ids : nullptr,
                                     options->tag_index_mode == 2,
                                     options->tag_index_segment_row_count,
                                     options->dense_pk_column_ids,
                                     options->dense_pk_indexed_mask,
                                     options->dense_pk_num_fields,
                                     *tag_inverted,
                                     write_stream,
                                     cudf::get_current_device_resource_ref());
        }
        index_peak_memory_bytes = index_memory_resource.peak_bytes();
        index_phase_peak_memory_bytes = index_phase_base_bytes + index_peak_memory_bytes;
        result_state->tag_inverted = std::move(tag_inverted);
        index_build_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - index_started)
                             .count();
      }
    }
    if (profile) {
      std::memset(profile, 0, sizeof(*profile));
      profile->input_materialize_ms = input_materialize_ms;
      profile->encode_ms = encode_ms;
      profile->index_build_ms = index_build_ms;
      profile->index_peak_memory_bytes = index_peak_memory_bytes;
      profile->index_phase_peak_memory_bytes = index_phase_peak_memory_bytes;
      profile->index_shared_retained_bytes = index_shared_retained_bytes;
      profile->merge_peak_memory_bytes = merge_peak_memory_bytes;
      profile->execution_path = merge_profile.execution_path;
      profile->dict_ms = merge_profile.dict_ms;
      profile->sort_ms = merge_profile.sort_ms;
      profile->dedup_ms = merge_profile.dedup_ms;
      profile->materialize_ms = merge_profile.materialize_ms;
      profile->bucket_count = merge_profile.bucket_count;
      profile->physical_read_bytes = read_state->io_stats->physical_read_bytes.load();
      profile->reused_read_bytes = read_state->io_stats->reused_read_bytes.load();
      profile->io_cache_misses = read_state->io_stats->cache_misses.load();
      profile->gds_read = read_state->context->io_mode == IoMode::Gds;
      profile->partition_peak_memory_bytes = memory_resource->peak_bytes();
      profile->failed_allocation_bytes = memory_resource->failed_allocation_bytes();
      profile->failed_current_memory_bytes = memory_resource->failed_current_bytes();
      profile->read_staging_peak_bytes = read_state->context->read_slab_pool->staging_peak();
      profile->gds_read_bytes = read_state->io_stats->gds_read_bytes.load();
      profile->host_staged_read_bytes = read_state->io_stats->host_staged_read_bytes.load();
      profile->host_read_bytes = read_state->io_stats->host_read_bytes.load();
      profile->host_reused_read_bytes =
          read_state->io_stats->host_reused_read_bytes.load();
      profile->device_reused_read_bytes =
          read_state->io_stats->device_reused_read_bytes.load();
      profile->read_gds_service_us = read_state->io_stats->gds_service_us.load();
      profile->read_request_elapsed_us =
          read_state->io_stats->read_request_elapsed_us.load();
      profile->read_event_wait_us = read_state->io_stats->read_event_wait_us.load();
      profile->read_pool_wait_us = read_state->io_stats->read_pool_wait_us.load();
      profile->read_logical_request_count =
          read_state->io_stats->read_logical_request_count.load();
      profile->read_physical_chunk_count =
          read_state->io_stats->read_physical_chunk_count.load();
      profile->read_d2d_bytes = read_state->io_stats->read_d2d_bytes.load();
      profile->read_pool_capacity_bytes = read_state->context->read_slab_pool->capacity();
      profile->prefetch_gds_service_us =
          read_state->io_stats->prefetch_gds_service_us.load();
      profile->demand_gds_service_us =
          read_state->io_stats->demand_gds_service_us.load();
      profile->prefetch_pool_wait_us =
          read_state->io_stats->prefetch_pool_wait_us.load();
      profile->prefetch_bytes = read_state->io_stats->prefetch_bytes.load();
      profile->prefetch_hit_bytes = read_state->io_stats->prefetch_hit_bytes.load();
      profile->prefetch_miss_bytes = read_state->io_stats->prefetch_miss_bytes.load();
      profile->prefetch_hit_requests =
          read_state->io_stats->prefetch_hit_requests.load();
      profile->prefetch_miss_requests =
          read_state->io_stats->prefetch_miss_requests.load();
      profile->write_staging_peak_bytes =
          result_state->write_session ? result_state->write_session->staging_peak() : 0;
      profile->total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - started)
                              .count();
      profile->other_ms = profile->total_ms - profile->input_materialize_ms -
                          profile->dict_ms - profile->sort_ms - profile->dedup_ms -
                          profile->materialize_ms - profile->encode_ms -
                          profile->index_build_ms;
    }
    result_state->partition_peak_memory_bytes = memory_resource->peak_bytes();
    result_state->failed_allocation_bytes = memory_resource->failed_allocation_bytes();
    result_state->physical_read_bytes = read_state->io_stats->physical_read_bytes.load();
    result_state->reused_read_bytes = read_state->io_stats->reused_read_bytes.load();
    result_state->io_cache_misses = read_state->io_stats->cache_misses.load();
    result_state->read_staging_peak_bytes =
        read_state->context->read_slab_pool->staging_peak();
    *out_handle = result_state.release();
    return 0;
  } catch (std::exception const& error) {
    if (profile && memory_resource) {
      profile->partition_peak_memory_bytes = memory_resource->peak_bytes();
      profile->failed_allocation_bytes = memory_resource->failed_allocation_bytes();
      profile->failed_current_memory_bytes = memory_resource->failed_current_bytes();
      profile->failure_phase = failure_phase;
    }
    write_error(err_buf, err_buf_len, error.what());
    return -1;
  }
}

int gpu_partition_result_snapshot(GpuPartitionResultHandle result_handle,
                                  GpuCompactionResult* result,
                                  char* err_buf,
                                  size_t err_buf_len) {
  try {
    auto* state = static_cast<GpuPartitionResultState*>(result_handle);
    if (!state || !result) {
      throw std::runtime_error("invalid partition result snapshot arguments");
    }
    *result = state->result;
    return 0;
  } catch (std::exception const& error) {
    write_error(err_buf, err_buf_len, error.what());
    return -1;
  }
}

int gpu_partition_take_tag_inverted(GpuPartitionResultHandle result_handle,
                                    GpuTagInvertedResult* out_tag_result,
                                    char* err_buf,
                                    size_t err_buf_len) {
  if (out_tag_result) { *out_tag_result = nullptr; }
  try {
    auto* state = static_cast<GpuPartitionResultState*>(result_handle);
    if (!state || !out_tag_result) {
      throw std::runtime_error("invalid partition tag index arguments");
    }
    *out_tag_result = state->tag_inverted.release();
    return 0;
  } catch (std::exception const& error) {
    write_error(err_buf, err_buf_len, error.what());
    return -1;
  }
}

int gpu_partition_write(GpuPartitionResultHandle result_handle,
                        const GpuCompactionOptions* options,
                        GpuCompactionResult* result,
                        GpuCompactionProfile* profile,
                        size_t* output_written,
                        char* err_buf,
                        size_t err_buf_len) {
  try {
    auto const started = std::chrono::steady_clock::now();
    if (profile) { std::memset(profile, 0, sizeof(*profile)); }
    auto* state = static_cast<GpuPartitionResultState*>(result_handle);
    if (!state || !options || !result || !output_written) {
      throw std::runtime_error("invalid partition write arguments");
    }
    *output_written = 0;
    std::memset(result, 0, sizeof(*result));
    if (!state->write_session) {
      *result = state->result;
      return 0;
    }
    auto const write_started = std::chrono::steady_clock::now();
    state->write_session->finish();
    auto const fsync_started = std::chrono::steady_clock::now();
    state->write_session->fsync_output();
    auto const write_fsync_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - fsync_started)
                                    .count();
    auto const write_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - write_started)
                              .count();

    *result = state->result;
    *output_written = 1;
    if (profile) {
      profile->write_ms = write_ms;
      profile->write_open_ms = state->write_open_ms;
      profile->write_wait_ms = state->write_session->wait_us() / 1000;
      profile->write_fsync_ms = write_fsync_ms;
      profile->device_write_bytes = state->write_session->device_bytes();
      profile->host_write_bytes = state->write_session->host_bytes();
      profile->partition_peak_memory_bytes = state->partition_peak_memory_bytes;
      profile->failed_allocation_bytes = state->failed_allocation_bytes;
      profile->physical_read_bytes = state->physical_read_bytes;
      profile->reused_read_bytes = state->reused_read_bytes;
      profile->io_cache_misses = state->io_cache_misses;
      profile->read_staging_peak_bytes = state->read_staging_peak_bytes;
      profile->write_staging_peak_bytes = state->write_session->staging_peak();
      profile->write_fragment_count = state->write_session->fragment_count();
      profile->write_device_fragment_count = state->write_session->device_fragment_count();
      profile->write_host_fragment_count = state->write_session->host_fragment_count();
      profile->write_slab_count = state->write_session->slab_count();
      profile->write_slab_payload_bytes = state->write_session->slab_payload_bytes();
      profile->write_slab_physical_bytes = state->write_session->slab_physical_bytes();
      profile->write_pool_wait_us = state->write_session->pool_wait_us();
      profile->write_event_wait_us = state->write_session->event_wait_us();
      profile->write_gds_queue_us = state->write_session->uses_gds() ? state->write_session->queue_wait_us() : 0;
      profile->write_gds_service_us = state->write_session->uses_gds() ? state->write_session->service_us() : 0;
      profile->write_outstanding_peak_bytes =
          state->write_session->outstanding_peak_bytes();
      profile->write_pool_capacity_bytes = state->write_session->pool_capacity();
      profile->gds_write = state->write_session->uses_gds();
      profile->host_staged_write_bytes = profile->gds_write ? 0 : state->write_session->slab_physical_bytes();
      profile->total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - started)
                              .count();
      profile->other_ms = profile->total_ms - profile->write_ms;
    }
    return 0;
  } catch (std::exception const& error) {
    write_error(err_buf, err_buf_len, error.what());
    return -1;
  }
}

void gpu_partition_read_destroy(GpuPartitionReadHandle handle) {
  delete static_cast<GpuPartitionReadState*>(handle);
}

void gpu_partition_result_destroy(GpuPartitionResultHandle handle) {
  delete static_cast<GpuPartitionResultState*>(handle);
}
