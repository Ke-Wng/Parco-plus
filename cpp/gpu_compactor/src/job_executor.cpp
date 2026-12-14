#include "gpu_compactor.h"
#include "gpu_compactor_internal.hpp"
#include "merge_and_dedup.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <tuple>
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
#include <cudf/utilities/bit.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/device_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include "decode_memcomparable.cuh"
#include "fused_postings_builder.cuh"

#include <arrow/c/abi.h>
#include <arrow/c/bridge.h>
#include <arrow/io/memory.h>
#include <arrow/ipc/writer.h>
#include <arrow/record_batch.h>
#include <arrow/buffer.h>

using namespace gpu_compactor::detail;

// --- Job-based async pipeline ---

struct GpuComputeHandleState;

struct GpuCompactionJobState {
  GpuCompactionOptions options;
  // Owned buffer for metadata_json, keeping it alive for the job lifetime.
  // options.metadata_json_ptr points to this buffer after gpu_job_create.
  std::string metadata_json_owned;
  std::vector<std::unique_ptr<cudf::table>> input_tables;
  std::vector<cudf::io::table_metadata> input_metadata;
  int time_idx = -1;
  int pk_idx = -1;
  int seq_idx = -1;
  int op_idx = -1;
  std::vector<std::string> output_column_names;
  std::vector<std::optional<bool>> output_column_nullability;
  // Indexed by original segment index to preserve order.
  std::vector<std::unique_ptr<cudf::table>> segment_results;
  // Keep filtered input tables alive for each segment until write/export completes.
  // Some custom-merge outputs may still reference buffers derived from these tables.
  std::vector<std::vector<std::unique_ptr<cudf::table>>> segment_temp_tables;
  std::vector<GpuComputeHandleState*> active_computes;
  std::mutex mutex;
};

using gpu_compactor::detail::GpuTagInvertedResultState;

// Build filtered table views from raw input tables using row_group selections.
// Groups selections by input_index, slices each file's raw table, concatenates
// slices per file, and applies the job-level time_range filter.
// Returns both the views and the temporary tables that own the data.
struct FilteredViews {
  std::vector<cudf::table_view> views;
  std::vector<std::unique_ptr<cudf::table>> temp_tables;
};

static FilteredViews build_filtered_views(GpuCompactionJobState* state,
                                          const GpuRowGroupRange* selections,
                                          size_t num_selections) {
  // Group selections by input_index.
  std::map<size_t, std::vector<std::pair<cudf::size_type, cudf::size_type>>> grouped;
  for (size_t i = 0; i < num_selections; ++i) {
    size_t idx = selections[i].input_index;
    if (idx >= state->input_tables.size()) {
      throw std::runtime_error("selection input_index out of range");
    }
    cudf::size_type start = static_cast<cudf::size_type>(selections[i].row_offset);
    cudf::size_type end = start + static_cast<cudf::size_type>(selections[i].num_rows);
    cudf::size_type num_rows = state->input_tables[idx]->num_rows();
    start = std::min(start, num_rows);
    end = std::min(end, num_rows);
    if (start < end) {
      grouped[idx].push_back({start, end});
    }
  }

  FilteredViews result;
  for (auto& [idx, ranges] : grouped) {
    // Slice the raw table for each range.
    std::vector<cudf::table_view> slices;
    for (auto& [start, end] : ranges) {
      auto sliced = cudf::slice(state->input_tables[idx]->view(), {start, end});
      slices.push_back(sliced[0]);
    }

    // Concatenate slices for this file.
    std::unique_ptr<cudf::table> concatenated;
    if (slices.empty()) {
      concatenated = std::make_unique<cudf::table>(std::vector<std::unique_ptr<cudf::column>>{});
    } else if (slices.size() == 1) {
      concatenated = std::make_unique<cudf::table>(slices[0]);
    } else {
      concatenated = cudf::concatenate(slices);
    }

    // Apply time range filter.
    auto filtered = apply_time_range(concatenated->view(), state->time_idx, &state->options);

    result.temp_tables.push_back(std::move(filtered));
    result.views.push_back(result.temp_tables.back()->view());
  }

  return result;
}

struct GpuComputeHandleState {
  GpuCompactionJobState* job_state = nullptr;
  std::thread thread;
  std::unique_ptr<cudf::table> result;
  size_t segment_index = 0;
  GpuCompactionResult result_info{};
  GpuCompactionProfile profile{};
  std::exception_ptr exception;
  // Temporary filtered tables that the views in the compute thread reference.
  std::vector<std::unique_ptr<cudf::table>> temp_tables;
};

// Arrow C stream helpers for single-batch export.
struct ArrowStreamCtx {
  ArrowSchema schema{};
  ArrowDeviceArray device_array{};
  bool released = false;
};

static int stream_get_schema(ArrowArrayStream* stream, ArrowSchema* schema) {
  auto* ctx = static_cast<ArrowStreamCtx*>(stream->private_data);
  *schema = ctx->schema;
  ctx->schema.release = nullptr;
  return 0;
}

static int stream_get_next(ArrowArrayStream* stream, ArrowArray* array) {
  auto* ctx = static_cast<ArrowStreamCtx*>(stream->private_data);
  if (ctx->released) {
    array->release = nullptr;
    return 0;
  }
  *array = ctx->device_array.array;
  ctx->device_array.array.release = nullptr;
  ctx->released = true;
  return 0;
}

static const char* stream_get_last_error(ArrowArrayStream* stream) {
  (void)stream;
  return nullptr;
}

static void stream_release(ArrowArrayStream* stream) {
  if (stream->release) {
    auto* ctx = static_cast<ArrowStreamCtx*>(stream->private_data);
    if (ctx->schema.release) {
      ctx->schema.release(&ctx->schema);
    }
    if (ctx->device_array.array.release) {
      ctx->device_array.array.release(&ctx->device_array.array);
    }
    delete ctx;
    stream->release = nullptr;
  }
}

static std::unique_ptr<cudf::column> make_u32_column_from_host(std::vector<uint32_t> const& values,
                                                               rmm::cuda_stream_view stream,
                                                               rmm::device_async_resource_ref mr) {
  auto column = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::UINT32}, values.size(), cudf::mask_state::UNALLOCATED, stream, mr);
  if (!values.empty()) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(column->mutable_view().data<uint32_t>(),
                                  values.data(),
                                  values.size() * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice,
                                  stream.value()));
  }
  return column;
}

static std::unique_ptr<cudf::column> make_i32_column_from_host(std::vector<int32_t> const& values,
                                                               rmm::cuda_stream_view stream,
                                                               rmm::device_async_resource_ref mr) {
  auto column = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT32}, values.size(), cudf::mask_state::UNALLOCATED, stream, mr);
  if (!values.empty()) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(column->mutable_view().data<int32_t>(),
                                  values.data(),
                                  values.size() * sizeof(int32_t),
                                  cudaMemcpyHostToDevice,
                                  stream.value()));
  }
  return column;
}

static std::unique_ptr<cudf::column> make_strings_column_from_host(
    std::vector<std::optional<std::string>> const& values,
    rmm::cuda_stream_view stream,
    rmm::device_async_resource_ref mr) {
  std::vector<int32_t> offsets;
  offsets.reserve(values.size() + 1);
  offsets.push_back(0);

  std::vector<char> chars;
  chars.reserve(values.size() * 8);

  size_t null_count = 0;
  auto bitmask_words = cudf::num_bitmask_words(static_cast<cudf::size_type>(values.size()));
  std::vector<cudf::bitmask_type> host_mask(bitmask_words, 0);

  for (size_t i = 0; i < values.size(); ++i) {
    if (values[i].has_value()) {
      auto const& value = values[i].value();
      chars.insert(chars.end(), value.begin(), value.end());
      host_mask[cudf::word_index(i)] |= (cudf::bitmask_type{1} << cudf::intra_word_index(i));
    } else {
      ++null_count;
    }
    offsets.push_back(static_cast<int32_t>(chars.size()));
  }

  auto offsets_column = make_i32_column_from_host(offsets, stream, mr);
  rmm::device_buffer chars_buffer(chars.size(), stream, mr);
  if (!chars.empty()) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(chars_buffer.data(),
                                  chars.data(),
                                  chars.size(),
                                  cudaMemcpyHostToDevice,
                                  stream.value()));
  }

  rmm::device_buffer null_mask;
  if (null_count > 0) {
    null_mask = rmm::device_buffer(
        cudf::bitmask_allocation_size_bytes(static_cast<cudf::size_type>(values.size())), stream, mr);
    CUDF_CUDA_TRY(cudaMemcpyAsync(null_mask.data(),
                                  host_mask.data(),
                                  host_mask.size() * sizeof(cudf::bitmask_type),
                                  cudaMemcpyHostToDevice,
                                  stream.value()));
  }

  return cudf::make_strings_column(static_cast<cudf::size_type>(values.size()),
                                   std::move(offsets_column),
                                   std::move(chars_buffer),
                                   static_cast<cudf::size_type>(null_count),
                                   std::move(null_mask));
}

static std::vector<std::optional<std::string>> extract_host_nullable_binary_like_strings(
    cudf::column_view const& col,
    rmm::cuda_stream_view stream,
    rmm::device_async_resource_ref mr) {
  // Workaround for cuDF 26.02 read_parquet producing malformed STRING columns
  // where num_children==1 but chars data lives in parent.head().
  if (col.type().id() == cudf::type_id::STRING && col.num_children() == 1) {
    auto const offsets_view = col.child(0);
    if (offsets_view.type().id() != cudf::type_id::INT32) {
      throw std::runtime_error("malformed STRING column: offsets child is not INT32");
    }
    auto const num_rows = col.size();
    std::vector<int32_t> offsets(offsets_view.size());
    CUDF_CUDA_TRY(cudaMemcpyAsync(offsets.data(),
                                  offsets_view.head(),
                                  offsets.size() * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.value()));
    auto const total_chars = static_cast<size_t>(offsets.back());
    std::vector<char> chars(total_chars);
    if (total_chars > 0) {
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        chars.data(), col.head(), total_chars, cudaMemcpyDeviceToHost, stream.value()));
    }
    CUDF_CUDA_TRY(cudaStreamSynchronize(stream.value()));

    std::vector<std::optional<std::string>> result;
    result.reserve(num_rows);
    if (col.nullable() && col.null_mask() != nullptr) {
      std::vector<cudf::bitmask_type> host_mask(cudf::num_bitmask_words(num_rows));
      CUDF_CUDA_TRY(cudaMemcpyAsync(host_mask.data(),
                                    col.null_mask(),
                                    host_mask.size() * sizeof(cudf::bitmask_type),
                                    cudaMemcpyDeviceToHost,
                                    stream.value()));
      CUDF_CUDA_TRY(cudaStreamSynchronize(stream.value()));
      for (cudf::size_type i = 0; i < num_rows; ++i) {
        if (!cudf::bit_value_or(host_mask.data(), i, true)) {
          result.emplace_back(std::nullopt);
        } else {
          auto start = offsets[i];
          auto end = offsets[i + 1];
          result.emplace_back(std::string(chars.data() + start, chars.data() + end));
        }
      }
    } else {
      for (cudf::size_type i = 0; i < num_rows; ++i) {
        auto start = offsets[i];
        auto end = offsets[i + 1];
        result.emplace_back(std::string(chars.data() + start, chars.data() + end));
      }
    }
    return result;
  }

  auto host_array = cudf::to_arrow_host(col, stream, mr);
  auto const& array = host_array->array;
  auto const* validity = static_cast<cudf::bitmask_type const*>(array.buffers[0]);

  std::vector<std::optional<std::string>> result;
  result.reserve(array.length);

  if (array.n_children == 0 || array.children == nullptr) {
    auto offsets = static_cast<int32_t const*>(array.buffers[1]);
    auto data = static_cast<char const*>(array.buffers[2]);
    for (int64_t i = 0; i < array.length; ++i) {
      auto logical_index = static_cast<cudf::size_type>(array.offset + i);
      if (!cudf::bit_value_or(validity, logical_index, true)) {
        result.emplace_back(std::nullopt);
        continue;
      }
      auto start = offsets[logical_index];
      auto end = offsets[logical_index + 1];
      result.emplace_back(std::string(data + start, data + end));
    }
    return result;
  }

  auto const* offsets = static_cast<int32_t const*>(array.buffers[1]);
  auto const& child = *array.children[0];
  auto const* data = static_cast<char const*>(child.buffers[1]);
  auto child_offset = static_cast<cudf::size_type>(child.offset);

  for (int64_t i = 0; i < array.length; ++i) {
    auto logical_index = static_cast<cudf::size_type>(array.offset + i);
    if (!cudf::bit_value_or(validity, logical_index, true)) {
      result.emplace_back(std::nullopt);
      continue;
    }
    auto start = offsets[logical_index];
    auto end = offsets[logical_index + 1];
    result.emplace_back(
        std::string(data + child_offset + start, data + child_offset + end));
  }
  return result;
}

static bool is_byte_like_type(cudf::data_type type) {
  switch (type.id()) {
    case cudf::type_id::INT8:
    case cudf::type_id::UINT8:
      return true;
    default:
      return false;
  }
}

static bool is_list_of_bytes(cudf::column_view const& col) {
  if (col.type().id() != cudf::type_id::LIST) {
    return false;
  }
  try {
    cudf::lists_column_view list_view(col);
    return is_byte_like_type(list_view.child().type());
  } catch (...) {
    return false;
  }
}

static std::unique_ptr<cudf::column> normalize_pk_keys_to_strings(
    cudf::column_view const& keys,
    rmm::cuda_stream_view stream,
    rmm::device_async_resource_ref mr) {
  if (keys.type().id() == cudf::type_id::STRING && keys.num_children() == 2) {
    return nullptr;
  }

  if (keys.type().id() == cudf::type_id::STRING || is_list_of_bytes(keys)) {
    auto values = extract_host_nullable_binary_like_strings(keys, stream, mr);
    return make_strings_column_from_host(values, stream, mr);
  }

  throw std::runtime_error("unsupported dictionary key type for inverted index build");
}

template <typename T>
static std::vector<T> extract_host_numeric(cudf::column_view const& col,
                                           rmm::cuda_stream_view stream,
                                           rmm::device_async_resource_ref mr) {
  auto host_array = cudf::to_arrow_host(col, stream, mr);
  auto const& array = host_array->array;
  auto data = static_cast<T const*>(array.buffers[1]);
  return std::vector<T>(data, data + array.length);
}

void gpu_compactor::detail::build_tag_inverted_grouped(
    cudf::table_view const& table,
    cudf::size_type pk_idx,
    cudf::column_view const* precomputed_pk_keys,
    cudf::column_view const* precomputed_pk_ids,
    bool sorted_output,
    uint32_t segment_row_count,
    uint32_t const* dense_pk_column_ids,
    uint8_t const* dense_pk_indexed_mask,
    size_t dense_pk_num_fields,
    GpuTagInvertedResultState& result,
    rmm::cuda_stream_view stream,
    rmm::device_async_resource_ref mr) {
  cudf::numeric_scalar<cudf::size_type> init(0, true, stream);
  auto row_ids = cudf::sequence(table.num_rows(), init, stream, mr);
  auto row_ids_u32 =
      cudf::cast(row_ids->view(), cudf::data_type{cudf::type_id::UINT32}, stream, mr);
  cudf::numeric_scalar<uint32_t> divisor(segment_row_count, true, stream);
  auto segment_ids = cudf::binary_operation(row_ids_u32->view(),
                                            divisor,
                                            cudf::binary_operator::DIV,
                                            cudf::data_type{cudf::type_id::UINT32},
                                            stream,
                                            mr);

  if (!(dense_pk_column_ids && dense_pk_indexed_mask && dense_pk_num_fields > 0)) {
    throw std::runtime_error("dense string tag grouped export requires dense pk metadata");
  }

  {
    std::ostringstream oss;
    oss << "build_tag_inverted_grouped:start"
        << " table_rows=" << table.num_rows()
        << " pk_idx=" << pk_idx
        << " segment_row_count=" << segment_row_count
        << " dense_pk_num_fields=" << dense_pk_num_fields
        << " pk_type=" << static_cast<int>(table.column(pk_idx).type().id());
    log_debug(oss.str());
  }

  // The PK column may be STRING (e.g. when merge+dedup restored the original type)
  // or DICTIONARY32 (when the original input was already dictionary-encoded).
  // We need a DICTIONARY view for the downstream logic, so encode on-the-fly if necessary.
  auto const pk_col = table.column(pk_idx);
  std::unique_ptr<cudf::column> encoded_pk;
  std::unique_ptr<cudf::column> normalized_pk_col;
  std::unique_ptr<cudf::column> normalized_pk_keys;
  std::unique_ptr<cudf::column> sorted_pk_keys;
  std::unique_ptr<cudf::column> sorted_pk_ids;
  cudf::column_view pk_keys_view;
  cudf::column_view pk_ids_view;
  if (precomputed_pk_keys && precomputed_pk_ids) {
    pk_keys_view = *precomputed_pk_keys;
    pk_ids_view = *precomputed_pk_ids;
  } else if (sorted_output && pk_col.type().id() == cudf::type_id::STRING) {
    auto mapping = gpu_compactor::gpu_build_sorted_pk_map(pk_col, stream, mr);
    sorted_pk_keys = std::move(mapping.keys);
    sorted_pk_ids = std::move(mapping.ids);
    pk_keys_view = sorted_pk_keys->view();
    pk_ids_view = sorted_pk_ids->view();
  } else if (sorted_output && pk_col.type().id() == cudf::type_id::DICTIONARY32) {
    cudf::dictionary_column_view dict_view(pk_col);
    pk_keys_view = dict_view.keys();
    pk_ids_view = dict_view.get_indices_annotated();
  } else {
    cudf::column_view dict_pk_view;
    if (pk_col.type().id() == cudf::type_id::STRING) {
      auto pk_source = pk_col;
      if (pk_col.num_children() != 2) {
        normalized_pk_col = normalize_pk_keys_to_strings(pk_col, stream, mr);
        pk_source = normalized_pk_col->view();
      }
      encoded_pk =
          cudf::dictionary::encode(pk_source, cudf::data_type{cudf::type_id::INT32}, stream, mr);
      dict_pk_view = encoded_pk->view();
    } else if (pk_col.type().id() == cudf::type_id::DICTIONARY32) {
      dict_pk_view = pk_col;
    } else {
      throw std::runtime_error("tag inverted index build requires STRING or DICTIONARY PK column");
    }
    cudf::dictionary_column_view dict_view(dict_pk_view);
    auto pk_keys = dict_view.keys();
    if (pk_keys.type().id() == cudf::type_id::STRING && pk_keys.num_children() != 2) {
      normalized_pk_keys = normalize_pk_keys_to_strings(pk_keys, stream, mr);
    } else if (pk_keys.type().id() != cudf::type_id::STRING && !is_list_of_bytes(pk_keys)) {
      throw std::runtime_error("unsupported dictionary key type for inverted index build");
    }
    pk_keys_view = normalized_pk_keys ? normalized_pk_keys->view() : pk_keys;
    pk_ids_view = dict_view.get_indices_annotated();
  }

  if (std::getenv("GPU_COMPACTOR_DEBUG") != nullptr) {
    auto host_keys = extract_host_nullable_binary_like_strings(pk_keys_view, stream, mr);
    std::ostringstream oss;
    oss << "build_tag_inverted_grouped:pk_keys_sample"
        << " key_count=" << host_keys.size();
    auto const sample_count = std::min<size_t>(host_keys.size(), 3);
    for (size_t i = 0; i < sample_count; ++i) {
      oss << " key_" << i << "_len=";
      if (host_keys[i].has_value()) {
        oss << host_keys[i]->size()
            << " key_" << i << "_hex=" << hex_prefix(*host_keys[i]);
      } else {
        oss << "null";
      }
    }
    log_debug(oss.str());

    std::ostringstream decode_oss;
    decode_oss << "build_tag_inverted_grouped:pk_keys_host_decode";
    for (size_t i = 0; i < sample_count; ++i) {
      if (!host_keys[i].has_value()) {
        decode_oss << " key_" << i << "=null";
        continue;
      }
      size_t off = 0;
      auto field0 = host_decode_optional_memcomparable_string(*host_keys[i], off);
      auto field1 = host_decode_optional_memcomparable_string(*host_keys[i], off);
      decode_oss << " key_" << i << "_field0=";
      if (!field0.has_value()) {
        decode_oss << "<decode_error>";
      } else if (!field0->has_value()) {
        decode_oss << "null";
      } else {
        decode_oss << **field0;
      }
      decode_oss << " key_" << i << "_field1=";
      if (!field1.has_value()) {
        decode_oss << "<decode_error>";
      } else if (!field1->has_value()) {
        decode_oss << "null";
      } else {
        decode_oss << **field1;
      }
    }
    log_debug(decode_oss.str());
  }

  std::vector<std::unique_ptr<cudf::column>> pk_segment_columns;
  pk_segment_columns.push_back(
      std::make_unique<cudf::column>(pk_ids_view, stream, mr));
  pk_segment_columns.push_back(std::move(segment_ids));
  auto pk_segment_table = std::make_unique<cudf::table>(std::move(pk_segment_columns));
  // Collapse rows into unique (pk_key_id, logical_segment_id) pairs first so the
  // tag gather and postings build scale with unique PK/segment pairs instead of rows.
  // Custom merge already returns rows ordered by global PK and the logical
  // segment ID is monotonic with output row position, so this input is sorted.
  // Legacy callers do not provide that contract and retain the defensive sort.
  std::unique_ptr<cudf::table> sorted_pk_segments;
  auto pk_segments_view = pk_segment_table->view();
  if (!(sorted_output || (precomputed_pk_keys && precomputed_pk_ids))) {
    sorted_pk_segments = cudf::sort(pk_segments_view,
                                    {cudf::order::ASCENDING, cudf::order::ASCENDING},
                                    {cudf::null_order::AFTER, cudf::null_order::AFTER},
                                    stream,
                                    mr);
    pk_segments_view = sorted_pk_segments->view();
  }
  auto unique_pk_segments = cudf::unique(pk_segments_view,
                                         {0, 1},
                                         cudf::duplicate_keep_option::KEEP_FIRST,
                                         cudf::null_equality::EQUAL,
                                         stream,
                                         mr);
  // Collect indexed field positions and column IDs
  std::vector<uint32_t> indexed_positions;
  std::vector<uint32_t> indexed_column_ids;
  for (size_t pos = 0; pos < dense_pk_num_fields; ++pos) {
    if (dense_pk_indexed_mask[pos] != 0) {
      indexed_positions.push_back(static_cast<uint32_t>(pos));
      indexed_column_ids.push_back(dense_pk_column_ids[pos]);
    }
  }

  {
    std::ostringstream oss;
    oss << "build_tag_inverted_grouped:indexed_fields"
        << " table_rows=" << table.num_rows()
        << " segment_row_count=" << segment_row_count
        << " dense_pk_num_fields=" << dense_pk_num_fields
        << " indexed_positions=[";
    for (size_t i = 0; i < indexed_positions.size(); ++i) {
      if (i > 0) {
        oss << ",";
      }
      oss << indexed_positions[i];
    }
    oss << "] indexed_column_ids=[";
    for (size_t i = 0; i < indexed_column_ids.size(); ++i) {
      if (i > 0) {
        oss << ",";
      }
      oss << indexed_column_ids[i];
    }
    oss << "]";
    log_debug(oss.str());
  }

  // Upload indexed_positions to device for the GPU decode kernel.
  rmm::device_uvector<uint32_t> d_indexed_positions(indexed_positions.size(), stream, mr);
  if (!indexed_positions.empty()) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(d_indexed_positions.data(), indexed_positions.data(),
                                  indexed_positions.size() * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice, stream.value()));
  }

  auto decoded_tags = gpu_compactor::gpu_decode_pk_tags(
      pk_keys_view,
      d_indexed_positions.data(),
      indexed_positions.size(),
      dense_pk_num_fields,
      stream,
      mr);
  auto lookup_table = std::make_unique<cudf::table>(std::move(decoded_tags.columns));
  auto gathered_tags = cudf::gather(lookup_table->view(),
                                    unique_pk_segments->view().column(0),
                                    cudf::out_of_bounds_policy::DONT_CHECK,
                                    stream,
                                    mr);

  {
    std::ostringstream oss;
    oss << "build_tag_inverted_grouped:pk_segments"
        << " table_rows=" << table.num_rows()
        << " segment_row_count=" << segment_row_count
        << " unique_pk_segments=" << unique_pk_segments->num_rows()
        << " decoded_tag_columns=" << lookup_table->num_columns()
        << " gathered_rows=" << gathered_tags->num_rows();
    log_debug(oss.str());
  }

  // Dictionary encode all columns
  std::vector<std::unique_ptr<cudf::column>> encoded_cols;
  std::vector<cudf::column_view> encoded_views;
  std::vector<cudf::column_view> dict_keys_views;

  for (size_t idx = 0; idx < indexed_column_ids.size(); ++idx) {
    auto tag_col = gathered_tags->view().column(static_cast<cudf::size_type>(idx));
    if (std::getenv("GPU_COMPACTOR_DEBUG") != nullptr) {
      std::ostringstream oss;
      oss << "build_tag_inverted_grouped:gathered_tag_column"
          << " table_rows=" << table.num_rows()
          << " segment_row_count=" << segment_row_count
          << " unique_pk_segments=" << unique_pk_segments->num_rows()
          << " tag_idx=" << idx
          << " column_id=" << indexed_column_ids[idx]
          << " type=" << static_cast<int>(tag_col.type().id())
          << " size=" << tag_col.size()
          << " null_count=" << tag_col.null_count()
          << " num_children=" << tag_col.num_children();
      if (tag_col.type().id() == cudf::type_id::STRING) {
        auto str_col = cudf::strings_column_view(tag_col);
        auto const offsets = str_col.offsets();
        auto const offsets_begin = offsets.begin<cudf::size_type>() + str_col.offset();
        cudf::size_type chars_size = 0;
        CUDF_CUDA_TRY(cudaMemcpyAsync(&chars_size,
                                      offsets_begin + tag_col.size(),
                                      sizeof(cudf::size_type),
                                      cudaMemcpyDeviceToHost,
                                      stream.value()));
        stream.synchronize();
        oss << " chars_size=" << chars_size;
      }
      log_debug(oss.str());
    }
    auto encoded = cudf::dictionary::encode(tag_col, cudf::data_type{cudf::type_id::INT32}, stream, mr);
    cudf::dictionary_column_view dict_view(encoded->view());
    dict_keys_views.push_back(dict_view.keys());
    encoded_views.push_back(encoded->view());
    encoded_cols.push_back(std::move(encoded));
  }

  {
    std::ostringstream oss;
    oss << "build_tag_inverted_grouped:dict_encoded_tags"
        << " table_rows=" << table.num_rows()
        << " segment_row_count=" << segment_row_count
        << " unique_pk_segments=" << unique_pk_segments->num_rows()
        << " dict_sizes=[";
    for (size_t i = 0; i < dict_keys_views.size(); ++i) {
      if (i > 0) {
        oss << ",";
      }
      oss << dict_keys_views[i].size();
    }
    oss << "]";
    log_debug(oss.str());
  }

  // Get segment_ids from unique_pk_segments
  auto seg_ids_col = unique_pk_segments->view().column(1);
  auto seg_ids_ptr = seg_ids_col.data<uint32_t>();

  // Use fused postings builder
  auto fused_result = gpu_compactor::fused_build_tag_inverted_index(
      encoded_views, dict_keys_views, seg_ids_ptr,
      indexed_column_ids.data(),
      static_cast<uint32_t>(table.num_rows()),
      segment_row_count,
      stream,
      mr);

  // Convert fused result to GpuTagInvertedResultState
  result.entry_column_ids = std::move(fused_result.entry_column_ids);
  result.entry_value_offsets = std::move(fused_result.entry_value_offsets);
  result.entry_segment_starts = std::move(fused_result.entry_segment_starts);
  result.entry_segment_counts = std::move(fused_result.entry_segment_counts);
  result.value_bytes = std::move(fused_result.value_bytes);
  result.segment_ids = std::move(fused_result.segment_ids);
  result.null_column_ids = std::move(fused_result.null_column_ids);
  result.null_segment_ids = std::move(fused_result.null_segment_ids);

}

static int export_single_table_to_arrow_stream(cudf::table_view const& table,
                                               std::vector<std::string> const& column_names,
                                               ArrowArrayStream* out_stream,
                                               char* err_buf,
                                               size_t err_buf_len) {
  try {
    auto metadata = cudf::interop::get_table_metadata(table);
    if (metadata.size() == column_names.size()) {
      for (size_t col = 0; col < metadata.size(); ++col) {
        metadata[col].name = column_names[col];
      }
    }
    auto schema_ptr = cudf::to_arrow_schema(table, metadata);
    auto host_array_ptr = cudf::to_arrow_host(table);
    if (host_array_ptr->device_type != ARROW_DEVICE_CPU) {
      write_error(err_buf, err_buf_len, "output ArrowDeviceArray is not on CPU");
      return -1;
    }

    auto* ctx = new ArrowStreamCtx;
    ctx->schema = *schema_ptr;
    ctx->device_array = *host_array_ptr;
    schema_ptr->release = nullptr;
    host_array_ptr->array.release = nullptr;

    if (out_stream->release) {
      out_stream->release(out_stream);
    }
    out_stream->get_schema = stream_get_schema;
    out_stream->get_next = stream_get_next;
    out_stream->get_last_error = stream_get_last_error;
    out_stream->release = stream_release;
    out_stream->private_data = ctx;
    return 0;
  } catch (const std::exception& e) {
    write_error(err_buf, err_buf_len, e.what());
    return -1;
  }
}

int gpu_job_export_to_ipc_buffer(GpuCompactionJob job,
                                 const uint8_t** out_data,
                                 size_t* out_size,
                                 GpuIpcBuffer* out_handle,
                                 char* err_buf,
                                 size_t err_buf_len) {
  auto* state = static_cast<GpuCompactionJobState*>(job);
  if (!state) {
    write_error(err_buf, err_buf_len, "invalid job handle");
    return -1;
  }

  try {
    auto stream = rmm::cuda_stream_view(rmm::cuda_stream_per_thread);

    std::vector<cudf::table_view> tables;
    for (const auto& seg : state->segment_results) {
      if (seg && seg->num_columns() > 0) {
        tables.push_back(seg->view());
      }
    }
    if (tables.empty()) {
      write_error(err_buf, err_buf_len, "no segment results to export");
      return -1;
    }

    auto concatenated = cudf::concatenate(tables, stream);

    auto metadata = cudf::interop::get_table_metadata(concatenated->view());
    if (metadata.size() == state->output_column_names.size()) {
      for (size_t col = 0; col < metadata.size(); ++col) {
        metadata[col].name = state->output_column_names[col];
      }
    }
    auto schema_ptr = cudf::to_arrow_schema(concatenated->view(), metadata);
    auto host_array_ptr = cudf::to_arrow_host(concatenated->view(), stream);

    if (host_array_ptr->device_type != ARROW_DEVICE_CPU) {
      write_error(err_buf, err_buf_len, "output ArrowDeviceArray is not on CPU");
      return -1;
    }

    // Release ownership so ImportRecordBatch can take it.
    auto* schema_raw = schema_ptr.release();
    auto* array_raw = host_array_ptr.release();

    auto record_batch_result = arrow::ImportRecordBatch(&array_raw->array, schema_raw);
    if (!record_batch_result.ok()) {
      throw std::runtime_error(record_batch_result.status().ToString());
    }
    auto record_batch = *record_batch_result;

    // Serialize to IPC stream
    auto output_stream_result = arrow::io::BufferOutputStream::Create();
    if (!output_stream_result.ok()) {
      throw std::runtime_error(output_stream_result.status().ToString());
    }
    auto output_stream = *output_stream_result;

    auto writer_result = arrow::ipc::MakeStreamWriter(output_stream.get(), record_batch->schema());
    if (!writer_result.ok()) {
      throw std::runtime_error(writer_result.status().ToString());
    }
    auto writer = *writer_result;

    auto write_status = writer->WriteRecordBatch(*record_batch);
    if (!write_status.ok()) {
      throw std::runtime_error(write_status.ToString());
    }
    auto close_status = writer->Close();
    if (!close_status.ok()) {
      throw std::runtime_error(close_status.ToString());
    }

    auto buffer_result = output_stream->Finish();
    if (!buffer_result.ok()) {
      throw std::runtime_error(buffer_result.status().ToString());
    }
    auto buffer = *buffer_result;

    // Copy to a persistent allocation
    auto* result = new std::vector<uint8_t>(buffer->size());
    std::memcpy(result->data(), buffer->data(), buffer->size());

    *out_data = result->data();
    *out_size = result->size();
    *out_handle = result;
    return 0;
  } catch (const std::exception& e) {
    write_error(err_buf, err_buf_len, e.what());
    return -1;
  }
}

int gpu_job_ipc_buffer_destroy(GpuIpcBuffer handle) {
  delete static_cast<std::vector<uint8_t>*>(handle);
  return 0;
}

int gpu_job_create(const GpuCompactionInput* inputs,
                   size_t num_inputs,
                   const GpuCompactionOptions* options,
                   GpuCompactionJob* out_job,
                   char* err_buf,
                   size_t err_buf_len) {
  try {
    if (!inputs || num_inputs == 0 || !options || !out_job) {
      write_error(err_buf, err_buf_len, "invalid arguments");
      return -1;
    }
    if (options->append_mode != 0) {
      write_error(err_buf, err_buf_len,
                  "gpu compactor only supports append_mode = false");
      return -1;
    }
    if (options->merge_mode != MERGE_MODE_LAST_ROW) {
      write_error(err_buf, err_buf_len,
                  "gpu compactor only supports last_row merge mode");
      return -1;
    }
    if (options->flat_format != 0) {
      write_error(err_buf, err_buf_len, "flat_format is not supported");
      return -1;
    }

    auto job = std::make_unique<GpuCompactionJobState>();
    job->options = *options;

    // Deep copy metadata_json into owned buffer and update pointer.
    // The Rust-side buffer is dropped after gpu_job_create returns,
    // but we need it alive for gpu_job_write_outputs later.
    if (options->metadata_json_ptr && options->metadata_json_len > 0) {
      job->metadata_json_owned = std::string(
          reinterpret_cast<const char*>(options->metadata_json_ptr),
          options->metadata_json_len);
      job->options.metadata_json_ptr = reinterpret_cast<const uint8_t*>(job->metadata_json_owned.data());
      job->options.metadata_json_len = job->metadata_json_owned.size();
    }

    std::string time_col_name = from_path(
        reinterpret_cast<const char*>(options->time_index_column_name_ptr),
        options->time_index_column_name_len);
    auto output_column_names_raw = from_path(
        reinterpret_cast<const char*>(options->output_column_names_ptr),
        options->output_column_names_len);
    job->output_column_names = split_lines(output_column_names_raw);

    if (time_col_name.empty()) {
      write_error(err_buf, err_buf_len, "time index column name is empty");
      return -1;
    }
    if (job->output_column_names.empty()) {
      write_error(err_buf, err_buf_len, "output column names are empty");
      return -1;
    }

    for (size_t i = 0; i < num_inputs; ++i) {
      auto path = from_path(inputs[i].path_ptr, inputs[i].path_len);
      auto table_with_meta = read_table(path);
      auto const& metadata = table_with_meta.metadata;
      auto table = std::move(table_with_meta.tbl);
      auto num_cols = table->num_columns();
      if (num_cols < 4) {
        write_error(err_buf, err_buf_len, "invalid parquet schema");
        return -1;
      }
      if (i == 0) {
        job->time_idx = find_top_level_column_idx(metadata, time_col_name);
        job->pk_idx   = find_top_level_column_idx(metadata, "__primary_key");
        job->seq_idx  = find_top_level_column_idx(metadata, "__sequence");
        job->op_idx   = find_top_level_column_idx(metadata, "__op_type");
        if (job->time_idx < 0 || job->pk_idx < 0 || job->seq_idx < 0 || job->op_idx < 0) {
          write_error(err_buf, err_buf_len,
                      "failed to resolve compaction columns from parquet schema: names=" +
                          schema_info_names(metadata) + ", time_col=" + time_col_name);
          return -1;
        }
        if (metadata.schema_info.size() != job->output_column_names.size()) {
          write_error(err_buf, err_buf_len,
                      "input/output schema column count mismatch: actual=" +
                          std::to_string(metadata.schema_info.size()) + ", expected=" +
                          std::to_string(job->output_column_names.size()));
          return -1;
        }
        job->output_column_nullability.clear();
        job->output_column_nullability.reserve(metadata.schema_info.size());
        for (auto const& column_info : metadata.schema_info) {
          job->output_column_nullability.push_back(column_info.is_nullable);
        }
      }
      if (job->time_idx >= num_cols || job->pk_idx >= num_cols ||
          job->seq_idx >= num_cols || job->op_idx >= num_cols) {
        write_error(err_buf, err_buf_len, "resolved compaction index out of range");
        return -1;
      }

      if (inputs[i].has_override_sequence != 0 && table->num_rows() > 0) {
        auto seq_col = table->view().column(static_cast<cudf::size_type>(job->seq_idx));
        auto min_scalar = cudf::reduce(
            seq_col, *cudf::make_min_aggregation<cudf::reduce_aggregation>(), seq_col.type());
        auto max_scalar = cudf::reduce(
            seq_col, *cudf::make_max_aggregation<cudf::reduce_aggregation>(), seq_col.type());
        auto min_val =
            dynamic_cast<cudf::scalar_type_t<uint64_t>*>(min_scalar.get())->value();
        auto max_val =
            dynamic_cast<cudf::scalar_type_t<uint64_t>*>(max_scalar.get())->value();
        if (min_val == 0 && max_val == 0) {
          auto seq_scalar =
              make_u64_scalar(seq_col.type(), inputs[i].override_sequence);
          auto new_seq_col =
              cudf::make_column_from_scalar(*seq_scalar, seq_col.size());
          auto cols = table->release();
          cols[job->seq_idx] = std::move(new_seq_col);
          table = std::make_unique<cudf::table>(std::move(cols));
        }
      }

      job->input_tables.push_back(std::move(table));
      job->input_metadata.push_back(std::move(metadata));
    }

    *out_job = job.release();
    return 0;
  } catch (const std::exception& e) {
    write_error(err_buf, err_buf_len, e.what());
    return -1;
  }
}

int gpu_job_wait_read(GpuCompactionJob job,
                      GpuCompactionProfile* profile,
                      char* err_buf,
                      size_t err_buf_len) {
  try {
    if (!job) {
      write_error(err_buf, err_buf_len, "invalid job");
      return -1;
    }
    // v1: read is synchronous in gpu_job_create.
    if (profile) {
      std::memset(profile, 0, sizeof(GpuCompactionProfile));
    }
    return 0;
  } catch (const std::exception& e) {
    write_error(err_buf, err_buf_len, e.what());
    return -1;
  }
}

int gpu_job_start_compute(GpuCompactionJob job,
                          const GpuRowGroupRange* selections,
                          size_t num_selections,
                          size_t segment_index,
                          GpuComputeHandle* out_handle,
                          char* err_buf,
                          size_t err_buf_len) {
  try {
    if (!job || !selections || num_selections == 0 || !out_handle) {
      write_error(err_buf, err_buf_len, "invalid arguments");
      return -1;
    }
    auto* state = static_cast<GpuCompactionJobState*>(job);

    FilteredViews filtered_views;
    try {
      filtered_views = build_filtered_views(state, selections, num_selections);
    } catch (const std::exception& e) {
      write_error(err_buf, err_buf_len, e.what());
      return -1;
    }

    auto handle = std::make_unique<GpuComputeHandleState>();
    handle->job_state = state;
    handle->segment_index = segment_index;
    handle->temp_tables = std::move(filtered_views.temp_tables);
    auto views = std::move(filtered_views.views);
    auto* handle_ptr = handle.get();

    int pk_idx = state->pk_idx;
    int time_idx = state->time_idx;
    int seq_idx = state->seq_idx;
    int op_idx = state->op_idx;
    int merge_backend = state->options.merge_backend;
    bool filter_deleted_flag = state->options.filter_deleted;
    uint8_t delete_op_type = state->options.delete_op_type;

    handle->thread = std::thread([handle_ptr, views, pk_idx, time_idx, seq_idx, op_idx,
                                   merge_backend, filter_deleted_flag, delete_op_type]() {
      try {
        auto t_compute_start = std::chrono::steady_clock::now();

        gpu_compactor::merge_and_dedup_profile merge_profile{};
        auto deduped_result = gpu_compactor::merge_and_dedup_compaction_tables(
            views,
            pk_idx,
            time_idx,
            seq_idx,
            op_idx,
            to_merge_backend(merge_backend),
            &merge_profile);
        auto deduped = std::move(deduped_result.table);
        handle_ptr->profile.dict_ms = merge_profile.dict_ms;
        handle_ptr->profile.sort_ms = merge_profile.sort_ms;
        handle_ptr->profile.dedup_ms = merge_profile.dedup_ms;
        handle_ptr->profile.materialize_ms = merge_profile.materialize_ms;
        handle_ptr->profile.bucket_count = merge_profile.bucket_count;

        std::unique_ptr<cudf::table> filtered = std::move(deduped);
        if (filter_deleted_flag) {
          auto t_f0 = std::chrono::steady_clock::now();
          filtered = filter_deleted(filtered->view(), op_idx, delete_op_type);
          auto t_f1 = std::chrono::steady_clock::now();
          handle_ptr->profile.materialize_ms +=
              std::chrono::duration_cast<std::chrono::milliseconds>(t_f1 - t_f0).count();
        }

        handle_ptr->result = std::move(filtered);

        auto t_compute_end = std::chrono::steady_clock::now();
        handle_ptr->profile.total_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(t_compute_end - t_compute_start)
                .count();
        handle_ptr->profile.read_ms = 0;
        handle_ptr->profile.write_ms = 0;
        auto known_ms = handle_ptr->profile.dict_ms + handle_ptr->profile.sort_ms +
                        handle_ptr->profile.dedup_ms + handle_ptr->profile.materialize_ms;
        handle_ptr->profile.other_ms = std::max<int64_t>(0, handle_ptr->profile.total_ms - known_ms);
      } catch (...) {
        handle_ptr->exception = std::current_exception();
      }
    });

    {
      std::lock_guard<std::mutex> lock(state->mutex);
      state->active_computes.push_back(handle.get());
    }

    *out_handle = handle.release();
    return 0;
  } catch (const std::exception& e) {
    write_error(err_buf, err_buf_len, e.what());
    return -1;
  }
}

int gpu_job_wait_compute(GpuComputeHandle handle,
                         GpuCompactionResult* result,
                         GpuCompactionProfile* profile,
                         char* err_buf,
                         size_t err_buf_len) {
  if (!handle) {
    write_error(err_buf, err_buf_len, "invalid handle");
    return -1;
  }
  auto* state = static_cast<GpuComputeHandleState*>(handle);
  try {
    if (state->thread.joinable()) {
      state->thread.join();
    }

    if (state->exception) {
      std::rethrow_exception(state->exception);
    }

    if (!state->result) {
      write_error(err_buf, err_buf_len, "compute produced no result");
      delete state;
      return -1;
    }

    log_debug("gpu_job_wait_compute result rows=" +
              std::to_string(state->result->num_rows()) +
              " num_columns=" + std::to_string(state->result->num_columns()) +
              " segment_index=" + std::to_string(state->segment_index));

    // Populate result BEFORE moving state->result into segment_results.
    if (result) {
      auto const& tbl = state->result;
      result->num_rows = static_cast<uint64_t>(tbl->num_rows());
      result->num_row_groups = 0;
      log_debug("gpu_job_wait_compute before count_series");
      result->num_series = count_series(tbl->view(), state->job_state->pk_idx);
      log_debug("gpu_job_wait_compute after count_series num_series=" +
                std::to_string(result->num_series));
      result->available_index_mask = 0;
      result->parquet_file_size = 0;
      result->index_file_size = 0;
      if (tbl->num_rows() > 0) {
        auto time_col = tbl->view().column(state->job_state->time_idx);
        log_debug("gpu_job_wait_compute before compute_minmax time_idx=" +
                  std::to_string(state->job_state->time_idx) +
                  " time_type=" + std::to_string(static_cast<int>(time_col.type().id())));
        auto [min_scalar, max_scalar] = compute_minmax(time_col);
        log_debug("gpu_job_wait_compute after compute_minmax");
        result->min_ts = scalar_time_to_i64(*min_scalar, time_col.type());
        result->max_ts = scalar_time_to_i64(*max_scalar, time_col.type());
        result->ts_unit = is_timestamp_type(time_col.type())
                              ? time_unit_from_type(time_col.type())
                              : state->job_state->options.output_time_range_unit;
      } else {
        result->min_ts = 0;
        result->max_ts = 0;
        result->ts_unit = state->job_state->options.output_time_range_unit;
      }
    }

    {
      std::lock_guard<std::mutex> lock(state->job_state->mutex);
      auto& vec = state->job_state->active_computes;
      vec.erase(std::remove(vec.begin(), vec.end(), state), vec.end());
      if (state->segment_index >= state->job_state->segment_results.size()) {
        state->job_state->segment_results.resize(state->segment_index + 1);
      }
      if (state->segment_index >= state->job_state->segment_temp_tables.size()) {
        state->job_state->segment_temp_tables.resize(state->segment_index + 1);
      }
      log_debug("gpu_job_wait_compute before store segment_result");
      state->job_state->segment_results[state->segment_index] = std::move(state->result);
      state->job_state->segment_temp_tables[state->segment_index] = std::move(state->temp_tables);
      log_debug("gpu_job_wait_compute after store segment_result");
    }

    if (profile) {
      *profile = state->profile;
    }

    log_debug("gpu_job_wait_compute before delete handle_state");
    delete state;
    log_debug("gpu_job_wait_compute after delete handle_state");
    return 0;
  } catch (const std::exception& e) {
    write_error(err_buf, err_buf_len, e.what());
    delete state;
    return -1;
  }
}

int gpu_job_export_arrow(GpuCompactionJob job,
                         const GpuRowGroupRange* selections,
                         size_t num_selections,
                         ArrowArrayStream* out_stream,
                         char* err_buf,
                         size_t err_buf_len) {
  try {
    if (!job || !selections || num_selections == 0 || !out_stream) {
      write_error(err_buf, err_buf_len, "invalid arguments");
      return -1;
    }
    auto* state = static_cast<GpuCompactionJobState*>(job);

    FilteredViews filtered_views;
    try {
      filtered_views = build_filtered_views(state, selections, num_selections);
    } catch (const std::exception& e) {
      write_error(err_buf, err_buf_len, e.what());
      return -1;
    }

    // Concatenate all filtered views into a single table for export.
    std::unique_ptr<cudf::table> concatenated;
    if (filtered_views.views.empty()) {
      concatenated = std::make_unique<cudf::table>(std::vector<std::unique_ptr<cudf::column>>{});
    } else if (filtered_views.views.size() == 1) {
      concatenated = std::make_unique<cudf::table>(filtered_views.views[0]);
    } else {
      concatenated = cudf::concatenate(filtered_views.views);
    }

    auto metadata = cudf::interop::get_table_metadata(concatenated->view());
    // Set proper column names from output_column_names for Arrow export.
    if (metadata.size() == state->output_column_names.size()) {
      for (size_t col = 0; col < metadata.size(); ++col) {
        metadata[col].name = state->output_column_names[col];
      }
    }
    auto schema_ptr = cudf::to_arrow_schema(concatenated->view(), metadata);
    auto host_array_ptr = cudf::to_arrow_host(concatenated->view());
    if (host_array_ptr->device_type != ARROW_DEVICE_CPU) {
      write_error(err_buf, err_buf_len, "output ArrowDeviceArray is not on CPU");
      return -1;
    }

    auto* ctx = new ArrowStreamCtx;
    ctx->schema = *schema_ptr;
    ctx->device_array = *host_array_ptr;
    schema_ptr->release = nullptr;
    host_array_ptr->array.release = nullptr;

    if (out_stream->release) {
      out_stream->release(out_stream);
    }
    out_stream->get_schema = stream_get_schema;
    out_stream->get_next = stream_get_next;
    out_stream->get_last_error = stream_get_last_error;
    out_stream->release = stream_release;
    out_stream->private_data = ctx;

    return 0;
  } catch (const std::exception& e) {
    write_error(err_buf, err_buf_len, e.what());
    return -1;
  }
}

int gpu_job_import_arrow(GpuCompactionJob job,
                         const ArrowArrayStream* stream,
                         size_t segment_index,
                         char* err_buf,
                         size_t err_buf_len) {
  try {
    if (!job || !stream) {
      write_error(err_buf, err_buf_len, "invalid arguments");
      return -1;
    }
    auto* state = static_cast<GpuCompactionJobState*>(job);

    ArrowArrayStream local_stream = *stream;
    const_cast<ArrowArrayStream*>(stream)->release = nullptr;
    auto table = cudf::from_arrow_stream(&local_stream);

    std::lock_guard<std::mutex> lock(state->mutex);
    if (segment_index >= state->segment_results.size()) {
      state->segment_results.resize(segment_index + 1);
    }
    state->segment_results[segment_index] = std::move(table);

    return 0;
  } catch (const std::exception& e) {
    write_error(err_buf, err_buf_len, e.what());
    return -1;
  }
}

static int gpu_job_write_outputs_impl(GpuCompactionJob job,
                                      const GpuCompactionOutput* outputs,
                                      size_t num_outputs,
                                      GpuCompactionResult* results,
                                      size_t results_len,
                                      size_t* outputs_written,
                                      GpuCompactionProfile* profile,
                                      uint32_t segment_row_count,
                                      uint32_t const* dense_pk_column_ids,
                                      uint8_t const* dense_pk_indexed_mask,
                                      size_t dense_pk_num_fields,
                                      GpuTagInvertedResult* out_tag_result,
                                      char* err_buf,
                                      size_t err_buf_len) {
  try {
    if (!job || !outputs || num_outputs == 0 || !results || results_len == 0 || !outputs_written) {
      write_error(err_buf, err_buf_len, "invalid arguments");
      return -1;
    }
    auto* state = static_cast<GpuCompactionJobState*>(job);

    auto t_start = std::chrono::steady_clock::now();
    int64_t ms_write = 0;

    std::vector<cudf::table_view> all_views;
    {
      std::lock_guard<std::mutex> lock(state->mutex);
      for (auto& t : state->segment_results) {
        if (t) {
          all_views.push_back(t->view());
        }
      }
    }

    if (all_views.empty()) {
      write_error(err_buf, err_buf_len, "no results to write");
      return -1;
    }

    log_debug("gpu_job_write_outputs_impl segment_results=" +
              std::to_string(all_views.size()));

    std::unique_ptr<cudf::table> concatenated;
    if (all_views.size() == 1) {
      concatenated = std::make_unique<cudf::table>(all_views[0]);
    } else {
      concatenated = cudf::concatenate(all_views);
    }

    log_debug("gpu_job_write_outputs_impl concatenated rows=" +
              std::to_string(concatenated->num_rows()) +
              " num_columns=" + std::to_string(concatenated->num_columns()) +
              " expected_output_columns=" + std::to_string(state->output_column_names.size()));

    // Create a separate CUDA stream for index build to overlap with parquet write
    rmm::cuda_stream index_stream{};
    auto index_mr = cudf::get_current_device_resource_ref();
    bool index_launched = false;

    auto t_idx_start = std::chrono::steady_clock::now();
    if (out_tag_result) {
      auto tag_result = std::make_unique<GpuTagInvertedResultState>();
      // Launch index build on a separate stream (async, no internal sync)
      build_tag_inverted_grouped(
          concatenated->view(),
          state->pk_idx,
          nullptr,
          nullptr,
          false,
          segment_row_count,
          dense_pk_column_ids,
          dense_pk_indexed_mask,
          dense_pk_num_fields,
          *tag_result,
          index_stream,
          index_mr);
      *out_tag_result = tag_result.release();
      index_launched = true;
      // NOTE: No sync here. Index build runs concurrently with parquet write below.
      // We will sync index_stream after the parquet write loop completes.
    }

    std::vector<std::map<std::string, std::string>> key_value_metadata;
    if (state->options.metadata_json_ptr && state->options.metadata_json_len > 0) {
      std::map<std::string, std::string> kv;
      kv.emplace("greptime:metadata",
                 std::string(reinterpret_cast<const char*>(state->options.metadata_json_ptr),
                             state->options.metadata_json_len));
      key_value_metadata.push_back(std::move(kv));
    }

    size_t output_cap = std::min(num_outputs, results_len);
    auto out_rows = concatenated->num_rows();
    if (!all_views.empty() && out_rows == 0) {
      log_debug("gpu_job_write_outputs_impl concatenated output is empty after compute, segment_results=" +
                std::to_string(all_views.size()));
      write_error(err_buf,
                  err_buf_len,
                  "gpu compaction produced empty output for non-empty input");
      return -1;
    }
    size_t chunk_size = output_cap > 0 ? (static_cast<size_t>(out_rows) + output_cap - 1) / output_cap : 0;
    size_t written = 0;

    for (size_t i = 0; i < output_cap; ++i) {
      size_t start = i * chunk_size;
      if (start >= static_cast<size_t>(out_rows)) {
        break;
      }
      size_t end = std::min(start + chunk_size, static_cast<size_t>(out_rows));
      auto slices = cudf::slice(concatenated->view(),
                                {static_cast<cudf::size_type>(start),
                                 static_cast<cudf::size_type>(end)});
      if (slices.empty() || slices[0].num_rows() == 0) {
        break;
      }

      auto output_path =
          from_path(outputs[i].parquet_path_ptr, outputs[i].parquet_path_len);
      auto output_meta = cudf::io::table_input_metadata{slices[0]};
      if (output_meta.column_metadata.size() != state->output_column_names.size()) {
        write_error(err_buf, err_buf_len, "output column count mismatch");
        return -1;
      }
      for (size_t col = 0; col < output_meta.column_metadata.size(); ++col) {
        output_meta.column_metadata[col].set_name(state->output_column_names[col]);
        if (col < state->output_column_nullability.size() &&
            state->output_column_nullability[col].has_value()) {
          output_meta.column_metadata[col].set_nullability(*state->output_column_nullability[col]);
        }
        if (static_cast<int>(col) == state->pk_idx) {
          output_meta.column_metadata[col].set_output_as_binary(true);
        }
      }
      auto builder = cudf::io::parquet_writer_options::builder(
                         cudf::io::sink_info{output_path}, slices[0])
                         .row_group_size_rows(
                             static_cast<cudf::size_type>(state->options.row_group_size))
                         .utc_timestamps(false)
                         .metadata(output_meta);
      auto write_opts = !key_value_metadata.empty()
                            ? builder.key_value_metadata(key_value_metadata)
                            : builder;
      auto t_w0 = std::chrono::steady_clock::now();
      cudf::io::write_parquet(write_opts);
      auto t_w1 = std::chrono::steady_clock::now();
      ms_write += std::chrono::duration_cast<std::chrono::milliseconds>(t_w1 - t_w0).count();

      auto& result = results[i];
      auto slice_rows = slices[0].num_rows();
      result.num_rows = static_cast<uint64_t>(slice_rows);
      auto const rg_size = std::max<uint64_t>(1, state->options.row_group_size);
      result.num_row_groups =
          slice_rows == 0 ? 0 : (static_cast<uint64_t>(slice_rows) + rg_size - 1) / rg_size;
      result.num_series = count_series(slices[0], state->pk_idx);
      result.available_index_mask = 0;
      result.index_file_size = 0;

      if (slice_rows > 0) {
        auto time_col = slices[0].column(state->time_idx);
        auto [min_scalar, max_scalar] = compute_minmax(time_col);
        result.min_ts = scalar_time_to_i64(*min_scalar, time_col.type());
        result.max_ts = scalar_time_to_i64(*max_scalar, time_col.type());
        result.ts_unit = is_timestamp_type(time_col.type())
                             ? time_unit_from_type(time_col.type())
                             : state->options.output_time_range_unit;
      } else {
        result.min_ts = 0;
        result.max_ts = 0;
        result.ts_unit = state->options.output_time_range_unit;
      }

      result.parquet_file_size =
          static_cast<uint64_t>(std::filesystem::file_size(output_path));
      written += 1;
    }

    // Wait for index build to complete (overlapped with parquet write above)
    int64_t ms_index_build = 0;
    if (index_launched) {
      index_stream.synchronize();
      auto t_idx_done = std::chrono::steady_clock::now();
      ms_index_build = std::chrono::duration_cast<std::chrono::milliseconds>(
                           t_idx_done - t_idx_start)
                           .count();
    }

    *outputs_written = written;
    auto t_end = std::chrono::steady_clock::now();
    auto total_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();
    if (profile != nullptr) {
      profile->total_ms = total_ms;
      profile->read_ms = 0;
      profile->dict_ms = 0;
      profile->sort_ms = 0;
      profile->dedup_ms = 0;
      profile->materialize_ms = 0;
      profile->write_ms = ms_write;
      profile->other_ms = total_ms - ms_write - ms_index_build;
      profile->bucket_count = 0;
      profile->index_build_ms = ms_index_build;
    }
    return 0;
  } catch (const std::exception& e) {
    write_error(err_buf, err_buf_len, e.what());
    return -1;
  }
}

// ===========================================================================
// Streaming D2H + Parquet Write API
// ===========================================================================

// Host-side buffer for a single column's D2H'd data.
struct HostColumnBuffer {
  int32_t type_id;  // cudf type_id
  std::vector<uint8_t> data;
  std::vector<uint8_t> null_mask;
  std::vector<int32_t> offsets;  // for string/binary columns only
};

// A chunk of D2H'd data (one row group worth).
struct D2hChunkState {
  int64_t num_rows;
  std::vector<HostColumnBuffer> columns;
};

// Streaming write state: holds the concatenated table, parquet write thread,
// and D2H streaming cursor.
struct StreamingWriteState {
  GpuCompactionJobState* job_state;
  std::unique_ptr<cudf::table> concatenated;

  // Parquet write (runs in background thread)
  std::thread parquet_thread;
  std::exception_ptr parquet_exception;
  std::vector<GpuCompactionResult> parquet_results;
  size_t parquet_outputs_written = 0;
  GpuCompactionProfile parquet_profile{};

  // D2H streaming
  rmm::cuda_stream d2h_stream;
  size_t row_group_size;
  size_t total_rows;
  size_t next_row_offset = 0;
};

// D2H copy a single cudf column view to a HostColumnBuffer.
// Copies data, null mask, and offsets (for string columns) asynchronously on
// the given stream.  The caller must synchronize the stream after all columns
// are copied (see gpu_job_d2h_next_chunk).
static HostColumnBuffer d2h_copy_column(cudf::column_view const& col,
                                        rmm::cuda_stream_view stream) {
  HostColumnBuffer buf;
  buf.type_id = static_cast<int32_t>(col.type().id());

  if (col.type().id() == cudf::type_id::STRING) {
    // String/binary column: offsets + chars + null mask
    auto str_col = cudf::strings_column_view(col);
    auto offsets_col = str_col.offsets();
    auto chars_ptr = str_col.chars_begin(stream);
    auto chars_size = static_cast<size_t>(str_col.chars_size(stream));

    auto offsets_size = static_cast<size_t>(offsets_col.size()) * sizeof(int32_t);

    buf.offsets.resize(offsets_col.size());
    buf.data.resize(chars_size);

    if (offsets_size > 0) {
      CUDF_CUDA_TRY(cudaMemcpyAsync(buf.offsets.data(),
                                     offsets_col.data<int32_t>(), offsets_size,
                                     cudaMemcpyDeviceToHost, stream.value()));
    }
    if (chars_size > 0) {
      CUDF_CUDA_TRY(cudaMemcpyAsync(buf.data.data(), chars_ptr,
                                     chars_size, cudaMemcpyDeviceToHost,
                                     stream.value()));
    }
  } else {
    // Numeric column: data + null mask
    auto elem_size = cudf::size_of(col.type());
    auto data_size = static_cast<size_t>(col.size()) * elem_size;

    buf.data.resize(data_size);
    if (data_size > 0) {
      CUDF_CUDA_TRY(cudaMemcpyAsync(buf.data.data(), col.data<uint8_t>(),
                                     data_size, cudaMemcpyDeviceToHost,
                                     stream.value()));
    }
  }

  // Null mask
  if (col.nullable()) {
    auto null_bytes =
        static_cast<size_t>(cudf::bitmask_allocation_size_bytes(col.size()));
    buf.null_mask.resize(null_bytes);
    CUDF_CUDA_TRY(cudaMemcpyAsync(buf.null_mask.data(), col.null_mask(),
                                   null_bytes, cudaMemcpyDeviceToHost,
                                   stream.value()));
  }

  return buf;
}

// Background thread function for parquet write.
static void parquet_write_thread_func(
    StreamingWriteState* sws,
    std::vector<GpuCompactionOutput> outputs,
    std::vector<std::map<std::string, std::string>> key_value_metadata) {
  try {
    auto* state = sws->job_state;
    auto& concatenated = sws->concatenated;
    auto& results = sws->parquet_results;

    int64_t ms_write = 0;
    size_t output_cap = results.size();
    auto out_rows = concatenated->num_rows();
    size_t chunk_size =
        output_cap > 0
            ? (static_cast<size_t>(out_rows) + output_cap - 1) / output_cap
            : 0;
    size_t written = 0;

    for (size_t i = 0; i < output_cap; ++i) {
      size_t start = i * chunk_size;
      if (start >= static_cast<size_t>(out_rows)) break;
      size_t end = std::min(start + chunk_size, static_cast<size_t>(out_rows));
      auto slices =
          cudf::slice(concatenated->view(),
                      {static_cast<cudf::size_type>(start),
                       static_cast<cudf::size_type>(end)});
      if (slices.empty() || slices[0].num_rows() == 0) break;

      auto output_path =
          from_path(outputs[i].parquet_path_ptr, outputs[i].parquet_path_len);
      auto output_meta = cudf::io::table_input_metadata{slices[0]};
      for (size_t col = 0; col < output_meta.column_metadata.size(); ++col) {
        output_meta.column_metadata[col].set_name(state->output_column_names[col]);
        if (col < state->output_column_nullability.size() &&
            state->output_column_nullability[col].has_value()) {
          output_meta.column_metadata[col].set_nullability(
              *state->output_column_nullability[col]);
        }
        if (static_cast<int>(col) == state->pk_idx) {
          output_meta.column_metadata[col].set_output_as_binary(true);
        }
      }
      auto builder =
          cudf::io::parquet_writer_options::builder(
              cudf::io::sink_info{output_path}, slices[0])
              .row_group_size_rows(static_cast<cudf::size_type>(
                  state->options.row_group_size))
              .utc_timestamps(false)
              .metadata(output_meta);
      auto write_opts = !key_value_metadata.empty()
                            ? builder.key_value_metadata(key_value_metadata)
                            : builder;
      auto t_w0 = std::chrono::steady_clock::now();
      cudf::io::write_parquet(write_opts);
      auto t_w1 = std::chrono::steady_clock::now();
      ms_write += std::chrono::duration_cast<std::chrono::milliseconds>(
                      t_w1 - t_w0)
                      .count();

      auto& result = results[i];
      auto slice_rows = slices[0].num_rows();
      result.num_rows = static_cast<uint64_t>(slice_rows);
      auto const rg_size = std::max<uint64_t>(1, state->options.row_group_size);
      result.num_row_groups =
          slice_rows == 0
              ? 0
              : (static_cast<uint64_t>(slice_rows) + rg_size - 1) / rg_size;
      result.num_series = count_series(slices[0], state->pk_idx);
      result.available_index_mask = 0;
      result.index_file_size = 0;

      if (slice_rows > 0) {
        auto time_col = slices[0].column(state->time_idx);
        auto [min_scalar, max_scalar] = compute_minmax(time_col);
        result.min_ts = scalar_time_to_i64(*min_scalar, time_col.type());
        result.max_ts = scalar_time_to_i64(*max_scalar, time_col.type());
        result.ts_unit = is_timestamp_type(time_col.type())
                             ? time_unit_from_type(time_col.type())
                             : state->options.output_time_range_unit;
      } else {
        result.min_ts = 0;
        result.max_ts = 0;
        result.ts_unit = state->options.output_time_range_unit;
      }

      result.parquet_file_size =
          static_cast<uint64_t>(std::filesystem::file_size(output_path));
      written += 1;
    }

    sws->parquet_outputs_written = written;
    auto t_end = std::chrono::steady_clock::now();
    sws->parquet_profile.write_ms = ms_write;
    // total_ms will be set by finish based on overall wall clock
  } catch (...) {
    sws->parquet_exception = std::current_exception();
  }
}

StreamingWriteHandle gpu_job_start_streaming_write(
    GpuCompactionJob job,
    const GpuCompactionOutput* outputs,
    size_t num_outputs,
    uint32_t row_group_size,
    char* err_buf,
    size_t err_buf_len) {
  try {
    if (!job || !outputs || num_outputs == 0) {
      write_error(err_buf, err_buf_len, "invalid arguments");
      return nullptr;
    }
    auto* state = static_cast<GpuCompactionJobState*>(job);

    // Build concatenated table from segment results.
    std::vector<cudf::table_view> all_views;
    {
      std::lock_guard<std::mutex> lock(state->mutex);
      for (auto& t : state->segment_results) {
        if (t) all_views.push_back(t->view());
      }
    }
    if (all_views.empty()) {
      write_error(err_buf, err_buf_len, "no results to write");
      return nullptr;
    }

    auto sws = std::make_unique<StreamingWriteState>();
    sws->job_state = state;
    if (all_views.size() == 1) {
      sws->concatenated = std::make_unique<cudf::table>(all_views[0]);
    } else {
      sws->concatenated = cudf::concatenate(all_views);
    }

    sws->row_group_size = row_group_size > 0 ? row_group_size : 65536;
    sws->total_rows = static_cast<size_t>(sws->concatenated->num_rows());

    // Prepare parquet results vector.
    sws->parquet_results.resize(num_outputs);

    // Build key-value metadata.
    std::vector<std::map<std::string, std::string>> key_value_metadata;
    if (state->options.metadata_json_ptr && state->options.metadata_json_len > 0) {
      std::map<std::string, std::string> kv;
      kv.emplace("greptime:metadata",
                 std::string(reinterpret_cast<const char*>(
                                 state->options.metadata_json_ptr),
                             state->options.metadata_json_len));
      key_value_metadata.push_back(std::move(kv));
    }

    // Copy outputs for the background thread.
    std::vector<GpuCompactionOutput> outputs_copy(outputs, outputs + num_outputs);

    // Launch parquet write in background thread.
    sws->parquet_thread = std::thread(parquet_write_thread_func, sws.get(),
                                      std::move(outputs_copy),
                                      std::move(key_value_metadata));

    return sws.release();
  } catch (const std::exception& e) {
    write_error(err_buf, err_buf_len, e.what());
    return nullptr;
  }
}

int gpu_job_d2h_next_chunk(StreamingWriteHandle handle,
                           GpuD2hChunkHandle* out_chunk,
                           char* err_buf,
                           size_t err_buf_len) {
  try {
    if (!handle || !out_chunk) {
      write_error(err_buf, err_buf_len, "invalid arguments");
      return -1;
    }
    auto* sws = static_cast<StreamingWriteState*>(handle);
    *out_chunk = nullptr;

    if (sws->next_row_offset >= sws->total_rows) {
      return 1;  // No more data
    }

    size_t start = sws->next_row_offset;
    size_t end = std::min(start + sws->row_group_size, sws->total_rows);
    sws->next_row_offset = end;

    auto slices =
        cudf::slice(sws->concatenated->view(),
                    {static_cast<cudf::size_type>(start),
                     static_cast<cudf::size_type>(end)});
    if (slices.empty() || slices[0].num_rows() == 0) {
      return 1;
    }

    auto chunk = std::make_unique<D2hChunkState>();
    chunk->num_rows = slices[0].num_rows();
    auto num_cols = slices[0].num_columns();
    chunk->columns.resize(static_cast<size_t>(num_cols));

    for (size_t c = 0; c < static_cast<size_t>(num_cols); ++c) {
      chunk->columns[c] =
          d2h_copy_column(slices[0].column(static_cast<cudf::size_type>(c)),
                          sws->d2h_stream);
    }

    // Single sync after all columns' async D2H copies are submitted.
    sws->d2h_stream.synchronize();

    *out_chunk = chunk.release();
    return 0;
  } catch (const std::exception& e) {
    write_error(err_buf, err_buf_len, e.what());
    return -1;
  }
}

int gpu_job_finish_streaming_write(StreamingWriteHandle handle,
                                   GpuCompactionResult* results,
                                   size_t results_len,
                                   size_t* outputs_written,
                                   GpuCompactionProfile* profile,
                                   char* err_buf,
                                   size_t err_buf_len) {
  try {
    if (!handle) {
      write_error(err_buf, err_buf_len, "null handle");
      return -1;
    }
    auto* sws = static_cast<StreamingWriteState*>(handle);

    // Wait for parquet write thread to complete.
    if (sws->parquet_thread.joinable()) {
      sws->parquet_thread.join();
    }

    if (sws->parquet_exception) {
      std::rethrow_exception(sws->parquet_exception);
    }

    // Copy results out.
    size_t n = std::min(results_len, sws->parquet_results.size());
    std::memcpy(results, sws->parquet_results.data(),
                n * sizeof(GpuCompactionResult));
    if (outputs_written) *outputs_written = sws->parquet_outputs_written;
    if (profile) *profile = sws->parquet_profile;

    return 0;
  } catch (const std::exception& e) {
    write_error(err_buf, err_buf_len, e.what());
    return -1;
  }
}

void gpu_job_streaming_write_destroy(StreamingWriteHandle handle) {
  if (!handle) return;
  auto* sws = static_cast<StreamingWriteState*>(handle);
  if (sws->parquet_thread.joinable()) {
    sws->parquet_thread.join();
  }
  delete sws;
}

// --- D2H Chunk Accessors ---

int64_t gpu_d2h_chunk_num_rows(GpuD2hChunkHandle chunk) {
  if (!chunk) return 0;
  return static_cast<const D2hChunkState*>(chunk)->num_rows;
}

int32_t gpu_d2h_chunk_num_columns(GpuD2hChunkHandle chunk) {
  if (!chunk) return 0;
  return static_cast<int32_t>(
      static_cast<const D2hChunkState*>(chunk)->columns.size());
}

int32_t gpu_d2h_chunk_column_type(GpuD2hChunkHandle chunk, int32_t col_idx) {
  if (!chunk) return -1;
  auto* c = static_cast<const D2hChunkState*>(chunk);
  if (col_idx < 0 || static_cast<size_t>(col_idx) >= c->columns.size())
    return -1;
  return c->columns[static_cast<size_t>(col_idx)].type_id;
}

int32_t gpu_d2h_chunk_column_data(GpuD2hChunkHandle chunk, int32_t col_idx,
                                  const uint8_t** out_ptr, int64_t* out_size) {
  if (!chunk || !out_ptr || !out_size) return -1;
  auto* c = static_cast<const D2hChunkState*>(chunk);
  if (col_idx < 0 || static_cast<size_t>(col_idx) >= c->columns.size())
    return -1;
  auto& col = c->columns[static_cast<size_t>(col_idx)];
  *out_ptr = col.data.empty() ? nullptr : col.data.data();
  *out_size = static_cast<int64_t>(col.data.size());
  return 0;
}

int32_t gpu_d2h_chunk_column_null(GpuD2hChunkHandle chunk, int32_t col_idx,
                                  const uint8_t** out_ptr, int64_t* out_size) {
  if (!chunk || !out_ptr || !out_size) return -1;
  auto* c = static_cast<const D2hChunkState*>(chunk);
  if (col_idx < 0 || static_cast<size_t>(col_idx) >= c->columns.size())
    return -1;
  auto& col = c->columns[static_cast<size_t>(col_idx)];
  *out_ptr = col.null_mask.empty() ? nullptr : col.null_mask.data();
  *out_size = static_cast<int64_t>(col.null_mask.size());
  return 0;
}

int32_t gpu_d2h_chunk_column_offsets(GpuD2hChunkHandle chunk, int32_t col_idx,
                                     const int32_t** out_ptr,
                                     int64_t* out_size) {
  if (!chunk || !out_ptr || !out_size) return -1;
  auto* c = static_cast<const D2hChunkState*>(chunk);
  if (col_idx < 0 || static_cast<size_t>(col_idx) >= c->columns.size())
    return -1;
  auto& col = c->columns[static_cast<size_t>(col_idx)];
  *out_ptr = col.offsets.empty() ? nullptr : col.offsets.data();
  *out_size = static_cast<int64_t>(col.offsets.size());
  return 0;
}

void gpu_d2h_chunk_destroy(GpuD2hChunkHandle chunk) {
  delete static_cast<D2hChunkState*>(chunk);
}

// ===========================================================================
// End of Streaming D2H API
// ===========================================================================

int gpu_job_write_outputs(GpuCompactionJob job,
                          const GpuCompactionOutput* outputs,
                          size_t num_outputs,
                          GpuCompactionResult* results,
                          size_t results_len,
                          size_t* outputs_written,
                          GpuCompactionProfile* profile,
                          char* err_buf,
                          size_t err_buf_len) {
  log_debug("gpu_job_write_outputs:enter"
            " num_outputs=" + std::to_string(num_outputs) +
            " results_len=" + std::to_string(results_len));
  return gpu_job_write_outputs_impl(job,
                                    outputs,
                                    num_outputs,
                                    results,
                                    results_len,
                                    outputs_written,
                                    profile,
                                    0,
                                    nullptr,
                                    nullptr,
                                    0,
                                    nullptr,
                                    err_buf,
                                    err_buf_len);
}

int gpu_job_write_outputs_with_tag_inverted(GpuCompactionJob job,
                                            const GpuCompactionOutput* outputs,
                                            size_t num_outputs,
                                            GpuCompactionResult* results,
                                            size_t results_len,
                                            size_t* outputs_written,
                                            GpuCompactionProfile* profile,
                                            uint32_t segment_row_count,
                                            const uint32_t* dense_pk_column_ids,
                                            const uint8_t* dense_pk_indexed_mask,
                                            size_t dense_pk_num_fields,
                                            GpuTagInvertedResult* out_tag_result,
                                            char* err_buf,
                                            size_t err_buf_len) {
  log_debug("gpu_job_write_outputs_with_tag_inverted:enter"
            " num_outputs=" + std::to_string(num_outputs) +
            " results_len=" + std::to_string(results_len) +
            " segment_row_count=" + std::to_string(segment_row_count) +
            " dense_pk_num_fields=" + std::to_string(dense_pk_num_fields));
  if (segment_row_count == 0 || !out_tag_result) {
    write_error(err_buf, err_buf_len, "invalid tag inverted arguments");
    return -1;
  }
  *out_tag_result = nullptr;
  return gpu_job_write_outputs_impl(job,
                                    outputs,
                                    num_outputs,
                                    results,
                                    results_len,
                                    outputs_written,
                                    profile,
                                    segment_row_count,
                                    dense_pk_column_ids,
                                    dense_pk_indexed_mask,
                                    dense_pk_num_fields,
                                    out_tag_result,
                                    err_buf,
                                    err_buf_len);
}

int gpu_tag_inverted_export_flat(
    GpuTagInvertedResult result,
    const uint32_t** entry_column_ids,
    const uint32_t** entry_value_offsets,
    const uint32_t** entry_segment_starts,
    const uint32_t** entry_segment_counts,
    size_t* entry_len,
    const uint8_t** value_bytes,
    size_t* value_bytes_len,
    const uint32_t** segment_ids,
    size_t* segment_ids_len,
    const uint32_t** null_column_ids,
    const uint32_t** null_segment_ids,
    size_t* null_len,
    char* err_buf,
    size_t err_buf_len) {
  if (!result || !entry_column_ids || !entry_value_offsets || !entry_segment_starts ||
      !entry_segment_counts || !entry_len || !value_bytes || !value_bytes_len || !segment_ids ||
      !segment_ids_len || !null_column_ids || !null_segment_ids || !null_len) {
    write_error(err_buf, err_buf_len, "invalid arguments");
    return -1;
  }
  auto* state = static_cast<GpuTagInvertedResultState*>(result);
  *entry_column_ids = state->entry_column_ids.data();
  *entry_value_offsets = state->entry_value_offsets.data();
  *entry_segment_starts = state->entry_segment_starts.data();
  *entry_segment_counts = state->entry_segment_counts.data();
  *entry_len = state->entry_column_ids.size();
  *value_bytes = state->value_bytes.data();
  *value_bytes_len = state->value_bytes.size();
  *segment_ids = state->segment_ids.data();
  *segment_ids_len = state->segment_ids.size();
  *null_column_ids = state->null_column_ids.data();
  *null_segment_ids = state->null_segment_ids.data();
  *null_len = state->null_column_ids.size();
  return 0;
}

int gpu_tag_inverted_destroy(GpuTagInvertedResult result) {
  delete static_cast<GpuTagInvertedResultState*>(result);
  return 0;
}

int gpu_job_destroy(GpuCompactionJob job) {
  if (!job) {
    return 0;
  }
  auto* state = static_cast<GpuCompactionJobState*>(job);
  {
    std::lock_guard<std::mutex> lock(state->mutex);
    for (auto* h : state->active_computes) {
      if (h->thread.joinable()) {
        h->thread.join();
      }
      delete h;
    }
    state->active_computes.clear();
  }
  delete state;
  return 0;
}
