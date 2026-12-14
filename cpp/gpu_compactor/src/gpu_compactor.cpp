#include "gpu_compactor.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <deque>
#include <future>
#include <filesystem>
#include <memory>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <cuda_runtime_api.h>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/device_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>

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
#include <cudf/io/parquet.hpp>
#include <cudf/io/config_utils.hpp>
#include <cudf/io/data_sink.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/interop.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/sorting.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/merge.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/wrappers/timestamps.hpp>
#include <kvikio/cufile/driver.hpp>
#include <kvikio/defaults.hpp>
#include <kvikio/file_handle.hpp>

#include <arrow/c/abi.h>
#include <arrow/c/bridge.h>
#include <arrow/io/memory.h>
#include <arrow/ipc/writer.h>
#include <arrow/record_batch.h>
#include <arrow/buffer.h>

#include "merge_and_dedup.hpp"
#include "decode_memcomparable.cuh"
#include "fused_postings_builder.cuh"
#include "gpu_compactor_internal.hpp"

namespace gpu_compactor::detail {

struct PathView {
  std::string str;
};

std::string from_path(const char* ptr, size_t len) {
  if (!ptr || len == 0) {
    return {};
  }
  return std::string(ptr, len);
}

gpu_compactor::merge_backend to_merge_backend(int32_t value) {
  switch (value) {
    case 0: return gpu_compactor::merge_backend::custom;
    case 1: return gpu_compactor::merge_backend::cudf;
    case 2: return gpu_compactor::merge_backend::packed_sort;
    default: throw std::runtime_error("invalid GPU merge backend");
  }
}

std::vector<std::string> split_lines(std::string const& s) {
  std::vector<std::string> out;
  size_t start = 0;
  while (start <= s.size()) {
    size_t pos = s.find('\n', start);
    if (pos == std::string::npos) {
      out.emplace_back(s.substr(start));
      break;
    }
    out.emplace_back(s.substr(start, pos - start));
    start = pos + 1;
  }
  return out;
}

std::string hex_prefix(std::string const& value, size_t max_bytes) {
  static char const* kHex = "0123456789abcdef";
  auto const limit = std::min(value.size(), max_bytes);
  std::string out;
  out.reserve(limit * 2);
  for (size_t i = 0; i < limit; ++i) {
    auto byte = static_cast<unsigned char>(value[i]);
    out.push_back(kHex[byte >> 4]);
    out.push_back(kHex[byte & 0x0f]);
  }
  return out;
}

bool host_skip_optional_memcomparable_string(
    std::string const& data, size_t& offset) {
  if (offset >= data.size()) return false;
  auto present = static_cast<uint8_t>(data[offset++]);
  if (present == 0) return true;
  if (present != 1) return false;
  if (offset >= data.size()) return false;
  auto non_empty = static_cast<uint8_t>(data[offset++]);
  if (non_empty == 0) return true;
  if (non_empty != 1) return false;
  while (true) {
    if (offset + 9 > data.size()) return false;
    auto marker = static_cast<uint8_t>(data[offset + 8]);
    offset += 9;
    if (marker >= 1 && marker <= 8) return true;
    if (marker == 9) continue;
    return false;
  }
}

std::optional<std::optional<std::string>> host_decode_optional_memcomparable_string(
    std::string const& data, size_t& offset) {
  if (offset >= data.size()) return std::nullopt;
  auto present = static_cast<uint8_t>(data[offset++]);
  if (present == 0) return std::optional<std::string>{std::nullopt};
  if (present != 1) return std::nullopt;
  if (offset >= data.size()) return std::nullopt;
  auto non_empty = static_cast<uint8_t>(data[offset++]);
  if (non_empty == 0) return std::optional<std::string>{std::string{}};
  if (non_empty != 1) return std::nullopt;
  std::string out;
  while (true) {
    if (offset + 9 > data.size()) return std::nullopt;
    auto marker = static_cast<uint8_t>(data[offset + 8]);
    auto chunk_bytes = (marker >= 1 && marker <= 8) ? marker : 8;
    out.append(data.data() + offset, data.data() + offset + chunk_bytes);
    offset += 9;
    if (marker >= 1 && marker <= 8) return std::optional<std::string>{std::move(out)};
    if (marker == 9) continue;
    return std::nullopt;
  }
}

int find_top_level_column_idx(cudf::io::table_metadata const& metadata,
                              std::string const& name) {
  for (size_t i = 0; i < metadata.schema_info.size(); ++i) {
    if (metadata.schema_info[i].name == name) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

std::string schema_info_names(cudf::io::table_metadata const& metadata) {
  std::string out = "[";
  for (size_t i = 0; i < metadata.schema_info.size(); ++i) {
    if (i > 0) {
      out += ",";
    }
    out += metadata.schema_info[i].name;
  }
  out += "]";
  return out;
}

void write_error(char* err_buf, size_t err_buf_len, const std::string& msg) {
  std::cerr << "[GPU_COMPACTOR_ERROR] " << msg << std::endl;
  if (!err_buf || err_buf_len == 0) {
    return;
  }
  std::strncpy(err_buf, msg.c_str(), err_buf_len - 1);
  err_buf[err_buf_len - 1] = '\0';
}

void log_debug(std::string const& msg) {
  if (std::getenv("GPU_COMPACTOR_DEBUG") == nullptr) { return; }
  std::cerr << "[GPU_COMPACTOR_DEBUG] " << msg << std::endl;
}

bool is_timestamp_type(cudf::data_type type) {
  switch (type.id()) {
    case cudf::type_id::TIMESTAMP_DAYS:
    case cudf::type_id::TIMESTAMP_SECONDS:
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      return true;
    default:
      return false;
  }
}

std::unique_ptr<cudf::scalar> make_time_scalar(int64_t value, cudf::data_type type) {
  std::unique_ptr<cudf::scalar> scalar =
      is_timestamp_type(type) ? cudf::make_timestamp_scalar(type)
                              : cudf::make_numeric_scalar(type);

  switch (type.id()) {
    case cudf::type_id::TIMESTAMP_SECONDS: {
      auto* typed = dynamic_cast<cudf::scalar_type_t<cudf::timestamp_s>*>(scalar.get());
      CUDF_EXPECTS(typed != nullptr, "dynamic_cast to timestamp_s failed");
      typed->set_value(cudf::timestamp_s{cudf::duration_s{value}});
      return scalar;
    }
    case cudf::type_id::TIMESTAMP_MILLISECONDS: {
      auto* typed = dynamic_cast<cudf::scalar_type_t<cudf::timestamp_ms>*>(scalar.get());
      CUDF_EXPECTS(typed != nullptr, "dynamic_cast to timestamp_ms failed");
      typed->set_value(cudf::timestamp_ms{cudf::duration_ms{value}});
      return scalar;
    }
    case cudf::type_id::TIMESTAMP_MICROSECONDS: {
      auto* typed = dynamic_cast<cudf::scalar_type_t<cudf::timestamp_us>*>(scalar.get());
      CUDF_EXPECTS(typed != nullptr, "dynamic_cast to timestamp_us failed");
      typed->set_value(cudf::timestamp_us{cudf::duration_us{value}});
      return scalar;
    }
    case cudf::type_id::TIMESTAMP_NANOSECONDS: {
      auto* typed = dynamic_cast<cudf::scalar_type_t<cudf::timestamp_ns>*>(scalar.get());
      CUDF_EXPECTS(typed != nullptr, "dynamic_cast to timestamp_ns failed");
      typed->set_value(cudf::timestamp_ns{cudf::duration_ns{value}});
      return scalar;
    }
    case cudf::type_id::INT64: {
      auto* typed = dynamic_cast<cudf::scalar_type_t<int64_t>*>(scalar.get());
      CUDF_EXPECTS(typed != nullptr, "dynamic_cast to int64_t failed");
      typed->set_value(value);
      return scalar;
    }
    case cudf::type_id::INT32: {
      auto* typed = dynamic_cast<cudf::scalar_type_t<int32_t>*>(scalar.get());
      CUDF_EXPECTS(typed != nullptr, "dynamic_cast to int32_t failed");
      typed->set_value(static_cast<int32_t>(value));
      return scalar;
    }
    default:
      CUDF_FAIL("unsupported time column type");
  }
}

std::unique_ptr<cudf::scalar> make_u64_scalar(cudf::data_type type, uint64_t value) {
  auto scalar = cudf::make_numeric_scalar(type);
  switch (type.id()) {
    case cudf::type_id::UINT64: {
      auto* typed = dynamic_cast<cudf::scalar_type_t<uint64_t>*>(scalar.get());
      CUDF_EXPECTS(typed != nullptr, "dynamic_cast to uint64_t failed");
      typed->set_value(value);
      return scalar;
    }
    case cudf::type_id::INT64: {
      auto* typed = dynamic_cast<cudf::scalar_type_t<int64_t>*>(scalar.get());
      CUDF_EXPECTS(typed != nullptr, "dynamic_cast to int64_t failed");
      typed->set_value(static_cast<int64_t>(value));
      return scalar;
    }
    default:
      CUDF_FAIL("unsupported sequence column type");
  }
}

std::unique_ptr<cudf::scalar> make_u8_scalar(cudf::data_type type, uint8_t value) {
  auto scalar = cudf::make_numeric_scalar(type);
  switch (type.id()) {
    case cudf::type_id::UINT8: {
      auto* typed = dynamic_cast<cudf::scalar_type_t<uint8_t>*>(scalar.get());
      CUDF_EXPECTS(typed != nullptr, "dynamic_cast to uint8_t failed");
      typed->set_value(value);
      return scalar;
    }
    case cudf::type_id::INT8: {
      auto* typed = dynamic_cast<cudf::scalar_type_t<int8_t>*>(scalar.get());
      CUDF_EXPECTS(typed != nullptr, "dynamic_cast to int8_t failed");
      typed->set_value(static_cast<int8_t>(value));
      return scalar;
    }
    default:
      CUDF_FAIL("unsupported op_type column type");
  }
}

int32_t time_unit_from_type(cudf::data_type type) {
  switch (type.id()) {
    case cudf::type_id::TIMESTAMP_SECONDS:
      return 0;
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
      return 1;
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
      return 2;
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      return 3;
    default:
      return 1;
  }
}

int64_t convert_time_value(int64_t value, int32_t from_unit, int32_t to_unit) {
  if (from_unit == to_unit) {
    return value;
  }
  auto unit_den = [](int32_t unit) -> int64_t {
    switch (unit) {
      case 0:
        return 1;          // second
      case 1:
        return 1000;       // millisecond
      case 2:
        return 1000000;    // microsecond
      case 3:
        return 1000000000; // nanosecond
      default:
        return 1000;
    }
  };
  int64_t from_den = unit_den(from_unit);
  int64_t to_den = unit_den(to_unit);
  __int128 tmp = static_cast<__int128>(value) * to_den;
  return static_cast<int64_t>(tmp / from_den);
}

cudf::io::table_with_metadata read_table(const std::string& path) {
  // Preserve the embedded Arrow binary/dictionary schema for primary keys.
  auto opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{path})
                  .use_arrow_schema(true)
                  .build();
  return cudf::io::read_parquet(opts);
}

std::unique_ptr<cudf::table> apply_time_range(const cudf::table_view& table,
                                              int time_idx,
                                              const GpuCompactionOptions* options) {
  if (!options || options->has_output_time_range == 0) {
    return std::make_unique<cudf::table>(table);
  }

  auto time_col = table.column(time_idx);
  auto time_type = time_col.type();
  int32_t time_unit = is_timestamp_type(time_type) ? time_unit_from_type(time_type)
                                                   : options->output_time_range_unit;

  std::unique_ptr<cudf::column> mask;
  if (options->has_output_time_range_start) {
    auto start_value = convert_time_value(options->output_time_range_start,
                                          options->output_time_range_unit,
                                          time_unit);
    auto start_scalar = make_time_scalar(start_value, time_type);
    mask = cudf::binary_operation(
        time_col, *start_scalar, cudf::binary_operator::GREATER_EQUAL,
        cudf::data_type{cudf::type_id::BOOL8});
  }
  if (options->has_output_time_range_end) {
    auto end_value = convert_time_value(options->output_time_range_end,
                                        options->output_time_range_unit,
                                        time_unit);
    auto end_scalar = make_time_scalar(end_value, time_type);
    auto end_mask = cudf::binary_operation(
        time_col, *end_scalar, cudf::binary_operator::LESS,
        cudf::data_type{cudf::type_id::BOOL8});
    if (mask) {
      auto combined = cudf::binary_operation(
          mask->view(), end_mask->view(), cudf::binary_operator::LOGICAL_AND,
          cudf::data_type{cudf::type_id::BOOL8});
      mask = std::move(combined);
    } else {
      mask = std::move(end_mask);
    }
  }

  if (!mask) {
    return std::make_unique<cudf::table>(table);
  }
  return cudf::apply_boolean_mask(table, mask->view());
}

std::unique_ptr<cudf::table> apply_pk_range(
    const cudf::table_view& table,
    int pk_idx,
    const GpuPartitionKeyRange* key_range) {
  if (!key_range || (key_range->has_start == 0 && key_range->has_end == 0) ||
      table.num_rows() == 0) {
    return std::make_unique<cudf::table>(table);
  }

  auto const pk_col = table.column(pk_idx);
  std::unique_ptr<cudf::column> decoded_pk;
  cudf::column_view comparable_pk = pk_col;
  if (cudf::is_dictionary(pk_col.type())) {
    decoded_pk = cudf::dictionary::decode(cudf::dictionary_column_view(pk_col));
    comparable_pk = decoded_pk->view();
  }
  CUDF_EXPECTS(comparable_pk.type().id() == cudf::type_id::STRING,
               "partition PK filter requires STRING or dictionary<STRING> PK");

  std::unique_ptr<cudf::column> mask;
  if (key_range->has_start != 0) {
    CUDF_EXPECTS(key_range->start_ptr != nullptr || key_range->start_len == 0,
                 "invalid partition PK start pointer");
    auto const start_view = std::string_view(
        reinterpret_cast<const char*>(key_range->start_ptr), key_range->start_len);
    auto start_scalar = cudf::string_scalar(start_view);
    mask = cudf::binary_operation(comparable_pk,
                                  start_scalar,
                                  cudf::binary_operator::GREATER_EQUAL,
                                  cudf::data_type{cudf::type_id::BOOL8});
  }
  if (key_range->has_end != 0) {
    CUDF_EXPECTS(key_range->end_ptr != nullptr || key_range->end_len == 0,
                 "invalid partition PK end pointer");
    auto const end_view = std::string_view(
        reinterpret_cast<const char*>(key_range->end_ptr), key_range->end_len);
    auto end_scalar = cudf::string_scalar(end_view);
    auto end_mask = cudf::binary_operation(comparable_pk,
                                           end_scalar,
                                           cudf::binary_operator::LESS,
                                           cudf::data_type{cudf::type_id::BOOL8});
    mask = mask ? cudf::binary_operation(mask->view(),
                                         end_mask->view(),
                                         cudf::binary_operator::LOGICAL_AND,
                                         cudf::data_type{cudf::type_id::BOOL8})
                : std::move(end_mask);
  }

  return mask ? cudf::apply_boolean_mask(table, mask->view())
              : std::make_unique<cudf::table>(table);
}

std::unique_ptr<cudf::table> filter_deleted(const cudf::table_view& table,
                                            int op_idx,
                                            uint8_t delete_op_type) {
  auto op_col = table.column(op_idx);
  auto delete_scalar = make_u8_scalar(op_col.type(), delete_op_type);
  auto mask = cudf::binary_operation(
      op_col, *delete_scalar, cudf::binary_operator::NOT_EQUAL,
      cudf::data_type{cudf::type_id::BOOL8});
  return cudf::apply_boolean_mask(table, mask->view());
}

uint64_t count_series(const cudf::table_view& table, int pk_idx) {
  auto num_rows = table.num_rows();
  if (num_rows == 0) {
    return 0;
  }
  auto pk_col = table.column(pk_idx);
  auto count = cudf::unique_count(
      pk_col, cudf::null_policy::INCLUDE, cudf::nan_policy::NAN_IS_VALID);
  return static_cast<uint64_t>(count);
}

std::pair<std::unique_ptr<cudf::scalar>, std::unique_ptr<cudf::scalar>> compute_minmax(
    cudf::column_view const& col) {
  return cudf::minmax(col);
}

int64_t scalar_time_to_i64(cudf::scalar const& scalar, cudf::data_type type) {
  switch (type.id()) {
    case cudf::type_id::TIMESTAMP_SECONDS:
      return dynamic_cast<cudf::scalar_type_t<cudf::timestamp_s> const&>(scalar)
          .value()
          .time_since_epoch()
          .count();
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
      return dynamic_cast<cudf::scalar_type_t<cudf::timestamp_ms> const&>(scalar)
          .value()
          .time_since_epoch()
          .count();
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
      return dynamic_cast<cudf::scalar_type_t<cudf::timestamp_us> const&>(scalar)
          .value()
          .time_since_epoch()
          .count();
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      return dynamic_cast<cudf::scalar_type_t<cudf::timestamp_ns> const&>(scalar)
          .value()
          .time_since_epoch()
          .count();
    case cudf::type_id::INT64:
      return dynamic_cast<cudf::scalar_type_t<int64_t> const&>(scalar).value();
    case cudf::type_id::INT32:
      return static_cast<int64_t>(
          dynamic_cast<cudf::scalar_type_t<int32_t> const&>(scalar).value());
    default:
      CUDF_FAIL("unsupported time scalar type");
  }
}

}  // namespace gpu_compactor::detail

using namespace gpu_compactor::detail;

int gpu_compact_arrow_stream_run(ArrowArrayStream* input_stream,
                                 const GpuCompactionOptions* options,
                                 ArrowSchema* out_schema,
                                 ArrowArray* out_array,
                                 GpuCompactionResult* result,
                                 GpuCompactionProfile* profile,
                                 char* err_buf,
                                 size_t err_buf_len) {
  try {
    auto t_start = std::chrono::steady_clock::now();
    int64_t ms_read = 0;
    int64_t ms_dict = 0;
    int64_t ms_sort = 0;
    int64_t ms_dedup = 0;
    int64_t ms_materialize = 0;
    int64_t ms_write = 0;
    if (!input_stream || !options || !out_schema || !out_array || !result) {
      write_error(err_buf, err_buf_len, "invalid arguments");
      return -1;
    }
    if (options->flat_format != 0) {
      write_error(err_buf, err_buf_len, "flat_format is not supported");
      return -1;
    }

    ArrowArrayStream local_stream = *input_stream;
    input_stream->release = nullptr;
    auto t_r0 = std::chrono::steady_clock::now();
    auto input_table = cudf::from_arrow_stream(&local_stream);
    auto t_r1 = std::chrono::steady_clock::now();
    auto read_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t_r1 - t_r0).count();
    ms_read += read_ms;

    int num_cols = input_table->num_columns();
    if (num_cols < 4) {
      write_error(err_buf, err_buf_len, "invalid arrow schema");
      return -1;
    }
    int time_idx = num_cols - 4;
    int pk_idx = num_cols - 3;
    int seq_idx = num_cols - 2;
    int op_idx = num_cols - 1;
    assert(options->append_mode == 0);
    if (options->append_mode != 0) {
      write_error(err_buf, err_buf_len,
                  "gpu compactor only supports append_mode = false");
      return -1;
    }
    assert(options->merge_mode == MERGE_MODE_LAST_ROW);
    if (options->merge_mode != MERGE_MODE_LAST_ROW) {
      write_error(err_buf, err_buf_len,
                  "gpu compactor only supports last_row merge mode");
      return -1;
    }

    auto ranged = apply_time_range(input_table->view(), time_idx, options);
    std::vector<cudf::table_view> views{ranged->view()};
    gpu_compactor::merge_and_dedup_profile merge_profile{};
    auto deduped_result = gpu_compactor::merge_and_dedup_compaction_tables(
        views,
        pk_idx,
        time_idx,
        seq_idx,
        op_idx,
        to_merge_backend(options->merge_backend),
        &merge_profile);
    auto deduped = std::move(deduped_result.table);
    auto merged_rows = deduped->num_rows();
    ms_dict += merge_profile.dict_ms;
    ms_sort += merge_profile.sort_ms;
    ms_dedup += merge_profile.dedup_ms;
    ms_materialize += merge_profile.materialize_ms;

    std::unique_ptr<cudf::table> filtered = std::move(deduped);
    if (options->filter_deleted) {
      auto t_f0 = std::chrono::steady_clock::now();
      filtered = filter_deleted(filtered->view(), op_idx, options->delete_op_type);
      auto t_f1 = std::chrono::steady_clock::now();
      ms_materialize += std::chrono::duration_cast<std::chrono::milliseconds>(t_f1 - t_f0).count();
    }
    if (options->has_output_time_range != 0 && filtered->num_rows() == 0 &&
        merged_rows > 0) {
      auto time_col = ranged->view().column(time_idx);
      auto [min_scalar, max_scalar] = compute_minmax(time_col);
      write_error(
          err_buf, err_buf_len,
          "all rows filtered after time range; time_type_id=" +
              std::to_string(static_cast<int>(time_col.type().id())) +
              ", input_min=" + std::to_string(scalar_time_to_i64(*min_scalar, time_col.type())) +
              ", input_max=" + std::to_string(scalar_time_to_i64(*max_scalar, time_col.type())) +
              ", start=" + std::to_string(options->output_time_range_start) +
              ", end=" + std::to_string(options->output_time_range_end) +
              ", unit=" + std::to_string(options->output_time_range_unit));
      return -1;
    }

    auto metadata = cudf::interop::get_table_metadata(filtered->view());
    auto schema = cudf::to_arrow_schema(filtered->view(), metadata);
    auto host_array = cudf::to_arrow_host(filtered->view());
    if (host_array->device_type != ARROW_DEVICE_CPU) {
      write_error(err_buf, err_buf_len, "output ArrowDeviceArray is not on CPU");
      return -1;
    }

    *out_schema = *schema;
    *out_array = host_array->array;
    schema->release = nullptr;
    host_array->array.release = nullptr;

    result->parquet_file_size = 0;
    result->index_file_size = 0;
    result->num_rows = static_cast<uint64_t>(filtered->num_rows());
    auto const total_rows = static_cast<uint64_t>(filtered->num_rows());
    auto const rg_size    = std::max<uint64_t>(1, options->row_group_size);
    result->num_row_groups =
        total_rows == 0 ? 0 : (total_rows + rg_size - 1) / rg_size;
    result->num_series = count_series(filtered->view(), pk_idx);
    result->available_index_mask = 0;

    if (filtered->num_rows() > 0) {
      auto time_col = filtered->view().column(time_idx);
      auto [min_scalar, max_scalar] = compute_minmax(time_col);
      result->min_ts = scalar_time_to_i64(*min_scalar, time_col.type());
      result->max_ts = scalar_time_to_i64(*max_scalar, time_col.type());
      result->ts_unit = is_timestamp_type(time_col.type())
                            ? time_unit_from_type(time_col.type())
                            : options->output_time_range_unit;
    } else {
      result->min_ts = 0;
      result->max_ts = 0;
      result->ts_unit = options->output_time_range_unit;
    }

    auto t_end = std::chrono::steady_clock::now();
    auto total_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();
    ms_write = total_ms - ms_read - ms_dict - ms_sort - ms_dedup - ms_materialize;
    if (profile != nullptr) {
      profile->total_ms = total_ms;
      profile->read_ms = ms_read;
      profile->dict_ms = ms_dict;
      profile->sort_ms = ms_sort;
      profile->dedup_ms = ms_dedup;
      profile->materialize_ms = ms_materialize;
      profile->write_ms = ms_write;
      profile->other_ms =
          total_ms - ms_read - ms_dict - ms_sort - ms_dedup - ms_materialize - ms_write;
      profile->bucket_count = merge_profile.bucket_count;
    }

    return 0;
  } catch (const std::exception& e) {
    write_error(err_buf, err_buf_len, e.what());
    return -1;
  }
}

static int compact_cudf(const GpuCompactionInput* inputs,
                    size_t num_inputs,
                    const GpuCompactionOutput* outputs,
                    size_t num_outputs,
                    const GpuCompactionOptions* options,
                    GpuCompactionResult* results,
                    size_t results_len,
                    GpuCompactionProfile* profile,
                    size_t* outputs_written,
                    char* err_buf,
                    size_t err_buf_len,
                    const GpuRowGroupRange* selections,
                    size_t num_selections,
                    const GpuPartitionKeyRange* key_range) {
  try {
    auto t_start = std::chrono::steady_clock::now();
    int64_t ms_read = 0;
    int64_t ms_dict = 0;
    int64_t ms_sort = 0;
    int64_t ms_dedup = 0;
    int64_t ms_materialize = 0;
    int64_t ms_write = 0;

    // Check flags.
    if (!inputs || num_inputs == 0 || !outputs || num_outputs == 0 || !options ||
        !results || results_len == 0 || !outputs_written) {
      write_error(err_buf, err_buf_len, "invalid arguments");
      return -1;
    }
    if (profile) { std::memset(profile, 0, sizeof(*profile)); }
    if (options->io_mode != 0 && options->io_mode != 1) {
      throw std::runtime_error("invalid GPU I/O mode");
    }
    // Use libcudf's native file sources/sinks in both modes. Configure only
    // KvikIO compatibility; buffering and request scheduling belong to libcudf.
    cudf::io::kvikio_integration::set_up_kvikio();
    kvikio::defaults::set_compat_mode(options->io_mode == 0
                                        ? kvikio::CompatMode::OFF
                                        : kvikio::CompatMode::ON);
    assert(options->append_mode == 0);
    if (options->append_mode != 0) {
      write_error(err_buf, err_buf_len,
                  "gpu compactor only supports append_mode = false");
      return -1;
    }
    assert(options->merge_mode == MERGE_MODE_LAST_ROW);
    if (options->merge_mode != MERGE_MODE_LAST_ROW) {
      write_error(err_buf, err_buf_len,
                  "gpu compactor only supports last_row merge mode");
      return -1;
    }
    if (options->flat_format != 0) {
      write_error(err_buf, err_buf_len, "flat_format is not supported");
      return -1;
    }

    // Bound generic cuDF allocations without an Ours transport reservation.
    // Inputs are materialized as one chunk; this baseline has no Ours planner.
    size_t free_memory = 0, total_memory = 0;
    CUDF_CUDA_TRY(cudaMemGetInfo(&free_memory, &total_memory));
    auto const budget = options->memory_budget_bytes == 0
                            ? free_memory
                            : std::min<uint64_t>(free_memory, options->memory_budget_bytes);
    rmm::mr::limiting_resource_adaptor<rmm::mr::device_memory_resource> limited(
        rmm::mr::get_current_device_resource(), budget);
    CurrentMemoryResourceGuard memory_guard(&limited);

    // Setup.
    std::vector<cudf::table_view> views;
    std::vector<std::unique_ptr<cudf::table>> owned_tables;
    owned_tables.reserve(num_inputs);
    int time_idx = -1;
    int pk_idx = -1;
    int seq_idx = -1;
    int op_idx = -1;
    std::string time_col_name = from_path(
        reinterpret_cast<const char*>(options->time_index_column_name_ptr),
        options->time_index_column_name_len);
    auto output_column_names_raw = from_path(
        reinterpret_cast<const char*>(options->output_column_names_ptr),
        options->output_column_names_len);
    auto output_column_names = split_lines(output_column_names_raw);
    std::vector<std::optional<bool>> output_column_nullability;
    output_column_nullability.reserve(output_column_names.size());
    if (time_col_name.empty()) {
      write_error(err_buf, err_buf_len, "time index column name is empty");
      return -1;
    }
    if (output_column_names.empty()) {
      write_error(err_buf, err_buf_len, "output column names are empty");
      return -1;
    }

    // Read file and filter out files by the time range.
    for (size_t i = 0; i < num_inputs; ++i) {
      auto path = from_path(inputs[i].path_ptr, inputs[i].path_len);
      auto t_r0 = std::chrono::steady_clock::now();
      auto builder = cudf::io::parquet_reader_options::builder(cudf::io::source_info{path})
                         .use_arrow_schema(true);
      if (selections) {
        std::vector<cudf::size_type> row_groups;
        for (size_t j = 0; j < num_selections; ++j) {
          auto const& selection = selections[j];
          if (selection.input_index != i) { continue; }
          for (uint32_t rg = 0; rg < selection.row_group_count; ++rg) {
            row_groups.push_back(selection.row_group_start + rg);
          }
        }
        if (row_groups.empty()) { continue; }
        builder.row_groups({row_groups});
      }
      auto table_with_meta = cudf::io::read_parquet(builder.build());
      auto t_r1 = std::chrono::steady_clock::now();
      auto read_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(t_r1 - t_r0).count();
      ms_read += read_ms;

      auto const& metadata = table_with_meta.metadata;
      auto table = std::move(table_with_meta.tbl);
      auto num_cols = table->num_columns();
      if (num_cols < 4) {
        write_error(err_buf, err_buf_len, "invalid parquet schema");
        return -1;
      }
      if (views.empty()) {
        time_idx = find_top_level_column_idx(metadata, time_col_name);
        pk_idx   = find_top_level_column_idx(metadata, "__primary_key");
        seq_idx  = find_top_level_column_idx(metadata, "__sequence");
        op_idx   = find_top_level_column_idx(metadata, "__op_type");
        if (time_idx < 0 || pk_idx < 0 || seq_idx < 0 || op_idx < 0) {
          write_error(err_buf, err_buf_len,
                      "failed to resolve compaction columns from parquet schema: names=" +
                          schema_info_names(metadata) + ", time_col=" + time_col_name);
          return -1;
        }
        if (metadata.schema_info.size() != output_column_names.size()) {
          write_error(err_buf,
                      err_buf_len,
                      "input/output schema column count mismatch: actual=" +
                          std::to_string(metadata.schema_info.size()) + ", expected=" +
                          std::to_string(output_column_names.size()));
          return -1;
        }
        output_column_nullability.clear();
        output_column_nullability.reserve(metadata.schema_info.size());
        for (auto const& column_info : metadata.schema_info) {
          output_column_nullability.push_back(column_info.is_nullable);
        }
      }
      if (time_idx >= num_cols || pk_idx >= num_cols || seq_idx >= num_cols || op_idx >= num_cols) {
        write_error(err_buf, err_buf_len, "resolved compaction index out of range");
        return -1;
      }

      if (inputs[i].has_override_sequence != 0 && table->num_rows() > 0) {
        auto seq_col = table->view().column(static_cast<cudf::size_type>(seq_idx));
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
          cols[seq_idx] = std::move(new_seq_col);
          table = std::make_unique<cudf::table>(std::move(cols));
        }
      }

      if (key_range && (key_range->has_start || key_range->has_end)) {
        table = apply_pk_range(table->view(), pk_idx, key_range);
      }
      auto filtered = apply_time_range(table->view(), time_idx, options);
      views.push_back(filtered->view());
      owned_tables.push_back(std::move(filtered));
    }

    if (views.empty()) {
      write_error(err_buf, err_buf_len, "no input tables");
      return -1;
    }

    gpu_compactor::merge_and_dedup_profile merge_profile{};
    auto deduped_result = gpu_compactor::merge_and_dedup_compaction_tables(
        views,
        pk_idx,
        time_idx,
        seq_idx,
        op_idx,
        to_merge_backend(options->merge_backend),
        &merge_profile);
    auto deduped = std::move(deduped_result.table);
    ms_dict += merge_profile.dict_ms;
    ms_sort += merge_profile.sort_ms;
    ms_dedup += merge_profile.dedup_ms;
    ms_materialize += merge_profile.materialize_ms;
    owned_tables.clear();
    views.clear();

    // filter deleted
    std::unique_ptr<cudf::table> filtered = std::move(deduped);
    if (options->filter_deleted) {
      auto t_f0 = std::chrono::steady_clock::now();
      filtered = filter_deleted(filtered->view(), op_idx, options->delete_op_type);
      auto t_f1 = std::chrono::steady_clock::now();
      ms_materialize += std::chrono::duration_cast<std::chrono::milliseconds>(t_f1 - t_f0).count();
    }

    std::vector<std::map<std::string, std::string>> key_value_metadata;
    if (options->metadata_json_ptr && options->metadata_json_len > 0) {
      std::map<std::string, std::string> kv;
      kv.emplace("greptime:metadata",
                 std::string(reinterpret_cast<const char*>(options->metadata_json_ptr),
                             options->metadata_json_len));
      key_value_metadata.push_back(std::move(kv));
    }

    size_t output_cap = std::min(num_outputs, results_len);
    auto out_rows = filtered->num_rows();
    size_t chunk_size = output_cap > 0 ? (out_rows + output_cap - 1) / output_cap : 0;
    size_t written = 0;

    for (size_t i = 0; i < output_cap; ++i) {
      size_t start = i * chunk_size;
      if (start >= static_cast<size_t>(out_rows)) {
        break;
      }
      size_t end = std::min(start + chunk_size, static_cast<size_t>(out_rows));
      auto slices = cudf::slice(filtered->view(),
                                {static_cast<cudf::size_type>(start),
                                 static_cast<cudf::size_type>(end)});
      if (slices.empty() || slices[0].num_rows() == 0) {
        break;
      }

      auto output_path =
          from_path(outputs[i].parquet_path_ptr, outputs[i].parquet_path_len);
      auto output_meta = cudf::io::table_input_metadata{slices[0]};
      if (output_meta.column_metadata.size() != output_column_names.size()) {
        write_error(err_buf,
                    err_buf_len,
                    "output column count mismatch: actual=" +
                        std::to_string(output_meta.column_metadata.size()) +
                        ", expected=" + std::to_string(output_column_names.size()));
        return -1;
      }
      for (size_t col = 0; col < output_meta.column_metadata.size(); ++col) {
        output_meta.column_metadata[col].set_name(output_column_names[col]);
        if (col < output_column_nullability.size() && output_column_nullability[col].has_value()) {
          output_meta.column_metadata[col].set_nullability(*output_column_nullability[col]);
        }
        if (static_cast<int>(col) == pk_idx) {
          output_meta.column_metadata[col].set_output_as_binary(true);
        }
      }
      auto builder = cudf::io::parquet_writer_options::builder(
                         cudf::io::sink_info{output_path}, slices[0])
                         .row_group_size_rows(
                             static_cast<cudf::size_type>(options->row_group_size))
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
      auto const rg_size = std::max<uint64_t>(1, options->row_group_size);
      result.num_row_groups =
          slice_rows == 0 ? 0 : (static_cast<uint64_t>(slice_rows) + rg_size - 1) / rg_size;
      result.num_series = count_series(slices[0], pk_idx);
      result.available_index_mask = 0;
      result.index_file_size = 0;

      if (slice_rows > 0) {
        auto time_col = slices[0].column(time_idx);
        auto [min_scalar, max_scalar] = compute_minmax(time_col);
        result.min_ts = scalar_time_to_i64(*min_scalar, time_col.type());
        result.max_ts = scalar_time_to_i64(*max_scalar, time_col.type());
        result.ts_unit = is_timestamp_type(time_col.type())
                             ? time_unit_from_type(time_col.type())
                             : options->output_time_range_unit;
      } else {
        result.min_ts = 0;
        result.max_ts = 0;
        result.ts_unit = options->output_time_range_unit;
      }

      result.parquet_file_size =
          static_cast<uint64_t>(std::filesystem::file_size(output_path));
      written += 1;
    }



    *outputs_written = written;
    auto t_end = std::chrono::steady_clock::now();
    auto total_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();
    auto other_ms =
        total_ms - ms_read - ms_dict - ms_sort - ms_dedup - ms_materialize - ms_write;
    if (profile != nullptr) {
      profile->total_ms = total_ms;
      profile->read_ms = ms_read;
      profile->dict_ms = ms_dict;
      profile->sort_ms = ms_sort;
      profile->dedup_ms = ms_dedup;
      profile->materialize_ms = ms_materialize;
      profile->write_ms = ms_write;
      profile->other_ms = other_ms;
      profile->bucket_count = merge_profile.bucket_count;
    }
    return 0;
  } catch (const std::exception& e) {
    write_error(err_buf, err_buf_len, e.what());
    return -1;
  }
}

int gpu_compact_run(const GpuCompactionInput* inputs,
                    size_t num_inputs,
                    const GpuCompactionOutput* outputs,
                    size_t num_outputs,
                    const GpuCompactionOptions* options,
                    GpuCompactionResult* results,
                    size_t results_len,
                    GpuCompactionProfile* profile,
                    size_t* outputs_written,
                    char* err_buf,
                    size_t err_buf_len) {
  return compact_cudf(inputs, num_inputs, outputs, num_outputs, options, results,
                      results_len, profile, outputs_written, err_buf, err_buf_len,
                      nullptr, 0, nullptr);
}

int gpu_compact_selected_row_groups_run(
    const GpuCompactionInput* inputs,
    size_t num_inputs,
    const GpuRowGroupRange* selections,
    size_t num_selections,
    const GpuPartitionKeyRange* key_range,
    const GpuCompactionOutput* outputs,
    size_t num_outputs,
    const GpuCompactionOptions* options,
    GpuCompactionResult* results,
    size_t results_len,
    GpuCompactionProfile* profile,
    size_t* outputs_written,
    char* err_buf,
    size_t err_buf_len) {
  if (!selections || num_selections == 0 || !key_range) {
    write_error(err_buf, err_buf_len, "missing cuDF row-group selection or key range");
    return -1;
  }
  return compact_cudf(inputs, num_inputs, outputs, num_outputs, options, results,
                      results_len, profile, outputs_written, err_buf, err_buf_len,
                      selections, num_selections, key_range);
}



int gpu_memory_info(uint64_t* free_bytes,
                    uint64_t* total_bytes,
                    char* err_buf,
                    size_t err_buf_len) {
  if (!free_bytes || !total_bytes) {
    if (err_buf && err_buf_len > 0) {
      std::strncpy(err_buf, "invalid GPU memory info arguments", err_buf_len - 1);
      err_buf[err_buf_len - 1] = '\0';
    }
    return -1;
  }
  size_t free_value = 0;
  size_t total_value = 0;
  auto const status = cudaMemGetInfo(&free_value, &total_value);
  if (status != cudaSuccess) {
    if (err_buf && err_buf_len > 0) {
      std::strncpy(err_buf, cudaGetErrorString(status), err_buf_len - 1);
      err_buf[err_buf_len - 1] = '\0';
    }
    return -1;
  }
  *free_bytes = free_value;
  *total_bytes = total_value;
  return 0;
}

void gpu_compaction_aux_bytes_per_row(uint32_t packed_key_bytes,
                                      uint64_t* merge_free_bytes,
                                      uint64_t* merge_required_bytes) {
  constexpr uint64_t survivor_index = sizeof(int32_t);
  if (merge_free_bytes) { *merge_free_bytes = survivor_index; }
  if (merge_required_bytes) {
    *merge_required_bytes = 2 * (packed_key_bytes + sizeof(int32_t));
  }
}
