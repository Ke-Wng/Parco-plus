#pragma once

#include "gpu_compactor.h"
#include "merge_and_dedup.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <rmm/mr/per_device_resource.hpp>

namespace gpu_compactor::detail {

class CurrentMemoryResourceGuard {
 public:
  explicit CurrentMemoryResourceGuard(rmm::mr::device_memory_resource* resource)
      : previous_(rmm::mr::set_current_device_resource(resource)) {}
  ~CurrentMemoryResourceGuard() { rmm::mr::set_current_device_resource(previous_); }

  CurrentMemoryResourceGuard(CurrentMemoryResourceGuard const&)            = delete;
  CurrentMemoryResourceGuard& operator=(CurrentMemoryResourceGuard const&) = delete;

 private:
  rmm::mr::device_memory_resource* previous_;
};

struct GpuTagInvertedResultState {
  std::vector<uint32_t> entry_column_ids;
  std::vector<uint32_t> entry_value_offsets;
  std::vector<uint32_t> entry_segment_starts;
  std::vector<uint32_t> entry_segment_counts;
  std::vector<uint8_t> value_bytes;
  std::vector<uint32_t> segment_ids;
  std::vector<uint32_t> null_column_ids;
  std::vector<uint32_t> null_segment_ids;
};

inline constexpr int32_t MERGE_MODE_LAST_ROW = 0;
inline constexpr int32_t MERGE_BACKEND_CUSTOM = 0;

std::string from_path(const char* ptr, size_t len);
merge_backend to_merge_backend(int32_t value);
std::vector<std::string> split_lines(std::string const& value);
std::string hex_prefix(std::string const& value, size_t max_bytes = 48);
bool host_skip_optional_memcomparable_string(std::string const& data, size_t& offset);
std::optional<std::optional<std::string>> host_decode_optional_memcomparable_string(
    std::string const& data, size_t& offset);
int find_top_level_column_idx(cudf::io::table_metadata const& metadata,
                              std::string const& name);
std::string schema_info_names(cudf::io::table_metadata const& metadata);
void write_error(char* err_buf, size_t err_buf_len, std::string const& message);
void log_debug(std::string const& message);
bool is_timestamp_type(cudf::data_type type);
std::unique_ptr<cudf::scalar> make_time_scalar(int64_t value, cudf::data_type type);
std::unique_ptr<cudf::scalar> make_u64_scalar(cudf::data_type type, uint64_t value);
std::unique_ptr<cudf::scalar> make_u8_scalar(cudf::data_type type, uint8_t value);
int32_t time_unit_from_type(cudf::data_type type);
int64_t convert_time_value(int64_t value, int32_t from_unit, int32_t to_unit);
cudf::io::table_with_metadata read_table(std::string const& path);
std::unique_ptr<cudf::table> apply_time_range(cudf::table_view const& table,
                                              int time_idx,
                                              GpuCompactionOptions const* options);
std::unique_ptr<cudf::table> apply_pk_range(cudf::table_view const& table,
                                            int pk_idx,
                                            GpuPartitionKeyRange const* key_range);
std::unique_ptr<cudf::table> filter_deleted(cudf::table_view const& table,
                                            int op_idx,
                                            uint8_t delete_op_type);
uint64_t count_series(cudf::table_view const& table, int pk_idx);
std::pair<std::unique_ptr<cudf::scalar>, std::unique_ptr<cudf::scalar>> compute_minmax(
    cudf::column_view const& column);
int64_t scalar_time_to_i64(cudf::scalar const& scalar, cudf::data_type type);
void build_tag_inverted_grouped(cudf::table_view const& table,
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
                                rmm::device_async_resource_ref mr);

}  // namespace gpu_compactor::detail
