#pragma once

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <cstdint>
#include <memory>
#include <vector>

namespace gpu_compactor {

struct merge_and_dedup_profile {
  int64_t dict_ms = 0;
  int64_t sort_ms = 0;
  int64_t dedup_ms = 0;
  int64_t materialize_ms = 0;
  int64_t other_ms = 0;
  int64_t bucket_count = 0;
  int32_t execution_path = 0;
#ifdef GPU_COMPACTOR_KEY_ORDERING_BENCHMARK
  double synchronized_dict_ms = 0;
  double synchronized_merge_ms = 0;
  double synchronized_dedup_ms = 0;
  double synchronized_materialize_ms = 0;
#endif
};

enum class merge_backend : int32_t {
  custom = 0,
  cudf   = 1,
  packed_sort = 2,
};

struct merge_and_dedup_result {
  std::unique_ptr<cudf::table> table;
  std::unique_ptr<cudf::column> global_pk_keys;
  std::unique_ptr<cudf::column> output_global_pk_ids;
};

merge_and_dedup_result merge_and_dedup_compaction_tables(
    const std::vector<cudf::table_view>& inputs,
    cudf::size_type pk_idx,
    cudf::size_type time_idx,
    cudf::size_type seq_idx,
    cudf::size_type op_idx,
    merge_backend backend,
    merge_and_dedup_profile* profile = nullptr,
    bool retain_pk_mapping = false,
    bool merge_free = false);

}  // namespace gpu_compactor
