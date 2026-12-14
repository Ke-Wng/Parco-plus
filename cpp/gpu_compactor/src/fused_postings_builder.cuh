#pragma once

#include <cstdint>
#include <vector>
#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>
#include <rmm/cuda_stream_view.hpp>
#include <rmm/mr/device_memory_resource.hpp>

namespace gpu_compactor {

/// Result of fused tag inverted index building on GPU.
struct FusedTagInvertedResult {
  std::vector<uint32_t> entry_column_ids;
  std::vector<uint32_t> entry_value_offsets;
  std::vector<uint32_t> entry_segment_starts;
  std::vector<uint32_t> entry_segment_counts;
  std::vector<uint8_t> value_bytes;
  std::vector<uint32_t> segment_ids;
  std::vector<uint32_t> null_column_ids;
  std::vector<uint32_t> null_segment_ids;
};

/// Build tag inverted index postings on GPU using a fused sort+scan approach.
/// Replaces the per-column encode→sort→unique→groupby pipeline with a single
/// merged sort and a scan-based postings builder.
///
/// @param encoded_columns  Dictionary-encoded columns (one per indexed field).
/// @param dict_keys        Dictionary keys for each encoded column (string columns).
/// @param segment_ids      Segment ID for each unique (pk_key_id, segment_id) pair.
/// @param column_ids       Column ID for each indexed field.
/// @param stream           CUDA stream.
/// @param mr               Device memory resource.
FusedTagInvertedResult fused_build_tag_inverted_index(
    std::vector<cudf::column_view> const& encoded_columns,
    std::vector<cudf::column_view> const& dict_keys,
    uint32_t const* segment_ids,
    uint32_t const* column_ids,
    uint32_t row_count,
    uint32_t segment_row_count,
    rmm::cuda_stream_view stream,
    rmm::device_async_resource_ref mr);

}  // namespace gpu_compactor
