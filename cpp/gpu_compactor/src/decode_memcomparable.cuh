#pragma once

#include <cstdint>
#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>
#include <rmm/cuda_stream_view.hpp>
#include <rmm/mr/device_memory_resource.hpp>

namespace gpu_compactor {

/// Result of GPU-side memcomparable decode: one string column per indexed field.
struct GpuDecodedTags {
  /// num_indexed columns, each with num_keys rows.
  std::vector<std::unique_ptr<cudf::column>> columns;
};

/// Independent PK dictionary rebuilt from an already sorted output column.
struct GpuSortedPkMap {
  std::unique_ptr<cudf::column> keys;
  std::unique_ptr<cudf::column> ids;
};

/// Build ordered unique PK keys and per-row IDs without sorting all PK rows.
/// The input must be STRING and ordered by the encoded PK byte representation.
GpuSortedPkMap gpu_build_sorted_pk_map(
    cudf::column_view const& pk,
    rmm::cuda_stream_view stream,
    rmm::device_async_resource_ref mr);

/// Decode dense PK memcomparable-encoded dictionary keys on the GPU,
/// extracting only the indexed tag fields and returning them as cuDF
/// string columns.  This replaces the CPU round-trip
/// (D2H extract -> CPU decode -> H2D upload).
///
/// @param keys            Dictionary keys column from the PK column. Supports
///                        STRING and LIST<BYTE> layouts.
/// @param indexed_positions  Device pointer to positions of indexed fields within the PK
///                           (0-based, sorted ascending).
/// @param num_indexed     Number of indexed fields.
/// @param num_fields      Total number of fields in the dense PK.
/// @param stream          CUDA stream.
/// @param mr              Device memory resource.
GpuDecodedTags gpu_decode_pk_tags(
    cudf::column_view const& keys,
    uint32_t const* indexed_positions,
    size_t num_indexed,
    size_t num_fields,
    rmm::cuda_stream_view stream,
    rmm::device_async_resource_ref mr);

}  // namespace gpu_compactor
