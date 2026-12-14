#include "fused_postings_builder.cuh"

#include <cudf/column/column_factories.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>

#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>

namespace gpu_compactor {

namespace {

void log_fused_debug(std::string const& msg) {
  if (std::getenv("GPU_COMPACTOR_DEBUG") == nullptr) { return; }
  std::cerr << "[GPU_COMPACTOR_DEBUG] " << msg << std::endl;
}

}  // namespace

// ============================================================================
// Kernels
// ============================================================================

__global__ void create_triples_kernel(
    int32_t const* const* encoded_indices,
    uint32_t const* const* null_masks,
    uint32_t const* segment_ids,
    uint32_t const* column_ids,
    int32_t num_pairs, int32_t num_indexed,
    uint32_t* out_column_ids, int32_t* out_value_indices, uint32_t* out_segment_ids,
    int32_t* non_null_count,
    uint32_t* out_null_column_ids, uint32_t* out_null_segment_ids,
    int32_t* null_count) {
  int32_t flat_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (flat_idx >= num_indexed * num_pairs) return;

  int32_t col = flat_idx / num_pairs;
  int32_t row = flat_idx % num_pairs;

  bool is_null = false;
  if (null_masks[col] != nullptr) {
    is_null = ((null_masks[col][row / 32] >> (row % 32)) & 1) == 0;
  }

  if (!is_null) {
    int32_t pos = atomicAdd(non_null_count, 1);
    out_column_ids[pos] = column_ids[col];
    out_value_indices[pos] = encoded_indices[col][row];
    out_segment_ids[pos] = segment_ids[row];
  } else {
    int32_t pos = atomicAdd(null_count, 1);
    out_null_column_ids[pos] = column_ids[col];
    out_null_segment_ids[pos] = segment_ids[row];
  }
}

__global__ void mark_group_boundaries_kernel(
    uint32_t const* sorted_column_ids, int32_t const* sorted_value_indices,
    int32_t n, int32_t* boundaries) {
  int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (i == 0) {
    boundaries[i] = 1;
  } else {
    boundaries[i] = (sorted_column_ids[i] != sorted_column_ids[i - 1]) ||
                    (sorted_value_indices[i] != sorted_value_indices[i - 1]) ? 1 : 0;
  }
}

__global__ void emit_entry_metadata_kernel(
    uint32_t const* sorted_column_ids, int32_t const* sorted_value_indices,
    int32_t const* boundaries, int32_t const* entry_indices,
    int32_t n,
    uint32_t* entry_column_ids, int32_t* entry_value_indices, uint32_t* entry_segment_starts) {
  int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || boundaries[i] != 1) return;
  int32_t entry_idx = entry_indices[i] - 1;
  entry_column_ids[entry_idx] = sorted_column_ids[i];
  entry_value_indices[entry_idx] = sorted_value_indices[i];
  entry_segment_starts[entry_idx] = static_cast<uint32_t>(i);
}

__global__ void compute_value_lengths_kernel(
    int32_t const* entry_value_indices, uint32_t const* entry_column_ids,
    int32_t total_entries,
    int32_t const* const* dict_offsets, uint32_t const* column_ids, int32_t num_indexed,
    uint32_t* value_lengths) {
  int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total_entries) return;

  uint32_t col_id = entry_column_ids[i];
  int32_t val_idx = entry_value_indices[i];

  // Linear search for column index (num_indexed is small, typically < 10)
  int32_t col_idx = -1;
  for (int32_t j = 0; j < num_indexed; ++j) {
    if (column_ids[j] == col_id) { col_idx = j; break; }
  }

  value_lengths[i] = (col_idx >= 0)
      ? static_cast<uint32_t>(dict_offsets[col_idx][val_idx + 1] - dict_offsets[col_idx][val_idx])
      : 0;
}

__global__ void build_value_bytes_kernel(
    int32_t const* entry_value_indices, uint32_t const* entry_column_ids,
    int32_t total_entries,
    char const* const* dict_chars, int32_t const* const* dict_offsets,
    uint32_t const* column_ids, int32_t num_indexed,
    uint8_t* value_bytes, uint32_t const* value_offsets) {
  int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total_entries) return;

  uint32_t col_id = entry_column_ids[i];
  int32_t val_idx = entry_value_indices[i];

  int32_t col_idx = -1;
  for (int32_t j = 0; j < num_indexed; ++j) {
    if (column_ids[j] == col_id) { col_idx = j; break; }
  }
  if (col_idx < 0) return;

  int32_t start = dict_offsets[col_idx][val_idx];
  int32_t end = dict_offsets[col_idx][val_idx + 1];
  int32_t len = end - start;

  uint32_t out_start = value_offsets[i];
  // TODO(#15): Replace per-byte loop with cudaMemcpyAsync per entry or a
  // custom vectorized copy (e.g. 4-byte chunks) to improve throughput for
  // longer strings.
  for (int32_t j = 0; j < len; ++j) {
    value_bytes[out_start + j] = static_cast<uint8_t>(dict_chars[col_idx][start + j]);
  }
}

// ============================================================================
// Helper: upload host array to device
// ============================================================================

template <typename T>
static rmm::device_uvector<T> upload_to_device(
    T const* host_ptr, int32_t count,
    rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr) {
  rmm::device_uvector<T> buf(count, stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(buf.data(), host_ptr,
                                 count * sizeof(T), cudaMemcpyHostToDevice, stream.value()));
  return buf;
}

// ============================================================================
// Public API
// ============================================================================

FusedTagInvertedResult fused_build_tag_inverted_index(
    std::vector<cudf::column_view> const& encoded_columns,
    std::vector<cudf::column_view> const& dict_keys,
    uint32_t const* segment_ids,
    uint32_t const* column_ids,
    uint32_t row_count,
    uint32_t segment_row_count,
    rmm::cuda_stream_view stream,
    rmm::device_async_resource_ref mr) {

  FusedTagInvertedResult result;
  int32_t num_indexed = static_cast<int32_t>(encoded_columns.size());
  if (num_indexed == 0) return result;

  int32_t num_pairs = encoded_columns[0].size();
  if (num_pairs == 0) return result;

  auto fail = [&](std::string const& reason) -> void {
    std::ostringstream oss;
    oss << "fused tag inverted index validation failed: " << reason
        << " row_count=" << row_count
        << " segment_row_count=" << segment_row_count
        << " num_indexed=" << num_indexed
        << " num_pairs=" << num_pairs;
    throw std::runtime_error(oss.str());
  };

  for (int32_t i = 0; i < num_indexed; ++i) {
    if (encoded_columns[i].size() != num_pairs) {
      fail("encoded column size mismatch at column " + std::to_string(i) +
           ", expected=" + std::to_string(num_pairs) +
           ", actual=" + std::to_string(encoded_columns[i].size()));
    }
    if (encoded_columns[i].type().id() != cudf::type_id::DICTIONARY32) {
      fail("encoded column is not DICTIONARY32 at column " + std::to_string(i));
    }
    if (dict_keys[i].type().id() != cudf::type_id::STRING) {
      fail("dictionary keys are not STRING at column " + std::to_string(i));
    }
  }

  {
    std::ostringstream oss;
    oss << "fused_build_tag_inverted_index:start"
        << " row_count=" << row_count
        << " segment_row_count=" << segment_row_count
        << " num_indexed=" << num_indexed
        << " num_pairs=" << num_pairs;
    log_fused_debug(oss.str());
  }

  constexpr int BLOCK = 256;  // TODO(#16): Tune block size per kernel via occupancy API or benchmark.

  // ---- Extract device pointers from encoded columns ----
  std::vector<int32_t const*> h_encoded_indices(num_indexed);
  std::vector<uint32_t const*> h_null_masks(num_indexed);
  for (int32_t i = 0; i < num_indexed; ++i) {
    cudf::dictionary_column_view dv(encoded_columns[i]);
    auto ic = dv.get_indices_annotated();
    h_encoded_indices[i] = ic.data<int32_t>();
    h_null_masks[i] = ic.has_nulls() ? ic.null_mask() : nullptr;
  }

  auto d_encoded_indices = upload_to_device(h_encoded_indices.data(), num_indexed, stream, mr);
  auto d_null_masks = upload_to_device(h_null_masks.data(), num_indexed, stream, mr);
  auto d_column_ids = upload_to_device(column_ids, num_indexed, stream, mr);
  auto d_segment_ids_vec = upload_to_device(segment_ids, num_pairs, stream, mr);

  // ---- Create combined triples ----
  int32_t total_combinations = num_indexed * num_pairs;

  rmm::device_uvector<uint32_t> triple_col_ids(total_combinations, stream, mr);
  rmm::device_uvector<int32_t> triple_val_indices(total_combinations, stream, mr);
  rmm::device_uvector<uint32_t> triple_seg_ids(total_combinations, stream, mr);
  rmm::device_uvector<uint32_t> null_col_ids(total_combinations, stream, mr);
  rmm::device_uvector<uint32_t> null_seg_ids(total_combinations, stream, mr);

  // Pack both counters into a single 64-bit value to halve the D2H transfers
  // Low 32 bits = non_null_count, high 32 bits = null_count
  rmm::device_uvector<uint64_t> d_packed_count(1, stream, mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(d_packed_count.data(), 0, sizeof(uint64_t), stream.value()));

  auto grid = static_cast<unsigned>((total_combinations + BLOCK - 1) / BLOCK);
  // We'll use separate counters and pack them after the kernel
  rmm::device_uvector<int32_t> d_non_null_count(1, stream, mr);
  rmm::device_uvector<int32_t> d_null_count(1, stream, mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(d_non_null_count.data(), 0, sizeof(int32_t), stream.value()));
  CUDF_CUDA_TRY(cudaMemsetAsync(d_null_count.data(), 0, sizeof(int32_t), stream.value()));

  create_triples_kernel<<<grid, BLOCK, 0, stream.value()>>>(
      d_encoded_indices.data(), d_null_masks.data(),
      d_segment_ids_vec.data(), d_column_ids.data(),
      num_pairs, num_indexed,
      triple_col_ids.data(), triple_val_indices.data(), triple_seg_ids.data(),
      d_non_null_count.data(),
      null_col_ids.data(), null_seg_ids.data(),
      d_null_count.data());
  CUDF_CUDA_TRY(cudaGetLastError());

  // ---- SYNC 1: Read counts (needed for sort decision) ----
  int32_t h_counts[2];  // [non_null, null]
  CUDF_CUDA_TRY(cudaMemcpyAsync(&h_counts[0], d_non_null_count.data(),
                                 sizeof(int32_t), cudaMemcpyDeviceToHost, stream.value()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(&h_counts[1], d_null_count.data(),
                                 sizeof(int32_t), cudaMemcpyDeviceToHost, stream.value()));
  stream.synchronize();

  int32_t h_non_null_count = h_counts[0];
  int32_t h_null_count = h_counts[1];

  {
    std::ostringstream oss;
    oss << "fused_build_tag_inverted_index:triple_counts"
        << " row_count=" << row_count
        << " segment_row_count=" << segment_row_count
        << " num_indexed=" << num_indexed
        << " num_pairs=" << num_pairs
        << " non_null_count=" << h_non_null_count
        << " null_count=" << h_null_count
        << " total_combinations=" << total_combinations;
    log_fused_debug(oss.str());
  }

  // ---- Sort + scan for non-null entries ----
  int32_t total_entries = 0;
  uint32_t total_value_bytes = 0;

  if (h_non_null_count > 0) {
    // Sort triples
    std::vector<std::unique_ptr<cudf::column>> sort_cols;
    sort_cols.push_back(std::make_unique<cudf::column>(
        cudf::data_type{cudf::type_id::UINT32}, h_non_null_count,
        rmm::device_buffer(triple_col_ids.data(), h_non_null_count * sizeof(uint32_t), stream, mr),
        rmm::device_buffer{}, 0));
    sort_cols.push_back(std::make_unique<cudf::column>(
        cudf::data_type{cudf::type_id::INT32}, h_non_null_count,
        rmm::device_buffer(triple_val_indices.data(), h_non_null_count * sizeof(int32_t), stream, mr),
        rmm::device_buffer{}, 0));
    sort_cols.push_back(std::make_unique<cudf::column>(
        cudf::data_type{cudf::type_id::UINT32}, h_non_null_count,
        rmm::device_buffer(triple_seg_ids.data(), h_non_null_count * sizeof(uint32_t), stream, mr),
        rmm::device_buffer{}, 0));

    auto sorted_table = cudf::sort(
        cudf::table(std::move(sort_cols)).view(),
        {cudf::order::ASCENDING, cudf::order::ASCENDING, cudf::order::ASCENDING},
        {cudf::null_order::AFTER, cudf::null_order::AFTER, cudf::null_order::AFTER},
        stream, mr);

    auto sorted_col_ids = sorted_table->view().column(0).data<uint32_t>();
    auto sorted_val_idx = sorted_table->view().column(1).data<int32_t>();
    auto sorted_seg_ids = sorted_table->view().column(2).data<uint32_t>();

    // Mark boundaries + prefix sum
    rmm::device_uvector<int32_t> boundaries(h_non_null_count, stream, mr);
    grid = static_cast<unsigned>((h_non_null_count + BLOCK - 1) / BLOCK);
    mark_group_boundaries_kernel<<<grid, BLOCK, 0, stream.value()>>>(
        sorted_col_ids, sorted_val_idx, h_non_null_count, boundaries.data());
    CUDF_CUDA_TRY(cudaGetLastError());

    rmm::device_uvector<int32_t> entry_indices(h_non_null_count, stream, mr);
    thrust::inclusive_scan(rmm::exec_policy_nosync(stream),
                          boundaries.data(), boundaries.data() + h_non_null_count,
                          entry_indices.data());

    // Emit entry metadata
    rmm::device_uvector<uint32_t> d_entry_col_ids(h_non_null_count, stream, mr);
    rmm::device_uvector<int32_t> d_entry_val_idx(h_non_null_count, stream, mr);
    rmm::device_uvector<uint32_t> d_entry_seg_starts(h_non_null_count, stream, mr);

    emit_entry_metadata_kernel<<<grid, BLOCK, 0, stream.value()>>>(
        sorted_col_ids, sorted_val_idx,
        boundaries.data(), entry_indices.data(), h_non_null_count,
        d_entry_col_ids.data(), d_entry_val_idx.data(), d_entry_seg_starts.data());
    CUDF_CUDA_TRY(cudaGetLastError());

    // Group sizes via reduce_by_key
    rmm::device_uvector<int32_t> d_entry_keys_out(h_non_null_count, stream, mr);
    rmm::device_uvector<int32_t> d_entry_seg_counts(h_non_null_count, stream, mr);
    rmm::device_uvector<int32_t> ones(h_non_null_count, stream, mr);
    thrust::fill(rmm::exec_policy_nosync(stream), ones.begin(), ones.end(), 1);

    thrust::reduce_by_key(rmm::exec_policy_nosync(stream),
                          entry_indices.data(), entry_indices.data() + h_non_null_count,
                          ones.data(),
                          d_entry_keys_out.data(), d_entry_seg_counts.data());

    // Compute value_lengths on GPU
    rmm::device_uvector<uint32_t> d_value_lengths(h_non_null_count, stream, mr);

    // Upload dict offsets to device
    rmm::device_uvector<int32_t> empty_offset(1, stream, mr);
    CUDF_CUDA_TRY(cudaMemsetAsync(empty_offset.data(), 0, sizeof(int32_t), stream.value()));
    std::vector<int32_t const*> h_dict_offsets(num_indexed);
    std::vector<int32_t> h_dict_sizes(num_indexed);
    for (int32_t i = 0; i < num_indexed; ++i) {
      if (dict_keys[i].size() == 0) {
        h_dict_offsets[i] = empty_offset.data();
        h_dict_sizes[i] = 0;
      } else {
        cudf::strings_column_view keys_sv(dict_keys[i]);
        h_dict_offsets[i] = keys_sv.offsets().begin<cudf::size_type>() + keys_sv.offset();
        h_dict_sizes[i] = dict_keys[i].size();
      }
    }
    auto d_dict_offsets = upload_to_device(h_dict_offsets.data(), num_indexed, stream, mr);

    {
      std::ostringstream oss;
      oss << "fused_build_tag_inverted_index:dict_sizes"
          << " row_count=" << row_count
          << " segment_row_count=" << segment_row_count
          << " num_indexed=" << num_indexed
          << " sizes=[";
      for (int32_t i = 0; i < num_indexed; ++i) {
        if (i > 0) {
          oss << ",";
        }
        oss << h_dict_sizes[i];
      }
      oss << "]";
      log_fused_debug(oss.str());
    }

    // ---- SYNC 2: Read total_entries and total_value_bytes together ----
    CUDF_CUDA_TRY(cudaMemcpyAsync(&total_entries,
                                   entry_indices.data() + h_non_null_count - 1,
                                   sizeof(int32_t), cudaMemcpyDeviceToHost, stream.value()));
    stream.synchronize();

    {
      std::ostringstream oss;
      oss << "fused_build_tag_inverted_index:entry_totals"
          << " row_count=" << row_count
          << " segment_row_count=" << segment_row_count
          << " num_indexed=" << num_indexed
          << " num_pairs=" << num_pairs
          << " non_null_count=" << h_non_null_count
          << " total_entries=" << total_entries
          << " total_value_bytes=" << total_value_bytes;
      log_fused_debug(oss.str());
    }

    if (total_entries > 0) {
      std::vector<int32_t> h_entry_col_ids(total_entries);
      std::vector<int32_t> h_entry_val_idx(total_entries);
      CUDF_CUDA_TRY(cudaMemcpyAsync(h_entry_col_ids.data(), d_entry_col_ids.data(),
                                    total_entries * sizeof(uint32_t),
                                    cudaMemcpyDeviceToHost, stream.value()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(h_entry_val_idx.data(), d_entry_val_idx.data(),
                                    total_entries * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream.value()));
      stream.synchronize();

      for (int32_t i = 0; i < total_entries; ++i) {
        auto const col_id = static_cast<uint32_t>(h_entry_col_ids[i]);
        int32_t col_idx = -1;
        for (int32_t j = 0; j < num_indexed; ++j) {
          if (column_ids[j] == col_id) {
            col_idx = j;
            break;
          }
        }
        if (col_idx < 0) {
          fail("entry references unknown column id=" + std::to_string(col_id) +
               " at entry=" + std::to_string(i));
        }
        auto const val_idx = h_entry_val_idx[i];
        auto const dict_size = h_dict_sizes[col_idx];
        if (val_idx < 0 || val_idx >= dict_size) {
          fail("entry value index out of range at entry=" + std::to_string(i) +
               ", column_id=" + std::to_string(col_id) +
               ", value_index=" + std::to_string(val_idx) +
               ", dict_size=" + std::to_string(dict_size));
        }
      }

      grid = static_cast<unsigned>((total_entries + BLOCK - 1) / BLOCK);
      compute_value_lengths_kernel<<<grid, BLOCK, 0, stream.value()>>>(
          d_entry_val_idx.data(), d_entry_col_ids.data(), total_entries,
          d_dict_offsets.data(), d_column_ids.data(), num_indexed,
          d_value_lengths.data());
      CUDF_CUDA_TRY(cudaGetLastError());

      // Prefix sum for value_offsets
      rmm::device_uvector<uint32_t> d_value_offsets(total_entries + 1, stream, mr);
      CUDF_CUDA_TRY(cudaMemsetAsync(d_value_offsets.data(), 0, sizeof(uint32_t), stream.value()));
      thrust::inclusive_scan(rmm::exec_policy_nosync(stream),
                            d_value_lengths.data(), d_value_lengths.data() + total_entries,
                            d_value_offsets.data() + 1);

      CUDF_CUDA_TRY(cudaMemcpyAsync(&total_value_bytes,
                                     d_value_offsets.data() + total_entries,
                                     sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.value()));
      stream.synchronize();

      // Build value_bytes on GPU
      rmm::device_uvector<uint8_t> d_value_bytes(
          std::max(total_value_bytes, uint32_t{1}), stream, mr);

      if (total_value_bytes > 0) {
        std::vector<char const*> h_dict_chars(num_indexed);
        for (int32_t i = 0; i < num_indexed; ++i) {
          if (dict_keys[i].size() == 0) {
            h_dict_chars[i] = nullptr;
          } else {
            cudf::strings_column_view keys_sv(dict_keys[i]);
            h_dict_chars[i] = keys_sv.chars_begin(stream);
          }
        }
        auto d_dict_chars = upload_to_device(h_dict_chars.data(), num_indexed, stream, mr);

        grid = static_cast<unsigned>((total_entries + BLOCK - 1) / BLOCK);
        build_value_bytes_kernel<<<grid, BLOCK, 0, stream.value()>>>(
            d_entry_val_idx.data(), d_entry_col_ids.data(), total_entries,
            d_dict_chars.data(), d_dict_offsets.data(),
            d_column_ids.data(), num_indexed,
            d_value_bytes.data(), d_value_offsets.data());
        CUDF_CUDA_TRY(cudaGetLastError());
      }

      // ---- Batch all D2H transfers for non-null results ----
      result.entry_column_ids.resize(total_entries);
      result.entry_value_offsets.resize(total_entries + 1);
      result.entry_segment_starts.resize(total_entries);
      result.entry_segment_counts.resize(total_entries);
      result.segment_ids.resize(h_non_null_count);
      result.value_bytes.resize(total_value_bytes);

      CUDF_CUDA_TRY(cudaMemcpyAsync(result.entry_column_ids.data(), d_entry_col_ids.data(),
                                     total_entries * sizeof(uint32_t),
                                     cudaMemcpyDeviceToHost, stream.value()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(result.entry_value_offsets.data(), d_value_offsets.data(),
                                     (total_entries + 1) * sizeof(uint32_t),
                                     cudaMemcpyDeviceToHost, stream.value()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(result.entry_segment_starts.data(), d_entry_seg_starts.data(),
                                     total_entries * sizeof(uint32_t),
                                     cudaMemcpyDeviceToHost, stream.value()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(result.entry_segment_counts.data(), d_entry_seg_counts.data(),
                                     total_entries * sizeof(uint32_t),
                                     cudaMemcpyDeviceToHost, stream.value()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(result.segment_ids.data(), sorted_seg_ids,
                                     h_non_null_count * sizeof(uint32_t),
                                     cudaMemcpyDeviceToHost, stream.value()));
      if (total_value_bytes > 0) {
        CUDF_CUDA_TRY(cudaMemcpyAsync(result.value_bytes.data(), d_value_bytes.data(),
                                       total_value_bytes * sizeof(uint8_t),
                                       cudaMemcpyDeviceToHost, stream.value()));
      }
      // No sync here - deferred to final sync
    }
  }

  // ---- Handle null entries ----
  if (h_null_count > 0) {
    auto null_col_col = std::make_unique<cudf::column>(
        cudf::data_type{cudf::type_id::UINT32}, h_null_count,
        rmm::device_buffer(null_col_ids.data(), h_null_count * sizeof(uint32_t), stream, mr),
        rmm::device_buffer{}, 0);
    auto null_seg_col = std::make_unique<cudf::column>(
        cudf::data_type{cudf::type_id::UINT32}, h_null_count,
        rmm::device_buffer(null_seg_ids.data(), h_null_count * sizeof(uint32_t), stream, mr),
        rmm::device_buffer{}, 0);

    std::vector<std::unique_ptr<cudf::column>> nc;
    nc.push_back(std::move(null_col_col));
    nc.push_back(std::move(null_seg_col));

    auto sorted_null = cudf::sort(
        cudf::table(std::move(nc)).view(),
        {cudf::order::ASCENDING, cudf::order::ASCENDING},
        {cudf::null_order::AFTER, cudf::null_order::AFTER},
        stream, mr);

    auto unique_null = cudf::unique(sorted_null->view(), {0, 1},
                                    cudf::duplicate_keep_option::KEEP_FIRST,
                                    cudf::null_equality::EQUAL, stream, mr);

    int32_t unc = unique_null->num_rows();
    if (unc > 0) {
      result.null_column_ids.resize(unc);
      result.null_segment_ids.resize(unc);

      CUDF_CUDA_TRY(cudaMemcpyAsync(result.null_column_ids.data(),
                                     unique_null->view().column(0).data<uint32_t>(),
                                     unc * sizeof(uint32_t),
                                     cudaMemcpyDeviceToHost, stream.value()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(result.null_segment_ids.data(),
                                     unique_null->view().column(1).data<uint32_t>(),
                                     unc * sizeof(uint32_t),
                                     cudaMemcpyDeviceToHost, stream.value()));
      // No sync here - deferred to final sync
    }
  }

  // Sync before returning: the D2H copies above read from device buffers
  // (sorted_table, unique_null, d_entry_col_ids, etc.) that are local to this
  // function. We must ensure all async copies complete before those buffers
  // are destroyed on function return.  This sync only blocks the index stream;
  // the parquet write on the default stream continues concurrently.
  stream.synchronize();

  {
    std::ostringstream oss;
    oss << "fused_build_tag_inverted_index:done"
        << " row_count=" << row_count
        << " segment_row_count=" << segment_row_count
        << " num_indexed=" << num_indexed
        << " num_pairs=" << num_pairs
        << " entry_column_ids=" << result.entry_column_ids.size()
        << " entry_value_offsets=" << result.entry_value_offsets.size()
        << " entry_segment_starts=" << result.entry_segment_starts.size()
        << " entry_segment_counts=" << result.entry_segment_counts.size()
        << " value_bytes=" << result.value_bytes.size()
        << " segment_ids=" << result.segment_ids.size()
        << " null_column_ids=" << result.null_column_ids.size()
        << " null_segment_ids=" << result.null_segment_ids.size();
    log_fused_debug(oss.str());
  }

  return result;
}

}  // namespace gpu_compactor
