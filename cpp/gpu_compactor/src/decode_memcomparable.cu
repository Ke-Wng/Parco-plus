#include "decode_memcomparable.cuh"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <thrust/count.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>

#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>
#include <sstream>

namespace gpu_compactor {

namespace {

bool is_byte_like_type(cudf::data_type type) {
  switch (type.id()) {
    case cudf::type_id::INT8:
    case cudf::type_id::UINT8:
      return true;
    default:
      return false;
  }
}

void log_debug(std::string const& msg) {
  if (std::getenv("GPU_COMPACTOR_DEBUG") == nullptr) { return; }
  std::cerr << "[GPU_COMPACTOR_DEBUG] " << msg << std::endl;
}

__device__ bool string_row_valid(cudf::bitmask_type const* mask,
                                 cudf::size_type row,
                                 cudf::size_type column_offset) {
  if (mask == nullptr) return true;
  auto const bit = static_cast<uint32_t>(row + column_offset);
  return (mask[bit / (sizeof(cudf::bitmask_type) * 8)] &
          (cudf::bitmask_type{1} << (bit % (sizeof(cudf::bitmask_type) * 8)))) != 0;
}

__device__ bool strings_equal_at(char const* chars,
                                 cudf::size_type const* offsets,
                                 cudf::bitmask_type const* mask,
                                 cudf::size_type column_offset,
                                 cudf::size_type lhs,
                                 cudf::size_type rhs) {
  auto const lhs_valid = string_row_valid(mask, lhs, column_offset);
  auto const rhs_valid = string_row_valid(mask, rhs, column_offset);
  if (lhs_valid != rhs_valid) return false;
  if (!lhs_valid) return true;

  auto const lhs_start = offsets[lhs];
  auto const lhs_end = offsets[lhs + 1];
  auto const rhs_start = offsets[rhs];
  auto const rhs_end = offsets[rhs + 1];
  auto const lhs_size = lhs_end - lhs_start;
  if (lhs_size != rhs_end - rhs_start) return false;
  for (cudf::size_type i = 0; i < lhs_size; ++i) {
    if (chars[lhs_start + i] != chars[rhs_start + i]) return false;
  }
  return true;
}

__global__ void mark_sorted_pk_runs_kernel(char const* chars,
                                           cudf::size_type const* offsets,
                                           cudf::bitmask_type const* mask,
                                           cudf::size_type column_offset,
                                           cudf::size_type num_rows,
                                           cudf::size_type* run_flags) {
  auto const row = static_cast<cudf::size_type>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= num_rows) return;
  run_flags[row] = (row == 0 || !strings_equal_at(chars, offsets, mask, column_offset, row - 1, row))
                       ? 1
                       : 0;
}

__global__ void materialize_sorted_pk_map_kernel(cudf::size_type const* run_flags,
                                                 cudf::size_type const* scanned_run_ids,
                                                 cudf::size_type num_rows,
                                                 cudf::size_type* run_starts,
                                                 int32_t* row_ids) {
  auto const row = static_cast<cudf::size_type>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= num_rows) return;
  auto const one_based_id = scanned_run_ids[row];
  row_ids[row] = static_cast<int32_t>(one_based_id - 1);
  if (run_flags[row] != 0) run_starts[one_based_id - 1] = row;
}

}  // namespace

GpuSortedPkMap gpu_build_sorted_pk_map(cudf::column_view const& pk,
                                       rmm::cuda_stream_view stream,
                                       rmm::device_async_resource_ref mr) {
  CUDF_EXPECTS(pk.type().id() == cudf::type_id::STRING,
               "sorted standalone PK map requires a STRING column");
  auto const num_rows = pk.size();
  cudf::size_type const* offsets_ptr = nullptr;
  char const* chars_ptr = nullptr;
  if (pk.num_children() == 1) {
    auto const offsets = pk.child(0);
    CUDF_EXPECTS(offsets.type().id() == cudf::type_id::INT32,
                 "malformed STRING PK column: offsets child is not INT32");
    offsets_ptr = offsets.data<cudf::size_type>() + pk.offset();
    chars_ptr = static_cast<char const*>(pk.head());
  } else {
    auto const strings = cudf::strings_column_view(pk);
    auto const offsets = strings.offsets();
    offsets_ptr = offsets.begin<cudf::size_type>() + strings.offset();
    chars_ptr = strings.chars_begin(stream);
  }

  rmm::device_uvector<cudf::size_type> run_flags(num_rows, stream, mr);
  rmm::device_uvector<cudf::size_type> scanned_run_ids(num_rows, stream, mr);
  if (num_rows > 0) {
    constexpr int block_size = 256;
    auto const grid_size = static_cast<unsigned>((num_rows + block_size - 1) / block_size);
    mark_sorted_pk_runs_kernel<<<grid_size, block_size, 0, stream.value()>>>(
        chars_ptr,
        offsets_ptr,
        pk.null_mask(),
        pk.offset(),
        num_rows,
        run_flags.data());
    CUDF_CUDA_TRY(cudaGetLastError());
    thrust::inclusive_scan(rmm::exec_policy_nosync(stream),
                           run_flags.begin(),
                           run_flags.end(),
                           scanned_run_ids.begin());
  }

  cudf::size_type unique_count = 0;
  if (num_rows > 0) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(&unique_count,
                                  scanned_run_ids.data() + num_rows - 1,
                                  sizeof(unique_count),
                                  cudaMemcpyDeviceToHost,
                                  stream.value()));
    stream.synchronize();
  }

  auto row_ids = cudf::make_fixed_width_column(
      cudf::data_type{cudf::type_id::INT32}, num_rows, cudf::mask_state::UNALLOCATED, stream, mr);
  auto run_starts = cudf::make_fixed_width_column(
      cudf::data_type{cudf::type_id::INT32}, unique_count, cudf::mask_state::UNALLOCATED, stream, mr);
  if (num_rows > 0) {
    constexpr int block_size = 256;
    auto const grid_size = static_cast<unsigned>((num_rows + block_size - 1) / block_size);
    materialize_sorted_pk_map_kernel<<<grid_size, block_size, 0, stream.value()>>>(
        run_flags.data(),
        scanned_run_ids.data(),
        num_rows,
        reinterpret_cast<cudf::size_type*>(run_starts->mutable_view().data<int32_t>()),
        row_ids->mutable_view().data<int32_t>());
    CUDF_CUDA_TRY(cudaGetLastError());
  }

  cudf::table_view pk_table{{pk}};
  auto keys_table = cudf::gather(pk_table,
                                 run_starts->view(),
                                 cudf::out_of_bounds_policy::DONT_CHECK,
                                 stream,
                                 mr);
  auto key_columns = keys_table->release();
  return GpuSortedPkMap{std::move(key_columns.front()), std::move(row_ids)};
}

// ============================================================================
// memcomparable decode helpers (device)
// ============================================================================

/// Advance past an optional memcomparable-encoded string field without storing.
__device__ __forceinline__ bool skip_optional_memcomparable_string(
    char const* data, int32_t total, int32_t& offset) {
  if (offset >= total) return false;
  auto present = static_cast<uint8_t>(data[offset++]);
  if (present == 0) return true;
  if (present != 1) return false;
  if (offset >= total) return false;
  auto non_empty = static_cast<uint8_t>(data[offset++]);
  if (non_empty == 0) return true;
  if (non_empty != 1) return false;
  while (true) {
    if (offset + 9 > total) return false;
    auto marker = static_cast<uint8_t>(data[offset + 8]);
    offset += 9;
    if (marker >= 1 && marker <= 8) return true;
    if (marker == 9) continue;
    return false;
  }
}

/// Compute decoded size without writing.  Returns decoded byte count (0 for
/// null/empty), or -1 on error.  Sets is_null for null values.
__device__ __forceinline__ int32_t decode_optional_memcomparable_string_size(
    char const* data, int32_t total, int32_t& offset, bool& is_null) {
  is_null = false;
  if (offset >= total) return -1;
  auto present = static_cast<uint8_t>(data[offset++]);
  if (present == 0) { is_null = true; return 0; }
  if (present != 1) return -1;
  if (offset >= total) return -1;
  auto non_empty = static_cast<uint8_t>(data[offset++]);
  if (non_empty == 0) return 0;
  if (non_empty != 1) return -1;
  int32_t decoded_len = 0;
  while (true) {
    if (offset + 9 > total) return -1;
    auto marker = static_cast<uint8_t>(data[offset + 8]);
    offset += 9;
    if (marker >= 1 && marker <= 8) { decoded_len += marker; return decoded_len; }
    if (marker == 9) { decoded_len += 8; continue; }
    return -1;
  }
}

/// Decode and write value into out buffer.  Returns bytes written.
__device__ __forceinline__ int32_t decode_optional_memcomparable_string_write(
    char const* data, int32_t total, int32_t& offset,
    char* out, int32_t out_capacity) {
  if (offset >= total) return -1;
  auto present = static_cast<uint8_t>(data[offset++]);
  if (present == 0) return 0;
  if (present != 1) return -1;
  if (offset >= total) return -1;
  auto non_empty = static_cast<uint8_t>(data[offset++]);
  if (non_empty == 0) return 0;
  if (non_empty != 1) return -1;
  int32_t written = 0;
  while (true) {
    if (offset + 9 > total) return -1;
    auto marker = static_cast<uint8_t>(data[offset + 8]);
    int32_t chunk_bytes = (marker >= 1 && marker <= 8) ? marker : 8;
    if (written + chunk_bytes > out_capacity) return -1;
    for (int32_t i = 0; i < chunk_bytes; ++i) out[written + i] = data[offset + i];
    written += chunk_bytes;
    offset += 9;
    if (marker >= 1 && marker <= 8) return written;
    if (marker == 9) continue;
    return -1;
  }
}

// ============================================================================
// Pass 1: compute sizes and null flags
// ============================================================================

__global__ void decode_pass1_kernel(
    char const* key_chars, int32_t const* key_offsets, int32_t num_keys,
    uint32_t const* indexed_positions, int32_t num_indexed, int32_t num_fields,
    int32_t* out_sizes, uint8_t* out_nulls) {
  int32_t k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= num_keys) return;

  int32_t start = key_offsets[k];
  int32_t end   = key_offsets[k + 1];
  int32_t off   = 0;
  auto const* row_chars = key_chars + start;
  int32_t total = end - start;
  int32_t idx   = 0;

  for (int32_t field = 0; field < num_fields && idx < num_indexed; ++field) {
    if (static_cast<int32_t>(indexed_positions[idx]) == field) {
      bool is_null = false;
      int32_t sz = decode_optional_memcomparable_string_size(row_chars, total, off, is_null);
      out_sizes[k + idx * num_keys] = (sz < 0) ? 0 : sz;
      out_nulls[k + idx * num_keys] = is_null ? 1 : 0;
      ++idx;
    } else {
      if (!skip_optional_memcomparable_string(row_chars, total, off)) break;
    }
  }
  while (idx < num_indexed) {
    out_sizes[k + idx * num_keys] = 0;
    out_nulls[k + idx * num_keys] = 1;
    ++idx;
  }
}

// ============================================================================
// Pass 2: write decoded values
// ============================================================================

__global__ void decode_pass2_kernel(
    char const* key_chars, int32_t const* key_offsets, int32_t num_keys,
    uint32_t const* indexed_positions, int32_t num_indexed, int32_t num_fields,
    char const* const* out_chars_ptrs,
    int32_t const* const* out_off_ptrs) {
  int32_t k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= num_keys) return;

  int32_t start = key_offsets[k];
  int32_t end   = key_offsets[k + 1];
  int32_t off   = 0;
  auto const* row_chars = key_chars + start;
  int32_t total = end - start;
  int32_t idx   = 0;

  for (int32_t field = 0; field < num_fields && idx < num_indexed; ++field) {
    if (static_cast<int32_t>(indexed_positions[idx]) == field) {
      int32_t write_pos = out_off_ptrs[idx][k];
      int32_t capacity  = out_off_ptrs[idx][k + 1] - write_pos;
      decode_optional_memcomparable_string_write(
          row_chars, total, off,
          const_cast<char*>(out_chars_ptrs[idx]) + write_pos, capacity);
      ++idx;
    } else {
      if (!skip_optional_memcomparable_string(row_chars, total, off)) break;
    }
  }
}

// ============================================================================
// Bitmask packing kernel
// ============================================================================

__global__ void pack_null_bitmask_kernel(
    uint8_t const* nulls, int32_t num_rows,
    cudf::bitmask_type* bitmask, int32_t num_words) {
  int32_t word_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (word_idx >= num_words) return;

  cudf::bitmask_type word = ~cudf::bitmask_type{0};
  int32_t base = word_idx * static_cast<int32_t>(sizeof(cudf::bitmask_type) * 8);
  for (int32_t bit = 0; bit < static_cast<int32_t>(sizeof(cudf::bitmask_type) * 8) && base + bit < num_rows; ++bit) {
    if (nulls[base + bit]) {
      word &= ~(cudf::bitmask_type{1} << bit);
    }
  }
  bitmask[word_idx] = word;
}

// ============================================================================
// Null counting kernel (replaces thrust lambda)
// ============================================================================

__global__ void count_nulls_kernel(uint8_t const* nulls, int32_t num_rows, int32_t* count) {
  int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num_rows && nulls[i]) {
    atomicAdd(count, 1);
  }
}

// ============================================================================
// Public API
// ============================================================================

GpuDecodedTags gpu_decode_pk_tags(
    cudf::column_view const& keys,
    uint32_t const* indexed_positions,
    size_t num_indexed,
    size_t num_fields,
    rmm::cuda_stream_view stream,
    rmm::device_async_resource_ref mr) {

  GpuDecodedTags result;
  if (num_indexed == 0) return result;

  auto const num_keys = static_cast<int32_t>(keys.size());
  if (num_keys == 0) return result;

  char const* key_chars = nullptr;
  int32_t const* key_offsets = nullptr;

  if (keys.type().id() == cudf::type_id::STRING) {
    if (keys.num_children() == 1) {
      auto const offsets_view = keys.child(0);
      CUDF_EXPECTS(offsets_view.type().id() == cudf::type_id::INT32,
                   "malformed STRING dictionary keys: offsets child is not INT32");
      key_chars = static_cast<char const*>(keys.head());
      key_offsets = offsets_view.data<int32_t>() + offsets_view.offset();
    } else {
      cudf::strings_column_view keys_sv(keys);
      key_chars = keys_sv.chars_begin(stream);
      key_offsets = keys_sv.offsets().begin<cudf::size_type>() + keys_sv.offset();
    }
  } else if (keys.type().id() == cudf::type_id::LIST) {
    cudf::lists_column_view keys_lv(keys);
    auto child = keys_lv.get_sliced_child(stream);
    CUDF_EXPECTS(is_byte_like_type(child.type()),
                 "dense PK decode requires LIST<BYTE> dictionary keys");
    if (child.type().id() == cudf::type_id::INT8) {
      key_chars = reinterpret_cast<char const*>(child.data<int8_t>());
    } else {
      key_chars = reinterpret_cast<char const*>(child.data<uint8_t>());
    }
    key_offsets = keys_lv.offsets_begin();
  } else {
    CUDF_FAIL("dense PK decode requires STRING or LIST<BYTE> dictionary keys");
  }

  constexpr int BLOCK = 256;  // TODO(#16): Tune block size via occupancy API or benchmark.
  auto grid  = static_cast<unsigned>((num_keys + BLOCK - 1) / BLOCK);
  auto ni    = static_cast<int32_t>(num_indexed);
  auto nf    = static_cast<int32_t>(num_fields);
  auto total = static_cast<int32_t>(num_keys * num_indexed);

  // ---- Pass 1: sizes + null flags ----
  rmm::device_uvector<int32_t> sizes(total, stream, mr);
  rmm::device_uvector<uint8_t> nulls(total, stream, mr);

  decode_pass1_kernel<<<grid, BLOCK, 0, stream.value()>>>(
      key_chars, key_offsets, num_keys,
      indexed_positions, ni, nf,
      sizes.data(), nulls.data());
  CUDF_CUDA_TRY(cudaGetLastError());

  if (std::getenv("GPU_COMPACTOR_DEBUG") != nullptr) {
    auto const sample_keys = std::min<int32_t>(num_keys, 4);
    std::vector<int32_t> h_sizes(sample_keys * ni);
    std::vector<uint8_t> h_nulls(sample_keys * ni);
    for (int32_t i = 0; i < ni; ++i) {
      CUDF_CUDA_TRY(cudaMemcpyAsync(
          h_sizes.data() + i * sample_keys,
          sizes.data() + i * num_keys,
          sample_keys * sizeof(int32_t),
          cudaMemcpyDeviceToHost,
          stream.value()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(
          h_nulls.data() + i * sample_keys,
          nulls.data() + i * num_keys,
          sample_keys * sizeof(uint8_t),
          cudaMemcpyDeviceToHost,
          stream.value()));
    }
    stream.synchronize();
    std::ostringstream oss;
    oss << "gpu_decode_pk_tags:pass1"
        << " num_keys=" << num_keys
        << " num_indexed=" << ni
        << " num_fields=" << nf;
    for (int32_t i = 0; i < ni; ++i) {
      oss << " field_" << i << "_sizes=[";
      for (int32_t k = 0; k < sample_keys; ++k) {
        if (k > 0) {
          oss << ",";
        }
        oss << h_sizes[i * sample_keys + k];
      }
      oss << "] field_" << i << "_nulls=[";
      for (int32_t k = 0; k < sample_keys; ++k) {
        if (k > 0) {
          oss << ",";
        }
        oss << static_cast<int>(h_nulls[i * sample_keys + k]);
      }
      oss << "]";
    }
    log_debug(oss.str());
  }

  // ---- Prefix sum per field to get char offsets ----
  rmm::device_uvector<int32_t> all_offsets(ni * (num_keys + 1), stream, mr);

  for (int32_t i = 0; i < ni; ++i) {
    auto* src = sizes.data() + i * num_keys;
    auto* dst = all_offsets.data() + i * (num_keys + 1);
    CUDF_CUDA_TRY(cudaMemsetAsync(dst, 0, sizeof(int32_t), stream.value()));
    thrust::inclusive_scan(
        rmm::exec_policy_nosync(stream),
        src, src + num_keys,
        dst + 1);
  }

  // ---- Read total chars per field ----
  std::vector<int32_t> h_total_chars(ni);
  for (int32_t i = 0; i < ni; ++i) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(&h_total_chars[i],
                                   all_offsets.data() + i * (num_keys + 1) + num_keys,
                                   sizeof(int32_t), cudaMemcpyDeviceToHost, stream.value()));
  }
  stream.synchronize();

  // ---- Allocate char buffers and collect device pointers ----
  std::vector<std::unique_ptr<rmm::device_uvector<char>>> char_bufs;
  char_bufs.reserve(ni);
  std::vector<char const*> h_char_ptrs(ni);
  std::vector<int32_t const*> h_off_ptrs(ni);

  for (int32_t i = 0; i < ni; ++i) {
    auto buf = std::make_unique<rmm::device_uvector<char>>(
        std::max(h_total_chars[i], int32_t{0}), stream, mr);
    h_char_ptrs[i] = buf->data();
    h_off_ptrs[i]  = all_offsets.data() + i * (num_keys + 1);
    char_bufs.push_back(std::move(buf));
  }

  rmm::device_uvector<char const*> d_char_ptrs(ni, stream, mr);
  rmm::device_uvector<int32_t const*> d_off_ptrs(ni, stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(d_char_ptrs.data(), h_char_ptrs.data(),
                                 ni * sizeof(char const*), cudaMemcpyHostToDevice, stream.value()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(d_off_ptrs.data(), h_off_ptrs.data(),
                                 ni * sizeof(int32_t const*), cudaMemcpyHostToDevice, stream.value()));

  // ---- Pass 2: write decoded values ----
  decode_pass2_kernel<<<grid, BLOCK, 0, stream.value()>>>(
      key_chars, key_offsets, num_keys,
      indexed_positions, ni, nf,
      d_char_ptrs.data(), d_off_ptrs.data());
  CUDF_CUDA_TRY(cudaGetLastError());

  // ---- Count nulls per field ----
  std::vector<cudf::size_type> null_counts(ni);
  for (int32_t i = 0; i < ni; ++i) {
    auto* np = nulls.data() + i * num_keys;
    rmm::device_uvector<int32_t> d_null_count(1, stream, mr);
    CUDF_CUDA_TRY(cudaMemsetAsync(d_null_count.data(), 0, sizeof(int32_t), stream.value()));
    auto cnt_grid = static_cast<unsigned>((num_keys + BLOCK - 1) / BLOCK);
    count_nulls_kernel<<<cnt_grid, BLOCK, 0, stream.value()>>>(np, num_keys, d_null_count.data());
    CUDF_CUDA_TRY(cudaMemcpyAsync(&null_counts[i], d_null_count.data(),
                                   sizeof(int32_t), cudaMemcpyDeviceToHost, stream.value()));
  }

  // ---- Assemble cuDF string columns ----
  result.columns.reserve(ni);
  for (int32_t i = 0; i < ni; ++i) {
    auto* off_ptr = all_offsets.data() + i * (num_keys + 1);

    // Offsets column
    auto offsets_col = std::make_unique<cudf::column>(
        cudf::data_type{cudf::type_id::INT32},
        num_keys + 1,
        rmm::device_buffer(off_ptr, (num_keys + 1) * sizeof(int32_t), stream, mr),
        rmm::device_buffer{}, 0);

    // Chars buffer: release from device_uvector
    rmm::device_buffer chars_buf(0, stream, mr);
    if (h_total_chars[i] > 0) {
      chars_buf = char_bufs[i]->release();
    }

    // Null mask
    rmm::device_buffer null_mask;
    if (null_counts[i] > 0) {
      auto bitmask_bytes = cudf::bitmask_allocation_size_bytes(num_keys);
      null_mask = rmm::device_buffer(bitmask_bytes, stream, mr);
      auto nw = static_cast<unsigned>(
          (cudf::num_bitmask_words(num_keys) + BLOCK - 1) / BLOCK);
      auto num_bitmask_words = cudf::num_bitmask_words(num_keys);
      pack_null_bitmask_kernel<<<nw, BLOCK, 0, stream.value()>>>(
          nulls.data() + i * num_keys, num_keys,
          static_cast<cudf::bitmask_type*>(null_mask.data()), num_bitmask_words);
      CUDF_CUDA_TRY(cudaGetLastError());
    }

    result.columns.push_back(cudf::make_strings_column(
        num_keys,
        std::move(offsets_col),
        std::move(chars_buf),
        null_counts[i],
        std::move(null_mask)));
  }

  return result;
}

}  // namespace gpu_compactor
