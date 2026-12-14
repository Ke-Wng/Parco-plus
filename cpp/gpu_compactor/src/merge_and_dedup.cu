#include "merge_and_dedup.hpp"

#include "decode_memcomparable.cuh"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_device_view.cuh>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_checks.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/std/tuple>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_merge.cuh>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/scatter.h>
#include <thrust/sequence.h>
#include <thrust/tuple.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <iostream>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpu_compactor {
namespace {

void log_debug(std::string const& msg) {
  if (std::getenv("GPU_COMPACTOR_DEBUG") == nullptr) { return; }
  std::cerr << "[GPU_COMPACTOR_DEBUG] " << msg << std::endl;
}

struct DictionaryMergeResult {
  std::unique_ptr<cudf::column> global_keys;
  std::unique_ptr<cudf::column> all_to_global;
  std::vector<cudf::column_view> local_to_global;
};

struct PackedKeyBuffers {
  rmm::device_uvector<uint64_t> chunks;
  cudf::size_type num_keys;
  cudf::size_type num_chunks;

  PackedKeyBuffers(cudf::size_type total_chunks, rmm::cuda_stream_view stream)
      : chunks(total_chunks, stream), num_keys(0), num_chunks(0) {}
};

struct NormalizedPkInputs {
  cudf::data_type original_pk_type;
  std::vector<std::unique_ptr<cudf::column>> owned_pk_columns;
  std::vector<cudf::table_view> views;
};

struct string_length_at {
  cudf::size_type const* offsets;
  __device__ cudf::size_type operator()(cudf::size_type i) const { return offsets[i + 1] - offsets[i]; }
};

struct scan_to_global_id {
  __device__ uint32_t operator()(cudf::size_type x) const { return static_cast<uint32_t>(x - 1); }
};

struct is_nonzero {
  __device__ bool operator()(cudf::size_type x) const { return x != 0; }
};

constexpr cudf::size_type kRowRefTableIdIdx  = 0;
constexpr cudf::size_type kRowRefRowIdxIdx   = 1;
constexpr cudf::size_type kRowRefGlobalPkIdx = 2;
bool is_supported_time_type(cudf::data_type type)
{
  switch (type.id()) {
    case cudf::type_id::INT64:
    case cudf::type_id::TIMESTAMP_SECONDS:
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
    case cudf::type_id::TIMESTAMP_NANOSECONDS: return true;
    default: return false;
  }
}

template <typename T>
std::unique_ptr<cudf::column> make_numeric_column_from_uvector(rmm::device_uvector<T>& data,
                                                               cudf::data_type type,
                                                               rmm::cuda_stream_view stream,
                                                               rmm::device_async_resource_ref mr)
{
  auto col = cudf::make_fixed_width_column(type, data.size(), cudf::mask_state::UNALLOCATED, stream, mr);
  auto out_view = col->mutable_view();
  thrust::copy(rmm::exec_policy_nosync(stream),
               data.begin(),
               data.end(),
               out_view.template begin<T>());
  return col;
}

__global__ void pack_key_chunks_kernel(cudf::size_type const* offsets,
                                       char const* chars,
                                       cudf::size_type num_keys,
                                       cudf::size_type num_chunks,
                                       uint64_t* out_chunks)
{
  auto const tid   = static_cast<cudf::size_type>(blockIdx.x) * blockDim.x + threadIdx.x;
  auto const total = num_keys * num_chunks;
  if (tid >= total) { return; }

  auto const chunk_idx = tid / num_keys;
  auto const key_idx   = tid % num_keys;
  auto const start     = offsets[key_idx];
  auto const end       = offsets[key_idx + 1];
  auto const len       = end - start;
  auto const base_pos  = chunk_idx * 4;

  uint64_t packed = 0;
  for (int i = 0; i < 4; ++i) {
    packed <<= 16;
    auto const pos = base_pos + i;
    auto const symbol = pos < len ? static_cast<uint16_t>(static_cast<unsigned char>(chars[start + pos])) + 1u : 0u;
    packed |= static_cast<uint64_t>(symbol);
  }
  out_chunks[tid] = packed;
}

__global__ void gather_chunk_keys_kernel(uint64_t const* chunk_base,
                                         cudf::size_type const* order,
                                         cudf::size_type num_keys,
                                         uint64_t* out_keys)
{
  auto const tid = static_cast<cudf::size_type>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= num_keys) { return; }
  out_keys[tid] = chunk_base[order[tid]];
}

__global__ void mark_unique_sorted_keys_kernel(uint64_t const* chunks,
                                               cudf::size_type const* order,
                                               cudf::size_type num_keys,
                                               cudf::size_type num_chunks,
                                               cudf::size_type* unique_flags)
{
  auto const tid = static_cast<cudf::size_type>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= num_keys) { return; }
  if (tid == 0) {
    unique_flags[tid] = 1;
    return;
  }

  auto const curr = order[tid];
  auto const prev = order[tid - 1];
  bool differs    = false;
  for (cudf::size_type chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    auto const base = chunk_idx * num_keys;
    if (chunks[base + curr] != chunks[base + prev]) {
      differs = true;
      break;
    }
  }
  unique_flags[tid] = differs ? 1 : 0;
}

void validate_inputs(std::vector<cudf::table_view> const& inputs,
                     cudf::size_type pk_idx,
                     cudf::size_type time_idx,
                     cudf::size_type seq_idx,
                     cudf::size_type op_idx)
{
  CUDF_EXPECTS(!inputs.empty(), "merge_compaction_tables requires at least one input");

  auto const& first = inputs.front();
  auto const ncols  = first.num_columns();

  CUDF_EXPECTS(pk_idx >= 0 && pk_idx < ncols, "pk_idx out of range");
  CUDF_EXPECTS(time_idx >= 0 && time_idx < ncols, "time_idx out of range");
  CUDF_EXPECTS(seq_idx >= 0 && seq_idx < ncols, "seq_idx out of range");
  CUDF_EXPECTS(op_idx >= 0 && op_idx < ncols, "op_idx out of range");

  for (auto const& input : inputs) {
    CUDF_EXPECTS(input.num_columns() == ncols, "Mismatched number of columns");
    CUDF_EXPECTS(cudf::have_same_types(first, input), "Mismatched column types");
  }

  auto const time_type = first.column(time_idx).type();
  auto const seq_type  = first.column(seq_idx).type();
  auto const op_type   = first.column(op_idx).type();

  CUDF_EXPECTS(is_supported_time_type(time_type), "time column must be int64 or timestamp");
  CUDF_EXPECTS(seq_type.id() == cudf::type_id::UINT64, "__sequence must be uint64");
  CUDF_EXPECTS(op_type.id() == cudf::type_id::UINT8, "__op_type must be uint8");

  for (cudf::size_type i = 0; i < ncols; ++i) {
    if (i == pk_idx || i == time_idx || i == seq_idx || i == op_idx) {
      continue;
    }
    CUDF_EXPECTS(cudf::is_fixed_width(first.column(i).type()),
                 "v2 merge only supports fixed-width field columns");
  }
}

char const* specialized_pk_merge_fallback_reason(std::vector<cudf::table_view> const& inputs,
                                                 cudf::size_type pk_idx)
{
  auto const& pk_col = inputs.front().column(pk_idx);
  if (pk_col.type().id() == cudf::type_id::STRING) {
    return nullptr;
  }
  if (!cudf::is_dictionary(pk_col.type())) {
    return "pk_not_string_or_dictionary";
  }
  if (cudf::dictionary_column_view(pk_col).keys().type().id() != cudf::type_id::STRING) {
    return "pk_dictionary_keys_not_string";
  }
  return nullptr;
}

bool supports_specialized_pk_merge(std::vector<cudf::table_view> const& inputs,
                                   cudf::size_type pk_idx)
{
  return specialized_pk_merge_fallback_reason(inputs, pk_idx) == nullptr;
}

std::unique_ptr<cudf::table> fallback_to_cudf_merge(std::vector<cudf::table_view> const& inputs,
                                                    cudf::size_type pk_idx,
                                                    cudf::size_type time_idx,
                                                    cudf::size_type seq_idx,
                                                    cudf::size_type op_idx,
                                                    char const* reason)
{
  log_debug(std::string("cuDF full sort: ") + (reason ? reason : "baseline"));
  // cudf::merge in cuDF 26.02 crashes on large STRING columns regardless of
  // whether inputs are sorted. Fallback to concatenate + sort_by_key which is
  // always correct and avoids the merge.cu:276 cudaErrorIllegalAddress bug.
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  auto make_keys = [&](cudf::table_view const& tv) {
    return cudf::table_view({tv.column(pk_idx),
                             tv.column(time_idx),
                             tv.column(seq_idx),
                             tv.column(op_idx)});
  };

  std::unique_ptr<cudf::table> concatenated;
  auto input = inputs.front();
  if (inputs.size() > 1) {
    concatenated = cudf::concatenate(inputs, stream, mr);
    input = concatenated->view();
  }
  return cudf::sort_by_key(input,
                           make_keys(input),
                           {cudf::order::ASCENDING,
                            cudf::order::ASCENDING,
                            cudf::order::DESCENDING,
                            cudf::order::DESCENDING},
                           {cudf::null_order::AFTER,
                            cudf::null_order::AFTER,
                            cudf::null_order::AFTER,
                            cudf::null_order::AFTER},
                           stream,
                           mr);
}

std::unique_ptr<cudf::table> dedup_sorted_rows(cudf::table_view const& table,
                                            cudf::size_type pk_idx,
                                            cudf::size_type time_idx)
{
  std::vector<cudf::size_type> key_indices = {pk_idx, time_idx};
  return cudf::unique(table,
                      key_indices,
                      cudf::duplicate_keep_option::KEEP_FIRST,
                      cudf::null_equality::EQUAL);
}

NormalizedPkInputs normalize_pk_inputs(std::vector<cudf::table_view> const& inputs,
                                      cudf::size_type pk_idx,
                                      rmm::cuda_stream_view stream,
                                      rmm::device_async_resource_ref mr)
{
  auto normalized = NormalizedPkInputs{};
  normalized.original_pk_type = inputs.front().column(pk_idx).type();
  normalized.views.reserve(inputs.size());

  if (cudf::is_dictionary(normalized.original_pk_type)) {
    normalized.views.assign(inputs.begin(), inputs.end());
    return normalized;
  }

  normalized.owned_pk_columns.reserve(inputs.size());
  for (auto const& input : inputs) {
    normalized.owned_pk_columns.push_back(
      cudf::dictionary::encode(input.column(pk_idx), cudf::data_type{cudf::type_id::INT32}, stream, mr));

    std::vector<cudf::column_view> columns;
    columns.reserve(input.num_columns());
    for (cudf::size_type col_idx = 0; col_idx < input.num_columns(); ++col_idx) {
      if (col_idx == pk_idx) {
        columns.push_back(normalized.owned_pk_columns.back()->view());
      } else {
        columns.push_back(input.column(col_idx));
      }
    }

    normalized.views.emplace_back(std::move(columns));
  }
  return normalized;
}

std::unique_ptr<cudf::table> concatenate_dictionary_keys(std::vector<cudf::table_view> const& inputs,
                                                         cudf::size_type pk_idx,
                                                         rmm::cuda_stream_view stream,
                                                         rmm::device_async_resource_ref mr)
{
  std::vector<std::vector<cudf::column_view>> key_views_storage;
  std::vector<cudf::table_view> key_views;
  key_views_storage.reserve(inputs.size());
  key_views.reserve(inputs.size());

  for (auto const& input : inputs) {
    auto const dict = cudf::dictionary_column_view(input.column(pk_idx));
    key_views_storage.push_back({dict.keys()});
    key_views.emplace_back(key_views_storage.back());
  }

  return cudf::concatenate(key_views, stream, mr);
}

PackedKeyBuffers build_packed_key_chunks(cudf::column_view const& keys,
                                         rmm::cuda_stream_view stream)
{
  auto const strings_view = cudf::strings_column_view(keys);
  auto const offsets      = strings_view.offsets().begin<cudf::size_type>() + strings_view.offset();
  auto const chars        = strings_view.chars_begin(stream);
  auto const num_keys     = keys.size();

  auto const max_len = thrust::transform_reduce(
    rmm::exec_policy_nosync(stream),
    thrust::make_counting_iterator<cudf::size_type>(0),
    thrust::make_counting_iterator<cudf::size_type>(num_keys),
    string_length_at{offsets},
    cudf::size_type{0},
    thrust::maximum<cudf::size_type>{});
  auto const num_chunks = (max_len + 3) / 4;

  PackedKeyBuffers packed(static_cast<cudf::size_type>(num_keys) * num_chunks, stream);
  packed.num_keys   = num_keys;
  packed.num_chunks = num_chunks;

  if (num_keys == 0 || num_chunks == 0) { return packed; }

  constexpr int block_size = 256;
  auto const total = num_keys * num_chunks;
  auto const grid  = static_cast<unsigned>((total + block_size - 1) / block_size);
  pack_key_chunks_kernel<<<grid, block_size, 0, stream.value()>>>(
    offsets, chars, num_keys, num_chunks, packed.chunks.data());
  CUDF_CHECK_CUDA(stream.value());
  return packed;
}

void radix_sort_dictionary_order(PackedKeyBuffers const& packed,
                                 rmm::device_uvector<cudf::size_type>& order,
                                 rmm::cuda_stream_view stream)
{
  if (packed.num_keys == 0 || packed.num_chunks == 0) { return; }

  auto gather_keys_in  = rmm::device_uvector<uint64_t>(packed.num_keys, stream);
  auto gather_keys_out = rmm::device_uvector<uint64_t>(packed.num_keys, stream);
  auto order_out       = rmm::device_uvector<cudf::size_type>(packed.num_keys, stream);

  std::size_t tmp_bytes = 0;
  cub::DeviceRadixSort::SortPairs(nullptr,
                                  tmp_bytes,
                                  gather_keys_in.data(),
                                  gather_keys_out.data(),
                                  order.data(),
                                  order_out.data(),
                                  packed.num_keys,
                                  0,
                                  sizeof(uint64_t) * 8,
                                  stream.value());
  auto tmp_storage = rmm::device_buffer(tmp_bytes, stream);

  auto* order_in_ptr  = order.data();
  auto* order_out_ptr = order_out.data();
  for (cudf::size_type chunk_idx = packed.num_chunks; chunk_idx > 0; --chunk_idx) {
    auto const* chunk_base = packed.chunks.data() + (chunk_idx - 1) * packed.num_keys;
    constexpr int block_size = 256;
    auto const grid = static_cast<unsigned>((packed.num_keys + block_size - 1) / block_size);
    gather_chunk_keys_kernel<<<grid, block_size, 0, stream.value()>>>(
      chunk_base, order_in_ptr, packed.num_keys, gather_keys_in.data());
    CUDF_CHECK_CUDA(stream.value());

    cub::DeviceRadixSort::SortPairs(tmp_storage.data(),
                                    tmp_bytes,
                                    gather_keys_in.data(),
                                    gather_keys_out.data(),
                                    order_in_ptr,
                                    order_out_ptr,
                                    packed.num_keys,
                                    0,
                                    sizeof(uint64_t) * 8,
                                    stream.value());
    CUDF_CHECK_CUDA(stream.value());
    std::swap(order_in_ptr, order_out_ptr);
  }

  if (order_in_ptr != order.data()) {
    thrust::copy(rmm::exec_policy_nosync(stream), order_in_ptr, order_in_ptr + packed.num_keys, order.begin());
  }
}

DictionaryMergeResult merge_dictionaries_radix(std::vector<cudf::table_view> const& inputs,
                                               cudf::size_type pk_idx,
                                               rmm::cuda_stream_view stream,
                                               rmm::device_async_resource_ref mr)
{
  auto all_keys    = concatenate_dictionary_keys(inputs, pk_idx, stream, mr);
  auto const total = all_keys->num_rows();

  auto packed = build_packed_key_chunks(all_keys->view().column(0), stream);

  auto order = rmm::device_uvector<cudf::size_type>(total, stream);
  thrust::sequence(rmm::exec_policy_nosync(stream), order.begin(), order.end(), 0);
  radix_sort_dictionary_order(packed, order, stream);

  auto unique_starts = rmm::device_uvector<cudf::size_type>(total, stream);
  if (total > 0) {
    constexpr int block_size = 256;
    auto const grid = static_cast<unsigned>((total + block_size - 1) / block_size);
    mark_unique_sorted_keys_kernel<<<grid, block_size, 0, stream.value()>>>(
      packed.chunks.data(), order.data(), packed.num_keys, packed.num_chunks, unique_starts.data());
    CUDF_CHECK_CUDA(stream.value());
  }

  auto const unique_count = static_cast<cudf::size_type>(thrust::reduce(
    rmm::exec_policy_nosync(stream), unique_starts.begin(), unique_starts.end(), cudf::size_type{0}));

  auto global_id_scan    = rmm::device_uvector<cudf::size_type>(total, stream);
  auto global_ids_sorted = rmm::device_uvector<uint32_t>(total, stream);
  if (total > 0) {
    thrust::inclusive_scan(rmm::exec_policy_nosync(stream),
                           unique_starts.begin(),
                           unique_starts.end(),
                           global_id_scan.begin());
    thrust::transform(rmm::exec_policy_nosync(stream),
                      global_id_scan.begin(),
                      global_id_scan.end(),
                      global_ids_sorted.begin(),
                      scan_to_global_id{});
  }

  auto unique_original_indices = rmm::device_uvector<cudf::size_type>(unique_count, stream);
  thrust::copy_if(rmm::exec_policy_nosync(stream),
                  order.begin(),
                  order.end(),
                  unique_starts.begin(),
                  unique_original_indices.begin(),
                  is_nonzero{});

  auto unique_indices_col = make_numeric_column_from_uvector(unique_original_indices,
                                                             cudf::data_type{cudf::type_id::INT32},
                                                             stream,
                                                             mr);
  auto gathered_keys = cudf::gather(cudf::table_view{{all_keys->view().column(0)}},
                                    unique_indices_col->view(),
                                    cudf::out_of_bounds_policy::DONT_CHECK,
                                    stream,
                                    mr);
  auto gathered_cols = gathered_keys->release();

  auto all_to_global_uv = rmm::device_uvector<uint32_t>(total, stream);
  if (total > 0) {
    thrust::scatter(rmm::exec_policy_nosync(stream),
                    global_ids_sorted.begin(),
                    global_ids_sorted.end(),
                    order.begin(),
                    all_to_global_uv.begin());
  }
  auto all_to_global = make_numeric_column_from_uvector(all_to_global_uv,
                                                        cudf::data_type{cudf::type_id::UINT32},
                                                        stream,
                                                        mr);

  std::vector<cudf::size_type> split_points;
  split_points.reserve(inputs.size() > 0 ? inputs.size() - 1 : 0);
  cudf::size_type running_size = 0;
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto const dict = cudf::dictionary_column_view(inputs[i].column(pk_idx));
    running_size += dict.keys_size();
    if (i + 1 < inputs.size()) {
      split_points.push_back(running_size);
    }
  }
  auto local_to_global = cudf::split(all_to_global->view(), split_points, stream);

  return DictionaryMergeResult{
    std::move(gathered_cols.front()),
    std::move(all_to_global),
    std::move(local_to_global),
  };
}

template <typename Storage>
__global__ void gather_fixed_width_rows(cudf::table_device_view const* inputs,
                                         int32_t const* table_ids, int32_t const* row_ids,
                                         cudf::size_type column, cudf::size_type rows,
                                         Storage* output, cudf::bitmask_type* mask)
{
  auto const row = static_cast<cudf::size_type>(blockIdx.x) * blockDim.x + threadIdx.x;
  bool valid = false;
  if (row < rows) {
    auto const& source = inputs[table_ids[row]].column(column);
    auto const source_row = row_ids[row];
    valid = source.is_valid(source_row);
    if (valid) {
      output[row] = static_cast<Storage const*>(source.head())[source.offset() + source_row];
    }
  }
  if (mask != nullptr) {
    // One warp owns each mask word, including the final partial word.
    auto const bits = __ballot_sync(0xffffffff, valid);
    if (threadIdx.x % 32 == 0 && row < rows) {
      mask[row / 32] = bits;
    }
  }
}

std::unique_ptr<cudf::table> materialize_output_from_row_refs(
  cudf::table_view const& deduped_row_refs,
  std::vector<cudf::table_view> const& inputs,
  cudf::column_view const& global_keys,
  cudf::size_type pk_idx,
  cudf::data_type original_pk_type,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr)
{
  auto const table_ids = deduped_row_refs.column(kRowRefTableIdIdx).data<int32_t>();
  auto const row_ids = deduped_row_refs.column(kRowRefRowIdxIdx).data<int32_t>();
  auto const sorted_global_pk = deduped_row_refs.column(kRowRefGlobalPkIdx);
  auto const output_row_count = deduped_row_refs.num_rows();
  using DeviceView = decltype(cudf::table_device_view::create(inputs.front(), stream));
  std::vector<DeviceView> owned_views;
  std::vector<cudf::table_device_view> host_views;
  owned_views.reserve(inputs.size());
  host_views.reserve(inputs.size());
  for (auto const& input : inputs) {
    owned_views.push_back(cudf::table_device_view::create(input, stream));
    host_views.push_back(*owned_views.back());
  }
  rmm::device_uvector<cudf::table_device_view> device_views(inputs.size(), stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(device_views.data(), host_views.data(),
                                host_views.size() * sizeof(cudf::table_device_view),
                                cudaMemcpyHostToDevice, stream.value()));

  std::vector<std::unique_ptr<cudf::column>> output_columns;
  std::vector<cudf::bitmask_type const*> masks;
  std::vector<cudf::size_type> nullable_columns;
  for (cudf::size_type col = 0; col < inputs.front().num_columns(); ++col) {
    if (col == pk_idx) {
      output_columns.push_back(nullptr);
      continue;
    }
    auto const type = inputs.front().column(col).type();
    auto const has_nulls = std::any_of(inputs.begin(), inputs.end(), [col](auto const& input) {
      return input.column(col).has_nulls();
    });
    auto output = cudf::make_fixed_width_column(
        type, output_row_count,
        has_nulls ? cudf::mask_state::UNINITIALIZED : cudf::mask_state::UNALLOCATED, stream, mr);
    auto view = output->mutable_view();
    auto launch = [&]<typename Storage>() {
      gather_fixed_width_rows<<<(output_row_count + 255) / 256, 256, 0, stream.value()>>>(
          device_views.data(), table_ids, row_ids, col, output_row_count,
          static_cast<Storage*>(view.head()), view.null_mask());
    };
    // Copy storage bits without changing timestamp, decimal, or nullable types.
    switch (cudf::size_of(type)) {
      case 1: launch.template operator()<uint8_t>(); break;
      case 2: launch.template operator()<uint16_t>(); break;
      case 4: launch.template operator()<uint32_t>(); break;
      case 8: launch.template operator()<uint64_t>(); break;
      case 16: launch.template operator()<uint4>(); break;
      default: CUDF_FAIL("unsupported fixed-width column size");
    }
    CUDF_CHECK_CUDA(stream.value());
    if (has_nulls) {
      masks.push_back(view.null_mask());
      nullable_columns.push_back(col);
    }
    output_columns.push_back(std::move(output));
  }
  if (!masks.empty()) {
    auto const null_counts = cudf::batch_null_count(masks, 0, output_row_count, stream);
    for (size_t i = 0; i < masks.size(); ++i) {
      output_columns[nullable_columns[i]]->set_null_count(null_counts[i]);
    }
  }
  if (original_pk_type.id() == cudf::type_id::STRING) {
    auto keys = cudf::gather(cudf::table_view{{global_keys}}, sorted_global_pk,
                             cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);
    output_columns[pk_idx] = std::move(keys->release().front());
  } else {
    auto indices = std::make_unique<cudf::column>(sorted_global_pk, stream, mr);
    auto keys = std::make_unique<cudf::column>(global_keys, stream, mr);
    output_columns[pk_idx] =
        cudf::make_dictionary_column(std::move(keys), std::move(indices), stream, mr);
  }
  return std::make_unique<cudf::table>(std::move(output_columns));
}

template <typename T>
std::unique_ptr<cudf::column> take_numeric_column(rmm::device_uvector<T>& data, cudf::type_id type)
{
  auto const size = static_cast<cudf::size_type>(data.size());
  return std::make_unique<cudf::column>(cudf::data_type{type}, size, data.release(),
                                        rmm::device_buffer{}, 0);
}

struct AdjacentPkChange {
  cudf::column_device_view pk;
  __device__ uint32_t operator()(cudf::size_type row) const
  {
    return row == 0 || pk.element<cudf::string_view>(row) != pk.element<cudf::string_view>(row - 1);
  }
};

struct AdjacentRowChange {
  AdjacentPkChange pk_change;
  int64_t const* time;
  __device__ bool operator()(cudf::size_type row) const
  {
    return pk_change(row) || time[row] != time[row - 1];
  }
};

merge_and_dedup_result concatenate_and_dedup(std::vector<cudf::table_view> const& inputs,
                                             cudf::size_type pk_idx, cudf::size_type time_idx,
                                             bool retain_pk_mapping,
                                             merge_and_dedup_profile* profile,
                                             rmm::cuda_stream_view stream,
                                             rmm::device_async_resource_ref mr)
{
  auto const started = std::chrono::steady_clock::now();
  // Decode local dictionaries independently; no dictionary alignment or row sort
  // is needed for ranges that are already in PK order.
  auto const original_type = inputs.front().column(pk_idx).type();
  std::vector<std::unique_ptr<cudf::column>> decoded;
  std::vector<cudf::table_view> views;
  for (auto const& input : inputs) {
    if (cudf::is_dictionary(original_type)) {
      decoded.push_back(
          cudf::dictionary::decode(cudf::dictionary_column_view(input.column(pk_idx)), stream, mr));
      std::vector<cudf::column_view> replaced;
      for (cudf::size_type i = 0; i < input.num_columns(); ++i) {
        replaced.push_back(i == pk_idx ? decoded.back()->view() : input.column(i));
      }
      views.emplace_back(replaced);
    } else {
      views.push_back(input);
    }
  }
  std::unique_ptr<cudf::table> concatenated;
  auto input = views.front();
  if (views.size() > 1) {
    concatenated = cudf::concatenate(views, stream, mr);
    input = concatenated->view();
  }
  auto const count = input.num_rows();
  auto positions = rmm::device_uvector<cudf::size_type>(count, stream);
  auto pk = cudf::column_device_view::create(input.column(pk_idx), stream);
  auto first = thrust::make_counting_iterator<cudf::size_type>(0);
  auto last = thrust::copy_if(
      rmm::exec_policy(stream), first, first + count, positions.begin(),
      AdjacentRowChange{{*pk}, input.column(time_idx).data<int64_t>()});
  positions.resize(last - positions.begin(), stream);
  std::unique_ptr<cudf::table> output;
  if (positions.size() == static_cast<size_t>(count)) {
    // The gather is the identity; reuse an owned concatenation when available.
    output = concatenated ? std::move(concatenated)
                          : std::make_unique<cudf::table>(input, stream, mr);
  } else {
    auto map = take_numeric_column(positions, cudf::type_id::INT32);
    output = cudf::gather(input, map->view(), cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);
  }
  std::unique_ptr<cudf::column> keys;
  std::unique_ptr<cudf::column> ids;
  if (retain_pk_mapping) {
    // Compare each adjacent PK pair once, as the standalone index does. The
    // IDs keep the UINT32 type of the packed-merge gids.
    auto mapping = gpu_build_sorted_pk_map(output->view().column(pk_idx), stream, mr);
    keys = std::move(mapping.keys);
    auto const rows = mapping.ids->size();
    auto contents = mapping.ids->release();
    ids = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::UINT32}, rows,
                                         std::move(*contents.data), rmm::device_buffer{}, 0);
  }
  if (cudf::is_dictionary(original_type)) {
    auto columns = output->release();
    columns[pk_idx] = cudf::dictionary::encode(columns[pk_idx]->view(),
                                               cudf::data_type{cudf::type_id::INT32}, stream, mr);
    output = std::make_unique<cudf::table>(std::move(columns));
  }
  stream.synchronize();
  if (profile) {
    profile->execution_path = 1;
    profile->dedup_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - started)
                            .count();
  }
  return {std::move(output), std::move(keys), std::move(ids)};
}

struct KeyExtents {
  uint64_t time_min = UINT64_MAX, time_max = 0;
  uint64_t seq_min = UINT64_MAX, seq_max = 0;
  uint64_t op_min = UINT64_MAX, op_max = 0;
};

struct ReadKeyExtents {
  int64_t const* time;
  uint64_t const* seq;
  uint8_t const* op;
  __device__ KeyExtents operator()(cudf::size_type row) const
  {
    auto const t = static_cast<uint64_t>(time[row]) ^ (uint64_t{1} << 63);
    return {t, t, seq[row], seq[row], op[row], op[row]};
  }
};

struct CombineKeyExtents {
  __host__ __device__ KeyExtents operator()(KeyExtents a, KeyExtents b) const
  {
    return {a.time_min < b.time_min ? a.time_min : b.time_min,
            a.time_max > b.time_max ? a.time_max : b.time_max,
            a.seq_min < b.seq_min ? a.seq_min : b.seq_min,
            a.seq_max > b.seq_max ? a.seq_max : b.seq_max,
            a.op_min < b.op_min ? a.op_min : b.op_min,
            a.op_max > b.op_max ? a.op_max : b.op_max};
  }
};

struct KeyLayout {
  KeyExtents extents;
  int time_bits, seq_bits, op_bits, gid_bits;
  __host__ __device__ int suffix_bits() const { return seq_bits + op_bits; }
  __host__ __device__ int gid_shift() const { return time_bits + suffix_bits(); }
};

struct alignas(16) WideKey {
  uint64_t high = 0, low = 0;

  __host__ __device__ bool operator<(WideKey other) const
  {
    return high < other.high || (high == other.high && low < other.low);
  }
  __host__ __device__ bool operator!=(WideKey other) const
  {
    return high != other.high || low != other.low;
  }
  __host__ __device__ explicit operator uint32_t() const { return static_cast<uint32_t>(low); }
};

struct WideKeyDecomposer {
  __host__ __device__ auto operator()(WideKey& key) const
  {
    return cuda::std::tie(key.high, key.low);
  }
};

__device__ uint64_t append_key(uint64_t prefix, uint64_t value, int bits)
{
  return bits == 64 ? value : (prefix << bits) | value;
}

__device__ WideKey append_key(WideKey prefix, uint64_t value, int bits)
{
  if (bits == 0) { return prefix; }
  if (bits == 64) { return {prefix.low, value}; }
  return {(prefix.high << bits) | (prefix.low >> (64 - bits)),
          (prefix.low << bits) | value};
}

__device__ uint64_t key_prefix(uint64_t key, int bits)
{
  return bits >= 64 ? 0 : key >> bits;
}

__device__ WideKey key_prefix(WideKey key, int bits)
{
  if (bits == 0) { return key; }
  if (bits >= 128) { return {}; }
  if (bits >= 64) { return {0, key.high >> (bits - 64)}; }
  return {key.high >> bits, (key.low >> bits) | (key.high << (64 - bits))};
}

template <typename Key>
__global__ void pack_compaction_keys(int32_t const* local_ids, uint32_t const* local_to_global,
                                     int64_t const* time, uint64_t const* seq,
                                     uint8_t const* op, cudf::size_type rows,
                                     cudf::size_type offset, KeyLayout layout, Key* keys,
                                     int32_t* refs)
{
  auto const row = static_cast<cudf::size_type>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows) {
    return;
  }
  auto key = append_key(Key{}, local_to_global[local_ids[row]], layout.gid_bits);
  key = append_key(
      key, (static_cast<uint64_t>(time[row]) ^ (uint64_t{1} << 63)) - layout.extents.time_min,
      layout.time_bits);
  key = append_key(key, layout.extents.seq_max - seq[row], layout.seq_bits);
  keys[offset + row] = append_key(key, layout.extents.op_max - op[row], layout.op_bits);
  refs[offset + row] = offset + row;
}

template <typename Key>
struct PackedRowChange {
  Key const* keys;
  int suffix_bits;
  __device__ bool operator()(cudf::size_type row) const
  {
    return row == 0 || key_prefix(keys[row], suffix_bits) != key_prefix(keys[row - 1], suffix_bits);
  }
};

template <typename Key>
struct PackedGid {
  int shift;
  __device__ uint32_t operator()(Key key) const
  {
    return static_cast<uint32_t>(key_prefix(key, shift));
  }
};

struct FlatRefSource {
  int32_t const* offsets;
  int32_t sources;
  __device__ thrust::tuple<int32_t, int32_t> operator()(int32_t ref) const
  {
    int32_t source = 0;
    while (source + 1 < sources && ref >= offsets[source + 1]) {
      ++source;
    }
    return thrust::make_tuple(source, ref - offsets[source]);
  }
};

merge_and_dedup_result merge_packed_inputs(NormalizedPkInputs const& inputs,
                                           DictionaryMergeResult& dictionary,
                                           cudf::size_type pk_idx, cudf::size_type time_idx,
                                           cudf::size_type seq_idx, cudf::size_type op_idx,
                                           bool retain_pk_mapping, merge_and_dedup_profile* profile,
                                           rmm::cuda_stream_view stream,
                                           rmm::device_async_resource_ref mr,
                                           bool sort_inputs)
{
  auto const started = std::chrono::steady_clock::now();
  KeyExtents extents;
  int64_t total = 0;
  std::vector<int32_t> offsets;
  for (auto const& input : inputs.views) {
    offsets.push_back(static_cast<int32_t>(total));
    total += input.num_rows();
    CUDF_EXPECTS(total <= std::numeric_limits<int32_t>::max(),
                 "partition exceeds int32 row references");
    // Null tag values are encoded inside the non-null primary-key strings.
    for (auto column : {pk_idx, time_idx, seq_idx, op_idx}) {
      CUDF_EXPECTS(!input.column(column).has_nulls(),
                   "packed compaction requires non-null sort columns");
    }
    auto first = thrust::make_counting_iterator<cudf::size_type>(0);
    extents = CombineKeyExtents{}(
        extents, thrust::transform_reduce(rmm::exec_policy(stream), first, first + input.num_rows(),
                                          ReadKeyExtents{input.column(time_idx).data<int64_t>(),
                                                         input.column(seq_idx).data<uint64_t>(),
                                                         input.column(op_idx).data<uint8_t>()},
                                          KeyExtents{}, CombineKeyExtents{}));
  }
  if (total == 0) {
    if (profile) {
      profile->execution_path = 2;
    }
    return merge_and_dedup_result{cudf::empty_like(inputs.views.front()),
                                  retain_pk_mapping ? std::move(dictionary.global_keys) : nullptr,
                                  retain_pk_mapping ? cudf::make_empty_column(cudf::type_id::UINT32)
                                                    : nullptr};
  }
  KeyLayout layout{
      extents, static_cast<int>(std::bit_width(extents.time_max - extents.time_min)),
      static_cast<int>(std::bit_width(extents.seq_max - extents.seq_min)),
      static_cast<int>(std::bit_width(extents.op_max - extents.op_min)),
      static_cast<int>(std::bit_width(static_cast<uint64_t>(dictionary.global_keys->size() - 1)))};
  CUDF_EXPECTS(layout.gid_shift() + layout.gid_bits <= 128,
               "packed compaction key exceeds 128 bits (gid=" + std::to_string(layout.gid_bits) +
                   ", time=" + std::to_string(layout.time_bits) +
                   ", sequence=" + std::to_string(layout.seq_bits) +
                   ", op=" + std::to_string(layout.op_bits) + ")");

  auto merge = [&]<typename Key>() -> merge_and_dedup_result {
    rmm::device_uvector<Key> keys_a(total, stream), keys_b(total, stream);
    rmm::device_uvector<int32_t> refs_a(total, stream), refs_b(total, stream);
    std::vector<std::pair<int32_t, int32_t>> runs;
    for (size_t i = 0; i < inputs.views.size(); ++i) {
      auto const& input = inputs.views[i];
      if (input.num_rows() == 0) {
        continue;
      }
      auto const local_ids = cudf::dictionary_column_view(input.column(pk_idx)).get_indices_annotated();
      pack_compaction_keys<<<(input.num_rows() + 255) / 256, 256, 0, stream.value()>>>(
          local_ids.data<int32_t>(), dictionary.local_to_global[i].data<uint32_t>(),
          input.column(time_idx).data<int64_t>(),
          input.column(seq_idx).data<uint64_t>(), input.column(op_idx).data<uint8_t>(),
          input.num_rows(), offsets[i], layout, keys_a.data(), refs_a.data());
      CUDF_CHECK_CUDA(stream.value());
      runs.emplace_back(offsets[i], input.num_rows());
    }
    // All merges use this stream, so one grow-only workspace serves every pair.
    rmm::device_buffer temporary(0, stream, mr);
    if (sort_inputs) {
      size_t bytes = 0;
      auto sort = [&](void* storage) {
        if constexpr (sizeof(Key) == sizeof(uint64_t)) {
          return cub::DeviceRadixSort::SortPairs(
              storage, bytes, keys_a.data(), keys_b.data(), refs_a.data(), refs_b.data(),
              total, 0, 64, stream.value());
        } else {
          return cub::DeviceRadixSort::SortPairs(
              storage, bytes, keys_a.data(), keys_b.data(), refs_a.data(), refs_b.data(),
              total, WideKeyDecomposer{}, 0, layout.gid_shift() + layout.gid_bits, stream.value());
        }
      };
      CUDF_CUDA_TRY(sort(nullptr));
      temporary.resize(bytes, stream);
      CUDF_CUDA_TRY(sort(temporary.data()));
      std::swap(keys_a, keys_b);
      std::swap(refs_a, refs_b);
      runs = {{0, static_cast<int32_t>(total)}};
    }
    while (runs.size() > 1) {
      std::vector<std::pair<int32_t, int32_t>> next;
      for (size_t i = 0; i < runs.size(); i += 2) {
        auto const [start, count] = runs[i];
        if (i + 1 == runs.size()) {
          CUDF_CUDA_TRY(cudaMemcpyAsync(keys_b.data() + start, keys_a.data() + start,
                                        count * sizeof(Key), cudaMemcpyDeviceToDevice,
                                        stream.value()));
          CUDF_CUDA_TRY(cudaMemcpyAsync(refs_b.data() + start, refs_a.data() + start,
                                        count * sizeof(int32_t), cudaMemcpyDeviceToDevice,
                                        stream.value()));
          next.push_back(runs[i]);
          continue;
        }
        auto const [right, right_count] = runs[i + 1];
        size_t bytes = 0;
        CUDF_CUDA_TRY(cub::DeviceMerge::MergePairs(
            nullptr, bytes, keys_a.data() + start, refs_a.data() + start, count,
            keys_a.data() + right, refs_a.data() + right, right_count, keys_b.data() + start,
            refs_b.data() + start, cuda::std::less<>{}, stream.value()));
        if (bytes > temporary.size()) {
          temporary.resize(bytes, stream);
        }
        CUDF_CUDA_TRY(cub::DeviceMerge::MergePairs(
            temporary.data(), bytes, keys_a.data() + start, refs_a.data() + start, count,
            keys_a.data() + right, refs_a.data() + right, right_count, keys_b.data() + start,
            refs_b.data() + start, cuda::std::less<>{}, stream.value()));
        next.emplace_back(start, count + right_count);
      }
      std::swap(keys_a, keys_b);
      std::swap(refs_a, refs_b);
      runs = std::move(next);
    }
    stream.synchronize();
    auto const merged_at = std::chrono::steady_clock::now();
    temporary.resize(0, stream);
    temporary.shrink_to_fit(stream);
    // The last merge's input-side reference buffer now holds the surviving rows.
    keys_b.resize(0, stream);
    keys_b.shrink_to_fit(stream);
    auto first = thrust::make_counting_iterator<cudf::size_type>(0);
    auto keep = PackedRowChange<Key>{keys_a.data(), layout.suffix_bits()};
    auto gids = rmm::device_uvector<uint32_t>(total, stream);
    auto gid_values = thrust::make_transform_iterator(keys_a.begin(), PackedGid<Key>{layout.gid_shift()});
    auto source_rows = thrust::make_zip_iterator(thrust::make_tuple(refs_a.begin(), gid_values));
    auto output_rows = thrust::make_zip_iterator(thrust::make_tuple(refs_b.begin(), gids.begin()));
    auto end = thrust::copy_if(rmm::exec_policy(stream), source_rows, source_rows + total, first,
                               output_rows, keep);
    auto const survivors = static_cast<int32_t>(end - output_rows);
    gids.resize(survivors, stream);
    keys_a.resize(0, stream);
    keys_a.shrink_to_fit(stream);
    refs_a.resize(0, stream);
    refs_a.shrink_to_fit(stream);
    refs_b.resize(survivors, stream);
    // Retained IDs must own only the output rows, not the input-sized capacity.
    gids.shrink_to_fit(stream);
#ifdef GPU_COMPACTOR_KEY_ORDERING_BENCHMARK
    stream.synchronize();
#endif
    auto const deduped_at = std::chrono::steady_clock::now();
    auto device_offsets = rmm::device_uvector<int32_t>(offsets.size(), stream);
    CUDF_CUDA_TRY(cudaMemcpyAsync(device_offsets.data(), offsets.data(),
                                  offsets.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                                  stream.value()));
    auto table_ids = rmm::device_uvector<int32_t>(survivors, stream);
    auto row_ids = rmm::device_uvector<int32_t>(survivors, stream);
    auto source_positions =
        thrust::make_zip_iterator(thrust::make_tuple(table_ids.begin(), row_ids.begin()));
    thrust::transform(rmm::exec_policy_nosync(stream), refs_b.begin(), refs_b.end(), source_positions,
                        FlatRefSource{device_offsets.data(), static_cast<int32_t>(offsets.size())});
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(take_numeric_column(table_ids, cudf::type_id::INT32));
    columns.push_back(take_numeric_column(row_ids, cudf::type_id::INT32));
    columns.push_back(take_numeric_column(gids, cudf::type_id::UINT32));
    auto row_refs = std::make_unique<cudf::table>(std::move(columns));
    auto output = materialize_output_from_row_refs(row_refs->view(), inputs.views,
                                                   dictionary.global_keys->view(), pk_idx,
                                                   inputs.original_pk_type, stream, mr);
    std::unique_ptr<cudf::column> retained_ids;
    if (retain_pk_mapping) {
      retained_ids = std::move(row_refs->release()[kRowRefGlobalPkIdx]);
    }
    stream.synchronize();
    if (profile) {
      profile->execution_path = sort_inputs ? 4 : 2;
#ifdef GPU_COMPACTOR_KEY_ORDERING_BENCHMARK
      profile->synchronized_merge_ms =
          std::chrono::duration<double, std::milli>(merged_at - started).count();
      profile->synchronized_dedup_ms =
          std::chrono::duration<double, std::milli>(deduped_at - merged_at).count();
      profile->synchronized_materialize_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - deduped_at).count();
#endif
      profile->sort_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(merged_at - started).count();
      profile->dedup_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(deduped_at - merged_at).count();
      profile->materialize_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - deduped_at)
                                    .count();
    }
    return merge_and_dedup_result{std::move(output),
                                  retain_pk_mapping ? std::move(dictionary.global_keys) : nullptr,
                                  std::move(retained_ids)};
  };
  return layout.gid_shift() + layout.gid_bits <= 64 ? merge.template operator()<uint64_t>()
                                                   : merge.template operator()<WideKey>();
}

}  // namespace

merge_and_dedup_result merge_and_dedup_compaction_tables(
    const std::vector<cudf::table_view>& inputs, cudf::size_type pk_idx, cudf::size_type time_idx,
    cudf::size_type seq_idx, cudf::size_type op_idx, merge_backend backend,
    merge_and_dedup_profile* profile, bool retain_pk_mapping, bool merge_free)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  if (profile != nullptr) {
    profile->dict_ms = 0;
    profile->sort_ms = 0;
    profile->dedup_ms = 0;
    profile->materialize_ms = 0;
    profile->other_ms = 0;
    profile->bucket_count = 0;
    profile->execution_path = 3;
  }
  if (inputs.empty()) {
    return merge_and_dedup_result{std::make_unique<cudf::table>(), nullptr, nullptr};
  }

  validate_inputs(inputs, pk_idx, time_idx, seq_idx, op_idx);

  if (merge_free && backend != merge_backend::cudf) {
    return concatenate_and_dedup(inputs, pk_idx, time_idx, retain_pk_mapping, profile, stream, mr);
  }

  if (backend == merge_backend::cudf || !supports_specialized_pk_merge(inputs, pk_idx)) {
    auto const merge_start = std::chrono::steady_clock::now();
    auto merged = fallback_to_cudf_merge(inputs,
                                         pk_idx,
                                         time_idx,
                                         seq_idx,
                                         op_idx,
                                         specialized_pk_merge_fallback_reason(inputs, pk_idx));
    auto const merge_end = std::chrono::steady_clock::now();
    auto const dedup_start = std::chrono::steady_clock::now();
    auto deduped = dedup_sorted_rows(merged->view(), pk_idx, time_idx);
    auto const dedup_end = std::chrono::steady_clock::now();
    if (profile != nullptr) {
      profile->sort_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(merge_end - merge_start).count();
      profile->dedup_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(dedup_end - dedup_start).count();
      profile->bucket_count = 1;
    }
    return merge_and_dedup_result{std::move(deduped), nullptr, nullptr};
  }

  auto const t_start = std::chrono::steady_clock::now();
  auto normalized_inputs = normalize_pk_inputs(inputs, pk_idx, stream, mr);
  auto dict_merge = merge_dictionaries_radix(normalized_inputs.views, pk_idx, stream, mr);
#ifdef GPU_COMPACTOR_KEY_ORDERING_BENCHMARK
  stream.synchronize();
  if (profile) {
    profile->synchronized_dict_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();
  }
#endif

  if (profile) {
    profile->dict_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t_start).count();
  }
  return merge_packed_inputs(normalized_inputs, dict_merge, pk_idx, time_idx,
      seq_idx, op_idx, retain_pk_mapping, profile, stream, mr,
      backend == merge_backend::packed_sort);
}

}  // namespace gpu_compactor
