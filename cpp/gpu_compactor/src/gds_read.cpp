#include "gds_io.hpp"

#include <limits>

namespace gpu_compactor::gds {
namespace {

size_t align_up_read(size_t value, size_t alignment) {
  if (value > std::numeric_limits<size_t>::max() - alignment + 1) {
    throw std::overflow_error("GDS read size overflow");
  }
  return (value + alignment - 1) / alignment * alignment;
}

}  // namespace

GdsReadSlabPool::GdsReadSlabPool(size_t capacity, IoMode mode) : mode_(mode) {
  if (capacity < GDS_READ_SLAB_BYTES) {
    throw std::runtime_error("GDS read slot capacity must hold one 1 MiB slab");
  }
  slab_count_ = capacity / GDS_READ_SLAB_BYTES;
  auto const allocation_size =
      slab_count_ * GDS_READ_SLAB_BYTES + GDS_ALIGNMENT - 1;
  CUDF_CUDA_TRY(cudaMalloc(&allocation_, allocation_size));
  auto const address = reinterpret_cast<uintptr_t>(allocation_);
  aligned_offset_ = align_up_read(address, GDS_ALIGNMENT) - address;
  try {
    if (mode_ == IoMode::Gds) {
      kvikio::buffer_register(arena_data(), slab_count_ * GDS_READ_SLAB_BYTES);
      registered_ = true;
    } else {
      host_buffer_ = std::make_unique<PinnedBuffer>(slab_count_ * GDS_READ_SLAB_BYTES);
    }
    ready_events_.resize(slab_count_);
    states_.assign(slab_count_, SlabState::Free);
    for (size_t index = 0; index < slab_count_; ++index) {
      CUDF_CUDA_TRY(cudaEventCreateWithFlags(&ready_events_[index],
                                             cudaEventDisableTiming));
      free_slabs_.push_back(index);
    }
  } catch (...) {
    for (auto event : ready_events_) {
      if (event) {
        cudaEventDestroy(event);
      }
    }
    if (registered_) {
      try {
        kvikio::buffer_deregister(arena_data());
      } catch (...) {
      }
    }
    cudaFree(allocation_);
    allocation_ = nullptr;
    throw;
  }
}

GdsReadSlabPool::~GdsReadSlabPool() {
  for (size_t index = 0; index < slab_count_; ++index) {
    if (states_[index] == SlabState::D2dInFlight) {
      cudaEventSynchronize(ready_events_[index]);
    }
  }
  for (auto event : ready_events_) {
    if (event) {
      cudaEventDestroy(event);
    }
  }
  if (registered_) {
    try {
      kvikio::buffer_deregister(arena_data());
    } catch (...) {
    }
  }
  if (allocation_) {
    cudaFree(allocation_);
  }
}

size_t GdsReadSlabPool::acquire(int64_t& wait_us) {
  auto const started = std::chrono::steady_clock::now();
  std::unique_lock lock(mutex_);
  while (free_slabs_.empty()) {
    if (in_flight_slabs_.empty()) {
      available_.wait(lock, [&] {
        return !free_slabs_.empty() || !in_flight_slabs_.empty();
      });
      continue;
    }
    auto const slab = in_flight_slabs_.front();
    in_flight_slabs_.pop_front();
    states_[slab] = SlabState::Reclaiming;
    lock.unlock();
    CUDF_CUDA_TRY(cudaEventSynchronize(ready_events_[slab]));
    lock.lock();
    states_[slab] = SlabState::GdsInFlight;
    wait_us += std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::steady_clock::now() - started)
                   .count();
    return slab;
  }
  auto const slab = free_slabs_.front();
  free_slabs_.pop_front();
  states_[slab] = SlabState::GdsInFlight;
  auto const current =
      staging_current_.fetch_add(GDS_READ_SLAB_BYTES) + GDS_READ_SLAB_BYTES;
  update_atomic_peak(staging_peak_, current);
  wait_us += std::chrono::duration_cast<std::chrono::microseconds>(
                 std::chrono::steady_clock::now() - started)
                 .count();
  return slab;
}

void* GdsReadSlabPool::arena_data() const {
  return static_cast<uint8_t*>(allocation_) + aligned_offset_;
}

void* GdsReadSlabPool::slab_data(size_t slab_index) const {
  if (slab_index >= slab_count_) {
    throw std::out_of_range("GDS read slab index out of range");
  }
  return static_cast<uint8_t*>(arena_data()) + slab_index * GDS_READ_SLAB_BYTES;
}

size_t GdsReadSlabPool::read_slab(kvikio::FileHandle& file, size_t offset,
                                 size_t size, size_t slab,
                                 rmm::cuda_stream_view stream) {
  if (mode_ == IoMode::Gds) {
    return file.read(arena_data(), size, offset, slab * GDS_READ_SLAB_BYTES, false);
  }
  auto* host = host_buffer_->data() + slab * GDS_READ_SLAB_BYTES;
  pread_exact(file.fd(false), offset, host, size);
  CUDF_CUDA_TRY(cudaMemcpyAsync(slab_data(slab), host, size,
                                cudaMemcpyHostToDevice, stream.value()));
  return size;
}

void GdsReadSlabPool::mark_d2d_in_flight(size_t slab_index,
                                         cudaStream_t stream) {
  auto const record_status = cudaEventRecord(ready_events_[slab_index], stream);
  if (record_status != cudaSuccess) { cudaStreamSynchronize(stream); }
  CUDF_CUDA_TRY(record_status);
  try {
    std::lock_guard lock(mutex_);
    in_flight_slabs_.push_back(slab_index);
    states_[slab_index] = SlabState::D2dInFlight;
  } catch (...) {
    cudaEventSynchronize(ready_events_[slab_index]);
    throw;
  }
  available_.notify_all();
}

void GdsReadSlabPool::release(size_t slab_index) {
  {
    std::lock_guard lock(mutex_);
    states_[slab_index] = SlabState::Free;
    free_slabs_.push_back(slab_index);
    staging_current_.fetch_sub(GDS_READ_SLAB_BYTES);
  }
  available_.notify_all();
}

void GdsReadSlabPool::release_completed() {
  std::vector<size_t> completed;
  {
    std::lock_guard lock(mutex_);
    auto iterator = in_flight_slabs_.begin();
    while (iterator != in_flight_slabs_.end()) {
      auto const slab = *iterator;
      auto const query_status = cudaEventQuery(ready_events_[slab]);
      if (query_status == cudaSuccess) {
        states_[slab] = SlabState::Free;
        completed.push_back(slab);
        iterator = in_flight_slabs_.erase(iterator);
      } else if (query_status == cudaErrorNotReady) {
        ++iterator;
      } else {
        CUDF_CUDA_TRY(query_status);
      }
    }
    for (auto slab : completed) {
      free_slabs_.push_back(slab);
    }
    staging_current_.fetch_sub(completed.size() * GDS_READ_SLAB_BYTES);
  }
  if (!completed.empty()) {
    available_.notify_all();
  }
}

std::future<size_t>
GdsReadSlabPool::read_async(kvikio::FileHandle& file, size_t file_size,
                            size_t offset, size_t size, uint8_t* destination,
                            rmm::cuda_stream_view stream,
                            std::shared_ptr<PartitionIoStats> const& stats) {
  auto const direct_started = std::chrono::steady_clock::now();
  size_t completed = 0;
  while (completed < size) {
    auto const payload = std::min(GDS_MAX_PAYLOAD_BYTES, size - completed);
    auto const request_offset = offset + completed;
    auto const aligned_start = request_offset / GDS_ALIGNMENT * GDS_ALIGNMENT;
    auto const request_end = request_offset + payload;
    auto const aligned_end =
        std::min(file_size, align_up_read(request_end, GDS_ALIGNMENT));
    auto const aligned_size = aligned_end - aligned_start;
    int64_t pool_wait_us = 0;
    auto const slab = acquire(pool_wait_us);
    stats->read_pool_wait_us.fetch_add(pool_wait_us);
    try {
      auto const service_started = std::chrono::steady_clock::now();
      size_t bytes = 0;
      try {
        bytes = read_slab(file, aligned_start, aligned_size, slab, stream);
      } catch (std::exception const& error) {
        throw std::runtime_error(
            "GDS direct read failed at offset=" + std::to_string(aligned_start) +
            " size=" + std::to_string(aligned_size) +
            " file_size=" + std::to_string(file_size) + ": " + error.what());
      }
      auto const service_us =
          std::chrono::duration_cast<std::chrono::microseconds>(
              std::chrono::steady_clock::now() - service_started)
              .count();
      if (mode_ == IoMode::Gds) {
        stats->gds_service_us.fetch_add(service_us);
        stats->demand_gds_service_us.fetch_add(service_us);
      }
      if (bytes != aligned_size) {
        throw std::runtime_error("short GDS direct read at offset=" +
                                 std::to_string(aligned_start) + " expected=" +
                                 std::to_string(aligned_size) + " actual=" +
                                 std::to_string(bytes));
      }
      auto const relative = request_offset - aligned_start;
      CUDF_CUDA_TRY(cudaMemcpyAsync(
          destination + completed,
          static_cast<uint8_t const*>(slab_data(slab)) + relative, payload,
          cudaMemcpyDeviceToDevice, stream.value()));
      mark_d2d_in_flight(slab, stream.value());
      stats->physical_read_bytes.fetch_add(bytes);
      (mode_ == IoMode::Gds ? stats->gds_read_bytes : stats->host_staged_read_bytes)
          .fetch_add(bytes);
      stats->read_physical_chunk_count.fetch_add(1);
      stats->read_d2d_bytes.fetch_add(payload);
      completed += payload;
    } catch (...) {
      cudaStreamSynchronize(stream.value());
      release(slab);
      throw;
    }
  }
  auto completion = std::make_shared<CudaEventOwner>();
  CUDF_CUDA_TRY(
      cudaEventCreateWithFlags(&completion->event, cudaEventDisableTiming));
  CUDF_CUDA_TRY(cudaEventRecord(completion->event, stream.value()));
  auto self = shared_from_this();
  return std::async(
      std::launch::deferred, [self, completion, stats, size, direct_started]() {
        auto const wait_started = std::chrono::steady_clock::now();
        auto const status = cudaEventSynchronize(completion->event);
        stats->read_event_wait_us.fetch_add(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - wait_started)
                .count());
        if (status != cudaSuccess) {
          throw std::runtime_error(cudaGetErrorString(status));
        }
        self->release_completed();
        stats->read_request_elapsed_us.fetch_add(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - direct_started)
                .count());
        return size;
      });
}

std::shared_ptr<PrefetchedReadRange> GdsReadSlabPool::prefetch(
    kvikio::FileHandle& file,
    size_t file_size,
    size_t offset,
    size_t size,
    std::shared_ptr<rmm::device_buffer> const& buffer,
    size_t buffer_offset,
    rmm::cuda_stream_view stream,
    std::shared_ptr<PartitionIoStats> const& stats) {
  if (size == 0 || offset > file_size || size > file_size - offset) {
    throw std::runtime_error("invalid GDS prefetch range");
  }
  if (!buffer || buffer_offset > buffer->size() ||
      size > buffer->size() - buffer_offset) {
    throw std::runtime_error("invalid GDS prefetch destination");
  }
  size_t completed = 0;
  while (completed < size) {
    auto const payload = std::min(GDS_MAX_PAYLOAD_BYTES, size - completed);
    auto const request_offset = offset + completed;
    auto const aligned_start = request_offset / GDS_ALIGNMENT * GDS_ALIGNMENT;
    auto const request_end = request_offset + payload;
    auto const aligned_end =
        std::min(file_size, align_up_read(request_end, GDS_ALIGNMENT));
    auto const aligned_size = aligned_end - aligned_start;
    int64_t pool_wait_us = 0;
    auto const slab = acquire(pool_wait_us);
    stats->read_pool_wait_us.fetch_add(pool_wait_us);
    stats->prefetch_pool_wait_us.fetch_add(pool_wait_us);
    try {
      auto const service_started = std::chrono::steady_clock::now();
      auto const bytes = read_slab(file, aligned_start, aligned_size, slab, stream);
      auto const service_us =
          std::chrono::duration_cast<std::chrono::microseconds>(
              std::chrono::steady_clock::now() - service_started)
              .count();
      if (mode_ == IoMode::Gds) {
        stats->gds_service_us.fetch_add(service_us);
        stats->prefetch_gds_service_us.fetch_add(service_us);
      }
      if (bytes != aligned_size) {
        throw std::runtime_error("short GDS prefetch read at offset=" +
                                 std::to_string(aligned_start) + " expected=" +
                                 std::to_string(aligned_size) + " actual=" +
                                 std::to_string(bytes));
      }
      auto const relative = request_offset - aligned_start;
      CUDF_CUDA_TRY(cudaMemcpyAsync(
          static_cast<uint8_t*>(buffer->data()) + buffer_offset + completed,
          static_cast<uint8_t const*>(slab_data(slab)) + relative,
          payload,
          cudaMemcpyDeviceToDevice,
          stream.value()));
      mark_d2d_in_flight(slab, stream.value());
      stats->physical_read_bytes.fetch_add(bytes);
      (mode_ == IoMode::Gds ? stats->gds_read_bytes : stats->host_staged_read_bytes)
          .fetch_add(bytes);
      stats->prefetch_bytes.fetch_add(payload);
      stats->read_physical_chunk_count.fetch_add(1);
      stats->read_d2d_bytes.fetch_add(payload);
      completed += payload;
    } catch (...) {
      cudaStreamSynchronize(stream.value());
      release(slab);
      throw;
    }
  }
  auto const wait_started = std::chrono::steady_clock::now();
  stream.synchronize();
  stats->read_event_wait_us.fetch_add(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now() - wait_started)
          .count());
  release_completed();
  return std::make_shared<PrefetchedReadRange>(
      offset, size, buffer_offset, buffer);
}

std::future<size_t> GdsReadSlabPool::copy_prefetched_async(
    std::shared_ptr<PrefetchedReadRange> const& range,
    uint8_t* destination,
    rmm::cuda_stream_view stream,
    std::shared_ptr<PartitionIoStats> const& stats) {
  auto const started = std::chrono::steady_clock::now();
  {
    std::lock_guard lock(range->mutex_);
    if (range->consumed_) {
      throw std::runtime_error("prefetched GDS range was consumed more than once");
    }
    range->consumed_ = true;
  }
  CUDF_CUDA_TRY(cudaMemcpyAsync(destination,
                                static_cast<uint8_t const*>(range->buffer_->data()) +
                                    range->buffer_offset_,
                                range->size_,
                                cudaMemcpyDeviceToDevice,
                                stream.value()));
  stats->read_d2d_bytes.fetch_add(range->size_);

  auto completion = std::make_shared<CudaEventOwner>();
  CUDF_CUDA_TRY(
      cudaEventCreateWithFlags(&completion->event, cudaEventDisableTiming));
  CUDF_CUDA_TRY(cudaEventRecord(completion->event, stream.value()));
  auto const size = range->size_;
  return std::async(
      std::launch::deferred, [range, completion, stats, size, started]() {
        auto const wait_started = std::chrono::steady_clock::now();
        auto const status = cudaEventSynchronize(completion->event);
        stats->read_event_wait_us.fetch_add(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - wait_started)
                .count());
        if (status != cudaSuccess) {
          throw std::runtime_error(cudaGetErrorString(status));
        }
        stats->read_request_elapsed_us.fetch_add(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - started)
                .count());
        return size;
      });
}

}  // namespace gpu_compactor::gds
