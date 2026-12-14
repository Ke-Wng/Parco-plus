#include "gds_io.hpp"

#include <limits>

namespace gpu_compactor::gds {
namespace {

size_t align_up(size_t value, size_t alignment) {
  if (value > std::numeric_limits<size_t>::max() - alignment + 1) {
    throw std::overflow_error("GDS write size overflow");
  }
  return (value + alignment - 1) / alignment * alignment;
}

void set_file_error(std::shared_ptr<OutputFileState> const &file,
                    std::exception_ptr error,
                    size_t physical_bytes) {
  {
    std::lock_guard lock(file->mutex);
    if (!file->error) {
      file->error = error;
    }
    if (file->pending_jobs > 0) {
      --file->pending_jobs;
    }
    file->outstanding_bytes -= std::min<uint64_t>(file->outstanding_bytes, physical_bytes);
  }
  file->completed.notify_all();
}

}  // namespace

OutputFileState::OutputFileState(std::string path, IoMode mode)
    : output_handle(std::move(path), "w", kvikio::FileHandle::m644,
                    mode == IoMode::Gds ? kvikio::CompatMode::OFF : kvikio::CompatMode::ON) {
  if (mode == IoMode::Gds && output_handle.get_compat_mode_manager().is_compat_mode_preferred()) {
    throw std::runtime_error("strict GDS output handle entered compatibility mode");
  }
}

GdsWriteDrainService::GdsWriteDrainService(size_t capacity, IoMode mode) : mode_(mode) {
  if (capacity < GDS_WRITE_SLAB_BYTES + GDS_ALIGNMENT - 1) {
    throw std::runtime_error("GDS write slot capacity must hold one aligned 4 MiB slab");
  }
  CUDF_CUDA_TRY(cudaGetDevice(&device_id_));
  slab_count_ = (capacity - (GDS_ALIGNMENT - 1)) / GDS_WRITE_SLAB_BYTES;
  auto const allocation_size = slab_count_ * GDS_WRITE_SLAB_BYTES + GDS_ALIGNMENT - 1;
  CUDF_CUDA_TRY(cudaMalloc(&allocation_, allocation_size));
  auto const address = reinterpret_cast<uintptr_t>(allocation_);
  aligned_offset_ = align_up(address, GDS_ALIGNMENT) - address;
  // Keep the arena stable for the context lifetime, but let strict cuFile map
  // each slab on demand. Some nvidia-fs installations cap explicit pinned
  // registrations below the 4 MiB slab size.
  try {
    if (mode_ == IoMode::HostStaged) {
      host_buffer_ = std::make_unique<PinnedBuffer>(slab_count_ * GDS_WRITE_SLAB_BYTES);
    }
    ready_events_.resize(slab_count_);
    for (size_t index = 0; index < slab_count_; ++index) {
      CUDF_CUDA_TRY(cudaEventCreateWithFlags(&ready_events_[index], cudaEventDisableTiming));
      free_slabs_.push_back(index);
    }
    worker_ = std::thread([this] { run(); });
  } catch (...) {
    for (auto event : ready_events_) {
      if (event) {
        cudaEventDestroy(event);
      }
    }
    cudaFree(allocation_);
    allocation_ = nullptr;
    throw;
  }
}

GdsWriteDrainService::~GdsWriteDrainService() {
  {
    std::lock_guard lock(mutex_);
    stopping_ = true;
  }
  ready_.notify_all();
  available_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }
  for (auto event : ready_events_) {
    if (event) {
      cudaEventDestroy(event);
    }
  }
  if (allocation_) {
    cudaFree(allocation_);
  }
}

size_t GdsWriteDrainService::acquire(int64_t &wait_us) {
  auto const started = std::chrono::steady_clock::now();
  std::unique_lock lock(mutex_);
  available_.wait(lock, [&] { return error_ || stopping_ || !free_slabs_.empty(); });
  wait_us += std::chrono::duration_cast<std::chrono::microseconds>(
                 std::chrono::steady_clock::now() - started)
                 .count();
  if (error_) {
    std::rethrow_exception(error_);
  }
  if (stopping_) {
    throw std::runtime_error("GDS write drain service is stopping");
  }
  auto const slab = free_slabs_.front();
  free_slabs_.pop_front();
  auto const current = staging_current_.fetch_add(GDS_WRITE_SLAB_BYTES) + GDS_WRITE_SLAB_BYTES;
  update_atomic_peak(staging_peak_, current);
  return slab;
}

void *GdsWriteDrainService::slab_data(size_t slab_index) const {
  if (slab_index >= slab_count_) {
    throw std::out_of_range("GDS slab index out of range");
  }
  return static_cast<uint8_t *>(allocation_) + aligned_offset_ + slab_index * GDS_WRITE_SLAB_BYTES;
}

void GdsWriteDrainService::submit(size_t slab_index,
                                  std::shared_ptr<OutputFileState> file,
                                  size_t file_offset,
                                  size_t logical_bytes,
                                  size_t physical_bytes,
                                  cudaStream_t stream) {
  if (slab_index >= slab_count_) {
    throw std::runtime_error("invalid GDS slab index");
  }
  if (logical_bytes == 0 || logical_bytes > GDS_WRITE_SLAB_BYTES ||
      physical_bytes < logical_bytes || physical_bytes > GDS_WRITE_SLAB_BYTES ||
      file_offset % GDS_ALIGNMENT != 0 || physical_bytes % GDS_ALIGNMENT != 0) {
    release(slab_index);
    throw std::runtime_error("invalid aligned GDS slab write");
  }
  try {
    if (mode_ == IoMode::HostStaged) {
      CUDF_CUDA_TRY(cudaMemcpyAsync(
          host_buffer_->data() + slab_index * GDS_WRITE_SLAB_BYTES,
          slab_data(slab_index), physical_bytes, cudaMemcpyDeviceToHost, stream));
    }
    CUDF_CUDA_TRY(cudaEventRecord(ready_events_[slab_index], stream));
  } catch (...) {
    cudaStreamSynchronize(stream);
    release(slab_index);
    throw;
  }
  std::exception_ptr service_error;
  try {
    std::lock_guard lock(mutex_);
    if (error_) {
      service_error = error_;
    } else {
      queue_.push_back(
          Job{slab_index, file, file_offset, physical_bytes, std::chrono::steady_clock::now()});
      std::lock_guard file_lock(file->mutex);
      ++file->pending_jobs;
      file->outstanding_bytes += physical_bytes;
      file->outstanding_peak_bytes =
          std::max(file->outstanding_peak_bytes, file->outstanding_bytes);
    }
  } catch (...) {
    release(slab_index);
    throw;
  }
  if (service_error) {
    release(slab_index);
    std::rethrow_exception(service_error);
  }
  file->slab_count.fetch_add(1);
  file->slab_payload_bytes.fetch_add(logical_bytes);
  file->slab_physical_bytes.fetch_add(physical_bytes);
  ready_.notify_one();
}

void GdsWriteDrainService::wait(std::shared_ptr<OutputFileState> const &file) {
  std::unique_lock lock(file->mutex);
  file->completed.wait(lock, [&] { return file->error || file->pending_jobs == 0; });
  if (file->error) {
    std::rethrow_exception(file->error);
  }
  lock.unlock();
  rethrow_error();
}

void GdsWriteDrainService::discard(size_t slab_index, cudaStream_t stream) noexcept {
  if (slab_index >= slab_count_) {
    return;
  }
  cudaStreamSynchronize(stream);
  release(slab_index);
}

void GdsWriteDrainService::rethrow_error() const {
  std::exception_ptr error;
  {
    std::lock_guard lock(mutex_);
    error = error_;
  }
  if (error) {
    std::rethrow_exception(error);
  }
}

void GdsWriteDrainService::release(size_t slab_index) {
  {
    std::lock_guard lock(mutex_);
    free_slabs_.push_back(slab_index);
    staging_current_.fetch_sub(GDS_WRITE_SLAB_BYTES);
  }
  available_.notify_all();
}

void GdsWriteDrainService::fail(std::exception_ptr error, std::optional<Job> current) {
  std::deque<Job> abandoned;
  {
    std::lock_guard lock(mutex_);
    if (!error_) {
      error_ = error;
    }
    stopping_ = true;
    abandoned.swap(queue_);
  }
  if (current) {
    set_file_error(current->file, error, current->physical_bytes);
    release(current->slab_index);
  }
  for (auto &job : abandoned) {
    set_file_error(job.file, error, job.physical_bytes);
    release(job.slab_index);
  }
  ready_.notify_all();
  available_.notify_all();
}

void GdsWriteDrainService::run() {
  if (cudaSetDevice(device_id_) != cudaSuccess) {
    fail(std::make_exception_ptr(std::runtime_error("failed to bind GDS writer CUDA device")),
         std::nullopt);
    return;
  }
  while (true) {
    std::optional<Job> current;
    try {
      {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
        if (queue_.empty()) {
          if (stopping_) {
            return;
          }
          continue;
        }
        current = std::move(queue_.front());
        queue_.pop_front();
      }
      auto &job = *current;
      job.file->queue_wait_us.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(
                                            std::chrono::steady_clock::now() - job.enqueued_at)
                                            .count());
      auto const event_started = std::chrono::steady_clock::now();
      CUDF_CUDA_TRY(cudaEventSynchronize(ready_events_[job.slab_index]));
      job.file->event_wait_us.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(
                                            std::chrono::steady_clock::now() - event_started)
                                            .count());
      auto const service_started = std::chrono::steady_clock::now();
      size_t written = 0;
      if (mode_ == IoMode::Gds) {
        written = job.file->output_handle.write(
            slab_data(job.slab_index), job.physical_bytes, job.file_offset, 0, false);
      } else {
        auto const* data = host_buffer_->data() + job.slab_index * GDS_WRITE_SLAB_BYTES;
        while (written < job.physical_bytes) {
          auto const count = ::pwrite(job.file->output_handle.fd(false), data + written,
                                      job.physical_bytes - written, job.file_offset + written);
          if (count < 0 && errno == EINTR) { continue; }
          if (count <= 0) {
            throw std::system_error(count == 0 ? EIO : errno, std::generic_category(),
                                     "host-staged write failed");
          }
          written += static_cast<size_t>(count);
        }
      }
      job.file->service_us.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(
                                         std::chrono::steady_clock::now() - service_started)
                                         .count());
      if (written != job.physical_bytes) {
        throw std::runtime_error("short GDS slab write");
      }
      {
        std::lock_guard lock(job.file->mutex);
        --job.file->pending_jobs;
        job.file->outstanding_bytes -= job.physical_bytes;
      }
      job.file->completed.notify_all();
      release(job.slab_index);
      current.reset();
    } catch (...) {
      fail(std::current_exception(), std::move(current));
      return;
    }
  }
}

StreamingWriteSession::StreamingWriteSession(std::string path,
                                             std::shared_ptr<GdsWriteDrainService> drain_service,
                                             rmm::cuda_stream_view stream,
                                             bool coalesce)
    : drain_service_(std::move(drain_service)),
      file_(std::make_shared<OutputFileState>(std::move(path), drain_service_->io_mode())),
      stream_(stream), coalesce_(coalesce) {}

StreamingWriteSession::~StreamingWriteSession() {
  try {
    finish();
  } catch (...) {
    discard_current();
  }
}

void StreamingWriteSession::ensure_slab() {
  if (current_slab_) {
    return;
  }
  int64_t wait_us = 0;
  current_slab_ = drain_service_->acquire(wait_us);
  file_->pool_wait_us.fetch_add(wait_us);
  current_offset_ = logical_size_;
  current_size_ = 0;
}

void StreamingWriteSession::submit_current(size_t physical_bytes) {
  if (!current_slab_ || current_size_ == 0) {
    return;
  }
  auto const slab = *current_slab_;
  try {
    drain_service_->submit(
        slab, file_, current_offset_, current_size_, physical_bytes, stream_.value());
    current_slab_.reset();
    current_size_ = 0;
  } catch (...) {
    current_slab_.reset();
    current_size_ = 0;
    throw;
  }
}

void StreamingWriteSession::discard_current() noexcept {
  if (!current_slab_) {
    return;
  }
  drain_service_->discard(*current_slab_, stream_.value());
  current_slab_.reset();
  current_size_ = 0;
}

void StreamingWriteSession::append(void const *data,
                                   size_t size,
                                   size_t offset,
                                   cudaMemcpyKind kind) {
  if (sealed_) {
    throw std::runtime_error("cannot append to a sealed GDS write session");
  }
  if (offset != logical_size_) {
    throw std::runtime_error("non-sequential Parquet sink write");
  }
  size_t completed = 0;
  while (completed < size) {
    ensure_slab();
    auto const chunk = std::min(size - completed, GDS_WRITE_SLAB_BYTES - current_size_);
    auto *destination =
        static_cast<uint8_t *>(drain_service_->slab_data(*current_slab_)) + current_size_;
    CUDF_CUDA_TRY(cudaMemcpyAsync(
        destination, static_cast<uint8_t const *>(data) + completed, chunk, kind, stream_.value()));
    current_size_ += chunk;
    logical_size_ += chunk;
    completed += chunk;
    if (current_size_ == GDS_WRITE_SLAB_BYTES) {
      submit_current(GDS_WRITE_SLAB_BYTES);
    }
  }
}

std::future<void> StreamingWriteSession::enqueue_device(void const *data,
                                                        size_t size,
                                                        size_t offset,
                                                        rmm::cuda_stream_view stream) {
  if (stream.value() != stream_.value()) {
    throw std::runtime_error("Parquet sink changed CUDA streams while assembling a slab");
  }
  file_->fragment_count.fetch_add(1);
  file_->device_fragment_count.fetch_add(1);
  append(data, size, offset, cudaMemcpyDeviceToDevice);
  flush_fragment();
  file_->device_bytes.fetch_add(size);
  return complete_after_stream(stream_);
}

void StreamingWriteSession::write_host(void const *data, size_t size, size_t offset) {
  file_->fragment_count.fetch_add(1);
  file_->host_fragment_count.fetch_add(1);
  append(data, size, offset, cudaMemcpyHostToDevice);
  flush_fragment();
  stream_.synchronize();
  file_->host_bytes.fetch_add(size);
}

void StreamingWriteSession::flush_fragment() {
  if (coalesce_ || current_size_ < GDS_ALIGNMENT) { return; }
  // Submit each encoded fragment's aligned prefix. Only the alignment tail
  // crosses fragment boundaries; there is no accumulation towards a 4 MiB slab.
  auto const tail_size = current_size_ % GDS_ALIGNMENT;
  auto const prefix_size = current_size_ - tail_size;
  rmm::device_buffer tail(tail_size, stream_);
  if (tail_size != 0) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(
        tail.data(), static_cast<uint8_t*>(drain_service_->slab_data(*current_slab_)) + prefix_size,
        tail_size, cudaMemcpyDeviceToDevice, stream_.value()));
  }
  current_size_ = prefix_size;
  submit_current(prefix_size);
  if (tail_size != 0) {
    ensure_slab();
    current_offset_ = logical_size_ - tail_size;
    CUDF_CUDA_TRY(cudaMemcpyAsync(drain_service_->slab_data(*current_slab_), tail.data(),
                                  tail_size, cudaMemcpyDeviceToDevice, stream_.value()));
    current_size_ = tail_size;
  }
}

void StreamingWriteSession::seal() {
  if (sealed_) {
    return;
  }
  if (current_slab_ && current_size_ > 0) {
    auto const physical_size = align_up(current_size_, GDS_ALIGNMENT);
    if (physical_size > current_size_) {
      auto *padding =
          static_cast<uint8_t *>(drain_service_->slab_data(*current_slab_)) + current_size_;
      CUDF_CUDA_TRY(cudaMemsetAsync(padding, 0, physical_size - current_size_, stream_.value()));
    }
    submit_current(physical_size);
  } else if (current_slab_) {
    discard_current();
  }
  sealed_ = true;
}

void StreamingWriteSession::finish() {
  if (finished_) {
    return;
  }
  seal();
  drain_service_->wait(file_);
  if (::ftruncate(file_->output_handle.fd(false), static_cast<off_t>(logical_size_)) != 0) {
    throw std::system_error(errno, std::generic_category(), "ftruncate failed");
  }
  finished_ = true;
}

void StreamingWriteSession::fsync_output() {
  finish();
  if (::fsync(file_->output_handle.fd(false)) != 0) {
    throw std::system_error(errno, std::generic_category(), "fsync failed");
  }
}

uint64_t StreamingWriteSession::outstanding_peak_bytes() const {
  std::lock_guard lock(file_->mutex);
  return file_->outstanding_peak_bytes;
}

}  // namespace gpu_compactor::gds
