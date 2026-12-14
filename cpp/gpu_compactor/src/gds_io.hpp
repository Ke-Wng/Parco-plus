#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>
#include <utility>

#include <fcntl.h>
#include <unistd.h>
#include <cuda_runtime_api.h>
#include <cudf/io/data_sink.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <kvikio/buffer.hpp>
#include <kvikio/file_handle.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/device_memory_resource.hpp>

namespace gpu_compactor::gds {

constexpr size_t GDS_ALIGNMENT         = 4096;
// A slot bounds total resident staging memory. Each physical cuFile request is
// smaller so alignment expansion never exceeds the host's 1 MiB GDS limit.
constexpr size_t GDS_MAX_TRANSFER_BYTES = 1024 * 1024;
constexpr size_t GDS_MAX_PAYLOAD_BYTES  = GDS_MAX_TRANSFER_BYTES - 2 * GDS_ALIGNMENT;
constexpr size_t GDS_READ_SLAB_BYTES    = GDS_MAX_TRANSFER_BYTES;
constexpr size_t GDS_WRITE_SLAB_BYTES   = 4 * 1024 * 1024;
static_assert(sizeof(cudf::size_type) == sizeof(int32_t));

enum class IoMode : int32_t { Gds = 0, HostStaged = 1 };

class PinnedBuffer {
 public:
  explicit PinnedBuffer(size_t size) { CUDF_CUDA_TRY(cudaMallocHost(&data_, size)); }
  ~PinnedBuffer() { cudaFreeHost(data_); }
  PinnedBuffer(PinnedBuffer const&) = delete;
  PinnedBuffer& operator=(PinnedBuffer const&) = delete;
  [[nodiscard]] uint8_t* data() const { return static_cast<uint8_t*>(data_); }

 private:
  void* data_ = nullptr;
};

class SharedSourceBuffer final : public cudf::io::datasource::buffer {
 public:
  SharedSourceBuffer(std::shared_ptr<void> owner, uint8_t const* data, size_t size)
      : owner_(std::move(owner)), data_(data), size_(size) {}

  [[nodiscard]] size_t size() const override { return size_; }
  [[nodiscard]] uint8_t const* data() const override { return data_; }

 private:
  std::shared_ptr<void> owner_;
  uint8_t const* data_;
  size_t size_;
};

struct HostRangeBlock {
  size_t offset;
  std::shared_ptr<std::vector<uint8_t>> data;
};

struct PartitionIoStats {
  std::atomic<uint64_t> physical_read_bytes{0};
  std::atomic<uint64_t> reused_read_bytes{0};
  std::atomic<int64_t> gds_service_us{0};
  std::atomic<int64_t> cache_misses{0};
  std::atomic<uint64_t> gds_read_bytes{0};
  std::atomic<uint64_t> host_staged_read_bytes{0};
  std::atomic<uint64_t> host_read_bytes{0};
  std::atomic<uint64_t> host_reused_read_bytes{0};
  std::atomic<uint64_t> device_reused_read_bytes{0};
  std::atomic<int64_t> read_request_elapsed_us{0};
  std::atomic<int64_t> read_event_wait_us{0};
  std::atomic<int64_t> read_pool_wait_us{0};
  std::atomic<uint64_t> read_logical_request_count{0};
  std::atomic<uint64_t> read_physical_chunk_count{0};
  std::atomic<uint64_t> read_d2d_bytes{0};
  std::atomic<int64_t> prefetch_gds_service_us{0};
  std::atomic<int64_t> demand_gds_service_us{0};
  std::atomic<int64_t> prefetch_pool_wait_us{0};
  std::atomic<uint64_t> prefetch_bytes{0};
  std::atomic<uint64_t> prefetch_hit_bytes{0};
  std::atomic<uint64_t> prefetch_miss_bytes{0};
  std::atomic<uint64_t> prefetch_hit_requests{0};
  std::atomic<uint64_t> prefetch_miss_requests{0};
};

inline void update_atomic_peak(std::atomic<uint64_t>& peak, uint64_t value) {
  auto current = peak.load();
  while (current < value && !peak.compare_exchange_weak(current, value)) {}
}

class PrefetchedReadRange {
 public:
  PrefetchedReadRange(PrefetchedReadRange const&) = delete;
  PrefetchedReadRange& operator=(PrefetchedReadRange const&) = delete;

  [[nodiscard]] bool matches(size_t offset, size_t size) const {
    std::lock_guard lock(mutex_);
    return !consumed_ && offset_ == offset && size_ == size;
  }

  PrefetchedReadRange(size_t offset,
                      size_t size,
                      size_t buffer_offset,
                      std::shared_ptr<rmm::device_buffer> buffer)
      : offset_(offset),
        size_(size),
        buffer_offset_(buffer_offset),
        buffer_(std::move(buffer)) {}

 private:
  friend class GdsReadSlabPool;

  size_t offset_;
  size_t size_;
  size_t buffer_offset_;
  std::shared_ptr<rmm::device_buffer> buffer_;
  mutable std::mutex mutex_;
  bool consumed_ = false;
};

class GdsReadSlabPool : public std::enable_shared_from_this<GdsReadSlabPool> {
 public:
  explicit GdsReadSlabPool(size_t capacity, IoMode mode = IoMode::Gds);
  ~GdsReadSlabPool();

  GdsReadSlabPool(GdsReadSlabPool const&) = delete;
  GdsReadSlabPool& operator=(GdsReadSlabPool const&) = delete;

  std::future<size_t> read_async(kvikio::FileHandle& file,
                                 size_t file_size,
                                 size_t offset,
                                 size_t size,
                                 uint8_t* destination,
                                 rmm::cuda_stream_view stream,
                                 std::shared_ptr<PartitionIoStats> const& stats);

  std::shared_ptr<PrefetchedReadRange> prefetch(
      kvikio::FileHandle& file,
      size_t file_size,
      size_t offset,
      size_t size,
      std::shared_ptr<rmm::device_buffer> const& buffer,
      size_t buffer_offset,
      rmm::cuda_stream_view stream,
      std::shared_ptr<PartitionIoStats> const& stats);

  std::future<size_t> copy_prefetched_async(
      std::shared_ptr<PrefetchedReadRange> const& range,
      uint8_t* destination,
      rmm::cuda_stream_view stream,
      std::shared_ptr<PartitionIoStats> const& stats);

  [[nodiscard]] size_t staging_peak() const { return staging_peak_.load(); }
  [[nodiscard]] size_t capacity() const { return slab_count_ * GDS_READ_SLAB_BYTES; }

 private:
  enum class SlabState : uint8_t { Free, GdsInFlight, D2dInFlight, Reclaiming };

  [[nodiscard]] size_t acquire(int64_t& wait_us);
  [[nodiscard]] void* arena_data() const;
  [[nodiscard]] void* slab_data(size_t slab_index) const;
  void mark_d2d_in_flight(size_t slab_index, cudaStream_t stream);
  void release(size_t slab_index);
  void release_completed();
  size_t read_slab(kvikio::FileHandle& file, size_t offset, size_t size,
                   size_t slab, rmm::cuda_stream_view stream);

  IoMode mode_;
  std::unique_ptr<PinnedBuffer> host_buffer_;
  void* allocation_ = nullptr;
  size_t aligned_offset_ = 0;
  size_t slab_count_ = 0;
  bool registered_ = false;
  std::vector<cudaEvent_t> ready_events_;
  std::vector<SlabState> states_;
  mutable std::mutex mutex_;
  std::condition_variable available_;
  std::deque<size_t> free_slabs_;
  std::deque<size_t> in_flight_slabs_;
  std::atomic<uint64_t> staging_current_{0};
  std::atomic<uint64_t> staging_peak_{0};
};

struct CudaEventOwner {
  cudaEvent_t event{};

  ~CudaEventOwner() {
    if (event) { cudaEventDestroy(event); }
  }
};

inline std::future<void> complete_after_stream(rmm::cuda_stream_view stream) {
  auto event = std::make_shared<CudaEventOwner>();
  CUDF_CUDA_TRY(cudaEventCreateWithFlags(&event->event, cudaEventDisableTiming));
  CUDF_CUDA_TRY(cudaEventRecord(event->event, stream.value()));
  return std::async(std::launch::deferred, [event]() {
    auto const status = cudaEventSynchronize(event->event);
    if (status != cudaSuccess) {
      throw std::runtime_error(cudaGetErrorString(status));
    }
  });
}

class CachedParquetSource final : public cudf::io::datasource {
 public:
  CachedParquetSource(size_t file_size,
                      kvikio::FileHandle* file_handle,
                      std::vector<HostRangeBlock> host_blocks,
                      std::vector<std::shared_ptr<PrefetchedReadRange>> prefetched_ranges,
                      std::shared_ptr<PartitionIoStats> io_stats,
                      std::shared_ptr<GdsReadSlabPool> read_pool)
      : file_size_(file_size),
        file_handle_(file_handle),
        host_blocks_(std::move(host_blocks)),
        prefetched_ranges_(std::move(prefetched_ranges)),
        io_stats_(std::move(io_stats)),
        read_pool_(std::move(read_pool)) {}

  std::unique_ptr<buffer> host_read(size_t offset, size_t size) override {
    auto const* block = find_host_block(offset, size);
    if (!block) {
      ++io_stats_->cache_misses;
      std::string message = "Parquet host read missed the prefetched range: offset=" +
                            std::to_string(offset) + " size=" + std::to_string(size) +
                            " cached=";
      for (auto const& cached : host_blocks_) {
        message += "[" + std::to_string(cached.offset) + "," +
                   std::to_string(cached.offset + cached.data->size()) + ")";
      }
      throw std::runtime_error(message);
    }
    auto const relative = offset - block->offset;
    return std::make_unique<SharedSourceBuffer>(
        block->data, block->data->data() + relative, size);
  }

  size_t host_read(size_t offset, size_t size, uint8_t* dst) override {
    auto source = host_read(offset, size);
    std::memcpy(dst, source->data(), source->size());
    return source->size();
  }

  [[nodiscard]] bool supports_device_read() const override { return true; }
  [[nodiscard]] bool is_device_read_preferred(size_t) const override { return true; }

  std::unique_ptr<buffer> device_read(size_t offset,
                                      size_t size,
                                      rmm::cuda_stream_view stream) override {
    auto result = std::make_shared<rmm::device_buffer>(size, stream);
    read_device_async(offset,
                      size,
                      static_cast<uint8_t*>(result->data()),
                      stream)
        .get();
    return std::make_unique<SharedSourceBuffer>(result,
                                                static_cast<uint8_t const*>(result->data()),
                                                size);
  }

  size_t device_read(size_t offset,
                     size_t size,
                     uint8_t* dst,
                     rmm::cuda_stream_view stream) override {
    return read_device_async(offset, size, dst, stream).get();
  }

  std::future<size_t> device_read_async(size_t offset,
                                        size_t size,
                                        uint8_t* dst,
                                        rmm::cuda_stream_view stream) override {
    try {
      return read_device_async(offset, size, dst, stream);
    } catch (...) {
      std::promise<size_t> promise;
      promise.set_exception(std::current_exception());
      return promise.get_future();
    }
  }

  [[nodiscard]] size_t size() const override { return file_size_; }

 private:
  std::future<size_t> read_device_async(size_t offset,
                                        size_t size,
                                        uint8_t* dst,
                                        rmm::cuda_stream_view stream) {
    ++io_stats_->read_logical_request_count;
    for (auto const& range : prefetched_ranges_) {
      if (range->matches(offset, size)) {
        ++io_stats_->prefetch_hit_requests;
        io_stats_->prefetch_hit_bytes.fetch_add(size);
        io_stats_->device_reused_read_bytes.fetch_add(size);
        io_stats_->reused_read_bytes.fetch_add(size);
        return read_pool_->copy_prefetched_async(range, dst, stream, io_stats_);
      }
    }
    ++io_stats_->cache_misses;
    ++io_stats_->prefetch_miss_requests;
    io_stats_->prefetch_miss_bytes.fetch_add(size);
    return read_pool_->read_async(
        *file_handle_, file_size_, offset, size, dst, stream, io_stats_);
  }

  HostRangeBlock const* find_host_block(size_t offset, size_t size) const {
    for (auto const& block : host_blocks_) {
      if (offset >= block.offset && size <= block.data->size() &&
          offset - block.offset <= block.data->size() - size) {
        return &block;
      }
    }
    return nullptr;
  }

  size_t file_size_;
  kvikio::FileHandle* file_handle_;
  std::vector<HostRangeBlock> host_blocks_;
  std::vector<std::shared_ptr<PrefetchedReadRange>> prefetched_ranges_;
  std::shared_ptr<PartitionIoStats> io_stats_;
  std::shared_ptr<GdsReadSlabPool> read_pool_;
};

struct OutputFileState;

class GdsWriteDrainService {
 public:
  explicit GdsWriteDrainService(size_t capacity, IoMode mode = IoMode::Gds);
  ~GdsWriteDrainService();

  GdsWriteDrainService(GdsWriteDrainService const&) = delete;
  GdsWriteDrainService& operator=(GdsWriteDrainService const&) = delete;

  [[nodiscard]] size_t acquire(int64_t& wait_us);
  [[nodiscard]] void* slab_data(size_t slab_index) const;
  void submit(size_t slab_index,
              std::shared_ptr<OutputFileState> file,
              size_t file_offset,
              size_t logical_bytes,
              size_t physical_bytes,
              cudaStream_t stream);
  void discard(size_t slab_index, cudaStream_t stream) noexcept;
  void wait(std::shared_ptr<OutputFileState> const& file);

  [[nodiscard]] size_t staging_peak() const { return staging_peak_.load(); }
  [[nodiscard]] size_t capacity() const { return slab_count_ * GDS_WRITE_SLAB_BYTES; }
  [[nodiscard]] IoMode io_mode() const { return mode_; }

 private:
  struct Job {
    size_t slab_index;
    std::shared_ptr<OutputFileState> file;
    size_t file_offset;
    size_t physical_bytes;
    std::chrono::steady_clock::time_point enqueued_at;
  };

  void run();
  void release(size_t slab_index);
  void fail(std::exception_ptr error, std::optional<Job> current);
  void rethrow_error() const;

  int device_id_ = 0;
  IoMode mode_;
  std::unique_ptr<PinnedBuffer> host_buffer_;
  void* allocation_ = nullptr;
  size_t aligned_offset_ = 0;
  size_t slab_count_ = 0;
  std::vector<cudaEvent_t> ready_events_;
  mutable std::mutex mutex_;
  std::condition_variable ready_;
  std::condition_variable available_;
  std::deque<size_t> free_slabs_;
  std::deque<Job> queue_;
  bool stopping_ = false;
  std::exception_ptr error_;
  std::thread worker_;
  std::atomic<uint64_t> staging_current_{0};
  std::atomic<uint64_t> staging_peak_{0};
};

struct OutputFileState {
  explicit OutputFileState(std::string path, IoMode mode);

  kvikio::FileHandle output_handle;
  mutable std::mutex mutex;
  std::condition_variable completed;
  size_t pending_jobs = 0;
  uint64_t outstanding_bytes = 0;
  uint64_t outstanding_peak_bytes = 0;
  std::exception_ptr error;
  std::atomic<uint64_t> fragment_count{0};
  std::atomic<uint64_t> device_fragment_count{0};
  std::atomic<uint64_t> host_fragment_count{0};
  std::atomic<uint64_t> slab_count{0};
  std::atomic<uint64_t> slab_payload_bytes{0};
  std::atomic<uint64_t> slab_physical_bytes{0};
  std::atomic<int64_t> pool_wait_us{0};
  std::atomic<int64_t> event_wait_us{0};
  std::atomic<int64_t> queue_wait_us{0};
  std::atomic<int64_t> service_us{0};
  std::atomic<uint64_t> device_bytes{0};
  std::atomic<uint64_t> host_bytes{0};
};

class StreamingWriteSession {
 public:
  StreamingWriteSession(std::string path,
                        std::shared_ptr<GdsWriteDrainService> drain_service,
                        rmm::cuda_stream_view stream,
                        bool coalesce = true);
  ~StreamingWriteSession();

  std::future<void> enqueue_device(void const* data,
                                   size_t size,
                                   size_t offset,
                                   rmm::cuda_stream_view stream);
  void write_host(void const* data, size_t size, size_t offset);
  void seal();
  void finish();
  void fsync_output();

  [[nodiscard]] size_t device_bytes() const { return file_->device_bytes.load(); }
  [[nodiscard]] size_t host_bytes() const { return file_->host_bytes.load(); }
  [[nodiscard]] int64_t wait_us() const { return file_->service_us.load(); }
  [[nodiscard]] size_t staging_peak() const { return drain_service_->staging_peak(); }
  [[nodiscard]] size_t pool_capacity() const { return drain_service_->capacity(); }
  [[nodiscard]] uint64_t fragment_count() const { return file_->fragment_count.load(); }
  [[nodiscard]] uint64_t device_fragment_count() const {
    return file_->device_fragment_count.load();
  }
  [[nodiscard]] uint64_t host_fragment_count() const { return file_->host_fragment_count.load(); }
  [[nodiscard]] uint64_t slab_count() const { return file_->slab_count.load(); }
  [[nodiscard]] uint64_t slab_payload_bytes() const { return file_->slab_payload_bytes.load(); }
  [[nodiscard]] uint64_t slab_physical_bytes() const { return file_->slab_physical_bytes.load(); }
  [[nodiscard]] int64_t pool_wait_us() const { return file_->pool_wait_us.load(); }
  [[nodiscard]] int64_t event_wait_us() const { return file_->event_wait_us.load(); }
  [[nodiscard]] int64_t queue_wait_us() const { return file_->queue_wait_us.load(); }
  [[nodiscard]] int64_t service_us() const { return file_->service_us.load(); }
  [[nodiscard]] bool uses_gds() const { return drain_service_->io_mode() == IoMode::Gds; }
  [[nodiscard]] uint64_t outstanding_peak_bytes() const;

 private:
  void append(void const* data, size_t size, size_t offset, cudaMemcpyKind kind);
  void ensure_slab();
  void submit_current(size_t physical_bytes);
  void discard_current() noexcept;
  void flush_fragment();

  std::shared_ptr<GdsWriteDrainService> drain_service_;
  std::shared_ptr<OutputFileState> file_;
  rmm::cuda_stream_view stream_;
  std::optional<size_t> current_slab_;
  size_t current_size_ = 0;
  size_t current_offset_ = 0;
  size_t logical_size_ = 0;
  bool sealed_ = false;
  bool finished_ = false;
  bool coalesce_;
};

class StreamingParquetSink final : public cudf::io::data_sink {
 public:
  explicit StreamingParquetSink(std::shared_ptr<StreamingWriteSession> session)
      : session_(std::move(session)) {}

  void host_write(void const* data, size_t size) override {
    session_->write_host(data, size, bytes_written_);
    bytes_written_ += size;
  }

  [[nodiscard]] bool supports_device_write() const override { return true; }
  [[nodiscard]] bool is_device_write_preferred(size_t) const override { return true; }

  void device_write(void const* gpu_data,
                    size_t size,
                    rmm::cuda_stream_view stream) override {
    session_->enqueue_device(gpu_data, size, bytes_written_, stream).get();
    bytes_written_ += size;
  }

  std::future<void> device_write_async(void const* gpu_data,
                                       size_t size,
                                       rmm::cuda_stream_view stream) override {
    try {
      auto future = session_->enqueue_device(gpu_data, size, bytes_written_, stream);
      bytes_written_ += size;
      return future;
    } catch (...) {
      std::promise<void> promise;
      promise.set_exception(std::current_exception());
      return promise.get_future();
    }
  }

  void flush() override {}
  size_t bytes_written() override { return bytes_written_; }

 private:
  std::shared_ptr<StreamingWriteSession> session_;
  size_t bytes_written_ = 0;
};

inline void pread_exact(int fd, size_t offset, uint8_t* dst, size_t size) {
  size_t completed = 0;
  while (completed < size) {
    auto const count = ::pread(fd,
                               dst + completed,
                               size - completed,
                               static_cast<off_t>(offset + completed));
    if (count <= 0) {
      throw std::system_error(errno, std::generic_category(), "pread failed");
    }
    completed += static_cast<size_t>(count);
  }
}

struct GdsInputFile {
  std::string path;
  uint8_t has_override_sequence;
  uint64_t override_sequence;
  std::unique_ptr<kvikio::FileHandle> handle;
  std::vector<HostRangeBlock> host_blocks;
};

struct GpuGdsContextState {
  IoMode io_mode = IoMode::Gds;
  bool prefetch = true;
  std::vector<GdsInputFile> files;
  std::shared_ptr<GdsReadSlabPool> read_slab_pool;
  std::shared_ptr<GdsWriteDrainService> write_drain_service;
  rmm::mr::device_memory_resource* pipeline_memory_resource = nullptr;
};

inline void ensure_parquet_host_metadata(GdsInputFile& file,
                                         uint64_t& bytes_read,
                                         int64_t& read_us) {
  auto const file_size = file.handle->nbytes();
  if (file_size < 8) { throw std::runtime_error("Parquet input is smaller than its footer"); }
  auto const find_cached = [&](size_t offset, size_t size) {
    return std::find_if(file.host_blocks.begin(), file.host_blocks.end(), [&](auto const& block) {
      return offset >= block.offset && size <= block.data->size() &&
             offset - block.offset <= block.data->size() - size;
    });
  };

  if (find_cached(0, 4) == file.host_blocks.end()) {
    auto header = std::make_shared<std::vector<uint8_t>>(4);
    auto const started = std::chrono::steady_clock::now();
    pread_exact(file.handle->fd(false), 0, header->data(), header->size());
    read_us += std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::steady_clock::now() - started)
                   .count();
    file.host_blocks.push_back(HostRangeBlock{0, header});
    bytes_read += header->size();
  }

  std::array<uint8_t, 8> footer{};
  auto const footer_offset = file_size - footer.size();
  auto const cached_footer = find_cached(footer_offset, footer.size());
  if (cached_footer == file.host_blocks.end()) {
    auto const started = std::chrono::steady_clock::now();
    pread_exact(file.handle->fd(false), footer_offset, footer.data(), footer.size());
    read_us += std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::steady_clock::now() - started)
                   .count();
    bytes_read += footer.size();
  } else {
    std::memcpy(footer.data(),
                cached_footer->data->data() + footer_offset - cached_footer->offset,
                footer.size());
  }
  if (std::memcmp(footer.data() + 4, "PAR1", 4) != 0) {
    throw std::runtime_error("invalid Parquet footer magic");
  }
  uint32_t metadata_size = static_cast<uint32_t>(footer[0]) |
                           (static_cast<uint32_t>(footer[1]) << 8) |
                           (static_cast<uint32_t>(footer[2]) << 16) |
                           (static_cast<uint32_t>(footer[3]) << 24);
  if (metadata_size > file_size - footer.size()) {
    throw std::runtime_error("invalid Parquet footer metadata size");
  }
  auto const tail_offset = file_size - footer.size() - metadata_size;
  auto const tail_size = metadata_size + footer.size();
  if (find_cached(tail_offset, tail_size) == file.host_blocks.end()) {
    auto tail = std::make_shared<std::vector<uint8_t>>(tail_size);
    auto const started = std::chrono::steady_clock::now();
    pread_exact(file.handle->fd(false), tail_offset, tail->data(), tail->size());
    read_us += std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::steady_clock::now() - started)
                   .count();
    file.host_blocks.push_back(HostRangeBlock{tail_offset, tail});
    bytes_read += tail->size();
  }
}


}  // namespace gpu_compactor::gds
