#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GpuCompactionInput {
  const char* path_ptr;
  size_t path_len;
  uint8_t has_override_sequence;
  uint64_t override_sequence;
} GpuCompactionInput;

typedef struct GpuCompactionOutput {
  const char* parquet_path_ptr;
  size_t parquet_path_len;
  const char* index_path_ptr;
  size_t index_path_len;
} GpuCompactionOutput;

typedef struct GpuCompactionOptions {
  uint8_t filter_deleted;
  uint8_t delete_op_type;
  uint8_t append_mode;
  int32_t merge_mode;
  int32_t merge_backend;
  uint8_t flat_format;
  uint32_t row_group_size;
  uint8_t has_output_time_range;
  uint8_t has_output_time_range_start;
  uint8_t has_output_time_range_end;
  int64_t output_time_range_start;
  int64_t output_time_range_end;
  int32_t output_time_range_unit;
  const uint8_t* metadata_json_ptr;
  size_t metadata_json_len;
  const uint8_t* time_index_column_name_ptr;
  size_t time_index_column_name_len;
  const uint8_t* output_column_names_ptr;
  size_t output_column_names_len;
  uint8_t tag_index_mode;  // 0: disabled, 1: fused, 2: standalone
  uint32_t tag_index_segment_row_count;
  const uint32_t* dense_pk_column_ids;
  const uint8_t* dense_pk_indexed_mask;
  size_t dense_pk_num_fields;
  int32_t io_mode;  // 0: GDS, 1: pinned host staging
  uint64_t memory_budget_bytes;  // Generic cuDF path; 0 uses currently free memory
  uint8_t prefetch;
  uint8_t write_coalescing;
} GpuCompactionOptions;

typedef struct GpuRowGroupRange {
  size_t input_index;
  uint32_t row_group_start;
  uint32_t row_group_count;
  uint64_t row_offset;
  uint64_t num_rows;
} GpuRowGroupRange;

typedef struct GpuInputByteRange {
  size_t input_index;
  uint64_t offset;
  uint64_t length;
  uint8_t host_memory;
} GpuInputByteRange;

typedef struct GpuPartitionKeyRange {
  uint8_t merge_free;
  uint8_t has_start;
  const uint8_t* start_ptr;
  size_t start_len;
  uint8_t has_end;
  const uint8_t* end_ptr;
  size_t end_len;
} GpuPartitionKeyRange;

typedef struct GpuCompactionResult {
  uint64_t parquet_file_size;
  uint64_t index_file_size;
  uint64_t num_rows;
  uint64_t num_row_groups;
  uint64_t num_series;
  int64_t min_ts;
  int64_t max_ts;
  int32_t ts_unit;
  uint32_t available_index_mask;
} GpuCompactionResult;

typedef struct GpuCompactionProfile {
  int64_t total_ms;
  int64_t read_ms;
  int64_t dict_ms;
  int64_t sort_ms;
  int64_t dedup_ms;
  int64_t materialize_ms;
  int64_t write_ms;
  int64_t other_ms;
  int64_t bucket_count;
  int64_t index_build_ms;  // Time spent in GPU inverted index build only
  // Input materialization envelope: on-demand reads, Parquet decode, input
  // normalization/filtering, and the final stream synchronization.
  int64_t input_materialize_ms;
  int64_t encode_ms;
  int64_t read_host_pread_ms;
  int64_t write_open_ms;
  int64_t write_wait_ms;
  int64_t write_fsync_ms;
  uint64_t physical_read_bytes;
  uint64_t reused_read_bytes;
  uint64_t device_write_bytes;
  uint64_t host_write_bytes;
  uint64_t partition_peak_memory_bytes;
  uint64_t index_peak_memory_bytes;
  uint64_t index_phase_peak_memory_bytes;
  uint64_t index_shared_retained_bytes;
  uint64_t merge_peak_memory_bytes;
  uint64_t failed_current_memory_bytes;
  int32_t failure_phase;  // 0: merge/decode/encode, 1: index
  int32_t execution_path; // 1: concatenate, 2: packed merge, 3: full sort
  uint64_t failed_allocation_bytes;
  uint64_t read_staging_peak_bytes;
  uint64_t write_staging_peak_bytes;
  int64_t gds_read;
  int64_t gds_write;
  int64_t io_cache_misses;
  uint64_t write_fragment_count;
  uint64_t write_device_fragment_count;
  uint64_t write_host_fragment_count;
  uint64_t write_slab_count;
  uint64_t write_slab_payload_bytes;
  uint64_t write_slab_physical_bytes;
  int64_t write_pool_wait_us;
  int64_t write_event_wait_us;
  int64_t write_gds_queue_us;
  int64_t write_gds_service_us;
  uint64_t write_outstanding_peak_bytes;
  uint64_t write_pool_capacity_bytes;
  uint64_t gds_read_bytes;
  uint64_t host_read_bytes;
  uint64_t host_reused_read_bytes;
  uint64_t device_reused_read_bytes;
  int64_t read_gds_service_us;
  // End-to-end datasource request time, including GDS, D2D, and completion.
  int64_t read_request_elapsed_us;
  int64_t read_event_wait_us;
  int64_t read_pool_wait_us;
  uint64_t read_logical_request_count;
  uint64_t read_physical_chunk_count;
  uint64_t read_d2d_bytes;
  uint64_t read_pool_capacity_bytes;
  int64_t prefetch_gds_service_us;
  int64_t demand_gds_service_us;
  int64_t prefetch_pool_wait_us;
  uint64_t prefetch_bytes;
  uint64_t prefetch_hit_bytes;
  uint64_t prefetch_miss_bytes;
  uint64_t prefetch_hit_requests;
  uint64_t prefetch_miss_requests;
  uint64_t host_staged_read_bytes;
  uint64_t host_staged_write_bytes;
} GpuCompactionProfile;

struct ArrowArrayStream;
struct ArrowSchema;
struct ArrowArray;

int gpu_compact_arrow_stream_run(struct ArrowArrayStream* input_stream,
                                 const GpuCompactionOptions* options,
                                 struct ArrowSchema* out_schema,
                                 struct ArrowArray* out_array,
                                 GpuCompactionResult* result,
                                 GpuCompactionProfile* profile,
                                 char* err_buf,
                                 size_t err_buf_len);

int gpu_compact_selected_row_groups_run(
    const GpuCompactionInput* inputs,
    size_t num_inputs,
    const GpuRowGroupRange* selections,
    size_t num_selections,
    const GpuPartitionKeyRange* key_range,
    const GpuCompactionOutput* outputs,
    size_t num_outputs,
    const GpuCompactionOptions* options,
    GpuCompactionResult* results,
    size_t results_len,
    GpuCompactionProfile* profile,
    size_t* outputs_written,
    char* err_buf,
    size_t err_buf_len);

typedef void* GpuPartitionReadHandle;
typedef void* GpuPartitionResultHandle;
typedef void* GpuGdsContextHandle;
typedef void* GpuTagInvertedResult;

// Creates a compaction-scoped strict-GDS context and opens reusable input handles.
int gpu_gds_context_create(const GpuCompactionInput* inputs,
                           size_t num_inputs,
                           uint64_t read_slot_capacity,
                           uint64_t write_slot_capacity,
                           const GpuCompactionOptions* options,
                           GpuGdsContextHandle* out_handle,
                           char* err_buf,
                           size_t err_buf_len);

void gpu_gds_context_destroy(GpuGdsContextHandle handle);

// Prefetches one partition's compressed Parquet bytes without decoding them.
int gpu_partition_read(GpuGdsContextHandle context,
                       const GpuRowGroupRange* selections,
                       size_t num_selections,
                       const GpuInputByteRange* byte_ranges,
                       size_t num_byte_ranges,
                       const GpuPartitionKeyRange* key_range,
                       const GpuCompactionOptions* options,
                       GpuPartitionReadHandle* out_handle,
                       GpuCompactionProfile* profile,
                       char* err_buf,
                       size_t err_buf_len);

// Consumes read_handle, decodes and compacts the partition, and buffers the
// encoded Parquet output. The caller owns a successful result handle.
int gpu_partition_compute(GpuPartitionReadHandle read_handle,
                          const GpuCompactionOutput* output,
                          const GpuCompactionOptions* options,
                          GpuPartitionResultHandle* out_handle,
                          GpuCompactionProfile* profile,
                          char* err_buf,
                          size_t err_buf_len);

// Writes the buffered Parquet output with strict GDS. The call borrows the
// result handle; the caller must destroy it after write returns.
int gpu_partition_write(GpuPartitionResultHandle result_handle,
                        const GpuCompactionOptions* options,
                        GpuCompactionResult* result,
                        GpuCompactionProfile* profile,
                        size_t* output_written,
                        char* err_buf,
                        size_t err_buf_len);

int gpu_partition_result_snapshot(GpuPartitionResultHandle result_handle,
                                  GpuCompactionResult* result,
                                  char* err_buf,
                                  size_t err_buf_len);

int gpu_partition_take_tag_inverted(GpuPartitionResultHandle result_handle,
                                    GpuTagInvertedResult* out_tag_result,
                                    char* err_buf,
                                    size_t err_buf_len);

void gpu_partition_read_destroy(GpuPartitionReadHandle handle);
void gpu_partition_result_destroy(GpuPartitionResultHandle handle);

// Returns CUDA memory information after runtime initialization.
int gpu_memory_info(uint64_t* free_bytes,
                    uint64_t* total_bytes,
                    char* err_buf,
                    size_t err_buf_len);

// Returns analytical per-row auxiliary storage; packed_key_bytes is 8 or 16.
void gpu_compaction_aux_bytes_per_row(uint32_t packed_key_bytes,
                                      uint64_t* merge_free_bytes,
                                      uint64_t* merge_required_bytes);

int gpu_compact_run(const GpuCompactionInput* inputs,
                    size_t num_inputs,
                    const GpuCompactionOutput* outputs,
                    size_t num_outputs,
                    const GpuCompactionOptions* options,
                    GpuCompactionResult* results,
                    size_t results_len,
                    GpuCompactionProfile* profile,
                    size_t* outputs_written,
                    char* err_buf,
                    size_t err_buf_len);

// --- Job-based async pipeline API ---

typedef void* GpuCompactionJob;
typedef void* GpuComputeHandle;

// Phase 1: Create a compaction job and start async read of all input files.
int gpu_job_create(const GpuCompactionInput* inputs,
                   size_t num_inputs,
                   const GpuCompactionOptions* options,
                   GpuCompactionJob* out_job,
                   char* err_buf,
                   size_t err_buf_len);

// Phase 3: Wait for the async read started by gpu_job_create to complete.
int gpu_job_wait_read(GpuCompactionJob job,
                      GpuCompactionProfile* profile,
                      char* err_buf,
                      size_t err_buf_len);

// Phase 4a: Start async GPU compute for selected segments.
// segment_index is the original index of this segment in the scheduler output,
// used to preserve segment order when writing results.
int gpu_job_start_compute(GpuCompactionJob job,
                          const GpuRowGroupRange* selections,
                          size_t num_selections,
                          size_t segment_index,
                          GpuComputeHandle* out_handle,
                          char* err_buf,
                          size_t err_buf_len);

// Wait for an async GPU compute to complete.
int gpu_job_wait_compute(GpuComputeHandle handle,
                         GpuCompactionResult* result,
                         GpuCompactionProfile* profile,
                         char* err_buf,
                         size_t err_buf_len);

// Phase 4b: Export selected segment data as an Arrow C stream for CPU processing.
int gpu_job_export_arrow(GpuCompactionJob job,
                         const GpuRowGroupRange* selections,
                         size_t num_selections,
                         struct ArrowArrayStream* out_stream,
                         char* err_buf,
                         size_t err_buf_len);

// Phase 4c: Import CPU-computed Arrow data back into the job.
int gpu_job_import_arrow(GpuCompactionJob job,
                         const struct ArrowArrayStream* stream,
                         size_t segment_index,
                         char* err_buf,
                         size_t err_buf_len);

// Phase 5: Write all outputs (both GPU-computed and CPU-imported).
int gpu_job_write_outputs(GpuCompactionJob job,
                          const GpuCompactionOutput* outputs,
                          size_t num_outputs,
                          GpuCompactionResult* results,
                          size_t results_len,
                          size_t* outputs_written,
                          GpuCompactionProfile* profile,
                          char* err_buf,
                          size_t err_buf_len);

int gpu_job_write_outputs_with_tag_inverted(GpuCompactionJob job,
                                            const GpuCompactionOutput* outputs,
                                            size_t num_outputs,
                                            GpuCompactionResult* results,
                                            size_t results_len,
                                            size_t* outputs_written,
                                            GpuCompactionProfile* profile,
                                            uint32_t segment_row_count,
                                            const uint32_t* dense_pk_column_ids,
                                            const uint8_t* dense_pk_indexed_mask,
                                            size_t dense_pk_num_fields,
                                            GpuTagInvertedResult* out_tag_result,
                                            char* err_buf,
                                            size_t err_buf_len);

int gpu_tag_inverted_export_flat(
    GpuTagInvertedResult result,
    const uint32_t** entry_column_ids,
    const uint32_t** entry_value_offsets,
    const uint32_t** entry_segment_starts,
    const uint32_t** entry_segment_counts,
    size_t* entry_len,
    const uint8_t** value_bytes,
    size_t* value_bytes_len,
    const uint32_t** segment_ids,
    size_t* segment_ids_len,
    const uint32_t** null_column_ids,
    const uint32_t** null_segment_ids,
    size_t* null_len,
    char* err_buf,
    size_t err_buf_len);

int gpu_tag_inverted_destroy(GpuTagInvertedResult result);

// --- Streaming D2H + Parquet Write API ---
// Allows writing parquet files while simultaneously streaming data back to CPU
// for index building, avoiding a disk round-trip on the CPU fallback path.

typedef void* StreamingWriteHandle;
typedef void* GpuD2hChunkHandle;

// Start streaming write: launches parquet write in a background thread and
// prepares for D2H streaming of the concatenated table.
// row_group_size controls the size of each D2H chunk.
StreamingWriteHandle gpu_job_start_streaming_write(
    GpuCompactionJob job,
    const GpuCompactionOutput* outputs,
    size_t num_outputs,
    uint32_t row_group_size,
    char* err_buf,
    size_t err_buf_len);

// Get next D2H chunk. Each chunk contains up to row_group_size rows.
// Returns 0 = chunk available, 1 = no more data, -1 = error.
int gpu_job_d2h_next_chunk(StreamingWriteHandle handle,
                           GpuD2hChunkHandle* out_chunk,
                           char* err_buf,
                           size_t err_buf_len);

// Wait for the background parquet write to complete and collect results.
int gpu_job_finish_streaming_write(StreamingWriteHandle handle,
                                   GpuCompactionResult* results,
                                   size_t results_len,
                                   size_t* outputs_written,
                                   GpuCompactionProfile* profile,
                                   char* err_buf,
                                   size_t err_buf_len);

// Destroy the streaming write handle and free all resources.
void gpu_job_streaming_write_destroy(StreamingWriteHandle handle);

// --- D2H Chunk Accessors ---

int64_t gpu_d2h_chunk_num_rows(GpuD2hChunkHandle chunk);
int32_t gpu_d2h_chunk_num_columns(GpuD2hChunkHandle chunk);
int32_t gpu_d2h_chunk_column_type(GpuD2hChunkHandle chunk, int32_t col_idx);

// Get data buffer pointer and size for a column.
// Returns 0 on success, -1 on error (e.g. invalid index).
int32_t gpu_d2h_chunk_column_data(GpuD2hChunkHandle chunk, int32_t col_idx,
                                  const uint8_t** out_ptr, int64_t* out_size);

// Get null mask pointer and size. If no nulls, *out_ptr=NULL and *out_size=0.
int32_t gpu_d2h_chunk_column_null(GpuD2hChunkHandle chunk, int32_t col_idx,
                                  const uint8_t** out_ptr, int64_t* out_size);

// Get offsets buffer (for string/binary columns). For numeric columns,
// *out_ptr=NULL and *out_size=0.
int32_t gpu_d2h_chunk_column_offsets(GpuD2hChunkHandle chunk, int32_t col_idx,
                                     const int32_t** out_ptr, int64_t* out_size);

void gpu_d2h_chunk_destroy(GpuD2hChunkHandle chunk);

// --- IPC Buffer Export API ---
// Exports GPU-computed results as an Arrow IPC stream buffer in host memory.

typedef void* GpuIpcBuffer;

int gpu_job_export_to_ipc_buffer(GpuCompactionJob job,
                                 const uint8_t** out_data,
                                 size_t* out_size,
                                 GpuIpcBuffer* out_handle,
                                 char* err_buf,
                                 size_t err_buf_len);

int gpu_job_ipc_buffer_destroy(GpuIpcBuffer handle);

// Phase 6: Destroy the job and free all GPU resources.
int gpu_job_destroy(GpuCompactionJob job);

#ifdef __cplusplus
}
#endif
