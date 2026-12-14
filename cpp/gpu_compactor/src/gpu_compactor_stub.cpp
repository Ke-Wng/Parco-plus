#include "gpu_compactor.h"

#include <cstring>

int gpu_compact_run(const GpuCompactionInput* /*inputs*/,
                    size_t /*num_inputs*/,
                    const GpuCompactionOutput* /*outputs*/,
                    size_t /*num_outputs*/,
                    const GpuCompactionOptions* /*options*/,
                    GpuCompactionResult* results,
                    size_t results_len,
                    GpuCompactionProfile* profile,
                    size_t* outputs_written,
                    char* err_buf,
                    size_t err_buf_len) {
  if (results && results_len > 0) {
    std::memset(results, 0, sizeof(GpuCompactionResult) * results_len);
  }
  if (profile) {
    std::memset(profile, 0, sizeof(GpuCompactionProfile));
  }
  if (outputs_written) {
    *outputs_written = 0;
  }
  if (err_buf && err_buf_len > 0) {
    const char* msg = "gpu_compact_run is not implemented";
    std::strncpy(err_buf, msg, err_buf_len - 1);
    err_buf[err_buf_len - 1] = '\0';
  }
  return -1;
}

int gpu_compact_selected_row_groups_run(
    const GpuCompactionInput* /*inputs*/,
    size_t /*num_inputs*/,
    const GpuRowGroupRange* /*selections*/,
    size_t /*num_selections*/,
    const GpuPartitionKeyRange* /*key_range*/,
    const GpuCompactionOutput* /*outputs*/,
    size_t /*num_outputs*/,
    const GpuCompactionOptions* /*options*/,
    GpuCompactionResult* results,
    size_t results_len,
    GpuCompactionProfile* profile,
    size_t* outputs_written,
    char* err_buf,
    size_t err_buf_len) {
  if (results && results_len > 0) {
    std::memset(results, 0, sizeof(GpuCompactionResult) * results_len);
  }
  if (profile) {
    std::memset(profile, 0, sizeof(GpuCompactionProfile));
  }
  if (outputs_written) {
    *outputs_written = 0;
  }
  if (err_buf && err_buf_len > 0) {
    const char* msg = "gpu_compact_selected_row_groups_run is not implemented";
    std::strncpy(err_buf, msg, err_buf_len - 1);
    err_buf[err_buf_len - 1] = '\0';
  }
  return -1;
}

static int partition_stage_stub(const char* message,
                                GpuCompactionProfile* profile,
                                char* err_buf,
                                size_t err_buf_len) {
  if (profile) { std::memset(profile, 0, sizeof(*profile)); }
  if (err_buf && err_buf_len > 0) {
    std::strncpy(err_buf, message, err_buf_len - 1);
    err_buf[err_buf_len - 1] = '\0';
  }
  return -1;
}

int gpu_gds_context_create(const GpuCompactionInput*, size_t, uint64_t, uint64_t, const GpuCompactionOptions*,
                           GpuGdsContextHandle* out_handle,
                           char* err_buf, size_t err_buf_len) {
  if (out_handle) { *out_handle = nullptr; }
  return partition_stage_stub(
      "gpu_gds_context_create is not implemented", nullptr, err_buf, err_buf_len);
}

void gpu_gds_context_destroy(GpuGdsContextHandle) {}

int gpu_partition_read(GpuGdsContextHandle,
                       const GpuRowGroupRange*, size_t,
                       const GpuInputByteRange*, size_t,
                       const GpuPartitionKeyRange*, const GpuCompactionOptions*,
                       GpuPartitionReadHandle* out_handle,
                       GpuCompactionProfile* profile, char* err_buf, size_t err_buf_len) {
  if (out_handle) { *out_handle = nullptr; }
  return partition_stage_stub("gpu_partition_read is not implemented", profile, err_buf, err_buf_len);
}

int gpu_partition_compute(GpuPartitionReadHandle, const GpuCompactionOutput*,
                          const GpuCompactionOptions*,
                          GpuPartitionResultHandle* out_handle,
                          GpuCompactionProfile* profile, char* err_buf, size_t err_buf_len) {
  if (out_handle) { *out_handle = nullptr; }
  return partition_stage_stub("gpu_partition_compute is not implemented", profile, err_buf, err_buf_len);
}

int gpu_partition_write(GpuPartitionResultHandle, const GpuCompactionOptions*,
                        GpuCompactionResult* result,
                        GpuCompactionProfile* profile, size_t* output_written,
                        char* err_buf, size_t err_buf_len) {
  if (result) { std::memset(result, 0, sizeof(*result)); }
  if (output_written) { *output_written = 0; }
  return partition_stage_stub("gpu_partition_write is not implemented", profile, err_buf, err_buf_len);
}

int gpu_partition_result_snapshot(GpuPartitionResultHandle,
                                  GpuCompactionResult* result,
                                  char* err_buf,
                                  size_t err_buf_len) {
  if (result) { std::memset(result, 0, sizeof(*result)); }
  return partition_stage_stub(
      "gpu_partition_result_snapshot is not implemented", nullptr, err_buf, err_buf_len);
}

int gpu_partition_take_tag_inverted(GpuPartitionResultHandle,
                                    GpuTagInvertedResult* out_tag_result,
                                    char* err_buf,
                                    size_t err_buf_len) {
  if (out_tag_result) { *out_tag_result = nullptr; }
  return partition_stage_stub(
      "gpu_partition_take_tag_inverted is not implemented", nullptr, err_buf, err_buf_len);
}

void gpu_partition_read_destroy(GpuPartitionReadHandle) {}
void gpu_partition_result_destroy(GpuPartitionResultHandle) {}

int gpu_memory_info(uint64_t*, uint64_t*, char* err_buf, size_t err_buf_len) {
  return partition_stage_stub("gpu_memory_info is not implemented", nullptr, err_buf, err_buf_len);
}

void gpu_compaction_aux_bytes_per_row(uint32_t packed_key_bytes,
                                      uint64_t* merge_free_bytes,
                                      uint64_t* merge_required_bytes) {
  if (merge_free_bytes) { *merge_free_bytes = 4; }
  if (merge_required_bytes) { *merge_required_bytes = 2 * (packed_key_bytes + sizeof(int32_t)); }
}

int gpu_compact_arrow_stream_run(ArrowArrayStream* /*input_stream*/,
                                 const GpuCompactionOptions* /*options*/,
                                 ArrowSchema* /*out_schema*/,
                                 ArrowArray* /*out_array*/,
                                 GpuCompactionResult* result,
                                 GpuCompactionProfile* profile,
                                 char* err_buf,
                                 size_t err_buf_len) {
  if (result) {
    std::memset(result, 0, sizeof(GpuCompactionResult));
  }
  if (profile) {
    std::memset(profile, 0, sizeof(GpuCompactionProfile));
  }
  if (err_buf && err_buf_len > 0) {
    const char* msg = "gpu_compact_arrow_stream_run is built without libcudf";
    std::strncpy(err_buf, msg, err_buf_len - 1);
    err_buf[err_buf_len - 1] = '\0';
  }
  return -1;
}

// --- Job-based async pipeline stubs ---

static void stub_zero_results(GpuCompactionResult* results, size_t results_len,
                              GpuCompactionProfile* profile,
                              size_t* outputs_written) {
  if (results && results_len > 0) {
    std::memset(results, 0, sizeof(GpuCompactionResult) * results_len);
  }
  if (profile) {
    std::memset(profile, 0, sizeof(GpuCompactionProfile));
  }
  if (outputs_written) {
    *outputs_written = 0;
  }
}

static void stub_write_error(char* err_buf, size_t err_buf_len, const char* msg) {
  if (err_buf && err_buf_len > 0) {
    std::strncpy(err_buf, msg, err_buf_len - 1);
    err_buf[err_buf_len - 1] = '\0';
  }
}

int gpu_job_create(const GpuCompactionInput* /*inputs*/,
                   size_t /*num_inputs*/,
                   const GpuCompactionOptions* /*options*/,
                   GpuCompactionJob* /*out_job*/,
                   char* err_buf,
                   size_t err_buf_len) {
  stub_write_error(err_buf, err_buf_len, "gpu_job_create is not implemented");
  return -1;
}

int gpu_job_wait_read(GpuCompactionJob /*job*/,
                      GpuCompactionProfile* profile,
                      char* err_buf,
                      size_t err_buf_len) {
  stub_write_error(err_buf, err_buf_len, "gpu_job_wait_read is not implemented");
  if (profile) {
    std::memset(profile, 0, sizeof(GpuCompactionProfile));
  }
  return -1;
}

int gpu_job_start_compute(GpuCompactionJob /*job*/,
                          const GpuRowGroupRange* /*selections*/,
                          size_t /*num_selections*/,
                          size_t /*segment_index*/,
                          GpuComputeHandle* /*out_handle*/,
                          char* err_buf,
                          size_t err_buf_len) {
  stub_write_error(err_buf, err_buf_len, "gpu_job_start_compute is not implemented");
  return -1;
}

int gpu_job_wait_compute(GpuComputeHandle /*handle*/,
                         GpuCompactionResult* result,
                         GpuCompactionProfile* profile,
                         char* err_buf,
                         size_t err_buf_len) {
  stub_write_error(err_buf, err_buf_len, "gpu_job_wait_compute is not implemented");
  if (result) {
    std::memset(result, 0, sizeof(GpuCompactionResult));
  }
  if (profile) {
    std::memset(profile, 0, sizeof(GpuCompactionProfile));
  }
  return -1;
}

int gpu_job_export_arrow(GpuCompactionJob /*job*/,
                         const GpuRowGroupRange* /*selections*/,
                         size_t /*num_selections*/,
                         ArrowArrayStream* /*out_stream*/,
                         char* err_buf,
                         size_t err_buf_len) {
  stub_write_error(err_buf, err_buf_len, "gpu_job_export_arrow is not implemented");
  return -1;
}

int gpu_job_import_arrow(GpuCompactionJob /*job*/,
                         const ArrowArrayStream* /*stream*/,
                         size_t /*segment_index*/,
                         char* err_buf,
                         size_t err_buf_len) {
  stub_write_error(err_buf, err_buf_len, "gpu_job_import_arrow is not implemented");
  return -1;
}

int gpu_job_write_outputs(GpuCompactionJob /*job*/,
                          const GpuCompactionOutput* /*outputs*/,
                          size_t /*num_outputs*/,
                          GpuCompactionResult* results,
                          size_t results_len,
                          size_t* outputs_written,
                          GpuCompactionProfile* profile,
                          char* err_buf,
                          size_t err_buf_len) {
  stub_write_error(err_buf, err_buf_len, "gpu_job_write_outputs is not implemented");
  stub_zero_results(results, results_len, profile, outputs_written);
  return -1;
}

int gpu_job_write_outputs_with_tag_inverted(GpuCompactionJob /*job*/,
                                            const GpuCompactionOutput* /*outputs*/,
                                            size_t /*num_outputs*/,
                                            GpuCompactionResult* results,
                                            size_t results_len,
                                            size_t* outputs_written,
                                            GpuCompactionProfile* profile,
                                            uint32_t /*segment_row_count*/,
                                            const uint32_t* /*dense_pk_column_ids*/,
                                            const uint8_t* /*dense_pk_indexed_mask*/,
                                            size_t /*dense_pk_num_fields*/,
                                            GpuTagInvertedResult* /*out_tag_result*/,
                                            char* err_buf,
                                            size_t err_buf_len) {
  stub_write_error(err_buf, err_buf_len,
                   "gpu_job_write_outputs_with_tag_inverted is not implemented");
  stub_zero_results(results, results_len, profile, outputs_written);
  return -1;
}

int gpu_tag_inverted_export_flat(GpuTagInvertedResult /*result*/,
                                 const uint32_t** /*entry_column_ids*/,
                                 const uint32_t** /*entry_value_offsets*/,
                                 const uint32_t** /*entry_segment_starts*/,
                                 const uint32_t** /*entry_segment_counts*/,
                                 size_t* /*entry_len*/,
                                 const uint8_t** /*value_bytes*/,
                                 size_t* /*value_bytes_len*/,
                                 const uint32_t** /*segment_ids*/,
                                 size_t* /*segment_ids_len*/,
                                 const uint32_t** /*null_column_ids*/,
                                 const uint32_t** /*null_segment_ids*/,
                                 size_t* /*null_len*/,
                                 char* err_buf,
                                 size_t err_buf_len) {
  stub_write_error(err_buf, err_buf_len, "gpu_tag_inverted_export_flat is not implemented");
  return -1;
}

int gpu_tag_inverted_destroy(GpuTagInvertedResult /*result*/) {
  return 0;
}

// --- Streaming D2H stubs ---

StreamingWriteHandle gpu_job_start_streaming_write(
    GpuCompactionJob /*job*/,
    const GpuCompactionOutput* /*outputs*/,
    size_t /*num_outputs*/,
    uint32_t /*row_group_size*/,
    char* err_buf,
    size_t err_buf_len) {
  stub_write_error(err_buf, err_buf_len,
                   "gpu_job_start_streaming_write is not implemented");
  return nullptr;
}

int gpu_job_d2h_next_chunk(StreamingWriteHandle /*handle*/,
                           GpuD2hChunkHandle* out_chunk,
                           char* err_buf,
                           size_t err_buf_len) {
  if (out_chunk) *out_chunk = nullptr;
  stub_write_error(err_buf, err_buf_len,
                   "gpu_job_d2h_next_chunk is not implemented");
  return -1;
}

int gpu_job_finish_streaming_write(StreamingWriteHandle /*handle*/,
                                   GpuCompactionResult* results,
                                   size_t results_len,
                                   size_t* outputs_written,
                                   GpuCompactionProfile* profile,
                                   char* err_buf,
                                   size_t err_buf_len) {
  if (results && results_len > 0)
    std::memset(results, 0, sizeof(GpuCompactionResult) * results_len);
  if (outputs_written) *outputs_written = 0;
  if (profile) std::memset(profile, 0, sizeof(GpuCompactionProfile));
  stub_write_error(err_buf, err_buf_len,
                   "gpu_job_finish_streaming_write is not implemented");
  return -1;
}

void gpu_job_streaming_write_destroy(StreamingWriteHandle /*handle*/) {}

int64_t gpu_d2h_chunk_num_rows(GpuD2hChunkHandle /*chunk*/) { return 0; }
int32_t gpu_d2h_chunk_num_columns(GpuD2hChunkHandle /*chunk*/) { return 0; }
int32_t gpu_d2h_chunk_column_type(GpuD2hChunkHandle /*chunk*/,
                                  int32_t /*col_idx*/) {
  return -1;
}
int32_t gpu_d2h_chunk_column_data(GpuD2hChunkHandle /*chunk*/,
                                  int32_t /*col_idx*/,
                                  const uint8_t** out_ptr, int64_t* out_size) {
  if (out_ptr) *out_ptr = nullptr;
  if (out_size) *out_size = 0;
  return -1;
}
int32_t gpu_d2h_chunk_column_null(GpuD2hChunkHandle /*chunk*/,
                                  int32_t /*col_idx*/,
                                  const uint8_t** out_ptr, int64_t* out_size) {
  if (out_ptr) *out_ptr = nullptr;
  if (out_size) *out_size = 0;
  return -1;
}
int32_t gpu_d2h_chunk_column_offsets(GpuD2hChunkHandle /*chunk*/,
                                     int32_t /*col_idx*/,
                                     const int32_t** out_ptr,
                                     int64_t* out_size) {
  if (out_ptr) *out_ptr = nullptr;
  if (out_size) *out_size = 0;
  return -1;
}
void gpu_d2h_chunk_destroy(GpuD2hChunkHandle /*chunk*/) {}

int gpu_job_destroy(GpuCompactionJob /*job*/) {
  return 0;
}
