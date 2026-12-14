//! C ABI types and function declarations for the GPU compactor.

use std::os::raw::{c_char, c_int, c_void};

#[repr(C)]
pub(crate) struct GpuCompactionInput {
    pub(crate) path_ptr: *const c_char,
    pub(crate) path_len: usize,
    pub(crate) has_override_sequence: u8,
    pub(crate) override_sequence: u64,
}

// Safety: the pointed-to CString is immutable, kept alive by the caller, and
// every FFI consumer is synchronous.
unsafe impl Send for GpuCompactionInput {}
unsafe impl Sync for GpuCompactionInput {}

#[repr(C)]
pub(crate) struct GpuCompactionOutput {
    pub(crate) parquet_path_ptr: *const c_char,
    pub(crate) parquet_path_len: usize,
    pub(crate) index_path_ptr: *const c_char,
    pub(crate) index_path_len: usize,
}

// Safety: GpuCompactionOutput only holds pointers to CString values owned by
// the same scope. The FFI calls that consume these pointers are synchronous.
unsafe impl Send for GpuCompactionOutput {}

#[repr(C)]
pub(crate) struct GpuCompactionOptions {
    pub(crate) filter_deleted: u8,
    pub(crate) delete_op_type: u8,
    pub(crate) append_mode: u8,
    pub(crate) merge_mode: i32,
    pub(crate) merge_backend: i32,
    pub(crate) flat_format: u8,
    pub(crate) row_group_size: u32,
    pub(crate) has_output_time_range: u8,
    pub(crate) has_output_time_range_start: u8,
    pub(crate) has_output_time_range_end: u8,
    pub(crate) output_time_range_start: i64,
    pub(crate) output_time_range_end: i64,
    pub(crate) output_time_range_unit: i32,
    pub(crate) metadata_json_ptr: *const u8,
    pub(crate) metadata_json_len: usize,
    pub(crate) time_index_column_name_ptr: *const u8,
    pub(crate) time_index_column_name_len: usize,
    pub(crate) output_column_names_ptr: *const u8,
    pub(crate) output_column_names_len: usize,
    pub(crate) tag_index_mode: u8,
    pub(crate) tag_index_segment_row_count: u32,
    pub(crate) dense_pk_column_ids: *const u32,
    pub(crate) dense_pk_indexed_mask: *const u8,
    pub(crate) dense_pk_num_fields: usize,
    pub(crate) io_mode: i32,
    pub(crate) memory_budget_bytes: u64,
    pub(crate) prefetch: u8,
    pub(crate) write_coalescing: u8,
}

// Safety: all pointed-to option buffers are immutable, kept alive by the
// caller, and consumed only by synchronous FFI calls.
unsafe impl Send for GpuCompactionOptions {}
unsafe impl Sync for GpuCompactionOptions {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GpuCompactionResult {
    pub(crate) parquet_file_size: u64,
    pub(crate) index_file_size: u64,
    pub(crate) num_rows: u64,
    pub(crate) num_row_groups: u64,
    pub(crate) num_series: u64,
    pub(crate) min_ts: i64,
    pub(crate) max_ts: i64,
    pub(crate) ts_unit: i32,
    pub(crate) available_index_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct GpuCompactionProfile {
    pub(crate) total_ms: i64,
    pub(crate) read_ms: i64,
    pub(crate) dict_ms: i64,
    pub(crate) sort_ms: i64,
    pub(crate) dedup_ms: i64,
    pub(crate) materialize_ms: i64,
    pub(crate) write_ms: i64,
    pub(crate) other_ms: i64,
    pub(crate) bucket_count: i64,
    pub(crate) index_build_ms: i64,
    pub(crate) input_materialize_ms: i64,
    pub(crate) encode_ms: i64,
    pub(crate) read_host_pread_ms: i64,
    pub(crate) write_open_ms: i64,
    pub(crate) write_wait_ms: i64,
    pub(crate) write_fsync_ms: i64,
    pub(crate) physical_read_bytes: u64,
    pub(crate) reused_read_bytes: u64,
    pub(crate) device_write_bytes: u64,
    pub(crate) host_write_bytes: u64,
    pub(crate) partition_peak_memory_bytes: u64,
    pub(crate) index_peak_memory_bytes: u64,
    pub(crate) index_phase_peak_memory_bytes: u64,
    pub(crate) index_shared_retained_bytes: u64,
    pub(crate) merge_peak_memory_bytes: u64,
    pub(crate) failed_current_memory_bytes: u64,
    pub(crate) failure_phase: i32,
    pub(crate) execution_path: i32,
    pub(crate) failed_allocation_bytes: u64,
    pub(crate) read_staging_peak_bytes: u64,
    pub(crate) write_staging_peak_bytes: u64,
    pub(crate) gds_read: i64,
    pub(crate) gds_write: i64,
    pub(crate) io_cache_misses: i64,
    pub(crate) write_fragment_count: u64,
    pub(crate) write_device_fragment_count: u64,
    pub(crate) write_host_fragment_count: u64,
    pub(crate) write_slab_count: u64,
    pub(crate) write_slab_payload_bytes: u64,
    pub(crate) write_slab_physical_bytes: u64,
    pub(crate) write_pool_wait_us: i64,
    pub(crate) write_event_wait_us: i64,
    pub(crate) write_gds_queue_us: i64,
    pub(crate) write_gds_service_us: i64,
    pub(crate) write_outstanding_peak_bytes: u64,
    pub(crate) write_pool_capacity_bytes: u64,
    pub(crate) gds_read_bytes: u64,
    pub(crate) host_read_bytes: u64,
    pub(crate) host_reused_read_bytes: u64,
    pub(crate) device_reused_read_bytes: u64,
    pub(crate) read_gds_service_us: i64,
    pub(crate) read_request_elapsed_us: i64,
    pub(crate) read_event_wait_us: i64,
    pub(crate) read_pool_wait_us: i64,
    pub(crate) read_logical_request_count: u64,
    pub(crate) read_physical_chunk_count: u64,
    pub(crate) read_d2d_bytes: u64,
    pub(crate) read_pool_capacity_bytes: u64,
    pub(crate) prefetch_gds_service_us: i64,
    pub(crate) demand_gds_service_us: i64,
    pub(crate) prefetch_pool_wait_us: i64,
    pub(crate) prefetch_bytes: u64,
    pub(crate) prefetch_hit_bytes: u64,
    pub(crate) prefetch_miss_bytes: u64,
    pub(crate) prefetch_hit_requests: u64,
    pub(crate) prefetch_miss_requests: u64,
    pub(crate) host_staged_read_bytes: u64,
    pub(crate) host_staged_write_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GpuInputByteRange {
    pub(crate) input_index: usize,
    pub(crate) offset: u64,
    pub(crate) length: u64,
    pub(crate) host_memory: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GpuRowGroupRange {
    pub(crate) input_index: usize,
    pub(crate) row_group_start: u32,
    pub(crate) row_group_count: u32,
    pub(crate) row_offset: u64,
    pub(crate) num_rows: u64,
}

#[repr(C)]
pub(crate) struct GpuPartitionKeyRange {
    pub(crate) merge_free: u8,
    pub(crate) has_start: u8,
    pub(crate) start_ptr: *const u8,
    pub(crate) start_len: usize,
    pub(crate) has_end: u8,
    pub(crate) end_ptr: *const u8,
    pub(crate) end_len: usize,
}

#[repr(transparent)]
#[derive(Clone, Copy)]
pub(crate) struct GpuPartitionReadHandle(pub(super) *mut c_void);

#[repr(transparent)]
#[derive(Clone, Copy)]
pub(crate) struct GpuPartitionResultHandle(pub(super) *mut c_void);

#[repr(transparent)]
#[derive(Clone, Copy)]
pub(crate) struct GpuGdsContextHandle(pub(super) *mut c_void);

unsafe impl Send for GpuGdsContextHandle {}
unsafe impl Sync for GpuGdsContextHandle {}

/// Opaque handle to a GPU compaction job.
///
/// # Safety contract for Send + Sync
/// The underlying C++ object (`GpuCompactionJob`) is thread-safe: all
/// mutable state is accessed only through the CUDA stream passed at
/// construction, and the Rust side never mutates the raw pointer.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub(crate) struct GpuCompactionJob(pub(crate) *mut c_void);

// SAFETY: The C++ GpuCompactionJob is immutable from Rust's perspective
// and all internal mutations are stream-ordered on a single CUDA stream.
unsafe impl Send for GpuCompactionJob {}
unsafe impl Sync for GpuCompactionJob {}

/// Opaque handle to an async GPU compute operation.
///
/// # Safety contract for Send + Sync
/// The underlying C++ object is thread-safe: it owns a CUDA stream and
/// all operations on it are stream-ordered. The Rust side never mutates
/// the raw pointer directly.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub(crate) struct GpuComputeHandle(pub(crate) *mut c_void);

// SAFETY: The C++ GpuComputeHandle is immutable from Rust's perspective
// and all internal mutations are stream-ordered on a single CUDA stream.
unsafe impl Send for GpuComputeHandle {}
unsafe impl Sync for GpuComputeHandle {}

#[repr(transparent)]
#[derive(Clone, Copy)]
pub(crate) struct GpuTagInvertedResult(pub(crate) *mut c_void);

// SAFETY: The C++ GpuTagInvertedResult is immutable from Rust's perspective
// and all internal mutations are stream-ordered on a single CUDA stream.
unsafe impl Send for GpuTagInvertedResult {}
unsafe impl Sync for GpuTagInvertedResult {}

unsafe extern "C" {
    pub(crate) fn gpu_compact_selected_row_groups_run(
        inputs: *const GpuCompactionInput,
        num_inputs: usize,
        selections: *const GpuRowGroupRange,
        num_selections: usize,
        key_range: *const GpuPartitionKeyRange,
        outputs: *const GpuCompactionOutput,
        num_outputs: usize,
        options: *const GpuCompactionOptions,
        results: *mut GpuCompactionResult,
        results_len: usize,
        profile: *mut GpuCompactionProfile,
        outputs_written: *mut usize,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    pub(crate) fn gpu_gds_context_create(
        inputs: *const GpuCompactionInput,
        num_inputs: usize,
        read_slot_capacity: u64,
        write_slot_capacity: u64,
        options: *const GpuCompactionOptions,
        out_handle: *mut GpuGdsContextHandle,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    pub(crate) fn gpu_gds_context_destroy(handle: GpuGdsContextHandle);

    pub(crate) fn gpu_partition_read(
        context: GpuGdsContextHandle,
        selections: *const GpuRowGroupRange,
        num_selections: usize,
        byte_ranges: *const GpuInputByteRange,
        num_byte_ranges: usize,
        key_range: *const GpuPartitionKeyRange,
        options: *const GpuCompactionOptions,
        out_handle: *mut GpuPartitionReadHandle,
        profile: *mut GpuCompactionProfile,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    pub(crate) fn gpu_partition_compute(
        read_handle: GpuPartitionReadHandle,
        output: *const GpuCompactionOutput,
        options: *const GpuCompactionOptions,
        out_handle: *mut GpuPartitionResultHandle,
        profile: *mut GpuCompactionProfile,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    pub(crate) fn gpu_partition_write(
        result_handle: GpuPartitionResultHandle,
        options: *const GpuCompactionOptions,
        result: *mut GpuCompactionResult,
        profile: *mut GpuCompactionProfile,
        output_written: *mut usize,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    pub(crate) fn gpu_partition_result_snapshot(
        result_handle: GpuPartitionResultHandle,
        result: *mut GpuCompactionResult,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    pub(crate) fn gpu_partition_take_tag_inverted(
        result_handle: GpuPartitionResultHandle,
        out_tag_result: *mut GpuTagInvertedResult,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    pub(crate) fn gpu_partition_read_destroy(handle: GpuPartitionReadHandle);
    pub(crate) fn gpu_partition_result_destroy(handle: GpuPartitionResultHandle);

    pub(crate) fn gpu_memory_info(
        free_bytes: *mut u64,
        total_bytes: *mut u64,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    pub(crate) fn gpu_compaction_aux_bytes_per_row(
        packed_key_bytes: u32,
        merge_free_bytes: *mut u64,
        merge_required_bytes: *mut u64,
    );

    pub(crate) fn gpu_job_create(
        inputs: *const GpuCompactionInput,
        num_inputs: usize,
        options: *const GpuCompactionOptions,
        out_job: *mut GpuCompactionJob,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    pub(crate) fn gpu_job_wait_read(
        job: GpuCompactionJob,
        profile: *mut GpuCompactionProfile,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    pub(crate) fn gpu_job_start_compute(
        job: GpuCompactionJob,
        selections: *const GpuRowGroupRange,
        num_selections: usize,
        segment_index: usize,
        out_handle: *mut GpuComputeHandle,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    pub(crate) fn gpu_job_wait_compute(
        handle: GpuComputeHandle,
        result: *mut GpuCompactionResult,
        profile: *mut GpuCompactionProfile,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    pub(crate) fn gpu_job_write_outputs_with_tag_inverted(
        job: GpuCompactionJob,
        outputs: *const GpuCompactionOutput,
        num_outputs: usize,
        results: *mut GpuCompactionResult,
        results_len: usize,
        outputs_written: *mut usize,
        profile: *mut GpuCompactionProfile,
        segment_row_count: u32,
        dense_pk_column_ids: *const u32,
        dense_pk_indexed_mask: *const u8,
        dense_pk_num_fields: usize,
        out_tag_result: *mut GpuTagInvertedResult,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    pub(crate) fn gpu_tag_inverted_export_flat(
        result: GpuTagInvertedResult,
        entry_column_ids: *mut *const u32,
        entry_value_offsets: *mut *const u32,
        entry_segment_starts: *mut *const u32,
        entry_segment_counts: *mut *const u32,
        entry_len: *mut usize,
        value_bytes: *mut *const u8,
        value_bytes_len: *mut usize,
        segment_ids: *mut *const u32,
        segment_ids_len: *mut usize,
        null_column_ids: *mut *const u32,
        null_segment_ids: *mut *const u32,
        null_len: *mut usize,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    pub(crate) fn gpu_tag_inverted_destroy(result: GpuTagInvertedResult) -> c_int;

    pub(crate) fn gpu_job_export_to_ipc_buffer(
        job: GpuCompactionJob,
        out_data: *mut *const u8,
        out_size: *mut usize,
        out_handle: *mut *mut c_void,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    pub(crate) fn gpu_job_ipc_buffer_destroy(handle: *mut c_void);

    pub(crate) fn gpu_job_destroy(job: GpuCompactionJob);
}
