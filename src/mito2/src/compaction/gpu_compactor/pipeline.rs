//! Bounded Read/Compute/Write partition execution pipeline.

use std::ffi::{CStr, CString};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;

use common_error::status_code::StatusCode;
use store_api::storage::FileId;

use crate::compaction::gpu_compactor::ffi::*;
use crate::compaction::gpu_compactor::job_executor::GpuTagInvertedFlat;
use crate::compaction::gpu_compactor::{GPU_ERR_BUF_LEN, GpuCompactor, partition};

/// Allocation telemetry travels with the error instead of through log parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PartitionAllocationFailure {
    pub(super) ordinal: usize,
    pub(super) current_bytes: u64,
    pub(super) requested_bytes: u64,
    pub(super) index_phase: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PartitionReadAllocationFailure {
    pub(super) ordinal: usize,
    pub(super) requested_bytes: u64,
}

#[derive(Debug)]
pub(super) struct PartitionExecutionError {
    message: String,
    pub(super) status: StatusCode,
    pub(super) allocation: Option<PartitionAllocationFailure>,
    pub(super) read_allocation: Option<PartitionReadAllocationFailure>,
    pub(super) next_reserved_bytes: u64,
}

impl PartitionExecutionError {
    pub(super) fn unsupported(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            status: StatusCode::Unsupported,
            allocation: None,
            read_allocation: None,
            next_reserved_bytes: 0,
        }
    }

    pub(super) fn planner(error: partition::PartitionPlannerError) -> Self {
        use partition::PartitionPlannerError::*;
        let status = match &error {
            ZeroMemoryBudget
            | InvalidRowGroupSize { .. }
            | MissingFileMetadata { .. }
            | MissingPkStatistics { .. }
            | InvalidPkRange { .. }
            | InvalidSourceOrder { .. } => StatusCode::InvalidArguments,
            _ => StatusCode::Internal,
        };
        Self {
            message: error.to_string(),
            status,
            allocation: None,
            read_allocation: None,
            next_reserved_bytes: 0,
        }
    }

    fn compute(ordinal: usize, message: String, profile: &GpuCompactionProfile) -> Self {
        let lower = message.to_ascii_lowercase();
        let cuda_oom = lower.contains("cudaerrormemoryallocation")
            || (lower.contains("cuda")
                && (lower.contains("out of memory") || lower.contains("out_of_memory")));
        let allocation = (cuda_oom && profile.failed_allocation_bytes > 0).then_some(
            PartitionAllocationFailure {
                ordinal,
                current_bytes: profile.failed_current_memory_bytes,
                requested_bytes: profile.failed_allocation_bytes,
                index_phase: profile.failure_phase == 1,
            },
        );
        Self {
            message: format!("partition {ordinal} compute failed: {message}"),
            status: StatusCode::Internal,
            allocation,
            read_allocation: None,
            next_reserved_bytes: 0,
        }
    }

    fn read(ordinal: usize, message: String, profile: &GpuCompactionProfile) -> Self {
        let read_allocation = (profile.failure_phase == 2 && profile.failed_allocation_bytes > 0)
            .then_some(PartitionReadAllocationFailure {
                ordinal,
                requested_bytes: profile.failed_allocation_bytes,
            });
        Self {
            message: format!("partition {ordinal} read failed: {message}"),
            status: StatusCode::Internal,
            allocation: None,
            read_allocation,
            next_reserved_bytes: 0,
        }
    }
}

impl From<String> for PartitionExecutionError {
    fn from(message: String) -> Self {
        Self {
            message,
            status: StatusCode::Internal,
            allocation: None,
            read_allocation: None,
            next_reserved_bytes: 0,
        }
    }
}

impl std::error::Error for PartitionExecutionError {}

impl std::fmt::Display for PartitionExecutionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)?;
        if let Some(failure) = self.allocation {
            write!(
                formatter,
                "; failed_current_memory_bytes={}; failed_allocation_bytes={}; failure_phase={}",
                failure.current_bytes,
                failure.requested_bytes,
                u8::from(failure.index_phase)
            )?;
        }
        if let Some(failure) = self.read_allocation {
            write!(
                formatter,
                "; read_failed_allocation_bytes={}",
                failure.requested_bytes
            )?;
        }
        Ok(())
    }
}

pub(super) struct PartitionIndexOutput {
    pub(super) file_size: u64,
    pub(super) available_index_mask: u32,
    pub(super) gpu_host_build_and_write_ms: f64,
    pub(super) cpu_build_from_sst_ms: f64,
}

pub(super) type PartitionIndexBuilder<'a> = dyn Fn(
        &PartitionExecutionTask,
        &GpuCompactionResult,
        Option<GpuTagInvertedFlat>,
    ) -> std::result::Result<PartitionIndexOutput, String>
    + Sync
    + 'a;

pub(super) struct GpuGdsContext {
    handle: GpuGdsContextHandle,
}

impl GpuGdsContext {
    pub(super) fn create(
        inputs: &[GpuCompactionInput],
        read_slot_capacity: u64,
        write_slot_capacity: u64,
        options: &GpuCompactionOptions,
    ) -> std::result::Result<Self, String> {
        let mut handle = GpuGdsContextHandle(std::ptr::null_mut());
        let mut err_buf = vec![0_i8; GPU_ERR_BUF_LEN];
        let status = unsafe {
            gpu_gds_context_create(
                inputs.as_ptr(),
                inputs.len(),
                read_slot_capacity,
                write_slot_capacity,
                options,
                &mut handle,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if status != 0 {
            return Err(unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                .to_string_lossy()
                .to_string());
        }
        Ok(Self { handle })
    }
}

impl Drop for GpuGdsContext {
    fn drop(&mut self) {
        if !self.handle.0.is_null() {
            unsafe { gpu_gds_context_destroy(self.handle) };
        }
    }
}

struct PartitionReadStage {
    handle: GpuPartitionReadHandle,
    profile: GpuCompactionProfile,
}

unsafe impl Send for PartitionReadStage {}

impl Drop for PartitionReadStage {
    fn drop(&mut self) {
        if !self.handle.0.is_null() {
            unsafe { gpu_partition_read_destroy(self.handle) };
        }
    }
}

fn execute_partition_read(
    ordinal: usize,
    context: &GpuGdsContext,
    options: &GpuCompactionOptions,
    selections: &[GpuRowGroupRange],
    byte_ranges: &[GpuInputByteRange],
    planned: &partition::CompactionPartition,
) -> std::result::Result<PartitionReadStage, PartitionExecutionError> {
    let start = planned
        .key_range
        .start
        .as_ref()
        .map(|boundary| boundary.pk.as_slice());
    let end = planned
        .key_range
        .end
        .as_ref()
        .map(|boundary| boundary.pk.as_slice());
    let filter_pk = planned.partition_level == partition::PartitionLevel::Page;
    let key_range = GpuPartitionKeyRange {
        merge_free: u8::from(planned.merge_mode == partition::MergeMode::MergeFree),
        has_start: u8::from(filter_pk && start.is_some()),
        start_ptr: start.map_or(std::ptr::null(), <[u8]>::as_ptr),
        start_len: start.map_or(0, <[u8]>::len),
        has_end: u8::from(filter_pk && end.is_some()),
        end_ptr: end.map_or(std::ptr::null(), <[u8]>::as_ptr),
        end_len: end.map_or(0, <[u8]>::len),
    };
    let mut handle = GpuPartitionReadHandle(std::ptr::null_mut());
    let mut profile = GpuCompactionProfile::default();
    let mut err_buf = vec![0_i8; GPU_ERR_BUF_LEN];
    let status = unsafe {
        gpu_partition_read(
            context.handle,
            selections.as_ptr(),
            selections.len(),
            byte_ranges.as_ptr(),
            byte_ranges.len(),
            &key_range,
            options,
            &mut handle,
            &mut profile,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    if status != 0 {
        if !handle.0.is_null() {
            unsafe { gpu_partition_read_destroy(handle) };
        }
        return Err(PartitionExecutionError::read(
            ordinal,
            unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                .to_string_lossy()
                .to_string(),
            &profile,
        ));
    }
    Ok(PartitionReadStage { handle, profile })
}

struct PartitionComputeStage {
    handle: GpuPartitionResultHandle,
    read_profile: GpuCompactionProfile,
    compute_profile: GpuCompactionProfile,
}

unsafe impl Send for PartitionComputeStage {}

struct PartitionWriteStage {
    result: GpuCompactionResult,
    read_profile: GpuCompactionProfile,
    compute_profile: GpuCompactionProfile,
    write_profile: GpuCompactionProfile,
    outputs_written: usize,
    index_export_ms: f64,
    index_gpu_host_build_and_write_ms: f64,
    index_cpu_build_from_sst_ms: f64,
    index_export_bytes: u64,
    index_value_entry_count: Option<u64>,
    index_key_segment_pair_count: Option<u64>,
}

impl PartitionWriteStage {
    fn into_execution_result(
        self,
        ordinal: usize,
        next_prefetch_bytes: u64,
        read_interval: StageInterval,
        compute_interval: StageInterval,
        write_interval: StageInterval,
    ) -> PartitionExecutionResult {
        PartitionExecutionResult {
            ordinal,
            result: self.result,
            next_prefetch_bytes,
            next_read_completed: false,
            read_profile: self.read_profile,
            compute_profile: self.compute_profile,
            write_profile: self.write_profile,
            index_export_ms: self.index_export_ms,
            index_gpu_host_build_and_write_ms: self.index_gpu_host_build_and_write_ms,
            index_cpu_build_from_sst_ms: self.index_cpu_build_from_sst_ms,
            index_export_bytes: self.index_export_bytes,
            index_value_entry_count: self.index_value_entry_count,
            index_key_segment_pair_count: self.index_key_segment_pair_count,
            read_interval,
            compute_interval,
            write_interval,
            outputs_written: self.outputs_written,
        }
    }
}

impl Drop for PartitionComputeStage {
    fn drop(&mut self) {
        if !self.handle.0.is_null() {
            unsafe { gpu_partition_result_destroy(self.handle) };
        }
    }
}

fn execute_partition_compute(
    mut read: PartitionReadStage,
    task: &PartitionExecutionTask,
    options: &GpuCompactionOptions,
) -> std::result::Result<PartitionComputeStage, PartitionExecutionError> {
    let mut result_handle = GpuPartitionResultHandle(std::ptr::null_mut());
    let mut compute_profile = GpuCompactionProfile::default();
    let mut err_buf = vec![0_i8; GPU_ERR_BUF_LEN];
    let output = task.ffi_output();
    let read_handle = read.handle;
    read.handle = GpuPartitionReadHandle(std::ptr::null_mut());
    let compute_status = unsafe {
        gpu_partition_compute(
            read_handle,
            &output,
            options,
            &mut result_handle,
            &mut compute_profile,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    if compute_status != 0 {
        if !result_handle.0.is_null() {
            unsafe { gpu_partition_result_destroy(result_handle) };
        }
        let message = unsafe { CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy();
        return Err(PartitionExecutionError::compute(
            task.ordinal,
            message.into_owned(),
            &compute_profile,
        ));
    }
    debug_assert_eq!(
        compute_profile.execution_path == 1,
        task.planned.merge_mode == partition::MergeMode::MergeFree,
    );
    Ok(PartitionComputeStage {
        handle: result_handle,
        read_profile: read.profile,
        compute_profile,
    })
}

fn execute_partition_write(
    computed: PartitionComputeStage,
    options: &GpuCompactionOptions,
    task: &PartitionExecutionTask,
    index_builder: Option<&PartitionIndexBuilder<'_>>,
) -> std::result::Result<PartitionWriteStage, String> {
    let mut result = GpuCompactionResult {
        parquet_file_size: 0,
        index_file_size: 0,
        num_rows: 0,
        num_row_groups: 0,
        num_series: 0,
        min_ts: 0,
        max_ts: 0,
        ts_unit: 0,
        available_index_mask: 0,
    };
    let mut err_buf = vec![0_i8; GPU_ERR_BUF_LEN];
    let snapshot_status = unsafe {
        gpu_partition_result_snapshot(
            computed.handle,
            &mut result,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    if snapshot_status != 0 {
        return Err(unsafe { CStr::from_ptr(err_buf.as_ptr()) }
            .to_string_lossy()
            .to_string());
    }

    let mut index_export_ms = 0.0;
    let mut index_export_bytes = 0_u64;
    let mut index_value_entry_count = None;
    let mut index_key_segment_pair_count = None;
    let index_output = if let Some(index_builder) = index_builder
        && result.num_rows > 0
        && options.tag_index_mode != 0
    {
        let export_start = Instant::now();
        let mut tag_result = GpuTagInvertedResult(std::ptr::null_mut());
        err_buf.fill(0);
        let take_status = unsafe {
            gpu_partition_take_tag_inverted(
                computed.handle,
                &mut tag_result,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if take_status != 0 {
            return Err(unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                .to_string_lossy()
                .to_string());
        }
        if tag_result.0.is_null() {
            return Err("GPU tag index result is missing".to_string());
        }
        let flat_result = unsafe { GpuCompactor::export_tag_inverted_grouped(tag_result) };
        unsafe { gpu_tag_inverted_destroy(tag_result) };
        let flat = flat_result.map_err(|error| error.to_string())?;
        index_export_ms = export_start.elapsed().as_secs_f64() * 1000.0;
        let exported_bytes = std::mem::size_of_val(flat.entry_column_ids.as_slice())
            + std::mem::size_of_val(flat.entry_value_offsets.as_slice())
            + std::mem::size_of_val(flat.entry_segment_starts.as_slice())
            + std::mem::size_of_val(flat.entry_segment_counts.as_slice())
            + flat.value_bytes.len()
            + std::mem::size_of_val(flat.segment_ids.as_slice())
            + std::mem::size_of_val(flat.null_column_ids.as_slice())
            + std::mem::size_of_val(flat.null_segment_ids.as_slice());
        index_export_bytes = u64::try_from(exported_bytes).unwrap_or(u64::MAX);
        index_value_entry_count =
            Some(u64::try_from(flat.entry_column_ids.len()).unwrap_or(u64::MAX));
        index_key_segment_pair_count =
            Some(u64::try_from(flat.segment_ids.len()).unwrap_or(u64::MAX));
        Some(index_builder(task, &result, Some(flat))?)
    } else {
        None
    };

    let mut write_profile = GpuCompactionProfile::default();
    let mut outputs_written = 0usize;
    err_buf.fill(0);
    let write_status = unsafe {
        gpu_partition_write(
            computed.handle,
            options,
            &mut result,
            &mut write_profile,
            &mut outputs_written,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    if write_status != 0 {
        return Err(unsafe { CStr::from_ptr(err_buf.as_ptr()) }
            .to_string_lossy()
            .to_string());
    }
    let (index_gpu_host_build_and_write_ms, index_cpu_build_from_sst_ms) =
        if let Some(index_output) = index_output {
            result.index_file_size = index_output.file_size;
            result.available_index_mask = index_output.available_index_mask;
            (
                index_output.gpu_host_build_and_write_ms,
                index_output.cpu_build_from_sst_ms,
            )
        } else {
            (0.0, 0.0)
        };
    Ok(PartitionWriteStage {
        result,
        read_profile: computed.read_profile,
        compute_profile: computed.compute_profile,
        write_profile,
        outputs_written,
        index_export_ms,
        index_gpu_host_build_and_write_ms,
        index_cpu_build_from_sst_ms,
        index_export_bytes,
        index_value_entry_count,
        index_key_segment_pair_count,
    })
}

fn build_cpu_index_after_write(
    written: &mut PartitionWriteStage,
    task: &PartitionExecutionTask,
    index_builder: Option<&PartitionIndexBuilder<'_>>,
) -> std::result::Result<(), String> {
    let Some(index_builder) = index_builder else {
        return Ok(());
    };
    if written.outputs_written == 0 || written.result.num_rows == 0 {
        return Ok(());
    }
    let output = index_builder(task, &written.result, None)?;
    if output.available_index_mask == 0 || output.file_size == 0 {
        return Err("CPU index builder returned no usable index".to_string());
    }
    written.result.index_file_size = output.file_size;
    written.result.available_index_mask = output.available_index_mask;
    written.index_cpu_build_from_sst_ms = output.cpu_build_from_sst_ms;
    written.index_value_entry_count = None;
    written.index_key_segment_pair_count = None;
    Ok(())
}

pub(super) struct PartitionExecutionTask {
    pub(super) prefetch: bool,
    pub(super) ordinal: usize,
    pub(super) read_reservation_count: u64,
    pub(super) planned: partition::CompactionPartition,
    pub(super) checkpoint: partition::PlannerCheckpoint,
    pub(super) end_checkpoint: partition::PlannerCheckpoint,
    pub(super) memory_model: super::memory_model::MemoryModelSnapshot,
    pub(super) model_version: u64,
    pub(super) selections: Vec<GpuRowGroupRange>,
    pub(super) byte_ranges: Vec<GpuInputByteRange>,
    pub(super) output_file_id: FileId,
    pub(super) object_path: String,
    pub(super) local_path: String,
    pub(super) temporary_path: String,
    pub(super) index_local_path: String,
    pub(super) output_path: CString,
}

impl PartitionExecutionTask {
    pub(super) fn prefetch_bytes(&self) -> u64 {
        if !self.prefetch {
            return 0;
        }
        self.byte_ranges
            .iter()
            .filter(|range| range.host_memory == 0)
            .fold(0_u64, |total, range| total.saturating_add(range.length))
    }

    pub(super) fn remove_outputs(&self) {
        for path in [
            &self.temporary_path,
            &self.local_path,
            &self.index_local_path,
        ] {
            let _ = std::fs::remove_file(path);
        }
    }

    fn ffi_output(&self) -> GpuCompactionOutput {
        GpuCompactionOutput {
            parquet_path_ptr: self.output_path.as_ptr(),
            parquet_path_len: self.temporary_path.len(),
            index_path_ptr: std::ptr::null(),
            index_path_len: 0,
        }
    }
}

pub(super) struct PartitionExecutionResult {
    pub(super) ordinal: usize,
    pub(super) result: GpuCompactionResult,
    pub(super) next_prefetch_bytes: u64,
    pub(super) next_read_completed: bool,
    pub(super) read_profile: GpuCompactionProfile,
    pub(super) compute_profile: GpuCompactionProfile,
    pub(super) write_profile: GpuCompactionProfile,
    pub(super) index_export_ms: f64,
    pub(super) index_gpu_host_build_and_write_ms: f64,
    pub(super) index_cpu_build_from_sst_ms: f64,
    pub(super) index_export_bytes: u64,
    pub(super) index_value_entry_count: Option<u64>,
    pub(super) index_key_segment_pair_count: Option<u64>,
    pub(super) read_interval: StageInterval,
    pub(super) compute_interval: StageInterval,
    pub(super) write_interval: StageInterval,
    pub(super) outputs_written: usize,
}

#[derive(Clone, Copy)]
pub(super) struct StageInterval {
    pub(super) start_us: u64,
    pub(super) end_us: u64,
    pub(super) queue_wait_us: u64,
}

pub(super) fn elapsed_us(start: &Instant) -> u64 {
    u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX)
}

fn finish_partition_output(
    task: &PartitionExecutionTask,
    outputs_written: usize,
) -> std::result::Result<(), String> {
    if outputs_written == 0 {
        std::fs::remove_file(&task.temporary_path)
            .or_else(|error| {
                if error.kind() == std::io::ErrorKind::NotFound {
                    Ok(())
                } else {
                    Err(error)
                }
            })
            .map_err(|error| error.to_string())?;
    } else {
        std::fs::rename(&task.temporary_path, &task.local_path)
            .map_err(|error| error.to_string())?;
    }
    Ok(())
}

pub(super) type PartitionTaskSource<'a> =
    dyn Fn() -> Result<Option<Arc<PartitionExecutionTask>>, PartitionExecutionError> + Sync + 'a;
pub(super) type PartitionObserver<'a> =
    dyn Fn(&PartitionExecutionTask, &GpuCompactionProfile) -> u64 + Sync + 'a;

#[derive(Default)]
struct WindowState {
    ready: Option<u64>,
    ready_completed: bool,
    stopped: bool,
}

#[derive(Default)]
struct MemoryWindow {
    state: Mutex<WindowState>,
    changed: Condvar,
}

struct WindowFailureGuard<'a> {
    window: &'a MemoryWindow,
    completed: bool,
}

impl Drop for WindowFailureGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            self.window.stop();
        }
    }
}

impl MemoryWindow {
    fn stop(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.stopped = true;
        self.changed.notify_all();
    }

    fn reserve_read(&self, bytes: u64, budget: u64) -> Result<(), PartitionExecutionError> {
        if bytes > budget {
            return Err(PartitionExecutionError::unsupported(
                "partition prefetch exceeds execution budget",
            ));
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if state.stopped {
                return Err("partition pipeline stopped".to_string().into());
            }
            // Planning already reserves input memory. A Compute prediction must
            // not delay the next planned Read; only the bounded slot can block.
            if state.ready.is_none() {
                state.ready = Some(bytes);
                state.ready_completed = false;
                return Ok(());
            }
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    fn begin_compute(
        &self,
        task: &PartitionExecutionTask,
        budget: u64,
    ) -> Result<(), PartitionExecutionError> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let read = state
            .ready
            .take()
            .expect("read reservation must precede compute");
        let compute = task.planned.safe_memory_bytes;
        if compute.saturating_add(read) > budget {
            state.stopped = true;
            self.changed.notify_all();
            return Err(PartitionExecutionError::unsupported(format!(
                "partition {} planned reservation exceeds execution budget: compute={compute}, read={read}, budget={budget}",
                task.ordinal
            )));
        }
        self.changed.notify_all();
        Ok(())
    }

    fn finish_read(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.ready_completed = true;
    }

    fn finish_compute(&self) -> (u64, bool) {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let next_read = state.ready.unwrap_or_default();
        let completed = state.ready.is_some() && state.ready_completed;
        self.changed.notify_all();
        (next_read, completed)
    }
}

/// Completed outputs survive a later stage failure. All workers and native
/// handles are drained before returning, so the caller can safely rewind Read.
pub(super) struct PartitionExecutionBatch {
    pub(super) results: Vec<PartitionExecutionResult>,
    pub(super) error: Option<PartitionExecutionError>,
    pub(super) elapsed_us: u64,
}

struct StagedPartition<T> {
    task: Arc<PartitionExecutionTask>,
    output: T,
    read_interval: StageInterval,
    compute_interval: StageInterval,
    write_interval: StageInterval,
}

/// Runs bounded stages and retains the completed prefix when a worker fails.
fn execute_pipeline_stages<R: Send, C: Send, W: Send>(
    source: &PartitionTaskSource<'_>,
    read_stage: impl Fn(&PartitionExecutionTask) -> Result<R, PartitionExecutionError> + Send,
    compute_stage: impl Fn(R, &PartitionExecutionTask) -> Result<C, PartitionExecutionError> + Send,
    write_stage: impl Fn(C, &PartitionExecutionTask) -> Result<W, PartitionExecutionError> + Send,
    start: &Instant,
) -> (Vec<StagedPartition<W>>, Option<PartitionExecutionError>) {
    let stopped = AtomicBool::new(false);
    thread::scope(|scope| {
        // Rendezvous channels keep at most one partition resident in each stage.
        let (read_sender, read_receiver) = sync_channel(0);
        let (compute_sender, compute_receiver) = sync_channel(0);
        let stopped = &stopped;
        let reader = scope.spawn(move || -> Result<(), PartitionExecutionError> {
            while !stopped.load(Ordering::Acquire) {
                let Some(task) = source()? else {
                    break;
                };
                if stopped.load(Ordering::Acquire) {
                    break;
                }
                let start_us = elapsed_us(start);
                let read = read_stage(&task)?;
                let interval = StageInterval {
                    start_us,
                    end_us: elapsed_us(start),
                    queue_wait_us: 0,
                };
                read_sender
                    .send((task, read, interval))
                    .map_err(|_| "partition compute stage stopped".to_string())?;
            }
            Ok(())
        });
        let compute = scope.spawn(move || -> Result<(), PartitionExecutionError> {
            while let Ok((task, read, read_interval)) = read_receiver.recv() {
                let start_us = elapsed_us(start);
                let computed = match compute_stage(read, &task) {
                    Ok(computed) => computed,
                    Err(error) => {
                        stopped.store(true, Ordering::Release);
                        return Err(error);
                    }
                };
                let interval = StageInterval {
                    start_us,
                    end_us: elapsed_us(start),
                    queue_wait_us: start_us.saturating_sub(read_interval.end_us),
                };
                compute_sender
                    .send((task, computed, read_interval, interval))
                    .map_err(|_| "partition write stage stopped".to_string())?;
            }
            Ok(())
        });
        let writer = scope.spawn(move || {
            let mut results = Vec::new();
            while let Ok((task, computed, read_interval, compute_interval)) =
                compute_receiver.recv()
            {
                let start_us = elapsed_us(start);
                let output = match write_stage(computed, &task) {
                    Ok(written) => written,
                    Err(error) => {
                        stopped.store(true, Ordering::Release);
                        return (results, Some(error));
                    }
                };
                let write_interval = StageInterval {
                    start_us,
                    end_us: elapsed_us(start),
                    queue_wait_us: start_us.saturating_sub(compute_interval.end_us),
                };
                results.push(StagedPartition {
                    task,
                    output,
                    read_interval,
                    compute_interval,
                    write_interval,
                });
            }
            (results, None)
        });
        // Join every worker, including on error, before destroying the GDS pools.
        let writer_result = writer.join();
        let compute_result = compute.join();
        let reader_result = reader.join();
        let (results, writer_error) = writer_result.unwrap_or_else(|_| {
            (
                Vec::new(),
                Some("partition write worker panicked".to_string().into()),
            )
        });
        let compute_error = compute_result
            .unwrap_or_else(|_| Err("partition compute worker panicked".to_string().into()))
            .err();
        let reader_error = reader_result
            .unwrap_or_else(|_| Err("partition read worker panicked".to_string().into()))
            .err();
        (results, writer_error.or(compute_error).or(reader_error))
    })
}

pub(super) fn execute_partitions_pipeline(
    source: &PartitionTaskSource<'_>,
    context: GpuGdsContext,
    options: &GpuCompactionOptions,
    index_builder: Option<&PartitionIndexBuilder<'_>>,
    observer: &PartitionObserver<'_>,
    execution_budget: u64,
    start: &Instant,
) -> PartitionExecutionBatch {
    let window = MemoryWindow::default();
    let (written, error) = execute_pipeline_stages(
        source,
        |task| {
            let mut guard = WindowFailureGuard {
                window: &window,
                completed: false,
            };
            window.reserve_read(task.prefetch_bytes(), execution_budget)?;
            let result = execute_partition_read(
                task.ordinal,
                &context,
                options,
                &task.selections,
                &task.byte_ranges,
                &task.planned,
            );
            if result.is_err() {
                window.stop();
            } else {
                window.finish_read();
                guard.completed = true;
            }
            result
        },
        |read, task| {
            let mut guard = WindowFailureGuard {
                window: &window,
                completed: false,
            };
            window.begin_compute(task, execution_budget)?;
            let computed = match execute_partition_compute(read, task, options) {
                Ok(computed) => computed,
                Err(mut error) => {
                    error.next_reserved_bytes = window
                        .state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .ready
                        .unwrap_or_default();
                    window.stop();
                    return Err(error);
                }
            };
            observer(task, &computed.compute_profile);
            let next_read = window.finish_compute();
            guard.completed = true;
            Ok((computed, next_read))
        },
        |(computed, next_read), task| {
            let mut guard = WindowFailureGuard {
                window: &window,
                completed: false,
            };
            let written = execute_partition_write(computed, options, task, index_builder)
                .and_then(|mut written| {
                    finish_partition_output(task, written.outputs_written)?;
                    if options.tag_index_mode == 0 {
                        build_cpu_index_after_write(&mut written, task, index_builder)?;
                    }
                    Ok(written)
                })
                .map_err(|message| format!("partition {} write failed: {message}", task.ordinal));
            let written = match written {
                Ok(written) => written,
                Err(error) => {
                    window.stop();
                    return Err(error.into());
                }
            };
            guard.completed = true;
            Ok((written, next_read))
        },
        start,
    );
    let results = written
        .into_iter()
        .map(|staged| {
            let (written, (next_prefetch_bytes, next_read_completed)) = staged.output;
            let mut result = written.into_execution_result(
                staged.task.ordinal,
                next_prefetch_bytes,
                staged.read_interval,
                staged.compute_interval,
                staged.write_interval,
            );
            result.next_read_completed = next_read_completed;
            result
        })
        .collect();
    PartitionExecutionBatch {
        results,
        error,
        elapsed_us: elapsed_us(start),
    }
}

pub(super) fn execute_partitions_sequential(
    source: &PartitionTaskSource<'_>,
    context: &GpuGdsContext,
    options: &GpuCompactionOptions,
    index_builder: Option<&PartitionIndexBuilder<'_>>,
    observer: &PartitionObserver<'_>,
    execution_budget: u64,
    start: &Instant,
) -> PartitionExecutionBatch {
    let mut results = Vec::new();
    let execution = (|| -> Result<(), PartitionExecutionError> {
        while let Some(task) = source()? {
            let read_start_us = elapsed_us(start);
            let read = execute_partition_read(
                task.ordinal,
                context,
                options,
                &task.selections,
                &task.byte_ranges,
                &task.planned,
            )?;
            let read_interval = StageInterval {
                start_us: read_start_us,
                end_us: elapsed_us(start),
                queue_wait_us: 0,
            };
            let compute_start_us = elapsed_us(start);
            let safe = task.planned.safe_memory_bytes;
            if safe.saturating_add(task.prefetch_bytes()) > execution_budget {
                return Err(PartitionExecutionError::unsupported(format!(
                    "partition {} planned reservation exceeds execution budget",
                    task.ordinal
                )));
            }
            let computed = execute_partition_compute(read, &task, options)?;
            let next_prefetch_bytes = observer(&task, &computed.compute_profile);
            let compute_interval = StageInterval {
                start_us: compute_start_us,
                end_us: elapsed_us(start),
                queue_wait_us: 0,
            };
            let write_start_us = elapsed_us(start);
            let mut written = execute_partition_write(computed, options, &task, index_builder)
                .map_err(|message| format!("partition {} write failed: {message}", task.ordinal))?;
            finish_partition_output(&task, written.outputs_written)?;
            if options.tag_index_mode == 0 {
                build_cpu_index_after_write(&mut written, &task, index_builder).map_err(
                    |message| format!("partition {} index failed: {message}", task.ordinal),
                )?;
            }
            let write_interval = StageInterval {
                start_us: write_start_us,
                end_us: elapsed_us(start),
                queue_wait_us: 0,
            };
            results.push(written.into_execution_result(
                task.ordinal,
                next_prefetch_bytes,
                read_interval,
                compute_interval,
                write_interval,
            ));
        }
        Ok(())
    })();
    PartitionExecutionBatch {
        results,
        error: execution.err(),
        elapsed_us: elapsed_us(start),
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;
    use crate::compaction::gpu_compactor::memory_model::MemoryModelState;

    #[test]
    fn retries_only_explicit_cuda_oom() {
        let mut profile = GpuCompactionProfile::default();
        profile.failed_allocation_bytes = 64;
        assert!(
            PartitionExecutionError::compute(
                0,
                "cudaErrorMemoryAllocation out of memory".to_string(),
                &profile
            )
            .allocation
            .is_some()
        );
        assert!(
            PartitionExecutionError::compute(
                0,
                "upstream device allocation failed for another reason".to_string(),
                &profile
            )
            .allocation
            .is_none()
        );
    }

    #[test]
    fn planned_compute_reservation_admits_prefetch_after_model_update() {
        let directory = common_test_util::temp_dir::create_temp_dir("gpu-window-snapshot");
        let mut task = partition_task(0, directory.path());
        task.planned.safe_memory_bytes = 6;
        let window = MemoryWindow::default();
        window.reserve_read(3, 10).unwrap();
        // A later online estimate of 8 bytes must not replace this task's
        // planned 6-byte reservation after its 3-byte Read has been admitted.
        window.begin_compute(&task, 10).unwrap();
        window.finish_read();
        window.reserve_read(3, 10).unwrap();
        window.finish_read();
        let (next_read, next_completed) = window.finish_compute();
        assert_eq!(next_read, 3);
        assert!(next_completed);
    }

    pub(in crate::compaction::gpu_compactor) fn partition_task(
        ordinal: usize,
        directory: &std::path::Path,
    ) -> PartitionExecutionTask {
        use common_time::Timestamp;

        let key = vec![b'a' + ordinal as u8];
        let memory_model = MemoryModelState::default().snapshot(4, 24, None);
        let planned = partition::whole_input_partition(
            vec![partition::RowGroupMetadata {
                file_idx: ordinal,
                row_group_start: 0,
                row_group_count: 1,
                num_rows: 1,
                parquet_uncompressed_size: 10,
                row_offset: 0,
                sort_key_range: partition::SortKeyRange {
                    pk_range: Some((key.clone(), key)),
                    time_range: (Timestamp::new_millisecond(0), Timestamp::new_millisecond(1)),
                    seq_range: None,
                },
                has_override_sequence: false,
                override_sequence: 0,
            }],
            memory_model,
        )
        .unwrap()
        .pop()
        .unwrap();
        let local_path = directory
            .join(format!("{ordinal}.parquet"))
            .to_string_lossy()
            .into_owned();
        let temporary_path = format!("{local_path}.tmp");
        PartitionExecutionTask {
            prefetch: true,
            ordinal,
            read_reservation_count: 2,
            planned,
            checkpoint: partition::PlannerCheckpoint::default(),
            end_checkpoint: partition::PlannerCheckpoint::default(),
            memory_model,
            model_version: 0,
            selections: Vec::new(),
            byte_ranges: Vec::new(),
            output_file_id: FileId::random(),
            object_path: local_path.clone(),
            index_local_path: format!("{local_path}.puffin"),
            local_path,
            output_path: CString::new(temporary_path.clone()).unwrap(),
            temporary_path,
        }
    }

    #[test]
    fn pipeline_drains_completed_outputs_and_releases_prefetch_after_compute_failure() {
        let directory = common_test_util::temp_dir::create_temp_dir("gpu-pipeline-drain");
        let tasks = (0..6)
            .map(|ordinal| Arc::new(partition_task(ordinal, directory.path())))
            .collect::<Vec<_>>();
        let next = AtomicUsize::new(0);
        let source = || Ok(tasks.get(next.fetch_add(1, Ordering::Relaxed)).cloned());
        let resident_reads = AtomicUsize::new(0);
        struct ReadGuard<'a>(&'a AtomicUsize);
        impl Drop for ReadGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Relaxed);
            }
        }
        let (results, error) = execute_pipeline_stages(
            &source,
            |_| {
                resident_reads.fetch_add(1, Ordering::Relaxed);
                Ok(ReadGuard(&resident_reads))
            },
            |read, task| {
                drop(read);
                if task.ordinal == 2 {
                    Err(PartitionExecutionError::compute(
                        task.ordinal,
                        "cudaErrorMemoryAllocation out of memory".to_string(),
                        &GpuCompactionProfile {
                            failed_current_memory_bytes: 200,
                            failed_allocation_bytes: 100,
                            failure_phase: 1,
                            ..Default::default()
                        },
                    ))
                } else {
                    Ok(())
                }
            },
            |(), task| {
                std::fs::write(&task.local_path, b"completed")
                    .map_err(|error| error.to_string().into())
            },
            &Instant::now(),
        );
        let error = error.unwrap();
        assert_eq!(error.status, StatusCode::Internal);
        assert_eq!(
            error.allocation,
            Some(PartitionAllocationFailure {
                ordinal: 2,
                current_bytes: 200,
                requested_bytes: 100,
                index_phase: true,
            })
        );
        assert_eq!(
            results
                .iter()
                .map(|result| result.task.ordinal)
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert_eq!(resident_reads.load(Ordering::Relaxed), 0);
        assert!(std::path::Path::new(&tasks[0].local_path).exists());
        assert!(std::path::Path::new(&tasks[1].local_path).exists());
        assert!(!std::path::Path::new(&tasks[2].local_path).exists());
        assert!(next.load(Ordering::Relaxed) <= 4);
    }
}
