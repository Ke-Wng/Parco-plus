//! Memory-aware GDS partition planning and execution.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::compaction::gpu_compactor::job_executor::GpuTagInvertedFlat;
use crate::compaction::gpu_compactor::*;

const GDS_WRITE_SLAB_BYTES: u64 = 4 * 1024 * 1024;
const MAX_COMPUTE_OOM_RETRIES: u8 = 3;

fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        encoded.push(HEX[(byte >> 4) as usize] as char);
        encoded.push(HEX[(byte & 0x0f) as usize] as char);
    }
    encoded
}

fn pipeline_memory_peak(
    compute_peak_bytes: u64,
    current_prefetch_bytes: u64,
    next_prefetch_bytes: u64,
) -> u64 {
    compute_peak_bytes
        .saturating_add(current_prefetch_bytes)
        .saturating_add(next_prefetch_bytes)
}

fn partition_read_reservation_count(execution_mode: GpuExecutionMode, is_last: bool) -> u64 {
    if execution_mode == GpuExecutionMode::Sequential || is_last {
        1
    } else {
        2
    }
}

fn allocation_lambda_lower_bound_ppm(actual_bytes: u64, nominal_bytes: u64) -> Option<u64> {
    if actual_bytes == 0 || nominal_bytes == 0 {
        return None;
    }
    let numerator = u128::from(actual_bytes) * u128::from(memory_model::RATIO_SCALE);
    let denominator = u128::from(nominal_bytes);
    Some(
        u64::try_from(numerator.div_ceil(denominator))
            .unwrap_or(u64::MAX)
            .max(1),
    )
}

struct PartitionExecutionState {
    cursor: partition::PartitionCursor,

    tasks: Vec<Arc<PartitionExecutionTask>>,
    single_partition: Option<partition::CompactionPartition>,
    last_failure: Option<Arc<PartitionExecutionTask>>,
    last_read_failure: Option<Arc<PartitionExecutionTask>>,
    compute_oom_recovery: Option<ComputeOomRecovery>,
    model_version: u64,
}

struct ComputeOomRecovery {
    checkpoint: partition::PlannerCheckpoint,
    retries: u8,
    max_input_bytes: u64,
}

fn reaches_failed_boundary(
    candidate: &partition::CompactionPartition,
    failure: &partition::CompactionPartition,
) -> bool {
    match (&candidate.key_range.end, &failure.key_range.end) {
        (_, None) => candidate.key_range.end.is_none(),
        (Some(current), Some(previous)) => current >= previous,
        (None, Some(_)) => true,
    }
}

struct CandidateBudgetSearch {
    low: u64,
    high: u64,
    first: bool,
}

impl CandidateBudgetSearch {
    fn new(budget: u64) -> Self {
        Self {
            low: 1,
            high: budget,
            first: true,
        }
    }

    fn next(&mut self) -> Option<u64> {
        if self.low > self.high {
            return None;
        }
        let candidate = if self.first {
            self.high
        } else {
            self.low + (self.high - self.low) / 2
        };
        self.first = false;
        Some(candidate)
    }

    fn too_small(&mut self, budget: u64) {
        if budget == u64::MAX {
            self.high = 0;
        } else {
            self.low = budget + 1;
        }
    }

    fn too_large(&mut self, budget: u64) {
        self.high = budget - 1;
    }
}

impl PartitionExecutionState {
    fn recovery_input_limit(&self, checkpoint: partition::PlannerCheckpoint) -> Option<u64> {
        self.compute_oom_recovery
            .as_ref()
            .filter(|recovery| recovery.checkpoint == checkpoint)
            .map(|recovery| recovery.max_input_bytes)
    }

    fn rewind(&mut self, ordinal: usize) {
        let checkpoint = self.tasks[ordinal].checkpoint;
        cleanup_partition_tasks(&self.tasks[ordinal..]);
        self.tasks.truncate(ordinal);
        self.cursor.restore(checkpoint);
    }

    fn retry_allocation_failure(
        &mut self,
        failure: PartitionAllocationFailure,
        completed: usize,
        model: &mut memory_model::MemoryModelState,
        learn: bool,
    ) -> Option<usize> {
        if failure.ordinal != completed {
            return None;
        }
        let task = Arc::clone(self.tasks.get(failure.ordinal)?);
        let actual_peak_bytes = failure
            .current_bytes
            .saturating_add(failure.requested_bytes);
        if learn && failure.index_phase {
            model.raise_index_from_allocation_failure(memory_model::IndexMemoryObservation {
                nominal_bytes: task.planned.index_nominal_working_set_bytes,
                actual_peak_bytes,
            });
        } else if learn {
            model.raise_from_allocation_failure(memory_model::MemoryObservation {
                mode: task.planned.merge_mode.into(),
                nominal_bytes: task.planned.nominal_working_set_bytes,
                actual_peak_bytes,
            });
        }
        let repeated = self.last_failure.as_ref().is_some_and(|previous| {
            previous.checkpoint == task.checkpoint
                && previous.planned.key_range == task.planned.key_range
                && previous.planned.page_row_slices == task.planned.page_row_slices
        });
        self.last_failure = Some(Arc::clone(&task));
        if repeated {
            return None;
        }
        let retries = self
            .compute_oom_recovery
            .as_ref()
            .filter(|recovery| recovery.checkpoint == task.checkpoint)
            .map_or(0, |recovery| recovery.retries);
        if retries >= MAX_COMPUTE_OOM_RETRIES {
            warn!(
                partition_ordinal = failure.ordinal,
                retries, "GPU compaction exhausted Compute OOM retries"
            );
            return None;
        }
        // Limit only retries at this input start; fixed model coefficients and
        // planning at subsequent checkpoints keep their original behavior.
        let input_bytes = task.planned.estimated_uncompressed_bytes;
        let max_input_bytes = input_bytes - input_bytes.div_ceil(5);
        if max_input_bytes == 0 {
            return None;
        }
        self.compute_oom_recovery = Some(ComputeOomRecovery {
            checkpoint: task.checkpoint,
            retries: retries + 1,
            max_input_bytes,
        });
        warn!(
            partition_ordinal = failure.ordinal,
            retry = retries + 1,
            failed_input_bytes = input_bytes,
            retry_max_input_bytes = max_input_bytes,
            "Reducing input size for Compute OOM recovery"
        );
        self.rewind(failure.ordinal);
        Some(failure.ordinal)
    }

    fn retry_read_failure(
        &mut self,
        failure: super::pipeline::PartitionReadAllocationFailure,
        completed: usize,
    ) -> Option<usize> {
        if failure.ordinal != completed {
            return None;
        }
        let task = self.tasks.get(failure.ordinal)?;
        let repeated = self.last_read_failure.as_ref().is_some_and(|previous| {
            previous.checkpoint == task.checkpoint
                && previous.planned.key_range == task.planned.key_range
                && previous.planned.page_row_slices == task.planned.page_row_slices
        });
        if repeated {
            // A second OOM after the prior pipeline and its read buffers drained
            // excludes this range so the planner must refine it or stop.
            self.last_failure = Some(Arc::clone(task));
            self.last_read_failure = None;
        } else {
            // First retry the identical range after the previous context and its
            // buffers have been dropped. This can clear transient overlap pressure.
            self.last_read_failure = Some(Arc::clone(task));
        }
        self.rewind(failure.ordinal);
        Some(failure.ordinal)
    }
}

fn cleanup_partition_tasks(tasks: &[Arc<PartitionExecutionTask>]) {
    for task in tasks {
        task.remove_outputs();
    }
}

fn failed_partition_attempt(
    task: &PartitionExecutionTask,
    ordinal: usize,
    reason: &'static str,
    elapsed_us: u64,
    next_reserved_bytes: u64,
) -> GpuPartitionFailedAttempt {
    let snapshot = task.memory_model;
    let mode = task.planned.merge_mode.into();
    let index = snapshot
        .index_enabled()
        .then_some(task.planned.index_nominal_working_set_bytes);
    GpuPartitionFailedAttempt {
        reason,
        ordinal,
        elapsed_us,
        checkpoint: format!("{:?}", task.checkpoint),
        planned_key_range: format!("{:?}", task.planned.key_range),
        read_reservation_count: task.read_reservation_count,
        planned_model_version: task.model_version,
        admission_model_version: task.model_version,
        planned_model_coefficients: snapshot.coefficients(),
        admission_model_coefficients: snapshot.coefficients(),
        planned_predicted_compute_bytes: task
            .planned
            .predicted_memory_bytes
            .max(task.planned.index_predicted_memory_bytes),
        predicted_compute_bytes: snapshot
            .compute_predicted_bytes(mode, task.planned.nominal_working_set_bytes, index)
            .unwrap_or(u64::MAX),
        safe_compute_bytes: snapshot
            .compute_safe_bytes(mode, task.planned.nominal_working_set_bytes, index)
            .unwrap_or(u64::MAX),
        current_read_bytes: task.prefetch_bytes(),
        next_reserved_bytes,
        failed_current_bytes: None,
        failed_requested_bytes: None,
        model_coefficients_before_retry: None,
        model_coefficients_after_retry: None,
        allocation_updated_coefficient: None,
        allocation_nominal_bytes: None,
        allocation_observed_bytes: None,
        allocation_lambda_lower_bound_ppm: None,
    }
}

fn observe_partition_memory(task: &PartitionExecutionTask, profile: &GpuCompactionProfile) {
    let mut model = GPU_MEMORY_MODEL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    observe_compute_memory(&mut model, task, profile);
}

fn observe_compute_memory(
    model: &mut memory_model::MemoryModelState,
    task: &PartitionExecutionTask,
    profile: &GpuCompactionProfile,
) {
    model.observe(memory_model::MemoryObservation {
        mode: task.planned.merge_mode.into(),
        nominal_bytes: task.planned.nominal_working_set_bytes,
        actual_peak_bytes: profile.merge_peak_memory_bytes,
    });
    if task.planned.index_nominal_working_set_bytes > 0 && profile.index_phase_peak_memory_bytes > 0
    {
        model.observe_index(memory_model::IndexMemoryObservation {
            nominal_bytes: task.planned.index_nominal_working_set_bytes,
            actual_peak_bytes: profile.index_phase_peak_memory_bytes,
        });
    }
}

fn partition_compressed_bytes(
    planned: &partition::CompactionPartition,
    parquet_metadata: &[Arc<ParquetMetaData>],
) -> Option<u64> {
    // Page partitions may read crossing pages and partial column chunks. Do not
    // present whole-row-group metadata as their exact compressed input size.
    if planned.partition_level != partition::PartitionLevel::RowGroup {
        return None;
    }
    let mut groups = BTreeSet::new();
    for range in &planned.row_groups {
        let end = range.row_group_start.checked_add(range.row_group_count)?;
        groups.extend((range.row_group_start..end).map(|index| (range.file_idx, index)));
    }
    groups.into_iter().try_fold(0_u64, |total, (file, group)| {
        let metadata = parquet_metadata.get(file)?.row_groups().get(group)?;
        metadata.columns().iter().try_fold(total, |total, column| {
            total.checked_add(u64::try_from(column.compressed_size()).ok()?)
        })
    })
}

pub(super) fn execution_memory_budget(
    total_budget: u64,
    read_slot_capacity: u64,
    write_slot_capacity: u64,
) -> std::result::Result<(u64, u64, u64), String> {
    let pipeline_reserve = read_slot_capacity
        .checked_add(write_slot_capacity)
        .ok_or_else(|| "GPU pipeline reserve overflow".to_string())?;
    if total_budget <= pipeline_reserve {
        return Err(format!(
            "GPU memory budget must exceed the fixed pipeline reserve: budget={total_budget}, reserve={pipeline_reserve}, read_slot={read_slot_capacity}, write_slot={write_slot_capacity}"
        ));
    }
    let headroom = total_budget
        .checked_mul(GPU_MEMORY_HEADROOM_PERCENT)
        .ok_or_else(|| "GPU memory headroom overflow".to_string())?
        / PERCENT_SCALE;
    let execution_budget = total_budget
        .checked_sub(pipeline_reserve)
        .and_then(|remaining| remaining.checked_sub(headroom))
        .ok_or_else(|| {
            format!(
                "GPU memory budget leaves no execution memory after fixed reserve and headroom: budget={total_budget}, reserve={pipeline_reserve}, headroom={headroom}, read_slot={read_slot_capacity}, write_slot={write_slot_capacity}"
            )
        })?;
    if execution_budget == 0 {
        return Err(format!(
            "GPU memory budget leaves no execution memory after fixed reserve and headroom: budget={total_budget}, reserve={pipeline_reserve}, headroom={headroom}, read_slot={read_slot_capacity}, write_slot={write_slot_capacity}"
        ));
    }
    Ok((pipeline_reserve, headroom, execution_budget))
}

pub(super) fn analytical_aux_bytes_per_row(packed_key_bytes: u32) -> (u64, u64) {
    let mut merge_free = 0;
    let mut merge_required = 0;
    unsafe {
        gpu_compaction_aux_bytes_per_row(packed_key_bytes, &mut merge_free, &mut merge_required)
    };
    (merge_free, merge_required)
}

pub(super) fn lower_partition_ranges(
    planned: &partition::CompactionPartition,
) -> std::result::Result<Vec<GpuRowGroupRange>, String> {
    let mut ranges = match planned.partition_level {
        partition::PartitionLevel::RowGroup => planned
            .row_groups
            .iter()
            .map(|row_group| {
                Ok(GpuRowGroupRange {
                    input_index: row_group.file_idx,
                    row_group_start: u32::try_from(row_group.row_group_start)
                        .map_err(|error| error.to_string())?,
                    row_group_count: u32::try_from(row_group.row_group_count)
                        .map_err(|error| error.to_string())?,
                    row_offset: row_group.row_offset,
                    num_rows: row_group.num_rows,
                })
            })
            .collect::<std::result::Result<Vec<_>, String>>()?,
        partition::PartitionLevel::Page => {
            let mut ranges = Vec::with_capacity(planned.page_row_slices.len());
            for page_slice in &planned.page_row_slices {
                let row_group = planned
                    .row_groups
                    .iter()
                    .find(|row_group| {
                        row_group.file_idx == page_slice.page.file_idx
                            && row_group.row_group_start == page_slice.page.row_group_idx
                            && row_group.row_group_count == 1
                    })
                    .ok_or_else(|| {
                        format!(
                            "missing row group metadata for file {} row group {}",
                            page_slice.page.file_idx, page_slice.page.row_group_idx
                        )
                    })?;
                ranges.push(GpuRowGroupRange {
                    input_index: page_slice.page.file_idx,
                    row_group_start: u32::try_from(page_slice.page.row_group_idx)
                        .map_err(|error| error.to_string())?,
                    row_group_count: 1,
                    row_offset: row_group
                        .row_offset
                        .checked_add(page_slice.first_row_index)
                        .ok_or_else(|| "partition row offset overflow".to_string())?,
                    num_rows: page_slice.num_rows,
                });
            }
            ranges
        }
    };

    let (mode, order) = partition::partition_merge_order(&planned.row_groups);
    // A source may contribute disjoint ranges on both sides of another SST.
    // Preserve RG order before coalescing so those ranges are not joined.
    ranges.sort_unstable_by_key(|range| {
        let rank = if mode == partition::MergeMode::MergeFree {
            order
                .iter()
                .position(|&index| {
                    let group = &planned.row_groups[index];
                    group.file_idx == range.input_index
                        && range.row_offset >= group.row_offset
                        && range.row_offset < group.row_offset.saturating_add(group.num_rows)
                })
                .unwrap_or(usize::MAX)
        } else {
            range.input_index
        };
        (rank, range.row_offset)
    });
    let mut coalesced: Vec<GpuRowGroupRange> = Vec::with_capacity(ranges.len());
    for range in ranges {
        if range.num_rows == 0 {
            continue;
        }
        if let Some(previous) = coalesced.last_mut()
            && previous.input_index == range.input_index
        {
            let previous_end = previous
                .row_offset
                .checked_add(previous.num_rows)
                .ok_or_else(|| "partition row range overflow".to_string())?;
            if range.row_offset <= previous_end {
                let range_end = range
                    .row_offset
                    .checked_add(range.num_rows)
                    .ok_or_else(|| "partition row range overflow".to_string())?;
                previous.num_rows = previous_end.max(range_end) - previous.row_offset;
                continue;
            }
        }
        coalesced.push(range);
    }
    Ok(coalesced)
}

fn lower_partition_io_ranges(
    planned: &partition::CompactionPartition,
    parquet_metadata: &[Arc<ParquetMetaData>],
) -> std::result::Result<Vec<GpuInputByteRange>, String> {
    let mut touched_row_groups = planned
        .row_groups
        .iter()
        .flat_map(|range| {
            (range.row_group_start..range.row_group_start + range.row_group_count)
                .map(move |row_group_idx| (range.file_idx, row_group_idx))
        })
        .collect::<Vec<_>>();
    touched_row_groups.sort_unstable();
    touched_row_groups.dedup();
    let touched_files = touched_row_groups
        .iter()
        .map(|(file_idx, _)| *file_idx)
        .collect::<BTreeSet<_>>();

    let mut ranges = Vec::with_capacity(touched_row_groups.len());
    for (file_idx, row_group_idx) in touched_row_groups {
        let metadata = parquet_metadata
            .get(file_idx)
            .ok_or_else(|| format!("missing Parquet metadata for input {file_idx}"))?;
        let row_group = metadata.row_groups().get(row_group_idx).ok_or_else(|| {
            format!("missing Parquet row group {row_group_idx} for input {file_idx}")
        })?;
        let start = row_group
            .columns()
            .iter()
            .map(|column| column.byte_range().0)
            .min()
            .ok_or_else(|| format!("input {file_idx} row group {row_group_idx} has no columns"))?;
        let end = row_group.columns().iter().try_fold(start, |end, column| {
            let (offset, length) = column.byte_range();
            offset
                .checked_add(length)
                .map(|column_end| end.max(column_end))
                .ok_or_else(|| "Parquet column byte range overflow".to_string())
        })?;
        ranges.push(GpuInputByteRange {
            input_index: file_idx,
            offset: start,
            length: end - start,
            host_memory: 0,
        });
    }

    ranges.sort_unstable_by_key(|range| (range.input_index, range.offset));
    let mut coalesced_ranges: Vec<GpuInputByteRange> = Vec::with_capacity(ranges.len());
    for range in ranges {
        if let Some(previous) = coalesced_ranges.last_mut()
            && previous.input_index == range.input_index
        {
            let previous_end = previous
                .offset
                .checked_add(previous.length)
                .ok_or_else(|| "partition byte range overflow".to_string())?;
            if range.offset <= previous_end {
                let range_end = range
                    .offset
                    .checked_add(range.length)
                    .ok_or_else(|| "partition byte range overflow".to_string())?;
                previous.length = previous_end.max(range_end) - previous.offset;
                continue;
            }
        }
        coalesced_ranges.push(range);
    }
    let mut ranges = coalesced_ranges;

    // cuDF reads the file-level ColumnIndex and OffsetIndex envelope on the host
    // before it schedules selected column chunks for device reads.
    for file_idx in touched_files {
        let metadata = parquet_metadata
            .get(file_idx)
            .ok_or_else(|| format!("missing Parquet metadata for input {file_idx}"))?;
        let mut index_start = None;
        let mut index_end = 0_u64;
        for column in metadata
            .row_groups()
            .iter()
            .flat_map(|row_group| row_group.columns())
        {
            for (offset, length) in [
                (column.column_index_offset(), column.column_index_length()),
                (column.offset_index_offset(), column.offset_index_length()),
            ] {
                let (Some(offset), Some(length)) = (offset, length) else {
                    continue;
                };
                let offset = u64::try_from(offset)
                    .map_err(|_| "negative Parquet page index offset".to_string())?;
                let length = u64::try_from(length)
                    .map_err(|_| "negative Parquet page index length".to_string())?;
                let end = offset
                    .checked_add(length)
                    .ok_or_else(|| "Parquet page index range overflow".to_string())?;
                index_start = Some(index_start.map_or(offset, |start: u64| start.min(offset)));
                index_end = index_end.max(end);
            }
        }
        if let Some(start) = index_start
            && index_end > start
        {
            ranges.push(GpuInputByteRange {
                input_index: file_idx,
                offset: start,
                length: index_end - start,
                host_memory: 1,
            });
        }
    }
    Ok(ranges)
}

impl GpuCompactor {
    pub(super) async fn merge_single_output_custom(
        compaction_region: CompactionRegion,
        output: CompactionOutput,
        shard_id: u64,
        write_opts: WriteOptions,
    ) -> Result<SingleOutputMergeResult> {
        assert!(
            is_local_fs(&compaction_region.access_layer),
            "GPU compactor requires local filesystem storage"
        );
        let execution_start = Instant::now();
        let task_id = compaction_region.task_id;
        let region_id = compaction_region.region_id;
        let append_mode = compaction_region.current_version.options.append_mode;
        let configured_merge_mode = compaction_region.current_version.options.merge_mode();
        let merge_mode = MergeMode::LastRow;
        let flat_format = compaction_region
            .region_options
            .sst_format
            .map(|format| format == FormatType::Flat)
            .unwrap_or(
                compaction_region
                    .engine_config
                    .default_experimental_flat_format,
            );
        let backend_name = "gpu-gds-baseline";
        let ctx = CompactionLogContext::new(
            task_id,
            shard_id,
            region_id.as_u64(),
            backend_name,
            Some(output.output_level),
            merge_mode,
            flat_format,
            output.filter_deleted,
            append_mode,
        );
        assert!(
            !append_mode,
            "GPU compactor only supports append_mode = false"
        );
        if configured_merge_mode != MergeMode::LastRow {
            log_compaction_warning(
                &ctx,
                &CompactionWarningRecord {
                    code: "merge_mode_overridden",
                    stage: "metadata",
                    detail: "gpu compactor overrides merge mode to last_row",
                    file_idx: None,
                    row_group_idx: None,
                },
            );
        }
        log_compaction_task_start(&ctx, output.inputs.len() as u64);

        let external_error = |message: String, status: StatusCode| crate::error::Error::External {
            source: BoxedError::new(PlainError::new(message, status)),
            context: "metadata-planned GPU compaction failed".to_string(),
            location: snafu::Location::generate(),
        };

        let _gpu_permit = GPU_COMPACTION_PERMIT.acquire().await.map_err(|error| {
            external_error(
                format!("failed to acquire the GPU compaction permit: {error}"),
                StatusCode::Internal,
            )
        })?;

        let mut row_groups = Vec::new();
        let mut page_sources = Vec::with_capacity(output.inputs.len());
        let mut parquet_metadata = Vec::with_capacity(output.inputs.len());

        for (file_idx, file) in output.inputs.iter().enumerate() {
            let file_meta = file.meta_ref();
            let region_file_id = RegionFileId::new(compaction_region.region_id, file_meta.file_id);
            let object_path = file.file_path(
                compaction_region.access_layer.table_dir(),
                compaction_region.access_layer.path_type(),
            );
            let parquet_meta = match compaction_region
                .cache_manager
                .get_parquet_meta_data(region_file_id)
                .await
            {
                Some(metadata) => metadata,
                None => {
                    let metadata = MetadataLoader::new(
                        compaction_region.access_layer.object_store().clone(),
                        &object_path,
                        file_meta.file_size,
                    )
                    .load()
                    .await
                    .map_err(|error| external_error(error.to_string(), StatusCode::Internal))?;
                    let metadata = Arc::new(metadata);
                    compaction_region
                        .cache_manager
                        .put_parquet_meta_data(region_file_id, metadata.clone());
                    metadata
                }
            };

            let mut row_offset = 0u64;
            for row_group_idx in 0..parquet_meta.num_row_groups() {
                let parquet_row_group = parquet_meta.row_group(row_group_idx);
                let num_rows = u64::try_from(parquet_row_group.num_rows())
                    .map_err(|error| external_error(error.to_string(), StatusCode::Internal))?;
                let parquet_uncompressed_size = u64::try_from(parquet_row_group.total_byte_size())
                    .map_err(|error| external_error(error.to_string(), StatusCode::Internal))?;
                row_groups.push(partition::RowGroupMetadata {
                    file_idx,
                    row_group_start: row_group_idx,
                    row_group_count: 1,
                    num_rows,
                    parquet_uncompressed_size,
                    row_offset,
                    sort_key_range: partition::SortKeyRange {
                        pk_range: parquet_row_group_pk_range(
                            file_meta,
                            &parquet_meta,
                            row_group_idx,
                        ),
                        time_range: parquet_row_group_time_range(
                            file_meta,
                            &parquet_meta,
                            row_group_idx,
                        )
                        .unwrap_or(file_meta.time_range),
                        seq_range: parquet_row_group_seq_range(
                            file_meta,
                            &parquet_meta,
                            row_group_idx,
                        ),
                    },
                    has_override_sequence: file_meta.sequence.is_some(),
                    override_sequence: file_meta
                        .sequence
                        .map(|sequence| sequence.get())
                        .unwrap_or_default(),
                });
                row_offset = row_offset.checked_add(num_rows).ok_or_else(|| {
                    external_error(
                        "row offset overflow while building partition metadata".to_string(),
                        StatusCode::Internal,
                    )
                })?;
            }

            page_sources.push(partition::ParquetPageIndexSource {
                file_idx,
                object_store: compaction_region.access_layer.object_store().clone(),
                file_path: object_path,
                file_size: file_meta.file_size,
            });
            parquet_metadata.push(parquet_meta);
        }

        let map_planner_error = |error| {
            let error = PartitionExecutionError::planner(error);
            external_error(error.to_string(), error.status)
        };

        let index_options = compaction_region
            .current_version
            .options
            .index_options
            .clone();
        let indexed_column_ids = compaction_region
            .region_metadata
            .inverted_indexed_column_ids(index_options.inverted_index.ignore_column_ids.iter());
        let build_tag_inverted_index = compaction_region.engine_config.index.build_mode
            == IndexBuildMode::Sync
            && compaction_region
                .engine_config
                .inverted_index
                .create_on_compaction
                .auto()
            && !indexed_column_ids.is_empty();
        let (dense_pk_column_ids, dense_pk_indexed_mask, tag_index_segment_row_count) =
            if build_tag_inverted_index {
                let (column_ids, indexed_mask) =
                    Self::dense_string_pk_indexed_mask(&compaction_region).ok_or_else(|| {
                        external_error(
                            "synchronous GPU tag index requires dense string primary keys and tag-only indexed columns"
                                .to_string(),
                            StatusCode::InvalidArguments,
                        )
                    })?;
                let segment_row_count =
                    Self::sync_tag_inverted_segment_row_count(&compaction_region, &write_opts)
                        .ok_or_else(|| {
                            external_error(
                                "invalid synchronous GPU tag index segment configuration"
                                    .to_string(),
                                StatusCode::InvalidArguments,
                            )
                        })?;
                (
                    column_ids,
                    indexed_mask,
                    u32::try_from(segment_row_count.get()).map_err(|_| {
                        external_error(
                            "GPU tag index segment row count exceeds u32".to_string(),
                            StatusCode::InvalidArguments,
                        )
                    })?,
                )
            } else {
                (Vec::new(), Vec::new(), 0)
            };
        let indexed_tag_count = dense_pk_indexed_mask
            .iter()
            .filter(|indexed| **indexed != 0)
            .count();

        let page_provider = partition::ParquetPageSynopsisProvider::new(page_sources);
        let gpu_config = &compaction_region.engine_config.gpu_compactor;
        let (runtime_free_memory, runtime_total_memory) = runtime_gpu_memory_info()
            .map_err(|message| external_error(message, StatusCode::Internal))?;
        let read_slot_capacity = gpu_config.read_slot_capacity.0;
        let write_slot_capacity = gpu_config.write_slot_capacity.0;
        if let Some(configured_budget) = gpu_config.memory_budget {
            execution_memory_budget(configured_budget.0, read_slot_capacity, write_slot_capacity)
                .map_err(|message| external_error(message, StatusCode::InvalidArguments))?;
        }
        let memory_budget = gpu_config
            .memory_budget
            .map(|configured| configured.0.min(runtime_free_memory))
            .unwrap_or(runtime_free_memory);
        let (pipeline_reserve, memory_headroom, execution_budget) =
            execution_memory_budget(memory_budget, read_slot_capacity, write_slot_capacity)
                .map_err(|message| {
                    external_error(
                        format!("{message}; runtime_free={runtime_free_memory}"),
                        StatusCode::Internal,
                    )
                })?;
        let packed_key_bytes = partition::packed_key_bytes(&row_groups);
        let (free_aux_bytes_per_row, merge_aux_bytes_per_row) =
            analytical_aux_bytes_per_row(packed_key_bytes);
        if gpu_config.memory_model == GpuMemoryModelMode::Online
            && let Some(coefficients) = &gpu_config.memory_model_coefficients
        {
            *GPU_MEMORY_MODEL
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = coefficients.clone();
        }
        let snapshot = || match gpu_config.memory_model {
            GpuMemoryModelMode::Online => GPU_MEMORY_MODEL
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .snapshot(
                    free_aux_bytes_per_row,
                    merge_aux_bytes_per_row,
                    build_tag_inverted_index.then_some(indexed_tag_count),
                ),
            GpuMemoryModelMode::FixedRaw => memory_model::MemoryModelSnapshot::fixed_raw(
                gpu_config
                    .memory_model_coefficients
                    .as_ref()
                    .expect("fixed raw model requires explicit coefficients"),
                build_tag_inverted_index,
            ),
            GpuMemoryModelMode::Off | GpuMemoryModelMode::Frozen => gpu_config
                .memory_model_coefficients
                .clone()
                .unwrap_or_default()
                .snapshot(
                    free_aux_bytes_per_row,
                    merge_aux_bytes_per_row,
                    build_tag_inverted_index.then_some(indexed_tag_count),
                ),
        };
        let memory_model_snapshot = snapshot();
        let planner = partition::PartitionPlanner::new(
            partition::PartitionPlannerConfig {
                memory_budget: execution_budget,
            },
            (gpu_config.partition_mode != GpuPartitionMode::RowGroup)
                .then_some(&page_provider as &dyn partition::PageSynopsisProvider),
        )
        .map_err(&map_planner_error)?;
        let single_partition = if gpu_config.partition_mode == GpuPartitionMode::Single {
            partition::whole_input_partition(row_groups.clone(), memory_model_snapshot)
                .map_err(&map_planner_error)?
                .pop()
        } else {
            None
        };
        let cursor = planner.cursor(row_groups).map_err(&map_planner_error)?;
        info!(
            task_id, runtime_free_memory, runtime_total_memory, memory_budget,
            pipeline_reserve, memory_headroom, execution_budget,
            free_lambda_ppm = memory_model_snapshot.free_lambda_ppm,
            merge_lambda_ppm = memory_model_snapshot.merge_lambda_ppm,
            index_lambda_ppm = memory_model_snapshot.index_lambda_ppm,
            indexed_tag_count, partition_mode = ?gpu_config.partition_mode,
            memory_model = ?gpu_config.memory_model,
            "Prepared demand-driven GPU compaction planner"
        );

        let table_dir = compaction_region.access_layer.table_dir();
        let path_type = compaction_region.access_layer.path_type();
        let fs_root = compaction_region
            .access_layer
            .object_store()
            .info()
            .root()
            .clone();
        let max_sequence = output
            .inputs
            .iter()
            .filter_map(|file| file.meta_ref().sequence)
            .max();

        let mut input_paths = Vec::with_capacity(output.inputs.len());
        let mut input_cstrs = Vec::with_capacity(output.inputs.len());
        let mut inputs = Vec::with_capacity(output.inputs.len());
        for file in &output.inputs {
            let object_path = file.file_path(table_dir, path_type);
            input_paths.push(Self::to_local_abs_path(&fs_root, &object_path));
            let path = input_paths.last().unwrap();
            let c_path = CString::new(path.as_str())
                .map_err(|error| external_error(error.to_string(), StatusCode::Internal))?;
            inputs.push(GpuCompactionInput {
                path_ptr: c_path.as_ptr(),
                path_len: path.len(),
                has_override_sequence: u8::from(file.meta_ref().sequence.is_some()),
                override_sequence: file
                    .meta_ref()
                    .sequence
                    .map(|sequence| sequence.get())
                    .unwrap_or_default(),
            });
            input_cstrs.push(c_path);
        }

        let metadata_json = compaction_region
            .region_metadata
            .to_json()
            .context(InvalidMetadataSnafu)?
            .into_bytes();
        let time_index_column_name = compaction_region
            .region_metadata
            .time_index_column()
            .column_schema
            .name
            .as_bytes()
            .to_vec();
        let output_column_names = to_sst_arrow_schema(&compaction_region.region_metadata)
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .collect::<Vec<_>>()
            .join("\n")
            .into_bytes();
        let output_time_unit = output
            .output_time_range
            .as_ref()
            .and_then(|range| range.start().as_ref().map(|value| value.unit()))
            .or_else(|| {
                output
                    .output_time_range
                    .as_ref()
                    .and_then(|range| range.end().as_ref().map(|value| value.unit()))
            })
            .unwrap_or(TimeUnit::Millisecond);
        let options = GpuCompactionOptions {
            filter_deleted: u8::from(output.filter_deleted),
            delete_op_type: api::v1::OpType::Delete as u8,
            append_mode: u8::from(append_mode),
            merge_mode: merge_mode as i32,
            merge_backend: match gpu_config.merge_algorithm {
                crate::config::GpuMergeAlgorithm::PackedMerge => 0,
                crate::config::GpuMergeAlgorithm::PackedSort => 2,
            },
            flat_format: u8::from(flat_format),
            row_group_size: write_opts.row_group_size as u32,
            has_output_time_range: u8::from(output.output_time_range.is_some()),
            has_output_time_range_start: u8::from(
                output
                    .output_time_range
                    .as_ref()
                    .and_then(|range| range.start().as_ref())
                    .is_some(),
            ),
            has_output_time_range_end: u8::from(
                output
                    .output_time_range
                    .as_ref()
                    .and_then(|range| range.end().as_ref())
                    .is_some(),
            ),
            output_time_range_start: output
                .output_time_range
                .as_ref()
                .and_then(|range| range.start().as_ref().map(|value| value.value()))
                .unwrap_or_default(),
            output_time_range_end: output
                .output_time_range
                .as_ref()
                .and_then(|range| range.end().as_ref().map(|value| value.value()))
                .unwrap_or_default(),
            output_time_range_unit: Self::time_unit_to_i32(output_time_unit),
            metadata_json_ptr: metadata_json.as_ptr(),
            metadata_json_len: metadata_json.len(),
            time_index_column_name_ptr: time_index_column_name.as_ptr(),
            time_index_column_name_len: time_index_column_name.len(),
            output_column_names_ptr: output_column_names.as_ptr(),
            output_column_names_len: output_column_names.len(),
            tag_index_mode: if build_tag_inverted_index {
                match gpu_config.index_backend {
                    crate::config::GpuIndexBackend::Fused => 1,
                    crate::config::GpuIndexBackend::Standalone => 2,
                    crate::config::GpuIndexBackend::Cpu => 0,
                }
            } else {
                0
            },
            tag_index_segment_row_count,
            dense_pk_column_ids: dense_pk_column_ids.as_ptr(),
            dense_pk_indexed_mask: dense_pk_indexed_mask.as_ptr(),
            dense_pk_num_fields: dense_pk_column_ids.len(),
            io_mode: match gpu_config.io_mode {
                crate::config::GpuIoMode::Gds => 0,
                crate::config::GpuIoMode::HostStaged => 1,
            },
            memory_budget_bytes: 0,
            prefetch: u8::from(!gpu_config.disable_prefetch),
            write_coalescing: u8::from(!gpu_config.disable_write_coalescing),
        };

        let partition_expr = match &compaction_region.region_metadata.partition_expr {
            None => None,
            Some(json) if json.is_empty() => None,
            Some(json) => PartitionExpr::from_json_str(json)
                .with_context(|_| InvalidPartitionExprSnafu { expr: json.clone() })?,
        };
        let execution_mode = gpu_config.execution_mode;
        let planning_execution_mode = if gpu_config.plan_as_pipeline_with_prefetch {
            GpuExecutionMode::Pipeline
        } else {
            execution_mode
        };
        let planning_prefetch =
            gpu_config.plan_as_pipeline_with_prefetch || !gpu_config.disable_prefetch;
        let state = std::sync::Mutex::new(PartitionExecutionState {
            cursor,
            tasks: Vec::new(),
            single_partition,
            last_failure: None,
            last_read_failure: None,
            compute_oom_recovery: None,
            model_version: 0,
        });
        let source = || -> std::result::Result<
            Option<Arc<PartitionExecutionTask>>,
            PartitionExecutionError,
        > {
            let mut state = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let checkpoint = state.cursor.checkpoint();
            let same_range_read_retry = state
                .last_read_failure
                .as_ref()
                .filter(|failed| failed.checkpoint == checkpoint)
                .cloned();
            let (
                planned,
                read_reservation_count,
                memory_model,
                planned_model_version,
                end_checkpoint,
            ) = if let Some(failed) = same_range_read_retry {
                    state.cursor.restore(failed.end_checkpoint);
                    (
                        Some(failed.planned.clone()),
                        failed.read_reservation_count,
                        failed.memory_model,
                        failed.model_version,
                        failed.end_checkpoint,
                    )
                } else {
                    let memory_model = snapshot();
                    let planned_model_version = state.model_version;
                    let (planned, read_reservation_count, end_checkpoint) =
                        if gpu_config.partition_mode == GpuPartitionMode::Single {
                            (
                                state.single_partition.take(),
                                partition_read_reservation_count(planning_execution_mode, true),
                                state.cursor.checkpoint(),
                            )
                        } else {
                let mut search = CandidateBudgetSearch::new(execution_budget);
                let recovery_input_limit = state.recovery_input_limit(checkpoint);
                let mut best = None;
                let mut last_candidate = None;
                while let Some(compute_budget) = search.next() {
                    state.cursor.restore(checkpoint);
                    let candidate = common_runtime::block_on_global(
                        planner.next_partition_with_budget(&mut state.cursor, memory_model, compute_budget),
                    ).map_err(PartitionExecutionError::planner)?;
                    let Some(candidate) = candidate else { break };
                    last_candidate = Some((compute_budget, candidate.safe_memory_bytes, None, candidate.key_range.clone(), candidate.merge_mode, candidate.execution_mode));
                    if candidate.execution_mode != partition::ExecutionMode::InMemory {
                        search.too_small(compute_budget);
                        continue;
                    }
                    if state.last_failure.as_ref().is_some_and(|failed| {
                        failed.checkpoint == checkpoint
                            && reaches_failed_boundary(&candidate, &failed.planned)
                    }) || recovery_input_limit.is_some_and(|limit| {
                        candidate.estimated_uncompressed_bytes > limit
                    }) {
                        search.too_large(compute_budget);
                        continue;
                    }
                    let read_bytes = if !planning_prefetch { 0 } else {
                        lower_partition_io_ranges(&candidate, &parquet_metadata)?
                            .iter().filter(|range| range.host_memory == 0)
                            .fold(0_u64, |sum, range| sum.saturating_add(range.length))
                    };
                    let slots = partition_read_reservation_count(
                        planning_execution_mode,
                        state.cursor.is_finished(),
                    );
                    let reserved = read_bytes.saturating_mul(slots);
                    last_candidate = Some((compute_budget, candidate.safe_memory_bytes, Some((read_bytes, slots)), candidate.key_range.clone(), candidate.merge_mode, candidate.execution_mode));
                    if candidate.safe_memory_bytes.saturating_add(reserved) <= execution_budget {
                        best = Some((candidate, state.cursor.checkpoint(), slots));
                        if compute_budget == execution_budget { break; }
                        search.too_small(compute_budget);
                    } else {
                        search.too_large(compute_budget);
                    }
                }
                if let Some((candidate, end, slots)) = best {
                    state.cursor.restore(end);
                    (Some(candidate), slots, end)
                } else if state.cursor.is_finished() && checkpoint == state.cursor.checkpoint() {
                    (None, 0, checkpoint)
                } else {
                    return Err(PartitionExecutionError::unsupported(format!("planner did not find a feasible smaller PK partition: execution_budget={execution_budget}, checkpoint={checkpoint:?}, model={memory_model:?}, last_candidate={last_candidate:?}")));
                }
                        };
                    (
                        planned,
                        read_reservation_count,
                        memory_model,
                        planned_model_version,
                        end_checkpoint,
                    )
                };
            let Some(planned) = planned else {
                return Ok(None);
            };
            if planned.execution_mode != partition::ExecutionMode::InMemory {
                return Err(PartitionExecutionError::unsupported(
                    if gpu_config.partition_mode == GpuPartitionMode::RowGroup {
                        "row-group component exceeds the memory budget; page refinement is disabled"
                    } else {
                        "GPU executor does not yet support streaming partitions"
                    }
                ));
            }
            let selections = lower_partition_ranges(&planned)?;
            let byte_ranges = lower_partition_io_ranges(&planned, &parquet_metadata)?;
            let output_file_id = FileId::random();
            let object_path = location::sst_file_path(
                table_dir,
                RegionFileId::new(region_id, output_file_id),
                path_type,
            );
            let local_path = Self::to_local_abs_path(&fs_root, &object_path);
            let temporary_path = format!("{local_path}.tmp");
            let index_object_path = location::index_file_path(
                table_dir,
                RegionFileId::new(region_id, output_file_id),
                path_type,
            );
            let index_local_path = Self::to_local_abs_path(&fs_root, &index_object_path);
            if let Some(parent) = Path::new(&temporary_path).parent() {
                std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
            }
            let output_path =
                CString::new(temporary_path.as_str()).map_err(|error| error.to_string())?;
            let task = Arc::new(PartitionExecutionTask {
                prefetch: !gpu_config.disable_prefetch,
                ordinal: state.tasks.len(),
                read_reservation_count,
                planned,
                checkpoint,
                end_checkpoint,
                memory_model,
                model_version: planned_model_version,
                selections,
                byte_ranges,
                output_file_id,
                object_path,
                local_path,
                temporary_path,
                index_local_path,
                output_path,
            });
            state.tasks.push(Arc::clone(&task));
            Ok(Some(task))
        };
        let observer = |task: &PartitionExecutionTask, profile: &GpuCompactionProfile| {
            let mut state = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let next_prefetch_bytes = state
                .tasks
                .get(task.ordinal + 1)
                .map_or(0, |next| next.prefetch_bytes());
            if gpu_config.memory_model == GpuMemoryModelMode::Online {
                observe_partition_memory(task, profile);
                state.model_version = state.model_version.saturating_add(1);
            }
            next_prefetch_bytes
        };
        let admission_budget = if matches!(gpu_config.partition_mode, GpuPartitionMode::Single) {
            u64::MAX
        } else {
            execution_budget
        };
        let index_builder = |task: &PartitionExecutionTask,
                             result: &GpuCompactionResult,
                             flat: Option<GpuTagInvertedFlat>|
         -> std::result::Result<PartitionIndexOutput, String> {
            let file_meta = FileMeta {
                region_id,
                file_id: task.output_file_id,
                time_range: (
                    Timestamp::new(result.min_ts, Self::time_unit_from_i32(result.ts_unit)),
                    Timestamp::new(result.max_ts, Self::time_unit_from_i32(result.ts_unit)),
                ),
                level: output.output_level,
                file_size: result.parquet_file_size,
                available_indexes: Default::default(),
                index_file_size: 0,
                index_file_id: None,
                num_rows: result.num_rows,
                num_row_groups: result.num_row_groups,
                sequence: max_sequence,
                partition_expr: partition_expr.clone(),
                num_series: result.num_series,
            };
            let (index_output, gpu_host_build_and_write_ms, cpu_build_from_sst_ms) = match flat {
                Some(flat) => {
                    let index_start = Instant::now();
                    let index_output = common_runtime::block_on_global(
                        build_tag_inverted_index_from_gpu_tag_grouped(
                            &compaction_region.region_metadata,
                            &compaction_region.access_layer,
                            &file_meta,
                            &index_options,
                            &compaction_region.engine_config.inverted_index,
                            write_opts.row_group_size,
                            flat.entry_column_ids,
                            flat.entry_value_offsets,
                            flat.entry_segment_starts,
                            flat.entry_segment_counts,
                            flat.value_bytes,
                            flat.segment_ids,
                            flat.null_column_ids,
                            flat.null_segment_ids,
                        ),
                    )
                    .map_err(|error| error.to_string())?;
                    let gpu_host_build_and_write_ms = index_start.elapsed().as_secs_f64() * 1000.0;
                    log_index_build(
                        task_id,
                        region_id.as_u64(),
                        task.output_file_id,
                        "gpu-custom",
                        "gpu_tag_grouped",
                        "Compact",
                        gpu_host_build_and_write_ms,
                        &index_output,
                    );
                    (index_output, gpu_host_build_and_write_ms, 0.0)
                }
                None => {
                    let index_start = Instant::now();
                    let index_output =
                        common_runtime::block_on_global(build_indexes_from_existing_sst(
                            &compaction_region.region_metadata,
                            &compaction_region.access_layer,
                            &file_meta,
                            &index_options,
                            &compaction_region.engine_config.inverted_index,
                            &compaction_region.engine_config.fulltext_index,
                            &compaction_region.engine_config.bloom_filter_index,
                            write_opts.row_group_size,
                            IndexBuildType::Compact,
                        ))
                        .map_err(|error| error.to_string())?;
                    let cpu_build_from_sst_ms = index_start.elapsed().as_secs_f64() * 1000.0;
                    log_index_build(
                        task_id,
                        region_id.as_u64(),
                        task.output_file_id,
                        "gpu-custom",
                        "cpu_rebuild_from_sst",
                        "Compact",
                        cpu_build_from_sst_ms,
                        &index_output,
                    );
                    (index_output, 0.0, cpu_build_from_sst_ms)
                }
            };
            if !index_output.inverted_index.is_available() || index_output.file_size == 0 {
                return Err("index builder produced no usable inverted index".to_string());
            }
            Ok(PartitionIndexOutput {
                file_size: index_output.file_size,
                available_index_mask: GPU_INDEX_INVERTED,
                gpu_host_build_and_write_ms,
                cpu_build_from_sst_ms,
            })
        };
        let index_builder =
            build_tag_inverted_index.then_some(&index_builder as &PartitionIndexBuilder<'_>);
        let mut input_open_us = 0_u64;
        let mut pipeline_start = None;
        let mut pipeline_started_at_unix_us = None;
        let mut partition_results = Vec::new();
        let mut failed_attempts = Vec::new();
        let mut previous_batch_elapsed_us = 0_u64;
        let execution_elapsed_us;
        loop {
            let input_open_start = Instant::now();
            let context =
                GpuGdsContext::create(&inputs, read_slot_capacity, write_slot_capacity, &options);
            input_open_us = input_open_us.saturating_add(elapsed_us(&input_open_start));
            let pipeline_start: &Instant = pipeline_start.get_or_insert_with(|| {
                pipeline_started_at_unix_us = Some(
                    SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_micros()
                        .try_into()
                        .unwrap_or(u64::MAX),
                );
                Instant::now()
            });
            let batch = match context {
                Ok(context) => std::thread::scope(|scope| {
                    // Metadata and index I/O use the global runtime while these workers block.
                    scope
                        .spawn(|| match execution_mode {
                            GpuExecutionMode::Sequential => execute_partitions_sequential(
                                &source,
                                &context,
                                &options,
                                index_builder,
                                &observer,
                                admission_budget,
                                pipeline_start,
                            ),
                            GpuExecutionMode::Pipeline => execute_partitions_pipeline(
                                &source,
                                context,
                                &options,
                                index_builder,
                                &observer,
                                admission_budget,
                                pipeline_start,
                            ),
                        })
                        .join()
                })
                .unwrap_or_else(|_| PartitionExecutionBatch {
                    results: Vec::new(),
                    error: Some("partition executor panicked".to_string().into()),
                    elapsed_us: elapsed_us(pipeline_start),
                }),
                Err(message) => PartitionExecutionBatch {
                    results: Vec::new(),
                    error: Some(message.into()),
                    elapsed_us: elapsed_us(pipeline_start),
                },
            };
            let attempt_elapsed_us = batch.elapsed_us.saturating_sub(previous_batch_elapsed_us);
            previous_batch_elapsed_us = batch.elapsed_us;
            partition_results.extend(batch.results);
            let mut state = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(error) = batch.error else {
                if partition_results.len() == state.tasks.len() {
                    state.last_read_failure = None;
                    execution_elapsed_us = batch.elapsed_us;
                    break;
                }
                cleanup_partition_tasks(&state.tasks);
                return Err(external_error(
                    "GPU partition execution stopped before completing all partitions".to_string(),
                    StatusCode::Internal,
                ));
            };
            if let Some(ordinal) = error.allocation.map(|failure| failure.ordinal)
                && let Some(task) = state.tasks.get(ordinal)
            {
                let mut attempt = failed_partition_attempt(
                    task,
                    ordinal,
                    "real_cuda_oom",
                    attempt_elapsed_us,
                    error.next_reserved_bytes,
                );
                attempt.failed_current_bytes =
                    error.allocation.map(|failure| failure.current_bytes);
                attempt.failed_requested_bytes =
                    error.allocation.map(|failure| failure.requested_bytes);
                failed_attempts.push(attempt);
                warn!(task_id, attempt = ?failed_attempts.last().unwrap(), "GPU partition attempt failed");
            }
            if let Some(failure) = error.read_allocation
                && let Some(task) = state.tasks.get(failure.ordinal)
            {
                let mut attempt = failed_partition_attempt(
                    task,
                    failure.ordinal,
                    "read_cuda_oom",
                    attempt_elapsed_us,
                    error.next_reserved_bytes,
                );
                attempt.safe_compute_bytes = task.planned.safe_memory_bytes;
                attempt.failed_requested_bytes = Some(failure.requested_bytes);
                // Read failures do not update the Compute model.
                failed_attempts.push(attempt);
                warn!(task_id, attempt = ?failed_attempts.last().unwrap(), "GPU partition read attempt failed");
            }
            let retry = if gpu_config.partition_mode == GpuPartitionMode::Auto
                && let Some(failure) = error.read_allocation
            {
                state.retry_read_failure(failure, partition_results.len())
            } else if gpu_config.partition_mode == GpuPartitionMode::Auto
                && let Some(failure) = error.allocation
            {
                let mut model = GPU_MEMORY_MODEL
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let learn = gpu_config.memory_model == GpuMemoryModelMode::Online;
                let failed_task = state.tasks.get(failure.ordinal).map(|task| {
                    (
                        task.memory_model,
                        task.planned.merge_mode,
                        task.planned.nominal_working_set_bytes,
                        task.planned.index_nominal_working_set_bytes,
                    )
                });
                let model_before = if learn {
                    (*model).clone()
                } else {
                    failed_task
                        .map(|task| task.0.coefficients())
                        .unwrap_or_else(|| (*model).clone())
                };
                let retry = state.retry_allocation_failure(
                    failure,
                    partition_results.len(),
                    &mut model,
                    learn,
                );
                let model_after = if learn {
                    (*model).clone()
                } else {
                    model_before.clone()
                };
                if let (Some(attempt), Some((_, merge_mode, merge_nominal, index_nominal))) =
                    (failed_attempts.last_mut(), failed_task)
                {
                    let nominal_bytes = if failure.index_phase {
                        index_nominal
                    } else {
                        merge_nominal
                    };
                    let actual_bytes = failure
                        .current_bytes
                        .saturating_add(failure.requested_bytes);
                    attempt.model_coefficients_before_retry = Some(model_before);
                    attempt.model_coefficients_after_retry = Some(model_after);
                    attempt.allocation_updated_coefficient = Some(if failure.index_phase {
                        "index_lambda_ppm"
                    } else {
                        match merge_mode {
                            partition::MergeMode::MergeFree => "free_lambda_ppm",
                            partition::MergeMode::MergeRequired => "merge_lambda_ppm",
                        }
                    });
                    attempt.allocation_nominal_bytes = Some(nominal_bytes);
                    attempt.allocation_observed_bytes = Some(actual_bytes);
                    attempt.allocation_lambda_lower_bound_ppm =
                        allocation_lambda_lower_bound_ppm(actual_bytes, nominal_bytes);
                }
                if learn {
                    state.model_version = state.model_version.saturating_add(1);
                }
                retry
            } else {
                None
            };
            if let Some(ordinal) = retry {
                warn!(task_id, partition_ordinal = ordinal, completed_partitions = partition_results.len(),
                    error = %error, "Replanning GPU compaction from the failed partition");
            } else {
                cleanup_partition_tasks(&state.tasks);
                return Err(external_error(error.to_string(), error.status));
            }
        }
        let partition_tasks = state
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .tasks;

        let mut output_files = Vec::with_capacity(partition_results.len());
        let mut output_object_paths = Vec::with_capacity(partition_results.len());
        let mut partition_profiles = Vec::with_capacity(partition_results.len());
        let mut aggregate_profile = GpuCompactionProfile::default();
        let mut aggregate_read_stage_us = 0_u64;
        let mut aggregate_index_export_ms = 0.0;
        let mut aggregate_index_gpu_host_build_and_write_ms = 0.0;
        let mut aggregate_index_cpu_build_from_sst_ms = 0.0;
        let mut aggregate_index_export_bytes = 0_u64;
        let mut aggregate_index_value_entry_count = Some(0_u64);
        let mut aggregate_index_key_segment_pair_count = Some(0_u64);
        let mut aggregate_index_file_size_bytes = 0_u64;
        for execution in partition_results {
            let task = &partition_tasks[execution.ordinal];
            let compute_peak_memory_bytes = execution.compute_profile.partition_peak_memory_bytes;
            let current_prefetch_bytes = execution.compute_profile.prefetch_bytes;
            let next_prefetch_bytes = execution.next_prefetch_bytes;
            let actual_peak_memory_bytes = pipeline_memory_peak(
                compute_peak_memory_bytes,
                current_prefetch_bytes,
                next_prefetch_bytes,
            );
            let index_actual_peak_memory_bytes = pipeline_memory_peak(
                execution.compute_profile.index_phase_peak_memory_bytes,
                current_prefetch_bytes,
                next_prefetch_bytes,
            );
            let merge_actual_peak_memory_bytes = execution.compute_profile.merge_peak_memory_bytes;
            aggregate_read_stage_us = aggregate_read_stage_us.saturating_add(
                execution
                    .read_interval
                    .end_us
                    .saturating_sub(execution.read_interval.start_us),
            );
            aggregate_profile.read_ms += execution.read_profile.read_ms;
            aggregate_profile.input_materialize_ms +=
                execution.compute_profile.input_materialize_ms;
            aggregate_profile.dict_ms += execution.compute_profile.dict_ms;
            aggregate_profile.sort_ms += execution.compute_profile.sort_ms;
            aggregate_profile.dedup_ms += execution.compute_profile.dedup_ms;
            aggregate_profile.materialize_ms += execution.compute_profile.materialize_ms;
            aggregate_profile.index_build_ms += execution.compute_profile.index_build_ms;
            aggregate_index_export_ms += execution.index_export_ms;
            aggregate_index_gpu_host_build_and_write_ms +=
                execution.index_gpu_host_build_and_write_ms;
            aggregate_index_cpu_build_from_sst_ms += execution.index_cpu_build_from_sst_ms;
            aggregate_index_export_bytes =
                aggregate_index_export_bytes.saturating_add(execution.index_export_bytes);
            aggregate_index_file_size_bytes =
                aggregate_index_file_size_bytes.saturating_add(execution.result.index_file_size);
            aggregate_index_value_entry_count = match (
                aggregate_index_value_entry_count,
                execution.index_value_entry_count,
            ) {
                (Some(total), Some(count)) => Some(total.saturating_add(count)),
                _ => None,
            };
            aggregate_index_key_segment_pair_count = match (
                aggregate_index_key_segment_pair_count,
                execution.index_key_segment_pair_count,
            ) {
                (Some(total), Some(count)) => Some(total.saturating_add(count)),
                _ => None,
            };
            aggregate_profile.encode_ms += execution.compute_profile.encode_ms;
            aggregate_profile.write_ms += execution.write_profile.write_ms;
            aggregate_profile.other_ms += execution.read_profile.other_ms
                + execution.compute_profile.other_ms
                + execution.write_profile.other_ms;
            aggregate_profile.bucket_count += execution.compute_profile.bucket_count;
            aggregate_profile.physical_read_bytes += execution.compute_profile.physical_read_bytes;
            aggregate_profile.reused_read_bytes += execution.compute_profile.reused_read_bytes;
            aggregate_profile.gds_read_bytes += execution.compute_profile.gds_read_bytes;
            aggregate_profile.host_staged_read_bytes +=
                execution.compute_profile.host_staged_read_bytes;
            aggregate_profile.host_staged_write_bytes +=
                execution.write_profile.host_staged_write_bytes;
            aggregate_profile.host_read_bytes += execution.compute_profile.host_read_bytes;
            aggregate_profile.host_reused_read_bytes +=
                execution.compute_profile.host_reused_read_bytes;
            aggregate_profile.device_reused_read_bytes +=
                execution.compute_profile.device_reused_read_bytes;
            aggregate_profile.read_gds_service_us += execution.compute_profile.read_gds_service_us;
            aggregate_profile.read_request_elapsed_us +=
                execution.compute_profile.read_request_elapsed_us;
            aggregate_profile.read_event_wait_us += execution.compute_profile.read_event_wait_us;
            aggregate_profile.read_pool_wait_us += execution.compute_profile.read_pool_wait_us;
            aggregate_profile.read_logical_request_count +=
                execution.compute_profile.read_logical_request_count;
            aggregate_profile.read_physical_chunk_count +=
                execution.compute_profile.read_physical_chunk_count;
            aggregate_profile.read_d2d_bytes += execution.compute_profile.read_d2d_bytes;
            aggregate_profile.prefetch_gds_service_us +=
                execution.compute_profile.prefetch_gds_service_us;
            aggregate_profile.demand_gds_service_us +=
                execution.compute_profile.demand_gds_service_us;
            aggregate_profile.prefetch_pool_wait_us +=
                execution.compute_profile.prefetch_pool_wait_us;
            aggregate_profile.prefetch_bytes += execution.compute_profile.prefetch_bytes;
            aggregate_profile.prefetch_hit_bytes += execution.compute_profile.prefetch_hit_bytes;
            aggregate_profile.prefetch_miss_bytes += execution.compute_profile.prefetch_miss_bytes;
            aggregate_profile.prefetch_hit_requests +=
                execution.compute_profile.prefetch_hit_requests;
            aggregate_profile.prefetch_miss_requests +=
                execution.compute_profile.prefetch_miss_requests;
            aggregate_profile.read_staging_peak_bytes = aggregate_profile
                .read_staging_peak_bytes
                .max(execution.compute_profile.read_staging_peak_bytes);
            aggregate_profile.read_pool_capacity_bytes = aggregate_profile
                .read_pool_capacity_bytes
                .max(execution.compute_profile.read_pool_capacity_bytes);
            aggregate_profile.index_peak_memory_bytes = aggregate_profile
                .index_peak_memory_bytes
                .max(execution.compute_profile.index_peak_memory_bytes);
            aggregate_profile.index_phase_peak_memory_bytes = aggregate_profile
                .index_phase_peak_memory_bytes
                .max(execution.compute_profile.index_phase_peak_memory_bytes);
            aggregate_profile.index_shared_retained_bytes = aggregate_profile
                .index_shared_retained_bytes
                .max(execution.compute_profile.index_shared_retained_bytes);
            aggregate_profile.device_write_bytes += execution.write_profile.device_write_bytes;
            aggregate_profile.host_write_bytes += execution.write_profile.host_write_bytes;
            aggregate_profile.write_fragment_count += execution.write_profile.write_fragment_count;
            aggregate_profile.write_device_fragment_count +=
                execution.write_profile.write_device_fragment_count;
            aggregate_profile.write_host_fragment_count +=
                execution.write_profile.write_host_fragment_count;
            aggregate_profile.write_slab_count += execution.write_profile.write_slab_count;
            aggregate_profile.write_slab_payload_bytes +=
                execution.write_profile.write_slab_payload_bytes;
            aggregate_profile.write_slab_physical_bytes +=
                execution.write_profile.write_slab_physical_bytes;
            aggregate_profile.write_pool_wait_us += execution.write_profile.write_pool_wait_us;
            aggregate_profile.write_event_wait_us += execution.write_profile.write_event_wait_us;
            aggregate_profile.write_gds_queue_us += execution.write_profile.write_gds_queue_us;
            aggregate_profile.write_gds_service_us += execution.write_profile.write_gds_service_us;
            aggregate_profile.write_outstanding_peak_bytes = aggregate_profile
                .write_outstanding_peak_bytes
                .max(execution.write_profile.write_outstanding_peak_bytes);
            aggregate_profile.write_staging_peak_bytes = aggregate_profile
                .write_staging_peak_bytes
                .max(execution.write_profile.write_staging_peak_bytes);
            aggregate_profile.write_pool_capacity_bytes = aggregate_profile
                .write_pool_capacity_bytes
                .max(execution.write_profile.write_pool_capacity_bytes);
            aggregate_profile.gds_read += execution.compute_profile.gds_read;
            aggregate_profile.gds_write += execution.write_profile.gds_write;
            aggregate_profile.io_cache_misses += execution.compute_profile.io_cache_misses;
            info!(
                task_id,
                partition_ordinal = execution.ordinal,
                partition_level = ?task.planned.partition_level,
                merge_mode = ?task.planned.merge_mode,
                estimated_rows = task.planned.estimated_rows,
                safe_memory_bytes = task.planned.safe_memory_bytes,
                source_range_count = task.selections.len(),
                output_rows = execution.result.num_rows,
                read_stage_ms = execution.read_profile.total_ms,
                input_materialize_ms = execution.compute_profile.input_materialize_ms,
                compute_ms = execution.compute_profile.total_ms,
                encode_ms = execution.compute_profile.encode_ms,
                index_build_ms = execution.compute_profile.index_build_ms,
                index_owned_peak_bytes = execution.compute_profile.index_peak_memory_bytes,
                index_phase_peak_memory_bytes = execution
                    .compute_profile
                    .index_phase_peak_memory_bytes,
                index_actual_peak_memory_bytes,
                index_shared_retained_bytes = execution
                    .compute_profile
                    .index_shared_retained_bytes,
                write_ms = execution.write_profile.total_ms,
                nominal_working_set_bytes = task.planned.nominal_working_set_bytes,
                predicted_memory_bytes = task.planned.predicted_memory_bytes,
                compute_peak_memory_bytes,
                current_prefetch_bytes,
                next_prefetch_bytes,
                actual_peak_memory_bytes,
                physical_read_bytes = execution.compute_profile.physical_read_bytes,
                reused_read_bytes = execution.compute_profile.reused_read_bytes,
                gds_read_bytes = execution.compute_profile.gds_read_bytes,
                read_gds_service_us = execution.compute_profile.read_gds_service_us,
                read_request_elapsed_us = execution.compute_profile.read_request_elapsed_us,
                read_event_wait_us = execution.compute_profile.read_event_wait_us,
                read_pool_wait_us = execution.compute_profile.read_pool_wait_us,
                read_logical_request_count = execution.compute_profile.read_logical_request_count,
                read_physical_chunk_count = execution.compute_profile.read_physical_chunk_count,
                prefetch_gds_service_us = execution.compute_profile.prefetch_gds_service_us,
                demand_gds_service_us = execution.compute_profile.demand_gds_service_us,
                prefetch_bytes = execution.compute_profile.prefetch_bytes,
                prefetch_hit_bytes = execution.compute_profile.prefetch_hit_bytes,
                prefetch_miss_bytes = execution.compute_profile.prefetch_miss_bytes,
                prefetch_hit_requests = execution.compute_profile.prefetch_hit_requests,
                prefetch_miss_requests = execution.compute_profile.prefetch_miss_requests,
                device_write_bytes = execution.write_profile.device_write_bytes,
                host_write_bytes = execution.write_profile.host_write_bytes,
                gds_read = execution.compute_profile.gds_read,
                gds_write = execution.write_profile.gds_write,
                io_cache_misses = execution.compute_profile.io_cache_misses,
                read_start_us = execution.read_interval.start_us,
                read_end_us = execution.read_interval.end_us,
                compute_start_us = execution.compute_interval.start_us,
                compute_end_us = execution.compute_interval.end_us,
                write_start_us = execution.write_interval.start_us,
                write_end_us = execution.write_interval.end_us,
                "Executed GPU compaction partition"
            );
            let memory_model_mode = match task.planned.merge_mode {
                partition::MergeMode::MergeFree => memory_model::MemoryModelMode::MergeFree,
                partition::MergeMode::MergeRequired => memory_model::MemoryModelMode::MergeRequired,
            };
            let admission = task.memory_model;
            let index_nominal = admission
                .index_enabled()
                .then_some(task.planned.index_nominal_working_set_bytes);
            partition_profiles.push(GpuPartitionExecutionProfile {
                ordinal: execution.ordinal,
                output_file_id: task.output_file_id.to_string(),
                planned_key_range_start: task
                    .planned
                    .key_range
                    .start
                    .as_ref()
                    .map(|boundary| bytes_to_hex(&boundary.pk)),
                planned_key_range_end: task
                    .planned
                    .key_range
                    .end
                    .as_ref()
                    .map(|boundary| bytes_to_hex(&boundary.pk)),
                selected_row_groups: task
                    .selections
                    .iter()
                    .map(|range| {
                        (
                            range.input_index,
                            range.row_group_start,
                            range.row_group_count,
                            range.row_offset,
                            range.num_rows,
                        )
                    })
                    .collect(),
                selected_io_ranges: task
                    .byte_ranges
                    .iter()
                    .map(|range| {
                        (
                            range.input_index,
                            range.offset,
                            range.length,
                            range.host_memory,
                        )
                    })
                    .collect(),
                planned_partition_mode: match task.planned.execution_mode {
                    partition::ExecutionMode::InMemory => "in_memory",
                    partition::ExecutionMode::Streaming { .. } => "streaming",
                },
                read_reservation_count: task.read_reservation_count,
                planned_model_version: task.model_version,
                admission_model_version: task.model_version,
                planned_model_coefficients: task.memory_model.coefficients(),
                admission_model_coefficients: admission.coefficients(),
                admission_predicted_compute_bytes: admission
                    .compute_predicted_bytes(
                        memory_model_mode,
                        task.planned.nominal_working_set_bytes,
                        index_nominal,
                    )
                    .unwrap_or(u64::MAX),
                admission_safe_compute_bytes: admission
                    .compute_safe_bytes(
                        memory_model_mode,
                        task.planned.nominal_working_set_bytes,
                        index_nominal,
                    )
                    .unwrap_or(u64::MAX),
                partition_level: match task.planned.partition_level {
                    partition::PartitionLevel::RowGroup => "row_group",
                    partition::PartitionLevel::Page => "page",
                },
                merge_mode: match task.planned.merge_mode {
                    partition::MergeMode::MergeFree => "merge_free",
                    partition::MergeMode::MergeRequired => "merge_required",
                },
                execution_path: match execution.compute_profile.execution_path {
                    1 => "concat_dedup",
                    2 => "packed_merge",
                    4 => "packed_sort",
                    _ => "full_sort",
                },
                index_enabled: build_tag_inverted_index,
                inverted_index_available: execution.result.available_index_mask
                    & GPU_INDEX_INVERTED
                    != 0,
                source_file_count: task
                    .selections
                    .iter()
                    .map(|selection| selection.input_index)
                    .collect::<BTreeSet<_>>()
                    .len(),
                estimated_rows: task.planned.estimated_rows,
                estimated_uncompressed_bytes: task.planned.estimated_uncompressed_bytes,
                metadata_compressed_bytes: partition_compressed_bytes(
                    &task.planned,
                    &parquet_metadata,
                ),
                output_rows: execution.result.num_rows,
                output_primary_keys: execution.result.num_series,
                output_file_size_bytes: execution.result.parquet_file_size,
                index_file_size_bytes: execution.result.index_file_size,
                index_export_ms: execution.index_export_ms,
                index_gpu_host_build_and_write_ms: execution.index_gpu_host_build_and_write_ms,
                index_cpu_build_from_sst_ms: execution.index_cpu_build_from_sst_ms,
                index_export_bytes: execution.index_export_bytes,
                index_value_entry_count: execution.index_value_entry_count,
                index_key_segment_pair_count: execution.index_key_segment_pair_count,
                nominal_working_set_bytes: task.planned.nominal_working_set_bytes,
                memory_lambda_ppm: task.memory_model.lambda_ppm(memory_model_mode),
                index_nominal_working_set_bytes: task.planned.index_nominal_working_set_bytes,
                index_memory_lambda_ppm: task.memory_model.index_lambda_ppm,
                predicted_memory_bytes: task.planned.predicted_memory_bytes,
                index_predicted_memory_bytes: task.planned.index_predicted_memory_bytes,
                safe_memory_bytes: task.planned.safe_memory_bytes,
                compute_peak_memory_bytes,
                merge_peak_memory_bytes: execution.compute_profile.merge_peak_memory_bytes,
                merge_actual_peak_memory_bytes,
                partition_working_set_peak_bytes: compute_peak_memory_bytes
                    .saturating_add(current_prefetch_bytes),
                index_peak_memory_bytes: execution.compute_profile.index_peak_memory_bytes,
                index_phase_peak_memory_bytes: execution
                    .compute_profile
                    .index_phase_peak_memory_bytes,
                index_gpu_build_ms: execution.compute_profile.index_build_ms,
                index_shared_retained_bytes: execution.compute_profile.index_shared_retained_bytes,
                next_prefetch_bytes,
                next_reserved_bytes: next_prefetch_bytes,
                next_read_completed_before_compute_end: execution.next_read_completed,
                actual_peak_memory_bytes,
                failed_allocation_bytes: execution.compute_profile.failed_allocation_bytes,
                source_range_count: task.selections.len(),
                read_start_us: execution.read_interval.start_us,
                read_end_us: execution.read_interval.end_us,
                read_queue_wait_us: execution.read_interval.queue_wait_us,
                compute_start_us: execution.compute_interval.start_us,
                compute_end_us: execution.compute_interval.end_us,
                compute_queue_wait_us: execution.compute_interval.queue_wait_us,
                write_start_us: execution.write_interval.start_us,
                write_end_us: execution.write_interval.end_us,
                write_queue_wait_us: execution.write_interval.queue_wait_us,
                input_materialize_ms: execution.compute_profile.input_materialize_ms,
                dict_ms: execution.compute_profile.dict_ms,
                sort_ms: execution.compute_profile.sort_ms,
                dedup_ms: execution.compute_profile.dedup_ms,
                materialize_ms: execution.compute_profile.materialize_ms,
                index_build_ms: execution.compute_profile.index_build_ms,
                encode_ms: execution.compute_profile.encode_ms,
                read_host_pread_ms: execution.read_profile.read_host_pread_ms,
                write_open_ms: execution.write_profile.write_open_ms,
                write_wait_ms: execution.write_profile.write_wait_ms,
                write_fsync_ms: execution.write_profile.write_fsync_ms,
                physical_read_bytes: execution.compute_profile.physical_read_bytes,
                reused_read_bytes: execution.compute_profile.reused_read_bytes,
                gds_read_bytes: execution.compute_profile.gds_read_bytes,
                host_read_bytes: execution.compute_profile.host_read_bytes,
                host_reused_read_bytes: execution.compute_profile.host_reused_read_bytes,
                device_reused_read_bytes: execution.compute_profile.device_reused_read_bytes,
                read_gds_service_us: execution.compute_profile.read_gds_service_us,
                read_request_elapsed_us: execution.compute_profile.read_request_elapsed_us,
                read_event_wait_us: execution.compute_profile.read_event_wait_us,
                read_pool_wait_us: execution.compute_profile.read_pool_wait_us,
                read_logical_request_count: execution.compute_profile.read_logical_request_count,
                read_physical_chunk_count: execution.compute_profile.read_physical_chunk_count,
                read_d2d_bytes: execution.compute_profile.read_d2d_bytes,
                read_pool_capacity_bytes: execution.compute_profile.read_pool_capacity_bytes,
                prefetch_gds_service_us: execution.compute_profile.prefetch_gds_service_us,
                demand_gds_service_us: execution.compute_profile.demand_gds_service_us,
                prefetch_pool_wait_us: execution.compute_profile.prefetch_pool_wait_us,
                prefetch_bytes: execution.compute_profile.prefetch_bytes,
                prefetch_hit_bytes: execution.compute_profile.prefetch_hit_bytes,
                prefetch_miss_bytes: execution.compute_profile.prefetch_miss_bytes,
                prefetch_hit_requests: execution.compute_profile.prefetch_hit_requests,
                prefetch_miss_requests: execution.compute_profile.prefetch_miss_requests,
                device_write_bytes: execution.write_profile.device_write_bytes,
                host_write_bytes: execution.write_profile.host_write_bytes,
                read_staging_peak_bytes: execution.compute_profile.read_staging_peak_bytes,
                write_staging_peak_bytes: execution.write_profile.write_staging_peak_bytes,
                write_fragment_count: execution.write_profile.write_fragment_count,
                write_device_fragment_count: execution.write_profile.write_device_fragment_count,
                write_host_fragment_count: execution.write_profile.write_host_fragment_count,
                write_slab_count: execution.write_profile.write_slab_count,
                write_slab_payload_bytes: execution.write_profile.write_slab_payload_bytes,
                write_slab_physical_bytes: execution.write_profile.write_slab_physical_bytes,
                write_slab_fill_ratio: if execution.write_profile.write_slab_count == 0 {
                    0.0
                } else {
                    execution.write_profile.write_slab_payload_bytes as f64
                        / (execution.write_profile.write_slab_count as f64
                            * GDS_WRITE_SLAB_BYTES as f64)
                },
                write_pool_wait_us: execution.write_profile.write_pool_wait_us,
                write_event_wait_us: execution.write_profile.write_event_wait_us,
                write_gds_queue_us: execution.write_profile.write_gds_queue_us,
                write_gds_service_us: execution.write_profile.write_gds_service_us,
                write_outstanding_peak_bytes: execution.write_profile.write_outstanding_peak_bytes,
                write_pool_capacity_bytes: execution.write_profile.write_pool_capacity_bytes,
            });
            if execution.outputs_written == 0 {
                continue;
            }

            let file_meta = FileMeta {
                region_id,
                file_id: task.output_file_id,
                time_range: (
                    Timestamp::new(
                        execution.result.min_ts,
                        Self::time_unit_from_i32(execution.result.ts_unit),
                    ),
                    Timestamp::new(
                        execution.result.max_ts,
                        Self::time_unit_from_i32(execution.result.ts_unit),
                    ),
                ),
                level: output.output_level,
                file_size: execution.result.parquet_file_size,
                available_indexes: Self::available_indexes_from_mask(
                    execution.result.available_index_mask,
                ),
                index_file_size: execution.result.index_file_size,
                index_file_id: None,
                num_rows: execution.result.num_rows,
                num_row_groups: execution.result.num_row_groups,
                sequence: max_sequence,
                partition_expr: partition_expr.clone(),
                num_series: execution.result.num_series,
            };
            output_object_paths.push(task.object_path.clone());
            output_files.push(file_meta);
        }

        drop(inputs);
        drop(input_cstrs);
        for (file_meta, object_path) in output_files.iter().zip(&output_object_paths) {
            let parquet_metadata = match MetadataLoader::new(
                compaction_region.access_layer.object_store().clone(),
                object_path,
                file_meta.file_size,
            )
            .load()
            .await
            {
                Ok(metadata) => metadata,
                Err(error) => {
                    cleanup_partition_tasks(&partition_tasks);
                    return Err(error);
                }
            };
            compaction_region.cache_manager.put_parquet_meta_data(
                RegionFileId::new(region_id, file_meta.file_id),
                Arc::new(parquet_metadata),
            );
        }

        aggregate_profile.total_ms = execution_start.elapsed().as_millis() as i64;
        info!(
            task_id,
            partition_count = partition_tasks.len(),
            execution_elapsed_us,
            physical_read_bytes = aggregate_profile.physical_read_bytes,
            reused_read_bytes = aggregate_profile.reused_read_bytes,
            gds_read_bytes = aggregate_profile.gds_read_bytes,
            read_gds_service_us = aggregate_profile.read_gds_service_us,
            read_request_elapsed_us = aggregate_profile.read_request_elapsed_us,
            read_event_wait_us = aggregate_profile.read_event_wait_us,
            read_pool_wait_us = aggregate_profile.read_pool_wait_us,
            read_logical_request_count = aggregate_profile.read_logical_request_count,
            read_physical_chunk_count = aggregate_profile.read_physical_chunk_count,
            prefetch_gds_service_us = aggregate_profile.prefetch_gds_service_us,
            demand_gds_service_us = aggregate_profile.demand_gds_service_us,
            prefetch_hit_requests = aggregate_profile.prefetch_hit_requests,
            prefetch_miss_requests = aggregate_profile.prefetch_miss_requests,
            device_write_bytes = aggregate_profile.device_write_bytes,
            host_write_bytes = aggregate_profile.host_write_bytes,
            io_cache_misses = aggregate_profile.io_cache_misses,
            index_build_ms = aggregate_profile.index_build_ms,
            index_owned_peak_bytes = aggregate_profile.index_peak_memory_bytes,
            index_phase_peak_memory_bytes = aggregate_profile.index_phase_peak_memory_bytes,
            index_shared_retained_bytes = aggregate_profile.index_shared_retained_bytes,
            execution_mode = ?execution_mode,
            "Completed GPU partition execution"
        );
        let profile = RustGpuCompactionProfile {
            total_ms: aggregate_profile.total_ms,
            read_ms: aggregate_profile.read_ms,
            dict_ms: aggregate_profile.dict_ms,
            sort_ms: aggregate_profile.sort_ms,
            dedup_ms: aggregate_profile.dedup_ms,
            materialize_ms: aggregate_profile.materialize_ms,
            index_build_ms: aggregate_profile.index_build_ms,
            write_ms: aggregate_profile.write_ms,
            other_ms: aggregate_profile.other_ms,
            bucket_count: aggregate_profile.bucket_count,
        };
        let gpu_pipeline = GpuPipelineProfile {
            read_oom_recovery_count: failed_attempts
                .iter()
                .filter(|attempt| attempt.reason == "read_cuda_oom")
                .count(),
            failed_attempts,
            merge_algorithm: gpu_config.merge_algorithm,
            index_backend: gpu_config.index_backend,
            prefetch: !gpu_config.disable_prefetch,
            write_coalescing: !gpu_config.disable_write_coalescing,
            memory_model_initial: memory_model_snapshot.coefficients(),
            memory_model_final: snapshot().coefficients(),
            partition_mode: gpu_config.partition_mode,
            partition_packing_strategy: "adjacent_whole_components",
            memory_model: gpu_config.memory_model,
            prediction_available: true,

            execution_mode: match execution_mode {
                GpuExecutionMode::Sequential => "sequential",
                GpuExecutionMode::Pipeline => "pipeline",
            },
            planning_execution_mode: match planning_execution_mode {
                GpuExecutionMode::Sequential => "sequential",
                GpuExecutionMode::Pipeline => "pipeline",
            },
            planning_prefetch,
            elapsed_us: execution_elapsed_us,
            pipeline_started_at_unix_us,
            runtime_free_memory_bytes: runtime_free_memory,
            runtime_total_memory_bytes: runtime_total_memory,
            memory_budget_bytes: memory_budget,
            pipeline_reserve_bytes: pipeline_reserve,
            memory_headroom_bytes: memory_headroom,
            execution_memory_budget_bytes: execution_budget,
            index_memory_lambda_ppm: memory_model_snapshot.index_lambda_ppm,
            index_phase_peak_memory_bytes: aggregate_profile.index_phase_peak_memory_bytes,
            index_gpu_build_ms: aggregate_profile.index_build_ms,
            index_export_ms: aggregate_index_export_ms,
            index_gpu_host_build_and_write_ms: aggregate_index_gpu_host_build_and_write_ms,
            index_cpu_build_from_sst_ms: aggregate_index_cpu_build_from_sst_ms,
            index_export_bytes: aggregate_index_export_bytes,
            index_value_entry_count: aggregate_index_value_entry_count,
            index_key_segment_pair_count: aggregate_index_key_segment_pair_count,
            index_file_size_bytes: aggregate_index_file_size_bytes,
            read_slot_capacity_bytes: read_slot_capacity,
            write_slot_capacity_bytes: write_slot_capacity,
            read_stage_us: aggregate_read_stage_us,
            physical_read_bytes: aggregate_profile.physical_read_bytes,
            reused_read_bytes: aggregate_profile.reused_read_bytes,
            gds_read_bytes: aggregate_profile.gds_read_bytes,
            host_read_bytes: aggregate_profile.host_read_bytes,
            host_reused_read_bytes: aggregate_profile.host_reused_read_bytes,
            device_reused_read_bytes: aggregate_profile.device_reused_read_bytes,
            read_gds_service_us: aggregate_profile.read_gds_service_us,
            read_request_elapsed_us: aggregate_profile.read_request_elapsed_us,
            read_event_wait_us: aggregate_profile.read_event_wait_us,
            read_pool_wait_us: aggregate_profile.read_pool_wait_us,
            read_logical_request_count: aggregate_profile.read_logical_request_count,
            read_physical_chunk_count: aggregate_profile.read_physical_chunk_count,
            read_d2d_bytes: aggregate_profile.read_d2d_bytes,
            read_staging_peak_bytes: aggregate_profile.read_staging_peak_bytes,
            read_pool_capacity_bytes: aggregate_profile.read_pool_capacity_bytes,
            prefetch_gds_service_us: aggregate_profile.prefetch_gds_service_us,
            demand_gds_service_us: aggregate_profile.demand_gds_service_us,
            prefetch_pool_wait_us: aggregate_profile.prefetch_pool_wait_us,
            prefetch_bytes: aggregate_profile.prefetch_bytes,
            prefetch_hit_bytes: aggregate_profile.prefetch_hit_bytes,
            prefetch_miss_bytes: aggregate_profile.prefetch_miss_bytes,
            prefetch_hit_requests: aggregate_profile.prefetch_hit_requests,
            prefetch_miss_requests: aggregate_profile.prefetch_miss_requests,
            device_write_bytes: aggregate_profile.device_write_bytes,
            host_write_bytes: aggregate_profile.host_write_bytes,
            io_cache_misses: aggregate_profile.io_cache_misses,
            write_fragment_count: aggregate_profile.write_fragment_count,
            write_slab_count: aggregate_profile.write_slab_count,
            write_slab_payload_bytes: aggregate_profile.write_slab_payload_bytes,
            write_slab_physical_bytes: aggregate_profile.write_slab_physical_bytes,
            write_slab_fill_ratio: if aggregate_profile.write_slab_count == 0 {
                0.0
            } else {
                aggregate_profile.write_slab_payload_bytes as f64
                    / (aggregate_profile.write_slab_count as f64 * GDS_WRITE_SLAB_BYTES as f64)
            },
            write_pool_wait_us: aggregate_profile.write_pool_wait_us,
            write_event_wait_us: aggregate_profile.write_event_wait_us,
            write_gds_queue_us: aggregate_profile.write_gds_queue_us,
            write_gds_service_us: aggregate_profile.write_gds_service_us,
            write_outstanding_peak_bytes: aggregate_profile.write_outstanding_peak_bytes,
            write_staging_peak_bytes: aggregate_profile.write_staging_peak_bytes,
            write_pool_capacity_bytes: aggregate_profile.write_pool_capacity_bytes,
            input_open_us,
            partitions: partition_profiles,
        };
        let input_summary = CompactionInputSummary {
            file_count: output.inputs.len() as u64,
            rows: output
                .inputs
                .iter()
                .map(|file| file.meta_ref().num_rows)
                .sum(),
            bytes: output
                .inputs
                .iter()
                .map(|file| file.meta_ref().file_size)
                .sum(),
            row_groups: Some(
                output
                    .inputs
                    .iter()
                    .map(|file| file.meta_ref().num_row_groups)
                    .sum(),
            ),
            series: Some(
                output
                    .inputs
                    .iter()
                    .map(|file| file.meta_ref().num_series)
                    .sum(),
            ),
            time_min: output
                .inputs
                .iter()
                .map(|file| file.meta_ref().time_range.0.value())
                .min(),
            time_max: output
                .inputs
                .iter()
                .map(|file| file.meta_ref().time_range.1.value())
                .max(),
        };
        let output_summary = CompactionOutputSummary {
            file_count: output_files.len() as u64,
            rows: output_files.iter().map(|file| file.num_rows).sum(),
            bytes: output_files.iter().map(|file| file.file_size).sum(),
            row_groups: Some(output_files.iter().map(|file| file.num_row_groups).sum()),
            series: Some(output_files.iter().map(|file| file.num_series).sum()),
            time_min: output_files
                .iter()
                .map(|file| file.time_range.0.value())
                .min(),
            time_max: output_files
                .iter()
                .map(|file| file.time_range.1.value())
                .max(),
        };
        let timing = UnifiedCompactionTiming {
            total_ms: profile.total_ms as f64,
            read_ms: Some(aggregate_profile.read_gds_service_us as f64 / 1000.0),
            gpu_compute_ms: Some(
                (aggregate_profile.input_materialize_ms
                    + profile.dict_ms
                    + profile.sort_ms
                    + profile.dedup_ms
                    + profile.materialize_ms
                    + profile.index_build_ms
                    + aggregate_profile.encode_ms
                    + profile.other_ms) as f64,
            ),
            gpu_input_materialize_ms: Some(aggregate_profile.input_materialize_ms as f64),
            gpu_dict_ms: Some(profile.dict_ms as f64),
            gpu_sort_ms: Some(profile.sort_ms as f64),
            gpu_dedup_ms: Some(profile.dedup_ms as f64),
            gpu_materialize_ms: Some(profile.materialize_ms as f64),
            gpu_other_ms: Some(profile.other_ms as f64),
            gpu_bucket_count: Some(profile.bucket_count),
            cpu_compute_ms: None,
            cpu_merge_ms: None,
            cpu_dedup_ms: None,
            cpu_export_ms: None,
            write_ms: Some(profile.write_ms as f64),
            upload_ms: None,
            other_ms: Some(profile.other_ms as f64),
            read_source: Some("gds_service_sum"),
            gpu_compute_source: Some("profile"),
            cpu_compute_source: None,
            write_source: Some("profile"),
        };
        log_compaction_input(&ctx, &input_summary);
        log_compaction_timing(&ctx, &timing);
        log_compaction_output(&ctx, &output_summary);
        log_compaction_task_end(
            &ctx,
            &CompactionTaskEndSummary {
                status: "success",
                total_ms: Some(profile.total_ms as f64),
                input_rows: Some(input_summary.rows),
                output_rows: Some(output_summary.rows),
                warn_count: None,
                error_kind: None,
                error_stage: None,
                error_message_short: None,
            },
        );
        let mut metrics = Metrics::new(WriteType::Compaction);
        metrics.write_batch = std::time::Duration::from_millis(
            u64::try_from(profile.write_ms.max(0)).unwrap_or_default(),
        );
        metrics.observe();

        Ok(SingleOutputMergeResult {
            files: output_files,
            profile: MergeRunProfile {
                backend: backend_name,
                input_summary,
                output_summary,
                timing,
                gpu_pipeline: Some(gpu_pipeline),
                gpu_cudf: None,
                gpu_io: Some(GpuIoProfile {
                    mode: gpu_config.io_mode,
                    gds_read_bytes: Some(aggregate_profile.gds_read_bytes),
                    gds_write_bytes: Some(if aggregate_profile.gds_write != 0 {
                        aggregate_profile.write_slab_physical_bytes
                    } else {
                        0
                    }),
                    host_staged_read_bytes: Some(aggregate_profile.host_staged_read_bytes),
                    host_staged_write_bytes: Some(aggregate_profile.host_staged_write_bytes),
                }),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compaction::gpu_compactor::pipeline::tests::partition_task;

    #[test]
    fn compute_feedback_excludes_prefetch() {
        let directory = common_test_util::temp_dir::create_temp_dir("gpu-compute-feedback");
        let task = partition_task(0, directory.path());
        let mut left = memory_model::MemoryModelState::default();
        let mut right = left.clone();
        let mut profile = GpuCompactionProfile::default();
        profile.merge_peak_memory_bytes = 1_000;
        profile.index_phase_peak_memory_bytes = 500;
        observe_compute_memory(&mut left, &task, &profile);
        profile.prefetch_bytes = 1_000_000;
        observe_compute_memory(&mut right, &task, &profile);
        assert_eq!(left, right);
    }

    #[test]
    fn retry_requires_a_strictly_smaller_pk_boundary() {
        let directory = common_test_util::temp_dir::create_temp_dir("gpu-retry-boundary");
        let mut failed = partition_task(0, directory.path()).planned;
        failed.key_range.end = Some(partition::PartitionBoundary { pk: b"m".to_vec() });
        let mut candidate = failed.clone();
        assert!(reaches_failed_boundary(&candidate, &failed));
        candidate.key_range.end = Some(partition::PartitionBoundary { pk: b"g".to_vec() });
        assert!(!reaches_failed_boundary(&candidate, &failed));
        candidate.key_range.end = None;
        assert!(reaches_failed_boundary(&candidate, &failed));
        failed.key_range.end = None;
        assert!(reaches_failed_boundary(&candidate, &failed));
        candidate.key_range.end = Some(partition::PartitionBoundary { pk: b"g".to_vec() });
        assert!(!reaches_failed_boundary(&candidate, &failed));
    }

    #[test]
    fn candidate_search_finds_smaller_read_range_after_large_candidate_fails() {
        let mut search = CandidateBudgetSearch::new(100);
        let mut best = None;
        let mut iterations = 0;
        while let Some(budget) = search.next() {
            iterations += 1;
            if budget < 20 {
                search.too_small(budget);
            } else {
                let (compute, read) = if budget >= 80 { (80, 20) } else { (20, 10) };
                if compute + 2 * read <= 100 {
                    best = Some((compute, read));
                    search.too_small(budget);
                } else {
                    search.too_large(budget);
                }
            }
        }
        assert_eq!(best, Some((20, 10)));
        assert!(iterations <= 8);
    }

    #[tokio::test]
    async fn compute_oom_recovery_bounds_retries_without_changing_fixed_coefficients() {
        let directory = common_test_util::temp_dir::create_temp_dir("gpu-fixed-oom-recovery");
        let mut model = memory_model::MemoryModelState {
            free_lambda_ppm: 8 * memory_model::RATIO_SCALE,
            merge_lambda_ppm: 8 * memory_model::RATIO_SCALE,
            index_lambda_ppm: 8 * memory_model::RATIO_SCALE,
        };
        let original_model = model.clone();
        let snapshot = memory_model::MemoryModelSnapshot::fixed_raw(&model, true);
        let mut state = PartitionExecutionState {
            cursor: partition::PartitionCursor::empty(),

            tasks: Vec::new(),
            single_partition: None,
            last_failure: None,
            last_read_failure: None,
            compute_oom_recovery: None,
            model_version: 0,
        };
        let checkpoint = state.cursor.checkpoint();
        for (attempt, input_bytes) in [1_000, 800, 640, 512].into_iter().enumerate() {
            let mut task = partition_task(0, directory.path());
            task.memory_model = snapshot;
            task.planned.estimated_uncompressed_bytes = input_bytes;
            task.planned.key_range.end = Some(partition::PartitionBoundary {
                pk: vec![b'z' - attempt as u8],
            });
            state.tasks.push(Arc::new(task));
            let retry = state.retry_allocation_failure(
                PartitionAllocationFailure {
                    ordinal: 0,
                    current_bytes: 16_000,
                    requested_bytes: 1_000,
                    index_phase: attempt % 2 == 0,
                },
                0,
                &mut model,
                false,
            );
            if attempt < 3 {
                assert_eq!(retry, Some(0));
                assert_eq!(
                    state.recovery_input_limit(checkpoint),
                    Some(input_bytes * 4 / 5)
                );
            } else {
                assert_eq!(retry, None);
            }
            assert_eq!(model, original_model);
        }

        // A new input start is not restricted by the failed task's local cap.
        let planner = partition::PartitionPlanner::new(
            partition::PartitionPlannerConfig {
                memory_budget: 1_000_000,
            },
            None,
        )
        .unwrap();
        let groups = partition_task(1, directory.path()).planned.row_groups;
        let mut cursor = planner.cursor(groups).unwrap();
        planner
            .next_partition(&mut cursor, snapshot)
            .await
            .unwrap()
            .unwrap();
        assert_ne!(cursor.checkpoint(), checkpoint);
        assert_eq!(state.recovery_input_limit(cursor.checkpoint()), None);
        assert_eq!(
            model,
            memory_model::MemoryModelState {
                free_lambda_ppm: 8_000_000,
                merge_lambda_ppm: 8_000_000,
                index_lambda_ppm: 8_000_000,
            }
        );
    }

    #[tokio::test]
    async fn allocation_recovery_keeps_completed_outputs_and_rejects_repeated_input() {
        let directory = common_test_util::temp_dir::create_temp_dir("gpu-partition-rewind");
        let mut tasks = (0..3)
            .map(|ordinal| partition_task(ordinal, directory.path()))
            .collect::<Vec<_>>();
        let groups = tasks
            .iter()
            .flat_map(|task| task.planned.row_groups.clone())
            .collect();
        let planner = partition::PartitionPlanner::new(
            partition::PartitionPlannerConfig { memory_budget: 10 },
            None,
        )
        .unwrap();
        let mut cursor = planner.cursor(groups).unwrap();
        let mut snapshot = tasks[0].memory_model;
        snapshot.free_lambda_ppm = memory_model::RATIO_SCALE;
        snapshot.free_aux_bytes_per_row = 0;
        snapshot.safety_numerator = 1;
        snapshot.safety_denominator = 1;
        for task in &mut tasks {
            task.checkpoint = cursor.checkpoint();
            task.planned = planner
                .next_partition(&mut cursor, snapshot)
                .await
                .unwrap()
                .unwrap();
            task.end_checkpoint = cursor.checkpoint();
            for path in [
                &task.local_path,
                &task.temporary_path,
                &task.index_local_path,
            ] {
                std::fs::write(path, b"output").unwrap();
            }
        }
        let failed_checkpoint = tasks[1].checkpoint;
        let failed_start = tasks[1].planned.key_range.start.clone();
        let all_tasks = tasks.into_iter().map(Arc::new).collect::<Vec<_>>();
        let mut state = PartitionExecutionState {
            cursor,
            tasks: all_tasks.clone(),
            single_partition: None,
            last_failure: None,
            last_read_failure: None,
            compute_oom_recovery: None,
            model_version: 0,
        };
        let failure = PartitionAllocationFailure {
            ordinal: 1,
            current_bytes: 200,
            requested_bytes: 100,
            index_phase: false,
        };
        let mut model = memory_model::MemoryModelState::default();
        assert_eq!(
            state.retry_allocation_failure(failure, 1, &mut model, true),
            Some(1)
        );
        assert_eq!(model.free_lambda_ppm, 30 * memory_model::RATIO_SCALE);
        assert_eq!(model.merge_lambda_ppm, memory_model::COLD_MERGE_LAMBDA_PPM);
        assert_eq!(state.tasks.len(), 1);
        assert_eq!(state.cursor.checkpoint(), failed_checkpoint);
        for (ordinal, task) in all_tasks.iter().enumerate() {
            for path in [
                &task.local_path,
                &task.temporary_path,
                &task.index_local_path,
            ] {
                assert_eq!(Path::new(path).exists(), ordinal == 0);
            }
        }
        let resumed = planner
            .next_partition(&mut state.cursor, snapshot)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(resumed.key_range.start, failed_start);
        state.tasks.extend(all_tasks[1..].iter().cloned());
        assert_eq!(
            state.retry_allocation_failure(failure, 1, &mut model, true),
            None
        );
        assert_eq!(state.tasks.len(), 3);
    }

    #[tokio::test]
    async fn same_range_read_retry_restores_the_original_end_checkpoint() {
        let directory = common_test_util::temp_dir::create_temp_dir("gpu-read-retry-cursor");
        let initial_tasks = (0..3)
            .map(|ordinal| partition_task(ordinal, directory.path()))
            .collect::<Vec<_>>();
        let groups = initial_tasks
            .iter()
            .flat_map(|task| task.planned.row_groups.clone())
            .collect();
        let mut snapshot = initial_tasks[0].memory_model;
        snapshot.free_lambda_ppm = memory_model::RATIO_SCALE;
        snapshot.merge_lambda_ppm = memory_model::RATIO_SCALE;
        snapshot.free_aux_bytes_per_row = 0;
        snapshot.merge_aux_bytes_per_row = 0;
        snapshot.safety_numerator = 1;
        snapshot.safety_denominator = 1;
        let planner = partition::PartitionPlanner::new(
            partition::PartitionPlannerConfig { memory_budget: 10 },
            None,
        )
        .unwrap()
        .with_memory_model(snapshot);
        let mut cursor = planner.cursor(groups).unwrap();
        let start_checkpoint = cursor.checkpoint();
        let planned = planner
            .next_partition(&mut cursor, snapshot)
            .await
            .unwrap()
            .unwrap();
        let end_checkpoint = cursor.checkpoint();
        let failed_range = planned.key_range.clone();
        assert_ne!(start_checkpoint, end_checkpoint);

        let mut failed_task = partition_task(0, directory.path());
        failed_task.planned = planned;
        failed_task.checkpoint = start_checkpoint;
        failed_task.end_checkpoint = end_checkpoint;
        failed_task.memory_model = snapshot;
        let failed_task = Arc::new(failed_task);
        let mut state = PartitionExecutionState {
            cursor,
            tasks: vec![Arc::clone(&failed_task)],
            single_partition: None,
            last_failure: None,
            last_read_failure: None,
            compute_oom_recovery: None,
            model_version: 0,
        };
        assert_eq!(
            state.retry_read_failure(
                super::super::pipeline::PartitionReadAllocationFailure {
                    ordinal: 0,
                    requested_bytes: 100,
                },
                0,
            ),
            Some(0)
        );
        assert_eq!(state.cursor.checkpoint(), start_checkpoint);

        let retry_task = state.last_read_failure.as_ref().unwrap();
        assert_eq!(retry_task.planned.key_range, failed_range);
        state.cursor.restore(retry_task.end_checkpoint);
        assert_eq!(state.cursor.checkpoint(), end_checkpoint);
        let next = planner
            .next_partition(&mut state.cursor, snapshot)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(next.key_range.start, failed_range.end);
        assert_ne!(next.key_range.start, failed_range.start);
    }
}
