use std::collections::BTreeSet;
use std::ffi::{CStr, CString};
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Instant;

use ::partition::expr::PartitionExpr;
use common_error::ext::{BoxedError, PlainError};
use common_error::status_code::StatusCode;
use common_telemetry::{info, warn};
use common_time::Timestamp;
use common_time::timestamp::TimeUnit;
use datatypes::data_type::ConcreteDataType;
use gpu_compactor_sys as _;
use parquet::file::metadata::ParquetMetaData;
use snafu::{GenerateImplicitData, ResultExt};
use store_api::storage::FileId;
use tokio::sync::Semaphore;

use crate::access_layer::{Metrics, WriteType};
use crate::compaction::CompactionOutput;
use crate::compaction::compactor::{
    CompactionInputSummary, CompactionLogContext, CompactionOutputSummary, CompactionRegion,
    CompactionTaskEndSummary, CompactionWarningRecord, Compactor,
    GpuCompactionProfile as RustGpuCompactionProfile, GpuCudfPartitionProfile, GpuCudfProfile,
    GpuIoProfile, GpuPartitionExecutionProfile, GpuPartitionFailedAttempt, GpuPipelineProfile,
    MergeOutput, MergeRunProfile, SingleOutputMergeResult, UnifiedCompactionTiming,
    has_inverted_indexed_columns, log_compaction_input, log_compaction_output,
    log_compaction_shard, log_compaction_task_end, log_compaction_task_start,
    log_compaction_timing, log_compaction_warning, log_index_build,
};
use crate::compaction::picker::PickerOutput;
use crate::config::{
    GpuExecutionMode, GpuMemoryModelMode, GpuMergeBackend, GpuPartitionMode, IndexBuildMode,
};
use crate::error::{InvalidMetadataSnafu, InvalidPartitionExprSnafu, Result};
use crate::manifest::action::{RegionEdit, RegionMetaAction, RegionMetaActionList};
use crate::region::RegionLeaderState;
use crate::region::options::MergeMode;
use crate::sst::file::{FileMeta, IndexType, RegionFileId};
use crate::sst::file_purger::is_local_fs;
use crate::sst::index::{
    IndexBuildType, IndexOutput, build_indexes_from_existing_sst,
    build_tag_inverted_index_from_gpu_tag_grouped,
};
use crate::sst::parquet::WriteOptions;
use crate::sst::parquet::format::{
    parquet_row_group_pk_range, parquet_row_group_seq_range, parquet_row_group_time_range,
};
use crate::sst::parquet::metadata::MetadataLoader;
use crate::sst::{FormatType, location, to_sst_arrow_schema};

mod cudf_partition;
mod custom_executor;
mod ffi;
mod job_executor;
mod memory_model;
pub(crate) mod partition;
mod pipeline;

#[cfg(test)]
use custom_executor::{
    analytical_aux_bytes_per_row, execution_memory_budget, lower_partition_ranges,
};
pub(crate) use ffi::*;
use pipeline::*;

const GPU_ERR_BUF_LEN: usize = 1024;
const GPU_MEMORY_HEADROOM_PERCENT: u64 = 15;
const PERCENT_SCALE: u64 = 100;
static GPU_COMPACTION_PERMIT: Semaphore = Semaphore::const_new(1);
static GPU_MEMORY_MODEL: LazyLock<Mutex<memory_model::MemoryModelState>> =
    LazyLock::new(|| Mutex::new(memory_model::MemoryModelState::default()));

const GPU_INDEX_INVERTED: u32 = 1 << 0;
const GPU_INDEX_FULLTEXT: u32 = 1 << 1;

const GPU_INDEX_BLOOM: u32 = 1 << 2;

fn runtime_gpu_memory_info() -> std::result::Result<(u64, u64), String> {
    let mut free_bytes = 0;
    let mut total_bytes = 0;
    let mut err_buf = vec![0_i8; GPU_ERR_BUF_LEN];
    let status = unsafe {
        gpu_memory_info(
            &mut free_bytes,
            &mut total_bytes,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    if status != 0 {
        return Err(unsafe { CStr::from_ptr(err_buf.as_ptr()) }
            .to_string_lossy()
            .to_string());
    }
    Ok((free_bytes, total_bytes))
}

/// GPUCompactor is an alternative Compactor that delegates IO and compaction to C++/GPU.
pub struct GpuCompactor;

impl GpuCompactor {
    pub(crate) async fn merge_single_output(
        compaction_region: CompactionRegion,
        output: CompactionOutput,
        shard_id: u64,
        write_opts: WriteOptions,
    ) -> Result<SingleOutputMergeResult> {
        match compaction_region.engine_config.gpu_compactor.merge_backend {
            GpuMergeBackend::Cudf => {
                Self::merge_single_output_cudf(compaction_region, output, shard_id, write_opts)
                    .await
            }
            GpuMergeBackend::Custom => {
                Self::merge_single_output_custom(compaction_region, output, shard_id, write_opts)
                    .await
            }
        }
    }

    async fn update_manifest(
        compaction_region: &CompactionRegion,
        merge_output: MergeOutput,
    ) -> Result<RegionEdit> {
        let edit = RegionEdit {
            files_to_add: merge_output.files_to_add,
            files_to_remove: merge_output.files_to_remove,
            timestamp_ms: Some(chrono::Utc::now().timestamp_millis()),
            compaction_time_window: merge_output
                .compaction_time_window
                .map(|seconds| std::time::Duration::from_secs(seconds as u64)),
            flushed_entry_id: None,
            flushed_sequence: None,
            committed_sequence: None,
        };

        let action_list = RegionMetaActionList::with_action(RegionMetaAction::Edit(edit.clone()));
        compaction_region
            .manifest_ctx
            .update_manifest(RegionLeaderState::Writable, action_list)
            .await?;

        Ok(edit)
    }
}

#[async_trait::async_trait]
impl Compactor for GpuCompactor {
    async fn merge_ssts(
        &self,
        compaction_region: &CompactionRegion,
        mut picker_output: PickerOutput,
    ) -> Result<MergeOutput> {
        let mut futs = Vec::with_capacity(picker_output.outputs.len());
        let mut compacted_inputs =
            Vec::with_capacity(picker_output.outputs.iter().map(|o| o.inputs.len()).sum());
        let internal_parallelism = compaction_region.max_parallelism.max(1);
        let compaction_time_window = picker_output.time_window_size;

        for (shard_idx, output) in picker_output.outputs.drain(..).enumerate() {
            let inputs_to_remove: Vec<_> =
                output.inputs.iter().map(|f| f.meta_ref().clone()).collect();
            compacted_inputs.extend(inputs_to_remove.iter().cloned());
            let write_opts = WriteOptions {
                write_buffer_size: compaction_region.engine_config.sst_write_buffer_size,
                max_file_size: picker_output.max_file_size,
                ..Default::default()
            };
            futs.push(Self::merge_single_output(
                compaction_region.clone(),
                output,
                (shard_idx + 1) as u64,
                write_opts,
            ));
        }
        let mut output_files = Vec::with_capacity(futs.len());
        while !futs.is_empty() {
            let mut task_chunk = Vec::with_capacity(internal_parallelism);
            for _ in 0..internal_parallelism {
                if let Some(task) = futs.pop() {
                    task_chunk.push(common_runtime::spawn_compact(task));
                }
            }
            let metas = futures::future::try_join_all(task_chunk)
                .await
                .context(crate::error::JoinSnafu)?
                .into_iter()
                .collect::<Result<Vec<SingleOutputMergeResult>>>()?;
            output_files.extend(metas.into_iter().flat_map(|result| result.files));
        }

        let mut inputs: Vec<_> = compacted_inputs.into_iter().collect();
        inputs.extend(
            picker_output
                .expired_ssts
                .iter()
                .map(|f| f.meta_ref().clone()),
        );

        Ok(MergeOutput {
            files_to_add: output_files,
            files_to_remove: inputs,
            compaction_time_window: Some(compaction_time_window),
        })
    }

    async fn update_manifest(
        &self,
        compaction_region: &CompactionRegion,
        merge_output: MergeOutput,
    ) -> Result<RegionEdit> {
        Self::update_manifest(compaction_region, merge_output).await
    }

    async fn compact(
        &self,
        compaction_region: &CompactionRegion,
        compact_request_options: api::v1::region::compact_request::Options,
    ) -> Result<()> {
        let picker_output = {
            let picker_output = crate::compaction::picker::new_picker(
                &compact_request_options,
                &compaction_region.region_options.compaction,
                compaction_region.region_options.append_mode,
                None,
            )
            .pick(compaction_region);

            if let Some(picker_output) = picker_output {
                picker_output
            } else {
                info!(
                    "No files to compact for region_id: {}",
                    compaction_region.region_id
                );
                return Ok(());
            }
        };

        let merge_output = self.merge_ssts(compaction_region, picker_output).await?;
        if merge_output.is_empty() {
            info!(
                "No files to compact for region_id: {}",
                compaction_region.region_id
            );
            return Ok(());
        }

        crate::metrics::COMPACTION_INPUT_BYTES.inc_by(merge_output.input_file_size() as f64);
        crate::metrics::COMPACTION_OUTPUT_BYTES.inc_by(merge_output.output_file_size() as f64);
        self.update_manifest(compaction_region, merge_output)
            .await?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use common_time::Timestamp;

    use super::{
        GpuCompactor, analytical_aux_bytes_per_row, execution_memory_budget,
        lower_partition_ranges, partition,
    };
    use crate::config::{GpuMergeBackend, IndexBuildMode};

    fn test_row_group(
        file_idx: usize,
        row_group_idx: usize,
        row_offset: u64,
    ) -> partition::RowGroupMetadata {
        partition::RowGroupMetadata {
            file_idx,
            row_group_start: row_group_idx,
            row_group_count: 1,
            num_rows: 100,
            parquet_uncompressed_size: 1000,
            row_offset,
            sort_key_range: partition::SortKeyRange {
                pk_range: Some((b"a".to_vec(), b"z".to_vec())),
                time_range: (Timestamp::new_millisecond(0), Timestamp::new_millisecond(1)),
                seq_range: None,
            },
            has_override_sequence: false,
            override_sequence: 0,
        }
    }

    #[test]
    fn test_lower_page_slices_to_source_ranges() {
        let planned = partition::CompactionPartition {
            key_range: partition::PartitionKeyRange {
                start: None,
                end: None,
            },
            row_groups: vec![test_row_group(0, 0, 0), test_row_group(0, 1, 100)],
            page_row_slices: vec![
                partition::PageRowSlice {
                    page: partition::PageId {
                        file_idx: 0,
                        row_group_idx: 0,
                        page_ordinal: 1,
                    },
                    first_row_index: 60,
                    num_rows: 40,
                },
                partition::PageRowSlice {
                    page: partition::PageId {
                        file_idx: 0,
                        row_group_idx: 1,
                        page_ordinal: 0,
                    },
                    first_row_index: 0,
                    num_rows: 30,
                },
            ],
            estimated_rows: 70,
            estimated_uncompressed_bytes: 700,
            nominal_working_set_bytes: 700,
            index_nominal_working_set_bytes: 0,
            predicted_memory_bytes: 700,
            index_predicted_memory_bytes: 0,
            safe_memory_bytes: 700,
            crossing_pk_pages: 0,
            merge_mode: partition::MergeMode::MergeRequired,
            partition_level: partition::PartitionLevel::Page,
            execution_mode: partition::ExecutionMode::InMemory,
        };

        let ranges = lower_partition_ranges(&planned).unwrap();
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0].input_index, 0);
        assert_eq!(ranges[0].row_offset, 60);
        assert_eq!(ranges[0].num_rows, 70);
    }

    #[test]
    fn test_execution_memory_budget_reserves_pipeline_slots_and_headroom() {
        let gib = 1024 * 1024 * 1024;
        let (pipeline_reserve, headroom, execution_budget) =
            execution_memory_budget(8 * gib, gib, gib).unwrap();
        assert_eq!(pipeline_reserve, 2 * gib);
        assert_eq!(headroom, 1_288_490_188);
        assert_eq!(execution_budget, 5_153_960_756);
    }

    #[test]
    fn test_execution_memory_budget_rejects_fixed_reserve() {
        let gib = 1024 * 1024 * 1024;
        let error = execution_memory_budget(2 * gib - 1, gib, gib).unwrap_err();
        assert!(error.contains("must exceed the fixed pipeline reserve"));
        assert!(error.contains(&format!("budget={}", 2 * gib - 1)));
        assert!(error.contains(&format!("reserve={}", 2 * gib)));
    }

    #[test]
    fn test_execution_memory_budget_rejects_headroom_exhaustion() {
        let gib = 1024 * 1024 * 1024;
        let error = execution_memory_budget(2 * gib + 1, gib, gib).unwrap_err();
        assert!(error.contains("leaves no execution memory"));
    }

    #[test]
    fn test_analytical_auxiliary_bytes_per_row() {
        assert_eq!((4, 24), analytical_aux_bytes_per_row(8));
        assert_eq!((4, 40), analytical_aux_bytes_per_row(16));
    }

    #[test]
    fn test_should_use_sync_tag_inverted() {
        assert!(GpuCompactor::should_use_sync_tag_inverted(
            IndexBuildMode::Sync,
            GpuMergeBackend::Custom,
            true,
            true,
        ));
        assert!(!GpuCompactor::should_use_sync_tag_inverted(
            IndexBuildMode::Async,
            GpuMergeBackend::Custom,
            true,
            true,
        ));
        assert!(!GpuCompactor::should_use_sync_tag_inverted(
            IndexBuildMode::Sync,
            GpuMergeBackend::Cudf,
            true,
            true,
        ));
        assert!(!GpuCompactor::should_use_sync_tag_inverted(
            IndexBuildMode::Sync,
            GpuMergeBackend::Custom,
            false,
            true,
        ));
        assert!(!GpuCompactor::should_use_sync_tag_inverted(
            IndexBuildMode::Sync,
            GpuMergeBackend::Custom,
            true,
            false,
        ));
    }

    #[test]
    fn test_normalize_sync_tag_inverted_segment_row_count() {
        assert_eq!(
            GpuCompactor::normalize_sync_tag_inverted_segment_row_count(128, 1024).map(usize::from),
            Some(128)
        );
        assert_eq!(
            GpuCompactor::normalize_sync_tag_inverted_segment_row_count(1000, 1024)
                .map(usize::from),
            Some(1024)
        );
        assert_eq!(
            GpuCompactor::normalize_sync_tag_inverted_segment_row_count(0, 1024),
            None
        );
        assert_eq!(
            GpuCompactor::normalize_sync_tag_inverted_segment_row_count(128, 0),
            None
        );
    }
}
