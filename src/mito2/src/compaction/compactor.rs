// Copyright 2023 Greptime Team
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::num::NonZero;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use api::v1::region::compact_request;
use common_meta::key::SchemaMetadataManagerRef;
use common_telemetry::{info, warn};
use common_time::TimeToLive;
use either::Either;
use object_store::manager::ObjectStoreManagerRef;
use partition::expr::PartitionExpr;
use serde::{Deserialize, Serialize};
use snafu::{OptionExt, ResultExt};
use store_api::metadata::RegionMetadataRef;
use store_api::region_request::PathType;
use store_api::storage::{FileId, RegionId};

use crate::access_layer::{
    AccessLayer, AccessLayerRef, Metrics, OperationType, SstWriteRequest, WriteType,
};
use crate::cache::{CacheManager, CacheManagerRef};
use crate::compaction::picker::{PickerOutput, new_picker};
use crate::compaction::{CompactionOutput, CompactionSstReaderBuilder, find_ttl};
use crate::config::{IndexBuildMode, MitoConfig};
use crate::error::{
    EmptyRegionDirSnafu, InvalidPartitionExprSnafu, JoinSnafu, ObjectStoreNotFoundSnafu, Result,
};
use crate::manifest::action::{RegionEdit, RegionMetaAction, RegionMetaActionList};
use crate::manifest::manager::{RegionManifestManager, RegionManifestOptions, RemoveFileOptions};
use crate::manifest::storage::manifest_compress_type;
use crate::metrics;
use crate::read::{CompactionTraceCollector, FlatSource, Source};
use crate::region::opener::new_manifest_dir;
use crate::region::options::{IndexOptions, MergeMode, RegionOptions};
use crate::region::version::VersionRef;
use crate::region::{ManifestContext, RegionLeaderState, RegionRoleState};
use crate::schedule::scheduler::LocalScheduler;
use crate::sst::FormatType;
use crate::sst::file::{FileMeta, IndexType};
use crate::sst::file_purger::LocalFilePurger;
use crate::sst::index::IndexOutput;
use crate::sst::index::intermediate::IntermediateManager;
use crate::sst::index::puffin_manager::PuffinManagerFactory;
use crate::sst::location::region_dir_from_table_dir;
use crate::sst::parquet::WriteOptions;
use crate::sst::version::{SstVersion, SstVersionRef};

/// Region version for compaction that does not hold memtables.
#[derive(Clone)]
pub struct CompactionVersion {
    /// Metadata of the region.
    ///
    /// Altering metadata isn't frequent, storing metadata in Arc to allow sharing
    /// metadata and reuse metadata when creating a new `Version`.
    pub(crate) metadata: RegionMetadataRef,
    /// Options of the region.
    pub(crate) options: RegionOptions,
    /// SSTs of the region.
    pub(crate) ssts: SstVersionRef,
    /// Inferred compaction time window.
    pub(crate) compaction_time_window: Option<Duration>,
}

impl From<VersionRef> for CompactionVersion {
    fn from(value: VersionRef) -> Self {
        Self {
            metadata: value.metadata.clone(),
            options: value.options.clone(),
            ssts: value.ssts.clone(),
            compaction_time_window: value.compaction_time_window,
        }
    }
}

/// CompactionRegion represents a region that needs to be compacted.
/// It's the subset of MitoRegion.
#[derive(Clone)]
pub struct CompactionRegion {
    pub region_id: RegionId,
    pub task_id: u64,
    pub region_options: RegionOptions,

    pub(crate) engine_config: Arc<MitoConfig>,
    pub(crate) region_metadata: RegionMetadataRef,
    pub(crate) cache_manager: CacheManagerRef,
    /// Access layer to get the table path and path type.
    pub access_layer: AccessLayerRef,
    pub(crate) manifest_ctx: Arc<ManifestContext>,
    pub(crate) current_version: CompactionVersion,
    pub(crate) file_purger: Option<Arc<LocalFilePurger>>,
    pub(crate) ttl: Option<TimeToLive>,

    /// Controls the parallelism of this compaction task. Default is 1.
    ///
    /// The parallel is inside this compaction task, not across different compaction tasks.
    /// It can be different windows of the same compaction task or something like this.
    pub max_parallelism: usize,
}

/// OpenCompactionRegionRequest represents the request to open a compaction region.
#[derive(Debug, Clone)]
pub struct OpenCompactionRegionRequest {
    pub region_id: RegionId,
    pub table_dir: String,
    pub path_type: PathType,
    pub region_options: RegionOptions,
    pub max_parallelism: usize,
}

/// Open a compaction region from a compaction request.
/// It's simple version of RegionOpener::open().
pub async fn open_compaction_region(
    req: &OpenCompactionRegionRequest,
    mito_config: &MitoConfig,
    object_store_manager: ObjectStoreManagerRef,
    ttl_provider: Either<TimeToLive, SchemaMetadataManagerRef>,
) -> Result<CompactionRegion> {
    let object_store = {
        let name = &req.region_options.storage;
        if let Some(name) = name {
            object_store_manager
                .find(name)
                .with_context(|| ObjectStoreNotFoundSnafu {
                    object_store: name.clone(),
                })?
        } else {
            object_store_manager.default_object_store()
        }
    };

    let access_layer = {
        let puffin_manager_factory = PuffinManagerFactory::new(
            &mito_config.index.aux_path,
            mito_config.index.staging_size.as_bytes(),
            Some(mito_config.index.write_buffer_size.as_bytes() as _),
            mito_config.index.staging_ttl,
        )
        .await?;
        let intermediate_manager =
            IntermediateManager::init_fs(mito_config.index.aux_path.clone()).await?;

        Arc::new(AccessLayer::new(
            &req.table_dir,
            req.path_type,
            object_store.clone(),
            puffin_manager_factory,
            intermediate_manager,
        ))
    };

    let manifest_manager = {
        let region_manifest_options = RegionManifestOptions {
            manifest_dir: new_manifest_dir(&region_dir_from_table_dir(
                &req.table_dir,
                req.region_id,
                req.path_type,
            )),
            object_store: object_store.clone(),
            compress_type: manifest_compress_type(mito_config.compress_manifest),
            checkpoint_distance: mito_config.manifest_checkpoint_distance,
            remove_file_options: RemoveFileOptions {
                keep_count: mito_config.experimental_manifest_keep_removed_file_count,
                keep_ttl: mito_config.experimental_manifest_keep_removed_file_ttl,
            },
        };

        RegionManifestManager::open(
            region_manifest_options,
            Default::default(),
            Default::default(),
        )
        .await?
        .context(EmptyRegionDirSnafu {
            region_id: req.region_id,
            region_dir: &region_dir_from_table_dir(&req.table_dir, req.region_id, req.path_type),
        })?
    };

    let manifest = manifest_manager.manifest();
    let region_metadata = manifest.metadata.clone();
    let manifest_ctx = Arc::new(ManifestContext::new(
        manifest_manager,
        RegionRoleState::Leader(RegionLeaderState::Writable),
    ));

    let file_purger = {
        let purge_scheduler = Arc::new(LocalScheduler::new(mito_config.max_background_purges));
        Arc::new(LocalFilePurger::new(
            purge_scheduler.clone(),
            access_layer.clone(),
            None,
        ))
    };

    let current_version = {
        let mut ssts = SstVersion::new();
        ssts.add_files(file_purger.clone(), manifest.files.values().cloned());
        CompactionVersion {
            metadata: region_metadata.clone(),
            options: req.region_options.clone(),
            ssts: Arc::new(ssts),
            compaction_time_window: manifest.compaction_time_window,
        }
    };

    let ttl = match ttl_provider {
        // Use the specified ttl.
        Either::Left(ttl) => ttl,
        // Get the ttl from the schema metadata manager.
        Either::Right(schema_metadata_manager) => find_ttl(
            req.region_id.table_id(),
            current_version.options.ttl,
            &schema_metadata_manager,
        )
        .await
        .unwrap_or_else(|e| {
            warn!(e; "Failed to get ttl for region: {}", region_metadata.region_id);
            TimeToLive::default()
        }),
    };

    Ok(CompactionRegion {
        region_id: req.region_id,
        task_id: next_compaction_task_log_id(),
        region_options: req.region_options.clone(),
        engine_config: Arc::new(mito_config.clone()),
        region_metadata: region_metadata.clone(),
        cache_manager: Arc::new(CacheManager::default()),
        access_layer,
        manifest_ctx,
        current_version,
        file_purger: Some(file_purger),
        ttl: Some(ttl),
        max_parallelism: req.max_parallelism,
    })
}

impl CompactionRegion {
    /// Get the file purger of the compaction region.
    pub fn file_purger(&self) -> Option<Arc<LocalFilePurger>> {
        self.file_purger.clone()
    }

    /// Stop the file purger scheduler of the compaction region.
    pub async fn stop_purger_scheduler(&self) -> Result<()> {
        if let Some(file_purger) = &self.file_purger {
            file_purger.stop_scheduler().await
        } else {
            Ok(())
        }
    }
}

/// `[MergeOutput]` represents the output of merging SST files.
#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct MergeOutput {
    pub files_to_add: Vec<FileMeta>,
    pub files_to_remove: Vec<FileMeta>,
    pub compaction_time_window: Option<i64>,
}

impl MergeOutput {
    pub fn is_empty(&self) -> bool {
        self.files_to_add.is_empty() && self.files_to_remove.is_empty()
    }

    pub fn input_file_size(&self) -> u64 {
        self.files_to_remove.iter().map(|f| f.file_size).sum()
    }

    pub fn output_file_size(&self) -> u64 {
        self.files_to_add.iter().map(|f| f.file_size).sum()
    }
}

static COMPACTION_TASK_LOG_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy)]
pub(crate) struct CpuCompactionProfile {
    pub total_ms: f64,
    pub read_ms: f64,
    pub merge_ms: f64,
    pub dedup_ms: f64,
    pub write_ms: f64,
    pub upload_parquet_ms: f64,
    pub upload_puffin_ms: f64,
    pub other_ms: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct GpuCompactionProfile {
    pub total_ms: i64,
    pub read_ms: i64,
    pub dict_ms: i64,
    pub sort_ms: i64,
    pub dedup_ms: i64,
    pub materialize_ms: i64,
    pub index_build_ms: i64,
    pub write_ms: i64,
    pub other_ms: i64,
    pub bucket_count: i64,
}

pub(crate) const COMPACTION_LOG_SCHEMA_VERSION: u32 = 2;

#[derive(Debug, Clone, Copy)]
pub(crate) struct CompactionLogContext {
    pub task_id: u64,
    pub shard_id: u64,
    pub region_id: u64,
    pub backend: &'static str,
    pub level: Option<u8>,
    pub merge_mode: &'static str,
    pub flat_format: bool,
    pub filter_deleted: bool,
    pub append_mode: bool,
}

impl CompactionLogContext {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        task_id: u64,
        shard_id: u64,
        region_id: u64,
        backend: &'static str,
        level: Option<u8>,
        merge_mode: MergeMode,
        flat_format: bool,
        filter_deleted: bool,
        append_mode: bool,
    ) -> Self {
        Self {
            task_id,
            shard_id,
            region_id,
            backend,
            level,
            merge_mode: merge_mode_name(merge_mode),
            flat_format,
            filter_deleted,
            append_mode,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct CompactionInputSummary {
    pub file_count: u64,
    pub rows: u64,
    pub bytes: u64,
    pub row_groups: Option<u64>,
    pub series: Option<u64>,
    pub time_min: Option<i64>,
    pub time_max: Option<i64>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct CompactionOutputSummary {
    pub file_count: u64,
    pub rows: u64,
    pub bytes: u64,
    pub row_groups: Option<u64>,
    pub series: Option<u64>,
    pub time_min: Option<i64>,
    pub time_max: Option<i64>,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct UnifiedCompactionTiming {
    pub total_ms: f64,
    pub read_ms: Option<f64>,
    pub gpu_compute_ms: Option<f64>,
    pub gpu_input_materialize_ms: Option<f64>,
    pub gpu_dict_ms: Option<f64>,
    pub gpu_sort_ms: Option<f64>,
    pub gpu_dedup_ms: Option<f64>,
    pub gpu_materialize_ms: Option<f64>,
    pub gpu_other_ms: Option<f64>,
    pub gpu_bucket_count: Option<i64>,
    pub cpu_compute_ms: Option<f64>,
    pub cpu_merge_ms: Option<f64>,
    pub cpu_dedup_ms: Option<f64>,
    pub cpu_export_ms: Option<f64>,
    pub write_ms: Option<f64>,
    pub upload_ms: Option<f64>,
    pub other_ms: Option<f64>,
    pub read_source: Option<&'static str>,
    pub gpu_compute_source: Option<&'static str>,
    pub cpu_compute_source: Option<&'static str>,
    pub write_source: Option<&'static str>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuPartitionExecutionProfile {
    pub ordinal: usize,
    pub output_file_id: String,
    pub planned_key_range_start: Option<String>,
    pub planned_key_range_end: Option<String>,
    /// (input, first row group, row group count, row offset, row count).
    pub selected_row_groups: Vec<(usize, u32, u32, u64, u64)>,
    /// (input, file offset, byte length, host-memory flag).
    pub selected_io_ranges: Vec<(usize, u64, u64, u8)>,
    pub planned_partition_mode: &'static str,
    /// Number of Read buffers reserved when this task was planned.
    pub read_reservation_count: u64,
    pub planned_model_version: u64,
    pub admission_model_version: u64,
    pub planned_model_coefficients: crate::config::GpuMemoryModelCoefficients,
    pub admission_model_coefficients: crate::config::GpuMemoryModelCoefficients,
    pub admission_predicted_compute_bytes: u64,
    pub admission_safe_compute_bytes: u64,
    pub partition_level: &'static str,
    pub merge_mode: &'static str,
    /// Actual merge branch, independent of the planner's semantic merge label.
    pub execution_path: &'static str,
    pub index_enabled: bool,
    pub inverted_index_available: bool,
    pub source_file_count: usize,
    pub estimated_rows: u64,
    pub estimated_uncompressed_bytes: u64,
    /// Sum of selected row-group column compressed sizes; unknown for page tasks.
    pub metadata_compressed_bytes: Option<u64>,
    pub output_rows: u64,
    pub output_primary_keys: u64,
    pub output_file_size_bytes: u64,
    pub index_file_size_bytes: u64,
    pub index_export_ms: f64,
    pub index_gpu_host_build_and_write_ms: f64,
    pub index_cpu_build_from_sst_ms: f64,
    pub index_export_bytes: u64,
    pub index_value_entry_count: Option<u64>,
    pub index_key_segment_pair_count: Option<u64>,
    pub nominal_working_set_bytes: u64,
    pub memory_lambda_ppm: u64,
    pub index_nominal_working_set_bytes: u64,
    pub index_memory_lambda_ppm: u64,
    pub predicted_memory_bytes: u64,
    pub index_predicted_memory_bytes: u64,
    pub safe_memory_bytes: u64,
    pub compute_peak_memory_bytes: u64,
    /// Compute peak before index construction, including shared PK mappings.
    pub merge_peak_memory_bytes: u64,
    /// Merge phase peak including all shared allocations still resident.
    pub merge_actual_peak_memory_bytes: u64,
    /// Compute allocation peak plus this task's resident prefetch buffer. Fixed
    /// staging pools and other partitions are excluded.
    pub partition_working_set_peak_bytes: u64,
    pub index_peak_memory_bytes: u64,
    pub index_phase_peak_memory_bytes: u64,
    pub index_gpu_build_ms: i64,
    pub index_shared_retained_bytes: u64,
    /// Next Read reservation at Compute completion, potentially still in flight.
    pub next_prefetch_bytes: u64,
    pub next_reserved_bytes: u64,
    pub next_read_completed_before_compute_end: bool,
    pub actual_peak_memory_bytes: u64,
    pub failed_allocation_bytes: u64,
    pub source_range_count: usize,
    pub read_start_us: u64,
    pub read_end_us: u64,
    pub read_queue_wait_us: u64,
    pub compute_start_us: u64,
    pub compute_end_us: u64,
    pub compute_queue_wait_us: u64,
    pub write_start_us: u64,
    pub write_end_us: u64,
    pub write_queue_wait_us: u64,
    pub input_materialize_ms: i64,
    pub dict_ms: i64,
    pub sort_ms: i64,
    pub dedup_ms: i64,
    pub materialize_ms: i64,
    pub index_build_ms: i64,
    pub encode_ms: i64,
    pub read_host_pread_ms: i64,
    pub write_open_ms: i64,
    pub write_wait_ms: i64,
    pub write_fsync_ms: i64,
    pub physical_read_bytes: u64,
    pub reused_read_bytes: u64,
    pub gds_read_bytes: u64,
    pub host_read_bytes: u64,
    pub host_reused_read_bytes: u64,
    pub device_reused_read_bytes: u64,
    pub read_gds_service_us: i64,
    pub read_request_elapsed_us: i64,
    pub read_event_wait_us: i64,
    pub read_pool_wait_us: i64,
    pub read_logical_request_count: u64,
    pub read_physical_chunk_count: u64,
    pub read_d2d_bytes: u64,
    pub read_pool_capacity_bytes: u64,
    pub prefetch_gds_service_us: i64,
    pub demand_gds_service_us: i64,
    pub prefetch_pool_wait_us: i64,
    pub prefetch_bytes: u64,
    pub prefetch_hit_bytes: u64,
    pub prefetch_miss_bytes: u64,
    pub prefetch_hit_requests: u64,
    pub prefetch_miss_requests: u64,
    pub device_write_bytes: u64,
    pub host_write_bytes: u64,
    pub read_staging_peak_bytes: u64,
    pub write_staging_peak_bytes: u64,
    pub write_fragment_count: u64,
    pub write_device_fragment_count: u64,
    pub write_host_fragment_count: u64,
    pub write_slab_count: u64,
    pub write_slab_payload_bytes: u64,
    pub write_slab_physical_bytes: u64,
    pub write_slab_fill_ratio: f64,
    pub write_pool_wait_us: i64,
    pub write_event_wait_us: i64,
    pub write_gds_queue_us: i64,
    pub write_gds_service_us: i64,
    pub write_outstanding_peak_bytes: u64,
    pub write_pool_capacity_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuPartitionFailedAttempt {
    pub reason: &'static str,
    pub ordinal: usize,
    pub elapsed_us: u64,
    pub checkpoint: String,
    pub planned_key_range: String,
    pub read_reservation_count: u64,
    pub planned_model_version: u64,
    pub admission_model_version: u64,
    pub planned_model_coefficients: crate::config::GpuMemoryModelCoefficients,
    pub admission_model_coefficients: crate::config::GpuMemoryModelCoefficients,
    pub planned_predicted_compute_bytes: u64,
    pub predicted_compute_bytes: u64,
    pub safe_compute_bytes: u64,
    pub current_read_bytes: u64,
    pub next_reserved_bytes: u64,
    pub failed_current_bytes: Option<u64>,
    pub failed_requested_bytes: Option<u64>,
    pub model_coefficients_before_retry: Option<crate::config::GpuMemoryModelCoefficients>,
    pub model_coefficients_after_retry: Option<crate::config::GpuMemoryModelCoefficients>,
    pub allocation_updated_coefficient: Option<&'static str>,
    pub allocation_nominal_bytes: Option<u64>,
    pub allocation_observed_bytes: Option<u64>,
    pub allocation_lambda_lower_bound_ppm: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuCudfPartitionProfile {
    /// Half-open range of encoded primary-key values; absent bounds are unbounded.
    pub start_pk: Option<Vec<u8>>,
    pub end_pk: Option<Vec<u8>>,
    pub row_groups: Vec<(usize, u32)>,
    pub uncompressed_input_bytes: u64,
    pub compressed_input_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuCudfProfile {
    pub memory_budget_bytes: u64,
    pub target_input_bytes: u64,
    pub partitions: Vec<GpuCudfPartitionProfile>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuIoProfile {
    pub mode: crate::config::GpuIoMode,
    pub gds_read_bytes: Option<u64>,
    pub gds_write_bytes: Option<u64>,
    pub host_staged_read_bytes: Option<u64>,
    pub host_staged_write_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuPipelineProfile {
    pub failed_attempts: Vec<GpuPartitionFailedAttempt>,
    pub read_oom_recovery_count: usize,
    pub merge_algorithm: crate::config::GpuMergeAlgorithm,
    pub index_backend: crate::config::GpuIndexBackend,
    pub prefetch: bool,
    pub write_coalescing: bool,
    pub memory_model_initial: crate::config::GpuMemoryModelCoefficients,
    pub memory_model_final: crate::config::GpuMemoryModelCoefficients,
    pub partition_mode: crate::config::GpuPartitionMode,
    pub partition_packing_strategy: &'static str,
    pub memory_model: crate::config::GpuMemoryModelMode,
    pub prediction_available: bool,
    pub execution_mode: &'static str,
    pub planning_execution_mode: &'static str,
    pub planning_prefetch: bool,
    pub elapsed_us: u64,
    /// Unix timestamp anchor for the elapsed axis used by partition stage intervals.
    pub pipeline_started_at_unix_us: Option<u64>,
    pub runtime_free_memory_bytes: u64,
    pub runtime_total_memory_bytes: u64,
    pub memory_budget_bytes: u64,
    pub pipeline_reserve_bytes: u64,
    pub memory_headroom_bytes: u64,
    pub execution_memory_budget_bytes: u64,
    pub index_memory_lambda_ppm: u64,
    pub index_phase_peak_memory_bytes: u64,
    pub index_gpu_build_ms: i64,
    pub index_export_ms: f64,
    pub index_gpu_host_build_and_write_ms: f64,
    pub index_cpu_build_from_sst_ms: f64,
    pub index_export_bytes: u64,
    pub index_value_entry_count: Option<u64>,
    pub index_key_segment_pair_count: Option<u64>,
    pub index_file_size_bytes: u64,
    pub read_slot_capacity_bytes: u64,
    pub write_slot_capacity_bytes: u64,
    pub read_stage_us: u64,
    pub physical_read_bytes: u64,
    pub reused_read_bytes: u64,
    pub gds_read_bytes: u64,
    pub host_read_bytes: u64,
    pub host_reused_read_bytes: u64,
    pub device_reused_read_bytes: u64,
    pub read_gds_service_us: i64,
    pub read_request_elapsed_us: i64,
    pub read_event_wait_us: i64,
    pub read_pool_wait_us: i64,
    pub read_logical_request_count: u64,
    pub read_physical_chunk_count: u64,
    pub read_d2d_bytes: u64,
    pub read_staging_peak_bytes: u64,
    pub read_pool_capacity_bytes: u64,
    pub prefetch_gds_service_us: i64,
    pub demand_gds_service_us: i64,
    pub prefetch_pool_wait_us: i64,
    pub prefetch_bytes: u64,
    pub prefetch_hit_bytes: u64,
    pub prefetch_miss_bytes: u64,
    pub prefetch_hit_requests: u64,
    pub prefetch_miss_requests: u64,
    pub device_write_bytes: u64,
    pub host_write_bytes: u64,
    pub io_cache_misses: i64,
    pub write_fragment_count: u64,
    pub write_slab_count: u64,
    pub write_slab_payload_bytes: u64,
    pub write_slab_physical_bytes: u64,
    pub write_slab_fill_ratio: f64,
    pub write_pool_wait_us: i64,
    pub write_event_wait_us: i64,
    pub write_gds_queue_us: i64,
    pub write_gds_service_us: i64,
    pub write_outstanding_peak_bytes: u64,
    pub write_staging_peak_bytes: u64,
    pub write_pool_capacity_bytes: u64,
    pub input_open_us: u64,
    pub partitions: Vec<GpuPartitionExecutionProfile>,
}

#[derive(Debug, Clone)]
pub(crate) struct MergeRunProfile {
    pub backend: &'static str,
    pub input_summary: CompactionInputSummary,
    pub output_summary: CompactionOutputSummary,
    pub timing: UnifiedCompactionTiming,
    pub gpu_pipeline: Option<GpuPipelineProfile>,
    pub gpu_io: Option<GpuIoProfile>,
    pub gpu_cudf: Option<GpuCudfProfile>,
}

#[derive(Debug, Clone)]
pub(crate) struct SingleOutputMergeResult {
    pub files: Vec<FileMeta>,
    pub profile: MergeRunProfile,
}

#[derive(Debug, Clone)]
pub(crate) struct CompactionWarningRecord {
    pub code: &'static str,
    pub stage: &'static str,
    pub detail: &'static str,
    pub file_idx: Option<u64>,
    pub row_group_idx: Option<u64>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct CompactionTaskEndSummary {
    pub status: &'static str,
    pub total_ms: Option<f64>,
    pub input_rows: Option<u64>,
    pub output_rows: Option<u64>,
    pub warn_count: Option<u64>,
    pub error_kind: Option<&'static str>,
    pub error_stage: Option<&'static str>,
    pub error_message_short: Option<String>,
}

fn merge_mode_name(mode: MergeMode) -> &'static str {
    match mode {
        MergeMode::LastRow => "last_row",
        MergeMode::LastNonNull => "last_non_null",
    }
}

pub(crate) fn next_compaction_task_log_id() -> u64 {
    COMPACTION_TASK_LOG_ID.fetch_add(1, Ordering::Relaxed)
}

pub(crate) fn log_compaction_task_start(ctx: &CompactionLogContext, input_file_count: u64) {
    info!(
        schema_version = COMPACTION_LOG_SCHEMA_VERSION,
        event = "compaction_task_start",
        task_id = ctx.task_id,
        shard_id = ctx.shard_id,
        region_id = ctx.region_id,
        backend = ctx.backend,
        level = ctx.level,
        merge_mode = ctx.merge_mode,
        flat_format = ctx.flat_format,
        filter_deleted = ctx.filter_deleted,
        append_mode = ctx.append_mode,
        input_file_count,
        "compaction task start"
    );
}

/// Log compaction input summary.
pub(crate) fn log_compaction_input(ctx: &CompactionLogContext, summary: &CompactionInputSummary) {
    info!(
        schema_version = COMPACTION_LOG_SCHEMA_VERSION,
        event = "compaction_input",
        task_id = ctx.task_id,
        shard_id = ctx.shard_id,
        region_id = ctx.region_id,
        backend = ctx.backend,
        level = ctx.level,
        merge_mode = ctx.merge_mode,
        flat_format = ctx.flat_format,
        filter_deleted = ctx.filter_deleted,
        append_mode = ctx.append_mode,
        input_file_count = summary.file_count,
        input_rows = summary.rows,
        input_bytes = summary.bytes,
        input_row_groups = summary.row_groups,
        input_series = summary.series,
        input_time_min = summary.time_min,
        input_time_max = summary.time_max,
        "compaction input"
    );
}

pub(crate) fn log_compaction_timing(ctx: &CompactionLogContext, timing: &UnifiedCompactionTiming) {
    info!(
        schema_version = COMPACTION_LOG_SCHEMA_VERSION,
        event = "compaction_timing",
        task_id = ctx.task_id,
        shard_id = ctx.shard_id,
        region_id = ctx.region_id,
        backend = ctx.backend,
        level = ctx.level,
        merge_mode = ctx.merge_mode,
        flat_format = ctx.flat_format,
        filter_deleted = ctx.filter_deleted,
        append_mode = ctx.append_mode,
        timing_total_ms = timing.total_ms,
        timing_read_ms = timing.read_ms,
        timing_gpu_compute_ms = timing.gpu_compute_ms,
        timing_gpu_input_materialize_ms = timing.gpu_input_materialize_ms,
        timing_gpu_dict_ms = timing.gpu_dict_ms,
        timing_gpu_sort_ms = timing.gpu_sort_ms,
        timing_gpu_dedup_ms = timing.gpu_dedup_ms,
        timing_gpu_materialize_ms = timing.gpu_materialize_ms,
        timing_gpu_other_ms = timing.gpu_other_ms,
        timing_gpu_bucket_count = timing.gpu_bucket_count,
        timing_cpu_compute_ms = timing.cpu_compute_ms,
        timing_cpu_merge_ms = timing.cpu_merge_ms,
        timing_cpu_dedup_ms = timing.cpu_dedup_ms,
        timing_cpu_export_ms = timing.cpu_export_ms,
        timing_write_ms = timing.write_ms,
        timing_upload_ms = timing.upload_ms,
        timing_other_ms = timing.other_ms,
        timing_read_source = timing.read_source,
        timing_gpu_compute_source = timing.gpu_compute_source,
        timing_cpu_compute_source = timing.cpu_compute_source,
        timing_write_source = timing.write_source,
        "compaction timing"
    );
}

/// Log compaction output summary.
pub(crate) fn log_compaction_output(ctx: &CompactionLogContext, summary: &CompactionOutputSummary) {
    info!(
        schema_version = COMPACTION_LOG_SCHEMA_VERSION,
        event = "compaction_output",
        task_id = ctx.task_id,
        shard_id = ctx.shard_id,
        region_id = ctx.region_id,
        backend = ctx.backend,
        level = ctx.level,
        merge_mode = ctx.merge_mode,
        flat_format = ctx.flat_format,
        filter_deleted = ctx.filter_deleted,
        append_mode = ctx.append_mode,
        output_file_count = summary.file_count,
        output_rows = summary.rows,
        output_bytes = summary.bytes,
        output_row_groups = summary.row_groups,
        output_series = summary.series,
        output_time_min = summary.time_min,
        output_time_max = summary.time_max,
        "compaction output"
    );
}

pub(crate) fn log_compaction_warning(
    ctx: &CompactionLogContext,
    warning: &CompactionWarningRecord,
) {
    warn!(
        schema_version = COMPACTION_LOG_SCHEMA_VERSION,
        event = "compaction_warning",
        task_id = ctx.task_id,
        shard_id = ctx.shard_id,
        region_id = ctx.region_id,
        backend = ctx.backend,
        level = ctx.level,
        merge_mode = ctx.merge_mode,
        flat_format = ctx.flat_format,
        filter_deleted = ctx.filter_deleted,
        append_mode = ctx.append_mode,
        warn_code = warning.code,
        warn_stage = warning.stage,
        warn_detail = warning.detail,
        warn_file_idx = warning.file_idx,
        warn_row_group_idx = warning.row_group_idx,
        "compaction warning"
    );
}

pub(crate) fn log_compaction_task_end(
    ctx: &CompactionLogContext,
    summary: &CompactionTaskEndSummary,
) {
    info!(
        schema_version = COMPACTION_LOG_SCHEMA_VERSION,
        event = "compaction_task_end",
        task_id = ctx.task_id,
        shard_id = ctx.shard_id,
        region_id = ctx.region_id,
        backend = ctx.backend,
        level = ctx.level,
        merge_mode = ctx.merge_mode,
        flat_format = ctx.flat_format,
        filter_deleted = ctx.filter_deleted,
        append_mode = ctx.append_mode,
        task_status = summary.status,
        timing_total_ms = summary.total_ms,
        input_rows = summary.input_rows,
        output_rows = summary.output_rows,
        warn_count = summary.warn_count,
        error_kind = summary.error_kind,
        error_stage = summary.error_stage,
        error_message_short = summary.error_message_short.as_deref(),
        "compaction task end"
    );
}

/// Log a single SST file's index build outcome.
///
/// `path` records which build path produced the index, e.g.:
/// - `cpu_inline` — built inline by the parquet writer during CPU compaction
/// - `gpu_tag_grouped` — built from in-memory tag-grouped buffers exported by GPU compaction
/// - `cpu_rebuild_from_sst` — built post-hoc by re-reading the just-written SST on CPU
/// - `async_skipped` — index build deferred to async background task
/// - `disabled` — no indexer was constructed (config / no indexed columns)
///
/// `elapsed_ms` is the wall-clock time spent in the index build step itself.
#[allow(clippy::too_many_arguments)]
pub(crate) fn log_index_build(
    task_id: u64,
    region_id: u64,
    file_id: FileId,
    backend: &'static str,
    path: &'static str,
    build_type: &'static str,
    elapsed_ms: f64,
    output: &IndexOutput,
) {
    let available = output
        .build_available_indexes()
        .iter()
        .map(|i| match i {
            IndexType::InvertedIndex => "inverted",
            IndexType::FulltextIndex => "fulltext",
            IndexType::BloomFilterIndex => "bloom_filter",
        })
        .collect::<Vec<_>>()
        .join(",");
    info!(
        schema_version = COMPACTION_LOG_SCHEMA_VERSION,
        event = "index_build",
        task_id,
        region_id,
        file_id = %file_id,
        backend,
        index_path = path,
        index_build_type = build_type,
        index_elapsed_ms = elapsed_ms,
        index_available = %available,
        "index build"
    );
}

pub(crate) fn has_inverted_indexed_columns(
    metadata: &RegionMetadataRef,
    index_options: &IndexOptions,
) -> bool {
    !metadata
        .inverted_indexed_column_ids(index_options.inverted_index.ignore_column_ids.iter())
        .is_empty()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn log_compaction_shard<TInput, TProfile, TOutput>(
    backend: &'static str,
    task_id: u64,
    shard_id: u64,
    region_id: u64,
    flat_format: bool,
    output_level: u8,
    input_files: &TInput,
    profile: &TProfile,
    output_files: &TOutput,
) where
    TInput: std::fmt::Debug,
    TProfile: std::fmt::Debug,
    TOutput: std::fmt::Debug,
{
    info!(
        task_id,
        shard_id,
        backend,
        region_id,
        flat_format,
        output_level,
        input_files = ?input_files,
        profile = ?profile,
        output_files = ?output_files,
        "compaction shard summary"
    );
}

/// Compactor is the trait that defines the compaction logic.
#[async_trait::async_trait]
pub trait Compactor: Send + Sync + 'static {
    /// Merge SST files for a region.
    async fn merge_ssts(
        &self,
        compaction_region: &CompactionRegion,
        picker_output: PickerOutput,
    ) -> Result<MergeOutput>;

    /// Update the manifest after merging SST files.
    async fn update_manifest(
        &self,
        compaction_region: &CompactionRegion,
        merge_output: MergeOutput,
    ) -> Result<RegionEdit>;

    /// Execute compaction for a region.
    async fn compact(
        &self,
        compaction_region: &CompactionRegion,
        compact_request_options: compact_request::Options,
    ) -> Result<()>;
}

/// DefaultCompactor is the default implementation of Compactor.
pub struct DefaultCompactor;

impl DefaultCompactor {
    /// Merge a single compaction output into SST files.
    pub(crate) async fn merge_single_output(
        compaction_region: CompactionRegion,
        output: CompactionOutput,
        shard_id: u64,
        write_opts: WriteOptions,
    ) -> Result<SingleOutputMergeResult> {
        let t_total_start = std::time::Instant::now();
        let task_id = compaction_region.task_id;
        let region_id = compaction_region.region_id;
        let storage = compaction_region.region_options.storage.clone();
        let index_options = compaction_region
            .current_version
            .options
            .index_options
            .clone();
        let append_mode = compaction_region.current_version.options.append_mode;
        let merge_mode = compaction_region.current_version.options.merge_mode();
        let flat_format = compaction_region
            .region_options
            .sst_format
            .map(|format| format == FormatType::Flat)
            .unwrap_or(
                compaction_region
                    .engine_config
                    .default_experimental_flat_format,
            );

        let index_config = compaction_region.engine_config.index.clone();
        let cpu_index_path = if index_config.build_mode == IndexBuildMode::Sync {
            "cpu_inline"
        } else {
            "async_skipped"
        };
        let inverted_index_config = compaction_region.engine_config.inverted_index.clone();
        let fulltext_index_config = compaction_region.engine_config.fulltext_index.clone();
        let bloom_filter_index_config = compaction_region.engine_config.bloom_filter_index.clone();
        let has_inverted_index_columns =
            has_inverted_indexed_columns(&compaction_region.region_metadata, &index_options);

        let max_sequence = output
            .inputs
            .iter()
            .map(|f| f.meta_ref().sequence)
            .max()
            .flatten();
        let input_files = &output.inputs;
        let t_read_prepare_start = std::time::Instant::now();
        let builder = CompactionSstReaderBuilder {
            metadata: compaction_region.region_metadata.clone(),
            sst_layer: compaction_region.access_layer.clone(),
            inputs: &output.inputs,
            append_mode,
            filter_deleted: output.filter_deleted,
            time_range: output.output_time_range,
            merge_mode,
        };
        let trace_collector = Arc::new(CompactionTraceCollector::default());
        let source = if flat_format {
            let reader = builder
                .build_flat_sst_reader(Some(trace_collector.clone()))
                .await?;
            Either::Right(FlatSource::Stream(reader))
        } else {
            let reader = builder
                .build_sst_reader(Some(trace_collector.clone()))
                .await?;
            Either::Left(Source::Reader(reader))
        };
        let read_prepare_ms = t_read_prepare_start.elapsed().as_secs_f64() * 1000.0;

        let mut metrics = Metrics::new(WriteType::Compaction);
        let region_metadata = compaction_region.region_metadata.clone();
        let t_write_start = std::time::Instant::now();
        let sst_infos = compaction_region
            .access_layer
            .write_sst(
                SstWriteRequest {
                    op_type: OperationType::Compact,
                    metadata: region_metadata.clone(),
                    source,
                    cache_manager: compaction_region.cache_manager.clone(),
                    storage,
                    max_sequence: max_sequence.map(NonZero::get),
                    index_options,
                    index_config,
                    inverted_index_config,
                    fulltext_index_config,
                    bloom_filter_index_config,
                },
                &write_opts,
                &mut metrics,
            )
            .await?;
        let write_sst_ms = t_write_start.elapsed().as_secs_f64() * 1000.0;
        let trace_snapshot = trace_collector.snapshot();
        let read_inner_ms = trace_snapshot.read.as_secs_f64() * 1000.0;
        let merge_ms = trace_snapshot.merge.as_secs_f64() * 1000.0;
        let dedup_ms = trace_snapshot.dedup.as_secs_f64() * 1000.0;
        let read_ms = read_prepare_ms + read_inner_ms;
        let update_index_ms = metrics.update_index.as_secs_f64() * 1000.0;
        let upload_parquet_ms = metrics.upload_parquet.as_secs_f64() * 1000.0;
        let upload_puffin_ms = metrics.upload_puffin.as_secs_f64() * 1000.0;
        let write_batch_ms = metrics.write_batch.as_secs_f64() * 1000.0;

        // write = actual parquet encoding time (measured inside ParquetWriter)
        let write_ms = write_batch_ms;

        // other = everything in write_sst() not captured by trace or write_batch:
        // async gaps, convert_batch, stats.update, loop overhead, etc.
        let other_ms = (write_sst_ms
            - read_inner_ms
            - merge_ms
            - dedup_ms
            - write_batch_ms
            - update_index_ms
            - upload_parquet_ms
            - upload_puffin_ms)
            .max(0.0);
        // Convert partition expression once outside the map
        let partition_expr = match &region_metadata.partition_expr {
            None => None,
            Some(json_str) if json_str.is_empty() => None,
            Some(json_str) => PartitionExpr::from_json_str(json_str).with_context(|_| {
                InvalidPartitionExprSnafu {
                    expr: json_str.clone(),
                }
            })?,
        };

        let per_file_index_ms = if sst_infos.is_empty() {
            0.0
        } else {
            update_index_ms / sst_infos.len() as f64
        };
        let output_files = sst_infos
            .into_iter()
            .map(|sst_info| {
                let index_path = if !has_inverted_index_columns {
                    "disabled"
                } else {
                    cpu_index_path
                };
                let index_elapsed_ms = if !has_inverted_index_columns {
                    0.0
                } else {
                    per_file_index_ms
                };
                log_index_build(
                    task_id,
                    region_id.as_u64(),
                    sst_info.file_id,
                    "cpu",
                    index_path,
                    "Compact",
                    index_elapsed_ms,
                    &sst_info.index_metadata,
                );
                FileMeta {
                    region_id,
                    file_id: sst_info.file_id,
                    time_range: sst_info.time_range,
                    level: output.output_level,
                    file_size: sst_info.file_size,
                    available_indexes: sst_info.index_metadata.build_available_indexes(),
                    index_file_size: sst_info.index_metadata.file_size,
                    index_file_id: None,
                    num_rows: sst_info.num_rows as u64,
                    num_row_groups: sst_info.num_row_groups,
                    sequence: max_sequence,
                    partition_expr: partition_expr.clone(),
                    num_series: sst_info.num_series,
                }
            })
            .collect::<Vec<_>>();
        metrics.observe();
        let total_ms = t_total_start.elapsed().as_secs_f64() * 1000.0;
        let profile = CpuCompactionProfile {
            total_ms,
            read_ms,
            merge_ms,
            dedup_ms,
            write_ms,
            upload_parquet_ms,
            upload_puffin_ms,
            other_ms,
        };

        // Structured logging for CPU compaction
        let input_total_rows: u64 = output.inputs.iter().map(|f| f.meta_ref().num_rows).sum();
        let input_total_bytes: u64 = output.inputs.iter().map(|f| f.meta_ref().file_size).sum();
        let input_total_row_groups: u64 = output
            .inputs
            .iter()
            .map(|f| f.meta_ref().num_row_groups)
            .sum();
        let input_total_series: u64 = output.inputs.iter().map(|f| f.meta_ref().num_series).sum();
        let input_time_min = output
            .inputs
            .iter()
            .map(|f| f.meta_ref().time_range.0.value())
            .min();
        let input_time_max = output
            .inputs
            .iter()
            .map(|f| f.meta_ref().time_range.1.value())
            .max();
        let output_total_rows: u64 = output_files.iter().map(|f| f.num_rows).sum();
        let output_total_bytes: u64 = output_files.iter().map(|f| f.file_size).sum();
        let output_total_series: u64 = output_files.iter().map(|f| f.num_series).sum();
        let output_time_min = output_files.iter().map(|f| f.time_range.0.value()).min();
        let output_time_max = output_files.iter().map(|f| f.time_range.1.value()).max();
        let ctx = CompactionLogContext::new(
            task_id,
            shard_id,
            region_id.as_u64(),
            "cpu",
            Some(output.output_level),
            merge_mode,
            flat_format,
            output.filter_deleted,
            append_mode,
        );
        log_compaction_task_start(&ctx, output.inputs.len() as u64);

        log_compaction_input(
            &ctx,
            &CompactionInputSummary {
                file_count: output.inputs.len() as u64,
                rows: input_total_rows,
                bytes: input_total_bytes,
                row_groups: Some(input_total_row_groups),
                series: Some(input_total_series),
                time_min: input_time_min,
                time_max: input_time_max,
            },
        );
        let timing = UnifiedCompactionTiming {
            total_ms: profile.total_ms,
            read_ms: Some(profile.read_ms),
            gpu_compute_ms: None,
            gpu_input_materialize_ms: None,
            gpu_dict_ms: None,
            gpu_sort_ms: None,
            gpu_dedup_ms: None,
            gpu_materialize_ms: None,
            gpu_other_ms: None,
            gpu_bucket_count: None,
            cpu_compute_ms: Some(profile.merge_ms + profile.dedup_ms),
            cpu_merge_ms: Some(profile.merge_ms),
            cpu_dedup_ms: Some(profile.dedup_ms),
            cpu_export_ms: None,
            write_ms: Some(profile.write_ms),
            upload_ms: Some(profile.upload_parquet_ms + profile.upload_puffin_ms),
            other_ms: Some(profile.other_ms),
            read_source: Some("trace"),
            gpu_compute_source: None,
            cpu_compute_source: Some("trace"),
            write_source: Some("wall"),
        };
        log_compaction_timing(&ctx, &timing);
        let output_summary = CompactionOutputSummary {
            file_count: output_files.len() as u64,
            rows: output_total_rows,
            bytes: output_total_bytes,
            row_groups: Some(output_files.iter().map(|f| f.num_row_groups).sum()),
            series: Some(output_total_series),
            time_min: output_time_min,
            time_max: output_time_max,
        };
        log_compaction_output(&ctx, &output_summary);
        log_compaction_task_end(
            &ctx,
            &CompactionTaskEndSummary {
                status: "success",
                total_ms: Some(total_ms),
                input_rows: Some(input_total_rows),
                output_rows: Some(output_total_rows),
                warn_count: None,
                error_kind: None,
                error_stage: None,
                error_message_short: None,
            },
        );

        // Keep legacy log for backward compatibility
        log_compaction_shard(
            "cpu",
            task_id,
            shard_id,
            region_id.as_u64(),
            flat_format,
            output.output_level,
            input_files,
            &profile,
            &output_files,
        );
        Ok(SingleOutputMergeResult {
            files: output_files,
            profile: MergeRunProfile {
                backend: "cpu",
                input_summary: CompactionInputSummary {
                    file_count: output.inputs.len() as u64,
                    rows: input_total_rows,
                    bytes: input_total_bytes,
                    row_groups: Some(input_total_row_groups),
                    series: Some(input_total_series),
                    time_min: input_time_min,
                    time_max: input_time_max,
                },
                output_summary,
                timing,
                gpu_pipeline: None,
                gpu_io: None,
                gpu_cudf: None,
            },
        })
    }
}

#[async_trait::async_trait]
impl Compactor for DefaultCompactor {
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
                .context(JoinSnafu)?
                .into_iter()
                .collect::<Result<Vec<SingleOutputMergeResult>>>()?;
            output_files.extend(metas.into_iter().flat_map(|result| result.files));
        }

        // In case of remote compaction, we still allow the region edit after merge to
        // clean expired ssts.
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
        // Write region edit to manifest.
        let edit = RegionEdit {
            files_to_add: merge_output.files_to_add,
            files_to_remove: merge_output.files_to_remove,
            // Use current timestamp as the edit timestamp.
            timestamp_ms: Some(chrono::Utc::now().timestamp_millis()),
            compaction_time_window: merge_output
                .compaction_time_window
                .map(|seconds| Duration::from_secs(seconds as u64)),
            flushed_entry_id: None,
            flushed_sequence: None,
            committed_sequence: None,
        };

        let action_list = RegionMetaActionList::with_action(RegionMetaAction::Edit(edit.clone()));
        // TODO: We might leak files if we fail to update manifest. We can add a cleanup task to remove them later.
        compaction_region
            .manifest_ctx
            .update_manifest(RegionLeaderState::Writable, action_list)
            .await?;

        Ok(edit)
    }

    // The default implementation of compact combines the merge_ssts and update_manifest functions.
    // Note: It's local compaction and only used for testing purpose.
    async fn compact(
        &self,
        compaction_region: &CompactionRegion,
        compact_request_options: compact_request::Options,
    ) -> Result<()> {
        let picker_output = {
            let picker_output = new_picker(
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

        metrics::COMPACTION_INPUT_BYTES.inc_by(merge_output.input_file_size() as f64);
        metrics::COMPACTION_OUTPUT_BYTES.inc_by(merge_output.output_file_size() as f64);
        self.update_manifest(compaction_region, merge_output)
            .await?;

        Ok(())
    }
}
