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

//! Offline single-run compaction utilities for experiments.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use common_datasource::compression::CompressionType;
use common_error::ext::{BoxedError, PlainError};
use common_error::status_code::StatusCode;
use common_time::Timestamp;
use common_time::timestamp::TimeUnit;
use datafusion_expr::{col, lit};
use mito_codec::row_converter::{CompositeValues, build_primary_key_codec};
use object_store::ObjectStore;
use object_store::services::Fs;
use parquet::file::metadata::ParquetMetaData;
use parquet::file::reader::FileReader;
use parquet::file::serialized_reader::SerializedFileReader;
use parquet::file::statistics::Statistics;
use serde::Serialize;
use store_api::metadata::{RegionMetadata, RegionMetadataRef};
use store_api::region_request::PathType;
use store_api::storage::FileId;
use uuid::Uuid;

use crate::access_layer::AccessLayer;
use crate::cache::CacheManager;
use crate::compaction::CompactionOutput;
use crate::compaction::compactor::{
    CompactionInputSummary, CompactionOutputSummary, CompactionRegion, CompactionVersion,
    DefaultCompactor, GpuCudfProfile, GpuIoProfile, GpuPipelineProfile, MergeOutput,
    MergeRunProfile, SingleOutputMergeResult, UnifiedCompactionTiming, next_compaction_task_log_id,
};
use crate::compaction::gpu_compactor::GpuCompactor;
use crate::compaction::picker::PickerOutput;
use crate::config::{
    CompactorType, GpuExecutionMode, GpuIndexBackend, GpuIoMode, GpuMemoryModelCoefficients,
    GpuMemoryModelMode, GpuMergeAlgorithm, GpuMergeBackend, GpuPartitionMode, IndexBuildMode,
    MitoConfig, Mode,
};
use crate::error::{Error, Result};
use crate::manifest::manager::{RegionManifestManager, RegionManifestOptions};
use crate::read::BatchReader;
use crate::region::options::{MergeMode, RegionOptions};
use crate::region::{ManifestContext, RegionLeaderState, RegionRoleState};
use crate::sst::file::{FileHandle, FileMeta, RegionFileId};
use crate::sst::file_purger::NoopFilePurger;
use crate::sst::index::intermediate::IntermediateManager;
use crate::sst::index::inverted_index::applier::builder::InvertedIndexApplierBuilder;
use crate::sst::index::puffin_manager::PuffinManagerFactory;
use crate::sst::parquet::format::FIXED_POS_COLUMN_NUM;
use crate::sst::parquet::{PARQUET_METADATA_KEY, WriteOptions};
use crate::sst::version::{SstVersion, SstVersionRef};
use crate::sst::{FormatType, location};

macro_rules! external_err {
    ($context:expr, $err:expr) => {
        Error::External {
            source: BoxedError::new(PlainError::new($err.to_string(), StatusCode::Internal)),
            context: $context.to_string(),
            location: snafu::Location::new(file!(), line!(), column!()),
        }
    };
}

macro_rules! external_err_code {
    ($context:expr, $err:expr, $code:expr) => {
        Error::External {
            source: BoxedError::new(PlainError::new($err.to_string(), $code)),
            context: $context.to_string(),
            location: snafu::Location::new(file!(), line!(), column!()),
        }
    };
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum OfflineCompactionBaseline {
    Cpu,
    Cudf,
    Ours,
}

impl OfflineCompactionBaseline {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cudf => "cudf",
            Self::Ours => "ours",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum OfflineCompactionIndexMode {
    NoIndex,
    WithIndex,
}

#[derive(Debug, Clone)]
pub struct OfflineCompactionRequest {
    pub baseline: OfflineCompactionBaseline,
    pub input_paths: Vec<PathBuf>,
    pub index_mode: OfflineCompactionIndexMode,
    pub indexed_tag_count: Option<usize>,
    pub work_dir: Option<PathBuf>,
    pub keep_output: bool,
    pub gpu_memory_budget_bytes: Option<u64>,
    pub gpu_execution_mode: GpuExecutionMode,
    pub gpu_partition_mode: GpuPartitionMode,
    pub gpu_memory_model: GpuMemoryModelMode,
    pub gpu_io_mode: GpuIoMode,
    pub gpu_memory_model_coefficients: Option<GpuMemoryModelCoefficients>,
    pub gpu_merge_algorithm: GpuMergeAlgorithm,
    pub gpu_index_backend: GpuIndexBackend,
    pub gpu_prefetch: bool,
    pub gpu_write_coalescing: bool,
    pub gpu_plan_as_pipeline_with_prefetch: bool,
    pub verify_index_queries: bool,
}

impl OfflineCompactionRequest {
    fn validate(&self) -> Result<()> {
        if self.indexed_tag_count == Some(0)
            || (self.indexed_tag_count.is_some()
                && self.index_mode != OfflineCompactionIndexMode::WithIndex)
        {
            return Err(external_err_code!(
                "invalid indexed tag count",
                "a positive count requires with-index",
                StatusCode::InvalidArguments
            ));
        }
        if self.gpu_memory_budget_bytes == Some(0)
            || (matches!(
                self.gpu_index_backend,
                GpuIndexBackend::Standalone | GpuIndexBackend::Cpu
            ) && self.index_mode != OfflineCompactionIndexMode::WithIndex)
        {
            return Err(external_err_code!(
                "invalid GPU execution controls",
                "budget must be positive; a non-fused index backend requires with-index",
                StatusCode::InvalidArguments
            ));
        }
        if self.verify_index_queries && self.index_mode != OfflineCompactionIndexMode::WithIndex {
            return Err(external_err_code!(
                "invalid index verification request",
                "index query verification requires with-index",
                StatusCode::InvalidArguments
            ));
        }
        if self.baseline != OfflineCompactionBaseline::Ours
            && (self.gpu_execution_mode != GpuExecutionMode::Pipeline
                || self.gpu_partition_mode != GpuPartitionMode::Auto
                || self.gpu_memory_model != GpuMemoryModelMode::Online
                || self.gpu_memory_model_coefficients.is_some()
                || self.gpu_merge_algorithm != GpuMergeAlgorithm::PackedMerge
                || self.gpu_index_backend != GpuIndexBackend::Fused
                || !self.gpu_prefetch
                || !self.gpu_write_coalescing
                || self.gpu_plan_as_pipeline_with_prefetch)
        {
            return Err(external_err_code!(
                "GPU component overrides require the ours baseline",
                "unsupported GPU execution controls",
                StatusCode::InvalidArguments
            ));
        }
        if self.baseline == OfflineCompactionBaseline::Cpu && self.gpu_io_mode != GpuIoMode::Gds {
            return Err(external_err_code!(
                "GPU transport requires a GPU baseline",
                "unsupported GPU transport",
                StatusCode::InvalidArguments
            ));
        }
        if (self.gpu_memory_model == GpuMemoryModelMode::Frozen
            && self.gpu_memory_model_coefficients.is_none())
            || (self.gpu_memory_model == GpuMemoryModelMode::FixedRaw
                && self
                    .gpu_memory_model_coefficients
                    .as_ref()
                    .is_none_or(|coefficients| {
                        coefficients.free_lambda_ppm != coefficients.merge_lambda_ppm
                            || coefficients.free_lambda_ppm != coefficients.index_lambda_ppm
                    }))
            || (self.gpu_memory_model == GpuMemoryModelMode::Off
                && self.gpu_memory_model_coefficients.is_some())
            || self
                .gpu_memory_model_coefficients
                .as_ref()
                .is_some_and(|state| {
                    state.free_lambda_ppm == 0
                        || state.merge_lambda_ppm == 0
                        || state.index_lambda_ppm == 0
                })
        {
            return Err(external_err_code!(
                "invalid GPU memory model coefficients",
                "coefficients must be positive; frozen requires coefficients and off rejects them",
                StatusCode::InvalidArguments
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct OfflineCompactionSummary {
    pub file_count: u64,
    pub rows: u64,
    pub bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub row_groups: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub series: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time_min: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time_max: Option<i64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OfflineCompactionTiming {
    pub total_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub read_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_compute_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_input_materialize_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_dict_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_sort_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_dedup_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_materialize_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_other_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_bucket_count: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_compute_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_merge_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_dedup_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_export_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub write_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upload_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub other_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub read_source: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_compute_source: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_compute_source: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub write_source: Option<&'static str>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OfflineCompactionResult {
    pub baseline: OfflineCompactionBaseline,
    pub index_mode: OfflineCompactionIndexMode,
    pub backend: String,
    pub input_paths: Vec<String>,
    pub input: OfflineCompactionSummary,
    pub output: OfflineCompactionSummary,
    pub timing: OfflineCompactionTiming,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index_query_validation: Option<Vec<OfflineIndexQueryValidation>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_pipeline: Option<GpuPipelineProfile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_io: Option<GpuIoProfile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_cudf: Option<GpuCudfProfile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub work_dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub round: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OfflineIndexQueryValidation {
    pub file_id: String,
    pub column_id: u32,
    pub column_name: String,
    pub value: String,
    pub segment_row_count: usize,
    pub expected_segment_ids: Vec<u64>,
    pub matched_segment_ids: Vec<u64>,
}

pub(crate) struct OfflineCompactionEnv {
    pub(crate) compaction_region: CompactionRegion,
    pub(crate) picker_output: PickerOutput,
    _temp_dir: TempDirGuard,
}

pub(crate) struct TempDirGuard {
    path: PathBuf,
    keep: bool,
}

impl TempDirGuard {
    fn new(prefix: &str, base_dir: Option<&Path>, keep: bool) -> Result<Self> {
        let mut path = base_dir
            .map(Path::to_path_buf)
            .unwrap_or_else(std::env::temp_dir);
        fs::create_dir_all(&path).map_err(|e| {
            external_err!(format!("failed to create work dir: {}", path.display()), e)
        })?;
        path.push(format!("{}_{}", prefix, Uuid::new_v4()));
        fs::create_dir_all(&path).map_err(|e| {
            external_err!(format!("failed to create temp dir: {}", path.display()), e)
        })?;
        Ok(Self { path, keep })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if !self.keep {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

pub async fn run_offline_compaction(
    request: OfflineCompactionRequest,
) -> Result<OfflineCompactionResult> {
    request.validate()?;
    let mut config = config_for_baseline(request.baseline, request.index_mode);
    config.gpu_compactor.memory_budget = request
        .gpu_memory_budget_bytes
        .map(common_base::readable_size::ReadableSize);
    config.gpu_compactor.execution_mode = request.gpu_execution_mode;
    config.gpu_compactor.partition_mode = request.gpu_partition_mode;
    config.gpu_compactor.memory_model = request.gpu_memory_model;
    config.gpu_compactor.io_mode = request.gpu_io_mode;
    config.gpu_compactor.memory_model_coefficients = request.gpu_memory_model_coefficients;
    config.gpu_compactor.merge_algorithm = request.gpu_merge_algorithm;
    config.gpu_compactor.index_backend = request.gpu_index_backend;
    config.gpu_compactor.disable_prefetch = !request.gpu_prefetch;
    config.gpu_compactor.disable_write_coalescing = !request.gpu_write_coalescing;
    config.gpu_compactor.plan_as_pipeline_with_prefetch =
        request.gpu_plan_as_pipeline_with_prefetch;
    let env = prepare_offline_compaction_env(
        &request.input_paths,
        Arc::new(config),
        request.work_dir.as_deref(),
        request.keep_output,
        request.indexed_tag_count,
    )
    .await?;
    let executed = execute_offline_compaction(request.baseline, &env).await?;
    let index_query_validation = if request.verify_index_queries {
        Some(verify_index_queries(&env, &executed.files).await?)
    } else {
        None
    };
    let work_dir = request
        .keep_output
        .then(|| env._temp_dir.path().display().to_string());

    Ok(OfflineCompactionResult {
        baseline: request.baseline,
        index_mode: request.index_mode,
        backend: executed.profile.backend.to_string(),
        input_paths: request
            .input_paths
            .iter()
            .map(|path| path.display().to_string())
            .collect(),
        input: summary_from_input(&executed.profile.input_summary),
        output: summary_from_output(&executed.profile.output_summary),
        timing: timing_from_unified(&executed.profile.timing),
        index_query_validation,
        gpu_pipeline: executed.profile.gpu_pipeline,
        gpu_io: executed.profile.gpu_io,
        gpu_cudf: executed.profile.gpu_cudf,
        work_dir,
        round: None,
    })
}

async fn verify_index_queries(
    env: &OfflineCompactionEnv,
    output_files: &[FileMeta],
) -> Result<Vec<OfflineIndexQueryValidation>> {
    let region = &env.compaction_region;
    let metadata = &region.region_metadata;
    let index_options = &region.current_version.options.index_options;
    let mut indexed_tag_ids = metadata
        .inverted_indexed_column_ids(index_options.inverted_index.ignore_column_ids.iter())
        .into_iter()
        .filter(|column_id| {
            metadata
                .column_by_id(*column_id)
                .is_some_and(|column| column.semantic_type == api::v1::SemanticType::Tag)
        })
        .collect::<Vec<_>>();
    indexed_tag_ids.sort_unstable();
    let Some(column_id) = indexed_tag_ids.first().copied() else {
        return Err(external_err!(
            "verify index query",
            "no indexed tag columns"
        ));
    };
    let column = metadata
        .column_by_id(column_id)
        .ok_or_else(|| external_err!("verify index query", "indexed tag column missing"))?;
    let column_name = column.column_schema.name.clone();
    let mut segment_row_count = index_options.inverted_index.segment_row_count;
    if segment_row_count == 0 {
        return Err(external_err!(
            "verify index query",
            "segment row count is zero"
        ));
    }
    let row_group_size = WriteOptions::default().row_group_size;
    if row_group_size % segment_row_count != 0 {
        segment_row_count = row_group_size;
    }
    let primary_key_codec = build_primary_key_codec(metadata);

    let mut validations = Vec::with_capacity(output_files.len());
    for file_meta in output_files {
        let file_handle = FileHandle::new(file_meta.clone(), Arc::new(NoopFilePurger));
        let mut reader = region.access_layer.read_sst(file_handle).build().await?;
        let mut representative_value: Option<String> = None;
        let mut expected = BTreeSet::new();
        let mut row_offset = 0_u64;
        while let Some(batch) = reader.next_batch().await? {
            // Tag columns are encoded in the primary key and therefore are not
            // materialized as ordinary SST fields.
            let decoded_pk = primary_key_codec
                .decode(batch.primary_key())
                .map_err(|error| external_err!("verify index query", error))?;
            let tag_value = match &decoded_pk {
                CompositeValues::Dense(values) => values
                    .iter()
                    .find(|(id, _)| *id == column_id)
                    .map(|(_, value)| value),
                CompositeValues::Sparse(values) => values.get(&column_id),
            }
            .and_then(|value| value.as_string());
            if representative_value.is_none() {
                representative_value = tag_value.clone();
            }
            if representative_value.is_some()
                && tag_value.as_deref() == representative_value.as_deref()
            {
                for row in 0..batch.num_rows() {
                    expected
                        .insert(row_offset.saturating_add(row as u64) / segment_row_count as u64);
                }
            }
            row_offset = row_offset.saturating_add(batch.num_rows() as u64);
        }
        let Some(value) = representative_value else {
            return Err(external_err!(
                "verify index query",
                "indexed tag has no string value"
            ));
        };

        let expression = col(&column_name).eq(lit(value.clone()));
        let applier = InvertedIndexApplierBuilder::new(
            region.access_layer.table_dir().to_string(),
            region.access_layer.path_type(),
            region.access_layer.object_store().clone(),
            metadata,
            indexed_tag_ids.iter().copied().collect(),
            region.access_layer.puffin_manager_factory().clone(),
        )
        .build(&[expression])?
        .ok_or_else(|| external_err!("verify index query", "query did not select an index"))?;
        let matched = applier
            .apply(
                RegionFileId::new(file_meta.region_id, file_meta.file_id),
                None,
            )
            .await?
            .matched_segment_ids
            .iter_ones()
            .map(|segment_id| u64::try_from(segment_id).unwrap_or(u64::MAX))
            .collect::<BTreeSet<_>>();
        if expected != matched {
            return Err(external_err!(
                "verify index query",
                format!(
                    "segment mismatch for file {}: expected {expected:?}, got {matched:?}",
                    file_meta.file_id
                )
            ));
        }
        validations.push(OfflineIndexQueryValidation {
            file_id: file_meta.file_id.to_string(),
            column_id,
            column_name: column_name.clone(),
            value,
            segment_row_count,
            expected_segment_ids: expected.into_iter().collect(),
            matched_segment_ids: matched.into_iter().collect(),
        });
    }
    Ok(validations)
}

pub(crate) async fn prepare_offline_compaction_env_with_config(
    input_paths: &[PathBuf],
    engine_config: Arc<MitoConfig>,
) -> Result<OfflineCompactionEnv> {
    prepare_offline_compaction_env(input_paths, engine_config, None, false, None).await
}

async fn prepare_offline_compaction_env(
    input_paths: &[PathBuf],
    engine_config: Arc<MitoConfig>,
    work_dir: Option<&Path>,
    keep_output: bool,
    indexed_tag_count: Option<usize>,
) -> Result<OfflineCompactionEnv> {
    if input_paths.is_empty() {
        return Err(external_err_code!(
            "prepare_offline_compaction_env",
            "input_paths is empty",
            StatusCode::InvalidArguments
        ));
    }

    let region_metadata = read_region_metadata(&input_paths[0])?;
    let region_id = region_metadata.region_id;

    let temp_dir = TempDirGuard::new("mito2_offline_compaction", work_dir, keep_output)?;
    let table_dir = temp_dir.path().join("table");
    let manifest_root = temp_dir.path().join("manifest");
    let index_aux_path = temp_dir.path().join("index_aux");

    for path in input_paths {
        if !path.exists() {
            return Err(external_err_code!(
                format!("missing input: {}", path.display()),
                "input parquet not found",
                StatusCode::InvalidArguments
            ));
        }
    }

    fs::create_dir_all(&table_dir).map_err(|e| external_err!("create table dir", e))?;
    fs::create_dir_all(&manifest_root).map_err(|e| external_err!("create manifest dir", e))?;
    fs::create_dir_all(&index_aux_path).map_err(|e| external_err!("create index_aux dir", e))?;

    let puffin_mgr = PuffinManagerFactory::new(&index_aux_path, 4096, None, None)
        .await
        .map_err(|e| external_err!("create puffin manager", e))?;
    let intm_mgr = IntermediateManager::init_fs(index_aux_path.to_str().unwrap())
        .await
        .map_err(|e| external_err!("create intermediate manager", e))?;

    let table_dir_str = table_dir.to_string_lossy().to_string();
    let object_store = ObjectStore::new(Fs::default().root("/"))
        .map_err(|e| external_err!("create object store", e))?
        .finish();
    let access_layer = Arc::new(AccessLayer::new(
        table_dir_str.clone(),
        PathType::Bare,
        object_store,
        puffin_mgr,
        intm_mgr,
    ));

    let file_purger = Arc::new(crate::sst::file_purger::NoopFilePurger);
    let mut file_metas = Vec::with_capacity(input_paths.len());
    let mut file_handles = Vec::with_capacity(input_paths.len());

    for input in input_paths {
        let file_id = FileId::random();
        let region_file_id = RegionFileId::new(region_id, file_id);
        let dst_path = location::sst_file_path(&table_dir_str, region_file_id, PathType::Bare);
        if let Some(parent) = Path::new(&dst_path).parent() {
            fs::create_dir_all(parent).map_err(|e| external_err!("create sst dir", e))?;
        }
        fs::copy(input, &dst_path)
            .map_err(|e| external_err!(format!("copy input parquet to {}", dst_path), e))?;

        let parquet_meta = read_parquet_metadata(Path::new(&dst_path))?;
        let time_range = parquet_time_range(&parquet_meta, &region_metadata)?;
        let file_size = fs::metadata(&dst_path)
            .map_err(|e| external_err!("stat parquet file", e))?
            .len();
        let num_rows = parquet_meta.file_metadata().num_rows() as u64;
        let num_row_groups = parquet_meta.num_row_groups() as u64;

        let meta = FileMeta {
            region_id,
            file_id,
            time_range,
            level: 0,
            file_size,
            available_indexes: Default::default(),
            index_file_size: 0,
            index_file_id: None,
            num_rows,
            num_row_groups,
            num_series: 0,
            sequence: None,
            partition_expr: None,
        };
        file_handles.push(FileHandle::new(meta.clone(), file_purger.clone()));
        file_metas.push(meta);
    }

    let mut sst_version = SstVersion::new();
    sst_version.add_files(file_purger.clone(), file_metas.into_iter());
    let ssts: SstVersionRef = Arc::new(sst_version);

    let mut region_options = RegionOptions {
        append_mode: false,
        merge_mode: Some(MergeMode::LastRow),
        sst_format: Some(FormatType::PrimaryKey),
        ..Default::default()
    };
    if let Some(count) = indexed_tag_count {
        let indexed = region_metadata.inverted_indexed_column_ids(std::iter::empty());
        let indexed_primary_key = region_metadata
            .primary_key
            .iter()
            .copied()
            .filter(|column_id| indexed.contains(column_id))
            .collect::<Vec<_>>();
        if count > indexed_primary_key.len() {
            return Err(external_err_code!(
                "prepare_offline_compaction_env",
                format!(
                    "indexed_tag_count {count} exceeds {} indexed primary-key columns",
                    indexed_primary_key.len()
                ),
                StatusCode::InvalidArguments
            ));
        }
        region_options
            .index_options
            .inverted_index
            .ignore_column_ids = indexed_primary_key[count..].to_vec();
    }

    let compaction_version = CompactionVersion {
        metadata: region_metadata.clone(),
        options: region_options.clone(),
        ssts,
        compaction_time_window: None,
    };

    let manifest_store = ObjectStore::new(Fs::default().root(manifest_root.to_str().unwrap()))
        .map_err(|e| external_err!("create manifest object store", e))?
        .finish();
    let manifest_opts = RegionManifestOptions {
        manifest_dir: "/".to_string(),
        object_store: manifest_store,
        compress_type: CompressionType::Uncompressed,
        checkpoint_distance: 10,
        remove_file_options: crate::manifest::manager::RemoveFileOptions {
            keep_count: 256,
            keep_ttl: std::time::Duration::from_secs(3600),
        },
    };
    let manifest_manager = RegionManifestManager::new(
        region_metadata.clone(),
        0,
        manifest_opts,
        Default::default(),
        Default::default(),
        FormatType::PrimaryKey,
    )
    .await
    .map_err(|e| external_err!("create manifest manager", e))?;
    let manifest_ctx = Arc::new(ManifestContext::new(
        manifest_manager,
        RegionRoleState::Leader(RegionLeaderState::Writable),
    ));

    let compaction_region = CompactionRegion {
        region_id,
        task_id: next_compaction_task_log_id(),
        region_options,
        engine_config,
        region_metadata: region_metadata.clone(),
        cache_manager: Arc::new(CacheManager::default()),
        access_layer,
        manifest_ctx,
        current_version: compaction_version,
        file_purger: None,
        ttl: None,
        max_parallelism: 1,
    };

    let output = CompactionOutput {
        output_level: 0,
        inputs: file_handles,
        filter_deleted: false,
        output_time_range: None,
    };

    let picker_output = PickerOutput {
        outputs: vec![output],
        expired_ssts: vec![],
        time_window_size: 0,
        max_file_size: None,
    };

    Ok(OfflineCompactionEnv {
        compaction_region,
        picker_output,
        _temp_dir: temp_dir,
    })
}

struct ExecutedOfflineCompaction {
    profile: MergeRunProfile,
    files: Vec<FileMeta>,
}

async fn execute_offline_compaction(
    baseline: OfflineCompactionBaseline,
    env: &OfflineCompactionEnv,
) -> Result<ExecutedOfflineCompaction> {
    let mut picker_output = env.picker_output.clone();
    if picker_output.outputs.len() != 1 {
        return Err(external_err_code!(
            "execute_offline_compaction",
            format!(
                "expected exactly 1 compaction output, got {}",
                picker_output.outputs.len()
            ),
            StatusCode::Unexpected
        ));
    }

    let output = picker_output.outputs.pop().unwrap();
    let mut files_to_remove: Vec<_> = output
        .inputs
        .iter()
        .map(|file| file.meta_ref().clone())
        .collect();
    files_to_remove.extend(
        picker_output
            .expired_ssts
            .iter()
            .map(|file| file.meta_ref().clone()),
    );

    let write_opts = WriteOptions {
        write_buffer_size: env.compaction_region.engine_config.sst_write_buffer_size,
        max_file_size: picker_output.max_file_size,
        ..Default::default()
    };

    let SingleOutputMergeResult { files, profile } = match baseline {
        OfflineCompactionBaseline::Cpu => {
            DefaultCompactor::merge_single_output(
                env.compaction_region.clone(),
                output,
                1,
                write_opts,
            )
            .await?
        }
        OfflineCompactionBaseline::Cudf => {
            GpuCompactor::merge_single_output(env.compaction_region.clone(), output, 1, write_opts)
                .await?
        }
        OfflineCompactionBaseline::Ours => {
            GpuCompactor::merge_single_output(env.compaction_region.clone(), output, 1, write_opts)
                .await?
        }
    };

    let _merge_output = MergeOutput {
        files_to_add: files.clone(),
        files_to_remove,
        compaction_time_window: Some(picker_output.time_window_size),
    };

    Ok(ExecutedOfflineCompaction { profile, files })
}

pub(crate) fn config_for_baseline(
    baseline: OfflineCompactionBaseline,
    index_mode: OfflineCompactionIndexMode,
) -> MitoConfig {
    let mut config = MitoConfig::default();
    match index_mode {
        OfflineCompactionIndexMode::NoIndex => {
            config.index.build_mode = IndexBuildMode::Async;
            config.inverted_index.create_on_compaction = Mode::Disable;
            config.fulltext_index.create_on_compaction = Mode::Disable;
            config.bloom_filter_index.create_on_compaction = Mode::Disable;
        }
        OfflineCompactionIndexMode::WithIndex => {
            config.index.build_mode = IndexBuildMode::Sync;
            config.inverted_index.create_on_compaction = Mode::Auto;
            config.fulltext_index.create_on_compaction = Mode::Auto;
            config.bloom_filter_index.create_on_compaction = Mode::Auto;
        }
    }

    match baseline {
        OfflineCompactionBaseline::Cpu => {
            config.gpu_compactor.compactor = CompactorType::Cpu;
            config.gpu_compactor.merge_backend = GpuMergeBackend::Cudf;
        }
        OfflineCompactionBaseline::Cudf => {
            config.gpu_compactor.compactor = CompactorType::Gpu;
            config.gpu_compactor.merge_backend = GpuMergeBackend::Cudf;
        }
        OfflineCompactionBaseline::Ours => {
            config.gpu_compactor.compactor = CompactorType::Gpu;
            config.gpu_compactor.merge_backend = GpuMergeBackend::Custom;
        }
    }

    config
}

fn summary_from_input(summary: &CompactionInputSummary) -> OfflineCompactionSummary {
    OfflineCompactionSummary {
        file_count: summary.file_count,
        rows: summary.rows,
        bytes: summary.bytes,
        row_groups: summary.row_groups,
        series: summary.series,
        time_min: summary.time_min,
        time_max: summary.time_max,
    }
}

fn summary_from_output(summary: &CompactionOutputSummary) -> OfflineCompactionSummary {
    OfflineCompactionSummary {
        file_count: summary.file_count,
        rows: summary.rows,
        bytes: summary.bytes,
        row_groups: summary.row_groups,
        series: summary.series,
        time_min: summary.time_min,
        time_max: summary.time_max,
    }
}

fn timing_from_unified(timing: &UnifiedCompactionTiming) -> OfflineCompactionTiming {
    OfflineCompactionTiming {
        total_ms: timing.total_ms,
        read_ms: timing.read_ms,
        gpu_compute_ms: timing.gpu_compute_ms,
        gpu_input_materialize_ms: timing.gpu_input_materialize_ms,
        gpu_dict_ms: timing.gpu_dict_ms,
        gpu_sort_ms: timing.gpu_sort_ms,
        gpu_dedup_ms: timing.gpu_dedup_ms,
        gpu_materialize_ms: timing.gpu_materialize_ms,
        gpu_other_ms: timing.gpu_other_ms,
        gpu_bucket_count: timing.gpu_bucket_count,
        cpu_compute_ms: timing.cpu_compute_ms,
        cpu_merge_ms: timing.cpu_merge_ms,
        cpu_dedup_ms: timing.cpu_dedup_ms,
        cpu_export_ms: timing.cpu_export_ms,
        write_ms: timing.write_ms,
        upload_ms: timing.upload_ms,
        other_ms: timing.other_ms,
        read_source: timing.read_source,
        gpu_compute_source: timing.gpu_compute_source,
        cpu_compute_source: timing.cpu_compute_source,
        write_source: timing.write_source,
    }
}

fn read_parquet_metadata(path: &Path) -> Result<ParquetMetaData> {
    let file = fs::File::open(path)
        .map_err(|e| external_err!(format!("open parquet file {}", path.display()), e))?;
    let reader = SerializedFileReader::new(file)
        .map_err(|e| external_err!(format!("read parquet metadata {}", path.display()), e))?;
    Ok(reader.metadata().clone())
}

fn read_region_metadata(path: &Path) -> Result<RegionMetadataRef> {
    let parquet_meta = read_parquet_metadata(path)?;
    let key_values = parquet_meta
        .file_metadata()
        .key_value_metadata()
        .ok_or_else(|| {
            external_err_code!(
                format!("read region metadata from {}", path.display()),
                "missing parquet key value metadata",
                StatusCode::InvalidArguments
            )
        })?;
    let meta_value = key_values
        .iter()
        .find(|kv| kv.key == PARQUET_METADATA_KEY)
        .and_then(|kv| kv.value.as_ref())
        .ok_or_else(|| {
            external_err_code!(
                format!("read region metadata from {}", path.display()),
                "greptime:metadata not found",
                StatusCode::InvalidArguments
            )
        })?;

    let region_meta = RegionMetadata::from_json(meta_value)
        .map_err(|e| external_err!(format!("parse region metadata from {}", path.display()), e))?;
    Ok(Arc::new(region_meta))
}

pub(crate) fn parquet_time_range(
    parquet_meta: &ParquetMetaData,
    metadata: &RegionMetadata,
) -> Result<(Timestamp, Timestamp)> {
    let num_columns = parquet_meta.file_metadata().schema_descr().num_columns();
    if num_columns < FIXED_POS_COLUMN_NUM {
        return Err(external_err_code!(
            "parquet_time_range",
            "invalid parquet schema",
            StatusCode::InvalidArguments
        ));
    }
    let time_index_pos = num_columns - FIXED_POS_COLUMN_NUM;
    let time_unit = metadata
        .time_index_column()
        .column_schema
        .data_type
        .as_timestamp()
        .map(|ts| ts.unit())
        .unwrap_or(TimeUnit::Millisecond);

    let mut min_value: Option<i64> = None;
    let mut max_value: Option<i64> = None;
    for row_group in parquet_meta.row_groups() {
        if let Some(stats) = row_group.column(time_index_pos).statistics() {
            let (min, max) = match stats {
                Statistics::Int64(s) => {
                    let min = s.min_opt().copied();
                    let max = s.max_opt().copied();
                    match (min, max) {
                        (Some(min), Some(max)) => (min, max),
                        _ => continue,
                    }
                }
                _ => continue,
            };
            min_value = Some(min_value.map_or(min, |value| value.min(min)));
            max_value = Some(max_value.map_or(max, |value| value.max(max)));
        }
    }

    let min_value = min_value.ok_or_else(|| {
        external_err_code!(
            "parquet_time_range",
            "missing time column stats",
            StatusCode::InvalidArguments
        )
    })?;
    let max_value = max_value.ok_or_else(|| {
        external_err_code!(
            "parquet_time_range",
            "missing time column stats",
            StatusCode::InvalidArguments
        )
    })?;

    Ok((
        Timestamp::new(min_value, time_unit),
        Timestamp::new(max_value, time_unit),
    ))
}
