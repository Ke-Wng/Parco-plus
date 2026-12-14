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

//! Utilities for offline compaction benchmarks.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use api::v1::helper::row;
use api::v1::value::ValueData;
use api::v1::{Row, Rows};
use common_datasource::compression::CompressionType;
use common_error::ext::{BoxedError, PlainError};
use common_error::status_code::StatusCode;
use common_time::Timestamp;
use common_time::timestamp::TimeUnit;
use datatypes::arrow::array::{Array, ArrayRef, RecordBatch};
use datatypes::arrow::compute;
use datatypes::arrow::compute::SortColumn;
use datatypes::arrow::datatypes::DataType;
use datatypes::arrow::util::pretty;
use object_store::ObjectStore;
use object_store::services::Fs;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::file::metadata::ParquetMetaData;
use parquet::file::reader::FileReader;
use parquet::file::serialized_reader::SerializedFileReader;
use parquet::file::statistics::Statistics;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use store_api::metadata::{RegionMetadata, RegionMetadataRef};
use store_api::region_engine::RegionEngine;
use store_api::region_request::{PathType, RegionRequest};
use store_api::storage::{FileId, RegionId};
use uuid::Uuid;

use crate::access_layer::AccessLayer;
use crate::cache::CacheManager;
use crate::compaction::CompactionOutput;
use crate::compaction::compactor::{
    CompactionRegion, CompactionVersion, Compactor, DefaultCompactor, MergeOutput,
    next_compaction_task_log_id,
};
use crate::compaction::gpu_compactor::GpuCompactor;
use crate::compaction::picker::PickerOutput;
use crate::config::{MitoConfig, Mode};
use crate::error::{Error, Result};
use crate::manifest::manager::{RegionManifestManager, RegionManifestOptions};
use crate::region::options::{MergeMode, RegionOptions};
use crate::region::{ManifestContext, RegionLeaderState, RegionRoleState};
use crate::sst::file::{FileHandle, FileMeta, RegionFileId};
use crate::sst::index::intermediate::IntermediateManager;
use crate::sst::index::puffin_manager::PuffinManagerFactory;
use crate::sst::parquet::PARQUET_METADATA_KEY;
use crate::sst::parquet::format::FIXED_POS_COLUMN_NUM;
use crate::sst::version::{SstVersion, SstVersionRef};
use crate::sst::{FormatType, location};
use crate::test_util::{
    CreateRequestBuilder, TestEnv, flush_region, new_noop_file_purger, put_rows, rows_schema,
};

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

#[derive(Debug, Clone, Copy)]
pub enum CompactorKind {
    Cpu,
    Gpu,
}

#[derive(Debug, Clone)]
pub struct BenchResult {
    pub output_files: usize,
    pub output_bytes: u64,
    pub output_rows: u64,
}

pub struct BenchEnv {
    pub compaction_region: CompactionRegion,
    pub picker_output: PickerOutput,
    _temp_dir: TempDirGuard,
}

pub struct GeneratedBenchDataset {
    pub name: String,
    pub total_rows: usize,
    pub input_paths: Vec<PathBuf>,
}

#[derive(Debug, Clone, Copy)]
pub struct BenchDatasetSpec {
    pub name: &'static str,
    pub total_rows: usize,
    pub seed: u64,
    pub num_flushes: usize,
    pub series_cardinality: usize,
    pub duplicate_ratio: f64,
}

#[derive(Debug, Clone)]
pub struct BenchOutput {
    pub result: BenchResult,
    pub output_digest: String,
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Result<Self> {
        let mut path = std::env::temp_dir();
        path.push(format!("{}_{}", prefix, Uuid::new_v4()));
        fs::create_dir_all(&path).map_err(|e| {
            external_err!(format!("failed to create temp dir: {}", path.display()), e)
        })?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub async fn generate_bench_datasets(
    specs: &[BenchDatasetSpec],
) -> Result<Vec<GeneratedBenchDataset>> {
    let mut datasets = Vec::with_capacity(specs.len());
    for (idx, spec) in specs.iter().enumerate() {
        datasets.push(generate_bench_dataset(*spec, idx).await?);
    }
    Ok(datasets)
}

pub async fn compare_cpu_gpu_outputs(input_paths: &[PathBuf]) -> Result<BenchOutput> {
    let cpu_env = prepare_compaction_bench_env(input_paths).await?;
    let gpu_env = prepare_compaction_bench_env(input_paths).await?;
    let cpu_merge = execute_compaction(CompactorKind::Cpu, &cpu_env).await?;
    let gpu_merge = execute_compaction(CompactorKind::Gpu, &gpu_env).await?;
    let cpu_batch = collect_output_record_batch(&cpu_env, &cpu_merge)?;
    let gpu_batch = collect_output_record_batch(&gpu_env, &gpu_merge)?;
    let cpu_output = BenchOutput {
        result: bench_result_from_merge_output(&cpu_merge),
        output_digest: digest_record_batch(&cpu_batch),
    };
    let gpu_output = BenchOutput {
        result: bench_result_from_merge_output(&gpu_merge),
        output_digest: digest_record_batch(&gpu_batch),
    };
    if !record_batch_equals(&cpu_batch, &gpu_batch) {
        let cpu_summary = summarize_record_batch(&cpu_batch);
        let gpu_summary = summarize_record_batch(&gpu_batch);
        return Err(external_err_code!(
            "compare_cpu_gpu_outputs",
            format!(
                "cpu/gpu output mismatch: cpu_digest={}, gpu_digest={}\ncpu={}\ngpu={}",
                cpu_output.output_digest, gpu_output.output_digest, cpu_summary, gpu_summary,
            ),
            StatusCode::Unexpected
        ));
    }
    Ok(cpu_output)
}

pub async fn prepare_compaction_bench_env(input_paths: &[PathBuf]) -> Result<BenchEnv> {
    prepare_compaction_bench_env_with_config(input_paths, Arc::new(MitoConfig::default())).await
}

pub async fn prepare_compaction_bench_env_no_compaction_index(
    input_paths: &[PathBuf],
) -> Result<BenchEnv> {
    let mut config = MitoConfig::default();
    config.inverted_index.create_on_compaction = Mode::Disable;
    config.fulltext_index.create_on_compaction = Mode::Disable;
    config.bloom_filter_index.create_on_compaction = Mode::Disable;
    prepare_compaction_bench_env_with_config(input_paths, Arc::new(config)).await
}

async fn prepare_compaction_bench_env_with_config(
    input_paths: &[PathBuf],
    engine_config: Arc<MitoConfig>,
) -> Result<BenchEnv> {
    if input_paths.is_empty() {
        return Err(external_err_code!(
            "prepare_compaction_bench_env",
            "input_paths is empty",
            StatusCode::InvalidArguments
        ));
    }

    let region_metadata = read_region_metadata(&input_paths[0])?;
    let region_id = region_metadata.region_id;

    let temp_dir = TempDirGuard::new("mito2_compaction_bench")?;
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

    let file_purger = new_noop_file_purger();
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

    let region_options = RegionOptions {
        append_mode: false,
        merge_mode: Some(MergeMode::LastRow),
        sst_format: Some(FormatType::PrimaryKey),
        ..Default::default()
    };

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
        remove_file_options: Default::default(),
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

    Ok(BenchEnv {
        compaction_region,
        picker_output,
        _temp_dir: temp_dir,
    })
}

pub async fn run_compaction(kind: CompactorKind, env: &BenchEnv) -> Result<BenchResult> {
    let merge_output = execute_compaction(kind, env).await?;
    Ok(bench_result_from_merge_output(&merge_output))
}

pub async fn run_compaction_and_collect_output(
    kind: CompactorKind,
    env: &BenchEnv,
) -> Result<BenchOutput> {
    let merge_output = execute_compaction(kind, env).await?;
    let batch = collect_output_record_batch(env, &merge_output)?;
    Ok(BenchOutput {
        result: bench_result_from_merge_output(&merge_output),
        output_digest: digest_record_batch(&batch),
    })
}

async fn execute_compaction(kind: CompactorKind, env: &BenchEnv) -> Result<MergeOutput> {
    let merge_output = match kind {
        CompactorKind::Cpu => {
            let compactor = DefaultCompactor;
            compactor
                .merge_ssts(&env.compaction_region, env.picker_output.clone())
                .await?
        }
        CompactorKind::Gpu => {
            let compactor = GpuCompactor {};
            compactor
                .merge_ssts(&env.compaction_region, env.picker_output.clone())
                .await?
        }
    };
    Ok(merge_output)
}

fn bench_result_from_merge_output(merge_output: &MergeOutput) -> BenchResult {
    BenchResult {
        output_files: merge_output.files_to_add.len(),
        output_bytes: merge_output.output_file_size(),
        output_rows: merge_output
            .files_to_add
            .iter()
            .map(|f| f.num_rows)
            .sum::<u64>(),
    }
}

async fn generate_bench_dataset(
    spec: BenchDatasetSpec,
    dataset_idx: usize,
) -> Result<GeneratedBenchDataset> {
    const DATASET_VERSION: usize = 2;
    let generated_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("benches")
        .join("compact_test_data");
    fs::create_dir_all(&generated_dir).map_err(|e| {
        external_err!(
            format!("create generated bench dir {}", generated_dir.display()),
            e
        )
    })?;

    let input_paths = (0..spec.num_flushes)
        .map(|flush_idx| {
            generated_dir.join(format!(
                "generated_{}_v{}_seed{}_flush{}.parquet",
                spec.name, DATASET_VERSION, spec.seed, flush_idx
            ))
        })
        .collect::<Vec<_>>();

    if input_paths.iter().all(|p| p.exists()) {
        return Ok(GeneratedBenchDataset {
            name: spec.name.to_string(),
            total_rows: spec.total_rows,
            input_paths,
        });
    }

    let mut env = TestEnv::with_prefix(&format!("mito2_compaction_bench_{}_", spec.name)).await;
    let engine = env
        .create_engine(MitoConfig {
            default_experimental_flat_format: false,
            ..Default::default()
        })
        .await;

    let region_id = RegionId::new((1024 + dataset_idx) as u32, 0);
    env.get_schema_metadata_manager()
        .register_region_table_info(
            region_id.table_id(),
            &format!("bench_table_{}", spec.name),
            "bench_catalog",
            "bench_schema",
            None,
            env.get_kv_backend(),
        )
        .await;

    let request = CreateRequestBuilder::new()
        .table_dir(&format!("bench_{}", spec.name))
        .build();
    let row_schema = rows_schema(&request);
    engine
        .handle_request(region_id, RegionRequest::Create(request))
        .await
        .map_err(|e| external_err!("create bench region", e))?;

    let mut rows_remaining = spec.total_rows;
    for flush_idx in 0..spec.num_flushes {
        let flush_rows = rows_remaining / (spec.num_flushes - flush_idx);
        rows_remaining -= flush_rows;
        let rows = Rows {
            schema: row_schema.clone(),
            rows: build_bench_rows(spec, flush_idx, flush_rows),
        };
        put_rows(&engine, region_id, rows).await;
        flush_region(&engine, region_id, None).await;
    }

    let generated_paths = collect_parquet_files(
        &env.data_home()
            .join("data")
            .join(format!("bench_{}", spec.name))
            .join(region_dir_name(region_id)),
    )?;
    if generated_paths.len() < spec.num_flushes {
        return Err(external_err_code!(
            format!("generate_bench_dataset({})", spec.name),
            format!(
                "expected at least {} parquet files, got {}",
                spec.num_flushes,
                generated_paths.len(),
            ),
            StatusCode::Unexpected
        ));
    }

    for (src, dst) in generated_paths
        .iter()
        .take(spec.num_flushes)
        .zip(input_paths.iter())
    {
        fs::copy(src, dst).map_err(|e| {
            external_err!(
                format!(
                    "copy generated parquet {} to {}",
                    src.display(),
                    dst.display()
                ),
                e
            )
        })?;
    }

    Ok(GeneratedBenchDataset {
        name: spec.name.to_string(),
        total_rows: spec.total_rows,
        input_paths,
    })
}

fn build_bench_rows(spec: BenchDatasetSpec, flush_idx: usize, rows: usize) -> Vec<Row> {
    let mut rng = StdRng::seed_from_u64(spec.seed.wrapping_add(flush_idx as u64 * 9973));
    let keys = (0..spec.series_cardinality)
        .map(|i| format!("host_{i:03}"))
        .collect::<Vec<_>>();
    let duplicate_stride = ((1.0 / spec.duplicate_ratio.max(0.0001)).round() as usize).max(1);
    let base_time_span = rows.max(spec.series_cardinality).max(1);

    (0..rows)
        .map(|idx| {
            let key_idx = if spec.series_cardinality == 1 {
                0
            } else {
                rng.random_range(0..spec.series_cardinality)
            };
            let logical_idx = if flush_idx > 0 && idx % duplicate_stride == 0 {
                idx % base_time_span
            } else {
                (flush_idx * base_time_span + idx) % (base_time_span * 2)
            };
            let ts_ms = (logical_idx as i64) * 1000;
            let value = flush_idx as f64 * 1_000_000.0 + idx as f64 + (key_idx as f64 / 1000.0);
            row(vec![
                ValueData::StringValue(keys[key_idx].clone()),
                ValueData::F64Value(value),
                ValueData::TimestampMillisecondValue(ts_ms),
            ])
        })
        .collect()
}

fn collect_parquet_files(root: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    collect_parquet_files_rec(root, &mut paths)?;
    paths.sort();
    Ok(paths)
}

fn collect_parquet_files_rec(root: &Path, paths: &mut Vec<PathBuf>) -> Result<()> {
    let entries = fs::read_dir(root)
        .map_err(|e| external_err!(format!("read bench dataset dir {}", root.display()), e))?;
    for entry in entries {
        let entry = entry.map_err(|e| external_err!("read bench dataset entry", e))?;
        let path = entry.path();
        if path.is_dir() {
            collect_parquet_files_rec(&path, paths)?;
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("parquet") {
            paths.push(path);
        }
    }
    Ok(())
}

fn region_dir_name(region_id: RegionId) -> String {
    format!("{}_{:010}", region_id.table_id(), region_id.region_number())
}

fn collect_output_record_batch(env: &BenchEnv, merge_output: &MergeOutput) -> Result<RecordBatch> {
    let mut batches = Vec::new();
    for file in &merge_output.files_to_add {
        let path = location::sst_file_path(
            env.compaction_region.access_layer.table_dir(),
            RegionFileId::new(env.compaction_region.region_id, file.file_id),
            env.compaction_region.access_layer.path_type(),
        );
        batches.extend(read_parquet_batches(Path::new(&path))?);
    }

    if batches.is_empty() {
        return Err(external_err_code!(
            "collect_output_record_batch",
            "compaction produced no output parquet batch",
            StatusCode::Unexpected
        ));
    }

    let schema = batches[0].schema();
    let combined = compute::concat_batches(&schema, batches.iter())
        .map_err(|e| external_err!("concat batches", e))?;
    let sort_columns = combined
        .columns()
        .iter()
        .map(|array| SortColumn {
            values: array.clone(),
            options: None,
        })
        .collect::<Vec<_>>();
    let indices = compute::lexsort_to_indices(&sort_columns, None)
        .map_err(|e| external_err!("sort output batches", e))?;
    let columns = combined
        .columns()
        .iter()
        .map(|array| compute::take(array, &indices, None))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| external_err!("reorder output batches", e))?;
    RecordBatch::try_new(combined.schema(), columns)
        .map_err(|e| external_err!("build sorted output batch", e))
}

fn record_batch_equals(left: &RecordBatch, right: &RecordBatch) -> bool {
    let left = normalize_record_batch(left).ok();
    let right = normalize_record_batch(right).ok();
    match (left, right) {
        (Some(left), Some(right)) => {
            left.schema() == right.schema()
                && left.num_rows() == right.num_rows()
                && left.num_columns() == right.num_columns()
                && left
                    .columns()
                    .iter()
                    .zip(right.columns())
                    .all(|(l, r)| l.to_data() == r.to_data())
        }
        _ => false,
    }
}

fn digest_record_batch(batch: &RecordBatch) -> String {
    let batch = normalize_record_batch(batch).unwrap_or_else(|_| batch.clone());
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(batch.num_rows().to_string().as_bytes());
    for field in batch.schema().fields() {
        hasher.update(field.name().as_bytes());
        hasher.update(format!("{:?}", field.data_type()).as_bytes());
    }
    for column in batch.columns() {
        digest_array(column.as_ref(), &mut hasher);
    }
    format!("{:08x}", hasher.finalize())
}

fn normalize_record_batch(batch: &RecordBatch) -> Result<RecordBatch> {
    let schema = batch.schema();
    let fields = schema.fields();
    let mut normalized_fields = Vec::with_capacity(fields.len());
    let mut normalized_columns: Vec<ArrayRef> = Vec::with_capacity(fields.len());

    for (field, column) in fields.iter().zip(batch.columns()) {
        let (data_type, array) = normalize_array(field.data_type(), column.clone())?;
        normalized_fields.push(field.as_ref().clone().with_data_type(data_type));
        normalized_columns.push(array);
    }

    let schema = std::sync::Arc::new(datatypes::arrow::datatypes::Schema::new_with_metadata(
        normalized_fields,
        batch.schema().metadata().clone(),
    ));
    RecordBatch::try_new(schema, normalized_columns)
        .map_err(|e| external_err!("normalize record batch", e))
}

fn normalize_array(data_type: &DataType, array: ArrayRef) -> Result<(DataType, ArrayRef)> {
    match data_type {
        DataType::Dictionary(_, value_type) if **value_type == DataType::Binary => {
            let casted = compute::cast(&array, &DataType::Binary)
                .map_err(|e| external_err!("cast dictionary binary column", e))?;
            Ok((DataType::Binary, casted))
        }
        _ => Ok((data_type.clone(), array)),
    }
}

fn digest_array(array: &dyn Array, hasher: &mut crc32fast::Hasher) {
    let data = array.to_data();
    hasher.update(format!("{:?}", data.data_type()).as_bytes());
    hasher.update(&data.len().to_le_bytes());
    hasher.update(&data.offset().to_le_bytes());
    hasher.update(&data.null_count().to_le_bytes());
    for buffer in data.buffers() {
        hasher.update(&(buffer.len() as u64).to_le_bytes());
        hasher.update(buffer.as_slice());
    }
    for child in data.child_data() {
        digest_array(&datatypes::arrow::array::make_array(child.clone()), hasher);
    }
}

fn read_parquet_batches(path: &Path) -> Result<Vec<RecordBatch>> {
    let file = fs::File::open(path)
        .map_err(|e| external_err!(format!("open output parquet {}", path.display()), e))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| external_err!(format!("build parquet reader {}", path.display()), e))?;
    let reader = builder
        .build()
        .map_err(|e| external_err!(format!("open parquet batch reader {}", path.display()), e))?;
    reader
        .map(|batch| {
            batch.map_err(|e| external_err!(format!("read parquet batch {}", path.display()), e))
        })
        .collect()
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

fn parquet_time_range(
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
            min_value = Some(min_value.map_or(min, |v| v.min(min)));
            max_value = Some(max_value.map_or(max, |v| v.max(max)));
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

fn summarize_record_batch(batch: &RecordBatch) -> String {
    let batch = normalize_record_batch(batch).unwrap_or_else(|_| batch.clone());
    let head = batch.slice(0, batch.num_rows().min(10));
    let pretty = pretty::pretty_format_batches(&[head])
        .map(|v| v.to_string())
        .unwrap_or_else(|e| format!("<pretty print failed: {e}>"));
    format!(
        "rows={}, cols={}, schema={:?}\n{}",
        batch.num_rows(),
        batch.num_columns(),
        batch.schema(),
        pretty
    )
}
