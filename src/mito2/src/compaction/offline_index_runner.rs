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

//! Offline single-run inverted index build utilities for experiments.

use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use arrow_ipc::reader::StreamReader;
use common_error::ext::{BoxedError, PlainError};
use common_error::status_code::StatusCode;
use common_time::Timestamp;
use datatypes::arrow::array::{
    Array, ArrayRef, BinaryArray, DictionaryArray, StringArray, UInt32Array,
};
use datatypes::arrow::datatypes::{DataType, Field, Schema, UInt32Type};
use datatypes::arrow::record_batch::RecordBatch;
use serde::Serialize;
use snafu::{GenerateImplicitData, OptionExt, ResultExt};
use store_api::storage::FileId;

use crate::compaction::gpu_compactor::{
    GpuCompactionInput, GpuCompactionJob, GpuCompactionOptions, GpuCompactionOutput,
    GpuCompactionProfile, GpuCompactionResult, GpuCompactor, GpuComputeHandle, GpuRowGroupRange,
    GpuTagInvertedResult, gpu_job_create, gpu_job_destroy, gpu_job_export_to_ipc_buffer,
    gpu_job_ipc_buffer_destroy, gpu_job_start_compute, gpu_job_wait_compute, gpu_job_wait_read,
    gpu_job_write_outputs_with_tag_inverted, gpu_tag_inverted_destroy,
};
use crate::compaction::offline_runner::{
    OfflineCompactionIndexMode, config_for_baseline, prepare_offline_compaction_env_with_config,
};
use crate::config::{IndexBuildMode, MitoConfig, Mode};
use crate::error::{InvalidMetadataSnafu, InvalidRecordBatchSnafu, NewRecordBatchSnafu, Result};
use crate::read::BatchReader;
use crate::region::options::MergeMode;
use crate::sst::file::{FileHandle, FileMeta, RegionFileId};
use crate::sst::file_purger::NoopFilePurger;
use crate::sst::index::{
    IndexBuildType, IndexOutput, IndexerBuilder, IndexerBuilderImpl,
    build_tag_inverted_index_from_gpu_tag_grouped,
};
use crate::sst::parquet::WriteOptions;
use crate::sst::parquet::flat_format::primary_key_column_index;
use crate::sst::parquet::format::{PrimaryKeyArray, PrimaryKeyReadFormat};
use crate::sst::{location, to_sst_arrow_schema};

const GPU_ERR_BUF_LEN: usize = 1024;

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OfflineIndexBuildBaseline {
    Cpu,
    Cudf,
    Ours,
}

impl OfflineIndexBuildBaseline {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cudf => "cudf",
            Self::Ours => "ours",
        }
    }
}

#[derive(Debug, Clone)]
pub struct OfflineIndexBuildRequest {
    pub baseline: OfflineIndexBuildBaseline,
    pub input_path: PathBuf,
}

#[derive(Debug, Clone, Serialize)]
pub struct OfflineIndexBuildResult {
    pub baseline: OfflineIndexBuildBaseline,
    pub input_path: String,
    pub rows: u64,
    pub row_groups: u64,
    pub index_elapsed_ms: f64,
    pub compute_ms: f64,
    pub transfer_ms: f64,
    pub convert_ms: f64,
    pub write_ms: f64,
    pub index_file_size: u64,
    pub index_path: String,
    pub index_available: String,
}

pub async fn run_offline_index_build(
    request: OfflineIndexBuildRequest,
) -> Result<OfflineIndexBuildResult> {
    let config = Arc::new(config_for_index_baseline(request.baseline));
    let env = prepare_offline_compaction_env_with_config(
        std::slice::from_ref(&request.input_path),
        config,
    )
    .await?;

    match request.baseline {
        OfflineIndexBuildBaseline::Cpu => run_cpu_index_build(&env, &request.input_path).await,
        OfflineIndexBuildBaseline::Cudf => {
            run_gpu_index_build(&env, GpuIndexBuildBaseline::Cudf).await
        }
        OfflineIndexBuildBaseline::Ours => {
            run_gpu_index_build(&env, GpuIndexBuildBaseline::Ours).await
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum GpuIndexBuildBaseline {
    Cudf,
    Ours,
}

fn config_for_index_baseline(baseline: OfflineIndexBuildBaseline) -> MitoConfig {
    let mut config = config_for_baseline(
        match baseline {
            OfflineIndexBuildBaseline::Cpu => {
                crate::compaction::offline_runner::OfflineCompactionBaseline::Cpu
            }
            OfflineIndexBuildBaseline::Cudf => {
                crate::compaction::offline_runner::OfflineCompactionBaseline::Cudf
            }
            OfflineIndexBuildBaseline::Ours => {
                crate::compaction::offline_runner::OfflineCompactionBaseline::Ours
            }
        },
        OfflineCompactionIndexMode::NoIndex,
    );
    // For index build experiments, we always build index synchronously.
    config.index.build_mode = IndexBuildMode::Sync;
    config.inverted_index.create_on_compaction = Mode::Auto;
    config
}

async fn run_cpu_index_build(
    env: &crate::compaction::offline_runner::OfflineCompactionEnv,
    input_path: &Path,
) -> Result<OfflineIndexBuildResult> {
    let compaction_region = &env.compaction_region;
    let file_meta = &env.picker_output.outputs[0].inputs[0].meta_ref().clone();
    let index_options = compaction_region
        .current_version
        .options
        .index_options
        .clone();
    let inverted_index_config = compaction_region.engine_config.inverted_index.clone();
    let fulltext_index_config = compaction_region.engine_config.fulltext_index.clone();
    let bloom_filter_index_config = compaction_region.engine_config.bloom_filter_index.clone();
    let row_group_size = compaction_region.engine_config.sst_write_buffer_size;

    // Pre-load: read all batches into memory.
    let mut parquet_reader = compaction_region
        .access_layer
        .read_sst(FileHandle::new(file_meta.clone(), Arc::new(NoopFilePurger)))
        .build()
        .await?;

    let mut batches = Vec::new();
    loop {
        match parquet_reader.next_batch().await {
            Ok(Some(batch)) => batches.push(batch),
            Ok(None) => break,
            Err(err) => return Err(err),
        }
    }

    // Warm-up: touch all batches to ensure they are in memory.
    let _ = batches.len();

    // Build indexer and run index build (timed).
    let indexer_builder = IndexerBuilderImpl {
        build_type: IndexBuildType::Manual,
        metadata: compaction_region.region_metadata.clone(),
        row_group_size: row_group_size.as_bytes() as usize,
        puffin_manager: compaction_region.access_layer.build_puffin_manager(),
        intermediate_manager: compaction_region
            .access_layer
            .intermediate_manager()
            .clone(),
        index_options: index_options.clone(),
        inverted_index_config: inverted_index_config.clone(),
        fulltext_index_config: fulltext_index_config.clone(),
        bloom_filter_index_config: bloom_filter_index_config.clone(),
    };
    let mut indexer = indexer_builder.build(file_meta.file_id).await;

    let compute_start = Instant::now();
    for batch in &mut batches {
        indexer.update(&mut batch.clone()).await;
    }
    let compute_ms = compute_start.elapsed().as_secs_f64() * 1000.0;

    let write_start = Instant::now();
    let index_output = indexer.finish().await;
    let write_ms = write_start.elapsed().as_secs_f64() * 1000.0;

    let index_elapsed_ms = compute_ms + write_ms;

    Ok(build_result(
        OfflineIndexBuildBaseline::Cpu,
        input_path,
        file_meta,
        index_elapsed_ms,
        compute_ms,
        0.0,
        0.0,
        write_ms,
        &index_output,
    ))
}

/// Fixes the `__primary_key` column exported by cuDF (which reads dictionary<binary> as
/// malformed Utf8) into a proper `Dictionary<UInt32, Binary>` (`PrimaryKeyArray`) so that
/// GreptimeDB's `convert_record_batch` can turn the RecordBatch into `Batch`.
fn fix_primary_key_column(batch: &RecordBatch) -> Result<RecordBatch> {
    let pk_idx = primary_key_column_index(batch.num_columns());
    let pk_col = batch.column(pk_idx);

    // If already a proper PrimaryKeyArray, nothing to do.
    if pk_col.as_any().downcast_ref::<PrimaryKeyArray>().is_some() {
        return Ok(batch.clone());
    }

    // cuDF exports the column as Utf8 StringArray even though the underlying bytes are
    // memcomparable primary-key bytes.  We bypass the UTF-8 validation and read the raw
    // byte buffers directly.
    let string_array = pk_col
        .as_any()
        .downcast_ref::<StringArray>()
        .with_context(|| InvalidRecordBatchSnafu {
            reason: format!(
                "primary key column is not StringArray or PrimaryKeyArray, got {:?}",
                pk_col.data_type()
            ),
        })?;

    let values_buf = string_array.values();
    let offsets = string_array.value_offsets();

    let mut unique_pks: Vec<Vec<u8>> = Vec::new();
    let mut pk_to_index: std::collections::HashMap<Vec<u8>, u32> = std::collections::HashMap::new();
    let mut keys: Vec<u32> = Vec::with_capacity(string_array.len());

    for i in 0..string_array.len() {
        let start = offsets[i] as usize;
        let end = offsets[i + 1] as usize;
        let pk_bytes = values_buf.as_slice()[start..end].to_vec();

        if let Some(&idx) = pk_to_index.get(&pk_bytes) {
            keys.push(idx);
        } else {
            let idx = unique_pks.len() as u32;
            pk_to_index.insert(pk_bytes.clone(), idx);
            unique_pks.push(pk_bytes);
            keys.push(idx);
        }
    }

    let values_array = Arc::new(BinaryArray::from_iter(
        unique_pks.iter().map(|v| Some(v.as_slice())),
    )) as ArrayRef;
    let keys_array = UInt32Array::from(keys);
    let pk_dict =
        Arc::new(DictionaryArray::<UInt32Type>::new(keys_array, values_array)) as ArrayRef;

    let mut columns = batch.columns().to_vec();
    columns[pk_idx] = pk_dict;

    let mut fields: Vec<Field> = batch
        .schema()
        .fields()
        .iter()
        .map(|f| f.as_ref().clone())
        .collect();
    fields[pk_idx] = Field::new(
        "__primary_key",
        DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Binary)),
        false,
    );
    let new_schema = Arc::new(Schema::new(fields));

    RecordBatch::try_new(new_schema, columns).context(NewRecordBatchSnafu)
}

async fn run_gpu_index_build(
    env: &crate::compaction::offline_runner::OfflineCompactionEnv,
    baseline: GpuIndexBuildBaseline,
) -> Result<OfflineIndexBuildResult> {
    let compaction_region = &env.compaction_region;
    let output = &env.picker_output.outputs[0];
    let _input_path = &output.inputs[0].meta_ref().clone();

    let region_id = compaction_region.region_id;
    let _task_id = compaction_region.task_id;
    let append_mode = compaction_region.current_version.options.append_mode;
    let merge_mode = MergeMode::LastRow;
    let flat_format = compaction_region
        .current_version
        .options
        .sst_format
        .map(|f| f == crate::sst::FormatType::Flat)
        .unwrap_or(
            compaction_region
                .engine_config
                .default_experimental_flat_format,
        );
    let write_opts = WriteOptions {
        write_buffer_size: compaction_region.engine_config.sst_write_buffer_size,
        max_file_size: env.picker_output.max_file_size,
        ..Default::default()
    };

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
        .map(|f| f.meta_ref().sequence)
        .max()
        .flatten();
    let index_options = compaction_region
        .current_version
        .options
        .index_options
        .clone();
    let inverted_index_config = compaction_region.engine_config.inverted_index.clone();
    let fulltext_index_config = compaction_region.engine_config.fulltext_index.clone();
    let bloom_filter_index_config = compaction_region.engine_config.bloom_filter_index.clone();

    // Build inputs.
    let mut input_paths = Vec::with_capacity(output.inputs.len());
    let mut input_cstrs = Vec::with_capacity(output.inputs.len());
    let mut inputs = Vec::with_capacity(output.inputs.len());
    for file in &output.inputs {
        let object_path = file.file_path(table_dir, path_type);
        let local_path = GpuCompactor::to_local_abs_path(&fs_root, &object_path);
        input_paths.push(local_path);
        let c_path = CString::new(input_paths.last().unwrap().as_str()).map_err(|e| {
            crate::error::Error::External {
                source: BoxedError::new(PlainError::new(e.to_string(), StatusCode::Internal)),
                context: "invalid input path".to_string(),
                location: snafu::Location::generate(),
            }
        })?;
        let override_sequence = file
            .meta_ref()
            .sequence
            .map(|s| s.get())
            .unwrap_or_default();
        inputs.push(GpuCompactionInput {
            path_ptr: c_path.as_ptr(),
            path_len: input_paths.last().unwrap().len(),
            has_override_sequence: u8::from(file.meta_ref().sequence.is_some()),
            override_sequence,
        });
        input_cstrs.push(c_path);
    }

    // Build outputs.
    let output_file_id = FileId::random();
    let sst_path = location::sst_file_path(
        table_dir,
        RegionFileId::new(region_id, output_file_id),
        path_type,
    );
    let index_path = location::index_file_path(
        table_dir,
        RegionFileId::new(region_id, output_file_id),
        path_type,
    );
    let local_sst_path = GpuCompactor::to_local_abs_path(&fs_root, &sst_path);
    let local_index_path = GpuCompactor::to_local_abs_path(&fs_root, &index_path);
    if let Some(parent) = Path::new(&local_sst_path).parent() {
        std::fs::create_dir_all(parent).map_err(|e| crate::error::Error::External {
            source: BoxedError::new(PlainError::new(e.to_string(), StatusCode::Internal)),
            context: format!("failed to create output dir: {}", parent.display()),
            location: snafu::Location::generate(),
        })?;
    }
    if let Some(parent) = Path::new(&local_index_path).parent() {
        std::fs::create_dir_all(parent).map_err(|e| crate::error::Error::External {
            source: BoxedError::new(PlainError::new(e.to_string(), StatusCode::Internal)),
            context: format!("failed to create output dir: {}", parent.display()),
            location: snafu::Location::generate(),
        })?;
    }

    let c_sst =
        CString::new(local_sst_path.as_str()).map_err(|e| crate::error::Error::External {
            source: BoxedError::new(PlainError::new(e.to_string(), StatusCode::Internal)),
            context: "invalid output path".to_string(),
            location: snafu::Location::generate(),
        })?;
    let c_index =
        CString::new(local_index_path.as_str()).map_err(|e| crate::error::Error::External {
            source: BoxedError::new(PlainError::new(e.to_string(), StatusCode::Internal)),
            context: "invalid output index path".to_string(),
            location: snafu::Location::generate(),
        })?;
    let outputs = [GpuCompactionOutput {
        parquet_path_ptr: c_sst.as_ptr(),
        parquet_path_len: local_sst_path.len(),
        index_path_ptr: c_index.as_ptr(),
        index_path_len: local_index_path.len(),
    }];

    let meta_json = compaction_region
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
        .map(|f| f.name().as_str())
        .collect::<Vec<_>>()
        .join("\n")
        .into_bytes();
    let output_time_unit = output
        .output_time_range
        .as_ref()
        .and_then(|r| r.start().as_ref().map(|v| v.unit()))
        .or_else(|| {
            output
                .output_time_range
                .as_ref()
                .and_then(|r| r.end().as_ref().map(|v| v.unit()))
        })
        .unwrap_or(common_time::timestamp::TimeUnit::Millisecond);
    let has_time_range_start = output
        .output_time_range
        .as_ref()
        .and_then(|r| r.start().as_ref())
        .is_some();
    let has_time_range_end = output
        .output_time_range
        .as_ref()
        .and_then(|r| r.end().as_ref())
        .is_some();

    let options = GpuCompactionOptions {
        filter_deleted: u8::from(output.filter_deleted),
        delete_op_type: api::v1::OpType::Delete as u8,
        append_mode: u8::from(append_mode),
        merge_mode: merge_mode as i32,
        merge_backend: match baseline {
            GpuIndexBuildBaseline::Ours => 0, // Custom
            GpuIndexBuildBaseline::Cudf => 1, // Cudf
        },
        flat_format: u8::from(flat_format),
        row_group_size: write_opts.row_group_size as u32,
        has_output_time_range: u8::from(output.output_time_range.is_some()),
        has_output_time_range_start: u8::from(has_time_range_start),
        has_output_time_range_end: u8::from(has_time_range_end),
        output_time_range_start: output
            .output_time_range
            .as_ref()
            .and_then(|r| r.start().as_ref().map(|v| v.value()))
            .unwrap_or_default(),
        output_time_range_end: output
            .output_time_range
            .as_ref()
            .and_then(|r| r.end().as_ref().map(|v| v.value()))
            .unwrap_or_default(),
        output_time_range_unit: GpuCompactor::time_unit_to_i32(output_time_unit),
        metadata_json_ptr: meta_json.as_ptr(),
        metadata_json_len: meta_json.len(),
        time_index_column_name_ptr: time_index_column_name.as_ptr(),
        time_index_column_name_len: time_index_column_name.len(),
        output_column_names_ptr: output_column_names.as_ptr(),
        output_column_names_len: output_column_names.len(),
        tag_index_mode: 0,
        tag_index_segment_row_count: 0,
        dense_pk_column_ids: std::ptr::null(),
        dense_pk_indexed_mask: std::ptr::null(),
        dense_pk_num_fields: 0,
        io_mode: 0,
        memory_budget_bytes: 0,
        prefetch: 0,
        write_coalescing: 0,
    };

    // Create job.
    let mut job = GpuCompactionJob(std::ptr::null_mut());
    let mut err_buf = vec![0_i8; GPU_ERR_BUF_LEN];
    let status = unsafe {
        gpu_job_create(
            inputs.as_ptr(),
            inputs.len(),
            &options,
            &mut job,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    if status != 0 {
        let err_msg = unsafe {
            std::ffi::CStr::from_ptr(err_buf.as_ptr())
                .to_string_lossy()
                .to_string()
        };
        return Err(crate::error::Error::External {
            source: BoxedError::new(PlainError::new(err_msg, StatusCode::Internal)),
            context: "gpu_job_create failed".to_string(),
            location: snafu::Location::generate(),
        });
    }

    // Phase 1: Pre-load data to GPU (read + compute, NOT timed).
    {
        let mut profile = GpuCompactionProfile::default();
        let mut err_buf = vec![0_i8; GPU_ERR_BUF_LEN];
        let status =
            unsafe { gpu_job_wait_read(job, &mut profile, err_buf.as_mut_ptr(), err_buf.len()) };
        if status != 0 {
            let err_msg = unsafe {
                std::ffi::CStr::from_ptr(err_buf.as_ptr())
                    .to_string_lossy()
                    .to_string()
            };
            unsafe { gpu_job_destroy(job) };
            return Err(crate::error::Error::External {
                source: BoxedError::new(PlainError::new(err_msg, StatusCode::Internal)),
                context: "gpu_job_wait_read failed".to_string(),
                location: snafu::Location::generate(),
            });
        }

        let file_meta = output.inputs[0].meta_ref();
        let selection = GpuRowGroupRange {
            input_index: 0,
            row_group_start: 0,
            row_group_count: file_meta.num_row_groups as u32,
            row_offset: 0,
            num_rows: file_meta.num_rows,
        };
        let mut compute_handle = GpuComputeHandle(std::ptr::null_mut());
        let status = unsafe {
            gpu_job_start_compute(
                job,
                &selection,
                1,
                0,
                &mut compute_handle,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if status != 0 {
            let err_msg = unsafe {
                std::ffi::CStr::from_ptr(err_buf.as_ptr())
                    .to_string_lossy()
                    .to_string()
            };
            unsafe { gpu_job_destroy(job) };
            return Err(crate::error::Error::External {
                source: BoxedError::new(PlainError::new(err_msg, StatusCode::Internal)),
                context: "gpu_job_start_compute failed".to_string(),
                location: snafu::Location::generate(),
            });
        }

        let mut result = GpuCompactionResult {
            parquet_file_size: 0,
            index_file_size: 0,
            num_rows: 0,
            num_row_groups: 0,
            num_series: 0,
            min_ts: 0,
            max_ts: 0,
            ts_unit: GpuCompactor::time_unit_to_i32(common_time::timestamp::TimeUnit::Millisecond),
            available_index_mask: 0,
        };
        let mut compute_profile = GpuCompactionProfile::default();
        let status = unsafe {
            gpu_job_wait_compute(
                compute_handle,
                &mut result,
                &mut compute_profile,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if status != 0 {
            let err_msg = unsafe {
                std::ffi::CStr::from_ptr(err_buf.as_ptr())
                    .to_string_lossy()
                    .to_string()
            };
            unsafe { gpu_job_destroy(job) };
            return Err(crate::error::Error::External {
                source: BoxedError::new(PlainError::new(err_msg, StatusCode::Internal)),
                context: "gpu_job_wait_compute failed".to_string(),
                location: snafu::Location::generate(),
            });
        }
    }

    // Phase 2: Build index (timed).
    let mut results = vec![GpuCompactionResult {
        parquet_file_size: 0,
        index_file_size: 0,
        num_rows: 0,
        num_row_groups: 0,
        num_series: 0,
        min_ts: 0,
        max_ts: 0,
        ts_unit: GpuCompactor::time_unit_to_i32(common_time::timestamp::TimeUnit::Millisecond),
        available_index_mask: 0,
    }];
    let mut outputs_written = 0usize;
    let mut write_profile = GpuCompactionProfile::default();
    let mut tag_inverted_result = GpuTagInvertedResult(std::ptr::null_mut());
    let mut err_buf = vec![0_i8; GPU_ERR_BUF_LEN];

    let index_elapsed_ms;
    let index_output: IndexOutput;
    let compute_ms;
    let transfer_ms;
    let convert_ms;
    let write_ms;

    match baseline {
        GpuIndexBuildBaseline::Ours => {
            let mut file_meta_out = FileMeta {
                region_id,
                file_id: output_file_id,
                time_range: (
                    Timestamp::new(0, common_time::timestamp::TimeUnit::Millisecond),
                    Timestamp::new(0, common_time::timestamp::TimeUnit::Millisecond),
                ),
                level: output.output_level,
                file_size: 0,
                available_indexes: Default::default(),
                index_file_size: 0,
                index_file_id: None,
                num_rows: 0,
                num_row_groups: 0,
                sequence: max_sequence,
                partition_expr: None,
                num_series: 0,
            };

            let dense_string_pk_info =
                GpuCompactor::dense_string_pk_indexed_mask(compaction_region);
            let tag_grouped_segment_row_count = dense_string_pk_info.as_ref().and_then(|_| {
                GpuCompactor::sync_tag_inverted_segment_row_count(compaction_region, &write_opts)
            });

            if tag_grouped_segment_row_count.is_none() {
                return Err(crate::error::Error::External {
                    source: BoxedError::new(PlainError::new(
                        "tag-grouped inverted index build not available for this dataset"
                            .to_string(),
                        StatusCode::Internal,
                    )),
                    context: "ours baseline requires dense string PK with indexed tags".to_string(),
                    location: snafu::Location::generate(),
                });
            }

            let (column_ids, indexed_mask) = dense_string_pk_info.as_ref().unwrap();
            let segment_row_count = tag_grouped_segment_row_count.unwrap().get() as u32;

            let status = unsafe {
                gpu_job_write_outputs_with_tag_inverted(
                    job,
                    outputs.as_ptr(),
                    outputs.len(),
                    results.as_mut_ptr(),
                    results.len(),
                    &mut outputs_written,
                    &mut write_profile,
                    segment_row_count,
                    column_ids.as_ptr(),
                    indexed_mask.as_ptr(),
                    column_ids.len(),
                    &mut tag_inverted_result,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if status != 0 {
                let err_msg = unsafe {
                    std::ffi::CStr::from_ptr(err_buf.as_ptr())
                        .to_string_lossy()
                        .to_string()
                };
                if !tag_inverted_result.0.is_null() {
                    unsafe { gpu_tag_inverted_destroy(tag_inverted_result) };
                }
                unsafe { gpu_job_destroy(job) };
                return Err(crate::error::Error::External {
                    source: BoxedError::new(PlainError::new(
                        format!(
                            "gpu_job_write_outputs_with_tag_inverted failed: {}",
                            err_msg
                        ),
                        StatusCode::Internal,
                    )),
                    context: "gpu_job_write_outputs_with_tag_inverted failed".to_string(),
                    location: snafu::Location::generate(),
                });
            }

            if outputs_written > 0 {
                let result = results[0];
                file_meta_out.time_range = (
                    Timestamp::new(
                        result.min_ts,
                        GpuCompactor::time_unit_from_i32(result.ts_unit),
                    ),
                    Timestamp::new(
                        result.max_ts,
                        GpuCompactor::time_unit_from_i32(result.ts_unit),
                    ),
                );
                file_meta_out.file_size = result.parquet_file_size;
                file_meta_out.available_indexes =
                    GpuCompactor::available_indexes_from_mask(result.available_index_mask);
                file_meta_out.index_file_size = result.index_file_size;
                file_meta_out.num_rows = result.num_rows;
                file_meta_out.num_row_groups = result.num_row_groups;
                file_meta_out.num_series = result.num_series;
            }

            if !tag_inverted_result.0.is_null() {
                // Timing: GPU index build (from C++ profile) + D2H + CPU puffin write.
                compute_ms = write_profile.index_build_ms as f64;
                convert_ms = 0.0;

                let transfer_start = Instant::now();
                let flat =
                    unsafe { GpuCompactor::export_tag_inverted_grouped(tag_inverted_result)? };
                transfer_ms = transfer_start.elapsed().as_secs_f64() * 1000.0;

                let write_start = Instant::now();
                let index_result = build_tag_inverted_index_from_gpu_tag_grouped(
                    &compaction_region.region_metadata,
                    &compaction_region.access_layer,
                    &file_meta_out,
                    &index_options,
                    &inverted_index_config,
                    write_opts.row_group_size,
                    flat.entry_column_ids,
                    flat.entry_value_offsets,
                    flat.entry_segment_starts,
                    flat.entry_segment_counts,
                    flat.value_bytes,
                    flat.segment_ids,
                    flat.null_column_ids,
                    flat.null_segment_ids,
                )
                .await?;
                write_ms = write_start.elapsed().as_secs_f64() * 1000.0;

                index_elapsed_ms = compute_ms + transfer_ms + write_ms;
                index_output = index_result;
            } else {
                compute_ms = 0.0;
                transfer_ms = 0.0;
                convert_ms = 0.0;
                write_ms = 0.0;
                index_elapsed_ms = 0.0;
                index_output = IndexOutput::default();
            }

            if !tag_inverted_result.0.is_null() {
                unsafe { gpu_tag_inverted_destroy(tag_inverted_result) };
            }
        }
        GpuIndexBuildBaseline::Cudf => {
            // Phase 2: Export GPU results via Arrow IPC, then build index on CPU.
            // Timing covers D2H transfer + CPU index build only (no GPU Parquet write).
            let transfer_start = Instant::now();

            let mut ipc_data: *const u8 = std::ptr::null();
            let mut ipc_size: usize = 0;
            let mut ipc_handle: *mut std::ffi::c_void = std::ptr::null_mut();
            let mut err_buf = vec![0_i8; GPU_ERR_BUF_LEN];
            let export_status = unsafe {
                gpu_job_export_to_ipc_buffer(
                    job,
                    &mut ipc_data,
                    &mut ipc_size,
                    &mut ipc_handle,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if export_status != 0 {
                let err_msg = unsafe {
                    std::ffi::CStr::from_ptr(err_buf.as_ptr())
                        .to_string_lossy()
                        .to_string()
                };
                unsafe { gpu_job_destroy(job) };
                return Err(crate::error::Error::External {
                    source: BoxedError::new(PlainError::new(err_msg, StatusCode::Internal)),
                    context: "gpu_job_export_to_ipc_buffer failed".to_string(),
                    location: snafu::Location::generate(),
                });
            }

            // Read IPC stream into RecordBatches (this is the D2H data already in host memory).
            let ipc_slice = unsafe { std::slice::from_raw_parts(ipc_data, ipc_size) };
            let cursor = std::io::Cursor::new(ipc_slice);
            let mut reader = StreamReader::try_new(cursor, None).map_err(|e| {
                unsafe { gpu_job_ipc_buffer_destroy(ipc_handle) };
                unsafe { gpu_job_destroy(job) };
                crate::error::Error::External {
                    source: BoxedError::new(PlainError::new(e.to_string(), StatusCode::Internal)),
                    context: "Arrow IPC stream reader creation failed".to_string(),
                    location: snafu::Location::generate(),
                }
            })?;
            transfer_ms = transfer_start.elapsed().as_secs_f64() * 1000.0;

            let indexer_builder = IndexerBuilderImpl {
                build_type: IndexBuildType::Manual,
                metadata: compaction_region.region_metadata.clone(),
                row_group_size: write_opts.write_buffer_size.as_bytes() as usize,
                puffin_manager: compaction_region.access_layer.build_puffin_manager(),
                intermediate_manager: compaction_region
                    .access_layer
                    .intermediate_manager()
                    .clone(),
                index_options: index_options.clone(),
                inverted_index_config: inverted_index_config.clone(),
                fulltext_index_config: fulltext_index_config.clone(),
                bloom_filter_index_config: bloom_filter_index_config.clone(),
            };
            let mut indexer = indexer_builder.build(output_file_id).await;

            let mut total_rows = 0usize;
            let mut num_batches = 0usize;
            let read_format = PrimaryKeyReadFormat::new(
                compaction_region.region_metadata.clone(),
                compaction_region
                    .region_metadata
                    .column_metadatas
                    .iter()
                    .map(|c| c.column_id),
            );

            // Split CUDF timing into transfer (D2H), convert (IPC+fix+format), compute (index), write.
            let convert_start = Instant::now();
            let mut all_batches: Vec<std::collections::VecDeque<crate::read::Batch>> = Vec::new();
            for batch_result in &mut reader {
                let record_batch: RecordBatch = batch_result.map_err(|e| {
                    unsafe { gpu_job_ipc_buffer_destroy(ipc_handle) };
                    unsafe { gpu_job_destroy(job) };
                    crate::error::Error::External {
                        source: BoxedError::new(PlainError::new(
                            e.to_string(),
                            StatusCode::Internal,
                        )),
                        context: "Arrow IPC stream read failed".to_string(),
                        location: snafu::Location::generate(),
                    }
                })?;
                total_rows += record_batch.num_rows();

                let fixed_batch = fix_primary_key_column(&record_batch).inspect_err(|_| {
                    unsafe { gpu_job_ipc_buffer_destroy(ipc_handle) };
                    unsafe { gpu_job_destroy(job) };
                })?;

                let mut batches = std::collections::VecDeque::new();
                if let Err(e) = read_format.convert_record_batch(&fixed_batch, None, &mut batches) {
                    unsafe { gpu_job_ipc_buffer_destroy(ipc_handle) };
                    unsafe { gpu_job_destroy(job) };
                    return Err(e);
                }
                num_batches += batches.len();
                all_batches.push(batches);
            }
            convert_ms = convert_start.elapsed().as_secs_f64() * 1000.0;

            let compute_start = Instant::now();
            for batches in &mut all_batches {
                for mut batch in batches.drain(..) {
                    indexer.update(&mut batch).await;
                }
            }
            compute_ms = compute_start.elapsed().as_secs_f64() * 1000.0;

            let write_start = Instant::now();
            index_output = indexer.finish().await;
            write_ms = write_start.elapsed().as_secs_f64() * 1000.0;

            let index_elapsed_ms = transfer_ms + compute_ms + write_ms;

            unsafe { gpu_job_ipc_buffer_destroy(ipc_handle) };
            unsafe { gpu_job_destroy(job) };

            let output_file_meta = FileMeta {
                region_id,
                file_id: output_file_id,
                time_range: (
                    Timestamp::new(0, common_time::timestamp::TimeUnit::Millisecond),
                    Timestamp::new(0, common_time::timestamp::TimeUnit::Millisecond),
                ),
                level: output.output_level,
                file_size: 0,
                available_indexes: Default::default(),
                index_file_size: 0,
                index_file_id: None,
                num_rows: total_rows as u64,
                num_row_groups: num_batches as u64,
                sequence: max_sequence,
                partition_expr: None,
                num_series: 0,
            };

            return Ok(build_result(
                OfflineIndexBuildBaseline::Cudf,
                Path::new(&input_paths[0]),
                &output_file_meta,
                index_elapsed_ms,
                compute_ms,
                transfer_ms,
                convert_ms,
                write_ms,
                &index_output,
            ));
        }
    }

    unsafe { gpu_job_destroy(job) };

    let baseline_enum = match baseline {
        GpuIndexBuildBaseline::Cudf => OfflineIndexBuildBaseline::Cudf,
        GpuIndexBuildBaseline::Ours => OfflineIndexBuildBaseline::Ours,
    };

    Ok(build_result(
        baseline_enum,
        Path::new(&input_paths[0]),
        output.inputs[0].meta_ref(),
        index_elapsed_ms,
        compute_ms,
        transfer_ms,
        convert_ms,
        write_ms,
        &index_output,
    ))
}

#[allow(clippy::too_many_arguments)]
fn build_result(
    baseline: OfflineIndexBuildBaseline,
    input_path: &Path,
    file_meta: &FileMeta,
    index_elapsed_ms: f64,
    compute_ms: f64,
    transfer_ms: f64,
    convert_ms: f64,
    write_ms: f64,
    index_output: &IndexOutput,
) -> OfflineIndexBuildResult {
    OfflineIndexBuildResult {
        baseline,
        input_path: input_path.display().to_string(),
        rows: file_meta.num_rows,
        row_groups: file_meta.num_row_groups,
        index_elapsed_ms,
        compute_ms,
        transfer_ms,
        convert_ms,
        write_ms,
        index_file_size: index_output.file_size,
        index_path: if index_output.inverted_index.is_available() {
            "inverted_index".to_string()
        } else {
            "none".to_string()
        },
        index_available: if index_output.inverted_index.is_available() {
            "true".to_string()
        } else {
            "false".to_string()
        },
    }
}
