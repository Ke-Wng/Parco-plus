//! Native cuDF range execution and synchronous tag-index integration.

use crate::compaction::gpu_compactor::*;

/// Copies an exported array, allowing C++ empty vectors to use a null pointer.
///
/// # Safety
/// For nonzero lengths, `data` must point to `len` initialized, aligned elements.
unsafe fn copy_exported_array<T: Copy>(data: *const T, len: usize) -> Vec<T> {
    if len == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(data, len) }.to_vec()
    }
}

pub(crate) struct GpuTagInvertedFlat {
    pub(crate) entry_column_ids: Vec<u32>,
    pub(crate) entry_value_offsets: Vec<u32>,
    pub(crate) entry_segment_starts: Vec<u32>,
    pub(crate) entry_segment_counts: Vec<u32>,
    pub(crate) value_bytes: Vec<u8>,
    pub(crate) segment_ids: Vec<u32>,
    pub(crate) null_column_ids: Vec<u32>,
    pub(crate) null_segment_ids: Vec<u32>,
}

impl GpuCompactor {
    pub(crate) fn merge_backend_to_i32(backend: GpuMergeBackend) -> i32 {
        match backend {
            GpuMergeBackend::Custom => 0,
            GpuMergeBackend::Cudf => 1,
        }
    }

    pub(crate) fn to_local_abs_path(fs_root: &str, path: &str) -> String {
        let path_ref = Path::new(path);
        if path_ref.is_absolute() {
            path.to_string()
        } else {
            Path::new(fs_root).join(path).to_string_lossy().to_string()
        }
    }

    pub(crate) fn time_unit_from_i32(unit: i32) -> TimeUnit {
        match unit {
            0 => TimeUnit::Second,
            1 => TimeUnit::Millisecond,
            2 => TimeUnit::Microsecond,
            3 => TimeUnit::Nanosecond,
            _ => TimeUnit::Millisecond,
        }
    }

    pub(crate) fn time_unit_to_i32(unit: TimeUnit) -> i32 {
        match unit {
            TimeUnit::Second => 0,
            TimeUnit::Millisecond => 1,
            TimeUnit::Microsecond => 2,
            TimeUnit::Nanosecond => 3,
        }
    }

    pub(crate) fn available_indexes_from_mask(mask: u32) -> smallvec::SmallVec<[IndexType; 4]> {
        let mut indexes = smallvec::SmallVec::new();
        if mask & GPU_INDEX_INVERTED != 0 {
            indexes.push(IndexType::InvertedIndex);
        }
        if mask & GPU_INDEX_FULLTEXT != 0 {
            indexes.push(IndexType::FulltextIndex);
        }
        if mask & GPU_INDEX_BLOOM != 0 {
            indexes.push(IndexType::BloomFilterIndex);
        }
        indexes
    }

    pub(super) fn should_use_sync_tag_inverted(
        build_mode: IndexBuildMode,
        merge_backend: GpuMergeBackend,
        inverted_on_compaction: bool,
        indexed_columns_are_all_tags: bool,
    ) -> bool {
        build_mode == IndexBuildMode::Sync
            && merge_backend == GpuMergeBackend::Custom
            && inverted_on_compaction
            && indexed_columns_are_all_tags
    }

    pub(crate) fn dense_string_pk_indexed_mask(
        compaction_region: &CompactionRegion,
    ) -> Option<(Vec<u32>, Vec<u8>)> {
        let metadata = &compaction_region.region_metadata;
        if metadata.primary_key_encoding != store_api::codec::PrimaryKeyEncoding::Dense {
            return None;
        }

        let indexed_column_ids = metadata
            .inverted_indexed_column_ids(
                compaction_region
                    .current_version
                    .options
                    .index_options
                    .inverted_index
                    .ignore_column_ids
                    .iter(),
            )
            .into_iter()
            .collect::<std::collections::HashSet<_>>();
        if indexed_column_ids.is_empty() {
            return None;
        }

        let mut column_ids = Vec::new();
        let mut indexed_mask = Vec::new();
        for column in metadata.primary_key_columns() {
            if column.column_schema.data_type != ConcreteDataType::string_datatype() {
                return None;
            }
            column_ids.push(column.column_id);
            indexed_mask.push(u8::from(indexed_column_ids.contains(&column.column_id)));
        }

        if indexed_mask.iter().all(|v| *v == 0) {
            return None;
        }

        Some((column_ids, indexed_mask))
    }

    pub(crate) fn normalize_sync_tag_inverted_segment_row_count(
        segment_row_count: usize,
        row_group_size: usize,
    ) -> Option<NonZeroUsize> {
        let mut segment_row_count = NonZeroUsize::new(segment_row_count)?;
        let row_group_size = NonZeroUsize::new(row_group_size)?;
        if row_group_size.get() % segment_row_count.get() != 0 {
            segment_row_count = row_group_size;
        }
        Some(segment_row_count)
    }

    pub(crate) fn sync_tag_inverted_segment_row_count(
        compaction_region: &CompactionRegion,
        write_opts: &WriteOptions,
    ) -> Option<NonZeroUsize> {
        let metadata = &compaction_region.region_metadata;
        let indexed_column_ids = metadata.inverted_indexed_column_ids(
            compaction_region
                .current_version
                .options
                .index_options
                .inverted_index
                .ignore_column_ids
                .iter(),
        );
        if indexed_column_ids.is_empty()
            || indexed_column_ids.iter().any(|column_id| {
                metadata
                    .column_by_id(*column_id)
                    .is_none_or(|column| column.semantic_type != api::v1::SemanticType::Tag)
            })
            || !Self::should_use_sync_tag_inverted(
                compaction_region.engine_config.index.build_mode.clone(),
                compaction_region.engine_config.gpu_compactor.merge_backend,
                compaction_region
                    .engine_config
                    .inverted_index
                    .create_on_compaction
                    .auto(),
                true,
            )
        {
            return None;
        }

        Self::normalize_sync_tag_inverted_segment_row_count(
            compaction_region
                .current_version
                .options
                .index_options
                .inverted_index
                .segment_row_count,
            write_opts.row_group_size,
        )
    }

    pub(crate) unsafe fn export_tag_inverted_grouped(
        result: GpuTagInvertedResult,
    ) -> Result<GpuTagInvertedFlat> {
        let mut entry_column_ids = std::ptr::null();
        let mut entry_value_offsets = std::ptr::null();
        let mut entry_segment_starts = std::ptr::null();
        let mut entry_segment_counts = std::ptr::null();
        let mut entry_len = 0usize;
        let mut value_bytes = std::ptr::null();
        let mut value_bytes_len = 0usize;
        let mut segment_ids = std::ptr::null();
        let mut segment_ids_len = 0usize;
        let mut null_column_ids = std::ptr::null();
        let mut null_segment_ids = std::ptr::null();
        let mut null_len = 0usize;
        let mut err_buf = vec![0_i8; GPU_ERR_BUF_LEN];
        let status = unsafe {
            gpu_tag_inverted_export_flat(
                result,
                &mut entry_column_ids,
                &mut entry_value_offsets,
                &mut entry_segment_starts,
                &mut entry_segment_counts,
                &mut entry_len,
                &mut value_bytes,
                &mut value_bytes_len,
                &mut segment_ids,
                &mut segment_ids_len,
                &mut null_column_ids,
                &mut null_segment_ids,
                &mut null_len,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if status != 0 {
            let err_msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                .to_string_lossy()
                .to_string();
            return Err(crate::error::Error::External {
                source: BoxedError::new(PlainError::new(err_msg, StatusCode::Internal)),
                context: "gpu_tag_inverted_export_flat failed".to_string(),
                location: snafu::Location::generate(),
            });
        }
        Ok(GpuTagInvertedFlat {
            entry_column_ids: unsafe { copy_exported_array(entry_column_ids, entry_len) },
            entry_value_offsets: unsafe {
                copy_exported_array(entry_value_offsets, entry_len.saturating_add(1))
            },
            entry_segment_starts: unsafe { copy_exported_array(entry_segment_starts, entry_len) },
            entry_segment_counts: unsafe { copy_exported_array(entry_segment_counts, entry_len) },
            value_bytes: unsafe { copy_exported_array(value_bytes, value_bytes_len) },
            segment_ids: unsafe { copy_exported_array(segment_ids, segment_ids_len) },
            null_column_ids: unsafe { copy_exported_array(null_column_ids, null_len) },
            null_segment_ids: unsafe { copy_exported_array(null_segment_ids, null_len) },
        })
    }

    pub(super) async fn merge_single_output_cudf(
        compaction_region: CompactionRegion,
        output: CompactionOutput,
        shard_id: u64,
        write_opts: WriteOptions,
    ) -> Result<SingleOutputMergeResult> {
        let _gpu_permit = GPU_COMPACTION_PERMIT.acquire().await.map_err(|error| {
            crate::error::Error::External {
                source: BoxedError::new(PlainError::new(error.to_string(), StatusCode::Internal)),
                context: "failed to acquire the GPU compaction permit".to_string(),
                location: snafu::Location::generate(),
            }
        })?;
        assert!(
            is_local_fs(&compaction_region.access_layer),
            "GPU compactor requires local filesystem storage"
        );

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
        let backend_name = "gpu-cudf";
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
        let task_start = Instant::now();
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
        let has_inverted_index_columns =
            has_inverted_indexed_columns(&compaction_region.region_metadata, &index_options);
        let inverted_index_config = compaction_region.engine_config.inverted_index.clone();
        let fulltext_index_config = compaction_region.engine_config.fulltext_index.clone();
        let bloom_filter_index_config = compaction_region.engine_config.bloom_filter_index.clone();
        let input_files = &output.inputs;
        let map_cudf_error = |message: String| crate::error::Error::External {
            source: BoxedError::new(PlainError::new(message, StatusCode::Internal)),
            context: "cuDF range planning failed".to_string(),
            location: snafu::Location::generate(),
        };
        let (free_memory, _) = runtime_gpu_memory_info().map_err(&map_cudf_error)?;
        let memory_budget = compaction_region
            .engine_config
            .gpu_compactor
            .memory_budget
            .map_or(free_memory, |budget| budget.0.min(free_memory));
        let cudf_profile = cudf_partition::plan(&compaction_region, &output, memory_budget)
            .await
            .map_err(&map_cudf_error)?;
        let mut aggregate_profile = GpuCompactionProfile::default();
        let mut cpu_index_ms = 0.0;
        let mut output_files = Vec::new();
        for partition in &cudf_profile.partitions {
            let input_total_size = partition.compressed_input_bytes;
            let output_count = if let Some(max_size) = write_opts.max_file_size {
                let max_size = u64::try_from(max_size).unwrap_or(u64::MAX).max(1);
                let chunks = input_total_size.saturating_add(max_size.saturating_sub(1)) / max_size;
                usize::try_from(chunks.max(1)).unwrap_or(usize::MAX)
            } else {
                1
            };

            let mut output_plans = Vec::with_capacity(output_count);
            for _ in 0..output_count {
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
                output_plans.push((output_file_id, sst_path, index_path));
            }

            let (results, outputs_written, profile) = {
                let mut input_paths = Vec::with_capacity(output.inputs.len());
                let mut input_cstrs = Vec::with_capacity(output.inputs.len());
                let mut inputs = Vec::with_capacity(output.inputs.len());
                for file in &output.inputs {
                    let object_path = file.file_path(table_dir, path_type);
                    let local_path = Self::to_local_abs_path(&fs_root, &object_path);
                    input_paths.push(local_path);
                    let c_path =
                        CString::new(input_paths.last().unwrap().as_str()).map_err(|e| {
                            crate::error::Error::External {
                                source: BoxedError::new(PlainError::new(
                                    e.to_string(),
                                    StatusCode::Internal,
                                )),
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

                let mut output_local_paths = Vec::with_capacity(output_plans.len());
                let mut output_index_local_paths = Vec::with_capacity(output_plans.len());
                let mut output_path_cstrs = Vec::with_capacity(output_plans.len());
                let mut output_index_cstrs = Vec::with_capacity(output_plans.len());
                let mut outputs = Vec::with_capacity(output_plans.len());
                for (_, object_sst_path, object_index_path) in &output_plans {
                    let local_sst_path = Self::to_local_abs_path(&fs_root, object_sst_path);
                    let local_index_path = Self::to_local_abs_path(&fs_root, object_index_path);
                    if let Some(parent) = Path::new(&local_sst_path).parent() {
                        std::fs::create_dir_all(parent).map_err(|e| {
                            crate::error::Error::External {
                                source: BoxedError::new(PlainError::new(
                                    e.to_string(),
                                    StatusCode::Internal,
                                )),
                                context: format!(
                                    "failed to create output dir: {}",
                                    parent.display()
                                ),
                                location: snafu::Location::generate(),
                            }
                        })?;
                    }
                    if let Some(parent) = Path::new(&local_index_path).parent() {
                        std::fs::create_dir_all(parent).map_err(|e| {
                            crate::error::Error::External {
                                source: BoxedError::new(PlainError::new(
                                    e.to_string(),
                                    StatusCode::Internal,
                                )),
                                context: format!(
                                    "failed to create output dir: {}",
                                    parent.display()
                                ),
                                location: snafu::Location::generate(),
                            }
                        })?;
                    }
                    output_local_paths.push(local_sst_path);
                    output_index_local_paths.push(local_index_path);
                    let c_sst =
                        CString::new(output_local_paths.last().unwrap().as_str()).map_err(|e| {
                            crate::error::Error::External {
                                source: BoxedError::new(PlainError::new(
                                    e.to_string(),
                                    StatusCode::Internal,
                                )),
                                context: "invalid output path".to_string(),
                                location: snafu::Location::generate(),
                            }
                        })?;
                    let c_index = CString::new(output_index_local_paths.last().unwrap().as_str())
                        .map_err(|e| crate::error::Error::External {
                        source: BoxedError::new(PlainError::new(
                            e.to_string(),
                            StatusCode::Internal,
                        )),
                        context: "invalid output index path".to_string(),
                        location: snafu::Location::generate(),
                    })?;
                    outputs.push(GpuCompactionOutput {
                        parquet_path_ptr: c_sst.as_ptr(),
                        parquet_path_len: output_local_paths.last().unwrap().len(),
                        index_path_ptr: c_index.as_ptr(),
                        index_path_len: output_index_local_paths.last().unwrap().len(),
                    });
                    output_path_cstrs.push(c_sst);
                    output_index_cstrs.push(c_index);
                }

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
                    .unwrap_or(TimeUnit::Millisecond);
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
                    merge_backend: Self::merge_backend_to_i32(GpuMergeBackend::Cudf),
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
                    output_time_range_unit: Self::time_unit_to_i32(output_time_unit),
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
                    io_mode: match compaction_region.engine_config.gpu_compactor.io_mode {
                        crate::config::GpuIoMode::Gds => 0,
                        crate::config::GpuIoMode::HostStaged => 1,
                    },
                    memory_budget_bytes: memory_budget,
                    prefetch: 0,
                    write_coalescing: 0,
                };
                let mut results = vec![
                    GpuCompactionResult {
                        parquet_file_size: 0,
                        index_file_size: 0,
                        num_rows: 0,
                        num_row_groups: 0,
                        num_series: 0,
                        min_ts: 0,
                        max_ts: 0,
                        ts_unit: Self::time_unit_to_i32(TimeUnit::Millisecond),
                        available_index_mask: 0,
                    };
                    outputs.len()
                ];
                let mut outputs_written = 0usize;
                let mut err_buf = vec![0_i8; GPU_ERR_BUF_LEN];

                let mut profile = GpuCompactionProfile::default();
                let selections = partition
                    .row_groups
                    .iter()
                    .map(|&(input_index, row_group)| GpuRowGroupRange {
                        input_index,
                        row_group_start: row_group,
                        row_group_count: 1,
                        row_offset: 0,
                        num_rows: 0,
                    })
                    .collect::<Vec<_>>();
                let key_range = GpuPartitionKeyRange {
                    merge_free: 0,
                    has_start: u8::from(partition.start_pk.is_some()),
                    start_ptr: partition
                        .start_pk
                        .as_ref()
                        .map_or(std::ptr::null(), |key| key.as_ptr()),
                    start_len: partition.start_pk.as_ref().map_or(0, Vec::len),
                    has_end: u8::from(partition.end_pk.is_some()),
                    end_ptr: partition
                        .end_pk
                        .as_ref()
                        .map_or(std::ptr::null(), |key| key.as_ptr()),
                    end_len: partition.end_pk.as_ref().map_or(0, Vec::len),
                };
                let status = unsafe {
                    gpu_compact_selected_row_groups_run(
                        inputs.as_ptr(),
                        inputs.len(),
                        selections.as_ptr(),
                        selections.len(),
                        &key_range,
                        outputs.as_ptr(),
                        outputs.len(),
                        &options,
                        results.as_mut_ptr(),
                        results.len(),
                        &mut profile,
                        &mut outputs_written,
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                };

                if status != 0 {
                    let err_msg = unsafe {
                        CStr::from_ptr(err_buf.as_ptr())
                            .to_string_lossy()
                            .to_string()
                    };
                    warn!(err_msg, "GPU compaction C++ error");
                    return Err(crate::error::Error::External {
                        source: BoxedError::new(PlainError::new(err_msg, StatusCode::Internal)),
                        context: "gpu compaction failed".to_string(),
                        location: snafu::Location::generate(),
                    });
                }
                (results, outputs_written, profile)
            };

            aggregate_profile.read_ms += profile.read_ms;
            aggregate_profile.dict_ms += profile.dict_ms;
            aggregate_profile.sort_ms += profile.sort_ms;
            aggregate_profile.dedup_ms += profile.dedup_ms;
            aggregate_profile.materialize_ms += profile.materialize_ms;
            aggregate_profile.write_ms += profile.write_ms;
            aggregate_profile.other_ms += profile.other_ms;
            aggregate_profile.bucket_count += profile.bucket_count;
            for i in 0..outputs_written.min(output_plans.len()) {
                let result = results[i];
                let (output_file_id, sst_path, _index_path) = &output_plans[i];
                let mut output_file = FileMeta {
                    region_id,
                    file_id: *output_file_id,
                    time_range: (
                        Timestamp::new(result.min_ts, Self::time_unit_from_i32(result.ts_unit)),
                        Timestamp::new(result.max_ts, Self::time_unit_from_i32(result.ts_unit)),
                    ),
                    level: output.output_level,
                    file_size: result.parquet_file_size,
                    available_indexes: Self::available_indexes_from_mask(
                        result.available_index_mask,
                    ),
                    index_file_size: result.index_file_size,
                    index_file_id: None,
                    num_rows: result.num_rows,
                    num_row_groups: result.num_row_groups,
                    sequence: max_sequence,
                    partition_expr: None,
                    num_series: result.num_series,
                };
                if !has_inverted_index_columns {
                    log_index_build(
                        task_id,
                        region_id.as_u64(),
                        output_file.file_id,
                        "gpu-cudf",
                        "disabled",
                        "Compact",
                        0.0,
                        &IndexOutput::default(),
                    );
                } else if compaction_region.engine_config.index.build_mode == IndexBuildMode::Sync {
                    let index_start = Instant::now();
                    let index_output = build_indexes_from_existing_sst(
                        &compaction_region.region_metadata,
                        &compaction_region.access_layer,
                        &output_file,
                        &index_options,
                        &inverted_index_config,
                        &fulltext_index_config,
                        &bloom_filter_index_config,
                        write_opts.row_group_size,
                        IndexBuildType::Compact,
                    )
                    .await?;
                    let index_elapsed_ms = index_start.elapsed().as_secs_f64() * 1000.0;
                    cpu_index_ms += index_elapsed_ms;
                    common_telemetry::warn!(
                        "cuDF backend fell back to cpu_rebuild_from_sst for index build; \
                     streaming D2H not yet supported. task_id={} file_id={} elapsed_ms={}",
                        task_id,
                        output_file.file_id,
                        index_elapsed_ms,
                    );
                    log_index_build(
                        task_id,
                        region_id.as_u64(),
                        output_file.file_id,
                        "gpu-cudf",
                        "cpu_rebuild_from_sst",
                        "Compact",
                        index_elapsed_ms,
                        &index_output,
                    );
                    if index_output.file_size > 0 {
                        output_file.available_indexes = index_output.build_available_indexes();
                        output_file.index_file_size = index_output.file_size;
                        output_file.index_file_id = None;
                    }
                } else {
                    log_index_build(
                        task_id,
                        region_id.as_u64(),
                        output_file.file_id,
                        "gpu-cudf",
                        "async_skipped",
                        "Compact",
                        0.0,
                        &IndexOutput::default(),
                    );
                }
                let parquet_meta = MetadataLoader::new(
                    compaction_region.access_layer.object_store().clone(),
                    sst_path,
                    output_file.file_size,
                )
                .load()
                .await?;
                compaction_region.cache_manager.put_parquet_meta_data(
                    RegionFileId::new(region_id, output_file.file_id),
                    Arc::new(parquet_meta),
                );
                output_files.push(output_file);
            }
        }
        let mut profile = aggregate_profile;
        profile.total_ms = task_start.elapsed().as_millis() as i64;

        let mut metrics = Metrics::new(WriteType::Compaction);
        metrics.write_batch =
            std::time::Duration::from_millis(u64::try_from(profile.write_ms.max(0)).unwrap_or(0));
        metrics.observe();

        let region_metadata = compaction_region.region_metadata.clone();
        let partition_expr = match &region_metadata.partition_expr {
            None => None,
            Some(json_str) if json_str.is_empty() => None,
            Some(json_str) => PartitionExpr::from_json_str(json_str).with_context(|_| {
                InvalidPartitionExprSnafu {
                    expr: json_str.clone(),
                }
            })?,
        };

        for output_file in &mut output_files {
            output_file.partition_expr = partition_expr.clone();
        }
        // Native libcudf file I/O does not expose per-run transport byte counters.
        let gpu_io = GpuIoProfile {
            mode: compaction_region.engine_config.gpu_compactor.io_mode,
            gds_read_bytes: None,
            gds_write_bytes: None,
            host_staged_read_bytes: None,
            host_staged_write_bytes: None,
        };
        let profile = RustGpuCompactionProfile {
            total_ms: profile.total_ms,
            read_ms: profile.read_ms,
            dict_ms: profile.dict_ms,
            sort_ms: profile.sort_ms,
            dedup_ms: profile.dedup_ms,
            materialize_ms: profile.materialize_ms,
            index_build_ms: profile.index_build_ms,
            write_ms: profile.write_ms,
            other_ms: profile.other_ms,
            bucket_count: profile.bucket_count,
        };

        // Structured logging for GPU cudf compaction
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
            total_ms: profile.total_ms as f64,
            read_ms: Some(profile.read_ms as f64),
            gpu_compute_ms: Some(
                (profile.dict_ms
                    + profile.sort_ms
                    + profile.dedup_ms
                    + profile.materialize_ms
                    + profile.index_build_ms
                    + profile.other_ms) as f64,
            ),
            gpu_input_materialize_ms: None,
            gpu_dict_ms: Some(profile.dict_ms as f64),
            gpu_sort_ms: Some(profile.sort_ms as f64),
            gpu_dedup_ms: Some(profile.dedup_ms as f64),
            gpu_materialize_ms: Some(profile.materialize_ms as f64),
            gpu_other_ms: Some(profile.other_ms as f64),
            gpu_bucket_count: Some(profile.bucket_count),
            cpu_compute_ms: has_inverted_index_columns.then_some(cpu_index_ms),
            cpu_merge_ms: None,
            cpu_dedup_ms: None,
            cpu_export_ms: None,
            write_ms: Some(profile.write_ms as f64),
            upload_ms: None,
            other_ms: Some(
                (profile.total_ms as f64
                    - profile.read_ms as f64
                    - profile.write_ms as f64
                    - cpu_index_ms
                    - (profile.dict_ms
                        + profile.sort_ms
                        + profile.dedup_ms
                        + profile.materialize_ms
                        + profile.index_build_ms
                        + profile.other_ms) as f64)
                    .max(0.0),
            ),
            read_source: Some("profile"),
            gpu_compute_source: Some("profile"),
            cpu_compute_source: has_inverted_index_columns.then_some("cpu_index_elapsed"),
            write_source: Some("profile"),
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
                total_ms: Some(profile.total_ms as f64),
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
            "gpu",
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
                backend: backend_name,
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
                gpu_io: Some(gpu_io),
                gpu_cudf: Some(cudf_profile),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::copy_exported_array;

    #[test]
    fn copies_exported_arrays_including_empty_vectors() {
        assert!(unsafe { copy_exported_array::<u8>(std::ptr::null(), 0) }.is_empty());
        let values = [1_u32, 2];
        assert_eq!(
            unsafe { copy_exported_array(values.as_ptr(), values.len()) },
            values
        );
    }
}
