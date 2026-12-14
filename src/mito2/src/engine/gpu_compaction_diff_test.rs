//! CPU vs GPU compaction diff tests.

use std::future::Future;
use std::pin::Pin;

use api::v1::region::StrictWindow;
use api::v1::region::compact_request::Options;
use api::v1::{ColumnSchema, Rows};
use common_recordbatch::RecordBatches;
use store_api::region_engine::RegionEngine;
use store_api::region_request::{RegionCompactRequest, RegionRequest};
use store_api::storage::{RegionId, ScanRequest};

use crate::config::{CompactorType, GpuCompactorConfig, GpuMergeBackend, MitoConfig};
use crate::engine::MitoEngine;
use crate::test_util::batch_util::sort_batches_and_print;
use crate::test_util::compaction_bench_util::{
    BenchDatasetSpec, GeneratedBenchDataset, compare_cpu_gpu_outputs, generate_bench_datasets,
};
use crate::test_util::{
    CreateRequestBuilder, TestEnv, build_rows_for_key, flush_region, put_rows, rows_schema,
};

async fn put_and_flush(
    engine: &MitoEngine,
    region_id: RegionId,
    column_schemas: &[ColumnSchema],
    rows: Vec<api::v1::Row>,
) {
    let rows = Rows {
        schema: column_schemas.to_vec(),
        rows,
    };
    put_rows(engine, region_id, rows).await;
    flush_region(engine, region_id, None).await;
}

fn batches_to_sorted_string(batches: &RecordBatches) -> String {
    let names: Vec<String> = batches
        .schema()
        .column_schemas()
        .iter()
        .map(|c| c.name.clone())
        .collect();
    let name_refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    sort_batches_and_print(batches, &name_refs)
}

type SetupFn = for<'a> fn(
    &'a MitoEngine,
    RegionId,
    Vec<ColumnSchema>,
) -> Pin<Box<dyn Future<Output = ()> + 'a>>;

async fn run_compaction_and_collect(
    enable_gpu: bool,
    merge_backend: GpuMergeBackend,
    request_builder: CreateRequestBuilder,
    compact_request: RegionCompactRequest,
    setup: SetupFn,
) -> String {
    let mut env = TestEnv::new().await;
    let engine = env
        .create_engine(MitoConfig {
            gpu_compactor: GpuCompactorConfig {
                compactor: if enable_gpu {
                    CompactorType::Gpu
                } else {
                    CompactorType::Cpu
                },
                merge_backend,
                ..Default::default()
            },
            default_experimental_flat_format: false,
            ..Default::default()
        })
        .await;

    let region_id = RegionId::new(1, 1);
    env.get_schema_metadata_manager()
        .register_region_table_info(
            region_id.table_id(),
            "test_table",
            "test_catalog",
            "test_schema",
            None,
            env.get_kv_backend(),
        )
        .await;

    let request = request_builder.build();
    let column_schemas = rows_schema(&request);

    engine
        .handle_request(region_id, RegionRequest::Create(request))
        .await
        .unwrap();

    setup(&engine, region_id, column_schemas.clone()).await;

    let result = engine
        .handle_request(region_id, RegionRequest::Compact(compact_request))
        .await
        .unwrap();
    assert_eq!(0, result.affected_rows);

    let stream = engine
        .scan_to_stream(region_id, ScanRequest::default())
        .await
        .unwrap();
    let batches = RecordBatches::try_collect(stream).await.unwrap();
    batches_to_sorted_string(&batches)
}

fn setup_last_row<'a>(
    engine: &'a MitoEngine,
    region_id: RegionId,
    schemas: Vec<ColumnSchema>,
) -> Pin<Box<dyn Future<Output = ()> + 'a>> {
    Box::pin(async move {
        put_and_flush(
            engine,
            region_id,
            &schemas,
            build_rows_for_key("a", 0, 3, 0),
        )
        .await;
        put_and_flush(
            engine,
            region_id,
            &schemas,
            build_rows_for_key("a", 0, 3, 1000),
        )
        .await;
    })
}

fn setup_strict_window<'a>(
    engine: &'a MitoEngine,
    region_id: RegionId,
    schemas: Vec<ColumnSchema>,
) -> Pin<Box<dyn Future<Output = ()> + 'a>> {
    Box::pin(async move {
        put_and_flush(
            engine,
            region_id,
            &schemas,
            build_rows_for_key("a", 1500, 1501, 0),
        )
        .await;
        put_and_flush(
            engine,
            region_id,
            &schemas,
            build_rows_for_key("a", 2500, 2501, 0),
        )
        .await;
    })
}

async fn run_cpu_gpu_case<RB, CR>(
    name: &str,
    merge_backend: GpuMergeBackend,
    request_builder: RB,
    compact_request: CR,
    setup: SetupFn,
) where
    RB: Fn() -> CreateRequestBuilder + Copy,
    CR: Fn() -> RegionCompactRequest + Copy,
{
    let cpu_output = run_compaction_and_collect(
        false,
        merge_backend,
        request_builder(),
        compact_request(),
        setup,
    )
    .await;
    let gpu_output = run_compaction_and_collect(
        true,
        merge_backend,
        request_builder(),
        compact_request(),
        setup,
    )
    .await;
    assert_eq!(cpu_output, gpu_output, "case {name} mismatch");
}

fn strict_window_request() -> RegionCompactRequest {
    RegionCompactRequest {
        options: Options::StrictWindow(StrictWindow {
            window_seconds: 1000,
        }),
        parallelism: None,
    }
}

#[tokio::test]
async fn test_cpu_gpu_compaction_diff_cases() {
    common_telemetry::init_default_ut_logging();
    // Case 1: last_row dedup keeps highest sequence (Cudf backend).
    run_cpu_gpu_case(
        "last_row_dedup_cudf",
        GpuMergeBackend::Cudf,
        || CreateRequestBuilder::new().insert_option("merge_mode", "last_row"),
        strict_window_request,
        setup_last_row,
    )
    .await;

    // Case 2: last_row dedup keeps highest sequence (metadata-planned backend).
    run_cpu_gpu_case(
        "last_row_dedup_custom",
        GpuMergeBackend::Custom,
        || CreateRequestBuilder::new().insert_option("merge_mode", "last_row"),
        strict_window_request,
        setup_last_row,
    )
    .await;

    // Case 3: strict window compaction (time range filtering, Cudf backend).
    run_cpu_gpu_case(
        "strict_window_time_range_cudf",
        GpuMergeBackend::Cudf,
        CreateRequestBuilder::new,
        strict_window_request,
        setup_strict_window,
    )
    .await;
}

#[tokio::test]
async fn test_cpu_gpu_compaction_diff_generated_datasets() {
    common_telemetry::init_default_ut_logging();
    let specs: [BenchDatasetSpec; 2] = [
        BenchDatasetSpec {
            name: "single_bucket",
            total_rows: 2_400,
            seed: 7,
            num_flushes: 3,
            series_cardinality: 1,
            duplicate_ratio: 0.35,
        },
        BenchDatasetSpec {
            name: "multi_bucket",
            total_rows: 12_000,
            seed: 17,
            num_flushes: 3,
            series_cardinality: 256,
            duplicate_ratio: 0.20,
        },
    ];
    let datasets: Vec<GeneratedBenchDataset> = generate_bench_datasets(&specs).await.unwrap();
    for dataset in datasets {
        compare_cpu_gpu_outputs(&dataset.input_paths).await.unwrap();
    }
}
