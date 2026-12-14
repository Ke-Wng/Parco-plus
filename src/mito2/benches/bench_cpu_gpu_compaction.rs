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

use std::path::PathBuf;
use std::time::Duration;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use mito2::test_util::compaction_bench_util::{
    BenchDatasetSpec, CompactorKind, generate_bench_datasets, prepare_compaction_bench_env,
    prepare_compaction_bench_env_no_compaction_index, run_compaction,
};

fn bench_cpu_gpu_compaction(c: &mut Criterion) {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let datasets = rt
        .block_on(generate_bench_datasets(&[
            BenchDatasetSpec {
                name: "100k",
                total_rows: 100_000,
                seed: 17,
            },
            BenchDatasetSpec {
                name: "1m",
                total_rows: 1_000_000,
                seed: 29,
            },
        ]))
        .expect("generate bench datasets");
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..");
    let fixed_input_paths = vec![
        repo_root.join("src/mito2/benches/compact_test_data/input_1.parquet"),
        repo_root.join("src/mito2/benches/compact_test_data/input_2.parquet"),
    ];

    let mut group = c.benchmark_group("cpu_gpu_compaction_offline_replay");
    group.sample_size(10);
    group.warm_up_time(Duration::from_secs(5));
    // group.measurement_time(Duration::from_secs(30));

    for dataset in &datasets {
        // let input_paths = dataset.input_paths.clone();
        // group.bench_function(format!("cpu_compaction_{}", dataset.name), |b| {
        //     b.iter_batched(
        //         || {
        //             rt.block_on(prepare_compaction_bench_env_no_compaction_index(
        //                 &input_paths,
        //             ))
        //             .expect("prepare cpu compaction env")
        //         },
        //         |env| {
        //             rt.block_on(run_compaction(CompactorKind::Cpu, &env))
        //                 .expect("cpu compaction")
        //         },
        //         BatchSize::LargeInput,
        //     )
        // });

        let input_paths = dataset.input_paths.clone();
        group.bench_function(format!("gpu_compaction_{}", dataset.name), |b| {
            b.iter_batched(
                || {
                    rt.block_on(prepare_compaction_bench_env(&input_paths))
                        .expect("prepare gpu compaction env")
                },
                |env| {
                    rt.block_on(run_compaction(CompactorKind::Gpu, &env))
                        .expect("gpu compaction")
                },
                BatchSize::LargeInput,
            )
        });
    }

    // group.bench_function("cpu_compaction_fixed_parquet", |b| {
    //     b.iter_batched(
    //         || {
    //             rt.block_on(prepare_compaction_bench_env_no_compaction_index(
    //                 &fixed_input_paths,
    //             ))
    //             .expect("prepare cpu compaction env")
    //         },
    //         |env| {
    //             rt.block_on(run_compaction(CompactorKind::Cpu, &env))
    //                 .expect("cpu compaction")
    //         },
    //         BatchSize::LargeInput,
    //     )
    // });

    group.bench_function("gpu_compaction_fixed_parquet", |b| {
        b.iter_batched(
            || {
                rt.block_on(prepare_compaction_bench_env(&fixed_input_paths))
                    .expect("prepare gpu compaction env")
            },
            |env| {
                rt.block_on(run_compaction(CompactorKind::Gpu, &env))
                    .expect("gpu compaction")
            },
            BatchSize::LargeInput,
        )
    });

    group.finish();
}

criterion_group!(benches, bench_cpu_gpu_compaction);
criterion_main!(benches);
