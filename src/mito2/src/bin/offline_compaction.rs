#![allow(clippy::print_stderr, clippy::print_stdout)]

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

use clap::Parser;
use common_error::ext::ErrorExt;
use mito2::compaction::offline_runner::{
    OfflineCompactionBaseline, OfflineCompactionIndexMode, OfflineCompactionRequest,
    OfflineCompactionResult, run_offline_compaction,
};
use mito2::config::{
    GpuExecutionMode, GpuIndexBackend, GpuIoMode, GpuMemoryModelCoefficients, GpuMemoryModelMode,
    GpuMergeAlgorithm, GpuPartitionMode,
};

#[derive(Debug, Parser)]
#[command(name = "offline_compaction")]
struct Args {
    #[arg(long, value_enum)]
    baseline: OfflineCompactionBaseline,
    #[arg(long, value_enum, default_value = "no-index")]
    index_mode: OfflineCompactionIndexMode,
    /// Limit inverted-index construction to the first N indexed primary-key columns.
    #[arg(long, value_name = "COUNT")]
    indexed_tag_count: Option<usize>,
    /// JSON file describing multi-round input traces.
    /// Format: [["file1.parquet", "file2.parquet"], ["file3.parquet", "file4.parquet"], ...]
    /// When provided, runs all rounds in a single process.
    #[arg(long, value_name = "TRACE_JSON")]
    trace: Option<PathBuf>,
    /// Parent directory used for temporary SST and manifest files.
    #[arg(long, value_name = "DIR")]
    work_dir: Option<PathBuf>,
    /// Preserve the per-run work directory and report it in the JSON result.
    #[arg(long)]
    keep_output: bool,
    /// Limit total GPU memory used by the compaction pipeline.
    #[arg(long, value_name = "BYTES")]
    gpu_memory_budget_bytes: Option<u64>,
    /// Select sequential execution for a pipeline baseline comparison.
    #[arg(long, value_enum, default_value = "pipeline")]
    gpu_execution_mode: GpuExecutionMode,
    /// Custom executor only: two-level planning, row-group planning, or one unsplit task.
    #[arg(long, value_enum, default_value = "auto")]
    gpu_partition_mode: GpuPartitionMode,
    /// Custom executor only: online, frozen, cold-start, or explicit fixed raw estimates.
    #[arg(long, value_enum, default_value = "online")]
    gpu_memory_model: GpuMemoryModelMode,
    /// JSON coefficients exported as gpu_pipeline.memory_model_final by a pilot.
    /// Online mode uses these once at the start of a trace; frozen mode keeps them.
    #[arg(long, value_parser = |value: &str| serde_json::from_str::<GpuMemoryModelCoefficients>(value))]
    gpu_memory_model_coefficients: Option<GpuMemoryModelCoefficients>,
    /// Parquet data transport shared by the cuDF and Custom executors.
    #[arg(long, value_enum, default_value = "gds")]
    gpu_io_mode: GpuIoMode,
    #[arg(long, value_enum, default_value = "packed-merge")]
    gpu_merge_algorithm: GpuMergeAlgorithm,
    #[arg(long, value_enum, default_value = "fused")]
    gpu_index_backend: GpuIndexBackend,
    #[arg(long)]
    no_gpu_prefetch: bool,
    #[arg(long)]
    no_gpu_write_coalescing: bool,
    /// Plan partitions with Pipeline execution and prefetch enabled, independent of execution switches.
    #[arg(long)]
    gpu_plan_as_pipeline_with_prefetch: bool,
    /// Verify representative tag queries against output SST rows after compaction.
    #[arg(long)]
    verify_index_queries: bool,
    #[arg(value_name = "INPUT_PARQUET")]
    input_paths: Vec<PathBuf>,
}

#[tokio::main]
async fn main() {
    let args = Args::parse();
    let baseline = args.baseline;
    let index_mode = args.index_mode;

    let rounds: Vec<Vec<PathBuf>> = match args.trace {
        Some(trace_path) => {
            let content = std::fs::read_to_string(&trace_path).unwrap_or_else(|e| {
                eprintln!("failed to read trace file {}: {e}", trace_path.display());
                std::process::exit(1);
            });
            let parsed: Vec<Vec<PathBuf>> = serde_json::from_str(&content).unwrap_or_else(|e| {
                eprintln!("failed to parse trace file: {e}");
                std::process::exit(1);
            });
            if parsed.is_empty() {
                eprintln!("trace file contains no rounds");
                std::process::exit(1);
            }
            parsed
        }
        None => {
            if args.input_paths.is_empty() {
                eprintln!("either --trace or INPUT_PARQUET must be provided");
                std::process::exit(1);
            }
            vec![args.input_paths]
        }
    };

    let mut results: Vec<OfflineCompactionResult> = Vec::with_capacity(rounds.len());
    let total_rounds = rounds.len();

    for (round_idx, input_paths) in rounds.into_iter().enumerate() {
        let round_num = round_idx + 1;
        let request = OfflineCompactionRequest {
            baseline,
            input_paths,
            index_mode,
            indexed_tag_count: args.indexed_tag_count,
            work_dir: args.work_dir.clone(),
            keep_output: args.keep_output,
            gpu_memory_budget_bytes: args.gpu_memory_budget_bytes,
            gpu_execution_mode: args.gpu_execution_mode,
            gpu_partition_mode: args.gpu_partition_mode,
            gpu_memory_model: args.gpu_memory_model,
            gpu_io_mode: args.gpu_io_mode,
            gpu_merge_algorithm: args.gpu_merge_algorithm,
            gpu_index_backend: args.gpu_index_backend,
            gpu_prefetch: !args.no_gpu_prefetch,
            gpu_write_coalescing: !args.no_gpu_write_coalescing,
            gpu_plan_as_pipeline_with_prefetch: args.gpu_plan_as_pipeline_with_prefetch,
            verify_index_queries: args.verify_index_queries,
            gpu_memory_model_coefficients: if round_idx == 0
                || args.gpu_memory_model == GpuMemoryModelMode::Frozen
                || args.gpu_memory_model == GpuMemoryModelMode::FixedRaw
            {
                args.gpu_memory_model_coefficients.clone()
            } else {
                None
            },
        };

        match run_offline_compaction(request).await {
            Ok(mut result) => {
                result.round = Some(round_num);
                results.push(result);
            }
            Err(error) => {
                eprintln!(
                    "round {round_num}/{total_rounds} failed: {}",
                    error.output_msg()
                );
                std::process::exit(1);
            }
        }
    }

    let json = if results.len() == 1 {
        serde_json::to_string_pretty(&results[0]).unwrap_or_else(|e| {
            eprintln!("failed to serialize result: {e}");
            std::process::exit(1);
        })
    } else {
        serde_json::to_string_pretty(&results).unwrap_or_else(|e| {
            eprintln!("failed to serialize results: {e}");
            std::process::exit(1);
        })
    };
    println!("{json}");
}
