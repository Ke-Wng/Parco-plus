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

use clap::{Parser, ValueEnum};
use mito2::compaction::offline_index_runner::{
    OfflineIndexBuildBaseline, OfflineIndexBuildRequest, run_offline_index_build,
};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum BaselineArg {
    Cpu,
    Cudf,
    Ours,
}

impl From<BaselineArg> for OfflineIndexBuildBaseline {
    fn from(value: BaselineArg) -> Self {
        match value {
            BaselineArg::Cpu => Self::Cpu,
            BaselineArg::Cudf => Self::Cudf,
            BaselineArg::Ours => Self::Ours,
        }
    }
}

#[derive(Debug, Parser)]
#[command(name = "offline_index_build")]
struct Args {
    #[arg(long, value_enum)]
    baseline: BaselineArg,
    #[arg(value_name = "INPUT_PARQUET", required = true)]
    input_path: PathBuf,
}

#[tokio::main]
async fn main() {
    let args = Args::parse();
    let request = OfflineIndexBuildRequest {
        baseline: args.baseline.into(),
        input_path: args.input_path,
    };

    match run_offline_index_build(request).await {
        Ok(result) => match serde_json::to_string_pretty(&result) {
            Ok(json) => println!("{json}"),
            Err(error) => {
                eprintln!("failed to serialize result: {error}");
                std::process::exit(1);
            }
        },
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    }
}
