# Parco+

This repository implements **Parco+: GPU-Accelerated Parquet Compaction and Index Construction for High-Cardinality Time-Series Databases** on top of [GreptimeDB](https://github.com/GreptimeTeam/greptimedb).

Parco+ plans compaction partitions within a GPU memory budget, pipelines Parquet reads, GPU compaction, and writes, and reuses primary-key mappings to build tag inverted indexes. The repository also includes a CPU baseline, a cuDF GPU baseline, and TSBS data generators and an online benchmark client.

## Build

Use a Linux host with an NVIDIA GPU and a driver compatible with the CUDA version in the RAPIDS environment. Install Rust with rustup, a C++20 toolchain, CMake 3.30.4 or newer, and a Protobuf compiler. Go is required for TSBS.

From the repository root, create and activate the build environment:

```bash
conda create -n rapids-26.02 -c rapidsai -c conda-forge \
    rapids=26.02 python=3.12 'cuda-version>=12.2,<=12.9' cuda-nvcc
conda activate rapids-26.02
export CMAKE_PREFIX_PATH="$CONDA_PREFIX"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nvidia-smi
cargo build --locked --release -p cmd --bin greptime
```

Cargo uses the Rust toolchain pinned in [rust-toolchain.toml](rust-toolchain.toml). The build places the server at `target/release/greptime` and the native GPU library in `target/release/gpu_compactor_lib/`. If the build host cannot detect the target GPU, set `GPU_COMPACTOR_CUDA_ARCHITECTURES` to its numeric CUDA architecture, such as `86` for an RTX A6000.

## Run GreptimeDB

Launch a standalone instance from the repository root:

```bash
export LD_LIBRARY_PATH="$PWD/target/release/gpu_compactor_lib:$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
./target/release/greptime standalone start \
    --config-file config/standalone.example.ours.toml
```

Run one profile at a time. The profiles use separate local data directories and the same default server ports.

| Profile | Compaction backend |
| --- | --- |
| [CPU](config/standalone.example.cpu.toml) | GreptimeDB CPU compactor |
| [cuDF](config/standalone.example.cudf.toml) | GPU compaction using cuDF |
| [Parco+](config/standalone.example.ours.toml) | Custom GPU compaction and fused tag index construction |

The GPU profiles use `io_mode = "host_staged"`, which transfers data through host memory. To run Parco+ with GPUDirect Storage (GDS), copy the Parco+ profile, set `io_mode = "gds"`, and point `storage.data_home` at a GDS-capable filesystem. Configure the NVIDIA GDS stack for that filesystem and launch with the strict cuFile settings:

```bash
export KVIKIO_COMPAT_MODE=OFF
export CUFILE_ENV_PATH_JSON="$PWD/config/cufile.strict.json"
./target/release/greptime standalone start --config-file /path/to/local-gds.toml
```

Verify direct I/O using the native logs and transport metrics. The storage path and configuration alone do not establish that cuFile transferred data directly.

## Run a TSBS workload

With the server running, generate IoT line protocol and matching queries, then build and run the online client:

```bash
cd tsbs
make generators
./generate_data.sh --use-case=iot --scale=100 --time-range=24 --queries=20
go build -o bin/tsbs_bench_greptime_online ./cmd/tsbs_bench_greptime_online
./bin/tsbs_bench_greptime_online \
    --url=http://127.0.0.1:4000 \
    --file=bench-data/greptime-iot-seed123-scale100-24h-10s.lp \
    --query-dir=bench-data \
    --results-dir=bench-data/results/parco-plus \
    --tag=parco-plus --warmup=10s --duration=30s
```

This example exercises the benchmark client. Larger or longer workloads may be required to trigger compaction. The server configuration selects the backend, and `--tag` labels benchmark output. See [tsbs/README.md](tsbs/README.md) for the TSBS tools.

## Source and validation

- [Rust compaction integration](src/mito2/src/compaction/gpu_compactor/) implements partition planning, memory accounting, pipeline execution, and index integration.
- [Native GPU compactor](cpp/gpu_compactor/) implements CUDA merge and deduplication, Parquet I/O, and tag postings.
- [Rust FFI crate](src/gpu-compactor-sys/) builds and links the native library.
- [Offline compaction binary](src/mito2/src/bin/offline_compaction.rs) accepts user-supplied SST files. Run `cargo run --locked --release -p mito2 --bin offline_compaction -- --help` for its options.

Run the CPU/GPU differential tests on a GPU-equipped host:

```bash
cargo test --locked -p mito2 gpu_compaction_diff_test
```

## Upstream and license

Parco+ is based on [GreptimeDB commit `7cc0439cc`](https://github.com/GreptimeTeam/greptimedb/commit/7cc0439cc97523c276f50cfe613abba65ffd63cb). See the [Apache 2.0 license](LICENSE) and the [TSBS license](tsbs/LICENSE).
