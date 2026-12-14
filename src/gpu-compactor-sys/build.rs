use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::{env, fs};

fn discover_runtime_lib_dirs() -> BTreeSet<PathBuf> {
    let mut dirs = BTreeSet::new();

    if let Ok(prefix) = env::var("CONDA_PREFIX") {
        let prefix = PathBuf::from(prefix);
        dirs.insert(prefix.join("lib"));
        dirs.insert(prefix.join("lib64"));
    }

    if let Some(paths) = env::var_os("CMAKE_PREFIX_PATH") {
        for prefix in env::split_paths(&paths) {
            dirs.insert(prefix.join("lib"));
            dirs.insert(prefix.join("lib64"));
        }
    }

    dirs.retain(|dir| dir.exists());
    dirs
}

fn profile_target_dir(out_dir: &Path) -> PathBuf {
    // OUT_DIR is target/{profile}/build/gpu-compactor-sys-*/out.
    out_dir
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .unwrap_or_else(|| panic!("unexpected OUT_DIR layout: {}", out_dir.display()))
        .to_path_buf()
}

fn copy_gpu_compactor_lib(dst: &Path, stable_lib_dir: &Path) -> PathBuf {
    let candidates = [
        dst.join("lib").join("libgpu_compactor.so"),
        dst.join("lib64").join("libgpu_compactor.so"),
    ];
    let src = candidates
        .iter()
        .find(|path| path.exists())
        .unwrap_or_else(|| panic!("libgpu_compactor.so not found under {}", dst.display()));

    fs::create_dir_all(stable_lib_dir).unwrap_or_else(|err| {
        panic!(
            "failed to create stable gpu_compactor lib dir {}: {err}",
            stable_lib_dir.display()
        )
    });

    let target = stable_lib_dir.join("libgpu_compactor.so");
    fs::copy(src, &target).unwrap_or_else(|err| {
        panic!(
            "failed to copy {} to {}: {err}",
            src.display(),
            target.display()
        )
    });

    target
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let cpp_dir = manifest_dir.join("../../cpp/gpu_compactor");

    println!("cargo:rerun-if-changed={}", cpp_dir.display());
    println!(
        "cargo:rerun-if-changed={}",
        cpp_dir.join("CMakeLists.txt").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        cpp_dir.join("include/gpu_compactor.h").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        cpp_dir.join("src/gpu_compactor_stub.cpp").display()
    );
    println!("cargo:rerun-if-env-changed=GPU_COMPACTOR_CUDA_ARCHITECTURES");
    println!("cargo:rerun-if-env-changed=CUDAARCHS");
    println!("cargo:rerun-if-env-changed=CONDA_PREFIX");
    println!("cargo:rerun-if-env-changed=CMAKE_PREFIX_PATH");

    let dst = cmake::Config::new(cpp_dir).build();
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let stable_lib_dir = profile_target_dir(&out_dir).join("gpu_compactor_lib");
    copy_gpu_compactor_lib(&dst, &stable_lib_dir);

    println!(
        "cargo:rustc-link-search=native={}",
        stable_lib_dir.display()
    );
    println!("cargo:rustc-link-lib=dylib=gpu_compactor");
    println!(
        "cargo:rustc-link-arg=-Wl,-rpath,{}",
        stable_lib_dir.display()
    );

    for dir in discover_runtime_lib_dirs() {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    }
}
