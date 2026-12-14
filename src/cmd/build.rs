use std::env;
use std::path::{Path, PathBuf};

fn profile_target_dir(out_dir: &Path) -> PathBuf {
    // OUT_DIR is target/{profile}/build/cmd-*/out.
    out_dir
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .unwrap_or_else(|| panic!("unexpected OUT_DIR layout: {}", out_dir.display()))
        .to_path_buf()
}

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let gpu_compactor_lib_dir = profile_target_dir(&out_dir).join("gpu_compactor_lib");

    println!(
        "cargo:rustc-link-arg-bin=greptime=-Wl,-rpath,{}",
        gpu_compactor_lib_dir.display()
    );
}
