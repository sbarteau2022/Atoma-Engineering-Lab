//! The run path to MLX's library, which `om-engine-sys` found at build time
//! and reports to its dependents; and the one C++ file of this crate, which
//! asks MLX for the GPU architecture string (PR-MLX-2's `arch` line).

use std::path::PathBuf;

fn main() {
    let lib = std::env::var("DEP_OM_RT_MLX_LIB").unwrap_or_else(|_| {
        panic!(
            "parity build: om-engine-sys did not report where MLX's library is \
             (DEP_OM_RT_MLX_LIB=unset); it does when built with its `mlx` feature"
        )
    });
    println!("cargo:rustc-link-arg=-Wl,-rpath,{lib}");

    // MLX's headers sit beside its library: <root>/lib and <root>/include.
    let include = PathBuf::from(&lib)
        .parent()
        .map(|root| root.join("include"))
        .filter(|dir| dir.join("mlx/mlx.h").is_file())
        .unwrap_or_else(|| {
            panic!("parity build: no include/mlx/mlx.h beside MLX's library (lib={lib})")
        });
    println!("cargo:rerun-if-changed=native/gpu_architecture.cpp");
    println!("cargo:rerun-if-env-changed=OM_MLX_DEVICE");
    let mut build = cc::Build::new();
    // Off macOS the `arch` line names the backend (om-engine-sys refuses any
    // other OM_MLX_DEVICE value before this runs).
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        let backend = match std::env::var("OM_MLX_DEVICE").as_deref() {
            Ok("cpu") => "\"mlx-cpu\"",
            Ok("cuda") => "\"mlx-cuda\"",
            other => {
                panic!("parity build: OM_MLX_DEVICE must be cpu or cuda off macOS ({other:?})")
            }
        };
        build.define("RT_PARITY_BACKEND", backend);
    }
    build
        .cpp(true)
        .std("c++20")
        .flag("-isystem")
        .flag(include.to_str().expect("the MLX include path is UTF-8"))
        .warnings(true)
        .extra_warnings(true)
        .warnings_into_errors(true)
        .file("native/gpu_architecture.cpp")
        .compile("om_parity_gpu_architecture");
}
