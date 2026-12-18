//! Compiles the part of `native/rt` this crate binds: the hardware probe
//! (machine and accelerator), a report of how the compiler laid out the
//! descriptors of `rt_abi.h` (which the Rust mirror is checked against), and
//! the engine shell with the CPU reference executor (`crate::engine`; packet
//! P2-37). By default the portable C++ only. With the `mlx` feature the MLX
//! executor is compiled in (`RT_HAVE_MLX_EXECUTOR`) and MLX's C++ library is
//! linked from `OM_MLX_ROOT`; a missing or wrong `OM_MLX_ROOT` stops the build
//! with the path it looked at. `RT_TESTING` is never defined.
//!
//! Provenance: written in this repository: the hardware probe binding of
//! ONE_MIND.md §3.4.3 and §3.4.4, added with AtomaIntelligence (2026-12-12)
//! and extended by packets P2-15 and P2-37. It binds the C ABI of
//! `native/rt`, which is carried under record IR-A-ENG-01 (§4.6) and has its
//! own provenance there. No Rust source file is carried.

use std::path::PathBuf;

use std::path::Path;

/// The MLX executor's files (`mlx` feature only).
const MLX: &[&str] = &["rt_mlx_model_executor.cpp", "rt_paged_sdpa.cpp"];
const MLX_HEADERS: &[&str] = &[
    "rt_qmv_rows.h",
    "rt_mlx_model_executor.h",
    "rt_paged_sdpa.h",
    "rt_sampling.h",
];

/// Where MLX's headers and library are, when the `mlx` feature is on.
fn mlx_root() -> Option<PathBuf> {
    println!("cargo:rerun-if-env-changed=OM_MLX_ROOT");
    std::env::var_os("CARGO_FEATURE_MLX")?;
    let Some(root) = std::env::var_os("OM_MLX_ROOT") else {
        panic!(
            "om-engine-sys build: the `mlx` feature needs OM_MLX_ROOT, a directory holding \
             include/mlx/mlx.h and lib/libmlx.dylib (OM_MLX_ROOT=unset)"
        );
    };
    let root = PathBuf::from(root);
    for part in ["include/mlx/mlx.h", "lib/libmlx.dylib"] {
        let p = root.join(part);
        assert!(
            p.is_file(),
            "om-engine-sys build: OM_MLX_ROOT does not hold MLX's C++ library (missing={})",
            p.display()
        );
    }
    assert!(
        root.to_str().is_some(),
        "om-engine-sys build: OM_MLX_ROOT is not UTF-8 and cannot be passed to the compiler \
         (OM_MLX_ROOT={})",
        root.display()
    );
    Some(root)
}

fn main() {
    let rt = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native/rt");
    for f in [
        "rt_substrate.cpp",
        "rt_accel_metal.mm",
        "rt_abi.h",
        "rt_internal.h",
    ] {
        println!("cargo:rerun-if-changed={}", rt.join(f).display());
    }
    // The engine shell and the reference executor: the files
    // `native/rt/tests/run_tests.sh` links for its engine tests.
    const ENGINE: &[&str] = &[
        "rt_engine.cpp",
        "rt_sha256.cpp",
        "rt_content_tag.cpp",
        "rt_plan_validator.cpp",
        "rt_page_pool.cpp",
        "rt_snapshot_store.cpp",
        "rt_embed_pool.cpp",
        "rt_attention_reference.cpp",
        "rt_reference_executor.cpp",
        "rt_position.cpp",
    ];
    for f in ENGINE {
        println!("cargo:rerun-if-changed={}", rt.join(f).display());
    }
    for h in [
        "rt_executor.h",
        "rt_sha256.h",
        "rt_content_tag.h",
        "rt_plan_validator.h",
        "rt_page_pool.h",
        "rt_snapshot_store.h",
        "rt_embed_pool.h",
        "rt_attention_reference.h",
        "rt_position.h",
    ] {
        println!("cargo:rerun-if-changed={}", rt.join(h).display());
    }
    let native = || {
        let mut build = cc::Build::new();
        build
            .cpp(true)
            .std("c++20")
            .include(&rt)
            .warnings(true)
            .extra_warnings(true)
            .warnings_into_errors(true);
        build
    };
    let mlx = mlx_root();
    // The probe states which backends this build holds (RT_BACKEND_MLX under
    // the define), and om-intel's selection refuses a backend the probe does
    // not name (H-KERNEL-01). So the probe is compiled with the same define
    // as the engine: without it a build that holds the MLX executor reports
    // backends=reference and no model can be served on MLX (found on the M1,
    // 2026-12-18, evidence/m1/q0-2026-12-18/ on submit/m1-q0).
    let mut substrate = native();
    substrate.file(rt.join("rt_substrate.cpp"));
    if mlx.is_some() {
        substrate.define("RT_HAVE_MLX_EXECUTOR", None);
    }
    substrate.compile("om_rt_substrate");
    let mut engine = native();
    engine.flag("-pthread");
    for f in ENGINE {
        engine.file(rt.join(f));
    }
    if let Some(root) = &mlx {
        // The pools and the engine change shape with this define, so every
        // engine file is compiled with it, not only the executor's.
        engine.define("RT_HAVE_MLX_EXECUTOR", None);
        engine.flag("-isystem");
        engine.flag(root.join("include").to_str().expect("checked in mlx_root"));
        for f in MLX {
            println!("cargo:rerun-if-changed={}", rt.join(f).display());
            engine.file(rt.join(f));
        }
        for h in MLX_HEADERS {
            println!("cargo:rerun-if-changed={}", rt.join(h).display());
        }
        let lib = root.join("lib");
        println!("cargo:rustc-link-search=native={}", lib.display());
        println!("cargo:rustc-link-lib=dylib=mlx");
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
        println!("cargo:mlx_lib={}", lib.display());
    }
    engine.compile("om_rt_engine");
    let layout = Path::new(env!("CARGO_MANIFEST_DIR")).join("native/abi_layout.cpp");
    println!("cargo:rerun-if-changed={}", layout.display());
    native().file(layout).compile("om_abi_layout");
    // On macOS the accelerator half of the hardware record is Objective-C++
    // over Metal, compiled on its own so its flag reaches no C++ file.
    // Everywhere else rt_substrate.cpp answers RT_UNSUPPORTED.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        native()
            .file(rt.join("rt_accel_metal.mm"))
            .flag("-fobjc-arc")
            .compile("om_rt_accel_metal");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=objc");
    }
    // Packet T-K1. Off unless `--features torus-kernel`. The default build
    // does not compile the shader and does not need Metal for it.
    if std::env::var_os("CARGO_FEATURE_TORUS_KERNEL").is_some() {
        if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
            panic!(
                "om-engine-sys: feature torus-kernel needs Metal (packet T-K1); this target has none"
            );
        }
        println!(
            "cargo:rerun-if-changed={}",
            rt.join("rt_torus_kernel.mm").display()
        );
        println!(
            "cargo:rerun-if-changed={}",
            rt.join("rt_torus_kernel.h").display()
        );
        native()
            .file(rt.join("rt_torus_kernel.mm"))
            .flag("-fobjc-arc")
            .compile("om_rt_torus_kernel");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=objc");
    }
}
