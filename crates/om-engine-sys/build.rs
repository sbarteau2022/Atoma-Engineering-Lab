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

/// The MLX executor's files (`mlx` feature only). The paged decode kernels are
/// Metal; off macOS `rt_paged_sdpa_portable.cpp` answers the same header and
/// refuses every shape by name (packet PORT-0).
const MLX_METAL: &[&str] = &["rt_mlx_model_executor.cpp", "rt_paged_sdpa.cpp"];
/// Off macOS: the executor, the paged read's refusal, and the accelerator
/// record of the build's MLX device (packet PORT-1).
const MLX_PORTABLE: &[&str] = &[
    "rt_mlx_model_executor.cpp",
    "rt_paged_sdpa_portable.cpp",
    "rt_accel_mlx.cpp",
];
const MLX_HEADERS: &[&str] = &[
    "rt_mlx_copy.h",
    "rt_mlx_device.h",
    "rt_qmv_rows.h",
    "rt_mlx_model_executor.h",
    "rt_paged_sdpa.h",
    "rt_sampling.h",
];

/// The name of a library that does not exist: linked under
/// `OM_MLX_RUST_CHECK_ONLY` so that only a type check can finish.
const CHECK_ONLY_LIB: &str = "om_mlx_rust_check_only_cannot_link";

fn target_is_macos() -> bool {
    std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
}

/// MLX's shared library as the target names it.
fn mlx_lib_file() -> &'static str {
    if target_is_macos() {
        "lib/libmlx.dylib"
    } else {
        "lib/libmlx.so"
    }
}

/// The device the MLX arrays live on (packets PORT-0 and PORT-2,
/// `native/rt/rt_mlx_device.h`).
#[derive(Clone, Copy, PartialEq)]
enum MlxDevice {
    Metal,
    Cpu,
    Cuda,
}

/// macOS is Metal and takes no setting. Everywhere else `OM_MLX_DEVICE` must
/// name it: `cpu` or `cuda`. Nothing is guessed.
fn mlx_device() -> MlxDevice {
    println!("cargo:rerun-if-env-changed=OM_MLX_DEVICE");
    let device = std::env::var("OM_MLX_DEVICE").ok();
    if target_is_macos() {
        assert!(
            device.is_none() || device.as_deref() == Some("metal"),
            "om-engine-sys build: on macOS the MLX device is Metal (OM_MLX_DEVICE={})",
            device.unwrap_or_default()
        );
        return MlxDevice::Metal;
    }
    match device.as_deref() {
        Some("cpu") => MlxDevice::Cpu,
        Some("cuda") => MlxDevice::Cuda,
        other => panic!(
            "om-engine-sys build: an MLX build off macOS needs OM_MLX_DEVICE=cpu or cuda \
             (OM_MLX_DEVICE={})",
            other.unwrap_or("unset")
        ),
    }
}

/// Where MLX's headers and library are, when the `mlx` feature is on.
///
/// `OM_MLX_RUST_CHECK_ONLY=1` (with `OM_MLX_ROOT` unset) is for a machine
/// without MLX that must still type-check the Rust behind the `mlx` feature
/// (`cargo check`/`clippy`; the cloud gate). The MLX C++ is then not
/// compiled, and the crate is told to link a library that does not exist,
/// so any build that links (a test binary, `om-server`) stops at the linker
/// naming it. A build holding the feature without the executor can never
/// run.
fn mlx_root() -> Option<PathBuf> {
    println!("cargo:rerun-if-env-changed=OM_MLX_ROOT");
    println!("cargo:rerun-if-env-changed=OM_MLX_RUST_CHECK_ONLY");
    std::env::var_os("CARGO_FEATURE_MLX")?;
    if std::env::var_os("OM_MLX_ROOT").is_none()
        && std::env::var("OM_MLX_RUST_CHECK_ONLY").as_deref() == Ok("1")
    {
        println!(
            "cargo:warning=om-engine-sys: OM_MLX_RUST_CHECK_ONLY=1: the MLX executor is not \
             compiled and this build cannot link (lib{CHECK_ONLY_LIB}); type check only"
        );
        println!("cargo:rustc-link-lib=dylib={CHECK_ONLY_LIB}");
        // Read by the dependents' build scripts (DEP_OM_RT_MLX_CHECK_ONLY),
        // which then set no run path to a library there is none of.
        println!("cargo:mlx_check_only=1");
        return None;
    }
    let Some(root) = std::env::var_os("OM_MLX_ROOT") else {
        panic!(
            "om-engine-sys build: the `mlx` feature needs OM_MLX_ROOT, a directory holding \
             include/mlx/mlx.h and {} (OM_MLX_ROOT=unset)",
            mlx_lib_file()
        );
    };
    let root = PathBuf::from(root);
    for part in ["include/mlx/mlx.h", mlx_lib_file()] {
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
    let mlx = mlx_root();
    let device = mlx.as_ref().map(|_| mlx_device());
    let mlx_cpu = device == Some(MlxDevice::Cpu);
    let mlx_cuda = device == Some(MlxDevice::Cuda);
    // The Rust side reads the device too: `COLLECT_DEADLINE` is longer on
    // MLX's CPU backend, and `PAGED_DECODE_BUILT` is false off Metal (engine.rs).
    println!("cargo::rustc-check-cfg=cfg(om_mlx_cpu)");
    println!("cargo::rustc-check-cfg=cfg(om_mlx_cuda)");
    if mlx_cpu {
        println!("cargo:rustc-cfg=om_mlx_cpu");
    }
    if mlx_cuda {
        println!("cargo:rustc-cfg=om_mlx_cuda");
    }
    // Every C++ file of this crate is compiled through this one builder, and
    // the MLX define is set here and nowhere else. The pools and the engine
    // change shape with it, and the probe (rt_substrate.cpp) states which
    // backends the build holds under it: om-intel's selection refuses a
    // backend the probe does not name (H-KERNEL-01). When the probe was
    // compiled apart without the define, a build holding the MLX executor
    // reported backends=reference and no model could be served on MLX
    // (found on the M1, 2026-12-18, evidence commit 34d0c98).
    // `tests/mlx_define.rs` holds this to one site.
    let native = || {
        let mut build = cc::Build::new();
        build
            .cpp(true)
            .std("c++20")
            .include(&rt)
            .warnings(true)
            .extra_warnings(true)
            .warnings_into_errors(true);
        if mlx.is_some() {
            build.define("RT_HAVE_MLX_EXECUTOR", None);
        }
        if mlx_cpu {
            build.define("RT_MLX_DEVICE_CPU", None);
        }
        if mlx_cuda {
            build.define("RT_MLX_DEVICE_CUDA", None);
        }
        build
    };
    native()
        .file(rt.join("rt_substrate.cpp"))
        .compile("om_rt_substrate");
    let mut engine = native();
    engine.flag("-pthread");
    for f in ENGINE {
        engine.file(rt.join(f));
    }
    if let Some(root) = &mlx {
        engine.flag("-isystem");
        engine.flag(root.join("include").to_str().expect("checked in mlx_root"));
        let files = if target_is_macos() {
            MLX_METAL
        } else {
            MLX_PORTABLE
        };
        for f in files {
            println!("cargo:rerun-if-changed={}", rt.join(f).display());
            engine.file(rt.join(f));
        }
        for h in MLX_HEADERS {
            println!("cargo:rerun-if-changed={}", rt.join(h).display());
        }
        let lib = root.join("lib");
        println!("cargo:rustc-link-search=native={}", lib.display());
        println!("cargo:rustc-link-lib=dylib=mlx");
        if target_is_macos() {
            println!("cargo:rustc-link-lib=framework=Accelerate");
        }
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
        println!("cargo:mlx_lib={}", lib.display());
    }
    engine.compile("om_rt_engine");
    let layout = Path::new(env!("CARGO_MANIFEST_DIR")).join("native/abi_layout.cpp");
    println!("cargo:rerun-if-changed={}", layout.display());
    native().file(layout).compile("om_abi_layout");
    // On macOS the accelerator half of the hardware record is Objective-C++
    // over Metal, compiled on its own so its flag reaches no C++ file.
    // Off macOS a build with the MLX executor states its MLX device
    // (rt_accel_mlx.cpp, in MLX_PORTABLE); any other build answers
    // RT_UNSUPPORTED from rt_substrate.cpp.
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
