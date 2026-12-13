//! Compiles the part of `native/rt` this crate binds: the hardware probe
//! (machine and accelerator), a report of how the compiler laid out the
//! descriptors of `rt_abi.h` (which the Rust mirror is checked against), and
//! the engine shell with the CPU reference executor (`crate::engine`; packet
//! P2-37). The portable C++ only: the MLX executor sits behind
//! `RT_HAVE_MLX_EXECUTOR`, which is not defined here, and `RT_TESTING` is not
//! defined either.

use std::path::Path;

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
    native()
        .file(rt.join("rt_substrate.cpp"))
        .compile("om_rt_substrate");
    let mut engine = native();
    engine.flag("-pthread");
    for f in ENGINE {
        engine.file(rt.join(f));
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
}
