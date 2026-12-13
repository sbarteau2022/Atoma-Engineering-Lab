//! Compiles the part of `native/rt` this crate binds. Today that is the
//! hardware probe (machine and accelerator) and a report of how the compiler
//! laid out the descriptors of `rt_abi.h`, which the Rust mirror is checked
//! against; the engine shell joins when its binding is written
//! (ONE_MIND.md §8.4, P2-04 and P2-06).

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
