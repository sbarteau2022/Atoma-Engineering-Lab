//! Compiles the part of `native/rt` this crate binds. Today that is the
//! hardware probe alone; the engine shell joins when its binding is written
//! (ONE_MIND.md §8.4, P2-04 and P2-06).

use std::path::Path;

fn main() {
    let rt = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native/rt");
    for f in ["rt_substrate.cpp", "rt_abi.h", "rt_internal.h"] {
        println!("cargo:rerun-if-changed={}", rt.join(f).display());
    }
    cc::Build::new()
        .cpp(true)
        .std("c++20")
        .include(&rt)
        .file(rt.join("rt_substrate.cpp"))
        .warnings(true)
        .extra_warnings(true)
        .warnings_into_errors(true)
        .compile("om_rt_substrate");
}
