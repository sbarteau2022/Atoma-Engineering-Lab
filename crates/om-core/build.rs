//! With the `mlx` feature, the run path to MLX's library, which
//! `om-engine-sys` found at build time and reports to its dependents. Without
//! it this does nothing.
//!
//! Provenance: written in this repository (2026-12-13, the checked entry to
//! the MLX executor of record IR-A-MLX-01, ONE_MIND.md §3.4.5 and §4.6). The
//! C++ executor it reaches is carried under that record and has its own
//! provenance there; this Rust file is new. No source file is carried.

fn main() {
    if std::env::var_os("CARGO_FEATURE_MLX").is_none() {
        return;
    }
    // om-engine-sys under OM_MLX_RUST_CHECK_ONLY: a type check, which links
    // nothing, so there is no library to point at.
    if std::env::var("DEP_OM_RT_MLX_CHECK_ONLY").as_deref() == Ok("1") {
        return;
    }
    let lib = std::env::var("DEP_OM_RT_MLX_LIB").unwrap_or_else(|_| {
        panic!(
            "om-core build: om-engine-sys did not report where MLX's library is \
             (DEP_OM_RT_MLX_LIB=unset); it does when built with its `mlx` feature"
        )
    });
    println!("cargo:rustc-link-arg=-Wl,-rpath,{lib}");
}
