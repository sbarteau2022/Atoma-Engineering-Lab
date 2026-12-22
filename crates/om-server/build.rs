//! With the `mlx` feature: the run path to MLX's library, which
//! `om-engine-sys` found at build time, and the version its headers state,
//! which `--engine mlx` compares with the one its evidence was taken on.
//! Without the feature this does nothing.
//!
//! Provenance: written in this repository (2026-12-15, packet S-2,
//! ONE_MIND.md §8.4.7). No source file is carried.

use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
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
            "om-server build: om-engine-sys did not report where MLX's library is \
             (DEP_OM_RT_MLX_LIB=unset); it does when built with its `mlx` feature"
        )
    });
    println!("cargo:rustc-link-arg=-Wl,-rpath,{lib}");

    // MLX's headers sit beside its library: <root>/lib and <root>/include.
    let header = Path::new(&lib).with_file_name("include/mlx/version.h");
    println!("cargo:rerun-if-changed={}", header.display());
    let text = std::fs::read_to_string(&header)
        .unwrap_or_else(|e| panic!("om-server build: cannot read {}: {e}", header.display()));
    let part = |name: &str| -> u32 {
        text.lines()
            .find_map(|l| {
                l.strip_prefix("#define ")?
                    .strip_prefix(name)?
                    .trim()
                    .parse()
                    .ok()
            })
            .unwrap_or_else(|| panic!("om-server build: no {name} in {}", header.display()))
    };
    println!(
        "cargo:rustc-env=OM_MLX_VERSION={}.{}.{}",
        part("MLX_VERSION_MAJOR"),
        part("MLX_VERSION_MINOR"),
        part("MLX_VERSION_PATCH")
    );
}
