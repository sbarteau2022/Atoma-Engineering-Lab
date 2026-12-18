//! The MLX define reaches every file that depends on it.
//!
//! `RT_HAVE_MLX_EXECUTOR` changes the shape of the pools and the engine and
//! makes the machine probe name the MLX backend. On 2026-12-18 the M1 found
//! the probe compiled without it (evidence commit 34d0c98): the build held
//! the MLX executor, the probe said reference only, and `om-server --engine
//! mlx` refused every model. No cloud build compiles the MLX arm, so this
//! test reads `build.rs` and `native/rt` as text and holds the structure
//! the miss broke: one builder, one define site inside it, and every file
//! that reads the define compiled by this crate's build. It is a check of
//! text, not of the compiled MLX arm: the M1 run is what proves the build.
//!
//! Provenance: written in this repository (2026-12-18, audit thread, branch
//! `submit/mlx-substrate-backend`, answering R15 finding D1 of
//! `evidence/review/mlx-substrate-R15.txt`).

use std::fs;
use std::path::Path;

const DEFINE: &str = "RT_HAVE_MLX_EXECUTOR";

fn build_rs() -> String {
    fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("build.rs")).unwrap()
}

/// The text of the `native` builder closure in `build.rs`.
fn native_block(build: &str) -> &str {
    let start = build
        .find("let native = || {")
        .expect("build.rs has the shared builder `native`");
    let end = start
        + build[start..]
            .find("\n    };")
            .expect("the shared builder closes");
    &build[start..end]
}

#[test]
fn every_compile_goes_through_the_one_builder_that_sets_the_define() {
    let build = build_rs();
    let block = native_block(&build);
    let define_call = format!("define(\"{DEFINE}\"");
    // R15 E1: a compiler made any other way (`Build::default()`, an imported
    // `Build`), or the define taken back off by flag, would pass the counts
    // below unseen.
    assert_eq!(
        build.matches("Build::").count(),
        1,
        "build.rs names cc's Build once, where the shared builder creates it"
    );
    assert!(
        !build.contains("\"-U"),
        "build.rs must not undefine a macro by flag"
    );
    assert_eq!(
        build.matches("cc::Build::new()").count(),
        1,
        "build.rs must create its compiler in one place, the shared builder"
    );
    assert!(
        block.contains("cc::Build::new()"),
        "the one compiler is created inside the shared builder"
    );
    assert_eq!(
        build.matches(&define_call).count(),
        1,
        "{DEFINE} must be set in exactly one place"
    );
    assert!(
        block.contains(&define_call),
        "{DEFINE} must be set inside the shared builder, so no file is compiled without it"
    );
    assert!(
        block.contains("if mlx.is_some()"),
        "the define follows the mlx feature and nothing else"
    );
    // The builder can only read `mlx` if it is resolved first.
    assert!(
        build.find("let mlx = mlx_root();").unwrap() < build.find("let native = || {").unwrap(),
        "mlx_root() is resolved before the shared builder is made"
    );
}

#[test]
fn every_source_file_that_reads_the_define_is_compiled_by_this_build() {
    let build = build_rs();
    let rt = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native/rt");
    let mut readers = Vec::new();
    for entry in fs::read_dir(&rt).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap().to_string();
        let is_source = name.ends_with(".cpp") || name.ends_with(".mm");
        if is_source && fs::read_to_string(&path).unwrap().contains(DEFINE) {
            readers.push(name);
        }
    }
    readers.sort();
    // The probe is one of them: it is the file the miss was in.
    assert!(
        readers.iter().any(|n| n == "rt_substrate.cpp"),
        "the probe reads {DEFINE} (readers: {readers:?})"
    );
    for name in &readers {
        assert!(
            build.contains(&format!("\"{name}\"")),
            "{name} reads {DEFINE} and build.rs does not compile it: a build could hold it \
             under another define state than the engine's"
        );
    }
}
