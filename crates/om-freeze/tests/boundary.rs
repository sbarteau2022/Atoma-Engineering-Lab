//! Integration tests for `check boundary` (packet H-1, gate G-BND-1).
//!
//! The scan is run twice on every fixture: once on a clean copy that must
//! pass, once on the same copy with one planted fault that must be caught by
//! name. The fixtures live in temporary directories; each test cleans up the
//! directory it made.

use om_freeze::boundary::{check_boundary, check_boundary_paths, Finding as BoundaryFinding};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// A unique, writable scratch directory that this test is responsible for
/// removing at the end.
struct Scratch {
    path: PathBuf,
}

impl Scratch {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "om-freeze-h1-{prefix}-{}-{nanos}-{n}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create scratch");
        Self { path: dir }
    }
    fn root(&self) -> &Path {
        &self.path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Write a tiny Cargo.toml declaring one dep in [dependencies]. The dep name
/// is the caller's.
fn write_cargo_with_dep(dir: &Path, dep: &str) {
    fs::create_dir_all(dir).unwrap();
    let body = format!(
        "[package]\nname = \"mock\"\nversion = \"0.1.0\"\n\n[dependencies]\n{dep} = \"1\"\n"
    );
    fs::write(dir.join("Cargo.toml"), body).unwrap();
    fs::create_dir_all(dir.join("src")).unwrap();
    fs::write(dir.join("src/lib.rs"), "").unwrap();
}

/// Write a tiny Cargo.toml that declares no forbidden dependency.
fn write_clean_cargo(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let body = "[package]\nname = \"mock\"\nversion = \"0.1.0\"\n\n[dependencies]\nserde = \"1\"\n";
    fs::write(dir.join("Cargo.toml"), body).unwrap();
    fs::create_dir_all(dir.join("src")).unwrap();
    fs::write(dir.join("src/lib.rs"), "").unwrap();
}

#[test]
fn a_clean_boundary_crate_passes() {
    let scratch = Scratch::new("clean");
    let crate_dir = scratch.root().join("crates/mock");
    write_clean_cargo(&crate_dir);
    let findings = check_boundary_paths(scratch.root(), &["crates/mock"]).unwrap();
    assert!(findings.is_empty(), "clean must pass: {findings:?}");
}

#[test]
fn a_planted_forbidden_dep_fails_by_name() {
    for dep in ["serde_json", "json", "simd-json", "pyo3", "cpython"] {
        let scratch = Scratch::new(&format!("dep-{dep}"));
        let crate_dir = scratch.root().join("crates/mock");
        write_cargo_with_dep(&crate_dir, dep);
        let findings = check_boundary_paths(scratch.root(), &["crates/mock"]).unwrap();
        let mut hit = false;
        for f in &findings {
            if let BoundaryFinding::ForbiddenDep { dep: d, line, .. } = f {
                assert!(*line > 0);
                if d == dep {
                    hit = true;
                }
            }
        }
        assert!(hit, "planted dep `{dep}` must be caught; got: {findings:?}");
    }
}

#[test]
fn a_planted_forbidden_file_fails_by_extension() {
    for ext in ["py", "json"] {
        let scratch = Scratch::new(&format!("file-{ext}"));
        let crate_dir = scratch.root().join("crates/mock");
        write_clean_cargo(&crate_dir);
        let planted = crate_dir.join("src").join(format!("snippet.{ext}"));
        fs::write(&planted, b"content").unwrap();
        let findings = check_boundary_paths(scratch.root(), &["crates/mock"]).unwrap();
        let mut hit = false;
        for f in &findings {
            if let BoundaryFinding::ForbiddenFile { ext: e, file } = f {
                if e == ext && file == &planted {
                    hit = true;
                }
            }
        }
        assert!(hit, "planted .{ext} file must be caught; got: {findings:?}");
    }
}

#[test]
fn a_dep_in_dev_dependencies_is_also_caught() {
    let scratch = Scratch::new("dev-dep");
    let crate_dir = scratch.root().join("crates/mock");
    fs::create_dir_all(&crate_dir).unwrap();
    let body = "[package]\nname = \"mock\"\nversion = \"0.1.0\"\n\n[dev-dependencies]\nserde_json = \"1\"\n";
    fs::write(crate_dir.join("Cargo.toml"), body).unwrap();
    fs::create_dir_all(crate_dir.join("src")).unwrap();
    fs::write(crate_dir.join("src/lib.rs"), "").unwrap();
    let findings = check_boundary_paths(scratch.root(), &["crates/mock"]).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, BoundaryFinding::ForbiddenDep { dep, .. } if dep == "serde_json")),
        "dev-dependencies serde_json must be caught: {findings:?}"
    );
}

#[test]
fn a_dep_in_target_specific_dependencies_is_caught() {
    let scratch = Scratch::new("target-dep");
    let crate_dir = scratch.root().join("crates/mock");
    fs::create_dir_all(&crate_dir).unwrap();
    let body = "[package]\nname = \"mock\"\nversion = \"0.1.0\"\n\n\
                [target.'cfg(unix)'.dependencies]\npyo3 = \"0.1\"\n";
    fs::write(crate_dir.join("Cargo.toml"), body).unwrap();
    fs::create_dir_all(crate_dir.join("src")).unwrap();
    fs::write(crate_dir.join("src/lib.rs"), "").unwrap();
    let findings = check_boundary_paths(scratch.root(), &["crates/mock"]).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, BoundaryFinding::ForbiddenDep { dep, .. } if dep == "pyo3")),
        "target.'cfg(unix)'.dependencies must be caught: {findings:?}"
    );
}

#[test]
fn a_file_under_target_or_dot_git_is_ignored() {
    let scratch = Scratch::new("skip");
    let crate_dir = scratch.root().join("crates/mock");
    write_clean_cargo(&crate_dir);
    fs::create_dir_all(crate_dir.join("target/debug")).unwrap();
    fs::write(crate_dir.join("target/debug/x.json"), b"{}").unwrap();
    fs::create_dir_all(crate_dir.join(".git/objects")).unwrap();
    fs::write(crate_dir.join(".git/config.json"), b"{}").unwrap();
    let findings = check_boundary_paths(scratch.root(), &["crates/mock"]).unwrap();
    assert!(
        findings.is_empty(),
        "target/ and .git/ must be skipped; got: {findings:?}"
    );
}

#[test]
fn a_missing_boundary_path_is_skipped() {
    let scratch = Scratch::new("missing");
    // Do not create any crate directory. The scan must not error.
    let findings =
        check_boundary_paths(scratch.root(), &["crates/not_there", "native/also_not"]).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn check_boundary_on_the_real_workspace_root_passes_today() {
    // The command is run from anywhere inside the workspace. Locate the root
    // the same way `om-freeze` does and run the real default scan over it.
    // Passes on main today; a later change that breaks the rule will fail
    // this test, which is the gate's purpose.
    let root = workspace_root();
    let findings = check_boundary(&root).expect("scan");
    assert!(
        findings.is_empty(),
        "main must pass check boundary today; got:\n{}",
        findings
            .iter()
            .map(|f| format!("  {f}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// Walk up from this test file to find the workspace `Cargo.toml` that lists
/// `crates/om-freeze` as a member.
fn workspace_root() -> PathBuf {
    let mut dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    loop {
        if dir.join("Cargo.toml").exists() {
            let body = fs::read_to_string(dir.join("Cargo.toml")).unwrap();
            if body.contains("crates/om-freeze") {
                return dir;
            }
        }
        if !dir.pop() {
            panic!("could not find workspace root");
        }
    }
}
