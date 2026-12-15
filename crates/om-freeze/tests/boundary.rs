//! Integration tests for `check boundary` (packet H-1, gate G-BND-1).
//!
//! The scan is run twice on every fixture: once on a clean copy that must
//! pass, once on the same copy with one planted fault that must be caught by
//! name. The fixtures live in temporary directories; each test cleans up the
//! directory it made.
//!
//! Provenance: written in this repository (packets H-1, K-3 and K-8, ONE_MIND.md §8.4.5, §8.4.6).

use om_freeze::boundary::{
    check_boundary, check_boundary_paths, check_boundary_with_doc, read_layout,
    Finding as BoundaryFinding,
};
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
        "[package]\nname = \"fixture\"\nversion = \"0.1.0\"\n\n[dependencies]\n{dep} = \"1\"\n"
    );
    fs::write(dir.join("Cargo.toml"), body).unwrap();
    fs::create_dir_all(dir.join("src")).unwrap();
    fs::write(dir.join("src/lib.rs"), "").unwrap();
}

/// Write a tiny Cargo.toml that declares no forbidden dependency.
fn write_clean_cargo(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let body =
        "[package]\nname = \"fixture\"\nversion = \"0.1.0\"\n\n[dependencies]\nserde = \"1\"\n";
    fs::write(dir.join("Cargo.toml"), body).unwrap();
    fs::create_dir_all(dir.join("src")).unwrap();
    fs::write(dir.join("src/lib.rs"), "").unwrap();
}

#[test]
fn a_clean_boundary_crate_passes() {
    let scratch = Scratch::new("clean");
    let crate_dir = scratch.root().join("crates/fixture");
    write_clean_cargo(&crate_dir);
    let findings = check_boundary_paths(scratch.root(), &["crates/fixture"]).unwrap();
    assert!(findings.is_empty(), "clean must pass: {findings:?}");
}

#[test]
fn a_planted_forbidden_dep_fails_by_name() {
    for dep in ["serde_json", "json", "simd-json", "pyo3", "cpython"] {
        let scratch = Scratch::new(&format!("dep-{dep}"));
        let crate_dir = scratch.root().join("crates/fixture");
        write_cargo_with_dep(&crate_dir, dep);
        let findings = check_boundary_paths(scratch.root(), &["crates/fixture"]).unwrap();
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
        let crate_dir = scratch.root().join("crates/fixture");
        write_clean_cargo(&crate_dir);
        let planted = crate_dir.join("src").join(format!("snippet.{ext}"));
        fs::write(planted, b"content").unwrap();
        let findings = check_boundary_paths(scratch.root(), &["crates/fixture"]).unwrap();
        let mut hit = false;
        for f in &findings {
            if let BoundaryFinding::ForbiddenFile { ext: e, file } = f {
                if e == ext
                    && *file == Path::new("crates/fixture/src").join(format!("snippet.{ext}"))
                {
                    hit = true;
                }
            }
        }
        assert!(hit, "planted .{ext} file must be caught; got: {findings:?}");
    }
}

/// Write `body` as the whole `Cargo.toml` of `crates/fixture` and scan it.
fn scan_manifest(prefix: &str, body: &str) -> Vec<BoundaryFinding> {
    let scratch = Scratch::new(prefix);
    let crate_dir = scratch.root().join("crates/fixture");
    fs::create_dir_all(crate_dir.join("src")).unwrap();
    fs::write(crate_dir.join("Cargo.toml"), body).unwrap();
    fs::write(crate_dir.join("src/lib.rs"), "").unwrap();
    check_boundary_paths(scratch.root(), &["crates/fixture"]).unwrap()
}

fn caught(findings: &[BoundaryFinding], dep: &str) -> bool {
    findings
        .iter()
        .any(|f| matches!(f, BoundaryFinding::ForbiddenDep { dep: d, .. } if d == dep))
}

const HEAD: &str = "[package]\nname = \"fixture\"\nversion = \"0.1.0\"\n\n";

#[test]
fn k3_form_plain_version_string_is_caught() {
    let f = scan_manifest(
        "k3-plain",
        &format!("{HEAD}[dependencies]\nserde_json = \"1\"\n"),
    );
    assert!(caught(&f, "serde_json"), "{f:?}");
}

#[test]
fn k3_form_inline_table_is_caught() {
    let body = format!(
        "{HEAD}[dependencies]\nserde_json = {{ version = \"1\", features = [\"float_roundtrip\"] }}\n"
    );
    let f = scan_manifest("k3-inline", &body);
    assert!(caught(&f, "serde_json"), "{f:?}");
}

#[test]
fn k3_form_workspace_true_dotted_key_is_caught() {
    let f = scan_manifest(
        "k3-workspace",
        &format!("{HEAD}[dependencies]\nserde_json.workspace = true\n"),
    );
    assert!(caught(&f, "serde_json"), "{f:?}");
}

#[test]
fn k3_form_dependency_table_is_caught() {
    let body = format!("{HEAD}[dependencies.serde_json]\nversion = \"1\"\nfeatures = [\"x\"]\n");
    let f = scan_manifest("k3-table", &body);
    assert!(caught(&f, "serde_json"), "{f:?}");
}

#[test]
fn k3_form_renamed_package_is_caught_under_the_real_name() {
    let body =
        format!("{HEAD}[dependencies]\njs = {{ package = \"serde_json\", version = \"1\" }}\n");
    let f = scan_manifest("k3-renamed", &body);
    assert!(caught(&f, "serde_json"), "{f:?}");
}

#[test]
fn a_dep_in_dev_dependencies_is_also_caught() {
    let scratch = Scratch::new("dev-dep");
    let crate_dir = scratch.root().join("crates/fixture");
    fs::create_dir_all(&crate_dir).unwrap();
    let body = "[package]\nname = \"fixture\"\nversion = \"0.1.0\"\n\n[dev-dependencies]\nserde_json = \"1\"\n";
    fs::write(crate_dir.join("Cargo.toml"), body).unwrap();
    fs::create_dir_all(crate_dir.join("src")).unwrap();
    fs::write(crate_dir.join("src/lib.rs"), "").unwrap();
    let findings = check_boundary_paths(scratch.root(), &["crates/fixture"]).unwrap();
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
    let crate_dir = scratch.root().join("crates/fixture");
    fs::create_dir_all(&crate_dir).unwrap();
    let body = "[package]\nname = \"fixture\"\nversion = \"0.1.0\"\n\n\
                [target.'cfg(unix)'.dependencies]\npyo3 = \"0.1\"\n";
    fs::write(crate_dir.join("Cargo.toml"), body).unwrap();
    fs::create_dir_all(crate_dir.join("src")).unwrap();
    fs::write(crate_dir.join("src/lib.rs"), "").unwrap();
    let findings = check_boundary_paths(scratch.root(), &["crates/fixture"]).unwrap();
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
    let crate_dir = scratch.root().join("crates/fixture");
    write_clean_cargo(&crate_dir);
    fs::create_dir_all(crate_dir.join("target/debug")).unwrap();
    fs::write(crate_dir.join("target/debug/x.json"), b"{}").unwrap();
    fs::create_dir_all(crate_dir.join(".git/objects")).unwrap();
    fs::write(crate_dir.join(".git/config.json"), b"{}").unwrap();
    let findings = check_boundary_paths(scratch.root(), &["crates/fixture"]).unwrap();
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

/// A minimal ONE_MIND.md: §3.2 with an edge list, §3.3 with a layout block.
fn fixture_doc(listed: &[&str], edge: &[&str]) -> String {
    let mut doc = String::from(
        "### 3.2 The model boundary\n\nAllowed at the edge, decoded exactly once:\n\n",
    );
    for e in edge {
        doc.push_str(&format!("- JSON in `{e}`.\n"));
    }
    doc.push_str("\nOutside the boundary entirely: baselines.\n\n### 3.3 Repository layout\n\n```text\nRepo/\n  crates/\n");
    for c in listed {
        doc.push_str(&format!("    {c:<20} what it is\n"));
    }
    doc.push_str("  schema/                FlatBuffers\n```\n\n### 3.4 Next\n");
    doc
}

fn write_crate(root: &Path, name: &str, manifest_tail: &str) {
    let dir = root.join("crates").join(name);
    fs::create_dir_all(dir.join("src")).unwrap();
    fs::write(
        dir.join("Cargo.toml"),
        format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n{manifest_tail}"),
    )
    .unwrap();
    fs::write(dir.join("src/lib.rs"), "").unwrap();
}

#[test]
fn k3_a_tree_that_matches_the_document_passes_and_an_edge_crate_may_hold_json() {
    let scratch = Scratch::new("k3-clean");
    write_crate(scratch.root(), "om-a", "[dependencies]\nserde = \"1\"\n");
    write_crate(
        scratch.root(),
        "om-edge",
        "[dependencies]\nserde_json = \"1\"\n",
    );
    fs::write(scratch.root().join("crates/om-edge/cfg.json"), b"{}").unwrap();
    let doc = fixture_doc(&["om-a", "om-edge"], &["om-edge"]);
    let f = check_boundary_with_doc(scratch.root(), &doc).unwrap();
    assert!(f.is_empty(), "{f:?}");
}

#[test]
fn k3_a_crate_named_in_the_document_and_missing_on_disk_fails_by_path() {
    let scratch = Scratch::new("k3-missing");
    write_crate(scratch.root(), "om-a", "");
    let doc = fixture_doc(&["om-a", "om-gone"], &["om-a"]);
    let f = check_boundary_with_doc(scratch.root(), &doc).unwrap();
    assert!(
        f.iter().any(
            |x| matches!(x, BoundaryFinding::MissingCrate { path } if path == "crates/om-gone")
        ),
        "{f:?}"
    );
    let text = f.iter().map(|x| x.to_string()).collect::<String>();
    assert!(
        text.contains("crates/om-gone") && text.contains("missing on disk"),
        "{text}"
    );
}

#[test]
fn k3_an_edge_crate_missing_on_disk_fails_too() {
    let scratch = Scratch::new("k3-edge-missing");
    write_crate(scratch.root(), "om-a", "");
    let doc = fixture_doc(&["om-a"], &["om-ghost"]);
    let f = check_boundary_with_doc(scratch.root(), &doc).unwrap();
    assert!(
        f.iter().any(
            |x| matches!(x, BoundaryFinding::MissingCrate { path } if path == "crates/om-ghost")
        ),
        "{f:?}"
    );
}

#[test]
fn k3_a_crate_on_disk_named_in_neither_list_fails_by_path() {
    let scratch = Scratch::new("k3-unlisted");
    write_crate(scratch.root(), "om-a", "");
    write_crate(scratch.root(), "om-stray", "");
    let doc = fixture_doc(&["om-a"], &["om-a"]);
    let f = check_boundary_with_doc(scratch.root(), &doc).unwrap();
    assert!(
        f.iter().any(
            |x| matches!(x, BoundaryFinding::UnlistedCrate { path } if path == "crates/om-stray")
        ),
        "{f:?}"
    );
}

/// Like [`fixture_doc`], with crates the document marks `(planned)`.
fn fixture_doc_planned(listed: &[&str], planned: &[&str], edge: &[&str]) -> String {
    let doc = fixture_doc(listed, edge);
    let mut lines = String::new();
    for c in planned {
        lines.push_str(&format!("    {c:<20} (planned) what it will be\n"));
    }
    doc.replacen(
        "  schema/                FlatBuffers",
        &format!("{lines}  schema/                FlatBuffers"),
        1,
    )
}

#[test]
fn k8_a_planned_crate_that_is_not_on_disk_passes_and_is_neither_inside_nor_at_the_edge() {
    let scratch = Scratch::new("k8-planned-absent");
    write_crate(scratch.root(), "om-a", "");
    let doc = fixture_doc_planned(&["om-a"], &["om-later"], &["om-a"]);
    let f = check_boundary_with_doc(scratch.root(), &doc).unwrap();
    assert!(f.is_empty(), "{f:?}");
    let layout = read_layout(&doc).unwrap();
    assert_eq!(layout.planned, ["crates/om-later"]);
    assert!(!layout.listed.iter().any(|p| p == "crates/om-later"));
    assert!(!layout.inside().iter().any(|p| p == "crates/om-later"));
    assert!(!layout.edge.iter().any(|p| p == "crates/om-later"));
}

#[test]
fn k8_a_planned_crate_that_is_on_disk_fails_by_path_and_is_not_also_unlisted() {
    let scratch = Scratch::new("k8-planned-present");
    write_crate(scratch.root(), "om-a", "");
    write_crate(scratch.root(), "om-later", "");
    let doc = fixture_doc_planned(&["om-a"], &["om-later"], &["om-a"]);
    let f = check_boundary_with_doc(scratch.root(), &doc).unwrap();
    assert_eq!(
        f,
        [BoundaryFinding::PlannedButPresent {
            path: "crates/om-later".to_string()
        }],
        "{f:?}"
    );
    let text = f[0].to_string();
    assert!(
        text.contains("crates/om-later") && text.contains("(planned)"),
        "{text}"
    );
}

#[test]
fn k8_the_marker_counts_only_at_the_start_of_the_description() {
    // A crate whose description merely mentions `(planned)` later is a built
    // crate: it is listed, so its absence on disk is a finding.
    let scratch = Scratch::new("k8-marker-position");
    write_crate(scratch.root(), "om-a", "");
    let mut doc = fixture_doc(&["om-a", "om-gone"], &["om-a"]);
    doc = doc.replace(
        "om-gone              what it is",
        "om-gone              what it is (planned)",
    );
    let f = check_boundary_with_doc(scratch.root(), &doc).unwrap();
    assert!(
        f.iter().any(
            |x| matches!(x, BoundaryFinding::MissingCrate { path } if path == "crates/om-gone")
        ),
        "{f:?}"
    );
}

#[test]
fn k3_the_boundary_follows_the_document_not_the_code() {
    // The same tree is inside or at the edge depending only on the document.
    let scratch = Scratch::new("k3-follows");
    write_crate(
        scratch.root(),
        "om-new",
        "[dependencies]\nserde_json = \"1\"\n",
    );
    let inside = fixture_doc(&["om-new", "om-edge"], &["om-edge"]);
    write_crate(scratch.root(), "om-edge", "");
    let f = check_boundary_with_doc(scratch.root(), &inside).unwrap();
    assert!(
        f.iter().any(
            |x| matches!(x, BoundaryFinding::ForbiddenDep { file, dep, .. }
            if dep == "serde_json" && file == Path::new("crates/om-new/Cargo.toml"))
        ),
        "{f:?}"
    );
    let at_edge = fixture_doc(&["om-new", "om-edge"], &["om-new"]);
    let f = check_boundary_with_doc(scratch.root(), &at_edge).unwrap();
    assert!(f.is_empty(), "{f:?}");
}

#[test]
fn k3_each_form_is_caught_through_the_document_check() {
    let forms: [(&str, &str); 5] = [
        ("plain", "[dependencies]\nserde_json = \"1\"\n"),
        (
            "inline",
            "[dependencies]\nserde_json = { version = \"1\" }\n",
        ),
        ("workspace", "[dependencies]\nserde_json.workspace = true\n"),
        ("table", "[dependencies.serde_json]\nversion = \"1\"\n"),
        (
            "renamed",
            "[dependencies]\nj = { package = \"serde_json\", version = \"1\" }\n",
        ),
    ];
    for (label, tail) in forms {
        let scratch = Scratch::new(&format!("k3-doc-{label}"));
        write_crate(scratch.root(), "om-a", tail);
        let doc = fixture_doc(&["om-a"], &["om-server"]);
        write_crate(scratch.root(), "om-server", "");
        let f = check_boundary_with_doc(scratch.root(), &doc).unwrap();
        assert!(caught(&f, "serde_json"), "form {label}: {f:?}");
        let text = f.iter().map(|x| x.to_string()).collect::<String>();
        assert!(
            text.contains("crates/om-a/Cargo.toml:"),
            "form {label}: {text}"
        );
    }
}

#[test]
fn k3_a_rename_through_the_workspace_table_is_caught() {
    let scratch = Scratch::new("k3-ws-rename");
    fs::write(
        scratch.root().join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/om-a\"]\n\n[workspace.dependencies]\nj = { package = \"pyo3\", version = \"1\" }\n",
    )
    .unwrap();
    write_crate(
        scratch.root(),
        "om-a",
        "[dependencies]\nj.workspace = true\n",
    );
    let f = check_boundary_paths(scratch.root(), &["crates/om-a"]).unwrap();
    assert!(
        f.iter().any(
            |x| matches!(x, BoundaryFinding::ForbiddenDep { dep, alias, .. }
            if dep == "pyo3" && alias.as_deref() == Some("j"))
        ),
        "{f:?}"
    );
}

#[test]
fn k3_the_other_tables_and_spellings_are_caught() {
    let cases: [(&str, &str, &str); 6] = [
        (
            "build",
            "[build-dependencies]\nserde_json = \"1\"\n",
            "serde_json",
        ),
        (
            "dev-table",
            "[dev-dependencies.pyo3]\nversion = \"1\"\n",
            "pyo3",
        ),
        (
            "target-table",
            "[target.'cfg(unix)'.dependencies.cpython]\nversion = \"1\"\n",
            "cpython",
        ),
        ("hyphen", "[dependencies]\nsimd_json = \"1\"\n", "simd_json"),
        (
            "multi-line",
            "[dependencies]\nj = {\n  version = \"1\",\n  package = \"json\",\n}\n",
            "json",
        ),
        (
            "table-rename",
            "[dependencies.j]\nversion = \"1\"\npackage = \"serde_json\"\n",
            "serde_json",
        ),
    ];
    for (label, tail, dep) in cases {
        let f = scan_manifest(&format!("k3-{label}"), &format!("{HEAD}{tail}"));
        assert!(caught(&f, dep), "{label}: {f:?}");
    }
}

#[test]
fn k3_a_name_in_a_comment_a_string_or_a_feature_is_not_a_dependency() {
    let tail = "[dependencies]\n# serde_json = \"1\"\nserde = \"1\"\n\n[features]\njson = []\n";
    let f = scan_manifest("k3-not-deps", &format!("{HEAD}{tail}"));
    assert!(f.is_empty(), "{f:?}");
}

/// The live document is read, not pinned: it must parse, and what it calls
/// inside and at the edge must not overlap. Which crates it names is the
/// document's business, not this test's.
#[test]
fn k3_the_live_document_parses_into_disjoint_inside_and_edge_lists() {
    let root = workspace_root();
    let doc = fs::read_to_string(root.join("ONE_MIND.md")).unwrap();
    let layout = read_layout(&doc).expect("§3.2 and §3.3 of ONE_MIND.md");
    assert!(!layout.inside().is_empty(), "{layout:?}");
    for e in &layout.edge {
        assert!(!layout.inside().iter().any(|p| p == e), "{e}: {layout:?}");
    }
}

/// The live checker runs on the live tree and reports in the right form. It
/// asserts nothing about which violations exist.
#[test]
fn k3_the_live_checker_runs_and_every_finding_names_its_gate() {
    let root = workspace_root();
    let findings = check_boundary(&root).expect("scan");
    for f in &findings {
        assert!(f.to_string().contains("(G-BND-1"), "{f}");
    }
}

/// One constructed tree holds one violation of each kind the checker reports
/// from the document and the manifests: a crate named and not on disk, a
/// crate on disk and not named, and a JSON dependency outside the edge. The
/// edge crate holds JSON legitimately and is not reported.
#[test]
fn k3_a_constructed_tree_reports_each_kind_of_finding() {
    let scratch = Scratch::new("k3-each-kind");
    write_crate(
        scratch.root(),
        "om-a",
        "[dependencies]\nserde_json = \"1\"\n",
    );
    write_crate(
        scratch.root(),
        "om-edge",
        "[dependencies]\nserde_json = \"1\"\n",
    );
    write_crate(scratch.root(), "om-stray", "");
    let doc = fixture_doc(&["om-a", "om-edge", "om-gone"], &["om-edge"]);
    let findings = check_boundary_with_doc(scratch.root(), &doc).unwrap();
    let mut lines: Vec<String> = findings
        .iter()
        .map(|f| match f {
            BoundaryFinding::MissingCrate { path } => format!("missing {path}"),
            BoundaryFinding::UnlistedCrate { path } => format!("unlisted {path}"),
            BoundaryFinding::PlannedButPresent { path } => format!("planned-present {path}"),
            BoundaryFinding::ForbiddenDep { file, dep, .. } => {
                format!("dep {} {dep}", file.display())
            }
            BoundaryFinding::ForbiddenFile { file, ext } => {
                format!("file {} .{ext}", file.display())
            }
        })
        .collect();
    lines.sort();
    assert_eq!(
        lines,
        [
            "dep crates/om-a/Cargo.toml serde_json",
            "missing crates/om-gone",
            "unlisted crates/om-stray",
        ],
        "{findings:?}"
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
