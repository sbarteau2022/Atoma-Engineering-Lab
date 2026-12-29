//! Tests for the K-CODE extractor (packet P8-03).
//!
//! Called by `cargo test -p om-bench --test corpus_code`.
//! Provenance: ONE_MIND.md §6 PR-MEM-3 and Amendment 1; §8.4.4 packet P8-03.
//! The committed fixture is `evidence/mem3/fixtures/code/`. P8-03 names
//! `crates/om-bench/tests/data/code/`. G-BND-1 forbids `.py` under `crates/`
//! because §3.3 lists `om-bench` and the edge list does not, so the tree
//! cannot sit there. The tests are the same.

use om_bench::corpus_code::{extract_checkout, extract_commit_tree, extract_sources, Source};
use om_bench::parse_edge_file;
use std::path::{Path, PathBuf};
use std::process::Command;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("evidence")
        .join("mem3")
        .join("fixtures")
        .join("code")
}

fn load(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    walk(dir, dir, &mut out);
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn walk(root: &Path, dir: &Path, out: &mut Vec<(String, Vec<u8>)>) {
    let mut ents: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap())
        .collect();
    ents.sort_by_key(|e| e.file_name());
    for ent in ents {
        let path = ent.path();
        if path.is_dir() {
            walk(root, &path, out);
            continue;
        }
        let rel = path
            .strip_prefix(root)
            .unwrap()
            .to_str()
            .unwrap()
            .replace('\\', "/");
        if rel.ends_with(".rs")
            || rel.ends_with(".ts")
            || rel.ends_with(".tsx")
            || rel.ends_with(".py")
        {
            out.push((rel, std::fs::read(&path).unwrap()));
        }
    }
}

fn extract(files: &[(String, Vec<u8>)]) -> om_bench::corpus_code::Extraction {
    let sources: Vec<Source<'_>> = files
        .iter()
        .map(|(p, b)| Source { path: p, bytes: b })
        .collect();
    extract_sources(&sources)
}

fn edges_of(ext: &om_bench::corpus_code::Extraction) -> Vec<(String, String)> {
    let nodes: Vec<&str> = ext.node_list.lines().collect();
    let g = parse_edge_file(&ext.edge_bytes).expect("edge file");
    let mut edges = Vec::new();
    for u in 0..g.nodes() {
        for &v in g.neighbours(u) {
            if (v as usize) > u {
                edges.push((nodes[u].to_string(), nodes[v as usize].to_string()));
            }
        }
    }
    edges.sort();
    edges
}

fn expected() -> Vec<(&'static str, &'static str)> {
    vec![
        ("abs_import.py", "pkg/other.py"),
        ("abs_import.py", "pkg/sub/__init__.py"),
        ("abs_import.py", "pkg/sub/mod.py"),
        ("pkg/other.py", "pkg/sub/mod.py"),
        ("pkg/sub/__init__.py", "pkg/sub/mod.py"),
        ("src/graph.rs", "src/lib.rs"),
        ("src/graph.rs", "src/util/inner.rs"),
        ("src/graph.rs", "src/util/mod.rs"),
        ("src/util/inner.rs", "src/util/mod.rs"),
        ("web/app.ts", "web/main.tsx"),
        ("web/app.ts", "web/ui/index.ts"),
        ("web/main.tsx", "web/ui/index.ts"),
    ]
}

#[test]
fn the_fixture_resolves_as_the_rule_states() {
    let files = load(&fixture());
    let ext = extract(&files);
    assert_eq!(ext.files, 14);
    assert_eq!(
        ext.unresolved, 4,
        "a comment, a string or `use std` was counted"
    );
    let edges = edges_of(&ext);
    let want: Vec<(String, String)> = expected()
        .into_iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect();
    assert_eq!(edges, want);
    // `mod orphan` and `mod util` make no edge. `use crate::graph::nope::deeper`
    // stops at graph.rs, the longest existing module prefix.
    assert!(edges
        .iter()
        .all(|(a, b)| a != "src/orphan.rs" && b != "src/orphan.rs"));
    assert!(!edges.iter().any(|(a, b)| {
        (a == "src/lib.rs" && b == "src/util/mod.rs")
            || (a == "src/util/mod.rs" && b == "src/lib.rs")
    }));
    assert!(edges
        .iter()
        .any(|(a, b)| a == "src/graph.rs" && b == "src/lib.rs"));
    assert!(edges
        .iter()
        .any(|(a, b)| a == "web/app.ts" && b == "web/ui/index.ts"));
    assert!(edges
        .iter()
        .any(|(a, b)| a == "pkg/other.py" && b == "pkg/sub/mod.py"));
}

#[test]
fn two_runs_give_the_same_bytes() {
    let files = load(&fixture());
    let a = extract(&files);
    let b = extract(&files);
    assert_eq!(a.edge_bytes, b.edge_bytes);
    assert_eq!(a.node_list, b.node_list);
    assert_eq!(a.unresolved, b.unresolved);
    assert!(a.edge_bytes.ends_with(b"\n"));
    assert!(!a.edge_bytes.ends_with(b"\n\n"));
}

#[test]
fn a_directory_that_is_not_a_checkout_is_refused_by_name() {
    let dir = std::env::temp_dir().join(format!("om-bench-not-git-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let err = extract_checkout(
        &dir,
        "ff0071b1035565526d801b70cac03710d66f02589d15d9f381492c08b9c42d2e",
    )
    .expect_err("not a checkout");
    let text = err.to_string();
    assert!(
        text.contains("not a git checkout"),
        "refusal did not name the cause: {text}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_checkout_at_another_commit_is_refused_by_name() {
    let err = extract_checkout(&fixture(), "0000000000000000000000000000000000000000")
        .expect_err("wrong commit");
    let text = err.to_string();
    assert!(
        text.contains("not at commit"),
        "refusal did not name the cause: {text}"
    );
}

#[test]
fn the_freeze_commit_is_read_without_moving_head() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let before = git_head(&root);
    let ext = extract_commit_tree(
        &root,
        "ff0071b1035565526d801b70cac03710d66f02589d15d9f381492c08b9c42d2e",
    )
    .expect("freeze tree");
    let after = git_head(&root);
    assert_eq!(before, after, "extract_commit_tree moved HEAD");
    assert!(ext.files > 0);
    assert!(ext.edge_bytes.starts_with(b"om-edges 1\n"));
    let _ = parse_edge_file(&ext.edge_bytes).expect("freeze edge file");
    let graphs = root.join("evidence").join("mem3").join("graphs");
    let committed = std::fs::read(graphs.join("code-atoma-engineering-lab.edges"))
        .expect("committed edge file");
    assert_eq!(
        ext.edge_bytes, committed,
        "extractor drifted from evidence/mem3/graphs/code-atoma-engineering-lab.edges"
    );
    let nodes = std::fs::read_to_string(graphs.join("code-atoma-engineering-lab.nodes")).unwrap();
    assert_eq!(ext.node_list, nodes);
    let counts = format!(
        "files {}\nedges {}\nunresolved {}\n",
        ext.files, ext.edges, ext.unresolved
    );
    assert_eq!(
        counts,
        std::fs::read_to_string(graphs.join("code-atoma-engineering-lab.counts")).unwrap()
    );
}

fn git_head(root: &Path) -> String {
    let out = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["rev-parse", "HEAD"])
        .output()
        .unwrap();
    assert!(out.status.success());
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

#[test]
fn a_use_tree_nested_without_end_is_read() {
    let files = vec![
        (
            "src/lib.rs".to_string(),
            format!("use {}", "{".repeat(200_000)).into_bytes(),
        ),
        ("src/a.rs".to_string(), b"use crate::{{{{a}}}};".to_vec()),
    ];
    assert_eq!(extract(&files).files, 2);
}

#[test]
fn a_tracked_link_is_read_as_its_target_name_by_both_readers() {
    let dir = std::env::temp_dir().join(format!("om-bench-link-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("real.txt"), "import './b'\n").unwrap();
    std::fs::write(dir.join("b.ts"), "").unwrap();
    std::os::unix::fs::symlink("real.txt", dir.join("a.ts")).unwrap();
    let git = |args: &[&str]| {
        let out = Command::new("git")
            .arg("-C")
            .arg(&dir)
            .args(["-c", "user.email=t@example.invalid", "-c", "user.name=t"])
            .args(["-c", "commit.gpgsign=false"])
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "git {args:?}");
        String::from_utf8(out.stdout).unwrap().trim().to_string()
    };
    git(&["init", "-q"]);
    git(&["add", "-A"]);
    git(&["commit", "-qm", "t"]);
    let head = git(&["rev-parse", "HEAD"]);
    let checked_out = extract_checkout(&dir, &head).unwrap();
    let from_tree = extract_commit_tree(&dir, &head).unwrap();
    assert_eq!(checked_out.edge_bytes, from_tree.edge_bytes);
    assert_eq!(checked_out.edges, 0);
    let _ = std::fs::remove_dir_all(&dir);
}

fn edges_from(files: &[(&str, &str)]) -> Vec<(String, String)> {
    let owned: Vec<(String, Vec<u8>)> = files
        .iter()
        .map(|(p, t)| (p.to_string(), t.as_bytes().to_vec()))
        .collect();
    edges_of(&extract(&owned))
}

fn pair(a: &str, b: &str) -> (String, String) {
    (a.to_string(), b.to_string())
}

#[test]
fn a_rust_name_of_many_bytes_is_read_and_does_not_panic() {
    let lib = "mod été;\nuse crate::{a, été};\nuse crate::{ € , a};\n";
    let text = "let c = '\\é'; use crate::{a, '\\é, é€}; € 'é' ' é";
    for t in [text, "use crate::{a, €}", "use x::{€"] {
        edges_from(&[("src/lib.rs", t)]);
    }
    let got = edges_from(&[("src/lib.rs", lib), ("src/été.rs", ""), ("src/a.rs", "")]);
    assert_eq!(
        got,
        [
            pair("src/a.rs", "src/lib.rs"),
            pair("src/lib.rs", "src/été.rs")
        ]
    );
}

#[test]
fn a_python_or_typescript_name_of_many_bytes_is_resolved() {
    assert_eq!(
        edges_from(&[("a.py", "from été import x\n"), ("été.py", "")]),
        [pair("a.py", "été.py")]
    );
    assert_eq!(
        edges_from(&[("a.ts", "import x from \"./été\";\n"), ("été.ts", "")]),
        [pair("a.ts", "été.ts")]
    );
}

#[test]
fn a_replaced_object_does_not_change_what_is_extracted() {
    let dir = std::env::temp_dir().join(format!("om-bench-replace-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let git = |args: &[&str]| {
        let out = Command::new("git")
            .args(["-c", "user.name=t", "-c", "user.email=t@example.invalid"])
            .args(["-c", "commit.gpgsign=false"])
            .args(args)
            .current_dir(&dir)
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .output()
            .unwrap();
        assert!(out.status.success(), "git {args:?}");
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };
    git(&["init", "--quiet"]);
    std::fs::write(dir.join("a.py"), "import b\n").unwrap();
    std::fs::write(dir.join("b.py"), "").unwrap();
    git(&["add", "-A"]);
    git(&["commit", "--quiet", "-m", "c"]);
    let before = extract_commit_tree(&dir, "HEAD").unwrap();
    let old = git(&["rev-parse", "HEAD:a.py"]);
    let new = git(&["rev-parse", "HEAD:b.py"]);
    git(&["replace", &old, &new]);
    let after = extract_commit_tree(&dir, "HEAD").unwrap();
    assert_eq!(after.edge_bytes, before.edge_bytes);
    let _ = std::fs::remove_dir_all(&dir);
}
