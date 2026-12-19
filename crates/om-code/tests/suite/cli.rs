//! The `om-code` command run as a process: `unit` and `index` over files
//! written here in a scratch directory, the facts files it writes read
//! back through the strict decoder, and the index digest recomputed from
//! those files with SHA-256 called directly.
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19.

use om_ir::code_graph::{ParseStatus, UnitFacts};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_om-code"))
}

/// A fresh scratch directory under the target's temporary area, named by
/// the test so parallel tests never share one.
fn scratch(test: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("om-code-cli-{test}"));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).unwrap_or_else(|e| panic!("clear {}: {e}", dir.display()));
    }
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("create {}: {e}", dir.display()));
    dir
}

fn write(dir: &Path, rel: &str, text: &[u8]) {
    let p = dir.join(rel);
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent)
            .unwrap_or_else(|e| panic!("create {}: {e}", parent.display()));
    }
    std::fs::write(&p, text).unwrap_or_else(|e| panic!("write {}: {e}", p.display()));
}

fn stdout(o: &Output) -> String {
    String::from_utf8(o.stdout.clone()).expect("the command prints UTF-8")
}

fn line<'a>(out: &'a str, prefix: &str) -> &'a str {
    out.lines()
        .find_map(|l| l.strip_prefix(prefix))
        .unwrap_or_else(|| panic!("no line starting {prefix:?} in:\n{out}"))
}

#[test]
fn unit_prints_status_and_counts() {
    let dir = scratch("unit");
    write(&dir, "a.rs", b"pub fn f() -> u8 { 1 }\nenum E { A, B }\n");
    let file = dir.join("a.rs");
    let o = bin()
        .arg("unit")
        .arg(&file)
        .args(["--commit", "abc"])
        .output()
        .expect("run om-code");
    assert!(
        o.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    let out = stdout(&o);
    assert_eq!(line(&out, "status: "), "parsed");
    assert_eq!(line(&out, "commit: "), "abc");
    assert_eq!(line(&out, "symbols: "), "4 (function 1, enum 1, variant 2)");
    assert_eq!(line(&out, "bytes: "), "39");
    let again = bin()
        .arg("unit")
        .arg(&file)
        .args(["--commit", "abc"])
        .output()
        .expect("run om-code");
    assert_eq!(
        o.stdout, again.stdout,
        "two runs over the same bytes print the same lines"
    );
}

#[test]
fn unit_prints_a_refusal_with_its_line() {
    let dir = scratch("unit-refused");
    write(&dir, "bad.rs", b"fn a() {}\n\nfn b( {\n");
    let o = bin()
        .arg("unit")
        .arg(dir.join("bad.rs"))
        .output()
        .expect("run om-code");
    assert!(o.status.success(), "a refusal is a result, not an error");
    let out = stdout(&o);
    assert!(
        line(&out, "status: ").starts_with("refused at line 3: "),
        "{out}"
    );
    assert_eq!(line(&out, "commit: "), "(none declared)");
}

#[test]
fn index_writes_decodable_facts_and_its_digest_recomputes() {
    let dir = scratch("index");
    let root = dir.join("root");
    write(&root, "src/b.rs", b"mod m { pub struct S; }\n");
    write(&root, "src/a.rs", b"use crate::m::S;\nfn g(s: S) {}\n");
    write(&root, "bad.rs", b"fn x( {\n");
    write(&root, "README.md", b"not rust\n");
    // Out of order on purpose: the index orders by path bytes.
    write(&dir, "list.txt", b"src/b.rs\nREADME.md\nsrc/a.rs\nbad.rs\n");
    let out_dir = dir.join("out");
    let o = bin()
        .arg("index")
        .arg(&root)
        .arg("--list")
        .arg(dir.join("list.txt"))
        .arg("--out")
        .arg(&out_dir)
        .output()
        .expect("run om-code");
    assert!(
        o.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    let out = stdout(&o);
    assert_eq!(
        line(&out, "files: "),
        "3 rust, 2 parsed, 1 refused, 1 other paths skipped"
    );
    assert!(
        out.lines().any(|l| l.starts_with("refused bad.rs:1: ")),
        "{out}"
    );

    let mut pre = b"om-code-index-v1\0".to_vec();
    for path in ["bad.rs", "src/a.rs", "src/b.rs"] {
        let bytes = std::fs::read(out_dir.join(format!("{path}.facts")))
            .unwrap_or_else(|e| panic!("read facts of {path}: {e}"));
        let facts = UnitFacts::decode(&bytes).unwrap_or_else(|e| panic!("decode {path}: {e}"));
        assert_eq!(
            facts.encode().expect("encode"),
            bytes,
            "{path}: re-encoding is byte-equal"
        );
        let refused = matches!(facts.status, ParseStatus::Refused { .. });
        assert_eq!(refused, path == "bad.rs", "{path}");
        let mut d = Sha256::new();
        d.update(b"om-code-facts-v1\0");
        d.update(&bytes);
        pre.extend_from_slice(&d.finalize());
    }
    assert!(
        !out_dir.join("README.md.facts").exists(),
        "other paths write nothing"
    );
    let want: String = Sha256::digest(&pre)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(line(&out, "index_digest: "), want);
}

#[test]
fn index_refuses_a_duplicate_and_a_bad_path() {
    let dir = scratch("index-refuse");
    write(&dir, "root/a.rs", b"fn a() {}\n");
    for (name, list, says) in [
        ("dup", "a.rs\na.rs\n", "appears twice"),
        ("abs", "/etc/passwd\n", "breaks the workspace path rule"),
        ("up", "../a.rs\n", "breaks the workspace path rule"),
        ("empty", "a.rs\n\n", "an empty line"),
    ] {
        write(&dir, &format!("{name}.txt"), list.as_bytes());
        let o = bin()
            .arg("index")
            .arg(dir.join("root"))
            .arg("--list")
            .arg(dir.join(format!("{name}.txt")))
            .arg("--out")
            .arg(dir.join(format!("out-{name}")))
            .output()
            .expect("run om-code");
        assert_eq!(o.status.code(), Some(1), "{name}");
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(err.contains(says), "{name}: {err}");
        assert!(
            !dir.join(format!("out-{name}")).exists(),
            "{name}: nothing written"
        );
    }
}

#[test]
fn usage_errors_exit_two() {
    for args in [
        vec![],
        vec!["unit"],
        vec!["unit", "a", "b"],
        vec!["index", "r"],
        vec!["index", "r", "--list", "l"],
        vec!["frob"],
        vec!["unit", "a", "--frob"],
        vec!["unit", "a", "--commit"],
        vec!["link", "r", "--list", "l"],
        vec!["link", "--list", "l", "--out", "o"],
        vec!["seams", "g"],
        vec!["seams", "--enum", "a::K"],
        vec!["seams", "g", "--enum"],
    ] {
        let o = bin().args(&args).output().expect("run om-code");
        assert_eq!(o.status.code(), Some(2), "{args:?}");
        assert!(
            String::from_utf8_lossy(&o.stderr).contains("usage: om-code"),
            "{args:?}"
        );
    }
}

#[test]
fn unit_on_a_missing_file_exits_one() {
    let dir = scratch("missing");
    let o = bin()
        .arg("unit")
        .arg(dir.join("nope.rs"))
        .output()
        .expect("run om-code");
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).contains("cannot read"));
}

/// `om-code link` writes graph bytes the strict decoder reads back, prints
/// the digest recomputed here (SHA-256 of the domain, a zero byte and the
/// graph bytes, called directly) and the counts by link kind; `om-code
/// seams` over those bytes prints one line per site. Packet CODE-2.
#[test]
fn link_writes_a_graph_and_seams_reads_it() {
    let dir = scratch("link");
    let root = dir.join("root");
    write(&root, "Cargo.toml", b"[workspace]\nmembers = [\"a\"]\n");
    write(&root, "a/Cargo.toml", b"[package]\nname = \"a\"\n");
    write(
        &root,
        "a/src/lib.rs",
        b"pub enum Kind { A, B }\npub fn f(k: Kind) -> u8 { match k { Kind::A => 1, Kind::B => 2 } }\npub fn g(k: Kind) -> u8 { match k { Kind::A => 1, _ => 0 } }\n",
    );
    write(
        &dir,
        "list.txt",
        b"a/src/lib.rs\nCargo.toml\na/Cargo.toml\n",
    );
    let graph = dir.join("graph.bin");
    let o = bin()
        .arg("link")
        .arg(&root)
        .arg("--list")
        .arg(dir.join("list.txt"))
        .arg("--out")
        .arg(&graph)
        .output()
        .expect("run om-code");
    assert!(
        o.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    let out = stdout(&o);
    assert_eq!(
        line(&out, "units: "),
        "1 in workspace members (1 placed, 0 unplaced, 0 refused); 0 outside"
    );
    assert_eq!(
        line(&out, "links matches_on: "),
        "2 proven, 0 ambiguous, 0 external, 0 unresolved, 0 by name"
    );
    let bytes = std::fs::read(&graph).expect("the graph is written");
    let g = om_ir::code_link::CodeGraph::decode(&bytes).expect("decodes");
    assert_eq!(g.encode().expect("encodes"), bytes);
    let mut d = Sha256::new();
    d.update(b"om-code-graph-v1\0");
    d.update(&bytes);
    let want: String = d.finalize().iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(line(&out, "graph_digest: "), want);
    assert_eq!(line(&out, "graph bytes: "), bytes.len().to_string());

    let o = bin()
        .arg("seams")
        .arg(&graph)
        .args(["--enum", "a::Kind"])
        .output()
        .expect("run om-code");
    assert!(
        o.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    let out = stdout(&o);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(
        lines,
        vec![
            "enum a::Kind gains a variant",
            "hard a/src/lib.rs:2: match in f",
            "soft a/src/lib.rs:3: match in g with a catch-all arm",
            "seams: 1 hard, 1 soft, 0 use, 0 file",
        ]
    );
    let o = bin()
        .arg("seams")
        .arg(&graph)
        .args(["--enum", "a::Nope"])
        .output()
        .expect("run om-code");
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).contains("no enum named a::Nope"));
}

#[test]
fn link_refuses_a_manifest_it_cannot_read_naming_the_line() {
    let dir = scratch("link-refuse");
    let root = dir.join("root");
    write(&root, "Cargo.toml", b"[workspace]\nmembers = [\"a\"]\n");
    write(
        &root,
        "a/Cargo.toml",
        b"[package]\nname = \"a\"\n[target.'cfg(unix)'.dependencies]\n",
    );
    write(&root, "a/src/lib.rs", b"pub fn f() {}\n");
    write(
        &dir,
        "list.txt",
        b"Cargo.toml\na/Cargo.toml\na/src/lib.rs\n",
    );
    let graph = dir.join("graph.bin");
    let o = bin()
        .arg("link")
        .arg(&root)
        .arg("--list")
        .arg(dir.join("list.txt"))
        .arg("--out")
        .arg(&graph)
        .output()
        .expect("run om-code");
    assert_eq!(o.status.code(), Some(1));
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("a/Cargo.toml:3:"), "{err}");
    assert!(!graph.exists(), "nothing written");
}
