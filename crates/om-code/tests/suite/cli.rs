//! The `om-code` command run as a process: `unit` and `index` over files
//! written here in a scratch directory, the facts files it writes read
//! back through the strict decoder, and the index digest recomputed from
//! those files with SHA-256 called directly.
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19.

use om_code::code_graph::{ParseStatus, UnitFacts};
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
        "1 (1 rust in workspace members, 0 c family); 1 placed, 0 unplaced, 0 refused, 0 floored; 0 rust outside"
    );
    assert_eq!(
        line(&out, "links matches_on: "),
        "2 proven, 0 ambiguous, 0 unproven, 0 external, 0 unresolved, 0 by name"
    );
    let bytes = std::fs::read(&graph).expect("the graph is written");
    let g = om_code::code_link::CodeGraph::decode(&bytes).expect("decodes");
    assert_eq!(g.encode().expect("encodes"), bytes);
    let mut d = Sha256::new();
    d.update(b"om-code-graph-v2\0");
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
            "seams: 1 hard, 1 soft, 0 use, 0 abi, 0 file",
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

/// A mixed workspace: one Rust import with one C declaration, one with
/// none, a header with a missing include, a file the grammar does not
/// cover and one it reads with an error.
fn mixed_root(dir: &Path) -> PathBuf {
    let root = dir.join("root");
    write(&root, "Cargo.toml", b"[workspace]\nmembers = [\"a\"]\n");
    write(&root, "a/Cargo.toml", b"[package]\nname = \"a\"\n");
    write(
        &root,
        "a/src/lib.rs",
        b"extern \"C\" {\n    pub fn one_decl(x: i32) -> i32;\n    pub fn nowhere();\n}\n",
    );
    write(
        &root,
        "native/api.h",
        b"#include \"gone.h\"\nint one_decl(int x);\nenum color { RED };\n",
    );
    write(&root, "native/view.mm", b"@interface X\n@end\n");
    write(&root, "native/bad.c", b"int )( broken;\n");
    write(
        dir,
        "list.txt",
        b"Cargo.toml\na/Cargo.toml\na/src/lib.rs\nnative/api.h\nnative/view.mm\nnative/bad.c\n",
    );
    root
}

#[cfg(not(feature = "c-family"))]
#[test]
fn without_the_feature_c_family_paths_are_refused_naming_it_or_left_out_by_flag() {
    let dir = scratch("mixed-off");
    let root = mixed_root(&dir);
    let o = bin()
        .arg("unit")
        .arg(root.join("native/api.h"))
        .output()
        .expect("run om-code");
    assert_eq!(o.status.code(), Some(1));
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("c-family") && err.contains("api.h"), "{err}");
    assert!(o.stdout.is_empty(), "no facts are printed");
    for (cmd, out) in [("index", "out"), ("link", "g.bin")] {
        let o = bin()
            .arg(cmd)
            .arg(&root)
            .arg("--list")
            .arg(dir.join("list.txt"))
            .arg("--out")
            .arg(dir.join(out))
            .output()
            .expect("run om-code");
        assert_eq!(o.status.code(), Some(1), "{cmd}");
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(err.contains("c-family"), "{cmd}: {err}");
        assert!(
            err.contains("--rust-only"),
            "{cmd} names the way out: {err}"
        );
        assert!(!dir.join(out).exists(), "{cmd} wrote nothing");
    }
    // Asked for by name, the Rust-only graph is built and says how many
    // paths it left out.
    let o = bin()
        .arg("link")
        .arg(&root)
        .arg("--list")
        .arg(dir.join("list.txt"))
        .arg("--out")
        .arg(dir.join("g.bin"))
        .arg("--rust-only")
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
        "1 (1 rust in workspace members, 0 c family); 1 placed, 0 unplaced, 0 refused, 0 floored; 0 rust outside"
    );
    assert_eq!(
        line(&out, "links abi: "),
        "0 proven, 0 ambiguous, 0 unproven, 0 external, 2 unresolved, 0 by name",
        "with no C-family unit read, neither import has a declaration"
    );
    assert!(
        out.contains("3 paths left out (--rust-only)"),
        "the count of C-family paths left out is printed:\n{out}"
    );
}

/// `--rust-only` in either build: the C-family paths were left out by the
/// flag, so no ABI name may read as having no declaration. Each one reads
/// `abi_c_family_not_read`.
#[test]
fn rust_only_gives_an_abi_name_the_reason_that_names_the_files_left_out() {
    let dir = scratch("mixed-rust-only");
    let root = mixed_root(&dir);
    let o = bin()
        .arg("link")
        .arg(&root)
        .arg("--list")
        .arg(dir.join("list.txt"))
        .arg("--out")
        .arg(dir.join("g.bin"))
        .arg("--rust-only")
        .output()
        .expect("run om-code");
    assert!(
        o.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    let out = stdout(&o);
    assert_eq!(
        line(&out, "abi names in the graph: "),
        "2 sites; 0 proven, 0 ambiguous, 0 unproven, 2 unresolved"
    );
    assert_eq!(
        line(&out, "  abi unresolved abi_c_family_not_read: "),
        "2 in the graph, 0 outside"
    );
    let abi: Vec<&str> = out.lines().filter(|l| l.starts_with("abi ")).collect();
    assert_eq!(
        abi,
        vec![
            "abi names in the graph: 2 sites; 0 proven, 0 ambiguous, 0 unproven, 2 unresolved",
            "abi names outside the graph: 0 (0 in files outside every workspace member, 0 in unplaced files); 0 proven, 0 ambiguous, 0 unproven, 0 unresolved",
            "abi unresolved:abi_c_family_not_read one_decl a/src/lib.rs:2",
            "abi unresolved:abi_c_family_not_read nowhere a/src/lib.rs:3",
        ]
    );
    assert!(
        !out.contains("abi_no_declaration"),
        "nobody looked for a declaration:\n{out}"
    );
    assert!(out.contains("3 paths left out (--rust-only)"), "{out}");
}

#[cfg(feature = "c-family")]
#[test]
fn the_guard_and_each_kind_of_ambiguity_are_printed_by_name() {
    let dir = scratch("mixed-guard");
    let root = dir.join("root");
    write(&root, "Cargo.toml", b"[workspace]\nmembers = [\"a\"]\n");
    write(&root, "a/Cargo.toml", b"[package]\nname = \"a\"\n");
    write(
        &root,
        "a/src/lib.rs",
        b"extern \"C\" {\n    pub fn guarded(x: i32) -> i32;\n    pub fn two_texts();\n    pub fn two_bodies();\n}\n",
    );
    // Lines 1-3 and 7-9 are the guard.
    write(
        &root,
        "native/api.h",
        b"#ifdef __cplusplus\nextern \"C\" {\n#endif\nint guarded(int x);\nvoid two_texts(void);\nvoid two_bodies(void);\n#ifdef __cplusplus\n} /* extern \"C\" */\n#endif\n",
    );
    write(
        &root,
        "native/a.c",
        b"int guarded(int value) { return value; }\nvoid two_texts(int n) {}\nvoid two_bodies(void) {}\n",
    );
    write(&root, "native/b.c", b"void two_bodies(void) {}\n");
    write(
        &dir,
        "list.txt",
        b"Cargo.toml\na/Cargo.toml\na/src/lib.rs\nnative/api.h\nnative/a.c\nnative/b.c\n",
    );
    let o = bin()
        .arg("unit")
        .arg(root.join("native/api.h"))
        .output()
        .expect("run om-code");
    assert!(o.status.success());
    let out = stdout(&o);
    assert_eq!(line(&out, "status: "), "parsed");
    assert_eq!(
        line(&out, "linkage guard: "),
        "recognised, lines 1-3 and 7-9 handed to the parser as spaces; the declarations between them have C linkage"
    );
    assert_eq!(line(&out, "abi names: "), "3 (c_linkage 3)");
    let o = bin()
        .arg("link")
        .arg(&root)
        .arg("--list")
        .arg(dir.join("list.txt"))
        .arg("--out")
        .arg(dir.join("g.bin"))
        .output()
        .expect("run om-code");
    assert!(
        o.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    let out = stdout(&o);
    let abi: Vec<&str> = out
        .lines()
        .filter(|l| l.starts_with("abi ") || l.starts_with("  abi "))
        .collect();
    assert_eq!(
        abi,
        vec![
            "abi names in the graph: 3 sites; 1 proven, 2 ambiguous, 0 unproven, 0 unresolved",
            "abi names outside the graph: 0 (0 in files outside every workspace member, 0 in unplaced files); 0 proven, 0 ambiguous, 0 unproven, 0 unresolved",
            "  abi ambiguous, conflicting declarations: 1 in the graph, 0 outside",
            "  abi ambiguous, several definitions: 1 in the graph, 0 outside",
            "abi proven guarded a/src/lib.rs:2",
            "abi ambiguous:2 (conflicting declarations) two_texts a/src/lib.rs:3",
            "abi ambiguous:3 (several definitions) two_bodies a/src/lib.rs:4",
        ]
    );
    // The prototype is a hop of the proven link: a change to either
    // declaration is an ABI seam at the Rust item.
    for name in [
        "c-family#file=native/api.h::guarded",
        "c-family#file=native/a.c::guarded",
    ] {
        let o = bin()
            .arg("seams")
            .arg(dir.join("g.bin"))
            .args(["--symbol", name])
            .output()
            .expect("run om-code");
        assert!(o.status.success(), "{name}");
        let out = stdout(&o);
        assert!(
            out.lines().any(|l| l.starts_with("abi a/src/lib.rs:2: ")),
            "{name}:\n{out}"
        );
    }
}

#[cfg(feature = "c-family")]
#[test]
fn a_mixed_manifest_indexes_links_and_answers_an_abi_seam() {
    let dir = scratch("mixed-on");
    let root = mixed_root(&dir);
    let o = bin()
        .arg("unit")
        .arg(root.join("native/api.h"))
        .output()
        .expect("run om-code");
    assert!(o.status.success());
    let out = stdout(&o);
    assert_eq!(line(&out, "language: "), "c_family");
    assert_eq!(line(&out, "status: "), "parsed");
    assert_eq!(line(&out, "symbols: "), "2 (enum 1, extern_fn 1)");
    assert_eq!(line(&out, "references: "), "1 (include 1)");
    assert_eq!(line(&out, "abi names: "), "1 (c_unmarked 1)");

    let o = bin()
        .arg("unit")
        .arg(root.join("native/view.mm"))
        .output()
        .expect("run om-code");
    assert!(o.status.success(), "a floor is a result, not an error");
    let out = stdout(&o);
    assert!(
        line(&out, "status: ").starts_with("file level: grammar does not cover this language"),
        "{out}"
    );
    assert_eq!(line(&out, "symbols: "), "0 ()");
    // `interface`, `X` and `end`.
    assert_eq!(line(&out, "holes: "), "1 (3 claimed references)");

    let index = |out_dir: &str| {
        let o = bin()
            .arg("index")
            .arg(&root)
            .arg("--list")
            .arg(dir.join("list.txt"))
            .arg("--out")
            .arg(dir.join(out_dir))
            .output()
            .expect("run om-code");
        assert!(
            o.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        o
    };
    let o = index("out");
    let out = stdout(&o);
    assert_eq!(
        line(&out, "c family: "),
        "3 files, 1 parsed to symbols, 2 at file level, 0 refused; 0 paths left out (--rust-only)"
    );
    assert_eq!(
        line(&out, "  .mm: "),
        "0 parsed to symbols, 1 at file level, 0 refused"
    );
    assert_eq!(
        line(&out, "  .h: "),
        "1 parsed to symbols, 0 at file level, 0 refused"
    );
    assert_eq!(line(&out, "abi names: "), "3");
    assert_eq!(o.stdout, index("out2").stdout, "two runs print the same");
    for rel in ["native/api.h", "native/view.mm", "native/bad.c"] {
        let a = std::fs::read(dir.join("out").join(format!("{rel}.facts")))
            .unwrap_or_else(|e| panic!("read facts of {rel}: {e}"));
        let b = std::fs::read(dir.join("out2").join(format!("{rel}.facts")))
            .unwrap_or_else(|e| panic!("read facts of {rel}: {e}"));
        assert_eq!(a, b, "{rel}: two runs write the same bytes");
        let facts = UnitFacts::decode(&a).unwrap_or_else(|e| panic!("decode {rel}: {e}"));
        assert_eq!(facts.encode().expect("encodes"), a);
        assert_eq!(facts.language, om_code::code_graph::Language::CFamily);
        assert_eq!(facts.file_floor().is_some(), rel != "native/api.h", "{rel}");
    }

    let graph = dir.join("g.bin");
    let link = |to: &Path| {
        let o = bin()
            .arg("link")
            .arg(&root)
            .arg("--list")
            .arg(dir.join("list.txt"))
            .arg("--out")
            .arg(to)
            .output()
            .expect("run om-code");
        assert!(
            o.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        o
    };
    let o = link(&graph);
    let out = stdout(&o);
    assert_eq!(
        line(&out, "units: "),
        "4 (1 rust in workspace members, 3 c family); 2 placed, 0 unplaced, 0 refused, 2 floored; 0 rust outside"
    );
    assert_eq!(
        line(&out, "links includes: "),
        "0 proven, 0 ambiguous, 0 unproven, 0 external, 1 unresolved, 0 by name"
    );
    assert_eq!(
        line(&out, "links abi: "),
        "1 proven, 0 ambiguous, 0 unproven, 0 external, 1 unresolved, 0 by name"
    );
    assert_eq!(line(&out, "holes floored_file: "), "2");
    assert!(
        out.lines()
            .any(|l| l == "abi unresolved:abi_no_declaration nowhere a/src/lib.rs:3"),
        "every unresolved name is listed with its site:\n{out}"
    );
    assert!(
        out.lines()
            .any(|l| l == "abi proven one_decl a/src/lib.rs:2"),
        "every name is listed with its standing:\n{out}"
    );
    let second = dir.join("g2.bin");
    assert_eq!(o.stdout, link(&second).stdout);
    assert_eq!(
        std::fs::read(&graph).expect("graph"),
        std::fs::read(&second).expect("graph"),
        "two runs write the same bytes"
    );

    let o = bin()
        .arg("seams")
        .arg(&graph)
        .args(["--symbol", "c-family#file=native/api.h::one_decl"])
        .output()
        .expect("run om-code");
    assert!(o.status.success());
    let out = stdout(&o);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(
        lines,
        vec![
            "symbol c-family#file=native/api.h::one_decl changes",
            "abi a/src/lib.rs:2: the Rust extern item one_decl is joined to it by name (the Rust signature is not compared with the C one)",
            "file native/api.h: line 2: declares one_decl; uses inside C-family function bodies are not facts",
            "seams: 0 hard, 0 soft, 0 use, 1 abi, 1 file",
        ]
    );
    let o = bin()
        .arg("seams")
        .arg(&graph)
        .args(["--enum", "c-family#file=native/api.h::color"])
        .output()
        .expect("run om-code");
    assert_eq!(o.status.code(), Some(1));
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(
        err.contains("C-family") && err.contains("native/api.h:3"),
        "{err}"
    );
    assert!(o.stdout.is_empty());
}

/// `edges` prints who names and then what is named: the statistics of packet
/// WHY-1 read the two columns as that.
#[test]
fn edges_prints_the_file_that_names_and_then_the_file_named() {
    let dir = scratch("edges");
    let root = dir.join("root");
    write(&root, "Cargo.toml", b"[workspace]\nmembers = [\"a\"]\n");
    write(&root, "a/Cargo.toml", b"[package]\nname = \"a\"\n");
    write(&root, "a/src/lib.rs", b"pub mod used;\npub mod user;\n");
    write(&root, "a/src/used.rs", b"pub fn leaf() -> u8 {\n    1\n}\n");
    write(
        &root,
        "a/src/user.rs",
        b"use crate::used::leaf;\n\npub fn twice() -> u8 {\n    leaf() + leaf()\n}\n",
    );
    let list = b"Cargo.toml\na/Cargo.toml\na/src/lib.rs\na/src/used.rs\na/src/user.rs\n";
    write(&dir, "list.txt", list);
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
    assert!(o.status.success());
    let o = bin()
        .arg("edges")
        .arg(&graph)
        .output()
        .expect("run om-code");
    assert!(o.status.success());
    let out = stdout(&o);
    let calls: Vec<&str> = out.lines().filter(|l| l.contains("\tcalls\t")).collect();
    assert_eq!(calls, ["a/src/user.rs\ta/src/used.rs\tcalls\t2"], "{out}");
}

#[cfg(unix)]
#[test]
fn a_listed_path_that_is_no_plain_file_of_the_tree_is_refused() {
    let dir = scratch("listed_link");
    let tree = dir.join("tree");
    std::fs::create_dir_all(tree.join("src")).unwrap();
    std::fs::write(dir.join("outside.rs"), "pub fn f() {}\n").unwrap();
    std::os::unix::fs::symlink(dir.join("outside.rs"), tree.join("src/lib.rs")).unwrap();
    std::fs::write(
        tree.join("Cargo.toml"),
        "[package]\nname = \"a\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let list = dir.join("list");
    std::fs::write(&list, "Cargo.toml\nsrc/lib.rs\n").unwrap();
    let (tree, list) = (tree.to_str().unwrap(), list.to_str().unwrap());
    let out = dir.join("out");
    let out = out.to_str().unwrap();
    let contract = [
        "contract",
        "issue",
        tree,
        "--list",
        list,
        "--packet",
        "P-1",
        "--touch",
        "src/lib.rs#f",
        "--out",
        out,
    ];
    let index = ["index", tree, "--list", list, "--out", out];
    let link = ["link", tree, "--list", list, "--out", out];
    for args in [&contract[..], &index[..], &link[..]] {
        let run = Command::new(env!("CARGO_BIN_EXE_om-code"))
            .args(args)
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&run.stderr);
        assert_eq!(run.status.code(), Some(1), "{args:?}: {said}");
        assert!(said.contains("is a link"), "{args:?}: {said}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}
