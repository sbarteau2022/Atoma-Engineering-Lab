//! Integration tests for `check prov syn` (packets H-3 and K-6, gates G-PROV
//! and G-SYN).
//!
//! Provenance: written in this repository (packets H-3 and K-6). The
//! forbidden words are assembled from pieces below: this file is scanned by
//! the checker it tests and only the checker's own word list file may hold
//! the words as written.

use om_freeze::prov::{
    check_prov_syn, check_prov_syn_with, read_forbidden_words, Finding as ProvFinding,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const W0: &str = concat!("syn", "thetic");
const W1: &str = concat!("mo", "ck");
const W2: &str = concat!("st", "ub");
const W3: &str = concat!("scaf", "fold");
const W4: &str = concat!("fa", "ke");

const WORDS: &[&str] = &[W0, W1, W2, W3, W4];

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
            "om-freeze-h3-{prefix}-{}-{nanos}-{n}",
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

fn write_file(root: &Path, rel: &str, body: &str) {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, body).unwrap();
}

fn scan(root: &Path) -> Vec<ProvFinding> {
    check_prov_syn_with(root, &["crates", "native", "scripts"], WORDS).unwrap()
}

fn missing(findings: &[ProvFinding], rel: &str) -> bool {
    findings
        .iter()
        .any(|f| matches!(f, ProvFinding::MissingProvenance { file } if file == Path::new(rel)))
}

fn word_in(findings: &[ProvFinding], rel: &str, word: &str) -> bool {
    findings.iter().any(|f| {
        matches!(f, ProvFinding::ForbiddenWord { file, word: w, .. }
            if file == Path::new(rel) && w == word)
    })
}

fn text_of(findings: &[ProvFinding]) -> String {
    findings
        .iter()
        .map(|f| f.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

const RS_OK: &str =
    "//! A well-behaved file.\n//!\n//! Provenance: ours.\n\npub fn f() -> u32 { 1 }\n";
const RS_NO_PROV: &str = "//! A file that forgot its citation.\n\npub fn g() -> u32 { 2 }\n";

#[test]
fn a_clean_tree_passes_in_every_source_kind() {
    let scratch = Scratch::new("clean");
    let r = scratch.root();
    write_file(r, "crates/c/src/lib.rs", RS_OK);
    write_file(r, "crates/c/tests/it.rs", RS_OK);
    write_file(
        r,
        "native/rt/a.cpp",
        "// Provenance: ours.\nint a() { return 1; }\n",
    );
    write_file(r, "native/rt/a.h", "/* Provenance: ours. */\nint a();\n");
    write_file(r, "native/rt/a.mm", "// Provenance: ours.\n");
    write_file(r, "native/rt/a.metal", "// Provenance: ours.\n");
    write_file(r, "scripts/a.sh", "#!/bin/sh\n# Provenance: ours.\ntrue\n");
    write_file(
        r,
        "scripts/a.py",
        "#!/usr/bin/env python3\n\"\"\"Doc.\n\nProvenance: ours.\n\"\"\"\nimport os\n",
    );
    let findings = scan(r);
    assert!(findings.is_empty(), "{}", text_of(&findings));
}

fn capitalised(word: &str) -> String {
    let mut c = word.to_string();
    c[..1].make_ascii_uppercase();
    c
}

#[test]
fn a_planted_struct_with_a_forbidden_word_in_its_name_fails_by_file_line_and_identifier() {
    let scratch = Scratch::new("ident");
    let ident = format!("{}Engine", capitalised(W1));
    let body = format!("//! Provenance: ours.\n\npub struct {ident};\n");
    write_file(scratch.root(), "crates/c/src/lib.rs", &body);
    let findings = scan(scratch.root());
    assert!(
        word_in(&findings, "crates/c/src/lib.rs", W1),
        "{findings:?}"
    );
    let text = text_of(&findings);
    assert!(text.contains("crates/c/src/lib.rs:3:"), "{text}");
    assert!(text.contains(&ident), "{text}");
}

#[test]
fn a_word_is_matched_as_part_of_an_identifier() {
    let scratch = Scratch::new("parts");
    let body = format!(
        "//! Provenance: ours.\n\npub fn f() {{\n    let {W4}_clock = 1;\n    let _ = {W2}_();\n    let _ = My{W3}Thing;\n    let _ = {W0}_tokenizer();\n}}\n"
    );
    write_file(scratch.root(), "crates/c/src/lib.rs", &body);
    let findings = scan(scratch.root());
    for w in [W4, W2, W3, W0] {
        assert!(
            word_in(&findings, "crates/c/src/lib.rs", w),
            "{w}: {findings:?}"
        );
    }
}

#[test]
fn a_forbidden_word_inside_a_cfg_test_module_is_flagged() {
    let scratch = Scratch::new("cfg-test");
    let body = format!(
        "//! Provenance: ours.\n\npub fn h() -> u32 {{ 4 }}\n\n#[cfg(test)]\nmod tests {{\n    #[test]\n    fn {W1}_executor_answers() {{\n        assert_eq!(super::h(), 4);\n    }}\n}}\n"
    );
    write_file(scratch.root(), "crates/c/src/lib.rs", &body);
    let findings = scan(scratch.root());
    assert!(
        word_in(&findings, "crates/c/src/lib.rs", W1),
        "{findings:?}"
    );
}

#[test]
fn a_tests_file_is_scanned_for_provenance_and_for_words() {
    let scratch = Scratch::new("tests-dir");
    let body = format!("//! No citation.\n\npub struct {W2}_Engine;\n");
    write_file(scratch.root(), "crates/c/tests/it.rs", &body);
    let findings = scan(scratch.root());
    assert!(missing(&findings, "crates/c/tests/it.rs"), "{findings:?}");
    assert!(
        word_in(&findings, "crates/c/tests/it.rs", W2),
        "{findings:?}"
    );
}

#[test]
fn every_source_kind_without_a_provenance_line_fails_by_name() {
    let scratch = Scratch::new("kinds");
    let r = scratch.root();
    let files = [
        ("native/rt/x.cpp", "int x() { return 1; }\n"),
        ("native/rt/x.cc", "int x() { return 1; }\n"),
        ("native/rt/x.h", "int x();\n"),
        ("native/rt/x.hpp", "int x();\n"),
        ("native/rt/x.mm", "int x();\n"),
        ("native/rt/x.metal", "kernel void x() {}\n"),
        ("scripts/x.sh", "#!/bin/sh\ntrue\n"),
        ("scripts/x.py", "import os\n"),
        ("crates/c/src/x.rs", RS_NO_PROV),
    ];
    for (rel, body) in files {
        write_file(r, rel, body);
    }
    let findings = scan(r);
    for (rel, _) in files {
        assert!(missing(&findings, rel), "{rel}: {findings:?}");
    }
    assert_eq!(findings.len(), files.len(), "{}", text_of(&findings));
}

#[test]
fn a_cpp_file_with_no_provenance_line_fails_and_names_the_rule() {
    let scratch = Scratch::new("cpp");
    write_file(
        scratch.root(),
        "native/rt/engine.cpp",
        "int engine() { return 0; }\n",
    );
    let findings = scan(scratch.root());
    let text = text_of(&findings);
    assert_eq!(findings.len(), 1, "{text}");
    assert!(
        text.contains("native/rt/engine.cpp") && text.contains("Provenance"),
        "{text}"
    );
}

#[test]
fn a_provenance_line_after_the_first_code_line_does_not_count() {
    let scratch = Scratch::new("late");
    write_file(
        scratch.root(),
        "scripts/late.sh",
        "#!/bin/sh\ntrue\n# Provenance: too late\n",
    );
    write_file(
        scratch.root(),
        "native/rt/late.cpp",
        "int a();\n// Provenance: too late\n",
    );
    let findings = scan(scratch.root());
    assert!(missing(&findings, "scripts/late.sh"), "{findings:?}");
    assert!(missing(&findings, "native/rt/late.cpp"), "{findings:?}");
}

#[test]
fn a_forbidden_word_is_found_in_cpp_sh_and_py_code() {
    let scratch = Scratch::new("other-kinds");
    let r = scratch.root();
    write_file(
        r,
        "native/rt/e.cpp",
        &format!("// Provenance: ours.\nstruct {W1}Engine {{}};\n"),
    );
    write_file(
        r,
        "scripts/e.sh",
        &format!("#!/bin/sh\n# Provenance: ours.\n{W2}_run() {{ true; }}\n"),
    );
    write_file(
        r,
        "scripts/e.py",
        &format!("# Provenance: ours.\ndef {W4}_clock():\n    return 0\n"),
    );
    let findings = scan(r);
    assert!(word_in(&findings, "native/rt/e.cpp", W1), "{findings:?}");
    assert!(word_in(&findings, "scripts/e.sh", W2), "{findings:?}");
    assert!(word_in(&findings, "scripts/e.py", W4), "{findings:?}");
}

#[test]
fn a_word_in_a_comment_or_a_docstring_is_not_code() {
    let scratch = Scratch::new("comments");
    let r = scratch.root();
    write_file(
        r,
        "crates/c/src/lib.rs",
        &format!("//! Provenance: no {W1} here.\n\n/// A {W2} is refused.\npub fn f() {{}} // not a {W4}\n/* {W3}\n   more {W0} */\n"),
    );
    write_file(
        r,
        "scripts/c.py",
        &format!("\"\"\"Provenance: ours, no {W1}.\n\"\"\"\nx = 1  # a {W2}\n"),
    );
    let findings = scan(r);
    assert!(findings.is_empty(), "{}", text_of(&findings));
}

#[test]
fn the_checkers_own_word_list_file_is_the_only_one_allowed_to_hold_the_words() {
    let scratch = Scratch::new("allow");
    let r = scratch.root();
    let body = format!("//! Provenance: the word list.\n\nconst X: &str = \"{W1}\";\n");
    write_file(r, "crates/om-freeze/src/prov.rs", &body);
    write_file(r, "crates/om-freeze/src/other.rs", &body);
    let findings = scan(r);
    assert!(
        !word_in(&findings, "crates/om-freeze/src/prov.rs", W1),
        "{findings:?}"
    );
    assert!(
        word_in(&findings, "crates/om-freeze/src/other.rs", W1),
        "{findings:?}"
    );
}

#[test]
fn target_and_dot_git_directories_are_not_source() {
    let scratch = Scratch::new("skip");
    let r = scratch.root();
    write_file(r, "crates/c/target/debug/build.rs", RS_NO_PROV);
    write_file(r, "crates/c/.git/hook.sh", "true\n");
    let findings = scan(r);
    assert!(findings.is_empty(), "{}", text_of(&findings));
}

#[test]
fn the_word_list_is_read_from_a_constructed_document() {
    let doc = format!(
        "### 0.4 What it means\n\n1. No {W2}s, {W1}s or {W4} executors.\n\n## 5. Gates\n\n\
         | G-SYN | No feature, module or test named or tagged {W0}, {W1}, {W2} or {W3} in a shipped path; oracles are registered | T-M1 |\n"
    );
    let words = read_forbidden_words(&doc).expect("G-SYN row present");
    assert_eq!(words, WORDS, "{words:?}");
}

/// One constructed tree with a violation of each rule in each of the three
/// roots: the scan finds all of them and nothing in the sound files.
#[test]
fn a_constructed_tree_reports_exactly_its_planted_violations() {
    let scratch = Scratch::new("planted");
    let r = scratch.root();
    write_file(r, "crates/c/src/lib.rs", RS_OK);
    write_file(r, "crates/c/tests/it.rs", RS_NO_PROV);
    write_file(
        r,
        "native/rt/a.cpp",
        &format!(
            "// Provenance: ours.\nstruct {}Engine {{}};\n",
            capitalised(W1)
        ),
    );
    write_file(r, "native/rt/b.h", "int b();\n");
    write_file(r, "scripts/a.sh", "#!/bin/sh\n# Provenance: ours.\ntrue\n");
    write_file(r, "scripts/b.py", "import os\n");
    let findings = scan(r);
    assert!(
        missing(&findings, "crates/c/tests/it.rs"),
        "{}",
        text_of(&findings)
    );
    assert!(
        missing(&findings, "native/rt/b.h"),
        "{}",
        text_of(&findings)
    );
    assert!(missing(&findings, "scripts/b.py"), "{}", text_of(&findings));
    assert!(
        word_in(&findings, "native/rt/a.cpp", W1),
        "{}",
        text_of(&findings)
    );
    assert_eq!(findings.len(), 4, "{}", text_of(&findings));
}

/// The live checker runs on the live tree and reports in the right form. It
/// asserts nothing about which files are open.
#[test]
fn the_live_checker_runs_and_every_finding_names_its_gate() {
    let root = workspace_root();
    let findings = check_prov_syn(&root).expect("scan");
    for f in &findings {
        let t = f.to_string();
        assert!(t.contains("(G-PROV") || t.contains("(G-SYN"), "{t}");
    }
}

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
