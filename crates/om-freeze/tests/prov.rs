//! Integration tests for `check prov syn` (packet H-3, gates G-PROV and G-SYN).

use om_freeze::prov::{
    check_prov_syn, check_prov_syn_with, read_forbidden_words, Finding as ProvFinding,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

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

fn write_file(path: &Path, body: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, body).unwrap();
}

const CLEAN_RS_WITH_PROVENANCE: &str = "\
//! A well-behaved file.
//!
//! Provenance: ours.

pub fn f() -> u32 { 1 }
";

const CLEAN_RS_WITHOUT_PROVENANCE: &str = "\
//! A tiny file that forgot its citation.

pub fn g() -> u32 { 2 }
";

const CLEAN_RS_WITH_FORBIDDEN_WORD: &str = "\
//! Uses a forbidden word in the shipped path.
//!
//! Provenance: ours.

pub struct Mock;

pub fn h() -> u32 { 3 }
";

const RS_WITH_FORBIDDEN_IN_TEST_MODULE: &str = "\
//! Provenance: ours.

pub fn h() -> u32 { 4 }

#[cfg(test)]
mod tests {
    #[test]
    fn mock_is_allowed_here() {
        assert_eq!(super::h(), 4);
        let _mock = 1;
    }
}
";

const WORDS: &[&str] = &["synthetic", "mock", "stub", "scaffold"];

#[test]
fn a_clean_tree_passes() {
    let scratch = Scratch::new("clean");
    write_file(
        &scratch.root().join("crates/mock_crate/src/lib.rs"),
        CLEAN_RS_WITH_PROVENANCE,
    );
    let findings = check_prov_syn_with(scratch.root(), &["crates"], WORDS).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn a_planted_file_without_provenance_fails_by_name() {
    let scratch = Scratch::new("no-prov");
    let planted = scratch.root().join("crates/mock_crate/src/lib.rs");
    write_file(&planted, CLEAN_RS_WITHOUT_PROVENANCE);
    let findings = check_prov_syn_with(scratch.root(), &["crates"], WORDS).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, ProvFinding::MissingProvenance { file } if file == &planted)),
        "{findings:?}"
    );
}

#[test]
fn a_planted_forbidden_word_outside_tests_fails_by_name() {
    let scratch = Scratch::new("word-outside-test");
    let planted = scratch.root().join("crates/mock_crate/src/lib.rs");
    write_file(&planted, CLEAN_RS_WITH_FORBIDDEN_WORD);
    let findings = check_prov_syn_with(scratch.root(), &["crates"], WORDS).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, ProvFinding::ForbiddenWord { file, word, .. } if file == &planted && word == "mock")),
        "{findings:?}"
    );
}

#[test]
fn a_forbidden_word_inside_a_cfg_test_module_is_ignored() {
    let scratch = Scratch::new("word-in-test-mod");
    let planted = scratch.root().join("crates/mock_crate/src/with_tests.rs");
    write_file(&planted, RS_WITH_FORBIDDEN_IN_TEST_MODULE);
    let findings = check_prov_syn_with(scratch.root(), &["crates"], WORDS).unwrap();
    for f in &findings {
        if let ProvFinding::ForbiddenWord { file, .. } = f {
            assert_ne!(file, &planted, "a #[cfg(test)] hit must not be flagged");
        }
    }
}

#[test]
fn a_file_under_a_tests_directory_is_not_scanned_for_syn_or_prov() {
    let scratch = Scratch::new("tests-dir");
    let test_file = scratch
        .root()
        .join("crates/mock_crate/tests/integration.rs");
    write_file(&test_file, CLEAN_RS_WITH_FORBIDDEN_WORD);
    let findings = check_prov_syn_with(scratch.root(), &["crates"], WORDS).unwrap();
    assert!(
        findings.is_empty(),
        "tests/ files must be skipped: {findings:?}"
    );
}

#[test]
fn the_word_list_is_read_from_the_g_syn_row() {
    let doc = fs::read_to_string(workspace_root().join("ONE_MIND.md")).unwrap();
    let words = read_forbidden_words(&doc).expect("G-SYN row present");
    assert!(words.contains(&"synthetic".to_string()));
    assert!(words.contains(&"mock".to_string()));
    assert!(words.contains(&"stub".to_string()));
    assert!(words.contains(&"scaffold".to_string()));
    // Guard: the row has no other forbidden words today.
    assert_eq!(
        words.len(),
        4,
        "G-SYN row's word count changed; update the checker: {words:?}"
    );
}

#[test]
fn check_prov_syn_runs_on_the_real_workspace_without_error() {
    // Packet H-3: "If main breaks a rule today, the packet reports the list
    // and fixes nothing outside om-freeze." The real workspace has several
    // files that have no Provenance line today; this test asserts the
    // scanner completes and produces a list, without asserting the list
    // is empty.
    let root = workspace_root();
    let findings = check_prov_syn(&root).expect("scan");
    let _ = findings; // may be empty or non-empty; shape only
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
