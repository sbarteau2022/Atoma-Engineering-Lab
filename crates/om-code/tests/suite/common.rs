//! Helpers shared by the suite: the workspace root, the tracked files, and
//! the facts of a source text.
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19.

use om_code::rust_unit;
use om_harness::agent::workspace::file_key;
use om_ir::code_graph::{ParseStatus, UnitFacts};
use std::path::PathBuf;

pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("the workspace root exists")
}

/// The tracked `.rs` files of the repository, by `git ls-files`, or `None`
/// with a loud message when git cannot be run here.
pub fn tracked_rs(test: &str) -> Option<Vec<String>> {
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(root())
        .args(["ls-files", "*.rs"])
        .output();
    match out {
        Ok(o) if o.status.success() => {
            let text = String::from_utf8(o.stdout).expect("git prints UTF-8 paths here");
            Some(text.lines().map(str::to_string).collect())
        }
        Ok(o) => {
            eprintln!(
                "SKIPPED {test}: `git ls-files` failed here ({}); this test needs a git checkout",
                String::from_utf8_lossy(&o.stderr).trim()
            );
            None
        }
        Err(e) => {
            eprintln!("SKIPPED {test}: git cannot be run here ({e}); this test needs git");
            None
        }
    }
}

pub fn read(path: &str) -> Vec<u8> {
    std::fs::read(root().join(path)).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

/// The facts of `bytes` named as `path` at commit `test`.
pub fn facts_of(path: &str, bytes: &[u8]) -> UnitFacts {
    let key = file_key(path.as_bytes(), b"test", bytes);
    rust_unit(path, key, bytes).unwrap_or_else(|e| panic!("{e}"))
}

/// The facts of a source text that must parse.
pub fn parsed(src: &str) -> UnitFacts {
    let f = facts_of("t.rs", src.as_bytes());
    assert_eq!(f.status, ParseStatus::Parsed, "source must parse:\n{src}");
    f
}

/// The facts of a source text that must be refused; the line and reason.
pub fn refused(src: &[u8]) -> (u32, String) {
    let f = facts_of("t.rs", src);
    match f.status {
        ParseStatus::Refused { line, reason } => {
            (line, String::from_utf8(reason).expect("UTF-8 reason"))
        }
        ParseStatus::Parsed => panic!("source must be refused"),
    }
}

/// The text of a span of `src`.
pub fn slice(src: &str, s: om_ir::code_graph::Span) -> &str {
    &src[s.start as usize..s.end as usize]
}
