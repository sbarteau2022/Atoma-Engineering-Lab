//! The byte counts `code seams` prints: for definitions that do not start a
//! file and two that touch, for the sites alone beside their symbols, and
//! for a name two blocks of one file share.
//!
//! Provenance: written in this repository (2026-12-30).

use super::code4_symbols::{code_args, repo};
use super::common::*;

fn seams(root: &std::path::Path, more: &[&str]) -> String {
    let mut args = code_args("seams", root);
    args.extend_from_slice(more);
    ok_stdout(&om_loop_args(&args))
}

#[test]
fn a_change_is_counted_from_its_own_bytes() {
    let dir = TempDir::new("code-cost");
    let root = repo(&dir, "repo");
    let lib = "pub mod kind;\npub mod soft;\npub mod two;\npub mod user;\n";
    write(&root, "k/src/lib.rs", lib);
    write(&root, "k/src/two.rs", "pub fn one() {}pub fn two() {}\n");
    let said = seams(
        &root,
        &["--symbol-pins", "k/src/two.rs::one", "k/src/two.rs::two"],
    );
    assert!(said.contains("definitions: 30 bytes\n"), "{said}");
    assert!(said.contains("pin k/src/two.rs: "), "{said}");
    let said = seams(&root, &["k/src/kind.rs::Kind"]);
    for line in [
        "the sites alone: 168 bytes in 2 files of 300 bytes: 56.0%\n",
        "their enclosing symbols: 254 bytes in 2 files of 300 bytes: 84.6%\n",
    ] {
        assert!(said.contains(line), "{line:?} not in {said}");
    }
    // A second block of the same name: a site in it counts that block.
    let mut kind = std::fs::read_to_string(root.join("k/src/kind.rs")).unwrap();
    kind.push_str("\nimpl Kind {\n    pub fn also(&self) {}\n}\n");
    write(&root, "k/src/kind.rs", &kind);
    let said = seams(&root, &["k/src/kind.rs::Kind"]);
    let line = "417 bytes in 3 files of 464 bytes: 89.8%\n";
    assert!(said.contains(line), "{said}");
}
