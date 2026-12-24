//! Hole check against a copy of §8.6 and against fixtures.
//! `crates/om-ir/src/error.rs` and `ONE_MIND.md` are only read.
//!
//! Provenance: written in this repository (packet P7-04, ONE_MIND.md §8.4.3).

use om_freeze::{check_holes, hole_rows};
use std::fs;
use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn read_doc() -> String {
    fs::read_to_string(repo_root().join("ONE_MIND.md")).unwrap()
}

fn without_row(doc: &str, id: &str) -> String {
    let prefix = format!("| {id} |");
    let mut out = String::new();
    let mut removed = false;
    for line in doc.split_inclusive('\n') {
        if !removed && line.starts_with(&prefix) {
            removed = true;
            continue;
        }
        out.push_str(line);
    }
    assert!(removed, "row {id} was not in the copy");
    out
}

fn fixture(holes: &[(&str, &str)]) -> String {
    let mut doc = String::from(
        "### 8.6 Hole registry\n\n\
         | Hole | Specified in | What is missing | Filled by |\n\
         |---|---|---|---|\n",
    );
    for (code, section) in holes {
        doc.push_str(&format!(
            "| {code} | §{section}, §9 | see H-DECOY-01 in this cell | later |\n"
        ));
    }
    doc.push_str("\n## 9. Results ledger\n\n| H-DECOY-01 | not a row of §8.6 |\n");
    doc
}

#[test]
fn passes_when_the_rows_equal_the_hole_ids() {
    let holes = hole_rows();
    let doc = fixture(&holes);
    check_holes(&doc, &holes).unwrap();
}

#[test]
fn fails_when_a_row_is_removed_from_a_copy_of_section_8_6() {
    let doc = read_doc();
    if let Err(before) = check_holes(&doc, &hole_rows()) {
        assert!(
            !before.contains("H-ENGINE-01"),
            "the unedited copy already mismatches H-ENGINE-01: {before}"
        );
    }
    let copy = without_row(&doc, "H-ENGINE-01");
    let err = check_holes(&copy, &hole_rows()).unwrap_err();
    assert!(err.contains("H-ENGINE-01"), "{err}");
    assert!(err.contains("in om_ir::HoleId but not in §8.6"), "{err}");
    let again = read_doc();
    assert_eq!(again, doc);
}

#[test]
fn fails_when_a_variant_is_added() {
    let holes = hole_rows();
    let doc = fixture(&holes);
    check_holes(&doc, &holes).unwrap();
    let mut added = holes.clone();
    added.push(("H-ADDED-01", "3.4"));
    let err = check_holes(&doc, &added).unwrap_err();
    assert!(err.contains("H-ADDED-01"), "{err}");
    assert!(err.contains("in om_ir::HoleId but not in §8.6"), "{err}");
    assert!(
        err.contains("in §8.6 but not in om_ir::HoleId: (none)"),
        "{err}"
    );
}

#[test]
fn fails_when_a_hole_names_another_section_than_its_row() {
    let mut holes = hole_rows();
    let doc = fixture(&holes);
    holes[1].1 = "9";
    let err = check_holes(&doc, &holes).unwrap_err();
    assert!(err.contains("H-TOKENIZER-01"), "{err}");
    assert!(err.contains("§9 in om_ir::HoleId"), "{err}");
}

#[test]
fn refuses_an_unreadable_row_in_section_8_6() {
    let holes = hole_rows();
    let valid = fixture(&holes);
    check_holes(&valid, &holes).unwrap();

    let bad_rows = [
        "| H-BAD | §3.4 | missing numeric suffix | later |\n",
        "| H-01 | §3.4 | no name | later |\n",
        "| H-KERNEL-PIN | §3.4 | two words, no numeric suffix | later |\n",
        "| H-KERNEL--01 | §3.4 | an empty word | later |\n",
        "| H-KERNEL-PIN-01-02 | §3.4 | a number inside the name | later |\n",
        "| `H-EXTRA-01` | §3.4 | backticks around id | later |\n",
        "| | §3.4 | empty first cell | later |\n",
        "| H-EXTRA-01 | §3.4 | missing closing pipe\n",
        "  | bogus | §3.4 | indented bad row | later |\n",
        "|---|---|---|---|\n",
        "\n| H-EXTRA-01 | §3.4 | row after blank line | later |\n",
    ];

    let marker = "\n## 9. Results ledger";
    for bad in bad_rows {
        let doc = valid.replacen(marker, &format!("{bad}{marker}"), 1);
        let err = check_holes(&doc, &holes).unwrap_err();
        assert!(
            err.contains("§8.6"),
            "expected refusal naming §8.6 for row {bad:?}, got: {err}"
        );
    }
}
