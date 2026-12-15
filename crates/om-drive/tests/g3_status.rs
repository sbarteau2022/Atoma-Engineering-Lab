//! Packet G-3 item (d), the whole-run consult test of Off against Shadow,
//! has no test in this crate: it is blocked on `H-KERNEL-01` (no run reaches
//! the consult with `Registry::shipped()`). ONE_MIND.md must say so in the G-3
//! row, and must not hide the statement inside a frozen preregistration block.
//!
//! Provenance: written in this repository (first added in commit e11889a,
//! 2026-12-15, "ONE_MIND.md: state in the G-3 row that item (d) is open,
//! blocked on H-KERNEL-01, carried by S-5").

use std::fs;
use std::path::PathBuf;

fn doc() -> String {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ONE_MIND.md");
    fs::read_to_string(root).unwrap()
}

#[test]
fn the_g3_row_says_item_d_is_open_blocked_on_h_kernel_01_and_carried_by_s_5() {
    let text = doc();
    let rows: Vec<&str> = text.lines().filter(|l| l.starts_with("| G-3 |")).collect();
    assert_eq!(rows.len(), 1, "expected one G-3 row, found {}", rows.len());
    let row = rows[0];
    let at = row
        .find("Status: item (d)")
        .expect("no status sentence for item (d)");
    let sentence = &row[at..];
    let sentence = &sentence[..sentence.find(". ").map_or(sentence.len(), |i| i + 1)];
    assert!(sentence.contains("open"), "{sentence}");
    assert!(sentence.contains("`H-KERNEL-01`"), "{sentence}");
    assert!(sentence.contains("packet S-5"), "{sentence}");
    assert!(sentence.contains("registry rows"), "{sentence}");
    // The sentence belongs to item (d), before item (e).
    assert!(at > row.find("(d) One test").unwrap() && at < row.find("(e) State").unwrap());
}

#[test]
fn the_g3_row_is_outside_every_preregistration_block() {
    let text = doc();
    let mut inside: Option<String> = None;
    for line in text.lines() {
        if let Some(id) = line
            .strip_prefix("<!-- PREREG:")
            .and_then(|r| r.strip_suffix(":BEGIN -->"))
        {
            inside = Some(id.to_string());
        } else if line.starts_with("<!-- PREREG:") && line.ends_with(":END -->") {
            inside = None;
        } else if line.starts_with("| G-3 |") {
            assert_eq!(inside, None, "the G-3 row is inside a PREREG block");
        }
    }
    assert_eq!(inside, None, "a PREREG block is never closed");
}
