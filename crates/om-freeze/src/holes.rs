//! G-HOLE: the hole ids in `om_ir::HoleId` equal the rows of ONE_MIND.md §8.6.
//!
//! Provenance: written in this repository (packet P7-04, ONE_MIND.md §8.4.3).
//! The hole checker of packet P0-04 was never built, so this is its first
//! implementation. No source file is carried.
//!
//! Only the first cell of the §8.6 table counts. Later cells name other ids
//! in prose, and a heading after §8.6 closes the section.

use om_ir::HoleId;
use std::collections::BTreeSet;

/// Registry codes, in `HoleId::ALL` order.
pub fn hole_codes() -> Vec<&'static str> {
    HoleId::ALL.iter().map(|id| id.code()).collect()
}

/// Fail unless `codes` and the §8.6 rows are the same set.
pub fn check_holes(doc: &str, codes: &[&str]) -> Result<(), String> {
    let rows = table_ids(section_8_6(doc)?)?;
    let mut have = BTreeSet::new();
    for code in codes {
        if !have.insert((*code).to_string()) {
            return Err(format!("repeated hole id {code}"));
        }
    }
    let only_code: BTreeSet<_> = have.difference(&rows).cloned().collect();
    let only_rows: BTreeSet<_> = rows.difference(&have).cloned().collect();
    if only_code.is_empty() && only_rows.is_empty() {
        return Ok(());
    }
    Err(format!(
        "check holes: om_ir::HoleId and the rows of §8.6 differ\n\
         in om_ir::HoleId but not in §8.6: {}\n\
         in §8.6 but not in om_ir::HoleId: {}",
        list(&only_code),
        list(&only_rows),
    ))
}

fn list(items: &BTreeSet<String>) -> String {
    if items.is_empty() {
        "(none)".to_string()
    } else {
        items
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(", ")
    }
}

fn section_8_6(doc: &str) -> Result<&str, String> {
    let mut start = None;
    let mut pos = 0;
    for line in doc.split_inclusive('\n') {
        if let Some(at) = start {
            if line.starts_with("## ") || line.starts_with("### ") {
                return Ok(&doc[at..pos]);
            }
        } else if line.trim_start().starts_with("### 8.6") {
            start = Some(pos);
        }
        pos += line.len();
    }
    match start {
        Some(at) => Ok(&doc[at..]),
        None => Err("ONE_MIND.md has no §8.6 heading".into()),
    }
}

fn table_ids(section: &str) -> Result<BTreeSet<String>, String> {
    let mut rows = BTreeSet::new();
    let mut in_table = false;
    for line in section.lines() {
        if !in_table {
            if first_cell(line) == Some("Hole") {
                in_table = true;
            }
            continue;
        }
        if !line.starts_with('|') {
            break;
        }
        let Some(cell) = first_cell(line) else {
            continue;
        };
        if !is_hole_id(cell) {
            continue;
        }
        if !rows.insert(cell.to_string()) {
            return Err(format!("§8.6 lists {cell} on more than one row"));
        }
    }
    if !in_table {
        return Err("§8.6 has no hole table".into());
    }
    Ok(rows)
}

fn first_cell(line: &str) -> Option<&str> {
    let rest = line.trim().strip_prefix('|')?;
    let cell = rest.split('|').next()?.trim();
    if cell.is_empty() {
        None
    } else {
        Some(cell)
    }
}

/// `H-ENGINE-01`: `H`, an uppercase name, a numeric suffix.
fn is_hole_id(cell: &str) -> bool {
    let mut parts = cell.split('-');
    let Some(h) = parts.next() else {
        return false;
    };
    let Some(name) = parts.next() else {
        return false;
    };
    let Some(num) = parts.next() else {
        return false;
    };
    parts.next().is_none()
        && h == "H"
        && !name.is_empty()
        && name.bytes().all(|b| b.is_ascii_uppercase())
        && !num.is_empty()
        && num.bytes().all(|b| b.is_ascii_digit())
}
