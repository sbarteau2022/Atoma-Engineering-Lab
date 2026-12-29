//! G-HOLE: the hole ids in `om_ir::HoleId` equal the rows of ONE_MIND.md §8.6.
//!
//! Provenance: written in this repository (packet P7-04, ONE_MIND.md §8.4.3).
//! The hole checker of packet P0-04 was never built, so this is its first
//! implementation. No source file is carried.
//!
//! The first cell of a §8.6 row is the id and the second names the section that
//! specifies it, first; `HoleId::section` must be that one. Later cells name
//! other ids in prose, and a heading after §8.6 closes the section.

use crate::files::{cells, is_separator};
use om_ir::HoleId;
use std::collections::{BTreeMap, BTreeSet};

/// Code and section of every registered hole, in `HoleId::ALL` order.
pub fn hole_rows() -> Vec<(&'static str, &'static str)> {
    HoleId::ALL
        .iter()
        .map(|id| (id.code(), id.section()))
        .collect()
}

/// Fail unless `holes` (code, section) and the §8.6 rows are the same set and
/// each hole's section is the first its row names.
pub fn check_holes(doc: &str, holes: &[(&str, &str)]) -> Result<(), String> {
    let table = table_rows(&section_8_6(doc)?)?;
    let rows: BTreeSet<_> = table.keys().cloned().collect();
    let mut have = BTreeSet::new();
    for (code, _) in holes {
        if !have.insert((*code).to_string()) {
            return Err(format!("repeated hole id {code}"));
        }
    }
    let only_code: BTreeSet<_> = have.difference(&rows).cloned().collect();
    let only_rows: BTreeSet<_> = rows.difference(&have).cloned().collect();
    if only_code.is_empty() && only_rows.is_empty() {
        for (code, section) in holes {
            let named = table[*code].split(',').next().unwrap_or_default();
            if named != format!("§{section}") {
                return Err(format!(
                    "check holes: {code} is specified in §{section} in om_ir::HoleId and in {named} in §8.6"
                ));
            }
        }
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

fn section_8_6(doc: &str) -> Result<String, String> {
    let lines = crate::files::section(doc, "### 8.6")?;
    let lines = lines.ok_or("ONE_MIND.md has no §8.6 heading")?;
    crate::files::table(&lines, "§8.6")?;
    Ok(crate::files::text_of(&lines))
}

fn table_rows(section: &str) -> Result<BTreeMap<String, String>, String> {
    let mut rows = BTreeMap::new();
    let mut header_cols = None;
    let mut saw_separator = false;
    let mut table_ended = false;
    for (idx, raw_line) in section.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim();
        let Some(cols) = header_cols else {
            if let Some(cells) = cells(line) {
                if cells.first().copied() == Some("Hole") {
                    header_cols = Some(cells.len());
                }
            }
            continue;
        };
        if !line.starts_with('|') {
            table_ended = true;
            continue;
        }
        if table_ended {
            return Err(format!(
                "§8.6 row {line_no} cannot be read (row after table ended): {line}"
            ));
        }
        let cells = cells(line).ok_or_else(|| {
            format!("§8.6 row {line_no} cannot be read (missing closing '|'): {line}")
        })?;
        if cells.len() != cols {
            return Err(format!(
                "§8.6 row {line_no} cannot be read (expected {cols} columns, got {}): {line}",
                cells.len()
            ));
        }
        if !saw_separator && is_separator(&cells) {
            saw_separator = true;
            continue;
        }
        if is_separator(&cells) {
            return Err(format!(
                "§8.6 row {line_no} cannot be read (unexpected separator row): {line}"
            ));
        }
        let cell = cells[0];
        if cell.is_empty() {
            return Err(format!(
                "§8.6 row {line_no} cannot be read (empty hole id): {line}"
            ));
        }
        if !is_hole_id(cell) {
            return Err(format!(
                "§8.6 row {line_no} cannot be read (invalid hole id {cell:?}): {line}"
            ));
        }
        let specified_in = cells.get(1).copied().unwrap_or_default();
        if rows
            .insert(cell.to_string(), specified_in.to_string())
            .is_some()
        {
            return Err(format!("§8.6 lists {cell} on more than one row"));
        }
    }
    if header_cols.is_none() {
        return Err("§8.6 has no hole table".into());
    }
    if !saw_separator {
        return Err("§8.6 hole table has no separator row".into());
    }
    Ok(rows)
}

/// `H-ENGINE-01`, `H-KERNEL-PIN-01`: `H`, one or more uppercase words, a
/// numeric suffix.
fn is_hole_id(cell: &str) -> bool {
    let parts: Vec<&str> = cell.split('-').collect();
    let [h, words @ .., num] = parts.as_slice() else {
        return false;
    };
    *h == "H"
        && !words.is_empty()
        && words
            .iter()
            .all(|w| !w.is_empty() && w.bytes().all(|b| b.is_ascii_uppercase()))
        && !num.is_empty()
        && num.bytes().all(|b| b.is_ascii_digit())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hole_id_is_h_words_and_a_number() {
        for id in ["H-A-1", "H-KERNEL-PIN-01"] {
            assert!(is_hole_id(id), "{id}");
        }
        for id in ["H-1", "X-A-1", "H--1", "H-a-1", "H-A-", "H-A-1a", "H-A"] {
            assert!(!is_hole_id(id), "{id}");
        }
    }

    #[test]
    fn a_bad_row_is_named_by_its_line() {
        let e = table_rows("| Hole | In |\n|---|---|\n| x | y |\n").unwrap_err();
        assert!(e.contains("row 3 "), "{e}");
    }
}
