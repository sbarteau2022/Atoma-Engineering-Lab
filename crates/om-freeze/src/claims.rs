//! `check claims`: gate G-CLAIM (packet R-1, ONE_MIND.md §8.4.7 wave 7).
//!
//! Every sentence an abstract, release note or the project website may
//! say is a row in the claims table of §9.1 and names the row of §9 that
//! supplies its number, with the machine tier §9 records. This checker
//! fails when a claim names a row id that does not exist in §9, a row
//! whose label does not begin `MEASURED`, or a tier that differs from
//! the one §9 records.
//!
//! Provenance: §9 is the ledger; §9.1 is the claims table; §5.1 names
//! the gate (G-CLAIM). The checker parses the two tables mechanically
//! and reports one finding per failed sentence. Nothing is deleted,
//! reworded, or added here: a sentence with no row is removed by the
//! packet that wrote it, not by this scan.

use std::fs;
use std::path::Path;

/// A row of §9's ledger.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LedgerRow {
    /// `R-###`, zero-padded as written.
    pub id: String,
    /// `MEASURED`, `MEASURED (baseline)`, `INHERITED`, …
    pub label: String,
    /// The `T-X` prefix of the row's tier cell (`T-M1`, `T-CPU`, …).
    pub tier: String,
    /// 1-based line in `ONE_MIND.md`.
    pub line: usize,
}

/// A row of §9.1's claims table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claim {
    /// The sentence the abstract, release note or website may say.
    pub text: String,
    /// The `R-###` id of the §9 row that supplies the number.
    pub row_id: String,
    /// The tier the claim records, as a `T-X` prefix.
    pub tier: String,
    /// 1-based line in `ONE_MIND.md`.
    pub line: usize,
}

/// A reason the gate fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Finding {
    /// The claim names a row id that is not in §9.
    RowMissing { claim: Claim },
    /// The claim names a row whose label does not begin `MEASURED`.
    RowNotMeasured { claim: Claim, label: String },
    /// The claim's tier differs from the §9 row's tier.
    TierMismatch { claim: Claim, row_tier: String },
}

impl std::fmt::Display for Finding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Finding::RowMissing { claim } => write!(
                f,
                "line {}: claim names {} which is not in §9",
                claim.line, claim.row_id
            ),
            Finding::RowNotMeasured { claim, label } => write!(
                f,
                "line {}: claim names {} whose label is `{label}`, not `MEASURED`",
                claim.line, claim.row_id
            ),
            Finding::TierMismatch { claim, row_tier } => write!(
                f,
                "line {}: claim names {} with tier `{}`, §9 records `{row_tier}`",
                claim.line, claim.row_id, claim.tier
            ),
        }
    }
}

/// Run `check claims` on `ONE_MIND.md` under `root`.
pub fn check_claims(root: &Path) -> Result<Vec<Finding>, String> {
    let doc_path = root.join("ONE_MIND.md");
    let doc = fs::read_to_string(&doc_path).map_err(|e| format!("{}: {e}", doc_path.display()))?;
    check_claims_from_doc(&doc)
}

/// Run `check claims` on the document text itself (exposed for tests).
pub fn check_claims_from_doc(doc: &str) -> Result<Vec<Finding>, String> {
    let ledger = extract_ledger(doc)?;
    let claims = extract_claims(doc)?;

    let mut findings: Vec<Finding> = Vec::new();
    for claim in claims {
        let Some(row) = ledger.iter().find(|r| r.id == claim.row_id) else {
            findings.push(Finding::RowMissing { claim });
            continue;
        };
        if !row.label.starts_with("MEASURED") {
            findings.push(Finding::RowNotMeasured {
                claim,
                label: row.label.clone(),
            });
            continue;
        }
        if claim.tier != row.tier {
            findings.push(Finding::TierMismatch {
                claim,
                row_tier: row.tier.clone(),
            });
            continue;
        }
    }
    Ok(findings)
}

/// Parse §9's ledger table.
///
/// The ledger is the first contiguous table after the `## 9.` header, before
/// the next `## ` header, so the claims table of §9.1 is not read as ledger.
/// Every row is a markdown table line whose first `|`-cell
/// (trimmed) is `R-###`. The columns of the ledger are, in order:
/// `Row | Date | Claim | Label | Tier | Commit | Evidence | Reproduce`.
pub fn extract_ledger(doc: &str) -> Result<Vec<LedgerRow>, String> {
    let (section, start_line) = extract_section_body(doc, "## 9. ", 9)?;
    let mut rows: Vec<LedgerRow> = Vec::new();
    // Only the first contiguous table of §9 is the ledger (same bound as
    // G-DOC-3 in doc.rs); §9.1's claims table must never be read as ledger.
    let ledger_lines = section
        .lines()
        .enumerate()
        .skip_while(|(_, l)| !l.starts_with('|'))
        .take_while(|(_, l)| l.starts_with('|'));
    for (idx, raw) in ledger_lines {
        let line_no = start_line + idx;
        let cells = parse_table_row(raw);
        if cells.len() < 5 {
            continue;
        }
        let id = cells[0].trim();
        if !is_row_id(id) {
            continue;
        }
        let label = cells[3].trim().to_string();
        let tier = tier_prefix(cells[4].trim());
        rows.push(LedgerRow {
            id: id.to_string(),
            label,
            tier,
            line: line_no,
        });
    }
    if rows.is_empty() {
        return Err("§9 holds no ledger rows".into());
    }
    Ok(rows)
}

/// Parse §9.1's claims table.
///
/// The table lives between the `### 9.1` header and the first `###`/`##`
/// that follows. The three columns are `Claim | Row | Tier`. Every table line
/// with three cells or more, but the header and the separator, is a claim,
/// whether or not its second cell is a `R-###` id; one that is not is later
/// reported as [`Finding::RowMissing`]. A document with no §9.1 has no claims.
pub fn extract_claims(doc: &str) -> Result<Vec<Claim>, String> {
    let (section, start_line) = match extract_subsection_body(doc, "### 9.1 ") {
        Ok(v) => v,
        // No §9.1 means no claims yet: not a scan failure.
        Err(_) => return Ok(Vec::new()),
    };
    let mut claims: Vec<Claim> = Vec::new();
    for (idx, raw) in section.lines().enumerate() {
        let line_no = start_line + idx;
        let cells = parse_table_row(raw);
        if cells.len() < 3 {
            continue;
        }
        let row_id = cells[1].trim();
        // The header row is the only row allowed to name no ledger row. Any
        // other row whose Row cell is not `R-###` is a claim that cites
        // nothing: it is kept, and the ledger lookup reports it as
        // RowMissing, so it fails loud instead of being skipped.
        if cells[0].trim() == "Claim" && row_id == "Row" {
            continue;
        }
        let text = cells[0].trim().to_string();
        let tier = tier_prefix(cells[2].trim());
        claims.push(Claim {
            text,
            row_id: row_id.to_string(),
            tier,
            line: line_no,
        });
    }
    Ok(claims)
}

/// Return the body of a top-level section `## N. …` by matching its header
/// prefix. `number` is only used for error text.
fn extract_section_body<'a>(
    doc: &'a str,
    header_prefix: &str,
    number: u32,
) -> Result<(&'a str, usize), String> {
    let start = doc
        .find(header_prefix)
        .ok_or_else(|| format!("§{number} header not found"))?;
    let tail = &doc[start..];
    let after_hdr_rel = tail.find('\n').unwrap_or(tail.len());
    let after_hdr = &tail[after_hdr_rel..];
    // End at the next top-level `## ` header (not `### `).
    let end_rel =
        find_next_toplevel_header(after_hdr).ok_or_else(|| format!("§{number} end not found"))?;
    let body = &after_hdr[..end_rel];
    // `body` starts at the header line's newline, so its first line (index
    // 0) is the header's own line, empty.
    let start_line = line_of_offset(doc, start);
    Ok((body, start_line))
}

fn extract_subsection_body<'a>(
    doc: &'a str,
    header_prefix: &str,
) -> Result<(&'a str, usize), String> {
    let start = doc
        .find(header_prefix)
        .ok_or_else(|| format!("subsection `{header_prefix}` not found"))?;
    let tail = &doc[start..];
    let after_hdr_rel = tail.find('\n').unwrap_or(tail.len());
    let after_hdr = &tail[after_hdr_rel..];
    // End at the next `##` or `###` header.
    let end_rel = find_next_subsection_header(after_hdr).unwrap_or(after_hdr.len());
    let body = &after_hdr[..end_rel];
    // As above: line 0 of `body` is the header's own line.
    let start_line = line_of_offset(doc, start);
    Ok((body, start_line))
}

/// Find the next `## ` (exactly two hashes + space) at the start of a line.
fn find_next_toplevel_header(text: &str) -> Option<usize> {
    let mut idx = 0;
    while idx < text.len() {
        let rel = text[idx..].find("\n## ")?;
        let candidate = idx + rel + 1;
        // Reject `### ` and lower.
        let bytes = text.as_bytes();
        if candidate + 3 <= bytes.len() && bytes[candidate + 3] != b'#' {
            return Some(candidate);
        }
        idx = candidate + 1;
    }
    None
}

/// Find the next `##` or `###` header at the start of a line (either ends a
/// subsection).
fn find_next_subsection_header(text: &str) -> Option<usize> {
    // The nearer of the two; `or_else` would skip a `###` that comes before
    // a later `##`.
    match (text.find("\n## "), text.find("\n### ")) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

fn line_of_offset(doc: &str, offset: usize) -> usize {
    let mut line = 1;
    for &b in &doc.as_bytes()[..offset.min(doc.len())] {
        if b == b'\n' {
            line += 1;
        }
    }
    line
}

/// Split a markdown table row on `|`, returning the inner cells. Returns an
/// empty vec for non-table lines.
fn parse_table_row(raw: &str) -> Vec<String> {
    let trimmed = raw.trim_start();
    if !trimmed.starts_with('|') {
        return Vec::new();
    }
    // A header separator row (`| --- | --- |`) is not a data row.
    let body = &trimmed[1..];
    if body.split('|').all(|c| {
        c.chars()
            .all(|ch| ch == '-' || ch.is_whitespace() || ch == ':')
    }) {
        return Vec::new();
    }
    let mut cells: Vec<String> = Vec::new();
    for cell in body.split('|') {
        cells.push(cell.to_string());
    }
    // Drop a trailing empty cell when the line ends with `|`.
    if cells.last().is_some_and(|c| c.trim().is_empty()) {
        cells.pop();
    }
    cells
}

fn is_row_id(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() < 4 {
        return false;
    }
    if &bytes[..2] != b"R-" {
        return false;
    }
    bytes[2..].iter().all(|b| b.is_ascii_digit())
}

/// Return the `T-X` tier prefix of a cell. `T-M1 (Apple M1, 8 GB)` becomes
/// `T-M1`.
fn tier_prefix(cell: &str) -> String {
    for (idx, ch) in cell.char_indices() {
        if ch.is_whitespace() || ch == '(' || ch == ',' {
            return cell[..idx].to_string();
        }
    }
    cell.to_string()
}

/// The facts sheet of R-4 (packet EDGE-8, ONE_MIND.md §8.4.7 wave 7): one
/// page of what is measured, each sentence a claim of §9.1 that G-CLAIM
/// passes, with the ledger row, its tier and the SHA-256 of the row's line,
/// so a change to a cited row changes the page. `commit` is the commit the
/// document was read at (40 or 64 lowercase hex digits; `scripts/release/
/// facts.sh` passes it from a clean tree). Refuses, naming every finding,
/// when G-CLAIM does not pass: nothing that fails the gate reaches the page.
pub fn facts_sheet(doc: &str, commit: &str) -> Result<String, String> {
    let hex = |c: u8| c.is_ascii_digit() || (b'a'..=b'f').contains(&c);
    if !matches!(commit.len(), 40 | 64) || !commit.bytes().all(hex) {
        return Err(format!(
            "facts: the commit must be 40 or 64 lowercase hex digits, and {commit:?} was given"
        ));
    }
    let findings = check_claims_from_doc(doc)?;
    if !findings.is_empty() {
        let list: Vec<String> = findings.iter().map(|f| format!("  {f}")).collect();
        return Err(format!(
            "facts: G-CLAIM does not pass, so no sheet is written:\n{}",
            list.join("\n")
        ));
    }
    let ledger = extract_ledger(doc)?;
    let claims = extract_claims(doc)?;
    let lines: Vec<&str> = doc.lines().collect();
    let mut out = format!(
        "# Atoma: what is measured\n\n\
         Generated by `om-freeze facts` from ONE_MIND.md at commit `{commit}`. Each sentence \
         below is a row of §9.1 that `om-freeze check claims` passes: it names a MEASURED row \
         of the §9 ledger, with the machine tier the ledger records, and the SHA-256 of that \
         row as it stands. The site copies this page and adds nothing measured of its own \
         (R-4). No release archive is built yet (R-3), so the page carries no download hash.\n\n"
    );
    if claims.is_empty() {
        out.push_str(
            "No sentence has passed G-CLAIM yet: §9.1's claims table is empty, so there is \
             nothing measured to say.\n",
        );
        return Ok(out);
    }
    out.push_str("| Claim | Ledger row | Tier | Row SHA-256 |\n|---|---|---|---|\n");
    for c in &claims {
        let row = ledger
            .iter()
            .find(|r| r.id == c.row_id)
            .expect("check_claims passed, so every claim names a row");
        let text = lines.get(row.line - 1).copied().unwrap_or_default();
        out.push_str(&format!(
            "| {} | {} | {} | {} |\n",
            c.text,
            c.row_id,
            c.tier,
            crate::freeze::sha256_hex(text.as_bytes())
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_table_row_splits_cells() {
        let cells = parse_table_row("| a | b | c |");
        assert_eq!(cells, vec![" a ", " b ", " c "]);
    }

    #[test]
    fn parse_table_row_skips_separator_lines() {
        assert!(parse_table_row("| --- | --- | --- |").is_empty());
        assert!(parse_table_row("plain text").is_empty());
    }

    #[test]
    fn is_row_id_matches_the_r_prefix() {
        assert!(is_row_id("R-001"));
        assert!(is_row_id("R-021"));
        assert!(is_row_id("R-999"));
        assert!(!is_row_id("R-A"));
        assert!(!is_row_id("S-001"));
        assert!(!is_row_id("R1"));
    }

    #[test]
    fn tier_prefix_strips_the_parens_tail() {
        assert_eq!(tier_prefix("T-M1 (Apple M1, 8 GB)"), "T-M1");
        assert_eq!(tier_prefix("T-M1"), "T-M1");
        assert_eq!(tier_prefix("T-CPU (cloud, Linux x86_64)"), "T-CPU");
    }
}
