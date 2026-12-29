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
    let doc = crate::files::read_text(&doc_path)?;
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
        // `MEASURED`, alone or with a note in brackets.
        let measured = row.label == "MEASURED"
            || row.label.starts_with("MEASURED (") && row.label.ends_with(')');
        if !measured {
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

/// Parse §9's ledger table, as [`crate::doc::parse_ledger_table`] reads it.
/// The columns of the ledger are, in order:
/// `Row | Date | Claim | Label | Tier | Commit | Evidence | Reproduce`.
/// Every row has an id `R-###` and the header's cells, or the ledger is
/// refused.
pub fn extract_ledger(doc: &str) -> Result<Vec<LedgerRow>, String> {
    let (header, table) = crate::doc::parse_ledger_table(doc)?;
    let mut rows: Vec<LedgerRow> = Vec::new();
    for (line, cells) in table {
        let id = cells[0].trim_matches('`');
        if cells.len() != header.len() || cells.len() < 5 || !is_row_id(id) {
            return Err(format!(
                "ONE_MIND.md:{line}: §9 ledger row cannot be read (an id `R-###` and {} cells)",
                header.len()
            ));
        }
        rows.push(LedgerRow {
            id: id.to_string(),
            label: cells[3].clone(),
            tier: tier_prefix(&cells[4]),
            line,
        });
    }
    if rows.is_empty() {
        return Err("§9 holds no ledger rows".into());
    }
    Ok(rows)
}

/// Parse §9.1's claims table, `Claim | Row | Tier`. Every row but the header
/// is a claim, whether or not its second cell is a `R-###` id; one that is not
/// is later reported as [`Finding::RowMissing`]. A row without three cells is
/// refused, and so is a document with no §9.1.
pub fn extract_claims(doc: &str) -> Result<Vec<Claim>, String> {
    let section = crate::files::section(doc, "### 9.1")?
        .ok_or("§9.1 (`### 9.1 `) not found, so no claim can be checked")?;
    let mut claims: Vec<Claim> = Vec::new();
    for (line, cells) in crate::files::table(&section, "§9.1 claims")? {
        let [text, row_id, tier] = cells[..] else {
            return Err(format!(
                "ONE_MIND.md:{line}: §9.1 claim row cannot be read (3 cells, got {})",
                cells.len()
            ));
        };
        // The header row is the only row allowed to name no ledger row.
        if text == "Claim" && row_id == "Row" {
            continue;
        }
        claims.push(Claim {
            text: text.to_string(),
            row_id: row_id.to_string(),
            tier: tier_prefix(tier),
            line,
        });
    }
    Ok(claims)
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
    fn a_row_id_a_tier_and_a_label_are_read_exactly() {
        for id in ["R-01", "R-001", "R-1234"] {
            assert!(is_row_id(id), "{id}");
        }
        for id in ["R-1", "R-", "X-001", "R-00a"] {
            assert!(!is_row_id(id), "{id}");
        }
        for cell in ["T-M1", "T-M1 (M1)", "T-M1(M1)", "T-M1, two"] {
            assert_eq!(tier_prefix(cell), "T-M1", "{cell}");
        }
        let found = |label: &str, claim: &str| {
            let doc = format!(
                "## 9. L\n| Row | Date | Claim | Label | Tier |\n|---|---|---|---|---|\n\
                 | R-001 | d | c | {label} | T |\n### 9.1 C\n| Claim | Row | Tier |\n|---|---|---|\n{claim}\n"
            );
            check_claims_from_doc(&doc).unwrap().len()
        };
        assert_eq!(found("MEASURED", "| x | R-001 | T |"), 0);
        assert_eq!(found("MEASURED (a)", "| x | R-001 | T |"), 0);
        assert_eq!(found("MEASURED (a", "| x | R-001 | T |"), 1);
        assert_eq!(found("MEASURED a)", "| x | R-001 | T |"), 1);
        assert_eq!(found("MEASURED", "| Claim | R-002 | T |"), 1);
        assert_eq!(found("MEASURED", "| x | Row | T |"), 1);
    }

    #[test]
    fn a_ledger_row_needs_an_id_and_the_headers_cells() {
        let ledger = |header: &str, row: &str| {
            let rule = "|---".repeat(header.matches('|').count() - 1);
            extract_ledger(&format!("## 9. L\n{header}\n{rule}|\n{row}\n"))
        };
        let five = "| Row | Date | Claim | Label | Tier |";
        let six = "| Row | Date | Claim | Label | Tier | Commit |";
        assert_eq!(ledger(five, "| R-001 | d | c | l | t |").unwrap().len(), 1);
        assert!(ledger(six, "| R-001 | d | c | l | t |").is_err());
        assert!(ledger(five, "| R-001 | d | c | l | t | x |").is_err());
        assert!(ledger(five, "| x | d | c | l | t |").is_err());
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
