//! Integration tests for `check claims` (packet R-1, gate G-CLAIM).
//!
//! Provenance: written in this repository with `crates/om-freeze/src/claims.rs`
//! (packet R-1, §8.4.7 wave 7). No source.

use om_freeze::claims::{
    check_claims, check_claims_from_doc, extract_claims, extract_ledger, Finding as ClaimsFinding,
};
use std::fs;
use std::path::PathBuf;

const CLEAN_DOC: &str = "\
# ONE MIND

## 9. Results ledger

Append only. Only **MEASURED** rows count as results of this system.

| Row | Date | Claim | Label | Tier | Commit | Evidence | Reproduce |
|---|---|---|---|---|---|---|---|
| R-001 | 2026-12-12 | A real claim | MEASURED | T-CPU (cloud) | `aaa` | ev/r-001 | run.sh |
| R-002 | 2026-12-13 | A baseline | MEASURED (baseline) | T-M1 (Apple) | `bbb` | ev/r-002 | run.sh |
| R-003 | 2026-12-13 | A reading from elsewhere | INHERITED | T-M1 | `ccc` | ev/r-003 | - |

### 9.1 Claims table (packet R-1, 2026-12-15)

Preamble.

| Claim | Row | Tier |
|---|---|---|
| We measured a real claim on the cloud. | R-001 | T-CPU |

## 10. What we learned

Nothing here.
";

#[test]
fn a_clean_claims_table_passes() {
    let findings = check_claims_from_doc(CLEAN_DOC).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn a_claim_citing_a_missing_row_fails_by_name() {
    let doc = CLEAN_DOC.replace("R-001 | T-CPU", "R-404 | T-CPU");
    let findings = check_claims_from_doc(&doc).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, ClaimsFinding::RowMissing { claim } if claim.row_id == "R-404")),
        "{findings:?}"
    );
}

#[test]
fn a_claim_citing_an_inherited_row_fails_by_name() {
    // Change the clean claim to point at R-003 (INHERITED) with the right tier.
    let doc = CLEAN_DOC.replace("R-001 | T-CPU", "R-003 | T-M1");
    let findings = check_claims_from_doc(&doc).unwrap();
    assert!(
        findings.iter().any(|f| matches!(
            f,
            ClaimsFinding::RowNotMeasured { claim, label }
                if claim.row_id == "R-003" && label == "INHERITED"
        )),
        "{findings:?}"
    );
}

#[test]
fn a_claim_with_the_wrong_tier_fails_by_name() {
    // R-001 is `T-CPU` in the ledger; claim it as T-M1.
    let doc = CLEAN_DOC.replace("R-001 | T-CPU", "R-001 | T-M1");
    let findings = check_claims_from_doc(&doc).unwrap();
    assert!(
        findings.iter().any(|f| matches!(
            f,
            ClaimsFinding::TierMismatch { claim, row_tier }
                if claim.row_id == "R-001" && row_tier == "T-CPU" && claim.tier == "T-M1"
        )),
        "{findings:?}"
    );
}

#[test]
fn a_measured_baseline_row_is_citable() {
    // Point the clean claim at R-002 (MEASURED (baseline)) with the right tier.
    let doc = CLEAN_DOC.replace("R-001 | T-CPU", "R-002 | T-M1");
    let findings = check_claims_from_doc(&doc).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn an_empty_claims_table_passes() {
    // Replace the one data row with the header separator only.
    let doc = CLEAN_DOC.replace(
        "| We measured a real claim on the cloud. | R-001 | T-CPU |\n",
        "",
    );
    let findings = check_claims_from_doc(&doc).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn no_section_9_1_is_not_an_error() {
    // Remove the claims subsection entirely.
    let doc = CLEAN_DOC.split("### 9.1 ").next().unwrap().to_string()
        + "\n## 10. What we learned\n\nNothing here.\n";
    let findings = check_claims_from_doc(&doc).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn extract_ledger_reads_the_three_rows() {
    let rows = extract_ledger(CLEAN_DOC).unwrap();
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].id, "R-001");
    assert_eq!(rows[0].label, "MEASURED");
    assert_eq!(rows[0].tier, "T-CPU");
    assert_eq!(rows[1].label, "MEASURED (baseline)");
    assert_eq!(rows[2].label, "INHERITED");
}

#[test]
fn extract_claims_reads_the_single_row() {
    let claims = extract_claims(CLEAN_DOC).unwrap();
    assert_eq!(claims.len(), 1);
    assert_eq!(claims[0].row_id, "R-001");
    assert_eq!(claims[0].tier, "T-CPU");
}

/// Packet R-1 audit: a claim row whose Row cell is not a ledger id cites
/// nothing. It must fail by name, not be skipped as if it were not a row.
#[test]
fn a_claim_citing_no_row_id_fails_by_name() {
    for bad in ["", "R1", "see R-001", "TBD"] {
        let doc = CLEAN_DOC.replace("| R-001 | T-CPU |", &format!("| {bad} | T-CPU |"));
        let findings = check_claims_from_doc(&doc).unwrap();
        assert!(
            findings
                .iter()
                .any(|f| matches!(f, ClaimsFinding::RowMissing { claim } if claim.row_id == bad)),
            "Row cell `{bad}`: {findings:?}"
        );
    }
}

/// Packet R-1 audit: a `### 9.2` after the claims table ends it, even when a
/// `## 10.` follows further down. Rows under §9.2 are not claims.
#[test]
fn a_later_subsection_ends_the_claims_table() {
    let doc = CLEAN_DOC.replace(
        "\n## 10. What we learned",
        "\n### 9.2 Notes\n\n| Note | Row | Tier |\n|---|---|---|\n| not a claim | R-404 | T-CPU |\n\n## 10. What we learned",
    );
    let claims = extract_claims(&doc).unwrap();
    assert_eq!(claims.len(), 1, "{claims:?}");
    assert!(check_claims_from_doc(&doc).unwrap().is_empty());
}

/// Packet R-1 audit: the ledger is only the first table of §9; a claims row
/// whose text is itself an id is never read as a ledger row.
#[test]
fn the_claims_table_is_never_read_as_ledger() {
    let doc = CLEAN_DOC.replace(
        "| We measured a real claim on the cloud. | R-001 | T-CPU |",
        "| R-009 | R-001 | T-CPU | x | y |",
    );
    let rows = extract_ledger(&doc).unwrap();
    assert_eq!(rows.len(), 3, "{rows:?}");
}

#[test]
fn check_claims_on_the_real_workspace_passes_today() {
    let root = workspace_root();
    let findings = check_claims(&root).unwrap();
    assert!(
        findings.is_empty(),
        "main must pass check claims today; got:\n{}",
        findings
            .iter()
            .map(|f| format!("  {f}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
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
