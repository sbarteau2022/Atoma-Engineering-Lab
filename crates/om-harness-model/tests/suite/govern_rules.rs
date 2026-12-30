//! The shapes a governed block and a review file are held to, each at the
//! case that decides it.
//!
//! Provenance: written in this repository (2026-12-30).

use om_harness_model::govern::{parse_governed_block, parse_review};

fn block(rule: &str, rows: usize) -> String {
    let rows: String = (1..=rows).map(|n| format!("| P{n} | a | b |\n")).collect();
    format!("**Design.** d\n**Predictions.**\n| Id | Prediction | Falsified if |\n{rule}\n{rows}")
}

#[test]
fn a_block_needs_its_rule_line_and_holds_at_most_64_rows() {
    for (rule, rows, why) in [
        ("|---|:-:|---|", 64, None),
        ("|---|---|---|", 65, Some("more than 64")),
        ("|a-b|---|---|", 1, Some("has no `|---|---|---|` line")),
        ("|:::|---|---|", 1, Some("has no `|---|---|---|` line")),
        ("|---||---|", 1, Some("has no `|---|---|---|` line")),
    ] {
        let said = parse_governed_block(&block(rule, rows)).map(|g| g.predictions.len());
        match why {
            None => assert_eq!(said, Ok(rows), "{rule}"),
            Some(why) => assert!(said.as_ref().is_err_and(|e| e.contains(why)), "{said:?}"),
        }
    }
}

#[test]
fn a_review_file_has_lf_ends_and_names_its_evidence() {
    let review = |evidence: &str| {
        format!(
            "om-govern review v1\nreviewer r\nreviewer-model none\ndispatch-head {}\nverdict accept\nprediction P1 held {evidence}\nattempt t tried\n",
            "0".repeat(64)
        )
    };
    let good = review("ev/p1");
    parse_review(&good).unwrap();
    for (text, why) in [
        (good.replace('\n', "\r\n"), "LF line endings"),
        (good.trim_end().to_string(), "LF line endings"),
        (review("/etc/x"), "not a relative path"),
        (review("../x"), "not a relative path"),
        (review(""), "not a relative path"),
    ] {
        let said = parse_review(&text).map(|_| ());
        assert!(
            said.as_ref().is_err_and(|e| e.contains(why)),
            "{why}: {said:?}"
        );
    }
}
