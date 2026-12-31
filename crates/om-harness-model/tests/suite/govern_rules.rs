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
        ("|---|---|", 1, Some("has no `|---|---|---|` line")),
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

/// A prediction is `P` and one to three digits with no leading zero; the
/// design line says something.
#[test]
fn a_prediction_id_and_the_design_line_have_their_shapes() {
    let good = block("|---|---|---|", 1);
    parse_governed_block(&good.replace("| P1 |", "| P999 |")).unwrap();
    for id in ["X1", "P", "P0", "P01", "P1000", "P1a"] {
        let said = parse_governed_block(&good.replace("| P1 |", &format!("| {id} |")));
        assert!(said.is_err(), "{id}");
    }
    let said = parse_governed_block(&good.replace("**Design.** d", "**Design.**  "));
    assert!(said.is_err_and(|e| e.contains("has no text")));
}

#[test]
fn a_review_names_each_finding_once() {
    let finding = |id: &str| format!("finding {id} minor fixed ev/f it was so\n");
    let review = |second: &str| {
        format!(
            "om-govern review v1\nreviewer r\nreviewer-model none\ndispatch-head {}\nverdict accept\nprediction P1 held ev/p1\nattempt t tried\n{}{}",
            "0".repeat(64),
            finding("F1"),
            finding(second)
        )
    };
    parse_review(&review("F2")).unwrap();
    let said = parse_review(&review("F1")).map(|_| ());
    assert!(
        said.as_ref().is_err_and(|e| e.contains("listed twice")),
        "{said:?}"
    );
}

#[test]
fn a_govern_command_that_is_not_one_is_a_usage_error() {
    let o = super::common::om_loop_args(&["govern", "nothing"]);
    assert_eq!(o.status.code(), Some(2), "{o:?}");
}
