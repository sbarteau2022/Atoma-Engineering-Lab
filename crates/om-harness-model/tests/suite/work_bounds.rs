//! What a work plan holds to where a step tries to slip past it: a file
//! rewritten so it looks untouched, a workspace written to from a check, and
//! outputs of unequal length in one report.
//!
//! Provenance: written in this repository (2026-12-30).

use super::work_run::*;
use om_harness::jail::Jail;
use om_harness_model::shell::also;
use om_harness_model::work_run::MAX_REPORT;

/// A file in scope is read whatever its length and time say, so a rewrite
/// that keeps both is carried over.
#[test]
fn a_rewrite_that_keeps_length_and_time_is_still_a_change() {
    let mut b = Bench::new("work-same-look");
    let rewrite = "cp -p n.txt \"$TMPDIR/was\" && printf 'ONE\\ntwo\\n' > n.txt && \
                   touch -r \"$TMPDIR/was\" n.txt";
    let steps = vec![change(rewrite), check("grep -q ONE n.txt", &[])];
    let (passed, report) = b.call(one(&["n.txt"], steps));
    assert!(passed, "{report}");
    assert_eq!(b.text("n.txt"), "ONE\ntwo\n");
}

/// A check that reaches the workspace itself, after every copy is made, ends
/// the run and carries nothing over.
#[test]
fn a_workspace_written_to_by_a_check_ends_the_run() {
    let mut b = Bench::with("work-check-under", |c| {
        let grants: Jail = c.grants.clone();
        c.grants = also(grants, vec![], vec![c.out.join("work/docs")]).unwrap()
    });
    let steps = vec![
        edit("n.txt", "one", "1"),
        check(
            "grep -qx 1 n.txt && echo changed > $OUT/work/docs/a.md",
            &[],
        ),
    ];
    let e = b.call_within(60_000, &one(&["n.txt"], steps)).unwrap_err();
    assert!(e.contains("docs/a.md"), "{e}");
    assert_eq!(b.text("n.txt"), "one\ntwo\n");
}

/// A short output leaves its room to the long ones and no more, so the report
/// stays under its bound.
#[test]
fn outputs_of_unequal_length_share_the_report_s_room() {
    let mut b = Bench::new("work-share");
    let (passed, report) = b.call(plan(
        "parallel",
        &[],
        vec![
            vec![read("seq 1 800")],
            vec![read("seq 1 20000")],
            vec![read("seq 1 30000")],
        ],
    ));
    assert!(passed, "{report}");
    assert!(report.len() <= MAX_REPORT, "{}", report.len());
    assert!(report.len() > MAX_REPORT - 1000, "{}", report.len());
}
