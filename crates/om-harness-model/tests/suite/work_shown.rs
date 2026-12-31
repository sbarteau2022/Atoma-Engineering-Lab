//! What a work plan's report and its folder show: how often a text was
//! found, which outputs a later call may read, long outputs of long
//! characters, when a check is run again alone, and the size a kit's draft
//! adds to a copy.
//!
//! Provenance: written in this repository (2026-12-30).

use super::work_run::*;
use om_harness_model::work_run::MAX_REPORT;
use std::fs;

#[test]
fn an_edit_that_finds_its_text_often_says_how_often_and_names_the_first() {
    let mut b = Bench::new("work-often");
    fs::write(b.out.join("work/n.txt"), "one\n".repeat(25)).unwrap();
    let (passed, report) = b.call(put_one("one"));
    assert!(!passed);
    let said = "`find` occurs 25 times in n.txt, on lines 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 \
                and more; it must be there exactly once";
    assert!(report.contains(said), "{report}");

    fs::write(b.out.join("work/n.txt"), "one\n".repeat(2)).unwrap();
    let (_, report) = b.call(put_one("one"));
    assert!(report.contains("on lines 1, 2; it must"), "{report}");
}

/// An edit and the check that decides it.
fn put_one(find: &str) -> serde_json::Value {
    one(
        &["n.txt"],
        vec![edit("n.txt", find, "1"), check("grep -qx 1 n.txt", &[])],
    )
}

/// A step that printed nothing leaves no output file, and a later call reads
/// the outputs of the calls before it.
#[test]
fn outputs_are_kept_where_there_are_any_and_read_by_later_calls() {
    let mut b = Bench::new("work-outputs");
    let (passed, report) = b.call(put_one("one"));
    assert!(passed, "{report}");
    assert!(!b.out.join("plan/1/0.0.out").exists(), "{report}");
    let (passed, report) = b.call(one(&[], vec![read("echo earlier")]));
    assert!(passed, "{report}");
    let (passed, report) = b.call(one(&[], vec![read("cat ../plan/2/0.0.out")]));
    assert!(passed, "{report}");
    assert!(report.contains("\nearlier\n"), "{report}");
    // Not only the step outputs that are named as its own are.
    let (passed, report) = b.call(one(&[], vec![read("cat ../plan/2/events.txt")]));
    assert!(passed, "{report}");
}

/// Outputs too long for the report are cut in the middle, between two
/// characters, wherever the cut would fall.
#[test]
fn long_outputs_of_long_characters_are_cut_between_characters() {
    let mut b = Bench::new("work-cut");
    for lead in ["", "a", "aa", "aaa"] {
        let script = format!("printf '{lead}'; for i in $(seq 9000); do printf '\u{1f600}'; done");
        let (passed, report) = b.call(one(&[], vec![read(&script)]));
        assert!(passed, "{report}");
        assert!(report.len() <= MAX_REPORT, "{}", report.len());
    }
}

/// No check is run again alone where nothing else ran beside it.
#[test]
fn a_check_that_ran_alone_is_not_run_again() {
    let again = |b: &Bench, call: usize| {
        let events = fs::read_to_string(b.out.join(format!("plan/{call}/events.txt"))).unwrap();
        events.contains("run again alone")
    };
    let mut b = Bench::new("work-alone");
    // One solution that is said to run beside others, and fails its check.
    let steps = vec![change("echo 7 > n.txt"), check("grep 8 n.txt", &[])];
    let (passed, _) = b.call(plan("parallel", &["n.txt"], vec![steps]));
    assert!(!passed);
    assert!(!again(&b, 1));
    // One at a time, with two lists of checks, both failing on the workspace
    // as it was.
    let solutions = ["1", "2"]
        .map(|n| {
            let grep = format!("grep {n} n.txt");
            vec![change(&format!("echo {n} > n.txt")), check(&grep, &[])]
        })
        .to_vec();
    let (passed, report) = b.call(plan("one_at_a_time", &["n.txt"], solutions));
    assert!(passed, "{report}");
    assert!(!again(&b, 2));
    // Side by side with one list of checks and nothing that changes.
    let solutions = ["1", "2"]
        .map(|n| vec![edit("n.txt", "two", n), check("grep -q '[0-9]' n.txt", &[])])
        .to_vec();
    b.call(plan("parallel", &["n.txt"], solutions));
    assert!(!again(&b, 3));
}

/// A run with a kit copies the kit's draft beside the workspace: the two
/// sizes are added.
#[test]
fn a_kit_s_draft_adds_its_size_to_the_workspace_s() {
    let mut b = Bench::with("work-draft", |c| {
        // The draft is the run folder's, beside the workspace.
        for kept in ["kit", "kit-draft"] {
            fs::create_dir(c.out.join(kept)).unwrap();
        }
        fs::write(c.out.join("kit-draft/part"), "d".repeat(100_000)).unwrap();
        fs::write(c.out.join("work/big"), "w".repeat(100_000)).unwrap();
        c.kit = true;
    });
    let (passed, report) = b.call(put_one("one"));
    assert!(!report.contains("copies of the workspace"), "{report}");
    assert!(passed, "{report}");
}

/// The checks of one list run in one copy, on the untouched workspace too:
/// the second finds what the first left there.
#[test]
fn the_checks_of_one_list_share_their_copy_on_the_untouched_workspace() {
    let mut b = Bench::new("work-shared-copy");
    let steps = vec![
        change("echo 8 > n.txt"),
        check("touch mark", &[]),
        check("test -e mark", &[]),
    ];
    let (passed, report) = b.call(plan("one_at_a_time", &["n.txt"], vec![steps]));
    assert!(!passed, "{report}");
    assert_eq!(b.text("n.txt"), "one\ntwo\n");
}
