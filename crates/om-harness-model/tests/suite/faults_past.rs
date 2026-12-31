//! Planted faults in `past_runs.rs` that no test caught: the command and the
//! prices, by hand arithmetic where the number is small.
//!
//! Provenance: written in this repository (2026-12-30).

use super::common::*;
use om_harness::agent::LoopOption;
use om_harness::ir::harness_loop::LoopOutcome;
use om_harness::sha256;
use om_harness_model::past_runs::{
    past_run, PastRun, PastRuns, PastTurn, ResetCost, Rule, MAX_PAST_RUNS_BYTES,
};
use std::fs;
use std::path::Path;

fn turn(prompt: u32) -> PastTurn {
    PastTurn {
        prompt,
        completion: 0,
        again: 0,
    }
}

/// `n` runs of `prompts` with `trigger`, accepted.
fn runs(rule: Rule, from: u8, n: u8, trigger: Option<u64>, prompts: &[u32]) -> PastRuns {
    PastRuns {
        rule,
        cached_price_permille: 1000,
        runs: (from..from + n)
            .map(|i| PastRun {
                head: sha256(&[i]),
                trigger,
                accepted: true,
                turns: prompts.iter().map(|p| turn(*p)).collect(),
            })
            .collect(),
    }
}

/// A lean reset waits until the context has grown to twice what the last one
/// dropped.
#[test]
fn a_lean_reset_waits_for_twice_what_the_last_one_dropped() {
    let lean = ResetCost {
        report: 0,
        files: 0,
        output: 0,
        lean: true,
    };
    let past = runs(Rule::Paper, 0, 1, None, &[100, 2000, 2100, 4500, 4600]);
    assert_eq!(past.price(1000, lean).unwrap(), 7400);
}

const MEASURED: &str = "\
kept: runs=4 accepted=4 turns=28
early: runs=4 accepted=4 turns=16
an accepted kept run: cost=11000 on_paper=9680 resets_on_paper_millionths=1000000
an accepted early run: cost=5300 on_paper=6240 resets_on_paper_millionths=2000000
trigger_permille=300 tokens=3000 cost=11000 on_paper=9680
trigger_permille=281 tokens=2810 cost=11000 on_paper=9680
trigger_permille=262 tokens=2620 cost=11000 on_paper=9680
trigger_permille=243 tokens=2430 cost=11000 on_paper=9680
trigger_permille=224 tokens=2240 cost=11000 on_paper=9680
trigger_permille=205 tokens=2050 cost=8020 on_paper=6700
trigger_permille=186 tokens=1860 cost=8020 on_paper=6700
trigger_permille=167 tokens=1670 cost=8020 on_paper=6700
trigger_permille=147 tokens=1470 cost=8020 on_paper=6700
trigger_permille=128 tokens=1280 cost=8020 on_paper=6700
trigger_permille=109 tokens=1090 cost=5301 on_paper=6240
trigger_permille=90 tokens=900 cost=5300 on_paper=6240
trigger_permille=71 tokens=710 cost=5301 on_paper=6240
trigger_permille=52 tokens=520 cost=5301 on_paper=6240
trigger_permille=33 tokens=330 cost=5301 on_paper=6240
trigger_permille=13 tokens=130 cost=5301 on_paper=5060
check: cached_price_permille=1000 report=10 files=10 chosen_permille=90
";

/// Each side of a measured file, and each line said of it.
#[test]
fn a_measured_check_says_both_sides_and_every_price() {
    let dir = TempDir::new("measured-check");
    let file = dir.path().join("past");
    let long = [100, 1000, 2000, 3100, 600, 1600, 2600];
    let mut all = runs(Rule::Measured, 0, 4, None, &long);
    all.runs
        .extend(runs(Rule::Measured, 10, 4, Some(900), &[100, 2000, 600, 2600]).runs);
    fs::write(&file, all.encode()).unwrap();
    let mut args = vec!["past-runs", "--check", file.to_str().unwrap()];
    for (flag, value) in [
        ("--window", "10000"),
        ("--trigger-permille", "300"),
        ("--budget-permille", "1"),
        ("--file-budget-permille", "1"),
        ("--max-output-tokens", "100"),
    ] {
        args.extend([flag, value]);
    }
    let said = ok_stdout(&om_loop_args(&args));
    assert_eq!(said, MEASURED, "{said}");
}

/// The paper's check replays each run under the choice of those before it,
/// and takes the first of equal prices.
#[test]
fn a_paper_check_takes_the_first_of_equal_prices_and_the_cheapest() {
    let dir = TempDir::new("paper-check");
    let file = dir.path().join("past");
    let mut said = Vec::new();
    for prompts in [&[100u32, 101, 102][..], &[100, 2000, 3000, 4000]] {
        fs::write(&file, runs(Rule::Paper, 0, 6, None, prompts).encode()).unwrap();
        let mut args = vec!["past-runs", "--check", file.to_str().unwrap()];
        for (flag, value) in [
            ("--window", "10000"),
            ("--trigger-permille", "500"),
            ("--budget-permille", "1"),
            ("--max-output-tokens", "100"),
            ("--cached-price-permille", "1000"),
        ] {
            args.extend([flag, value]);
        }
        said.push(ok_stdout(&om_loop_args(&args)));
    }
    let lines = |i: usize| said[i].lines().map(str::trim).collect::<Vec<_>>();
    // All equal: the plan's, the first.
    assert_eq!(
        lines(0)[0],
        "run=4 chosen_permille=500 cost=303 plans_cost=303",
        "{}",
        said[0]
    );
    assert_eq!(
        lines(1)[0],
        "run=4 chosen_permille=12 cost=1650 plans_cost=9100",
        "{}",
        said[1]
    );
    assert!(
        said[1]
            .ends_with("runs=2 cost_permille_of_plans=181 dearer_runs=0 worst_run_permille=181\n"),
        "{}",
        said[1]
    );
}

#[test]
fn a_trigger_somebody_really_ran_below_the_plan_s_is_what_splits_the_runs() {
    let options = [2000, 1000].map(|tokens| LoopOption {
        value: tokens as u16,
        tokens,
    });
    let reset = ResetCost {
        report: 0,
        files: 0,
        output: 0,
        lean: true,
    };
    let mut at_plans = runs(Rule::Measured, 0, 4, None, &[100, 3000]);
    at_plans
        .runs
        .extend(runs(Rule::Measured, 10, 4, Some(2000), &[100, 3000]).runs);
    let e = at_plans.prices(&options, reset).unwrap_err();
    assert!(e.contains("under a lower trigger"), "{e}");
}

#[test]
fn a_file_s_run_has_turns_and_its_size_is_bounded() {
    let good = runs(Rule::Paper, 0, 1, None, &[5]).encode();
    PastRuns::decode(&good).unwrap();
    let head = sha256(&[0]);
    let none = good.replace(&format!("{head} 1\n5 0 0"), &format!("{head} 0"));
    assert_ne!(none, good);
    let e = PastRuns::decode(&none).unwrap_err();
    assert!(e.contains("a run has no turns"), "{e}");

    let dir = TempDir::new("past-size");
    let file = dir.path().join("past");
    for (over, too_long) in [(0, false), (1, true)] {
        fs::write(&file, vec![b'x'; (MAX_PAST_RUNS_BYTES + over) as usize]).unwrap();
        let e = PastRuns::read(&file).unwrap_err();
        assert_eq!(e.contains("bytes (file="), too_long, "{e:.200}");
    }
}

/// `--accept` goes to the run before it, and the line counts what was taken
/// and what was left out.
#[test]
fn past_runs_counts_the_runs_taken_and_left_out() {
    let from = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/harness/enrol/c3-s010");
    // Replay opens the store for writing, so it reads a copy.
    let dir = TempDir::new("past-taken");
    let copy = dir.path().join("run");
    fs::create_dir_all(copy.join("store")).unwrap();
    for f in ["plan.bin", "loop.log", "loop.head"] {
        fs::copy(from.join(f), copy.join(f)).unwrap();
    }
    for f in fs::read_dir(from.join("store")).unwrap() {
        let f = f.unwrap();
        fs::copy(f.path(), copy.join("store").join(f.file_name())).unwrap();
    }
    let record = from.join("verify.txt");
    let (run, record) = (s(&copy), s(&record));
    for (i, (asked, words)) in [
        (
            vec!["--run", run, "--accept", record],
            "taken=1 left_out_not_accepted=0 ",
        ),
        (vec!["--run", run], "taken=0 left_out_not_accepted=1 "),
    ]
    .into_iter()
    .enumerate()
    {
        let out = dir.path().join(format!("past{i}"));
        let out = s(&out);
        let mut args = vec!["past-runs", "--paper", "--out", out];
        args.extend(asked);
        let said = ok_stdout(&om_loop_args(&args));
        assert!(said.contains(words), "{said}");
    }
}

/// The directory a run worked in is the one with the most files named both
/// ways, not the shortest.
#[test]
fn the_directory_with_more_files_named_both_ways_is_the_run_s_own() {
    let say = |i: usize, script: &str| {
        let args = serde_json::json!({ "script": script });
        format!("call\tc{i}\tshell\t{args}")
    };
    let replies = [
        say(
            0,
            // A name of no listed extension is not a file's: these two
            // would be a second directory, and then there is none.
            "true /w/s/k/c.rs k/c.rs /w/s/k/b.rs k/b.rs /w/s/k/c.rs s/k/c.rs /v/o/k/x.zz k/x.zz",
        ),
        say(1, "yes abcdefg | head -c 600 # /w/s/k/a.rs"),
        say(2, "true k/a.rs"),
        "finish-call".into(),
    ];
    let peer = Peer::start(&replies.iter().map(String::as_str).collect::<Vec<_>>());
    let dir = TempDir::new("past-most");
    let out = dir.path().join("run");
    ok(&om_loop_unlimited(&peer, &out, &task_file(&dir), &[]));
    let run = past_run(&out, Some(b"PASS true\n"), Rule::Measured);
    let turns = run.unwrap().unwrap().turns;
    assert!(turns[2].again > 0, "{turns:?}");
}

/// Lower triggers that reset no oftener than the plan's measure no reset.
#[test]
fn a_lower_trigger_too_near_the_plan_s_measures_nothing() {
    let options = [3000, 2999].map(|tokens| LoopOption {
        value: tokens as u16,
        tokens,
    });
    let reset = ResetCost {
        report: 0,
        files: 0,
        output: 0,
        lean: true,
    };
    let long = [100, 1000, 2000, 3100, 600, 1600, 2600];
    let mut all = runs(Rule::Measured, 0, 4, None, &long);
    all.runs
        .extend(runs(Rule::Measured, 10, 4, Some(2999), &long).runs);
    let e = all.prices(&options, reset).unwrap_err();
    assert!(e.contains("too near the plan's"), "{e}");
}

/// A measured check whose kept runs never reset says nothing of their resets.
#[test]
fn a_check_says_nothing_of_resets_the_kept_runs_never_had() {
    let dir = TempDir::new("measured-quiet");
    let file = dir.path().join("past");
    let mut all = runs(Rule::Measured, 0, 4, None, &[100, 1000, 2000]);
    all.runs
        .extend(runs(Rule::Measured, 10, 4, Some(900), &[100, 2000, 600, 2600]).runs);
    fs::write(&file, all.encode()).unwrap();
    let said = check(&file, "300");
    assert!(said.contains("an accepted early run: "), "{said}");
    assert!(!said.contains("an accepted kept run: "), "{said}");
}

/// The paper's check counts the runs its choice made dearer.
#[test]
fn a_paper_check_counts_the_runs_its_choice_made_dearer() {
    let dir = TempDir::new("paper-dearer");
    let file = dir.path().join("past");
    let mut all = runs(Rule::Paper, 0, 4, None, &[100, 2000, 3000, 4000]);
    all.runs
        .extend(runs(Rule::Paper, 10, 2, None, &[100, 130, 160, 190, 220]).runs);
    // A run of one call costs the same either way, and is not dearer.
    all.runs.extend(runs(Rule::Paper, 20, 3, None, &[100]).runs);
    fs::write(&file, all.encode()).unwrap();
    let said = check(&file, "500");
    assert!(said.contains(" dearer_runs=2 "), "{said}");
}

fn check(file: &std::path::Path, trigger: &str) -> String {
    let mut args = vec!["past-runs", "--check", file.to_str().unwrap()];
    for (flag, value) in [
        ("--window", "10000"),
        ("--trigger-permille", trigger),
        ("--budget-permille", "1"),
        ("--max-output-tokens", "100"),
        ("--cached-price-permille", "1000"),
    ] {
        args.extend([flag, value]);
    }
    ok_stdout(&om_loop_args(&args))
}

/// The cached price is 0 to 1000 thousandths of the whole price.
#[test]
fn past_runs_takes_a_cached_price_of_at_most_the_whole_price() {
    let dir = TempDir::new("past-price");
    let out = dir.path().join("past");
    for (price, taken) in [("1000", true), ("1001", false)] {
        let o = om_loop_args(&[
            "past-runs",
            "--paper",
            "--out",
            s(&out),
            "--cached-price-permille",
            price,
            "--run",
            s(&dir.path().join("none")),
        ]);
        let said = String::from_utf8_lossy(&o.stderr).into_owned();
        assert_eq!(
            !said.contains("--cached-price-permille is 0 to 1000"),
            taken,
            "{price}: {said}"
        );
    }
}

/// A run that ended before the model answered once spent nothing: it is not
/// a past run.
#[test]
fn a_run_with_no_reply_is_not_taken() {
    // The run's wall ends before the first answer comes.
    let peer = Peer::start(&["slow\t4000"]);
    let dir = TempDir::new("past-silent");
    let out = dir.path().join("run");
    om_loop_unlimited(&peer, &out, &task_file(&dir), &["--wall-seconds", "1"]);
    let closed = read_run(&out).1.closed();
    assert!(
        !matches!(closed, None | Some(LoopOutcome::ModelFailed(_))),
        "{closed:?}"
    );
    assert!(past_run(&out, None, Rule::Measured).unwrap().is_none());
}
