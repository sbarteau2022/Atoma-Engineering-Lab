//! What the acting regulator changes, counted (owner ask, 2026-12-18: "see
//! what the policy at this stage of implementation is actually slated to
//! save").
//!
//! The same workload is driven in `Off` and in `Acting` on the CPU reference
//! executor, the one executor on which the scheduler points may act today
//! (`om_ir::regulator::acting_lossless`). Replies are the same tokens in both
//! (G-REG-5), so the two runs differ only in work: engine steps, tokens the
//! engine was given, pages evicted, requests preempted, and the step on
//! which each request ended.
//!
//! These are counts of scheduler work on the reference executor. They are
//! not times, and nothing here is a figure for the M1 or for a real model.
//! The counts are printed (`--nocapture`); the assertions are the ones that
//! must hold whatever the counts are.
//!
//! Provenance: written in this repository (2026-12-18, audit thread, branch
//! `submit/acting-cost`). Caller pattern: `tests/acting.rs` (packet T-A).

mod common;
use common::*;
use om_drive::Outcome;
use om_ir::regulator::{DecisionPoint, EventBody, Mode, PlanAction};
use std::collections::BTreeMap;

struct Counted {
    steps: u64,
    tokens_in: u64,
    prefill_tokens: u64,
    decode_tokens: u64,
    preemptions: u64,
    evicted_pages: u64,
    /// The step on which each request ended, by request.
    ended_at: BTreeMap<u64, u64>,
    replies: BTreeMap<u64, Vec<u32>>,
    /// Per decision point: decisions, those not the default, and each
    /// chosen action with its count.
    decisions: BTreeMap<String, (u64, u64, BTreeMap<String, u64>)>,
}

fn point_name(p: DecisionPoint) -> &'static str {
    match p {
        DecisionPoint::Admission => "admission",
        DecisionPoint::StepBudget => "take",
        DecisionPoint::PageResidency => "pages",
        DecisionPoint::Speculation => "speculation",
    }
}

fn action_name(a: &PlanAction) -> String {
    match a {
        PlanAction::Admit { requests } => format!("admit {requests}"),
        PlanAction::StepBudget { tokens } => format!("take {tokens}"),
        PlanAction::Pages { spill, .. } => format!("spill {spill}"),
        PlanAction::Speculate { draft_len, lanes } => format!("draft {draft_len} lanes {lanes}"),
    }
}

/// Drives `requests` to the end: `at_start` submitted first, then one after
/// every `between` steps (0: all at the start).
fn drive(
    f: &Fixture,
    shape: Shape,
    mode: Mode,
    at_start: usize,
    between: u64,
    name: &str,
) -> Counted {
    let mut d = open(f, shape, mode);
    let mut waiting: std::collections::VecDeque<_> = workload().into();
    let first = if between == 0 {
        waiting.len()
    } else {
        at_start
    };
    for _ in 0..first {
        d.submit(waiting.pop_front().unwrap()).unwrap();
    }
    let mut steps = 0u64;
    let mut ended_at = BTreeMap::new();
    let mut replies = BTreeMap::new();
    loop {
        if between > 0 && steps > 0 && steps.is_multiple_of(between) {
            if let Some(r) = waiting.pop_front() {
                d.submit(r).unwrap();
            }
        }
        if d.core().is_idle() {
            match waiting.pop_front() {
                Some(r) => d.submit(r).unwrap(),
                None => break,
            }
        }
        let r = d.step().unwrap();
        d.check_conservation().unwrap();
        if let om_drive::StepKind::NoPlan(_) = r.kind {
            panic!("stalled: {r:?}");
        }
        steps += 1;
        for e in d.take_ended() {
            match e.outcome {
                Outcome::Completed(c) => {
                    ended_at.insert(e.request, steps);
                    replies.insert(e.request, c.tokens);
                }
                other => panic!("request {} did not complete: {other:?}", e.request),
            }
        }
    }
    let sched = d.core().stats();
    let drive = d.stats();
    let dir = Dir::new(name);
    let record = d.finish(&dir.file("run")).unwrap();
    let mut decisions: BTreeMap<String, (u64, u64, BTreeMap<String, u64>)> = BTreeMap::new();
    for r in read_logs(&record).regulator.receipts() {
        if let EventBody::Decide(b) = &r.body().event {
            let decision = b.decision();
            let chosen = b.verdict().chosen();
            let entry = decisions
                .entry(point_name(decision.point()).to_string())
                .or_default();
            entry.0 += 1;
            if chosen != decision.default_index() {
                entry.1 += 1;
            }
            *entry
                .2
                .entry(action_name(&decision.options()[chosen].action()))
                .or_default() += 1;
        }
    }
    Counted {
        steps,
        tokens_in: drive.tokens_in,
        prefill_tokens: sched.prefill_tokens,
        decode_tokens: sched.decode_tokens,
        preemptions: sched.preemptions,
        evicted_pages: sched.evicted_pages,
        ended_at,
        replies,
        decisions,
    }
}

fn mean_end(c: &Counted) -> f64 {
    c.ended_at.values().sum::<u64>() as f64 / c.ended_at.len() as f64
}

/// (name, pages, requests at the start, steps between arrivals)
type Case = (&'static str, u32, usize, u64);

/// Drives one case in `Off` and in `Acting`, prints both, and asserts what
/// must hold whatever the counts are.
fn compare(f: &Fixture, model: &str, (case, pages, at_start, between): Case) -> (Counted, Counted) {
    let shape = || {
        let mut s = Shape::small();
        s.pages = pages;
        s
    };
    let tag = format!("{model}-{pages}-{between}");
    let off = drive(
        f,
        shape(),
        Mode::Off,
        at_start,
        between,
        &format!("ac-off-{tag}"),
    );
    let act = drive(
        f,
        shape(),
        Mode::Acting,
        at_start,
        between,
        &format!("ac-act-{tag}"),
    );

    // Whatever acting chose, every reply is the default's (G-REG-5), so the
    // two runs are the same output for different work.
    assert_eq!(off.replies.len(), 14, "{model}, {case}");
    assert_eq!(off.replies, act.replies, "{model}, {case}");
    // Off asks the regulator nothing.
    assert!(off.decisions.is_empty(), "{model}, {case}");

    println!("ACTING-COST {model} | {case}");
    println!(
        "  {:<8} {:>6} {:>10} {:>8} {:>7} {:>8} {:>9} {:>8} {:>8}",
        "mode",
        "steps",
        "tokens_in",
        "prefill",
        "decode",
        "preempt",
        "evicted",
        "mean_end",
        "last_end"
    );
    for (mode, c) in [("off", &off), ("acting", &act)] {
        println!(
            "  {:<8} {:>6} {:>10} {:>8} {:>7} {:>8} {:>9} {:>8.1} {:>8}",
            mode,
            c.steps,
            c.tokens_in,
            c.prefill_tokens,
            c.decode_tokens,
            c.preemptions,
            c.evicted_pages,
            mean_end(c),
            c.ended_at.values().max().unwrap()
        );
    }
    for (point, (n, not_default, chosen)) in &act.decisions {
        println!(
            "  acting at {point}: {n} decisions, {not_default} not the default, chose {chosen:?}"
        );
    }
    (off, act)
}

#[test]
fn what_acting_changes_against_off_counted_on_the_reference_executor() {
    let cases: [Case; 3] = [
        ("tight pool, arrivals every 2 steps", 20, 3, 2),
        ("roomy pool, arrivals every 2 steps", 400, 3, 2),
        ("roomy pool, all at the start", 400, 14, 0),
    ];
    for recurrent in [false, true] {
        let f = Fixture::new(recurrent);
        let model = if recurrent { "recurrent" } else { "dense" };
        for case in cases {
            let (off, act) = compare(&f, model, case);
            if case.1 == 400 {
                // H-A of evidence/review/acting-finish-cost.txt: with room
                // for every request at its bound, no option differs in cost
                // to finish and acting is the default.
                assert_eq!(act.steps, off.steps, "{model}, {}", case.0);
                assert_eq!(act.tokens_in, off.tokens_in, "{model}, {}", case.0);
                assert_eq!(act.ended_at, off.ended_at, "{model}, {}", case.0);
            }
        }
    }
}

/// The cases the amended rule was not chosen on
/// (evidence/review/acting-finish-cost.txt part 3): four other tight pools
/// and arrival patterns. Prints; the kill lines are read from the print.
#[test]
fn the_tight_pool_cases_the_rule_was_not_chosen_on() {
    let cases: [Case; 4] = [
        ("16 pages, arrivals every step", 16, 3, 1),
        ("24 pages, arrivals every 3 steps", 24, 3, 3),
        ("20 pages, all at the start", 20, 14, 0),
        ("30 pages, arrivals every 2 steps", 30, 3, 2),
    ];
    for recurrent in [false, true] {
        let f = Fixture::new(recurrent);
        let model = if recurrent { "recurrent" } else { "dense" };
        for case in cases {
            compare(&f, model, case);
        }
    }
}
