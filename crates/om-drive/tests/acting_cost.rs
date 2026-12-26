//! What the acting regulator changes, counted (owner ask, 2026-12-18: "see
//! what the policy at this stage of implementation is actually slated to
//! save").
//!
//! The same workload is driven in `Off` and in `Acting` on the CPU reference
//! executor, the one executor on which the scheduler points may act today
//! (`om_regulator::ir::regulator::acting_lossless`). Replies are the same tokens in both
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
use om_drive::{verify_run, Driver, LengthHistory, Outcome};
use om_regulator::ir::regulator::{DecisionPoint, EventBody, Mode, PlanAction};
use om_sched::types::{FinishReason, Request};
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
    /// Requests that ended on a stop token, before their cap.
    stopped: u64,
    /// The scheduler policy digest the run's manifest records.
    sched_policy: String,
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
        DecisionPoint::ContextReset
        | DecisionPoint::RecallCount
        | DecisionPoint::Nudge
        | DecisionPoint::ResetTrigger => {
            unreachable!("the engine decides no agent-loop point (packet GOV)")
        }
    }
}

fn action_name(a: &PlanAction) -> String {
    match a {
        PlanAction::Admit { requests } => format!("admit {requests}"),
        PlanAction::StepBudget { tokens } => format!("take {tokens}"),
        PlanAction::Pages { spill, .. } => format!("spill {spill}"),
        PlanAction::Speculate { draft_len, lanes } => format!("draft {draft_len} lanes {lanes}"),
        PlanAction::Evict { rule, count } => format!("evict {count} by {rule:?}"),
        PlanAction::Reset { .. }
        | PlanAction::Recall { .. }
        | PlanAction::Nudge { .. }
        | PlanAction::Trigger { .. } => {
            unreachable!("the engine decides no agent-loop action (packet GOV)")
        }
    }
}

/// Drives the 14-request workload with no length history.
fn drive(
    f: &Fixture,
    shape: Shape,
    mode: Mode,
    at_start: usize,
    between: u64,
    name: &str,
) -> Counted {
    drive_with(
        f,
        shape,
        mode,
        LengthHistory::Withheld,
        workload(),
        at_start,
        between,
        name,
    )
}

/// Drives `requests` to the end: `at_start` submitted first, then one after
/// every `between` steps (0: all at the start). A run that read its length
/// history is then replayed from its record (H-5 of
/// `evidence/review/length-history.txt`).
#[allow(clippy::too_many_arguments)]
fn drive_with(
    f: &Fixture,
    shape: Shape,
    mode: Mode,
    history: LengthHistory,
    requests: Vec<Request>,
    at_start: usize,
    between: u64,
    name: &str,
) -> Counted {
    let cfg = om_drive::DriveConfig {
        length_history: history,
        sched_policy: om_drive::SchedPolicy::FcfsLazyLru,
        step_cost: om_drive::StepCost::Reported,
        ..drive_config(f, shape, mode)
    };
    let mut d = Driver::open(cfg, &f.spec, f.identity.clone()).unwrap();
    let mut waiting: std::collections::VecDeque<_> = requests.into();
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
    let mut stopped = 0u64;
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
                    match c.reason {
                        FinishReason::Stop => stopped += 1,
                        FinishReason::Length => {}
                        other => panic!("request {} ended by {other:?}", e.request),
                    }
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
    let receipts = read_logs(&record).regulator.receipts().len();
    if history == LengthHistory::InRun {
        // H-5: the record alone says the run read its history (the policy
        // digest), and the replay reproduces every plan and receipt.
        let v = verify_run(&record.dir, record.digest, &f.spec, None).unwrap();
        assert_eq!(v.plans_rerun as u64, steps, "{name}");
        assert_eq!(v.plans_failed_as_logged, 0, "{name}");
        assert_eq!(v.regulator_receipts as usize, receipts, "{name}");
    }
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
        stopped,
        sched_policy: record.manifest.sched_policy.to_string(),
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

// ------------------------------------------------------ packet LENGTH-HISTORY
//
// Preregistered in evidence/review/length-history.txt (part 4) before any of
// the runs below were made. The workload generator is the one stated there.

/// Requests per seed.
const HISTORY_REQUESTS: u64 = 24;

/// One step of the 64-bit LCG (Knuth's MMIX constants); the high 31 bits.
fn lcg(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 33) as u32
}

/// The early-stop workload of one seed: 24 requests; prompt length
/// 4 + (x mod 37), cap 16 + (y mod 17); every sixth takes its first
/// min(16, length) tokens from one shared prefix; every fifth is sampled;
/// every request stops on a token id t with t mod 13 = 5.
fn stopping_workload(seed: u64) -> Vec<Request> {
    let stops: Vec<u32> = (0..260).filter(|t| t % 13 == 5).collect();
    assert_eq!(stops.len(), 20);
    let shared = prompt(9000 + seed as u32, 16);
    let mut state = seed;
    (0..HISTORY_REQUESTS)
        .map(|i| {
            let len = 4 + lcg(&mut state) % 37;
            let cap = 16 + lcg(&mut state) % 17;
            let mut tokens = prompt(seed as u32 * 100 + i as u32, len);
            if i % 6 == 5 {
                for (t, s) in tokens.iter_mut().zip(&shared) {
                    *t = *s;
                }
            }
            let mut r = if i % 5 == 4 {
                seeded(i + 1, tokens, cap, seed * 1000 + i)
            } else {
                request(i + 1, tokens, cap)
            };
            r.stop_tokens = stops.clone();
            r
        })
        .collect()
}

/// Work counts summed over cases.
#[derive(Default, Clone, Copy)]
struct Totals {
    steps: u64,
    tokens_in: u64,
    preemptions: u64,
    end_sum: u64,
}

impl Totals {
    fn add(&mut self, c: &Counted) {
        self.steps += c.steps;
        self.tokens_in += c.tokens_in;
        self.preemptions += c.preemptions;
        self.end_sum += c.ended_at.values().sum::<u64>();
    }
}

/// Drives one seed's early-stop workload in the three arms, prints the
/// counts, asserts H-1, and returns (off, withheld, in-run).
fn three_arms(
    f: &Fixture,
    model: &str,
    seed: u64,
    pages: u32,
    between: u64,
) -> (Counted, Counted, Counted) {
    let shape = || {
        let mut s = Shape::small();
        s.pages = pages;
        s
    };
    let tag = format!("{model}-{seed}-{pages}-{between}");
    let run = |mode, history, arm: &str| {
        drive_with(
            f,
            shape(),
            mode,
            history,
            stopping_workload(seed),
            3,
            between,
            &format!("lh-{arm}-{tag}"),
        )
    };
    let off = run(Mode::Off, LengthHistory::Withheld, "off");
    let withheld = run(Mode::Acting, LengthHistory::Withheld, "wh");
    let in_run = run(Mode::Acting, LengthHistory::InRun, "in");
    // H-1: whatever each arm chose, every reply is the same tokens.
    assert_eq!(off.replies.len() as u64, HISTORY_REQUESTS, "{tag}");
    assert_eq!(off.replies, withheld.replies, "{tag}");
    assert_eq!(off.replies, in_run.replies, "{tag}");
    // Three policies, three digests in the records: the default's, the
    // acting policy's (version 4, unchanged by this packet) and the history
    // policy's. A replay reads the arm from this digest.
    assert_ne!(off.sched_policy, withheld.sched_policy, "{tag}");
    assert_ne!(withheld.sched_policy, in_run.sched_policy, "{tag}");
    assert_ne!(off.sched_policy, in_run.sched_policy, "{tag}");
    println!(
        "LENGTH-HISTORY {model} seed {seed} pages {pages} every {between} | stopped early {}/{}",
        off.stopped, HISTORY_REQUESTS
    );
    for (arm, c) in [("off", &off), ("withheld", &withheld), ("in-run", &in_run)] {
        let holds = c
            .decisions
            .get("admission")
            .and_then(|d| d.2.get("admit 0"))
            .copied()
            .unwrap_or(0);
        println!(
            "  {:<9} steps {:>4} tokens_in {:>5} preempt {:>3} evicted {:>4} mean_end {:>6.1} holds {:>3}",
            arm,
            c.steps,
            c.tokens_in,
            c.preemptions,
            c.evicted_pages,
            mean_end(c),
            holds
        );
    }
    (off, withheld, in_run)
}

/// Runs `seeds` over the preregistered grid (pools of 28 and 40 pages, one
/// arrival every 1 and every 3 steps, dense and recurrent) and prints the
/// totals and the cases that go against H-2.
fn history_grid(label: &str, seeds: std::ops::RangeInclusive<u64>) -> (Totals, Totals, Totals) {
    let mut grid = Vec::new();
    for recurrent in [false, true] {
        for seed in seeds.clone() {
            for pages in [28, 40] {
                for between in [1, 3] {
                    grid.push((recurrent, seed, pages, between));
                }
            }
        }
    }
    // The cases share nothing, so they run on as many threads as the machine
    // has; the totals are sums, the same in any order.
    let next = std::sync::atomic::AtomicUsize::new(0);
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let arms: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers.min(grid.len()))
            .map(|_| {
                scope.spawn(|| {
                    let fixtures = [Fixture::new(false), Fixture::new(true)];
                    let mut done = Vec::new();
                    while let Some(&(recurrent, seed, pages, between)) =
                        grid.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                    {
                        let f = &fixtures[usize::from(recurrent)];
                        let model = if recurrent { "recurrent" } else { "dense" };
                        done.push(three_arms(f, model, seed, pages, between));
                    }
                    done
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("a case failed"))
            .collect()
    });
    let cases = arms.len();
    assert_eq!(cases, grid.len(), "every case ran");
    let (mut off_t, mut wh_t, mut in_t) = (Totals::default(), Totals::default(), Totals::default());
    let (mut more_steps, mut more_tokens, mut same) = (0, 0, 0);
    for (off, wh, inr) in &arms {
        off_t.add(off);
        wh_t.add(wh);
        in_t.add(inr);
        if inr.steps > wh.steps {
            more_steps += 1;
        }
        if inr.tokens_in > wh.tokens_in {
            more_tokens += 1;
        }
        if inr.steps == wh.steps && inr.tokens_in == wh.tokens_in {
            same += 1;
        }
    }
    println!("LENGTH-HISTORY TOTALS {label}: {cases} cases");
    for (arm, t) in [("off", off_t), ("withheld", wh_t), ("in-run", in_t)] {
        println!(
            "  {:<9} steps {:>6} tokens_in {:>7} preempt {:>4} end_sum {:>7}",
            arm, t.steps, t.tokens_in, t.preemptions, t.end_sum
        );
    }
    println!(
        "  in-run against withheld: {more_steps} cases with more steps, {more_tokens} with more tokens, {same} identical in both"
    );
    (off_t, wh_t, in_t)
}

/// Development seeds 1 and 2: where the stop rule is checked for degeneracy
/// and the arm is first seen. Nothing is judged here.
#[test]
fn length_history_on_the_development_seeds() {
    history_grid("development seeds 1-2", 1..=2);
}

/// H-4: on the 14-request workload, where every reply runs to its cap, a
/// capped length is longer than any count, the prediction is the bound, and
/// reading the history changes nothing.
#[test]
fn length_history_changes_nothing_where_every_reply_runs_to_its_cap() {
    let cases: [Case; 4] = [
        ("tight pool, arrivals every 2 steps", 20, 3, 2),
        ("16 pages, arrivals every step", 16, 3, 1),
        ("24 pages, arrivals every 3 steps", 24, 3, 3),
        ("20 pages, all at the start", 20, 14, 0),
    ];
    for recurrent in [false, true] {
        let f = Fixture::new(recurrent);
        let model = if recurrent { "recurrent" } else { "dense" };
        for (case, pages, at_start, between) in cases {
            let arm = |history, name: &str| {
                let mut s = Shape::small();
                s.pages = pages;
                drive_with(
                    &f,
                    s,
                    Mode::Acting,
                    history,
                    workload(),
                    at_start,
                    between,
                    &format!("lh4-{name}-{model}-{pages}-{between}"),
                )
            };
            let wh = arm(LengthHistory::Withheld, "wh");
            let inr = arm(LengthHistory::InRun, "in");
            assert_eq!(inr.stopped, 0, "{model}, {case}");
            assert_eq!(inr.replies, wh.replies, "{model}, {case}");
            assert_eq!(inr.steps, wh.steps, "{model}, {case}");
            assert_eq!(inr.tokens_in, wh.tokens_in, "{model}, {case}");
            assert_eq!(inr.ended_at, wh.ended_at, "{model}, {case}");
        }
    }
}

/// H-6: with room for every request at its bound no option differs in cost
/// to finish, with or without the history, and the run is Off's.
#[test]
fn length_history_changes_nothing_in_a_roomy_pool() {
    for recurrent in [false, true] {
        let f = Fixture::new(recurrent);
        let model = if recurrent { "recurrent" } else { "dense" };
        for seed in 1..=8 {
            let (off, wh, inr) = three_arms(&f, model, seed, 400, 1);
            for (arm, c) in [("withheld", &wh), ("in-run", &inr)] {
                assert_eq!(c.steps, off.steps, "{model}, seed {seed}, {arm}");
                assert_eq!(c.tokens_in, off.tokens_in, "{model}, seed {seed}, {arm}");
                assert_eq!(c.ended_at, off.ended_at, "{model}, seed {seed}, {arm}");
            }
        }
    }
}

/// The setting is a rule of the acting regulator: off and shadow run the
/// default policy, which reads no history, and refuse it by name.
#[test]
fn length_history_is_refused_outside_acting() {
    let f = Fixture::new(false);
    for mode in [Mode::Off, Mode::Shadow] {
        let cfg = om_drive::DriveConfig {
            length_history: LengthHistory::InRun,
            sched_policy: om_drive::SchedPolicy::FcfsLazyLru,
            step_cost: om_drive::StepCost::Reported,
            ..drive_config(&f, Shape::small(), mode)
        };
        let e = match Driver::open(cfg, &f.spec, f.identity.clone()) {
            Ok(_) => panic!("{mode:?} opened with length history"),
            Err(e) => e.to_string(),
        };
        assert!(
            e.contains("length_history in-run is a rule of the acting regulator"),
            "{e}"
        );
    }
}

/// Hold-out seeds 3 to 8, 48 cases: the preregistered kill lines H-2 and
/// H-3, judged on the totals and printed.
#[test]
fn length_history_on_the_hold_out_seeds() {
    let (off, wh, inr) = history_grid("hold-out seeds 3-8", 3..=8);
    let h2 = inr.steps < wh.steps && inr.tokens_in * 100 <= wh.tokens_in * 102;
    let h3 = inr.tokens_in <= off.tokens_in;
    println!(
        "LENGTH-HISTORY H-2 {} (steps {} against {}, tokens {} against 1.02 x {})",
        if h2 { "HOLDS" } else { "KILLED" },
        inr.steps,
        wh.steps,
        inr.tokens_in,
        wh.tokens_in
    );
    println!(
        "LENGTH-HISTORY H-3 {} (tokens {} against off {})",
        if h3 { "HOLDS" } else { "KILLED" },
        inr.tokens_in,
        off.tokens_in
    );
    // Both held when first run (2026-12-18, results in
    // evidence/review/length-history.txt). The counts are exact on the
    // reference executor, so a change that breaks either is a change of
    // the result and must be written there as one.
    assert!(h2, "H-2 no longer holds");
    assert!(h3, "H-3 no longer holds");
    // The totals quoted in part 5.4, exactly.
    // Renewed for packet MEM-6 (2026-12-25, part 6 there): the recurrent
    // model no longer keeps a state nothing reads. Before: Off 7662 and
    // 44168, withheld 8667 and 41916, in-run 8497 and 41874.
    assert_eq!((off.steps, off.tokens_in), (7632, 43802));
    assert_eq!((wh.steps, wh.tokens_in), (8661, 41966));
    assert_eq!((inr.steps, inr.tokens_in), (8503, 41898));
}
