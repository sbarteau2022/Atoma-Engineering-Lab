//! Packet SC-4 (`evidence/review/sched-concurrency-r22.txt` D1, H-SC-3 and
//! H-SC-5): the width as a decision, driven on the CPU reference engine.
//! Step and decision counts are deterministic; nothing here is a timing.
//!
//! - H-SC-5: a run under the width policy (`fcfs-lane+width`) verifies byte
//!   for byte through `verify_run` in every regulator mode, with the costs
//!   the engine reports and with a fed table.
//! - A fed table: R-035's aggregates, QUOTED from the ledger (not
//!   re-measured), turned into step costs and fed as each step's logged
//!   cost. This simulates H-SC-3's rule on stated numbers; it is not the M1
//!   result.
//! - P1 and the mixed-lane trace under the width policy against
//!   `fcfs-lane` version 2.
//!
//! The predictions were written in the report's §7 (SC-4 PREREGISTERED)
//! and committed before any of these ran.
//!
//! Provenance: written in this repository (2026-12-19, packet SC-4).

mod common;
use common::*;
use om_drive::{DriveConfig, Driver, SchedPolicy, StepCost};
use om_regulator::ir::regulator::Mode;
use om_sched::record::Decision;
use om_sched::types::{Request, SchedStats};
use std::collections::BTreeMap;

/// R-035's aggregate decode rates at 1, 2 and 4 streams (23.70, 24.21,
/// 23.95 tok/s), QUOTED from the ledger, as the nanoseconds one step of n
/// rows takes: n * 1e9 / aggregate. Three rows were not measured: 0, which
/// the core reads as no measurement.
const R035_STEP_NS: [u64; 4] = [42_194_093, 82_610_491, 0, 167_014_614];

fn config(
    f: &Fixture,
    s: Shape,
    mode: Mode,
    policy: SchedPolicy,
    cost: StepCost,
    depth: u32,
) -> DriveConfig {
    DriveConfig {
        sched_policy: policy,
        pipeline_depth: depth,
        step_cost: cost,
        ..drive_config(f, s, mode)
    }
}

struct Measured {
    steps: u64,
    stats: SchedStats,
    tokens: BTreeMap<u64, Vec<u32>>,
    ttft: BTreeMap<u64, u64>,
    victims: BTreeMap<u64, (u64, u64)>,
    /// The width answered at each ask, in order.
    widths: Vec<u32>,
    /// Each step's rows (sequences), in order.
    rows: Vec<u32>,
    decisions: Vec<u8>,
    record: om_drive::RunRecord,
    _dir: Dir,
}

/// Drives `arrivals` (submitted when the driver has completed that many
/// steps) to idle. As `sc2_admission.rs`'s driver.
fn drive(
    f: &Fixture,
    cfg: DriveConfig,
    mut arrivals: Vec<(u64, Request)>,
    name: &str,
) -> Result<Measured, String> {
    arrivals.sort_by_key(|(at, _)| *at);
    let mut d = Driver::open(cfg, &f.spec, f.identity.clone()).map_err(|e| e.to_string())?;
    let mut arrived: BTreeMap<u64, u64> = BTreeMap::new();
    let mut ttft: BTreeMap<u64, u64> = BTreeMap::new();
    let mut steps = 0u64;
    let mut next = 0;
    let mut rows = Vec::new();
    loop {
        while next < arrivals.len() && arrivals[next].0 <= steps {
            let r = arrivals[next].1.clone();
            arrived.insert(r.id, steps);
            d.submit(r).map_err(|e| e.to_string())?;
            next += 1;
        }
        if d.core().is_idle() {
            if next == arrivals.len() {
                break;
            }
            steps = arrivals[next].0;
            continue;
        }
        let rep = d.step().map_err(|e| e.to_string())?;
        d.check_conservation().map_err(|e| e.to_string())?;
        if let om_drive::StepKind::NoPlan(_) = rep.kind {
            return Err(format!("stalled after {steps} steps: {rep:?}"));
        }
        steps += 1;
        rows.push(rep.sequences);
        for (id, _) in d.take_produced() {
            ttft.entry(id).or_insert(steps - arrived[&id]);
        }
    }
    let tokens = tokens_of(&d.take_ended());
    let mut victims: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
    let mut widths = Vec::new();
    for r in d.decision_log().unwrap().receipts() {
        match &r.body().decision {
            Decision::Preempted {
                victim, generated, ..
            } => {
                let e = victims.entry(*victim).or_default();
                e.0 += 1;
                e.1 += u64::from(*generated);
            }
            Decision::Width { width } => widths.push(*width),
            _ => {}
        }
    }
    let stats = d.core().stats();
    let decisions = d.decision_log().unwrap().encode();
    let dir = Dir::new(name);
    let record = d.finish(&dir.file("run")).map_err(|e| e.to_string())?;
    Ok(Measured {
        steps,
        stats,
        tokens,
        ttft,
        victims,
        widths,
        rows,
        decisions,
        record,
        _dir: dir,
    })
}

fn at0(reqs: Vec<Request>) -> Vec<(u64, Request)> {
    reqs.into_iter().map(|r| (0, r)).collect()
}

/// The run's time under the quoted table: (sum of priced steps' ns, steps
/// the table does not price). Nothing is interpolated.
fn priced(m: &Measured) -> (u64, usize) {
    let mut ns = 0u64;
    let mut unpriced = 0usize;
    for &r in &m.rows {
        match R035_STEP_NS.get(r as usize - 1).copied().filter(|&c| c > 0) {
            Some(c) => ns += c,
            None => unpriced += 1,
        }
    }
    (ns, unpriced)
}

fn worst(m: &Measured) -> u64 {
    m.victims.values().map(|v| v.0).max().unwrap_or(0)
}

/// The asks after which the answer never changes again, and that answer.
fn settled(widths: &[u32]) -> (usize, u32) {
    let last = *widths.last().expect("no width was asked");
    let from = widths.iter().rposition(|&w| w != last).map_or(0, |i| i + 1);
    (from, last)
}

// ------------------------------------------------------------- shapes

/// Four running, budget 16, chunk 8, room for every sequence.
fn wide_shape() -> Shape {
    Shape {
        pages: 64,
        max_running: 4,
        max_seqs_per_step: 4,
        token_budget: 16,
        prefill_chunk: 8,
        max_waiting: 64,
        prefix_cache: false,
    }
}

/// Eight requests (prompt 8, 12 new) at step 0: enough work to ask the
/// width many times with four running.
fn steady() -> Vec<Request> {
    (1..=8u64)
        .map(|id| request(id, prompt(id as u32, 8), 12))
        .collect()
}

fn table() -> StepCost {
    StepCost::Table(R035_STEP_NS.to_vec())
}

// -------------------------------------------------------------- H-SC-5

/// H-SC-5 (predicted: passes in Off, Shadow and Acting, with the reported
/// costs and with a fed table). The replay is fed the logged costs, so it
/// verifies with the reported costs whatever the run was fed. Off names
/// the width policy's digest over `fcfs-lane`'s rules.
///
/// MEASURED: verify_run passes in all six runs. With the fed table Off and
/// Shadow write the same decisions. With the reported costs they do not,
/// and are not asserted to: the reported cost is the engine's wall clock,
/// so two live runs are fed different inputs and the width policy answers
/// differently; each still replays byte for byte from its own log. Off and
/// Shadow are the same policy on the same inputs, not on the same clock.
#[test]
fn h_sc_5_runs_under_the_width_policy_replay_byte_for_byte() {
    let f = Fixture::new(false);
    let mut arrivals = mixed(true);
    arrivals.extend(at0(steady()).into_iter().map(|(at, mut r)| {
        r.id += 100;
        (at + 2, r)
    }));
    for (cost, label) in [(StepCost::Reported, "reported"), (table(), "table")] {
        let mut decisions = Vec::new();
        for mode in [Mode::Off, Mode::Shadow, Mode::Acting] {
            let m = drive(
                &f,
                config(
                    &f,
                    mixed_shape(),
                    mode,
                    SchedPolicy::FcfsLaneWidth,
                    cost.clone(),
                    2,
                ),
                arrivals.clone(),
                "sc4-replay",
            )
            .unwrap();
            println!(
                "H-SC-5 {label} {mode:?}: steps={} asks={} distinct widths={:?}",
                m.steps,
                m.widths.len(),
                m.widths
                    .iter()
                    .copied()
                    .collect::<std::collections::BTreeSet<_>>()
            );
            assert!(!m.widths.is_empty(), "{label} {mode:?}: no width asked");
            om_drive::verify_run(&m.record.dir, m.record.digest, &f.spec, None)
                .unwrap_or_else(|e| panic!("{label} {mode:?}: {e}"));
            let width_off = om_sched::policy::policy_digest_of(
                om_drive::width::WIDTH_POLICY_NAME,
                om_drive::width::WIDTH_POLICY_VERSION,
                &om_drive::width::width_rules(om_sched::Policy::rules(&om_sched::FcfsLane), None),
                None,
            );
            if mode == Mode::Acting {
                assert_ne!(m.record.manifest.sched_policy, width_off);
            } else {
                assert_eq!(m.record.manifest.sched_policy, width_off, "{mode:?}");
            }
            decisions.push(m.decisions);
        }
        if label == "table" {
            assert_eq!(decisions[0], decisions[1], "{label}: shadow changed them");
        }
    }
}

// ---------------------------------------------------- the fed R-035 table

/// The fed table (predicted: the controller measures each width once and
/// keeps width 1, settling within 3 windows, 24 asks, and never leaving
/// it). A simulation of H-SC-3's rule on quoted numbers, not the M1 result.
///
/// MEASURED, AS PREDICTED: the controller answered 1, 2, 4 (one measured
/// step each), then 1 from the fourth ask (index 3) to the end of 93 asks.
/// Width 2 is 2.1 % cheaper per row than width 1 in the quoted numbers,
/// under the 5 % hysteresis, so the incumbent stays. Priced by the table:
/// 4.089 s over 93 steps against `fcfs-lane`'s 3.966 s over 26 (one
/// three-row step unpriced, not interpolated): within the 3.5 % spread of
/// the quoted aggregates, as R-035's flat profile says. Steps are not time
/// here: width 1 takes 3.6 times the steps for about the same priced time.
#[test]
fn with_r035_quoted_costs_the_width_settles_low() {
    let f = Fixture::new(false);
    let m = drive(
        &f,
        config(
            &f,
            wide_shape(),
            Mode::Off,
            SchedPolicy::FcfsLaneWidth,
            table(),
            1,
        ),
        at0(steady()),
        "sc4-r035",
    )
    .unwrap();
    let plain = drive(
        &f,
        config(
            &f,
            wide_shape(),
            Mode::Off,
            SchedPolicy::FcfsLane,
            table(),
            1,
        ),
        at0(steady()),
        "sc4-r035-lane",
    )
    .unwrap();
    let (from, at) = settled(&m.widths);
    println!(
        "R-035 fed (quoted): asks={} settled at width {at} from ask {from}; first 30 answers {:?}; steps width {} lane {}; priced ns width {:?} lane {:?}",
        m.widths.len(),
        &m.widths[..m.widths.len().min(30)],
        m.steps,
        plain.steps,
        priced(&m),
        priced(&plain),
    );
    assert_eq!(m.tokens, plain.tokens, "a request's tokens moved");
    assert!(plain.widths.is_empty(), "fcfs-lane answered a width");
    assert!(at == 1 || at == 2, "settled at {at}");
    assert!(from <= 24, "settled only from ask {from}");
    assert_eq!((from, at), PIN_R035, "the measured settling moved");
}

/// INT-7 (2026-12-23, width policy version 3): the cost is read from decode
/// steps only, so each first answer stays until a decode step is measured
/// under it. MEASURED: answers 1, 1, 2, 2, 4, 4, 4, then 1 from ask 7 to the
/// end of 86 asks; priced 4.084 s over 86 steps against `fcfs-lane`'s
/// 3.966 s. Version 2 read the prompt steps as well and settled from ask 3.
const PIN_R035: (usize, u32) = (7, 1);

// ------------------------------------------------- P1 and mixed lanes

/// P1 and the mixed-lane trace under the width policy with the fed table,
/// against `fcfs-lane` version 2 (49 / 5 / 2 / 64; mixed TTFT 1).
/// Predicted: more steps on both; preemptions on P1 at most 5; the mixed
/// interactive TTFT at most 3.
///
/// MEASURED: P1 86 steps (more, as predicted), 2 preemptions (at most 5, as
/// predicted), worst victim 1, 33 computed tokens thrown away; the width
/// settled at 1 from ask 9. Mixed: interactive TTFT 1 (at most 3, as
/// predicted), 86 steps (more, as predicted), 6 preemptions against
/// `fcfs-lane`'s 2 (not predicted either way). Priced time is not
/// compared on these traces: with three running, every three-row step is
/// unpriced (P1: 22 of `fcfs-lane`'s 49 steps).
///
/// SC-7 DIAGNOSIS AND FIX (2026-12-19; the trace is unchanged, no constant
/// moved). The 6 were all at step 6, all `for` the interactive request 20,
/// background 6, 5, 4, 3, 2, 1 in turn (2 and 1 had generated 2 and 4):
/// the width had fallen to 1 with 6 running, so after each admission
/// preemption the running set was still at or over the width, the request
/// was still "full", and it was offered another victim until none ran. A
/// core rule was at fault (a lowered width was to preempt nobody), so the
/// core now gives the victim's slot to the request it was preempted for,
/// whatever the width. That alone left TTFT 11: under a row cap of 1 the
/// fixed decode-before-prefill pass gave the one row to background decodes
/// (1, then 2) until they finished, against the SC-4 grounding's claim that
/// the take order decides the rows. So under a width below what runs the
/// rows now go to the first sequences of the take order, decode before
/// prefill among them. MEASURED after both: mixed 79 steps, TTFT 1, 1
/// preemption (background 6, nothing generated); P1 unchanged (86, 2, 1,
/// 33): every P1 request is interactive.
#[test]
fn p1_and_mixed_lanes_under_the_width_policy() {
    let f = Fixture::new(false);
    let p1 = |p, name| {
        drive(
            &f,
            config(&f, p1_shape(24), Mode::Off, p, table(), 1),
            at0(p1_long_first()),
            name,
        )
        .unwrap()
    };
    let w = p1(SchedPolicy::FcfsLaneWidth, "sc4-p1-width");
    let w3 = p1(SchedPolicy::FcfsLaneWidthV3, "sc4-p1-width-v3");
    let lane = p1(SchedPolicy::FcfsLane, "sc4-p1-lane");
    let mx = |p, name| {
        drive(
            &f,
            config(&f, mixed_shape(), Mode::Off, p, table(), 1),
            mixed(true),
            name,
        )
        .unwrap()
    };
    let mw = mx(SchedPolicy::FcfsLaneWidth, "sc4-mixed-width");
    let mw3 = mx(SchedPolicy::FcfsLaneWidthV3, "sc4-mixed-width-v3");
    let ml = mx(SchedPolicy::FcfsLane, "sc4-mixed-lane");
    println!(
        "P1 width: steps={} preemptions={} worst={} preempted_tokens={} widths(settled {:?}) priced {:?} | lane: steps={} preemptions={} worst={} preempted_tokens={} priced {:?}",
        w.steps,
        w.stats.preemptions,
        worst(&w),
        w.stats.preempted_tokens,
        settled(&w.widths),
        priced(&w),
        lane.steps,
        lane.stats.preemptions,
        worst(&lane),
        lane.stats.preempted_tokens,
        priced(&lane),
    );
    println!(
        "mixed width: ttft={} steps={} preemptions={} widths(settled {:?}) priced {:?} | lane: ttft={} steps={} preemptions={} priced {:?}",
        mw.ttft[&20],
        mw.steps,
        mw.stats.preemptions,
        settled(&mw.widths),
        priced(&mw),
        ml.ttft[&20],
        ml.steps,
        ml.stats.preemptions,
        priced(&ml),
    );
    assert_eq!(w.tokens, lane.tokens, "P1: a request's tokens moved");
    assert_eq!(mw.tokens, ml.tokens, "mixed: a request's tokens moved");
    // fcfs-lane v2 as pinned in sc2_admission.rs.
    assert_eq!(
        (
            lane.steps,
            lane.stats.preemptions,
            worst(&lane),
            lane.stats.preempted_tokens
        ),
        (49, 5, 2, 64)
    );
    assert_eq!(ml.ttft[&20], 1);
    assert_eq!(
        (
            w.steps,
            w.stats.preemptions,
            worst(&w),
            w.stats.preempted_tokens,
            mw.steps,
            mw.ttft[&20],
            mw.stats.preemptions
        ),
        PIN_WIDTH,
        "the measured width-policy numbers moved"
    );
    // Packet WIDTH-ROWS: version 3 decides what it decided, and its record
    // verifies as its own.
    assert_eq!(
        (
            w3.steps,
            w3.stats.preemptions,
            worst(&w3),
            w3.stats.preempted_tokens,
            mw3.steps,
            mw3.ttft[&20],
            mw3.stats.preemptions
        ),
        PIN_WIDTH_3,
        "version 3's numbers moved"
    );
    assert_eq!(w3.tokens, lane.tokens);
    assert_ne!(
        w3.record.manifest.sched_policy,
        w.record.manifest.sched_policy
    );
    for m in [&w, &w3, &mw3] {
        om_drive::verify_run(&m.record.dir, m.record.digest, &f.spec, None).unwrap();
    }
}

/// INT-7 (2026-12-23, width policy version 3, decode steps only; the traces
/// and the table are unchanged). MEASURED: P1 91 steps, 2 preemptions, worst
/// victim 1, 28 computed tokens thrown away, the width settled at 1 from ask
/// 15. Mixed: 32 steps (version 2: 79), interactive TTFT 1, 2 preemptions
/// (`fcfs-lane`'s own 2), settled at 1 from ask 28. Every prediction above
/// still holds: more steps than `fcfs-lane` on both, at most 5 preemptions
/// on P1, TTFT at most 3. Version 2 measured (86, 2, 1, 33, 79, 1, 1).
const PIN_WIDTH_3: (u64, u64, u64, u64, u64, u64, u64) = (91, 2, 1, 28, 32, 1, 2);

/// WIDTH-ROWS (2026-12-28, width policy version 4: a step is an answer's
/// cost only when it ran as many rows; the traces and the table are
/// unchanged). MEASURED: P1 58 steps (`fcfs-lane` 49), 5 preemptions, worst
/// victim 2, 61 computed tokens thrown away, the width settled at 1 from ask
/// 42. Mixed: 53 steps, interactive TTFT 1, 2 preemptions, settled at 1 from
/// ask 19. The predictions above still hold (more steps than `fcfs-lane`,
/// at most 5 preemptions on P1, TTFT at most 3). PR-WIDTH-ROWS W3 said the
/// pins would not move where every measured step was full: these two moved,
/// so version 3 had read underfilled steps on both traces.
const PIN_WIDTH: (u64, u64, u64, u64, u64, u64, u64) = (58, 5, 2, 61, 53, 1, 2);

// ------------------------------------------- INT-4: learned width costs

/// Ns of a step of 1, 2, 3, 4 rows: 1000, 400, 600, 700 per row, so width 2
/// is the best by far.
const BEST2: [u64; 4] = [1_000, 800, 1_800, 2_800];
const BEST: u32 = 2;
const SOURCE: om_ir::digest::Digest32 = om_ir::digest::Digest32([9; 32]);

fn long_load() -> Vec<(u64, Request)> {
    at0((1..=40u64)
        .map(|id| request(id, prompt(id as u32, 8), 16))
        .collect())
}

fn drive_width(
    f: &Fixture,
    arrivals: Vec<(u64, Request)>,
    seeds: Option<om_drive::width::WidthSeeds>,
    name: &str,
) -> Measured {
    let mut cfg = config(
        f,
        wide_shape(),
        Mode::Off,
        SchedPolicy::FcfsLaneWidth,
        StepCost::Table(BEST2.to_vec()),
        1,
    );
    cfg.width_seeds = seeds;
    drive(f, cfg, arrivals, name).unwrap()
}

fn seeds(costs: &[(u32, u64)]) -> om_drive::width::WidthSeeds {
    om_drive::width::WidthSeeds {
        source: SOURCE,
        costs: costs.iter().copied().collect(),
    }
}

fn measured_costs(m: &Measured) -> BTreeMap<u32, u64> {
    om_drive::run::width_costs(&m.record.dir, &m.record.manifest)
        .unwrap()
        .iter()
        .map(|c| (c.rows, c.mean_ns_per_row))
        .collect()
}

/// The first ask from which the best width is answered for a whole window.
fn holds(widths: &[u32]) -> usize {
    widths
        .windows(usize::from(om_drive::width::WIDTH_WINDOW))
        .position(|w| w.iter().all(|&x| x == BEST))
        .expect("the best width was never held")
}

/// H-INT-3: a run seeded with an earlier run's costs holds the best width
/// sooner, and replays from its directory alone.
#[test]
fn h_int_3_a_seeded_run_holds_the_best_width_sooner_and_replays() {
    let f = Fixture::new(false);
    let first = drive_width(&f, long_load(), None, "int4-first");
    let candidates = om_drive::width::width_candidates(4);
    let learned: Vec<(u32, u64)> = measured_costs(&first)
        .into_iter()
        .filter(|(w, _)| candidates.contains(w))
        .collect();
    let second = drive_width(&f, long_load(), Some(seeds(&learned)), "int4-second");
    println!(
        "H-INT-3: learned {learned:?}; unseeded holds from ask {} (answers {:?}); seeded holds from ask {} (answers {:?}); asks {} and {}",
        holds(&first.widths),
        &first.widths[..8],
        holds(&second.widths),
        &second.widths[..8],
        first.widths.len(),
        second.widths.len(),
    );
    println!(
        "H-INT-3 seeded, every ask that is not {BEST}: {:?}",
        second
            .widths
            .iter()
            .enumerate()
            .filter(|(_, &w)| w != BEST)
            .collect::<Vec<_>>()
    );
    // Not the verdict's measure: the seeded run's late probes of the widths
    // it had not run count against it here.
    println!(
        "H-INT-3 last change of the answer (ask, width): unseeded {:?}, seeded {:?}",
        settled(&first.widths),
        settled(&second.widths),
    );
    assert!(holds(&second.widths) < holds(&first.widths));
    assert_eq!(first.tokens, second.tokens);
    om_drive::verify_run(&second.record.dir, second.record.digest, &f.spec, None).unwrap();
    let again = drive_width(&f, long_load(), Some(seeds(&learned)), "int4-again");
    assert_eq!(again.decisions, second.decisions);
}

/// A seed that calls the best width the most expensive is corrected once the
/// width is stale: it is run, confirmed and switched to.
#[test]
fn a_wrong_seed_is_corrected_by_measurement() {
    let f = Fixture::new(false);
    let wrong = seeds(&[(1, 1_000), (2, 5_000), (4, 700)]);
    // Prompts of one token: every step is a decode step, so every ask
    // follows a measured step and the bound below counts asks (packet INT-7:
    // a prompt chunk is no cost of a width).
    let load = at0((1..=40u64)
        .map(|id| request(id, prompt(id as u32, 1), 16))
        .collect());
    let m = drive_width(&f, load, Some(wrong), "int4-wrong");
    let at = holds(&m.widths);
    println!(
        "wrong seed: width {BEST} held from ask {at} of {}",
        m.widths.len()
    );
    assert!(!m.widths[..64].contains(&BEST), "{:?}", &m.widths[..64]);
    // Stale after 64, the other unrun width first, then one window.
    assert!(at <= 64 + 2 + 8, "held only from ask {at}");
    om_drive::verify_run(&m.record.dir, m.record.digest, &f.spec, None).unwrap();
}

/// One sequence alone: every step holds one row, so only width 1 was
/// measured. Version 3's controller tried widths 1, 2 and 4 on those steps
/// (and took each one-row cost for the width's); storing the cost under the
/// width in force would also have seeded widths 2 and 4 with one row's
/// 1000 ns. Version 4 (packet WIDTH-ROWS) asks for nothing wider than the
/// one sequence there is.
#[test]
fn a_step_is_stored_under_the_rows_it_held_not_the_width_in_force() {
    let f = Fixture::new(false);
    let alone = || at0(vec![request(1, prompt(1, 8), 40)]);
    let m = drive_width(&f, alone(), None, "int4-alone");
    assert!(m.widths.iter().all(|&w| w == 1), "{:?}", m.widths);
    assert_eq!(measured_costs(&m), BTreeMap::from([(1, 1_000)]));
    let mut cfg = config(
        &f,
        wide_shape(),
        Mode::Off,
        SchedPolicy::FcfsLaneWidthV3,
        StepCost::Table(BEST2.to_vec()),
        1,
    );
    cfg.width_seeds = None;
    let old = drive(&f, cfg, alone(), "int4-alone-v3").unwrap();
    assert!(
        old.widths.contains(&2) && old.widths.contains(&4),
        "{:?}",
        old.widths
    );
    assert_eq!(measured_costs(&old), BTreeMap::from([(1, 1_000)]));
    assert_eq!(old.tokens, m.tokens);
    om_drive::verify_run(&old.record.dir, old.record.digest, &f.spec, None).unwrap();
}

/// The seeds are in the run directory and bound by its policy digest.
#[test]
fn altered_or_removed_seeds_are_refused_by_name() {
    let f = Fixture::new(false);
    let given = seeds(&[(1, 1_000), (2, 400), (4, 700)]);
    let m = drive_width(&f, long_load(), Some(given.clone()), "int4-tamper");
    let file = m.record.dir.join(om_drive::run::FILE_WIDTH_SEEDS);
    let kept = std::fs::read(&file).unwrap();
    assert_eq!(kept, given.encode());
    let refused = || {
        om_drive::verify_run(&m.record.dir, m.record.digest, &f.spec, None)
            .unwrap_err()
            .to_string()
    };
    std::fs::write(&file, seeds(&[(1, 1_000), (2, 401), (4, 700)]).encode()).unwrap();
    let e = refused();
    assert!(
        e.contains("are not the ones the run's scheduler policy binds"),
        "{e}"
    );
    std::fs::write(&file, &kept[..kept.len() - 1]).unwrap();
    let e = refused();
    assert!(
        e.contains("width-seeds.bin") && e.contains("drive.width_seeds"),
        "{e}"
    );
    std::fs::remove_file(&file).unwrap();
    let e = refused();
    assert!(
        e.contains("the record of its width seeds is missing"),
        "{e}"
    );
    std::fs::write(&file, &kept).unwrap();
    om_drive::verify_run(&m.record.dir, m.record.digest, &f.spec, None).unwrap();

    let plain = drive_width(&f, long_load(), None, "int4-planted");
    std::fs::write(
        plain.record.dir.join(om_drive::run::FILE_WIDTH_SEEDS),
        &kept,
    )
    .unwrap();
    let e = om_drive::verify_run(&plain.record.dir, plain.record.digest, &f.spec, None)
        .unwrap_err()
        .to_string();
    assert!(e.contains("are not the ones"), "{e}");
}

/// Without seeds the policy is its own rules before the wrapped policy's:
/// its text and its digest, version 4 since packet WIDTH-ROWS. Version 3
/// (packet INT-7) selects the older width rule. Both pins include the
/// current lane text, now wrapping SC-1 D4 reuse v4. With reuse v3 they
/// were a4e8457c...68e6 (rows run) and eaacaaa6...beaa (planned width).
/// Version 2 was 04987cf5...8e25.
#[test]
fn the_unseeded_width_policy_has_its_pinned_digest() {
    let inner = om_sched::Policy::rules(&om_sched::FcfsLane);
    let text = om_drive::width::width_rules(inner, None);
    assert_eq!(text, format!("{}{inner}", om_drive::width::WIDTH_OWN_RULES));
    assert!(text.contains("rng seed 1, no seed costs; "));
    let digest = om_sched::policy::policy_digest_of(
        om_drive::width::WIDTH_POLICY_NAME,
        om_drive::width::WIDTH_POLICY_VERSION,
        &text,
        None,
    );
    println!("unseeded width policy digest {digest}");
    assert_eq!(
        digest.to_string(),
        "009afde8b9c7cd9bca79c3efd1785896b8314fbd02200168e52020f4cb261cc4"
    );
    let v3 = om_drive::width::WidthRule::PlannedWidth;
    assert_eq!(
        om_sched::policy::policy_digest_of(
            om_drive::width::WIDTH_POLICY_NAME,
            v3.version(),
            &om_drive::width::width_rules_of(v3, inner, None),
            None,
        )
        .to_string(),
        "858f5bac05a5a8011d78bad3a0fce90c6be5d1e349e825937dfb51d76570e79a"
    );
    let seeded = om_drive::width::width_rules(inner, Some(&seeds(&[(2, 400)])));
    assert!(
        seeded.contains("seed costs in ns per row by width 2=400 read under store key 0909"),
        "{seeded}"
    );
    assert!(!seeded.contains("no seed costs"));
}

#[test]
fn width_seed_bytes_that_are_not_canonical_are_refused() {
    use om_drive::width::WidthSeeds;
    let s = seeds(&[(1, 5), (4, 7)]);
    let good = s.encode();
    assert_eq!(WidthSeeds::decode(&good).unwrap(), s);
    let refused = |bytes: &[u8], why: &str| {
        let e = WidthSeeds::decode(bytes).unwrap_err().to_string();
        assert!(e.contains(why), "{e}");
    };
    refused(&good[..10], "end inside the header");
    refused(&good[..good.len() - 1], "not the stated seeds");
    refused(&seeds(&[]).encode(), "at least one");
    let mut other = good.clone();
    other[0] ^= 1;
    refused(&other, "not a record of width seeds");
    let mut version = good.clone();
    version[20] = 2;
    refused(&version, "another version");
    let mut order = good.clone();
    let at = good.len() - 12;
    order[at..at + 4].copy_from_slice(&1u32.to_le_bytes());
    refused(&order, "ascending");
}

/// A step's cost is filed per row of the rows it held, and a step logged at
/// 0 ns is no measurement.
#[test]
fn width_costs_are_per_row_and_skip_unmeasured_steps() {
    let f = Fixture::new(false);
    let cfg = config(
        &f,
        wide_shape(),
        Mode::Off,
        SchedPolicy::FcfsLaneWidth,
        // Two rows: 800, 400 a row. Four rows: 0, no measurement.
        StepCost::Table(vec![1_000, 800, 1_800, 0]),
        1,
    );
    let m = drive(&f, cfg, long_load(), "int4-per-row").unwrap();
    assert!(m.rows.contains(&2) && m.rows.contains(&4), "{:?}", m.rows);
    let costs = measured_costs(&m);
    assert_eq!(
        (costs.get(&2), costs.get(&4)),
        (Some(&400), None),
        "{costs:?}"
    );
    // Packet INT-7: the prompt steps of the same run are filed apart, at the
    // same table's price for their rows, and are no cost of a width.
    use om_sched::policy::RowKind;
    let all = om_drive::run::row_costs(&m.record.dir, &m.record.manifest).unwrap();
    let prompt_at_2 = all
        .iter()
        .find(|c| c.kind == RowKind::Prompt && c.rows == 2)
        .expect("a prompt step of two rows");
    assert_eq!(prompt_at_2.mean_ns_per_row, 400);
    let decode_steps: u64 = all
        .iter()
        .filter(|c| c.kind == RowKind::Decode)
        .map(|c| c.count)
        .sum();
    let width_steps: u64 = om_drive::run::width_costs(&m.record.dir, &m.record.manifest)
        .unwrap()
        .iter()
        .map(|c| c.count)
        .sum();
    assert_eq!(width_steps, decode_steps);
    assert!(all.iter().all(|c| c.kind != RowKind::Verify), "{all:?}");
}

#[test]
fn seeds_under_another_scheduler_policy_are_refused_at_open() {
    let f = Fixture::new(false);
    let mut cfg = drive_config(&f, wide_shape(), Mode::Off);
    cfg.sched_policy = SchedPolicy::FcfsLane;
    cfg.width_seeds = Some(seeds(&[(1, 1_000)]));
    let e = drive(&f, cfg, Vec::new(), "int4-other-policy")
        .err()
        .expect("opened with seeds no policy reads");
    assert!(
        e.contains("width seeds are read by the width policy only"),
        "{e}"
    );
}
