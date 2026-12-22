//! Packet SC-2 (`evidence/review/sched-concurrency-r22.txt` D4, H-SC-1 and
//! H-SC-2): the lane policy `fcfs-lane` driven on the CPU reference engine.
//! Step and decision counts are deterministic; nothing here is a timing,
//! and the reference executor's tokens are not a model's.
//!
//! - H-SC-1 re-measured: probe P1 (pool 24, long request first) under
//!   `fcfs-lane`, whose re-admission guard targets P1's measured cause.
//! - H-SC-2: a Fill-and-Squeeze trace written here (LIT-A-SCHED-27's shape,
//!   not its code): one request whose first piece does not fit, shorts
//!   behind it that do, skip-ahead window k = 4.
//! - Mixed lanes: an interactive request behind held background load, and
//!   the background still finishing.
//! - Packet SC-2b (`fcfs-lane` version 2): the same traces re-measured with
//!   numbers preregistered in the report's §7 before the run.
//! - Replay: a run under `fcfs-lane` verifies byte for byte through
//!   `verify_run` in every regulator mode; Off and Shadow write the same
//!   scheduler decisions.
//!
//! Every trace was written before `fcfs-lane` was run on it; no constant of
//! the policy was moved after a run.
//!
//! Provenance: written in this repository (2026-12-19, packet SC-2).

mod common;
use common::*;
use om_drive::{DriveConfig, Driver, SchedPolicy};
use om_ir::regulator::Mode;
use om_sched::record::Decision;
use om_sched::types::{LaneClass, Request, SchedStats};
use std::collections::BTreeMap;

fn config(f: &Fixture, s: Shape, mode: Mode, policy: SchedPolicy, depth: u32) -> DriveConfig {
    DriveConfig {
        sched_policy: policy,
        pipeline_depth: depth,
        ..drive_config(f, s, mode)
    }
}

fn background(mut r: Request) -> Request {
    r.lane.class = LaneClass::BACKGROUND;
    r
}

/// What one run measured.
struct Measured {
    steps: u64,
    stats: SchedStats,
    tokens: BTreeMap<u64, Vec<u32>>,
    /// Per request: steps from its arrival to its first token.
    ttft: BTreeMap<u64, u64>,
    /// Per request: (times preempted, generated tokens discarded).
    victims: BTreeMap<u64, (u64, u64)>,
    /// `AdmittedAhead` records: (request, queue index).
    ahead: Vec<(u64, u32)>,
    /// Requests in the order of their first admission.
    admitted: Vec<u64>,
    /// Per completed step count `t`: how many sequences were running when
    /// step `t + 1` was asked for (after that step's arrivals).
    running_at: BTreeMap<u64, usize>,
    decisions: Vec<u8>,
    record: om_drive::RunRecord,
    _dir: Dir,
}

/// Drives `arrivals` (submitted when the driver has completed that many
/// steps) to idle.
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
    let mut running_at = BTreeMap::new();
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
            // Nothing to run before the next arrival: time passes.
            steps = arrivals[next].0;
            continue;
        }
        running_at.insert(steps, d.core().running_ids().len());
        let rep = d.step().map_err(|e| e.to_string())?;
        d.check_conservation().map_err(|e| e.to_string())?;
        if let om_drive::StepKind::NoPlan(_) = rep.kind {
            return Err(format!("stalled after {steps} steps: {rep:?}"));
        }
        steps += 1;
        for (id, _) in d.take_produced() {
            ttft.entry(id).or_insert(steps - arrived[&id]);
        }
    }
    let tokens = tokens_of(&d.take_ended());
    let mut victims: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
    let mut ahead = Vec::new();
    let mut admitted = Vec::new();
    for r in d.decision_log().receipts() {
        match &r.body().decision {
            Decision::Preempted {
                victim, generated, ..
            } => {
                let e = victims.entry(*victim).or_default();
                e.0 += 1;
                e.1 += u64::from(*generated);
            }
            Decision::AdmittedAhead { request, index, .. } => ahead.push((*request, *index)),
            Decision::Admitted { request, .. } if !admitted.contains(request) => {
                admitted.push(*request)
            }
            _ => {}
        }
    }
    let stats = d.core().stats();
    let decisions = d.decision_log().encode();

    let dir = Dir::new(name);
    let record = d.finish(&dir.file("run")).map_err(|e| e.to_string())?;
    Ok(Measured {
        steps,
        stats,
        tokens,
        ttft,
        victims,
        ahead,
        admitted,
        running_at,
        decisions,
        record,
        _dir: dir,
    })
}

fn at0(reqs: Vec<Request>) -> Vec<(u64, Request)> {
    reqs.into_iter().map(|r| (0, r)).collect()
}

fn solo_tokens(f: &Fixture, s: Shape, r: Request) -> Vec<u32> {
    let id = r.id;
    let m = drive(
        f,
        config(f, s, Mode::Off, SchedPolicy::FcfsLazyLru, 1),
        vec![(0, r)],
        "sc2-solo",
    )
    .unwrap();
    m.tokens[&id].clone()
}

// ------------------------------------------------------------- H-SC-1

/// P1's shape: 4-token pages, three running, token budget 16, prefill chunk
/// 8, no prefix cache.
fn p1_shape(pages: u32) -> Shape {
    Shape {
        pages,
        max_running: 3,
        max_seqs_per_step: 3,
        token_budget: 16,
        prefill_chunk: 8,
        max_waiting: 64,
        prefix_cache: false,
    }
}

fn p1_long_first() -> Vec<Request> {
    std::iter::once(request(1, prompt(1, 60), 24))
        .chain((2..=6).map(|id| request(id, prompt(id as u32, 12), 12)))
        .collect()
}

/// H-SC-1 re-measured under `fcfs-lane` (pass: at most 56 steps, at most 4
/// preemptions, no request preempted more than twice; kill: more than 64
/// steps or a token that differs from the solo run).
///
/// MEASURED, PARTLY MET (2026-12-19, first run; no constant moved after
/// it): 56 steps (fcfs-reuse 59, fcfs-lazy-lru 74) and no request
/// preempted more than twice (fcfs-reuse: the long one 3 times) meet their
/// bounds; 7 preemptions (fcfs-reuse 8) do not meet "at most 4". 166
/// computed tokens thrown away (fcfs-reuse 297, default 541). Every token
/// equals its solo run. The guard stops a re-admitted victim from
/// preempting while its step holds another sequence; the preemptions left
/// are first preemptions of sequences that were never victims before
/// (5 of the 7), which no rule of this packet addresses.
///
/// SC-2b (`fcfs-lane` version 2; predicted before the run, unchanged at
/// 56 / 7 / 2 / 166 from the take order and admission preemption, which
/// read no field P1 sets): diagnosis of the 7 (which grower preempted
/// whom, at which step) found two policy-rule causes. (a) At step 22 a
/// short request preempted the long one (19 pages, 75 computed tokens)
/// because the cheap candidate was protected: version 2 does not take an
/// own-class victim whose expected loss exceeds the grower's while the
/// step holds another sequence. (b) A victim re-admitted when only its
/// first chunk fitted was short again within steps and preempted again
/// (generated 0): version 2 holds a recompute, while anything runs, until
/// its whole prompt fits. Rule (b) was chosen after reading P1's trace,
/// so P1 does not test it independently. MEASURED: 49 steps, 5
/// preemptions, worst 2, 64 computed tokens thrown away; steps and worst
/// meet H-SC-1, 5 > 4 does not. The 5 left are the long request's
/// decodes growing into pages that requests admitted on a first-chunk fit
/// hold: the fit rule admits without reserving for the growth of what
/// runs (the default's lazy admission, by design); no rule of this packet
/// changes it.
///
/// ACTING (after merging SC-1c, `7988336`): `fcfs-lane+regulated` gives 53
/// steps, 1 preemption, 16 computed tokens thrown away, which meets H-SC-1;
/// `fcfs-reuse+regulated` gives the same four numbers on this trace, so the
/// acting result is the regulator's victim choice (SC-1c), not this
/// packet's rules. Tokens equal the Off run's.
#[test]
fn h_sc_1_p1_long_first_at_24_pages_under_fcfs_lane() {
    let f = Fixture::new(false);
    let lane = drive(
        &f,
        config(&f, p1_shape(24), Mode::Off, SchedPolicy::FcfsLane, 1),
        at0(p1_long_first()),
        "sc2-p1-lane",
    )
    .unwrap();
    let worst = lane.victims.values().map(|v| v.0).max().unwrap_or(0);
    println!(
        "H-SC-1 P1 pool 24 long first: fcfs-lane steps={} preemptions={} worst_victim={} preempted_tokens={} victims={:?} ahead={:?} ttft={:?}",
        lane.steps,
        lane.stats.preemptions,
        worst,
        lane.stats.preempted_tokens,
        lane.victims,
        lane.ahead,
        lane.ttft,
    );
    for r in p1_long_first() {
        let id = r.id;
        assert_eq!(
            lane.tokens[&id],
            solo_tokens(&f, p1_shape(24), r),
            "request {id}"
        );
    }
    assert!(lane.steps <= 64, "H-SC-1 killed: {} steps", lane.steps);
    assert!(lane.steps <= 56 && worst <= 2);
    assert!(lane.stats.preemptions > 4, "H-SC-1 now met: update the row");
    assert!(
        lane.stats.preemptions < 7,
        "SC-2b's rules no longer reach P1"
    );
    assert_eq!(lane.stats.preempted_tokens, 64);
    // Acting: the regulator over fcfs-lane (fcfs-lane+regulated), and over
    // fcfs-reuse for comparison, on the same trace.
    let acting = |p, name| {
        drive(
            &f,
            config(&f, p1_shape(24), Mode::Acting, p, 1),
            at0(p1_long_first()),
            name,
        )
        .unwrap()
    };
    let lane_a = acting(SchedPolicy::FcfsLane, "sc2-p1-lane-acting");
    let reuse_a = acting(SchedPolicy::FcfsReuse, "sc2-p1-reuse-acting");
    let worst_of = |m: &Measured| m.victims.values().map(|v| v.0).max().unwrap_or(0);
    println!(
        "H-SC-1 P1 acting: fcfs-lane+regulated steps={} preemptions={} worst={} preempted_tokens={} | fcfs-reuse+regulated steps={} preemptions={} worst={} preempted_tokens={}",
        lane_a.steps,
        lane_a.stats.preemptions,
        worst_of(&lane_a),
        lane_a.stats.preempted_tokens,
        reuse_a.steps,
        reuse_a.stats.preemptions,
        worst_of(&reuse_a),
        reuse_a.stats.preempted_tokens,
    );
    for r in p1_long_first() {
        let id = r.id;
        assert_eq!(lane_a.tokens[&id], lane.tokens[&id], "request {id}");
    }
    assert_eq!(
        (
            lane_a.steps,
            lane_a.stats.preemptions,
            worst_of(&lane_a),
            lane_a.stats.preempted_tokens
        ),
        PIN_P1_ACTING,
        "the measured acting P1 numbers moved"
    );
    assert_eq!(
        (lane.steps, lane.stats.preemptions, worst),
        PIN_P1,
        "the measured P1 numbers moved"
    );
}

const PIN_P1: (u64, u64, u64) = (49, 5, 2);
const PIN_P1_ACTING: (u64, u64, u64, u64) = (53, 1, 1, 16);

// ------------------------------------------------------------- H-SC-2

/// The Fill-and-Squeeze shape: 16 pages of 4 tokens, four running, budget
/// 16, chunk 8, no prefix cache.
fn fs_shape() -> Shape {
    Shape {
        pages: 16,
        max_running: 4,
        max_seqs_per_step: 4,
        token_budget: 16,
        prefill_chunk: 8,
        max_waiting: 64,
        prefix_cache: false,
    }
}

/// Fill: request 1 (prompt 56, 5 new: 15 pages once it decodes) arrives at
/// step 0 and holds 15 of the 16 pages from step 8 until it ends. At step 8
/// the large request 2 (prompt 40, 8 new) arrives: its first piece (8
/// tokens, 2 pages) does not fit in the one free page. Behind it four
/// shorts (prompt 3, 1 new: one page each) that do. With `large` false the
/// large request is absent.
fn fill_and_squeeze(large: bool) -> Vec<(u64, Request)> {
    let mut out = vec![(0, request(1, prompt(1, 56), 5))];
    if large {
        out.push((8, request(2, prompt(2, 40), 8)));
    }
    for id in 3..=6u64 {
        out.push((8, request(id, prompt(id as u32, 3), 1)));
    }
    out
}

/// H-SC-2: at k = 4 the shorts' TTFT under `fcfs-lane` is within 2 steps of
/// their TTFT with the large request absent; under FCFS (`fcfs-reuse`, the
/// default's admission) the large request holds them.
#[test]
fn h_sc_2_fill_and_squeeze_shorts_skip_the_held_large_request() {
    assert_eq!(om_sched::policy::SKIP_AHEAD_WINDOW, 4);
    let f = Fixture::new(false);
    let run = |p, large, name| {
        drive(
            &f,
            config(&f, fs_shape(), Mode::Off, p, 1),
            fill_and_squeeze(large),
            name,
        )
        .unwrap()
    };
    let lane = run(SchedPolicy::FcfsLane, true, "sc2-fs-lane");
    let lane_absent = run(SchedPolicy::FcfsLane, false, "sc2-fs-lane-absent");
    let fcfs = run(SchedPolicy::FcfsReuse, true, "sc2-fs-fcfs");
    let fcfs_absent = run(SchedPolicy::FcfsReuse, false, "sc2-fs-fcfs-absent");
    let shorts = |m: &Measured| (3..=6u64).map(|id| m.ttft[&id]).collect::<Vec<_>>();
    println!(
        "H-SC-2 shorts ttft: fcfs-lane {:?} (absent {:?}) ahead={:?} | fcfs {:?} (absent {:?}) | large ttft lane {} fcfs {} | steps lane {} fcfs {}",
        shorts(&lane),
        shorts(&lane_absent),
        lane.ahead,
        shorts(&fcfs),
        shorts(&fcfs_absent),
        lane.ttft[&2],
        fcfs.ttft[&2],
        lane.steps,
        fcfs.steps,
    );
    // The trace is what it says: the large request's first piece did not
    // fit when it arrived (it was held), and the shorts were admitted
    // ahead of it.
    assert!(lane.ttft[&2] > 1, "the large request was not held");
    assert!(lane.ahead.iter().any(|&(r, _)| (3..=6).contains(&r)));
    assert_eq!(lane.tokens, fcfs.tokens, "a request's tokens moved");
    for id in 3..=6u64 {
        assert!(
            lane.ttft[&id] <= lane_absent.ttft[&id] + 2,
            "H-SC-2 not met for request {id}: {} against {} absent",
            lane.ttft[&id],
            lane_absent.ttft[&id]
        );
        assert!(fcfs.ttft[&id] >= fcfs_absent.ttft[&id]);
    }
    // FCFS holds them for the large request's whole wait: none is admitted
    // before it. Under fcfs-lane the three shorts that arrive while it is
    // held are admitted ahead of it (index 1: the large one in front);
    // the fourth comes after the fill ended and the large one ran.
    let pos = |m: &Measured, id| m.admitted.iter().position(|&r| r == id).unwrap();
    for id in 3..=6u64 {
        assert!(pos(&fcfs, 2) < pos(&fcfs, id), "FCFS admitted {id} first");
    }
    assert_eq!(lane.ahead, vec![(3, 1), (4, 1), (5, 1)]);
    assert_eq!(
        (
            <[u64; 4]>::try_from(shorts(&lane)).unwrap(),
            <[u64; 4]>::try_from(shorts(&fcfs)).unwrap(),
            lane.ttft[&2],
            fcfs.ttft[&2]
        ),
        PIN_FS,
        "the measured H-SC-2 numbers moved"
    );
}

const PIN_FS: ([u64; 4], [u64; 4], u64, u64) = ([1, 2, 3, 4], [4, 4, 5, 5], 8, 8);

// ------------------------------------------------------------ mixed lanes

/// 32 pages of 4 tokens, six running, budget 16, chunk 8, no prefix cache.
fn mixed_shape() -> Shape {
    Shape {
        pages: 32,
        max_running: 6,
        max_seqs_per_step: 6,
        token_budget: 16,
        prefill_chunk: 8,
        max_waiting: 64,
        prefix_cache: false,
    }
}

/// Background load: eight background requests (prompt 24, 8 new: 8 pages
/// each at their end) at step 0, more than the pool holds at once. At step
/// 6 one interactive request (prompt 8, 4 new: 3 pages) arrives behind
/// them. With `load` false the background is absent.
fn mixed(load: bool) -> Vec<(u64, Request)> {
    let mut out = Vec::new();
    if load {
        for id in 1..=8u64 {
            out.push((0, background(request(id, prompt(id as u32, 24), 8))));
        }
    }
    out.push((6, request(20, prompt(20, 8), 4)));
    out
}

/// The stated bound (packet SC-2b): an interactive request arriving behind
/// background load gets its first token within 1 + 2 = 3 steps of its
/// arrival (the load-absent value plus 2). Background still finishes with
/// its tokens and the interactive request is never the victim.
///
/// SC-2 (version 1) measured 5 with the bound read as load-absent plus
/// slot wait (2 steps); the account below is kept as it was.
///
/// MEASURED, BOUND NOT MET (2026-12-19, first run): first token 5 steps
/// after arrival against 1 with the load absent and 13 under `fcfs-reuse`
/// (FCFS). Of the 4 extra steps, 2 are the wait for a slot and pages (the
/// bound allows these). The other 2 are not admission: once admitted, the
/// request's 8-token prompt is split 5 + 3 across two steps because the
/// step's token budget goes first to every decode and then to prefills in
/// admission order, and the background sequences were admitted earlier.
/// Class order inside a step (the take order) is fixed structure of the
/// core, not a decision point of this packet; it is owed.
///
/// SC-2b, MEASURED, BOUND MET (`fcfs-lane` version 2, predicted <= 3,
/// expected 1, before the run): first token 1 step after arrival, equal to
/// the load-absent run (FCFS 13). The interactive request took the slot of
/// a running background request (admission preemption, by expected loss),
/// was offered the step's budget first (take order) and its 8-token prompt
/// ran in one piece. Two background sequences were preempted (each once,
/// 0 generated tokens lost); all eight finished with their tokens.
#[test]
fn an_interactive_request_behind_background_load_is_not_held_by_it() {
    let f = Fixture::new(false);
    let run = |p, load, name| {
        drive(
            &f,
            config(&f, mixed_shape(), Mode::Off, p, 1),
            mixed(load),
            name,
        )
        .unwrap()
    };
    let lane = run(SchedPolicy::FcfsLane, true, "sc2-mixed-lane");
    let absent = run(SchedPolicy::FcfsLane, false, "sc2-mixed-absent");
    let fcfs = run(SchedPolicy::FcfsReuse, true, "sc2-mixed-fcfs");
    println!(
        "mixed lanes: interactive ttft fcfs-lane {} (absent {}) fcfs-reuse {} | steps lane {} fcfs {} | ahead {:?} | preemptions lane {} victims {:?}",
        lane.ttft[&20],
        absent.ttft[&20],
        fcfs.ttft[&20],
        lane.steps,
        fcfs.steps,
        lane.ahead,
        lane.stats.preemptions,
        lane.victims,
    );
    // Every slot was held when it arrived: the slot it ran in was taken.
    let max = mixed_shape().max_running as usize;
    assert_eq!(lane.running_at[&6], max);
    // The bound: 1 + 2 steps.
    assert!(
        lane.ttft[&20] <= absent.ttft[&20] + 2,
        "the stated bound does not hold: {} against {} absent",
        lane.ttft[&20],
        absent.ttft[&20]
    );
    assert!(lane.ttft[&20] < fcfs.ttft[&20]);
    // Only background sequences lost a slot or pages, each at most
    // OVERTAKE_LIMIT times.
    assert!(lane
        .victims
        .iter()
        .all(|(&id, &(n, _))| (1..=8).contains(&id)
            && n <= u64::from(om_sched::policy::OVERTAKE_LIMIT)));
    // No starvation: every background request finished, with its tokens.
    for id in 1..=8u64 {
        assert_eq!(lane.tokens[&id], fcfs.tokens[&id], "request {id}");
    }
    assert_eq!(lane.tokens.len(), 9);
    // The interactive request is never the victim while background runs.
    assert!(!lane.victims.contains_key(&20));
    assert_eq!(
        (lane.ttft[&20], absent.ttft[&20], fcfs.ttft[&20]),
        PIN_MIXED,
        "the measured mixed-lane numbers moved"
    );
}

const PIN_MIXED: (u64, u64, u64) = (1, 1, 13);

// --------------------------------------------------------------- replay

/// A run under `fcfs-lane` with mixed lanes, skip-ahead and preemption
/// verifies byte for byte in every regulator mode through `verify_run`; Off
/// and Shadow name `fcfs-lane`'s digest and write the same scheduler
/// decisions; Acting names `fcfs-lane+regulated`.
#[test]
fn a_run_under_fcfs_lane_replays_byte_for_byte_in_every_mode() {
    let f = Fixture::new(false);
    let mut arrivals = mixed(true);
    arrivals.extend(fill_and_squeeze(true).into_iter().map(|(at, mut r)| {
        r.id += 100;
        (at + 2, r)
    }));
    let mut decisions = Vec::new();
    for mode in [Mode::Off, Mode::Shadow, Mode::Acting] {
        let m = drive(
            &f,
            config(&f, mixed_shape(), mode, SchedPolicy::FcfsLane, 2),
            arrivals.clone(),
            "sc2-replay",
        )
        .unwrap();
        assert!(!m.ahead.is_empty(), "{mode:?}: nothing was admitted ahead");
        om_drive::verify_run(&m.record.dir, m.record.digest, &f.spec, None)
            .unwrap_or_else(|e| panic!("{mode:?}: {e}"));
        let lane_digest = om_sched::policy::policy_digest(&om_sched::FcfsLane);
        if mode == Mode::Acting {
            assert_ne!(m.record.manifest.sched_policy, lane_digest);
        } else {
            assert_eq!(m.record.manifest.sched_policy, lane_digest, "{mode:?}");
        }
        decisions.push(m.decisions);
    }
    assert_eq!(
        decisions[0], decisions[1],
        "shadow changed the scheduler's decisions"
    );
}
