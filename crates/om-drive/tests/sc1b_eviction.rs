//! Packet SC-1b: the regulator chooses the eviction order, and its ledger
//! scores eviction outcomes, on the CPU reference engine. Step, decision
//! and receipt counts are deterministic; nothing here is a timing, and the
//! reference executor's tokens are not a model's.
//!
//! The trace is a stand-in written for this packet (no recorded agent trace
//! exists: the A-3 corpus is owed), built so that prefix leaves carry hits:
//! shared system prompts with a varied tail every turn, between bursts of
//! one-off prompts. It was written before any policy was run on it, and no
//! constant was changed after.
//!
//! Provenance: written in this repository (2026-12-19, packet SC-1b).

mod common;
use common::*;
use om_drive::{DriveConfig, Driver, SchedPolicy};
use om_ir::regulator::{
    DecisionPoint, EventBody, Happened, Mode, OutcomeSurprise, PlanAction, VictimRule,
};
use om_sched::types::{Request, SchedStats};
use std::collections::BTreeMap;

fn config(f: &Fixture, s: Shape, mode: Mode, policy: SchedPolicy) -> DriveConfig {
    DriveConfig {
        sched_policy: policy,
        pipeline_depth: 1,
        ..drive_config(f, s, mode)
    }
}

/// What one run measured.
struct Measured {
    stats: SchedStats,
    tokens: BTreeMap<u64, Vec<u32>>,
    /// Outcome surprise in Q32.31 raw nats, in ledger order; out-of-range
    /// outcomes are counted apart.
    surprise: Vec<i64>,
    out_of_range: usize,
    asked_again: usize,
    /// Evict decisions: (count, how many chose the default order).
    evict_decisions: (usize, usize),
    record: om_drive::RunRecord,
    _dir: Dir,
}

fn drive(f: &Fixture, cfg: DriveConfig, reqs: Vec<Request>, name: &str) -> Measured {
    let mut d = Driver::open(cfg, &f.spec, f.identity.clone()).unwrap();
    for r in reqs {
        d.submit(r).unwrap();
    }
    while !d.core().is_idle() {
        let rep = d.step().unwrap();
        d.check_conservation().unwrap();
        if let om_drive::StepKind::NoPlan(_) = rep.kind {
            panic!("stalled: {rep:?}");
        }
    }
    let tokens = tokens_of(&d.take_ended());
    let mut surprise = Vec::new();
    let (mut out_of_range, mut asked_again) = (0, 0);
    let (mut decisions, mut default_order) = (0, 0);
    if let Some(log) = d.regulator_log() {
        for r in log.receipts() {
            match &r.body().event {
                EventBody::Outcome(o) => {
                    if o.happened() == Happened::AskedAgain {
                        asked_again += 1;
                    }
                    match o.surprise() {
                        OutcomeSurprise::Nats(n) => surprise.push(n.0),
                        OutcomeSurprise::OutOfRange => out_of_range += 1,
                    }
                }
                EventBody::Decide(b) if b.decision().point() == DecisionPoint::PageResidency => {
                    let options = b.decision().options();
                    if let PlanAction::Evict { .. } = options[0].action() {
                        decisions += 1;
                        // The regulator's own pick: in shadow the proposal,
                        // in acting the choice.
                        let chosen = b.verdict().proposed().unwrap_or(b.verdict().chosen());
                        if let PlanAction::Evict {
                            rule: VictimRule::DefaultOrder,
                            ..
                        } = options[chosen].action()
                        {
                            default_order += 1;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let stats = d.core().stats();
    let dir = Dir::new(name);
    let record = d.finish(&dir.file("run")).unwrap();
    Measured {
        stats,
        tokens,
        surprise,
        out_of_range,
        asked_again,
        evict_decisions: (decisions, default_order),
        record,
        _dir: dir,
    }
}

/// STAND-IN agent trace (not a recording). Three agents, each with a
/// system prompt of 16 tokens (4 pages) that every one of its turns starts
/// with, then a tail of 4 tokens of its own; after each round of the three
/// turns, three one-off prompts of 16 unrelated tokens. Eight rounds. The
/// system prompt's pages gain a prefix hit on every turn after the first,
/// and its last page is a leaf once the turn's tail is evicted, so leaves
/// with hits and leaves without sit side by side among the candidates.
fn agent_trace() -> Vec<Request> {
    let sys = [prompt(911, 16), prompt(912, 16), prompt(913, 16)];
    let mut out = Vec::new();
    let mut id = 0u64;
    for round in 0..8u32 {
        for (a, s) in sys.iter().enumerate() {
            id += 1;
            let mut p = s.clone();
            p.extend(prompt(3000 + 10 * round + a as u32, 4));
            out.push(request(id, p, 4));
        }
        for tool in 0..3u32 {
            id += 1;
            out.push(request(id, prompt(4000 + 10 * round + tool, 16), 4));
        }
    }
    out
}

/// 24 pages, two running, prefix cache on: the three system prompts hold 12
/// pages and one round's one-off prompts 12 more before their replies, so
/// every round evicts.
fn trace_shape() -> Shape {
    Shape {
        pages: 24,
        max_running: 2,
        max_seqs_per_step: 2,
        token_budget: 16,
        prefill_chunk: 8,
        max_waiting: 64,
        prefix_cache: true,
    }
}

fn mean(xs: &[i64]) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    xs.iter().map(|&x| x as f64).sum::<f64>() / xs.len() as f64 / (1u64 << 31) as f64
}

/// H-SC-1b on the stand-in trace: hit tokens and evicted blocks asked again
/// under `fcfs-lazy-lru`, `fcfs-reuse` (version 2, the calibrated estimate)
/// and the regulator acting over `fcfs-reuse`, and the mean outcome
/// surprise of the first and second halves of the ledger.
///
/// MEASURED (2026-12-19, first run of this trace, nothing moved after it).
/// Of 864 prompt tokens, evicted blocks computed again:
///
/// | run | hit tokens | evicted | asked again | mean surprise, 1st / 2nd half of the ledger |
/// |---|---|---|---|---|
/// | `fcfs-lazy-lru` | 212 | 138 | 37 | not scored |
/// | `fcfs-reuse` v2 (calibrated estimate), Off | 248 | 130 | 29 | 0.7554 / 0.4780 nats (106 outcomes) |
/// | the same, regulator acting | 248 | 130 | 29 | the same: reuse order chosen at all 67 decisions |
/// | hand mutant: estimate's order reversed, Off | 280 | 122 | 20 | 0.9719 / 0.4814 (98) |
/// | hand mutant: reversed, regulator acting | 204 | 141 | 39 | 1.2617 / 0.6094 (117); default order chosen at 12 of 22 |
/// | hand mutant: Laplace's rule alone (version 1's order), Off | 292 | 118 | 17 | 1.1968 / 0.4273 (94) |
///
/// The trace does separate the estimate from its reverse, and AGAINST the
/// estimate: the reversed order serves 32 more hit tokens and computes 9
/// fewer blocks again, and version 1's Laplace order beats both. The
/// calibrated estimate improves on LRU (+36 hit tokens, 8 fewer asked
/// again) but is not what does it here. Mean surprise falls from the first
/// half of the ledger to the second in every run, including the reversed
/// one, so falling surprise alone does not show that the ranking helps.
/// Reported as measured; no constant, bucket or window was changed after
/// the first run.
#[test]
fn h_sc_1b_the_regulator_on_a_trace_whose_leaves_carry_hits() {
    let f = Fixture::new(false);
    let lru = drive(
        &f,
        config(&f, trace_shape(), Mode::Off, SchedPolicy::FcfsLazyLru),
        agent_trace(),
        "sc1b-lru",
    );
    let reuse = drive(
        &f,
        config(&f, trace_shape(), Mode::Off, SchedPolicy::FcfsReuse),
        agent_trace(),
        "sc1b-reuse",
    );
    let shadow = drive(
        &f,
        config(&f, trace_shape(), Mode::Shadow, SchedPolicy::FcfsReuse),
        agent_trace(),
        "sc1b-shadow",
    );
    let acting = drive(
        &f,
        config(&f, trace_shape(), Mode::Acting, SchedPolicy::FcfsReuse),
        agent_trace(),
        "sc1b-acting",
    );
    let prompt_tokens: u64 = agent_trace().iter().map(|r| r.prompt.len() as u64).sum();
    let line = |name: &str, m: &Measured| {
        let half = m.surprise.len() / 2;
        format!(
            "{name}: hit_tokens={} evicted={} reasked={} outcomes={} asked_again={} out_of_range={} \
             surprise_first_half={:.4} second_half={:.4} evict_decisions={} chose_default_order={}",
            m.stats.prefix_hit_tokens,
            m.stats.evicted_pages,
            m.stats.evicted_reasked_blocks,
            m.surprise.len() + m.out_of_range,
            m.asked_again,
            m.out_of_range,
            mean(&m.surprise[..half]),
            mean(&m.surprise[half..]),
            m.evict_decisions.0,
            m.evict_decisions.1,
        )
    };
    println!("H-SC-1b stand-in trace, pool 24, prompt tokens {prompt_tokens}");
    println!("{}", line("fcfs-lazy-lru", &lru));
    println!("{}", line("fcfs-reuse off", &reuse));
    println!("{}", line("fcfs-reuse shadow", &shadow));
    println!("{}", line("fcfs-reuse acting", &acting));

    assert!(
        lru.stats.evicted_pages > 0,
        "the pool does not force eviction"
    );
    for m in [&reuse, &shadow, &acting] {
        assert_eq!(m.tokens, lru.tokens, "a request's tokens moved");
        // The ledger holds one outcome per settled eviction.
        assert!(m.surprise.len() + m.out_of_range > 0);
        om_drive::verify_run(&m.record.dir, m.record.digest, &f.spec).unwrap();
    }
    // Shadow changes nothing the scheduler does.
    assert_eq!(shadow.stats, reuse.stats);
    // Off writes no decision; shadow asks.
    assert_eq!(reuse.evict_decisions.0, 0);
    // Over the default order no outcome is scored (the ledger path is the
    // reuse policy's only).
    assert!(lru.surprise.is_empty() && lru.out_of_range == 0);
    let pin = |m: &Measured| {
        (
            m.stats.prefix_hit_tokens,
            m.stats.evicted_pages,
            m.stats.evicted_reasked_blocks,
            m.surprise.len(),
            m.asked_again,
        )
    };
    assert_eq!(
        pin(&lru),
        (212, 138, 37, 0, 0),
        "the measured numbers moved"
    );
    assert_eq!(
        pin(&reuse),
        (248, 130, 29, 106, 29),
        "the measured numbers moved"
    );
    assert_eq!(pin(&acting), pin(&reuse), "the measured numbers moved");
    assert_eq!(acting.evict_decisions, (67, 0));
    assert_eq!(shadow.evict_decisions, (67, 0));
    let half = reuse.surprise.len() / 2;
    assert!(mean(&reuse.surprise[half..]) < mean(&reuse.surprise[..half]));
    // Every outcome's asked-again flag agrees with the core's count.
    assert_eq!(reuse.asked_again as u64, reuse.stats.evicted_reasked_blocks);
}
