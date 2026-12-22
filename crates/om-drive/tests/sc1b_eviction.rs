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
    DecisionPoint, EventBody, Happened, Mode, OutcomeSurprise, PlanAction, Predictor, VictimRule,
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
    /// Scored outcomes: per predictor (Laplace, cells), the surprise of each
    /// in Q32.31 raw nats in ledger order (`None` out of range).
    surprise: [Vec<Option<i64>>; 2],
    asked_again: usize,
    /// Evict decisions in order: (the rule the regulator picked, the
    /// predictor it priced with, as selected from the scores before it).
    evicts: Vec<(VictimRule, Predictor)>,
    record: om_drive::RunRecord,
    _dir: Dir,
}

/// The selection rule of `fcfs-reuse+regulated` version 3, recomputed from
/// the receipts: fewer out-of-range outcomes, then the lesser sum, ties to
/// Laplace.
fn selected(acc: &[(u64, i128); 2]) -> Predictor {
    if acc[1] < acc[0] {
        Predictor::Cells
    } else {
        Predictor::Laplace
    }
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
    let mut surprise: [Vec<Option<i64>>; 2] = [Vec::new(), Vec::new()];
    let mut asked_again = 0;
    let mut acc = [(0u64, 0i128); 2];
    let mut evicts = Vec::new();
    if let Some(log) = d.regulator_log() {
        for r in log.receipts() {
            match &r.body().event {
                EventBody::Scored(o) => {
                    if o.happened() == Happened::AskedAgain {
                        asked_again += 1;
                    }
                    for l in o.scores() {
                        let i = usize::from(l.predictor.tag() - 1);
                        match l.surprise {
                            OutcomeSurprise::Nats(n) => {
                                surprise[i].push(Some(n.0));
                                acc[i].1 += i128::from(n.0);
                            }
                            OutcomeSurprise::OutOfRange => {
                                surprise[i].push(None);
                                acc[i].0 += 1;
                            }
                        }
                    }
                }
                EventBody::Decide(b) if b.decision().point() == DecisionPoint::PageResidency => {
                    let options = b.decision().options();
                    if let PlanAction::Evict { .. } = options[0].action() {
                        // The regulator's own pick: in shadow the proposal,
                        // in acting the choice.
                        let chosen = b.verdict().proposed().unwrap_or(b.verdict().chosen());
                        if let PlanAction::Evict { rule, .. } = options[chosen].action() {
                            evicts.push((rule, selected(&acc)));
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
        asked_again,
        evicts,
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

fn mean(xs: &[Option<i64>]) -> String {
    let finite: Vec<i64> = xs.iter().flatten().copied().collect();
    let inf = xs.len() - finite.len();
    if finite.is_empty() {
        return format!("- ({inf} out of range)");
    }
    let m =
        finite.iter().map(|&x| x as f64).sum::<f64>() / finite.len() as f64 / (1u64 << 31) as f64;
    if inf == 0 {
        format!("{m:.4}")
    } else {
        format!("{m:.4} (+{inf} out of range)")
    }
}

fn line(name: &str, m: &Measured) -> String {
    let n = m.surprise[0].len();
    let h = n / 2;
    let e = m.evicts.len() / 2;
    let count =
        |xs: &[(VictimRule, Predictor)], p: Predictor| xs.iter().filter(|x| x.1 == p).count();
    let rules = |xs: &[(VictimRule, Predictor)]| {
        let mut c = BTreeMap::new();
        for x in xs {
            *c.entry(format!("{:?}", x.0)).or_insert(0) += 1;
        }
        c
    };
    format!(
        "{name}: hit_tokens={} evicted={} reasked={} outcomes={n} asked_again={} \
         laplace surprise 1st/2nd half={} / {} cells={} / {} \
         evict decisions={} selected laplace/cells 1st half={}/{} 2nd half={}/{} rules picked={:?}",
        m.stats.prefix_hit_tokens,
        m.stats.evicted_pages,
        m.stats.evicted_reasked_blocks,
        m.asked_again,
        mean(&m.surprise[0][..h]),
        mean(&m.surprise[0][h..]),
        mean(&m.surprise[1][..h]),
        mean(&m.surprise[1][h..]),
        m.evicts.len(),
        count(&m.evicts[..e], Predictor::Laplace),
        count(&m.evicts[..e], Predictor::Cells),
        count(&m.evicts[e..], Predictor::Laplace),
        count(&m.evicts[e..], Predictor::Cells),
        rules(&m.evicts),
    )
}

/// The counts a run is pinned on: (prefix hit tokens, evicted pages,
/// evicted blocks asked again, scored outcomes, evict decisions, the
/// selection laplace/cells over the first and second half of those
/// decisions, decisions whose rule was Laplace's order).
type Pin = (u64, u64, u64, usize, usize, [usize; 4], usize);

fn pin(m: &Measured) -> Pin {
    let e = m.evicts.len() / 2;
    let n = |xs: &[(VictimRule, Predictor)], p| xs.iter().filter(|x| x.1 == p).count();
    (
        m.stats.prefix_hit_tokens,
        m.stats.evicted_pages,
        m.stats.evicted_reasked_blocks,
        m.surprise[0].len(),
        m.evicts.len(),
        [
            n(&m.evicts[..e], Predictor::Laplace),
            n(&m.evicts[..e], Predictor::Cells),
            n(&m.evicts[e..], Predictor::Laplace),
            n(&m.evicts[e..], Predictor::Cells),
        ],
        m.evicts
            .iter()
            .filter(|x| x.0 == VictimRule::LaplaceOrder)
            .count(),
    )
}

/// The four runs of one trace: `fcfs-lazy-lru`, and `fcfs-reuse` Off,
/// Shadow and Acting.
fn four(f: &Fixture, shape: Shape, reqs: fn() -> Vec<Request>, tag: &str) -> [Measured; 4] {
    let run = |mode, policy, name: &str| {
        drive(
            f,
            config(f, shape, mode, policy),
            reqs(),
            &format!("{tag}-{name}"),
        )
    };
    [
        run(Mode::Off, SchedPolicy::FcfsLazyLru, "lru"),
        run(Mode::Off, SchedPolicy::FcfsReuse, "off"),
        run(Mode::Shadow, SchedPolicy::FcfsReuse, "shadow"),
        run(Mode::Acting, SchedPolicy::FcfsReuse, "acting"),
    ]
}

fn check(f: &Fixture, ms: &[Measured; 4]) {
    let [lru, off, shadow, acting] = ms;
    for m in [off, shadow, acting] {
        assert_eq!(m.tokens, lru.tokens, "a request's tokens moved");
        om_drive::verify_run(&m.record.dir, m.record.digest, &f.spec, None).unwrap();
        // Every settled eviction is scored under both predictors.
        assert_eq!(m.surprise[0].len(), m.surprise[1].len());
        assert_eq!(m.asked_again as u64, m.stats.evicted_reasked_blocks);
    }
    assert_eq!(shadow.stats, off.stats, "shadow changed the scheduler");
    assert!(off.evicts.is_empty(), "Off asked the regulator");
    assert!(
        lru.surprise[0].is_empty(),
        "the default order scored outcomes"
    );
}

/// H-SC-1b and SC-1c on the stand-in trace: hit tokens and evicted blocks
/// asked again under `fcfs-lazy-lru` and `fcfs-reuse` version 3 (Laplace's
/// order) Off, Shadow and with the regulator acting, the mean surprise of
/// each predictor over the two halves of the ledger, and the predictor the
/// selection held at the evict decisions of each half.
///
/// Measured (864 prompt tokens; hit tokens / evicted pages / evicted blocks
/// asked again):
///
/// | run                         | hit | evicted | reasked |
/// |-----------------------------|-----|---------|---------|
/// | fcfs-lazy-lru               | 212 | 138     | 37      |
/// | fcfs-reuse v1 (Laplace)     | 292 | 118     | 17      |
/// | fcfs-reuse v2 (cells)       | 248 | 130     | 29      |
/// | v2's cells reversed (mutant)| 280 | 122     | 20      |
/// | fcfs-reuse v3 Off, Shadow   | 292 | 118     | 17      |
/// | fcfs-reuse v3 Acting        | 300 | 116     | 15      |
///
/// The v1, v2 and reversed rows are from packet SC-1b (v1 is v3 Off). In
/// v3 Acting the selection held Laplace at 21 of the first 36 evict
/// decisions and at all 36 of the second; in Shadow (the regulator
/// proposing, the scheduler on Laplace's order) at 13 of 35, then 31 of 36.
#[test]
fn h_sc_1b_the_regulator_on_a_trace_whose_leaves_carry_hits() {
    let f = Fixture::new(false);
    let ms = four(&f, trace_shape(), agent_trace, "sc1c");
    println!(
        "SC-1b stand-in trace, pool 24, prompt tokens {}",
        agent_trace().iter().map(|r| r.prompt.len()).sum::<usize>()
    );
    for (name, m) in [
        "fcfs-lazy-lru",
        "fcfs-reuse v3 off",
        "fcfs-reuse v3 shadow",
        "fcfs-reuse v3 acting",
    ]
    .iter()
    .zip(&ms)
    {
        println!("{}", line(name, m));
    }
    check(&f, &ms);
    let [lru, off, shadow, acting] = &ms;
    assert_eq!(pin(lru), (212, 138, 37, 0, 0, [0; 4], 0));
    assert_eq!(pin(off), (292, 118, 17, 94, 0, [0; 4], 0));
    assert_eq!(pin(shadow), (292, 118, 17, 94, 71, [13, 22, 31, 5], 44));
    assert_eq!(pin(acting), (300, 116, 15, 92, 72, [21, 15, 36, 0], 58));
}

/// SC-1c: the SC-1 stand-in trace (two agents, 16-token prefixes, 8-token
/// tails, three one-off prompts a round, six rounds) under the same four
/// runs.
#[test]
fn sc_1c_on_the_sc1_stand_in_trace() {
    fn sc1_trace() -> Vec<Request> {
        let sys = [prompt(901, 16), prompt(902, 16)];
        let mut out = Vec::new();
        let mut id = 0u64;
        for round in 0..6u32 {
            for (a, s) in sys.iter().enumerate() {
                id += 1;
                let mut p = s.clone();
                p.extend(prompt(1000 + 10 * round + a as u32, 8));
                out.push(request(id, p, 4));
            }
            for tool in 0..3u32 {
                id += 1;
                out.push(request(id, prompt(2000 + 10 * round + tool, 16), 4));
            }
        }
        out
    }
    let f = Fixture::new(false);
    let ms = four(&f, trace_shape(), sc1_trace, "sc1c-sc1");
    for (name, m) in [
        "fcfs-lazy-lru",
        "fcfs-reuse v3 off",
        "fcfs-reuse v3 shadow",
        "fcfs-reuse v3 acting",
    ]
    .iter()
    .zip(&ms)
    {
        println!("SC-1 trace {}", line(name, m));
    }
    check(&f, &ms);
    let [lru, off, shadow, acting] = &ms;
    assert_eq!(pin(lru), (136, 88, 6, 0, 0, [0; 4], 0));
    assert_eq!(pin(off), (160, 82, 0, 58, 0, [0; 4], 0));
    assert_eq!(pin(shadow), (160, 82, 0, 58, 8, [4, 0, 4, 0], 8));
    assert_eq!(pin(acting), (160, 82, 0, 58, 8, [4, 0, 4, 0], 8));
}

/// SC-1c: probe P1 (pool 24, long request first, no prefix cache).
#[test]
fn sc_1c_on_p1() {
    fn p1() -> Vec<Request> {
        std::iter::once(request(1, prompt(1, 60), 24))
            .chain((2..=6).map(|id| request(id, prompt(id as u32, 12), 12)))
            .collect()
    }
    let shape = Shape {
        pages: 24,
        max_running: 3,
        max_seqs_per_step: 3,
        token_budget: 16,
        prefill_chunk: 8,
        max_waiting: 64,
        prefix_cache: false,
    };
    let f = Fixture::new(false);
    let ms = four(&f, shape, p1, "sc1c-p1");
    for (name, m) in [
        "fcfs-lazy-lru",
        "fcfs-reuse v3 off",
        "fcfs-reuse v3 shadow",
        "fcfs-reuse v3 acting",
    ]
    .iter()
    .zip(&ms)
    {
        println!(
            "P1 {} steps-free: preemptions={} preempted_tokens={}",
            line(name, m),
            m.stats.preemptions,
            m.stats.preempted_tokens
        );
    }
    check(&f, &ms);
    let p = |m: &Measured| (m.stats.preemptions, m.stats.preempted_tokens, pin(m));
    let none = (0, 0, 0, 0, 0, [0; 4], 0);
    assert_eq!(p(&ms[0]), (24, 541, none));
    assert_eq!(p(&ms[1]), (8, 297, none));
    assert_eq!(p(&ms[2]), (8, 297, none));
    // The preemption option of SC-1 acting; SC-1c does not touch it.
    assert_eq!(p(&ms[3]), (1, 16, none));
}
