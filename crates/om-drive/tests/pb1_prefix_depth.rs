//! Packet PB-1: the prefix-depth challenger `fcfs-prefix-depth` driven on
//! the CPU reference engine, beside `fcfs-reuse` (the same rules without
//! the depth term: the ablation) and `fcfs-lazy-lru` (the floor). Step,
//! token and eviction counts are deterministic; nothing here is a timing,
//! and the reference executor's tokens are not a model's.
//!
//! PR-SCHED-4 (ONE_MIND.md §6) is the preregistration. Until it is frozen
//! by someone other than its author, nothing here reads an outcome: the
//! tests below check only that the sitting can measure what the block asks
//! (the pool forces eviction, the challenger's evictions differ from
//! `fcfs-reuse`'s, every request's tokens are equal in every arm, every run
//! replays, the counters agree with one another). The outcome counts are
//! printed, and written to `$OM_PB1_OUT` when it is set, only when
//! `OM_PB1_READ=1`: the sitting after the freeze. The SHA-256 of the rows,
//! which says nothing of them, is printed in every run (and written to
//! `$OM_PB1_DIGEST`), so two machines can be shown to give the same rows
//! before anyone reads them.
//!
//! The two traces are SYNTHETIC (no recorded agent trace exists: the A-3
//! corpus is owed) and were written before any arm ran on them:
//!
//! - Trace A, long shared prefixes: three agents, each with a 24-token
//!   system prefix every one of its turns starts with, 8 tokens of its own
//!   per turn; two one-off 12-token tool requests a round; eight rounds;
//!   24 pages. Where the challenger's author expects it to win.
//! - Trace B, hot short prompts beside one-off long documents: an 8-token
//!   and a 12-token prompt asked whole every round, and one 40-token
//!   document per round, never asked again; eight rounds; 20 pages. Where
//!   the audit of 2026-12-27 expects it to lose (a stale deep leaf
//!   outranks a hot shallow one).
//!
//! Provenance: written in this repository (2026-12-27, packet PB-1).

mod common;
use common::*;
use om_drive::{DraftLane, DraftLength, DraftSource, DriveConfig, Driver, EngineSpec, SchedPolicy};
use om_regulator::ir::regulator::Mode;
use om_sched::record::{Decision, VictimOutcome};
use om_sched::types::{Request, SchedStats};
use std::collections::BTreeMap;

/// What one run measured.
struct Measured {
    steps: u64,
    stats: SchedStats,
    tokens: BTreeMap<u64, Vec<u32>>,
    /// The evicted pages' chain hashes, in decision order.
    victims: Vec<[u8; 32]>,
    record: om_drive::RunRecord,
    _dir: Dir,
}

fn drive(
    f: &Fixture,
    cfg: DriveConfig,
    spec: &EngineSpec,
    reqs: &[Request],
    name: &str,
) -> Result<Measured, String> {
    let mut d = Driver::open(cfg, spec, f.identity.clone()).map_err(|e| e.to_string())?;
    for r in reqs {
        d.submit(r.clone()).map_err(|e| e.to_string())?;
    }
    let mut steps = 0;
    while !d.core().is_idle() {
        let rep = d.step().map_err(|e| e.to_string())?;
        d.check_conservation().map_err(|e| e.to_string())?;
        if let om_drive::StepKind::NoPlan(_) = rep.kind {
            return Err(format!("stalled after {steps} steps: {rep:?}"));
        }
        steps += 1;
    }
    let tokens = tokens_of(&d.take_ended());
    let mut victims = Vec::new();
    for r in d.decision_log().unwrap().receipts() {
        if let Decision::Evicted { victims: v, .. } = &r.body().decision {
            victims.extend(
                v.iter()
                    .filter(|x| x.outcome == VictimOutcome::Evicted)
                    .map(|x| x.hash),
            );
        }
    }
    let stats = d.core().stats();
    let dir = Dir::new(name);
    let record = d.finish(&dir.file("run")).map_err(|e| e.to_string())?;
    Ok(Measured {
        steps,
        stats,
        tokens,
        victims,
        record,
        _dir: dir,
    })
}

// ------------------------------------------------------------ the traces

/// Trace A (see the module head). Request ids from 1, in submit order.
fn trace_a() -> Vec<Request> {
    let sys: Vec<Vec<u32>> = (0..3u32).map(|a| prompt(10 + a, 24)).collect();
    let mut out = Vec::new();
    let mut id = 0u64;
    for round in 0..8u32 {
        for (a, s) in sys.iter().enumerate() {
            id += 1;
            let mut p = s.clone();
            p.extend(prompt(20 + 3 * round + a as u32, 8));
            out.push(request(id, p, 4));
        }
        for tool in 0..2u32 {
            id += 1;
            out.push(request(id, prompt(60 + 2 * round + tool, 12), 4));
        }
    }
    out
}

/// Trace B (see the module head).
fn trace_b() -> Vec<Request> {
    let hot = [prompt(100, 8), prompt(101, 12)];
    let mut out = Vec::new();
    let mut id = 0u64;
    for round in 0..8u32 {
        id += 1;
        out.push(request(id, hot[0].clone(), 4));
        id += 1;
        out.push(request(id, prompt(120 + round, 40), 4));
        id += 1;
        out.push(request(id, hot[1].clone(), 4));
    }
    out
}

fn shape(pages: u32) -> Shape {
    Shape {
        pages,
        max_running: 2,
        max_seqs_per_step: 2,
        token_budget: 16,
        prefill_chunk: 8,
        max_waiting: 64,
        prefix_cache: true,
    }
}

/// The traces of PR-SCHED-4: name, requests, pool.
fn traces() -> [(&'static str, Vec<Request>, u32); 2] {
    [("A", trace_a(), 24), ("B", trace_b(), 20)]
}

/// The arms of PR-SCHED-4, in the order a row lists them.
const ARMS: [SchedPolicy; 3] = [
    SchedPolicy::FcfsLazyLru,
    SchedPolicy::FcfsReuse,
    SchedPolicy::FcfsPrefixDepth,
];

/// The first eviction at which two runs' victims differ, if any.
fn first_divergence(a: &[[u8; 32]], b: &[[u8; 32]]) -> Option<usize> {
    let n = a.len().min(b.len());
    (0..n)
        .find(|&i| a[i] != b[i])
        .or((a.len() != b.len()).then_some(n))
}

fn reading() -> bool {
    std::env::var("OM_PB1_READ").as_deref() == Ok("1")
}

/// One TSV row of the outcome counts. Printed and written only in a read.
fn row(fixture: &str, trace: &str, prompt_tokens: u64, arm: SchedPolicy, m: &Measured) -> String {
    let s = &m.stats;
    format!(
        "{fixture}\t{trace}\t{}\t{prompt_tokens}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        arm.name(),
        s.prefix_hit_tokens,
        s.prefill_tokens,
        s.evicted_pages,
        s.evicted_reasked_blocks,
        s.evicted_depth_sum,
        s.evicted_hit_pages,
        s.preemptions,
        s.preempted_tokens,
        m.steps,
    )
}

const HEADER: &str = "fixture\ttrace\tarm\tprompt_tokens\tprefix_hit_tokens\tprefill_tokens\tevicted_pages\tevicted_reasked_blocks\tevicted_depth_sum\tevicted_hit_pages\tpreemptions\tpreempted_tokens\tsteps";

// ------------------------------------------------------------ the sitting

/// PR-SCHED-4's arms on both traces and both fixtures, regulator off. What
/// this asserts is the block's parity gate and the mechanism it needs; it
/// reads no outcome. In a read (`OM_PB1_READ=1`) it also prints the outcome
/// rows, and writes them to `$OM_PB1_OUT` when that is set.
#[test]
fn pr_sched_4_arms_evict_differ_and_keep_every_token() {
    let mut rows = vec![HEADER.to_string()];
    for recurrent in [false, true] {
        let f = Fixture::new(recurrent);
        let fixture = if recurrent { "hgdn" } else { "dense" };
        for (trace, reqs, pages) in traces() {
            let prompt_tokens: u64 = reqs.iter().map(|r| r.prompt.len() as u64).sum();
            let runs: Vec<(SchedPolicy, Measured)> = ARMS
                .iter()
                .map(|&p| {
                    let name = format!("pb1-{fixture}-{trace}-{}", p.name());
                    let m = drive(
                        &f,
                        config(&f, shape(pages), Mode::Off, p, 1),
                        &f.spec,
                        &reqs,
                        &name,
                    )
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                    (p, m)
                })
                .collect();
            let by = |p: SchedPolicy| &runs.iter().find(|(q, _)| *q == p).unwrap().1;
            let (lru, reuse, depth) = (
                by(SchedPolicy::FcfsLazyLru),
                by(SchedPolicy::FcfsReuse),
                by(SchedPolicy::FcfsPrefixDepth),
            );
            // Parity: every request's tokens in every arm are the floor's.
            assert_eq!(
                reuse.tokens, lru.tokens,
                "{fixture} {trace}: fcfs-reuse moved a token"
            );
            assert_eq!(
                depth.tokens, lru.tokens,
                "{fixture} {trace}: the challenger moved a token"
            );
            assert_eq!(
                lru.tokens.len(),
                reqs.len(),
                "{fixture} {trace}: a request did not end"
            );
            for (p, m) in &runs {
                let s = &m.stats;
                // The pool forces eviction in every arm.
                assert!(
                    s.evicted_pages > 0,
                    "{fixture} {trace} {}: no eviction",
                    p.name()
                );
                // The counters agree with one another and with the log.
                assert_eq!(
                    s.evicted_pages,
                    m.victims.len() as u64,
                    "{fixture} {trace} {}",
                    p.name()
                );
                assert!(s.evicted_hit_pages <= s.evicted_pages);
                assert!(s.evicted_reasked_blocks <= s.evicted_pages);
                assert!(s.prefix_hit_tokens <= prompt_tokens);
                // The run replays byte for byte from its logs.
                om_drive::verify_run(&m.record.dir, m.record.digest, &f.spec, None)
                    .unwrap_or_else(|e| panic!("{fixture} {trace} {}: {e}", p.name()));
                rows.push(row(fixture, trace, prompt_tokens, *p, m));
            }
            // The record names the challenger by its own digest.
            assert_eq!(
                depth.record.manifest.sched_policy,
                om_sched::policy::policy_digest(&om_sched::policy::FcfsPrefixDepth),
                "{fixture} {trace}"
            );
            // The ablation has something to measure: the depth term changes
            // which pages go. Where it does not, the trace measures nothing
            // and the block calls that trace void; here that is a failure of
            // the sitting's design, seen before the freeze.
            assert!(
                first_divergence(&depth.victims, &reuse.victims).is_some(),
                "{fixture} {trace}: the challenger evicted exactly what fcfs-reuse evicted"
            );
        }
    }
    // The rows' digest says nothing of what they hold, so it is printed in
    // every run, and written to `$OM_PB1_DIGEST` when that is set: the gate's
    // "the same rows on Linux and on the M1" is checked by it before the
    // freeze without reading a row.
    let text = rows.join("\n") + "\n";
    let digest = {
        use sha2::{Digest, Sha256};
        om_ir::digest::hex(&Sha256::digest(text.as_bytes()))
    };
    println!("PR-SCHED-4 rows sha256 {digest}");
    if let Ok(path) = std::env::var("OM_PB1_DIGEST") {
        std::fs::write(&path, format!("{digest}\n")).unwrap_or_else(|e| panic!("{path}: {e}"));
    }
    if reading() {
        println!("PR-SCHED-4 read\n{text}");
        if let Ok(path) = std::env::var("OM_PB1_OUT") {
            std::fs::write(&path, &text).unwrap_or_else(|e| panic!("{path}: {e}"));
        }
    }
}

// ----------------------------------------------------- replay and refusal

/// The lane spec of `tests/lane.rs`: drafts from the request itself.
fn lane_spec(f: &Fixture) -> EngineSpec {
    EngineSpec {
        draft: Some(DraftLane {
            length: DraftLength::MatchLength,
            source: DraftSource::Session,
            efe_beta: None,
        }),
        ..f.spec.clone()
    }
}

/// Bug 1 of the 2026-12-27 audit: with the draft lane on, a run under the
/// challenger names it by a digest that holds the draft rule, and
/// `verify_run` must read that digest as the challenger's (it read only the
/// plain one, fell back to `fcfs-lazy-lru` and failed). One sequence at a
/// time, so the lane drafts, on a pool that evicts; the regulator in
/// shadow, as the lane needs it (`tests/lane.rs`).
#[test]
fn a_drafted_run_under_the_challenger_replays() {
    for recurrent in [false, true] {
        let f = Fixture::new(recurrent);
        let spec = lane_spec(&f);
        let s = Shape {
            max_running: 1,
            max_seqs_per_step: 1,
            ..shape(12)
        };
        let mode = Mode::Shadow;
        let mut cfg = config(&f, s, mode, SchedPolicy::FcfsPrefixDepth, 1);
        cfg.regulator = om_drive::lane_regulator_policy(
            mode,
            2 * s.max_running,
            om_drive::unit_weights().unwrap(),
        )
        .unwrap();
        let reqs = trace_b();
        let name = format!("pb1-lane-{recurrent}-{mode:?}");
        let m = drive(&f, cfg, &spec, &reqs, &name).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(m.stats.evicted_pages > 0, "{name}: no eviction");
        let plain = om_sched::policy::policy_digest(&om_sched::policy::FcfsPrefixDepth);
        assert_ne!(
            m.record.manifest.sched_policy, plain,
            "{name}: a drafted run's digest holds the draft rule"
        );
        om_drive::verify_run(&m.record.dir, m.record.digest, &spec, None)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

/// Bug 2 of the 2026-12-27 audit: an acting regulator over the challenger
/// would answer under the generic acting identity, which a replay reads as
/// `fcfs-lazy-lru`. It is refused at open, by name; Off and Shadow open.
#[test]
fn an_acting_regulator_over_the_challenger_is_refused_by_name() {
    let f = Fixture::new(false);
    let e = match Driver::open(
        config(&f, shape(24), Mode::Acting, SchedPolicy::FcfsPrefixDepth, 1),
        &f.spec,
        f.identity.clone(),
    ) {
        Ok(_) => panic!("opened"),
        Err(e) => e.to_string(),
    };
    assert!(
        e.contains("an acting regulator over fcfs-prefix-depth is not built"),
        "{e}"
    );
    for mode in [Mode::Off, Mode::Shadow] {
        Driver::open(
            config(&f, shape(24), mode, SchedPolicy::FcfsPrefixDepth, 1),
            &f.spec,
            f.identity.clone(),
        )
        .unwrap_or_else(|e| panic!("{mode:?}: {e}"));
    }
}

/// The challenger's name is the one `--sched-policy` takes, and it reads
/// back to the challenger.
#[test]
fn the_challenger_is_named_and_found_by_its_name() {
    assert_eq!(SchedPolicy::FcfsPrefixDepth.name(), "fcfs-prefix-depth");
    assert_eq!(
        SchedPolicy::from_name("fcfs-prefix-depth"),
        Some(SchedPolicy::FcfsPrefixDepth)
    );
    assert!(SchedPolicy::ALL.contains(&SchedPolicy::FcfsPrefixDepth));
}
