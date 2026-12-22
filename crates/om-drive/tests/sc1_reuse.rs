//! Packet SC-1 (`evidence/review/sched-concurrency-r22.txt` D3, H-SC-1 and
//! H-SC-1b): the reuse policy `fcfs-reuse` driven on the CPU reference
//! engine. Step and decision counts are deterministic; nothing here is a
//! timing, and the reference executor's tokens are not a model's.
//!
//! - H-SC-1: probe P1 of `r22_sched_concurrency_probe.rs` (pool 24, long
//!   request first) promoted to a test under `fcfs-reuse`.
//! - H-SC-1b: a synthetic agent trace written here and named as such (no
//!   recorded agent trace exists yet: the A-3 corpus is owed), at a pool
//!   that forces eviction, `fcfs-reuse` against `fcfs-lazy-lru`.
//! - Replay: a run under `fcfs-reuse`, in each regulator mode, verifies byte
//!   for byte through `verify_run`; Off and Shadow write the same scheduler
//!   decisions.
//!
//! Provenance: written in this repository (2026-12-19, packet SC-1).

mod common;
use common::*;
use om_drive::{DriveConfig, Driver, SchedPolicy};
use om_ir::regulator::Mode;
use om_sched::record::Decision;
use om_sched::types::{Request, SchedStats};
use std::collections::BTreeMap;

fn config(f: &Fixture, s: Shape, mode: Mode, policy: SchedPolicy, depth: u32) -> DriveConfig {
    DriveConfig {
        sched_policy: policy,
        pipeline_depth: depth,
        ..drive_config(f, s, mode)
    }
}

/// What one run measured.
struct Measured {
    steps: u64,
    stats: SchedStats,
    tokens: BTreeMap<u64, Vec<u32>>,
    /// Per request: (times preempted, generated tokens discarded).
    victims: BTreeMap<u64, (u64, u64)>,
    decisions: Vec<u8>,
    record: om_drive::RunRecord,
    _dir: Dir,
}

fn drive(
    f: &Fixture,
    cfg: DriveConfig,
    reqs: Vec<Request>,
    name: &str,
) -> Result<Measured, String> {
    let mut d = Driver::open(cfg, &f.spec, f.identity.clone()).map_err(|e| e.to_string())?;
    for r in reqs {
        d.submit(r).map_err(|e| e.to_string())?;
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
    let mut victims: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
    for r in d.decision_log().receipts() {
        if let Decision::Preempted {
            victim, generated, ..
        } = &r.body().decision
        {
            let e = victims.entry(*victim).or_default();
            e.0 += 1;
            e.1 += u64::from(*generated);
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
        victims,
        decisions,
        record,
        _dir: dir,
    })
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

/// P1's requests, long first: one long (prompt 60, 24 new) and five short
/// (prompt 12, 12 new).
fn p1_long_first() -> Vec<Request> {
    std::iter::once(request(1, prompt(1, 60), 24))
        .chain((2..=6).map(|id| request(id, prompt(id as u32, 12), 12)))
        .collect()
}

/// H-SC-1 as hypothesised: under `fcfs-reuse`, P1 at 24 pages with the long
/// request first ends in at most 56 steps with at most 4 preemptions, no
/// request preempted more than twice. Kill: more than 64 steps, or any
/// request's tokens differ from its solo run.
///
/// MEASURED, NOT MET (2026-12-19, first run, constants not moved after it):
/// 59 steps (default 74), 8 preemptions (default 24), the long request
/// preempted 3 times, 51 generated tokens and 297 computed tokens thrown
/// away (default 541). The kill is not reached: 59 <= 64 and every token
/// equals its solo run. What the trace shows: a victim goes back to the
/// front of the queue and is re-admitted as soon as pages free; its own
/// recompute prefill is then the sequence that needs pages, and with the
/// other short sequence protected the long one is the only unprotected
/// candidate (plans 12, 25, 45). Protection stops a victim being chosen
/// again; it does not stop a re-admitted victim from preempting. That is an
/// admission question (D4), not a constant to move here.
///
/// This test asserts the kill bound and pins the measured numbers, so any
/// change to them is seen; it does not claim H-SC-1.
#[test]
fn h_sc_1_p1_long_first_at_24_pages_is_measured_and_not_met() {
    let f = Fixture::new(false);
    let reuse = drive(
        &f,
        config(&f, p1_shape(24), Mode::Off, SchedPolicy::FcfsReuse, 1),
        p1_long_first(),
        "sc1-p1-reuse",
    )
    .unwrap();
    let lru = drive(
        &f,
        config(&f, p1_shape(24), Mode::Off, SchedPolicy::FcfsLazyLru, 1),
        p1_long_first(),
        "sc1-p1-lru",
    )
    .unwrap();
    let worst = reuse.victims.values().map(|v| v.0).max().unwrap_or(0);
    println!(
        "H-SC-1 P1 pool 24 long first: fcfs-reuse steps={} preemptions={} worst_victim={} discarded_generated={} preempted_tokens={} victims={:?} | fcfs-lazy-lru steps={} preemptions={} preempted_tokens={}",
        reuse.steps,
        reuse.stats.preemptions,
        worst,
        reuse.victims.values().map(|v| v.1).sum::<u64>(),
        reuse.stats.preempted_tokens,
        reuse.victims,
        lru.steps,
        lru.stats.preemptions,
        lru.stats.preempted_tokens,
    );
    // The default's numbers are the probe's (R22 report, section 2).
    assert_eq!((lru.steps, lru.stats.preemptions), (74, 24));
    // Every request's tokens equal its solo run, under both policies.
    for r in p1_long_first() {
        let id = r.id;
        let solo = drive(
            &f,
            config(&f, p1_shape(24), Mode::Off, SchedPolicy::FcfsLazyLru, 1),
            vec![r],
            "sc1-p1-solo",
        )
        .unwrap();
        assert_eq!(reuse.tokens[&id], solo.tokens[&id], "request {id}");
        assert_eq!(lru.tokens[&id], solo.tokens[&id], "request {id}");
    }
    // The kill bound of H-SC-1.
    assert!(reuse.steps <= 64, "H-SC-1 killed: {} steps", reuse.steps);
    // The measured numbers, pinned (H-SC-1's pass needs <= 56, <= 4, <= 2).
    assert_eq!(
        (reuse.steps, reuse.stats.preemptions, worst),
        (59, 8, 3),
        "the measured P1 numbers moved"
    );
    assert_eq!(reuse.stats.preempted_tokens, 297);
    assert_eq!(lru.stats.preempted_tokens, 541);
    assert!(reuse.steps < lru.steps);
}

// ------------------------------------------------------------- H-SC-1b

/// SYNTHETIC agent trace (a stand-in, not a recording: the A-3 corpus of
/// recorded sub-agent traces is owed). Two agents, each with a system
/// prefix of 16 tokens (4 pages) that every one of its turns starts with,
/// then 8 tokens of its own; between rounds of turns, three one-off "tool"
/// requests of 16 unrelated tokens. Six rounds. Written before either
/// policy was run on it.
fn agent_trace() -> Vec<Request> {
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

/// The pool H-SC-1b is run at: 24 pages, two running, prefix cache on. A
/// request here holds at most 7 pages and the cache fills within the first
/// round, so every later admission evicts.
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

/// H-SC-1b, the part this packet can test: on the synthetic agent trace at
/// a pool that forces eviction, `fcfs-reuse` serves more prompt tokens from
/// the prefix cache than `fcfs-lazy-lru` and computes fewer evicted blocks
/// again, with every request's tokens equal.
///
/// Measured (2026-12-19): of 576 prompt tokens, `fcfs-reuse` served 160 from
/// the cache (27.8%) against 136 (23.6%), evicted 82 pages against 88, and
/// computed 0 evicted blocks again against 6. 4.2 points: below the 10
/// points H-SC-1b asks for, above its 2-point kill.
///
/// NOT EVIDENCE THAT THE ESTIMATE HELPS. Run by hand as a control (mutant M1
/// of the packet report): the same policy with its reuse order reversed,
/// highest predicted reuse evicted first, gives the same 160, 82 and 0. On
/// this trace almost every leaf candidate has 0 hits, where the estimate is
/// LRU's order, and the gain comes from leaving LRU's order at the few
/// rounds where they differ, in any direction: the trace cycles through more
/// prefixes than the pool holds, where LRU is at its worst. A trace that
/// separates the estimate from its reverse (prefix pages that are leaves
/// with hits) is owed, recorded rather than this one tuned until it does.
///
/// The R22 hypothesis also asks for the regulator's surprise at evict to
/// fall over the trace: that is not tested, because the regulator's
/// surprise ledger scores only speculation today (feeding
/// `evicted_reasked_blocks` into it is owed).
#[test]
fn h_sc_1b_reuse_eviction_on_a_stand_in_agent_trace() {
    let f = Fixture::new(false);
    let run = |p, name| {
        drive(
            &f,
            config(&f, trace_shape(), Mode::Off, p, 1),
            agent_trace(),
            name,
        )
        .unwrap()
    };
    let reuse = run(SchedPolicy::FcfsReuse, "sc1-trace-reuse");
    let lru = run(SchedPolicy::FcfsLazyLru, "sc1-trace-lru");
    let prompt_tokens: u64 = agent_trace().iter().map(|r| r.prompt.len() as u64).sum();
    println!(
        "H-SC-1b stand-in agent trace (not recorded), pool 24: prompt tokens {prompt_tokens}; \
         fcfs-reuse hit_tokens={} evicted={} reasked={} steps={} preemptions={} | \
         fcfs-lazy-lru hit_tokens={} evicted={} reasked={} steps={} preemptions={}",
        reuse.stats.prefix_hit_tokens,
        reuse.stats.evicted_pages,
        reuse.stats.evicted_reasked_blocks,
        reuse.steps,
        reuse.stats.preemptions,
        lru.stats.prefix_hit_tokens,
        lru.stats.evicted_pages,
        lru.stats.evicted_reasked_blocks,
        lru.steps,
        lru.stats.preemptions,
    );
    assert_eq!(reuse.tokens, lru.tokens, "a request's tokens moved");
    assert!(
        lru.stats.evicted_pages > 0,
        "the pool does not force eviction"
    );
    assert!(
        reuse.stats.prefix_hit_tokens > lru.stats.prefix_hit_tokens,
        "hit tokens: reuse {} lru {}",
        reuse.stats.prefix_hit_tokens,
        lru.stats.prefix_hit_tokens
    );
    assert!(
        reuse.stats.evicted_reasked_blocks < lru.stats.evicted_reasked_blocks,
        "reasked: reuse {} lru {}",
        reuse.stats.evicted_reasked_blocks,
        lru.stats.evicted_reasked_blocks
    );
    assert_eq!(
        (
            reuse.stats.prefix_hit_tokens,
            lru.stats.prefix_hit_tokens,
            reuse.stats.evicted_reasked_blocks,
            lru.stats.evicted_reasked_blocks
        ),
        (160, 136, 0, 6),
        "the measured trace numbers moved"
    );
}

// --------------------------------------------------------------- replay

/// A run under `fcfs-reuse` verifies byte for byte in every regulator
/// mode, its manifest names the reuse policy's digest, and Off and Shadow
/// write the same scheduler decisions (the regulator in shadow changes
/// nothing).
#[test]
fn a_run_under_fcfs_reuse_replays_byte_for_byte_in_every_mode() {
    let f = Fixture::new(false);
    let mut shape = trace_shape();
    shape.max_running = 3;
    shape.max_seqs_per_step = 3;
    let mut decisions = Vec::new();
    for mode in [Mode::Off, Mode::Shadow, Mode::Acting] {
        let m = drive(
            &f,
            config(&f, shape, mode, SchedPolicy::FcfsReuse, 2),
            agent_trace(),
            "sc1-replay",
        )
        .unwrap();
        assert!(m.stats.evicted_pages > 0, "{mode:?}");
        let v = om_drive::verify_run(&m.record.dir, m.record.digest, &f.spec, None)
            .unwrap_or_else(|e| panic!("{mode:?}: {e}"));
        let _ = v;
        let reuse_digest = if mode == Mode::Acting {
            None
        } else {
            Some(om_sched::policy::policy_digest(
                &om_sched::policy::FcfsReuse,
            ))
        };
        if let Some(d) = reuse_digest {
            assert_eq!(m.record.manifest.sched_policy, d, "{mode:?}");
        } else {
            assert_ne!(
                m.record.manifest.sched_policy,
                om_sched::policy::policy_digest(&om_sched::policy::FcfsReuse)
            );
        }
        decisions.push((mode, m.decisions));
    }
    assert_eq!(
        decisions[0].1, decisions[1].1,
        "shadow changed the scheduler's decisions"
    );
}

/// Reading the run's measured lengths is a rule of the policy over
/// `fcfs-lazy-lru` only: over `fcfs-reuse` it is refused at open, by name.
#[test]
fn length_history_over_fcfs_reuse_is_refused_by_name() {
    let f = Fixture::new(false);
    let cfg = DriveConfig {
        length_history: om_drive::LengthHistory::InRun,
        ..config(&f, Shape::small(), Mode::Acting, SchedPolicy::FcfsReuse, 1)
    };
    let e = match Driver::open(cfg, &f.spec, f.identity.clone()) {
        Ok(_) => panic!("opened"),
        Err(e) => e.to_string(),
    };
    assert!(e.contains("over fcfs-reuse it is not built"), "{e}");
}
