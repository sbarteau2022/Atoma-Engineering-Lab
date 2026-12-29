//! Tests of the input log, the decision log and replay, and the long random
//! interleaving test that drives the core through every kind of input.
//!
//! Provenance: written in this repository (2026-12-13, record IR-A-SCHED-01,
//! ONE_MIND.md §4.6), against `evidence/intake/scheduler/AUDIT.txt`. No test
//! is carried from the source; its ported tests are in `source_tests.rs`.
//!
//! The scripted engine answers plans with [`scripted_token`]: input data for a
//! pure state machine, not evidence about any engine. The random generator is
//! the test's own SplitMix64 stream with documented fixed seeds; nothing here
//! reads a clock or the environment.

use super::support::*;
use super::*;
use crate::abi::{RT_INTERNAL, RT_UNSUPPORTED};
use crate::determinism::{derive_seed, splitmix64};
use crate::log::{Body, Chain, DecisionBody, DecisionLog, InputBody, InputLog, Log};
use crate::replay::{replay, verify};
use crate::types::DiskFile;
use crate::types::PrefixIndex;
use crate::ByteBudget;
use std::collections::{BTreeMap, BTreeSet};

// ------------------------------------------------------------------ the rng

/// SplitMix64 as a stream: `state += gamma; output = mix(state)`, which is
/// `splitmix64(state)` followed by the step of `state`. The first output of
/// seed 0 is the published reference value, checked below.
struct Rng(u64);

impl Rng {
    const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
    fn next(&mut self) -> u64 {
        let out = splitmix64(self.0);
        self.0 = self.0.wrapping_add(Self::GAMMA);
        out
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[test]
fn the_test_generator_is_the_published_splitmix64_stream() {
    let mut r = Rng(0);
    assert_eq!(r.next(), 0xE220_A839_7B1D_CDAF);
    assert_eq!(r.next(), 0x6E78_9E6A_A1B9_65F4);
    assert_eq!(r.next(), 0x06C4_5D18_8009_454F);
    assert_eq!(r.next(), 0xF88B_B8A8_724C_81EC);
}

// ------------------------------------------------------------ the generator

#[derive(Clone, Copy, Debug)]
enum Shape {
    Plain,
    Prefix,
    Recurrent,
}

fn shape_cfg(shape: Shape) -> SchedulerConfig {
    let mut k = cfg(
        matches!(shape, Shape::Recurrent),
        !matches!(shape, Shape::Plain),
    );
    k.page_count = 12;
    k.snapshot_count = 8;
    k.max_running = 3;
    k.max_seqs_per_step = 4;
    k.token_budget = 12;
    k.prefill_chunk = 6;
    k.max_waiting = 5;
    k
}

struct Meta {
    orig_len: usize,
    max_new: u32,
    seed: Option<u64>,
    stop: Vec<u32>,
    /// The tokens the scripted engine gives this request, cut after the first
    /// stop token.
    expected: Vec<u32>,
}

struct Fuzz {
    s: Session,
    rng: Rng,
    next_id: u64,
    meta: BTreeMap<u64, Meta>,
    live: BTreeSet<u64>,
    done: Vec<Completion>,
    plan: Option<StepPlan>,
    events: usize,
    refusals: BTreeMap<RefusalKind, u32>,
}

impl Fuzz {
    fn new(seed: u64, shape: Shape) -> Fuzz {
        Fuzz {
            s: session(shape_cfg(shape)),
            rng: Rng(seed),
            next_id: 1,
            meta: BTreeMap::new(),
            live: BTreeSet::new(),
            done: Vec::new(),
            plan: None,
            events: 0,
            refusals: BTreeMap::new(),
        }
    }

    /// Runs one input through the session. A refusal must be an ordinary one
    /// and must have changed nothing.
    fn guard<T>(&mut self, f: impl FnOnce(&mut Session) -> Result<T, Refusal>) -> Option<T> {
        let before = fingerprint(&self.s.core);
        match f(&mut self.s) {
            Ok(v) => Some(v),
            Err(e) => {
                assert!(!e.is_fault(), "fault: {e}");
                assert_eq!(
                    fingerprint(&self.s.core),
                    before,
                    "a refusal changed state: {e}"
                );
                *self.refusals.entry(e.kind).or_default() += 1;
                None
            }
        }
    }

    fn record(&mut self, done: Vec<Completion>) {
        for c in done {
            self.check_completion(&c);
            assert!(
                self.live.remove(&c.id),
                "completed twice or never accepted: {}",
                c.id
            );
            self.done.push(c);
        }
    }

    fn sweep(&mut self) {
        let stray = self.s.take_stray_completions();
        self.record(stray);
    }

    fn check_completion(&self, c: &Completion) {
        let m = &self.meta[&c.id];
        assert!(
            c.tokens.len() <= m.expected.len() && c.tokens == m.expected[..c.tokens.len()],
            "request {} produced tokens that are not the engine's: {:?} vs {:?}",
            c.id,
            c.tokens,
            m.expected
        );
        match c.reason {
            FinishReason::Length => {
                assert_eq!(c.tokens, m.expected, "request {}", c.id);
                assert_eq!(c.tokens.len() as u32, m.max_new);
                assert!(!m.stop.contains(c.tokens.last().unwrap()));
            }
            FinishReason::Stop => {
                assert_eq!(c.tokens, m.expected, "request {}", c.id);
                assert!(m.stop.contains(c.tokens.last().unwrap()));
            }
            FinishReason::Engine(s) => assert_eq!(s, RT_UNSUPPORTED),
            FinishReason::StepFailed(s) => assert_eq!(s, RT_INTERNAL),
            FinishReason::Cancelled | FinishReason::Deadline => {}
            FinishReason::PoolExhausted => panic!("the pool bound must make this unreachable"),
        }
        // The last admission may hit blocks of tokens it generated before a
        // preemption, so the bound is the prompt plus what it may generate.
        assert!(c.prefix_hit_tokens as usize <= m.orig_len + m.max_new as usize);
    }

    fn new_request(&mut self) -> Request {
        let reuse = self.rng.below(40) == 0 && !self.live.is_empty();
        let id = if reuse {
            *self.live.iter().next().unwrap()
        } else {
            let id = self.next_id;
            self.next_id += 1;
            id
        };
        let r = &mut self.rng;
        let mut prompt: Vec<u32> = Vec::new();
        if r.below(2) == 0 {
            prompt.extend(1..=8u32); // a shared prefix, for cache hits
        }
        for _ in 0..=r.below(10) {
            prompt.push(1 + r.below(60) as u32);
        }
        match r.below(30) {
            0 => prompt.clear(),              // refused: empty
            1 => prompt.push(512),            // refused: out of vocabulary
            2 => prompt = (1..=80).collect(), // refused: cannot fit the pool
            _ => {}
        }
        let max_new = 1 + r.below(8) as u32;
        let salt = if r.below(4) == 0 {
            b"b".to_vec()
        } else {
            b"a".to_vec()
        };
        let sampling = if r.below(3) == 0 {
            RequestSampling::Seeded {
                seed: r.next(),
                temperature: 0.7,
                top_p: 0.9,
                top_k: 20,
            }
        } else {
            RequestSampling::Greedy
        };
        let expected_all: Vec<u32> = (0..u64::from(max_new))
            .map(|g| scripted_token(id, (prompt.len() as u64 + g).wrapping_sub(1)))
            .collect();
        let mut stop = Vec::new();
        if r.below(4) == 0 {
            stop.push(expected_all[r.below(u64::from(max_new)) as usize]);
        }
        let deadline = if r.below(5) == 0 {
            Some(self.s.now() + 1 + r.below(40))
        } else {
            None
        };
        let mut expected = expected_all;
        if let Some(k) = expected.iter().position(|t| stop.contains(t)) {
            expected.truncate(k + 1);
        }
        let seed = match sampling {
            RequestSampling::Seeded { seed, .. } => Some(seed),
            RequestSampling::Greedy => None,
            RequestSampling::Forced(_) => unreachable!("this workload submits no forced request"),
        };
        if !reuse && !prompt.is_empty() {
            self.meta.insert(
                id,
                Meta {
                    orig_len: prompt.len(),
                    max_new,
                    seed,
                    stop: stop.clone(),
                    expected,
                },
            );
        }
        Request {
            id,
            prompt,
            max_new_tokens: max_new,
            sampling,
            stop_tokens: stop,
            cache_salt: salt,
            deadline,
            // Packet SC-3: mixed lanes, from the id so the random draws (and
            // so every workload this generator has made) stay as they were.
            lane: crate::types::Lane {
                class: crate::types::LaneClass::from_rank((id % 3) as u8).unwrap(),
                agent: std::num::NonZeroU64::new(id % 5),
                workflow: std::num::NonZeroU64::new(id % 2),
            },
        }
    }

    fn submit(&mut self) {
        let req = self.new_request();
        let (id, reused) = (req.id, self.live.contains(&req.id));
        let accepted = self.guard(|s| s.submit(req)).is_some();
        if accepted {
            assert!(!reused);
            self.live.insert(id);
        }
    }

    fn cancel(&mut self) {
        let id = if self.rng.below(10) < 7 && !self.live.is_empty() {
            let n = self.rng.below(self.live.len() as u64) as usize;
            *self.live.iter().nth(n).unwrap()
        } else {
            1 + self.rng.below(self.next_id + 3)
        };
        if let Some(done) = self.guard(|s| s.cancel(id)) {
            self.record(done);
        }
    }

    fn tick(&mut self) {
        let now = self.s.now();
        let to = if self.rng.below(12) == 0 && now > 0 {
            now - 1
        } else {
            now + self.rng.below(4)
        };
        if let Some(done) = self.guard(|s| s.tick(to)) {
            self.record(done);
        }
    }

    fn request_step(&mut self) {
        let plan = self.guard(|s| s.next_step());
        self.sweep();
        if let Some(Some(plan)) = plan {
            self.check_plan(&plan);
            self.plan = Some(plan);
        }
    }

    /// Seeds are `derive_seed(seed, id, generated so far)`, computed here from
    /// the plan's own numbers, whatever preemptions came before.
    fn check_plan(&self, plan: &StepPlan) {
        for row in plan.seqs() {
            let m = &self.meta[&row.seq_id];
            let end = (row.context_len + row.query_len) as usize;
            let tokens_len = self
                .s
                .core
                .running
                .iter()
                .find(|q| q.req.id == row.seq_id)
                .map(|q| q.tokens.len())
                .expect("a planned sequence is running");
            if end == tokens_len {
                match m.seed {
                    Some(seed) => {
                        assert_eq!(row.sample.kind, crate::abi::RT_SAMPLE_SEEDED);
                        assert_eq!(
                            row.sample.seed,
                            derive_seed(seed, row.seq_id, (end - m.orig_len) as u64),
                            "request {}",
                            row.seq_id
                        );
                    }
                    None => assert_eq!(row.sample.kind, crate::abi::RT_SAMPLE_GREEDY),
                }
            }
        }
    }

    /// Answers the step in flight. The script is fair: every plan gets a
    /// valid result or a failure, in the end.
    fn answer(&mut self) {
        let Some(plan) = self.plan.take() else {
            return;
        };
        let roll = self.rng.below(100);
        if roll < 4 {
            if let Some(done) = self.guard(|s| s.fail_step(plan.plan_id(), RT_INTERNAL)) {
                self.record(done);
            } else {
                panic!("a valid step failure was refused");
            }
            return;
        }
        let mut answers = scripted_answers(&plan);
        if (4..12).contains(&roll) {
            let i = self.rng.below(answers.len() as u64) as usize;
            answers[i].1 = RT_UNSUPPORTED;
        }
        if roll >= 88 {
            let mut bad = result_of(&plan, &answers);
            match self.rng.below(3) {
                0 => bad.plan_id += 1,
                1 => {
                    bad.seqs.pop();
                }
                _ => {
                    bad.status = if bad.status == RT_OK {
                        RT_INTERNAL
                    } else {
                        RT_OK
                    }
                }
            }
            assert!(self.guard(|s| s.complete_step(bad)).is_none());
        }
        match self.guard(|s| s.complete_step(result_of(&plan, &answers))) {
            Some(done) => self.record(done),
            None => panic!("a valid result was refused"),
        }
    }

    fn invariants(&self) {
        let s = &self.s;
        s.check_conservation().unwrap();
        assert!(s.fault().is_none());
        // Pages: free + held privately + cached = the pool.
        assert_eq!(
            s.free_page_count() + s.held_page_count() + s.cached_blocks().len(),
            s.pool_pages()
        );
        // No sequence in two states, none lost.
        let waiting = s.waiting_ids();
        let running = s.running_ids();
        let w: BTreeSet<_> = waiting.iter().copied().collect();
        let r: BTreeSet<_> = running.iter().copied().collect();
        assert_eq!(w.len(), waiting.len(), "a request is queued twice");
        assert_eq!(r.len(), running.len(), "a request runs twice");
        assert!(w.is_disjoint(&r), "a request is waiting and running");
        let both: BTreeSet<_> = w.union(&r).copied().collect();
        assert_eq!(
            both, self.live,
            "the core's requests are not the accepted, unfinished ones"
        );
        for f in &s.core.in_flight {
            assert!(f.entries.iter().all(|e| r.contains(&e.seq_id)));
        }
        assert_eq!(s.stats().finished as usize, self.done.len());
    }

    fn event(&mut self) {
        let in_flight = self.plan.is_some();
        match self.rng.below(100) {
            0..=24 => self.submit(),
            25..=31 => self.cancel(),
            32..=39 => self.tick(),
            43..=75 => {
                if in_flight {
                    self.answer();
                } else {
                    self.request_step();
                }
            }
            _ => {
                if !in_flight {
                    self.request_step();
                }
            }
        }
        self.events += 1;
        self.invariants();
    }

    fn replay_check(&self) {
        let core = verify(
            self.s.input_log(),
            self.s.decision_log(),
            Box::new(crate::policy::FcfsLazyLru),
        )
        .unwrap();
        assert_eq!(fingerprint(&core), fingerprint(&self.s.core));
        assert_eq!(core.input_head(), self.s.input_head());
        assert_eq!(core.decision_head(), self.s.decision_head());
    }

    /// The caller answers every plan and asks for more until nothing is left.
    fn drain(&mut self) {
        for _ in 0..20_000 {
            if self.plan.is_some() {
                self.answer();
            } else {
                self.request_step();
                if self.plan.is_none() {
                    break;
                }
            }
            self.invariants();
        }
        assert!(self.s.is_idle(), "the core did not drain");
    }

    fn finish(&mut self) {
        self.drain();
        self.sweep();
        assert!(
            self.live.is_empty(),
            "admitted requests that never finished: {:?}",
            self.live
        );
        // Every accepted request finished exactly once, with a decision to say so.
        let finished: BTreeMap<u64, u32> = decisions(&self.s)
            .into_iter()
            .filter_map(|d| match d {
                Decision::Finished { request, .. } => Some(request),
                _ => None,
            })
            .fold(BTreeMap::new(), |mut m, r| {
                *m.entry(r).or_default() += 1;
                m
            });
        let done: BTreeSet<u64> = self.done.iter().map(|c| c.id).collect();
        assert_eq!(done.len(), self.done.len(), "a request has two completions");
        assert_eq!(finished.keys().copied().collect::<BTreeSet<_>>(), done);
        assert!(finished.values().all(|&n| n == 1));
        // The pool is whole again: everything free or cached.
        assert_eq!(self.s.held_page_count(), 0);
        assert_eq!(
            self.s.free_page_count() + self.s.cached_blocks().len(),
            self.s.pool_pages()
        );
        assert_eq!(
            self.s.free_snapshot_count() + self.s.cached_snapshot_count(),
            self.s.config().snapshot_count as usize
        );
        self.replay_check();
    }
}

/// Fixed seeds of the random interleaving tests. Each seed drives
/// `EVENTS` inputs; a failure names the seed, and the same seed reproduces it.
const SEEDS: [u64; 3] = [0x0DD5_EED1, 0x00C0_FFEE, 0x5CED_0003];
const EVENTS: usize = 2500;

fn interleave(shape: Shape) {
    for seed in SEEDS {
        let mut f = Fuzz::new(seed, shape);
        for i in 0..EVENTS {
            f.event();
            if (i + 1) % 500 == 0 {
                f.replay_check();
            }
        }
        f.finish();
        // The run was not trivial.
        let stats = f.s.stats();
        assert!(stats.finished > 100, "{shape:?} seed {seed:#x}: {stats:?}");
        assert!(stats.steps > 200, "{shape:?} seed {seed:#x}: {stats:?}");
        for kind in [
            RefusalKind::QueueFull,
            RefusalKind::ExceedsPool,
            RefusalKind::EmptyPrompt,
            RefusalKind::UnknownRequest,
            RefusalKind::TickRegressed,
            RefusalKind::PlanIdMismatch,
        ] {
            assert!(
                f.refusals.contains_key(&kind),
                "{shape:?} seed {seed:#x}: never refused {kind:?}: {:?}",
                f.refusals
            );
        }
        let reasons: BTreeSet<String> = f.done.iter().map(|c| format!("{:?}", c.reason)).collect();
        for want in ["Length", "Stop", "Cancelled", "Deadline"] {
            assert!(
                reasons.contains(want),
                "{shape:?} seed {seed:#x}: no {want} among {reasons:?}"
            );
        }
        assert!(
            stats.preemptions > 0 || matches!(shape, Shape::Prefix),
            "{shape:?}: {stats:?}"
        );
    }
}

#[test]
fn random_interleaving_plain() {
    interleave(Shape::Plain);
}

#[test]
fn random_interleaving_with_prefix_cache() {
    interleave(Shape::Prefix);
}

#[test]
fn random_interleaving_recurrent_with_prefix_cache() {
    interleave(Shape::Recurrent);
}

// ------------------------------------------------------------------- replay

/// A finished run of `events` random inputs, drained.
fn finished_run(seed: u64, shape: Shape, events: usize) -> Fuzz {
    let mut f = Fuzz::new(seed, shape);
    for _ in 0..events {
        f.event();
    }
    f.finish();
    f
}

fn default_policy() -> Box<dyn crate::policy::Policy> {
    Box::new(crate::policy::FcfsLazyLru)
}

// Audit F9, F10 and section i: the decision log is a function of the input
// log. Replaying the inputs reproduces the decisions byte for byte, the
// state, and both chain heads.
#[test]
fn replay_reproduces_the_decision_log_byte_for_byte_and_the_state() {
    for shape in [Shape::Plain, Shape::Prefix, Shape::Recurrent] {
        let f = finished_run(0xA11CE, shape, 800);
        let r = replay(f.s.input_log(), default_policy()).unwrap();
        assert_eq!(
            r.decisions.encode(),
            f.s.decision_log().encode(),
            "{shape:?}: the replayed decision log differs"
        );
        assert_eq!(r.decisions.head(), f.s.decision_head());
        assert_eq!(r.core.input_head(), f.s.input_head());
        assert_eq!(r.core.decision_head(), f.s.decision_head());
        assert_eq!(fingerprint(&r.core), fingerprint(&f.s.core));
        assert!(f.s.decision_log().len() > 500, "{shape:?}");
        // And through the files: write both, read both back, replay the read.
        let ib = f.s.input_log().encode();
        let db = f.s.decision_log().encode();
        let inputs = InputLog::decode_verified(&ib, f.s.input_head()).unwrap();
        let decisions = DecisionLog::decode_verified(&db, f.s.decision_head()).unwrap();
        assert_eq!(inputs, *f.s.input_log());
        assert_eq!(decisions, *f.s.decision_log());
        verify(&inputs, &decisions, default_policy()).unwrap();
    }
}

// Every input is sealed before it is decided: the decision's `input` field is
// the sequence number of the input receipt that caused it, decisions come in
// input order, and every receipt of both logs carries the policy digest.
#[test]
fn every_decision_names_the_input_that_caused_it() {
    let f = finished_run(0xBEE5, Shape::Recurrent, 400);
    let inputs = f.s.input_log().receipts();
    let mut last = 0;
    for d in f.s.decision_log().receipts() {
        let b = d.body();
        assert!((b.input as usize) < inputs.len());
        assert!(b.input >= last, "decisions are in input order");
        last = b.input;
        assert_eq!(b.policy, f.s.policy_digest());
    }
    for r in inputs {
        assert_eq!(
            r.body().policy,
            f.s.policy_digest(),
            "the policy digest is in every receipt"
        );
    }
}

fn plans_of(inputs: &InputLog) -> Vec<(Vec<u8>, Digest32)> {
    let first = &inputs.receipts()[0].body().event;
    let InputEvent::Open {
        config,
        pages,
        snapshots,
    } = first
    else {
        panic!("not an open");
    };
    let (mut core, _) = SchedulerCore::open(
        config.clone(),
        pages.clone(),
        snapshots.clone(),
        default_policy(),
    )
    .unwrap();
    let mut plans = Vec::new();
    for r in inputs.receipts().iter().skip(1) {
        let applied = core.apply(r.body().event.clone());
        if let Output::Plan { plan, .. } = applied.output {
            let bytes = plan.encode();
            plans.push((bytes.clone(), crate::log::sha256(&bytes)));
        }
    }
    plans
}

// Section i, determinism: two runs over the same input log give identical
// plan sequences (the plans' bytes, and so their digests), and these are the
// digests the decision log recorded.
#[test]
fn two_runs_over_the_same_input_log_give_identical_plans_and_digests() {
    let f = finished_run(0x5EED, Shape::Recurrent, 1200);
    let a = plans_of(f.s.input_log());
    let b = plans_of(f.s.input_log());
    assert!(a.len() > 100);
    assert_eq!(a, b, "two runs differ");
    let recorded: Vec<_> = decisions(&f.s)
        .into_iter()
        .filter_map(|d| match d {
            Decision::Planned { digest, .. } => Some(digest),
            _ => None,
        })
        .collect();
    assert_eq!(recorded, a.iter().map(|p| p.1).collect::<Vec<_>>());
    // A plan's bytes decode back to the plan's fields.
    let again = replay(f.s.input_log(), default_policy()).unwrap();
    assert_eq!(again.decisions.head(), f.s.decision_head());
    let first = StepPlan::decode(&a[0].0).unwrap();
    assert_eq!(first.abi_version, 4);
    assert_eq!(first.plan_id, 1);
}

fn arrival_run(order: &[u64]) -> Session {
    let mut k = cfg(false, true);
    k.max_running = 2;
    let mut c = session(k);
    for &id in order {
        c.submit(req(id, (id as u32..id as u32 + 9).collect(), 3))
            .unwrap();
    }
    run(&mut c, scripted_answers);
    c
}

// Section i, F9: arrival order is data. The same requests in another order
// are another input log, give another decision log and other plans, and each
// log replays byte for byte. The same order twice gives the same log.
#[test]
fn a_different_arrival_order_gives_a_different_but_replayable_log() {
    let a = arrival_run(&[1, 2, 3, 4]);
    let a2 = arrival_run(&[1, 2, 3, 4]);
    let b = arrival_run(&[4, 3, 2, 1]);
    assert_eq!(a.input_head(), a2.input_head());
    assert_eq!(a.decision_head(), a2.decision_head());
    assert_eq!(a.input_log().encode(), a2.input_log().encode());
    assert_ne!(a.input_head(), b.input_head());
    assert_ne!(a.decision_head(), b.decision_head());
    // The plans differ: who goes first follows the arrival.
    let first_plan = |c: &Session| {
        c.decision_log()
            .receipts()
            .iter()
            .find_map(|r| match &r.body().decision {
                Decision::Planned { entries, .. } => {
                    Some(entries.iter().map(|e| e.seq_id).collect::<Vec<_>>())
                }
                _ => None,
            })
            .unwrap()
    };
    assert_eq!(first_plan(&a), vec![1, 2]);
    assert_eq!(first_plan(&b), vec![4, 3]);
    // Arrival order is the input receipt's place in the log.
    let place = |c: &Session, id: u64| {
        c.input_log()
            .receipts()
            .iter()
            .position(|r| matches!(&r.body().event, InputEvent::Submit(q) if q.id == id))
            .unwrap()
    };
    assert!(place(&a, 1) < place(&a, 4));
    assert!(place(&b, 4) < place(&b, 1));
    for c in [&a, &b] {
        verify(c.input_log(), c.decision_log(), default_policy()).unwrap();
    }
}

// ------------------------------------------------------------------ tamper

fn small_run() -> Fuzz {
    finished_run(0x7A3B, Shape::Recurrent, 9)
}

#[test]
fn a_log_with_any_byte_changed_is_refused() {
    let f = small_run();
    for (bytes, head, name) in [
        (f.s.input_log().encode(), f.s.input_head(), "input"),
        (f.s.decision_log().encode(), f.s.decision_head(), "decision"),
    ] {
        assert!(bytes.len() > 400, "{name}: {}", bytes.len());
        let mut checked = 0;
        for at in 0..bytes.len() {
            let mut bad = bytes.clone();
            bad[at] ^= 0x01;
            let r = if name == "input" {
                InputLog::decode_verified(&bad, head).map(|_| ())
            } else {
                DecisionLog::decode_verified(&bad, head).map(|_| ())
            };
            assert!(
                r.is_err(),
                "{name}: byte {at} changed and the log was accepted"
            );
            checked += 1;
        }
        assert_eq!(checked, bytes.len());
        // Truncated at every length: a prefix that ends on a frame boundary is a
        // well-formed shorter log, and is refused because its head is not the held one.
        for len in 0..bytes.len() {
            let r = if name == "input" {
                InputLog::decode_verified(&bytes[..len], head).map(|_| ())
            } else {
                DecisionLog::decode_verified(&bytes[..len], head).map(|_| ())
            };
            assert!(r.is_err(), "{name}: truncated to {len} and accepted");
        }
        // Extra bytes, and the wrong head.
        let mut longer = bytes.clone();
        longer.push(0);
        let r = if name == "input" {
            InputLog::decode_verified(&longer, head).map(|_| ())
        } else {
            DecisionLog::decode_verified(&longer, head).map(|_| ())
        };
        assert!(r.is_err());
        let r = if name == "input" {
            InputLog::decode_verified(&bytes, crate::log::sha256(b"another head")).map(|_| ())
        } else {
            DecisionLog::decode_verified(&bytes, crate::log::sha256(b"another head")).map(|_| ())
        };
        let msg = r.unwrap_err().to_string();
        assert!(
            msg.contains("found_head") && msg.contains("expected_head"),
            "{msg}"
        );
    }
}

/// Splits log bytes into header and frames.
fn frames(bytes: &[u8], header: usize) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut out = Vec::new();
    let mut pos = header;
    while pos < bytes.len() {
        let n = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        out.push(bytes[pos..pos + 4 + n + 32].to_vec());
        pos += 4 + n + 32;
    }
    (bytes[..header].to_vec(), out)
}

#[test]
fn reordered_dropped_and_forged_frames_are_refused() {
    let f = small_run();
    let bytes = f.s.decision_log().encode();
    let head = f.s.decision_head();
    let (header, fr) = frames(&bytes, crate::log::DECISION_LOG_MAGIC.len() + 2);
    assert!(fr.len() > 20);
    let join = |order: &[usize]| {
        let mut b = header.clone();
        for &i in order {
            b.extend_from_slice(&fr[i]);
        }
        b
    };
    let all: Vec<usize> = (0..fr.len()).collect();
    assert!(DecisionLog::decode_verified(&join(&all), head).is_ok());
    let mut swapped = all.clone();
    swapped.swap(3, 4);
    let e = DecisionLog::decode_verified(&join(&swapped), head)
        .unwrap_err()
        .to_string();
    assert!(e.contains("sequence number") || e.contains("link"), "{e}");
    let mut dropped = all.clone();
    dropped.remove(5);
    assert!(DecisionLog::decode_verified(&join(&dropped), head).is_err());
    let mut doubled = all.clone();
    doubled.insert(5, 4);
    assert!(DecisionLog::decode_verified(&join(&doubled), head).is_err());

    // A forged last frame with a correct digest of its own is refused by the
    // head the caller holds; a forged middle frame by the link after it.
    let mut forged_last = fr.clone();
    let last = forged_last.last_mut().unwrap();
    let n = last.len();
    last[4 + 20] ^= 1; // a body byte
    let d = crate::log::sha256(&last[4..n - 32]);
    last[n - 32..].copy_from_slice(&d.0);
    let e = DecisionLog::decode_verified(&[header.clone(), forged_last.concat()].concat(), head);
    assert!(e.is_err());
    let mut forged_mid = fr.clone();
    let mid = &mut forged_mid[7];
    let n = mid.len();
    mid[4 + 20] ^= 1;
    let d = crate::log::sha256(&mid[4..n - 32]);
    mid[n - 32..].copy_from_slice(&d.0);
    let e = DecisionLog::decode_verified(&[header, forged_mid.concat()].concat(), head);
    assert!(e.is_err());
}

fn mint_inputs(policy: Digest32, events: Vec<InputEvent>) -> InputLog {
    let mut chain = Chain::new();
    let mut log = InputLog::new();
    for event in events {
        let body = InputBody {
            seq: 0,
            prev: Digest32::ZERO,
            policy,
            event,
        };
        log.push(chain.mint(body)).unwrap();
    }
    log
}

#[test]
fn replay_refuses_logs_that_cannot_be_replayed() {
    let f = small_run();
    let good = f.s.input_log();
    // Under another policy.
    let e = match replay(good, Box::new(Double(Bad::TakeZero))) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("replayed under another policy"),
    };
    assert!(
        e.contains("another policy") && e.contains("sched.replay"),
        "{e}"
    );
    // Empty.
    assert!(replay(&InputLog::new(), default_policy()).is_err());
    // Not starting with an Open.
    let digest = f.s.policy_digest();
    let no_open = mint_inputs(digest, vec![InputEvent::Tick { now: 3 }]);
    let e = match replay(&no_open, default_policy()) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("replayed a log without an Open"),
    };
    assert!(e.contains("not an Open"), "{e}");
    // An input that does not reproduce: the same events, one receipt minted
    // under a policy digest the core does not have.
    let events: Vec<InputEvent> = good
        .receipts()
        .iter()
        .take(6)
        .map(|r| r.body().event.clone())
        .collect();
    let mut chain = Chain::new();
    let mut log = InputLog::new();
    for (i, event) in events.into_iter().enumerate() {
        let policy = if i == 4 {
            crate::log::sha256(b"x")
        } else {
            digest
        };
        log.push(chain.mint(InputBody {
            seq: 0,
            prev: Digest32::ZERO,
            policy,
            event,
        }))
        .unwrap();
    }
    let e = match replay(&log, default_policy()) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("replayed a log that does not reproduce"),
    };
    assert!(
        e.contains("does not reproduce") && e.contains("receipt=4"),
        "{e}"
    );
    // A decision log that differs from what the inputs produce.
    let other = finished_run(0x7A3C, Shape::Recurrent, 9);
    let e = match verify(good, other.s.decision_log(), default_policy()) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("accepted decisions that the inputs do not produce"),
    };
    assert!(e.contains("differ"), "{e}");
}

// A log's receipts cannot be forged or moved: `push` takes only a receipt
// that continues the log.
#[test]
fn a_log_takes_only_the_receipt_that_continues_it() {
    let f = small_run();
    let rs = f.s.decision_log().receipts();
    let mut log = DecisionLog::new();
    assert!(log.push(rs[1].clone()).is_err(), "a gap");
    log.push(rs[0].clone()).unwrap();
    assert!(log.push(rs[0].clone()).is_err(), "a repeat");
    log.push(rs[1].clone()).unwrap();
    // Another chain's receipt at the right position does not link.
    let g = finished_run(0x7A3C, Shape::Recurrent, 9);
    let other = g.s.decision_log().receipts();
    let mut log2 = DecisionLog::new();
    log2.push(other[0].clone()).unwrap();
    if other[0].digest() != rs[0].digest() {
        assert!(log2.push(rs[1].clone()).is_err(), "another chain");
    }
    assert_eq!(Log::<DecisionBody>::default().head(), Digest32::ZERO);
}

// ------------------------------------------------------------------- codec

fn page(i: u32) -> PageRef {
    PageRef {
        index: i,
        generation: i + 1,
    }
}

fn every_decision() -> Vec<Decision> {
    let refusal = Refusal::new(RefusalKind::ExceedsPool, 9, [27, 4, 4]);
    let victim = |i: u32, req: Placement, honoured: bool, o: VictimOutcome| VictimRecord {
        page: page(i),
        hash: [i as u8; 32],
        requested: req,
        honoured,
        outcome: o,
    };
    let mut v = vec![
        Decision::Opened {
            pages: 32,
            snapshots: 8,
        },
        Decision::Refused { refusal },
        Decision::Queued {
            request: 7,
            position: 3,
            prompt_len: 13,
            max_new: 5,
        },
        Decision::Admitted {
            request: 7,
            requeued: true,
            hit_tokens: 8,
            hit_blocks: 2,
            pages_needed: 3,
            pages_free: 9,
            snapshots_needed: 2,
            snapshots_free: 5,
        },
        Decision::Held {
            request: 8,
            pages_needed: 4,
            pages_free: 1,
            snapshots_needed: 0,
            snapshots_free: 0,
        },
        Decision::SnapshotsEvicted {
            need: 2,
            evicted: vec![[1; 32], [2; 32]],
        },
        Decision::SnapshotsEvicted {
            need: 1,
            evicted: vec![],
        },
        Decision::Granted {
            seq: 7,
            pages: vec![page(1), page(2)],
        },
        Decision::Preempted {
            victim: 3,
            for_seq: 4,
            pages_freed: 2,
            snapshots_freed: 2,
            generated: 6,
            times: 2,
        },
        Decision::NoPlan {
            reason: NoPlanReason::Idle,
        },
        Decision::StepApplied {
            plan_id: 5,
            sequences: 2,
            tokens_out: 2,
            blocks_cached: 1,
            snapshots_cached: 1,
            finished: 0,
        },
        Decision::StepFailed {
            plan_id: 6,
            status: -7,
            sequences: 3,
        },
        Decision::Ticked {
            now: 99,
            expired: 1,
        },
        Decision::Faulted {
            refusal: Refusal::invariant(InvariantSite::FreePage, 1, 2),
        },
        Decision::AdmittedAhead {
            request: 7,
            index: 3,
            class: 1,
        },
        Decision::Width { width: 2 },
        Decision::Drafted { seq: 4, drafts: 3 },
    ];
    for stop in [
        EvictStop::Satisfied,
        EvictStop::NoCandidates,
        EvictStop::NoUsableVictim,
        EvictStop::More,
    ] {
        v.push(Decision::Evicted {
            need: 4,
            candidates: 3,
            victims: vec![
                victim(1, Placement::Host, false, VictimOutcome::Evicted),
                victim(2, Placement::Drop, true, VictimOutcome::Evicted),
                victim(1, Placement::Host, false, VictimOutcome::Duplicate),
            ],
            stop,
        });
    }
    for r in [
        SkipReason::Declined,
        SkipReason::OverBudget,
        SkipReason::PagesShort,
    ] {
        v.push(Decision::Skipped { seq: 2, reason: r });
    }
    for l in [
        PlanLimit::Runnable,
        PlanLimit::SeqCap,
        PlanLimit::TokenBudget,
    ] {
        v.push(Decision::Planned {
            plan_id: 11,
            entries: vec![
                PlanEntry {
                    seq_id: 1,
                    query_len: 6,
                },
                PlanEntry {
                    seq_id: 2,
                    query_len: 1,
                },
            ],
            token_budget: 16,
            tokens: 7,
            limit: l,
            digest: crate::log::sha256(b"plan"),
        });
    }
    for r in [NoPlanReason::InFlight, NoPlanReason::Stalled] {
        v.push(Decision::NoPlan { reason: r });
    }
    for state in [
        CancelState::Waiting,
        CancelState::Running,
        CancelState::InFlight,
    ] {
        for release in [Release::Now, Release::AtStepBoundary] {
            v.push(Decision::Cancelling {
                request: 5,
                state,
                release,
            });
        }
    }
    for reason in [
        FinishReason::Length,
        FinishReason::Stop,
        FinishReason::Engine(6),
        FinishReason::Engine(-1),
        FinishReason::StepFailed(7),
        FinishReason::Cancelled,
        FinishReason::Deadline,
        FinishReason::PoolExhausted,
    ] {
        v.push(Decision::Finished {
            request: 5,
            reason,
            generated: 4,
            steps: 6,
            pages_released: 3,
            snapshots_released: 2,
        });
    }
    v.push(Decision::SnapshotSpilled { hash: [0x22; 32] });
    v.push(Decision::PageSpilled { hash: [0x24; 32] });
    for file in [DiskFile::Snapshot, DiskFile::Page] {
        v.push(Decision::SpilledDropped {
            hash: [0x26; 32],
            file,
        });
    }
    v.push(Decision::PageRestored {
        request: 5,
        hash: [0x25; 32],
        page: PageRef {
            index: 3,
            generation: 6,
        },
    });
    v.push(Decision::SnapshotRestored {
        request: 4,
        hash: [0x23; 32],
        snap: SnapRef {
            index: 2,
            generation: 5,
        },
    });
    for &kind in RefusalKind::ALL {
        v.push(Decision::Refused {
            refusal: Refusal::new(kind, 3, [1, 2, 3]),
        });
    }
    v
}

fn every_event() -> Vec<InputEvent> {
    let seeded = |deadline| Request {
        id: u64::MAX,
        prompt: vec![0, 511, 7],
        max_new_tokens: u32::MAX,
        sampling: RequestSampling::Seeded {
            seed: u64::MAX,
            temperature: 0.8,
            top_p: 0.95,
            top_k: 40,
        },
        stop_tokens: vec![1, 2],
        cache_salt: b"salt".to_vec(),
        deadline,
        lane: crate::types::Lane {
            class: crate::types::LaneClass::MAX,
            agent: std::num::NonZeroU64::new(u64::MAX),
            workflow: deadline.and_then(std::num::NonZeroU64::new),
        },
    };
    let (pages, snapshots) = pool(&cfg(true, true));
    let mut plan_result = StepResult::from_answers(4, &[(1, RT_OK, vec![5]), (2, 6, vec![0])]);
    plan_result.encode_ns = 123;
    plan_result.gpu_ns = u64::MAX;
    plan_result.receipt_sha256 = [0xAB; 32];
    plan_result.seqs[0].snapshot_out = SnapRef {
        index: 3,
        generation: 2,
    };
    let mut e = vec![
        InputEvent::Open {
            config: cfg(true, true),
            pages,
            snapshots,
        },
        InputEvent::Submit(seeded(None)),
        InputEvent::Submit(seeded(Some(77))),
        InputEvent::Submit(req(1, vec![1], 1)),
        InputEvent::Cancel { request: 9 },
        InputEvent::Tick { now: u64::MAX },
        InputEvent::RequestStep,
        InputEvent::StepResult(plan_result),
        InputEvent::StepResult(StepResult::from_answers(1, &[])),
        InputEvent::StepFailed {
            plan_id: 3,
            status: -9,
        },
    ];
    e.push(InputEvent::Spilled { hash: [0x0b; 32] });
    e.push(InputEvent::PageSpilled { hash: [0x0c; 32] });
    e.push(InputEvent::DiskBudget {
        bytes: u64::MAX - 1,
        page_bytes: 4096,
        snapshot_bytes: 1 << 33,
    });
    let mut spill = cfg(true, true);
    spill.spill_snapshots = true;
    let (pages, snapshots) = pool(&spill);
    e.push(InputEvent::Open {
        config: spill,
        pages,
        snapshots,
    });
    let mut fast = cfg(false, false);
    fast.mode = crate::determinism::Mode::Fast;
    let (pages, snapshots) = pool(&fast);
    e.push(InputEvent::Open {
        config: fast,
        pages,
        snapshots,
    });
    e
}

// One value has one byte string, and every byte string that decodes is that
// value's: decode(encode(x)) == x and encode(decode(b)) == b. Every variant
// of every record is in these lists (the list of decisions is also checked to
// reach every tag the encoder writes).
#[test]
fn every_record_round_trips_canonically() {
    let mut tags = BTreeSet::new();
    for (i, d) in every_decision().into_iter().enumerate() {
        let body = DecisionBody {
            seq: i as u64,
            prev: crate::log::sha256(&[i as u8]),
            policy: crate::log::sha256(b"p"),
            input: 3,
            decision: d,
        };
        let bytes = body.encode();
        tags.insert(bytes[crate::record::DECISION_MAGIC.len() + 2 + 8 + 32 + 32 + 8]);
        let back = DecisionBody::decode(&bytes, 0).unwrap();
        assert_eq!(back, body);
        assert_eq!(back.encode(), bytes);
    }
    assert_eq!(tags.len(), 26, "every decision tag was written: {tags:?}");
    let mut etags = BTreeSet::new();
    for (i, e) in every_event().into_iter().enumerate() {
        let body = InputBody {
            seq: i as u64,
            prev: crate::log::sha256(&[i as u8]),
            policy: crate::log::sha256(b"p"),
            event: e,
        };
        let bytes = body.encode();
        etags.insert(bytes[crate::record::INPUT_MAGIC.len() + 2 + 8 + 32 + 32]);
        let back = InputBody::decode(&bytes, 0).unwrap();
        assert_eq!(back, body);
        assert_eq!(back.encode(), bytes);
    }
    assert_eq!(etags.len(), 10, "every input tag was written: {etags:?}");
}

// Packet SC-3. The lane is part of the submit's canonical bytes, so the input
// receipt's digest changes with any part of it; a lane that cannot be read is
// refused under the decoder's own shape, with its offset.
#[test]
fn the_lane_is_hashed_into_the_input_receipt() {
    use crate::types::{Lane, LaneClass};
    use std::num::NonZeroU64;
    let body = |lane: Lane| {
        let mut r = req(4, vec![1, 2, 3], 2);
        r.lane = lane;
        InputBody {
            seq: 0,
            prev: Digest32::ZERO,
            policy: crate::log::sha256(b"p"),
            event: InputEvent::Submit(r),
        }
    };
    let base = Lane::interactive();
    let variants = [
        base,
        Lane {
            class: LaneClass::BACKGROUND,
            ..base
        },
        Lane {
            class: LaneClass::MAX,
            ..base
        },
        Lane {
            agent: NonZeroU64::new(1),
            ..base
        },
        Lane {
            workflow: NonZeroU64::new(1),
            ..base
        },
        Lane {
            agent: NonZeroU64::new(1),
            workflow: NonZeroU64::new(2),
            ..base
        },
        Lane {
            agent: NonZeroU64::new(2),
            workflow: NonZeroU64::new(1),
            ..base
        },
    ];
    let mut digests = BTreeSet::new();
    for lane in variants {
        let b = body(lane);
        let bytes = b.encode();
        assert_eq!(InputBody::decode(&bytes, 0).unwrap(), b);
        // The lane is the last field of the request, and the request the last
        // of a submit: the body ends with the lane's own canonical bytes.
        assert!(bytes.ends_with(&lane.encode()), "{lane:?}");
        digests.insert(crate::log::sha256(&bytes).0);
    }
    assert_eq!(
        digests.len(),
        variants.len(),
        "every lane has its own receipt"
    );
    // A class above the maximum, an id of 0 under the some tag and an unknown
    // tag are refused, by name and offset.
    let good = body(base).encode();
    let lane_at = good.len() - base.encode().len();
    for (patch, want) in [
        (vec![8u8, 1, 1], "class=8"),
        (vec![0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 1], "agent id is 0"),
        (vec![0, 1, 9], "unknown workflow tag"),
    ] {
        let mut bad = good[..lane_at].to_vec();
        bad.extend_from_slice(&patch);
        let e = InputBody::decode(&bad, 0).unwrap_err().to_string();
        assert!(
            e.contains("sched.decode: a request lane is not readable")
                && e.contains(want)
                && e.contains("offset="),
            "{e}"
        );
    }
}

// Packet SC-3. An input body of an earlier version is refused by name, never
// read as if its submits held a lane: a version 2 submit ends at its deadline,
// and reading on would take the next bytes, or invented zeros, for a lane
// nobody sent.
#[test]
fn an_earlier_input_version_is_refused_by_name() {
    assert_eq!(crate::record::INPUT_VERSION, 3);
    let at = crate::record::INPUT_MAGIC.len();
    let good = InputBody {
        seq: 0,
        prev: Digest32::ZERO,
        policy: crate::log::sha256(b"p"),
        event: InputEvent::Submit(req(4, vec![1, 2, 3], 2)),
    }
    .encode();
    // A version 2 submit: the same bytes without the lane, version 2.
    let mut v2 = good[..good.len() - crate::types::Lane::interactive().encode().len()].to_vec();
    v2[at..at + 2].copy_from_slice(&2u16.to_le_bytes());
    let e = InputBody::decode(&v2, 100).unwrap_err().to_string();
    assert!(
        e.contains("input version 2 is no longer read")
            && e.contains("offset=114")
            && e.contains("supported=3")
            && e.contains("no lane"),
        "{e}"
    );
    let mut v1 = v2.clone();
    v1[at..at + 2].copy_from_slice(&1u16.to_le_bytes());
    let e = InputBody::decode(&v1, 0).unwrap_err().to_string();
    assert!(
        e.contains("input version 1 is no longer read") && e.contains("DAG-2a"),
        "{e}"
    );
    // A version this build never wrote is still the header's refusal.
    let mut v9 = good.clone();
    v9[at..at + 2].copy_from_slice(&9u16.to_le_bytes());
    let e = InputBody::decode(&v9, 0).unwrap_err().to_string();
    assert!(
        e.contains("unknown input version") && e.contains("version=9"),
        "{e}"
    );
    // A whole log of version 2 bodies is refused at its first frame.
    let mut log = crate::log::INPUT_LOG_MAGIC.to_vec();
    log.extend_from_slice(&crate::log::LOG_VERSION.to_le_bytes());
    log.extend_from_slice(&(v2.len() as u32).to_le_bytes());
    log.extend_from_slice(&v2);
    log.extend_from_slice(&crate::log::sha256(&v2).0);
    let e = InputLog::decode_verified(&log, crate::log::sha256(&v2))
        .unwrap_err()
        .to_string();
    assert!(e.contains("input version 2 is no longer read"), "{e}");
}

// Decisions and inputs that a real run produced reach (nearly) every tag too.
#[test]
fn real_runs_reach_the_decision_kinds_they_can() {
    let mut seen = BTreeSet::new();
    for shape in [Shape::Plain, Shape::Prefix, Shape::Recurrent] {
        for seed in SEEDS {
            let f = finished_run(seed, shape, 600);
            for d in decisions(&f.s) {
                let name = format!("{d:?}");
                seen.insert(name.split([' ', '{', '(']).next().unwrap().to_string());
            }
        }
    }
    let want = [
        "Opened",
        "Refused",
        "Queued",
        "Admitted",
        "Held",
        "Evicted",
        "SnapshotsEvicted",
        "Granted",
        "Preempted",
        "Planned",
        "NoPlan",
        "StepApplied",
        "StepFailed",
        "Cancelling",
        "Finished",
        "Ticked",
    ];
    for w in want {
        assert!(seen.contains(w), "no real run produced {w}: {seen:?}");
    }
    // `Skipped` needs a policy that declines or a step with no page for a
    // second sequence; `Faulted` needs a bug or a wrong policy. Both are
    // covered by `a_policy_answer_outside_its_options_latches_a_typed_fault`
    // and by the codec test above.
}

#[test]
fn a_damaged_record_is_refused_with_its_offset() {
    let body = DecisionBody {
        seq: 0,
        prev: Digest32::ZERO,
        policy: crate::log::sha256(b"p"),
        input: 0,
        decision: Decision::Evicted {
            need: 1,
            candidates: 1,
            victims: vec![],
            stop: EvictStop::Satisfied,
        },
    };
    let bytes = body.encode();
    for len in 0..bytes.len() {
        let e = DecisionBody::decode(&bytes[..len], 100)
            .unwrap_err()
            .to_string();
        assert!(
            e.starts_with("sched.decode: ") && e.contains("offset="),
            "{len}: {e}"
        );
    }
    let mut extra = bytes.clone();
    extra.push(0);
    assert!(DecisionBody::decode(&extra, 0)
        .unwrap_err()
        .to_string()
        .contains("bytes after"));
    let tag_at = crate::record::DECISION_MAGIC.len() + 2 + 8 + 32 + 32 + 8;
    let mut bad_tag = bytes.clone();
    bad_tag[tag_at] = 0;
    let e = DecisionBody::decode(&bad_tag, 0).unwrap_err().to_string();
    assert!(
        e.contains("unknown decision tag") && e.contains(&format!("offset={tag_at}")),
        "{e}"
    );
    let mut bad_version = bytes.clone();
    bad_version[crate::record::DECISION_MAGIC.len()] = 9;
    assert!(DecisionBody::decode(&bad_version, 0)
        .unwrap_err()
        .to_string()
        .contains("version"));
    // A count that claims more than the input holds is refused before any
    // allocation for it.
    let mut w = crate::codec::Writer::default();
    w.raw(crate::record::INPUT_MAGIC);
    w.u16(crate::record::INPUT_VERSION);
    w.u64(0);
    w.digest(&Digest32::ZERO);
    w.digest(&Digest32::ZERO);
    w.u8(0x02); // Submit
    w.u64(1);
    w.u32(u32::MAX); // a prompt of four billion tokens
    let e = InputBody::decode(&w.0, 0).unwrap_err().to_string();
    assert!(e.contains("sched.decode") && e.contains("offset="), "{e}");
    // The same for a plan.
    assert!(StepPlan::decode(&[]).is_err());
}

// Restart persistence is retired: its event, its decision and its config bytes
// read as unknown, so a later use cannot give them a second meaning.
#[test]
fn the_retired_restart_codes_are_refused() {
    let head = |magic: &[u8], version: u16| {
        let mut w = crate::codec::Writer::default();
        w.raw(magic);
        w.u16(version);
        w.u64(0);
        w.digest(&Digest32::ZERO);
        w.digest(&Digest32::ZERO);
        w
    };
    let mut event = head(crate::record::INPUT_MAGIC, crate::record::INPUT_VERSION);
    event.u8(0x08);
    let e = InputBody::decode(&event.0, 0).unwrap_err().to_string();
    assert!(e.contains("unknown event tag"), "{e}");
    let mut decision = head(crate::record::DECISION_MAGIC, crate::record::RECORD_VERSION);
    decision.u64(0);
    decision.u8(18);
    let e = DecisionBody::decode(&decision.0, 0)
        .unwrap_err()
        .to_string();
    assert!(e.contains("unknown decision tag"), "{e}");
    for code in 23..=29 {
        assert_eq!(RefusalKind::from_code(code), None);
    }
    // The two configurations differ in the one byte: 0x01 and 0x03.
    let open = |spill| {
        let mut config = cfg(true, true);
        config.spill_snapshots = spill;
        let (pages, snapshots) = pool(&config);
        InputBody {
            seq: 0,
            prev: Digest32::ZERO,
            policy: Digest32::ZERO,
            event: InputEvent::Open {
                config,
                pages,
                snapshots,
            },
        }
        .encode()
    };
    let (off, on) = (open(false), open(true));
    let differ: Vec<usize> = (0..off.len()).filter(|&i| off[i] != on[i]).collect();
    assert_eq!(differ.len(), 1);
    let at = differ[0];
    assert_eq!((off[at], on[at]), (0x01, 0x03));
    for old in [0x02, 0x04] {
        let mut bytes = off.clone();
        bytes[at] = old;
        let e = InputBody::decode(&bytes, 0).unwrap_err().to_string();
        assert!(e.contains("unknown spill_snapshots tag"), "{e}");
    }
}

// --------------------------------------------------------------- the pins

// A regression pin, not an independent value: these heads were produced by
// this implementation for this fixed script, and they pin the whole of the
// encoding and of every decision in it. A change to either flips them; then
// the change is deliberate and the pin is renewed with the reason in the commit.
// Renewed for packet SV-2: the config encoding records `checkpoint_stride`
// (tag 0x02 and the u32). This script is recurrent, and the fixture states
// stride 1, so both heads moved. Previous input head
// 125a54ba2d04548848cd179a9645577469633c118a5a3c1d78d06845986bd2bd,
// previous decision head
// 67ecdf557819ec2d4e7b284f0ebb7aa27d67f7b24183d243e5791d73fb93ea53.
// Renewed for packet DAG-2: the config encoding ends with `prefix_index`
// (one byte, 0x01 for pages here), so the input head moved; decisions do not
// carry input bytes, so the decision head did not. Previous input head
// eaf329b677ff0802185276ae71566e54f52712af3228e0efca3e43925a5aaed9.
// Renewed for the outside review of DAG-2a: input bodies are version 2 (N2)
// and the default policy's rules text states the planned-chunk rule (N3), so
// its digest, which every record carries, changed. Previous input head
// f00ca06169d6626e867b3c16eba7a5dded5e867a96576da3c11a340f26e4a410,
// previous decision head
// 06c178e8590495e2edab78ce27f23782e5e867949f37fba8193fad81fb5f267b.
// Renewed for packet SC-3: input bodies are version 3 and every submit ends
// with its lane (here interactive, no agent, no workflow: three bytes), so
// the input head moved; the core does not act on the lane and decisions carry
// no input bytes, so the decision head did not. Previous input head
// b4048728e88da39b54c51177a581c8ee08279c6521f82baf8362b0583014658d.
// Checked once for packets SC-1 and SC-3 together, at the merge of
// submit/sc3 into submit/sc1 (2026-12-19): with both, the heads are the SC-3
// values above, unchanged. SC-1 moves neither: this script runs the default
// policy, whose digest SC-1 left as it was, its new `SchedStats` counters are
// not encoded in any record, and its shrink is never answered by the
// default. No renewal was needed; none was made.
// Renewed for packet FX-5a (2026-12-23): RT_ABI_VERSION went from 3 to 4 and
// every plan's bytes carry it, so the decision head moved and the input head
// did not. Previous decision head
// 862f401cb3e157e83656aece51e97eaa8d872564027abcfed74c72dca0410af7.
// Packet MEM-6 (2026-12-25): a run no longer keeps a state at each prompt's
// exact end, and its config says so (tag 0x03 before the stride). The heads
// above stay pinned under the old rule, which is what keeps older records
// replaying; the new rule has its own.
#[test]
fn golden_chain_heads_for_a_fixed_script() {
    let heads = |prompt_end_states| {
        let c = SchedulerConfig {
            prompt_end_states,
            ..cfg(true, true)
        };
        golden(c)
    };
    let of = |a: &str, b: &str| (a.to_string(), b.to_string());
    assert_eq!(
        heads(true),
        of(
            "52e45a544155a730ff278b6aae5c806c813c46598a619b6a4204bea7259cd40f",
            "a4cd78bdba004fe0cf70532c7448db255f4dd5b11ff04e703c025280c4e05723"
        )
    );
    assert_eq!(
        heads(false),
        of(
            "daaa3657f580d4076dd7511891dcb6710cf31f27f3a9aa47efbd9ba0bf0fb9f9",
            "7362b6e9fe5b5fb9d473005d40bae7611cf6cd50ffd91c5a512f39b32a9bbb96"
        )
    );
}

/// The tag before the stride is 0x02 or 0x03 (packet MEM-6). Any other is
/// refused by name, whatever a later reader may give it.
#[test]
fn an_unknown_tag_before_the_checkpoint_stride_is_refused() {
    let stride = 0x0123_4567u32;
    let bytes = InputBody {
        seq: 0,
        prev: Digest32::ZERO,
        policy: Digest32::ZERO,
        event: InputEvent::Open {
            config: SchedulerConfig {
                checkpoint_stride: Some(stride),
                ..cfg(true, true)
            },
            pages: Vec::new(),
            snapshots: Vec::new(),
        },
    }
    .encode();
    let four = stride.to_le_bytes();
    let at = bytes.windows(4).position(|w| w == four).unwrap() - 1;
    for tag in 0..=u8::MAX {
        let mut b = bytes.clone();
        b[at] = tag;
        let e = InputBody::decode(&b, 0).map_err(|e| e.to_string());
        match tag {
            2 | 3 => assert!(e.is_ok(), "{tag}"),
            1 => assert!(e.is_err()), // no stride: its four bytes are left over
            _ => assert!(e.unwrap_err().contains("checkpoint_stride"), "{tag}"),
        }
    }
}

/// The byte that names the prefix index also says whether a piece length
/// follows (PR-PIECE-PLAN). Every config written reads back, and no other
/// byte is read.
#[test]
fn the_piece_length_reads_back_and_other_index_tags_are_refused() {
    let body = |prefix_index, piece_tokens| InputBody {
        seq: 0,
        prev: Digest32::ZERO,
        policy: Digest32::ZERO,
        event: InputEvent::Open {
            config: SchedulerConfig {
                prefix_index,
                piece_tokens,
                resume_value: false,
                byte_budget: None,
                ..cfg(true, true)
            },
            pages: Vec::new(),
            snapshots: Vec::new(),
        },
    };
    let piece = 0x0123_4567u32;
    let indexes = [
        PrefixIndex::Pages,
        PrefixIndex::DagDecoded,
        PrefixIndex::Dag,
    ];
    for index in indexes {
        for p in [None, Some(piece)] {
            let b = body(index, p);
            assert_eq!(InputBody::decode(&b.encode(), 0).unwrap(), b);
            // Packet MEM-8: both options read back beside either.
            let budget = ByteBudget {
                bytes: u64::MAX - 1,
                page_bytes: 786_432,
                state_bytes: 20_201_472,
            };
            for byte_budget in [None, Some(budget)] {
                let mut v = b.clone();
                if let InputEvent::Open { config, .. } = &mut v.event {
                    config.resume_value = true;
                    config.byte_budget = byte_budget;
                }
                assert_eq!(InputBody::decode(&v.encode(), 0).unwrap(), v);
            }
        }
    }
    let bytes = body(PrefixIndex::Dag, Some(piece)).encode();
    let four = piece.to_le_bytes();
    let at = bytes.windows(4).position(|w| w == four).unwrap() - 1;
    for tag in 0..=u8::MAX {
        let mut b = bytes.clone();
        b[at] = tag;
        let e = InputBody::decode(&b, 0).map_err(|e| e.to_string());
        match tag {
            // 0x20 is `resume_value` (packet MEM-8), with a length or without.
            0x11..=0x13 | 0x31..=0x33 => assert!(e.is_ok(), "{tag}"),
            1..=3 | 0x21..=0x23 => assert!(e.is_err()), // no length: its bytes are left over
            // 0x40: a byte budget follows, and these bytes do not hold one.
            0x41..=0x43 | 0x51..=0x53 | 0x61..=0x63 | 0x71..=0x73 => assert!(e.is_err()),
            _ => assert!(e.unwrap_err().contains("prefix_index"), "{tag}"),
        }
    }
}

fn golden(config: SchedulerConfig) -> (String, String) {
    let mut c = session(config);
    c.submit(req(1, (1..=13).collect(), 3)).unwrap();
    let mut late = req(2, (1..=9).collect(), 2);
    late.deadline = Some(40);
    c.submit(late).unwrap();
    c.submit(req(3, vec![9, 9], 4)).unwrap();
    step(&mut c);
    c.cancel(3).unwrap();
    c.tick(3).unwrap();
    run(&mut c, scripted_answers);
    (c.input_head().to_string(), c.decision_head().to_string())
}

/// Packet MEM-5. A log that gives its receipts away as it goes writes, piece
/// by piece, the file a whole log writes, chains on from its head, and is
/// refused where a whole log is needed.
#[test]
fn a_log_that_gives_its_frames_away_writes_the_same_file() {
    fn check<B: crate::log::Body>(whole: &crate::log::Log<B>, every: usize) {
        let mut log = crate::log::Log::<B>::new();
        let mut file = crate::log::Log::<B>::encode_header();
        for (k, r) in whole.receipts().iter().enumerate() {
            if k > 0 && k % every == 0 {
                file.extend(log.take_frames());
                assert!(log.receipts().is_empty());
                let e = log.whole().unwrap_err().to_string();
                assert!(e.contains(&format!("taken={k}, held=0")), "{e}");
                // The chain's rules hold across the gap.
                assert!(log.push(whole.receipts()[k - 1].clone()).is_err());
            }
            log.push(r.clone()).unwrap();
            assert_eq!((log.len(), log.is_empty()), (k + 1, false));
            assert_eq!(log.head(), r.digest());
        }
        file.extend(log.take_frames());
        assert!(log.take_frames().is_empty());
        assert_eq!(file, whole.encode());
        assert_eq!((log.len(), log.head()), (whole.len(), whole.head()));
        assert!(!log.is_empty(), "it began, though it holds nothing");
        let part = std::panic::AssertUnwindSafe(|| log.encode());
        assert!(std::panic::catch_unwind(part).is_err(), "a part as a file");
        assert!(whole.whole().is_ok());
    }
    let f = finished_run(0x3E35, Shape::Recurrent, 200);
    for every in [1, 7] {
        check(f.s.input_log(), every);
        check(f.s.decision_log(), every);
    }
}

// The core seals an input before it checks it, so the reader may refuse no
// input for its size: one refused request would make the whole record of the
// run unreadable.
#[test]
fn every_input_the_core_seals_reads_back() {
    let reads_back = |s: &Session| {
        let b = s.input_log().encode();
        let read = InputLog::decode_verified(&b, s.input_log().head()).unwrap();
        assert_eq!(read.encode(), b);
        crate::replay::verify(
            &read,
            s.decision_log(),
            Box::new(crate::policy::FcfsLazyLru),
        )
        .unwrap();
    };
    let long = |n: usize, f: &dyn Fn(&mut Request)| {
        let mut s = session(cfg(false, true));
        let mut q = req(1, vec![1, 2], 1);
        f(&mut q);
        assert!(s.submit(q).is_err(), "{n} is over the limit");
        reads_back(&s);
    };
    long(65, &|q| q.stop_tokens = vec![3; 65]);
    long(1025, &|q| q.cache_salt = vec![3; 1025]);
    long(MAX_PROMPT_TOKENS + 1, &|q| {
        q.prompt = vec![3; MAX_PROMPT_TOKENS + 1]
    });

    let mut s = session(cfg(false, true));
    s.submit(req(1, vec![1, 2], 3)).unwrap();
    let p = s.next_step().unwrap().unwrap();
    let rows: Vec<_> = (0..300u64).map(|i| (i, 0, vec![1u32])).collect();
    assert!(s.complete_step(result_of(&p, &rows)).is_err());
    reads_back(&s);
}
