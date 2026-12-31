//! Shared helpers of the machine's tests.
//!
//! Provenance: `scripted_answers` (named differently in the source), `digest`
//! and `run` follow the source's test helpers
//! (`sandbox/scheduler/src/rt/scheduler.rs:1943`, `:1958` and `:1971` at
//! `e2ef7dc524` of `sbarteau2022/Rust-TS-Tokio-Inference-Engine`, record
//! IR-A-SCHED-01); the other helpers are written in this repository.
//!
//! The scripted engine below ([`scripted_answers`]) is input data for a pure
//! state machine: it says what token the "engine" returned for a plan the core made.
//! It is the same function the source's tests use (`scheduler.rs:1943`). It is
//! not evidence about any engine, and nothing here measures one.

use super::*;
use crate::determinism::Mode;
use sha2::{Digest, Sha256};

pub(super) fn cfg(recurrent: bool, prefix: bool) -> SchedulerConfig {
    SchedulerConfig {
        prompt_end_states: false,
        piece_tokens: None,
        resume_value: false,
        byte_budget: None,
        page_tokens: 4,
        page_count: 32,
        snapshot_count: 8,
        vocab_size: 512,
        has_recurrent: recurrent,
        mode: Mode::Deterministic,
        max_running: 4,
        max_seqs_per_step: 8,
        token_budget: 16,
        prefill_chunk: 6,
        prefix_cache: prefix,
        max_waiting: 64,
        spill_snapshots: false,
        // The source tests state stride 1 page: a checkpoint at every page
        // boundary, which is what those tests lock. Packet SV-2, §8.4.9.
        prefix_index: crate::types::PrefixIndex::Pages,
        checkpoint_stride: if recurrent { Some(1) } else { None },
    }
}

pub(super) fn dag_cfg(recurrent: bool) -> SchedulerConfig {
    SchedulerConfig {
        prefix_index: crate::types::PrefixIndex::Dag,
        ..cfg(recurrent, true)
    }
}

pub(super) fn pool(c: &SchedulerConfig) -> (Vec<PageRef>, Vec<SnapRef>) {
    (
        (0..c.page_count)
            .map(|i| PageRef {
                index: i,
                generation: 1,
            })
            .collect(),
        (0..c.snapshot_count)
            .map(|i| SnapRef {
                index: i,
                generation: 1,
            })
            .collect(),
    )
}

pub(super) fn session(c: SchedulerConfig) -> Session {
    let (pages, snaps) = pool(&c);
    match Session::open(c, pages, snaps, Box::new(crate::policy::FcfsLazyLru)) {
        Ok(s) => s,
        Err(r) => panic!("{r}"),
    }
}

pub(super) fn req(id: u64, prompt: Vec<u32>, max_new: u32) -> Request {
    Request {
        id,
        prompt,
        max_new_tokens: max_new,
        sampling: RequestSampling::Greedy,
        stop_tokens: vec![],
        cache_salt: b"test".to_vec(),
        deadline: None,
        lane: crate::types::Lane::interactive(),
    }
}

/// The scripted engine's token for the step that ends at position `last`:
/// hash(seq_id, last position) % 500 + 1 (never 0, always below the vocabulary
/// of 512). It depends on nothing else, so a request's tokens are the same
/// under any batching, preemption or cache hit, which the random test uses as
/// its reference.
pub(super) fn scripted_token(seq_id: u64, last: u64) -> u32 {
    ((seq_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ last.wrapping_mul(0xBF58_476D_1CE4_E5B9)) % 500
        + 1) as u32
}

/// Scripted engine (the source's helper at `scheduler.rs:1943`): returns the
/// per-sequence answers `(seq_id, status, tokens)` in plan order.
pub(super) fn scripted_answers(plan: &StepPlan) -> Vec<(u64, i32, Vec<u32>)> {
    plan.seqs()
        .iter()
        .map(|s| {
            let last = u64::from(s.context_len + s.query_len - 1);
            (s.seq_id, RT_OK, vec![scripted_token(s.seq_id, last)])
        })
        .collect()
}

pub(super) fn result_of(plan: &StepPlan, answers: &[(u64, i32, Vec<u32>)]) -> StepResult {
    StepResult::from_answers(plan.plan_id(), answers)
}

/// The source's plan digest (`scheduler.rs:1958`), kept so the plan
/// sequences of a run can be compared as the source compares them.
pub(super) fn digest(plan: &StepPlan) -> [u8; 32] {
    let mut h = Sha256::new();
    for s in plan.seqs() {
        h.update(s.seq_id.to_le_bytes());
        h.update(s.context_len.to_le_bytes());
        h.update(s.query_len.to_le_bytes());
        h.update(s.snapshot_in.index.to_le_bytes());
        h.update(s.snapshot_out.index.to_le_bytes());
        h.update(s.sample.seed.to_le_bytes());
    }
    for t in plan.tokens() {
        h.update(t.to_le_bytes());
    }
    for p in plan.block_table() {
        h.update(p.index.to_le_bytes());
    }
    h.finalize().into()
}

/// Drives to completion; returns completions in finish order and the plan
/// digests. Source `run`, `scheduler.rs:1971`.
pub(super) fn run(
    s: &mut Session,
    mut engine: impl FnMut(&StepPlan) -> Vec<(u64, i32, Vec<u32>)>,
) -> (Vec<Completion>, Vec<[u8; 32]>) {
    let mut done = Vec::new();
    let mut digests = Vec::new();
    for _ in 0..10_000 {
        match s.next_step().unwrap() {
            Some(plan) => {
                digests.push(digest(&plan));
                let answers = engine(&plan);
                done.extend(s.complete_step(result_of(&plan, &answers)).unwrap());
                done.extend(s.take_stray_completions());
                s.check_conservation().unwrap();
            }
            None => {
                done.extend(s.take_stray_completions());
                assert!(s.is_idle(), "stalled with work pending");
                return (done, digests);
            }
        }
    }
    panic!("did not finish");
}

/// One step: plan, answer with [`scripted_answers`], apply.
pub(super) fn step(s: &mut Session) -> StepPlan {
    let p = s.next_step().unwrap().unwrap();
    let a = scripted_answers(&p);
    s.complete_step(result_of(&p, &a)).unwrap();
    p
}

/// Everything the core's future behaviour depends on, as one string, so that
/// "this input changed nothing" is a string comparison. `rejected` is left
/// out of the counters: a refused submit counts itself there and changes
/// nothing else.
pub(super) fn fingerprint(c: &SchedulerCore) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let mut stats = c.stats;
    stats.rejected = 0;
    let _ = write!(
        s,
        "now={} tick={} next_plan={} last={:?} fault={:?} stats={stats:?} ",
        c.now, c.tick, c.next_plan_id, c.last_completed, c.fault
    );
    let _ = write!(s, "waiting={:?} requeued={:?} ", c.waiting, c.requeued);
    for q in &c.running {
        let _ = write!(
            s,
            "run[{} computed={} tokens={:?} pages={:?} hashes={:?} snap={:?} own={:?} gen={} hit={} steps={} doomed={:?}] ",
            q.req.id, q.computed, q.tokens, q.pages, q.hashes, q.snap, q.own_snaps, q.generated,
            q.prefix_hit, q.steps, q.doomed
        );
    }
    let _ = write!(
        s,
        "free_pages={:?} free_snaps={:?} cached={:?} snaps={:?} ",
        c.free_pages,
        c.free_snaps,
        c.blocks.cached().collect::<Vec<_>>(),
        c.snap_cache
            .iter()
            .map(|(h, x)| (*h, x.snap, x.users, x.last_access))
            .collect::<Vec<_>>(),
    );
    let _ = write!(
        s,
        "prompt_ends={:?} ",
        c.prompt_ends
            .iter()
            .map(|(h, x)| (*h, x.snap, x.users, x.page))
            .collect::<Vec<_>>()
    );
    let _ = write!(
        s,
        "orig={:?} off={:?} times={:?} inflight={:?}",
        c.orig_prompt_len,
        c.generated_offset,
        c.times_preempted,
        c.in_flight
            .iter()
            .map(|f| (
                f.plan_id,
                f.entries
                    .iter()
                    .map(|e| (e.seq_id, e.query_len, e.out))
                    .collect::<Vec<_>>()
            ))
            .collect::<Vec<_>>()
    );
    s
}

/// The hashes kept for held requests are their prompts' own, and only a
/// waiting request has any. Returns how many hashes are kept.
pub(super) fn check_waiting_chains(c: &SchedulerCore) -> usize {
    let pt = c.cfg.page_tokens as usize;
    for (id, chain) in &c.waiting_chains {
        let r = c.waiting.iter().find(|r| r.id == *id).expect("waiting");
        let mut parent = None;
        for (h, ids) in chain.iter().zip(r.prompt.chunks_exact(pt)) {
            assert_eq!(*h, BlockManager::chain_hash(parent, ids, &r.cache_salt));
            parent = Some(h);
        }
        assert!(chain.len() <= r.prompt.len() / pt);
    }
    c.waiting_chains.values().map(Vec::len).sum()
}

/// What a [`Double`] gets wrong. These exist only to put answers outside the
/// options in front of the core's validation, and to show that a policy may
/// hold: they are test doubles for the interface, never a shipped policy, and
/// they carry no scheduling rule of their own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Bad {
    EvictOutOfRange,
    EvictTooMany,
    EvictDuplicate,
    TakeZero,
    TakeMoreThanPending,
    TakeOverBudget,
    PreemptOutOfRange,
    HoldAlways,
    AdmitAlways,
    /// Packet SC-1: a shrink past what fits, and a shrink to nothing.
    ShrinkPastFits,
    ShrinkZero,
}

pub(super) struct Double(pub Bad);

impl crate::policy::Policy for Double {
    fn id(&self) -> crate::policy::PolicyId {
        crate::policy::PolicyId {
            name: "test-double",
            version: 1,
        }
    }
    fn rules(&self) -> &'static str {
        "delegates to fcfs-lazy-lru except for one deliberately wrong answer"
    }
    fn admission(&self, v: &crate::policy::AdmissionView) -> crate::policy::Admission {
        match self.0 {
            Bad::HoldAlways => crate::policy::Admission::Hold,
            Bad::AdmitAlways => crate::policy::Admission::Admit,
            _ => crate::policy::FcfsLazyLru.admission(v),
        }
    }
    fn evict(&self, v: &crate::policy::EvictionView<'_>) -> Vec<crate::policy::Victim> {
        use crate::policy::{Placement, Victim};
        match self.0 {
            Bad::EvictOutOfRange => vec![Victim {
                candidate: v.candidates.len(),
                placement: Placement::Drop,
            }],
            Bad::EvictTooMany => (0..=v.need as usize)
                .map(|candidate| Victim {
                    candidate,
                    placement: Placement::Drop,
                })
                .collect(),
            Bad::EvictDuplicate => (0..v.need as usize)
                .map(|_| Victim {
                    candidate: 0,
                    placement: Placement::Host,
                })
                .collect(),
            _ => crate::policy::FcfsLazyLru.evict(v),
        }
    }
    fn take(&self, v: &crate::policy::SeqView) -> crate::policy::Take {
        match self.0 {
            Bad::TakeZero => crate::policy::Take::Query(0),
            Bad::TakeOverBudget => crate::policy::Take::Query(v.pending),
            Bad::TakeMoreThanPending => crate::policy::Take::Query(v.pending + 1),
            _ => crate::policy::FcfsLazyLru.take(v),
        }
    }
    fn preempt(&self, v: &crate::policy::PreemptView<'_>) -> Option<usize> {
        match self.0 {
            Bad::PreemptOutOfRange => Some(v.candidates.len()),
            _ => crate::policy::FcfsLazyLru.preempt(v),
        }
    }
    fn shrink(&self, v: &crate::policy::ShrinkView) -> Option<u32> {
        match self.0 {
            Bad::ShrinkPastFits => Some(v.fits + 1),
            Bad::ShrinkZero => Some(0),
            _ => None,
        }
    }
}

pub(super) fn session_with(c: SchedulerConfig, policy: Box<dyn crate::policy::Policy>) -> Session {
    let (pages, snaps) = pool(&c);
    match Session::open(c, pages, snaps, policy) {
        Ok(s) => s,
        Err(r) => panic!("{r}"),
    }
}

/// The decisions kept so far, in order.
pub(super) fn decisions(s: &Session) -> Vec<Decision> {
    s.decision_log()
        .receipts()
        .iter()
        .map(|r| r.body().decision.clone())
        .collect()
}

/// Where a prefill of `len` ids must stop: every multiple of `chunk`, and the
/// end. The tests' own statement of the plan, not the code under test.
pub(super) fn planned_cuts(len: usize, chunk: u32) -> Vec<u32> {
    let len = len as u32;
    (chunk..len)
        .step_by(chunk as usize)
        .chain(Some(len))
        .collect()
}

/// The same where pieces also end at spans: as well where the next whole page
/// would pass the end of the span an id is in.
pub(super) fn planned_turn_cuts(spans: &[Span], piece: u32, page: u32) -> Vec<u32> {
    let len = spans.last().unwrap().end;
    let ends = |at: u32| {
        let span = spans.iter().find(|s| s.end >= at).unwrap();
        at == len || at.is_multiple_of(piece) || (at.is_multiple_of(page) && at + page > span.end)
    };
    (1..=len).filter(|&at| ends(at)).collect()
}
