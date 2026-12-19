//! Packet SC-1 (`evidence/review/sched-concurrency-r22.txt` D3): the core's
//! side of the reuse policy. The shrink before a preemption, the count of
//! evicted blocks asked again, and the replay of a run under `fcfs-reuse`.
//!
//! Provenance: written in this repository (2026-12-19, packet SC-1). The
//! scripted engine is input data for the state machine, not evidence about
//! any engine.

use super::support::*;
use super::*;
use crate::policy::{FcfsReuse, PolicyId, ShrinkView};
use crate::replay::{replay, verify};
use std::cell::Cell;
use std::rc::Rc;

/// A policy that answers as `inner` and counts the shrinks it answered with
/// a piece. A test double: the count is the test's, not a rule.
struct Counting<P> {
    inner: P,
    shrinks: Rc<Cell<u32>>,
}

impl<P: Policy> Policy for Counting<P> {
    fn id(&self) -> PolicyId {
        self.inner.id()
    }
    fn rules(&self) -> &'static str {
        self.inner.rules()
    }
    fn admission(&self, v: &crate::policy::AdmissionView) -> Admission {
        self.inner.admission(v)
    }
    fn evict(&self, v: &EvictionView<'_>) -> Vec<crate::policy::Victim> {
        self.inner.evict(v)
    }
    fn take(&self, v: &SeqView) -> Take {
        self.inner.take(v)
    }
    fn preempt(&self, v: &PreemptView<'_>) -> Option<usize> {
        self.inner.preempt(v)
    }
    fn shrink(&self, v: &ShrinkView) -> Option<u32> {
        let a = self.inner.shrink(v);
        if a.is_some() {
            self.shrinks.set(self.shrinks.get() + 1);
        }
        a
    }
}

/// One decoding request that grows and one long prefill beside it, on a
/// pool of 8 pages: the prefill runs short of pages while the decode holds
/// its own.
fn growing_pair(policy: Box<dyn Policy>) -> (Session, Vec<Completion>) {
    let mut k = cfg(false, false);
    k.page_count = 8;
    let mut s = session_with(k, policy);
    s.submit(req(1, (1..=6).collect(), 20)).unwrap();
    s.submit(req(2, (100..=129).collect(), 2)).unwrap();
    let (done, _) = run(&mut s, scripted_answers);
    (s, done)
}

fn tokens(done: &[Completion]) -> BTreeMap<u64, Vec<u32>> {
    done.iter().map(|c| (c.id, c.tokens.clone())).collect()
}

#[test]
fn a_short_prefill_shrinks_before_anything_is_preempted_under_fcfs_reuse() {
    let shrinks = Rc::new(Cell::new(0));
    let (reuse, reuse_done) = growing_pair(Box::new(Counting {
        inner: FcfsReuse,
        shrinks: Rc::clone(&shrinks),
    }));
    let (lru, lru_done) = growing_pair(Box::new(crate::policy::FcfsLazyLru));
    assert!(shrinks.get() >= 1, "no shrink was answered");
    assert!(
        lru.stats().preemptions >= 1,
        "the workload does not press the pool: {:?}",
        lru.stats()
    );
    assert!(
        reuse.stats().preemptions < lru.stats().preemptions,
        "reuse {:?} lru {:?}",
        reuse.stats(),
        lru.stats()
    );
    assert_eq!(
        tokens(&reuse_done),
        tokens(&lru_done),
        "a request's tokens moved"
    );
    assert!(reuse.stats().preempted_tokens < lru.stats().preempted_tokens);
    // The step at which the default first preempts is a shrink under reuse:
    // its first preemption comes at least one plan later.
    let plans_before_first_preemption = |s: &Session| {
        decisions(s)
            .iter()
            .take_while(|d| !matches!(d, Decision::Preempted { .. }))
            .filter(|d| matches!(d, Decision::Planned { .. }))
            .count()
    };
    assert!(plans_before_first_preemption(&reuse) > plans_before_first_preemption(&lru));
}

#[test]
fn the_default_policy_never_shrinks() {
    let shrinks = Rc::new(Cell::new(0));
    let _ = growing_pair(Box::new(Counting {
        inner: crate::policy::FcfsLazyLru,
        shrinks: Rc::clone(&shrinks),
    }));
    assert_eq!(shrinks.get(), 0);
}

#[test]
fn an_evicted_block_computed_again_is_counted_once_and_an_adopt_is_not() {
    let mut k = cfg(false, true);
    k.page_count = 8;
    let mut s = session_with(k, Box::new(FcfsReuse));
    s.submit(req(1, (1..=17).collect(), 1)).unwrap();
    run(&mut s, scripted_answers);
    assert_eq!(s.stats().evicted_reasked_blocks, 0);
    // A long other prompt takes the pool: the first request's blocks go.
    s.submit(req(2, (100..=128).collect(), 1)).unwrap();
    run(&mut s, scripted_answers);
    let evicted = s.stats().evicted_pages;
    assert!(evicted >= 1, "{:?}", s.stats());
    assert_eq!(
        s.stats().evicted_reasked_blocks,
        0,
        "nothing asked again yet"
    );
    // The first prompt again: what was evicted of it is computed again.
    s.submit(req(3, (1..=17).collect(), 1)).unwrap();
    run(&mut s, scripted_answers);
    let reasked = s.stats().evicted_reasked_blocks;
    assert!(reasked >= 1, "{:?}", s.stats());
    assert!(reasked <= s.stats().evicted_pages);
    // The same blocks are in the cache now: a fourth run of the prompt hits
    // them and counts nothing more.
    let before = s.stats();
    s.submit(req(4, (1..=17).collect(), 1)).unwrap();
    run(&mut s, scripted_answers);
    if s.stats().evicted_pages == before.evicted_pages {
        assert_eq!(s.stats().evicted_reasked_blocks, reasked);
    }
    // The memory is bounded by the pool.
    assert!(s.core.evicted_order.len() <= 8);
    assert_eq!(s.core.evicted_order.len(), s.core.evicted_hashes.len());
}

#[test]
fn the_evicted_memory_keeps_only_the_last_page_count_hashes() {
    let mut k = cfg(false, true);
    k.page_count = 8;
    let mut s = session_with(k, Box::new(FcfsReuse));
    for id in 0..12u64 {
        let p = (0..25u32)
            .map(|i| (id as u32 * 37 + i * 7) % 500 + 1)
            .collect();
        s.submit(req(id + 1, p, 1)).unwrap();
        run(&mut s, scripted_answers);
    }
    assert!(s.stats().evicted_pages > 8, "{:?}", s.stats());
    assert_eq!(s.core.evicted_order.len(), 8);
    assert_eq!(s.core.evicted_hashes.len(), 8);
    // The kept ones are the last evicted.
    let orders: Vec<u64> = s.core.evicted_order.keys().copied().collect();
    let last = s.core.evicted_next;
    assert_eq!(orders, (last - 8..last).collect::<Vec<_>>());
}

#[test]
fn a_run_under_fcfs_reuse_replays_byte_for_byte_and_not_under_the_default() {
    let mut k = cfg(false, true);
    k.page_count = 10;
    let mut s = session_with(k, Box::new(FcfsReuse));
    let shared: Vec<u32> = (1..=8).collect();
    for id in 1..=9u64 {
        let mut p = if id % 3 == 0 { shared.clone() } else { vec![] };
        p.extend((0..10).map(|i| 200 + 17 * id as u32 + i));
        s.submit(req(id, p, 6)).unwrap();
    }
    run(&mut s, scripted_answers);
    assert!(
        s.stats().evicted_pages > 0 && s.stats().preemptions + s.stats().evicted_pages > 0,
        "{:?}",
        s.stats()
    );
    let r = replay(s.input_log(), Box::new(FcfsReuse)).unwrap();
    assert_eq!(r.decisions.encode(), s.decision_log().encode());
    assert_eq!(fingerprint(&r.core), fingerprint(&s.core));
    verify(s.input_log(), s.decision_log(), Box::new(FcfsReuse)).unwrap();
    // The digest in the receipts names fcfs-reuse: the default refuses it.
    assert!(verify(
        s.input_log(),
        s.decision_log(),
        Box::new(crate::policy::FcfsLazyLru)
    )
    .is_err());
}
