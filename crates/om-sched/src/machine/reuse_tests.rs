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

// ------------------------------------------------- packet SC-1b: calibration

/// A policy that answers as `inner` and keeps every settled eviction the
/// core reports. A test double.
struct Recording<P> {
    inner: P,
    settled: Rc<std::cell::RefCell<Vec<crate::policy::Settled>>>,
}

impl<P: Policy> Policy for Recording<P> {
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
        self.inner.shrink(v)
    }
    fn settled(&self, o: &crate::policy::Settled) {
        self.settled.borrow_mut().push(*o);
    }
}

/// Twelve distinct prompts of 25 tokens through a pool of 8, then the
/// last four again.
fn churn(policy: Box<dyn Policy>) -> Session {
    let mut k = cfg(false, true);
    k.page_count = 8;
    let mut s = session_with(k, policy);
    let p = |id: u32| -> Vec<u32> { (0..25u32).map(|i| (id * 37 + i * 7) % 500 + 1).collect() };
    for id in 0..12u32 {
        s.submit(req(u64::from(id) + 1, p(id), 1)).unwrap();
        run(&mut s, scripted_answers);
    }
    for id in 8..12u32 {
        s.submit(req(u64::from(id) + 100, p(id), 1)).unwrap();
        run(&mut s, scripted_answers);
    }
    s
}

#[test]
fn every_settled_eviction_is_counted_once_and_reported_to_the_policy() {
    let seen = Rc::new(std::cell::RefCell::new(Vec::new()));
    let s = churn(Box::new(Recording {
        inner: FcfsReuse,
        settled: Rc::clone(&seen),
    }));
    let seen = seen.borrow();
    let cal = s.core.calibration();
    let (mut evicted, mut reasked) = (0u64, 0u64);
    for (_, c) in cal.cells() {
        assert!(c.reasked <= c.evicted);
        evicted += c.evicted;
        reasked += c.reasked;
    }
    // Every eviction settles at most once: the settled ones plus the ones
    // still remembered are the evictions.
    assert_eq!(
        evicted + s.core.evicted_order.len() as u64,
        s.stats().evicted_pages,
        "{:?}",
        s.stats()
    );
    assert_eq!(seen.len() as u64, evicted);
    assert_eq!(
        seen.iter().filter(|o| o.asked_again).count() as u64,
        reasked
    );
    assert!(evicted > reasked, "{evicted} {reasked}");
    // The counts of what was reported are the table's, cell by cell.
    let mut again = crate::policy::ReuseCalibration::new();
    for o in seen.iter() {
        again.settle(o.buckets, o.asked_again);
    }
    assert_eq!(&again, cal);
    // A replay rebuilds the same table.
    let r = replay(s.input_log(), Box::new(FcfsReuse)).unwrap();
    assert_eq!(r.core.calibration(), cal);
}

#[test]
fn the_default_policy_sees_the_same_kind_of_counts_and_keeps_its_digest() {
    let lru = churn(Box::new(crate::policy::FcfsLazyLru));
    let total: u64 = lru.core.calibration().cells().map(|(_, c)| c.evicted).sum();
    assert!(total > 0);
    assert_eq!(
        crate::policy::policy_digest(&crate::policy::FcfsLazyLru).to_string(),
        "d0881f6ca1f1f3dd09748412f8fa89585ea78bd4d29a16d9efa38b8c85eb0cc6"
    );
}

// ----------------------------------------------------------- packet PB-1

/// A policy that answers as `inner` and keeps the prefix depth and hits of
/// every candidate it names as a victim. A test double: what it keeps is
/// the test's, not a rule.
struct NamesVictims<P> {
    inner: P,
    named: Rc<std::cell::RefCell<Vec<(u32, u64)>>>,
}

impl<P: Policy> Policy for NamesVictims<P> {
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
        let victims = self.inner.evict(v);
        let mut named = self.named.borrow_mut();
        for x in &victims {
            let m = v.candidates[x.candidate];
            named.push((m.prefix_depth, m.hits));
        }
        victims
    }
    fn take(&self, v: &SeqView) -> Take {
        self.inner.take(v)
    }
    fn preempt(&self, v: &PreemptView<'_>) -> Option<usize> {
        self.inner.preempt(v)
    }
    fn shrink(&self, v: &ShrinkView) -> Option<u32> {
        self.inner.shrink(v)
    }
}

/// Packet PB-1. `evicted_depth_sum` and `evicted_hit_pages` count the depth
/// and the use of exactly the pages the policy evicted: a prompt cached,
/// hit once by the same prompt, then pushed out whole by a long other one.
#[test]
fn the_depth_and_hits_of_every_evicted_page_are_counted() {
    let mut k = cfg(false, true);
    k.page_count = 8;
    let named = Rc::new(std::cell::RefCell::new(Vec::new()));
    let mut s = session_with(
        k,
        Box::new(NamesVictims {
            inner: crate::policy::FcfsPrefixDepth,
            named: Rc::clone(&named),
        }),
    );
    s.submit(req(1, (1..=17).collect(), 1)).unwrap();
    run(&mut s, scripted_answers);
    s.submit(req(2, (1..=17).collect(), 1)).unwrap();
    run(&mut s, scripted_answers);
    let hit = s.stats().prefix_hit_tokens;
    assert!(hit >= 4, "the second prompt hit nothing: {:?}", s.stats());
    assert_eq!(s.stats().evicted_pages, 0, "{:?}", s.stats());
    s.submit(req(3, (100..=128).collect(), 1)).unwrap();
    run(&mut s, scripted_answers);
    let st = s.stats();
    let named = named.borrow();
    assert!(st.evicted_pages >= 1, "{st:?}");
    assert_eq!(
        st.evicted_pages,
        named.len() as u64,
        "every eviction here is the policy's: {named:?}"
    );
    assert_eq!(
        st.evicted_depth_sum,
        named.iter().map(|n| u64::from(n.0)).sum::<u64>()
    );
    assert_eq!(
        st.evicted_hit_pages,
        named.iter().filter(|n| n.1 > 0).count() as u64
    );
    assert!(st.evicted_hit_pages >= 1, "{st:?} {named:?}");
    assert!(st.evicted_depth_sum >= 1, "{st:?} {named:?}");
}
