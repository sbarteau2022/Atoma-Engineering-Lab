//! Each limit of the core at its last value and one past it, and the counts
//! and conditions no other test looked at.
//!
//! Provenance: written in this repository, 2026-12-28, for the planted faults
//! that the suite did not notice (`evidence/crate-audit/om-sched/`).

use super::support::*;
use super::*;
use crate::log::Body;
use crate::policy::{AdmissionView, FcfsLane, FcfsLazyLru, FcfsReuse, WidthCost};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// What a [`Watch`] was shown.
#[derive(Default)]
struct Shown {
    admissions: Vec<AdmissionView>,
    widths: Vec<Vec<WidthCost>>,
    slot_free: Vec<bool>,
}

/// `fcfs-lazy-lru`, except where a test sets another answer, with a record of
/// what it was shown.
#[derive(Default)]
struct Watch {
    shown: Rc<RefCell<Shown>>,
    order: Option<fn(usize) -> Vec<usize>>,
    admission_preempt: Option<usize>,
    skip: bool,
    /// How many of the next admissions it holds.
    hold: Rc<Cell<u32>>,
}

impl Policy for Watch {
    fn id(&self) -> crate::policy::PolicyId {
        FcfsLazyLru.id()
    }
    fn rules(&self) -> &'static str {
        "watched"
    }
    fn admission(&self, v: &AdmissionView) -> Admission {
        self.shown.borrow_mut().admissions.push(*v);
        if self.hold.get() > 0 {
            self.hold.set(self.hold.get() - 1);
            return Admission::Hold;
        }
        FcfsLazyLru.admission(v)
    }
    fn admission_order(&self, v: &crate::policy::WaitingView<'_>) -> Option<Vec<usize>> {
        self.order.map(|f| f(v.waiting.len()))
    }
    fn admission_preempt(&self, v: &AdmissionPreemptView<'_>) -> Option<usize> {
        self.shown.borrow_mut().slot_free.push(v.slot_free);
        self.admission_preempt.filter(|_| !v.candidates.is_empty())
    }
    fn evict(&self, v: &EvictionView<'_>) -> Vec<crate::policy::Victim> {
        FcfsLazyLru.evict(v)
    }
    fn take(&self, v: &SeqView) -> Take {
        if self.skip {
            Take::Skip
        } else {
            FcfsLazyLru.take(v)
        }
    }
    fn preempt(&self, v: &PreemptView<'_>) -> Option<usize> {
        FcfsLazyLru.preempt(v)
    }
    fn width(&self, v: &WidthView<'_>) -> Option<u32> {
        self.shown.borrow_mut().widths.push(v.table.to_vec());
        None
    }
}

fn watched(k: SchedulerConfig) -> (Session, Rc<RefCell<Shown>>) {
    let w = Watch::default();
    let shown = w.shown.clone();
    (session_with(k, Box::new(w)), shown)
}

fn held(s: &Session) -> usize {
    let is_held = |d: &&Decision| matches!(d, Decision::Held { .. });
    decisions(s).iter().filter(is_held).count()
}

/// The cached block at `depth` of request `prompt`'s chain.
fn block(prompt: &[u32], depth: usize) -> BlockHash {
    let mut h = None;
    for ids in prompt.as_chunks::<4>().0.iter().take(depth) {
        h = Some(BlockManager::chain_hash(h.as_ref(), ids, b"test"));
    }
    h.unwrap()
}

/// What the core asked of the disk, by an input or by a test's own call.
fn asked(s: &mut Session) -> Vec<IoAction> {
    let mut io = s.take_io();
    io.append(&mut s.core.io);
    io
}

/// Confirms every page and checkpoint on its way to the disk, but those
/// `keep` says are not there yet.
fn confirm(s: &mut Session, keep: impl Fn(&IoAction) -> bool) {
    for a in asked(s) {
        match &a {
            a if keep(a) => {}
            IoAction::SpillSnapshot { hash, .. } => s.spilled(*hash).unwrap(),
            IoAction::SpillPage { hash, .. } => s.page_spilled(*hash).unwrap(),
            _ => {}
        }
    }
}

fn run_confirmed(s: &mut Session) {
    while let Some(p) = s.next_step().unwrap() {
        confirm(s, |_| false);
        let a = scripted_answers(&p);
        s.complete_step(result_of(&p, &a)).unwrap();
    }
    confirm(s, |_| false);
}

fn spilling() -> SchedulerConfig {
    SchedulerConfig {
        spill_snapshots: true,
        ..cfg(true, true)
    }
}

#[test]
fn a_configuration_opens_at_each_limit_and_not_past_it() {
    let open = |change: fn(&mut SchedulerConfig)| {
        let mut k = cfg(false, false);
        change(&mut k);
        let (pages, snaps) = pool(&k);
        validate_open(&k, &pages, &snaps).err().map(|e| e.kind)
    };
    assert_eq!(open(|k| k.max_seqs_per_step = 256), None);
    assert_eq!(open(|k| k.token_budget = 1 << 20), None);
    assert_eq!(open(|k| k.prefill_chunk = 1 << 20), None);
    assert_eq!(
        open(|k| k.prefill_chunk = (1 << 20) + 1),
        Some(RefusalKind::ConfigBudget)
    );
    let most = MAX_POOL_ENTRIES as u32;
    let past = Some(RefusalKind::ConfigPool);
    assert_eq!(open(|k| k.page_count = MAX_POOL_ENTRIES as u32), None);
    assert_eq!(open(|k| k.snapshot_count = MAX_POOL_ENTRIES as u32), None);
    assert_eq!(open(|k| k.page_count = MAX_POOL_ENTRIES as u32 + 1), past);
    assert_eq!(
        open(|k| k.snapshot_count = MAX_POOL_ENTRIES as u32 + 1),
        past
    );
    assert_eq!(most, 1 << 22);
    // A slot whose only fault is its generation, or its index.
    let k = cfg(false, false);
    let (pages, snaps) = pool(&k);
    for (index, generation) in [(0, 0), (k.snapshot_count, 1)] {
        let mut bad = snaps.clone();
        bad[0] = SnapRef { index, generation };
        assert_eq!(
            validate_open(&k, &pages, &bad).err().map(|e| e.kind),
            past,
            "slot {index}, generation {generation}"
        );
    }
}

#[test]
fn a_request_is_taken_at_each_limit_and_not_past_it() {
    let s = session(cfg(false, false));
    let ask = |change: fn(&mut Request)| {
        let mut r = req(1, vec![1, 2, 3, 4], 1);
        change(&mut r);
        s.core.check_submit(&r).err().map(|e| e.kind)
    };
    assert_eq!(ask(|r| r.stop_tokens = vec![9; MAX_STOP_TOKENS]), None);
    assert_eq!(ask(|r| r.cache_salt = vec![9; MAX_SALT_BYTES]), None);
    for past in [
        ask(|r| r.stop_tokens = vec![9; MAX_STOP_TOKENS + 1]),
        ask(|r| r.cache_salt = vec![9; MAX_SALT_BYTES + 1]),
    ] {
        assert_eq!(past, Some(RefusalKind::FieldTooLong));
    }
    // 4 + (2^32 - 5) positions are countable, though no pool holds them.
    assert_eq!(
        ask(|r| r.max_new_tokens = u32::MAX - 4),
        Some(RefusalKind::ExceedsPool)
    );
    assert_eq!(
        ask(|r| r.max_new_tokens = u32::MAX - 3),
        Some(RefusalKind::PositionsOverflow)
    );
    let seeded = |temperature, top_p| RequestSampling::Seeded {
        temperature,
        top_p,
        top_k: 0,
        seed: 1,
    };
    for (temperature, top_p, taken) in [
        (0.5, 1.0, true),
        (0.0, 1.0, false),
        (0.5, 0.0, false),
        (0.5, 1.5, false),
    ] {
        let mut r = req(1, vec![1], 1);
        r.sampling = seeded(temperature, top_p);
        assert_eq!(
            s.core.check_submit(&r).is_ok(),
            taken,
            "{temperature} {top_p}"
        );
    }
}

/// An admission order may name 16 requests, and not 17.
#[test]
fn an_admission_order_holds_at_most_the_window() {
    let first = |n: usize| {
        let order: fn(usize) -> Vec<usize> = match n {
            16 => |_| (0..16).collect(),
            _ => |w| (0..w.min(17)).collect(),
        };
        let mut s = session_with(
            cfg(false, false),
            Box::new(Watch {
                order: Some(order),
                ..Watch::default()
            }),
        );
        for id in 1..=20 {
            s.submit(req(id, vec![1], 1)).unwrap();
        }
        s.next_step().err().map(|e| (e.kind, e.detail))
    };
    assert_eq!(MAX_ADMISSION_WINDOW, 16);
    assert_eq!(first(16), None);
    assert_eq!(
        first(17),
        Some((RefusalKind::PolicyAnswer, [POINT_ORDER, 0, 20]))
    );
}

/// The policy is told whether the waiting request has a slot, and a kept
/// request is the only one an admission may not preempt.
#[test]
fn an_admission_preemption_sees_the_slot_and_spares_the_kept_request() {
    let mut k = cfg(false, false);
    k.max_running = 2;
    let w = Watch {
        order: Some(|n| (0..n.min(1)).collect()),
        ..Watch::default()
    };
    let shown = w.shown.clone();
    let mut s = session_with(k, Box::new(w));
    for id in 1..=2 {
        s.submit(req(id, vec![1, 2], 4)).unwrap();
    }
    step(&mut s);
    assert!(shown.borrow().slot_free.is_empty());
    s.submit(req(3, vec![1, 2], 4)).unwrap();
    s.next_step().unwrap().unwrap();
    assert_eq!(shown.borrow().slot_free, [false], "both slots are taken");

    let w = Watch {
        admission_preempt: Some(0),
        ..Watch::default()
    };
    let mut s = session_with(cfg(false, false), Box::new(w));
    for id in 1..=2 {
        s.submit(req(id, vec![1, 2], 4)).unwrap();
    }
    step(&mut s);
    let waiting = WaitingEntry {
        request: 9,
        class: 0,
        requeued: false,
        overtaken: 0,
    };
    s.core.kept = Some(1);
    assert!(!s.core.admission_preempt(waiting, true).unwrap());
    assert_eq!(s.core.running_ids(), [1, 2]);
    s.core.kept = Some(2);
    assert!(s.core.admission_preempt(waiting, true).unwrap());
    assert_eq!(s.core.running_ids(), [2]);
}

/// What an admission is counted to need: the first piece of what is left of
/// the prompt, the pages promised earlier in the pass, and those that come
/// back from the disk.
#[test]
fn an_admission_counts_what_is_promised_and_what_comes_back() {
    let (mut s, shown) = watched(cfg(false, true));
    let prompt: Vec<u32> = (1..=9).collect();
    s.submit(req(1, prompt.clone(), 1)).unwrap();
    run(&mut s, scripted_answers);
    shown.borrow_mut().admissions.clear();
    // Two pages hit, one id left: one page, not a piece's worth.
    s.submit(req(2, prompt, 1)).unwrap();
    s.submit(req(3, (100..109).collect(), 1)).unwrap();
    s.next_step().unwrap().unwrap();
    let seen = |i: usize| {
        let v = shown.borrow().admissions[i];
        (v.hit_tokens, v.pages_needed, v.prompt_pages)
    };
    assert_eq!(seen(0), (8, 1, 1));
    // One promised, two for the first piece of 6 ids, three for the prompt.
    assert_eq!(seen(1), (0, 3, 4));
    assert_eq!(s.stats().admitted, 3);
    let hits: Vec<u64> = s.core.meta.values().map(|m| m.hits).collect();
    assert_eq!(hits.iter().filter(|&&h| h == 1).count(), 2, "{hits:?}");

    let (mut s, shown) = watched(spilling());
    let prompt: Vec<u32> = (1..=13).collect();
    s.submit(req(1, prompt.clone(), 1)).unwrap();
    run_confirmed(&mut s);
    s.core.evict_pages(32, 0).unwrap();
    confirm(&mut s, |_| false);
    assert!(s.core.blocks.cached().next().is_none(), "all on disk");
    shown.borrow_mut().admissions.clear();
    s.submit(req(2, prompt, 1)).unwrap();
    s.submit(req(3, (100..109).collect(), 1)).unwrap();
    s.next_step().unwrap().unwrap();
    let seen = |i: usize| {
        let v = shown.borrow().admissions[i];
        (v.hit_tokens, v.pages_needed, v.prompt_pages)
    };
    // Three pages come back and one is for the last id. The three are taken
    // at once, so the next request is told of the one alone.
    assert_eq!(seen(0), (12, 4, 4));
    assert_eq!(seen(1), (0, 2, 4));
}

/// A checkpoint on disk is brought back when three slots can be had, also
/// when they are exactly three.
#[test]
fn a_checkpoint_comes_back_into_the_third_slot() {
    let mut k = spilling();
    k.snapshot_count = 3;
    let mut s = session(k);
    let prompt: Vec<u32> = (1..=9).collect();
    s.submit(req(1, prompt.clone(), 1)).unwrap();
    run_confirmed(&mut s);
    s.core.evict_snapshots(3, None).unwrap();
    confirm(&mut s, |_| false);
    assert_eq!(s.core.free_snapshot_count(), 3);
    s.submit(req(2, prompt, 1)).unwrap();
    s.next_step().unwrap().unwrap();
    // One slot was free for a checkpoint beside the two of the request.
    assert_eq!(s.stats().restored_snapshots, 1);
    assert_eq!(s.stats().prefix_hit_tokens, 4);
}

/// A page goes to the disk for a checkpoint that is there, or on its way.
#[test]
fn a_page_follows_its_checkpoint_to_the_disk() {
    for arrived in [true, false] {
        let mut s = session(spilling());
        let prompt: Vec<u32> = (1..=5).collect();
        s.submit(req(1, prompt.clone(), 1)).unwrap();
        run_confirmed(&mut s);
        let evicted = s.stats().evicted_snapshots;
        s.core.evict_snapshots(1, None).unwrap();
        assert_eq!(s.stats().evicted_snapshots, evicted + 1);
        confirm(&mut s, |_| !arrived);
        s.core.evict_pages(1, 0).unwrap();
        let io = asked(&mut s);
        let hash = block(&prompt, 1);
        let went = |a: &IoAction| matches!(a, IoAction::SpillPage { hash: h, .. } if *h == hash);
        assert!(io.iter().any(went), "arrived {arrived}: {io:?}");
        assert_eq!(s.stats().evicted_snapshots, evicted + 1);
    }
    // With its checkpoint in a slot, both go and both are counted.
    let mut s = session(spilling());
    s.submit(req(1, (1..=5).collect(), 1)).unwrap();
    run_confirmed(&mut s);
    s.core.evict_pages(1, 0).unwrap();
    assert_eq!(s.stats().evicted_snapshots, 1);
}

/// A hit stops at the last block that is on the disk only, though a later
/// one is still in the cache.
#[test]
fn a_hit_does_not_go_from_the_disk_back_to_the_cache() {
    let mut s = session(spilling());
    let prompt: Vec<u32> = (1..=13).collect();
    s.submit(req(1, prompt.clone(), 1)).unwrap();
    run_confirmed(&mut s);
    let first = s.core.blocks.page_of(&block(&prompt, 1)).unwrap();
    let meta = s.core.meta[&pkey(first)];
    s.core.evict_one(meta).unwrap();
    s.core.free_pages.insert(pkey(first));
    confirm(&mut s, |_| false);
    assert!(s.core.on_disk_only(&block(&prompt, 1)));
    assert!(s.core.blocks.page_of(&block(&prompt, 2)).is_some());
    s.submit(req(2, prompt, 1)).unwrap();
    s.next_step().unwrap().unwrap();
    assert_eq!(s.stats().prefix_hit_tokens, 4);
}

/// Evicting under children says whether it found all it was asked for.
#[test]
fn evicting_under_children_says_why_it_stopped() {
    for (need, stop) in [(2, EvictStop::Satisfied), (9, EvictStop::NoUsableVictim)] {
        let mut s = session(cfg(false, true));
        s.submit(req(1, (1..=13).collect(), 1)).unwrap();
        run(&mut s, scripted_answers);
        s.core.pending.clear();
        s.core.evict_under_children(need).unwrap();
        assert!(
            matches!(&s.core.pending[..], [Decision::Evicted { stop: w, .. }] if *w == stop),
            "{need}: {:?}",
            s.core.pending
        );
    }
}

/// The states kept at a prompt's end are counted as cached, and as evicted
/// when their page goes.
#[test]
fn a_prompt_end_state_is_counted_and_goes_with_its_page() {
    let mut k = cfg(true, true);
    (k.prompt_end_states, k.checkpoint_stride) = (true, Some(2));
    let mut s = session(k);
    s.submit(req(1, (1..=12).collect(), 1)).unwrap();
    run(&mut s, scripted_answers);
    let (ends, slots) = (s.core.prompt_ends.len(), s.core.snap_cache.len());
    assert!(ends == 1 && slots >= 1, "{ends} {slots}");
    assert_eq!(s.core.cached_snapshot_count(), ends + slots);
    assert_eq!(s.stats().cached_snapshots, (ends + slots) as u64);
    let page = s.core.prompt_ends.values().next().unwrap().page;
    s.core.drop_prompt_ends_for_page(page).unwrap();
    assert_eq!(s.stats().evicted_snapshots, 1);
    assert_eq!(s.core.cached_snapshot_count(), slots);
    s.check_conservation().unwrap();
}

/// A budget the folder just fits drops nothing; one byte less drops, and
/// each file is counted under its kind. The first budget comes before the
/// first file of either kind.
#[test]
fn the_disk_holds_exactly_its_budget() {
    let mut s = session(spilling());
    s.disk_budget(1 << 20, 3, 10).unwrap();
    s.submit(req(1, (1..=13).collect(), 1)).unwrap();
    run_confirmed(&mut s);
    s.core.evict_pages(32, 0).unwrap();
    confirm(&mut s, |_| false);
    let full = s.core.disk_bytes();
    assert_eq!(full, 3 * 3 + 3 * 10);
    s.disk_budget(full, 3, 10).unwrap();
    s.core.fit_disk();
    assert_eq!(s.core.disk_bytes(), full);
    s.disk_budget(0, 3, 10).unwrap();
    s.core.fit_disk();
    let stats = s.stats();
    assert_eq!((stats.dropped_snapshots, stats.dropped_pages), (3, 3));
    assert_eq!(s.core.disk_bytes(), 0);

    // Too late: a file is on its way, whether or not its confirm finds it
    // stale.
    for (stale, checkpoint_only) in [(false, false), (true, false), (false, true)] {
        let mut s = session(spilling());
        s.submit(req(1, (1..=13).collect(), 1)).unwrap();
        run_confirmed(&mut s);
        if checkpoint_only {
            s.core.evict_snapshots(1, None).unwrap();
        } else {
            s.core.evict_pages(32, 0).unwrap();
        }
        if stale {
            for h in s.core.page_spill_pending.clone().keys() {
                s.core.outdate_pending(h, true);
            }
        }
        confirm(&mut s, |_| false);
        assert_eq!(s.stats().spilled_snapshots == 0, stale);
        assert!(s.disk_budget(9, 1, 2).is_err(), "a file was never counted");
    }
}

/// Measured steps reach the width rule and the record by their rows, the
/// widest step included.
#[test]
fn a_step_of_every_slot_is_measured_like_any_other() {
    let mut k = cfg(false, false);
    k.max_running = 2;
    let (mut s, shown) = watched(k);
    s.submit(req(1, vec![1], 8)).unwrap();
    s.submit(req(2, vec![1], 4)).unwrap();
    let mut ns = 0;
    while let Some(p) = s.next_step().unwrap() {
        ns += 100;
        let mut r = result_of(&p, &scripted_answers(&p));
        r.encode_ns = ns;
        s.complete_step(r).unwrap();
    }
    // Every step is a decode of one id a row: 4 of two rows (100 to 400 ns),
    // then 4 of one (500 to 800).
    let cost = |rows, count, mean_ns_per_row| WidthCost {
        rows,
        count,
        mean_ns_per_row,
    };
    let last = shown.borrow().widths.last().cloned().unwrap();
    assert_eq!(last, [cost(1, 4, 650), cost(2, 4, 125)]);
    let of = |c: RowCost| (c.rows, c.count, c.mean_ns_per_row);
    let kept: Vec<_> = s.core.row_costs().into_iter().map(of).collect();
    assert_eq!(kept, [(1, 4, 650), (2, 4, 125)]);
}

/// A queue whose head is held is stalled, not idle, and is asked about twice
/// when nothing runs; once when something does.
#[test]
fn a_held_queue_is_stalled() {
    let reason = |s: &mut Session| match s.apply(InputEvent::RequestStep) {
        Output::NoPlan { reason, .. } => reason,
        o => panic!("{o:?}"),
    };
    let mut s = session_with(cfg(false, false), Box::new(Double(Bad::HoldAlways)));
    assert_eq!(reason(&mut s), NoPlanReason::Idle);
    s.submit(req(1, vec![1], 1)).unwrap();
    assert_eq!(reason(&mut s), NoPlanReason::Stalled);
    assert_eq!(held(&s), 2);

    let mut k = cfg(false, false);
    k.page_count = 2;
    let w = Watch {
        skip: true,
        ..Watch::default()
    };
    let mut s = session_with(k, Box::new(w));
    s.submit(req(1, (1..=5).collect(), 1)).unwrap();
    s.submit(req(2, (1..=5).collect(), 1)).unwrap();
    assert_eq!(reason(&mut s), NoPlanReason::Stalled);
    assert_eq!((s.core.running_ids(), held(&s)), (vec![1], 1));
}

/// A step ends when its budget is spent: the next sequence is not asked.
#[test]
fn a_spent_budget_ends_the_step() {
    let mut k = cfg(false, false);
    k.token_budget = 1;
    let mut s = session(k);
    s.submit(req(1, vec![1], 2)).unwrap();
    s.submit(req(2, vec![1], 2)).unwrap();
    assert_eq!(step(&mut s).seqs().len(), 1);
    let skipped = |d: &Decision| matches!(d, Decision::Skipped { .. });
    assert!(!decisions(&s).iter().any(skipped));
}

/// What is asked about a request or the core as a whole.
#[test]
fn in_flight_and_doomed_are_said_of_the_right_request() {
    let mut s = session(cfg(false, false));
    s.submit(req(1, vec![1], 4)).unwrap();
    s.submit(req(2, vec![1], 4)).unwrap();
    assert!(!s.core.has_in_flight());
    s.next_step().unwrap().unwrap();
    assert!(s.core.has_in_flight());
    let doomed = |s: &Session| [1, 2, 3].map(|id| s.core.is_doomed(id));
    assert_eq!(doomed(&s), [false; 3]);
    s.cancel(1).unwrap();
    assert_eq!(doomed(&s), [true, false, false]);
}

/// A page or a slot that is lost, or held twice, is told.
#[test]
fn conservation_notices_what_is_lost_and_what_is_held_twice() {
    let open = || {
        let mut s = session(cfg(true, true));
        s.submit(req(1, (1..=5).collect(), 4)).unwrap();
        step(&mut s);
        s.core.check_conservation().unwrap();
        s.core
    };
    let site = |c: &SchedulerCore| c.check_conservation().unwrap_err().detail[0];
    let mut c = open();
    c.free_pages.pop_first();
    let lost_page = site(&c);
    let mut c = open();
    let cached = c.blocks.cached().next().unwrap().1;
    c.free_pages.insert(pkey(cached));
    assert_eq!(site(&c), lost_page, "a page both free and cached");
    let mut c = open();
    c.free_snaps.pop_first();
    let lost_slot = site(&c);
    assert_ne!(lost_page, lost_slot);
    let mut c = open();
    let own = c.running[0].own_snaps[0];
    c.free_snaps.insert(skey(own));
    assert_eq!(site(&c), lost_slot, "a slot both free and held");
}

/// A block that came back into another page is found there.
#[test]
fn the_typed_index_follows_a_block_to_its_new_page() {
    let mut k = spilling();
    k.prefix_index = crate::types::PrefixIndex::Dag;
    let mut s = session(k);
    let prompt: Vec<u32> = (1..=13).collect();
    s.submit(req(1, prompt.clone(), 1)).unwrap();
    run_confirmed(&mut s);
    let at = |s: &Session| s.core.blocks.page_of(&block(&prompt, 1));
    let before = at(&s).unwrap();
    s.core.evict_pages(32, 0).unwrap();
    confirm(&mut s, |_| false);
    // The page it had is taken by another request before it comes back.
    s.submit(req(2, (100..=105).collect(), 9)).unwrap();
    step(&mut s);
    s.submit(req(3, prompt.clone(), 1)).unwrap();
    run_confirmed(&mut s);
    assert_ne!(at(&s), Some(before));
    let hits = s.stats().prefix_hit_tokens;
    assert_eq!(hits, 12);
    s.submit(req(4, prompt.clone(), 1)).unwrap();
    run_confirmed(&mut s);
    assert_eq!(s.stats().prefix_hit_tokens, hits + 12);
    assert_eq!(s.stats().restored_pages, 3);
}

/// The class rank of an admission ahead, and the first bytes of an input:
/// read at the limit, refused past it, never a crash.
#[test]
fn a_record_is_read_at_its_limits() {
    let most = crate::types::LaneClass::MAX.rank();
    for (class, read) in [(most, true), (most + 1, false)] {
        let d = Decision::AdmittedAhead {
            request: 1,
            index: 1,
            class,
        };
        let body = DecisionBody {
            seq: 0,
            prev: Digest32::ZERO,
            policy: Digest32::ZERO,
            input: 0,
            decision: d,
        };
        let back = <DecisionBody as crate::log::Body>::decode(&crate::log::Body::encode(&body), 0);
        assert_eq!(back.is_ok(), read, "class {class}");
    }
    let magic = crate::record::INPUT_MAGIC;
    for version in [1u16, 2] {
        let whole = [&magic[..], &version.to_le_bytes()].concat();
        let refused = |n: usize| crate::record::refuse_old_input_version(&whole[..n], 0).is_err();
        for n in 0..whole.len() {
            assert!(!refused(n), "{n} bytes name no version");
        }
        assert!(refused(whole.len()));
    }
}

/// A log's header alone is the empty log; a byte less is no log.
#[test]
fn a_header_alone_is_an_empty_log() {
    use crate::log::DecisionLog;
    let header = DecisionLog::encode_header();
    let log = DecisionLog::decode_verified(&header, Digest32::ZERO).unwrap();
    assert!(log.is_empty());
    let short = &header[..header.len() - 1];
    assert!(DecisionLog::decode_verified(short, Digest32::ZERO).is_err());
    let mut s = session(cfg(false, false));
    s.submit(req(1, vec![1], 1)).unwrap();
    assert!(!s.input_log().is_empty());
}

/// The class first, then the least loss: a cheaper request of a more urgent
/// class is not the one preempted.
#[test]
fn a_cheaper_request_of_a_more_urgent_class_is_spared() {
    let run = |seq_id, class, computed| RunView {
        seq_id,
        pages_held: 1,
        generated: 0,
        times_preempted: 0,
        computed,
        steps: 50,
        class,
    };
    let pick = FcfsLane.admission_preempt(&AdmissionPreemptView {
        waiting: WaitingEntry {
            request: 9,
            class: 0,
            requeued: false,
            overtaken: 0,
        },
        candidates: &[run(1, 2, 90), run(2, 1, 4)],
        slot_free: false,
    });
    assert_eq!(pick, Some(0));
}

/// Two requests that take one slot from each other: whatever the policy, a
/// request preempted [`KEEP_AFTER`] times by an admission keeps its slot.
#[test]
fn an_admission_cannot_preempt_for_ever() {
    let mut k = cfg(false, false);
    k.max_running = 1;
    k.token_budget = 4;
    let w = Watch {
        order: Some(|n| vec![n - 1]),
        admission_preempt: Some(0),
        ..Watch::default()
    };
    let mut s = session_with(k, Box::new(w));
    for id in [1, 2] {
        s.submit(req(id, vec![id as u32; 30], 4)).unwrap();
    }
    let (mut done, mut most) = (0, 0);
    for _ in 0..200 {
        let Some(p) = s.next_step().unwrap() else {
            break;
        };
        most = most.max(*s.core.times_preempted.values().max().unwrap_or(&0));
        let a = scripted_answers(&p);
        done += s.complete_step(result_of(&p, &a)).unwrap().len();
    }
    assert_eq!((done, most), (2, KEEP_AFTER));
}

/// An admission that preempts the last running request and then holds plans
/// nothing; the queue is asked once more before the core answers Stalled.
#[test]
fn a_queue_with_nothing_running_is_asked_again() {
    let w = Watch {
        order: Some(|n| vec![n - 1]),
        admission_preempt: Some(0),
        ..Watch::default()
    };
    let hold = w.hold.clone();
    let mut k = cfg(false, false);
    k.max_running = 2;
    let mut s = session_with(k, Box::new(w));
    s.submit(req(1, vec![1; 9], 4)).unwrap();
    let p = s.next_step().unwrap().unwrap();
    s.complete_step(result_of(&p, &scripted_answers(&p)))
        .unwrap();
    s.submit(req(2, vec![2; 9], 4)).unwrap();
    hold.set(2);
    let p = s.next_step().unwrap().expect("a plan, not Stalled");
    assert_eq!(p.seqs()[0].seq_id, 2);
    assert_eq!(s.stats().preemptions, 1);
}

/// A request that ends while it waits leaves nothing under its id, which
/// another request may carry next.
#[test]
fn a_request_cancelled_in_the_queue_leaves_nothing_behind() {
    let mut k = cfg(false, true);
    k.page_count = 5;
    k.prefill_chunk = 16;
    let mut s = session_with(k, Box::new(FcfsLane));
    s.submit(req(1, vec![1; 16], 4)).unwrap();
    s.next_step().unwrap().unwrap();
    s.submit(req(2, vec![2; 16], 4)).unwrap();
    s.submit(req(3, vec![3; 2], 1)).unwrap();
    s.core.admit().unwrap();
    s.core.edges.insert(2, Default::default());
    assert!(s.core.waiting_chains.contains_key(&2), "held once");
    assert!(s.core.overtaken.contains_key(&2), "overtaken once");
    s.cancel(2).unwrap();
    assert_eq!(s.stats().cancelled, 1);
    assert!(!s.core.waiting_chains.contains_key(&2));
    assert!(!s.core.overtaken.contains_key(&2));
    assert!(!s.core.edges.contains_key(&2));
}

/// The last receipt of a log, sealed again with another place or another
/// link, is refused for that and not for its digest.
#[test]
fn a_receipt_out_of_place_is_refused_though_its_digest_is_right() {
    let mut s = session(cfg(false, false));
    s.submit(req(1, vec![1], 1)).unwrap();
    let log = s.input_log();
    let last = log.receipts().last().unwrap().body().encode();
    let whole = log.encode();
    let front = &whole[..whole.len() - last.len() - 32];
    let seq_at = crate::record::INPUT_MAGIC.len() + 2;
    for (at, says) in [
        (seq_at, "sequence number is not its position"),
        (seq_at + 8, "does not link to the one before it"),
    ] {
        let mut body = last.clone();
        body[at] ^= 1;
        let head = crate::log::sha256(&body);
        let bytes = [front, &body, &head.0].concat();
        let said = crate::InputLog::decode_verified(&bytes, head).unwrap_err();
        assert!(said.to_string().contains(says), "{said}");
    }
}

/// A step ahead holds every row of the step before it, and says which limit
/// it reached.
#[test]
fn a_step_ahead_names_the_limit_it_reached() {
    for (rows, budget, limit) in [
        (3, 16, PlanLimit::Runnable),
        (2, 16, PlanLimit::SeqCap),
        (3, 2, PlanLimit::TokenBudget),
    ] {
        let mut k = cfg(false, false);
        (k.max_seqs_per_step, k.token_budget) = (rows, budget);
        (k.max_running, k.prefill_chunk) = (2, 1);
        let mut s = session(k);
        for id in [1, 2] {
            s.submit(req(id, vec![1], 8)).unwrap();
        }
        s.next_step().unwrap().unwrap();
        let Output::Plan { plan, .. } = s.apply(InputEvent::RequestStepAhead) else {
            panic!("a step ahead");
        };
        assert_eq!(plan.seqs().len(), 2);
        let said = decisions(&s).iter().rev().find_map(|d| match d {
            Decision::Planned { limit, .. } => Some(*limit),
            _ => None,
        });
        assert_eq!(said, Some(limit), "{rows} rows, {budget} tokens");
    }
}

/// A smaller piece is offered only where pages are short after the eviction,
/// and never to a prefill whose cuts are planned.
#[test]
fn a_smaller_piece_is_only_for_a_prefill_short_of_pages() {
    // The rows of request 2 in its first two steps: request 1 holds two
    // pages, and `idle` prompt tokens of an ended request are cached.
    let rows = |mut k: SchedulerConfig, pages: u32, idle: usize| {
        (k.page_count, k.prefill_chunk, k.token_budget) = (pages, 8, 64);
        let mut s = session_with(k, Box::new(FcfsReuse));
        s.submit(req(9, vec![9; idle], 1)).unwrap();
        run(&mut s, scripted_answers);
        let mut rows = Vec::new();
        for (id, prompt) in [(1, 5), (2, 16), (0, 0)] {
            if id > 0 {
                s.submit(req(id, vec![id as u32; prompt], 3)).unwrap();
            }
            let p = s.next_step().unwrap().unwrap();
            let row = p.seqs().iter().find(|q| q.seq_id == 2);
            rows.push(row.map_or(0, |q| q.query_len));
            s.complete_step(result_of(&p, &scripted_answers(&p)))
                .unwrap();
        }
        rows[1..].to_vec()
    };
    let paged = cfg(false, true);
    assert_eq!(rows(paged.clone(), 6, 8), [8, 8], "enough once evicted");
    assert_eq!(rows(paged.clone(), 5, 4), [8, 4], "one page short");
    let planned = dag_cfg(false);
    assert_ne!(rows(planned, 5, 4)[1], 4, "its cuts are planned");
}

/// A lone request that lacks two pages, with one free, takes one cached
/// block from under its children and no more.
#[test]
fn a_lone_request_takes_no_more_than_it_lacks() {
    let mut k = cfg(false, true);
    (k.page_count, k.prefill_chunk) = (6, 8);
    let mut s = session(k);
    s.submit(req(1, vec![1; 16], 4)).unwrap();
    let p = s.next_step().unwrap().unwrap();
    s.complete_step(result_of(&p, &scripted_answers(&p)))
        .unwrap();
    // Three idle blocks, each the parent of the next, and the last of a
    // block that is held: none of them is a leaf.
    let mut parent = None;
    for depth in 0..3 {
        let page = s.core.pop_page().unwrap();
        let h = [depth as u8 + 1; 32];
        s.core
            .cache_block(h, page, parent, vec![9; 4], b"test".to_vec(), depth);
        parent = Some(h);
    }
    s.core.blocks_info.get_mut(&[3; 32]).unwrap().children = 1;
    assert_eq!(s.core.free_page_count(), 1);
    s.core.pending.clear();
    s.core.build_step().unwrap().unwrap();
    let evicted = s.core.pending.iter().find_map(|d| match d {
        Decision::Evicted { need, victims, .. } if !victims.is_empty() => {
            Some((*need, victims.len()))
        }
        _ => None,
    });
    assert_eq!(evicted, Some((1, 1)));
}

/// Two pages cached by one step are not equally old: the row before is evicted
/// first, whichever page it lies in.
#[test]
fn pages_cached_in_one_step_keep_the_order_of_their_rows() {
    let mut k = cfg(false, true);
    k.page_count = 3;
    let mut s = session(k);
    // Request 1 holds page 0 for one step, so request 2 gets page 1 and
    // request 3, later, page 0. Both fill their page in step 3.
    s.submit(req(1, vec![9], 1)).unwrap();
    s.submit(req(2, vec![1, 2], 3)).unwrap();
    for step in 1..=3 {
        if step == 3 {
            s.submit(req(3, vec![5; 4], 1)).unwrap();
        }
        let p = s.next_step().unwrap().unwrap();
        let rows: Vec<_> = p
            .seqs()
            .iter()
            .map(|q| (q.seq_id, RT_OK, vec![7]))
            .collect();
        s.complete_step(result_of(&p, &rows)).unwrap();
    }
    let cached = |s: &Session, i| s.blocks.hash_of(pool(&s.cfg).0[i]).is_some();
    assert_eq!((cached(&s, 0), cached(&s, 1)), (true, true));
    s.submit(req(4, vec![3; 5], 1)).unwrap();
    s.next_step().unwrap().unwrap();
    assert_eq!((cached(&s, 0), cached(&s, 1)), (true, false));
}
