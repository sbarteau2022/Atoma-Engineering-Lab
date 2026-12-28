//! Packet MEM-2: a budget on the disk, on sessions that share a long start.
//!
//! Provenance: written in this repository for packet MEM-2, 2026-12-25. The
//! engine is the scripted one of `support.rs`; the sessions are made here
//! from a seed, so the counts speak of this shape of
//! work and nothing about a machine.

use super::support::*;
use super::*;
use crate::determinism::splitmix64;
use crate::types::{DiskFile, PrefixIndex};

/// The scheduler's answer to a run of agents: hits, the peak of the folder,
/// the bytes written, and the tokens every request got.
struct Seen {
    hits: u64,
    peak: u64,
    written: u64,
    tokens: Vec<(u64, Vec<u32>)>,
    /// The most ids the typed index held.
    ids: u64,
    order: Order,
}

/// The order in which checkpoints must leave the disk, kept beside the
/// scheduler from what it says it did: the last to reach the disk or to be
/// resumed from is at the end.
#[derive(Default)]
struct Order {
    on_disk: Vec<BlockHash>,
    read: usize,
    /// Drops by the budget, and those of them where a resume had moved the
    /// checkpoint that would have gone without it.
    dropped: u64,
    /// The same checkpoints by the time they were written alone.
    written: Vec<BlockHash>,
    moved: u64,
}

impl Order {
    /// Reads the decisions since the last call. `prompt` is the request's
    /// that runs.
    fn follow(&mut self, s: &Session, prompt: &[u32]) {
        let all = s.decision_log().receipts();
        for d in &all[self.read..] {
            match &d.body().decision {
                Decision::SnapshotSpilled { hash } => {
                    self.on_disk.push(*hash);
                    self.written.push(*hash);
                }
                Decision::Admitted { hit_tokens, .. } if *hit_tokens > 0 => {
                    let mut h = None;
                    for b in prompt[..*hit_tokens as usize].chunks(4) {
                        h = Some(BlockManager::chain_hash(h.as_ref(), b, b"test"));
                    }
                    if let Some(at) = self.on_disk.iter().position(|x| Some(*x) == h) {
                        let h = self.on_disk.remove(at);
                        self.on_disk.push(h);
                    }
                }
                Decision::SpilledDropped {
                    hash,
                    file: DiskFile::Snapshot,
                } => {
                    let at = self.on_disk.iter().position(|x| x == hash).unwrap();
                    // One whose block is in the cache was computed again,
                    // and goes for that.
                    if s.core.blocks.page_of(hash).is_none() {
                        assert_eq!(at, 0, "a checkpoint used since was dropped");
                        self.dropped += 1;
                        self.moved += u64::from(self.written[0] != *hash);
                    }
                    self.on_disk.remove(at);
                    self.written.retain(|x| x != hash);
                }
                _ => {}
            }
        }
        self.read = all.len();
        assert!(self.on_disk.iter().all(|h| s.core.spilled.contains(h)));
        assert_eq!(self.on_disk.len(), s.core.spilled.len());
    }
}

/// `agents` conversations over three long starts. Each turn one of them, the
/// earlier ones more often, asks again with everything said so far and some
/// new tokens; a conversation that is long enough begins anew.
fn agents(seed: u64, index: PrefixIndex, page: u64, snap: u64, budget: Option<u64>) -> Seen {
    let mut k = cfg(true, true);
    (k.page_count, k.snapshot_count, k.max_running) = (40, 24, 2);
    (k.spill_snapshots, k.prefix_index) = (true, index);
    let mut s = session(k);
    if let Some(b) = budget {
        s.disk_budget(b, page, snap).unwrap();
    }
    let mut state = seed;
    let mut n = |m: u64| {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        splitmix64(state) % m
    };
    let start = |a: u64| -> Vec<u32> { (0..60).map(|i| 1 + (a % 3) as u32 * 70 + i).collect() };
    let mut talk: Vec<Vec<u32>> = (0..16).map(start).collect();
    let mut seen = Seen {
        hits: 0,
        peak: 0,
        written: 0,
        tokens: Vec::new(),
        ids: 0,
        order: Order::default(),
    };
    for id in 1..=400u64 {
        let a = n(16).min(n(16));
        let said = &mut talk[a as usize];
        if said.len() > 120 {
            *said = start(a);
        }
        said.extend((0..5 + n(10)).map(|_| 0));
        for t in said.iter_mut().filter(|t| **t == 0) {
            *t = 1 + n(240) as u32;
        }
        let prompt = said.clone();
        // Without a budget a checkpoint computed again leaves no trace.
        let follow = |seen: &mut Seen, s: &Session| {
            if budget.is_some() {
                seen.order.follow(s, &prompt);
            }
        };
        s.submit(req(id, prompt.clone(), 3)).unwrap();
        loop {
            let plan = s.next_step().unwrap();
            follow(&mut seen, &s);
            let mut io = s.take_io();
            while !io.is_empty() {
                for a in io {
                    match a {
                        IoAction::SpillSnapshot { hash, .. } => {
                            seen.written += snap;
                            s.spilled(hash).unwrap();
                            follow(&mut seen, &s);
                        }
                        IoAction::SpillPage { hash, .. } => {
                            seen.written += page;
                            s.page_spilled(hash).unwrap();
                        }
                        _ => {}
                    }
                }
                io = s.take_io();
            }
            seen.peak = seen.peak.max(s.core.disk_bytes());
            // A pass may plan nothing and yet free what the next one needs.
            let mut done = match plan {
                Some(p) => s
                    .complete_step(result_of(&p, &scripted_answers(&p)))
                    .unwrap(),
                None if s.is_idle() => break,
                None => Vec::new(),
            };
            follow(&mut seen, &s);
            done.extend(s.take_stray_completions());
            for d in done {
                talk[a as usize].extend(&d.tokens);
                seen.tokens.push((d.id, d.tokens));
            }
        }
        s.core.check_disk();
        let ids = s.core.typed.as_ref().map_or(0, |t| t.held_ids());
        seen.ids = seen.ids.max(ids);
    }
    seen.hits = s.core.stats().prefix_hit_tokens;
    seen
}

/// The checkpoint used longest ago goes first ([`Order`] checks each drop).
/// A budget changes no answer; with room for everything it costs no hit, on
/// the typed index it saves some (the index keeps the nodes that list a page
/// and forgets the others, where it kept the last used whatever they list),
/// and at a sixteenth of the room the folder stays inside it.
#[test]
fn a_budget_changes_no_answer_and_with_room_costs_no_hit() {
    for index in [PrefixIndex::Pages, PrefixIndex::Dag] {
        let (mut none, mut room, mut tight, mut cuts) = (0, 0, 0, 0);
        for seed in 0..3 {
            let p = agents(seed, index, 1, 10, None);
            let a = agents(seed, index, 1, 10, Some(u64::MAX));
            let t = agents(seed, index, 1, 10, Some(a.peak / 16));
            let cut = |s: &Seen| s.tokens.iter().filter(|t| t.1.len() < 3).count();
            assert_eq!((cut(&a), cut(&t)), (0, 0), "a request was cut");
            assert!(a.tokens == t.tokens, "seed {seed}");
            // Without a budget a request that runs alone may still end for
            // want of a page, as it did when older runs were recorded.
            cuts += cut(&p);
            assert!(cut(&p) > 0 || p.tokens == a.tokens, "seed {seed}");
            assert!(t.peak <= a.peak / 16);
            assert!(t.ids <= a.ids);
            none += p.hits;
            room += a.hits;
            tight += t.hits;
            assert!(t.order.dropped > 100 && t.order.moved > 10, "{:?}", {
                (t.order.dropped, t.order.moved)
            });
        }
        println!(
            "MEM-2 {index:?}: hits without a budget {none}, with room {room}, a sixteenth {tight}"
        );
        assert_eq!(cuts > 0, index == PrefixIndex::Dag);
        assert!(room >= none, "{index:?}: {room} against {none}");
        assert!(tight < room && tight > 0);
    }
}

/// The budget is refused by name, with its three numbers, when it cannot be
/// kept: a run that spills nothing, a size of zero, other sizes than the
/// first time, or files already on disk that were never counted.
#[test]
fn a_budget_that_cannot_be_kept_is_refused_by_name() {
    let open = |spill: bool| {
        let mut k = cfg(true, true);
        k.spill_snapshots = spill;
        session(k)
    };
    let kind = |r: Result<(), Refusal>| {
        let r = r.unwrap_err();
        assert_eq!(r.kind, RefusalKind::DiskBudget);
        r.detail
    };
    assert_eq!(kind(open(false).disk_budget(9, 1, 2)), [9, 1, 2]);
    let mut s = open(true);
    assert_eq!(kind(s.disk_budget(9, 0, 2)), [9, 0, 2]);
    assert_eq!(kind(s.disk_budget(9, 1, 0)), [9, 1, 0]);
    s.disk_budget(9, 1, 2).unwrap();
    s.disk_budget(0, 1, 2).unwrap();
    assert_eq!(kind(s.disk_budget(9, 1, 3)), [9, 1, 3]);

    let mut k = cfg(true, true);
    (k.page_count, k.snapshot_count, k.max_running) = (40, 4, 1);
    k.spill_snapshots = true;
    let mut late = session(k);
    let mut id = 0;
    while late.core.stats().spilled_snapshots == 0 {
        id += 1;
        assert!(id < 50, "nothing was ever spilled");
        let prompt = (0..20).map(|i| 1 + (id as u32 * 21 + i) % 250).collect();
        late.submit(req(id, prompt, 1)).unwrap();
        while let Some(p) = late.next_step().unwrap() {
            for a in late.take_io() {
                match a {
                    IoAction::SpillSnapshot { hash, .. } => late.spilled(hash).unwrap(),
                    IoAction::SpillPage { hash, .. } => late.page_spilled(hash).unwrap(),
                    _ => {}
                }
            }
            late.complete_step(result_of(&p, &scripted_answers(&p)))
                .unwrap();
        }
    }
    assert_eq!(kind(late.disk_budget(9, 1, 2)), [9, 1, 2]);
}

/// A budget that cannot hold a checkpoint and a page writes no file at all,
/// where one that can does.
#[test]
fn a_disk_without_room_for_a_restore_point_is_not_written_to() {
    let none = agents(1, PrefixIndex::Dag, 1, 10, Some(10));
    assert_eq!((none.written, none.peak), (0, 0));
    assert!(none.hits > 0, "the cache in memory still serves");
    assert!(agents(1, PrefixIndex::Dag, 1, 10, Some(11)).written > 0);
}
