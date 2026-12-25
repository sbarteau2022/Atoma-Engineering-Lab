//! Packet MEM-2: which files leave the disk first, and what that costs in
//! prefix hits, on sessions that share a long start.
//!
//! Provenance: written in this repository for packet MEM-2, 2026-12-25. The
//! engine is the scripted one of `support.rs`; the sessions are made here
//! from a seed, so the counts say how the two rules compare on this shape of
//! work and nothing about a machine.

use super::support::*;
use super::*;
use crate::determinism::splitmix64;
use crate::types::PrefixIndex;

/// The scheduler's answer to a run of agents: hits, the peak of the folder,
/// the bytes written, and the tokens every request got.
struct Seen {
    hits: u64,
    peak: u64,
    written: u64,
    tokens: Vec<(u64, Vec<u32>)>,
    /// The most ids the typed index held.
    ids: u64,
}

#[derive(Clone, Copy, PartialEq)]
enum Rule {
    NoBudget,
    Cost(u64),
    Oldest(u64),
}

/// `agents` conversations over three long starts. Each turn one of them, the
/// earlier ones more often, asks again with everything said so far and some
/// new tokens; a conversation that is long enough begins anew.
fn agents(seed: u64, index: PrefixIndex, page: u64, snap: u64, rule: Rule) -> Seen {
    let mut k = cfg(true, true);
    (k.page_count, k.snapshot_count, k.max_running) = (40, 24, 2);
    (k.spill_snapshots, k.prefix_index) = (true, index);
    let mut s = session(k);
    if let Rule::Cost(b) | Rule::Oldest(b) = rule {
        s.core.disk.oldest_first = rule == Rule::Oldest(b);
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
        s.submit(req(id, said.clone(), 3)).unwrap();
        loop {
            let plan = s.next_step().unwrap();
            let mut io = s.take_io();
            while !io.is_empty() {
                for a in io {
                    match a {
                        IoAction::SpillSnapshot { hash, .. } => {
                            seen.written += snap;
                            s.spilled(hash).unwrap();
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

/// The four arms of one seed: no budget, room for all, and a share of what
/// that wrote at its peak under each rule. The answers are the same in all.
fn arms(seed: u64, index: PrefixIndex, snap: u64, share: u64) -> [Seen; 4] {
    let p = agents(seed, index, 1, snap, Rule::NoBudget);
    let a = agents(seed, index, 1, snap, Rule::Cost(u64::MAX));
    let c = agents(seed, index, 1, snap, Rule::Cost(a.peak / share));
    let o = agents(seed, index, 1, snap, Rule::Oldest(a.peak / share));
    for x in [&a, &c, &o] {
        let differ = p.tokens.iter().zip(&x.tokens).position(|(a, b)| a != b);
        assert_eq!(
            (differ, p.tokens.len()),
            (None, x.tokens.len()),
            "seed {seed}: {:?}",
            differ.map(|i| (&p.tokens[i], &x.tokens[i]))
        );
        assert!(x.tokens.iter().all(|t| t.1.len() == 3), "a request was cut");
    }
    assert!(c.peak <= a.peak / share && o.peak <= a.peak / share);
    [p, a, c, o]
}

/// Prediction B3. Printed for the record; judged over the seeds together.
#[test]
fn dropping_by_cost_for_each_byte_keeps_more_hits_than_dropping_the_oldest() {
    let seeds: u64 = std::env::var("SEEDS").map_or(3, |s| s.parse().unwrap());
    for index in [PrefixIndex::Pages, PrefixIndex::Dag] {
        for (snap, share) in [(1, 4), (10, 4), (100, 4), (10, 16)] {
            let all: Vec<[Seen; 4]> = std::thread::scope(|t| {
                let runs: Vec<_> = (0..seeds)
                    .map(|seed| t.spawn(move || arms(seed, index, snap, share)))
                    .collect();
                runs.into_iter().map(|r| r.join().unwrap()).collect()
            });
            let sum = |i: usize, f: fn(&Seen) -> u64| all.iter().map(|x| f(&x[i])).sum::<u64>();
            let wins = all.iter().filter(|x| x[2].hits > x[3].hits).count();
            let ids = |i: usize| all.iter().map(|x| x[i].ids).max().unwrap();
            println!(
                "MEM-2 B3 {index:?} snapshot={snap} 1/{share}: hit tokens no budget {}, room for all {}, \
                 by cost {}, oldest first {}; written {} against {}; by cost ahead on {wins} of {seeds}; \
                 most ids in the index {} {} {}",
                sum(0, |s| s.hits),
                sum(1, |s| s.hits),
                sum(2, |s| s.hits),
                sum(3, |s| s.hits),
                sum(2, |s| s.written),
                sum(3, |s| s.written),
                ids(0),
                ids(1),
                ids(2),
            );
        }
    }
}
