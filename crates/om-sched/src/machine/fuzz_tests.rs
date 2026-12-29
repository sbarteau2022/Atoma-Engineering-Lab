//! Random workloads under the typed-DAG prefix index with up to four requests live: restarts and cancels, checked against an oracle that records, for every page slot and snapshot, the step ends of the state that
//! wrote it. A reused position must hold the bytes this request's own prompt would have written.
//!
//! Coverage (packet B1-DAG, review N2 of DAG-2b): checkpoint strides 1 to 4 pages on the recurrent model, and the
//! test counts every reuse by the stride and by the sequences live in the step that reads it; every stride of 1, 2
//! and 4, and the dense model, must show reuses read beside 2, 3 and 4 live sequences. The deterministic test below
//! the random one runs two live sequences that share a start, judged by the same oracle.
//!
//! Provenance: written by the M1 session as reviewer of PR 76 (evidence/review/om-dag-2a-fuzz.txt), made permanent
//! by the certifier on its advice; the coverage count and the deterministic test added in packet B1-DAG. Consumer:
//! `cargo test -p om-sched` (400 seeds; SEEDS=n for more, PAGES=1 runs the same workload under the page index without
//! the oracle).

use super::support::*;
use super::*;
use crate::determinism::splitmix64;
use crate::types::DiskFile;
use crate::types::PrefixIndex;
use crate::ByteBudget;
use om_ir::text::SpanKind;
struct Rng(u64);
impl Rng {
    fn n(&mut self, k: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        splitmix64(self.0) % k
    }
}
fn sp(kind: SpanKind, start: u32, end: u32) -> Span {
    Span { kind, start, end }
}
#[derive(Default)]
struct O {
    page: BTreeMap<(u32, u32), Vec<u32>>,
    snap: BTreeMap<u32, Vec<u32>>,
    hist: BTreeMap<u64, Vec<u32>>,
    pre: BTreeMap<u64, u32>,
    cuts: BTreeMap<u64, Vec<u32>>,
    bad: Vec<String>,
    reused: u64,
    /// Reuses by (checkpoint stride, sequences live in the step that read
    /// them): admissions whose first step reads a prefix.
    cover: BTreeMap<(Option<u32>, usize), u64>,
    readmit: u64,
    cancels: u64,
}
impl O {
    /// Every slot keeps the whole list of step ends of the state that wrote it.
    fn step(&mut self, s: &Session, plan: &StepPlan) {
        let pt = s.core.cfg.page_tokens;
        for row in plan.seqs() {
            let id = row.seq_id;
            let run = s.core.running.iter().find(|r| r.req.id == id).unwrap();
            let t = s.core.times_preempted.get(&id).copied().unwrap_or(0);
            if self.pre.get(&id) != Some(&t) {
                if t > 0 {
                    self.readmit += 1;
                }
                self.pre.insert(id, t);
                let cuts = &self.cuts[&id];
                let c = row.context_len;
                self.reused += u64::from(c);
                if c > 0 {
                    *self
                        .cover
                        .entry((s.core.cfg.checkpoint_stride, plan.seqs().len()))
                        .or_default() += 1;
                }
                for p in 0..c {
                    let end = cuts.iter().copied().find(|&x| x > p);
                    let want: Vec<u32> = cuts.iter().copied().filter(|&x| Some(x) <= end).collect();
                    let got = self.page.get(&(run.pages[(p / pt) as usize].index, p % pt));
                    if got != Some(&want) {
                        self.bad
                            .push(format!("req {id} t{t} id {p}: {got:?} want {want:?}"));
                    }
                }
                let want: Vec<u32> = cuts.iter().copied().filter(|&x| x <= c).collect();
                if c > 0 && s.core.cfg.has_recurrent {
                    let got = self.snap.get(&row.snapshot_in.index);
                    if got != Some(&want) {
                        self.bad
                            .push(format!("req {id} t{t} snap {got:?} want {want:?}"));
                    }
                }
                self.hist.insert(id, want);
            }
            let end = row.context_len + row.query_len;
            let h = self.hist.get_mut(&id).unwrap();
            assert_eq!(h.last().copied().unwrap_or(0), row.context_len);
            h.push(end);
            for p in row.context_len..end {
                self.page
                    .insert((run.pages[(p / pt) as usize].index, p % pt), h.clone());
            }
            if s.core.cfg.has_recurrent {
                self.snap.insert(row.snapshot_out.index, h.clone());
            }
        }
    }
}
#[test]
fn fuzz() {
    fuzz_run(false, false, None, false);
}

/// PR-PIECE-PLAN: pieces of two pages, and of three, that also end at spans.
/// What a reused position holds then depends on where the writer's spans end.
#[test]
fn fuzz_with_pieces_that_end_where_spans_end() {
    for piece in [8, 12] {
        fuzz_run(false, false, Some(piece), false);
        fuzz_run(true, true, Some(piece), false);
    }
}

/// Stage OFF revision 3 (page runs): the same workloads on the recurrent
/// model with spill on, the oracle carrying each spilled page's and
/// checkpoint's step ends to "disk" and back. A restored position must hold
/// what this request's own prompt would have written, like any other reuse.
/// Packet MEM-8: states given up by what resumes from them, and every other
/// seed one budget of bytes over both pools; alone, with pieces, and with a
/// folder of restore points.
#[test]
fn fuzz_with_states_given_up_by_value() {
    fuzz_run(false, false, None, true);
    fuzz_run(false, false, Some(8), true);
    fuzz_run(true, true, None, true);
}

#[test]
fn fuzz_with_page_runs_on_disk() {
    fuzz_run(true, false, None, false);
}

/// Packet MEM-2: the same with a disk budget that changes at random. The
/// folder holds exactly the files the scheduler counts, a dropped file is one
/// that is there, and no reuse reads bytes that were dropped.
#[test]
fn fuzz_with_a_disk_budget_that_moves() {
    fuzz_run(true, true, None, false);
}

/// Checks the page files dropped by the inputs since entry `read` of the
/// decision log: while a checkpoint is left to drop, a page goes only when
/// nothing needs it, or its page is still cached or just being written again.
/// Answers where it stopped.
fn drops_are_unneeded(s: &Session, read: usize) -> usize {
    let c = &s.core;
    let log = s.decision_log().receipts();
    for r in &log[read..] {
        let Decision::SpilledDropped {
            hash,
            file: DiskFile::Page,
        } = &r.body().decision
        else {
            continue;
        };
        let needed = c.spilled.contains(hash)
            || c.spill_pending.contains_key(hash)
            || c.spilled_children.contains_key(hash)
            || c.cached_children.contains_key(hash);
        assert!(
            !needed
                || c.spilled.is_empty()
                || c.blocks.page_of(hash).is_some()
                || c.page_spill_pending.contains_key(hash),
            "a page file that is needed was dropped"
        );
    }
    log.len()
}

/// The blocks in the cache before an input: how deep each is and how many
/// children were cached under it. After it, [`UnderChildren::after`] finds the
/// victims that had some, which only the last resort of a request running
/// alone may take, the deepest first.
struct UnderChildren {
    blocks: BTreeMap<BlockHash, (u32, u32, Option<BlockHash>)>,
    /// Those no request uses.
    idle: BTreeSet<BlockHash>,
    running: usize,
    read: usize,
}

impl UnderChildren {
    fn before(s: &Session) -> UnderChildren {
        let depth: BTreeMap<_, _> = s
            .core
            .meta
            .values()
            .map(|m| (m.hash, m.prefix_depth))
            .collect();
        let blocks = s
            .core
            .blocks_info
            .iter()
            .filter_map(|(h, b)| Some((*h, (*depth.get(h)?, b.children, b.parent))));
        UnderChildren {
            blocks: blocks.collect(),
            idle: s
                .core
                .blocks
                .evictable()
                .iter()
                .filter_map(|e| e.0)
                .collect(),
            running: s.core.running.len(),
            read: s.decision_log().receipts().len(),
        }
    }

    fn after(mut self, s: &Session) -> usize {
        let mut taken = 0;
        for d in &s.decision_log().receipts()[self.read..] {
            let victims = match &d.body().decision {
                Decision::Admitted { .. } => {
                    self.running += 1;
                    continue;
                }
                Decision::Preempted { .. } => {
                    self.running -= 1;
                    continue;
                }
                Decision::Evicted { victims, .. } => victims,
                _ => continue,
            };
            for v in victims {
                let Some((depth, children, parent)) = self.blocks.remove(&v.hash) else {
                    continue;
                };
                if let Some(p) = parent.and_then(|p| self.blocks.get_mut(&p)) {
                    p.1 = p.1.saturating_sub(1);
                }
                if children > 0 {
                    assert_eq!(self.running, 1, "taken beside another request");
                    let idle = self.blocks.iter().filter(|(h, _)| self.idle.contains(*h));
                    let deepest = idle.map(|(_, b)| b.0).max();
                    assert!(deepest.is_none_or(|d| depth >= d), "{deepest:?} stays");
                    taken += 1;
                }
            }
        }
        taken
    }
}

fn fuzz_run(spill: bool, budget: bool, piece: Option<u32>, valued: bool) {
    /// What a page and a checkpoint weigh in the budget.
    const PAGE: u64 = 3;
    const SNAP: u64 = 10;
    let mut drops = 0u64;
    let mut lone = 0usize;
    let seeds: u64 = std::env::var("SEEDS")
        .ok()
        .and_then(|x| x.parse().ok())
        .unwrap_or(400);
    let mut tot = [0u64; 8];
    let mut cover: BTreeMap<(Option<u32>, usize), u64> = BTreeMap::new();
    let mut from_sibling = 0u64;
    let mut bad = 0;
    let mut stalls = 0;
    let mut again = 0;
    let pages_index = std::env::var("PAGES").is_ok();
    let (mut page_spills, mut page_restores, mut snap_restores) = (0u64, 0u64, 0u64);
    for seed in 0..seeds {
        let mut r = Rng(seed);
        let rec = r.n(2) == 1 || spill || piece.is_some() || valued;
        let mr = 2 + r.n(3) as u32;
        let chunk = [4, 6, 8, 12][r.n(4) as usize];
        let eff = piece.unwrap_or(if rec { 4 } else { chunk });
        let stride = rec.then(|| 1 + r.n(4) as u32);
        let stride = piece.map_or(stride, |_| Some(1));
        // A checkpoint every `stride` pages of 4 ids: prompts and the pool
        // grow by the ids between two checkpoints past the first, so that a
        // wide stride still has prompts that share a checkpointed start.
        let grow = 4 * (stride.unwrap_or(1) - 1);
        let c = SchedulerConfig {
            prefix_index: PrefixIndex::Dag,
            page_count: 12 + grow / 4 + r.n(14) as u32,
            snapshot_count: 2 * mr + 1 + r.n(6) as u32,
            prefill_chunk: chunk,
            max_running: mr,
            token_budget: eff + mr - 1 + r.n(u64::from(eff * mr)) as u32,
            checkpoint_stride: stride,
            // One in four under the rule before packet MEM-6. That an older
            // record is read under it is om-drive's to show (its fixtures).
            prompt_end_states: rec && seed % 4 == 0 && piece.is_none() && !valued,
            piece_tokens: piece,
            resume_value: valued,
            byte_budget: None,
            spill_snapshots: spill,
            ..cfg(rec, true)
        };
        let c = SchedulerConfig {
            prefix_index: if pages_index {
                PrefixIndex::Pages
            } else if seed % 4 == 0 && piece.is_none() {
                PrefixIndex::DagDecoded // the rule before packet MEM-7
            } else {
                PrefixIndex::Dag
            },
            ..c
        };
        // Packet MEM-8. Every other seed under one budget of bytes that holds
        // what the two pools held, with both pools wider than it.
        let c = if valued && seed % 2 == 1 {
            SchedulerConfig {
                byte_budget: Some(ByteBudget {
                    bytes: u64::from(c.page_count) * PAGE
                        + u64::from(c.snapshot_count.max(3 * mr)) * SNAP,
                    page_bytes: PAGE,
                    state_bytes: SNAP,
                }),
                page_count: c.page_count + 9,
                snapshot_count: c.snapshot_count + 5,
                ..c
            }
        } else {
            c
        };
        let mut s = session(c);
        let mut o = O::default();
        // From a folder that holds nothing to one that holds most of a run.
        let limit = 1 + r.n(400);
        if budget {
            s.disk_budget(r.n(limit), PAGE, SNAP).unwrap();
        }
        // The "disk": what the oracle knew of a spilled page's positions and
        // a spilled checkpoint, by block hash.
        let mut disk_page: BTreeMap<BlockHash, Vec<Option<Vec<u32>>>> = BTreeMap::new();
        let mut disk_snap: BTreeMap<BlockHash, Option<Vec<u32>>> = BTreeMap::new();
        let mut pool: Vec<(Vec<u32>, Vec<Span>)> = vec![];
        let mut prompts: BTreeMap<u64, (Vec<u32>, Vec<Span>)> = BTreeMap::new();
        let mut id = 0u64;
        // Spill confirms the fuzz holds back one step (a driver whose write
        // finishes after the core has planned on): page (true) or checkpoint.
        let mut late: Vec<(bool, BlockHash)> = vec![];
        let mut read = 0;
        for round in 0..6 {
            for _ in 0..1 + r.n(5) {
                id += 1;
                let (mut ids, mut spans) = if !pool.is_empty() && r.n(4) > 0 {
                    pool[r.n(pool.len() as u64) as usize].clone()
                } else {
                    let n = 1 + r.n(u64::from(13 + grow)) as u32;
                    ((1..=n).collect(), vec![sp(SpanKind::System, 0, n)])
                };
                if r.n(3) > 0 && ids.len() < (26 + grow) as usize {
                    let a = ids.len() as u32;
                    let n = 1 + r.n(5) as u32;
                    ids.extend((0..n).map(|i| 40 + i + r.n(2) as u32));
                    spans.push(sp(SpanKind::UserTurn, a, a + n));
                }
                if r.n(5) == 0 {
                    let n = ids.len() as u32;
                    if n > 2 {
                        let m = 1 + r.n(u64::from(n) - 1) as u32;
                        spans = vec![sp(SpanKind::System, 0, m), sp(SpanKind::UserTurn, m, n)];
                    }
                }
                // Part inside the last span (owner 2026-12-17): only the
                // span's shared start with a stored sibling is reusable.
                if r.n(4) == 0 {
                    let last = *spans.last().unwrap();
                    let len = last.end - last.start;
                    if len > 1 {
                        let at = last.start + 1 + r.n(u64::from(len - 1)) as u32;
                        ids[at as usize] = 200 + r.n(3) as u32;
                    }
                }
                let cuts = match piece {
                    Some(n) => planned_turn_cuts(&spans, n, 4),
                    None => planned_cuts(ids.len(), eff),
                };
                o.cuts.insert(id, cuts);
                prompts.insert(id, (ids.clone(), spans.clone()));
                if r.n(2) == 0 {
                    pool.push((ids.clone(), spans.clone()));
                }
                let q = req(id, ids, 1 + r.n(9) as u32);
                if pages_index {
                    s.submit(q).unwrap()
                } else {
                    s.submit_typed(q, spans).unwrap()
                }
            }
            for _ in 0..5000 {
                for (page, h) in std::mem::take(&mut late) {
                    if page {
                        s.page_spilled(h).unwrap();
                        read = drops_are_unneeded(&s, read);
                    } else {
                        s.spilled(h).unwrap();
                        read = drops_are_unneeded(&s, read);
                    }
                }
                let under = budget.then(|| UnderChildren::before(&s));
                let first = s.next_step().unwrap();
                read = drops_are_unneeded(&s, read);
                if let Some(u) = under {
                    lone += u.after(&s);
                }
                let plan = match first {
                    Some(p) => p,
                    None if s.is_idle() => break,
                    None => {
                        again += 1;
                        match s.next_step().unwrap() {
                            Some(p) => p,
                            None => break,
                        }
                    }
                };
                let mut todo = s.take_io();
                while !todo.is_empty() {
                    for a in std::mem::take(&mut todo) {
                        match a {
                            IoAction::SpillPage { hash, page } => {
                                let v = (0..4)
                                    .map(|k| o.page.get(&(page.index, k)).cloned())
                                    .collect();
                                disk_page.insert(hash, v);
                                if r.n(3) == 0 {
                                    late.push((true, hash));
                                } else {
                                    s.page_spilled(hash).unwrap();
                                    read = drops_are_unneeded(&s, read);
                                }
                                page_spills += 1;
                            }
                            IoAction::RestorePage { hash, page } => {
                                for (k, v) in disk_page[&hash].clone().into_iter().enumerate() {
                                    match v {
                                        Some(v) => o.page.insert((page.index, k as u32), v),
                                        None => o.page.remove(&(page.index, k as u32)),
                                    };
                                }
                                page_restores += 1;
                            }
                            IoAction::SpillSnapshot { hash, snap } => {
                                disk_snap.insert(hash, o.snap.get(&snap.index).cloned());
                                if r.n(3) == 0 {
                                    late.push((false, hash));
                                } else {
                                    s.spilled(hash).unwrap();
                                    read = drops_are_unneeded(&s, read);
                                }
                            }
                            IoAction::RestoreSnapshot { hash, snap } => {
                                match disk_snap[&hash].clone() {
                                    Some(v) => o.snap.insert(snap.index, v),
                                    None => o.snap.remove(&snap.index),
                                };
                                snap_restores += 1;
                            }
                            IoAction::DropSpilled { hash, file } => {
                                let there = match file {
                                    DiskFile::Page => disk_page.remove(&hash).is_some(),
                                    DiskFile::Snapshot => disk_snap.remove(&hash).is_some(),
                                };
                                assert!(
                                    there,
                                    "seed {seed}: dropped a {file:?} that is not on disk"
                                );
                                drops += 1;
                            }
                        }
                    }
                    todo = s.take_io();
                }
                if budget {
                    s.core.check_disk();
                    // Every file is one the scheduler counts, and the reverse.
                    assert_eq!(
                        PAGE * disk_page.len() as u64 + SNAP * disk_snap.len() as u64,
                        s.core.disk_bytes(),
                        "seed {seed}: the folder and the count of it differ"
                    );
                    if r.n(6) == 0 {
                        s.disk_budget(r.n(limit), PAGE, SNAP).unwrap();
                        read = drops_are_unneeded(&s, read);
                    }
                }
                if !pages_index {
                    o.step(&s, &plan);
                }
                let a = scripted_answers(&plan);
                let mut done = if r.n(12) == 0 {
                    o.cancels += 1;
                    s.cancel(1 + r.n(id)).unwrap_or_default()
                } else {
                    vec![]
                };
                read = drops_are_unneeded(&s, read);
                done.extend(s.complete_step(result_of(&plan, &a)).unwrap());
                read = drops_are_unneeded(&s, read);
                done.extend(s.take_stray_completions());
                s.check_conservation().unwrap();
                if let Some(t) = s.core.typed.as_ref() {
                    // Listings name cached pages and (page runs) pages on
                    // disk or on their way there.
                    assert!(
                        t.sizes().1
                            <= s.core.blocks.cached().count()
                                + s.core.spilled_pages.len()
                                + s.core.page_spill_pending.len()
                    );
                }
                for d in done {
                    let (mut p, mut q) = prompts[&d.id].clone();
                    let a = p.len() as u32;
                    if !d.tokens.is_empty() && p.len() < (26 + grow) as usize {
                        p.extend(&d.tokens);
                        q.push(sp(SpanKind::AssistantTurn, a, p.len() as u32));
                        pool.push((p, q));
                    }
                }
            }
            for (page, h) in std::mem::take(&mut late) {
                if page {
                    s.page_spilled(h).unwrap();
                    read = drops_are_unneeded(&s, read);
                } else {
                    s.spilled(h).unwrap();
                    read = drops_are_unneeded(&s, read);
                }
            }
            if !s.is_idle() {
                stalls += 1;
                if stalls < 6 {
                    let c = &s.core;
                    println!("STALL seed {seed} rec {rec} round {round}: waiting {} running {} free pages {}/{} cached pages {} free snaps {}/{} snap_cache {} prompt_ends {} last {:?}", c.waiting.len(), c.running.len(), c.free_pages.len(), c.cfg.page_count, c.blocks.cached().count(), c.free_snaps.len(), c.cfg.snapshot_count, c.snap_cache.len(), c.prompt_ends.len(), decisions(&s).iter().rev().take(4).collect::<Vec<_>>());
                }
                break;
            }
            if let Some(t) = s.core.typed.as_ref() {
                assert_eq!(t.sizes().0, 0);
            }
        }
        crate::replay::verify(
            s.input_log(),
            s.decision_log(),
            Box::new(crate::policy::FcfsLazyLru),
        )
        .unwrap();
        let st = s.core().stats();
        for (i, v) in [
            o.reused,
            o.readmit,
            o.cancels,
            st.preemptions,
            st.evicted_pages,
            st.evicted_snapshots,
        ]
        .into_iter()
        .enumerate()
        {
            tot[i] += v;
        }
        for (k, v) in &o.cover {
            *cover.entry(*k).or_default() += v;
        }
        from_sibling += s.core.typed.as_ref().map_or(0, |t| t.sibling_blocks());
        if !o.bad.is_empty() {
            bad += 1;
            if bad < 4 {
                println!("FUZZ seed {seed} rec {rec}: {} {}", o.bad.len(), o.bad[0]);
            }
        }
    }
    println!("FUZZ seeds {seeds} bad {bad} stalls {stalls} asked-again {again}; reused ids {}, readmitted {}, cancels {}, preempted {}, pages evicted {}, snapshots evicted {}", tot[0], tot[1], tot[2], tot[3], tot[4], tot[5]);
    println!("FUZZ reuses by (stride, live sequences): {cover:?}; blocks taken from a sibling's listing {from_sibling}");
    if spill {
        println!("FUZZ page runs: pages spilled {page_spills}, pages restored {page_restores}, checkpoints restored {snap_restores}, files dropped {drops}");
        assert_eq!(budget, drops > 0);
        // Pieces keep fewer states, so a lone request may never need its last
        // resort there; without a budget nobody may take it.
        assert!(budget || lone == 0, "the last resort without a budget");
        let resort = !budget || piece.is_some() || lone > 0;
        assert!(resort, "the last resort of a lone request");
        assert!(
            page_restores > 0 && snap_restores > 0,
            "fuzz: spill on and nothing came back from disk"
        );
    }
    assert_eq!(bad, 0);
    assert_eq!(stalls, 0, "a session was not idle after 5000 steps");
    if piece.is_some() {
        assert!(from_sibling > 0 && tot[0] > 0, "nothing was reused");
    } else if !pages_index && !spill {
        assert!(
            from_sibling > 0,
            "fuzz: no block was taken from a sibling's listing (seeds={seeds})"
        );
        // Under `resume_value` every model is recurrent.
        let strides = [Some(1), Some(2), Some(4), None];
        for stride in strides.into_iter().filter(|s| s.is_some() || !valued) {
            for live in 2..=4 {
                assert!(
                    cover.get(&(stride, live)).copied().unwrap_or(0) > 0,
                    "fuzz: no reuse read beside other live sequences (stride={stride:?} live={live} seeds={seeds})"
                );
            }
        }
    }
    // A step that plans nothing while work waits is a fault for om-drive (it dies loud): the core admits again.
    assert_eq!(again, 0, "the core answered no step while work was waiting");
}

/// Packet B1-DAG (review N2 of DAG-2b): two live sequences that share a start, judged by the oracle above. X (system
/// 0..4, document 4..20, user turn) runs alone. Then B and C are submitted together and run side by side: B's document
/// parts from X's at id 17, C's at id 13, so B reads X's blocks to 16 and C to 12, both at once, then both write
/// their own pages beside each other. On the recurrent model the reuse ends at a checkpoint: every `stride` pages of
/// 4, so stride 2 leaves C 8 and stride 4 leaves C nothing (B's 16 is a multiple of 4, 8 and 16).
#[test]
fn two_live_sequences_that_share_a_start_read_only_what_their_own_prompts_write() {
    for (recurrent, stride, want_b, want_c) in [
        (false, None, 16, 12),
        (true, Some(1), 16, 12),
        (true, Some(2), 16, 8),
        (true, Some(4), 16, 0),
    ] {
        let at = format!("recurrent={recurrent} stride={stride:?}");
        let c = SchedulerConfig {
            prefix_index: PrefixIndex::Dag,
            prefill_chunk: 4,
            checkpoint_stride: stride,
            snapshot_count: 16,
            ..cfg(recurrent, true)
        };
        let mut s = session(c);
        let mut o = O::default();
        let prompt = |part: Option<usize>, user: u32| -> (Vec<u32>, Vec<Span>) {
            let mut ids: Vec<u32> = (1..=20).collect();
            if let Some(p) = part {
                ids[p] = 300 + p as u32;
            }
            ids.extend([user, user + 1]);
            let spans = vec![
                sp(SpanKind::System, 0, 4),
                sp(SpanKind::Document, 4, 20),
                sp(SpanKind::UserTurn, 20, 22),
            ];
            (ids, spans)
        };
        let drive = |s: &mut Session, o: &mut O| -> Vec<StepPlan> {
            let mut plans = Vec::new();
            while let Some(plan) = s.next_step().unwrap() {
                o.step(s, &plan);
                let a = scripted_answers(&plan);
                s.complete_step(result_of(&plan, &a)).unwrap();
                s.take_stray_completions();
                s.check_conservation().unwrap();
                plans.push(plan);
            }
            assert!(s.is_idle(), "{at}: stalled");
            plans
        };
        for (id, (ids, spans)) in [
            (1u64, prompt(None, 40)),
            (2, prompt(Some(17), 50)),
            (3, prompt(Some(13), 60)),
        ] {
            o.cuts.insert(id, planned_cuts(ids.len(), 4));
            s.submit_typed(req(id, ids, 6), spans).unwrap();
            if id == 1 {
                drive(&mut s, &mut o);
            }
        }
        let plans = drive(&mut s, &mut o);
        // B and C are planned together from their first step: each reads its
        // reused prefix while the other is live.
        let first = &plans[0];
        let rows: BTreeMap<u64, u32> = first
            .seqs()
            .iter()
            .map(|r| (r.seq_id, r.context_len))
            .collect();
        assert_eq!(
            rows,
            BTreeMap::from([(2, want_b), (3, want_c)]),
            "{at}: first step"
        );
        let both = plans.iter().filter(|p| p.seqs().len() == 2).count();
        assert!(both > 1, "{at}: B and C ran side by side ({both} steps)");
        assert!(o.bad.is_empty(), "{at}: {:?}", o.bad);
        assert_eq!(o.reused, u64::from(want_b + want_c), "{at}");
        crate::replay::verify(
            s.input_log(),
            s.decision_log(),
            Box::new(crate::policy::FcfsLazyLru),
        )
        .unwrap();
    }
}
