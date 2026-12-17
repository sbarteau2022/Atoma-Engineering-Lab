//! Random workloads under the typed-DAG prefix index with up to four requests live: restarts, cancels and adopted
//! blocks, checked against an oracle that records, for every page slot and snapshot, the step ends of the state that
//! wrote it. A reused position must hold the bytes this request's own prompt would have written.
//!
//! Provenance: written by the M1 session as reviewer of PR 76 (evidence/review/om-dag-2a-fuzz.txt), made permanent
//! by the certifier on its advice. Consumer: `cargo test -p om-sched` (400 seeds; SEEDS=n for more, PAGES=1 runs the
//! same workload under the page index without the oracle).

use super::support::*;
use super::*;
use crate::determinism::splitmix64;
use crate::types::PrefixIndex;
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
    readmit: u64,
    adopted: u64,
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
    let seeds: u64 = std::env::var("SEEDS")
        .ok()
        .and_then(|x| x.parse().ok())
        .unwrap_or(400);
    let mut tot = [0u64; 8];
    let mut bad = 0;
    let mut stalls = 0;
    let mut again = 0;
    let pages_index = std::env::var("PAGES").is_ok();
    for seed in 0..seeds {
        let mut r = Rng(seed);
        let rec = r.n(2) == 1;
        let mr = 1 + r.n(4) as u32;
        let chunk = [4, 6, 8, 12][r.n(4) as usize];
        let eff = if rec { 4 } else { chunk };
        let c = SchedulerConfig {
            prefix_index: PrefixIndex::Dag,
            page_count: 12 + r.n(14) as u32,
            snapshot_count: 2 * mr + 1 + r.n(6) as u32,
            prefill_chunk: chunk,
            max_running: mr,
            token_budget: eff + mr - 1 + r.n(6) as u32,
            checkpoint_stride: if rec { Some(1 + r.n(3) as u32) } else { None },
            ..cfg(rec, true)
        };
        let c = SchedulerConfig {
            prefix_index: if pages_index {
                PrefixIndex::Pages
            } else {
                PrefixIndex::Dag
            },
            ..c
        };
        let mut s = session(c);
        let mut o = O::default();
        let mut pool: Vec<(Vec<u32>, Vec<Span>)> = vec![];
        let mut prompts: BTreeMap<u64, (Vec<u32>, Vec<Span>)> = BTreeMap::new();
        let mut id = 0u64;
        for round in 0..6 {
            for _ in 0..1 + r.n(5) {
                id += 1;
                let (mut ids, mut spans) = if !pool.is_empty() && r.n(4) > 0 {
                    pool[r.n(pool.len() as u64) as usize].clone()
                } else {
                    let n = 1 + r.n(13) as u32;
                    ((1..=n).collect(), vec![sp(SpanKind::System, 0, n)])
                };
                if r.n(3) > 0 && ids.len() < 26 {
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
                o.cuts
                    .insert(id, om_dag::chunk_ends(&spans, ids.len(), eff).unwrap());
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
                let plan = match s.next_step().unwrap() {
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
                done.extend(s.complete_step(result_of(&plan, &a)).unwrap());
                done.extend(s.take_stray_completions());
                s.check_conservation().unwrap();
                if let Some(t) = s.core.typed.as_ref() {
                    assert!(t.sizes().1 <= s.core.hash_page.len());
                }
                for d in done {
                    let (mut p, mut q) = prompts[&d.id].clone();
                    let a = p.len() as u32;
                    if !d.tokens.is_empty() && p.len() < 26 {
                        p.extend(&d.tokens);
                        q.push(sp(SpanKind::AssistantTurn, a, p.len() as u32));
                        pool.push((p, q));
                    }
                }
            }
            if !s.is_idle() {
                stalls += 1;
                if stalls < 6 {
                    let c = &s.core;
                    println!("STALL seed {seed} rec {rec} round {round}: waiting {} running {} free pages {}/{} cached pages {} free snaps {}/{} snap_cache {} prompt_ends {} last {:?}", c.waiting.len(), c.running.len(), c.free_pages.len(), c.cfg.page_count, c.cached_pages.len(), c.free_snaps.len(), c.cfg.snapshot_count, c.snap_cache.len(), c.prompt_ends.len(), decisions(&s).iter().rev().take(4).collect::<Vec<_>>());
                }
                break;
            }
            if let Some(t) = s.core.typed.as_ref() {
                assert_eq!(t.sizes().0, 0);
            }
            if r.n(2) == 0 && !pool.is_empty() {
                let (ids, _) = pool[r.n(pool.len() as u64) as usize].clone();
                let mut parent = None;
                for b in (0..ids.len() / 4).map(|i| &ids[4 * i..4 * i + 4]) {
                    let h = BlockManager::chain_hash(parent.as_ref(), b, b"test");
                    if !s.core.hash_page.contains_key(&h) {
                        if s.adopt_block(parent, b, b"test", rec).is_err() {
                            break;
                        }
                        let p = s.core.hash_page[&h];
                        for k in 0..4 {
                            o.page.insert((p.index, k), vec![9999]);
                        }
                        if let Some(c) = s.core.snap_cache.get(&h) {
                            o.snap.insert(c.snap.index, vec![9999]);
                        }
                        o.adopted += 1;
                    }
                    parent = Some(h);
                }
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
            o.adopted,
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
        if !o.bad.is_empty() {
            bad += 1;
            if bad < 4 {
                println!("FUZZ seed {seed} rec {rec}: {} {}", o.bad.len(), o.bad[0]);
            }
        }
    }
    println!("FUZZ seeds {seeds} bad {bad} stalls {stalls} asked-again {again}; reused ids {}, readmitted {}, adopted {}, cancels {}, preempted {}, pages evicted {}, snapshots evicted {}", tot[0], tot[1], tot[2], tot[3], tot[4], tot[5], tot[6]);
    assert_eq!(bad, 0);
    assert_eq!(stalls, 0, "a session was not idle after 5000 steps");
    // A step that plans nothing while work waits is a fault for om-drive (it dies loud): the core admits again.
    assert_eq!(again, 0, "the core answered no step while work was waiting");
}
