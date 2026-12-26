//! The writer property of the typed-DAG prefix index (packet DAG-2a; outside
//! review `evidence/review/om-dag-2a-R15.txt`, B1): every id a request reuses
//! was written by the step a fresh prefill of that request would use, and so
//! is every recurrent checkpoint it reads.
//!
//! The oracle records, for every page slot, the step (context, end) that last
//! wrote it, and for every snapshot the step ends that led to it. At a
//! request's first step it compares each reused id with the planned chunk
//! that covers it, and the snapshot read with the plan's cuts up to the hit.
//!
//! Provenance: the oracle and scenarios P0, P1, P1R, P2, P4, P5 are the
//! reviewer's probe (`evidence/review/om-dag-2a-probe.txt`), made permanent
//! with assertions; the engine is the scripted one of `support.rs`, input data
//! for a state machine, not evidence about any engine.

use super::support::*;
use super::*;
use om_ir::text::SpanKind;
use std::collections::BTreeSet;

fn sp(kind: SpanKind, start: u32, end: u32) -> Span {
    Span { kind, start, end }
}

#[derive(Default)]
struct Oracle {
    /// (page index, slot) -> the step (context, end) that wrote it.
    page: BTreeMap<(u32, u32), (u32, u32)>,
    /// snapshot index -> the step ends that led to it.
    snap: BTreeMap<u32, Vec<u32>>,
    seen: BTreeSet<u64>,
    ends: BTreeMap<u64, Vec<u32>>,
    cuts: BTreeMap<u64, Vec<u32>>,
    bad: Vec<String>,
}

impl Oracle {
    fn plan(&mut self, s: &Session, id: u64, prompt: &[u32]) {
        let chunk = eff_chunk(&s.core.cfg);
        self.cuts.insert(id, planned_cuts(prompt.len(), chunk));
    }

    fn step(&mut self, s: &Session, plan: &StepPlan) {
        let pt = s.core.cfg.page_tokens;
        for row in plan.seqs() {
            let run = s
                .core
                .running
                .iter()
                .find(|r| r.req.id == row.seq_id)
                .unwrap();
            let cuts = self.cuts[&row.seq_id].clone();
            if self.seen.insert(row.seq_id) && row.context_len > 0 {
                for p in 0..row.context_len {
                    let end = *cuts.iter().find(|&&c| c > p).unwrap();
                    let start = cuts.iter().rev().find(|&&c| c <= p).copied().unwrap_or(0);
                    let got = self.page[&(run.pages[(p / pt) as usize].index, p % pt)];
                    if got != (start, end) {
                        self.bad.push(format!(
                            "request {} id {p}: written by step {got:?}, a fresh prefill uses {:?}",
                            row.seq_id,
                            (start, end)
                        ));
                    }
                }
                if row.snapshot_in.generation != 0 {
                    let got = self.snap[&row.snapshot_in.index].clone();
                    let want: Vec<u32> = cuts
                        .iter()
                        .copied()
                        .filter(|&c| c <= row.context_len)
                        .collect();
                    if got != want {
                        self.bad.push(format!(
                            "request {} checkpoint: steps ended at {got:?}, a fresh prefill's at {want:?}",
                            row.seq_id
                        ));
                    }
                    self.ends.insert(row.seq_id, want);
                }
            }
            let end = row.context_len + row.query_len;
            for p in row.context_len..end {
                self.page.insert(
                    (run.pages[(p / pt) as usize].index, p % pt),
                    (row.context_len, end),
                );
            }
            let e = self.ends.entry(row.seq_id).or_default();
            e.push(end);
            if row.snapshot_out.generation != 0 {
                self.snap.insert(row.snapshot_out.index, e.clone());
            }
        }
    }

    /// Submits one request and runs until idle; returns its tokens.
    fn go(&mut self, s: &mut Session, r: Request, spans: Option<Vec<Span>>) -> Vec<u32> {
        let id = r.id;
        self.plan(s, id, &r.prompt);
        match spans {
            Some(x) => s.submit_typed(r, x).unwrap(),
            None => s.submit(r).unwrap(),
        }
        let mut out = vec![];
        while let Some(plan) = s.next_step().unwrap() {
            self.step(s, &plan);
            let a = scripted_answers(&plan);
            for c in s.complete_step(result_of(&plan, &a)).unwrap() {
                if c.id == id {
                    out = c.tokens;
                }
            }
        }
        out
    }
}

fn hit_of(s: &Session, request: u64) -> u32 {
    decisions(s)
        .iter()
        .rev()
        .find_map(|d| match d {
            Decision::Admitted {
                request: r,
                hit_tokens,
                ..
            } if *r == request => Some(*hit_tokens),
            _ => None,
        })
        .unwrap()
}

#[test]
fn p0_the_oracle_is_quiet_on_a_plain_shared_prefix() {
    let mut s = session(dag_cfg(false));
    let mut o = Oracle::default();
    let t = vec![
        sp(SpanKind::System, 0, 4),
        sp(SpanKind::Document, 4, 12),
        sp(SpanKind::UserTurn, 12, 14),
    ];
    let mut a: Vec<u32> = (1..=14).collect();
    o.go(&mut s, req(1, a.clone(), 2), Some(t.clone()));
    a[13] = 77;
    o.go(&mut s, req(2, a, 2), Some(t));
    assert_eq!(hit_of(&s, 2), 12);
    assert!(o.bad.is_empty(), "{:?}", o.bad);
}

/// Request 1 generates; request 2 carries its reply; request 3 repeats 2.
fn three_turns(recurrent: bool, prefix_index: PrefixIndex) -> (u32, u32, Vec<String>) {
    let mut s = session(SchedulerConfig {
        prefix_index,
        ..dag_cfg(recurrent)
    });
    let mut o = Oracle::default();
    let a: Vec<u32> = (1..=14).collect();
    let at = [sp(SpanKind::System, 0, 12), sp(SpanKind::UserTurn, 12, 14)];
    let r = o.go(&mut s, req(1, a.clone(), 7), Some(at.to_vec()));
    let mut b = a;
    b.extend(&r[..6]);
    b.extend([30, 31]);
    let mut bt = at.to_vec();
    bt.extend([
        sp(SpanKind::AssistantTurn, 14, 20),
        sp(SpanKind::UserTurn, 20, 22),
    ]);
    o.go(&mut s, req(2, b.clone(), 2), Some(bt.clone()));
    let h2 = hit_of(&s, 2);
    o.go(&mut s, req(3, b, 2), Some(bt));
    (h2, hit_of(&s, 3), o.bad)
}

#[test]
fn p1_a_third_request_never_reuses_what_the_first_one_decoded() {
    let (h2, h3, bad) = three_turns(false, PrefixIndex::Dag);
    // Of chunk 6 and pages of 4, 12 is the only common edge in 22 ids.
    assert_eq!((h2, h3), (12, 12));
    assert!(bad.is_empty(), "{bad:?}");
}

#[test]
fn p1r_nor_its_recurrent_checkpoint() {
    // Request 2's own planned prefill of 12..22 was not cached while request
    // 1's decode pages held those hashes (the rule before packet MEM-7), so
    // request 3 reused what 2 did. Now it reuses what 2 computed.
    for (index, third) in [(PrefixIndex::DagDecoded, 12), (PrefixIndex::Dag, 20)] {
        let (h2, h3, bad) = three_turns(true, index);
        assert_eq!((h2, h3), (12, third));
        assert!(bad.is_empty(), "{bad:?}");
    }
}

#[test]
fn p2_the_same_ids_under_other_spans_are_not_reused() {
    let mut s = session(dag_cfg(false));
    let mut o = Oracle::default();
    let a: Vec<u32> = (1..=13).collect();
    o.go(&mut s, req(1, a.clone(), 2), None);
    let t = vec![
        sp(SpanKind::System, 0, 3),
        sp(SpanKind::Document, 3, 12),
        sp(SpanKind::UserTurn, 12, 13),
    ];
    o.go(&mut s, req(2, a.clone(), 2), Some(t.clone()));
    o.go(&mut s, req(3, a, 2), Some(t));
    assert_eq!(hit_of(&s, 2), 0);
    assert!(o.bad.is_empty(), "{:?}", o.bad);
}

/// Packet MEM-6. The first prompt ends inside a page. Under the old rule a
/// state stays there once the reply has filled the page, and neither a longer
/// prompt nor the same one again asks for it; under
/// the new one there is none, and the same tokens are resumed.
#[test]
fn p4_a_prompt_end_checkpoint_is_never_read_and_is_no_longer_kept() {
    let seen = [true, false].map(|prompt_end_states| {
        let mut s = session(SchedulerConfig {
            prompt_end_states,
            // The two rules of that time (packet MEM-7 ended the other).
            prefix_index: if prompt_end_states {
                PrefixIndex::DagDecoded
            } else {
                PrefixIndex::Dag
            },
            ..dag_cfg(true)
        });
        let mut o = Oracle::default();
        let a: Vec<u32> = (1..=13).collect();
        let (one, two) = (sp(SpanKind::System, 0, 10), sp(SpanKind::UserTurn, 10, 13));
        o.go(&mut s, req(1, a[..10].to_vec(), 5), Some(vec![one]));
        o.go(&mut s, req(2, a.clone(), 2), Some(vec![one, two]));
        assert!(o.bad.is_empty(), "{:?}", o.bad);
        // The same prompt again: even the old rule does not find its state.
        o.go(&mut s, req(3, a[..10].to_vec(), 2), Some(vec![one]));
        (s.core().prompt_ends.len(), hit_of(&s, 2), hit_of(&s, 3))
    });
    assert_eq!(seen, [(1, 8, 8), (0, 8, 8)]);
}

#[test]
fn p5_a_page_evicted_then_written_again_by_decode_is_not_reused() {
    let mut s = session(SchedulerConfig {
        page_count: 10,
        ..dag_cfg(false)
    });
    let mut o = Oracle::default();
    let d: Vec<u32> = (1..=14).collect();
    let mut a = d.clone();
    a.extend((13..19).map(|l| scripted_token(3, l)));
    a.extend([30, 31]);
    let t = vec![
        sp(SpanKind::System, 0, 12),
        sp(SpanKind::UserTurn, 12, 14),
        sp(SpanKind::AssistantTurn, 14, 20),
        sp(SpanKind::UserTurn, 20, 22),
    ];
    o.go(&mut s, req(1, a.clone(), 2), Some(t.clone()));
    o.go(&mut s, req(2, vec![60, 61, 62, 63], 34), None);
    o.go(&mut s, req(3, d, 7), Some(t[..2].to_vec()));
    o.go(&mut s, req(4, a, 2), Some(t));
    assert!(o.bad.is_empty(), "{:?}", o.bad);
}

#[test]
fn the_small_pool_workload_reuses_only_what_its_own_plan_writes() {
    // The workload of `a_small_pool_under_preemption...`, under the oracle,
    // on both a plain and a recurrent model, with replies fed back as turns.
    for recurrent in [false, true] {
        let mut s = session(SchedulerConfig {
            page_count: 10,
            token_budget: 8,
            max_running: 3,
            ..dag_cfg(recurrent)
        });
        let mut o = Oracle::default();
        let mut last: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for id in 1..=12u64 {
            let doc = if id % 3 == 0 { 200 } else { 100 };
            let mut ids: Vec<u32> = vec![1, 2, 3, 4];
            ids.extend((0..8).map(|i| doc + i));
            let mut spans = vec![sp(SpanKind::System, 0, 4), sp(SpanKind::Document, 4, 12)];
            if let Some(r) = last.get(&doc) {
                let n = ids.len() as u32;
                ids.extend(r.iter().take(4));
                spans.push(sp(SpanKind::AssistantTurn, n, ids.len() as u32));
            }
            let n = ids.len() as u32;
            ids.extend((0..1 + (id % 5) as u32).map(|i| 40 + i));
            spans.push(sp(SpanKind::UserTurn, n, ids.len() as u32));
            let out = o.go(&mut s, req(id, ids, 2 + 3 * (id % 3) as u32), Some(spans));
            last.insert(doc, out);
        }
        assert!(o.bad.is_empty(), "recurrent={recurrent}: {:?}", o.bad);
        assert!(
            s.core().stats().prefix_hit_tokens > 0,
            "recurrent={recurrent}"
        );
    }
}
