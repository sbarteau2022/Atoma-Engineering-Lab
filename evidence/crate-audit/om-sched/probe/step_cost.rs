// What a decode step costs the scheduler with a full waiting queue.
//
// Provenance: written in this repository (2026-12-28, crate audit of
// om-sched, check A4).
use super::session::Session;
use crate::abi::{PageRef, SnapRef, StepResult, RT_OK};
use crate::determinism::Mode;
use crate::policy::FcfsLane;
use crate::types::{Lane, PrefixIndex, Request, RequestSampling, SchedulerConfig};
use std::time::Instant;

fn median_step_ns(waiting: u64, shared: bool) -> (u128, u128) {
    let cfg = SchedulerConfig {
        prompt_end_states: false,
        piece_tokens: None,
        page_tokens: 64,
        page_count: 4096,
        snapshot_count: 3,
        vocab_size: 1000,
        has_recurrent: true,
        mode: Mode::Deterministic,
        max_running: 8,
        max_seqs_per_step: 8,
        token_budget: 512,
        prefill_chunk: 64,
        prefix_cache: true,
        max_waiting: 128,
        spill_snapshots: false,
        prefix_index: PrefixIndex::Pages,
        checkpoint_stride: Some(1024),
    };
    let pages = (0..4096)
        .map(|index| PageRef {
            index,
            generation: 1,
        })
        .collect();
    let snaps = (0..3)
        .map(|index| SnapRef {
            index,
            generation: 1,
        })
        .collect();
    let mut s = Session::open(cfg, pages, snaps, Box::new(FcfsLane)).unwrap();
    let req = |id: u64, n: u32, max| Request {
        id,
        prompt: (0..n)
            .map(|i| (i * 7 + if shared { 0 } else { id as u32 }) % 1000)
            .collect(),
        max_new_tokens: max,
        sampling: RequestSampling::Greedy,
        stop_tokens: vec![],
        cache_salt: vec![],
        deadline: None,
        lane: Lane::interactive(),
    };
    let mut ns = Vec::new();
    if shared {
        // One request computes the prefix the waiting ones share.
        s.submit(req(1000, 8000, 1)).unwrap();
        while let Some(p) = s.next_step().unwrap() {
            let ids: Vec<_> = p
                .seqs()
                .iter()
                .map(|q| (q.seq_id, RT_OK, vec![5u32]))
                .collect();
            s.complete_step(StepResult::from_answers(p.plan_id(), &ids))
                .unwrap();
        }
    }
    s.submit(req(1, 10, 1100)).unwrap();
    for step in 0..1010 {
        if step == 5 {
            for w in 0..waiting {
                s.submit(req(2 + w, 8000, 10)).unwrap();
            }
        }
        let t = Instant::now();
        let p = s.next_step().unwrap().unwrap();
        let ids: Vec<_> = p
            .seqs()
            .iter()
            .map(|q| (q.seq_id, RT_OK, vec![5u32]))
            .collect();
        assert_eq!(ids.len(), 1);
        s.complete_step(StepResult::from_answers(p.plan_id(), &ids))
            .unwrap();
        if step >= 10 {
            ns.push(t.elapsed().as_nanos());
        }
    }
    ns.sort();
    (ns[ns.len() / 2], ns[ns.len() * 99 / 100])
}

#[test]
#[ignore]
fn a_step_with_a_full_queue() {
    for (round, shared) in [(0, false), (1, false), (2, true), (3, true)] {
        let (a, b) = (median_step_ns(0, shared), median_step_ns(127, shared));
        println!("round {round}, shared prefix {shared}: none waiting {a:?} ns, 127 waiting {b:?} ns, ratio {:.1}", b.0 as f64 / a.0 as f64);
    }
}
