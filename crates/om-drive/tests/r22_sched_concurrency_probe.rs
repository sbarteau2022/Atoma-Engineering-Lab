//! R22 probe for the scheduler-concurrency report
//! (`evidence/review/sched-concurrency-r22.txt`). Not a gate: every test is
//! `#[ignore]` and asserts only what the report states as measured. Run:
//!
//! ```text
//! cargo test -p om-drive --test r22_sched_concurrency_probe -- --ignored --nocapture --test-threads 1
//! ```
//!
//! What it measures, on the CPU reference engine (step counts and decision
//! counts, which are deterministic; no timing): how the default policy
//! (`fcfs-lazy-lru`) orders concurrent requests under a small pool (P1), how
//! the step count of one workload moves with `max_running` (P2), and how
//! often a depth-2 driver runs a step ahead on a dense and on a recurrent
//! model (P3). The reference executor's tokens are not a model's; nothing
//! here says how fast anything runs on the M1.
//!
//! Provenance: written in this repository (2026-12-19, scheduler concurrency
//! R22).

mod common;
use common::*;
use om_drive::Driver;
use om_regulator::ir::regulator::Mode;
use om_sched::record::Decision;
use om_sched::types::Request;
use std::collections::BTreeMap;

struct Trace {
    first_token_step: BTreeMap<u64, u64>,
    end_step: BTreeMap<u64, u64>,
    held: BTreeMap<u64, u64>,
    preempted: u64,
    /// (victim, for whom, tokens it had generated) per preemption.
    victims: BTreeMap<u64, (u64, u64)>,
    steps: u64,
    widths: Vec<u32>,
}

fn drive(d: &mut Driver, reqs: Vec<Request>) -> Trace {
    for r in reqs {
        d.submit(r).unwrap();
    }
    let mut t = Trace {
        first_token_step: BTreeMap::new(),
        end_step: BTreeMap::new(),
        held: BTreeMap::new(),
        preempted: 0,
        victims: BTreeMap::new(),
        steps: 0,
        widths: Vec::new(),
    };
    loop {
        if d.core().is_idle() {
            break;
        }
        let rep = d.step().unwrap();
        if let om_drive::StepKind::NoPlan(_) = rep.kind {
            break;
        }
        t.steps += 1;
        if rep.sequences > 0 {
            t.widths.push(rep.sequences);
        }
        for (id, _) in d.take_produced() {
            t.first_token_step.entry(id).or_insert(t.steps);
        }
        for e in d.take_ended() {
            t.end_step.insert(e.request, t.steps);
        }
    }
    for r in d.decision_log().unwrap().receipts() {
        match &r.body().decision {
            Decision::Held { request, .. } => *t.held.entry(*request).or_default() += 1,
            Decision::Preempted {
                victim, generated, ..
            } => {
                t.preempted += 1;
                let e = t.victims.entry(*victim).or_default();
                e.0 += 1;
                e.1 += u64::from(*generated);
            }
            _ => {}
        }
    }
    t
}

fn shape(pages: u32, max_running: u32) -> Shape {
    Shape {
        pages,
        max_running,
        max_seqs_per_step: max_running,
        token_budget: 16,
        prefill_chunk: 8,
        max_waiting: 64,
        prefix_cache: false,
    }
}

/// P1. One long request (prompt 60, 24 new: 21 four-token pages at its
/// end) and five short ones (prompt 12, 12 new: 6 pages), in two arrival
/// orders, three running sequences, on a pool of 32 pages and on one of 24
/// (where the three running sequences no longer fit at once).
#[test]
#[ignore]
fn p1_head_of_line_under_a_small_pool() {
    let f = Fixture::new(false);
    let long = || request(1, prompt(1, 60), 24);
    let shorts = || {
        (2..=6)
            .map(|id| request(id, prompt(id as u32, 12), 12))
            .collect::<Vec<_>>()
    };
    for pages in [32u32, 24] {
        for (name, reqs) in [
            (
                "long first",
                std::iter::once(long()).chain(shorts()).collect::<Vec<_>>(),
            ),
            (
                "long last",
                shorts()
                    .into_iter()
                    .chain(std::iter::once(long()))
                    .collect(),
            ),
        ] {
            let name = format!("pages={pages} {name}");
            let mut d = open_serial(&f, shape(pages, 3), Mode::Off);
            let t = drive(&mut d, reqs);
            let short_ttft: Vec<u64> = (2..=6).map(|id| t.first_token_step[&id]).collect();
            let short_end: Vec<u64> = (2..=6).map(|id| t.end_step[&id]).collect();
            println!(
            "P1 {name}: steps={} long ttft={} end={} | shorts ttft={:?} end={:?} | held(request->count)={:?} preempted={} victims(id->(times, generated tokens discarded))={:?}",
            t.steps, t.first_token_step[&1], t.end_step[&1], short_ttft, short_end, t.held, t.preempted, t.victims
        );
        }
    }
}

/// P2. Eight equal requests at max_running 1, 2, 4 and 8 (pool large enough
/// that memory never binds).
#[test]
#[ignore]
fn p2_steps_against_width() {
    let f = Fixture::new(false);
    for w in [1u32, 2, 4, 8] {
        let mut s = shape(256, w);
        s.token_budget = 64;
        let mut d = open_serial(&f, s, Mode::Off);
        let reqs = (1..=8)
            .map(|id| request(id, prompt(id as u32, 12), 16))
            .collect();
        let t = drive(&mut d, reqs);
        let mean = t.widths.iter().map(|&x| f64::from(x)).sum::<f64>() / t.widths.len() as f64;
        let max = t.widths.iter().copied().max().unwrap_or(0);
        let ttft: Vec<u64> = (1..=8).map(|id| t.first_token_step[&id]).collect();
        println!(
            "P2 max_running={w}: steps={} mean seqs/step={mean:.2} max={max} ttft by id={ttft:?}",
            t.steps
        );
    }
}

/// P3. Depth 2 asked, same workload, dense model and model with a
/// gated-delta layer: how many steps ran ahead.
#[test]
#[ignore]
fn p3_depth_two_on_dense_and_recurrent() {
    for recurrent in [false, true] {
        let f = Fixture::new(recurrent);
        let mut s = shape(64, 4);
        s.token_budget = 32;
        s.prefix_cache = recurrent; // the recurrent fixture states a stride
        let mut d = open(&f, s, Mode::Off);
        let served = d.served_depth();
        let reqs = (1..=4)
            .map(|id| request(id, prompt(id as u32, 10), 20))
            .collect();
        let t = drive(&mut d, reqs);
        let st = d.stats();
        println!(
            "P3 recurrent={recurrent}: served={served:?} steps={} ahead_planned={} ahead_declined={}",
            t.steps, st.ahead_planned, st.ahead_declined
        );
    }
}
