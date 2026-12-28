//! Packet GDB, ONE_MIND.md 8.4.26, H-GDB-6: when a stream leaves, the buffers
//! of the wider passes' states go too. MLX cannot reuse them for a narrower
//! pass and would keep them all.
//!
//! A test binary of its own, with this one test: MLX counts its memory for the
//! whole process, so an engine of another test running beside it would be
//! counted here.
//!
//! Provenance: written in this repository (2026-12-22, packet GDB).

use om_core::mlx::mlx_engine;
use om_engine_sys::engine::{Engine, PageId, PoolConfig, Sample, SeqPlan, SnapshotId, StepPlan};
use support::{real, served_read, settings, Real};

#[path = "mlx_real_model/support.rs"]
mod support;

const PAGE: usize = 16;

struct Seq {
    id: u64,
    last: u32,
    at: usize,
    step: usize,
    pages: Vec<PageId>,
    snaps: Vec<SnapshotId>,
}

fn plan_of(s: &Seq, tokens: Vec<u32>) -> SeqPlan {
    SeqPlan {
        seq_id: s.id,
        context_len: s.at as u32,
        pages: s.pages[..(s.at + tokens.len()).div_ceil(PAGE)].to_vec(),
        tokens,
        snapshot_in: (s.step > 0).then(|| s.snaps[(s.step + 1) % 2]),
        snapshot_out: Some(s.snaps[s.step % 2]),
        sample: Sample::Greedy,
        emit_logits: false,
    }
}

fn step(engine: &mut Engine, plan_id: &mut u64, seqs: &mut [Seq], fed: Option<Vec<u32>>) -> u64 {
    *plan_id += 1;
    let fed_of = |s: &Seq| fed.clone().unwrap_or_else(|| vec![s.last]);
    let plans: Vec<SeqPlan> = seqs.iter().map(|s| plan_of(s, fed_of(s))).collect();
    let n: Vec<usize> = plans.iter().map(|p| p.tokens.len()).collect();
    let out = engine
        .run(&StepPlan {
            plan_id: *plan_id,
            seqs: plans,
        })
        .unwrap();
    for (k, s) in seqs.iter_mut().enumerate() {
        s.last = out.seqs[k].tokens[0];
        s.at += n[k];
        s.step += 1;
    }
    let m = engine.memory().unwrap();
    println!("rows={} {m:?}", seqs.len());
    m.active_bytes + m.cache_bytes
}

fn passes_get_narrower(real: &Real) {
    let pool = PoolConfig {
        page_tokens: PAGE as u32,
        page_count: 40,
        snapshot_count: 10,
        max_in_flight: 1,
    };
    let mut engine = mlx_engine(
        &real.identity,
        real.checkpoint(),
        &settings(served_read()),
        pool,
    )
    .unwrap();
    engine.set_overlap(true).unwrap();
    engine.set_state_residency(true).unwrap();
    // As good as no limit, which is Metal's default. The CPU build is run under
    // its own 32 MiB: since ESY-17 it hands nothing back, and that limit alone
    // holds what this looks for.
    if option_env!("OM_MLX_DEVICE") != Some("cpu") {
        engine.set_cache_limit(6 << 30).unwrap();
    }
    let mut plan_id = 0;
    let mut running: Vec<Seq> = Vec::new();
    for id in 1..=5u64 {
        let mut s = vec![Seq {
            id,
            last: 0,
            at: 0,
            step: 0,
            pages: engine.alloc_pages(5).unwrap(),
            snaps: engine.alloc_snapshots(2).unwrap(),
        }];
        let fed = (0..PAGE as u32)
            .map(|t| 1000 * id as u32 + 37 * t)
            .collect();
        step(&mut engine, &mut plan_id, &mut s, Some(fed));
        if id == 1 {
            for _ in 0..6 {
                step(&mut engine, &mut plan_id, &mut s, None);
            }
            engine.end_sequence(1).unwrap();
        } else {
            running.append(&mut s);
        }
    }
    let mut widest = 0;
    while !running.is_empty() {
        for _ in 0..6 {
            let held = step(&mut engine, &mut plan_id, &mut running, None);
            if running.len() == 4 {
                widest = widest.max(held);
            } else {
                assert!(
                    held <= widest,
                    "{held} bytes at {} rows, {widest} at 4",
                    running.len()
                );
            }
        }
        engine.end_sequence(running.pop().unwrap().id).unwrap();
    }
}

#[test]
fn a_stream_that_leaves_takes_its_buffers_with_it() {
    let Some(real) = real("OM_MLX_MODEL_8BIT") else {
        return;
    };
    passes_get_narrower(&real);
}
