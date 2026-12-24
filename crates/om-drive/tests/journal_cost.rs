//! Packet WAL-2 (ONE_MIND.md §8.4.35, revision 2): what the run journal costs.
//! A measurement, not a check: ignored, run by hand, read from its print.
//!
//! Two numbers, each a median over repeated runs on the CPU reference
//! executor (the cloud machine's disk; not measured on a Mac):
//!
//! 1. `per_checkpoint_us`: one journal record written and synced, through
//!    [`om_drive::journal::time_checkpoints`], with the tail sizes of the
//!    reference workload (each log's bytes over the run's checkpoints). This
//!    is the writer thread's cost per step at `--checkpoint-every 1`.
//! 2. `run_ms`: the 14-request reference workload served to idle and
//!    closed, with no journal and with one at `every = 1`. The difference is
//!    the part of the journal's cost the driver waits for.
//!
//! The same file runs against revision 1 (main before WAL-2): its
//! `time_checkpoints` is the same function. Run:
//! `cargo test --release -p om-drive --test journal_cost -- --ignored --nocapture`.
//!
//! Provenance: written in this repository.

mod common;
use common::*;
use om_drive::journal::{read_checkpoints, time_checkpoints};
use om_drive::{Driver, ShutdownMode};
use om_regulator::ir::regulator::Mode;
use std::time::Instant;

fn shape() -> Shape {
    Shape {
        pages: 48,
        max_running: 4,
        max_seqs_per_step: 4,
        token_budget: 32,
        prefill_chunk: 16,
        max_waiting: 64,
        prefix_cache: true,
    }
}

/// Serves the whole workload and closes; returns the milliseconds.
fn serve(f: &Fixture, journal: bool, dir: &Dir) -> f64 {
    let run = dir.file("run");
    let mut cfg = drive_config(f, shape(), Mode::Shadow);
    cfg.pipeline_depth = 2;
    let mut d = Driver::open(cfg, &f.spec, f.identity.clone()).unwrap();
    if journal {
        d.attach_journal(&run, 1).unwrap();
    }
    for r in workload() {
        d.submit(r).unwrap();
    }
    let start = Instant::now();
    d.run_until_idle().unwrap();
    d.shutdown(ShutdownMode::Drain).unwrap();
    d.finish(&run).unwrap();
    start.elapsed().as_secs_f64() * 1e3
}

fn median(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(|a, b| a.total_cmp(b));
    (v[v.len() / 2], v[0], v[v.len() - 1])
}

#[test]
#[ignore = "a measurement: run by hand with --release --nocapture"]
fn journal_cost() {
    let f = Fixture::new(false);
    // Checkpoints of one journaled run: counted on a journal kept open.
    let probe = Dir::new("wal-cost-probe");
    let run = probe.file("run");
    let mut cfg = drive_config(&f, shape(), Mode::Shadow);
    cfg.pipeline_depth = 2;
    let mut d = Driver::open(cfg, &f.spec, f.identity.clone()).unwrap();
    d.attach_journal(&run, 1).unwrap();
    for r in workload() {
        d.submit(r).unwrap();
    }
    d.run_until_idle().unwrap();
    d.shutdown(ShutdownMode::Drain).unwrap();
    let checkpoints = read_checkpoints(&run).unwrap().all.len() + 1;
    let rec = d.finish(&run).unwrap();
    let tails: Vec<Vec<u8>> = (0..5)
        .map(|k| vec![0x5a; (rec.bytes[k] as usize) / checkpoints])
        .collect();
    println!(
        "workload: checkpoints={checkpoints} log_bytes={:?} tail_bytes_per_checkpoint={:?}",
        &rec.bytes[..5],
        tails.iter().map(Vec::len).collect::<Vec<_>>()
    );

    // 1. One record written and synced.
    let mut per = Vec::new();
    for round in 0..15 {
        let dir = Dir::new(&format!("wal-cost-cp{round}"));
        let t = time_checkpoints(
            &dir.file("j"),
            std::array::from_fn(|_| vec![0u8; 64]),
            std::array::from_fn(|k| tails[k].as_slice()),
            rec.manifest,
            200,
        )
        .unwrap();
        per.push(t.as_secs_f64() * 1e6 / 200.0);
    }
    let (m, lo, hi) = median(per);
    println!("per_checkpoint_us median={m:.1} min={lo:.1} max={hi:.1} (15 rounds x 200)");

    // 2. The workload served, alternating plain and journaled.
    let (mut plain, mut journaled) = (Vec::new(), Vec::new());
    for round in 0..15 {
        let a = Dir::new(&format!("wal-cost-plain{round}"));
        plain.push(serve(&f, false, &a));
        let b = Dir::new(&format!("wal-cost-journal{round}"));
        journaled.push(serve(&f, true, &b));
    }
    let (pm, plo, phi) = median(plain);
    let (jm, jlo, jhi) = median(journaled);
    println!("run_ms plain median={pm:.2} min={plo:.2} max={phi:.2}");
    println!("run_ms journaled median={jm:.2} min={jlo:.2} max={jhi:.2}");
    println!("journal_overhead_pct={:.1}", (jm - pm) / pm * 100.0);
}
