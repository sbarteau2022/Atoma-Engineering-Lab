//! Memory audit (evidence/memory-audit/PREREG.txt, M7): what a driver that
//! stays open keeps of the runs it has finished.
//! A measurement, not a check: ignored, run by hand, read from its print.
//! `cargo test --release -p om-drive --test record_growth -- --ignored --nocapture`.
//!
//! The engine is the reference executor of the test fixture, whose pools and
//! model are fixed and tiny. What grows between the rounds is the record: the
//! input, decision and core logs, held by the driver until it is closed.
//!
//! Provenance: written in this repository (2026-12-25, memory audit).

mod common;
use common::*;
use om_drive::{Driver, SchedPolicy};
use om_regulator::ir::regulator::Mode;

fn resident_bytes() -> u64 {
    status_bytes("VmRSS:")
}

/// `rounds` readings of `each` requests, one after another, each of `prompt`
/// tokens and 32 new ones, on pages of 4 tokens.
fn growth(prompt_tokens: u32, rounds: u32, each: u32) {
    let f = Fixture::new(false);
    let shape = Shape {
        pages: (prompt_tokens + 32).div_ceil(4) + 1,
        max_running: 1,
        max_seqs_per_step: 1,
        token_budget: 64,
        prefill_chunk: 64,
        max_waiting: 4,
        prefix_cache: false,
    };
    let mut d = open_serial(&f, shape, Mode::Off);
    let mut id = 0;
    let mut last = (0, 0);
    for round in 0..rounds {
        for _ in 0..each {
            id += 1;
            d.submit(request(id, prompt(id as u32 % 200, prompt_tokens), 32))
                .unwrap();
            d.run_until_idle().unwrap();
            let ended = d.take_ended();
            assert_eq!(ended.len(), 1);
            d.take_produced();
        }
        let now = (d.stats().steps, resident_bytes());
        if round > 0 {
            println!(
                "{prompt_tokens} prompt tokens, {} pages read a step at the end: {} steps, {:.0} bytes a step more",
                (prompt_tokens + 32) / 4,
                now.0,
                (now.1 as f64 - last.1 as f64) / (now.0 - last.0) as f64
            );
        }
        last = now;
    }
    let logs = [
        d.input_log().unwrap().encode().len(),
        d.decision_log().unwrap().encode().len(),
        d.core_log().unwrap().encode().unwrap().len(),
    ];
    println!(
        "  encoded, a step: inputs {}, decisions {}, core {}",
        logs[0] as u64 / last.0,
        logs[1] as u64 / last.0,
        logs[2] as u64 / last.0
    );
}

#[test]
#[ignore = "a measurement: run by hand with --release --nocapture"]
fn record_growth() {
    growth(16, 4, 60);
    growth(128, 4, 60);
    growth(480, 4, 40);
}

fn status_bytes(field: &str) -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with(field)).unwrap();
    line.split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u64>()
        .unwrap()
        * 1024
}

/// Packet MEM-5 (evidence/memory-audit/PREREG-MEM-5.txt, R1, R3, R5): what a
/// journaled run of `STEPS` steps (default 100,000) holds in memory as it
/// goes, what a step takes, and what closing adds and takes. `ACTING=1` runs
/// the acting regulator with the draft lane and the width controller, four
/// requests queued at a time, of which the pool holds one. `TIGHT=1` makes
/// requests contend: up to four run on 20 pages of 4 tokens, so most are
/// preempted, and a submit over the queue's four is refused. Point
/// `CARGO_TARGET_DIR` at a memory file system to leave the disk's sync out.
#[test]
#[ignore = "a measurement: run by hand with --release --nocapture"]
fn record_leaves_memory() {
    let steps: u64 = std::env::var("STEPS").map_or(100_000, |s| s.parse().unwrap());
    let f = Fixture::new(false);
    let dir = Dir::new("record-memory");
    let run = dir.file("run");
    let acting = std::env::var_os("ACTING").is_some();
    let tight = std::env::var_os("TIGHT").is_some();
    let rows = if acting || tight { 4 } else { 1 };
    let shape = Shape {
        pages: if tight { 20 } else { 48 },
        max_running: rows,
        max_seqs_per_step: rows,
        token_budget: 64,
        prefill_chunk: 64,
        max_waiting: 4,
        prefix_cache: false,
    };
    let cfg = if tight {
        config(&f, shape, Mode::Shadow, SchedPolicy::FcfsReuse, 1)
    } else if acting {
        config(&f, shape, Mode::Acting, SchedPolicy::FcfsLaneWidth, 1)
    } else {
        drive_config_serial(&f, shape, Mode::Shadow)
    };
    let mut d = Driver::open(cfg, &f.spec, f.identity.clone()).unwrap();
    d.attach_journal(&run, 1).unwrap();
    let marks = [steps / 10, steps / 4, steps / 2, steps];
    let mut at = 0;
    let mut first = 0;
    let mut id = 0;
    let start = std::time::Instant::now();
    while at < marks.len() {
        if tight {
            for _ in 0..7 {
                id += 1;
                let _ = d.submit(request(id, prompt(id as u32 % 200, 8), 24));
            }
        } else {
            for _ in 0..rows {
                id += 1;
                d.submit(request(id, prompt(id as u32 % 200, 128), 32))
                    .unwrap();
            }
        }
        d.run_until_idle().unwrap();
        let ended = d.take_ended().len();
        assert!(ended == rows as usize || tight && ended > 0);
        d.take_produced();
        let done = d.stats().steps;
        if done >= marks[at] {
            let now = status_bytes("VmRSS:");
            if at == 0 {
                first = now;
            }
            println!(
                "{done} steps, {id} requests: resident {:.2} MB, {:+.2}% on the first mark, {:.1} us a step so far",
                now as f64 / 1e6,
                (now as f64 / first as f64 - 1.0) * 100.0,
                start.elapsed().as_secs_f64() * 1e6 / done as f64
            );
            at += 1;
        }
    }
    let (s, r) = (d.core().stats(), d.stats().refused);
    println!("{} preemptions, {r} submits refused", s.preemptions);
    d.shutdown(om_drive::ShutdownMode::Drain).unwrap();
    // The peak starts again from what is resident now (proc(5), clear_refs).
    std::fs::write("/proc/self/clear_refs", "5").unwrap();
    let before = status_bytes("VmHWM:");
    let start = std::time::Instant::now();
    let rec = d.finish(&run).unwrap();
    println!(
        "close: {:.2} s, peak {:+.2} MB, record {:.1} MB",
        start.elapsed().as_secs_f64(),
        (status_bytes("VmHWM:") as f64 - before as f64) / 1e6,
        rec.bytes.iter().sum::<u64>() as f64 / 1e6
    );
}
