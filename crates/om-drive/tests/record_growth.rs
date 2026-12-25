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
use om_regulator::ir::regulator::Mode;

fn resident_bytes() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with("VmRSS:")).unwrap();
    line.split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u64>()
        .unwrap()
        * 1024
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
        d.input_log().encode().len(),
        d.decision_log().encode().len(),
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
