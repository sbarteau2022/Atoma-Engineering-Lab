//! `run_times RUN...` prints, for each run folder, one line per model
//! request (`model`, or `failed` when it gave no reply) and per tool call,
//! with its turn and its milliseconds, as the run's chain records them. Tab-separated; read by
//! `scripts/bench/tool_time.py`.
//!
//! Provenance: written in this repository (2026-12-24). No source file is
//! carried.

use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    for dir in std::env::args().skip(1) {
        let p = match om_telemetry::project_folder(Path::new(&dir)) {
            Ok(p) => p,
            Err(why) => {
                eprintln!("run_times: {dir}: {why}");
                return ExitCode::FAILURE;
            }
        };
        for m in &p.model_calls {
            let kind = m.failure.as_ref().map_or("model", |_| "failed");
            let (turn, seq, ms) = (m.turn, m.entry_seq, m.latency_millis.unwrap_or(0));
            println!("{kind}\t{dir}\t{turn}\t{seq}\t{ms}");
        }
        for t in &p.tool_calls {
            let (turn, call, ms) = (t.turn, t.call_index, t.latency_millis.unwrap_or(0));
            let ended = t.detail.as_deref().unwrap_or("");
            println!("tool\t{dir}\t{turn}\t{call}\t{ms}\t{ended}");
        }
    }
    ExitCode::SUCCESS
}
