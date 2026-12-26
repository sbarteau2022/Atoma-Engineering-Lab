//! What a jail costs a command: the time to start `true` and see it end,
//! without a jail and inside one, 200 times each and in turn, and the median
//! of each. On the machine in question:
//! `cargo run --release -p om-jail --example cost`.
//!
//! Provenance: written in this repository (2026-12-25). No source file is
//! carried.

use om_jail::{Jail, Network};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

const TIMES: usize = 200;

fn main() -> Result<(), String> {
    let program = ["/usr/bin/true", "/bin/true"]
        .into_iter()
        .find(|p| Path::new(p).exists())
        .ok_or("this machine has no `true`")?;
    let work = std::env::temp_dir().join(format!("om-jail-cost-{}", std::process::id()));
    std::fs::create_dir(&work).map_err(|e| format!("{}: {e}", work.display()))?;
    let made = Instant::now();
    let jail = Jail::new(Vec::new(), Vec::new(), Network::Internet)?;
    // As the executor does: one ruleset for every command.
    let ruleset = jail.ruleset(&work)?;
    let made = made.elapsed();
    let mut took = [Vec::new(), Vec::new()];
    for _ in 0..TIMES {
        for (jailed, took) in took.iter_mut().enumerate() {
            let start = Instant::now();
            let mut command = match jailed {
                0 => Command::new(program),
                _ => ruleset.command(program),
            };
            let status = command
                .current_dir(&work)
                .env_clear()
                .stdin(Stdio::null())
                .status()
                .map_err(|e| format!("{program}: {e}"))?;
            if !status.success() {
                return Err(format!("{program} ended with {status}, jailed={jailed}"));
            }
            took.push(start.elapsed());
        }
    }
    std::fs::remove_dir(&work).map_err(|e| format!("{}: {e}", work.display()))?;
    let [open, jailed] = took.map(|mut all| {
        all.sort();
        all[TIMES / 2].as_micros()
    });
    println!(
        "os={} arch={} commands={TIMES} median_us: open={open} jailed={jailed} added={}; making the jail once: {} us",
        std::env::consts::OS,
        std::env::consts::ARCH,
        jailed.saturating_sub(open),
        made.as_micros()
    );
    Ok(())
}
