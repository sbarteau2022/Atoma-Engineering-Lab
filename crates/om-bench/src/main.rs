//! `om-bench` binary. Only subcommand so far: `mem3 measure <path>`.
//!
//! Provenance: written in this repository (packet P8-01, ONE_MIND.md §6
//! PR-MEM-3 and §8.4.4). No source file is carried.
//!
//! Consumer of [`om_bench`] (packet P8-01, ONE_MIND.md §6, §8.4.4). Every
//! refusal exits non-zero with the cause named on stderr. A successful run
//! writes the measurement lines to stdout and exits zero.

use std::process::ExitCode;

const USAGE: &str = "usage: om-bench mem3 measure <edge file>";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("mem3") => dispatch_mem3(&args[2..]),
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn dispatch_mem3(rest: &[String]) -> ExitCode {
    match rest.first().map(String::as_str) {
        Some("measure") => measure(&rest[1..]),
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn measure(rest: &[String]) -> ExitCode {
    let path = match rest.first() {
        Some(p) => p,
        None => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("read failed: {path}: {e}");
            return ExitCode::from(2);
        }
    };
    match om_bench::run_mem3_measure(&bytes) {
        Ok(out) => {
            print!("{out}");
            ExitCode::SUCCESS
        }
        Err(refuse) => {
            eprintln!("refused: {refuse}");
            ExitCode::from(1)
        }
    }
}
