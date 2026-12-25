//! `om-ares`: the app edge's command (packet EDGE-3, ONE_MIND.md §3.4.2.1).
//!
//! ```text
//! om-ares events fill RUN    writes RUN/edge/events.log from the closed run's record,
//!                            or checks what it holds and appends what is missing
//! om-ares events check RUN   reads both and changes nothing
//! ```
//!
//! `RUN` is an `om-loop` run folder or an `om-loop dispatch --coord` folder.
//! Exit 0: every event is the record's and the log has its end. Exit 1: it is
//! not, or the run could not be read; the reason is on standard error. Exit
//! 2: the command was not understood. The listener (EDGE-2) is not built.
//!
//! Provenance: written in this repository (packet EDGE-3, 2026-12-25). No
//! source file is carried.

use std::path::Path;
use std::process::ExitCode;

use om_ares::record::{check, fill, EVENTS_LOG};

fn main() -> ExitCode {
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    let words: Vec<Option<&str>> = args.iter().map(|a| a.to_str()).collect();
    let said = match words.as_slice() {
        [Some("events"), Some("fill"), _] => fill(Path::new(&args[2]))
            .map(|f| format!("{} events held, {} added, end {}", f.held, f.added, f.end)),
        [Some("events"), Some("check"), _] => {
            check(Path::new(&args[2])).and_then(|c| match c.log.end {
                Some(end) => Ok(format!(
                    "{} events, each the record's, end {}",
                    c.shown, end
                )),
                None => Err(format!(
                    "{EVENTS_LOG} is not finished: it shows {} events of the run and {} are \
                     missing (torn bytes: {})",
                    c.shown, c.missing, c.log.torn
                )),
            })
        }
        _ => {
            eprintln!("usage: om-ares events fill RUN | om-ares events check RUN");
            return ExitCode::from(2);
        }
    };
    match said {
        Ok(line) => {
            println!("om-ares: {line}");
            ExitCode::SUCCESS
        }
        Err(why) => {
            eprintln!("om-ares: {why}");
            ExitCode::FAILURE
        }
    }
}
