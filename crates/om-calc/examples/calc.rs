//! The calculator from a shell, as `calc.py` is used:
//!
//!     calc BOOK.jsonl run LINES.json | show [ID...] | open
//!
//! Provenance: written in this repository (packet CALC-1, 2026-12-25), to
//! compare with `crates/om-ple/bench/calc.py` (PR 230) on the same input.

use om_calc::{call, Action, Entry};
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(path), Some(action)) = (args.first(), args.get(1)) else {
        eprintln!("usage: calc BOOK.jsonl run LINES.json | show [ID...] | open");
        return ExitCode::from(2);
    };
    let book = std::fs::read_to_string(path).unwrap_or_default();
    let (action, entries, names) = match action.as_str() {
        "run" => {
            let Some(lines) = args.get(2) else {
                eprintln!("run needs LINES.json");
                return ExitCode::from(2);
            };
            let bytes = std::fs::read(lines).expect("LINES.json is readable");
            let node = om_json::parse(&bytes).expect("LINES.json is JSON");
            let entries: Result<Vec<Entry>, _> = node
                .as_array()
                .expect("LINES.json is a list")
                .iter()
                .map(|n| Entry::from_json(n, &bytes))
                .collect();
            match entries {
                Ok(e) => (Action::Run, e, Vec::new()),
                Err(why) => {
                    eprintln!("refused: {why}");
                    return ExitCode::FAILURE;
                }
            }
        }
        "show" => (Action::Show, Vec::new(), args[2..].to_vec()),
        "open" => (Action::Open, Vec::new(), Vec::new()),
        other => {
            eprintln!("no action {other}");
            return ExitCode::from(2);
        }
    };
    match call(&book, action, &entries, &names) {
        Ok((text, report)) => {
            std::fs::write(path, text).expect("the book is writable");
            print!("{report}");
            if report.contains("refused: ")
                || (action == Action::Open && !report.contains(" 0 may not"))
            {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(why) => {
            eprintln!("refused: {why}");
            ExitCode::FAILURE
        }
    }
}
