//! The `index` subcommand of `om-loop` (the argument handling and the
//! output; `om-loop`'s `main` only hands the arguments over).
//!
//! Provenance: written in this repository (packet OBS-1, 2026-12-18). No
//! source file is carried.
//!
//! ```text
//! om-loop index DB RUNDIR...            verify each run folder's chain, then
//!                                       write its rows into DB (created if
//!                                       there is none)
//! om-loop index --verify DB RUNDIR...   prove DB holds exactly the rows of
//!                                       those run folders
//! ```
//!
//! Exit status 0 on success, 1 on a refusal (the error is printed to
//! standard error), 2 on a malformed command line. With several folders every
//! chain is verified before the file is touched. No run folder is written to.

use crate::index::{index_all, verify};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "usage: om-loop index [--verify] DB RUNDIR...";

/// Runs `om-loop index` on the arguments after the word `index`.
pub fn index(args: &[String]) -> ExitCode {
    let (verifying, rest) = match args.split_first() {
        Some((first, rest)) if first == "--verify" => (true, rest),
        _ => (false, args),
    };
    if let Some(flag) = rest.iter().find(|a| a.starts_with("--")) {
        eprintln!("om-loop index: unknown option {flag}");
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    let Some((db, folders)) = rest.split_first() else {
        eprintln!("om-loop index: a database file is required");
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    if folders.is_empty() {
        eprintln!("om-loop index: at least one run folder is required");
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    let db = PathBuf::from(db);
    let folders: Vec<PathBuf> = folders.iter().map(PathBuf::from).collect();
    let folders: Vec<&Path> = folders.iter().map(PathBuf::as_path).collect();
    if verifying {
        match verify(&db, &folders) {
            Ok(done) => {
                println!(
                    "verified: {} holds exactly the rows of {} run(s) ({} rows)",
                    db.display(),
                    done.runs,
                    done.rows
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("om-loop index: {e}");
                ExitCode::from(1)
            }
        }
    } else {
        match index_all(&folders, &db) {
            Ok(done) => {
                for (folder, one) in folders.iter().zip(done) {
                    let what = if one.written {
                        "indexed"
                    } else {
                        "already indexed"
                    };
                    println!(
                        "{what}: {} run={} rows={}",
                        folder.display(),
                        one.run_id,
                        one.rows
                    );
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("om-loop index: {e}");
                ExitCode::from(1)
            }
        }
    }
}
