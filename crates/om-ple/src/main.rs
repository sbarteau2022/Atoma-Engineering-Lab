//! `om-ple`: serves tasks on `0.0.0.0:$PORT` until it is stopped.
//!
//! Provenance: written in this repository (packet PLE-1, 2026-12-22). No
//! source file is carried.
//!
//! Everything it needs is in the environment the evaluator sets (`PORT`,
//! `MODEL_NAME`, `MODEL_BASE_URL`, `MODEL_API_KEY`, the proxy variables) and
//! the optional `OM_PLE_*` settings ([`om_ple::model::Settings`]). The key is
//! never printed. `OM_PLE_RECORDS` names a folder to keep each task's record
//! in (plan, log and store of every run, which hold the task's text);
//! without it a record is removed when its task ends. `om-ple replay RECORD`
//! replays one that was kept. `om-ple library PASSAGES FOLDER` makes the
//! engineering library ([`om_ple::library`]) when the entry is installed.
//!
//! The server listens on every interface, as the kit's container is reached,
//! and asks no password. On a developer's machine everyone who can reach the
//! port can give it a task, and the task spends the developer's key: keep the
//! port from the network there. A web page cannot connect (its handshake
//! names an `Origin`, [`om_ple::session::Session::serve`]), and at most
//! [`om_ple::MOST_OPEN`] connections are open at once.
//!
//! On Linux the server first makes itself one whose memory and environment,
//! where the key is, no other program of its account can read (root still
//! can).

use om_ple::egress::Proxies;
use om_ple::model::Settings;
use om_ple::Server;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn start() -> Result<(Server, TcpListener), String> {
    // Before the key is used: the document readers run as this account, and
    // a file may take one over.
    om_private::hide_from_other_processes()?;
    let env = |key: &str| std::env::var(key).ok();
    let port: u16 = env("PORT")
        .and_then(|p| p.trim().parse().ok())
        .ok_or("PORT is not a port number")?;
    // Where install.sh puts the document readers, unless the settings say.
    let installed = |key: &str| {
        let path = match key {
            "OM_PLE_PYTHON" => "/opt/harness/venv/bin/python",
            "OM_PLE_READERS" => "/opt/harness/readers",
            "OM_PLE_LIBRARY" => "/opt/harness/library",
            _ => return None,
        };
        std::path::Path::new(path)
            .exists()
            .then(|| path.to_string())
    };
    let settings = Settings::read(|key| env(key).or_else(|| installed(key)))?;
    let kept = env("OM_PLE_RECORDS").filter(|v| !v.trim().is_empty());
    let server = Server {
        settings,
        key: env("MODEL_API_KEY").unwrap_or_default().trim().to_string(),
        proxies: Proxies::from_env(),
        keep: kept.is_some(),
        records: kept.map_or_else(|| std::env::temp_dir().join("om-ple"), PathBuf::from),
    };
    let listener = TcpListener::bind(("0.0.0.0", port))
        .map_err(|e| format!("cannot listen on {port}: {e}"))?;
    Ok((server, listener))
}

/// `om-ple replay RECORD [FOLDER]`: the record's decisions made again and its
/// receipts compiled again ([`om_ple::receipts::replay`]).
fn replay(args: &[String]) -> ExitCode {
    let (record, folder) = match args {
        [record] => (record, None),
        [record, folder] => (record, Some(Path::new(folder))),
        _ => {
            eprintln!("usage: om-ple replay RECORD [FOLDER OF THE FILES HANDED IN]");
            return ExitCode::from(2);
        }
    };
    let (said, code) = match om_ple::receipts::replay(Path::new(record), folder) {
        Ok(said) => (said, ExitCode::SUCCESS),
        Err(said) => (said, ExitCode::FAILURE),
    };
    for line in said {
        println!("{line}");
    }
    code
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.split_first() {
        Some((word, rest)) if word == "replay" => return replay(rest),
        #[cfg(feature = "library")]
        Some((word, [passages, folder])) if word == "library" => {
            return match om_ple::library::make(Path::new(passages), Path::new(folder)) {
                Ok(n) => {
                    println!("om-ple: a library of {n} passages in {folder}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("om-ple: {e}");
                    ExitCode::FAILURE
                }
            };
        }
        Some((word, _)) => {
            eprintln!("om-ple: {word:?} is not known; it takes `replay`, or nothing to serve");
            return ExitCode::from(2);
        }
        None => {}
    }
    match start() {
        Ok((server, listener)) => {
            eprintln!(
                "om-ple: serving {} (window={}, max_output={}, images={}, subagents={}, readers={}, library={})",
                server.settings.model,
                server.settings.window,
                server.settings.max_output,
                server.settings.images,
                server.settings.subagents,
                server.settings.readers.is_some(),
                server.settings.library.is_some()
            );
            server.serve(&listener);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("om-ple: {e}");
            ExitCode::FAILURE
        }
    }
}
