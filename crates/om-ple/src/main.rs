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
//! without it a record is removed when its task ends.

use om_ple::egress::Proxies;
use om_ple::model::Settings;
use om_ple::Server;
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::ExitCode;

fn start() -> Result<(Server, TcpListener), String> {
    let env = |key: &str| std::env::var(key).ok();
    let port: u16 = env("PORT")
        .and_then(|p| p.trim().parse().ok())
        .ok_or("PORT is not a port number")?;
    // Where install.sh puts the document readers, unless the settings say.
    let installed = |key: &str| {
        let path = match key {
            "OM_PLE_PYTHON" => "/opt/harness/venv/bin/python",
            "OM_PLE_READERS" => "/opt/harness/readers",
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

fn main() -> ExitCode {
    match start() {
        Ok((server, listener)) => {
            eprintln!(
                "om-ple: serving {} (window={}, max_output={}, images={}, subagents={}, readers={})",
                server.settings.model,
                server.settings.window,
                server.settings.max_output,
                server.settings.images,
                server.settings.subagents,
                server.settings.readers.is_some()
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
