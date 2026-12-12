//! `om-server`: the listener binary.
//!
//! No engine is linked yet (hole `H-ENGINE-01`), so generation requests
//! answer 501 and name the hole. The transport, limits and shutdown path are
//! real.

use om_server::{serve, EngineHandle, ServerConfig};
use std::net::SocketAddr;
use std::process::ExitCode;
use tokio::net::TcpListener;

const USAGE: &str = "usage: om-server [--listen ADDR:PORT]   (default 127.0.0.1:4800)";

fn parse_args() -> Result<Option<SocketAddr>, String> {
    let mut listen: SocketAddr = "127.0.0.1:4800".parse().expect("default address parses");
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--listen" => {
                let v = args.next().ok_or("--listen needs ADDR:PORT")?;
                listen = v.parse().map_err(|e| format!("--listen {v}: {e}"))?;
            }
            "--help" | "-h" => return Ok(None),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(Some(listen))
}

#[tokio::main]
async fn main() -> ExitCode {
    let listen = match parse_args() {
        Ok(Some(a)) => a,
        Ok(None) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("om-server: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let listener = match TcpListener::bind(listen).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("om-server: cannot listen on {listen}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let engine = EngineHandle::unlinked();
    eprintln!(
        "om-server: listening on {listen} (HTTP/1.1 and h2c); engine not linked (hole H-ENGINE-01)"
    );
    let shutdown = async {
        // Stop on ctrl-c or on SIGTERM (what a process manager sends).
        #[cfg(unix)]
        {
            use tokio::signal::unix::{signal, SignalKind};
            match signal(SignalKind::terminate()) {
                Ok(mut term) => {
                    tokio::select! {
                        r = tokio::signal::ctrl_c() => {
                            if let Err(e) = r {
                                eprintln!("om-server: cannot wait for ctrl-c: {e}; waiting for SIGTERM only");
                                term.recv().await;
                            }
                        }
                        _ = term.recv() => {}
                    }
                    return;
                }
                Err(e) => {
                    eprintln!("om-server: cannot install the SIGTERM handler: {e}; ctrl-c only")
                }
            }
        }
        if let Err(e) = tokio::signal::ctrl_c().await {
            eprintln!("om-server: cannot wait for ctrl-c: {e}; running until killed");
            std::future::pending::<()>().await;
        }
    };
    match serve(listener, engine, ServerConfig::default(), shutdown).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("om-server: {e}");
            ExitCode::FAILURE
        }
    }
}
