//! `om-server`: the listener binary.
//!
//! At start it identifies the machine (the native hardware probe) and lets
//! AtomaIntelligence size the edge runtime from that record (ONE_MIND.md
//! §3.4.4). `om-server intel` prints the record and everything resolved from
//! it. No engine is linked yet (hole `H-ENGINE-01`), so generation requests
//! answer 501 and name the hole. The transport, limits and shutdown path are
//! real.

use om_intel::{thread_plan, Evidence, RuleId};
use om_server::{intel, serve, EngineHandle, ServerConfig};
use std::net::SocketAddr;
use std::process::ExitCode;
use tokio::net::TcpListener;

const USAGE: &str = "usage: om-server [--listen ADDR:PORT] [--edge-threads auto|N]
       om-server intel
  --listen        address to serve on (default 127.0.0.1:4800)
  --edge-threads  worker threads of the HTTP edge; auto (default) takes the
                  value AtomaIntelligence resolves for this machine (rule AI-T1)
  intel           identify this machine, print what AtomaIntelligence resolves
                  for it and the hole behind everything it cannot resolve yet";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EdgeThreads {
    Auto,
    Fixed(u32),
}

#[derive(Debug, PartialEq, Eq)]
enum Command {
    Help,
    Intel,
    Serve {
        listen: SocketAddr,
        edge_threads: EdgeThreads,
    },
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Command, String> {
    let mut listen: SocketAddr = "127.0.0.1:4800".parse().expect("default address parses");
    let mut edge_threads = EdgeThreads::Auto;
    let mut args = args.into_iter().peekable();
    if args.peek().map(String::as_str) == Some("intel") {
        args.next();
        return match args.next() {
            None => Ok(Command::Intel),
            Some(extra) => Err(format!("intel takes no argument, got {extra}")),
        };
    }
    while let Some(a) = args.next() {
        match a.as_str() {
            "--listen" => {
                let v = args.next().ok_or("--listen needs ADDR:PORT")?;
                listen = v.parse().map_err(|e| format!("--listen {v}: {e}"))?;
            }
            "--edge-threads" => {
                let v = args.next().ok_or("--edge-threads needs auto or a count")?;
                edge_threads = match v.as_str() {
                    "auto" => EdgeThreads::Auto,
                    n => match n.parse::<u32>() {
                        Ok(n) if n >= 1 => EdgeThreads::Fixed(n),
                        _ => return Err(format!("--edge-threads {v}: need auto or a count >= 1")),
                    },
                };
            }
            "--help" | "-h" => return Ok(Command::Help),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(Command::Serve {
        listen,
        edge_threads,
    })
}

fn main() -> ExitCode {
    let command = match parse_args(std::env::args().skip(1)) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("om-server: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if command == Command::Help {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    // Everything past this point runs on an identified machine or not at all.
    let machine = match om_engine_sys::describe() {
        Ok(m) => m,
        Err(e) => {
            eprintln!("om-server: cannot identify this machine: {e}");
            return ExitCode::FAILURE;
        }
    };
    // The accelerator is the other half of the record. A platform with no
    // probe answers with a hole, which is reported and does not stop the
    // edge: nothing here runs on the device yet.
    let accelerator = intel::AcceleratorAnswer::from(om_engine_sys::describe_accelerator());
    let (listen, edge_threads) = match command {
        Command::Help => unreachable!("handled above"),
        Command::Intel => {
            print!("{}", intel::report(&machine, &accelerator));
            return ExitCode::SUCCESS;
        }
        Command::Serve {
            listen,
            edge_threads,
        } => (listen, edge_threads),
    };
    let (threads, source) = match edge_threads {
        EdgeThreads::Auto => (
            thread_plan(&machine).edge_threads,
            format!("{} {}", RuleId::T1, Evidence::Designed.name()),
        ),
        EdgeThreads::Fixed(n) => (n, "--edge-threads".to_string()),
    };
    eprintln!("om-server: machine {machine}");
    eprintln!("om-server: accelerator {accelerator}");
    eprintln!("om-server: edge_threads={threads} [{source}]");
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(threads as usize)
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("om-server: cannot start the edge runtime (edge_threads={threads}): {e}");
            return ExitCode::FAILURE;
        }
    };
    runtime.block_on(run(listen, machine, accelerator))
}

async fn run(
    listen: SocketAddr,
    machine: om_ir::substrate::Substrate,
    accelerator: intel::AcceleratorAnswer,
) -> ExitCode {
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
    let cfg = ServerConfig {
        machine: Some(machine),
        accelerator: Some(accelerator),
        ..ServerConfig::default()
    };
    match serve(listener, engine, cfg, shutdown).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("om-server: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Command, String> {
        parse_args(args.iter().map(|s| s.to_string()))
    }

    #[test]
    fn arguments_parse_and_bad_ones_say_what_is_wrong() {
        let default: SocketAddr = "127.0.0.1:4800".parse().unwrap();
        assert_eq!(
            parse(&[]),
            Ok(Command::Serve {
                listen: default,
                edge_threads: EdgeThreads::Auto
            })
        );
        assert_eq!(
            parse(&["--edge-threads", "3", "--listen", "0.0.0.0:9000"]),
            Ok(Command::Serve {
                listen: "0.0.0.0:9000".parse().unwrap(),
                edge_threads: EdgeThreads::Fixed(3)
            })
        );
        assert_eq!(parse(&["intel"]), Ok(Command::Intel));
        assert_eq!(parse(&["--help"]), Ok(Command::Help));
        assert_eq!(
            parse(&["--edge-threads", "0"]),
            Err("--edge-threads 0: need auto or a count >= 1".into())
        );
        assert_eq!(
            parse(&["intel", "now"]),
            Err("intel takes no argument, got now".into())
        );
        assert_eq!(parse(&["--fast"]), Err("unknown argument --fast".into()));
    }
}
