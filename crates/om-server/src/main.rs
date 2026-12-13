//! `om-server`: the listener binary.
//!
//! At start it identifies the machine (the native hardware probe) and lets
//! AtomaIntelligence size the edge runtime from that record (ONE_MIND.md
//! §3.4.4). `om-server intel` prints the record and everything resolved from
//! it. No engine is linked yet (hole `H-ENGINE-01`), so generation requests
//! answer 501 and name the hole. The transport, limits and shutdown path are
//! real.

use om_intel::{thread_plan, Evidence, Purpose, RuleId, ENGINE_COMPLETION};
use om_server::{intel, serve, EngineHandle, ServerConfig, TextEdge};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use tokio::net::TcpListener;

const USAGE: &str =
    "usage: om-server [--listen ADDR:PORT] [--edge-threads auto|N] [--tokenizer-dir DIR]
       om-server intel [--model DIR [--purpose verify|serve] [--context TOKENS]
                       [--device-budget BYTES] [--working-reserve BYTES]
                       [--max-running N] [--hash-weights]]
  --listen        address to serve on (default 127.0.0.1:4800)
  --edge-threads  worker threads of the HTTP edge; auto (default) takes the
                  value AtomaIntelligence resolves for this machine (rule AI-T1)
  --tokenizer-dir read tokenizer.json, tokenizer_config.json and
                  chat_template.jinja in DIR, once, at start; without it the
                  text routes answer the hole H-TOKENIZER-01. A file the build
                  does not implement stops the start and is named.
  intel           identify this machine, print what AtomaIntelligence resolves
                  for it and the hole behind everything it cannot resolve yet
  intel --model   read the checkpoint in DIR (config.json and the safetensors
                  headers; no weights are loaded) and print the model as read
                  and the activation resolved for it on this machine. Nothing
                  is assumed: without --purpose and --context the activation
                  is not resolved, and serving needs the two byte figures.
                  BYTES is a whole number, or one followed by MiB or GiB";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EdgeThreads {
    Auto,
    Fixed(u32),
}

#[derive(Debug, PartialEq, Eq)]
enum Command {
    Help,
    /// `intel`, and with `--model` the checkpoint to plan for.
    Intel(Option<intel::ModelRequest>),
    Serve {
        listen: SocketAddr,
        edge_threads: EdgeThreads,
        tokenizer_dir: Option<PathBuf>,
    },
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Command, String> {
    let mut listen: SocketAddr = "127.0.0.1:4800".parse().expect("default address parses");
    let mut edge_threads = EdgeThreads::Auto;
    let mut tokenizer_dir = None;
    let mut args = args.into_iter().peekable();
    if args.peek().map(String::as_str) == Some("intel") {
        args.next();
        return parse_intel(args).map(Command::Intel);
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
            "--tokenizer-dir" => {
                let v = args.next().ok_or("--tokenizer-dir needs a directory")?;
                tokenizer_dir = Some(PathBuf::from(v));
            }
            "--help" | "-h" => return Ok(Command::Help),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(Command::Serve {
        listen,
        edge_threads,
        tokenizer_dir,
    })
}

/// A byte count: a whole number, or one followed by `MiB` or `GiB`.
fn parse_bytes(flag: &str, v: &str) -> Result<u64, String> {
    let (digits, unit) = match v {
        v if v.ends_with("GiB") => (&v[..v.len() - 3], 1u64 << 30),
        v if v.ends_with("MiB") => (&v[..v.len() - 3], 1u64 << 20),
        v => (v, 1),
    };
    digits
        .parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(unit))
        .ok_or_else(|| format!("{flag} {v}: need a whole number of bytes, or one with MiB or GiB"))
}

/// The arguments after `intel`. None at all is the machine report. Anything
/// else needs `--model`, and no flag has a default.
fn parse_intel(
    mut args: impl Iterator<Item = String>,
) -> Result<Option<intel::ModelRequest>, String> {
    let mut dir: Option<PathBuf> = None;
    let mut purpose = None;
    let mut context_tokens = None;
    let mut device_budget_bytes = None;
    let mut working_reserve_bytes = None;
    let mut max_running = None;
    let mut hash_weights = false;
    let mut any = false;
    while let Some(a) = args.next() {
        any = true;
        let mut value = |what: &str| args.next().ok_or(format!("{a} needs {what}"));
        match a.as_str() {
            "--model" => dir = Some(PathBuf::from(value("a checkpoint directory")?)),
            "--purpose" => {
                purpose = Some(match value("verify or serve")?.as_str() {
                    "verify" => Purpose::Verify,
                    "serve" => Purpose::Serve,
                    v => return Err(format!("--purpose {v}: need verify or serve")),
                })
            }
            "--context" => {
                let v = value("a token count")?;
                context_tokens = Some(match v.parse::<u32>() {
                    Ok(n) if n >= 1 => n,
                    _ => return Err(format!("--context {v}: need a token count >= 1")),
                });
            }
            "--device-budget" => {
                device_budget_bytes = Some(parse_bytes(&a, &value("a byte count")?)?)
            }
            "--working-reserve" => {
                working_reserve_bytes = Some(parse_bytes(&a, &value("a byte count")?)?)
            }
            "--max-running" => {
                let v = value("a count")?;
                max_running = Some(match v.parse::<u32>() {
                    Ok(n) if n >= 1 => n,
                    _ => return Err(format!("--max-running {v}: need a count >= 1")),
                });
            }
            "--hash-weights" => {
                hash_weights = true;
            }
            other => return Err(format!("intel: unknown argument {other}")),
        }
    }
    match (dir, any) {
        (None, false) => Ok(None),
        (None, true) => {
            Err("intel: these flags describe a run of a model; name it with --model DIR".into())
        }
        (Some(dir), _) => Ok(Some(intel::ModelRequest {
            dir,
            purpose,
            context_tokens,
            device_budget_bytes,
            working_reserve_bytes,
            max_running,
            hash_weights,
        })),
    }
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
    let (listen, edge_threads, tokenizer_dir) = match command {
        Command::Help => unreachable!("handled above"),
        Command::Intel(None) => {
            print!("{}", intel::report(&machine, &accelerator));
            return ExitCode::SUCCESS;
        }
        Command::Intel(Some(request)) => {
            return match intel::model_report(&machine, &request) {
                Ok(text) => {
                    println!("machine {machine}");
                    println!("accelerator {accelerator}\n");
                    print!("{text}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("om-server: {e}");
                    ExitCode::FAILURE
                }
            };
        }
        Command::Serve {
            listen,
            edge_threads,
            tokenizer_dir,
        } => (listen, edge_threads, tokenizer_dir),
    };
    // The tokenizer and the chat template are read before anything listens: a
    // checkpoint this build cannot tokenize stops the start, naming why.
    let text = match tokenizer_dir {
        None => None,
        Some(dir) => match TextEdge::load(&dir) {
            Ok(edge) => {
                eprintln!(
                    "om-server: tokenizer and chat template loaded from {}",
                    dir.display()
                );
                Some(Arc::new(edge))
            }
            Err(e) => {
                eprintln!(
                    "om-server: cannot load the tokenizer from {}: {e}",
                    dir.display()
                );
                return ExitCode::FAILURE;
            }
        },
    };
    let (threads, source) = match edge_threads {
        EdgeThreads::Auto => (
            thread_plan(&machine, ENGINE_COMPLETION).edge_threads,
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
    runtime.block_on(run(listen, machine, accelerator, text))
}

async fn run(
    listen: SocketAddr,
    machine: om_ir::substrate::Substrate,
    accelerator: intel::AcceleratorAnswer,
    text: Option<Arc<TextEdge>>,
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
        text,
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
                edge_threads: EdgeThreads::Auto,
                tokenizer_dir: None
            })
        );
        assert_eq!(
            parse(&["--edge-threads", "3", "--listen", "0.0.0.0:9000"]),
            Ok(Command::Serve {
                listen: "0.0.0.0:9000".parse().unwrap(),
                edge_threads: EdgeThreads::Fixed(3),
                tokenizer_dir: None
            })
        );
        assert_eq!(
            parse(&["--tokenizer-dir", "/m/q"]),
            Ok(Command::Serve {
                listen: default,
                edge_threads: EdgeThreads::Auto,
                tokenizer_dir: Some("/m/q".into())
            })
        );
        assert_eq!(
            parse(&["--tokenizer-dir"]),
            Err("--tokenizer-dir needs a directory".into())
        );
        assert_eq!(parse(&["intel"]), Ok(Command::Intel(None)));
        assert_eq!(parse(&["--help"]), Ok(Command::Help));
        assert_eq!(
            parse(&["--edge-threads", "0"]),
            Err("--edge-threads 0: need auto or a count >= 1".into())
        );
        assert_eq!(
            parse(&["intel", "now"]),
            Err("intel: unknown argument now".into())
        );
        assert_eq!(parse(&["--fast"]), Err("unknown argument --fast".into()));
    }

    #[test]
    fn intel_with_a_model_takes_what_is_stated_and_assumes_nothing() {
        assert_eq!(
            parse(&["intel", "--model", "/m/q"]),
            Ok(Command::Intel(Some(intel::ModelRequest {
                dir: "/m/q".into(),
                purpose: None,
                context_tokens: None,
                device_budget_bytes: None,
                working_reserve_bytes: None,
                max_running: None,
                hash_weights: false,
            })))
        );
        assert_eq!(
            parse(&[
                "intel",
                "--purpose",
                "serve",
                "--context",
                "8192",
                "--device-budget",
                "5GiB",
                "--working-reserve",
                "512MiB",
                "--max-running",
                "2",
                "--model",
                "/m/q",
            ]),
            Ok(Command::Intel(Some(intel::ModelRequest {
                dir: "/m/q".into(),
                purpose: Some(Purpose::Serve),
                context_tokens: Some(8192),
                device_budget_bytes: Some(5 << 30),
                working_reserve_bytes: Some(512 << 20),
                max_running: Some(2),
                hash_weights: false,
            })))
        );
        assert_eq!(
            parse(&["intel", "--model", "/m/q", "--hash-weights"]).map(|c| match c {
                Command::Intel(Some(r)) => r.hash_weights,
                _ => false,
            }),
            Ok(true)
        );
        assert_eq!(
            parse(&["intel", "--model", "/m/q", "--device-budget", "1000"]).map(|c| match c {
                Command::Intel(Some(r)) => r.device_budget_bytes,
                _ => None,
            }),
            Ok(Some(1000))
        );
        for (args, message) in [
            (
                &["intel", "--context", "4096"][..],
                "intel: these flags describe a run of a model; name it with --model DIR",
            ),
            (&["intel", "--model"][..], "--model needs a checkpoint directory"),
            (
                &["intel", "--model", "/m", "--purpose", "bench"][..],
                "--purpose bench: need verify or serve",
            ),
            (
                &["intel", "--model", "/m", "--context", "0"][..],
                "--context 0: need a token count >= 1",
            ),
            (
                &["intel", "--model", "/m", "--device-budget", "5GB"][..],
                "--device-budget 5GB: need a whole number of bytes, or one with MiB or GiB",
            ),
            (
                &["intel", "--model", "/m", "--working-reserve", "99999999999999GiB"][..],
                "--working-reserve 99999999999999GiB: need a whole number of bytes, or one with MiB or GiB",
            ),
            (
                &["intel", "--model", "/m", "--max-running", "0"][..],
                "--max-running 0: need a count >= 1",
            ),
        ] {
            assert_eq!(parse(args), Err(message.to_string()), "{args:?}");
        }
    }
}
