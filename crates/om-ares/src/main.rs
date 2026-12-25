//! `om-ares`: the app edge's command (packets EDGE-2 and EDGE-3, ONE_MIND.md
//! §3.4.2.1).
//!
//! ```text
//! om-ares events fill RUN    writes RUN/edge/events.log from the closed run's record,
//!                            or checks what it holds and appends what is missing
//! om-ares events check RUN   reads both and changes nothing
//! om-ares runs add --root ROOT --principals FILE --as NAME FOLDER
//!                            adds the closed run in ROOT/runs/FOLDER to ROOT/edge.log
//! om-ares serve --listen ADDR --root ROOT --principals FILE --auth-log FILE
//!               [--allow-host NAME]... [--facts FILE] [--plans DIR --om-loop PROGRAM]
//!               [--app DIR]
//!                            shows the runs of ROOT, replays them, and starts runs of the plans
//!                            in DIR with PROGRAM, until SIGTERM or ctrl-c; --app serves the page
//!                            scripts/checks/ares_app.py made in its DIR
//! ```
//!
//! `RUN` is an `om-loop` run folder or an `om-loop dispatch --coord` folder.
//! `ADDR` must be loopback: this listener speaks clear text, and there is no
//! flag that says otherwise. The principals file is `om-server auth-issue`'s,
//! and `om-server auth-verify` reads the log. Exit 0: done. Exit 1: it could
//! not be, and the reason is on standard error. Exit 2: the command was not
//! understood.
//!
//! Provenance: written in this repository (packet EDGE-3, 2026-12-25). No
//! source file is carried.

use std::ffi::OsString;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use om_ares::app::App;
use om_ares::plans::Library;
use om_ares::record::{check, fill, EVENTS_LOG};
use om_ares::root;
use om_ares::serve::{serve, Config, Edge};
use om_ares::view::Digest;
use om_gate::origin::HostPolicy;
use om_gate::Principals;

const USAGE: &str = "usage: om-ares events fill RUN | om-ares events check RUN\n\
       om-ares runs add --root ROOT --principals FILE --as NAME FOLDER\n\
       om-ares serve --listen ADDR --root ROOT --principals FILE --auth-log FILE\n\
                     [--allow-host NAME]... [--facts FILE] [--plans DIR --om-loop PROGRAM]\n\
                     [--app DIR]";

/// Why a command ended without doing what it was asked.
enum Stop {
    /// It was not understood: exit 2.
    Usage(String),
    /// Exit 1.
    Failed(String),
}

impl From<String> for Stop {
    fn from(why: String) -> Stop {
        Stop::Failed(why)
    }
}

/// The values of the flags `known` names, in its order, and what is no flag.
/// A flag is given once; one that is not known is refused, and only its name
/// is said, since a value put after `=` may be a secret.
fn flags<const N: usize>(
    args: &[OsString],
    known: [&str; N],
) -> Result<([Vec<OsString>; N], Vec<OsString>), Stop> {
    let mut values = [const { Vec::new() }; N];
    let mut rest = Vec::new();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let text = arg.to_string_lossy();
        if !text.starts_with('-') {
            rest.push(arg.clone());
            continue;
        }
        let name = text.split('=').next().unwrap_or_default();
        let Some(i) = known.iter().position(|k| *k == text) else {
            return Err(Stop::Usage(format!("no flag {name} here")));
        };
        let value = args.next();
        values[i].push(
            value
                .ok_or(Stop::Usage(format!("{name} needs a value")))?
                .clone(),
        );
    }
    Ok((values, rest))
}

fn once(name: &str, mut given: Vec<OsString>) -> Result<Option<OsString>, Stop> {
    match given.len() {
        0 | 1 => Ok(given.pop()),
        _ => Err(Stop::Usage(format!("{name} was given twice"))),
    }
}

fn need(name: &str, given: Vec<OsString>) -> Result<OsString, Stop> {
    once(name, given)?.ok_or_else(|| Stop::Usage(format!("{name} is missing")))
}

fn word(name: &str, v: OsString) -> Result<String, Stop> {
    v.into_string()
        .map_err(|_| Stop::Usage(format!("{name} is not UTF-8")))
}

fn events(args: &[OsString]) -> Result<String, Stop> {
    match args {
        [what, run] if what == "fill" => {
            let f = fill(Path::new(run))?;
            Ok(format!(
                "{} events held, {} added, end {}",
                f.held, f.added, f.end
            ))
        }
        [what, run] if what == "check" => {
            let c = check(Path::new(run))?;
            match c.log.end {
                Some(end) => Ok(format!("{} events, each the record's, end {end}", c.shown)),
                None => Err(Stop::Failed(format!(
                    "{EVENTS_LOG} is not finished: it shows {} events of the run and {} are \
                     missing (torn bytes: {})",
                    c.shown, c.missing, c.log.torn
                ))),
            }
        }
        _ => Err(Stop::Usage("events takes fill RUN or check RUN".into())),
    }
}

fn runs(args: &[OsString]) -> Result<String, Stop> {
    let Some((what, args)) = args.split_first() else {
        return Err(Stop::Usage("runs takes add".into()));
    };
    if what != "add" {
        return Err(Stop::Usage("runs takes add".into()));
    }
    let ([dir, principals, who], rest) = flags(args, ["--root", "--principals", "--as"])?;
    let [folder] = &rest[..] else {
        return Err(Stop::Usage("runs add takes one FOLDER".into()));
    };
    let folder = word("FOLDER", folder.clone())?;
    let who = word("--as", need("--as", who)?)?;
    let dir = PathBuf::from(need("--root", dir)?);
    let principals = Principals::read(Path::new(&need("--principals", principals)?))
        .map_err(|e| e.to_string())?;
    let (added, torn) = root::add(&dir, &principals, &who, &folder)?;
    if torn > 0 {
        eprintln!("om-ares: {torn} bytes of an unfinished entry were cut from the edge log");
    }
    Ok(format!(
        "run {} added as entry {} by {} (named, not proven), head {}",
        Digest(added.run.0),
        added.seq,
        added.name,
        added.head
    ))
}

fn served(args: &[OsString]) -> Result<String, Stop> {
    let ([listen, dir, principals, log, hosts, facts, plans, program, app], rest) = flags(
        args,
        [
            "--listen",
            "--root",
            "--principals",
            "--auth-log",
            "--allow-host",
            "--facts",
            "--plans",
            "--om-loop",
            "--app",
        ],
    )?;
    if !rest.is_empty() {
        return Err(Stop::Usage("serve takes flags alone".into()));
    }
    let listen: SocketAddr = word("--listen", need("--listen", listen)?)?
        .parse()
        .map_err(|_| Stop::Usage("--listen takes an address and a port".into()))?;
    if !listen.ip().is_loopback() {
        return Err(Stop::Failed(format!(
            "--listen {listen}: not a loopback address. This listener speaks clear text and has \
             no flag that opens it to a network; put a proxy that speaks TLS in front of it"
        )));
    }
    let root = PathBuf::from(need("--root", dir)?);
    let principals = PathBuf::from(need("--principals", principals)?);
    let log = PathBuf::from(need("--auth-log", log)?);
    let facts = once("--facts", facts)?.map(PathBuf::from);
    let app = once("--app", app)?.map(PathBuf::from);
    let library = match (once("--plans", plans)?, once("--om-loop", program)?) {
        (None, None) => None,
        (Some(dir), Some(program)) => Some((PathBuf::from(dir), PathBuf::from(program))),
        _ => return Err(Stop::Usage("--plans and --om-loop go together".into())),
    };
    let mut allowed = HostPolicy::local();
    for host in hosts {
        allowed
            .allow(&word("--allow-host", host)?)
            .map_err(|e| Stop::Usage(format!("--allow-host: {e}")))?;
    }
    // Tokens pass through this process's memory.
    if !om_private::hide_from_other_processes()? {
        eprintln!("om-ares: this system has no way to hide a process's memory from its account");
    }
    let mut keep: Vec<&Path> = vec![&root, &principals, &log];
    keep.extend(app.as_deref());
    let library = library
        .map(|(dir, program)| Library::open(&dir, &program, &keep))
        .transpose()?;
    // After the plans, which no run may use to change it.
    let app = app.map(|dir| App::read(&dir)).transpose()?;
    let principals = Principals::read(&principals).map_err(|e| e.to_string())?;
    // Taken first: an address in use is a start refused, and leaves no log.
    let listener = std::net::TcpListener::bind(listen)
        .and_then(|l| l.set_nonblocking(true).map(|()| l))
        .map_err(|e| format!("--listen {listen}: {e}"))?;
    let (edge, said) = Edge::open(Config {
        root,
        principals,
        log,
        hosts: allowed,
        facts,
        library,
        app,
    })?;
    said.iter().for_each(|line| eprintln!("om-ares: {line}"));
    let edge = Arc::new(edge);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| format!("cannot start the runtime: {e}"))?;
    let ended = runtime.block_on(listen_until_told(listener, edge.clone()));
    // A replay whose caller is gone does not hold up the end: it is not
    // written down, and part of an entry is cut at the next opening.
    runtime.shutdown_background();
    // The runs it started end with it, each written down.
    edge.end_runs();
    // Whatever ended it, the log gets its head.
    let (decisions, head) = edge.gate().finish().map_err(|e| e.to_string())?;
    ended?;
    Ok(format!(
        "stopped; {decisions} decisions, {} not recorded, head {head}",
        edge.gate().unrecorded()
    ))
}

async fn listen_until_told(listener: std::net::TcpListener, edge: Arc<Edge>) -> Result<(), String> {
    use tokio::signal::unix::{signal, SignalKind};
    let cannot = |e| format!("cannot wait for a stop signal: {e}");
    // Taken before anything is said: a stop that comes at once is a stop.
    let mut term = signal(SignalKind::terminate()).map_err(cannot)?;
    let mut int = signal(SignalKind::interrupt()).map_err(cannot)?;
    let listener =
        tokio::net::TcpListener::from_std(listener).map_err(|e| format!("cannot listen: {e}"))?;
    let at = listener.local_addr().map_err(|e| e.to_string())?;
    eprintln!(
        "om-ares: listening on http://{at} (clear text, loopback), {} runs, {} plans, {}, policy \
         {:.16}, log -> {}",
        edge.runs(),
        edge.plans(),
        match edge.app() {
            Some(digest) => format!("page {digest}"),
            None => "no page".into(),
        },
        edge.gate().policy_digest().to_string(),
        edge.gate().path().display()
    );
    let told = async {
        tokio::select! {
            _ = term.recv() => {}
            _ = int.recv() => {}
        }
    };
    serve(listener, edge, told).await
}

fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let said = match args.split_first() {
        Some((what, rest)) if what == "events" => events(rest),
        Some((what, rest)) if what == "runs" => runs(rest),
        Some((what, rest)) if what == "serve" => served(rest),
        _ => Err(Stop::Usage("events, runs or serve".into())),
    };
    match said {
        Ok(line) => {
            println!("om-ares: {line}");
            ExitCode::SUCCESS
        }
        Err(Stop::Failed(why)) => {
            eprintln!("om-ares: {why}");
            ExitCode::FAILURE
        }
        Err(Stop::Usage(why)) => {
            eprintln!("om-ares: {why}\n{USAGE}");
            ExitCode::from(2)
        }
    }
}
