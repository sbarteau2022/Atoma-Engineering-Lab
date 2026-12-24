//! `om-seal`: make, check and read a run seal (packet SEAL; see the crate
//! docs).
//!
//! Provenance: written in this repository (2026-12-24, packet SEAL). No
//! source file is carried.
//!
//! ```text
//! om-seal seal   --loop DIR --server DIR... [--unclosed-server DIR...] --out FILE
//! om-seal verify --seal FILE --loop DIR --server DIR... --require unsigned|signed
//! om-seal steps  --seal FILE --loop DIR --server DIR... --turn N
//! ```
//!
//! `--unclosed-server` names a server run that did not close (packet SYS):
//! it is read to its last whole checkpoint. Servers are matched to calls by
//! record id, so the order of the two lists does not matter.
//!
//! Exit 0 on success, 1 on a refusal (named on standard error), 2 on usage.

use om_seal::{build, steps, verify, LoopRun, Requirement, Seal, ServerRun};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: om-seal seal --loop DIR --server DIR... [--unclosed-server DIR...] --out FILE\n       om-seal verify --seal FILE --loop DIR --server DIR... --require unsigned|signed\n       om-seal steps --seal FILE --loop DIR --server DIR... --turn N";

#[derive(Default)]
struct Args {
    seal: Option<PathBuf>,
    out: Option<PathBuf>,
    loop_dir: Option<PathBuf>,
    servers: Vec<PathBuf>,
    unclosed: Vec<PathBuf>,
    require: Option<Requirement>,
    turn: Option<u32>,
}

fn parse(rest: &[String]) -> Result<Args, String> {
    let mut a = Args::default();
    let mut it = rest.iter();
    while let Some(flag) = it.next() {
        let mut val = || it.next().cloned().ok_or(format!("{flag} needs a value"));
        match flag.as_str() {
            "--seal" => a.seal = Some(val()?.into()),
            "--out" => a.out = Some(val()?.into()),
            "--loop" => a.loop_dir = Some(val()?.into()),
            "--server" => a.servers.push(val()?.into()),
            "--unclosed-server" => a.unclosed.push(val()?.into()),
            "--require" => {
                a.require = Some(match val()?.as_str() {
                    "unsigned" => Requirement::Unsigned,
                    "signed" => Requirement::Signed,
                    v => return Err(format!("--require takes unsigned or signed, not {v}")),
                })
            }
            "--turn" => {
                let v = val()?;
                a.turn = Some(
                    v.parse()
                        .map_err(|_| format!("--turn takes a number, not {v}"))?,
                )
            }
            f => return Err(format!("unknown option {f}")),
        }
    }
    Ok(a)
}

fn run(cmd: &str, a: Args) -> Result<(), String> {
    let loop_dir = a.loop_dir.ok_or("--loop is required")?;
    if a.servers.is_empty() && a.unclosed.is_empty() {
        return Err("at least one --server or --unclosed-server is required".into());
    }
    let e = |x: om_ir::OmError| x.to_string();
    let run = LoopRun::open(&loop_dir).map_err(e)?;
    let servers = a
        .servers
        .iter()
        .map(|d| ServerRun::open(d))
        .chain(a.unclosed.iter().map(|d| ServerRun::open_unclosed(d)))
        .collect::<Result<Vec<_>, _>>()
        .map_err(e)?;
    match cmd {
        "seal" => {
            let out = a.out.ok_or("--out is required")?;
            let body = build(&run, &servers).map_err(e)?;
            let seal = Seal {
                body,
                auth: Vec::new(),
            };
            let digest = seal.body.digest();
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&out)
                .and_then(|mut f| std::io::Write::write_all(&mut f, &seal.encode()))
                .map_err(|x| format!("cannot write {}: {x}", out.display()))?;
            println!(
                "sealed: calls={} served={} records={} body_digest={digest} signatures=0",
                seal.body.calls.len(),
                seal.body.calls.iter().filter(|c| c.at.is_some()).count(),
                seal.body.records.len()
            );
        }
        "verify" => {
            let path = a.seal.ok_or("--seal is required")?;
            let required = a
                .require
                .ok_or("--require is required (unsigned or signed)")?;
            let bytes =
                std::fs::read(&path).map_err(|x| format!("cannot read {}: {x}", path.display()))?;
            let v = verify(&bytes, &run, &servers, required).map_err(e)?;
            println!(
                "verified: calls={} served={} closed={} signatures={} body_digest={}",
                v.calls, v.served, v.closed, v.signatures, v.body_digest
            );
            println!("not done here: recomputing the engine's steps (om-server verify, which needs the model)");
        }
        "steps" => {
            let path = a.seal.ok_or("--seal is required")?;
            let turn = a.turn.ok_or("--turn is required")?;
            let bytes =
                std::fs::read(&path).map_err(|x| format!("cannot read {}: {x}", path.display()))?;
            let seal = Seal::decode(&bytes).map_err(e)?;
            for line in steps(&seal.body, &servers, turn) {
                println!("{line}");
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let Some(cmd) = args
        .get(1)
        .filter(|c| matches!(c.as_str(), "seal" | "verify" | "steps"))
    else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let parsed = match parse(&args[2..]) {
        Ok(a) => a,
        Err(m) => {
            eprintln!("om-seal: {m}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(cmd, parsed) {
        Ok(()) => ExitCode::SUCCESS,
        Err(m) => {
            eprintln!("om-seal: {m}");
            ExitCode::from(1)
        }
    }
}
