//! `om-report`: compile or check the report of a finished task (packet
//! REPORT; see the crate docs).
//!
//! ```text
//! om-report compile RUN --out DIR [--record SERVER_DIR]... [--prices FILE]
//! om-report check   RUN --out DIR [--record SERVER_DIR]...
//! om-report index   ROOT
//! om-report times   SERVER_DIR
//! om-report board   RUN|SERVER_DIR --out FILE [--record SERVER_DIR]... [--text]
//! ```
//!
//! `board` (packet BOARD-1) writes the report's board as one page of its own.
//! Of a folder with a server's `times.log` and no run it shows the server's
//! side alone. `--text` puts the run's replies, arguments and results in it:
//! such a page is for who may read the run, and is in no report.
//!
//! `index` (packet AGG-2) lists every report in ROOT, each held to the
//! record beside it, one line each ([`om_report::index`]).
//!
//! `times` (packet STEP-LEDGER) prints where a server's steps spent their
//! time and what was held after them, from the `times.log` beside its record
//! ([`om_report::ledger`]).
//!
//! RUN is the folder of a finished `om-loop` run or `om-loop dispatch`.
//! `--record` names the record of one of our own servers that answered it
//! (the run must have been made with `--seal`); it adds each call's steps
//! and the digest of the seal's body. `compile` and `check` exit 0 with one
//! line on standard output, the digest of the report's SHA256SUMS; `index`
//! prints its table. `--prices` names a dated price list (`om-prices v1`,
//! packet ENERGY-1): the cost of each agent's model calls is taken from it,
//! and the report keeps it as `prices.txt`, which `check` and `index` use. 1 on a refusal, named on standard error; 2 on usage.
//!
//! Provenance: written in this repository (packet REPORT, 2026-12-25).

use std::ffi::{OsStr, OsString};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: om-report compile RUN --out DIR [--record SERVER_DIR]... [--prices FILE]\n       om-report check   RUN --out DIR [--record SERVER_DIR]...\n       om-report index   ROOT\n       om-report times   SERVER_DIR\n       om-report board   RUN|SERVER_DIR --out FILE [--record SERVER_DIR]... [--text]";

struct Args {
    check: bool,
    run: PathBuf,
    out: PathBuf,
    records: Vec<PathBuf>,
    prices: Option<PathBuf>,
}

fn parse(args: &[OsString]) -> Result<Args, String> {
    let (verb, rest) = args.split_first().ok_or("a command is needed")?;
    let check = match verb.to_str() {
        Some("compile") => false,
        Some("check") => true,
        _ => return Err(format!("no command {}", verb.to_string_lossy())),
    };
    let (mut run, mut out, mut records, mut prices) = (None, None, Vec::new(), None);
    let mut it = rest.iter();
    while let Some(a) = it.next() {
        let name = a.to_string_lossy();
        let mut val = || {
            let v = it.next().ok_or(format!("{name} needs a value"))?;
            Ok::<_, String>(PathBuf::from(v))
        };
        let twice = match a.to_str() {
            Some("--out") => out.replace(val()?).is_some(),
            Some("--prices") if !check => prices.replace(val()?).is_some(),
            Some("--record") => {
                records.push(val()?);
                false
            }
            Some(flag) if flag.starts_with("--") => return Err(format!("no option {flag}")),
            _ => run.replace(PathBuf::from(a)).is_some(),
        };
        if twice {
            return Err(format!("{name} is given twice"));
        }
    }
    Ok(Args {
        check,
        run: run.ok_or("RUN is needed")?,
        out: out.ok_or("--out is needed")?,
        records,
        prices,
    })
}

/// `board`'s own arguments, and what it does.
fn board(args: &[OsString]) -> Result<Result<String, String>, String> {
    let text = args.iter().any(|a| a == "--text");
    let rest: Vec<OsString> = ["compile".into()]
        .into_iter()
        .chain(args.iter().filter(|a| *a != "--text").cloned())
        .collect();
    let a = parse(&rest)?;
    if a.prices.is_some() {
        return Err("board takes no --prices".into());
    }
    let done = om_report::board_alone(&a.run, &a.records, text, &a.out);
    Ok(done.map(|d| format!("board: {d}\n")))
}

fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    if let Some(verb @ ("index" | "times")) = args
        .first()
        .map(OsString::as_os_str)
        .and_then(OsStr::to_str)
    {
        let [_, root] = args.as_slice() else {
            eprintln!("om-report: {verb} takes one folder\n{USAGE}");
            return ExitCode::from(2);
        };
        let root = std::path::Path::new(root);
        let done = if verb == "index" {
            om_report::index::index(root)
        } else {
            om_report::ledger::table(root)
        };
        return match done {
            Ok(table) => {
                print!("{table}");
                ExitCode::SUCCESS
            }
            Err(why) => {
                eprintln!("om-report: {why}");
                ExitCode::from(1)
            }
        };
    }
    if args.first().is_some_and(|a| a == "board") {
        return match board(&args[1..]) {
            Ok(Ok(line)) => {
                print!("{line}");
                ExitCode::SUCCESS
            }
            Ok(Err(why)) => {
                eprintln!("om-report: {why}");
                ExitCode::from(1)
            }
            Err(why) => {
                eprintln!("om-report: {why}\n{USAGE}");
                ExitCode::from(2)
            }
        };
    }
    let a = match parse(&args) {
        Ok(a) => a,
        Err(why) => {
            eprintln!("om-report: {why}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let (did, done) = if a.check {
        ("holds", om_report::check(&a.run, &a.records, &a.out))
    } else {
        let prices = a.prices.as_deref().map(om_report::read_prices).transpose();
        let done =
            prices.and_then(|p| om_report::compile_priced(&a.run, &a.records, p.as_ref(), &a.out));
        ("compiled", done)
    };
    match done {
        Ok(sums) => {
            println!("{did}: {sums}");
            ExitCode::SUCCESS
        }
        Err(why) => {
            eprintln!("om-report: {why}");
            ExitCode::from(1)
        }
    }
}
