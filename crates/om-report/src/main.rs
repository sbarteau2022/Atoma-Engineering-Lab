//! `om-report`: compile or check the report of a finished task (packet
//! REPORT; see the crate docs).
//!
//! ```text
//! om-report compile RUN --out DIR [--record SERVER_DIR]... [--prices FILE]
//! om-report check   RUN --out DIR [--record SERVER_DIR]...
//! om-report index   ROOT
//! om-report times   SERVER_DIR
//! ```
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

use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: om-report compile RUN --out DIR [--record SERVER_DIR]... [--prices FILE]\n       om-report check   RUN --out DIR [--record SERVER_DIR]...\n       om-report index   ROOT\n       om-report times   SERVER_DIR";

struct Args {
    check: bool,
    run: PathBuf,
    out: PathBuf,
    records: Vec<PathBuf>,
    prices: Option<PathBuf>,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let (verb, rest) = args.split_first().ok_or("a command is needed")?;
    let check = match verb.as_str() {
        "compile" => false,
        "check" => true,
        other => return Err(format!("no command {other}")),
    };
    let (mut run, mut out, mut records, mut prices) = (None, None, Vec::new(), None);
    let mut it = rest.iter();
    while let Some(a) = it.next() {
        let mut val = || {
            let v = it.next().ok_or(format!("{a} needs a value"))?;
            Ok::<_, String>(PathBuf::from(v))
        };
        let twice = match a.as_str() {
            "--out" => out.replace(val()?).is_some(),
            "--prices" if !check => prices.replace(val()?).is_some(),
            "--record" => {
                records.push(val()?);
                false
            }
            flag if flag.starts_with("--") => return Err(format!("no option {flag}")),
            dir => run.replace(PathBuf::from(dir)).is_some(),
        };
        if twice {
            return Err(format!("{a} is given twice"));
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

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(verb @ ("index" | "times")) = args.first().map(String::as_str) {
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
