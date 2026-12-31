//! `om-ffread capture | score`: PR-DECOUPLE-1 stage (a).
//!
//! Provenance: written in this repository (2026-12-29, packet T-6); no source
//! counterpart.

use om_ffread::capture::{self, CaptureArgs};
use om_ffread::score::{self, ScoreArgs};
use std::collections::BTreeMap;
use std::process::ExitCode;

const USAGE: &str = "usage: om-ffread capture --model DIR --source FILE --out DIR --windows N --first N --count N --prompt-tokens N --steps N --positions N --seed N
       om-ffread score --model DIR --fewer-bits DIR --sets DIR[,DIR...] --out DIR --positions N --seed N --threads N";

fn run(mut args: impl Iterator<Item = String>) -> Result<String, String> {
    let command = args.next().ok_or(USAGE)?;
    let known: &[&str] = match command.as_str() {
        "capture" => &[
            "--model",
            "--source",
            "--out",
            "--windows",
            "--first",
            "--count",
            "--prompt-tokens",
            "--steps",
            "--positions",
            "--seed",
        ],
        "score" => &[
            "--model",
            "--fewer-bits",
            "--sets",
            "--out",
            "--positions",
            "--seed",
            "--threads",
        ],
        other => return Err(format!("unknown command {other}\n{USAGE}")),
    };
    let mut given = BTreeMap::new();
    while let Some(name) = args.next() {
        if !known.contains(&name.as_str()) {
            return Err(format!("{command}: unknown argument {name}\n{USAGE}"));
        }
        let value = args.next().ok_or(format!("{name} needs a value"))?;
        if given.insert(name.clone(), value).is_some() {
            return Err(format!("{command}: {name} is given twice"));
        }
    }
    let text = |name: &str| given.get(name).ok_or(format!("{command} needs {name}"));
    let count = |name: &str| {
        text(name)?
            .parse::<usize>()
            .map_err(|e| format!("{name}: {e}"))
    };
    let seed = text("--seed")?
        .parse::<u64>()
        .map_err(|e| format!("--seed: {e}"))?;
    if command == "capture" {
        capture::run(&CaptureArgs {
            model: text("--model")?.into(),
            source: text("--source")?.into(),
            out: text("--out")?.into(),
            windows: count("--windows")?,
            first: count("--first")?,
            count: count("--count")?,
            prompt_tokens: count("--prompt-tokens")?,
            steps: count("--steps")?,
            positions: count("--positions")?,
            seed,
        })
    } else {
        score::run(&ScoreArgs {
            model: text("--model")?.into(),
            fewer_bits: text("--fewer-bits")?.into(),
            sets: text("--sets")?.split(',').map(Into::into).collect(),
            out: text("--out")?.into(),
            positions: count("--positions")?,
            seed,
            threads: count("--threads")?,
        })
    }
}

fn main() -> ExitCode {
    match run(std::env::args().skip(1)) {
        Ok(text) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("om-ffread: {e}");
            ExitCode::FAILURE
        }
    }
}
