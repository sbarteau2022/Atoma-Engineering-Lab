//! The arguments of every subcommand, asked once before it runs.
//!
//! Provenance: written in this repository for the crate audit (ONE_MIND
//! 3.3.2, findings REU-2 and REU-7).

use std::ops::RangeInclusive;

/// What one subcommand takes: the options that have a value, the flags, and
/// how many other words.
pub(crate) struct Spec {
    pub values: &'static [&'static str],
    pub flags: &'static [&'static str],
    pub words: RangeInclusive<usize>,
}

/// The session load of the commands that read recorded sessions.
const LOAD: [&str; 7] = [
    "--sessions",
    "--tokenizer",
    "--code-repo",
    "--split",
    "--code-commit",
    "--shell-root",
    "--pin-tree",
];

macro_rules! load_and {
    ($($more:literal),*) => {
        &[LOAD[0], LOAD[1], LOAD[2], LOAD[3], LOAD[4], LOAD[5], LOAD[6], $($more),*]
    };
}

const fn spec(values: &'static [&'static str], flags: &'static [&'static str]) -> Spec {
    Spec {
        values,
        flags,
        words: 0..=0,
    }
}

/// The [`Spec`] of a subcommand; `None` for a word that is none.
pub(crate) fn of(cmd: &str) -> Option<Spec> {
    Some(match cmd {
        "corpus" => Spec {
            words: 1..=usize::MAX,
            ..spec(&["--tokenizer", "--split", "--out"], &[])
        },
        "mem1" => spec(
            &[
                "--corpus",
                "--split",
                "--arms",
                "--capacity",
                "--mean-gap-ms",
                "--slots",
                "--prefill-us",
                "--decode-us",
                "--seeds",
                "--seeds-from-commit",
            ],
            &["--power"],
        ),
        "mem4" => spec(&["--corpus"], &[]),
        "mem4-sched" => spec(
            &[
                "--corpus",
                "--budget-gb",
                "--in-turn",
                "--from-stride",
                "--to-stride",
                "--piece",
            ],
            &[
                "--disk",
                "--replies",
                "--no-think",
                "--decoded",
                "--valued",
                "--shared",
            ],
        ),
        "pieces" => spec(&["--corpus", "--tokens", "--ms"], &[]),
        // The frozen command of PR-MEM-2 says `--budget`, which is what the
        // command does without `--arms`.
        "mem2" => spec(load_and!(), &["--budget", "--arms", "--diag"]),
        "mem2x" => spec(load_and!(), &["--arms"]),
        "mem2c" => spec(load_and!("--excluded", "--budget-ids"), &[]),
        "mem2d" => spec(
            load_and!("--excluded", "--budget-ids", "--ruled-out"),
            &["--timing"],
        ),
        "mem2p" => spec(load_and!("--excluded", "--recorded"), &[]),
        "helix0" => spec(load_and!("--excluded", "--rows"), &[]),
        "ktrace" | "ktrace2" => spec(load_and!("--out"), &[]),
        "well-probe" => Spec {
            words: 1..=2,
            ..spec(&[], &["--recall"])
        },
        "sig2" => Spec {
            words: 2..=2,
            ..spec(&["--only"], &[])
        },
        _ => return None,
    })
}

/// Refuses an option the command does not take, one given twice or without
/// its value, and more or fewer other words than it takes. Returns those words.
pub(crate) fn words<'a>(spec: &Spec, args: &'a [String]) -> Result<Vec<&'a str>, String> {
    let mut seen: Vec<&str> = Vec::new();
    let mut words = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if !a.starts_with("--") {
            words.push(a.as_str());
            continue;
        }
        if seen.contains(&a.as_str()) {
            return Err(format!("{a} is given twice"));
        }
        seen.push(a);
        if spec.values.contains(&a.as_str()) {
            if it.next().is_none() {
                return Err(format!("{a} wants a value"));
            }
        } else if !spec.flags.contains(&a.as_str()) {
            return Err(format!("this command takes no {a}"));
        }
    }
    if spec.words.contains(&words.len()) {
        Ok(words)
    } else if words.len() < *spec.words.start() {
        Err("a word is missing".to_string())
    } else {
        Err(format!(
            "this command takes no `{}`",
            words[words.len() - 1]
        ))
    }
}

/// The value of `key`, if it was given.
pub(crate) fn opt<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == key)
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
}

/// The number given for `key`, if it was given; refused when it is no number
/// or lies outside `range`.
pub(crate) fn number(
    args: &[String],
    key: &str,
    range: RangeInclusive<u64>,
) -> Result<Option<u64>, om_ir::OmError> {
    let Some(v) = opt(args, key) else {
        return Ok(None);
    };
    v.parse()
        .ok()
        .filter(|n| range.contains(n))
        .map(Some)
        .ok_or_else(|| {
            om_ir::OmError::Refused(format!(
                "om-reuse: {key} {v} is not a number from {} to {}",
                range.start(),
                range.end()
            ))
        })
}
