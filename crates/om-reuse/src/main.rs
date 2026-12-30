//! `om-reuse`: the offline tools of the memory preregistrations (PR-MEM-1,
//! the PR-MEM-2 family and PR-SIG-2). No served path runs them.
//!
//! Provenance: written in this repository (packets DAG-3, DAG-4, HELIX-0).
//!
//! - `om-reuse corpus --tokenizer DIR --split FILE --out FILE SESSION_DIR...`
//!   converts recorded sessions into the corpus file (module `corpus`).
//! - `om-reuse mem1 --corpus FILE ...` runs the PR-MEM-1 K/V reuse simulator
//!   (`sim`).
//! - `om-reuse mem4 --corpus FILE`: which recurrent states to keep (`mem4`).
//! - `om-reuse mem4-sched --corpus FILE`: the same in the scheduler
//!   (`mem4_sched`).
//! - `om-reuse pieces --corpus FILE --tokens N --ms L:MS,...`: where a prompt's
//!   pieces should end (`pieces`).
//! - `om-reuse mem2 LOAD [--budget] [--arms [--diag]]`: PR-MEM-2 stage A, the budget rule
//!   and the lookup arms T, MRU and BM25 (`mem2`).
//! - `om-reuse mem2x LOAD [--arms]`: PR-MEM-2B, lookup across sessions on the
//!   joined session graph (`mem2x`).
//! - `om-reuse mem2c LOAD [--excluded FILE] [--budget-ids ruled]`: PR-MEM-2C,
//!   lookup across sessions by node address (`mem2c`).
//! - `om-reuse mem2d LOAD --code-commit HEX ...`: PR-MEM-2D, the dimension
//!   sweep and the bounded search (`mem2d`).
//! - `om-reuse mem2p LOAD [--recorded FILE]`: packet PATH-1, lookup across
//!   sessions by path word (`mem2p`).
//! - `om-reuse well-probe COMMIT PATHS`: compare well indexing with exhaustive lookup.
//! - `om-reuse helix0 LOAD --code-commit HEX ...`: PR-MEM-2E stage A, what a
//!   phase key could add; it takes no decision (`helix0`).
//! - `om-reuse ktrace LOAD --out DIR` and `om-reuse ktrace2 LOAD --out DIR`:
//!   write the graph files (`mem2`, `mem2x`).
//! - `om-reuse sig2 controls|run|read DIR [--only STEM]`: PR-SIG-2, the fits of
//!   the joined graph against rewired controls (`sig2`).
//!
//! `LOAD` is `--sessions DIR --tokenizer DIR --code-repo REPO --split FILE`,
//! with `--code-commit HEX` (default: corpus c1's pin) and, to count shell
//! calls as reads, `--shell-root ROOT --pin-tree DIR` together.
//!
//! Every refusal names its cause and exits 2.

mod args;
mod corpus;
mod helix0;
mod mem2;
mod mem2c;
mod mem2d;
mod mem2p;
mod mem2x;
mod mem4;
mod mem4_sched;
pub mod memory_tile;
mod pieces;
mod reads;
mod report;
mod s0;
mod sig2;
mod sim;
mod stats;
mod well_probe;

pub(crate) use args::{number, opt};
use om_ir::OmError;
use std::path::{Path, PathBuf};

fn die(e: OmError) -> ! {
    eprintln!("om-reuse: {e}");
    std::process::exit(2)
}

/// Every subcommand `main` takes, one line each, as the module documentation
/// gives them; `LOAD` is the session load described there.
const USAGE: &str = "usage: om-reuse corpus --tokenizer DIR --split FILE --out FILE SESSION_DIR...
       om-reuse mem1 --corpus FILE [options, see sim.rs]
       om-reuse mem4 --corpus FILE
       om-reuse mem4-sched --corpus FILE --budget-gb N [--in-turn N] [--from-stride N] [--to-stride N] [--disk] [--replies] [--no-think] [--decoded] [--piece N] [--valued] [--shared]
       om-reuse pieces --corpus FILE --tokens N --ms L:MS,...
       om-reuse mem2 LOAD [--budget] [--arms [--diag]]
       om-reuse mem2x LOAD [--arms]
       om-reuse mem2c LOAD [--excluded FILE] [--budget-ids ruled]
       om-reuse well-probe COMMIT PATHS
       om-reuse well-probe --recall PREFIX_JSON
       om-reuse mem2d LOAD --code-commit HEX [--excluded FILE] [--budget-ids ruled] [--ruled-out FILE] [--timing]
       om-reuse mem2p LOAD [--code-commit HEX] [--excluded FILE] [--recorded FILE]
       om-reuse helix0 LOAD --code-commit HEX [--excluded FILE] [--rows FILE]
       om-reuse ktrace LOAD --out DIR
       om-reuse ktrace2 LOAD --out DIR
       om-reuse sig2 controls|run|read DIR [--only STEM]
LOAD: --sessions DIR --tokenizer DIR --code-repo REPO --split FILE [--code-commit HEX] [--shell-root ROOT --pin-tree DIR]";

fn usage(msg: &str) -> ! {
    eprintln!("om-reuse: {msg}\n{USAGE}");
    std::process::exit(2)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        usage("no subcommand")
    };
    let rest = &args[1..];
    if let Some(spec) = args::of(cmd) {
        if let Err(why) = args::words(&spec, rest) {
            usage(&format!("{cmd}: {why}"));
        }
    }
    let r = match cmd.as_str() {
        "corpus" => cmd_corpus(rest),
        "mem1" => sim::cmd_mem1(rest),
        "mem2" => mem2::cmd_mem2(rest),
        "ktrace" => mem2::cmd_ktrace(rest),
        "mem2c" => mem2c::cmd_mem2c(rest),
        "well-probe" => well_probe::run(rest),
        "mem2d" => mem2d::cmd_mem2d(rest),
        "mem2p" => mem2p::cmd_mem2p(rest),
        "mem2x" => mem2x::cmd_mem2x(rest),
        "mem4" => mem4::cmd_mem4(rest),
        "mem4-sched" => mem4_sched::cmd(rest),
        "pieces" => pieces::cmd(rest),
        "helix0" => helix0::cmd_helix0(rest),
        "ktrace2" => mem2x::cmd_ktrace2(rest),
        "sig2" => sig2::cmd_sig2(rest),
        _ => usage(&format!("unknown subcommand {cmd}")),
    };
    if let Err(e) = r {
        die(e)
    }
}

fn cmd_corpus(args: &[String]) -> Result<(), OmError> {
    let tok = opt(args, "--tokenizer").unwrap_or_else(|| usage("--tokenizer"));
    let split = opt(args, "--split").unwrap_or_else(|| usage("--split"));
    let out = opt(args, "--out").unwrap_or_else(|| usage("--out"));
    let splits = std::fs::read_to_string(split)
        .map_err(|e| OmError::Refused(format!("om-reuse: {split} ({e})")))?;
    // Every folder's split is asked for before the tokenizer is loaded.
    let words = args::of("corpus").and_then(|spec| args::words(&spec, args).ok());
    let mut named = Vec::new();
    for d in words.unwrap_or_default().into_iter().map(PathBuf::from) {
        let name = d
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| OmError::Refused(format!("om-reuse: bad dir {}", d.display())))?
            .to_string();
        let sp = splits
            .lines()
            .filter(|l| !l.starts_with('#'))
            .find_map(|l| {
                let w: Vec<&str> = l.split(' ').collect();
                (w.first() == Some(&name.as_str())).then(|| w.get(1).copied())
            })
            .flatten()
            .ok_or_else(|| OmError::Refused(format!("om-reuse: {name} is not in {split}")))?;
        let sp = corpus::Split::parse(sp)?;
        named.push((d, name, sp));
    }
    let edge = corpus::Edge::load(Path::new(tok))?;
    let mut sessions = Vec::new();
    for (d, name, sp) in &named {
        let s = corpus::convert_session(&edge, d, name, *sp)?;
        eprintln!(
            "{name} {} requests={} last_prompt={}",
            sp.name(),
            s.requests.len(),
            s.requests.last().map_or(0, |r| r.ids.len())
        );
        sessions.push(s);
    }
    let c = corpus::Corpus {
        tokenizer: edge.tokenizer_sha,
        template: edge.template_sha,
        sessions,
    };
    let text = c.write();
    // The file must read back as what was written.
    if corpus::Corpus::parse(&text)? != c {
        return Err(OmError::Refused(
            "om-reuse: corpus does not read back".into(),
        ));
    }
    std::fs::write(out, text).map_err(|e| OmError::Refused(format!("om-reuse: {out} ({e})")))
}

#[cfg(test)]
mod tests {
    /// B14: the usage names every subcommand the dispatcher in `main` takes.
    #[test]
    fn the_usage_names_every_subcommand() {
        let src = include_str!("main.rs");
        let body = &src[src.find("let r = match cmd.as_str() {").unwrap()..];
        let body = &body[..body.find("_ => usage(").unwrap()];
        let cmds: Vec<&str> = body
            .lines()
            .filter_map(|l| l.trim().strip_prefix('"')?.split_once("\" =>"))
            .map(|(c, _)| c)
            .collect();
        assert_eq!(cmds.len(), 15, "{cmds:?}");
        for c in cmds {
            assert!(
                super::USAGE.contains(&format!("om-reuse {c} ")),
                "the usage does not name {c}"
            );
        }
    }
}
