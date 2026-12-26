//! `om-loop context`: the typed-record half of a subagent's contract (packet
//! WHY-1, ONE_MIND.md §3.6.5).
//!
//! ```text
//! om-loop context RUN [--depth N]
//! ```
//!
//! A run leaves a typed graph of what it did (`om_harness::agent::graph`):
//! its goal, research, hypotheses, attempts, gate rows, memory entries, calls
//! and file versions, tied by links its chain proves. Work that goes on from
//! that run has to take account of it. This reads the run's folder, checks
//! its chain against its head, builds the graph, walks it from the goal and
//! from what the run left open (the seeds of a reset) to depth N (default 4),
//! and prints one `context` line for each node reached: the lines
//! `om-code contract issue --context` takes, the run's chain head (written
//! `RUN:` here) in front of the node's own reference so that two runs do not
//! share a name. What the record proves is
//! unfinished and has no node of its own (the run was cut short, a finish was
//! not accepted, a call has no result) gets a `context` line too, `RUN:open:`
//! and what it is. Calls and file versions are counted and not listed: a call
//! is what an attempt is made of, and a file is the code graph's half of the
//! contract. A node of another kind that the walk did not reach is named in an
//! `unreached` line, so that leaving it out is a choice somebody saw.
//!
//! It proves the chain and does not replay it (`om-loop mind enrol` does).
//!
//! Provenance: written in this repository (packet WHY-1, 2026-12-23). No code
//! from other repositories.

use om_harness::agent::graph::{build, seeds, walk, Node};
use om_harness::agent::sitrep::{self, OpenItem};
use om_harness::ir::harness_loop::LoopPlan;
use om_harness::{DirStore, LoopLog};
use std::fmt::Write as _;
use std::path::Path;
use std::process::ExitCode;

const DEPTH: u32 = 4;

/// An outcome in one word: its name, without what it carries.
fn word(outcome: &impl std::fmt::Debug) -> String {
    let text = format!("{outcome:?}");
    let end = text.find(|c: char| !c.is_alphanumeric());
    text[..end.unwrap_or(text.len())].to_lowercase()
}

/// What the record proves is unfinished, as a `context` line names it.
pub fn open_item(item: &OpenItem) -> String {
    match item {
        OpenItem::NoOutcome { .. } => "no-outcome".to_string(),
        OpenItem::CallWithoutResult { turn, call, .. } => {
            format!("call-without-result:{turn}.{call}")
        }
        OpenItem::FinishNotAccepted { attempt, .. } => format!("finish-not-accepted:{attempt}"),
        OpenItem::ClosedWithoutFinish { outcome, .. } => {
            format!("closed-without-finish:{}", word(outcome))
        }
        OpenItem::Stalled { attempts, .. } => format!("stalled-after:{attempts}"),
    }
}

/// The text `om-loop context` prints for the run folder `run`.
pub fn context(run: &Path, depth: u32) -> Result<String, String> {
    let read = |name: &str| {
        let path = run.join(name);
        std::fs::read(&path).map_err(|e| format!("{e} (file={})", path.display()))
    };
    let plan = LoopPlan::decode(&read("plan.bin")?).map_err(|e| e.to_string())?;
    let head = String::from_utf8_lossy(&read("loop.head")?).into_owned();
    let head = om_mind::command::parse_digest("loop.head", head.trim())?;
    let log = LoopLog::read_verified(&run.join("loop.log"), head).map_err(|e| e.to_string())?;
    let at = run.join("store");
    if !at.is_dir() {
        return Err(format!("the run has no store (dir={})", at.display()));
    }
    let store = DirStore::open(at).map_err(|e| e.to_string())?;
    let graph = build(&log, &plan, &store).map_err(|e| e.to_string())?;
    let facts = sitrep::facts(&log, &plan, &store).map_err(|e| e.to_string())?;
    let mut from = seeds(&facts, &graph);
    from.push(Node::Goal);
    let near = walk(&graph, &from, depth);
    let (mut calls, mut files) = (0, 0);
    let mut lines = String::new();
    let mut reached: Vec<Node> = near.reached.iter().map(|(n, _)| *n).collect();
    reached.sort();
    for n in &reached {
        match n {
            Node::Call { .. } => calls += 1,
            Node::File(_) => files += 1,
            _ => {
                let _ = writeln!(lines, "context {head}:{}", n.reference());
            }
        }
    }
    for item in &facts.open {
        let what = open_item(item);
        let _ = writeln!(lines, "context {head}:open:{what}");
    }
    for n in graph.nodes.iter().map(|n| &n.node) {
        let counted = matches!(n, Node::Call { .. } | Node::File(_));
        if !counted && !reached.contains(n) {
            let _ = writeln!(lines, "unreached {}", n.reference());
        }
    }
    Ok(format!(
        "graph {} nodes {} links {}\nwalk {} depth {depth} reached {}: {calls} calls and {files} \
         file versions counted, the rest listed\n{lines}",
        graph.digest(),
        graph.nodes.len(),
        graph.links.len(),
        near.digest(),
        reached.len(),
    ))
}

/// `om-loop context ...`: the arguments after `context`.
pub fn context_command(args: &[String]) -> ExitCode {
    let parsed = match args {
        [run] => Ok((run, DEPTH)),
        [run, flag, n] if flag == "--depth" => n
            .parse()
            .map(|n| (run, n))
            .map_err(|_| format!("--depth {n}: need a count")),
        _ => Err("usage: om-loop context RUN [--depth N]".to_string()),
    };
    let (run, depth) = match parsed {
        Ok(p) => p,
        Err(why) => {
            eprintln!("om-loop: {why}");
            return ExitCode::from(2);
        }
    };
    match context(Path::new(run), depth) {
        Ok(text) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Err(why) => {
            eprintln!("om-loop: context {run}: {why}");
            ExitCode::from(1)
        }
    }
}
