//! `om-loop kit trial` (packet KIT-2, ONE_MIND.md §8.4.42): a proposed kit
//! change proves itself against the baseline before it can land.
//!
//! ```text
//! om-loop kit trial KIT PROPOSAL --runner NAME --template FILE --task-set FILE
//!                   --out OUT [--repo DIR] [--repeats N] [--parallel N]
//! ```
//!
//! Owner's direction (2026-12-23 22:41Z): a change to the kit is used by a
//! subagent in a dedicated workspace, against the baseline, under exact
//! conditions and constraints, and proves its worth with receipts.
//!
//! # The trial
//!
//! `OUT` is the dedicated workspace; it must be new or empty. Two arms:
//!
//! - **baseline**: the live kit, which must still be the proposal's base;
//! - **candidate**: the proposal's kit.
//!
//! Each arm's kit is laid out as a kit of its own (`OUT/kits/ARM`, a ledger
//! with one entry), so a run opens it with the same `--kit` checks as any
//! run. The tasks are a task set ([`crate::task_set`]): each task starts
//! from a pinned state and is checked by its own pinned gate. The template
//! gives the model, the endpoint, the budgets and the sampling, and must
//! give `--verifier test_command` and `--stall-limit`; it may not give
//! `--unjailed-shell` or `--no-builtin-tools`. Every run of both arms is
//! started with exactly the template's arguments plus its own `--out`,
//! workspace, gate and arm's `--kit`, and works in its own fresh copy of its
//! task's start, proven equal to it by tree digest. The arms alternate
//! (baseline then candidate, repeat after repeat), so drift in the endpoint
//! falls on both. The only difference between the arms is the kit.
//!
//! # The receipt (OUT/trial.txt)
//!
//! Every run's chain is read against its head and replayed from its store
//! with no model ([`crate::arms`]); a run that does not replay has no
//! record. One line per run: its arm, task, repeat, exit, chain head,
//! whether it passed its gate, its tokens, its tool calls, and its calls to
//! an entry the change adds or changes. Then each arm's totals and the
//! verdict. The receipt is kept in the kit's `evidence/` by digest and the
//! ledger gets a `trial` entry; `kit verify` reads the receipt back and
//! derives the verdict again.
//!
//! After the verdict the receipt may carry lines that say and do not judge
//! (packet HARDEN-1, second review, findings HV2-4 and HV2-8;
//! [`crate::record_lines`]): `credential-reach:` when the template names a
//! credential, who can read it from the runs; `run-folder of ARM/NAME:`
//! when a run's folder had to be closed after the run; `run-folder:` when
//! the trial's own folder did. A trial with none of these has the receipt
//! of before, byte for byte. A reader of a receipt takes these lines and
//! derives nothing from them.
//!
//! # The verdict (fixed here, not chosen per trial)
//!
//! Version 2 also requires one pair per task and repeat, and rejects
//! any lost baseline pass. Version 1 receipts keep their original rule.
//!
//! - **void**: no run, or a run of either arm has no record.
//! - **unworthy**: the change adds or changes an entry and no candidate run
//!   made a passing call of one ("changed calls" 0: a call whose plan did
//!   not pass its gates is not one): the change was never shown to work.
//! - **worthy**: the candidate arm passed more gates than the baseline, or
//!   as many (at least one) on fewer tokens.
//! - **unworthy** otherwise.
//!
//! A change to a skill is exercised by a passing call of `skill` that names
//! it, or of `load_pack` that names a pack holding it, since loading the pack
//! shows it; a change to a pack by a `load_pack` that names the pack. A call
//! that loads another one shows nothing of the change. (Before packet DOCS-2
//! any call of `skill` counted, and a changed pack was looked for under its
//! own name, which no call has.)
//!
//! # What it gates
//!
//! `kit review` refuses an accept unless the proposal's latest trial ran on
//! the live kit, was worthy, and the review cites its receipt; `kit apply`
//! and the ledger's replay hold the same rule ([`crate::kit::cleared`]),
//! and the runner may not be the change's author.
//!
//! Left out, and stated: the verdict counts gates passed and tokens, with
//! no statistics; a few repeats against a sampling model are a small
//! sample, and the receipt says how many there were.
//!
//! Provenance: written in this repository (packet KIT-2, 2026-12-23). No
//! code from other repositories.

use crate::arms::{
    check_set, gives_verifier, lay_out_set, measure, read_run, reply_of, run_cell, run_folder_of,
    set_dir_of, Exit,
};
use crate::dispatch::template_value;
use crate::dispatch::{digest_from_hex, parse_template_settings};
use crate::gate::TEST_COMMAND;
use crate::govern::{check_name, write_durable};
use crate::kit::{
    append, entries, find, init_tree, ledger, manifest_digest, open_live, stored_proposal, Tree,
};
use crate::kit_pack::{packs, LOAD_PACK};
use crate::record_lines::CommandFolder;
use crate::task_set::{copy_tree, parse_task_set};
use om_harness::ir::harness::Ended;
use om_harness::ir::harness_loop::{ArgValue, CallArgs, Disposition, EntryKind, NativeCall};
use om_harness::{sha256, DeliverableStore, LoopLog};
use om_ir::digest::Digest32;
use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

/// The first line of a receipt.
const LEGACY_HEADER: &str = "om-kit trial v1";
pub const RECEIPT_HEADER: &str = "om-kit trial v2";

/// The two arms, in the order they run.
pub const ARMS: [&str; 2] = ["baseline", "candidate"];

/// At most this many repeats.
pub const MAX_REPEATS: u32 = 64;

/// What `kit trial` is asked.
pub struct TrialRequest {
    pub kit: PathBuf,
    pub proposal: String,
    pub runner: String,
    pub template: Vec<u8>,
    pub task_set: (PathBuf, Vec<u8>),
    pub repo: Option<PathBuf>,
    pub out: PathBuf,
    pub repeats: u32,
    pub parallel: usize,
}

/// One run's line of the receipt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunLine {
    pub arm: String,
    pub task: String,
    pub repeat: u32,
    /// `None`: no record (the reason).
    pub measured: Result<Measured, String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Measured {
    pub head: Digest32,
    pub passed: bool,
    pub tokens: u64,
    pub calls: u32,
    pub changed_calls: u32,
}

/// One arm's totals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    pub runs: u32,
    pub passed: u32,
    pub tokens: u64,
    pub changed_calls: u32,
    pub no_record: u32,
}

/// A receipt as read back.
#[derive(Clone, Debug)]
pub struct Receipt {
    pub proposal: Digest32,
    pub base: Digest32,
    pub candidate: Digest32,
    pub runner: String,
    /// Whether the change adds or changes an entry (else it only removes).
    pub exercisable: bool,
    pub runs: Vec<RunLine>,
    pub totals: [Totals; 2],
    pub verdict: &'static str,
    pub reason: String,
}

/// The calls that show something the candidate adds or changes.
///
/// A changed tool is called by its own name. For `skill` and `load_pack` the
/// entry the call has to name goes with it: the changed skill, the changed
/// pack, and each pack of the candidate that holds a changed skill.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShowingCalls(BTreeSet<(String, Option<String>)>);

impl ShowingCalls {
    /// The names of the tools called, each once, for the receipt.
    pub fn tools(&self) -> Vec<&str> {
        let mut tools: Vec<&str> = self.0.iter().map(|(tool, _)| tool.as_str()).collect();
        tools.dedup();
        tools
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether a call of the tool with the name digest `tool` is one.
    fn has(&self, tool: Digest32, call: &NativeCall) -> bool {
        self.0.iter().any(|(name, entry)| {
            sha256(name.as_bytes()) == tool
                && entry.as_ref().is_none_or(|entry| {
                    matches!(&call.args, CallArgs::Parsed { values, .. }
                        if values.iter().any(|(arg, value)| arg == b"name"
                            && matches!(value, ArgValue::Str(v) if v == entry.as_bytes())))
                })
        })
    }
}

/// See [`ShowingCalls`].
pub fn showing_calls(base: &Tree, cand: &Tree) -> ShowingCalls {
    let holds = |tree: &Tree, path: &str, bytes: &[u8]| {
        tree.files.iter().any(|(p, b)| p == path && b == bytes)
    };
    let added = cand.files.iter().filter(|(p, b)| !holds(base, p, b));
    // A file the candidate dropped from an entry it keeps changes it too.
    let dropped = base.files.iter().filter(|(path, _)| {
        !cand.files.iter().any(|(p, _)| p == path)
            && entry_folder(path).is_some_and(|(top, name)| {
                let kept = format!("{top}/{name}/");
                cand.files.iter().any(|(p, _)| p.starts_with(&kept))
            })
    });
    let packs = packs(cand);
    let mut calls = BTreeSet::new();
    let mut shows = |tool: &str, entry: Option<&str>| {
        calls.insert((tool.to_string(), entry.map(str::to_string)));
    };
    for (path, _) in added.chain(dropped) {
        match entry_folder(path) {
            Some(("skills", skill)) => {
                shows("skill", Some(skill));
                for pack in packs.iter().filter(|p| p.skills.iter().any(|s| s == skill)) {
                    shows(LOAD_PACK, Some(&pack.entry.name));
                }
            }
            Some(("packs", pack)) => shows(LOAD_PACK, Some(pack)),
            Some((_, tool)) => shows(tool, None),
            None => {}
        }
    }
    ShowingCalls(calls)
}

/// The kind and the name of the entry a file of a kit belongs to.
fn entry_folder(path: &str) -> Option<(&str, &str)> {
    let mut parts = path.splitn(3, '/');
    Some((parts.next()?, parts.next()?))
}

/// The calls of a run that an executor ran, and how many of them showed the
/// change and passed: a changed tool whose plan did not pass was not shown
/// to do anything.
fn calls_of<S: DeliverableStore>(
    log: &LoopLog,
    store: &S,
    showing: &ShowingCalls,
) -> Result<(u32, u32), String> {
    let (mut all, mut changed) = (0, 0);
    for e in log.entries() {
        let EntryKind::Turn(t) = &e.body().kind else {
            continue;
        };
        let Some(reply) = reply_of(store, t)? else {
            continue;
        };
        for (c, asked) in t.calls.iter().zip(&reply.calls) {
            if let Disposition::Ran { ended, .. } = &c.disposition {
                all += 1;
                if *ended == Ended::ToolReturned && showing.has(c.name, asked) {
                    changed += 1;
                }
            }
        }
    }
    Ok((all, changed))
}

fn totals(runs: &[RunLine], arm: &str) -> Totals {
    let mut t = Totals::default();
    for r in runs.iter().filter(|r| r.arm == arm) {
        t.runs += 1;
        match &r.measured {
            Ok(m) => {
                t.passed += u32::from(m.passed);
                t.tokens += m.tokens;
                t.changed_calls += m.changed_calls;
            }
            Err(_) => t.no_record += 1,
        }
    }
    t
}

/// Aggregate rule used by v1. Version 2 also requires paired evidence.
pub fn verdict(base: Totals, cand: Totals, exercisable: bool) -> (&'static str, String) {
    if base.runs == 0 || cand.runs == 0 {
        return ("void", "no run in an arm".to_string());
    }
    if base.no_record + cand.no_record > 0 {
        return (
            "void",
            format!(
                "{} baseline and {} candidate runs left no record that replays",
                base.no_record, cand.no_record
            ),
        );
    }
    if exercisable && cand.changed_calls == 0 {
        return (
            "unworthy",
            "no candidate run made a passing call of an entry the change adds or changes"
                .to_string(),
        );
    }
    if cand.passed > base.passed {
        return (
            "worthy",
            format!(
                "the candidate passed {} gates, the baseline {}",
                cand.passed, base.passed
            ),
        );
    }
    if cand.passed == base.passed && cand.passed > 0 && cand.tokens < base.tokens {
        return (
            "worthy",
            format!(
                "both passed {} gates; the candidate used {} tokens, the baseline {}",
                cand.passed, cand.tokens, base.tokens
            ),
        );
    }
    (
        "unworthy",
        format!(
            "the candidate passed {} gates on {} tokens, the baseline {} on {}",
            cand.passed, cand.tokens, base.passed, base.tokens
        ),
    )
}

// Compare the same task and repeat before allowing an aggregate gain.
// Missing records still void the trial under the original rule.
fn paired(
    runs: &[RunLine],
    totals: [Totals; 2],
    exercisable: bool,
) -> Result<(&'static str, String), String> {
    let mut pairs = std::collections::BTreeMap::new();
    for run in runs {
        let pair = pairs.entry((&run.task, run.repeat)).or_insert([None, None]);
        let i = usize::from(run.arm == ARMS[1]);
        if pair[i].replace(&run.measured).is_some() {
            return Err(format!(
                "duplicate {} run for {} repeat {}",
                run.arm, run.task, run.repeat
            ));
        }
    }
    let mut losses = Vec::new();
    for ((task, repeat), pair) in pairs {
        let [Some(base), Some(candidate)] = pair else {
            return Err(format!("unpaired task {task} repeat {repeat}"));
        };
        if let (Ok(a), Ok(b)) = (base, candidate) {
            if a.passed && !b.passed {
                losses.push(format!("{task}/{repeat}"));
            }
        }
    }
    let result = verdict(totals[0], totals[1], exercisable);
    if result.0 != "void" && !losses.is_empty() {
        return Ok((
            "unworthy",
            format!("lost baseline passes (task/repeat): {}", losses.join(", ")),
        ));
    }
    Ok(result)
}

fn totals_line(arm: &str, t: Totals) -> String {
    format!(
        "arm {arm} runs={} passed={} tokens={} changed_calls={} no_record={}",
        t.runs, t.passed, t.tokens, t.changed_calls, t.no_record
    )
}

fn run_line(r: &RunLine, exit: Exit) -> String {
    let head = format!("run {} {} {}", r.arm, r.task, r.repeat);
    match &r.measured {
        Ok(m) => format!(
            "{head} exit={exit} head={} passed={} tokens={} calls={} changed_calls={}",
            m.head,
            if m.passed { "yes" } else { "no" },
            m.tokens,
            m.calls,
            m.changed_calls
        ),
        Err(why) => format!("{head} exit={exit} no_record: {}", why.replace('\n', " ")),
    }
}

fn field<'a>(word: &'a str, key: &str) -> Result<&'a str, String> {
    word.strip_prefix(key)
        .and_then(|r| r.strip_prefix('='))
        .ok_or_else(|| format!("{word:?} is not {key}=..."))
}

fn number<T: std::str::FromStr>(word: &str, key: &str) -> Result<T, String> {
    field(word, key)?
        .parse()
        .map_err(|_| format!("{key} is not a number"))
}

/// Reads a receipt back, derives its totals and verdict from its run lines,
/// and refuses it when its own totals or verdict lines say otherwise.
pub fn parse_receipt(text: &str) -> Result<Receipt, String> {
    let mut it = text.lines();
    let legacy = match it.next() {
        Some(LEGACY_HEADER) => true,
        Some(RECEIPT_HEADER) => false,
        _ => return Err(format!("a receipt starts `{RECEIPT_HEADER}`")),
    };
    let mut key = |k: &str| -> Result<String, String> {
        it.next()
            .and_then(|l| l.strip_prefix(k))
            .and_then(|r| r.strip_prefix(' '))
            .map(str::to_string)
            .ok_or_else(|| format!("the receipt has no `{k}` line where it should"))
    };
    let dig = |t: String| digest_from_hex(&t).ok_or_else(|| format!("{t:?} is not a digest"));
    let proposal = dig(key("proposal")?)?;
    let base = dig(key("base")?)?;
    let candidate = dig(key("candidate")?)?;
    let runner = key("runner")?;
    key("model")?;
    key("template")?;
    let task_set = key("task-set")?;
    let repeats = key("repeats")?;
    let changed = key("changed")?;
    let exercisable = changed != "none";
    let mut runs = Vec::new();
    let mut arm_lines = Vec::new();
    let mut verdict_line = None;
    for l in it {
        if let Some(r) = l.strip_prefix("run ") {
            let w: Vec<&str> = r.split(' ').collect();
            if w.len() < 5 || !ARMS.contains(&w[0]) {
                return Err(format!("the run line {l:?}"));
            }
            let measured = if w[4].starts_with("no_record:") {
                Err(w[5..].join(" "))
            } else {
                if w.len() != 9 {
                    return Err(format!("the run line {l:?}"));
                }
                Ok(Measured {
                    head: dig(field(w[4], "head")?.to_string())?,
                    passed: match field(w[5], "passed")? {
                        "yes" => true,
                        "no" => false,
                        _ => return Err(format!("the run line {l:?}")),
                    },
                    tokens: number(w[6], "tokens")?,
                    calls: number(w[7], "calls")?,
                    changed_calls: number(w[8], "changed_calls")?,
                })
            };
            runs.push(RunLine {
                arm: w[0].to_string(),
                task: w[1].to_string(),
                repeat: w[2].parse().map_err(|_| format!("the run line {l:?}"))?,
                measured,
            });
        } else if l.starts_with("arm ") {
            arm_lines.push(l.to_string());
        } else if let Some(v) = l.strip_prefix("verdict ") {
            verdict_line = Some(v.to_string());
        } else if l.starts_with("credential-reach: ")
            || l.starts_with("run-folder: ")
            || l.starts_with("run-folder of ")
        {
            // Said, not judged (the module text): the totals and the
            // verdict are derived from the run lines alone. Review of the
            // second round's fixes, finding H4-8: a folder line has these
            // two forms (the trial's own folder, and a run's by its name);
            // any other line that begins `run-folder` is an unknown line.
        } else {
            return Err(format!("the receipt line {l:?}"));
        }
    }
    if !legacy {
        let tasks = task_set
            .rsplit_once(" tasks=")
            .and_then(|(_, n)| n.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .ok_or("invalid task count")?;
        let repeats = repeats
            .parse::<u32>()
            .ok()
            .filter(|r| (1..=MAX_REPEATS).contains(r))
            .ok_or("invalid repeat count")?;
        let names: std::collections::HashSet<_> = runs.iter().map(|r| &r.task).collect();
        // paired() also checks uniqueness and the presence of both arms.
        if names.len() != tasks
            || runs.iter().any(|r| !(1..=repeats).contains(&r.repeat))
            || tasks.checked_mul(repeats as usize * ARMS.len()) != Some(runs.len())
        {
            return Err("runs do not cover the declared tasks and repeats".into());
        }
    }
    let t = [totals(&runs, ARMS[0]), totals(&runs, ARMS[1])];
    let want: Vec<String> = ARMS.iter().zip(t).map(|(a, t)| totals_line(a, t)).collect();
    if arm_lines != want {
        return Err("the receipt's totals are not the sums of its runs".to_string());
    }
    let (v, reason) = if legacy {
        verdict(t[0], t[1], exercisable)
    } else {
        paired(&runs, t, exercisable)?
    };
    if verdict_line.as_deref() != Some(&format!("{v}: {reason}")) {
        return Err(format!(
            "the receipt's verdict is not the one its runs give ({v}: {reason})"
        ));
    }
    Ok(Receipt {
        proposal,
        base,
        candidate,
        runner,
        exercisable,
        runs,
        totals: t,
        verdict: v,
        reason,
    })
}

fn template_model(args: &[String]) -> String {
    template_value(args, "--model")
        .unwrap_or("none")
        .to_string()
}

/// `kit trial`: runs both arms in OUT, writes OUT/trial.txt, keeps it in
/// the kit and records the trial. Returns the receipt's verdict line.
///
/// Review of the second round's fixes, finding H4-1: once OUT is taken,
/// every way out closes it and says what the end check found
/// ([`CommandFolder::to_the_end`]).
pub fn trial(req: &TrialRequest) -> Result<(bool, String), String> {
    CommandFolder::to_the_end("kit trial", |folder| trial_in(req, folder))
}

/// [`trial`], with the slot its folder goes into as soon as OUT is taken.
fn trial_in(
    req: &TrialRequest,
    folder: &mut Option<CommandFolder>,
) -> Result<(bool, String), String> {
    check_name("--runner", &req.runner)?;
    if req.repeats == 0 || req.repeats > MAX_REPEATS {
        return Err(format!("--repeats is 1 to {MAX_REPEATS}"));
    }
    let l = ledger(&req.kit)?;
    let p = find(&l, &req.proposal)?.clone();
    if req.runner == p.author {
        return Err(format!(
            "the runner {} wrote this change; its trial is run by someone else",
            req.runner
        ));
    }
    if p.base != l.live {
        return Err(format!(
            "the kit moved since the proposal: its base is {}, and {} is live; a trial runs against the live kit",
            p.base, l.live
        ));
    }
    let (base_tree, base) = open_live(&req.kit)?;
    let (mut cand_tree, _) = stored_proposal(&req.kit, &p)?;
    cand_tree.proposal = None;
    let candidate = manifest_digest(&cand_tree);

    let template = parse_template_settings(&req.template)?;
    if !gives_verifier(&template.args, TEST_COMMAND)
        || !template.args.iter().any(|a| a == "--stall-limit")
    {
        return Err(
            "the template must give --verifier test_command and --stall-limit: every run is judged by its task's gate"
                .to_string(),
        );
    }
    for refused in ["--unjailed-shell", "--no-builtin-tools"] {
        if template.args.iter().any(|a| a == refused) {
            return Err(format!(
                "the template gives {refused}: a trial runs the kit in the jail with the built-in tools"
            ));
        }
    }
    let set = parse_task_set(&req.task_set.1)?;
    let set_dir = set_dir_of(&req.task_set.0)?;
    let gates = check_set(&set, &set_dir, req.repo.as_deref())?;
    // Review finding HC-2: OUT holds every task's text and the children's
    // output, and is this account's own closed directory before the first.
    crate::dispatch::new_or_empty(&req.out, "a trial")?;
    let out = fs::canonicalize(&req.out).map_err(|e| e.to_string())?;
    let folder = folder.insert(CommandFolder::taken(&out)?);
    folder.lead = crate::shell::lead_of(&template.args)?;
    fs::create_dir_all(out.join("tasks"))
        .map_err(|e| format!("cannot create {}: {e}", req.out.display()))?;
    for t in &set.tasks {
        fs::write(out.join("tasks").join(format!("{}.txt", t.name)), &t.text)
            .map_err(|e| e.to_string())?;
    }
    fs::write(out.join("template.txt"), &req.template).map_err(|e| e.to_string())?;
    // Second review, finding HV2-8: each run holds the credential the
    // template names, with the gate's command and the kit's tools beside
    // it; each run's own warning goes to a file under OUT, so it is said
    // once here. The helpers that make the start states do not get it.
    let mut reach = crate::record_lines::Reach::of_template(&template.args);
    reach.gate = true;
    let credentials = reach.variables();
    let reach = crate::record_lines::children_s_reach("kit trial", &reach);
    let started = lay_out_set(
        &out,
        &set,
        &req.task_set.1,
        &gates,
        &set_dir,
        req.repo.as_deref(),
        &credentials,
    )?;
    for (arm, tree, want) in [
        (ARMS[0], &base_tree, base),
        (ARMS[1], &cand_tree, candidate),
    ] {
        if init_tree(&out.join("kits").join(arm), tree)? != want {
            return Err(format!("the {arm} kit was not laid out as {want}"));
        }
    }
    let showing = showing_calls(&base_tree, &cand_tree);

    let mut runs = Vec::new();
    let mut lines = Vec::new();
    for r in 1..=req.repeats {
        for arm in ARMS {
            let mut batch = Vec::new();
            for st in &started {
                let name = format!("{}-{r}", st.name);
                copy_tree(
                    &out.join("start").join(&st.name),
                    &run_folder_of(folder, arm, &name)?.join("work"),
                    st.tree,
                )?;
                let mut args = template.args.clone();
                args.extend([
                    "--out".to_string(),
                    format!("{arm}/{name}"),
                    "--workspace".to_string(),
                    format!("{arm}/{name}/work"),
                    "--workspace-commit".to_string(),
                    st.tree.to_string(),
                    "--executor-label".to_string(),
                    format!("{}/work", st.name),
                    "--gate".to_string(),
                    format!("gates/{}.txt", st.name),
                    "--kit".to_string(),
                    format!("kits/{arm}"),
                    format!("tasks/{}.txt", st.name),
                ]);
                batch.push((name, args));
            }
            let exits = run_cell(
                folder,
                &batch,
                arm,
                req.parallel,
                template.wall_seconds,
                None,
            )?;
            for ((name, _), (st, exit)) in batch.iter().zip(started.iter().zip(exits)) {
                let measured = read_run(&out.join(arm).join(name)).and_then(|(log, store)| {
                    let m = measure(&log)?;
                    let (calls, changed_calls) = calls_of(&log, &store, &showing)?;
                    Ok(Measured {
                        head: log.head(),
                        passed: m.passed,
                        tokens: m.tokens,
                        calls,
                        changed_calls,
                    })
                });
                let line = RunLine {
                    arm: arm.to_string(),
                    task: st.name.clone(),
                    repeat: r,
                    measured,
                };
                lines.push(run_line(&line, exit));
                runs.push(line);
            }
        }
    }
    let t = [totals(&runs, ARMS[0]), totals(&runs, ARMS[1])];
    let (v, reason) = paired(&runs, t, !showing.is_empty())?;
    let mut text = format!(
        "{RECEIPT_HEADER}\nproposal {}\nbase {base}\ncandidate {candidate}\nrunner {}\nmodel {}\ntemplate sha256={}\ntask-set sha256={} tasks={}\nrepeats {}\nchanged {}\n",
        p.digest,
        req.runner,
        template_model(&template.args),
        sha256(&req.template),
        set.digest,
        set.tasks.len(),
        req.repeats,
        if showing.is_empty() {
            "none".to_string()
        } else {
            showing.tools().join(" ")
        },
    );
    for l in &lines {
        text.push_str(l);
        text.push('\n');
    }
    for (a, t) in ARMS.iter().zip(t) {
        text.push_str(&totals_line(a, t));
        text.push('\n');
    }
    text.push_str(&format!("verdict {v}: {reason}\n"));
    // Second review, findings HV2-8 and HV2-4: who can read the runs'
    // credential, the runs' folders that had to be closed, and the trial's
    // own folder, looked at again before the receipt is written (a run's
    // command can open it; a jail does not govern a mode). Finding H4-1:
    // the lines kept when OUT was closed before a run stand before the end
    // check's line.
    let (own_lines, unkept) = folder.at_the_end();
    text.push_str(&reach);
    text.push_str(folder.children());
    text.push_str(&own_lines);
    // The receipt is read back by the same rules `kit verify` uses.
    let read = parse_receipt(&text)?;
    debug_assert_eq!(read.verdict, v);
    write_durable(&folder.way()?.join("trial.txt"), text.as_bytes())?;
    folder.recorded();
    if let Some(unkept) = unkept {
        return Err(format!(
            "{}; the receipt is in that folder and is not recorded in the kit",
            unkept.error("the trial's folder", "trial.txt")
        ));
    }
    let d = sha256(text.as_bytes());
    write_durable(
        &req.kit.join("evidence").join(d.to_string()),
        text.as_bytes(),
    )?;
    // The ledger may have moved while the arms ran.
    let now = ledger(&req.kit)?;
    if now.live != base {
        return Err(format!(
            "the kit's live version moved from {base} to {} during the trial; the receipt is at {} and is not recorded",
            now.live,
            out.join("trial.txt").display()
        ));
    }
    append(
        &req.kit,
        format!(
            "kind trial\nproposal {}\nbase {base}\nrunner {}\ntrial-file {d}\nverdict {v}",
            p.digest, req.runner
        ),
    )?;
    let (s, tl) = entries(&cand_tree);
    Ok((
        v == "worthy",
        format!(
            "trial: {d}\ncandidate: {candidate} (skills={} tools={})\n{}\n{}\nverdict {v}: {reason}",
            s.len(),
            tl.len(),
            totals_line(ARMS[0], t[0]),
            totals_line(ARMS[1], t[1])
        ),
    ))
}

/// `kit trial KIT PROPOSAL OPTIONS...`; exit 0 when worthy, 3 when the
/// receipt was recorded and is not, 1 when refused, 2 on a usage error.
pub fn trial_command(kit: &str, proposal: &str, rest: &[&str]) -> std::process::ExitCode {
    use std::process::ExitCode;
    let usage = |why: &str| {
        eprintln!("om-loop kit trial: {why}\nusage: om-loop kit trial KIT PROPOSAL --runner NAME --template FILE --task-set FILE --out OUT [--repo DIR] [--repeats N] [--parallel N]");
        ExitCode::from(2)
    };
    let (mut runner, mut template, mut set, mut out, mut repo) = (None, None, None, None, None);
    let (mut repeats, mut parallel) = (1u32, 1usize);
    let mut i = 0;
    while i < rest.len() {
        let Some(v) = rest.get(i + 1) else {
            return usage(&format!("{} needs a value", rest[i]));
        };
        match rest[i] {
            "--runner" => runner = Some(v.to_string()),
            "--template" => template = Some(PathBuf::from(v)),
            "--task-set" => set = Some(PathBuf::from(v)),
            "--out" => out = Some(PathBuf::from(v)),
            "--repo" => repo = Some(PathBuf::from(v)),
            "--repeats" => match v.parse() {
                Ok(n) => repeats = n,
                Err(_) => return usage("--repeats is a number"),
            },
            "--parallel" => match v.parse() {
                Ok(n) if n >= 1 => parallel = n,
                _ => return usage("--parallel is a number from 1"),
            },
            o => return usage(&format!("unknown option {o}")),
        }
        i += 2;
    }
    let (Some(runner), Some(template), Some(set), Some(out)) = (runner, template, set, out) else {
        return usage("--runner, --template, --task-set and --out are required");
    };
    let read = |p: &PathBuf, what: &str| {
        fs::read(p).map_err(|e| format!("cannot read the {what} {}: {e}", p.display()))
    };
    let req = match (read(&template, "template"), read(&set, "task set")) {
        (Ok(t), Ok(s)) => TrialRequest {
            kit: PathBuf::from(kit),
            proposal: proposal.to_string(),
            runner,
            template: t,
            task_set: (set, s),
            repo,
            out,
            repeats,
            parallel,
        },
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("om-loop kit trial: {e}");
            return ExitCode::from(1);
        }
    };
    match trial(&req) {
        Ok((worthy, text)) => {
            println!("{text}");
            if worthy {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(3)
            }
        }
        Err(e) => {
            eprintln!("om-loop kit trial: {e}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use om_harness::ir::harness_loop::CallRef;

    #[test]
    fn the_receipt_names_the_model_the_runs_use() {
        let args = ["--model", "first", "--model", "second"].map(str::to_string);
        assert_eq!(template_model(&args), "second");
    }

    fn t(passed: u32, tokens: u64, changed_calls: u32, no_record: u32) -> Totals {
        Totals {
            runs: 2,
            passed,
            tokens,
            changed_calls,
            no_record,
        }
    }

    #[test]
    fn the_verdict_needs_records_an_exercised_change_and_a_measured_gain() {
        assert_eq!(verdict(t(0, 10, 0, 0), t(1, 10, 1, 0), true).0, "worthy");
        assert_eq!(verdict(t(1, 100, 0, 0), t(1, 90, 1, 0), true).0, "worthy");
        // Equal and no cheaper, worse, or none passed on fewer tokens.
        assert_eq!(verdict(t(1, 90, 0, 0), t(1, 90, 1, 0), true).0, "unworthy");
        assert_eq!(verdict(t(2, 90, 0, 0), t(1, 10, 1, 0), true).0, "unworthy");
        assert_eq!(verdict(t(0, 90, 0, 0), t(0, 10, 1, 0), true).0, "unworthy");
        // Never called: unworthy whatever the gates say.
        assert_eq!(verdict(t(0, 10, 0, 0), t(2, 10, 0, 0), true).0, "unworthy");
        // A removal has nothing to call.
        assert_eq!(verdict(t(0, 10, 0, 0), t(1, 10, 0, 0), false).0, "worthy");
        // A run with no record voids the trial.
        assert_eq!(verdict(t(0, 10, 0, 1), t(2, 10, 2, 0), true).0, "void");
        let none = Totals::default();
        assert_eq!(verdict(none, none, true).0, "void");
    }

    fn tree(files: &[(&str, &str)]) -> Tree {
        Tree {
            files: files
                .iter()
                .map(|(p, b)| (p.to_string(), b.as_bytes().to_vec()))
                .collect(),
            proposal: None,
        }
    }

    /// Each call as the tool, and after a space the entry it must name.
    fn showing(base: &Tree, cand: &Tree) -> Vec<String> {
        let calls = showing_calls(base, cand).0.into_iter();
        calls
            .map(|(tool, entry)| entry.map_or(tool.clone(), |e| format!("{tool} {e}")))
            .collect()
    }

    /// A pack is loaded by `load_pack`, never by its own name: under its own
    /// name a change to a pack alone was never exercised, so no such change
    /// could pass a trial. A skill in a pack is shown by loading that pack.
    #[test]
    fn a_changed_pack_and_a_skill_in_a_pack_are_shown_by_loading_that_pack() {
        let pack = |name: &str, body: &str| {
            format!("---\nname: {name}\ndescription: Beams.\nskills: beams\n---\n{body}\n")
        };
        let (one, two) = (pack("steel", "Use steel."), pack("steel", "Check units."));
        let other = pack("timber", "Use wood.").replace("beams\n---", "loose\n---");
        let kit = |pack: &str, beams: &str, alone: &str| {
            tree(&[
                ("packs/steel/PACK.md", pack),
                ("packs/timber/PACK.md", &other),
                ("skills/alone/SKILL.md", alone),
                ("skills/beams/SKILL.md", beams),
                ("skills/loose/SKILL.md", "x"),
                ("tools/span/TOOL.md", "s"),
            ])
        };
        let base = kit(&one, "x", "x");
        assert_eq!(showing(&base, &kit(&two, "x", "x")), ["load_pack steel"]);
        assert_eq!(
            showing(&base, &kit(&one, "y", "x")),
            ["load_pack steel", "skill beams"]
        );
        assert_eq!(showing(&base, &kit(&one, "x", "y")), ["skill alone"]);
        assert!(showing_calls(&base, &base).is_empty());
        // A new pack over an old kit, and packs removed whole.
        let without = tree(&[
            ("skills/alone/SKILL.md", "x"),
            ("skills/beams/SKILL.md", "x"),
            ("skills/loose/SKILL.md", "x"),
            ("tools/span/TOOL.md", "s"),
        ]);
        assert_eq!(
            showing(&without, &base),
            ["load_pack steel", "load_pack timber"]
        );
        assert_eq!(showing_calls(&without, &base).tools(), ["load_pack"]);
        assert!(showing_calls(&base, &without).is_empty());
    }

    /// A call that loads another skill or pack shows nothing of the change.
    #[test]
    fn a_call_shows_the_change_only_when_it_names_the_changed_entry() {
        let call = |tool: &str, values: &[(&str, &str)]| {
            let values = values
                .iter()
                .map(|(k, v)| (k.as_bytes().to_vec(), ArgValue::Str(v.as_bytes().to_vec())))
                .collect();
            let call = CallRef {
                id: b"c1".to_vec(),
                name: tool.as_bytes().to_vec(),
                raw_arguments: b"{}".to_vec(),
            };
            let args = CallArgs::Parsed {
                values,
                forward: b"{}".to_vec(),
            };
            (sha256(tool.as_bytes()), NativeCall { call, args })
        };
        let entries = [("load_pack", Some("steel")), ("span", None)];
        let showing = ShowingCalls(
            entries
                .iter()
                .map(|(t, e)| (t.to_string(), e.map(str::to_string)))
                .collect(),
        );
        let shows = |(tool, call): (Digest32, NativeCall)| showing.has(tool, &call);
        assert!(shows(call("load_pack", &[("name", "steel")])));
        assert!(!shows(call("load_pack", &[("name", "timber")])));
        assert!(!shows(call("load_pack", &[("other", "steel")])));
        assert!(!shows(call("load_pack", &[])));
        assert!(!shows(call("skill", &[("name", "steel")])));
        assert!(shows(call("span", &[("name", "anything")])));
        assert!(shows(call("span", &[])));
    }

    #[test]
    fn the_changed_entries_are_named_as_their_calls_are() {
        let base = tree(&[
            ("skills/a/SKILL.md", "x"),
            ("tools/keep/TOOL.md", "k"),
            ("tools/keep/run", "k"),
            ("tools/gone/TOOL.md", "g"),
            ("tools/gone/run", "g"),
        ]);
        let cand = tree(&[
            ("skills/a/SKILL.md", "y"),
            ("tools/keep/TOOL.md", "k"),
            ("tools/keep/run", "k"),
            ("tools/new/TOOL.md", "n"),
            ("tools/new/run", "n"),
        ]);
        assert_eq!(showing(&base, &cand), ["new", "skill a"]);
        // A file dropped from a tool that stays changes the tool.
        let without_a_file = tree(&[
            ("skills/a/SKILL.md", "x"),
            ("tools/keep/TOOL.md", "k"),
            ("tools/gone/TOOL.md", "g"),
            ("tools/gone/run", "g"),
        ]);
        assert_eq!(showing(&base, &without_a_file), ["keep"]);
        // Removing a tool only: nothing to call.
        let only_removed = tree(&[
            ("skills/a/SKILL.md", "x"),
            ("tools/keep/TOOL.md", "k"),
            ("tools/keep/run", "k"),
        ]);
        assert!(showing_calls(&base, &only_removed).is_empty());
    }

    #[test]
    fn two_gains_do_not_hide_a_lost_pass() {
        let mut runs = Vec::new();
        for repeat in 1..=3 {
            for arm in ARMS {
                let passed = (arm == ARMS[0]) == (repeat == 1);
                runs.push(RunLine {
                    arm: arm.into(),
                    task: "beam".into(),
                    repeat,
                    measured: Ok(Measured {
                        head: Digest32([5; 32]),
                        passed,
                        tokens: 20,
                        calls: 1,
                        changed_calls: 1,
                    }),
                });
            }
        }
        let t = ARMS.map(|arm| totals(&runs, arm));
        assert_eq!(verdict(t[0], t[1], true).0, "worthy");
        let (decision, why) = paired(&runs, t, true).unwrap();
        assert_eq!(decision, "unworthy");
        assert!(why.contains("beam/1"));
        runs[2].repeat = 1;
        assert!(paired(&runs, t, true).unwrap_err().contains("duplicate"));
    }

    /// A receipt up to its verdict line: one run of each arm, and the
    /// totals those runs give.
    fn one_run_of_each_arm() -> String {
        let d = Digest32([5; 32]);
        let mut text = format!(
            "{RECEIPT_HEADER}\nproposal {d}\nbase {d}\ncandidate {d}\nrunner r\nmodel m\ntemplate sha256={d}\ntask-set sha256={d} tasks=1\nrepeats 1\nchanged greet\n"
        );
        text.push_str(&format!(
            "run baseline t1 1 exit=3 head={d} passed=no tokens=30 calls=1 changed_calls=0\n"
        ));
        text.push_str(&format!(
            "run candidate t1 1 exit=0 head={d} passed=yes tokens=20 calls=1 changed_calls=1\n"
        ));
        text.push_str("arm baseline runs=1 passed=0 tokens=30 changed_calls=0 no_record=0\n");
        text.push_str("arm candidate runs=1 passed=1 tokens=20 changed_calls=1 no_record=0\n");
        text
    }

    /// The verdict the runs of [`one_run_of_each_arm`] give.
    const WORTHY: &str = "verdict worthy: the candidate passed 1 gates, the baseline 0\n";

    #[test]
    fn a_receipt_whose_lines_disagree_with_its_runs_is_refused() {
        let text = one_run_of_each_arm();
        let good = format!("{text}{WORTHY}");
        assert_eq!(parse_receipt(&good).unwrap().verdict, "worthy");
        for edited in [
            good.replace("repeats 1", "repeats 2"),
            good.replace("tasks=1", "tasks=2"),
        ] {
            assert!(parse_receipt(&edited).unwrap_err().contains("cover"));
        }
        let old = good.replace(RECEIPT_HEADER, LEGACY_HEADER);
        assert_eq!(parse_receipt(&old).unwrap().verdict, "worthy");
        // A verdict line that its runs do not give.
        let bad = format!("{text}verdict worthy: because\n");
        assert!(parse_receipt(&bad).unwrap_err().contains("verdict"));
        // A run line edited to pass: the totals no longer sum.
        let edited = good.replace("passed=no tokens=30", "passed=yes tokens=30");
        assert!(parse_receipt(&edited).unwrap_err().contains("sums"));
    }

    /// Review of the second round's fixes, finding H4-8. The reader took
    /// every line that began `run-folder` for a line about a folder. It
    /// takes the two forms such a line has, and refuses any other as it
    /// refuses a line it does not know. The control is the receipt with no
    /// such line.
    #[test]
    fn a_receipt_takes_the_two_forms_of_a_folder_line_and_no_other() {
        let good = format!("{}{WORTHY}", one_run_of_each_arm());
        assert_eq!(parse_receipt(&good).unwrap().verdict, "worthy");
        for said in [
            crate::record_lines::OPENED_BEFORE_A_RUN,
            "run-folder of baseline/t1-1: NOT closed to other accounts: why\n",
            "credential-reach: --api-key-env K: held\n",
        ] {
            let read = parse_receipt(&format!("{good}{said}"));
            assert_eq!(read.map(|r| r.verdict), Ok("worthy"), "{said}");
        }
        for unknown in [
            "run-folderX: opened to other accounts",
            "run-folder",
            "run-folders of baseline/t1-1: opened",
            "run-folder-of baseline/t1-1: opened",
        ] {
            assert_eq!(
                parse_receipt(&format!("{good}{unknown}\n")).map(|r| r.verdict),
                Err(format!("the receipt line {unknown:?}"))
            );
        }
    }
}
