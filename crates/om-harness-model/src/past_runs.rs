//! `om-loop past-runs`: what the governor learns from (packet GOV-ACT,
//! ONE_MIND.md §8.4.57), and what a reset trigger would have cost there.
//!
//! ```text
//! om-loop past-runs --out FILE [--cached-price-permille N]
//!                   --run DIR [--accept FILE] [--run DIR [--accept FILE]]...
//! om-loop past-runs --check FILE --window N --trigger-permille N
//!                   --budget-permille N --max-output-tokens N
//!                   [--file-budget-permille N] [--cached-price-permille N]
//! ```
//!
//! `--check` says what the governor would have done over the file itself:
//! run by run in the file's order, the trigger is chosen from the runs before
//! it and its cost there is set against the plan's own trigger's.
//!
//! A run is read as `om-loop mind enrol` reads it: its chain is verified and
//! replayed, and only a run that ended in an accepted `finish` its verifier
//! (or an outside acceptance record) passed is taken. The rest are counted
//! and left out, so a run that was cheap because it failed teaches nothing.
//! A run its own governor acted on is read only if that choice is the one its
//! past runs give ([`crate::regulate::verify_acting`]).
//! That the runs are of the model and the kind of task about to run is the
//! caller's claim.
//!
//! Of each turn the file keeps three numbers: the prompt and completion
//! tokens the endpoint reported, and how much of what the run had already
//! read it used again from that turn on. That last one is an estimate: a
//! tool result counts when a later call names a file the result's call named,
//! at the harness's bytes per token and at most the plan's clip.
//!
//! [`PastRuns::price`] is the learning rule. For one trigger it runs every
//! past run again on paper, with its own turns and its own growth, resetting
//! where the trigger says, and returns the mean input cost of a run: tokens
//! the endpoint has to read anew at full price, tokens still in its prefix
//! cache at the file's price for them. A reset is charged the report and a
//! graph policy's pinned files, each at its full budget, the turn that reads
//! the report back, the loss of the cached prefix, and reading again what the
//! run still needed. What it does not know is whether a run would
//! have made other turns with a shorter context, or worse work: only live
//! runs can show that.
//!
//! Provenance: written in this repository (2026-12-25, packet GOV-ACT). No
//! source file is carried.

use crate::enrol::{accepted, Refusal};
use om_harness::agent::{trigger_steps, LoopOption};
use om_harness::ir::harness::{Digest32, Ended};
use om_harness::ir::harness_loop::{
    ArgValue, CallArgs, Disposition, EntryKind, LoopPlan, ModelReply, REPORT_BYTES_PER_TOKEN,
};
use om_harness::{sha256, DeliverableStore, LoopLog};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "usage: om-loop past-runs --out FILE [--cached-price-permille N] --run DIR [--accept FILE] [--run DIR ...]\n       om-loop past-runs --check FILE --window N --trigger-permille N --budget-permille N --max-output-tokens N [--file-budget-permille N] [--cached-price-permille N]";
const MAGIC: &str = "om-past-runs 1";

/// The most bytes of a past-runs file that are read. The 69 runs of corpus c3
/// take 36 KiB.
pub const MAX_PAST_RUNS_BYTES: u64 = 16 << 20;

/// Fewest past runs a governor may act on. On the 69 accepted sessions of
/// corpus c3 a trigger learned from 4 runs cost held-out runs at most 1.7
/// points more than one learned from 34 (evidence/harness/governor-acting,
/// rules.txt).
pub const MIN_RUNS: usize = 4;

/// A cached prompt token's price, in thousandths of one read anew, when the
/// caller names none: a tenth, the dearest reset of the usual prices.
pub const DEFAULT_CACHED_PRICE_PERMILLE: u16 = 100;

/// One turn of a past run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PastTurn {
    pub prompt: u32,
    pub completion: u32,
    /// Tokens read before this turn that the run used at it or later.
    pub again: u32,
}

/// One accepted past run, named by its chain's head.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PastRun {
    pub head: Digest32,
    pub turns: Vec<PastTurn>,
}

/// The past runs a governor prices its options from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PastRuns {
    pub cached_price_permille: u16,
    pub runs: Vec<PastRun>,
}

/// What a reset costs under the plan that is about to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResetCost {
    /// The report's token budget.
    pub report: u64,
    /// The token budget of the files a graph policy pins, 0 without one.
    pub files: u64,
    /// The plan's output allowance, which the trigger counts.
    pub output: u64,
    /// The plan's resets are lean: the next one waits until the context holds
    /// twice what the last one dropped. (A lean reset the window's end forces before
    /// that is not priced.)
    pub lean: bool,
}

impl ResetCost {
    pub fn of(plan: &LoopPlan, window: u32) -> ResetCost {
        let parts = plan.parts();
        let report = parts.policy.reset.as_ref().map_or(0, |r| r.budget_permille);
        let files = parts.policy.graph.map_or(0, |g| g.file_budget_permille);
        let of = |permille: u16| u64::from(window) * u64::from(permille) / 1000;
        ResetCost {
            report: of(report),
            files: of(files),
            output: u64::from(parts.sampling.max_output_tokens),
            lean: parts.policy.lean_reset,
        }
    }
}

impl PastRun {
    /// The run's input cost in thousandths of a token, had it reset whenever
    /// its next request with the output allowance passed `trigger` tokens.
    /// In 128 bits, which counts of 32 bits and one `u64` budget a turn
    /// cannot overflow.
    fn cost(&self, trigger: u64, cached_price: u16, reset: ResetCost) -> u128 {
        let Some(first) = self.turns.first() else {
            return 0;
        };
        let price = u128::from(cached_price);
        let base = u128::from(first.prompt);
        let filled = u128::from(reset.report) + u128::from(reset.files);
        let (mut context, mut cached, mut total) = (base, 0u128, 0u128);
        // What the last reset dropped, 0 before the first.
        let mut dropped = 0u128;
        let mut before: Option<&PastTurn> = None;
        for turn in &self.turns {
            if let Some(before) = before {
                let used = context + u128::from(before.completion);
                context += u128::from(turn.prompt.saturating_sub(before.prompt));
                // The loop may reset once a turn after the last readback has
                // completed. Every turn here is one, so none is left out.
                let grown = !reset.lean || used >= 2 * dropped;
                if grown && used + u128::from(reset.output) > u128::from(trigger) {
                    // The turn that reads the report back, then this turn
                    // with the report and what the run still needed.
                    total += price * base + 1000 * filled;
                    cached = base + filled;
                    dropped = used;
                    context = cached + u128::from(turn.again).min(context.saturating_sub(base));
                }
            }
            let hit = cached.min(context);
            total += price * hit + 1000 * (context - hit);
            cached = context;
            before = Some(turn);
        }
        total
    }
}

impl PastRuns {
    /// The mean input cost of a past run under `trigger` tokens, in tokens.
    /// Refuses one that no count of 64 bits holds.
    pub fn price(&self, trigger: u64, reset: ResetCost) -> Result<u64, String> {
        let total: u128 = self
            .runs
            .iter()
            .map(|r| r.cost(trigger, self.cached_price_permille, reset))
            .sum();
        let mean = total / 1000 / (self.runs.len() as u128).max(1);
        u64::try_from(mean).map_err(|_| {
            format!("past runs: a price is past 64 bits (trigger={trigger}, mean={mean})")
        })
    }

    /// The digest of [`PastRuns::encode`]'s text, which a version 23 plan
    /// names.
    pub fn digest(&self) -> Digest32 {
        sha256(self.encode().as_bytes())
    }

    pub fn encode(&self) -> String {
        let mut t = format!(
            "{MAGIC}\ncached_price_permille {}\n",
            self.cached_price_permille
        );
        for r in &self.runs {
            let _ = writeln!(t, "run {} {}", r.head, r.turns.len());
            for u in &r.turns {
                let _ = writeln!(t, "{} {} {}", u.prompt, u.completion, u.again);
            }
        }
        t
    }

    /// Reads [`PastRuns::encode`]'s text, and only that: the same bytes come
    /// back out, each run is there once, none is empty.
    pub fn decode(text: &str) -> Result<PastRuns, String> {
        let mut lines = text.lines().enumerate().map(|(i, l)| (i + 1, l));
        let bad = |n: usize, what: &str| format!("past runs: {what} (line={n})");
        if lines.next().map(|(_, l)| l) != Some(MAGIC) {
            return Err(bad(1, "not a past-runs file of version 1"));
        }
        let price = lines
            .next()
            .and_then(|(_, l)| l.strip_prefix("cached_price_permille "))
            .and_then(|v| v.parse::<u16>().ok())
            .filter(|v| *v <= 1000)
            .ok_or_else(|| bad(2, "no cached price in 0 ..= 1000"))?;
        let (mut runs, mut heads) = (Vec::new(), BTreeSet::new());
        while let Some((n, line)) = lines.next() {
            let mut f = line
                .strip_prefix("run ")
                .ok_or_else(|| bad(n, "a run line is expected"))?
                .split(' ');
            let head = om_mind::command::parse_digest("run", f.next().unwrap_or(""))
                .map_err(|e| bad(n, &e))?;
            let count: usize = f
                .next()
                .and_then(|c| c.parse().ok())
                .filter(|c| *c > 0)
                .ok_or_else(|| bad(n, "a run has no turns"))?;
            if !heads.insert(head) {
                return Err(bad(n, "a run is given twice"));
            }
            let mut turns = Vec::new();
            for _ in 0..count {
                let (n, line) = lines.next().ok_or_else(|| bad(n, "a run is cut short"))?;
                let v: Vec<u32> = line.split(' ').filter_map(|x| x.parse().ok()).collect();
                let [prompt, completion, again] = v[..] else {
                    return Err(bad(n, "a turn is not three counts"));
                };
                turns.push(PastTurn {
                    prompt,
                    completion,
                    again,
                });
            }
            runs.push(PastRun { head, turns });
        }
        let me = PastRuns {
            cached_price_permille: price,
            runs,
        };
        if me.encode() != text {
            return Err("past runs: the file is not its own canonical text".to_string());
        }
        Ok(me)
    }

    pub fn read(path: &Path) -> Result<PastRuns, String> {
        let bad = |e: std::io::Error| format!("past runs: {e} (file={})", path.display());
        let mut text = String::new();
        std::fs::File::open(path)
            .map_err(bad)?
            .take(MAX_PAST_RUNS_BYTES + 1)
            .read_to_string(&mut text)
            .map_err(bad)?;
        if text.len() as u64 > MAX_PAST_RUNS_BYTES {
            return Err(format!(
                "past runs: the file is past {MAX_PAST_RUNS_BYTES} bytes (file={})",
                path.display()
            ));
        }
        PastRuns::decode(&text)
    }

    /// Writes the file, which must be new: nothing that stands at the name,
    /// a link to a file not there included, is written through.
    pub fn write_new(&self, path: &Path) -> Result<(), String> {
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .and_then(|mut f| f.write_all(self.encode().as_bytes()))
            .map_err(|e| format!("past runs: {e} (file={})", path.display()))
    }
}

/// The file names in a call's text: runs of name characters that end in a
/// source or text extension, from the workspace root when the text says so.
fn files(text: &str, into: &mut BTreeSet<String>) {
    const ENDS: [&str; 10] = [
        "rs", "toml", "md", "py", "sh", "txt", "json", "metal", "cpp", "h",
    ];
    for word in text.split(|c: char| !(c.is_ascii_alphanumeric() || "_./-".contains(c))) {
        let word = word.trim_end_matches('.');
        if word
            .rsplit_once('.')
            .is_some_and(|(stem, end)| !stem.is_empty() && ENDS.contains(&end))
        {
            let word = word.rsplit("/repo/").next().unwrap_or(word);
            into.insert(word.trim_start_matches("./").to_string());
        }
    }
}

/// The turns of a verified run.
fn turns_of<S: DeliverableStore>(
    plan: &LoopPlan,
    log: &LoopLog,
    store: &S,
) -> Result<Vec<PastTurn>, String> {
    let clip = u64::from(plan.parts().result_clip_bytes);
    let mut turns = Vec::new();
    // Per turn, each call's files and the tokens its result put in context.
    let mut calls: Vec<Vec<(BTreeSet<String>, u64)>> = Vec::new();
    for entry in log.entries() {
        let EntryKind::Turn(t) = &entry.body().kind else {
            continue;
        };
        let Some(record) = &t.reply else { continue };
        let bytes = store
            .get(&record.digest)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("the store does not hold turn {}'s reply", t.turn))?;
        let reply = ModelReply::decode(&bytes).map_err(|e| e.to_string())?;
        let mut made = Vec::new();
        for (call, asked) in t.calls.iter().zip(&reply.calls) {
            let mut named = BTreeSet::new();
            if let CallArgs::Parsed { values, .. } = &asked.args {
                for (_, v) in values {
                    if let ArgValue::Str(s) = v {
                        files(&String::from_utf8_lossy(s), &mut named);
                    }
                }
            }
            let tokens = match &call.disposition {
                Disposition::Ran {
                    ended: Ended::Exited(_),
                    output,
                    ..
                } => {
                    let held = store.get(output).map_err(|e| e.to_string())?;
                    let len = held.map_or(0, |b| b.len() as u64);
                    len.min(clip) / REPORT_BYTES_PER_TOKEN
                }
                _ => 0,
            };
            made.push((named, tokens));
        }
        calls.push(made);
        turns.push(PastTurn {
            prompt: record.usage.prompt_tokens,
            completion: record.usage.completion_tokens,
            again: 0,
        });
    }
    // The last turn that names each file.
    let mut last_named: BTreeMap<&str, usize> = BTreeMap::new();
    for (i, made) in calls.iter().enumerate() {
        for file in made.iter().flat_map(|(f, _)| f) {
            last_named.insert(file, i);
        }
    }
    // The latest result about each file, as (turn, call).
    let mut held: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for (i, (turn, made)) in turns.iter_mut().zip(&calls).enumerate() {
        // Those about a file this turn or a later one names, each once.
        let kept: BTreeSet<_> = held
            .iter()
            .filter(|(file, _)| last_named.get(*file).is_some_and(|last| *last >= i))
            .map(|(_, at)| *at)
            .collect();
        let tokens: u64 = kept.iter().map(|(j, k)| calls[*j][*k].1).sum();
        turn.again = u32::try_from(tokens).unwrap_or(u32::MAX);
        for (k, (named, tokens)) in made.iter().enumerate() {
            if *tokens >= 100 {
                held.extend(named.iter().map(|f| (f.as_str(), (i, k))));
            }
        }
    }
    Ok(turns)
}

/// Reads one run folder; `Ok(None)` for a run that was not accepted, which
/// is also what an acceptance record that holds a failed check says.
pub fn past_run(run_dir: &Path, accept: Option<&[u8]>) -> Result<Option<PastRun>, String> {
    if accept.is_some_and(|r| r.split(|b| *b == b'\n').any(|l| l.starts_with(b"FAIL "))) {
        return Ok(None);
    }
    let (plan, log, store) = match accepted(run_dir, accept) {
        Ok(run) => run,
        Err(Refusal::NotKnowledge(_)) => return Ok(None),
        Err(Refusal::Fault(why)) => return Err(why),
    };
    let turns = turns_of(&plan, &log, &store)?;
    if turns.is_empty() {
        return Err("an accepted run holds no reply".to_string());
    }
    Ok(Some(PastRun {
        head: log.head(),
        turns,
    }))
}

/// The trigger of least price, the first of equals: what om-regulator's
/// acting decision takes, for [`check`].
fn choose(past: &PastRuns, reset: ResetCost, options: &[LoopOption]) -> Result<LoopOption, String> {
    let mut best: Option<(u64, LoopOption)> = None;
    for o in options {
        let cost = past.price(o.tokens, reset)?;
        if best.is_none_or(|(c, _)| cost < c) {
            best = Some((cost, *o));
        }
    }
    best.map(|(_, o)| o)
        .ok_or_else(|| "no trigger to choose".to_string())
}

fn check(rest: &[String]) -> Result<Vec<String>, String> {
    let (mut file, mut nums) = (None, [None::<u32>; 6]);
    let mut it = rest.iter();
    while let Some(flag) = it.next() {
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        let slot = match flag.as_str() {
            "--check" => {
                file = Some(PathBuf::from(value));
                continue;
            }
            "--window" => 0,
            "--trigger-permille" => 1,
            "--budget-permille" => 2,
            "--max-output-tokens" => 3,
            "--cached-price-permille" => 4,
            "--file-budget-permille" => 5,
            other => return Err(format!("unknown flag {other}\n{USAGE}")),
        };
        nums[slot] = Some(value.parse().map_err(|_| format!("{flag} is a count"))?);
    }
    let (Some(file), [Some(window), Some(trigger), Some(budget), Some(output), price, files]) =
        (file, nums)
    else {
        return Err(USAGE.to_string());
    };
    let permille = |v: u32, what: &str| {
        u16::try_from(v)
            .ok()
            .filter(|v| *v <= 1000)
            .ok_or_else(|| format!("{what} is 0 to 1000"))
    };
    let mut past = PastRuns::read(&file)?;
    if let Some(p) = price {
        past.cached_price_permille = permille(p, "--cached-price-permille")?;
    }
    permille(budget, "--budget-permille")?;
    let files = files.unwrap_or(0);
    permille(files, "--file-budget-permille")?;
    let options = trigger_steps(
        window,
        permille(trigger, "--trigger-permille")?,
        budget + files,
        output,
    );
    let plans = *options.first().ok_or("no trigger to choose")?;
    let reset = ResetCost {
        report: u64::from(window) * u64::from(budget) / 1000,
        files: u64::from(window) * u64::from(files) / 1000,
        output: u64::from(output),
        lean: true,
    };
    let price = past.cached_price_permille;
    let mut lines = Vec::new();
    let (mut acted, mut kept, mut dearer, mut worst) = (0u128, 0u128, 0usize, 0u128);
    for i in MIN_RUNS..past.runs.len() {
        let before = PastRuns {
            cached_price_permille: past.cached_price_permille,
            runs: past.runs[..i].to_vec(),
        };
        let chosen = choose(&before, reset, &options)?;
        let a = past.runs[i].cost(chosen.tokens, price, reset);
        let b = past.runs[i].cost(plans.tokens, price, reset);
        acted += a;
        kept += b;
        dearer += usize::from(a > b);
        worst = worst.max(a * 1000 / b.max(1));
        lines.push(format!(
            "run={i} chosen_permille={} cost={} plans_cost={}",
            chosen.value,
            a / 1000,
            b / 1000
        ));
    }
    for o in &options {
        lines.push(format!(
            "trigger_permille={} tokens={} mean_cost={}",
            o.value,
            o.tokens,
            past.price(o.tokens, reset)?
        ));
    }
    lines.push(format!(
        "check: cached_price_permille={price} report={} files={} runs={} cost_permille_of_plans={} dearer_runs={dearer} worst_run_permille={worst}",
        reset.report,
        reset.files,
        past.runs.len().saturating_sub(MIN_RUNS),
        acted * 1000 / kept.max(1),
    ));
    Ok(lines)
}

fn run(rest: &[String]) -> Result<Vec<String>, String> {
    if rest.first().is_some_and(|f| f == "--check") {
        return check(rest);
    }
    let mut out: Option<PathBuf> = None;
    let mut price = DEFAULT_CACHED_PRICE_PERMILLE;
    let mut asked: Vec<(PathBuf, Option<PathBuf>)> = Vec::new();
    let mut it = rest.iter();
    while let Some(flag) = it.next() {
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--out" => out = Some(value.into()),
            "--cached-price-permille" => {
                price = value
                    .parse()
                    .ok()
                    .filter(|v| *v <= 1000)
                    .ok_or("--cached-price-permille is 0 to 1000")?;
            }
            "--run" => asked.push((value.into(), None)),
            "--accept" => match asked.last_mut() {
                Some((_, slot @ None)) => *slot = Some(value.into()),
                _ => return Err("--accept follows the --run it is about, once".to_string()),
            },
            other => return Err(format!("unknown flag {other}\n{USAGE}")),
        }
    }
    let out = out.ok_or_else(|| format!("--out is required\n{USAGE}"))?;
    if std::fs::symlink_metadata(&out).is_ok() {
        return Err(format!("the file exists already (file={})", out.display()));
    }
    // Each run is read and replayed on its own; the order kept is the
    // caller's.
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let next = std::sync::atomic::AtomicUsize::new(0);
    /// What one run gave: itself, nothing (not accepted), or why it failed.
    type Read = Result<Option<PastRun>, String>;
    let read = std::sync::Mutex::new(vec![None::<Read>; asked.len()]);
    std::thread::scope(|s| {
        for _ in 0..workers.min(asked.len()) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((dir, accept)) = asked.get(i) else {
                    return;
                };
                let got = accept
                    .as_ref()
                    .map(|p| std::fs::read(p).map_err(|e| format!("{e} (file={})", p.display())))
                    .transpose()
                    .and_then(|record| past_run(dir, record.as_deref()))
                    .map_err(|e| format!("{e} (run={})", dir.display()));
                if let Ok(mut slots) = read.lock() {
                    slots[i] = Some(got);
                }
            });
        }
    });
    let read = read.into_inner().map_err(|_| "a reader stopped")?;
    let (mut runs, mut left) = (Vec::new(), 0usize);
    for slot in read {
        match slot.ok_or("a run was not read")?? {
            Some(r) => runs.push(r),
            None => left += 1,
        }
    }
    let past = PastRuns {
        cached_price_permille: price,
        runs,
    };
    let text = past.encode();
    PastRuns::decode(&text)?;
    past.write_new(&out)?;
    Ok(vec![format!(
        "past runs: taken={} left_out_not_accepted={left} turns={} sha256={}",
        past.runs.len(),
        past.runs.iter().map(|r| r.turns.len()).sum::<usize>(),
        sha256(text.as_bytes())
    )])
}

/// The subcommand.
pub fn past_runs_command(rest: &[String]) -> ExitCode {
    match run(rest) {
        Ok(lines) => {
            for l in lines {
                println!("{l}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("om-loop past-runs: {e}");
            ExitCode::from(1)
        }
    }
}
