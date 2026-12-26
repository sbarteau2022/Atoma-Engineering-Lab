//! `om-loop past-runs`: what the governor learns from (packet GOV-ACT,
//! ONE_MIND.md §8.4.57), and what a reset trigger would have cost there.
//!
//! ```text
//! om-loop past-runs --out FILE [--paper] [--cached-price-permille N]
//!                   --run DIR [--accept FILE] [--run DIR [--accept FILE]]...
//! om-loop past-runs --check FILE --window N --trigger-permille N
//!                   --budget-permille N --max-output-tokens N
//!                   [--file-budget-permille N] [--cached-price-permille N]
//! ```
//!
//! There are two rules, and the file's first line names its own. The *paper*
//! rule (version 1, `--paper`) takes a run's turns as given. Live they are
//! not: a worker takes more turns after its context was dropped, and the
//! trigger that rule chose cost more than never resetting
//! (evidence/harness/governor-live). Runs made under it still replay; no new
//! run is governed by it. The *measured* rule (version 3) puts the paper
//! price right by what runs that did reset early really cost
//! ([`PastRuns::prices`]). A file of version 2, the measured rule while a
//! trigger nobody ran could still be the cheapest, is refused: make it again.
//!
//! `--check` of a paper file says what the governor would have done over the
//! file itself: run by run in the file's order from the fifth on
//! ([`MIN_RUNS`]), the trigger is chosen from the
//! runs before it and its cost there is set against the plan's own trigger's.
//! Of a measured file it says what was measured, each trigger's price and the
//! choice.
//!
//! A run's chain is verified and replayed. The measured rule takes a run that
//! was accepted and one that failed (its acceptance record says so, or the
//! loop ended it before an accepted finish): what a failed run spent is part
//! of the price of an accepted one. The paper rule takes accepted runs only.
//! A run nobody judged is counted and left out.
//! A run its own governor acted on is read only if that choice is the one its
//! past runs give ([`crate::regulate::verify_acting`]).
//! That the runs are of the model and the kind of task about to run is the
//! caller's claim.
//!
//! Of each turn the file keeps three numbers: the prompt and completion
//! tokens the endpoint reported, and how much of what the run had already
//! read it used again from that turn on. That last one is an estimate: a
//! tool result of an earlier turn counts while this turn or a later one has a
//! call naming a file the result's call named, at the harness's bytes per
//! token and at most the plan's clip. A result under 100 tokens never counts,
//! and of those about one file only the latest does. A file named in full and
//! by its path from the directory the run worked in is one file; the
//! directory is read off the plan's text and the run's names (`root_of`).
//!
//! [`PastRuns::price`] is the paper rule. For one trigger it runs every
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

use crate::arms::reply_of;
use crate::enrol::{judged, Judged};
use om_harness::agent::{trigger_options, trigger_steps, LoopOption};
use om_harness::ir::harness::{Digest32, Ended};
use om_harness::ir::harness_loop::{
    ArgValue, CallArgs, Disposition, EntryKind, LoopPlan, LoopPoint, REPORT_BYTES_PER_TOKEN,
};
use om_harness::{sha256, DeliverableStore, LoopLog};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "usage: om-loop past-runs --out FILE [--paper] [--cached-price-permille N] --run DIR [--accept FILE] [--run DIR ...]\n       om-loop past-runs --check FILE --window N --trigger-permille N --budget-permille N --max-output-tokens N [--file-budget-permille N] [--cached-price-permille N]";
const PAPER: &str = "om-past-runs 1";
const MEASURED: &str = "om-past-runs 3";

/// The most bytes of a past-runs file that are read. The 69 runs of corpus c3
/// take 36 KiB.
pub const MAX_PAST_RUNS_BYTES: u64 = 16 << 20;

/// Fewest past runs a governor may act on: of the measured rule, this many at
/// the plan's trigger or above it (or with no reset policy) and as many below
/// it, with one accepted on each side. On the 69 accepted sessions of
/// corpus c3 a trigger learned from 4 runs cost held-out runs at most 1.5
/// points more than one learned from 34 (evidence/harness/governor-acting,
/// rules.txt).
pub const MIN_RUNS: usize = 4;

/// A cached prompt token's price, in thousandths of one read anew, when the
/// caller names none: a tenth, the dearest reset of the usual prices.
pub const DEFAULT_CACHED_PRICE_PERMILLE: u16 = 100;

/// One turn of a past run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PastTurn {
    /// Prompt and completion tokens as the endpoint reported them.
    pub prompt: u32,
    pub completion: u32,
    /// Tokens read before this turn that the run used at it or later.
    pub again: u32,
}

/// One past run, named by its chain's head.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PastRun {
    pub head: Digest32,
    /// The tokens in context, with the output allowance, past which the run
    /// reset; `None` without a reset policy, and always in a paper file.
    pub trigger: Option<u64>,
    /// It was accepted; always so in a paper file.
    pub accepted: bool,
    pub turns: Vec<PastTurn>,
}

/// How the prices are made from the past runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    Paper,
    Measured,
}

/// The past runs a governor prices its options from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PastRuns {
    pub rule: Rule,
    /// A cached prompt token's price in thousandths of one read anew,
    /// 0 ..= 1000.
    pub cached_price_permille: u16,
    /// In the order the caller gave them; `--check` of a paper file learns
    /// from each run's predecessors in this order.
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
        self.on_paper(trigger, cached_price, reset).0
    }

    /// The run's input cost as it was, in thousandths of a token, by the
    /// cache the paper assumes: a request finds the one before it cached, and
    /// after a reset (the one time a request is shorter than the last) only
    /// what the first request held.
    fn cost_as_run(&self, cached_price: u16) -> u128 {
        let (price, mut before, mut total) = (u128::from(cached_price), 0u128, 0u128);
        let first = self.turns.first().map_or(0, |t| u128::from(t.prompt));
        for turn in &self.turns {
            let prompt = u128::from(turn.prompt);
            let hit = if prompt < before { first } else { before }.min(prompt);
            total += price * hit + 1000 * (prompt - hit);
            before = prompt;
        }
        total
    }

    /// [`PastRun::cost`], and how often the run would have reset.
    fn on_paper(&self, trigger: u64, cached_price: u16, reset: ResetCost) -> (u128, u128) {
        let Some(first) = self.turns.first() else {
            return (0, 0);
        };
        let mut resets = 0;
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
                    resets += 1;
                    context = cached + u128::from(turn.again).min(context.saturating_sub(base));
                }
            }
            let hit = cached.min(context);
            total += price * hit + 1000 * (context - hit);
            cached = context;
            before = Some(turn);
        }
        (total, resets)
    }
}

/// What the runs of a measured file say against a plan's own trigger.
struct Measured<'a> {
    /// Runs at the plan's trigger or above it, or with no reset policy: their
    /// turns are what the task takes without an early reset. The paper replays
    /// them.
    kept: Vec<&'a PastRun>,
    /// Runs under a lower trigger, whether or not one reached it.
    early: Vec<&'a PastRun>,
    /// Of `early`: what an accepted run cost, in thousandths of a token (all
    /// their spending over the accepted ones); what the paper says it should
    /// have, and the paper's resets of a run, both as means over the runs' own
    /// triggers.
    cost: u128,
    paper: u128,
    resets: u128,
    /// The same three of `kept`, the last two at the plan's trigger: long
    /// work resets there too.
    kept_cost: u128,
    kept_paper: u128,
    kept_resets: u128,
}

/// Resets are counted in millionths, so that a mean of a few runs holds.
const RESET_PARTS: u128 = 1_000_000;

fn passed(runs: &[&PastRun]) -> u128 {
    runs.iter().filter(|r| r.accepted).count() as u128
}

impl PastRuns {
    /// The price of each option in tokens; the first is the plan's trigger.
    ///
    /// By the measured rule: what an accepted run costs, the failed ones'
    /// spending included. The plan's trigger costs what the runs under it
    /// cost, and the lower one that was tried what the runs under that cost.
    /// For any other the paper, which replays the runs under the plan's
    /// trigger, says how much more or less it costs than the plan's, and what
    /// the paper got wrong at the measured trigger is charged in proportion to
    /// the resets it counts beyond the plan's own: none to a trigger that
    /// resets no more often. (A few real runs that put a cheap simulation right:
    /// prediction-powered inference as in arXiv:2510.04354; ours is the
    /// unpaired form without its interval.) A difference in favour of resetting
    /// is not extended past the resets it was measured at. And a trigger no
    /// accepted run had ([`tried`]) is never the cheapest: its price is a guess
    /// from few runs, so it is at least a token above the best one that was run. Refuses fewer than
    /// [`MIN_RUNS`] runs on either side, a side with none accepted, and lower
    /// triggers at which the paper counts no more resets than at the plan's.
    pub fn prices(&self, options: &[LoopOption], reset: ResetCost) -> Result<Vec<u64>, String> {
        if self.rule == Rule::Paper {
            return options
                .iter()
                .map(|o| self.price(o.tokens, reset))
                .collect();
        }
        let plans = options.first().ok_or("past runs: no trigger to price")?;
        let m = self.measured(plans.tokens, reset)?;
        let ran = tried(
            options,
            m.early
                .iter()
                .filter(|r| r.accepted)
                .filter_map(|r| r.trigger),
        );
        let raw: Vec<u64> = options
            .iter()
            .map(|o| {
                let (paper, resets) = self.paper_mean(&m.kept, o.tokens, reset);
                let more = resets as i128 - m.kept_resets as i128;
                // What a reset costs beyond the paper's word for it.
                let off =
                    m.cost as i128 - m.kept_cost as i128 - (m.paper as i128 - m.kept_paper as i128);
                let span = m.resets as i128 - m.kept_resets as i128;
                let more = if off < 0 { more.min(span) } else { more };
                let price =
                    m.kept_cost as i128 + paper as i128 - m.kept_paper as i128 + off * more / span;
                let price = u128::try_from(price).unwrap_or(0);
                u64::try_from(price / 1000).map_err(|_| {
                    format!("past runs: a price is past 64 bits (trigger={})", o.tokens)
                })
            })
            .collect::<Result<_, String>>()?;
        let best = raw.iter().zip(&ran).filter(|(_, r)| **r).map(|(p, _)| *p);
        let floor = best.min().unwrap_or(0).saturating_add(1);
        Ok(raw
            .into_iter()
            .zip(ran)
            .map(|(p, ran)| if ran { p } else { p.max(floor) })
            .collect())
    }

    /// Per accepted run of `kept`: the paper's cost under `trigger`, and its
    /// resets in [`RESET_PARTS`].
    fn paper_mean(&self, kept: &[&PastRun], trigger: u64, reset: ResetCost) -> (u128, u128) {
        let (cost, resets) = kept
            .iter()
            .map(|r| r.on_paper(trigger, self.cached_price_permille, reset))
            .fold((0, 0), |(c, n), (cost, resets)| (c + cost, n + resets));
        let of = passed(kept).max(1);
        (cost / of, resets * RESET_PARTS / of)
    }

    fn measured(&self, plans: u64, reset: ResetCost) -> Result<Measured<'_>, String> {
        let (early, kept): (Vec<_>, Vec<_>) = self
            .runs
            .iter()
            .partition(|r| r.trigger.is_some_and(|t| t < plans));
        for (what, runs) in [
            ("at the plan's trigger or without resets", &kept),
            ("under a lower trigger", &early),
        ] {
            if runs.len() < MIN_RUNS || passed(runs) == 0 {
                return Err(format!(
                    "past runs: too few past runs to act on {what}: record some with om-loop --reset-trigger-permille and read them with om-loop past-runs (runs={}, accepted={}, needed={MIN_RUNS})",
                    runs.len(),
                    passed(runs)
                ));
            }
        }
        let spent = |runs: &[&PastRun]| -> u128 {
            let all: u128 = runs
                .iter()
                .map(|r| r.cost_as_run(self.cached_price_permille))
                .sum();
            all / passed(runs)
        };
        let (kept_paper, kept_resets) = self.paper_mean(&kept, plans, reset);
        let (paper, resets) = early
            .iter()
            .filter_map(|r| r.trigger)
            .map(|t| self.paper_mean(&kept, t, reset))
            .fold((0, 0), |(c, n), (cost, resets)| (c + cost, n + resets));
        let of = early.len() as u128;
        if resets / of <= kept_resets {
            return Err(format!(
                "past runs: the lower triggers are too near the plan's to measure a reset (runs={of})"
            ));
        }
        Ok(Measured {
            cost: spent(&early),
            paper: paper / of,
            resets: resets / of,
            kept_cost: spent(&kept),
            kept_paper,
            kept_resets,
            kept,
            early,
        })
    }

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

    /// The digest of [`PastRuns::encode`]'s text, which an acting plan
    /// names.
    pub fn digest(&self) -> Digest32 {
        sha256(self.encode().as_bytes())
    }

    pub fn encode(&self) -> String {
        let magic = match self.rule {
            Rule::Paper => PAPER,
            Rule::Measured => MEASURED,
        };
        let mut t = format!(
            "{magic}\ncached_price_permille {}\n",
            self.cached_price_permille
        );
        for r in &self.runs {
            let _ = write!(t, "run {} {}", r.head, r.turns.len());
            if self.rule == Rule::Measured {
                let end = if r.accepted { "accepted" } else { "failed" };
                let _ = match r.trigger {
                    Some(at) => write!(t, " trigger {at} {end}"),
                    None => write!(t, " trigger none {end}"),
                };
            }
            t.push('\n');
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
        let rule = match lines.next().map(|(_, l)| l) {
            Some(PAPER) => Rule::Paper,
            Some(MEASURED) => Rule::Measured,
            _ => return Err(bad(1, "not a past-runs file of version 1 or 3 (version 2 priced triggers nobody ran by another rule: make the file again with om-loop past-runs)")),
        };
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
            let (trigger, accepted) = match (rule, f.next(), f.next(), f.next()) {
                (Rule::Paper, None, None, None) => (None, true),
                (
                    Rule::Measured,
                    Some("trigger"),
                    Some(at),
                    Some(end @ ("accepted" | "failed")),
                ) => {
                    let at = match at {
                        "none" => None,
                        at => Some(at.parse().map_err(|_| bad(n, "a trigger is a count"))?),
                    };
                    (at, end == "accepted")
                }
                _ => return Err(bad(n, "a run line is not of the file's version")),
            };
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
            runs.push(PastRun {
                head,
                trigger,
                accepted,
                turns,
            });
        }
        let me = PastRuns {
            rule,
            cached_price_permille: price,
            runs,
        };
        if me.encode() != text {
            return Err("past runs: the file is not its own canonical text".to_string());
        }
        Ok(me)
    }

    /// [`PastRuns::decode`] of a file, refused past [`MAX_PAST_RUNS_BYTES`].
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

/// The words of a text that a path can be made of, without a stop at the end.
fn path_words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || "_./-".contains(c)))
        .map(|word| word.trim_end_matches('.'))
}

/// The file names in a call's text: runs of name characters that end in one
/// of a fixed list of source and text extensions. A leading `./` is dropped.
fn files(text: &str, into: &mut BTreeSet<String>) {
    const ENDS: [&str; 10] = [
        "rs", "toml", "md", "py", "sh", "txt", "json", "metal", "cpp", "h",
    ];
    for word in path_words(text) {
        if word
            .rsplit_once('.')
            .is_some_and(|(stem, end)| !stem.is_empty() && ENDS.contains(&end))
        {
            into.insert(word.trim_start_matches("./").to_string());
        }
    }
}

/// The directories a plan tells the model of: the absolute paths in its
/// system text and its task.
fn told_of(plan: &LoopPlan) -> BTreeSet<String> {
    let parts = plan.parts();
    let texts = [&parts.system, &parts.task].map(|t| String::from_utf8_lossy(t).into_owned());
    texts
        .iter()
        .flat_map(|t| path_words(t))
        .filter(|w| w.starts_with('/'))
        .map(|w| w.trim_end_matches('/').to_string())
        .collect()
}

/// What `name` is called from the directory `dir`, when it is under it.
fn from_dir<'a>(name: &'a str, dir: &str) -> Option<&'a str> {
    name.strip_prefix(dir)?.strip_prefix('/')
}

/// The directory a run worked in, as far as its plan and its own names tell.
///
/// The names speak for a directory with each file they name both in full and
/// by its path from there. When some of those directories are in the plan's
/// text (`told`), only they count. The one with the most files is taken, the
/// shorter of two with as many; but when two directories have files and
/// neither holds the other, the run worked beside a copy, nothing says which
/// of the two is its own, and there is no answer.
///
/// Under a directory the plan does not name, a path from there must have a
/// directory in it: every directory can hold a `config.toml`. And the run did
/// not work in `/`: what follows a shell variable (`"${dir}/tests/a.rs"`)
/// reads like a file there. Of 114 recorded runs (`evidence/mem/corpus-c3`,
/// the third governor pilot and the long one) this finds a directory for 16,
/// each time the one the plan names; without the two rules, and not asking
/// the plan, it found a wrong one for 6 more.
///
/// It is a reading, not a fact. A run that names a file of a copy in full,
/// and its own file of that name by its path alone, has the two taken for
/// one, unless its plan names the directory it works in and it names a file
/// there in full too.
fn root_of<'a>(names: &'a BTreeSet<String>, told: &BTreeSet<String>) -> Option<&'a str> {
    // By length, so that the shorter of two comes first.
    let mut votes: BTreeMap<(usize, &str), usize> = BTreeMap::new();
    // `//host/a.md` is what is left of an address, not a path.
    let full = |n: &&String| n.starts_with('/') && !n.starts_with("//");
    for name in names.iter().filter(full) {
        for (at, _) in name.match_indices('/').skip(1) {
            let (dir, from_there) = (&name[..at], &name[at + 1..]);
            let says_which = from_there.contains('/') || told.contains(dir);
            if says_which && names.contains(from_there) {
                *votes.entry((at, dir)).or_default() += 1;
            }
        }
    }
    if votes.keys().any(|(_, dir)| told.contains(*dir)) {
        votes.retain(|(_, dir), _| told.contains(*dir));
    }
    let mut best: Option<(&str, usize)> = None;
    let mut last: Option<&str> = None;
    for ((_, dir), files) in votes {
        if last.is_some_and(|shorter| from_dir(dir, shorter).is_none()) {
            return None;
        }
        last = Some(dir);
        if best.is_none_or(|(_, most)| files > most) {
            best = Some((dir, files));
        }
    }
    best.map(|(dir, _)| dir)
}

/// Cuts every name under the run's own directory to its path from there, so
/// that a file named in full and by its path is one file.
fn from_root(calls: &mut [Vec<(BTreeSet<String>, u64)>], told: &BTreeSet<String>) {
    let sets = || calls.iter().flatten().map(|(named, _)| named);
    let all: BTreeSet<String> = sets().flatten().cloned().collect();
    let Some(root) = root_of(&all, told) else {
        return;
    };
    for (named, _) in calls.iter_mut().flatten() {
        *named = named
            .iter()
            .map(|n| from_dir(n, root).unwrap_or(n).to_string())
            .collect();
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
        let (Some(record), Some(reply)) = (&t.reply, reply_of(store, t)?) else {
            continue;
        };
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
    from_root(&mut calls, &told_of(plan));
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

/// The tokens past which a run reset: its governor's choice, else its plan's.
fn trigger_of(plan: &LoopPlan, log: &LoopLog) -> Result<Option<u64>, String> {
    let (mut window, mut ran) = (0, None);
    for entry in log.entries() {
        match &entry.body().kind {
            EntryKind::Open { window: w, .. } => window = *w,
            EntryKind::Governed {
                point: LoopPoint::Trigger,
                proposed,
                ..
            } => ran = Some(*proposed),
            _ => {}
        }
    }
    let options = trigger_options(plan, window);
    let Some(plans) = options.first() else {
        return Ok(None);
    };
    let ran = ran.unwrap_or(plans.value);
    let at = options.iter().find(|o| o.value == ran);
    let at = at.ok_or("the run's trigger is no option of its plan")?;
    Ok(Some(at.tokens))
}

/// Reads one run folder for a file of `rule`. `Ok(None)` for a run the rule
/// leaves out: one nobody judged, by the paper rule one that failed, and a
/// failed one the model never answered.
/// The measured rule refuses a run that reset in the way of before plan
/// version 24: what that cost says nothing of a lean reset.
pub fn past_run(
    run_dir: &Path,
    accept: Option<&[u8]>,
    rule: Rule,
) -> Result<Option<PastRun>, String> {
    let (plan, log, store, verdict) = judged(run_dir, accept)?;
    let accepted = match (rule, verdict) {
        (_, Judged::Accepted) => true,
        (Rule::Measured, Judged::Failed) => false,
        _ => return Ok(None),
    };
    let trigger = match rule {
        Rule::Paper => None,
        Rule::Measured => trigger_of(&plan, &log)?,
    };
    if rule == Rule::Measured && plan.parts().policy.turn_start_reset.is_some() {
        return Err(
            "the run reset by another trigger where a user turn starts (plan version 25), which this file has no place for"
                .to_string(),
        );
    }
    if trigger.is_some() && !plan.parts().policy.lean_reset {
        let mut entries = log.entries().iter();
        if entries.any(|e| matches!(e.body().kind, EntryKind::Reset(_))) {
            return Err("the run reset in the way of before plan version 24".to_string());
        }
    }
    let turns = turns_of(&plan, &log, &store)?;
    match (turns.is_empty(), accepted) {
        (true, true) => Err("an accepted run holds no reply".to_string()),
        // It ended before the model answered once: it spent nothing here.
        (true, false) => Ok(None),
        _ => Ok(Some(PastRun {
            head: log.head(),
            trigger,
            accepted,
            turns,
        })),
    }
}

/// Which of the `options`, the plan's own first and then falling, past runs
/// accepted under `triggers` were run at: the plan's, and for each trigger the option
/// nearest to it (the higher of two), if it is no further than half the step
/// down to that option. The options are steps of the plan, so a trigger a
/// person chose is seldom one of them exactly.
fn tried(options: &[LoopOption], triggers: impl Iterator<Item = u64>) -> Vec<bool> {
    let mut ran: Vec<bool> = (0..options.len()).map(|i| i == 0).collect();
    for t in triggers {
        let near = (1..options.len()).min_by_key(|i| options[*i].tokens.abs_diff(t));
        if let Some(i) = near {
            let step = options[i - 1].tokens.saturating_sub(options[i].tokens);
            ran[i] |= options[i].tokens.abs_diff(t) * 2 <= step;
        }
    }
    ran
}

/// The trigger of least price, the first of equals: what om-regulator's
/// acting decision takes, for [`check`].
fn choose(past: &PastRuns, reset: ResetCost, options: &[LoopOption]) -> Result<LoopOption, String> {
    let mut best: Option<(u64, LoopOption)> = None;
    for (o, cost) in options.iter().zip(past.prices(options, reset)?) {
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
    if past.rule == Rule::Measured {
        let m = past.measured(plans.tokens, reset)?;
        for (what, runs) in [("kept", &m.kept), ("early", &m.early)] {
            let turns: usize = runs.iter().map(|r| r.turns.len()).sum();
            lines.push(format!(
                "{what}: runs={} accepted={} turns={turns}",
                runs.len(),
                passed(runs)
            ));
        }
        // Said only where it is not the paper's own word: long work.
        if m.kept_resets > 0 {
            lines.push(format!(
                "an accepted kept run: cost={} on_paper={} resets_on_paper_millionths={}",
                m.kept_cost / 1000,
                m.kept_paper / 1000,
                m.kept_resets
            ));
        }
        lines.push(format!(
            "an accepted early run: cost={} on_paper={} resets_on_paper_millionths={}",
            m.cost / 1000,
            m.paper / 1000,
            m.resets
        ));
        for (o, cost) in options.iter().zip(past.prices(&options, reset)?) {
            let (paper, _) = past.paper_mean(&m.kept, o.tokens, reset);
            lines.push(format!(
                "trigger_permille={} tokens={} cost={cost} on_paper={}",
                o.value,
                o.tokens,
                paper / 1000
            ));
        }
        let chosen = choose(&past, reset, &options)?;
        lines.push(format!(
            "check: cached_price_permille={price} report={} files={} chosen_permille={}",
            reset.report, reset.files, chosen.value
        ));
        return Ok(lines);
    }
    let (mut acted, mut kept, mut dearer, mut worst) = (0u128, 0u128, 0usize, 0u128);
    for i in MIN_RUNS..past.runs.len() {
        let before = PastRuns {
            rule: Rule::Paper,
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
    let mut rule = Rule::Measured;
    let mut it = rest.iter();
    while let Some(flag) = it.next() {
        if flag == "--paper" {
            rule = Rule::Paper;
            continue;
        }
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
    /// What one run gave: itself, nothing (left out), or why it was refused.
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
                    .and_then(|record| past_run(dir, record.as_deref(), rule))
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
        rule,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn names(of: &[&str]) -> BTreeSet<String> {
        of.iter().map(|n| n.to_string()).collect()
    }

    /// The root of `of` when the plan tells the model of `told`.
    fn root(of: &[&str], told: &[&str]) -> Option<String> {
        root_of(&names(of), &names(told)).map(str::to_string)
    }

    #[test]
    fn the_root_is_where_most_files_are_named_both_ways() {
        // One file both ways is enough, wherever the run worked.
        for dir in ["/home/u/proj", "/c3/repo", "/w"] {
            let full = format!("{dir}/src/a.rs");
            assert_eq!(root(&[&full, "src/a.rs"], &[]).as_deref(), Some(dir));
        }
        // Two files say `/p`, one says `/p/x`.
        let most = [
            "/p/x/src/a.rs",
            "/p/src/b.rs",
            "src/a.rs",
            "src/b.rs",
            "x/src/a.rs",
        ];
        assert_eq!(root(&most, &[]).as_deref(), Some("/p"));
        // Equal counts: the shorter.
        let even = ["/p/x/src/a.rs", "src/a.rs", "x/src/a.rs"];
        assert_eq!(root(&even, &[]).as_deref(), Some("/p"));
        for none in [
            &["/p/src/a.rs", "src/b.rs"][..],
            // Paths that only end alike.
            &["/p/mysrc/a.rs", "src/a.rs"],
            // A name every directory can hold; a recorded run has these two.
            &["/c3/repo/.cargo/config.toml", "config.toml"],
            // What follows a shell variable; a recorded run has these two.
            &["/tests/common/mod.rs", "tests/common/mod.rs"],
            &["//host/docs/a.md", "docs/a.md"],
            &["src/a.rs"],
            &[],
        ] {
            assert_eq!(root(none, &[]), None, "{none:?}");
        }
    }

    /// Two trees that hold the same paths: a run that compares its own with a
    /// copy, or works in one of two checkouts.
    #[test]
    fn beside_a_copy_only_the_plan_can_say_which_directory_is_the_runs() {
        let both = ["/w/repo/src/a.rs", "/old/src/a.rs", "src/a.rs"];
        assert_eq!(root(&both, &[]), None);
        assert_eq!(root(&both, &["/w/repo"]).as_deref(), Some("/w/repo"));
        assert_eq!(root(&both, &["/w/repo", "/old"]), None);
        // More files of the copy do not make it the run's directory.
        let more = [
            "/w/repo/src/a.rs",
            "/tmp/orig/src/a.rs",
            "/tmp/orig/src/b.rs",
            "src/a.rs",
            "src/b.rs",
        ];
        assert_eq!(root(&more, &[]), None);
        assert_eq!(root(&more, &["/w/repo"]).as_deref(), Some("/w/repo"));
        // One name goes on where the other ends: no directory holds the other.
        let alike = ["/w/a/src/a.rs", "/w/ab/src/a.rs", "src/a.rs"];
        assert_eq!(root(&alike, &[]), None);
        // A file of the root itself, in a directory the plan names.
        let bare = ["/c3/repo/Cargo.toml", "Cargo.toml"];
        assert_eq!(root(&bare, &[]), None);
        assert_eq!(root(&bare, &["/c3/repo"]).as_deref(), Some("/c3/repo"));
        let deeper = ["/c3/repo/.cargo/config.toml", "config.toml"];
        assert_eq!(root(&deeper, &["/c3/repo"]), None);
    }

    #[test]
    fn a_file_named_in_full_and_by_its_path_is_one_file() {
        let mut calls = vec![
            vec![(names(&["/home/u/proj/src/a.rs", "/etc/x.txt"]), 200)],
            vec![(names(&["src/a.rs", "/home/u/project/src/a.rs"]), 0)],
        ];
        from_root(&mut calls, &names(&["/home/u/proj"]));
        assert_eq!(calls[0][0], (names(&["/etc/x.txt", "src/a.rs"]), 200));
        assert_eq!(
            calls[1][0].0,
            names(&["/home/u/project/src/a.rs", "src/a.rs"])
        );
    }
}
