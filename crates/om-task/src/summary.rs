//! The whole task in one place (packet ENERGY-1): how long it took, what
//! it asked of the model and the tools, what it cost, the energy the machine
//! used, and whether it passed. `task.json`'s `summary` member.
//!
//! Each number is a sum or a span of the agents' own, and is absent with
//! the reason as soon as one agent's is: a sum with a part missing would be
//! too small, and is never written.
//!
//! Provenance: written in this repository (2026-12-28). No source file is
//! carried.

use crate::agent::{Recorded, ENDINGS};
use crate::json::{Had, Json};
use crate::prices::{dollars, Prices};
use crate::Task;
use om_telemetry::DecisionKind;

/// Why a dispatch has no energy of its own.
const OVERLAP: &str = "each agent's counters read the whole machine, and the agents of a dispatch overlap in time: a sum would count the shared time twice, and the dispatch keeps no energy log of its own yet";
/// What a pass here is, and what it is not.
const PASS_MEANS: &str = "every agent's loop closed with outcome finished and its finish passed a verifier; a dispatch merged; a governed dispatch was reviewed, integrated and not rolled back, and no last review rejects it; a grader's score of the result (om-ple keeps one) is not part of the run's record";

/// Sums `of` over every agent, or the first agent's reason it has none.
fn sum(task: &Task, of: impl Fn(&Recorded) -> Had<u64>) -> Had<u64> {
    let mut total = 0u64;
    for a in &task.agents {
        let r = a
            .record
            .as_ref()
            .map_err(|why| format!("agent {} has no record: {why}", a.name))?;
        let n = of(r).map_err(|why| format!("agent {}: {why}", a.name))?;
        total = total.checked_add(n).ok_or("the sum is too large")?;
    }
    Ok(total)
}

fn records(task: &Task) -> impl Iterator<Item = &Recorded> {
    task.agents.iter().filter_map(|a| a.record.as_ref().ok())
}

/// From the first agent's start to the last agent's end, in milliseconds
/// since 1970 on the machine's clock.
fn span(task: &Task) -> Had<(u64, u64)> {
    let (mut from, mut to) = (u64::MAX, 0u64);
    for a in &task.agents {
        let r = a
            .record
            .as_ref()
            .map_err(|why| format!("agent {} has no record: {why}", a.name))?;
        let none = || {
            format!(
                "agent {}: the run was not timed (run om-loop with --tap)",
                a.name
            )
        };
        let started = r.started().ok_or_else(none)?;
        let ended = r
            .zero()
            .zip(r.bounds())
            .map(|(z, (_, end))| z + end)
            .ok_or_else(none)?;
        from = from.min(started);
        to = to.max(ended);
    }
    if task.agents.is_empty() {
        return Err("the task has no agent".into());
    }
    Ok((from, to))
}

impl Task {
    /// The task in one place: its agents, time, model and tool calls, tokens, cost, energy and verdict.
    pub(crate) fn summary(&self, prices: Option<&Prices>) -> Result<Json, String> {
        let span = span(self);
        let mut ends = Vec::new();
        for (e, key, _) in ENDINGS {
            let n = sum(self, |r| {
                let by = r.by_tool()?;
                Ok(by
                    .values()
                    .map(|m| u64::from(m.get(&e).copied().unwrap_or(0)))
                    .sum())
            });
            ends.push((key, Json::from(n)));
        }
        let tokens = ["input", "output", "thinking", "cached"]
            .into_iter()
            .enumerate()
            .map(|(i, k)| (k, Json::from(sum(self, |r| r.tokens()[i].1.clone()))))
            .collect();
        let cost = sum(self, |r| r.cost(prices).0);
        let energy = match self.agents.len() {
            1 => sum(self, Recorded::energy_uj),
            _ => Err(OVERLAP.to_string()),
        };
        let gate = |passed: bool| {
            sum(self, |r| {
                let all = r.count(DecisionKind::Attempt, None);
                let ok = r.count(DecisionKind::Attempt, Some("passed"));
                Ok(if passed { ok } else { all - ok } as u64)
            })
        };
        Ok(Json::Obj(vec![
            ("agents", self.agents.len().into()),
            (
                "time_in_task_ms",
                Json::Obj(vec![
                    ("started_unix", span.clone().map(|s| s.0).into()),
                    ("finished_unix", span.clone().map(|s| s.1).into()),
                    ("wall", span.map(|(a, b)| b - a).into()),
                    ("agents_together", sum(self, |r| r.split().map(|s| s.iter().sum())).into()),
                ]),
            ),
            ("model_calls", sum(self, |r| Ok(r.calls.len() as u64)).into()),
            ("tool_calls", sum(self, |r| Ok(r.rows.tool_calls.len() as u64)).into()),
            ("tool_calls_by_ending", Json::Obj(ends)),
            ("tokens", Json::Obj(tokens)),
            (
                "cost",
                Json::Obj(vec![
                    (
                        "prices",
                        prices
                            .map(|p| p.digest)
                            .ok_or_else(|| "no price list was given (om-report --prices FILE, or om-prices.txt beside om-loop and om-report)".to_string())
                            .into(),
                    ),
                    ("pico_usd", cost.clone().into()),
                    ("usd", cost.map(dollars).into()),
                ]),
            ),
            ("energy_microjoules", energy.into()),
            (
                "pass",
                Json::Obj(vec![
                    ("verdict", self.verdict().0.into()),
                    ("means", PASS_MEANS.into()),
                    (
                        "agents_finished",
                        records(self).filter(|r| r.finished()).count().into(),
                    ),
                    (
                        "agents_verified",
                        records(self)
                            .filter(|r| r.count(DecisionKind::FinishAccepted, Some("passed")) > 0)
                            .count()
                            .into(),
                    ),
                    ("gate_passed", gate(true).into()),
                    ("gate_failed", gate(false).into()),
                ]),
            ),
        ]))
    }

    /// `passed`, `failed`, or `finished_unverified` (every loop finished, and
    /// one finish was taken without a verifier's pass, or a governed review is
    /// not done), and why. Whatever the agents did, `failed` is a dispatch
    /// whose merge is not `merged`, a rolled back integration, and a governed
    /// record whose last review rejects.
    pub(crate) fn verdict(&self) -> (&'static str, String) {
        if let Some(why) = self.refusal() {
            return ("failed", why);
        }
        let mut unverified = None;
        for a in &self.agents {
            let r = match &a.record {
                Ok(r) => r,
                Err(why) => return ("failed", format!("agent {} has no record: {why}", a.name)),
            };
            if !r.finished() || r.run().outcome.as_deref() != Some("finished") {
                return ("failed", format!("agent {} did not finish", a.name));
            }
            if r.count(DecisionKind::FinishAccepted, Some("passed")) == 0 {
                unverified = Some(&a.name);
            }
        }
        match unverified {
            _ if self.agents.is_empty() => ("failed", "the task has no agent".into()),
            _ if self.governed.as_ref().is_ok_and(|v| !v.integrated) => (
                "finished_unverified",
                "the governed review is not done: nothing is integrated".into(),
            ),
            Some(name) => (
                "finished_unverified",
                format!("agent {name} finished with no verifier's pass"),
            ),
            None => (
                "passed",
                "every agent finished and a verifier passed its finish".into(),
            ),
        }
    }

    /// Why the dispatch's merge or its governed record fails the task.
    fn refusal(&self) -> Option<String> {
        if let Some(failed) = &self.failed_slices {
            let word = self.merge.as_deref().unwrap_or("not recorded");
            if word != "merged" {
                let mut why = format!("the dispatch's merge is {word}, not merged");
                if !failed.is_empty() {
                    why = format!("{why}; slices not succeeded: {}", failed.join(" "));
                }
                return Some(why);
            }
        }
        let v = self.governed.as_ref().ok()?;
        if v.rollback.is_some() {
            return Some("the integration was rolled back".into());
        }
        matches!(v.reviews.last(), Some((_, false)))
            .then(|| "the last review rejects the work".into())
    }
}
