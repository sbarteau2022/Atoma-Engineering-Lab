//! A finished task as its report says it: one log for each agent, the whole
//! task, and a page (packets REPORT and PLE-BRIGADE-2, ONE_MIND.md §8.4.65
//! and §8.4.78).
//!
//! ```text
//! agents/NAME.json   one log for each agent: the fields of packet TEL-1
//! task.json          the whole task: its agents, what became of it, and
//!                    every entry of every chain in one order
//! index.html         the same as pictures and tables, in one file
//! SHA256SUMS         the digest of each file above
//! ```
//!
//! [`Task::files`] gives those bytes and is a function of the task alone: no
//! clock, no path and no machine is in them. What was not measured is absent,
//! with the reason, and no text of the run goes in. Who builds the [`Task`]
//! says where the agents came from: `om-report` reads an `om-loop` run or
//! dispatch, `om-ple` the record of a competition task. This crate has no
//! server and no edge in it, so the competition entry can carry it.
//!
//! Provenance: split from `crates/om-report` (packet REPORT, 2026-12-25) on
//! 2026-12-28. No source file is carried.

#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

pub mod agent;
pub mod json;
mod page;
pub mod prices;
pub mod run;
mod served;
mod summary;

use agent::Agent;
use json::{Had, Json};
use om_harness_model::govern::Verified;
use om_ir::digest::Digest32;
use std::collections::BTreeMap;

pub use page::allowed;
pub use served::Served;

/// Who wrote an entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum By {
    Agent(String),
    Coordinator,
    Person,
}

/// One entry of one chain, at its place in the task.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub by: By,
    /// The kind of the entry. A message the coordinator sent or took is named
    /// after it (`..._order`, `..._nudge`).
    pub word: String,
    /// The agent a coordinator's or a person's entry is about.
    pub about: Option<String>,
    /// The digest of the chain entry that shows this line.
    pub receipt: Digest32,
}

/// A task: one run, or a dispatch of several.
pub struct Task {
    /// The digest that fixes all of it: the run's head or the dispatch's.
    pub head: Digest32,
    /// One named `loop` for a single run; one for each slice of a dispatch.
    pub agents: Vec<Agent>,
    /// What became of the dispatch's merge.
    pub merge: Option<String>,
    /// For a dispatch, the slices that did not succeed; none for a task that
    /// is not a dispatch, whose `merge` is no status of one.
    pub failed_slices: Option<Vec<String>>,
    /// The chain of the coordinator that watched every agent, or why there is
    /// not one such chain.
    pub coordinator: Had<Digest32>,
    /// Every entry of every chain. `task.json` says in `order_is` what kind of
    /// order this is.
    pub order: Vec<Entry>,
    /// Packet DEC-1: the governed record of the dispatch, proven by `om-loop
    /// govern verify`'s own code; why there is none otherwise.
    pub governed: Result<Verified, String>,
}

/// `task.json`'s `format`. Version 2: a dispatch passes only when it merged,
/// the verdict covers the governed record, and a cost is absent where any part
/// of it has no price.
const FORMAT: &str = "om-report task v2";

/// What is said of a report of version 1: it is not compared, so nothing is
/// known of whether it is as it was compiled.
pub const EARLIER: &str = "says it is of an earlier form, which this build cannot compare; compile it again from its record";

/// Whether these are the bytes of a `task.json` of version 1.
pub fn earlier_form(task_json: &[u8]) -> bool {
    let format = om_json::parse(task_json).ok().and_then(|task| {
        let said = task.get("format")?.value.as_str();
        said.map(str::to_string)
    });
    format.as_deref() == Some("om-report task v1")
}

/// The bytes of a `SHA256SUMS` file over `files`: one line for each, its
/// digest, two spaces and its name, in name order.
pub fn sums(files: &BTreeMap<String, Vec<u8>>) -> Vec<u8> {
    files
        .iter()
        .map(|(name, bytes)| format!("{}  {name}\n", om_harness::sha256(bytes)))
        .collect::<String>()
        .into_bytes()
}

/// Why a task has no decision log.
pub const UNGOVERNED: &str = "the task was not governed: no frozen predictions, review or integration were recorded (om-loop dispatch --prereg, om-loop govern review)";

/// Why a task has no coordinator.
pub const ALONE: &str = "the task had no coordinator";

impl Task {
    /// The report's files by their names under OUT, with no price list.
    pub fn files(&self) -> Result<BTreeMap<String, Vec<u8>>, String> {
        self.files_priced(None)
    }

    /// The report's files by their names under OUT, the cost taken from
    /// `prices` (packet ENERGY-1). The list's digest is in every log that
    /// used it, so the same record and list give the same bytes.
    pub fn files_priced(
        &self,
        prices: Option<&prices::Prices>,
    ) -> Result<BTreeMap<String, Vec<u8>>, String> {
        let mut out = BTreeMap::new();
        for a in &self.agents {
            out.insert(format!("agents/{}.json", a.name), a.log(prices)?.bytes());
        }
        out.insert("task.json".into(), self.json(prices)?.bytes());
        if let Some(p) = prices {
            out.insert(prices::FILE_PRICES.into(), p.bytes.clone());
        }
        out.insert("index.html".into(), page::page(self, prices)?.into_bytes());
        let sums = sums(&out);
        out.insert("SHA256SUMS".into(), sums);
        Ok(out)
    }

    fn json(&self, prices: Option<&prices::Prices>) -> Result<Json, String> {
        let mut agents = Vec::new();
        for a in &self.agents {
            let log = format!("agents/{}.json", a.name);
            let mut row = vec![("agent", Json::from(a.name.as_str())), ("log", log.into())];
            match &a.record {
                Err(why) => row.push(("record", Json::Absent(why.clone()))),
                Ok(r) => {
                    row.push(("head", r.run().run_id.into()));
                    row.push(("finished", r.finished().into()));
                    row.push(("turns", r.run().turns.into()));
                    row.push(("model_calls", r.calls.len().into()));
                    row.push(("tool_calls", r.rows.tool_calls.len().into()));
                    row.push((
                        "outcome",
                        r.run()
                            .outcome
                            .clone()
                            .ok_or_else(|| "the run ended in an error before its close".to_string())
                            .into(),
                    ));
                }
            }
            agents.push(Json::Obj(row));
        }
        let entry = |(n, e): (usize, &Entry)| {
            let (by, name) = match &e.by {
                By::Agent(a) => ("agent", Some(a.clone())),
                By::Coordinator => ("coordinator", e.about.clone()),
                By::Person => ("person", e.about.clone()),
            };
            let mut row = vec![("n", Json::from(n)), ("by", by.into())];
            row.extend(name.map(|a| ("agent", a.into())));
            row.push(("entry", e.word.as_str().into()));
            row.push(("receipt", e.receipt.into()));
            Json::Obj(row)
        };
        let alone = || "one run, not a dispatch".to_string();
        Ok(Json::Obj(vec![
            ("format", FORMAT.into()),
            ("head", self.head.into()),
            ("merge", self.merge.clone().ok_or_else(alone).into()),
            ("coordinator", self.coordinator.clone().into()),
            ("agents", Json::List(agents)),
            ("summary", self.summary(prices)?),
            ("decisions", self.decisions()),
            ("order_is", self.order_is().into()),
            (
                "order",
                Json::List(self.order.iter().enumerate().map(entry).collect()),
            ),
        ]))
    }

    /// Packet DEC-1: the task's engineering decisions and audit findings, as
    /// the governed record holds them: the frozen predictions, each review
    /// (who, verdict, each prediction's outcome, the attempts to break the
    /// work, each finding and point with its disposition) and the
    /// integration. Names, ids, outcomes and evidence paths only: a
    /// finding's words and a point's text stay in the record.
    fn decisions(&self) -> Json {
        let v = match &self.governed {
            Err(why) => return Json::Absent(why.clone()),
            Ok(v) => v,
        };
        let review = |r: &om_harness_model::govern::Review| {
            let outcome = |(id, o, ev): &(String, om_harness_model::govern::Outcome, String)| {
                let word = match o {
                    om_harness_model::govern::Outcome::Held => "held",
                    om_harness_model::govern::Outcome::Failed => "failed",
                    om_harness_model::govern::Outcome::Untested => "untested",
                };
                Json::Obj(vec![
                    ("id", id.as_str().into()),
                    ("outcome", word.into()),
                    ("evidence", ev.as_str().into()),
                ])
            };
            let finding = |(id, blocking, disposition, ev, _text): &(
                String,
                bool,
                String,
                String,
                String,
            )| {
                Json::Obj(vec![
                    ("id", id.as_str().into()),
                    ("blocking", (*blocking).into()),
                    ("disposition", disposition.as_str().into()),
                    ("evidence", ev.as_str().into()),
                ])
            };
            let point = |(id, settled, ev, _why): &(String, bool, String, String)| {
                Json::Obj(vec![
                    ("id", id.as_str().into()),
                    ("settled", (*settled).into()),
                    ("evidence", ev.as_str().into()),
                ])
            };
            Json::Obj(vec![
                ("reviewer", r.reviewer.as_str().into()),
                (
                    "reviewer_model",
                    r.reviewer_model
                        .clone()
                        .ok_or_else(|| "the reviewer named no model".to_string())
                        .into(),
                ),
                ("verdict", if r.accept { "accept" } else { "reject" }.into()),
                ("dispatch_head", r.dispatch_head.into()),
                (
                    "predictions",
                    Json::List(r.predictions.iter().map(outcome).collect()),
                ),
                ("attempts", r.attempts.len().into()),
                (
                    "findings",
                    Json::List(r.findings.iter().map(finding).collect()),
                ),
                ("points", Json::List(r.points.iter().map(point).collect())),
            ])
        };
        Json::Obj(vec![
            ("record", v.head.into()),
            ("prereg", v.prereg.as_str().into()),
            (
                "predictions",
                Json::List(v.claimed.iter().map(|p| p.as_str().into()).collect()),
            ),
            ("dispatched", v.dispatched.into()),
            ("handbacks", v.handbacks.into()),
            (
                "points_to_rule_on",
                Json::List(v.points.iter().map(|p| p.id.as_str().into()).collect()),
            ),
            (
                "reviews",
                Json::List(v.reviewed.iter().map(review).collect()),
            ),
            ("integrated", v.integrated.into()),
            // Packet DEC-2: who undid the integration and why, in one word;
            // the evidence by digest only.
            (
                "rollbacks",
                Json::List(
                    v.rollback
                        .iter()
                        .map(|r| {
                            Json::Obj(vec![
                                ("entry", r.entry.into()),
                                ("by", r.file.by.as_str().into()),
                                ("cause", r.file.cause.as_str().into()),
                                ("finished", r.finished.into()),
                            ])
                        })
                        .collect(),
                ),
            ),
        ])
    }

    pub(crate) fn order_is(&self) -> &'static str {
        match (&self.coordinator, self.agents.len()) {
            (Ok(_), _) => "the order the coordinator saw",
            (Err(_), 1) => "the order of the run's chain",
            (Err(_), _) => "each agent's chain in turn: nothing in the record orders one agent's entries against another's",
        }
    }
}

/// Every entry of every agent's chain, one agent after another.
pub fn order_of(agents: &[Agent]) -> Vec<Entry> {
    agents.iter().flat_map(own_order).collect()
}

fn own_order(agent: &Agent) -> Vec<Entry> {
    let Ok(r) = &agent.record else {
        return Vec::new();
    };
    let entry = |(word, receipt): &(&'static str, Digest32)| Entry {
        by: By::Agent(agent.name.clone()),
        word: (*word).into(),
        about: None,
        receipt: *receipt,
    };
    r.chain.iter().map(entry).collect()
}
