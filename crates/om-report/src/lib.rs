//! The report of a finished task (packet REPORT, ONE_MIND.md §8.4.65).
//!
//! A run leaves chained logs: what each agent's loop decided, what the
//! coordinator saw, and beside them when each thing happened. This crate
//! turns them into what a person reads afterwards, and nothing else:
//!
//! ```text
//! OUT/agents/NAME.json   one log for each agent: the fields of packet TEL-1
//! OUT/task.json          the whole task: its agents, what became of it, and
//!                        every entry of every chain in one order
//! OUT/index.html         the same as pictures and tables, in one file
//! OUT/SHA256SUMS         the digest of each file above
//! ```
//!
//! - **It reads closed records only.** Each chain is verified from its first
//!   entry to its head, a dispatch by `om-loop dispatch verify`'s own code
//!   (which replays every slice, the coordinator and the merge), a times log
//!   against the plan and the requests it stands beside. What does not hold
//!   is refused by name; nothing is left out in silence. A run that is still
//!   going has no head and is refused. One that ended in an error is reported
//!   and marked unfinished.
//! - **It is a function of the record.** No clock, no path, no machine and no
//!   option that changes what is said: the same folders give the same bytes
//!   anywhere, and [`check`] proves it for a report that is there.
//! - **What was not measured is absent, with the reason.** Never a zero and
//!   never an estimate.
//! - **No text of the run goes in.** A tool is named by the plan's own name; a
//!   name the plan does not offer is the model's text and stands as a digest.
//!   Prompts, replies, arguments, outputs and a failed slice's words stay in
//!   the record; the receipts here lead to them.
//!
//! It writes nothing into a run's folder and refuses to put a report inside
//! one. No agent is told of it, and nothing starts it during a run. Once a
//! run or a dispatch has closed, `om-loop` starts the `om-report` program
//! beside it, which compiles into the sibling `RUN.report` (packet AGG-1,
//! [`om_harness_model::aggregate`]). [`index`] lists the reports of one
//! folder, each held to its record (packet AGG-2).
//!
//! What it does not show. A record rewritten whole, by someone who may write
//! it, reads as another whole record; only a seal signed outside the folder
//! shows that. With `--record` the digest of the seal's body stands in the
//! agent's log, to be held against the signed one.
//!
//! Provenance: written in this repository (packet REPORT, 2026-12-25). No
//! source file is carried.

pub mod agent;
pub mod index;
pub mod json;
mod page;
mod served;

use agent::{fault, Agent, Recorded};
use json::{Had, Json};
use om_ares::view::{EventBody, EventSource};
use om_coord::CoordLog;
use om_harness::ir::harness_loop::bus::CoordKind;
use om_harness_model::govern::Verified;
use om_ir::digest::Digest32;
use om_seal::ServerRun;
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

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

/// Why a task has no decision log.
const UNGOVERNED: &str = "the task was not governed: no frozen predictions, review or integration were recorded (om-loop dispatch --prereg, om-loop govern review)";

const ALONE: &str = "the task had no coordinator";

fn about(kind: &CoordKind) -> Option<String> {
    let name = |a: &[u8]| Some(String::from_utf8_lossy(a).into_owned());
    match kind {
        CoordKind::Read { agent, .. }
        | CoordKind::Sent { agent, .. }
        | CoordKind::Took { agent, .. }
        | CoordKind::Asked { agent, .. }
        | CoordKind::Governed { agent, .. }
        | CoordKind::Seat { agent, .. }
        | CoordKind::SeatRefused { agent, .. }
        | CoordKind::Lost { agent, .. } => name(agent),
        CoordKind::Open { .. } | CoordKind::Accept { .. } | CoordKind::Close { .. } => None,
    }
}

/// The coordinator's entry in words: which message it sent or took.
fn word(kind: &CoordKind) -> String {
    let base = om_ares::record::coord_word(kind);
    let message = |body: u8| match body {
        0x01 => "proposal",
        0x02 => "done",
        0x11 => "nudge",
        0x12 => "order",
        0x13 => "answer",
        0x14 => "cancel",
        _ => "message",
    };
    match kind {
        CoordKind::Sent { body, .. } | CoordKind::Took { body, .. } => {
            format!("{base}_{}", message(*body))
        }
        _ => base.to_string(),
    }
}

impl Task {
    /// Reads the finished task in `dir`, with the server records that served
    /// it when they are given. Reads only.
    pub fn read(dir: &Path, records: &[PathBuf]) -> Result<Task, String> {
        let servers: Vec<ServerRun> = records
            .iter()
            .map(|d| ServerRun::open(d).map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?;
        let recorded = |at: &Path| -> Result<Recorded, String> {
            let mut r = Recorded::read(at)?;
            if !servers.is_empty() {
                served::join(&mut r, at, &servers)?;
            }
            Ok(r)
        };
        let there = |f: &str| std::fs::symlink_metadata(dir.join(f)).is_ok();
        if there("dispatch.record") {
            return Task::dispatched(dir, &recorded);
        }
        if there("coord") || there("slices") {
            return Err(fault(
                "the dispatch has not ended, or ended before it wrote its record",
                "no dispatch.record",
            ));
        }
        if !there("loop.head") && !there("loop.partial.head") {
            return Err(fault(
                "not a finished run: it has no head",
                format!("dir={}", dir.display()),
            ));
        }
        let r = recorded(dir)?;
        let head = r.run().run_id;
        let agent = Agent {
            name: "loop".into(),
            record: Ok(r),
        };
        Ok(Task {
            head,
            merge: None,
            coordinator: Err(ALONE.into()),
            order: own_order(&agent),
            agents: vec![agent],
            governed: Err(format!("{UNGOVERNED}; one run, not a dispatch")),
        })
    }

    fn dispatched(
        dir: &Path,
        recorded: &dyn Fn(&Path) -> Result<Recorded, String>,
    ) -> Result<Task, String> {
        let proven = om_harness_model::dispatch::verify(dir)?;
        let mut agents = Vec::new();
        for (name, _) in &proven.slices {
            let run = dir.join("slices").join(name).join("run");
            let has = |f: &str| std::fs::symlink_metadata(run.join(f)).is_ok();
            let record = if has("loop.head") || has("loop.partial.head") {
                Ok(recorded(&run).map_err(|e| format!("agent {name}: {e}"))?)
            } else if std::fs::symlink_metadata(&run).is_err() {
                Err("it did not run in this attempt".to_string())
            } else {
                Err("it was stopped before it closed its record".to_string())
            };
            agents.push(Agent {
                name: name.clone(),
                record,
            });
        }
        let coordinated = std::fs::symlink_metadata(dir.join("coord/coord.log")).is_ok();
        let (coordinator, order) = if coordinated {
            let (head, order) = as_coordinated(dir)?;
            (Ok(head), order)
        } else {
            (Err(ALONE.into()), order_of(&agents))
        };
        let governed = if std::fs::symlink_metadata(
            dir.join(om_harness_model::govern::DIR)
                .join("govern.record"),
        )
        .is_ok()
        {
            Ok(om_harness_model::govern::verify_governed(dir, None)
                .map_err(|e| fault("the governed record does not hold", e))?)
        } else {
            Err(UNGOVERNED.to_string())
        };
        Ok(Task {
            head: proven.head,
            merge: Some(proven.merge),
            coordinator,
            order,
            agents,
            governed,
        })
    }

    /// The report's files by their names under OUT.
    pub fn files(&self) -> Result<BTreeMap<String, Vec<u8>>, String> {
        let mut out = BTreeMap::new();
        for a in &self.agents {
            out.insert(format!("agents/{}.json", a.name), a.log()?.bytes());
        }
        out.insert("task.json".into(), self.json()?.bytes());
        out.insert("index.html".into(), page::page(self)?.into_bytes());
        let mut sums = String::new();
        for (name, bytes) in &out {
            sums += &format!("{}  {name}\n", om_harness::sha256(bytes));
        }
        out.insert("SHA256SUMS".into(), sums.into_bytes());
        Ok(out)
    }

    fn json(&self) -> Result<Json, String> {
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
            ("format", "om-report task v1".into()),
            ("head", self.head.into()),
            ("merge", self.merge.clone().ok_or_else(alone).into()),
            ("coordinator", self.coordinator.clone().into()),
            ("agents", Json::List(agents)),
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

/// The coordinated run's entries as `om-ares` orders them, with the message
/// each of the coordinator's names.
fn as_coordinated(dir: &Path) -> Result<(Digest32, Vec<Entry>), String> {
    let record = om_ares::record::read(dir)?;
    let head = Digest32(record.head.0);
    let log =
        CoordLog::read_verified(&dir.join("coord/coord.log"), head).map_err(|e| e.to_string())?;
    let said: BTreeMap<Digest32, (String, Option<String>)> = log
        .entries()
        .iter()
        .map(|e| (e.digest(), (word(&e.body().kind), about(&e.body().kind))))
        .collect();
    let mut order = Vec::new();
    for e in record.events {
        let receipt = Digest32(e.receipt.0);
        let own = |by, word: String| Entry {
            by,
            word,
            about: None,
            receipt,
        };
        order.push(match (e.source, e.body) {
            (_, EventBody::End { .. } | EventBody::Cut { .. }) => continue,
            (EventSource::Tap { agent }, EventBody::LoopEntry { entry, .. }) => {
                own(By::Agent(agent), entry)
            }
            (EventSource::Coord, EventBody::CoordEntry { .. }) => {
                let (word, about) = said
                    .get(&receipt)
                    .cloned()
                    .ok_or_else(|| fault("an event's receipt is not in the chain", receipt))?;
                Entry {
                    by: By::Coordinator,
                    word,
                    about,
                    receipt,
                }
            }
            (EventSource::Seat, EventBody::SeatAct { act, .. }) => {
                use om_ares::view::SeatAct;
                let (word, agent) = match act {
                    SeatAct::Nudge { agent, .. } => ("nudge", agent),
                    SeatAct::Order { agent, .. } => ("order", agent),
                    SeatAct::Answer { agent, .. } => ("answer", agent),
                    SeatAct::Cancel { agent } => ("cancel", agent),
                };
                Entry {
                    by: By::Person,
                    word: word.into(),
                    about: Some(agent),
                    receipt,
                }
            }
            (source, body) => {
                return Err(fault(
                    "an event this build does not place",
                    format!("source={source:?}, body={body:?}"),
                ))
            }
        });
    }
    Ok((head, order))
}

/// Compiles the report of the task in `dir` into `out`, a new folder of this
/// account's own that is not inside the task's or a server record's.
pub fn compile(dir: &Path, records: &[PathBuf], out: &Path) -> Result<Digest32, String> {
    outside(dir, records, out)?;
    let files = Task::read(dir, records)?.files()?;
    om_private::keep_empty(out).map_err(|e| match e {
        om_private::NotKept::Holds => fault("--out holds something already", out.display()),
        om_private::NotKept::Refused(why) => why,
    })?;
    om_private::keep(&out.join("agents"))?;
    for (name, bytes) in &files {
        let path = out.join(name);
        let bad = |e| {
            fault(
                "cannot write the report",
                format!("file={name}, error=\"{e}\""),
            )
        };
        let mut f = om_private::new_own(&path).map_err(bad)?;
        std::io::Write::write_all(&mut f, bytes).map_err(bad)?;
    }
    Ok(om_harness::sha256(&files["SHA256SUMS"]))
}

/// Compiles the report again and holds the one in `out` to it, byte for byte
/// and file for file.
pub fn check(dir: &Path, records: &[PathBuf], out: &Path) -> Result<Digest32, String> {
    let files = Task::read(dir, records)?.files()?;
    let found = names(out, "")?;
    if let Some(extra) = found.iter().find(|n| !files.contains_key(*n)) {
        return Err(fault("the report holds a file it did not write", extra));
    }
    for (name, bytes) in &files {
        let have = std::fs::read(out.join(name)).map_err(|e| {
            fault(
                "a file of the report cannot be read",
                format!("{name}: {e}"),
            )
        })?;
        if have != *bytes {
            return Err(fault(
                "a file of the report is not what the record gives",
                format!(
                    "file={name}, have={}, record={}",
                    om_harness::sha256(&have),
                    om_harness::sha256(bytes)
                ),
            ));
        }
    }
    Ok(om_harness::sha256(&files["SHA256SUMS"]))
}

fn names(dir: &Path, under: &str) -> Result<Vec<String>, String> {
    let bad = |e: std::io::Error| fault("the report cannot be listed", e);
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir.join(under)).map_err(bad)? {
        let e = e.map_err(bad)?;
        let name = format!("{under}{}", e.file_name().to_string_lossy());
        if name == "agents" && e.file_type().map_err(bad)?.is_dir() {
            out.extend(names(dir, "agents/")?);
        } else {
            out.push(name);
        }
    }
    out.sort();
    Ok(out)
}

fn outside(dir: &Path, records: &[PathBuf], out: &Path) -> Result<(), String> {
    let bad = |p: &Path, e| fault("a folder cannot be found", format!("{}: {e}", p.display()));
    if out.components().any(|c| c == Component::ParentDir) {
        return Err(fault("--out may not hold `..`", out.display()));
    }
    // The nearest folder of `out` that is there says where it will stand.
    let whole = std::path::absolute(out).map_err(|e| bad(out, e))?;
    let base = whole
        .ancestors()
        .find_map(|a| a.canonicalize().ok().map(|c| (a, c)));
    let (above, real) = base.ok_or_else(|| fault("a folder cannot be found", out.display()))?;
    let rest = whole.strip_prefix(above).unwrap_or(Path::new(""));
    let real = real.join(rest);
    for d in records.iter().map(PathBuf::as_path).chain([dir]) {
        if real.starts_with(d.canonicalize().map_err(|e| bad(d, e))?) {
            return Err(fault(
                "a report is not written into the record it is made from",
                format!("out={}, record={}", out.display(), d.display()),
            ));
        }
    }
    Ok(())
}
