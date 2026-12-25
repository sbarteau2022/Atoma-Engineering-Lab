//! From a run's own record to its events, and back (packet EDGE-3,
//! ONE_MIND.md §3.4.2.1).
//!
//! A closed run's record fixes its whole list of events: [`events_of`] reads
//! the record and gives them in order, the `end` event last. [`fill`] brings
//! the run's `edge/events.log` up to that list, and [`check`] reads a log
//! that is there and compares every event with the list. Both compare source,
//! receipt and body, so an event whose receipt stands nowhere in the record,
//! one shown out of order, one left out, or an end that names another head is
//! refused at its entry. The log's own `cut` events are not of the record and
//! are passed over.
//!
//! Two kinds of folder are read, each chain verified from its first entry to
//! the head file beside it before anything is shown:
//!
//! - an `om-loop` run: `loop.log` against `loop.head`;
//! - an `om-loop dispatch --coord` folder: `coord/coord.log` against
//!   `coord/coord.head`, each agent's tap in `spool/`, and the seat's acts
//!   in `coord/store`.
//!
//! In a coordinated run an agent's entries stand before the `Read` entry by
//! which the coordinator took them in, so the order is the one the
//! coordinator saw, and it is the same on every reading. What an agent wrote
//! after the coordinator's last read of it stands after the coordinator's
//! close, agents in the order its `open` names them. A `Read` whose head is
//! not the digest of the tap's entry at that place refuses the run. A seat
//! act stands before the `seat` or `seat_refused` entry about it. A tap that does not end
//! at the head its agent's own run left (`slices/NAME/run/loop.head`) refuses
//! the run; an agent that never closed left none, and what the coordinator had
//! not read of such a tap could be cut without a trace here.
//!
//! What this does not show. A folder whose log and head file were both
//! rewritten, by someone who may write it, reads as another whole run: only a
//! signature made outside the folder shows that (`om-seal`). Nothing is
//! replayed here (`om-loop replay`, `dispatch verify` do that). A run that has
//! not closed is refused, but by [`so_far`], which gives the first events of a
//! coordinated run while it goes on. `engine_call` events are not written:
//! their facts come from the run's seal, which is made after the run closed.
//!
//! Provenance: written in this repository (packet EDGE-3, 2026-12-25). No
//! source file is carried.

use std::collections::BTreeMap;
use std::path::Path;

use om_coord::{read_recorded_tap, CoordLog, SeatKind};
use om_harness::agent::{LoopLog, LoopReceipt};
use om_harness::ir::harness_loop::bus::{CoordKind, Verdict};
use om_harness::ir::harness_loop::{EntryKind, LoopOutcome, ModelFailureKind};
use om_harness::{DeliverableStore, DirStore};
use om_ir::digest::Digest32;

use crate::events::{verify, EventsLog, Verified};
use crate::view::{
    from_json, AgentStatus, Digest, EventBody, EventSource, LogName, RunEvent, SeatAct, SeatVerdict,
};

/// The events log of a run, inside its folder.
pub const EVENTS_LOG: &str = "edge/events.log";

/// An event as the record fixes it. Its `seq` is the log's to give: a `cut`
/// event takes one too.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shown {
    pub source: EventSource,
    pub receipt: Digest,
    pub body: EventBody,
}

fn at(what: &str, detail: impl std::fmt::Display) -> String {
    format!("edge.record: {what} ({detail})")
}

/// The word of a loop entry's kind. No wildcard: a new kind has no word
/// until it is given one here.
pub fn loop_word(kind: &EntryKind) -> &'static str {
    match kind {
        EntryKind::Open { .. } => "open",
        EntryKind::Input { .. } => "input",
        EntryKind::Intent { .. } => "intent",
        EntryKind::Turn(_) => "turn",
        EntryKind::Archive { .. } => "archive",
        EntryKind::Attempt(_) => "attempt",
        EntryKind::Served { .. } => "served",
        EntryKind::Sealed { .. } => "sealed",
        EntryKind::Governed { .. } => "governed",
        EntryKind::Reset(_) => "reset",
        EntryKind::Handed(_) => "handed",
        EntryKind::UserTurn(_) => "user_turn",
        EntryKind::TextYield(_) => "text_yield",
        EntryKind::Redesign { .. } => "redesign",
        EntryKind::Outbox { .. } => "outbox",
        EntryKind::Inbox { .. } => "inbox",
        EntryKind::Close { .. } => "close",
    }
}

/// The word of a coordinator entry's kind; no wildcard, as above.
pub fn coord_word(kind: &CoordKind) -> &'static str {
    match kind {
        CoordKind::Open { .. } => "open",
        CoordKind::Read { .. } => "read",
        CoordKind::Sent { .. } => "sent",
        CoordKind::Took { .. } => "took",
        CoordKind::Close { .. } => "close",
        CoordKind::Asked { .. } => "asked",
        CoordKind::Accept { .. } => "accept",
        CoordKind::Governed { .. } => "governed",
        CoordKind::Seat { .. } => "seat",
        CoordKind::SeatRefused { .. } => "seat_refused",
        CoordKind::Lost { .. } => "lost",
    }
}

fn loop_event(source: EventSource, e: &LoopReceipt) -> Shown {
    Shown {
        source,
        receipt: Digest(e.digest().0),
        body: EventBody::LoopEntry {
            entry: loop_word(&e.body().kind).into(),
            prev: Digest(e.body().prev.0),
        },
    }
}

fn end(source: EventSource, head: Digest) -> Shown {
    Shown {
        source,
        receipt: head,
        body: EventBody::End { head },
    }
}

/// Whether the run in `run`, when it is a coordinated one, was seen to its end
/// by its dispatch, which writes its own record after the coordinator closed
/// and the slices were merged or were not. Only that the record's head stands
/// is looked at: what it says is `om-loop dispatch verify`'s to check. A
/// record that `om-loop dispatch recover-coord` closed has none, and is a
/// record all the same.
pub(crate) fn dispatch_finished(run: &Path) -> Result<(), String> {
    if std::fs::symlink_metadata(run.join("coord")).is_err() {
        return Ok(());
    }
    head_file(&run.join("dispatch.head"))
        .map(drop)
        .map_err(|e| {
            at(
                "the dispatch ended before it wrote what became of its slices",
                e,
            )
        })
}

/// The digest in a head file: 64 lowercase hex digits and a newline or none.
fn head_file(path: &Path) -> Result<Digest, String> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        at(
            "the run has no head file, so it has not closed or is not a run",
            format!("file={}, error=\"{e}\"", path.display()),
        )
    })?;
    let hex = text.strip_suffix('\n').unwrap_or(&text);
    // The one hex reader of the crate; the length first, so that nothing
    // JSON would unescape comes through.
    match from_json(format!("\"{hex}\"").as_bytes()) {
        Ok(d) if hex.len() == 64 => Ok(d),
        _ => Err(at(
            "a head file is not 64 lowercase hex digits",
            format!("file={}", path.display()),
        )),
    }
}

fn text(bytes: &[u8], what: &str) -> Result<String, String> {
    String::from_utf8(bytes.to_vec()).map_err(|_| at("a text is not UTF-8", what))
}

fn seat_view(act: &om_coord::SeatAct) -> Result<SeatAct, String> {
    let agent = text(&act.agent, "agent")?;
    Ok(match &act.kind {
        SeatKind::Nudge { text: t } => SeatAct::Nudge {
            agent,
            text: text(t, "nudge")?,
        },
        SeatKind::Order { nudge } => SeatAct::Order {
            agent,
            nudge: Digest(nudge.0),
        },
        SeatKind::Answer { proposal, verdict } => SeatAct::Answer {
            agent,
            proposal: Digest(proposal.0),
            verdict: match verdict {
                Verdict::Approve => SeatVerdict::Approve,
                Verdict::Amend(t) => SeatVerdict::Amend {
                    text: text(t, "amend")?,
                },
                Verdict::Stop(t) => SeatVerdict::Stop {
                    text: text(t, "stop")?,
                },
            },
        },
        SeatKind::Cancel => SeatAct::Cancel { agent },
    })
}

/// A closed run as its record fixes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    /// Every event in order, the `end` event last.
    pub events: Vec<Shown>,
    /// What the run was run under: the loop plan's digest, or in a
    /// coordinated run the coordinator's policy's.
    pub plan: Digest,
    /// The loop's own word for why it closed; `coordinated` for a coordinated
    /// run, whose agents each have an outcome of their own.
    pub outcome: String,
    pub agents: Vec<AgentStatus>,
    /// The digests of every entry of each chain, in order. The first is the
    /// run's own and ends at `head`.
    pub chains: Vec<(LogName, Vec<Digest>)>,
    pub head: Digest,
}

fn agent_status(name: &str, chain: &[Digest]) -> AgentStatus {
    AgentStatus {
        name: name.into(),
        chain_head: chain.last().copied().unwrap_or(Digest([0; 32])),
        entries: chain.len() as u64,
    }
}

fn digests(log: &LoopLog) -> Vec<Digest> {
    let of = |e: &LoopReceipt| Digest(e.digest().0);
    log.entries().iter().map(of).collect()
}

fn failure_word(kind: ModelFailureKind) -> &'static str {
    match kind {
        ModelFailureKind::RateLimited => "rate_limited",
        ModelFailureKind::ServerError => "server_error",
        ModelFailureKind::Connection => "connection",
        ModelFailureKind::TimedOut => "timed_out",
        ModelFailureKind::Unsupported => "unsupported",
        ModelFailureKind::BadRequest => "bad_request",
        ModelFailureKind::Auth => "auth",
        ModelFailureKind::ContextLength => "context_length",
        ModelFailureKind::Malformed => "malformed",
        ModelFailureKind::Unrenderable => "unrenderable",
    }
}

/// The word of a loop's outcome; no wildcard, as for the entries' kinds.
pub fn outcome_word(outcome: LoopOutcome) -> String {
    let word = match outcome {
        LoopOutcome::Finished => "finished",
        LoopOutcome::IdleLimit => "idle_limit",
        LoopOutcome::TurnLimit => "turn_limit",
        LoopOutcome::TokenCeiling => "token_ceiling",
        LoopOutcome::TimeBudget => "time_budget",
        LoopOutcome::ToolCallLimit => "tool_call_limit",
        LoopOutcome::ContextWindow => "context_window",
        LoopOutcome::Cancelled => "cancelled",
        LoopOutcome::ModelFailed(kind) => return format!("model_failed_{}", failure_word(kind)),
        LoopOutcome::Stalled => "stalled",
        LoopOutcome::ReportUnrenderable => "report_unrenderable",
        LoopOutcome::ReadbackFailed => "readback_failed",
        LoopOutcome::TurnsDone => "turns_done",
        LoopOutcome::TurnSourceFailed => "turn_source_failed",
        LoopOutcome::Halted => "halted",
    };
    word.into()
}

fn of_loop(run: &Path) -> Result<Record, String> {
    let head = head_file(&run.join("loop.head"))?;
    let log = LoopLog::read_verified(&run.join("loop.log"), Digest32(head.0))
        .map_err(|e| e.to_string())?;
    let Some(outcome) = log.closed() else {
        return Err(at(
            "the run's loop log has no close entry",
            format!("entries={}", log.len()),
        ));
    };
    let plan = match log.entries().first().map(|e| &e.body().kind) {
        Some(EntryKind::Open { plan, .. }) => Digest(plan.0),
        _ => return Err(at("the run's loop log does not start with its open", "")),
    };
    let mut out: Vec<Shown> = log
        .entries()
        .iter()
        .map(|e| loop_event(EventSource::Loop, e))
        .collect();
    out.push(end(EventSource::Loop, head));
    let chain = digests(&log);
    Ok(Record {
        events: out,
        plan,
        outcome: outcome_word(outcome),
        agents: vec![agent_status("loop", &chain)],
        chains: vec![(LogName::Loop, chain)],
        head,
    })
}

fn agent_name(agent: &[u8]) -> String {
    String::from_utf8_lossy(agent).into_owned()
}

/// The tap against the log the agent's own run left, when it closed: it ends
/// where that does, and the tap of an agent that was `lost`, which is read as
/// far as the coordinator read it, is a beginning of it.
fn same_as_own_log(run: &Path, agent: &[u8], tap: &LoopLog, lost: bool) -> Result<(), String> {
    let of = agent_name(agent);
    let own = run.join("slices").join(&of).join("run");
    if std::fs::symlink_metadata(own.join("loop.head")).is_err() {
        return Ok(());
    }
    let head = Digest32(head_file(&own.join("loop.head"))?.0);
    let same = if lost {
        let log = LoopLog::read_verified(&own.join("loop.log"), head).map_err(|e| e.to_string())?;
        let there = log.entries().get(tap.len() - 1);
        there.is_some_and(|e| e.digest() == tap.head())
    } else {
        head == tap.head()
    };
    if !same {
        return Err(at(
            "an agent's tap does not go as its own log does",
            format!(
                "agent={of}, tap={}, loop.head={head}, lost={lost}",
                tap.head()
            ),
        ));
    }
    Ok(())
}

/// What the coordinator's chain shows, entry by entry.
struct Walk {
    events: Vec<Shown>,
    plan: Digest,
    /// In the order its `open` names them.
    agents: Vec<Vec<u8>>,
    /// The tap of each agent that has one, and how many entries are shown.
    taps: BTreeMap<Vec<u8>, (LoopLog, usize)>,
}

/// `closed` holds each tap against the head its agent's own run left.
///
/// `log` must have been read before this is called: the coordinator reads an
/// entry of a tap only after it stands there, so the taps then hold all that
/// `log` names.
fn walk(run: &Path, log: &CoordLog, closed: bool) -> Result<Walk, String> {
    // `DirStore::open` makes a folder that is missing; reading makes nothing.
    let store_dir = run.join("coord/store");
    if !store_dir.is_dir() {
        return Err(at(
            "the coordinator's store is not there",
            format!("dir={}", store_dir.display()),
        ));
    }
    let store = DirStore::open(store_dir).map_err(|e| e.to_string())?;
    let spool = run.join("spool");
    let mut taps: BTreeMap<Vec<u8>, (LoopLog, usize)> = BTreeMap::new();
    let mut agents: Vec<Vec<u8>> = Vec::new();
    let mut out = Vec::new();
    let mut plan = None;
    for (i, e) in log.entries().iter().enumerate() {
        let kind = &e.body().kind;
        match kind {
            CoordKind::Open {
                policy,
                agents: named,
            } => {
                plan = Some(Digest(policy.0));
                for agent in named {
                    let tap = read_recorded_tap(&spool, agent, log).map_err(|e| e.to_string())?;
                    if let Some(tap) = tap.chain {
                        if closed {
                            same_as_own_log(run, agent, &tap, log.lost(agent).is_some())?;
                        }
                        taps.insert(agent.clone(), (tap, 0));
                    }
                }
                agents = named.clone();
            }
            CoordKind::Read {
                agent, upto, head, ..
            } => {
                let of = agent_name(agent);
                let Some((tap, shown)) = taps.get_mut(agent) else {
                    return Err(at(
                        "the coordinator read an agent whose tap holds nothing",
                        format!("entry={i}, agent={of}"),
                    ));
                };
                let entries = tap.entries();
                let last = usize::try_from(*upto).ok().and_then(|n| entries.get(n));
                match last {
                    Some(l) if l.digest() == *head => {}
                    _ => {
                        return Err(at(
                            "a read's head is not the tap's entry at that place",
                            format!("entry={i}, agent={of}, upto={upto}, head={head}"),
                        ))
                    }
                }
                let next = *upto as usize + 1;
                for l in &entries[*shown..next] {
                    out.push(loop_event(EventSource::Tap { agent: of.clone() }, l));
                }
                *shown = next;
            }
            // The person's act is shown whether it was acted on or not: the
            // coordinator's own entry after it says which.
            CoordKind::Seat { agent, act, seq }
            | CoordKind::SeatRefused {
                agent, act, seq, ..
            } => {
                let bytes = store.get(act).map_err(|e| e.to_string())?.ok_or_else(|| {
                    at(
                        "a seat act is not in the coordinator's store",
                        format!("entry={i}, act={act}"),
                    )
                })?;
                let a = om_coord::SeatAct::decode(&bytes).map_err(|e| e.to_string())?;
                if a.agent != *agent || a.seq != *seq {
                    return Err(at(
                        "a seat entry names another agent or number than its act",
                        format!("entry={i}, act={act}"),
                    ));
                }
                out.push(Shown {
                    source: EventSource::Seat,
                    receipt: Digest(act.0),
                    body: EventBody::SeatAct {
                        act: seat_view(&a)?,
                        principal: Digest(a.principal.0),
                    },
                });
            }
            CoordKind::Sent { .. }
            | CoordKind::Took { .. }
            | CoordKind::Close { .. }
            | CoordKind::Asked { .. }
            | CoordKind::Accept { .. }
            | CoordKind::Governed { .. }
            | CoordKind::Lost { .. } => {}
        }
        out.push(Shown {
            source: EventSource::Coord,
            receipt: Digest(e.digest().0),
            body: EventBody::CoordEntry {
                entry: coord_word(kind).into(),
            },
        });
    }
    let plan = plan.ok_or_else(|| at("the coordinator's chain has no open entry", ""))?;
    Ok(Walk {
        events: out,
        plan,
        agents,
        taps,
    })
}

/// The events of a coordinated run that may not have closed, as far as its
/// coordinator's chain stands, and that chain; `None` before the chain has an
/// entry. They are the first events of the run's whole list, whenever this is
/// read: what an agent wrote and the coordinator has not read is left out,
/// since its place is not fixed yet, and so is the `end`. Every chain is
/// verified from its first entry; that none was cut at its end is not known
/// before the run closes. Reads only.
pub fn so_far(run: &Path) -> Result<Option<(Vec<Shown>, CoordLog)>, String> {
    let path = run.join("coord/coord.log");
    if std::fs::symlink_metadata(&path).is_err() {
        return Ok(None);
    }
    let log = CoordLog::read_so_far(&path).map_err(|e| e.to_string())?;
    if log.is_empty() {
        return Ok(None);
    }
    Ok(Some((walk(run, &log, false)?.events, log)))
}

fn of_coordinated(run: &Path) -> Result<Record, String> {
    let head = head_file(&run.join("coord/coord.head"))?;
    let log = CoordLog::read_verified(&run.join("coord/coord.log"), Digest32(head.0))
        .map_err(|e| e.to_string())?;
    if !log.closed() {
        return Err(at(
            "the coordinator's chain has no close entry",
            format!("entries={}", log.len()),
        ));
    }
    let Walk {
        events: mut out,
        plan,
        agents,
        taps,
    } = walk(run, &log, true)?;
    for agent in &agents {
        if let Some((tap, shown)) = taps.get(agent) {
            let of = agent_name(agent);
            for l in &tap.entries()[*shown..] {
                out.push(loop_event(EventSource::Tap { agent: of.clone() }, l));
            }
        }
    }
    out.push(end(EventSource::Coord, head));
    let own = log.entries().iter().map(|e| Digest(e.digest().0)).collect();
    let mut chains = vec![(LogName::Coord, own)];
    let mut status = Vec::new();
    for agent in &agents {
        let name = agent_name(agent);
        let chain = taps.get(agent).map_or(Vec::new(), |(tap, _)| digests(tap));
        status.push(agent_status(&name, &chain));
        chains.push((LogName::Tap { agent: name }, chain));
    }
    Ok(Record {
        events: out,
        plan,
        outcome: "coordinated".into(),
        agents: status,
        chains,
        head,
    })
}

/// Every event of the closed run in `run`, in order, the `end` event last.
/// Reads only.
pub fn events_of(run: &Path) -> Result<Vec<Shown>, String> {
    read(run).map(|r| r.events)
}

/// The record of the closed run in `run`, every chain verified. Reads only.
pub fn read(run: &Path) -> Result<Record, String> {
    let there = |f: &str| std::fs::symlink_metadata(run.join(f)).is_ok();
    match (there("loop.log"), there("coord/coord.log")) {
        (true, false) => of_loop(run),
        (false, true) => of_coordinated(run),
        (true, true) => Err(at(
            "the folder holds a loop log and a coordinator's chain; a run has one of them",
            format!("dir={}", run.display()),
        )),
        (false, false) => Err(at(
            "no loop.log and no coord/coord.log: not a run, or a dispatch without a \
             coordinator, whose slices are runs of their own under slices/",
            format!("dir={}", run.display()),
        )),
    }
}

/// How many events of the record `events` shows, each checked against the
/// record at its place. The log's own `cut` events are passed over.
pub(crate) fn stands(events: &[RunEvent], record: &[Shown]) -> Result<usize, String> {
    let mut n = 0;
    for e in events {
        if matches!(e.body, EventBody::Cut { .. }) {
            continue;
        }
        let fault = match record.get(n) {
            None => "the record has no more events",
            Some(r) if e.source != r.source => "its source is not the record's",
            Some(r) if e.receipt != r.receipt => "its receipt is not the record's entry there",
            Some(r) if e.body != r.body => "its body is not what the record's entry says",
            Some(_) => {
                n += 1;
                continue;
            }
        };
        return Err(at(
            "an event is not the run's record",
            format!("event={}, record={n}, fault=\"{fault}\"", e.seq),
        ));
    }
    Ok(n)
}

/// What [`fill`] did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Filled {
    /// Events of the record the log held before, each checked.
    pub held: usize,
    pub added: usize,
    /// The head of the run's record, which the `end` event names.
    pub end: Digest,
}

fn record_end(record: &[Shown]) -> Digest {
    record
        .last()
        .expect("the end event is always there")
        .receipt
}

/// Brings the events log of the closed run in `run` up to its record: makes
/// it, or checks what it holds and appends the rest. A log that holds
/// anything else is refused and nothing is appended to it (a torn last frame
/// is still cut, as every open of the log cuts it). Filling a finished log
/// again checks it and adds nothing.
pub fn fill(run: &Path) -> Result<Filled, String> {
    fill_from(run, &events_of(run)?)
}

/// [`fill`] for a caller that has read the record.
pub(crate) fn fill_from(run: &Path, record: &[Shown]) -> Result<Filled, String> {
    let path = run.join(EVENTS_LOG);
    om_private::keep(path.parent().expect("the log stands in a folder"))?;
    let (mut log, held) = match std::fs::symlink_metadata(&path) {
        Ok(_) => {
            let (log, v) = EventsLog::open(&path).map_err(|e| e.to_string())?;
            (log, stands(&v.events, record)?)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            (EventsLog::create(&path).map_err(|e| e.to_string())?, 0)
        }
        Err(e) => {
            return Err(at(
                "cannot look at the events log",
                format!("file={}, error=\"{e}\"", path.display()),
            ))
        }
    };
    for r in &record[held..] {
        log.append(r.source.clone(), r.receipt, r.body.clone())
            .map_err(|e| e.to_string())?;
    }
    Ok(Filled {
        held,
        added: record.len() - held,
        end: record_end(record),
    })
}

/// What [`check`] found of a log whose every event is the record's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checked {
    pub log: Verified,
    /// Events of the record the log shows.
    pub shown: usize,
    /// Events of the record the log does not show yet: 0 exactly when the
    /// log is finished.
    pub missing: usize,
}

/// Reads the run's events log and its record, compares them, and changes
/// neither. A log that only stops early is not refused: `missing` says how
/// much of the run it does not show, and the caller must not call it
/// finished.
pub fn check(run: &Path) -> Result<Checked, String> {
    check_against(run, &read(run)?)
}

/// [`check`] for a caller that has read the record.
pub fn check_against(run: &Path, record: &Record) -> Result<Checked, String> {
    let path = run.join(EVENTS_LOG);
    let bytes = std::fs::read(&path).map_err(|e| {
        at(
            "cannot read the events log",
            format!("file={}, error=\"{e}\"", path.display()),
        )
    })?;
    let log = verify(&bytes).map_err(|e| e.to_string())?;
    let shown = stands(&log.events, &record.events)?;
    Ok(Checked {
        log,
        shown,
        missing: record.events.len() - shown,
    })
}

#[cfg(test)]
mod tests;
