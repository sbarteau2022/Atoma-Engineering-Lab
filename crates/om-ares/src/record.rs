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
//! act stands before the `seat` entry that took it in. A tap that does not end
//! at the head its agent's own run left (`slices/NAME/run/loop.head`) refuses
//! the run; an agent that never closed left none, and what the coordinator had
//! not read of such a tap could be cut without a trace here.
//!
//! What this does not show. A folder whose log and head file were both
//! rewritten, by someone who may write it, reads as another whole run: only a
//! signature made outside the folder shows that (`om-seal`). Nothing is
//! replayed here (`om-loop replay`, `dispatch verify` do that). A run that has
//! not closed is refused. `engine_call` events are not written: their facts
//! come from the run's seal, which is made after the run closed.
//!
//! Provenance: written in this repository (packet EDGE-3, 2026-12-25). No
//! source file is carried.

use std::collections::BTreeMap;
use std::path::Path;

use om_coord::{read_tap_chain, CoordLog, SeatKind};
use om_harness::agent::{LoopLog, LoopReceipt};
use om_harness::ir::harness::Digest32;
use om_harness::ir::harness_loop::bus::{CoordKind, Verdict};
use om_harness::ir::harness_loop::EntryKind;
use om_harness::{DeliverableStore, DirStore};

use crate::events::{verify, EventsLog, Verified};
use crate::view::{from_json, Digest, EventBody, EventSource, RunEvent, SeatAct, SeatVerdict};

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

fn of_loop(run: &Path) -> Result<Vec<Shown>, String> {
    let head = head_file(&run.join("loop.head"))?;
    let log = LoopLog::read_verified(&run.join("loop.log"), Digest32(head.0))
        .map_err(|e| e.to_string())?;
    if log.closed().is_none() {
        return Err(at(
            "the run's loop log has no close entry",
            format!("entries={}", log.len()),
        ));
    }
    let mut out: Vec<Shown> = log
        .entries()
        .iter()
        .map(|e| loop_event(EventSource::Loop, e))
        .collect();
    out.push(end(EventSource::Loop, head));
    Ok(out)
}

fn agent_name(agent: &[u8]) -> String {
    String::from_utf8_lossy(agent).into_owned()
}

/// The tap against the head the agent's own run left, when it closed. The
/// tap's newest entries, if the coordinator never read them, are named by
/// nothing else.
fn same_as_own_log(run: &Path, agent: &[u8], tap: &LoopLog) -> Result<(), String> {
    let of = agent_name(agent);
    let own = run.join("slices").join(&of).join("run/loop.head");
    if std::fs::symlink_metadata(&own).is_err() {
        return Ok(());
    }
    let own = Digest32(head_file(&own)?.0);
    if own != tap.head() {
        return Err(at(
            "an agent's tap does not end where its own log does",
            format!("agent={of}, tap={}, loop.head={own}", tap.head()),
        ));
    }
    Ok(())
}

fn of_coordinated(run: &Path) -> Result<Vec<Shown>, String> {
    let head = head_file(&run.join("coord/coord.head"))?;
    let log = CoordLog::read_verified(&run.join("coord/coord.log"), Digest32(head.0))
        .map_err(|e| e.to_string())?;
    if !log.closed() {
        return Err(at(
            "the coordinator's chain has no close entry",
            format!("entries={}", log.len()),
        ));
    }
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
    for (i, e) in log.entries().iter().enumerate() {
        let kind = &e.body().kind;
        match kind {
            CoordKind::Open { agents: named, .. } => {
                for agent in named {
                    if let Some(tap) = read_tap_chain(&spool, agent).map_err(|e| e.to_string())? {
                        same_as_own_log(run, agent, &tap)?;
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
            CoordKind::Seat { agent, act, seq } => {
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
            | CoordKind::Governed { .. } => {}
        }
        out.push(Shown {
            source: EventSource::Coord,
            receipt: Digest(e.digest().0),
            body: EventBody::CoordEntry {
                entry: coord_word(kind).into(),
            },
        });
    }
    for agent in &agents {
        if let Some((tap, shown)) = taps.get(agent) {
            let of = agent_name(agent);
            for l in &tap.entries()[*shown..] {
                out.push(loop_event(EventSource::Tap { agent: of.clone() }, l));
            }
        }
    }
    out.push(end(EventSource::Coord, head));
    Ok(out)
}

/// Every event of the closed run in `run`, in order, the `end` event last.
/// Reads only.
pub fn events_of(run: &Path) -> Result<Vec<Shown>, String> {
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
fn stands(events: &[RunEvent], record: &[Shown]) -> Result<usize, String> {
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
    let record = events_of(run)?;
    let path = run.join(EVENTS_LOG);
    om_private::keep(path.parent().expect("the log stands in a folder"))?;
    let (mut log, held) = match std::fs::symlink_metadata(&path) {
        Ok(_) => {
            let (log, v) = EventsLog::open(&path).map_err(|e| e.to_string())?;
            (log, stands(&v.events, &record)?)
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
        end: record_end(&record),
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
    let record = events_of(run)?;
    let path = run.join(EVENTS_LOG);
    let bytes = std::fs::read(&path).map_err(|e| {
        at(
            "cannot read the events log",
            format!("file={}, error=\"{e}\"", path.display()),
        )
    })?;
    let log = verify(&bytes).map_err(|e| e.to_string())?;
    let shown = stands(&log.events, &record)?;
    Ok(Checked {
        log,
        shown,
        missing: record.len() - shown,
    })
}

#[cfg(test)]
mod tests;
