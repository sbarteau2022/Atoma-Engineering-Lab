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

use om_coord::{coord_word, loop_word, read_recorded_tap, CoordLog, SeatKind};
use om_harness::agent::{header_bytes, LoopLog, LoopReceipt, MAX_ENTRY_BYTES};
use om_harness::ir::harness_loop::bus::{CoordKind, Verdict};
use om_harness::ir::harness_loop::{EntryKind, LoopOutcome, ModelFailureKind, ENTRY_MAGIC};
use om_harness::{sha256, DeliverableStore, DirStore, MAX_OUTPUT_LIMIT};
use om_ir::digest::{unhex, Digest32};

use crate::events::{verify, EventsLog, Verified};
use crate::view::{
    AgentStatus, Digest, EventBody, EventSource, LogName, RunEvent, SeatAct, SeatVerdict,
};

/// The events log of a run, inside its folder.
pub const EVENTS_LOG: &str = "edge/events.log";
/// The WAL journal of a plain `om-loop` run while it is under way (LOOP-WAL).
pub const LOOP_JOURNAL: &str = "loop.journal";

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
    unhex(hex).map(Digest).ok_or_else(|| {
        at(
            "a head file is not 64 lowercase hex digits",
            format!("file={}", path.display()),
        )
    })
}

fn text(bytes: &[u8], what: &str) -> Result<String, String> {
    String::from_utf8(bytes.to_vec()).map_err(|_| at("a text is not UTF-8", what))
}

/// Whether a coordinator's entry for `agent` and number `seq` is of `act`.
fn is_its_act(act: &om_coord::SeatAct, agent: &[u8], seq: u32) -> bool {
    act.agent == agent && act.seq == seq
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

/// The tap against the log the agent's own run left, when it closed
/// ([`CoordLog::as_its_own`]).
fn same_as_own_log(run: &Path, agent: &[u8], tap: &LoopLog, log: &CoordLog) -> Result<(), String> {
    let of = agent_name(agent);
    let own = run.join("slices").join(&of).join("run");
    if std::fs::symlink_metadata(own.join("loop.head")).is_err() {
        return Ok(());
    }
    let head = Digest32(head_file(&own.join("loop.head"))?.0);
    let read = || LoopLog::read_verified(&own.join("loop.log"), head);
    if !log
        .as_its_own(agent, tap, head, read)
        .map_err(|e| e.to_string())?
    {
        return Err(at(
            "an agent's tap does not go as its own log does",
            format!("agent={of}, tap={}, loop.head={head}", tap.head()),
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
    let store = DirStore::open_recorded(run.join("coord/store")).map_err(|e| e.to_string())?;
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
                    let tap = read_recorded_tap(&spool, agent, log)
                        .map_err(|e| om_ir::OmError::from(e).to_string())?;
                    if let Some(tap) = tap.chain {
                        if closed {
                            same_as_own_log(run, agent, &tap, log)?;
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
                if !is_its_act(&a, agent, *seq) {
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

const SECTOR: usize = 512;
const MAX_LOOP_FRAME_BYTES: usize = 4 + MAX_ENTRY_BYTES + 32;

fn stated_len(frame: &[u8]) -> Option<usize> {
    frame
        .first_chunk::<4>()
        .map(|l| u32::from_le_bytes(*l) as usize)
}

fn starts_whole_loop_frame(bytes: &[u8]) -> bool {
    let Some(len) = stated_len(bytes).filter(|len| *len <= MAX_ENTRY_BYTES) else {
        return false;
    };
    bytes[4..].starts_with(ENTRY_MAGIC)
        && bytes
            .get(4..4 + len + 32)
            .and_then(|b| b.split_last_chunk::<32>())
            .is_some_and(|(body, digest)| sha256(body).0 == *digest)
}

/// Whether `rest` after the last whole frame at `offset` is what one
/// interrupted append leaves (the same rule as `om-coord` finding COO-1 and
/// `om-harness-model::journal`).
fn torn_loop_end(rest: &[u8], offset: usize) -> bool {
    let Some(len) = stated_len(rest) else {
        return true;
    };
    if rest.len() <= MAX_LOOP_FRAME_BYTES && rest.iter().all(|b| *b == 0) {
        return true;
    }
    if (1..rest.len()).any(|at| starts_whole_loop_frame(&rest[at..])) {
        return false;
    }
    let zeros = rest.iter().take_while(|b| **b == 0).count();
    if (offset + zeros) / SECTOR > offset / SECTOR && rest.len() <= MAX_LOOP_FRAME_BYTES {
        return true;
    }
    let whole_but_its_length = rest[4..]
        .split_last_chunk::<32>()
        .is_some_and(|(body, digest)| sha256(body).0 == *digest);
    !whole_but_its_length && len <= MAX_ENTRY_BYTES && 4 + len + 32 >= rest.len()
}

fn read_regular_bounded(path: &Path) -> Result<Option<Vec<u8>>, String> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(at(
                "cannot look at the loop journal",
                format!("file={}, error=\"{e}\"", path.display()),
            ))
        }
    };
    if !meta.file_type().is_file() {
        return Err(at(
            "the loop journal is not a regular file",
            format!("file={}", path.display()),
        ));
    }
    if meta.len() > MAX_OUTPUT_LIMIT {
        return Err(at(
            "the loop journal is longer than the limit",
            format!("file={}, len={}", path.display(), meta.len()),
        ));
    }
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(at(
            "cannot read the loop journal",
            format!("file={}, error=\"{e}\"", path.display()),
        )),
    }
}

/// The events of a plain `om-loop` run that may not have closed, as far as its
/// WAL journal (`loop.journal`, or `loop.log` once renamed at close) stands;
/// `None` before the first whole entry is written. Every whole frame is
/// verified from entry 0 via [`LoopLog::decode_verified`], and an interrupted
/// trailing append is ignored until complete; damage is refused. Reads only.
pub fn loop_so_far(run: &Path) -> Result<Option<(Vec<Shown>, LoopLog)>, String> {
    let bytes = match read_regular_bounded(&run.join(LOOP_JOURNAL))? {
        Some(bytes) => bytes,
        None => match read_regular_bounded(&run.join("loop.log"))? {
            Some(bytes) => bytes,
            None => return Ok(None),
        },
    };
    let header = header_bytes();
    if bytes.len() < header.len() {
        return if header.starts_with(&bytes) {
            Ok(None)
        } else {
            Err(at(
                "the loop journal header is damaged",
                format!("available={}", bytes.len()),
            ))
        };
    }
    if &bytes[..header.len()] != header.as_slice() {
        return Err(at("the loop journal is not a loop log", "offset=0"));
    }
    let mut pos = header.len();
    let mut head = Digest32::ZERO;
    while pos < bytes.len() {
        if !starts_whole_loop_frame(&bytes[pos..]) {
            if torn_loop_end(&bytes[pos..], pos) {
                break;
            }
            return Err(at(
                "the loop journal is damaged",
                format!("offset={pos}, rest={}", bytes.len() - pos),
            ));
        }
        let len = stated_len(&bytes[pos..]).unwrap_or(0);
        let end = pos + 4 + len + 32;
        let mut d = [0u8; 32];
        d.copy_from_slice(&bytes[pos + 4 + len..end]);
        head = Digest32(d);
        pos = end;
    }
    if pos == header.len() {
        return Ok(None);
    }
    let log = LoopLog::decode_verified(&bytes[..pos], head).map_err(|e| e.to_string())?;
    let events = log
        .entries()
        .iter()
        .map(|e| loop_event(EventSource::Loop, e))
        .collect();
    Ok(Some((events, log)))
}

/// The agent status of a plain `om-loop` run from its verified chain so far.
pub(crate) fn loop_agent_status(log: &LoopLog) -> AgentStatus {
    agent_status("loop", &digests(log))
}

/// The live events of any run under way — coordinated (`coord/coord.log`) or
/// plain `om-loop` (`loop.journal` / `loop.log`) — as far as its chain stands.
pub fn live_so_far(run: &Path) -> Result<Option<Vec<Shown>>, String> {
    if std::fs::symlink_metadata(run.join("coord/coord.log")).is_ok() {
        Ok(so_far(run)?.map(|(events, _)| events))
    } else {
        Ok(loop_so_far(run)?.map(|(events, _)| events))
    }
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
