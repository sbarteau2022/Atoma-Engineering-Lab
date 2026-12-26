//! A person's act on the seat of a run under way (packet EDGE-5, ONE_MIND.md
//! §3.4.2.1): from the request to the coordinator's own entry about it.
//!
//! For an act the edge writes the seat's queue, and nothing else in the run's
//! folder; its entry stands in `edge.log` first. What became
//! of an act is read from the coordinator's chain, verified from its first
//! entry at each reading; nothing here says that an act was acted on.
//!
//! Provenance: written in this repository (packet EDGE-5, 2026-12-25). No
//! source file is carried.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use om_coord::{read_recorded_tap, CoordLog, SeatKind, SeatWriter};
use om_harness::ir::harness_loop::bus::{AnswererPolicy, BusBody, BusMessage};
use om_harness::ir::harness_loop::bus::{CoordKind, SeatRefusal, Verdict};
use om_harness::ir::harness_loop::EntryKind;
use om_harness::{DeliverableStore, DirStore};
use om_ir::digest::Digest32;

use crate::replay::policy_of;
use crate::root::RUNS;
use crate::view::{AgentStatus, Digest, OpenProposal, SeatAct, SeatVerdict, SentNudge};

/// How long an act may take to stand in the coordinator's chain before the
/// answer is that it is not known.
pub const TAKEN_WITHIN: Duration = Duration::from_secs(3);
/// Between two readings of the chain.
const LOOK: Duration = Duration::from_millis(50);

/// The act `view` asks for, as the coordinator reads it, at place `seq` of
/// the queue. The bounds are the coordinator's.
pub(crate) fn act(
    view: &SeatAct,
    principal: [u8; 32],
    seq: u32,
) -> Result<om_coord::SeatAct, String> {
    let (agent, kind) = match view {
        SeatAct::Nudge { agent, text } => (
            agent,
            SeatKind::Nudge {
                text: text.clone().into_bytes(),
            },
        ),
        SeatAct::Order { agent, nudge } => (
            agent,
            SeatKind::Order {
                nudge: Digest32(nudge.0),
            },
        ),
        SeatAct::Answer {
            agent,
            proposal,
            verdict,
        } => (
            agent,
            SeatKind::Answer {
                proposal: Digest32(proposal.0),
                verdict: match verdict {
                    SeatVerdict::Approve => Verdict::Approve,
                    SeatVerdict::Amend { text } => Verdict::Amend(text.clone().into_bytes()),
                    SeatVerdict::Stop { text } => Verdict::Stop(text.clone().into_bytes()),
                },
            },
        ),
        SeatAct::Cancel { agent } => (agent, SeatKind::Cancel),
    };
    let act = om_coord::SeatAct {
        principal: Digest32(principal),
        seq,
        agent: agent.clone().into_bytes(),
        kind,
    };
    act.check().map_err(|e| e.to_string())?;
    Ok(act)
}

/// The chain of the coordinator of the run in `folder`, as far as it is
/// written; `None` when it has not opened yet, or the run has none.
pub(crate) fn journal(root: &Path, folder: &str) -> Result<Option<CoordLog>, String> {
    let path = root.join(RUNS).join(folder).join("coord/coord.log");
    if std::fs::symlink_metadata(&path).is_err() {
        return Ok(None);
    }
    let log = CoordLog::read_so_far(&path).map_err(|e| e.to_string())?;
    Ok((!log.is_empty()).then_some(log))
}

/// The entries of a chain: the digest of each, and what it says.
type Entries<'a> = Vec<(Digest, &'a CoordKind)>;

fn entries(log: &CoordLog) -> Entries<'_> {
    let of = |e| -> (Digest, &CoordKind) {
        let e: &om_coord::CoordReceipt = e;
        (Digest(e.digest().0), &e.body().kind)
    };
    log.entries().iter().map(of).collect()
}

/// The agents the coordinator opened with, each as far as it was read.
pub(crate) fn agents(log: &CoordLog) -> Vec<AgentStatus> {
    agents_of(&entries(log))
}

fn agents_of(entries: &Entries<'_>) -> Vec<AgentStatus> {
    let mut all: Vec<AgentStatus> = Vec::new();
    for (_, kind) in entries {
        match kind {
            CoordKind::Open { agents, .. } => all.extend(agents.iter().map(|a| AgentStatus {
                name: String::from_utf8_lossy(a).into_owned(),
                chain_head: Digest([0; 32]),
                entries: 0,
            })),
            CoordKind::Read {
                agent, upto, head, ..
            } => {
                if let Some(a) = all.iter_mut().find(|a| a.name.as_bytes() == agent) {
                    (a.chain_head, a.entries) = (Digest(head.0), upto + 1);
                }
            }
            _ => {}
        }
    }
    all
}

/// The most nudges a status shows. An order may name an older one too.
pub const MAX_NUDGES: usize = 64;

/// The tags of four bodies of a [`BusMessage`].
const PROPOSAL: u8 = 0x01;
const DONE: u8 = 0x02;
const NUDGE: u8 = 0x11;
const ANSWER: u8 = 0x13;

/// A message an entry of the chain took from an agent or sent it.
struct Named<'a> {
    agent: &'a [u8],
    entry: Digest,
    message: Digest32,
}

/// The messages that say what a person's answer or order can name now, in the
/// order of the chain: the proposals that came up, and the nudges and answers
/// that went down. The rule is the coordinator's own
/// (`om_coord::Coordinator`): a proposal is open from its `Took` to the
/// answer that names it, and nothing reaches an agent that has sent `Done`.
fn named<'a>(entries: &Entries<'a>) -> Vec<Named<'a>> {
    let mut all: Vec<Named<'a>> = Vec::new();
    for &(entry, kind) in entries {
        match kind {
            CoordKind::Took {
                agent, body: DONE, ..
            } => all.retain(|n| n.agent != agent),
            CoordKind::Took {
                agent,
                message,
                body: PROPOSAL,
                ..
            }
            | CoordKind::Sent {
                agent,
                message,
                body: NUDGE | ANSWER,
                ..
            } => all.push(Named {
                agent,
                entry,
                message: *message,
            }),
            _ => {}
        }
    }
    all
}

/// Whether the coordinator has read the close of `agent`'s chain: such an
/// agent takes no act any more, though it never sent `Done`.
fn read_to_its_close(spool: &Path, log: &CoordLog, agent: &[u8]) -> Result<bool, String> {
    let Some((read, _)) = log.read_of(agent) else {
        return Ok(false);
    };
    let tap =
        read_recorded_tap(spool, agent, log).map_err(|e| om_ir::OmError::from(e).to_string())?;
    let last = usize::try_from(read).ok().and_then(|n| n.checked_sub(1));
    let at = tap.chain.as_ref().and_then(|t| t.entries().get(last?));
    Ok(at.is_some_and(|e| matches!(e.body().kind, EntryKind::Close { .. })))
}

/// What a person can answer and order in the run in `folder`, of whose
/// coordinator `log` is the chain. The words are the agents' own. Where the
/// plan has something else answer proposals there are none to answer.
pub(crate) fn asks(
    root: &Path,
    folder: &str,
    log: &CoordLog,
) -> Result<(Vec<OpenProposal>, Vec<SentNudge>), String> {
    let entries = entries(log);
    let mut named = named(&entries);
    if named.is_empty() {
        return Ok(Default::default());
    }
    let run = root.join(RUNS).join(folder);
    let mut over = BTreeMap::new();
    for n in &named {
        if !over.contains_key(n.agent) {
            let is = read_to_its_close(&run.join("spool"), log, n.agent)?;
            over.insert(n.agent, is);
        }
    }
    named.retain(|n| !over[n.agent]);
    let store = store_of(&run)?;
    let mut said = Vec::new();
    for n in named {
        let bytes = store
            .get(&n.message)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| {
                format!(
                    "edge.seat: a message is not in the coordinator's store ({})",
                    n.message
                )
            })?;
        let body = BusMessage::decode(&bytes).map_err(|e| e.to_string())?.body;
        said.push((words(n.agent), n.entry, n.message, body));
    }
    let (mut open, nudges) = open_of(said);
    if policy_of(log, &store)?.answerer != AnswererPolicy::Seat {
        open.clear();
    }
    Ok((open, nudges))
}

/// The coordinator's store. It stands since the coordinator opened, and
/// opening would make one that is missing.
fn store_of(run: &Path) -> Result<DirStore, String> {
    let store = run.join("coord/store");
    if !store.is_dir() {
        return Err("edge.seat: the coordinator's store is not there".into());
    }
    DirStore::open(store).map_err(|e| e.to_string())
}

fn words(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// The proposals no answer names, and the newest nudges, of messages in the
/// order of the chain, each with its agent and its entry.
fn open_of(said: Vec<(String, Digest, Digest32, BusBody)>) -> (Vec<OpenProposal>, Vec<SentNudge>) {
    let mut open: Vec<OpenProposal> = Vec::new();
    let mut nudges = Vec::new();
    for (agent, entry, message, body) in said {
        match body {
            BusBody::Proposal(p) => open.push(OpenProposal {
                agent,
                entry,
                proposal: Digest(message.0),
                why: words(&p.why),
                approach: words(&p.approach),
                ask: p.ask.map(|a| words(&a.text)),
            }),
            BusBody::Answer { proposal, .. } => open.retain(|o| o.proposal.0 != proposal.0),
            BusBody::Nudge { text, .. } => nudges.push(SentNudge {
                agent,
                entry,
                nudge: Digest(message.0),
                text: words(&text),
            }),
            _ => {}
        }
    }
    let old = nudges.len().saturating_sub(MAX_NUDGES);
    (open, nudges.split_off(old))
}

/// The end of the seat's queue of the run in `folder`.
pub(crate) fn queue(root: &Path, folder: &str) -> Result<SeatWriter, String> {
    let spool: PathBuf = root.join(RUNS).join(folder).join("spool");
    SeatWriter::open(&spool).map_err(|e| e.to_string())
}

/// What the coordinator made of an act.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Taken {
    /// Its entry about the act, and the message it sent for it.
    Sent {
        entry: Digest,
        message: Digest,
    },
    Refused(SeatRefusal),
    /// The chain closed without it.
    Closed,
    /// Neither, for as long as one waits.
    NotYet,
}

/// What a chain says of the act of digest `of`.
fn found(entries: &Entries<'_>, of: &Digest) -> Taken {
    for (i, (entry, kind)) in entries.iter().enumerate() {
        match kind {
            CoordKind::Seat { act, .. } if act.0 == of.0 => {
                // The chain holds a send right after it, once it is written.
                return match entries.get(i + 1) {
                    Some((_, CoordKind::Sent { message, .. })) => Taken::Sent {
                        entry: *entry,
                        message: Digest(message.0),
                    },
                    _ => Taken::NotYet,
                };
            }
            CoordKind::SeatRefused { act, why, .. } if act.0 == of.0 => {
                return Taken::Refused(*why)
            }
            CoordKind::Close { .. } => return Taken::Closed,
            _ => {}
        }
    }
    Taken::NotYet
}

/// Reads the chain until it says what became of the act, for at most
/// `within`.
pub(crate) fn taken(
    root: &Path,
    folder: &str,
    act: &Digest,
    within: Duration,
) -> Result<Taken, String> {
    let since = Instant::now();
    loop {
        if let Some(log) = journal(root, folder)? {
            match found(&entries(&log), act) {
                Taken::NotYet => {}
                done => return Ok(done),
            }
        }
        if since.elapsed() >= within {
            return Ok(Taken::NotYet);
        }
        std::thread::sleep(LOOK);
    }
}

pub(crate) fn refusal(why: SeatRefusal) -> &'static str {
    match why {
        SeatRefusal::NoAgent => "the coordinator has no such agent",
        SeatRefusal::AgentNotOpen => "the agent has not started, or it has finished",
        SeatRefusal::NoNudge => "the order names no nudge that was sent to the agent",
        SeatRefusal::NoProposal => "the answer names no proposal of the agent that is open",
        SeatRefusal::NotTheAnswerer => "the plan does not have the seat answer proposals",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with(more: &[CoordKind], ask: impl Fn(&Entries<'_>)) {
        let d = |n| Digest32([n; 32]);
        let mut all = vec![
            CoordKind::Open {
                policy: d(1),
                agents: vec![b"a".to_vec(), b"b".to_vec()],
            },
            CoordKind::Read {
                agent: b"a".to_vec(),
                run: d(2),
                upto: 4,
                head: d(3),
            },
        ];
        all.extend_from_slice(more);
        let of = |(i, k)| (Digest([100 + i as u8; 32]), k);
        ask(&all.iter().enumerate().map(of).collect());
    }

    #[test]
    fn an_answer_closes_its_own_proposal_and_the_newest_nudges_are_shown() {
        use om_harness::ir::harness_loop::bus::{Proposal, Signal, Trigger};
        let d = |n| Digest32([n; 32]);
        let of = |n: u8, body| ("a".to_string(), Digest([n + 1; 32]), d(n), body);
        let ask = |n| {
            let p = Proposal {
                goal: d(0),
                number: 1,
                trigger: Trigger::StallLimit { stalled: 1 },
                tried: vec![],
                findings: vec![],
                failed_calls: vec![],
                known: vec![],
                why: vec![b'w', n],
                approach: b"by hand".to_vec(),
                research: None,
                hypothesis: None,
                ask: None,
            };
            of(n, BusBody::Proposal(Box::new(p)))
        };
        let answer = BusBody::Answer {
            proposal: d(1),
            verdict: Verdict::Approve,
        };
        let mut said = vec![ask(1), ask(2), of(3, answer)];
        for n in 100..101 + MAX_NUDGES as u8 {
            let nudge = BusBody::Nudge {
                signal: Signal::Seat,
                evidence: vec![],
                text: vec![b'n'],
            };
            said.push(of(n, nudge));
        }
        let (open, nudges) = open_of(said);
        assert_eq!(
            open.iter().map(|o| o.proposal.0[0]).collect::<Vec<_>>(),
            [2]
        );
        assert_eq!((open[0].entry.0[0], nudges[0].entry.0[0]), (3, 102));
        assert_eq!(nudges.len(), MAX_NUDGES);
        let ends = (nudges[0].nudge.0[0], nudges[MAX_NUDGES - 1].nudge.0[0]);
        assert_eq!(ends, (101, 100 + MAX_NUDGES as u8));
    }

    #[test]
    fn a_store_that_is_not_there_is_not_made_by_looking() {
        let run = std::env::temp_dir().join(format!("om-ares-no-store-{}", std::process::id()));
        std::fs::create_dir_all(&run).unwrap();
        assert!(store_of(&run).err().unwrap().contains("is not there"));
        assert!(!run.join("coord").exists());
        std::fs::remove_dir(&run).unwrap();
    }

    /// Review 2 of om-coord: what an agent left behind the read part of its
    /// tap does not hide whether it closed.
    #[test]
    fn bytes_behind_the_read_part_of_a_tap_hide_nothing() {
        use om_coord::{Coordinator, SpoolCoordinator};
        use om_harness::ir::harness_loop::bus::CoordinatorPolicy;
        use om_harness::ir::harness_loop::{LoopEntryBody, LoopOutcome};
        let run = std::env::temp_dir().join(format!("om-ares-close-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&run);
        let (spool, names) = (run.join("spool"), [b"a".to_vec()]);
        let mut side = SpoolCoordinator::open(&spool, &names).unwrap();
        let policy = CoordinatorPolicy::with_defaults(4);
        let store = DirStore::open(run.join("coord/store")).unwrap();
        let journal = run.join("coord/coord.log");
        let mut c = Coordinator::open_journaled(policy, &names, store, None, &journal).unwrap();
        let open = EntryKind::Open {
            plan: Digest32([1; 32]),
            model: Digest32([9; 32]),
            window: 1000,
        };
        let close = EntryKind::Close {
            outcome: LoopOutcome::Cancelled,
            turns: 0,
            tool_calls: 0,
            tokens: 0,
            summary: None,
        };
        let (mut tap, mut prev) = (Vec::new(), Digest32::ZERO);
        assert!(!read_to_its_close(&spool, c.log(), b"a").unwrap());
        for (seq, kind, closed) in [(0, open, false), (1, close, true)] {
            let body = LoopEntryBody { prev, seq, kind }.encode();
            prev = om_harness::sha256(&body);
            tap.extend_from_slice(&(body.len() as u32).to_le_bytes());
            tap.extend_from_slice(&body);
            tap.extend_from_slice(&prev.0);
            std::fs::write(spool.join("a/tap.log"), &tap).unwrap();
            c.pump(&mut side).unwrap();
            let junk = [&tap[..], &[0; 40]].concat();
            std::fs::write(spool.join("a/tap.log"), junk).unwrap();
            assert_eq!(read_to_its_close(&spool, c.log(), b"a"), Ok(closed));
        }
        std::fs::remove_dir_all(&run).unwrap();
    }

    fn seat(n: u8, seq: u32) -> CoordKind {
        CoordKind::Seat {
            agent: b"a".to_vec(),
            act: Digest32([n; 32]),
            seq,
        }
    }

    fn sent(n: u8, seq: u32) -> CoordKind {
        CoordKind::Sent {
            agent: b"a".to_vec(),
            message: Digest32([n; 32]),
            body: 0x11,
            seq,
        }
    }

    #[test]
    fn nothing_of_an_agent_that_is_done_can_be_named() {
        let took = |agent: &[u8], n, body| CoordKind::Took {
            agent: agent.to_vec(),
            message: Digest32([n; 32]),
            body,
            seq: 1,
        };
        let all = [
            took(b"a", 5, PROPOSAL),
            took(b"b", 6, PROPOSAL),
            sent(7, 1),
            took(b"a", 8, DONE),
        ];
        let of = |e: &Entries<'_>| {
            let named = named(e);
            let of = |n: &Named<'_>| (n.agent[0], n.message.0[0], n.entry.0[0]);
            named.iter().map(of).collect::<Vec<_>>()
        };
        let before = [(b'a', 5, 102), (b'b', 6, 103), (b'a', 7, 104)];
        with(&all[..3], |e| assert_eq!(of(e), before));
        with(&all, |e| assert_eq!(of(e), before[1..2]));
    }

    #[test]
    fn an_act_is_found_only_once_its_message_stands_and_never_for_another() {
        let d = |n| Digest([n; 32]);
        let refused = CoordKind::SeatRefused {
            agent: b"b".to_vec(),
            act: Digest32([6; 32]),
            seq: 2,
            why: SeatRefusal::AgentNotOpen,
        };
        with(&[], |e| assert_eq!(found(e, &d(7)), Taken::NotYet));
        with(&[seat(7, 1)], |e| {
            assert_eq!(found(e, &d(7)), Taken::NotYet)
        });
        with(
            &[
                seat(7, 1),
                sent(8, 1),
                refused,
                CoordKind::Close { sent: 1, took: 0 },
            ],
            |e| {
                let done = Taken::Sent {
                    entry: d(102),
                    message: d(8),
                };
                assert_eq!(found(e, &d(7)), done);
                let late = Taken::Refused(SeatRefusal::AgentNotOpen);
                assert_eq!(found(e, &d(6)), late);
                assert_eq!(found(e, &d(5)), Taken::Closed);
                let read = agents_of(e);
                let shown: Vec<_> = read
                    .iter()
                    .map(|a| (a.name.as_str(), a.entries, a.chain_head.0[0]))
                    .collect();
                assert_eq!(shown, [("a", 5, 3), ("b", 0, 0)]);
            },
        );
    }

    /// The coordinator's own bounds, asked before anything is written.
    #[test]
    fn an_act_the_coordinator_would_not_read_is_none() {
        let nudge = |agent: &str, text: &str| SeatAct::Nudge {
            agent: agent.into(),
            text: text.into(),
        };
        let good = act(&nudge("a", "look"), [1; 32], 3).unwrap();
        assert_eq!((good.seq, good.principal.0), (3, [1; 32]));
        for (bad, who) in [
            (nudge("a", ""), 1),
            (nudge("", "x"), 1),
            (nudge("a/b", "x"), 1),
            (nudge("a", &"x".repeat(1 << 20)), 1),
            (nudge("a", "x"), 0),
            (
                SeatAct::Order {
                    agent: "a".into(),
                    nudge: Digest([0; 32]),
                },
                1,
            ),
        ] {
            assert!(act(&bad, [who; 32], 1).is_err(), "{bad:?}");
        }
    }
}
