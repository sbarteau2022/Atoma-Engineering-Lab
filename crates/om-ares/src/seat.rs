//! A person's act on the seat of a run under way (packet EDGE-5, ONE_MIND.md
//! §3.4.2.1): from the request to the coordinator's own entry about it.
//!
//! The edge writes the seat's queue and nothing else of the run. What became
//! of an act is read from the coordinator's chain, verified from its first
//! entry at each reading; nothing here says that an act was acted on.
//!
//! Provenance: written in this repository (packet EDGE-5, 2026-12-25). No
//! source file is carried.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use om_coord::{CoordLog, SeatKind, SeatWriter};
use om_harness::ir::harness_loop::bus::{CoordKind, SeatRefusal, Verdict};
use om_ir::digest::Digest32;

use crate::root::RUNS;
use crate::view::{AgentStatus, Digest, SeatAct, SeatVerdict};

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
