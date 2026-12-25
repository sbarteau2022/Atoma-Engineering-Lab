//! Where a finished team stands when one of its agents is put back to the
//! start of a turn: the recovery line (packet TEAM-STEP, ONE_MIND.md
//! §8.4.66.1).
//!
//! Provenance: written in this repository, 2026-12-25. No source file is
//! carried. The line and the domino effect are those of rollback recovery
//! in message-passing systems (Elnozahy, Alvisi, Wang and Johnson, 2002).
//!
//! The coordinator keeps a beginning of its chain that ends between two of
//! its operations; each agent stands at the start of one of its turns or at
//! its end. In the answer no message was taken in that was not sent, and
//! nothing was read or taken from an agent that it has not made. It is the
//! latest such line in which the agent asked for stands where it was asked.

use super::log::{CoordLog, CoordReceipt};
use om_harness::agent::{start_of_turn, LoopLog, LoopReceipt};
use om_harness::ir::harness_loop::bus::CoordKind;
use om_harness::ir::harness_loop::EntryKind;
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::BTreeMap;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.coord.line: {what} ({detail})"))
}

/// What an agent had done on the bus after the first entries of its chain.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Place {
    /// `None`: the end of the run.
    pub turn: Option<u32>,
    /// The chain's entries so far.
    pub entries: usize,
    /// The messages sent, in order. The done message has no entry.
    pub sent: Vec<Digest32>,
    /// The messages taken in, in order.
    pub taken: Vec<Digest32>,
}

impl Place {
    /// The place after `entries`, the beginning of a chain up to a turn.
    pub fn before(turn: u32, entries: &[LoopReceipt]) -> Place {
        let mut place = Place {
            turn: Some(turn),
            entries: entries.len(),
            ..Place::default()
        };
        for e in entries {
            match &e.body().kind {
                EntryKind::Outbox { message, .. } => place.sent.push(*message),
                EntryKind::Inbox { message, .. } => place.taken.push(*message),
                _ => {}
            }
        }
        place
    }
}

/// The line: what of the coordinator's chain is kept, and where each agent
/// of `runs` stands, in the order given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Line {
    pub kept: usize,
    pub places: Vec<Place>,
}

/// True when the entry reads or takes nothing past the places. An agent
/// that is not in `at` never began.
fn within(kind: &CoordKind, at: &BTreeMap<&[u8], &Place>) -> bool {
    let has = |agent: &[u8], message: &Digest32| {
        at.get(agent)
            .is_some_and(|p| p.turn.is_none() || p.sent.contains(message))
    };
    match kind {
        CoordKind::Read { agent, upto, .. } => at
            .get(agent.as_slice())
            .is_some_and(|p| *upto < p.entries as u64),
        CoordKind::Took { agent, message, .. } => has(agent, message),
        CoordKind::Accept { members, .. } => members.iter().all(|(a, m)| has(a, m)),
        _ => true,
    }
}

/// The line of a finished team whose agent `agent` stands at the start of
/// `turn`. `runs` are the chains of the agents that ran, and `log` the
/// coordinator's.
pub fn line(
    log: &CoordLog,
    runs: &[(&[u8], &LoopLog)],
    agent: &[u8],
    turn: u32,
) -> Result<Line, OmError> {
    let entries = log.entries();
    let opened_once = |e: &&CoordReceipt| {
        use CoordKind::{Governed, Seat, SeatRefused};
        matches!(
            e.body().kind,
            Governed { .. } | Seat { .. } | SeatRefused { .. }
        )
    };
    if let Some(e) = entries.iter().find(opened_once) {
        return Err(refuse(
            "a coordinator that is governed or has a seat is not begun again from its middle",
            format!("entry={}", e.body().seq),
        ));
    }
    let closed = |e: &CoordReceipt| matches!(e.body().kind, CoordKind::Close { .. });
    if !entries.last().is_some_and(closed) {
        return Err(refuse(
            "the coordinator's chain has no close entry",
            format!("entries={}", entries.len()),
        ));
    }
    let ends_at = |chain: &LoopLog| Place {
        turn: None,
        ..Place::before(0, chain.entries())
    };
    let mut places = Vec::with_capacity(runs.len());
    for (name, chain) in runs {
        places.push(match *name == agent {
            true => {
                let start = start_of_turn(chain, turn)?;
                Place::before(turn, &chain.entries()[..start.entry])
            }
            false => ends_at(chain),
        });
    }
    if !runs.iter().any(|(name, _)| *name == agent) {
        return Err(refuse(
            "no such agent ran",
            format!("agent={}", String::from_utf8_lossy(agent)),
        ));
    }
    let mut kept = entries.len() - 1;
    loop {
        let at: BTreeMap<&[u8], &Place> = runs.iter().map(|(n, _)| *n).zip(&places).collect();
        // What reads or takes begins an operation of the coordinator: what
        // it sends and asks follows from it.
        let past = entries.iter().position(|e| !within(&e.body().kind, &at));
        kept = past.unwrap_or(kept).min(kept);
        let mut sent: BTreeMap<&[u8], Vec<Digest32>> = BTreeMap::new();
        for e in &entries[..kept] {
            if let CoordKind::Sent { agent, message, .. } = &e.body().kind {
                sent.entry(agent).or_default().push(*message);
            }
        }
        let mut moved = false;
        for ((name, chain), place) in runs.iter().zip(&mut places) {
            let had = sent.get(name).map_or(&[][..], Vec::as_slice);
            if had.starts_with(&place.taken) {
                continue;
            }
            if *name == agent {
                return Err(refuse(
                    "the agent took in a message before that turn which another agent's going \
                     back unsends; ask for an earlier turn",
                    format!("agent={}, turn={turn}", String::from_utf8_lossy(name)),
                ));
            }
            // The first turn always is one: nothing is taken before it.
            let turns = place.turn.map_or(last_turn(chain), |t| t - 1);
            *place = (1..=turns)
                .rev()
                .find_map(|t| {
                    let start = start_of_turn(chain, t).ok()?;
                    let place = Place::before(t, &chain.entries()[..start.entry]);
                    had.starts_with(&place.taken).then_some(place)
                })
                .ok_or_else(|| {
                    refuse(
                        "an agent has no turn to go back to",
                        format!("agent={}", String::from_utf8_lossy(name)),
                    )
                })?;
            moved = true;
        }
        if !moved {
            return Ok(Line { kept, places });
        }
    }
}

fn last_turn(chain: &LoopLog) -> u32 {
    let turn = |e: &LoopReceipt| match &e.body().kind {
        EntryKind::Turn(t) => Some(t.turn),
        _ => None,
    };
    chain.entries().iter().filter_map(turn).max().unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::super::coordinator::tests::{d, loop_log, taken};
    use super::super::monitor::tests::{open, start, turn};
    use super::*;

    fn log(kinds: Vec<CoordKind>) -> CoordLog {
        let mut log = CoordLog::default();
        let agents = vec![b"a".to_vec(), b"b".to_vec()];
        let policy = d(9);
        let count = |up: bool| {
            let is = |k: &&CoordKind| match k {
                CoordKind::Sent { .. } => !up,
                CoordKind::Took { .. } => up,
                _ => false,
            };
            kinds.iter().filter(is).count() as u32
        };
        let (sent, took) = (count(false), count(true));
        log.mint(CoordKind::Open { policy, agents }).unwrap();
        for kind in kinds.into_iter().chain([CoordKind::Close { sent, took }]) {
            log.mint(kind).unwrap();
        }
        log
    }

    fn read(of: (&[u8], &LoopLog), upto: u64) -> CoordKind {
        CoordKind::Read {
            agent: of.0.to_vec(),
            run: of.1.entries()[0].digest(),
            upto,
            head: of.1.entries()[upto as usize].digest(),
        }
    }

    fn sent(agent: &[u8], message: Digest32) -> CoordKind {
        CoordKind::Sent {
            agent: agent.to_vec(),
            message,
            body: 0x11,
            seq: 1,
        }
    }

    /// The up queue can be ahead of the tap: a message is taken in before
    /// the entry that sent it is read.
    #[test]
    fn a_message_not_yet_sent_is_not_taken_in() {
        let proposal = EntryKind::Outbox {
            message: d(1),
            body: 0x01,
            seq: 1,
        };
        let a = loop_log(vec![
            open(),
            start(1),
            turn(1, &[], 10),
            start(2),
            turn(2, &[], 10),
            proposal,
            start(3),
            turn(3, &[], 10),
        ]);
        let a = (&b"a"[..], &a);
        let took = CoordKind::Took {
            agent: b"a".to_vec(),
            message: d(1),
            body: 0x01,
            seq: 1,
        };
        let log = log(vec![read(a, 2), took, read(a, 7)]);
        let kept = |turn| line(&log, &[a], b"a", turn).unwrap().kept;
        assert_eq!([kept(1), kept(2), kept(3)], [1, 2, 3]);
    }

    /// `b` goes back for a message unsent, the reading of what it then has
    /// not done is unmade, and with it the message `a` had taken in.
    #[test]
    fn going_back_can_reach_the_agent_asked_for() {
        let a = loop_log(vec![
            open(),
            start(1),
            turn(1, &[], 10),
            start(2),
            taken(d(1), 1),
            turn(2, &[], 10),
            start(3),
            turn(3, &[], 10),
        ]);
        let b = loop_log(vec![
            open(),
            start(1),
            turn(1, &[], 11),
            start(2),
            turn(2, &[], 11),
            start(3),
            taken(d(2), 1),
            turn(3, &[], 11),
        ]);
        let (a, b) = ((&b"a"[..], &a), (&b"b"[..], &b));
        let log = log(vec![
            read(a, 2),
            read(b, 5),
            sent(b"a", d(1)),
            read(a, 7),
            sent(b"b", d(2)),
        ]);
        let e = line(&log, &[a, b], b"a", 3).unwrap_err().to_string();
        assert!(
            e.contains("ask for an earlier turn") && e.contains("turn=3"),
            "{e}"
        );
        let two = line(&log, &[a, b], b"a", 2).unwrap();
        assert_eq!((two.kept, two.places[0].turn), (2, Some(2)));
        assert_eq!((two.places[1].turn, two.places[1].entries), (Some(3), 5));
        let end = line(&log, &[a, b], b"b", 3).unwrap();
        assert_eq!(end.places[1].turn, Some(3));
    }
}
