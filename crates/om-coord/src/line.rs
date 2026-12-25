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

/// The first of `entries` that reads or takes more of an agent than its place
/// holds. An agent that is not in `places` never began.
pub fn reads_past(entries: &[CoordReceipt], places: &[(&[u8], Place)]) -> Option<usize> {
    let at = places.iter().map(|(n, p)| (*n, p)).collect();
    entries.iter().position(|e| !within(&e.body().kind, &at))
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
        use CoordKind::{Governed, Lost, Seat, SeatRefused};
        matches!(
            e.body().kind,
            Governed { .. } | Seat { .. } | SeatRefused { .. } | Lost { .. }
        )
    };
    if let Some(e) = entries.iter().find(opened_once) {
        return Err(refuse(
            "a coordinator that was governed, whose seat was used, or that lost an agent, is not \
             begun again from its middle",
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

    /// Review 2: what an agent did after it was lost is in no entry, so there
    /// is no point in the chain it can be put back to.
    #[test]
    fn a_team_that_lost_an_agent_is_not_begun_again() {
        let a = loop_log(vec![open(), start(1), turn(1, &[], 10)]);
        let a = (&b"a"[..], &a);
        let log = log(vec![read(a, 2), CoordKind::lost(b"b", "why")]);
        let e = line(&log, &[a], b"a", 1).unwrap_err().to_string();
        assert!(e.contains("lost an agent") && e.contains("entry=2"), "{e}");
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

    /// Two agents propose in their turn 4, `a` is answered first, and is put
    /// back to turn 5, after its answer. The answer of `b` is unsent, and `b`
    /// goes back to the start of its turn 4. When the coordinator had read
    /// that start before it answered `a`, no line has both: it is refused,
    /// and turn 4 of `a` is not. Which it was is the order of delivery, no
    /// more (a test of whole runs met both, 2026-12-25).
    #[test]
    fn the_order_of_delivery_decides_whether_a_turn_can_be_gone_back_to() {
        let proposing = |own: u8, answer: u8| {
            let mut kinds = vec![open()];
            for t in 1..=5 {
                kinds.push(start(t));
                if t == 5 {
                    kinds.insert(kinds.len() - 1, taken(d(answer), 1));
                }
                kinds.push(turn(t, &[], 10));
                if t == 4 {
                    kinds.push(EntryKind::Outbox {
                        message: d(own),
                        body: 0x01,
                        seq: 1,
                    });
                }
            }
            loop_log(kinds)
        };
        let (a, b) = (proposing(1, 3), proposing(2, 4));
        let (a, b) = ((&b"a"[..], &a), (&b"b"[..], &b));
        let took = |of: &[u8], n| CoordKind::Took {
            agent: of.to_vec(),
            message: d(n),
            body: 0x01,
            seq: 1,
        };
        // Entry 7 is the start of turn 4, 9 the proposal, 10 the answer.
        let gone = |early: bool, turn| {
            let mut kinds = vec![read(b, 6), read(a, 9), took(b"a", 1), sent(b"a", d(3))];
            kinds.insert(if early { 1 } else { 4 }, read(b, 7));
            let rest = [read(a, 12), took(b"b", 2), sent(b"b", d(4)), read(b, 12)];
            line(&log([kinds, rest.to_vec()].concat()), &[a, b], b"a", turn)
        };
        let turns = |line: Line| [0, 1].map(|i: usize| line.places[i].turn);
        assert_eq!(turns(gone(false, 5).unwrap()), [Some(5), Some(4)]);
        let e = gone(true, 5).unwrap_err().to_string();
        assert!(e.contains("another agent's going back unsends"), "{e}");
        assert_eq!(turns(gone(true, 4).unwrap()), [Some(4), Some(4)]);
    }

    /// Three agents and a coordinator that made up what they did, one entry
    /// at a time and in any order, from a seed. The comparison is the second
    /// reader's (PR 268), who ran it over 6,000 histories.
    struct Made {
        chains: Vec<LoopLog>,
        log: CoordLog,
    }

    const NAMES: [&[u8]; 3] = [b"a", b"b", b"c"];

    fn made(seed: u64) -> Made {
        let mut state = seed.wrapping_mul(7919).wrapping_add(13);
        let mut below = |n: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as usize % n
        };
        let mut kinds: Vec<Vec<EntryKind>> = (0..3).map(|_| vec![open()]).collect();
        let want: Vec<u32> = (0..3).map(|_| 2 + below(4) as u32).collect();
        // Turns begun, and what the turn does next: begin, answer, send.
        let (mut turns, mut next) = ([0; 3], [0; 3]);
        let (mut up, mut down) = (vec![vec![]; 3], vec![vec![]; 3]);
        let (mut taken_in, mut took, mut read_to) = ([0; 3], [0; 3], [0; 3]);
        let mut log = CoordLog::default();
        let agents = NAMES.map(<[u8]>::to_vec).to_vec();
        let policy = d(9);
        log.mint(CoordKind::Open { policy, agents }).unwrap();
        let mut said = Vec::new();
        let mut messages = 0;
        loop {
            let live: Vec<usize> = (0..3)
                .filter(|i| turns[*i] < want[*i] || next[*i] != 0)
                .collect();
            if live.is_empty() && below(3) == 0 {
                break;
            }
            if !live.is_empty() && below(2) == 0 {
                let i = live[below(live.len())];
                if next[i] == 0 {
                    turns[i] += 1;
                    kinds[i].push(start(turns[i]));
                    next[i] = 1;
                } else if taken_in[i] < down[i].len() && below(3) != 0 {
                    let message = down[i][taken_in[i]];
                    taken_in[i] += 1;
                    kinds[i].push(taken(message, taken_in[i] as u32));
                } else if next[i] == 1 {
                    kinds[i].push(turn(turns[i], &[], 10));
                    next[i] = 2;
                } else if messages < 190 && below(2) == 0 {
                    messages += 1;
                    up[i].push(d(messages));
                    kinds[i].push(EntryKind::Outbox {
                        message: d(messages),
                        body: 0x01,
                        seq: up[i].len() as u32,
                    });
                } else {
                    next[i] = 0;
                }
                continue;
            }
            let i = below(3);
            if took[i] < up[i].len() && below(2) == 0 {
                said.push((i, Err(up[i][took[i]])));
                took[i] += 1;
            } else if read_to[i] < kinds[i].len() {
                read_to[i] += 1 + below(kinds[i].len() - read_to[i]);
                said.push((i, Ok(read_to[i] as u64 - 1)));
            } else {
                continue;
            }
            while messages < 190 && below(3) == 0 {
                let to = below(3);
                messages += 1;
                down[to].push(d(messages));
                said.push((to + 3, Err(d(messages))));
            }
        }
        let chains: Vec<LoopLog> = kinds.into_iter().map(loop_log).collect();
        let mut seq = [0; 6];
        for (i, what) in said {
            let agent = NAMES[i % 3];
            log.mint(match what {
                Ok(upto) => read((agent, &chains[i]), upto),
                Err(message) => {
                    seq[i] += 1;
                    let (agent, seq) = (agent.to_vec(), seq[i]);
                    match i < 3 {
                        true => CoordKind::Took {
                            agent,
                            message,
                            body: 0x01,
                            seq,
                        },
                        false => CoordKind::Sent {
                            agent,
                            message,
                            body: 0x11,
                            seq,
                        },
                    }
                }
            })
            .unwrap();
        }
        let (took, sent) = (seq[..3].iter().sum(), seq[3..].iter().sum());
        log.mint(CoordKind::Close { sent, took }).unwrap();
        Made { chains, log }
    }

    /// The rule as it is written, on one line: nothing kept reads or takes
    /// past a place, and what each agent took in was sent in what is kept.
    fn fits(kept: &[CoordReceipt], at: &[(&[u8], Place)]) -> bool {
        let sent_to = |name: &[u8]| -> Vec<Digest32> {
            let of = |e: &CoordReceipt| match &e.body().kind {
                CoordKind::Sent { agent, message, .. } if agent == name => Some(*message),
                _ => None,
            };
            kept.iter().filter_map(of).collect()
        };
        reads_past(kept, at).is_none() && at.iter().all(|(n, p)| sent_to(n).starts_with(&p.taken))
    }

    /// Against every line there is: the answer is the latest that fits, and
    /// a refusal means that none does.
    #[test]
    fn the_line_is_the_latest_of_all_that_fit() {
        let (mut whole, mut back, mut refused) = (0, 0, 0);
        for seed in 0..150 {
            let Made { chains, log } = made(seed);
            let runs: Vec<(&[u8], &LoopLog)> = NAMES.into_iter().zip(&chains).collect();
            // Each agent's places, the earliest first and its end last.
            let all: Vec<Vec<Place>> = chains
                .iter()
                .map(|c| {
                    let before = |t| {
                        let start = start_of_turn(c, t).unwrap();
                        Place::before(t, &c.entries()[..start.entry])
                    };
                    let end = Place {
                        turn: None,
                        ..Place::before(0, c.entries())
                    };
                    (1..=last_turn(c)).map(before).chain([end]).collect()
                })
                .collect();
            let ends: Vec<usize> = (1..log.len())
                .filter(|k| !matches!(log.entries()[*k].body().kind, CoordKind::Sent { .. }))
                .collect();
            let mut fit = Vec::new();
            for x in 0..all[0].len() {
                for y in 0..all[1].len() {
                    for z in 0..all[2].len() {
                        let which = [x, y, z];
                        let at: Vec<_> = (0..3)
                            .map(|i| (NAMES[i], all[i][which[i]].clone()))
                            .collect();
                        let kept = ends.iter().filter(|k| fits(&log.entries()[..**k], &at));
                        fit.extend(kept.map(|k| (*k, which)));
                    }
                }
            }
            for who in 0..3 {
                for t in 1..all[who].len() {
                    let of: Vec<_> = fit.iter().filter(|f| f.1[who] == t - 1).collect();
                    let got = line(&log, &runs, NAMES[who], t as u32);
                    if of.is_empty() {
                        refused += 1;
                        assert!(got.is_err(), "seed={seed} {who} {t}: {got:?}");
                        continue;
                    }
                    let got = got.unwrap();
                    let is =
                        [0, 1, 2].map(|i| all[i].iter().position(|p| *p == got.places[i]).unwrap());
                    assert!(of.contains(&&(got.kept, is)), "seed={seed} {who} {t}");
                    let later =
                        |f: &&(usize, [usize; 3])| f.0 > got.kept || (0..3).any(|i| f.1[i] > is[i]);
                    assert!(!of.iter().any(later), "seed={seed} {who} {t}");
                    match got.places.iter().filter(|p| p.turn.is_some()).count() {
                        1 => whole += 1,
                        _ => back += 1,
                    }
                }
            }
        }
        // Every kind of answer was met.
        assert!(
            whole > 100 && back > 100 && refused > 20,
            "{whole} {back} {refused}"
        );
    }
}
