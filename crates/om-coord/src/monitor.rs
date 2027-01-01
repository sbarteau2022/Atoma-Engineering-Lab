//! The coordinator's monitor: soft signals read from a subagent's chain
//! prefix (card section 3.1), and the grace that turns an ignored nudge into
//! an order.
//!
//! Provenance: written in this repository 2026-12-22, packet COORD-2, from
//! evidence/review/coord-r22.txt (sections 3.1 and 3.4). No source file is
//! carried.
//!
//! Everything here is a function of the chain prefix and the policy: the
//! model's words are never read. The monitor costs no model call.
//!
//! # The calls
//!
//! The calls of a prefix are the calls of its `Turn` receipts, in chain
//! order, each named by [`CallAt`] (the receipt's turn, the call's index in
//! it). A call is *failing* when it was refused (`Refused`, `Gated`), failed
//! at the executor (`ExecutorFailed`), or ran and did not end well (`Ran`
//! with an exit code other than 0, a signal, a timeout, the output limit or a
//! tool error). Every other disposition is not failing and breaks a streak.
//!
//! # The signals
//!
//! - **repeated call**: among the last `repeat_window` calls, one pair of
//!   (name digest, argument digest) occurs at least `repeat_count` times.
//!   When several pairs do, the one whose newest occurrence is newest. The
//!   evidence is its occurrences in the window (the newest 16).
//! - **failing calls**: the calls at the end of the prefix that are failing,
//!   at least `failing_streak` of them in a row. The evidence is that streak
//!   (the newest 16).
//! - **spend without movement**: the tokens of the last `Turn` receipt minus
//!   those of the receipt of the turn of the last attempt that moved (zero
//!   when there is none: the run's start), above the policy's envelope. No
//!   envelope, no signal. The evidence is the calls after that turn (the
//!   newest 16); with no call there, the signal cannot be evidenced and does
//!   not fire.
//!
//! # Grace
//!
//! A signal fires only with evidence newer than the evidence of any message
//! already sent for it (the *floor*), so old calls never fire twice. Per
//! agent and signal ([`Grace`]):
//!
//! - nothing sent: a **nudge**;
//! - a nudge sent and not yet taken in: nothing (it has not been read);
//! - a nudge taken in: if the newest evidence call is at or after the point
//!   it was taken in and its turn is within `grace_turns` of the turn it was
//!   taken in, an **order** naming the nudge's digest; past the grace, a new
//!   nudge;
//! - an order sent: nothing more for that signal until the agent's next
//!   proposal is taken in, which starts every signal of that agent over
//!   (the floors stay).
//!
//! # Taken in
//!
//! The subagent records each down message it takes in as an `Inbox` entry
//! naming the message's digest (packet COORD-1), right after the `Input`
//! reading whose read of the bus took it in. The monitor reads those entries
//! directly (packet COORD-3; until then it read them through a hook that
//! no real chain fed). The point a message was taken at is read from the
//! last `Input` entry before its `Inbox` entry, as the loop orders them
//! (`agent/run.rs`: `poll_bus` after the `TurnStart` and `AfterTool`
//! readings, the pause's wait before its `AwaitAnswer` reading):
//!
//! - after `TurnStart` of turn `t`, every call of `t` counts as after it;
//! - after `AwaitAnswer` of turn `t`, also every call of `t`: the pause runs
//!   at the head of the step of turn `t`, before its `TurnStart` reading
//!   and its model call, and its reading carries that turn's number;
//! - after `AfterTool(i)`, the calls from `i + 1`; after `BeforeCall(i)`,
//!   the calls from `i`;
//! - after any other point, where the loop takes nothing in, only the
//!   calls of later turns, which is the safe side.
//!
//! A chain of a plan without a coordination policy holds no `Inbox` entry,
//! so under it a nudge is never known to be read and never becomes an
//! order.

use om_harness::ir::harness::{Digest32, Ended};
use om_harness::ir::harness_loop::bus::{CallAt, CoordinatorPolicy, Signal, MAX_EVIDENCE};
use om_harness::ir::harness_loop::{
    CallRefusal, Disposition, EntryKind, InputPoint, LoopEntryBody, LoopOutcome,
};
use std::collections::BTreeMap;

/// One call of the prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallSeen {
    pub at: CallAt,
    /// The name digest of the call's record.
    pub name: Digest32,
    /// Its argument digest.
    pub args: Digest32,
    /// Module text, "The calls".
    pub failing: bool,
}

/// A down message the agent's chain records as taken in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TakenIn {
    pub message: Digest32,
    /// The turn it was taken in.
    pub turn: u32,
    /// The first call that counts as made after it.
    pub mark: CallAt,
    /// The sequence number of the entry that records it.
    pub seq: u64,
}

/// What the monitor reads of a chain prefix.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChainFacts {
    pub calls: Vec<CallSeen>,
    /// How many of the last calls failed in a row.
    pub failing_streak: usize,
    /// The tokens of the last `Turn` receipt.
    pub tokens_total: u64,
    /// The turn of the last attempt that moved, if any.
    pub moved_turn: Option<u32>,
    /// Tokens since that attempt's turn receipt, or since the start.
    pub spend_since: u64,
    pub taken: Vec<TakenIn>,
    /// The outcome, when the prefix ends with a `Close`.
    pub closed: Option<LoopOutcome>,
}

fn failing(d: &Disposition) -> bool {
    match d {
        Disposition::Refused(CallRefusal::NotGranted) => false,
        Disposition::Refused(_) | Disposition::Gated { .. } => true,
        Disposition::ExecutorFailed { .. } => true,
        Disposition::Ran { ended, .. } => !matches!(ended, Ended::Exited(0) | Ended::ToolReturned),
        _ => false,
    }
}

/// The facts of a chain, kept while it grows: an entry costs the same
/// however long the chain is.
#[derive(Clone, Debug, Default)]
pub struct ChainReader {
    facts: ChainFacts,
    /// The tokens each turn's receipt names.
    turn_tokens: BTreeMap<u32, u64>,
    last_input: Option<(u32, InputPoint)>,
}

impl ChainReader {
    pub fn facts(&self) -> &ChainFacts {
        &self.facts
    }

    /// Adds the chain's next entry.
    pub fn push(&mut self, entry: &LoopEntryBody) {
        let facts = &mut self.facts;
        match &entry.kind {
            EntryKind::Inbox { message, .. } => {
                let (turn, mark) = match self.last_input {
                    None => (0, CallAt { turn: 1, call: 0 }),
                    Some((turn, point)) => (turn, mark_after(turn, point)),
                };
                facts.taken.push(TakenIn {
                    message: *message,
                    turn,
                    mark,
                    seq: entry.seq,
                });
            }
            EntryKind::Input { turn, point, .. } => self.last_input = Some((*turn, *point)),
            EntryKind::Turn(body) => {
                for (i, c) in body.calls.iter().enumerate() {
                    let failing = failing(&c.disposition);
                    facts.failing_streak = if failing { facts.failing_streak + 1 } else { 0 };
                    facts.calls.push(CallSeen {
                        at: CallAt {
                            turn: body.turn,
                            call: i as u32,
                        },
                        name: c.name,
                        args: c.args,
                        failing,
                    });
                }
                facts.tokens_total = body.tokens_total;
                self.turn_tokens.insert(body.turn, body.tokens_total);
            }
            EntryKind::Attempt(a) if a.moved => facts.moved_turn = Some(a.turn),
            EntryKind::Close { outcome, .. } => facts.closed = Some(*outcome),
            _ => return,
        }
        let baseline = match facts.moved_turn {
            None => 0,
            // The attempt is minted before its turn's receipt; a chain that
            // ends between the two has spent nothing since.
            Some(t) => *self.turn_tokens.get(&t).unwrap_or(&facts.tokens_total),
        };
        facts.spend_since = facts.tokens_total.saturating_sub(baseline);
    }
}

/// The facts of a whole chain prefix.
#[cfg(test)]
pub fn read_chain(prefix: &[LoopEntryBody]) -> ChainFacts {
    let mut r = ChainReader::default();
    prefix.iter().for_each(|e| r.push(e));
    r.facts
}

fn mark_after(turn: u32, point: InputPoint) -> CallAt {
    match point {
        InputPoint::TurnStart | InputPoint::AwaitAnswer(_) => CallAt { turn, call: 0 },
        InputPoint::BeforeCall(i) => CallAt { turn, call: i },
        InputPoint::AfterTool(i) => CallAt {
            turn,
            call: i.saturating_add(1),
        },
        _ => CallAt {
            turn: turn.saturating_add(1),
            call: 0,
        },
    }
}

/// What made a signal fire, for its nudge's text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FiredDetail {
    /// The pair occurs `count` times in the last `window` calls (`window` is
    /// less than the policy's while the run has fewer calls).
    Repeated { count: u32, window: u32 },
    /// `streak` failing calls in a row.
    Failing { streak: u32 },
    /// `spent` tokens since the last attempt that moved (or since the start
    /// when `since_moved` is false), above `envelope`.
    Spend {
        spent: u64,
        envelope: u64,
        since_moved: bool,
    },
}

/// A signal and the calls that are its evidence (1 ..= 16, ascending).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fired {
    pub signal: Signal,
    pub evidence: Vec<CallAt>,
    pub detail: FiredDetail,
}

/// The one maker of a signal's evidence: the newest calls, in order, each
/// once, no more than a message may name. `calls` are given newest first. It
/// changes nothing on a chain in the order of a run, which is all that comes
/// here; a message made of it encodes whatever came.
fn evidence(calls: impl Iterator<Item = CallAt>) -> Vec<CallAt> {
    let mut calls: Vec<CallAt> = calls.filter(|c| c.turn > 0).take(MAX_EVIDENCE).collect();
    calls.sort_unstable();
    calls.dedup();
    calls
}

/// The signals the facts show under the policy, in the order repeated call,
/// failing calls, spend without movement.
pub fn fired(facts: &ChainFacts, policy: &CoordinatorPolicy) -> Vec<Fired> {
    let mut out = Vec::new();
    let calls = &facts.calls;

    let w = policy.repeat_window as usize;
    let window = &calls[calls.len().saturating_sub(w)..];
    let mut best: Option<(CallAt, Vec<CallAt>)> = None;
    for c in window {
        let hits: Vec<CallAt> = window
            .iter()
            .filter(|o| o.name == c.name && o.args == c.args)
            .map(|o| o.at)
            .collect();
        if hits.len() >= policy.repeat_count as usize {
            let last = *hits.last().expect("hits holds c");
            if best.as_ref().is_none_or(|(b, _)| last > *b) {
                best = Some((last, hits));
            }
        }
    }
    if let Some((_, hits)) = best {
        out.push(Fired {
            signal: Signal::RepeatedCall,
            detail: FiredDetail::Repeated {
                count: hits.len() as u32,
                window: window.len() as u32,
            },
            evidence: evidence(hits.into_iter().rev()),
        });
    }

    let streak = facts.failing_streak;
    if streak >= policy.failing_streak as usize {
        out.push(Fired {
            signal: Signal::FailingCalls,
            detail: FiredDetail::Failing {
                streak: streak as u32,
            },
            evidence: evidence(calls.iter().rev().take(streak).map(|c| c.at)),
        });
    }

    if let Some(envelope) = &policy.envelope {
        if facts.spend_since > envelope.tokens {
            // Turns only go up, so the first call that is not after the move
            // ends the search.
            let after = evidence(
                calls
                    .iter()
                    .rev()
                    .take_while(|c| facts.moved_turn.is_none_or(|t| c.at.turn > t))
                    .map(|c| c.at),
            );
            if !after.is_empty() {
                out.push(Fired {
                    signal: Signal::SpendWithoutMovement,
                    detail: FiredDetail::Spend {
                        spent: facts.spend_since,
                        envelope: envelope.tokens,
                        since_moved: facts.moved_turn.is_some(),
                    },
                    evidence: after,
                });
            }
        }
    }
    out
}

fn list(calls: &[CallAt]) -> String {
    calls
        .iter()
        .map(|c| format!("turn {} call {}", c.turn, c.call))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The text of the nudge for a fired signal. Built from the chain's facts
/// only, so replay rebuilds the same bytes. At most 4096 bytes: the
/// evidence is at most 16 calls.
pub fn nudge_text(f: &Fired) -> Vec<u8> {
    let at = list(&f.evidence);
    let text = match f.detail {
        FiredDetail::Repeated { count, window } => format!(
            "Coordinator nudge (repeated_call): the same tool with the same arguments was called \
             {count} times in your last {window} calls, at {at}. The same call again will not \
             give another result: change what you call, or step back and reassess."
        ),
        FiredDetail::Failing { streak } => format!(
            "Coordinator nudge (failing_calls): your last {streak} calls were refused, failed at \
             the executor or ended non-zero, at {at}. Read why before the next call; do not \
             retry them unchanged."
        ),
        // The owner's rule (2026-12-24): an agent sees no telemetry and no
        // budget. So the spend nudge names the calls and asks for the act;
        // the tokens spent and the envelope stay in the signal's facts, the
        // chain and the report, and never reach the agent.
        FiredDetail::Spend { since_moved, .. } => {
            let since = if since_moved {
                "the last attempt that moved"
            } else {
                "the run began"
            };
            format!(
                "Coordinator nudge (spend_without_movement): no attempt has moved since {since}, \
                 with calls at {at}. Make an attempt at the gate, or step back and reassess the \
                 approach."
            )
        }
    };
    text.into_bytes()
}

/// What the grace answers for a fired signal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Planned {
    Nudge,
    /// An order naming the ignored nudge.
    Order {
        nudge: Digest32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Quiet,
    Nudged { message: Digest32 },
    Ordered,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SignalState {
    phase: Phase,
    floor: Option<CallAt>,
}

/// The grace of one agent: per signal, what was sent and the newest call
/// already used as evidence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grace {
    states: [SignalState; 3],
}

impl Default for Grace {
    fn default() -> Grace {
        Grace {
            states: [SignalState {
                phase: Phase::Quiet,
                floor: None,
            }; 3],
        }
    }
}

fn slot(signal: Signal) -> usize {
    usize::from(signal.tag() - 1)
}

impl Grace {
    /// What to send for `f`, if anything. See the module text.
    pub fn plan(&self, f: &Fired, facts: &ChainFacts, grace_turns: u32) -> Option<Planned> {
        let s = &self.states[slot(f.signal)];
        let last = *f.evidence.last()?;
        if s.floor.is_some_and(|floor| last <= floor) {
            return None;
        }
        match s.phase {
            Phase::Quiet => Some(Planned::Nudge),
            Phase::Ordered => None,
            Phase::Nudged { message } => {
                let t = facts.taken.iter().find(|t| t.message == message)?;
                if last < t.mark {
                    None
                } else if u64::from(last.turn) <= u64::from(t.turn) + u64::from(grace_turns) {
                    Some(Planned::Order { nudge: message })
                } else {
                    Some(Planned::Nudge)
                }
            }
        }
    }

    /// A nudge of that digest was sent for `f`.
    pub fn nudged(&mut self, f: &Fired, message: Digest32) {
        let s = &mut self.states[slot(f.signal)];
        s.phase = Phase::Nudged { message };
        s.floor = f.evidence.last().copied().max(s.floor);
    }

    /// An order was sent for `f`.
    pub fn ordered(&mut self, f: &Fired) {
        let s = &mut self.states[slot(f.signal)];
        s.phase = Phase::Ordered;
        s.floor = f.evidence.last().copied().max(s.floor);
    }

    /// The agent's proposal was taken in: every signal starts over. The
    /// floors stay, so the calls before the redesign never fire again.
    pub fn redesigned(&mut self) {
        for s in &mut self.states {
            s.phase = Phase::Quiet;
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use om_harness::ir::harness::{Dispatch, RefusalKind};
    use om_harness::ir::harness_loop::bus::SpendEnvelope;
    use om_harness::ir::harness_loop::{
        AttemptBody, CallRecord, CallRefusal, GateResult, TurnBody, TurnShape,
    };

    pub(crate) fn d(n: u8) -> Digest32 {
        Digest32([n; 32])
    }

    /// A call of a hand-built receipt: name and arguments by number, and
    /// whether it failed.
    #[derive(Clone, Copy)]
    pub(crate) struct C(pub u8, pub u8, pub bool);

    pub(crate) fn call(c: C) -> CallRecord {
        CallRecord {
            id: d(200),
            name: d(c.0),
            args: d(c.1),
            disposition: if c.2 {
                Disposition::Gated {
                    kind: RefusalKind::NoGrant,
                    dispatch: Dispatch::Process,
                }
            } else {
                Disposition::Ran {
                    dispatch: Dispatch::Process,
                    executor: d(201),
                    ended: Ended::Exited(0),
                    output: d(202),
                    output_len: 1,
                }
            },
            shown: d(203),
        }
    }

    pub(crate) fn turn(n: u32, calls: &[C], tokens_total: u64) -> EntryKind {
        EntryKind::Turn(TurnBody {
            turn: n,
            shape: TurnShape::Normal,
            lead_notice: None,
            request: d(210),
            request_len: 10,
            failures: vec![],
            reply: None,
            tail_notice: None,
            calls: calls.iter().map(|c| call(*c)).collect(),
            tokens_total,
            tool_calls_total: 0,
            idle_turns: 0,
        })
    }

    pub(crate) fn start(n: u32) -> EntryKind {
        EntryKind::Input {
            turn: n,
            point: InputPoint::TurnStart,
            elapsed_millis: 0,
            cancelled: false,
        }
    }

    pub(crate) fn attempt(turn: u32, moved: bool) -> EntryKind {
        EntryKind::Attempt(AttemptBody {
            turn,
            call: 0,
            number: 1,
            gate: d(220),
            approach: d(221),
            answers: 0,
            cause: d(222),
            changes: d(223),
            result: GateResult::Failed(d(224)),
            moved,
            stalled: !moved,
            stalled_total: 0,
        })
    }

    pub(crate) fn open() -> EntryKind {
        EntryKind::Open {
            plan: d(230),
            model: d(231),
            window: 1000,
        }
    }

    pub(crate) fn chain(kinds: Vec<EntryKind>) -> Vec<LoopEntryBody> {
        kinds
            .into_iter()
            .enumerate()
            .map(|(i, kind)| LoopEntryBody {
                prev: Digest32::ZERO,
                seq: i as u64,
                kind,
            })
            .collect()
    }

    /// The `Inbox` entry of a nudge of digest `d(n)` taken in.
    pub(crate) fn inbox(n: u8) -> EntryKind {
        EntryKind::Inbox {
            message: d(n),
            body: 0x11,
            seq: 1,
        }
    }

    /// The facts as they were read before finding COO-7: from the whole
    /// prefix at every entry.
    fn whole(prefix: &[LoopEntryBody]) -> ChainFacts {
        let mut facts = ChainFacts::default();
        let mut turn_tokens: Vec<(u32, u64)> = Vec::new();
        let mut last_input: Option<(u32, InputPoint)> = None;
        for entry in prefix {
            match &entry.kind {
                EntryKind::Inbox { message, .. } => {
                    let (turn, mark) = match last_input {
                        None => (0, CallAt { turn: 1, call: 0 }),
                        Some((turn, point)) => (turn, mark_after(turn, point)),
                    };
                    facts.taken.push(TakenIn {
                        message: *message,
                        turn,
                        mark,
                        seq: entry.seq,
                    });
                }
                EntryKind::Input { turn, point, .. } => last_input = Some((*turn, *point)),
                EntryKind::Turn(body) => {
                    for (i, c) in body.calls.iter().enumerate() {
                        facts.calls.push(CallSeen {
                            at: CallAt {
                                turn: body.turn,
                                call: i as u32,
                            },
                            name: c.name,
                            args: c.args,
                            failing: failing(&c.disposition),
                        });
                    }
                    facts.tokens_total = body.tokens_total;
                    turn_tokens.push((body.turn, body.tokens_total));
                }
                EntryKind::Attempt(a) if a.moved => facts.moved_turn = Some(a.turn),
                EntryKind::Close { outcome, .. } => facts.closed = Some(*outcome),
                _ => {}
            }
        }
        let baseline = match facts.moved_turn {
            None => 0,
            // The attempt is minted before its turn's receipt; a prefix that
            // ends between the two has spent nothing since.
            Some(t) => turn_tokens
                .iter()
                .rev()
                .find(|(turn, _)| *turn == t)
                .map_or(facts.tokens_total, |(_, tokens)| *tokens),
        };
        facts.failing_streak = facts.calls.iter().rev().take_while(|c| c.failing).count();
        facts.spend_since = facts.tokens_total.saturating_sub(baseline);
        facts
    }

    #[test]
    fn the_facts_kept_are_the_facts_of_the_whole_chain_after_every_entry() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut r = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n) as u32
        };
        for _ in 0..10_000 {
            let mut kinds = vec![open()];
            // Turns in and out of order, attempts before and after their
            // receipt: the reader is given what an agent wrote.
            for _ in 0..r(12) {
                let t = r(5);
                kinds.push(match r(6) {
                    0 => start(t),
                    1 => attempt(t, r(2) == 0),
                    2 => inbox(r(4) as u8),
                    _ => turn(t, &[C(r(3) as u8, 1, r(2) == 0)], u64::from(r(100))),
                });
            }
            let c = chain(kinds);
            let mut kept = ChainReader::default();
            for (i, e) in c.iter().enumerate() {
                kept.push(e);
                assert_eq!(*kept.facts(), whole(&c[..=i]), "{:?}", &c[..=i]);
            }
        }
    }

    fn policy() -> CoordinatorPolicy {
        CoordinatorPolicy::with_defaults(4)
    }

    fn signals(kinds: Vec<EntryKind>, p: &CoordinatorPolicy) -> Vec<Fired> {
        fired(&read_chain(&chain(kinds)), p)
    }

    #[test]
    fn a_repeated_call_fires_at_k_and_not_at_k_minus_one() {
        let p = policy();
        // k - 1 = 2 repeats of (1, 1) in the window.
        let two = vec![
            open(),
            start(1),
            turn(1, &[C(1, 1, false), C(2, 2, false)], 10),
            start(2),
            turn(2, &[C(1, 1, false)], 20),
        ];
        assert!(signals(two.clone(), &p).is_empty());
        let mut three = two;
        three.push(start(3));
        three.push(turn(3, &[C(3, 3, false), C(1, 1, false)], 30));
        let f = signals(three, &p);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].signal, Signal::RepeatedCall);
        assert_eq!(
            f[0].evidence,
            vec![
                CallAt { turn: 1, call: 0 },
                CallAt { turn: 2, call: 0 },
                CallAt { turn: 3, call: 1 }
            ]
        );
        assert_eq!(
            f[0].detail,
            FiredDetail::Repeated {
                count: 3,
                window: 5
            }
        );
    }

    #[test]
    fn a_repeat_outside_the_window_does_not_count() {
        let p = policy();
        // (9, 9) three times, then 7 other calls: only two are in the last 8.
        let calls = [
            C(9, 9, false),
            C(9, 9, false),
            C(1, 1, false),
            C(2, 2, false),
            C(3, 3, false),
            C(4, 4, false),
            C(5, 5, false),
            C(6, 6, false),
            C(9, 9, false),
        ];
        let kinds = vec![open(), start(1), turn(1, &calls[..], 10)];
        assert!(signals(kinds, &p).is_empty());
        // Same name, other arguments, is another pair.
        let kinds = vec![
            open(),
            start(1),
            turn(1, &[C(1, 1, false), C(1, 2, false), C(1, 3, false)], 10),
        ];
        assert!(signals(kinds, &p).is_empty());
    }

    #[test]
    fn failing_calls_fire_at_the_streak_and_a_success_breaks_it() {
        let p = policy();
        let three = vec![
            open(),
            start(1),
            turn(1, &[C(1, 1, true), C(2, 2, true), C(3, 3, true)], 10),
        ];
        assert!(signals(three.clone(), &p).is_empty());
        let mut four = three.clone();
        four.push(start(2));
        four.push(turn(2, &[C(4, 4, true)], 20));
        let f = signals(four, &p);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].signal, Signal::FailingCalls);
        assert_eq!(f[0].evidence.len(), 4);
        assert_eq!(f[0].detail, FiredDetail::Failing { streak: 4 });
        let mut broken = three;
        broken.push(start(2));
        broken.push(turn(2, &[C(5, 5, false), C(4, 4, true)], 20));
        assert!(signals(broken, &p).is_empty());
    }

    #[test]
    fn every_failing_disposition_counts_and_a_clean_end_does_not() {
        let ran = |ended| Disposition::Ran {
            dispatch: Dispatch::Process,
            executor: d(1),
            ended,
            output: d(2),
            output_len: 0,
        };
        for disp in [
            Disposition::Refused(CallRefusal::UnknownTool),
            Disposition::ExecutorFailed {
                dispatch: Dispatch::Process,
                executor: d(1),
            },
            ran(Ended::Exited(1)),
            ran(Ended::Signaled),
            ran(Ended::TimedOut),
            ran(Ended::OutputLimit),
            ran(Ended::ToolFailed),
        ] {
            assert!(failing(&disp), "{disp:?}");
        }
        for disp in [
            ran(Ended::Exited(0)),
            ran(Ended::ToolReturned),
            Disposition::FinishRefused { findings: d(3) },
        ] {
            assert!(!failing(&disp), "{disp:?}");
        }
    }

    #[test]
    fn spend_without_movement_needs_an_envelope_and_counts_from_the_last_move() {
        let kinds = vec![
            open(),
            start(1),
            turn(1, &[C(1, 1, false)], 500),
            attempt(2, true),
            turn(2, &[C(2, 2, false)], 900),
            start(3),
            turn(3, &[C(3, 3, false)], 1300),
        ];
        // No envelope, no signal, whatever the spend.
        assert!(signals(kinds.clone(), &policy()).is_empty());
        let envelope = |tokens| CoordinatorPolicy {
            envelope: Some(SpendEnvelope {
                tokens,
                runs: 4,
                margin_permille: 1000,
            }),
            ..policy()
        };
        let facts = read_chain(&chain(kinds.clone()));
        assert_eq!((facts.moved_turn, facts.spend_since), (Some(2), 400));
        // At the envelope: no signal; one under: the signal, with the
        // calls after the move as evidence.
        assert!(signals(kinds.clone(), &envelope(400)).is_empty());
        let f = signals(kinds, &envelope(399));
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].signal, Signal::SpendWithoutMovement);
        assert_eq!(f[0].evidence, vec![CallAt { turn: 3, call: 0 }]);
        assert_eq!(
            f[0].detail,
            FiredDetail::Spend {
                spent: 400,
                envelope: 399,
                since_moved: true
            }
        );
        // No call since the move: nothing to evidence it with.
        let idle = vec![
            open(),
            attempt(1, true),
            turn(1, &[C(1, 1, false)], 100),
            turn(2, &[], 900),
        ];
        assert!(signals(idle, &envelope(10)).is_empty());
        // No moved attempt: counted from the start.
        let none = vec![open(), turn(1, &[C(1, 1, false)], 50)];
        let f = signals(none, &envelope(49));
        assert_eq!(
            f[0].detail,
            FiredDetail::Spend {
                spent: 50,
                envelope: 49,
                since_moved: false
            }
        );
    }

    /// The owner's rule (2026-12-24): the agent sees no budget. The spend
    /// nudge's text holds neither the tokens spent nor the envelope.
    #[test]
    fn the_spend_nudge_tells_the_agent_no_tokens_and_no_envelope() {
        let none = vec![open(), turn(1, &[C(1, 1, false)], 123_457)];
        let p = CoordinatorPolicy {
            envelope: Some(SpendEnvelope {
                tokens: 98_765,
                runs: 4,
                margin_permille: 1000,
            }),
            ..policy()
        };
        let f = signals(none, &p).remove(0);
        let text = String::from_utf8(nudge_text(&f)).unwrap();
        assert!(text.starts_with("Coordinator nudge (spend_without_movement)"));
        for word in ["123457", "98765", "token", "envelope", "budget"] {
            assert!(!text.contains(word), "{word:?} in {text:?}");
        }
        assert!(text.contains("turn 1 call 0"), "{text}");
    }

    #[test]
    fn evidence_is_capped_at_sixteen_newest_calls() {
        let p = CoordinatorPolicy {
            repeat_window: 40,
            repeat_count: 3,
            ..policy()
        };
        let calls: Vec<C> = (0..20).map(|_| C(1, 1, true)).collect();
        let f = signals(vec![open(), turn(1, &calls, 10)], &p);
        assert_eq!(f.len(), 2);
        for x in &f {
            assert_eq!(x.evidence.len(), 16);
            assert_eq!(x.evidence[0], CallAt { turn: 1, call: 4 });
            assert!(nudge_text(x).len() <= 4096);
        }
    }

    /// Review 1, finding 7: the spend evidence as it was chosen before, by
    /// looking at every call of the chain.
    fn looked_at_all(facts: &ChainFacts) -> Vec<CallAt> {
        let after = |c: &&CallSeen| facts.moved_turn.is_none_or(|t| c.at.turn > t);
        let calls = facts.calls.iter().rev().filter(after);
        let mut newest: Vec<_> = calls.take(MAX_EVIDENCE).map(|c| c.at).collect();
        newest.reverse();
        newest
    }

    #[test]
    fn the_spend_evidence_is_what_a_look_at_every_call_gives() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut r = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n) as u32
        };
        let p = CoordinatorPolicy {
            envelope: Some(SpendEnvelope {
                tokens: 1,
                runs: 4,
                margin_permille: 1000,
            }),
            ..policy()
        };
        let (mut full, mut short) = (0, 0);
        for _ in 0..10_000 {
            let mut kept = ChainReader::default();
            let mut kinds = vec![open()];
            for t in 1..=1 + r(16) {
                if r(8) == 0 {
                    kinds.push(attempt(t, r(2) == 0));
                }
                let calls: Vec<C> = (0..r(5)).map(|_| C(r(4) as u8, 1, r(2) == 0)).collect();
                kinds.push(turn(t, &calls, u64::from(t) * 10));
            }
            for e in chain(kinds) {
                kept.push(&e);
                let facts = kept.facts();
                let want = looked_at_all(facts);
                let spend = |f: &Fired| f.signal == Signal::SpendWithoutMovement;
                let got = fired(facts, &p).into_iter().find(spend);
                if facts.spend_since > 1 && !want.is_empty() {
                    full += usize::from(want.len() == MAX_EVIDENCE);
                    short += usize::from(facts.moved_turn.is_some());
                    assert_eq!(got.expect("it fires").evidence, want);
                } else {
                    assert_eq!(got, None);
                }
            }
        }
        assert!(full > 1000 && short > 1000, "{full} {short}");
    }

    /// Calls in any order and number make evidence that a message can hold.
    #[test]
    fn evidence_is_in_order_and_each_once_whatever_calls_come() {
        let at = |turn, call| CallAt { turn, call };
        let given = [at(3, 1), at(2, 9), at(3, 1), at(0, 4), at(7, 0)];
        assert_eq!(evidence(given.into_iter()), [at(2, 9), at(3, 1), at(7, 0)]);
        assert_eq!(evidence((1..99).map(|t| at(t, 0))).len(), MAX_EVIDENCE);
    }

    fn fire(kinds: &[EntryKind]) -> (ChainFacts, Fired) {
        let facts = read_chain(&chain(kinds.to_vec()));
        let f = fired(&facts, &policy()).remove(0);
        (facts, f)
    }

    #[test]
    fn a_nudge_taken_in_and_fired_again_within_grace_is_an_order() {
        let mut kinds = vec![
            open(),
            start(1),
            turn(1, &[C(1, 1, true), C(1, 1, true), C(1, 1, true)], 10),
        ];
        let mut g = Grace::default();
        let (facts, f) = fire(&kinds);
        assert_eq!(g.plan(&f, &facts, 3), Some(Planned::Nudge));
        g.nudged(&f, d(50));
        // The same prefix again: no new evidence, nothing.
        assert_eq!(g.plan(&f, &facts, 3), None);
        // A new repeat before the nudge is taken in: nothing yet.
        kinds.push(start(2));
        kinds.push(turn(2, &[C(1, 1, true)], 20));
        let (facts, f) = fire(&kinds);
        assert_eq!(g.plan(&f, &facts, 3), None);
        // Taken in at turn 3; a repeat in turn 3 is within grace.
        kinds.push(start(3));
        kinds.push(inbox(50));
        kinds.push(turn(3, &[C(1, 1, true)], 30));
        let (facts, f) = fire(&kinds);
        assert_eq!(facts.taken[0].turn, 3);
        assert_eq!(g.plan(&f, &facts, 3), Some(Planned::Order { nudge: d(50) }));
        g.ordered(&f);
        // After the order, quiet until the agent redesigns.
        kinds.push(start(4));
        kinds.push(turn(4, &[C(1, 1, true)], 40));
        let (facts, f) = fire(&kinds);
        assert_eq!(g.plan(&f, &facts, 3), None);
        g.redesigned();
        assert_eq!(g.plan(&f, &facts, 3), Some(Planned::Nudge));
    }

    #[test]
    fn the_same_signal_past_the_grace_is_a_new_nudge() {
        let base = vec![
            open(),
            start(1),
            turn(1, &[C(1, 1, true), C(1, 1, true), C(1, 1, true)], 10),
            start(2),
            inbox(60),
        ];
        let (facts, f) = fire(&base);
        let mut g = Grace::default();
        assert_eq!(g.plan(&f, &facts, 3), Some(Planned::Nudge));
        g.nudged(&f, d(60));
        // Taken in at turn 2; turn 5 is the edge (2 + 3), turn 6 is past it.
        let mut at_edge = base.clone();
        at_edge.push(turn(5, &[C(1, 1, true)], 20));
        let (facts, f) = fire(&at_edge);
        assert_eq!(g.plan(&f, &facts, 3), Some(Planned::Order { nudge: d(60) }));
        let mut past = base;
        past.push(turn(6, &[C(1, 1, true)], 20));
        let (facts, f) = fire(&past);
        assert_eq!(g.plan(&f, &facts, 3), Some(Planned::Nudge));
    }

    #[test]
    fn calls_before_the_point_of_taking_in_do_not_count_as_again() {
        // Taken in after tool 1 of turn 2: calls 0 and 1 of turn 2 are
        // before it, call 2 after.
        let after_tool = |i| EntryKind::Input {
            turn: 2,
            point: InputPoint::AfterTool(i),
            elapsed_millis: 0,
            cancelled: false,
        };
        let mut g = Grace::default();
        let first = vec![
            open(),
            start(1),
            turn(1, &[C(1, 1, true), C(1, 1, true), C(1, 1, true)], 10),
        ];
        let (facts, f) = fire(&first);
        assert_eq!(g.plan(&f, &facts, 3), Some(Planned::Nudge));
        g.nudged(&f, d(70));
        let before = vec![
            open(),
            start(1),
            turn(1, &[C(1, 1, true), C(1, 1, true), C(1, 1, true)], 10),
            start(2),
            after_tool(1),
            inbox(70),
            turn(2, &[C(1, 1, true), C(1, 1, true)], 20),
        ];
        let (facts, f) = fire(&before);
        assert_eq!(facts.taken[0].mark, CallAt { turn: 2, call: 2 });
        assert_eq!(g.plan(&f, &facts, 3), None);
        let mut after = before;
        after.pop();
        after.push(turn(2, &[C(1, 1, true), C(1, 1, true), C(1, 1, true)], 20));
        let (facts, f) = fire(&after);
        assert_eq!(g.plan(&f, &facts, 3), Some(Planned::Order { nudge: d(70) }));
    }

    #[test]
    fn a_nudge_with_no_inbox_entry_never_becomes_an_order() {
        // The chain of a plan without a coordination policy, or one whose
        // reads have not taken the nudge in yet: no `Inbox` entry.
        let kinds = vec![
            open(),
            start(1),
            turn(1, &[C(1, 1, true), C(1, 1, true), C(1, 1, true)], 10),
            start(2),
            turn(2, &[C(1, 1, true)], 20),
        ];
        let facts = read_chain(&chain(kinds));
        assert!(facts.taken.is_empty());
        let f = fired(&facts, &policy()).remove(0);
        let mut g = Grace::default();
        g.nudged(
            &Fired {
                evidence: vec![CallAt { turn: 1, call: 2 }],
                ..f.clone()
            },
            d(80),
        );
        assert_eq!(g.plan(&f, &facts, 3), None);
    }

    #[test]
    fn a_message_taken_in_during_the_pause_counts_the_calls_of_that_turn() {
        // The pause of redesign 1 runs at the head of turn 3's step: its
        // reading carries turn 3, and turn 3's calls come after it.
        let await_answer = EntryKind::Input {
            turn: 3,
            point: InputPoint::AwaitAnswer(1),
            elapsed_millis: 0,
            cancelled: false,
        };
        let mut g = Grace::default();
        let first = vec![
            open(),
            start(1),
            turn(1, &[C(1, 1, true), C(1, 1, true), C(1, 1, true)], 10),
        ];
        let (facts, f) = fire(&first);
        assert_eq!(g.plan(&f, &facts, 3), Some(Planned::Nudge));
        g.nudged(&f, d(90));
        let kinds = vec![
            open(),
            start(1),
            turn(1, &[C(1, 1, true), C(1, 1, true), C(1, 1, true)], 10),
            start(2),
            turn(2, &[C(2, 2, false)], 20),
            await_answer,
            inbox(90),
            start(3),
            turn(3, &[C(1, 1, true)], 30),
        ];
        let (facts, f) = fire(&kinds);
        assert_eq!(
            (facts.taken[0].turn, facts.taken[0].mark),
            (3, CallAt { turn: 3, call: 0 })
        );
        assert_eq!(g.plan(&f, &facts, 3), Some(Planned::Order { nudge: d(90) }));
    }

    #[test]
    fn a_closed_chain_reads_its_outcome() {
        let kinds = vec![
            open(),
            EntryKind::Close {
                outcome: LoopOutcome::Stalled,
                turns: 0,
                tool_calls: 0,
                tokens: 0,
                summary: None,
            },
        ];
        let facts = read_chain(&chain(kinds));
        assert_eq!(facts.closed, Some(LoopOutcome::Stalled));
    }
}
