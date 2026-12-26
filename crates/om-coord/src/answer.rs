//! The coordinator's answers to a redesign proposal (card section 3.5): the
//! rule answerer, the default, and the model answerer, opt-in. A third
//! choice, the seat (packet EDGE-4), has the coordinator send no answer of
//! its own below the redesign bound; the bound's Stop applies to it too.
//!
//! Provenance: written in this repository 2026-12-22, packet COORD-2, from
//! evidence/review/coord-r22.txt (sections 3.3 and 3.5). No source file is
//! carried.
//!
//! # The rule answerer
//!
//! In this order:
//!
//! 1. **Stop** when the brigade's redesign total, this proposal included,
//!    passes the policy's `redesign_bound`. This holds under the model
//!    answerer too, and the model is not asked: the bound is a rule of the
//!    brigade, not a judgment.
//! 2. **Amend** when another agent of the brigade already proposed the same
//!    approach (SHA-256 of the proposal's approach text) for the same goal
//!    and then failed with it: it proposed again after it (it redesigned
//!    again), or its run closed with any outcome but `Finished`. The text
//!    names that agent, its proposal's digest and what showed the failure.
//!    Only earlier epochs are read. Of several such proposals, the one with
//!    the earliest rank, then the smallest message digest, is named.
//! 3. **Approve** otherwise. Approving the agent's own proposal is the
//!    default on purpose: card section 2.4 is the competing prediction that
//!    an answering coordinator costs tokens and buys nothing.
//!
//! # The model answerer
//!
//! Past the bound check, the coordinator asks its own model through a
//! [`ModelPort`] whose identity is the policy's. The request is one system
//! text and one user text that renders the proposal, the precedent the rule
//! would name (or none) and the brigade's total; no tools. The request's
//! encoding and the reply's encoding are stored by digest and an `Asked`
//! entry names both, so replay reads the reply and asks no model. A reply
//! whose text is 1 ..= 16384 bytes of UTF-8 and was not cut by the output
//! limit is sent as an amend, verbatim; any other reply, and a failed call,
//! sends nothing (the agent's silence rule applies) and the words are kept
//! in the coordinator's faults.

use om_harness::agent::ModelPort;
use om_harness::ir::harness_loop::bus::{Proposal, Trigger, Verdict, MAX_BUS_TEXT_BYTES};
use om_harness::ir::harness_loop::{LoopOutcome, Message, ModelReply, ModelRequest, Sampling};
use om_ir::digest::Digest32;
use std::collections::BTreeMap;

/// A proposal the coordinator took, in the order taken.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProposalSeen {
    /// Its arrival rank (finding H-02): the proposals of one epoch of
    /// concurrent arrivals share a rank, and a later epoch has a larger
    /// one. A proposal taken outside any epoch has a rank of its own.
    pub rank: u64,
    pub agent: Vec<u8>,
    /// The digest of the message that carried it.
    pub message: Digest32,
    pub goal: Digest32,
    /// SHA-256 of the proposal's approach text.
    pub approach: Digest32,
    pub number: u32,
}

/// How an agent's run ended, as its chain's `Close` entry says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClosedRun {
    pub outcome: LoopOutcome,
    /// The `Close` entry's sequence number and digest.
    pub seq: u64,
    pub digest: Digest32,
}

/// What showed that an earlier proposal failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailedWith {
    /// The same agent proposed again after it: the digest of that later
    /// proposal's message.
    RedesignedAgain { proposal: Digest32 },
    /// The agent's run closed with an outcome other than `Finished`.
    Closed(ClosedRun),
}

/// Another agent's earlier proposal of the same approach for the same goal,
/// and its failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Precedent {
    pub earlier: ProposalSeen,
    pub failed: FailedWith,
}

/// The precedent for a proposal of `agent` with this goal and approach:
/// a proposal of another agent in `history` with the same goal and
/// approach whose failure `history` or `closes` shows (the agent proposed
/// again after it, or its run closed other than finished). `history` is
/// what the decision may read: under epochs (finding H-02) only the
/// proposals of earlier epochs. Of several, the one of the earliest rank,
/// then the smallest message digest, so the order within an epoch never
/// chooses it.
pub fn precedent(
    history: &[ProposalSeen],
    closes: &BTreeMap<Vec<u8>, ClosedRun>,
    agent: &[u8],
    goal: Digest32,
    approach: Digest32,
) -> Option<Precedent> {
    history
        .iter()
        .enumerate()
        .filter_map(|(i, q)| {
            if q.agent == agent || q.goal != goal || q.approach != approach {
                return None;
            }
            let failed = history[i + 1..]
                .iter()
                .find(|r| r.agent == q.agent)
                .map(|r| FailedWith::RedesignedAgain {
                    proposal: r.message,
                })
                .or_else(|| {
                    closes
                        .get(&q.agent)
                        .filter(|c| c.outcome != LoopOutcome::Finished)
                        .map(|c| FailedWith::Closed(*c))
                })?;
            Some(Precedent {
                earlier: q.clone(),
                failed,
            })
        })
        .min_by_key(|p| (p.earlier.rank, p.earlier.message))
}

/// The amend text naming a precedent.
pub fn amend_text(p: &Precedent) -> Vec<u8> {
    let how = match p.failed {
        FailedWith::RedesignedAgain { proposal } => {
            format!("it then redesigned again (proposal {proposal})")
        }
        FailedWith::Closed(c) => format!(
            "its run then closed {:?} at entry {} ({})",
            c.outcome, c.seq, c.digest
        ),
    };
    format!(
        "Coordinator: agent {} of this brigade proposed this same approach for this goal as its \
         redesign {} (proposal {}), and {how}. Keep your diagnosis, change the approach where \
         that one failed, and check that point first.",
        String::from_utf8_lossy(&p.earlier.agent),
        p.earlier.number,
        p.earlier.message,
    )
    .into_bytes()
}

/// The stop text past the bound.
pub fn stop_text(total: u64, bound: u32) -> Vec<u8> {
    format!(
        "Coordinator: the brigade has made {total} redesigns, past its bound of {bound}. Stop \
         here; the run closes halted."
    )
    .into_bytes()
}

/// The rule answerer's verdict, given the bound check already passed.
pub fn rule_verdict(p: Option<&Precedent>) -> Verdict {
    match p {
        Some(p) => Verdict::Amend(amend_text(p)),
        None => Verdict::Approve,
    }
}

/// The system text of the model answerer's request.
pub const MODEL_ANSWERER_SYSTEM: &str =
    "You are the coordinator of a brigade of agents working on one codebase. An agent stopped, \
     reassessed what failed and why, and proposes a new approach. Answer it in a few sentences of \
     plain text: what to keep, what to change, and what to check first. Do not restate the \
     proposal.";

fn opt(d: &Option<Digest32>) -> String {
    d.map_or_else(|| "none".to_string(), |d| d.to_string())
}

/// The user text of the model answerer's request: the proposal and the
/// evidence, rendered. Every line comes from the proposal's typed fields,
/// the precedent and the totals, so replay renders the same bytes.
pub fn render_proposal(
    agent: &[u8],
    message: Digest32,
    p: &Proposal,
    precedent: Option<&Precedent>,
    total: u64,
    bound: u32,
) -> Vec<u8> {
    let trigger = match p.trigger {
        Trigger::StallLimit { stalled } => format!("stall limit ({stalled} stalled attempts)"),
        Trigger::SameApproach { refusals } => {
            format!("the same approach refused {refusals} times")
        }
        Trigger::Ordered { order } => format!("ordered by the coordinator (order {order})"),
    };
    let tried = if p.tried.is_empty() {
        "none".to_string()
    } else {
        p.tried
            .iter()
            .map(|(n, d)| format!("{n}: {d}"))
            .collect::<Vec<_>>()
            .join("; ")
    };
    let failed = if p.failed_calls.is_empty() {
        "none".to_string()
    } else {
        p.failed_calls
            .iter()
            .map(|c| format!("turn {} call {}", c.turn, c.call))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let ask = match &p.ask {
        None => "none".to_string(),
        Some(a) => format!("{}: {}", a.kind.word(), String::from_utf8_lossy(&a.text)),
    };
    let precedent = match precedent {
        Some(x) => String::from_utf8_lossy(&amend_text(x)).into_owned(),
        None => "none: no other agent failed with this approach for this goal".to_string(),
    };
    format!(
        "agent: {}\nproposal: {message}\ngoal: {}\nredesign number: {}\ntrigger: {trigger}\n\
         attempts tried: {tried}\nfindings of failed attempts: {}\nfailed calls: {failed}\n\
         known records: {}\nresearch record: {}\nhypothesis record: {}\nask: {ask}\n\
         brigade redesigns so far: {total}, bound {bound}\nprecedent: {precedent}\n\n\
         why it failed (the agent's words):\n{}\n\nthe new approach (the agent's words):\n{}\n",
        String::from_utf8_lossy(agent),
        p.goal,
        p.number,
        p.findings.len(),
        p.known.len(),
        opt(&p.research),
        opt(&p.hypothesis),
        String::from_utf8_lossy(&p.why),
        String::from_utf8_lossy(&p.approach),
    )
    .into_bytes()
}

/// The model answerer's request: the system text and the rendered proposal,
/// no tools.
pub fn model_request(user: Vec<u8>, sampling: Sampling) -> ModelRequest {
    ModelRequest {
        messages: vec![
            Message::System(MODEL_ANSWERER_SYSTEM.as_bytes().to_vec()),
            Message::User(user),
        ],
        tools: vec![],
        sampling,
    }
}

/// The amend text a reply gives, or why it gives none.
pub fn usable_reply(reply: &ModelReply) -> Result<Vec<u8>, String> {
    if reply.truncated {
        return Err("the model answerer's reply was cut by the output limit".to_string());
    }
    if reply.text.is_empty() || reply.text.len() > MAX_BUS_TEXT_BYTES {
        return Err(format!(
            "the model answerer's reply text is empty or longer than an amend (len={}, max={MAX_BUS_TEXT_BYTES})",
            reply.text.len()
        ));
    }
    if std::str::from_utf8(&reply.text).is_err() {
        return Err("the model answerer's reply text is not UTF-8".to_string());
    }
    Ok(reply.text.clone())
}

/// The opt-in model answerer: a model port, the sampling of its requests
/// and the wall budget of one call.
pub struct ModelAnswerer<'m> {
    pub(crate) port: &'m mut dyn ModelPort,
    pub(crate) sampling: Sampling,
    pub(crate) wall_millis: u64,
}

impl<'m> ModelAnswerer<'m> {
    pub fn new(port: &'m mut dyn ModelPort, sampling: Sampling, wall_millis: u64) -> Self {
        ModelAnswerer {
            port,
            sampling,
            wall_millis,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use om_harness::ir::harness_loop::bus::{Ask, AskKind, CallAt};

    fn d(n: u8) -> Digest32 {
        Digest32([n; 32])
    }

    fn seen(agent: &str, message: u8, goal: u8, approach: u8, number: u32) -> ProposalSeen {
        ProposalSeen {
            rank: u64::from(message),
            agent: agent.as_bytes().to_vec(),
            message: d(message),
            goal: d(goal),
            approach: d(approach),
            number,
        }
    }

    fn closed(outcome: LoopOutcome) -> ClosedRun {
        ClosedRun {
            outcome,
            seq: 40,
            digest: d(99),
        }
    }

    #[test]
    fn no_precedent_approves() {
        let history = vec![seen("a", 1, 7, 8, 1)];
        let closes = BTreeMap::new();
        // a has not failed with it yet.
        assert_eq!(precedent(&history, &closes, b"b", d(7), d(8)), None);
        assert_eq!(rule_verdict(None), Verdict::Approve);
        // Another goal, or another approach, is no precedent.
        let history = vec![seen("a", 1, 7, 8, 1), seen("a", 2, 7, 9, 2)];
        assert_eq!(precedent(&history, &closes, b"b", d(6), d(8)), None);
        assert_eq!(precedent(&history, &closes, b"b", d(7), d(5)), None);
        // The same agent is never its own precedent.
        assert_eq!(precedent(&history, &closes, b"a", d(7), d(8)), None);
    }

    #[test]
    fn a_later_redesign_by_the_other_agent_is_a_precedent() {
        let history = vec![seen("a", 1, 7, 8, 1), seen("a", 2, 7, 9, 2)];
        let p = precedent(&history, &BTreeMap::new(), b"b", d(7), d(8)).unwrap();
        assert_eq!(p.earlier, history[0]);
        assert_eq!(p.failed, FailedWith::RedesignedAgain { proposal: d(2) });
        let Verdict::Amend(text) = rule_verdict(Some(&p)) else {
            panic!("not an amend")
        };
        let text = String::from_utf8(text).unwrap();
        assert!(text.contains("agent a"), "{text}");
        assert!(text.contains(&d(1).to_string()), "{text}");
        assert!(text.contains(&d(2).to_string()), "{text}");
    }

    #[test]
    fn a_close_not_finished_is_a_precedent_and_a_finish_is_not() {
        let history = vec![seen("a", 1, 7, 8, 1)];
        let mut closes = BTreeMap::new();
        closes.insert(b"a".to_vec(), closed(LoopOutcome::Finished));
        assert_eq!(precedent(&history, &closes, b"b", d(7), d(8)), None);
        closes.insert(b"a".to_vec(), closed(LoopOutcome::Stalled));
        let p = precedent(&history, &closes, b"b", d(7), d(8)).unwrap();
        assert_eq!(p.failed, FailedWith::Closed(closed(LoopOutcome::Stalled)));
        let text = String::from_utf8(amend_text(&p)).unwrap();
        assert!(text.contains("Stalled at entry 40"), "{text}");
    }

    #[test]
    fn the_stop_text_names_the_total_and_the_bound() {
        let t = String::from_utf8(stop_text(5, 4)).unwrap();
        assert!(t.contains("5 redesigns") && t.contains("bound of 4"), "{t}");
    }

    /// The longest proposal an agent can send.
    #[test]
    fn the_request_of_the_longest_proposal_encodes() {
        use om_harness::ir::harness_loop::bus::{
            BusBody, BusMessage, MAX_FAILED_CALLS, MAX_PROPOSAL_LIST,
        };
        let words = vec![b'w'; MAX_BUS_TEXT_BYTES];
        let mut p = Proposal {
            goal: d(1),
            number: u32::MAX,
            trigger: Trigger::Ordered { order: d(2) },
            tried: (1..=MAX_PROPOSAL_LIST as u32).map(|n| (n, d(2))).collect(),
            findings: vec![d(3); MAX_PROPOSAL_LIST],
            failed_calls: (1..=MAX_FAILED_CALLS as u32)
                .map(|turn| CallAt { turn, call: 1 })
                .collect(),
            known: vec![d(3); MAX_PROPOSAL_LIST],
            why: words.clone(),
            approach: words.clone(),
            research: Some(d(5)),
            hypothesis: Some(d(6)),
            ask: Some(Ask {
                kind: AskKind::Question,
                text: words,
            }),
        };
        let user = render_proposal(&[b'a'; 64], d(9), &p, None, u64::MAX, u32::MAX);
        assert!(user.len() > 3 * MAX_BUS_TEXT_BYTES);
        let sampling = Sampling {
            temperature_milli: 0,
            top_p_milli: 1000,
            max_output_tokens: 512,
            seed: None,
        };
        model_request(user, sampling).encode().unwrap();
        // One byte more is no message.
        p.why.push(b'x');
        let message = BusMessage {
            agent: b"a".to_vec(),
            run: d(1),
            seq: 1,
            body: BusBody::Proposal(Box::new(p)),
        };
        assert!(message.encode().is_err());
    }

    #[test]
    fn the_request_renders_every_field_and_encodes() {
        let p = Proposal {
            goal: d(1),
            number: 2,
            trigger: Trigger::StallLimit { stalled: 3 },
            tried: vec![(1, d(2))],
            findings: vec![d(3)],
            failed_calls: vec![CallAt { turn: 4, call: 1 }],
            known: vec![],
            why: b"the parse fails on empty input".to_vec(),
            approach: b"guard the empty input".to_vec(),
            research: Some(d(5)),
            hypothesis: None,
            ask: Some(Ask {
                kind: AskKind::Question,
                text: b"in scope?".to_vec(),
            }),
        };
        let user = render_proposal(b"slice-a", d(9), &p, None, 2, 4);
        let text = String::from_utf8(user.clone()).unwrap();
        for part in [
            "agent: slice-a",
            "redesign number: 2",
            "stall limit (3 stalled attempts)",
            "turn 4 call 1",
            "ask: question: in scope?",
            "brigade redesigns so far: 2, bound 4",
            "guard the empty input",
            "hypothesis record: none",
        ] {
            assert!(text.contains(part), "{part}: {text}");
        }
        let request = model_request(
            user,
            Sampling {
                temperature_milli: 0,
                top_p_milli: 1000,
                max_output_tokens: 512,
                seed: Some(1),
            },
        );
        assert!(request.encode().is_ok());
    }
}
