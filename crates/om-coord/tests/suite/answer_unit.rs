//! Answerer unit tests (moved from `src/answer.rs`).
//!
//! Provenance: written in this repository (2027-01-01, packet PLAN-1, ONE_MIND.md §8.4.43).

use om_coord::answer::{
    amend_text, model_request, precedent, render_proposal, rule_verdict, stop_text, ClosedRun,
    FailedWith, ProposalSeen,
};
use om_harness::ir::harness::Digest32;
use om_harness::ir::harness_loop::bus::{
    Ask, AskKind, BusBody, BusMessage, CallAt, Proposal, Trigger, Verdict, MAX_BUS_TEXT_BYTES,
    MAX_FAILED_CALLS, MAX_PROPOSAL_LIST,
};
use om_harness::ir::harness_loop::{LoopOutcome, Sampling};
use std::collections::BTreeMap;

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
    assert_eq!(precedent(&history, &closes, b"b", d(7), d(8)), None);
    assert_eq!(rule_verdict(None), Verdict::Approve);
    let history = vec![seen("a", 1, 7, 8, 1), seen("a", 2, 7, 9, 2)];
    assert_eq!(precedent(&history, &closes, b"b", d(6), d(8)), None);
    assert_eq!(precedent(&history, &closes, b"b", d(7), d(5)), None);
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

#[test]
fn the_request_of_the_longest_proposal_encodes() {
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
        grant: None,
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
        grant: None,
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
    request.encode().unwrap();
}
