//! A tool offered from a later user turn (packet HAR-LATE): it is in no
//! request before that turn, a call to it before then is refused by name,
//! it is offered from the first request of that turn on, the requests
//! before it are those of a plan without the tool, the report of a reset
//! says which tools are offered at that point, and the run replays with no
//! port.
//!
//! Provenance: written in this repository (2026-12-21). No code from other
//! repositories. The replies are a hand-built protocol case (see
//! `agent_kit`); the turn port is [`Turns`], a hand-built port whose
//! answers are typed values written here. Every run below is a real run of
//! the loop and every replay a real replay.

use super::agent_kit::replays;
use super::agent_kit::*;
use super::agent_reset::{
    big, get, kinds_of, rechain, resets_of, restate, shown_in, turns_of, with_reset, GOAL,
};
use super::agent_turns::{with_listed, yielding};
use om_harness::agent::sitrep::{self, facts, render};
use om_harness::agent::{TurnAnswer, TurnPort};
use om_harness::ir::harness::{Digest32, Dispatch, RefusalKind};
use om_harness::ir::harness_loop::{
    ArgValue, CallRefusal, Disposition, EntryKind, LaterTool, LoopOutcome, LoopPlan, LoopPlanParts,
    TurnPolicy, TurnSource,
};
use om_harness::{
    replay_loop, run_loop_ports, sha256, EnginePort, LoopLog, LoopPorts, LoopRun, ModelPort,
};
use om_ir::OmError;
use std::collections::VecDeque;

// ------------------------------------------------------------------- plans

/// `name` offered from user turn `from_turn`, under the prefix-stable
/// history the rule asks for.
fn later(mut p: LoopPlanParts, name: &str, from_turn: u32) -> LoopPlanParts {
    p.policy.prefix_stable = true;
    p.policy.turns.as_mut().unwrap().later_tools = vec![LaterTool {
        name: name.as_bytes().to_vec(),
        from_turn,
    }];
    p
}

/// The same parts with the tool taken out altogether.
fn without(mut p: LoopPlanParts, name: &str) -> LoopPlanParts {
    p.policy.turns.as_mut().unwrap().later_tools.clear();
    p.tools.retain(|t| t.offer.name != name.as_bytes());
    p
}

/// Text yields, the later turns from the port named `user`.
fn text_yields_from_port(mut p: LoopPlanParts) -> LoopPlanParts {
    p.policy.prefix_stable = true;
    p.policy.turns = Some(TurnPolicy {
        source: TurnSource::Port {
            name: b"user".to_vec(),
        },
        text_yields: true,
        later_tools: Vec::new(),
        no_finish: false,
    });
    p
}

fn counter(id: &str) -> om_harness::ir::harness_loop::NativeCall {
    native(
        id,
        "counter",
        &[("flag", ArgValue::Bool(true)), ("n", ArgValue::Int(3))],
    )
}

// ------------------------------------------------------------------- port

/// A hand-built turn port: these turns from 2, then the end.
struct Turns {
    answers: VecDeque<TurnAnswer>,
}

impl Turns {
    fn new(texts: &[&str]) -> Turns {
        let mut answers: VecDeque<TurnAnswer> = texts
            .iter()
            .enumerate()
            .map(|(k, t)| TurnAnswer::Turn {
                index: k as u32 + 2,
                text: t.as_bytes().to_vec(),
            })
            .collect();
        answers.push_back(TurnAnswer::End);
        Turns { answers }
    }
}

impl TurnPort for Turns {
    fn identity(&self) -> Digest32 {
        sha256(b"a hand-built later tool source")
    }

    fn next_turn(&mut self, _index: u32, _reply: &[u8]) -> Result<TurnAnswer, OmError> {
        self.answers
            .pop_front()
            .ok_or_else(|| OmError::Refused("asked again".to_string()))
    }
}

fn run(
    rig: &mut Rig,
    plan: &LoopPlan,
    model: &mut dyn ModelPort,
    turns: Option<&mut Turns>,
) -> LoopRun {
    let mut tools = EnginePort::new(&rig.engine);
    let ports = LoopPorts {
        turns: turns.map(|t| t as &mut dyn TurnPort),
        ..LoopPorts::default()
    };
    run_loop_ports(
        plan,
        model,
        &mut tools,
        &mut Clock::ticking(5),
        &mut rig.store,
        ports,
    )
    .unwrap_or_else(|e| panic!("the run aborted: {e}"))
}

// ------------------------------------------------------------------- reading

/// Whether each request offered the tool, in order.
fn offered(model: &HandBuilt, name: &str) -> Vec<bool> {
    model
        .requests
        .iter()
        .map(|r| r.tools.iter().any(|t| t.name == name.as_bytes()))
        .collect()
}

/// The model turn after which user turn `index` arrived.
fn arrived_after(run: &LoopRun, index: u32) -> u32 {
    run.log
        .entries()
        .iter()
        .find_map(|e| match &e.body().kind {
            EntryKind::UserTurn(u) if u.index == index => Some(u.after_turn),
            _ => None,
        })
        .unwrap_or_else(|| panic!("no user turn {index}"))
}

/// The facts verify, and the run replays with no port.
fn sound(rig: &mut Rig, plan: &LoopPlan, run: &LoopRun) -> sitrep::SitrepFacts {
    let f = facts(&run.log, plan, &rig.store).unwrap_or_else(|e| panic!("no facts: {e}"));
    sitrep::verify(&f, &run.log, plan, &rig.store).unwrap();
    replays(rig, plan, run);
    misses_every_file(rig, plan, run);
    f
}

// ------------------------------------------------------------------- tests

/// Under the yield tool and listed turns: `counter` from user turn 2 is in
/// no request of turn 1; a call to it then is refused naming the turn it
/// comes from and nothing runs; the first request of turn 2 offers it and a
/// call runs. The run replays with no port and its facts verify.
#[test]
fn a_later_tool_is_refused_by_name_before_its_turn_and_offered_from_it() {
    let mut rig = Rig::new("later-yield-tool");
    let plan = plan(later(with_listed(parts(), &["now count"]), "counter", 2));
    assert_eq!(&plan.encode()[12..14], &[14, 0]);
    let mut model = HandBuilt::replies(vec![
        calling(vec![counter("c1")]),
        calling(vec![yielding("y1", "not yet")]),
        calling(vec![counter("c2")]),
        calling(vec![yielding("y2", "counted")]),
    ]);
    let run = run(&mut rig, &plan, &mut model, None);
    assert_eq!(run.outcome, LoopOutcome::TurnsDone, "{:?}", run.faults);
    assert_eq!(arrived_after(&run, 2), 2);
    assert_eq!(offered(&model, "counter"), vec![false, false, true, true]);
    let turns = turns_of(&run);
    assert_eq!(
        turns[0].calls[0].disposition,
        Disposition::Refused(CallRefusal::NotYetOffered { from_turn: 2 })
    );
    let shown = shown_in(&model, 1, "c1");
    assert!(
        shown.contains("refused: this tool is offered from user turn 2, and this is user turn 1; it is not in this request's tool list and nothing ran (tool=\"counter\")"),
        "{shown}"
    );
    assert!(
        matches!(turns[2].calls[0].disposition, Disposition::Ran { .. }),
        "{:?}",
        turns[2].calls[0].disposition
    );
    let f = sound(&mut rig, &plan, &run);
    let t = f.policy.turns.as_ref().unwrap();
    assert_eq!(t.later_tools, vec![(b"counter".to_vec(), 2)]);
    // A chain whose refusal names another turn than the plan's is refused
    // by the facts and by replay.
    let mut kinds = kinds_of(&run.log);
    let at = kinds
        .iter()
        .position(|k| matches!(k, EntryKind::Turn(t) if t.turn == 1))
        .unwrap();
    let EntryKind::Turn(first) = &mut kinds[at] else {
        unreachable!()
    };
    first.calls[0].disposition = Disposition::Refused(CallRefusal::NotYetOffered { from_turn: 3 });
    let (bytes, head) = rechain(&run.log, &kinds);
    let forged = LoopLog::decode_verified(&bytes, head).unwrap();
    let e = facts(&forged, &plan, &rig.store).unwrap_err().to_string();
    assert!(
        e.contains("a not-yet-offered refusal of a tool the plan offers at this user turn, or naming another turn than the plan's"),
        "{e}"
    );
    assert!(replay_loop(&plan, &forged, &rig.store).is_err());
    // A chain in which the call before turn 2 went to the gate instead of
    // being refused (a disposition that needs no intent entry) is refused
    // by the facts.
    let mut kinds = kinds_of(&run.log);
    let EntryKind::Turn(first) = &mut kinds[at] else {
        unreachable!()
    };
    first.calls[0].disposition = Disposition::Gated {
        kind: RefusalKind::NoGrant,
        dispatch: Dispatch::Process,
    };
    let (bytes, head) = rechain(&run.log, &kinds);
    let forged = LoopLog::decode_verified(&bytes, head).unwrap();
    let e = facts(&forged, &plan, &rig.store).unwrap_err().to_string();
    assert!(
        e.contains("a call of a tool before the user turn the plan offers it from that the loop did not refuse"),
        "{e}"
    );
}

/// The requests before the tool's turn are the requests of the same plan
/// without the tool, byte for byte; the first request of its turn differs
/// from that plan's in its tool list and nowhere else.
#[test]
fn the_requests_before_the_turn_are_those_of_a_plan_without_the_tool() {
    let parts_with = later(with_listed(parts(), &["now count"]), "counter", 2);
    let parts_without = without(parts_with.clone(), "counter");
    let script = || {
        HandBuilt::replies(vec![
            calling(vec![echo("e1", "one")]),
            calling(vec![yielding("y1", "first")]),
            calling(vec![echo("e2", "two")]),
            calling(vec![yielding("y2", "second")]),
        ])
    };
    let mut rig_a = Rig::new("later-bytes-with");
    let plan_a = plan(parts_with);
    let mut a = script();
    let run_a = run(&mut rig_a, &plan_a, &mut a, None);
    let mut rig_b = Rig::new("later-bytes-without");
    let plan_b = plan(parts_without);
    let mut b = script();
    let run_b = run(&mut rig_b, &plan_b, &mut b, None);
    assert_eq!(run_a.outcome, LoopOutcome::TurnsDone, "{:?}", run_a.faults);
    assert_eq!(run_b.outcome, LoopOutcome::TurnsDone, "{:?}", run_b.faults);
    assert_eq!(a.requests.len(), 4);
    assert_eq!(b.requests.len(), 4);
    for n in 0..2 {
        assert_eq!(
            a.requests[n].encode().unwrap(),
            b.requests[n].encode().unwrap(),
            "request {n} before the tool's turn"
        );
    }
    for n in 2..4 {
        assert_eq!(a.requests[n].messages, b.requests[n].messages, "{n}");
        assert_eq!(a.requests[n].sampling, b.requests[n].sampling, "{n}");
        assert_ne!(a.requests[n].tools, b.requests[n].tools, "{n}");
        let mut added = b.requests[n].tools.clone();
        added.retain(|t| t.name != b"counter");
        let mut a_tools = a.requests[n].tools.clone();
        a_tools.retain(|t| t.name != b"counter");
        assert_eq!(a_tools, added, "only counter differs at {n}");
    }
    sound(&mut rig_a, &plan_a, &run_a);
    sound(&mut rig_b, &plan_b, &run_b);
}

/// Under text yields and the turn port: `counter` from user turn 3. A call
/// in turn 2 is refused naming turn 3; from the first request of turn 3 it
/// is offered and runs. The run replays with no port.
#[test]
fn under_text_yields_and_a_port_the_tool_comes_at_its_turn() {
    let mut rig = Rig::new("later-text-port");
    let plan = plan(later(text_yields_from_port(parts()), "counter", 3));
    let mut source = Turns::new(&["second", "third"]);
    let mut model = HandBuilt::replies(vec![
        say("a1"),
        calling(vec![counter("c1")]),
        say("a2"),
        calling(vec![counter("c2")]),
        say("a3"),
    ]);
    let run = run(&mut rig, &plan, &mut model, Some(&mut source));
    assert_eq!(run.outcome, LoopOutcome::TurnsDone, "{:?}", run.faults);
    assert_eq!(arrived_after(&run, 3), 3);
    assert_eq!(
        offered(&model, "counter"),
        vec![false, false, false, true, true]
    );
    let turns = turns_of(&run);
    assert_eq!(
        turns[1].calls[0].disposition,
        Disposition::Refused(CallRefusal::NotYetOffered { from_turn: 3 })
    );
    let shown = shown_in(&model, 2, "c1");
    assert!(
        shown.contains("offered from user turn 3, and this is user turn 2"),
        "{shown}"
    );
    assert!(matches!(
        turns[3].calls[0].disposition,
        Disposition::Ran { .. }
    ));
    sound(&mut rig, &plan, &run);
}

/// A reset during user turn 2 reports the later tool as not offered yet;
/// the facts at the end report it as offered now. The tool is offered from
/// the first request of turn 3 after the reset, and the run replays.
#[test]
fn a_reset_report_lists_the_tools_as_offered_at_that_point() {
    let mut rig = Rig::new("later-reset");
    let plan = plan(later(
        with_listed(
            with_reset(parts(), 500, 100, 2),
            &["the second message", "the third message"],
        ),
        "counter",
        3,
    ));
    let mut model = HandBuilt::replies(vec![
        calling(vec![yielding("y1", "done one")]),
        big(vec![echo("e1", "x")]),
        calling(vec![restate("r1", GOAL, "", "")]),
        calling(vec![yielding("y2", "done two")]),
        calling(vec![counter("c1")]),
        calling(vec![yielding("y3", "done three")]),
    ]);
    let run = run(&mut rig, &plan, &mut model, None);
    assert_eq!(run.outcome, LoopOutcome::TurnsDone, "{:?}", run.faults);
    let resets = resets_of(&run);
    assert_eq!(resets.len(), 1);
    let report = String::from_utf8(get(&rig, &resets[0].text)).unwrap();
    assert!(
        report.contains("  tool \"counter\" is offered from user turn 3: not offered yet\n"),
        "{report}"
    );
    let after = arrived_after(&run, 3) as usize;
    let offers = offered(&model, "counter");
    assert!(offers[..after].iter().all(|o| !o), "{offers:?}");
    assert!(offers[after..].iter().all(|o| *o), "{offers:?}");
    let f = sound(&mut rig, &plan, &run);
    let r = render(&f, 1 << 16).unwrap();
    assert!(
        r.text
            .contains("  tool \"counter\" is offered from user turn 3: offered now\n"),
        "{}",
        r.text
    );
}
