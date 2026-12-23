//! A user turn that ends with a reply holding no tool call (packet
//! HAR-YIELD): the plan's switch, the `TextYield` entry, the turn source
//! asked with the reply's text, the next turn after the assistant message,
//! and replay with no turn port.
//!
//! Provenance: written in this repository (2026-12-20). No code from other
//! repositories. The replies are a hand-built protocol case (see
//! `agent_kit`); the turn port is [`Source`], a hand-built port whose
//! answers are typed values written here. Every run below is a real run of
//! the loop and every replay a real replay.

use super::agent_kit::replays;
use super::agent_kit::*;
use super::agent_reset::{big, get, kinds_of, rechain, restate, turns_of, with_reset, GOAL};
use super::agent_turns::with_listed;
use om_harness::agent::sitrep::{self, facts};
use om_harness::agent::{TurnAnswer, TurnPort};
use om_harness::ir::harness_loop::{
    Disposition, EntryKind, LoopOutcome, LoopPlan, LoopPlanParts, Message, NoticeRole, StopReason,
    TextYieldBody, TokenCeiling, TurnFrom, TurnPolicy, TurnSource, YieldNext,
};
use om_harness::{
    replay_loop, run_loop_ports, sha256, EnginePort, FaultSite, LoopLog, LoopPorts, LoopRun,
    ModelPort,
};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::VecDeque;

// ------------------------------------------------------------------- plans

/// The parts with a prefix-stable history and text yields from `source`.
fn with_text_yields(mut p: LoopPlanParts, source: TurnSource) -> LoopPlanParts {
    p.policy.prefix_stable = true;
    p.policy.turns = Some(TurnPolicy {
        source,
        text_yields: true,
        later_tools: Vec::new(),
        no_finish: false,
    });
    p
}

fn listed(later: &[&str]) -> TurnSource {
    TurnSource::Listed(later.iter().map(|t| t.as_bytes().to_vec()).collect())
}

fn port() -> TurnSource {
    TurnSource::Port {
        name: b"user".to_vec(),
    }
}

/// A reply the output limit cut, with no call.
fn cut(text: &str) -> om_harness::ir::harness_loop::ModelReply {
    reply(text, Vec::new(), StopReason::Length, usage(10, 5))
}

// ------------------------------------------------------------------- port

/// A hand-built turn port: typed answers served in order; it records what
/// it was asked.
struct Source {
    answers: VecDeque<Result<TurnAnswer, String>>,
    asked: Vec<(u32, Vec<u8>)>,
}

impl Source {
    fn new(answers: Vec<Result<TurnAnswer, String>>) -> Source {
        Source {
            answers: answers.into(),
            asked: Vec::new(),
        }
    }

    /// These turns, from 2, then the end.
    fn turns(texts: &[&str]) -> Source {
        let mut answers: Vec<Result<TurnAnswer, String>> = texts
            .iter()
            .enumerate()
            .map(|(i, t)| {
                Ok(TurnAnswer::Turn {
                    index: i as u32 + 2,
                    text: t.as_bytes().to_vec(),
                })
            })
            .collect();
        answers.push(Ok(TurnAnswer::End));
        Source::new(answers)
    }
}

impl TurnPort for Source {
    fn identity(&self) -> Digest32 {
        sha256(b"a hand-built text yield source")
    }

    fn next_turn(&mut self, index: u32, reply: &[u8]) -> Result<TurnAnswer, OmError> {
        self.asked.push((index, reply.to_vec()));
        match self.answers.pop_front() {
            Some(Ok(a)) => Ok(a),
            Some(Err(why)) => Err(OmError::Refused(why)),
            None => Err(OmError::Refused("asked again".to_string())),
        }
    }
}

fn run(
    rig: &mut Rig,
    plan: &LoopPlan,
    model: &mut dyn ModelPort,
    turns: Option<&mut Source>,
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

fn text_yields(run: &LoopRun) -> Vec<TextYieldBody> {
    run.log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::TextYield(y) => Some(*y),
            _ => None,
        })
        .collect()
}

fn user_turn_texts(rig: &Rig, run: &LoopRun) -> Vec<(u32, u32, Vec<u8>, TurnFrom)> {
    run.log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::UserTurn(u) => Some((u.index, u.after_turn, get(rig, &u.text), u.from)),
            _ => None,
        })
        .collect()
}

/// The notices in the history of the last request (each request holds the
/// one before it, so these are all the model was shown).
fn notices(model: &HandBuilt) -> Vec<NoticeRole> {
    model.requests.last().map_or(Vec::new(), |request| {
        request
            .messages
            .iter()
            .filter_map(|m| match m {
                Message::Notice { role, .. } => Some(*role),
                _ => None,
            })
            .collect()
    })
}

/// Every request is the one before it with messages added at its end.
fn prefix_stable(model: &HandBuilt) {
    for n in 1..model.requests.len() {
        let before = &model.requests[n - 1].messages;
        let now = &model.requests[n].messages;
        assert!(
            now.len() > before.len() && now[..before.len()] == before[..],
            "request {n} rewrote request {}'s history",
            n - 1
        );
    }
}

/// The facts verify, and the run replays with no turn port.
fn sound(rig: &mut Rig, plan: &LoopPlan, run: &LoopRun) -> sitrep::SitrepFacts {
    let f = facts(&run.log, plan, &rig.store).unwrap_or_else(|e| panic!("no facts: {e}"));
    sitrep::verify(&f, &run.log, plan, &rig.store).unwrap();
    replays(rig, plan, run);
    f
}

/// What facts and replay say of a chain rebuilt around `kinds`.
fn forged(rig: &mut Rig, plan: &LoopPlan, log: &LoopLog, kinds: &[EntryKind]) -> Vec<String> {
    let (bytes, head) = rechain(log, kinds);
    let log = match LoopLog::decode_verified(&bytes, head) {
        Ok(log) => log,
        Err(e) => return vec![e.to_string()],
    };
    let mut said = Vec::new();
    if let Err(e) = facts(&log, plan, &rig.store) {
        said.push(e.to_string());
    }
    if let Err(e) = replay_loop(plan, &log, &mut rig.store) {
        said.push(e.to_string());
    }
    said
}

// ------------------------------------------------------------------- tests

/// A reply with no call hands the turn back with its text; the next turn
/// follows the assistant message as a user message; with no turn left the
/// run closes `TurnsDone`. No idle notice is given, every request extends
/// the one before it, and the run replays with no port.
#[test]
fn a_text_reply_yields_and_the_next_turn_follows_it() {
    let mut rig = Rig::new("text-yield-listed");
    let plan = plan(with_text_yields(
        parts(),
        listed(&["second message", "third message"]),
    ));
    assert_eq!(&plan.encode()[12..14], &[12, 0]);
    let mut model = HandBuilt::replies(vec![
        say("answer one"),
        calling(vec![echo("e1", "two")]),
        say("answer two"),
        say("answer three"),
    ]);
    let run = run(&mut rig, &plan, &mut model, None);
    assert_eq!(run.outcome, LoopOutcome::TurnsDone, "{:?}", run.faults);
    assert_eq!(model.requests.len(), 4, "not asked after the end");
    let ty = text_yields(&run);
    let seen: Vec<(u32, u32, YieldNext, u64)> = ty
        .iter()
        .map(|y| (y.turn, y.user_turn, y.next, y.reply_len))
        .collect();
    assert_eq!(
        seen,
        vec![
            (1, 1, YieldNext::Delivered, 10),
            (3, 2, YieldNext::Delivered, 10),
            (4, 3, YieldNext::Ended, 12)
        ]
    );
    assert_eq!(get(&rig, &ty[0].reply), b"answer one");
    assert_eq!(get(&rig, &ty[2].reply), b"answer three");
    let ut = user_turn_texts(&rig, &run);
    assert_eq!(ut[1], (2, 1, b"second message".to_vec(), TurnFrom::Plan));
    assert_eq!(ut[2], (3, 3, b"third message".to_vec(), TurnFrom::Plan));
    // Each later turn follows the assistant message that yielded.
    let tail = |n: usize| {
        let m = &model.requests[n].messages;
        m[m.len() - 2..].to_vec()
    };
    assert_eq!(
        tail(1),
        vec![
            Message::Assistant {
                text: b"answer one".to_vec(),
                calls: Vec::new(),
                reasoning: None
            },
            Message::User(b"second message".to_vec())
        ]
    );
    assert_eq!(
        tail(3)[1],
        Message::User(b"third message".to_vec()),
        "the third turn follows the second yield"
    );
    assert!(notices(&model).is_empty(), "{:?}", notices(&model));
    prefix_stable(&model);
    // The entry order: the text yield, the delivered turn, the receipt.
    let kinds = kinds_of(&run.log);
    let at = |pred: &dyn Fn(&EntryKind) -> bool| kinds.iter().position(pred).unwrap();
    let y = at(&|k| matches!(k, EntryKind::TextYield(y) if y.turn == 1));
    let u = at(&|k| matches!(k, EntryKind::UserTurn(u) if u.index == 2));
    let r = at(&|k| matches!(k, EntryKind::Turn(t) if t.turn == 1));
    assert!(y < u && u < r, "{y} {u} {r}");
    let f = sound(&mut rig, &plan, &run);
    assert_eq!(f.text_yields.len(), 3);
    assert_eq!(f.text_yields[0].reply, sha256(b"answer one"));
    assert_eq!(f.user_turns.len(), 3);
}

/// A port is asked with the reply's text, an empty reply included; with no
/// turn left the session ends at the first yield.
#[test]
fn a_port_is_asked_with_the_reply_and_an_empty_reply_is_a_yield() {
    let mut rig = Rig::new("text-yield-port");
    let plan = plan(with_text_yields(parts(), port()));
    let mut source = Source::turns(&["more please"]);
    let mut model = HandBuilt::replies(vec![say(""), say("second answer")]);
    let first = run(&mut rig, &plan, &mut model, Some(&mut source));
    assert_eq!(first.outcome, LoopOutcome::TurnsDone, "{:?}", first.faults);
    assert_eq!(
        source.asked,
        vec![(2, Vec::new()), (3, b"second answer".to_vec())]
    );
    let ty = text_yields(&first);
    assert_eq!(ty[0].reply_len, 0);
    assert_eq!(ty[0].next, YieldNext::Delivered);
    assert_eq!(ty[1].next, YieldNext::Ended);
    let ut = user_turn_texts(&rig, &first);
    assert_eq!(ut[1].2, b"more please");
    assert!(matches!(ut[1].3, TurnFrom::Port(_)));
    sound(&mut rig, &plan, &first);

    // No turn at all: the first text reply ends the session.
    let mut rig = Rig::new("text-yield-none-left");
    let mut source = Source::turns(&[]);
    let mut model = HandBuilt::replies(vec![say("all done")]);
    let run2 = run(&mut rig, &plan, &mut model, Some(&mut source));
    assert_eq!(run2.outcome, LoopOutcome::TurnsDone, "{:?}", run2.faults);
    assert_eq!(source.asked, vec![(2, b"all done".to_vec())]);
    assert_eq!(model.requests.len(), 1);
    assert_eq!(text_yields(&run2)[0].next, YieldNext::Ended);
    sound(&mut rig, &plan, &run2);
}

/// A cut reply is not a yield (it gets the truncated notice), nor is a
/// reply with calls, text beside them or not; only the uncut reply with no
/// call asks the source.
#[test]
fn a_cut_reply_and_a_reply_with_calls_are_not_yields() {
    let mut rig = Rig::new("text-yield-not");
    let plan = plan(with_text_yields(parts(), port()));
    let mut source = Source::turns(&[]);
    let mut model = HandBuilt::replies(vec![
        cut("half an ans"),
        reply(
            "let me look",
            vec![echo("e1", "x")],
            StopReason::ToolCalls,
            usage(10, 5),
        ),
        calling(vec![echo("e2", "y")]),
        say("the answer"),
    ]);
    let run = run(&mut rig, &plan, &mut model, Some(&mut source));
    assert_eq!(run.outcome, LoopOutcome::TurnsDone, "{:?}", run.faults);
    assert_eq!(source.asked, vec![(2, b"the answer".to_vec())]);
    let ty = text_yields(&run);
    assert_eq!(ty.len(), 1);
    assert_eq!(ty[0].turn, 4);
    assert_eq!(notices(&model), vec![NoticeRole::Truncated]);
    sound(&mut rig, &plan, &run);
}

/// The idle count is not raised by a text yield: more yields in a row than
/// the idle limit still end in `TurnsDone`. The same replies under a plan
/// with yield tools are idle and the run closes `IdleLimit`.
#[test]
fn text_yields_are_not_idle() {
    let mut rig = Rig::new("text-yield-idle");
    let plan_y = plan(with_text_yields(parts(), listed(&["2", "3", "4"])));
    assert_eq!(plan_y.parts().budget.idle_turn_limit, 3);
    let replies = || HandBuilt::replies(vec![say("a1"), say("a2"), say("a3"), say("a4")]);
    let mut model = replies();
    let run_y = run(&mut rig, &plan_y, &mut model, None);
    assert_eq!(run_y.outcome, LoopOutcome::TurnsDone, "{:?}", run_y.faults);
    assert_eq!(text_yields(&run_y).len(), 4);
    assert!(notices(&model).is_empty());
    sound(&mut rig, &plan_y, &run_y);

    let mut before = with_text_yields(parts(), listed(&["2", "3", "4"]));
    before.policy.turns.as_mut().unwrap().text_yields = false;
    before.tools.push(super::agent_turns::yield_decl());
    let plan_b = plan(before);
    let mut model = replies();
    let mut rig = Rig::new("text-yield-idle-before");
    let run_b = run(&mut rig, &plan_b, &mut model, None);
    assert_eq!(run_b.outcome, LoopOutcome::IdleLimit, "{:?}", run_b.faults);
    assert!(text_yields(&run_b).is_empty());
    assert_eq!(
        notices(&model),
        vec![NoticeRole::IdleContinue, NoticeRole::IdleContinue]
    );
}

/// `finish` still ends the whole run, and a call of `yield_turn` is a call
/// of a tool the plan does not offer.
#[test]
fn finish_ends_the_run_and_no_yield_tool_is_offered() {
    let mut rig = Rig::new("text-yield-finish");
    let plan = plan(with_text_yields(parts(), listed(&["second"])));
    assert!(plan.tool(b"yield_turn").is_none());
    let mut model = HandBuilt::replies(vec![
        calling(vec![super::agent_turns::yielding("y1", "r")]),
        say("one"),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run(&mut rig, &plan, &mut model, None);
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    assert_eq!(text_yields(&run).len(), 1);
    assert!(matches!(
        turns_of(&run)[0].calls[0].disposition,
        Disposition::Refused(_)
    ));
    sound(&mut rig, &plan, &run);
}

/// A source that fails ends the session: the entry records it, the fault
/// names it at the text yield, and the run replays with no port.
#[test]
fn a_failing_source_ends_the_session_naming_why() {
    let mut rig = Rig::new("text-yield-fails");
    let plan = plan(with_text_yields(parts(), port()));
    let mut source = Source::new(vec![Err("the user went away".to_string())]);
    let mut model = HandBuilt::replies(vec![say("hello")]);
    let run = run(&mut rig, &plan, &mut model, Some(&mut source));
    assert_eq!(run.outcome, LoopOutcome::TurnSourceFailed);
    assert_eq!(text_yields(&run)[0].next, YieldNext::SourceFailed);
    let fault = run
        .faults
        .iter()
        .find(|f| matches!(f.site, FaultSite::TextYield))
        .unwrap_or_else(|| panic!("no text yield fault: {:?}", run.faults));
    assert!(
        fault
            .text
            .contains("user turn 2: the turn source refused: the user went away"),
        "{}",
        fault.text
    );
    sound(&mut rig, &plan, &run);
}

/// A reply with no call while a readback is due is idle (with the idle
/// notice), not a yield; once the readback is made, the next text reply
/// yields.
#[test]
fn a_text_reply_while_a_readback_is_due_is_idle() {
    let mut rig = Rig::new("text-yield-readback");
    let plan = plan(with_text_yields(
        with_reset(parts(), 500, 100, 2),
        listed(&["second"]),
    ));
    let mut model = HandBuilt::replies(vec![
        big(vec![echo("e1", "x")]),
        say("not now"),
        calling(vec![restate("r1", GOAL, "", "")]),
        say("answer"),
        say("answer two"),
    ]);
    let run = run(&mut rig, &plan, &mut model, None);
    assert_eq!(run.outcome, LoopOutcome::TurnsDone, "{:?}", run.faults);
    let ty = text_yields(&run);
    assert_eq!(
        ty.iter().map(|y| y.turn).collect::<Vec<_>>(),
        vec![4, 5],
        "turn 2 was idle"
    );
    assert!(notices(&model).contains(&NoticeRole::IdleContinue));
    sound(&mut rig, &plan, &run);
}

/// A reply that reaches the token ceiling is not a yield: the source is
/// not asked and the run closes `TokenCeiling`.
#[test]
fn a_reply_at_the_token_ceiling_is_not_a_yield() {
    let mut rig = Rig::new("text-yield-ceiling");
    let mut p = with_text_yields(parts(), port());
    p.budget.tokens = TokenCeiling::Limit(15);
    let plan = plan(p);
    let mut source = Source::turns(&["never"]);
    let mut model = HandBuilt::replies(vec![say("spent")]);
    let run = run(&mut rig, &plan, &mut model, Some(&mut source));
    assert_eq!(run.outcome, LoopOutcome::TokenCeiling, "{:?}", run.faults);
    assert!(source.asked.is_empty());
    assert!(text_yields(&run).is_empty());
    sound(&mut rig, &plan, &run);
}

/// A chain rebuilt with a text yield dropped, moved, marked ended while a
/// turn was delivered, or naming another reply, is refused by the chain,
/// the facts or replay.
#[test]
fn a_forged_text_yield_is_refused() {
    let mut rig = Rig::new("text-yield-forged");
    let plan = plan(with_text_yields(parts(), listed(&["second", "third"])));
    let mut model = HandBuilt::replies(vec![say("one"), say("two"), say("three")]);
    let run = run(&mut rig, &plan, &mut model, None);
    assert_eq!(run.outcome, LoopOutcome::TurnsDone, "{:?}", run.faults);
    sound(&mut rig, &plan, &run);
    let kinds = kinds_of(&run.log);
    let at = |turn: u32| {
        kinds
            .iter()
            .position(|k| matches!(k, EntryKind::TextYield(y) if y.turn == turn))
            .unwrap()
    };
    let refused = |rig: &mut Rig, kinds: &[EntryKind], want: &str| {
        let said = forged(rig, &plan, &run.log, kinds);
        assert!(
            !said.is_empty() && said.iter().any(|s| s.contains(want)),
            "{want}: {said:?}"
        );
    };
    // Dropped: the delivered turn has no yield before it.
    let mut dropped = kinds.clone();
    dropped.remove(at(1));
    refused(
        &mut rig,
        &dropped,
        "a user turn entry whose model turn's receipt holds no delivered yield",
    );
    // The same yield twice.
    let mut twice = kinds.clone();
    twice.insert(at(1), kinds[at(1)].clone());
    refused(&mut rig, &twice, "or is the second of its model turn");
    // Ended while a turn was delivered.
    let mut ended = kinds.clone();
    if let EntryKind::TextYield(y) = &mut ended[at(1)] {
        y.next = YieldNext::Ended;
    }
    refused(
        &mut rig,
        &ended,
        "a text yield ended the session with a turn received, or with listed turns left",
    );
    // Bytes the store does not hold.
    let mut other = kinds.clone();
    if let EntryKind::TextYield(y) = &mut other[at(2)] {
        y.reply = sha256(b"not what the model said");
    }
    refused(
        &mut rig,
        &other,
        "the store does not hold bytes the chain names",
    );
    // Another reply of the run, which the store holds.
    let first = text_yields(&run)[0];
    let mut swapped = kinds.clone();
    if let EntryKind::TextYield(y) = &mut swapped[at(2)] {
        (y.reply, y.reply_len) = (first.reply, first.reply_len);
    }
    refused(&mut rig, &swapped, "an entry differs");
    // The reply the store holds, with a length it does not have.
    let mut long = kinds.clone();
    if let EntryKind::TextYield(y) = &mut long[at(2)] {
        y.reply_len += 1;
    }
    refused(
        &mut rig,
        &long,
        "a text yield's reply in the store is not the length its entry recorded",
    );
}

/// A text yield entry in the chain of a run whose plan has no text yields
/// is refused by the facts, naming the plan.
#[test]
fn a_text_yield_under_a_plan_without_them_is_refused() {
    let mut rig = Rig::new("text-yield-unplanned");
    let yielding = plan(with_text_yields(parts(), listed(&[])));
    let mut model = HandBuilt::replies(vec![say("one")]);
    let first = run(&mut rig, &yielding, &mut model, None);
    assert_eq!(first.outcome, LoopOutcome::TurnsDone, "{:?}", first.faults);
    let body = text_yields(&first)[0];

    // A turn plan that hands turns back by the yield tool, not by text.
    let plain = plan(with_listed(parts(), &[]));
    let mut model = HandBuilt::replies(vec![finish_reply()]);
    let second = run(&mut rig, &plain, &mut model, None);
    sound(&mut rig, &plain, &second);
    let mut kinds = kinds_of(&second.log);
    let user_turn = kinds
        .iter()
        .position(|k| matches!(k, EntryKind::UserTurn(u) if u.index == 1))
        .unwrap();
    kinds.insert(user_turn + 1, EntryKind::TextYield(body));
    let (bytes, head) = rechain(&second.log, &kinds);
    let log = LoopLog::decode_verified(&bytes, head).unwrap();
    let why = facts(&log, &plain, &rig.store).unwrap_err().to_string();
    assert!(
        why.contains("a text yield entry under a plan whose turns do not end with a text reply"),
        "{why}"
    );
}
