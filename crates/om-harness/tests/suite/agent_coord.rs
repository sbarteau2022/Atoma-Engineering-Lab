//! The subagent's side of the brigade coordinator (packet COORD-1,
//! `evidence/review/coord-r22.txt` sections 3.1 to 3.4, 4 and 5): the hard
//! triggers, the redesign that closes what builds, runs or ends, the
//! proposal built from the chain, the pause that asks no model, the
//! answers, the nudges, the done message, and replay from the store.
//!
//! Provenance: written in this repository 2026-12-22, packet COORD-1, from
//! the card. The replies are a hand-built protocol case (see `agent_kit`).
//! [`Desk`] is a hand-built protocol case for the bus: the down messages it
//! hands the loop are typed values written in each test, built at the read
//! that takes them in. It is not a coordinator; it judges nothing.

use super::agent_kit::*;
use super::agent_policy::{
    attempt, hypothesis, research, with_attempts, with_hooks, with_memory, with_phases, Notebook,
    Scripted,
};
use om_harness::agent::sitrep::facts;
use om_harness::agent::BusPort;
use om_harness::ir::harness_loop::bus::{BusBody, BusMessage, CallAt, Signal, Trigger, Verdict};
use om_harness::ir::harness_loop::{
    CallRefusal, CoordPolicy, Disposition, EntryKind, InputPoint, LoopEntryBody, LoopOutcome,
    LoopPlan, LoopPlanParts, Message, NativeCall, NoticeRole, OnSilence, ParamDecl, ParamType,
    ToolDecl, ToolOffer, ToolTarget,
};
use om_harness::{
    replay_loop, run_loop_ports, sha256, EnginePort, FaultSite, LoopPorts, LoopReceipt, LoopRun,
    MemoryPort, VerifierPort,
};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::VecDeque;

const AGENT: &[u8] = b"worker-1";
const WAIT: u64 = 30_000;

// ------------------------------------------------------------------- plans

fn text(name: &str, max_bytes: u32, required: bool) -> ParamDecl {
    ParamDecl {
        name: name.as_bytes().to_vec(),
        ty: ParamType::Str { max_bytes },
        description: format!("the {name}").into_bytes(),
        required,
        default: None,
        format: None,
    }
}

fn propose_tool() -> ToolDecl {
    ToolDecl {
        offer: ToolOffer {
            name: b"propose".to_vec(),
            description: b"Propose a new approach to the coordinator.".to_vec(),
            params: vec![
                text("approach", 16384, true),
                text("ask_kind", 16, false),
                text("ask_text", 16384, false),
                text("why", 16384, true),
            ],
        },
        target: ToolTarget::Propose,
    }
}

fn policy(on_silence: OnSilence, max_redesigns: u32, nudges: bool) -> CoordPolicy {
    CoordPolicy {
        agent: AGENT.to_vec(),
        answer_wait_millis: WAIT,
        on_silence,
        max_redesigns,
        same_approach_limit: 2,
        nudges,
    }
}

/// The kit's tools, a finish at the gate with a stall limit of 1, and the
/// propose tool under `coord`.
fn coord_parts(coord: CoordPolicy) -> LoopPlanParts {
    let mut p = with_attempts(parts(), 1);
    p.tools.push(propose_tool());
    p.policy.coord = Some(coord);
    p
}

fn propose(id: &str, approach: &str) -> NativeCall {
    native(
        id,
        "propose",
        &[
            ("approach", s(approach)),
            ("why", s("two attempts gave the same findings")),
        ],
    )
}

fn propose_asking(id: &str, approach: &str, kind: &str, ask: &str) -> NativeCall {
    native(
        id,
        "propose",
        &[
            ("approach", s(approach)),
            ("ask_kind", s(kind)),
            ("ask_text", s(ask)),
            ("why", s("two attempts gave the same findings")),
        ],
    )
}

/// The digest of the `Open` receipt a run of `plan` with the kit's model
/// mints: the `run` of every message on its bus.
fn run_id(plan: &LoopPlan) -> Digest32 {
    let model = HandBuilt::new(Vec::new());
    sha256(
        &LoopEntryBody {
            prev: Digest32::ZERO,
            seq: 0,
            kind: EntryKind::Open {
                plan: sha256(&plan.encode()),
                model: model.identity,
                window: model.window.unwrap(),
            },
        }
        .encode(),
    )
}

// --------------------------------------------------------------------- bus

/// A down message the desk hands the loop, typed in the test.
#[derive(Clone)]
enum Down {
    Approve,
    Amend(&'static str),
    Stop(&'static str),
    /// An answer naming a proposal this run never sent.
    AnswerOther,
    Nudge(&'static str),
    Order,
    Cancel,
}

/// The hand-built bus (see the module docs). Each read, a poll or a wait,
/// takes the next batch of the script; past the script a read gives
/// nothing.
struct Desk {
    run: Digest32,
    script: VecDeque<Vec<Down>>,
    /// Each read: `None` a poll, `Some(ms)` a wait.
    reads: Vec<Option<u64>>,
    /// The up messages the loop sent, decoded, with their digests.
    sent: Vec<(Digest32, BusMessage)>,
    /// Down messages handed out so far.
    seq: u32,
    last_nudge: Option<Digest32>,
    /// The done message cannot be taken.
    refuse_done: bool,
    /// The tap (packet COORD-3): the digest of each entry handed over.
    tapped: Vec<Digest32>,
    /// The tap refuses the entry of this sequence number.
    refuse_tap_at: Option<u64>,
}

impl Desk {
    fn new(plan: &LoopPlan, script: Vec<Vec<Down>>) -> Desk {
        Desk {
            run: run_id(plan),
            script: script.into(),
            reads: Vec::new(),
            sent: Vec::new(),
            seq: 0,
            last_nudge: None,
            refuse_done: false,
            tapped: Vec::new(),
            refuse_tap_at: None,
        }
    }

    fn last_proposal(&self) -> Option<Digest32> {
        self.sent
            .iter()
            .rev()
            .find(|(_, m)| matches!(m.body, BusBody::Proposal(_)))
            .map(|(d, _)| *d)
    }

    fn proposals(&self) -> Vec<&BusMessage> {
        self.sent
            .iter()
            .filter(|(_, m)| matches!(m.body, BusBody::Proposal(_)))
            .map(|(_, m)| m)
            .collect()
    }

    fn take(&mut self) -> Vec<Vec<u8>> {
        let batch = self.script.pop_front().unwrap_or_default();
        let mut out = Vec::new();
        for down in batch {
            let evidence = vec![CallAt { turn: 1, call: 0 }];
            let body = match down {
                Down::Approve | Down::Amend(_) | Down::Stop(_) => BusBody::Answer {
                    proposal: self.last_proposal().expect("an answer before any proposal"),
                    verdict: match down {
                        Down::Approve => Verdict::Approve,
                        Down::Amend(t) => Verdict::Amend(t.as_bytes().to_vec()),
                        Down::Stop(t) => Verdict::Stop(t.as_bytes().to_vec()),
                        _ => unreachable!(),
                    },
                },
                Down::AnswerOther => BusBody::Answer {
                    proposal: sha256(b"a proposal this run never sent"),
                    verdict: Verdict::Approve,
                },
                Down::Nudge(t) => BusBody::Nudge {
                    signal: Signal::RepeatedCall,
                    evidence,
                    text: t.as_bytes().to_vec(),
                },
                Down::Order => BusBody::Order {
                    signal: Signal::RepeatedCall,
                    nudge: self
                        .last_nudge
                        .unwrap_or_else(|| sha256(b"a nudge sent before")),
                    evidence,
                },
                Down::Cancel => BusBody::Cancel,
            };
            self.seq += 1;
            let bytes = BusMessage {
                agent: AGENT.to_vec(),
                run: self.run,
                seq: self.seq,
                body,
            }
            .encode()
            .unwrap();
            if matches!(down, Down::Nudge(_)) {
                self.last_nudge = Some(sha256(&bytes));
            }
            out.push(bytes);
        }
        out
    }
}

impl BusPort for Desk {
    fn identity(&self) -> Digest32 {
        sha256(b"the test desk")
    }

    fn send(&mut self, message: &[u8]) -> Result<(), OmError> {
        let decoded = BusMessage::decode(message)?;
        if self.refuse_done && matches!(decoded.body, BusBody::Done { .. }) {
            return Err(OmError::Refused("the desk is closed".to_string()));
        }
        self.sent.push((sha256(message), decoded));
        Ok(())
    }

    fn poll(&mut self) -> Result<Vec<Vec<u8>>, OmError> {
        self.reads.push(None);
        Ok(self.take())
    }

    fn wait(&mut self, millis: u64) -> Result<Vec<Vec<u8>>, OmError> {
        self.reads.push(Some(millis));
        Ok(self.take())
    }

    fn sealed(&mut self, entry: &LoopReceipt) -> Result<(), OmError> {
        if self.refuse_tap_at == Some(entry.body().seq) {
            return Err(OmError::Refused("the tap is full".to_string()));
        }
        self.tapped.push(entry.digest());
        Ok(())
    }
}

// --------------------------------------------------------------------- run

fn run_coord(
    rig: &mut Rig,
    plan: &LoopPlan,
    model: &mut HandBuilt,
    verifier: &mut Scripted,
    memory: Option<&mut Notebook>,
    desk: &mut Desk,
) -> Result<LoopRun, String> {
    let mut tools = EnginePort::new(&rig.engine);
    let ports = LoopPorts {
        verifier: Some(verifier as &mut dyn VerifierPort),
        memory: memory.map(|m| m as &mut dyn MemoryPort),
        bus: Some(desk as &mut dyn BusPort),
        ..Default::default()
    };
    run_loop_ports(
        plan,
        model,
        &mut tools,
        &mut Clock::ticking(5),
        &mut rig.store,
        ports,
    )
    .map_err(|abort| abort.error.to_string())
}

/// Replay rebuilds the chain bit for bit from the plan and the store (the
/// bus messages included), the facts walk accepts it, and the desk got the
/// done message last: the `Close` digest and the chain's length.
fn holds(rig: &mut Rig, plan: &LoopPlan, run: &LoopRun, desk: &Desk) {
    let again = replay_loop(plan, &run.log, &rig.store)
        .unwrap_or_else(|e| panic!("the run does not replay: {e}"));
    assert_eq!(again.log.encode(), run.log.encode());
    assert_eq!(again.log.head(), run.log.head());
    assert_eq!(again.outcome, run.outcome);
    misses_every_file(rig, plan, run);
    facts(&run.log, plan, &rig.store).unwrap_or_else(|e| panic!("the facts walk refused: {e}"));
    assert_eq!(run.log.entries()[0].digest(), desk.run);
    let (_, done) = desk.sent.last().expect("no done message");
    assert_eq!(
        done.body,
        BusBody::Done {
            head: run.log.head(),
            entries: run.log.len() as u64,
        }
    );
    assert_eq!(done.seq as usize, desk.sent.len());
    // Packet COORD-3: the tap got every entry of the chain, once, in order.
    let chain: Vec<Digest32> = run.log.entries().iter().map(|e| e.digest()).collect();
    assert_eq!(desk.tapped, chain);
}

fn kinds(run: &LoopRun) -> Vec<String> {
    run.log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Redesign { number, trigger } => Some(format!(
                "redesign {number} {}",
                match trigger {
                    Trigger::StallLimit { stalled } => format!("stall {stalled}"),
                    Trigger::SameApproach { refusals } => format!("same {refusals}"),
                    Trigger::Ordered { .. } => "ordered".to_string(),
                    Trigger::PlanDue { prior } => format!("plan_due {}", prior.word()),
                }
            )),
            EntryKind::Outbox { seq, .. } => Some(format!("outbox {seq}")),
            EntryKind::Inbox { body, seq, .. } => Some(format!("inbox {seq} 0x{body:02x}")),
            EntryKind::Input {
                point: InputPoint::AwaitAnswer(n),
                ..
            } => Some(format!("await {n}")),
            EntryKind::Close { outcome, .. } => Some(format!("close {outcome:?}")),
            _ => None,
        })
        .collect()
}

fn dispositions(run: &LoopRun) -> Vec<Disposition> {
    run.log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Turn(t) => Some(t.calls.iter().map(|c| c.disposition.clone())),
            _ => None,
        })
        .flatten()
        .collect()
}

/// The notices the model was shown in request `i`, with their text.
fn notices(model: &HandBuilt, i: usize) -> Vec<(NoticeRole, String)> {
    model.requests[i]
        .messages
        .iter()
        .filter_map(|m| match m {
            Message::Notice { role, text } => {
                Some((*role, String::from_utf8_lossy(text).into_owned()))
            }
            _ => None,
        })
        .collect()
}

/// Two attempts with the same findings: the second stalls, which is the
/// stall limit of 1.
fn stalling() -> Vec<om_harness::ir::harness_loop::ModelReply> {
    vec![
        calling(vec![attempt("a1", 0, "start", "first try", "first")]),
        calling(vec![attempt(
            "a2",
            1,
            "same failure",
            "second try",
            "second",
        )]),
    ]
}

// ------------------------------------------------------------------- tests

/// The stall limit mints redesign 1; the turn after it shows the redesign
/// notice; the propose call builds the proposal from the chain and sends
/// it; the pause waits on the bus without asking the model; approve gives a
/// fresh allowance and the next attempt passes.
#[test]
fn a_stall_mints_a_redesign_whose_approved_proposal_lets_the_run_finish() {
    let mut rig = Rig::new("coord-approve");
    let plan = plan(coord_parts(policy(OnSilence::Own, 2, false)));
    let mut script = stalling();
    script.push(calling(vec![propose("p1", "bisect the parser")]));
    script.push(calling(vec![attempt(
        "a3",
        2,
        "the bound",
        "fixed it",
        "third",
    )]));
    let mut model = HandBuilt::replies(script);
    let mut verifier = Scripted::passing_after(&["same", "same"]);
    let mut desk = Desk::new(&plan, vec![vec![Down::Approve]]);
    let run = run_coord(&mut rig, &plan, &mut model, &mut verifier, None, &mut desk).unwrap();

    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(
        kinds(&run),
        [
            "redesign 1 stall 1",
            "outbox 1",
            "await 1",
            "inbox 1 0x13",
            "close Finished"
        ]
    );
    // The model was asked four times: never during the pause.
    assert_eq!(model.requests.len(), 4);
    assert_eq!(desk.reads, [Some(WAIT)]);
    let lead = notices(&model, 2);
    assert_eq!(lead.len(), 1);
    assert_eq!(lead[0].0, NoticeRole::Redesign(1));
    assert!(lead[0]
        .1
        .starts_with("Redesign 1: 1 attempts at the gate stalled"));
    assert!(model
        .shown("p1")
        .contains("the proposal of redesign 1 was sent"));

    // The proposal is the chain's, not the model's.
    let proposals = desk.proposals();
    assert_eq!(proposals.len(), 1);
    let BusBody::Proposal(p) = &proposals[0].body else {
        unreachable!()
    };
    assert_eq!(proposals[0].run, desk.run);
    assert_eq!(proposals[0].seq, 1);
    assert_eq!(p.number, 1);
    assert_eq!(p.goal, sha256(&plan.parts().task));
    assert_eq!(p.trigger, Trigger::StallLimit { stalled: 1 });
    assert_eq!(p.tried.len(), 2);
    assert_eq!(p.tried[0].0, 1);
    assert_eq!(p.findings, vec![sha256(b"same"), sha256(b"same")]);
    assert_eq!(p.approach, b"bisect the parser");
    assert_eq!(p.ask, None);
    holds(&mut rig, &plan, &run, &desk);
}

/// Amend proceeds like approve, and its text is shown to the model in the
/// next turn as an answer notice. An ask goes up with the proposal.
#[test]
fn an_amend_shows_its_text_to_the_model() {
    let mut rig = Rig::new("coord-amend");
    let plan = plan(coord_parts(policy(OnSilence::Own, 2, false)));
    let mut script = stalling();
    script.push(calling(vec![propose_asking(
        "p1",
        "bisect the parser",
        "tools",
        "a fuzzer",
    )]));
    script.push(calling(vec![attempt(
        "a3",
        2,
        "the bound",
        "fixed it",
        "third",
    )]));
    let mut model = HandBuilt::replies(script);
    let mut verifier = Scripted::passing_after(&["same", "same"]);
    let mut desk = Desk::new(&plan, vec![vec![Down::Amend("start from the lexer")]]);
    let run = run_coord(&mut rig, &plan, &mut model, &mut verifier, None, &mut desk).unwrap();

    assert_eq!(run.outcome, LoopOutcome::Finished);
    let lead = notices(&model, 3);
    let answer: Vec<_> = lead
        .iter()
        .filter(|(r, _)| *r == NoticeRole::Answer(1))
        .collect();
    assert_eq!(answer.len(), 1);
    assert!(answer[0].1.contains("start from the lexer"));
    let BusBody::Proposal(p) = &desk.proposals()[0].body else {
        unreachable!()
    };
    let ask = p.ask.as_ref().expect("the ask went up");
    assert_eq!(ask.kind.word(), "tools");
    assert_eq!(ask.text, b"a fuzzer");
    holds(&mut rig, &plan, &run, &desk);
}

/// Stop closes the run halted, and the model is not asked again.
#[test]
fn a_stop_closes_the_run_halted() {
    let mut rig = Rig::new("coord-stop");
    let plan = plan(coord_parts(policy(OnSilence::Own, 2, false)));
    let mut script = stalling();
    script.push(calling(vec![propose("p1", "bisect the parser")]));
    let mut model = HandBuilt::replies(script);
    let mut verifier = Scripted::failing(&["same", "same"]);
    let mut desk = Desk::new(&plan, vec![vec![Down::Stop("not worth it")]]);
    let run = run_coord(&mut rig, &plan, &mut model, &mut verifier, None, &mut desk).unwrap();

    assert_eq!(run.outcome, LoopOutcome::Halted);
    assert_eq!(model.requests.len(), 3);
    assert_eq!(kinds(&run).last().unwrap(), "close Halted");
    holds(&mut rig, &plan, &run, &desk);
}

/// Silence under the own rule: the run proceeds as if approved. Under the
/// close rule: it closes stalled.
#[test]
fn silence_follows_the_plans_rule() {
    // Own.
    let mut rig = Rig::new("coord-silence-own");
    let plan_own = plan(coord_parts(policy(OnSilence::Own, 2, false)));
    let mut script = stalling();
    script.push(calling(vec![propose("p1", "bisect the parser")]));
    script.push(calling(vec![attempt(
        "a3",
        2,
        "the bound",
        "fixed it",
        "third",
    )]));
    let mut model = HandBuilt::replies(script);
    let mut verifier = Scripted::passing_after(&["same", "same"]);
    let mut desk = Desk::new(&plan_own, Vec::new());
    let run = run_coord(
        &mut rig,
        &plan_own,
        &mut model,
        &mut verifier,
        None,
        &mut desk,
    )
    .unwrap();
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(
        kinds(&run),
        [
            "redesign 1 stall 1",
            "outbox 1",
            "await 1",
            "close Finished"
        ]
    );
    holds(&mut rig, &plan_own, &run, &desk);

    // Close.
    let mut rig = Rig::new("coord-silence-close");
    let plan_close = plan(coord_parts(policy(OnSilence::Close, 2, false)));
    let mut script = stalling();
    script.push(calling(vec![propose("p1", "bisect the parser")]));
    let mut model = HandBuilt::replies(script);
    let mut verifier = Scripted::failing(&["same", "same"]);
    let mut desk = Desk::new(&plan_close, Vec::new());
    let run = run_coord(
        &mut rig,
        &plan_close,
        &mut model,
        &mut verifier,
        None,
        &mut desk,
    )
    .unwrap();
    assert_eq!(run.outcome, LoopOutcome::Stalled);
    assert_eq!(model.requests.len(), 3);
    assert_eq!(
        kinds(&run),
        ["redesign 1 stall 1", "outbox 1", "await 1", "close Stalled"]
    );
    holds(&mut rig, &plan_close, &run, &desk);
}

/// A hard trigger past the plan's redesigns closes the run stalled.
#[test]
fn a_trigger_past_the_redesign_limit_closes_the_run_stalled() {
    let mut rig = Rig::new("coord-limit");
    let plan = plan(coord_parts(policy(OnSilence::Own, 1, false)));
    let mut script = stalling();
    script.push(calling(vec![propose("p1", "bisect the parser")]));
    script.push(calling(vec![attempt(
        "a3",
        2,
        "same again",
        "third try",
        "third",
    )]));
    let mut model = HandBuilt::replies(script);
    let mut verifier = Scripted::failing(&["same", "same", "same"]);
    let mut desk = Desk::new(&plan, vec![vec![Down::Approve]]);
    let run = run_coord(&mut rig, &plan, &mut model, &mut verifier, None, &mut desk).unwrap();

    assert_eq!(run.outcome, LoopOutcome::Stalled);
    assert_eq!(model.requests.len(), 4);
    assert_eq!(
        kinds(&run),
        [
            "redesign 1 stall 1",
            "outbox 1",
            "await 1",
            "inbox 1 0x13",
            "close Stalled"
        ]
    );
    holds(&mut rig, &plan, &run, &desk);
}

/// A second redesign's proposal that repeats the first's approach is
/// refused and nothing is sent; a new approach goes up.
#[test]
fn a_repeated_approach_is_refused_as_the_same_proposal() {
    let mut rig = Rig::new("coord-same");
    let plan = plan(coord_parts(policy(OnSilence::Own, 2, false)));
    let mut script = stalling();
    script.push(calling(vec![propose("p1", "bisect the parser")]));
    script.push(calling(vec![attempt(
        "a3",
        2,
        "same again",
        "third try",
        "third",
    )]));
    script.push(calling(vec![propose("p2", "bisect the parser")]));
    script.push(calling(vec![propose("p3", "rewrite the length check")]));
    script.push(calling(vec![attempt(
        "a4",
        3,
        "the bound",
        "fixed it",
        "fourth",
    )]));
    let mut model = HandBuilt::replies(script);
    let mut verifier = Scripted::passing_after(&["same", "same", "same"]);
    let mut desk = Desk::new(&plan, vec![vec![Down::Approve], vec![Down::Approve]]);
    let run = run_coord(&mut rig, &plan, &mut model, &mut verifier, None, &mut desk).unwrap();

    assert_eq!(run.outcome, LoopOutcome::Finished);
    let first = desk.proposals()[0];
    let first_digest = desk.sent[0].0;
    assert_eq!(first.seq, 1);
    let same: Vec<_> = dispositions(&run)
        .into_iter()
        .filter(|d| matches!(d, Disposition::Refused(CallRefusal::SameProposal { .. })))
        .collect();
    assert_eq!(
        same,
        [Disposition::Refused(CallRefusal::SameProposal {
            earlier: first_digest
        })]
    );
    assert_eq!(desk.proposals().len(), 2);
    assert_eq!(
        kinds(&run),
        [
            "redesign 1 stall 1",
            "outbox 1",
            "await 1",
            "inbox 1 0x13",
            "redesign 2 stall 1",
            "outbox 2",
            "await 2",
            "inbox 2 0x13",
            "close Finished"
        ]
    );
    holds(&mut rig, &plan, &run, &desk);
}

/// While a redesign is open, what builds, runs or ends is refused, reading
/// and thinking stay open, and under phases the proposal needs a research
/// and a hypothesis record made since the redesign began.
#[test]
fn a_redesign_refuses_what_builds_and_leaves_reading_open() {
    let mut rig = Rig::new("coord-due");
    let plan = plan(with_memory(with_phases(coord_parts(policy(
        OnSilence::Own,
        2,
        false,
    )))));
    let mut script = stalling();
    // The redesign is due: finish alone is refused.
    script.push(calling(vec![attempt("a3", 2, "again", "again", "third")]));
    script.push(calling(vec![
        echo("e1", "build"),
        native("c1", "memory_commit", &[("summary", s("a note"))]),
        native("r1", "memory_recall", &[("query", s("parser"))]),
        propose("p1", "bisect the parser"),
        research("n1"),
        hypothesis("h1"),
        propose("p2", "bisect the parser"),
        echo("e2", "after"),
    ]));
    script.push(calling(vec![attempt(
        "a4",
        2,
        "the bound",
        "fixed it",
        "fourth",
    )]));
    let mut model = HandBuilt::replies(script);
    let mut verifier = Scripted::passing_after(&["same", "same"]);
    let mut memory = Notebook::new();
    let mut desk = Desk::new(&plan, vec![vec![Down::Approve]]);
    let run = run_coord(
        &mut rig,
        &plan,
        &mut model,
        &mut verifier,
        Some(&mut memory),
        &mut desk,
    )
    .unwrap();

    assert_eq!(run.outcome, LoopOutcome::Finished);
    let d = dispositions(&run);
    assert_eq!(
        d[2],
        Disposition::Refused(CallRefusal::RedesignDue { redesign: 1 })
    );
    let turn4 = &d[3..11];
    assert_eq!(
        turn4[0],
        Disposition::Refused(CallRefusal::RedesignDue { redesign: 1 })
    );
    assert_eq!(
        turn4[1],
        Disposition::Refused(CallRefusal::RedesignDue { redesign: 1 })
    );
    assert!(matches!(turn4[2], Disposition::Memory { .. }));
    assert_eq!(
        turn4[3],
        Disposition::Refused(CallRefusal::PhaseMissing {
            research: true,
            hypothesis: true
        })
    );
    assert!(matches!(turn4[4], Disposition::Noted { .. }));
    assert!(matches!(turn4[5], Disposition::Noted { .. }));
    assert!(matches!(turn4[6], Disposition::Proposed { number: 1, .. }));
    assert_eq!(
        turn4[7],
        Disposition::Refused(CallRefusal::RedesignDue { redesign: 1 })
    );
    // Nothing ran and the memory was asked only the recall.
    assert_eq!(run.tool_calls, 0);
    assert_eq!(memory.asked, 1);
    assert!(model
        .shown("e2")
        .contains("awaits the coordinator's answer"));
    let BusBody::Proposal(p) = &desk.proposals()[0].body else {
        unreachable!()
    };
    assert!(p.research.is_some() && p.hypothesis.is_some());
    // Since the last attempt that moved (turn 1's): attempt 2's refused
    // finish. The refusals of the redesign and the propose tool's answers
    // are not failures of the work.
    assert_eq!(p.failed_calls, [CallAt { turn: 2, call: 0 }]);
    holds(&mut rig, &plan, &run, &desk);
}

/// An order taken in at a turn start mints a redesign at once; a nudge
/// before it shows a notice and stops nothing.
#[test]
fn an_order_mints_a_redesign_and_a_nudge_only_shows_a_notice() {
    let mut rig = Rig::new("coord-order");
    let plan = plan(coord_parts(policy(OnSilence::Own, 2, true)));
    let mut model = HandBuilt::replies(vec![
        calling(vec![echo("e1", "one")]),
        calling(vec![propose("p1", "bisect the parser")]),
        calling(vec![attempt("a1", 0, "start", "first", "first")]),
    ]);
    let mut verifier = Scripted::passing_after(&[]);
    let mut desk = Desk::new(
        &plan,
        vec![
            vec![Down::Nudge("you are repeating yourself")],
            vec![Down::Order],
            vec![Down::Approve],
            vec![],
        ],
    );
    let run = run_coord(&mut rig, &plan, &mut model, &mut verifier, None, &mut desk).unwrap();

    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(desk.reads, [None, None, Some(WAIT), None]);
    assert_eq!(
        kinds(&run),
        [
            "inbox 1 0x11",
            "inbox 2 0x12",
            "redesign 1 ordered",
            "outbox 1",
            "await 1",
            "inbox 3 0x13",
            "close Finished"
        ]
    );
    let first = notices(&model, 0);
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].0, NoticeRole::Nudge(1));
    assert!(first[0].1.contains("you are repeating yourself"));
    assert_eq!(notices(&model, 1)[1].0, NoticeRole::Redesign(1));
    let order = run
        .log
        .entries()
        .iter()
        .find_map(|e| match &e.body().kind {
            EntryKind::Inbox {
                message,
                body: 0x12,
                ..
            } => Some(*message),
            _ => None,
        })
        .unwrap();
    let BusBody::Proposal(p) = &desk.proposals()[0].body else {
        unreachable!()
    };
    assert_eq!(p.trigger, Trigger::Ordered { order });
    holds(&mut rig, &plan, &run, &desk);
}

/// With hooks, an order taken in after a tool closes the rest of that
/// reply: the call after it is refused, the one before it ran.
#[test]
fn an_order_after_a_tool_closes_the_rest_of_the_reply() {
    let mut rig = Rig::new("coord-order-hooks");
    let plan = plan(with_hooks(coord_parts(policy(OnSilence::Own, 2, true))));
    let mut model = HandBuilt::replies(vec![
        calling(vec![echo("e1", "one"), echo("e2", "two")]),
        calling(vec![propose("p1", "bisect the parser")]),
        calling(vec![attempt("a1", 0, "start", "first", "first")]),
    ]);
    let mut verifier = Scripted::passing_after(&[]);
    // Turn 1's start, after e1 (e2 was refused, so no tool returned), turn
    // 2's start, the pause, turn 3's start and after its finish.
    let mut desk = Desk::new(
        &plan,
        vec![vec![], vec![Down::Order], vec![], vec![Down::Approve]],
    );
    let run = run_coord(&mut rig, &plan, &mut model, &mut verifier, None, &mut desk).unwrap();

    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(desk.reads, [None, None, None, Some(WAIT), None, None]);
    let d = dispositions(&run);
    assert!(matches!(d[0], Disposition::Ran { .. }));
    assert_eq!(
        d[1],
        Disposition::Refused(CallRefusal::RedesignDue { redesign: 1 })
    );
    assert_eq!(run.tool_calls, 1);
    holds(&mut rig, &plan, &run, &desk);
}

/// A nudge never stops the run; a cancel taken in from the bus is the run
/// control's cancel.
#[test]
fn nudges_never_stop_the_run_and_a_cancel_does() {
    let mut rig = Rig::new("coord-nudge");
    let plan = plan(coord_parts(policy(OnSilence::Own, 2, true)));
    let mut model = HandBuilt::replies(vec![
        calling(vec![echo("e1", "one")]),
        calling(vec![echo("e2", "two")]),
        calling(vec![attempt("a1", 0, "start", "first", "first")]),
    ]);
    let mut verifier = Scripted::passing_after(&[]);
    let mut desk = Desk::new(
        &plan,
        vec![
            vec![Down::Nudge("first nudge")],
            vec![Down::Nudge("second nudge")],
        ],
    );
    let run = run_coord(&mut rig, &plan, &mut model, &mut verifier, None, &mut desk).unwrap();
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(notices(&model, 0)[0].0, NoticeRole::Nudge(1));
    assert_eq!(notices(&model, 1)[1].0, NoticeRole::Nudge(2));
    assert!(notices(&model, 1)[1].1.contains("second nudge"));
    holds(&mut rig, &plan, &run, &desk);

    let mut rig = Rig::new("coord-cancel");
    let mut model = HandBuilt::replies(vec![calling(vec![echo("e1", "one")])]);
    let mut verifier = Scripted::passing_after(&[]);
    let mut desk = Desk::new(&plan, vec![vec![], vec![Down::Cancel]]);
    let run = run_coord(&mut rig, &plan, &mut model, &mut verifier, None, &mut desk).unwrap();
    assert_eq!(run.outcome, LoopOutcome::Cancelled);
    assert_eq!(model.requests.len(), 1);
    holds(&mut rig, &plan, &run, &desk);
}

/// An answer that names another proposal is a fault: the run stops and
/// says so.
#[test]
fn an_answer_naming_another_proposal_stops_the_run() {
    let mut rig = Rig::new("coord-other");
    let plan = plan(coord_parts(policy(OnSilence::Own, 2, false)));
    let mut script = stalling();
    script.push(calling(vec![propose("p1", "bisect the parser")]));
    let mut model = HandBuilt::replies(script);
    let mut verifier = Scripted::failing(&["same", "same"]);
    let mut desk = Desk::new(&plan, vec![vec![Down::AnswerOther]]);
    let error = run_coord(&mut rig, &plan, &mut model, &mut verifier, None, &mut desk)
        .expect_err("the run went on past a stray answer");
    assert!(
        error.contains("an answer names another proposal than the one awaiting"),
        "{error}"
    );
}

/// A coordinated plan with no bus does not open; a bus that cannot take
/// the done message is a fault beside the chain, which is complete.
#[test]
fn a_coordinated_plan_needs_a_bus_and_a_lost_done_message_is_a_fault() {
    let mut rig = Rig::new("coord-no-bus");
    let plan = plan(coord_parts(policy(OnSilence::Own, 2, false)));
    let mut model = HandBuilt::replies(Vec::new());
    let mut tools = EnginePort::new(&rig.engine);
    let mut verifier = Scripted::passing_after(&[]);
    let error = run_loop_ports(
        &plan,
        &mut model,
        &mut tools,
        &mut Clock::ticking(5),
        &mut rig.store,
        LoopPorts {
            verifier: Some(&mut verifier as &mut dyn VerifierPort),
            ..Default::default()
        },
    )
    .expect_err("a coordinated plan ran without a bus");
    assert!(error
        .error
        .to_string()
        .contains("the plan has a coordination policy and no bus port was given"));
    assert!(error.log.is_empty());

    let mut model = HandBuilt::replies(vec![calling(vec![attempt(
        "a1", 0, "start", "first", "first",
    )])]);
    let mut verifier = Scripted::passing_after(&[]);
    let mut desk = Desk::new(&plan, Vec::new());
    desk.refuse_done = true;
    let run = run_coord(&mut rig, &plan, &mut model, &mut verifier, None, &mut desk).unwrap();
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert!(desk.sent.is_empty());
    assert_eq!(run.faults.len(), 1);
    assert_eq!(run.faults[0].site, FaultSite::Bus);
    assert!(run.faults[0].text.contains("the desk is closed"));
    let again = replay_loop(&plan, &run.log, &rig.store).unwrap();
    assert_eq!(again.log.encode(), run.log.encode());
}

/// A propose call with no redesign due is refused, and nothing goes up.
#[test]
fn a_proposal_with_no_redesign_due_is_refused_and_nothing_is_sent() {
    let mut rig = Rig::new("coord-not-due");
    let plan = plan(coord_parts(policy(OnSilence::Own, 2, false)));
    let mut model = HandBuilt::replies(vec![
        calling(vec![propose("p1", "bisect the parser")]),
        calling(vec![attempt("a1", 0, "start", "first", "first")]),
    ]);
    let mut verifier = Scripted::passing_after(&[]);
    let mut desk = Desk::new(&plan, Vec::new());
    let run = run_coord(&mut rig, &plan, &mut model, &mut verifier, None, &mut desk).unwrap();
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(
        dispositions(&run)[0],
        Disposition::Refused(CallRefusal::ProposalNotDue)
    );
    assert!(desk.proposals().is_empty());
    assert!(desk.reads.is_empty());
    holds(&mut rig, &plan, &run, &desk);
}

/// Same-approach refusals trigger a redesign exactly at the plan's limit
/// (2 here): the first refusal mints nothing, the second mints redesign 1
/// with its count. Audit test (orchestrator, COORD-1 mutant survivor).
#[test]
fn same_approach_refusals_trigger_a_redesign_at_the_limit_and_not_before() {
    let mut rig = Rig::new("coord-same-limit");
    let mut p = with_attempts(parts(), 8);
    p.tools.push(propose_tool());
    p.policy.coord = Some(policy(OnSilence::Own, 2, false));
    let plan = plan(p);
    let mut model = HandBuilt::replies(vec![
        calling(vec![attempt("a1", 0, "", "", "fixed")]),
        calling(vec![attempt("a2", 1, "the bound", "nothing", "fixed")]),
        calling(vec![attempt("a3", 1, "the bound", "nothing", "fixed")]),
        calling(vec![propose("p1", "bisect the parser")]),
        calling(vec![attempt("a4", 1, "finding one", "a new claim", "done")]),
    ]);
    let mut verifier = Scripted::passing_after(&["finding one"]);
    let mut desk = Desk::new(&plan, vec![vec![Down::Approve]]);
    let run = run_coord(&mut rig, &plan, &mut model, &mut verifier, None, &mut desk).unwrap();

    let same = dispositions(&run)
        .iter()
        .filter(|d| matches!(d, Disposition::Refused(CallRefusal::SameApproach { .. })))
        .count();
    assert_eq!(same, 2);
    assert_eq!(
        kinds(&run),
        [
            "redesign 1 same 2",
            "outbox 1",
            "await 1",
            "inbox 1 0x13",
            "close Finished"
        ]
    );
    // The redesign notice leads the request after the second refusal, not
    // the one after the first.
    assert!(notices(&model, 2).is_empty());
    assert_eq!(notices(&model, 3)[0].0, NoticeRole::Redesign(1));
    holds(&mut rig, &plan, &run, &desk);
}

/// Packet COORD-3: a tap that cannot take an entry is a fault, and the
/// next read of the bus stops the run naming it; the entries before it
/// were handed over in order.
#[test]
fn a_tap_that_cannot_take_an_entry_stops_the_run_at_the_next_read_of_the_bus() {
    let mut rig = Rig::new("coord-tap-fault");
    let plan = plan(coord_parts(policy(OnSilence::Own, 2, true)));
    let mut model = HandBuilt::replies(vec![
        calling(vec![shell("c1", "true")]),
        calling(vec![attempt("a1", 0, "start", "first", "first")]),
    ]);
    let mut verifier = Scripted::passing_after(&[]);
    let mut desk = Desk::new(&plan, Vec::new());
    // Entry 2 is turn 1's receipt: Open, the turn-start reading, the turn.
    desk.refuse_tap_at = Some(2);
    let e = run_coord(&mut rig, &plan, &mut model, &mut verifier, None, &mut desk).unwrap_err();
    assert!(e.contains("the bus's tap could not take an entry"), "{e}");
    assert!(e.contains("the tap is full"), "{e}");
    assert_eq!(desk.tapped.len(), 2);
    // Turn 1's start read the bus once; turn 2's start never did.
    assert_eq!(desk.reads, vec![None]);
}

/// A desk whose tap leaves a file when it is handed an `Intent`.
struct Marks {
    desk: Desk,
    mark: std::path::PathBuf,
}

impl BusPort for Marks {
    fn identity(&self) -> Digest32 {
        self.desk.identity()
    }

    fn send(&mut self, message: &[u8]) -> Result<(), OmError> {
        self.desk.send(message)
    }

    fn poll(&mut self) -> Result<Vec<Vec<u8>>, OmError> {
        self.desk.poll()
    }

    fn wait(&mut self, millis: u64) -> Result<Vec<Vec<u8>>, OmError> {
        self.desk.wait(millis)
    }

    fn sealed(&mut self, entry: &LoopReceipt) -> Result<(), OmError> {
        if matches!(entry.body().kind, EntryKind::Intent { .. }) {
            std::fs::write(&self.mark, b"seen").unwrap();
        }
        self.desk.sealed(entry)
    }
}

/// The write-ahead order, seen from the call: the tap holds the `Intent`
/// before the command it announces starts. The command itself says so.
#[test]
fn the_tap_has_the_intent_before_the_call_it_announces_is_made() {
    let mut rig = Rig::new("coord-intent-first");
    let plan = plan(coord_parts(policy(OnSilence::Own, 2, true)));
    let mut model = HandBuilt::replies(vec![
        calling(vec![shell("c1", "cat intent")]),
        calling(vec![attempt("a1", 0, "start", "first", "first")]),
    ]);
    let mut verifier = Scripted::passing_after(&[]);
    let mut bus = Marks {
        desk: Desk::new(&plan, Vec::new()),
        mark: rig.work().join("intent"),
    };
    let mut tools = EnginePort::new(&rig.engine);
    let ports = LoopPorts {
        verifier: Some(&mut verifier as &mut dyn VerifierPort),
        bus: Some(&mut bus as &mut dyn BusPort),
        ..Default::default()
    };
    let run = run_loop_ports(
        &plan,
        &mut model,
        &mut tools,
        &mut Clock::ticking(5),
        &mut rig.store,
        ports,
    )
    .unwrap();
    let Disposition::Ran { output, .. } = dispositions(&run)[0] else {
        panic!("{:?}", dispositions(&run)[0]);
    };
    assert_eq!(output, sha256(b"seen"));
    holds(&mut rig, &plan, &run, &bus.desk);
}

/// The words of a lost agent's entry come from a path or a message the agent
/// chose: a control character in them is a blank, and the rest stands.
#[test]
fn the_reason_of_a_loss_holds_no_control_character() {
    use om_harness::ir::harness_loop::bus::CoordKind;
    let said = CoordKind::lost(b"a", "a\nb\u{1b}[2Jc\u{7f}\u{85}\u{20ac}");
    let CoordKind::Lost { why, .. } = said else {
        panic!("{said:?}")
    };
    assert_eq!(why, "a b [2Jc  \u{20ac}".as_bytes());
}
