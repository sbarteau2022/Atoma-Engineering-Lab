//! The run policy of packet LOOP-2 (`evidence/review/harness-r22.txt`
//! sections 12, 15 and 16): hook readings and the server's request id,
//! phases, fail forward at the gate, and a memory port. One test or more per
//! hypothesis H-LOOP-2 to H-LOOP-6; H-LOOP-1 (nothing old moves) is the
//! unchanged HW-1 parity test and every existing replay and golden test.
//!
//! Provenance: packet LOOP-2. The replies are a hand-built protocol case (see
//! `agent_kit`). The verifier answers and the memory below are typed values
//! written in the test: [`Notebook`] is a hand-built memory port, not a
//! memory; the real memory port over `om-memory` is tested in
//! `om-harness-model` under the `edge` feature.

use super::agent_kit::*;
use super::agent_reset::dispositions;
use om_harness::ir::harness_loop::{
    decode_note, ArgValue, AttemptBody, AttemptFault, AttemptPolicy, CallRefusal, Disposition,
    EntryKind, FinishVerifier, GateResult, InputPoint, LoopOutcome, LoopPlan, LoopPlanParts,
    MemoryAnswer, MemoryHit, MemoryOp, MemoryRef, ModelFailureKind, ModelReply, ModelRequest,
    NativeCall, NoteKind, ParamDecl, ParamType, PhasePolicy, SchemaWhy, ToolTarget,
};
use om_harness::{
    run_loop, run_loop_ports, sha256, EnginePort, LoopLog, LoopPorts, LoopRun, MemoryPort,
    ModelError, ModelPort, VerifierPort, VerifyAnswer,
};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::VecDeque;

// ------------------------------------------------------------------- plans

fn text_param(name: &str, required: bool) -> ParamDecl {
    ParamDecl {
        name: name.as_bytes().to_vec(),
        ty: ParamType::Str { max_bytes: 1000 },
        description: format!("the {name}").into_bytes(),
        required,
        default: None,
        format: None,
    }
}

pub(super) fn with_hooks(mut p: LoopPlanParts) -> LoopPlanParts {
    p.policy.hooks = true;
    p
}

pub(super) fn with_phases(mut p: LoopPlanParts) -> LoopPlanParts {
    p.tools.push(decl(
        "note_research",
        vec![
            text_param("finding", true),
            text_param("question", true),
            text_param("source", true),
        ],
        ToolTarget::Research,
    ));
    p.tools.push(decl(
        "state_hypothesis",
        vec![
            text_param("claim", true),
            text_param("refuted_if", true),
            text_param("test", true),
        ],
        ToolTarget::Hypothesis,
    ));
    p.policy.phases = Some(PhasePolicy {
        build_tools: vec![b"echo".to_vec(), b"shell".to_vec()],
    });
    p
}

pub(super) fn with_attempts(mut p: LoopPlanParts, stall_limit: u32) -> LoopPlanParts {
    p.tools[0] = decl(
        "finish",
        vec![
            ParamDecl {
                name: b"answers".to_vec(),
                ty: ParamType::Int { lo: 0, hi: 1000 },
                description: b"the attempt this one answers".to_vec(),
                required: true,
                default: None,
                format: None,
            },
            text_param("cause", true),
            text_param("changes", true),
            text_param("summary", false),
        ],
        ToolTarget::Finish,
    );
    p.verifier = Some(FinishVerifier {
        name: b"engineering_verify".to_vec(),
    });
    p.policy.attempts = Some(AttemptPolicy { stall_limit });
    p
}

pub(super) fn with_memory(mut p: LoopPlanParts) -> LoopPlanParts {
    p.tools.push(decl(
        "memory_commit",
        vec![text_param("summary", true)],
        ToolTarget::MemoryCommit,
    ));
    p.tools.push(decl(
        "memory_recall",
        vec![text_param("query", true)],
        ToolTarget::MemoryRecall,
    ));
    p.policy.memory = Some(MemoryRef {
        name: b"short_term".to_vec(),
        recall_limit: 4,
    });
    p
}

// ------------------------------------------------------------------- calls

pub(super) fn research(id: &str) -> NativeCall {
    native(
        id,
        "note_research",
        &[
            ("finding", s("the parser drops the last byte")),
            ("question", s("why does the round trip fail")),
            ("source", s("tests/parse.rs:40")),
        ],
    )
}

pub(super) fn hypothesis(id: &str) -> NativeCall {
    native(
        id,
        "state_hypothesis",
        &[
            ("claim", s("an off-by-one in the length check")),
            ("refuted_if", s("the test still fails with the bound fixed")),
            ("test", s("cargo test parse")),
        ],
    )
}

pub(super) fn attempt(
    id: &str,
    answers: i64,
    cause: &str,
    changes: &str,
    summary: &str,
) -> NativeCall {
    native(
        id,
        "finish",
        &[
            ("answers", ArgValue::Int(answers)),
            ("cause", s(cause)),
            ("changes", s(changes)),
            ("summary", s(summary)),
        ],
    )
}

pub(super) fn commit(id: &str, summary: &str) -> NativeCall {
    native(id, "memory_commit", &[("summary", s(summary))])
}

pub(super) fn recall(id: &str, query: &str) -> NativeCall {
    native(id, "memory_recall", &[("query", s(query))])
}

// ------------------------------------------------------------------- ports

/// The verifier's answers, typed values written in the test, served in
/// order. Asked once more than it has, it errors, which stops the run.
pub(super) struct Scripted {
    answers: VecDeque<VerifyAnswer>,
    pub(super) asked: usize,
}

impl Scripted {
    pub(super) fn failing(findings: &[&str]) -> Scripted {
        Scripted {
            answers: findings
                .iter()
                .map(|f| VerifyAnswer::Fail(f.as_bytes().to_vec()))
                .collect(),
            asked: 0,
        }
    }

    /// Fails with these findings, then passes.
    pub(super) fn passing_after(findings: &[&str]) -> Scripted {
        let mut v = Scripted::failing(findings);
        v.answers.push_back(VerifyAnswer::Pass(b"pass".to_vec()));
        v
    }
}

impl VerifierPort for Scripted {
    fn verify(&mut self, _name: &[u8], _summary: &[u8]) -> Result<VerifyAnswer, OmError> {
        self.asked += 1;
        self.answers
            .pop_front()
            .ok_or_else(|| OmError::Refused("the scripted verifier was asked again".to_string()))
    }
}

/// A hand-built memory port: committed summaries in a list, a recall
/// answering the summaries that contain the query, in commit order. Not a
/// memory.
pub(super) struct Notebook {
    entries: Vec<(Vec<u8>, Digest32)>,
    pub(super) fail: bool,
    pub(super) asked: usize,
}

impl Notebook {
    pub(super) fn new() -> Notebook {
        Notebook {
            entries: Vec::new(),
            fail: false,
            asked: 0,
        }
    }

    fn id_of(summary: &[u8]) -> [u8; 16] {
        let mut id = [0u8; 16];
        id.copy_from_slice(&sha256(summary).0[..16]);
        id
    }
}

impl MemoryPort for Notebook {
    fn identity(&self) -> Digest32 {
        sha256(b"a hand-built notebook")
    }

    fn commit(
        &mut self,
        summary: &[u8],
        receipt: Digest32,
        _sources: &[Digest32],
    ) -> Result<MemoryAnswer, OmError> {
        self.asked += 1;
        if self.fail {
            return Err(OmError::Refused("the notebook is closed".to_string()));
        }
        assert_ne!(receipt, Digest32::ZERO, "a commit names the chain's head");
        let already_present = self.entries.iter().any(|(s, _)| s == summary);
        if !already_present {
            self.entries.push((summary.to_vec(), receipt));
        }
        Ok(MemoryAnswer::Committed {
            entry: Notebook::id_of(summary),
            content: sha256(summary),
            already_present,
        })
    }

    fn recall(&mut self, query: &[u8], k: u32) -> Result<MemoryAnswer, OmError> {
        self.asked += 1;
        let hits: Vec<MemoryHit> = self
            .entries
            .iter()
            .filter(|(s, _)| s.windows(query.len()).any(|w| w == query))
            .take(k as usize)
            .map(|(s, r)| MemoryHit {
                entry: Notebook::id_of(s),
                receipt: *r,
                text: s.clone(),
            })
            .collect();
        Ok(MemoryAnswer::Recalled {
            answer: sha256(query),
            hits,
        })
    }
}

/// The hand-built model, with a request id for each attempt from 100 up,
/// as om-server gives one in its `x-om-request-id` header.
pub(super) struct Served {
    pub(super) inner: HandBuilt,
    pub(super) next: u64,
    pub(super) last: Option<u64>,
}

impl ModelPort for Served {
    fn identity(&self) -> Digest32 {
        self.inner.identity()
    }

    fn context_window(&self) -> Option<u32> {
        self.inner.context_window()
    }

    fn complete(&mut self, request: &ModelRequest, wall: u64) -> Result<ModelReply, ModelError> {
        self.last = Some(self.next);
        self.next += 1;
        self.inner.complete(request, wall)
    }

    fn served_id(&self) -> Option<u64> {
        self.last
    }
}

// ----------------------------------------------------------------- reading

fn attempts_of(run: &LoopRun) -> Vec<(Digest32, AttemptBody)> {
    run.log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Attempt(a) => Some((e.digest(), *a)),
            _ => None,
        })
        .collect()
}

pub(crate) fn inputs_of(run: &LoopRun) -> Vec<(u32, InputPoint, u64)> {
    run.log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Input {
                turn,
                point,
                elapsed_millis,
                ..
            } => Some((*turn, *point, *elapsed_millis)),
            _ => None,
        })
        .collect()
}

fn run_with(
    rig: &mut Rig,
    plan: &LoopPlan,
    model: &mut dyn ModelPort,
    clock: &mut Clock,
    verifier: Option<&mut Scripted>,
    memory: Option<&mut Notebook>,
) -> LoopRun {
    let mut tools = EnginePort::new(&rig.engine);
    let ports = LoopPorts {
        library: None,
        code: None,
        verifier: verifier.map(|v| v as &mut dyn VerifierPort),
        memory: memory.map(|m| m as &mut dyn MemoryPort),

        workspace: None,
        turns: None,
        bus: None,
        regulator: None,
        journal: None,
    };
    run_loop_ports(plan, model, &mut tools, clock, &mut rig.store, ports)
        .unwrap_or_else(|e| panic!("the run aborted: {e}"))
}

// ------------------------------------------------------------- H-LOOP-5

/// Hooks: a reading after every model attempt (a failed one included) and
/// after every tool return, the server's request id of each attempt, and
/// latency as the difference of two recorded readings. Replay reproduces
/// every new entry.
#[test]
fn hooks_record_a_reading_after_each_model_attempt_and_tool_and_the_request_id() {
    let mut rig = Rig::new("loop2-hooks");
    let plan = plan(with_hooks(parts()));
    assert_eq!(&plan.encode()[12..14], &[4, 0]);
    let mut model = Served {
        inner: HandBuilt::new(vec![
            Err(ModelError::new(ModelFailureKind::RateLimited, "busy")),
            Ok(calling(vec![echo("e1", "hello")])),
            Ok(calling(vec![finish("f1", "done")])),
        ]),
        next: 100,
        last: None,
    };
    let mut clock = Clock::ticking(7);
    let run = run_with(&mut rig, &plan, &mut model, &mut clock, None, None);
    assert_eq!(run.outcome, LoopOutcome::Finished);

    let points: Vec<(u32, InputPoint)> = inputs_of(&run).iter().map(|i| (i.0, i.1)).collect();
    assert_eq!(
        points,
        [
            (1, InputPoint::TurnStart),
            (1, InputPoint::AfterModel(1)),
            (1, InputPoint::AfterWait(1)),
            (1, InputPoint::AfterModel(2)),
            (1, InputPoint::BeforeCall(0)),
            (1, InputPoint::AfterTool(0)),
            (2, InputPoint::TurnStart),
            (2, InputPoint::AfterModel(1)),
            (2, InputPoint::BeforeCall(0)),
        ]
    );
    let served: Vec<(u32, u32, u64)> = run
        .log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Served {
                turn,
                attempt,
                request_id,
            } => Some((*turn, *attempt, *request_id)),
            _ => None,
        })
        .collect();
    assert_eq!(served, [(1, 1, 100), (1, 2, 101), (2, 1, 102)]);
    // Each Served entry comes right after the reading of its attempt.
    for (at, e) in run.log.entries().iter().enumerate() {
        if let EntryKind::Served { attempt, .. } = &e.body().kind {
            let EntryKind::Input { point, .. } = &run.log.entries()[at - 1].body().kind else {
                panic!("a served id that does not follow a reading");
            };
            assert_eq!(*point, InputPoint::AfterModel(*attempt));
        }
    }
    // Latency is derivable from the record: the tool's is after_tool less
    // before_call, the model's after_model less the reading it started from.
    let at = |turn: u32, point: InputPoint| {
        inputs_of(&run)
            .into_iter()
            .find(|i| i.0 == turn && i.1 == point)
            .map(|i| i.2)
            .unwrap()
    };
    let tool = at(1, InputPoint::AfterTool(0)) - at(1, InputPoint::BeforeCall(0));
    let first = at(1, InputPoint::AfterModel(1)) - at(1, InputPoint::TurnStart);
    let retry = at(1, InputPoint::AfterModel(2)) - at(1, InputPoint::AfterWait(1));
    assert_eq!((tool, first, retry), (7, 7, 7));
    replays(&mut rig, &plan, &run);
    misses_every_file(&rig, &plan, &run);
}

/// The same run under a plan that does not ask for hooks has none of the
/// new readings and no request id, even from a port that has ids.
#[test]
fn a_plan_without_hooks_reads_nothing_new_and_records_no_request_id() {
    let mut rig = Rig::new("loop2-no-hooks");
    let plan = plan(parts());
    assert_eq!(&plan.encode()[12..14], &[1, 0]);
    let mut model = Served {
        inner: HandBuilt::replies(vec![
            calling(vec![echo("e1", "hello")]),
            calling(vec![finish("f1", "done")]),
        ]),
        next: 100,
        last: None,
    };
    let mut clock = Clock::ticking(7);
    let run = run_with(&mut rig, &plan, &mut model, &mut clock, None, None);
    assert!(inputs_of(&run)
        .iter()
        .all(|i| !matches!(i.1, InputPoint::AfterModel(_) | InputPoint::AfterTool(_))));
    assert!(!run
        .log
        .entries()
        .iter()
        .any(|e| matches!(e.body().kind, EntryKind::Served { .. })));
    // And it is the run the plain entry point makes, byte for byte (in the
    // same rig: the process executor's identity names its directory).
    let mut model2 = HandBuilt::replies(vec![
        calling(vec![echo("e1", "hello")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let mut clock2 = Clock::ticking(7);
    let mut tools = EnginePort::new(&rig.engine);
    let plain = run_loop(&plan, &mut model2, &mut tools, &mut clock2, &mut rig.store).unwrap();
    assert_eq!(plain.log.encode(), run.log.encode());
}

// ------------------------------------------------------------- packet SEAL

/// A model that names, beside its request id, the record and ticket that
/// served it, as om-server's `x-om-record` and `x-om-ticket` do; the second
/// attempt's server named none (a request refused before the driver).
struct Sealing {
    inner: Served,
    calls: u32,
}

impl ModelPort for Sealing {
    fn identity(&self) -> Digest32 {
        self.inner.identity()
    }

    fn context_window(&self) -> Option<u32> {
        self.inner.context_window()
    }

    fn complete(&mut self, request: &ModelRequest, wall: u64) -> Result<ModelReply, ModelError> {
        self.calls += 1;
        self.inner.complete(request, wall)
    }

    fn served_id(&self) -> Option<u64> {
        self.inner.served_id()
    }

    fn served_at(&self) -> Option<(Digest32, u64)> {
        (self.calls != 2).then(|| (Digest32([9; 32]), u64::from(self.calls) * 10))
    }
}

type SealedRow = (u32, u32, Option<u64>, Option<(Digest32, u64)>);

fn sealed_of(run: &LoopRun) -> Vec<SealedRow> {
    run.log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Sealed {
                turn,
                attempt,
                request_id,
                at,
            } => Some((*turn, *attempt, *request_id, *at)),
            _ => None,
        })
        .collect()
}

/// A sealed plan is version 21, round trips with its calls typed or not,
/// and records what served every model attempt (a failed one included),
/// with or without hooks; replay and the SITREP checker reproduce and
/// accept it. A plan that is not sealed records none from the same port.
#[test]
fn a_sealed_plan_records_the_record_and_ticket_of_every_model_attempt() {
    for hooks in [false, true] {
        let mut rig = Rig::new(&format!("seal-{hooks}"));
        let mut parts = if hooks { with_hooks(parts()) } else { parts() };
        parts.policy.sealed = true;
        let plan = plan(parts.clone());
        assert_eq!(&plan.encode()[12..14], &[21, 0]);
        assert_eq!(LoopPlan::decode(&plan.encode()).unwrap(), plan);
        let mut typed = parts.clone();
        typed.policy.typed_calls = true;
        let typed = LoopPlan::new(typed).unwrap();
        assert_ne!(typed.encode(), plan.encode());
        assert_eq!(LoopPlan::decode(&typed.encode()).unwrap(), typed);
        let mut model = Sealing {
            inner: Served {
                inner: HandBuilt::new(vec![
                    Err(ModelError::new(ModelFailureKind::RateLimited, "busy")),
                    Ok(calling(vec![echo("e1", "hello")])),
                    Ok(calling(vec![finish("f1", "done")])),
                ]),
                next: 100,
                last: None,
            },
            calls: 0,
        };
        let mut clock = Clock::ticking(7);
        let run = run_with(&mut rig, &plan, &mut model, &mut clock, None, None);
        assert_eq!(run.outcome, LoopOutcome::Finished);
        let r = Digest32([9; 32]);
        assert_eq!(
            sealed_of(&run),
            [
                (1, 1, Some(100), Some((r, 10))),
                (1, 2, Some(101), None),
                (2, 1, Some(102), Some((r, 30))),
            ],
            "hooks={hooks}"
        );
        assert!(!run
            .log
            .entries()
            .iter()
            .any(|e| matches!(e.body().kind, EntryKind::Served { .. })));
        replays(&mut rig, &plan, &run);
        om_harness::agent::sitrep::facts(&run.log, &plan, &rig.store)
            .unwrap_or_else(|e| panic!("hooks={hooks}: {e}"));
    }
    // Not sealed: nothing is recorded from the same port.
    let mut rig = Rig::new("seal-off");
    let plan = plan(parts());
    let mut model = Sealing {
        inner: Served {
            inner: HandBuilt::replies(vec![calling(vec![finish("f1", "done")])]),
            next: 1,
            last: None,
        },
        calls: 0,
    };
    let run = run_with(
        &mut rig,
        &plan,
        &mut model,
        &mut Clock::ticking(7),
        None,
        None,
    );
    assert!(sealed_of(&run).is_empty());
}

// ------------------------------------------------------------- H-LOOP-2

/// Phases: a build tool is refused until the run holds a research record
/// and a hypothesis record; a hypothesis is refused until it holds a
/// research record; each refusal names what is missing; with both, the
/// build tool runs.
#[test]
fn a_build_tool_is_refused_until_research_and_hypothesis_are_held_and_then_runs() {
    let mut rig = Rig::new("loop2-phases");
    let plan = plan(with_phases(parts()));
    let mut model = HandBuilt::replies(vec![
        calling(vec![echo("b1", "too early")]),
        calling(vec![hypothesis("h1")]),
        calling(vec![research("r1")]),
        calling(vec![echo("b2", "still early")]),
        calling(vec![hypothesis("h2")]),
        calling(vec![echo("b3", "now")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let mut clock = Clock::ticking(5);
    let run = run_with(&mut rig, &plan, &mut model, &mut clock, None, None);
    assert_eq!(run.outcome, LoopOutcome::Finished);
    let d = dispositions(&run);
    assert_eq!(
        d[0],
        Disposition::Refused(CallRefusal::PhaseMissing {
            research: true,
            hypothesis: true
        })
    );
    assert_eq!(
        d[1],
        Disposition::Refused(CallRefusal::PhaseMissing {
            research: true,
            hypothesis: false
        })
    );
    let Disposition::Noted {
        kind: NoteKind::Research,
        record,
    } = d[2]
    else {
        panic!("research was not kept: {:?}", d[2]);
    };
    let bytes = rig.store_get(&record);
    let (kind, fields) = decode_note(&bytes).unwrap();
    assert_eq!(kind, NoteKind::Research);
    assert_eq!(fields[0], b"the parser drops the last byte");
    assert_eq!(
        d[3],
        Disposition::Refused(CallRefusal::PhaseMissing {
            research: false,
            hypothesis: true
        })
    );
    assert!(matches!(
        d[4],
        Disposition::Noted {
            kind: NoteKind::Hypothesis,
            ..
        }
    ));
    assert!(matches!(d[5], Disposition::Ran { .. }), "{:?}", d[5]);

    // The refusals the model was shown name the missing records.
    let shown = |turn: usize| {
        let request = &model.requests[turn];
        match request.messages.last().unwrap() {
            om_harness::ir::harness_loop::Message::ToolResult { text, .. } => {
                String::from_utf8(text.clone()).unwrap()
            }
            other => panic!("not a tool result: {other:?}"),
        }
    };
    let first = shown(1);
    assert!(
        first.contains("no a research record (call \"note_research\" first) and no a hypothesis record (call \"state_hypothesis\" first)"),
        "{first}"
    );
    let second = shown(4);
    assert!(
        second.contains("a hypothesis record (call \"state_hypothesis\" first)")
            && !second.contains("research record"),
        "{second}"
    );
    replays(&mut rig, &plan, &run);
    misses_every_file(&rig, &plan, &run);
}

/// A note field that says nothing is refused, naming the field.
#[test]
fn an_empty_note_field_is_refused_as_empty() {
    let mut rig = Rig::new("loop2-empty-note");
    let plan = plan(with_phases(parts()));
    let mut model = HandBuilt::replies(vec![
        calling(vec![native(
            "r1",
            "note_research",
            &[("finding", s("")), ("question", s("q")), ("source", s("s"))],
        )]),
        calling(vec![finish("f1", "done")]),
    ]);
    let mut clock = Clock::ticking(5);
    let run = run_with(&mut rig, &plan, &mut model, &mut clock, None, None);
    assert_eq!(
        dispositions(&run)[0],
        Disposition::Refused(CallRefusal::Schema {
            field: sha256(b"finding"),
            why: SchemaWhy::Empty
        })
    );
    assert!(model.shown("r1").contains("field=\"finding\""));
}

// ------------------------------------------------------------- H-LOOP-3

/// No same retry: an attempt whose approach digest is an earlier one's at
/// the same gate is refused, naming that attempt's receipt, and the gate is
/// not asked. Work in between changes the approach.
#[test]
fn the_same_approach_at_the_same_gate_is_refused_naming_the_earlier_receipt() {
    same_approach("loop2-same", with_attempts(parts(), 8));
}

/// Packet HAR-LIVE: the rule is the same under a live policy, whose repeat
/// notice refuses nothing: the identical retry is still refused, by the
/// attempt rule, with the same record.
#[test]
fn the_same_approach_is_still_refused_under_a_live_policy() {
    let mut p = with_attempts(parts(), 8);
    p.policy.prefix_stable = true;
    p.policy.live = Some(om_harness::ir::harness_loop::LivePolicy {
        summary_grace_millis: 2_000,
        read_before_end: false,
    });
    same_approach("live-same", p);
}

fn same_approach(tag: &str, p: LoopPlanParts) {
    let mut rig = Rig::new(tag);
    let plan = plan(p);
    let mut model = HandBuilt::replies(vec![
        calling(vec![attempt("a1", 0, "", "", "fixed")]),
        calling(vec![attempt("a2", 1, "the bound", "nothing", "fixed")]),
        calling(vec![echo("e1", "work")]),
        calling(vec![attempt("a3", 1, "the bound", "ran the echo", "fixed")]),
        calling(vec![attempt("a4", 2, "finding two", "a new claim", "done")]),
    ]);
    let mut verifier = Scripted::passing_after(&["finding one", "finding two"]);
    let mut clock = Clock::ticking(5);
    let run = run_with(
        &mut rig,
        &plan,
        &mut model,
        &mut clock,
        Some(&mut verifier),
        None,
    );
    let attempts = attempts_of(&run);
    assert_eq!(attempts.len(), 3);
    let (first_receipt, first) = attempts[0];
    assert_eq!((first.number, first.answers, first.moved), (1, 0, true));
    let d = dispositions(&run);
    assert_eq!(
        d[1],
        Disposition::Refused(CallRefusal::SameApproach {
            earlier: first_receipt
        })
    );
    let text = model_shown(&model, 2);
    assert!(
        text.contains(&format!("receipt sha256={first_receipt}")) && text.contains("attempt 1"),
        "{text}"
    );
    // The gate was asked for attempts 1, 2 and 3, never for the repeat.
    assert_eq!(verifier.asked, 3);
    assert_eq!(run.outcome, LoopOutcome::Finished);
    let (_, second) = attempts[1];
    assert_eq!((second.number, second.answers, second.moved), (2, 1, true));
    replays(&mut rig, &plan, &run);
    misses_every_file(&rig, &plan, &run);
}

/// An attempt after the first names the attempt it answers, why that one
/// failed and what it changes; otherwise it is refused and the gate is not
/// asked.
#[test]
fn an_attempt_that_does_not_state_what_it_answers_or_changes_is_refused() {
    let mut rig = Rig::new("loop2-unstated");
    let plan = plan(with_attempts(parts(), 8));
    let mut model = HandBuilt::replies(vec![
        calling(vec![attempt("a0", 3, "", "", "first")]),
        calling(vec![attempt("a1", 0, "", "", "first")]),
        calling(vec![attempt("a2", 0, "c", "x", "second")]),
        calling(vec![attempt("a3", 2, "c", "x", "second")]),
        calling(vec![attempt("a4", 1, "", "x", "second")]),
        calling(vec![attempt("a5", 1, "c", "", "second")]),
        calling(vec![attempt("a6", 1, "c", "x", "second")]),
    ]);
    let mut verifier = Scripted::passing_after(&["finding"]);
    let mut clock = Clock::ticking(5);
    let run = run_with(
        &mut rig,
        &plan,
        &mut model,
        &mut clock,
        Some(&mut verifier),
        None,
    );
    let d = dispositions(&run);
    let unstated = |f| Disposition::Refused(CallRefusal::AttemptUnstated(f));
    assert_eq!(d[0], unstated(AttemptFault::NoSuchAttempt));
    assert!(matches!(d[1], Disposition::FinishRefused { .. }));
    assert_eq!(d[2], unstated(AttemptFault::NamesNone));
    assert_eq!(d[3], unstated(AttemptFault::NoSuchAttempt));
    assert_eq!(d[4], unstated(AttemptFault::NoCause));
    assert_eq!(d[5], unstated(AttemptFault::NoChange));
    assert!(matches!(d[6], Disposition::Finished { pass: Some(_), .. }));
    assert_eq!(verifier.asked, 2);
    replays(&mut rig, &plan, &run);
}

// ------------------------------------------------------------- H-LOOP-4

/// Failing forward ends: attempts whose findings do not move and that
/// learned nothing new stall; at the plan's limit the run closes with
/// `Stalled`, and the last attempt's record says so.
#[test]
fn the_stall_limit_closes_the_run_as_stalled_with_the_attempt_records() {
    let mut rig = Rig::new("loop2-stall");
    let plan = plan(with_attempts(parts(), 2));
    let mut model = HandBuilt::replies(vec![
        calling(vec![attempt("a1", 0, "", "", "try")]),
        calling(vec![echo("e1", "one")]),
        calling(vec![attempt("a2", 1, "the same finding", "ran one", "try")]),
        calling(vec![echo("e2", "two")]),
        calling(vec![attempt("a3", 2, "the same finding", "ran two", "try")]),
    ]);
    let mut verifier = Scripted::failing(&["same", "same", "same"]);
    let mut clock = Clock::ticking(5);
    let run = run_with(
        &mut rig,
        &plan,
        &mut model,
        &mut clock,
        Some(&mut verifier),
        None,
    );
    assert_eq!(run.outcome, LoopOutcome::Stalled);
    assert_eq!(run.log.closed(), Some(LoopOutcome::Stalled));
    let a: Vec<AttemptBody> = attempts_of(&run).into_iter().map(|x| x.1).collect();
    assert_eq!(a.len(), 3);
    assert_eq!(
        a.iter()
            .map(|x| (x.moved, x.stalled, x.stalled_total))
            .collect::<Vec<_>>(),
        [(true, false, 0), (false, true, 1), (false, true, 2)]
    );
    assert_eq!(a[2].result, GateResult::Failed(sha256(b"same")));
    // The cause and the change are kept by digest.
    assert_eq!(a[2].cause, sha256(b"the same finding"));
    assert_eq!(rig.store_get(&a[2].changes), b"ran two");
    replays(&mut rig, &plan, &run);
}

/// Findings that change, or a new memory entry, are progress: no stall.
#[test]
fn moved_findings_or_a_new_memory_entry_are_not_a_stall() {
    let mut rig = Rig::new("loop2-forward");
    let plan = plan(with_memory(with_attempts(parts(), 1)));
    let mut model = HandBuilt::replies(vec![
        calling(vec![attempt("a1", 0, "", "", "try")]),
        calling(vec![echo("e1", "one")]),
        // Findings move: not stalled.
        calling(vec![attempt("a2", 1, "f1", "ran one", "try")]),
        calling(vec![commit("m1", "the bound is off by one in parse.rs")]),
        // Same findings as a2, but a new memory entry: not stalled.
        calling(vec![attempt("a3", 2, "f2", "learned the bound", "try")]),
        calling(vec![commit("m2", "the bound is off by one in parse.rs")]),
        // Without other work the next attempt would be a3's approach again
        // (the same commit, the same claim) and be refused as such.
        calling(vec![echo("e2", "two")]),
        // Same findings, and the commit wrote nothing new: stalled, and the
        // limit of 1 closes the run.
        calling(vec![attempt("a4", 3, "f2", "committed again", "try")]),
    ]);
    let mut verifier = Scripted::failing(&["f1", "f2", "f2", "f2"]);
    let mut notebook = Notebook::new();
    let mut clock = Clock::ticking(5);
    let run = run_with(
        &mut rig,
        &plan,
        &mut model,
        &mut clock,
        Some(&mut verifier),
        Some(&mut notebook),
    );
    let a: Vec<AttemptBody> = attempts_of(&run).into_iter().map(|x| x.1).collect();
    assert_eq!(
        a.iter().map(|x| (x.moved, x.stalled)).collect::<Vec<_>>(),
        [(true, false), (true, false), (false, false), (false, true)]
    );
    assert_eq!(run.outcome, LoopOutcome::Stalled);
    replays(&mut rig, &plan, &run);
}

// ------------------------------------------------------------- H-LOOP-6

/// Memory by digest: commit and recall go through the port, each answer is
/// kept in the run's store and the receipt names its digest, and replay
/// reads the stored answers without the memory.
#[test]
fn memory_answers_are_kept_by_digest_and_replay_without_the_memory() {
    let mut rig = Rig::new("loop2-memory");
    let plan = plan(with_hooks(with_memory(with_phases(parts()))));
    let mut model = HandBuilt::replies(vec![
        calling(vec![research("r1")]),
        calling(vec![commit("m1", "the length check is off by one")]),
        calling(vec![recall("q1", "length check")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let mut notebook = Notebook::new();
    let mut clock = Clock::ticking(5);
    let run = run_with(
        &mut rig,
        &plan,
        &mut model,
        &mut clock,
        None,
        Some(&mut notebook),
    );
    assert_eq!(run.outcome, LoopOutcome::Finished);
    let d = dispositions(&run);
    let memory = sha256(b"a hand-built notebook");
    let Disposition::Memory {
        op: MemoryOp::Commit,
        memory: m,
        answer,
    } = d[1]
    else {
        panic!("{:?}", d[1]);
    };
    assert_eq!(m, memory);
    assert_eq!(
        MemoryAnswer::decode(&rig.store_get(&answer)).unwrap(),
        MemoryAnswer::Committed {
            entry: Notebook::id_of(b"the length check is off by one"),
            content: sha256(b"the length check is off by one"),
            already_present: false,
        }
    );
    let Disposition::Memory {
        op: MemoryOp::Recall,
        answer,
        ..
    } = d[2]
    else {
        panic!("{:?}", d[2]);
    };
    let MemoryAnswer::Recalled { hits, .. } =
        MemoryAnswer::decode(&rig.store_get(&answer)).unwrap()
    else {
        panic!("not a recall answer");
    };
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].text, b"the length check is off by one");
    assert!(model.shown("q1").contains("the length check is off by one"));
    // The memory is gone; replay needs only the run's store.
    drop(notebook);
    replays(&mut rig, &plan, &run);
    misses_every_file(&rig, &plan, &run);
    // A hook reading follows each memory call.
    let after: Vec<InputPoint> = inputs_of(&run)
        .iter()
        .filter(|i| matches!(i.1, InputPoint::AfterTool(_)))
        .map(|i| i.1)
        .collect();
    assert_eq!(after.len(), 2);
}

/// A plan that names a memory does not open without a port; a port that
/// fails is receipted as `MemoryFailed`, its words a fault, and the run
/// replays.
#[test]
fn a_memory_plan_needs_its_port_and_a_failing_port_is_receipted() {
    let mut rig = Rig::new("loop2-memory-port");
    let plan = plan(with_memory(parts()));
    let mut model = HandBuilt::replies(vec![calling(vec![commit("m1", "x")])]);
    let mut clock = Clock::ticking(5);
    let mut tools = EnginePort::new(&rig.engine);
    let err = run_loop(&plan, &mut model, &mut tools, &mut clock, &mut rig.store).unwrap_err();
    assert!(
        err.to_string()
            .contains("the plan names a memory and no memory port was given (memory=short_term)"),
        "{err}"
    );

    let mut model = HandBuilt::replies(vec![
        calling(vec![commit("m1", "x")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let mut notebook = Notebook::new();
    notebook.fail = true;
    let run = run_with(
        &mut rig,
        &plan,
        &mut model,
        &mut clock,
        None,
        Some(&mut notebook),
    );
    assert_eq!(
        dispositions(&run)[0],
        Disposition::MemoryFailed {
            op: MemoryOp::Commit,
            memory: sha256(b"a hand-built notebook"),
        }
    );
    assert!(run.faults[0].text.contains("the notebook is closed"));
    assert_eq!(model.shown("m1"), "error: the memory could not commit");
    replays(&mut rig, &plan, &run);
}

// ------------------------------------------------------- the new entries

/// Every new kind of entry is in the chain's verification: a changed byte
/// in an `Attempt` or a `Served` entry fails it.
#[test]
fn a_tampered_attempt_or_served_entry_fails_verification() {
    let mut rig = Rig::new("loop2-tamper");
    let plan = plan(with_hooks(with_attempts(parts(), 8)));
    let mut model = Served {
        inner: HandBuilt::replies(vec![
            calling(vec![attempt("a1", 0, "", "", "try")]),
            calling(vec![attempt("a2", 1, "no", "said more", "stop")]),
        ]),
        next: 7,
        last: None,
    };
    let mut verifier = Scripted::passing_after(&["no"]);
    let mut clock = Clock::ticking(5);
    let run = run_with(
        &mut rig,
        &plan,
        &mut model,
        &mut clock,
        Some(&mut verifier),
        None,
    );
    let bytes = run.log.encode();
    let head = run.log.head();
    assert!(LoopLog::decode_verified(&bytes, head).is_ok());
    for (at, e) in run.log.entries().iter().enumerate() {
        let new = matches!(
            e.body().kind,
            EntryKind::Attempt(_) | EntryKind::Served { .. }
        );
        if !new {
            continue;
        }
        let body = e.body().encode();
        let start = bytes
            .windows(body.len())
            .position(|w| w == body.as_slice())
            .unwrap_or_else(|| panic!("entry {at} is not in the log bytes"));
        // The last byte of the body: a field of the new kind.
        let mut bad = bytes.clone();
        bad[start + body.len() - 1] ^= 0x01;
        let e = LoopLog::decode_verified(&bad, head)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(&format!("entry={at}")),
            "entry {at}: the change was not named: {e}"
        );
    }
    replays(&mut rig, &plan, &run);
    misses_every_file(&rig, &plan, &run);
}

/// An `Attempt` or a `Served` entry outside the turn it belongs to is
/// refused by verification even when the chain's digests are all consistent
/// (a forger who rewrites the file can make them so).
#[test]
fn an_attempt_or_served_entry_moved_past_its_turn_is_refused_by_verification() {
    let mut rig = Rig::new("loop2-placement");
    let plan = plan(with_hooks(with_attempts(parts(), 8)));
    let mut model = Served {
        inner: HandBuilt::replies(vec![
            calling(vec![attempt("a1", 0, "", "", "try")]),
            calling(vec![attempt("a2", 1, "no", "said more", "stop")]),
        ]),
        next: 7,
        last: None,
    };
    let mut verifier = Scripted::passing_after(&["no"]);
    let mut clock = Clock::ticking(5);
    let run = run_with(
        &mut rig,
        &plan,
        &mut model,
        &mut clock,
        Some(&mut verifier),
        None,
    );
    let kinds: Vec<EntryKind> = run
        .log
        .entries()
        .iter()
        .map(|e| e.body().kind.clone())
        .collect();
    let header = run.log.encode()[..13].to_vec();
    assert!(header.starts_with(b"om-loop-log"));
    let rechain = |kinds: &[EntryKind]| {
        let mut out = header.clone();
        let mut prev = Digest32::ZERO;
        for (seq, kind) in kinds.iter().enumerate() {
            let encoded = om_harness::ir::harness_loop::LoopEntryBody {
                prev,
                seq: seq as u64,
                kind: kind.clone(),
            }
            .encode();
            let digest = sha256(&encoded);
            out.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
            out.extend_from_slice(&encoded);
            out.extend_from_slice(&digest.0);
            prev = digest;
        }
        (out, prev)
    };
    let (same, head) = rechain(&kinds);
    assert_eq!(head, run.log.head(), "the rebuilt chain is the run's");
    assert!(LoopLog::decode_verified(&same, head).is_ok());
    for (what, word) in [
        ("Attempt", "an attempt record"),
        ("Served", "a served request id"),
    ] {
        let at = kinds
            .iter()
            .position(|k| match k {
                EntryKind::Attempt(_) => what == "Attempt",
                EntryKind::Served { .. } => what == "Served",
                _ => false,
            })
            .unwrap();
        let turn = at
            + kinds[at..]
                .iter()
                .position(|k| matches!(k, EntryKind::Turn(_)))
                .unwrap();
        let mut moved = kinds.clone();
        let entry = moved.remove(at);
        moved.insert(turn, entry);
        let (bytes, head) = rechain(&moved);
        let e = LoopLog::decode_verified(&bytes, head)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(word) && e.contains("does not belong to the turn in progress"),
            "{what}: {e}"
        );
    }
}

// ------------------------------------------------------------------ helpers

fn model_shown(model: &HandBuilt, request: usize) -> String {
    match model.requests[request].messages.last().unwrap() {
        om_harness::ir::harness_loop::Message::ToolResult { text, .. } => {
            String::from_utf8(text.clone()).unwrap()
        }
        other => panic!("not a tool result: {other:?}"),
    }
}

trait StoreGet {
    fn store_get(&self, digest: &Digest32) -> Vec<u8>;
}

impl StoreGet for Rig {
    fn store_get(&self, digest: &Digest32) -> Vec<u8> {
        use om_harness::DeliverableStore;
        self.store
            .get(digest)
            .unwrap()
            .unwrap_or_else(|| panic!("the store does not hold {digest}"))
    }
}
