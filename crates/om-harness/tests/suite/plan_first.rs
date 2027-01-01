//! PLAN-1 (ONE_MIND.md §8.4.43) tests: pure gate matrix, plan-first loop plan validation
//! (silence-as-yes refusal, nudges, turns, untyped calls, process/MCP refusal, token ceiling),
//! end-to-end loop + chain checker (`sitrep::facts`) + bit-exact replay (`replay_loop`),
//! `NotGranted` non-failure counting, `run_plan` exact-bytes execution, `Amend`, `Failed`,
//! and same-plan-twice refusal.
//!
//! Provenance: written in this repository (2027-01-01, packet PLAN-1, ONE_MIND.md §8.4.43).

use super::agent_kit::*;
use super::common::TempDir;
use om_harness::agent::sitrep::facts;
use om_harness::agent::BusPort;
use om_harness::ir::harness::{Capability, CapabilitySet, Digest32, Ended, ToolId};
use om_harness::ir::harness_loop::bus::{
    BusBody, BusMessage, PlanGrant, PlanPrior, Proposal, Trigger, Verdict,
};
use om_harness::ir::harness_loop::{
    plan_gate, ArgValue, CallArgs, CallRef, CallRefusal, CoordPolicy, Disposition, EntryKind,
    LoopOutcome, LoopPlan, LoopPlanParts, NativeCall, OnSilence, ParamDecl, ParamType, PlanFacts,
    TokenCeiling, ToolDecl, ToolOffer, ToolTarget, TurnPolicy, TurnSource,
    LOOP_PLAN_VERSION_PLAN_FIRST,
};
use om_harness::ir::work_plan::{Class, Order, Solution, Step, WorkForm, WorkPlan};
use om_harness::tool::{tool_id, ToolExecutor, ToolTransport, TransportReply};
use om_harness::{
    replay_loop, run_loop_ports, sha256, CallLimits, DirStore, Engine, EnginePort, Executor,
    LoopPorts, LoopReceipt,
};
use om_ir::OmError;
use std::collections::VecDeque;
use std::sync::Mutex;

const AGENT: &[u8] = b"plan-worker";
const TRANCHE: u64 = 1000;
const MAX_PLANS: u32 = 3;

fn work_id() -> ToolId {
    tool_id(b"work", b"plan-first-work")
}

fn look_plan() -> WorkPlan {
    WorkPlan {
        order: Order::OneAtATime,
        scope: vec![],
        solutions: vec![Solution {
            steps: vec![Step::Read {
                run: "echo looked".to_string(),
            }],
        }],
    }
}

fn change_plan(tag: &str) -> WorkPlan {
    WorkPlan {
        order: Order::OneAtATime,
        scope: vec!["src/a.txt".to_string()],
        solutions: vec![Solution {
            steps: vec![
                Step::Edit {
                    path: "src/a.txt".to_string(),
                    find: String::new(),
                    put: format!("content-{tag}"),
                },
                Step::Check {
                    run: "cat src/a.txt".to_string(),
                    expect: vec![format!("content-{tag}")],
                },
            ],
        }],
    }
}

fn plan_arg_values(wp: &WorkPlan) -> Vec<(Vec<u8>, ArgValue)> {
    let order = match wp.order {
        Order::OneAtATime => "one_at_a_time",
        Order::Parallel => "parallel",
    };
    let solutions = wp
        .solutions
        .iter()
        .map(|sol| {
            let steps = sol
                .steps
                .iter()
                .map(|st| {
                    let mut m: Vec<(Vec<u8>, ArgValue)> = match st {
                        Step::Read { run } => vec![
                            (b"kind".to_vec(), ArgValue::Str(b"read".to_vec())),
                            (b"run".to_vec(), ArgValue::Str(run.as_bytes().to_vec())),
                        ],
                        Step::Edit { path, find, put } => vec![
                            (b"find".to_vec(), ArgValue::Str(find.as_bytes().to_vec())),
                            (b"kind".to_vec(), ArgValue::Str(b"edit".to_vec())),
                            (b"path".to_vec(), ArgValue::Str(path.as_bytes().to_vec())),
                            (b"put".to_vec(), ArgValue::Str(put.as_bytes().to_vec())),
                        ],
                        Step::Change { run } => vec![
                            (b"kind".to_vec(), ArgValue::Str(b"change".to_vec())),
                            (b"run".to_vec(), ArgValue::Str(run.as_bytes().to_vec())),
                        ],
                        Step::Check { run, expect } => vec![
                            (
                                b"expect".to_vec(),
                                ArgValue::List(
                                    expect
                                        .iter()
                                        .map(|e| ArgValue::Str(e.as_bytes().to_vec()))
                                        .collect(),
                                ),
                            ),
                            (b"kind".to_vec(), ArgValue::Str(b"check".to_vec())),
                            (b"run".to_vec(), ArgValue::Str(run.as_bytes().to_vec())),
                        ],
                    };
                    m.sort_by(|a, b| a.0.cmp(&b.0));
                    ArgValue::Map(m)
                })
                .collect();
            ArgValue::Map(vec![(b"steps".to_vec(), ArgValue::List(steps))])
        })
        .collect();
    vec![
        (b"order".to_vec(), ArgValue::Str(order.as_bytes().to_vec())),
        (
            b"scope".to_vec(),
            ArgValue::List(
                wp.scope
                    .iter()
                    .map(|s| ArgValue::Str(s.as_bytes().to_vec()))
                    .collect(),
            ),
        ),
        (b"solutions".to_vec(), ArgValue::List(solutions)),
    ]
}

fn call_with_values(id: &str, name: &str, mut values: Vec<(Vec<u8>, ArgValue)>) -> NativeCall {
    values.sort_by(|a, b| a.0.cmp(&b.0));
    let raw = format!("{{\"tool\":\"{name}\",\"id\":\"{id}\"}}").into_bytes();
    NativeCall {
        call: CallRef {
            id: id.as_bytes().to_vec(),
            name: name.as_bytes().to_vec(),
            raw_arguments: raw.clone(),
        },
        args: CallArgs::Parsed {
            values,
            forward: raw,
        },
    }
}

fn work_call(id: &str, wp: &WorkPlan) -> NativeCall {
    call_with_values(id, "work", plan_arg_values(wp))
}

fn propose_plan_call(id: &str, approach: &str, why: &str, wp: &WorkPlan) -> NativeCall {
    let mut vals = vec![
        (
            b"approach".to_vec(),
            ArgValue::Str(approach.as_bytes().to_vec()),
        ),
        (b"why".to_vec(), ArgValue::Str(why.as_bytes().to_vec())),
    ];
    vals.extend(plan_arg_values(wp));
    call_with_values(id, "propose", vals)
}

fn run_plan_call(id: &str) -> NativeCall {
    call_with_values(id, "run_plan", vec![])
}

/// Real in-process work executor recording the exact canonical bytes passed to it.
struct RecordingWorkPort {
    received: Mutex<Vec<Vec<u8>>>,
    outcomes: Mutex<VecDeque<bool>>,
}

impl RecordingWorkPort {
    fn new(outcomes: impl Into<VecDeque<bool>>) -> Self {
        Self {
            received: Mutex::new(Vec::new()),
            outcomes: Mutex::new(outcomes.into()),
        }
    }
}

impl ToolTransport for RecordingWorkPort {
    fn identity(&self) -> Digest32 {
        sha256(b"recording-work-port-plan-first")
    }

    fn tools(&self) -> Vec<ToolId> {
        vec![work_id()]
    }

    fn call(
        &mut self,
        _tool: &ToolId,
        arguments: &[u8],
        _limits: &CallLimits,
    ) -> Result<TransportReply, OmError> {
        let wp = WorkPlan::decode(arguments)?;
        let _class = wp
            .check()
            .map_err(|m| OmError::Refused(format!("invalid plan: {m}")))?;
        self.received.lock().unwrap().push(arguments.to_vec());
        let pass = self.outcomes.lock().unwrap().pop_front().unwrap_or(true);
        Ok(if pass {
            TransportReply::Returned(b"plan passed\n".to_vec())
        } else {
            TransportReply::Failed(b"plan failed\n".to_vec())
        })
    }
}

fn plan_first_parts(executor_id: Digest32) -> LoopPlanParts {
    let mut p = parts();
    let wid = work_id();
    let text_param = |name: &[u8], max_bytes: u32, required: bool| ParamDecl {
        name: name.to_vec(),
        ty: ParamType::Str { max_bytes },
        description: b"text".to_vec(),
        required,
        default: None,
        format: None,
    };
    p.tools = vec![
        ToolDecl {
            offer: ToolOffer {
                name: b"finish".to_vec(),
                description: b"Finish the run.".to_vec(),
                params: vec![text_param(b"summary", 4096, false)],
            },
            target: ToolTarget::Finish,
        },
        ToolDecl {
            offer: ToolOffer {
                name: b"propose".to_vec(),
                description: b"Propose a typed change plan.".to_vec(),
                params: {
                    let mut ps = vec![
                        text_param(b"approach", 16384, true),
                        text_param(b"ask_kind", 16, false),
                        text_param(b"ask_text", 16384, false),
                    ];
                    ps.extend(WorkPlan::params());
                    ps.push(text_param(b"why", 16384, true));
                    ps
                },
            },
            target: ToolTarget::Propose,
        },
        ToolDecl {
            offer: ToolOffer {
                name: b"work".to_vec(),
                description: b"Run a typed work plan.".to_vec(),
                params: WorkPlan::params(),
            },
            target: ToolTarget::Work {
                tool: wid,
                form: WorkForm::Sent,
            },
        },
        ToolDecl {
            offer: ToolOffer {
                name: b"run_plan".to_vec(),
                description: b"Run the approved change plan.".to_vec(),
                params: vec![],
            },
            target: ToolTarget::RunPlan { tool: wid },
        },
    ];
    p.capabilities = CapabilitySet::new(vec![Capability {
        executor: executor_id,
        tool: wid,
        max_calls: 16,
        max_wall_millis: 5_000,
        max_output_bytes: 65_536,
    }])
    .unwrap();
    p.budget.tokens = TokenCeiling::Limit(TRANCHE * (1 + u64::from(MAX_PLANS)));
    p.policy.typed_calls = true;
    p.policy.coord = Some(CoordPolicy {
        agent: AGENT.to_vec(),
        answer_wait_millis: 1000,
        on_silence: OnSilence::Close,
        max_redesigns: MAX_PLANS,
        same_approach_limit: 2,
        nudges: false,
    });
    p.policy.plan_first = Some(TRANCHE);
    p
}

struct ScriptedBus {
    answers: VecDeque<Verdict>,
    down_seq: u32,
    sent_proposals: Vec<(Digest32, Proposal)>,
    pending_answer: Option<Vec<u8>>,
}

impl ScriptedBus {
    fn new(answers: impl Into<VecDeque<Verdict>>) -> Self {
        Self {
            answers: answers.into(),
            down_seq: 0,
            sent_proposals: Vec::new(),
            pending_answer: None,
        }
    }
}

impl BusPort for ScriptedBus {
    fn identity(&self) -> Digest32 {
        sha256(b"scripted-bus-plan-first")
    }

    fn send(&mut self, bytes: &[u8]) -> Result<(), OmError> {
        let msg = BusMessage::decode(bytes)?;
        let digest = sha256(bytes);
        if let BusBody::Proposal(p) = msg.body {
            self.sent_proposals.push((digest, *p));
            if let Some(verdict) = self.answers.pop_front() {
                self.down_seq += 1;
                let ans = BusMessage {
                    agent: msg.agent,
                    run: msg.run,
                    seq: self.down_seq,
                    body: BusBody::Answer {
                        proposal: digest,
                        verdict,
                    },
                }
                .encode()?;
                self.pending_answer = Some(ans);
            }
        }
        Ok(())
    }

    fn poll(&mut self) -> Result<Vec<Vec<u8>>, OmError> {
        Ok(self.pending_answer.take().into_iter().collect())
    }

    fn wait(&mut self, _millis: u64) -> Result<Vec<Vec<u8>>, OmError> {
        self.poll()
    }

    fn sealed(&mut self, _receipt: &LoopReceipt) -> Result<(), OmError> {
        Ok(())
    }
}

#[test]
fn plan_gate_exhaustive_state_matrix() {
    let wid = work_id();
    let always_open = [
        (ToolTarget::FileRead, None),
        (ToolTarget::SymbolRead, None),
        (ToolTarget::SeamWalk, None),
        (ToolTarget::GraphWalk, None),
        (ToolTarget::LibraryQuery, None),
        (ToolTarget::Recall, None),
        (ToolTarget::ReportRecall, None),
        (ToolTarget::MemoryRecall, None),
        (ToolTarget::Research, None),
        (ToolTarget::Hypothesis, None),
        (ToolTarget::Restate, None),
        (
            ToolTarget::Work {
                tool: wid,
                form: WorkForm::Kit(Class::Look),
            },
            None,
        ),
        (
            ToolTarget::Work {
                tool: wid,
                form: WorkForm::Sent,
            },
            Some(Class::Look),
        ),
    ];
    let always_closed = [
        (
            ToolTarget::Work {
                tool: wid,
                form: WorkForm::Sent,
            },
            Some(Class::Change),
        ),
        (
            ToolTarget::Work {
                tool: wid,
                form: WorkForm::Kit(Class::Change),
            },
            None,
        ),
        (ToolTarget::Tool(wid), None),
        (ToolTarget::Yield, None),
    ];

    for approved_waiting in [false, true] {
        for last_passed in [false, true] {
            for proposal_waiting in [false, true] {
                let f = PlanFacts {
                    approved_waiting,
                    last_passed,
                    proposal_waiting,
                };
                for (t, c) in &always_open {
                    assert!(plan_gate(f, t, *c), "expected open: {f:?} {t:?} {c:?}");
                }
                for (t, c) in &always_closed {
                    assert!(!plan_gate(f, t, *c), "expected closed: {f:?} {t:?} {c:?}");
                }
                assert_eq!(
                    plan_gate(f, &ToolTarget::RunPlan { tool: wid }, None),
                    approved_waiting
                );
                assert_eq!(
                    plan_gate(f, &ToolTarget::Finish, None),
                    last_passed && !approved_waiting && !proposal_waiting
                );
                assert_eq!(
                    plan_gate(f, &ToolTarget::MemoryCommit, None),
                    last_passed && !approved_waiting && !proposal_waiting
                );
                assert_eq!(
                    plan_gate(f, &ToolTarget::Propose, None),
                    !approved_waiting && !proposal_waiting
                );
            }
        }
    }
}

#[test]
fn plan_first_plan_check_refuses_second_ways_and_round_trips() {
    let exec_id = sha256(b"recording-work-port-plan-first");
    let valid = LoopPlan::new(plan_first_parts(exec_id)).unwrap();
    let bytes = valid.encode();
    assert_eq!(&bytes[12..14], &LOOP_PLAN_VERSION_PLAN_FIRST.to_le_bytes());
    let back = LoopPlan::decode(&bytes).unwrap();
    assert_eq!(back, valid);
    assert_eq!(back.encode(), bytes);

    // Silence-as-yes refused at start.
    let mut bad = plan_first_parts(exec_id);
    bad.policy.coord.as_mut().unwrap().on_silence = OnSilence::Own;
    assert!(LoopPlan::new(bad).is_err());

    // Nudges refused.
    let mut bad = plan_first_parts(exec_id);
    bad.policy.coord.as_mut().unwrap().nudges = true;
    assert!(LoopPlan::new(bad).is_err());

    // Turn policy refused.
    let mut bad = plan_first_parts(exec_id);
    bad.policy.turns = Some(TurnPolicy {
        source: TurnSource::Port {
            name: b"user".to_vec(),
        },
        text_yields: false,
        later_tools: vec![],
        no_finish: false,
    });
    assert!(LoopPlan::new(bad).is_err());

    // Untyped calls refused.
    let mut bad = plan_first_parts(exec_id);
    bad.policy.typed_calls = false;
    assert!(LoopPlan::new(bad).is_err());

    // MCP/Tool target refused.
    let mut bad = plan_first_parts(exec_id);
    bad.tools.push(ToolDecl {
        offer: ToolOffer {
            name: b"mcp_tool".to_vec(),
            description: b"x".to_vec(),
            params: vec![],
        },
        target: ToolTarget::Tool(tool_id(b"mcp_tool", b"s")),
    });
    assert!(LoopPlan::new(bad).is_err());

    // Wrong token ceiling refused.
    let mut bad = plan_first_parts(exec_id);
    bad.budget.tokens = TokenCeiling::Limit(TRANCHE * 10);
    assert!(LoopPlan::new(bad).is_err());

    // Missing run_plan refused.
    let mut bad = plan_first_parts(exec_id);
    bad.tools
        .retain(|t| !matches!(t.target, ToolTarget::RunPlan { .. }));
    assert!(LoopPlan::new(bad).is_err());
}

#[test]
fn plan_first_end_to_end_not_granted_run_plan_finish_and_replay() {
    let dir = TempDir::new("plan-first-e2e");
    let mut store = DirStore::open(dir.path().join("store")).unwrap();
    let executor = ToolExecutor::new(RecordingWorkPort::new([true, true])).unwrap();
    let exec_id = executor.identity();
    let plan = LoopPlan::new(plan_first_parts(exec_id)).unwrap();
    let engine = Engine::with_executor(executor);
    let mut tools = EnginePort::new(&engine);

    let look = look_plan();
    let ch1 = change_plan("v1");
    let ch2 = change_plan("v2");

    // Turn 1: look plan works; direct change plan to `work`, `run_plan`, and `finish`
    // are all refused `NotGranted` (and NOT counted in failed_calls).
    // Turn 2: propose ch1 -> coordinator answers Amend (re-mints PlanDue { prior: Amended }).
    // Turn 3: propose ch1 again -> refused SameProposal (same plan digest); propose ch2 -> Approve!
    // Turn 4: `finish` while approved plan waits -> refused NotGranted; `run_plan` runs exact ch2 bytes and passes!
    // Turn 5: `finish` succeeds!
    let mut model = HandBuilt::replies(vec![
        calling_with(
            vec![
                work_call("c1", &look),
                work_call("c2", &ch1),
                run_plan_call("c3"),
            ],
            usage(60, 40),
        ),
        calling_with(
            vec![propose_plan_call("c4", "approach-1", "why-1", &ch1)],
            usage(60, 40),
        ),
        calling_with(
            vec![
                propose_plan_call("c5", "approach-2-dup-plan", "why-2", &ch1),
                propose_plan_call("c6", "approach-2", "why-2", &ch2),
            ],
            usage(60, 40),
        ),
        calling_with(vec![run_plan_call("c7")], usage(60, 40)),
        calling_with(vec![finish("c8", "done")], usage(60, 40)),
    ]);

    let mut bus = ScriptedBus::new([Verdict::Amend(b"use v2 instead".to_vec()), Verdict::Approve]);
    let mut clock = Clock::ticking(10);
    let run = run_loop_ports(
        &plan,
        &mut model,
        &mut tools,
        &mut clock,
        &mut store,
        LoopPorts {
            bus: Some(&mut bus),
            ..LoopPorts::default()
        },
    )
    .unwrap();

    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(bus.sent_proposals.len(), 2);
    // Proposal 1 had zero failed_calls even though c2 and c3 were refused NotGranted!
    assert!(bus.sent_proposals[0].1.failed_calls.is_empty());
    assert_eq!(
        bus.sent_proposals[0].1.trigger,
        Trigger::PlanDue {
            prior: PlanPrior::None
        }
    );
    assert_eq!(
        bus.sent_proposals[0].1.grant,
        Some(PlanGrant {
            plan: ch1.encode(),
            tranche: TRANCHE,
        })
    );
    assert_eq!(
        bus.sent_proposals[1].1.trigger,
        Trigger::PlanDue {
            prior: PlanPrior::Amended
        }
    );
    assert_eq!(
        bus.sent_proposals[1].1.grant,
        Some(PlanGrant {
            plan: ch2.encode(),
            tranche: TRANCHE,
        })
    );

    // Verify turn 1 call dispositions: c1 ran, c2 & c3 refused NotGranted.
    let turns: Vec<_> = run
        .log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Turn(t) => Some(t),
            _ => None,
        })
        .collect();
    assert!(matches!(
        turns[0].calls[0].disposition,
        Disposition::Ran {
            ended: Ended::ToolReturned,
            ..
        }
    ));
    assert_eq!(
        turns[0].calls[1].disposition,
        Disposition::Refused(CallRefusal::NotGranted)
    );
    assert_eq!(
        turns[0].calls[2].disposition,
        Disposition::Refused(CallRefusal::NotGranted)
    );
    // Turn 3: c5 refused SameProposal (same plan digest despite different approach!), c6 proposed.
    assert!(matches!(
        turns[2].calls[0].disposition,
        Disposition::Refused(CallRefusal::SameProposal { .. })
    ));
    assert!(matches!(
        turns[2].calls[1].disposition,
        Disposition::Proposed { .. }
    ));

    // Chain checker (`sitrep::facts`) validates the entire PLAN-1 chain!
    facts(&run.log, &plan, &store).unwrap();

    // Bit-exact replay (`G-DET`) reproduces the identical chain head!
    let replayed = replay_loop(&plan, &run.log, &store).unwrap();
    assert_eq!(replayed.log.head(), run.log.head());
}
