//! Packet HAR-LIVE: plan version 11 and what it changes in a run.
//!
//! Provenance: written in this repository. The replies are a hand-built
//! protocol case (see `agent_kit`); [`FixedTools`] is a hand-built tool port
//! whose answers do not depend on the machine, so a chain head written here
//! is the same on every machine. Every run is a real run of the loop and
//! every replay a real replay.

use super::agent_code::with_code;
use super::agent_held::{stable_parts, turns};
use super::agent_kit::*;
use super::agent_reset::{big, get, resets_of, restate, with_reset, GOAL};
use super::code_kit::tree;
use super::slice_code::BASE;
use om_harness::agent::code::CodePort;
use om_harness::ir::harness::{
    Budget, Capability, Command, Digest32, Ended, RefusalKind, ToolCall,
};
use om_harness::ir::harness_loop::{
    decode_span, CallRefusal, Disposition, EntryKind, InputPoint, LivePolicy, LoopOutcome,
    LoopPlan, LoopPlanParts, Message, ModelFailureKind, ModelReply, ModelRequest, NoticeRole,
    SkipCause, StopReason, SummaryLabel, TurnShape, MIN_MODEL_CALL_MILLIS,
};
use om_harness::DeliverableStore;
use om_harness::{
    run_loop_ports, CallLimits, Dispatched, Execution, LoopPorts, LoopRun, ModelError, ToolPort,
    WorkspacePort,
};

/// A hand-built tool port: every process call exits 0. Call `n` (from 0)
/// returns `outputs[n]`, the last one again when there are no more, so by
/// default every call returns the same bytes.
pub struct FixedTools {
    pub outputs: Vec<&'static [u8]>,
    pub ran: usize,
}

impl FixedTools {
    pub fn same() -> FixedTools {
        FixedTools {
            outputs: vec![b"fixed output\n"],
            ran: 0,
        }
    }
}

impl ToolPort for FixedTools {
    fn resolve_tool(&mut self, _grant: &Capability) -> Result<Digest32, RefusalKind> {
        Err(RefusalKind::ExecutorNotAttached)
    }

    fn resolve_process(&mut self) -> Result<Digest32, RefusalKind> {
        Ok(Digest32([9; 32]))
    }

    fn call_tool(&mut self, _: Digest32, _: &ToolCall, _: &CallLimits) -> Dispatched {
        Dispatched::Failed(om_ir::OmError::Refused("no tool here".to_string()))
    }

    fn call_process(&mut self, _command: &Command, _budget: &Budget) -> Dispatched {
        let output = self.outputs[self.ran.min(self.outputs.len() - 1)].to_vec();
        self.ran += 1;
        Dispatched::Done(Execution {
            ended: Ended::Exited(0),
            output,
        })
    }
}

/// Runs `p` over [`FixedTools`]; a plan with a code policy gets the suite's
/// tree as its workspace and code graph.
pub fn run_fixed(rig: &mut Rig, p: &LoopPlan, model: &mut HandBuilt, clock: &mut Clock) -> LoopRun {
    run_over(rig, p, model, clock, &mut FixedTools::same())
}

fn run_over(
    rig: &mut Rig,
    p: &LoopPlan,
    model: &mut HandBuilt,
    clock: &mut Clock,
    tools: &mut dyn ToolPort,
) -> LoopRun {
    let mut t = tree(&BASE);
    let coded = p.parts().policy.code.is_some();
    let ports = LoopPorts {
        library: None,
        code: if coded { Some(&t.code) } else { None },
        verifier: None,
        memory: None,
        workspace: if p.parts().policy.workspace.is_some() {
            Some(&mut t.files as &mut dyn WorkspacePort)
        } else {
            None
        },
        turns: None,
        bus: None,
        regulator: None,
        journal: None,
    };
    run_loop_ports(p, model, tools, clock, &mut rig.store, ports)
        .unwrap_or_else(|e| panic!("the run aborted: {e}"))
}

fn failure(kind: ModelFailureKind) -> Result<ModelReply, ModelError> {
    Err(ModelError::new(kind, "hand-built failure"))
}

/// The four fixed cases of the parity table: the script and the clock.
fn cases() -> Vec<(&'static str, HandBuilt, Clock)> {
    vec![
        (
            "time-up-with-a-call",
            HandBuilt::replies(vec![
                calling(vec![echo("e1", "one")]),
                reply(
                    "partial",
                    vec![echo("e2", "two")],
                    StopReason::ToolCalls,
                    usage(10, 5),
                ),
            ]),
            Clock::at(&[0, 10, 60_000]),
        ),
        (
            "the-same-call-seven-times",
            HandBuilt::replies(
                (0..7)
                    .map(|i| calling(vec![echo(&format!("e{i}"), "same")]))
                    .chain([finish_reply()])
                    .collect(),
            ),
            Clock::ticking(5),
        ),
        (
            "retries-near-the-wall",
            HandBuilt::new(vec![
                failure(ModelFailureKind::TimedOut),
                failure(ModelFailureKind::ServerError),
                Ok(finish_reply()),
            ]),
            Clock::at(&[0, 58_000, 59_500, 59_600]),
        ),
        (
            "interrupted-then-summary",
            HandBuilt::new(vec![failure(ModelFailureKind::TimedOut), Ok(say("sum"))]),
            Clock::at(&[0, 60_000]),
        ),
    ]
}

/// One plan of versions 1, 9 and 10.
fn plans_before() -> Vec<(u8, LoopPlanParts)> {
    let graph = tree(&BASE).code.graph_digest();
    vec![(1, parts()), (9, stable_parts()), (10, with_code(graph, 4))]
}

/// `r` with this reasoning text beside it, as an endpoint that returns its
/// reasoning gives it.
fn reasoned(mut r: ModelReply, reasoning: &[u8]) -> ModelReply {
    r.reasoning = Some(reasoning.to_vec());
    r
}

const GRACE: u64 = 2_000;

/// The prefix-stable plan of the suite with a live policy: version 11.
fn live_parts() -> LoopPlanParts {
    let mut p = stable_parts();
    p.policy.live = Some(LivePolicy {
        summary_grace_millis: GRACE,
        read_before_end: false,
    });
    p
}

fn assistants(request: &ModelRequest) -> Vec<Option<Vec<u8>>> {
    request
        .messages
        .iter()
        .filter_map(|m| match m {
            Message::Assistant { reasoning, .. } => Some(reasoning.clone()),
            _ => None,
        })
        .collect()
}

fn last_tool_text(request: &ModelRequest) -> String {
    match request.messages.last().unwrap() {
        Message::ToolResult { text, .. } => String::from_utf8(text.clone()).unwrap(),
        other => panic!("the last message is not a tool result: {other:?}"),
    }
}

/// The result above a rider and the rider line, of a tool result that ends
/// in one.
fn split_rider(text: &str) -> (&str, &str) {
    text.split_at(text.rfind("\n[harness notice: ").expect("no rider line"))
}

// ------------------------------------------------------------------ parity

/// The plan bytes and the chain heads of versions 1, 9 and 10, taken on the
/// tree before packet HAR-LIVE (commit 31b185c) with this file's cases and
/// [`FixedTools`]: (version, plan length, plan SHA-256, the head of each of
/// the four cases in the order of [`cases`]).
const BEFORE: [(u8, usize, &str, [&str; 4]); 3] = [
    (
        1,
        794,
        "d1fb5e676ff5aa0460d32701e88750e02ba1d049e639782ea4c6c974218b55e2",
        [
            "7a2c10e825a116a13e77789a668dbe5c77f967b9863e06e75daa7eac93f618bf",
            "d2396a90e7d97996d54260f2298b0bbd6cac5c87819a45414cfdd2a5cb8c673a",
            "0f5ea6e6d86bc61049ed6effa13fd992b01dc555fbf06afd7d6a59228d528e0a",
            "41b32e51472675ecfb51d93add89cd4dbaaf5aea2e1dc8448c76e1297e8e986b",
        ],
    ),
    (
        9,
        809,
        "97f854e14a34362f31fc33b5b895c1aa276ae74615f42af46a76734480f1f46c",
        [
            "38aaee18a48ab67d4cbb43bc434c63791844016d8e9c60a676ebe4dbd62d7327",
            "dabc81baedaf6c103391fd48fc878bda79dc73458eac0ef898adf08f8e536b11",
            "b63afbc9071b3a4cc2e66498ebc12cbfe151299ab0327b9aecf1558c13fecf7a",
            "95f021a95006f76f7645afab20f5017e9f2460363a00dd0152f632782f9c6b94",
        ],
    ),
    (
        10,
        1218,
        "16181e041d5a5aec5943f3a9053e9e00af69d461837da54f89479a676fcc6e05",
        [
            "5e9a2986a43f2d9bfaf67590c8721c009a3e6e17dea1a02ef683b07d9aebec1d",
            "1f6af62a0f327df69f0619003fb781b0f22fc4616233e1155d303ffa3f1d7598",
            "615a2f7bc301668f890291cebab4e0e64074f57ae6bb71304bff81ba3a00bd3d",
            "a0c22ef637f1c5db3aea36402048989a895457ac8e45ab81d7293c007cbde965",
        ],
    ),
];

/// The limits the model port was given and the waits, per case, before the
/// packet: the same for the three versions.
fn walls_before() -> [(Vec<u64>, Vec<u64>, LoopOutcome); 4] {
    [
        (vec![5000, 5000], vec![], LoopOutcome::TimeBudget),
        (vec![5000; 8], vec![], LoopOutcome::Finished),
        (vec![5000, 2000, 500], vec![100, 200], LoopOutcome::Finished),
        (vec![5000, 5000], vec![100], LoopOutcome::TimeBudget),
    ]
}

/// Plans of versions 1, 9 and 10 have the bytes they had before the packet,
/// and a run under each has the chain it had: the same head, the same
/// limits given to the model port, the same waits. That holds when the
/// model port returns reasoning text with every reply too: a plan with no
/// live policy keeps none of it. (Versions 2 to 8 are pinned by their own
/// packets' tests in this suite, which this packet leaves as they were.)
#[test]
fn plans_1_to_10_keep_their_bytes_and_their_runs() {
    let want = walls_before();
    for ((version, p), (v, len, sum, heads)) in plans_before().into_iter().zip(BEFORE) {
        assert_eq!(version, v);
        let pl = plan(p);
        let bytes = pl.encode();
        assert_eq!(&bytes[12..14], &[version, 0]);
        assert_eq!(bytes.len(), len, "version {version}");
        assert_eq!(
            om_harness::sha256(&bytes).to_string(),
            sum,
            "version {version}"
        );
        assert_eq!(LoopPlan::decode(&bytes).unwrap(), pl);
        for with_reasoning in [false, true] {
            for (k, (name, mut model, mut clock)) in cases().into_iter().enumerate() {
                if with_reasoning {
                    for r in model.script.iter_mut().flatten() {
                        r.reasoning = Some(b"thought".to_vec());
                    }
                }
                let mut rig = Rig::new(&format!("live-parity-{version}-{name}-{with_reasoning}"));
                let run = run_fixed(&mut rig, &pl, &mut model, &mut clock);
                let what = format!("version {version}, {name}, reasoning {with_reasoning}");
                assert_eq!(run.log.head().to_string(), heads[k], "{what}");
                assert_eq!(model.walls, want[k].0, "{what}");
                assert_eq!(clock.pauses, want[k].1, "{what}");
                assert_eq!(run.outcome, want[k].2, "{what}");
                assert!(model
                    .requests
                    .iter()
                    .all(|r| assistants(r).iter().all(Option::is_none)));
                replays(&mut rig, &pl, &run);
            }
        }
    }
}

/// A live policy makes the plan version 11 whatever else it holds, and the
/// plan is the version 9 or 10 plan with the policy added.
#[test]
fn a_live_policy_makes_the_plan_version_11() {
    let graph = tree(&BASE).code.graph_digest();
    for mut p in [stable_parts(), with_code(graph, 4)] {
        let before = plan(p.clone()).encode();
        p.policy.live = Some(LivePolicy {
            summary_grace_millis: GRACE,
            read_before_end: false,
        });
        let pl = plan(p.clone());
        let bytes = pl.encode();
        assert_eq!(&bytes[12..14], &[11, 0]);
        assert_ne!(bytes, before);
        assert_eq!(LoopPlan::decode(&bytes).unwrap(), pl);
        p.policy.live = None;
        assert_eq!(plan(p).encode(), before);
    }
    // The live policy needs the prefix-stable policy.
    let mut p = parts();
    p.policy.live = Some(LivePolicy {
        summary_grace_millis: GRACE,
        read_before_end: false,
    });
    let why = LoopPlan::new(p).unwrap_err().to_string();
    assert!(why.contains("prefix"), "{why}");
}

// --------------------------------------------------------- F-L1: reasoning

/// The reasoning text a reply carried is on that reply's assistant message
/// in every later request, byte for byte, and on no other message: a reply
/// without one gets none, and an empty one stays an empty one. The requests
/// only grow at their end, and replay rebuilds every one of them (each
/// turn's record holds its request's digest).
#[test]
fn f_l1_reasoning_is_sent_back_verbatim_on_its_message_in_every_later_request() {
    let first = b"  step 1: read\n\"quoted\" \xc3\xa9 \\ end  ".to_vec();
    let script = || {
        HandBuilt::replies(vec![
            reasoned(calling(vec![echo("e1", "one")]), &first),
            calling(vec![echo("e2", "two")]),
            reasoned(calling(vec![echo("e3", "three")]), b""),
            reasoned(calling(vec![finish("f1", "done")]), b"last"),
        ])
    };
    let pl = plan(live_parts());
    let mut model = script();
    let mut rig = Rig::new("live-reasoning");
    let run = run_fixed(&mut rig, &pl, &mut model, &mut Clock::ticking(5));
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    assert_eq!(assistants(&model.requests[0]), vec![]);
    assert_eq!(assistants(&model.requests[1]), vec![Some(first.clone())]);
    assert_eq!(
        assistants(&model.requests[2]),
        vec![Some(first.clone()), None]
    );
    assert_eq!(
        assistants(&model.requests[3]),
        vec![Some(first.clone()), None, Some(Vec::new())]
    );
    for pair in model.requests.windows(2) {
        assert_eq!(pair[1].messages[..pair[0].messages.len()], pair[0].messages);
    }
    // Each turn's record names the request that was sent, and the stored
    // reply is the reply with its reasoning.
    let t = turns(&run);
    for (turn, sent) in t.iter().zip(&model.requests) {
        assert_eq!(turn.request, om_harness::sha256(&sent.encode().unwrap()));
    }
    let stored = rig
        .store
        .get(&t[0].reply.as_ref().unwrap().digest)
        .unwrap()
        .unwrap();
    assert_eq!(
        ModelReply::decode(&stored).unwrap().reasoning,
        Some(first.clone())
    );
    let stored = rig
        .store
        .get(&t[1].reply.as_ref().unwrap().digest)
        .unwrap()
        .unwrap();
    assert_eq!(ModelReply::decode(&stored).unwrap().reasoning, None);
    replays(&mut rig, &pl, &run);
    misses_every_file(&rig, &pl, &run);

    // The same replies under the plan of before: nothing of it is kept or
    // sent, and the chain is the chain of the replies without it.
    let old = plan(stable_parts());
    let mut model = script();
    let mut rig = Rig::new("live-reasoning-old");
    let with = run_fixed(&mut rig, &old, &mut model, &mut Clock::ticking(5));
    assert!(model
        .requests
        .iter()
        .all(|r| assistants(r).iter().all(Option::is_none)));
    let mut bare = script();
    for r in bare.script.iter_mut().flatten() {
        r.reasoning = None;
    }
    let mut rig = Rig::new("live-reasoning-bare");
    let without = run_fixed(&mut rig, &old, &mut bare, &mut Clock::ticking(5));
    assert_eq!(with.log.head(), without.log.head());
}

/// A reasoning text that is not UTF-8 could not be sent back as it came, so
/// the reply is a malformed reply: nothing of it is kept, no call of it
/// runs, and the run ends as it does for any malformed reply (which the
/// plan's retry policy does not retry).
#[test]
fn f_l1_reasoning_that_is_not_utf8_is_a_malformed_reply() {
    let pl = plan(live_parts());
    let mut model = HandBuilt::replies(vec![reasoned(
        calling(vec![echo("e1", "one")]),
        b"cut \xc3",
    )]);
    let mut rig = Rig::new("live-reasoning-utf8");
    let mut tools = FixedTools::same();
    let run = run_over(
        &mut rig,
        &pl,
        &mut model,
        &mut Clock::ticking(5),
        &mut tools,
    );
    assert_eq!(
        run.outcome,
        LoopOutcome::ModelFailed(ModelFailureKind::Malformed)
    );
    let t = turns(&run);
    assert_eq!(t.len(), 1);
    assert_eq!(t[0].failures, vec![ModelFailureKind::Malformed]);
    assert!(t[0].reply.is_none());
    assert_eq!(tools.ran, 0, "no call of the refused reply ran");
    assert_eq!(run.faults.len(), 1);
    assert_eq!(
        run.faults[0].text,
        "the reply's reasoning text is not UTF-8, so no later request can send it back (len=5, valid_up_to=4)"
    );
    replays(&mut rig, &pl, &run);

    // The same reply under the plan of before is taken: the text is not
    // kept, so there is nothing to send back.
    let old = plan(stable_parts());
    let mut model = HandBuilt::replies(vec![
        reasoned(calling(vec![echo("e1", "one")]), b"cut \xc3"),
        finish_reply(),
    ]);
    let mut rig = Rig::new("live-reasoning-utf8-old");
    let run = run_fixed(&mut rig, &old, &mut model, &mut Clock::ticking(5));
    assert_eq!(run.outcome, LoopOutcome::Finished);
}

/// A reset drops the reasoning with the history it is part of: the request
/// after the reset holds the system message and the report, the report does
/// not repeat the reasoning, and the dropped span, stored whole, still
/// holds the assistant message with it.
#[test]
fn f_l1_a_reset_drops_the_reasoning_with_the_history() {
    let pl = plan(with_reset(live_parts(), 500, 100, 2));
    assert_eq!(&pl.encode()[12..14], &[11, 0]);
    let secret = b"REASONING-ONLY-TEXT-7f3a";
    let mut model = HandBuilt::replies(vec![
        reasoned(big(vec![echo("e1", "one")]), secret),
        calling(vec![restate("r1", GOAL, "", "")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let mut rig = Rig::new("live-reasoning-reset");
    let run = run_fixed(&mut rig, &pl, &mut model, &mut Clock::ticking(5));
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    let resets = resets_of(&run);
    assert_eq!(resets.len(), 1);
    let report = get(&rig, &resets[0].text);
    let sent = &model.requests[1];
    assert_eq!(
        sent.messages,
        vec![
            Message::System(b"You are a worker.".to_vec()),
            Message::Notice {
                role: NoticeRole::Reset(1),
                text: report.clone(),
            },
        ]
    );
    let holds = |hay: &[u8]| hay.windows(secret.len()).any(|w| w == secret);
    assert!(!holds(&report));
    assert!(!holds(&get(&rig, &resets[0].facts)));
    for later in &model.requests[1..] {
        assert!(!holds(&later.encode().unwrap()));
    }
    let dropped = decode_span(&get(&rig, &resets[0].dropped)).unwrap();
    assert!(
        matches!(&dropped[1], Message::Assistant { reasoning: Some(r), .. } if r == secret),
        "{:?}",
        dropped[1]
    );
    replays(&mut rig, &pl, &run);
}

// ------------------------------------------------ F-L2: the summary request

/// The summary request after the wall offers the tools every other request
/// offered, and its messages are the earlier request's with messages added
/// at the end, the last of them the tool result with the time-up notice
/// riding in it. A call the summary reply makes is not run: it is recorded
/// as skipped because time is up, and the summary is the text beside it.
#[test]
fn f_l2_the_summary_request_keeps_the_tools_and_runs_no_call_of_its_reply() {
    let (_, mut model, mut clock) = cases().remove(0);
    let pl = plan(live_parts());
    let mut rig = Rig::new("live-summary");
    let mut tools = FixedTools::same();
    let run = run_over(&mut rig, &pl, &mut model, &mut clock, &mut tools);
    assert_eq!(run.outcome, LoopOutcome::TimeBudget);
    let (first, summary) = (&model.requests[0], &model.requests[1]);
    assert!(!first.tools.is_empty());
    assert_eq!(summary.tools, first.tools);
    assert_eq!(summary.messages.len(), first.messages.len() + 2);
    assert_eq!(summary.messages[..first.messages.len()], first.messages);
    assert_eq!(summary.sampling.max_output_tokens, 64);
    let text = last_tool_text(summary);
    let (result, rider) = split_rider(&text);
    assert_eq!(
        rider,
        format!(
            "\n[harness notice: time_up; after the {} bytes of this tool result above; text=\"Time is up. Summarise.\"]",
            result.len()
        )
    );
    let t = turns(&run);
    assert_eq!(t[1].shape, TurnShape::Summary);
    assert_eq!(t[1].lead_notice, Some(NoticeRole::TimeUp));
    assert_eq!(t[1].calls.len(), 1);
    assert_eq!(
        t[1].calls[0].disposition,
        Disposition::Refused(CallRefusal::Skipped(SkipCause::TimeUp))
    );
    assert_eq!(t[1].calls[0].id, om_harness::sha256(b"e2"));
    assert_eq!(tools.ran, 1, "only the call of the first turn ran");
    assert_eq!(run.tool_calls, 1);
    assert_eq!(
        run.summary,
        Some((SummaryLabel::TimeSummary, b"partial".to_vec()))
    );
    replays(&mut rig, &pl, &run);
    misses_every_file(&rig, &pl, &run);

    // The plan of before sends the summary request with no tools.
    let (_, mut model, mut clock) = cases().remove(0);
    let old = plan(stable_parts());
    let mut rig = Rig::new("live-summary-old");
    run_fixed(&mut rig, &old, &mut model, &mut clock);
    assert!(model.requests[1].tools.is_empty());
}

/// A summary reply that is calls and no text gives no time summary: the
/// close holds the last text an earlier reply had, under its own label, and
/// nothing when there was none. With no unsent tool result the time-up
/// notice is a user message.
#[test]
fn f_l2_a_summary_reply_with_no_text_is_no_summary() {
    let pl = plan(live_parts());
    for (said, want) in [
        ("", None),
        (
            "working on it",
            Some((SummaryLabel::PartialLastText, b"working on it".to_vec())),
        ),
    ] {
        let mut model = HandBuilt::replies(vec![
            reply(
                said,
                vec![echo("e1", "one")],
                StopReason::ToolCalls,
                usage(10, 5),
            ),
            calling(vec![echo("e2", "two")]),
        ]);
        let mut rig = Rig::new(&format!("live-summary-empty-{}", said.len()));
        let mut tools = FixedTools::same();
        let run = run_over(
            &mut rig,
            &pl,
            &mut model,
            &mut Clock::at(&[0, 10, 60_000]),
            &mut tools,
        );
        assert_eq!(run.outcome, LoopOutcome::TimeBudget);
        assert_eq!(run.summary, want);
        assert_eq!(tools.ran, 1);
        replays(&mut rig, &pl, &run);
    }

    let (_, mut model, mut clock) = cases().remove(3);
    let mut rig = Rig::new("live-summary-user");
    let run = run_fixed(&mut rig, &pl, &mut model, &mut clock);
    let (first, summary) = (&model.requests[0], &model.requests[1]);
    assert_eq!(summary.tools, first.tools);
    assert_eq!(summary.messages[..first.messages.len()], first.messages);
    assert_eq!(
        summary.messages[first.messages.len()..],
        [Message::Notice {
            role: NoticeRole::TimeUp,
            text: b"Time is up. Summarise.".to_vec(),
        }]
    );
    assert_eq!(
        run.summary,
        Some((SummaryLabel::TimeSummary, b"sum".to_vec()))
    );
}

// ------------------------------------------------------- F-L3: the wall

fn inputs(run: &LoopRun) -> Vec<(InputPoint, u64)> {
    run.log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Input {
                point,
                elapsed_millis,
                ..
            } => Some((*point, *elapsed_millis)),
            _ => None,
        })
        .collect()
}

/// Every model call is given the model-call limit or the time left to the
/// wall, whichever is less, and never less than the floor; the wait before
/// a retry is no longer than the time left when it starts. The clock is the
/// test's, and the limits are the ones the model port was handed.
#[test]
fn f_l3_each_model_call_is_limited_by_the_time_left_to_the_wall() {
    let pl = plan(live_parts());
    let mut model = HandBuilt::new(vec![
        failure(ModelFailureKind::TimedOut),
        failure(ModelFailureKind::ServerError),
        Ok(finish_reply()),
    ]);
    // Readings: turn start, before wait 1, after wait 1, before wait 2,
    // after wait 2.
    let mut clock = Clock::at(&[0, 58_000, 58_100, 59_950, 59_990]);
    let mut rig = Rig::new("live-wall");
    let run = run_fixed(&mut rig, &pl, &mut model, &mut clock);
    assert_eq!(run.outcome, LoopOutcome::Finished);
    // 60 000 left: the model-call limit. 1 900 left: 1 900. 10 left: the
    // floor of 1 000.
    assert_eq!(model.walls, vec![5_000, 1_900, MIN_MODEL_CALL_MILLIS]);
    // The waits of the policy are 100 and 200; 50 was left before the second.
    assert_eq!(clock.pauses, vec![100, 50]);
    assert_eq!(
        inputs(&run),
        vec![
            (InputPoint::TurnStart, 0),
            (InputPoint::BeforeWait(1), 58_000),
            (InputPoint::AfterWait(1), 58_100),
            (InputPoint::BeforeWait(2), 59_950),
            (InputPoint::AfterWait(2), 59_990),
            (InputPoint::BeforeCall(0), 59_990),
        ]
    );
    replays(&mut rig, &pl, &run);
}

/// A wall or a cancel read before a retry wait ends the call without the
/// wait; after the wall the summary call is given the model-call limit or
/// the plan's grace, whichever is less.
#[test]
fn f_l3_a_spent_wall_stops_the_retries_and_the_summary_call_gets_the_grace() {
    for (grace, summary_limit) in [(GRACE, GRACE), (9_000, 5_000), (5_000, 5_000)] {
        let mut p = live_parts();
        p.policy.live = Some(LivePolicy {
            summary_grace_millis: grace,
            read_before_end: false,
        });
        let pl = plan(p);
        let (_, mut model, mut clock) = cases().remove(3);
        let mut rig = Rig::new(&format!("live-wall-spent-{grace}"));
        let run = run_fixed(&mut rig, &pl, &mut model, &mut clock);
        assert_eq!(run.outcome, LoopOutcome::TimeBudget);
        assert_eq!(model.walls, vec![5_000, summary_limit], "grace {grace}");
        assert_eq!(clock.pauses, Vec::<u64>::new(), "no wait after the wall");
        assert_eq!(
            inputs(&run)[..2],
            [
                (InputPoint::TurnStart, 0),
                (InputPoint::BeforeWait(1), 60_000)
            ]
        );
        replays(&mut rig, &pl, &run);
    }

    // A cancel read before the wait: no wait, no further call.
    let pl = plan(live_parts());
    let mut model = HandBuilt::new(vec![failure(ModelFailureKind::TimedOut)]);
    let mut clock = Clock::ticking(5);
    clock.cancel_from_read = Some(2);
    let mut rig = Rig::new("live-wall-cancel");
    let run = run_fixed(&mut rig, &pl, &mut model, &mut clock);
    assert_eq!(run.outcome, LoopOutcome::Cancelled);
    assert_eq!(model.walls, vec![5_000]);
    assert_eq!(clock.pauses, Vec::<u64>::new());
    replays(&mut rig, &pl, &run);
}

/// A grace outside its range is refused when the plan is made.
#[test]
fn f_l3_a_grace_outside_its_range_is_refused() {
    for grace in [0, MIN_MODEL_CALL_MILLIS - 1, 86_400_001] {
        let mut p = live_parts();
        p.policy.live = Some(LivePolicy {
            summary_grace_millis: grace,
            read_before_end: false,
        });
        let why = LoopPlan::new(p).unwrap_err().to_string();
        assert!(
            why.contains(
                "the summary grace of a live policy is outside 1_000 ..= 86_400_000 milliseconds"
            ),
            "{grace}: {why}"
        );
    }
    for grace in [MIN_MODEL_CALL_MILLIS, 86_400_000] {
        let mut p = live_parts();
        p.policy.live = Some(LivePolicy {
            summary_grace_millis: grace,
            read_before_end: false,
        });
        assert!(LoopPlan::new(p).is_ok(), "{grace}");
    }
}

// ------------------------------------------------- F-L7: the repeat notice

fn tails(run: &LoopRun) -> Vec<Option<NoticeRole>> {
    turns(run).iter().map(|t| t.tail_notice).collect()
}

fn fact(result: &str, made: u32, same: u32) -> String {
    format!(
        "\n[harness notice: repeat_warning; after the {} bytes of this tool result above; text=\"Notice: the call \\\"echo\\\" with the same arguments has been made {made} times in this run; the last {same} of them returned the same result (result_sha256={}).\"]",
        result.len(),
        om_harness::sha256(result.as_bytes())
    )
}

/// The same call seven times with the same result: one notice, at the
/// plan's limit of three, and no other. It states the call, the two counts
/// and the result's digest, and no instruction. Nothing is refused, no
/// idle turn is counted, every call runs and the run ends as the model
/// ends it.
#[test]
fn f_l7_a_repeated_call_gets_one_notice_of_fact_and_nothing_is_refused() {
    let (_, mut model, mut clock) = cases().remove(1);
    let pl = plan(live_parts());
    let mut rig = Rig::new("live-repeat");
    let mut tools = FixedTools::same();
    let run = run_over(&mut rig, &pl, &mut model, &mut clock, &mut tools);
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(tools.ran, 7);
    let mut want = vec![None; 8];
    want[2] = Some(NoticeRole::RepeatWarning);
    assert_eq!(tails(&run), want);
    let t = turns(&run);
    assert!(t.iter().all(|turn| turn.idle_turns == 0));
    assert!(t[..7]
        .iter()
        .all(|turn| matches!(turn.calls[0].disposition, Disposition::Ran { .. })));
    let text = last_tool_text(&model.requests[3]);
    let (result, rider) = split_rider(&text);
    assert_eq!(rider, fact(result, 3, 3));
    let lower = rider.to_lowercase();
    for word in [
        "try",
        "should",
        "must",
        "stop",
        "instead",
        "finish",
        "different",
    ] {
        assert!(
            !lower.contains(word),
            "the notice instructs: {word}: {rider}"
        );
    }
    // The plan's own repeat text is not used, and later results carry no
    // rider.
    assert!(!text.contains("You repeated yourself."));
    for later in &model.requests[4..] {
        assert_eq!(last_tool_text(later), result);
    }
    replays(&mut rig, &pl, &run);
    misses_every_file(&rig, &pl, &run);

    // The plan of before warns with the plan's text, and again at the sixth.
    let (_, mut model, mut clock) = cases().remove(1);
    let old = plan(stable_parts());
    let mut rig = Rig::new("live-repeat-old");
    let run = run_fixed(&mut rig, &old, &mut model, &mut clock);
    let mut want = vec![None; 8];
    want[2] = Some(NoticeRole::RepeatWarning);
    want[5] = Some(NoticeRole::RepeatWarning);
    assert_eq!(tails(&run), want);
    assert!(last_tool_text(&model.requests[3]).contains("You repeated yourself."));
}

/// Each distinct call gets its own notice, once: A three times, B three
/// times, A three more. The count of same results follows the results: a
/// call whose result changes earns its notice when three in a row agree,
/// and the notice then states every time the call was made.
#[test]
fn f_l7_the_notice_is_once_for_each_distinct_call_and_counts_what_happened() {
    let pl = plan(live_parts());
    let a = |i: usize| calling(vec![echo(&format!("a{i}"), "alpha")]);
    let b = |i: usize| calling(vec![echo(&format!("b{i}"), "beta")]);
    let mut model = HandBuilt::replies(
        (0..3)
            .map(a)
            .chain((0..3).map(b))
            .chain((3..6).map(a))
            .chain([finish_reply()])
            .collect(),
    );
    let mut rig = Rig::new("live-repeat-distinct");
    let run = run_fixed(&mut rig, &pl, &mut model, &mut Clock::ticking(5));
    assert_eq!(run.outcome, LoopOutcome::Finished);
    let mut want = vec![None; 10];
    want[2] = Some(NoticeRole::RepeatWarning);
    want[5] = Some(NoticeRole::RepeatWarning);
    assert_eq!(tails(&run), want);
    let text = last_tool_text(&model.requests[6]);
    let (result, rider) = split_rider(&text);
    assert_eq!(rider, fact(result, 3, 3));
    replays(&mut rig, &pl, &run);

    // Results a, a, b, b, b: the third in a row is the fifth call.
    let mut model = HandBuilt::replies((0..5).map(a).chain([finish_reply()]).collect());
    let mut tools = FixedTools {
        outputs: vec![b"a\n", b"a\n", b"b\n"],
        ran: 0,
    };
    let mut rig = Rig::new("live-repeat-changing");
    let run = run_over(
        &mut rig,
        &pl,
        &mut model,
        &mut Clock::ticking(5),
        &mut tools,
    );
    let mut want = vec![None; 6];
    want[4] = Some(NoticeRole::RepeatWarning);
    assert_eq!(tails(&run), want);
    let text = last_tool_text(&model.requests[5]);
    let (result, rider) = split_rider(&text);
    assert_eq!(rider, fact(result, 5, 3));
    replays(&mut rig, &pl, &run);
}

/// The floor never raises a model call's limit above the plan's own: with a
/// model-call limit under the floor, every call gets the plan's limit,
/// however little time is left to the wall.
#[test]
fn f_l3_the_floor_does_not_raise_a_call_above_the_plans_limit() {
    let mut parts = live_parts();
    parts.budget.model_call_wall_millis = 400;
    assert!(parts.budget.model_call_wall_millis < MIN_MODEL_CALL_MILLIS);
    let pl = plan(parts);
    let mut model = HandBuilt::new(vec![
        failure(ModelFailureKind::TimedOut),
        failure(ModelFailureKind::ServerError),
        Ok(finish_reply()),
    ]);
    let mut clock = Clock::at(&[0, 58_000, 58_100, 59_950, 59_990]);
    let mut rig = Rig::new("live-wall-low-limit");
    let run = run_fixed(&mut rig, &pl, &mut model, &mut clock);
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(model.walls, vec![400, 400, 400]);
    replays(&mut rig, &pl, &run);
}

/// Two distinct calls reach the limit in one reply: the turn carries one
/// notice, for the first, and the second is not marked as noticed, so its
/// notice comes with its next repeat.
#[test]
fn f_l7_a_second_call_at_its_limit_in_the_same_turn_is_noticed_later() {
    let pl = plan(live_parts());
    let a = |i: usize| echo(&format!("a{i}"), "alpha");
    let b = |i: usize| echo(&format!("b{i}"), "beta");
    let mut model = HandBuilt::replies(vec![
        calling(vec![a(0), a(1), a(2), b(0), b(1), b(2)]),
        calling(vec![b(3)]),
        finish_reply(),
    ]);
    let mut rig = Rig::new("live-repeat-same-turn");
    let run = run_fixed(&mut rig, &pl, &mut model, &mut Clock::ticking(5));
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(
        tails(&run),
        vec![
            Some(NoticeRole::RepeatWarning),
            Some(NoticeRole::RepeatWarning),
            None
        ]
    );
    let text = last_tool_text(&model.requests[2]);
    let (result, rider) = split_rider(&text);
    assert_eq!(rider, fact(result, 4, 4));
    replays(&mut rig, &pl, &run);
}

/// A hand-built tool port whose every process call ends timed out.
struct CutTools;

impl ToolPort for CutTools {
    fn resolve_tool(&mut self, _grant: &Capability) -> Result<Digest32, RefusalKind> {
        Err(RefusalKind::ExecutorNotAttached)
    }

    fn resolve_process(&mut self) -> Result<Digest32, RefusalKind> {
        Ok(Digest32([9; 32]))
    }

    fn call_tool(&mut self, _: Digest32, _: &ToolCall, _: &CallLimits) -> Dispatched {
        Dispatched::Failed(om_ir::OmError::Refused("no tool here".to_string()))
    }

    fn call_process(&mut self, _command: &Command, _budget: &Budget) -> Dispatched {
        Dispatched::Done(Execution {
            ended: Ended::TimedOut,
            output: Vec::new(),
        })
    }
}

/// Live finding F-L9. A call the run's wall cuts short is shown the run's
/// wall, a plan constant, under a live policy: the time that was left is a
/// clock reading, and a request holding it differs on every run. A call
/// that reaches its own limit is shown that limit, as before; a plan
/// without the policy keeps its old text.
#[test]
fn f_l9_a_call_cut_by_the_wall_is_shown_no_clock_reading() {
    let shown_at = |parts: LoopPlanParts, before_call: u64, name: &str| {
        let pl = plan(parts);
        let mut model =
            HandBuilt::replies(vec![calling(vec![echo("c1", "alpha")]), finish_reply()]);
        let mut rig = Rig::new(name);
        let run = run_over(
            &mut rig,
            &pl,
            &mut model,
            &mut Clock::at(&[0, before_call]),
            &mut CutTools,
        );
        replays(&mut rig, &pl, &run);
        // A time warning may ride after the result; it is not the result.
        let text = model.shown("c1");
        match text.find("\n[harness notice") {
            Some(at) => text[..at].to_string(),
            None => text.to_string(),
        }
    };
    let run_wall = live_parts().budget.wall_millis;
    let cut =
        format!("error: the call was stopped at the run's time limit (run_wall_millis={run_wall})");
    // Two different times left, one text.
    assert_eq!(shown_at(live_parts(), run_wall - 7, "live-cut-a"), cut);
    assert_eq!(shown_at(live_parts(), run_wall - 3, "live-cut-b"), cut);
    // The call's own limit, with the wall far away: the old text.
    let own = shown_at(live_parts(), 1, "live-cut-own");
    assert!(
        own.starts_with("error: the call timed out (wall_millis="),
        "{own}"
    );
    assert_eq!(shown_at(stable_parts(), 1, "live-cut-old-own"), own);
    // A plan without the policy still shows the time that was left.
    assert_eq!(
        shown_at(stable_parts(), run_wall - 7, "live-cut-old"),
        "error: the call timed out (wall_millis=7)"
    );
}
