//! The loop's state machine, driven by hand-built protocol cases (typed
//! replies written in each test; see `agent_kit`), and by real processes for
//! everything a tool does. No test here calls a hand-built reply a model's
//! answer.
//!
//! Provenance: written in this repository (first added in commit 5a99349,
//! 2026-12-13, "Add the agent loop to om-harness with typed loop records in
//! om-ir").

use super::agent_kit::*;
use super::common::sha;
use om_harness::ir::harness::{
    Capability, CapabilitySet, Digest32, Dispatch, Ended, RefusalKind, ToolId,
};
use om_harness::ir::harness_loop::{
    ArgFault, ArgValue, CallRefusal, Disposition, EntryKind, InputPoint, LoopOutcome, Message,
    ModelFailureKind, NoticeRole, NoticeRule, NoticeWhen, OtherKind, SchemaWhy, SkipCause,
    StopReason, SummaryLabel, TokenCeiling, TurnBody, TurnShape,
};
use om_harness::{
    replay_loop, run_loop, Engine, EnginePort, FaultSite, LoopFault, LoopRun, ModelError, ModelPort,
};

fn turns(run: &LoopRun) -> Vec<&TurnBody> {
    run.log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Turn(t) => Some(t),
            _ => None,
        })
        .collect()
}

fn kinds(run: &LoopRun) -> Vec<&'static str> {
    run.log
        .entries()
        .iter()
        .map(|e| match &e.body().kind {
            EntryKind::Open { .. } => "open",
            EntryKind::Input { .. } => "input",
            EntryKind::Intent { .. } => "intent",
            EntryKind::Turn(_) => "turn",
            EntryKind::Archive { .. } => "archive",
            EntryKind::Attempt(_) => "attempt",
            EntryKind::Served { .. } => "served",
            EntryKind::Sealed { .. } => "sealed",
            EntryKind::Governed { .. } => "governed",
            EntryKind::Reset(_) => "reset",
            EntryKind::Handed(_) => "handed",
            EntryKind::UserTurn(_) => "user_turn",
            EntryKind::TextYield(_) => "text_yield",
            EntryKind::Redesign { .. } => "redesign",
            EntryKind::Outbox { .. } => "outbox",
            EntryKind::Inbox { .. } => "inbox",
            EntryKind::Close { .. } => "close",
        })
        .collect()
}

fn intents(run: &LoopRun) -> usize {
    kinds(run).iter().filter(|k| **k == "intent").count()
}

/// Every run ends with exactly one Close, last, and the outcome says so.
fn assert_one_outcome(run: &LoopRun) {
    let k = kinds(run);
    assert_eq!(k.iter().filter(|x| **x == "close").count(), 1, "{k:?}");
    assert_eq!(k.last(), Some(&"close"));
    assert_eq!(k.first(), Some(&"open"));
    assert_eq!(run.log.closed(), Some(run.outcome));
}

// -------------------------------------------------------------- the happy path

#[test]
fn finish_alone_ends_the_run_with_a_claim() {
    // Hand-built protocol case.
    let mut rig = Rig::new("finish");
    let plan = plan(parts());
    let mut model = HandBuilt::replies(vec![calling(vec![finish("c1", "all done")])]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(run.turns, 1);
    assert_eq!(run.tool_calls, 0);
    assert_eq!(
        run.summary,
        Some((SummaryLabel::FinishClaim, b"all done".to_vec()))
    );
    assert_eq!(
        kinds(&run),
        ["open", "input", "input", "turn", "close"],
        "open, turn start reading, before-call reading, receipt, close"
    );
    assert_one_outcome(&run);
    let Disposition::Finished {
        summary,
        pass: None,
    } = &turns(&run)[0].calls[0].disposition
    else {
        panic!("not finished");
    };
    assert_eq!(*summary, sha(b"all done"));
}

#[test]
fn a_process_tool_runs_for_real_and_its_result_is_fed_back() {
    // Hand-built protocol case for the replies; the process is real.
    let mut rig = Rig::new("echo");
    let plan = plan(parts());
    let mut model = HandBuilt::replies(vec![
        calling(vec![echo("c1", "hi")]),
        calling(vec![finish("c2", "ok")]),
    ]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(run.tool_calls, 1);
    assert_eq!(model.shown("c1"), "exit_code=0\nhi\n");
    let t = turns(&run);
    let Disposition::Ran {
        dispatch,
        ended,
        output,
        output_len,
        ..
    } = &t[0].calls[0].disposition
    else {
        panic!("not run: {:?}", t[0].calls[0].disposition);
    };
    assert_eq!(*dispatch, Dispatch::Process);
    assert_eq!(*ended, Ended::Exited(0));
    assert_eq!(*output, sha(b"hi\n"));
    assert_eq!(*output_len, 3);
    // The receipt's argument digest is that of the argument vector: one
    // argument, "hi" (count 1, then length 2 and the bytes).
    let mut argv = Vec::new();
    argv.extend_from_slice(&1u32.to_le_bytes());
    argv.extend_from_slice(&2u32.to_le_bytes());
    argv.extend_from_slice(b"hi");
    assert_eq!(t[0].calls[0].args, sha(&argv));
    assert_eq!(t[0].calls[0].id, sha(b"c1"));
    assert_eq!(t[0].calls[0].name, sha(b"echo"));
    assert_eq!(t[0].calls[0].shown, sha(b"exit_code=0\nhi\n"));
    // The intent was written before the receipt.
    assert_eq!(
        kinds(&run),
        ["open", "input", "input", "intent", "turn", "input", "input", "turn", "close"]
    );
    // The model saw the tool offers and the result under the call's id.
    assert_eq!(model.requests[1].tools.len(), 5);
    assert_one_outcome(&run);
}

#[test]
fn a_tool_with_typed_parameters_gets_one_argument_each_in_declared_order() {
    // Hand-built protocol case for the replies; /bin/echo is real.
    let mut rig = Rig::new("counter");
    let plan = plan(parts());
    let mut model = HandBuilt::replies(vec![
        calling(vec![native(
            "c1",
            "counter",
            &[("n", ArgValue::Int(42)), ("flag", ArgValue::Bool(true))],
        )]),
        finish_reply(),
    ]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(model.shown("c1"), "exit_code=0\ntrue 42\n");
}

// ---------------------------------------------------------------- refusals

fn one_refusal(call: om_harness::ir::harness_loop::NativeCall) -> (HandBuilt, LoopRun, Rig) {
    let mut rig = Rig::new("refusal");
    let plan = plan(parts());
    let mut model = HandBuilt::replies(vec![calling(vec![call]), finish_reply()]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    (model, run, rig)
}

#[test]
fn schema_refusals_name_the_field_and_the_reason() {
    // Hand-built protocol cases: one call each, broken in one way.
    let long = "a".repeat(201);
    let cases: Vec<(
        om_harness::ir::harness_loop::NativeCall,
        &str,
        &str,
        SchemaWhy,
        &str,
    )> = vec![
        (
            native("c1", "echo", &[]),
            "echo",
            "text",
            SchemaWhy::Missing,
            "required and absent",
        ),
        (
            native("c1", "echo", &[("text", ArgValue::Int(3))]),
            "echo",
            "text",
            SchemaWhy::WrongType,
            "of the wrong type",
        ),
        (
            native(
                "c1",
                "echo",
                &[("text", s("x")), ("extra", ArgValue::Bool(true))],
            ),
            "echo",
            "extra",
            SchemaWhy::Unknown,
            "not a declared parameter",
        ),
        (
            native("c1", "echo", &[("text", s(&long))]),
            "echo",
            "text",
            SchemaWhy::TooLong,
            "longer than its limit",
        ),
        (
            native("c1", "counter", &[("n", ArgValue::Int(101))]),
            "counter",
            "n",
            SchemaWhy::OutOfRange,
            "outside its range",
        ),
        (
            native("c1", "counter", &[("n", ArgValue::Null)]),
            "counter",
            "n",
            SchemaWhy::WrongType,
            "of the wrong type",
        ),
        (
            native(
                "c1",
                "counter",
                &[("n", ArgValue::Other(OtherKind::Number))],
            ),
            "counter",
            "n",
            SchemaWhy::WrongType,
            "of the wrong type",
        ),
        (
            {
                let mut c = native("c1", "echo", &[("text", s("x"))]);
                if let om_harness::ir::harness_loop::CallArgs::Parsed { values, .. } = &mut c.args {
                    values[0].1 = ArgValue::Str(vec![0xff, 0xfe]);
                }
                c
            },
            "echo",
            "text",
            SchemaWhy::NotText,
            "not valid UTF-8",
        ),
    ];
    for (call, tool, field, why, words) in cases {
        let (model, run, _rig) = one_refusal(call);
        assert_eq!(
            model.shown("c1"),
            format!(
                "refused: the arguments do not match the declared schema (tool=\"{tool}\", field=\"{field}\", why={words})"
            )
        );
        assert_eq!(
            turns(&run)[0].calls[0].disposition,
            Disposition::Refused(CallRefusal::Schema {
                field: sha(field.as_bytes()),
                why
            })
        );
        assert_eq!(run.tool_calls, 0, "a refused call is not dispatched");
        assert_eq!(intents(&run), 0, "no intent for a refused call");
        assert_eq!(run.outcome, LoopOutcome::Finished);
    }
}

#[test]
fn an_unknown_tool_is_refused() {
    // Hand-built protocol case.
    let (model, run, _rig) = one_refusal(native("c1", "rm_rf", &[]));
    assert_eq!(
        model.shown("c1"),
        "refused: no tool of this name is offered in this run (tool=\"rm_rf\")"
    );
    assert_eq!(
        turns(&run)[0].calls[0].disposition,
        Disposition::Refused(CallRefusal::UnknownTool)
    );
    // The receipt keeps the digest of the raw argument text for a call it
    // could not match to a tool.
    assert_eq!(turns(&run)[0].calls[0].args, sha(b"{}"));
}

#[test]
fn arguments_that_are_not_one_strict_object_are_refused_by_their_fault() {
    // Hand-built protocol cases: the edge reports why it could not read them.
    for (fault, words) in [
        (
            ArgFault::NotJson,
            "refused: tool arguments were not valid (the arguments are not one strict JSON document)",
        ),
        (
            ArgFault::NotObject,
            "refused: tool arguments were not valid (the arguments are JSON but not an object)",
        ),
        (
            ArgFault::DuplicateName,
            "refused: tool arguments were not valid (the arguments name one member twice)",
        ),
    ] {
        let (model, run, _rig) = one_refusal(broken("c1", "echo", "{oops", fault));
        assert_eq!(model.shown("c1"), words);
        assert_eq!(
            turns(&run)[0].calls[0].disposition,
            Disposition::Refused(CallRefusal::ArgsMalformed(fault))
        );
        assert_eq!(turns(&run)[0].calls[0].args, sha(b"{oops"));
    }
}

#[test]
fn finish_beside_another_call_refuses_the_whole_turn_and_runs_nothing() {
    // Hand-built protocol case (C39 b). The sibling is a real process that
    // would create a file; the control below shows the file would appear.
    let mut rig = Rig::new("finish-beside");
    let plan = plan(parts());
    let mut model = HandBuilt::replies(vec![
        calling(vec![
            shell("c1", "touch sibling"),
            finish("c2", "done"),
            echo("c3", "also"),
        ]),
        finish_reply(),
    ]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert!(!rig.marker("sibling"), "a sibling of finish ran");
    assert_eq!(run.tool_calls, 0);
    assert_eq!(intents(&run), 0);
    let t = turns(&run);
    for call in &t[0].calls {
        assert_eq!(
            call.disposition,
            Disposition::Refused(CallRefusal::FinishBesideOthers)
        );
    }
    assert!(model
        .shown("c2")
        .starts_with("not finished: finish was called in the same turn"));
    assert!(model
        .shown("c1")
        .starts_with("not run: this turn held a finish beside other calls"));
    // The refused finish ended nothing: the next turn's finish did.
    assert_eq!(run.turns, 2);
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(
        run.summary,
        Some((SummaryLabel::FinishClaim, Vec::new())),
        "the claim is the second finish's, which had no summary"
    );

    // Control: the same sibling, alone, does create the file.
    let mut rig = Rig::new("finish-beside-control");
    let mut model = HandBuilt::replies(vec![
        calling(vec![shell("c1", "touch sibling")]),
        finish_reply(),
    ]);
    rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert!(rig.marker("sibling"), "the control sibling did not run");
}

#[test]
fn a_truncated_reply_runs_no_call_and_is_reported_as_truncated() {
    // Hand-built protocol case (C23 a): the endpoint says the reply was cut.
    let mut rig = Rig::new("truncated");
    let plan = plan(parts());
    let cut = reply(
        "I will touch",
        vec![shell("c1", "touch cut")],
        StopReason::Length,
        usage(10, 256),
    );
    let mut model = HandBuilt::replies(vec![cut, finish_reply()]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert!(!rig.marker("cut"), "a call of a cut reply ran");
    let t = turns(&run);
    assert_eq!(
        t[0].calls[0].disposition,
        Disposition::Refused(CallRefusal::ReplyTruncated)
    );
    assert_eq!(t[0].reply.unwrap().stop, StopReason::Length);
    assert_eq!(t[0].tail_notice, Some(NoticeRole::Truncated));
    assert_eq!(t[0].idle_turns, 1, "a cut reply is a turn without a call");
    // The next request carries the notice, with the plan's wording.
    let last = model.requests[1].messages.last().unwrap();
    assert_eq!(
        *last,
        Message::Notice {
            role: NoticeRole::Truncated,
            text: b"Your reply was cut off.".to_vec()
        }
    );
    assert!(model
        .shown("c1")
        .starts_with("refused: the reply was cut by the output limit"));
}

// -------------------------------------------------------- budgets and stops

#[test]
fn turns_without_a_call_end_the_run_at_the_idle_limit() {
    // Hand-built protocol case (C42).
    let mut rig = Rig::new("idle");
    let plan = plan(parts());
    let mut model =
        HandBuilt::replies(vec![say("hmm"), say("let me think"), say("still thinking")]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert_eq!(run.outcome, LoopOutcome::IdleLimit);
    assert_eq!(run.turns, 3);
    let t = turns(&run);
    assert_eq!(t[0].tail_notice, Some(NoticeRole::IdleContinue));
    assert_eq!(t[1].tail_notice, Some(NoticeRole::IdleContinue));
    assert_eq!(t[2].tail_notice, None, "the run stops, no notice is added");
    assert_eq!(
        run.summary,
        Some((SummaryLabel::PartialLastText, b"still thinking".to_vec())),
        "the last assistant text is kept, labelled, beside a stop that is no finish"
    );
    assert_one_outcome(&run);
}

#[test]
fn a_call_resets_the_idle_count() {
    let mut rig = Rig::new("idle-reset");
    let plan = plan(parts());
    let mut model = HandBuilt::replies(vec![
        say("a"),
        say("b"),
        calling(vec![echo("c1", "x")]),
        say("c"),
        say("d"),
        finish_reply(),
    ]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(turns(&run)[2].idle_turns, 0);
}

#[test]
fn the_turn_budget_ends_the_run_before_another_model_call() {
    // Hand-built protocol case (C48): exactly two replies exist; a third
    // model call would panic.
    let mut rig = Rig::new("turns");
    let mut p = parts();
    p.budget.max_turns = 2;
    let plan = plan(p);
    let mut model = HandBuilt::replies(vec![
        calling(vec![echo("c1", "one")]),
        calling(vec![echo("c2", "two")]),
    ]);
    let mut clock = Clock::ticking(10);
    let run = rig.run(&plan, &mut model, &mut clock);
    assert_eq!(run.outcome, LoopOutcome::TurnLimit);
    assert_eq!(run.turns, 2);
    assert_eq!(model.requests.len(), 2);
    assert_eq!(
        clock.reads, 4,
        "no reading is taken once the budget is spent"
    );
    assert_one_outcome(&run);
}

#[test]
fn the_token_ceiling_is_a_hard_stop_on_reported_counts_and_skips_the_calls() {
    // Hand-built protocol case (C50 b, C59): 15 reported tokens a call.
    let mut rig = Rig::new("tokens");
    let mut p = parts();
    p.budget.tokens = TokenCeiling::Limit(30);
    let plan = plan(p);
    let mut model = HandBuilt::replies(vec![
        calling_with(vec![echo("c1", "one")], usage(10, 5)),
        calling_with(vec![shell("c2", "touch late")], usage(10, 5)),
    ]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert_eq!(run.outcome, LoopOutcome::TokenCeiling);
    assert_eq!(run.tokens, 30, "the sum of what was reported");
    assert!(
        !rig.marker("late"),
        "a call ran after the ceiling was reached"
    );
    assert_eq!(
        turns(&run)[1].calls[0].disposition,
        Disposition::Refused(CallRefusal::Skipped(SkipCause::TokenCeiling))
    );
    assert_eq!(turns(&run)[1].tokens_total, 30);
    assert_one_outcome(&run);
}

#[test]
fn unlimited_tokens_is_explicit_and_never_stops_the_run() {
    let mut rig = Rig::new("unlimited");
    let mut p = parts();
    p.budget.tokens = TokenCeiling::Unlimited;
    let plan = plan(p);
    let mut model = HandBuilt::replies(vec![
        calling_with(vec![echo("c1", "one")], usage(50_000, 50_000)),
        finish_reply(),
    ]);
    model.window = Some(1_000_000);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(run.tokens, 100_000 + 15);
}

#[test]
fn the_tool_call_budget_refuses_the_surplus_call_and_then_stops_the_run() {
    // Hand-built protocol case.
    let mut rig = Rig::new("calls");
    let mut p = parts();
    p.budget.max_tool_calls = 1;
    let plan = plan(p);
    let mut model = HandBuilt::replies(vec![calling(vec![
        shell("c1", "touch first"),
        shell("c2", "touch second"),
    ])]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert!(rig.marker("first"));
    assert!(!rig.marker("second"), "the surplus call ran");
    assert_eq!(
        turns(&run)[0].calls[1].disposition,
        Disposition::Refused(CallRefusal::CallBudget)
    );
    assert_eq!(run.outcome, LoopOutcome::ToolCallLimit);
    assert_eq!(run.tool_calls, 1);
}

#[test]
fn a_tools_own_call_limit_is_enforced() {
    let mut rig = Rig::new("tool-limit");
    let mut p = parts();
    if let om_harness::ir::harness_loop::ToolTarget::Process(pt) = &mut p.tools[1].target {
        pt.max_calls = 1;
    }
    let plan = plan(p);
    let mut model = HandBuilt::replies(vec![
        calling(vec![echo("c1", "a")]),
        calling(vec![echo("c2", "b")]),
        finish_reply(),
    ]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert_eq!(
        turns(&run)[1].calls[0].disposition,
        Disposition::Refused(CallRefusal::ToolBudget)
    );
    assert!(model.requests.len() == 3);
    assert_eq!(run.tool_calls, 1);
}

#[test]
fn a_deny_listed_argument_is_refused_before_anything_runs() {
    // Hand-built protocol case (C102 a): a byte-substring deny list.
    let mut rig = Rig::new("deny");
    let plan = plan(parts());
    let mut model = HandBuilt::replies(vec![
        calling(vec![native(
            "c1",
            "guarded",
            &[("text", s("is forbidden here"))],
        )]),
        calling(vec![native("c2", "guarded", &[("text", s("fine"))])]),
        finish_reply(),
    ]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    let t = turns(&run);
    assert_eq!(
        t[0].calls[0].disposition,
        Disposition::Refused(CallRefusal::Denied { argument: 0 })
    );
    assert!(matches!(t[1].calls[0].disposition, Disposition::Ran { .. }));
    assert_eq!(run.tool_calls, 1, "only the allowed call was dispatched");
}

#[test]
fn the_wall_budget_gives_one_warning_then_one_bounded_summary_turn() {
    // Hand-built protocol case (C44 b). Readings, in order: turn 1 start 0,
    // its call 0, turn 2 start 750 (250 left, inside the warning), its call
    // 760, turn 3 start 1000 (spent).
    let mut rig = Rig::new("time");
    let mut p = parts();
    p.budget.wall_millis = 1000;
    p.budget.warn_remaining_millis = 300;
    let plan = plan(p);
    let mut model = HandBuilt::replies(vec![
        calling(vec![echo("c1", "a")]),
        calling(vec![echo("c2", "b")]),
        say("here is where I got to"),
    ]);
    let mut clock = Clock::at(&[0, 0, 750, 760, 1000]);
    let run = rig.run(&plan, &mut model, &mut clock);
    assert_eq!(run.outcome, LoopOutcome::TimeBudget);
    let t = turns(&run);
    assert_eq!(t.len(), 3);
    assert_eq!(t[0].lead_notice, None);
    assert_eq!(
        t[1].lead_notice,
        Some(NoticeRole::TimeWarning),
        "one warning"
    );
    assert_eq!(t[2].lead_notice, Some(NoticeRole::TimeUp));
    assert_eq!(t[2].shape, TurnShape::Summary);
    // The summary turn offers no tools and asks for at most the summary tokens.
    assert!(model.requests[2].tools.is_empty());
    assert_eq!(model.requests[2].sampling.max_output_tokens, 64);
    assert_eq!(model.requests[0].sampling.max_output_tokens, 256);
    // A model call may not outlive the run: 5000 ms capped by 250 left.
    assert_eq!(model.walls, [1000, 250, 5000]);
    assert_eq!(
        run.summary,
        Some((
            SummaryLabel::TimeSummary,
            b"here is where I got to".to_vec()
        ))
    );
    assert_one_outcome(&run);
}

#[test]
fn time_that_runs_out_before_a_call_skips_it() {
    // Hand-built protocol case: the reading before the call finds the budget
    // spent, so the call is not made.
    let mut rig = Rig::new("time-skip");
    let mut p = parts();
    p.budget.wall_millis = 1000;
    p.budget.warn_remaining_millis = 100;
    let plan = plan(p);
    let mut model = HandBuilt::replies(vec![
        calling(vec![shell("c1", "touch slow"), shell("c2", "touch slower")]),
        say("summary"),
    ]);
    let mut clock = Clock::at(&[0, 1200, 1300]);
    let run = rig.run(&plan, &mut model, &mut clock);
    assert!(!rig.marker("slow"));
    assert!(!rig.marker("slower"));
    let t = turns(&run);
    for call in &t[0].calls {
        assert_eq!(
            call.disposition,
            Disposition::Refused(CallRefusal::Skipped(SkipCause::TimeUp))
        );
    }
    assert_eq!(run.outcome, LoopOutcome::TimeBudget);
    assert_eq!(intents(&run), 0);
    // One reading before the first call only: the flag is sticky.
    let inputs = run
        .log
        .entries()
        .iter()
        .filter(|e| matches!(e.body().kind, EntryKind::Input { .. }))
        .count();
    assert_eq!(inputs, 3);
}

#[test]
fn a_cancel_read_before_a_call_skips_it_and_ends_the_run() {
    // Hand-built protocol case (C74).
    let mut rig = Rig::new("cancel");
    let plan = plan(parts());
    let mut model = HandBuilt::replies(vec![calling(vec![shell("c1", "touch never")])]);
    let mut clock = Clock::ticking(10);
    clock.cancel_from_read = Some(2);
    let run = rig.run(&plan, &mut model, &mut clock);
    assert!(!rig.marker("never"));
    assert_eq!(
        turns(&run)[0].calls[0].disposition,
        Disposition::Refused(CallRefusal::Skipped(SkipCause::Cancelled))
    );
    assert_eq!(run.outcome, LoopOutcome::Cancelled);
    assert_eq!(model.requests.len(), 1);
    // The reading that carried the cancel is in the chain.
    assert!(run.log.entries().iter().any(|e| matches!(
        e.body().kind,
        EntryKind::Input {
            point: InputPoint::BeforeCall(0),
            cancelled: true,
            ..
        }
    )));
}

#[test]
fn a_cancel_at_the_first_reading_asks_the_model_nothing() {
    let mut rig = Rig::new("cancel-first");
    let plan = plan(parts());
    let mut model = HandBuilt::replies(vec![]);
    let mut clock = Clock::ticking(10);
    clock.cancel_from_read = Some(1);
    let run = rig.run(&plan, &mut model, &mut clock);
    assert_eq!(run.outcome, LoopOutcome::Cancelled);
    assert_eq!(run.turns, 0);
    assert_eq!(kinds(&run), ["open", "input", "close"]);
}

#[test]
fn a_run_does_not_open_without_a_reported_window() {
    // C103 a.
    let rig_dir = Rig::new("nowindow");
    let plan = plan(parts());
    let mut model = HandBuilt::replies(vec![]);
    model.window = None;
    let mut tools = EnginePort::new(&rig_dir.engine);
    let mut store = super::common::store(rig_dir.dir.path(), "other");
    let err = run_loop(
        &plan,
        &mut model,
        &mut tools,
        &mut Clock::ticking(1),
        &mut store,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("harness.loop:") && err.contains("C103 a") && err.contains("window=None"),
        "{err}"
    );
    let mut zero = HandBuilt::replies(vec![]);
    zero.window = Some(0);
    let err = run_loop(
        &plan,
        &mut zero,
        &mut tools,
        &mut Clock::ticking(1),
        &mut store,
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("window=Some(0)"), "{err}");
    let mut anon = HandBuilt::replies(vec![]);
    anon.identity = Digest32::ZERO;
    let err = run_loop(
        &plan,
        &mut anon,
        &mut tools,
        &mut Clock::ticking(1),
        &mut store,
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("all-zero identity"), "{err}");
}

#[test]
fn the_run_stops_before_a_call_that_could_pass_its_share_of_the_window() {
    // Hand-built protocol case (C103 a): window 1000 at 900 permille allows
    // 900; the last call used 800 tokens and the next may add 256.
    let mut rig = Rig::new("window");
    let plan = plan(parts());
    let mut model = HandBuilt::replies(vec![calling_with(vec![echo("c1", "x")], usage(700, 100))]);
    model.window = Some(1000);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert_eq!(run.outcome, LoopOutcome::ContextWindow);
    assert_eq!(run.turns, 1);
    assert_eq!(model.requests.len(), 1);
    assert_one_outcome(&run);
}

// ------------------------------------------------------------------- retries

fn failure(kind: ModelFailureKind) -> Result<om_harness::ir::harness_loop::ModelReply, ModelError> {
    Err(ModelError::new(kind, "hand-built failure"))
}

#[test]
fn retryable_failures_are_retried_with_doubling_waits_and_recorded() {
    // Hand-built protocol case (C54, C71).
    let mut rig = Rig::new("retry");
    let plan = plan(parts());
    let mut model = HandBuilt::new(vec![
        failure(ModelFailureKind::RateLimited),
        failure(ModelFailureKind::ServerError),
        Ok(finish_reply()),
    ]);
    let mut clock = Clock::ticking(10);
    let run = rig.run(&plan, &mut model, &mut clock);
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(clock.pauses, [100, 200]);
    assert_eq!(
        turns(&run)[0].failures,
        [ModelFailureKind::RateLimited, ModelFailureKind::ServerError]
    );
    // A reading follows each wait, and it is in the chain.
    let after_waits: Vec<InputPoint> = run
        .log
        .entries()
        .iter()
        .filter_map(|e| match e.body().kind {
            EntryKind::Input { point, .. } => Some(point),
            _ => None,
        })
        .filter(|p| matches!(p, InputPoint::AfterWait(_)))
        .collect();
    assert_eq!(
        after_waits,
        [InputPoint::AfterWait(1), InputPoint::AfterWait(2)]
    );
    assert_eq!(model.requests.len(), 3);
    // The port's words for each failed try are beside the chain.
    assert_eq!(
        run.faults,
        [1u32, 2].map(|attempt| LoopFault {
            turn: 1,
            site: FaultSite::ModelCall { attempt },
            text: "hand-built failure".to_string(),
        })
    );
}

#[test]
fn the_wait_is_capped_and_attempts_run_out() {
    let mut rig = Rig::new("retry-cap");
    let plan = plan(parts());
    let mut model = HandBuilt::new(vec![
        failure(ModelFailureKind::ServerError),
        failure(ModelFailureKind::Connection),
        failure(ModelFailureKind::TimedOut),
        failure(ModelFailureKind::ServerError),
    ]);
    let mut clock = Clock::ticking(10);
    let run = rig.run(&plan, &mut model, &mut clock);
    assert_eq!(
        clock.pauses,
        [100, 200, 300],
        "4 attempts, doubling, capped at 300"
    );
    assert_eq!(
        run.outcome,
        LoopOutcome::ModelFailed(ModelFailureKind::ServerError)
    );
    assert_eq!(turns(&run)[0].failures.len(), 4);
    assert_eq!(turns(&run)[0].reply, None);
    assert_eq!(run.summary, None);
    assert_one_outcome(&run);
}

#[test]
fn failures_that_are_not_retryable_end_the_run_at_once_with_their_kind() {
    for kind in [
        ModelFailureKind::Unsupported,
        ModelFailureKind::BadRequest,
        ModelFailureKind::Auth,
        ModelFailureKind::ContextLength,
        ModelFailureKind::Malformed,
        ModelFailureKind::Unrenderable,
    ] {
        let mut rig = Rig::new("no-retry");
        let plan = plan(parts());
        let mut model = HandBuilt::new(vec![failure(kind)]);
        let mut clock = Clock::ticking(10);
        let run = rig.run(&plan, &mut model, &mut clock);
        assert_eq!(run.outcome, LoopOutcome::ModelFailed(kind));
        assert!(clock.pauses.is_empty(), "{kind:?} was retried");
        assert_eq!(model.requests.len(), 1);
        assert_eq!(turns(&run)[0].failures, [kind]);
    }
}

#[test]
fn a_reply_that_cannot_be_encoded_is_a_malformed_failure_not_a_pass() {
    // Hand-built protocol case: the truncated flag disagrees with the stop
    // reason, which the encoding refuses.
    let mut rig = Rig::new("bad-reply");
    let plan = plan(parts());
    let mut bad = say("x");
    bad.truncated = true;
    let mut model = HandBuilt::replies(vec![bad]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert_eq!(
        run.outcome,
        LoopOutcome::ModelFailed(ModelFailureKind::Malformed)
    );
    // Why it has no encoding is kept, with the try it was.
    assert_eq!(run.faults.len(), 1);
    assert_eq!(run.faults[0].turn, 1);
    assert_eq!(run.faults[0].site, FaultSite::ModelCall { attempt: 1 });
    assert!(
        run.faults[0]
            .text
            .starts_with("the reply has no encoding: "),
        "{}",
        run.faults[0].text
    );
}

#[test]
fn a_wait_that_finds_the_budget_spent_leaves_the_decision_to_the_next_turn() {
    // Hand-built protocol case: after the wait the reading is past the wall
    // budget, so no retry is made; the next turn start sees it and makes the
    // bounded summary.
    let mut rig = Rig::new("retry-time");
    let mut p = parts();
    p.budget.wall_millis = 1000;
    p.budget.warn_remaining_millis = 100;
    let plan = plan(p);
    let mut model = HandBuilt::new(vec![
        failure(ModelFailureKind::Connection),
        Ok(say("late summary")),
    ]);
    let mut clock = Clock::at(&[0, 2000]);
    let run = rig.run(&plan, &mut model, &mut clock);
    assert_eq!(model.requests.len(), 2, "no retry after the wait");
    assert_eq!(turns(&run)[0].failures, [ModelFailureKind::Connection]);
    assert_eq!(turns(&run)[0].reply, None);
    assert_eq!(run.outcome, LoopOutcome::TimeBudget);
    assert_eq!(
        run.summary,
        Some((SummaryLabel::TimeSummary, b"late summary".to_vec()))
    );
}

// --------------------------------------------------------- tool results

#[test]
fn a_failing_tool_is_fed_back_with_its_exit_code() {
    // Real process; hand-built replies.
    let mut rig = Rig::new("exit3");
    let plan = plan(parts());
    let mut model = HandBuilt::replies(vec![
        calling(vec![shell("c1", "echo oops; exit 3")]),
        finish_reply(),
    ]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert_eq!(model.shown("c1"), "exit_code=3\noops\n");
    assert!(matches!(
        turns(&run)[0].calls[0].disposition,
        Disposition::Ran {
            ended: Ended::Exited(3),
            ..
        }
    ));
    assert_eq!(
        run.outcome,
        LoopOutcome::Finished,
        "a failed tool does not end the run"
    );
}

#[test]
fn a_result_that_is_not_text_is_described_not_repaired() {
    let mut rig = Rig::new("binary");
    let plan = plan(parts());
    let mut model = HandBuilt::replies(vec![
        calling(vec![shell("c1", "printf '\\377\\376'")]),
        finish_reply(),
    ]);
    rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert_eq!(
        model.shown("c1"),
        "exit_code=0\nerror: the result is not valid UTF-8 (len=2, valid_up_to=0)"
    );
}

#[test]
fn a_call_that_outlives_its_wall_budget_is_killed_and_reported_as_timed_out() {
    let mut rig = Rig::new("timeout");
    let mut p = parts();
    if let om_harness::ir::harness_loop::ToolTarget::Process(pt) = &mut p.tools[2].target {
        pt.wall_millis = 150;
    }
    let plan = plan(p);
    // The child would run 60 s; the kill is proved by the run ending in under
    // half of that. The margin is wide on purpose: the bound must not depend on
    // machine load (it failed 4 of 12 under 36 parallel test programs on the M1
    // when it was 4 s against a 5 s child). TimedOut and the message carry the
    // rest of the proof. `exec` puts sleep in the shell's place, so the kill
    // reaches it on every /bin/sh (dash forks otherwise and the sleep would
    // outlive the test: the stated limit in executor.rs, no group kill).
    let mut model = HandBuilt::replies(vec![
        calling(vec![shell("c1", "exec sleep 60")]),
        finish_reply(),
    ]);
    let started = std::time::Instant::now();
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert!(started.elapsed().as_secs() < 30, "the call was not killed");
    assert_eq!(
        model.shown("c1"),
        "error: the call timed out (wall_millis=150)"
    );
    assert!(matches!(
        turns(&run)[0].calls[0].disposition,
        Disposition::Ran {
            ended: Ended::TimedOut,
            ..
        }
    ));
}

#[test]
fn an_answer_past_the_tools_output_bound_is_an_executor_failure() {
    // The tool's own bound is 4096; the process writes 5000.
    let mut rig = Rig::new("bound");
    let plan = plan(parts());
    let mut model = HandBuilt::replies(vec![
        calling(vec![shell("c1", "head -c 5000 /dev/zero | tr '\\0' a")]),
        finish_reply(),
    ]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert!(matches!(
        turns(&run)[0].calls[0].disposition,
        Disposition::ExecutorFailed { .. }
    ));
    assert_eq!(run.tool_calls, 1, "the call was dispatched and counted");
    assert_eq!(run.faults.len(), 1, "{:?}", run.faults);
    assert_eq!(run.faults[0].site, FaultSite::ToolCall { call: 0 });
}

#[test]
fn the_output_bound_is_inclusive_and_a_failed_call_is_named_by_its_place_in_the_reply() {
    // Two calls in one reply against the tool's bound of 4096 bytes: the
    // first writes exactly 4096 and stands, the second writes one more.
    let mut rig = Rig::new("bound-edge");
    let plan = plan(parts());
    let mut model = HandBuilt::replies(vec![
        calling(vec![
            shell("c1", "head -c 4096 /dev/zero | tr '\\0' a"),
            shell("c2", "head -c 4097 /dev/zero | tr '\\0' a"),
        ]),
        finish_reply(),
    ]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    let calls = &turns(&run)[0].calls;
    let Disposition::Ran { output_len, .. } = calls[0].disposition else {
        panic!("a result of exactly the bound was not kept: {:?}", calls[0]);
    };
    assert_eq!(output_len, 4096);
    assert!(matches!(
        calls[1].disposition,
        Disposition::ExecutorFailed { .. }
    ));
    // The fault names the second call of the reply, not the first.
    assert_eq!(run.faults.len(), 1, "{:?}", run.faults);
    assert_eq!(
        (run.faults[0].turn, run.faults[0].site),
        (1, FaultSite::ToolCall { call: 1 })
    );
    assert!(
        run.faults[0]
            .text
            .contains("len=4097, max_output_bytes=4096"),
        "{}",
        run.faults[0].text
    );
    // Replay meets a fault at the same turn and call, with its own words.
    let again = replay_loop(&plan, &run.log, &mut rig.store).unwrap();
    assert_eq!(again.log.head(), run.log.head());
    assert_eq!(again.faults.len(), 1);
    assert_eq!(
        (again.faults[0].turn, again.faults[0].site),
        (1, FaultSite::ToolCall { call: 1 })
    );
}

/// A hand-built protocol case that also takes the run's store away while it
/// answers its `at`-th call: the store's directory is replaced by a file, so
/// the real `DirStore` fails its next write with the real error. It exists to
/// reach the loop's error path after a run has begun.
struct StoreGoes {
    inner: HandBuilt,
    dir: std::path::PathBuf,
    at: usize,
    calls: usize,
}

impl ModelPort for StoreGoes {
    fn identity(&self) -> Digest32 {
        self.inner.identity()
    }

    fn context_window(&self) -> Option<u32> {
        self.inner.context_window()
    }

    fn complete(
        &mut self,
        request: &om_harness::ir::harness_loop::ModelRequest,
        wall_millis: u64,
    ) -> Result<om_harness::ir::harness_loop::ModelReply, ModelError> {
        self.calls += 1;
        if self.calls == self.at {
            std::fs::remove_dir_all(&self.dir).unwrap();
            std::fs::write(&self.dir, b"not a directory").unwrap();
        }
        self.inner.complete(request, wall_millis)
    }
}

#[test]
fn a_run_that_ends_in_an_error_hands_back_the_entries_and_faults_it_had() {
    let mut rig = Rig::new("abort");
    let plan = plan(parts());
    let mut model = StoreGoes {
        inner: HandBuilt::new(vec![
            failure(ModelFailureKind::RateLimited),
            Ok(calling(vec![echo("c1", "one")])),
            failure(ModelFailureKind::ServerError),
            // The store is gone when this reply is to be stored.
            Ok(finish_reply()),
        ]),
        dir: rig.dir.path().join("store-loop"),
        at: 4,
        calls: 0,
    };
    let mut tools = EnginePort::new(&rig.engine);
    let abort = run_loop(
        &plan,
        &mut model,
        &mut tools,
        &mut Clock::ticking(10),
        &mut rig.store,
    )
    .unwrap_err();
    // Put the directory back so the rig can clean up after itself.
    std::fs::remove_file(rig.dir.path().join("store-loop")).unwrap();

    let error = abort.error.to_string();
    assert!(
        error.starts_with("harness.store:") && error.contains("Not a directory"),
        "the error is the store's own: {error}"
    );
    // Turn 1 has its receipt; turn 2 was under way. No `Close` was minted.
    assert_eq!(abort.turns, 1);
    assert_eq!(abort.log.closed(), None);
    let kinds: Vec<&EntryKind> = abort.log.entries().iter().map(|e| &e.body().kind).collect();
    assert!(matches!(kinds[0], EntryKind::Open { .. }));
    assert_eq!(
        kinds
            .iter()
            .filter(|k| matches!(k, EntryKind::Turn(_)))
            .count(),
        1
    );
    // The words of both failed tries are still here, each with its turn.
    assert_eq!(
        abort.faults,
        [1u32, 2].map(|turn| LoopFault {
            turn,
            site: FaultSite::ModelCall { attempt: 1 },
            text: "hand-built failure".to_string(),
        })
    );
    // An unfinished log is not replayed.
    let mut other = super::common::store(rig.dir.path(), "replay");
    let refused = replay_loop(&plan, &abort.log, &mut other)
        .unwrap_err()
        .to_string();
    assert!(refused.contains("harness.loop"), "{refused}");
    // The words a caller prints.
    let shown = abort.to_string();
    assert!(
        shown.ends_with(&format!("(entries={}, turns=1, faults=2)", abort.log.len())),
        "{shown}"
    );
}

#[test]
fn a_long_result_is_shown_clipped_by_head_and_tail_and_stored_whole() {
    let mut rig = Rig::new("clip");
    let mut p = parts();
    p.result_clip_bytes = 256;
    let plan = plan(p);
    let mut model = HandBuilt::replies(vec![
        calling(vec![shell(
            "c1",
            "i=0; while [ $i -lt 100 ]; do echo line-$i; i=$((i+1)); done",
        )]),
        finish_reply(),
    ]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    let shown = model.shown("c1");
    let Disposition::Ran {
        output, output_len, ..
    } = turns(&run)[0].calls[0].disposition
    else {
        panic!("not run");
    };
    assert!(shown.starts_with("exit_code=0\nline-0\n"), "{shown}");
    assert!(shown.ends_with("line-99\n"), "{shown}");
    assert!(
        shown.contains(&format!("full result sha256={output}")),
        "{shown}"
    );
    assert!(shown.len() < 400);
    use om_harness::DeliverableStore;
    let whole = rig.store.get(&output).unwrap().unwrap();
    assert_eq!(whole.len() as u64, output_len);
    assert!(String::from_utf8(whole).unwrap().contains("line-50\n"));
}

// ------------------------------------------------------------- the capability gate

fn remote_plan(grants: Vec<Capability>) -> om_harness::ir::harness_loop::LoopPlan {
    let mut p = remote_parts(parts());
    p.capabilities = CapabilitySet::new(grants).unwrap();
    plan(p)
}

fn remote_parts(
    mut p: om_harness::ir::harness_loop::LoopPlanParts,
) -> om_harness::ir::harness_loop::LoopPlanParts {
    p.tools.push(om_harness::ir::harness_loop::ToolDecl {
        offer: om_harness::ir::harness_loop::ToolOffer {
            name: b"remote".to_vec(),
            description: b"a tool behind an executor".to_vec(),
            params: vec![om_harness::ir::harness_loop::ParamDecl {
                name: b"q".to_vec(),
                ty: om_harness::ir::harness_loop::ParamType::Str { max_bytes: 100 },
                description: b"the query".to_vec(),
                required: true,
                default: None,
                format: None,
            }],
        },
        target: om_harness::ir::harness_loop::ToolTarget::Tool(remote_id()),
    });
    p
}

fn remote_id() -> ToolId {
    om_harness::tool_id(b"remote", b"{\"type\":\"object\"}")
}

fn grant(executor: Digest32, max_calls: u32) -> Capability {
    Capability {
        executor,
        tool: remote_id(),
        max_calls,
        max_wall_millis: 5000,
        max_output_bytes: 1000,
    }
}

fn remote_call(id: &str) -> om_harness::ir::harness_loop::NativeCall {
    native(id, "remote", &[("q", s("ask"))])
}

#[test]
fn a_tool_with_no_grant_is_refused_at_the_gate() {
    // Hand-built protocol case.
    let mut rig = Rig::new("nogrant");
    let plan = remote_plan(vec![]);
    let mut model = HandBuilt::replies(vec![calling(vec![remote_call("c1")]), finish_reply()]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    let Disposition::Gated { kind, dispatch } = &turns(&run)[0].calls[0].disposition else {
        panic!("not gated");
    };
    assert_eq!(*kind, RefusalKind::NoGrant);
    assert!(matches!(dispatch, Dispatch::Tool { grant: None, .. }));
    assert_eq!(
        model.shown("c1"),
        "refused: this tool has no capability granted in this run"
    );
    assert_eq!(run.tool_calls, 0);
    assert_eq!(intents(&run), 0);
}

#[test]
fn a_grant_naming_an_unattached_executor_is_refused_at_the_gate() {
    let mut rig = Rig::new("unattached");
    let plan = remote_plan(vec![grant(Digest32([9; 32]), 3)]);
    let mut model = HandBuilt::replies(vec![calling(vec![remote_call("c1")]), finish_reply()]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert!(matches!(
        turns(&run)[0].calls[0].disposition,
        Disposition::Gated {
            kind: RefusalKind::ExecutorNotAttached,
            ..
        }
    ));
    assert_eq!(
        model.shown("c1"),
        "refused: no executor is attached that could take this call"
    );
    assert_eq!(intents(&run), 0);
}

struct OffersOther;

impl om_harness::ToolTransport for OffersOther {
    fn identity(&self) -> Digest32 {
        sha(b"offers-other")
    }

    fn tools(&self) -> Vec<ToolId> {
        vec![om_harness::tool_id(b"other", b"{}")]
    }

    fn call(
        &mut self,
        _tool: &ToolId,
        _arguments: &[u8],
        _limits: &om_harness::CallLimits,
    ) -> Result<om_harness::TransportReply, om_ir::OmError> {
        Err(om_ir::OmError::Refused(
            "this transport is asked nothing in these cases".to_string(),
        ))
    }
}

/// Packet HAR-SUITE-TOOLS: an engine says whether it holds an executor of
/// process commands, which a tool executor is not.
#[test]
fn an_engine_says_whether_it_holds_a_process_executor() {
    assert!(!Engine::without_executor().has_process_executor());
    let tools_only = Engine::without_executor()
        .attach(om_harness::ToolExecutor::new(OffersOther).unwrap())
        .unwrap();
    assert!(!tools_only.has_process_executor());
    let rig = Rig::new("process-executor-held");
    assert!(rig.engine.has_process_executor());
    let both = rig
        .engine
        .attach(om_harness::ToolExecutor::new(OffersOther).unwrap())
        .unwrap();
    assert!(both.has_process_executor());
}

#[test]
fn an_attached_executor_that_does_not_offer_the_tool_is_refused_at_the_gate() {
    // The executor is attached and offers a different tool; the case is the
    // refusal, so the transport is never asked.
    let mut rig = Rig::new("not-offered");
    let tool_exec = om_harness::ToolExecutor::new(OffersOther).unwrap();
    let id = identity_of(&tool_exec);
    rig.engine = std::mem::replace(&mut rig.engine, Engine::without_executor())
        .attach(tool_exec)
        .unwrap();
    let plan = remote_plan(vec![grant(id, 3)]);
    let mut model = HandBuilt::replies(vec![calling(vec![remote_call("c1")]), finish_reply()]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert!(matches!(
        turns(&run)[0].calls[0].disposition,
        Disposition::Gated {
            kind: RefusalKind::ToolNotOffered,
            ..
        }
    ));
    assert_eq!(
        model.shown("c1"),
        "refused: the attached executor does not offer this tool"
    );
}

#[test]
fn grant_use_is_numbered_and_exhausted_in_the_chain() {
    // Hand-built protocol case for the tool port (typed answers): the
    // accounting of one grant of two calls over three requests.
    let mut rig = Rig::new("grant");
    let exec = sha(b"hand-built-executor");
    let plan = remote_plan(vec![grant(exec, 2)]);
    let mut model = HandBuilt::replies(vec![
        calling(vec![remote_call("c1")]),
        calling(vec![remote_call("c2")]),
        calling(vec![remote_call("c3")]),
        finish_reply(),
    ]);
    let mut tools = HandBuiltTools::returning(exec, "the answer");
    let run = run_loop(
        &plan,
        &mut model,
        &mut tools,
        &mut Clock::ticking(10),
        &mut rig.store,
    )
    .unwrap();
    let t = turns(&run);
    for (turn, ordinal) in [(0, 1), (1, 2)] {
        let Disposition::Ran {
            dispatch, ended, ..
        } = &t[turn].calls[0].disposition
        else {
            panic!("not run");
        };
        assert_eq!(*ended, Ended::ToolReturned);
        let Dispatch::Tool {
            grant: Some(g),
            args,
            args_len,
            ..
        } = dispatch
        else {
            panic!("no grant use");
        };
        assert_eq!((g.capability, g.ordinal), (0, ordinal));
        assert_eq!(*args, sha(br#"{"q":"ask"}"#));
        assert_eq!(*args_len, 11);
    }
    assert!(matches!(
        t[2].calls[0].disposition,
        Disposition::Gated {
            kind: RefusalKind::GrantExhausted,
            ..
        }
    ));
    assert_eq!(
        model.shown("c3"),
        "refused: the capability granted for this tool is used up in this run"
    );
    assert_eq!(
        model.requests[1]
            .messages
            .iter()
            .rev()
            .find_map(|m| match m {
                om_harness::ir::harness_loop::Message::ToolResult { text, .. } =>
                    Some(text.clone()),
                _ => None,
            })
            .unwrap(),
        b"the answer"
    );
    assert_eq!(
        tools.calls.len(),
        2,
        "the exhausted call never reached the executor"
    );
    assert_eq!(tools.calls[0].0, br#"{"q":"ask"}"#);
    // The limits are the least of the grant and the time left.
    assert_eq!(tools.calls[0].1.wall_millis, 5000);
    assert_eq!(tools.calls[0].1.max_output_bytes, 1000);
    assert_eq!(intents(&run), 2);
}

#[test]
fn an_executor_that_fails_is_recorded_and_fed_back_without_ending_the_run() {
    let mut rig = Rig::new("exec-failed");
    let exec = sha(b"hand-built-executor");
    let plan = remote_plan(vec![grant(exec, 5)]);
    let mut model = HandBuilt::replies(vec![calling(vec![remote_call("c1")]), finish_reply()]);
    let mut tools = HandBuiltTools::returning(exec, "");
    tools.answer = Err("the server closed the pipe".to_string());
    let run = run_loop(
        &plan,
        &mut model,
        &mut tools,
        &mut Clock::ticking(10),
        &mut rig.store,
    )
    .unwrap();
    assert!(matches!(
        turns(&run)[0].calls[0].disposition,
        Disposition::ExecutorFailed { .. }
    ));
    assert_eq!(
        model.shown("c1"),
        "error: the executor could not make the call"
    );
    assert_eq!(run.outcome, LoopOutcome::Finished);
    // The model is shown the fixed text; the executor's own words are kept
    // beside the chain, with the turn and the call.
    assert_eq!(
        run.faults,
        [LoopFault {
            turn: 1,
            site: FaultSite::ToolCall { call: 0 },
            text: "the server closed the pipe".to_string(),
        }]
    );
}

#[test]
fn an_answer_that_does_not_fit_the_kind_of_call_is_an_executor_failure() {
    // A tool call may not end as a process does.
    let mut rig = Rig::new("misfit");
    let exec = sha(b"hand-built-executor");
    let plan = remote_plan(vec![grant(exec, 5)]);
    let mut model = HandBuilt::replies(vec![calling(vec![remote_call("c1")]), finish_reply()]);
    let mut tools = HandBuiltTools::returning(exec, "x");
    tools.answer = Ok((Ended::Exited(0), b"x".to_vec()));
    let run = run_loop(
        &plan,
        &mut model,
        &mut tools,
        &mut Clock::ticking(10),
        &mut rig.store,
    )
    .unwrap();
    assert!(matches!(
        turns(&run)[0].calls[0].disposition,
        Disposition::ExecutorFailed { .. }
    ));
    assert_eq!(
        run.faults,
        [LoopFault {
            turn: 1,
            site: FaultSite::ToolCall { call: 0 },
            text:
                "the executor's answer does not fit the kind of call (ended=Exited(0), kind=tool)"
                    .to_string(),
        }]
    );
    // An answer past the grant's bound too.
    let mut model = HandBuilt::replies(vec![calling(vec![remote_call("c1")]), finish_reply()]);
    let mut tools = HandBuiltTools::returning(exec, &"z".repeat(1001));
    let mut rig = Rig::new("misfit2");
    let run = run_loop(
        &plan,
        &mut model,
        &mut tools,
        &mut Clock::ticking(10),
        &mut rig.store,
    )
    .unwrap();
    assert!(matches!(
        turns(&run)[0].calls[0].disposition,
        Disposition::ExecutorFailed { .. }
    ));
    assert_eq!(
        run.faults,
        [LoopFault {
            turn: 1,
            site: FaultSite::ToolCall { call: 0 },
            text: "the executor gave back more bytes than the bound it was given (len=1001, max_output_bytes=1000)"
                .to_string(),
        }]
    );
}

#[test]
fn no_process_executor_is_a_gate_refusal_with_no_intent() {
    let mut rig = Rig::new("no-exec");
    rig.engine = Engine::without_executor();
    let plan = plan(parts());
    let mut model = HandBuilt::replies(vec![calling(vec![echo("c1", "x")]), finish_reply()]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert!(matches!(
        turns(&run)[0].calls[0].disposition,
        Disposition::Gated {
            kind: RefusalKind::ExecutorNotAttached,
            dispatch: Dispatch::Process
        }
    ));
    assert_eq!(intents(&run), 0);
    assert_eq!(run.tool_calls, 0);
}

// ----------------------------------------------------------- notices and guards

#[test]
fn the_same_action_three_times_gets_one_repeat_warning_and_the_count_starts_over() {
    // Hand-built protocol case (C56).
    let mut rig = Rig::new("repeat");
    let plan = plan(parts());
    let mut replies: Vec<_> = (0..6)
        .map(|i| calling(vec![echo(&format!("c{i}"), "same")]))
        .collect();
    replies.push(finish_reply());
    let mut model = HandBuilt::replies(replies);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    let tails: Vec<Option<NoticeRole>> = turns(&run).iter().map(|t| t.tail_notice).collect();
    assert_eq!(
        tails,
        [
            None,
            None,
            Some(NoticeRole::RepeatWarning),
            None,
            None,
            Some(NoticeRole::RepeatWarning),
            None
        ]
    );
    // The warning has the plan's wording.
    let notice = model.requests[3].messages.last().unwrap();
    assert_eq!(
        *notice,
        Message::Notice {
            role: NoticeRole::RepeatWarning,
            text: b"You repeated yourself.".to_vec()
        }
    );
}

#[test]
fn different_actions_do_not_count_as_a_repeat() {
    let mut rig = Rig::new("no-repeat");
    let plan = plan(parts());
    let mut replies: Vec<_> = (0..5)
        .map(|i| calling(vec![echo(&format!("c{i}"), &format!("text-{i}"))]))
        .collect();
    replies.push(finish_reply());
    let mut model = HandBuilt::replies(replies);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert!(turns(&run).iter().all(|t| t.tail_notice.is_none()));
}

#[test]
fn scheduled_notices_come_one_a_turn_and_each_once_with_the_plans_wording() {
    // Hand-built protocol case (C12 b).
    let mut rig = Rig::new("schedule");
    let mut p = parts();
    p.budget.max_turns = 4;
    p.notices = vec![
        NoticeRule {
            when: NoticeWhen::TurnsRemaining(2),
            text: b"two turns left".to_vec(),
        },
        NoticeRule {
            when: NoticeWhen::TurnsUsedPermille(500),
            text: b"half used".to_vec(),
        },
    ];
    let plan = plan(p);
    let replies: Vec<_> = (0..4)
        .map(|i| calling(vec![echo(&format!("c{i}"), &format!("t{i}"))]))
        .collect();
    let mut model = HandBuilt::replies(replies);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert_eq!(run.outcome, LoopOutcome::TurnLimit);
    let leads: Vec<Option<NoticeRole>> = turns(&run).iter().map(|t| t.lead_notice).collect();
    assert_eq!(
        leads,
        [
            None,
            None,
            Some(NoticeRole::Schedule(0)),
            Some(NoticeRole::Schedule(1))
        ]
    );
    let has = |req: usize, words: &[u8]| {
        model.requests[req]
            .messages
            .iter()
            .any(|m| matches!(m, Message::Notice { text, .. } if text == words))
    };
    assert!(!has(1, b"two turns left"));
    assert!(has(2, b"two turns left"));
    assert!(has(3, b"half used"));
}

// ------------------------------------------------------------ determinism

#[test]
fn the_same_inputs_give_the_same_chain() {
    // Two runs in one rig (the process executor's identity includes its
    // working directory), the same typed inputs: the same head.
    let mut rig = Rig::new("det");
    let plan = plan(parts());
    let mut build = || {
        let mut model = HandBuilt::replies(vec![
            calling(vec![echo("c1", "a"), shell("c2", "echo b")]),
            finish_reply(),
        ]);
        rig.run(&plan, &mut model, &mut Clock::ticking(10))
            .log
            .head()
    };
    let first = build();
    assert_eq!(first, build());
    assert_ne!(first, Digest32::ZERO);
}

#[test]
fn several_calls_in_one_turn_run_one_at_a_time_in_the_models_order() {
    // C2 a. Each call appends its name to one file; the order of the lines is
    // the order of the calls.
    let mut rig = Rig::new("order");
    let plan = plan(parts());
    let mut model = HandBuilt::replies(vec![
        calling(vec![
            shell("c1", "echo first >> order"),
            shell("c2", "echo second >> order"),
            shell("c3", "echo third >> order"),
        ]),
        finish_reply(),
    ]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    let text = std::fs::read_to_string(rig.work().join("order")).unwrap();
    assert_eq!(text, "first\nsecond\nthird\n");
    assert_eq!(run.tool_calls, 3);
    assert_eq!(
        kinds(&run),
        [
            "open", "input", "input", "intent", "input", "intent", "input", "intent", "turn",
            "input", "input", "turn", "close"
        ]
    );
    // The results come back in the same order, as tool results.
    let results: Vec<&[u8]> = model.requests[1]
        .messages
        .iter()
        .filter_map(|m| match m {
            Message::ToolResult { call_id, .. } => Some(call_id.as_slice()),
            _ => None,
        })
        .collect();
    assert_eq!(results, [b"c1".as_slice(), b"c2", b"c3"]);
}

// ------------------------------------------- boundaries found by mutation

#[test]
fn a_value_exactly_at_its_declared_limit_is_accepted_and_one_past_is_not() {
    // Hand-built protocol cases at the edges of the declared schema: the
    // largest integer, the smallest, a string of exactly the limit.
    let at_limit = "a".repeat(200);
    for (call, ok) in [
        (
            native(
                "c1",
                "counter",
                &[("flag", ArgValue::Bool(false)), ("n", ArgValue::Int(100))],
            ),
            true,
        ),
        (
            native(
                "c1",
                "counter",
                &[("flag", ArgValue::Bool(false)), ("n", ArgValue::Int(0))],
            ),
            true,
        ),
        (
            native(
                "c1",
                "counter",
                &[("flag", ArgValue::Bool(false)), ("n", ArgValue::Int(-1))],
            ),
            false,
        ),
        (
            native(
                "c1",
                "counter",
                &[("flag", ArgValue::Bool(false)), ("n", ArgValue::Int(101))],
            ),
            false,
        ),
        (native("c1", "echo", &[("text", s(&at_limit))]), true),
        (
            native("c1", "echo", &[("text", s(&format!("{at_limit}a")))]),
            false,
        ),
    ] {
        let (_, run, _rig) = one_refusal(call.clone());
        let t = turns(&run);
        assert_eq!(
            matches!(t[0].calls[0].disposition, Disposition::Ran { .. }),
            ok,
            "{call:?}: {:?}",
            t[0].calls[0].disposition
        );
    }
}

#[test]
fn the_window_check_stops_only_when_the_next_call_could_pass_the_share() {
    // Hand-built protocol case (C103 a). Window 10000 at 900 permille allows
    // 9000. The last call used 8744 tokens and the next may add 256: 9000
    // needed is not past 9000 allowed, so the run goes on; one token more
    // stops it.
    for (prompt, stops) in [(8644u32, false), (8645u32, true)] {
        let mut rig = Rig::new("window-edge");
        let plan = plan(parts());
        let mut model = HandBuilt::replies(vec![
            calling_with(vec![echo("c1", "x")], usage(prompt, 100)),
            finish_reply(),
        ]);
        model.window = Some(10_000);
        let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
        if stops {
            assert_eq!(run.outcome, LoopOutcome::ContextWindow, "prompt={prompt}");
            assert_eq!(model.requests.len(), 1);
        } else {
            assert_eq!(run.outcome, LoopOutcome::Finished, "prompt={prompt}");
            assert_eq!(model.requests.len(), 2);
        }
    }
}

#[test]
fn the_run_wide_call_budget_refuses_the_call_past_it_before_any_gate_for_both_kinds_of_tool() {
    // Hand-built protocol cases: a budget of one call and two calls in one
    // turn. The second is refused for the budget, with that reason, whether
    // it is a process tool or a tool with no grant (which would otherwise be
    // refused at the gate for another reason).
    for second in ["process", "remote"] {
        let mut rig = Rig::new("call-budget");
        let mut p = parts();
        p.budget.max_tool_calls = 1;
        let plan = {
            let mut with_remote = remote_parts(p);
            with_remote.budget.max_tool_calls = 1;
            plan(with_remote)
        };
        let next = if second == "process" {
            echo("c2", "b")
        } else {
            remote_call("c2")
        };
        let mut model =
            HandBuilt::replies(vec![calling(vec![echo("c1", "a"), next]), finish_reply()]);
        let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
        let t = turns(&run);
        assert!(matches!(t[0].calls[0].disposition, Disposition::Ran { .. }));
        assert_eq!(
            t[0].calls[1].disposition,
            Disposition::Refused(CallRefusal::CallBudget),
            "second call: {second}"
        );
        assert_eq!(run.tool_calls, 1);
    }
}

#[test]
fn the_time_warning_comes_when_the_time_left_is_exactly_the_plans_margin_and_not_before() {
    // Hand-built protocol case with a clock the test sets: wall 60 s, margin
    // 10 s. At 50 s elapsed the time left is exactly the margin; at 49.999 s
    // it is one millisecond more.
    for (elapsed, warned) in [(50_000u64, true), (49_999, false)] {
        let mut rig = Rig::new("warn-edge");
        let plan = plan(parts());
        let mut model = HandBuilt::replies(vec![finish_reply()]);
        let run = rig.run(&plan, &mut model, &mut Clock::at(&[elapsed]));
        assert_eq!(run.outcome, LoopOutcome::Finished);
        assert_eq!(
            turns(&run)[0].lead_notice,
            warned.then_some(NoticeRole::TimeWarning),
            "elapsed={elapsed}"
        );
    }
}
