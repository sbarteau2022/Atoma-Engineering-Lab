//! Packet KIT-3: under a policy of typed calls, a call that does not pass
//! its type is not a call. It is never run, never counted, never sent back to
//! the model, and gets no result; the model is told what did not fit and that
//! nothing ran. Hand-built protocol cases: the replies are typed values
//! written here, the process tools the real executor of the rig.
//!
//! Provenance: written in this repository (packet KIT-3, 2026-12-24).

use super::agent_held::{pairs_hold, result_text, turns};
use super::agent_kit::*;
use super::agent_reset::rechain;
use super::common::sha;
use om_harness::agent::sitrep::facts;
use om_harness::ir::harness::{Capability, CapabilitySet, Digest32, Ended};
use om_harness::ir::harness_loop::{
    ArgFault, ArgValue, CallArgs, CallRef, CallRefusal, Disposition, EntryKind, LoopOutcome,
    LoopPlan, LoopPlanParts, Message, NativeCall, NoticeRole, SchemaWhy, StopReason, ToolDecl,
    ToolTarget,
};
use om_harness::ir::work_plan::{
    decode_args, Class, Order, Solution, Step, WorkForm, WorkPlan, DRAFT, MAX_PATH,
};
use om_harness::{run_loop, LoopLog, LoopRun};

fn typed_parts(prefix_stable: bool) -> LoopPlanParts {
    let mut p = parts();
    p.policy.typed_calls = true;
    p.policy.prefix_stable = prefix_stable;
    p
}

/// The untyped notice of a request, wherever it stands.
fn notice_of(messages: &[Message]) -> String {
    let texts = messages.iter().filter_map(|m| match m {
        Message::Notice {
            role: NoticeRole::Untyped,
            text,
        } => Some(String::from_utf8(text.clone()).unwrap()),
        Message::ToolResult { text, .. } => {
            let text = String::from_utf8(text.clone()).unwrap();
            text.contains("[harness notice: untyped").then_some(text)
        }
        _ => None,
    });
    let texts: Vec<String> = texts.collect();
    assert_eq!(texts.len(), 1, "{messages:?}");
    texts.into_iter().next().unwrap()
}

fn holds(request: &[Message], needle: &str) -> bool {
    let has = |b: &[u8]| String::from_utf8_lossy(b).contains(needle);
    request.iter().any(|m| match m {
        Message::System(t) | Message::User(t) | Message::Notice { text: t, .. } => has(t),
        Message::ToolResult { call_id, text } => has(call_id) || has(text),
        Message::Assistant {
            text,
            calls,
            reasoning,
        } => {
            has(text)
                || reasoning.as_deref().is_some_and(has)
                || calls
                    .iter()
                    .any(|c| has(&c.id) || has(&c.name) || has(&c.raw_arguments))
        }
    })
}

fn checked(rig: &mut Rig, plan: &LoopPlan, run: &LoopRun) {
    replays(rig, plan, run);
    misses_every_file(rig, plan, run);
    let f = facts(&run.log, plan, &rig.store).unwrap();
    assert_eq!(f.head, run.log.head());
}

/// Each way a call can miss its type: nothing runs, nothing of the call is in
/// any later request, the notice names the place, and the log alone keeps
/// that it was refused.
#[test]
fn a_call_that_misses_its_type_is_never_run_counted_or_kept() {
    let schema = |field: &str, why| CallRefusal::Schema {
        field: sha(field.as_bytes()),
        why,
    };
    let cases: Vec<(NativeCall, CallRefusal, &str)> = vec![
        (
            broken("bad", "shell", r#"{"script":"touch ran"#, ArgFault::NotJson),
            CallRefusal::ArgsMalformed(ArgFault::NotJson),
            "\"shell\": the arguments are not one strict JSON document",
        ),
        (
            broken("bad", "shell", r#"["touch ran"]"#, ArgFault::NotObject),
            CallRefusal::ArgsMalformed(ArgFault::NotObject),
            "\"shell\": the arguments are JSON but not an object",
        ),
        (
            broken(
                "bad",
                "shell",
                "<function=shell>touch ran",
                ArgFault::NotInForm,
            ),
            CallRefusal::ArgsMalformed(ArgFault::NotInForm),
            "- a tool call was opened and does not keep to its form",
        ),
        // Its name may not have been read either.
        (
            broken(
                "bad",
                "<tool_call>",
                "<tool_call>touch ran",
                ArgFault::NotInForm,
            ),
            CallRefusal::ArgsMalformed(ArgFault::NotInForm),
            "- a tool call was opened and does not keep to its form",
        ),
        (
            native("bad", "nosuch", &[("script", s("touch ran"))]),
            CallRefusal::UnknownTool,
            "\"nosuch\" is not a tool you have",
        ),
        (
            native("bad", "shell", &[]),
            schema("script", SchemaWhy::Missing),
            "\"shell\": \"script\": ",
        ),
        (
            native("bad", "shell", &[("script", ArgValue::Int(7))]),
            schema("script", SchemaWhy::WrongType),
            "\"shell\": \"script\": ",
        ),
        (
            native(
                "bad",
                "shell",
                &[("more", s("x")), ("script", s("touch ran"))],
            ),
            schema("more", SchemaWhy::Unknown),
            "\"shell\": \"more\": not a declared parameter; it takes \"script\"",
        ),
    ];
    for prefix_stable in [false, true] {
        for (call, refusal, says) in &cases {
            let mut rig = Rig::new("typed-fault");
            let plan = plan(typed_parts(prefix_stable));
            assert_eq!(&plan.encode()[12..14], &[20, 0]);
            let raw = String::from_utf8(call.call.raw_arguments.clone()).unwrap();
            let mut said = calling(vec![call.clone()]);
            said.text = b"Let me try.".to_vec();
            let mut model =
                HandBuilt::replies(vec![said, calling(vec![echo("ok", "hi")]), finish_reply()]);
            let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
            // The reply's words stay; of the call there is nothing.
            let m = &model.requests[1].messages;
            assert_eq!(m.len(), 4, "{m:?}");
            assert_eq!(
                m[2],
                Message::Assistant {
                    text: b"Let me try.".to_vec(),
                    calls: Vec::new(),
                    reasoning: None,
                }
            );
            let notice = notice_of(m);
            assert!(notice.contains(says), "{says}: {notice}");
            assert!(
                notice.starts_with("Not run: a call did not typecheck."),
                "{notice}"
            );
            assert!(
                notice.contains("It did not run, so it has no output to use or describe"),
                "{notice}"
            );
            for request in &model.requests[1..] {
                pairs_hold(request);
                assert!(
                    !holds(&request.messages, "bad"),
                    "the id of {call:?} is kept"
                );
                assert!(
                    raw.len() < 3 || !holds(&request.messages, &raw),
                    "{raw} is kept"
                );
                assert!(!holds(&request.messages, "touch ran"));
            }
            assert!(!rig.marker("ran"));
            // Only the call that ran is counted.
            let t = turns(&run);
            assert_eq!((t[0].tool_calls_total, t[0].idle_turns), (0, 1));
            assert_eq!((t[1].tool_calls_total, t[1].idle_turns), (1, 0));
            assert_eq!(run.tool_calls, 1);
            assert_eq!(t[0].tail_notice, Some(NoticeRole::Untyped));
            assert_eq!(t[0].calls[0].disposition, Disposition::Refused(*refusal));
            assert_eq!(run.outcome, LoopOutcome::Finished);
            checked(&mut rig, &plan, &run);
        }
    }
}

/// Typed calls beside untyped ones run, and are paired with their results;
/// the notice names each one that did not.
#[test]
fn the_typed_calls_of_a_mixed_reply_run_and_the_others_leave_no_trace() {
    for prefix_stable in [false, true] {
        let mut rig = Rig::new("typed-mixed");
        let plan = plan(typed_parts(prefix_stable));
        let mut model = HandBuilt::replies(vec![
            calling(vec![
                broken("b1", "echo", "[1", ArgFault::NotJson),
                echo("e1", "one"),
                native("b2", "echo", &[("text", ArgValue::Bool(true))]),
                echo("e2", "two"),
                broken("b3", "nosuch", "[2]", ArgFault::NotObject),
            ]),
            finish_reply(),
        ]);
        let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
        let m = &model.requests[1].messages;
        let Message::Assistant { calls, .. } = &m[2] else {
            panic!("{:?}", m[2]);
        };
        let ids: Vec<&[u8]> = calls.iter().map(|c| c.id.as_slice()).collect();
        assert_eq!(ids, [b"e1", b"e2"]);
        pairs_hold(&model.requests[1]);
        assert!(result_text(&m[3]).contains("one"));
        assert!(result_text(&m[4]).contains("two"));
        // Under a stable prefix the notice rides in the last result.
        assert_eq!(m.len(), if prefix_stable { 5 } else { 6 });
        let notice = notice_of(m);
        assert!(
            notice.contains("Not run: 3 calls did not typecheck."),
            "{notice}"
        );
        for says in [
            "strict JSON",
            "it must be a string of at most 200 bytes",
            "nosuch",
        ] {
            assert!(notice.contains(says), "{says}: {notice}");
        }
        let t = turns(&run);
        assert_eq!((run.tool_calls, t[0].idle_turns), (2, 0));
        let untyped: Vec<bool> = t[0]
            .calls
            .iter()
            .map(|c| c.disposition.is_untyped())
            .collect();
        assert_eq!(untyped, [true, false, true, false, true]);
        // The last result's record is of the text the model was shown.
        assert_eq!(t[0].calls[3].shown, sha(result_text(&m[4]).as_bytes()));
        checked(&mut rig, &plan, &run);
    }
}

/// A model that never sends a typed call is stopped by the idle limit, not
/// the turn limit.
#[test]
fn replies_with_no_typed_call_are_idle_and_end_the_run() {
    let mut rig = Rig::new("typed-idle");
    let plan = plan(typed_parts(true));
    let bad = || calling(vec![broken("b", "echo", "{", ArgFault::NotJson)]);
    let mut model = HandBuilt::replies(vec![bad(), bad(), bad(), finish_reply()]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    assert_eq!(run.outcome, LoopOutcome::IdleLimit);
    assert_eq!((run.turns, run.tool_calls), (3, 0));
    checked(&mut rig, &plan, &run);
}

/// Of a reply the output limit cut, no call is kept.
#[test]
fn a_cut_reply_keeps_none_of_its_calls() {
    let mut rig = Rig::new("typed-cut");
    let plan = plan(typed_parts(false));
    let cut = reply(
        "Now ",
        vec![shell("c1", "touch ran")],
        StopReason::Length,
        usage(10, 5),
    );
    assert!(cut.truncated);
    let mut model = HandBuilt::replies(vec![cut, finish_reply()]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    let m = &model.requests[1].messages;
    assert!(!holds(m, "c1") && !holds(m, "touch ran") && !rig.marker("ran"));
    assert!(holds(m, "Your reply was cut off."));
    assert_eq!(turns(&run)[0].tail_notice, Some(NoticeRole::Truncated));
    checked(&mut rig, &plan, &run);
}

/// A finish beside a call that did not typecheck is not a finish: the reply
/// was written expecting that call's result.
#[test]
fn a_finish_beside_an_untyped_call_is_refused() {
    let mut rig = Rig::new("typed-finish");
    let plan = plan(typed_parts(true));
    let mut model = HandBuilt::replies(vec![
        calling(vec![
            broken("b", "echo", "{", ArgFault::NotJson),
            finish("f", "all of it is done"),
        ]),
        finish_reply(),
    ]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    let t = turns(&run);
    assert_eq!(
        t[0].calls[1].disposition,
        Disposition::Refused(CallRefusal::FinishBesideOthers)
    );
    assert_eq!((run.turns, run.outcome), (2, LoopOutcome::Finished));
    checked(&mut rig, &plan, &run);
}

/// A record that calls a typed call untyped, or an untyped one typed, is
/// refused by the reader of the chain.
#[test]
fn a_forged_type_verdict_is_refused() {
    let mut rig = Rig::new("typed-forged");
    let plan = plan(typed_parts(false));
    let mut model = HandBuilt::replies(vec![
        calling(vec![
            echo("e", "hi"),
            broken("b", "echo", "{", ArgFault::NotJson),
        ]),
        finish_reply(),
    ]);
    let run = rig.run(&plan, &mut model, &mut Clock::ticking(10));
    let kinds: Vec<EntryKind> = run
        .log
        .entries()
        .iter()
        .map(|e| e.body().kind.clone())
        .collect();
    let forge = |call: usize, to: CallRefusal| {
        let mut altered = kinds.clone();
        let turn = altered.iter_mut().find_map(|k| match k {
            EntryKind::Turn(t) => Some(t),
            _ => None,
        });
        turn.unwrap().calls[call].disposition = Disposition::Refused(to);
        let (bytes, head) = rechain(&run.log, &altered);
        let forged = LoopLog::decode_verified(&bytes, head).unwrap();
        facts(&forged, &plan, &rig.store).unwrap_err().to_string()
    };
    for (call, to) in [
        (0, CallRefusal::UnknownTool),
        (1, CallRefusal::CallBudget),
        (1, CallRefusal::ArgsMalformed(ArgFault::NotObject)),
    ] {
        let e = forge(call, to);
        assert!(e.contains("does not say what its type says of it"), "{e}");
    }
}

// ---------------------------------------------------------------- work tools

fn work_parts(form: WorkForm) -> LoopPlanParts {
    let mut p = typed_parts(true);
    let tool = om_harness::tool_id(b"work", b"{}");
    let params = match form {
        WorkForm::Sent => WorkPlan::params(),
        WorkForm::Kit(_) => p.tools[1].offer.params.clone(),
    };
    p.tools.push(ToolDecl {
        offer: offer("work", params),
        target: ToolTarget::Work { tool, form },
    });
    p.capabilities = CapabilitySet::new(vec![Capability {
        executor: Digest32([9; 32]),
        tool,
        max_calls: 5,
        max_wall_millis: 5000,
        max_output_bytes: 1000,
    }])
    .unwrap();
    p
}

fn step(members: &[(&str, ArgValue)]) -> ArgValue {
    let member = |(k, v): &(&str, ArgValue)| (k.as_bytes().to_vec(), v.clone());
    let mut members: Vec<(Vec<u8>, ArgValue)> = members.iter().map(member).collect();
    members.sort_by(|a, b| a.0.cmp(&b.0));
    ArgValue::Map(members)
}

fn work_call(id: &str, last: ArgValue) -> NativeCall {
    let edit = step(&[
        ("kind", s("edit")),
        ("path", s("a.txt")),
        ("find", s("one")),
        ("put", s("two")),
    ]);
    let values: Vec<(Vec<u8>, ArgValue)> = vec![
        (b"order".to_vec(), s("parallel")),
        (b"scope".to_vec(), ArgValue::List(vec![s("a.txt")])),
        (
            b"solutions".to_vec(),
            ArgValue::List(vec![step(&[("steps", ArgValue::List(vec![edit, last]))])]),
        ),
    ];
    let raw = json(&ArgValue::Map(values.clone())).into_bytes();
    NativeCall {
        call: CallRef {
            id: id.as_bytes().to_vec(),
            name: b"work".to_vec(),
            raw_arguments: raw.clone(),
        },
        args: CallArgs::Parsed {
            values,
            forward: raw,
        },
    }
}

/// JSON of the values these cases use: plain texts, lists and objects.
fn json(value: &ArgValue) -> String {
    let text = |t: &[u8]| format!("{:?}", std::str::from_utf8(t).unwrap());
    match value {
        ArgValue::Str(t) => text(t),
        ArgValue::List(v) => format!("[{}]", v.iter().map(json).collect::<Vec<_>>().join(",")),
        ArgValue::Map(m) => {
            let m: Vec<String> = m
                .iter()
                .map(|(k, v)| format!("{}:{}", text(k), json(v)))
                .collect();
            format!("{{{}}}", m.join(","))
        }
        other => panic!("{other:?}"),
    }
}

fn check_step() -> ArgValue {
    step(&[
        ("kind", s("check")),
        ("run", s("cat a.txt")),
        ("expect", ArgValue::List(vec![s("two")])),
    ])
}

/// The executor of a work tool gets the plan's own encoding, never the
/// model's text, and a plan that does not fit its type is named to the
/// member and reaches no executor.
#[test]
fn a_work_tool_hands_its_executor_a_typed_plan_or_nothing() {
    let mut rig = Rig::new("typed-work");
    let plan = plan(work_parts(WorkForm::Sent));
    let missing = step(&[("kind", s("check")), ("run", s("cat a.txt"))]);
    let good = work_call("w2", check_step());
    let mut model = HandBuilt::replies(vec![
        calling(vec![work_call("w1", missing)]),
        calling(vec![good.clone()]),
        finish_reply(),
    ]);
    let mut tools = HandBuiltTools::returning(Digest32([9; 32]), "kept solution 1");
    let run = run_loop(
        &plan,
        &mut model,
        &mut tools,
        &mut Clock::ticking(10),
        &mut rig.store,
    )
    .unwrap();
    let notice = notice_of(&model.requests[1].messages);
    assert!(
        notice.contains("\"work\": \"solutions[0].steps[1].expect\": "),
        "{notice}"
    );
    assert_eq!(tools.calls.len(), 1);
    let bytes = &tools.calls[0].0;
    let CallArgs::Parsed { values, .. } = &good.args else {
        unreachable!()
    };
    assert_eq!(
        WorkPlan::decode(bytes).unwrap(),
        WorkPlan::from_args(values).unwrap()
    );
    let call = &turns(&run)[1].calls[0];
    assert_eq!(call.args, sha(bytes));
    assert_eq!(model.shown("w2").lines().next(), Some("kept solution 1"));
    checked(&mut rig, &plan, &run);
}

/// A tool of the kit gets the caller's texts by name.
#[test]
fn a_kit_tool_hands_its_executor_the_callers_texts() {
    let mut rig = Rig::new("typed-kit");
    let plan = plan(work_parts(WorkForm::Kit(Class::Look)));
    let mut model = HandBuilt::replies(vec![
        calling(vec![native("k1", "work", &[("text", s("héllo"))])]),
        finish_reply(),
    ]);
    let mut tools = HandBuiltTools::returning(Digest32([9; 32]), "read it");
    let run = run_loop(
        &plan,
        &mut model,
        &mut tools,
        &mut Clock::ticking(10),
        &mut rig.store,
    )
    .unwrap();
    let texts = decode_args(&tools.calls[0].0).unwrap();
    assert_eq!(texts, [("text".to_string(), "héllo".to_string())]);
    checked(&mut rig, &plan, &run);
}

/// A plan that did not pass is an answer. A harness that gave none ends the
/// run: a model told only "failed" would work around it or make one up.
#[test]
fn a_work_tool_with_no_answer_ends_the_run() {
    let mut rig = Rig::new("typed-work-fault");
    let plan = plan(work_parts(WorkForm::Sent));
    let replies = || {
        HandBuilt::replies(vec![
            calling(vec![work_call("w1", check_step())]),
            finish_reply(),
        ])
    };
    let mut tools = HandBuiltTools::returning(Digest32([9; 32]), "no solution passed");
    tools.answer = Ok((Ended::ToolFailed, b"no solution passed".to_vec()));
    let mut model = replies();
    let run = run_loop(
        &plan,
        &mut model,
        &mut tools,
        &mut Clock::ticking(10),
        &mut rig.store,
    )
    .unwrap();
    assert!(model.shown("w1").contains("no solution passed"));
    assert_eq!(run.outcome, LoopOutcome::Finished);
    checked(&mut rig, &plan, &run);

    tools.answer = Err("the copy of the workspace differs".to_string());
    let mut model = replies();
    let e = run_loop(
        &plan,
        &mut model,
        &mut tools,
        &mut Clock::ticking(10),
        &mut rig.store,
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("the copy of the workspace differs"), "{e}");
    assert_eq!(model.requests.len(), 1);
}

#[test]
fn a_work_tool_needs_typed_calls_and_its_own_parameters() {
    let refused = |p: LoopPlanParts, want: &str| {
        let e = LoopPlan::new(p).unwrap_err().to_string();
        assert!(e.contains(want), "{want}: {e}");
    };
    let mut p = work_parts(WorkForm::Sent);
    p.policy.typed_calls = false;
    refused(p, "a plan that declares a work tool has typed calls");
    let mut p = work_parts(WorkForm::Sent);
    p.tools.last_mut().unwrap().offer.params.pop();
    refused(p, "work");
    for form in [
        WorkForm::Sent,
        WorkForm::Kit(Class::Look),
        WorkForm::Kit(Class::Change),
    ] {
        let plan = plan(work_parts(form));
        let bytes = plan.encode();
        assert_eq!(&bytes[12..14], &[20, 0]);
        let back = LoopPlan::decode(&bytes).unwrap();
        assert_eq!((back.encode(), &back), (bytes, &plan));
    }
}

/// What the gate passes the executor can read: a path of a kit's draft is
/// measured without the draft's name, so its bytes are longer than a path's
/// limit.
#[test]
fn a_plan_the_gate_passes_is_read_back_at_the_longest_draft_path() {
    let long = |n: usize| format!("{DRAFT}/{}", "a".repeat(n));
    let plan = |path: String| WorkPlan {
        order: Order::OneAtATime,
        scope: vec![path.clone()],
        solutions: vec![Solution {
            steps: vec![
                Step::Edit {
                    path,
                    find: String::new(),
                    put: "new".to_string(),
                },
                Step::Check {
                    run: "test -s x".to_string(),
                    expect: Vec::new(),
                },
            ],
        }],
    };
    let longest = plan(long(MAX_PATH));
    assert_eq!(longest.check(), Ok(Class::Change));
    assert_eq!(WorkPlan::decode(&longest.encode()).unwrap(), longest);
    let e = plan(long(MAX_PATH + 1)).check().unwrap_err();
    assert_eq!(e.why, SchemaWhy::TooLong);
}
