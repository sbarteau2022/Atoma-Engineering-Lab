//! A session whose plan declares no finish tool (packet HAR-SUITE-TOOLS,
//! plan version 17): a call the model names `finish` or `shell` is refused
//! as an unknown tool and the session goes on to its last user turn; the
//! run closes at the turn source's end, at a budget, at the wall or at the
//! context stop, never `Finished`; the situation report of a reset names no
//! finish tool; the facts verify and every run replays.
//!
//! Provenance: written in this repository (2026-12-21). No code from other
//! repositories. The replies are a hand-built protocol case (see
//! `agent_kit`); every run below is a real run of the loop and every replay
//! a real replay.

use super::agent_kit::replays;
use super::agent_kit::*;
use super::agent_reset::{big, get, resets_of, restate, with_reset, GOAL};
use om_harness::agent::sitrep::{self, facts};
use om_harness::ir::harness_loop::{
    CallRefusal, Disposition, EntryKind, LoopOutcome, LoopPlan, LoopPlanParts, Message, NoticeRole,
    ToolTarget, TurnPolicy, TurnSource,
};
use om_harness::{run_loop_ports, EnginePort, LoopPorts, LoopRun};

/// The parts with text yields over `later` and neither `finish` nor
/// `shell` declared: the tools left are `echo`, `guarded` and `counter`.
fn task_tools_only(mut p: LoopPlanParts, later: &[&str]) -> LoopPlanParts {
    p.tools
        .retain(|t| !matches!(t.target, ToolTarget::Finish) && t.offer.name != b"shell");
    p.policy.prefix_stable = true;
    p.policy.turns = Some(TurnPolicy {
        source: TurnSource::Listed(later.iter().map(|t| t.as_bytes().to_vec()).collect()),
        text_yields: true,
        later_tools: Vec::new(),
        no_finish: true,
    });
    p
}

fn run(rig: &mut Rig, plan: &LoopPlan, model: &mut HandBuilt, clock: &mut Clock) -> LoopRun {
    let mut tools = EnginePort::new(&rig.engine);
    run_loop_ports(
        plan,
        model,
        &mut tools,
        clock,
        &mut rig.store,
        LoopPorts::default(),
    )
    .unwrap_or_else(|e| panic!("the run aborted: {e}"))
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

/// The facts verify, and the run replays.
fn sound(rig: &mut Rig, plan: &LoopPlan, run: &LoopRun) -> sitrep::SitrepFacts {
    let f = facts(&run.log, plan, &rig.store).unwrap_or_else(|e| panic!("no facts: {e}"));
    sitrep::verify(&f, &run.log, plan, &rig.store).unwrap();
    replays(rig, plan, run);
    f
}

/// The request offers exactly the declared tools; a `finish` call, alone
/// or beside another call, and a `shell` call are each refused as unknown
/// and run nothing; the other call of the reply runs; the session reaches
/// its last user turn and closes `TurnsDone`.
#[test]
fn a_call_named_finish_or_shell_is_refused_as_unknown_and_the_session_goes_on() {
    let mut rig = Rig::new("no-finish-session");
    let plan = plan(task_tools_only(parts(), &["second message"]));
    assert_eq!(&plan.encode()[12..14], &[17, 0]);
    let mut model = HandBuilt::replies(vec![
        calling(vec![finish("f1", "all done")]),
        say("answer one"),
        calling(vec![shell("s1", "touch ran-anyway")]),
        calling(vec![finish("f2", "done again"), echo("e1", "beside")]),
        say("answer two"),
    ]);
    let run = run(&mut rig, &plan, &mut model, &mut Clock::ticking(5));
    assert_eq!(run.outcome, LoopOutcome::TurnsDone, "{:?}", run.faults);
    assert_eq!(model.requests.len(), 5, "the session was cut short");
    // Every request offers the three declared tools and nothing else.
    for (n, request) in model.requests.iter().enumerate() {
        let names: Vec<&[u8]> = request.tools.iter().map(|t| t.name.as_slice()).collect();
        assert_eq!(
            names,
            vec![&b"echo"[..], &b"guarded"[..], &b"counter"[..]],
            "request {n}"
        );
    }
    let d = dispositions(&run);
    assert_eq!(d.len(), 4, "{d:?}");
    assert_eq!(d[0], Disposition::Refused(CallRefusal::UnknownTool));
    assert_eq!(d[1], Disposition::Refused(CallRefusal::UnknownTool));
    // A finish beside another call is no `FinishBesideOthers`: the plan has
    // no finish, so the unknown name is refused and the other call runs.
    assert_eq!(d[2], Disposition::Refused(CallRefusal::UnknownTool));
    assert!(matches!(d[3], Disposition::Ran { .. }), "{:?}", d[3]);
    assert!(!rig.marker("ran-anyway"), "the shell script ran");
    // The model was told so, as for any unknown name.
    let after_finish = &model.requests[1].messages;
    assert_eq!(
        after_finish.last().unwrap(),
        &Message::ToolResult {
            call_id: b"f1".to_vec(),
            text: b"refused: no tool of this name is offered in this run (tool=\"finish\")"
                .to_vec()
        }
    );
    assert!(model.shown("f2").contains("tool=\"finish\""));
    assert!(model.shown("e1").contains("beside"));
    // The second user turn followed the first text reply.
    assert!(model.requests[2]
        .messages
        .contains(&Message::User(b"second message".to_vec())));
    // No notice was given: a refused call is a call, and a text reply is a
    // yield.
    let notices: Vec<&Message> = model.requests[4]
        .messages
        .iter()
        .filter(|m| matches!(m, Message::Notice { .. }))
        .collect();
    assert!(notices.is_empty(), "{notices:?}");
    let f = sound(&mut rig, &plan, &run);
    assert!(f.gates.finish_tool.is_empty());
    assert!(f.gates.rows.is_empty(), "{:?}", f.gates.rows);
    assert_eq!(f.user_turns.len(), 2);
    assert_eq!(f.text_yields.len(), 2);
}

/// The same replies under the plan that declares `finish` end the run at
/// the first one: the difference is the plan's, not the loop's.
#[test]
fn the_same_first_reply_under_a_plan_with_finish_ends_the_run() {
    let mut rig = Rig::new("no-finish-contrast");
    let mut p = task_tools_only(parts(), &["second message"]);
    p.tools.insert(0, parts().tools[0].clone());
    p.policy.turns.as_mut().unwrap().no_finish = false;
    let plan = plan(p);
    assert_eq!(&plan.encode()[12..14], &[12, 0]);
    let mut model = HandBuilt::replies(vec![calling(vec![finish("f1", "all done")])]);
    let run = run(&mut rig, &plan, &mut model, &mut Clock::ticking(5));
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    assert_eq!(model.requests.len(), 1);
}

/// With no finish tool the run still ends at the turn budget, at the
/// context stop and at the wall (with its one summary turn, which is not a
/// yield), and each replays.
#[test]
fn a_session_with_no_finish_tool_ends_at_a_budget_the_window_and_the_wall() {
    // The turn budget.
    let mut rig = Rig::new("no-finish-turns");
    let mut p = task_tools_only(parts(), &["second message"]);
    p.budget.max_turns = 2;
    let plan_turns = plan(p);
    let mut model = HandBuilt::replies(vec![
        calling(vec![echo("c1", "one")]),
        calling(vec![echo("c2", "two")]),
    ]);
    let run_turns = run(&mut rig, &plan_turns, &mut model, &mut Clock::ticking(10));
    assert_eq!(run_turns.outcome, LoopOutcome::TurnLimit);
    assert_eq!(model.requests.len(), 2);
    sound(&mut rig, &plan_turns, &run_turns);

    // The context stop: window 1000 at 900 permille allows 900; the last
    // call used 800 tokens and the next may add 256.
    let mut rig = Rig::new("no-finish-window");
    let plan_window = plan(task_tools_only(parts(), &["second message"]));
    let mut model = HandBuilt::replies(vec![calling_with(vec![echo("c1", "x")], usage(700, 100))]);
    model.window = Some(1000);
    let run_window = run(&mut rig, &plan_window, &mut model, &mut Clock::ticking(10));
    assert_eq!(run_window.outcome, LoopOutcome::ContextWindow);
    assert_eq!(model.requests.len(), 1);
    sound(&mut rig, &plan_window, &run_window);

    // The wall: readings as in the wall test of `agent_loop` (turn 1 start
    // 0, its call 0, turn 2 start 750, its call 760, turn 3 start 1000).
    let mut rig = Rig::new("no-finish-wall");
    let mut p = task_tools_only(parts(), &["second message"]);
    p.budget.wall_millis = 1000;
    p.budget.warn_remaining_millis = 300;
    let plan_wall = plan(p);
    let mut model = HandBuilt::replies(vec![
        calling(vec![echo("c1", "a")]),
        calling(vec![echo("c2", "b")]),
        say("here is where I got to"),
    ]);
    let run_wall = run(
        &mut rig,
        &plan_wall,
        &mut model,
        &mut Clock::at(&[0, 0, 750, 760, 1000]),
    );
    assert_eq!(run_wall.outcome, LoopOutcome::TimeBudget);
    // The summary reply was not a yield: the second turn was never asked
    // for.
    let f = sound(&mut rig, &plan_wall, &run_wall);
    assert_eq!(f.user_turns.len(), 1);
    assert!(f.text_yields.is_empty());
}

/// A reset under a plan with no finish tool: the report's gate line says
/// there is no gate and names no finish tool, the readback is taken, a
/// reply with no call while it is due is idle, and the session then runs
/// to its last user turn.
#[test]
fn a_reset_report_of_a_plan_with_no_finish_tool_names_none() {
    let mut rig = Rig::new("no-finish-reset");
    let plan = plan(task_tools_only(
        with_reset(parts(), 500, 100, 2),
        &["second message"],
    ));
    assert_eq!(&plan.encode()[12..14], &[17, 0]);
    let mut model = HandBuilt::replies(vec![
        big(vec![echo("e1", "x")]),
        say("not now"),
        calling(vec![restate("r1", GOAL, "", "")]),
        say("answer one"),
        say("answer two"),
    ]);
    let run = run(&mut rig, &plan, &mut model, &mut Clock::ticking(5));
    assert_eq!(run.outcome, LoopOutcome::TurnsDone, "{:?}", run.faults);
    let resets = resets_of(&run);
    assert_eq!(resets.len(), 1);
    let report = String::from_utf8(get(&rig, &resets[0].text)).unwrap();
    assert!(
        report.contains(
            "== gate table: no gate: the session ends when the user's turns end (0 attempts)\n"
        ),
        "{report}"
    );
    assert!(!report.contains("finish"), "{report}");
    // The request after the reset: the system text and the report, and the
    // tools the plan declares.
    let sent = &model.requests[1];
    assert_eq!(
        sent.messages[1],
        Message::Notice {
            role: NoticeRole::Reset(1),
            text: report.clone().into_bytes(),
        }
    );
    assert!(sent.tools.iter().all(|t| t.name != b"finish"));
    // The reply with no call while the readback was due was idle.
    let idle = model.requests[2].messages.iter().any(|m| {
        matches!(
            m,
            Message::Notice {
                role: NoticeRole::IdleContinue,
                ..
            }
        )
    });
    assert!(idle, "{:?}", model.requests[2].messages);
    let d = dispositions(&run);
    assert!(matches!(d[1], Disposition::Restated { .. }), "{:?}", d[1]);
    let f = sound(&mut rig, &plan, &run);
    assert!(f.gates.finish_tool.is_empty());
    assert_eq!(f.user_turns.len(), 2);

    // The same run under the plan with a finish tool names it on that line.
    let mut rig = Rig::new("no-finish-reset-contrast");
    let mut p = task_tools_only(with_reset(parts(), 500, 100, 2), &["second message"]);
    p.tools.insert(0, parts().tools[0].clone());
    p.policy.turns.as_mut().unwrap().no_finish = false;
    let with_finish = super::agent_kit::plan(p);
    let mut model = HandBuilt::replies(vec![
        big(vec![echo("e1", "x")]),
        calling(vec![restate("r1", GOAL, "", "")]),
        say("answer one"),
        say("answer two"),
    ]);
    let run = self::run(&mut rig, &with_finish, &mut model, &mut Clock::ticking(5));
    let report = String::from_utf8(get(&rig, &resets_of(&run)[0].text)).unwrap();
    assert!(
        report.contains("== gate table: finish tool \"finish\", no verifier: a finish is a claim, not judged (0 attempts)\n"),
        "{report}"
    );
}
