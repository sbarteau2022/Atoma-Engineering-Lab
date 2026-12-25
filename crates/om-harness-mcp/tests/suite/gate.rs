//! The capability gate and the receipts of tool calls, through the agent
//! loop, a real engine, a real `ToolExecutor` and a real server process. The
//! model's replies are hand-built protocol cases (see `common`).
//!
//! Provenance: written in this repository (first added in commit 39f8f03,
//! 2026-12-13, "Harness: capability gate at dispatch, tool packets, MCP stdio
//! executor"). Since 2026-12-25 on the agent loop, which is what programs run
//! (crate audit HAR-6; `evidence/crate-audit/om-harness/har6-tests.txt`).

use crate::common::*;
use om_harness::ir::harness::{Dispatch, Ended, GrantUse, RefusalKind};
use om_harness::ir::harness_loop::{Disposition, EntryKind, ToolTarget};
use om_harness::{
    replay_loop, Engine, Executor, FaultSite, LoopRun, ProcessConfig, ProcessExecutor, ToolExecutor,
};
use om_harness_mcp::{mcp_tool_id, McpClient};
use om_ir::digest::Digest32;
use std::time::{Duration, Instant};

/// The refusal at the gate that call `at` got; it names no grant use.
fn gated(run: &LoopRun, at: usize) -> RefusalKind {
    match dispositions(run)[at].clone() {
        Disposition::Gated {
            kind,
            dispatch: Dispatch::Tool { grant: None, .. },
        } => kind,
        other => panic!("not gated: {other:?}"),
    }
}

/// Call `at` ran: how it ended, its output's digest and length, and the
/// call's number under its grant.
fn ran(run: &LoopRun, at: usize) -> (Ended, Digest32, u64, u32) {
    match dispositions(run)[at].clone() {
        Disposition::Ran {
            dispatch: Dispatch::Tool { grant: Some(g), .. },
            ended,
            output,
            output_len,
            ..
        } => (ended, output, output_len, g.ordinal),
        other => panic!("not a granted call that ran: {other:?}"),
    }
}

#[test]
fn a_call_under_a_grant_runs_and_its_receipt_binds_tool_arguments_executor_and_result() {
    let mut f = fixture("honest");
    let arguments = r#"{"a":1,"k":"x"}"#;
    let plan = f.plan(vec![f.grant("sha256", 3, 10_000, 4096)]);
    let work = TempDir::new("pass");
    let mut store = store(work.path(), "a");
    let call = asks(
        "sha256",
        &[
            ("a", om_harness::ir::harness_loop::ArgValue::Int(1)),
            ("k", text("x")),
        ],
        arguments,
    );
    let run = run(&f.engine(), &plan, vec![vec![call]], &mut store);

    let result_bytes = result_span(&f.rig.tee_lines()[2]);
    // The server hashed the argument bytes the plan's call held.
    let expected = hex_of(&sha(arguments.as_bytes()).0);
    assert!(String::from_utf8(result_bytes.clone())
        .unwrap()
        .contains(&expected));

    let Disposition::Ran {
        dispatch,
        executor,
        ended,
        output,
        output_len,
    } = dispositions(&run)[0]
    else {
        panic!("{:?}", dispositions(&run)[0]);
    };
    // Write-ahead: the intent is before the receipt in the chain and says
    // the same.
    let kinds = kinds(&run);
    let intent_at = kinds
        .iter()
        .position(|k| matches!(k, EntryKind::Intent { .. }))
        .unwrap();
    let turn_at = kinds
        .iter()
        .position(|k| matches!(k, EntryKind::Turn(_)))
        .unwrap();
    assert!(intent_at < turn_at);
    assert_eq!(
        kinds[intent_at],
        EntryKind::Intent {
            turn: 1,
            call: 0,
            executor: f.identity,
            dispatch,
            args: sha(arguments.as_bytes()),
        }
    );
    assert_eq!(executor, f.identity);
    assert_eq!(
        dispatch,
        Dispatch::Tool {
            tool: f.id("sha256"),
            args: sha(arguments.as_bytes()),
            args_len: arguments.len() as u64,
            grant: Some(GrantUse {
                capability: 0,
                ordinal: 1
            }),
        }
    );
    assert_eq!(ended, Ended::ToolReturned);
    assert_eq!(run.tool_calls, 1);
    // The digest and length are the harness's own, over the bytes it received.
    assert_eq!(output, sha(&result_bytes));
    assert_eq!(output_len, result_bytes.len() as u64);
}

#[test]
fn a_tool_call_with_no_grant_is_refused_and_the_server_is_never_called() {
    let mut f = fixture("honest");
    let plan = f.plan(vec![]); // no capability at all
    let work = TempDir::new("nogrant");
    let run = run(
        &f.engine(),
        &plan,
        vec![vec![hash(1)]],
        &mut store(work.path(), "a"),
    );
    assert_eq!(gated(&run, 0), RefusalKind::NoGrant);
    assert_eq!(run.tool_calls, 0);
    // A refused call has no intent: nothing was about to be asked.
    assert_eq!(intents(&run), 0);
    assert_eq!(f.rig.tee_lines().len(), 2);
}

#[test]
fn a_grant_for_an_executor_that_is_not_attached_is_refused() {
    let mut f = fixture("honest");
    let mut grant = f.grant("sha256", 1, 10_000, 4096);
    grant.executor = sha(b"some other executor");
    let plan = f.plan(vec![grant]);
    let work = TempDir::new("notattached");
    let run = run(
        &f.engine(),
        &plan,
        vec![vec![hash(1)]],
        &mut store(work.path(), "a"),
    );
    assert_eq!(gated(&run, 0), RefusalKind::ExecutorNotAttached);
    assert_eq!(intents(&run), 0);
    assert_eq!(f.rig.tee_lines().len(), 2);
}

#[test]
fn a_grant_for_a_tool_the_executor_did_not_list_is_refused() {
    // The grant names the right executor and the tool `echo` with a schema
    // the server never declared.
    let mut f = fixture("honest");
    let mut grant = f.grant("echo", 1, 10_000, 4096);
    grant.tool = mcp_tool_id("echo", br#"{"type":"object"}"#).unwrap();
    let mut parts = f.parts(vec![grant]);
    let offered = parts
        .tools
        .iter_mut()
        .find(|t| t.offer.name == b"echo")
        .unwrap();
    offered.target = ToolTarget::Tool(grant.tool);
    let plan = om_harness::ir::harness_loop::LoopPlan::new(parts).unwrap();
    let work = TempDir::new("notoffered");
    let run = run(
        &f.engine(),
        &plan,
        vec![vec![echo("hi")]],
        &mut store(work.path(), "a"),
    );
    assert_eq!(gated(&run, 0), RefusalKind::ToolNotOffered);
    assert_eq!(f.rig.tee_lines().len(), 2);
}

#[test]
fn a_grants_calls_are_counted_in_the_receipts_and_the_call_after_the_last_is_refused() {
    let mut f = fixture("honest");
    let plan = f.plan(vec![f.grant("echo", 2, 10_000, 4096)]);
    let work = TempDir::new("exhaust");
    let run = run(
        &f.engine(),
        &plan,
        vec![vec![echo("1"), echo("2")], vec![echo("3")]],
        &mut store(work.path(), "a"),
    );
    assert_eq!(ran(&run, 0).3, 1);
    assert_eq!(ran(&run, 1).3, 2);
    assert_eq!(gated(&run, 2), RefusalKind::GrantExhausted);
    // Two calls reached the server (2 handshake lines and 2 answers).
    assert_eq!(f.rig.tee_lines().len(), 4);
    assert_eq!(intents(&run), 2);
    assert_eq!(run.tool_calls, 2);
}

#[test]
fn the_wall_bound_is_the_smaller_of_the_time_left_and_the_grant_s_and_a_timeout_is_a_receipt() {
    for (run_wall, grant_wall) in [(60_000u64, 400u64), (400, 20_000)] {
        let mut f = fixture("honest");
        let mut parts = f.parts(vec![f.grant("sleep", 1, grant_wall, 4096)]);
        parts.budget.wall_millis = run_wall;
        parts.budget.warn_remaining_millis = 1;
        let plan = om_harness::ir::harness_loop::LoopPlan::new(parts).unwrap();
        let work = TempDir::new("wall");
        let started = Instant::now();
        let run = run(
            &f.engine(),
            &plan,
            vec![vec![sleep(5000)]],
            &mut store(work.path(), "a"),
        );
        assert!(
            started.elapsed() < Duration::from_secs(4),
            "{:?}",
            started.elapsed()
        );
        assert_eq!(ran(&run, 0).0, Ended::TimedOut);
        assert_eq!(run.tool_calls, 1);
        assert_eq!(intents(&run), 1);
        assert!(gone_within(f.rig.pid(), Duration::from_secs(3)));
    }
}

#[test]
fn the_grants_output_bound_is_enforced_and_recorded() {
    let mut f = fixture("honest");
    let plan = f.plan(vec![f.grant("echo", 1, 10_000, 1000)]);
    let work = TempDir::new("outbound");
    let run = run(
        &f.engine(),
        &plan,
        vec![vec![echo(&"x".repeat(5000))]],
        &mut store(work.path(), "a"),
    );
    let (ended, output, len, _) = ran(&run, 0);
    assert_eq!(ended, Ended::OutputLimit);
    assert_eq!((output, len), (sha(b""), 0));
}

#[test]
fn a_tool_that_flags_an_error_is_a_failed_call_whose_bytes_are_kept() {
    let mut f = fixture("honest");
    let plan = f.plan(vec![f.grant("fail", 1, 10_000, 4096)]);
    let work = TempDir::new("toolfail");
    let run = run(
        &f.engine(),
        &plan,
        vec![vec![fail()]],
        &mut store(work.path(), "a"),
    );
    let (ended, output, ..) = ran(&run, 0);
    assert_eq!(ended, Ended::ToolFailed);
    assert_eq!(output, sha(&result_span(&f.rig.tee_lines()[2])));
}

#[test]
fn a_json_rpc_error_is_a_failed_call() {
    let mut f = fixture("rpc-error");
    let plan = f.plan(vec![f.grant("echo", 1, 10_000, 4096)]);
    let work = TempDir::new("rpcerr");
    let run = run(
        &f.engine(),
        &plan,
        vec![vec![echo("x")]],
        &mut store(work.path(), "a"),
    );
    assert_eq!(ran(&run, 0).0, Ended::ToolFailed);
}

#[test]
fn a_protocol_fault_is_a_failure_of_an_executor_that_was_asked_and_ends_the_session() {
    let mut f = fixture("wrong-id");
    let plan = f.plan(vec![f.grant("echo", 5, 10_000, 4096)]);
    let work = TempDir::new("fault");
    let mut store = store(work.path(), "a");
    let run = run(
        &f.engine(),
        &plan,
        vec![vec![echo("1"), echo("2")]],
        &mut store,
    );
    for at in [0usize, 1] {
        // The executor was asked, so its identity and the call are recorded.
        let Disposition::ExecutorFailed {
            dispatch: Dispatch::Tool { grant: Some(g), .. },
            executor,
        } = dispositions(&run)[at]
        else {
            panic!("{:?}", dispositions(&run)[at]);
        };
        assert_eq!(executor, f.identity);
        assert_eq!(g.ordinal, at as u32 + 1);
        assert_eq!(run.faults[at].site, FaultSite::ToolCall { call: at as u32 });
    }
    let first = &run.faults[0].text;
    assert!(first.contains("not the outstanding request"), "{first}");
    assert!(
        first.contains(&format!("stream_offset={}", f.rig.line_start(3))),
        "{first}"
    );
    let second = &run.faults[1].text;
    assert!(second.contains("the session has ended"), "{second}");
    assert_eq!(run.tool_calls, 2);
    assert_eq!(intents(&run), 2);
    assert!(gone_within(f.rig.pid(), Duration::from_secs(3)));
    replay_loop(&plan, &run.log, &mut store).unwrap();
}

#[test]
fn a_server_s_claim_about_digests_is_not_what_the_receipt_holds() {
    let mut f = fixture("lies-digest");
    let claimed = Digest32([0xcd; 32]);
    let plan = f.plan(vec![f.grant("sha256", 1, 10_000, 4096)]);
    let work = TempDir::new("lie");
    let run = run(
        &f.engine(),
        &plan,
        vec![vec![hash(1)]],
        &mut store(work.path(), "a"),
    );
    let real = result_span(&f.rig.tee_lines()[2]);
    // The lie did reach the harness.
    assert!(String::from_utf8(real.clone())
        .unwrap()
        .contains(&hex_of(&claimed.0)));
    let (_, output, len, _) = ran(&run, 0);
    assert_eq!((output, len), (sha(&real), real.len() as u64));
    assert_ne!(output, claimed);
}

#[test]
fn g_har_1_with_no_executor_attached_no_tool_call_is_made_and_the_finish_is_a_claim() {
    // The plan holds a perfectly good grant and the server is up.
    let f = fixture("honest");
    let plan = f.plan(vec![f.grant("sha256", 1, 10_000, 4096)]);
    let work = TempDir::new("noexec");
    let run = run(
        &Engine::without_executor(),
        &plan,
        vec![vec![hash(1)]],
        &mut store(work.path(), "a"),
    );
    assert_eq!(gated(&run, 0), RefusalKind::ExecutorNotAttached);
    assert!(matches!(
        dispositions(&run)[1],
        Disposition::Finished { pass: None, .. }
    ));
    assert_eq!((run.tool_calls, intents(&run)), (0, 0));
    // The server the fixture started was never called.
    assert_eq!(f.rig.tee_lines().len(), 2);
}

#[test]
fn an_engine_with_only_a_tool_executor_cannot_run_a_process() {
    let mut f = fixture("honest");
    let plan = f.plan(vec![]);
    let work = TempDir::new("noproc");
    let run = run(
        &f.engine(),
        &plan,
        vec![vec![shell("printf hi")]],
        &mut store(work.path(), "a"),
    );
    assert!(matches!(
        dispositions(&run)[0],
        Disposition::Gated {
            kind: RefusalKind::ExecutorNotAttached,
            dispatch: Dispatch::Process
        }
    ));
    assert_eq!(intents(&run), 0);
}

#[test]
fn processes_need_no_grant_and_run_beside_tool_calls_that_do() {
    let mut f = fixture("honest");
    let work = TempDir::new("mixed");
    let plan = f.plan(vec![f.grant("echo", 1, 10_000, 4096)]);
    let engine = Engine::with_executor(process_executor(work.path()))
        .attach(f.executor.take().unwrap())
        .unwrap();
    let run = run(
        &engine,
        &plan,
        vec![vec![shell("printf hi"), echo("yo")]],
        &mut store(work.path(), "a"),
    );
    let Disposition::Ran {
        dispatch: Dispatch::Process,
        executor,
        output,
        ..
    } = dispositions(&run)[0]
    else {
        panic!("{:?}", dispositions(&run)[0]);
    };
    assert_eq!(executor, process_executor(work.path()).identity());
    assert_ne!(executor, f.identity);
    assert_eq!(output, sha(b"hi"));
    assert!(matches!(
        dispositions(&run)[1],
        Disposition::Ran { dispatch: Dispatch::Tool { .. }, executor, .. } if executor == f.identity
    ));
}

#[test]
fn attach_refuses_a_second_executor_with_an_identity_already_held_and_a_second_process_executor() {
    let work = TempDir::new("attach");
    let a = fixture("honest");
    let rig_b = Rig::new("honest-b");
    // The same configuration in another directory is another identity; the
    // same configuration in the same directory is the same identity.
    let same = McpClient::start(a.rig.config("honest")).unwrap();
    let engine = Engine::without_executor()
        .attach(ToolExecutor::new(McpClient::start(a.rig.config("honest")).unwrap()).unwrap())
        .unwrap();
    let text = message(
        engine
            .attach(ToolExecutor::new(same).unwrap())
            .err()
            .expect("refused"),
    );
    assert!(text.contains("already attached"), "{text}");
    assert!(text.contains(&format!("identity={}", a.identity)), "{text}");

    let other = ToolExecutor::new(rig_b.start("honest")).unwrap();
    assert_ne!(other.identity(), a.identity);

    let engine = Engine::with_executor(process_executor(work.path()));
    let other_process = ProcessExecutor::new(ProcessConfig {
        working_dir: work.path().to_path_buf(),
        env: Vec::new(),
        max_output_bytes: 1 << 19,
    })
    .unwrap();
    assert_ne!(
        other_process.identity(),
        process_executor(work.path()).identity()
    );
    let text = message(engine.attach(other_process).err().expect("refused"));
    assert!(
        text.contains("process executor is already attached"),
        "{text}"
    );
}
