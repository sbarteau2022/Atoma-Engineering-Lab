//! The capability gate and the receipts of tool calls, through the real
//! engine, a real `ToolExecutor` and a real server process.
//!
//! Provenance: written in this repository (first added in commit 39f8f03,
//! 2026-12-13, "Harness: capability gate at dispatch, tool packets, MCP stdio
//! executor").

use crate::common::*;
use om_harness::ir::harness::{
    Dispatch, Ended, GrantUse, JudgeKind, Outcome, RefusalKind, Termination, Verdict,
};
use om_harness::{
    Engine, Escalation, Executor, PacketReport, ProcessConfig, ProcessExecutor, ToolExecutor,
};
use om_harness_mcp::{mcp_tool_id, McpClient};
use std::time::{Duration, Instant};

const EMPTY_SHA: [u8; 32] = [
    0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f, 0xb9, 0x24,
    0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b, 0x78, 0x52, 0xb8, 0x55,
];

#[test]
fn a_call_under_a_grant_passes_and_its_receipt_binds_tool_arguments_executor_and_result() {
    let mut f = fixture("honest");
    let arguments = r#"{"a":1,"b":[true,"x"]}"#;
    let expected = hex_of(&sha(arguments.as_bytes()).0);
    let plan = plan_with(
        vec![f.packet("hash", &[], "sha256", arguments, vec![contains(&expected)])],
        vec![f.grant("sha256", 3, 10_000, 4096)],
    );
    let work = TempDir::new("pass");
    let report = run(&f.engine(), &plan, work.path(), "a");
    assert!(report.passed_all(), "{:?}", report.packets());

    let result_bytes = result_span(&f.rig.tee_lines()[2]);
    let log = report.log();
    assert_eq!(log.attempts().len(), 1);
    assert_eq!(log.receipts().len(), 1);
    let attempt = log.attempts()[0].body();
    let receipt = log.receipts()[0].body();

    // Write-ahead: the attempt is first in the chain and the receipt links to it.
    assert_eq!(attempt.seq, 0);
    assert_eq!(receipt.seq, 1);
    assert_eq!(receipt.prev, log.attempts()[0].digest());
    assert_eq!(attempt.executor, f.identity);
    assert_eq!(receipt.executor, f.identity);
    assert_eq!(attempt.dispatch, receipt.dispatch);

    let Dispatch::Tool {
        tool,
        args,
        args_len,
        grant,
    } = receipt.dispatch
    else {
        panic!("not a tool dispatch");
    };
    assert_eq!(tool, f.id("sha256"));
    assert_eq!(args, sha(arguments.as_bytes()));
    assert_eq!(args_len, arguments.len() as u64);
    assert_eq!(
        grant,
        Some(GrantUse {
            capability: 0,
            ordinal: 1
        })
    );
    assert_eq!(receipt.termination, Termination::Ran(Ended::ToolReturned));
    assert_eq!(receipt.outcome, Outcome::Pass);
    assert_eq!(receipt.tool_calls_used, 1);
    assert_eq!(receipt.refusal, None);
    // The digest and length are the harness's own, over the bytes it received.
    assert_eq!(receipt.output, sha(&result_bytes));
    assert_eq!(receipt.output_len, result_bytes.len() as u64);
}

#[test]
fn a_tool_packet_with_no_grant_gets_a_refused_receipt_that_names_the_missing_grant() {
    let mut f = fixture("honest");
    let plan = plan_with(
        vec![f.packet("hash", &[], "sha256", "{}", vec![contains("a")])],
        vec![], // no capability at all
    );
    let work = TempDir::new("nogrant");
    let report = run(&f.engine(), &plan, work.path(), "a");

    let PacketReport::Escalated { receipt, cause } = &report.packets()[0] else {
        panic!("{:?}", report.packets()[0]);
    };
    let Escalation::GateRefused { kind, error } = cause else {
        panic!("{cause:?}");
    };
    assert_eq!(*kind, RefusalKind::NoGrant);
    let text = error.to_string();
    assert!(
        text.contains(&format!("name:{}", f.id("sha256").name)),
        "{text}"
    );
    assert!(
        text.contains(&format!("schema:{}", f.id("sha256").schema)),
        "{text}"
    );
    assert!(
        text.contains("no capability in the plan grants this tool"),
        "{text}"
    );
    assert!(text.contains("packet=0"), "{text}");
    assert!(text.contains("grants=0"), "{text}");

    let body = report.log().receipts()[*receipt].body();
    assert_eq!(body.termination, Termination::Refused);
    assert_eq!(body.outcome, Outcome::Escalate);
    assert_eq!(body.refusal, Some(RefusalKind::NoGrant));
    assert_eq!(body.executor, om_ir::digest::Digest32::ZERO);
    assert_eq!(body.tool_calls_used, 0);
    assert_eq!(body.output_len, 0);
    assert!(matches!(body.dispatch, Dispatch::Tool { grant: None, .. }));
    // A refused call has no attempt record: nothing was about to be asked.
    assert!(report.log().attempts().is_empty());
    // And the server was never called.
    assert_eq!(f.rig.tee_lines().len(), 2);
}

#[test]
fn a_grant_for_an_executor_that_is_not_attached_is_refused() {
    let mut f = fixture("honest");
    let mut grant = f.grant("sha256", 1, 10_000, 4096);
    grant.executor = sha(b"some other executor");
    let plan = plan_with(
        vec![f.packet("hash", &[], "sha256", "{}", vec![contains("a")])],
        vec![grant],
    );
    let work = TempDir::new("notattached");
    let report = run(&f.engine(), &plan, work.path(), "a");
    let PacketReport::Escalated { receipt, cause } = &report.packets()[0] else {
        panic!("{:?}", report.packets()[0]);
    };
    assert!(matches!(
        cause,
        Escalation::GateRefused {
            kind: RefusalKind::ExecutorNotAttached,
            ..
        }
    ));
    let body = report.log().receipts()[*receipt].body();
    assert_eq!(body.refusal, Some(RefusalKind::ExecutorNotAttached));
    assert_eq!(body.termination, Termination::Refused);
    assert_eq!(f.rig.tee_lines().len(), 2);
}

#[test]
fn a_grant_for_a_tool_the_executor_did_not_list_is_refused() {
    // The grant names the right executor and the tool `echo` with a schema
    // the server never declared.
    let mut f = fixture("honest");
    let mut grant = f.grant("echo", 1, 10_000, 4096);
    grant.tool = mcp_tool_id("echo", br#"{"type":"object"}"#).unwrap();
    let packet = tool_packet(
        "echo",
        &[],
        grant.tool,
        r#"{"text":"hi"}"#,
        vec![contains("hi")],
        10_000,
    );
    let plan = plan_with(vec![packet], vec![grant]);
    let work = TempDir::new("notoffered");
    let report = run(&f.engine(), &plan, work.path(), "a");
    let PacketReport::Escalated { receipt, cause } = &report.packets()[0] else {
        panic!("{:?}", report.packets()[0]);
    };
    assert!(matches!(
        cause,
        Escalation::GateRefused {
            kind: RefusalKind::ToolNotOffered,
            ..
        }
    ));
    assert_eq!(
        report.log().receipts()[*receipt].body().refusal,
        Some(RefusalKind::ToolNotOffered)
    );
    assert_eq!(f.rig.tee_lines().len(), 2);
}

#[test]
fn a_grants_calls_are_counted_in_the_receipts_and_the_call_after_the_last_is_refused() {
    let mut f = fixture("honest");
    let plan = plan_with(
        vec![
            f.packet("one", &[], "echo", r#"{"text":"1"}"#, vec![contains("1")]),
            f.packet("two", &[], "echo", r#"{"text":"2"}"#, vec![contains("2")]),
            f.packet("three", &[], "echo", r#"{"text":"3"}"#, vec![contains("3")]),
        ],
        vec![f.grant("echo", 2, 10_000, 4096)],
    );
    let work = TempDir::new("exhaust");
    let report = run(&f.engine(), &plan, work.path(), "a");
    assert!(matches!(report.packets()[0], PacketReport::Passed { .. }));
    assert!(matches!(report.packets()[1], PacketReport::Passed { .. }));
    let PacketReport::Escalated { receipt, cause } = &report.packets()[2] else {
        panic!("{:?}", report.packets()[2]);
    };
    assert!(matches!(
        cause,
        Escalation::GateRefused {
            kind: RefusalKind::GrantExhausted,
            ..
        }
    ));
    let receipts = report.log().receipts();
    for (at, ordinal) in [(0usize, 1u32), (1, 2)] {
        let Dispatch::Tool { grant, .. } = receipts[at].body().dispatch else {
            panic!();
        };
        assert_eq!(grant.unwrap().ordinal, ordinal);
        assert_eq!(receipts[at].body().tool_calls_used, 1);
    }
    let refused = receipts[*receipt].body();
    assert_eq!(refused.refusal, Some(RefusalKind::GrantExhausted));
    assert_eq!(refused.tool_calls_used, 0);
    // Two calls reached the server (2 handshake lines and 2 answers).
    assert_eq!(f.rig.tee_lines().len(), 4);
    assert_eq!(report.log().attempts().len(), 2);
}

#[test]
fn a_grants_calls_stay_spent_across_a_resume_with_a_new_server() {
    // The grant allows two calls. Run 1 spends both (a failing call and a
    // passing one) and the third packet is refused. The resume starts a new
    // server process; the chain remembers, so the failing call cannot be
    // retried: its second try would be the third call.
    let mut f = fixture("honest");
    let plan = |f: &Fixture| {
        plan_with(
            vec![
                f.packet("fails", &[], "fail", "{}", vec![contains("failed")]),
                f.packet(
                    "passes",
                    &[],
                    "echo",
                    r#"{"text":"ok"}"#,
                    vec![contains("ok")],
                ),
            ],
            vec![
                f.grant("fail", 1, 10_000, 4096),
                f.grant("echo", 5, 10_000, 4096),
            ],
        )
    };
    let first_plan = plan(&f);
    let work = TempDir::new("resume");
    let report = run(&f.engine(), &first_plan, work.path(), "a");
    assert!(matches!(report.packets()[0], PacketReport::Failed { .. }));
    assert!(matches!(report.packets()[1], PacketReport::Passed { .. }));
    let prior = report.log().clone();

    // The same configuration in the same directory: another process, the
    // same identity, so the same plan digest and the same grants.
    let before = f.rig.tee_lines().len();
    let mut g = f.respawn("honest");
    assert_eq!(g.identity, f.identity);
    let mut store = store(work.path(), "a");
    let again = g.engine().resume(&first_plan, &prior, &mut store).unwrap();
    // `passes` is carried (its receipt checks against the stored output);
    // `fails` runs again and is refused, its one call being spent.
    assert!(
        matches!(again.packets()[1], PacketReport::Carried { .. }),
        "{:?}",
        again.packets()
    );
    let PacketReport::Escalated { receipt, cause } = &again.packets()[0] else {
        panic!("{:?}", again.packets()[0]);
    };
    assert!(matches!(
        cause,
        Escalation::GateRefused {
            kind: RefusalKind::GrantExhausted,
            ..
        }
    ));
    assert_eq!(
        again.log().receipts()[*receipt].body().refusal,
        Some(RefusalKind::GrantExhausted)
    );
    // The new server answered its handshake and was never asked to call
    // anything.
    assert_eq!(g.rig.tee_lines().len(), before + 2);
}

#[test]
fn the_wall_bound_is_the_smaller_of_the_packet_s_and_the_grant_s_and_a_timeout_is_a_receipt() {
    for (packet_wall, grant_wall) in [(20_000u64, 400u64), (400, 20_000)] {
        let mut f = fixture("honest");
        let packet = tool_packet(
            "slow",
            &[],
            f.id("sleep"),
            r#"{"ms":5000}"#,
            vec![contains("slept")],
            packet_wall,
        );
        let plan = plan_with(vec![packet], vec![f.grant("sleep", 1, grant_wall, 4096)]);
        let work = TempDir::new("wall");
        let started = Instant::now();
        let report = run(&f.engine(), &plan, work.path(), "a");
        assert!(
            started.elapsed() < Duration::from_secs(4),
            "{:?}",
            started.elapsed()
        );
        let PacketReport::Failed { receipt } = &report.packets()[0] else {
            panic!("{:?}", report.packets()[0]);
        };
        let body = report.log().receipts()[*receipt].body();
        assert_eq!(body.termination, Termination::Ran(Ended::TimedOut));
        assert_eq!(body.outcome, Outcome::Fail);
        assert_eq!(body.tool_calls_used, 1);
        assert_eq!(body.executor, f.identity);
        // Judges never pass a timed-out call, whatever its bytes.
        assert!(body.judges.iter().all(|j| j.verdict == Verdict::Fail));
        assert_eq!(report.log().attempts().len(), 1);
        assert!(gone_within(f.rig.pid(), Duration::from_secs(3)));
    }
}

#[test]
fn the_grants_output_bound_is_enforced_and_recorded() {
    let mut f = fixture("honest");
    let big = format!("{{\"text\":\"{}\"}}", "x".repeat(5000));
    let plan = plan_with(
        vec![f.packet("big", &[], "echo", &big, vec![contains("x")])],
        vec![f.grant("echo", 1, 10_000, 1000)],
    );
    let work = TempDir::new("outbound");
    let report = run(&f.engine(), &plan, work.path(), "a");
    let PacketReport::Failed { receipt } = &report.packets()[0] else {
        panic!("{:?}", report.packets()[0]);
    };
    let body = report.log().receipts()[*receipt].body();
    assert_eq!(body.termination, Termination::Ran(Ended::OutputLimit));
    assert_eq!(body.outcome, Outcome::Fail);
    assert_eq!(body.output_len, 0);
    assert_eq!(body.output.0, EMPTY_SHA);
}

#[test]
fn a_tool_that_flags_an_error_is_a_failed_call_even_if_a_judge_likes_its_bytes() {
    let mut f = fixture("honest");
    let plan = plan_with(
        vec![f.packet(
            "fail",
            &[],
            "fail",
            "{}",
            vec![contains("failed on purpose")],
        )],
        vec![f.grant("fail", 1, 10_000, 4096)],
    );
    let work = TempDir::new("toolfail");
    let report = run(&f.engine(), &plan, work.path(), "a");
    let PacketReport::Failed { receipt } = &report.packets()[0] else {
        panic!("{:?}", report.packets()[0]);
    };
    let body = report.log().receipts()[*receipt].body();
    assert_eq!(body.termination, Termination::Ran(Ended::ToolFailed));
    assert_eq!(body.outcome, Outcome::Fail);
    assert_eq!(body.output, sha(&result_span(&f.rig.tee_lines()[2])));
    assert!(!report.passed_all());
}

#[test]
fn a_json_rpc_error_is_a_failed_call() {
    let mut f = fixture("rpc-error");
    let plan = plan_with(
        vec![f.packet(
            "e",
            &[],
            "echo",
            r#"{"text":"x"}"#,
            vec![contains("exploded")],
        )],
        vec![f.grant("echo", 1, 10_000, 4096)],
    );
    let work = TempDir::new("rpcerr");
    let report = run(&f.engine(), &plan, work.path(), "a");
    let PacketReport::Failed { receipt } = &report.packets()[0] else {
        panic!("{:?}", report.packets()[0]);
    };
    assert_eq!(
        report.log().receipts()[*receipt].body().termination,
        Termination::Ran(Ended::ToolFailed)
    );
}

#[test]
fn a_protocol_fault_is_a_refused_receipt_from_an_executor_that_was_asked_and_ends_the_session() {
    let mut f = fixture("wrong-id");
    let plan = plan_with(
        vec![
            f.packet("one", &[], "echo", r#"{"text":"1"}"#, vec![contains("1")]),
            f.packet("two", &[], "echo", r#"{"text":"2"}"#, vec![contains("2")]),
        ],
        vec![f.grant("echo", 5, 10_000, 4096)],
    );
    let work = TempDir::new("fault");
    let report = run(&f.engine(), &plan, work.path(), "a");
    for (index, expected_ordinal) in [(0usize, 1u32), (1, 2)] {
        let PacketReport::Escalated { receipt, cause } = &report.packets()[index] else {
            panic!("{:?}", report.packets()[index]);
        };
        let Escalation::ExecutorRefused { error } = cause else {
            panic!("{cause:?}");
        };
        let text = error.to_string();
        if index == 0 {
            assert!(text.contains("not the outstanding request"), "{text}");
            assert!(
                text.contains(&format!("stream_offset={}", f.rig.line_start(3))),
                "{text}"
            );
        } else {
            assert!(text.contains("the session has ended"), "{text}");
        }
        let body = report.log().receipts()[*receipt].body();
        assert_eq!(body.termination, Termination::Refused);
        assert_eq!(body.outcome, Outcome::Escalate);
        assert_eq!(body.refusal, Some(RefusalKind::ExecutorFailed));
        // The executor was asked, so its identity and the call are recorded.
        assert_eq!(body.executor, f.identity);
        assert_eq!(body.tool_calls_used, 1);
        let Dispatch::Tool { grant, .. } = body.dispatch else {
            panic!();
        };
        assert_eq!(grant.unwrap().ordinal, expected_ordinal);
    }
    assert_eq!(report.log().attempts().len(), 2);
    assert!(gone_within(f.rig.pid(), Duration::from_secs(3)));
}

#[test]
fn a_server_s_claim_about_digests_is_not_what_the_receipt_holds() {
    let mut f = fixture("lies-digest");
    let claimed = hex_of(&[0xcd; 32]);
    let lie = JudgeKind::OutputDigestEquals(hex_digest(&claimed));
    let plan = plan_with(
        vec![f.packet("lie", &[], "sha256", r#"{"a":1}"#, vec![lie])],
        vec![f.grant("sha256", 1, 10_000, 4096)],
    );
    let work = TempDir::new("lie");
    let report = run(&f.engine(), &plan, work.path(), "a");
    let PacketReport::Failed { receipt } = &report.packets()[0] else {
        panic!("{:?}", report.packets()[0]);
    };
    let body = report.log().receipts()[*receipt].body();
    let real = result_span(&f.rig.tee_lines()[2]);
    assert_eq!(body.output, sha(&real));
    assert_ne!(body.output, hex_digest(&claimed));
    assert_eq!(body.output_len, real.len() as u64);
    assert_eq!(body.judges[0].verdict, Verdict::Fail);
}

fn hex_digest(text: &str) -> om_ir::digest::Digest32 {
    let mut out = [0u8; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap();
    }
    om_ir::digest::Digest32(out)
}

#[test]
fn h_harness_01_with_no_executor_no_tool_packet_can_pass() {
    // G-HAR-1 for plans with tool packets and grants: an engine with no
    // executor mints Escalate receipts only, names the hole, and records no
    // executor identity, even when the plan holds a perfectly good grant.
    let f = fixture("honest");
    let plan = plan_with(
        vec![f.packet("hash", &[], "sha256", "{}", vec![contains("a")])],
        vec![f.grant("sha256", 1, 10_000, 4096)],
    );
    let work = TempDir::new("noexec");
    let report = run(&Engine::without_executor(), &plan, work.path(), "a");
    let PacketReport::Escalated { receipt, cause } = &report.packets()[0] else {
        panic!("{:?}", report.packets()[0]);
    };
    let Escalation::NoExecutor { hole } = cause else {
        panic!("{cause:?}");
    };
    assert_eq!(hole.code(), "H-HARNESS-01");
    let body = report.log().receipts()[*receipt].body();
    assert_eq!(body.outcome, Outcome::Escalate);
    assert_eq!(body.termination, Termination::NotRun);
    assert_eq!(body.executor, om_ir::digest::Digest32::ZERO);
    assert_eq!(body.tool_calls_used, 0);
    assert!(report.log().attempts().is_empty());
    assert!(report
        .log()
        .receipts()
        .iter()
        .all(|r| r.body().outcome != Outcome::Pass));
    assert!(!report.passed_all());
    // The server the fixture started was never called.
    assert_eq!(f.rig.tee_lines().len(), 2);
}

#[test]
fn an_engine_with_only_a_tool_executor_cannot_run_process_packets() {
    let mut f = fixture("honest");
    let plan = plan_with(
        vec![process_packet("p", &[], vec![contains("hi")], "printf hi")],
        vec![],
    );
    let work = TempDir::new("noproc");
    let report = run(&f.engine(), &plan, work.path(), "a");
    let PacketReport::Escalated { receipt, cause } = &report.packets()[0] else {
        panic!("{:?}", report.packets()[0]);
    };
    assert!(matches!(cause, Escalation::NoExecutor { .. }), "{cause:?}");
    assert_eq!(
        report.log().receipts()[*receipt].body().executor,
        om_ir::digest::Digest32::ZERO
    );
}

#[test]
fn process_packets_need_no_grant_and_run_beside_tool_packets_that_do() {
    let mut f = fixture("honest");
    let work = TempDir::new("mixed");
    let plan = plan_with(
        vec![
            process_packet("proc", &[], vec![contains("hi")], "printf hi"),
            f.packet(
                "tool",
                &[0],
                "echo",
                r#"{"text":"yo"}"#,
                vec![contains("yo")],
            ),
        ],
        vec![f.grant("echo", 1, 10_000, 4096)],
    );
    let engine = Engine::with_executor(process_executor(work.path()))
        .attach(f.executor.take().unwrap())
        .unwrap();
    let report = run(&engine, &plan, work.path(), "a");
    assert!(report.passed_all(), "{:?}", report.packets());
    let receipts = report.log().receipts();
    assert!(matches!(receipts[0].body().dispatch, Dispatch::Process));
    assert_ne!(receipts[0].body().executor, f.identity);
    assert!(matches!(receipts[1].body().dispatch, Dispatch::Tool { .. }));
    assert_eq!(receipts[1].body().executor, f.identity);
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

#[test]
fn a_packet_whose_judge_fails_the_result_fails_and_one_whose_judge_matches_passes() {
    let mut f = fixture("honest");
    let plan = plan_with(
        vec![
            f.packet(
                "right",
                &[],
                "echo",
                r#"{"text":"abc"}"#,
                vec![contains("abc")],
            ),
            f.packet(
                "wrong",
                &[],
                "echo",
                r#"{"text":"abc"}"#,
                vec![JudgeKind::OutputLengthWithin { lo: 0, hi: 5 }],
            ),
        ],
        vec![f.grant("echo", 2, 10_000, 4096)],
    );
    let work = TempDir::new("judges");
    let report = run(&f.engine(), &plan, work.path(), "a");
    assert!(matches!(report.packets()[0], PacketReport::Passed { .. }));
    assert!(matches!(report.packets()[1], PacketReport::Failed { .. }));
}
