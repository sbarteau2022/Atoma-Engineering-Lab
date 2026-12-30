//! The plan options of `om-loop` (packet HW-1): the context archive, the
//! checker after `finish`, an MCP tool and the campaign judges, each driven
//! through the command as the program it is, against the protocol peer (a
//! conformance fixture, not a model: each test chooses the replies), the
//! real MCP test server, the real process executor and the real checker.
//! And the parity case: what the command writes with no option is what the
//! build before these options wrote, but for the policies added since.
//!
//! Provenance: written in this repository (packet HW-1, 2026-12-18).

use super::common::*;
use om_harness::ir::harness::{Digest32, Dispatch, Ended};
use om_harness::ir::harness_loop::{
    Disposition, EntryKind, InputPoint, LoopPlan, ToolDecl, ToolTarget,
};
use om_harness::{Executor, ModelPort, ProcessConfig, ProcessExecutor};
use om_harness_mcp::{file_sha256, verify_manifest_json};
use om_harness_model::{HttpConfig, HttpModelPort};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn om_loop(peer: &Peer, out: &Path, task: &Path, extra: &[&str]) -> Output {
    Command::new(recorder_path())
        .args(["--endpoint", &peer.base(), "--model", "peer-model", "--out"])
        .arg(out)
        .args(extra)
        .arg(task)
        .output()
        .expect("om-loop did not start")
}

fn task_file(dir: &TempDir, text: &str) -> PathBuf {
    let path = dir.path().join("task.txt");
    std::fs::write(&path, text).unwrap();
    path
}

/// `{"summary": <text>}` as the arguments string of a finish call.
fn finish_args(summary: &[u8]) -> String {
    serde_json::json!({ "summary": std::str::from_utf8(summary).unwrap() }).to_string()
}

fn ph2_case(name: &str) -> Vec<u8> {
    std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../evidence/harness/ph2/cases")
            .join(format!("{name}.json")),
    )
    .unwrap()
}

// ------------------------------------------------------------------ parity

/// The run of the build before HW-1 (`om-loop` built at `2b606f5`), made
/// with the peer script and task kept beside it and the options of the test
/// below (`--context-window 8192 --token-ceiling 100000`), in a scratch
/// directory on the cloud host, 2026-12-18. Its files are copied unchanged.
fn before() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/harness/hw1/defaults-2b606f5")
}

/// The recorded run replays to its own head with this build's loop
/// (`read_run`), and what `om-loop` writes today for the same options and
/// replies differs from it in what was added since and in nothing else: the
/// shell with `pipefail`, typed calls, the live policy and the prefix-stable
/// history. Taken off, they leave the recorded plan; and with the shell's
/// description of then every request is the recorded one byte for byte (the
/// calls all parse and no notice is given).
#[test]
fn the_run_of_the_build_before_replays_and_today_s_differs_in_what_was_added_since() {
    let before = before();
    let script = std::fs::read_to_string(before.join("peer-script.txt")).unwrap();
    let lines: Vec<&str> = script.lines().collect();
    let peer = Peer::start(&lines);
    let dir = TempDir::new("hw1-parity");
    let task = dir.path().join("task.txt");
    std::fs::copy(before.join("task.txt"), &task).unwrap();
    let out = dir.path().join("run");
    ok(&om_loop(
        &peer,
        &out,
        &task,
        &[
            "--context-window",
            "8192",
            "--token-ceiling",
            "100000",
            // The build before sent no lane (packet SC-3 added it).
            "--no-lane",
            "--unjailed-shell",
        ],
    ));
    let (plan_before, log_before) = read_run(&before);
    let (plan_now, log_now) = read_run(&out);

    let mut parts = as_built_before_typed_calls(&plan_now).parts().clone();
    assert!(parts.policy.prefix_stable && parts.policy.live.is_some());
    parts.policy.live = None;
    parts.policy.prefix_stable = false;
    assert_eq!(LoopPlan::new(parts).unwrap(), plan_before);
    // The default plan has no archive, no checker, no tool beyond the two.
    let parts = plan_now.parts();
    assert!(parts.archive.is_none() && parts.verifier.is_none());
    assert_eq!(parts.tools.len(), 2);
    assert!(parts.capabilities.grants().is_empty());

    // The shells differ in what enrolment reads: whether a check that fails
    // behind a pipe is seen.
    let (shell_now, shell_before) = (
        plan_now.tool(b"shell").unwrap().1.clone(),
        shell_of_before(),
    );
    for (tool, pipefail) in [(&shell_now, true), (&shell_before, false)] {
        let ToolTarget::Process(run) = &tool.target else {
            panic!("the shell is not a process tool");
        };
        assert_eq!(om_harness_model::shell::has_pipefail(run), pipefail);
    }

    // The same exchanges in the same order, and the same requests.
    let names = |of: &Path| -> Vec<String> {
        std::fs::read_to_string(of.join("transcript.sha256"))
            .unwrap()
            .lines()
            .map(|l| l.split_once("  ").unwrap().1.to_string())
            .collect()
    };
    assert_eq!(names(&out), names(&before));
    let words = |tool: &ToolDecl| {
        serde_json::to_string(std::str::from_utf8(&tool.offer.description).unwrap()).unwrap()
    };
    for name in names(&before) {
        let read = |of: &Path| std::fs::read_to_string(of.join("transcript").join(&name)).unwrap();
        let mut now = read(&out);
        if name.ends_with("-request.json") {
            assert_eq!(now.matches(&words(&shell_now)).count(), 1, "{name}");
            now = now.replace(&words(&shell_now), &words(&shell_before));
        }
        assert_eq!(now, read(&before), "{name}");
    }
    // The readings after each model attempt and tool are the hooks every run
    // takes since the tap became the default (packet TAP-ON); the rest of
    // the chain has as many entries as the run before.
    let unhooked = log_now
        .entries()
        .iter()
        .filter(|e| {
            !matches!(
                &e.body().kind,
                EntryKind::Input {
                    point: InputPoint::AfterModel(_) | InputPoint::AfterTool(_),
                    ..
                }
            )
        })
        .count();
    assert!(log_now.entries().len() > unhooked);
    assert_eq!(unhooked, log_before.entries().len());

    // Both layers of the shell's confinement are on the record (findings
    // H-04 and H-05, 2026-12-23), which the build before did not state.
    let text = run_txt(&out);
    assert!(
        text.lines().any(|l| l
            == "shell-confinement: plan-arguments=unconfined os=none (--unjailed-shell) process-tree=ended-with-each-call"),
        "{text}"
    );
    // The two identities in the log are those of this machine's port and
    // paths, computed by the code that always computed them.
    let mut config = HttpConfig::new(&peer.base(), "peer-model");
    config.context_window = Some(8192);
    config.reasoning = true;
    config.typed_calls = true;
    let model = HttpModelPort::connect(config).unwrap().0.identity();
    let process = ProcessExecutor::new(ProcessConfig {
        working_dir: std::fs::canonicalize(&out).unwrap().join("work"),
        env: vec![(b"PATH".to_vec(), b"/usr/bin:/bin:/usr/local/bin".to_vec())],
        max_output_bytes: 1 << 20,
    })
    .unwrap()
    // Finding H-04: om-loop's shell ends each call's process tree, and the
    // executor's identity says so (scheme `-tree-v2`).
    .supervised()
    .unwrap()
    .identity();
    for e in log_now.entries() {
        match &e.body().kind {
            EntryKind::Open { model: m, .. } => assert_eq!(*m, model),
            EntryKind::Intent { executor, .. } => assert_eq!(*executor, process),
            _ => {}
        }
    }
}

// ----------------------------------------------------------------- archive

#[test]
fn the_archive_option_archives_past_the_trigger_and_recall_reads_the_message_back() {
    let peer = Peer::start(&[
        "call\tc1\tshell\t{\"script\":\"echo alpha\"}",
        "call\tc2\tshell\t{\"script\":\"echo beta\"}",
        "call\tc3\trecall\t{\"archive\":1,\"message\":1}",
        "finish-call",
    ]);
    let dir = TempDir::new("hw1-archive");
    let out = dir.path().join("run");
    let result = om_loop(
        &peer,
        &out,
        &task_file(&dir, "Echo two words."),
        &[
            "--context-window",
            "256",
            "--max-output-tokens",
            "32",
            "--tokens-unlimited",
            "--archive-trigger-permille",
            "200",
            "--archive-keep-turns",
            "1",
        ],
    );
    ok(&result);
    let text = run_txt(&out);
    assert!(text.contains("outcome: Finished"), "{text}");
    assert!(text.contains("replay: the same chain"), "{text}");

    let (plan, log) = read_run(&out);
    let policy = plan.parts().archive.as_ref().expect("an archive policy");
    assert_eq!(
        (policy.trigger_permille, policy.keep_recent_turns),
        (200, 1)
    );
    assert!(plan
        .parts()
        .tools
        .iter()
        .any(|t| t.offer.name == b"recall" && t.target == ToolTarget::Recall));

    // The peer reports the same usage for every reply (29 tokens, plus 32
    // asked, past 200 of 256 thousandths), so every turn from the second is
    // past the trigger. At the second nothing is above the floor of one
    // turn; before the third and the fourth request an archive is made.
    let archives: Vec<_> = log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Archive { turn, index, .. } => Some((*turn, *index)),
            _ => None,
        })
        .collect();
    assert_eq!(archives, vec![(3, 1), (4, 2)]);
    let third = String::from_utf8(peer.request_body(3)).unwrap();
    assert!(!third.contains("echo alpha"), "{third}");
    assert!(third.contains("were archived unchanged"), "{third}");

    // The recall answered from the store: the first shell result, exact.
    let t = turns(&log);
    assert!(
        matches!(
            t[2].calls[0].disposition,
            Disposition::Recalled { message: 1, .. }
        ),
        "{:?}",
        t[2].calls[0].disposition
    );
    let fourth = String::from_utf8(peer.request_body(4)).unwrap();
    assert!(
        fourth.contains("[tool_result id=c1] exit_code=0\\nalpha\\n"),
        "{fourth}"
    );
}

#[test]
fn half_an_archive_option_is_refused_by_name() {
    let peer = Peer::start(&[]);
    let dir = TempDir::new("hw1-archive-half");
    let task = task_file(&dir, "x");
    for (extra, want) in [
        (
            &["--archive-trigger-permille", "200"][..],
            "--archive-trigger-permille needs --archive-keep-turns",
        ),
        (
            &["--archive-keep-turns", "2"][..],
            "--archive-keep-turns needs --archive-trigger-permille",
        ),
    ] {
        let mut args = vec!["--context-window", "8192", "--tokens-unlimited"];
        args.extend_from_slice(extra);
        let result = om_loop(&peer, &dir.path().join("run"), &task, &args);
        assert_eq!(result.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&result.stderr).contains(want));
    }
    // A trigger past the window stop is the plan's refusal, before any call.
    let result = om_loop(
        &peer,
        &dir.path().join("run2"),
        &task,
        &[
            "--context-window",
            "8192",
            "--tokens-unlimited",
            "--archive-trigger-permille",
            "950",
            "--archive-keep-turns",
            "2",
        ],
    );
    assert_eq!(result.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&result.stderr).contains("archive trigger is outside"),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

// ----------------------------------------------------------------- checker

#[test]
fn the_verifier_option_refuses_a_bad_manifest_shows_the_findings_and_passes_a_clean_one() {
    let bad = ph2_case("geometry");
    let clean = ph2_case("clean");
    let peer = Peer::start(&[
        &format!("call\tf1\tfinish\t{}", finish_args(&bad)),
        &format!("call\tf2\tfinish\t{}", finish_args(&clean)),
    ]);
    let dir = TempDir::new("hw1-verifier");
    let out = dir.path().join("run");
    let result = om_loop(
        &peer,
        &out,
        &task_file(&dir, "Write the pump manifest."),
        &[
            "--context-window",
            "8192",
            "--tokens-unlimited",
            "--verifier",
            "engineering_verify",
        ],
    );
    ok(&result);
    let text = run_txt(&out);
    assert!(text.contains("outcome: Finished"), "{text}");
    assert!(text.contains("turns: 2"), "{text}");
    assert!(text.contains("replay: the same chain"), "{text}");

    let (plan, log) = read_run(&out);
    assert_eq!(
        plan.parts().verifier.as_ref().unwrap().name,
        b"engineering_verify"
    );
    let t = turns(&log);
    assert!(
        matches!(t[0].calls[0].disposition, Disposition::FinishRefused { .. }),
        "{:?}",
        t[0].calls[0].disposition
    );
    // The pass is the checker's report on the clean manifest.
    let report = verify_manifest_json(&clean).unwrap();
    assert_eq!(
        t[1].calls[0].disposition,
        Disposition::Finished {
            summary: sha(&clean),
            pass: Some(sha(&report)),
        }
    );
    // The campaign receipt counts the one refused finish.
    let receipt =
        om_harness_model::campaign::campaign_receipt(&om_harness_model::campaign::RunFacts {
            plan: &plan,
            log: &log,
            outcome: om_harness::ir::harness_loop::LoopOutcome::Finished,
            tool_calls: 2,
            campaign: None,
            model: "m",
            endpoint_host: "127.0.0.1",
            window: None,
            task: b"t",
            seed: None,
            harness_digest: None,
            ok_bodies: Vec::new(),
            started: std::time::SystemTime::UNIX_EPOCH,
            ended: std::time::SystemTime::UNIX_EPOCH,
        });
    assert_eq!(receipt.exit.finish_refusals, Some(1));
    // The model was shown the findings of the first finish.
    let second = String::from_utf8(peer.request_body(2)).unwrap();
    assert!(second.contains("box_overlap"), "{second}");

    // Only the one checker is built.
    let result = om_loop(
        &peer,
        &dir.path().join("other"),
        &task_file(&dir, "x"),
        &[
            "--context-window",
            "8192",
            "--tokens-unlimited",
            "--verifier",
            "lint",
        ],
    );
    assert_eq!(result.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&result.stderr).contains("no finish checker is called"));
}

// --------------------------------------------------------------------- MCP

#[test]
fn the_mcp_options_offer_a_listed_tool_and_the_call_goes_to_the_server() {
    let server = mcp_server_path();
    let digest = file_sha256(&server).unwrap().to_string();
    let peer = Peer::start(&[
        "call\tm1\techo\t{\"text\":\"hello from the mcp server\"}",
        "finish-call",
    ]);
    let dir = TempDir::new("hw1-mcp");
    let out = dir.path().join("run");
    let server_arg = server.to_str().unwrap();
    let result = om_loop(
        &peer,
        &out,
        &task_file(&dir, "Echo a greeting."),
        &[
            "--context-window",
            "8192",
            "--tokens-unlimited",
            "--mcp-server",
            server_arg,
            "--mcp-server-sha256",
            &digest,
            "--mcp-tool",
            "echo",
            "--mcp-tool",
            "sleep",
        ],
    );
    ok(&result);
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(stdout.contains("mcp: server"), "{stdout}");
    let text = run_txt(&out);
    assert!(text.contains("outcome: Finished"), "{text}");
    assert!(text.contains("tool_calls: 1"), "{text}");
    assert!(text.contains("replay: the same chain"), "{text}");
    // Review finding JW-6: the record of a run that started a server says
    // the server has no jail, beside the line of the shell, which has one.
    assert!(
        text.contains("mcp-confinement: os=none cwd=work ("),
        "{text}"
    );
    assert!(
        text.contains(&format!(
            "shell-confinement: plan-arguments=unconfined {}",
            jail_words("")
        )),
        "{text}"
    );

    let (plan, log) = read_run(&out);
    let echo = plan
        .parts()
        .tools
        .iter()
        .find(|t| t.offer.name == b"echo")
        .expect("echo is offered");
    let ToolTarget::Tool(echo_id) = echo.target else {
        panic!("{:?}", echo.target);
    };
    assert_eq!(
        echo_id,
        om_harness_mcp::mcp_tool_id(
            "echo",
            br#"{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}"#
        )
        .unwrap()
    );
    assert_eq!(plan.parts().capabilities.grants().len(), 2);
    let t = turns(&log);
    let Disposition::Ran {
        dispatch: Dispatch::Tool { tool, .. },
        ended,
        output,
        ..
    } = &t[0].calls[0].disposition
    else {
        panic!("{:?}", t[0].calls[0].disposition);
    };
    assert_eq!(*tool, echo_id);
    assert_eq!(*ended, Ended::ToolReturned);
    let stored = std::fs::read(out.join("store").join(output.to_string())).unwrap();
    assert!(
        String::from_utf8_lossy(&stored).contains("hello from the mcp server"),
        "{}",
        String::from_utf8_lossy(&stored)
    );
    let second = String::from_utf8(peer.request_body(2)).unwrap();
    assert!(second.contains("hello from the mcp server"), "{second}");
}

#[test]
fn an_mcp_server_that_is_not_the_pinned_one_or_lacks_the_tool_is_refused_before_the_run() {
    let server = mcp_server_path();
    let digest = file_sha256(&server).unwrap().to_string();
    let server_arg = server.to_str().unwrap();
    let peer = Peer::start(&[]);
    let dir = TempDir::new("hw1-mcp-refused");
    let task = task_file(&dir, "x");
    let wrong = "0".repeat(64);
    for (n, (sha, tool, want)) in [
        (wrong.as_str(), "echo", "not the"),
        (
            digest.as_str(),
            "nothing",
            "does not list the tool \"nothing\"",
        ),
        (
            digest.as_str(),
            "sha256",
            "additionalProperties other than false",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let out = dir.path().join(format!("run{n}"));
        let result = om_loop(
            &peer,
            &out,
            &task,
            &[
                "--context-window",
                "8192",
                "--tokens-unlimited",
                "--mcp-server",
                server_arg,
                "--mcp-server-sha256",
                sha,
                "--mcp-tool",
                tool,
            ],
        );
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(1), "{stderr}");
        assert!(stderr.contains(want), "{stderr}");
        assert!(!out.join("plan.bin").exists());
    }
    let result = om_loop(
        &peer,
        &dir.path().join("run9"),
        &task,
        &[
            "--context-window",
            "8192",
            "--tokens-unlimited",
            "--mcp-server",
            server_arg,
            "--mcp-tool",
            "echo",
        ],
    );
    assert_eq!(result.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&result.stderr).contains("needs --mcp-server-sha256"));
}

/// Packet HAR-OFFER: a tool whose schema has a bounded number with a
/// default, an array of numbers and an object, offered through the command
/// from the real test server and called by the scripted peer, once correctly
/// and four times wrongly. The correct call reaches the server with its
/// arguments in the canonical form; each wrong one is refused by the loop
/// with the reason and path of its first fault and never reaches the server.
#[test]
fn a_typed_mcp_tool_is_offered_checked_and_called_through_the_command() {
    use om_harness::ir::harness_loop::{CallRefusal, ParamType, SchemaWhy};
    use sha2::{Digest as _, Sha256};
    let server = mcp_server_path();
    let digest = file_sha256(&server).unwrap().to_string();
    let wrong = [
        ("m2", r#"{"points":[1],"box":{"w":1,"h":2},"scale":10.5}"#),
        ("m3", r#"{"points":[1,"2"],"box":{"w":1,"h":2}}"#),
        ("m4", r#"{"points":[1],"box":{"w":1}}"#),
        ("m5", r#"{"points":[],"box":{"w":1,"h":2}}"#),
    ];
    let mut second = String::from("calls");
    for (id, args) in wrong {
        second.push_str(&format!("\t{id}\tmeasure\t{args}"));
    }
    let peer = Peer::start(&[
        "call\tm1\tmeasure\t{\"points\": [0.5, 2e0], \"box\": {\"w\": 1, \"h\": 2}}",
        &second,
        "finish-call",
    ]);
    let dir = TempDir::new("har-offer-mcp");
    let out = dir.path().join("run");
    let result = om_loop(
        &peer,
        &out,
        &task_file(&dir, "Measure the points."),
        &[
            "--context-window",
            "8192",
            "--tokens-unlimited",
            "--mcp-server",
            server.to_str().unwrap(),
            "--mcp-server-sha256",
            &digest,
            "--mcp-arg",
            "--typed-tools",
            "--mcp-tool",
            "measure",
        ],
    );
    ok(&result);
    let text = run_txt(&out);
    assert!(text.contains("outcome: Finished"), "{text}");
    assert!(text.contains("replay: the same chain"), "{text}");

    // The plan carries the types and the default.
    let plan_bytes = std::fs::read(out.join("plan.bin")).unwrap();
    assert_eq!(&plan_bytes[12..14], &[20, 0]);
    let (plan, log) = read_run(&out);
    let measure = plan
        .parts()
        .tools
        .iter()
        .find(|t| t.offer.name == b"measure")
        .expect("measure is offered");
    let names: Vec<&[u8]> = measure.offer.params.iter().map(|p| &p.name[..]).collect();
    assert_eq!(names, [&b"box"[..], b"points", b"scale"]);
    assert!(matches!(
        measure.offer.params[0].ty,
        ParamType::Object { .. }
    ));
    assert!(matches!(
        &measure.offer.params[1].ty,
        ParamType::Array { items, min_items: 1, max_items: 8, .. }
            if **items == ParamType::Number { min: None, max: None }
    ));
    assert_eq!(
        measure.offer.params[2].ty,
        ParamType::Number {
            min: Some(b"0".to_vec()),
            max: Some(b"10".to_vec())
        }
    );
    assert_eq!(
        measure.offer.params[2].default,
        Some(om_harness::ir::harness_loop::ArgValue::Num(b"1.5".to_vec()))
    );
    // The model was shown the schema, the default included.
    let first = String::from_utf8(peer.request_body(1)).unwrap();
    assert!(
        first.contains(r#""scale":{"type":"number","minimum":0,"maximum":10,"default":1.5,"description":"a factor"}"#),
        "{first}"
    );

    let t = turns(&log);
    // The correct call ran; the server got the canonical arguments and used
    // its own default for the absent scale.
    let Disposition::Ran { ended, output, .. } = &t[0].calls[0].disposition else {
        panic!("{:?}", t[0].calls[0].disposition);
    };
    assert_eq!(*ended, Ended::ToolReturned);
    let stored =
        String::from_utf8(std::fs::read(out.join("store").join(output.to_string())).unwrap())
            .unwrap();
    assert!(
        stored.contains(
            r#"measure got {\"box\":{\"h\":2,\"w\":1},\"points\":[0.5,2e0]}; scale 1.5 (the default)"#
        ),
        "{stored}"
    );
    // Each wrong call is refused by the loop, naming its path and reason.
    let field = |path: &str| Digest32(Sha256::digest(path.as_bytes()).into());
    let expected = [
        ("scale", SchemaWhy::OutOfRange),
        ("points[1]", SchemaWhy::WrongType),
        ("box.h", SchemaWhy::Missing),
        ("points", SchemaWhy::TooFew),
    ];
    assert_eq!(t[1].calls.len(), 4);
    for (call, (path, why)) in t[1].calls.iter().zip(expected) {
        assert_eq!(
            call.disposition,
            Disposition::Refused(CallRefusal::Schema {
                field: field(path),
                why
            }),
            "{path}"
        );
    }
    let third = String::from_utf8(peer.request_body(3)).unwrap();
    for shown in [
        r#"\"scale\": outside its range; it must be a number from 0 to 10"#,
        r#"\"points[1]\": of the wrong type; it must be a number"#,
        r#"\"box.h\": required and absent; it must be a "#,
        r#"\"points\": a list with fewer items than its least; it must be a list of 1 to 8 items"#,
    ] {
        assert!(third.contains(shown), "{shown}: {third}");
    }
}

// ------------------------------------------------------------------ judges

#[test]
fn the_judge_options_judge_the_runs_receipt_and_name_what_it_lacks() {
    let clean = ph2_case("clean");
    let peer = Peer::start(&[&format!("call\tf1\tfinish\t{}", finish_args(&clean))]);
    let dir = TempDir::new("hw1-judges");
    let out = dir.path().join("run");
    let result = om_loop(
        &peer,
        &out,
        &task_file(&dir, "Write the pump manifest."),
        &[
            "--context-window",
            "8192",
            "--tokens-unlimited",
            "--verifier",
            "engineering_verify",
            "--campaign",
            "hw1-test",
            "--judge",
            "source_receipt",
            "--judge",
            "run_closed",
            "--judge",
            "task_passed",
            "--judge",
            "telemetry_complete",
            "--judge",
            "mind_closed",
            "--judge",
            "final_table_closed",
        ],
    );
    ok(&result);
    let text = run_txt(&out);
    for line in [
        "judge source_receipt: admitted\n",
        "judge run_closed: admitted\n",
        "judge task_passed: admitted\n",
        "judge telemetry_complete: refused: calls missing fields: steps, retries, no_progress_turns, replans\n",
        "judge mind_closed: refused: validated minted atoms are required\n",
        "judge final_table_closed: refused: receipt missing fields: deliverables, provider_cost, unavailable\n",
    ] {
        assert!(text.contains(line), "{line}\n{text}");
    }
    assert!(text.contains("replay: the same chain"), "{text}");

    // Without a checker the run has no judge row, and task_passed says so.
    let peer = Peer::start(&["finish-call"]);
    let out = dir.path().join("plain");
    let result = om_loop(
        &peer,
        &out,
        &task_file(&dir, "x"),
        &[
            "--context-window",
            "8192",
            "--tokens-unlimited",
            "--judge",
            "task_passed",
            "--judge",
            "run_closed",
        ],
    );
    ok(&result);
    let text = run_txt(&out);
    assert!(
        text.contains("judge task_passed: refused: at least one judge is required\n"),
        "{text}"
    );
    assert!(text.contains("judge run_closed: admitted\n"), "{text}");

    // A judge that compares two runs is refused before anything runs.
    let result = om_loop(
        &peer,
        &dir.path().join("pair"),
        &task_file(&dir, "x"),
        &[
            "--context-window",
            "8192",
            "--tokens-unlimited",
            "--judge",
            "mind_rescue",
        ],
    );
    assert_eq!(result.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&result.stderr).contains("compares two receipts"));
}
