//! The plan options of `om-loop` (packet HW-1): the context archive, the
//! checker after `finish`, an MCP tool and the campaign judges, each driven
//! through the command as the program it is, against the protocol peer (a
//! conformance fixture, not a model: each test chooses the replies), the
//! real MCP test server, the real process executor and the real checker.
//! And the parity case: with no new option the command writes what the
//! build before these options wrote.
//!
//! Provenance: written in this repository (packet HW-1, 2026-12-18).

use super::common::*;
use om_harness::{
    replay_loop, DirStore, Executor, LoopLog, ModelPort, ProcessConfig, ProcessExecutor,
};
use om_harness_mcp::{file_sha256, verify_manifest_json};
use om_harness_model::{HttpConfig, HttpModelPort};
use om_ir::harness::{Digest32, Dispatch, Ended};
use om_ir::harness_loop::{Disposition, EntryKind, LoopPlan, ToolTarget, TurnBody};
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

fn ok(result: &Output) {
    assert!(
        result.status.success(),
        "status={} stdout={} stderr={}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
}

fn task_file(dir: &TempDir, text: &str) -> PathBuf {
    let path = dir.path().join("task.txt");
    std::fs::write(&path, text).unwrap();
    path
}

fn hex(text: &str) -> Digest32 {
    let text = text.trim();
    assert_eq!(text.len(), 64, "{text}");
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap();
    }
    Digest32(out)
}

/// The plan and the verified log of a run directory, and the replay of the
/// one from the other with the store the run left.
fn read_run(out: &Path) -> (LoopPlan, LoopLog) {
    let plan = LoopPlan::decode(&std::fs::read(out.join("plan.bin")).unwrap()).unwrap();
    let head = hex(&std::fs::read_to_string(out.join("loop.head")).unwrap());
    let log = LoopLog::read_verified(&out.join("loop.log"), head).unwrap();
    let again = replay_loop(&plan, &log, &mut DirStore::open(out.join("store")).unwrap()).unwrap();
    assert_eq!(again.log.head(), head, "replay gave another chain");
    (plan, log)
}

fn turns(log: &LoopLog) -> Vec<TurnBody> {
    log.entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Turn(t) => Some(t.clone()),
            _ => None,
        })
        .collect()
}

fn run_txt(out: &Path) -> String {
    std::fs::read_to_string(out.join("run.txt")).unwrap()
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

/// The fields of a log that differ between any two runs of one build: the
/// clock readings, and the two identities that name this machine's paths
/// and the endpoint's port. Each is checked on its own below.
fn without_clock_and_identities(log: &LoopLog) -> Vec<EntryKind> {
    log.entries()
        .iter()
        .map(|e| {
            let mut kind = e.body().kind.clone();
            match &mut kind {
                EntryKind::Open { model, .. } => *model = Digest32::ZERO,
                EntryKind::Input { elapsed_millis, .. } => *elapsed_millis = 0,
                EntryKind::Intent { executor, .. } => *executor = Digest32::ZERO,
                EntryKind::Turn(t) => {
                    for call in &mut t.calls {
                        if let Disposition::Ran { executor, .. }
                        | Disposition::ExecutorFailed { executor, .. } = &mut call.disposition
                        {
                            *executor = Digest32::ZERO;
                        }
                    }
                }
                _ => {}
            }
            kind
        })
        .collect()
}

#[test]
fn with_no_new_option_the_plan_the_transcript_and_the_log_are_the_build_befores() {
    let before = before();
    let script = std::fs::read_to_string(before.join("peer-script.txt")).unwrap();
    let lines: Vec<&str> = script.lines().collect();
    let peer = Peer::start(&lines);
    let dir = TempDir::new("hw1-parity");
    let task = dir.path().join("task.txt");
    std::fs::copy(before.join("task.txt"), &task).unwrap();
    let out = dir.path().join("run");
    // Since packets HAR-ARGS and HAR-NOTICE the plan of before is the one
    // `--legacy-history` asks for (the next test runs the default).
    let result = om_loop(
        &peer,
        &out,
        &task,
        &[
            "--context-window",
            "8192",
            "--token-ceiling",
            "100000",
            "--legacy-history",
            // The build before sent no lane (packet SC-3 added it).
            "--no-lane",
            "--pre-pipefail-shell",
        ],
    );
    ok(&result);

    // The plan: the same bytes.
    assert_eq!(
        std::fs::read(out.join("plan.bin")).unwrap(),
        std::fs::read(before.join("plan.bin")).unwrap(),
        "the default plan changed"
    );
    // The transcript: the same files, byte for byte, and the same list.
    let sums = std::fs::read_to_string(out.join("transcript.sha256")).unwrap();
    assert_eq!(
        sums,
        std::fs::read_to_string(before.join("transcript.sha256")).unwrap()
    );
    for line in sums.lines() {
        let (_, name) = line.split_once("  ").unwrap();
        assert_eq!(
            std::fs::read(out.join("transcript").join(name)).unwrap(),
            std::fs::read(before.join("transcript").join(name)).unwrap(),
            "{name}"
        );
    }
    // The store: the same objects.
    let names = |d: &Path| {
        let mut v: Vec<_> = std::fs::read_dir(d.join("store"))
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        v.sort();
        v
    };
    assert_eq!(names(&out), names(&before));
    // run.txt: the same lines but the log head.
    let strip = |t: String| -> Vec<String> {
        t.lines()
            .filter(|l| !l.starts_with("log_head: "))
            .map(str::to_string)
            .collect()
    };
    assert_eq!(strip(run_txt(&out)), strip(run_txt(&before)));

    // The log of the build before replays to its own head with this build's
    // loop, so its chain is still what this code mints for those inputs.
    let (plan_before, log_before) = read_run(&before);
    let (plan_now, log_now) = read_run(&out);
    assert_eq!(plan_before, plan_now);
    // And this run's log is that log's entries, but for the clock readings
    // and the two identities, which are those of this machine's paths and
    // port, computed by the code that always computed them.
    assert_eq!(
        without_clock_and_identities(&log_now),
        without_clock_and_identities(&log_before)
    );
    let mut config = HttpConfig::new(&peer.base(), "peer-model");
    config.context_window = Some(8192);
    let model = HttpModelPort::connect(config).unwrap().0.identity();
    let process = ProcessExecutor::new(ProcessConfig {
        working_dir: std::fs::canonicalize(&out).unwrap().join("work"),
        env: vec![(b"PATH".to_vec(), b"/usr/bin:/bin:/usr/local/bin".to_vec())],
        max_output_bytes: 1 << 20,
    })
    .unwrap()
    .identity();
    for e in log_now.entries() {
        match &e.body().kind {
            EntryKind::Open { model: m, .. } => assert_eq!(*m, model),
            EntryKind::Intent { executor, .. } => assert_eq!(*executor, process),
            _ => {}
        }
    }
    // The default plan has no archive, no checker, no tool beyond the two.
    let parts = plan_now.parts();
    assert!(parts.archive.is_none() && parts.verifier.is_none());
    assert_eq!(parts.tools.len(), 2);
    assert!(parts.capabilities.grants().is_empty());
}

/// Packets HAR-ARGS and HAR-NOTICE: with no option at all the plan is the
/// build before's with the prefix-stable policy (version 9), and a run whose
/// calls all parse and that gives no notice sends the build before's
/// requests byte for byte: every transcript file,
/// every stored object but the plan's digest in the log, and every entry but
/// `Open`'s plan digest and the clock and identities are the same.
#[test]
fn with_no_option_the_plan_is_prefix_stable_and_the_requests_are_the_build_befores() {
    let before = before();
    let script = std::fs::read_to_string(before.join("peer-script.txt")).unwrap();
    let lines: Vec<&str> = script.lines().collect();
    let peer = Peer::start(&lines);
    let dir = TempDir::new("har-args-parity");
    let task = dir.path().join("task.txt");
    std::fs::copy(before.join("task.txt"), &task).unwrap();
    let out = dir.path().join("run");
    ok(&om_loop(
        &peer,
        &out,
        &task,
        // The build before sent no lane (packet SC-3 added it).
        &[
            "--context-window",
            "8192",
            "--token-ceiling",
            "100000",
            "--no-lane",
            "--pre-pipefail-shell",
        ],
    ));
    let (plan_before, log_before) = read_run(&before);
    let (plan_now, log_now) = read_run(&out);
    assert_eq!(&plan_now.encode()[12..14], &[11, 0]);
    let mut parts = plan_now.parts().clone();
    assert!(parts.policy.prefix_stable);
    assert!(parts.policy.live.is_some());
    parts.policy.live = None;
    parts.policy.prefix_stable = false;
    assert_eq!(LoopPlan::new(parts).unwrap(), plan_before);
    let sums = std::fs::read_to_string(out.join("transcript.sha256")).unwrap();
    assert_eq!(
        sums,
        std::fs::read_to_string(before.join("transcript.sha256")).unwrap()
    );
    let plan_digest = |log: &LoopLog| match &log.entries()[0].body().kind {
        EntryKind::Open { plan, .. } => *plan,
        other => panic!("the first entry is not Open: {other:?}"),
    };
    assert_eq!(
        plan_digest(&log_now),
        om_harness::sha256(&plan_now.encode())
    );
    assert_ne!(plan_digest(&log_now), plan_digest(&log_before));
    let open_without_plan = |log: &LoopLog| {
        let mut kinds = without_clock_and_identities(log);
        if let EntryKind::Open { plan, .. } = &mut kinds[0] {
            *plan = Digest32::ZERO;
        }
        kinds
    };
    assert_eq!(open_without_plan(&log_now), open_without_plan(&log_before));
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
    use om_ir::harness_loop::{CallRefusal, ParamType, SchemaWhy};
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

    // The plan is version 13 and carries the types and the default.
    let plan_bytes = std::fs::read(out.join("plan.bin")).unwrap();
    assert_eq!(&plan_bytes[12..14], &[13, 0]);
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
        Some(om_ir::harness_loop::ArgValue::Num(b"1.5".to_vec()))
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
        r#"field=\"scale\", why=outside its range"#,
        r#"field=\"points[1]\", why=of the wrong type"#,
        r#"field=\"box.h\", why=required and absent"#,
        r#"field=\"points\", why=a list with fewer items than its least"#,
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
