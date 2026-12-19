//! The reset options of `om-loop` (packet CTX-1b): `--reset-trigger-permille`,
//! `--reset-budget-permille` and `--readback-limit`, driven through the
//! command as the program it is, against the protocol peer (a conformance
//! fixture, not a model: each test chooses the replies) and the real process
//! executor. With the build feature `edge`, the report is committed to the
//! real `om-memory` shard.
//!
//! The peer's `call` fixture reports 20 prompt and 9 completion tokens, and
//! with `--context-window 8192` a reply may take 2048 tokens: the next turn
//! needs 2077 tokens, past a trigger of 200 permille (1638 tokens), so a
//! reset is due at every turn start where one is allowed.
//!
//! Provenance: written in this repository (packet CTX-1b, 2026-12-19).

use super::common::*;
use om_harness::{replay_loop, DeliverableStore, DirStore, LoopLog};
use om_ir::harness::Digest32;
use om_ir::harness_loop::{
    CallRefusal, Disposition, EntryKind, LoopOutcome, LoopPlan, ResetBody, ResetPolicy, TurnBody,
};
use om_telemetry::DecisionKind;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const TASK: &str = "Look at the pump and say what is wrong.";

fn om_loop(peer: &Peer, out: &Path, task: &Path, extra: &[&str]) -> Output {
    Command::new(recorder_path())
        .args(["--endpoint", &peer.base(), "--model", "peer-model", "--out"])
        .arg(out)
        .args(["--context-window", "8192", "--tokens-unlimited"])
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

fn task_file(dir: &TempDir) -> PathBuf {
    let path = dir.path().join("task.txt");
    std::fs::write(&path, TASK).unwrap();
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

/// The plan and the verified log; replay from the store alone reaches the
/// same head.
fn read_run(out: &Path) -> (LoopPlan, LoopLog) {
    let plan = LoopPlan::decode(&std::fs::read(out.join("plan.bin")).unwrap()).unwrap();
    let head = hex(&std::fs::read_to_string(out.join("loop.head")).unwrap());
    let log = LoopLog::read_verified(&out.join("loop.log"), head).unwrap();
    let again = replay_loop(&plan, &log, &mut DirStore::open(out.join("store")).unwrap()).unwrap();
    assert_eq!(again.log.head(), head, "replay gave another chain");
    (plan, log)
}

fn resets(log: &LoopLog) -> Vec<ResetBody> {
    log.entries()
        .iter()
        .filter_map(|e| {
            let EntryKind::Reset(r) = &e.body().kind else {
                return None;
            };
            Some(*r)
        })
        .collect()
}

fn turns(log: &LoopLog) -> Vec<TurnBody> {
    log.entries()
        .iter()
        .filter_map(|e| {
            let EntryKind::Turn(t) = &e.body().kind else {
                return None;
            };
            Some(t.clone())
        })
        .collect()
}

fn json_call(id: &str, tool: &str, args: serde_json::Value) -> String {
    format!("call\t{id}\t{tool}\t{args}")
}

fn restate(id: &str, goal: &str) -> String {
    json_call(
        id,
        "restate",
        serde_json::json!({"attempts": "", "gates": "", "goal": goal, "next_step": "finish"}),
    )
}

/// The second request on the wire holds the system message and the report,
/// nothing else, and the tools; a call before the readback is refused, a
/// wrong readback is refused, the right one is receipted; the run replays
/// and indexes.
#[test]
fn the_reset_options_reset_the_window_on_the_wire_and_gate_the_readback() {
    let peer = Peer::start(&[
        &json_call("c1", "shell", serde_json::json!({"script": "echo one"})),
        &json_call("c2", "shell", serde_json::json!({"script": "echo two"})),
        &restate("r1", "Look at the valve."),
        &restate("r2", TASK),
        "finish-call",
    ]);
    let dir = TempDir::new("ctx1b-wire");
    let out = dir.path().join("run");
    ok(&om_loop(
        &peer,
        &out,
        &task_file(&dir),
        &["--reset-trigger-permille", "200"],
    ));
    let text = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(text.contains("outcome: Finished"), "{text}");
    assert!(text.contains("replay: the same chain"), "{text}");
    let (plan, log) = read_run(&out);
    assert_eq!(
        plan.parts().policy.reset,
        Some(ResetPolicy {
            trigger_permille: 200,
            budget_permille: 100,
            readback_limit: 3,
        })
    );
    let r = resets(&log);
    assert_eq!(r.len(), 1);
    assert_eq!((r[0].budget_tokens, r[0].budget_bytes), (819, 3276));

    // The request of turn 2, as the peer received it.
    let body: serde_json::Value = serde_json::from_slice(&peer.request_body(2)).unwrap();
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 2, "{body}");
    assert_eq!(messages[0]["role"], "system");
    assert_eq!(messages[1]["role"], "user");
    let report = messages[1]["content"].as_str().unwrap();
    let store = DirStore::open(out.join("store")).unwrap();
    assert_eq!(
        report.as_bytes(),
        store.get(&r[0].text).unwrap().unwrap().as_slice()
    );
    assert!(report.starts_with("SITUATION REPORT"));
    assert!(report.len() as u64 <= r[0].budget_bytes);
    assert!(report.contains(TASK));
    let names: Vec<&str> = body["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["finish", "shell", "restate", "report_recall"]);

    let d: Vec<Disposition> = turns(&log)
        .iter()
        .flat_map(|t| t.calls.iter().map(|c| c.disposition.clone()))
        .collect();
    assert!(matches!(d[0], Disposition::Ran { .. }));
    assert_eq!(
        d[1],
        Disposition::Refused(CallRefusal::ReadbackDue { reset: 1 })
    );
    assert_eq!(
        d[2],
        Disposition::Refused(CallRefusal::ReadbackWrong { reset: 1, tries: 1 })
    );
    assert!(matches!(d[3], Disposition::Restated { reset: 1, .. }));

    // The projection names the reset and the readbacks (packet CTX-1b
    // decision kinds), and the telemetry file takes the run.
    let projected = om_telemetry::project_folder(&out).unwrap();
    let decided: Vec<(DecisionKind, String, Option<i64>)> = projected
        .decisions
        .iter()
        .filter(|d| {
            matches!(
                d.kind,
                DecisionKind::Reset | DecisionKind::ReadbackOk | DecisionKind::ReadbackRefused
            )
        })
        .map(|d| (d.kind, d.choice.clone(), d.arg))
        .collect();
    assert_eq!(
        decided,
        [
            (DecisionKind::Reset, "no_memory".to_string(), Some(1)),
            (
                DecisionKind::ReadbackRefused,
                "readback_due".to_string(),
                Some(1)
            ),
            (
                DecisionKind::ReadbackRefused,
                "readback_wrong".to_string(),
                Some(1)
            ),
            (DecisionKind::ReadbackOk, "restated".to_string(), Some(1)),
        ]
    );
    let db = dir.path().join("telemetry.db");
    for flags in [&[][..], &["--verify"][..]] {
        ok(&Command::new(recorder_path())
            .arg("index")
            .args(flags)
            .arg(&db)
            .arg(&out)
            .output()
            .unwrap());
    }
}

/// Without the reset options the plan holds no reset tool and no policy.
#[test]
fn without_the_reset_options_the_plan_has_no_reset() {
    let peer = Peer::start(&["finish-call"]);
    let dir = TempDir::new("ctx1b-off");
    let out = dir.path().join("run");
    ok(&om_loop(&peer, &out, &task_file(&dir), &[]));
    let (plan, log) = read_run(&out);
    assert_eq!(plan.parts().policy.reset, None);
    assert!(plan
        .parts()
        .tools
        .iter()
        .all(|t| t.offer.name != b"restate" && t.offer.name != b"report_recall"));
    assert!(resets(&log).is_empty());
}

/// A budget too small for the report closes the run as
/// `ReportUnrenderable`, and `run.txt` names it.
#[test]
fn a_report_budget_too_small_closes_the_run_naming_it() {
    let peer = Peer::start(&[&json_call(
        "c1",
        "shell",
        serde_json::json!({"script": "echo one"}),
    )]);
    let dir = TempDir::new("ctx1b-small");
    let out = dir.path().join("run");
    ok(&om_loop(
        &peer,
        &out,
        &task_file(&dir),
        &[
            "--reset-trigger-permille",
            "200",
            "--reset-budget-permille",
            "1",
        ],
    ));
    let (_, log) = read_run(&out);
    assert_eq!(log.closed(), Some(LoopOutcome::ReportUnrenderable));
    let text = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(
        text.contains("the situation report cannot be rendered under its budget (8 tokens, 32 bytes at 4 bytes per token)"),
        "{text}"
    );
}

/// Usage errors, as HW-1's: exit 2 and the rule in words.
#[test]
fn the_reset_options_refuse_what_they_cannot_mean() {
    let peer = Peer::start(&["finish-call"]);
    let dir = TempDir::new("ctx1b-usage");
    for (i, (flags, words, code)) in [
        (
            &["--reset-budget-permille", "100"][..],
            "--reset-budget-permille needs --reset-trigger-permille",
            2,
        ),
        (
            &["--readback-limit", "2"][..],
            "--readback-limit needs --reset-trigger-permille",
            2,
        ),
        (
            &[
                "--reset-trigger-permille",
                "500",
                "--archive-trigger-permille",
                "500",
                "--archive-keep-turns",
                "2",
            ][..],
            "each replace the history their own way; give one",
            2,
        ),
        (
            &["--reset-trigger-permille", "many"][..],
            "--reset-trigger-permille needs a number",
            2,
        ),
        (
            &["--reset-trigger-permille", "950"][..],
            "the reset trigger is outside 1 ..= window_stop_permille",
            1,
        ),
        (
            &[
                "--reset-trigger-permille",
                "200",
                "--reset-budget-permille",
                "200",
            ][..],
            "the report budget is outside 1 ..< trigger_permille",
            1,
        ),
        (
            &["--reset-trigger-permille", "200", "--readback-limit", "9"][..],
            "the readback limit is outside 1 ..= 8",
            1,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let out = dir.path().join(format!("run{i}"));
        let result = om_loop(&peer, &out, &task_file(&dir), flags);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(code), "{flags:?}: {stderr}");
        assert!(stderr.contains(words), "{flags:?}: {stderr}");
        assert!(
            !out.join("loop.log").exists(),
            "{flags:?}: a run was written"
        );
    }
}

/// H-CTX-6 against the real shard: the report is committed, the reset's
/// entry receipts the answer, and the run replays with the shard deleted.
#[cfg(feature = "edge")]
#[test]
fn with_the_edge_feature_each_report_is_committed_to_the_shard() {
    use om_ir::harness_loop::{MemoryAnswer, ResetMemory};
    let peer = Peer::start(&[
        &json_call("c1", "shell", serde_json::json!({"script": "echo one"})),
        &restate("r1", TASK),
        "finish-call",
    ]);
    let dir = TempDir::new("ctx1b-edge");
    let out = dir.path().join("run");
    let shard = dir.path().join("shard");
    ok(&om_loop(
        &peer,
        &out,
        &task_file(&dir),
        &[
            "--reset-trigger-permille",
            "200",
            "--memory",
            shard.to_str().unwrap(),
        ],
    ));
    std::fs::remove_dir_all(&shard).unwrap();
    let (_, log) = read_run(&out);
    assert_eq!(log.closed(), Some(LoopOutcome::Finished));
    let r = resets(&log);
    assert_eq!(r.len(), 1);
    let ResetMemory::Committed { answer, .. } = r[0].memory else {
        panic!("{:?}", r[0].memory);
    };
    let store = DirStore::open(out.join("store")).unwrap();
    let report = store.get(&r[0].text).unwrap().unwrap();
    match MemoryAnswer::decode(&store.get(&answer).unwrap().unwrap()).unwrap() {
        MemoryAnswer::Committed {
            already_present, ..
        } => assert!(!already_present),
        other => panic!("{other:?}"),
    }
    assert!(report.starts_with(b"SITUATION REPORT"));
}
