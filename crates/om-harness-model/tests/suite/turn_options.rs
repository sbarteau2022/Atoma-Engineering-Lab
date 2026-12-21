//! The `--turns FILE` option of packet HAR-TURN, driven through `om-loop`
//! as the program it is (H-TURN-9): a session of three user turns, the task
//! and two from the file, runs against the protocol peer, records a version
//! 8 plan and one `UserTurn` entry per turn, ends `TurnsDone` when the model
//! yields with no turn left, replays to the same head, and projects its
//! `user_turn` and `yielded` decisions into telemetry that `om-loop index`
//! writes and verifies. A bad file, a second `--turns` and `--turns` beside
//! the archive policy are refused before anything is written. The protocol
//! peer is a conformance fixture, not a model: the test chooses the replies.
//!
//! Provenance: written in this repository (packet HAR-TURN, 2026-12-19). No
//! code from other repositories.

use super::common::*;
use om_harness::{replay_loop, DirStore, LoopLog};
use om_harness_model::turns_file::write_turns;
use om_ir::harness::Digest32;
use om_ir::harness_loop::{
    Disposition, EntryKind, LoopOutcome, LoopPlan, ToolTarget, TurnFrom, TurnSource, YieldNext,
};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const TASK: &str = "Say what the pump does.";
const SECOND: &str = "Now say what the valve does.";
const THIRD: &str = "And last, the gauge.\nOne line is enough.";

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

fn refused(result: &Output, code: i32) -> String {
    assert_eq!(
        result.status.code(),
        Some(code),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    String::from_utf8(result.stderr.clone()).unwrap()
}

fn json_call(id: &str, tool: &str, args: serde_json::Value) -> String {
    format!("call\t{id}\t{tool}\t{args}")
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

fn files(dir: &TempDir) -> (PathBuf, PathBuf) {
    let task = dir.path().join("task.txt");
    std::fs::write(&task, TASK).unwrap();
    let turns = dir.path().join("turns.txt");
    std::fs::write(
        &turns,
        write_turns(&[SECOND.as_bytes().to_vec(), THIRD.as_bytes().to_vec()]),
    )
    .unwrap();
    (task, turns)
}

fn read_run(out: &Path) -> (LoopPlan, LoopLog) {
    let plan = LoopPlan::decode(&std::fs::read(out.join("plan.bin")).unwrap()).unwrap();
    let head = hex(&std::fs::read_to_string(out.join("loop.head")).unwrap());
    let log = LoopLog::read_verified(&out.join("loop.log"), head).unwrap();
    let again = replay_loop(&plan, &log, &mut DirStore::open(out.join("store")).unwrap()).unwrap();
    assert_eq!(again.log.head(), head, "replay gave another chain");
    (plan, log)
}

fn indexed(dir: &TempDir, out: &Path) {
    let db = dir.path().join("telemetry.db");
    for flags in [&[][..], &["--verify"][..]] {
        let done = Command::new(recorder_path())
            .arg("index")
            .args(flags)
            .arg(&db)
            .arg(out)
            .output()
            .unwrap();
        ok(&done);
    }
}

/// H-TURN-9: the session through the command. Three yields: the first two
/// each deliver the next turn from the file, the third finds none and the
/// run ends `TurnsDone`. The chain, the replay, `run.txt` and telemetry
/// all say so.
#[test]
fn h_turn_9_the_turns_option_runs_a_session_that_replays_and_projects() {
    let peer = Peer::start(&[
        &json_call(
            "c1",
            "yield_turn",
            serde_json::json!({"reply": "It pumps."}),
        ),
        &json_call(
            "c2",
            "yield_turn",
            serde_json::json!({"reply": "It valves."}),
        ),
        &json_call("c3", "yield_turn", serde_json::json!({})),
    ]);
    let dir = TempDir::new("turn-run");
    let (task, turns) = files(&dir);
    let out = dir.path().join("run");
    ok(&om_loop(
        &peer,
        &out,
        &task,
        &["--turns", turns.to_str().unwrap()],
    ));

    let text = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(text.contains("outcome: TurnsDone"), "{text}");
    assert!(text.contains("replay: the same chain"), "{text}");

    let (plan, log) = read_run(&out);
    assert_eq!(
        &plan.encode()[12..14],
        &[11, 0],
        "the turns plan is version 11: version 8's turns, the prefix-stable policy every plan of om-loop has since packets HAR-ARGS and HAR-NOTICE, and the live policy every plan has since packet HAR-LIVE"
    );
    assert!(plan.parts().policy.prefix_stable);
    let policy = &plan.parts().policy;
    match &policy.turns.as_ref().unwrap().source {
        TurnSource::Listed(list) => {
            assert_eq!(
                list,
                &[SECOND.as_bytes().to_vec(), THIRD.as_bytes().to_vec()]
            )
        }
        other => panic!("{other:?}"),
    }
    let yields: Vec<_> = plan
        .parts()
        .tools
        .iter()
        .filter(|t| t.target == ToolTarget::Yield)
        .map(|t| t.offer.name.clone())
        .collect();
    assert_eq!(yields, vec![b"yield_turn".to_vec()]);

    let user: Vec<(u32, u32, TurnFrom)> = log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::UserTurn(u) => Some((u.index, u.after_turn, u.from)),
            _ => None,
        })
        .collect();
    assert_eq!(
        user,
        vec![
            (1, 0, TurnFrom::Plan),
            (2, 1, TurnFrom::Plan),
            (3, 2, TurnFrom::Plan)
        ]
    );
    let nexts: Vec<YieldNext> = log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Turn(t) => Some(t.calls.clone()),
            _ => None,
        })
        .flatten()
        .filter_map(|c| match c.disposition {
            Disposition::Yielded { next, .. } => Some(next),
            _ => None,
        })
        .collect();
    assert_eq!(
        nexts,
        vec![YieldNext::Delivered, YieldNext::Delivered, YieldNext::Ended]
    );
    match log.entries().last().unwrap().body().kind {
        EntryKind::Close { outcome, .. } => assert_eq!(outcome, LoopOutcome::TurnsDone),
        ref other => panic!("{other:?}"),
    }

    // The later user texts reached the model, in order, after the yields.
    let first = String::from_utf8_lossy(&peer.request_body(1)).to_string();
    let second = String::from_utf8_lossy(&peer.request_body(2)).to_string();
    let third = String::from_utf8_lossy(&peer.request_body(3)).to_string();
    assert!(
        first.contains(TASK) && !first.contains("the valve"),
        "{first}"
    );
    assert!(
        second.contains("Now say what the valve does.") && !second.contains("the gauge"),
        "{second}"
    );
    assert!(
        third.contains("And last, the gauge.\\nOne line is enough."),
        "{third}"
    );

    let p = om_telemetry::project_folder(&out).unwrap();
    let of = |kind: om_telemetry::DecisionKind| -> Vec<(String, Option<i64>)> {
        p.decisions
            .iter()
            .filter(|d| d.kind == kind)
            .map(|d| (d.choice.clone(), d.arg))
            .collect()
    };
    assert_eq!(
        of(om_telemetry::DecisionKind::UserTurn),
        vec![
            ("task".to_string(), Some(1)),
            ("listed".to_string(), Some(2)),
            ("listed".to_string(), Some(3)),
        ]
    );
    let yielded = of(om_telemetry::DecisionKind::Yielded);
    assert_eq!(
        yielded.iter().map(|y| y.0.as_str()).collect::<Vec<_>>(),
        vec!["delivered", "delivered", "ended"]
    );
    let dispositions: Vec<&str> = p
        .tool_calls
        .iter()
        .map(|c| c.disposition.as_str())
        .collect();
    assert_eq!(dispositions, vec!["yielded", "yielded", "yielded"]);
    assert_eq!(p.runs[0].outcome.as_deref(), Some("turns_done"));
    indexed(&dir, &out);
}

/// H-TURN-9: finish still ends the whole session, whatever turns are left.
#[test]
fn h_turn_9_finish_ends_the_session_with_turns_left() {
    let peer = Peer::start(&[
        &json_call(
            "c1",
            "yield_turn",
            serde_json::json!({"reply": "It pumps."}),
        ),
        "finish-call",
    ]);
    let dir = TempDir::new("turn-finish");
    let (task, turns) = files(&dir);
    let out = dir.path().join("run");
    ok(&om_loop(
        &peer,
        &out,
        &task,
        &["--turns", turns.to_str().unwrap()],
    ));
    let (_, log) = read_run(&out);
    let indexes: Vec<u32> = log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::UserTurn(u) => Some(u.index),
            _ => None,
        })
        .collect();
    assert_eq!(indexes, vec![1, 2]);
    match log.entries().last().unwrap().body().kind {
        EntryKind::Close { outcome, .. } => assert_eq!(outcome, LoopOutcome::Finished),
        ref other => panic!("{other:?}"),
    }
    indexed(&dir, &out);
}

/// H-TURN-9: a bad file, a second `--turns` and `--turns` beside the
/// archive policy are refused, naming the fault, and nothing is written.
#[test]
fn h_turn_9_the_turns_option_refuses_before_anything_is_written() {
    let peer = Peer::start(&["finish-call"]);
    let dir = TempDir::new("turn-refuse");
    let (task, turns) = files(&dir);
    let bad = dir.path().join("bad.txt");
    std::fs::write(&bad, b"om-loop turns v1\nturn 2 01\na\n").unwrap();
    let missing = dir.path().join("missing.txt");

    let out = dir.path().join("bad-run");
    let e = refused(
        &om_loop(&peer, &out, &task, &["--turns", bad.to_str().unwrap()]),
        1,
    );
    assert!(
        e.contains("--turns: ") && e.contains("leading zero") && e.contains("turn=2"),
        "{e}"
    );
    assert!(!out.exists(), "nothing is written for a bad file");

    let out = dir.path().join("missing-run");
    let e = refused(
        &om_loop(&peer, &out, &task, &["--turns", missing.to_str().unwrap()]),
        1,
    );
    assert!(e.contains("cannot read the turns file"), "{e}");
    assert!(!out.exists());

    let t = turns.to_str().unwrap();
    for (flags, words) in [
        (vec!["--turns", t, "--turns", t], "--turns is given twice"),
        (
            vec![
                "--turns",
                t,
                "--archive-trigger-permille",
                "800",
                "--archive-keep-turns",
                "2",
            ],
            "--turns and --archive-trigger-permille",
        ),
    ] {
        let out = dir.path().join("usage");
        let e = refused(&om_loop(&peer, &out, &task, &flags), 2);
        assert!(e.starts_with(&format!("om-loop: {words}")), "{e}");
        assert!(!out.exists());
    }
}
