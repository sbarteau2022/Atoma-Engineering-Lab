//! Packet HAR-LIVE through the command: the reasoning text an endpoint
//! returns is sent back on its message, the summary request after the wall
//! keeps the tool list and the earlier request's bytes, and `run.txt`
//! states the wall's limits. The replies are the protocol peer's fixtures,
//! not a model's; the requests are the real bytes the command sent, read
//! back from its transcript and from the peer's own log.
//!
//! Provenance: written in this repository (packet HAR-LIVE, 2026-12-19,
//! found by eight live runs through the relay).

use super::common::*;
use om_harness::{replay_loop, DirStore, LoopLog};
use om_ir::harness::Digest32;
use om_ir::harness_loop::{
    CallRefusal, Disposition, EntryKind, LoopPlan, NoticeRole, SkipCause, TurnBody, TurnShape,
};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::Instant;

fn om_loop(peer: &Peer, out: &Path, task: &Path, extra: &[&str]) -> Output {
    Command::new(recorder_path())
        .args(["--endpoint", &peer.base(), "--model", "peer-model", "--out"])
        .arg(out)
        .args(["--context-window", "8192", "--token-ceiling", "200000"])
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

fn hex(text: &str) -> Digest32 {
    let text = text.trim();
    assert_eq!(text.len(), 64, "{text}");
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap();
    }
    Digest32(out)
}

fn task(dir: &TempDir) -> PathBuf {
    let path = dir.path().join("task.txt");
    std::fs::write(&path, "Say what the two commands print.").unwrap();
    path
}

/// The plan and the verified log of a run folder, replayed from its store.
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

fn count(hay: &[u8], needle: &[u8]) -> usize {
    hay.windows(needle.len()).filter(|w| *w == needle).count()
}

fn messages(body: &[u8]) -> Vec<serde_json::Value> {
    let v: serde_json::Value = serde_json::from_slice(body).unwrap();
    v["messages"].as_array().unwrap().clone()
}

/// The reasoning text of the fixture: a quote, a backslash, a character
/// outside ASCII and spaces at both ends, so "verbatim" has something to
/// lose.
const REASONING: &str = "  step 1: \"read\" C:\\dir \u{e9}  ";

/// The same text as the request must hold it: the member and its JSON
/// string.
const SENT_BACK: &str = "\"reasoning_content\":\"  step 1: \\\"read\\\" C:\\\\dir \u{e9}  \"";

/// A peer that returns reasoning with its first reply and, like an endpoint
/// that requires it back, answers 400 to any later request without it.
fn requiring_peer() -> Peer {
    let call = r#"{"script":"echo one"}"#;
    Peer::start(&[
        &format!("reasoned-call\t{REASONING}\tc1\tshell\t{call}"),
        &format!("needs\t{SENT_BACK}\tcall\tc2\tshell\t{call}"),
        &format!("needs\t{SENT_BACK}\tfinish-call"),
    ])
}

/// F-L1 through the command. The endpoint returns reasoning with its first
/// reply and requires it on every later request. By default `om-loop` sends
/// it back verbatim on that message, on that message only, and the run
/// finishes; every request is one our own chat edge reads. With
/// `--pre-live-plan` the second request has no such member and the endpoint
/// refuses it, which is what a live run found.
#[test]
fn f_l1_reasoning_is_sent_back_to_an_endpoint_that_requires_it() {
    let dir = TempDir::new("har-live-reasoning");
    let task = task(&dir);

    let peer = requiring_peer();
    let out = dir.path().join("live");
    ok(&om_loop(&peer, &out, &task, &[]));
    let text = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(text.contains("outcome: Finished"), "{text}");
    assert!(text.contains("replay: the same chain"), "{text}");
    let bodies: Vec<Vec<u8>> = (1..=3).map(|n| peer.request_body(n)).collect();
    assert_eq!(count(&bodies[0], b"reasoning_content"), 0);
    for body in &bodies[1..] {
        assert_eq!(count(body, SENT_BACK.as_bytes()), 1);
        assert_eq!(count(body, b"reasoning_content"), 1);
        assert!(om_server::text::chat_history(body).is_ok());
    }
    let m = messages(&bodies[2]);
    let assistants: Vec<&serde_json::Value> =
        m.iter().filter(|x| x["role"] == "assistant").collect();
    assert_eq!(assistants.len(), 2);
    assert_eq!(assistants[0]["reasoning_content"], REASONING);
    assert!(assistants[1].get("reasoning_content").is_none());
    // The request is the request before it with messages added at its end.
    assert_eq!(messages(&bodies[1])[..], m[..messages(&bodies[1]).len()]);
    let (plan, _) = read_run(&out);
    assert_eq!(&plan.encode()[12..14], &[11, 0]);

    let peer = requiring_peer();
    let old = dir.path().join("pre-live");
    let result = om_loop(&peer, &old, &task, &["--pre-live-plan"]);
    let text = std::fs::read_to_string(old.join("run.txt")).unwrap_or_else(|e| {
        panic!(
            "no run.txt: {e}: {}",
            String::from_utf8_lossy(&result.stderr)
        )
    });
    assert!(text.contains("outcome: ModelFailed(BadRequest)"), "{text}");
    assert_eq!(count(&peer.request_body(2), b"reasoning_content"), 0);
    let (plan, _) = read_run(&old);
    assert_eq!(&plan.encode()[12..14], &[9, 0]);
}

/// A `reasoning_content` that is not a string is a malformed reply to the
/// plan that keeps reasoning, and nothing at all to the plan of before,
/// which reads the reply as it always did.
#[test]
fn f_l1_reasoning_of_another_kind_is_malformed_only_where_it_is_read() {
    let dir = TempDir::new("har-live-kind");
    let task = task(&dir);
    for (name, flags, outcome) in [
        ("live", &[][..], "outcome: ModelFailed(Malformed)"),
        ("pre", &["--pre-live-plan"][..], "outcome: Finished"),
        ("legacy", &["--legacy-history"][..], "outcome: Finished"),
    ] {
        let peer = Peer::start(&["reasoning-not-text"]);
        let out = dir.path().join(name);
        om_loop(&peer, &out, &task, flags);
        let text = std::fs::read_to_string(out.join("run.txt")).unwrap();
        assert!(text.contains(outcome), "{name}: {text}");
        assert!(text.contains("replay: the same chain"), "{name}: {text}");
    }
}

/// The plan `--pre-live-plan` builds is the default plan without the live
/// policy, and the flags that cannot mean anything together are refused
/// before anything is written.
#[test]
fn the_pre_live_plan_is_the_default_plan_without_the_live_policy() {
    let dir = TempDir::new("har-live-plan");
    let task = task(&dir);
    let run = |name: &str, flags: &[&str]| {
        let peer = Peer::start(&["finish-call"]);
        let out = dir.path().join(name);
        ok(&om_loop(&peer, &out, &task, flags));
        (
            LoopPlan::decode(&std::fs::read(out.join("plan.bin")).unwrap()).unwrap(),
            std::fs::read_to_string(out.join("run.txt")).unwrap(),
        )
    };
    let (live, live_text) = run("live", &[]);
    let (pre, pre_text) = run("pre", &["--pre-live-plan"]);
    let (graced, graced_text) = run(
        "graced",
        &[
            "--summary-grace-seconds",
            "7",
            "--model-call-seconds",
            "20",
            "--wall-seconds",
            "90",
        ],
    );
    assert_eq!(&live.encode()[12..14], &[11, 0]);
    assert_eq!(&pre.encode()[12..14], &[9, 0]);
    assert_eq!(
        live.parts().policy.live.unwrap().summary_grace_millis,
        30_000
    );
    let mut parts = live.parts().clone();
    parts.policy.live = None;
    assert_eq!(LoopPlan::new(parts).unwrap().encode(), pre.encode());
    assert_eq!(
        graced.parts().policy.live.unwrap().summary_grace_millis,
        7_000
    );

    // run.txt states the wall, the two limits and the longest run.
    assert!(
        graced_text.contains(
            "wall_millis: 90000\n\
             model_call_limit_millis: min(20000, time left to the wall), never under 1000\n\
             summary_grace_millis: 7000\n\
             summary_call_limit_millis: min(20000, 7000) = 7000\n\
             longest_run_millis: 90000 + 1000 + 7000 = 98000 (plus the loop's own work and the ports that take no limit from the wall: verifier, memory, workspace, code)\n"
        ),
        "{graced_text}"
    );
    assert!(
        live_text.contains("summary_grace_millis: 30000\n"),
        "{live_text}"
    );
    assert!(!pre_text.contains("summary_grace_millis"), "{pre_text}");
    assert!(!pre_text.contains("longest_run_millis"), "{pre_text}");

    for (n, (flags, words)) in [
        (
            &["--pre-live-plan", "--summary-grace-seconds", "5"][..],
            "--summary-grace-seconds and --pre-live-plan",
        ),
        (
            &["--legacy-history", "--summary-grace-seconds", "5"][..],
            "--summary-grace-seconds and --legacy-history",
        ),
        (
            &["--summary-grace-seconds", "0"][..],
            "--summary-grace-seconds is outside 1 to 86400 (given 0)",
        ),
        (
            &["--summary-grace-seconds", "86401"][..],
            "--summary-grace-seconds is outside 1 to 86400 (given 86401)",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let peer = Peer::start(&["finish-call"]);
        let out = dir.path().join(format!("refused-{n}"));
        let result = om_loop(&peer, &out, &task, flags);
        assert_eq!(result.status.code(), Some(2), "{flags:?}");
        let said = String::from_utf8_lossy(&result.stderr);
        assert!(said.contains(words), "{flags:?}: {said}");
        assert!(!out.exists(), "{flags:?} wrote a run folder");
    }
}

/// F-L2 and F-L3 through the command, on a real clock: a wall of 2 seconds,
/// a tool call that would take 30. The call is stopped at the wall, and the
/// summary request that follows is the request before it up to the end of
/// that request's messages, byte for byte, with the same tool list after
/// its own; the time-up notice rides in the tool result. The call the
/// summary reply makes is recorded as skipped and not run. The whole run
/// ends within the bound `run.txt` states.
#[test]
fn f_l2_the_summary_request_holds_the_request_before_it_byte_for_byte() {
    let dir = TempDir::new("har-live-summary");
    let task = task(&dir);
    let peer = Peer::start(&[
        "call\tc1\tshell\t{\"script\":\"sleep 30\"}",
        "reasoned-call\tthinking\tc2\tshell\t{\"script\":\"echo late > late.txt\"}",
    ]);
    let out = dir.path().join("run");
    let started = Instant::now();
    ok(&om_loop(
        &peer,
        &out,
        &task,
        &[
            "--wall-seconds",
            "2",
            "--summary-grace-seconds",
            "3",
            "--model-call-seconds",
            "5",
        ],
    ));
    let took = started.elapsed();
    let text = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(text.contains("outcome: TimeBudget"), "{text}");
    assert!(text.contains("replay: the same chain"), "{text}");
    assert!(
        text.contains("longest_run_millis: 2000 + 1000 + 3000 = 6000 "),
        "{text}"
    );
    assert!(took.as_millis() < 6_000 + 4_000, "the run took {took:?}");

    let (before, summary) = (peer.request_body(1), peer.request_body(2));
    let close = b"],\"tools\":[";
    assert_eq!(count(&before, close), 1);
    assert_eq!(count(&summary, close), 1);
    let at = |b: &[u8]| b.windows(close.len()).position(|w| w == close).unwrap();
    // Everything of the earlier request up to the end of its last message.
    let kept = &before[..at(&before)];
    assert_eq!(&summary[..kept.len()], kept);
    assert_eq!(
        &summary[kept.len()..kept.len() + 20],
        b",{\"role\":\"assistant\""
    );
    // After the messages the two requests differ in the token limit only.
    let tail = |b: &[u8]| {
        let mut v: serde_json::Value = serde_json::from_slice(b).unwrap();
        let o = v.as_object_mut().unwrap();
        o.remove("messages");
        let tokens = o.remove("max_tokens").unwrap();
        (v, tokens)
    };
    let ((tail_before, tokens_before), (tail_summary, tokens_summary)) =
        (tail(&before), tail(&summary));
    assert_eq!(tail_summary, tail_before);
    assert!(!tail_summary["tools"].as_array().unwrap().is_empty());
    assert_ne!(tokens_summary, tokens_before);
    let m = messages(&summary);
    assert_eq!(m.len(), messages(&before).len() + 2);
    let last = m.last().unwrap();
    assert_eq!(last["role"], "tool");
    assert!(
        last["content"]
            .as_str()
            .unwrap()
            .contains("\n[harness notice: time_up; after the "),
        "{last}"
    );
    assert!(om_server::text::chat_history(&summary).is_ok());

    let (_, log) = read_run(&out);
    let t = turns(&log);
    assert_eq!(t.len(), 2);
    assert_eq!(t[1].shape, TurnShape::Summary);
    assert_eq!(t[1].lead_notice, Some(NoticeRole::TimeUp));
    assert_eq!(
        t[1].calls[0].disposition,
        Disposition::Refused(CallRefusal::Skipped(SkipCause::TimeUp))
    );
    assert!(!out.join("work").join("late.txt").exists());
    let found = std::process::Command::new("find")
        .arg(&out)
        .args(["-name", "late.txt"])
        .output()
        .unwrap();
    assert!(found.stdout.is_empty(), "the summary reply's call ran");
}
