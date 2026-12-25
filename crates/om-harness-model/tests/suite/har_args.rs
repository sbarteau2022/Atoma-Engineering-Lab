//! Packets HAR-ARGS and HAR-NOTICE through the command: a call whose
//! arguments are not one strict JSON object is refused as before, and every
//! later request `om-loop` sends is one this repository's own chat edge reads
//! (`om_server::text::chat_history`, the history reader of
//! `om_server::TextEdge::prepare` before any template). The replies are the
//! protocol peer's fixtures, not a model's; the requests are the real bytes
//! the command sent, read back from its transcript.
//!
//! Provenance: written in this repository (packet HAR-ARGS, 2026-12-19,
//! found by RELAY-1 result 1; rewritten for packet HAR-NOTICE, found by
//! RELAY-1 result 3).

use super::common::om_loop_ceiling as om_loop;
use super::common::*;
use om_harness::ir::harness_loop::{ArgFault, CallRefusal, Disposition, NoticeRole};
use std::path::{Path, PathBuf};

fn task(dir: &TempDir) -> PathBuf {
    let path = dir.path().join("task.txt");
    std::fs::write(
        &path,
        "Create two small files, read them back, and report what they hold.",
    )
    .unwrap();
    path
}

/// The request bodies the command sent, in order.
fn requests(out: &Path) -> Vec<Vec<u8>> {
    let mut names: Vec<_> = std::fs::read_dir(out.join("transcript"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| n.ends_with("-request.json"))
        .collect();
    names.sort();
    names
        .iter()
        .map(|n| std::fs::read(out.join("transcript").join(n)).unwrap())
        .collect()
}

/// For each request: `None` when the chat edge reads its history, or the
/// edge's refusal.
fn edge_reads(out: &Path) -> Vec<Option<String>> {
    requests(out)
        .iter()
        .map(|body| {
            om_server::text::chat_history(body)
                .err()
                .map(|e| e.to_string())
        })
        .collect()
}

/// Packet HAR-NOTICE, on the wire: for each request after the first, `None`
/// when its messages are the request before it's, member for member, with
/// messages added at the end and none of them a user message; otherwise
/// what breaks that.
fn extensions(out: &Path) -> Vec<Option<String>> {
    let all: Vec<_> = requests(out).iter().map(|b| messages(b)).collect();
    all.windows(2)
        .map(|w| {
            let (before, after) = (&w[0], &w[1]);
            if after.len() < before.len() || after[..before.len()] != before[..] {
                return Some("an earlier message changed".to_string());
            }
            after[before.len()..]
                .iter()
                .find(|m| m["role"] == "user")
                .map(|m| format!("a user message was added: {m}"))
        })
        .collect()
}

/// The third call's arguments in RELAY-1's arm B: the object is not closed.
const CUT: &str = r#"{"script":"printf \"one\\ntwo\\nthree\\n\" > b.txt; ls -1""#;

/// RELAY-1's arm B, in this repository: five shell calls, the third with
/// arguments cut short, then finish.
fn arm_b() -> Vec<String> {
    let call = |id: &str, args: &str| format!("call\t{id}\tshell\t{args}");
    vec![
        call("c1", r#"{"script":"echo alpha > a.txt; ls"}"#),
        call("c2", r#"{"script":"cat a.txt; wc -c a.txt"}"#),
        call("c3", CUT),
        call("c4", r#"{"script":"sort -r b.txt 2>&1; ls -1"}"#),
        call("c5", r#"{"script":"grep -c a a.txt; echo checked"}"#),
        "finish-call".to_string(),
    ]
}

/// Packet HAR-NOTICE through the command: three identical shell calls in a
/// row earn the repeat warning, which rides at the end of the third call's
/// tool message instead of following it as a user message. Every request is
/// the request before it with messages added at its end, none of them a
/// user message, and every one is read by our own edge.
#[test]
fn h_notice_10_a_repeat_warning_rides_in_the_tool_message_through_om_loop() {
    let dir = TempDir::new("har-notice-repeat");
    let call = |id: &str| format!("call\t{id}\tshell\t{}", r#"{"script":"echo same"}"#);
    let script = [
        call("c1"),
        call("c2"),
        call("c3"),
        "finish-call".to_string(),
    ];
    let lines: Vec<&str> = script.iter().map(String::as_str).collect();
    let task = task(&dir);

    let peer = Peer::start(&lines);
    let out = dir.path().join("stable");
    ok(&om_loop(&peer, &out, &task, &[]));
    assert_eq!(edge_reads(&out), vec![None; 4]);
    assert_eq!(extensions(&out), vec![None; 3]);
    let (_, log) = read_run(&out);
    let t = turns(&log);
    assert_eq!(t[2].tail_notice, Some(NoticeRole::RepeatWarning));
    let m = messages(&requests(&out)[3]);
    let last = m.last().unwrap();
    assert_eq!(last["role"], "tool");
    assert_eq!(last["tool_call_id"], "c3");
    let content = last["content"].as_str().unwrap();
    let (result, rider) = content.split_at(content.rfind('\n').unwrap());
    // Packet HAR-LIVE: under the default plan the notice is a fact the loop
    // writes, with no instruction: the call, how often it was made, how
    // often in a row it returned the same result, and that result's digest
    // (the text above the rider).
    assert_eq!(
        rider,
        format!(
            "\n[harness notice: repeat_warning; after the {} bytes of this tool result above; text=\"Notice: the call \\\"shell\\\" with the same arguments has been made 3 times in this run; the last 3 of them returned the same result (result_sha256={}).\"]",
            result.len(),
            sha(result.as_bytes())
        )
    );
    assert_eq!(t[2].calls[0].shown, sha(content.as_bytes()));
}

/// Packet KIT-3, the owner's rule of 2026-12-24 ("it shouldn't persist a
/// tool call that is malformed"), through the command and on the wire. The
/// run is RELAY-1's arm B: the third call is not one strict JSON object, so
/// no later request holds it, its id or a result of it, the model is told
/// that nothing ran, the calls around it keep their native form, every
/// request is read by our own edge and extends the one before it, and the
/// run replays.
#[test]
fn kit3_a_malformed_call_is_on_no_later_request_and_nothing_stands_in_for_it() {
    let dir = TempDir::new("kit3-wire");
    let script = arm_b();
    let lines: Vec<&str> = script.iter().map(String::as_str).collect();
    let peer = Peer::start(&lines);
    let out = dir.path().join("run");
    ok(&om_loop(&peer, &out, &task(&dir), &[]));
    assert_eq!(edge_reads(&out), vec![None; 6]);
    // Request 4 adds the reply without its call and what the model is told,
    // which has no tool result to ride in; nothing sent before changed.
    let grown = extensions(&out);
    assert_eq!(
        (&grown[..2], &grown[3..]),
        (&vec![None; 2][..], &vec![None; 2][..])
    );
    assert!(
        grown[2]
            .as_ref()
            .unwrap()
            .starts_with("a user message was added"),
        "{grown:?}"
    );
    let run = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(run.contains("outcome: Finished"), "{run}");
    assert!(run.contains("replay: the same chain"), "{run}");
    assert!(run.contains("\nuntyped_calls: 1 "), "{run}");

    let sent = requests(&out);
    for request in &sent[3..] {
        let m = messages(request);
        let ids: Vec<&str> = m
            .iter()
            .filter_map(|x| x["tool_calls"].as_array())
            .flatten()
            .map(|c| c["id"].as_str().unwrap())
            .collect();
        assert!(!ids.contains(&"c3"), "{ids:?}");
        assert!(m.iter().all(|x| x["tool_call_id"] != "c3"));
        let all = serde_json::to_string(&m).unwrap();
        assert!(
            !all.contains("one\\\\ntwo"),
            "the call's text was sent: {all}"
        );
        assert!(!all.contains("arguments_head"), "{all}");
        let told = m
            .iter()
            .filter(|x| x["role"] == "user")
            .filter_map(|x| x["content"].as_str())
            .find(|t| t.contains("not one strict JSON document"))
            .expect("the model was told");
        assert!(
            told.contains("It did not run, so it has no output"),
            "{told}"
        );
    }
    let (_, log) = read_run(&out);
    let t = turns(&log);
    assert_eq!(
        t[2].calls[0].disposition,
        Disposition::Refused(CallRefusal::ArgsMalformed(ArgFault::NotJson))
    );
    assert!(!out.join("work").join("b.txt").exists());
}

/// A reply of `om-server` that opened a call and left the form; its own test
/// writes it (`reply.rs`).
const LEFT_FORM: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../om-server/tests/fixtures/reply-left-form.json"
);

/// The same rule on our own server, which reads calls out of the model's
/// text. When the text left the form of a call, the server gives the whole
/// text and says where the call opens; no later request holds the call, and
/// the model is told that nothing ran. The words before it stay.
#[test]
fn kit3_a_call_our_own_server_could_not_read_is_on_no_later_request() {
    let dir = TempDir::new("kit3-form");
    let peer = Peer::start(&[&format!("file\t{LEFT_FORM}"), "finish-call"]);
    let out = dir.path().join("run");
    ok(&om_loop(&peer, &out, &task(&dir), &[]));
    assert_eq!(edge_reads(&out), vec![None; 2]);
    let run = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(run.contains("outcome: Finished"), "{run}");
    assert!(run.contains("replay: the same chain"), "{run}");
    assert!(run.contains("\nuntyped_calls: 1 "), "{run}");
    let m = messages(&requests(&out)[1]);
    let all = serde_json::to_string(&m).unwrap();
    assert!(
        !all.contains("touch ran") && !all.contains("tool_call"),
        "{all}"
    );
    assert!(m.iter().any(|x| x["content"] == "Je l'écris.\n\n"), "{all}");
    assert!(
        all.contains("a tool call was opened and does not keep to its form")
            && all.contains("It did not run, so it has no output"),
        "{all}"
    );

    // The run goes on as well when what stood for the name is far too long for
    // one, and when the server is an older one, which says only why.
    let whole: serde_json::Value =
        serde_json::from_slice(&std::fs::read(LEFT_FORM).unwrap()).unwrap();
    let mut long = whole.clone();
    long["om"]["tool_calls"]["name"] = "a".repeat(400).into();
    let mut older = whole;
    older["om"]["tool_calls"] = serde_json::json!({"refused": "why"});
    for (name, reply) in [("long", long), ("older", older)] {
        let file = dir.path().join(name).with_extension("json");
        std::fs::write(&file, reply.to_string()).unwrap();
        let peer = Peer::start(&[&format!("file\t{}", file.display()), "finish-call"]);
        let out = dir.path().join(name);
        ok(&om_loop(&peer, &out, &task(&dir), &[]));
        let run = std::fs::read_to_string(out.join("run.txt")).unwrap();
        assert!(run.contains("outcome: Finished"), "{name}: {run}");
        assert!(run.contains("\nuntyped_calls: 1 "), "{name}: {run}");
        let later = String::from_utf8(requests(&out)[1].clone()).unwrap();
        assert!(!later.contains("touch ran"), "{name}: {later}");
    }
}
