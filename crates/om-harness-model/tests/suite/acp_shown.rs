//! What `om-loop acp` shows of each call, how long a message it takes, what
//! it records of the server that answered, and where its walk for control
//! files ends.
//!
//! Provenance: written in this repository (2026-12-30).

use super::acp_edge::{call, open_session, prompt, set_mode, updates, Editor};
use super::common::*;
use om_harness::ir::harness_loop::{EntryKind, LoopOutcome, ModelFailureKind};
use om_harness_model::acp::{control_files, next_step, MAX_LINE_BYTES, MAX_SHOWN_OUTPUT};
use om_ir::digest::Digest32;
use serde_json::{json, Value};

fn session(tag: &str, fixtures: &[&str], extra: &[&str]) -> (TempDir, Peer, Editor, String) {
    let dir = TempDir::new(tag);
    let project = dir.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let peer = Peer::start(fixtures);
    let mut editor = Editor::start(&peer, &dir.path().join("sessions"), extra);
    let session = open_session(&mut editor, &project);
    (dir, peer, editor, session)
}

#[test]
fn each_call_is_shown_with_its_title_its_end_and_its_output_to_the_bound() {
    let long = format!(": {}", "a".repeat(98));
    let bytes = |n: usize| format!("head -c {n} /dev/zero | tr '\\0' b");
    let scripts = [
        long.clone(),
        format!("{long}a"),
        "true\n\n".to_string(),
        bytes(MAX_SHOWN_OUTPUT),
        bytes(MAX_SHOWN_OUTPUT + 1),
        "exit 3".to_string(),
    ];
    let mut fixtures: Vec<String> = scripts
        .iter()
        .map(|s| call("c", "shell", json!({ "script": s })))
        .collect();
    fixtures.push("reasoned-text\tthinking\tdone".to_string());
    let fixtures: Vec<&str> = fixtures.iter().map(String::as_str).collect();
    let (_dir, _peer, mut editor, session) = session("acp-shown", &fixtures, &[]);
    prompt(&mut editor, 6, &session, "Go.");
    let (_, notes) = editor.until(6, None);
    editor.close();

    let thoughts = updates(&notes, "agent_thought_chunk");
    let thoughts: Vec<_> = thoughts.iter().map(|u| &u["content"]["text"]).collect();
    assert_eq!(thoughts, ["thinking"]);
    let titles = updates(&notes, "tool_call");
    let titles: Vec<_> = titles
        .iter()
        .map(|u| u["title"].as_str().unwrap())
        .collect();
    assert_eq!(
        titles[..3],
        [long.clone(), format!("{long} …"), "true".to_string()]
    );

    let states = updates(&notes, "tool_call_update");
    let running = states.iter().filter(|u| u["status"] == "in_progress");
    assert_eq!(running.count(), scripts.len());
    let ends: Vec<(&str, &str)> = states
        .iter()
        .filter(|u| u["status"] != "in_progress")
        .map(|u| {
            let text = u["content"][0]["content"]["text"].as_str().unwrap();
            (u["status"].as_str().unwrap(), text)
        })
        .collect();
    for (n, cut, status) in [(3, false, "completed"), (4, true, "completed")] {
        assert_eq!(ends[n].0, status);
        let told = ends[n].1.contains("[1 more bytes not shown here");
        assert_eq!((told, ends[n].1.contains("more bytes")), (cut, cut), "{n}");
        assert!(!ends[n].1.contains("[Exited"), "{n}");
    }
    assert_eq!(ends[5].0, "failed");
    assert!(ends[5].1.contains("[Exited(3)]"), "{}", ends[5].1);
}

#[test]
fn a_message_is_taken_to_its_longest_and_no_further() {
    let (_dir, _peer, mut editor, session) = session("acp-line", &["text\tdone"], &[]);
    for (id, len) in [
        (7, MAX_LINE_BYTES),
        (8, MAX_LINE_BYTES + 1),
        (9, MAX_LINE_BYTES + 100_000),
    ] {
        let message = |pad: usize| {
            json!({"jsonrpc":"2.0","id":id,"method":"session/set_mode",
                "params":{"sessionId": session, "modeId": "auto", "pad": "a".repeat(pad)}})
        };
        let pad = len - message(0).to_string().len();
        editor.send(message(pad));
        let answer = editor.next();
        let taken = len <= MAX_LINE_BYTES;
        let expected = if taken { json!(id) } else { Value::Null };
        assert_eq!(answer["id"], expected, "{len}: {answer}");
        assert_eq!(answer.get("error").is_none(), taken, "{len}: {answer}");
    }
    editor.close();
}

/// A rate-limited attempt is waited out (two seconds) before the next, and
/// the record of a sealed run names what the server said of each answer.
#[test]
fn a_run_waits_before_a_retry_and_records_who_answered() {
    let record = "ab".repeat(32);
    let answer =
        format!("served\t77\theader\tx-om-ticket\t5\theader\tx-om-record\t{record}\ttext\tdone");
    let fixtures = ["http\t429", &answer];
    let (dir, _peer, mut editor, session) = session("acp-served", &fixtures, &["--seal"]);
    let started = std::time::Instant::now();
    prompt(&mut editor, 6, &session, "Go.");
    editor.until(6, None);
    assert!(started.elapsed().as_millis() >= 2000);
    editor.close();
    let (_, log) = read_run(&dir.path().join("sessions").join(&session).join("run-1"));
    let served: Vec<_> = log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Sealed { request_id, at, .. } => Some((*request_id, *at)),
            _ => None,
        })
        .collect();
    let at = (Digest32([0xab; 32]), 5);
    assert_eq!(served, [(None, None), (Some(77), Some(at))]);
}

#[test]
fn every_closed_run_that_has_a_next_step_says_it() {
    use LoopOutcome as O;
    use ModelFailureKind as K;
    for (outcome, says) in [
        (O::TokenCeiling, Some("--token-ceiling")),
        (O::ContextWindow, Some("--context-window")),
        (O::IdleLimit, Some("without calling a tool")),
        (O::ModelFailed(K::RateLimited), Some("429")),
        (O::ModelFailed(K::Malformed), None),
    ] {
        let step = next_step(&outcome);
        assert_eq!(step.is_some(), says.is_some(), "{outcome:?}");
        assert!(step.unwrap_or_default().contains(says.unwrap_or_default()));
    }
}

/// The walk's depth inside a git directory, under `modules/` and under the
/// hooks folder, the section `core.hooksPath` is read from, and the walk's
/// bound on entries.
#[test]
fn the_walk_for_control_files_ends_where_it_says() {
    let dir = TempDir::new("acp-walk");
    let root = std::fs::canonicalize(dir.path()).unwrap().join("project");
    // Submodules inside submodules, three deep and no further.
    let nested = [
        ".git/modules/s",
        ".git/modules/s/modules/s",
        ".git/modules/s/modules/s/modules/s",
        ".git/modules/s/modules/s/modules/s/modules/s",
    ];
    // A submodule's name of four parts is found, one of five is not.
    let named = [".git/modules/a/b/c/d", ".git/modules/e/f/g/h/i"];
    for at in nested.iter().chain(&named) {
        write(&root, &format!("{at}/config"), "x");
    }
    for at in [".git/hooks/a/b/in", ".git/hooks/a/b/c/out", "hk/out"] {
        write(&root, at, "x");
    }
    write(&root, ".git/config", "[core]\n[alias]\n\thooksPath = hk\n");
    let found: Vec<_> = control_files(&root).into_keys().collect();
    let mut expected = vec![".git/config".to_string(), ".git/hooks/a/b/in".to_string()];
    let listed = nested[..3].iter().chain(&named[..1]);
    expected.extend(listed.map(|at| format!("{at}/config")));
    expected.sort();
    assert_eq!(found, expected);

    let many = root.with_file_name("many");
    std::fs::create_dir_all(&many).unwrap();
    for i in 0..50_000 {
        std::fs::File::create(many.join(i.to_string())).unwrap();
    }
    assert!(control_files(&many).is_empty());
    std::fs::File::create(many.join("one-more")).unwrap();
    let stopped: Vec<_> = control_files(&many).into_keys().collect();
    assert!(
        stopped.len() == 1 && stopped[0].starts_with("(walk stopped"),
        "{stopped:?}"
    );
}

#[test]
fn a_session_takes_no_unjailed_option_and_no_task_file() {
    let dir = TempDir::new("acp-options");
    let sessions = dir.path().join("sessions");
    for (more, says) in [
        (&["--gate", "true"][..], "runs without the shell jail"),
        (&["task.txt"], "takes its task from the editor"),
    ] {
        let mut args = vec!["acp", "--sessions", sessions.to_str().unwrap()];
        args.extend(["--endpoint", "http://127.0.0.1:1", "--model", "m"]);
        args.extend(more);
        let o = om_loop_args(&args);
        let said = String::from_utf8_lossy(&o.stderr).into_owned();
        assert!(
            !o.status.success() && said.contains(says),
            "{more:?}: {said}"
        );
    }
}

/// A `cwd` that is not a folder is refused; the blocks of a prompt reach the
/// model as separate paragraphs; and an editor that goes away while asked
/// for a permission does not leave the agent waiting.
#[test]
fn a_session_refuses_a_file_joins_its_blocks_and_ends_with_its_editor() {
    let fixtures = [&call("c", "shell", json!({"script": "true"}))[..]];
    let (dir, peer, mut editor, session) = session("acp-ends", &fixtures, &[]);
    set_mode(&mut editor, 4, &session, "ask");
    let file = dir.path().join("file");
    std::fs::write(&file, "x").unwrap();
    editor.send(json!({"jsonrpc":"2.0","id":5,"method":"session/new",
        "params":{"cwd": file, "mcpServers": []}}));
    let (answer, _) = editor.until(5, None);
    let why = answer["error"]["message"].as_str().unwrap();
    assert!(why.contains("is not a directory"), "{answer}");
    editor.send(
        json!({"jsonrpc":"2.0","id":6,"method":"session/prompt","params":{
        "sessionId": session,
        "prompt": [{"type":"text","text":"First."}, {"type":"text","text":"Second."}]}}),
    );
    while editor.next()["method"] != "session/request_permission" {}
    let asked = String::from_utf8_lossy(&peer.request(1)).into_owned();
    assert!(asked.contains("\"First.\\n\\nSecond.\""), "{asked}");
    editor.close();
}
