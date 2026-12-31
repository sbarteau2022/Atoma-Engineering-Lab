//! What `om-loop acp` answers an editor: to a permission it gave or took
//! back, to a cancel, to a request it cannot take and when its own record
//! cannot be written; and which files it watches.
//!
//! Provenance: written in this repository (2026-12-30).

use super::acp_edge::{call, open_session, prompt, said_of, set_mode, Editor};
use super::common::*;
use om_harness_model::acp::{control_files, MAX_PROMPT_BYTES};
use serde_json::{json, Value};
use std::process::Command;

/// Sends a prompt in `ask` mode whose one call is a shell's, answers its
/// permission request with `outcome` (after a cancel, when `cancel`), and
/// returns why the turn stopped and everything the editor was told.
fn answered(tag: &str, outcome: Value, cancel: bool) -> (bool, String, String) {
    let dir = TempDir::new(tag);
    let project = dir.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let sessions = dir.path().join("sessions");
    let peer = Peer::start(&[
        &call("c1", "shell", json!({"script": "touch ran"})),
        "text\tdone",
    ]);
    let mut editor = Editor::start(&peer, &sessions, &[]);
    let session = open_session(&mut editor, &project);
    set_mode(&mut editor, 5, &session, "ask");
    prompt(&mut editor, 6, &session, "One.");
    let mut told = String::new();
    let done = loop {
        let v = editor.next();
        if v.get("id") == Some(&json!(6)) && v.get("method").is_none() {
            break v;
        }
        told += &v.to_string();
        if v["method"] == "session/request_permission" {
            if cancel {
                editor.send(
                    json!({"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId": session}}),
                );
            }
            editor.send(json!({"jsonrpc": "2.0", "id": v["id"], "result": {"outcome": outcome}}));
        }
    };
    let ran = project.join("ran").exists();
    editor.close();
    let stop = done["result"]["stopReason"].as_str().unwrap().to_string();
    (ran, stop, told)
}

#[test]
fn each_answer_to_a_permission_request_does_what_it_says() {
    let selected = |id: &str| json!({"outcome": "selected", "optionId": id});
    for (outcome, cancel, ran, stop, told) in [
        (selected("allow-once"), false, true, "end_turn", "completed"),
        (
            selected("reject-once"),
            false,
            false,
            "end_turn",
            "the user rejected",
        ),
        (
            json!({"outcome": "cancelled"}),
            false,
            false,
            "cancelled",
            "cancelled",
        ),
        (selected("allow-once"), true, true, "cancelled", "completed"),
    ] {
        let got = answered("acp-answer", outcome.clone(), cancel);
        assert_eq!((got.0, got.1.as_str()), (ran, stop), "{outcome} {cancel}");
        assert!(got.2.contains(told), "{outcome}: {}", got.2);
    }
}

/// A session id that is well formed and names no session is answered, and a
/// prompt is refused only past its longest.
#[test]
fn an_unknown_session_and_a_prompt_too_long_are_refused() {
    let dir = TempDir::new("acp-refused");
    let project = dir.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let sessions = dir.path().join("sessions");
    let peer = Peer::start(&["text\tdone"]);
    let mut editor = Editor::start(&peer, &sessions, &[]);
    let session = open_session(&mut editor, &project);
    let unknown = "om-0000000000000000";
    assert_ne!(session, unknown);
    set_mode_answer(&mut editor, 3, unknown, "ask", -32002);
    for (id, len, refused) in [
        (4, MAX_PROMPT_BYTES + 1, true),
        (6, MAX_PROMPT_BYTES + 2, true),
        (5, MAX_PROMPT_BYTES, false),
    ] {
        prompt(&mut editor, id, &session, &"a".repeat(len));
        let (done, _) = editor.until(id, None);
        assert_eq!(
            done["error"]["code"] == -32602,
            refused,
            "{}",
            done["error"]
        );
    }
    editor.close();
}

fn set_mode_answer(editor: &mut Editor, id: i64, session: &str, mode: &str, code: i64) {
    editor.send(json!({"jsonrpc":"2.0","id":id,"method":"session/set_mode","params":{"sessionId": session, "modeId": mode}}));
    let (answer, _) = editor.until(id, None);
    assert_eq!(answer["error"]["code"], code, "{answer}");
}

/// Once `edge.log` takes no more, `auto` is refused: the file size limit of
/// the process stands in for a full disk.
#[test]
fn auto_is_refused_when_the_change_cannot_be_recorded() {
    let dir = TempDir::new("acp-full");
    let project = dir.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let sessions = dir.path().join("sessions");
    let peer = Peer::start(&[]);
    let mut command = Command::new("/bin/sh");
    // Its standard error goes nowhere: the limit would also stop it where the
    // test run's own output is a file.
    command
        .args([
            "-c",
            "trap '' XFSZ; ulimit -f 1; exec \"$0\" \"$@\" 2>/dev/null",
        ])
        .arg(recorder_path());
    let (model, patience) = super::acp_edge::of_peer(&peer);
    let mut editor = Editor::spawn(
        names_no_proxy(&mut command),
        &model,
        &sessions,
        &[],
        patience,
    );
    let session = open_session(&mut editor, &project);
    let full = (10..400).any(|id| {
        editor.send(json!({"jsonrpc":"2.0","id":id,"method":"session/set_mode","params":{"sessionId": session, "modeId": "ask"}}));
        let (_, notes) = editor.until(id, None);
        said_of(&notes).contains("could not write")
    });
    assert!(full, "edge.log never filled");
    set_mode_answer(&mut editor, 500, &session, "auto", -32603);
    editor.close();
}

/// The walk for control files: what is a control file by name or link, what
/// it does not go into, and where its depth ends.
#[test]
fn the_control_files_are_these_and_no_others() {
    let dir = TempDir::new("acp-control");
    let root = std::fs::canonicalize(dir.path()).unwrap().join("project");
    let outside = root.with_file_name("outside");
    for (at, name) in [
        (&root, "plain/.vscode"),
        (&root, "sub/unnamed"),
        (&root, "target/x/.mcp.json"),
        (&root, "node_modules/x/.mcp.json"),
        (&outside, "tasks.json"),
        (&root, "a/b/c/d/e/f/.mcp.json"),
    ] {
        write(at, name, "x");
    }
    std::os::unix::fs::symlink("sub", root.join("other")).unwrap();
    std::os::unix::fs::symlink(&outside, root.join(".zed")).unwrap();
    let names = |root| control_files(root).into_keys().collect::<Vec<_>>();
    assert_eq!(names(&root), [".zed", "a/b/c/d/e/f/.mcp.json"]);
    write(&root, "a/b/c/d/e/f/g/.mcp.json", "x");
    assert_eq!(names(&root).len(), 3);
    assert!(names(&root)[0].starts_with("(walk stopped"));
}

/// A prompt's warning names what changed and nothing else, and the note that
/// the walk stopped is said once in a session.
#[test]
fn the_warning_names_only_what_changed() {
    let dir = TempDir::new("acp-changed");
    let project = dir.path().join("project");
    write(&project, ".mcp.json", "{}");
    write(&project, ".gitmodules", "");
    write(&project, "a/b/c/d/e/f/g/h", "");
    let sessions = dir.path().join("sessions");
    let peer = Peer::start(&[
        &call("c1", "shell", json!({"script": "rm .gitmodules"})),
        "text\tone",
        "text\ttwo",
    ]);
    let mut editor = Editor::start(&peer, &sessions, &[]);
    let session = open_session(&mut editor, &project);
    let mut said = Vec::new();
    for id in [6, 7] {
        prompt(&mut editor, id, &session, "Go.");
        let (_, notes) = editor.until(id, None);
        said.push(said_of(&notes));
    }
    editor.close();
    assert!(said[0].contains("\".gitmodules\" (removed)"), "{}", said[0]);
    assert!(!said[0].contains(".mcp.json\" ("), "{}", said[0]);
    assert!(
        said[0].contains("walk") || said[0].contains("stops after"),
        "{}",
        said[0]
    );
    assert!(!said[1].contains("stops after"), "{}", said[1]);
}
