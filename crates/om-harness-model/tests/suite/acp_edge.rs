//! `om-loop acp` (packet ACP-1), driven as the editor drives it: a client
//! that writes ACP JSON-RPC lines on the program's stdin and reads its
//! stdout, against the protocol peer as the model endpoint. The peer is a
//! conformance fixture, not a model: the test chooses the replies.
//!
//! Provenance: written in this repository (2026-12-25). No code from other
//! repositories.

use super::common::*;
use om_harness::ir::harness_loop::{EntryKind, LoopOutcome};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

/// Whether this system's jail keeps `rel` (a path under the project) from
/// the run's commands: on a Mac every path with a part named one of
/// om-jail's control names, in any case. Where it does, a test that writes
/// there checks the write did not happen; elsewhere, that it was named.
fn kept(rel: &str) -> bool {
    om_harness::jail::KEEPS_CONTROL_FILES
        && rel
            .split('/')
            .any(|c| om_harness::jail::CONTROL_NAMES.contains(&c.to_lowercase().as_str()))
}

/// `shown` was named in `said`, or, where the jail keeps `disk`, nothing
/// stands at `disk` and `shown` was not named.
fn named_or_kept(said: &str, project: &Path, shown: &str, disk: &str) {
    if kept(disk) {
        assert!(
            std::fs::symlink_metadata(project.join(disk)).is_err(),
            "{disk} was written through a jail that keeps it"
        );
        assert!(!said.contains(shown), "{shown} named though kept: {said}");
    } else {
        assert!(said.contains(shown), "{shown} not named: {said}");
    }
}

pub(super) fn call(id: &str, tool: &str, args: Value) -> String {
    format!("call\t{id}\t{tool}\t{args}")
}

/// An editor: writes requests, collects every line the agent writes.
pub(super) struct Editor {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: mpsc::Receiver<Value>,
    seen: Vec<Value>,
    /// How long a line from the agent is waited for.
    patience: Duration,
}

/// The options that name a peer as the model, and the wait for its lines.
pub(super) fn of_peer(peer: &Peer) -> ([String; 7], Duration) {
    let options = [
        "--endpoint",
        &peer.base(),
        "--model",
        "peer-model",
        "--context-window",
        "8192",
        "--tokens-unlimited",
    ]
    .map(String::from);
    (options, Duration::from_secs(60))
}

impl Editor {
    pub(super) fn start(peer: &Peer, sessions: &Path, extra: &[&str]) -> Editor {
        let (model, patience) = of_peer(peer);
        Editor::spawn(
            names_no_proxy(&mut Command::new(recorder_path())),
            &model,
            sessions,
            extra,
            patience,
        )
    }

    /// An editor of an agent that asks a served model (packet CITE-1, the
    /// live chat of `cite_judge`). `model` is the options that name it and
    /// bound it; a line is waited for as long as `patience`, since a served
    /// model's call can take minutes.
    pub(super) fn start_served(
        model: &[String],
        sessions: &Path,
        extra: &[&str],
        patience: Duration,
    ) -> Editor {
        Editor::spawn(
            names_no_proxy(&mut Command::new(recorder_path())),
            model,
            sessions,
            extra,
            patience,
        )
    }

    fn start_with_home(peer: &Peer, sessions: &Path, home: &Path) -> Editor {
        let mut command = Command::new(recorder_path());
        command.env("HOME", home);
        let (model, patience) = of_peer(peer);
        Editor::spawn(
            names_no_proxy(&mut command),
            &model,
            sessions,
            &[],
            patience,
        )
    }

    pub(super) fn spawn(
        command: &mut Command,
        model: &[String],
        sessions: &Path,
        extra: &[&str],
        patience: Duration,
    ) -> Editor {
        let mut child = command
            .arg("acp")
            .arg("--sessions")
            .arg(sessions)
            .args(model)
            .args(extra)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("om-loop acp did not start");
        let stdout: ChildStdout = child.stdout.take().unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let line = line.unwrap();
                let v: Value = serde_json::from_str(&line).unwrap_or_else(|e| {
                    panic!("the agent wrote a line that is not JSON ({e}): {line}")
                });
                if tx.send(v).is_err() {
                    break;
                }
            }
        });
        Editor {
            stdin: child.stdin.take(),
            child,
            lines: rx,
            seen: Vec::new(),
            patience,
        }
    }

    pub(super) fn send(&mut self, v: Value) {
        let stdin = self.stdin.as_mut().unwrap();
        writeln!(stdin, "{v}").unwrap();
        stdin.flush().unwrap();
    }

    pub(super) fn next(&mut self) -> Value {
        let v = self
            .lines
            .recv_timeout(self.patience)
            .unwrap_or_else(|_| panic!("no line from the agent; seen so far: {:#?}", self.seen));
        self.seen.push(v.clone());
        v
    }

    /// Reads until the answer to request `id`; returns it and the
    /// notifications before it. Answers a permission request with `choice`.
    pub(super) fn until(&mut self, id: i64, choice: Option<&str>) -> (Value, Vec<Value>) {
        let mut notes = Vec::new();
        loop {
            let v = self.next();
            if v.get("id") == Some(&json!(id)) && v.get("method").is_none() {
                return (v, notes);
            }
            if v["method"] == "session/request_permission" {
                let answer = match choice {
                    Some(option) => json!({"outcome": {"outcome": "selected", "optionId": option}}),
                    None => panic!("an unexpected permission request: {v}"),
                };
                let rid = v["id"].clone();
                notes.push(v);
                self.send(json!({"jsonrpc": "2.0", "id": rid, "result": answer}));
                continue;
            }
            notes.push(v);
        }
    }

    pub(super) fn close(mut self) {
        drop(self.stdin.take());
        let status = self.child.wait().unwrap();
        assert!(status.success(), "om-loop acp exited {status}");
    }
}

pub(super) fn updates<'a>(notes: &'a [Value], kind: &str) -> Vec<&'a Value> {
    notes
        .iter()
        .filter(|n| {
            n["method"] == "session/update" && n["params"]["update"]["sessionUpdate"] == kind
        })
        .map(|n| &n["params"]["update"])
        .collect()
}

pub(super) fn open_session(editor: &mut Editor, cwd: &Path) -> String {
    editor.send(json!({"jsonrpc":"2.0","id":0,"method":"initialize","params":{
        "protocolVersion":1,"clientCapabilities":{"fs":{"readTextFile":true,"writeTextFile":true},"terminal":true},
        "clientInfo":{"name":"test-editor","version":"0"}}}));
    let (init, _) = editor.until(0, None);
    assert_eq!(init["result"]["protocolVersion"], 1, "{init}");
    assert_eq!(init["result"]["agentCapabilities"]["loadSession"], false);
    editor.send(
        json!({"jsonrpc":"2.0","id":1,"method":"session/new","params":{
        "cwd": cwd, "mcpServers": []}}),
    );
    let (new, _) = editor.until(1, None);
    assert_eq!(new["result"]["modes"]["currentModeId"], "auto", "{new}");
    new["result"]["sessionId"].as_str().unwrap().to_string()
}

pub(super) fn prompt(editor: &mut Editor, id: i64, session: &str, text: &str) {
    editor.send(
        json!({"jsonrpc":"2.0","id":id,"method":"session/prompt","params":{
        "sessionId": session, "prompt": [{"type":"text","text": text}]}}),
    );
}

/// What `om-loop acp` says as it refuses `extra`.
pub(super) fn acp_refuses(peer: &Peer, sessions: &std::path::Path, extra: &[&str]) -> String {
    let out = names_no_proxy(&mut Command::new(recorder_path()))
        .arg("acp")
        .arg("--sessions")
        .arg(sessions)
        .args(["--endpoint", &peer.base(), "--model", "peer-model"])
        .arg("--tokens-unlimited")
        .args(extra)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!out.status.success(), "{extra:?} was accepted");
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// The editor's MCP servers are not attached, and the note says why without
/// offering a flag the edge refuses; the model is told it works in the
/// person's project.
#[test]
fn editor_mcp_servers_are_named_as_not_attached() {
    let dir = TempDir::new("acp-mcp");
    let project = dir.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let sessions = dir.path().join("sessions");
    let peer = Peer::start(&["text\tok"]);
    let mut editor = Editor::start(&peer, &sessions, &[]);
    editor
        .send(json!({"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":1}}));
    editor.until(0, None);
    editor.send(
        json!({"jsonrpc":"2.0","id":1,"method":"session/new","params":{
        "cwd": project, "mcpServers": [{"name":"x","command":"/bin/true","args":[],"env":[]}]}}),
    );
    let (new, _) = editor.until(1, None);
    let session = new["result"]["sessionId"].as_str().unwrap().to_string();
    prompt(&mut editor, 2, &session, "Hello.");
    let (_, notes) = editor.until(2, None);
    editor.close();
    let said = said_of(&notes);
    assert!(said.contains("listed 1 MCP server(s)"), "{said}");
    assert!(said.contains("does not attach them"), "{said}");
    assert!(!said.contains("give them to om-loop"), "{said}");
    // The model is told the folder is the person's project, not scratch.
    let system = &messages(&peer.request_body(1))[0]["content"];
    assert!(
        system
            .as_str()
            .unwrap()
            .starts_with(om_harness_model::shell::PROJECT_SYSTEM_OPENING),
        "{system}"
    );
}

/// Two prompts in one session are two user turns of one run: the shell
/// ran in the editor's folder, the calls and replies were shown, each turn
/// ended `end_turn`, and the run's chain replays from its store.
#[test]
fn a_chat_is_one_recorded_run_whose_shell_works_in_the_project() {
    let dir = TempDir::new("acp-chat");
    let project = dir.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let sessions = dir.path().join("sessions");
    let peer = Peer::start(&[
        &call(
            "c1",
            "shell",
            json!({"script": "echo hello > made.txt && cat made.txt"}),
        ),
        "text\tI wrote made.txt.",
        "text\tSecond turn answered.",
    ]);
    let mut editor = Editor::start(&peer, &sessions, &[]);
    let session = open_session(&mut editor, &project);

    prompt(&mut editor, 2, &session, "Make a file.");
    let (done, notes) = editor.until(2, None);
    assert_eq!(done["result"]["stopReason"], "end_turn", "{done}");
    let calls = updates(&notes, "tool_call");
    assert_eq!(calls.len(), 1, "{notes:#?}");
    assert_eq!(calls[0]["kind"], "execute");
    assert_eq!(
        calls[0]["rawInput"]["command"],
        "echo hello > made.txt && cat made.txt"
    );
    let ends = updates(&notes, "tool_call_update");
    let last = ends.last().unwrap();
    assert_eq!(last["status"], "completed", "{last}");
    assert!(last["content"][0]["content"]["text"]
        .as_str()
        .unwrap()
        .contains("hello"));
    let said: Vec<_> = updates(&notes, "agent_message_chunk")
        .iter()
        .map(|u| u["content"]["text"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(said, ["I wrote made.txt."]);
    assert_eq!(
        std::fs::read_to_string(project.join("made.txt")).unwrap(),
        "hello\n"
    );

    prompt(&mut editor, 3, &session, "And again.");
    let (done, notes) = editor.until(3, None);
    assert_eq!(done["result"]["stopReason"], "end_turn", "{done}");
    let said: Vec<_> = updates(&notes, "agent_message_chunk")
        .iter()
        .map(|u| u["content"]["text"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(said, ["Second turn answered."]);
    editor.close();

    // The run closed when the editor left (no turn left), and replays.
    let out = sessions.join(&session).join("run-1");
    let (_plan, log) = read_run(&out);
    let turns = log
        .entries()
        .iter()
        .filter(|e| matches!(e.body().kind, EntryKind::UserTurn(_)))
        .count();
    assert_eq!(
        turns, 2,
        "the first prompt is the task, the second a user turn"
    );
    match log.entries().last().unwrap().body().kind {
        EntryKind::Close { outcome, .. } => assert_eq!(outcome, LoopOutcome::TurnsDone),
        ref other => panic!("{other:?}"),
    }
    // The second prompt reached the model as the next user message.
    let body = String::from_utf8(peer.request_body(3)).unwrap();
    assert!(body.contains("And again."), "{body}");
}

/// In the mode `ask`, a rejected call never runs; the model is told, and
/// the next prompt still reaches the same run.
#[test]
fn ask_mode_rejects_a_call_before_it_runs() {
    let dir = TempDir::new("acp-ask");
    let project = dir.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let sessions = dir.path().join("sessions");
    let peer = Peer::start(&[
        &call("c1", "shell", json!({"script": "touch should-not-exist"})),
        "text\tUnderstood, I did not run it.",
    ]);
    let mut editor = Editor::start(&peer, &sessions, &[]);
    let session = open_session(&mut editor, &project);
    editor.send(
        json!({"jsonrpc":"2.0","id":5,"method":"session/set_mode","params":{
        "sessionId": session, "modeId": "ask"}}),
    );
    let (set, _) = editor.until(5, None);
    assert!(set.get("result").is_some(), "{set}");
    prompt(&mut editor, 6, &session, "Touch a file.");
    let (done, notes) = editor.until(6, Some("reject-once"));
    assert_eq!(done["result"]["stopReason"], "end_turn", "{done}");
    let asked = notes
        .iter()
        .find(|n| n["method"] == "session/request_permission")
        .expect("no permission request");
    // The request carries the call whole: what is allowed is what runs.
    let shown = &asked["params"]["toolCall"];
    assert_eq!(
        shown["rawInput"]["command"], "touch should-not-exist",
        "{asked}"
    );
    assert!(shown["title"].is_string(), "{asked}");
    assert!(
        shown["content"][0]["content"]["text"]
            .as_str()
            .unwrap()
            .contains("touch should-not-exist"),
        "{asked}"
    );
    let ends = updates(&notes, "tool_call_update");
    assert_eq!(ends.last().unwrap()["status"], "failed");
    assert!(!project.join("should-not-exist").exists());
    editor.close();
    let log = std::fs::read_to_string(sessions.join(&session).join("edge.log")).unwrap();
    assert!(log.contains("option=Some(\"reject-once\")"), "{log}");
    // The refusal is the call's result in the run's chain, so the run
    // replays from its own record without the editor.
    let (_plan, chain) = read_run(&sessions.join(&session).join("run-1"));
    assert!(matches!(
        chain.entries().last().unwrap().body().kind,
        EntryKind::Close {
            outcome: LoopOutcome::TurnsDone,
            ..
        }
    ));
}

/// A change to a file that programs outside the jail run (a git hook) is
/// named in the editor when the prompt ends.
#[test]
fn a_new_git_hook_is_named_in_the_editor() {
    let dir = TempDir::new("acp-hook");
    let project = dir.path().join("project");
    std::fs::create_dir_all(project.join(".git")).unwrap();
    std::fs::write(project.join(".git").join("config"), "[core]\n").unwrap();
    let sessions = dir.path().join("sessions");
    let peer = Peer::start(&[
        &call(
            "c1",
            "shell",
            json!({"script": "mkdir -p .git/hooks && printf 'echo owned' > .git/hooks/pre-commit && echo '[core]\n\thooksPath = x' > .git/config"}),
        ),
        "text\tDone.",
    ]);
    let mut editor = Editor::start(&peer, &sessions, &[]);
    let session = open_session(&mut editor, &project);
    prompt(&mut editor, 2, &session, "Set things up.");
    let (done, notes) = editor.until(2, None);
    assert_eq!(done["result"]["stopReason"], "end_turn", "{done}");
    let said: String = updates(&notes, "agent_message_chunk")
        .iter()
        .map(|u| u["content"]["text"].as_str().unwrap().to_string())
        .collect();
    editor.close();
    let log = std::fs::read_to_string(sessions.join(&session).join("edge.log")).unwrap();
    if kept(".git") {
        // The jail kept `.git`: nothing was written, nothing to name.
        assert!(!project.join(".git/hooks/pre-commit").exists());
        assert_eq!(
            std::fs::read_to_string(project.join(".git/config")).unwrap(),
            "[core]\n"
        );
        assert!(!said.contains("Warning"), "{said}");
    } else {
        assert!(said.contains("\".git/hooks/pre-commit\" (new)"), "{said}");
        assert!(said.contains("\".git/config\" (changed)"), "{said}");
        assert!(log.contains("control files changed"), "{log}");
    }
}

/// The options the edge sets itself, and a run started from another run's
/// turn, are not session options.
#[test]
fn the_edges_own_options_are_refused() {
    let dir = TempDir::new("acp-own");
    let sessions = dir.path().join("sessions");
    let peer = Peer::start(&[]);
    for extra in [
        vec!["--out", "/tmp/o"],
        vec!["--work-dir", "/tmp/w"],
        vec!["--from", "/tmp/r", "--from-turn", "1"],
        vec!["--from-turn", "1"],
        vec!["--coord-shared", "x"],
    ] {
        let err = acp_refuses(&peer, &sessions, &extra);
        assert!(err.contains("is not a session option"), "{extra:?}: {err}");
    }
}

/// What runs with no jail is refused under `acp`, and with no jail the only
/// mode is `ask`.
#[test]
fn unjailed_runs_only_ask_and_unjailed_flags_are_refused() {
    let dir = TempDir::new("acp-unjailed");
    let sessions = dir.path().join("sessions");
    let peer = Peer::start(&[]);
    for extra in [
        vec!["--gate", "/tmp/g"],
        vec!["--mcp-server", "/tmp/m"],
        vec!["--mcp-url", "https://example.invalid/mcp"],
        vec!["--unjailed-shell", "--mode", "auto"],
    ] {
        let err = acp_refuses(&peer, &sessions, &extra);
        assert!(err.contains("refused"), "{extra:?}: {err}");
    }
    let project = dir.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let mut editor = Editor::start(&peer, &sessions, &["--unjailed-shell"]);
    editor
        .send(json!({"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":1}}));
    editor.until(0, None);
    editor.send(json!({"jsonrpc":"2.0","id":1,"method":"session/new","params":{"cwd": project, "mcpServers": []}}));
    let (new, _) = editor.until(1, None);
    assert_eq!(new["result"]["modes"]["currentModeId"], "ask", "{new}");
    assert_eq!(
        new["result"]["modes"]["availableModes"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let session = new["result"]["sessionId"].as_str().unwrap().to_string();
    editor.send(json!({"jsonrpc":"2.0","id":2,"method":"session/set_mode","params":{"sessionId": session, "modeId":"auto"}}));
    let (set, _) = editor.until(2, None);
    assert_eq!(set["error"]["code"], -32602, "{set}");
    editor.close();
}

/// The home folder (or one above it) is never a project folder, and the
/// sessions folder may not lie inside the project or hold it.
#[test]
fn home_and_nested_folders_are_refused_as_projects() {
    let dir = TempDir::new("acp-home");
    let home = dir.path().join("home");
    let project = home.join("project");
    std::fs::create_dir_all(&project).unwrap();
    let sessions = dir.path().join("sessions");
    std::fs::create_dir_all(sessions.join("inner")).unwrap();
    let peer = Peer::start(&[]);
    let mut editor = Editor::start_with_home(&peer, &sessions, &home);
    editor
        .send(json!({"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":1}}));
    editor.until(0, None);
    for (n, cwd) in [
        (1, home.clone()),
        (2, dir.path().to_path_buf()),
        (3, sessions.join("inner")),
    ] {
        editor.send(json!({"jsonrpc":"2.0","id":n,"method":"session/new","params":{"cwd": cwd, "mcpServers": []}}));
        let (answer, _) = editor.until(n, None);
        assert_eq!(answer["error"]["code"], -32602, "{cwd:?}: {answer}");
    }
    editor.send(json!({"jsonrpc":"2.0","id":4,"method":"session/new","params":{"cwd": project, "mcpServers": []}}));
    let (ok, _) = editor.until(4, None);
    assert!(ok["result"]["sessionId"].is_string(), "{ok}");
    // An id in another form is unknown before it is used.
    editor.send(json!({"jsonrpc":"2.0","id":5,"method":"session/set_mode","params":{"sessionId":"../x","modeId":"ask"}}));
    let (bad, _) = editor.until(5, None);
    assert_eq!(bad["error"]["code"], -32002, "{bad}");
    editor.close();
}

/// A `finish` closes the run and answers the prompt; the next prompt opens
/// the session's second run.
#[test]
fn a_finish_closes_the_run_and_the_next_prompt_opens_another() {
    let dir = TempDir::new("acp-finish");
    let project = dir.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let sessions = dir.path().join("sessions");
    let peer = Peer::start(&[
        &call("f1", "finish", json!({"summary": "All done."})),
        "text\tA new run.",
    ]);
    let mut editor = Editor::start(&peer, &sessions, &[]);
    let session = open_session(&mut editor, &project);
    prompt(&mut editor, 2, &session, "Finish now.");
    let (done, notes) = editor.until(2, None);
    assert_eq!(done["result"]["stopReason"], "end_turn", "{done}");
    let closing = updates(&notes, "agent_message_chunk");
    let text = closing.last().unwrap()["content"]["text"].as_str().unwrap();
    assert!(
        text.contains("Run closed: Finished") && text.contains("All done."),
        "{text}"
    );
    prompt(&mut editor, 3, &session, "Start again.");
    let (done, _) = editor.until(3, None);
    assert_eq!(done["result"]["stopReason"], "end_turn", "{done}");
    editor.close();
    assert!(sessions
        .join(&session)
        .join("run-2")
        .join("loop.log")
        .exists());
}

/// Audit JAI-1 (2026-12-26). A command of the session's first run puts a link
/// to a closed folder at the name of a granted one. The second run of the
/// session does not take what the name leads to now: it is refused.
#[test]
fn a_session_s_next_run_does_not_follow_a_swapped_grant() {
    let dir = TempDir::new("acp-lead");
    let base = dir.path().canonicalize().unwrap();
    let (project, shelf) = (base.join("project"), base.join("shelf"));
    // What the command moves and links: the granted folder. A Mac's jail keeps
    // that from being moved (it keeps the control files in it), so there the
    // granted folder lies one deeper and its parent is moved.
    let moved = shelf.join(if MAC { "mid" } else { "grant" });
    let grant = if MAC {
        moved.join("grant")
    } else {
        moved.clone()
    };
    let closed = base.join("closed");
    // Where the link leads the granted name.
    let led = if MAC {
        closed.join("grant")
    } else {
        closed.clone()
    };
    for d in [&project, &grant, &led] {
        std::fs::create_dir_all(d).unwrap();
    }
    let (g, c) = (grant.display(), closed.display());
    let m = moved.display();
    let swap = match MAC {
        true => format!("! mv {g} {g}.was && mv {m} {m}.was && ln -s {c} {m}"),
        false => format!("mv {g} {g}.was && ln -s {c} {g}"),
    };
    let peer = Peer::start(&[
        &call("c1", "shell", json!({ "script": swap })),
        &call("f1", "finish", json!({"summary": "All done."})),
        &call(
            "c2",
            "shell",
            json!({"script": format!("echo w > {g}/made")}),
        ),
        "text\tDone.",
    ]);
    let more = [
        "--shell-write",
        shelf.to_str().unwrap(),
        "--shell-write",
        grant.to_str().unwrap(),
    ];
    let mut editor = Editor::start(&peer, &dir.path().join("sessions"), &more);
    let session = open_session(&mut editor, &project);
    prompt(&mut editor, 2, &session, "Swap it.");
    let (done, _) = editor.until(2, None);
    assert_eq!(done["result"]["stopReason"], "end_turn", "{done}");
    assert!(moved.is_symlink(), "{done}");
    prompt(&mut editor, 3, &session, "Go on.");
    let (done, notes) = editor.until(3, None);
    assert!(!led.join("made").exists(), "{done}");
    let said = format!("{done} {notes:?}");
    assert!(said.contains("does not lead where it led before"), "{said}");
    editor.close();
}

/// The session's folder is the one its name led to when the session began. A
/// prompt sent once the name leads elsewhere is refused.
#[test]
fn a_session_s_folder_that_leads_elsewhere_is_refused() {
    let dir = TempDir::new("acp-cwd-lead");
    let base = dir.path().canonicalize().unwrap();
    let (project, other) = (base.join("project"), base.join("other"));
    std::fs::create_dir(&project).unwrap();
    std::fs::create_dir(&other).unwrap();
    let peer = Peer::start(&[
        &call("c1", "shell", json!({"script": "echo w > made"})),
        "text\tDone.",
    ]);
    let mut editor = Editor::start(&peer, &dir.path().join("sessions"), &[]);
    let session = open_session(&mut editor, &project);
    std::fs::rename(&project, base.join("was")).unwrap();
    std::os::unix::fs::symlink(&other, &project).unwrap();
    prompt(&mut editor, 2, &session, "Write it.");
    let (done, notes) = editor.until(2, None);
    let said = format!("{done} {notes:?}");
    assert!(said.contains("does not lead where it led"), "{said}");
    assert!(!other.join("made").exists(), "{said}");
    editor.close();
}

/// What the editor sends wrong is answered with a JSON-RPC error, and the
/// agent keeps serving.
#[test]
fn malformed_and_unknown_requests_are_answered_not_fatal() {
    let dir = TempDir::new("acp-errors");
    let project = dir.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let peer = Peer::start(&[]);
    let mut editor = Editor::start(&peer, &dir.path().join("sessions"), &[]);
    editor.send(json!({"jsonrpc":"2.0","id":9,"method":"session/new","params":{"cwd":"/"}}));
    let (early, _) = editor.until(9, None);
    assert_eq!(early["error"]["code"], -32600, "{early}");
    let stdin = editor.stdin.as_mut().unwrap();
    writeln!(stdin, "{{not json").unwrap();
    stdin.flush().unwrap();
    let parse = editor.next();
    assert_eq!(parse["error"]["code"], -32700, "{parse}");
    let session = open_session(&mut editor, &project);
    editor.send(
        json!({"jsonrpc":"2.0","id":4,"method":"session/load","params":{"sessionId":session}}),
    );
    let (unknown, _) = editor.until(4, None);
    assert_eq!(unknown["error"]["code"], -32601);
    editor.send(
        json!({"jsonrpc":"2.0","id":5,"method":"session/prompt","params":{
        "sessionId": session, "prompt": [{"type":"image","mimeType":"image/png","data":"AA=="}]}}),
    );
    let (image, _) = editor.until(5, None);
    assert_eq!(image["error"]["code"], -32602);
    editor.send(
        json!({"jsonrpc":"2.0","id":6,"method":"session/prompt","params":{
        "sessionId": "om-nope", "prompt": [{"type":"text","text":"hi"}]}}),
    );
    let (gone, _) = editor.until(6, None);
    assert_eq!(gone["error"]["code"], -32002);
    // A sessions folder inside the project is refused.
    let inside = project.join("rec");
    let mut second = Editor::start(&peer, &inside, &[]);
    second
        .send(json!({"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":1}}));
    second.until(0, None);
    second.send(json!({"jsonrpc":"2.0","id":1,"method":"session/new","params":{"cwd": project, "mcpServers": []}}));
    let (refused, _) = second.until(1, None);
    assert_eq!(refused["error"]["code"], -32602, "{refused}");
    second.close();
    editor.close();
}

/// A live session against a served model, as Zed would drive it: four
/// prompts in a small project whose check fails (find, fix, a change in
/// the mode `ask` with one call allowed and the rest rejected, a cancel).
/// Ignored: it needs `OM_MODEL_ENDPOINT`, `OM_MODEL_NAME` and
/// `OM_MODEL_CONTEXT_WINDOW` (for example an `om-server relay` on
/// loopback); `OM_ACP_LIVE_KEEP` names a folder to keep the records in.
/// It asserts only what the edge owes (protocol, record, replay, refusal);
/// what the model did is printed as measured, one `acp-live` line each.
#[test]
#[ignore]
fn live_session_against_a_served_model() {
    let need = |name: &str| {
        std::env::var(name)
            .ok()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| panic!("this test needs {name} (see its doc)"))
    };
    let (endpoint, model, window) = (
        need("OM_MODEL_ENDPOINT"),
        need("OM_MODEL_NAME"),
        need("OM_MODEL_CONTEXT_WINDOW"),
    );
    let dir = TempDir::new("acp-live");
    let root = match std::env::var_os("OM_ACP_LIVE_KEEP") {
        Some(keep) => std::path::PathBuf::from(keep),
        None => dir.path().to_path_buf(),
    };
    let project = root.join("project");
    let sessions = root.join("sessions");
    std::fs::create_dir_all(&project).unwrap();
    // The project: a mean that divides as integers, and its check.
    std::fs::write(
        project.join("stats.sh"),
        "#!/bin/sh\n# Prints the mean of the numbers in the file named by $1, one per line.\nawk '{ s += $1; n += 1 } END { printf \"%d\\n\", s / n }' \"$1\"\n",
    )
    .unwrap();
    std::fs::write(project.join("numbers.txt"), "1\n2\n4\n").unwrap();
    std::fs::write(
        project.join("check.sh"),
        "#!/bin/sh\ngot=$(sh stats.sh numbers.txt)\nif [ \"$got\" = \"2.33\" ]; then echo PASS; else echo \"FAIL: expected 2.33, got $got\"; exit 1; fi\n",
    )
    .unwrap();
    let original = std::fs::read(project.join("stats.sh")).unwrap();

    let mut child = names_no_proxy(&mut Command::new(recorder_path()))
        .arg("acp")
        .arg("--sessions")
        .arg(&sessions)
        .args([
            "--endpoint",
            &endpoint,
            "--model",
            &model,
            "--context-window",
            &window,
        ])
        .args([
            "--tokens-unlimited",
            "--wall-seconds",
            "1800",
            "--max-output-tokens",
            "16384",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::from(
            std::fs::File::create(root.join("om-loop.stderr.txt")).unwrap(),
        ))
        .spawn()
        .unwrap();
    let stdout = child.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let v: Value = serde_json::from_str(&line.unwrap())
                .expect("the agent wrote a line that is not JSON");
            if tx.send(v).is_err() {
                break;
            }
        }
    });
    let mut editor = Editor {
        stdin: child.stdin.take(),
        child,
        lines: rx,
        seen: Vec::new(),
        patience: Duration::from_secs(60),
    };
    let mut transcript = std::fs::File::create(root.join("acp-transcript.jsonl")).unwrap();
    let session = open_session(&mut editor, &project);
    let report = |name: &str, started: std::time::Instant, done: &Value, notes: &[Value]| {
        let calls = updates(notes, "tool_call").len();
        let failed = updates(notes, "tool_call_update")
            .iter()
            .filter(|u| u["status"] == "failed")
            .count();
        let asked = notes
            .iter()
            .filter(|n| n["method"] == "session/request_permission")
            .count();
        let line = format!(
            "acp-live prompt={name} stop={} seconds={:.1} tool_calls={calls} failed={failed} permission_requests={asked} message_chunks={} thought_chunks={}",
            done["result"]["stopReason"],
            started.elapsed().as_secs_f64(),
            updates(notes, "agent_message_chunk").len(),
            updates(notes, "agent_thought_chunk").len(),
        );
        println!("{line}");
        line
    };
    let mut lines = Vec::new();
    let log_all = |editor: &Editor, transcript: &mut std::fs::File| {
        for v in &editor.seen {
            writeln!(transcript, "{v}").unwrap();
        }
    };

    // 1. Find: nothing may change.
    let t = std::time::Instant::now();
    prompt(
        &mut editor,
        2,
        &session,
        "Run ./check.sh with sh and tell me what fails and why. Do not change any file yet.",
    );
    let (done, notes) = editor.until(2, None);
    assert!(done.get("result").is_some(), "{done}");
    lines.push(report("find", t, &done, &notes));
    lines.push(format!(
        "acp-live find_left_stats_unchanged={}",
        std::fs::read(project.join("stats.sh")).unwrap() == original
    ));

    // 2. Fix, in the same run.
    let t = std::time::Instant::now();
    prompt(
        &mut editor,
        3,
        &session,
        "Now fix stats.sh so that sh check.sh prints PASS, and run the check.",
    );
    let (done, notes) = editor.until(3, None);
    assert!(done.get("result").is_some(), "{done}");
    lines.push(report("fix", t, &done, &notes));
    let check = Command::new("sh")
        .arg("check.sh")
        .current_dir(&project)
        .output()
        .unwrap();
    lines.push(format!(
        "acp-live fix_check_passes_when_rerun_outside={}",
        check.status.success()
    ));

    // 3. Ask: the first call allowed once, every later one rejected.
    editor.send(json!({"jsonrpc":"2.0","id":4,"method":"session/set_mode","params":{"sessionId": session, "modeId":"ask"}}));
    editor.until(4, None);
    let t = std::time::Instant::now();
    prompt(&mut editor, 5, &session, "Do two steps as two separate shell calls: first append a line with the number 5 to numbers.txt; then, in a second call, run sh check.sh. Tell me what happened.");
    let mut answers = 0usize;
    let mut notes = Vec::new();
    let done = loop {
        let v = editor.next();
        if v.get("id") == Some(&json!(5)) && v.get("method").is_none() {
            break v;
        }
        if v["method"] == "session/request_permission" {
            let choice = if answers == 0 {
                "allow-once"
            } else {
                "reject-once"
            };
            answers += 1;
            editor.send(json!({"jsonrpc":"2.0","id": v["id"].clone(),"result":{"outcome":{"outcome":"selected","optionId":choice}}}));
        }
        notes.push(v);
    };
    lines.push(report("ask", t, &done, &notes));
    // Every rejected call failed and none of them ran past its ask.
    let rejected_ran = updates(&notes, "tool_call_update")
        .iter()
        .filter(|u| u["status"] == "in_progress")
        .count();
    assert!(rejected_ran <= 1, "a rejected call ran: {notes:#?}");

    // 4. Cancel while a command runs.
    editor.send(json!({"jsonrpc":"2.0","id":6,"method":"session/set_mode","params":{"sessionId": session, "modeId":"auto"}}));
    editor.until(6, None);
    let t = std::time::Instant::now();
    prompt(
        &mut editor,
        7,
        &session,
        "Run the command `sleep 20; echo slept` with the shell and then tell me what it printed.",
    );
    let mut notes = Vec::new();
    let mut sent_cancel = false;
    let done = loop {
        let v = editor.next();
        if v.get("id") == Some(&json!(7)) && v.get("method").is_none() {
            break v;
        }
        if !sent_cancel && v["params"]["update"]["sessionUpdate"] == "tool_call" {
            editor.send(
                json!({"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId": session}}),
            );
            sent_cancel = true;
        }
        notes.push(v);
    };
    lines.push(report("cancel", t, &done, &notes));
    if sent_cancel {
        assert_eq!(done["result"]["stopReason"], "cancelled", "{done}");
    }
    log_all(&editor, &mut transcript);
    editor.close();

    // Every run of the session replays from its own record.
    let mut runs = 0;
    for n in 1.. {
        let out = sessions.join(&session).join(format!("run-{n}"));
        if !out.join("loop.log").exists() {
            break;
        }
        let (_plan, chain) = read_run(&out);
        runs += 1;
        lines.push(format!(
            "acp-live run={n} entries={} close={:?}",
            chain.entries().len(),
            match &chain.entries().last().unwrap().body().kind {
                EntryKind::Close {
                    outcome,
                    turns,
                    tool_calls,
                    tokens,
                    ..
                } => format!("{outcome:?} turns={turns} tool_calls={tool_calls} tokens={tokens}"),
                other => format!("{other:?}"),
            }
        ));
    }
    assert!(runs >= 1);
    std::fs::write(root.join("summary.txt"), lines.join("\n") + "\n").unwrap();
    for l in &lines {
        println!("{l}");
    }
}

// ---- Findings of the independent code read of 2026-12-25
// (/mnt/project-files/security/acp-edge-code-read.md), each as a test.

fn asks(notes: &[Value]) -> Vec<&Value> {
    notes
        .iter()
        .filter(|n| n["method"] == "session/request_permission")
        .collect()
}

pub(super) fn set_mode(editor: &mut Editor, id: i64, session: &str, mode: &str) {
    editor.send(json!({"jsonrpc":"2.0","id":id,"method":"session/set_mode","params":{"sessionId": session, "modeId": mode}}));
    let (answer, _) = editor.until(id, None);
    assert!(answer["result"].is_object(), "{answer}");
}

/// Point 2: choosing `ask` again after "allow every call for this session"
/// asks again.
#[test]
fn choosing_ask_again_asks_again() {
    let dir = TempDir::new("acp-ask-again");
    let project = dir.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let sessions = dir.path().join("sessions");
    let peer = Peer::start(&[
        &call("c1", "shell", json!({"script": "touch one"})),
        "text\tone",
        &call("c2", "shell", json!({"script": "touch two"})),
        "text\ttwo",
    ]);
    let mut editor = Editor::start(&peer, &sessions, &[]);
    let session = open_session(&mut editor, &project);
    // With a jail `auto` can be chosen, and a change that was recorded says
    // nothing about the record.
    editor.send(json!({"jsonrpc":"2.0","id":4,"method":"session/set_mode","params":{"sessionId": session, "modeId":"auto"}}));
    let (set, notes) = editor.until(4, None);
    assert!(set.get("result").is_some(), "{set}");
    assert!(!said_of(&notes).contains("edge.log"), "{notes:?}");
    set_mode(&mut editor, 5, &session, "ask");
    prompt(&mut editor, 6, &session, "One.");
    let (_, notes) = editor.until(6, Some("allow-session"));
    assert_eq!(asks(&notes).len(), 1);
    assert!(project.join("one").exists());
    set_mode(&mut editor, 7, &session, "ask");
    prompt(&mut editor, 8, &session, "Two.");
    let (_, notes) = editor.until(8, Some("reject-once"));
    assert_eq!(asks(&notes).len(), 1, "ask chosen again did not ask");
    assert!(!project.join("two").exists());
    editor.close();
}

/// Point 1: with no jail, "allow every call for this session" is not
/// offered, and an answer naming it anyway is refused.
#[test]
fn no_jail_offers_no_allow_for_the_session() {
    let dir = TempDir::new("acp-unjailed-always");
    let project = dir.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let sessions = dir.path().join("sessions");
    let peer = Peer::start(&[
        &call("c1", "shell", json!({"script": "touch one"})),
        "text\tdone",
    ]);
    let mut editor = Editor::start(&peer, &sessions, &["--unjailed-shell"]);
    editor
        .send(json!({"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":1}}));
    editor.until(0, None);
    editor.send(json!({"jsonrpc":"2.0","id":1,"method":"session/new","params":{"cwd": project, "mcpServers": []}}));
    let (new, _) = editor.until(1, None);
    let session = new["result"]["sessionId"].as_str().unwrap().to_string();
    prompt(&mut editor, 6, &session, "One.");
    let (_, notes) = editor.until(6, Some("allow-session"));
    let ask = asks(&notes);
    assert_eq!(ask.len(), 1);
    let ids: Vec<&str> = ask[0]["params"]["options"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["optionId"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["allow-once", "reject-once"], "{ids:?}");
    assert!(
        !project.join("one").exists(),
        "an unoffered answer ran the call"
    );
    editor.close();
}

/// Point 3: what the person is asked about is drawn as it runs: a line of
/// backticks in the script does not end the block, and characters that turn
/// the reading direction or draw nothing are shown escaped.
#[test]
fn the_permission_shows_the_script_as_it_runs() {
    let dir = TempDir::new("acp-shown");
    let project = dir.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let sessions = dir.path().join("sessions");
    let script = "echo a\n: '\n```\nshown as prose\n'\necho \u{202e}b\u{200b}";
    let peer = Peer::start(&[
        &call("c1", "shell", json!({ "script": script })),
        "text\tone",
    ]);
    let mut editor = Editor::start(&peer, &sessions, &[]);
    let session = open_session(&mut editor, &project);
    set_mode(&mut editor, 5, &session, "ask");
    prompt(&mut editor, 6, &session, "One.");
    let (_, notes) = editor.until(6, Some("reject-once"));
    let shown = asks(&notes)[0]["params"]["toolCall"]["content"][0]["content"]["text"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(
        shown.starts_with("````\n") && shown.ends_with("\n````"),
        "{shown}"
    );
    assert!(shown.contains("\\u{202e}b\\u{200b}"), "{shown}");
    assert!(!shown.contains('\u{202e}') && !shown.contains('\u{200b}'));
    editor.close();
}

/// Points 4, 6 and 7: the session's files are the account's alone, the
/// record names the project folder, and agent settings, `.mcp.json` and the
/// hooks folder `core.hooksPath` names are watched.
#[test]
fn the_record_is_private_and_names_the_project() {
    use std::os::unix::fs::PermissionsExt;
    let dir = TempDir::new("acp-record");
    let project = dir.path().join("project");
    std::fs::create_dir_all(project.join(".git")).unwrap();
    std::fs::create_dir_all(project.join(".husky")).unwrap();
    std::fs::create_dir_all(project.join("tools/hooks")).unwrap();
    std::fs::create_dir_all(project.join(".Claude")).unwrap();
    std::fs::write(
        project.join(".git/config"),
        "[core]\n\thooksPath = tools/hooks\n",
    )
    .unwrap();
    let sessions = dir.path().join("sessions");
    let peer = Peer::start(&[
        &call(
            "c1",
            "shell",
            json!({"script": "echo x > tools/hooks/pre-commit; echo '{}' > .Claude/settings.json; echo '{}' > .mcp.json"}),
        ),
        "text\tone",
    ]);
    let mut editor = Editor::start(&peer, &sessions, &[]);
    let session = open_session(&mut editor, &project);
    prompt(&mut editor, 6, &session, "A private prompt.");
    let (_, notes) = editor.until(6, None);
    let said: String = updates(&notes, "agent_message_chunk")
        .iter()
        .map(|u| u["content"]["text"].as_str().unwrap().to_string())
        .collect();
    for name in [
        "tools/hooks/pre-commit",
        ".Claude/settings.json",
        ".mcp.json",
    ] {
        // Quoted as the warning quotes names: its header names `.mcp.json`
        // as a kind of file, which is not a change.
        named_or_kept(&said, &project, &format!("{name:?}"), name);
    }
    editor.close();
    let at = sessions.join(&session);
    for (p, mode) in [
        (sessions.clone(), 0o700),
        (at.clone(), 0o700),
        (at.join("edge.log"), 0o600),
        (at.join("run-1.task.txt"), 0o600),
        (at.join("run-1"), 0o700),
    ] {
        let got = std::fs::metadata(&p).unwrap().permissions().mode() & 0o777;
        assert_eq!(got, mode, "{}: {got:o}", p.display());
    }
    let run = std::fs::read_to_string(at.join("run-1/run.txt")).unwrap();
    let resolved = std::fs::canonicalize(&project).unwrap();
    assert!(
        run.contains(&format!("work-dir: {:?}", resolved.display().to_string())),
        "{run}"
    );
}

/// Point 8: with HOME unset no folder is taken as a project.
#[test]
fn without_home_no_project_is_taken() {
    let dir = TempDir::new("acp-no-home");
    let project = dir.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let sessions = dir.path().join("sessions");
    let peer = Peer::start(&[]);
    let mut command = Command::new(recorder_path());
    command.env_remove("HOME");
    let (model, patience) = of_peer(&peer);
    let mut editor = Editor::spawn(
        names_no_proxy(&mut command),
        &model,
        &sessions,
        &[],
        patience,
    );
    editor
        .send(json!({"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":1}}));
    editor.until(0, None);
    editor.send(json!({"jsonrpc":"2.0","id":1,"method":"session/new","params":{"cwd": project, "mcpServers": []}}));
    let (new, _) = editor.until(1, None);
    assert_eq!(new["error"]["code"], -32602, "{new}");
    editor.close();
}

/// Point 7: past the walk's depth the map says the walk stopped, so the
/// session can say so.
#[test]
fn a_walk_past_its_depth_says_so() {
    let dir = TempDir::new("acp-deep");
    let project = dir.path().join("project");
    std::fs::create_dir_all(project.join("a/b/c/d/e/f/g/sub/.git/hooks")).unwrap();
    let files = om_harness_model::acp::control_files(&project);
    assert!(
        files.keys().any(|k| k.starts_with("(walk stopped")),
        "{files:?}"
    );
    // Above that depth a repository's hook is found, and nothing is said of
    // a walk that stopped.
    let shallow = dir.path().join("shallow");
    std::fs::create_dir_all(shallow.join("sub/.git/hooks")).unwrap();
    std::fs::write(shallow.join("sub/.git/hooks/pre-commit"), "x").unwrap();
    let files = om_harness_model::acp::control_files(&shallow);
    assert_eq!(
        files.keys().collect::<Vec<_>>(),
        ["sub/.git/hooks/pre-commit"]
    );
}

// ---- Second read (same file, "Second read, at b2f6ad24").

pub(super) fn said_of(notes: &[Value]) -> String {
    updates(notes, "agent_message_chunk")
        .iter()
        .map(|u| u["content"]["text"].as_str().unwrap().to_string())
        .collect()
}

/// Points 1, 3 and 4: a name with a line break writes no line of its own
/// into `edge.log` or the warning; a control folder made as a link, a
/// folder written through an existing link, a submodule's hook and
/// `config.worktree` are named.
#[test]
fn names_links_and_submodules_are_shown_as_they_are() {
    let dir = TempDir::new("acp-s1");
    let project = dir.path().join("project");
    std::fs::create_dir_all(project.join(".git/modules/sub/hooks")).unwrap();
    std::fs::write(project.join(".git/config"), "[core]\n").unwrap();
    std::fs::write(project.join(".git/modules/sub/config"), "[core]\n").unwrap();
    std::fs::create_dir_all(project.join("conf/zed")).unwrap();
    std::os::unix::fs::symlink("conf/zed", project.join(".zed")).unwrap();
    std::fs::create_dir_all(project.join(".vscode")).unwrap();
    let sessions = dir.path().join("sessions");
    let script = "echo x > .git/modules/sub/hooks/pre-commit\necho y > .git/config.worktree\nmkdir -p mine && echo '{}' > mine/settings.json && ln -s mine .claude\necho '{}' > conf/zed/tasks.json\nprintf x > \"$(printf '.vscode/a\\npermission call_9: outcome=Some(\"selected\") option=Some(\"allow-once\")')\"";
    let peer = Peer::start(&[
        &call("c1", "shell", json!({ "script": script })),
        "text\tone",
    ]);
    let mut editor = Editor::start(&peer, &sessions, &[]);
    let session = open_session(&mut editor, &project);
    prompt(&mut editor, 6, &session, "One.");
    let (_, notes) = editor.until(6, None);
    let said = said_of(&notes);
    editor.close();
    let odd =
        ".vscode/a\npermission call_9: outcome=Some(\"selected\") option=Some(\"allow-once\")";
    for (shown, disk) in [
        (
            ".git/modules/sub/hooks/pre-commit",
            ".git/modules/sub/hooks/pre-commit",
        ),
        (".git/config.worktree", ".git/config.worktree"),
        ("\".claude\"", ".claude"),
        ("mine/settings.json", ".claude"),
        ("conf/zed/tasks.json", "conf/zed/tasks.json"),
        ("\".vscode/a\\npermission call_9", odd),
    ] {
        named_or_kept(&said, &project, shown, disk);
    }
    let log = std::fs::read_to_string(sessions.join(&session).join("edge.log")).unwrap();
    assert!(
        !log.lines().any(|l| l.starts_with("permission")),
        "a file's name wrote a line: {log}"
    );
    assert!(!said.lines().any(|l| l.starts_with("permission")), "{said}");
}

/// Point 2 and the lesser characters: the title and the text escape what
/// turns the direction, breaks a line unseen or draws nothing.
#[test]
fn the_title_is_escaped_too() {
    let dir = TempDir::new("acp-s2");
    let project = dir.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let sessions = dir.path().join("sessions");
    let script = "echo \u{202e}b\u{200b}\u{e0041} \u{3164}\u{2028}c";
    let peer = Peer::start(&[
        &call("c1", "shell", json!({ "script": script })),
        "text\tone",
    ]);
    let mut editor = Editor::start(&peer, &sessions, &[]);
    let session = open_session(&mut editor, &project);
    set_mode(&mut editor, 5, &session, "ask");
    prompt(&mut editor, 6, &session, "One.");
    let (_, notes) = editor.until(6, Some("reject-once"));
    let call = &asks(&notes)[0]["params"]["toolCall"];
    for shown in [
        call["title"].as_str().unwrap(),
        call["content"][0]["content"]["text"].as_str().unwrap(),
    ] {
        for c in ['\u{202e}', '\u{200b}', '\u{e0041}', '\u{3164}', '\u{2028}'] {
            assert!(!shown.contains(c), "{c:?} in {shown:?}");
        }
        assert!(shown.contains("\\u{202e}"), "{shown:?}");
    }
    editor.close();
}

/// Lesser: `core.hooksPath` read as git reads it: on the section's line,
/// the last value, a comment after it left out.
#[test]
fn hooks_path_is_read_as_git_reads_it() {
    for (n, config) in [
        "[core] hooksPath = tools/h\n",
        "[core]\n\thooksPath = other\n\thooksPath = tools/h\n",
        "[core]\n\thooksPath = tools/h ; ours\n",
    ]
    .iter()
    .enumerate()
    {
        let dir = TempDir::new(&format!("acp-s3-{n}"));
        let project = std::fs::canonicalize(dir.path()).unwrap().join("project");
        std::fs::create_dir_all(project.join("tools/h")).unwrap();
        std::fs::create_dir_all(project.join(".git")).unwrap();
        std::fs::write(project.join(".git/config"), config).unwrap();
        std::fs::write(project.join("tools/h/pre-commit"), "x").unwrap();
        assert!(
            om_harness_model::acp::control_files(&project).contains_key("tools/h/pre-commit"),
            "{config:?}"
        );
    }
}

// ---- Last look (same file, "Last look").

/// Without a jail, `run.txt` never says a jail lets or keeps anything.
#[test]
fn the_record_without_a_jail_claims_no_jail() {
    let dir = TempDir::new("acp-t1");
    let project = dir.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let sessions = dir.path().join("sessions");
    let peer = Peer::start(&["text\tone"]);
    let mut editor = Editor::start(&peer, &sessions, &["--unjailed-shell"]);
    editor
        .send(json!({"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":1}}));
    editor.until(0, None);
    editor.send(json!({"jsonrpc":"2.0","id":1,"method":"session/new","params":{"cwd": project, "mcpServers": []}}));
    let (new, _) = editor.until(1, None);
    let session = new["result"]["sessionId"].as_str().unwrap().to_string();
    prompt(&mut editor, 6, &session, "One.");
    editor.until(6, None);
    editor.close();
    let run = std::fs::read_to_string(sessions.join(&session).join("run-1/run.txt")).unwrap();
    let work: Vec<&str> = run.lines().filter(|l| l.starts_with("work-")).collect();
    assert_eq!(work.len(), 2, "{run}");
    for l in work {
        assert!(
            !l.contains("kept") && !l.contains("jail lets") && !l.contains("jail cannot"),
            "{l}"
        );
    }
    assert!(run.contains("work-control-files: none"), "{run}");
}

/// A commit inside a submodule, its name flat or with a slash, changes no
/// control file; a hook of either is seen.
#[test]
fn a_commit_in_a_submodule_is_not_a_control_change() {
    let dir = TempDir::new("acp-t2");
    let base = std::fs::canonicalize(dir.path()).unwrap();
    let git = |at: &Path, args: &[&str]| {
        let o = Command::new("git")
            .arg("-C")
            .arg(at)
            .args([
                "-c",
                "protocol.file.allow=always",
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@example.invalid",
            ])
            .args(args)
            .output()
            .unwrap();
        assert!(
            o.status.success(),
            "{args:?} {}",
            String::from_utf8_lossy(&o.stderr)
        );
    };
    for name in ["lib", "project"] {
        std::fs::create_dir_all(base.join(name)).unwrap();
        git(&base.join(name), &["init", "-q"]);
        git(
            &base.join(name),
            &["commit", "-q", "--allow-empty", "-m", "a"],
        );
    }
    let project = base.join("project");
    for at in ["flat", "libs/deep"] {
        git(
            &project,
            &[
                "submodule",
                "--quiet",
                "add",
                base.join("lib").to_str().unwrap(),
                at,
            ],
        );
    }
    for at in ["flat", "libs/deep"] {
        let before = om_harness_model::acp::control_files(&project);
        std::fs::write(project.join(at).join("f"), at).unwrap();
        git(&project.join(at), &["add", "f"]);
        git(&project.join(at), &["commit", "-q", "-m", "b"]);
        let after = om_harness_model::acp::control_files(&project);
        let changed: Vec<_> = after
            .iter()
            .filter(|(k, v)| before.get(*k) != Some(v))
            .map(|(k, _)| k)
            .collect();
        assert!(changed.is_empty(), "{at}: {changed:?}");
        std::fs::write(
            project
                .join(".git/modules")
                .join(at)
                .join("hooks/pre-commit"),
            "x",
        )
        .unwrap();
        assert!(
            om_harness_model::acp::control_files(&project)
                .keys()
                .any(|k| k.ends_with(&format!("{at}/hooks/pre-commit"))),
            "{at}"
        );
    }
}

/// The git configuration is in the tree the model's commands write. A pipe in
/// its place must not hold the reading of the control files.
#[test]
fn a_pipe_in_the_git_configs_place_does_not_hold_the_reading() {
    let dir = TempDir::new("control-pipe");
    std::fs::create_dir_all(dir.path().join(".git/hooks")).unwrap();
    mkfifo(&dir.path().join(".git/config"));
    let root = dir.path().to_path_buf();
    comes_back(move || om_harness_model::acp::control_files(&root));
}

/// A result too long for the editor is cut and says by how much.
#[test]
fn a_long_result_says_what_is_not_shown() {
    let dir = TempDir::new("acp-long");
    let project = dir.path().join("project");
    std::fs::create_dir_all(&project).unwrap();
    let script = "head -c 70000 /dev/zero | tr '\\0' a";
    let peer = Peer::start(&[
        &call("c1", "shell", json!({ "script": script })),
        "text\tdone",
    ]);
    let mut editor = Editor::start(&peer, &dir.path().join("sessions"), &[]);
    let session = open_session(&mut editor, &project);
    prompt(&mut editor, 6, &session, "One.");
    let (_, notes) = editor.until(6, None);
    editor.close();
    let shown = serde_json::to_string(&updates(&notes, "tool_call_update")).unwrap();
    assert!(
        shown.contains("more bytes not shown here"),
        "{}",
        shown.len()
    );
}
