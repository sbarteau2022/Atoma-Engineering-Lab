//! `om-loop --text-yields`, `--turns-tool`, `--mcp-arg` and `--mcp-env`,
//! driven through the command as the program it is: sessions whose turns
//! end with a reply that holds no call, user turns served by a tool of the
//! real MCP test server (`om-mcp-test-server --turns-script`), the
//! server's command line and environment as the child sees them, and every
//! refusal, each before anything is written. The protocol peer is a
//! conformance fixture, not a model: the test chooses the replies.
//!
//! Provenance: written in this repository (2026-12-20). No code from other
//! repositories.

use super::common::*;
use om_harness::ir::harness_loop::{
    Disposition, EntryKind, LoopOutcome, LoopPlan, TextYieldBody, ToolTarget, TurnFrom, TurnSource,
    YieldNext,
};
use om_harness::{replay_loop, DirStore, LoopLog};
use om_harness_mcp::file_sha256;
use om_harness_model::turns_file::write_turns;
use om_ir::digest::Digest32;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

pub(super) const TASK: &str = "Say what the pump does.";
pub(super) const SECOND: &str = "Now say what the valve does.";

pub(super) fn om_loop(peer: &Peer, out: &Path, task: &Path, extra: &[&str]) -> Output {
    Command::new(recorder_path())
        .args(["--endpoint", &peer.base(), "--model", "peer-model", "--out"])
        .arg(out)
        .args(["--context-window", "8192", "--tokens-unlimited"])
        .args(extra)
        .arg(task)
        .output()
        .expect("om-loop did not start")
}

pub(super) fn ok(result: &Output) {
    assert!(
        result.status.success(),
        "status={} stdout={} stderr={}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
}

pub(super) fn refused(result: &Output, code: i32) -> String {
    assert_eq!(
        result.status.code(),
        Some(code),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    String::from_utf8(result.stderr.clone()).unwrap()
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

pub(super) fn task_file(dir: &TempDir) -> PathBuf {
    let task = dir.path().join("task.txt");
    std::fs::write(&task, TASK).unwrap();
    task
}

/// The plan and the chain, read back against the head and replayed from
/// the store alone: no model, no MCP server, no turn port.
pub(super) fn read_run(out: &Path) -> (LoopPlan, LoopLog) {
    let plan = LoopPlan::decode(&std::fs::read(out.join("plan.bin")).unwrap()).unwrap();
    let head = hex(&std::fs::read_to_string(out.join("loop.head")).unwrap());
    let log = LoopLog::read_verified(&out.join("loop.log"), head).unwrap();
    let again = replay_loop(&plan, &log, &mut DirStore::open(out.join("store")).unwrap()).unwrap();
    assert_eq!(again.log.head(), head, "replay gave another chain");
    assert_eq!(again.log.encode(), log.encode());
    (plan, log)
}

pub(super) fn run_txt(out: &Path) -> String {
    std::fs::read_to_string(out.join("run.txt")).unwrap()
}

fn text_yields(log: &LoopLog) -> Vec<TextYieldBody> {
    log.entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::TextYield(y) => Some(*y),
            _ => None,
        })
        .collect()
}

fn user_turns(log: &LoopLog) -> Vec<(u32, u32, TurnFrom)> {
    log.entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::UserTurn(u) => Some((u.index, u.after_turn, u.from)),
            _ => None,
        })
        .collect()
}

fn outcome(log: &LoopLog) -> LoopOutcome {
    match log.entries().last().unwrap().body().kind {
        EntryKind::Close { outcome, .. } => outcome,
        ref other => panic!("{other:?}"),
    }
}

pub(super) fn indexed(dir: &TempDir, out: &Path) {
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

/// The MCP server and its pinned digest.
pub(super) fn server() -> (String, String) {
    let path = mcp_server_path();
    let digest = file_sha256(&path).unwrap().to_string();
    (path.to_str().unwrap().to_string(), digest)
}

/// A turns script for the test server, and the log it appends to.
pub(super) fn turns_script(dir: &TempDir, lines: &[&str]) -> (PathBuf, PathBuf) {
    let script = dir.path().join("turns-script.txt");
    std::fs::write(&script, lines.join("\n") + "\n").unwrap();
    (script, dir.path().join("turns-log.txt"))
}

/// The options that start the server with the turn tool and `extra`.
pub(super) fn turn_tool_flags(server: &(String, String), script: &Path, log: &Path) -> Vec<String> {
    vec![
        "--mcp-server".into(),
        server.0.clone(),
        "--mcp-server-sha256".into(),
        server.1.clone(),
        "--mcp-arg".into(),
        "--turns-script".into(),
        "--mcp-arg".into(),
        script.to_str().unwrap().into(),
        "--mcp-arg".into(),
        "--turns-log".into(),
        "--mcp-arg".into(),
        log.to_str().unwrap().into(),
        "--turns-tool".into(),
        "next_turn".into(),
    ]
}

pub(super) fn strs(v: &[String]) -> Vec<&str> {
    v.iter().map(String::as_str).collect()
}

/// `--text-yields` with `--turns FILE`: each text reply hands the turn back,
/// the next turn reaches the model after it, and with none left the run
/// closes `TurnsDone`. The plan is version 12 and offers no yield tool; the
/// chain, the replay, `run.txt` and telemetry say so.
#[test]
fn text_yields_with_a_turns_file_run_a_session_that_replays_and_projects() {
    let peer = Peer::start(&["text\tIt pumps.", "text\tIt valves."]);
    let dir = TempDir::new("text-yield-file");
    let task = task_file(&dir);
    let turns = dir.path().join("turns.txt");
    std::fs::write(&turns, write_turns(&[SECOND.as_bytes().to_vec()])).unwrap();
    let out = dir.path().join("run");
    ok(&om_loop(
        &peer,
        &out,
        &task,
        &["--turns", turns.to_str().unwrap(), "--text-yields"],
    ));
    let text = run_txt(&out);
    assert!(text.contains("outcome: TurnsDone"), "{text}");
    assert!(text.contains("replay: the same chain"), "{text}");
    assert!(!text.contains("turns_tool:"), "{text}");

    let (plan, log) = read_run(&out);
    assert_eq!(&plan.encode()[12..14], &[20, 0]);
    let policy = plan.parts().policy.turns.as_ref().unwrap();
    assert!(policy.text_yields);
    assert!(plan
        .parts()
        .tools
        .iter()
        .all(|t| t.target != ToolTarget::Yield));
    assert!(String::from_utf8_lossy(&plan.parts().system)
        .contains("A reply with no tool call is your answer to the user's current message"));
    let ty: Vec<(u32, u32, YieldNext)> = text_yields(&log)
        .iter()
        .map(|y| (y.turn, y.user_turn, y.next))
        .collect();
    assert_eq!(
        ty,
        vec![(1, 1, YieldNext::Delivered), (2, 2, YieldNext::Ended)]
    );
    assert_eq!(
        user_turns(&log),
        vec![(1, 0, TurnFrom::Plan), (2, 1, TurnFrom::Plan)]
    );
    assert_eq!(outcome(&log), LoopOutcome::TurnsDone);

    // The second request: the first reply as an assistant message, then the
    // second turn, and no idle notice anywhere.
    let second = String::from_utf8(peer.request_body(2)).unwrap();
    let a = second
        .find("It pumps.")
        .expect("the reply is in the history");
    let u = second
        .find(SECOND)
        .expect("the second turn is in the history");
    assert!(a < u, "{second}");
    assert!(!second.contains("You made no tool call"), "{second}");
    assert!(!second.contains("yield_turn"), "{second}");
    // The first request is a prefix of the second's messages.
    let first = String::from_utf8(peer.request_body(1)).unwrap();
    let messages = |body: &str| {
        let v: serde_json::Value = serde_json::from_str(body).unwrap();
        v["messages"].as_array().unwrap().clone()
    };
    let (m1, m2) = (messages(&first), messages(&second));
    assert_eq!(m2[..m1.len()], m1[..]);
    assert_eq!(m2.len(), m1.len() + 2);

    let p = om_telemetry::project_folder(&out).unwrap();
    let yielded: Vec<(String, Option<i64>)> = p
        .decisions
        .iter()
        .filter(|d| d.kind == om_telemetry::DecisionKind::TextYielded)
        .map(|d| (d.choice.clone(), d.arg))
        .collect();
    assert_eq!(
        yielded,
        vec![
            ("delivered".to_string(), Some(1)),
            ("ended".to_string(), Some(2))
        ]
    );
    assert_eq!(p.runs[0].outcome.as_deref(), Some("turns_done"));
    indexed(&dir, &out);
}

/// A cut reply is not a yield: the truncated notice follows it and the
/// next uncut text reply yields.
#[test]
fn text_yields_a_cut_reply_is_not_a_yield() {
    let peer = Peer::start(&["length", "text\tdone", "text\tthe valve"]);
    let dir = TempDir::new("text-yield-cut");
    let task = task_file(&dir);
    let turns = dir.path().join("turns.txt");
    std::fs::write(&turns, write_turns(&[SECOND.as_bytes().to_vec()])).unwrap();
    let out = dir.path().join("run");
    ok(&om_loop(
        &peer,
        &out,
        &task,
        &["--turns", turns.to_str().unwrap(), "--text-yields"],
    ));
    let (_, log) = read_run(&out);
    let ty: Vec<(u32, YieldNext)> = text_yields(&log).iter().map(|y| (y.turn, y.next)).collect();
    assert_eq!(ty, vec![(2, YieldNext::Delivered), (3, YieldNext::Ended)]);
    assert_eq!(outcome(&log), LoopOutcome::TurnsDone);
    let second = String::from_utf8(peer.request_body(2)).unwrap();
    assert!(second.contains("was cut off"), "{second}");
    assert!(!second.contains(SECOND), "{second}");
}

/// `--turns-tool` with `--text-yields`: the tool is called with the index
/// and the reply, its turn reaches the model, its end line closes the
/// session; the turn port's identity is in every later `UserTurn` entry
/// and in `run.txt`; the tool is never offered; the run replays with no
/// server.
#[test]
fn a_turn_tool_serves_the_turns_of_a_text_yield_session() {
    let peer = Peer::start(&["text\tfirst \"answer\"", "text\tsecond answer"]);
    let dir = TempDir::new("turn-tool-text");
    let task = task_file(&dir);
    let (script, log_file) = turns_script(&dir, &["echo", "end"]);
    let server = server();
    let mut flags = turn_tool_flags(&server, &script, &log_file);
    flags.push("--text-yields".into());
    let out = dir.path().join("run");
    ok(&om_loop(&peer, &out, &task, &strs(&flags)));
    let text = run_txt(&out);
    assert!(text.contains("outcome: TurnsDone"), "{text}");
    assert!(text.contains("replay: the same chain"), "{text}");
    assert_eq!(
        std::fs::read_to_string(&log_file).unwrap(),
        "{\"index\":2,\"reply\":\"first \\\"answer\\\"\"}\n{\"index\":3,\"reply\":\"second answer\"}\n"
    );
    let second = String::from_utf8(peer.request_body(2)).unwrap();
    assert!(
        second.contains("turn 2, you said: first \\\"answer\\\""),
        "{second}"
    );
    assert!(!second.contains("om-loop turn v1"), "{second}");
    for n in 1..=2 {
        let body = String::from_utf8(peer.request_body(n)).unwrap();
        assert!(!body.contains("next_turn"), "request {n} offers it: {body}");
    }

    let (plan, log) = read_run(&out);
    assert_eq!(&plan.encode()[12..14], &[20, 0]);
    match &plan.parts().policy.turns.as_ref().unwrap().source {
        TurnSource::Port { name } => assert_eq!(name, b"next_turn"),
        other => panic!("{other:?}"),
    }
    assert!(plan
        .parts()
        .tools
        .iter()
        .all(|t| t.offer.name != b"next_turn"));
    assert!(plan.parts().capabilities.grants().is_empty());
    let line = text
        .lines()
        .find(|l| l.starts_with("turns_tool: next_turn identity="))
        .unwrap_or_else(|| panic!("{text}"));
    let identity = hex(&line["turns_tool: next_turn identity=".len()..][..64]);
    assert!(
        line.ends_with(" wall_millis=30000 max_output_bytes=1048576"),
        "{line}"
    );
    assert_eq!(
        user_turns(&log),
        vec![(1, 0, TurnFrom::Plan), (2, 1, TurnFrom::Port(identity))]
    );
    assert!(text.contains("mcp_arg: \"--turns-script\"\n"), "{text}");
    let ty = text_yields(&log);
    assert_eq!(ty.len(), 2);
    assert_eq!(ty[1].next, YieldNext::Ended);
    let p = om_telemetry::project_folder(&out).unwrap();
    assert!(p
        .decisions
        .iter()
        .any(|d| d.kind == om_telemetry::DecisionKind::TextYielded));
    indexed(&dir, &out);

    // The same server under another argument is another port: the
    // identity binds the server's command line.
    let peer = Peer::start(&["text\tonly answer"]);
    let dir2 = TempDir::new("turn-tool-text-2");
    let task = task_file(&dir2);
    let (script2, log2) = turns_script(&dir2, &["end"]);
    let mut flags = turn_tool_flags(&server, &script2, &log2);
    flags.extend(["--text-yields".into(), "--mcp-arg".into(), "--extra".into()]);
    let out2 = dir2.path().join("run");
    ok(&om_loop(&peer, &out2, &task, &strs(&flags)));
    let text2 = run_txt(&out2);
    let line2 = text2
        .lines()
        .find(|l| l.starts_with("turns_tool: next_turn identity="))
        .unwrap();
    assert_ne!(line, line2);
}

/// `--turns-tool` without `--text-yields`: the plan offers `yield_turn`
/// and the tool answers each yield.
#[test]
fn a_turn_tool_answers_yield_calls() {
    let peer = Peer::start(&[
        "call\tc1\tyield_turn\t{\"reply\":\"It pumps.\"}",
        "call\tc2\tyield_turn\t{}",
    ]);
    let dir = TempDir::new("turn-tool-yield");
    let task = task_file(&dir);
    let (script, log_file) = turns_script(&dir, &["turn the valve, please", "end"]);
    let server = server();
    let flags = turn_tool_flags(&server, &script, &log_file);
    let out = dir.path().join("run");
    ok(&om_loop(&peer, &out, &task, &strs(&flags)));
    let (plan, log) = read_run(&out);
    assert_eq!(&plan.encode()[12..14], &[20, 0]);
    assert!(!plan.parts().policy.turns.as_ref().unwrap().text_yields);
    assert!(plan.tool(b"yield_turn").is_some());
    assert_eq!(
        std::fs::read_to_string(&log_file).unwrap(),
        "{\"index\":2,\"reply\":\"It pumps.\"}\n{\"index\":3,\"reply\":\"\"}\n"
    );
    let second = String::from_utf8(peer.request_body(2)).unwrap();
    assert!(second.contains("the valve, please"), "{second}");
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
    assert_eq!(nexts, vec![YieldNext::Delivered, YieldNext::Ended]);
    assert_eq!(outcome(&log), LoopOutcome::TurnsDone);
}

/// Every answer outside the contract closes the run `TurnSourceFailed`,
/// with words naming it in `run.txt`'s faults; the run still replays.
#[test]
fn a_turn_tool_answer_outside_the_contract_fails_the_source() {
    let cases: [(&str, &[&str], &str); 6] = [
        (
            "is-error",
            &["error"],
            "the turn tool answered a failed call (isError or a JSON-RPC error)",
        ),
        (
            "wrong-header",
            &["raw om-loop turn v2\\nhello"],
            "the turn tool's answer breaks the contract",
        ),
        (
            "header-only",
            &["raw om-loop turn v1\\n"],
            "no turn after it",
        ),
        (
            "two-items",
            &["two"],
            "content holds 2 items, not exactly one",
        ),
        (
            "end-without-newline",
            &["raw om-loop turns end v1"],
            "the answer is neither",
        ),
        (
            "timeout",
            &["sleep 4000"],
            "the turn tool did not answer before the deadline",
        ),
    ];
    let server = server();
    for (name, lines, want) in cases {
        let peer = Peer::start(&["text\tan answer"]);
        let dir = TempDir::new(name);
        let task = task_file(&dir);
        let (script, log_file) = turns_script(&dir, lines);
        let mut flags = turn_tool_flags(&server, &script, &log_file);
        flags.push("--text-yields".into());
        if name == "timeout" {
            flags.extend(["--wall-seconds".into(), "2".into()]);
        }
        let out = dir.path().join("run");
        ok(&om_loop(&peer, &out, &task, &strs(&flags)));
        let text = run_txt(&out);
        assert!(text.contains("outcome: TurnSourceFailed"), "{name}: {text}");
        assert!(
            text.contains("site=TextYield") && text.contains(want),
            "{name}: {text}"
        );
        let (_, log) = read_run(&out);
        assert_eq!(text_yields(&log)[0].next, YieldNext::SourceFailed, "{name}");
    }
}

/// `--mcp-arg` and `--mcp-env` reach the child: its command line is the
/// arguments in order, its environment exactly the pairs and the default
/// `PATH` (which `--mcp-env PATH=` replaces). Both are lines of `run.txt`
/// and both change the grants' executor in the plan.
#[test]
fn the_server_arguments_and_environment_reach_the_child_and_are_bound() {
    let server = server();
    let run = |extra: &[&str], tool: &str| -> (String, String, LoopPlan) {
        let peer = Peer::start(&[&format!("call\tm1\t{tool}\t{{}}"), "finish-call"]);
        let dir = TempDir::new("mcp-args");
        let task = task_file(&dir);
        let out = dir.path().join("run");
        let mut flags = vec![
            "--mcp-server",
            &server.0,
            "--mcp-server-sha256",
            &server.1,
            "--mcp-tool",
            tool,
        ];
        flags.extend_from_slice(extra);
        ok(&om_loop(&peer, &out, &task, &flags));
        let shown = String::from_utf8(peer.request_body(2)).unwrap();
        let (plan, _) = read_run(&out);
        (shown, run_txt(&out), plan)
    };
    let (shown, text, with_args) = run(&["--mcp-arg", "--first", "--mcp-arg", "two words"], "args");
    assert!(shown.contains(r"--first\\ntwo words"), "{shown}");
    assert!(
        text.contains("mcp_arg: \"--first\"\nmcp_arg: \"two words\"\n"),
        "{text}"
    );
    let (shown, text, with_env) = run(&["--mcp-env", "ZED=last", "--mcp-env", "ALPHA=a=b"], "env");
    assert!(
        shown.contains(r"ALPHA=a=b\\nPATH=/usr/bin:/bin:/usr/local/bin\\nZED=last"),
        "{shown}"
    );
    assert!(
        text.contains("mcp_env: \"ZED\"=\"last\"\nmcp_env: \"ALPHA\"=\"a=b\"\n"),
        "{text}"
    );
    let (shown, _, _) = run(&["--mcp-env", "PATH=/bin"], "env");
    assert!(shown.contains("PATH=/bin"), "{shown}");
    assert!(!shown.contains("/usr/local/bin"), "{shown}");
    let (_, text, bare) = run(&[], "env");
    assert!(
        !text.contains("mcp_arg:") && !text.contains("mcp_env:"),
        "{text}"
    );
    let executor = |plan: &LoopPlan| plan.parts().capabilities.grants()[0].executor;
    assert_ne!(executor(&with_args), executor(&bare));
    assert_ne!(executor(&with_env), executor(&bare));
}

/// The turn tool must be one the server lists; every misuse of the new
/// options is refused naming the option, and nothing is written.
#[test]
fn the_new_options_refuse_before_anything_is_written() {
    let peer = Peer::start(&["finish-call"]);
    let dir = TempDir::new("text-yield-refuse");
    let task = task_file(&dir);
    let turns = dir.path().join("turns.txt");
    std::fs::write(&turns, write_turns(&[SECOND.as_bytes().to_vec()])).unwrap();
    let t = turns.to_str().unwrap();
    let server = server();
    let (script, log_file) = turns_script(&dir, &["end"]);
    let s = script.to_str().unwrap();
    let mcp = ["--mcp-server", &server.0, "--mcp-server-sha256", &server.1];
    let with_mcp = |rest: &[&'static str]| -> Vec<String> {
        mcp.iter()
            .map(|x| x.to_string())
            .chain(rest.iter().map(|x| x.to_string()))
            .collect()
    };
    let owned = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<String>>();
    let cases: Vec<(Vec<String>, i32, &str)> = vec![
        (
            owned(&["--text-yields"]),
            2,
            "--text-yields needs a turn source (--turns FILE or --turns-tool NAME)",
        ),
        (
            owned(&["--turns", t, "--text-yields", "--legacy-history"]),
            2,
            "--text-yields and --legacy-history",
        ),
        (
            owned(&["--turns-tool", "next_turn"]),
            2,
            "--turns-tool needs --mcp-server",
        ),
        (
            owned(&["--mcp-arg", "x"]),
            2,
            "--mcp-arg needs --mcp-server",
        ),
        (
            owned(&["--mcp-env", "A=b"]),
            2,
            "--mcp-env needs --mcp-server",
        ),
        (
            with_mcp(&["--mcp-tool", "echo", "--mcp-env", "NOEQUALS"]),
            2,
            "--mcp-env needs KEY=VALUE",
        ),
        (
            with_mcp(&["--mcp-tool", "echo", "--mcp-env", "=value"]),
            2,
            "--mcp-env \"=value\" has an empty KEY",
        ),
        (
            with_mcp(&["--mcp-tool", "echo", "--mcp-env", "A=1", "--mcp-env", "A=2"]),
            2,
            "--mcp-env names the KEY \"A\" twice",
        ),
        (
            with_mcp(&["--mcp-arg", "x"]),
            2,
            "--mcp-server needs at least one --mcp-tool or a --turns-tool",
        ),
        (
            with_mcp(&["--turns-tool", "next.turn"]),
            2,
            "--turns-tool \"next.turn\" is not 1 to 64 bytes of [A-Za-z0-9_-]",
        ),
        (
            with_mcp(&["--turns-tool", "a", "--turns-tool", "b"]),
            2,
            "--turns-tool is given twice",
        ),
        (
            with_mcp(&["--turns-tool", "echo", "--mcp-tool", "echo"]),
            2,
            "--turns-tool echo is also an --mcp-tool",
        ),
        (
            {
                let mut v = with_mcp(&["--turns-tool", "next_turn", "--turns"]);
                v.push(t.to_string());
                v
            },
            2,
            "--turns-tool and --turns",
        ),
        (
            with_mcp(&[
                "--turns-tool",
                "next_turn",
                "--archive-trigger-permille",
                "800",
                "--archive-keep-turns",
                "2",
            ]),
            2,
            "--turns-tool and --archive-trigger-permille",
        ),
        // The server is started and does not list the tool (it was started
        // without the script).
        (
            with_mcp(&["--turns-tool", "next_turn"]),
            1,
            "the turn tool is not in the server's tools/list",
        ),
        (
            {
                let mut v = with_mcp(&["--mcp-arg", "--turns-script", "--mcp-arg"]);
                v.extend([s.to_string(), "--turns-tool".into(), "no_such_tool".into()]);
                v
            },
            1,
            "tool=\"no_such_tool\"",
        ),
    ];
    let _ = log_file;
    for (n, (flags, code, want)) in cases.into_iter().enumerate() {
        let out = dir.path().join(format!("run-{n}"));
        let e = refused(&om_loop(&peer, &out, &task, &strs(&flags)), code);
        assert!(e.contains(want), "{flags:?}: {e}");
        if code == 2 {
            assert!(!out.exists(), "{flags:?}: something was written");
        } else {
            assert!(
                !out.join("plan.bin").exists(),
                "{flags:?}: a plan was written"
            );
            assert!(
                !out.join("run.txt").exists(),
                "{flags:?}: a run was written"
            );
        }
    }
}
