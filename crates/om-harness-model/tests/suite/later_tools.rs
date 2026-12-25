//! `om-loop --mcp-tool-from-turn NAME=N` (packet HAR-LATE), driven through
//! the command as the program it is, with the real MCP test server: the
//! tool is in no request before user turn N, a call to it then is refused
//! naming N, it is offered from the first request of turn N and runs;
//! `run.txt`, the chain, the replay and telemetry say so; every misuse is
//! refused naming the option, before anything is written. The protocol
//! peer is a conformance fixture, not a model: the test chooses the
//! replies.
//!
//! Provenance: written in this repository (2026-12-21). No code from other
//! repositories.

use super::common::*;
use super::text_yield::{
    ok, om_loop, read_run, refused, run_txt, server, strs, task_file, turn_tool_flags,
    turns_script, SECOND,
};
use om_harness::ir::harness_loop::{CallRefusal, Disposition, EntryKind, LoopOutcome, ToolTarget};
use om_harness_model::turns_file::write_turns;

/// The names of the tools a recorded request offers.
fn offered(peer: &Peer, n: usize) -> Vec<String> {
    let body: serde_json::Value = serde_json::from_slice(&peer.request_body(n)).unwrap();
    body["tools"].as_array().map_or(Vec::new(), |tools| {
        tools
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap().to_string())
            .collect()
    })
}

/// `--turns FILE --text-yields --mcp-tool-from-turn echo=2`: the server's
/// `echo` is in neither request of turn 1, a call to it there is refused
/// naming turn 2 and the server is not asked; from the first request of
/// turn 2 it is offered and runs. The plan is version 14; the run replays
/// with no server; `run.txt` names the model turn whose request changed
/// the tool list; telemetry has the refusal and the offer.
#[test]
fn a_server_tool_is_offered_from_a_later_user_turn() {
    let peer = Peer::start(&[
        "call\tc1\techo\t{\"text\":\"early\"}",
        "text\tfirst answer",
        "call\tc2\techo\t{\"text\":\"late\"}",
        "text\tsecond answer",
    ]);
    let dir = TempDir::new("later-tool");
    let task = task_file(&dir);
    let turns = dir.path().join("turns.txt");
    std::fs::write(&turns, write_turns(&[SECOND.as_bytes().to_vec()])).unwrap();
    let server = server();
    let out = dir.path().join("run");
    ok(&om_loop(
        &peer,
        &out,
        &task,
        &[
            "--turns",
            turns.to_str().unwrap(),
            "--text-yields",
            "--mcp-server",
            &server.0,
            "--mcp-server-sha256",
            &server.1,
            "--mcp-tool-from-turn",
            "echo=2",
        ],
    ));
    let text = run_txt(&out);
    assert!(text.contains("outcome: TurnsDone"), "{text}");
    assert!(text.contains("replay: the same chain"), "{text}");
    assert!(
        text.contains("later_tool: echo from_user_turn=2 tool_list_changed_at_model_turn=3 (the first request of user turn 2; no request before it offered the tool)\n"),
        "{text}"
    );
    for n in 1..=2 {
        assert!(
            !offered(&peer, n).contains(&"echo".to_string()),
            "request {n}"
        );
    }
    for n in 3..=4 {
        assert!(
            offered(&peer, n).contains(&"echo".to_string()),
            "request {n}"
        );
    }
    // The refusal reached the model as the call's result.
    let second = String::from_utf8(peer.request_body(2)).unwrap();
    assert!(
        second.contains("refused: this tool is offered from user turn 2, and this is user turn 1"),
        "{second}"
    );
    let fourth = String::from_utf8(peer.request_body(4)).unwrap();
    assert!(fourth.contains("late"), "{fourth}");

    let (plan, log) = read_run(&out);
    assert_eq!(&plan.encode()[12..14], &[20, 0]);
    let policy = plan.parts().policy.turns.as_ref().unwrap();
    assert_eq!(policy.later_tools.len(), 1);
    assert_eq!(policy.later_tools[0].name, b"echo");
    assert_eq!(policy.later_tools[0].from_turn, 2);
    let echo = plan.tool(b"echo").unwrap();
    assert!(matches!(echo.1.target, ToolTarget::Tool(_)));
    assert_eq!(plan.parts().capabilities.grants().len(), 1);
    let calls: Vec<Disposition> = log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Turn(t) => Some(t.calls.iter().map(|c| c.disposition.clone())),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(
        calls[0],
        Disposition::Refused(CallRefusal::NotYetOffered { from_turn: 2 })
    );
    assert!(
        matches!(calls[1], Disposition::Ran { .. }),
        "{:?}",
        calls[1]
    );
    match log.entries().last().unwrap().body().kind {
        EntryKind::Close { outcome, .. } => assert_eq!(outcome, LoopOutcome::TurnsDone),
        ref other => panic!("{other:?}"),
    }

    let p = om_telemetry::project_folder(&out).unwrap();
    let refusals: Vec<(String, Option<i64>)> = p
        .decisions
        .iter()
        .filter(|d| d.kind == om_telemetry::DecisionKind::CallRefused)
        .map(|d| (d.choice.clone(), d.arg))
        .collect();
    assert_eq!(refusals, vec![("not_yet_offered".to_string(), Some(2))]);
    let offers: Vec<(Option<u32>, String, Option<i64>)> = p
        .decisions
        .iter()
        .filter(|d| d.kind == om_telemetry::DecisionKind::ToolsOffered)
        .map(|d| (d.turn, d.choice.clone(), d.arg))
        .collect();
    assert_eq!(offers, vec![(Some(3), "added".to_string(), Some(1))]);
    indexed(&dir, &out);
}

/// Two tools offered from the same user turn: one decision names both, and
/// the run can be indexed. The index refused such a run as a duplicate while
/// the key of a decision's inputs was the role alone (schema version 10).
#[test]
fn two_tools_offered_from_one_user_turn_are_indexed() {
    let peer = Peer::start(&["text\tfirst answer", "text\tsecond answer"]);
    let dir = TempDir::new("two-later-tools");
    let task = task_file(&dir);
    let turns = dir.path().join("turns.txt");
    std::fs::write(&turns, write_turns(&[SECOND.as_bytes().to_vec()])).unwrap();
    let server = server();
    let out = dir.path().join("run");
    ok(&om_loop(
        &peer,
        &out,
        &task,
        &[
            "--turns",
            turns.to_str().unwrap(),
            "--text-yields",
            "--mcp-server",
            &server.0,
            "--mcp-server-sha256",
            &server.1,
            "--mcp-tool-from-turn",
            "echo=2",
            "--mcp-tool-from-turn",
            "cwd=2",
        ],
    ));
    let p = om_telemetry::project_folder(&out).unwrap();
    let offer = p
        .decisions
        .iter()
        .find(|d| d.kind == om_telemetry::DecisionKind::ToolsOffered)
        .unwrap();
    assert_eq!((offer.choice.as_str(), offer.arg), ("added", Some(2)));
    let tools = p.decision_inputs.iter().filter(|i| {
        (i.entry_seq, i.ordinal, i.role.as_str()) == (offer.entry_seq, offer.ordinal, "tool")
    });
    assert_eq!(tools.count(), 2);
    indexed(&dir, &out);
}

/// Under the turn tool, without text yields: the later tool comes with the
/// yield tool's session. `run.txt` says the tool was never offered when the
/// run ends before its turn.
#[test]
fn a_later_tool_beside_a_turn_tool_and_a_run_that_ends_before_its_turn() {
    let peer = Peer::start(&["call\ty1\tyield_turn\t{\"reply\":\"done\"}"]);
    let dir = TempDir::new("later-tool-port");
    let task = task_file(&dir);
    let (script, log_file) = turns_script(&dir, &["end"]);
    let server = server();
    let mut flags = turn_tool_flags(&server, &script, &log_file);
    flags.extend(["--mcp-tool-from-turn".into(), "echo=3".into()]);
    let out = dir.path().join("run");
    ok(&om_loop(&peer, &out, &task, &strs(&flags)));
    let text = run_txt(&out);
    assert!(text.contains("outcome: TurnsDone"), "{text}");
    assert!(
        text.contains(
            "later_tool: echo from_user_turn=3 never_offered (the run ended before user turn 3)\n"
        ),
        "{text}"
    );
    assert!(!offered(&peer, 1).contains(&"echo".to_string()));
    assert!(offered(&peer, 1).contains(&"yield_turn".to_string()));
    let (plan, _) = read_run(&out);
    assert_eq!(&plan.encode()[12..14], &[20, 0]);
    let p = om_telemetry::project_folder(&out).unwrap();
    assert!(!p
        .decisions
        .iter()
        .any(|d| d.kind == om_telemetry::DecisionKind::ToolsOffered));
}

/// Every misuse of `--mcp-tool-from-turn` is refused naming the option;
/// those the command line shows are refused before anything is written,
/// a tool the server does not list after it is started and before a plan
/// is written.
#[test]
fn the_later_tool_option_refuses_before_anything_is_written() {
    let peer = Peer::start(&["finish-call"]);
    let dir = TempDir::new("later-tool-refuse");
    let task = task_file(&dir);
    let turns = dir.path().join("turns.txt");
    std::fs::write(&turns, write_turns(&[SECOND.as_bytes().to_vec()])).unwrap();
    let t = turns.to_str().unwrap().to_string();
    let server = server();
    let mcp = [
        "--mcp-server".to_string(),
        server.0.clone(),
        "--mcp-server-sha256".to_string(),
        server.1.clone(),
    ];
    let with = |rest: &[&str]| -> Vec<String> {
        mcp.iter()
            .cloned()
            .chain(rest.iter().map(|x| x.to_string()))
            .collect()
    };
    let cases: Vec<(Vec<String>, i32, &str)> = vec![
        (
            vec![
                "--turns".into(),
                t.clone(),
                "--mcp-tool-from-turn".into(),
                "echo=2".into(),
            ],
            2,
            "--mcp-tool-from-turn needs --mcp-server",
        ),
        (
            with(&["--mcp-tool-from-turn", "echo=2"]),
            2,
            "--mcp-tool-from-turn needs a turn source (--turns FILE or --turns-tool NAME)",
        ),
        (
            with(&["--turns", &t, "--mcp-tool-from-turn", "echo"]),
            2,
            "--mcp-tool-from-turn needs NAME=N",
        ),
        (
            with(&["--turns", &t, "--mcp-tool-from-turn", "=2"]),
            2,
            "has an empty NAME",
        ),
        (
            with(&["--turns", &t, "--mcp-tool-from-turn", "echo=two"]),
            2,
            "--mcp-tool-from-turn echo: N needs a whole number",
        ),
        (
            with(&["--turns", &t, "--mcp-tool-from-turn", "echo=1"]),
            2,
            "N is from 2; a tool offered from user turn 1 is an --mcp-tool",
        ),
        (
            with(&[
                "--turns",
                &t,
                "--mcp-tool-from-turn",
                "echo=2",
                "--mcp-tool-from-turn",
                "echo=3",
            ]),
            2,
            "--mcp-tool-from-turn names the tool echo twice",
        ),
        (
            with(&[
                "--turns",
                &t,
                "--mcp-tool",
                "echo",
                "--mcp-tool-from-turn",
                "echo=2",
            ]),
            2,
            "--mcp-tool-from-turn echo=2 and --mcp-tool echo",
        ),
        (
            with(&["--turns-tool", "echo", "--mcp-tool-from-turn", "echo=2"]),
            2,
            "--mcp-tool-from-turn echo=2 names the --turns-tool",
        ),
        // The server is started and does not list the tool.
        (
            with(&["--turns", &t, "--mcp-tool-from-turn", "no_such_tool=2"]),
            1,
            "the MCP server does not list the tool \"no_such_tool\"",
        ),
        // The plan check: one listed turn after the task, so turn 3 is
        // never reached.
        (
            with(&["--turns", &t, "--mcp-tool-from-turn", "echo=3"]),
            1,
            "a tool is offered from a user turn the plan does not list",
        ),
    ];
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
