//! `om-loop --no-builtin-tools` (packet HAR-SUITE-TOOLS), driven through the
//! command as the program it is, with the real MCP test server: every
//! request's tool list holds exactly the MCP tools, a call the reply names
//! `finish` or `shell` is refused as an unknown tool and the session goes
//! on to its last user turn, the run replays, `run.txt` states the rule,
//! every misuse is refused naming both options before anything is written,
//! and a command line without the option writes the plan the build before
//! wrote, byte for byte. The protocol peer is a conformance fixture, not a
//! model: the test chooses the replies.
//!
//! Provenance: written in this repository (2026-12-21). No code from other
//! repositories.

use super::common::*;
use super::text_yield::{
    indexed, ok, om_loop, read_run, refused, run_txt, server, strs, task_file, turn_tool_flags,
    turns_script, SECOND, TASK,
};
use om_harness_model::turns_file::write_turns;
use om_ir::harness::RefusalKind;
use om_ir::harness_loop::{
    CallRefusal, Disposition, EntryKind, LoopOutcome, LoopPlan, ToolTarget, TurnSource,
};
use std::path::{Path, PathBuf};

/// The names of the tools a recorded request offers, in order.
fn offered(peer: &Peer, n: usize) -> Vec<String> {
    let body: serde_json::Value = serde_json::from_slice(&peer.request_body(n)).unwrap();
    body["tools"].as_array().map_or(Vec::new(), |tools| {
        tools
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap().to_string())
            .collect()
    })
}

/// The messages of a recorded request with the given role, as their text.
fn messages(peer: &Peer, n: usize, role: &str) -> Vec<String> {
    let body: serde_json::Value = serde_json::from_slice(&peer.request_body(n)).unwrap();
    body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["role"] == role)
        .map(|m| m["content"].as_str().unwrap_or("").to_string())
        .collect()
}

fn dispositions(out: &Path) -> Vec<Disposition> {
    let (_, log) = read_run(out);
    log.entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Turn(t) => Some(t.calls.iter().map(|c| c.disposition.clone())),
            _ => None,
        })
        .flatten()
        .collect()
}

fn turns_file(dir: &TempDir) -> PathBuf {
    let turns = dir.path().join("turns.txt");
    std::fs::write(&turns, write_turns(&[SECOND.as_bytes().to_vec()])).unwrap();
    turns
}

fn mcp_flags(server: &(String, String)) -> Vec<String> {
    vec![
        "--mcp-server".into(),
        server.0.clone(),
        "--mcp-server-sha256".into(),
        server.1.clone(),
    ]
}

/// `--turns FILE --text-yields --no-builtin-tools --mcp-tool echo --mcp-tool
/// cwd`: every request offers exactly `echo` and `cwd`; a `finish` call and
/// a `shell` call are refused as unknown, nothing of them runs, and the
/// session reaches its second user turn and closes `TurnsDone`. The plan is
/// version 17 and declares neither tool; no text the model is sent names
/// `finish`, `shell` or a scratch directory; the run replays from the
/// store alone; `run.txt` states the rule; the MCP server still runs in
/// `DIR/work`.
#[test]
fn only_the_mcp_tools_are_offered_and_a_finish_call_is_refused_as_unknown() {
    let peer = Peer::start(&[
        "finish-call",
        "call\tc1\techo\t{\"text\":\"hello\"}",
        "text\tfirst answer",
        "call\ts1\tshell\t{\"script\":\"touch ran-anyway\"}",
        "call\tc2\tcwd\t{}",
        "text\tsecond answer",
    ]);
    let dir = TempDir::new("no-builtin");
    let task = task_file(&dir);
    let turns = turns_file(&dir);
    let server = server();
    let mut flags = mcp_flags(&server);
    flags.extend(
        [
            "--turns",
            turns.to_str().unwrap(),
            "--text-yields",
            "--no-builtin-tools",
            "--mcp-tool",
            "echo",
            "--mcp-tool",
            "cwd",
        ]
        .map(String::from),
    );
    let out = dir.path().join("run");
    ok(&om_loop(&peer, &out, &task, &strs(&flags)));
    let text = run_txt(&out);
    assert!(text.contains("outcome: TurnsDone\n"), "{text}");
    assert!(text.contains("turns: 6\n"), "{text}");
    assert!(text.contains("replay: the same chain\n"), "{text}");
    assert!(
        text.contains("builtin_tools: none (--no-builtin-tools: the plan declares neither finish nor shell; a call of either name is refused as an unknown tool; the run ends when the turn source ends, at the wall, at a budget or at the context stop); process_executor=none; declared=echo,cwd\n"),
        "{text}"
    );
    assert!(!text.contains("executor:"), "{text}");
    // Every request, the first included, offers exactly the two MCP tools.
    for n in 1..=6 {
        assert_eq!(offered(&peer, n), vec!["echo", "cwd"], "request {n}");
    }
    // Nothing the first request holds names a tool that is not offered.
    let first = String::from_utf8(peer.request_body(1)).unwrap();
    for word in ["finish", "shell", "scratch"] {
        assert!(!first.contains(word), "{word}: {first}");
    }
    assert_eq!(
        messages(&peer, 1, "system"),
        vec!["You are a careful assistant. Use the tools by making tool calls. A reply with no tool call is your answer to the user's current message and hands the turn back; the user's next message, if there is one, follows it."]
    );
    assert_eq!(messages(&peer, 1, "user"), vec![TASK]);
    // The finish call's result is the refusal every unknown name gets, and
    // the session went on: request 2 follows it.
    assert_eq!(
        messages(&peer, 2, "tool"),
        vec!["refused: no tool of this name is offered in this run (tool=\"finish\")"]
    );
    // The second user turn followed the first text reply.
    assert_eq!(messages(&peer, 4, "user"), vec![TASK, SECOND]);
    assert_eq!(
        messages(&peer, 5, "tool")[2],
        "refused: no tool of this name is offered in this run (tool=\"shell\")"
    );
    assert!(!out.join("work").join("ran-anyway").exists());
    // The MCP server ran in DIR/work, which is still made.
    let work = std::fs::canonicalize(out.join("work")).unwrap();
    assert!(
        messages(&peer, 6, "tool")[3].contains(work.to_str().unwrap()),
        "{:?}",
        messages(&peer, 6, "tool")
    );

    let (plan, log) = read_run(&out);
    assert_eq!(&plan.encode()[12..14], &[17, 0]);
    assert!(plan.tool(b"finish").is_none() && plan.tool(b"shell").is_none());
    let names: Vec<&[u8]> = plan
        .parts()
        .tools
        .iter()
        .map(|t| t.offer.name.as_slice())
        .collect();
    assert_eq!(names, vec![&b"echo"[..], &b"cwd"[..]]);
    assert!(plan
        .parts()
        .tools
        .iter()
        .all(|t| matches!(t.target, ToolTarget::Tool(_))));
    let policy = plan.parts().policy.turns.as_ref().unwrap();
    assert!(policy.no_finish && policy.text_yields);
    assert!(matches!(policy.source, TurnSource::Listed(_)));
    // The one executor the plan binds is the MCP server's.
    let grants = plan.parts().capabilities.grants();
    assert_eq!(grants.len(), 2);
    assert_eq!(grants[0].executor, grants[1].executor);
    // The notices of this plan name no tool.
    let texts = &plan.parts().texts;
    assert_eq!(
        texts.time_warning,
        b"Notice: little time is left. Answer soon."
    );
    assert_eq!(
        texts.idle_continue,
        b"You made no tool call, and a call is due before you can answer. Make it."
    );
    assert_eq!(
        texts.repeat_warning,
        b"Notice: you have repeated the same call several times with the same result. Try something different."
    );
    for t in [
        &texts.time_warning,
        &texts.time_up,
        &texts.idle_continue,
        &texts.repeat_warning,
        &texts.truncated,
    ] {
        let t = String::from_utf8(t.clone()).unwrap().to_lowercase();
        assert!(!t.contains("finish") && !t.contains("shell"), "{t}");
    }
    let d = dispositions(&out);
    assert_eq!(d.len(), 4, "{d:?}");
    assert_eq!(d[0], Disposition::Refused(CallRefusal::UnknownTool));
    assert!(matches!(d[1], Disposition::Ran { .. }), "{:?}", d[1]);
    assert_eq!(d[2], Disposition::Refused(CallRefusal::UnknownTool));
    assert!(matches!(d[3], Disposition::Ran { .. }), "{:?}", d[3]);
    match log.entries().last().unwrap().body().kind {
        EntryKind::Close { outcome, .. } => assert_eq!(outcome, LoopOutcome::TurnsDone),
        ref other => panic!("{other:?}"),
    }
    let p = om_telemetry::project_folder(&out).unwrap();
    let refusals: Vec<String> = p
        .decisions
        .iter()
        .filter(|d| d.kind == om_telemetry::DecisionKind::CallRefused)
        .map(|d| d.choice.clone())
        .collect();
    assert_eq!(refusals, vec!["unknown_tool", "unknown_tool"]);
    indexed(&dir, &out);
}

/// The same command line without the option, against the same first reply:
/// the plan declares `finish` and `shell` first, the request offers them,
/// and the finish call ends the run before the second user turn. The
/// option is the whole difference.
#[test]
fn without_the_option_the_same_finish_call_ends_the_session() {
    let peer = Peer::start(&["finish-call"]);
    let dir = TempDir::new("no-builtin-contrast");
    let task = task_file(&dir);
    let turns = turns_file(&dir);
    let server = server();
    let mut flags = mcp_flags(&server);
    flags.extend(
        [
            "--turns",
            turns.to_str().unwrap(),
            "--text-yields",
            "--mcp-tool",
            "echo",
        ]
        .map(String::from),
    );
    let out = dir.path().join("run");
    ok(&om_loop(&peer, &out, &task, &strs(&flags)));
    let text = run_txt(&out);
    assert!(text.contains("outcome: Finished\n"), "{text}");
    assert!(!text.contains("builtin_tools:"), "{text}");
    assert_eq!(offered(&peer, 1), vec!["finish", "shell", "echo"]);
    let (plan, _) = read_run(&out);
    assert_eq!(&plan.encode()[12..14], &[12, 0]);
    assert!(!plan.parts().policy.turns.as_ref().unwrap().no_finish);
}

/// Under the turn tool, with a tool offered from the second user turn: the
/// first turn's requests offer `echo` alone, the second turn's `echo` and
/// `args`; the turn tool is never offered; the session ends when the turn
/// tool says so. With `--no-executor` the same plan is written, nothing is
/// attached and the MCP call is refused.
#[test]
fn a_turn_tool_and_a_later_tool_stand_beside_the_option() {
    let peer = Peer::start(&[
        "text\tfirst answer",
        "call\tc1\targs\t{}",
        "text\tsecond answer",
    ]);
    let dir = TempDir::new("no-builtin-port");
    let task = task_file(&dir);
    let (script, log_file) = turns_script(&dir, &["turn the valve, please", "end"]);
    let server = server();
    let mut flags = turn_tool_flags(&server, &script, &log_file);
    flags.extend(
        [
            "--text-yields",
            "--no-builtin-tools",
            "--mcp-tool",
            "echo",
            "--mcp-tool-from-turn",
            "args=2",
        ]
        .map(String::from),
    );
    let out = dir.path().join("run");
    ok(&om_loop(&peer, &out, &task, &strs(&flags)));
    let text = run_txt(&out);
    assert!(text.contains("outcome: TurnsDone\n"), "{text}");
    assert!(text.contains("replay: the same chain\n"), "{text}");
    assert!(text.contains("declared=echo,args\n"), "{text}");
    assert_eq!(offered(&peer, 1), vec!["echo"]);
    assert_eq!(offered(&peer, 2), vec!["echo", "args"]);
    assert_eq!(offered(&peer, 3), vec!["echo", "args"]);
    let (plan, _) = read_run(&out);
    assert_eq!(&plan.encode()[12..14], &[17, 0]);
    let policy = plan.parts().policy.turns.as_ref().unwrap();
    assert!(matches!(policy.source, TurnSource::Port { .. }));
    assert_eq!(policy.later_tools.len(), 1);
    let d = dispositions(&out);
    assert!(matches!(d[0], Disposition::Ran { .. }), "{:?}", d[0]);

    // `--no-executor`: nothing is attached, and the call is refused.
    let peer = Peer::start(&["call\tc1\techo\t{\"text\":\"hello\"}", "text\tanswer"]);
    let dir2 = TempDir::new("no-builtin-no-executor");
    let task = task_file(&dir2);
    let (script2, log2) = turns_script(&dir2, &["end"]);
    let mut flags = turn_tool_flags(&server, &script2, &log2);
    flags.extend(
        [
            "--text-yields",
            "--no-builtin-tools",
            "--mcp-tool",
            "echo",
            "--no-executor",
        ]
        .map(String::from),
    );
    let out = dir2.path().join("run");
    ok(&om_loop(&peer, &out, &task, &strs(&flags)));
    let text = run_txt(&out);
    assert!(text.contains("outcome: TurnsDone\n"), "{text}");
    assert!(text.contains("replay: the same chain\n"), "{text}");
    assert_eq!(offered(&peer, 1), vec!["echo"]);
    let d = dispositions(&out);
    assert!(
        matches!(
            d[0],
            Disposition::Gated {
                kind: RefusalKind::ExecutorNotAttached,
                ..
            }
        ),
        "{:?}",
        d[0]
    );
}

/// Every misuse of `--no-builtin-tools` is refused with exit code 2 naming
/// both options, before anything is written.
#[test]
fn the_option_refuses_beside_what_needs_finish_or_the_shell() {
    let peer = Peer::start(&["finish-call"]);
    let dir = TempDir::new("no-builtin-refuse");
    let task = task_file(&dir);
    let turns = turns_file(&dir);
    let t = turns.to_str().unwrap().to_string();
    let server = server();
    let mcp = mcp_flags(&server);
    // The command line that is taken, and what each case adds or leaves out.
    let good = |rest: &[&str]| -> Vec<String> {
        mcp.iter()
            .cloned()
            .chain(
                [
                    "--turns",
                    &t,
                    "--text-yields",
                    "--no-builtin-tools",
                    "--mcp-tool",
                    "echo",
                ]
                .map(String::from),
            )
            .chain(rest.iter().map(|x| x.to_string()))
            .collect()
    };
    let with = |rest: &[&str]| -> Vec<String> {
        mcp.iter()
            .cloned()
            .chain(rest.iter().map(|x| x.to_string()))
            .collect()
    };
    let cases: Vec<(Vec<String>, &str)> = vec![
        // No text yields: with a turn source, and with none.
        (
            with(&["--turns", &t, "--no-builtin-tools", "--mcp-tool", "echo"]),
            "--no-builtin-tools needs --text-yields (and so --turns FILE or --turns-tool NAME)",
        ),
        (
            with(&["--no-builtin-tools", "--mcp-tool", "echo"]),
            "--no-builtin-tools needs --text-yields (and so --turns FILE or --turns-tool NAME)",
        ),
        // Text yields with no turn source: the rule of `--text-yields`.
        (
            with(&["--text-yields", "--no-builtin-tools", "--mcp-tool", "echo"]),
            "--text-yields needs a turn source (--turns FILE or --turns-tool NAME)",
        ),
        // No tool the first request could offer.
        (
            vec![
                "--turns".into(),
                t.clone(),
                "--text-yields".into(),
                "--no-builtin-tools".into(),
            ],
            "--no-builtin-tools needs at least one --mcp-tool",
        ),
        (
            with(&[
                "--turns",
                &t,
                "--text-yields",
                "--no-builtin-tools",
                "--mcp-tool-from-turn",
                "echo=2",
            ]),
            "--no-builtin-tools needs at least one --mcp-tool",
        ),
        // What judges a finish.
        (
            good(&["--verifier", "engineering_verify"]),
            "--no-builtin-tools and --verifier: the verifier checks a finish",
        ),
        (
            good(&["--verifier", "engineering_verify", "--stall-limit", "2"]),
            "--no-builtin-tools and --stall-limit: every attempt at the gate is a finish",
        ),
        // What names the shell.
        (
            good(&["--executor-label", "slices/a/run/work"]),
            "--no-builtin-tools and --executor-label: the label names the shell executor",
        ),
        (
            good(&["--build-tool", "shell"]),
            "--no-builtin-tools and --build-tool shell",
        ),
        // The older plans.
        (
            good(&["--legacy-history"]),
            "--no-builtin-tools and --legacy-history: a plan with no finish tool is of plan version 17, which --legacy-history does not build",
        ),
        (
            good(&["--pre-live-plan"]),
            "--no-builtin-tools and --pre-live-plan: a plan with no finish tool is of plan version 17, which --pre-live-plan does not build",
        ),
    ];
    for (n, (flags, want)) in cases.into_iter().enumerate() {
        let out = dir.path().join(format!("run-{n}"));
        let e = refused(&om_loop(&peer, &out, &task, &strs(&flags)), 2);
        assert!(e.contains(want), "{flags:?}: {e}");
        assert!(!out.exists(), "{flags:?}: something was written");
    }
    // What needs neither tool is taken beside it: the hooks and a build
    // tool that names an MCP tool.
    let out = dir.path().join("run-taken");
    let peer = Peer::start(&["text\tone", "text\ttwo"]);
    ok(&om_loop(
        &peer,
        &out,
        &task,
        &strs(&good(&["--hooks", "--build-tool", "echo"])),
    ));
    let text = run_txt(&out);
    assert!(text.contains("outcome: TurnsDone\n"), "{text}");
    assert!(
        text.contains("declared=echo,note_research,state_hypothesis\n"),
        "{text}"
    );
    assert_eq!(
        offered(&peer, 1),
        vec!["echo", "note_research", "state_hypothesis"]
    );
}

fn hex_sha256(bytes: &[u8]) -> String {
    sha(bytes).to_string()
}

/// A command line without the option writes the plan the build before this
/// packet wrote, byte for byte: the lengths and SHA-256 digests below are
/// of `plan.bin` as `om-loop` at `d84bbc5` wrote it for these same command
/// lines (run there on 2026-12-21, with this suite's task, turns file,
/// window and token options), for the default plan (version 11), a session
/// with a yield tool (11), text yields (12) and `--pre-live-plan` (9).
#[test]
fn a_command_line_without_the_option_writes_the_plan_of_the_build_before() {
    let dir = TempDir::new("no-builtin-pins");
    let task = task_file(&dir);
    let turns = turns_file(&dir);
    let t = turns.to_str().unwrap();
    let cases: [(&str, &[&str], u8, usize, &str); 4] = [
        (
            "default",
            &[],
            11,
            1166,
            "0b69d8e97570caaa90559196c81aaa917864be78c09067feacf66ee6c7c8b68f",
        ),
        (
            "turns",
            &["--turns", t],
            11,
            1486,
            "9233082841216934f16b7476f3872a61fc40103a3f029183f4a0030371b2b9fd",
        ),
        (
            "text-yields",
            &["--turns", t, "--text-yields"],
            12,
            1355,
            "858a57d03c57cb4883df7258143e2956a382bfb914b6c2a018ce2a37426ee4a7",
        ),
        (
            "pre-live",
            &["--pre-live-plan"],
            9,
            1157,
            "401011804210dd0fa5f72a7780992659be1c397d21d8cd4c592c0613bad771e4",
        ),
    ];
    for (name, flags, version, len, digest) in cases {
        let peer = Peer::start(&["finish-call"]);
        let out = dir.path().join(name);
        ok(&om_loop(&peer, &out, &task, flags));
        let bytes = std::fs::read(out.join("plan.bin")).unwrap();
        assert_eq!(
            (bytes[12], bytes.len(), hex_sha256(&bytes).as_str()),
            (version, len, digest),
            "{name}"
        );
        let plan = LoopPlan::decode(&bytes).unwrap();
        assert!(plan.tool(b"finish").is_some() && plan.tool(b"shell").is_some());
        assert!(!run_txt(&out).contains("builtin_tools:"), "{name}");
    }
}
