//! The turn source on a real server: [`om_harness_mcp::split`] shares the
//! test server between a tool transport, which never lists the turn tool,
//! and a turn port served by `next_turn` (`--turns-script`). Each answer of
//! the contract and each answer outside it, as the real program sends them.
//!
//! Provenance: written in this repository (2026-12-20). No code from other
//! repositories.

use crate::common::*;
use om_harness::agent::{TurnAnswer, TurnPort};
use om_harness::{ToolTransport, TransportReply};
use om_harness_mcp::{split, McpClient, McpConfig, TURNS_END};
use om_ir::OmError;

/// A rig whose server serves `lines` from `next_turn`, with `extra`
/// arguments after the script.
fn scripted(tag: &str, lines: &[&str], extra: &[&str]) -> (Rig, McpConfig) {
    let rig = Rig::new(tag);
    let script = rig.dir.path().join("script.txt");
    std::fs::write(&script, lines.join("\n") + "\n").unwrap();
    let mut config = rig.config("honest");
    config.args.push("--turns-script".to_string());
    config.args.push(script.display().to_string());
    config.args.extend(extra.iter().map(|a| a.to_string()));
    (rig, config)
}

fn port_for(
    config: McpConfig,
    wall_millis: u64,
) -> (om_harness_mcp::McpShared, om_harness_mcp::McpTurnPort) {
    let server = McpClient::start(config).unwrap();
    let (shared, port) = split(server, Some("next_turn"), limits(wall_millis, 1 << 20)).unwrap();
    (shared, port.expect("a turn tool was named"))
}

fn words(e: OmError) -> String {
    message(e)
}

#[test]
fn the_turn_tool_serves_turns_and_the_end_and_is_hidden_from_the_tools() {
    let (_rig, config) = scripted(
        "turns-honest",
        &["turn the second message", "echo", "end"],
        &[],
    );
    let (mut shared, mut port) = port_for(config, 20_000);
    let listed = shared.tools();
    assert_eq!(listed.len(), 7, "the seven honest tools, not next_turn");
    assert_eq!(port.tool_name(), "next_turn");
    assert_eq!(
        port.next_turn(2, b"first reply").unwrap(),
        TurnAnswer::Turn {
            index: 2,
            text: b"the second message".to_vec()
        }
    );
    assert_eq!(
        port.next_turn(3, "a \"quoted\"\nreply".as_bytes()).unwrap(),
        TurnAnswer::Turn {
            index: 3,
            text: b"turn 3, you said: a \"quoted\"\nreply".to_vec()
        }
    );
    // The shared transport still calls the other tools on the same server.
    let echo = listed[1];
    match shared
        .call(&echo, br#"{"text":"still here"}"#, &easy())
        .unwrap()
    {
        TransportReply::Returned(raw) => {
            assert!(String::from_utf8_lossy(&raw).contains("still here"))
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(port.next_turn(4, b"").unwrap(), TurnAnswer::End);
    assert_eq!(TURNS_END, "om-loop turns end v1\n");
}

#[test]
fn the_turn_tool_cannot_be_called_through_the_shared_transport() {
    let (_rig, config) = scripted("turns-hidden", &["end"], &[]);
    let server = McpClient::start(config).unwrap();
    let id = server.tool_id_of("next_turn").expect("the server lists it");
    let (mut shared, _port) = split(server, Some("next_turn"), easy()).unwrap();
    assert!(!shared.tools().contains(&id));
    let e = words(
        shared
            .call(&id, br#"{"index":2,"reply":""}"#, &easy())
            .unwrap_err(),
    );
    assert!(e.contains("the turn tool is never offered"), "{e}");
}

#[test]
fn answers_outside_the_contract_are_refused_by_what_they_are() {
    let cases: [(&str, &str); 6] = [
        (
            "error",
            "the turn tool answered a failed call (isError or a JSON-RPC error)",
        ),
        ("two", "content holds 2 items, not exactly one"),
        (
            "raw om-loop turn v1\\n",
            "the turn header with no turn after it",
        ),
        ("raw om-loop turns end v1", "the answer is neither"),
        ("raw hello", "the answer is neither"),
        ("nonsense", "isError"),
    ];
    for (line, want) in cases {
        let (_rig, config) = scripted("turns-bad", &[line], &[]);
        let (_shared, mut port) = port_for(config, 20_000);
        let e = words(port.next_turn(2, b"r").unwrap_err());
        assert!(
            e.contains(want) && e.contains("tool=\"next_turn\", index=2"),
            "{line}: {e}"
        );
    }
    // Past the script: a failed call.
    let (_rig, config) = scripted("turns-spent", &["end"], &[]);
    let (_shared, mut port) = port_for(config, 20_000);
    assert_eq!(port.next_turn(2, b"").unwrap(), TurnAnswer::End);
    let e = words(port.next_turn(3, b"").unwrap_err());
    assert!(e.contains("failed call"), "{e}");
}

#[test]
fn a_slow_turn_tool_times_out_and_a_reply_that_is_not_utf8_is_refused() {
    let (rig, config) = scripted("turns-slow", &["sleep 3000"], &[]);
    let (_shared, mut port) = port_for(config, 300);
    let e = words(port.next_turn(2, &[0xff]).unwrap_err());
    assert!(e.contains("is not UTF-8"), "{e}");
    let e = words(port.next_turn(2, b"").unwrap_err());
    assert!(
        e.contains("did not answer before the deadline") && e.contains("wall_millis=300"),
        "{e}"
    );
    drop(rig);
}

#[test]
fn a_missing_turn_tool_and_zero_limits_are_refused() {
    let rig = Rig::new("turns-missing");
    let server = rig.start("honest");
    let e = words(split(server, Some("next_turn"), easy()).err().unwrap());
    assert!(
        e.contains("the turn tool is not in the server's tools/list") && e.contains("\"echo\""),
        "{e}"
    );
    let (_rig, config) = scripted("turns-zero", &["end"], &[]);
    let server = McpClient::start(config).unwrap();
    let e = words(
        split(server, Some("next_turn"), limits(0, 1))
            .err()
            .unwrap(),
    );
    assert!(e.contains("a turn call's limits must not be zero"), "{e}");
}

#[test]
fn the_port_identity_binds_the_server_the_tool_and_the_limits() {
    let identity = |extra: &[&str], wall: u64| {
        let (_rig, config) = scripted("turns-id", &["end"], extra);
        let (shared, port) = port_for(config, wall);
        (port.identity(), shared.identity())
    };
    let (a, server_a) = identity(&[], 20_000);
    let (b, server_b) = identity(&["--extra"], 20_000);
    assert_ne!(a, b, "another argument is another port");
    assert_ne!(server_a, server_b);
    // One server, run three times: the same limits are the same port, and
    // either limit changed is another port on the same server.
    let (_rig, config) = scripted("turns-limits", &["end"], &[]);
    let ported = |wall: u64, output: u64| {
        let server = McpClient::start(config.clone()).unwrap();
        let (shared, port) = split(server, Some("next_turn"), limits(wall, output)).unwrap();
        (port.unwrap().identity(), shared.identity())
    };
    let (same, server_same) = ported(20_000, 1 << 20);
    let (again, server_again) = ported(20_000, 1 << 20);
    let (slower, server_slower) = ported(10_000, 1 << 20);
    let (smaller, server_smaller) = ported(20_000, 1 << 10);
    assert_eq!(same, again, "the same server and limits are the same port");
    assert_eq!(server_same, server_again);
    assert_eq!(server_same, server_slower);
    assert_eq!(server_same, server_smaller);
    assert_ne!(same, slower, "another wall limit is another port");
    assert_ne!(same, smaller, "another output limit is another port");
    assert_ne!(same, server_same, "the port is not the server's identity");
    // The shared transport has the server's own identity, and no turn tool
    // leaves the server as it was.
    let (_rig, config) = scripted("turns-none", &["end"], &[]);
    let server = McpClient::start(config).unwrap();
    let own = server.identity();
    let all = server.tools();
    let (shared, port) = split(server, None, easy()).unwrap();
    assert!(port.is_none());
    assert_eq!(shared.identity(), own);
    assert_eq!(shared.tools(), all);
}
