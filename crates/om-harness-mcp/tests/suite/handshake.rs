//! `initialize`, `notifications/initialized` and `tools/list`.
//!
//! Provenance: written in this repository (first added in commit 39f8f03,
//! 2026-12-13, "Harness: capability gate at dispatch, tool packets, MCP stdio
//! executor").

use crate::common::*;
use om_harness_mcp::{
    file_sha256, mcp_tool_id, McpClient, McpConfig, PROTOCOL_ACCEPTED, PROTOCOL_REQUESTED,
    TOOLS_LIST_SCHEME,
};
use sha2::{Digest, Sha256};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::time::{Duration, Instant};

fn refused(rig: &Rig, mode: &str) -> String {
    message(
        McpClient::start(rig.config(mode))
            .err()
            .unwrap_or_else(|| panic!("mode {mode} was accepted")),
    )
}

#[test]
fn an_honest_server_is_accepted_and_its_identity_is_recorded() {
    let rig = Rig::new("honest");
    let transport = rig.start("honest");
    assert_eq!(PROTOCOL_REQUESTED, "2025-11-25");
    assert_eq!(transport.protocol_version(), "2025-11-25");
    assert_eq!(transport.server_name(), "om-mcp-test-server");
    assert_eq!(transport.server_version(), "1.0.0");
    let names: Vec<&str> = transport
        .listed_tools()
        .iter()
        .map(|t| t.name.as_str())
        .collect();
    assert_eq!(
        names,
        ["sha256", "echo", "sleep", "fail", "env", "cwd", "args"]
    );
    // A tool's identity is the digest of its name and of the canonical form
    // of its input schema, computed here by the public helper from the
    // schema as the server declares it.
    assert_eq!(
        transport.tool_id_of("echo").unwrap(),
        mcp_tool_id(
            "echo",
            br#"{"required":["text"],"properties":{"text":{"type":"string"}},"type":"object"}"#
        )
        .unwrap()
    );
    assert_ne!(
        transport.tool_id_of("echo").unwrap(),
        transport.tool_id_of("sha256").unwrap()
    );
}

#[test]
fn the_tools_list_digest_is_over_the_bytes_received() {
    let rig = Rig::new("digest");
    let transport = rig.start("honest");
    // Line 2 of the server's output is the tools/list answer.
    let lines = rig.tee_lines();
    assert_eq!(lines.len(), 2);
    let raw = result_span(&lines[1]);
    let mut hasher = Sha256::new();
    hasher.update(TOOLS_LIST_SCHEME.as_bytes());
    hasher.update([0u8]);
    hasher.update((raw.len() as u64).to_le_bytes());
    hasher.update(&raw);
    hasher.update(1u64.to_le_bytes());
    assert_eq!(
        transport.tools_digest().0,
        <[u8; 32]>::from(hasher.finalize())
    );
}

#[test]
fn a_server_that_chooses_the_previous_accepted_revision_is_accepted() {
    assert_eq!(PROTOCOL_ACCEPTED, ["2025-11-25", "2025-06-18"]);
    let rig = Rig::new("old");
    let transport = rig.start("old-version");
    assert_eq!(transport.protocol_version(), "2025-06-18");
}

#[test]
fn a_protocol_version_the_client_does_not_implement_is_refused_and_named() {
    let rig = Rig::new("badver");
    let text = refused(&rig, "bad-version");
    assert!(text.contains("\"1999-01-01\""), "{text}");
    assert!(text.contains("does not implement"), "{text}");
    assert!(text.contains("requested=2025-11-25"), "{text}");
    assert!(gone_within(rig.pid(), Duration::from_secs(3)));
}

#[test]
fn a_server_without_the_tools_capability_is_refused() {
    let rig = Rig::new("nocap");
    let text = refused(&rig, "no-tools-capability");
    assert!(
        text.contains("does not declare the tools capability"),
        "{text}"
    );
}

#[test]
fn a_server_that_does_not_say_who_it_is_is_refused() {
    let rig = Rig::new("noinfo");
    let text = refused(&rig, "no-server-info");
    assert!(text.contains("no serverInfo object"), "{text}");
}

#[test]
fn an_initialize_error_is_refused_with_the_error() {
    let rig = Rig::new("initerr");
    let text = refused(&rig, "init-error");
    assert!(text.contains("answered initialize with an error"), "{text}");
    assert!(text.contains("-32603"), "{text}");
}

#[test]
fn a_garbage_initialize_answer_is_refused_with_its_place_in_the_stream() {
    let rig = Rig::new("initgarbage");
    let text = refused(&rig, "init-garbage");
    assert!(
        text.contains("not an acceptable JSON-RPC message"),
        "{text}"
    );
    assert!(text.contains("stream_offset=0"), "{text}");
    assert!(text.contains("line=1"), "{text}");
    assert!(
        text.contains("seen=\"this is not a JSON-RPC message\""),
        "{text}"
    );
}

#[test]
fn an_initialize_answer_to_another_id_is_refused() {
    let rig = Rig::new("initid");
    let text = refused(&rig, "init-wrong-id");
    assert!(text.contains("not the outstanding request"), "{text}");
    assert!(text.contains("id=101"), "{text}");
    assert!(text.contains("expected_id=1"), "{text}");
}

#[test]
fn a_server_that_is_too_slow_to_start_hits_the_startup_deadline_and_is_killed() {
    let rig = Rig::new("slow");
    let mut config = rig.config("slow-start");
    config.startup_millis = 400;
    let started = Instant::now();
    let text = message(McpClient::start(config).err().expect("refused"));
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "{:?}",
        started.elapsed()
    );
    assert!(
        text.contains("did not answer before the startup deadline"),
        "{text}"
    );
    assert!(text.contains("method=initialize"), "{text}");
    assert!(
        gone_within(rig.pid(), Duration::from_secs(3)),
        "the child was left running"
    );
}

#[test]
fn a_tools_list_error_is_refused() {
    let rig = Rig::new("listerr");
    let text = refused(&rig, "list-error");
    assert!(text.contains("answered tools/list with an error"), "{text}");
}

#[test]
fn a_tool_listed_twice_is_refused() {
    let rig = Rig::new("dup");
    let text = refused(&rig, "dup-tools");
    assert!(text.contains("\"sha256\" is listed twice"), "{text}");
}

#[test]
fn a_tool_name_outside_the_allowed_characters_is_refused() {
    let rig = Rig::new("badname");
    let text = refused(&rig, "bad-tool-name");
    assert!(text.contains("no name of 1 to 128 characters"), "{text}");
}

#[test]
fn a_tool_without_an_input_schema_is_refused() {
    let rig = Rig::new("noschema");
    let text = refused(&rig, "no-input-schema");
    assert!(
        text.contains("\"bare\" has no inputSchema object"),
        "{text}"
    );
}

#[test]
fn a_repeating_cursor_is_refused() {
    let rig = Rig::new("cycle");
    let text = refused(&rig, "page-cycle");
    assert!(text.contains("the cursor repeats"), "{text}");
}

#[test]
fn a_paged_tool_list_is_collected_whole_and_digested_page_by_page() {
    let rig = Rig::new("paged");
    let transport = rig.start("paged");
    assert_eq!(transport.listed_tools().len(), 7);
    let lines = rig.tee_lines();
    assert_eq!(lines.len(), 3, "initialize and two pages");
    let mut hasher = Sha256::new();
    hasher.update(TOOLS_LIST_SCHEME.as_bytes());
    hasher.update([0u8]);
    for line in &lines[1..] {
        let raw = result_span(line);
        hasher.update((raw.len() as u64).to_le_bytes());
        hasher.update(&raw);
    }
    hasher.update(2u64.to_le_bytes());
    assert_eq!(
        transport.tools_digest().0,
        <[u8; 32]>::from(hasher.finalize())
    );
}

/// A server program that is a regular executable file, written here: a script
/// run by `/bin/sh` (the shell is not the program; it reads the file named on
/// the shebang line). A system program cannot stand in for it: the client
/// refuses a symlink as the pinned program, and on some systems `/bin/cat`
/// and `/bin/true` are symlinks (Ubuntu 26.04, the CI runner, ships the
/// uutils multicall binary behind a symlink for each of them), so a test that
/// named them would test the image and not the client.
fn script_program(dir: &Path, name: &str, body: &str) -> McpConfig {
    let path = dir.join(name);
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    let sha = file_sha256(&path).unwrap();
    McpConfig::new(path, sha, std::env::temp_dir())
}

#[test]
fn a_program_that_echoes_our_request_is_not_a_server() {
    // `cat` answers `initialize` with the request itself, a message with a
    // method and an id: a server asking us something.
    let dir = TempDir::new("echo");
    let text = message(
        McpClient::start(script_program(dir.path(), "echo-server", "exec cat"))
            .err()
            .expect("refused"),
    );
    assert!(text.contains("request of its own"), "{text}");
    assert!(text.contains("method=initialize"), "{text}");
}

#[test]
fn a_program_that_prints_one_plausible_line_is_not_a_server() {
    // The old client accepted any process that printed one well-formed line.
    // This shell reads our request and prints a line with the right id and a
    // result: well-formed, and not an initialize result.
    let shell = std::fs::canonicalize("/bin/sh").unwrap();
    let sha = file_sha256(&shell).unwrap();
    let mut config = McpConfig::new(shell, sha, std::env::temp_dir());
    config.args = vec![
        "-c".to_string(),
        r#"read line; printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{}}'; sleep 5"#.to_string(),
    ];
    let text = message(McpClient::start(config).err().expect("refused"));
    assert!(text.contains("no protocolVersion"), "{text}");
    // The offset is where the result value begins in the server's output.
    assert!(text.contains("stream_offset=33"), "{text}");
}

#[test]
fn a_program_that_exits_at_once_is_refused_with_its_exit_status() {
    // Whether the client sees the closed output or the closed input first is a
    // race; both refusals name the exit status and the offset.
    let dir = TempDir::new("exits");
    let text = message(
        McpClient::start(script_program(dir.path(), "exits-server", "exit 0"))
            .err()
            .expect("refused"),
    );
    assert!(
        text.contains("closed its output before it answered")
            || text.contains("writing to the server's input failed"),
        "{text}"
    );
    assert!(text.contains("exit=exit status: 0"), "{text}");
    assert!(text.contains("stream_offset=0"), "{text}");
}
