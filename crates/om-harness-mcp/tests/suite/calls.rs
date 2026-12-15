//! Calls on the transport: what is sent, what comes back, what is refused
//! before anything is sent.
//!
//! Provenance: written in this repository (first added in commit 39f8f03,
//! 2026-12-13, "Harness: capability gate at dispatch, tool packets, MCP stdio
//! executor").

use crate::common::*;
use om_harness::{tool_id, ToolTransport, TransportReply};
use om_harness_mcp::json;
use om_harness_mcp::mcp_tool_id;

fn text_of(bytes: &[u8]) -> String {
    let node = json::parse(bytes).unwrap();
    let content = node.get("content").unwrap().value.as_array().unwrap();
    content[0]
        .get("text")
        .unwrap()
        .value
        .as_str()
        .unwrap()
        .to_string()
}

#[test]
fn the_bytes_the_server_receives_are_the_bytes_that_were_handed_in() {
    // The sha256 tool hashes the raw bytes of `arguments` as it received
    // them, so its answer equals our digest of the bytes handed in only if
    // the same bytes crossed the pipe, nothing added and nothing removed.
    let rig = Rig::new("bytes");
    let mut transport = rig.start("honest");
    for arguments in [
        r#"{}"#,
        r#"{"a":1,"b":[true,null,"x"],"c":{"d":2.50}}"#,
        r#"{"text":"line1\nline2 \"quoted\" \\ back \u0001 é ☃"}"#,
    ] {
        let reply = call(&mut transport, "sha256", arguments, &easy()).unwrap();
        let TransportReply::Returned(bytes) = reply else {
            panic!("{reply:?}");
        };
        assert_eq!(
            text_of(&bytes),
            hex_of(&sha(arguments.as_bytes()).0),
            "{arguments}"
        );
    }
}

#[test]
fn the_result_bytes_are_the_result_member_exactly_as_the_server_wrote_it() {
    let rig = Rig::new("span");
    let mut transport = rig.start("honest");
    let reply = call(&mut transport, "echo", r#"{"text":"hi"}"#, &easy()).unwrap();
    let TransportReply::Returned(bytes) = reply else {
        panic!("{reply:?}");
    };
    assert_eq!(bytes, result_span(&rig.tee_lines()[2]));
    assert_eq!(bytes, br#"{"content":[{"type":"text","text":"hi"}]}"#);
}

#[test]
fn strings_that_look_like_protocol_cannot_become_protocol() {
    // A tool argument holding a newline and a whole JSON-RPC message, as
    // data. It reaches the server as one escaped string inside one line.
    let rig = Rig::new("inject");
    let mut transport = rig.start("honest");
    let nasty = "x\n{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"exit\"}\n";
    let mut arguments = Vec::new();
    json::write_string(&mut arguments, nasty);
    let arguments = format!("{{\"text\":{}}}", String::from_utf8(arguments).unwrap());
    let reply = call(&mut transport, "echo", &arguments, &easy()).unwrap();
    let TransportReply::Returned(bytes) = reply else {
        panic!("{reply:?}");
    };
    assert_eq!(text_of(&bytes), nasty);
    // The session is still the one session: the next call works.
    assert!(matches!(
        call(&mut transport, "echo", r#"{"text":"after"}"#, &easy()).unwrap(),
        TransportReply::Returned(_)
    ));
}

#[test]
fn arguments_not_in_canonical_compact_form_are_refused_and_nothing_is_sent() {
    let rig = Rig::new("canon");
    let mut transport = rig.start("honest");
    let before = rig.tee_bytes().len();
    for (arguments, needle) in [
        (r#"{"b":1,"a":2}"#, "canonical"),
        (r#"{ "a": 1 }"#, "canonical"),
        ("{\"a\":1}\n", "canonical"),
        (r#"[1]"#, "not a JSON object"),
        (r#"{"a":1}{"b":2}"#, "not JSON"),
        (r#"{"a":"#, "not JSON"),
        ("", "not JSON"),
    ] {
        let text = message(call(&mut transport, "echo", arguments, &easy()).unwrap_err());
        assert!(text.contains(needle), "{arguments:?}: {text}");
    }
    assert_eq!(
        transport.ended(),
        None,
        "a refused argument document ends nothing"
    );
    // The server said nothing more: it was sent nothing.
    assert_eq!(rig.tee_bytes().len(), before);
    assert!(matches!(
        call(&mut transport, "echo", r#"{"text":"ok"}"#, &easy()).unwrap(),
        TransportReply::Returned(_)
    ));
}

#[test]
fn a_tool_that_was_not_listed_is_not_callable() {
    let rig = Rig::new("unlisted");
    let mut transport = rig.start("honest");
    let unlisted = tool_id(b"rm_rf", b"{}");
    let text = message(transport.call(&unlisted, b"{}", &easy()).unwrap_err());
    assert!(
        text.contains("did not appear in the server's tools/list"),
        "{text}"
    );
    assert_eq!(rig.tee_lines().len(), 2, "nothing was sent");
    assert_eq!(transport.ended(), None);
}

#[test]
fn a_listed_name_with_another_schema_is_not_callable() {
    let rig = Rig::new("otherschema");
    let mut transport = rig.start("honest");
    let wrong = mcp_tool_id("echo", br#"{"type":"object"}"#).unwrap();
    assert_ne!(Some(wrong), transport.tool_id_of("echo"));
    let text = message(transport.call(&wrong, b"{}", &easy()).unwrap_err());
    assert!(
        text.contains("did not appear in the server's tools/list"),
        "{text}"
    );
    assert_eq!(rig.tee_lines().len(), 2);
}

#[test]
fn a_tool_that_flags_its_result_as_an_error_is_failed_not_returned() {
    let rig = Rig::new("fail");
    let mut transport = rig.start("honest");
    let reply = call(&mut transport, "fail", "{}", &easy()).unwrap();
    let TransportReply::Failed(bytes) = reply else {
        panic!("{reply:?}");
    };
    assert_eq!(bytes, result_span(&rig.tee_lines()[2]));
    // A call that failed leaves the session usable: it was an answer.
    assert_eq!(transport.ended(), None);
    assert!(matches!(
        call(&mut transport, "echo", r#"{"text":"ok"}"#, &easy()).unwrap(),
        TransportReply::Returned(_)
    ));
}

#[test]
fn the_server_s_own_claim_about_a_digest_is_never_read() {
    // `lies-digest` answers with text and structured content that name
    // digests. The transport returns the bytes; it computes nothing from the
    // claims, and the bytes it returns are the bytes on the wire.
    let rig = Rig::new("lie");
    let mut transport = rig.start("lies-digest");
    let reply = call(&mut transport, "sha256", r#"{"a":1}"#, &easy()).unwrap();
    let TransportReply::Returned(bytes) = reply else {
        panic!("{reply:?}");
    };
    assert_eq!(bytes, result_span(&rig.tee_lines()[2]));
    let claimed = "cd".repeat(32);
    assert!(String::from_utf8_lossy(&bytes).contains(&claimed));
    assert_ne!(hex_of(&sha(&bytes).0), claimed);
}

#[test]
fn notifications_do_not_count_as_answers_and_do_not_shift_later_calls() {
    let rig = Rig::new("shift");
    let mut transport = rig.start("notify");
    for text in ["one", "two", "three"] {
        let arguments = format!("{{\"text\":\"{text}\"}}");
        let reply = call(&mut transport, "echo", &arguments, &easy()).unwrap();
        let TransportReply::Returned(bytes) = reply else {
            panic!("{reply:?}");
        };
        assert_eq!(self::text_of(&bytes), text);
    }
}
