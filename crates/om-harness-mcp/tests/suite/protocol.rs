//! What the client does with a server that breaks the protocol, one mode of
//! the real test server per test. Every refusal names what was seen and its
//! byte offset in the server's output; offsets are taken from the file the
//! server itself writes every output byte to (`--tee`), not from the client.
//!
//! Provenance: written in this repository (first added in commit 39f8f03,
//! 2026-12-13, "Harness: capability gate at dispatch, tool packets, MCP stdio
//! executor").

use crate::common::*;
use om_harness::TransportReply;
use om_harness_mcp::{McpClient, McpConfig};
use om_ir::OmError;
use std::time::{Duration, Instant};

struct Run {
    rig: Rig,
    transport: McpClient,
    result: Result<TransportReply, OmError>,
}

impl Run {
    fn error(&self) -> String {
        match &self.result {
            Err(e) => e.to_string(),
            Ok(reply) => panic!("expected a refusal, got {reply:?}"),
        }
    }

    /// The line the server wrote as the answer to the first call (line 3).
    fn answer_line(&self) -> Vec<u8> {
        self.rig.tee_lines()[2].clone()
    }
}

fn run_with(mode: &str, edit: impl FnOnce(&mut McpConfig)) -> Run {
    let rig = Rig::new(mode);
    let mut config = rig.config(mode);
    edit(&mut config);
    let mut transport = McpClient::start(config).unwrap();
    let result = call(&mut transport, "echo", r#"{"text":"hi"}"#, &easy());
    Run {
        rig,
        transport,
        result,
    }
}

fn run(mode: &str) -> Run {
    run_with(mode, |_| {})
}

fn position(haystack: &[u8], needle: &str) -> usize {
    haystack
        .windows(needle.len())
        .position(|w| w == needle.as_bytes())
        .unwrap_or_else(|| panic!("{needle} not in {}", String::from_utf8_lossy(haystack)))
}

#[test]
fn an_answer_to_another_id_is_refused() {
    let r = run("wrong-id");
    let text = r.error();
    assert!(text.contains("not the outstanding request"), "{text}");
    assert!(
        text.contains(&format!("stream_offset={}", r.rig.line_start(3))),
        "{text}"
    );
    assert!(text.contains("line=3"), "{text}");
    assert!(text.contains("id=1003"), "{text}");
    assert!(text.contains("expected_id=3"), "{text}");
}

#[test]
fn a_second_response_arriving_with_the_answer_is_refused_at_its_own_offset() {
    let r = run("two-responses");
    let text = r.error();
    assert!(text.contains("second response after the answer"), "{text}");
    assert!(
        text.contains(&format!("stream_offset={}", r.rig.line_start(4))),
        "{text}"
    );
    assert!(text.contains("line=4"), "{text}");
    assert!(text.contains("id=4, answered_id=3"), "{text}");
}

#[test]
fn a_response_that_arrives_after_the_call_is_refused_at_the_next_call() {
    let rig = Rig::new("late");
    let mut transport = rig.start("late-second");
    let first = call(&mut transport, "echo", r#"{"text":"one"}"#, &easy()).unwrap();
    assert!(matches!(first, TransportReply::Returned(_)), "{first:?}");
    let text = message(call(&mut transport, "echo", r#"{"text":"two"}"#, &easy()).unwrap_err());
    assert!(text.contains("not the outstanding request"), "{text}");
    assert!(text.contains("id=8, expected_id=4"), "{text}");
    assert!(
        text.contains(&format!("stream_offset={}", rig.line_start(4))),
        "{text}"
    );
}

#[test]
fn a_line_that_is_not_json_is_refused_with_what_was_seen() {
    let r = run("garbage");
    let text = r.error();
    assert!(
        text.contains("not an acceptable JSON-RPC message"),
        "{text}"
    );
    assert!(
        text.contains(&format!("stream_offset={}", r.rig.line_start(3))),
        "{text}"
    );
    assert!(text.contains("line_offset=0"), "{text}");
    assert!(text.contains("seen=\"this is not json\""), "{text}");
}

#[test]
fn bytes_after_the_response_on_its_line_are_refused_at_their_offset() {
    let r = run("trailing");
    let text = r.error();
    let line = r.answer_line();
    let at = line.len() - 2;
    assert!(text.contains("extra bytes after the value"), "{text}");
    assert!(
        text.contains(&format!("stream_offset={}", r.rig.line_start(3) + at)),
        "{text}"
    );
    assert!(text.contains(&format!("line_offset={at}")), "{text}");
    assert!(text.contains("seen=\"{}\""), "{text}");
}

#[test]
fn a_line_past_the_bound_is_refused_naming_where_it_began() {
    let r = run_with("oversized", |c| c.max_line_bytes = 4096);
    let text = r.error();
    assert!(text.contains("longer than the bound"), "{text}");
    assert!(
        text.contains(&format!("stream_offset={}", r.rig.line_start(3))),
        "{text}"
    );
    assert!(text.contains("line=3"), "{text}");
    assert!(text.contains("max_line_bytes=4096"), "{text}");
    assert!(gone_within(r.rig.pid(), Duration::from_secs(3)));
}

#[test]
fn a_line_exactly_at_the_bound_is_accepted_and_one_past_it_is_not() {
    // The test server's `big` answer for echo is
    // {"jsonrpc":"2.0","id":N,"result":{"content":[{"type":"text","text":"bbb..."}]}}
    // of known length for a given size.
    for (extra, accepted) in [(0usize, true), (1, false)] {
        let rig = Rig::new("lineedge");
        let mut config = rig.config("big");
        config.max_line_bytes = 4096;
        // Framing around the text: head 28 + id digit 1 + ...; find it by
        // measurement with a first server.
        let probe = {
            let rig = Rig::new("lineprobe");
            let mut config = rig.config("big");
            config
                .args
                .extend(["--oversize".to_string(), "10".to_string()]);
            let mut t = McpClient::start(config).unwrap();
            call(&mut t, "echo", r#"{"text":"x"}"#, &easy()).unwrap();
            rig.tee_lines()[2].len()
        };
        let size = 4096 - (probe - 10) + extra;
        config
            .args
            .extend(["--oversize".to_string(), size.to_string()]);
        let mut transport = McpClient::start(config).unwrap();
        let result = call(&mut transport, "echo", r#"{"text":"x"}"#, &easy());
        assert_eq!(rig.tee_lines()[2].len(), 4096 + extra);
        assert_eq!(result.is_ok(), accepted, "{result:?}");
    }
}

#[test]
fn a_server_that_dies_in_the_middle_of_a_reply_is_refused_with_exit_status_and_stderr() {
    let r = run("exit-mid-call");
    let text = r.error();
    let tee_len = r.rig.tee_bytes().len();
    let unfinished = tee_len - r.rig.line_start(3);
    assert!(unfinished > 0);
    assert!(
        text.contains("closed its output before it answered"),
        "{text}"
    );
    assert!(text.contains(&format!("stream_offset={tee_len}")), "{text}");
    assert!(
        text.contains(&format!("unfinished_line_bytes={unfinished}")),
        "{text}"
    );
    assert!(text.contains("exit=exit status: 3"), "{text}");
    assert!(text.contains("exiting in the middle of a reply"), "{text}");
}

#[test]
fn a_server_that_exits_without_answering_is_refused_with_exit_status() {
    let r = run("exit-before-answer");
    let text = r.error();
    assert!(
        text.contains("closed its output before it answered"),
        "{text}"
    );
    assert!(text.contains("unfinished_line_bytes=0"), "{text}");
    assert!(text.contains("exit=exit status: 4"), "{text}");
    assert!(text.contains("exiting before answering"), "{text}");
    let said = "test server: exiting before answering\n";
    assert!(
        text.contains(&format!("stderr_len={},", said.len())),
        "{text}"
    );
}

#[test]
fn a_tool_list_change_notice_ends_the_session() {
    let r = run("list-changed");
    let text = r.error();
    assert!(text.contains("tool list changed"), "{text}");
    assert!(
        text.contains(&format!("stream_offset={}", r.rig.line_start(3))),
        "{text}"
    );
    assert!(
        text.contains("method=notifications/tools/list_changed"),
        "{text}"
    );
}

#[test]
fn a_request_from_the_server_is_refused_not_answered() {
    let r = run("server-request");
    let text = r.error();
    assert!(text.contains("request of its own"), "{text}");
    assert!(text.contains("method=ping"), "{text}");
    assert!(
        text.contains(&format!("stream_offset={}", r.rig.line_start(3))),
        "{text}"
    );
}

#[test]
fn a_notification_before_the_answer_is_allowed() {
    let r = run("notify");
    assert!(
        matches!(r.result, Ok(TransportReply::Returned(_))),
        "{:?}",
        r.result
    );
    // The notification was line 3 and the answer line 4.
    assert_eq!(r.rig.tee_lines().len(), 4);
}

#[test]
fn a_response_with_both_result_and_error_is_refused_at_the_second_member() {
    let r = run("both");
    let text = r.error();
    let at = position(&r.answer_line(), "\"error\"");
    assert!(text.contains("both result and error"), "{text}");
    assert!(text.contains(&format!("line_offset={at}")), "{text}");
}

#[test]
fn a_response_without_an_id_is_refused() {
    let text = run("no-id").error();
    assert!(text.contains("a response has no id"), "{text}");
    assert!(text.contains("line_offset=0"), "{text}");
}

#[test]
fn a_response_with_a_null_id_is_refused() {
    let text = run("null-id").error();
    assert!(text.contains("the id is null and not an integer"), "{text}");
    assert!(text.contains("line_offset=22"), "{text}");
}

#[test]
fn a_response_with_the_id_as_a_string_is_refused() {
    let text = run("string-id").error();
    assert!(
        text.contains("the id is string and not an integer"),
        "{text}"
    );
}

#[test]
fn a_response_that_is_not_json_rpc_2_0_is_refused() {
    let text = run("wrong-jsonrpc").error();
    assert!(text.contains("not the string \"2.0\""), "{text}");
    assert!(text.contains("line_offset=11"), "{text}");
}

#[test]
fn a_member_the_specification_does_not_define_is_refused_at_its_key() {
    let r = run("unknown-member");
    let text = r.error();
    let at = position(&r.answer_line(), "\"extra\"");
    assert!(text.contains("an unknown member \"extra\""), "{text}");
    assert!(text.contains(&format!("line_offset={at}")), "{text}");
}

#[test]
fn an_empty_line_is_refused() {
    let text = run("empty-line").error();
    assert!(text.contains("no JSON value"), "{text}");
    assert!(text.contains("line_offset=0"), "{text}");
}

#[test]
fn a_result_that_is_not_a_tool_result_is_refused_where_it_goes_wrong() {
    // (mode, what is wrong, the text in the answer line at which the
    // refusal's offset must point)
    for (mode, needle, anchor) in [
        ("bad-result", "the result has no content", "{\"nope\""),
        (
            "bad-is-error",
            "isError is string and not a boolean",
            "\"yes\"",
        ),
        (
            "result-is-array",
            "the result is array and not an object",
            "[]",
        ),
    ] {
        let r = run(mode);
        let text = r.error();
        assert!(text.contains("not a tool result"), "{mode}: {text}");
        assert!(text.contains(needle), "{mode}: {text}");
        let at = r.rig.line_start(3) + position(&r.answer_line(), anchor);
        assert!(
            text.contains(&format!("stream_offset={at}")),
            "{mode}: {text}"
        );
    }
}

#[test]
fn is_error_true_is_a_failed_call_with_the_bytes_as_received() {
    let r = run("is-error");
    let Ok(TransportReply::Failed(bytes)) = &r.result else {
        panic!("{:?}", r.result);
    };
    assert_eq!(bytes, &result_span(&r.answer_line()));
    assert!(String::from_utf8_lossy(bytes).contains("\"isError\":true"));
}

#[test]
fn a_json_rpc_error_is_a_failed_call_with_the_error_bytes() {
    let r = run("rpc-error");
    let Ok(TransportReply::Failed(bytes)) = &r.result else {
        panic!("{:?}", r.result);
    };
    assert_eq!(bytes, br#"{"code":-32000,"message":"tool exploded"}"#);
}

#[test]
fn a_fault_ends_the_session_for_good_and_kills_the_child() {
    let mut r = run("wrong-id");
    assert!(r.error().contains("not the outstanding request"));
    assert!(r.transport.ended().is_some());
    assert!(
        gone_within(r.rig.pid(), Duration::from_secs(3)),
        "the child outlived the fault"
    );
    let again =
        message(call(&mut r.transport, "echo", r#"{"text":"again"}"#, &easy()).unwrap_err());
    assert!(
        again.contains("the session has ended and is not restarted"),
        "{again}"
    );
    assert!(again.contains("earlier="), "{again}");
}

#[test]
fn a_server_that_never_answers_times_out_and_is_killed_at_the_deadline() {
    let rig = Rig::new("never");
    let mut transport = rig.start("never-answers");
    let started = Instant::now();
    let reply = call(
        &mut transport,
        "echo",
        r#"{"text":"hi"}"#,
        &limits(400, 1 << 20),
    )
    .unwrap();
    let took = started.elapsed();
    assert_eq!(reply, TransportReply::TimedOut);
    assert!(took >= Duration::from_millis(350), "{took:?}");
    assert!(took < Duration::from_secs(3), "{took:?}");
    assert!(
        gone_within(rig.pid(), Duration::from_secs(3)),
        "the child outlived the deadline"
    );
    let again = message(call(&mut transport, "echo", r#"{"text":"hi"}"#, &easy()).unwrap_err());
    assert!(again.contains("has ended"), "{again}");
}

#[test]
fn a_slow_honest_tool_is_timed_out_by_the_capability_s_wall_bound() {
    let rig = Rig::new("slow-tool");
    let mut transport = rig.start("honest");
    let started = Instant::now();
    let reply = call(
        &mut transport,
        "sleep",
        r#"{"ms":5000}"#,
        &limits(400, 1 << 20),
    )
    .unwrap();
    assert_eq!(reply, TransportReply::TimedOut);
    assert!(started.elapsed() < Duration::from_secs(3));
    assert!(gone_within(rig.pid(), Duration::from_secs(3)));
}

#[test]
fn the_output_bound_is_enforced_while_reading_not_after() {
    // The server sends 200 000 bytes; the bound is 1 000. The client stops at
    // the bound plus framing slack, kills the child, and reports the overrun.
    let rig = Rig::new("bound");
    let mut config = rig.config("big");
    config.max_line_bytes = 1 << 20;
    let mut transport = McpClient::start(config).unwrap();
    let reply = call(
        &mut transport,
        "echo",
        r#"{"text":"hi"}"#,
        &limits(20_000, 1_000),
    )
    .unwrap();
    assert_eq!(reply, TransportReply::OutputLimit);
    assert!(gone_within(rig.pid(), Duration::from_secs(3)));
    assert!(transport.ended().is_some());
}

#[test]
fn the_output_bound_is_exact_on_the_result_bytes() {
    let probe = Rig::new("exact-probe");
    let mut t = probe.start("honest");
    let TransportReply::Returned(bytes) =
        call(&mut t, "echo", r#"{"text":"exact"}"#, &easy()).unwrap()
    else {
        panic!("not returned");
    };
    let len = bytes.len() as u64;
    let rig = Rig::new("exact-at");
    let mut t = rig.start("honest");
    assert_eq!(
        call(&mut t, "echo", r#"{"text":"exact"}"#, &limits(20_000, len)).unwrap(),
        TransportReply::Returned(bytes)
    );
    let rig = Rig::new("exact-under");
    let mut t = rig.start("honest");
    assert_eq!(
        call(
            &mut t,
            "echo",
            r#"{"text":"exact"}"#,
            &limits(20_000, len - 1)
        )
        .unwrap(),
        TransportReply::OutputLimit
    );
}

#[test]
fn the_lower_of_the_line_bound_and_the_output_bound_decides() {
    // Line bound below the output bound: a refusal. Output bound below the
    // line bound: an overrun reply.
    let r = run_with("oversized", |c| c.max_line_bytes = 4096);
    assert!(r.error().contains("longer than the bound"));

    let rig = Rig::new("lower");
    let mut transport = rig.start("oversized");
    let reply = call(
        &mut transport,
        "echo",
        r#"{"text":"hi"}"#,
        &limits(20_000, 2_000),
    )
    .unwrap();
    assert_eq!(reply, TransportReply::OutputLimit);
}

#[test]
fn a_large_answer_inside_both_bounds_comes_back_whole() {
    let rig = Rig::new("large");
    let mut transport = rig.start("big");
    let reply = call(
        &mut transport,
        "echo",
        r#"{"text":"hi"}"#,
        &limits(20_000, 1 << 20),
    )
    .unwrap();
    let TransportReply::Returned(bytes) = reply else {
        panic!("{reply:?}");
    };
    assert_eq!(bytes, result_span(&rig.tee_lines()[2]));
    assert!(bytes.len() > 200_000);
}

#[test]
fn an_endless_line_is_cut_at_the_output_bound_and_at_the_line_bound_whichever_is_lower() {
    // Bytes with no newline, forever. With the output bound the lower one the
    // reply is an overrun after about the bound; with the line bound the
    // lower one it is a refusal naming where the line began.
    let rig = Rig::new("endless-out");
    let mut transport = rig.start("endless");
    let started = Instant::now();
    let reply = call(
        &mut transport,
        "echo",
        r#"{"text":"hi"}"#,
        &limits(20_000, 1_000),
    )
    .unwrap();
    assert_eq!(reply, TransportReply::OutputLimit);
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "{:?}",
        started.elapsed()
    );
    assert!(gone_within(rig.pid(), Duration::from_secs(3)));

    let rig = Rig::new("endless-line");
    let mut config = rig.config("endless");
    config.max_line_bytes = 4096;
    let mut transport = McpClient::start(config).unwrap();
    let text = message(
        call(
            &mut transport,
            "echo",
            r#"{"text":"hi"}"#,
            &limits(20_000, 1 << 20),
        )
        .unwrap_err(),
    );
    assert!(text.contains("longer than the bound"), "{text}");
    assert!(
        text.contains(&format!("stream_offset={}", rig.line_start(3))),
        "{text}"
    );
}
