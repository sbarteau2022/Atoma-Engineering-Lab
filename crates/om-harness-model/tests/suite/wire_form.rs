//! The request writer and the reply reader, checked against an independent
//! JSON implementation (`serde_json`, a dev-dependency only) and against
//! bodies written out in the tests.
//!
//! Provenance: written in this repository (first added in commit d0638ea,
//! 2026-12-13, "Add the model edge: an HTTP/1.1 port, a protocol peer and a
//! recorder").

use om_harness::ir::harness_loop::{
    ArgFault, ArgValue, CallArgs, CallRef, Message, ModelFailureKind, ModelReply, ModelRequest,
    NoticeRole, OtherKind, ParamDecl, ParamType, Sampling, StopReason, ToolOffer,
    MAX_REASONING_BYTES,
};
use om_harness::ModelError;
use om_harness_model::wire;
use om_harness_model::wire::{render_request, status_failure, Asked, Reading};
use serde_json::{json, Value};

/// The reply as the plans of before read it, and with its reasoning.
fn parse_reply(body: &[u8]) -> Result<ModelReply, ModelError> {
    wire::parse_reply(body, Reading::default())
}

fn parse_reply_reasoned(body: &[u8]) -> Result<ModelReply, ModelError> {
    let how = Reading {
        reasoned: true,
        ..Reading::default()
    };
    wire::parse_reply(body, how)
}

/// The arguments of one call as a reply to a request with no typed parameter
/// gives them.
fn parse_arguments(text: &[u8]) -> CallArgs {
    // Bytes that are no UTF-8 cannot stand in a reply; the fault is the same
    // whichever way the arguments are read.
    let Ok(text) = std::str::from_utf8(text) else {
        return wire::parse_arguments_typed(text);
    };
    let call = json!({"id": "c", "type": "function",
        "function": {"name": "lookup", "arguments": text}});
    let body = json!({"choices": [{"index": 0, "finish_reason": "tool_calls",
        "message": {"role": "assistant", "content": null, "tool_calls": [call]}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1}});
    let reply = parse_reply(body.to_string().as_bytes()).unwrap();
    reply.calls[0].args.clone()
}

fn offer() -> ToolOffer {
    ToolOffer {
        name: b"lookup".to_vec(),
        description: "finds \"things\"\nin a place".as_bytes().to_vec(),
        params: vec![
            ParamDecl {
                name: b"flag".to_vec(),
                ty: ParamType::Bool,
                description: b"a flag".to_vec(),
                required: false,
                default: None,
                format: None,
            },
            ParamDecl {
                name: b"n".to_vec(),
                ty: ParamType::Int { lo: -3, hi: 9 },
                description: b"a count".to_vec(),
                required: true,
                default: None,
                format: None,
            },
            ParamDecl {
                name: b"q".to_vec(),
                ty: ParamType::Str { max_bytes: 50 },
                description: "a query \\ with é and \u{1}".as_bytes().to_vec(),
                required: true,
                default: None,
                format: None,
            },
        ],
    }
}

fn request() -> ModelRequest {
    ModelRequest {
        messages: vec![
            Message::System(
                "sys \"quoted\"\n\ttabbed \\ backslash \u{7} bell é 日本 😀"
                    .as_bytes()
                    .to_vec(),
            ),
            Message::User(b"the task".to_vec()),
            Message::Notice {
                role: NoticeRole::TimeWarning,
                text: b"hurry".to_vec(),
            },
            Message::Assistant {
                text: b"".to_vec(),
                calls: vec![
                    CallRef {
                        id: b"call_1".to_vec(),
                        name: b"lookup".to_vec(),
                        raw_arguments: br#"{"n":1, "q" : "x\n"}"#.to_vec(),
                    },
                    CallRef {
                        id: b"call_2".to_vec(),
                        name: b"lookup".to_vec(),
                        raw_arguments: b"{not json".to_vec(),
                    },
                ],
                reasoning: None,
            },
            Message::ToolResult {
                call_id: b"call_1".to_vec(),
                text: b"result one".to_vec(),
            },
            Message::ToolResult {
                call_id: b"call_2".to_vec(),
                text: b"refused".to_vec(),
            },
            Message::Assistant {
                text: b"plain words".to_vec(),
                calls: vec![],
                reasoning: None,
            },
        ],
        tools: vec![offer()],
        sampling: Sampling {
            temperature_milli: 200,
            top_p_milli: 950,
            max_output_tokens: 512,
            seed: Some(42),
        },
    }
}

#[test]
fn the_request_is_the_json_the_documentation_says() {
    let body = render_request("some-model", &request(), None, Asked::Whole).unwrap();
    let got: Value = serde_json::from_slice(&body).expect("the request is valid JSON");
    let expected = json!({
        "model": "some-model",
        "messages": [
            {"role": "system", "content": "sys \"quoted\"\n\ttabbed \\ backslash \u{7} bell é 日本 😀"},
            {"role": "user", "content": "the task"},
            {"role": "user", "content": "hurry"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{\"n\":1, \"q\" : \"x\\n\"}"}},
                {"id": "call_2", "type": "function", "function": {"name": "lookup", "arguments": "{not json"}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "result one"},
            {"role": "tool", "tool_call_id": "call_2", "content": "refused"},
            {"role": "assistant", "content": "plain words"}
        ],
        "tools": [{"type": "function", "function": {
            "name": "lookup",
            "description": "finds \"things\"\nin a place",
            "parameters": {
                "type": "object",
                "properties": {
                    "flag": {"type": "boolean", "description": "a flag"},
                    "n": {"type": "integer", "minimum": -3, "maximum": 9, "description": "a count"},
                    "q": {"type": "string", "maxLength": 50, "description": "a query \\ with é and \u{1}"}
                },
                "required": ["n", "q"],
                "additionalProperties": false
            }
        }}],
        "temperature": 0.2,
        "top_p": 0.95,
        "max_tokens": 512,
        "seed": 42,
        "stream": false
    });
    assert_eq!(got, expected);
}

// Packet SC-3: with a lane, the `lane` member comes before `stream`, with
// `agent` and `workflow` only when named.
#[test]
fn a_lane_is_written_as_the_server_reads_it() {
    use om_ir::lane::{Lane, LaneClass};
    let mut lane = Lane::interactive();
    let body = |l: &Lane| {
        String::from_utf8(render_request("m", &request(), Some(l), Asked::Whole).unwrap()).unwrap()
    };
    assert!(
        body(&lane).ends_with(r#","lane":{"class":0},"stream":false}"#),
        "{}",
        body(&lane)
    );
    lane.class = LaneClass::from_rank(7).unwrap();
    lane.workflow = std::num::NonZeroU64::new(12);
    assert!(body(&lane).ends_with(r#","lane":{"class":7,"workflow":12},"stream":false}"#));
    lane.agent = std::num::NonZeroU64::new(3);
    let got: Value = serde_json::from_str(&body(&lane)).unwrap();
    assert_eq!(got["lane"], json!({"class": 7, "agent": 3, "workflow": 12}));
    let without: Value =
        serde_json::from_slice(&render_request("m", &request(), None, Asked::Whole).unwrap())
            .unwrap();
    assert!(!without.as_object().unwrap().contains_key("lane"));
}

#[test]
fn a_request_with_no_tools_and_no_seed_omits_them() {
    let mut q = request();
    q.tools.clear();
    q.sampling.seed = None;
    q.sampling.temperature_milli = 1000;
    let got: Value =
        serde_json::from_slice(&render_request("m", &q, None, Asked::Whole).unwrap()).unwrap();
    let object = got.as_object().unwrap();
    assert!(!object.contains_key("tools"));
    assert!(!object.contains_key("seed"));
    assert_eq!(object["temperature"], json!(1.0));
}

#[test]
fn text_that_is_not_utf8_is_unrenderable_and_never_repaired() {
    let cases: Vec<ModelRequest> = vec![
        ModelRequest {
            messages: vec![Message::System(vec![0xff])],
            ..request()
        },
        ModelRequest {
            messages: vec![Message::User(vec![b'a', 0xc0])],
            ..request()
        },
        ModelRequest {
            messages: vec![Message::Assistant {
                text: vec![],
                calls: vec![CallRef {
                    id: b"i".to_vec(),
                    name: b"n".to_vec(),
                    raw_arguments: vec![0x80],
                }],
                reasoning: None,
            }],
            ..request()
        },
        ModelRequest {
            messages: vec![Message::ToolResult {
                call_id: b"i".to_vec(),
                text: vec![0xed, 0xa0, 0x80],
            }],
            ..request()
        },
    ];
    for q in cases {
        let err = render_request("m", &q, None, Asked::Whole).unwrap_err();
        assert_eq!(err.kind, ModelFailureKind::Unrenderable, "{}", err.detail);
        assert!(err.detail.contains("is not UTF-8"), "{}", err.detail);
    }
}

fn reply_with(message: &str, finish: &str, usage: &str) -> Vec<u8> {
    format!(
        "{{\"choices\":[{{\"message\":{message},\"finish_reason\":{finish}}}],\"usage\":{usage}}}"
    )
    .into_bytes()
}

const USAGE: &str = r#"{"prompt_tokens":10,"completion_tokens":4}"#;

#[test]
fn a_reply_with_tool_calls_is_read_into_typed_calls_with_raw_arguments_kept() {
    let message = r#"{"role":"assistant","content":null,"tool_calls":[
        {"id":"call_a","type":"function","function":{"name":"lookup","arguments":"{ \"q\": \"x\", \"n\": 3, \"flag\": true }"}},
        {"id":"call_b","function":{"name":"other","arguments":"{}"}}]}"#;
    let body = reply_with(message, "\"tool_calls\"", USAGE);
    let reply = parse_reply(&body).unwrap();
    assert_eq!(reply.text, b"");
    assert_eq!(reply.stop, StopReason::ToolCalls);
    assert_eq!(reply.raw, body);
    assert_eq!(reply.calls.len(), 2);
    let first = &reply.calls[0];
    assert_eq!(first.call.id, b"call_a");
    assert_eq!(first.call.name, b"lookup");
    assert_eq!(
        first.call.raw_arguments,
        br#"{ "q": "x", "n": 3, "flag": true }"#
    );
    assert_eq!(
        first.args,
        CallArgs::Parsed {
            values: vec![
                (b"flag".to_vec(), ArgValue::Bool(true)),
                (b"n".to_vec(), ArgValue::Int(3)),
                (b"q".to_vec(), ArgValue::Str(b"x".to_vec())),
            ],
            forward: br#"{"flag":true,"n":3,"q":"x"}"#.to_vec(),
        }
    );
    assert_eq!(
        reply.calls[1].args,
        CallArgs::Parsed {
            values: vec![],
            forward: b"{}".to_vec()
        }
    );
    // The reply encodes (the loop stores it): it is a valid typed reply.
    reply.encode().unwrap();
}

#[test]
fn arguments_are_typed_by_value_and_the_forward_bytes_are_canonical() {
    let text = br#"{"z":null,"b":true,"i":-7,"big":99999999999999999999,"f":1.5,"e":1e3,"s":"a\u00e9\n","arr":[1,{"x":1}],"obj":{"b":1,"a":2}}"#;
    let CallArgs::Parsed { values, forward } = parse_arguments(text) else {
        panic!("not parsed");
    };
    let names: Vec<&[u8]> = values.iter().map(|(n, _)| n.as_slice()).collect();
    assert_eq!(
        names,
        [
            &b"arr"[..],
            b"b",
            b"big",
            b"e",
            b"f",
            b"i",
            b"obj",
            b"s",
            b"z"
        ],
        "ascending by name"
    );
    let get = |n: &[u8]| &values.iter().find(|(k, _)| k == n).unwrap().1;
    assert_eq!(*get(b"z"), ArgValue::Null);
    assert_eq!(*get(b"b"), ArgValue::Bool(true));
    assert_eq!(*get(b"i"), ArgValue::Int(-7));
    assert_eq!(*get(b"big"), ArgValue::Other(OtherKind::Number));
    assert_eq!(*get(b"f"), ArgValue::Other(OtherKind::Number));
    assert_eq!(*get(b"e"), ArgValue::Other(OtherKind::Number));
    assert_eq!(*get(b"arr"), ArgValue::Other(OtherKind::Array));
    assert_eq!(*get(b"obj"), ArgValue::Other(OtherKind::Object));
    assert_eq!(*get(b"s"), ArgValue::Str("aé\n".as_bytes().to_vec()));
    // Differential: the forward bytes are valid JSON that means the same as
    // the input, with member names in byte order and no whitespace.
    let ours: Value = serde_json::from_slice(&forward).unwrap();
    let theirs: Value = serde_json::from_slice(text).unwrap();
    assert_eq!(ours, theirs);
    assert!(!forward.contains(&b' ') && !forward.contains(&b'\n'));
    let again = parse_arguments(&forward);
    assert_eq!(
        again,
        CallArgs::Parsed {
            values: values.clone(),
            forward: forward.clone()
        },
        "canonical form is a fixed point"
    );
}

#[test]
fn arguments_that_are_not_one_strict_object_carry_their_fault() {
    for (text, fault) in [
        (&b""[..], ArgFault::NotJson),
        (b"{oops", ArgFault::NotJson),
        (b"{\"a\":1,}", ArgFault::NotJson),
        (b"{\"a\":1} x", ArgFault::NotJson),
        (b"{'a':1}", ArgFault::NotJson),
        (b"{\"a\":01}", ArgFault::NotJson),
        (b"\xff", ArgFault::NotJson),
        (b"[1]", ArgFault::NotObject),
        (b"\"text\"", ArgFault::NotObject),
        (b"3", ArgFault::NotObject),
        (b"null", ArgFault::NotObject),
        (b"{\"a\":1,\"a\":2}", ArgFault::DuplicateName),
        (b"{\"a\":{\"b\":1,\"b\":2}}", ArgFault::DuplicateName),
    ] {
        assert_eq!(
            parse_arguments(text),
            CallArgs::Malformed(fault),
            "{text:?}"
        );
    }
}

#[test]
fn a_reply_the_reader_cannot_use_is_malformed_naming_where() {
    let ok_message = r#"{"role":"assistant","content":"x"}"#;
    let cases: Vec<(Vec<u8>, &str)> = vec![
        (b"".to_vec(), "the reply is not strict JSON"),
        (b"[1]".to_vec(), "the reply is not a JSON object"),
        (b"{}".to_vec(), "member=choices"),
        (
            br#"{"choices":{},"usage":{}}"#.to_vec(),
            "choices is not an array",
        ),
        (
            br#"{"choices":[],"usage":{}}"#.to_vec(),
            "exactly one choice",
        ),
        (
            br#"{"choices":[1],"usage":{}}"#.to_vec(),
            "a choice is not an object",
        ),
        (
            br#"{"choices":[{"finish_reason":"stop"}],"usage":{}}"#.to_vec(),
            "member=message",
        ),
        (
            br#"{"choices":[{"message":3,"finish_reason":"stop"}],"usage":{}}"#.to_vec(),
            "a message is not an object",
        ),
        (
            reply_with(r#"{"content":5}"#, "\"stop\"", USAGE),
            "neither a string nor null",
        ),
        (
            reply_with(r#"{"content":"x","tool_calls":3}"#, "\"stop\"", USAGE),
            "tool_calls is not an array",
        ),
        (
            reply_with(r#"{"content":"x","tool_calls":[3]}"#, "\"stop\"", USAGE),
            "a tool call is not an object",
        ),
        (
            reply_with(
                r#"{"tool_calls":[{"id":"","function":{"name":"n","arguments":"{}"}}]}"#,
                "\"tool_calls\"",
                USAGE,
            ),
            "id is not a non-empty string",
        ),
        (
            reply_with(
                r#"{"tool_calls":[{"id":"a","type":"code","function":{"name":"n","arguments":"{}"}}]}"#,
                "\"tool_calls\"",
                USAGE,
            ),
            "not of type function",
        ),
        (
            reply_with(
                r#"{"tool_calls":[{"id":"a","function":3}]}"#,
                "\"tool_calls\"",
                USAGE,
            ),
            "function is not an object",
        ),
        (
            reply_with(
                r#"{"tool_calls":[{"id":"a","function":{"name":"","arguments":"{}"}}]}"#,
                "\"tool_calls\"",
                USAGE,
            ),
            "name is not a non-empty string",
        ),
        (
            reply_with(
                r#"{"tool_calls":[{"id":"a","function":{"name":"n"}}]}"#,
                "\"tool_calls\"",
                USAGE,
            ),
            "member=arguments",
        ),
        (
            reply_with(
                r#"{"tool_calls":[{"id":"a","function":{"name":"n","arguments":{}}}]}"#,
                "\"tool_calls\"",
                USAGE,
            ),
            "arguments are not a string",
        ),
        (
            reply_with(ok_message, "null", USAGE),
            "finish_reason is not a string",
        ),
        (
            reply_with(ok_message, "\"tool_calls\"", USAGE),
            "holds none",
        ),
        (
            format!("{{\"choices\":[{{\"message\":{ok_message},\"finish_reason\":\"stop\"}}]}}")
                .into_bytes(),
            "reports no usage",
        ),
        (
            reply_with(ok_message, "\"stop\"", "3"),
            "usage is not an object",
        ),
        (
            reply_with(ok_message, "\"stop\"", r#"{"completion_tokens":1}"#),
            "reports no token count",
        ),
        (
            reply_with(ok_message, "\"stop\"", r#"{"prompt_tokens":1}"#),
            "reports no token count",
        ),
        (
            reply_with(
                ok_message,
                "\"stop\"",
                r#"{"prompt_tokens":-1,"completion_tokens":1}"#,
            ),
            "fits u32",
        ),
        (
            reply_with(
                ok_message,
                "\"stop\"",
                r#"{"prompt_tokens":4294967296,"completion_tokens":1}"#,
            ),
            "fits u32",
        ),
        (
            reply_with(
                ok_message,
                "\"stop\"",
                r#"{"prompt_tokens":1.5,"completion_tokens":1}"#,
            ),
            "fits u32",
        ),
        (
            reply_with(
                ok_message,
                "\"stop\"",
                r#"{"prompt_tokens":"1","completion_tokens":1}"#,
            ),
            "fits u32",
        ),
    ];
    for (body, expect) in cases {
        let err = parse_reply(&body).expect_err(expect);
        assert_eq!(
            err.kind,
            ModelFailureKind::Malformed,
            "{expect}: {}",
            err.detail
        );
        assert!(
            err.detail.contains(expect),
            "wanted {expect:?} in {:?}",
            err.detail
        );
    }
}

#[test]
fn the_extremes_of_a_valid_reply_are_accepted() {
    let body = reply_with(
        r#"{"content":"x"}"#,
        "\"stop\"",
        r#"{"prompt_tokens":4294967295,"completion_tokens":0}"#,
    );
    let r = parse_reply(&body).unwrap();
    assert_eq!(
        (r.usage.prompt_tokens, r.usage.completion_tokens),
        (u32::MAX, 0)
    );
}

#[test]
fn http_statuses_map_to_the_closed_set_of_failures() {
    use ModelFailureKind::*;
    for (status, kind) in [
        (429, RateLimited),
        (408, TimedOut),
        (500, ServerError),
        (502, ServerError),
        (599, ServerError),
        (401, Auth),
        (403, Auth),
        (404, Unsupported),
        (405, Unsupported),
        (415, Unsupported),
        (422, Unsupported),
        (301, Unsupported),
        (307, Unsupported),
        (400, BadRequest),
        (409, BadRequest),
        (413, BadRequest),
        (499, BadRequest),
        (100, Malformed),
        (999, Malformed),
    ] {
        assert_eq!(status_failure(status, b"{}").kind, kind, "status {status}");
    }
    // The typed code, and only the typed code, marks a context-length refusal.
    let typed = br#"{"error":{"code":"context_length_exceeded","message":"x"}}"#;
    assert_eq!(status_failure(400, typed).kind, ContextLength);
    assert_eq!(status_failure(413, typed).kind, ContextLength);
    let text_only = br#"{"error":{"message":"maximum context length exceeded"}}"#;
    assert_eq!(status_failure(400, text_only).kind, BadRequest);
    assert_eq!(status_failure(400, b"not json").kind, BadRequest);
    // A 5xx stays a server error whatever its body says, but for the one code
    // by which `om-server relay` says that asking again changes nothing.
    assert_eq!(status_failure(500, typed).kind, ServerError);
    let kept = br#"{"error":{"code":"upstream_not_passed","message":"x"}}"#;
    assert_eq!(status_failure(502, kept).kind, Unsupported);
    assert!(!status_failure(502, kept).kind.retryable());
    let other = br#"{"error":{"code":"upstream_protocol","message":"upstream_not_passed"}}"#;
    assert_eq!(status_failure(502, other).kind, ServerError);
}

#[test]
fn a_reply_cut_by_the_output_limit_is_truncated_even_when_it_holds_calls() {
    let message = r#"{"content":"x","tool_calls":[{"id":"a","function":{"name":"n","arguments":"{\"q\":"}}]}"#;
    let r = parse_reply(&reply_with(message, "\"length\"", USAGE)).unwrap();
    assert!(r.truncated);
    assert_eq!(r.stop, StopReason::Length);
    assert_eq!(r.calls[0].args, CallArgs::Malformed(ArgFault::NotJson));
    assert_eq!(r.calls[0].call.raw_arguments, br#"{"q":"#);
}

#[test]
fn only_the_typed_context_length_code_on_a_client_error_is_a_context_failure() {
    // Hand-built protocol cases for the reader: the body is the evidence, and
    // only the one documented code in the one documented place counts.
    let kind = |status: u16, body: &[u8]| status_failure(status, body).kind;
    use ModelFailureKind::*;
    assert_eq!(
        kind(400, br#"{"error":{"code":"context_length_exceeded"}}"#),
        ContextLength
    );
    assert_eq!(
        kind(400, br#"{"error":{"code":"invalid_api_key"}}"#),
        BadRequest
    );
    assert_eq!(kind(400, br#"{"error":{"code":null}}"#), BadRequest);
    assert_eq!(
        kind(400, br#"{"error":{"message":"context_length_exceeded"}}"#),
        BadRequest
    );
    assert_eq!(
        kind(400, br#"{"code":"context_length_exceeded"}"#),
        BadRequest
    );
    assert_eq!(kind(400, b"not json"), BadRequest);
    assert_eq!(
        kind(500, br#"{"error":{"code":"context_length_exceeded"}}"#),
        ServerError
    );
}

// ------------------------------------------------- packet HAR-LIVE: reasoning

/// The reasoning reader takes `message.reasoning_content` when it is a
/// string, byte for byte after JSON unescaping, and nothing when the member
/// is absent or null. The reader of before ignores the member whatever it
/// holds.
#[test]
fn reasoning_content_is_read_verbatim_only_by_the_reasoning_reader() {
    for (member, want) in [
        ("", None),
        (r#","reasoning_content":null"#, None),
        (r#","reasoning_content":"""#, Some(String::new())),
        (
            r#","reasoning_content":"  two\nlines \"q\" \\ \u00e9 \ud83d\ude00  ""#,
            Some("  two\nlines \"q\" \\ \u{e9} \u{1f600}  ".to_string()),
        ),
    ] {
        let body = reply_with(&format!(r#"{{"content":"x"{member}}}"#), "\"stop\"", USAGE);
        let r = parse_reply_reasoned(&body).unwrap();
        assert_eq!(r.reasoning, want.map(String::into_bytes), "{member}");
        assert_eq!(r.text, b"x");
        assert_eq!(parse_reply(&body).unwrap().reasoning, None, "{member}");
    }
}

/// A `reasoning_content` that is not a string, or is longer than the bound,
/// is a malformed reply naming the member; the reader of before, which keeps
/// none of it, takes the reply.
#[test]
fn reasoning_content_of_another_kind_or_over_the_bound_is_malformed() {
    for (value, words) in [
        ("7", "message reasoning_content is neither a string nor null (at=choices[0].message.reasoning_content, kind=integer)"),
        ("[\"a\"]", "message reasoning_content is neither a string nor null (at=choices[0].message.reasoning_content, kind=array)"),
        ("{}", "message reasoning_content is neither a string nor null (at=choices[0].message.reasoning_content, kind=object)"),
        ("true", "message reasoning_content is neither a string nor null (at=choices[0].message.reasoning_content, kind=boolean)"),
    ] {
        let body = reply_with(
            &format!(r#"{{"content":"x","reasoning_content":{value}}}"#),
            "\"stop\"",
            USAGE,
        );
        let err = parse_reply_reasoned(&body).unwrap_err();
        assert_eq!(err.kind, ModelFailureKind::Malformed);
        assert!(err.detail.contains(words), "{value}: {}", err.detail);
        assert!(parse_reply(&body).is_ok(), "{value}");
    }
    let with = |len: usize| {
        reply_with(
            &format!(
                r#"{{"content":"x","reasoning_content":"{}"}}"#,
                "r".repeat(len)
            ),
            "\"stop\"",
            USAGE,
        )
    };
    let at = parse_reply_reasoned(&with(MAX_REASONING_BYTES)).unwrap();
    assert_eq!(at.reasoning.unwrap().len(), MAX_REASONING_BYTES);
    let err = parse_reply_reasoned(&with(MAX_REASONING_BYTES + 1)).unwrap_err();
    assert_eq!(err.kind, ModelFailureKind::Malformed);
    assert!(
        err.detail.contains(&format!(
            "message reasoning_content is longer than the limit (at=choices[0].message.reasoning_content, len={}, max={MAX_REASONING_BYTES})",
            MAX_REASONING_BYTES + 1
        )),
        "{}",
        err.detail
    );
}

/// An assistant message with reasoning is rendered with a
/// `reasoning_content` member after its content, and what was read from a
/// reply is what is sent back: the member's string, parsed, is the reply's
/// string. A message without reasoning has no such member.
#[test]
fn reasoning_is_rendered_on_its_assistant_message_as_it_was_read() {
    let text = "  two\nlines \"q\" \\ \u{e9} \u{1f600} \u{7}  ";
    let body = reply_with(
        &serde_json::to_string(&json!({"content": "said", "reasoning_content": text})).unwrap(),
        "\"stop\"",
        USAGE,
    );
    let read = parse_reply_reasoned(&body).unwrap();
    let q = ModelRequest {
        messages: vec![
            Message::User(b"the task".to_vec()),
            Message::Assistant {
                text: read.text.clone(),
                calls: vec![CallRef {
                    id: b"c1".to_vec(),
                    name: b"echo".to_vec(),
                    raw_arguments: b"{}".to_vec(),
                }],
                reasoning: read.reasoning.clone(),
            },
            Message::Assistant {
                text: b"bare".to_vec(),
                calls: vec![],
                reasoning: None,
            },
            Message::Assistant {
                text: b"empty".to_vec(),
                calls: vec![],
                reasoning: Some(Vec::new()),
            },
        ],
        ..request()
    };
    let sent = render_request("m", &q, None, Asked::Whole).unwrap();
    let v: Value = serde_json::from_slice(&sent).unwrap();
    let m = v["messages"].as_array().unwrap();
    assert_eq!(m[1]["reasoning_content"], text);
    let mut keys: Vec<&String> = m[1].as_object().unwrap().keys().collect();
    keys.sort();
    assert_eq!(keys, ["content", "reasoning_content", "role", "tool_calls"]);
    assert!(m[2].get("reasoning_content").is_none());
    assert_eq!(m[3]["reasoning_content"], "");
    // In the bytes the member follows the content and precedes the calls.
    let s = String::from_utf8(sent).unwrap();
    let (content, reasoning, calls) = (
        s.find("\"content\":\"said\"").unwrap(),
        s.find("\"reasoning_content\":\"  two").unwrap(),
        s.find("\"tool_calls\"").unwrap(),
    );
    assert!(content < reasoning && reasoning < calls);

    let bad = ModelRequest {
        messages: vec![Message::Assistant {
            text: vec![],
            calls: vec![],
            reasoning: Some(vec![b'a', 0xc3]),
        }],
        ..request()
    };
    let err = render_request("m", &bad, None, Asked::Whole).unwrap_err();
    assert_eq!(err.kind, ModelFailureKind::Unrenderable);
    assert!(
        err.detail.contains("an assistant message's reasoning")
            && err.detail.contains("is not UTF-8"),
        "{}",
        err.detail
    );
}

// ------------------------------------- packet KIT-3: a call that left its form

const TYPED: Reading = Reading {
    reasoned: false,
    typed: true,
    left_form: true,
};

/// `om-server` reads calls out of the model's text. Of a text that opened a
/// call and left the form it says where: from there on it is a call that
/// could not be read, and what stands before is the reply's text.
#[test]
fn a_call_our_server_could_not_read_is_a_call_and_not_words() {
    let body = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../om-server/tests/fixtures/reply-left-form.json"
    ))
    .unwrap();
    let r = wire::parse_reply(&body, TYPED).unwrap();
    assert_eq!(r.text, "Je l'écris.\n\n".as_bytes());
    assert_eq!((r.stop, r.calls.len()), (StopReason::Stop, 1));
    assert_eq!(r.calls[0].args, CallArgs::Malformed(ArgFault::NotInForm));
    let call = &r.calls[0].call;
    assert_eq!(
        (&call.id[..], &call.name[..]),
        (&b"call-7-0"[..], &b"shell"[..])
    );
    assert!(call
        .raw_arguments
        .starts_with(b"<tool_call>\n<function=shell>"));
    assert_eq!(r.raw, body);
    // Only for a plan whose calls are typed; the other readers are as before.
    let r = parse_reply(&body).unwrap();
    assert!(r.calls.is_empty() && r.text.ends_with(b"</tool_call>"));
}

/// Without a name the call has the mark it opened with; an account that does
/// not say where the call opens, or that disagrees with the reply, is a
/// malformed reply: the text is not guessed at.
#[test]
fn an_account_of_a_refused_call_is_read_strictly() {
    let said = |om: &str, message: &str| {
        let whole = reply_with(message, "\"stop\"", USAGE);
        let whole = String::from_utf8(whole).unwrap();
        let open = whole.trim_end().strip_suffix('}').unwrap();
        format!("{open},\"om\":{{\"tool_calls\":{om}}}}}").into_bytes()
    };
    let text = r#"{"content":"é <tool_call>x"}"#;
    let om = r#"{"refused":"why","at":3,"id":"c","name":null}"#;
    let r = wire::parse_reply(&said(om, text), TYPED).unwrap();
    assert_eq!(
        (&r.text[..], &r.calls[0].call.name[..]),
        ("é ".as_bytes(), &b"<tool_call>"[..])
    );
    let r = wire::parse_reply(&said(r#"{"read":0}"#, text), TYPED).unwrap();
    assert!(r.calls.is_empty());
    for (om, words) in [
        (
            r#"{"refused":"why","at":"3","id":"c","name":null}"#,
            "at=om.tool_calls.at",
        ),
        (
            r#"{"refused":"why","at":1,"id":"c","name":null}"#,
            "at=om.tool_calls.at",
        ),
        (
            r#"{"refused":"why","at":15,"id":"c","name":null}"#,
            "at=om.tool_calls.at",
        ),
        (
            r#"{"refused":"why","at":3,"name":null}"#,
            "at=om.tool_calls, member=id",
        ),
        (
            r#"{"refused":"why","at":3,"id":"","name":null}"#,
            "at=om.tool_calls.id",
        ),
        (
            r#"{"refused":"why","at":3,"id":"c","name":""}"#,
            "at=om.tool_calls.name",
        ),
        (
            r#"{"refused":"why","at":3,"id":"c","name":7}"#,
            "at=om.tool_calls.name",
        ),
        (
            r#"{"refused":7,"at":3,"id":"c","name":null}"#,
            "at=om.tool_calls.refused",
        ),
    ] {
        let e = wire::parse_reply(&said(om, text), TYPED).unwrap_err();
        assert_eq!(e.kind, ModelFailureKind::Malformed);
        assert!(e.detail.contains(words), "{om}: {}", e.detail);
    }
    // An account with the reason alone is an older server's, which took the
    // first mark for the opening.
    let r = wire::parse_reply(&said(r#"{"refused":"why"}"#, text), TYPED).unwrap();
    assert_eq!((&r.text[..], r.calls.len()), ("é ".as_bytes(), 1));
    r.encode().unwrap();
    let none = said(r#"{"refused":"why"}"#, r#"{"content":"no mark"}"#);
    let e = wire::parse_reply(&none, TYPED).unwrap_err();
    assert!(e.detail.contains("at=om.tool_calls"), "{}", e.detail);
    // A call may lack its first mark.
    for mark in ["<function=", "<parameter=", "</tool_call>"] {
        let text = format!(r#"{{"content":"é {mark}x"}}"#);
        let r = wire::parse_reply(&said(om, &text), TYPED).unwrap();
        assert_eq!(
            (&r.text[..], &r.calls[0].call.name[..]),
            ("é ".as_bytes(), mark.as_bytes())
        );
    }
    let both = r#"{"content":"é <tool_call>x","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}]}"#;
    let e = wire::parse_reply(&said(om, both), TYPED).unwrap_err();
    assert!(
        e.detail.contains("calls beside one it refused"),
        "{}",
        e.detail
    );
}

/// A call that left its form is refused and the run goes on, however long
/// its name or its text is: the reply has an encoding.
#[test]
fn a_refused_call_of_any_length_has_an_encoding() {
    let reply = |name: &str, text: &str| {
        let message = json!({ "content": format!("é <tool_call>{text}") }).to_string();
        let whole = reply_with(&message, "\"stop\"", USAGE);
        let whole = String::from_utf8(whole).unwrap();
        let open = whole.trim_end().strip_suffix('}').unwrap();
        let om = json!({"refused": "why", "at": 3, "id": "c", "name": name});
        let body = format!("{open},\"om\":{{\"tool_calls\":{om}}}}}");
        wire::parse_reply(body.as_bytes(), TYPED).unwrap()
    };
    let r = reply(&"a".repeat(256), "x");
    assert_eq!(r.calls[0].call.name.len(), 256);
    let r = reply(&"a".repeat(257), "x");
    assert_eq!(&r.calls[0].call.name[..], b"<tool_call>");
    r.encode().unwrap();
    let r = reply("shell", &"é".repeat(1 << 19));
    r.encode().unwrap();
    let kept = &r.calls[0].call.raw_arguments;
    assert!(kept.len() > (1 << 20) - 2 && std::str::from_utf8(kept).is_ok());
    assert_eq!(r.text, "é ".as_bytes());
}
