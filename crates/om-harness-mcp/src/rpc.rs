//! JSON-RPC 2.0 messages for the MCP client, over stdio and Streamable HTTP:
//! building requests with an escaping writer, and classifying what the server
//! sent.
//!
//! Provenance: written in this repository (the harness second batch,
//! 2026-12-13, ONE_MIND.md §3.6 and the §11 log). It answers the audit
//! `evidence/intake/harness/AUDIT-mcp-client.txt` of record IR-C-HAR-01
//! (`sbarteau2022/MetaSuperIntelligenceLabs-GlobalHack-A-thon-SoloDevTrack`
//! at `3a2ceca9f1`); no code of the source is carried.
//!
//! Requests are built here from typed parts. A string goes through
//! [`json::write_string`]; an integer is formatted from an `i64`; the only
//! caller-supplied bytes that are copied into a request are the tool-call
//! arguments, and [`check_arguments`] has parsed them and checked that they
//! are one canonical compact JSON object before they get here, so they
//! cannot carry a newline, a second member or a second message.

use om_ir::OmError;
use om_json::{self as json, JsonError, Node, Value};

/// The largest tool-call argument document the edge accepts, the same bound
/// the plan encoding applies.
use om_harness::ir::harness::MAX_TOOL_ARGUMENT_BYTES;

/// A request: `{"jsonrpc":"2.0","id":N,"method":...,"params":...}` plus the
/// terminating newline. `params` is left out when empty.
fn request(id: i64, method: &str, params: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 + params.len());
    out.extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":");
    out.extend_from_slice(id.to_string().as_bytes());
    out.extend_from_slice(b",\"method\":");
    json::write_string(&mut out, method);
    if !params.is_empty() {
        out.extend_from_slice(b",\"params\":");
        out.extend_from_slice(params);
    }
    out.extend_from_slice(b"}\n");
    out
}

/// The `initialize` request.
pub fn initialize_request(
    id: i64,
    protocol_version: &str,
    client_name: &str,
    client_version: &str,
) -> Vec<u8> {
    let mut params = Vec::new();
    params.extend_from_slice(b"{\"protocolVersion\":");
    json::write_string(&mut params, protocol_version);
    params.extend_from_slice(b",\"capabilities\":{},\"clientInfo\":{\"name\":");
    json::write_string(&mut params, client_name);
    params.extend_from_slice(b",\"version\":");
    json::write_string(&mut params, client_version);
    params.extend_from_slice(b"}}");
    request(id, "initialize", &params)
}

/// The `notifications/initialized` notification.
pub fn initialized_notification() -> Vec<u8> {
    b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n".to_vec()
}

/// A `tools/list` request, with a cursor if this is not the first page.
pub fn tools_list_request(id: i64, cursor: Option<&str>) -> Vec<u8> {
    match cursor {
        None => request(id, "tools/list", b""),
        Some(cursor) => {
            let mut params = Vec::new();
            params.extend_from_slice(b"{\"cursor\":");
            json::write_string(&mut params, cursor);
            params.push(b'}');
            request(id, "tools/list", &params)
        }
    }
}

/// A `tools/call` request. `arguments` must have passed [`check_arguments`].
pub fn tools_call_request(id: i64, name: &str, arguments: &[u8]) -> Vec<u8> {
    let mut params = Vec::with_capacity(32 + arguments.len());
    params.extend_from_slice(b"{\"name\":");
    json::write_string(&mut params, name);
    params.extend_from_slice(b",\"arguments\":");
    params.extend_from_slice(arguments);
    params.push(b'}');
    request(id, "tools/call", &params)
}

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.mcp: {what} ({detail})"))
}

/// Checks that `arguments` is exactly one JSON object written in the
/// canonical compact form of [`json::canonical`]. The bytes the engine hashes
/// into the receipt, the bytes recorded in the plan and the bytes written to
/// the server are then the same bytes, and there is nothing in them for a
/// request writer to escape or a line reader to split.
pub fn check_arguments(arguments: &[u8]) -> Result<(), OmError> {
    if arguments.len() > MAX_TOOL_ARGUMENT_BYTES {
        return Err(refuse(
            "tool arguments are longer than the bound",
            format!("len={}, max={MAX_TOOL_ARGUMENT_BYTES}", arguments.len()),
        ));
    }
    let node = json::parse(arguments).map_err(|e| {
        refuse(
            "tool arguments are not JSON",
            format!(
                "{}, offset={}, seen={}",
                e.what,
                e.offset,
                json::excerpt(arguments, e.offset)
            ),
        )
    })?;
    if !node.is_object() {
        return Err(refuse(
            "tool arguments are not a JSON object",
            format!("kind={}", node.kind()),
        ));
    }
    let mut canonical = Vec::with_capacity(arguments.len());
    json::canonical(&node, arguments, &mut canonical);
    if canonical != arguments {
        let at = canonical
            .iter()
            .zip(arguments)
            .position(|(a, b)| a != b)
            .unwrap_or_else(|| canonical.len().min(arguments.len()));
        return Err(refuse(
            "tool arguments are not in canonical compact form",
            format!("offset={at}, seen={}", json::excerpt(arguments, at)),
        ));
    }
    Ok(())
}

/// One message the server sent: a stdio line, or the data of an HTTP answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Message {
    /// A response to a request of ours.
    Response {
        id: i64,
        /// True for an `error` member, false for a `result` member.
        is_error: bool,
        /// Offsets in the line of the `result` or `error` value's bytes.
        start: usize,
        end: usize,
    },
    /// A message with a method and no id.
    Notification { method: String },
    /// A message with a method and an id: the server asking us something.
    ServerRequest { method: String },
}

/// The most notifications taken while one answer is waited for.
const MAX_NOTIFICATIONS: usize = 64;

/// The `result` or `error` a server answered with.
pub(crate) struct Answer {
    pub(crate) is_error: bool,
    pub(crate) raw: Vec<u8>,
    /// Offset in the server's output of `raw`'s first byte.
    pub(crate) stream_offset: u64,
}

/// One wait for the answer to request `id`: the rules on what a server may
/// send meanwhile, the same for both transports.
pub(crate) struct Wait {
    id: i64,
    pub(crate) answer: Option<Answer>,
    notifications: usize,
}

impl Wait {
    pub(crate) fn new(id: i64) -> Wait {
        Wait {
            id,
            answer: None,
            notifications: 0,
        }
    }

    /// Takes one message. `at` is where `bytes` starts in the server's
    /// output and `place` says where for a refusal. `Err` is what was broken
    /// and the refusal's detail.
    pub(crate) fn take(
        &mut self,
        message: Message,
        bytes: &[u8],
        at: u64,
        place: impl std::fmt::Display,
    ) -> Result<(), (&'static str, String)> {
        let id = self.id;
        match message {
            Message::Response {
                id: got,
                is_error,
                start,
                end,
            } => {
                if self.answer.is_some() {
                    return Err((
                        "the server sent a second response after the answer",
                        format!("{place}, id={got}, answered_id={id}"),
                    ));
                }
                if got != id {
                    return Err((
                        "the server answered an id that is not the outstanding request",
                        format!("{place}, id={got}, expected_id={id}"),
                    ));
                }
                self.answer = Some(Answer {
                    is_error,
                    raw: bytes[start..end].to_vec(),
                    stream_offset: at + start as u64,
                });
            }
            Message::Notification { method } => {
                self.notifications += 1;
                if method == "notifications/tools/list_changed" {
                    return Err((
                        "the server's tool list changed during the session",
                        format!("{place}, method={method}"),
                    ));
                }
                if self.notifications > MAX_NOTIFICATIONS {
                    return Err((
                        "the server sent too many notifications",
                        format!("{place}, max={MAX_NOTIFICATIONS}"),
                    ));
                }
            }
            Message::ServerRequest { method } => {
                return Err((
                    "the server sent a request of its own, which this client does not answer",
                    format!("{place}, method={method}"),
                ));
            }
        }
        Ok(())
    }
}

fn bad(offset: usize, what: impl Into<String>) -> JsonError {
    JsonError {
        offset,
        what: what.into(),
    }
}

/// Classifies one line. Errors carry the offset in the line of what was
/// wrong. A line is accepted only if it is a JSON-RPC 2.0 object with exactly
/// the members the specification allows for its kind.
pub fn classify(line: &[u8]) -> Result<Message, JsonError> {
    let root = json::parse(line)?;
    let Value::Object(members) = &root.value else {
        return Err(bad(
            root.start,
            format!(
                "a message must be a JSON object, not {} (batches are not supported)",
                root.kind()
            ),
        ));
    };
    for member in members {
        if !matches!(
            member.key.as_str(),
            "jsonrpc" | "id" | "method" | "params" | "result" | "error"
        ) {
            return Err(bad(
                member.key_start,
                format!("an unknown member {:?}", member.key),
            ));
        }
    }
    match root.get("jsonrpc") {
        None => return Err(bad(root.start, "the message has no jsonrpc member")),
        Some(m) if m.value.as_str() != Some("2.0") => {
            return Err(bad(
                m.value.start,
                format!("jsonrpc is {} and not the string \"2.0\"", m.value.kind()),
            ));
        }
        Some(_) => {}
    }
    let id = root.get("id");
    let method = root.get("method");
    let result = root.get("result");
    let error = root.get("error");

    if let Some(method) = method {
        if let Some(other) = result.or(error) {
            return Err(bad(
                other.key_start,
                "a message with a method also has a result or an error",
            ));
        }
        let Some(name) = method.value.as_str() else {
            return Err(bad(
                method.value.start,
                format!("method is {} and not a string", method.value.kind()),
            ));
        };
        if let Some(params) = root.get("params") {
            if !matches!(params.value.value, Value::Object(_) | Value::Array(_)) {
                return Err(bad(
                    params.value.start,
                    format!("params is {}", params.value.kind()),
                ));
            }
        }
        return Ok(match id {
            Some(_) => Message::ServerRequest {
                method: name.to_string(),
            },
            None => Message::Notification {
                method: name.to_string(),
            },
        });
    }

    if let Some(params) = root.get("params") {
        return Err(bad(params.key_start, "a response has params"));
    }
    let Some(id) = id else {
        return Err(bad(root.start, "a response has no id"));
    };
    let Some(id_value) = id.value.as_i64() else {
        return Err(bad(
            id.value.start,
            format!("the id is {} and not an integer", id.value.kind()),
        ));
    };
    let (is_error, body) = match (result, error) {
        (Some(_), Some(second)) => {
            let at = result.map_or(0, |r| r.key_start).max(second.key_start);
            return Err(bad(at, "a response has both result and error"));
        }
        (None, None) => return Err(bad(root.start, "a response has neither result nor error")),
        (Some(r), None) => (false, r),
        (None, Some(e)) => (true, e),
    };
    if is_error {
        check_error_object(&body.value)?;
    }
    Ok(Message::Response {
        id: id_value,
        is_error,
        start: body.value.start,
        end: body.value.end,
    })
}

fn check_error_object(node: &Node) -> Result<(), JsonError> {
    let Value::Object(members) = &node.value else {
        return Err(bad(
            node.start,
            format!("error is {} and not an object", node.kind()),
        ));
    };
    for member in members {
        if !matches!(member.key.as_str(), "code" | "message" | "data") {
            return Err(bad(
                member.key_start,
                format!("an unknown member {:?} in error", member.key),
            ));
        }
    }
    match node.get("code") {
        Some(code) if code.value.as_i64().is_some() => {}
        Some(code) => {
            return Err(bad(
                code.value.start,
                format!("error.code is {} and not an integer", code.value.kind()),
            ))
        }
        None => return Err(bad(node.start, "error has no code")),
    }
    match node.get("message") {
        Some(message) if message.value.as_str().is_some() => {}
        Some(message) => {
            return Err(bad(
                message.value.start,
                format!("error.message is {} and not a string", message.value.kind()),
            ))
        }
        None => return Err(bad(node.start, "error has no message")),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn classified(line: &str) -> Result<Message, JsonError> {
        classify(line.as_bytes())
    }

    #[test]
    fn a_result_response() {
        let line = r#"{"jsonrpc":"2.0","id":7,"result":{"content":[]}}"#;
        let Ok(Message::Response {
            id,
            is_error,
            start,
            end,
        }) = classified(line)
        else {
            panic!("not a response");
        };
        assert_eq!((id, is_error), (7, false));
        assert_eq!(&line[start..end], r#"{"content":[]}"#);
    }

    #[test]
    fn an_error_response() {
        let line = r#"{"jsonrpc":"2.0","id":1,"error":{"code":-32601,"message":"no","data":[1]}}"#;
        let Ok(Message::Response { is_error, .. }) = classified(line) else {
            panic!("not a response");
        };
        assert!(is_error);
    }

    #[test]
    fn notifications_and_server_requests() {
        assert_eq!(
            classified(r#"{"jsonrpc":"2.0","method":"notifications/message","params":{}}"#),
            Ok(Message::Notification {
                method: "notifications/message".to_string()
            })
        );
        assert_eq!(
            classified(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#),
            Ok(Message::ServerRequest {
                method: "ping".to_string()
            })
        );
    }

    #[test]
    fn refusals_name_what_and_where() {
        for (line, offset, needle) in [
            (r#"{"jsonrpc":"2.0","result":{}}"#, 0, "no id"),
            (r#"{"jsonrpc":"2.0","id":null,"result":{}}"#, 22, "null"),
            (r#"{"jsonrpc":"2.0","id":"7","result":{}}"#, 22, "string"),
            (r#"{"jsonrpc":"2.0","id":7.5,"result":{}}"#, 22, "number"),
            (
                r#"{"jsonrpc":"2.0","id":1,"result":{},"error":{"code":1,"message":"x"}}"#,
                36,
                "both",
            ),
            (r#"{"jsonrpc":"2.0","id":1}"#, 0, "neither"),
            (
                r#"{"jsonrpc":"1.0","id":1,"result":{}}"#,
                11,
                "not the string",
            ),
            (r#"{"id":1,"result":{}}"#, 0, "no jsonrpc"),
            (
                r#"{"jsonrpc":"2.0","id":1,"result":{},"extra":1}"#,
                36,
                "unknown",
            ),
            (r#"[{"jsonrpc":"2.0","id":1,"result":{}}]"#, 0, "batches"),
            (
                r#"{"jsonrpc":"2.0","id":1,"error":{"code":"x","message":"m"}}"#,
                40,
                "integer",
            ),
            (
                r#"{"jsonrpc":"2.0","id":1,"error":{"code":1,"message":5}}"#,
                52,
                "error.message is integer",
            ),
            (
                r#"{"jsonrpc":"2.0","id":1,"error":{"code":1}}"#,
                32,
                "no message",
            ),
            (
                r#"{"jsonrpc":"2.0","id":1,"error":"boom"}"#,
                32,
                "not an object",
            ),
            (
                r#"{"jsonrpc":"2.0","id":1,"method":"x","result":{}}"#,
                37,
                "method also",
            ),
            (
                r#"{"jsonrpc":"2.0","id":1,"params":{},"result":{}}"#,
                24,
                "params",
            ),
            (
                r#"{"jsonrpc":"2.0","id":1,"result":{}} x"#,
                37,
                "extra bytes",
            ),
        ] {
            let error = classified(line).expect_err(line);
            assert_eq!(error.offset, offset, "{line}: {error}");
            assert!(error.what.contains(needle), "{line}: {error}");
        }
    }

    #[test]
    fn the_sixty_fifth_notification_ends_the_wait() {
        let note = || Message::Notification {
            method: "notifications/message".to_string(),
        };
        let mut wait = Wait::new(1);
        for n in 1..=MAX_NOTIFICATIONS {
            assert!(wait.take(note(), b"", 0, "here").is_ok(), "{n}");
        }
        assert_eq!(MAX_NOTIFICATIONS, 64);
        let (what, _) = wait.take(note(), b"", 0, "here").unwrap_err();
        assert!(what.contains("too many notifications"), "{what}");
    }

    #[test]
    fn requests_are_one_line_with_escaped_strings() {
        let request = tools_call_request(3, "we\"ird\nname", br#"{"a":1}"#);
        assert_eq!(request.iter().filter(|b| **b == b'\n').count(), 1);
        assert_eq!(request.last(), Some(&b'\n'));
        let node = json::parse(&request[..request.len() - 1]).unwrap();
        assert_eq!(node.get("id").unwrap().value.as_i64(), Some(3));
        let params = &node.get("params").unwrap().value;
        assert_eq!(
            params.get("name").unwrap().value.as_str(),
            Some("we\"ird\nname")
        );
        assert_eq!(
            params.get("arguments").unwrap().value.bytes(&request),
            br#"{"a":1}"#
        );
        let initialize = initialize_request(1, "2025-11-25", "c\"lient", "0.1");
        assert!(json::parse(&initialize[..initialize.len() - 1]).is_ok());
        assert!(json::parse(&tools_list_request(2, Some("cur\"sor"))[..]).is_ok());
    }

    #[test]
    fn arguments_must_be_canonical_compact_objects() {
        assert!(check_arguments(br#"{"a":1,"b":[true,"x"]}"#).is_ok());
        assert!(check_arguments(b"{}").is_ok());
        for (bytes, needle) in [
            (&br#"{"b":1,"a":2}"#[..], "canonical"),
            (br#"{"a": 1}"#, "canonical"),
            (b"{\"a\":\"x\"}\n", "canonical"),
            (b"{\"a\":\"\\u0041\"}", "canonical"),
            (br#"[1]"#, "not a JSON object"),
            (br#""s""#, "not a JSON object"),
            (br#"{"a":1} {"b":2}"#, "not JSON"),
            (br#"{"a":1}"#.strip_suffix(b"}").unwrap(), "not JSON"),
        ] {
            let error = check_arguments(bytes).expect_err(&String::from_utf8_lossy(bytes));
            assert!(error.to_string().contains(needle), "{error}");
        }
        let error = check_arguments(br#"{"b":1,"a":2}"#)
            .unwrap_err()
            .to_string();
        assert!(error.contains("offset=2,"), "{error}");
        let at = format!(
            "{{\"a\":\"{}\"}}",
            "x".repeat(MAX_TOOL_ARGUMENT_BYTES - r#"{"a":""}"#.len())
        );
        assert_eq!(at.len(), MAX_TOOL_ARGUMENT_BYTES);
        assert!(check_arguments(at.as_bytes()).is_ok());
        let long = format!("{{\"a\":\"{}\"}}", "x".repeat(MAX_TOOL_ARGUMENT_BYTES));
        assert!(check_arguments(long.as_bytes())
            .expect_err("refused")
            .to_string()
            .contains("longer than the bound"));
    }
}
