//! The wire form of the OpenAI-compatible `/v1/chat/completions` call, with
//! strict hand-written JSON (the reader and writer of `om-harness-mcp`).
//!
//! Provenance: written in this repository (the model edge, 2026-12-13,
//! ONE_MIND.md §3.6 and the §11 log), against the contract
//! `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` (packet P5-03). No source
//! file is carried.
//!
//! This module is the one place in the harness where a model's bytes become a
//! typed reply (contract C23 a: strict JSON only at the edge; C20 a to C22 a:
//! native typed tool calls only, never a regex over text).
//!
//! # The request
//!
//! One JSON object: `model`, `messages`, `tools` (omitted when none are
//! offered), `temperature`, `top_p`, `max_tokens`, `seed` (when the plan sets
//! one), `lane` (when the port has one, packet SC-3: `{"class": rank}` and
//! `agent` and `workflow` when named, the member `om-server` schedules by) and
//! `"stream": false`. A system message is `role: system`; the task,
//! and every loop-owned notice, `role: user`; an assistant message carries its
//! text as `content` and its calls as `tool_calls` with the argument text
//! exactly as the endpoint produced it, and, when the message holds a
//! reasoning text (packet HAR-LIVE: only under a plan with a live policy, and
//! only for a reply that came with one), that text as `reasoning_content`
//! right after `content`, the same string the endpoint sent; a tool result
//! is `role: tool` with `tool_call_id` and `content`. A parameter is described as JSON Schema with
//! `type`, `maxLength` / `minimum` / `maximum` and `description`, `required`
//! listed and `additionalProperties: false`. A message that is not UTF-8 is
//! not written: the call fails as `Unrenderable`, never repaired.
//!
//! # The reply
//!
//! Read strictly: exactly one document, exactly one entry in `choices`;
//! `message.content` a string or null (an absent member is read as null: some
//! servers leave it out beside tool calls); `message.tool_calls`, if present
//! and not null, an array whose every element has a non-empty string `id`,
//! `type` `"function"` if given, and `function.name` and `function.arguments`
//! non-empty and string; `finish_reason` a string; `usage.prompt_tokens` and
//! `usage.completion_tokens` integers that fit `u32`. A reply with no `usage`
//! is refused (C59: the loop never estimates a token count), and so is a
//! `finish_reason` of `tool_calls` with no call in the message. Members the
//! reader does not know (`system_fingerprint`, ...) are ignored.
//!
//! `message.reasoning_content` has two readers. [`parse_reply`] ignores it,
//! as every plan of version 1 to 10 has it. [`parse_reply_reasoned`] (packet
//! HAR-LIVE, a plan with a live policy) reads it: absent or null is no
//! reasoning; a string, the empty one included, is the reply's reasoning
//! text, kept as the string's own bytes; any other kind, or a string longer
//! than `MAX_REASONING_BYTES`, is `Malformed`, naming the kind or the
//! length. Some providers refuse a later request whose assistant message
//! does not carry the text back, so the loop sends it back.
//!
//! A call's `arguments` text is parsed as one strict JSON object by the same
//! reader. If it is not, the call is kept with its fault (`NotJson`,
//! `NotObject`, `DuplicateName`) and the raw text, and the loop refuses it by
//! name. Integers that fit `i64` are integers; every other number, array and
//! object is carried as a kind only. The canonical compact JSON of the object
//! is what a tool server is later sent.
//!
//! # Status codes
//!
//! `429` is `RateLimited`; `408` `TimedOut`; `5xx` `ServerError`; `401` and
//! `403` `Auth`; `404`, `405`, `415`, `422` and `3xx` (redirects are not
//! followed) `Unsupported`; a `4xx` whose JSON body has `error.code` equal to
//! `context_length_exceeded` is `ContextLength`; any other `4xx`
//! `BadRequest`. A `2xx` whose `content-type` is not `application/json`, whose
//! body is not strict JSON, or that breaks a rule above is `Malformed`.
//!
//! # Stated limits
//!
//! - Only OpenAI's typed `error.code` marks a context-length refusal. A server
//!   that says so only in the message text (vLLM does) comes back as
//!   `BadRequest`; the loop's own window check is the guard for that.
//! - The duplicate-member case is told from other JSON faults by the reader's
//!   fixed diagnostic for it ([`DUPLICATE_MEMBER`]); a test pins the wording.
//! - Written against the documented shape of the API and the protocol peer of
//!   this crate. The one real endpoint it has met is `om-server`.

use om_harness::ModelError;
use om_harness_mcp::json::{self, Node, Value};
use om_ir::harness_loop::{
    ArgFault, ArgValue, CallArgs, CallRef, Message, ModelFailureKind, ModelReply, ModelRequest,
    NativeCall, OtherKind, ParamType, StopReason, ToolOffer, Usage, MAX_REASONING_BYTES,
};
use om_ir::lane::Lane;

/// What the strict reader says of a repeated member name.
pub const DUPLICATE_MEMBER: &str = "a member name appears twice";

fn unrenderable(what: &str, detail: impl std::fmt::Display) -> ModelError {
    ModelError::new(ModelFailureKind::Unrenderable, format!("{what} ({detail})"))
}

fn malformed(what: &str, detail: impl std::fmt::Display) -> ModelError {
    ModelError::new(ModelFailureKind::Malformed, format!("{what} ({detail})"))
}

fn utf8<'a>(
    bytes: &'a [u8],
    what: &str,
    at: impl std::fmt::Display,
) -> Result<&'a str, ModelError> {
    std::str::from_utf8(bytes).map_err(|e| {
        unrenderable(
            &format!("{what} is not UTF-8"),
            format!("at={at}, valid_up_to={}", e.valid_up_to()),
        )
    })
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    json::write_string(out, s);
}

fn put_role(out: &mut Vec<u8>, role: &str) {
    put_key(out, "role");
    put_str(out, role);
    out.push(b',');
}

fn put_key(out: &mut Vec<u8>, key: &str) {
    json::write_string(out, key);
    out.push(b':');
}

/// Thousandths as a decimal number with the shortest exact form: 200 is
/// `0.2`, 1000 is `1.0`, 950 is `0.95`.
pub fn milli(n: u16) -> String {
    let whole = n / 1000;
    let frac = n % 1000;
    if frac == 0 {
        return format!("{whole}.0");
    }
    let mut digits = format!("{frac:03}");
    while digits.ends_with('0') {
        digits.pop();
    }
    format!("{whole}.{digits}")
}

fn put_param_schema(out: &mut Vec<u8>, offer: &ToolOffer, at: usize) -> Result<(), ModelError> {
    out.extend_from_slice(b"{\"type\":\"object\",\"properties\":{");
    for (i, p) in offer.params.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        let name = utf8(&p.name, "a parameter name", format!("tool={at}"))?;
        let description = utf8(
            &p.description,
            "a parameter description",
            format!("tool={at}"),
        )?;
        put_key(out, name);
        out.push(b'{');
        match p.ty {
            ParamType::Str { max_bytes } => out.extend_from_slice(
                format!("\"type\":\"string\",\"maxLength\":{max_bytes},").as_bytes(),
            ),
            ParamType::Int { lo, hi } => out.extend_from_slice(
                format!("\"type\":\"integer\",\"minimum\":{lo},\"maximum\":{hi},").as_bytes(),
            ),
            ParamType::Bool => out.extend_from_slice(b"\"type\":\"boolean\","),
        }
        put_key(out, "description");
        put_str(out, description);
        out.push(b'}');
    }
    out.extend_from_slice(b"},\"required\":[");
    let mut first = true;
    for p in offer.params.iter().filter(|p| p.required) {
        if !first {
            out.push(b',');
        }
        first = false;
        put_str(
            out,
            utf8(&p.name, "a parameter name", format!("tool={at}"))?,
        );
    }
    out.extend_from_slice(b"],\"additionalProperties\":false}");
    Ok(())
}

/// The request body for `model` and `request`, with the `lane` member when
/// `lane` is given.
pub fn render_request(
    model: &str,
    request: &ModelRequest,
    lane: Option<&Lane>,
) -> Result<Vec<u8>, ModelError> {
    let mut out = Vec::with_capacity(1024);
    out.push(b'{');
    put_key(&mut out, "model");
    put_str(&mut out, model);
    out.push(b',');
    put_key(&mut out, "messages");
    out.push(b'[');
    for (i, m) in request.messages.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.push(b'{');
        match m {
            Message::System(t) => {
                put_role(&mut out, "system");
                put_key(&mut out, "content");
                put_str(
                    &mut out,
                    utf8(t, "a system message", format!("message={i}"))?,
                );
            }
            Message::User(t) => {
                put_role(&mut out, "user");
                put_key(&mut out, "content");
                put_str(&mut out, utf8(t, "a user message", format!("message={i}"))?);
            }
            Message::Notice { text, .. } => {
                put_role(&mut out, "user");
                put_key(&mut out, "content");
                put_str(&mut out, utf8(text, "a notice", format!("message={i}"))?);
            }
            Message::Assistant {
                text,
                calls,
                reasoning,
            } => {
                put_role(&mut out, "assistant");
                put_key(&mut out, "content");
                put_str(
                    &mut out,
                    utf8(text, "an assistant message", format!("message={i}"))?,
                );
                if let Some(reasoning) = reasoning {
                    out.push(b',');
                    put_key(&mut out, "reasoning_content");
                    put_str(
                        &mut out,
                        utf8(
                            reasoning,
                            "an assistant message's reasoning",
                            format!("message={i}"),
                        )?,
                    );
                }
                if !calls.is_empty() {
                    out.push(b',');
                    put_key(&mut out, "tool_calls");
                    out.push(b'[');
                    for (k, c) in calls.iter().enumerate() {
                        if k > 0 {
                            out.push(b',');
                        }
                        let at = format!("message={i}, call={k}");
                        out.push(b'{');
                        put_key(&mut out, "id");
                        put_str(&mut out, utf8(&c.id, "a call id", &at)?);
                        out.push(b',');
                        put_key(&mut out, "type");
                        put_str(&mut out, "function");
                        out.push(b',');
                        put_key(&mut out, "function");
                        out.push(b'{');
                        put_key(&mut out, "name");
                        put_str(&mut out, utf8(&c.name, "a call name", &at)?);
                        out.push(b',');
                        put_key(&mut out, "arguments");
                        put_str(&mut out, utf8(&c.raw_arguments, "call arguments", &at)?);
                        out.extend_from_slice(b"}}");
                    }
                    out.push(b']');
                }
            }
            Message::ToolResult { call_id, text } => {
                put_role(&mut out, "tool");
                put_key(&mut out, "tool_call_id");
                put_str(
                    &mut out,
                    utf8(call_id, "a tool call id", format!("message={i}"))?,
                );
                out.push(b',');
                put_key(&mut out, "content");
                put_str(
                    &mut out,
                    utf8(text, "a tool result", format!("message={i}"))?,
                );
            }
        }
        out.push(b'}');
    }
    out.push(b']');
    if !request.tools.is_empty() {
        out.push(b',');
        put_key(&mut out, "tools");
        out.push(b'[');
        for (i, offer) in request.tools.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            out.extend_from_slice(b"{\"type\":\"function\",\"function\":{");
            put_key(&mut out, "name");
            put_str(
                &mut out,
                utf8(&offer.name, "a tool name", format!("tool={i}"))?,
            );
            out.push(b',');
            put_key(&mut out, "description");
            put_str(
                &mut out,
                utf8(
                    &offer.description,
                    "a tool description",
                    format!("tool={i}"),
                )?,
            );
            out.push(b',');
            put_key(&mut out, "parameters");
            put_param_schema(&mut out, offer, i)?;
            out.extend_from_slice(b"}}");
        }
        out.push(b']');
    }
    let s = &request.sampling;
    out.extend_from_slice(
        format!(
            ",\"temperature\":{},\"top_p\":{},\"max_tokens\":{}",
            milli(s.temperature_milli),
            milli(s.top_p_milli),
            s.max_output_tokens
        )
        .as_bytes(),
    );
    if let Some(seed) = s.seed {
        out.extend_from_slice(format!(",\"seed\":{seed}").as_bytes());
    }
    if let Some(lane) = lane {
        out.extend_from_slice(format!(",\"lane\":{{\"class\":{}", lane.class.rank()).as_bytes());
        if let Some(agent) = lane.agent {
            out.extend_from_slice(format!(",\"agent\":{agent}").as_bytes());
        }
        if let Some(workflow) = lane.workflow {
            out.extend_from_slice(format!(",\"workflow\":{workflow}").as_bytes());
        }
        out.push(b'}');
    }
    out.extend_from_slice(b",\"stream\":false}");
    Ok(out)
}

fn field<'a>(node: &'a Node, key: &str, at: &str) -> Result<&'a Node, ModelError> {
    node.get(key).map(|m| &m.value).ok_or_else(|| {
        malformed(
            "a required member is missing",
            format!("at={at}, member={key}"),
        )
    })
}

/// Reads the arguments text of one call (see the module docs).
pub fn parse_arguments(text: &[u8]) -> CallArgs {
    let node = match json::parse(text) {
        Ok(node) => node,
        Err(e) if e.what == DUPLICATE_MEMBER => {
            return CallArgs::Malformed(ArgFault::DuplicateName)
        }
        Err(_) => return CallArgs::Malformed(ArgFault::NotJson),
    };
    let Value::Object(members) = &node.value else {
        return CallArgs::Malformed(ArgFault::NotObject);
    };
    let mut values: Vec<(Vec<u8>, ArgValue)> = members
        .iter()
        .map(|m| {
            let value = match &m.value.value {
                Value::Str(s) => ArgValue::Str(s.as_bytes().to_vec()),
                Value::Number { int: Some(n) } => ArgValue::Int(*n),
                Value::Number { int: None } => ArgValue::Other(OtherKind::Number),
                Value::Bool(b) => ArgValue::Bool(*b),
                Value::Null => ArgValue::Null,
                Value::Array(_) => ArgValue::Other(OtherKind::Array),
                Value::Object(_) => ArgValue::Other(OtherKind::Object),
            };
            (m.key.as_bytes().to_vec(), value)
        })
        .collect();
    values.sort_by(|a, b| a.0.cmp(&b.0));
    let mut forward = Vec::with_capacity(text.len());
    json::canonical(&node, text, &mut forward);
    CallArgs::Parsed { values, forward }
}

fn read_call(node: &Node, at: &str) -> Result<NativeCall, ModelError> {
    if !node.is_object() {
        return Err(malformed(
            "a tool call is not an object",
            format!("at={at}, kind={}", node.kind()),
        ));
    }
    let id = field(node, "id", at)?;
    let Some(id) = id.as_str().filter(|s| !s.is_empty()) else {
        return Err(malformed(
            "a tool call id is not a non-empty string",
            format!("at={at}.id, kind={}", id.kind()),
        ));
    };
    if let Some(kind) = node.get("type") {
        if kind.value.as_str() != Some("function") {
            return Err(malformed(
                "a tool call is not of type function",
                format!("at={at}.type, kind={}", kind.value.kind()),
            ));
        }
    }
    let function = field(node, "function", at)?;
    if !function.is_object() {
        return Err(malformed(
            "a tool call's function is not an object",
            format!("at={at}.function, kind={}", function.kind()),
        ));
    }
    let name = field(function, "name", &format!("{at}.function"))?;
    let Some(name) = name.as_str().filter(|s| !s.is_empty()) else {
        return Err(malformed(
            "a tool call name is not a non-empty string",
            format!("at={at}.function.name, kind={}", name.kind()),
        ));
    };
    let arguments = field(function, "arguments", &format!("{at}.function"))?;
    let Some(arguments) = arguments.as_str() else {
        return Err(malformed(
            "tool call arguments are not a string",
            format!("at={at}.function.arguments, kind={}", arguments.kind()),
        ));
    };
    Ok(NativeCall {
        call: CallRef {
            id: id.as_bytes().to_vec(),
            name: name.as_bytes().to_vec(),
            raw_arguments: arguments.as_bytes().to_vec(),
        },
        args: parse_arguments(arguments.as_bytes()),
    })
}

fn count(node: &Node, key: &str, at: &str) -> Result<u32, ModelError> {
    let member = node.get(key).ok_or_else(|| {
        malformed(
            "the reply reports no token count, and the loop never estimates one",
            format!("at={at}, member={key}"),
        )
    })?;
    member
        .value
        .as_i64()
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| {
            malformed(
                "a token count is not an integer that fits u32",
                format!("at={at}.{key}, kind={}", member.value.kind()),
            )
        })
}

/// Reads a `2xx` body as one reply. `message.reasoning_content` is ignored.
pub fn parse_reply(body: &[u8]) -> Result<ModelReply, ModelError> {
    read_reply(body, false)
}

/// Reads a `2xx` body as one reply, and `message.reasoning_content` as its
/// reasoning text (packet HAR-LIVE; the module docs state the rule).
pub fn parse_reply_reasoned(body: &[u8]) -> Result<ModelReply, ModelError> {
    read_reply(body, true)
}

/// The reasoning text of a reply's message, read strictly.
fn read_reasoning(message: &Node) -> Result<Option<Vec<u8>>, ModelError> {
    let Some(member) = message.get("reasoning_content") else {
        return Ok(None);
    };
    let node = &member.value;
    if matches!(node.value, Value::Null) {
        return Ok(None);
    }
    let Some(text) = node.as_str() else {
        return Err(malformed(
            "message reasoning_content is neither a string nor null",
            format!(
                "at=choices[0].message.reasoning_content, kind={}",
                node.kind()
            ),
        ));
    };
    if text.len() > MAX_REASONING_BYTES {
        return Err(malformed(
            "message reasoning_content is longer than the limit",
            format!(
                "at=choices[0].message.reasoning_content, len={}, max={MAX_REASONING_BYTES}",
                text.len()
            ),
        ));
    }
    Ok(Some(text.as_bytes().to_vec()))
}

fn read_reply(body: &[u8], reasoned: bool) -> Result<ModelReply, ModelError> {
    let root = json::parse(body).map_err(|e| {
        malformed(
            "the reply is not strict JSON",
            format!("{}, seen={}", e, json::excerpt(body, e.offset)),
        )
    })?;
    if !root.is_object() {
        return Err(malformed(
            "the reply is not a JSON object",
            format!("kind={}", root.kind()),
        ));
    }
    let choices = field(&root, "choices", "$")?;
    let Some(choices) = choices.as_array() else {
        return Err(malformed(
            "choices is not an array",
            format!("kind={}", choices.kind()),
        ));
    };
    if choices.len() != 1 {
        return Err(malformed(
            "the reply does not hold exactly one choice",
            format!("choices={}", choices.len()),
        ));
    }
    let choice = &choices[0];
    if !choice.is_object() {
        return Err(malformed(
            "a choice is not an object",
            format!("kind={}", choice.kind()),
        ));
    }
    let message = field(choice, "message", "choices[0]")?;
    if !message.is_object() {
        return Err(malformed(
            "a message is not an object",
            format!("kind={}", message.kind()),
        ));
    }
    let text = match message.get("content").map(|m| &m.value) {
        None => Vec::new(),
        Some(n) if matches!(n.value, Value::Null) => Vec::new(),
        Some(n) => match n.as_str() {
            Some(s) => s.as_bytes().to_vec(),
            None => {
                return Err(malformed(
                    "message content is neither a string nor null",
                    format!("at=choices[0].message.content, kind={}", n.kind()),
                ))
            }
        },
    };
    let reasoning = if reasoned {
        read_reasoning(message)?
    } else {
        None
    };
    let mut calls = Vec::new();
    if let Some(member) = message.get("tool_calls") {
        match &member.value.value {
            Value::Null => {}
            Value::Array(items) => {
                for (i, item) in items.iter().enumerate() {
                    calls.push(read_call(
                        item,
                        &format!("choices[0].message.tool_calls[{i}]"),
                    )?);
                }
            }
            _ => {
                return Err(malformed(
                    "tool_calls is not an array",
                    format!("kind={}", member.value.kind()),
                ))
            }
        }
    }
    let finish = field(choice, "finish_reason", "choices[0]")?;
    let Some(finish) = finish.as_str() else {
        return Err(malformed(
            "finish_reason is not a string",
            format!("at=choices[0].finish_reason, kind={}", finish.kind()),
        ));
    };
    let stop = match finish {
        "stop" => StopReason::Stop,
        "tool_calls" => StopReason::ToolCalls,
        "length" => StopReason::Length,
        "content_filter" => StopReason::Filtered,
        _ => StopReason::Other,
    };
    if stop == StopReason::ToolCalls && calls.is_empty() {
        return Err(malformed(
            "finish_reason says tool_calls but the message holds none",
            "at=choices[0]",
        ));
    }
    let Some(usage) = root.get("usage").map(|m| &m.value) else {
        return Err(malformed(
            "the reply reports no usage, and the loop never estimates a token count",
            "at=$, member=usage",
        ));
    };
    if !usage.is_object() {
        return Err(malformed(
            "usage is not an object",
            format!("kind={}", usage.kind()),
        ));
    }
    let usage = Usage {
        prompt_tokens: count(usage, "prompt_tokens", "usage")?,
        completion_tokens: count(usage, "completion_tokens", "usage")?,
    };
    Ok(ModelReply {
        text,
        calls,
        stop,
        truncated: stop == StopReason::Length,
        usage,
        raw: body.to_vec(),
        reasoning,
    })
}

/// The failure an HTTP status that is not a `2xx` stands for, with the text
/// for the report.
pub fn status_failure(status: u16, body: &[u8]) -> ModelError {
    let excerpt = json::excerpt(body, 0);
    let detail = format!("status={status}, body={excerpt}");
    let kind = match status {
        429 => ModelFailureKind::RateLimited,
        408 => ModelFailureKind::TimedOut,
        500..=599 => ModelFailureKind::ServerError,
        401 | 403 => ModelFailureKind::Auth,
        404 | 405 | 415 | 422 | 300..=399 => ModelFailureKind::Unsupported,
        400..=499 => {
            if typed_context_length(body) {
                ModelFailureKind::ContextLength
            } else {
                ModelFailureKind::BadRequest
            }
        }
        _ => ModelFailureKind::Malformed,
    };
    ModelError::new(kind, detail)
}

fn typed_context_length(body: &[u8]) -> bool {
    let Ok(root) = json::parse(body) else {
        return false;
    };
    root.get("error")
        .and_then(|e| e.value.get("code"))
        .and_then(|c| c.value.as_str())
        == Some("context_length_exceeded")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thousandths_are_written_as_exact_decimals() {
        for (n, text) in [
            (0, "0.0"),
            (1, "0.001"),
            (200, "0.2"),
            (950, "0.95"),
            (999, "0.999"),
            (1000, "1.0"),
            (1500, "1.5"),
            (2000, "2.0"),
        ] {
            assert_eq!(milli(n), text);
        }
    }

    #[test]
    fn the_reader_marks_a_repeated_name_with_its_fixed_diagnostic() {
        let e = json::parse(br#"{"a":1,"a":2}"#).unwrap_err();
        assert_eq!(e.what, DUPLICATE_MEMBER);
        assert_eq!(
            parse_arguments(br#"{"a":1,"a":2}"#),
            CallArgs::Malformed(ArgFault::DuplicateName)
        );
    }
}
