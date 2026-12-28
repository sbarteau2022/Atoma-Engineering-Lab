//! The wire form of the OpenAI-compatible `/v1/chat/completions` call, with
//! strict hand-written JSON (the reader and writer of the crate `om-json`).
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
//! `"stream": false`, or, for a streamed call (packet TAP), `"stream": true`
//! and `"stream_options": {"include_usage": true}`. A system message is
//! `role: system`; the task,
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
//! The typed parameters of packet HAR-OFFER are written as the schema the
//! loop checks: a number as `"type":"number"` with `minimum` / `maximum`
//! as their decimal texts when set; an enum as its type and `enum` in the
//! declared order; an array as `"type":"array"`, `items` (the item's type,
//! and its description when it has one), `minItems` and `maxItems`; a typed
//! object as `"type":"object"` with its `properties`, `required` and
//! `additionalProperties: false`; an unchecked object as `"type":"object"`
//! alone. A member's `format` and `default` (as JSON: strings escaped,
//! numbers as their texts, members in canonical order) come after its type
//! fields and before its description. The three scalar types are written
//! byte for byte as before. That JSON Schema reads this schema as the loop
//! checks it is tested on a table of values; where the loop is stricter
//! (`maxLength` in bytes, `integer` refusing `1.0`, an unchecked object's
//! depth and size bounds) the module docs of `om_harness_mcp::offer` say
//! so.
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
//! `message.reasoning_content` is ignored for a plan of version 1 to 10.
//! With [`Reading::reasoned`] (packet HAR-LIVE, a plan with a live policy)
//! absent or null is no reasoning; a string, the empty one included, is the
//! reply's reasoning text, kept as the string's own bytes; any other kind, or
//! a string longer than `MAX_REASONING_BYTES`, is `Malformed`, naming the
//! kind or the length. Some providers refuse a later request whose assistant message
//! does not carry the text back, so the loop sends it back.
//!
//! A call's `arguments` text is parsed as one strict JSON object by the same
//! reader. If it is not, the call is kept with its fault (`NotJson`,
//! `NotObject`, `DuplicateName`) and the raw text, and the loop refuses it by
//! name. Integers that fit `i64` are integers; every other number, array and
//! object is carried as a kind only, except in a reply to a request that
//! offers a typed parameter ([`Reading::typed`], packet HAR-OFFER), where
//! every value is read as itself: a number that is not an `i64` as its text
//! exactly as written, a list, an object with its members sorted. The
//! canonical compact JSON of the object is what a tool server is later sent,
//! the same bytes either way.
//!
//! A call that `om-server` could not read out of the model's text is no word
//! of the reply either: [`Reading::left_form`] (packet KIT-3).
//!
//! # Status codes
//!
//! `429` is `RateLimited`; `408` `TimedOut`; `5xx` `ServerError`, but
//! `Unsupported` when its `error.code` is `upstream_not_passed` (`om-server
//! relay` read an answer it does not pass on, and would read it again); `401` and
//! `403` `Auth`; `404`, `405`, `415`, `422` and `3xx` (redirects are not
//! followed) `Unsupported`; a `4xx` whose JSON body has `error.code` equal to
//! `context_length_exceeded` is `ContextLength`; any other `4xx`
//! `BadRequest`. A `2xx` whose `content-type` is not `application/json` (or,
//! for a streamed call, `text/event-stream`, which [`crate::stream`] puts
//! together), whose body is not strict JSON, or that breaks a rule above is
//! `Malformed`.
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

use om_harness::ir::harness_loop::{
    ArgFault, ArgValue, CallArgs, CallRef, Message, ModelFailureKind, ModelReply, ModelRequest,
    NativeCall, OtherKind, ParamDecl, ParamType, StopReason, ToolOffer, Usage,
    MAX_CALL_ARGUMENT_BYTES, MAX_CALL_ID_BYTES, MAX_REASONING_BYTES,
};
use om_harness::ModelError;
use om_harness_mcp::arg_value;
use om_ir::lane::Lane;
use om_json::{self as json, Node, Value};

/// What the strict reader says of a repeated member name.
pub const DUPLICATE_MEMBER: &str = "a member name appears twice";

fn unrenderable(what: &str, detail: impl std::fmt::Display) -> ModelError {
    ModelError::new(ModelFailureKind::Unrenderable, format!("{what} ({detail})"))
}

pub(crate) fn malformed(what: &str, detail: impl std::fmt::Display) -> ModelError {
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
    put_object_schema(out, &offer.params, at)
}

/// `{"type":"object","properties":{...},"required":[...],"additionalProperties":false}`
/// for `params`: the document of a tool, or a typed object member.
fn put_object_schema(out: &mut Vec<u8>, params: &[ParamDecl], at: usize) -> Result<(), ModelError> {
    out.extend_from_slice(b"{\"type\":\"object\",\"properties\":{");
    put_members(out, params, at)?;
    out.extend_from_slice(b"}");
    Ok(())
}

/// The fields after `{"type":"object","properties":{` of an object schema.
fn put_members(out: &mut Vec<u8>, params: &[ParamDecl], at: usize) -> Result<(), ModelError> {
    for (i, p) in params.iter().enumerate() {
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
        put_type_fields(out, &p.ty, at)?;
        out.push(b',');
        if let Some(format) = &p.format {
            put_key(out, "format");
            put_str(
                out,
                utf8(format, "a parameter format", format!("tool={at}"))?,
            );
            out.push(b',');
        }
        if let Some(default) = &p.default {
            put_key(out, "default");
            put_value_json(out, default, at)?;
            out.push(b',');
        }
        put_key(out, "description");
        put_str(out, description);
        out.push(b'}');
    }
    out.extend_from_slice(b"},\"required\":[");
    let mut first = true;
    for p in params.iter().filter(|p| p.required) {
        if !first {
            out.push(b',');
        }
        first = false;
        put_str(
            out,
            utf8(&p.name, "a parameter name", format!("tool={at}"))?,
        );
    }
    out.extend_from_slice(b"],\"additionalProperties\":false");
    Ok(())
}

/// The JSON Schema fields that state `ty`, with no trailing comma. The
/// three scalars are written as every plan of version 1 to 12 has them.
fn put_type_fields(out: &mut Vec<u8>, ty: &ParamType, at: usize) -> Result<(), ModelError> {
    match ty {
        ParamType::Str { max_bytes } => out
            .extend_from_slice(format!("\"type\":\"string\",\"maxLength\":{max_bytes}").as_bytes()),
        ParamType::Int { lo, hi } => out.extend_from_slice(
            format!("\"type\":\"integer\",\"minimum\":{lo},\"maximum\":{hi}").as_bytes(),
        ),
        ParamType::Bool => out.extend_from_slice(b"\"type\":\"boolean\""),
        ParamType::Number { min, max } => {
            out.extend_from_slice(b"\"type\":\"number\"");
            for (key, bound) in [("minimum", min), ("maximum", max)] {
                if let Some(text) = bound {
                    out.push(b',');
                    put_key(out, key);
                    // A JSON number text, checked when the plan was made.
                    out.extend_from_slice(text);
                }
            }
        }
        ParamType::StrEnum { values } => {
            out.extend_from_slice(b"\"type\":\"string\",\"enum\":[");
            for (i, v) in values.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                put_str(out, utf8(v, "an enum value", format!("tool={at}"))?);
            }
            out.push(b']');
        }
        ParamType::IntEnum { values } => {
            out.extend_from_slice(b"\"type\":\"integer\",\"enum\":[");
            for (i, v) in values.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                out.extend_from_slice(v.to_string().as_bytes());
            }
            out.push(b']');
        }
        ParamType::Array {
            items,
            items_description,
            min_items,
            max_items,
        } => {
            out.extend_from_slice(b"\"type\":\"array\",\"items\":{");
            put_type_fields(out, items, at)?;
            if !items_description.is_empty() {
                out.push(b',');
                put_key(out, "description");
                put_str(
                    out,
                    utf8(
                        items_description,
                        "an item description",
                        format!("tool={at}"),
                    )?,
                );
            }
            out.extend_from_slice(
                format!("}},\"minItems\":{min_items},\"maxItems\":{max_items}").as_bytes(),
            );
        }
        ParamType::Object { props } => {
            out.extend_from_slice(b"\"type\":\"object\",\"properties\":{");
            put_members(out, props, at)?;
        }
        ParamType::UncheckedObject => out.extend_from_slice(b"\"type\":\"object\""),
    }
    Ok(())
}

/// Validate and encode an application argument object for a tool protocol edge.
pub fn render_argument(value: &ArgValue) -> Result<String, ModelError> {
    om_harness::ir::tool_args::check_value(&ParamType::UncheckedObject, value, b"arguments")
        .map_err(|why| unrenderable("invalid application arguments", format!("{why:?}")))?;
    let mut out = Vec::new();
    put_value_json(&mut out, value, 0)?;
    String::from_utf8(out).map_err(|_| unrenderable("invalid argument encoding", String::new()))
}

/// A default as JSON: a string escaped by the writer, numbers as their
/// text, lists and maps in their (canonical) order.
fn put_value_json(out: &mut Vec<u8>, value: &ArgValue, at: usize) -> Result<(), ModelError> {
    match value {
        ArgValue::Str(s) => put_str(out, utf8(s, "a default string", format!("tool={at}"))?),
        ArgValue::Int(n) => out.extend_from_slice(n.to_string().as_bytes()),
        ArgValue::Bool(b) => out.extend_from_slice(if *b { b"true" } else { b"false" }),
        ArgValue::Null => out.extend_from_slice(b"null"),
        ArgValue::Num(text) => out.extend_from_slice(text),
        ArgValue::List(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                put_value_json(out, item, at)?;
            }
            out.push(b']');
        }
        ArgValue::Map(members) => {
            out.push(b'{');
            for (i, (name, item)) in members.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                put_key(
                    out,
                    utf8(name, "a default member name", format!("tool={at}"))?,
                );
                put_value_json(out, item, at)?;
            }
            out.push(b'}');
        }
        ArgValue::Other(kind) => {
            return Err(unrenderable(
                "a default holds a value known only by its kind",
                format!("tool={at}, kind={kind:?}"),
            ))
        }
    }
    Ok(())
}

/// The `tools` array of a request that offers `tools`: one `function` entry
/// each, with its parameters as JSON Schema. The one writer of an offer, for
/// this edge and for `om-ple`'s streaming one.
pub fn render_tools(out: &mut Vec<u8>, tools: &[ToolOffer]) -> Result<(), ModelError> {
    out.push(b'[');
    for (i, offer) in tools.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.extend_from_slice(b"{\"type\":\"function\",\"function\":{");
        put_key(out, "name");
        put_str(out, utf8(&offer.name, "a tool name", format!("tool={i}"))?);
        out.push(b',');
        put_key(out, "description");
        put_str(
            out,
            utf8(
                &offer.description,
                "a tool description",
                format!("tool={i}"),
            )?,
        );
        out.push(b',');
        put_key(out, "parameters");
        put_param_schema(out, offer, i)?;
        out.extend_from_slice(b"}}");
    }
    out.push(b']');
    Ok(())
}

/// How a request asks for its reply.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Asked {
    /// In one body.
    #[default]
    Whole,
    /// Piece by piece, with the counts at the end ([`crate::stream`]).
    Streamed,
}

/// The request body for `model` and `request`, with the `lane` member when
/// `lane` is given.
pub fn render_request(
    model: &str,
    request: &ModelRequest,
    lane: Option<&Lane>,
    reply: Asked,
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
        render_tools(&mut out, &request.tools)?;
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
    out.extend_from_slice(match reply {
        Asked::Whole => b",\"stream\":false}".as_slice(),
        Asked::Streamed => {
            b",\"stream\":true,\"stream_options\":{\"include_usage\":true}}".as_slice()
        }
    });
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

/// True when `request` offers a tool with a typed parameter (packet
/// HAR-OFFER): its reply is read with [`parse_arguments_typed`].
pub fn offers_typed(request: &ModelRequest) -> bool {
    request
        .tools
        .iter()
        .any(|t| t.params.iter().any(ParamDecl::is_typed))
}

/// Reads the arguments text of one call as a request that offers a typed
/// parameter needs it (packet HAR-OFFER): every value as a value
/// ([`om_harness_mcp::arg_value`]), a number that is not an `i64` as its
/// text, a list and an object as themselves. The forward bytes are the same
/// canonical form [`parse_arguments`] makes.
pub fn parse_arguments_typed(text: &[u8]) -> CallArgs {
    read_arguments(text, true)
}

/// Reads the arguments text of one call (see the module docs).
pub fn parse_arguments(text: &[u8]) -> CallArgs {
    read_arguments(text, false)
}

fn read_arguments(text: &[u8], typed: bool) -> CallArgs {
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
            if typed {
                return (m.key.as_bytes().to_vec(), arg_value(&m.value, text));
            }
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

fn read_call(node: &Node, at: &str, typed: bool) -> Result<NativeCall, ModelError> {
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
        args: read_arguments(arguments.as_bytes(), typed),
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

/// How a reply is read; each member is what the run's plan asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reading {
    /// `message.reasoning_content` is the reply's reasoning text (packet
    /// HAR-LIVE, a plan with a live policy); if not, it is ignored.
    pub reasoned: bool,
    /// The request offers a typed parameter (packet HAR-OFFER): each call's
    /// arguments are read by [`parse_arguments_typed`].
    pub typed: bool,
    /// The plan's calls are typed (packet KIT-3). `om-server` reads calls out
    /// of the model's text; of a text that opened one and left the form it
    /// says so in `om.tool_calls`. From where the first call opens, that text
    /// is then one call that could not be read ([`ArgFault::NotInForm`]) and
    /// not words of the reply. An older plan keeps every call it is given in
    /// its history, and no history can carry this one, so there the text
    /// stays whole.
    pub left_form: bool,
}

/// The place where the call that left its form opens in the reply's text,
/// and the call; none when the server gives no account of one. Its name is
/// the mark it opened with when the server read none, or one no call can
/// have. Of its text it has what a call's arguments can hold. So the reply
/// has an encoding, and the run goes on.
fn read_left_form(root: &Node, text: &[u8]) -> Result<Option<(usize, NativeCall)>, ModelError> {
    const AT: &str = "om.tool_calls";
    let account = root.get("om").and_then(|om| om.value.get("tool_calls"));
    let Some(account) = account.map(|m| &m.value) else {
        return Ok(None);
    };
    let Some(refused) = account.get("refused") else {
        return Ok(None);
    };
    let odd = |member: &str, node: &Node| {
        malformed(
            "the account of a call that could not be read is not one",
            format!("at={AT}.{member}, kind={}", node.kind()),
        )
    };
    let left = |opens: usize, id: &[u8], name: &[u8]| {
        let mut end = text.len().min(opens + MAX_CALL_ARGUMENT_BYTES);
        while std::str::from_utf8(&text[opens..end]).is_err() {
            end -= 1;
        }
        let call = CallRef {
            id: id.to_vec(),
            name: name.to_vec(),
            raw_arguments: text[opens..end].to_vec(),
        };
        let args = CallArgs::Malformed(ArgFault::NotInForm);
        Ok(Some((opens, NativeCall { call, args })))
    };
    if refused.value.as_str().is_none() {
        return Err(odd("refused", &refused.value));
    }
    // An `om-server` built before 2026-12-24 gives the reason alone, and took
    // the first mark for the opening.
    if ["at", "id", "name"]
        .iter()
        .all(|m| account.get(m).is_none())
    {
        let mut places = text.windows(CALL_MARK.len());
        let opens = places.position(|w| w == CALL_MARK).ok_or_else(|| {
            malformed(
                "the server refused a call, and the text opens none",
                format!("at={AT}"),
            )
        })?;
        return left(opens, CALL_MARK, CALL_MARK);
    }
    let at = field(account, "at", AT)?;
    let mark = |n: usize| {
        let from = text.get(n..)?;
        let mut marks = [CALL_MARK].into_iter().chain(LEFT_OPEN);
        Some((n, marks.find(|m| from.starts_with(m))?))
    };
    let (opens, mark) = at
        .as_i64()
        .and_then(|n| usize::try_from(n).ok())
        .and_then(mark)
        .ok_or_else(|| odd("at", at))?;
    let id = field(account, "id", AT)?;
    let Some(id_text) = id.as_str().filter(|s| !s.is_empty()) else {
        return Err(odd("id", id));
    };
    let name = field(account, "name", AT)?;
    let name = match (&name.value, name.as_str()) {
        (Value::Null, _) => mark,
        (_, Some(s)) if s.len() > MAX_CALL_ID_BYTES => mark,
        (_, Some(s)) if !s.is_empty() => s.as_bytes(),
        _ => return Err(odd("name", name)),
    };
    left(opens, id_text.as_bytes(), name)
}

/// What a call opens with in the text `om-server` reads.
const CALL_MARK: &[u8] = b"<tool_call>";
/// What it opens with when the model left that mark out.
const LEFT_OPEN: [&[u8]; 3] = [b"<function=", b"<parameter=", b"</tool_call>"];

/// Reads a `2xx` body as one reply (see the module docs).
pub fn parse_reply(body: &[u8], how: Reading) -> Result<ModelReply, ModelError> {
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
    let mut text = match message.get("content").map(|m| &m.value) {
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
    let reasoning = if how.reasoned {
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
                        how.typed,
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
    if let Some((opens, call)) = match how.left_form {
        true => read_left_form(&root, &text)?,
        false => None,
    } {
        if !calls.is_empty() {
            return Err(malformed(
                "the server gives calls beside one it refused",
                format!("at=om.tool_calls, calls={}", calls.len()),
            ));
        }
        text.truncate(opens);
        calls.push(call);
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
        500..=599 if error_code_is(body, "upstream_not_passed") => ModelFailureKind::Unsupported,
        500..=599 => ModelFailureKind::ServerError,
        401 | 403 => ModelFailureKind::Auth,
        404 | 405 | 415 | 422 | 300..=399 => ModelFailureKind::Unsupported,
        400..=499 => {
            if error_code_is(body, "context_length_exceeded") {
                ModelFailureKind::ContextLength
            } else {
                ModelFailureKind::BadRequest
            }
        }
        _ => ModelFailureKind::Malformed,
    };
    ModelError::new(kind, detail)
}

/// Whether the body is JSON whose `error.code` is this one.
fn error_code_is(body: &[u8], code: &str) -> bool {
    let Ok(root) = json::parse(body) else {
        return false;
    };
    root.get("error")
        .and_then(|e| e.value.get("code"))
        .and_then(|c| c.value.as_str())
        == Some(code)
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
