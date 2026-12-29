//! A streamed chat completion put back together: the one reply
//! `om_harness_model::wire` reads, and beside it what the endpoint sent that
//! must go back with the message.
//!
//! Provenance: written in this repository (packet PLE-1, 2026-12-22). No
//! source file is carried. The rules for what must go back are the kit's
//! `docs/models.md`: Gemini refuses a history without its thought
//! signatures (in a call's `extra_content`), Claude one whose signed
//! `thinking_blocks` were changed.
//!
//! Deltas join by a call's `index`, or by its `id` when an endpoint leaves
//! the index out or uses it twice. A stream that ends without a finish
//! reason, says an error, reports no usage, or makes a reply nobody can use
//! (nothing in it, a call with no name; a reply cut at its length limit is
//! let through) is a failure, never a reply. It is asked again, except where
//! the error says the request itself was at fault.

use om_harness::ir::harness_loop::{ModelFailureKind, MAX_CALL_ARGUMENT_BYTES, MAX_REPLY_CALLS};
use om_harness::ModelError;
use om_json::{Node, Value};

/// The payload of every `data` event of an SSE body, in order.
pub fn events(body: &[u8]) -> Vec<Vec<u8>> {
    om_harness_mcp::http::sse_events(body)
        .into_iter()
        .map(|e| e.data)
        .collect()
}

/// A JSON value held to be merged and written again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Held {
    /// A number, a boolean or null, as written.
    Raw(Vec<u8>),
    Text(String),
    List(Vec<Held>),
    Map(Fields),
}

/// An object's members, in the order first seen.
pub type Fields = Vec<(String, Held)>;

fn find<'a>(fields: &'a Fields, key: &str) -> Option<&'a Held> {
    fields.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn put(fields: &mut Fields, key: &str, value: Held) {
    match fields.iter_mut().find(|(k, _)| k == key) {
        Some((_, v)) => *v = value,
        None => fields.push((key.to_string(), value)),
    }
}

impl Held {
    fn of(node: &Node, input: &[u8]) -> Held {
        match &node.value {
            Value::Str(s) => Held::Text(s.clone()),
            Value::Array(items) => Held::List(items.iter().map(|n| Held::of(n, input)).collect()),
            Value::Object(members) => Held::Map(
                members
                    .iter()
                    .map(|m| (m.key.clone(), Held::of(&m.value, input)))
                    .collect(),
            ),
            _ => Held::Raw(node.bytes(input).to_vec()),
        }
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        match self {
            Held::Raw(bytes) => out.extend_from_slice(bytes),
            Held::Text(s) => om_json::write_string(out, s),
            Held::List(items) => {
                out.push(b'[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    item.write(out);
                }
                out.push(b']');
            }
            Held::Map(fields) => {
                out.push(b'{');
                for (i, (key, value)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    om_json::write_string(out, key);
                    out.push(b':');
                    value.write(out);
                }
                out.push(b'}');
            }
        }
    }

    /// The text of a member that is a text and not empty.
    fn text(&self, key: &str) -> Option<&str> {
        match self {
            Held::Map(fields) => match find(fields, key) {
                Some(Held::Text(s)) if !s.is_empty() => Some(s),
                _ => None,
            },
            _ => None,
        }
    }
}

/// Adds one delta's member to what is held of it. Reasoning text and lists
/// grow, objects merge, and anything else is the newest value.
fn merge(fields: &mut Fields, key: &str, new: Held) {
    let Some((_, old)) = fields.iter_mut().find(|(k, _)| k == key) else {
        let first = match new {
            // The first deltas of a block may already need joining.
            Held::List(blocks) if key == "thinking_blocks" => {
                Held::List(join_blocks(Vec::new(), blocks))
            }
            other => other,
        };
        fields.push((key.to_string(), first));
        return;
    };
    match (old, new) {
        (Held::Text(old), Held::Text(new)) if matches!(key, "reasoning" | "reasoning_content") => {
            old.push_str(&new);
        }
        (Held::List(old), Held::List(new)) if key == "thinking_blocks" => {
            *old = join_blocks(std::mem::take(old), new);
        }
        (Held::List(old), Held::List(new)) => old.extend(new),
        (Held::Map(old), Held::Map(new)) => {
            for (k, v) in new {
                merge(old, &k, v);
            }
        }
        (old, new) => *old = new,
    }
}

/// Claude's thinking deltas joined into blocks: a signature closes a block,
/// and a redacted one (with `data`) comes whole.
fn join_blocks(mut blocks: Vec<Held>, new: Vec<Held>) -> Vec<Held> {
    for block in new {
        let Held::Map(fields) = &block else { continue };
        let open = blocks.last().is_some_and(|last| {
            last.text("signature").is_none()
                && last.text("data").is_none()
                && block.text("data").is_none()
                && last.text("type") == block.text("type")
        });
        match blocks.last_mut() {
            Some(Held::Map(last)) if open => {
                let more = match find(fields, "thinking") {
                    Some(Held::Text(more)) => more.as_str(),
                    _ => "",
                };
                // Added where it stands: a copy at every piece would take
                // time by the square of their number.
                match last.iter_mut().find(|(k, _)| k == "thinking") {
                    Some((_, Held::Text(thinking))) => thinking.push_str(more),
                    _ => put(last, "thinking", Held::Text(more.to_string())),
                }
                if let Some(signature) = block.text("signature") {
                    put(last, "signature", Held::Text(signature.to_string()));
                }
            }
            _ => blocks.push(block),
        }
    }
    blocks
}

/// Drops the thinking blocks with no signature: Claude refuses them.
fn keep_signed(fields: &mut Fields) {
    for (key, value) in fields.iter_mut() {
        match value {
            Held::List(blocks) if key == "thinking_blocks" => {
                blocks.retain(|b| b.text("signature").is_some() || b.text("data").is_some());
            }
            Held::Map(inner) if key == "provider_specific_fields" => keep_signed(inner),
            _ => {}
        }
    }
    fields.retain(|(k, v)| k != "thinking_blocks" || *v != Held::List(Vec::new()));
}

/// The extra members of one call.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KeptCall {
    /// The id the endpoint gave, which its own next request must carry.
    pub id: String,
    pub extra: Fields,
    pub function_extra: Fields,
}

/// What goes back to the endpoint beside a reply's text and calls.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Kept {
    pub extra: Fields,
    pub calls: Vec<KeptCall>,
}

/// One reply put together.
#[derive(Clone, Debug)]
pub struct Assembled {
    /// The reply as one non-streamed body. Its call ids are `ids(n)`.
    pub body: Vec<u8>,
    pub kept: Kept,
    pub text: String,
    /// Prompt tokens the endpoint read from its cache.
    pub cached: u64,
    /// Calls past the most the loop takes in one reply, not in `body`.
    pub dropped_calls: usize,
    /// It holds neither text nor a call, and says it is whole.
    pub empty: bool,
}

#[derive(Default)]
struct Call {
    index: Option<i64>,
    name: String,
    arguments: String,
    kept: KeptCall,
}

impl Call {
    /// Whether a nameless-id delta naming `name` starts another call.
    fn is_done_before(&self, name: &str) -> bool {
        !self.name.is_empty()
            && (name != self.name
                || om_json::parse(self.arguments.as_bytes()).is_ok_and(|n| n.is_object()))
    }
}

#[derive(Default)]
struct Reply {
    text: String,
    extra: Fields,
    calls: Vec<Call>,
    finish: Option<String>,
    usage: Option<(i64, i64, i64)>,
}

/// The words of the failure of a reply that counts no tokens.
pub const NO_USAGE: &str = "the reply reports no usage";

fn broken(why: impl Into<String>) -> ModelError {
    ModelError::new(ModelFailureKind::ServerError, why)
}

fn str_of<'a>(node: &'a Node, key: &str) -> &'a str {
    node.get(key).and_then(|m| m.value.as_str()).unwrap_or("")
}

fn extras(fields: &mut Fields, node: &Node, input: &[u8], known: &[&str]) {
    for member in node.as_object().unwrap_or(&[]) {
        if known.contains(&member.key.as_str()) || member.value.value == Value::Null {
            continue;
        }
        merge(fields, &member.key, Held::of(&member.value, input));
    }
}

/// The failure an `error` member stands for: what the request did wrong is
/// not asked again, everything else is.
fn said_error(error: &Node) -> ModelError {
    let word = |key: &str| str_of(error, key).to_string();
    let status = error.get("code").and_then(|m| m.value.as_i64());
    let (kind, code) = (word("type"), word("code"));
    let detail = format!(
        "the stream says an error (type={kind:?}, code={code:?}, status={status:?}): {}",
        word("message")
    );
    let class = if code == "context_length_exceeded" {
        ModelFailureKind::ContextLength
    } else if kind == "invalid_request_error" || status == Some(400) {
        ModelFailureKind::BadRequest
    } else if status == Some(429) {
        ModelFailureKind::RateLimited
    } else {
        ModelFailureKind::ServerError
    };
    ModelError::new(class, detail)
}

impl Reply {
    fn add(&mut self, input: &[u8], root: &Node) -> Result<(), ModelError> {
        if let Some(error) = root.get("error") {
            if error.value.value != Value::Null {
                return Err(said_error(&error.value));
            }
        }
        if let Some(usage) = root.get("usage").filter(|m| m.value.is_object()) {
            let count = |node: &Node, key: &str| {
                node.get(key)
                    .and_then(|m| m.value.as_i64())
                    .unwrap_or(0)
                    .max(0)
            };
            let usage = &usage.value;
            let prompt = count(usage, "prompt_tokens");
            // Some endpoints leave thinking out of the completion count.
            let completion =
                count(usage, "completion_tokens").max(count(usage, "total_tokens") - prompt);
            let cached = usage
                .get("prompt_tokens_details")
                .map_or(0, |d| count(&d.value, "cached_tokens"));
            self.usage = Some((prompt, completion, cached));
        }
        let Some(choice) = root
            .get("choices")
            .and_then(|m| m.value.as_array())
            .and_then(|c| c.first())
        else {
            return Ok(());
        };
        if let Some(finish) = choice.get("finish_reason").and_then(|m| m.value.as_str()) {
            self.finish = Some(finish.to_string());
        }
        // A whole reply has a `message` where a stream has deltas.
        let Some(delta) = choice.get("delta").or_else(|| choice.get("message")) else {
            return Ok(());
        };
        let delta = &delta.value;
        self.text.push_str(str_of(delta, "content"));
        extras(
            &mut self.extra,
            delta,
            input,
            &["role", "content", "tool_calls", "function_call", "refusal"],
        );
        for part in delta
            .get("tool_calls")
            .and_then(|m| m.value.as_array())
            .unwrap_or(&[])
        {
            self.add_call(input, part);
        }
        Ok(())
    }

    fn add_call(&mut self, input: &[u8], part: &Node) {
        let index = part.get("index").and_then(|m| m.value.as_i64());
        let id = str_of(part, "id");
        let function = part.get("function").map(|m| &m.value);
        let name = function.map_or("", |f| str_of(f, "name"));
        let fits = |c: &Call| {
            if id.is_empty() {
                name.is_empty() || !c.is_done_before(name)
            } else {
                c.kept.id.is_empty() || c.kept.id == id
            }
        };
        let at = match index {
            Some(_) => self.calls.iter().rposition(|c| c.index == index),
            None if id.is_empty() => self.calls.len().checked_sub(1),
            None => None,
        }
        .filter(|at| fits(&self.calls[*at]))
        .or_else(|| {
            self.calls
                .iter()
                .position(|c| !id.is_empty() && c.kept.id == id)
        })
        .unwrap_or_else(|| {
            self.calls.push(Call::default());
            self.calls.len() - 1
        });
        let call = &mut self.calls[at];
        call.index = index;
        if call.kept.id.is_empty() {
            call.kept.id = id.to_string();
        }
        if call.name.is_empty() {
            call.name = name.to_string();
        }
        extras(
            &mut call.kept.extra,
            part,
            input,
            &["index", "id", "type", "function"],
        );
        if let Some(function) = function {
            call.arguments.push_str(str_of(function, "arguments"));
            extras(
                &mut call.kept.function_extra,
                function,
                input,
                &["name", "arguments"],
            );
        }
    }

    fn finish(mut self, mut ids: impl FnMut() -> String) -> Result<Assembled, ModelError> {
        let Some(mut finish) = self.finish else {
            return Err(ModelError::new(
                ModelFailureKind::Connection,
                "the stream ended without a finish reason",
            ));
        };
        let Some((prompt, completion, cached)) = self.usage else {
            return Err(broken(NO_USAGE));
        };
        let cut = finish == "length";
        let empty = self.calls.is_empty() && self.text.trim().is_empty() && !cut;
        for call in &mut self.calls {
            // Some open models leak chat-template tokens into a name.
            let name = call.name.split("<|").next().unwrap_or("").trim();
            call.name = name.chars().take(64).collect();
            if call.name.is_empty() && !cut {
                return Err(broken("a call of the reply has no name"));
            }
            if call.arguments.len() > MAX_CALL_ARGUMENT_BYTES {
                return Err(broken("a call's arguments are longer than the limit"));
            }
            if call.arguments.trim().is_empty() {
                call.arguments = "{}".to_string();
            }
        }
        self.calls.retain(|c| !c.name.is_empty());
        let dropped_calls = self.calls.len().saturating_sub(MAX_REPLY_CALLS);
        self.calls.truncate(MAX_REPLY_CALLS);
        if !cut {
            finish = match (self.calls.is_empty(), finish.as_str()) {
                (false, _) => "tool_calls".to_string(),
                (true, "tool_calls") => "stop".to_string(),
                (true, _) => finish,
            };
        }
        keep_signed(&mut self.extra);

        let mut calls = Vec::new();
        for call in &self.calls {
            calls.push(Held::Map(vec![
                ("id".to_string(), Held::Text(ids())),
                ("type".to_string(), Held::Text("function".to_string())),
                (
                    "function".to_string(),
                    Held::Map(vec![
                        ("name".to_string(), Held::Text(call.name.clone())),
                        ("arguments".to_string(), Held::Text(call.arguments.clone())),
                    ]),
                ),
            ]));
        }
        let number = |n: i64| Held::Raw(n.to_string().into_bytes());
        let mut body = Vec::new();
        Held::Map(vec![
            (
                "choices".to_string(),
                Held::List(vec![Held::Map(vec![
                    (
                        "message".to_string(),
                        Held::Map(vec![
                            ("content".to_string(), Held::Text(self.text.clone())),
                            ("tool_calls".to_string(), Held::List(calls)),
                        ]),
                    ),
                    ("finish_reason".to_string(), Held::Text(finish)),
                ])]),
            ),
            (
                "usage".to_string(),
                Held::Map(vec![
                    ("prompt_tokens".to_string(), number(prompt)),
                    ("completion_tokens".to_string(), number(completion)),
                ]),
            ),
        ])
        .write(&mut body);
        Ok(Assembled {
            body,
            kept: Kept {
                extra: self.extra,
                calls: self.calls.into_iter().map(|c| c.kept).collect(),
            },
            text: self.text,
            cached: u64::try_from(cached).unwrap_or(0),
            dropped_calls,
            empty,
        })
    }
}

/// Puts a `2xx` body together, streamed or whole. `ids` names each call.
pub fn assemble(
    body: &[u8],
    streamed: bool,
    ids: impl FnMut() -> String,
) -> Result<Assembled, ModelError> {
    let mut reply = Reply::default();
    let chunks = if streamed {
        events(body)
    } else {
        vec![body.to_vec()]
    };
    for chunk in chunks {
        if chunk == b"[DONE]" {
            break;
        }
        let root = om_json::parse(&chunk).map_err(|e| {
            broken(format!(
                "a chunk is not strict JSON ({e}, seen={})",
                om_json::excerpt(&chunk, e.offset)
            ))
        })?;
        reply.add(&chunk, &root)?;
    }
    reply.finish(ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    use om_harness_model::wire::{parse_reply, Reading};
    /// What `om-ple`'s own edge asks for: typed arguments, no reasoning text.
    const TYPED: Reading = Reading {
        reasoned: false,
        typed: true,
        left_form: false,
    };

    fn sse(chunks: &[&str]) -> Vec<u8> {
        chunks
            .iter()
            .flat_map(|c| format!("data: {c}\r\n\r\n").into_bytes())
            .collect()
    }

    fn run(chunks: &[&str]) -> Result<Assembled, ModelError> {
        let mut n = 0;
        assemble(&sse(chunks), true, || {
            n += 1;
            format!("c{n}")
        })
    }

    const USAGE: &str = r#"{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":17,"prompt_tokens_details":{"cached_tokens":4}}}"#;

    fn written(held: &Held) -> String {
        let mut out = Vec::new();
        held.write(&mut out);
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn a_streamed_reply_is_the_reply_the_wire_reads() {
        let got = run(&[
            r#"{"choices":[{"delta":{"role":"assistant","content":"Look"}}]}"#,
            r#"{"choices":[{"delta":{"content":"ing","tool_calls":[{"index":0,"id":"x","type":"function","function":{"name":"bash","arguments":"{\"comm"},"extra_content":{"google":{"thought_signature":"SIG"}}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"and\":\"ls\"}"}},{"index":1,"id":"y","function":{"name":"bash","arguments":""}}]}}]}"#,
            r#"{"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
            USAGE,
            "[DONE]",
        ])
        .unwrap();
        let reply = parse_reply(&got.body, TYPED).unwrap();
        assert_eq!(reply.text, b"Looking");
        assert_eq!(reply.calls.len(), 2);
        assert_eq!(reply.calls[0].call.id, b"c1");
        assert_eq!(reply.calls[0].call.raw_arguments, br#"{"command":"ls"}"#);
        assert_eq!(reply.calls[1].call.raw_arguments, b"{}");
        // Thinking the completion count left out is in the total.
        assert_eq!(reply.usage.completion_tokens, 7);
        assert_eq!(got.cached, 4);
        assert_eq!(got.kept.calls[0].id, "x");
        assert_eq!(
            written(&Held::Map(got.kept.calls[0].extra.clone())),
            r#"{"extra_content":{"google":{"thought_signature":"SIG"}}}"#
        );
    }

    #[test]
    fn calls_with_a_reused_index_or_none_stay_apart() {
        let got = run(&[
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"f","arguments":"{}"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"b","function":{"name":"f","arguments":"{}"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"function":{"name":"g","arguments":"{\"k\""}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"function":{"arguments":":1}"}}]},"finish_reason":"tool_calls"}]}"#,
            USAGE,
        ])
        .unwrap();
        let reply = parse_reply(&got.body, TYPED).unwrap();
        let seen: Vec<_> = reply
            .calls
            .iter()
            .map(|c| (c.call.name.as_slice(), c.call.raw_arguments.as_slice()))
            .collect();
        assert_eq!(
            seen,
            [
                (&b"f"[..], &b"{}"[..]),
                (b"f", b"{}"),
                (b"g", br#"{"k":1}"#)
            ]
        );
    }

    #[test]
    fn signed_thinking_is_kept_whole_and_unsigned_is_dropped() {
        let got = run(&[
            r#"{"choices":[{"delta":{"thinking_blocks":[{"type":"thinking","thinking":"a"}]}}]}"#,
            r#"{"choices":[{"delta":{"thinking_blocks":[{"type":"thinking","thinking":"b"}]}}]}"#,
            r#"{"choices":[{"delta":{"thinking_blocks":[{"type":"thinking","thinking":"","signature":"S"}]}}]}"#,
            r#"{"choices":[{"delta":{"thinking_blocks":[{"type":"thinking","thinking":"loose"}]}}]}"#,
            r#"{"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}"#,
            USAGE,
        ])
        .unwrap();
        assert_eq!(
            written(&Held::Map(got.kept.extra)),
            r#"{"thinking_blocks":[{"type":"thinking","thinking":"ab","signature":"S"}]}"#
        );
    }

    #[test]
    fn reasoning_text_grows_under_the_name_it_came_by() {
        let got = run(&[
            r#"{"choices":[{"delta":{"reasoning_content":"one "}}]}"#,
            r#"{"choices":[{"delta":{"reasoning_content":"two","content":"x"},"finish_reason":"stop"}]}"#,
            USAGE,
        ])
        .unwrap();
        assert_eq!(
            written(&Held::Map(got.kept.extra)),
            r#"{"reasoning_content":"one two"}"#
        );
    }

    #[test]
    fn a_broken_stream_is_asked_again_and_a_bad_request_is_not() {
        let kind = |chunks: &[&str]| run(chunks).unwrap_err().kind;
        assert_eq!(
            kind(&[r#"{"choices":[{"delta":{"content":"hal"}}]}"#]),
            ModelFailureKind::Connection
        );
        assert_eq!(
            kind(&[r#"{"error":{"message":"overloaded","code":529}}"#]),
            ModelFailureKind::ServerError
        );
        assert_eq!(
            kind(&[r#"{"error":{"message":"no","type":"invalid_request_error"}}"#]),
            ModelFailureKind::BadRequest
        );
    }

    #[test]
    fn a_reply_with_nothing_in_it_is_said_to_be_empty() {
        let empty = |finish: &str| {
            let chunk = format!(r#"{{"choices":[{{"delta":{{}},"finish_reason":"{finish}"}}]}}"#);
            run(&[&chunk, USAGE]).unwrap().empty
        };
        assert!(empty("stop"));
        // The loop has its own word for a reply the limit cut off.
        assert!(!empty("length"));
    }

    #[test]
    fn a_whole_reply_is_read_as_one_delta() {
        let body = br#"{"choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}"#;
        let got = assemble(body, false, String::new).unwrap();
        assert_eq!(got.text, "hi");
    }

    /// Each delta is the members of one `delta` object.
    fn deltas(parts: &[&str], finish: &str) -> Result<Assembled, ModelError> {
        let mut chunks: Vec<String> = parts
            .iter()
            .map(|p| format!(r#"{{"choices":[{{"delta":{{{p}}}}}]}}"#))
            .collect();
        chunks.push(format!(
            r#"{{"choices":[{{"delta":{{}},"finish_reason":"{finish}"}}]}}"#
        ));
        chunks.push(USAGE.to_string());
        run(&chunks.iter().map(String::as_str).collect::<Vec<_>>())
    }

    #[test]
    fn what_is_kept_of_a_reply_by_the_name_it_came_by() {
        for (parts, kept) in [
            // Pieces of one chunk are joined; other lists only grow.
            (
                vec![
                    r#""thinking_blocks":[{"type":"thinking","thinking":"a"},{"type":"thinking","thinking":"b","signature":"S"}],"notes":["x"]"#,
                    r#""notes":["y"]"#,
                ],
                r#"{"thinking_blocks":[{"type":"thinking","thinking":"ab","signature":"S"}],"notes":["x","y"]}"#,
            ),
            // Any other text is the newest one.
            (vec![r#""tier":"a""#, r#""tier":"b""#], r#"{"tier":"b"}"#),
            // An empty signature signs nothing; a redacted block stays.
            (
                vec![r#""thinking_blocks":[{"type":"thinking","thinking":"a","signature":""}]"#],
                "{}",
            ),
            (
                vec![r#""thinking_blocks":[{"type":"redacted","data":"D"}]"#],
                r#"{"thinking_blocks":[{"type":"redacted","data":"D"}]}"#,
            ),
            // Unsigned thinking goes also from the provider's own members.
            (
                vec![
                    r#""provider_specific_fields":{"thinking_blocks":[{"type":"thinking","thinking":"a"}],"k":"v"},"other":{"thinking_blocks":[{"type":"t"}]}"#,
                ],
                r#"{"provider_specific_fields":{"k":"v"},"other":{"thinking_blocks":[{"type":"t"}]}}"#,
            ),
        ] {
            let got = deltas(&parts, "stop").unwrap();
            assert_eq!(written(&Held::Map(got.kept.extra)), kept);
        }
    }

    #[test]
    fn which_call_a_delta_continues() {
        let part = |index: &str, id: &str, name: &str, args: &str| {
            let mut quoted = Vec::new();
            om_json::write_string(&mut quoted, args);
            let quoted = String::from_utf8(quoted).unwrap();
            format!(
                r#""tool_calls":[{{{index}"id":"{id}","function":{{"name":"{name}","arguments":{quoted}}}}}]"#
            )
        };
        const I: &str = r#""index":0,"#;
        type Calls<'a> = &'a [(&'a str, &'a str)];
        let cases: [(Vec<String>, Calls); 5] = [
            // The id comes after the call began.
            (
                vec![part(I, "", "f", "{"), part(I, "a", "", "}")],
                &[("f", "{}")],
            ),
            // A new id is a new call, also when the last one had none.
            (
                vec![part("", "", "f", "{}"), part("", "b", "f", "{}")],
                &[("f", "{}"), ("f", "{}")],
            ),
            // An id seen before goes on where it was.
            (
                vec![
                    part("", "a", "f", "{"),
                    part("", "b", "g", "{}"),
                    part("", "a", "", "}"),
                ],
                &[("f", "{}"), ("g", "{}")],
            ),
            // A name said again goes on while the arguments are not whole.
            (
                vec![
                    part("", "", "f", "{"),
                    part("", "", "f", "}"),
                    part("", "", "f", "{}"),
                ],
                &[("f", "{}"), ("f", "{}")],
            ),
            (
                vec![part("", "", "f", "{"), part("", "", "g", "{}")],
                &[("f", "{"), ("g", "{}")],
            ),
        ];
        for (parts, calls) in cases {
            let parts: Vec<&str> = parts.iter().map(String::as_str).collect();
            let got = deltas(&parts, "tool_calls").unwrap();
            let reply = om_json::parse(&got.body).unwrap();
            let said = String::from_utf8(got.body.clone()).unwrap();
            assert_eq!(got.kept.calls.len(), calls.len(), "{said}");
            let message = reply.get("choices").unwrap().value.as_array().unwrap()[0]
                .get("message")
                .unwrap();
            let made = message.value.get("tool_calls").unwrap();
            let seen: Vec<(&str, &str)> = made
                .value
                .as_array()
                .unwrap()
                .iter()
                .map(|c| {
                    let f = &c.get("function").unwrap().value;
                    (str_of(f, "name"), str_of(f, "arguments"))
                })
                .collect();
            assert_eq!(seen, calls, "{said}");
        }
    }

    #[test]
    fn a_reply_cut_by_the_limit_keeps_its_word_and_needs_no_name() {
        let named =
            r#""tool_calls":[{"index":0,"id":"a","function":{"name":"f","arguments":"{}"}}]"#;
        let nameless = r#""tool_calls":[{"index":0,"id":"a","function":{"arguments":"{"}}]"#;
        for (part, finish, said) in [
            (named, "length", "length"),
            (named, "stop", "tool_calls"),
            (nameless, "length", "length"),
        ] {
            let got = deltas(&[part], finish).unwrap();
            let body = String::from_utf8(got.body).unwrap();
            let want = format!(r#""finish_reason":"{said}""#);
            assert!(body.contains(&want), "{finish}: {body}");
        }
        assert!(deltas(&[nameless], "stop").is_err());
        for (over, taken) in [(0, true), (1, false)] {
            let long = "x".repeat(MAX_CALL_ARGUMENT_BYTES + over);
            let part = format!(
                r#""tool_calls":[{{"index":0,"id":"a","function":{{"name":"f","arguments":"{long}"}}}}]"#
            );
            assert_eq!(deltas(&[&part], "stop").is_ok(), taken, "{over}");
        }
    }
}
