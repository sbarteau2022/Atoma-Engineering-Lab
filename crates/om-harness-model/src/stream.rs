//! A streamed chat completion, read as strictly as [`crate::wire`] reads a
//! whole one, and when each piece of it came (packet TAP, ONE_MIND.md
//! §8.4.64).
//!
//! Provenance: written in this repository (2026-12-25, packet TAP). No source
//! file is carried. `om-ple` has a reader of its own (`om_ple::stream`), which
//! mends what the endpoints of one competition leave out; this one mends
//! nothing: what is not a stream of one reply is a named failure.
//!
//! # What it does
//!
//! [`assemble`] joins the deltas into the body a whole reply would have had,
//! and [`crate::wire::parse_reply`] reads that body, so there is one reader
//! of replies. Members it joins: `content`, `reasoning_content` and
//! `tool_calls`; it carries over the first `id`, the last `usage` and the
//! last `om` (om-server's own account) as they were written.
//!
//! A call's deltas belong together by `index`. An endpoint that leaves the
//! index out, or uses it again for another `id`, starts another call: both
//! are said by the stream itself, so nothing is guessed.
//!
//! # Its end
//!
//! A stream is whole when a chunk gave the finish reason and `[DONE]` came,
//! however cleanly its connection closed. One that ends before `[DONE]` is a
//! lost connection, which the loop may try again, if it carried a choice or
//! nothing at all. One with `[DONE]` and no finish reason, or with bytes but
//! no choice, is malformed.
//!
//! # A piece
//!
//! One event that brings content, reasoning text (`reasoning_content`, the
//! member the reply keeps), or a part of a call. An
//! event with the role alone, the finish reason or the counts is none. An
//! endpoint may put several tokens in one piece, so gaps between pieces are
//! gaps between pieces, and not a time for each token.

use crate::wire::{self, malformed};
use om_harness::ir::harness_loop::{ModelFailureKind, MAX_REPLY_CALLS};
use om_harness::ModelError;
use om_json::{Node, Value};

/// What an endpoint may say of a reply's tokens beyond the two counts the
/// loop uses; `None` where it says nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Details {
    /// Prompt tokens read from its cache.
    pub cached: Option<u64>,
    /// Completion tokens spent on thinking.
    pub thinking: Option<u64>,
}

impl Details {
    /// Reads them from a reply's `usage` member.
    fn of_usage(usage: &Node) -> Details {
        let count = |of: &str, member: &str| {
            let n = usage.get(of)?.value.get(member)?.value.as_i64()?;
            u64::try_from(n).ok()
        };
        Details {
            cached: count("prompt_tokens_details", "cached_tokens"),
            thinking: count("completion_tokens_details", "reasoning_tokens"),
        }
    }

    /// Reads them from a whole reply; none from what is no JSON object.
    pub fn of_reply(body: &[u8]) -> Details {
        om_json::parse(body)
            .ok()
            .and_then(|root| root.get("usage").map(|u| Details::of_usage(&u.value)))
            .unwrap_or_default()
    }
}

/// One stream put together.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Assembled {
    /// The body a whole reply would have had.
    pub body: Vec<u8>,
    pub details: Details,
}

/// The `data` of every event of an event stream, each with the offset just
/// past the line that made it whole.
fn events(body: &[u8]) -> Vec<(Vec<u8>, usize)> {
    let mut out = Vec::new();
    let mut data: Option<(Vec<u8>, usize)> = None;
    let mut at = 0;
    for line in body.split_inclusive(|b| *b == b'\n') {
        at += line.len();
        let text = line.strip_suffix(b"\n").unwrap_or(line);
        let text = text.strip_suffix(b"\r").unwrap_or(text);
        if text.is_empty() {
            out.extend(data.take());
        } else if let Some(rest) = text.strip_prefix(b"data:") {
            let rest = rest.strip_prefix(b" ").unwrap_or(rest);
            match &mut data {
                Some((d, end)) => {
                    d.push(b'\n');
                    d.extend_from_slice(rest);
                    *end = at;
                }
                None => data = Some((rest.to_vec(), at)),
            }
        }
    }
    // A last event with no empty line after it, as some endpoints end.
    out.extend(data);
    out
}

/// The `id` of a response body, whole or streamed, when it says one.
pub fn response_id(body: &[u8]) -> Option<String> {
    let of = |json: &[u8]| {
        let root = om_json::parse(json).ok()?;
        root.get("id")?.value.as_str().map(str::to_string)
    };
    of(body).or_else(|| events(body).iter().find_map(|(data, _)| of(data)))
}

/// The delta of a chunk's one choice, when it has one.
fn delta_of(root: &Node) -> Option<&Node> {
    let choice = root.get("choices")?.value.as_array()?.first()?;
    choice.get("delta").map(|d| &d.value)
}

fn has_text(node: &Node, member: &str) -> bool {
    node.get(member)
        .and_then(|m| m.value.as_str())
        .is_some_and(|s| !s.is_empty())
}

fn is_piece(delta: &Node) -> bool {
    // The members `assemble` joins and the one reader reads, and no others: a
    // delta whose text no reply would keep (`reasoning`, which some servers
    // send for `reasoning_content`) is no piece of the reply.
    ["content", "reasoning_content"]
        .iter()
        .any(|m| has_text(delta, m))
        || delta
            .get("tool_calls")
            .and_then(|m| m.value.as_array())
            .is_some_and(|calls| {
                calls.iter().any(|c| {
                    c.get("function").is_some_and(|f| {
                        has_text(&f.value, "name") || has_text(&f.value, "arguments")
                    })
                })
            })
}

/// Where in `body` each piece of the reply was whole, in order. A body that
/// is no stream of chunks has the pieces before the first event that is none.
pub fn piece_ends(body: &[u8]) -> Vec<usize> {
    let mut out = Vec::new();
    for (data, end) in events(body) {
        if data == b"[DONE]" {
            break;
        }
        let Ok(root) = om_json::parse(&data) else {
            break;
        };
        if delta_of(&root).is_some_and(is_piece) {
            out.push(end);
        }
    }
    out
}

#[derive(Default)]
struct Call {
    index: Option<i64>,
    id: String,
    name: String,
    arguments: String,
}

#[derive(Default)]
struct Joined {
    id: Option<String>,
    content: String,
    reasoning: Option<String>,
    calls: Vec<Call>,
    finish: Option<String>,
    /// Whether any chunk held a choice.
    chosen: bool,
    usage: Option<Vec<u8>>,
    om: Option<Vec<u8>>,
    details: Details,
}

/// A member that is a text; `None` when it is missing or null.
fn text<'a>(node: &'a Node, member: &str, at: &str) -> Result<Option<&'a str>, ModelError> {
    match node.get(member).map(|m| &m.value) {
        None => Ok(None),
        Some(n) if n.value == Value::Null => Ok(None),
        Some(n) => match n.as_str() {
            Some(s) => Ok(Some(s)),
            None => Err(malformed(
                "a member of a chunk is no string",
                format!("at={at}.{member}, kind={}", n.kind()),
            )),
        },
    }
}

/// Keeps a call's id or name, which one delta gives and others may repeat.
fn once(held: &mut String, new: &str, what: &str) -> Result<(), ModelError> {
    if held.is_empty() {
        held.push_str(new);
    } else if !new.is_empty() && held != new {
        return Err(malformed(
            "a call of the stream changes",
            format!("member={what}"),
        ));
    }
    Ok(())
}

impl Joined {
    fn add(&mut self, data: &[u8], root: &Node) -> Result<(), ModelError> {
        if !root.is_object() {
            return Err(malformed(
                "a chunk is not a JSON object",
                format!("kind={}", root.kind()),
            ));
        }
        if let Some(e) = root.get("error").filter(|e| e.value.value != Value::Null) {
            let said = e.value.get("code").and_then(|c| c.value.as_i64());
            let status = said
                .and_then(|n| u16::try_from(n).ok())
                .filter(|n| (400..600).contains(n))
                .unwrap_or(500);
            return Err(wire::status_failure(status, data));
        }
        if self.id.is_none() {
            self.id = text(root, "id", "$")?.map(str::to_string);
        }
        if let Some(usage) = root.get("usage").filter(|u| u.value.is_object()) {
            self.usage = Some(usage.value.bytes(data).to_vec());
            self.details = Details::of_usage(&usage.value);
        }
        if let Some(om) = root.get("om") {
            self.om = Some(om.value.bytes(data).to_vec());
        }
        let choices = match root.get("choices").map(|c| &c.value) {
            None => return Ok(()),
            Some(c) => c.as_array().ok_or_else(|| {
                malformed("choices is not an array", format!("kind={}", c.kind()))
            })?,
        };
        let choice = match choices {
            [] => return Ok(()),
            [one] => one,
            more => {
                return Err(malformed(
                    "a chunk holds more than one choice",
                    format!("choices={}", more.len()),
                ))
            }
        };
        self.chosen = true;
        if let Some(finish) = text(choice, "finish_reason", "choices[0]")? {
            self.finish = Some(finish.to_string());
        }
        let Some(delta) = choice.get("delta").map(|d| &d.value) else {
            return Ok(());
        };
        const AT: &str = "choices[0].delta";
        if let Some(t) = text(delta, "content", AT)? {
            self.content.push_str(t);
        }
        if let Some(t) = text(delta, "reasoning_content", AT)? {
            self.reasoning.get_or_insert_default().push_str(t);
        }
        match delta.get("tool_calls").map(|m| &m.value) {
            None => Ok(()),
            Some(n) if n.value == Value::Null => Ok(()),
            Some(n) => {
                let parts = n.as_array().ok_or_else(|| {
                    malformed("tool_calls is not an array", format!("kind={}", n.kind()))
                })?;
                parts.iter().try_for_each(|p| self.add_call(p))
            }
        }
    }

    fn add_call(&mut self, part: &Node) -> Result<(), ModelError> {
        const AT: &str = "choices[0].delta.tool_calls";
        let index = part.get("index").and_then(|m| m.value.as_i64());
        let id = text(part, "id", AT)?.unwrap_or("");
        let at = match index {
            Some(_) => self
                .calls
                .iter()
                .rposition(|c| c.index == index)
                .filter(|k| {
                    let held = &self.calls[*k].id;
                    id.is_empty() || held.is_empty() || held == id
                }),
            None if id.is_empty() => {
                return Err(malformed(
                    "a part of a call says neither its index nor its id",
                    format!("at={AT}"),
                ))
            }
            None => self.calls.iter().position(|c| c.id == id),
        };
        let at = match at {
            Some(k) => k,
            None if self.calls.len() == MAX_REPLY_CALLS => {
                return Err(malformed(
                    "the reply holds more calls than the loop takes",
                    format!("max={MAX_REPLY_CALLS}"),
                ))
            }
            None => {
                self.calls.push(Call {
                    index,
                    ..Call::default()
                });
                self.calls.len() - 1
            }
        };
        let call = &mut self.calls[at];
        once(&mut call.id, id, "id")?;
        if let Some(function) = part.get("function").map(|f| &f.value) {
            once(
                &mut call.name,
                text(function, "name", AT)?.unwrap_or(""),
                "name",
            )?;
            call.arguments
                .push_str(text(function, "arguments", AT)?.unwrap_or(""));
        }
        Ok(())
    }

    fn body(&self, finish: &str) -> Vec<u8> {
        let mut out = b"{".to_vec();
        let key = |out: &mut Vec<u8>, k: &str| {
            om_json::write_string(out, k);
            out.push(b':');
        };
        if let Some(id) = &self.id {
            key(&mut out, "id");
            om_json::write_string(&mut out, id);
            out.push(b',');
        }
        out.extend_from_slice(b"\"choices\":[{\"message\":{");
        key(&mut out, "content");
        om_json::write_string(&mut out, &self.content);
        if let Some(r) = &self.reasoning {
            out.push(b',');
            key(&mut out, "reasoning_content");
            om_json::write_string(&mut out, r);
        }
        if !self.calls.is_empty() {
            out.extend_from_slice(b",\"tool_calls\":[");
            for (i, c) in self.calls.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                out.extend_from_slice(b"{\"id\":");
                om_json::write_string(&mut out, &c.id);
                out.extend_from_slice(b",\"type\":\"function\",\"function\":{\"name\":");
                om_json::write_string(&mut out, &c.name);
                out.extend_from_slice(b",\"arguments\":");
                om_json::write_string(&mut out, &c.arguments);
                out.extend_from_slice(b"}}");
            }
            out.push(b']');
        }
        out.extend_from_slice(b"},\"finish_reason\":");
        om_json::write_string(&mut out, finish);
        out.extend_from_slice(b"}]");
        for (k, v) in [("usage", &self.usage), ("om", &self.om)] {
            if let Some(v) = v {
                out.push(b',');
                key(&mut out, k);
                out.extend_from_slice(v);
            }
        }
        out.push(b'}');
        out
    }
}

/// Joins a stream's chunks into one whole reply's body.
pub fn assemble(body: &[u8]) -> Result<Assembled, ModelError> {
    let mut joined = Joined::default();
    let mut done = false;
    for (data, _) in events(body) {
        if data == b"[DONE]" {
            done = true;
            break;
        }
        let root = om_json::parse(&data).map_err(|e| {
            malformed(
                "a chunk is not strict JSON",
                format!("{e}, seen={}", om_json::excerpt(&data, e.offset)),
            )
        })?;
        joined.add(&data, &root)?;
    }
    let cut = |what: &str| ModelError::new(ModelFailureKind::Connection, what);
    let finish = match &joined.finish {
        Some(finish) if done => finish,
        // Another protocol's stream, which asking again does not change.
        _ if done || !joined.chosen && !body.is_empty() => {
            return Err(malformed(
                "the stream holds no finished choice",
                format!("bytes={}, done={done}", body.len()),
            ))
        }
        Some(_) => return Err(cut("the stream ended before its [DONE]")),
        None => return Err(cut("the stream ended without a finish reason")),
    };
    Ok(Assembled {
        body: joined.body(finish),
        details: joined.details,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{parse_reply, Reading};
    use om_harness::ir::harness_loop::StopReason;

    fn sse(chunks: &[&str]) -> Vec<u8> {
        chunks
            .iter()
            .flat_map(|c| format!("data: {c}\n\n").into_bytes())
            .collect()
    }

    const USAGE: &str = r#"{"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":4,"prompt_tokens_details":{"cached_tokens":5}}}"#;

    #[test]
    fn a_stream_reads_as_the_whole_reply_it_is() {
        let body = sse(&[
            r#"{"id":"r1","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}"#,
            r#"{"id":"r1","choices":[{"index":0,"delta":{"reasoning_content":"hm"}}]}"#,
            r#"{"id":"r1","choices":[{"index":0,"delta":{"content":"a\u2028"}}]}"#,
            r#"{"id":"r1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"sh","arguments":""}}]}}]}"#,
            r#"{"id":"r1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"a\":"}},{"index":1,"id":"c2","function":{"name":"sh","arguments":"{}"}}]}}]}"#,
            r#"{"id":"r1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"b\"}"}}]}}]}"#,
            r#"{"id":"r1","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
            USAGE,
            "[DONE]",
        ]);
        let got = assemble(&body).unwrap();
        assert_eq!(
            String::from_utf8(got.body.clone()).unwrap(),
            "{\"id\":\"r1\",\"choices\":[{\"message\":{\"content\":\"a\u{2028}\",\"reasoning_content\":\"hm\",\
             \"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"sh\",\"arguments\":\"{\\\"a\\\":\\\"b\\\"}\"}},\
             {\"id\":\"c2\",\"type\":\"function\",\"function\":{\"name\":\"sh\",\"arguments\":\"{}\"}}]},\
             \"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":4,\
             \"prompt_tokens_details\":{\"cached_tokens\":5}}}"
        );
        assert_eq!(
            got.details,
            Details {
                cached: Some(5),
                thinking: None
            }
        );
        assert_eq!(Details::of_reply(&got.body), got.details);
        assert_eq!(response_id(&body).as_deref(), Some("r1"));
        assert_eq!(response_id(&got.body).as_deref(), Some("r1"));
        let reply = parse_reply(&got.body, Reading::default()).unwrap();
        assert_eq!((reply.stop, reply.calls.len()), (StopReason::ToolCalls, 2));
        // The role, the finish and the counts are no pieces.
        let ends = piece_ends(&body);
        assert_eq!(ends.len(), 5);
        assert!(ends.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(body[..ends[0]].iter().filter(|b| **b == b'\n').count(), 3);
    }

    #[test]
    fn a_piece_is_only_what_the_reply_keeps() {
        // `delta.reasoning` is not joined into the reply, so it is no piece.
        let body = sse(&[
            r#"{"id":"r2","choices":[{"index":0,"delta":{"reasoning":"hm"}}]}"#,
            r#"{"id":"r2","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}"#,
            USAGE,
            "[DONE]",
        ]);
        let got = assemble(&body).unwrap();
        let reply = parse_reply(
            &got.body,
            Reading {
                reasoned: true,
                ..Reading::default()
            },
        )
        .unwrap();
        assert_eq!(reply.reasoning, None);
        assert_eq!(piece_ends(&body).len(), 1);
    }

    #[test]
    fn calls_without_an_index_or_with_one_used_twice_stay_apart() {
        let two = |a: &str, b: &str| {
            let body = sse(&[
                &format!(r#"{{"choices":[{{"delta":{{"tool_calls":[{a}]}}}}]}}"#),
                &format!(
                    r#"{{"choices":[{{"delta":{{"tool_calls":[{b}]}},"finish_reason":"tool_calls"}}]}}"#
                ),
                USAGE,
                "[DONE]",
            ]);
            parse_reply(&assemble(&body).unwrap().body, Reading::default())
                .unwrap()
                .calls
                .len()
        };
        let part = |i: &str, id: &str| {
            format!(r#"{{{i}"id":"{id}","function":{{"name":"x","arguments":"{{}}"}}}}"#)
        };
        assert_eq!(two(&part("", "a"), &part("", "b")), 2);
        assert_eq!(
            two(&part("\"index\":0,", "a"), &part("\"index\":0,", "b")),
            2
        );
    }

    #[test]
    fn what_is_no_stream_of_one_reply_is_refused_by_name() {
        let end = r#"{"choices":[{"delta":{},"finish_reason":"stop"}]}"#;
        for (chunks, kind, said) in [
            (
                vec![r#"{"choices":[{"delta":{"content":"half"}}]}"#],
                ModelFailureKind::Connection,
                "without a finish reason",
            ),
            (vec![end], ModelFailureKind::Connection, "before its [DONE]"),
            // The token form of om-server's own route, or a stream of nothing.
            (
                vec![r#"{"t":[6]}"#, r#"{"reason":"length"}"#],
                ModelFailureKind::Malformed,
                "no finished choice",
            ),
            (
                vec!["[DONE]"],
                ModelFailureKind::Malformed,
                "no finished choice",
            ),
            (vec!["{"], ModelFailureKind::Malformed, "not strict JSON"),
            (vec!["[]"], ModelFailureKind::Malformed, "not a JSON object"),
            (
                vec![r#"{"choices":[{"delta":{}},{"delta":{}}]}"#],
                ModelFailureKind::Malformed,
                "more than one choice",
            ),
            (
                vec![r#"{"choices":[{"delta":{"content":3}}]}"#],
                ModelFailureKind::Malformed,
                "no string",
            ),
            (
                vec![r#"{"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"x"}}]}}]}"#],
                ModelFailureKind::Malformed,
                "neither its index nor its id",
            ),
            (
                vec![
                    r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"x"}}]}}]}"#,
                    r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"y"}}]}}]}"#,
                ],
                ModelFailureKind::Malformed,
                "changes",
            ),
            (
                vec![r#"{"error":{"message":"busy","code":429}}"#, end],
                ModelFailureKind::RateLimited,
                "busy",
            ),
            (
                vec![r#"{"error":{"message":"gone","code":"x"}}"#, end],
                ModelFailureKind::ServerError,
                "gone",
            ),
        ] {
            let e = assemble(&sse(&chunks)).unwrap_err();
            assert_eq!(e.kind, kind, "{chunks:?}: {e:?}");
            assert!(format!("{e:?}").contains(said), "{chunks:?}: {e:?}");
        }
        // No counts: the one reader of replies refuses it, as a whole reply.
        let whole = assemble(&sse(&[end, "[DONE]"])).unwrap();
        assert!(parse_reply(&whole.body, Reading::default()).is_err());
        // A stream with line ends of two bytes and no empty line at its end.
        let odd = format!("data: {end}\r\n\r\ndata: {USAGE}\r\n\r\ndata: [DONE]");
        assert!(assemble(odd.as_bytes()).is_ok());
    }
}
