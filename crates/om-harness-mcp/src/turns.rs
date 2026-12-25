//! A turn source served by a tool of an MCP server: one server, shared
//! between the run's tool executor and the run's turn port.
//!
//! Provenance: written in this repository (2026-12-20, ONE_MIND.md §8.8 and
//! the adjustment log). No code of another source is carried.
//!
//! # The contract
//!
//! The turn tool is a tool the server lists. It is never offered to the
//! model: [`split`] takes it out of the tools the shared transport lists, so
//! a grant cannot name it and a model call of its name is an unknown tool.
//! When the run asks for user turn `N` (from 2; the task is turn 1) the port
//! calls it with the arguments object `{"index":N,"reply":"<text>"}`, in the
//! canonical compact form (members sorted, no whitespace, the reply escaped
//! by [`json::write_string`]). `reply` is the text the model handed back
//! with the yield, the empty string when it gave none; a reply that is not
//! UTF-8 is refused before the server is asked.
//!
//! The answer is read from the call's result, and nothing else in it counts:
//!
//! - The result must be an object whose members are `content` and nothing
//!   else (a returned call, `isError` absent or `false`; any other member,
//!   `structuredContent` and `_meta` included, is a fault), and `content`
//!   must hold exactly one item, an object with exactly the members `type`
//!   (the string `text`) and `text` (a string).
//! - The text exactly [`TURNS_END`] (`om-loop turns end v1` and a line feed)
//!   says no turn is left: [`TurnAnswer::End`].
//! - The text [`TURN_HEADER`] (`om-loop turn v1` and a line feed) followed by
//!   at least one byte is the turn: the bytes after the header, exactly.
//!   Their length bound and their UTF-8 are checked by the loop
//!   (`om_harness::ir::harness_loop::MAX_USER_TURN_BYTES`, 1 MiB).
//! - Anything else is a fault: the header with nothing after it, another
//!   header, a call that failed (`isError: true` or a JSON-RPC error), a
//!   timeout and an output overrun. The port answers `Err` with words that
//!   name what was seen (at most 64 bytes of it, quoted), and the run keeps
//!   them in its faults and closes `turn_source_failed`.
//!
//! No JSON crosses into the model's history: the model sees the turn text
//! as a user message, and the arguments and the result stay in this module.
//!
//! # Limits
//!
//! - Each call has the deadline and the output bound in the [`CallLimits`]
//!   given to [`split`]; at the deadline the server is killed, as for every
//!   call ([`McpClient`]'s stated limits: no restart).
//! - The server's line bound ([`crate::McpConfig::max_line_bytes`]) bounds
//!   the whole answer line. With a line bound of 1 MiB a turn is less than
//!   1 MiB by the JSON framing and escaping around it.
//! - One server: a fault in a turn call (a protocol break, a timeout) ends
//!   the session, and every later tool call of the run is refused too. The
//!   other way round as well.
//!
//! # Identity
//!
//! The port's identity, which each `UserTurn` entry records, is SHA-256 over
//! [`TURN_PORT_SCHEME`], the server's identity (which binds the program's
//! SHA-256, its arguments, its whole environment, its working directory, the
//! protocol, its reported name and version and its tool list), the turn
//! tool's name and its tool id, and the call limits, each length-prefixed.
//! The shared transport's identity is the server's own, so a plan whose
//! grants name the server is the plan of a run without a turn tool.

use crate::json::{self, Value};
use crate::stdio::McpClient;
use om_harness::agent::{TurnAnswer, TurnPort};
use om_harness::ir::harness::{Digest32, ToolId};
use om_harness::{CallLimits, ToolTransport, TransportReply};
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::sync::{Arc, Mutex};

/// The first line of a result that carries a turn.
pub const TURN_HEADER: &str = "om-loop turn v1\n";
/// The whole text of a result that says no turn is left.
pub const TURNS_END: &str = "om-loop turns end v1\n";
/// Hashed first in a turn port's identity.
pub const TURN_PORT_SCHEME: &str = "om-harness-mcp-turns-v1";

/// How many bytes of a refused answer the refusal quotes.
const SHOWN: usize = 64;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.mcp.turns: {what} ({detail})"))
}

fn shown(bytes: &[u8]) -> String {
    let cut = &bytes[..bytes.len().min(SHOWN)];
    format!("{:?}", String::from_utf8_lossy(cut))
}

fn put(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn lock(server: &Mutex<McpClient>) -> Result<std::sync::MutexGuard<'_, McpClient>, OmError> {
    server.lock().map_err(|_| {
        refuse(
            "the shared server's lock is poisoned (a call panicked while it held it)",
            "lock=poisoned",
        )
    })
}

/// The server as the tool executor sees it: every listed tool but the turn
/// tool, with the server's own identity.
pub struct McpShared {
    server: Arc<Mutex<McpClient>>,
    identity: Digest32,
    tools: Vec<ToolId>,
}

impl ToolTransport for McpShared {
    fn identity(&self) -> Digest32 {
        self.identity
    }

    fn tools(&self) -> Vec<ToolId> {
        self.tools.clone()
    }

    fn call(
        &mut self,
        tool: &ToolId,
        arguments: &[u8],
        limits: &CallLimits,
    ) -> Result<TransportReply, OmError> {
        if !self.tools.contains(tool) {
            return Err(refuse(
                "the tool is not one this transport offers (the turn tool is never offered)",
                format!("tool={}/{}", tool.name, tool.schema),
            ));
        }
        lock(&self.server)?.call(tool, arguments, limits)
    }
}

/// The turn source a tool of the shared server serves.
pub struct McpTurnPort {
    server: Arc<Mutex<McpClient>>,
    name: String,
    tool: ToolId,
    limits: CallLimits,
    identity: Digest32,
}

impl McpTurnPort {
    /// The turn tool's name.
    pub fn tool_name(&self) -> &str {
        &self.name
    }

    /// The limits of each call.
    pub fn limits(&self) -> CallLimits {
        self.limits
    }
}

/// Shares `server` between a tool transport and, when `turns_tool` names a
/// tool, a turn port served by that tool. The tool must be listed; it is
/// left out of the transport's tools. `limits` are each turn call's.
pub fn split(
    server: McpClient,
    turns_tool: Option<&str>,
    limits: CallLimits,
) -> Result<(McpShared, Option<McpTurnPort>), OmError> {
    let identity = server.identity();
    let all: Vec<ToolId> = server.listed_tools().iter().map(|t| t.id).collect();
    let turn = match turns_tool {
        None => None,
        Some(name) => {
            let Some(listed) = server.listed_tools().iter().find(|t| t.name == name) else {
                let names: Vec<&str> = server
                    .listed_tools()
                    .iter()
                    .map(|t| t.name.as_str())
                    .collect();
                return Err(refuse(
                    "the turn tool is not in the server's tools/list",
                    format!("tool={name:?}, listed={names:?}"),
                ));
            };
            if limits.wall_millis == 0 || limits.max_output_bytes == 0 {
                return Err(refuse(
                    "a turn call's limits must not be zero",
                    format!(
                        "wall_millis={}, max_output_bytes={}",
                        limits.wall_millis, limits.max_output_bytes
                    ),
                ));
            }
            Some((name.to_string(), listed.id))
        }
    };
    let server = Arc::new(Mutex::new(server));
    let shared = McpShared {
        server: Arc::clone(&server),
        identity,
        tools: all
            .into_iter()
            .filter(|id| turn.as_ref().is_none_or(|(_, t)| t != id))
            .collect(),
    };
    let port = turn.map(|(name, tool)| {
        let mut hasher = Sha256::new();
        put(&mut hasher, TURN_PORT_SCHEME.as_bytes());
        put(&mut hasher, &identity.0);
        put(&mut hasher, name.as_bytes());
        put(&mut hasher, &tool.name.0);
        put(&mut hasher, &tool.schema.0);
        hasher.update(limits.wall_millis.to_le_bytes());
        hasher.update(limits.max_output_bytes.to_le_bytes());
        McpTurnPort {
            server,
            name,
            tool,
            limits,
            identity: Digest32(hasher.finalize().into()),
        }
    });
    Ok((shared, port))
}

/// The arguments of the call for turn `index`: `{"index":N,"reply":"..."}`,
/// canonical compact JSON.
pub fn turn_arguments(index: u32, reply: &str) -> Vec<u8> {
    let mut out = format!("{{\"index\":{index},\"reply\":").into_bytes();
    json::write_string(&mut out, reply);
    out.push(b'}');
    out
}

/// What a returned call's result says, under the contract in the module
/// documentation. `index` is the turn asked for.
pub fn read_answer(index: u32, result: &[u8]) -> Result<TurnAnswer, String> {
    let node = json::parse(result)
        .map_err(|e| format!("the result is not JSON ({}, offset={})", e.what, e.offset))?;
    let Value::Object(members) = &node.value else {
        return Err(format!("the result is {}, not an object", node.kind()));
    };
    // `isError` is absent or false here: the transport answered a returned
    // call. Every member is checked, wherever it stands.
    if let Some(other) = members
        .iter()
        .find(|m| m.key != "content" && !(m.key == "isError" && m.value.as_bool() == Some(false)))
    {
        return Err(format!(
            "the result has the member {:?}; only content is read",
            other.key
        ));
    }
    let items = node
        .get("content")
        .and_then(|m| m.value.as_array())
        .ok_or("the result has no content array")?;
    let [item] = items else {
        return Err(format!(
            "content holds {} items, not exactly one",
            items.len()
        ));
    };
    let Value::Object(fields) = &item.value else {
        return Err(format!(
            "the content item is {}, not an object",
            item.kind()
        ));
    };
    if fields.len() != 2
        || item.get("type").and_then(|m| m.value.as_str()) != Some("text")
        || item.get("text").is_none()
    {
        let keys: Vec<&str> = fields.iter().map(|m| m.key.as_str()).collect();
        return Err(format!(
            "the content item is not exactly {{type: \"text\", text}} (members {keys:?})"
        ));
    }
    let text = item
        .get("text")
        .and_then(|m| m.value.as_str())
        .ok_or("the content item's text is not a string")?;
    if text == TURNS_END {
        return Ok(TurnAnswer::End);
    }
    match text.strip_prefix(TURN_HEADER) {
        Some("") => Err(format!(
            "the answer is the turn header with no turn after it: {}",
            shown(text.as_bytes())
        )),
        Some(turn) => Ok(TurnAnswer::Turn {
            index,
            text: turn.as_bytes().to_vec(),
        }),
        None => Err(format!(
            "the answer is neither {TURN_HEADER:?} and a turn nor {TURNS_END:?}: {}",
            shown(text.as_bytes())
        )),
    }
}

impl TurnPort for McpTurnPort {
    fn identity(&self) -> Digest32 {
        self.identity
    }

    fn next_turn(&mut self, index: u32, reply: &[u8]) -> Result<TurnAnswer, OmError> {
        let tool = &self.name;
        let reply = std::str::from_utf8(reply).map_err(|e| {
            refuse(
                "the yield's reply is not UTF-8, so it cannot be a JSON string",
                format!("tool={tool:?}, index={index}, offset={}", e.valid_up_to()),
            )
        })?;
        let arguments = turn_arguments(index, reply);
        let reply = lock(&self.server)?.call(&self.tool, &arguments, &self.limits)?;
        match reply {
            TransportReply::Returned(raw) => read_answer(index, &raw).map_err(|why| {
                refuse(
                    "the turn tool's answer breaks the contract",
                    format!("tool={tool:?}, index={index}, {why}"),
                )
            }),
            TransportReply::Failed(raw) => Err(refuse(
                "the turn tool answered a failed call (isError or a JSON-RPC error)",
                format!("tool={tool:?}, index={index}, seen={}", shown(&raw)),
            )),
            TransportReply::TimedOut => Err(refuse(
                "the turn tool did not answer before the deadline; the server was killed",
                format!(
                    "tool={tool:?}, index={index}, wall_millis={}",
                    self.limits.wall_millis
                ),
            )),
            TransportReply::OutputLimit => Err(refuse(
                "the turn tool's answer is longer than the output bound",
                format!(
                    "tool={tool:?}, index={index}, max_output_bytes={}",
                    self.limits.max_output_bytes
                ),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text_result(text: &str) -> Vec<u8> {
        let mut out = b"{\"content\":[{\"type\":\"text\",\"text\":".to_vec();
        json::write_string(&mut out, text);
        out.extend_from_slice(b"}]}");
        out
    }

    #[test]
    fn arguments_are_canonical_compact_json() {
        let args = turn_arguments(2, "line one\n\"quoted\"");
        assert_eq!(
            args,
            br#"{"index":2,"reply":"line one\n\"quoted\""}"#.to_vec()
        );
        crate::rpc::check_arguments(&args).unwrap();
        crate::rpc::check_arguments(&turn_arguments(7, "")).unwrap();
    }

    #[test]
    fn a_turn_is_the_bytes_after_the_header() {
        let answer = read_answer(3, &text_result("om-loop turn v1\nnext\nlines")).unwrap();
        assert_eq!(
            answer,
            TurnAnswer::Turn {
                index: 3,
                text: b"next\nlines".to_vec()
            }
        );
    }

    #[test]
    fn the_end_is_exactly_the_end_line() {
        assert_eq!(
            read_answer(2, &text_result(TURNS_END)).unwrap(),
            TurnAnswer::End
        );
        let e = read_answer(2, &text_result("om-loop turns end v1")).unwrap_err();
        assert!(e.contains("neither"), "{e}");
        let e = read_answer(2, &text_result("om-loop turns end v1\nmore")).unwrap_err();
        assert!(e.contains("neither"), "{e}");
    }

    #[test]
    fn malformed_answers_are_refused_by_what_they_are() {
        let e = read_answer(2, &text_result(TURN_HEADER)).unwrap_err();
        assert!(e.contains("no turn after it"), "{e}");
        let e = read_answer(2, &text_result("om-loop turn v2\nx")).unwrap_err();
        assert!(e.contains("neither"), "{e}");
        let e = read_answer(2, b"{\"content\":[]}").unwrap_err();
        assert!(e.contains("0 items"), "{e}");
        let two = br#"{"content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}"#;
        assert!(read_answer(2, two).unwrap_err().contains("2 items"));
        let image = br#"{"content":[{"type":"image","text":"om-loop turns end v1\n"}]}"#;
        assert!(read_answer(2, image)
            .unwrap_err()
            .contains("not exactly {type"));
        let extra =
            br#"{"content":[{"type":"text","text":"om-loop turns end v1\n","annotations":{}}]}"#;
        assert!(read_answer(2, extra)
            .unwrap_err()
            .contains("not exactly {type"));
        let structured =
            br#"{"content":[{"type":"text","text":"om-loop turns end v1\n"}],"structuredContent":{}}"#;
        assert!(read_answer(2, structured)
            .unwrap_err()
            .contains("structuredContent"));
        let not_string = br#"{"content":[{"type":"text","text":7}]}"#;
        assert!(read_answer(2, not_string)
            .unwrap_err()
            .contains("not a string"));
        let flagged =
            br#"{"content":[{"type":"text","text":"om-loop turns end v1\n"}],"isError":false}"#;
        assert_eq!(read_answer(2, flagged).unwrap(), TurnAnswer::End);
        let failed =
            br#"{"content":[{"type":"text","text":"om-loop turns end v1\n"}],"isError":true}"#;
        assert!(read_answer(2, failed).unwrap_err().contains("isError"));
        let after = br#"{"content":[{"type":"text","text":"om-loop turns end v1\n"}],"isError":false,"structuredContent":{}}"#;
        assert!(read_answer(2, after)
            .unwrap_err()
            .contains("structuredContent"));
    }

    #[test]
    fn a_refusal_quotes_at_most_64_bytes() {
        let long = "x".repeat(500);
        let e = read_answer(2, &text_result(&long)).unwrap_err();
        assert!(e.contains(&"x".repeat(SHOWN)), "{e}");
        assert!(!e.contains(&"x".repeat(SHOWN + 1)), "{e}");
    }
}
