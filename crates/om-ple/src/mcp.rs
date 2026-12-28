//! The task's own applications: an MCP client over Streamable HTTP whose
//! every request is made from inside the task container ([`Session::post`]).
//!
//! Provenance: written in this repository (packet PLE-1, 2026-12-22). No
//! source file is carried. `om-harness-mcp` holds the stdio client; this one
//! shares its JSON reader and nothing of its transport.
//!
//! JSON-RPC 2.0 by POST: `initialize`, `notifications/initialized`,
//! `tools/list` (every page), `tools/call`. The `Mcp-Session-Id` the server
//! gives and the protocol version it answers go with every later request. A
//! reply is one JSON object or an SSE stream that holds it. A session the
//! server has forgotten (404) is opened again, once a call.

use crate::session::{Fault, HttpAnswer, McpServer, Session};
use om_json::Node;

/// The protocol version asked for.
pub const PROTOCOL: &str = "2025-06-18";
const MAX_PAGES: usize = 64;
const STARTUP_SEC: u64 = 120;

/// One listed tool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct McpTool {
    pub name: String,
    pub description: String,
    /// The `inputSchema`, canonical compact JSON.
    pub schema: String,
}

pub struct McpClient {
    pub(crate) session: Session,
    pub server: McpServer,
    pub tools: Vec<McpTool>,
    /// The server's session id and protocol version, once opened.
    opened: Option<(Option<String>, String)>,
    ids: i64,
}

/// What a `tools/call` gave: the content parts in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Called {
    pub is_error: bool,
    pub parts: Vec<Part>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Part {
    Text(String),
    /// A base64 image and its media type.
    Image {
        media: String,
        data: String,
    },
}

/// The JSON-RPC message in an answer's body that has the id `id`.
fn message(answer: &HttpAnswer, id: i64) -> Result<(Vec<u8>, Node), Fault> {
    let bad = |why: String| Fault::Protocol(format!("the MCP server's reply {why}"));
    if answer.truncated {
        return Err(bad("is over 10 MB and was cut".to_string()));
    }
    let is_it = |n: &Node| n.get("id").and_then(|m| m.value.as_i64()) == Some(id);
    let streamed = answer
        .header("content-type")
        .is_some_and(|ct| ct.to_ascii_lowercase().contains("text/event-stream"));
    if !streamed {
        let node =
            om_json::parse(&answer.body).map_err(|e| bad(format!("is not strict JSON ({e})")))?;
        if !is_it(&node) {
            return Err(bad("answers another request".to_string()));
        }
        return Ok((answer.body.clone(), node));
    }
    for data in crate::stream::events(&answer.body) {
        if let Ok(node) = om_json::parse(&data) {
            if is_it(&node) {
                return Ok((data, node));
            }
        }
    }
    Err(bad("stream holds no answer to the request".to_string()))
}

impl McpClient {
    /// Opens a session with `server` and lists its tools.
    pub fn open(session: Session, server: McpServer) -> Result<McpClient, Fault> {
        let mut client = McpClient {
            session,
            server,
            tools: Vec::new(),
            opened: None,
            ids: 0,
        };
        client.initialize()?;
        client.list()?;
        Ok(client)
    }

    fn post(&mut self, body: &[u8], timeout_sec: u64) -> Result<HttpAnswer, Fault> {
        let mut headers = vec![
            ("Content-Type", "application/json"),
            ("Accept", "application/json, text/event-stream"),
        ];
        if let Some((id, version)) = &self.opened {
            headers.push(("MCP-Protocol-Version", version));
            if let Some(id) = id {
                headers.push(("Mcp-Session-Id", id));
            }
        }
        self.session
            .post(&self.server.url, &headers, body, timeout_sec)
    }

    /// One request; its `result` member, or the server's error in words.
    fn ask(
        &mut self,
        method: &str,
        params: &str,
        timeout_sec: u64,
    ) -> Result<(Vec<u8>, Node, HttpAnswer), Fault> {
        self.ids += 1;
        let id = self.ids;
        let body = format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"method\":\"{method}\",\"params\":{params}}}"
        );
        let mut answer = self.post(body.as_bytes(), timeout_sec)?;
        if answer.status == 404 && self.opened.is_some() {
            self.opened = None;
            self.initialize()?;
            answer = self.post(body.as_bytes(), timeout_sec)?;
        }
        if !(200..300).contains(&answer.status) {
            return Err(Fault::Refused(format!(
                "the MCP server answered HTTP {}: {}",
                answer.status,
                String::from_utf8_lossy(&answer.body[..answer.body.len().min(500)])
            )));
        }
        let (bytes, node) = message(&answer, id)?;
        if let Some(error) = node.get("error") {
            let said = error.value.get("message").and_then(|m| m.value.as_str());
            return Err(Fault::Refused(format!(
                "the MCP server refused: {}",
                said.unwrap_or("no message given")
            )));
        }
        let result = node
            .get("result")
            .ok_or_else(|| Fault::Protocol("an MCP reply has no result".to_string()))?
            .value
            .clone();
        Ok((bytes, result, answer))
    }

    fn initialize(&mut self) -> Result<(), Fault> {
        let params = format!(
            "{{\"protocolVersion\":\"{PROTOCOL}\",\"capabilities\":{{}},\"clientInfo\":{{\"name\":\"om-ple\",\"version\":\"{}\"}}}}",
            env!("CARGO_PKG_VERSION")
        );
        let (_, result, answer) = self.ask("initialize", &params, STARTUP_SEC)?;
        let version = result
            .get("protocolVersion")
            .and_then(|m| m.value.as_str())
            .unwrap_or(PROTOCOL)
            .to_string();
        let id = answer.header("mcp-session-id").map(str::to_string);
        self.opened = Some((id, version));
        self.post(
            b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}",
            STARTUP_SEC,
        )?;
        Ok(())
    }

    fn list(&mut self) -> Result<(), Fault> {
        let mut params = "{}".to_string();
        for _ in 0..MAX_PAGES {
            let (bytes, result, _) = self.ask("tools/list", &params, STARTUP_SEC)?;
            let listed = result
                .get("tools")
                .and_then(|m| m.value.as_array())
                .ok_or_else(|| Fault::Protocol("a tools/list reply has no tools".to_string()))?;
            for tool in listed {
                let Some(name) = tool.get("name").and_then(|m| m.value.as_str()) else {
                    return Err(Fault::Protocol("a listed MCP tool has no name".to_string()));
                };
                let mut schema = Vec::new();
                match tool.get("inputSchema") {
                    Some(m) => om_json::canonical(&m.value, &bytes, &mut schema),
                    None => schema.extend_from_slice(b"{\"type\":\"object\"}"),
                }
                self.tools.push(McpTool {
                    name: name.to_string(),
                    description: tool
                        .get("description")
                        .and_then(|m| m.value.as_str())
                        .unwrap_or("")
                        .to_string(),
                    schema: String::from_utf8_lossy(&schema).into_owned(),
                });
            }
            match result.get("nextCursor").and_then(|m| m.value.as_str()) {
                Some(cursor) => {
                    let mut p = b"{\"cursor\":".to_vec();
                    om_json::write_string(&mut p, cursor);
                    p.push(b'}');
                    params = String::from_utf8_lossy(&p).into_owned();
                }
                None => return Ok(()),
            }
        }
        Err(Fault::Protocol(format!(
            "the MCP server's tool list has more than {MAX_PAGES} pages"
        )))
    }

    /// Encode the typed application operands only at the MCP boundary.
    pub fn call(
        &mut self,
        tool: &str,
        arguments: &om_harness::ir::harness_loop::ArgValue,
        timeout_sec: u64,
    ) -> Result<Called, Fault> {
        let arguments = om_harness_model::wire::render_argument(arguments)
            .map_err(|e| Fault::Protocol(e.to_string()))?;
        let mut params = b"{\"name\":".to_vec();
        om_json::write_string(&mut params, tool);
        let params = format!(
            "{},\"arguments\":{arguments}}}",
            String::from_utf8_lossy(&params)
        );
        let (bytes, result, _) = self.ask("tools/call", &params, timeout_sec)?;
        let mut parts = Vec::new();
        for item in result
            .get("content")
            .and_then(|m| m.value.as_array())
            .unwrap_or(&[])
        {
            let of = |key: &str| {
                item.get(key)
                    .and_then(|m| m.value.as_str())
                    .map(str::to_string)
            };
            parts.push(match (of("type").as_deref(), of("text"), of("data")) {
                (Some("text"), Some(text), _) => Part::Text(text),
                (Some("image"), _, Some(data)) => Part::Image {
                    media: of("mimeType").unwrap_or_else(|| "image/png".to_string()),
                    data,
                },
                // A resource, a link, audio: shown as the JSON it is.
                _ => Part::Text(String::from_utf8_lossy(item.bytes(&bytes)).into_owned()),
            });
        }
        if parts.is_empty() {
            let text = result
                .get("structuredContent")
                .map(|m| m.value.bytes(&bytes));
            parts.push(Part::Text(
                text.map_or("(the tool returned no content)".to_string(), |b| {
                    String::from_utf8_lossy(b).into_owned()
                }),
            ));
        }
        Ok(Called {
            is_error: result.get("isError").and_then(|m| m.value.as_bool()) == Some(true),
            parts,
        })
    }
}
