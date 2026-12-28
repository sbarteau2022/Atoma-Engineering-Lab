//! The MCP Streamable HTTP client (contract rules C32 and C33; packet
//! MCP-HTTP, 2026-12-24): the same handshake, tool list and result rules as
//! the stdio client, over one declared URL.
//!
//! Provenance: written in this repository. Read for it: the transport page
//! of the 2025-11-25 revision (`docs/specification/2025-11-25/basic/
//! transports.mdx` of `modelcontextprotocol/modelcontextprotocol`, main,
//! fetched 2026-12-24), and rules C32 and C33 of
//! `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` (PLE-Harness
//! `taskbridge.py` @ `8dc2ff0b39`, read, not carried). `om-ple`'s client of
//! the evaluator's applications speaks the same wire through the evaluator;
//! this one is the agent's own.
//!
//! # What it does
//!
//! - Every JSON-RPC message is one `POST` to the declared URL with
//!   `accept: application/json, text/event-stream`. After `initialize`, the
//!   `mcp-session-id` the server gave (visible ASCII, at most 256 bytes) and
//!   `mcp-protocol-version` (the version the server chose) go on every
//!   request.
//! - A request's answer is `200` with `application/json` (one message) or
//!   `text/event-stream` (events; each event's `data:` lines joined are one
//!   message, an event with no data is a priming event and skipped). The
//!   message whose id is the request's is the answer. A notification's answer
//!   is `202` (or `200`/`204` with no body).
//! - Inside a stream the rules of stdio hold: a server request, a
//!   `notifications/tools/list_changed`, a second response, a response to
//!   another id and more than 64 notifications end the session.
//! - A status of 400 or more ends the session with the status and at most
//!   300 bytes of the body (C32); a `404` after a session id is "the session
//!   expired", which is the same end: there is no restart, as on stdio.
//! - The session is ended by a `DELETE` when the client is dropped (best
//!   effort, one second).
//!
//! # The egress rule (C33)
//!
//! The transport posts to the one URL it was built with and nowhere else:
//! no redirect is followed, nothing the server says names a place to go,
//! and the model never gives a URL to this edge (a tool call carries
//! arguments for the server, not an address). So the declared URLs of a run
//! are its whole MCP egress, and each is in the executor's identity and the
//! run's record. A URL is refused unless it is `https://` (or `http://` to
//! a loopback host), with no user information, no query, no fragment, no
//! `.` or `..` segment, no `%2f`/`%5c`, no backslash and no `;`, at most
//! 2,048 bytes of visible ASCII. This rule is about the MCP edge only: the
//! agent's own internet access is a separate policy (owner, 2026-12-24).
//!
//! # Stated limits
//!
//! - No resumption: a stream that ends before the answer ends the session
//!   (the specification's `Last-Event-ID` GET is not built), and the
//!   standalone GET stream for server messages is not opened.
//! - One request at a time, like stdio.
//! - The transport's bytes go through [`HttpPost`]; the TLS client is the
//!   edge's (`om-hosted`'s, in `om-loop`), so this crate stays free of TLS.

use crate::json;
use crate::rpc::{self, Message};
use crate::stdio::{put, refuse, Answer, Exchange, McpClient, Wire, PROTOCOL_ACCEPTED};
use om_harness::ir::harness::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::net::{IpAddr, ToSocketAddrs};
use std::time::{Duration, Instant};

/// The identity scheme of an HTTP server's executor.
pub const HTTP_IDENTITY_SCHEME: &str = "om-harness-mcp-http-v1";

/// The longest URL accepted.
pub const MAX_URL_BYTES: usize = 2048;

/// The longest session id accepted.
pub const MAX_SESSION_ID: usize = 256;

/// How much of an error body a refusal shows (C32).
const ERROR_BODY_SHOWN: usize = 300;

const MAX_NOTIFICATIONS_PER_ANSWER: usize = 64;

/// Room for SSE framing and other messages beside an answer that is bounded.
const FRAMING_SLACK: usize = 64 * 1024;

const ACCEPT: &str = "application/json, text/event-stream";

/// One HTTP answer as the transport needs it: header names lower case.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpAnswer {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpAnswer {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    }
}

/// Why a request got no answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PostFault {
    /// The answer's body passed `max_body`.
    TooLarge(String),
    /// Anything else: no connection, TLS refused, the time limit, a broken
    /// answer. The text names what.
    Failed(String),
}

/// The bytes on the wire to the one declared URL. `om-loop` gives
/// `om-hosted`'s client; the tests give a server of their own.
pub trait HttpPost: Send {
    /// One `POST` of `body` with the caller's `headers` (lower-case names),
    /// within `timeout`, the answer's body bounded by `max_body`.
    fn post(
        &mut self,
        headers: &[(&str, &str)],
        body: &[u8],
        max_body: usize,
        timeout: Duration,
    ) -> Result<HttpAnswer, PostFault>;
    /// One `DELETE` with `headers`, for the end of a session. Its answer is
    /// not read beyond its status.
    fn delete(&mut self, headers: &[(&str, &str)], timeout: Duration) -> Result<u16, PostFault>;
}

/// What to connect to and how.
#[derive(Clone, Debug)]
pub struct McpHttpConfig {
    /// The server's MCP endpoint, checked by [`check_url`].
    pub url: String,
    /// The longest answer body accepted for any message.
    pub max_message_bytes: usize,
    /// The deadline of the whole handshake (`initialize` to the end of
    /// `tools/list`).
    pub startup_millis: u64,
}

impl McpHttpConfig {
    /// A configuration with a one MiB message bound and a ten second
    /// handshake.
    pub fn new(url: impl Into<String>) -> McpHttpConfig {
        McpHttpConfig {
            url: url.into(),
            max_message_bytes: 1 << 20,
            startup_millis: 10_000,
        }
    }
}

/// The egress rule of C33 for a declared MCP URL (see the module docs),
/// the loopback rule of plain `http://` included, so a caller needs no other
/// check to hold it.
pub fn check_url(url: &str) -> Result<(), OmError> {
    let bad = |why: &str| refuse("the MCP server URL is refused", format!("rule={why}"));
    if url.is_empty() || url.len() > MAX_URL_BYTES {
        return Err(bad("empty or longer than 2048 bytes"));
    }
    if !url.bytes().all(|b| (0x21..0x7f).contains(&b)) {
        return Err(bad("a byte that is not visible ASCII"));
    }
    let (tls, rest) = if let Some(r) = url.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = url.strip_prefix("http://") {
        (false, r)
    } else {
        return Err(bad("the scheme is not https:// or http://"));
    };
    if url.contains(['?', '#']) {
        return Err(bad("a query or a fragment"));
    }
    if url.contains(['\\', ';']) {
        return Err(bad("a backslash or a ';'"));
    }
    let lower = url.to_ascii_lowercase();
    if lower.contains("%2f") || lower.contains("%5c") || lower.contains("%2e") {
        return Err(bad("an encoded '/', '\\' or '.'"));
    }
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, ""),
    };
    if authority.is_empty() || authority.contains('@') {
        return Err(bad("no host, or user information in the URL"));
    }
    if path.split('/').any(|seg| seg == "." || seg == "..") {
        return Err(bad("a '.' or '..' path segment"));
    }
    if !tls && !is_loopback(authority) {
        return Err(bad(
            "http:// to a host that is not loopback; a remote host needs https://",
        ));
    }
    Ok(())
}

/// Whether the authority `HOST[:PORT]` names a loopback host, as
/// `om_hosted::endpoint` decides it: an IP literal in `127.0.0.0/8` or
/// `[::1]`, or `localhost` when every address it resolves to is loopback.
/// An authority whose port is not a number up to 65535 is not.
fn is_loopback(authority: &str) -> bool {
    let (host, port) = match authority.strip_prefix('[') {
        Some(v6) => match v6.split_once(']') {
            Some((host, "")) => (host, None),
            Some((host, rest)) => match rest.strip_prefix(':') {
                Some(port) => (host, Some(port)),
                None => return false,
            },
            None => return false,
        },
        None => match authority.split_once(':') {
            Some((host, port)) => (host, Some(port)),
            None => (authority, None),
        },
    };
    let port = match port.map(str::parse::<u16>) {
        None => 80,
        Some(Ok(port)) => port,
        Some(Err(_)) => return false,
    };
    if host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback()) {
        return true;
    }
    host.eq_ignore_ascii_case("localhost")
        && (host, port).to_socket_addrs().is_ok_and(|addrs| {
            let addrs: Vec<_> = addrs.collect();
            !addrs.is_empty() && addrs.iter().all(|a| a.ip().is_loopback())
        })
}

fn session_id_ok(id: &str) -> bool {
    !id.is_empty() && id.len() <= MAX_SESSION_ID && id.bytes().all(|b| (0x21..0x7f).contains(&b))
}

/// One event of a server-sent event stream that carried a `data` field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SseEvent {
    /// The offset of the event's first line in the body.
    pub start: usize,
    /// The offset just past the last `data:` line of the event.
    pub end: usize,
    /// The event's `data:` lines joined by `\n`; one leading space of each
    /// is dropped, as the specification says.
    pub data: Vec<u8>,
}

/// The events of an SSE body that carry data, in order: the one reader of
/// the stream format for MCP over HTTP, a streamed model reply
/// (`om-harness-model`) and the PLE kit's endpoints (`om-ple`). Lines end in
/// `\n` or `\r\n`; a blank line closes an event; a last event with no blank
/// line after it, as some endpoints end, still counts. `id:`, `event:`,
/// `retry:` and comments carry nothing these clients read.
pub fn sse_events(body: &[u8]) -> Vec<SseEvent> {
    let mut out = Vec::new();
    let mut open: Option<SseEvent> = None;
    let mut start = 0usize;
    let mut at = 0usize;
    for line in body.split_inclusive(|b| *b == b'\n') {
        at += line.len();
        let text = line.strip_suffix(b"\n").unwrap_or(line);
        let text = text.strip_suffix(b"\r").unwrap_or(text);
        if text.is_empty() {
            out.extend(open.take());
            start = at;
        } else if let Some(value) = text.strip_prefix(b"data:") {
            let value = value.strip_prefix(b" ").unwrap_or(value);
            match &mut open {
                Some(e) => {
                    e.data.push(b'\n');
                    e.data.extend_from_slice(value);
                    e.end = at;
                }
                None => {
                    open = Some(SseEvent {
                        start,
                        end: at,
                        data: value.to_vec(),
                    })
                }
            }
        }
    }
    out.extend(open);
    out
}

/// The messages of an SSE body: each event's data with the offset of the
/// event in the body. An event whose data is empty (the specification's
/// priming event: an id and an empty data field) is left out.
pub fn sse_messages(body: &[u8]) -> Vec<(usize, Vec<u8>)> {
    sse_events(body)
        .into_iter()
        .filter(|e| !e.data.is_empty())
        .map(|e| (e.start, e.data))
        .collect()
}

struct HttpWire {
    poster: Box<dyn HttpPost>,
    url: String,
    max_message_bytes: usize,
    session_id: Option<String>,
    protocol: Option<String>,
    next_id: i64,
    /// Body bytes of earlier exchanges, so an offset names one place.
    consumed: u64,
    ended: Option<String>,
}

impl HttpWire {
    fn headers(&self) -> Vec<(&'static str, String)> {
        let mut h = vec![("accept", ACCEPT.to_string())];
        if let Some(id) = &self.session_id {
            h.push(("mcp-session-id", id.clone()));
        }
        if let Some(v) = &self.protocol {
            h.push(("mcp-protocol-version", v.clone()));
        }
        h
    }

    fn end(&mut self, why: &str) {
        self.ended = Some(why.to_string());
    }

    fn status_fault(&mut self, answer: &HttpAnswer, at: u64) -> OmError {
        let shown = &answer.body[..answer.body.len().min(ERROR_BODY_SHOWN)];
        let what = if answer.status == 404 && self.session_id.is_some() {
            "the server's session expired (404 after a session id); it is not restarted"
        } else {
            "the server answered with an error status"
        };
        self.fault(
            Duration::ZERO,
            what,
            format!(
                "stream_offset={at}, status={}, body={:?}",
                answer.status,
                String::from_utf8_lossy(shown)
            ),
        )
    }

    fn post(&mut self, body: &[u8], max_body: usize, deadline: Instant) -> Result<Posted, OmError> {
        let now = Instant::now();
        if now >= deadline {
            return Ok(Posted::TimedOut);
        }
        let owned = self.headers();
        let headers: Vec<(&str, &str)> = owned.iter().map(|(n, v)| (*n, v.as_str())).collect();
        match self.poster.post(&headers, body, max_body, deadline - now) {
            Ok(answer) => Ok(Posted::Answer(answer)),
            Err(_) if Instant::now() >= deadline => Ok(Posted::TimedOut),
            Err(PostFault::TooLarge(text)) => Ok(Posted::TooLarge(text)),
            Err(PostFault::Failed(text)) => Err(self.fault(
                Duration::ZERO,
                "the request to the server failed",
                format!("error={text}"),
            )),
        }
    }
}

enum Posted {
    Answer(HttpAnswer),
    TimedOut,
    TooLarge(String),
}

impl Wire for HttpWire {
    fn take_id(&mut self) -> i64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn exchange(
        &mut self,
        request: Vec<u8>,
        id: i64,
        deadline: Instant,
        output_limit: Option<u64>,
    ) -> Result<Exchange, OmError> {
        if let Some(why) = &self.ended {
            return Err(refuse(
                "the session has ended and is not restarted",
                format!("earlier={why}"),
            ));
        }
        let max_body = match output_limit {
            Some(limit) => (limit as usize)
                .saturating_add(FRAMING_SLACK)
                .min(self.max_message_bytes),
            None => self.max_message_bytes,
        };
        let answer = match self.post(&request, max_body, deadline)? {
            Posted::Answer(a) => a,
            Posted::TimedOut => {
                self.end("the deadline passed");
                return Ok(Exchange::TimedOut);
            }
            // A body past a bounded call's limit is that call's overrun.
            Posted::TooLarge(_) if output_limit.is_some() => {
                self.end("the reply passed the output bound");
                return Ok(Exchange::OutputLimit);
            }
            Posted::TooLarge(text) => {
                let max = self.max_message_bytes;
                return Err(self.fault(
                    Duration::ZERO,
                    "the server's answer passed the message bound",
                    format!("max_message_bytes={max}, error={text}"),
                ));
            }
        };
        let base = self.consumed;
        self.consumed += answer.body.len() as u64;
        if answer.status != 200 {
            if answer.status >= 400 {
                return Err(self.status_fault(&answer, base));
            }
            return Err(self.fault(
                Duration::ZERO,
                "the server answered a request with a status that is not 200",
                format!("stream_offset={base}, status={}", answer.status),
            ));
        }
        if self.session_id.is_none() && self.protocol.is_none() {
            // The answer to `initialize` names the session.
            if let Some(sid) = answer.header("mcp-session-id") {
                if !session_id_ok(sid) {
                    return Err(self.fault(
                        Duration::ZERO,
                        "the server's session id is not 1 to 256 visible ASCII bytes",
                        format!("stream_offset={base}, len={}", sid.len()),
                    ));
                }
                self.session_id = Some(sid.to_string());
            }
        }
        let kind = answer
            .header("content-type")
            .map(|c| c.to_ascii_lowercase())
            .unwrap_or_default();
        let messages: Vec<(usize, Vec<u8>)> = if kind.starts_with("application/json") {
            vec![(0, answer.body.clone())]
        } else if kind.starts_with("text/event-stream") {
            sse_messages(&answer.body)
        } else {
            return Err(self.fault(
                Duration::ZERO,
                "the server's answer is neither application/json nor text/event-stream",
                format!("stream_offset={base}, content_type={kind:?}"),
            ));
        };
        let mut found: Option<Answer> = None;
        let mut notifications = 0usize;
        for (offset, bytes) in &messages {
            let at = base + *offset as u64;
            let message = match rpc::classify(bytes) {
                Ok(m) => m,
                Err(e) => {
                    return Err(self.fault(
                        Duration::ZERO,
                        &format!(
                        "the server sent a message that is not an acceptable JSON-RPC message: {}",
                        e.what
                    ),
                        format!(
                            "stream_offset={at}, message_offset={}, seen={}",
                            e.offset,
                            json::excerpt(bytes, e.offset)
                        ),
                    ))
                }
            };
            match message {
                Message::Response {
                    id: got,
                    is_error,
                    start,
                    end,
                } => {
                    if found.is_some() {
                        return Err(self.fault(
                            Duration::ZERO,
                            "the server sent a second response after the answer",
                            format!("stream_offset={at}, id={got}, answered_id={id}"),
                        ));
                    }
                    if got != id {
                        return Err(self.fault(
                            Duration::ZERO,
                            "the server answered an id that is not the outstanding request",
                            format!("stream_offset={at}, id={got}, expected_id={id}"),
                        ));
                    }
                    found = Some(Answer {
                        is_error,
                        raw: bytes[start..end].to_vec(),
                        stream_offset: at + start as u64,
                    });
                }
                Message::Notification { method } => {
                    notifications += 1;
                    if method == "notifications/tools/list_changed" {
                        return Err(self.fault(
                            Duration::ZERO,
                            "the server's tool list changed during the session",
                            format!("stream_offset={at}, method={method}"),
                        ));
                    }
                    if notifications > MAX_NOTIFICATIONS_PER_ANSWER {
                        return Err(self.fault(
                            Duration::ZERO,
                            "the server sent too many notifications",
                            format!("stream_offset={at}, max={MAX_NOTIFICATIONS_PER_ANSWER}"),
                        ));
                    }
                }
                Message::ServerRequest { method } => {
                    return Err(self.fault(
                        Duration::ZERO,
                        "the server sent a request of its own, which this client does not answer",
                        format!("stream_offset={at}, method={method}"),
                    ));
                }
            }
        }
        let Some(found) = found else {
            return Err(self.fault(
                Duration::ZERO,
                "the server's answer ended without the response (resumption is not built)",
                format!(
                    "stream_offset={base}, request_id={id}, messages={}",
                    messages.len()
                ),
            ));
        };
        if let Some(limit) = output_limit {
            if found.raw.len() as u64 > limit {
                self.end("the reply passed the output bound");
                return Ok(Exchange::OutputLimit);
            }
        }
        if self.protocol.is_none() && !found.is_error {
            // The version the server chose goes on every later request; the
            // handshake checks it again and refuses one it does not accept.
            if let Ok(node) = json::parse(&found.raw) {
                if let Some(v) = node.get("protocolVersion").and_then(|m| m.value.as_str()) {
                    if PROTOCOL_ACCEPTED.contains(&v) {
                        self.protocol = Some(v.to_string());
                    }
                }
            }
        }
        Ok(Exchange::Answered(found))
    }

    fn send(&mut self, bytes: Vec<u8>) -> Result<(), OmError> {
        let deadline = Instant::now() + Duration::from_secs(10);
        let answer =
            match self.post(&bytes, 4096, deadline)? {
                Posted::Answer(a) => a,
                Posted::TimedOut | Posted::TooLarge(_) => return Err(self.fault(
                    Duration::ZERO,
                    "the server did not take a notification in time, or answered it with a body",
                    "timeout=10s, max_body=4096".to_string(),
                )),
            };
        let base = self.consumed;
        self.consumed += answer.body.len() as u64;
        match answer.status {
            202 => Ok(()),
            200 | 204 if answer.body.is_empty() => Ok(()),
            s if s >= 400 => Err(self.status_fault(&answer, base)),
            s => Err(self.fault(
                Duration::ZERO,
                "the server answered a notification with neither 202 nor an empty 200/204",
                format!(
                    "stream_offset={base}, status={s}, body_len={}",
                    answer.body.len()
                ),
            )),
        }
    }

    fn fault(&mut self, _grace: Duration, what: &str, detail: String) -> OmError {
        let text = format!("{what} ({detail}, url={})", self.url);
        self.ended = Some(text.clone());
        OmError::Refused(format!("harness.mcp: {text}"))
    }

    fn ended(&self) -> Option<&str> {
        self.ended.as_deref()
    }
}

impl Drop for HttpWire {
    fn drop(&mut self) {
        if let Some(id) = self.session_id.clone() {
            let mut headers = vec![("mcp-session-id", id.as_str())];
            if let Some(v) = &self.protocol {
                headers.push(("mcp-protocol-version", v.as_str()));
            }
            let _ = self.poster.delete(&headers, Duration::from_secs(1));
        }
    }
}

impl McpClient {
    /// Checks `config.url` by the egress rule, performs the handshake over
    /// `poster` and reads the tool list. Any failure is a refusal.
    pub fn connect_http(
        config: McpHttpConfig,
        poster: Box<dyn HttpPost>,
    ) -> Result<McpClient, OmError> {
        check_url(&config.url)?;
        if config.startup_millis == 0 || config.startup_millis > crate::stdio::MAX_STARTUP_MILLIS {
            return Err(refuse(
                "startup_millis is outside the allowed range",
                format!("startup_millis={}", config.startup_millis),
            ));
        }
        if config.max_message_bytes < crate::stdio::MIN_LINE_BYTES
            || config.max_message_bytes > crate::stdio::MAX_LINE_BYTES
        {
            return Err(refuse(
                "max_message_bytes is outside the allowed range",
                format!("max_message_bytes={}", config.max_message_bytes),
            ));
        }
        let mut wire = HttpWire {
            poster,
            url: config.url.clone(),
            max_message_bytes: config.max_message_bytes,
            session_id: None,
            protocol: None,
            next_id: 1,
            consumed: 0,
            ended: None,
        };
        let deadline = Instant::now() + Duration::from_millis(config.startup_millis);
        let handshake = McpClient::handshake(&mut wire, deadline)?;
        let mut hasher = Sha256::new();
        hasher.update(HTTP_IDENTITY_SCHEME.as_bytes());
        hasher.update([0u8]);
        put(&mut hasher, config.url.as_bytes());
        put(&mut hasher, handshake.protocol.as_bytes());
        put(&mut hasher, handshake.name.as_bytes());
        put(&mut hasher, handshake.version.as_bytes());
        hasher.update(handshake.tools_digest.0);
        hasher.update((config.max_message_bytes as u64).to_le_bytes());
        let identity = Digest32(hasher.finalize().into());
        Ok(McpClient::from_parts(Box::new(wire), handshake, identity))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_egress_rule_refuses_what_c33_names() {
        for ok in [
            "https://mcp.example.com/mcp",
            "https://mcp.example.com",
            "http://127.0.0.1:8080/mcp/v1",
        ] {
            assert!(check_url(ok).is_ok(), "{ok}");
        }
        for bad in [
            "",
            "ftp://x/mcp",
            "https://x/a/../b",
            "https://x/./b",
            "https://x/a%2Fb",
            "https://x/a%5cb",
            "https://x/a%2e%2e/b",
            "https://x/a\\b",
            "https://x/a;b",
            "https://x/mcp?token=1",
            "https://x/mcp#f",
            "https://user:pw@x/mcp",
            "https://x/a b",
            "https:///mcp",
        ] {
            assert!(check_url(bad).is_err(), "{bad:?} passed");
        }
        assert!(check_url(&format!("https://x/{}", "a".repeat(MAX_URL_BYTES))).is_err());
        // The bound itself is allowed, one byte past it is not.
        let at = format!(
            "https://x/{}",
            "a".repeat(MAX_URL_BYTES - "https://x/".len())
        );
        assert_eq!(at.len(), MAX_URL_BYTES);
        assert!(check_url(&at).is_ok());
        assert!(check_url(&format!("{at}a")).is_err());
    }

    #[test]
    fn plain_http_is_allowed_to_a_loopback_host_only() {
        for ok in [
            "http://127.0.0.1:8080/mcp",
            "http://127.3.4.5/mcp",
            "http://[::1]:9/mcp",
            "http://localhost:9/mcp",
        ] {
            assert!(check_url(ok).is_ok(), "{ok}");
        }
        for bad in [
            "http://example.com/mcp",
            "http://10.0.0.2:8080/mcp",
            "http://[::2]:9/mcp",
            "http://127.0.0.1.example.com/mcp",
            "http://127.0.0.1:99999/mcp",
        ] {
            let e = check_url(bad).unwrap_err().to_string();
            assert!(
                e.contains("http:// to a host that is not loopback"),
                "{bad}: {e}"
            );
        }
    }

    #[test]
    fn sse_events_are_joined_and_empty_events_skipped() {
        let body = b"id: 1\r\ndata:\r\n\r\nevent: message\ndata: {\"a\":\ndata: 1}\n\n: comment\ndata: {\"b\":2}";
        let m = sse_messages(body);
        assert_eq!(m.len(), 2, "{m:?}");
        assert_eq!(m[0].1, b"{\"a\":\n1}".to_vec());
        assert_eq!(m[1].1, b"{\"b\":2}".to_vec());
    }

    #[test]
    fn sse_events_keep_empty_data_and_both_offsets() {
        let body = b"id: 1\r\ndata:\r\n\r\nevent: m\ndata: a\ndata: b\n\ndata: c";
        let e = sse_events(body);
        let got: Vec<(usize, usize, &[u8])> = e
            .iter()
            .map(|e| (e.start, e.end, e.data.as_slice()))
            .collect();
        assert_eq!(
            got,
            [
                (0, 14, &b""[..]),
                (16, 41, &b"a\nb"[..]),
                (42, 49, &b"c"[..]),
            ]
        );
        assert_eq!(
            sse_messages(body),
            [(16, b"a\nb".to_vec()), (42, b"c".to_vec())]
        );
    }
}
