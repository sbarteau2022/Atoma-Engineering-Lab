//! One task's connection: the evaluator's WebSocket, version 1 of the serve
//! protocol (`docs/protocol.md` of `google-research/ple` at `40357c9`).
//!
//! Provenance: written in this repository (packet PLE-1, 2026-12-22), from
//! the protocol's document. No source file is carried.
//!
//! One thread owns the socket ([`Session::serve`] starts it); everybody else
//! holds a [`Session`], which hands it frames and waits for the results. The
//! first message must be the task. After that the thread writes what it is
//! given, reads results and matches them to requests by id, and notes a
//! `cancel`.
//!
//! What is always true of a task that was read:
//!
//! - while the connection holds, one `done` is sent: the text the run ended
//!   with ([`Session::finish`]) or, when the evaluator has cancelled and the
//!   run has not ended [`LAST_WORDS_AFTER`] later, the last words the run
//!   left ([`Session::last_words`]). A connection that breaks gets none;
//! - a request never waits past its own limit, and one that is waiting when
//!   the connection ends is told so.
//!
//! No keepalive ping is sent (the protocol asks for none). A frame that is
//! neither a `cancel` nor the result of a request waiting here is dropped.

use crate::deliverables::quoted;
use crate::meter::Meter;
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use om_json::Node;
use std::collections::HashMap;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tungstenite::handshake::server::{ErrorResponse, Request, Response};
use tungstenite::protocol::WebSocketConfig;
use tungstenite::{Message, WebSocket};

/// The protocol's frame bound: 16 MiB either way.
pub const MAX_FRAME: usize = 16 << 20;
/// How long after a `cancel` the last words are sent if the run has not
/// ended by itself. The evaluator waits 10 s.
pub const LAST_WORDS_AFTER: Duration = Duration::from_secs(5);
/// The longest wait of the socket thread for a byte before it looks at what
/// it was given to send.
const TICK: Duration = Duration::from_millis(5);
/// How long the first message may take.
const TASK_WAIT: Duration = Duration::from_secs(60);
/// How long the peer may take to close after `done`.
const CLOSE_WAIT: Duration = Duration::from_secs(5);

/// The part of a file moved by one frame: the evaluator gives and takes at
/// most 10 MB of a file at a time.
const PIECE: usize = 9_000_000;
/// The longest file [`Session::read_whole`] puts together.
const WHOLE: u64 = 100_000_000;

/// The limits the evaluator states with the task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// The time the task has left when its message is sent; `None` is
    /// untimed.
    pub agent_timeout_sec: Option<u64>,
    pub exec_timeout_sec: u64,
    pub max_output_bytes: u64,
    pub max_write_bytes: u64,
}

/// An MCP server of the task, reachable from its container only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct McpServer {
    pub name: String,
    pub url: String,
}

/// The task message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Task {
    pub session: String,
    pub instruction: String,
    pub workdir: String,
    pub limits: Limits,
    pub mcp_servers: Vec<McpServer>,
}

impl Task {
    /// Reads the task message. A required member that is missing or of the
    /// wrong kind is refused by name. `limits.agent_timeout_sec` left out or
    /// null is no time limit; the other limits left out take defaults (600 s a
    /// command, 100,000 bytes of output, 10,000,000 bytes a write).
    /// `mcp_servers` left out or null is no server (as the reference harness
    /// reads it); otherwise it is an array, or the task is refused. An MCP server with a transport other than
    /// `streamable-http` is refused, because no call could reach it.
    pub fn parse(frame: &[u8]) -> Result<Task, String> {
        let root =
            om_json::parse(frame).map_err(|e| format!("the task is not strict JSON: {e}"))?;
        let text = |node: &Node, key: &str| {
            node.get(key)
                .and_then(|m| m.value.as_str())
                .map(str::to_string)
                .ok_or_else(|| format!("the task message has no string `{key}`"))
        };
        if text(&root, "type")? != "task" {
            return Err("the first message is not a task".to_string());
        }
        let protocol = root.get("protocol").and_then(|m| m.value.as_i64());
        if protocol != Some(1) {
            return Err(format!(
                "the task speaks protocol {protocol:?}, this server speaks 1"
            ));
        }
        let limits = root
            .get("limits")
            .map(|m| &m.value)
            .ok_or("the task message has no `limits`")?;
        let count = |key: &str, default: u64| match limits.get(key).map(|m| &m.value) {
            None => Ok(default),
            Some(n) => n
                .as_i64()
                .and_then(|n| u64::try_from(n).ok())
                .filter(|n| *n > 0)
                .ok_or_else(|| format!("limits.{key} is not a positive integer")),
        };
        let agent_timeout_sec = match limits.get("agent_timeout_sec").map(|m| &m.value) {
            None => None,
            Some(n) if n.kind() == "null" => None,
            Some(_) => Some(count("agent_timeout_sec", 1)?),
        };
        let mut mcp_servers = Vec::new();
        if let Some(m) = root.get("mcp_servers").filter(|m| m.value.kind() != "null") {
            let list = m.value.as_array().ok_or_else(|| {
                format!(
                    "the task's `mcp_servers` is a {}, not an array",
                    m.value.kind()
                )
            })?;
            for server in list {
                let name = text(server, "name")?;
                let transport = text(server, "transport")?;
                if transport != "streamable-http" {
                    return Err(format!(
                        "the MCP server {name:?} has the transport {transport:?}, which this server does not speak"
                    ));
                }
                mcp_servers.push(McpServer {
                    name,
                    url: text(server, "url")?,
                });
            }
        }
        Ok(Task {
            session: text(&root, "session")?,
            instruction: text(&root, "instruction")?,
            workdir: text(&root, "workdir")?,
            limits: Limits {
                agent_timeout_sec,
                exec_timeout_sec: count("exec_timeout_sec", 600)?,
                max_output_bytes: count("max_output_bytes", 100_000)?,
                max_write_bytes: count("max_write_bytes", 10_000_000)?,
            },
            mcp_servers,
        })
    }
}

/// How soon a wait sees that its agent was stopped.
pub(crate) const LOOK_EVERY: Duration = Duration::from_millis(200);

/// Why a request has no result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    /// The evaluator answered `ok: false`; its words.
    Refused(String),
    /// No result came within the wait.
    TimedOut,
    /// The connection is over.
    Closed,
    /// The agent that asked was stopped.
    Stopped,
    /// The answer is not what the protocol says it is, or the request is
    /// over the frame bound.
    Protocol(String),
}

impl std::fmt::Display for Fault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Fault::Refused(why) => write!(f, "{why}"),
            Fault::TimedOut => write!(f, "the evaluator gave no answer in time"),
            Fault::Closed => write!(f, "the connection to the evaluator is over"),
            Fault::Stopped => write!(f, "the agent was stopped"),
            Fault::Protocol(why) => write!(f, "{why}"),
        }
    }
}

/// What a command gave.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exec {
    pub exit_code: i64,
    /// stdout and stderr together.
    pub output: String,
    pub truncated: bool,
    pub timed_out: bool,
}

/// What a read gave: at most 10 MB of the file and its whole size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileBytes {
    pub bytes: Vec<u8>,
    pub size: u64,
    pub truncated: bool,
}

/// What an HTTP request made in the task container gave.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpAnswer {
    pub status: u16,
    /// Names lower-cased.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub truncated: bool,
}

impl HttpAnswer {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    }
}

enum Outgoing {
    Request {
        id: String,
        frame: String,
        reply: Sender<Vec<u8>>,
    },
    OneWay(String),
    Done(String),
}

#[derive(Default)]
struct Shared {
    cancelled: AtomicBool,
    closed: AtomicBool,
    ids: AtomicU64,
    reported: AtomicU64,
    lead_prompt: AtomicU64,
    engineering: AtomicBool,
    last_words: Mutex<String>,
}

/// A handle on one task's connection. Clones share it.
#[derive(Clone)]
pub struct Session {
    pub(crate) graph_wire_limit: u64,
    pub(crate) code_index: crate::code::Cache,
    pub(crate) deadline: Option<Instant>,
    out: Sender<Outgoing>,
    shared: Arc<Shared>,
    /// The subagent this handle is for; `None` is the lead.
    child: Option<Arc<str>>,
    /// What that subagent uses. Once it is stopped the handle asks for
    /// nothing more and waits for nothing.
    meter: Option<Arc<Meter>>,
}

/// Builds one JSON object frame.
struct Frame(Vec<u8>);

impl Frame {
    fn new(kind: &str) -> Frame {
        let mut f = Frame(b"{".to_vec());
        f.text("type", kind);
        f
    }

    fn key(&mut self, key: &str) {
        if self.0.len() > 1 {
            self.0.push(b',');
        }
        om_json::write_string(&mut self.0, key);
        self.0.push(b':');
    }

    fn text(&mut self, key: &str, value: &str) -> &mut Frame {
        self.key(key);
        om_json::write_string(&mut self.0, value);
        self
    }

    /// A value that is JSON already: a number, a boolean, an object.
    fn raw(&mut self, key: &str, value: &str) -> &mut Frame {
        self.key(key);
        self.0.extend_from_slice(value.as_bytes());
        self
    }

    fn end(&mut self) -> String {
        self.0.push(b'}');
        String::from_utf8_lossy(&self.0).into_owned()
    }
}

/// Refuses an empty text or one with a NUL here: the evaluator counts either in
/// a command or a path as a malformed frame, and more than 20 end the task.
fn no_nul(what: &str, text: &str) -> Result<(), Fault> {
    if text.is_empty() {
        return Err(Fault::Protocol(format!("the {what} is empty")));
    }
    if text.contains('\0') {
        return Err(Fault::Protocol(format!("the {what} holds a NUL byte")));
    }
    Ok(())
}

/// The most characters of one log message the evaluator keeps
/// (`MAX_LOG_CHARS` in the kit's `protocol.py`).
const LOG_CHARS: usize = 20_000;

/// `text` in parts of at most `most` characters, cut after a line end where
/// one is there. Together they are the text.
fn parts(text: &str, most: usize) -> Vec<&str> {
    let (mut out, mut rest) = (Vec::new(), text);
    while let Some((end, _)) = rest.char_indices().nth(most) {
        let cut = rest[..end].rfind('\n').map_or(end, |at| at + 1);
        out.push(&rest[..cut]);
        rest = &rest[cut..];
    }
    out.push(rest);
    out
}

/// Refuses a handshake made for a web page.
// The signature is the one the handshake calls.
#[allow(clippy::result_large_err)]
fn no_web_page(request: &Request, answer: Response) -> Result<Response, ErrorResponse> {
    if !request.headers().contains_key("origin") {
        return Ok(answer);
    }
    let why = "refused: the handshake names an Origin, and this server takes no connection made for a web page";
    let mut refusal = ErrorResponse::new(Some(why.to_string()));
    *refusal.status_mut() = tungstenite::http::StatusCode::FORBIDDEN;
    Err(refusal)
}

impl Session {
    /// Accepts the WebSocket on `stream`, reads the task and starts the
    /// thread that owns the socket. The thread ends when the task is done or
    /// the connection breaks. A handshake that names an `Origin` is refused
    /// with 403: a browser sends one with every WebSocket, for the page it
    /// acts for, and the kit's client sends none.
    pub fn serve(stream: TcpStream) -> Result<(Session, Task, JoinHandle<()>), String> {
        let _ = stream.set_nodelay(true);
        stream
            .set_read_timeout(Some(TASK_WAIT))
            .and_then(|()| stream.set_write_timeout(Some(TASK_WAIT)))
            .map_err(|e| format!("cannot set the socket's time limits: {e}"))?;
        let config = WebSocketConfig::default()
            .max_message_size(Some(2 * MAX_FRAME))
            .max_frame_size(Some(2 * MAX_FRAME));
        let mut socket = tungstenite::accept_hdr_with_config(stream, no_web_page, Some(config))
            .map_err(|e| format!("the WebSocket handshake failed: {e}"))?;
        let task = loop {
            match socket.read() {
                Ok(Message::Text(text)) => break Task::parse(text.as_str().as_bytes()),
                Ok(Message::Close(_)) => return Err("closed before a task came".to_string()),
                Ok(_) => {}
                Err(e) => return Err(format!("no task came: {e}")),
            }
        };
        let task = match task {
            Ok(task) => task,
            Err(why) => {
                let frame = Frame::new("error").text("message", &why).end();
                let _ = socket.send(Message::text(frame));
                let _ = socket.close(None);
                let _ = socket.flush();
                return Err(why);
            }
        };
        let (out, given) = mpsc::channel();
        let shared = Arc::new(Shared::default());
        let owner = Owner {
            socket,
            given,
            shared: shared.clone(),
            waiting: HashMap::new(),
        };
        let thread = std::thread::spawn(move || owner.run());
        let session = Session {
            graph_wire_limit: task.limits.max_output_bytes.min(8 << 20),
            code_index: Default::default(),
            deadline: None,
            out,
            shared,
            child: None,
            meter: None,
        };
        Ok((session, task, thread))
    }

    /// A handle for the subagent `name`: its log lines say so, and what it
    /// says is never the task's last words.
    pub fn for_child(&self, name: &str) -> Session {
        Session {
            code_index: Default::default(),
            child: Some(name.into()),
            ..self.clone()
        }
    }

    /// This handle for an agent whose use `meter` counts.
    pub fn metered(&self, meter: Arc<Meter>) -> Session {
        Session {
            meter: Some(meter),
            ..self.clone()
        }
    }

    pub fn meter(&self) -> Option<&Meter> {
        self.meter.as_deref()
    }

    fn stopped(&self) -> bool {
        self.meter().is_some_and(Meter::stopped)
    }

    /// The evaluator has said the time is up, the connection is over, or the
    /// agent of this handle was stopped.
    pub fn over(&self) -> bool {
        self.stopped()
            || self.shared.cancelled.load(Ordering::Relaxed)
            || self.shared.closed.load(Ordering::Relaxed)
    }

    fn remaining(&self, limit: Duration) -> Duration {
        self.deadline.map_or(limit, |end| {
            limit.min(end.saturating_duration_since(Instant::now()))
        })
    }

    // A subsecond remainder cannot be expressed on the evaluator wire.
    fn seconds(&self, asked: u64) -> Result<u64, Fault> {
        let left = self.remaining(Duration::from_secs(asked)).as_secs();
        if left == 0 {
            Err(Fault::TimedOut)
        } else {
            Ok(left)
        }
    }

    fn request(&self, mut frame: Frame, wait: Duration) -> Result<(Vec<u8>, Node), Fault> {
        let id = self.shared.ids.fetch_add(1, Ordering::Relaxed).to_string();
        let frame = frame.text("id", &id).end();
        if frame.len() > MAX_FRAME {
            return Err(Fault::Protocol(format!(
                "the request is {} bytes, over the evaluator's bound of {MAX_FRAME}",
                frame.len()
            )));
        }
        if self.remaining(wait).is_zero() {
            return Err(Fault::TimedOut);
        }
        let (reply, answer) = mpsc::channel();
        self.out
            .send(Outgoing::Request { id, frame, reply })
            .map_err(|_| Fault::Closed)?;
        let until = Instant::now() + self.remaining(wait);
        let bytes = loop {
            if self.stopped() {
                return Err(Fault::Stopped);
            }
            let left = until.saturating_duration_since(Instant::now());
            match answer.recv_timeout(left.min(LOOK_EVERY)) {
                Ok(bytes) => break bytes,
                Err(RecvTimeoutError::Disconnected) => return Err(Fault::Closed),
                Err(RecvTimeoutError::Timeout) if left.is_zero() => return Err(Fault::TimedOut),
                Err(RecvTimeoutError::Timeout) => {}
            }
        };
        let node = om_json::parse(&bytes)
            .map_err(|e| Fault::Protocol(format!("a result is not strict JSON: {e}")))?;
        if node.get("ok").and_then(|m| m.value.as_bool()) == Some(false) {
            let why = node.get("error").and_then(|m| m.value.as_str());
            return Err(Fault::Refused(
                why.unwrap_or("the evaluator refused, giving no reason")
                    .to_string(),
            ));
        }
        Ok((bytes, node))
    }

    /// Runs `command` with `bash -c` in the task container.
    pub fn exec(&self, command: &str, timeout_sec: u64) -> Result<Exec, Fault> {
        no_nul("command", command)?;
        let timeout_sec = self.seconds(timeout_sec)?;
        let mut f = Frame::new("exec");
        f.text("command", command)
            .raw("timeout_sec", &timeout_sec.to_string());
        let (_, r) = self.request(f, Duration::from_secs(timeout_sec + 90))?;
        Ok(Exec {
            exit_code: r
                .get("exit_code")
                .and_then(|m| m.value.as_i64())
                .ok_or_else(|| Fault::Protocol("an exec result has no exit_code".to_string()))?,
            output: r
                .get("output")
                .and_then(|m| m.value.as_str())
                .ok_or_else(|| Fault::Protocol("an exec result has no output".to_string()))?
                .to_string(),
            truncated: flag(&r, "truncated"),
            timed_out: flag(&r, "timed_out"),
        })
    }

    pub fn read_file(&self, path: &str) -> Result<FileBytes, Fault> {
        no_nul("path", path)?;
        let mut f = Frame::new("read_file");
        f.text("path", path);
        let (_, r) = self.request(f, Duration::from_secs(180))?;
        let bytes = decoded(&r, "content_b64")?;
        let size = r.get("size").and_then(|m| m.value.as_i64());
        Ok(FileBytes {
            size: size
                .and_then(|n| u64::try_from(n).ok())
                .unwrap_or(bytes.len() as u64),
            truncated: flag(&r, "truncated"),
            bytes,
        })
    }

    /// Reads a whole file, however many reads it takes. A longer one than
    /// [`WHOLE`] comes back cut and says so.
    pub fn read_whole(&self, path: &str) -> Result<FileBytes, Fault> {
        let first = self.read_file(path)?;
        if !first.truncated || first.size > WHOLE {
            return Ok(first);
        }
        let split = format!(
            "d=$(mktemp -d) && split -a 3 -d -b {PIECE} -- {} \"$d/\" && echo \"$d\"",
            quoted(path)
        );
        let ran = self.exec(&split, 120)?;
        let dir = ran.output.trim();
        if ran.exit_code != 0 || !dir.starts_with('/') || dir.contains('\n') {
            return Err(Fault::Refused(format!("it could not be split: {dir}")));
        }
        let pieces = first.size.div_ceil(PIECE as u64);
        let bytes = (0..pieces).try_fold(Vec::new(), |mut whole, n| {
            whole.extend(self.read_file(&format!("{dir}/{n:03}"))?.bytes);
            Ok(whole)
        });
        if let Err(e) = self.exec(&format!("rm -rf -- {}", quoted(dir)), 60) {
            self.log(&format!("om-ple: {dir} was not removed: {e}"));
        }
        let bytes: Vec<u8> = bytes?;
        if bytes.len() as u64 != first.size {
            return Err(Fault::Refused(format!(
                "{} of its {} bytes were read; it was changed meanwhile",
                bytes.len(),
                first.size
            )));
        }
        Ok(FileBytes {
            bytes,
            truncated: false,
            ..first
        })
    }

    /// Writes a whole file (parents are made), a long one in several frames.
    pub fn write_file(&self, path: &str, bytes: &[u8]) -> Result<(), Fault> {
        no_nul("path", path)?;
        let (first, rest) = bytes.split_at(bytes.len().min(PIECE));
        let pieces = std::iter::once(first).chain(rest.chunks(PIECE));
        for (n, piece) in pieces.enumerate() {
            let mut f = Frame::new("write_file");
            f.text("path", path)
                .text("content_b64", &B64.encode(piece))
                .raw("append", if n == 0 { "false" } else { "true" });
            self.request(f, Duration::from_secs(180))?;
        }
        Ok(())
    }

    /// Makes an HTTP POST from inside the task container.
    pub fn post(
        &self,
        url: &str,
        headers: &[(&str, &str)],
        body: &[u8],
        timeout_sec: u64,
    ) -> Result<HttpAnswer, Fault> {
        let mut h = Frame(b"{".to_vec());
        for (name, value) in headers {
            h.text(name, value);
        }
        let timeout_sec = self.seconds(timeout_sec)?;
        let mut f = Frame::new("http");
        f.text("method", "POST")
            .text("url", url)
            .raw("headers", &h.end())
            .text("body_b64", &B64.encode(body))
            .raw("timeout_sec", &timeout_sec.to_string());
        let (_, r) = self.request(f, Duration::from_secs(timeout_sec + 90))?;
        let status = r
            .get("status")
            .and_then(|m| m.value.as_i64())
            .and_then(|n| u16::try_from(n).ok())
            .ok_or_else(|| Fault::Protocol("an http result has no status".to_string()))?;
        let mut names = Vec::new();
        if let Some(members) = r.get("headers").and_then(|m| m.value.as_object()) {
            for m in members {
                if let Some(value) = m.value.as_str() {
                    names.push((m.key.to_ascii_lowercase(), value.to_string()));
                }
            }
        }
        Ok(HttpAnswer {
            status,
            headers: names,
            body: decoded(&r, "body_b64")?,
            truncated: flag(&r, "truncated"),
        })
    }

    /// A line of the run's log. A longer text goes as several, because the
    /// evaluator cuts each at `LOG_CHARS`.
    pub fn log(&self, text: &str) {
        let text = match &self.child {
            Some(name) => format!("[{name}] {text}"),
            None => text.to_string(),
        };
        for part in parts(&text, LOG_CHARS) {
            let _ = self
                .out
                .send(Outgoing::OneWay(Frame::new("log").text("text", part).end()));
        }
    }

    /// Shared by lead, coordinator and children, scoped to this task.
    pub fn reported(&self) -> u64 {
        self.shared.reported.load(Ordering::Relaxed)
    }

    pub fn lead_prompt(&self) -> u64 {
        self.shared.lead_prompt.load(Ordering::Relaxed)
    }

    pub fn start_engineering(&self) {
        self.shared.engineering.store(true, Ordering::Release);
    }

    pub fn engineering(&self) -> bool {
        self.shared.engineering.load(Ordering::Acquire)
    }

    /// The tokens of one model call, as the endpoint reported them.
    pub fn usage(&self, model: &str, input: u64, output: u64, cached: u64) {
        if let Some(meter) = self.meter() {
            meter.reply(output);
        }
        if self.child.is_none() {
            self.shared.lead_prompt.store(input, Ordering::Relaxed);
        }
        self.shared
            .reported
            .fetch_add(input.saturating_add(output), Ordering::Relaxed);
        let mut f = Frame::new("usage");
        f.text("model", model)
            .raw("input_tokens", &input.to_string())
            .raw("output_tokens", &output.to_string())
            .raw("cache_read_tokens", &cached.to_string());
        let _ = self.out.send(Outgoing::OneWay(f.end()));
    }

    /// What `done` says if the time runs out before the run ends.
    pub fn last_words(&self, text: &str) {
        if self.child.is_some() {
            return;
        }
        if let Ok(mut words) = self.shared.last_words.lock() {
            *words = text.to_string();
        }
    }

    /// Ends the task with `text`.
    pub fn finish(&self, text: &str) {
        let _ = self.out.send(Outgoing::Done(done_frame(text)));
    }
}

fn done_frame(text: &str) -> String {
    Frame::new("done").text("final_message", text).end()
}

fn flag(node: &Node, key: &str) -> bool {
    node.get(key).and_then(|m| m.value.as_bool()) == Some(true)
}

fn decoded(node: &Node, key: &str) -> Result<Vec<u8>, Fault> {
    let text = node
        .get(key)
        .and_then(|m| m.value.as_str())
        .ok_or_else(|| Fault::Protocol(format!("a result has no {key}")))?;
    B64.decode(text)
        .map_err(|e| Fault::Protocol(format!("{key} is not base64: {e}")))
}

/// The thread that owns the socket.
struct Owner {
    socket: WebSocket<TcpStream>,
    given: Receiver<Outgoing>,
    shared: Arc<Shared>,
    waiting: HashMap<String, Sender<Vec<u8>>>,
}

impl Owner {
    fn run(mut self) {
        let ended = self.exchange();
        // Whoever waits for a result is told: their sender is dropped.
        self.shared.closed.store(true, Ordering::Relaxed);
        self.waiting.clear();
        if let Err(why) = ended {
            eprintln!("om-ple: the evaluator's connection ended: {why}");
            return;
        }
        let _ = self.socket.close(None);
        let until = Instant::now() + CLOSE_WAIT;
        while Instant::now() < until {
            match self.socket.read() {
                Ok(_) => {}
                Err(e) if idle(&e) => {}
                Err(_) => return,
            }
        }
    }

    /// Runs until `done` is written.
    fn exchange(&mut self) -> Result<(), tungstenite::Error> {
        self.socket.get_ref().set_read_timeout(Some(TICK))?;
        let mut cancelled: Option<Instant> = None;
        loop {
            loop {
                match self.given.try_recv() {
                    Ok(Outgoing::Request { id, frame, reply }) => {
                        self.waiting.insert(id, reply);
                        self.socket.send(Message::text(frame))?;
                    }
                    Ok(Outgoing::OneWay(frame)) => self.socket.send(Message::text(frame))?,
                    Ok(Outgoing::Done(frame)) => return self.socket.send(Message::text(frame)),
                    Err(TryRecvError::Empty) => break,
                    // Every handle is gone and none said how the run ended.
                    Err(TryRecvError::Disconnected) => return self.say_last_words(),
                }
            }
            if cancelled.is_some_and(|at| at.elapsed() >= LAST_WORDS_AFTER) {
                return self.say_last_words();
            }
            match self.socket.read() {
                Ok(Message::Text(text)) => {
                    if self.take(text.as_str()) {
                        cancelled.get_or_insert_with(Instant::now);
                    }
                }
                Ok(_) => {}
                Err(e) if idle(&e) => {}
                Err(e) => return Err(e),
            }
        }
    }

    fn say_last_words(&mut self) -> Result<(), tungstenite::Error> {
        let words = self
            .shared
            .last_words
            .lock()
            .map(|w| w.clone())
            .unwrap_or_default();
        self.socket.send(Message::text(done_frame(&words)))
    }

    /// Hands a result to whoever asked; true when the frame is a cancel.
    fn take(&mut self, text: &str) -> bool {
        let Ok(node) = om_json::parse(text.as_bytes()) else {
            eprintln!("om-ple: a frame that is not strict JSON was dropped");
            return false;
        };
        let of = |key: &str| node.get(key).and_then(|m| m.value.as_str());
        match of("type") {
            Some("cancel") => {
                self.shared.cancelled.store(true, Ordering::Relaxed);
                true
            }
            Some("result") => {
                if let Some(reply) = of("id").and_then(|id| self.waiting.remove(id)) {
                    let _ = reply.send(text.as_bytes().to_vec());
                }
                false
            }
            other => {
                eprintln!("om-ple: a frame of type {other:?} was dropped");
                false
            }
        }
    }
}

/// A read that only ran out of its tick.
fn idle(e: &tungstenite::Error) -> bool {
    matches!(e, tungstenite::Error::Io(io) if matches!(
        io.kind(),
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut | std::io::ErrorKind::Interrupted
    ))
}

#[cfg(test)]
mod tests {
    use super::{parts, Fault, Task};
    use crate::packet::Role;
    use crate::stand;
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    #[test]
    fn a_long_log_goes_in_parts_the_evaluator_keeps_whole() {
        assert_eq!(parts("short", 5), ["short"]);
        assert_eq!(parts("one\ntwo\nthree", 8), ["one\ntwo\n", "three"]);
        assert_eq!(parts("äöüß", 3), ["äöü", "ß"]);
        let long = "a line of the receipt\n".repeat(5000);
        let cut = parts(&long, 20_000);
        assert!(cut.iter().all(|p| p.chars().count() <= 20_000));
        assert_eq!(cut.concat(), long);
    }

    fn task(servers: &str) -> String {
        format!(
            r#"{{"type": "task", "protocol": 1, "session": "s", "instruction": "i",
            "workdir": "/app", "limits": {{}}{servers}}}"#
        )
    }

    #[test]
    fn mcp_servers_left_out_or_null_is_none_and_another_kind_is_refused_by_name() {
        assert!(Task::parse(task("").as_bytes())
            .unwrap()
            .mcp_servers
            .is_empty());
        let null = task(r#", "mcp_servers": null"#);
        assert!(Task::parse(null.as_bytes()).unwrap().mcp_servers.is_empty());
        let one = r#", "mcp_servers": [{"name": "a", "transport": "streamable-http", "url": "http://a"}]"#;
        assert_eq!(
            Task::parse(task(one).as_bytes()).unwrap().mcp_servers.len(),
            1
        );
        for (servers, kind) in [
            (r#", "mcp_servers": {"name": "a"}"#, "object"),
            (r#", "mcp_servers": "a""#, "string"),
            (r#", "mcp_servers": 3"#, "integer"),
        ] {
            let e = Task::parse(task(servers).as_bytes()).unwrap_err();
            assert!(e.contains("`mcp_servers` is a") && e.contains(kind), "{e}");
        }
    }

    #[test]
    fn a_limit_is_a_positive_number_or_the_task_is_refused() {
        let with = |limits: &str| {
            let task = format!(
                r#"{{"type": "task", "protocol": 1, "session": "s", "instruction": "i",
                "workdir": "/app", "limits": {limits}}}"#
            );
            Task::parse(task.as_bytes())
        };
        for (limits, taken) in [
            (r#"{"exec_timeout_sec": 1}"#, true),
            (r#"{"exec_timeout_sec": 0}"#, false),
            (r#"{"exec_timeout_sec": -1}"#, false),
            (r#"{"max_write_bytes": "9"}"#, false),
            (r#"{"agent_timeout_sec": null}"#, true),
            (r#"{"agent_timeout_sec": 0}"#, false),
        ] {
            assert_eq!(with(limits).is_ok(), taken, "{limits}");
        }
        let untimed = with(r#"{"agent_timeout_sec": null}"#).unwrap();
        assert_eq!(untimed.limits.agent_timeout_sec, None);
    }

    /// No request leaves with a byte the shell or a file name cannot hold,
    /// after its deadline, or for an agent that was stopped.
    #[test]
    fn a_request_is_refused_before_it_is_sent() {
        let stand = stand::desk("t");
        let session = stand.desk.session.clone();
        assert!(session.exec("true\0", 5).is_err());
        assert!(session.read_file("a\0").is_err());
        assert!(session.write_file("a\0", b"x").is_err());
        assert!(session.exec("true", 5).is_ok());
        assert!(!session.over());

        let mut late = session.clone();
        late.deadline = Some(Instant::now());
        assert!(matches!(late.exec("true", 5), Err(Fault::TimedOut)));
        assert!(matches!(late.read_file("a"), Err(Fault::TimedOut)));

        let packet = stand.packet("p", Role::Engineer, &[], "");
        let meter = stand
            .desk
            .meters
            .open(&packet, Instant::now() + Duration::from_secs(60));
        let child = session.for_child("p").metered(meter.clone());
        assert!(child.meter().is_some() && !child.over());
        assert!(child.exec("true", 5).is_ok());
        meter.halt("enough", true);
        assert!(child.over() && !session.over());
        assert!(matches!(child.exec("true", 5), Err(Fault::Stopped)));
    }

    /// The connection being over, however it ended, ends the handle's work.
    #[test]
    fn a_cancelled_or_closed_connection_is_over() {
        for closed in [false, true] {
            let stand = stand::desk("t");
            let session = stand.desk.session.clone();
            let shared = &session.shared;
            let flag = if closed {
                &shared.closed
            } else {
                &shared.cancelled
            };
            flag.store(true, Ordering::Relaxed);
            assert!(session.over(), "closed: {closed}");
        }
    }

    /// A cut file is put together again, or refused when the split does not
    /// say cleanly where its pieces are.
    #[test]
    fn a_cut_file_is_read_whole_or_refused() {
        let stand = stand::desk("t");
        let session = stand.desk.session.clone();
        let text = b"0123456789";
        for name in ["part-a", "part-stand-says-failed", "part-stand-says-noisy"] {
            session.write_file(name, text).unwrap();
        }
        let read = session.read_whole("part-a").unwrap();
        assert_eq!((read.bytes.as_slice(), read.truncated), (&text[..], false));
        for name in ["part-stand-says-failed", "part-stand-says-noisy"] {
            let e = session.read_whole(name).unwrap_err();
            assert!(
                matches!(&e, Fault::Refused(why) if why.contains("split")),
                "{name}: {e}"
            );
        }
    }

    /// A request may ask for less time than the margin its answer is given.
    #[test]
    fn a_short_post_is_sent() {
        let stand = stand::desk("t");
        let answer = stand.desk.session.post("http://a.test/", &[], b"", 5);
        assert!(answer.is_err());
    }

    /// With every handle gone and no `done` sent, the evaluator hears the
    /// last words, and a subagent's are never those.
    #[test]
    fn the_last_words_are_said_when_every_handle_is_gone() {
        let stand = stand::desk("t");
        let said = stand.folder.with_extension("done");
        stand.desk.session.last_words("as far as this");
        stand.desk.session.for_child("p").last_words("a part");
        drop(stand);
        let until = Instant::now() + Duration::from_secs(60);
        while !said.exists() && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(20));
        }
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(std::fs::read_to_string(&said).unwrap(), "as far as this");
        let _ = std::fs::remove_file(said);
    }
}
