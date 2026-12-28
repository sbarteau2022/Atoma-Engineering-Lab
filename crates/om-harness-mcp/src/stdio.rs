//! The MCP stdio client: a pinned child process, a strict handshake, and one
//! tool call at a time under a deadline.
//!
//! Provenance: written in this repository (the harness second batch,
//! 2026-12-13, ONE_MIND.md §3.6 and the §11 log). It answers the audit
//! `evidence/intake/harness/AUDIT-mcp-client.txt` of record IR-C-HAR-01
//! (`sbarteau2022/MetaSuperIntelligenceLabs-GlobalHack-A-thon-SoloDevTrack`
//! at `3a2ceca9f1`); no code of the source is carried.
//!
//! See the crate documentation for the protocol revision, the identity scheme
//! and the stated limits. This module is the implementation; everything it
//! does to the child is in [`McpClient::start`] (spawn) and the private
//! `Session` (reading, writing, killing).

use crate::rpc::{self, Answer, Wait};
use om_harness::ir::harness::{Digest32, ToolId};
use om_harness::{tool_id, CallLimits, ToolTransport, TransportReply};
use om_ir::OmError;
use om_jail::tree;
use om_json::{self as json, Node, Value};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::io::{Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// The protocol revision this client asks for.
pub const PROTOCOL_REQUESTED: &str = "2025-11-25";
/// The protocol revisions this client accepts in the server's `initialize`
/// answer. The newest revision of the specification (2026-07-28) drops
/// `initialize` and is not implemented here.
pub const PROTOCOL_ACCEPTED: [&str; 2] = ["2025-11-25", "2025-06-18"];

/// Hashed first in a stdio executor's identity.
const IDENTITY_SCHEME: &str = "om-harness-mcp-stdio-v1";
/// Hashed first in the digest of a server's `tools/list` results.
pub const TOOLS_LIST_SCHEME: &str = "om-harness-mcp-tools-list-v1";

/// The client name sent in `initialize`.
const CLIENT_NAME: &str = "om-harness-mcp";

const MAX_PAGES: usize = 16;
const MAX_TOOLS: usize = 1024;
const MAX_TOOL_NAME: usize = 128;
const MAX_INFO_TEXT: usize = 256;
/// Bytes of framing allowed on top of a call's output bound before the read
/// is cut off (see the crate documentation).
const OUTPUT_SLACK: u64 = 256;
const CHUNK: usize = 64 * 1024;
const STDERR_KEEP: usize = 4096;
/// How much of it a refusal shows.
const STDERR_SHOWN: usize = 160;
/// Smallest and largest line bound a configuration may name.
pub const MIN_LINE_BYTES: usize = 1024;
pub const MAX_LINE_BYTES: usize = 1 << 30;
/// The longest startup deadline a configuration may name.
pub const MAX_STARTUP_MILLIS: u64 = 3_600_000;

pub(crate) fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.mcp: {what} ({detail})"))
}

/// Stars out every `secret` in `bytes`, also where it is escaped; the length
/// stays.
pub fn cover(bytes: &mut [u8], secret: &str) {
    let mut at = 0;
    while !secret.is_empty() && at < bytes.len() {
        let len = json::spelled(&bytes[at..], secret);
        bytes[at..at + len.unwrap_or(0)].fill(b'*');
        at += len.unwrap_or(1);
    }
}

/// One variable of the child's environment that is given by name: the child
/// gets the value under `key`, and everything else (the executor's identity,
/// `{:?}`, every message) knows only `key` and the name of the variable of
/// this process the value was read from.
///
/// So two runs whose values differ have one identity: a record says which
/// variable was handed on and not what it held.
#[derive(Clone)]
pub struct EnvFrom {
    key: String,
    from: String,
    value: String,
}

impl EnvFrom {
    /// Reads the variable `from` of this process, for the child's `key`. A
    /// variable that is missing, empty or not UTF-8 is refused by its name.
    pub fn read(key: &str, from: &str) -> Result<EnvFrom, OmError> {
        let refuse_it = |what: &str| Err(refuse(what, format!("key={key:?}, variable={from:?}")));
        if from.is_empty() || from.contains(['=', '\0']) {
            return refuse_it("no variable can have the name an environment entry is read from");
        }
        match std::env::var(from) {
            Ok(value) if !value.is_empty() => Ok(EnvFrom {
                key: key.to_string(),
                from: from.to_string(),
                value,
            }),
            Ok(_) => refuse_it("the variable an environment entry is read from is empty"),
            Err(std::env::VarError::NotPresent) => {
                refuse_it("the variable an environment entry is read from is not set")
            }
            Err(std::env::VarError::NotUnicode(_)) => {
                refuse_it("the variable an environment entry is read from is not UTF-8")
            }
        }
    }

    /// The child's name for it.
    pub fn key(&self) -> &str {
        &self.key
    }

    /// The name of the variable of this process it was read from.
    pub fn from(&self) -> &str {
        &self.from
    }
}

impl std::fmt::Debug for EnvFrom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "EnvFrom({:?} from {:?})", self.key, self.from)
    }
}

/// What to run and how. Every field is part of the executor's identity; of
/// `env_from` the names are, and not the values.
#[derive(Clone, Debug)]
pub struct McpConfig {
    /// Absolute path of the server program. Not a symlink; a regular file
    /// with an execute bit.
    pub program: PathBuf,
    /// SHA-256 the program's bytes must have. Checked before the spawn; a
    /// mismatch is a refusal.
    pub program_sha256: Digest32,
    pub args: Vec<String>,
    /// The whole environment of the child. It is cleared first; there is no
    /// inheritance.
    pub env: Vec<(String, String)>,
    /// Variables of the child given by name. A key stands in `env` or here,
    /// once.
    pub env_from: Vec<EnvFrom>,
    /// Absolute path of the child's working directory.
    pub working_dir: PathBuf,
    /// The longest line the server may send, newline excluded. A longer line
    /// is a protocol refusal naming its offset.
    pub max_line_bytes: usize,
    /// The deadline for the whole handshake (spawn to the end of
    /// `tools/list`).
    pub startup_millis: u64,
}

impl McpConfig {
    /// A configuration with no arguments, an empty environment, a one MiB
    /// line bound and a ten second handshake.
    pub fn new(program: PathBuf, program_sha256: Digest32, working_dir: PathBuf) -> McpConfig {
        McpConfig {
            program,
            program_sha256,
            args: Vec::new(),
            env: Vec::new(),
            env_from: Vec::new(),
            working_dir,
            max_line_bytes: 1 << 20,
            startup_millis: 10_000,
        }
    }
}

/// A tool the server listed: its name, the identity a grant must name, and
/// what the listing said of it (the canonical compact form of its
/// `inputSchema`, which `id` hashes, and its `description` if it gave one as
/// a string).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedTool {
    pub name: String,
    pub id: ToolId,
    pub input_schema: Vec<u8>,
    pub description: Option<String>,
}

/// The identity a grant names for the tool called `name` whose `inputSchema`
/// is the JSON document `input_schema`: the canonical compact form of the
/// schema is what the executor hashes, so key order and whitespace in the
/// document do not matter.
pub fn mcp_tool_id(name: &str, input_schema: &[u8]) -> Result<ToolId, OmError> {
    let node = json::parse(input_schema).map_err(|e| {
        refuse(
            "the input schema is not JSON",
            format!("{}, offset={}", e.what, e.offset),
        )
    })?;
    if !node.is_object() {
        return Err(refuse(
            "the input schema is not a JSON object",
            format!("kind={}", node.kind()),
        ));
    }
    let mut canonical = Vec::new();
    json::canonical(&node, input_schema, &mut canonical);
    Ok(tool_id(name.as_bytes(), &canonical))
}

pub(crate) enum Event {
    Chunk(Vec<u8>),
    Eof,
    ReadFailed(String),
    WriteFailed(String),
}

#[derive(Default)]
pub(crate) struct Capture {
    pub(crate) head: Vec<u8>,
    pub(crate) total: u64,
    pub(crate) done: bool,
}

pub(crate) enum Exchange {
    Answered(Answer),
    TimedOut,
    OutputLimit,
}

enum Halt {
    Fault(OmError),
    OutputLimit,
}

struct Line {
    bytes: Vec<u8>,
    stream_offset: u64,
    number: u64,
}

pub(crate) struct Session {
    /// The server and everything it started ([`om_jail::tree`]).
    child: Option<(Child, tree::Tree)>,
    events: Receiver<Event>,
    writer: Option<Sender<Vec<u8>>>,
    stderr: Arc<Mutex<Capture>>,
    pending: Vec<u8>,
    /// Leading bytes of `pending` known to hold no newline, so that a long
    /// line is searched once and not after every read.
    searched: usize,
    /// Bytes of the server's output consumed as whole lines.
    consumed: u64,
    lines: u64,
    next_id: i64,
    max_line_bytes: usize,
    /// Values handed on by name ([`EnvFrom`]): no refusal shows one.
    withheld: Vec<String>,
    /// Why the session ended, once it has.
    ended: Option<String>,
    exit: Option<String>,
}

impl Session {
    fn spawn(config: &McpConfig) -> Result<Session, OmError> {
        let mut command = Command::new(&config.program);
        command
            .args(&config.args)
            .env_clear()
            .envs(config.env.iter().map(|(k, v)| (k, v)))
            .envs(config.env_from.iter().map(|e| (&e.key, &e.value)))
            .current_dir(&config.working_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let (mut child, tree) = tree::start(&mut command).map_err(|e| {
            refuse(
                "the server program could not be started",
                format!("program={}, error={e}", config.program.display()),
            )
        })?;
        let pipes = (child.stdin.take(), child.stdout.take(), child.stderr.take());
        let (events_tx, events) = mpsc::sync_channel::<Event>(16);
        let (writer_tx, writer_rx) = mpsc::channel::<Vec<u8>>();
        let capture = Arc::new(Mutex::new(Capture::default()));
        // From here on every return drops the session, which ends the tree.
        let mut session = Session::new(
            events,
            writer_tx,
            Arc::clone(&capture),
            config.max_line_bytes,
        );
        session.child = Some((child, tree));
        session.withheld = config.env_from.iter().map(|e| e.value.clone()).collect();
        let (Some(mut stdin), Some(mut stdout), Some(mut stderr)) = pipes else {
            return Err(refuse(
                "the child's pipes are missing",
                format!("program={}", config.program.display()),
            ));
        };

        let reader_tx: SyncSender<Event> = events_tx.clone();
        let spawned = thread::Builder::new()
            .name("om-mcp-stdout".to_string())
            .spawn(move || loop {
                let mut buf = vec![0u8; CHUNK];
                match stdout.read(&mut buf) {
                    Ok(0) => {
                        let _ = reader_tx.send(Event::Eof);
                        return;
                    }
                    Ok(n) => {
                        buf.truncate(n);
                        if reader_tx.send(Event::Chunk(buf)).is_err() {
                            return;
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(e) => {
                        let _ = reader_tx.send(Event::ReadFailed(e.to_string()));
                        return;
                    }
                }
            });
        let stderr_capture = Arc::clone(&capture);
        let spawned_err = thread::Builder::new()
            .name("om-mcp-stderr".to_string())
            .spawn(move || {
                let mut buf = [0u8; 4096];
                loop {
                    match stderr.read(&mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            if let Ok(mut c) = stderr_capture.lock() {
                                let room = STDERR_KEEP.saturating_sub(c.head.len());
                                let keep = room.min(n);
                                c.head.extend_from_slice(&buf[..keep]);
                                c.total += n as u64;
                            }
                        }
                    }
                }
                if let Ok(mut c) = stderr_capture.lock() {
                    c.done = true;
                }
            });
        let write_events = events_tx;
        let spawned_w = thread::Builder::new()
            .name("om-mcp-stdin".to_string())
            .spawn(move || {
                while let Ok(bytes) = writer_rx.recv() {
                    let written = stdin.write_all(&bytes).and_then(|()| stdin.flush());
                    if let Err(e) = written {
                        let _ = write_events.send(Event::WriteFailed(e.to_string()));
                        return;
                    }
                }
            });
        if spawned.is_err() || spawned_err.is_err() || spawned_w.is_err() {
            return Err(refuse(
                "a pipe thread could not be started",
                format!("program={}", config.program.display()),
            ));
        }
        Ok(session)
    }

    /// A session over these ends, with no child yet.
    pub(crate) fn new(
        events: Receiver<Event>,
        writer: Sender<Vec<u8>>,
        stderr: Arc<Mutex<Capture>>,
        max_line_bytes: usize,
    ) -> Session {
        Session {
            child: None,
            events,
            writer: Some(writer),
            stderr,
            pending: Vec::new(),
            searched: 0,
            consumed: 0,
            lines: 0,
            next_id: 1,
            max_line_bytes,
            withheld: Vec::new(),
            ended: None,
            exit: None,
        }
    }

    /// Ends the server: waits up to `grace` for it to exit by itself, then
    /// ends its whole tree, which is also what an exited server left running.
    /// Returns how it ended.
    fn end_child(&mut self, grace: Duration) -> String {
        self.writer = None;
        let Some((mut child, mut all)) = self.child.take() else {
            return self
                .exit
                .clone()
                .unwrap_or_else(|| "exit=unknown".to_string());
        };
        let started = Instant::now();
        let mut text = loop {
            match child.try_wait() {
                Ok(Some(status)) => break format!("exit={status}"),
                Ok(None) if started.elapsed() < grace => thread::sleep(Duration::from_millis(2)),
                Ok(None) => break "exit=killed by the harness".to_string(),
                Err(e) => break format!("exit=unknown ({e})"),
            }
        };
        if let Err(why) = all.end(&mut child, tree::END_BOUND) {
            text = format!("{text}, {why}");
        }
        self.exit = Some(text.clone());
        text
    }

    fn stderr_text(&self) -> String {
        // The child is gone or killed, so its stderr ends soon; wait briefly
        // for the capture thread to say so.
        let started = Instant::now();
        loop {
            let done = self.stderr.lock().map(|c| c.done).unwrap_or(true);
            if done || started.elapsed() > Duration::from_millis(100) {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        match self.stderr.lock() {
            Ok(c) => {
                // Covered before the cut, which could leave half a value.
                let head = self.covered(&c.head);
                let head = &head[..head.len().min(STDERR_SHOWN)];
                format!(
                    "stderr_len={}, stderr_complete={}, stderr_head={:?}",
                    c.total,
                    c.done,
                    String::from_utf8_lossy(head)
                )
            }
            Err(_) => "stderr=unreadable".to_string(),
        }
    }

    /// `bytes` with every withheld value starred out, length for length.
    fn covered(&self, bytes: &[u8]) -> Vec<u8> {
        let mut out = bytes.to_vec();
        for value in &self.withheld {
            cover(&mut out, value);
        }
        out
    }

    fn end_quietly(&mut self, why: &str) {
        let how = self.end_child(Duration::ZERO);
        self.ended = Some(format!("{why}, {how}"));
    }

    /// Takes the next whole line out of the buffer, or `None` if there is
    /// none yet. `call_start` is the stream offset at which the current
    /// exchange began; `output_limit` bounds what the exchange may read.
    fn next_line(
        &mut self,
        call_start: u64,
        output_limit: Option<u64>,
    ) -> Result<Option<Line>, Halt> {
        let newline = self.pending[self.searched..]
            .iter()
            .position(|b| *b == b'\n')
            .map(|at| self.searched + at);
        let line_len = newline.unwrap_or(self.pending.len());
        let in_call = self.consumed + self.pending.len() as u64 - call_start;
        let line_over = line_len > self.max_line_bytes;
        let call_limit = output_limit.map(|l| l.saturating_add(OUTPUT_SLACK));
        let call_over = call_limit.is_some_and(|l| in_call > l);
        // With the line bound the lower one, the line is what is wrong. If it
        // is not the lower one, a line past it is past the call's bound too.
        if line_over && (self.max_line_bytes as u64) < call_limit.unwrap_or(u64::MAX) {
            let start = self.consumed;
            let number = self.lines + 1;
            let seen = line_len;
            let max = self.max_line_bytes;
            return Err(Halt::Fault(self.fault(
                Duration::ZERO,
                "the server sent a line longer than the bound",
                format!(
                    "stream_offset={start}, line={number}, seen_bytes={seen}, max_line_bytes={max}"
                ),
            )));
        }
        if call_over {
            return Err(Halt::OutputLimit);
        }
        let Some(at) = newline else {
            self.searched = self.pending.len();
            return Ok(None);
        };
        self.searched = 0;
        let mut bytes: Vec<u8> = self.pending.drain(..=at).collect();
        bytes.pop();
        let line = Line {
            bytes,
            stream_offset: self.consumed,
            number: self.lines + 1,
        };
        self.consumed += at as u64 + 1;
        self.lines += 1;
        Ok(Some(line))
    }

    fn bad_line(&mut self, line: &Line, offset: usize, what: &str) -> OmError {
        self.fault(
            Duration::ZERO,
            &format!("the server sent a line that is not an acceptable JSON-RPC message: {what}"),
            format!(
                "stream_offset={}, line={}, line_offset={offset}, seen={}",
                line.stream_offset + offset as u64,
                line.number,
                json::excerpt(&self.covered(&line.bytes), offset)
            ),
        )
    }
}

/// One connection to a server as the protocol code sees it: a stdio child
/// ([`Session`]) or a Streamable HTTP endpoint ([`crate::http`]). The
/// handshake, the tool list and the reading of a tool result are written
/// once, over this, so both transports keep the same rules.
pub(crate) trait Wire: Send {
    /// The id of the next request.
    fn take_id(&mut self) -> i64;
    /// Sends `request` (whose id is `id`) and reads until the matching
    /// answer, the deadline, or a fault. Any fault, timeout or output-limit
    /// ends the session.
    fn exchange(
        &mut self,
        request: Vec<u8>,
        id: i64,
        deadline: Instant,
        output_limit: Option<u64>,
    ) -> Result<Exchange, OmError>;
    /// Sends a notification, which has no answer, before `deadline`.
    fn send(&mut self, bytes: Vec<u8>, deadline: Instant) -> Result<(), OmError>;
    /// Ends the session because of a protocol fault and returns the refusal.
    fn fault(&mut self, grace: Duration, what: &str, detail: String) -> OmError;
    /// Why the session ended, once it has.
    fn ended(&self) -> Option<&str>;
}

impl Wire for Session {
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
        let call_start = self.consumed;
        self.send(request, deadline)?;
        let mut wait = Wait::new(id);
        loop {
            loop {
                let line = match self.next_line(call_start, output_limit) {
                    Ok(Some(line)) => line,
                    Ok(None) => break,
                    Err(Halt::Fault(e)) => return Err(e),
                    Err(Halt::OutputLimit) => {
                        self.end_quietly("the reply passed the output bound");
                        return Ok(Exchange::OutputLimit);
                    }
                };
                let message = match rpc::classify(&line.bytes) {
                    Ok(m) => m,
                    Err(e) => return Err(self.bad_line(&line, e.offset, &e.what)),
                };
                let place =
                    format_args!("stream_offset={}, line={}", line.stream_offset, line.number);
                if let Err((what, detail)) =
                    wait.take(message, &line.bytes, line.stream_offset, place)
                {
                    return Err(self.fault(Duration::ZERO, what, detail));
                }
            }
            if let Some(mut answer) = wait.answer.take() {
                if answer.is_error {
                    // Quoted in a refusal, there cut short.
                    answer.raw = self.covered(&answer.raw);
                }
                if let Some(limit) = output_limit {
                    if answer.raw.len() as u64 > limit {
                        self.end_quietly("the reply passed the output bound");
                        return Ok(Exchange::OutputLimit);
                    }
                }
                return Ok(Exchange::Answered(answer));
            }
            let now = Instant::now();
            if now >= deadline {
                self.end_quietly("the deadline passed");
                return Ok(Exchange::TimedOut);
            }
            match self.events.recv_timeout(deadline - now) {
                Ok(Event::Chunk(bytes)) => self.pending.extend_from_slice(&bytes),
                Ok(Event::Eof) | Err(RecvTimeoutError::Disconnected) => {
                    let unfinished = self.pending.len();
                    let at = self.consumed + unfinished as u64;
                    return Err(self.fault(
                        Duration::from_millis(500),
                        "the server closed its output before it answered",
                        format!("stream_offset={at}, unfinished_line_bytes={unfinished}, request_id={id}"),
                    ));
                }
                Ok(Event::ReadFailed(e)) => {
                    let at = self.consumed + self.pending.len() as u64;
                    return Err(self.fault(
                        Duration::ZERO,
                        "reading the server's output failed",
                        format!("stream_offset={at}, error={e}"),
                    ));
                }
                Ok(Event::WriteFailed(e)) => {
                    let at = self.consumed + self.pending.len() as u64;
                    return Err(self.fault(
                        Duration::from_millis(500),
                        "writing to the server's input failed",
                        format!("stream_offset={at}, error={e}"),
                    ));
                }
                Err(RecvTimeoutError::Timeout) => {
                    self.end_quietly("the deadline passed");
                    return Ok(Exchange::TimedOut);
                }
            }
        }
    }
    /// The writer thread takes the bytes, so this never waits: the next
    /// exchange holds the deadline.
    fn send(&mut self, bytes: Vec<u8>, _: Instant) -> Result<(), OmError> {
        let sent = match &self.writer {
            Some(writer) => writer.send(bytes).is_ok(),
            None => false,
        };
        if sent {
            Ok(())
        } else {
            Err(self.fault(
                Duration::from_millis(200),
                "the server's input is closed",
                format!(
                    "stream_offset={}",
                    self.consumed + self.pending.len() as u64
                ),
            ))
        }
    }

    fn fault(&mut self, grace: Duration, what: &str, detail: String) -> OmError {
        let exit = self.end_child(grace);
        let stderr = self.stderr_text();
        let text = format!("{what} ({detail}, {exit}, {stderr})");
        let text = String::from_utf8_lossy(&self.covered(text.as_bytes())).into_owned();
        self.ended = Some(text.clone());
        OmError::Refused(format!("harness.mcp: {text}"))
    }

    fn ended(&self) -> Option<&str> {
        self.ended.as_deref()
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // The specification's shutdown: close the server's input, give it a
        // moment, then end it.
        self.end_child(Duration::from_millis(300));
    }
}

/// A running, handshaken MCP server: a child behind pipes
/// ([`McpClient::start`]) or a Streamable HTTP endpoint
/// ([`McpClient::connect_http`]). Implements [`ToolTransport`]; wrap it in
/// [`om_harness::ToolExecutor`].
pub struct McpClient {
    session: Box<dyn Wire>,
    tools: Vec<ListedTool>,
    identity: Digest32,
    protocol: String,
    server_name: String,
    server_version: String,
    tools_digest: Digest32,
}

pub(crate) fn put(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn check_program(config: &McpConfig) -> Result<(), OmError> {
    let path = &config.program;
    if !path.is_absolute() {
        return Err(refuse(
            "the server program path is not absolute",
            format!("program={}", path.display()),
        ));
    }
    if !config.working_dir.is_absolute() {
        return Err(refuse(
            "the working directory is not absolute",
            format!("working_dir={}", config.working_dir.display()),
        ));
    }
    let meta = std::fs::symlink_metadata(path).map_err(|e| {
        refuse(
            "the server program cannot be examined",
            format!("program={}, error={e}", path.display()),
        )
    })?;
    if meta.file_type().is_symlink() {
        return Err(refuse(
            "the server program is a symlink",
            format!("program={}", path.display()),
        ));
    }
    if !meta.is_file() {
        return Err(refuse(
            "the server program is not a regular file",
            format!("program={}", path.display()),
        ));
    }
    if meta.permissions().mode() & 0o111 == 0 {
        return Err(refuse(
            "the server program has no execute bit",
            format!("program={}", path.display()),
        ));
    }
    let found = digest_of(path).map_err(|e| {
        refuse(
            "the server program cannot be read",
            format!("program={}, error={e}", path.display()),
        )
    })?;
    if found != config.program_sha256 {
        return Err(refuse(
            "the server program is not the pinned program",
            format!(
                "program={}, expected_sha256={}, found_sha256={found}",
                path.display(),
                config.program_sha256
            ),
        ));
    }
    Ok(())
}

/// The configuration's bounds, and its environment in the order the identity
/// takes it: the pairs, then the names of what is given by name.
#[allow(clippy::type_complexity)]
fn check_config(
    config: &McpConfig,
) -> Result<(Vec<(String, String)>, Vec<(String, String)>), OmError> {
    if config.max_line_bytes < MIN_LINE_BYTES || config.max_line_bytes > MAX_LINE_BYTES {
        return Err(refuse(
            "max_line_bytes is outside the allowed range",
            format!(
                "max_line_bytes={}, min={MIN_LINE_BYTES}, max={MAX_LINE_BYTES}",
                config.max_line_bytes
            ),
        ));
    }
    if config.startup_millis == 0 || config.startup_millis > MAX_STARTUP_MILLIS {
        return Err(refuse(
            "startup_millis is outside the allowed range",
            format!(
                "startup_millis={}, max={MAX_STARTUP_MILLIS}",
                config.startup_millis
            ),
        ));
    }
    let mut env = config.env.clone();
    env.sort();
    for (at, (key, value)) in env.iter().enumerate() {
        if key.is_empty() || key.contains('=') || key.contains('\0') || value.contains('\0') {
            return Err(refuse(
                "an environment entry cannot be passed to a process",
                format!("key={key:?}"),
            ));
        }
        if at > 0 && env[at - 1].0 == *key {
            return Err(refuse(
                "an environment variable is given twice",
                format!("key={key:?}"),
            ));
        }
    }
    let mut by_name: Vec<(String, String)> = Vec::new();
    for entry in &config.env_from {
        let key = &entry.key;
        if key.is_empty() || key.contains(['=', '\0']) || entry.value.contains('\0') {
            return Err(refuse(
                "an environment entry cannot be passed to a process",
                format!("key={key:?}, variable={:?}", entry.from),
            ));
        }
        if env.iter().chain(&by_name).any(|(k, _)| k == key) {
            return Err(refuse(
                "an environment variable is given twice",
                format!("key={key:?}"),
            ));
        }
        by_name.push((key.clone(), entry.from.clone()));
    }
    by_name.sort();
    for arg in &config.args {
        if arg.contains('\0') {
            return Err(refuse("an argument contains a NUL byte", "arg"));
        }
    }
    Ok((env, by_name))
}

fn tool_name_ok(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_TOOL_NAME
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

pub(crate) struct Handshake {
    pub(crate) protocol: String,
    pub(crate) name: String,
    pub(crate) version: String,
    pub(crate) tools: Vec<ListedTool>,
    pub(crate) tools_digest: Digest32,
}

impl McpClient {
    /// Checks the program against its pinned digest, starts it with a cleared
    /// environment, performs the handshake and reads the tool list. Any
    /// failure ends the child and is a refusal.
    ///
    /// On Linux the server dies with the thread that calls this
    /// ([`om_jail::tree::start`]), so call it from one that lives as long as
    /// the client.
    pub fn start(config: McpConfig) -> Result<McpClient, OmError> {
        let (env, by_name) = check_config(&config)?;
        check_program(&config)?;
        let mut session = Session::spawn(&config)?;
        let deadline = Instant::now() + Duration::from_millis(config.startup_millis);
        let handshake = Self::handshake(&mut session, deadline)?;

        let mut hasher = Sha256::new();
        hasher.update(IDENTITY_SCHEME.as_bytes());
        hasher.update([0u8]);
        hasher.update(config.program_sha256.0);
        put(&mut hasher, config.program.as_os_str().as_encoded_bytes());
        hasher.update((config.args.len() as u64).to_le_bytes());
        for arg in &config.args {
            put(&mut hasher, arg.as_bytes());
        }
        hasher.update((env.len() as u64).to_le_bytes());
        for (key, value) in &env {
            put(&mut hasher, key.as_bytes());
            put(&mut hasher, value.as_bytes());
        }
        put(
            &mut hasher,
            config.working_dir.as_os_str().as_encoded_bytes(),
        );
        put(&mut hasher, handshake.protocol.as_bytes());
        put(&mut hasher, handshake.name.as_bytes());
        put(&mut hasher, handshake.version.as_bytes());
        hasher.update(handshake.tools_digest.0);
        hasher.update((config.max_line_bytes as u64).to_le_bytes());
        // Written only when there is one, so the identity of a server without
        // it is what it was. Every part before it says its own length, so
        // what follows the line bound can be read in one way only.
        if !by_name.is_empty() {
            put(&mut hasher, b"env-from");
            hasher.update((by_name.len() as u64).to_le_bytes());
            for (key, from) in &by_name {
                put(&mut hasher, key.as_bytes());
                put(&mut hasher, from.as_bytes());
            }
        }
        let identity = Digest32(hasher.finalize().into());

        Ok(McpClient {
            session: Box::new(session),
            tools: handshake.tools,
            identity,
            protocol: handshake.protocol,
            server_name: handshake.name,
            server_version: handshake.version,
            tools_digest: handshake.tools_digest,
        })
    }

    /// A client over a wire that is already handshaken (the HTTP edge).
    pub(crate) fn from_parts(
        session: Box<dyn Wire>,
        handshake: Handshake,
        identity: Digest32,
    ) -> McpClient {
        McpClient {
            session,
            tools: handshake.tools,
            identity,
            protocol: handshake.protocol,
            server_name: handshake.name,
            server_version: handshake.version,
            tools_digest: handshake.tools_digest,
        }
    }

    fn expect_answer(
        session: &mut dyn Wire,
        method: &str,
        request: Vec<u8>,
        id: i64,
        deadline: Instant,
    ) -> Result<Answer, OmError> {
        match session.exchange(request, id, deadline, None)? {
            Exchange::Answered(answer) => {
                if answer.is_error {
                    return Err(session.fault(
                        Duration::ZERO,
                        &format!("the server answered {method} with an error"),
                        format!(
                            "stream_offset={}, error={:?}",
                            answer.stream_offset,
                            String::from_utf8_lossy(&answer.raw[..answer.raw.len().min(160)])
                        ),
                    ));
                }
                Ok(answer)
            }
            Exchange::TimedOut => Err(refuse(
                "the server did not answer before the startup deadline",
                format!("method={method}, session={:?}", session.ended()),
            )),
            Exchange::OutputLimit => Err(refuse("the handshake read passed a bound", method)),
        }
    }

    fn parse_answer(session: &mut dyn Wire, answer: &Answer, what: &str) -> Result<Node, OmError> {
        json::parse(&answer.raw).map_err(|e| {
            session.fault(
                Duration::ZERO,
                &format!("the server's {what} is not acceptable JSON"),
                format!(
                    "stream_offset={}, {}, seen={}",
                    answer.stream_offset + e.offset as u64,
                    e.what,
                    json::excerpt(&answer.raw, e.offset)
                ),
            )
        })
    }

    pub(crate) fn handshake(
        session: &mut dyn Wire,
        deadline: Instant,
    ) -> Result<Handshake, OmError> {
        let id = session.take_id();
        let request = rpc::initialize_request(
            id,
            PROTOCOL_REQUESTED,
            CLIENT_NAME,
            env!("CARGO_PKG_VERSION"),
        );
        let answer = Self::expect_answer(session, "initialize", request, id, deadline)?;
        let result = Self::parse_answer(session, &answer, "initialize result")?;
        let shape = |session: &mut dyn Wire, node: &Node, why: String| -> OmError {
            session.fault(
                Duration::ZERO,
                "the server's initialize result is not acceptable",
                format!(
                    "stream_offset={}, {why}",
                    answer.stream_offset + node.start as u64
                ),
            )
        };
        if !result.is_object() {
            return Err(shape(
                session,
                &result,
                format!("the result is {} and not an object", result.kind()),
            ));
        }
        let protocol = match result.get("protocolVersion").map(|m| &m.value) {
            Some(n) => match n.as_str() {
                Some(text) => text.to_string(),
                None => {
                    return Err(shape(
                        session,
                        n,
                        format!("protocolVersion is {} and not a string", n.kind()),
                    ))
                }
            },
            None => {
                return Err(shape(
                    session,
                    &result,
                    "the result has no protocolVersion".to_string(),
                ))
            }
        };
        if !PROTOCOL_ACCEPTED.contains(&protocol.as_str()) {
            return Err(shape(
                session,
                &result,
                format!(
                    "the server chose protocol version {protocol:?}, which this client does not implement (requested={PROTOCOL_REQUESTED}, accepted={PROTOCOL_ACCEPTED:?})"
                ),
            ));
        }
        match result.get("capabilities") {
            Some(c) if c.value.is_object() => {
                if !c.value.get("tools").is_some_and(|t| t.value.is_object()) {
                    return Err(shape(
                        session,
                        &c.value,
                        "the server does not declare the tools capability".to_string(),
                    ));
                }
            }
            _ => {
                return Err(shape(
                    session,
                    &result,
                    "the result has no capabilities object".to_string(),
                ))
            }
        }
        let info = |session: &mut dyn Wire, key: &str| -> Result<String, OmError> {
            let Some(server_info) = result.get("serverInfo").filter(|m| m.value.is_object()) else {
                return Err(shape(
                    session,
                    &result,
                    "the result has no serverInfo object".to_string(),
                ));
            };
            match server_info.value.get(key).and_then(|m| m.value.as_str()) {
                Some(text) if !text.is_empty() && text.len() <= MAX_INFO_TEXT => {
                    Ok(text.to_string())
                }
                _ => Err(shape(
                    session,
                    &server_info.value,
                    format!("serverInfo.{key} is missing, empty, too long or not a string"),
                )),
            }
        };
        let name = info(session, "name")?;
        let version = info(session, "version")?;

        session.send(rpc::initialized_notification(), deadline)?;

        let mut tools: Vec<ListedTool> = Vec::new();
        let mut digest = Sha256::new();
        digest.update(TOOLS_LIST_SCHEME.as_bytes());
        digest.update([0u8]);
        let mut cursor: Option<String> = None;
        let mut seen_cursors: HashSet<String> = HashSet::new();
        let mut pages = 0u64;
        loop {
            if pages as usize >= MAX_PAGES {
                return Err(refuse(
                    "the server's tool list has too many pages",
                    format!("max_pages={MAX_PAGES}"),
                ));
            }
            let id = session.take_id();
            let request = rpc::tools_list_request(id, cursor.as_deref());
            let answer = Self::expect_answer(session, "tools/list", request, id, deadline)?;
            let page = Self::parse_answer(session, &answer, "tools/list result")?;
            pages += 1;
            digest.update((answer.raw.len() as u64).to_le_bytes());
            digest.update(&answer.raw);
            let fail = |session: &mut dyn Wire, at: usize, why: String| -> OmError {
                session.fault(
                    Duration::ZERO,
                    "the server's tools/list result is not acceptable",
                    format!("stream_offset={}, {why}", answer.stream_offset + at as u64),
                )
            };
            let Some(list) = page.get("tools").and_then(|m| m.value.as_array()) else {
                return Err(fail(
                    session,
                    page.start,
                    "the result has no tools array".to_string(),
                ));
            };
            for entry in list {
                let Some(name) = entry
                    .get("name")
                    .and_then(|m| m.value.as_str())
                    .filter(|n| tool_name_ok(n))
                else {
                    return Err(fail(
                        session,
                        entry.start,
                        format!(
                            "a tool has no name of 1 to {MAX_TOOL_NAME} characters from A-Z a-z 0-9 _ - ."
                        ),
                    ));
                };
                let Some(schema) = entry
                    .get("inputSchema")
                    .map(|m| &m.value)
                    .filter(|n| n.is_object())
                else {
                    return Err(fail(
                        session,
                        entry.start,
                        format!("the tool {name:?} has no inputSchema object"),
                    ));
                };
                if tools.iter().any(|t| t.name == name) {
                    return Err(fail(
                        session,
                        entry.start,
                        format!("the tool {name:?} is listed twice"),
                    ));
                }
                if tools.len() >= MAX_TOOLS {
                    return Err(fail(
                        session,
                        entry.start,
                        format!("more than {MAX_TOOLS} tools"),
                    ));
                }
                let mut canonical = Vec::new();
                json::canonical(schema, &answer.raw, &mut canonical);
                let description = entry
                    .get("description")
                    .and_then(|m| m.value.as_str())
                    .map(str::to_string);
                tools.push(ListedTool {
                    name: name.to_string(),
                    id: tool_id(name.as_bytes(), &canonical),
                    input_schema: canonical,
                    description,
                });
            }
            match page.get("nextCursor") {
                None => break,
                Some(next) => match next.value.as_str() {
                    Some(text) if !text.is_empty() => {
                        if !seen_cursors.insert(text.to_string()) {
                            return Err(fail(
                                session,
                                next.value.start,
                                "the cursor repeats".to_string(),
                            ));
                        }
                        cursor = Some(text.to_string());
                    }
                    _ => {
                        return Err(fail(
                            session,
                            next.value.start,
                            "nextCursor is empty or not a string".to_string(),
                        ))
                    }
                },
            }
        }
        digest.update(pages.to_le_bytes());
        Ok(Handshake {
            protocol,
            name,
            version,
            tools,
            tools_digest: Digest32(digest.finalize().into()),
        })
    }

    /// The tools the server listed, with the identity a grant names for each.
    pub fn listed_tools(&self) -> &[ListedTool] {
        &self.tools
    }

    /// The identity of the listed tool called `name`.
    pub fn tool_id_of(&self, name: &str) -> Option<ToolId> {
        self.tools.iter().find(|t| t.name == name).map(|t| t.id)
    }

    pub fn server_name(&self) -> &str {
        &self.server_name
    }

    pub fn server_version(&self) -> &str {
        &self.server_version
    }

    /// The protocol revision the server chose.
    pub fn protocol_version(&self) -> &str {
        &self.protocol
    }

    /// The digest of the `tools/list` results as received.
    pub fn tools_digest(&self) -> Digest32 {
        self.tools_digest
    }

    /// Why the session ended, if it has. An ended session refuses every call.
    pub fn ended(&self) -> Option<&str> {
        self.session.ended()
    }
}

impl ToolTransport for McpClient {
    fn identity(&self) -> Digest32 {
        self.identity
    }

    fn tools(&self) -> Vec<ToolId> {
        self.tools.iter().map(|t| t.id).collect()
    }

    fn call(
        &mut self,
        tool: &ToolId,
        arguments: &[u8],
        limits: &CallLimits,
    ) -> Result<TransportReply, OmError> {
        let Some(listed) = self.tools.iter().find(|t| t.id == *tool) else {
            return Err(refuse(
                "the tool did not appear in the server's tools/list with this name and schema",
                format!("tool={}/{}", tool.name, tool.schema),
            ));
        };
        let name = listed.name.clone();
        rpc::check_arguments(arguments)?;
        let id = self.session.take_id();
        let request = rpc::tools_call_request(id, &name, arguments);
        let deadline = Instant::now() + Duration::from_millis(limits.wall_millis);
        let answer =
            match self
                .session
                .exchange(request, id, deadline, Some(limits.max_output_bytes))?
            {
                Exchange::TimedOut => return Ok(TransportReply::TimedOut),
                Exchange::OutputLimit => return Ok(TransportReply::OutputLimit),
                Exchange::Answered(answer) => answer,
            };
        if answer.is_error {
            // A JSON-RPC error response: a failed call, bytes as received.
            return Ok(TransportReply::Failed(answer.raw));
        }
        let parsed = match json::parse(&answer.raw) {
            Ok(node) => node,
            Err(e) => {
                return Err(self.session.fault(
                    Duration::ZERO,
                    "the server's tool result is not acceptable JSON",
                    format!(
                        "stream_offset={}, {}, seen={}",
                        answer.stream_offset + e.offset as u64,
                        e.what,
                        json::excerpt(&answer.raw, e.offset)
                    ),
                ));
            }
        };
        let shape_error = |what: String, at: usize| -> (String, String) {
            (
                "the server's tool result is not a tool result".to_string(),
                format!("stream_offset={}, {what}", answer.stream_offset + at as u64),
            )
        };
        let verdict: Result<bool, (String, String)> = (|| {
            if !parsed.is_object() {
                return Err(shape_error(
                    format!("the result is {} and not an object", parsed.kind()),
                    parsed.start,
                ));
            }
            match parsed.get("content") {
                Some(c) if matches!(c.value.value, Value::Array(_)) => {}
                Some(c) => {
                    return Err(shape_error(
                        format!("content is {} and not an array", c.value.kind()),
                        c.value.start,
                    ))
                }
                None => {
                    return Err(shape_error(
                        "the result has no content".to_string(),
                        parsed.start,
                    ))
                }
            }
            match parsed.get("isError") {
                None => Ok(false),
                Some(flag) => flag.value.as_bool().ok_or_else(|| {
                    shape_error(
                        format!("isError is {} and not a boolean", flag.value.kind()),
                        flag.value.start,
                    )
                }),
            }
        })();
        match verdict {
            Ok(false) => Ok(TransportReply::Returned(answer.raw)),
            Ok(true) => Ok(TransportReply::Failed(answer.raw)),
            Err((what, detail)) => Err(self.session.fault(Duration::ZERO, &what, detail)),
        }
    }
}

/// Reads `path` and returns its SHA-256, for configuring [`McpConfig`] from a
/// program that is already on disk. The digest a deployment pins should come
/// from the release that was reviewed, not from this function run on the
/// machine that will execute it; this exists for tests and tools.
pub fn file_sha256(path: &Path) -> Result<Digest32, OmError> {
    digest_of(path).map_err(|e| {
        refuse(
            "the file cannot be read",
            format!("path={}, error={e}", path.display()),
        )
    })
}

fn digest_of(path: &Path) -> std::io::Result<Digest32> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; CHUNK];
    loop {
        match file.read(&mut buf)? {
            0 => return Ok(Digest32(hasher.finalize().into())),
            n => hasher.update(&buf[..n]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Ends {
        session: Session,
        events: SyncSender<Event>,
        _written: Receiver<Vec<u8>>,
        stderr: Arc<Mutex<Capture>>,
    }

    fn session(max_line_bytes: usize) -> Ends {
        let (events, events_rx) = mpsc::sync_channel(4);
        let (writer, written) = mpsc::channel();
        let stderr = Arc::new(Mutex::new(Capture {
            done: true,
            ..Capture::default()
        }));
        Ends {
            session: Session::new(events_rx, writer, Arc::clone(&stderr), max_line_bytes),
            events,
            _written: written,
            stderr,
        }
    }

    /// What `next_line` says of `len` bytes with no newline.
    fn read(max_line: usize, len: usize, limit: Option<u64>) -> &'static str {
        let mut ends = session(max_line);
        ends.session.pending = vec![b'a'; len];
        match ends.session.next_line(0, limit) {
            Ok(None) => "more",
            Ok(Some(_)) => "line",
            Err(Halt::Fault(_)) => "long line",
            Err(Halt::OutputLimit) => "output limit",
        }
    }

    #[test]
    fn the_lower_bound_decides_and_each_holds_at_its_limit() {
        let slack = OUTPUT_SLACK as usize;
        assert_eq!(read(2000, 1000 + slack, Some(1000)), "more");
        assert_eq!(read(2000, 1001 + slack, Some(1000)), "output limit");
        assert_eq!(read(1024, 1025, None), "long line");
        // Both passed: the line bound lower, equal, higher.
        assert_eq!(read(1024, 3000, Some(1000)), "long line");
        assert_eq!(read(1000 + slack, 3000, Some(1000)), "output limit");
        assert_eq!(read(2000, 3000, Some(1000)), "output limit");
    }

    #[test]
    fn a_failed_read_or_write_is_named_at_the_offset_reached() {
        for event in [
            Event::ReadFailed("gone".to_string()),
            Event::WriteFailed("gone".to_string()),
        ] {
            let mut ends = session(1024);
            ends.session.consumed = 10;
            ends.session.pending = b"abc".to_vec();
            ends.events.send(event).unwrap();
            let deadline = Instant::now() + Duration::from_secs(10);
            // The call starts at offset 10.
            let e = match ends.session.exchange(Vec::new(), 1, deadline, None) {
                Err(e) => e.to_string(),
                Ok(_) => panic!("accepted"),
            };
            assert!(e.contains("stream_offset=13, error=gone"), "{e}");
        }
    }

    #[test]
    fn a_child_that_exits_within_the_grace_is_not_killed() {
        let mut ends = session(1024);
        let mut command = Command::new("/bin/sh");
        command.args(["-c", "sleep 0.3; exit 7"]);
        ends.session.child = Some(tree::start(&mut command).unwrap());
        let how = ends.session.end_child(Duration::from_secs(20));
        assert_eq!(how, "exit=exit status: 7");
    }

    #[test]
    fn a_stderr_that_never_ends_does_not_hold_the_refusal() {
        let ends = session(1024);
        ends.stderr.lock().unwrap().done = false;
        let session = ends.session;
        let (told, text) = mpsc::channel();
        thread::spawn(move || told.send(session.stderr_text()));
        let text = text.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(text.contains("stderr_complete=false"), "{text}");
    }

    #[test]
    fn the_configuration_bounds_hold_at_their_limits_and_no_nul_passes() {
        let config = || McpConfig::new(PathBuf::from("/p"), Digest32::ZERO, PathBuf::from("/"));
        for (line, startup) in [(MIN_LINE_BYTES, 1), (MAX_LINE_BYTES, MAX_STARTUP_MILLIS)] {
            let mut c = config();
            c.max_line_bytes = line;
            c.startup_millis = startup;
            assert!(check_config(&c).is_ok(), "{line} {startup}");
        }
        for (key, value) in [("A\0", "x"), ("A", "x\0")] {
            let mut c = config();
            c.env = vec![(key.to_string(), value.to_string())];
            let e = check_config(&c).unwrap_err().to_string();
            assert!(e.contains("cannot be passed to a process"), "{e}");
        }
    }
}
