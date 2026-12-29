//! The editor edge of the harness: `om-loop acp`, an agent of the Agent
//! Client Protocol (ACP, protocol version 1) over stdio, so that an editor
//! that speaks it (Zed first) runs the harness as its agent.
//!
//! Provenance: written in this repository (packet ACP-1, 2026-12-25),
//! against the ACP v1 pages read that day (overview, initialization,
//! session setup, prompt turn, tool calls, content, session modes;
//! agentclientprotocol.com). No code of any ACP library is carried: the
//! messages are read with this repository's one strict JSON reader
//! (`om-json`) and written by [`J`] below, at this edge only. Nothing of
//! the editor's JSON reaches the model or the chain: a prompt becomes the
//! UTF-8 text of a user turn, and that text is what the run records.
//!
//! # How a session maps onto the harness
//!
//! - One ACP session is a folder `SESSIONS/<id>/` and a series of runs in
//!   it, `run-1`, `run-2`, ... Each run is an ordinary `om-loop` run: its
//!   plan, chain, store and `run.txt` are the ones a command-line run
//!   writes, and it replays the same way.
//! - The first prompt is the task (message 1). The run's turn source is the
//!   editor ([`AcpTurns`], plan turn source `Port { name: "acp" }`) and the
//!   plan's turns end by text (`text_yields`): a reply with no tool call
//!   ends the prompt turn (`end_turn`), and the next prompt is the next user
//!   turn of the same run. So a whole chat in the editor is one recorded,
//!   replayable run.
//! - A run that closes (a `finish`, a budget, a cancel) answers the prompt
//!   it was serving with the matching stop reason and a closing message
//!   that names the outcome and the run's folder. A later prompt opens the
//!   next run; it does not carry the earlier run's history (stated limit).
//! - Each process call (the shell) and each executor tool call is shown as
//!   a `tool_call` with its command or arguments, and its output when it
//!   ends. In the mode `ask` the editor is asked first
//!   (`session/request_permission`: allow once, allow for this session
//!   (only where the shell has a jail; any later choice of mode clears
//!   it), reject); in the mode `auto` it is not, and the jail is the limit.
//!   The call is shown in a fence longer than any run of backticks in it,
//!   with control, direction-turning and invisible characters escaped.
//!   `auto` is the default, the owner's choice (2026-12-25 18:41Z, "it
//!   will need shell access"), for jailed commands only (his words of
//!   2026-12-24 are on reading and the network, not on commands that change
//!   his project, so they are not cited as his ruling on this). Without a
//!   jail (`--unjailed-shell`) the only mode is `ask`.
//! - Files in the project that programs outside the jail run or obey (git
//!   hooks and config and the `core.hooksPath` folder, editors' and coding
//!   agents' settings folders, `.mcp.json`, `.envrc`; [`control_files`])
//!   are digested before and after each prompt; a change is named in the
//!   editor and in `edge.log`. Where the walk stops at a bound the session
//!   says so once. That shows a change; it does not prevent one where the
//!   system's jail cannot keep those files read-only (Linux; on a Mac
//!   `om_jail::Jail::keep_control_files` keeps them, `run.txt` says which).
//! - The sessions folder, each session's folder, its prompt files and
//!   `edge.log` are the account's alone (om-private). A session whose
//!   `edge.log` cannot be opened is refused; an answer it cannot record
//!   refuses the call. `run.txt` names the project folder (`work-dir:`).
//! - `session/cancel` sets the run's cancel reading; the loop closes the run
//!   `Cancelled` at its next reading, and the prompt is answered
//!   `cancelled`. A model call in flight is not interrupted (the HTTP edge
//!   has its own wall budget): the cancel lands when it returns.
//! - The run's wall clock does not count the time the run waits for the
//!   next prompt ([`AcpControl`]): a chat left open is not a run spending
//!   its wall budget.
//!
//! # Stated limits
//!
//! - Protocol version 1 only. No `session/load` (`loadSession: false`), no
//!   authentication methods, no client file system or terminal methods
//!   used: the shell runs in the jail on this machine, in the session's
//!   working directory.
//! - The prompt capabilities are the baseline (text and resource links) and
//!   embedded context (`resource` blocks with text). Images and audio are
//!   refused by name (`-32602`).
//! - MCP servers the client lists in `session/new` are not attached; the
//!   session says so once, as an agent message.
//! - Replies are shown whole when the model call returns (the HTTP edge is
//!   non-streaming), not token by token.
//! - A cancel does not stop a command that is running: the prompt is
//!   answered `cancelled` when it ends (live pass 2: `sleep 20` ran out).
//! - The time a permission request waits for the person counts on the
//!   run's wall clock (only the wait for the next prompt is taken off): an
//!   answer given after the run's wall budget finds the run closed.
//! - `edge.log` is the account's own file, appended a line at a time; it
//!   is not hash-chained (the run's own chain is).
//! - A call the person rejects reaches the model as the loop's generic
//!   executor failure, not as a rejection (the reason is in the run's
//!   faults and `edge.log`); a refusal kind of its own is an om-harness
//!   change (ONE_MIND §8.4.70, F-A2).

use om_harness::agent::{TurnAnswer, TurnPort};
use om_harness::ir::harness::{
    Budget, Capability, Command, Digest32, RefusalKind, ToolCall, ToolId,
};
use om_harness::ir::harness_loop::{LoopOutcome, ModelReply, ModelRequest};
use om_harness::{
    sha256, CallLimits, Dispatched, Execution, ModelError, ModelPort, Reading, RunControl, ToolPort,
};
use om_ir::OmError;
use om_json::{Node, Value};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

/// The ACP protocol version this edge speaks.
pub const PROTOCOL_VERSION: i64 = 1;
/// The name the plan gives the editor's turn source.
pub const TURN_PORT_NAME: &[u8] = b"acp";
/// The most bytes of one prompt turn's text (the loop's own bound on a user
/// turn is checked again by the loop).
pub const MAX_PROMPT_BYTES: usize = 1 << 20;
/// The most bytes of a tool's output shown in the editor (the model is
/// shown what the loop shows it, independent of this).
pub const MAX_SHOWN_OUTPUT: usize = 64 * 1024;
/// The most bytes of one JSON-RPC message (one line). A longer line is
/// answered with a parse error and skipped to its end, never buffered whole.
pub const MAX_LINE_BYTES: usize = 4 << 20;

// JSON-RPC 2.0 error codes, and ACP's own for an unknown session.
const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;
const INTERNAL_ERROR: i64 = -32603;
const UNKNOWN_SESSION: i64 = -32002;

// ------------------------------------------------------------ the writer

/// A JSON value to write. Keys are the protocol's own names, so they are
/// static; every string value goes through `om_json::write_string`.
#[derive(Clone, Debug)]
pub enum J {
    Null,
    Bool(bool),
    Int(i64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(&'static str, J)>),
    /// Bytes already JSON, copied verbatim (a request id as the peer wrote
    /// it, which may be a number or a string).
    Raw(Vec<u8>),
}

impl J {
    pub fn str(text: impl Into<String>) -> J {
        J::Str(text.into())
    }

    /// Text from bytes that may not be UTF-8: invalid sequences are shown
    /// as U+FFFD (display only; the record keeps the bytes).
    pub fn lossy(bytes: &[u8]) -> J {
        J::Str(String::from_utf8_lossy(bytes).into_owned())
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        match self {
            J::Null => out.extend_from_slice(b"null"),
            J::Bool(b) => out.extend_from_slice(if *b { b"true" } else { b"false" }),
            J::Int(n) => out.extend_from_slice(n.to_string().as_bytes()),
            J::Str(s) => om_json::write_string(out, s),
            J::Raw(bytes) => out.extend_from_slice(bytes),
            J::Arr(items) => {
                out.push(b'[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    item.write(out);
                }
                out.push(b']');
            }
            J::Obj(members) => {
                out.push(b'{');
                for (i, (key, value)) in members.iter().enumerate() {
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

    pub fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.write(&mut out);
        out
    }
}

fn text_block(text: impl Into<String>) -> J {
    J::Obj(vec![("type", J::str("text")), ("text", J::str(text))])
}

// -------------------------------------------------------------- the wire

/// A message the peer sent: its bytes and the parsed tree over them.
#[derive(Clone, Debug)]
pub struct Message {
    pub bytes: Vec<u8>,
    pub node: Node,
}

impl Message {
    pub fn parse(bytes: Vec<u8>) -> Result<Message, om_json::JsonError> {
        let node = om_json::parse(&bytes)?;
        Ok(Message { bytes, node })
    }

    pub fn member(&self, key: &str) -> Option<&Node> {
        self.node.get(key).map(|m| &m.value)
    }

    /// The bytes of the `id` member as written.
    pub fn id_raw(&self) -> Option<Vec<u8>> {
        self.member("id").map(|n| n.bytes(&self.bytes).to_vec())
    }
}

/// The stdio connection: newline-delimited JSON-RPC 2.0 messages, one per
/// line, written whole under a lock so threads never interleave.
pub struct Wire {
    out: Mutex<Box<dyn Write + Send>>,
    waiting: Mutex<HashMap<i64, mpsc::Sender<Message>>>,
    next: AtomicI64,
    closed: AtomicBool,
}

impl Wire {
    pub fn new(out: Box<dyn Write + Send>) -> Wire {
        Wire {
            out: Mutex::new(out),
            waiting: Mutex::new(HashMap::new()),
            next: AtomicI64::new(1),
            closed: AtomicBool::new(false),
        }
    }

    fn send(&self, message: J) -> Result<(), String> {
        let mut line = message.bytes();
        line.push(b'\n');
        let mut out = self.out.lock().map_err(|_| "the writer lock is poisoned")?;
        out.write_all(&line)
            .and_then(|()| out.flush())
            .map_err(|e| format!("cannot write to the client: {e}"))
    }

    pub fn notify(&self, method: &str, params: J) -> Result<(), String> {
        self.send(J::Obj(vec![
            ("jsonrpc", J::str("2.0")),
            ("method", J::str(method)),
            ("params", params),
        ]))
    }

    pub fn respond(&self, id: &[u8], result: J) -> Result<(), String> {
        self.send(J::Obj(vec![
            ("jsonrpc", J::str("2.0")),
            ("id", J::Raw(id.to_vec())),
            ("result", result),
        ]))
    }

    pub fn respond_error(&self, id: Option<&[u8]>, code: i64, message: &str) -> Result<(), String> {
        self.send(J::Obj(vec![
            ("jsonrpc", J::str("2.0")),
            ("id", id.map_or(J::Null, |i| J::Raw(i.to_vec()))),
            (
                "error",
                J::Obj(vec![("code", J::Int(code)), ("message", J::str(message))]),
            ),
        ]))
    }

    /// A request to the client; blocks until its answer. `Err` when the
    /// connection closed first or the client answered an error.
    pub fn request(&self, method: &str, params: J) -> Result<Message, String> {
        let id = self.next.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = mpsc::channel();
        self.waiting
            .lock()
            .map_err(|_| "the request table lock is poisoned")?
            .insert(id, tx);
        if self.closed.load(Ordering::SeqCst) {
            return Err("the client has closed the connection".to_string());
        }
        self.send(J::Obj(vec![
            ("jsonrpc", J::str("2.0")),
            ("id", J::Int(id)),
            ("method", J::str(method)),
            ("params", params),
        ]))?;
        let answer = rx
            .recv()
            .map_err(|_| format!("{method}: the client closed the connection before answering"))?;
        if let Some(error) = answer.member("error") {
            let words = error
                .get("message")
                .and_then(|m| m.value.as_str())
                .unwrap_or("(no message)");
            return Err(format!("{method}: the client answered an error: {words}"));
        }
        Ok(answer)
    }

    /// Hands an answer to the request that waits for it. `false` when no
    /// request of ours has that id.
    fn deliver(&self, id: i64, message: Message) -> bool {
        let sender = self.waiting.lock().ok().and_then(|mut w| w.remove(&id));
        match sender {
            Some(tx) => tx.send(message).is_ok(),
            None => false,
        }
    }

    /// The input closed: every waiting request is answered with an error.
    fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        if let Ok(mut w) = self.waiting.lock() {
            w.clear();
        }
    }
}

// --------------------------------------------------------- session state

/// The permission mode of a session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// No question per call; the jail is the limit (the default).
    Auto = 0,
    /// Each process and tool call waits for the editor's permission.
    Ask = 1,
}

impl Mode {
    pub fn id(self) -> &'static str {
        match self {
            Mode::Auto => "auto",
            Mode::Ask => "ask",
        }
    }

    pub fn from_id(id: &str) -> Option<Mode> {
        match id {
            "auto" => Some(Mode::Auto),
            "ask" => Some(Mode::Ask),
            _ => None,
        }
    }

    fn of(n: u8) -> Mode {
        if n == 1 {
            Mode::Ask
        } else {
            Mode::Auto
        }
    }
}

fn modes_state(current: Mode, auto_allowed: bool) -> J {
    let mut modes = Vec::new();
    if auto_allowed {
        modes.push(J::Obj(vec![
            ("id", J::str("auto")),
            ("name", J::str("Auto (jailed)")),
            (
                "description",
                J::str("Commands run without asking, inside the shell jail; every call is shown and recorded"),
            ),
        ]));
    }
    modes.push(J::Obj(vec![
        ("id", J::str("ask")),
        ("name", J::str("Ask")),
        (
            "description",
            J::str("Ask before each command or tool call"),
        ),
    ]));
    J::Obj(vec![
        ("currentModeId", J::str(current.id())),
        ("availableModes", J::Arr(modes)),
    ])
}

/// What one session's threads share.
pub struct Shared {
    pub id: String,
    wire: Arc<Wire>,
    mode: AtomicU8,
    cancel: AtomicBool,
    /// "Allow for this session" was chosen in the mode `ask`.
    always: AtomicBool,
    /// Milliseconds the current run has waited for the next prompt.
    idle_millis: AtomicU64,
    calls: AtomicU64,
    turn: Mutex<TurnState>,
    /// `SESSIONS/<id>/edge.log`: what the editor decided outside the run's
    /// chain (permission answers, mode changes, cancels), one line each.
    log: Mutex<Option<std::fs::File>>,
    /// The project folder, resolved once at `session/new`.
    cwd: PathBuf,
    /// The digests of the project's control files when the prompt being
    /// served began (see [`control_files`]).
    watch: Mutex<Option<BTreeMap<String, Digest32>>>,
    /// The shell has a jail. Without one, "allow every call for this
    /// session" is not offered: it would be `auto` without a jail.
    jailed: bool,
    /// The person was told that the control-file walk stopped at its bound.
    stop_told: AtomicBool,
}

struct TurnState {
    /// The id of the `session/prompt` the session is serving, as written.
    pending: Option<Vec<u8>>,
    /// The current run waits in its turn port: the next prompt goes to it.
    accepting: bool,
    /// The sender of the current run's prompts, while it has one.
    prompts: Option<mpsc::Sender<Vec<u8>>>,
}

impl Shared {
    /// Appends `line` to `edge.log`. False when it could not be written:
    /// the caller refuses what the line was to record, and the person is
    /// told once here.
    fn note(&self, line: &str) -> bool {
        let written = match self.log.lock() {
            Ok(mut f) => f
                .as_mut()
                .is_some_and(|f| writeln!(f, "{line}").and_then(|()| f.flush()).is_ok()),
            Err(_) => false,
        };
        if !written {
            eprintln!("om-loop acp: edge.log: cannot write {line:?}");
            self.message(
                "Error: om-loop could not write this session's edge.log, so what you decide here is not recorded; calls that need your answer are refused.",
            );
        }
        written
    }

    fn update(&self, update: J) {
        let params = J::Obj(vec![("sessionId", J::str(&self.id)), ("update", update)]);
        if let Err(why) = self.wire.notify("session/update", params) {
            eprintln!("om-loop acp: {why}");
        }
    }

    fn message(&self, text: impl Into<String>) {
        self.update(J::Obj(vec![
            ("sessionUpdate", J::str("agent_message_chunk")),
            ("content", text_block(text)),
        ]));
    }

    /// Takes the digests of the project's control files as a prompt begins.
    fn watch_begin(&self) {
        let now = control_files(&self.cwd);
        if let Ok(mut w) = self.watch.lock() {
            *w = Some(now);
        }
    }

    /// Compares the control files with the digests taken when the prompt
    /// began and names, in the editor and in `edge.log`, every one that
    /// changed. That shows a change; it does not prevent one (the jail
    /// grants the project folder whole until om-jail keeps such paths
    /// read-only).
    fn watch_end(&self) {
        let before = self.watch.lock().ok().and_then(|mut w| w.take());
        let Some(before) = before else { return };
        let after = control_files(&self.cwd);
        if after.contains_key(WALK_STOPPED) && !self.stop_told.swap(true, Ordering::SeqCst) {
            self.note("control files: walk stopped at its bound");
            self.message(format!(
                "\n\nNote: the check of the project's control files stops after {CONTROL_WALK_LIMIT} entries and {CONTROL_WALK_DEPTH} folders down, and skips `target` and `node_modules`; files beyond that are not checked in this session."
            ));
        }
        let changed = changed_names(&before, &after);
        if changed.is_empty() {
            return;
        }
        self.note(&format!("control files changed: {}", changed.join(", ")));
        let mut text = String::from(
            "\n\n---\nWarning: during this prompt, files in the project that programs outside the jail run or obey changed (git hooks and config, editor and agent settings, .mcp.json, .envrc):\n",
        );
        for name in &changed {
            text.push_str(&format!("- {name}\n"));
        }
        text.push_str("Read them before git, the editor or a shell runs them.");
        self.message(text);
    }

    /// Answers the prompt the session serves, if any.
    fn answer(&self, stop: &str) {
        let pending = self.turn.lock().ok().and_then(|mut t| t.pending.take());
        if let Some(id) = pending {
            self.watch_end();
            let result = J::Obj(vec![("stopReason", J::str(stop))]);
            if let Err(why) = self.wire.respond(&id, result) {
                eprintln!("om-loop acp: {why}");
            }
        }
    }

    fn answer_error(&self, why: &str) {
        let pending = self.turn.lock().ok().and_then(|mut t| t.pending.take());
        if let Some(id) = pending {
            self.watch_end();
            if let Err(e) = self.wire.respond_error(Some(&id), INTERNAL_ERROR, why) {
                eprintln!("om-loop acp: {e}");
            }
        }
    }
}

// ------------------------------------------------------------- the ports

/// The editor as the run's turn source (plan turn source `Port { name:
/// "acp" }`). Asked only after the model yielded a turn: it answers the
/// prompt it was serving `end_turn` and waits for the next one.
pub struct AcpTurns {
    shared: Arc<Shared>,
    prompts: mpsc::Receiver<Vec<u8>>,
}

impl TurnPort for AcpTurns {
    fn identity(&self) -> Digest32 {
        sha256(b"om-harness-model acp turn port v1 (Agent Client Protocol 1)")
    }

    fn next_turn(&mut self, index: u32, _reply: &[u8]) -> Result<TurnAnswer, OmError> {
        // The reply was shown when the model call returned ([`AcpModel`]).
        {
            let mut t = self
                .shared
                .turn
                .lock()
                .map_err(|_| OmError::Refused("acp: the turn lock is poisoned".to_string()))?;
            t.accepting = true;
        }
        self.shared.answer("end_turn");
        let waited = Instant::now();
        let next = self.prompts.recv();
        let idle = u64::try_from(waited.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.shared.idle_millis.fetch_add(idle, Ordering::SeqCst);
        if let Ok(mut t) = self.shared.turn.lock() {
            t.accepting = false;
        }
        match next {
            Ok(text) => Ok(TurnAnswer::Turn { index, text }),
            // The session or the connection closed.
            Err(_) => Ok(TurnAnswer::End),
        }
    }
}

/// The run control of a session's run: the wall clock less the time spent
/// waiting for the editor's next prompt, and the session's cancel.
pub struct AcpControl<C: RunControl> {
    inner: C,
    shared: Arc<Shared>,
}

impl<C: RunControl> RunControl for AcpControl<C> {
    fn read(&mut self) -> Reading {
        let r = self.inner.read();
        Reading {
            elapsed_millis: r
                .elapsed_millis
                .saturating_sub(self.shared.idle_millis.load(Ordering::SeqCst)),
            cancelled: r.cancelled || self.shared.cancel.load(Ordering::SeqCst),
        }
    }

    fn pause(&mut self, millis: u64) {
        self.inner.pause(millis);
    }
}

/// The model port, with each reply shown in the editor when it returns:
/// its reasoning as a thought, its text as the agent's message.
pub struct AcpModel<'a> {
    inner: &'a mut dyn ModelPort,
    shared: Arc<Shared>,
}

impl ModelPort for AcpModel<'_> {
    fn identity(&self) -> Digest32 {
        self.inner.identity()
    }

    fn context_window(&self) -> Option<u32> {
        self.inner.context_window()
    }

    fn complete(
        &mut self,
        request: &ModelRequest,
        wall_millis: u64,
    ) -> Result<ModelReply, ModelError> {
        let reply = self.inner.complete(request, wall_millis)?;
        if let Some(reasoning) = reply.reasoning.as_ref().filter(|r| !r.is_empty()) {
            self.shared.update(J::Obj(vec![
                ("sessionUpdate", J::str("agent_thought_chunk")),
                (
                    "content",
                    J::Obj(vec![
                        ("type", J::str("text")),
                        ("text", J::lossy(reasoning)),
                    ]),
                ),
            ]));
        }
        if !reply.text.is_empty() {
            self.shared.update(J::Obj(vec![
                ("sessionUpdate", J::str("agent_message_chunk")),
                (
                    "content",
                    J::Obj(vec![
                        ("type", J::str("text")),
                        ("text", J::lossy(&reply.text)),
                    ]),
                ),
            ]));
        }
        Ok(reply)
    }

    fn served_id(&self) -> Option<u64> {
        self.inner.served_id()
    }

    fn served_at(&self) -> Option<(Digest32, u64)> {
        self.inner.served_at()
    }
}

/// The tool port, with each dispatched call shown in the editor and, in
/// the mode `ask`, permitted there first. Only calls the loop has already
/// validated and gated reach it; a refused call never runs and is not shown
/// as a tool call (the model is told, and the chain records it).
pub struct AcpTools<'a> {
    inner: &'a mut dyn ToolPort,
    shared: Arc<Shared>,
    names: HashMap<ToolId, String>,
}

enum Verdict {
    Run,
    Refused(&'static str),
}

impl AcpTools<'_> {
    fn begin(&self, title: &str, kind: &str, name: &str, raw: J) -> String {
        let n = self.shared.calls.fetch_add(1, Ordering::SeqCst) + 1;
        let id = format!("call_{n}");
        self.shared.update(J::Obj(vec![
            ("sessionUpdate", J::str("tool_call")),
            ("toolCallId", J::str(&id)),
            ("title", J::str(title)),
            ("name", J::str(name)),
            ("kind", J::str(kind)),
            ("status", J::str("pending")),
            ("rawInput", raw),
        ]));
        id
    }

    /// In the mode `ask`, asks the editor whether call `id` runs. The
    /// request carries the call whole (title, raw input, and the exact text
    /// that runs, control characters made visible), so what the person
    /// allows is what runs.
    fn permit(&self, id: &str, title: &str, raw: J, text: &str) -> Verdict {
        if Mode::of(self.shared.mode.load(Ordering::SeqCst)) == Mode::Auto
            || self.shared.always.load(Ordering::SeqCst)
        {
            return Verdict::Run;
        }
        let params = J::Obj(vec![
            ("sessionId", J::str(&self.shared.id)),
            (
                "toolCall",
                J::Obj(vec![
                    ("toolCallId", J::str(id)),
                    ("title", J::str(title)),
                    ("rawInput", raw),
                    (
                        "content",
                        J::Arr(vec![J::Obj(vec![
                            ("type", J::str("content")),
                            ("content", text_block(fenced(&visible(text)))),
                        ])]),
                    ),
                ]),
            ),
            ("options", J::Arr(self.options())),
        ]);
        let answer = match self
            .shared
            .wire
            .request("session/request_permission", params)
        {
            Ok(a) => a,
            Err(why) => {
                eprintln!("om-loop acp: {why}");
                return Verdict::Refused("the permission request failed");
            }
        };
        let outcome = answer
            .member("result")
            .and_then(|r| r.get("outcome"))
            .map(|m| &m.value);
        let kind = outcome
            .and_then(|o| o.get("outcome"))
            .and_then(|m| m.value.as_str());
        let option = outcome
            .and_then(|o| o.get("optionId"))
            .and_then(|m| m.value.as_str());
        if !self.shared.note(&format!(
            "permission {id}: outcome={kind:?} option={option:?}"
        )) {
            return Verdict::Refused("the session's edge.log could not record the answer");
        }
        match (kind, option) {
            (Some("selected"), Some("allow-once")) => Verdict::Run,
            // Never offered without a jail: there it would be `auto` unjailed.
            (Some("selected"), Some("allow-session")) if !self.shared.jailed => Verdict::Refused(
                "\"allow every call for this session\" is refused: the shell has no jail",
            ),
            (Some("selected"), Some("allow-session")) => {
                self.shared.always.store(true, Ordering::SeqCst);
                Verdict::Run
            }
            (Some("selected"), Some("reject-once")) => {
                Verdict::Refused("the user rejected the call in the editor")
            }
            (Some("cancelled"), _) => {
                self.shared.cancel.store(true, Ordering::SeqCst);
                Verdict::Refused("the prompt turn was cancelled in the editor")
            }
            // An outcome not recognized is never approval (ACP tool calls, Security).
            _ => {
                Verdict::Refused("the editor's answer to the permission request was not recognized")
            }
        }
    }

    /// The answers offered. "Allow every call for this session" only where
    /// the shell has a jail.
    fn options(&self) -> Vec<J> {
        let option = |id: &str, name: &str, kind: &str| {
            J::Obj(vec![
                ("optionId", J::str(id)),
                ("name", J::str(name)),
                ("kind", J::str(kind)),
            ])
        };
        let mut options = vec![option("allow-once", "Allow once", "allow_once")];
        if self.shared.jailed {
            options.push(option(
                "allow-session",
                "Allow every call for this session",
                "allow_always",
            ));
        }
        options.push(option("reject-once", "Reject", "reject_once"));
        options
    }

    fn end(&self, id: &str, dispatched: &Dispatched) {
        let (status, text) = match dispatched {
            Dispatched::Done(Execution { ended, output }) => {
                let ok = matches!(
                    ended,
                    om_harness::ir::harness::Ended::Exited(0)
                        | om_harness::ir::harness::Ended::ToolReturned
                );
                let mut shown =
                    String::from_utf8_lossy(&output[..output.len().min(MAX_SHOWN_OUTPUT)])
                        .into_owned();
                if output.len() > MAX_SHOWN_OUTPUT {
                    shown.push_str(&format!(
                        "\n[{} more bytes not shown here; the run's store has them]",
                        output.len() - MAX_SHOWN_OUTPUT
                    ));
                }
                if !ok {
                    shown.push_str(&format!("\n[{ended:?}]"));
                }
                (if ok { "completed" } else { "failed" }, shown)
            }
            Dispatched::Failed(e) => ("failed", e.to_string()),
        };
        self.shared.update(J::Obj(vec![
            ("sessionUpdate", J::str("tool_call_update")),
            ("toolCallId", J::str(id)),
            ("status", J::str(status)),
            (
                "content",
                J::Arr(vec![J::Obj(vec![
                    ("type", J::str("content")),
                    ("content", text_block(fenced(&visible(&text)))),
                ])]),
            ),
        ]));
    }

    fn refused(&self, id: &str, why: &'static str) -> Dispatched {
        let d = Dispatched::Failed(OmError::Refused(format!("acp: {why}")));
        self.end(id, &d);
        d
    }

    fn running(&self, id: &str) {
        self.shared.update(J::Obj(vec![
            ("sessionUpdate", J::str("tool_call_update")),
            ("toolCallId", J::str(id)),
            ("status", J::str("in_progress")),
        ]));
    }
}

/// The script of a shell call (`/bin/bash -o pipefail -c SCRIPT`), or the
/// whole argument vector when it has another form.
pub fn command_text(command: &Command) -> String {
    let script = command
        .args
        .last()
        .filter(|_| command.args.len() >= 2 && command.args[command.args.len() - 2] == b"-c");
    match script {
        Some(s) => String::from_utf8_lossy(s).into_owned(),
        None => {
            let mut words = vec![String::from_utf8_lossy(&command.program).into_owned()];
            words.extend(
                command
                    .args
                    .iter()
                    .map(|a| String::from_utf8_lossy(a).into_owned()),
            );
            words.join(" ")
        }
    }
}

fn title_of(text: &str) -> String {
    let first = text
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("")
        .trim();
    let first = visible(first);
    let first = first.as_str();
    let mut title: String = first.chars().take(100).collect();
    if first.chars().count() > 100 || text.lines().filter(|l| !l.trim().is_empty()).count() > 1 {
        title.push_str(" …");
    }
    if title.is_empty() {
        "shell".to_string()
    } else {
        title
    }
}

impl ToolPort for AcpTools<'_> {
    fn resolve_tool(&mut self, grant: &Capability) -> Result<Digest32, RefusalKind> {
        self.inner.resolve_tool(grant)
    }

    fn resolve_process(&mut self) -> Result<Digest32, RefusalKind> {
        self.inner.resolve_process()
    }

    fn call_tool(
        &mut self,
        executor: Digest32,
        call: &ToolCall,
        limits: &CallLimits,
    ) -> Dispatched {
        let name = self
            .names
            .get(&call.tool)
            .cloned()
            .unwrap_or_else(|| "tool".to_string());
        let args = String::from_utf8_lossy(&call.args).into_owned();
        let title = format!("{name}: {}", title_of(&args));
        let raw = J::Obj(vec![("arguments", J::str(&args))]);
        let id = self.begin(&title, "other", &name, raw.clone());
        if let Verdict::Refused(why) = self.permit(&id, &title, raw, &args) {
            return self.refused(&id, why);
        }
        self.running(&id);
        let d = self.inner.call_tool(executor, call, limits);
        self.end(&id, &d);
        d
    }

    fn call_process(&mut self, command: &Command, budget: &Budget) -> Dispatched {
        let text = command_text(command);
        let title = title_of(&text);
        let raw = J::Obj(vec![("command", J::str(&text))]);
        let id = self.begin(&title, "execute", "shell", raw.clone());
        if let Verdict::Refused(why) = self.permit(&id, &title, raw, &text) {
            return self.refused(&id, why);
        }
        self.running(&id);
        let d = self.inner.call_process(command, budget);
        self.end(&id, &d);
        d
    }
}

/// What a run of a session is handed by the edge: the turn source, and
/// the wrappers of its model, tools and run control. `om-loop` builds the
/// run as it builds any run and asks this for the wrappers.
pub struct Edge {
    shared: Arc<Shared>,
    turns: Option<AcpTurns>,
    /// The working directory the session was opened with (absolute); the
    /// shell runs there.
    pub cwd: PathBuf,
    /// Set by the run when it closes: its outcome and its summary.
    pub ended: Option<(LoopOutcome, Option<Vec<u8>>)>,
}

impl Edge {
    /// The turn source; taken once, by the run.
    pub fn take_turns(&mut self) -> Option<AcpTurns> {
        self.turns.take()
    }

    pub fn model<'a>(&self, inner: &'a mut dyn ModelPort) -> AcpModel<'a> {
        AcpModel {
            inner,
            shared: self.shared.clone(),
        }
    }

    /// `names`: the plan's executor tools by id, for the titles shown.
    pub fn tools<'a>(
        &self,
        inner: &'a mut dyn ToolPort,
        names: HashMap<ToolId, String>,
    ) -> AcpTools<'a> {
        AcpTools {
            inner,
            shared: self.shared.clone(),
            names,
        }
    }

    pub fn control<C: RunControl>(&self, inner: C) -> AcpControl<C> {
        AcpControl {
            inner,
            shared: self.shared.clone(),
        }
    }
}

/// What starts one run: its task (the first prompt), its folder, and the
/// edge it is run through.
pub struct RunStart {
    pub task: Vec<u8>,
    pub out: PathBuf,
}

/// Runs one run to its close. Implemented by `om-loop` with the options it
/// was started with.
pub trait Launcher: Send + Sync {
    fn run(&self, start: RunStart, edge: &mut Edge) -> Result<(), String>;
}

/// The stop reason a run's close answers a prompt with.
pub fn stop_reason(outcome: &LoopOutcome) -> &'static str {
    match outcome {
        LoopOutcome::Cancelled => "cancelled",
        LoopOutcome::TokenCeiling | LoopOutcome::ContextWindow => "max_tokens",
        LoopOutcome::TurnLimit
        | LoopOutcome::ToolCallLimit
        | LoopOutcome::IdleLimit
        | LoopOutcome::TimeBudget
        | LoopOutcome::Stalled => "max_turn_requests",
        _ => "end_turn",
    }
}

/// What the person can do after a run closed this way, shown under the
/// "Run closed" line in the editor. A run closes for a reason the person can
/// act on: a budget of the editor's entry was spent, or the model endpoint
/// refused or did not answer. `None` for a run that closed on its own
/// account (a finish, a cancel) or for a reason the record alone explains.
pub fn next_step(outcome: &LoopOutcome) -> Option<String> {
    use om_harness::ir::harness_loop::ModelFailureKind as K;
    const NEW_RUN: &str = "Your next prompt starts a new run, which does not see \
         this run's conversation: say the whole task again in that prompt.";
    let budget = |what: &str, flag: &str| {
        format!(
            "This run spent its {what} ({flag}). {NEW_RUN} To give runs more \
             room, raise {flag} in the editor's entry for om-loop acp."
        )
    };
    match outcome {
        LoopOutcome::TurnLimit => Some(budget("turns", "--max-turns")),
        LoopOutcome::ToolCallLimit => Some(budget("tool calls", "--max-tool-calls")),
        LoopOutcome::TimeBudget => Some(budget("time", "--wall-seconds")),
        LoopOutcome::TokenCeiling => Some(budget("tokens", "--token-ceiling")),
        LoopOutcome::ContextWindow => Some(format!(
            "The conversation filled the model's context window (--context-window). {NEW_RUN}"
        )),
        LoopOutcome::IdleLimit => Some(format!(
            "The model answered several turns without calling a tool. {NEW_RUN}"
        )),
        LoopOutcome::ModelFailed(K::Auth) => Some(
            "The model endpoint refused the key (401 or 403). Replace the key the \
             endpoint is given, then send the prompt again."
                .to_string(),
        ),
        LoopOutcome::ModelFailed(K::Connection) => Some(
            "Nothing answered at --endpoint. Start the server or relay there, then \
             send the prompt again."
                .to_string(),
        ),
        LoopOutcome::ModelFailed(K::RateLimited) => Some(
            "The model endpoint is rate-limiting (429). Wait a minute, then send the \
             prompt again."
                .to_string(),
        ),
        _ => None,
    }
}

// ------------------------------------------------------------ the server

struct Session {
    shared: Arc<Shared>,
    cwd: PathBuf,
    dir: PathBuf,
    runs: Arc<AtomicU64>,
    workers: Vec<JoinHandle<()>>,
}

/// The server: reads the client's messages from `input` until it closes.
pub struct Server {
    wire: Arc<Wire>,
    sessions_dir: PathBuf,
    launcher: Arc<dyn Launcher>,
    default_mode: Mode,
    /// False when the shell has no jail: then the only mode is `ask`.
    auto_allowed: bool,
    sessions: HashMap<String, Session>,
    initialized: bool,
    started: Instant,
    made: u64,
}

impl Server {
    pub fn new(
        wire: Arc<Wire>,
        sessions_dir: PathBuf,
        launcher: Arc<dyn Launcher>,
        default_mode: Mode,
        auto_allowed: bool,
    ) -> Server {
        Server {
            wire,
            sessions_dir,
            launcher,
            default_mode: if auto_allowed {
                default_mode
            } else {
                Mode::Ask
            },
            auto_allowed,
            sessions: HashMap::new(),
            initialized: false,
            started: Instant::now(),
            made: 0,
        }
    }

    /// Serves until `input` ends, then closes every session and waits for
    /// their runs to close.
    pub fn serve(mut self, mut input: impl BufRead) -> Result<(), String> {
        loop {
            let line = match read_line(&mut input, MAX_LINE_BYTES)
                .map_err(|e| format!("cannot read from the client: {e}"))?
            {
                Line::End => break,
                Line::TooLong => {
                    self.wire.respond_error(
                        None,
                        PARSE_ERROR,
                        &format!("a message is longer than {MAX_LINE_BYTES} bytes and was skipped"),
                    )?;
                    continue;
                }
                Line::Text(l) => l,
            };
            let line = line.strip_suffix(b"\r").unwrap_or(&line).to_vec();
            if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            self.handle(line)?;
        }
        self.wire.close();
        for (_, mut s) in self.sessions.drain() {
            s.shared.cancel.store(true, Ordering::SeqCst);
            if let Ok(mut t) = s.shared.turn.lock() {
                t.prompts = None;
            }
            for w in s.workers.drain(..) {
                let _ = w.join();
            }
        }
        Ok(())
    }

    fn handle(&mut self, line: Vec<u8>) -> Result<(), String> {
        let message = match Message::parse(line) {
            Ok(m) => m,
            Err(e) => {
                return self
                    .wire
                    .respond_error(None, PARSE_ERROR, &format!("not JSON: {e}"))
            }
        };
        if !message.node.is_object() {
            return self.wire.respond_error(
                None,
                INVALID_REQUEST,
                "a message must be a JSON object",
            );
        }
        let id = message.id_raw();
        let method = message
            .member("method")
            .and_then(Node::as_str)
            .map(str::to_owned);
        let Some(method) = method else {
            // An answer to one of our requests.
            let Some(n) = message.member("id").and_then(Node::as_i64) else {
                eprintln!("om-loop acp: an answer with an id this agent never sent was ignored");
                return Ok(());
            };
            if !self.wire.deliver(n, message) {
                eprintln!(
                    "om-loop acp: an answer to request {n}, which no one waits for, was ignored"
                );
            }
            return Ok(());
        };
        let empty = Node {
            value: Value::Object(Vec::new()),
            start: 0,
            end: 0,
        };
        let params = message.member("params").unwrap_or(&empty).clone();
        let result = match (method.as_str(), &id) {
            ("initialize", Some(id)) => self.initialize(id, &params),
            ("authenticate", Some(id)) => self.wire.respond(id, J::Obj(Vec::new())),
            (m, Some(id)) if !self.initialized => self.wire.respond_error(
                Some(id),
                INVALID_REQUEST,
                &format!("{m}: the connection is not initialized (call initialize first)"),
            ),
            ("session/new", Some(id)) => self.session_new(id, &params),
            ("session/prompt", Some(id)) => self.session_prompt(id, &params),
            ("session/set_mode", Some(id)) => self.set_mode(id, &params),
            ("session/cancel", None) => {
                self.cancel(&params);
                Ok(())
            }
            (_, None) => {
                // A notification we do not know: ignored, as JSON-RPC allows.
                eprintln!("om-loop acp: notification {method} ignored");
                Ok(())
            }
            (m, Some(id)) => self.wire.respond_error(
                Some(id),
                METHOD_NOT_FOUND,
                &format!("{m}: not offered by om-loop acp"),
            ),
        };
        result
    }

    fn initialize(&mut self, id: &[u8], params: &Node) -> Result<(), String> {
        let asked = params.get("protocolVersion").and_then(|m| m.value.as_i64());
        if asked.is_none() {
            return self.wire.respond_error(
                Some(id),
                INVALID_PARAMS,
                "initialize: protocolVersion (an integer) is required",
            );
        }
        self.initialized = true;
        self.wire.respond(
            id,
            J::Obj(vec![
                ("protocolVersion", J::Int(PROTOCOL_VERSION)),
                (
                    "agentCapabilities",
                    J::Obj(vec![
                        ("loadSession", J::Bool(false)),
                        (
                            "promptCapabilities",
                            J::Obj(vec![
                                ("image", J::Bool(false)),
                                ("audio", J::Bool(false)),
                                ("embeddedContext", J::Bool(true)),
                            ]),
                        ),
                    ]),
                ),
                (
                    "agentInfo",
                    J::Obj(vec![
                        ("name", J::str("om-loop")),
                        ("title", J::str("Atoma harness (om-loop)")),
                        ("version", J::str(env!("CARGO_PKG_VERSION"))),
                    ]),
                ),
                ("authMethods", J::Arr(Vec::new())),
            ]),
        )
    }

    fn session_new(&mut self, id: &[u8], params: &Node) -> Result<(), String> {
        let Some(cwd) = params.get("cwd").and_then(|m| m.value.as_str()) else {
            return self.wire.respond_error(
                Some(id),
                INVALID_PARAMS,
                "session/new: cwd (a string) is required",
            );
        };
        let cwd = PathBuf::from(cwd);
        if !cwd.is_absolute() {
            return self.wire.respond_error(
                Some(id),
                INVALID_PARAMS,
                &format!("session/new: cwd {} is not absolute", cwd.display()),
            );
        }
        let cwd = match std::fs::canonicalize(&cwd) {
            Ok(c) if c.is_dir() => c,
            _ => {
                return self.wire.respond_error(
                    Some(id),
                    INVALID_PARAMS,
                    &format!("session/new: cwd {} is not a directory", cwd.display()),
                )
            }
        };
        if let Some(why) = work_dir_refusal(&cwd) {
            return self.wire.respond_error(
                Some(id),
                INVALID_PARAMS,
                &format!("session/new: cwd {}: {why}", cwd.display()),
            );
        }
        let sessions =
            std::fs::canonicalize(&self.sessions_dir).unwrap_or_else(|_| self.sessions_dir.clone());
        if sessions.starts_with(&cwd) || cwd.starts_with(&sessions) {
            return self.wire.respond_error(
                Some(id),
                INVALID_PARAMS,
                &format!(
                    "session/new: the sessions folder {} and the project folder {} hold one another; a run's record must not be in the folder its commands can write, nor the reverse",
                    sessions.display(),
                    cwd.display()
                ),
            );
        }
        let servers = params
            .get("mcpServers")
            .and_then(|m| m.value.as_array())
            .map_or(0, <[Node]>::len);
        self.made += 1;
        let seed = format!(
            "{}:{}:{}:{}",
            std::process::id(),
            self.made,
            self.started.elapsed().as_nanos(),
            cwd.display()
        );
        let digest = sha256(seed.as_bytes());
        let hex: String = digest.0[..8].iter().map(|b| format!("{b:02x}")).collect();
        let session_id = format!("om-{hex}");
        let dir = self.sessions_dir.join(&session_id);
        // A new folder, closed to other accounts from the start; one that
        // is already there is never taken over.
        if let Err(e) = std::fs::create_dir(&dir).and_then(|()| {
            om_private::keep(&dir)
                .map(|_| ())
                .map_err(std::io::Error::other)
        }) {
            return self.wire.respond_error(
                Some(id),
                INTERNAL_ERROR,
                &format!("session/new: cannot create {}: {e}", dir.display()),
            );
        }
        // The answers given here are kept in `edge.log`; a session that
        // cannot keep them is refused.
        let log = match om_private::append_own(&dir.join("edge.log")) {
            Ok((file, _)) => file,
            Err(e) => {
                return self.wire.respond_error(
                    Some(id),
                    INTERNAL_ERROR,
                    &format!("session/new: cannot open the session's edge.log: {e}"),
                )
            }
        };
        let shared = Arc::new(Shared {
            id: session_id.clone(),
            wire: self.wire.clone(),
            mode: AtomicU8::new(self.default_mode as u8),
            cancel: AtomicBool::new(false),
            always: AtomicBool::new(false),
            idle_millis: AtomicU64::new(0),
            calls: AtomicU64::new(0),
            turn: Mutex::new(TurnState {
                pending: None,
                accepting: false,
                prompts: None,
            }),
            log: Mutex::new(Some(log)),
            cwd: cwd.clone(),
            watch: Mutex::new(None),
            jailed: self.auto_allowed,
            stop_told: AtomicBool::new(false),
        });
        let _ = shared.note(&format!(
            "session {session_id} cwd={:?} mode={}",
            cwd.display().to_string(),
            self.default_mode.id()
        ));
        self.wire.respond(
            id,
            J::Obj(vec![
                ("sessionId", J::str(&session_id)),
                ("modes", modes_state(self.default_mode, self.auto_allowed)),
            ]),
        )?;
        if servers > 0 {
            shared.message(format!(
                "Note: the editor listed {servers} MCP server(s). This build does not attach them: an MCP server would run outside the shell jail, so om-loop acp refuses --mcp-server as well. The agent works with its own tools: the shell inside the jail, file reads and edits."
            ));
        }
        self.sessions.insert(
            session_id,
            Session {
                shared,
                cwd,
                dir,
                runs: Arc::new(AtomicU64::new(0)),
                workers: Vec::new(),
            },
        );
        Ok(())
    }

    fn session_of<'a>(
        &'a mut self,
        id: &[u8],
        params: &Node,
    ) -> Result<Option<&'a mut Session>, String> {
        let sid = params
            .get("sessionId")
            .and_then(|m| m.value.as_str())
            .unwrap_or("");
        if is_session_id(sid) && self.sessions.contains_key(sid) {
            return Ok(self.sessions.get_mut(sid));
        }
        self.wire.respond_error(
            Some(id),
            UNKNOWN_SESSION,
            &format!("unknown session {sid:?}"),
        )?;
        Ok(None)
    }

    fn set_mode(&mut self, id: &[u8], params: &Node) -> Result<(), String> {
        let mode = params
            .get("modeId")
            .and_then(|m| m.value.as_str())
            .map(str::to_owned);
        let wire = self.wire.clone();
        let auto_allowed = self.auto_allowed;
        let Some(session) = self.session_of(id, params)? else {
            return Ok(());
        };
        match mode.as_deref().and_then(Mode::from_id) {
            Some(Mode::Auto) if !auto_allowed => wire.respond_error(
                Some(id),
                INVALID_PARAMS,
                "session/set_mode: auto is refused: the shell has no jail (--unjailed-shell), so every call asks",
            ),
            Some(m) => {
                // A change to `auto` that cannot be recorded is refused, as
                // an answer that cannot be recorded is.
                if !session.shared.note(&format!("mode {}", m.id())) && m == Mode::Auto {
                    return wire.respond_error(
                        Some(id),
                        INTERNAL_ERROR,
                        "session/set_mode: auto is refused: this session's edge.log cannot record the change",
                    );
                }
                session.shared.mode.store(m as u8, Ordering::SeqCst);
                // Any choice of mode starts it afresh: `ask` chosen again
                // asks again, whatever was allowed for the session before.
                session.shared.always.store(false, Ordering::SeqCst);
                wire.respond(id, J::Obj(Vec::new()))
            }
            None => wire.respond_error(
                Some(id),
                INVALID_PARAMS,
                &format!("session/set_mode: unknown mode {:?} (auto or ask)", mode.unwrap_or_default()),
            ),
        }
    }

    fn cancel(&mut self, params: &Node) {
        let sid = params
            .get("sessionId")
            .and_then(|m| m.value.as_str())
            .unwrap_or("");
        if let Some(s) = self.sessions.get(sid) {
            let serving = s
                .shared
                .turn
                .lock()
                .map(|t| t.pending.is_some())
                .unwrap_or(false);
            if serving {
                s.shared.note("cancel");
                s.shared.cancel.store(true, Ordering::SeqCst);
            }
        }
    }

    fn session_prompt(&mut self, id: &[u8], params: &Node) -> Result<(), String> {
        let text = match prompt_text(params) {
            Ok(t) => t,
            Err(why) => return self.wire.respond_error(Some(id), INVALID_PARAMS, &why),
        };
        let wire = self.wire.clone();
        let launcher = self.launcher.clone();
        let Some(session) = self.session_of(id, params)? else {
            return Ok(());
        };
        let shared = session.shared.clone();
        let mut t = shared
            .turn
            .lock()
            .map_err(|_| "the turn lock is poisoned")?;
        if t.pending.is_some() {
            drop(t);
            return wire.respond_error(
                Some(id),
                INVALID_REQUEST,
                "session/prompt: a prompt turn is already running in this session",
            );
        }
        t.pending = Some(id.to_vec());
        shared.cancel.store(false, Ordering::SeqCst);
        shared.watch_begin();
        if t.accepting {
            // The run waits in its turn port: this prompt is its next turn.
            t.accepting = false;
            if let Some(tx) = &t.prompts {
                if tx.send(text.clone()).is_ok() {
                    return Ok(());
                }
            }
        }
        // No run waits: this prompt opens the next run of the session.
        let (tx, rx) = mpsc::channel();
        t.prompts = Some(tx);
        drop(t);
        shared.idle_millis.store(0, Ordering::SeqCst);
        let n = session.runs.fetch_add(1, Ordering::SeqCst) + 1;
        let out = session.dir.join(format!("run-{n}"));
        let mut edge = Edge {
            shared: shared.clone(),
            turns: Some(AcpTurns {
                shared: shared.clone(),
                prompts: rx,
            }),
            cwd: session.cwd.clone(),
            ended: None,
        };
        let worker = std::thread::Builder::new()
            .name(format!("acp-{}-run-{n}", shared.id))
            .spawn(move || {
                let started = RunStart {
                    task: text,
                    out: out.clone(),
                };
                let result = launcher.run(started, &mut edge);
                // The turn port is dropped with the edge: a prompt that
                // comes later opens the next run.
                let ended = edge.ended.take();
                drop(edge);
                if let Ok(mut t) = shared.turn.lock() {
                    t.prompts = None;
                    t.accepting = false;
                }
                match (result, ended) {
                    (Ok(()), Some((outcome, summary))) => {
                        let mut words = format!(
                            "\n\n---\nRun closed: {outcome:?}. Record: {}",
                            out.display()
                        );
                        // A cancelled run's summary is its last reply, which
                        // the editor already shows: not repeated.
                        let summary = summary.filter(|_| outcome != LoopOutcome::Cancelled);
                        if let Some(s) = summary.filter(|s| !s.is_empty()) {
                            words.push_str(&format!("\n\n{}", String::from_utf8_lossy(&s)));
                        }
                        if let Some(step) = next_step(&outcome) {
                            words.push_str(&format!("\n\n{step}"));
                        }
                        shared.message(words);
                        shared.answer(stop_reason(&outcome));
                    }
                    (Ok(()), None) => {
                        shared.message(format!("\n\n---\nRun closed. Record: {}", out.display()));
                        shared.answer("end_turn");
                    }
                    (Err(why), _) => {
                        eprintln!("om-loop acp: {why}");
                        shared.answer_error(&format!("om-loop: {why}"));
                    }
                }
            })
            .map_err(|e| format!("cannot start the run's thread: {e}"))?;
        session.workers.retain(|w| !w.is_finished());
        session.workers.push(worker);
        Ok(())
    }
}

enum Line {
    Text(Vec<u8>),
    TooLong,
    End,
}

/// One line of at most `max` bytes (without its newline). A longer one is
/// read to its end and dropped.
fn read_line(input: &mut impl BufRead, max: usize) -> std::io::Result<Line> {
    let mut line = Vec::new();
    let mut over = false;
    loop {
        let buf = input.fill_buf()?;
        if buf.is_empty() {
            return Ok(if over {
                Line::TooLong
            } else if line.is_empty() {
                Line::End
            } else {
                Line::Text(line)
            });
        }
        let (take, done) = match buf.iter().position(|&b| b == b'\n') {
            Some(i) => (i, true),
            None => (buf.len(), false),
        };
        if !over {
            if line.len() + take > max {
                over = true;
                line = Vec::new();
            } else {
                line.extend_from_slice(&buf[..take]);
            }
        }
        input.consume(if done { take + 1 } else { take });
        if done {
            return Ok(if over {
                Line::TooLong
            } else {
                Line::Text(line)
            });
        }
    }
}

/// The text of a prompt: text blocks as written, embedded resources as a
/// fenced block under their URI, resource links as a line naming them.
pub fn prompt_text(params: &Node) -> Result<Vec<u8>, String> {
    let blocks = params
        .get("prompt")
        .and_then(|m| m.value.as_array())
        .ok_or("session/prompt: prompt (an array of content blocks) is required")?;
    let mut text = String::new();
    for block in blocks {
        let kind = block
            .get("type")
            .and_then(|m| m.value.as_str())
            .unwrap_or("");
        let field = |k: &str| block.get(k).and_then(|m| m.value.as_str());
        match kind {
            "text" => {
                let t = field("text").ok_or("session/prompt: a text block has no text")?;
                if !text.is_empty() {
                    text.push_str("\n\n");
                }
                text.push_str(t);
            }
            "resource_link" => {
                let uri = field("uri").ok_or("session/prompt: a resource_link has no uri")?;
                text.push_str(&format!("\n\n[file: {}]", uri_path(uri)));
            }
            "resource" => {
                let r = block
                    .get("resource")
                    .map(|m| &m.value)
                    .ok_or("session/prompt: a resource block has no resource")?;
                let uri = r.get("uri").and_then(|m| m.value.as_str()).unwrap_or("");
                match r.get("text").and_then(|m| m.value.as_str()) {
                    Some(body) => text.push_str(&format!(
                        "\n\n[file: {}]\n{}",
                        uri_path(uri),
                        fenced(body)
                    )),
                    None => {
                        return Err(format!(
                            "session/prompt: the resource {uri} has no text (binary resources are not taken)"
                        ))
                    }
                }
            }
            other => {
                return Err(format!(
                    "session/prompt: content of type {other:?} is not taken by om-loop acp (text, resource and resource_link are)"
                ))
            }
        }
    }
    let text = text.trim_start().to_string();
    if text.is_empty() {
        return Err("session/prompt: the prompt has no text".to_string());
    }
    if text.len() > MAX_PROMPT_BYTES {
        return Err(format!(
            "session/prompt: the prompt is {} bytes, more than {MAX_PROMPT_BYTES}",
            text.len()
        ));
    }
    Ok(text.into_bytes())
}

fn uri_path(uri: &str) -> &str {
    uri.strip_prefix("file://").unwrap_or(uri)
}

/// Why `dir` (resolved) may not be a work folder, if it may not: the root,
/// and the home folder or any folder above it (that would hand the shell
/// the account's keys and settings).
pub fn work_dir_refusal(dir: &Path) -> Option<String> {
    if dir.parent().is_none() {
        return Some("the root folder is never a work folder".to_string());
    }
    let Some(home) = std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
    else {
        return Some(
            "HOME is not set, so the home folder cannot be told apart from a project; set HOME"
                .to_string(),
        );
    };
    let home = std::fs::canonicalize(&home).unwrap_or(home);
    if home.starts_with(dir) {
        return Some(format!(
            "it is the home folder {} or holds it; open a project folder instead",
            home.display()
        ));
    }
    None
}

/// `text` with every control character but newline and tab, and every
/// character that turns the reading direction or shows nothing
/// ([`hidden_char`]), written as `\u{..}`, so a person asked to allow a
/// command sees all of it in the order it runs.
pub fn visible(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if (c.is_control() && c != '\n' && c != '\t') || hidden_char(c) {
            out.push_str(&format!("\\u{{{:x}}}", c as u32));
        } else {
            out.push(c);
        }
    }
    out
}

/// Characters that change the direction text is drawn in (U+061C, U+200E,
/// U+200F, U+202A to U+202E, U+2066 to U+2069), break a line where a
/// reader sees none (U+2028, U+2029), or draw nothing (U+00AD, U+034F,
/// U+115F, U+1160, U+180E, U+200B to U+200D, U+2060 to U+2064, U+206A to
/// U+206F, U+3164, U+FEFF, U+FFA0, U+FFF9 to U+FFFB, the tags U+E0000 to
/// U+E007F).
fn hidden_char(c: char) -> bool {
    matches!(
        c as u32,
        0x00AD
            | 0x034F
            | 0x061C
            | 0x115F
            | 0x1160
            | 0x180E
            | 0x200B..=0x200F
            | 0x2028
            | 0x2029
            | 0x202A..=0x202E
            | 0x2060..=0x2064
            | 0x2066..=0x206F
            | 0x3164
            | 0xFEFF
            | 0xFFA0
            | 0xFFF9..=0xFFFB
            | 0xE0000..=0xE007F
    )
}

/// `text` in a fenced block whose fence is longer than any run of
/// backticks in it, so nothing in `text` can end the block early.
pub fn fenced(text: &str) -> String {
    let mut longest = 0usize;
    let mut run = 0usize;
    for c in text.chars() {
        if c == '`' {
            run += 1;
            longest = longest.max(run);
        } else {
            run = 0;
        }
    }
    let fence = "`".repeat((longest + 1).max(3));
    format!("{fence}\n{text}\n{fence}")
}

/// A session id in the one form `session/new` makes: `om-` and 16
/// lowercase hex digits. Checked before an id is used for anything.
fn is_session_id(id: &str) -> bool {
    id.strip_prefix("om-").is_some_and(|h| {
        h.len() == 16
            && h.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

/// Most entries [`control_files`] looks at in one walk.
const CONTROL_WALK_LIMIT: usize = 50_000;
/// How deep [`control_files`] looks for nested repositories and settings.
const CONTROL_WALK_DEPTH: usize = 6;
/// Bytes of one control file read whole; past it the digest takes the
/// first bytes and the length.
const CONTROL_FILE_MAX: u64 = 1 << 20;
/// The entry [`control_files`] adds when its walk stops at a bound.
const WALK_STOPPED: &str = "(walk stopped at its bound; deeper files unchecked)";
/// Folders whose every file, to depth 4, programs outside the jail read as
/// settings, compared without regard to case (a Mac's disk does not tell
/// case apart): editors' and coding agents'.
const CONTROL_DIRS: &[&str] = &[
    ".zed",
    ".vscode",
    ".idea",
    ".claude",
    ".codex",
    ".agents",
    ".cursor",
    ".husky",
    ".githooks",
];
/// Files programs outside the jail run or obey, compared without case.
const CONTROL_FILES: &[&str] = &[
    ".git",
    ".envrc",
    ".gitmodules",
    ".gitattributes",
    ".mcp.json",
];

/// The files in a project that programs outside the jail run or obey, by
/// their path under `root`, with the SHA-256 of each: every `.git` (its
/// `config`, everything under `hooks/` and `info/`, the folder its
/// `core.hooksPath` names when that lies in the project, or the file itself
/// where `.git` is a file naming the real one), everything under the
/// folders of [`CONTROL_DIRS`], and the files of [`CONTROL_FILES`]. Names
/// are compared without case. Nested repositories are walked too, to a
/// bounded depth and number of entries, not into `target` or
/// `node_modules`; links are not followed. Where the walk stops at its
/// entry bound the map holds [`WALK_STOPPED`], and the session says so
/// once.
pub fn control_files(root: &Path) -> BTreeMap<String, Digest32> {
    let mut found = BTreeMap::new();
    let mut seen = 0usize;
    let mut stack = vec![(root.to_path_buf(), 0usize)];
    while let Some((dir, depth)) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            seen += 1;
            if seen > CONTROL_WALK_LIMIT {
                found.insert(WALK_STOPPED.to_string(), Digest32([0; 32]));
                return found;
            }
            let path = entry.path();
            let Ok(meta) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            let name = entry.file_name().to_string_lossy().to_lowercase();
            let is_dir = meta.is_dir();
            match (name.as_str(), is_dir) {
                (".git", true) => {
                    take_git_dir(root, &path, 3, &mut found);
                    if let Some(hooks) = hooks_path(&dir, &path.join("config")) {
                        if hooks.starts_with(root) {
                            take_tree(root, &hooks, 2, &mut found);
                        }
                    }
                }
                (n, true) if CONTROL_DIRS.contains(&n) => take_tree(root, &path, 4, &mut found),
                // A control folder that is a link: the link itself, and the
                // folder it names when that lies in the project.
                (n, false) if CONTROL_DIRS.contains(&n) && meta.file_type().is_symlink() => {
                    take_file(root, &path, &mut found);
                    if let Ok(target) = std::fs::canonicalize(&path) {
                        if target.starts_with(root) && target.is_dir() {
                            take_tree(root, &target, 4, &mut found);
                        }
                    }
                }
                (n, false) if CONTROL_FILES.contains(&n) => take_file(root, &path, &mut found),
                (_, true)
                    if !meta.file_type().is_symlink()
                        && !matches!(name.as_str(), "target" | "node_modules") =>
                {
                    if depth < CONTROL_WALK_DEPTH {
                        stack.push((path, depth + 1));
                    } else {
                        found.insert(WALK_STOPPED.to_string(), Digest32([0; 32]));
                    }
                }
                _ => {}
            }
        }
    }
    found
}

fn take_file(root: &Path, path: &Path, found: &mut BTreeMap<String, Digest32>) {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return;
    };
    let name = path
        .strip_prefix(root)
        .unwrap_or(path)
        .display()
        .to_string();
    let digest = if meta.file_type().is_symlink() {
        let target = std::fs::read_link(path)
            .map(|t| t.display().to_string())
            .unwrap_or_default();
        sha256(format!("link:{target}").as_bytes())
    } else if meta.is_file() {
        use std::io::Read;
        let mut bytes = Vec::new();
        match om_harness::open_to_read(path, u64::MAX)
            .and_then(|f| f.take(CONTROL_FILE_MAX).read_to_end(&mut bytes))
        {
            Ok(_) => {
                bytes.extend_from_slice(format!("\0len:{}", meta.len()).as_bytes());
                sha256(&bytes)
            }
            Err(_) => sha256(b"unreadable"),
        }
    } else {
        return;
    };
    found.insert(name, digest);
}

/// What git obeys in the git directory `git`: its `config` and
/// `config.worktree`, everything under `hooks/` and `info/`, and the same
/// for each submodule's directory under `modules/`, to `depth` levels of
/// nested submodules.
fn take_git_dir(root: &Path, git: &Path, depth: usize, found: &mut BTreeMap<String, Digest32>) {
    take_file(root, &git.join("config"), found);
    take_file(root, &git.join("config.worktree"), found);
    for sub in ["hooks", "info"] {
        take_tree(root, &git.join(sub), 2, found);
    }
    if depth == 0 {
        return;
    }
    let Ok(modules) = std::fs::read_dir(git.join("modules")) else {
        return;
    };
    for module in modules.flatten() {
        let path = module.path();
        if std::fs::symlink_metadata(&path).is_ok_and(|m| m.is_dir()) {
            // A submodule's name may hold slashes: its git directory is
            // where `config` stands, one or more levels down.
            take_module(root, &path, depth - 1, 3, found);
        }
    }
}

/// A submodule's git directory under `modules/`, found where its `config`
/// stands: a name with slashes puts it `levels` folders further down.
fn take_module(
    root: &Path,
    dir: &Path,
    depth: usize,
    levels: usize,
    found: &mut BTreeMap<String, Digest32>,
) {
    if dir.join("config").is_file() {
        take_git_dir(root, dir, depth, found);
        return;
    }
    if levels == 0 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if std::fs::symlink_metadata(&path).is_ok_and(|m| m.is_dir()) {
            take_module(root, &path, depth, levels - 1, found);
        }
    }
}

/// The folder `core.hooksPath` names in the git configuration `config` of
/// the repository whose work tree is `tree`, resolved against `tree`.
fn hooks_path(tree: &Path, config: &Path) -> Option<PathBuf> {
    use std::io::Read;
    let mut text = String::new();
    // Git follows a link here; a pipe at its end is still not waited at.
    om_harness::open_to_read(&std::fs::canonicalize(config).ok()?, u64::MAX)
        .ok()?
        .take(CONTROL_FILE_MAX)
        .read_to_string(&mut text)
        .ok()?;
    let mut in_core = false;
    let mut last: Option<String> = None;
    for line in text.lines() {
        let mut line = line.trim();
        if line.starts_with('[') {
            let Some(end) = line.find(']') else { continue };
            in_core = line[1..end].trim().eq_ignore_ascii_case("core");
            // `[core] hooksPath = x` on one line.
            line = line[end + 1..].trim();
        }
        if !in_core || line.is_empty() {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.trim().eq_ignore_ascii_case("hookspath") {
            // Git takes the last value; a comment after it is not part of it.
            let value = value.split([';', '#']).next().unwrap_or("");
            last = Some(value.trim().trim_matches('"').to_string());
        }
    }
    let value = last?;
    let path = Path::new(&value);
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        tree.join(path)
    };
    Some(joined.components().fold(PathBuf::new(), |mut p, c| {
        match c {
            std::path::Component::ParentDir => {
                p.pop();
            }
            std::path::Component::CurDir => {}
            other => p.push(other),
        }
        p
    }))
}

fn take_tree(root: &Path, dir: &Path, depth: usize, found: &mut BTreeMap<String, Digest32>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        match std::fs::symlink_metadata(&path) {
            Ok(m) if m.is_dir() && depth > 0 => take_tree(root, &path, depth - 1, found),
            Ok(_) => take_file(root, &path, found),
            Err(_) => {}
        }
    }
}

/// The names whose digest differs, appeared or went, in order, each
/// written as a quoted string (`{:?}`): a file's name may hold a line
/// break, and these names go into `edge.log` and the editor.
fn changed_names(
    before: &BTreeMap<String, Digest32>,
    after: &BTreeMap<String, Digest32>,
) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for (name, d) in after {
        match before.get(name) {
            Some(b) if b == d => {}
            Some(_) => names.push(format!("{name:?} (changed)")),
            None => names.push(format!("{name:?} (new)")),
        }
    }
    for name in before.keys() {
        if !after.contains_key(name) {
            names.push(format!("{name:?} (removed)"));
        }
    }
    names
}

/// Whether `path` is inside `root` (both as given; the caller resolves).
pub fn within(path: &Path, root: &Path) -> bool {
    path.starts_with(root)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Node {
        om_json::parse(text.as_bytes()).unwrap()
    }

    #[test]
    fn fences_outlast_the_text_and_hidden_characters_show() {
        assert_eq!(fenced("a"), "```\na\n```");
        assert_eq!(fenced("x\n```\ny"), "````\nx\n```\ny\n````");
        assert_eq!(fenced("`````"), "``````\n`````\n``````");
        assert_eq!(
            visible("a\u{202e}b\u{2066}c\u{feff}"),
            "a\\u{202e}b\\u{2066}c\\u{feff}"
        );
        assert_eq!(visible("é ü 中"), "é ü 中");
    }

    #[test]
    fn control_characters_are_shown() {
        assert_eq!(visible("a\x1b[2Jb\n\tc\r"), "a\\u{1b}[2Jb\n\tc\\u{d}");
        assert!(is_session_id("om-0123456789abcdef"));
        for bad in [
            "om-0123456789ABCDEF",
            "om-0123",
            "../om-0123456789abcdef",
            "x-0123456789abcdef",
        ] {
            assert!(!is_session_id(bad), "{bad}");
        }
    }

    #[test]
    fn writes_strict_json() {
        let j = J::Obj(vec![
            ("a", J::str("x\"y\n")),
            ("b", J::Arr(vec![J::Int(-3), J::Bool(true), J::Null])),
            ("c", J::Raw(b"\"id-1\"".to_vec())),
        ]);
        let bytes = j.bytes();
        let back: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(back["a"], "x\"y\n");
        assert_eq!(back["b"][0], -3);
        assert_eq!(back["c"], "id-1");
    }

    #[test]
    fn prompt_text_takes_text_and_resources() {
        let p = parse(
            r#"{"sessionId":"s","prompt":[{"type":"text","text":"fix it"},{"type":"resource","resource":{"uri":"file:///p/a.rs","text":"fn a(){}"}},{"type":"resource_link","uri":"file:///p/b.rs","name":"b.rs"}]}"#,
        );
        let t = String::from_utf8(prompt_text(&p).unwrap()).unwrap();
        assert!(t.starts_with("fix it"));
        assert!(t.contains("[file: /p/a.rs]\n```\nfn a(){}\n```"));
        assert!(t.ends_with("[file: /p/b.rs]"));
    }

    #[test]
    fn prompt_text_refuses_images_and_empty() {
        let p = parse(r#"{"prompt":[{"type":"image","mimeType":"image/png","data":"AA=="}]}"#);
        assert!(prompt_text(&p).unwrap_err().contains("\"image\""));
        let p = parse(r#"{"prompt":[]}"#);
        assert!(prompt_text(&p).is_err());
    }

    #[test]
    fn command_text_reads_the_script() {
        let c = Command {
            program: b"/bin/bash".to_vec(),
            args: vec![
                b"-o".to_vec(),
                b"pipefail".to_vec(),
                b"-c".to_vec(),
                b"ls -la".to_vec(),
            ],
        };
        assert_eq!(command_text(&c), "ls -la");
        assert_eq!(title_of("\n  cargo test\nmore"), "cargo test …");
    }

    #[test]
    fn stop_reasons() {
        assert_eq!(stop_reason(&LoopOutcome::Finished), "end_turn");
        assert_eq!(stop_reason(&LoopOutcome::Cancelled), "cancelled");
        assert_eq!(stop_reason(&LoopOutcome::TurnLimit), "max_turn_requests");
        assert_eq!(stop_reason(&LoopOutcome::TokenCeiling), "max_tokens");
    }

    #[test]
    fn a_closed_run_says_what_to_do_next() {
        use om_harness::ir::harness_loop::ModelFailureKind as K;
        let turns = next_step(&LoopOutcome::TurnLimit).expect("a turn limit has a next step");
        assert!(turns.contains("--max-turns"), "{turns}");
        assert!(turns.contains("new run"), "{turns}");
        let wall = next_step(&LoopOutcome::TimeBudget).expect("a wall has a next step");
        assert!(wall.contains("--wall-seconds"), "{wall}");
        let calls = next_step(&LoopOutcome::ToolCallLimit).expect("a call limit has a next step");
        assert!(calls.contains("--max-tool-calls"), "{calls}");
        let auth = next_step(&LoopOutcome::ModelFailed(K::Auth)).expect("auth has a next step");
        assert!(auth.contains("key"), "{auth}");
        let conn = next_step(&LoopOutcome::ModelFailed(K::Connection)).expect("connection has one");
        assert!(conn.contains("--endpoint"), "{conn}");
        assert_eq!(next_step(&LoopOutcome::Finished), None);
        assert_eq!(next_step(&LoopOutcome::Cancelled), None);
    }
}
