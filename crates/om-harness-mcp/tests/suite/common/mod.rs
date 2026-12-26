//! Helpers shared by the test modules.
//!
//! Provenance: written in this repository (first added in commit 39f8f03,
//! 2026-12-13, "Harness: capability gate at dispatch, tool packets, MCP stdio
//! executor").

use om_harness::ir::harness::{Digest32, ToolId};
use om_harness::{CallLimits, ToolExecutor, ToolTransport, TransportReply};
use om_harness_mcp::{file_sha256, McpClient, McpConfig};
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

static NEXT: AtomicUsize = AtomicUsize::new(0);

/// A directory that is removed when the value is dropped.
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> TempDir {
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!(
            "om-harness-mcp-test-{}-{n}-{tag}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        TempDir(path)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

const SERVER: &str = "om-mcp-test-server";

/// The real test server program: this crate's example, built by cargo for
/// this test run and spawned as a process like any other MCP server.
///
/// Cargo sets `CARGO_BIN_EXE_*` for binaries only, and builds examples for a
/// plain `cargo test` but not for `cargo test --test suite`, so the first
/// call builds the example (a no-op when it is current) with the cargo that
/// runs the tests, into the same target directory, and returns the path cargo
/// reports. A build that fails, or reports no program, is a panic that says
/// so.
pub fn server_path() -> PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(build_server).clone()
}

/// Builds `example` of `package` with the cargo that runs the tests and
/// returns the path cargo itself reports for the built program. Nothing
/// about the layout of the target directory is assumed: cargo 1.100 changed
/// it, and a helper that inferred the profile directory from markers failed
/// on the M1 whenever a script, not cargo, had created the target directory.
/// The profile follows the test build: release when debug assertions are
/// off, else the default; the path is cargo's in either case.
fn build_example(package: &str, example: &str) -> PathBuf {
    let mut cargo = std::process::Command::new(env!("CARGO"));
    cargo.args([
        "build",
        "--offline",
        "--message-format=json-render-diagnostics",
        "--package",
        package,
        "--example",
        example,
    ]);
    if !cfg!(debug_assertions) {
        cargo.arg("--release");
    }
    let out = cargo
        .output()
        .unwrap_or_else(|e| panic!("test server: cannot run cargo (error=\"{e}\")"));
    assert!(
        out.status.success(),
        "test server: building the example {example} failed (status={}, stderr=\"{}\")",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap_or_else(|e| {
        panic!("test server: cargo wrote output that is not UTF-8 (error=\"{e}\")")
    });
    let mut found = None;
    for line in stdout.lines() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap_or_else(|e| {
            panic!(
                "test server: cargo wrote a line that is not JSON (error=\"{e}\", line=\"{line}\")"
            )
        });
        let is_example = v["target"]["kind"]
            .as_array()
            .is_some_and(|k| k.iter().any(|x| x == "example"));
        if v["reason"] == "compiler-artifact" && v["target"]["name"] == example && is_example {
            let exe = v["executable"].as_str().unwrap_or_else(|| {
                panic!("test server: cargo reported the example {example} with no executable")
            });
            found = Some(PathBuf::from(exe));
        }
    }
    let path = found.unwrap_or_else(|| {
        panic!(
            "test server: cargo reported no artifact for the example {example} (package={package})"
        )
    });
    assert!(
        path.is_file(),
        "test server: the example is not at {}",
        path.display()
    );
    path
}

fn build_server() -> PathBuf {
    build_example("om-harness-mcp", SERVER)
}

/// The test server over Streamable HTTP (`examples/http_bridge.rs`).
pub fn http_server_path() -> PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| build_example("om-harness-mcp", "om-mcp-http-test-server"))
        .clone()
}

/// SHA-256 by `sha2` directly.
pub fn sha(bytes: &[u8]) -> Digest32 {
    Digest32(Sha256::digest(bytes).into())
}

pub fn hex_of(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn message(error: OmError) -> String {
    error.to_string()
}

/// A scratch directory with a tee file and a pid file for one server.
#[derive(Clone)]
pub struct Rig {
    pub dir: std::sync::Arc<TempDir>,
    pub tee: PathBuf,
    pub pidfile: PathBuf,
}

impl Rig {
    pub fn new(tag: &str) -> Rig {
        let dir = std::sync::Arc::new(TempDir::new(tag));
        let tee = dir.path().join("tee");
        let pidfile = dir.path().join("pid");
        Rig { dir, tee, pidfile }
    }

    /// A configuration for the test server in `mode`, with a tee file and a
    /// pid file, a 4 KiB line bound (so the oversized mode is cheap) and a
    /// 20 s handshake.
    pub fn config(&self, mode: &str) -> McpConfig {
        let mut config = McpConfig::new(
            server_path(),
            file_sha256(&server_path()).unwrap(),
            self.dir.path().to_path_buf(),
        );
        config.args = vec![
            "--mode".to_string(),
            mode.to_string(),
            "--tee".to_string(),
            self.tee.display().to_string(),
            "--pidfile".to_string(),
            self.pidfile.display().to_string(),
        ];
        config.max_line_bytes = 1 << 20;
        config.startup_millis = 20_000;
        config
    }

    pub fn start(&self, mode: &str) -> McpClient {
        McpClient::start(self.config(mode)).unwrap()
    }

    /// Everything the server wrote to stdout.
    pub fn tee_bytes(&self) -> Vec<u8> {
        std::fs::read(&self.tee).unwrap_or_default()
    }

    /// The server's stdout split at newlines (each line without its newline).
    pub fn tee_lines(&self) -> Vec<Vec<u8>> {
        let bytes = self.tee_bytes();
        let mut lines: Vec<Vec<u8>> = bytes.split(|b| *b == b'\n').map(<[u8]>::to_vec).collect();
        // A final newline leaves one empty piece at the end.
        if lines.last().is_some_and(Vec::is_empty) {
            lines.pop();
        }
        lines
    }

    /// The offset in the server's stdout at which line `n` (1-based) starts.
    pub fn line_start(&self, n: usize) -> usize {
        let bytes = self.tee_bytes();
        let mut start = 0usize;
        let mut seen = 1usize;
        while seen < n {
            let at = bytes[start..]
                .iter()
                .position(|b| *b == b'\n')
                .unwrap_or_else(|| panic!("the tee has fewer than {n} lines"));
            start += at + 1;
            seen += 1;
        }
        start
    }

    pub fn pid(&self) -> u32 {
        std::fs::read_to_string(&self.pidfile)
            .unwrap()
            .trim()
            .parse()
            .unwrap()
    }
}

/// True while a process with this id exists (signal 0 is delivered).
pub fn alive(pid: u32) -> bool {
    std::process::Command::new("kill")
        .arg("-0")
        .arg(pid.to_string())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Waits up to `limit` for the process to be gone.
pub fn gone_within(pid: u32, limit: Duration) -> bool {
    let started = Instant::now();
    while started.elapsed() < limit {
        if !alive(pid) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    !alive(pid)
}

pub fn limits(wall_millis: u64, max_output_bytes: u64) -> CallLimits {
    CallLimits {
        wall_millis,
        max_output_bytes,
    }
}

/// Generous limits for a call that should simply work.
pub fn easy() -> CallLimits {
    limits(20_000, 1 << 20)
}

/// One call on a transport that is expected to answer.
pub fn call(
    transport: &mut McpClient,
    tool: &str,
    arguments: &str,
    limits: &CallLimits,
) -> Result<TransportReply, OmError> {
    let id = transport
        .tool_id_of(tool)
        .unwrap_or_else(|| panic!("the server does not list {tool}"));
    transport.call(&id, arguments.as_bytes(), limits)
}

/// The `result` bytes of a response line as the server wrote it, taking the
/// line `{"jsonrpc":"2.0","id":N,"result":<RESULT>}` apart without a JSON
/// library.
pub fn result_span(line: &[u8]) -> Vec<u8> {
    let marker = b"\"result\":";
    let at = line
        .windows(marker.len())
        .position(|w| w == marker)
        .expect("a result member");
    let body = &line[at + marker.len()..];
    body[..body.len() - 1].to_vec()
}

/// The identity a started transport will have inside a [`ToolExecutor`], and
/// the executor. Consumes the transport.
pub fn executor_of(transport: McpClient) -> (ToolExecutor<McpClient>, Digest32) {
    use om_harness::Executor;
    let executor = ToolExecutor::new(transport).unwrap();
    let identity = executor.identity();
    (executor, identity)
}

// ---- Loop-level fixtures ---------------------------------------------------

use om_harness::ir::harness::{Capability, CapabilitySet};
use om_harness::ir::harness_loop::{
    ArgValue, CallArgs, CallRecord, CallRef, Confinement, Disposition, EntryKind, LoopBudget,
    LoopPlan, LoopPlanParts, LoopTexts, ModelReply, ModelRequest, NativeCall, ParamDecl, ParamType,
    ProcessTool, RetryPolicy, Sampling, StopReason, TokenCeiling, ToolDecl, ToolOffer, ToolTarget,
    Usage,
};
use om_harness::{
    run_loop, DirStore, Engine, EnginePort, LoopRun, ModelError, ModelPort, ProcessConfig,
    ProcessExecutor, Reading, RunControl,
};
use std::collections::{HashMap, VecDeque};

/// A started server, its identity inside a [`ToolExecutor`], and the tool ids
/// it listed.
pub struct Fixture {
    pub rig: Rig,
    pub executor: Option<ToolExecutor<McpClient>>,
    pub identity: Digest32,
    pub ids: HashMap<String, ToolId>,
}

pub fn fixture(mode: &str) -> Fixture {
    let rig = Rig::new(mode);
    let transport = rig.start(mode);
    fixture_from(rig, transport)
}

pub fn fixture_from(rig: Rig, transport: McpClient) -> Fixture {
    let ids = transport
        .listed_tools()
        .iter()
        .map(|t| (t.name.clone(), t.id))
        .collect();
    let (executor, identity) = executor_of(transport);
    Fixture {
        rig,
        executor: Some(executor),
        identity,
        ids,
    }
}

impl Fixture {
    /// Another server started from the same configuration in the same
    /// directory: another process with the same identity.
    pub fn respawn(&self, mode: &str) -> Fixture {
        let transport = McpClient::start(self.rig.config(mode)).unwrap();
        fixture_from(self.rig.clone(), transport)
    }

    pub fn id(&self, name: &str) -> ToolId {
        self.ids[name]
    }

    /// An engine holding only this fixture's tool executor.
    pub fn engine(&mut self) -> Engine {
        Engine::without_executor()
            .attach(self.executor.take().expect("the executor was already used"))
            .unwrap()
    }

    /// A grant for `name` on this fixture's executor.
    pub fn grant(&self, name: &str, max_calls: u32, wall: u64, out: u64) -> Capability {
        Capability {
            executor: self.identity,
            tool: self.id(name),
            max_calls,
            max_wall_millis: wall,
            max_output_bytes: out,
        }
    }

    /// A loop plan that offers the server's tools and a shell, under these
    /// grants.
    pub fn plan(&self, grants: Vec<Capability>) -> LoopPlan {
        LoopPlan::new(self.parts(grants)).unwrap()
    }

    pub fn parts(&self, grants: Vec<Capability>) -> LoopPlanParts {
        let text = ParamType::Str { max_bytes: 10_000 };
        let whole = ParamType::Int { lo: 0, hi: 60_000 };
        let tool = |name: &str, params| decl(name, params, ToolTarget::Tool(self.id(name)));
        LoopPlanParts {
            system: b"You are a worker.".to_vec(),
            task: b"Do the task.".to_vec(),
            tools: vec![
                decl("finish", vec![], ToolTarget::Finish),
                decl(
                    "shell",
                    vec![param("script", text.clone(), true)],
                    ToolTarget::Process(ProcessTool {
                        program: b"/bin/sh".to_vec(),
                        fixed_args: vec![b"-c".to_vec()],
                        confinement: Confinement::Unconfined,
                        max_calls: 10,
                        wall_millis: 20_000,
                        max_output_bytes: 4096,
                    }),
                ),
                tool("echo", vec![param("text", text.clone(), true)]),
                tool(
                    "sha256",
                    vec![param("a", whole.clone(), false), param("k", text, false)],
                ),
                tool("sleep", vec![param("ms", whole, true)]),
                tool("fail", vec![]),
            ],
            sampling: Sampling {
                temperature_milli: 0,
                top_p_milli: 1000,
                max_output_tokens: 256,
                seed: None,
            },
            budget: LoopBudget {
                max_turns: 20,
                max_tool_calls: 50,
                tokens: TokenCeiling::Unlimited,
                wall_millis: 60_000,
                warn_remaining_millis: 10_000,
                summary_max_tokens: 64,
                idle_turn_limit: 3,
                repeat_limit: 5,
                model_call_wall_millis: 5_000,
                window_stop_permille: 900,
            },
            retry: RetryPolicy {
                max_attempts: 1,
                first_wait_millis: 10,
                max_wait_millis: 10,
            },
            texts: LoopTexts {
                time_warning: b"Time is nearly up.".to_vec(),
                time_up: b"Time is up. Summarise.".to_vec(),
                idle_continue: b"No call was made. Continue or finish.".to_vec(),
                repeat_warning: b"You repeated yourself.".to_vec(),
                truncated: b"Your reply was cut off.".to_vec(),
            },
            notices: Vec::new(),
            result_clip_bytes: 4096,
            capabilities: CapabilitySet::new(grants).unwrap(),
            archive: None,
            verifier: None,
            policy: Default::default(),
        }
    }
}

fn param(name: &str, ty: ParamType, required: bool) -> ParamDecl {
    ParamDecl {
        name: name.as_bytes().to_vec(),
        ty,
        description: format!("the {name}").into_bytes(),
        required,
        default: None,
        format: None,
    }
}

fn decl(name: &str, params: Vec<ParamDecl>, target: ToolTarget) -> ToolDecl {
    ToolDecl {
        offer: ToolOffer {
            name: name.as_bytes().to_vec(),
            description: format!("the {name} tool").into_bytes(),
            params,
        },
        target,
    }
}

pub fn text(t: &str) -> ArgValue {
    ArgValue::Str(t.as_bytes().to_vec())
}

/// A call of `name` whose arguments are these members and, as the bytes a
/// tool server is sent, the JSON object `forward`.
pub fn asks(name: &str, members: &[(&str, ArgValue)], forward: &str) -> NativeCall {
    NativeCall {
        call: CallRef {
            id: format!("{name}-{}", hex_of(&sha(forward.as_bytes()).0[..8])).into_bytes(),
            name: name.as_bytes().to_vec(),
            raw_arguments: forward.as_bytes().to_vec(),
        },
        args: CallArgs::Parsed {
            values: members
                .iter()
                .map(|(n, v)| (n.as_bytes().to_vec(), v.clone()))
                .collect(),
            forward: forward.as_bytes().to_vec(),
        },
    }
}

pub fn echo(t: &str) -> NativeCall {
    asks(
        "echo",
        &[("text", text(t))],
        &format!("{{\"text\":\"{t}\"}}"),
    )
}

pub fn sleep(ms: i64) -> NativeCall {
    asks(
        "sleep",
        &[("ms", ArgValue::Int(ms))],
        &format!("{{\"ms\":{ms}}}"),
    )
}

pub fn hash(a: i64) -> NativeCall {
    asks(
        "sha256",
        &[("a", ArgValue::Int(a))],
        &format!("{{\"a\":{a}}}"),
    )
}

pub fn fail() -> NativeCall {
    asks("fail", &[], "{}")
}

/// `script` holds no character JSON escapes.
pub fn shell(script: &str) -> NativeCall {
    asks(
        "shell",
        &[("script", text(script))],
        &format!("{{\"script\":\"{script}\"}}"),
    )
}

/// A hand-built protocol case, not a model: one reply for each turn, whose
/// calls are typed values written in the test, and then a finish.
struct HandBuilt {
    script: VecDeque<Vec<NativeCall>>,
}

impl ModelPort for HandBuilt {
    fn identity(&self) -> Digest32 {
        Digest32([7; 32])
    }

    fn context_window(&self) -> Option<u32> {
        Some(100_000)
    }

    fn complete(&mut self, _: &ModelRequest, _: u64) -> Result<ModelReply, ModelError> {
        let calls = self
            .script
            .pop_front()
            .unwrap_or_else(|| vec![asks("finish", &[], "{}")]);
        Ok(ModelReply {
            text: Vec::new(),
            calls,
            stop: StopReason::ToolCalls,
            truncated: false,
            usage: Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
            },
            raw: Vec::new(),
            reasoning: None,
        })
    }
}

/// A clock that advances 10 ms a reading, so two runs read the same times.
struct Ticking(u64);

impl RunControl for Ticking {
    fn read(&mut self) -> Reading {
        self.0 += 10;
        Reading {
            elapsed_millis: self.0,
            cancelled: false,
        }
    }

    fn pause(&mut self, _: u64) {}
}

pub fn store(dir: &Path, name: &str) -> DirStore {
    DirStore::open(dir.join(format!("store-{name}"))).unwrap()
}

pub fn process_executor(dir: &Path) -> ProcessExecutor {
    ProcessExecutor::new(ProcessConfig {
        working_dir: dir.to_path_buf(),
        env: Vec::new(),
        max_output_bytes: 1 << 20,
    })
    .unwrap()
}

/// Runs `plan` with one turn for each item of `script`, then a finish.
pub fn run(
    engine: &Engine,
    plan: &LoopPlan,
    script: Vec<Vec<NativeCall>>,
    store: &mut DirStore,
) -> LoopRun {
    let mut model = HandBuilt {
        script: script.into(),
    };
    run_loop(
        plan,
        &mut model,
        &mut EnginePort::new(engine),
        &mut Ticking(0),
        store,
    )
    .unwrap()
}

pub fn kinds(run: &LoopRun) -> Vec<EntryKind> {
    run.log
        .entries()
        .iter()
        .map(|e| e.body().kind.clone())
        .collect()
}

/// The record of every call, the finish last.
pub fn calls(run: &LoopRun) -> Vec<CallRecord> {
    kinds(run)
        .into_iter()
        .filter_map(|k| match k {
            EntryKind::Turn(t) => Some(t.calls),
            _ => None,
        })
        .flatten()
        .collect()
}

pub fn dispositions(run: &LoopRun) -> Vec<Disposition> {
    calls(run).into_iter().map(|c| c.disposition).collect()
}

/// How many calls the chain says an executor was about to be asked for.
pub fn intents(run: &LoopRun) -> usize {
    kinds(run)
        .iter()
        .filter(|k| matches!(k, EntryKind::Intent { .. }))
        .count()
}
