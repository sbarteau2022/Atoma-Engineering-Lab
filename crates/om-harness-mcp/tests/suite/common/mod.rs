//! Helpers shared by the test modules.

use om_harness::{CallLimits, ToolExecutor, ToolTransport, TransportReply};
use om_harness_mcp::{file_sha256, McpConfig, McpStdio};
use om_ir::harness::{Digest32, ToolId};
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
/// runs the tests, into the same target directory and profile, and returns
/// where cargo put it. A build that fails, or leaves nothing where cargo
/// puts examples, is a panic that says so.
pub fn server_path() -> PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(build_server).clone()
}

/// The cargo profile directory a test executable was built into: the nearest
/// directory above it that cargo marks as one. It holds `.fingerprint`, or it
/// sits directly under the target root (which holds `CACHEDIR.TAG`). The
/// number of levels between it and the executable is not fixed: older cargo
/// puts tests in `<profile>/deps/`, cargo 1.100 in
/// `<profile>/build/<package>/<hash>/out/`. Reading the profile from a fixed
/// depth failed every test of this suite on that cargo.
pub fn profile_dir_of(exe: &Path) -> Option<&Path> {
    exe.ancestors().skip(1).find(|d| {
        d.join(".fingerprint").is_dir()
            || d.parent().is_some_and(|t| t.join("CACHEDIR.TAG").is_file())
    })
}

fn build_server() -> PathBuf {
    let exe = std::env::current_exe().expect("test server: the test's own path is unknown");
    let profile_dir = profile_dir_of(&exe)
        .unwrap_or_else(|| panic!("test server: no profile directory above {}", exe.display()));
    let profile = profile_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_else(|| {
            panic!(
                "test server: unreadable profile directory {}",
                profile_dir.display()
            )
        });
    let mut cargo = std::process::Command::new(env!("CARGO"));
    cargo.args([
        "build",
        "--offline",
        "--package",
        "om-harness-mcp",
        "--example",
        SERVER,
    ]);
    match profile {
        "debug" => {}
        "release" => {
            cargo.arg("--release");
        }
        other => {
            cargo.args(["--profile", other]);
        }
    }
    let out = cargo
        .output()
        .unwrap_or_else(|e| panic!("test server: cannot run cargo (error=\"{e}\")"));
    assert!(
        out.status.success(),
        "test server: building the example failed (status={}, stderr=\"{}\")",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let path = profile_dir.join("examples").join(SERVER);
    assert!(
        path.is_file(),
        "test server: the example is not where cargo puts examples (path={})",
        path.display()
    );
    path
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

    pub fn start(&self, mode: &str) -> McpStdio {
        McpStdio::start(self.config(mode)).unwrap()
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
    transport: &mut McpStdio,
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
pub fn executor_of(transport: McpStdio) -> (ToolExecutor<McpStdio>, Digest32) {
    use om_harness::Executor;
    let executor = ToolExecutor::new(transport).unwrap();
    let identity = executor.identity();
    (executor, identity)
}

// ---- Engine-level fixtures -------------------------------------------------

use om_harness::{DirStore, Engine, ProcessConfig, ProcessExecutor, RunReport};
use om_ir::harness::{
    Action, Budget, Capability, CapabilitySet, Command, JudgeKind, Packet, Plan, ToolCall,
};
use std::collections::HashMap;

/// A started server, its identity inside a [`ToolExecutor`], and the tool ids
/// it listed.
pub struct Fixture {
    pub rig: Rig,
    pub executor: Option<ToolExecutor<McpStdio>>,
    pub identity: Digest32,
    pub ids: HashMap<String, ToolId>,
}

pub fn fixture(mode: &str) -> Fixture {
    let rig = Rig::new(mode);
    let transport = rig.start(mode);
    fixture_from(rig, transport)
}

pub fn fixture_from(rig: Rig, transport: McpStdio) -> Fixture {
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
        let transport = McpStdio::start(self.rig.config(mode)).unwrap();
        fixture_from(self.rig.clone(), transport)
    }

    pub fn id(&self, name: &str) -> ToolId {
        self.ids[name]
    }

    /// An engine holding only this fixture's tool executor.
    pub fn engine(&mut self) -> Engine {
        Engine::with_executor(self.executor.take().expect("the executor was already used"))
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

    /// A packet calling `name` with `arguments`.
    pub fn packet(
        &self,
        label: &str,
        deps: &[u32],
        name: &str,
        arguments: &str,
        judges: Vec<JudgeKind>,
    ) -> Packet {
        tool_packet(label, deps, self.id(name), arguments, judges, 20_000)
    }
}

pub fn tool_packet(
    label: &str,
    deps: &[u32],
    tool: ToolId,
    arguments: &str,
    judges: Vec<JudgeKind>,
    wall_millis: u64,
) -> Packet {
    Packet {
        label: label.as_bytes().to_vec(),
        dependencies: deps.to_vec(),
        judges,
        action: Action::Tool(ToolCall {
            tool,
            args: arguments.as_bytes().to_vec(),
        }),
        budget: Budget {
            tool_calls: 1,
            wall_millis,
        },
    }
}

pub fn process_packet(label: &str, deps: &[u32], judges: Vec<JudgeKind>, script: &str) -> Packet {
    Packet {
        label: label.as_bytes().to_vec(),
        dependencies: deps.to_vec(),
        judges,
        action: Action::Process(Command {
            program: b"/bin/sh".to_vec(),
            args: vec![b"-c".to_vec(), script.as_bytes().to_vec()],
        }),
        budget: Budget {
            tool_calls: 1,
            wall_millis: 20_000,
        },
    }
}

pub fn plan_with(packets: Vec<Packet>, grants: Vec<Capability>) -> Plan {
    Plan::with_capabilities(packets, CapabilitySet::new(grants).unwrap()).unwrap()
}

pub fn contains(text: &str) -> JudgeKind {
    JudgeKind::OutputContains(text.as_bytes().to_vec())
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

pub fn run(engine: &Engine, plan: &Plan, dir: &Path, name: &str) -> RunReport {
    let mut store = store(dir, name);
    engine.run(plan, &mut store).unwrap()
}

/// The layouts `profile_dir_of` must read, built as real directories.
mod profile_dir_tests {
    use super::{profile_dir_of, TempDir};
    use std::fs;

    fn layout(tag: &str, marker: &str, exe: &str) -> (TempDir, std::path::PathBuf) {
        let root = TempDir::new(tag);
        let exe = root.path().join(exe);
        fs::create_dir_all(exe.parent().unwrap()).unwrap();
        fs::write(&exe, b"").unwrap();
        let marker = root.path().join(marker);
        if marker.extension().is_some() || marker.ends_with("CACHEDIR.TAG") {
            fs::create_dir_all(marker.parent().unwrap()).unwrap();
            fs::write(&marker, b"").unwrap();
        } else {
            fs::create_dir_all(&marker).unwrap();
        }
        (root, exe)
    }

    #[test]
    fn the_profile_is_found_at_the_older_depth_by_its_fingerprint_directory() {
        let (root, exe) = layout("pd-old", "t/debug/.fingerprint", "t/debug/deps/suite-1");
        assert_eq!(
            profile_dir_of(&exe),
            Some(root.path().join("t/debug").as_path())
        );
    }

    #[test]
    fn the_profile_is_found_at_the_cargo_1_100_depth_by_the_target_root_tag() {
        let (root, exe) = layout(
            "pd-new",
            "t/CACHEDIR.TAG",
            "t/debug/build/om-harness-mcp/ed22d8bd799efaf7/out/suite-1",
        );
        assert_eq!(
            profile_dir_of(&exe),
            Some(root.path().join("t/debug").as_path())
        );
    }

    #[test]
    fn a_custom_profile_under_a_target_triple_is_found_by_its_fingerprint_directory() {
        let (root, exe) = layout(
            "pd-triple",
            "t/aarch64-apple-darwin/bench/.fingerprint",
            "t/aarch64-apple-darwin/bench/deps/suite-1",
        );
        assert_eq!(
            profile_dir_of(&exe),
            Some(root.path().join("t/aarch64-apple-darwin/bench").as_path())
        );
    }

    #[test]
    fn a_path_with_no_cargo_marker_above_it_has_no_profile() {
        let root = TempDir::new("pd-none");
        let exe = root.path().join("a/b/c/suite-1");
        fs::create_dir_all(exe.parent().unwrap()).unwrap();
        fs::write(&exe, b"").unwrap();
        // Only this tree is asserted on: nothing is claimed about the
        // directories above the temporary root.
        let inside = profile_dir_of(&exe).is_some_and(|p| p.starts_with(root.path()));
        assert!(!inside);
    }
}
