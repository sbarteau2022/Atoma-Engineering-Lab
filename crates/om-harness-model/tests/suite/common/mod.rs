//! Helpers shared by the test modules: real programs, built and spawned.
//!
//! Provenance: written in this repository (first added in commit d0638ea,
//! 2026-12-13, "Add the model edge: an HTTP/1.1 port, a protocol peer and a
//! recorder").

use om_harness::ir::harness_loop::{
    Disposition, EntryKind, LoopOutcome, LoopPlan, ToolDecl, ToolTarget, TurnBody,
};
use om_harness::{replay_loop, DirStore, LoopLog};
use om_harness_model::{HttpConfig, HttpModelPort};
use om_ir::digest::Digest32;
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

static NEXT: AtomicUsize = AtomicUsize::new(0);

/// A directory that is removed when the value is dropped.
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> TempDir {
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!(
            "om-harness-model-test-{}-{n}-{tag}",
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

/// Whether a folder this process makes by the system's own call stands open
/// to other accounts, which is a matter of the process's umask. Some tests
/// show that a command closed a folder it made (mode 0700) where the umask
/// alone would have left it open. Under a umask that closes every new
/// folder such a test shows nothing of the command; it asks here and says
/// so (`NOT CHECKED (machine): ...`). `dir` is a directory of the test's
/// own; the folder made in it to ask is removed again.
pub fn umask_leaves_a_new_folder_open(dir: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    let probe = dir.join("umask-probe");
    std::fs::create_dir(&probe).unwrap();
    let mode = std::fs::metadata(&probe).unwrap().permissions().mode();
    std::fs::remove_dir(&probe).unwrap();
    mode & 0o077 != 0
}

/// The line a test prints when [`umask_leaves_a_new_folder_open`] answers
/// no: `what` is what the test would have shown of the command.
pub fn say_the_umask_hides(what: &str) {
    eprintln!(
        "NOT CHECKED (machine): {what}. The umask of this process closes every new folder, so \
         the folder has mode 0700 with or without the command's own rule. Run the test under \
         umask 022 to check it."
    );
}

/// Writes the standard pump task text to `task.txt` in `dir` and returns its path.
pub fn task_file(dir: &TempDir) -> PathBuf {
    let path = dir.path().join("task.txt");
    std::fs::write(&path, "Look at the pump and say what is wrong.").unwrap();
    path
}

pub fn sha(bytes: &[u8]) -> Digest32 {
    Digest32(Sha256::digest(bytes).into())
}

/// A digest from 64 hex digits (after trimming), panicking if the length is
/// not 64.
pub fn hex(text: &str) -> Digest32 {
    let text = text.trim();
    assert_eq!(text.len(), 64, "{text}");
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap();
    }
    Digest32(out)
}

/// A digest from hex digits (after trimming), without a length check.
pub fn hex_unchecked(text: &str) -> Digest32 {
    let text = text.trim();
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap();
    }
    Digest32(out)
}

pub fn write(root: &Path, path: &str, text: &str) {
    let full = root.join(path);
    std::fs::create_dir_all(full.parent().unwrap()).unwrap();
    std::fs::write(full, text).unwrap();
}

/// Builds one target of `package` (`flag` is `--example` or `--bin`, `kind`
/// the word cargo reports for it) with the cargo that runs the tests and
/// returns the path cargo itself reports for the built program. Nothing
/// about the layout of the target directory is assumed: cargo 1.100 changed
/// it, and a helper that inferred the profile directory from markers failed
/// on the M1 whenever a script, not cargo, had created the target directory.
/// The profile follows the test build: release when debug assertions are
/// off, else the default; the path is cargo's in either case.
fn build_target(package: &str, flag: &str, kind: &str, name: &str) -> PathBuf {
    let mut cargo = Command::new(env!("CARGO"));
    cargo.args([
        "build",
        "--offline",
        "--message-format=json-render-diagnostics",
        "--package",
        package,
        flag,
        name,
    ]);
    if !cfg!(debug_assertions) {
        cargo.arg("--release");
    }
    let out = cargo
        .output()
        .unwrap_or_else(|e| panic!("cannot run cargo (error=\"{e}\")"));
    assert!(
        out.status.success(),
        "building the {kind} {name} failed (status={}, stderr=\"{}\")",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout)
        .unwrap_or_else(|e| panic!("cargo wrote output that is not UTF-8 (error=\"{e}\")"));
    let mut found = None;
    for line in stdout.lines() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap_or_else(|e| {
            panic!("cargo wrote a line that is not JSON (error=\"{e}\", line=\"{line}\")")
        });
        let is_kind = v["target"]["kind"]
            .as_array()
            .is_some_and(|k| k.iter().any(|x| x == kind));
        if v["reason"] == "compiler-artifact" && v["target"]["name"] == name && is_kind {
            let exe = v["executable"]
                .as_str()
                .unwrap_or_else(|| panic!("cargo reported the {kind} {name} with no executable"));
            found = Some(PathBuf::from(exe));
        }
    }
    let path = found.unwrap_or_else(|| {
        panic!("cargo reported no artifact for the {kind} {name} (package={package})")
    });
    assert!(path.is_file(), "the {kind} is not at {}", path.display());
    path
}

fn build_example(package: &str, example: &str) -> PathBuf {
    build_target(package, "--example", "example", example)
}

/// The `om-server` binary, built as it ships (default features): the relay
/// test drives the harness command through it.
pub fn om_server_path() -> PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| build_target("om-server", "--bin", "bin", "om-server"))
        .clone()
}

/// The app edge's `om-ares`, which starts this crate's `om-loop`.
pub fn om_ares_path() -> PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| build_target("om-ares", "--bin", "bin", "om-ares"))
        .clone()
}

pub fn peer_path() -> PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| build_example("om-harness-model", "om-protocol-peer"))
        .clone()
}

pub fn mcp_server_path() -> PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| build_example("om-harness-mcp", "om-mcp-test-server"))
        .clone()
}

/// The MCP test server over Streamable HTTP (packet MCP-HTTP).
pub fn mcp_http_server_path() -> PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| build_example("om-harness-mcp", "om-mcp-http-test-server"))
        .clone()
}

/// `om-loop`, with the `om-report` it starts at every close (packet AGG-1)
/// built beside it: cargo builds a dependency's library for the tests, not
/// its program.
pub fn recorder_path() -> PathBuf {
    let me = PathBuf::from(env!("CARGO_BIN_EXE_om-loop"));
    report_path_beside(&me);
    me
}

/// Moves a record and the report om-loop compiled beside it at close
/// (packet AGG-1) together, so the next run into `from` has neither.
pub fn move_record(from: &Path, to: &Path) {
    std::fs::rename(from, to).unwrap();
    let report = |d: &Path| om_harness_model::aggregate::report_dir(d).unwrap();
    if report(from).exists() {
        std::fs::rename(report(from), report(to)).unwrap();
    }
}

/// Builds `om-report` once and checks it stands beside `om_loop`.
pub fn report_path_beside(om_loop: &Path) -> PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    let built = PATH
        .get_or_init(|| build_target("om-report", "--bin", "bin", "om-report"))
        .clone();
    assert_eq!(
        built.parent(),
        om_loop.parent(),
        "om-report was built at {} and om-loop is at {}: the automatic report needs them side by side",
        built.display(),
        om_loop.display()
    );
    built
}

/// Runs `om-loop index` over `out` into `dir/telemetry.db`, once plain and
/// once with `--verify`, asserting both succeed. Shared by the option suites
/// that exercise indexing after a recorded run. A decision's inputs are told
/// apart by their roles, so only those that name several things repeat.
pub fn indexed(dir: &TempDir, out: &Path) {
    let mut seen = std::collections::BTreeSet::new();
    for i in om_telemetry::project_folder(out).unwrap().decision_inputs {
        let several = ["handed", "cut", "tool"].contains(&i.role.as_str());
        let new = seen.insert((i.entry_seq, i.ordinal, i.role.clone()));
        assert!(new || several, "two inputs of role {}: {i:?}", i.role);
    }
    let db = dir.path().join("telemetry.db");
    for flags in [&[][..], &["--verify"][..]] {
        let done = Command::new(recorder_path())
            .arg("index")
            .args(flags)
            .arg(&db)
            .arg(out)
            .output()
            .unwrap();
        assert!(
            done.status.success(),
            "status={} stdout={} stderr={}",
            done.status,
            String::from_utf8_lossy(&done.stdout),
            String::from_utf8_lossy(&done.stderr)
        );
    }
}

pub fn record(peer: &Peer, out: &Path, task: &Path, extra: &[&str]) -> Output {
    names_no_proxy(&mut Command::new(recorder_path()))
        .args(["--endpoint", &peer.base(), "--model", "peer-model", "--out"])
        .arg(out)
        .args(extra)
        .arg(task)
        .output()
        .expect("the recorder did not start")
}

/// A running protocol peer (see `examples/protocol_peer.rs`): a real server
/// process serving one fixture per connection. It is stopped, by its own
/// handle, when dropped.
pub struct Peer {
    child: Child,
    pub addr: String,
    pub dir: TempDir,
}

impl Peer {
    /// `fixtures` are script lines (fields separated by a tab).
    pub fn start(fixtures: &[&str]) -> Peer {
        let dir = TempDir::new("peer");
        std::fs::create_dir_all(dir.path().join("requests")).unwrap();
        let script = dir.path().join("script.txt");
        std::fs::write(&script, fixtures.join("\n") + "\n").unwrap();
        let mut child = Command::new(peer_path())
            .arg("--script")
            .arg(&script)
            .arg("--log-dir")
            .arg(dir.path().join("requests"))
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("the protocol peer did not start");
        let mut line = String::new();
        BufReader::new(child.stdout.as_mut().unwrap())
            .read_line(&mut line)
            .expect("the peer printed no address");
        let addr = line
            .trim()
            .strip_prefix("listening ")
            .unwrap_or_else(|| panic!("the peer said {line:?}"))
            .to_string();
        Peer { child, addr, dir }
    }

    pub fn base(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// The bytes of the nth request (from 1) the peer received.
    pub fn request(&self, n: usize) -> Vec<u8> {
        std::fs::read(
            self.dir
                .path()
                .join("requests")
                .join(format!("request-{n}.bin")),
        )
        .unwrap_or_else(|e| panic!("the peer logged no request {n}: {e}"))
    }

    /// The body of the nth request.
    pub fn request_body(&self, n: usize) -> Vec<u8> {
        let bytes = self.request(n);
        let at = bytes
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .unwrap_or_else(|| panic!("request {n} has no head"));
        bytes[at + 4..].to_vec()
    }
}

impl Drop for Peer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A port to a peer, with the context window stated by the operator so no
/// probe is made.
pub fn port_for(peer: &Peer) -> HttpModelPort {
    let mut config = HttpConfig::new(&peer.base(), "peer-model");
    config.context_window = Some(8192);
    HttpModelPort::connect(config).unwrap().0
}

/// Takes the variables that name a proxy out of what `command` will have:
/// a run says when the machine names one, so without this the machine the
/// test runs on would decide a line of its record.
pub fn names_no_proxy(command: &mut Command) -> &mut Command {
    for name in ["http", "https", "all"] {
        command.env_remove(format!("{name}_proxy"));
        command.env_remove(format!("{}_PROXY", name.to_uppercase()));
    }
    command
}

/// An address nothing listens on.
pub fn dead_base() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    format!("http://{addr}")
}

/// The ` closes=NAME,...` word `run.txt` carries after the jail's words:
/// the names of what the jail closes on this machine, asked of the
/// jail itself and not copied from the program under test. The list is
/// shorter on a kernel that cannot scope signals and abstract sockets.
pub fn closes_word(network: om_harness::jail::Network) -> String {
    let jail = om_harness::Jail::new(Vec::new(), Vec::new(), network)
        .expect("this machine cannot hold the jail");
    let names = jail.closes();
    // Seatbelt's profile is one rule for all, beside the descriptors and the
    // network; Linux names each thing its jail closes.
    assert!(
        names.len() >= if MAC { 3 } else { 5 },
        "the jail closes fewer things than it names: {names:?}"
    );
    format!(" closes={}", names.join(","))
}

/// Asserts that `result` exited with `code` and returns its stderr.
pub fn refused(result: &Output, code: i32) -> String {
    assert_eq!(
        result.status.code(),
        Some(code),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    String::from_utf8(result.stderr.clone()).unwrap()
}

/// Asserts that `result` succeeded, printing its output on failure.
pub fn ok(result: &Output) {
    assert!(
        result.status.success(),
        "status={} stdout={} stderr={}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
}

/// Asserts that `result` succeeded and returns its stdout as a string.
pub fn ok_stdout(result: &Output) -> String {
    assert!(
        result.status.success(),
        "status={} stdout={} stderr={}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    String::from_utf8(result.stdout.clone()).unwrap()
}

pub fn messages(body: &[u8]) -> Vec<serde_json::Value> {
    let v: serde_json::Value = serde_json::from_slice(body).unwrap();
    v["messages"].as_array().unwrap().clone()
}

/// Shared copy of the `om_loop` helper used by the option test modules that
/// drive `om-loop` with a fixed context window and a token ceiling.
pub fn om_loop_ceiling(peer: &Peer, out: &Path, task: &Path, extra: &[&str]) -> Output {
    names_no_proxy(&mut Command::new(recorder_path()))
        .args(["--endpoint", &peer.base(), "--model", "peer-model", "--out"])
        .arg(out)
        .args(["--context-window", "8192", "--token-ceiling", "200000"])
        .args(extra)
        .arg(task)
        .output()
        .expect("om-loop did not start")
}

/// Shared copy of the `om_loop` helper used by the option test modules that
/// drive `om-loop` with a fixed context window and unlimited tokens.
pub fn om_loop_unlimited(peer: &Peer, out: &Path, task: &Path, extra: &[&str]) -> Output {
    names_no_proxy(&mut Command::new(recorder_path()))
        .args(["--endpoint", &peer.base(), "--model", "peer-model", "--out"])
        .arg(out)
        .args(["--context-window", "8192", "--tokens-unlimited"])
        .args(extra)
        .arg(task)
        .output()
        .expect("om-loop did not start")
}

/// Shared copy of the `om_loop` helper used by the modules that pass the
/// full argument list straight to `om-loop`.
pub fn om_loop_args(args: &[&str]) -> Output {
    names_no_proxy(&mut Command::new(recorder_path()))
        .args(args)
        .output()
        .expect("om-loop did not start")
}

/// The `TurnBody` entries of a verified log, in order.
pub fn turns(log: &LoopLog) -> Vec<TurnBody> {
    log.entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Turn(t) => Some(t.clone()),
            _ => None,
        })
        .collect()
}

/// The `shell` tool of the plans of before 2026-12-22, from the plan of a
/// run recorded then (`evidence/harness/hw1/defaults-2b606f5`).
pub fn shell_of_before() -> ToolDecl {
    let plan = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../evidence/harness/hw1/defaults-2b606f5/plan.bin");
    let plan = LoopPlan::decode(&std::fs::read(plan).unwrap()).unwrap();
    plan.tool(b"shell").unwrap().1.clone()
}

/// What `om-loop` built for the same options before 2026-12-22: `plan` with
/// the shell of then and the calls not typed (packet KIT-3), which is a plan
/// of version 11 to 16. `om-loop` has no option for it any more; a recorded
/// plan of it still replays, and the digests of then pin that nothing else
/// in the plan changed.
pub fn as_built_before_typed_calls(plan: &LoopPlan) -> LoopPlan {
    let was = shell_of_before();
    let ToolTarget::Process(was_run) = &was.target else {
        panic!("the shell of before is not a process tool");
    };
    let mut parts = plan.parts().clone();
    parts.policy.typed_calls = false;
    parts.policy.lean_reset = false;
    // Packet TAP-ON: every run reads the run control after each attempt
    // and tool since the tap became the default; the build before did not.
    parts.policy.hooks = false;
    for tool in &mut parts.tools {
        if tool.offer.name == b"restate" {
            for param in &mut tool.offer.params {
                let now = String::from_utf8(param.description.clone()).unwrap();
                param.description = now.replace("none if there is none", "empty if none").into();
            }
        }
        if tool.offer.name == b"shell" {
            tool.offer.description = was.offer.description.clone();
            let ToolTarget::Process(run) = &mut tool.target else {
                panic!("the shell is not a process tool");
            };
            run.program = was_run.program.clone();
            run.fixed_args = was_run.fixed_args.clone();
        }
    }
    LoopPlan::new(parts).unwrap()
}

/// The plan and the verified log of a run folder, replayed from its store.
pub fn read_run(out: &std::path::Path) -> (LoopPlan, LoopLog) {
    let plan = LoopPlan::decode(&std::fs::read(out.join("plan.bin")).unwrap()).unwrap();
    let head = hex(&std::fs::read_to_string(out.join("loop.head")).unwrap());
    let log = LoopLog::read_verified(&out.join("loop.log"), head).unwrap();
    let again = replay_loop(&plan, &log, &DirStore::open(out.join("store")).unwrap()).unwrap();
    assert_eq!(again.log.head(), head, "replay gave another chain");
    (plan, log)
}

/// What `run` gives, or a failure when it has not come back after 20 s: a
/// read that waits for a pipe's other end never does.
pub fn comes_back<T: Send + 'static>(run: impl FnOnce() -> T + Send + 'static) -> T {
    let (tell, told) = std::sync::mpsc::channel();
    std::thread::spawn(move || tell.send(run()));
    told.recv_timeout(Duration::from_secs(20))
        .expect("it did not come back")
}

pub fn mkfifo(path: &Path) {
    let made = Command::new("mkfifo").arg(path).status().unwrap();
    assert!(made.success());
}

/// The bytes of a turns file holding `turns` (turn 2 first).
pub fn write_turns(turns: &[Vec<u8>]) -> Vec<u8> {
    let mut out = om_harness_model::turns_file::TURNS_HEADER.to_vec();
    for (i, t) in turns.iter().enumerate() {
        out.extend_from_slice(format!("turn {} {}\n", i + 2, t.len()).as_bytes());
        out.extend_from_slice(t);
        out.push(b'\n');
    }
    out
}

pub fn json_call(id: &str, tool: &str, args: serde_json::Value) -> String {
    format!("call\t{id}\t{tool}\t{args}")
}

/// The names of the tools a recorded request offers.
pub fn offered(peer: &Peer, n: usize) -> Vec<String> {
    let body: serde_json::Value = serde_json::from_slice(&peer.request_body(n)).unwrap();
    body["tools"].as_array().map_or(Vec::new(), |tools| {
        tools
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap().to_string())
            .collect()
    })
}

pub fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// The task most of the option tests give.
pub const TASK: &str = "Look at the pump and say what is wrong.";

pub fn restate(id: &str) -> String {
    restate_of(id, TASK)
}

pub fn restate_of(id: &str, goal: &str) -> String {
    let args =
        serde_json::json!({"attempts": "", "gates": "", "goal": goal, "next_step": "finish"});
    json_call(id, "restate", args)
}

pub const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

pub const USER_RS: &str = "\
use crate::kind::Kind;

pub fn name(k: &Kind) -> &'static str {
    match k {
        Kind::A => \"a\",
        Kind::B => \"b\",
    }
}
";

pub fn mode_of(dir: &Path) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(dir).unwrap().permissions().mode() & 0o7777
}

pub fn lines_with<'a>(text: &'a str, prefix: &str) -> Vec<&'a str> {
    text.lines().filter(|l| l.starts_with(prefix)).collect()
}

pub fn head_of(out: &Path) -> String {
    std::fs::read_to_string(out.join("dispatch.head"))
        .unwrap()
        .trim()
        .to_string()
}

pub fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

pub fn call(id: &str, tool: &str, args: serde_json::Value) -> String {
    format!("call\t{id}\t{tool}\t{args}")
}

pub const KIND_RS: &str = "\
pub enum Kind {
    A,
    B,
}

impl Kind {
    pub fn tag(&self) -> u8 {
        match self {
            Kind::A => 1,
            Kind::B => 2,
        }
    }
}
";

pub fn run_txt(out: &Path) -> String {
    std::fs::read_to_string(out.join("run.txt")).unwrap()
}

pub fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), &target).unwrap();
        }
    }
}

pub fn outcome(log: &LoopLog) -> LoopOutcome {
    match log.entries().last().unwrap().body().kind {
        EntryKind::Close { outcome, .. } => outcome,
        ref other => panic!("{other:?}"),
    }
}

pub fn dispositions(log: &om_harness::LoopLog) -> Vec<Disposition> {
    log.entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Turn(t) => Some(t.calls.iter().map(|c| c.disposition.clone())),
            _ => None,
        })
        .flatten()
        .collect()
}

/// This machine's jail is Seatbelt: the tests run on a Mac.
pub const MAC: bool = cfg!(target_os = "macos");

/// What a test's command runs to print the mode of `path` in octal, with
/// GNU's `stat` or a Mac's.
pub fn stat_mode(path: &str) -> String {
    match MAC {
        true => format!("stat -f %Mp%Lp {path} | sed 's/^0//'"),
        false => format!("stat -c %a {path}"),
    }
}

/// The options with which a command of the jail can change the mode of
/// `folder` and of what is in it. Landlock holds no mode, so it needs none.
/// Seatbelt takes a change of mode for a write and refuses it outside what
/// the command may write, so a Mac's run is given the folder.
pub fn may_chmod(folder: &Path) -> Vec<&str> {
    match MAC {
        true => vec!["--shell-write", folder.to_str().unwrap()],
        false => Vec::new(),
    }
}

/// This system's jail as the start line and `run.txt` name it, with
/// `network` after it.
pub fn jail_words(network: &str) -> String {
    let jail = match MAC {
        true => "seatbelt-jail",
        false => "landlock-jail-2 devices=named capabilities=none",
    };
    format!("os={jail} {network}")
}

/// What `credential-reach:` says on a system with no way to hide a process,
/// after the variable's name.
pub const NOT_HIDDEN: &str = ": held by a process that is not hidden on this system (it has no switch that closes a process to the others of its user), so every process of this user can read the variable from it, and root can. Run it on Linux, or as a user that runs nothing else.";
