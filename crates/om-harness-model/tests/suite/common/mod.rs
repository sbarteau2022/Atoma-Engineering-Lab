//! Helpers shared by the test modules: real programs, built and spawned.

use om_harness_model::{HttpConfig, HttpModelPort};
use om_ir::harness::Digest32;
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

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

pub fn sha(bytes: &[u8]) -> Digest32 {
    Digest32(Sha256::digest(bytes).into())
}

/// The cargo profile directory a test executable was built into: the nearest
/// directory above it that cargo marks as one. It holds `.fingerprint`, or it
/// sits directly under the target root (which holds `CACHEDIR.TAG`). The
/// depth is not fixed: older cargo puts tests in `<profile>/deps/`, cargo
/// 1.100 in `<profile>/build/<package>/<hash>/out/`. The same rule, with its
/// tests over real layouts, is in om-harness-mcp's suite; a fixed depth here
/// failed 28 tests of this suite on the M1.
fn profile_dir_of(exe: &Path) -> Option<&Path> {
    exe.ancestors().skip(1).find(|d| {
        d.join(".fingerprint").is_dir()
            || d.parent().is_some_and(|t| t.join("CACHEDIR.TAG").is_file())
    })
}

/// Builds `example` of `package` with the cargo that runs the tests, into the
/// same target directory and profile, and returns where cargo put it.
fn build_example(package: &str, example: &str) -> PathBuf {
    let exe = std::env::current_exe().expect("the test's own path is unknown");
    let profile_dir = profile_dir_of(&exe)
        .unwrap_or_else(|| panic!("no profile directory above {}", exe.display()));
    let profile = profile_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_else(|| panic!("unreadable profile directory {}", profile_dir.display()));
    let mut cargo = Command::new(env!("CARGO"));
    cargo.args([
        "build",
        "--offline",
        "--package",
        package,
        "--example",
        example,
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
        .unwrap_or_else(|e| panic!("cannot run cargo (error=\"{e}\")"));
    assert!(
        out.status.success(),
        "building the example {example} failed (status={}, stderr=\"{}\")",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let path = profile_dir.join("examples").join(example);
    assert!(path.is_file(), "the example is not at {}", path.display());
    path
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

pub fn recorder_path() -> PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| build_example("om-harness-model", "om-loop-record"))
        .clone()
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

/// An address nothing listens on.
pub fn dead_base() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    format!("http://{addr}")
}
