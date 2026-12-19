//! Helpers shared by the test modules: real programs, built and spawned.
//!
//! Provenance: written in this repository (first added in commit d0638ea,
//! 2026-12-13, "Add the model edge: an HTTP/1.1 port, a protocol peer and a
//! recorder").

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
    PathBuf::from(env!("CARGO_BIN_EXE_om-loop"))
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
