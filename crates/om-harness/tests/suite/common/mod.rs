//! Helpers shared by the test modules.
//!
//! Provenance: written in this repository (first added in commit dfa1b77,
//! 2026-12-13, "om-harness: tests on real processes and real stores").

use om_harness::ir::harness::{Command, Digest32};
use om_harness::{DirStore, ProcessConfig, ProcessExecutor};
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// SHA-256 of "hello\n", from `sha256sum`.
pub const HELLO_SHA: &str = "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03";
/// SHA-256 of "onetwo", from `sha256sum`.
pub const ONETWO_SHA: &str = "25b6746d5172ed6352966a013d93ac846e1110d5a25e8f183b5931f4688842a1";
/// SHA-256 of "three\n", from `sha256sum`.
pub const THREE_SHA: &str = "f6936912184481f5edd4c304ce27c5a1a827804fc7f329f43d273b8621870776";
/// SHA-256 of the empty string, from `sha256sum`.
pub const EMPTY_SHA: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

static NEXT: AtomicUsize = AtomicUsize::new(0);

/// A directory that is removed when the value is dropped.
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> TempDir {
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        let path =
            std::env::temp_dir().join(format!("om-harness-test-{}-{n}-{tag}", std::process::id()));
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

/// SHA-256 computed by `sha2` directly, not by the crate under test.
pub fn sha(bytes: &[u8]) -> Digest32 {
    Digest32(Sha256::digest(bytes).into())
}

/// Extract the text of a refusal, panicking on any other error.
pub fn refusal(e: OmError) -> String {
    match e {
        OmError::Refused(text) => text,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// A digest from 64 hex digits.
pub fn hex(text: &str) -> Digest32 {
    assert_eq!(text.len(), 64, "{text}");
    let mut out = [0u8; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap();
    }
    Digest32(out)
}

pub fn program(path: &str, args: &[&str]) -> Command {
    Command {
        program: path.as_bytes().to_vec(),
        args: args.iter().map(|a| a.as_bytes().to_vec()).collect(),
    }
}

/// `/bin/sh -c <script>`.
pub fn sh(script: &str) -> Command {
    program("/bin/sh", &["-c", script])
}

pub fn config(dir: &Path) -> ProcessConfig {
    ProcessConfig {
        working_dir: dir.to_path_buf(),
        env: Vec::new(),
        max_output_bytes: 1 << 20,
    }
}

pub fn executor(dir: &Path) -> ProcessExecutor {
    ProcessExecutor::new(config(dir)).unwrap()
}

/// A store in `dir/store-<name>`.
pub fn store(dir: &Path, name: &str) -> DirStore {
    DirStore::open(dir.join(format!("store-{name}"))).unwrap()
}

pub const HELLO: &[u8] = b"hello\n";
pub const ONETWO: &[u8] = b"onetwo";
pub const THREE: &[u8] = b"three\n";
