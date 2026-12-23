//! Helpers shared by the test modules.
//!
//! Provenance: written in this repository (first added in commit dfa1b77,
//! 2026-12-13, "om-harness: tests on real processes and real stores").

use om_harness::ir::harness::{
    Action, Budget, Command, Digest32, Dispatch, Ended, JudgeKind, Outcome, Packet, Plan,
    ReceiptBody, Termination, Verdict,
};
use om_harness::{DirStore, Engine, ProcessConfig, ProcessExecutor, RunReport};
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

/// The judge definition digest as `digest.rs` documents it, written out here.
pub fn judge_definition(judge: &JudgeKind) -> Digest32 {
    sha(&[b"om-harness-judge-v1\0".as_slice(), &judge.encode()].concat())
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

pub fn exit_is(code: i32) -> JudgeKind {
    JudgeKind::ExitCodeEquals(code)
}

pub fn contains(text: &str) -> JudgeKind {
    JudgeKind::OutputContains(text.as_bytes().to_vec())
}

/// A packet with a 1-call, 20-second budget.
pub fn packet(label: &str, deps: &[u32], judges: Vec<JudgeKind>, command: Command) -> Packet {
    Packet {
        label: label.as_bytes().to_vec(),
        dependencies: deps.to_vec(),
        judges,
        action: Action::Process(command),
        budget: Budget {
            tool_calls: 1,
            wall_millis: 20_000,
        },
    }
}

pub fn plan(packets: Vec<Packet>) -> Plan {
    Plan::new(packets).unwrap()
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

pub fn run_real(plan: &Plan, dir: &Path, store: &mut DirStore) -> RunReport {
    Engine::with_executor(executor(dir))
        .run(plan, store)
        .unwrap()
}

pub const HELLO: &[u8] = b"hello\n";
pub const ONETWO: &[u8] = b"onetwo";
pub const THREE: &[u8] = b"three\n";

/// Three real commands, each depending on the earlier ones.
pub fn three_packet_plan() -> Plan {
    plan(vec![
        packet(
            "hello",
            &[],
            vec![
                exit_is(0),
                JudgeKind::OutputDigestEquals(hex(HELLO_SHA)),
                contains("ell"),
            ],
            program("/bin/echo", &["hello"]),
        ),
        packet(
            "onetwo",
            &[0],
            vec![
                exit_is(0),
                JudgeKind::OutputLengthWithin { lo: 6, hi: 6 },
                contains("onetwo"),
            ],
            sh("printf one; printf two"),
        ),
        packet(
            "three",
            &[0, 1],
            vec![exit_is(0), JudgeKind::OutputDigestEquals(hex(THREE_SHA))],
            sh("echo three"),
        ),
    ])
}

/// A body that claims a clean Pass for `packet` of `plan`, with `output` as
/// its deliverable. Built here from the documented schemes: this is what a
/// forger who knows the format would write.
pub fn forged_pass(plan: &Plan, packet: usize, output: &[u8]) -> ReceiptBody {
    let judges = &plan.packets()[packet].judges;
    ReceiptBody {
        plan: sha(&plan.encode()),
        packet: packet as u32,
        attempt: 1,
        outcome: Outcome::Pass,
        executor: Digest32([9; 32]),
        termination: Termination::Ran(Ended::Exited(0)),
        output: sha(output),
        output_len: output.len() as u64,
        judges: judges
            .iter()
            .map(|j| om_harness::ir::harness::JudgeVerdict {
                definition: judge_definition(j),
                verdict: Verdict::Pass,
            })
            .collect(),
        tool_calls_used: 1,
        dispatch: Dispatch::Process,
        refusal: None,
        prev: Digest32::ZERO,
        seq: 0,
    }
}

/// The bytes of a log whose digests and links are all correct for `bodies`
/// (their `prev` and `seq` are rewritten), and its head. Anyone who knows the
/// format can do this; the head is what they cannot choose for the caller.
pub fn forge_log(bodies: Vec<ReceiptBody>) -> (Vec<u8>, Digest32) {
    let mut out = Vec::new();
    out.extend_from_slice(b"om-harness-log");
    out.extend_from_slice(&2u16.to_le_bytes());
    let mut head = Digest32::ZERO;
    for (index, mut body) in bodies.into_iter().enumerate() {
        body.prev = head;
        body.seq = index as u64;
        let bytes = body.encode();
        head = sha(&bytes);
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&bytes);
        out.extend_from_slice(&head.0);
    }
    (out, head)
}

/// Where each frame of a log sits in its bytes.
pub struct Frame {
    pub start: usize,
    pub body_at: usize,
    pub body_len: usize,
    pub end: usize,
}

pub fn frames(log: &[u8]) -> Vec<Frame> {
    let mut found = Vec::new();
    let mut pos = 16;
    while pos < log.len() {
        let len = u32::from_le_bytes(log[pos..pos + 4].try_into().unwrap()) as usize;
        found.push(Frame {
            start: pos,
            body_at: pos + 4,
            body_len: len,
            end: pos + 4 + len + 32,
        });
        pos += 4 + len + 32;
    }
    found
}

/// `log` with the bytes of receipt `index`'s body that differ between `old`
/// and `new` rewritten, and its stored digest left alone.
pub fn patch_body(log: &[u8], index: usize, old: &ReceiptBody, new: &ReceiptBody) -> Vec<u8> {
    let (a, b) = (old.encode(), new.encode());
    assert_eq!(a.len(), b.len(), "a patch must not change the length");
    assert_ne!(a, b, "the patch changes nothing");
    let frame = &frames(log)[index];
    assert_eq!(frame.body_len, a.len());
    let mut out = log.to_vec();
    for (at, (x, y)) in a.iter().zip(&b).enumerate() {
        if x != y {
            out[frame.body_at + at] = *y;
        }
    }
    out
}
