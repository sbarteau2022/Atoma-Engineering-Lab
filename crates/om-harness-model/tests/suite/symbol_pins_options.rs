//! Symbol pins through `om-loop` as the program it is (packet CODE-PIN):
//! `--symbol-pins` on a run under `--code` and `--graph-depth`, against the
//! protocol peer (a conformance fixture, not a model: each test chooses the
//! replies), and `om-loop code seams --symbol-pins`, both over a small cargo
//! workspace the test writes.
//!
//! The peer's `call` fixture reports 20 prompt and 9 completion tokens, and
//! with `--context-window 8192` a reply may take 2048 tokens, so under a
//! trigger of 200 permille a reset is due at every turn start where one is
//! allowed (see `ctx1b_options`).
//!
//! Provenance: written in this repository (packet CODE-PIN, 2026-12-21). No
//! code from other repositories; every file below is written by the test.

use super::common::*;
use om_harness::agent::sitrep::facts_from_folder;
use om_harness::ir::harness_loop::{EntryKind, HandedBody, LoopPlan, PinRule};
use om_harness::{replay_loop, sha256, DirStore, LoopLog};
use om_ir::digest::Digest32;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
const TASK: &str = "Add a variant to Kind.";

const KIND_HEAD: &str = "\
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

/// `KIND_HEAD` and a long function after it: 2,400 bytes of filler, more
/// than the run's file budget, while the symbol `Kind` is 31 bytes.
fn kind_rs() -> String {
    format!(
        "{KIND_HEAD}\npub fn filler() -> u32 {{\n{}    0\n}}\n",
        "    0 +\n".repeat(300)
    )
}

const USER_RS: &str = "\
use crate::kind::Kind;

pub fn name(k: &Kind) -> &'static str {
    match k {
        Kind::A => \"a\",
        Kind::B => \"b\",
    }
}
";

fn write(root: &Path, path: &str, text: &str) {
    let full = root.join(path);
    std::fs::create_dir_all(full.parent().unwrap()).unwrap();
    std::fs::write(full, text).unwrap();
}

/// One cargo workspace of one member: the enum and its filler, and a match
/// over the enum in another file.
fn repo(dir: &TempDir) -> PathBuf {
    let root = dir.path().join("repo");
    write(
        &root,
        "Cargo.toml",
        "[workspace]\nmembers = [\"k\"]\nresolver = \"2\"\n",
    );
    write(
        &root,
        "k/Cargo.toml",
        "[package]\nname = \"k\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write(&root, "k/src/lib.rs", "pub mod kind;\npub mod user;\n");
    write(&root, "k/src/kind.rs", &kind_rs());
    write(&root, "k/src/user.rs", USER_RS);
    root
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn status(result: &Output, code: i32) -> String {
    assert_eq!(
        result.status.code(),
        Some(code),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    String::from_utf8(if code == 0 {
        result.stdout.clone()
    } else {
        result.stderr.clone()
    })
    .unwrap()
}

fn json_call(id: &str, tool: &str, args: serde_json::Value) -> String {
    format!("call\t{id}\t{tool}\t{args}")
}

fn restate(id: &str) -> String {
    json_call(
        id,
        "restate",
        serde_json::json!({"attempts": "", "gates": "", "goal": TASK, "next_step": "finish"}),
    )
}

fn hex(text: &str) -> Digest32 {
    let text = text.trim();
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap();
    }
    Digest32(out)
}

/// A run of `om-loop` under a reset trigger of 200 permille on the
/// workspace `root`; with `--graph-depth` among `extra`, a file budget of
/// 50 permille.
fn run(peer: &Peer, out: &Path, task: &Path, root: &Path, extra: &[&str]) -> Output {
    let budget: &[&str] = if extra.contains(&"--graph-depth") {
        &["--graph-file-budget-permille", "50"]
    } else {
        &[]
    };
    Command::new(recorder_path())
        .args(["--endpoint", &peer.base(), "--model", "peer-model", "--out"])
        .arg(out)
        .args(["--context-window", "8192", "--tokens-unlimited"])
        .args([
            "--reset-trigger-permille",
            "200",
            "--workspace",
            s(root),
            "--workspace-commit",
            COMMIT,
        ])
        .args(budget)
        .args(extra)
        .arg(task)
        .output()
        .expect("om-loop did not start")
}

/// A run with `--symbol-pins`: the plan is version 15. Reset 1 follows a
/// whole read of kind.rs and no symbol read: the whole file is the pin, it
/// does not fit the budget and is cut. Reset 2 follows a symbol read of
/// `Kind`: the file is handed in by that symbol, on the wire, and fits.
/// `run.txt` states each rule and saving; the run replays and its facts
/// verify. The flag refuses what it cannot mean, before a plan exists.
#[test]
fn a_run_with_symbol_pins_hands_in_the_symbols_read_on_the_wire() {
    let dir = TempDir::new("pins-run");
    let root = repo(&dir);
    let task = dir.path().join("task.txt");
    std::fs::write(&task, TASK).unwrap();

    // Fail loud, before a plan exists.
    let none = Peer::start(&["finish-call"]);
    for (flags, words) in [
        (
            &["--code", "--symbol-pins"][..],
            "om-loop: --symbol-pins needs --graph-depth",
        ),
        (
            &["--graph-depth", "2", "--symbol-pins"][..],
            "om-loop: --symbol-pins needs --code",
        ),
        (
            &[
                "--graph-depth",
                "2",
                "--code",
                "--symbol-pins",
                "--pre-live-plan",
            ][..],
            "om-loop: --symbol-pins and --pre-live-plan",
        ),
    ] {
        let usage = dir.path().join("usage");
        let e = status(&run(&none, &usage, &task, &root, flags), 2);
        assert!(e.starts_with(words), "{e}");
        assert!(!usage.join("plan.bin").exists());
    }

    let peer = Peer::start(&[
        &json_call(
            "c1",
            "file_read",
            serde_json::json!({"path": "k/src/kind.rs"}),
        ),
        &restate("r1"),
        &json_call(
            "c2",
            "symbol_read",
            serde_json::json!({"path": "k/src/kind.rs", "name": "Kind"}),
        ),
        &restate("r2"),
        "finish-call",
    ]);
    let out = dir.path().join("run");
    status(
        &run(
            &peer,
            &out,
            &task,
            &root,
            &["--graph-depth", "2", "--code", "--symbol-pins"],
        ),
        0,
    );
    let text = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(text.contains("outcome: Finished"), "{text}");
    assert!(text.contains("replay: the same chain"), "{text}");

    let plan = LoopPlan::decode(&std::fs::read(out.join("plan.bin")).unwrap()).unwrap();
    assert_eq!(&plan.encode()[12..14], &[20, 0]);
    assert!(plan.parts().policy.graph.unwrap().symbol_pins);
    let head = hex(&std::fs::read_to_string(out.join("loop.head")).unwrap());
    let log = LoopLog::read_verified(&out.join("loop.log"), head).unwrap();
    let again = replay_loop(&plan, &log, &mut DirStore::open(out.join("store")).unwrap()).unwrap();
    assert_eq!(again.log.head(), head);
    facts_from_folder(&out).unwrap();

    let handed: Vec<HandedBody> = log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Handed(h) => Some(h.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(handed.len(), 2);
    let commit: Vec<u8> = (0..20)
        .map(|i| u8::from_str_radix(&COMMIT[2 * i..2 * i + 2], 16).unwrap())
        .collect();
    let kind = kind_rs();
    let mut pre = b"om-file-v1\0k/src/kind.rs\0".to_vec();
    pre.extend_from_slice(&commit);
    pre.push(0);
    pre.extend_from_slice(kind.as_bytes());
    let key = sha256(&pre);
    // 50 permille of 8192 tokens at 4 bytes a token.
    let budget = 8192 * 50 / 1000 * 4;
    assert_eq!(handed[0].budget_bytes, budget);
    // Reset 1: no symbol read, the whole file does not fit: cut.
    assert_eq!(
        (&handed[0].handed, &handed[0].cut, &handed[0].pins),
        (&Vec::new(), &vec![key], &Some(Vec::new()))
    );
    // Reset 2: by the symbol read.
    assert_eq!(handed[1].handed, [key]);
    assert!(handed[1].cut.is_empty());
    let pin = &handed[1].pins.as_ref().unwrap()[0];
    let PinRule::Symbols(symbols) = &pin.rule else {
        panic!("{pin:?}")
    };
    assert_eq!(symbols.len(), 1);
    assert_eq!((symbols[0].start, symbols[0].end), (0, 31));
    assert_eq!(symbols[0].content, sha256(&kind.as_bytes()[0..31]));
    assert!(pin.whole_bytes > budget && pin.pinned_bytes < budget);
    assert_eq!(handed[1].file_bytes, pin.pinned_bytes);

    // On the wire: request 4 is the first after reset 2.
    let body: serde_json::Value = serde_json::from_slice(&peer.request_body(4)).unwrap();
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 3, "{body}");
    let pinned = messages[1]["content"].as_str().unwrap();
    assert_eq!(pinned.len() as u64, pin.pinned_bytes);
    assert!(
        pinned.starts_with(&format!(
            "== file k/src/kind.rs at commit {COMMIT} (key sha256={key}, {} bytes, {} lines), 1 symbols as read in this run; the rest of the file is not shown\n-- symbol Kind at bytes 0..31, lines 1..4 (sha256={}, surface sha256=",
            kind.len(),
            kind.lines().count(),
            sha256(&kind.as_bytes()[0..31])
        )) && pinned.ends_with(")\npub enum Kind {\n    A,\n    B,\n}\n"),
        "{pinned}"
    );
    assert!(!pinned.contains("filler"), "{pinned}");
    let report = messages[2]["content"].as_str().unwrap();
    assert!(
        report.contains(&format!(
            "  pinned k/src/kind.rs (key sha256={key}): 1 symbols, {} of {} bytes, {} saved\n",
            pin.pinned_bytes,
            pin.whole_bytes,
            pin.whole_bytes - pin.pinned_bytes
        )),
        "{report}"
    );

    // run.txt: one line per handed file and one per reset.
    for line in [
        "symbol_pins: reset=1 files=0 pinned_bytes=0 whole_bytes=0 saved_bytes=0 cut=1\n".to_string(),
        format!(
            "symbol_pin: reset=2 key={key} rule=symbols(1) pinned_bytes={} whole_bytes={} saved_bytes={}\n",
            pin.pinned_bytes,
            pin.whole_bytes,
            pin.whole_bytes - pin.pinned_bytes
        ),
        format!(
            "symbol_pins: reset=2 files=1 pinned_bytes={} whole_bytes={} saved_bytes={} cut=0\n",
            pin.pinned_bytes,
            pin.whole_bytes,
            pin.whole_bytes - pin.pinned_bytes
        ),
    ] {
        assert!(text.contains(&line), "{line:?} not in {text}");
    }

    // Without the flag the same run pins whole files: version 11, no pins,
    // no pin line, and kind.rs is cut at both resets.
    let peer = Peer::start(&[
        &json_call(
            "c1",
            "file_read",
            serde_json::json!({"path": "k/src/kind.rs"}),
        ),
        &restate("r1"),
        &json_call(
            "c2",
            "symbol_read",
            serde_json::json!({"path": "k/src/kind.rs", "name": "Kind"}),
        ),
        &restate("r2"),
        "finish-call",
    ]);
    let plain = dir.path().join("plain");
    status(
        &run(
            &peer,
            &plain,
            &task,
            &root,
            &["--graph-depth", "2", "--code"],
        ),
        0,
    );
    let plan = LoopPlan::decode(&std::fs::read(plain.join("plan.bin")).unwrap()).unwrap();
    assert_eq!(&plan.encode()[12..14], &[20, 0]);
    let text = std::fs::read_to_string(plain.join("run.txt")).unwrap();
    assert!(!text.contains("symbol_pin"), "{text}");
    let head = hex(&std::fs::read_to_string(plain.join("loop.head")).unwrap());
    let log = LoopLog::read_verified(&plain.join("loop.log"), head).unwrap();
    for e in log.entries() {
        if let EntryKind::Handed(h) = &e.body().kind {
            assert_eq!(
                (&h.handed, &h.cut, &h.pins),
                (&Vec::new(), &vec![key], &None)
            );
        }
    }
}

/// `om-loop code seams --symbol-pins` prints the seams text of before, byte
/// for byte, then what a reset under the symbol pin rule would pin for the
/// hard seam set and for the hard and soft one: per file, the symbols the
/// sites lie in and the bytes of that message against the whole-file
/// message. The flag is refused on `code digest`.
#[test]
fn code_seams_with_symbol_pins_prints_the_pin_cost_after_the_text_of_before() {
    let dir = TempDir::new("pins-seams");
    let root = repo(&dir);
    let args = |pins: bool| {
        let mut a = vec![
            "code".to_string(),
            "seams".into(),
            "--workspace".into(),
            s(&root).into(),
            "--workspace-commit".into(),
            COMMIT.into(),
        ];
        if pins {
            a.push("--symbol-pins".into());
        }
        a.push("k/src/kind.rs::Kind".into());
        a
    };
    let om_loop = |a: Vec<String>| Command::new(recorder_path()).args(a).output().unwrap();
    let before = status(&om_loop(args(false)), 0);
    let with = status(&om_loop(args(true)), 0);
    assert_eq!(with, status(&om_loop(args(true)), 0));
    let after = with
        .strip_prefix(&before)
        .expect("the text of before is a prefix");
    let lines: Vec<&str> = after.lines().collect();
    assert_eq!(lines.len(), 6, "{after}");
    // The hard set: the definition in kind.rs with the method it matches
    // in, by their symbols; user.rs whole, because its one function's
    // message would not be smaller than the whole file's.
    assert!(
        lines[0].starts_with("symbol pins of the hard seams with the definitions: ")
            && lines[0].contains(" in 2 files (1 by symbols, 1 whole): "),
        "{after}"
    );
    assert!(
        lines[1].starts_with("  pin k/src/kind.rs: symbols=2 pinned="),
        "{after}"
    );
    assert_eq!(
        lines[2], "  pin k/src/user.rs: whole pinned=333 whole=333",
        "{after}"
    );
    assert!(
        lines[3].starts_with("symbol pins of the hard and soft seams with the definitions: "),
        "{after}"
    );
    // kind.rs is pinned by its symbols, far under its whole message.
    let nums: Vec<u64> = lines[1]
        .split(['=', ' '])
        .filter_map(|w| w.parse().ok())
        .collect();
    let (pinned, whole) = (nums[nums.len() - 2], nums[nums.len() - 1]);
    assert!(pinned * 2 < whole, "{}", lines[1]);

    let digest = vec![
        "code".to_string(),
        "digest".into(),
        "--workspace".into(),
        s(&root).into(),
        "--workspace-commit".into(),
        COMMIT.into(),
        "--symbol-pins".into(),
    ];
    let e = status(&om_loop(digest), 2);
    assert!(
        e.starts_with("om-loop code: unknown option --symbol-pins"),
        "{e}"
    );
}
