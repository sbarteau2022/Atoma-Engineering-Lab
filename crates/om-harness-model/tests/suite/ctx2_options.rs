//! The workspace and graph options of `om-loop` (packet CTX-2):
//! `--workspace`, `--workspace-commit`, `--graph-depth` and
//! `--graph-file-budget-permille`, driven through the command as the
//! program it is, against the protocol peer (a conformance fixture, not a
//! model: each test chooses the replies), and the folder port
//! [`DirWorkspace`] on real files, directories and symbolic links.
//!
//! The peer's `call` fixture reports 20 prompt and 9 completion tokens, and
//! with `--context-window 8192` a reply may take 2048 tokens, so under a
//! trigger of 200 permille a reset is due at every turn start where one is
//! allowed (see `ctx1b_options`).
//!
//! Provenance: written in this repository (packet CTX-2, 2026-12-19).

use super::common::*;
use om_harness::agent::graph;
use om_harness::agent::sitrep::{facts_from_folder, graph_from_folder};
use om_harness::{replay_loop, DirStore, LoopLog, WorkspaceFault, WorkspacePort};
use om_harness_model::DirWorkspace;
use om_ir::harness::Digest32;
use om_ir::harness_loop::{
    Disposition, EntryKind, Exclusion, GraphPolicy, HandedBody, LoopPlan, TurnBody, WorkspaceRef,
};
use om_telemetry::DecisionKind;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const TASK: &str = "Look at the pump and say what is wrong.";
const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
const A_RS: &str = "pub fn a() -> u32 {\n    1\n}\n";

fn om_loop(peer: &Peer, out: &Path, task: &Path, extra: &[&str]) -> Output {
    Command::new(recorder_path())
        .args(["--endpoint", &peer.base(), "--model", "peer-model", "--out"])
        .arg(out)
        .args(["--context-window", "8192", "--tokens-unlimited"])
        .args(extra)
        .arg(task)
        .output()
        .expect("om-loop did not start")
}

fn ok(result: &Output) {
    assert!(
        result.status.success(),
        "status={} stdout={} stderr={}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
}

fn task_file(dir: &TempDir) -> PathBuf {
    let path = dir.path().join("task.txt");
    std::fs::write(&path, TASK).unwrap();
    path
}

fn hex(text: &str) -> Digest32 {
    let text = text.trim();
    assert_eq!(text.len(), 64, "{text}");
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap();
    }
    Digest32(out)
}

fn read_run(out: &Path) -> (LoopPlan, LoopLog) {
    let plan = LoopPlan::decode(&std::fs::read(out.join("plan.bin")).unwrap()).unwrap();
    let head = hex(&std::fs::read_to_string(out.join("loop.head")).unwrap());
    let log = LoopLog::read_verified(&out.join("loop.log"), head).unwrap();
    let again = replay_loop(&plan, &log, &mut DirStore::open(out.join("store")).unwrap()).unwrap();
    assert_eq!(again.log.head(), head, "replay gave another chain");
    (plan, log)
}

fn turns(log: &LoopLog) -> Vec<TurnBody> {
    log.entries()
        .iter()
        .filter_map(|e| {
            let EntryKind::Turn(t) = &e.body().kind else {
                return None;
            };
            Some(t.clone())
        })
        .collect()
}

fn handed(log: &LoopLog) -> Vec<HandedBody> {
    log.entries()
        .iter()
        .filter_map(|e| {
            let EntryKind::Handed(h) = &e.body().kind else {
                return None;
            };
            Some(h.clone())
        })
        .collect()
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

fn workspace(dir: &TempDir) -> PathBuf {
    let root = dir.path().join("checkout");
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(root.join("src/a.rs"), A_RS).unwrap();
    root
}

// ------------------------------------------------------------ the folder port

/// H-GR-7 on the real file system: a symbolic link out of the root, an
/// absolute path, a `..` that resolves outside, a directory, a missing file,
/// a dangling link and a file over the limit are each refused as the fault
/// they are. Packet CTX-3 (H-SL-7): every path with a symbolic link in any
/// component is refused as `SymlinkComponent`, a link that stays inside the
/// root and a dangling link included; before CTX-3 the inside link was
/// followed and the dangling one was `Missing`.
#[test]
fn the_folder_port_refuses_what_leaves_the_root_or_is_not_a_file() {
    let dir = TempDir::new("ctx2-port");
    let root = workspace(&dir);
    std::fs::write(dir.path().join("secret.txt"), "outside\n").unwrap();
    std::os::unix::fs::symlink(dir.path().join("secret.txt"), root.join("out")).unwrap();
    std::os::unix::fs::symlink(root.join("src/a.rs"), root.join("in")).unwrap();
    std::os::unix::fs::symlink(root.join("gone"), root.join("dangling")).unwrap();
    std::os::unix::fs::symlink(dir.path(), root.join("up")).unwrap();
    std::os::unix::fs::symlink(root.join("src"), root.join("srclink")).unwrap();
    let mut port = DirWorkspace::open(&root).unwrap();
    let limit = 1 << 20;
    assert_eq!(port.read(b"src/a.rs", limit), Ok(A_RS.as_bytes().to_vec()));
    for linked in [
        &b"in"[..],
        b"out",
        b"up/secret.txt",
        b"dangling",
        b"srclink/a.rs",
    ] {
        assert_eq!(
            port.read(linked, limit),
            Err(WorkspaceFault::SymlinkComponent),
            "{}",
            String::from_utf8_lossy(linked)
        );
    }
    assert_eq!(
        port.read(b"src/../../secret.txt", limit),
        Err(WorkspaceFault::Escapes)
    );
    let absolute = dir.path().join("secret.txt");
    assert_eq!(
        port.read(absolute.to_str().unwrap().as_bytes(), limit),
        Err(WorkspaceFault::Escapes)
    );
    assert_eq!(
        port.read(b"src/./a.rs", limit),
        Err(WorkspaceFault::Unreadable(
            "the path is not canonical".to_string()
        ))
    );
    assert_eq!(port.read(b"src", limit), Err(WorkspaceFault::NotAFile));
    assert_eq!(
        port.read(b"src/none.rs", limit),
        Err(WorkspaceFault::Missing)
    );
    // A file used as a directory names nothing.
    assert_eq!(
        port.read(b"src/a.rs/b", limit),
        Err(WorkspaceFault::Missing)
    );
    // A link swapped in after a good read is refused at the next read.
    std::fs::rename(root.join("src"), root.join("src-real")).unwrap();
    std::os::unix::fs::symlink(root.join("src-real"), root.join("src")).unwrap();
    assert_eq!(
        port.read(b"src/a.rs", limit),
        Err(WorkspaceFault::SymlinkComponent)
    );
    std::fs::remove_file(root.join("src")).unwrap();
    std::fs::rename(root.join("src-real"), root.join("src")).unwrap();
    assert_eq!(port.read(b"src/a.rs", 4), Err(WorkspaceFault::TooLarge));
    assert!(matches!(
        port.read(b"\xff", limit),
        Err(WorkspaceFault::Unreadable(_))
    ));
    assert!(DirWorkspace::open(&root.join("src/a.rs")).is_err());
    assert!(DirWorkspace::open(&root.join("none")).is_err());
}

// ------------------------------------------------------------ the command

/// A run with a file read, a graph reset that pins the file, a graph walk
/// and a second read: the pinned file is on the wire after the system
/// message, the plan names the workspace and commit and no folder path, the
/// run replays, the projection counts what was handed and what was asked,
/// and changing the file afterwards changes nothing.
#[test]
fn the_graph_options_pin_the_reached_files_on_the_wire_and_replay() {
    let peer = Peer::start(&[
        &json_call("c1", "file_read", serde_json::json!({"path": "src/a.rs"})),
        &restate("r1"),
        &json_call("c2", "file_read", serde_json::json!({"path": "src/a.rs"})),
        &restate("r2"),
        &json_call(
            "c3",
            "graph_walk",
            serde_json::json!({"link": "read", "node": "call:1.0"}),
        ),
        &restate("r3"),
        "finish-call",
    ]);
    let dir = TempDir::new("ctx2-wire");
    let root = workspace(&dir);
    let out = dir.path().join("run");
    ok(&om_loop(
        &peer,
        &out,
        &task_file(&dir),
        &[
            "--reset-trigger-permille",
            "200",
            "--workspace",
            root.to_str().unwrap(),
            "--workspace-commit",
            COMMIT,
            "--graph-depth",
            "2",
            "--graph-file-budget-permille",
            "50",
        ],
    ));
    let text = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(text.contains("outcome: Finished"), "{text}");
    assert!(text.contains("replay: the same chain"), "{text}");
    let (plan, log) = read_run(&out);
    let policy = &plan.parts().policy;
    assert_eq!(
        policy.workspace,
        Some(WorkspaceRef {
            name: b"workspace".to_vec(),
            commit: (0..20)
                .map(|i| u8::from_str_radix(&COMMIT[2 * i..2 * i + 2], 16).unwrap())
                .collect(),
            // Packet CTX-3: the default exclusions ride on every
            // `--workspace` plan.
            exclusions: Exclusion::defaults(),
        })
    );
    assert_eq!(
        policy.graph,
        Some(GraphPolicy {
            depth: 2,
            file_budget_permille: 50,
            symbol_pins: false,
        })
    );
    // No folder path in the plan or the chain.
    let root_text = root.to_str().unwrap().as_bytes().to_vec();
    for file in ["plan.bin", "loop.log"] {
        let bytes = std::fs::read(out.join(file)).unwrap();
        assert!(
            !bytes.windows(root_text.len()).any(|w| w == root_text),
            "{file} holds the workspace path"
        );
    }

    // Turn 2's request: the system message, the pinned file, the report.
    let body: serde_json::Value = serde_json::from_slice(&peer.request_body(2)).unwrap();
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 3, "{body}");
    assert_eq!(messages[0]["role"], "system");
    let pinned = messages[1]["content"].as_str().unwrap();
    assert!(
        pinned.starts_with(&format!("== file src/a.rs at commit {COMMIT} (key sha256="))
            && pinned.ends_with(A_RS),
        "{pinned}"
    );
    let report = messages[2]["content"].as_str().unwrap();
    assert!(report.starts_with("SITUATION REPORT"), "{report}");
    assert!(
        report.contains("== work graph: proven links within 2 of"),
        "{report}"
    );
    let names: Vec<&str> = body["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "finish",
            "shell",
            "restate",
            "report_recall",
            "file_read",
            "graph_walk"
        ]
    );
    // The second reset hands in the same message.
    let body4: serde_json::Value = serde_json::from_slice(&peer.request_body(4)).unwrap();
    assert_eq!(body4["messages"][1], messages[1]);

    let d: Vec<Disposition> = turns(&log)
        .iter()
        .flat_map(|t| t.calls.iter().map(|c| c.disposition.clone()))
        .collect();
    assert!(matches!(d[0], Disposition::FileRead { .. }));
    assert!(matches!(d[1], Disposition::Restated { reset: 1, .. }));
    assert!(matches!(d[2], Disposition::FileRead { .. }));
    assert!(matches!(d[3], Disposition::Restated { reset: 2, .. }));
    assert!(matches!(d[4], Disposition::GraphWalked { .. }));
    let h = handed(&log);
    assert_eq!(h.len(), 3);
    assert_eq!(h[0].handed.len(), 1);
    assert!(h
        .iter()
        .all(|x| x.handed == h[0].handed && x.cut.is_empty()));

    // The graph from the folder; the asked list holds the second read.
    let g = graph_from_folder(&out).unwrap();
    let file = g
        .nodes
        .iter()
        .find_map(|n| n.file.as_ref())
        .expect("no file node");
    assert_eq!(file.path, b"src/a.rs");
    assert_eq!(file.read_at, [(1, 0)]);
    assert_eq!(file.handed_in_at, [1, 2, 3]);
    assert_eq!(file.asked_at, [(3, 0)]);
    assert!(graph::verify(&g, &log, &plan, &DirStore::open(out.join("store")).unwrap()).is_ok());

    // The projection: one read, one asked, three handings, one walk.
    let projected = om_telemetry::project_folder(&out).unwrap();
    let decided: Vec<(DecisionKind, String, Option<i64>)> = projected
        .decisions
        .iter()
        .filter(|d| {
            matches!(
                d.kind,
                DecisionKind::FileRead | DecisionKind::FilesHanded | DecisionKind::GraphWalked
            )
        })
        .map(|d| (d.kind, d.choice.clone(), d.arg))
        .collect();
    let kinds: Vec<(DecisionKind, &str)> =
        decided.iter().map(|(k, c, _)| (*k, c.as_str())).collect();
    assert_eq!(
        kinds,
        [
            (DecisionKind::FileRead, "read"),
            (DecisionKind::FilesHanded, "handed"),
            (DecisionKind::FileRead, "asked"),
            (DecisionKind::FilesHanded, "handed"),
            (DecisionKind::GraphWalked, "walked"),
            (DecisionKind::FilesHanded, "handed"),
        ],
        "{decided:?}"
    );

    // The file changes on disk; the record, its replay and its facts do not.
    let held = facts_from_folder(&out).unwrap();
    std::fs::write(root.join("src/a.rs"), "pub fn a() -> u32 {\n    2\n}\n").unwrap();
    let (_, again) = read_run(&out);
    assert_eq!(again.head(), log.head());
    assert_eq!(facts_from_folder(&out).unwrap(), held);
    assert_eq!(graph_from_folder(&out).unwrap(), g);
}

/// Without the options the plan names no workspace and offers neither tool.
#[test]
fn without_the_workspace_options_the_plan_has_no_workspace() {
    let peer = Peer::start(&["finish-call"]);
    let dir = TempDir::new("ctx2-off");
    let out = dir.path().join("run");
    ok(&om_loop(&peer, &out, &task_file(&dir), &[]));
    let (plan, log) = read_run(&out);
    assert_eq!(plan.parts().policy.workspace, None);
    assert_eq!(plan.parts().policy.graph, None);
    assert!(plan
        .parts()
        .tools
        .iter()
        .all(|t| t.offer.name != b"file_read" && t.offer.name != b"graph_walk"));
    assert!(handed(&log).is_empty());
}

/// Packet CTX-3, H-SL-1 through the command: with the default exclusions
/// dropped and no slice, the plan the CTX-2 options write is the version 6
/// plan byte for byte. The digest was taken from `om-loop` at commit
/// f543b0c, before CTX-3, with these flags and this task. Since packets
/// HAR-ARGS and HAR-NOTICE that plan is the one `--legacy-history` asks
/// for; with the default every plan is version 9.
#[test]
fn without_exclusions_or_a_slice_the_plan_keeps_its_ctx2_bytes() {
    let peer = Peer::start(&["finish-call"]);
    let dir = TempDir::new("ctx2-parity");
    let root = workspace(&dir);
    let flags = [
        "--pre-pipefail-shell",
        "--reset-trigger-permille",
        "200",
        "--workspace",
        root.to_str().unwrap(),
        "--workspace-commit",
        COMMIT,
        "--graph-depth",
        "2",
        "--graph-file-budget-permille",
        "50",
    ];
    let out = dir.path().join("run");
    let mut bare = flags.to_vec();
    bare.push("--workspace-no-default-excludes");
    bare.push("--legacy-history");
    ok(&om_loop(&peer, &out, &task_file(&dir), &bare));
    let bytes = std::fs::read(out.join("plan.bin")).unwrap();
    assert_eq!(&bytes[12..14], &[6, 0]);
    assert_eq!(
        om_harness::sha256(&bytes).to_string(),
        "3cb1829b6ebfa6be67daa932b72a743a4f971a3392729cc000b6f25e59271adf"
    );
    // With the defaults (the CTX-3 default) the plan is version 7.
    let peer = Peer::start(&["finish-call"]);
    let out = dir.path().join("run7");
    let mut native = flags.to_vec();
    native.push("--legacy-history");
    ok(&om_loop(&peer, &out, &task_file(&dir), &native));
    let bytes = std::fs::read(out.join("plan.bin")).unwrap();
    assert_eq!(&bytes[12..14], &[7, 0]);
    // And with no option of packets HAR-ARGS, HAR-NOTICE and HAR-LIVE,
    // version 11: the same plan with the live policy (version 11) over the
    // prefix-stable policy (version 9).
    let peer = Peer::start(&["finish-call"]);
    let out = dir.path().join("run9");
    ok(&om_loop(&peer, &out, &task_file(&dir), &flags));
    let held = LoopPlan::decode(&std::fs::read(out.join("plan.bin")).unwrap()).unwrap();
    assert_eq!(&held.encode()[12..14], &[11, 0]);
    let mut parts = held.parts().clone();
    parts.policy.live = None;
    assert_eq!(
        &LoopPlan::new(parts.clone()).unwrap().encode()[12..14],
        &[9, 0]
    );
    parts.policy.prefix_stable = false;
    assert_eq!(LoopPlan::new(parts).unwrap().encode(), bytes);
}

/// Usage errors exit 2 naming the rule; a plan rule the options break, or a
/// workspace that is not a directory, exits 1 before anything is written.
#[test]
fn the_workspace_options_refuse_what_they_cannot_mean() {
    let peer = Peer::start(&["finish-call"]);
    let dir = TempDir::new("ctx2-usage");
    let root = workspace(&dir);
    let root = root.to_str().unwrap();
    let missing = dir.path().join("nowhere");
    let missing = missing.to_str().unwrap();
    for (i, (flags, words, code)) in [
        (
            &["--workspace", root][..],
            "--workspace needs --workspace-commit",
            2,
        ),
        (
            &["--workspace-commit", COMMIT][..],
            "--workspace-commit needs --workspace",
            2,
        ),
        (
            &["--workspace", root, "--workspace-commit", "abc"][..],
            "--workspace-commit needs 40 or 64 lowercase hex digits",
            2,
        ),
        (
            &[
                "--workspace",
                root,
                "--workspace-commit",
                &COMMIT.to_uppercase(),
            ][..],
            "--workspace-commit needs 40 or 64 lowercase hex digits",
            2,
        ),
        (
            &["--graph-depth", "2", "--reset-trigger-permille", "500"][..],
            "--graph-depth needs --workspace",
            2,
        ),
        (
            &[
                "--graph-depth",
                "2",
                "--workspace",
                root,
                "--workspace-commit",
                COMMIT,
            ][..],
            "--graph-depth needs --reset-trigger-permille",
            2,
        ),
        (
            &["--graph-file-budget-permille", "50"][..],
            "--graph-file-budget-permille needs --graph-depth",
            2,
        ),
        (
            &[
                "--graph-depth",
                "5",
                "--workspace",
                root,
                "--workspace-commit",
                COMMIT,
                "--reset-trigger-permille",
                "500",
            ][..],
            "the graph depth is outside 1 ..= 4",
            1,
        ),
        (
            &[
                "--graph-depth",
                "2",
                "--workspace",
                root,
                "--workspace-commit",
                COMMIT,
                "--reset-trigger-permille",
                "200",
            ][..],
            "with the report budget it reaches the reset trigger",
            1,
        ),
        (
            &["--workspace", missing, "--workspace-commit", COMMIT][..],
            "cannot open the workspace",
            1,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let out = dir.path().join(format!("run{i}"));
        let result = om_loop(&peer, &out, &task_file(&dir), flags);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(code), "{flags:?}: {stderr}");
        assert!(stderr.contains(words), "{flags:?}: {stderr}");
        assert!(
            !out.join("loop.log").exists(),
            "{flags:?}: a run was written"
        );
    }
}
