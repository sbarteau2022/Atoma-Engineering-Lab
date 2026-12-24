//! The test-command gate (packet COORD-4) driven as the program it is:
//! `om-loop --verifier test_command --gate FILE` on a tiny workspace against
//! the protocol peer (a conformance fixture, not a model: each test chooses
//! every reply), its refusals before anything is written, and `om-loop arms
//! --task-set` on a set of two tasks, each run in its own fresh copy of its
//! task's workspace and checked by its own gate.
//!
//! Provenance: written in this repository 2026-12-22, packet COORD-4. Every
//! file below is written by the test.

use super::common::*;
use super::dispatch::{code, s, shown, RoutedPeer, ALPHA, A_SCRIPT, BRAVO, B_SCRIPT};
use om_harness::ir::harness_loop::{EntryKind, GateResult, LoopOutcome, LoopPlan};
use om_harness::{replay_loop, DeliverableStore, DirStore, LoopLog};
use om_harness_model::dispatch::digest_from_hex;
use om_harness_model::task_set::tree_digest;
use om_ir::digest::Digest32;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

pub(super) const COMMIT: &str = "1111111111111111111111111111111111111111";

pub(super) const TASK_A: &str = "MARKER-ALPHA: a() must return ten; the test command checks it.";
const TASK_B: &str = "MARKER-BRAVO: b() must return twenty; the test command checks it.";

/// A gate that passes when `file` holds `text` (grep exits 1 when it does
/// not), run by its argument list.
pub(super) fn gate_text(text: &str, file: &str) -> String {
    format!(
        "om-loop gate v1\nprogram grep\narg -n\narg {text}\narg {file}\nwall-seconds 30\nexpect-output {text}\n"
    )
}

pub(super) fn write(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

fn call(id: &str, tool: &str, args: serde_json::Value) -> String {
    format!("call\t{id}\t{tool}\t{args}")
}

pub(super) fn attempt(id: &str, answers: u32) -> String {
    call(
        id,
        "finish",
        serde_json::json!({
            "answers": answers,
            "cause": format!("the test command of attempt {answers}"),
            "changes": format!("change {answers}"),
            "summary": "the function returns what the task asks",
        }),
    )
}

pub(super) fn shell(id: &str, script: &str) -> String {
    call(id, "shell", serde_json::json!({ "script": script }))
}

fn hex(text: &str) -> Digest32 {
    digest_from_hex(text.trim()).unwrap_or_else(|| panic!("not a digest: {text:?}"))
}

fn read_run(out: &Path) -> (LoopPlan, LoopLog) {
    let plan = LoopPlan::decode(&std::fs::read(out.join("plan.bin")).unwrap()).unwrap();
    let head = hex(&std::fs::read_to_string(out.join("loop.head")).unwrap());
    let log = LoopLog::read_verified(&out.join("loop.log"), head).unwrap();
    (plan, log)
}

fn attempts(log: &LoopLog) -> Vec<GateResult> {
    log.entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Attempt(a) => Some(a.result),
            _ => None,
        })
        .collect()
}

pub(super) fn om_loop(peer: &Peer, out: &Path, task: &Path, extra: &[&str]) -> Output {
    Command::new(recorder_path())
        .args(["--endpoint", &peer.base(), "--model", "peer-model", "--out"])
        .arg(out)
        .args(["--context-window", "8192", "--tokens-unlimited"])
        .args(extra)
        .arg(task)
        .output()
        .expect("om-loop did not start")
}

/// One run with the test command as its gate: the first attempt fails at
/// the gate (grep's exit 1, shown to the model), the model edits the
/// workspace, the second attempt passes and the run finishes. The gate's
/// digest is on `run.txt`; replay reads the stored answers and never runs
/// the gate (the workspace is put back before the replay, and the chain is
/// still the same).
#[test]
fn a_test_command_gate_fails_then_passes_and_replay_never_runs_it() {
    let edit = "printf 'pub fn a() -> u32 {\\n    10\\n}\\n' > src/a.rs";
    let lines = [attempt("f0", 0), shell("c1", edit), attempt("f1", 1)];
    let fixtures: Vec<&str> = lines.iter().map(String::as_str).collect();
    let peer = Peer::start(&fixtures);
    let dir = TempDir::new("gate-run");
    let out = dir.path().join("run");
    let work = out.join("work");
    write(&work.join("src/a.rs"), "pub fn a() -> u32 {\n    1\n}\n");
    let gate = gate_text("10", "src/a.rs");
    let gate_file = dir.path().join("gate.txt");
    std::fs::write(&gate_file, &gate).unwrap();
    let task = dir.path().join("task.txt");
    std::fs::write(&task, TASK_A).unwrap();
    let o = om_loop(
        &peer,
        &out,
        &task,
        &[
            "--verifier",
            "test_command",
            "--gate",
            s(&gate_file),
            "--stall-limit",
            "2",
            "--workspace",
            s(&work),
            "--workspace-commit",
            COMMIT,
        ],
    );
    assert!(o.status.success(), "{}", shown(&o));
    let text = std::fs::read_to_string(out.join("run.txt")).unwrap();
    assert!(text.contains("outcome: Finished"), "{text}");
    assert!(text.contains("replay: the same chain"), "{text}");
    assert!(
        text.contains(&format!(
            "gate: test_command sha256={} program=",
            sha(gate.as_bytes())
        )) && text.contains("(the plan names the verifier only; this digest is not in the plan)"),
        "{text}"
    );
    let (plan, log) = read_run(&out);
    assert_eq!(
        plan.parts().verifier.as_ref().unwrap().name,
        b"test_command"
    );
    let results = attempts(&log);
    assert_eq!(results.len(), 2, "{results:?}");
    let store = DirStore::open(out.join("store")).unwrap();
    let GateResult::Failed(findings) = results[0] else {
        panic!("the first attempt passed: {results:?}");
    };
    let findings = String::from_utf8(store.get(&findings).unwrap().unwrap()).unwrap();
    assert!(
        findings.starts_with("exit=1\ngate test_command failed\nexpected output missing: 10\n"),
        "{findings}"
    );
    let GateResult::Passed(receipt) = results[1] else {
        panic!("the second attempt failed: {results:?}");
    };
    let receipt = String::from_utf8(store.get(&receipt).unwrap().unwrap()).unwrap();
    assert!(
        receipt.starts_with("exit=0\ngate test_command passed\n")
            && receipt.ends_with("2:    10\n"),
        "{receipt}"
    );
    // The model was shown the failed gate's findings.
    let shown_to_model = (2..=3)
        .map(|n| String::from_utf8_lossy(&peer.request_body(n)).into_owned())
        .any(|body| body.contains("exit=1\\ngate test_command failed"));
    assert!(shown_to_model, "no later request carries the findings");
    // Replay does not run the gate: with the workspace back at its start the
    // gate would fail, and the replayed chain is still the run's.
    write(&work.join("src/a.rs"), "pub fn a() -> u32 {\n    1\n}\n");
    let mut store = DirStore::open(out.join("store")).unwrap();
    let again = replay_loop(&plan, &log, &mut store).unwrap();
    assert_eq!(again.log.head(), log.head());
    assert_eq!(again.outcome, LoopOutcome::Finished);
}

/// Every misuse of the test command is refused by name before anything is
/// written: no gate, a gate with no test command, no workspace, a shell as
/// the program, a program that is nowhere, and an inherited variable that
/// is not set.
#[test]
fn the_test_command_options_are_refused_before_anything_is_written() {
    let peer = Peer::start(&["finish-call"]);
    let dir = TempDir::new("gate-refusals");
    let work = dir.path().join("ws");
    write(&work.join("a.txt"), "a\n");
    let task = dir.path().join("task.txt");
    std::fs::write(&task, "t").unwrap();
    let gate_file = |name: &str, text: &str| {
        let p = dir.path().join(name);
        std::fs::write(&p, text).unwrap();
        p
    };
    let good = gate_file("good.txt", &gate_text("a", "a.txt"));
    let shell = gate_file(
        "shell.txt",
        "om-loop gate v1\nprogram /bin/sh\narg -c\narg cargo test | tail\nwall-seconds 5\n",
    );
    let nowhere = gate_file(
        "nowhere.txt",
        "om-loop gate v1\nprogram no-such-program-coord4\nwall-seconds 5\n",
    );
    let inherit = gate_file(
        "inherit.txt",
        "om-loop gate v1\nprogram grep\narg a\narg a.txt\nwall-seconds 5\ninherit OM_COORD4_NEVER_SET\n",
    );
    let ws = ["--workspace", s(&work), "--workspace-commit", COMMIT];
    let cases: Vec<(Vec<&str>, i32, &str)> = vec![
        (
            [&["--verifier", "test_command"][..], &ws].concat(),
            2,
            "--verifier test_command needs --gate FILE",
        ),
        (
            [&["--gate", s(&good)][..], &ws].concat(),
            2,
            "--gate needs --verifier test_command",
        ),
        (
            vec!["--verifier", "test_command", "--gate", s(&good)],
            2,
            "needs --workspace",
        ),
        (
            [
                &["--verifier", "test_command", "--gate", s(&shell)][..],
                &ws,
            ]
            .concat(),
            2,
            "is a shell",
        ),
        (
            [
                &["--verifier", "test_command", "--gate", s(&nowhere)][..],
                &ws,
            ]
            .concat(),
            1,
            "is on none of the absolute directories",
        ),
        (
            [
                &["--verifier", "test_command", "--gate", s(&inherit)][..],
                &ws,
            ]
            .concat(),
            1,
            "inherits OM_COORD4_NEVER_SET",
        ),
        (
            [&["--verifier", "no_such_check"][..], &ws].concat(),
            2,
            "engineering_verify and test_command",
        ),
    ];
    for (i, (extra, want, why)) in cases.iter().enumerate() {
        let out = dir.path().join(format!("out{i}"));
        let o = om_loop(&peer, &out, &task, extra);
        assert_eq!(code(&o), *want, "{why}: {}", shown(&o));
        assert!(
            String::from_utf8_lossy(&o.stderr).contains(why),
            "{why}: {}",
            shown(&o)
        );
        assert!(!out.join("plan.bin").exists(), "{why}: a plan was written");
    }
}

/// The replies of one task's run in a redesigning arm: two failed attempts
/// (the second stalls at limit 1), a proposal, the edit, a passing attempt.
fn stall_redesign_pass(edit: &str) -> Vec<String> {
    vec![
        attempt("f0", 0),
        shell("c1", "echo look"),
        attempt("f1", 1),
        call(
            "p1",
            "propose",
            serde_json::json!({
                "approach": "edit the source the test command reads, then finish",
                "why": "the test command failed twice on the unedited source",
            }),
        ),
        shell("c2", edit),
        attempt("f2", 2),
    ]
}

/// One task's replies over the five cells that run: C0-off stalls (three
/// replies), then each of C1-off, C1-on, C2-off and C2-on redesigns and
/// passes.
fn task_lines(edit: &str) -> Vec<String> {
    let mut lines: Vec<String> = stall_redesign_pass(edit)[..3].to_vec();
    for _ in 0..4 {
        lines.extend(stall_redesign_pass(edit));
    }
    lines
}

fn task_set_text(dir: &Path, gate_a: &str, gate_b: &str) -> String {
    let t_a = tree_digest(&dir.join("ws/alpha")).unwrap();
    let t_b = tree_digest(&dir.join("ws/bravo")).unwrap();
    format!(
        "om-loop task set v1\ntask t1\nsource dir ws/alpha {t_a}\ngate gates/a.txt {}\ntext {}\n{TASK_A}\ntask t2\nsource dir ws/bravo {t_b}\ngate gates/b.txt {}\ntext {}\n{TASK_B}\n",
        sha(gate_a.as_bytes()),
        TASK_A.len(),
        sha(gate_b.as_bytes()),
        TASK_B.len()
    )
}

fn arms(tpl: &Path, policy: &Path, set: &Path, out: &Path) -> Output {
    Command::new(recorder_path())
        .args([
            "arms",
            "--template",
            s(tpl),
            "--coord",
            s(policy),
            "--out",
            s(out),
            "--task-set",
            s(set),
        ])
        .output()
        .unwrap()
}

/// `om-loop arms --task-set` on two tasks, every cell against the protocol
/// peer: each run starts in its own fresh copy of its task's workspace and
/// is checked by its own gate. C0 stalls on both with the gate failing; C1
/// and C2 redesign and pass both. The start states are never touched, a C0
/// copy stays unedited while a C1 copy holds the edit, and the table names
/// the set by its digest.
#[test]
fn the_arms_runner_runs_a_task_set_each_run_in_its_own_copy_with_its_gate() {
    let peer = RoutedPeer::start(&[(ALPHA, task_lines(A_SCRIPT)), (BRAVO, task_lines(B_SCRIPT))]);
    let dir = TempDir::new("gate-arms");
    let d = dir.path();
    write(
        &d.join("ws/alpha/src/a.rs"),
        "pub fn a() -> u32 {\n    1\n}\n",
    );
    write(&d.join("ws/alpha/ledger.md"), "# ledger\n");
    write(
        &d.join("ws/bravo/src/b.rs"),
        "pub fn b() -> u32 {\n    2\n}\n",
    );
    let gate_a = gate_text("10", "src/a.rs");
    let gate_b = gate_text("20", "src/b.rs");
    write(&d.join("gates/a.txt"), &gate_a);
    write(&d.join("gates/b.txt"), &gate_b);
    let set_text = task_set_text(d, &gate_a, &gate_b);
    let set = d.join("set.txt");
    std::fs::write(&set, &set_text).unwrap();
    let tpl = d.join("template.txt");
    let mut t = "om-loop dispatch template v1\nwall-seconds 120\n".to_string();
    for a in [
        "--endpoint",
        &peer.base(),
        "--model",
        "peer-model",
        "--context-window",
        "8192",
        "--tokens-unlimited",
        "--verifier",
        "test_command",
        "--stall-limit",
        "1",
    ] {
        t.push_str(&format!("arg {a}\n"));
    }
    std::fs::write(&tpl, &t).unwrap();
    let policy = d.join("coord.txt");
    std::fs::write(
        &policy,
        "om-loop dispatch coord v1\nrepeat-window 16\nrepeat-count 16\nfailing-streak 16\ngrace-turns 8\nenvelope none\nanswerer rule\nredesign-bound 4\nwait-ms 30000\non-silence own\nmax-redesigns 2\nsame-approach 2\nnudges off\ngoverned on\n",
    )
    .unwrap();
    let out = d.join("out");
    let o = arms(&tpl, &policy, &set, &out);
    assert_eq!(code(&o), 0, "{}", shown(&o));
    let text = std::fs::read_to_string(out.join("results.txt")).unwrap();
    assert!(
        text.contains(&format!(
            "\ntask-set sha256={} tasks=2\n",
            sha(set_text.as_bytes())
        )),
        "{text}"
    );
    let row = |cell: &str| {
        text.lines()
            .find(|l| l.starts_with(&format!("{cell} ")))
            .unwrap_or_else(|| panic!("no {cell} line: {text}"))
            .split(' ')
            .map(str::to_string)
            .collect::<Vec<String>>()
    };
    // cell nudges coordinator tasks passed tokens per_mtok per_task
    // redesigns redesign_then_pass own_stop_failing no_record
    let c0 = row("C0-off");
    assert_eq!((c0[3].as_str(), c0[4].as_str()), ("2", "0"), "{text}");
    assert_eq!(&c0[8..], ["0", "0", "2", "0"], "{text}");
    assert!(
        row("C0-on")[3..].join(" ").starts_with("not run:"),
        "{text}"
    );
    for cell in ["C1-off", "C1-on", "C2-off", "C2-on"] {
        let r = row(cell);
        assert_eq!((r[3].as_str(), r[4].as_str()), ("2", "2"), "{cell}: {text}");
        assert_eq!(&r[8..], ["2", "2", "0", "0"], "{cell}: {text}");
    }
    // Packet GOV-5: `governed on` governs the coordinator of the C2 cells
    // (no nudge fires on these thresholds, so no verdict), its regulator log
    // bound to the chain before the table names the cell; C0 and C1 have no
    // coordinator.
    for cell in ["C2-off", "C2-on"] {
        assert!(
            row(cell)[2].ends_with(",governed=0,moved=0)"),
            "{cell}: {text}"
        );
        assert!(
            out.join(cell).join("coord/regulator.log").is_file(),
            "{cell}"
        );
    }
    assert_eq!(row("C1-on")[2], "none", "{text}");
    for (task, ws) in [("t1", "alpha"), ("t2", "bravo")] {
        let tree = tree_digest(&d.join("ws").join(ws)).unwrap();
        assert!(
            text.contains(&format!("start {task} tree={tree} gate=")),
            "{text}"
        );
        // The start state is the source, untouched by any run.
        assert_eq!(tree_digest(&out.join("start").join(task)).unwrap(), tree);
    }
    // Each run had its own copy: C0's stayed as it started, C1's was edited.
    assert_eq!(
        std::fs::read_to_string(out.join("C0-off/t1/work/src/a.rs")).unwrap(),
        "pub fn a() -> u32 {\n    1\n}\n"
    );
    assert_eq!(
        std::fs::read_to_string(out.join("C1-off/t1/work/src/a.rs")).unwrap(),
        "pub fn a() -> u32 {\n    10\n}\n"
    );
    assert_eq!(
        std::fs::read_to_string(out.join("C2-on/t2/work/src/b.rs")).unwrap(),
        "pub fn b() -> u32 {\n    20\n}\n"
    );
    // Each run's plan names its start state and its gate's verifier, and its
    // run.txt the gate's digest.
    let (plan, log) = read_run(&out.join("C1-on/t2"));
    let ws = plan.parts().policy.workspace.as_ref().unwrap();
    assert_eq!(
        Digest32(ws.commit.as_slice().try_into().unwrap()),
        tree_digest(&d.join("ws/bravo")).unwrap()
    );
    assert!(matches!(attempts(&log).last(), Some(GateResult::Passed(_))));
    let run_txt = std::fs::read_to_string(out.join("C1-on/t2/run.txt")).unwrap();
    assert!(
        run_txt.contains(&format!(
            "gate: test_command sha256={}",
            sha(gate_b.as_bytes())
        )),
        "{run_txt}"
    );
    assert_eq!(
        std::fs::read(out.join("gates/t2.txt")).unwrap(),
        gate_b.as_bytes()
    );

    // A gate that is not the one the set pins is refused before anything
    // is written.
    write(&d.join("gates/b.txt"), &gate_text("21", "src/b.rs"));
    let bad = d.join("bad");
    let o = arms(&tpl, &policy, &set, &bad);
    assert_eq!(code(&o), 1, "{}", shown(&o));
    assert!(
        String::from_utf8_lossy(&o.stderr).contains("the task set pins"),
        "{}",
        shown(&o)
    );
    assert!(!bad.exists());
    // With a task set the template gives no task and must give the test
    // command.
    write(&d.join("gates/b.txt"), &gate_b);
    let plain = d.join("plain.txt");
    std::fs::write(
        &plain,
        t.replace("arg test_command\n", "arg engineering_verify\n"),
    )
    .unwrap();
    let o = arms(&plain, &policy, &set, &d.join("plain-out"));
    assert_eq!(code(&o), 1, "{}", shown(&o));
    assert!(
        String::from_utf8_lossy(&o.stderr).contains("--verifier test_command and --stall-limit"),
        "{}",
        shown(&o)
    );
    let tasked = d.join("tasked.txt");
    std::fs::write(&tasked, format!("{t}task t1 1\nx\n")).unwrap();
    let o = arms(&tasked, &policy, &set, &d.join("tasked-out"));
    assert_eq!(code(&o), 1, "{}", shown(&o));
    assert!(
        String::from_utf8_lossy(&o.stderr).contains("the task set gives the tasks"),
        "{}",
        shown(&o)
    );
}

/// The copy path of a task set rejects a copy that does not match the start
/// (proved by digest) – exercised through the library, since a run cannot
/// reach it without racing the runner.
#[test]
fn a_dir_source_whose_tree_moved_is_refused() {
    let dir = TempDir::new("gate-moved");
    let d = dir.path();
    write(&d.join("ws/alpha/src/a.rs"), "one\n");
    write(&d.join("ws/bravo/src/b.rs"), "two\n");
    let gate_a = gate_text("10", "src/a.rs");
    let gate_b = gate_text("20", "src/b.rs");
    write(&d.join("gates/a.txt"), &gate_a);
    write(&d.join("gates/b.txt"), &gate_b);
    let set =
        om_harness_model::task_set::parse_task_set(task_set_text(d, &gate_a, &gate_b).as_bytes())
            .unwrap();
    write(&d.join("ws/alpha/src/a.rs"), "moved\n");
    let e = om_harness_model::task_set::materialize(&set.tasks[0], d, None, &d.join("start/t1"))
        .unwrap_err();
    assert!(e.contains("the task set pins"), "{e}");
    let ok = om_harness_model::task_set::materialize(&set.tasks[1], d, None, &d.join("start/t2"))
        .unwrap();
    assert_eq!(ok, tree_digest(&d.join("ws/bravo")).unwrap());
    let unused: PathBuf = d.join("start/t1");
    assert!(!unused.exists());
}

/// Packet CIRC-1: `--enrol-mind` on a build without the mind's store is
/// refused before anything is written, naming the feature that holds it.
#[cfg(not(feature = "mind"))]
#[test]
fn enrol_at_close_is_refused_by_a_build_without_the_mind() {
    let peer = Peer::start(&[]);
    let dir = TempDir::new("enrol-no-mind");
    let out = dir.path().join("run");
    let task = dir.path().join("task.txt");
    std::fs::write(&task, TASK_A).unwrap();
    let mind = dir.path().join("mind");
    let o = om_loop(&peer, &out, &task, &["--enrol-mind", s(&mind)]);
    assert_eq!(code(&o), 2, "{}", shown(&o));
    assert!(
        String::from_utf8_lossy(&o.stderr).contains("--features mind"),
        "{}",
        shown(&o)
    );
    assert!(!out.exists() && !mind.exists());
}

/// Packet CIRC-1: a run its own gate passed enrols its atoms in the mind at
/// close, from the files it wrote; a run that is not knowledge enrols
/// nothing and says why, and the run still succeeds.
#[cfg(feature = "mind")]
#[test]
fn a_run_its_gate_passed_enrols_its_atoms_at_close() {
    let dir = TempDir::new("enrol-at-close");
    let mind = dir.path().join("mind");
    let gate = gate_text("10", "src/a.rs");
    let gate_file = dir.path().join("gate.txt");
    std::fs::write(&gate_file, &gate).unwrap();
    let task = dir.path().join("task.txt");
    std::fs::write(&task, TASK_A).unwrap();
    let go = |name: &str, lines: &[String], stall: &str| {
        let fixtures: Vec<&str> = lines.iter().map(String::as_str).collect();
        let peer = Peer::start(&fixtures);
        let out = dir.path().join(name);
        let work = out.join("work");
        write(&work.join("src/a.rs"), "pub fn a() -> u32 {\n    1\n}\n");
        let o = om_loop(
            &peer,
            &out,
            &task,
            &[
                "--verifier",
                "test_command",
                "--gate",
                s(&gate_file),
                "--stall-limit",
                stall,
                "--workspace",
                s(&work),
                "--workspace-commit",
                COMMIT,
                "--enrol-mind",
                s(&mind),
            ],
        );
        assert!(o.status.success(), "{}", shown(&o));
        (
            out.clone(),
            std::fs::read_to_string(out.join("run.txt")).unwrap(),
        )
    };
    let edit = "printf 'pub fn a() -> u32 {\\n    10\\n}\\n' > src/a.rs";
    let (out, text) = go(
        "passed",
        &[attempt("f0", 0), shell("c1", edit), attempt("f1", 1)],
        "2",
    );
    assert!(text.contains("outcome: Finished"), "{text}");
    let receipt = std::fs::read(out.join("enrol/receipt.txt")).unwrap();
    let n = std::fs::read_dir(out.join("enrol")).unwrap().count() - 1;
    assert!(n >= 1, "{text}");
    assert!(
        text.contains(&format!("enrol: {n} atoms into {}\n", mind.display())),
        "{text}"
    );
    assert!(
        text.contains(&format!("receipt {}\n", sha(&receipt))),
        "{text}"
    );
    // Not knowledge: the gate never passed.
    let (out, text) = go("stalled", &[attempt("f0", 0)], "1");
    assert!(!text.contains("outcome: Finished"), "{text}");
    assert!(
        text.contains("enrol: nothing: the run did not end in an accepted finish"),
        "{text}"
    );
    assert!(!out.join("enrol").exists());
}
