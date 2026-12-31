//! The test-command gate (packet COORD-4) driven as the program it is:
//! `om-loop --verifier test_command --gate FILE` on a tiny workspace against
//! the protocol peer (a conformance fixture, not a model: each test chooses
//! every reply), its refusals before anything is written, and `om-loop arms
//! --task-set` on a set of two tasks, each run in its own fresh copy of its
//! task's workspace and checked by its own gate.
//!
//! Provenance: written in this repository 2026-12-22, packet COORD-4. Every
//! file below is written by the test.

pub(super) use super::common::om_loop_unlimited as om_loop;
use super::common::*;
use super::dispatch::{
    code, files_under, s, says_the_loss_once, shown, swap, RoutedPeer, ALPHA, A_SCRIPT, BRAVO,
    B_SCRIPT,
};
use om_harness::ir::harness_loop::{EntryKind, GateResult, LoopOutcome};
use om_harness::{replay_loop, DeliverableStore, DirStore, LoopLog};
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

fn attempts(log: &LoopLog) -> Vec<GateResult> {
    log.entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Attempt(a) => Some(a.result),
            _ => None,
        })
        .collect()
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
        )) && text.contains("(the plan names the verifier only; this digest is not in the plan)\ngate-confinement: os=none (the gate's command runs what the model edited with no jail, "),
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
    let store = DirStore::open(out.join("store")).unwrap();
    let again = replay_loop(&plan, &log, &store).unwrap();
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
    let mut t = "om-loop dispatch template v2\nwall-seconds 120\n".to_string();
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
    // Second review, findings HV2-4 and HV2-8: no folder was opened and the
    // template names no credential, so the results carry no line of either.
    assert!(
        !text.contains("run-folder") && !text.contains("credential-reach"),
        "{text}"
    );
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
    // HARDEN-1 finding H-7: every child runs in the jail, with the internet.
    let confined = format!(
        "shell-confinement: plan-arguments=unconfined {} closes=",
        jail_words("network=internet (--offline-shell closes it)")
    );
    assert!(run_txt.contains(&confined), "{run_txt}");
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
    let e =
        om_harness_model::task_set::materialize(&set.tasks[0], d, None, &d.join("start/t1"), &[])
            .unwrap_err();
    assert!(e.contains("the task set pins"), "{e}");
    let ok =
        om_harness_model::task_set::materialize(&set.tasks[1], d, None, &d.join("start/t2"), &[])
            .unwrap();
    assert_eq!(ok, tree_digest(&d.join("ws/bravo")).unwrap());
    let unused: PathBuf = d.join("start/t1");
    assert!(!unused.exists());
}

const POLICY: &str = "om-loop dispatch coord v1\nrepeat-window 16\nrepeat-count 16\nfailing-streak 16\ngrace-turns 8\nenvelope none\nanswerer rule\nredesign-bound 4\nwait-ms 30000\non-silence own\nmax-redesigns 2\nsame-approach 2\nnudges off\n";

/// A template of version 2 (its runs in the default jail) on `endpoint`,
/// with the test command as the verifier, a wall, and `more`.
fn template_v2(path: &Path, endpoint: &str, wall: u64, more: &[&str]) {
    let mut t = format!("om-loop dispatch template v2\nwall-seconds {wall}\n");
    let fixed = [
        "--endpoint",
        endpoint,
        "--model",
        "peer-model",
        "--context-window",
        "8192",
        "--tokens-unlimited",
        "--verifier",
        "test_command",
        "--stall-limit",
        "1",
    ];
    for a in fixed.iter().chain(more) {
        t.push_str(&format!("arg {a}\n"));
    }
    std::fs::write(path, t).unwrap();
}

/// Second review, findings HV2-4, HV2-5 and HV2-8, on a real arms run of
/// one cell. The first task's command opens the arms folder by its path
/// and the run then passes its gate; the second task's command opens its
/// own run folder and the run waits to its wall. The arms folder and the
/// stopped run's folder end closed, and the results say that each stood
/// open. The template names a credential and every run has a gate, whose
/// command has no jail: the arms runner warns once, and its results carry
/// the line the run's own record carries. No run records that its folder
/// stood open before it began: the runner makes each closed.
///
/// The wall of each run is 4 seconds of the real clock: the first run must
/// have passed its gate by then and the second must have run its one
/// command. On a machine too slow for that the test fails (the first run
/// has no pass, or the results have no `run-folder of` line); it does not
/// pass wrongly.
///
/// Review of the second round's fixes, finding H4-1: the arms folder the
/// first run opened is now closed before the second run is started, and
/// the results say so in a line of their own. The second run's command
/// opens the arms folder as well, after that close, so the end check still
/// has a folder to close and its line is still shown.
#[test]
fn the_arms_runner_closes_its_folders_again_and_says_who_can_read_the_token() {
    const OPENED: &str = "a command changed its mode during the run; closed again at the end (mode 0700). Other accounts could read what it held if that mode let them.";
    let dir = TempDir::new("gate-arms-folder");
    let d = dir.path();
    let out = d.join("out");
    let opens = format!("chmod 755 {} && {A_SCRIPT}", s(&out));
    let opens_both = format!("chmod 755 .. && chmod 755 {}", s(&out));
    let peer = RoutedPeer::start(&[
        (ALPHA, vec![shell("c1", &opens), attempt("f0", 0)]),
        (BRAVO, vec![shell("c1", &opens_both), "hold".to_string()]),
    ]);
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
    let set = d.join("set.txt");
    std::fs::write(&set, task_set_text(d, &gate_a, &gate_b)).unwrap();
    let tpl = d.join("template.txt");
    let mut more = vec!["--api-key-env", "OM_T_KEY"];
    more.extend(may_chmod(&out));
    template_v2(&tpl, &peer.base(), 4, &more);
    let policy = d.join("coord.txt");
    std::fs::write(&policy, POLICY).unwrap();
    let o = Command::new(recorder_path())
        .args(["arms", "--template", s(&tpl), "--coord", s(&policy)])
        .args(["--out", s(&out), "--task-set", s(&set), "--cells", "C0-off"])
        .env("OM_T_KEY", "a-token-of-the-test")
        .output()
        .unwrap();
    assert_eq!(code(&o), 0, "{}", shown(&o));
    let text = std::fs::read_to_string(out.join("results.txt")).unwrap();
    assert!(
        text.contains("\nrun C0-off t1 exit=0 passed=yes "),
        "{text}"
    );
    assert!(
        text.contains("\nrun C0-off t2 exit=none no_record: "),
        "{text}"
    );
    // The run with no record is counted as one.
    let row = text
        .lines()
        .find(|l| l.starts_with("C0-off "))
        .unwrap_or("");
    assert!(row.ends_with(" 1"), "{text}");
    assert_eq!(
        lines_with(&text, "run-folder"),
        [
            format!("run-folder of C0-off/t2: {OPENED}"),
            CLOSED_BEFORE_A_RUN.to_string(),
            format!("run-folder: {OPENED}")
        ],
        "{text}"
    );
    for folder in [out.clone(), out.join("C0-off/t1"), out.join("C0-off/t2")] {
        assert_eq!(mode_of(&folder), 0o700, "{}", folder.display());
    }
    let run_txt = std::fs::read_to_string(out.join("C0-off/t1/run.txt")).unwrap();
    assert!(lines_with(&run_txt, "run-folder").is_empty(), "{run_txt}");
    if !umask_leaves_a_new_folder_open(d) {
        say_the_umask_hides(
            "that the arms runner makes each run's folder closed, so that no run records \
             that its folder stood open",
        );
    }
    let said = lines_with(&text, "credential-reach: ");
    assert_eq!(said.len(), 1, "{text}");
    // Linux names the gate's command; a Mac can hide the variable from
    // nothing of this user, and says that.
    let reader = if MAC {
        NOT_HIDDEN
    } else {
        "the gate's command (no jail)"
    };
    assert!(
        said[0].starts_with("credential-reach: --api-key-env OM_T_KEY: ")
            && said[0].contains(reader),
        "{text}"
    );
    assert_eq!(
        lines_with(&run_txt, "credential-reach: "),
        said,
        "{run_txt}"
    );
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert_eq!(
        lines_with(&err, "om-loop arms: warning: its runs: "),
        [format!("om-loop arms: warning: its runs: {}", said[0])],
        "{err}"
    );
    assert!(!text.contains("a-token-of-the-test") && !err.contains("a-token-of-the-test"));
}

/// The two tasks of [`task_set_text`] laid out under `d` with their gates
/// and the arms policy: the set's file and the policy's.
fn two_task_set(d: &Path) -> (PathBuf, PathBuf) {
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
    let set = d.join("set.txt");
    std::fs::write(&set, task_set_text(d, &gate_a, &gate_b)).unwrap();
    let policy = d.join("coord.txt");
    std::fs::write(&policy, POLICY).unwrap();
    (set, policy)
}

/// An arms run of the cells `cells` of [`two_task_set`], one run after the
/// other, whose two runs each make one shell call (`first`, `second`) and
/// then finish. The template's wall is two minutes, so nothing here waits
/// for a clock. Returns the command's output.
fn arms_of_two(d: &Path, cells: &str, first: &str, second: &str, more: &[&str]) -> Output {
    let peer = RoutedPeer::start(&[
        (ALPHA, vec![shell("c1", first), attempt("f0", 0)]),
        (BRAVO, vec![shell("c1", second), attempt("f0", 0)]),
    ]);
    let (set, policy) = two_task_set(d);
    let tpl = d.join("template.txt");
    template_v2(&tpl, &peer.base(), 120, more);
    Command::new(recorder_path())
        .args(["arms", "--template", s(&tpl), "--coord", s(&policy)])
        .args(["--out", s(&d.join("out")), "--task-set", s(&set)])
        .args(["--cells", cells, "--parallel", "1"])
        .output()
        .unwrap()
}

/// The line a command keeps when it closed its own folder before a run.
const CLOSED_BEFORE_A_RUN: &str = "run-folder: a command changed its mode during the run; closed again before the next run was started (mode 0700). Other accounts could read what it held if that mode let them.";

/// Review of the second round's fixes, finding H4-1, on a real arms run of
/// one cell of two runs, one after the other. The first run's command
/// opens the arms folder to every account (`chmod 777` on its path; the
/// jail does not govern a mode). The folder of the second run is made
/// under it by a rule that refuses a directory every account can write:
/// the arms run ended there, with exit 1, the folder at mode 0777 and no
/// results. Now the arms runner closes its folder before the second run,
/// goes on to its end as the same arms run without that command does (the
/// control: same exit, same table, no run-folder line), and says in its
/// results that the folder was open meanwhile.
///
/// The first run itself ends with exit 1 and says why in its own record:
/// when it ended, its folder stood under a directory every account could
/// write. The arms runner's look at that run's folder says the same. Both
/// are the second round's rule and true of that moment; the runner closes
/// its folder right after, before the next run.
#[test]
fn a_command_that_opens_the_arms_folder_to_every_account_does_not_end_the_arms_run() {
    // The table (everything but the runs' lines and the folders'), and the
    // runs' lines without each run's time.
    let table = |text: &str| -> Vec<String> {
        (text
            .lines()
            .filter(|l| !l.starts_with("run-folder") && !l.starts_with("run ")))
        .map(str::to_string)
        .collect()
    };
    let runs = |text: &str| -> Vec<String> {
        (text.lines().filter(|l| l.starts_with("run ")))
            .map(|l| l.split(" millis=").next().unwrap_or(l).to_string())
            .collect()
    };
    let plain = TempDir::new("gate-arms-777-control");
    let control = arms_of_two(plain.path(), "C0-off", A_SCRIPT, B_SCRIPT, &[]);
    assert_eq!(code(&control), 0, "{}", shown(&control));
    let control_text = std::fs::read_to_string(plain.path().join("out/results.txt")).unwrap();
    assert!(
        lines_with(&control_text, "run-folder").is_empty(),
        "{control_text}"
    );
    assert!(
        control_text.contains("\nC0-off off none 2 2 "),
        "{control_text}"
    );
    assert_eq!(runs(&control_text).len(), 2, "{control_text}");

    let dir = TempDir::new("gate-arms-777");
    let out = dir.path().join("out");
    let opens = format!("chmod 777 {} && {A_SCRIPT}", s(&out));
    let o = arms_of_two(dir.path(), "C0-off", &opens, B_SCRIPT, &may_chmod(&out));
    assert_eq!(code(&o), code(&control), "{}", shown(&o));
    let text = std::fs::read_to_string(out.join("results.txt")).unwrap();
    assert_eq!(table(&text), table(&control_text), "{text}");
    let same_but_the_first_exit: Vec<String> = (runs(&control_text).iter())
        .map(|l| l.replace("run C0-off t1 exit=0 ", "run C0-off t1 exit=1 "))
        .collect();
    assert_eq!(runs(&text), same_but_the_first_exit, "{text}");
    let folders = lines_with(&text, "run-folder");
    assert_eq!(folders.len(), 2, "{text}");
    assert!(
        folders[0].starts_with("run-folder of C0-off/t1: closed to other accounts (mode 0700), but its name is not safe to use: ")
            && folders[0].contains("can be written by every account (mode 777, no sticky bit)"),
        "{text}"
    );
    assert_eq!(folders[1], CLOSED_BEFORE_A_RUN, "{text}");
    // The results stand with the lines in them: none is said a second
    // time on standard error.
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(!err.contains("run-folder"), "{err}");
    let first_run = std::fs::read_to_string(out.join("C0-off/t1/run.txt")).unwrap();
    assert_eq!(lines_with(&first_run, "run-folder").len(), 1, "{first_run}");
    assert!(
        lines_with(&first_run, "run-folder")[0].starts_with(
            "run-folder: closed to other accounts (mode 0700), but its name is not safe to use: "
        ),
        "{first_run}"
    );
    let second_run = std::fs::read_to_string(out.join("C0-off/t2/run.txt")).unwrap();
    assert!(
        lines_with(&second_run, "run-folder").is_empty(),
        "{second_run}"
    );
    // The folder's own mode is what keeps other accounts from everything
    // under it: the tasks, the gates, the template, the runs' output.
    assert_eq!(mode_of(&out), 0o700);
    for run in ["C0-off/t1", "C0-off/t2"] {
        assert_eq!(mode_of(&out.join(run)), 0o700, "{run}");
    }

    // One directory lower, the cell's: the next run's folder was refused
    // under it, and the arms run ended with no results. The last run's
    // command opens it as well, for the end check to close.
    let dir = TempDir::new("gate-arms-777-cell");
    let out = dir.path().join("out");
    let cell = out.join("C0-off");
    let [first, last] =
        [A_SCRIPT, B_SCRIPT].map(|script| format!("chmod 777 {} && {script}", s(&cell)));
    // A Mac's run changes a mode only in what it was given; the arms folder,
    // which holds the cell's, stands before the first run.
    let o = arms_of_two(dir.path(), "C0-off", &first, &last, &may_chmod(&out));
    assert_eq!(code(&o), code(&control), "{}", shown(&o));
    let text = std::fs::read_to_string(out.join("results.txt")).unwrap();
    assert_eq!(table(&text), table(&control_text), "{text}");
    let both_exits: Vec<String> = (runs(&control_text).iter())
        .map(|l| l.replace(" exit=0 ", " exit=1 "))
        .collect();
    assert_eq!(runs(&text), both_exits, "{text}");
    let folders = lines_with(&text, "run-folder");
    assert!(
        folders.len() == 4
            && folders[0].starts_with("run-folder of C0-off/t1: closed to other accounts")
            && folders[1].starts_with("run-folder of C0-off/t2: closed to other accounts"),
        "{text}"
    );
    let of_the_cell = |line: &str| line.replace("run-folder:", "run-folder of C0-off:");
    assert_eq!(
        folders[2..],
        [
            of_the_cell(CLOSED_BEFORE_A_RUN),
            of_the_cell(CLOSED_AT_THE_END)
        ],
        "{text}"
    );
    assert_eq!([mode_of(&out), mode_of(&cell)], [0o700; 2]);

    // The directory above the arms folder, opened by the last run: the
    // folder's name is not safe to use at the end. The results stand in it,
    // and the error says that it is closed (it said that it was not).
    let dir = TempDir::new("gate-arms-777-above");
    let out = dir.path().join("out");
    let last = format!("chmod 777 {} && {B_SCRIPT}", s(dir.path()));
    let grant = may_chmod(dir.path());
    let o = arms_of_two(dir.path(), "C0-off", A_SCRIPT, &last, &grant);
    assert_eq!(code(&o), 1, "{}", shown(&o));
    let text = std::fs::read_to_string(out.join("results.txt")).unwrap();
    assert_eq!(table(&text), table(&control_text), "{text}");
    let lost =
        "run-folder: closed to other accounts (mode 0700), but its name is not safe to use: ";
    assert_eq!(lines_with(&text, lost).len(), 1, "{text}");
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(
        err.contains("om-loop arms: the folder of the arms run is closed to other accounts, but its name is not safe to use (see results.txt): ")
            && !err.contains("is not closed"),
        "{err}"
    );
    assert_eq!((mode_of(dir.path()), mode_of(&out)), (0o777, 0o700));
    says_the_loss_once(&err);

    // Moved away by the last run, with another directory put at its name: the
    // results go with the folder, and nothing into the other one.
    let dir = TempDir::new("gate-arms-moved");
    let (out, away) = (dir.path().join("out"), dir.path().join("away"));
    let grant = ["--shell-write", s(dir.path())];
    let o = arms_of_two(dir.path(), "C0-off", A_SCRIPT, &swap(&out, &away), &grant);
    assert_eq!(code(&o), 1, "{}", shown(&o));
    let text = std::fs::read_to_string(away.join("results.txt")).unwrap();
    assert_eq!(lines_with(&text, lost).len(), 1, "{text}");
    assert_eq!(
        files_under(&out),
        Vec::<std::path::PathBuf>::new(),
        "{}",
        shown(&o)
    );
    assert_eq!([mode_of(&out), mode_of(&away)], [0o700; 2]);
}

/// The end check's line for a folder a command had opened, as a command
/// that starts runs prints it on its way out in an error.
const CLOSED_AT_THE_END: &str = "run-folder: a command changed its mode during the run; closed again at the end (mode 0700). Other accounts could read what it held if that mode let them.";

/// Where `line` and then a line that starts with `error` stand in `err`:
/// the run-folder line is printed before the error.
fn said_before_the_error(err: &str, line: &str, error: &str) -> bool {
    let lines: Vec<&str> = err.lines().collect();
    let at = |wanted: &dyn Fn(&str) -> bool| lines.iter().position(|l| wanted(l));
    match (at(&|l| l == line), at(&|l| l.starts_with(error))) {
        (Some(said), Some(failed)) => said < failed,
        _ => false,
    }
}

/// Finding H4-1, the way out after the end check. The last run's command
/// opens the arms folder and makes a directory at the name of the results
/// (the template grants it the folder to write). The end check closes the
/// folder; the results then cannot be written. The arms run ended there
/// with the end check's line lost. Now the line is printed on standard
/// error before the error, and the error names the file.
#[test]
fn an_arms_run_whose_results_cannot_be_written_still_says_what_its_end_check_found() {
    let dir = TempDir::new("gate-arms-no-results");
    // The program names what it cannot write with the links followed.
    let out = dir.path().canonicalize().unwrap().join("out");
    let last = format!(
        "chmod 755 {0} && mkdir {0}/results.txt && {B_SCRIPT}",
        s(&out)
    );
    let o = arms_of_two(
        dir.path(),
        "C0-off",
        A_SCRIPT,
        &last,
        &["--shell-write", s(&out)],
    );
    assert_eq!(code(&o), 1, "{}", shown(&o));
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    let error = format!(
        "om-loop arms: cannot write {}: ",
        out.join("results.txt").display()
    );
    assert!(
        said_before_the_error(&err, &format!("om-loop arms: {CLOSED_AT_THE_END}"), &error),
        "{err}"
    );
    assert_eq!(mode_of(&out), 0o700);
    assert!(out.join("results.txt").is_dir());
}

/// Finding H4-1, the way out before the end check, in two forms.
///
/// The first run's command opens the arms folder and puts a file at the
/// name of the second run's folder: the arms runner closes its folder
/// before the second run, cannot make that run's folder, and ends in that
/// error. The line it kept for the close is printed before the error.
///
/// In a cell with a coordinator, the last run's command opens the arms
/// folder and makes a directory at the name of the coordinator's head
/// file. The arms run ends when it cannot write that file, after the last
/// run and before its end check: the way out is what closes the folder,
/// and it says so.
#[test]
fn an_arms_run_that_ends_in_an_error_before_its_end_check_closes_its_folder_and_says_so() {
    let dir = TempDir::new("gate-arms-no-run-folder");
    // The program names what it cannot write with the links followed.
    let out = dir.path().canonicalize().unwrap().join("out");
    let second = out.join("C0-off/t2");
    let first = format!(
        "chmod 755 {} && rm -rf {1} && : > {1} && {A_SCRIPT}",
        s(&out),
        s(&second)
    );
    let o = arms_of_two(
        dir.path(),
        "C0-off",
        &first,
        B_SCRIPT,
        &["--shell-write", s(&out)],
    );
    assert_eq!(code(&o), 1, "{}", shown(&o));
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(
        said_before_the_error(
            &err,
            &format!("om-loop arms: {CLOSED_BEFORE_A_RUN}"),
            &format!("om-loop arms: {}: ", second.display()),
        ),
        "{err}"
    );
    assert_eq!(mode_of(&out), 0o700);
    assert!(second.is_file() && !out.join("results.txt").exists());

    let dir = TempDir::new("gate-arms-no-coord-head");
    let out = dir.path().canonicalize().unwrap().join("out");
    let head = out.join("C2-off/coord/coord.head");
    let last = format!(
        "chmod 755 {} && mkdir -p {} && {B_SCRIPT}",
        s(&out),
        s(&head)
    );
    let o = arms_of_two(
        dir.path(),
        "C2-off",
        A_SCRIPT,
        &last,
        &["--shell-write", s(&out)],
    );
    assert_eq!(code(&o), 1, "{}", shown(&o));
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(
        said_before_the_error(
            &err,
            &format!("om-loop arms: {CLOSED_AT_THE_END}"),
            &format!("om-loop arms: cannot write {}: ", head.display()),
        ),
        "{err}"
    );
    assert_eq!(mode_of(&out), 0o700);
    assert!(head.is_dir() && !out.join("results.txt").exists());
}

/// Second review, finding HV2-8. The helper programs that make a task's
/// start state (git, tar, patch) are started without the variables the runs
/// name as credentials, and with the rest of the environment. The helper
/// here is a script named `git`, first on the path, that writes down the
/// environment it was given and fails; the arms run is refused at it.
#[test]
fn a_helper_that_makes_a_start_state_is_not_given_the_runs_credentials() {
    use std::os::unix::fs::PermissionsExt;
    let dir = TempDir::new("gate-helper-env");
    let d = dir.path();
    let saw = d.join("saw.txt");
    let bin = d.join("bin");
    write(
        &bin.join("git"),
        &format!("#!/bin/sh\nenv > {}\nexit 7\n", s(&saw)),
    );
    std::fs::set_permissions(bin.join("git"), std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::create_dir_all(d.join("repo")).unwrap();
    let gate = gate_text("10", "src/a.rs");
    write(&d.join("gates/a.txt"), &gate);
    write(
        &d.join("fix.patch"),
        "not applied: the helper before it fails\n",
    );
    let set = d.join("set.txt");
    std::fs::write(
        &set,
        format!(
            "om-loop task set v1\ntask t1\nsource commit {COMMIT} fix.patch {}\ngate gates/a.txt {}\ntext {}\n{TASK_A}\n",
            sha(b"not applied: the helper before it fails\n"),
            sha(gate.as_bytes()),
            TASK_A.len()
        ),
    )
    .unwrap();
    let tpl = d.join("template.txt");
    let named = [
        "--api-key-env",
        "OM_T_KEY",
        "--library",
        "http://127.0.0.1:1/",
    ];
    let library = ["--library-collection", "c", "--key-env", "OM_T_LIBRARY_KEY"];
    template_v2(&tpl, "http://127.0.0.1:1", 30, &[named, library].concat());
    let policy = d.join("coord.txt");
    std::fs::write(&policy, POLICY).unwrap();
    let out = d.join("out");
    let path = format!("{}:{}", s(&bin), std::env::var("PATH").unwrap());
    let o = Command::new(recorder_path())
        .args(["arms", "--template", s(&tpl), "--coord", s(&policy)])
        .args([
            "--out",
            s(&out),
            "--task-set",
            s(&set),
            "--repo",
            s(&d.join("repo")),
        ])
        .args(["--cells", "C0-off"])
        .env("PATH", path)
        .env("OM_T_KEY", "a-token-of-the-test")
        .env("OM_T_LIBRARY_KEY", "a-library-key-of-the-test")
        .env("OM_T_OTHER", "kept")
        .output()
        .unwrap();
    assert_eq!(code(&o), 1, "{}", shown(&o));
    assert!(shown(&o).contains("git archive of"), "{}", shown(&o));
    // Only this test's own variables are looked at and shown: the rest of
    // the environment is the machine's and is not for a test log. The
    // control is the variable no option names, which is still there.
    let given = std::fs::read_to_string(&saw).unwrap();
    let ours: Vec<&str> = given.lines().filter(|l| l.starts_with("OM_T_")).collect();
    assert_eq!(
        ours,
        ["OM_T_OTHER=kept"],
        "the helper's variables of this test"
    );
    assert!(
        !given.contains("-of-the-test"),
        "a credential's value reached the helper"
    );
    assert!(
        given.contains("PATH="),
        "the helper kept the rest of its environment"
    );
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
    // The atoms are kept with the trajectory through them.
    let kept = ok_stdout(&om_loop_args(&["mind", "open", "--dir", s(&mind)]));
    assert!(kept.contains("\ntrajectories 1\n"), "{kept}");
    // Not knowledge: the gate never passed.
    let (out, text) = go("stalled", &[attempt("f0", 0)], "1");
    assert!(!text.contains("outcome: Finished"), "{text}");
    assert!(
        text.contains("enrol: nothing: the run did not end in an accepted finish"),
        "{text}"
    );
    assert!(!out.join("enrol").exists());
}

/// The command the model edited can leave a pipe where a protected file was.
/// The gate reads that file without the jail, so it must not wait there.
#[test]
fn a_pipe_in_a_protected_files_place_does_not_hold_the_gate() {
    let dir = TempDir::new("gate-pipe");
    let work = dir.path().join("ws");
    std::fs::create_dir_all(&work).unwrap();
    mkfifo(&work.join("test.txt"));
    let gate = dir.path().join("gate.txt");
    let text = format!(
        "om-loop gate v1\nprogram true\nwall-seconds 30\nprotect test.txt {}\n",
        sha(b"x")
    );
    std::fs::write(&gate, text).unwrap();
    let mut args = Command::new(recorder_path());
    args.args(["gate", "--gate"])
        .arg(&gate)
        .arg("--dir")
        .arg(&work);
    let mut child = args.stdout(std::process::Stdio::piped()).spawn().unwrap();
    let began = std::time::Instant::now();
    while child.try_wait().unwrap().is_none() {
        if began.elapsed().as_secs() >= 20 {
            child.kill().unwrap();
            panic!("the gate still waits at the pipe");
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(1));
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(said.contains("test.txt"), "{said}");
}

/// A protected path may be a link and its file of any length: what is compared
/// is the digest of the file it names. A pipe there is refused.
#[test]
fn a_protected_file_behind_a_link_or_over_four_mebibytes_is_compared_by_its_digest() {
    use om_harness_model::gate::{parse_gate, ready};
    let temp = TempDir::new("protect-link");
    let dir = temp.path();
    let long = vec![b'x'; (4 << 20) + 1];
    std::fs::write(dir.join("real.rs"), &long).unwrap();
    std::os::unix::fs::symlink("real.rs", dir.join("t.rs")).unwrap();
    let want = om_harness::sha256(&long);
    let text = format!(
        "om-loop gate v1\nprogram ls\nwall-seconds 10\nprotect t.rs {want}\nprotect real.rs {want}\n"
    );
    let changed = || {
        let gate = parse_gate(text.as_bytes()).unwrap();
        ready(gate, dir, &|_| None).unwrap().run().unwrap().changed
    };
    assert_eq!(changed(), [""; 0]);
    std::fs::write(dir.join("other.rs"), "assert!(true);").unwrap();
    std::fs::remove_file(dir.join("t.rs")).unwrap();
    std::os::unix::fs::symlink("other.rs", dir.join("t.rs")).unwrap();
    assert_eq!(changed(), ["t.rs"]);
    std::fs::remove_file(dir.join("t.rs")).unwrap();
    let made = Command::new("mkfifo").arg(dir.join("t.rs")).status();
    assert!(made.unwrap().success());
    assert_eq!(changed(), ["t.rs"]);
}

/// A failed attempt is answered only by the passed attempt that says it
/// answers it: one no passing attempt names gives no atom, though the run
/// went on to pass.
#[test]
fn a_failed_attempt_is_answered_only_by_the_attempt_that_names_it() {
    let dir = TempDir::new("enrol-answers");
    let edit = "printf 'pub fn a() -> u32 {\\n    10\\n}\\n' > src/a.rs";
    let lines = [
        attempt("f0", 0),
        shell("c0", "echo note > src/note"),
        attempt("f1", 1),
        shell("c1", edit),
        attempt("f2", 2),
    ];
    let fixtures: Vec<&str> = lines.iter().map(String::as_str).collect();
    let peer = Peer::start(&fixtures);
    let out = dir.path().join("run");
    let work = out.join("work");
    write(&work.join("src/a.rs"), "pub fn a() -> u32 {\n    1\n}\n");
    let gate_file = dir.path().join("gate.txt");
    write(&gate_file, &gate_text("10", "src/a.rs"));
    let task = dir.path().join("task.txt");
    write(&task, TASK_A);
    let flags = [
        "--verifier",
        "test_command",
        "--gate",
        s(&gate_file),
        "--stall-limit",
        "3",
        "--workspace",
        s(&work),
        "--workspace-commit",
        COMMIT,
    ];
    let o = om_loop(&peer, &out, &task, &flags);
    assert!(o.status.success(), "{}", shown(&o));
    let e = om_harness_model::enrol::enrol(&out, None).unwrap();
    let receipt = String::from_utf8(e.receipt).unwrap();
    for line in ["failures_without_an_answer 1", "failure-with-reason 1"] {
        assert!(receipt.contains(line), "{line:?} not in {receipt}");
    }
    // The attempt that was answered is the one the passing one names.
    let failure = e.atoms.iter().find(|a| a.turns.len() == 2).unwrap();
    assert_eq!(failure.turns, [3, 5]);
}
