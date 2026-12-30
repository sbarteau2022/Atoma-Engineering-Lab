//! A finished run opened at a turn and gone on from there (packet STEP,
//! ONE_MIND.md §8.4.66). The replies are chosen by the test (the protocol
//! peer, not a model); the runs, the shell, the files, the logs and the
//! replays are the real ones.
//!
//! Provenance: written in this repository (packet STEP, 2026-12-25).

use super::common::om_loop_unlimited as om_loop;
use super::common::*;
use super::dispatch::s;
use super::report::{call, coordinated, copy_tree, flip, read_json, shell, text};
use om_harness::LoopLog;
use om_harness_model::steps::Steps;
use om_harness_model::tree::Tree;
use serde_json::json;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const COMMIT: &str = "0a0b0c0d0a0b0c0d0a0b0c0d0a0b0c0d0a0b0c0d";
const FIRST: &str = "mkdir -p d && echo one > d/a && ln -s a d/l && echo kept > \"$TMPDIR/t\"";
const SECOND: &str = "echo two > d/a && rm d/l && printf b > b && chmod 6755 b";
/// Run again it would not give what it gave.
const THIRD: &str = "date +%s%N > when; cat when";
const LOOK: &str = "cat d/a b \"$TMPDIR/t\"; test -e when && echo when stands; test -e d/l && echo d/l stands; true";

fn step(run: &Path, more: &[&str]) -> Output {
    Command::new(recorder_path())
        .args(["step", s(run)])
        .args(more)
        .output()
        .unwrap()
}

fn log(run: &Path) -> LoopLog {
    let head = hex(&text(&run.join("loop.head")));
    LoopLog::read_verified(&run.join("loop.log"), head).unwrap()
}

fn tree(dir: &Path) -> String {
    Tree::read(dir).unwrap().digest().unwrap().to_string()
}

/// One peer answers every run of a test: a run names its model by address.
struct Runs {
    dir: TempDir,
    task: PathBuf,
    peer: Peer,
}

impl Runs {
    fn new(tag: &str, replies: &[Vec<String>]) -> Runs {
        let dir = TempDir::new(tag);
        let all: Vec<&str> = replies.iter().flatten().map(String::as_str).collect();
        Runs {
            task: task_file(&dir),
            peer: Peer::start(&all),
            dir,
        }
    }

    fn at(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    fn run(&self, name: &str, more: &[&str]) -> (Output, PathBuf) {
        let out = self.at(name);
        (om_loop(&self.peer, &out, &self.task, more), out)
    }

    fn from(&self, name: &str, run: &Path, turn: &str, more: &[&str]) -> (Output, PathBuf) {
        let from = ["--from", s(run), "--from-turn", turn];
        self.run(name, &[&from[..], more].concat())
    }
}

fn first_run() -> Vec<String> {
    vec![
        shell("c1", FIRST),
        shell("c2", SECOND),
        shell("c3", THIRD),
        "finish-call".into(),
    ]
}

#[test]
fn a_finished_run_opens_at_any_turn_and_goes_on_from_one() {
    let look = || vec![shell("n1", LOOK), "finish-call".to_string()];
    let runs = Runs::new("steps", &[first_run(), look(), look()]);
    let kept = ["--keep-steps", "--tap", "--whole-replies"];
    let (done, a) = runs.run("a", &kept);
    ok(&done);
    let chain = log(&a);

    // Every turn opens, and what it gives is what was there and was sent.
    for (turn, a_holds) in [
        (1, None),
        (2, Some("one\n")),
        (3, Some("two\n")),
        (4, Some("two\n")),
    ] {
        let to = runs.at(&format!("open{turn}"));
        let said = ok_stdout(&step(&a, &[&turn.to_string(), "--out", s(&to)]));
        assert_eq!(text(&to.join("step.txt")), said);
        assert_eq!(
            std::fs::read(to.join("request.1.json")).unwrap(),
            runs.peer.request_body(turn),
            "{said}"
        );
        let a_now = std::fs::read_to_string(to.join("files/work/d/a")).ok();
        assert_eq!(a_now.as_deref(), a_holds, "{said}");
        let link = to.join("files/work/d/l").symlink_metadata().is_ok();
        assert_eq!(link, turn == 2, "{said}");
        assert_eq!(to.join("files/work/when").exists(), turn == 4, "{said}");
        assert_eq!(to.join("files/shell-tmp/t").exists(), turn > 1, "{said}");
        if turn == 3 {
            let shown = text(&to.join("call.1.shown.txt"));
            let when = text(&a.join("work/when"));
            assert_eq!(text(&to.join("call.1.output")), when);
            assert!(shown.contains(when.trim()), "{shown}");
            assert!(text(&to.join("call.1.args.json")).contains("date"));
        }
    }
    // Whoever opens a run is not given a program that runs as them.
    let mode = |p: PathBuf| p.metadata().unwrap().permissions().mode() & 0o7777;
    // A Mac's jail lets a command set no setuid or setgid bit: there the
    // `chmod` is refused and the file stays as it was made.
    let (in_run, opened) = if MAC { (0o644, 0o644) } else { (0o6755, 0o755) };
    assert_eq!(mode(a.join("work/b")), in_run);
    assert_eq!(mode(runs.at("open3/files/work/b")), opened);
    let four = runs.at("open4/files");
    assert_eq!(tree(&four.join("work")), tree(&a.join("work")));
    let list = ok_stdout(&step(&a, &[]));
    assert_eq!(list.lines().count(), 4, "{list}");
    assert_eq!(list.matches("files=kept").count(), 4, "{list}");

    // A new run from turn 3 has the first two turns by digest, sends the
    // third's request byte for byte, and finds the files of then.
    let (done, b) = runs.from("b", &a, "3", &kept);
    ok(&done);
    let (new, facts) = (log(&b), text(&b.join("run.txt")));
    let shared = om_harness::start_of_turn(&chain, 3).unwrap().entry;
    let digests = |log: &LoopLog| -> Vec<_> {
        let first = log.entries()[..shared].iter();
        first.map(|e| e.digest()).collect()
    };
    assert_eq!(digests(&chain), digests(&new));
    assert_ne!(chain.head(), new.head());
    assert!(
        facts.contains(&format!("turn=3 entry={shared} calls=2\n")),
        "{facts}"
    );
    assert!(facts.contains("replay: the same chain"), "{facts}");
    assert_eq!(runs.peer.request_body(5), runs.peer.request_body(3));
    let to = runs.at("b3");
    let said = ok_stdout(&step(&b, &["3", "--out", s(&to)]));
    let shown = text(&to.join("call.1.shown.txt"));
    assert!(shown.contains("two\nbkept"), "{shown}");
    assert!(!shown.contains("stands"), "{shown}");
    assert!(said.contains("started_from: run="), "{said}");
    assert_eq!(
        tree(&to.join("files/work")),
        tree(&runs.at("open3/files/work"))
    );
    assert!(!b.join("from-first").exists());
    // What the first run holds is said, not made up.
    let said = ok_stdout(&step(&b, &["2"]));
    assert!(said.contains("was started from turn 3"), "{said}");
    assert!(said.contains("request 1: none: sent by the run"), "{said}");

    // And a run from that run's turn 4.
    let (done, c) = runs.from("c", &b, "4", &kept);
    ok(&done);
    let same = log(&c);
    let turn4 = om_harness::start_of_turn(&new, 4).unwrap();
    assert_eq!(same.entries()[turn4.entry - 1].digest(), turn4.shared);
    assert_eq!(runs.peer.request_body(7), runs.peer.request_body(6));

    // Its report: the first run's calls are named as such, not as untimed.
    let report = runs.at("report");
    om_report::compile(&b, &[], &report).unwrap();
    let told = read_json(&report.join("agents/loop.json"));
    assert_eq!(told["record"]["started_from"]["turn"], json!(3), "{told}");
    let calls = told["model_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 4);
    for (i, c) in calls.iter().enumerate() {
        assert_eq!(c.get("pieces").is_some(), i >= 2, "{c}");
    }
    let why = calls[0]["first_token_ns"]["absent"].as_str().unwrap();
    assert!(why.contains("started from"), "{why}");
    assert!(told["time_in_task_ms"]["started_unix"].is_u64(), "{told}");
    assert!(text(&report.join("index.html")).contains("started from turn 3"));

    let e = om_seal::LoopRun::open(&b).err().unwrap().to_string();
    assert!(e.contains("started from a turn of another run"), "{e}");

    // Where it says it began is held to its own chain.
    let edited = runs.at("edited-from");
    copy_tree(&b, &edited);
    let from = text(&b.join("from.txt"));
    std::fs::write(
        edited.join("from.txt"),
        from.replace("calls: 2", "calls: 1"),
    )
    .unwrap();
    let e = refused(&step(&edited, &["3"]), 1);
    assert!(e.contains("does not begin as this file says"), "{e}");
}

#[test]
fn what_a_run_cannot_start_from_is_refused_by_name() {
    let runs = Runs::new("steps-refused", &[first_run(), vec!["finish-call".into()]]);
    let (done, a) = runs.run("a", &["--keep-steps"]);
    ok(&done);
    let (done, plain) = runs.run("plain", &[]);
    ok(&done);
    let asked = |name: &str, run: &Path, turn: &str, more: &[&str], code: i32, words: &str| {
        let (done, out) = runs.from(name, run, turn, more);
        let e = refused(&done, code);
        assert!(e.contains(words), "{name}: {e}");
        assert!(!out.join("plan.bin").exists(), "{name}");
        assert!(!out.join("from-first").exists(), "{name}");
    };
    asked(
        "no-steps",
        &plain,
        "1",
        &[],
        1,
        "was not run with --keep-steps",
    );
    asked("no-turn", &a, "5", &[], 1, "the run has no such turn");
    asked("no-turn-0", &a, "0", &[], 1, "the run has no such turn");
    asked(
        "other-plan",
        &a,
        "2",
        &["--max-turns", "9"],
        1,
        "only under the same plan",
    );
    // The plan does not hold what the shell is given beside its folder.
    let more = runs.at("more");
    std::fs::create_dir(&more).unwrap();
    for given in [
        ["--shell-env", "HOME"],
        ["--shell-read", s(&more)],
        ["--shell-write", s(&more)],
    ] {
        let name = format!("other{}", given[0]);
        asked(&name, &a, "2", &given, 1, "only with the same shell");
    }
    asked("a/work/in", &a, "2", &[], 1, "which is only read");
    asked(
        "kit",
        &a,
        "2",
        &["--work-plans"],
        2,
        "cannot be started from a turn",
    );
    let (done, _) = runs.run("half", &["--from", s(&a)]);
    assert!(refused(&done, 2).contains("give both"));

    // Another model under the same plan.
    let other = Peer::start(&["finish-call"]);
    let out = runs.at("other-model");
    let from = ["--from", s(&a), "--from-turn", "2"];
    let e = refused(&om_loop(&other, &out, &runs.task, &from), 1);
    assert!(e.contains("the model is not the one the run asked"), "{e}");

    // From the first turn no call was made before it, and none is taken
    // over from the earlier run.
    let (done, again) = runs.from("first-turn", &a, "1", &["--keep-steps"]);
    ok(&done);
    let kept = text(&again.join("steps.log"));
    assert_eq!(kept.matches("\ncall 1 ").count(), 1, "{kept}");

    // A folder that holds other files is left as it is.
    let used = runs.at("used");
    write(&used, "work/mine", "mine");
    let (done, _) = runs.from("used", &a, "2", &[]);
    assert!(refused(&done, 1).contains("not the ones to put there"));
    assert_eq!(text(&used.join("work/mine")), "mine");

    // An edit of the kept files or their log.
    let steps = a.join("steps");
    let one = sha(b"one\n").to_string();
    assert!(steps.join(&one).is_file());
    for (name, file) in [
        ("contents", format!("steps/{one}")),
        ("log", "steps.log".into()),
    ] {
        let copy = runs.at(name);
        copy_tree(&a, &copy);
        flip(&copy.join(&file));
        let e = refused(
            &step(&copy, &["2", "--out", s(&runs.at(&format!("{name}-out")))]),
            1,
        );
        assert!(e.contains(&one) || e.contains("steps.log"), "{name}: {e}");
    }
    // A log cut at a line, and one taken away: each link still holds.
    let cut = runs.at("cut");
    copy_tree(&a, &cut);
    let log = text(&cut.join("steps.log"));
    let last = log.trim_end().rfind('\n').unwrap();
    std::fs::write(cut.join("steps.log"), &log[..=last]).unwrap();
    let e = refused(&step(&cut, &["2"]), 1);
    assert!(e.contains("not the one run.txt names"), "{e}");
    std::fs::remove_file(cut.join("steps.log")).unwrap();
    let e = refused(&step(&cut, &["2"]), 1);
    assert!(e.contains("not the one run.txt names"), "{e}");

    let e = refused(&step(&a, &["2", "--out", s(&a.join("in"))]), 1);
    assert!(e.contains("which is only read"), "{e}");
}

/// The end is read after the loop has given the folder's rights back. Only a
/// user who is not root can fail this one.
#[test]
fn the_files_at_the_end_are_kept_when_a_command_closed_the_folder() {
    let last = shell("c1", "echo x > x; chmod 000 ..");
    let runs = Runs::new("steps-closed", &[vec![last, "finish-call".into()]]);
    let (_, a) = runs.run("a", &["--keep-steps", "--unjailed-shell"]);
    let log = text(&a.join("steps.log"));
    let end = log.lines().last().unwrap();
    assert!(end.starts_with("end work "), "{log}");
}

/// A folder a command closed is left to the reading to name, and the step is
/// kept. Only a user who is not root can fail this one.
#[test]
fn a_folder_a_command_closed_does_not_lose_the_step() {
    let closes = shell("c1", "mkdir -p shut && chmod 000 shut");
    let runs = Runs::new("steps-shut", &[vec![closes, "finish-call".into()]]);
    let (done, a) = runs.run("a", &["--keep-steps", "--unjailed-shell"]);
    ok(&done);
    let log = text(&a.join("steps.log"));
    assert!(!log.contains("cannot list"), "{log}");
    // For the folder's removal.
    std::process::Command::new("chmod")
        .args(["-R", "700", s(&a.join("work"))])
        .status()
        .unwrap();
}

/// The code graph is of the files the first run began with, as its plan has
/// it, and the file tools read the files of the turn.
#[test]
fn a_workspace_with_a_code_graph_goes_on_from_a_turn() {
    let read = |id: &str| call(id, "file_read", json!({"path": "k/src/lib.rs"}));
    // Read before the turn the second run starts from: that run has it from
    // the record.
    let asked = json!({"path": "k/src/lib.rs", "name": "first"});
    let symbol = call("s1", "symbol_read", asked);
    let edit = "echo 'pub fn later() {}' >> k/src/lib.rs";
    let runs = Runs::new(
        "steps-graph",
        &[
            vec![symbol, shell("c1", edit), read("r1"), "finish-call".into()],
            vec![read("r2"), "finish-call".into()],
        ],
    );
    let flags = |out: &Path| -> Vec<String> {
        let work = out.join("work");
        [
            "--keep-steps",
            "--workspace",
            s(&work),
            "--workspace-commit",
            COMMIT,
            "--reset-trigger-permille",
            "800",
            "--graph-depth",
            "2",
            "--code",
        ]
        .map(String::from)
        .to_vec()
    };
    let go = |name: &str, more: &[&str]| {
        let flags = flags(&runs.at(name));
        let mut all: Vec<&str> = flags.iter().map(String::as_str).collect();
        all.extend(more);
        runs.run(name, &all)
    };
    let work = runs.at("a/work");
    let member = "[package]\nname = \"k\"\nversion = \"0.1.0\"\nedition = \"2021\"\n";
    write(
        &work,
        "Cargo.toml",
        "[workspace]\nmembers = [\"k\"]\nresolver = \"2\"\n",
    );
    write(&work, "k/Cargo.toml", member);
    write(&work, "k/src/lib.rs", "pub fn first() {}\n");
    let (done, a) = go("a", &[]);
    ok(&done);
    let (done, b) = go("b", &["--from", s(&a), "--from-turn", "3"]);
    ok(&done);
    let opened = ok_stdout(&step(&b, &["1"]));
    assert!(opened.contains("call 1: symbol_read"), "{opened}");
    let graph = |run: &Path| {
        let facts = text(&run.join("run.txt"));
        let line = facts.lines().find(|l| l.starts_with("code_graph:"));
        line.unwrap().to_string()
    };
    assert_eq!(graph(&a), graph(&b));
    let to = runs.at("b2");
    let said = ok_stdout(&step(&b, &["3", "--out", s(&to)]));
    assert!(said.contains("call 1: file_read file_read"), "{said}");
    let shown = text(&to.join("call.1.shown.txt"));
    assert!(shown.contains("pub fn later()"), "{shown}");
    // A workspace no step holds.
    let away = runs.at("away");
    write(&away, "src/lib.rs", "pub fn first() {}\n");
    let elsewhere = [
        "--keep-steps",
        "--workspace",
        s(&away),
        "--workspace-commit",
        COMMIT,
    ];
    let (done, out) = runs.run("c", &elsewhere);
    assert!(refused(&done, 1).contains("must be that directory"));
    assert!(!out.exists());
}

#[test]
fn each_agent_of_a_team_opens_at_every_turn_and_goes_on_only_with_its_coordinator() {
    let dir = TempDir::new("steps-team");
    let team = coordinated(dir.path(), &["--keep-steps"]);
    for name in ["packet-a", "packet-b"] {
        let run = team.join("slices").join(name).join("run");
        let list = ok_stdout(&step(&run, &[]));
        assert_eq!(
            list.matches("files=kept").count(),
            list.lines().count(),
            "{list}"
        );
        for turn in 1..=list.lines().count() {
            let to = dir.path().join(format!("{name}-{turn}"));
            let said = ok_stdout(&step(&run, &[&turn.to_string(), "--out", s(&to)]));
            assert!(said.contains("request 1: sha256="), "{said}");
            assert!(to.join("files/work/src").is_dir(), "{said}");
        }
        let plan = om_harness::ir::harness_loop::LoopPlan::decode(
            &std::fs::read(run.join("plan.bin")).unwrap(),
        )
        .unwrap();
        assert!(plan.parts().policy.coord.is_some());
        let steps = Steps::read(&run, sha(&plan.encode())).unwrap().unwrap();
        assert!(steps.ended);
        // Its coordinator must stand where it stood then (team_steps.rs).
        let task = dir.path().join("task.txt");
        std::fs::write(&task, "x").unwrap();
        let out = dir.path().join(format!("{name}-on"));
        let on = [
            "--endpoint",
            "http://127.0.0.1:9",
            "--model",
            "m",
            "--out",
            s(&out),
            "--tokens-unlimited",
            "--from",
            s(&run),
            "--from-turn",
            "2",
            s(&task),
        ];
        let done = Command::new(recorder_path()).args(on).output().unwrap();
        let e = refused(&done, 1);
        assert!(
            e.contains("om-loop dispatch --from starts the team again"),
            "{e}"
        );
        assert!(!out.exists());
    }
}

/// Audit JAI-1 (2026-12-26). A run's record says where the paths of its shell
/// led when it began. A run started from it under the same names is refused
/// once a name leads elsewhere, and goes on when it leads there again.
#[test]
fn a_run_is_not_started_from_one_whose_shell_paths_led_elsewhere() {
    let last = || vec!["finish-call".to_string()];
    let runs = Runs::new("steps-lead", &[first_run(), last()]);
    let (given, other, name) = (runs.at("given"), runs.at("other"), runs.at("name"));
    std::fs::create_dir(&given).unwrap();
    std::fs::create_dir(&other).unwrap();
    std::os::unix::fs::symlink(&given, &name).unwrap();
    let reads = ["--shell-read", s(&name)];
    let (done, a) = runs.run("a", &[&["--keep-steps"][..], &reads].concat());
    ok(&done);
    let led = format!(
        "shell-grants-lead: read=[{:?}]",
        given.canonicalize().unwrap()
    );
    assert!(text(&a.join("run.txt")).contains(&led), "{led}");

    let to = |folder: &Path| {
        std::fs::remove_file(&name).unwrap();
        std::os::unix::fs::symlink(folder, &name).unwrap();
    };
    to(&other);
    let (done, out) = runs.from("elsewhere", &a, "4", &reads);
    let e = refused(&done, 1);
    assert!(e.contains("only with the same shell"), "{e}");
    assert!(!out.join("plan.bin").exists());
    to(&given);
    let (done, _) = runs.from("again", &a, "4", &reads);
    ok(&done);
}

/// What `step` opens as sent is held to the chain's request: an altered
/// transcript file is not handed out.
#[test]
fn a_step_opens_no_altered_request() {
    let runs = Runs::new("steps-altered", &[vec!["finish-call".to_string()]]);
    let (done, a) = runs.run("a", &["--keep-steps", "--tap", "--whole-replies"]);
    ok(&done);
    let sent = a.join("transcript/001-request.json");
    let mut bytes = std::fs::read(&sent).unwrap();
    bytes.push(b' ');
    std::fs::write(&sent, bytes).unwrap();
    let said = ok_stdout(&step(&a, &["1", "--out", s(&runs.at("altered"))]));
    assert!(
        said.contains("is not what the chain's request makes"),
        "{said}"
    );
}
