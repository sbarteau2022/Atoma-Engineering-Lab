//! `om-loop index`, run as the program it is, on folders the recorder
//! (`om-loop` itself) wrote against the protocol peer.
//!
//! Provenance: written in this repository (packet OBS-1, 2026-12-18).

use super::common::*;
use std::path::Path;
use std::process::{Command, Output};

fn record(peer: &Peer, out: &Path, task: &Path, extra: &[&str]) -> Output {
    Command::new(recorder_path())
        .args(["--endpoint", &peer.base(), "--model", "peer-model", "--out"])
        .arg(out)
        .args(extra)
        .arg(task)
        .output()
        .expect("the recorder did not start")
}

fn index(args: &[&Path], flags: &[&str]) -> Output {
    Command::new(recorder_path())
        .arg("index")
        .args(flags)
        .args(args)
        .output()
        .expect("om-loop did not start")
}

fn text(o: &Output) -> (String, String) {
    (
        String::from_utf8_lossy(&o.stdout).to_string(),
        String::from_utf8_lossy(&o.stderr).to_string(),
    )
}

#[test]
fn a_run_om_loop_recorded_is_indexed_and_verified_by_om_loop() {
    let peer = Peer::start(&[
        "call\tc1\tshell\t{\"script\":\"echo recorded > made.txt; echo done\"}",
        "finish-call",
    ]);
    let dir = TempDir::new("index-command");
    let task = dir.path().join("task.txt");
    std::fs::write(&task, b"List the files in the directory.").unwrap();
    let out = dir.path().join("run");
    let done = record(
        &peer,
        &out,
        &task,
        &["--context-window", "8192", "--token-ceiling", "100000"],
    );
    assert!(done.status.success(), "{}", text(&done).1);

    let db = dir.path().join("telemetry.db");
    let first = index(&[&db, &out], &[]);
    let (stdout, stderr) = text(&first);
    assert!(first.status.success(), "{stderr}");
    assert!(stdout.starts_with("indexed: "), "{stdout}");
    let head = std::fs::read_to_string(out.join("loop.head")).unwrap();
    assert!(stdout.contains(&format!("run={}", head.trim())), "{stdout}");

    // Again: nothing is written.
    let before = std::fs::read(&db).unwrap();
    let second = index(&[&db, &out], &[]);
    assert!(second.status.success());
    assert!(
        text(&second).0.starts_with("already indexed: "),
        "{}",
        text(&second).0
    );
    assert_eq!(std::fs::read(&db).unwrap(), before);

    // `--verify` proves the file holds exactly this run.
    let proved = index(&[&db, &out], &["--verify"]);
    assert!(proved.status.success(), "{}", text(&proved).1);
    assert!(
        text(&proved).0.starts_with("verified: "),
        "{}",
        text(&proved).0
    );

    // A file that holds this run is not the file of another folder.
    let peer2 = Peer::start(&["finish-call"]);
    let out2 = dir.path().join("run2");
    assert!(record(
        &peer2,
        &out2,
        &task,
        &["--context-window", "8192", "--tokens-unlimited"]
    )
    .status
    .success());
    let wrong = index(&[&db, &out2], &["--verify"]);
    assert_eq!(wrong.status.code(), Some(1));
    assert!(
        text(&wrong).1.contains("does not hold exactly the rows"),
        "{}",
        text(&wrong).1
    );
}

#[test]
fn a_chain_that_does_not_verify_is_not_indexed_and_the_exit_status_says_so() {
    let peer = Peer::start(&["finish-call"]);
    let dir = TempDir::new("index-command-bad");
    let task = dir.path().join("task.txt");
    std::fs::write(&task, b"Say hello.").unwrap();
    let out = dir.path().join("run");
    assert!(record(
        &peer,
        &out,
        &task,
        &["--context-window", "8192", "--tokens-unlimited"]
    )
    .status
    .success());
    let log = out.join("loop.log");
    let mut bytes = std::fs::read(&log).unwrap();
    let at = bytes.len() - 40;
    bytes[at] ^= 0x01;
    std::fs::write(&log, bytes).unwrap();

    let db = dir.path().join("telemetry.db");
    let result = index(&[&db, &out], &[]);
    assert_eq!(result.status.code(), Some(1));
    assert!(
        text(&result)
            .1
            .starts_with("om-loop index: harness.loop.log:"),
        "{}",
        text(&result).1
    );
    assert!(!db.exists(), "nothing was indexed");
}

#[test]
fn a_malformed_index_command_line_is_a_usage_error() {
    let dir = TempDir::new("index-command-usage");
    let some = dir.path().join("x");
    for args in [vec![], vec![some.as_path()]] {
        let r = index(&args, &[]);
        assert_eq!(r.status.code(), Some(2), "{args:?}");
        assert!(text(&r)
            .1
            .contains("usage: om-loop index [--verify] DB RUNDIR..."));
    }
    let r = Command::new(recorder_path())
        .args(["index", "--nonsense", "a", "b"])
        .output()
        .unwrap();
    assert_eq!(r.status.code(), Some(2));
    assert!(text(&r).1.contains("unknown option --nonsense"));
}
