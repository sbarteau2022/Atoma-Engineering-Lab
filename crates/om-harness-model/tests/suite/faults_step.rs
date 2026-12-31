//! `om-loop step` and the records it reads: what it shows and what it
//! refuses.
//!
//! Provenance: written in this repository (2026-12-30), for planted faults
//! that no test noticed.

use super::common::*;
use super::report::shell;
use om_harness_model::journal::RECOVERED_OUTCOME;
use om_harness_model::steps::decode;
use std::fs;
use std::process::{Command, Output};

fn step(args: &[&str]) -> Output {
    let mut c = Command::new(recorder_path());
    c.arg("step").args(args).output().unwrap()
}

/// A notice the loop gives after a turn's receipt rides on the turn's last
/// result: here the time warning, which a fifth of 15 seconds left earns.
/// Each result of the turn is still the one shown for its call, and only the
/// one that carries the notice says so, though an earlier turn used its id.
#[test]
fn a_result_is_shown_for_its_own_call_and_says_what_was_added_to_it() {
    let dir = TempDir::new("step-shown");
    let script = |s: &str| serde_json::json!({ "script": s }).to_string();
    let two = format!(
        "calls\tc0\tshell\t{}\tc1\tshell\t{}",
        script("echo first"),
        script("sleep 12.6; echo second")
    );
    let early = shell("c1", "echo early");
    let peer = Peer::start(&[&early, &two, "finish-call"]);
    let out = dir.path().join("run");
    ok(&om_loop_unlimited(
        &peer,
        &out,
        &task_file(&dir),
        &["--wall-seconds", "15"],
    ));
    let added = "(with what the loop added after its receipt)";
    let said = ok_stdout(&step(&[s(&out), "2", "--out", s(&dir.path().join("t2"))]));
    let shown: Vec<&str> = said.lines().filter(|l| l.starts_with("call ")).collect();
    assert_eq!(shown.len(), 2, "{said}");
    assert!(
        !shown[0].contains(added) && !shown[0].contains("none:"),
        "{said}"
    );
    assert!(shown[1].contains(added), "{said}");
    // What stood when the turn began: the first turn's one call only.
    let before = said.lines().find(|l| l.starts_with("before: ")).unwrap();
    assert!(before.ends_with(" tool_calls=1"), "{before}");
}

#[test]
fn a_folder_is_called_recovered_only_when_it_was() {
    let dir = TempDir::new("step-recovered");
    let recovered = format!("{RECOVERED_OUTCOME}\n");
    let recovered = recovered.as_str();
    for (name, files, says) in [
        ("empty", &[][..], "has no loop.head"),
        (
            "other",
            &[("loop.partial.head", "x"), ("run.txt", "x\n")],
            "has no loop.head",
        ),
        ("record", &[("run.txt", recovered)], "has no loop.head"),
        (
            "is",
            &[("loop.partial.head", "x"), ("run.txt", recovered)],
            "was recovered",
        ),
    ] {
        let run = dir.path().join(name);
        fs::create_dir(&run).unwrap();
        for (file, text) in files {
            fs::write(run.join(file), text).unwrap();
        }
        let why = refused(&step(&[s(&run)]), 1);
        assert!(why.contains(says), "{name}: {why}");
    }
    let why = refused(&step(&["--turns"]), 2);
    assert!(why.contains("usage: om-loop step"), "{why}");
}

#[test]
fn a_changed_steps_log_is_refused_at_its_line() {
    let dir = TempDir::new("step-line");
    let peer = Peer::start(&[&shell("c1", "echo a > a"), "finish-call"]);
    let out = dir.path().join("run");
    ok(&om_loop_unlimited(
        &peer,
        &out,
        &task_file(&dir),
        &["--keep-steps"],
    ));
    let log = out.join("steps.log");
    let good = fs::read_to_string(&log).unwrap();
    let mut lines: Vec<String> = good.lines().map(str::to_string).collect();
    assert!(lines.len() > 2, "{good}");
    lines[2].push('0');
    fs::write(&log, lines.join("\n") + "\n").unwrap();
    let why = refused(&step(&[s(&out)]), 1);
    assert!(
        why.contains("steps.log line 3: its link does not hold"),
        "{why}"
    );
}

/// A listing of the files is read only with times a file can have.
#[test]
fn a_listing_with_a_time_no_file_has_is_refused() {
    let listing = |nanos: u32| {
        let mut b = b"d".to_vec();
        b.extend_from_slice(&1u32.to_le_bytes());
        b.push(b'a');
        b.extend_from_slice(&0o755u32.to_le_bytes());
        b.extend_from_slice(&7i64.to_le_bytes());
        b.extend_from_slice(&nanos.to_le_bytes());
        b
    };
    assert!(decode(&listing(999_999_999)).is_ok());
    let why = decode(&listing(1_000_000_000)).unwrap_err();
    assert!(why.contains("a time or permissions no file has"), "{why}");
}
