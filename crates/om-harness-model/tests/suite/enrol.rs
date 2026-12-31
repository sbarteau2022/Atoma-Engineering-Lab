//! `om-loop mind enrol` (packet DIST-4) on a real run: session s010 of corpus
//! c3 (`evidence/harness/enrol/c3-s010`: its plan, chain, store and acceptance
//! record, copied unchanged). Nothing here asks a model.
//!
//! Provenance: written in this repository (2026-12-22, packet DIST). No source
//! file is carried.

use super::common::TempDir;
use om_harness::sha256;
use om_harness_model::enrol::{enrol, status_speaks, Kind};
use om_harness_model::shell;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn evidence(rest: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../evidence")
        .join(rest)
}

/// A copy of the run, so a test may damage it.
fn run_copy(tag: &str) -> (TempDir, Vec<u8>) {
    let from = evidence("harness/enrol/c3-s010");
    let to = TempDir::new(tag);
    for f in ["plan.bin", "loop.log", "loop.head"] {
        fs::copy(from.join(f), to.path().join(f)).unwrap();
    }
    fs::create_dir(to.path().join("store")).unwrap();
    for f in fs::read_dir(from.join("store")).unwrap() {
        let f = f.unwrap();
        fs::copy(f.path(), to.path().join("store").join(f.file_name())).unwrap();
    }
    (to, fs::read(from.join("verify.txt")).unwrap())
}

#[test]
fn a_verified_run_gives_its_result_and_its_answered_failures() {
    let (dir, record) = run_copy("enrol-real");
    let e = enrol(dir.path(), Some(&record)).unwrap();
    let count = |k: Kind| e.atoms.iter().filter(|a| a.kind == k).count();
    assert_eq!(count(Kind::VerifiedResult), 1);
    assert_eq!(count(Kind::FailureWithReason), 2);
    // Every check of this run was piped into `tail`, so none of its passes is
    // read as one, and there is no invariant.
    assert_eq!(count(Kind::Invariant), 0);
    let failed = e
        .atoms
        .iter()
        .map(|a| String::from_utf8_lossy(&a.payload).into_owned())
        .find(|p| p.contains("test result: FAILED"))
        .unwrap();
    assert!(failed.contains("field check 25\ncargo test -p om-discover\n"));
    assert!(failed.contains("\nfield did "));
    // The receipt counts what it names, and names what was minted.
    let receipt = String::from_utf8(e.receipt.clone()).unwrap();
    for a in &e.atoms {
        assert!(receipt.contains(&format!("{} {}", sha256(&a.payload), a.payload.len())));
    }
    assert!(receipt.ends_with(&format!("minted {}\n", e.atoms.len())));
    assert_eq!(enrol(dir.path(), Some(&record)).unwrap(), e);
}

#[test]
fn a_run_nothing_verified_gives_nothing() {
    let (dir, record) = run_copy("enrol-unverified");
    let none = enrol(dir.path(), None).unwrap_err();
    assert!(none.contains("no verifier passed this run"), "{none}");
    let mut failed = record.clone();
    failed.extend_from_slice(b"FAIL cargo doc\n");
    let why = enrol(dir.path(), Some(&failed)).unwrap_err();
    assert!(why.contains("holds a failure"), "{why}");
    let why = enrol(dir.path(), Some(b"looks good\n")).unwrap_err();
    assert!(why.contains("no `PASS <command>` line"), "{why}");
    // A real run that ran out of time.
    let why = enrol(
        &evidence("review/relay-live/records/beam-T2/run"),
        Some(&record),
    )
    .unwrap_err();
    assert!(why.contains("did not end in an accepted finish"), "{why}");
}

#[test]
fn a_damaged_run_is_refused() {
    let (dir, record) = run_copy("enrol-damaged");
    let log = dir.path().join("loop.log");
    let good = fs::read(&log).unwrap();
    let mut bad = good.clone();
    let mid = bad.len() / 2;
    bad[mid] ^= 1;
    fs::write(&log, bad).unwrap();
    assert!(enrol(dir.path(), Some(&record)).is_err());
    fs::write(&log, good).unwrap();
    // One stored output gone: the chain still verifies, the replay does not.
    // (A stored request that holds the same words is longer, and replay can
    // write it again; an output it cannot.)
    let any = fs::read_dir(dir.path().join("store"))
        .unwrap()
        .map(|f| fs::read(f.as_ref().unwrap().path()).map(|b| (b, f.unwrap().path())))
        .map(Result::unwrap)
        .filter(|(b, _)| b.windows(19).any(|w| w == b"test result: FAILED"))
        .min_by_key(|(b, _)| b.len())
        .unwrap()
        .1;
    fs::remove_file(any).unwrap();
    assert!(enrol(dir.path(), Some(&record)).is_err());
}

#[test]
fn a_masked_status_is_never_read_as_a_pass() {
    for pipefail in [false, true] {
        assert!(status_speaks("cd /repo && cargo test -p om-ir", pipefail));
        assert!(status_speaks("cargo clippy -p om-ir 2>&1", pipefail));
    }
    let piped = "cd /repo && cargo test 2>&1 | grep result | tail -3";
    assert!(!status_speaks(piped, false));
    assert!(status_speaks(piped, true));
    for masked in [
        "cargo test | tail -3; echo done",
        "cargo test | tail -3 || true",
        "! cargo test",
        "cargo test; echo done",
        "cargo test || true",
        "cargo test\necho done",
        "cargo test &",
        "echo $(cargo test)",
    ] {
        assert!(!status_speaks(masked, false), "{masked}");
        assert!(!status_speaks(masked, true), "{masked}");
    }
}

#[test]
fn the_command_writes_the_atoms_and_refuses_an_old_directory() {
    let (dir, _) = run_copy("enrol-command");
    let out = dir.path().join("atoms");
    let ask = || {
        Command::new(super::common::recorder_path())
            .args(["mind", "enrol", "--run-dir"])
            .arg(dir.path())
            .arg("--accept")
            .arg(evidence("harness/enrol/c3-s010/verify.txt"))
            .arg("--out")
            .arg(&out)
            .output()
            .unwrap()
    };
    let first = ask();
    assert!(first.status.success(), "{first:?}");
    let receipt = fs::read(out.join("receipt.txt")).unwrap();
    let said = String::from_utf8(first.stdout).unwrap();
    assert!(said.ends_with(&format!("receipt {}\n", sha256(&receipt))));
    assert_eq!(fs::read_dir(&out).unwrap().count(), 4);
    assert!(out.join("000-verified-result.atom").is_file());
    assert!(!ask().status.success());

    // Second review, finding HV2-12: the atoms are a run's own content, and
    // their folder is this account's own that no other account can enter.
    // It was made at the umask before.
    use std::os::unix::fs::PermissionsExt;
    let mode = |d: &Path| fs::metadata(d).unwrap().permissions().mode() & 0o7777;
    assert_eq!(mode(&out), 0o700, "{}", out.display());
    if !super::common::umask_leaves_a_new_folder_open(dir.path()) {
        super::common::say_the_umask_hides(
            "that `om-loop mind enrol` closes the folder of the atoms it makes",
        );
    }
    // The rule of before stands, and a refusal changes nothing: a directory
    // that already stands is refused though it is empty, with its mode as
    // it was; a link at the name is refused and not followed.
    let ask_into = |out: &Path| {
        let o = Command::new(super::common::recorder_path())
            .args(["mind", "enrol", "--run-dir"])
            .arg(dir.path())
            .arg("--accept")
            .arg(evidence("harness/enrol/c3-s010/verify.txt"))
            .arg("--out")
            .arg(out)
            .output()
            .unwrap();
        assert_eq!(o.status.code(), Some(1), "{o:?}");
        String::from_utf8_lossy(&o.stderr).into_owned()
    };
    let empty = dir.path().join("empty");
    fs::create_dir(&empty).unwrap();
    fs::set_permissions(&empty, fs::Permissions::from_mode(0o755)).unwrap();
    let link = dir.path().join("link");
    std::os::unix::fs::symlink(&empty, &link).unwrap();
    for name in [&empty, &link] {
        let why = ask_into(name);
        assert!(
            why.contains("--out must be a new directory: something already stands at that name"),
            "{why}"
        );
        assert_eq!(mode(&empty), 0o755);
        assert_eq!(fs::read_dir(&empty).unwrap().count(), 0);
    }
}

/// The shell the plan declares, asked what it does: the status a check has
/// after it was piped, and the sessions recorded before it.
#[test]
fn the_shell_tool_reports_a_failure_through_a_pipe() {
    shell::check().unwrap();
    let run = |script: &str| {
        Command::new(shell::PROGRAM)
            .args(shell::FIXED_ARGS)
            .arg(script)
            .env_clear()
            .output()
            .unwrap()
            .status
            .code()
    };
    assert_eq!(run("(echo no; exit 101) | tail -1"), Some(101));
    assert_eq!(run("(echo yes; exit 0) | tail -1"), Some(0));
    assert_eq!(run("exit 101 | tail -1; echo done"), Some(0));
}

/// What counts as work between two calls of a check, and what the receipt
/// says was left out. The `cargo` is a script of the run's own that passes
/// once `ok` stands.
#[test]
fn a_check_is_an_invariant_or_an_answer_only_with_work_between() {
    use super::common::*;
    let dir = TempDir::new("enrol-between");
    let cargo = "printf '#!/bin/sh\\ntest -f ok || { echo \"test result: FAILED\"; exit 1; }\\n' > cargo; chmod +x cargo";
    // `x` is piped: its status is the check's only under the shell's
    // `pipefail`. The last script holds `y`'s words only as part of others.
    let (x, y) = ("./cargo test -p x | cat", "cd . && ./cargo test -p y");
    let last = "./cargo test -p yz";
    let scripts = [
        cargo,
        x,
        x,
        "touch ok",
        x,
        "touch more",
        x,
        y,
        x,
        y,
        "touch z",
        last,
    ];
    let mut lines: Vec<String> = (scripts.iter().enumerate())
        .map(|(i, script)| super::report::shell(&format!("c{i}"), script))
        .collect();
    lines.push("finish-call".to_string());
    let fixtures: Vec<&str> = lines.iter().map(String::as_str).collect();
    let peer = Peer::start(&fixtures);
    let out = dir.path().join("run");
    ok_stdout(&om_loop_unlimited(&peer, &out, &task_file(&dir), &[]));
    let record = b"PASS cargo test -p x\nPASS cargo test -p y\n";
    let e = enrol(&out, Some(record)).unwrap();
    let receipt = String::from_utf8(e.receipt).unwrap();
    // `x` passed with work between: an invariant. `y` passed twice with only
    // a check between: not one. The first of `x`'s two failures is left out.
    for line in [
        "scripts_passed_once_or_with_nothing_between 1 failures_followed_by_a_failure 1 failures_without_an_answer 0",
        "invariant 1",
        "failure-with-reason 1",
    ] {
        assert!(receipt.contains(line), "{line:?} not in {receipt}");
    }
}
