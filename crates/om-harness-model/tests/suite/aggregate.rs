//! Automatic aggregation (packet AGG-1, ONE_MIND.md §8.4.72): a run and a
//! dispatch compile their own report at close, beside the record and never
//! inside it, with no person asking; a dispatch's slices are not compiled
//! one by one. The replies are the protocol peer's (not a model); the runs,
//! the dispatch and `om-report` are the real programs.
//!
//! Provenance: written in this repository (packet AGG-1, 2026-12-25).

use super::common::om_loop_unlimited as om_loop;
use super::common::*;
use super::report::{coordinated, read_json};
use std::path::Path;
use std::process::Command;

fn holds(record: &Path, report: &Path) {
    let o = Command::new(report_path_beside(&recorder_path()))
        .arg("check")
        .arg(record)
        .arg("--out")
        .arg(report)
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
}

#[test]
fn a_closed_run_compiles_its_own_report_beside_its_record() {
    let dir = TempDir::new("agg-run");
    let task = dir.path().join("task.txt");
    std::fs::write(&task, "finish at once").unwrap();
    let out = dir.path().join("run");
    let peer = Peer::start(&["finish-call"]);
    let done = om_loop(&peer, &out, &task, &["--tap"]);
    let err = String::from_utf8_lossy(&done.stderr);
    assert!(done.status.success(), "{err}");
    let report = dir.path().join("run.report");
    assert!(
        err.contains(&format!("report: {} sums=", report.display())),
        "{err}"
    );
    let log = read_json(&report.join("agents/loop.json"));
    assert!(log["record"].is_object(), "{log}");
    // Nothing went into the record's own folder.
    assert!(!out.join("agents").exists() && !out.join("SHA256SUMS").exists());
    holds(&out, &report);

    // A second run into a folder whose report is already there: the run
    // stands, its report is refused by name, exit 4.
    let again = dir.path().join("again");
    std::fs::create_dir(dir.path().join("again.report")).unwrap();
    std::fs::write(dir.path().join("again.report/x"), "x").unwrap();
    let peer = Peer::start(&["finish-call"]);
    let done = om_loop(&peer, &again, &task, &[]);
    let err = String::from_utf8_lossy(&done.stderr);
    assert_eq!(done.status.code(), Some(4), "{err}");
    assert!(err.contains("automatic aggregation"), "{err}");
    assert!(again.join("run.txt").is_file());
}

#[test]
fn a_dispatch_is_compiled_once_whole_and_its_slices_are_not() {
    let dir = TempDir::new("agg-dispatch");
    let task = coordinated(dir.path(), &[]);
    let report = dir.path().join("task.report");
    assert!(report.join("task.json").is_file());
    for name in ["packet-a", "packet-b"] {
        assert!(report.join(format!("agents/{name}.json")).is_file());
        let slice = task.join("slices").join(name);
        assert!(!slice.join("run.report").exists(), "{name}");
    }
    holds(&task, &report);
}

/// What `om-report` says is taken for a compiled report only when it is a
/// digest. The program here is a stand-in beside a copy of `om-loop`.
#[test]
fn a_report_program_that_says_no_digest_has_compiled_nothing() {
    let dir = TempDir::new("agg-stand-in");
    let beside = dir.path().join("om-loop");
    std::fs::copy(recorder_path(), &beside).unwrap();
    let said = "#!/bin/sh\necho compiled: abc\n";
    std::fs::write(dir.path().join("om-report"), said).unwrap();
    Command::new("chmod")
        .arg("700")
        .arg(dir.path().join("om-report"))
        .status()
        .unwrap();
    let peer = Peer::start(&["finish-call"]);
    let done = Command::new(&beside)
        .args(["--endpoint", &peer.base(), "--model", "peer-model", "--out"])
        .arg(dir.path().join("run"))
        .args(["--context-window", "8192", "--tokens-unlimited"])
        .arg(task_file(&dir))
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&done.stderr);
    assert_eq!(done.status.code(), Some(4), "{err}");
    assert!(err.contains("not the digest"), "{err}");
}
