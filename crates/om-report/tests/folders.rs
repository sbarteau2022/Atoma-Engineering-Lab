//! What `compile`, `check`, `index` and `times` do with the folders and files
//! they are given.
//!
//! Provenance: written in this repository (2027-01-02, crate audit).

#[path = "../../om-task/tests/common/mod.rs"]
mod common;

use common::{pipe, run, soon, Temp};
use om_report::index::index;
use om_report::{check, compile, read_prices};
use om_times::{Held, Side, Stages, What, Writer};
use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::Command;

/// A folder holding one run and its report.
fn reported(tag: &str) -> (Temp, PathBuf, PathBuf) {
    let t = Temp::new(tag);
    let (record, report) = (t.0.join("run"), t.0.join("run.report"));
    run(&record, &[0, 1, 2, 3]);
    compile(&record, &[], &report).unwrap();
    (t, record, report)
}

fn line(root: &Path, name: &str) -> String {
    let listed = index(root).unwrap();
    let of = |l: &&str| l.split('\t').next() == Some(name);
    let line = listed.lines().find(of);
    line.unwrap_or_else(|| panic!("{name}: {listed}"))
        .to_string()
}

fn edit(file: &Path, from: &str, to: &str) {
    let text = std::fs::read_to_string(file).unwrap();
    assert!(text.contains(from), "{from}: {text}");
    std::fs::write(file, text.replacen(from, to, 1)).unwrap();
}

/// RPT-1: an absent `decisions` is an object too.
#[test]
fn a_run_with_no_governed_record_is_listed_as_ungoverned() {
    let (t, ..) = reported("ungoverned");
    let line = line(&t.0, "run.report");
    assert!(line.ends_with("merge=- ungoverned"), "{line}");
}

/// A report of the earlier form is named as that, not as changed.
#[test]
fn a_report_of_an_earlier_form_is_named_and_not_called_broken() {
    let (t, record, report) = reported("earlier");
    let task = report.join("task.json");
    edit(&task, "om-report task v2", "om-report task v1");
    assert_eq!(check(&record, &[], &report).unwrap_err(), om_task::EARLIER);
    let line = line(&t.0, "run.report");
    let named = format!("\tearlier-form ({})\t", om_task::EARLIER);
    assert!(line.contains(&named), "{line}");
}

/// RPT-2: a link to equal bytes is not the report's file.
#[test]
fn a_file_of_a_report_replaced_by_a_link_to_the_same_bytes_is_refused() {
    let (t, record, report) = reported("linked");
    let (at, aside) = (report.join("task.json"), t.0.join("aside"));
    std::fs::rename(&at, &aside).unwrap();
    symlink(&aside, &at).unwrap();
    let why = check(&record, &[], &report).unwrap_err();
    assert!(why.contains("not a regular file"), "{why}");
}

/// RPT-2: nothing waits on a pipe.
#[test]
fn a_pipe_where_a_file_belongs_is_refused_and_not_waited_on() {
    for name in ["task.json", "index.html", "agents/loop.json", "prices.txt"] {
        let (t, record, report) = reported("pipes");
        let _ = std::fs::remove_file(report.join(name));
        pipe(&report.join(name));
        let (r, p) = (record.clone(), report.clone());
        let why = soon(move || check(&r, &[], &p)).unwrap_err();
        assert!(why.contains("not a regular file"), "{name}: {why}");
        let root = t.0.clone();
        let listed = soon(move || line(&root, "run.report"));
        assert!(listed.contains("does-not-hold"), "{name}: {listed}");
    }
    let t = Temp::new("price-pipe");
    let list = t.0.join("list");
    pipe(&list);
    let why = soon(move || read_prices(&list)).unwrap_err();
    assert!(why.contains("not a regular file"), "{why}");
}

/// A link the user names as the price list is followed: it is their argument.
#[test]
fn a_price_list_named_by_a_link_is_read() {
    let t = Temp::new("price-link");
    std::fs::write(t.0.join("list"), "om-prices v1\n").unwrap();
    symlink(t.0.join("list"), t.0.join("link")).unwrap();
    assert!(read_prices(&t.0.join("link")).is_ok());
}

/// RPT-3: a text of a report cannot make a line of the table.
#[test]
fn an_edited_report_cannot_add_a_line_to_the_index() {
    let (t, _, report) = reported("injected");
    let forged = "\"head\":\"x\\nother.report\\tholds sums=deadbeef\",\"was\":";
    edit(&report.join("task.json"), "\"head\":", forged);
    let listed = index(&t.0).unwrap();
    assert_eq!(listed.lines().count(), 2, "{listed}");
    assert_eq!(listed.matches('\t').count(), 2, "{listed}");
}

/// RPT-4: a run that was not made to be sealed has no report compiled with a
/// server record, whatever the report says of itself.
#[test]
fn an_edit_does_not_turn_a_broken_report_into_one_that_needs_records() {
    let (t, _, report) = reported("claimed");
    edit(
        &report.join("agents/loop.json"),
        "\"seal_body\":",
        "\"seal_body\":\"00\",\"was\":",
    );
    let line = line(&t.0, "run.report");
    assert!(line.contains("\tdoes-not-hold ("), "{line}");
}

/// RPT-5.
#[test]
fn a_name_that_is_not_utf8_is_a_folder_like_any_other() {
    let t = Temp::new("bytes");
    let record = t.0.join(OsStr::from_bytes(b"run\xff"));
    run(&record, &[0, 1, 2, 3]);
    let said = Command::new(env!("CARGO_BIN_EXE_om-report"))
        .arg("compile")
        .arg(&record)
        .arg("--out")
        .arg(t.0.join("out"))
        .output()
        .unwrap();
    assert_eq!(said.status.code(), Some(0), "{said:?}");
}

/// RPT-6: a write that fails leaves nothing, and the next compile is not refused.
#[test]
fn a_compile_that_cannot_write_takes_away_what_it_wrote() {
    let t = Temp::new("full");
    let (record, out) = (t.0.join("run"), t.0.join("out"));
    run(&record, &[0, 1, 2, 3]);
    // No file may pass 10 kB, which the page does; the signal is ignored so
    // that the write answers with an error.
    let said = Command::new("sh")
        .arg("-c")
        .arg("trap '' XFSZ; ulimit -f 20; exec \"$0\" compile \"$1\" --out \"$2\"")
        .arg(env!("CARGO_BIN_EXE_om-report"))
        .args([&record, &out])
        .output()
        .unwrap();
    assert_eq!(said.status.code(), Some(1), "{said:?}");
    let left: Vec<_> = std::fs::read_dir(&out).unwrap().collect();
    assert!(left.is_empty(), "{left:?}");
    compile(&record, &[], &out).unwrap();
    check(&record, &[], &out).unwrap();
}

/// RPT-8: every name of a report is listed.
#[test]
fn a_report_that_is_a_link_or_a_file_is_listed() {
    let (t, ..) = reported("listed");
    std::fs::write(t.0.join("a.report"), "").unwrap();
    symlink(t.0.join("run.report"), t.0.join("b.report")).unwrap();
    for name in ["a.report", "b.report"] {
        let line = line(&t.0, name);
        assert!(line.contains("\tdoes-not-hold (") && line.contains("not a folder"));
    }
}

/// A server's times log of one step, the memory frame of the plan before the
/// step when `early`.
fn server_log(dir: &Path, wait: u64, early: bool) {
    let mut w = Writer::create(dir, Side::Server, om_harness::sha256(b"run")).unwrap();
    let step = |plan| What::Step {
        plan,
        status: 0,
        engine: None,
        tokens: Vec::new(),
    };
    let stages = What::Stages {
        plan: 2,
        stages: Stages {
            planned: 1,
            submit: 1,
            wait,
            record: 1,
            apply: u64::MAX / 2,
            journal: u64::MAX / 2,
        },
    };
    let held = What::Memory(Held {
        active: Some(1),
        cache: None,
        peak: Some(1),
        pages_used: 1,
        pages: 2,
        states_used: 1,
        states: 2,
    });
    let mut said = vec![step(1), stages, held, step(2)];
    if !early {
        said.swap(2, 3);
    }
    for what in &said {
        w.append(what).unwrap();
    }
    w.close().unwrap();
}

/// RPT-7: readings a server never gives are refused, and an odd order of
/// frames is read without a panic.
#[test]
fn a_times_log_of_impossible_readings_is_refused() {
    for early in [true, false] {
        let t = Temp::new("ledger");
        server_log(&t.0, u64::MAX / 2, early);
        let why = om_report::ledger::table(&t.0).unwrap_err();
        assert!(why.contains("beyond any step"), "{why}");
    }
}

/// A server run that closed (it has its manifest) and a log that lost its end.
#[test]
fn the_times_log_of_a_closed_server_run_must_be_closed() {
    let t = Temp::new("torn");
    server_log(&t.0, 1, false);
    let log = t.0.join("times.log");
    let bytes = std::fs::read(&log).unwrap();
    std::fs::write(&log, &bytes[..bytes.len() - 1]).unwrap();
    std::fs::write(t.0.join("manifest.bin"), "").unwrap();
    let why = om_report::ledger::table(&t.0).unwrap_err();
    assert!(why.contains("its times.log did not"), "{why}");
}
