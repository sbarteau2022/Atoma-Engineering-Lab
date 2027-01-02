//! The `om-report` command and what a folder must be for it.
//!
//! Provenance: written in this repository (2027-01-02, crate audit).

#[path = "../../om-task/tests/common/mod.rs"]
mod common;

use common::{run, Temp};
use om_report::{check, compile, read};
use std::path::Path;
use std::process::Command;

fn said(args: &[&str], at: &Path) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_om-report"))
        .args(args)
        .current_dir(at)
        .output()
        .unwrap();
    let words = [out.stdout, out.stderr].concat();
    (
        out.status.code().unwrap(),
        String::from_utf8_lossy(&words).into_owned(),
    )
}

#[test]
fn the_command_takes_its_verbs_and_options() {
    let t = Temp::new("cli");
    run(&t.0.join("run"), &[0, 1, 2, 3]);
    std::fs::write(t.0.join("list"), "om-prices v1\n").unwrap();
    let (code, words) = said(
        &["compile", "run", "--out", "run.report", "--prices", "list"],
        &t.0,
    );
    assert!(code == 0 && words.starts_with("compiled: "), "{words}");
    let (code, words) = said(&["check", "run", "--out", "run.report"], &t.0);
    assert!(code == 0 && words.starts_with("holds: "), "{words}");
    let (code, words) = said(&["index", "."], &t.0);
    assert!(
        code == 0 && words.starts_with("reports: 1\n"),
        "{code} {words}"
    );
    let (code, words) = said(&["times", "run"], &t.0);
    assert!(code == 1 && words.contains("no times.log"), "{words}");
    // A server record is an option of both, a price list of `compile` alone.
    let (code, words) = said(&["check", "run", "--out", "o", "--record", "none"], &t.0);
    assert_eq!(code, 1, "{words}");
    for (args, why) in [
        (
            &["check", "run", "--out", "o", "--prices", "list"][..],
            "no option --prices",
        ),
        (
            &["compile", "run", "--out", "o", "--bogus"][..],
            "no option --bogus",
        ),
        (&["judge", "run", "--out", "o"][..], "no command judge"),
        (&["compile", "run", "run", "--out", "o"][..], "given twice"),
    ] {
        let (code, words) = said(args, &t.0);
        assert!(code == 2 && words.contains(why), "{args:?}: {words}");
    }
}

#[test]
fn a_folder_that_is_not_a_finished_run_is_named() {
    let t = Temp::new("unfinished");
    for (part, why) in [
        ("coord", "dispatch has not ended"),
        ("slices", "dispatch has not ended"),
        ("plan.bin", "it has no head"),
    ] {
        let d = t.0.join(part.replace('.', "-"));
        std::fs::create_dir_all(d.join(part)).unwrap();
        let e = read(&d, &[]).map(|_| ()).unwrap_err();
        assert!(e.contains(why), "{part}: {e}");
    }
}

#[test]
fn a_report_stands_outside_its_record_and_holds_only_its_own_files() {
    let t = Temp::new("outside");
    let record = t.0.join("run");
    run(&record, &[0, 1, 2, 3]);
    let e = compile(&record, &[], &record.join("report")).unwrap_err();
    assert!(e.contains("not written into the record"), "{e}");
    assert!(!record.join("report").exists());
    let out = t.0.join("run.report");
    compile(&record, &[], &out).unwrap();
    for (extra, folder) in [
        ("more.txt", false),
        ("more", true),
        ("agents/more.json", false),
    ] {
        let at = out.join(extra);
        if folder {
            std::fs::create_dir(&at).unwrap();
        } else {
            std::fs::write(&at, "").unwrap();
        }
        let e = check(&record, &[], &out).unwrap_err();
        assert!(e.contains("a file it did not write"), "{extra}: {e}");
        if folder {
            std::fs::remove_dir(&at).unwrap();
        } else {
            std::fs::remove_file(&at).unwrap();
        }
    }
    let listed = om_report::index::index(&t.0).unwrap();
    let head = std::fs::read_to_string(record.join("loop.head")).unwrap();
    assert!(
        listed.contains(&format!("head={} ", head.trim())),
        "{listed}"
    );
}

/// The index says what a report's decisions are, whether or not it holds.
#[test]
fn a_governed_report_is_listed_with_its_decisions() {
    let t = Temp::new("governed-line");
    let (record, out) = (t.0.join("run"), t.0.join("run.report"));
    run(&record, &[0, 1, 2, 3]);
    compile(&record, &[], &out).unwrap();
    let task = out.join("task.json");
    let text = std::fs::read_to_string(&task).unwrap();
    let decisions = r#""decisions":{"record":"r","prereg":"P-1","reviews":[1,2],
        "integrated":true,"rollbacks":[{"finished":false}]},"was":"#;
    let forged = text.replacen("\"decisions\":", &decisions.replace('\n', ""), 1);
    assert_ne!(forged, text);
    std::fs::write(&task, forged).unwrap();
    let listed = om_report::index::index(&t.0).unwrap();
    let said = "governed P-1 reviews=2 integrated=yes rolled_back=started";
    assert!(listed.contains(said), "{listed}");
}

/// BOARD-1: one page of its own, of a run with and without its words and of a
/// server's log, never over a file and never into the record.
#[test]
fn the_board_is_a_page_of_its_own() {
    let t = Temp::new("cli-board");
    run(&t.0.join("run"), &[0, 1, 2, 3]);
    let page = |name: &str| std::fs::read_to_string(t.0.join(name)).unwrap();
    for (args, code, word) in [
        (&["board", "run", "--out", "a.html"][..], 0, "board: "),
        (&["board", "run", "--text", "--out", "b.html"], 0, "board: "),
        (
            &["board", "run", "--out", "a.html"],
            1,
            "cannot write the board",
        ),
        (
            &["board", "run", "--out", "run/a.html"],
            1,
            "not written into the record",
        ),
        (&["board", "none", "--out", "c.html"], 1, "cannot be found"),
        (&["board", "run"], 2, "--out is needed"),
        (
            &["board", "run", "--out", "c.html", "--prices", "x"],
            2,
            "no --prices",
        ),
    ] {
        let (got, words) = said(args, &t.0);
        assert!(
            got == code && words.contains(word),
            "{args:?}: {got} {words}"
        );
    }
    assert!(page("a.html").contains(r#""text":false"#));
    assert!(page("b.html").contains(r#""text":true"#));
    // Nothing in the data can end the element it stands in.
    for name in ["a.html", "b.html"] {
        let text = page(name);
        let data = text.split(r#"id="data">"#).nth(1).unwrap();
        let data = &data[..data.find("</script>").unwrap()];
        assert!(!data.contains('<') && data.ends_with('}'), "{name}");
    }

    let server = t.0.join("server");
    std::fs::create_dir(&server).unwrap();
    let mut log =
        om_times::Writer::create(&server, om_times::Side::Server, om_harness::sha256(b"x"))
            .unwrap();
    log.append(&om_times::What::Admitted { ticket: 7 }).unwrap();
    log.close().unwrap();
    let (code, words) = said(&["board", "server", "--out", "s.html"], &t.0);
    assert_eq!(code, 0, "{words}");
    assert!(page("s.html").contains(r#""agents":[]"#));
    let (code, words) = said(&["board", "server", "--text", "--out", "u.html"], &t.0);
    assert!(code == 1 && words.contains("holds no text"), "{words}");
    // Night review 2027-01-02: nor does it take a record of its callers.
    let (code, words) = said(
        &["board", "server", "--record", "run", "--out", "v.html"],
        &t.0,
    );
    assert!(code == 1 && words.contains("takes no --record"), "{words}");
    assert!(!t.0.join("v.html").exists());
}

/// Night review 2027-01-02: words of the run that would end the data's
/// element stand escaped in it, and are still the run's words.
#[test]
fn the_words_of_a_run_cannot_end_the_boards_data() {
    let t = Temp::new("cli-board-escape");
    run(&t.0.join("run"), &[0, 1, 2, 3]);
    let note = "fault: </script><script>alert(1)</script>";
    std::fs::write(t.0.join("run/run.txt"), format!("{note}\n")).unwrap();
    let (code, words) = said(&["board", "run", "--text", "--out", "w.html"], &t.0);
    assert_eq!(code, 0, "{words}");
    let text = std::fs::read_to_string(t.0.join("w.html")).unwrap();
    let data = text.split(r#"id="data">"#).nth(1).unwrap();
    let data = &data[..data.find("</script>").unwrap()];
    assert!(data.ends_with('}') && !data.contains('<'), "{data}");
    let escaped = r#"\u003c/script>\u003cscript>alert(1)\u003c/script>"#;
    assert!(data.contains(escaped), "{data}");
}
