//! What a run through the command holds to about the options it was given,
//! what `run.txt` says of them, and the replay check at its end.
//!
//! Provenance: written in this repository (2026-12-30).

use super::acp_edge::{acp_refuses, Editor};
use super::common::*;
use serde_json::{json, Value};
use std::path::Path;

fn started(peer: &Peer, dir: &TempDir, out: &Path, extra: &[&str]) -> std::process::Output {
    let mut options = vec!["--context-window", "8192", "--tokens-unlimited"];
    options.extend_from_slice(extra);
    record(peer, out, &task_file(dir), &options)
}

fn shell_call(script: &str) -> String {
    format!("call\tc1\tshell\t{}", json!({ "script": script }))
}

/// Each option about the shell is refused beside `--no-builtin-tools`, one at
/// a time.
#[test]
fn each_shell_option_alone_is_refused_with_no_shell_offered() {
    let dir = TempDir::new("guard-shell-options");
    let peer = Peer::start(&[]);
    for given in [["--shell-read", "/usr"], ["--shell-write", "/usr"]] {
        let result = started(
            &peer,
            &dir,
            &dir.path().join("run"),
            &[
                "--no-builtin-tools",
                "--text-yields",
                "--turns",
                "/dev/null",
                given[0],
                given[1],
            ],
        );
        let said = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success(), "{given:?}: {said}");
        assert!(
            said.contains("the options are about the shell"),
            "{given:?}: {said}"
        );
    }
}

/// A path the jail refuses does not stop a run that has no shell to jail.
#[test]
fn a_run_with_no_executor_builds_no_jail() {
    let dir = TempDir::new("guard-no-jail");
    let peer = Peer::start(&["finish-call"]);
    let out = dir.path().join("run");
    ok(&started(
        &peer,
        &dir,
        &out,
        &["--no-executor", "--shell-read", "/dev"],
    ));
}

#[test]
fn run_txt_says_what_holds_the_commands_in_the_work_folder() {
    let dir = TempDir::new("guard-work-line");
    let work = dir.path().join("work");
    std::fs::create_dir(&work).unwrap();
    let cases: [(&[&str], &str, &str); 3] = [
        (&[], "and the jail lets them write", "work-control-files: "),
        (
            &["--unjailed-shell"],
            "there is no jail (--unjailed-shell)",
            "work-control-files: none (no jail: the commands can change",
        ),
        (
            &["--no-executor"],
            "the run has no shell tool",
            "work-control-files: none (the run has no shell tool)\n",
        ),
    ];
    for (n, (options, line, control)) in cases.into_iter().enumerate() {
        let peer = Peer::start(&["finish-call"]);
        let out = dir.path().join(format!("run-{n}"));
        let mut given = vec!["--work-dir", work.to_str().unwrap()];
        given.extend_from_slice(options);
        ok(&started(&peer, &dir, &out, &given));
        let said = run_txt(&out);
        assert!(said.contains(line), "{options:?}: {said}");
        assert!(said.contains(control), "{options:?}: {said}");
    }
    // A run folder inside the work folder is refused.
    let inside = ["--work-dir", work.to_str().unwrap()];
    let out = work.join("run");
    let o = started(&Peer::start(&[]), &dir, &out, &inside);
    let why = refused(&o, 1);
    assert!(why.contains("is inside it or holds it"), "{why}");
}

/// The credential line names the shell as a reader only in a run that has
/// one, and `run.txt` states the run's lane.
#[test]
fn a_run_with_no_shell_does_not_name_it_as_a_reader_of_the_key() {
    let dir = TempDir::new("guard-reach");
    for (n, shell) in [false, true].into_iter().enumerate() {
        let peer = Peer::start(&["finish-call"]);
        let out = dir.path().join(format!("run-{n}"));
        std::env::set_var("OM_TEST_GUARD_KEY", "secret");
        let mut given = vec!["--api-key-env", "OM_TEST_GUARD_KEY", "--unjailed-shell"];
        if !shell {
            given.push("--no-executor");
        }
        ok(&started(&peer, &dir, &out, &given));
        let said = run_txt(&out);
        let reach = said.lines().find(|l| l.starts_with("credential-reach:"));
        // A system that cannot close a process to its user names no reader.
        if !reach.unwrap().contains("not hidden") {
            assert_eq!(
                said.contains("the shell (--unjailed-shell)"),
                shell,
                "{said}"
            );
        }
        assert!(
            said.contains("lane: class=0 agent=none workflow="),
            "{said}"
        );
    }
}

/// A run whose store no longer holds what its log names ends in an error.
#[test]
fn a_failed_replay_check_ends_the_run_in_an_error() {
    let dir = TempDir::new("guard-replay");
    let out = dir.path().join("run");
    let script = format!("rm -r '{}'/store/*", out.display());
    let peer = Peer::start(&[&shell_call(&script), "finish-call"]);
    let result = started(&peer, &dir, &out, &["--unjailed-shell"]);
    let said = String::from_utf8_lossy(&result.stderr);
    assert!(!result.status.success(), "{said}");
    assert!(said.contains("the replay check failed"), "{said}");
}

#[test]
fn a_session_opens_in_the_mode_the_command_line_names() {
    let dir = TempDir::new("guard-mode");
    let project = dir.path().join("project");
    std::fs::create_dir(&project).unwrap();
    let peer = Peer::start(&[]);
    let mut editor = Editor::start(&peer, &dir.path().join("sessions"), &["--mode", "ask"]);
    editor.send(json!({"jsonrpc":"2.0","id":0,"method":"initialize",
        "params":{"protocolVersion":1}}));
    editor.until(0, None);
    editor.send(json!({"jsonrpc":"2.0","id":1,"method":"session/new",
        "params":{"cwd": project, "mcpServers": []}}));
    let (new, _): (Value, _) = editor.until(1, None);
    assert_eq!(new["result"]["modes"]["currentModeId"], "ask", "{new}");
    editor.close();

    let said = acp_refuses(&peer, &dir.path().join("other"), &["--mode", "always"]);
    assert!(said.contains("--mode needs auto or ask"), "{said}");
}
