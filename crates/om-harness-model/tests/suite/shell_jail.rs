//! Finding F-C1 (PR-COORD-1 live run 1, 2026-12-23) through the command: the
//! `shell` tool's commands are jailed to the run's workspace by default, the
//! plan tells the model so, `--unjailed-shell` gives the shell and the plan
//! text of before, and the jail's flags are checked before anything runs.
//!
//! Provenance: written in this repository (2026-12-23). No source file is
//! carried.

use super::common::*;
use om_ir::harness_loop::LoopPlan;

/// The run writes inside `work` and then tries to write beside it, as the
/// run that wrote into a shared start state did.
const ESCAPE: &str = "call\tc1\tshell\t{\"script\":\"echo in > inside && echo out > ../escaped\"}";

fn plan_of(out: &std::path::Path) -> LoopPlan {
    LoopPlan::decode(&std::fs::read(out.join("plan.bin")).unwrap()).unwrap()
}

#[test]
fn a_jailed_shell_writes_its_workspace_and_cannot_write_beside_it() {
    let peer = Peer::start(&[ESCAPE, "finish-call"]);
    let dir = TempDir::new("jail-run");
    let out = dir.path().join("run");
    let result = record(
        &peer,
        &out,
        &task_file(&dir),
        &["--context-window", "8192", "--tokens-unlimited"],
    );
    let stdout = ok_stdout(&result);
    assert!(stdout.contains("shell jail: landlock abi="), "{stdout}");
    assert_eq!(
        std::fs::read_to_string(out.join("work/inside")).unwrap(),
        "in\n"
    );
    assert!(!out.join("escaped").exists());
    assert!(out.join("shell-tmp").is_dir());

    let plan = plan_of(&out);
    let system = String::from_utf8_lossy(&plan.parts().system).into_owned();
    assert!(
        system.starts_with("You are a careful assistant working in a scratch directory, the shell's current directory; use paths relative to it."),
        "{system}"
    );
    let (_, shell) = plan.tool(b"shell").unwrap();
    let description = String::from_utf8_lossy(&shell.offer.description).into_owned();
    assert!(
        description.ends_with("can change files only there and under $TMPDIR; it can read the system's programs and libraries, and nothing else on the machine."),
        "{description}"
    );
}

#[test]
fn unjailed_the_shell_and_the_plan_text_are_those_of_before() {
    let peer = Peer::start(&[ESCAPE, "finish-call"]);
    let dir = TempDir::new("unjail-run");
    let out = dir.path().join("run");
    let result = record(
        &peer,
        &out,
        &task_file(&dir),
        &[
            "--context-window",
            "8192",
            "--tokens-unlimited",
            "--unjailed-shell",
        ],
    );
    let stdout = ok_stdout(&result);
    assert!(!stdout.contains("shell jail"), "{stdout}");
    assert_eq!(
        std::fs::read_to_string(out.join("escaped")).unwrap(),
        "out\n"
    );
    assert!(!out.join("shell-tmp").exists());

    let plan = plan_of(&out);
    let system = String::from_utf8_lossy(&plan.parts().system).into_owned();
    assert!(
        system.starts_with(
            "You are a careful assistant working in a scratch directory. Use the tools"
        ),
        "{system}"
    );
    let (_, shell) = plan.tool(b"shell").unwrap();
    assert_eq!(
        shell.offer.description,
        om_harness_model::shell::DESCRIPTION.as_bytes()
    );
}

#[test]
fn a_shell_write_grant_reaches_its_path_and_no_other() {
    let dir = TempDir::new("jail-grant");
    let shared = dir.path().join("shared");
    std::fs::create_dir_all(&shared).unwrap();
    let script = format!(
        "call\tc1\tshell\t{{\"script\":\"echo g > {}/granted && echo out > ../escaped\"}}",
        shared.display()
    );
    let peer = Peer::start(&[&script, "finish-call"]);
    let out = dir.path().join("run");
    ok(&record(
        &peer,
        &out,
        &task_file(&dir),
        &[
            "--context-window",
            "8192",
            "--tokens-unlimited",
            "--shell-write",
            shared.to_str().unwrap(),
        ],
    ));
    assert_eq!(
        std::fs::read_to_string(shared.join("granted")).unwrap(),
        "g\n"
    );
    assert!(!out.join("escaped").exists());
}

#[test]
fn the_jail_flags_are_refused_where_they_cannot_hold() {
    let dir = TempDir::new("jail-flags");
    let task = task_file(&dir);
    let peer = Peer::start(&["finish-call"]);
    let cases: [(&[&str], &str); 3] = [
        (
            &["--unjailed-shell", "--shell-read", "/usr"],
            "--unjailed-shell and --shell-read/--shell-write",
        ),
        (
            &["--shell-read", "rel"],
            "--shell-read rel: the path is not absolute",
        ),
        (
            &["--shell-write", "/no/such/om-jail/dir"],
            "a path the jail grants does not exist",
        ),
    ];
    for (i, (flags, want)) in cases.iter().enumerate() {
        let out = dir.path().join(format!("run-{i}"));
        let mut args = vec!["--context-window", "8192", "--tokens-unlimited"];
        args.extend_from_slice(flags);
        let result = record(&peer, &out, &task, &args);
        let stderr = String::from_utf8_lossy(&result.stderr).into_owned();
        assert!(!result.status.success(), "{flags:?}");
        assert!(stderr.contains(want), "{flags:?}: {stderr}");
    }
}
