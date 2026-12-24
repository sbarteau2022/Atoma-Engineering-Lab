//! Finding F-C1 (PR-COORD-1 live run 1, 2026-12-23) through the command: the
//! `shell` tool's commands are jailed to the run's workspace by default, the
//! plan tells the model so, `--unjailed-shell` gives the shell and the plan
//! text of before, and the jail's flags are checked before anything runs.
//!
//! HARDEN-1 finding H-7 (2026-12-24): by default the jail is the second one
//! with the network closed, the plan and the record say so with the option
//! that opens it, `--networked-shell` opens it, and `--jail-v1-shell` gives
//! the jail, the plan text and the executor identity of 2026-12-23.
//!
//! Provenance: written in this repository (2026-12-23). No source file is
//! carried.

use super::common::*;
use om_harness::ir::harness::Digest32;
use om_harness::ir::harness_loop::{EntryKind, LoopPlan};
use om_harness::jail::Network;
use om_harness::{Executor, Jail, ProcessConfig, ProcessExecutor};
use om_harness_model::shell::{DESCRIPTION, JAIL_NOTE, NETWORK_NOTE};
use std::io::Read as _;
use std::path::Path;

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
    assert!(
        stdout.contains(
            " tmp=shell-tmp os=landlock-jail-2 devices=named capabilities=none network=closed (--networked-shell opens it)\n"
        ),
        "{stdout}"
    );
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
    assert_eq!(
        description,
        format!("{DESCRIPTION}{JAIL_NOTE}{NETWORK_NOTE}")
    );
    assert!(
        JAIL_NOTE.ends_with("can change files only there and under $TMPDIR; it can read the system's programs and libraries, and nothing else on the machine."),
        "{JAIL_NOTE}"
    );
    assert!(
        NETWORK_NOTE.contains("have no network")
            && NETWORK_NOTE.ends_with("the run's option --networked-shell opens it."),
        "{NETWORK_NOTE}"
    );
}

/// The label the three runs below give their shell executor, so that its
/// identity binds the label and not each run's own path, and the three can
/// be compared.
const LABEL: &str = "jail-network/work";

/// The identity of a shell executor of that label in the first jail
/// (`None`) or the second with that network, built here from the library
/// and not from om-loop's reading of its options.
fn shell_identity(out: &Path, second: Option<Network>) -> Digest32 {
    let out = std::fs::canonicalize(out).unwrap();
    let jail = Jail::new(vec![], vec![])
        .unwrap()
        .with_tmp(out.join("shell-tmp"))
        .unwrap();
    let jail = match second {
        None => jail,
        Some(network) => jail.second(network).unwrap(),
    };
    ProcessExecutor::labelled(
        ProcessConfig {
            working_dir: out.join("work"),
            env: vec![(b"PATH".to_vec(), b"/usr/bin:/bin:/usr/local/bin".to_vec())],
            max_output_bytes: 1 << 20,
        },
        LABEL.as_bytes(),
    )
    .unwrap()
    .jailed(jail)
    .unwrap()
    .supervised()
    .unwrap()
    .identity()
}

/// HARDEN-1 finding H-7. One script, three runs: it sends a line to a
/// listener on this machine's loopback and then leaves a file. By default
/// nothing arrives, the call fails, and the record names the option that
/// opens the network; under `--networked-shell` and under `--jail-v1-shell`
/// the line arrives. Each run's plan text, record and executor identity are
/// those of its jail, and the three identities differ.
#[test]
fn the_shell_has_no_network_unless_the_run_opens_it_and_the_record_says_which() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let script = format!(
        "call\tc1\tshell\t{{\"script\":\"echo hi > /dev/tcp/127.0.0.1/{port} && echo sent > sent\"}}"
    );
    let dir = TempDir::new("jail-network");
    let task = task_file(&dir);
    let runs: [(&[&str], Option<Network>, bool, &str); 3] = [
        (
            &[],
            Some(Network::Closed),
            false,
            "os=landlock-jail-2 devices=named capabilities=none network=closed (--networked-shell opens it)",
        ),
        (
            &["--networked-shell"],
            Some(Network::Open),
            true,
            "os=landlock-jail-2 devices=named capabilities=none network=open (--networked-shell)",
        ),
        (
            &["--jail-v1-shell"],
            None,
            true,
            "os=landlock-jail (--jail-v1-shell: the jail of 2026-12-23)",
        ),
    ];
    let mut identities = Vec::new();
    for (i, (flags, second, reaches, shown)) in runs.iter().enumerate() {
        let peer = Peer::start(&[&script, "finish-call"]);
        let out = dir.path().join(format!("run-{i}"));
        let mut args = vec!["--context-window", "8192", "--tokens-unlimited"];
        args.extend(["--executor-label", LABEL]);
        args.extend_from_slice(flags);
        let stdout = ok_stdout(&record(&peer, &out, &task, &args));
        assert!(
            stdout.contains(&format!(" tmp=shell-tmp {shown}\n")),
            "{stdout}"
        );

        // What the command did, and what the model read of it.
        let arrived = listener.accept().ok().map(|(mut stream, _)| {
            stream.set_nonblocking(false).unwrap();
            let mut got = String::new();
            stream.read_to_string(&mut got).unwrap();
            got
        });
        let told = String::from_utf8_lossy(&peer.request_body(2)).into_owned();
        if *reaches {
            assert_eq!(arrived.as_deref(), Some("hi\n"), "{flags:?}");
            assert!(out.join("work/sent").exists(), "{flags:?}");
            assert!(told.contains("exit_code=0"), "{flags:?}: {told}");
        } else {
            assert_eq!(arrived, None, "a command of the default run connected");
            assert!(!out.join("work/sent").exists());
            assert!(told.contains("exit_code=1"), "{told}");
        }

        // The plan says what the jail is, and only the default names the
        // network; the first jail's text is the one of 2026-12-23.
        let (plan, log) = read_run(&out);
        let (_, shell) = plan.tool(b"shell").unwrap();
        let description = String::from_utf8_lossy(&shell.offer.description).into_owned();
        let wants = match second {
            Some(Network::Closed) => format!("{DESCRIPTION}{JAIL_NOTE}{NETWORK_NOTE}"),
            _ => format!("{DESCRIPTION}{JAIL_NOTE}"),
        };
        assert_eq!(description, wants, "{flags:?}");

        // The record names the jail and, by default, the option; and, for
        // the second jail, what it closes by the jail's own names. Only the
        // closed network's name is among them when the network is closed.
        let closes = second.map(closes_word).unwrap_or_default();
        assert_eq!(
            closes.contains(om_harness::jail::NETWORK_CLOSED),
            *second == Some(Network::Closed),
            "{flags:?}: {closes}"
        );
        let text = std::fs::read_to_string(out.join("run.txt")).unwrap();
        let line = format!(
            "shell-confinement: plan-arguments=unconfined {shown}{closes} process-tree=ended-with-each-call\n"
        );
        assert!(text.contains(&line), "wants {line}\n{text}");

        // The executor that ran the call is the one of that jail.
        let identity = shell_identity(&out, *second);
        let ran: Vec<Digest32> = log
            .entries()
            .iter()
            .filter_map(|e| match &e.body().kind {
                EntryKind::Intent { executor, .. } => Some(*executor),
                _ => None,
            })
            .collect();
        assert_eq!(ran, [identity], "{flags:?}");
        identities.push(identity);
    }
    // With one label the three differ by the jail alone.
    assert!(
        identities[0] != identities[1]
            && identities[1] != identities[2]
            && identities[0] != identities[2],
        "{identities:?}"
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

/// PR-COORD-1 run 2's audit (2026-12-23): runs shared `/tmp`, and `om-loop
/// arms` lays out every task's fresh copy of a cell at the cell's start, so a
/// run could read and write the copy of a task beside it. Laid out the same
/// way (`CELL/a` beside `CELL/b/work`), the jailed run reaches neither the
/// other copy nor `/tmp`, and its `$TMPDIR` is its own.
#[test]
fn a_jailed_run_reaches_neither_the_copy_beside_it_nor_the_shared_tmp() {
    let dir = TempDir::new("jail-cell");
    let cell = dir.path().join("cell");
    let other = cell.join("b/work");
    std::fs::create_dir_all(&other).unwrap();
    std::fs::write(other.join("wiring.rs"), "fresh\n").unwrap();
    let shared_tmp = std::env::temp_dir().join(format!(
        "om-jail-shared-{}-{}",
        std::process::id(),
        dir.path().file_name().unwrap().to_string_lossy()
    ));
    let _ = std::fs::remove_file(&shared_tmp);
    let script = format!(
        "call\tc1\tshell\t{{\"script\":\"cat ../../b/work/wiring.rs > got; echo x >> ../../b/work/wiring.rs; echo t > {}; echo t > $TMPDIR/own\"}}",
        shared_tmp.display()
    );
    let peer = Peer::start(&[&script, "finish-call"]);
    let out = cell.join("a");
    ok(&record(
        &peer,
        &out,
        &task_file(&dir),
        &["--context-window", "8192", "--tokens-unlimited"],
    ));
    assert_eq!(std::fs::read_to_string(out.join("work/got")).unwrap(), "");
    assert_eq!(
        std::fs::read_to_string(other.join("wiring.rs")).unwrap(),
        "fresh\n"
    );
    assert!(!shared_tmp.exists(), "{}", shared_tmp.display());
    assert_eq!(
        std::fs::read_to_string(out.join("shell-tmp/own")).unwrap(),
        "t\n"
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
    let cases: [(&[&str], &str); 6] = [
        (
            &["--unjailed-shell", "--shell-read", "/usr"],
            "--unjailed-shell and --shell-read/--shell-write",
        ),
        (
            &["--unjailed-shell", "--networked-shell"],
            "--unjailed-shell and --networked-shell: the option picks the shell's jail",
        ),
        (
            &["--jail-v1-shell", "--unjailed-shell"],
            "--unjailed-shell and --jail-v1-shell: the option picks the shell's jail",
        ),
        (
            &["--networked-shell", "--jail-v1-shell"],
            "--networked-shell and --jail-v1-shell: the jail of 2026-12-23 has its network open already",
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
