//! Finding F-C1 (PR-COORD-1 live run 1, 2026-12-23) through the command: the
//! `shell` tool's commands are jailed to the run's workspace by default, the
//! plan tells the model so, `--unjailed-shell` gives the shell and the plan
//! text of before, and the jail's flags are checked before anything runs.
//!
//! HARDEN-1 finding H-7 (2026-12-24): by default the jail has the internet
//! (the owner's decision of that day), the plan says so, the record names
//! the option that closes it, and `--offline-shell` closes it. An option
//! retired since is not known, and refuses the run by name.
//!
//! Provenance: written in this repository (2026-12-23). No source file is
//! carried.

use super::common::*;
use om_harness::ir::harness::Digest32;
use om_harness::ir::harness_loop::{EntryKind, LoopPlan};
use om_harness::jail::Network;
use om_harness::{Executor, Jail, ProcessConfig, ProcessExecutor};
use om_harness_model::shell::{DESCRIPTION, INTERNET_NOTE, JAIL_NOTE, OFFLINE_NOTE};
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
    assert!(stdout.contains("shell jail: abi="), "{stdout}");
    let shown = jail_words("network=internet (--offline-shell closes it)");
    assert!(
        stdout.contains(&format!(" tmp=shell-tmp {shown}\n")),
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
        format!("{DESCRIPTION}{JAIL_NOTE}{INTERNET_NOTE}")
    );
    assert!(
        JAIL_NOTE.ends_with("can change files only there and under $TMPDIR; it can read the system's programs and libraries, and nothing else on the machine."),
        "{JAIL_NOTE}"
    );
    assert_eq!(
        INTERNET_NOTE,
        " Commands can use the internet; if a connection fails, say so when you finish."
    );
    assert!(
        OFFLINE_NOTE.contains("have no network")
            && OFFLINE_NOTE.ends_with("was started with --offline-shell, which closes it."),
        "{OFFLINE_NOTE}"
    );
}

/// The label the runs below give their shell executor, so that its identity
/// binds the label and not each run's own path, and they can be compared.
const LABEL: &str = "jail-network/work";

/// The identity of a shell executor of that label in the jail with that
/// network, built here from the library and not from om-loop's reading of
/// its options.
fn shell_identity(out: &Path, network: Network) -> Digest32 {
    let out = std::fs::canonicalize(out).unwrap();
    let jail = Jail::new(vec![], vec![], network)
        .unwrap()
        .with_tmp(out.join("shell-tmp"))
        .unwrap();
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

/// HARDEN-1 finding H-7. One script, two runs: it sends a line to a
/// listener on this machine's loopback and then leaves a file. By default
/// the line arrives and the record names the option that closes the
/// network; under `--offline-shell` nothing arrives and the call fails.
/// Each run's plan text, record and executor identity are those of its
/// jail, and the two identities differ.
#[test]
fn the_shell_has_the_internet_unless_the_run_closes_it_and_the_record_says_which() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let script = format!(
        "call\tc1\tshell\t{{\"script\":\"echo hi > /dev/tcp/127.0.0.1/{port} && echo sent > sent\"}}"
    );
    let dir = TempDir::new("jail-network");
    let task = task_file(&dir);
    let runs: [(&[&str], Network, bool, &str); 2] = [
        (
            &[],
            Network::Internet,
            true,
            &jail_words("network=internet (--offline-shell closes it)"),
        ),
        (
            &["--offline-shell"],
            Network::Closed,
            false,
            &jail_words("network=closed (--offline-shell)"),
        ),
    ];
    let mut identities = Vec::new();
    for (i, (flags, network, reaches, shown)) in runs.iter().enumerate() {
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
            assert_eq!(arrived, None, "a command of an offline run connected");
            assert!(!out.join("work/sent").exists());
            assert!(told.contains("exit_code=1"), "{told}");
        }

        // The plan says what the jail is and what network it has.
        let (plan, log) = read_run(&out);
        let (_, shell) = plan.tool(b"shell").unwrap();
        let description = String::from_utf8_lossy(&shell.offer.description).into_owned();
        let wants = match network {
            Network::Internet => format!("{DESCRIPTION}{JAIL_NOTE}{INTERNET_NOTE}"),
            Network::Closed => format!("{DESCRIPTION}{JAIL_NOTE}{OFFLINE_NOTE}"),
        };
        assert_eq!(description, wants, "{flags:?}");

        // The record names the jail, by default the option, and what the
        // jail closes by its own names, of which one is its network's.
        let closes = closes_word(*network);
        let named = match MAC {
            true => [
                om_harness::jail::SEATBELT_OFFLINE,
                om_harness::jail::SEATBELT_INTERNET,
            ],
            false => [
                om_harness::jail::NETWORK_CLOSED,
                om_harness::jail::OTHER_SOCKETS_CLOSED,
            ],
        };
        for (name, of) in named.into_iter().zip([Network::Closed, Network::Internet]) {
            assert_eq!(closes.contains(name), *network == of, "{flags:?}: {closes}");
        }
        let text = std::fs::read_to_string(out.join("run.txt")).unwrap();
        let line = format!(
            "shell-confinement: plan-arguments=unconfined {shown}{closes} process-tree=ended-with-each-call\n"
        );
        assert!(text.contains(&line), "wants {line}\n{text}");

        // The executor that ran the call is the one of that jail.
        let identity = shell_identity(&out, *network);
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
    // With one label the two differ by the jail alone.
    assert_ne!(identities[0], identities[1]);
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
    let shared_name = shared.to_str().unwrap();
    let flags = ["--context-window", "8192", "--tokens-unlimited"];
    let granted = [&flags[..], &["--shell-write", shared_name]].concat();
    let run = record(&peer, &out, &task_file(&dir), &granted);
    ok(&run);
    assert_eq!(
        std::fs::read_to_string(shared.join("granted")).unwrap(),
        "g\n"
    );
    assert!(!out.join("escaped").exists());

    // The person is told at the start, and the record says, whether this
    // system's jail keeps what git, an editor and an agent obey in there.
    let line = |said: &str| -> Vec<String> {
        let lines = said.lines().filter(|l| l.contains("control-files: "));
        lines
            .map(|l| l.trim_start_matches("om-loop: ").to_string())
            .collect()
    };
    let written = line(&std::fs::read_to_string(out.join("run.txt")).unwrap());
    let [says] = &written[..] else {
        panic!("{written:?}")
    };
    let kept = if cfg!(target_os = "macos") {
        "kept"
    } else {
        "open"
    };
    assert!(
        says.starts_with(&format!("control-files: {kept} (")),
        "{says}"
    );
    for name in om_harness::jail::CONTROL_NAMES {
        assert!(says.contains(name), "{name}: {says}");
    }
    assert_eq!(line(&String::from_utf8_lossy(&run.stderr)), written);
    // Where such a folder is only read there is nothing to say.
    let alone = dir.path().join("alone");
    let peer = Peer::start(&["finish-call"]);
    let read = [&flags[..], &["--shell-read", shared_name]].concat();
    let run = record(&peer, &alone, &task_file(&dir), &read);
    ok(&run);
    let text = std::fs::read_to_string(alone.join("run.txt")).unwrap();
    assert!(!(text + &String::from_utf8_lossy(&run.stderr)).contains("control-files"));
}

#[test]
fn the_jail_flags_are_refused_where_they_cannot_hold() {
    let dir = TempDir::new("jail-flags");
    let task = task_file(&dir);
    let peer = Peer::start(&["finish-call"]);
    let no_shell = "--no-builtin-tools and --unjailed-shell/";
    let cases: [(&[&str], &str); 14] = [
        (
            &["--unjailed-shell", "--shell-read", "/usr"],
            "--unjailed-shell and --shell-read/--shell-write",
        ),
        (
            &["--unjailed-shell", "--offline-shell"],
            "--unjailed-shell and --offline-shell: the option shapes the shell's jail",
        ),
        (
            &["--unjailed-shell", "--shell-gpu"],
            "--unjailed-shell and --shell-gpu: the option shapes the shell's jail",
        ),
        // Retired 2026-12-25: an option of before is an unknown one.
        (&["--jail-v1-shell"], "--jail-v1-shell"),
        (&["--unsupervised-shell"], "--unsupervised-shell"),
        (&["--pre-pipefail-shell"], "--pre-pipefail-shell"),
        (&["--legacy-history"], "--legacy-history"),
        (&["--pre-live-plan"], "--pre-live-plan"),
        (&["--pre-typed-calls"], "--pre-typed-calls"),
        (&["--pre-wall-read-plan"], "--pre-wall-read-plan"),
        (
            &["--shell-read", "rel"],
            "--shell-read rel: the path is not absolute",
        ),
        (
            &["--shell-write", "/no/such/om-jail/dir"],
            "a path the jail grants does not exist",
        ),
        (
            &["--no-builtin-tools", "--text-yields", "--offline-shell"],
            no_shell,
        ),
        (
            &["--no-builtin-tools", "--text-yields", "--shell-env", "PWD"],
            no_shell,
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
        assert!(!out.join("plan.bin").exists(), "{flags:?}");
    }
}

/// `--shell-gpu` from the command line to the jail: a machine without a GPU
/// refuses the run before anything of it is written, and on one with a GPU
/// the record names what was granted (or root is refused there by name).
#[cfg(target_os = "linux")]
#[test]
fn the_gpu_option_reaches_the_jail_or_the_run_is_refused() {
    let dir = TempDir::new("jail-gpu");
    let peer = Peer::start(&["finish-call"]);
    let out = dir.path().join("run");
    let flags = [
        "--context-window",
        "8192",
        "--tokens-unlimited",
        "--shell-gpu",
    ];
    let result = record(&peer, &out, &task_file(&dir), &flags);
    let stderr = String::from_utf8_lossy(&result.stderr).into_owned();
    if result.status.success() {
        let run = std::fs::read_to_string(out.join("run.txt")).unwrap();
        assert!(run.contains(" gpu=/dev/nvidiactl,"), "{run}");
        return;
    }
    let why = match Path::new("/dev/nvidiactl").exists() {
        true => "is not mounted read-only",
        false => "/dev/nvidiactl is not there",
    };
    assert!(stderr.contains("the GPU was asked for"), "{stderr}");
    assert!(stderr.contains(why), "{stderr}");
    assert!(!out.join("plan.bin").exists());
}

/// The recorder as `record` runs it, in an environment with `set` and with
/// none of the variables that name a proxy unless `set` holds one, so the
/// machine the test runs on does not decide what it shows.
fn record_with(
    base: &str,
    out: &Path,
    task: &Path,
    set: &[(&str, &str)],
    extra: &[&str],
) -> std::process::Output {
    names_no_proxy(&mut std::process::Command::new(recorder_path()))
        .args(["--endpoint", base, "--model", "peer-model", "--out"])
        .arg(out)
        .args(["--context-window", "8192", "--tokens-unlimited"])
        .args(extra)
        .arg(task)
        .envs(set.iter().copied())
        .output()
        .unwrap()
}

/// `--shell-env` (HARDEN-1, 2026-12-24): a command has the variable the
/// operator named and no other of om-loop's own, under the shell and under
/// a work plan alike; `run.txt` holds its name and never its value; and a
/// run that has the internet on a machine that names a proxy says when the
/// commands were not told of it.
#[test]
fn a_command_gets_the_variables_the_run_names_and_run_txt_gets_no_value() {
    let dir = TempDir::new("shell-env");
    let task = task_file(&dir);
    let script = "call\tc1\tshell\t{\"script\":\"env > env\"}";
    let proxy = ("https_proxy", "http://u:pass-4711@127.0.0.1:9");
    let held = [("OM_T_OTHER", "other-4712"), proxy];
    // The variables set, the options given, whether the command then has the
    // proxy's, and whether the run says that it does not.
    type Case<'a> = (&'a [(&'a str, &'a str)], &'a [&'a str], bool, bool);
    let cases: [Case; 5] = [
        (&held[..1], &[], false, false),
        (&held, &[], false, true),
        (&held, &["--shell-env", "https_proxy"], true, false),
        (&held, &["--offline-shell"], false, false),
        (&held, &["--unjailed-shell"], false, false),
    ];
    for (i, (set, flags, given, warned)) in cases.iter().enumerate() {
        let peer = Peer::start(&[script, "finish-call"]);
        let out = dir.path().join(format!("run-{i}"));
        let result = record_with(&peer.base(), &out, &task, set, flags);
        ok_stdout(&result);
        let env = std::fs::read_to_string(out.join("work/env")).unwrap();
        let wants = format!("{}={}", proxy.0, proxy.1);
        assert_eq!(env.lines().any(|l| l == wants), *given, "{flags:?}: {env}");
        assert!(!env.contains("OM_T_OTHER"), "{flags:?}: {env}");

        let text = std::fs::read_to_string(out.join("run.txt")).unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr).into_owned();
        assert_eq!(
            text.contains("shell-env: [\"https_proxy\"] (--shell-env: "),
            *given,
            "{flags:?}: {text}"
        );
        for said in [&text, &stderr] {
            assert_eq!(
                said.contains("shell-network: om-loop's environment names a proxy (https_proxy)"),
                *warned,
                "{flags:?}: {said}"
            );
            assert!(!said.contains("pass-4711"), "{flags:?}: {said}");
        }
    }

    // Under work plans the same commands' environment is the runner's.
    let plan = "call\tc1\twork\t{\"order\":\"parallel\",\"scope\":[],\"solutions\":[{\"steps\":[{\"kind\":\"read\",\"run\":\"env\"}]}]}";
    let peer = Peer::start(&[plan, "finish-call"]);
    let out = dir.path().join("plans");
    let flags = ["--work-plans", "--shell-env", "https_proxy"];
    ok_stdout(&record_with(&peer.base(), &out, &task, &held, &flags));
    let told = String::from_utf8_lossy(&peer.request_body(2)).into_owned();
    assert!(told.contains(proxy.1), "{told}");
    assert!(!told.contains("OM_T_OTHER"), "{told}");

    // A variable that holds a key of the run is refused, by each option that
    // names one, and so is one that is not set, before anything is written.
    let dead = dead_base();
    let sha = "0".repeat(64);
    let library = [
        "--library",
        "https://127.0.0.1:1",
        "--library-collection",
        "c",
    ];
    let mcp = ["--mcp-server", "/usr/bin/true", "--mcp-server-sha256", &sha];
    let mcp_key = ["--mcp-tool", "t", "--mcp-env-from", "K=OM_T_OTHER"];
    let give = ["--shell-env", "OM_T_OTHER"];
    let by_library = [&library[..], &["--key-env", "OM_T_OTHER"], &give].concat();
    let by_mcp = [&mcp[..], &mcp_key, &give].concat();
    let no_command = [&["--no-executor"][..], &give].concat();
    for (flags, wants) in [
        (
            &["--api-key-env", "OM_T_OTHER", "--shell-env", "OM_T_OTHER"][..],
            "--shell-env OM_T_OTHER: the variable holds a key of this run",
        ),
        (
            &by_library,
            "--shell-env OM_T_OTHER: the variable holds a key of this run",
        ),
        (
            &by_mcp,
            "--shell-env OM_T_OTHER: the variable holds a key of this run",
        ),
        (
            &no_command,
            "--shell-env gives the run's commands a variable, and --no-executor",
        ),
        (
            &["--shell-env", "OM_T_ABSENT"],
            "--shell-env, number 1: no variable of that name",
        ),
        (
            &["--shell-env", "OM_T_OTHER=other-4712"],
            "--shell-env needs the name of one of om-loop's own variables",
        ),
    ] {
        let out = dir.path().join("refused");
        let result = record_with(&dead, &out, &task, &held, flags);
        let stderr = String::from_utf8_lossy(&result.stderr).into_owned();
        assert!(!result.status.success(), "{flags:?}");
        assert!(stderr.contains(wants), "{flags:?}: {stderr}");
        assert!(!stderr.contains("other-4712"), "{flags:?}: {stderr}");
        assert!(!out.exists(), "{flags:?}");
    }

    // A proxy's address is no key: the server and the commands may both
    // need it. The run ends at the server's digest, past this rule.
    let proxies = ["--mcp-tool", "t", "--mcp-env-from", "P=https_proxy"];
    let both = [&mcp[..], &proxies, &["--shell-env", "https_proxy"]].concat();
    let result = record_with(&dead, &dir.path().join("both"), &task, &held, &both);
    let stderr = String::from_utf8_lossy(&result.stderr).into_owned();
    assert!(!result.status.success(), "{stderr}");
    assert!(
        stderr.contains("sha256") && !stderr.contains("--shell-env"),
        "{stderr}"
    );
}

/// A run that will make no jail is not refused for what the jail would
/// refuse: with no executor a grant widens nothing.
#[test]
fn a_run_with_no_commands_is_not_refused_for_its_jail() {
    let dir = TempDir::new("no-jail-check");
    let task = dir.path().join("task.txt");
    std::fs::write(&task, "t").unwrap();
    let peer = Peer::start(&["finish-call"]);
    let flags = ["--no-executor", "--shell-write", "/dev"];
    let out = dir.path().join("out");
    ok_stdout(&record_with(&peer.base(), &out, &task, &[], &flags));
}
