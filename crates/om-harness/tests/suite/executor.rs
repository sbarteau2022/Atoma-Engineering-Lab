//! The process executor, against real programs.
//!
//! Provenance: written in this repository (first added in commit dfa1b77,
//! 2026-12-13, "om-harness: tests on real processes and real stores").

use crate::common::*;
use om_harness::ir::harness::{Budget, Command, Digest32, Ended, MAX_WALL_MILLIS};
use om_harness::{
    check_label, Executor, ProcessConfig, ProcessExecutor, MAX_OUTPUT_LIMIT,
    PROCESS_EXECUTOR_LABEL_SCHEME, PROCESS_EXECUTOR_SCHEME,
};
use sha2::{Digest, Sha256};
use std::time::{Duration, Instant};

const BUDGET: Budget = Budget {
    tool_calls: 1,
    wall_millis: 10_000,
};

fn run(exec: &ProcessExecutor, command: &Command) -> (Ended, Vec<u8>) {
    let done = exec.execute(command, &BUDGET).unwrap();
    (done.ended, done.output)
}

#[test]
fn echo_runs_and_its_stdout_and_exit_code_come_back() {
    let dir = TempDir::new("echo");
    let exec = executor(dir.path());
    assert_eq!(
        run(&exec, &program("/bin/echo", &["hello"])),
        (Ended::Exited(0), b"hello\n".to_vec())
    );
}

#[test]
fn exit_codes_are_reported_as_they_are() {
    let dir = TempDir::new("codes");
    let exec = executor(dir.path());
    assert_eq!(run(&exec, &sh("exit 3")), (Ended::Exited(3), Vec::new()));
    assert_eq!(run(&exec, &sh("exit 0")), (Ended::Exited(0), Vec::new()));
    assert_eq!(
        run(&exec, &sh("echo out; exit 255")),
        (Ended::Exited(255), b"out\n".to_vec())
    );
}

#[test]
fn a_process_ended_by_a_signal_is_signaled_not_exited() {
    let dir = TempDir::new("signal");
    let exec = executor(dir.path());
    let (ended, _) = run(&exec, &sh("kill -9 $$"));
    assert_eq!(ended, Ended::Signaled);
}

#[test]
fn arguments_reach_the_program_one_by_one_and_no_shell_expands_them() {
    let dir = TempDir::new("args");
    let exec = executor(dir.path());
    // Passed straight to /bin/echo: the dollar sign, the semicolon and the
    // space are ordinary bytes of one argument each.
    let (ended, output) = run(&exec, &program("/bin/echo", &["$HOME;", "a  b", "*"]));
    assert_eq!(ended, Ended::Exited(0));
    assert_eq!(output, b"$HOME; a  b *\n".to_vec());
}

#[test]
fn only_the_configured_environment_reaches_the_command() {
    let dir = TempDir::new("env");
    let mut cfg = config(dir.path());
    cfg.env = vec![(b"OM_TEST_FOO".to_vec(), b"bar".to_vec())];
    let exec = ProcessExecutor::new(cfg).unwrap();
    let command = sh("echo \"[$OM_TEST_FOO][$HOME][$USER]\"");
    assert_eq!(
        run(&exec, &command),
        (Ended::Exited(0), b"[bar][][]\n".to_vec())
    );
}

#[test]
fn the_command_runs_in_the_configured_working_directory() {
    let dir = TempDir::new("cwd");
    let exec = executor(dir.path());
    let (ended, output) = run(&exec, &sh("pwd -P"));
    assert_eq!(ended, Ended::Exited(0));
    let real = std::fs::canonicalize(dir.path()).unwrap();
    assert_eq!(
        String::from_utf8(output).unwrap(),
        format!("{}\n", real.display())
    );
}

#[test]
fn stdin_is_closed_so_a_reader_sees_end_of_input_at_once() {
    let dir = TempDir::new("stdin");
    let exec = executor(dir.path());
    let started = Instant::now();
    assert_eq!(
        run(&exec, &program("/bin/cat", &[])),
        (Ended::Exited(0), Vec::new())
    );
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[test]
fn stderr_is_discarded_and_stdout_alone_is_the_output() {
    let dir = TempDir::new("stderr");
    let exec = executor(dir.path());
    assert_eq!(
        run(&exec, &sh("echo to-stderr >&2; echo to-stdout")),
        (Ended::Exited(0), b"to-stdout\n".to_vec())
    );
}

#[test]
fn a_program_that_cannot_be_started_is_refused_naming_the_program() {
    let dir = TempDir::new("cannot-start");
    let exec = executor(dir.path());
    let text = refusal(
        exec.execute(&program("/nonexistent/om-harness-nothing", &["x"]), &BUDGET)
            .unwrap_err(),
    );
    assert!(
        text.starts_with(
            "harness.exec: the program cannot be started (program=\"/nonexistent/om-harness-nothing\""
        ),
        "{text}"
    );
}

#[test]
fn a_relative_program_path_is_refused_not_searched_for() {
    let dir = TempDir::new("relative");
    let exec = executor(dir.path());
    let text = refusal(exec.execute(&program("echo", &["x"]), &BUDGET).unwrap_err());
    assert_eq!(
        text,
        "harness.exec: the program path is not absolute (program=\"echo\")"
    );
}

#[test]
fn output_beyond_the_limit_kills_the_process_and_keeps_exactly_the_limit() {
    let dir = TempDir::new("limit");
    let mut cfg = config(dir.path());
    cfg.max_output_bytes = 10;
    let exec = ProcessExecutor::new(cfg).unwrap();
    let started = Instant::now();
    let (ended, output) = run(&exec, &sh("while :; do echo aaaaaaaaaaaaaaaa; done"));
    assert_eq!(ended, Ended::OutputLimit);
    assert_eq!(output, b"aaaaaaaaaa".to_vec());
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[test]
fn output_exactly_at_the_limit_is_not_an_overflow() {
    let dir = TempDir::new("exact-limit");
    let mut cfg = config(dir.path());
    cfg.max_output_bytes = 6;
    let exec = ProcessExecutor::new(cfg).unwrap();
    assert_eq!(
        run(&exec, &sh("printf abcdef")),
        (Ended::Exited(0), b"abcdef".to_vec())
    );
}

#[test]
fn a_wall_budget_kills_a_sleeping_process_in_bounded_time() {
    let dir = TempDir::new("wall");
    let exec = executor(dir.path());
    let budget = Budget {
        tool_calls: 1,
        wall_millis: 200,
    };
    let started = Instant::now();
    let done = exec.execute(&sh("sleep 10"), &budget).unwrap();
    let took = started.elapsed();
    assert_eq!(done.ended, Ended::TimedOut);
    assert!(done.output.is_empty());
    assert!(took >= Duration::from_millis(200), "{took:?}");
    assert!(
        took < Duration::from_secs(8),
        "the 10 s sleep was waited for: {took:?}"
    );
}

#[test]
fn a_command_that_finishes_inside_its_budget_is_not_timed_out() {
    let dir = TempDir::new("inside");
    let exec = executor(dir.path());
    let budget = Budget {
        tool_calls: 1,
        wall_millis: 5_000,
    };
    let done = exec.execute(&sh("echo quick"), &budget).unwrap();
    assert_eq!(done.ended, Ended::Exited(0));
    assert_eq!(done.output, b"quick\n".to_vec());
}

#[test]
fn a_wall_budget_outside_one_millisecond_to_24_hours_is_refused_before_anything_runs() {
    let dir = TempDir::new("wall-range");
    let exec = executor(dir.path());
    let with = |wall_millis| Budget {
        tool_calls: 1,
        wall_millis,
    };
    for bad in [0, MAX_WALL_MILLIS + 1, u64::MAX] {
        let text = refusal(
            exec.execute(&sh("echo x >> ran.txt"), &with(bad))
                .unwrap_err(),
        );
        assert_eq!(
            text,
            format!(
                "harness.exec: the wall budget is outside its range \
                 (wall_millis={bad}, allowed=1..={MAX_WALL_MILLIS})"
            )
        );
    }
    assert!(
        !dir.path().join("ran.txt").exists(),
        "a refused budget ran the command"
    );
    // The two ends are accepted. One millisecond may be gone before the
    // process has started, so it may time out; it is not refused.
    let done = exec
        .execute(&program("/bin/echo", &["ok"]), &with(1))
        .unwrap();
    assert!(
        matches!(done.ended, Ended::Exited(0) | Ended::TimedOut),
        "{:?}",
        done.ended
    );
    let done = exec
        .execute(&program("/bin/echo", &["ok"]), &with(MAX_WALL_MILLIS))
        .unwrap();
    assert_eq!(
        (done.ended, done.output),
        (Ended::Exited(0), b"ok\n".to_vec())
    );
}

#[test]
fn the_identity_is_the_documented_hash_of_the_configuration() {
    let dir = TempDir::new("identity");
    let mut cfg = config(dir.path());
    cfg.env = vec![(b"A".to_vec(), b"1".to_vec()), (b"BB".to_vec(), Vec::new())];
    cfg.max_output_bytes = 4096;
    let exec = ProcessExecutor::new(cfg).unwrap();

    // Written out from the scheme text in `executor.rs`.
    let mut hasher = Sha256::new();
    hasher.update(PROCESS_EXECUTOR_SCHEME.as_bytes());
    hasher.update([0u8]);
    let wd = dir.path().to_str().unwrap().as_bytes();
    hasher.update((wd.len() as u32).to_le_bytes());
    hasher.update(wd);
    hasher.update(2u32.to_le_bytes());
    for (k, v) in [(&b"A"[..], &b"1"[..]), (&b"BB"[..], &b""[..])] {
        hasher.update((k.len() as u32).to_le_bytes());
        hasher.update(k);
        hasher.update((v.len() as u32).to_le_bytes());
        hasher.update(v);
    }
    hasher.update(4096u64.to_le_bytes());
    let expected = Digest32(hasher.finalize().into());
    assert_eq!(exec.identity(), expected);
    assert_eq!(PROCESS_EXECUTOR_SCHEME, "om-harness-process-executor-v1");
}

#[test]
fn the_identity_changes_with_each_part_of_the_configuration_and_only_with_those() {
    let a = TempDir::new("identity-a");
    let b = TempDir::new("identity-b");
    let base = config(a.path());
    let id = |cfg: ProcessConfig| ProcessExecutor::new(cfg).unwrap().identity();

    assert_eq!(id(base.clone()), id(base.clone()));
    assert_ne!(id(base.clone()), Digest32::ZERO);

    let mut other_dir = base.clone();
    other_dir.working_dir = b.path().to_path_buf();
    let mut other_limit = base.clone();
    other_limit.max_output_bytes += 1;
    let mut with_env = base.clone();
    with_env.env = vec![(b"K".to_vec(), b"v".to_vec())];
    let mut other_value = base.clone();
    other_value.env = vec![(b"K".to_vec(), b"w".to_vec())];
    let mut moved_byte_a = base.clone();
    moved_byte_a.env = vec![(b"KA".to_vec(), b"v".to_vec())];
    let mut moved_byte_b = base.clone();
    moved_byte_b.env = vec![(b"K".to_vec(), b"Av".to_vec())];

    let ids = [
        id(base.clone()),
        id(other_dir),
        id(other_limit),
        id(with_env),
        id(other_value),
        id(moved_byte_a),
        id(moved_byte_b),
    ];
    for (i, x) in ids.iter().enumerate() {
        for y in &ids[i + 1..] {
            assert_ne!(x, y);
        }
    }
}

#[test]
fn a_bad_configuration_is_refused_with_the_reason() {
    let dir = TempDir::new("bad-config");
    let ok = config(dir.path());
    let new = |cfg: ProcessConfig| refusal(ProcessExecutor::new(cfg).unwrap_err());

    let mut relative = ok.clone();
    relative.working_dir = "relative/dir".into();
    assert_eq!(
        new(relative),
        "harness.exec: the working directory is not absolute (dir=relative/dir)"
    );

    let mut missing = ok.clone();
    missing.working_dir = dir.path().join("does-not-exist");
    assert!(new(missing).starts_with("harness.exec: the working directory is not a directory"));

    let mut zero = ok.clone();
    zero.max_output_bytes = 0;
    assert_eq!(
        new(zero),
        format!(
            "harness.exec: the output limit is outside its range \
             (max_output_bytes=0, allowed=1..={MAX_OUTPUT_LIMIT})"
        )
    );
    let mut huge = ok.clone();
    huge.max_output_bytes = MAX_OUTPUT_LIMIT + 1;
    assert!(new(huge).contains("max_output_bytes=1073741825"));
    let mut at_limit = ok.clone();
    at_limit.max_output_bytes = MAX_OUTPUT_LIMIT;
    assert!(ProcessExecutor::new(at_limit).is_ok());

    for (entry, why) in [
        ((&b""[..], &b"v"[..]), "the key is empty"),
        ((&b"A=B"[..], &b"v"[..]), "the key holds '=' or NUL"),
        ((&b"A\0B"[..], &b"v"[..]), "the key holds '=' or NUL"),
        ((&b"A"[..], &b"v\0"[..]), "the value holds NUL"),
    ] {
        let mut cfg = ok.clone();
        cfg.env = vec![(entry.0.to_vec(), entry.1.to_vec())];
        let text = new(cfg);
        assert!(
            text.starts_with("harness.exec: an environment entry is not usable (entry=0,")
                && text.ends_with(&format!("why={why})")),
            "{text}"
        );
    }
    let mut twice = ok.clone();
    twice.env = vec![
        (b"A".to_vec(), b"1".to_vec()),
        (b"B".to_vec(), b"2".to_vec()),
        (b"A".to_vec(), b"3".to_vec()),
    ];
    assert!(new(twice).contains("entry=2, key=\"A\", why=the key occurs twice"));
}

/// Packet DISPATCH-ID: the label scheme. The identity is the documented
/// hash, with the label where the first scheme has the working directory;
/// the same label under two directories is one identity, another label is
/// another, and none is the identity `new` gives the same configuration.
#[test]
fn a_labelled_identity_binds_the_label_and_not_the_directory() {
    let a = TempDir::new("label-a");
    let b = TempDir::new("label-b");
    let mut cfg = config(a.path());
    cfg.env = vec![(b"A".to_vec(), b"1".to_vec())];
    cfg.max_output_bytes = 4096;
    let mut elsewhere = cfg.clone();
    elsewhere.working_dir = b.path().to_path_buf();
    let label = b"slices/packet-a/run/work";

    let mut hasher = Sha256::new();
    hasher.update(b"om-harness-process-executor-v2");
    hasher.update([0u8]);
    hasher.update((label.len() as u32).to_le_bytes());
    hasher.update(label);
    hasher.update(1u32.to_le_bytes());
    for part in [&b"A"[..], &b"1"[..]] {
        hasher.update((part.len() as u32).to_le_bytes());
        hasher.update(part);
    }
    hasher.update(4096u64.to_le_bytes());
    let expected = Digest32(hasher.finalize().into());
    assert_eq!(
        PROCESS_EXECUTOR_LABEL_SCHEME,
        "om-harness-process-executor-v2"
    );

    let here = ProcessExecutor::labelled(cfg.clone(), label).unwrap();
    let there = ProcessExecutor::labelled(elsewhere.clone(), label).unwrap();
    assert_eq!(here.identity(), expected);
    assert_eq!(there.identity(), expected);
    let other = ProcessExecutor::labelled(cfg.clone(), b"slices/packet-b/run/work").unwrap();
    assert_ne!(other.identity(), expected);
    // The first scheme is untouched: it still binds the directory, and a
    // label that is the directory's own text gives another identity.
    let plain = ProcessExecutor::new(cfg.clone()).unwrap();
    assert_ne!(plain.identity(), expected);
    assert_ne!(
        plain.identity(),
        ProcessExecutor::new(elsewhere).unwrap().identity()
    );
    let relative = a.path().to_str().unwrap().trim_start_matches('/');
    assert_ne!(
        ProcessExecutor::labelled(cfg.clone(), relative.as_bytes())
            .unwrap()
            .identity(),
        plain.identity()
    );
    // The rest of the configuration is bound as before.
    let mut other_limit = cfg.clone();
    other_limit.max_output_bytes += 1;
    let mut other_env = cfg;
    other_env.env[0].1 = b"2".to_vec();
    for changed in [other_limit, other_env] {
        assert_ne!(
            ProcessExecutor::labelled(changed, label)
                .unwrap()
                .identity(),
            expected
        );
    }
}

/// The label names the directory in the identity only: the commands run in
/// the real working directory.
#[test]
fn a_labelled_executor_runs_in_the_real_directory() {
    let dir = TempDir::new("label-runs");
    let exec = ProcessExecutor::labelled(config(dir.path()), b"a/stable/name").unwrap();
    let (ended, out) = run(&exec, &sh("pwd -P; printf x > made-here"));
    assert_eq!(ended, Ended::Exited(0));
    let real = std::fs::canonicalize(dir.path()).unwrap();
    assert_eq!(
        String::from_utf8(out).unwrap().trim_end(),
        real.to_str().unwrap()
    );
    assert!(dir.path().join("made-here").is_file());
}

/// A label that is empty, absolute, holds a `..` component or a NUL is
/// refused naming the cause, by the check and by the constructor; names
/// that only look like those are taken. A configuration `new` refuses is
/// refused under a good label too.
#[test]
fn a_label_that_is_empty_absolute_dotdot_or_nul_is_refused() {
    let dir = TempDir::new("label-refused");
    let cases: [(&[u8], &str); 7] = [
        (b"", "why=it is empty"),
        (b"/abs/work", "why=it is absolute"),
        (b"/", "why=it is absolute"),
        (b"a/../b", "why=it holds a `..` component"),
        (b"..", "why=it holds a `..` component"),
        (b"a/b/..", "why=it holds a `..` component"),
        (b"a\0b", "why=it holds NUL"),
    ];
    for (label, why) in cases {
        let checked = refusal(check_label(label).unwrap_err());
        assert!(
            checked.contains("the executor label is not usable") && checked.contains(why),
            "{label:?}: {checked}"
        );
        let made = refusal(ProcessExecutor::labelled(config(dir.path()), label).unwrap_err());
        assert_eq!(made, checked, "{label:?}");
    }
    for label in [&b"a..b/c"[..], b"...", b"a/..b", b"b../c", b".", b"a b/c"] {
        check_label(label).unwrap();
        ProcessExecutor::labelled(config(dir.path()), label).unwrap();
    }
    let mut bad = config(dir.path());
    bad.max_output_bytes = 0;
    let e = refusal(ProcessExecutor::labelled(bad, b"good").unwrap_err());
    assert!(e.contains("the output limit is outside its range"), "{e}");
}

/// Finding F-C1: a jailed executor runs commands confined to its working
/// directory and its jail's paths, and its identity binds the jail.
#[cfg(target_os = "linux")]
#[test]
fn a_jailed_executor_confines_its_commands_and_its_identity_binds_the_jail() {
    use om_harness::{Jail, PROCESS_EXECUTOR_JAIL_SCHEME};
    let dir = TempDir::new("jail");
    let work = dir.path().join("work");
    let tmp = dir.path().join("shell-tmp");
    let host = dir.path().join("host");
    for d in [&work, &tmp, &host] {
        std::fs::create_dir_all(d).unwrap();
    }
    std::fs::write(host.join("fix.txt"), "the answer\n").unwrap();

    let plain = ProcessExecutor::new(config(&work)).unwrap();
    let jailed = ProcessExecutor::new(config(&work))
        .unwrap()
        .jailed(
            Jail::new(vec![], vec![])
                .unwrap()
                .with_tmp(tmp.clone())
                .unwrap(),
        )
        .unwrap();
    assert!(plain.jail().is_none());

    // In the workspace and the granted temporary directory: as before.
    let ok = format!(
        "echo a > a && cat a && echo b > {}/b && cat {}/b",
        tmp.display(),
        tmp.display()
    );
    assert_eq!(run(&plain, &sh(&ok)), run(&jailed, &sh(&ok)));
    // The temporary directory is the command's TMPDIR.
    let (ended, out) = run(
        &jailed,
        &sh("f=$(mktemp) && echo t > $f && cat $f && echo $TMPDIR"),
    );
    assert_eq!(ended, Ended::Exited(0));
    assert_eq!(out, format!("t\n{}\n", tmp.display()).into_bytes());
    assert_eq!(
        run(&jailed, &sh(&ok)),
        (Ended::Exited(0), b"a\nb\n".to_vec())
    );

    // Outside: the plain executor reaches the host file, the jailed one not.
    let peek = sh("cat ../host/fix.txt");
    assert_eq!(
        run(&plain, &peek),
        (Ended::Exited(0), b"the answer\n".to_vec())
    );
    let (ended, out) = run(&jailed, &peek);
    assert_ne!(ended, Ended::Exited(0));
    assert!(out.is_empty());
    let (ended, _) = run(&jailed, &sh("echo edit >> ../host/fix.txt"));
    assert_ne!(ended, Ended::Exited(0));
    assert_eq!(
        std::fs::read_to_string(host.join("fix.txt")).unwrap(),
        "the answer\n"
    );

    // The identity: the scheme, the identity of before, the handled rights,
    // the read paths, then the write paths, a path under the working
    // directory's parent bound relative to it.
    let jail = jailed.jail().unwrap();
    let mut h = Sha256::new();
    h.update(PROCESS_EXECUTOR_JAIL_SCHEME.as_bytes());
    h.update([0u8]);
    h.update(plain.identity().0);
    h.update(jail.handled().to_le_bytes());
    h.update(0u32.to_le_bytes());
    h.update(0u32.to_le_bytes());
    h.update(1u32.to_le_bytes());
    h.update(12u32.to_le_bytes());
    h.update(b"../shell-tmp");
    assert_eq!(jailed.identity(), Digest32(h.finalize().into()));
    assert_ne!(jailed.identity(), plain.identity());

    // Under the label scheme the identity holds no absolute path: the same
    // label in another directory gives the same identity.
    let other = TempDir::new("jail-other");
    let work2 = other.path().join("work");
    let tmp2 = other.path().join("shell-tmp");
    for d in [&work2, &tmp2] {
        std::fs::create_dir_all(d).unwrap();
    }
    let labelled = |w: &std::path::Path, t: &std::path::Path| {
        ProcessExecutor::labelled(config(w), b"slices/a")
            .unwrap()
            .jailed(
                Jail::new(vec![], vec![])
                    .unwrap()
                    .with_tmp(t.to_path_buf())
                    .unwrap(),
            )
            .unwrap()
            .identity()
    };
    assert_eq!(labelled(&work, &tmp), labelled(&work2, &tmp2));

    // Jailed twice is refused.
    let twice = jailed
        .jailed(Jail::new(vec![], vec![]).unwrap())
        .unwrap_err()
        .to_string();
    assert!(twice.contains("already jailed"), "{twice}");
}

/// HARDEN-1 finding H-7: the second jail has its own scheme, which binds
/// the names of what it closes after the first jail's fields, so the first
/// jail keeps its identity and the three jails have three. With the network
/// closed a command reaches no listener, and under every second jail it
/// holds no capability; the first jail is the control for both.
#[test]
fn the_second_jail_has_its_own_identity_and_closes_what_its_names_say() {
    use om_harness::jail::Network;
    use om_harness::{Jail, PROCESS_EXECUTOR_JAIL_SCHEME, PROCESS_EXECUTOR_JAIL_V2_SCHEME};
    let dir = TempDir::new("jail-second");
    let work = dir.path().join("work");
    let tmp = dir.path().join("shell-tmp");
    for d in [&work, &tmp] {
        std::fs::create_dir_all(d).unwrap();
    }
    let jail = || {
        Jail::new(vec![], vec![])
            .unwrap()
            .with_tmp(tmp.clone())
            .unwrap()
    };
    let over = |j: Jail| {
        ProcessExecutor::new(config(&work))
            .unwrap()
            .jailed(j)
            .unwrap()
    };
    let plain = ProcessExecutor::new(config(&work)).unwrap();
    let first = over(jail());
    let open = over(jail().second(Network::Internet).unwrap());
    let closed = over(jail().second(Network::Closed).unwrap());

    // The identity: the scheme, then the first jail's fields, then for the
    // second jail the count of names and each name.
    let identity = |scheme: &str, names: &[&str]| {
        let mut h = Sha256::new();
        h.update(scheme.as_bytes());
        h.update([0u8]);
        h.update(plain.identity().0);
        h.update(first.jail().unwrap().handled().to_le_bytes());
        h.update(0u32.to_le_bytes());
        h.update(0u32.to_le_bytes());
        h.update(1u32.to_le_bytes());
        h.update(12u32.to_le_bytes());
        h.update(b"../shell-tmp");
        if !names.is_empty() {
            h.update((names.len() as u32).to_le_bytes());
            for name in names {
                h.update((name.len() as u32).to_le_bytes());
                h.update(name.as_bytes());
            }
        }
        Digest32(h.finalize().into())
    };
    // The names are written out here, not taken from the jail's constants: a
    // name that changes changes the identity of every run under it, and this
    // is where that shows. Signals and abstract sockets are bound only on a
    // kernel whose Landlock scopes them (version 6), so the name is in the
    // identity exactly where the jail sets the scopes.
    let mut always = vec![
        "om-jail-devices-closed-v1",
        "om-jail-capabilities-dropped-v1",
        "om-jail-descriptors-closed-v1",
        "om-jail-user-namespaces-closed-v1",
        "om-jail-keyrings-closed-v1",
    ];
    let scopes = open.jail().unwrap().scoped() != 0;
    assert_eq!(scopes, open.jail().unwrap().abi() >= 6);
    if scopes {
        always.push("om-jail-signals-and-abstract-sockets-scoped-v1");
    }
    // On a kernel before those scopes the name is in neither list below, so
    // it is held to the jail's own constant here (second review, TS-9).
    assert_eq!(
        om_harness::jail::SCOPED,
        "om-jail-signals-and-abstract-sockets-scoped-v1"
    );
    let mut without_network = always.clone();
    without_network.push("om-jail-network-closed-v2");
    always.push("om-jail-other-than-internet-sockets-closed-v1");
    assert_eq!(open.jail().unwrap().closes(), always);
    assert_eq!(closed.jail().unwrap().closes(), without_network);
    assert_eq!(
        first.identity(),
        identity(PROCESS_EXECUTOR_JAIL_SCHEME, &[])
    );
    assert_eq!(
        open.identity(),
        identity(PROCESS_EXECUTOR_JAIL_V2_SCHEME, &always)
    );
    assert_eq!(
        closed.identity(),
        identity(PROCESS_EXECUTOR_JAIL_V2_SCHEME, &without_network)
    );
    assert_ne!(open.identity(), closed.identity());
    assert_ne!(first.identity(), open.identity());

    // The network: a listener on this machine, reached with the network
    // open under either jail and not reached with it closed.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    // bash, not sh: `/dev/tcp` is bash's own way to open a connection.
    let script = format!("echo hi > /dev/tcp/127.0.0.1/{port} && echo sent");
    let connect = program("/bin/bash", &["-c", &script]);
    let arrived = |wait: Duration| {
        let until = Instant::now() + wait;
        loop {
            match listener.accept() {
                Ok(_) => return true,
                Err(_) if Instant::now() >= until => return false,
                Err(_) => std::thread::sleep(Duration::from_millis(10)),
            }
        }
    };
    for reaching in [&first, &open] {
        assert_eq!(
            run(reaching, &connect),
            (Ended::Exited(0), b"sent\n".to_vec())
        );
        assert!(arrived(Duration::from_secs(5)));
    }
    let (ended, out) = run(&closed, &connect);
    assert_ne!(ended, Ended::Exited(0));
    assert!(out.is_empty());
    assert!(!arrived(Duration::from_millis(300)));

    // The work of a run, and the temporary directory, are as in the first.
    let ok =
        sh("echo a > a && cat a && f=$(mktemp) && echo t > $f && cat $f && echo x > /dev/null");
    for exec in [&first, &open, &closed] {
        assert_eq!(run(exec, &ok), (Ended::Exited(0), b"a\nt\n".to_vec()));
    }
    // No capability in effect under the second jail.
    let effective = sh("grep CapEff /proc/self/status");
    let none = b"CapEff:\t0000000000000000\n".to_vec();
    for exec in [&open, &closed] {
        assert_eq!(run(exec, &effective), (Ended::Exited(0), none.clone()));
    }
    // The control (second review, TS-9): as root the first jail's command
    // keeps what root holds. An ordinary user holds no capability with or
    // without a jail, so there the lines above cannot fail, and the test
    // says that it showed nothing.
    let (ended, held) = run(&first, &effective);
    assert_eq!(ended, Ended::Exited(0));
    // What this process holds decides whether there is a control: uid 0 in
    // a container started with every capability dropped holds none either.
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    // `Uid:` names the real user, then the one the process acts as.
    let acts_as_root = status
        .lines()
        .find_map(|line| line.strip_prefix("Uid:"))
        .is_some_and(|ids| ids.split_whitespace().nth(1) == Some("0"));
    let own = status
        .lines()
        .find(|line| line.starts_with("CapEff:"))
        .map(|line| format!("{line}\n").into_bytes());
    if own.as_ref().is_some_and(|own| *own != none) {
        assert_ne!(
            held, none,
            "the first jail's command holds no capability, and this process holds some"
        );
    } else if acts_as_root {
        eprintln!(
            "NOT CHECKED (machine): the first jail's command keeps capabilities, the control \
             of the second jail's empty set. This process is uid 0 and holds no capability (a \
             container started with every capability dropped), so there is none to keep."
        );
    } else {
        eprintln!(
            "NOT CHECKED (not root): the first jail's command keeps capabilities, the control \
             of the second jail's empty set. Run this test as root to check it \
             (scripts/ci/root_tests.sh)."
        );
    }
}

/// Finding H-04: a supervised call ends what the command left running.
/// Unsupervised, a background writer that let go of stdout outlives the call
/// and writes into the workspace after the call's result is out; supervised,
/// the writer is gone before it can write.
#[test]
fn a_supervised_call_ends_the_background_processes_its_command_started() {
    use om_harness::PROCESS_EXECUTOR_TREE_SCHEME;
    let dir = TempDir::new("tree");
    let budget = Budget {
        tool_calls: 1,
        wall_millis: 3_000,
    };
    // A descendant that lets go of stdout and writes a file after 1 s.
    let script = "(sleep 1; echo late > late.txt) >/dev/null & echo started";

    let plain = executor(dir.path());
    let done = plain.execute(&sh(script), &budget).unwrap();
    assert_eq!(done.ended, Ended::Exited(0));
    assert!(!dir.path().join("late.txt").exists());
    std::thread::sleep(Duration::from_millis(1_500));
    assert!(
        dir.path().join("late.txt").exists(),
        "the unsupervised writer wrote after its call ended"
    );
    std::fs::remove_file(dir.path().join("late.txt")).unwrap();

    let supervised = executor(dir.path()).supervised().unwrap();
    let t = Instant::now();
    let done = supervised.execute(&sh(script), &budget).unwrap();
    assert_eq!(
        (done.ended, done.output),
        (Ended::Exited(0), b"started\n".to_vec())
    );
    assert!(
        t.elapsed() < Duration::from_millis(1_000),
        "returned after {:?}",
        t.elapsed()
    );
    std::thread::sleep(Duration::from_millis(1_500));
    assert!(
        !dir.path().join("late.txt").exists(),
        "a descendant of a supervised call wrote after the call ended"
    );

    // A descendant that holds stdout does not hold the call open.
    let t = Instant::now();
    let done = supervised
        .execute(&sh("sleep 30 & echo held"), &budget)
        .unwrap();
    assert_eq!(done.ended, Ended::Exited(0));
    assert!(
        t.elapsed() < Duration::from_millis(1_000),
        "{:?}",
        t.elapsed()
    );

    // At the deadline the whole tree goes, not only the shell.
    let short = Budget {
        tool_calls: 1,
        wall_millis: 200,
    };
    let done = supervised
        .execute(&sh("(sleep 1; echo late > late2.txt) & sleep 10"), &short)
        .unwrap();
    assert_eq!(done.ended, Ended::TimedOut);
    std::thread::sleep(Duration::from_millis(1_500));
    assert!(!dir.path().join("late2.txt").exists());

    // The identity: the tree scheme over the identity before.
    let mut h = Sha256::new();
    h.update(PROCESS_EXECUTOR_TREE_SCHEME.as_bytes());
    h.update([0u8]);
    h.update(plain.identity().0);
    assert_eq!(supervised.identity(), Digest32(h.finalize().into()));
    assert!(supervised.is_supervised() && !plain.is_supervised());
    let twice = supervised.supervised().unwrap_err().to_string();
    assert!(twice.contains("already supervised"), "{twice}");
}
