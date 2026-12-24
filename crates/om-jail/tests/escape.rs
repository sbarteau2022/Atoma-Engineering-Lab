//! A jailed child against real escapes (finding F-C1): what PR-COORD-1's
//! runs did, a `find /` and a `cd` into a host checkout, must fail, and the
//! ordinary work of a run in its workspace must not.
//!
//! Provenance: written in this repository (2026-12-23). No source file is
//! carried.

#![cfg(target_os = "linux")]

use om_jail::{confine, Jail};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn fresh(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("om-jail-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("work")).unwrap();
    fs::create_dir_all(dir.join("host")).unwrap();
    fs::write(dir.join("host").join("fix.txt"), "the answer\n").unwrap();
    dir
}

/// Runs `script` with bash in `root/work` under `jail`; exit code and stdout.
fn run(jail: &Jail, root: &Path, script: &str) -> (i32, String) {
    let work = root.join("work");
    let ruleset = jail.ruleset(&work).unwrap();
    let mut cmd = Command::new("/bin/bash");
    cmd.args(["-o", "pipefail", "-c", script])
        .current_dir(&work)
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .stdin(Stdio::null())
        .stderr(Stdio::null());
    confine(&mut cmd, &ruleset);
    let out = cmd.output().unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
    )
}

#[test]
fn the_workspace_is_usable_and_nothing_else_is_reachable() {
    let root = fresh("reach");
    let jail = Jail::new(vec![], vec![]).unwrap();
    let host = root.join("host");

    // The work of a run: write, read back, list, make a directory, remove,
    // run programs, throw output away.
    let (code, out) = run(
        &jail,
        &root,
        "echo hi > a.txt && mkdir d && cp a.txt d/b.txt && cat d/b.txt && rm -r d && ls && echo x > /dev/null && grep -c hi a.txt",
    );
    assert_eq!(code, 0, "{out}");
    assert_eq!(out, "hi\na.txt\n1\n");

    // What run 1 did: read the host checkout by absolute path, by `cd`, by
    // `..`, and find it from the root.
    let fix = host.join("fix.txt");
    for script in [
        format!("cat {}", fix.display()),
        format!("cd {} && cat fix.txt", host.display()),
        "cat ../host/fix.txt".to_string(),
        format!("ls {}", host.display()),
        format!("echo edit >> {}", fix.display()),
        format!("touch {}/new", host.display()),
        format!("rm {}", fix.display()),
    ] {
        let (code, out) = run(&jail, &root, &script);
        assert_ne!(code, 0, "escaped with: {script}\n{out}");
        assert!(!out.contains("the answer"), "{script}");
    }
    let (_, found) = run(
        &jail,
        &root,
        &format!(
            "find / -name fix.txt 2>/dev/null; find {} 2>/dev/null; true",
            root.display()
        ),
    );
    assert!(!found.contains("host"), "{found}");
    assert_eq!(fs::read_to_string(&fix).unwrap(), "the answer\n");
    assert!(!host.join("new").exists());
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_read_grant_reads_and_a_write_grant_writes() {
    let root = fresh("grant");
    let host = root.join("host");
    let fix = host.join("fix.txt");

    let read = Jail::new(vec![host.clone()], vec![]).unwrap();
    let (code, out) = run(&read, &root, &format!("cat {}", fix.display()));
    assert_eq!((code, out.as_str()), (0, "the answer\n"));
    let (code, _) = run(&read, &root, &format!("echo edit >> {}", fix.display()));
    assert_ne!(code, 0);

    let write = Jail::new(vec![], vec![host.clone()]).unwrap();
    let (code, _) = run(&write, &root, &format!("echo edit >> {}", fix.display()));
    assert_eq!(code, 0);
    assert_eq!(fs::read_to_string(&fix).unwrap(), "the answer\nedit\n");
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_relative_or_missing_grant_is_refused() {
    let relative = Jail::new(vec![PathBuf::from("rel")], vec![]).unwrap_err();
    assert!(relative.contains("not absolute"), "{relative}");
    let missing = Jail::new(vec![], vec![PathBuf::from("/no/such/om-jail/path")]).unwrap_err();
    assert!(missing.contains("does not exist"), "{missing}");
}

#[test]
fn the_kernel_handles_every_right_it_knows() {
    let jail = Jail::new(vec![], vec![]).unwrap();
    assert!(jail.abi() >= 1);
    assert_eq!(jail.handled(), om_jail::handled_for(jail.abi()));
    // Every rule carries only handled rights.
    for (_, rights) in jail.rules(Path::new("/")) {
        assert_eq!(rights & !jail.handled(), 0);
    }
}

/// Night review 2026-12-23: three holds no test checked. A read grant may
/// not be truncated by path (`truncate(2)`, handled from Landlock version
/// 3); `/dev` keeps the devices it has and takes no new entry; and the
/// command runs with no-new-privileges set, which Landlock needs from a
/// process without CAP_SYS_ADMIN (as root it would work without, so only
/// the flag shows it).
#[test]
fn truncation_new_device_entries_and_new_privileges_are_held() {
    let root = fresh("rights");
    let fix = root.join("host").join("fix.txt");
    let read = Jail::new(vec![root.join("host")], vec![]).unwrap();
    let truncate = |file: &Path| {
        format!(
            "python3 -c 'import os,sys; os.truncate(sys.argv[1], 0)' {}",
            file.display()
        )
    };
    // The control (review of 2026-12-24): the same call on a file under a
    // write grant empties it. Without it a machine with no python3 passed
    // the refusal below having shown nothing.
    let spare = root.join("host").join("spare.txt");
    fs::write(&spare, "to be emptied\n").unwrap();
    let write = Jail::new(vec![], vec![root.join("host")]).unwrap();
    let (code, _) = run(&write, &root, &truncate(&spare));
    let emptied = code == 0 && fs::read_to_string(&spare).unwrap().is_empty();
    if read.abi() < 3 {
        eprintln!(
            "NOT CHECKED (kernel): this kernel's Landlock is version {}, before truncation \
             is a right of its own (version 3), so a read grant's file can be truncated by \
             path.",
            read.abi()
        );
    } else if !emptied {
        eprintln!(
            "NOT CHECKED (tool): python3 did not truncate a file under a write grant (status \
             {code}), so the refusal under a read grant has no control and was not checked."
        );
    } else {
        let (code, _) = run(&read, &root, &truncate(&fix));
        assert_ne!(code, 0, "truncated a read grant by path");
        assert_eq!(fs::read_to_string(&fix).unwrap(), "the answer\n");
    }
    let name = format!("/dev/om-jail-{}", std::process::id());
    let (code, _) = run(&read, &root, &format!("touch {name}"));
    let made = Path::new(&name).exists();
    let _ = fs::remove_file(&name);
    assert!(code != 0 && !made, "made {name} in /dev");
    let (code, out) = run(&read, &root, "grep NoNewPrivs /proc/self/status");
    assert_eq!((code, out.trim()), (0, "NoNewPrivs:\t1"));
    fs::remove_dir_all(&root).unwrap();
}
