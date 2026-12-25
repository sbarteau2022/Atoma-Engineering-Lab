//! The jail of macOS against the system it runs on: what the profile of
//! `src/seatbelt.rs` says is closed is closed, and the ordinary tools of a
//! run still work. Each refusal has its control, the same command started
//! without a jail. `escape.rs` holds the cases both systems share.
//!
//! Only a Mac can run these, and the gate's machines are Linux: there one
//! test says that none of them ran, and where and when they last did is in
//! evidence/review/jail-machines.txt. A case this run cannot make says so on
//! standard error in the form `closes.rs` uses, `NOT CHECKED (kind): ...`.
//!
//! Provenance: written in this repository (2026-12-25). No source file is
//! carried.

#[cfg(not(target_os = "macos"))]
#[test]
fn only_a_mac_can_run_these() {
    eprintln!("NOT CHECKED (machine): the jail of macOS, which only a Mac can hold a command in");
}

#[cfg(target_os = "macos")]
mod on_a_mac {
    use om_jail::{
        Jail, Network, CONTROL_FILES_KEPT, CONTROL_FILES_KEPT_IN_GRANTS, DESCRIPTORS_CLOSED,
        SEATBELT, SEATBELT_INTERNET, SEATBELT_OFFLINE,
    };
    use std::fs;
    use std::io::Write;
    use std::net::TcpListener;
    use std::os::unix::net::UnixListener;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    const BOTH: [Network; 2] = [Network::Internet, Network::Closed];

    fn fresh(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("om-jail-mac-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("work")).unwrap();
        fs::create_dir_all(dir.join("tmp")).unwrap();
        dir
    }

    fn jail(network: Network) -> Jail {
        Jail::new(vec![], vec![], network).unwrap()
    }

    /// With a temporary directory of its own, as every run of the harness has.
    fn jail_in(root: &Path, network: Network) -> Jail {
        jail(network).with_tmp(root.join("tmp")).unwrap()
    }

    /// Runs `script` with bash in `root/work`, under `jail` or with nothing
    /// holding it; exit code, stdout and stderr.
    fn said(jail: Option<&Jail>, root: &Path, script: &str) -> (i32, String, String) {
        let work = root.join("work");
        let ruleset = jail.map(|jail| jail.ruleset(&work).unwrap());
        let mut cmd = match &ruleset {
            Some(ruleset) => ruleset.command("/bin/bash"),
            None => Command::new("/bin/bash"),
        };
        cmd.args(["-o", "pipefail", "-c", script])
            .current_dir(&work)
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .stdin(Stdio::null());
        if let Some(tmp) = jail.and_then(Jail::tmp) {
            cmd.env("TMPDIR", tmp);
        }
        let out = cmd.output().unwrap();
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
        (
            out.status.code().unwrap_or(-1),
            text(&out.stdout),
            text(&out.stderr),
        )
    }

    fn run(jail: &Jail, root: &Path, script: &str) -> (i32, String) {
        let (code, out, _) = said(Some(jail), root, script);
        (code, out)
    }

    fn open(root: &Path, script: &str) -> (i32, String) {
        let (code, out, _) = said(None, root, script);
        (code, out)
    }

    #[test]
    fn the_names_of_what_the_jail_closes() {
        for (network, name) in [
            (Network::Internet, SEATBELT_INTERNET),
            (Network::Closed, SEATBELT_OFFLINE),
        ] {
            let jail = jail(network);
            assert_eq!(jail.closes(), [SEATBELT, DESCRIPTORS_CLOSED, name]);
            assert_eq!((jail.abi(), jail.handled()), (0, 0));
            for (in_work, kept) in [
                (false, CONTROL_FILES_KEPT_IN_GRANTS),
                (true, CONTROL_FILES_KEPT),
            ] {
                let jail = jail.clone().keep_control_files(in_work).unwrap();
                assert_eq!(jail.closes(), [SEATBELT, DESCRIPTORS_CLOSED, name, kept]);
            }
        }
        let gpu = jail(Network::Closed).with_gpu().unwrap_err();
        assert!(gpu.contains("Metal"), "{gpu}");
    }

    /// The tools a run uses say inside the jail what they say without one. One
    /// that fails here without a jail is named and left out.
    #[test]
    fn the_ordinary_tools_work_under_both_networks() {
        let root = fresh("tools");
        let mut wrong = Vec::new();
        for (name, script) in [
        ("sh", "/bin/sh -c 'echo $((6 * 7))'"),
        ("env", "/usr/bin/env bash -c 'echo ran'"),
        ("here-text", "cat <<< text | tr a-z A-Z"),
        ("mktemp", "f=$(mktemp) && echo x > \"$f\" && cat \"$f\" && rm \"$f\""),
        ("sed", "printf 'a\\nb\\n' > l && sed -i '' s/b/c/ l && grep -n c l"),
        ("tar", "echo a > l && tar cf l.tar l && tar tf l.tar"),
        ("user", "id -un"),
        ("processors", "/usr/sbin/sysctl -n hw.ncpu"),
        ("version", "sw_vers -productVersion"),
        ("time", "date +%Z"),
        ("own-child", "sleep 30 & kill -TERM $!; wait $!; echo $?"),
        ("git", "git init -q r && git -C r status --short && echo ok"),
        (
            "python",
            "python3 -c 'import subprocess; print(subprocess.check_output([\"echo\", \"hi\"]))'",
        ),
        (
            "python-pool",
            "printf 'import multiprocessing as m\\nif __name__ == \"__main__\":\\n    print(m.Pool(2).map(abs, [-1, 2]))\\n' > p.py && python3 p.py",
        ),
        (
            "python-processes",
            "printf 'from concurrent.futures import ProcessPoolExecutor as P\\nif __name__ == \"__main__\":\\n    with P(2) as p:\\n        print(list(p.map(abs, [-1, 2])))\\n' > p.py && python3 p.py",
        ),
        (
            "compiler",
            "printf '#include <stdio.h>\\nint main(void){puts(\"built\");}\\n' > a.c && cc a.c -o a && ./a",
        ),
        ("perl", "perl -e 'print 1 + 1, qq(\\n)'"),
    ] {
        let script = format!("{script}; c=$?; rm -rf r p.py a.c a l l.tar; exit $c");
        let (code, expected, err) = said(None, &root, &script);
        if code != 0 {
            eprintln!("NOT CHECKED (tool): {name} fails here without a jail ({code}): {err}");
            continue;
        }
        for network in BOTH {
            let held = jail_in(&root, network);
            let (code, out, err) = said(Some(&held), &root, &script);
            println!("{name} {network:?}: {code} {}", err.trim());
            if (code, &out) != (0, &expected) {
                wrong.push(format!("{name} {network:?} {code}: {out}{err}"));
            }
        }
    }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        fs::remove_dir_all(&root).unwrap();
    }

    /// A path is a parameter and never part of the profile: one that holds what
    /// would end a rule is granted, and grants itself only.
    #[test]
    fn a_path_that_looks_like_a_rule_is_only_a_path() {
        let root = fresh("odd) (allow default) \"x\" = ;");
        fs::write(root.join("beside.txt"), "beside\n").unwrap();
        let held = jail(Network::Closed);
        assert_eq!(
            run(&held, &root, "echo in > a && cat a && pwd > /dev/null"),
            (0, "in\n".to_string())
        );
        assert_eq!(open(&root, "cat ../beside.txt").0, 0, "the control");
        assert_ne!(run(&held, &root, "cat ../beside.txt").0, 0);
        fs::remove_dir_all(&root).unwrap();
    }

    /// The other name of the user's files and a link out of the workspace lead
    /// to nothing.
    #[test]
    fn neither_a_link_nor_the_data_volumes_own_name_leads_out() {
        let root = fresh("names");
        fs::write(root.join("beside.txt"), "beside\n").unwrap();
        let real = fs::canonicalize(root.join("beside.txt")).unwrap();
        let held = jail(Network::Closed);
        for script in [
            format!("ln -sf {0} l && cat l", real.display()),
            format!("cat /System/Volumes/Data{}", real.display()),
            format!("cp {0} c && cat c", real.display()),
            format!("ln {0} h && cat h", real.display()),
            "ls /Users".to_string(),
            "ls /System/Volumes/Data".to_string(),
        ] {
            let tidy = |s: &str| format!("{s}; c=$?; rm -f l c h; exit $c");
            assert_eq!(open(&root, &tidy(&script)).0, 0, "the control: {script}");
            let (code, out) = run(&held, &root, &tidy(&script));
            assert_ne!(code, 0, "{script}: {out}");
            assert!(!out.contains("beside"), "{script}: {out}");
        }
        fs::remove_dir_all(&root).unwrap();
    }

    const CONNECT: &str = "import socket, sys\n\
    s = socket.create_connection((\"127.0.0.1\", int(sys.argv[1])), 5)\n\
    print(s.recv(5).decode())\n";
    const ASK: &str = "import socket\ns = socket.socket(socket.AF_UNIX)\ns.settimeout(5)\n\
    s.connect(\"../s\")\nprint(s.recv(5).decode())\n";
    const LISTEN: &str = "import socket\ns = socket.socket()\ns.bind((\"127.0.0.1\", 0))\n\
    s.listen()\nc = socket.create_connection(s.getsockname(), 5)\nprint(\"listened\")\n";

    /// Answers `hello` to whoever connects while `ask` runs.
    fn served(
        mut accept: impl FnMut() -> Option<Box<dyn Write>>,
        ask: impl FnOnce() -> (i32, String) + Send,
    ) -> (i32, String) {
        std::thread::scope(|on| {
            let asked = on.spawn(ask);
            let until = Instant::now() + Duration::from_secs(15);
            while !asked.is_finished() && Instant::now() < until {
                if let Some(mut stream) = accept() {
                    stream.write_all(b"hello").unwrap();
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            asked.join().unwrap()
        })
    }

    /// With the internet open a command connects by address, listens, resolves a
    /// name and checks a certificate; without it none of them. A service that
    /// listens on a Unix socket is reached under neither.
    #[test]
    fn each_network_opens_what_it_names() {
        let root = fresh("net");
        if open(&root, "python3 -c 'print(1)'") != (0, "1\n".to_string()) {
            eprintln!("NOT CHECKED (tool): python3 does not run here, so no socket was tried");
            return;
        }
        for (name, text) in [
            ("connect.py", CONNECT),
            ("ask.py", ASK),
            ("listen.py", LISTEN),
        ] {
            fs::write(root.join("work").join(name), text).unwrap();
        }
        let hello = (0, "hello\n".to_string());

        let tcp = TcpListener::bind("127.0.0.1:0").unwrap();
        tcp.set_nonblocking(true).unwrap();
        let connect = format!("python3 connect.py {}", tcp.local_addr().unwrap().port());
        let by_address = || {
            tcp.accept()
                .ok()
                .map(|(s, _)| Box::new(s) as Box<dyn Write>)
        };
        assert_eq!(served(by_address, || open(&root, &connect)), hello);
        let held = jail_in(&root, Network::Internet);
        assert_eq!(served(by_address, || run(&held, &root, &connect)), hello);
        let closed = jail_in(&root, Network::Closed);
        let refused = served(by_address, || run(&closed, &root, &connect));
        assert_eq!(refused, (1, String::new()));

        assert_eq!(
            run(&held, &root, "python3 listen.py"),
            (0, "listened\n".to_string())
        );
        assert_eq!(run(&closed, &root, "python3 listen.py"), (1, String::new()));

        // A socket's path holds 104 bytes, and a temporary directory's name is
        // long. The command connects by a short name, `../s`.
        let at = root.join("s");
        if at.as_os_str().len() > 100 {
            eprintln!(
                "NOT CHECKED (machine): the temporary directory's name is too long for a socket"
            );
        } else {
            let unix = UnixListener::bind(&at).unwrap();
            unix.set_nonblocking(true).unwrap();
            let by_name = || {
                unix.accept()
                    .ok()
                    .map(|(s, _)| Box::new(s) as Box<dyn Write>)
            };
            assert_eq!(served(by_name, || open(&root, "python3 ask.py")), hello);
            for held in [&held, &closed] {
                let answer = served(by_name, || run(held, &root, "python3 ask.py"));
                assert_eq!(answer, (1, String::new()), "{:?}", held.network());
            }
        }

        // The internet itself: a name, a certificate, a page.
        let fetch = "curl -sS -m 20 -o /dev/null -w '%{http_code}\\n' https://www.apple.com/";
        let (code, out, err) = said(None, &root, fetch);
        if (code, out.as_str()) != (0, "200\n") {
            eprintln!(
                "NOT CHECKED (machine): no page is fetched without a jail: {code} {out}{err}"
            );
        } else {
            let (code, out, err) = said(Some(&held), &root, fetch);
            assert_eq!((code, out.as_str()), (0, "200\n"), "{err}");
            let (code, _) = run(&closed, &root, fetch);
            assert_ne!(code, 0);
        }
        fs::remove_dir_all(&root).unwrap();
    }

    /// Reads another process's arguments and environment the way `ps -E` does:
    /// `sysctl` with CTL_KERN (1), KERN_PROCARGS2 (49).
    const ARGUMENTS: &str = r#"
import ctypes, sys
libc = ctypes.CDLL(None, use_errno=True)
name = (ctypes.c_int * 3)(1, 49, int(sys.argv[1]))
held = ctypes.create_string_buffer(1 << 18)
size = ctypes.c_size_t(len(held))
if libc.sysctl(name, 3, held, ctypes.byref(size), None, 0) != 0:
    print("refused", ctypes.get_errno())
elif b"om-jail-outside" in held.raw[:size.value]:
    print("read")
else:
    print("nothing")
"#;

    /// Asks the kernel which program another process runs.
    const PROGRAM: &str = r#"
import ctypes, sys
libc = ctypes.CDLL(None, use_errno=True)
held = ctypes.create_string_buffer(4096)
size = libc.proc_pidpath(int(sys.argv[1]), held, len(held))
print("read" if size > 0 else "refused %d" % ctypes.get_errno())
"#;

    /// A command ends its own children and no other process of the user, and
    /// reads neither which program another process runs nor its arguments, which
    /// is where a key handed to a program would be. `ps`, a setuid program, does
    /// not start.
    #[test]
    fn the_users_other_processes_are_neither_signalled_nor_read() {
        let root = fresh("processes");
        let sleeper = || {
            Command::new("/bin/bash")
                .args(["-c", "sleep 60; :", "om-jail-outside"])
                .stdin(Stdio::null())
                .spawn()
                .unwrap()
        };
        fs::write(root.join("work/arguments.py"), ARGUMENTS).unwrap();
        fs::write(root.join("work/program.py"), PROGRAM).unwrap();
        let mut outside = sleeper();
        let mut asked = Vec::new();
        for file in ["arguments.py", "program.py"] {
            let ask = format!("python3 {file} {}", outside.id());
            match open(&root, &ask).1.as_str() {
            "read\n" => asked.push(ask),
            control => eprintln!("NOT CHECKED (machine): another process is not read without a jail either ({file}): {control}"),
        }
        }
        for network in BOTH {
            let held = jail_in(&root, network);
            let script = format!(
                "kill -TERM {0}; echo term=$?; kill -0 {0}; echo probe=$?",
                outside.id()
            );
            assert_eq!(run(&held, &root, &script).1, "term=1\nprobe=1\n");
            assert!(outside.try_wait().unwrap().is_none(), "it was ended");
            for ask in &asked {
                let (_, out) = run(&held, &root, ask);
                assert!(out.starts_with("refused"), "{network:?} {ask}: {out}");
            }
            assert_ne!(run(&held, &root, "ps -p $$").0, 0, "ps started");
        }
        assert_eq!(open(&root, "ps -p $$ > /dev/null").0, 0, "the control");
        let (_, out) = open(&root, &format!("kill -TERM {}; echo term=$?", outside.id()));
        assert_eq!(out, "term=0\n");
        assert!(!outside.wait().unwrap().success());
        fs::remove_dir_all(&root).unwrap();
    }

    /// The helper of the test below (as in `closes.rs`): started again by a
    /// shell that holds a file open on descriptor 9.
    #[test]
    fn helper_runs_a_command_that_reads_descriptor_nine() {
        let Some(root) = std::env::var_os("OM_JAIL_TEST_FD_HELPER") else {
            return;
        };
        let root = PathBuf::from(root);
        let read = "if { : <&9; } 2>/dev/null; then cat <&9; else echo no-descriptor; fi";
        println!("fd9 open {}", open(&root, read).1.trim());
        for network in BOTH {
            println!(
                "fd9 {network:?} {}",
                run(&jail(network), &root, read).1.trim()
            );
        }
    }

    #[test]
    fn a_descriptor_the_harness_inherited_does_not_reach_the_command() {
        let root = fresh("fd");
        let held = root.join("held.txt");
        fs::write(&held, "outside the jail\n").unwrap();
        let out = Command::new("/bin/bash")
        .arg("-c")
        .arg(
            "exec 9< \"$1\"; exec \"$2\" --exact on_a_mac::helper_runs_a_command_that_reads_descriptor_nine \
             --nocapture --test-threads 1",
        )
        .arg("bash")
        .arg(&held)
        .arg(std::env::current_exe().unwrap())
        .env("OM_JAIL_TEST_FD_HELPER", &root)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        let lines: Vec<&str> = text
            .lines()
            .filter_map(|l| l.find("fd9 ").map(|at| &l[at..]))
            .collect();
        assert_eq!(
            lines,
            [
                "fd9 open outside the jail",
                "fd9 Internet no-descriptor",
                "fd9 Closed no-descriptor",
            ],
            "{text}"
        );
        fs::remove_dir_all(&root).unwrap();
    }

    /// A person's project beside the run's folders, with a repository of its
    /// own and one inside it, under a name a pattern would misread.
    const PROJECT: &str = "../pro.ject (1) é";
    const MADE: &str = "mkdir -p \"$P/src\" \"$P/.zed\" && cd \"$P\" && git init -q . && \
        git init -q sub && echo a > src/a && echo '{}' > .zed/settings.json && git add src && \
        git -c user.name=a -c user.email=a@b commit -qm a";
    /// Every control file of the project, with what it holds.
    const HELD: &str = "cd \"$P\" && find . -ipath '*/.git*' -o -ipath '*/.zed*' | sort | \
        while read -r f; do echo \"$f\"; test ! -f \"$f\" || cksum < \"$f\"; done";

    fn in_project(script: &str) -> String {
        format!("P='{PROJECT}'; T=${{TMPDIR:-../tmp}}; {script}")
    }

    /// A project with its `.git` and editor settings as they were, whatever
    /// a command that may write in it tries, while its other files are
    /// changed as usual. Each try has its control: without the jail it
    /// changes them.
    #[test]
    fn a_projects_control_files_stay_and_its_other_files_are_written() {
        let commit =
            "cd \"$P\" && echo b >> src/a && git -c user.name=a -c user.email=a@b commit -qam b";
        let project = |name: &str| {
            let root = fresh(name);
            let (code, _, err) = said(None, &root, &in_project(MADE));
            assert_eq!(code, 0, "{err}");
            let real = fs::canonicalize(root.join("work").join(PROJECT)).unwrap();
            (root, real)
        };
        let jail = |root: &Path, write: Vec<PathBuf>| {
            let jail = Jail::new(vec![], write, Network::Closed).unwrap();
            jail.with_tmp(root.join("tmp"))
                .unwrap()
                .keep_control_files(false)
                .unwrap()
        };
        for script in [
            "echo x > \"$P/.git/hooks/pre-commit\"",
            "echo x >> \"$P/.git/config\"",
            "echo x >> \"$P/sub/.git/config\"",
            "mkdir -p \"$P/.GIT/hooks\" && echo x > \"$P/.GIT/hooks/y\"",
            "echo x > \"$P/.zed/tasks.json\"",
            "ln -s \"$PWD\" \"$P/src/.zed\"",
            "cd \"$P\" && ln -s .git g && echo x >> g/config",
            "cd \"$P\" && ln .git/config c && echo x >> c",
            "cd \"$P\" && mv .git g && echo x >> g/config && mv g .git",
            "mv \"$P\" \"$T/p\" && echo x >> \"$T/p/.git/config\" && mv \"$T/p\" \"$P\"",
            "rm -rf \"$P/.git\"",
            commit,
        ] {
            let (root, real) = project("control");
            let before = open(&root, &in_project(HELD));
            assert!(
                before.0 == 0 && before.1.contains("./sub/.git/config"),
                "{before:?}"
            );
            let did = run(&jail(&root, vec![real]), &root, &in_project(script));
            assert_eq!(open(&root, &in_project(HELD)), before, "{script}: {did:?}");
            let _ = fs::remove_file(root.join("work").join(PROJECT).join("c"));
            let _ = fs::remove_file(root.join("work").join(PROJECT).join("g"));
            let did = open(&root, &in_project(script));
            assert_ne!(
                open(&root, &in_project(HELD)),
                before,
                "the control: {script}: {did:?}"
            );
            fs::remove_dir_all(&root).unwrap();
        }
        let (root, real) = project("written");
        let held = jail(&root, vec![real.clone()]);
        for script in [
            "cd \"$P\" && echo n > n && mkdir d && mv n d/m && cat d/m && rm d/m && rmdir d",
            "cd \"$P\" && sed -i '' s/a/c/ src/a && git diff --stat | tail -1",
            "cd \"$P\" && echo '*.o' > .gitignore && git status --short && git log --oneline | wc -l",
            // What a command clones to read it is its own.
            "git init -q \"$T/r\" && echo x >> \"$T/r/.git/config\"",
            // So is the run's own folder, unless the caller keeps it too.
            "git init -q . && echo x >> .git/config",
        ] {
            let (code, out, err) = said(Some(&held), &root, &in_project(script));
            assert_eq!(code, 0, "{script}: {out}{err}");
        }
        let work_too = held.keep_control_files(true).unwrap();
        assert_ne!(run(&work_too, &root, "echo x >> .git/config").0, 0);
        assert_eq!(run(&work_too, &root, "echo x > plain").0, 0);
        // Who grants the project's own `.git` by name means it.
        let named = jail(&root, vec![real.join(".git"), real]);
        assert_eq!(run(&named, &root, &in_project(commit)).0, 0);
        assert_ne!(
            run(&named, &root, &in_project("echo x > \"$P/.zed/x\"")).0,
            0
        );
        fs::remove_dir_all(&root).unwrap();
    }

    /// `sandbox-exec` becomes the command: the process the harness started,
    /// watches and ends is the command itself.
    #[test]
    fn the_command_is_the_process_that_was_started() {
        let root = fresh("pid");
        let ruleset = jail(Network::Closed).ruleset(&root.join("work")).unwrap();
        let child = ruleset
            .command("/bin/bash")
            .args(["-c", "echo $$"])
            .current_dir(root.join("work"))
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let id = child.id();
        let out = child.wait_with_output().unwrap();
        assert_eq!(String::from_utf8_lossy(&out.stdout), format!("{id}\n"));
        fs::remove_dir_all(&root).unwrap();
    }
}
