//! The second jail against what a command of the first could still do
//! (HARDEN-1 finding H-7, 2026-12-24): open a socket, set up io_uring, open
//! the tunnel device and the kernel log, make a device node, and keep the
//! capabilities of the process that started it. Each refusal has its
//! control: the same command under a jail that does not close that door.
//!
//! Provenance: written in this repository (2026-12-24). No source file is
//! carried. The 93-byte i386 program is assembled here by hand from the ELF
//! specification: one header, one segment, `exit(0)` through `int 0x80`.

#![cfg(target_os = "linux")]

use om_jail::{
    access, confine, Jail, Network, CAPABILITIES_DROPPED, DEVICES_CLOSED, DEVICE_FILES,
    NETWORK_CLOSED,
};
use std::fs;
use std::io::Read;
use std::net::TcpListener;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn fresh(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("om-jail-second-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("work")).unwrap();
    fs::create_dir_all(dir.join("tmp")).unwrap();
    dir
}

fn first() -> Jail {
    Jail::new(vec![], vec![]).unwrap()
}

fn second(network: Network) -> Jail {
    first().second(network).unwrap()
}

/// Whether these tests run as root: only then does a capability or a device
/// node mean anything, so only then do the first jail's controls hold.
fn root() -> bool {
    fs::metadata("/proc/self").unwrap().uid() == 0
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
    // As the executor does: the jail's temporary directory is TMPDIR.
    if let Some(tmp) = jail.tmp() {
        cmd.env("TMPDIR", tmp);
    }
    confine(&mut cmd, &ruleset);
    let out = cmd.output().unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
    )
}

/// What one connection to `listener` sent, if one arrives within `wait`.
fn received(listener: &TcpListener, wait: Duration) -> Option<String> {
    let until = Instant::now() + wait;
    loop {
        match listener.accept() {
            Ok((mut stream, _)) => {
                stream.set_nonblocking(false).unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                let mut got = String::new();
                let _ = stream.read_to_string(&mut got);
                return Some(got);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if Instant::now() >= until {
                    return None;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => panic!("accept: {e}"),
        }
    }
}

const SOCKETS: &str = r#"
import socket
for name, family, kind in [
    ("inet-stream", socket.AF_INET, socket.SOCK_STREAM),
    ("inet-dgram", socket.AF_INET, socket.SOCK_DGRAM),
    ("inet6-stream", socket.AF_INET6, socket.SOCK_STREAM),
    ("unix-stream", socket.AF_UNIX, socket.SOCK_STREAM),
    ("unix-dgram", socket.AF_UNIX, socket.SOCK_DGRAM),
    ("netlink", socket.AF_NETLINK, socket.SOCK_RAW),
    ("packet", socket.AF_PACKET, socket.SOCK_RAW),
]:
    try:
        socket.socket(family, kind).close()
        print(name, "open")
    except OSError as e:
        print(name, e.errno)
a, b = socket.socketpair()
a.sendall(b"x")
print("pair", b.recv(1).decode())
"#;

/// `io_uring_setup` has the same number, 425, on x86_64 and aarch64.
const URING: &str = r#"
import ctypes
libc = ctypes.CDLL(None, use_errno=True)
params = ctypes.create_string_buffer(120)
made = libc.syscall(425, 4, params)
print("uring", "made" if made >= 0 else ctypes.get_errno())
"#;

#[test]
fn the_names_of_what_a_jail_closes_and_a_second_call_refused() {
    assert!(first().closes().is_empty());
    assert_eq!(first().network(), Network::Open);
    let open = second(Network::Open);
    assert_eq!(open.closes(), [DEVICES_CLOSED, CAPABILITIES_DROPPED]);
    assert_eq!(open.network(), Network::Open);
    let closed = second(Network::Closed);
    assert_eq!(
        closed.closes(),
        [DEVICES_CLOSED, CAPABILITIES_DROPPED, NETWORK_CLOSED]
    );
    assert_eq!(closed.network(), Network::Closed);
    assert_ne!(open, closed);
    let twice = closed.second(Network::Open).unwrap_err();
    assert!(twice.contains("already the second jail"), "{twice}");
}

#[test]
fn the_work_of_a_run_is_as_before() {
    let root = fresh("work");
    let jail = second(Network::Closed).with_tmp(root.join("tmp")).unwrap();
    fs::write(root.join("work").join("pair.py"), SOCKETS).unwrap();
    // Files, directories, programs, pipes, the granted devices, the standard
    // streams by their `/dev` names, a temporary file, a child process, and
    // a socket pair between two ends of one process.
    let script = "echo hi > a.txt && mkdir d && cp a.txt d/b.txt && cat d/b.txt && rm -r d \
        && echo x > /dev/null && head -c 4 /dev/urandom | wc -c && head -c 2 /dev/zero | wc -c \
        && echo out > /dev/stdout && chmod +x a.txt && f=$(mktemp) && echo t > $f && cat $f \
        && python3 -c 'import subprocess; print(subprocess.run([\"echo\", \"child\"], capture_output=True).stdout.decode().strip())' \
        && python3 pair.py | tail -1";
    let (code, out) = run(&jail, &root, script);
    assert_eq!(code, 0, "{out}");
    assert_eq!(out, "hi\n4\n2\nout\nt\nchild\npair x\n");
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_closed_network_opens_no_socket_and_no_io_uring() {
    let root = fresh("net");
    let work = root.join("work");
    fs::write(work.join("sockets.py"), SOCKETS).unwrap();
    fs::write(work.join("uring.py"), URING).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let connect = format!("echo hi > /dev/tcp/127.0.0.1/{port}");

    // The control: both jails with an open network reach the listener.
    for open in [first(), second(Network::Open)] {
        let (code, out) = run(&open, &root, &connect);
        assert_eq!(code, 0, "an open network did not connect: {out}");
        assert_eq!(
            received(&listener, Duration::from_secs(5)).as_deref(),
            Some("hi\n")
        );
        let (_, out) = run(&open, &root, "python3 sockets.py");
        for line in ["inet-stream open", "inet-dgram open", "unix-stream open"] {
            assert!(out.lines().any(|l| l == line), "{line} missing in:\n{out}");
        }
    }

    // Closed: the connection is never made, every family is refused with
    // EACCES (13), io_uring with EPERM (1), and the pair still works.
    let closed = second(Network::Closed);
    let (code, out) = run(&closed, &root, &connect);
    assert_ne!(code, 0, "a closed network connected: {out}");
    assert_eq!(received(&listener, Duration::from_millis(300)), None);
    let (code, out) = run(&closed, &root, "python3 sockets.py");
    assert_eq!(code, 0, "{out}");
    assert_eq!(
        out,
        "inet-stream 13\ninet-dgram 13\ninet6-stream 13\nunix-stream 13\nunix-dgram 13\n\
         netlink 13\npacket 13\npair x\n"
    );
    let (code, out) = run(&closed, &root, "python3 uring.py");
    assert_eq!((code, out.as_str()), (0, "uring 1\n"));
    // What the open jail gets is the machine's own answer; shown, not held.
    let (_, out) = run(&second(Network::Open), &root, "python3 uring.py");
    println!("io_uring_setup with the network open: {}", out.trim());

    // The filter shows in the process's own status; the open jail has none.
    let (_, out) = run(&closed, &root, "grep -E '^Seccomp:' /proc/self/status");
    assert_eq!(out.trim(), "Seccomp:\t2");
    let (_, out) = run(
        &second(Network::Open),
        &root,
        "grep -E '^Seccomp:' /proc/self/status",
    );
    assert_eq!(out.trim(), "Seccomp:\t0");
    fs::remove_dir_all(&root).unwrap();
}

/// A call through another architecture's table: on x86_64, `int 0x80` enters
/// the i386 table, where `socket` has another number, so a rule on numbers
/// would not hold. The filter ends such a process. The program is 93 bytes:
/// `xor ebx, ebx; mov eax, 1; int 0x80`, which is `exit(0)`.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_call_of_another_architecture_ends_the_process() {
    use std::os::unix::fs::PermissionsExt;
    #[rustfmt::skip]
    const EXIT_I386: [u8; 93] = [
        0x7f, b'E', b'L', b'F', 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 32-bit, little-endian
        2, 0, 3, 0, 1, 0, 0, 0,             // executable, EM_386, version 1
        0x54, 0x80, 0x04, 0x08,             // entry 0x08048054
        0x34, 0, 0, 0, 0, 0, 0, 0,          // program headers at 52, no sections
        0, 0, 0, 0, 0x34, 0, 0x20, 0,       // flags, header 52 bytes, segment entry 32
        1, 0, 0, 0, 0, 0, 0, 0,             // one segment, no section entries
        1, 0, 0, 0, 0, 0, 0, 0,             // PT_LOAD at offset 0
        0x00, 0x80, 0x04, 0x08, 0x00, 0x80, 0x04, 0x08, // at 0x08048000
        0x5d, 0, 0, 0, 0x5d, 0, 0, 0,       // 93 bytes in the file and in memory
        5, 0, 0, 0, 0x00, 0x10, 0, 0,       // read and execute, page aligned
        0x31, 0xdb, 0xb8, 1, 0, 0, 0, 0xcd, 0x80,
    ];
    let root = fresh("arch");
    let program = root.join("work").join("exit-i386");
    fs::write(&program, EXIT_I386).unwrap();
    fs::set_permissions(&program, fs::Permissions::from_mode(0o755)).unwrap();

    let (_, control) = run(&second(Network::Open), &root, "./exit-i386; echo $?");
    if control.trim() != "0" {
        // A kernel without i386 emulation runs no such program at all, so
        // there is no foreign call to refuse.
        println!("not checked: this kernel does not run an i386 program (status {control:?})");
        fs::remove_dir_all(&root).unwrap();
        return;
    }
    // 159 = 128 + SIGSYS (31): ended by the filter, not exited.
    let (_, out) = run(&second(Network::Closed), &root, "./exit-i386; echo $?");
    assert_eq!(out.trim(), "159");
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn no_device_node_and_only_the_named_devices() {
    let root = fresh("dev");
    let work = root.join("work");
    for network in [Network::Open, Network::Closed] {
        let jail = second(network);
        let rules = jail.rules(&work);
        // No rule grants making a device node, none grants `/dev` itself,
        // and every named device that exists has its rule.
        for (path, rights) in &rules {
            assert_eq!(
                rights & (access::MAKE_CHAR | access::MAKE_BLOCK),
                0,
                "{}",
                path.display()
            );
            assert_ne!(path, Path::new("/dev"));
            assert!(
                !path.starts_with("/dev") || DEVICE_FILES.iter().any(|d| path == Path::new(d)),
                "{}",
                path.display()
            );
        }
        for device in ["/dev/null", "/dev/urandom"] {
            assert!(
                rules.iter().any(|(p, r)| p == Path::new(device)
                    && r & access::READ_FILE != 0
                    && r & access::WRITE_FILE != 0),
                "{device}"
            );
        }
        // The working directory keeps every other right.
        assert_eq!(
            rules[0].1,
            jail.handled() & !(access::MAKE_CHAR | access::MAKE_BLOCK)
        );

        let (_, _) = run(&jail, &root, "mknod node c 1 3");
        assert!(!work.join("node").exists(), "made a device node");
        for script in [
            "ls /dev",
            "python3 -c \"import os; os.open('/dev/kmsg', os.O_WRONLY)\"",
            "python3 -c \"import os; os.open('/dev/net/tun', os.O_RDWR)\"",
            "python3 -c \"import os; os.open('/dev/tty', os.O_RDWR)\"",
            "python3 -c \"import os; os.open('/dev/ptmx', os.O_RDWR)\"",
        ] {
            let (code, out) = run(&jail, &root, script);
            assert_ne!(code, 0, "reached a device with: {script}\n{out}");
        }
    }
    // The control, as root: the first jail makes the node and lists `/dev`.
    let (code, _) = run(&first(), &root, "ls /dev > /dev/null");
    assert_eq!(code, 0);
    if self::root() {
        let (code, _) = run(&first(), &root, "mknod node c 1 3");
        assert!(
            code == 0 && work.join("node").exists(),
            "the first jail made no node"
        );
    } else {
        println!("not checked: the first jail's device node, which only root can make");
    }
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn the_command_holds_no_capability() {
    let root_dir = fresh("caps");
    let sets = "grep -E '^Cap(Inh|Prm|Eff|Bnd|Amb):' /proc/self/status";
    let zero = "0000000000000000";
    for network in [Network::Open, Network::Closed] {
        let (code, out) = run(&second(network), &root_dir, sets);
        assert_eq!(code, 0);
        for line in out.lines() {
            let (set, value) = line.split_once('\t').unwrap();
            // A user that is not root cannot empty its bounding set and gets
            // nothing from it: no-new-privileges is set.
            if set == "CapBnd:" && !root() {
                continue;
            }
            assert_eq!(value, zero, "{line}");
        }
        assert_eq!(out.lines().count(), 5, "{out}");
    }
    let (_, out) = run(&first(), &root_dir, sets);
    if root() {
        // The control: as root the first jail's command keeps what root has.
        let effective = out.lines().find(|l| l.starts_with("CapEff:")).unwrap();
        assert_ne!(effective, format!("CapEff:\t{zero}"), "{out}");
    } else {
        println!("not checked: the first jail's capabilities, which only root holds");
    }
    fs::remove_dir_all(&root_dir).unwrap();
}

/// Root without capabilities is held to file modes, so the second jail
/// refuses, as root, a working directory that belongs to another user, and
/// says what to do. The first jail, which keeps root's capabilities, takes it.
#[test]
fn as_root_a_working_directory_of_another_user_is_refused() {
    if !root() {
        println!("not checked: only root can give a directory to another user");
        return;
    }
    let root_dir = fresh("owner");
    let work = root_dir.join("work");
    std::os::unix::fs::chown(&work, Some(12345), None).unwrap();
    let refused = second(Network::Closed).ruleset(&work).unwrap_err();
    assert!(
        refused.contains("belongs to uid 12345") && refused.contains("--jail-v1-shell"),
        "{refused}"
    );
    first().ruleset(&work).unwrap();
    fs::remove_dir_all(&root_dir).unwrap();
}
