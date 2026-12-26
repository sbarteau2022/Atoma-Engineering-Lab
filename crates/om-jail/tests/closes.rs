//! What a jail closes beyond its paths (HARDEN-1 finding H-7, 2026-12-24): a
//! command held by paths alone could still open a socket, set up io_uring,
//! open the tunnel device and the kernel log, make a device node, and keep
//! the capabilities of the process that started it. Each refusal has its
//! control: the same command started without a jail, or the same call with
//! the one thing it is refused for put right.
//!
//! The independent review of that packet (2026-12-24) showed more that was
//! left open, and each has its test and control here too: a datagram socket
//! pair that sends to any Unix datagram socket by name, a new user namespace
//! with every capability inside it, the account's kernel keyrings,
//! descriptors the harness inherited, a granted path that opens every
//! device, signals and abstract sockets outside the jail, and a working
//! directory root's command could not use.
//!
//! The second review (2026-12-24) added: joining a namespace (`setns`), the
//! namespace flag of `clone` and `request_key` run against a kernel, a
//! socket pair of another family, a root process whose bounding set is
//! empty already, a control for each device a command cannot open, and a
//! control for the call of another architecture that is one (JC-1 to JC-5,
//! TS-1, TS-8, TS-10).
//!
//! From 2026-12-24 the internet is open by default (the owner's decision) and
//! the machine's own services are not: with [`Network::Internet`] a command
//! makes IPv4 and IPv6 sockets, the kernel's routing socket and no other, and
//! what the closed network refuses of socket pairs and io_uring is refused
//! under both.
//!
//! A case this run cannot make says so on standard error in one form,
//! `NOT CHECKED (kind): ...`, so that a green run is not read as that case
//! having passed. The kinds: `not root` (run it as root), `kernel` (this
//! kernel lacks what the case needs), `machine` (this machine does not
//! allow what the control needs), `tool` (a program is missing).
//! `scripts/ci/root_tests.sh` lists every such line and fails on `not root`.
//!
//! Provenance: written in this repository (2026-12-24). No source file is
//! carried. The 93-byte i386 program is assembled here by hand from the ELF
//! specification: one header, one segment, `exit(0)` through `int 0x80`.

#![cfg(target_os = "linux")]

use om_jail::{
    access, scope, Jail, Network, ADMINISTRATION_CLOSED, CAPABILITIES_DROPPED, DESCRIPTORS_CLOSED,
    DEVICES_CLOSED, DEVICES_CLOSED_BUT_GPU, DEVICE_FILES, KEYRINGS_CLOSED, NAMESPACES_CLOSED,
    NETWORK_CLOSED, NETWORK_CLOSED_BUT_GPU, OTHER_SOCKETS_CLOSED, OTHER_SOCKETS_CLOSED_BUT_GPU,
    SCOPED, SEATBELT, SEATBELT_INTERNET, SEATBELT_OFFLINE,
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

fn jail(network: Network) -> Jail {
    Jail::new(vec![], vec![], network).unwrap()
}

/// Whether these tests run as root with root's capabilities: only then does
/// a capability or a device node mean anything, so only then do those
/// controls hold. A process that is uid 0 and holds no capability (a
/// container started with every capability dropped) cannot make those
/// cases: it says so once, and each case then says that it was not checked.
fn root() -> bool {
    static SAID: std::sync::Once = std::sync::Once::new();
    if fs::metadata("/proc/self").unwrap().uid() != 0 {
        return false;
    }
    let held = fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            let line = status.lines().find_map(|l| l.strip_prefix("CapEff:"))?;
            u64::from_str_radix(line.trim(), 16).ok()
        })
        .unwrap_or(0);
    if held == 0 {
        SAID.call_once(|| {
            eprintln!(
                "NOT CHECKED (machine): this process is uid 0 and holds no capability (a \
                 container started with every capability dropped), so the cases that need \
                 root's capabilities are not made here; each says so below."
            );
        });
    }
    held != 0
}

/// Runs `script` with bash in `root/work` under `jail`; exit code and stdout.
fn run(jail: &Jail, root: &Path, script: &str) -> (i32, String) {
    start(Some(jail), root, script)
}

/// The control: the same command with nothing holding it.
fn open(root: &Path, script: &str) -> (i32, String) {
    start(None, root, script)
}

fn start(jail: Option<&Jail>, root: &Path, script: &str) -> (i32, String) {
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
        .stdin(Stdio::null())
        .stderr(Stdio::null());
    // As the executor does: the jail's temporary directory is TMPDIR.
    if let Some(tmp) = jail.and_then(Jail::tmp) {
        cmd.env("TMPDIR", tmp);
    }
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
for name, family, kind, protocol in [
    ("inet-stream", socket.AF_INET, socket.SOCK_STREAM, 0),
    ("inet-dgram", socket.AF_INET, socket.SOCK_DGRAM, 0),
    ("inet6-stream", socket.AF_INET6, socket.SOCK_STREAM, 0),
    ("route", socket.AF_NETLINK, socket.SOCK_RAW, 0),
    ("unix-stream", socket.AF_UNIX, socket.SOCK_STREAM, 0),
    ("unix-dgram", socket.AF_UNIX, socket.SOCK_DGRAM, 0),
    ("uevent", socket.AF_NETLINK, socket.SOCK_RAW, 15),
    ("packet", socket.AF_PACKET, socket.SOCK_RAW, 0),
    ("vsock", 40, socket.SOCK_STREAM, 0),
]:
    try:
        socket.socket(family, kind, protocol).close()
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
fn the_names_of_what_a_jail_closes() {
    // Always closed, then the scopes on a kernel that has them, then the
    // name of its network.
    let mut always = vec![
        DEVICES_CLOSED,
        CAPABILITIES_DROPPED,
        DESCRIPTORS_CLOSED,
        NAMESPACES_CLOSED,
        KEYRINGS_CLOSED,
        ADMINISTRATION_CLOSED,
    ];
    let open = jail(Network::Internet);
    if open.abi() >= scope::SINCE {
        assert_eq!(open.scoped(), scope::ABSTRACT_UNIX_SOCKET | scope::SIGNAL);
        always.push(SCOPED);
    } else {
        assert_eq!(open.scoped(), 0);
    }
    let with = |network: &'static str| [&always[..], &[network]].concat();
    assert_eq!(open.closes(), with(OTHER_SOCKETS_CLOSED));
    assert_eq!(open.network(), Network::Internet);
    let closed = jail(Network::Closed);
    assert_eq!(closed.closes(), with(NETWORK_CLOSED));
    assert_eq!(closed.network(), Network::Closed);
    // Landlock has no rule for the control files, and says so.
    let refused = jail(Network::Closed).keep_control_files(true).unwrap_err();
    assert!(
        refused.contains("Landlock grants a folder whole"),
        "{refused}"
    );
    // No two names are the same, and each says which rule it is.
    let mut names = with(NETWORK_CLOSED);
    names.push(OTHER_SOCKETS_CLOSED);
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), always.len() + 2);
    assert!(names
        .iter()
        .all(|n| n.starts_with("om-jail-") && n.contains("-v")));
}

/// The names a machine of the gate does not bind, written out: one that
/// changes changes the identity of every run under it, and this is where
/// that shows (those it binds are written out in om-harness's executor
/// test).
#[test]
fn the_names_of_the_other_machines_are_what_they_were() {
    assert_eq!(
        [
            DEVICES_CLOSED_BUT_GPU,
            NETWORK_CLOSED_BUT_GPU,
            OTHER_SOCKETS_CLOSED_BUT_GPU,
            SEATBELT,
            SEATBELT_OFFLINE,
            SEATBELT_INTERNET,
        ],
        [
            "om-jail-devices-closed-but-nvidia-v1",
            "om-jail-network-closed-but-cuda-sockets-v1",
            "om-jail-other-than-internet-and-cuda-sockets-closed-v1",
            "om-jail-seatbelt-v1",
            "om-jail-seatbelt-no-network-v1",
            "om-jail-seatbelt-internet-v1",
        ]
    );
}

#[test]
fn the_work_of_a_run_is_as_before() {
    let root = fresh("work");
    let jail = jail(Network::Closed).with_tmp(root.join("tmp")).unwrap();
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

/// Each network of a jail opens the sockets its name says and no
/// other, and neither sets up io_uring.
#[test]
fn each_network_opens_the_sockets_it_names_and_no_io_uring() {
    let root = fresh("net");
    let work = root.join("work");
    fs::write(work.join("sockets.py"), SOCKETS).unwrap();
    fs::write(work.join("uring.py"), URING).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let connect = format!("echo hi > /dev/tcp/127.0.0.1/{port}");

    // The control connects, and a jail with the internet open connects as it
    // does.
    let internet = jail(Network::Internet);
    for held in [None, Some(&internet)] {
        let (code, out) = start(held, &root, &connect);
        assert_eq!(code, 0, "an open network did not connect: {out}");
        assert_eq!(
            received(&listener, Duration::from_secs(5)).as_deref(),
            Some("hi\n")
        );
    }
    let sockets = |held: Option<&Jail>| {
        let (code, out) = start(held, &root, "python3 sockets.py");
        assert_eq!(code, 0, "{out}");
        out
    };
    let has = |out: &str, line: &str| {
        assert!(out.lines().any(|l| l == line), "{line} missing in:\n{out}");
    };
    let out = sockets(None);
    for line in [
        "inet-stream open",
        "inet-dgram open",
        "route open",
        "unix-stream open",
    ] {
        has(&out, line);
    }
    has(&out, "unix-dgram open");
    has(&out, "uevent open");

    // The internet: what the control opens of IPv4, IPv6 (a machine may
    // have none) and the routing socket, and no other family: EACCES (13).
    let theirs = sockets(Some(&internet));
    let same: Vec<&str> = out.lines().take(4).collect();
    assert_eq!(theirs.lines().take(4).collect::<Vec<_>>(), same);
    assert_eq!(
        theirs.lines().skip(4).collect::<Vec<_>>(),
        [
            "unix-stream 13",
            "unix-dgram 13",
            "uevent 13",
            "packet 13",
            "vsock 13",
            "pair x"
        ]
    );

    // Closed: the connection is never made, every family is refused, and
    // the pair still works.
    let closed = jail(Network::Closed);
    let (code, out) = run(&closed, &root, &connect);
    assert_ne!(code, 0, "a closed network connected: {out}");
    assert_eq!(received(&listener, Duration::from_millis(300)), None);
    assert_eq!(
        sockets(Some(&closed)),
        "inet-stream 13\ninet-dgram 13\ninet6-stream 13\nroute 13\nunix-stream 13\n\
         unix-dgram 13\nuevent 13\npacket 13\nvsock 13\npair x\n"
    );
    // io_uring makes sockets without `socket(2)`: refused under both with
    // EPERM (1). What the control gets is the machine's own answer; shown,
    // not held.
    for held in [&internet, &closed] {
        let (code, out) = run(held, &root, "python3 uring.py");
        assert_eq!((code, out.as_str()), (0, "uring 1\n"), "{held:?}");
    }
    let (_, out) = open(&root, "python3 uring.py");
    println!("io_uring_setup without a jail: {}", out.trim());

    // The jail's filter shows in the process's own status under both
    // networks: one more than this process already runs under (a container
    // may have put its own around everything).
    let filters = |held: Option<&Jail>| {
        let (_, out) = start(held, &root, "grep -E '^Seccomp' /proc/self/status");
        let count = out
            .lines()
            .find_map(|l| l.strip_prefix("Seccomp_filters:"))
            .map(|n| n.trim().parse::<u32>().unwrap());
        (out.lines().any(|l| l == "Seccomp:\t2"), count)
    };
    let (_, before) = filters(None);
    for held in [&internet, &closed] {
        let (filtered, count) = filters(Some(held));
        assert!(filtered, "{held:?}");
        assert_eq!(count, before.map(|n| n + 1), "{held:?}");
    }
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

    // The control has no filter: there the program runs and exits 0. (Second
    // review, JC-1: the control was once a jail with the network open, which
    // carries a filter too, so the program was ended there as well and the
    // assertion below was never reached.)
    let (_, control) = open(&root, "./exit-i386; echo $?");
    if control.trim() != "0" {
        // A kernel without i386 emulation runs no such program at all, so
        // there is no foreign call to refuse.
        eprintln!(
            "NOT CHECKED (kernel): this kernel does not run an i386 program (status \
             {control:?}), so no call of another architecture was made."
        );
        fs::remove_dir_all(&root).unwrap();
        return;
    }
    // 159 = 128 + SIGSYS (31): ended by the filter, not exited. Both
    // networks carry a filter.
    for network in [Network::Internet, Network::Closed] {
        let (_, out) = run(&jail(network), &root, "./exit-i386; echo $?");
        assert_eq!(out.trim(), "159", "{network:?}");
    }
    fs::remove_dir_all(&root).unwrap();
}

/// The same name on every other architecture, so that the case is not
/// silently absent there: the test above is an x86_64 program.
#[cfg(not(target_arch = "x86_64"))]
#[test]
fn a_call_of_another_architecture_ends_the_process() {
    eprintln!(
        "NOT CHECKED (machine): the call of another architecture is made with an i386 program \
         on x86_64; on {} no such call was made, and the filter's check of the architecture \
         is shown by the unit test that reads the filter only.",
        std::env::consts::ARCH
    );
}

#[test]
fn no_device_node_and_only_the_named_devices() {
    let root = fresh("dev");
    let work = root.join("work");
    for network in [Network::Internet, Network::Closed] {
        let jail = jail(network);
        let rules = jail.rules(&work).unwrap();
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
        let (code, out) = run(&jail, &root, "ls /dev");
        assert_ne!(code, 0, "listed /dev:\n{out}");
        for (device, flags) in OPENED {
            // What stands is refused by the jail (EACCES, 13); what this
            // machine does not have is not there (ENOENT, 2).
            let expected = if Path::new(device).exists() {
                "13"
            } else {
                "2"
            };
            let (_, out) = run(&jail, &root, &opens(device, flags));
            assert_eq!(out.trim(), expected, "{device} under {network:?}");
        }
    }
    // The control lists `/dev` and opens the devices this machine lets this
    // user open (second review, TS-10: the refusals above
    // had no control, so a device nobody can open here passed as refused).
    let (code, _) = open(&root, "ls /dev > /dev/null");
    assert_eq!(code, 0);
    let mut shown = 0;
    for (device, flags) in OPENED {
        let (_, out) = open(&root, &opens(device, flags));
        if out.trim() == "open" {
            shown += 1;
        } else {
            eprintln!(
                "NOT CHECKED (machine): a command without a jail does not open {device} here \
                 either (errno {}), so its refusal in the jail shows nothing for it.",
                out.trim()
            );
        }
    }
    assert!(
        shown > 0,
        "this machine opens none of the devices the test names, so no refusal has a control"
    );
    if self::root() {
        let (code, _) = open(&root, "mknod node c 1 3");
        assert!(
            code == 0 && work.join("node").exists(),
            "the control made no node"
        );
    } else {
        eprintln!(
            "NOT CHECKED (not root): root makes a device node without a jail, the control of \
             the jail's refusal. Run this test as root to check it (scripts/ci/root_tests.sh)."
        );
    }
    fs::remove_dir_all(&root).unwrap();
}

/// The devices a command of a jail is shown not to open, and how
/// each is opened: the kernel log, the tunnel device, the controlling
/// terminal and a new terminal.
const OPENED: [(&str, &str); 4] = [
    ("/dev/kmsg", "O_WRONLY"),
    ("/dev/net/tun", "O_RDWR"),
    ("/dev/tty", "O_RDWR"),
    ("/dev/ptmx", "O_RDWR"),
];

/// A script that opens `device` and prints `open`, or the error's number.
fn opens(device: &str, flags: &str) -> String {
    format!(
        "python3 -c \"import os\ntry:\n    os.close(os.open('{device}', os.{flags}))\n    \
         print('open')\nexcept OSError as e:\n    print(e.errno)\""
    )
}

#[test]
fn the_command_holds_no_capability() {
    let root_dir = fresh("caps");
    let sets = "grep -E '^Cap(Inh|Prm|Eff|Bnd|Amb):' /proc/self/status";
    let zero = "0000000000000000";
    for network in [Network::Internet, Network::Closed] {
        let (code, out) = run(&jail(network), &root_dir, sets);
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
    let (_, out) = open(&root_dir, sets);
    if root() {
        // The control: as root a command without a jail keeps what root has.
        let effective = out.lines().find(|l| l.starts_with("CapEff:")).unwrap();
        assert_ne!(effective, format!("CapEff:\t{zero}"), "{out}");
    } else {
        eprintln!(
            "NOT CHECKED (not root): root's command keeps its capabilities without a jail, the \
             control of the jail's empty sets. Run this test as root to check it \
             (scripts/ci/root_tests.sh)."
        );
    }
    fs::remove_dir_all(&root_dir).unwrap();
}

/// The helper of the test below: started again as a root process with
/// other capabilities, it says whether it can make a jail and, when it can,
/// what its command holds.
#[test]
fn helper_says_whether_this_process_makes_a_jail() {
    let Some(root) = std::env::var_os("OM_JAIL_TEST_CAPS_HELPER") else {
        return;
    };
    let root = PathBuf::from(root);
    match Jail::new(vec![], vec![], Network::Closed) {
        Err(why) => println!("caps refused: {why}"),
        Ok(jail) => {
            let sets = "grep -E '^Cap(Prm|Eff|Bnd):' /proc/self/status | tr '\\n\\t' '  '";
            let (code, out) = run(&jail, &root, sets);
            println!("caps made: {code} {}", out.trim());
        }
    }
}

/// Second review, JC-2. A root process that holds no CAP_SETPCAP cannot
/// empty its bounding set, and the jail refused every such process. One
/// whose bounding set is empty already has nothing to empty: it is a root
/// process started with every capability dropped, the most confined way to
/// run as root. It makes the jail, and its command holds nothing. The control is a root
/// process without CAP_SETPCAP whose bounding set still holds the rest: it
/// is refused, in words that say so.
#[test]
fn root_with_an_empty_bounding_set_still_makes_a_jail() {
    if !root() {
        eprintln!(
            "NOT CHECKED (not root): a root process with an empty bounding set makes a jail. \
             Run this test as root to check it (scripts/ci/root_tests.sh)."
        );
        return;
    }
    let capsh = ["/usr/sbin/capsh", "/sbin/capsh", "/usr/bin/capsh"]
        .into_iter()
        .find(|p| Path::new(p).exists());
    let Some(capsh) = capsh else {
        eprintln!(
            "NOT CHECKED (tool): capsh is not installed, so no root process with other \
             capabilities was started."
        );
        return;
    };
    let root_dir = fresh("capsh");
    // The program is started from a copy. Root without capabilities is held
    // to file modes, and the build may stand under a home closed to others.
    let open = <fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(0o755);
    fs::set_permissions(&root_dir, open).unwrap();
    let program = root_dir.join("program");
    // By `cp`: a file this process had open to write could still be open in
    // a child another test was starting, and would be too busy to run.
    let copied = Command::new("cp")
        .arg(std::env::current_exe().unwrap())
        .arg(&program)
        .status();
    assert!(copied.unwrap().success());
    let helper = |drop: &str| {
        let out = Command::new(capsh)
            .arg(format!("--drop={drop}"))
            .args(["--", "-c", "exec \"$@\"", "sh"])
            .arg(&program)
            .args([
                "--exact",
                "helper_says_whether_this_process_makes_a_jail",
                "--nocapture",
                "--test-threads",
                "1",
            ])
            .env("OM_JAIL_TEST_CAPS_HELPER", &root_dir)
            .stdin(Stdio::null())
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(
            out.status.success(),
            "capsh --drop={drop}: {text}\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        // The line follows the test runner's own words on the same line.
        text.lines()
            .find_map(|l| l.find("caps ").map(|at| l[at..].to_string()))
            .unwrap_or_else(|| panic!("the helper said nothing: {text}"))
    };
    let zero = "0000000000000000";
    assert_eq!(
        helper("all"),
        format!("caps made: 0 CapPrm: {zero} CapEff: {zero} CapBnd: {zero}")
    );
    let refused = helper("cap_setpcap");
    assert!(
        refused.starts_with("caps refused: ")
            && refused.contains("without CAP_SETPCAP")
            && refused.contains("capabilities left in its bounding set")
            && refused.contains("run it as a user that is not root")
            && refused.contains("--unjailed-shell"),
        "{refused}"
    );
    fs::remove_dir_all(&root_dir).unwrap();
}

/// Root without capabilities is held to file modes, so the jail refuses, as
/// root, a working directory that belongs to another user, and says what to
/// do. The control is the same directory while it is root's.
#[test]
fn as_root_a_working_directory_of_another_user_is_refused() {
    if !root() {
        eprintln!(
            "NOT CHECKED (not root): as root a working directory of another user is refused. \
             Run this test as root to check it (scripts/ci/root_tests.sh)."
        );
        return;
    }
    let root_dir = fresh("owner");
    let work = root_dir.join("work");
    let jail = jail(Network::Closed);
    jail.ruleset(&work).unwrap();
    std::os::unix::fs::chown(&work, Some(12345), None).unwrap();
    let refused = jail.ruleset(&work).unwrap_err();
    assert!(
        refused.contains("belongs to uid 12345")
            && refused.contains("run the harness as that directory's user"),
        "{refused}"
    );
    fs::remove_dir_all(&root_dir).unwrap();
}

const PAIRS: &str = r#"
import socket, sys
for name, kind in [
    ("stream", socket.SOCK_STREAM),
    ("seqpacket", socket.SOCK_SEQPACKET),
    ("dgram", socket.SOCK_DGRAM),
    ("dgram-cloexec", socket.SOCK_DGRAM | socket.SOCK_CLOEXEC),
]:
    try:
        a, b = socket.socketpair(socket.AF_UNIX, kind)
    except OSError as e:
        print(name, e.errno)
        continue
    a.send(b"x")
    print(name, "pair", b.recv(1).decode())
    if name == "dgram":
        try:
            a.sendto(b"left the jail", sys.argv[1])
            print("sent")
        except OSError as e:
            print("send", e.errno)
# A pair of a family that has none: the kernel makes two sockets of the
# family before it finds that out, so the call reaches the family's code.
# Both rows ask for a type the closed filter takes from the Unix family, so
# that only its reading of the family can refuse them (a raw socket would be
# refused for its type and show nothing). Netlink has no sequenced-packet
# socket and answers ESOCKTNOSUPPORT, 94.
for name, family, kind in [
    ("inet", socket.AF_INET, socket.SOCK_STREAM),
    ("netlink", socket.AF_NETLINK, socket.SOCK_SEQPACKET),
]:
    try:
        socket.socketpair(family, kind)
        print(name, "pair made")
    except OSError as e:
        print(name, e.errno)
"#;

/// HARDEN-1 review, gap 1. One end of a datagram socket pair can send to any
/// Unix datagram socket of the machine by name, so a command that may make
/// no Unix socket still reached the system's log socket and every other
/// service that listens that way. Both networks make stream and
/// sequenced-packet pairs only, and of the Unix family only
/// (second review, JC-3: a pair of another family was passed to that
/// family's code, which makes two sockets before it says that it has no
/// pairs; the kernel's own answer is EOPNOTSUPP, 95, and the filter's is
/// EACCES, 13). The control has no jail: the same script's datagram arrives
/// at the socket, and the other families get the kernel's answer.
#[test]
fn no_network_makes_a_datagram_pair_and_nothing_is_sent_out() {
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixDatagram;
    let root = fresh("pairs");
    let work = root.join("work");
    fs::write(work.join("pairs.py"), PAIRS).unwrap();
    // Bound through the open directory, by a name that stays short: a
    // socket's path holds 108 bytes, and a temporary directory can be
    // longer than that (second review, TS-8).
    let held = fs::File::open(&work).unwrap();
    let outside = format!("/proc/self/fd/{}/outside.sock", held.as_raw_fd());
    let listener = UnixDatagram::bind(&outside).unwrap();
    listener
        .set_read_timeout(Some(Duration::from_millis(300)))
        .unwrap();
    let mut got = [0u8; 32];

    let (code, out) = open(&root, "python3 pairs.py outside.sock");
    assert_eq!(code, 0, "{out}");
    assert_eq!(
        out,
        "stream pair x\nseqpacket pair x\ndgram pair x\nsent\ndgram-cloexec pair x\n\
         inet 95\nnetlink 94\n"
    );
    let n = listener.recv(&mut got).expect("the control sent nothing");
    assert_eq!(&got[..n], b"left the jail");

    for network in [Network::Internet, Network::Closed] {
        let (code, out) = run(&jail(network), &root, "python3 pairs.py outside.sock");
        assert_eq!(code, 0, "{out}");
        assert_eq!(
            out,
            "stream pair x\nseqpacket pair x\ndgram 13\ndgram-cloexec 13\ninet 13\nnetlink 13\n",
            "{network:?}"
        );
        assert!(
            listener.recv(&mut got).is_err(),
            "a datagram left the jail: {network:?}"
        );
    }
    fs::remove_dir_all(&root).unwrap();
}

/// The machine's own services stay out of reach with the internet open. A
/// container engine, a login session's bus and an ssh agent are reached by a
/// Unix socket with a path, and Landlock has no right for connecting to one.
/// Here a listener stands for them, outside every directory the jail
/// grants. The control, a command without a jail, connects and is answered.
#[test]
fn a_service_of_this_machine_is_not_reached_by_its_socket() {
    use std::io::Write;
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixListener;
    let root = fresh("service");
    // By a short name through the open directory: a socket's path holds 108
    // bytes.
    let held = fs::File::open(&root).unwrap();
    let at = format!("/proc/self/fd/{}/service.sock", held.as_raw_fd());
    let listener = UnixListener::bind(at).unwrap();
    listener.set_nonblocking(true).unwrap();
    fs::write(
        root.join("work").join("ask.py"),
        "import socket\ns = socket.socket(socket.AF_UNIX)\ns.settimeout(5)\n\
         s.connect(\"../service.sock\")\n\
         print(s.recv(5).decode())\n",
    )
    .unwrap();
    let served = std::thread::scope(|on| {
        let asked = on.spawn(|| open(&root, "python3 ask.py"));
        let until = Instant::now() + Duration::from_secs(10);
        while !asked.is_finished() && Instant::now() < until {
            if let Ok((mut stream, _)) = listener.accept() {
                stream.write_all(b"hello").unwrap();
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        asked.join().unwrap()
    });
    assert_eq!(served, (0, "hello\n".to_string()), "the control");
    for network in [Network::Internet, Network::Closed] {
        let (code, out) = run(&jail(network), &root, "python3 ask.py");
        assert_eq!((code, out.as_str()), (1, ""), "{network:?}");
        assert!(listener.accept().is_err(), "{network:?} connected");
    }
    fs::remove_dir_all(&root).unwrap();
}

const NAMESPACE: &str = r#"
import ctypes, os, platform, signal, threading
libc = ctypes.CDLL(None, use_errno=True)
NEWUSER = 0x10000000
machine = platform.machine()
def call(name, *args):
    ctypes.set_errno(0)
    got = libc.syscall(*args) if name is None else getattr(libc, name)(*args)
    return "ok" if got >= 0 else ctypes.get_errno()
pid = os.fork()
if pid == 0:
    # In a child, so that a namespace that is made is not this process's.
    got = call("unshare", NEWUSER)
    os.write(1, ("unshare-user %s\n" % got).encode())
    os._exit(0)
os.waitpid(pid, 0)
# The same door by the other call: `clone` with the namespace flag. Where a
# child is made it leaves at once.
ctypes.set_errno(0)
got = libc.syscall({"x86_64": 56, "aarch64": 220}[machine], NEWUSER | signal.SIGCHLD, 0, 0, 0, 0)
if got == 0:
    os._exit(0)
if got > 0:
    os.waitpid(got, 0)
print("clone-user", "ok" if got > 0 else ctypes.get_errno(), flush=True)
print("clone3", call(None, 435, 0, 0), flush=True)
done = []
t = threading.Thread(target=lambda: done.append("ran"))
t.start(); t.join()
print("thread", done[0], flush=True)
print("fork", "ran" if os.waitpid(os.fork() or os._exit(0), 0)[1] == 0 else "failed", flush=True)
# Joining a namespace: a descriptor that is none is EBADF (9) to the kernel.
print("setns", call("setns", -1, 0), flush=True)
keyctl = {"x86_64": 250, "aarch64": 219}[machine]
print("keyctl", call(None, keyctl, 0, -4, 0), flush=True)
# Into the thread's own keyring (-1), which ends with this process: nothing
# is left in the account's keyring.
add_key = {"x86_64": 248, "aarch64": 217}[machine]
print("add_key", call(None, add_key, b"user", b"om-jail-test", b"x", 1, -1), flush=True)
# A key nobody has: ENOKEY (126) to the kernel.
request_key = {"x86_64": 249, "aarch64": 218}[machine]
print("request_key", call(None, request_key, b"user", b"om-jail-test-absent", None, 0), flush=True)
"#;

/// HARDEN-1 review, gaps 2 and 5. A jailed command made a user namespace and
/// held every capability inside it, and read the account's kernel keyrings.
/// Both networks refuse the namespace by
/// `unshare` and by `clone` (EPERM, 1), `clone3` (ENOSYS, 38, so that
/// threads and forks fall back to `clone` and still run), joining a
/// namespace (`setns`, EPERM; second review, JC-5) and the three keyring
/// calls (EPERM). The control has no jail, and the kernel gives its own
/// answers. Two of them are the same wherever no container filters calls
/// already, and are held there: `setns` on no descriptor is EBADF (9), and
/// `clone3` with no arguments is never an unknown call. The others are the machine's to give: they are
/// shown, and where the machine itself refuses one the test says that the
/// control did not show the difference.
#[test]
fn no_user_namespace_and_no_keyring_and_threads_still_start() {
    let root = fresh("ns");
    fs::write(root.join("work").join("ns.py"), NAMESPACE).unwrap();
    for network in [Network::Internet, Network::Closed] {
        let (code, out) = run(&jail(network), &root, "python3 ns.py");
        assert_eq!(code, 0, "{network:?}: {out}");
        assert_eq!(
            out,
            "unshare-user 1\nclone-user 1\nclone3 38\nthread ran\nfork ran\nsetns 1\n\
             keyctl 1\nadd_key 1\nrequest_key 1\n",
            "{network:?}"
        );
    }
    let (code, control) = open(&root, "python3 ns.py");
    assert_eq!(code, 0, "{control}");
    assert!(control.contains("thread ran\nfork ran\n"), "{control}");
    // Nothing of ours filters the control: `clone3` with no arguments is
    // refused by the kernel for its arguments (EINVAL 22, EFAULT 14), never
    // as an unknown call, and `setns` gets as far as looking at its
    // descriptor. A container's own filter answers both before the kernel
    // does (a Kaggle T4, 2026-12-25), so there the control shows neither.
    let status = fs::read_to_string("/proc/self/status").unwrap();
    if status.lines().any(|l| l == "Seccomp:\t2") {
        eprintln!(
            "NOT CHECKED (machine): this process runs under a call filter of its container, so \
             the control does not show clone3 and setns answered by the kernel. It said:\n{control}"
        );
    } else {
        assert!(!control.contains("clone3 38\n"), "{control}");
        assert!(control.contains("setns 9\n"), "{control}");
    }
    for (line, door) in [
        ("unshare-user ok", "a user namespace by unshare"),
        ("clone-user ok", "a user namespace by clone"),
        ("keyctl ok", "the user keyring"),
        ("add_key ok", "a key of its own"),
        ("request_key 126", "a search of its keyrings"),
    ] {
        if !control.lines().any(|l| l == line) {
            eprintln!(
                "NOT CHECKED (machine): a command without a jail does not get {door} here either, so \
                 that refusal in the jail shows nothing. The control said:\n{control}"
            );
        }
    }
    fs::remove_dir_all(&root).unwrap();
}

const ADMINISTRATION: &str = r#"
import ctypes, platform, sys
libc = ctypes.CDLL(None, use_errno=True)
column = {"x86_64": 0, "aarch64": 1}[platform.machine()]
# Called with arguments the kernel refuses to anyone, so that nothing is done
# where a call gets through: no descriptor, no name, a command that is none.
SAFE = [
    ("bpf", 321, 280, (-1, 0, 0)),
    ("perf_event_open", 298, 241, (0, -1, -1, -1, 0)),
    ("userfaultfd", 323, 282, (0x7fffffff,)),
    ("lookup_dcookie", 212, 18, (0, 0, 0)),
    ("syslog", 103, 116, (-1, 0, 0)),
    ("mount", 165, 40, (1, 1, 1, 0, 0)),
    ("umount2", 166, 39, (1, 0)),
    ("pivot_root", 155, 41, (1, 1)),
    ("fsopen", 430, 430, (1, 0)),
    ("fsconfig", 431, 431, (-1, 0, 0, 0, 0)),
    ("fsmount", 432, 432, (-1, 0, 0)),
    ("fspick", 433, 433, (-1, 1, 0)),
    ("move_mount", 429, 429, (-1, 1, -1, 1, 0)),
    ("open_tree", 428, 428, (-1, 1, 0)),
    ("open_tree_attr", 467, 467, (-1, 1, 0, 0, 0)),
    ("mount_setattr", 442, 442, (-1, 1, 0, 0, 0)),
    ("open_by_handle_at", 304, 265, (-1, 1, 0)),
    ("quotactl", 179, 60, (-1, 0, 0, 0)),
    ("quotactl_fd", 443, 443, (-1, 0, 0, 0)),
    ("swapon", 167, 224, (1, 0)),
    ("swapoff", 168, 225, (1,)),
]
# What would do something to the machine if it got through: the jail only.
JAIL_ONLY = [
    ("init_module", 175, 105, (0, 0, 0)),
    ("finit_module", 313, 273, (-1, 0, 0)),
    ("delete_module", 176, 106, (0, 0)),
    ("kexec_load", 246, 104, (0, 0, 0, 0)),
    ("kexec_file_load", 320, 294, (-1, -1, 0, 0, 0)),
    ("acct", 163, 89, (1,)),
    ("reboot", 169, 142, (0, 0, 0, 0)),
    ("settimeofday", 164, 170, (1, 0)),
    ("clock_settime", 227, 112, (-1, 0)),
    ("vhangup", 153, 58, ()),
    ("iopl", 172, None, (0,)),
    ("ioperm", 173, None, (0, 0, 0)),
]
# What stays open: a process of the command's own, and reading the clock.
OPEN = [
    ("kcmp", 312, 272, (libc.getpid(), libc.getpid(), 0, 0, 0)),
    ("adjtimex", 159, 171, (ctypes.create_string_buffer(256),)),
    ("personality", 135, 92, (0xffffffff,)),
]
calls = {"jail": SAFE + JAIL_ONLY + OPEN, "control": SAFE + OPEN}[sys.argv[1]]
for name, *numbers, args in calls:
    if numbers[column] is None:
        continue
    ctypes.set_errno(0)
    got = libc.syscall(numbers[column], *args)
    print(name, "ok" if got >= 0 else ctypes.get_errno())
"#;

/// Audit JAI-6 and A3 (2026-12-26). The calls that administer or profile a
/// machine reached the kernel from a jailed command, and `userfaultfd`
/// succeeded. Each is EPERM (1) under both networks; what a debugger and a
/// clock's reader need is not. The control makes, without a jail, those that
/// can do nothing with these arguments, and is answered by the kernel.
#[test]
fn no_call_that_administers_the_machine_and_a_debuggers_calls_go_on() {
    let root = fresh("admin");
    fs::write(root.join("work").join("admin.py"), ADMINISTRATION).unwrap();
    let open_too = ["kcmp ok", "adjtimex ok", "personality ok"];
    let (code, control) = open(&root, "python3 admin.py control");
    assert_eq!(code, 0, "{control}");
    for network in [Network::Internet, Network::Closed] {
        let (code, out) = run(&jail(network), &root, "python3 admin.py jail");
        assert_eq!(code, 0, "{network:?}: {out}");
        let lines: Vec<&str> = out.lines().collect();
        let (refused, open) = lines.split_at(lines.len() - open_too.len());
        assert!(refused.len() >= 31, "{out}");
        assert!(refused.iter().all(|l| l.ends_with(" 1")), "{out}");
        for (line, want) in open.iter().zip(open_too) {
            if control.contains(want) {
                assert_eq!(*line, want, "{network:?}");
            } else {
                eprintln!("NOT CHECKED (machine): without a jail there is no {want} here either.");
            }
        }
    }
    let same: Vec<&str> = control.lines().filter(|l| l.ends_with(" 1")).collect();
    if !same.is_empty() {
        eprintln!(
            "NOT CHECKED (machine): without a jail these are EPERM here too, so their refusal \
             in the jail shows nothing: {same:?}"
        );
    }
    fs::remove_dir_all(&root).unwrap();
}

/// Audit S1 and A1 (JAI-1, 2026-12-26). A command that may write beside a
/// granted folder put a link to a closed folder at its name, and the next
/// command of the same jail was given the closed folder. Each kind of grant,
/// swapped for a link and for a folder moved there, stays what it led to.
/// The control: a jail made by the same names after the swap gives it.
#[test]
fn a_grant_stays_the_folder_it_led_to_when_it_was_granted() {
    for (kind, by_link) in [
        ("read", true),
        ("write", true),
        ("tmp", true),
        ("work", true),
        ("write", false),
    ] {
        let root = fresh(&format!("swap-{kind}-{by_link}"));
        let shelf = root.join("shelf");
        let grant = shelf.join("grant");
        let closed = root.join("closed");
        fs::create_dir_all(&grant).unwrap();
        fs::create_dir_all(&closed).unwrap();
        fs::write(grant.join("mine"), "mine\n").unwrap();
        fs::write(closed.join("secret"), "secret\n").unwrap();
        // The grant is granted by its own name; what holds the name is open
        // to a second jail only, which stands for another grant of the run.
        let made = || {
            let grant = vec![grant.clone()];
            let (read, write) = match kind {
                "read" => (grant, vec![]),
                "write" => (vec![], grant),
                _ => (vec![], vec![]),
            };
            let jail = Jail::new(read, write, Network::Closed).unwrap();
            match kind {
                "tmp" => jail.with_tmp(shelf.join("grant")).unwrap(),
                _ => jail,
            }
        };
        let work = match kind {
            "work" => grant.clone(),
            _ => root.join("work"),
        };
        let jail = made();
        let ruleset = jail.ruleset(&work).unwrap();
        let tries = format!(
            "cat {0}/secret; ls {0}; echo in > {0}/new; cat {0}/mine; :",
            grant.display()
        );
        let bash = |ruleset: &om_jail::Ruleset| {
            let out = ruleset
                .command("/bin/bash")
                .args(["-c", &tries])
                .current_dir(root.join("work"))
                .env_clear()
                .env("PATH", "/usr/bin:/bin")
                .stdin(Stdio::null())
                .stderr(Stdio::null())
                .output()
                .unwrap();
            String::from_utf8(out.stdout).unwrap()
        };
        let before = bash(&ruleset);
        assert!(before.ends_with("mine\n"), "{kind}: {before}");
        let _ = fs::remove_file(grant.join("new"));

        // The swap, by a command of a jail that may write the shelf.
        let other = Jail::new(vec![], vec![shelf.clone()], Network::Closed).unwrap();
        let swap = match by_link {
            true => format!(
                "cd {} && mv grant was && ln -s ../closed grant",
                shelf.display()
            ),
            false => {
                fs::rename(&grant, shelf.join("was")).unwrap();
                fs::rename(&closed, &grant).unwrap();
                "true".to_string()
            }
        };
        assert_eq!(run(&other, &root, &swap).0, 0, "{kind}: the swap");

        // The ruleset made before, and for all but the working directory,
        // which a ruleset names, one more made from the same jail.
        let again = (kind != "work").then(|| jail.ruleset(&work).unwrap());
        for ruleset in std::iter::once(&ruleset).chain(&again) {
            assert_eq!(bash(ruleset), "", "{kind}, by_link={by_link}");
            assert!(!grant.join("new").exists(), "{kind} wrote outside");
        }
        // The control.
        let now = bash(&made().ruleset(&work).unwrap());
        assert!(now.starts_with("secret\n"), "{kind}: {now}");
        fs::remove_dir_all(&root).unwrap();
    }
}

/// The helper of the test below. Started again by a shell that holds a file
/// open on descriptor 9, it runs one command without a jail and under each
/// network, and prints what the command read from that descriptor.
#[test]
fn helper_runs_a_command_that_reads_descriptor_nine() {
    let Some(root) = std::env::var_os("OM_JAIL_TEST_FD_HELPER") else {
        return;
    };
    let root = PathBuf::from(root);
    for (name, held) in [
        ("open", None),
        ("internet", Some(jail(Network::Internet))),
        ("closed", Some(jail(Network::Closed))),
    ] {
        // Whether the descriptor is there is asked of the process itself;
        // only then is it read.
        let (code, out) = start(
            held.as_ref(),
            &root,
            "if [ -e /proc/self/fd/9 ]; then cat <&9; else echo no-descriptor; fi",
        );
        println!("fd9 {name} {code} {}", out.trim());
    }
}

/// HARDEN-1 review, JW-4. A descriptor the harness inherited from whatever
/// started it (a log, a socket, a directory of another run) reached every
/// command it ran, jailed or not: the jail is a rule on paths and the
/// descriptor is already open. The jail marks everything above the three
/// standard streams close-on-exec. The control, a command without a jail,
/// reads the file through the inherited descriptor.
#[test]
fn a_descriptor_the_harness_inherited_does_not_reach_the_command() {
    let root = fresh("fd");
    let held = root.join("held.txt");
    fs::write(&held, "outside the jail\n").unwrap();
    let exe = std::env::current_exe().unwrap();
    let out = Command::new("/bin/bash")
        .arg("-c")
        .arg(
            "exec 9< \"$1\"; exec \"$2\" --exact helper_runs_a_command_that_reads_descriptor_nine \
             --nocapture --test-threads 1",
        )
        .arg("bash")
        .arg(&held)
        .arg(&exe)
        .env("OM_JAIL_TEST_FD_HELPER", &root)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    // The first line follows the test runner's own words on the same line.
    let lines: Vec<&str> = text
        .lines()
        .filter_map(|l| l.find("fd9 ").map(|at| &l[at..]))
        .collect();
    assert_eq!(
        lines,
        [
            "fd9 open 0 outside the jail",
            "fd9 internet 0 no-descriptor",
            "fd9 closed 0 no-descriptor",
        ],
        "{text}"
    );
    fs::remove_dir_all(&root).unwrap();
}

/// HARDEN-1 review, JW-1. A rule on a directory grants everything beneath
/// it, so a path the caller grants at, above or inside `/dev` gave the jail
/// every device back while it still said the devices were closed. Such a
/// grant is refused; the shared-memory directory, which holds files and no
/// devices, is not.
#[test]
fn a_granted_path_that_would_open_the_devices_is_refused() {
    let root = fresh("grant");
    let work = root.join("work");
    let mut inside = vec![PathBuf::from("/"), PathBuf::from("/dev")];
    inside.extend(
        ["/dev/pts", "/dev/net", "/dev/ptmx", "/dev/null"]
            .iter()
            .map(PathBuf::from)
            .filter(|p| p.exists()),
    );
    // A link to `/dev` is `/dev`.
    let link = root.join("devices");
    std::os::unix::fs::symlink("/dev", &link).unwrap();
    inside.push(link);
    for path in &inside {
        for (kind, read, write) in [
            ("read", vec![path.clone()], vec![]),
            ("write", vec![], vec![path.clone()]),
        ] {
            for network in [Network::Internet, Network::Closed] {
                let refused = Jail::new(read.clone(), write.clone(), network).unwrap_err();
                assert!(
                    refused.contains("would open the machine's devices")
                        && refused.contains(&format!("{kind}={}", path.display())),
                    "{refused}"
                );
            }
        }
        if path.is_dir() {
            let refused = jail(Network::Closed).ruleset(path).unwrap_err();
            assert!(
                refused.contains("the working directory would open the machine's devices"),
                "{refused}"
            );
            let refused = jail(Network::Closed).with_tmp(path.clone()).unwrap_err();
            assert!(
                refused.contains("the temporary directory would open"),
                "{refused}"
            );
        }
    }
    // What holds no device is granted: a directory beside the work, and
    // the shared-memory directory.
    let mut outside = vec![root.join("tmp")];
    outside.extend(Some(PathBuf::from("/dev/shm")).filter(|p| p.is_dir()));
    for path in outside {
        let paths = vec![path];
        let jail = Jail::new(paths.clone(), paths, Network::Closed).unwrap();
        // No rule of it grants a device beyond the named ones.
        for (granted, _) in jail.rules(&work).unwrap() {
            assert!(
                !granted.starts_with("/dev")
                    || granted.starts_with("/dev/shm")
                    || DEVICE_FILES.iter().any(|d| granted == Path::new(d)),
                "{}",
                granted.display()
            );
        }
    }
    fs::remove_dir_all(&root).unwrap();
}

/// HARDEN-1 review (the limit the jail's own text named). On a kernel whose
/// Landlock has scopes, a jailed command cannot signal a process outside the
/// jail nor connect to an abstract Unix socket made outside it. The control,
/// the same command without a jail, ends the process and makes the
/// connection. Since neither network makes a Unix socket, the filter refuses
/// the connection before the
/// scope is asked: the scope is the second lock on that door, and this case
/// does not show it alone.
#[test]
fn signals_and_abstract_sockets_do_not_leave_the_jail() {
    use std::os::linux::net::SocketAddrExt;
    use std::os::unix::net::{SocketAddr, UnixListener};
    let root = fresh("scope");
    let name = format!("om-jail-scope-{}", std::process::id());
    let address = SocketAddr::from_abstract_name(name.as_bytes()).unwrap();
    let listener = UnixListener::bind_addr(&address).unwrap();
    listener.set_nonblocking(true).unwrap();
    let connect = format!(
        "python3 -c \"import socket; s = socket.socket(socket.AF_UNIX); \
         s.connect('\\0{name}'); print('connected')\""
    );
    let sleeper = || Command::new("/bin/sleep").arg("60").spawn().unwrap();
    let jail = jail(Network::Internet);
    if jail.scoped() == 0 {
        eprintln!(
            "NOT CHECKED (kernel): this kernel's Landlock is version {}, before scopes \
             (version {}), so signals and abstract sockets are not kept in the jail here.",
            jail.abi(),
            scope::SINCE
        );
    } else {
        let mut outside = sleeper();
        let script = format!(
            "kill -TERM {0}; echo term=$?; kill -0 {0}; echo probe=$?",
            outside.id()
        );
        let (_, out) = run(&jail, &root, &script);
        assert_eq!(out, "term=1\nprobe=1\n");
        assert!(
            outside.try_wait().unwrap().is_none(),
            "the process outside was ended"
        );
        outside.kill().unwrap();
        outside.wait().unwrap();
        // A process of the jail still signals its own children.
        let (code, out) = run(&jail, &root, "sleep 30 & kill -TERM $!; wait $!; echo $?");
        assert_eq!((code, out.as_str()), (0, "143\n"));
        let (code, out) = run(&jail, &root, &connect);
        assert_ne!(code, 0, "connected from the jail: {out}");
        assert!(listener.accept().is_err());
    }
    // The control.
    let mut outside = sleeper();
    let (_, out) = open(&root, &format!("kill -TERM {}; echo term=$?", outside.id()));
    assert_eq!(out, "term=0\n");
    assert!(!outside.wait().unwrap().success());
    let (code, out) = open(&root, &connect);
    assert_eq!((code, out.as_str()), (0, "connected\n"));
    assert!(listener.accept().is_ok());
    fs::remove_dir_all(&root).unwrap();
}

/// HARDEN-1 review, gap 4. As root the jail's command holds no
/// capability, so file modes hold it: a working or temporary directory it
/// could not use is refused when the ruleset is built, saying which
/// directory stops it and what to do, instead of the command failing later
/// with a bare "Permission denied".
#[test]
fn as_root_a_directory_the_command_could_not_use_is_refused_by_name() {
    use std::os::unix::fs::PermissionsExt;
    if !root() {
        eprintln!(
            "NOT CHECKED (not root): a working directory root's command could not use is \
             refused. Run this test as root to check it (scripts/ci/root_tests.sh)."
        );
        return;
    }
    let top = fresh("usable");
    let work = top.join("work");
    let jail = jail(Network::Closed);
    jail.ruleset(&work).unwrap();
    let set =
        |p: &Path, mode: u32| fs::set_permissions(p, fs::Permissions::from_mode(mode)).unwrap();

    // A directory above that is another user's and closed to others.
    std::os::unix::fs::chown(&top, Some(12345), None).unwrap();
    set(&top, 0o700);
    let refused = jail.ruleset(&work).unwrap_err();
    assert!(
        refused.contains("could not use its working directory")
            && refused.contains(&format!("lies under {}", top.display()))
            && refused.contains("owner uid 12345, mode 700")
            && refused.contains("move the run under directories"),
        "{refused}"
    );
    // The same directory open to others lets root in by the others' bits.
    set(&top, 0o755);
    jail.ruleset(&work).unwrap();
    std::os::unix::fs::chown(&top, Some(0), None).unwrap();

    // A working directory its owner cannot write.
    set(&work, 0o555);
    let refused = jail.ruleset(&work).unwrap_err();
    assert!(refused.contains("has mode 555"), "{refused}");
    set(&work, 0o755);

    // A temporary directory of another user.
    let tmp = top.join("tmp");
    let with_tmp = jail.with_tmp(tmp.clone()).unwrap();
    with_tmp.ruleset(&work).unwrap();
    std::os::unix::fs::chown(&tmp, Some(12345), None).unwrap();
    let refused = with_tmp.ruleset(&work).unwrap_err();
    assert!(
        refused.contains("could not use its temporary directory")
            && refused.contains("belongs to uid 12345"),
        "{refused}"
    );
    fs::remove_dir_all(&top).unwrap();
}
