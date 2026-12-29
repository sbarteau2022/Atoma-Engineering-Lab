//! The jail on Linux, a machine with an NVIDIA GPU included: Landlock (Linux
//! 5.13 and later), the unprivileged access control that the Codex CLI
//! sandbox also uses on Linux, and a seccomp filter. The caller's process
//! builds the ruleset and the child restricts itself just before `exec`, so
//! nothing is installed, no virtual machine or container is started and no
//! user namespace is made. The last matters on a rented GPU machine: on a
//! Kaggle T4 (2026-12-25, kernel 6.18, inside a container as root) Landlock
//! version 7 and the filter's actions are there, while `unshare` is refused
//! and `bwrap` is not installed, so a jail made of namespaces could not be
//! made there.
//!
//! The command and everything it starts can reach only:
//! - the working directory, the [`Jail::write`] paths and the temporary
//!   directory: everything but making a device node;
//! - the [`Jail::read`] paths and the system directories
//!   ([`SYSTEM_READ`]): read, list and execute;
//! - of `/dev`, the files of [`DEVICE_FILES`]: read and write, and with
//!   [`Jail::with_gpu`] the NVIDIA driver's.
//!
//! Changing directory is not controlled, but a directory the jail does not
//! allow cannot be listed or read once there. Each right Landlock lacks on
//! the running kernel is not handled. Truncation before version 3 therefore
//! stays allowed. Linking or renaming a file into another directory is the
//! exception: before version 2 the kernel refuses it in any jail. The
//! identity binds the handled rights, so two runs whose kernels differ there
//! have two identities.
//!
//! # What the jail closes beyond its paths
//!
//! A rule on paths alone is not a boundary: probed from inside as root
//! (HARDEN-1 finding H-7, 2026-12-24), a command held by paths opened a
//! socket, set up io_uring, opened `/dev/net/tun` and `/dev/kmsg`, made a
//! block device node in its working directory and held every capability. So
//! every jail, in the child between fork and exec, holds:
//! - devices ([`DEVICES_CLOSED`]): no rule grants making a device node, and
//!   of `/dev` only the files of [`DEVICE_FILES`] are granted. A path the
//!   caller grants that is `/`, `/dev` or under `/dev` (but for `/dev/shm`)
//!   is refused, since a rule on a directory grants everything beneath it;
//! - capabilities ([`CAPABILITIES_DROPPED`]): as root the bounding set is
//!   emptied (root that may not empty a set that still holds something is
//!   refused; an ordinary user's is left, since it gives nothing once
//!   no-new-privileges is set), the ambient set cleared and the effective,
//!   permitted and inheritable sets zeroed, so a command holds none after
//!   `exec`;
//! - descriptors ([`DESCRIPTORS_CLOSED`]): every descriptor above the three
//!   standard streams is marked close-on-exec, so what the harness inherited
//!   from whatever started it (a log, a socket, a directory) does not reach
//!   the command;
//! - user namespaces ([`NAMESPACES_CLOSED`]), by a seccomp filter: `unshare`
//!   and `clone` with `CLONE_NEWUSER` fail with EPERM, and `clone3`, whose
//!   flags a filter cannot read, fails with ENOSYS so that a C library falls
//!   back to `clone`. A new user namespace gives its maker every capability
//!   inside it, which is what most kernel faults that need a capability are
//!   reached through. `setns` fails with EPERM too: a user namespace of the
//!   same user gives the same capabilities to a process that joins it, and
//!   a command that holds no capability can join no other kind;
//! - kernel keyrings ([`KEYRINGS_CLOSED`]), by the same filter: `add_key`,
//!   `request_key` and `keyctl` fail with EPERM. Keyrings are the user's,
//!   not the process's, so a command read the keys of the account's other
//!   sessions;
//! - administration ([`ADMINISTRATION_CLOSED`]), by the same filter: the
//!   calls that administer or profile the whole machine (`bpf`, `mount` and
//!   its family, loading a module or a kernel, `perf_event_open` and the
//!   rest of [`ADMINISTRATION`], which says what was left open and why) fail
//!   with EPERM. The kernel refuses most of them to a process without
//!   capabilities, some only deep inside and some not at all;
//! - on Landlock version 6 and later ([`SCOPED`]): the command cannot send
//!   a signal to a process outside the jail, nor connect to an abstract
//!   Unix socket made outside it;
//! - sockets, by the filter. Under both networks `io_uring_setup(2)` fails
//!   with EPERM (io_uring makes sockets without `socket(2)`), and
//!   `socketpair(2)` makes stream and sequenced-packet pairs of the Unix
//!   family only: a pair has no address and reaches only the processes that
//!   hold it, but one end of a datagram pair can send to any Unix datagram
//!   socket of the machine by name, so that type fails with EACCES, and so
//!   does every other family, whose own code the call would otherwise still
//!   reach. Then `socket(2)`:
//!   - with [`Network::Internet`] ([`OTHER_SOCKETS_CLOSED`]) it makes IPv4
//!     and IPv6 sockets, and the kernel's routing socket, which a C library
//!     asks which of the two the machine has. Every other family fails with
//!     EACCES. The internet is open; the machine's own services are not: a
//!     Unix socket by path is how a container engine, a login session's bus
//!     and an ssh agent are reached, Landlock has no right for connecting to
//!     one, and each of them would do for a command what the jail refuses it;
//!   - with [`Network::Closed`] ([`NETWORK_CLOSED`]) every family fails with
//!     EACCES.
//!
//!   A jail with the GPU opens one Unix type more (below).
//!
//! With the internet open one more file may be read: the one `/etc/resolv.conf`
//! leads to, where that is outside the system directories (on a system whose
//! resolver writes it under `/run`), since without it no name resolves.
//!
//! In every filter a call made through another architecture's table ends
//! the process, and a number outside the table (x32) fails with ENOSYS.
//!
//!
//! What the jail does not do. With the network closed the command has
//! no loopback either, so a test that listens on 127.0.0.1 fails: a private
//! loopback needs a network namespace, which this crate does not make. With
//! the internet open, no address is closed: a filter cannot read one, since
//! it is behind a pointer. So the command can send what it can read to any
//! host, reaches every service of this machine that listens on loopback and
//! asks nobody who they are, and on a rented machine reaches the provider's
//! metadata address, which hands out the machine's own credentials where it
//! has any. A program that talks to itself through a Unix socket with a name
//! fails under both networks (a socket pair works).
//! System V IPC and POSIX message queues are the user's and are not closed.
//! The keyring calls are closed, not the list: `/proc/keys` and
//! `/proc/key-users` still show the names and counts of the account's keys,
//! not what they hold. The three standard streams are the caller's: this
//! crate marks descriptors from 3 up and passes 0 to 2 as it is given them,
//! so a caller that hands the command a file or a socket there hands it
//! that (the executor gives `/dev/null`, a pipe and `/dev/null`).
//! A tool that needs a user namespace (a browser's own sandbox, `bwrap`,
//! rootless containers) fails and needs its option that runs without one.
//! The command can open no terminal by name: `/dev/tty` and `/dev/pts` are
//! not granted, because a terminal of the same user can be written to. Landlock has no
//! right for a file's mode, owner, times or extended attributes, so a
//! command can still change those on any file its user owns, anywhere,
//! including the mode of the directory above its working directory; as root
//! that is most of the machine, and root also reads what only root may read
//! under the system directories. A directory the caller grants that holds
//! device nodes (another system's `/dev` under some path) gives them. On a
//! kernel before Landlock version 6 signals to other processes of the same
//! user are not limited. So run the harness as a user that is not root
//! where that is possible. Without capabilities root is not above file
//! modes: `tar x` as root fails to restore owners (`--no-same-owner`), and a
//! working or temporary directory that is not root's, or that lies under a
//! directory root's own mode bits do not let it enter, is refused, since the
//! command could not use it. The filter is written for little-endian
//! 64-bit x86_64 and aarch64 (it reads the low half of a 64-bit argument by
//! its place in memory).
//!
//!
//! # The GPU option
//!
//! CUDA talks to the driver through device files, so a jailed command finds
//! no GPU unless the caller asks for one ([`Jail::with_gpu`]). Then the
//! jail grants reading, writing and the driver's own calls (`ioctl`) on
//! `/dev/nvidiactl`, `/dev/nvidia-uvm` and every `/dev/nvidia<number>`, and
//! on no other device: not `/dev/nvidia-uvm-tools` (the profiler's), not
//! `/dev/nvidia-modeset` (the display's), not `/dev/nvidia-caps` (slices of
//! a GPU, MIG, which are therefore not offered). What that opens is the
//! driver: a large body of kernel code a command can then call into, and
//! whatever the driver lets one process of a user see of another's use of
//! the same GPU.
//!
//! CUDA does not start without a Unix socket of the sequenced-packet type
//! (traced on a Kaggle T4, 2026-12-25: with every Unix socket refused
//! `cuInit` gives error 304). It makes one to ask for NVIDIA's sharing
//! daemon at `/tmp/nvidia-mps/control` and one to listen under an abstract
//! name of its own. So this jail makes that one type. The services a jail
//! keeps a command from (a container engine, a session's bus, an ssh agent)
//! listen on stream sockets, and the kernel refuses to connect one type to
//! the other. With the internet open a command could still connect to a
//! service of this machine that listens on a sequenced-packet socket with a
//! name; on a system run by systemd those are the control socket of udev
//! and the one core dumps are sent to, both root's with mode 0600 (systemd's
//! units of v255 to v260). With the network closed `connect(2)` fails with
//! ENOENT, what a machine without the sharing daemon answers, so the socket
//! reaches nobody by itself. It can still listen under a name in the work
//! folder, and a program outside the jail that connects to that name talks
//! with the command.
//!
//! CUDA also names a thread of its own by writing `/proc/self/task/<id>/comm`
//! and gives the same error when it may not (same machine and day). Landlock
//! has no rule for "the processes of this jail", whose folders do not exist
//! when the jail is made, so the grant is the contents of the files that
//! stand under `/proc`, each still behind its own mode. For an ordinary user
//! those are the files of the user's own processes and the few that anybody
//! may write (`/proc/pressure/*`, by which a process asks to be told of
//! pressure). The kernel keeps a process outside the jail from being read or
//! changed through them (`mem`, `environ` and the like ask what `ptrace`
//! asks, which Landlock refuses). What is left is small: for another process
//! of the same user a command can choose that it is the first to be ended
//! when memory runs out (`oom_score_adj`), its session's share of the
//! processor (`autogroup`) and what its core dump holds. For root they
//! are the machine's settings too, which go by mode and ask for no
//! capability. So as root the option is refused unless the parts of
//! [`SETTINGS`] that exist are mounted read-only, as container engines do.
//! Even there root may write what lies outside those parts: the driver's own
//! `/proc/driver/nvidia/registry` and `/proc/dynamic_debug/control`, which
//! turns the kernel's debug messages on and off. And the check asks about
//! each part and not about a mount inside it: where a container puts a
//! writable `/proc/sys/net` over a read-only `/proc/sys`, that one is open.
//!
//! The names [`DEVICES_CLOSED_BUT_GPU`] and [`OTHER_SOCKETS_CLOSED_BUT_GPU`]
//! or [`NETWORK_CLOSED_BUT_GPU`] stand in the place of the ones without, so
//! a record says it.
//!
//! Provenance: written in this repository (2026-12-23; what it closes beyond
//! paths 2026-12-24; the GPU option 2026-12-25). No source file is carried.
//! Constants from the Linux UAPI headers `linux/landlock.h`,
//! `linux/seccomp.h`, `linux/bpf_common.h`, `linux/audit.h`,
//! `linux/capability.h`, `linux/sched.h`, `linux/close_range.h` and
//! `linux/net.h`. The treatment of `clone3` is the one Docker's default
//! seccomp profile settled on (ENOSYS, so callers fall back to a call whose
//! flags can be read), and the three keyring calls and `setns` are among the
//! ones that profile refuses a process without capabilities. The device
//! files are the ones a CUDA start held open on the Kaggle T4 machine
//! (evidence/review/jail-machines.txt).

#![allow(unsafe_code)]

use super::*;
use std::ffi::{CString, OsStr};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

/// The directories every jail lets a command read, list and execute, where
/// they exist on the machine: the programs, their libraries, the system's
/// configuration, and the kernel's views of processes and devices that
/// ordinary tools read (`/proc/self`, CPU counts under `/sys`).
pub const SYSTEM_READ: &[&str] = &[
    "/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc", "/proc", "/sys",
];

/// Landlock filesystem rights (`LANDLOCK_ACCESS_FS_*`).
pub mod access {
    pub const EXECUTE: u64 = 1 << 0;
    pub const WRITE_FILE: u64 = 1 << 1;
    pub const READ_FILE: u64 = 1 << 2;
    pub const READ_DIR: u64 = 1 << 3;
    pub const REMOVE_DIR: u64 = 1 << 4;
    pub const REMOVE_FILE: u64 = 1 << 5;
    pub const MAKE_CHAR: u64 = 1 << 6;
    pub const MAKE_DIR: u64 = 1 << 7;
    pub const MAKE_REG: u64 = 1 << 8;
    pub const MAKE_SOCK: u64 = 1 << 9;
    pub const MAKE_FIFO: u64 = 1 << 10;
    pub const MAKE_BLOCK: u64 = 1 << 11;
    pub const MAKE_SYM: u64 = 1 << 12;
    /// Version 2.
    pub const REFER: u64 = 1 << 13;
    /// Version 3.
    pub const TRUNCATE: u64 = 1 << 14;
    /// Version 5.
    pub const IOCTL_DEV: u64 = 1 << 15;
    /// The rights a rule on a file (not a directory) may carry.
    pub const ON_FILE: u64 = EXECUTE | WRITE_FILE | READ_FILE | TRUNCATE | IOCTL_DEV;
}

/// The rights Landlock of `abi` handles. Version 4 added network rights and
/// version 6 scopes; neither adds a filesystem right.
pub fn handled_for(abi: u32) -> u64 {
    use access::*;
    let mut rights = (1u64 << 13) - 1;
    if abi >= 2 {
        rights |= REFER;
    }
    if abi >= 3 {
        rights |= TRUNCATE;
    }
    if abi >= 5 {
        rights |= IOCTL_DEV;
    }
    rights
}

/// Read, list and execute.
pub const READ: u64 = access::EXECUTE | access::READ_FILE | access::READ_DIR;

/// The rights of a device file a command needs to use it: `> /dev/null` opens
/// with truncation.
pub const DEVICES: u64 =
    access::READ_FILE | access::WRITE_FILE | access::TRUNCATE | access::IOCTL_DEV;

/// The device files a jail grants, where they exist as character
/// devices: what ordinary commands read and write. No disk, no terminal, no
/// kernel log, no tunnel device.
pub const DEVICE_FILES: &[&str] = &[
    "/dev/null",
    "/dev/zero",
    "/dev/full",
    "/dev/random",
    "/dev/urandom",
];

/// The rights of a path a jail grants in full: every handled right
/// but making a device node.
pub fn full_without_device_nodes(handled: u64) -> u64 {
    handled & !(access::MAKE_CHAR | access::MAKE_BLOCK)
}

/// Landlock scopes (`LANDLOCK_SCOPE_*`, version 6): what a jailed process
/// may not reach outside its jail.
pub mod scope {
    pub const ABSTRACT_UNIX_SOCKET: u64 = 1 << 0;
    pub const SIGNAL: u64 = 1 << 1;
    /// The first Landlock version with scopes.
    pub const SINCE: u32 = 6;
}

/// Where a C library reads which servers resolve names.
const RESOLVER: &str = "/etc/resolv.conf";

/// The file `at` leads to, where the system directories do not hold it: many
/// systems make `/etc/resolv.conf` a link to a file under `/run`, which no
/// jail grants, and a command that cannot read it resolves no name. Only a
/// file is given, never a directory, so nothing beside it is granted.
fn resolver_file(at: &Path) -> Option<PathBuf> {
    let real = std::fs::canonicalize(at).ok()?;
    let granted = SYSTEM_READ
        .iter()
        .any(|dir| std::fs::canonicalize(dir).is_ok_and(|dir| real.starts_with(dir)));
    (real.is_file() && !granted).then_some(real)
}

/// What a [`Ruleset`] holds here: the Landlock ruleset, shared with every
/// command made from it so that it is open when the command restricts
/// itself, and the call filter. The descriptor is close-on-exec, so no
/// command holds it once it runs.
#[derive(Debug)]
pub struct Held {
    fd: Arc<OwnedFd>,
    filter: &'static [libc::sock_filter],
}

/// The Landlock version of the running kernel, once this machine is found
/// able to hold the jail: Landlock is there, the child can drop its
/// capabilities and the call filter can be installed.
pub fn ready() -> Result<u32, String> {
    let abi = abi().map_err(|why| {
        refuse(
            "Landlock is not available, so the shell cannot be confined to the run's workspace",
            format!("{why}; give --unjailed-shell to run unconfined, as before 2026-12-23"),
        )
    })?;
    can_drop_capabilities().map_err(|why| {
        refuse(
            "the command's capabilities cannot be dropped",
            format!("{why}; give --unjailed-shell to run unconfined"),
        )
    })?;
    can_filter().map_err(|why| {
        refuse(
            "the jail's call filter cannot be installed",
            format!("{why}; give --unjailed-shell to run unconfined"),
        )
    })?;
    Ok(abi)
}

/// The names of what `jail` closes beyond its paths, in a fixed order.
pub fn closes(jail: &Jail) -> Vec<&'static str> {
    let mut names = vec![
        if jail.gpu.is_empty() {
            DEVICES_CLOSED
        } else {
            DEVICES_CLOSED_BUT_GPU
        },
        CAPABILITIES_DROPPED,
        DESCRIPTORS_CLOSED,
        NAMESPACES_CLOSED,
        KEYRINGS_CLOSED,
        ADMINISTRATION_CLOSED,
    ];
    if jail.scoped() != 0 {
        names.push(SCOPED);
    }
    names.push(match (jail.network, jail.gpu.is_empty()) {
        (Network::Internet, true) => OTHER_SOCKETS_CLOSED,
        (Network::Closed, true) => NETWORK_CLOSED,
        (Network::Internet, false) => OTHER_SOCKETS_CLOSED_BUT_GPU,
        (Network::Closed, false) => NETWORK_CLOSED_BUT_GPU,
    });
    names
}

/// A rule grants a directory with everything beneath it, and none takes a
/// part back (docs.kernel.org/userspace-api/landlock.html, read 2026-12-25).
pub fn keeps() -> Result<(), String> {
    Err("Landlock grants a folder whole; grant the folders inside it one by one".to_string())
}

/// A path that was followed once: a descriptor that names what it led to and
/// opens nothing (`O_PATH`), shared by every copy of the jail.
pub type Opened = Arc<OwnedFd>;

/// Opens `path`, and says what the kernel calls what was opened.
pub fn open(path: &Path) -> std::io::Result<(Opened, PathBuf)> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_PATH)
        .open(path)?;
    let real = std::fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd()))?;
    Ok((Arc::new(file.into()), real))
}

/// The jail of `jail` around `work`. Every rule must be added; one that
/// cannot be is an error naming its path. Refuses, as root, a working or
/// temporary directory the command could not use: it holds no capability, so
/// it is held to file modes.
pub fn hold(jail: &Jail, work: &Grant) -> Result<Held, String> {
    for (what, dir) in
        std::iter::once(("working", work)).chain(jail.tmp.as_ref().map(|tmp| ("temporary", tmp)))
    {
        usable_without_capabilities(&dir.path).map_err(|why| {
            refuse(
                &format!("the jail's command could not use its {what} directory"),
                why,
            )
        })?;
    }
    let system = |(path, rights): (PathBuf, u64)| {
        let (held, real) = open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        Ok((Grant { path, real, held }, rights))
    };
    let granted = jail.granted(work);
    let granted = granted
        .into_iter()
        .map(|(g, rights)| Ok((g.clone(), rights)));
    granted
        .chain(jail.system().into_iter().map(system))
        .collect::<Result<Vec<_>, String>>()
        .and_then(|rules| build(jail.handled(), jail.scoped(), &rules))
        .map(|fd| Held {
            fd: Arc::new(fd),
            filter: filter_for(jail.network, !jail.gpu.is_empty()),
        })
        .map_err(|why| refuse("the jail's ruleset cannot be built", why))
}

/// `program`, which once spawned restricts itself just before `exec`: the
/// child sets no-new-privileges, enforces the ruleset, marks the descriptors
/// it inherited close-on-exec, drops its capabilities and installs the call
/// filter of its network. A failure of any step fails the spawn, so a
/// command never runs unconfined.
pub fn command(held: &Held, program: &OsStr) -> Command {
    use std::os::unix::process::CommandExt;
    let mut command = Command::new(program);
    let (fd, filter) = (Arc::clone(&held.fd), held.filter);
    // SAFETY: the closure makes system calls only and allocates nothing,
    // as a child between fork and exec must.
    unsafe {
        command.pre_exec(move || restrict_self(fd.as_raw_fd(), filter));
    }
    command
}

/// What a CUDA program opens for writing: the driver's control file, its
/// shared memory manager, one file for each GPU, and `/proc`
/// ([`thread_names`]). Refuses where one of the three device files is
/// missing, naming it ([`missing`]).
pub fn gpu_files() -> Result<Vec<PathBuf>, String> {
    let dir = Path::new(DEVICE_DIR);
    let entries = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut files: Vec<PathBuf> = ["nvidiactl", "nvidia-uvm"]
        .iter()
        .map(|name| dir.join(name))
        .collect();
    if let Some(at) = files.iter().position(|p| !is_char_device(p)) {
        return Err(missing(at, &files[at]));
    }
    let mut gpus: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_str().is_some_and(is_gpu))
        .map(|e| e.path())
        .filter(|p| is_char_device(p))
        .collect();
    if gpus.is_empty() {
        return Err("/dev holds no /dev/nvidia<number>, so the driver has no GPU".to_string());
    }
    gpus.sort();
    files.extend(gpus);
    files.push(thread_names()?);
    Ok(files)
}

/// Why the shared device file `path` is not there: the first of the two
/// (`at` 0) comes with the driver, the second only with the first CUDA
/// program after a boot, made by a helper of the driver that is setuid root
/// and so does nothing inside a jail.
fn missing(at: usize, path: &Path) -> String {
    let why = match at {
        0 => "this machine has no NVIDIA GPU, or its driver is not loaded",
        _ => {
            "the driver makes it when the first CUDA program starts, which cannot happen inside \
             a jail. Start one outside it once (or `nvidia-modprobe -u -c=0`), then start again"
        }
    };
    format!("{} is not there: {why}", path.display())
}

/// The parts of `/proc` that hold the machine's settings, which root may
/// write by their mode alone: the ones Docker mounts read-only in a
/// container by default.
const SETTINGS: [&str; 5] = [
    "/proc/sys",
    "/proc/sysrq-trigger",
    "/proc/irq",
    "/proc/bus",
    "/proc/fs",
];

/// `/proc`, for CUDA's thread names (module text). Refuses root where the
/// machine's settings would be granted with it.
fn thread_names() -> Result<PathBuf, String> {
    if is_root() {
        for part in SETTINGS.iter().filter(|p| Path::new(p).exists()) {
            if !read_only_mount(part)? {
                return Err(format!(
                    "CUDA needs to write under /proc, and as root that would open the machine's \
                     own settings: {part} is not mounted read-only. Run as an ordinary user, or \
                     in a container"
                ));
            }
        }
    }
    Ok(PathBuf::from("/proc"))
}

/// Whether what holds `path` is mounted read-only.
fn read_only_mount(path: &str) -> Result<bool, String> {
    let name = CString::new(path).map_err(|e| format!("{path}: {e}"))?;
    // SAFETY: an all-zero `statvfs` is a valid value of a plain C struct.
    let mut about: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `name` ends in a zero byte and `about` is the struct the call
    // fills in; both live through it.
    if unsafe { libc::statvfs(name.as_ptr(), &mut about) } != 0 {
        return Err(format!("{path}: {}", std::io::Error::last_os_error()));
    }
    Ok(about.f_flag & libc::ST_RDONLY != 0)
}

/// Whether `name` is the file of one GPU: `nvidia` and a number.
fn is_gpu(name: &str) -> bool {
    name.strip_prefix("nvidia")
        .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

impl Jail {
    /// The Landlock scopes this jail sets: both on a kernel that has them,
    /// none otherwise.
    pub fn scoped(&self) -> u64 {
        if self.abi >= scope::SINCE {
            scope::ABSTRACT_UNIX_SOCKET | scope::SIGNAL
        } else {
            0
        }
    }

    /// What the caller grants, in order: the working directory, the
    /// temporary directory, the write paths and the read paths. No rule
    /// grants making a device node.
    fn granted<'a>(&'a self, work: &'a Grant) -> Vec<(&'a Grant, u64)> {
        let full = full_without_device_nodes(self.handled());
        let all = std::iter::once(work).chain(&self.tmp).chain(&self.write);
        let mut rules: Vec<_> = all.map(|grant| (grant, full)).collect();
        rules.extend(self.read.iter().map(|grant| (grant, READ & self.handled())));
        rules
    }

    /// What every jail grants of the system, in order: the directories that
    /// exist, the [`DEVICE_FILES`] that exist, the GPU's where they were
    /// asked for, and last, with the internet open, the file
    /// `/etc/resolv.conf` leads to where the system directories do not hold
    /// it.
    fn system(&self) -> Vec<(PathBuf, u64)> {
        let mut rules: Vec<_> = SYSTEM_READ
            .iter()
            .map(PathBuf::from)
            .filter(|p| p.exists())
            .map(|p| (p, READ))
            .collect();
        rules.extend(
            DEVICE_FILES
                .iter()
                .map(PathBuf::from)
                .filter(|p| is_char_device(p))
                .chain(self.gpu.iter().cloned())
                .map(|p| (p, DEVICES)),
        );
        if self.network == Network::Internet {
            rules.extend(resolver_file(Path::new(RESOLVER)).map(|p| (p, access::READ_FILE)));
        }
        rules.iter_mut().for_each(|rule| rule.1 &= self.handled());
        rules
    }

    /// The rules of this jail around `working_dir`, by their paths: what the
    /// caller grants, then the system's. A rule on a file carries only the
    /// rights a file has ([`access::ON_FILE`]).
    pub fn rules(&self, working_dir: &Path) -> Result<Vec<(PathBuf, u64)>, String> {
        let (held, real) =
            open(working_dir).map_err(|e| format!("open {}: {e}", working_dir.display()))?;
        let path = working_dir.to_path_buf();
        let work = Grant { path, real, held };
        let granted = self.granted(&work).into_iter();
        let mut rules: Vec<_> = granted
            .map(|(g, rights)| (g.path.clone(), rights))
            .collect();
        rules.extend(self.system());
        Ok(rules)
    }
}

/// `struct landlock_ruleset_attr`: one field until version 4, which
/// added the network rights, and three from version 6, which added the
/// scopes. A kernel takes any shorter prefix of it.
#[repr(C)]
struct RulesetAttr {
    handled_access_fs: u64,
    handled_access_net: u64,
    scoped: u64,
}

#[repr(C, packed)]
struct PathBeneathAttr {
    allowed_access: u64,
    parent_fd: i32,
}

const CREATE_RULESET_VERSION: u32 = 1;
const RULE_PATH_BENEATH: libc::c_int = 1;

fn abi() -> Result<u32, String> {
    // SAFETY: the version query takes no attribute.
    let v = unsafe {
        libc::syscall(
            libc::SYS_landlock_create_ruleset,
            std::ptr::null::<RulesetAttr>(),
            0usize,
            CREATE_RULESET_VERSION,
        )
    };
    if v < 1 {
        return Err(format!(
            "landlock_create_ruleset version query: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(v as u32)
}

/// A ruleset holding `rules`, made in the parent so the child only
/// restricts itself. Every rule must be added; one that cannot be is an
/// error naming its path. A right a file cannot carry is left out of its
/// rule, by what was opened.
fn build(handled: u64, scoped: u64, rules: &[(Grant, u64)]) -> Result<OwnedFd, String> {
    let attr = RulesetAttr {
        handled_access_fs: handled,
        handled_access_net: 0,
        scoped,
    };
    // A ruleset with no scope is the first field alone, as every
    // Landlock takes it; one with scopes is the whole attribute, which
    // only a kernel that has scopes is given (`Jail::scoped`).
    let size = if scoped == 0 {
        std::mem::size_of::<u64>()
    } else {
        std::mem::size_of::<RulesetAttr>()
    };
    // SAFETY: attr is a valid ruleset attribute at least `size` long.
    let fd = unsafe {
        libc::syscall(
            libc::SYS_landlock_create_ruleset,
            &attr as *const RulesetAttr,
            size,
            0u32,
        )
    };
    if fd < 0 {
        return Err(format!(
            "landlock_create_ruleset: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: the kernel returned a new descriptor that nothing else owns.
    let ruleset = unsafe { OwnedFd::from_raw_fd(fd as RawFd) };
    for (Grant { path, held, .. }, rights) in rules {
        let rights = match is_dir(held) {
            Ok(true) => *rights,
            Ok(false) => rights & access::ON_FILE,
            Err(e) => return Err(format!("fstat {}: {e}", path.display())),
        };
        if rights == 0 {
            continue;
        }
        let beneath = PathBeneathAttr {
            allowed_access: rights,
            parent_fd: held.as_raw_fd(),
        };
        // SAFETY: both descriptors are open; beneath is a path-beneath
        // attribute.
        let added = unsafe {
            libc::syscall(
                libc::SYS_landlock_add_rule,
                ruleset.as_raw_fd(),
                RULE_PATH_BENEATH,
                &beneath as *const PathBeneathAttr,
                0u32,
            )
        };
        if added != 0 {
            return Err(format!(
                "landlock_add_rule {} rights={rights:#x}: {}",
                path.display(),
                std::io::Error::last_os_error()
            ));
        }
    }
    Ok(ruleset)
}

/// `CLOSE_RANGE_CLOEXEC` of `linux/close_range.h` (Linux 5.11; Landlock
/// is 5.13, so a kernel that has a jail has this).
const CLOSE_RANGE_CLOEXEC: libc::c_uint = 1 << 2;

/// Runs in the child: marks every descriptor above the three standard
/// streams close-on-exec. Marked, not closed: the pipe the standard
/// library reports a failed `exec` through is among them and must live
/// until the `exec`.
fn close_inherited_at_exec() -> std::io::Result<()> {
    // SAFETY: close_range with this flag only sets a flag on the
    // caller's own descriptors.
    let marked = unsafe {
        libc::syscall(
            libc::SYS_close_range,
            3 as libc::c_uint,
            libc::c_uint::MAX,
            CLOSE_RANGE_CLOEXEC,
        )
    };
    if marked != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// Runs in the child between fork and exec: only system calls, no
/// allocation. The order matters: the bounding set can be emptied only
/// while CAP_SETPCAP is still held, and the filter goes in last so that
/// no step before it is filtered.
fn restrict_self(ruleset: RawFd, filter: &'static [libc::sock_filter]) -> std::io::Result<()> {
    // SAFETY: prctl with these arguments only sets a flag on the caller.
    if unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: ruleset is an open Landlock ruleset descriptor.
    if unsafe { libc::syscall(libc::SYS_landlock_restrict_self, ruleset, 0u32) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    close_inherited_at_exec()?;
    drop_capabilities()?;
    install(filter)
}

fn is_dir(held: &OwnedFd) -> std::io::Result<bool> {
    // SAFETY: an all-zero `stat` is a valid value of a plain C struct.
    let mut about: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: held is open and `about` is the struct the call fills in.
    if unsafe { libc::fstat(held.as_raw_fd(), &mut about) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(about.st_mode & libc::S_IFMT == libc::S_IFDIR)
}

fn is_char_device(path: &Path) -> bool {
    use std::os::unix::fs::FileTypeExt;
    std::fs::symlink_metadata(path)
        .map(|m| m.file_type().is_char_device())
        .unwrap_or(false)
}

fn is_root() -> bool {
    // SAFETY: both calls only read the caller's user ids.
    unsafe { libc::geteuid() == 0 || libc::getuid() == 0 }
}

/// The groups this process acts as: the effective one and the
/// supplementary ones.
fn groups() -> Vec<u32> {
    // SAFETY: getegid reads the caller's effective group id.
    let mut all = vec![unsafe { libc::getegid() }];
    // SAFETY: with a count of 0 getgroups writes nothing and returns
    // how many there are.
    let count = unsafe { libc::getgroups(0, std::ptr::null_mut()) };
    if count > 0 {
        let mut more = vec![0 as libc::gid_t; count as usize];
        // SAFETY: more holds `count` group ids, the size passed.
        let got = unsafe { libc::getgroups(count, more.as_mut_ptr()) };
        if got > 0 {
            all.extend(more.into_iter().take(got as usize));
        }
    }
    all
}

/// Root without capabilities is held to file modes like any user. So as
/// root the directory has to be root's, with every right for its owner,
/// and every directory above it has to let root in by its own mode bits:
/// the owner's where root owns it, a group's where root is in it, the
/// others' elsewhere. A command that could not use its directory failed
/// with a bare "Permission denied" (HARDEN-1 review, gap 4).
fn usable_without_capabilities(dir: &Path) -> Result<(), String> {
    use std::os::unix::fs::MetadataExt;
    if !is_root() {
        return Ok(());
    }
    const WAYS: &str = "run the harness as that directory's user, or move the run under \
                        directories root's own mode bits let it into";
    let real = std::fs::canonicalize(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let found = std::fs::metadata(&real).map_err(|e| format!("{}: {e}", real.display()))?;
    if found.uid() != 0 {
        return Err(format!(
            "{} belongs to uid {} and the harness runs as root, whose command holds no capability in this jail; {WAYS}",
            dir.display(),
            found.uid()
        ));
    }
    if found.mode() & 0o700 != 0o700 {
        return Err(format!(
            "{} has mode {:o}, which does not let its owner list, write and enter it, and the harness runs as root, whose command holds no capability in this jail; {WAYS}",
            dir.display(),
            found.mode() & 0o7777
        ));
    }
    let groups = groups();
    for above in real.ancestors().skip(1) {
        let found = std::fs::metadata(above).map_err(|e| format!("{}: {e}", above.display()))?;
        let bits = if found.uid() == 0 {
            found.mode() >> 6
        } else if groups.contains(&found.gid()) {
            found.mode() >> 3
        } else {
            found.mode()
        };
        if bits & 0o1 == 0 {
            return Err(format!(
                "{} lies under {}, which root cannot enter by its mode bits alone (owner uid {}, mode {:o}), and the harness runs as root, whose command holds no capability in this jail; {WAYS}",
                dir.display(),
                above.display(),
                found.uid(),
                found.mode() & 0o7777
            ));
        }
    }
    Ok(())
}

/// `struct __user_cap_header_struct` and `struct __user_cap_data_struct`
/// of `linux/capability.h`, version 3 (two data words).
#[repr(C)]
struct CapHeader {
    version: u32,
    pid: libc::c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CapData {
    effective: u32,
    permitted: u32,
    inheritable: u32,
}

const CAP_VERSION_3: u32 = 0x2008_0522;
const CAP_SETPCAP: u32 = 8;
/// One more than the highest capability number the two data words hold.
const CAP_WORDS_END: libc::c_ulong = 64;

/// Whether a root process can do what [`CAPABILITIES_DROPPED`] names:
/// `setpcap` is whether it holds CAP_SETPCAP, `bounding_empty` whether
/// its bounding set is empty already. Emptying the set takes CAP_SETPCAP,
/// and a set that is empty needs no emptying: a root process started
/// with every capability dropped can still make a jail (second review,
/// JC-2; before, it was refused).
fn root_can_drop(setpcap: bool, bounding_empty: bool) -> bool {
    setpcap || bounding_empty
}

/// Whether this process's bounding set holds no capability.
fn bounding_set_is_empty() -> bool {
    for cap in 0..CAP_WORDS_END {
        // SAFETY: prctl with these arguments reads the caller's bounding
        // set only.
        match unsafe { libc::prctl(libc::PR_CAPBSET_READ, cap, 0, 0, 0) } {
            1 => return false,
            0 => {}
            _ => break, // past the kernel's last capability
        }
    }
    true
}

/// Whether the child will be able to drop its capabilities. A user that
/// is not root holds none to drop. For root the child zeroes its three
/// sets, which needs no capability, and no-new-privileges (set first,
/// always) keeps `exec` from giving back what the process does not hold
/// (measured 2026-12-24, kernel 6.18: capabilities zeroed, bounding set
/// full, `exec` gives none). The bounding set is emptied as well, as a
/// second line that does not rest on no-new-privileges, and that takes
/// CAP_SETPCAP unless the set is empty already; a root process that
/// cannot empty it is refused here, before anything is started.
fn can_drop_capabilities() -> Result<(), String> {
    if !is_root() {
        return Ok(());
    }
    let header = CapHeader {
        version: CAP_VERSION_3,
        pid: 0,
    };
    let mut data = [CapData {
        effective: 0,
        permitted: 0,
        inheritable: 0,
    }; 2];
    // SAFETY: header and data are the version 3 structures capget fills.
    let got = unsafe {
        libc::syscall(
            libc::SYS_capget,
            &header as *const CapHeader,
            data.as_mut_ptr(),
        )
    };
    if got != 0 {
        return Err(format!("capget: {}", std::io::Error::last_os_error()));
    }
    let setpcap = data[0].effective & (1 << CAP_SETPCAP) != 0;
    if !root_can_drop(setpcap, bounding_set_is_empty()) {
        return Err(
            "the harness runs as root without CAP_SETPCAP and with capabilities left in its bounding set, so its command could not empty that set; run it as a user that is not root, or with every capability dropped"
                .to_string(),
        );
    }
    Ok(())
}

/// Runs in the child: empties the bounding set, clears the ambient set
/// and zeroes the three sets the child holds. As root a capability that
/// cannot be taken out of the bounding set fails the spawn: the jail's
/// name says the set is empty ([`can_drop_capabilities`] refuses such a
/// process before). A user that is not root may lack the right to drop
/// it and gets nothing from it.
fn drop_capabilities() -> std::io::Result<()> {
    for cap in 0..CAP_WORDS_END {
        // SAFETY: prctl with these arguments reads or shrinks the
        // caller's bounding set only.
        let held = unsafe { libc::prctl(libc::PR_CAPBSET_READ, cap, 0, 0, 0) };
        if held < 0 {
            break; // past the kernel's last capability
        }
        // SAFETY: as above.
        if held == 1
            && unsafe { libc::prctl(libc::PR_CAPBSET_DROP, cap, 0, 0, 0) } != 0
            && is_root()
        {
            return Err(std::io::Error::last_os_error());
        }
    }
    // SAFETY: prctl with these arguments clears the caller's ambient set.
    if unsafe {
        libc::prctl(
            libc::PR_CAP_AMBIENT,
            libc::PR_CAP_AMBIENT_CLEAR_ALL,
            0,
            0,
            0,
        )
    } != 0
    {
        return Err(std::io::Error::last_os_error());
    }
    let header = CapHeader {
        version: CAP_VERSION_3,
        pid: 0,
    };
    let none = [CapData {
        effective: 0,
        permitted: 0,
        inheritable: 0,
    }; 2];
    // SAFETY: header and none are the version 3 structures capset reads.
    if unsafe { libc::syscall(libc::SYS_capset, &header as *const CapHeader, none.as_ptr()) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// `AUDIT_ARCH_*` of `linux/audit.h` for the architecture this crate is
/// built for: what a native call's `seccomp_data.arch` holds.
/// Only where an argument's low word is where the filter reads it and a
/// call's number is the native table's own: little endian with 64-bit
/// pointers. Big-endian aarch64 shares AUDIT_ARCH_AARCH64 and would have
/// the filter read the high words (allowing what it names), and x32
/// shares x86_64's with numbers the filter fails (second review, JC-4).
#[cfg(all(
    target_arch = "x86_64",
    target_endian = "little",
    target_pointer_width = "64"
))]
const NATIVE: Option<u32> = Some(0xC000_003E);
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_pointer_width = "64"
))]
const NATIVE: Option<u32> = Some(0xC000_00B7);
#[cfg(not(all(
    any(target_arch = "x86_64", target_arch = "aarch64"),
    target_endian = "little",
    target_pointer_width = "64"
)))]
const NATIVE: Option<u32> = None;

// `linux/bpf_common.h`: BPF_LD|BPF_W|BPF_ABS, BPF_ALU|BPF_AND|BPF_K,
// BPF_JMP|BPF_JEQ|BPF_K, BPF_JMP|BPF_JGE|BPF_K, BPF_JMP|BPF_JSET|BPF_K,
// BPF_RET|BPF_K. `linux/seccomp.h`: the actions.
const LOAD: u16 = 0x20;
const AND: u16 = 0x54;
const JEQ: u16 = 0x15;
const JGE: u16 = 0x35;
const JSET: u16 = 0x45;
const RET: u16 = 0x06;
const KILL_PROCESS: u32 = 0x8000_0000;
const ERRNO: u32 = 0x0005_0000;
const ALLOW: u32 = 0x7fff_0000;
/// Offsets in `struct seccomp_data`: the number, the table, and the low
/// words of the first three arguments (both architectures are little
/// endian, and each argument is 64 bits from offset 16).
const NR: u32 = 0;
const ARCH: u32 = 4;
const ARG0: u32 = 16;
const ARG1: u32 = 24;
const ARG2: u32 = 32;
/// `__X32_SYSCALL_BIT`: x32 calls share x86_64's `arch` and set this bit.
const OUTSIDE_TABLE: u32 = 0x4000_0000;
/// `CLONE_NEWUSER` of `linux/sched.h`: in the flags of `unshare` and of
/// `clone`, whose first argument they are on both architectures.
const CLONE_NEWUSER: u32 = 0x1000_0000;
/// `SOCK_TYPE_MASK` of `linux/net.h`: the type of a socket without the
/// flags (`SOCK_CLOEXEC`, `SOCK_NONBLOCK`) carried beside it.
const SOCK_TYPE_MASK: u32 = 0xf;

const fn stmt(code: u16, k: u32) -> libc::sock_filter {
    libc::sock_filter {
        code,
        jt: 0,
        jf: 0,
        k,
    }
}

const fn jump(code: u16, k: u32, jt: u8, jf: u8) -> libc::sock_filter {
    libc::sock_filter { code, jt, jf, k }
}

const fn errno(e: libc::c_int) -> libc::sock_filter {
    stmt(RET, ERRNO | e as u32)
}

const fn call(nr: libc::c_long, jt: u8, jf: u8) -> libc::sock_filter {
    jump(JEQ, nr as u32, jt, jf)
}

/// What every filter starts with, instructions 0 to 12. A call of
/// another architecture's table ends the process: its numbers mean other
/// calls, so no rule on numbers holds for it. A number outside the
/// native table fails as an unknown call. `clone3` fails as an unknown
/// call too: its flags are behind a pointer a filter cannot follow, and
/// a C library that gets ENOSYS falls back to `clone`. The three keyring
/// calls and `setns` fail with EPERM.
const HEAD: [libc::sock_filter; 13] = [
    stmt(LOAD, ARCH),
    jump(
        JEQ,
        match NATIVE {
            Some(arch) => arch,
            None => 0,
        },
        1,
        0,
    ),
    stmt(RET, KILL_PROCESS),
    stmt(LOAD, NR),
    jump(JGE, OUTSIDE_TABLE, 0, 1),
    errno(libc::ENOSYS),
    call(libc::SYS_clone3, 0, 1),
    errno(libc::ENOSYS),
    call(libc::SYS_add_key, 3, 0),
    call(libc::SYS_request_key, 2, 0),
    call(libc::SYS_keyctl, 1, 0),
    call(libc::SYS_setns, 0, 1),
    errno(libc::EPERM),
];

#[cfg(not(target_arch = "s390x"))]
const KEXEC_FILE_LOAD: libc::c_long = libc::SYS_kexec_file_load;
/// libc has no name for it on s390x, where only the crates above are checked
/// (`scripts/verify/crate_bits.sh`); no filter is set there.
#[cfg(target_arch = "s390x")]
const KEXEC_FILE_LOAD: libc::c_long = 381;

/// The calls that administer a machine or watch the kernel at work, which no
/// ordinary command makes: they fail with EPERM, what the kernel says itself
/// to most of them from a process without capabilities, and are refused here
/// so that none of the code behind them is reached.
///
/// Left open, each for a reason: `ptrace`, `process_vm_readv`,
/// `process_vm_writev` and `kcmp`, which debuggers use on a command's own
/// processes (Landlock keeps them from others); `personality`, by which a
/// debugger turns address randomisation off; `mbind`, `set_mempolicy`,
/// `migrate_pages` and `move_pages`, which CUDA and NUMA libraries call;
/// `adjtimex` and `clock_adjtime`, which also only read the clock's state;
/// `chroot`, which gives nothing without a capability; `name_to_handle_at`,
/// which names a file and opens none; `fanotify_init`, which without a
/// capability is another `inotify`; and `modify_ldt`, which old programs and
/// Wine use.
const ADMINISTRATION: [libc::c_long; if cfg!(target_arch = "x86_64") { 34 } else { 32 }] = [
    // Programs, probes and page faults of the kernel's own.
    libc::SYS_bpf,
    libc::SYS_perf_event_open,
    libc::SYS_userfaultfd,
    libc::SYS_lookup_dcookie,
    libc::SYS_syslog,
    // Mounts. `open_tree_attr` (Linux 6.15) has the same number everywhere
    // and no name in libc yet.
    libc::SYS_mount,
    libc::SYS_umount2,
    libc::SYS_pivot_root,
    libc::SYS_fsopen,
    libc::SYS_fsconfig,
    libc::SYS_fsmount,
    libc::SYS_fspick,
    libc::SYS_move_mount,
    libc::SYS_open_tree,
    467,
    libc::SYS_mount_setattr,
    // A file by its handle, past every directory above it.
    libc::SYS_open_by_handle_at,
    // Modules and other kernels.
    libc::SYS_init_module,
    libc::SYS_finit_module,
    libc::SYS_delete_module,
    libc::SYS_kexec_load,
    KEXEC_FILE_LOAD,
    // The machine's disks, clock and power.
    libc::SYS_quotactl,
    libc::SYS_quotactl_fd,
    libc::SYS_swapon,
    libc::SYS_swapoff,
    libc::SYS_acct,
    libc::SYS_reboot,
    libc::SYS_settimeofday,
    libc::SYS_clock_settime,
    libc::SYS_vhangup,
    libc::SYS_nfsservctl,
    // The machine's ports.
    #[cfg(target_arch = "x86_64")]
    libc::SYS_iopl,
    #[cfg(target_arch = "x86_64")]
    libc::SYS_ioperm,
];

/// What every filter puts after the head: each call of [`ADMINISTRATION`]
/// jumps to the last instruction, which refuses, and any other number goes
/// past it.
const NO_ADMINISTRATION: [libc::sock_filter; ADMINISTRATION.len() + 1] = {
    let mut all = [errno(libc::EPERM); ADMINISTRATION.len() + 1];
    let last = ADMINISTRATION.len() - 1;
    assert!(last <= u8::MAX as usize, "a jump is at most 255");
    let mut at = 0;
    while at < last {
        all[at] = call(ADMINISTRATION[at], (last - at) as u8, 0);
        at += 1;
    }
    all[last] = call(ADMINISTRATION[last], 0, 1);
    all
};
const ADMIN: usize = NO_ADMINISTRATION.len();

/// What every filter ends with, six instructions: `unshare` and `clone`
/// fail with EPERM when their flags ask for a new user namespace, and
/// everything that reached here is allowed. It comes last because it
/// replaces the number in the accumulator with the flags.
const TAIL: [libc::sock_filter; 6] = [
    call(libc::SYS_unshare, 1, 0),
    call(libc::SYS_clone, 0, 3),
    stmt(LOAD, ARG0),
    jump(JSET, CLONE_NEWUSER, 0, 1),
    errno(libc::EPERM),
    stmt(RET, ALLOW),
];

/// What a closed network says to `socket`, two instructions: no family.
const NO_SOCKET: [libc::sock_filter; 2] = [call(libc::SYS_socket, 0, 1), errno(libc::EACCES)];

/// What the internet says to `socket`, seven instructions: IPv4 and IPv6
/// jump to the tail's last instruction, which allows, and so does the
/// routing protocol of the netlink family; every other family, and every
/// other netlink protocol, jumps to the last instruction of [`PAIRS`],
/// which refuses with EACCES.
const INTERNET_SOCKETS: [libc::sock_filter; 7] = [
    call(libc::SYS_socket, 0, 6),
    stmt(LOAD, ARG0),
    jump(JEQ, libc::AF_INET as u32, 19, 0),
    jump(JEQ, libc::AF_INET6 as u32, 18, 0),
    jump(JEQ, libc::AF_NETLINK as u32, 0, 11),
    stmt(LOAD, ARG2),
    jump(JEQ, libc::NETLINK_ROUTE as u32, 15, 9),
];

/// What both networks put before the tail, ten instructions:
/// `io_uring_setup` fails with the error its manual page gives for a
/// refused call, and `socketpair` is allowed for stream and
/// sequenced-packet pairs of the Unix family only (jumping to the tail's
/// last instruction) and fails with EACCES for any other family or type.
/// The family is read because the kernel makes both sockets before it
/// asks the family whether it pairs: without the check a jailed command
/// still reached every family's own code, and a family that does pair
/// (TIPC) gave a pair (second review, JC-3).
const PAIRS: [libc::sock_filter; 10] = [
    call(libc::SYS_io_uring_setup, 0, 1),
    errno(libc::EPERM),
    call(libc::SYS_socketpair, 0, 7),
    stmt(LOAD, ARG0),
    jump(JEQ, libc::AF_UNIX as u32, 0, 4),
    stmt(LOAD, ARG1),
    stmt(AND, SOCK_TYPE_MASK),
    jump(JEQ, libc::SOCK_STREAM as u32, 7, 0),
    jump(JEQ, libc::SOCK_SEQPACKET as u32, 6, 0),
    errno(libc::EACCES),
];

/// What a jail with the GPU puts after the head, eight instructions: a
/// sequenced-packet socket of the Unix family is allowed, which CUDA makes
/// twice when it starts (once to ask for NVIDIA's sharing daemon, once to
/// listen under a name of its own), and everything else goes on to what the
/// network says, with the call's number loaded again.
const CUDA_SOCKET: [libc::sock_filter; 8] = [
    call(libc::SYS_socket, 0, 6),
    stmt(LOAD, ARG0),
    jump(JEQ, libc::AF_UNIX as u32, 0, 4),
    stmt(LOAD, ARG1),
    stmt(AND, SOCK_TYPE_MASK),
    jump(JEQ, libc::SOCK_SEQPACKET as u32, 0, 1),
    stmt(RET, ALLOW),
    stmt(LOAD, NR),
];

/// What a closed network adds for a jail with the GPU, two instructions:
/// the socket CUDA makes connects to nobody. The error is the one a machine
/// without NVIDIA's sharing daemon gives, so CUDA goes on without it.
const NO_CONNECTION: [libc::sock_filter; 2] = [call(libc::SYS_connect, 0, 1), errno(libc::ENOENT)];

const fn joined<const N: usize>(parts: &[&[libc::sock_filter]]) -> [libc::sock_filter; N] {
    let mut all = [stmt(RET, KILL_PROCESS); N];
    let (mut at, mut part) = (0, 0);
    while part < parts.len() {
        let mut i = 0;
        while i < parts[part].len() {
            all[at] = parts[part][i];
            at += 1;
            i += 1;
        }
        part += 1;
    }
    assert!(at == N, "the parts do not fill the filter");
    all
}

/// The filter with the internet open.
static INTERNET_NETWORK: [libc::sock_filter; 36 + ADMIN] =
    joined(&[&HEAD, &NO_ADMINISTRATION, &INTERNET_SOCKETS, &PAIRS, &TAIL]);
/// The filter with the network closed.
static CLOSED_NETWORK: [libc::sock_filter; 31 + ADMIN] =
    joined(&[&HEAD, &NO_ADMINISTRATION, &NO_SOCKET, &PAIRS, &TAIL]);
/// The two for a jail with the GPU.
static INTERNET_AND_CUDA: [libc::sock_filter; 44 + ADMIN] = joined(&[
    &HEAD,
    &NO_ADMINISTRATION,
    &CUDA_SOCKET,
    &INTERNET_SOCKETS,
    &PAIRS,
    &TAIL,
]);
static CLOSED_BUT_CUDA: [libc::sock_filter; 41 + ADMIN] = joined(&[
    &HEAD,
    &NO_ADMINISTRATION,
    &CUDA_SOCKET,
    &NO_CONNECTION,
    &NO_SOCKET,
    &PAIRS,
    &TAIL,
]);

/// The call filter of a jail with this network, with the GPU or without.
fn filter_for(network: Network, gpu: bool) -> &'static [libc::sock_filter] {
    match (network, gpu) {
        (Network::Internet, false) => &INTERNET_NETWORK,
        (Network::Closed, false) => &CLOSED_NETWORK,
        (Network::Internet, true) => &INTERNET_AND_CUDA,
        (Network::Closed, true) => &CLOSED_BUT_CUDA,
    }
}

/// Whether this machine can hold the jail's filter: its
/// architecture and the two actions it uses.
fn can_filter() -> Result<(), String> {
    if NATIVE.is_none() {
        return Err(format!(
            "the call filter is written for little-endian 64-bit x86_64 and aarch64; \
             this is {}{}",
            std::env::consts::ARCH,
            if cfg!(target_endian = "big") {
                ", big-endian"
            } else {
                ""
            }
        ));
    }
    for action in [KILL_PROCESS, ERRNO] {
        // SAFETY: the query reads one u32.
        let known = unsafe {
            libc::syscall(
                libc::SYS_seccomp,
                libc::SECCOMP_GET_ACTION_AVAIL,
                0u32,
                &action as *const u32,
            )
        };
        if known != 0 {
            return Err(format!(
                "seccomp does not offer filter action {action:#x}: {}",
                std::io::Error::last_os_error()
            ));
        }
    }
    Ok(())
}

/// Runs in the child: installs `filter`. No-new-privileges is set
/// already, which an unprivileged process needs to install a filter.
fn install(filter: &'static [libc::sock_filter]) -> std::io::Result<()> {
    let program = libc::sock_fprog {
        len: filter.len() as libc::c_ushort,
        filter: filter.as_ptr() as *mut libc::sock_filter,
    };
    // SAFETY: program names a static filter of the stated length, which
    // the kernel copies and does not write.
    let installed = unsafe {
        libc::syscall(
            libc::SYS_seccomp,
            libc::SECCOMP_SET_MODE_FILTER,
            0u32,
            &program as *const libc::sock_fprog,
        )
    };
    if installed != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `filter`'s answer to a call of table `arch`, number `nr` and
    /// first three arguments `args`, by the meaning `linux/filter.h` gives
    /// the six instructions it uses. A step past the last instruction is
    /// a fault of the filter and panics here; the kernel would refuse to
    /// load it.
    fn answer(filter: &[libc::sock_filter], arch: u32, nr: u32, args: [u32; 3]) -> u32 {
        let (mut at, mut a) = (0usize, 0u32);
        loop {
            let i = filter[at];
            at += 1;
            match (i.code, i.k) {
                (LOAD, NR) => a = nr,
                (LOAD, ARCH) => a = arch,
                (LOAD, ARG0) => a = args[0],
                (LOAD, ARG1) => a = args[1],
                (LOAD, ARG2) => a = args[2],
                (AND, k) => a &= k,
                (JEQ, k) => at += usize::from(if a == k { i.jt } else { i.jf }),
                (JGE, k) => at += usize::from(if a >= k { i.jt } else { i.jf }),
                (JSET, k) => at += usize::from(if a & k != 0 { i.jt } else { i.jf }),
                (RET, k) => return k,
                other => panic!("an instruction the filter should not hold: {other:?}"),
            }
        }
    }

    const fn refused(e: i32) -> u32 {
        ERRNO | e as u32
    }

    /// Second review, JC-2: a root process is refused only when it can
    /// neither empty its bounding set nor has it empty already.
    #[test]
    fn root_is_refused_only_when_a_capability_would_stay_in_the_bounding_set() {
        assert!(root_can_drop(true, false));
        assert!(root_can_drop(true, true));
        assert!(root_can_drop(false, true));
        assert!(!root_can_drop(false, false));
        // This process: what the kernel says of its own set agrees with
        // the status file.
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        let bounding = status
            .lines()
            .find_map(|l| l.strip_prefix("CapBnd:"))
            .map(|hex| u64::from_str_radix(hex.trim(), 16).unwrap())
            .unwrap();
        assert_eq!(bounding_set_is_empty(), bounding == 0);
    }

    /// Every branch of the four filters, the ones this kernel cannot show
    /// too: it is built without x32, so a number past the table fails
    /// there with or without a filter (`tests/closes.rs` runs the rest
    /// against the kernel).
    #[test]
    fn the_filters_refuse_what_they_name_end_another_table_and_allow_the_rest() {
        let Some(native) = NATIVE else {
            eprintln!(
                "NOT CHECKED (machine): there is no call filter for this architecture \
                 ({}), so none of its branches was read.",
                std::env::consts::ARCH
            );
            return;
        };
        let nr = |n: libc::c_long| n as u32;
        let (socket, uring, pair) = (
            nr(libc::SYS_socket),
            nr(libc::SYS_io_uring_setup),
            nr(libc::SYS_socketpair),
        );
        let (unshare, clone, clone3) = (
            nr(libc::SYS_unshare),
            nr(libc::SYS_clone),
            nr(libc::SYS_clone3),
        );
        let keys = [
            nr(libc::SYS_add_key),
            nr(libc::SYS_request_key),
            nr(libc::SYS_keyctl),
        ];
        let setns = nr(libc::SYS_setns);
        // The flags of a thread and of a fork, as glibc passes them:
        // neither asks for a user namespace.
        let (thread, fork) = (0x003d_0f00u32, 0x0120_0011u32);
        let (cloexec, nonblock) = (0x8_0000u32, 0x800u32);
        let connect = nr(libc::SYS_connect);
        // The refused calls by the numbers of the kernel's own tables, not by
        // the filter's list.
        #[cfg(target_arch = "x86_64")]
        let administration = [
            103, 153, 155, 163, 164, 165, 166, 167, 168, 169, 172, 173, 175, 176, 179, 180, 212,
            227, 246, 298, 304, 313, 320, 321, 323, 428, 429, 430, 431, 432, 433, 442, 443, 467u32,
        ];
        #[cfg(not(target_arch = "x86_64"))]
        let administration = [
            18, 39, 40, 41, 42, 58, 60, 89, 104, 105, 106, 112, 116, 142, 170, 224, 225, 241, 265,
            273, 280, 282, 294, 428, 429, 430, 431, 432, 433, 442, 443, 467u32,
        ];
        for (name, network, gpu) in [
            ("internet", Network::Internet, false),
            ("closed", Network::Closed, false),
            ("internet and the GPU", Network::Internet, true),
            ("closed but the GPU", Network::Closed, true),
        ] {
            let (filter, closed) = (filter_for(network, gpu), network == Network::Closed);
            let ask = |n: u32, [a, b]: [u32; 2]| answer(filter, native, n, [a, b, u32::MAX]);
            // Both networks: user namespaces, clone3, setns and the
            // keyrings.
            for flags in [CLONE_NEWUSER, CLONE_NEWUSER | 0x11, u32::MAX] {
                for call in [unshare, clone] {
                    assert_eq!(ask(call, [flags, 0]), refused(libc::EPERM), "{name} {call}");
                }
            }
            for flags in [
                0,
                thread,
                fork,
                !CLONE_NEWUSER,
                0x4000_0000, /* NEWNET */
            ] {
                for call in [unshare, clone] {
                    assert_eq!(ask(call, [flags, 0]), ALLOW, "{name} {call} {flags:#x}");
                }
            }
            // The second argument is not the flags.
            assert_eq!(ask(clone, [fork, CLONE_NEWUSER]), ALLOW, "{name}");
            for args in [[0, 0], [CLONE_NEWUSER, 0], [u32::MAX; 2]] {
                assert_eq!(ask(clone3, args), refused(libc::ENOSYS), "{name}");
                for key in keys {
                    assert_eq!(ask(key, args), refused(libc::EPERM), "{name} {key}");
                }
                // Whatever kind of namespace its second argument names
                // (0 is any kind).
                assert_eq!(ask(setns, args), refused(libc::EPERM), "{name} setns");
            }
            // The network.
            let stream = libc::SOCK_STREAM as u32;
            let packets = libc::SOCK_SEQPACKET as u32;
            let datagram = libc::SOCK_DGRAM as u32;
            let unix = libc::AF_UNIX as u32;
            for args in [[0, 0], [1, stream], [u32::MAX; 2]] {
                assert_eq!(ask(uring, args), refused(libc::EPERM), "{name}");
            }
            for kind in [stream, packets] {
                for flags in [0, cloexec, nonblock, cloexec | nonblock] {
                    assert_eq!(ask(pair, [unix, kind | flags]), ALLOW, "{name} {kind}");
                    // No other family pairs, whatever the type:
                    // none (0), IPv4 (2), netlink (16), TIPC (30),
                    // VSOCK (40) and a number that names none.
                    for family in [0, 2, 16, 30, 40, u32::MAX] {
                        assert_eq!(
                            ask(pair, [family, kind | flags]),
                            refused(libc::EACCES),
                            "{name} family {family} {kind}"
                        );
                    }
                }
            }
            // Datagram, raw (3), reliable datagram (4), packet (10)
            // and no type at all, with and without the flags, in
            // the Unix family and in another.
            for kind in [datagram, 3, 4, 10, 0, 6, 15] {
                for flags in [0, cloexec, nonblock] {
                    for family in [unix, 2] {
                        assert_eq!(
                            ask(pair, [family, kind | flags]),
                            refused(libc::EACCES),
                            "{name} {family} {kind}"
                        );
                    }
                }
            }
            // `socket`, every family there is and some that name none:
            // the internet makes IPv4 (2) and IPv6 (10) of any type and
            // protocol, and netlink (16) for the routing protocol (0)
            // only; the closed network makes none; and with the GPU both
            // make sequenced packets in the Unix family.
            for family in (0..64).chain([256 + 2, u32::MAX]) {
                for kind in [
                    stream,
                    datagram,
                    3,
                    packets,
                    packets | cloexec,
                    packets | nonblock,
                    stream | cloexec,
                    u32::MAX,
                ] {
                    for protocol in [0, 4, 6, 15, u32::MAX] {
                        let made = !closed
                            && (matches!(family, 2 | 10) || (family, protocol) == (16, 0))
                            || gpu && family == unix && kind & 0xf == packets;
                        assert_eq!(
                            answer(filter, native, socket, [family, kind, protocol]),
                            if made { ALLOW } else { refused(libc::EACCES) },
                            "{name} socket({family}, {kind}, {protocol})"
                        );
                    }
                }
            }
            // Numbers outside the table, whatever they would name.
            for n in [
                OUTSIDE_TABLE,
                OUTSIDE_TABLE | socket,
                OUTSIDE_TABLE | unshare,
                OUTSIDE_TABLE | keys[2],
                u32::MAX,
            ] {
                assert_eq!(ask(n, [0, 0]), refused(libc::ENOSYS), "{name} {n:#x}");
            }
            // AUDIT_ARCH_I386, where 359 is socket, 102 socketcall and
            // 310 unshare, and two words that are no table at all.
            for arch in [0x4000_0003, 0, native ^ 1] {
                for n in [0, 102, 310, 359, socket, unshare, clone3, OUTSIDE_TABLE] {
                    for args in [[0, 0, 0], [CLONE_NEWUSER, datagram, 0], [2, stream, 0]] {
                        assert_eq!(
                            answer(filter, arch, n, args),
                            KILL_PROCESS,
                            "{name} {arch:#x} {n}"
                        );
                    }
                }
            }
            // Every other number of the table is allowed, whatever its
            // arguments: nothing else is read.
            let named = [
                socket, uring, pair, unshare, clone, clone3, keys[0], keys[1], keys[2], setns,
            ];
            let to_nobody = closed && gpu;
            let refused_too = |n: &u32| administration.contains(n);
            let open =
                |n: &u32| !named.contains(n) && !refused_too(n) && !(to_nobody && *n == connect);
            for n in (0..4096).filter(open) {
                for args in [[0, 0], [CLONE_NEWUSER, datagram], [u32::MAX; 2]] {
                    assert_eq!(ask(n, args), ALLOW, "{name} {n}");
                }
            }
            for n in administration {
                for args in [[0, 0], [CLONE_NEWUSER, datagram], [u32::MAX; 2]] {
                    assert_eq!(ask(n, args), refused(libc::EPERM), "{name} {n}");
                }
            }
            // What debuggers, CUDA and reading the clock need, by name.
            for n in [
                libc::SYS_ptrace,
                libc::SYS_process_vm_readv,
                libc::SYS_process_vm_writev,
                libc::SYS_kcmp,
                libc::SYS_personality,
                libc::SYS_mbind,
                libc::SYS_set_mempolicy,
                libc::SYS_migrate_pages,
                libc::SYS_move_pages,
                libc::SYS_adjtimex,
                libc::SYS_clock_adjtime,
                libc::SYS_chroot,
                libc::SYS_name_to_handle_at,
                libc::SYS_fanotify_init,
                libc::SYS_io_uring_enter,
                libc::SYS_pidfd_open,
            ] {
                assert_eq!(ask(nr(n), [CLONE_NEWUSER, datagram]), ALLOW, "{name} {n}");
            }
            assert_eq!(
                ask(connect, [3, 0]),
                if to_nobody {
                    refused(libc::ENOENT)
                } else {
                    ALLOW
                },
                "{name}"
            );
        }
    }

    /// The jump of every instruction lands inside its filter and no
    /// path runs off its end, for any accumulator: the shape the kernel
    /// checks before it takes a filter.
    #[test]
    fn every_jump_of_the_filters_lands_inside_and_every_path_returns() {
        for filter in [
            &INTERNET_NETWORK[..],
            &CLOSED_NETWORK,
            &INTERNET_AND_CUDA,
            &CLOSED_BUT_CUDA,
        ] {
            let last = filter.len() - 1;
            assert_eq!((filter[last].code, filter[last].k), (RET, ALLOW));
            for (at, i) in filter.iter().enumerate() {
                match i.code {
                    JEQ | JGE | JSET => {
                        for hop in [i.jt, i.jf] {
                            assert!(at + 1 + usize::from(hop) <= last, "instruction {at}");
                        }
                    }
                    RET => {}
                    LOAD | AND => assert!(at < last, "instruction {at} falls off the end"),
                    other => panic!("instruction {at}: code {other:#x}"),
                }
                if i.code == LOAD {
                    assert!(
                        [NR, ARCH, ARG0, ARG1, ARG2].contains(&i.k),
                        "instruction {at}"
                    );
                }
            }
        }
    }

    /// The file that names the servers is given where a link leads out of
    /// what every jail reads, and nothing else is: not a file already
    /// granted, not a directory, not a link to nothing.
    #[test]
    fn the_resolver_file_is_granted_only_where_a_link_leads_out_of_the_system_directories() {
        let dir = std::env::temp_dir().join(format!("om-jail-resolver-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("run/there")).unwrap();
        let dir = std::fs::canonicalize(&dir).unwrap();
        let file = dir.join("run/resolv.conf");
        std::fs::write(&file, "nameserver 127.0.0.53\n").unwrap();
        let link = |name: &str, to: &Path| {
            let at = dir.join(name);
            std::os::unix::fs::symlink(to, &at).unwrap();
            at
        };
        assert_eq!(resolver_file(&link("out", &file)), Some(file.clone()));
        assert_eq!(resolver_file(&file), Some(file.clone()));
        assert_eq!(resolver_file(&link("dir", &dir.join("run/there"))), None);
        assert_eq!(resolver_file(&link("none", &dir.join("absent"))), None);
        // Under a system directory it is granted already.
        for held in ["/etc/hosts", "/etc/passwd"] {
            if Path::new(held).is_file() {
                assert_eq!(resolver_file(Path::new(held)), None, "{held}");
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The rules of the two networks differ in that one file, and it is the
    /// internet's. Shown only where `/etc/resolv.conf` is such a link.
    #[test]
    fn the_resolver_file_is_a_rule_of_the_open_network_alone() {
        let rules = |network| {
            Jail::new(Vec::new(), Vec::new(), network)
                .unwrap()
                .rules(Path::new("/tmp"))
                .unwrap()
        };
        let (open, closed) = (rules(Network::Internet), rules(Network::Closed));
        let file = resolver_file(Path::new(RESOLVER));
        if file.is_none() {
            println!(
                "NOT CHECKED (machine): {RESOLVER} leads to no file outside the system directories"
            );
        }
        let more: Vec<_> = open.iter().filter(|r| !closed.contains(r)).collect();
        assert_eq!(
            more,
            file.map(|f| (f, access::READ_FILE))
                .iter()
                .collect::<Vec<_>>()
        );
        assert!(closed.iter().all(|r| open.contains(r)));
    }

    /// The option opens the files of the GPUs, not what the driver puts
    /// beside them.
    #[test]
    fn a_gpus_file_is_nvidia_and_a_number() {
        for name in ["nvidia0", "nvidia1", "nvidia12"] {
            assert!(is_gpu(name), "{name}");
        }
        for name in [
            "nvidia",
            "nvidiactl",
            "nvidia-uvm",
            "nvidia-uvm-tools",
            "nvidia-modeset",
            "nvidia-caps",
            "nvidia0a",
            "nvidia 0",
            "xnvidia0",
            "tty0",
        ] {
            assert!(!is_gpu(name), "{name}");
        }
    }

    /// What the GPU option opens beside the device files, run against this
    /// kernel: the jail is made with `/dev/null` in the place of a GPU's
    /// file, since no such machine is needed to show the sockets. `tests/gpu.rs`
    /// starts CUDA itself where there is one.
    #[test]
    fn a_jail_with_the_gpu_names_a_thread_and_keeps_other_processes() {
        // As CUDA does it: the first thread writes the name of a second one,
        // in a process the command's shell started.
        const NAME: &str = r#"
import os, sys, threading
hold, told = threading.Event(), threading.Event()
t = threading.Thread(target=lambda: (told.set(), hold.wait())); t.start(); told.wait()
at = "/proc/self/task/%d/comm" % t.native_id
try:
    with open(at, "w") as f: f.write("named")
except OSError as e:
    print("refused", e.errno)
print(open(at).read().strip() == "named")
for name in ("mem", "environ"):
    try:
        open("/proc/%s/%s" % (sys.argv[1], name), "rb").close(); print(name, "opens")
    except OSError as e:
        print(name, "closed")
hold.set()
"#;
        let work = std::env::temp_dir().join(format!("om-jail-names-{}", std::process::id()));
        std::fs::create_dir_all(&work).unwrap();
        std::fs::write(work.join("name.py"), NAME).unwrap();
        let mut other = Command::new("sleep").arg("60").spawn().unwrap();
        let line = format!("python3 name.py {}; exit $?", other.id());
        let mut said = Vec::new();
        let plain = Jail::new(Vec::new(), Vec::new(), Network::Closed).unwrap();
        let mut with = plain.clone();
        with.gpu = vec![PathBuf::from("/dev/null"), PathBuf::from("/proc")];
        let runs = [
            Command::new("/bin/bash"),
            plain.ruleset(&work).unwrap().command("/bin/bash"),
            with.ruleset(&work).unwrap().command("/bin/bash"),
        ];
        for mut command in runs {
            let out = command
                .args(["-c", &line])
                .current_dir(&work)
                .output()
                .unwrap();
            said.push(String::from_utf8_lossy(&out.stdout).into_owned());
        }
        other.kill().unwrap();
        other.wait().unwrap();
        std::fs::remove_dir_all(&work).unwrap();
        // Without a jail `mem` is the machine's choice (the Yama module may
        // keep it to a parent), `environ` is not.
        let control = &said[0];
        assert!(
            control.starts_with("True\nmem ") && control.ends_with("\nenviron opens\n"),
            "no jail: {control}"
        );
        assert_eq!(said[1], "refused 13\nFalse\nmem closed\nenviron closed\n");
        assert_eq!(said[2], "True\nmem closed\nenviron closed\n");
    }

    /// Each of the two shared device files is missing for a reason of its
    /// own, and the refusal gives that one and what to do.
    #[test]
    fn a_missing_device_file_is_refused_with_its_own_reason() {
        let driver = missing(0, Path::new("/dev/nvidiactl"));
        assert!(
            driver.starts_with("/dev/nvidiactl is not there: this machine has no NVIDIA GPU"),
            "{driver}"
        );
        let memory = missing(1, Path::new("/dev/nvidia-uvm"));
        assert!(
            memory.starts_with("/dev/nvidia-uvm is not there: the driver makes it when the first")
                && memory.contains("Start one outside it once")
                && !memory.contains("no NVIDIA GPU"),
            "{memory}"
        );
    }

    /// Root is given `/proc` only where the machine's settings under it are
    /// mounted read-only; which of the two this machine is, it says itself.
    #[test]
    fn root_gets_the_gpu_only_where_the_machines_settings_are_shut() {
        let open: Vec<&str> = SETTINGS
            .into_iter()
            .filter(|p| Path::new(p).exists() && !read_only_mount(p).unwrap())
            .collect();
        let got = thread_names();
        println!("root={} settings a write can reach: {open:?}", is_root());
        match (is_root(), open.first()) {
            (true, Some(first)) => {
                let why = got.unwrap_err();
                assert!(
                    why.contains(&format!("{first} is not mounted read-only")),
                    "{why}"
                );
            }
            _ => assert_eq!(got.unwrap(), Path::new("/proc")),
        }
        assert!(read_only_mount("/proc/om-jail-no-such-file").is_err());
        assert!(!read_only_mount(&std::env::temp_dir().to_string_lossy()).unwrap());
    }

    #[test]
    fn a_jail_with_the_gpu_makes_cudas_socket_and_reaches_no_stream_service() {
        const ASK: &str = r#"
import errno, os, socket, sys
def say(what, f):
    try:
        f(); print(what, "ok")
    except OSError as e:
        print(what, errno.errorcode[e.errno])
U, P, S, D = socket.AF_UNIX, socket.SOCK_SEQPACKET, socket.SOCK_STREAM, socket.SOCK_DGRAM
say("packets", lambda: socket.socket(U, P).close())
say("stream", lambda: socket.socket(U, S).close())
say("datagram", lambda: socket.socket(U, D).close())
if "with-gpu" in sys.argv:
    def own():
        s = socket.socket(U, P); s.bind("\0om-jail-test-%d" % os.getpid()); s.listen(1)
    say("own name", own)
    say("a stream service", lambda: socket.socket(U, P).connect(sys.argv[1]))
    say("a packet service", lambda: socket.socket(U, P).connect(sys.argv[2]))
    say("nobody", lambda: socket.socket(U, P).connect("/tmp/om-jail-nobody"))
"#;
        let root = std::env::temp_dir().join(format!("om-jail-cuda-{}", std::process::id()));
        let work = root.join("work");
        std::fs::create_dir_all(&work).unwrap();
        std::fs::write(work.join("ask.py"), ASK).unwrap();
        // Two services outside the jail, one of each type, each with a name.
        const HOST: &str = r#"
import os, socket, sys
held = []
for kind, at in ((socket.SOCK_STREAM, sys.argv[1]), (socket.SOCK_SEQPACKET, sys.argv[2])):
    s = socket.socket(socket.AF_UNIX, kind); s.bind(at); s.listen(8); held.append(s)
print("up", flush=True)
sys.stdin.read()
"#;
        let (stream, packets) = (root.join("stream"), root.join("packets"));
        let mut host = Command::new("python3")
            .args(["-c", HOST])
            .args([&stream, &packets])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let mut up = [0u8; 3];
        std::io::Read::read_exact(host.stdout.as_mut().unwrap(), &mut up).unwrap();
        for (network, gpu, want) in [
            (
                Network::Internet,
                false,
                "packets EACCES\nstream EACCES\ndatagram EACCES\n",
            ),
            (
                Network::Closed,
                false,
                "packets EACCES\nstream EACCES\ndatagram EACCES\n",
            ),
            (
                Network::Internet,
                true,
                "packets ok\nstream EACCES\ndatagram EACCES\nown name ok\n\
                 a stream service EPROTOTYPE\na packet service ok\nnobody ENOENT\n",
            ),
            (
                Network::Closed,
                true,
                "packets ok\nstream EACCES\ndatagram EACCES\nown name ok\n\
                 a stream service ENOENT\na packet service ENOENT\nnobody ENOENT\n",
            ),
        ] {
            let mut jail = Jail::new(Vec::new(), Vec::new(), network).unwrap();
            if gpu {
                jail.gpu = vec![PathBuf::from("/dev/null")];
            }
            let mut command = jail.ruleset(&work).unwrap().command("python3");
            command.arg("ask.py").args([&stream, &packets]);
            if gpu {
                command.arg("with-gpu");
            }
            let out = command.current_dir(&work).output().unwrap();
            let said = String::from_utf8_lossy(&out.stdout).into_owned();
            let err = String::from_utf8_lossy(&out.stderr);
            assert_eq!(said, want, "{network:?} gpu={gpu}: {err}");
            let names = jail.closes();
            assert_eq!(names.contains(&DEVICES_CLOSED_BUT_GPU), gpu);
            let sockets = match (network, gpu) {
                (Network::Internet, false) => OTHER_SOCKETS_CLOSED,
                (Network::Closed, false) => NETWORK_CLOSED,
                (Network::Internet, true) => OTHER_SOCKETS_CLOSED_BUT_GPU,
                (Network::Closed, true) => NETWORK_CLOSED_BUT_GPU,
            };
            assert_eq!(names.last(), Some(&sockets));
        }
        drop(host.stdin.take());
        host.wait().unwrap();
        std::fs::remove_dir_all(&root).unwrap();
    }
}
