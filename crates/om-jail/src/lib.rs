//! A filesystem jail for the commands om-harness's `ProcessExecutor` runs.
//!
//! Finding F-C1 (PR-COORD-1, live run 1, 2026-12-23): a model's shell was
//! confined by nothing. Runs started with `cd /app`, then `find / -name ...`,
//! then `cd` into a host checkout that held the fixes; 12 of 20 runs named
//! host or start-state paths, and one run wrote its edit into the shared
//! start state, which voided the run. A jail made from host file permissions
//! is the operator's, and has to be rebuilt by hand on every host.
//!
//! What is used: Landlock (Linux 5.13 and later), the unprivileged access
//! control that the Codex CLI sandbox also uses on Linux. The executor builds
//! a ruleset in the parent, and the child restricts itself just before
//! `exec`, so the command and everything it starts can reach only:
//! - the working directory and the [`Jail::write`] paths: everything;
//! - the [`Jail::read`] paths and the system directories
//!   ([`SYSTEM_READ`]): read, list and execute;
//! - `/dev`: read and write of device files (`/dev/null`, `/dev/tty`).
//!
//! Anything else on the machine cannot be read, listed, written or run:
//! `find /` sees only the allowed trees, and `cat` of a host checkout fails
//! with "Permission denied". Changing directory is not controlled, but a
//! directory the jail does not allow cannot be listed or read once there.
//!
//! What the first jail (2026-12-23) does not do: it does not limit the
//! network, other processes' signals, or connecting to a Unix socket by
//! path; it grants every device of `/dev`, lets the working directory make
//! device nodes, and leaves the command the capabilities of the process that
//! started it. Each right Landlock lacks on the running kernel (removing a
//! file across directories before version 2, truncation before version 3) is
//! not handled, so it stays allowed; the identity binds the handled rights,
//! so two runs whose kernels differ there have two identities.
//!
//! # The second jail (HARDEN-1 finding H-7, 2026-12-24)
//!
//! Probed from inside as root, a command of the first jail opened a socket,
//! set up io_uring, opened `/dev/net/tun` and `/dev/kmsg`, made a block
//! device node in its working directory and held every capability. For such
//! a command a rule on paths is not a boundary. [`Jail::second`] keeps the
//! first jail's paths and adds, in the child between fork and exec:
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
//! With the internet open one more file may be read: the one `/etc/resolv.conf`
//! leads to, where that is outside the system directories (on a system whose
//! resolver writes it under `/run`), since without it no name resolves.
//!
//! In both filters a call made through another architecture's table ends
//! the process, and a number outside the table (x32) fails with ENOSYS.
//!
//! What the second jail does not do. With the network closed the command has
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
//! its place in memory); elsewhere the second jail is refused, naming the
//! flag that runs the first.
//!
//! Where Landlock is missing (not Linux, or a kernel without it) a jail
//! cannot be made: [`Jail::new`] refuses, naming the flag that runs without
//! one. It never falls back to running unconfined.
//!
//! Provenance: written in this repository (2026-12-23; the second jail
//! 2026-12-24). No source file is carried. Constants from the Linux UAPI
//! headers `linux/landlock.h`, `linux/seccomp.h`, `linux/bpf_common.h`,
//! `linux/audit.h`, `linux/capability.h`, `linux/sched.h`,
//! `linux/close_range.h` and `linux/net.h`. The treatment of `clone3` is the
//! one Docker's default seccomp profile settled on (ENOSYS, so callers fall
//! back to a call whose flags can be read), and the three keyring calls and
//! `setns` are among the ones that profile refuses a process without
//! capabilities.

#![deny(unsafe_code)]

pub mod tree;

use std::path::{Path, PathBuf};
use std::process::Command;

fn refuse(what: &str, detail: impl std::fmt::Display) -> String {
    format!("harness.jail: {what} ({detail})")
}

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

/// Every right of the device directory a command needs to use the devices
/// that already exist: `> /dev/null` opens with truncation.
pub const DEVICES: u64 = access::READ_FILE
    | access::WRITE_FILE
    | access::READ_DIR
    | access::TRUNCATE
    | access::IOCTL_DEV;

/// The device files the second jail grants, where they exist as character
/// devices: what ordinary commands read and write. No disk, no terminal, no
/// kernel log, no tunnel device.
pub const DEVICE_FILES: &[&str] = &[
    "/dev/null",
    "/dev/zero",
    "/dev/full",
    "/dev/random",
    "/dev/urandom",
];

/// The rights of a path the second jail grants in full: every handled right
/// but making a device node.
pub fn full_without_device_nodes(handled: u64) -> u64 {
    handled & !(access::MAKE_CHAR | access::MAKE_BLOCK)
}

/// Which sockets the commands of the second jail may open. Under both there
/// is no io_uring, and of socket pairs, which have no name and reach nothing
/// outside the processes that hold them, a Unix stream or sequenced-packet
/// pair is made (pipes of the shell's tools) and every other pair refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Network {
    /// IPv4 and IPv6, to any address, and the kernel's routing socket. No
    /// other family: no service of this machine that is reached by a Unix
    /// socket.
    Internet,
    /// No socket of any family.
    Closed,
}

/// The names of what the second jail closes, as an executor's identity
/// binds them ([`Jail::closes`]). A rule that changes takes a new name:
/// the closed network is `-v2` since its filter also refuses datagram
/// socket pairs (`-v1` lived in one commit of the packet's pull request and
/// no run was recorded under it). Each network has one name, so a record
/// always says which it was.
pub const DEVICES_CLOSED: &str = "om-jail-devices-closed-v1";
pub const CAPABILITIES_DROPPED: &str = "om-jail-capabilities-dropped-v1";
pub const DESCRIPTORS_CLOSED: &str = "om-jail-descriptors-closed-v1";
pub const NAMESPACES_CLOSED: &str = "om-jail-user-namespaces-closed-v1";
pub const KEYRINGS_CLOSED: &str = "om-jail-keyrings-closed-v1";
/// Bound only on a kernel whose Landlock has scopes (version 6 and later),
/// so two machines that differ there have two identities.
pub const SCOPED: &str = "om-jail-signals-and-abstract-sockets-scoped-v1";
pub const NETWORK_CLOSED: &str = "om-jail-network-closed-v2";
/// [`Network::Internet`]: every family but IPv4, IPv6 and the routing socket.
pub const OTHER_SOCKETS_CLOSED: &str = "om-jail-other-than-internet-sockets-closed-v1";

/// Landlock scopes (`LANDLOCK_SCOPE_*`, version 6): what a jailed process
/// may not reach outside its jail.
pub mod scope {
    pub const ABSTRACT_UNIX_SOCKET: u64 = 1 << 0;
    pub const SIGNAL: u64 = 1 << 1;
    /// The first Landlock version with scopes.
    pub const SINCE: u32 = 6;
}

/// Where the machine's devices are, and the one directory under it that
/// holds none: shared memory files.
const DEVICE_DIR: &str = "/dev";
const SHARED_MEMORY_DIR: &str = "/dev/shm";

/// Why the second jail does not grant `path`, if it does not: a rule on a
/// directory grants everything beneath it, so a grant at or above `/dev`, or
/// inside it, would give back the devices the jail closes. The path is read
/// through its links.
fn opens_devices(path: &Path) -> Option<String> {
    let real = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let above = Path::new(DEVICE_DIR).starts_with(&real);
    let inside = real.starts_with(DEVICE_DIR) && !real.starts_with(SHARED_MEMORY_DIR);
    (above || inside).then(|| {
        format!(
            "{}; the second jail grants of /dev only {}, and a path at, above or inside /dev \
             grants more; give --jail-v1-shell for the jail of 2026-12-23, which grants /dev",
            path.display(),
            DEVICE_FILES.join(", ")
        )
    })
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

/// The paths a jail grants beyond the working directory, which it always
/// grants in full. Every path is absolute and exists.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Jail {
    read: Vec<PathBuf>,
    write: Vec<PathBuf>,
    tmp: Option<PathBuf>,
    abi: u32,
    /// `None`: the first jail. `Some`: the second, with its network.
    second: Option<Network>,
}

impl Jail {
    /// A jail that grants `read` (read, list, execute) and `write`
    /// (everything) beyond the working directory and the system
    /// directories. Refuses a relative or missing path, and a machine where
    /// Landlock is missing, naming `--unjailed-shell`.
    pub fn new(read: Vec<PathBuf>, write: Vec<PathBuf>) -> Result<Jail, String> {
        for (kind, paths) in [("read", &read), ("write", &write)] {
            for path in paths.iter() {
                if !path.is_absolute() {
                    return Err(refuse(
                        "a path the jail grants is not absolute",
                        format!("{kind}={}", path.display()),
                    ));
                }
                if std::fs::symlink_metadata(path).is_err() {
                    return Err(refuse(
                        "a path the jail grants does not exist",
                        format!("{kind}={}", path.display()),
                    ));
                }
            }
        }
        let abi = abi()?;
        Ok(Jail {
            read,
            write,
            tmp: None,
            abi,
            second: None,
        })
    }

    /// This jail as the second jail (see the module's text): no device
    /// node, of `/dev` only [`DEVICE_FILES`], no capability, no inherited
    /// descriptor, no user namespace, no keyring, and only the sockets of
    /// `network`. Refuses a second call, a granted path
    /// that would open the devices, a process that is root and cannot drop
    /// its capabilities, and a machine whose kernel or architecture cannot
    /// hold the call filter, naming the flag that runs without.
    pub fn second(mut self, network: Network) -> Result<Jail, String> {
        if self.second.is_some() {
            return Err(refuse("the jail is already the second jail", "second"));
        }
        for (kind, paths) in [("read", &self.read), ("write", &self.write)] {
            if let Some(why) = paths.iter().find_map(|p| opens_devices(p)) {
                return Err(refuse(
                    "a path the jail grants would open the machine's devices",
                    format!("{kind}={why}"),
                ));
            }
        }
        if let Some(why) = self.tmp.as_deref().and_then(opens_devices) {
            return Err(refuse(
                "the temporary directory would open the machine's devices",
                why,
            ));
        }
        sys::can_drop_capabilities().map_err(|why| {
            refuse(
                "the command's capabilities cannot be dropped",
                format!("{why}; give --jail-v1-shell for the jail of 2026-12-23, which keeps them"),
            )
        })?;
        sys::can_filter().map_err(|why| {
            refuse(
                "the call filter of the second jail cannot be installed",
                format!("{why}; give --jail-v1-shell for the jail of 2026-12-23, which has none"),
            )
        })?;
        self.second = Some(network);
        Ok(self)
    }

    /// The network of this jail's commands. `None` is the first jail, which
    /// limits no socket.
    pub fn network(&self) -> Option<Network> {
        self.second
    }

    /// The names of what this jail closes beyond its paths, in a fixed
    /// order: none for the first jail.
    pub fn closes(&self) -> Vec<&'static str> {
        let Some(network) = self.second else {
            return Vec::new();
        };
        let mut names = vec![
            DEVICES_CLOSED,
            CAPABILITIES_DROPPED,
            DESCRIPTORS_CLOSED,
            NAMESPACES_CLOSED,
            KEYRINGS_CLOSED,
        ];
        if self.scoped() != 0 {
            names.push(SCOPED);
        }
        names.push(match network {
            Network::Internet => OTHER_SOCKETS_CLOSED,
            Network::Closed => NETWORK_CLOSED,
        });
        names
    }

    /// The Landlock scopes this jail sets: both in the second jail on a
    /// kernel that has them, none otherwise.
    pub fn scoped(&self) -> u64 {
        if self.second.is_some() && self.abi >= scope::SINCE {
            scope::ABSTRACT_UNIX_SOCKET | scope::SIGNAL
        } else {
            0
        }
    }

    /// This jail with `dir` as the command's temporary directory: granted in
    /// full and given to the command as `TMPDIR`. Refuses a relative or
    /// missing directory, and a second one.
    pub fn with_tmp(mut self, dir: PathBuf) -> Result<Jail, String> {
        if self.tmp.is_some() {
            return Err(refuse(
                "the jail already has a temporary directory",
                dir.display(),
            ));
        }
        if !dir.is_absolute() || !dir.is_dir() {
            return Err(refuse(
                "the temporary directory is not an absolute path to a directory",
                dir.display(),
            ));
        }
        if let Some(why) = self.second.and_then(|_| opens_devices(&dir)) {
            return Err(refuse(
                "the temporary directory would open the machine's devices",
                why,
            ));
        }
        self.tmp = Some(dir);
        Ok(self)
    }

    /// The command's temporary directory, given as `TMPDIR`.
    pub fn tmp(&self) -> Option<&Path> {
        self.tmp.as_deref()
    }

    pub fn read(&self) -> &[PathBuf] {
        &self.read
    }

    pub fn write(&self) -> &[PathBuf] {
        &self.write
    }

    /// The Landlock version of the kernel this jail was made on.
    pub fn abi(&self) -> u32 {
        self.abi
    }

    /// The rights this jail handles: every right not granted is denied.
    pub fn handled(&self) -> u64 {
        handled_for(self.abi)
    }

    /// The rules, in order: the working directory, the temporary directory,
    /// the write paths, the read
    /// paths, the system directories that exist, then the devices: all of
    /// `/dev` in the first jail, the [`DEVICE_FILES`] in the second, where
    /// no rule grants making a device node, and last, with the internet
    /// open, the file `/etc/resolv.conf` leads to where the system
    /// directories do not hold it. Rights a path cannot carry (a directory
    /// right on a file) or the kernel does not handle are masked off.
    pub fn rules(&self, working_dir: &Path) -> Vec<(PathBuf, u64)> {
        let handled = self.handled();
        let full = match self.second {
            None => handled,
            Some(_) => full_without_device_nodes(handled),
        };
        let mut rules = vec![(working_dir.to_path_buf(), full)];
        rules.extend(self.tmp.iter().map(|p| (p.clone(), full)));
        rules.extend(self.write.iter().map(|p| (p.clone(), full)));
        rules.extend(self.read.iter().map(|p| (p.clone(), READ)));
        rules.extend(
            SYSTEM_READ
                .iter()
                .map(PathBuf::from)
                .filter(|p| p.exists())
                .map(|p| (p, READ)),
        );
        match self.second {
            None if Path::new("/dev").is_dir() => rules.push((PathBuf::from("/dev"), DEVICES)),
            None => {}
            Some(_) => rules.extend(
                DEVICE_FILES
                    .iter()
                    .map(PathBuf::from)
                    .filter(|p| sys::is_char_device(p))
                    .map(|p| (p, DEVICES)),
            ),
        }
        if self.second == Some(Network::Internet) {
            rules.extend(resolver_file(Path::new(RESOLVER)).map(|p| (p, access::READ_FILE)));
        }
        rules
            .into_iter()
            .map(|(path, rights)| {
                let on = if path.is_dir() {
                    rights
                } else {
                    rights & access::ON_FILE
                };
                (path, on & handled)
            })
            .collect()
    }

    /// The ruleset of this jail around `working_dir`. Every rule must be
    /// added; one that cannot be is an error naming its path. The second
    /// jail refuses a working directory that would open the devices, and,
    /// as root, a working or temporary directory its command could not
    /// use: the command holds no capability, so it is held to file modes.
    pub fn ruleset(&self, working_dir: &Path) -> Result<Ruleset, String> {
        if self.second.is_some() {
            if let Some(why) = opens_devices(working_dir) {
                return Err(refuse(
                    "the working directory would open the machine's devices",
                    why,
                ));
            }
            for (what, dir) in std::iter::once(("working", working_dir))
                .chain(self.tmp.as_deref().map(|tmp| ("temporary", tmp)))
            {
                sys::usable_without_capabilities(dir).map_err(|why| {
                    refuse(
                        &format!("the jail's command could not use its {what} directory"),
                        why,
                    )
                })?;
            }
        }
        sys::ruleset(self.handled(), self.scoped(), &self.rules(working_dir))
            .map(|fd| Ruleset {
                fd,
                second: self.second,
            })
            .map_err(|why| refuse("the jail's ruleset cannot be built", why))
    }
}

/// A built ruleset. It must outlive the spawn of every command it confines;
/// its descriptor is close-on-exec, so the command does not hold it.
#[derive(Debug)]
pub struct Ruleset {
    fd: sys::Fd,
    second: Option<Network>,
}

/// Makes `command`, once spawned, restrict itself to `ruleset` just before
/// `exec`: the child sets no-new-privileges and enforces the ruleset, and in
/// the second jail marks the descriptors it inherited close-on-exec, drops
/// its capabilities and installs the call filter of its network. A failure
/// of any step fails the spawn, so a command never runs unconfined.
pub fn confine(command: &mut Command, ruleset: &Ruleset) {
    sys::confine(command, &ruleset.fd, ruleset.second)
}

/// The Landlock version of the running kernel. Refuses where there is none,
/// naming the flag that runs without a jail.
pub fn abi() -> Result<u32, String> {
    sys::abi().map_err(|why| {
        refuse(
            "Landlock is not available, so the shell cannot be confined to the run's workspace",
            format!("{why}; give --unjailed-shell to run unconfined, as before 2026-12-23"),
        )
    })
}

/// The only place this crate uses unsafe outside `tree`: the Landlock,
/// capability and seccomp system calls and the child's restriction between
/// fork and exec.
#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
pub(crate) mod sys {
    use super::Network;
    use std::ffi::CString;
    use std::os::fd::{FromRawFd, OwnedFd, RawFd};
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Path, PathBuf};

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

    pub type Fd = OwnedFd;

    const CREATE_RULESET_VERSION: u32 = 1;
    const RULE_PATH_BENEATH: libc::c_int = 1;

    pub fn abi() -> Result<u32, String> {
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
    /// error naming its path.
    pub fn ruleset(handled: u64, scoped: u64, rules: &[(PathBuf, u64)]) -> Result<OwnedFd, String> {
        let attr = RulesetAttr {
            handled_access_fs: handled,
            handled_access_net: 0,
            scoped,
        };
        // A ruleset with no scope is the first field alone, as every
        // Landlock takes it and as the first jail has always passed it; one
        // with scopes is the whole attribute, which only a kernel that has
        // scopes is given (`Jail::scoped`).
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
        for (path, rights) in rules {
            if *rights == 0 {
                continue;
            }
            let c = CString::new(path.as_os_str().as_bytes())
                .map_err(|_| format!("path holds NUL: {}", path.display()))?;
            // SAFETY: c is a NUL-terminated path.
            let parent = unsafe { libc::open(c.as_ptr(), libc::O_PATH | libc::O_CLOEXEC) };
            if parent < 0 {
                return Err(format!(
                    "open {}: {}",
                    path.display(),
                    std::io::Error::last_os_error()
                ));
            }
            // SAFETY: open returned a new descriptor that nothing else owns.
            let parent = unsafe { OwnedFd::from_raw_fd(parent) };
            let beneath = PathBeneathAttr {
                allowed_access: *rights,
                parent_fd: std::os::fd::AsRawFd::as_raw_fd(&parent),
            };
            // SAFETY: both descriptors are open; beneath is a path-beneath
            // attribute.
            let added = unsafe {
                libc::syscall(
                    libc::SYS_landlock_add_rule,
                    std::os::fd::AsRawFd::as_raw_fd(&ruleset),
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

    pub fn confine(
        command: &mut std::process::Command,
        ruleset: &OwnedFd,
        second: Option<Network>,
    ) {
        use std::os::fd::AsRawFd;
        use std::os::unix::process::CommandExt;
        let fd = ruleset.as_raw_fd();
        // SAFETY: the closure makes system calls only and allocates nothing,
        // as a child between fork and exec must.
        unsafe {
            command.pre_exec(move || restrict_self(fd, second));
        }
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
    fn restrict_self(ruleset: RawFd, second: Option<Network>) -> std::io::Result<()> {
        // SAFETY: prctl with these arguments only sets a flag on the caller.
        if unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: ruleset is an open Landlock ruleset descriptor.
        if unsafe { libc::syscall(libc::SYS_landlock_restrict_self, ruleset, 0u32) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        if let Some(network) = second {
            close_inherited_at_exec()?;
            drop_capabilities()?;
            install(match network {
                Network::Internet => &INTERNET_NETWORK,
                Network::Closed => &CLOSED_NETWORK,
            })?;
        }
        Ok(())
    }

    pub fn is_char_device(path: &Path) -> bool {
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
    pub fn usable_without_capabilities(dir: &Path) -> Result<(), String> {
        use std::os::unix::fs::MetadataExt;
        if !is_root() {
            return Ok(());
        }
        const WAYS: &str = "run the harness as that directory's user, move the run under \
                            directories root's own mode bits let it into, or give \
                            --jail-v1-shell for the jail of 2026-12-23";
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
            let found =
                std::fs::metadata(above).map_err(|e| format!("{}: {e}", above.display()))?;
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
    /// with every capability dropped can still make the second jail (second
    /// review, JC-2; before, it was refused and sent to the first jail).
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
    pub fn can_drop_capabilities() -> Result<(), String> {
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
                "the harness runs as root without CAP_SETPCAP and with capabilities left in its bounding set, so its command could not empty that set"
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
        if unsafe { libc::syscall(libc::SYS_capset, &header as *const CapHeader, none.as_ptr()) }
            != 0
        {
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

    /// What both filters start with, instructions 0 to 12. A call of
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

    /// What both filters end with, six instructions: `unshare` and `clone`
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

    const fn joined<const N: usize>(parts: [&[libc::sock_filter]; 4]) -> [libc::sock_filter; N] {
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

    /// The filter of the second jail with the internet open.
    static INTERNET_NETWORK: [libc::sock_filter; 36] =
        joined([&HEAD, &INTERNET_SOCKETS, &PAIRS, &TAIL]);
    /// The filter of the second jail with the network closed.
    static CLOSED_NETWORK: [libc::sock_filter; 31] = joined([&HEAD, &NO_SOCKET, &PAIRS, &TAIL]);

    /// Whether this machine can hold the second jail's filter: its
    /// architecture and the two actions it uses.
    pub fn can_filter() -> Result<(), String> {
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

        /// Every branch of both filters, the ones this kernel cannot show
        /// too: it is built without x32, so a number past the table fails
        /// there with or without a filter (`tests/second.rs` runs the rest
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
            for (name, filter, closed) in [
                ("internet", &INTERNET_NETWORK[..], false),
                ("closed", &CLOSED_NETWORK[..], true),
            ] {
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
                // only; the closed network makes none.
                for family in (0..64).chain([256 + 2, u32::MAX]) {
                    for kind in [stream, datagram, 3, stream | cloexec, u32::MAX] {
                        for protocol in [0, 4, 6, 15, u32::MAX] {
                            let made = !closed
                                && (matches!(family, 2 | 10) || (family, protocol) == (16, 0));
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
                for n in (0..4096).filter(|n| !named.contains(n)) {
                    for args in [[0, 0], [CLONE_NEWUSER, datagram], [u32::MAX; 2]] {
                        assert_eq!(ask(n, args), ALLOW, "{name} {n}");
                    }
                }
                for n in [
                    libc::SYS_connect,
                    libc::SYS_io_uring_enter,
                    libc::SYS_pidfd_open,
                ] {
                    assert_eq!(ask(nr(n), [CLONE_NEWUSER, datagram]), ALLOW, "{name} {n}");
                }
            }
        }

        /// The jump of every instruction lands inside its filter and no
        /// path runs off its end, for any accumulator: the shape the kernel
        /// checks before it takes a filter.
        #[test]
        fn every_jump_of_both_filters_lands_inside_and_every_path_returns() {
            for filter in [&INTERNET_NETWORK[..], &CLOSED_NETWORK[..]] {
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
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) mod sys {
    use super::Network;
    use std::path::{Path, PathBuf};

    /// No ruleset exists off Linux: `Jail::new` refuses first.
    #[derive(Debug)]
    pub enum Fd {}

    pub fn ruleset(_handled: u64, _scoped: u64, _rules: &[(PathBuf, u64)]) -> Result<Fd, String> {
        abi().map(|_| unreachable!("abi() refuses off Linux"))
    }

    pub fn confine(_command: &mut std::process::Command, fd: &Fd, _second: Option<Network>) {
        match *fd {}
    }

    pub fn abi() -> Result<u32, String> {
        Err(format!(
            "this harness jails commands with Landlock, which is Linux only; this is {}",
            std::env::consts::OS
        ))
    }

    pub fn is_char_device(_path: &Path) -> bool {
        false
    }

    pub fn usable_without_capabilities(_dir: &Path) -> Result<(), String> {
        abi().map(|_| ())
    }

    pub fn can_drop_capabilities() -> Result<(), String> {
        abi().map(|_| ())
    }

    pub fn can_filter() -> Result<(), String> {
        abi().map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    #[cfg(target_os = "linux")]
    #[test]
    fn the_resolver_file_is_a_rule_of_the_open_network_alone() {
        let rules = |network| {
            Jail::new(Vec::new(), Vec::new())
                .and_then(|jail| jail.second(network))
                .unwrap()
                .rules(Path::new("/tmp"))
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
}
