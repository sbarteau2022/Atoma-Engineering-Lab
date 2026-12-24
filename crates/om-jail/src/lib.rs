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
//!   of `/dev` only the files of [`DEVICE_FILES`] are granted;
//! - capabilities ([`CAPABILITIES_DROPPED`]): the bounding set is emptied,
//!   the ambient set cleared and the effective, permitted and inheritable
//!   sets zeroed, so a command started by root holds none after `exec`;
//! - with [`Network::Closed`] ([`NETWORK_CLOSED`]), a seccomp filter:
//!   `socket(2)` of any family fails with EACCES and `io_uring_setup(2)`
//!   with EPERM (io_uring makes sockets without that call), a call made
//!   through another architecture's table ends the process, and a number
//!   outside the table (x32) fails with ENOSYS. `socketpair(2)` stays: a
//!   pair has no address and reaches only the processes that hold it.
//!
//! What the second jail does not do. With the network closed the command has
//! no loopback either, so a test that listens on 127.0.0.1 fails: a private
//! loopback needs a network namespace, which this crate does not make. A
//! descriptor the command inherits is not closed here; the executor gives it
//! only its three standard streams. It has no terminal: `/dev/tty` and
//! `/dev/pts` are not granted, because a terminal of the same user can be
//! written to. Landlock has no right for a file's mode, owner, times or
//! extended attributes, so a command can still change those on any file its
//! user owns, anywhere; as root that is most of the machine, and root also
//! reads what only root may read under the system directories. Signals to
//! other processes of the same user are not limited (Landlock scopes them
//! from version 6; not used yet). So run the harness as a user that is not
//! root where that is possible. Without capabilities root is not above file
//! modes: `tar x` as root fails to restore owners (`--no-same-owner`), and a
//! working directory that belongs to another user is refused, since the
//! command could not write there. The filter is written for x86_64 and
//! aarch64; elsewhere a closed network is refused, naming the flag that
//! opens it.
//!
//! Where Landlock is missing (not Linux, or a kernel without it) a jail
//! cannot be made: [`Jail::new`] refuses, naming the flag that runs without
//! one. It never falls back to running unconfined.
//!
//! Provenance: written in this repository (2026-12-23; the second jail
//! 2026-12-24). No source file is carried. Constants from the Linux UAPI
//! headers `linux/landlock.h`, `linux/seccomp.h`, `linux/bpf_common.h`,
//! `linux/audit.h` and `linux/capability.h`.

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

/// Whether the commands of the second jail may open sockets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Network {
    /// Sockets as the machine gives them.
    Open,
    /// No socket of any family and no io_uring.
    Closed,
}

/// The names of what the second jail closes, as an executor's identity
/// binds them ([`Jail::closes`]). A rule that changes takes a new name.
pub const DEVICES_CLOSED: &str = "om-jail-devices-closed-v1";
pub const CAPABILITIES_DROPPED: &str = "om-jail-capabilities-dropped-v1";
pub const NETWORK_CLOSED: &str = "om-jail-network-closed-v1";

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
    /// node, of `/dev` only [`DEVICE_FILES`], no capability, and with
    /// [`Network::Closed`] no socket. Refuses a second call, a process that
    /// is root and cannot drop its capabilities, and a closed network on a
    /// machine whose kernel or architecture cannot hold it, naming the flag
    /// that runs without.
    pub fn second(mut self, network: Network) -> Result<Jail, String> {
        if self.second.is_some() {
            return Err(refuse("the jail is already the second jail", "second"));
        }
        sys::can_drop_capabilities().map_err(|why| {
            refuse(
                "the command's capabilities cannot be dropped",
                format!("{why}; give --jail-v1-shell for the jail of 2026-12-23, which keeps them"),
            )
        })?;
        if network == Network::Closed {
            sys::can_refuse_sockets().map_err(|why| {
                refuse(
                    "the network cannot be closed for the shell's commands",
                    format!("{why}; give --networked-shell to run them with the network open"),
                )
            })?;
        }
        self.second = Some(network);
        Ok(self)
    }

    /// The network of this jail's commands: open in the first jail.
    pub fn network(&self) -> Network {
        self.second.unwrap_or(Network::Open)
    }

    /// The names of what this jail closes beyond its paths, in a fixed
    /// order: none for the first jail.
    pub fn closes(&self) -> &'static [&'static str] {
        match self.second {
            None => &[],
            Some(Network::Open) => &[DEVICES_CLOSED, CAPABILITIES_DROPPED],
            Some(Network::Closed) => &[DEVICES_CLOSED, CAPABILITIES_DROPPED, NETWORK_CLOSED],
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
    /// no rule grants making a device node. Rights a path
    /// cannot carry (a directory right on a file) or the kernel does not
    /// handle are masked off.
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
    /// jail refuses, as root, a working directory that is not root's: its
    /// command holds no capability and could not write there.
    pub fn ruleset(&self, working_dir: &Path) -> Result<Ruleset, String> {
        if self.second.is_some() {
            sys::writable_without_capabilities(working_dir).map_err(|why| {
                refuse(
                    "the jail's command could not write its working directory",
                    why,
                )
            })?;
        }
        sys::ruleset(self.handled(), &self.rules(working_dir))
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
/// the second jail drops its capabilities and, with the network closed,
/// installs the filter. A failure of any step fails the spawn, so a command
/// never runs unconfined.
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

    #[repr(C)]
    struct RulesetAttr {
        handled_access_fs: u64,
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
    pub fn ruleset(handled: u64, rules: &[(PathBuf, u64)]) -> Result<OwnedFd, String> {
        let attr = RulesetAttr {
            handled_access_fs: handled,
        };
        // SAFETY: attr is a valid ruleset attribute of the size passed.
        let fd = unsafe {
            libc::syscall(
                libc::SYS_landlock_create_ruleset,
                &attr as *const RulesetAttr,
                std::mem::size_of::<RulesetAttr>(),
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
            drop_capabilities()?;
            if network == Network::Closed {
                refuse_sockets()?;
            }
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

    /// Root without capabilities is held to file modes like any user, so as
    /// root the working directory has to be root's.
    pub fn writable_without_capabilities(dir: &Path) -> Result<(), String> {
        use std::os::unix::fs::MetadataExt;
        if !is_root() {
            return Ok(());
        }
        let owner = std::fs::metadata(dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .uid();
        if owner == 0 {
            return Ok(());
        }
        Err(format!(
            "{} belongs to uid {owner} and the harness runs as root, whose command holds no capability in this jail; run the harness as that user, or give --jail-v1-shell for the jail of 2026-12-23",
            dir.display()
        ))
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

    /// Only root gets capabilities back across `exec` (from the bounding
    /// set), and emptying that set takes CAP_SETPCAP. A user that is not
    /// root keeps none across `exec` once no-new-privileges is set.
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
        if data[0].effective & (1 << CAP_SETPCAP) == 0 {
            return Err(
                "the harness runs as root without CAP_SETPCAP, so it cannot empty the bounding set its command would get its capabilities back from"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// Runs in the child: empties the bounding set, clears the ambient set
    /// and zeroes the three sets the child holds. As root a capability that
    /// stays in the bounding set would come back at `exec`, so that fails
    /// the spawn; a user that is not root may lack the right to drop it and
    /// gets nothing from it.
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
    #[cfg(target_arch = "x86_64")]
    const NATIVE: Option<u32> = Some(0xC000_003E);
    #[cfg(target_arch = "aarch64")]
    const NATIVE: Option<u32> = Some(0xC000_00B7);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    const NATIVE: Option<u32> = None;

    // `linux/bpf_common.h`: BPF_LD|BPF_W|BPF_ABS, BPF_JMP|BPF_JEQ|BPF_K,
    // BPF_JMP|BPF_JGE|BPF_K, BPF_RET|BPF_K. `linux/seccomp.h`: the actions.
    const LOAD: u16 = 0x20;
    const JEQ: u16 = 0x15;
    const JGE: u16 = 0x35;
    const RET: u16 = 0x06;
    const KILL_PROCESS: u32 = 0x8000_0000;
    const ERRNO: u32 = 0x0005_0000;
    const ALLOW: u32 = 0x7fff_0000;
    /// Offsets in `struct seccomp_data`.
    const NR: u32 = 0;
    const ARCH: u32 = 4;
    /// `__X32_SYSCALL_BIT`: x32 calls share x86_64's `arch` and set this bit.
    const OUTSIDE_TABLE: u32 = 0x4000_0000;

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

    /// The filter of a closed network. A call of another architecture's
    /// table ends the process: its numbers mean other calls, so no rule on
    /// numbers holds for it. A number outside the native table fails as an
    /// unknown call. `socket` and `io_uring_setup` fail with the error their
    /// manual pages give for a refused call. Everything else is allowed.
    static NO_SOCKETS: [libc::sock_filter; 11] = [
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
        stmt(RET, ERRNO | libc::ENOSYS as u32),
        jump(JEQ, libc::SYS_socket as u32, 0, 1),
        stmt(RET, ERRNO | libc::EACCES as u32),
        jump(JEQ, libc::SYS_io_uring_setup as u32, 0, 1),
        stmt(RET, ERRNO | libc::EPERM as u32),
        stmt(RET, ALLOW),
    ];

    /// Whether this machine can hold a closed network: the filter's
    /// architecture and the two actions it uses.
    pub fn can_refuse_sockets() -> Result<(), String> {
        if NATIVE.is_none() {
            return Err(format!(
                "the socket filter is written for x86_64 and aarch64; this is {}",
                std::env::consts::ARCH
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

    /// Runs in the child: installs [`NO_SOCKETS`]. No-new-privileges is set
    /// already, which an unprivileged process needs to install a filter.
    fn refuse_sockets() -> std::io::Result<()> {
        let program = libc::sock_fprog {
            len: NO_SOCKETS.len() as libc::c_ushort,
            filter: NO_SOCKETS.as_ptr() as *mut libc::sock_filter,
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

        /// The filter's answer to a call of table `arch` and number `nr`,
        /// by the meaning `linux/filter.h` gives the four instructions it
        /// uses. A step past the last instruction is a fault of the filter
        /// and panics here; the kernel would refuse to load it.
        fn answer(arch: u32, nr: u32) -> u32 {
            let (mut at, mut a) = (0usize, 0u32);
            loop {
                let i = NO_SOCKETS[at];
                at += 1;
                match (i.code, i.k) {
                    (LOAD, NR) => a = nr,
                    (LOAD, ARCH) => a = arch,
                    (JEQ, k) => at += usize::from(if a == k { i.jt } else { i.jf }),
                    (JGE, k) => at += usize::from(if a >= k { i.jt } else { i.jf }),
                    (RET, k) => return k,
                    other => panic!("an instruction the filter should not hold: {other:?}"),
                }
            }
        }

        /// Every branch of the filter, the one this kernel cannot show too:
        /// it is built without x32, so a number past the table fails there
        /// with or without the filter (`tests/second.rs` runs the rest
        /// against the kernel).
        #[test]
        fn the_filter_refuses_two_calls_ends_another_table_and_allows_the_rest() {
            let Some(native) = NATIVE else { return };
            let errno = |e: i32| ERRNO | e as u32;
            let (socket, uring) = (libc::SYS_socket as u32, libc::SYS_io_uring_setup as u32);
            assert_eq!(answer(native, socket), errno(libc::EACCES));
            assert_eq!(answer(native, uring), errno(libc::EPERM));
            for nr in [
                OUTSIDE_TABLE,
                OUTSIDE_TABLE | socket,
                OUTSIDE_TABLE | uring,
                u32::MAX,
            ] {
                assert_eq!(answer(native, nr), errno(libc::ENOSYS), "{nr:#x}");
            }
            // AUDIT_ARCH_I386, where 359 is socket and 102 socketcall, and
            // two words that are no table at all.
            for arch in [0x4000_0003, 0, native ^ 1] {
                for nr in [0, 102, 359, socket, uring, OUTSIDE_TABLE] {
                    assert_eq!(answer(arch, nr), KILL_PROCESS, "{arch:#x} {nr}");
                }
            }
            for nr in (0..OUTSIDE_TABLE.min(4096)).filter(|n| *n != socket && *n != uring) {
                assert_eq!(answer(native, nr), ALLOW, "{nr}");
            }
            for nr in [
                libc::SYS_socketpair,
                libc::SYS_connect,
                libc::SYS_io_uring_enter,
            ] {
                assert_eq!(answer(native, nr as u32), ALLOW, "{nr}");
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

    pub fn ruleset(_handled: u64, _rules: &[(PathBuf, u64)]) -> Result<Fd, String> {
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

    pub fn writable_without_capabilities(_dir: &Path) -> Result<(), String> {
        abi().map(|_| ())
    }

    pub fn can_drop_capabilities() -> Result<(), String> {
        abi().map(|_| ())
    }

    pub fn can_refuse_sockets() -> Result<(), String> {
        abi().map(|_| ())
    }
}
