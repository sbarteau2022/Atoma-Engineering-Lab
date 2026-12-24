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
//! What it does not do: it does not limit the network, other processes'
//! signals, or connecting to a Unix socket by path; Landlock governs those
//! from later versions only, and the harness does not claim them. Each right
//! Landlock lacks on the running kernel (removing a file across directories
//! before version 2, truncation before version 3) is not handled, so it stays
//! allowed; the identity binds the handled rights, so two runs whose kernels
//! differ there have two identities.
//!
//! Where Landlock is missing (not Linux, or a kernel without it) a jail
//! cannot be made: [`Jail::new`] refuses, naming the flag that runs without
//! one. It never falls back to running unconfined.
//!
//! Provenance: written in this repository (2026-12-23). No source file is
//! carried. Constants from the Linux UAPI header `linux/landlock.h`.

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

/// The paths a jail grants beyond the working directory, which it always
/// grants in full. Every path is absolute and exists.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Jail {
    read: Vec<PathBuf>,
    write: Vec<PathBuf>,
    tmp: Option<PathBuf>,
    abi: u32,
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
        })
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
    /// paths, the system directories that exist, `/dev`. Rights a path
    /// cannot carry (a directory right on a file) or the kernel does not
    /// handle are masked off.
    pub fn rules(&self, working_dir: &Path) -> Vec<(PathBuf, u64)> {
        let handled = self.handled();
        let mut rules = vec![(working_dir.to_path_buf(), handled)];
        rules.extend(self.tmp.iter().map(|p| (p.clone(), handled)));
        rules.extend(self.write.iter().map(|p| (p.clone(), handled)));
        rules.extend(self.read.iter().map(|p| (p.clone(), READ)));
        rules.extend(
            SYSTEM_READ
                .iter()
                .map(PathBuf::from)
                .filter(|p| p.exists())
                .map(|p| (p, READ)),
        );
        if Path::new("/dev").is_dir() {
            rules.push((PathBuf::from("/dev"), DEVICES));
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
    /// added; one that cannot be is an error naming its path.
    pub fn ruleset(&self, working_dir: &Path) -> Result<Ruleset, String> {
        sys::ruleset(self.handled(), &self.rules(working_dir))
            .map(Ruleset)
            .map_err(|why| refuse("the jail's ruleset cannot be built", why))
    }
}

/// A built ruleset. It must outlive the spawn of every command it confines;
/// its descriptor is close-on-exec, so the command does not hold it.
#[derive(Debug)]
pub struct Ruleset(sys::Fd);

/// Makes `command`, once spawned, restrict itself to `ruleset` just before
/// `exec`: the child sets no-new-privileges and enforces the ruleset, and a
/// failure of either fails the spawn, so a command never runs unconfined.
pub fn confine(command: &mut Command, ruleset: &Ruleset) {
    sys::confine(command, &ruleset.0)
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

/// The only place this crate uses unsafe: the Landlock system calls and the
/// child's restriction between fork and exec.
#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
pub(crate) mod sys {
    use std::ffi::CString;
    use std::os::fd::{FromRawFd, OwnedFd, RawFd};
    use std::os::unix::ffi::OsStrExt;
    use std::path::PathBuf;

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

    pub fn confine(command: &mut std::process::Command, ruleset: &OwnedFd) {
        use std::os::fd::AsRawFd;
        use std::os::unix::process::CommandExt;
        let fd = ruleset.as_raw_fd();
        // SAFETY: the closure makes two system calls and allocates nothing,
        // as a child between fork and exec must.
        unsafe {
            command.pre_exec(move || restrict_self(fd));
        }
    }

    /// Runs in the child between fork and exec: only system calls, no
    /// allocation.
    fn restrict_self(ruleset: RawFd) -> std::io::Result<()> {
        // SAFETY: prctl with these arguments only sets a flag on the caller.
        if unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: ruleset is an open Landlock ruleset descriptor.
        if unsafe { libc::syscall(libc::SYS_landlock_restrict_self, ruleset, 0u32) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) mod sys {
    use std::path::PathBuf;

    /// No ruleset exists off Linux: `Jail::new` refuses first.
    #[derive(Debug)]
    pub enum Fd {}

    pub fn ruleset(_handled: u64, _rules: &[(PathBuf, u64)]) -> Result<Fd, String> {
        abi().map(|_| unreachable!("abi() refuses off Linux"))
    }

    pub fn confine(_command: &mut std::process::Command, fd: &Fd) {
        match *fd {}
    }

    pub fn abi() -> Result<u32, String> {
        Err(format!(
            "this harness jails commands with Landlock, which is Linux only; this is {}",
            std::env::consts::OS
        ))
    }
}
