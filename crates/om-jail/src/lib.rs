//! The jail of the commands om-harness's `ProcessExecutor` runs: each
//! machine's own, with no virtual machine and no container.
//!
//! Finding F-C1 (PR-COORD-1, live run 1, 2026-12-23): a model's shell was
//! confined by nothing. Runs started with `cd /app`, then `find / -name ...`,
//! then `cd` into a host checkout that held the fixes; 12 of 20 runs named
//! host or start-state paths, and one run wrote its edit into the shared
//! start state, which voided the run. A jail made from host file permissions
//! is the operator's, and has to be rebuilt by hand on every host.
//!
//! # Which machine has which jail
//!
//! | machine | what holds the command | module |
//! |---|---|---|
//! | Linux, a rented GPU machine or a container included | Landlock and a seccomp filter | `landlock.rs` |
//! | macOS | Seatbelt, through `/usr/bin/sandbox-exec` | `macos.rs`, `seatbelt.rs` |
//! | any other | nothing: [`Jail::new`] refuses | `elsewhere.rs` |
//!
//! The owner's direction (2026-12-25): a light, fast and secure place for an
//! agent's commands that needs no virtual machine, for the space and memory
//! one takes, unless a task itself requires a defined environment. Each jail
//! is held by the kernel that already runs, costs the start of a process
//! and keeps no image on disk.
//!
//! Every jail grants a command the same things by the same names: the
//! working directory, the [`Jail::write`] paths and the temporary directory
//! in full, the [`Jail::read`] paths and the system directories
//! ([`SYSTEM_READ`]) to read, list and run, the device files of
//! [`DEVICE_FILES`], and the sockets of its [`Network`]. Anything else on
//! the machine cannot be read, listed, written or run: `find /` sees only
//! the allowed trees, and `cat` of a host checkout fails. What each closes
//! beyond that, and what it leaves open, is in the text of its module, and
//! [`Jail::closes`] gives the names an executor's identity binds, so a
//! record says which jail its commands were in.
//!
//! No jail falls back to a weaker one or to running unconfined. Where one
//! cannot be made, [`Jail::new`] refuses, naming the flag that runs without.
//!
//! Three things hold on every machine:
//! - a path the caller grants that is `/`, `/dev` or under `/dev` is
//!   refused, since a rule on a directory grants everything beneath it;
//! - the three standard streams are the caller's: descriptors from 3 up are
//!   kept from the command and 0 to 2 are passed as they are, so a caller
//!   that hands the command a file or a socket there hands it that (the
//!   executor gives `/dev/null`, a pipe and `/dev/null`);
//! - with the internet open no address is closed, on Linux because a filter
//!   cannot read one and on macOS because a profile knows only `localhost`
//!   and any. So the command can send what it can read to any host, reaches
//!   every service of this machine that listens on loopback and asks nobody
//!   who they are, and on a rented machine reaches the provider's metadata
//!   address, which hands out the machine's own credentials where it has
//!   any.
//!
//! Provenance: written in this repository (2026-12-23; one jail for each
//! system 2026-12-25). No source file is carried.

#![deny(unsafe_code)]

pub mod tree;

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
mod elsewhere;
#[cfg(target_os = "linux")]
mod landlock;
#[cfg(target_os = "macos")]
mod macos;
/// Read on every system by the tests, used on macOS.
#[cfg(any(target_os = "macos", test))]
mod seatbelt;

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
use elsewhere as os;
#[cfg(target_os = "linux")]
use landlock as os;
#[cfg(target_os = "macos")]
use macos as os;

#[cfg(target_os = "linux")]
pub use landlock::{access, handled_for, scope};
pub use os::{DEVICE_FILES, SYSTEM_READ};

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;

fn refuse(what: &str, detail: impl std::fmt::Display) -> String {
    format!("harness.jail: {what} ({detail})")
}

/// Which sockets the commands of a jail may open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Network {
    /// The internet: IPv4 and IPv6, to any address, and what resolving a
    /// name takes. No service of this machine that is reached by a Unix
    /// socket of its own.
    Internet,
    /// None.
    Closed,
}

/// The names of what a jail closes, as an executor's identity
/// binds them ([`Jail::closes`]). A rule that changes takes a new name:
/// the closed network is `-v2` since its filter also refuses datagram
/// socket pairs (`-v1` lived in one commit of the packet's pull request and
/// no run was recorded under it). Each network has one name, and one more
/// for a jail with the GPU, so a record always says which it was.
pub const DEVICES_CLOSED: &str = "om-jail-devices-closed-v1";
/// In the place of [`DEVICES_CLOSED`] where the GPU was asked for.
pub const DEVICES_CLOSED_BUT_GPU: &str = "om-jail-devices-closed-but-nvidia-v1";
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
/// In the place of the two names above where the GPU was asked for on Linux:
/// CUDA makes a sequenced-packet Unix socket when it starts, so that one
/// type is open too, and with the network closed it can connect to nobody.
pub const NETWORK_CLOSED_BUT_GPU: &str = "om-jail-network-closed-but-cuda-sockets-v1";
pub const OTHER_SOCKETS_CLOSED_BUT_GPU: &str =
    "om-jail-other-than-internet-and-cuda-sockets-closed-v1";
/// On macOS: the profile, and what it says of each network.
pub const SEATBELT: &str = "om-jail-seatbelt-v1";
pub const SEATBELT_OFFLINE: &str = "om-jail-seatbelt-no-network-v1";
pub const SEATBELT_INTERNET: &str = "om-jail-seatbelt-internet-v1";

/// [`Jail::keep_control_files`]: in what the caller granted to write, and in
/// that and the working directory.
pub const CONTROL_FILES_KEPT_IN_GRANTS: &str = "om-jail-control-files-kept-in-grants-v1";
pub const CONTROL_FILES_KEPT: &str = "om-jail-control-files-kept-v1";

/// What a person's project holds that programs outside the jail run or obey
/// unasked: git's own directory (its hooks, and programs its configuration
/// names), and the settings of editors and agents. A command that may change
/// one leaves there what runs later with all the person may do. Codex keeps
/// `.git`, `.codex` and `.agents` read-only for the same reason
/// (learn.chatgpt.com/docs/agent-approvals-security, read 2026-12-25). What a
/// person starts by name (a Makefile, a build script) is not here.
pub const CONTROL_NAMES: [&str; 7] = [
    ".agents",
    ".claude",
    ".codex",
    ".git",
    ".mcp.json",
    ".vscode",
    ".zed",
];
/// Whether this system's jail can do [`Jail::keep_control_files`].
pub const KEEPS_CONTROL_FILES: bool = cfg!(target_os = "macos");

/// Where the machine's devices are, and the one directory under it that
/// holds none: shared memory files.
const DEVICE_DIR: &str = "/dev";
const SHARED_MEMORY_DIR: &str = "/dev/shm";

/// Why a jail does not grant `path`, if it does not: a rule on a
/// directory grants everything beneath it, so a grant at or above `/dev`, or
/// inside it, would give back the devices the jail closes. The path is read
/// through its links.
fn opens_devices(path: &Path) -> Option<String> {
    let real = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let above = Path::new(DEVICE_DIR).starts_with(&real);
    let inside = real.starts_with(DEVICE_DIR) && !real.starts_with(SHARED_MEMORY_DIR);
    (above || inside).then(|| {
        format!(
            "{}; the jail grants of /dev only {}, and a path at, above or inside /dev grants \
             more; grant the directories the run needs instead",
            path.display(),
            DEVICE_FILES.join(", ")
        )
    })
}

/// The paths a jail grants beyond the working directory, which it always
/// grants in full. Every path is absolute and exists.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Jail {
    read: Vec<PathBuf>,
    write: Vec<PathBuf>,
    tmp: Option<PathBuf>,
    gpu: Vec<PathBuf>,
    abi: u32,
    network: Network,
    /// Whether the control files are kept, and if so in the working
    /// directory too.
    kept: Option<bool>,
}

impl Jail {
    /// A jail that grants `read` (read, list, execute) and `write`
    /// (everything but a device node) beyond the working directory and the
    /// system directories, and whose commands open only the sockets of
    /// `network`. Refuses a relative or missing path, a path that would open
    /// the devices, and a machine where the jail cannot be made (the text of
    /// each module says when), naming `--unjailed-shell`.
    pub fn new(read: Vec<PathBuf>, write: Vec<PathBuf>, network: Network) -> Result<Jail, String> {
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
                if let Some(why) = opens_devices(path) {
                    return Err(refuse(
                        "a path the jail grants would open the machine's devices",
                        format!("{kind}={why}"),
                    ));
                }
            }
        }
        Ok(Jail {
            read,
            write,
            tmp: None,
            gpu: Vec::new(),
            abi: os::ready()?,
            network,
            kept: None,
        })
    }

    /// This jail with every path named one of [`CONTROL_NAMES`] read-only at
    /// any depth of the [`Jail::write`] paths, and with `in_work` of the
    /// working directory; the last call decides. A write path that is itself
    /// so named stays open: who grants a project's `.git` means it. Not in
    /// the temporary directory, where a command may clone what it wants to
    /// read. So a folder that holds a repository can be moved there, changed
    /// and moved back, or made there and moved in; the project's own `.git`
    /// cannot. Refuses a system whose jail cannot do it
    /// ([`KEEPS_CONTROL_FILES`]), and one where a trial shows it does not.
    pub fn keep_control_files(mut self, in_work: bool) -> Result<Jail, String> {
        os::keeps().map_err(|why| {
            refuse(
                "a project's control files cannot be kept from a command that writes beside them",
                why,
            )
        })?;
        self.kept = Some(in_work);
        Ok(self)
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
        if let Some(why) = opens_devices(&dir) {
            return Err(refuse(
                "the temporary directory would open the machine's devices",
                why,
            ));
        }
        self.tmp = Some(dir);
        Ok(self)
    }

    /// This jail with the machine's NVIDIA GPUs: a command may start CUDA.
    /// Refuses a machine that has none, root where the machine's settings
    /// under `/proc` would open with it, and macOS, saying why.
    pub fn with_gpu(mut self) -> Result<Jail, String> {
        self.gpu = os::gpu_files().map_err(|why| {
            refuse(
                "the GPU was asked for and the jail's command could not use one",
                why,
            )
        })?;
        Ok(self)
    }

    /// The network of this jail's commands.
    pub fn network(&self) -> Network {
        self.network
    }

    /// The names of what this jail closes beyond its paths, in a fixed
    /// order. Never empty.
    pub fn closes(&self) -> Vec<&'static str> {
        let mut names = os::closes(self);
        names.extend(self.kept.map(|in_work| match in_work {
            true => CONTROL_FILES_KEPT,
            false => CONTROL_FILES_KEPT_IN_GRANTS,
        }));
        names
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

    /// What a command may write for the GPU's sake: its device files, and
    /// on Linux `/proc`, where CUDA names its threads. None unless
    /// [`Jail::with_gpu`] was asked for them.
    pub fn gpu(&self) -> &[PathBuf] {
        &self.gpu
    }

    /// The Landlock version of the kernel this jail was made on, 0 on macOS,
    /// which has none.
    pub fn abi(&self) -> u32 {
        self.abi
    }

    /// The Landlock rights this jail handles: every one not granted is
    /// denied. None on macOS, where the profile closes every operation.
    pub fn handled(&self) -> u64 {
        #[cfg(target_os = "linux")]
        return handled_for(self.abi);
        #[cfg(not(target_os = "linux"))]
        0
    }

    /// This jail around `working_dir`, ready to start commands. Refuses a
    /// working directory that would open the devices, and what the module of
    /// this system refuses.
    pub fn ruleset(&self, working_dir: &Path) -> Result<Ruleset, String> {
        if let Some(why) = opens_devices(working_dir) {
            return Err(refuse(
                "the working directory would open the machine's devices",
                why,
            ));
        }
        os::hold(self, working_dir).map(Ruleset)
    }
}

/// A jail around one working directory.
#[derive(Debug)]
pub struct Ruleset(os::Held);

impl Ruleset {
    /// `program`, to be given its arguments, environment and working
    /// directory and then spawned: it runs in the jail, or its start fails.
    pub fn command(&self, program: impl AsRef<OsStr>) -> Command {
        os::command(&self.0, program.as_ref())
    }
}
