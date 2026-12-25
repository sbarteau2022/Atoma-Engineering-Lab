//! The jail on macOS: Seatbelt, the system's own sandbox, through
//! `/usr/bin/sandbox-exec`, with the profile of `seatbelt.rs`. No virtual
//! machine or container is started. The manual page of `sandbox-exec` calls
//! it deprecated; the Codex CLI, whose sandbox is the same call, says of it
//! that macOS and Chrome still rest on the same mechanism, and there is no
//! other that needs neither an entitlement nor a virtual machine.
//!
//! What it holds is what the Linux jail holds where macOS has the same
//! thing: files, starting programs, devices, signals to other processes,
//! sockets and inherited descriptors. What differs:
//! - macOS has no capabilities to drop, so a harness that runs as root is
//!   refused: root's command would keep what root may do.
//! - A program whose file is setuid does not start (`ps`, `sudo`).
//! - A sandbox cannot be made inside this one, so a tool that brings its
//!   own (`swift build`, a browser) fails and needs its option that runs
//!   without one. For the same reason the harness itself cannot make this
//!   jail when something already holds it in a sandbox: refused, with what
//!   the system said.
//! - No GPU: Metal needs services this jail closes.
//! - A program that cannot be started ends the call with `sandbox-exec`'s
//!   own status, where on Linux the start itself fails.
//!
//! [`ready`] does not take the profiles on trust: before the first jail of a
//! process it starts a command under each network's and checks that it runs,
//! and that a directory it may list without the jail cannot be listed inside
//! it. A machine where either fails is refused, naming `--unjailed-shell`.
//!
//! Provenance: written in this repository (2026-12-25). No source file is
//! carried. The command line is the one OpenAI describes for Codex
//! (openai.com/index/inside-the-codex-sandbox, 2026-11-18).

#![allow(unsafe_code)]

use super::seatbelt::{profile, Profile};
pub use super::seatbelt::{DEVICE_FILES, SYSTEM_READ};
use super::*;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

/// By its whole path: a program of that name found through `PATH` could be
/// anyone's.
const SANDBOX_EXEC: &str = "/usr/bin/sandbox-exec";

/// What a [`Ruleset`] holds here.
#[derive(Debug)]
pub struct Held(Profile);

/// 0: there is no Landlock here ([`Jail::abi`]).
pub fn ready() -> Result<u32, String> {
    static CHECKED: OnceLock<Result<(), String>> = OnceLock::new();
    CHECKED
        .get_or_init(check)
        .clone()
        .map(|()| 0)
        .map_err(|why| {
            refuse(
                "Seatbelt cannot confine the shell to the run's workspace",
                format!("{why}; give --unjailed-shell to run unconfined"),
            )
        })
}

fn check() -> Result<(), String> {
    // SAFETY: both calls only read the caller's user ids.
    if unsafe { libc::geteuid() == 0 || libc::getuid() == 0 } {
        return Err(
            "the harness runs as root, whose command would keep what root may do; run it as your own user"
                .to_string(),
        );
    }
    let said = |mut command: Command| -> Result<(bool, String), String> {
        let out = command
            .env_clear()
            .current_dir("/")
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("cannot start {:?}: {e}", command.get_program()))?;
        let words = String::from_utf8_lossy(&out.stderr).trim().to_string();
        Ok((out.status.success(), format!("{}: {words}", out.status)))
    };
    let list = |mut command: Command| {
        command.arg("/Users");
        said(command)
    };
    let (open, words) = list(Command::new("/bin/ls"))?;
    if !open {
        return Err(format!(
            "/bin/ls /Users fails without a jail ({words}), so whether the jail holds cannot be checked"
        ));
    }
    // Both, since each has rules the other has not, and a system that does
    // not take one of them starts no command at all.
    for network in [Network::Closed, Network::Internet] {
        let held = Held(profile(&[], &[], network));
        let (runs, words) = said(command(&held, OsStr::new("/usr/bin/true")))?;
        if !runs {
            return Err(format!(
                "/usr/bin/true does not run in the jail with {network:?} ({words}); if the harness is itself inside a sandbox, none can be made in it"
            ));
        }
        let (reached, _) = list(command(&held, OsStr::new("/bin/ls")))?;
        if reached {
            return Err(format!(
                "/bin/ls /Users succeeds inside the jail with {network:?}, so it does not hold"
            ));
        }
    }
    Ok(())
}

/// The names of what `jail` closes, in a fixed order.
pub fn closes(jail: &Jail) -> Vec<&'static str> {
    vec![
        SEATBELT,
        DESCRIPTORS_CLOSED,
        match jail.network {
            Network::Internet => SEATBELT_INTERNET,
            Network::Closed => SEATBELT_OFFLINE,
        },
    ]
}

/// The profile of `jail` around `working_dir`, with every path as the kernel
/// names it. One that cannot be followed is an error naming it.
pub fn hold(jail: &Jail, working_dir: &Path) -> Result<Held, String> {
    let real = |path: &PathBuf| {
        std::fs::canonicalize(path).map_err(|e| {
            refuse(
                "a path the jail grants cannot be followed",
                format!("{}: {e}", path.display()),
            )
        })
    };
    let working_dir = working_dir.to_path_buf();
    let full: Vec<PathBuf> = std::iter::once(&working_dir)
        .chain(&jail.tmp)
        .chain(&jail.write)
        .map(real)
        .collect::<Result<_, _>>()?;
    let read: Vec<PathBuf> = jail.read.iter().map(real).collect::<Result<_, _>>()?;
    Ok(Held(profile(&full, &read, jail.network)))
}

/// `program` started by `sandbox-exec` under the profile, in the same
/// process, so its process id is the command's. Every descriptor above the
/// three standard streams is marked close-on-exec first.
pub fn command(held: &Held, program: &OsStr) -> Command {
    use std::os::unix::process::CommandExt;
    let mut command = Command::new(SANDBOX_EXEC);
    command
        .arg("-p")
        .arg(&held.0.text)
        .args(held.0.definitions())
        .arg("--")
        .arg(program);
    // SAFETY: the closure makes system calls only and allocates nothing,
    // as a child between fork and exec must.
    unsafe {
        command.pre_exec(close_inherited_at_exec);
    }
    command
}

/// Runs in the child. Marked, not closed: the pipe the standard library
/// reports a failed `exec` through is among them.
fn close_inherited_at_exec() -> std::io::Result<()> {
    // SAFETY: reads the size of the caller's own descriptor table.
    let end = unsafe { libc::getdtablesize() };
    for fd in 3..end {
        // SAFETY: sets a flag on the caller's own descriptor. A number that
        // is not open fails with EBADF, which is no fault here.
        if unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } != 0 {
            let error = std::io::Error::last_os_error();
            if error.raw_os_error() != Some(libc::EBADF) {
                return Err(error);
            }
        }
    }
    Ok(())
}

/// No GPU is offered inside this jail.
pub fn gpu_files() -> Result<Vec<PathBuf>, String> {
    Err("the jail on macOS closes the services Metal needs, and there is no CUDA here".to_string())
}
