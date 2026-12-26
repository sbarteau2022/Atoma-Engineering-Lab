//! A system with neither Landlock nor Seatbelt: no jail is made, and
//! [`Jail::new`](super::Jail::new) says so, naming `--unjailed-shell`.
//!
//! Provenance: written in this repository (2026-12-25). No source file is
//! carried.

use super::*;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const SYSTEM_READ: &[&str] = &[];
pub const DEVICE_FILES: &[&str] = &[];

/// There is none: [`ready`] refuses first.
#[derive(Debug)]
pub enum Held {}

/// A path is followed, though no jail is made of it.
pub type Opened = ();

pub fn open(path: &Path) -> std::io::Result<(Opened, PathBuf)> {
    Ok(((), std::fs::canonicalize(path)?))
}

pub fn ready() -> Result<u32, String> {
    Err(refuse(
        "the shell cannot be confined to the run's workspace",
        format!(
            "this harness jails commands with Landlock on Linux and Seatbelt on macOS; this is {}; give --unjailed-shell to run unconfined",
            std::env::consts::OS
        ),
    ))
}

pub fn closes(_jail: &Jail) -> Vec<&'static str> {
    Vec::new()
}

pub fn keeps() -> Result<(), String> {
    Err("there is no jail here".to_string())
}

pub fn hold(_jail: &Jail, _working_dir: &Grant) -> Result<Held, String> {
    ready().and_then(|_| Err("no jail is made on this system".to_string()))
}

pub fn command(held: &Held, _program: &OsStr) -> Command {
    match *held {}
}

pub fn gpu_files() -> Result<Vec<PathBuf>, String> {
    Err("no jail is made on this system".to_string())
}
