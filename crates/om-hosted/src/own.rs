//! The files this crate keeps. Those it appends to, the queue and the cursor,
//! have one writer at a time, and an unfinished write is cut off with its bytes
//! kept beside. Those named by their digest are written once. The
//! rule of om-coord's journal (`crates/om-coord/src/log.rs`).
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-hosted).

use om_private::{append_own, keep, own, sync_parent, write_new_own, Kept};
use std::fs::{File, TryLockError};
use std::io::ErrorKind;
use std::path::Path;

fn say(path: &Path, what: impl std::fmt::Display) -> String {
    format!("{}: {what}", path.display())
}

/// Opens `path` to append to, this account's alone, and locks it until the
/// file is dropped. Taken before anything in it is read.
pub(crate) fn hold(path: &Path) -> Result<File, String> {
    let (file, kept) = append_own(path)?;
    file.try_lock().map_err(|e| match e {
        TryLockError::WouldBlock => say(path, "another process is writing it"),
        TryLockError::Error(e) => say(path, format_args!("cannot lock it: {e}")),
    })?;
    if kept == Kept::Made {
        sync_parent(path).map_err(|e| say(path, e))?;
    }
    Ok(file)
}

/// Cuts `file` back to its first `whole` bytes, after keeping the rest of
/// `bytes` in a new file beside it.
pub(crate) fn cut(file: &File, path: &Path, bytes: &[u8], whole: usize) -> Result<(), String> {
    let mut n = 0u32;
    loop {
        let mut name = path.as_os_str().to_owned();
        name.push(format!(".torn-{whole}-{n}"));
        match write_new_own(Path::new(&name), &bytes[whole..]) {
            Ok(()) => break,
            Err(e) if e.kind() == ErrorKind::AlreadyExists => n += 1,
            Err(e) => return Err(say(path, format_args!("cannot keep what is cut: {e}"))),
        }
    }
    file.set_len(whole as u64)
        .and_then(|()| file.sync_all())
        .map_err(|e| say(path, format_args!("cannot cut it: {e}")))
}

/// Makes `dir` this account's alone.
pub(crate) fn folder(dir: &Path) -> Result<(), String> {
    if keep(dir)? == Kept::Made {
        sync_parent(dir).map_err(|e| say(dir, e))?;
    }
    Ok(())
}

/// Keeps `bytes` at `path`, a name made of their digest. A file there with the
/// same bytes is this one; one with a part of them is a write that was cut.
pub(crate) fn keep_bytes(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let failed = |e: std::io::Error| e.to_string();
    match write_new_own(path, bytes) {
        Err(e) if e.kind() == ErrorKind::AlreadyExists => {
            own(path)?;
            let have = std::fs::read(path).map_err(failed)?;
            if have == bytes {
                return Ok(());
            }
            if !bytes.starts_with(&have) {
                return Err("a file of this name holds other bytes".to_string());
            }
            std::fs::remove_file(path).map_err(failed)?;
            write_new_own(path, bytes).map_err(failed)
        }
        done => done.map_err(failed),
    }
}
