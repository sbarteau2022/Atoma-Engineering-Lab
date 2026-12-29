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
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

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
            // Beside it and then over it, so that others who keep the same
            // bytes now see one whole file or the other.
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let mut beside = path.as_os_str().to_owned();
            let n = NEXT.fetch_add(1, Relaxed);
            beside.push(format!(".{}-{n}.new", std::process::id()));
            let beside = Path::new(&beside);
            write_new_own(beside, bytes)
                .and_then(|()| std::fs::rename(beside, path))
                .and_then(|()| sync_parent(path))
                .map_err(failed)
        }
        done => done.map_err(failed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_is_kept_whole_whoever_keeps_it_and_never_over_another() {
        let dir = std::env::temp_dir().join(format!("om-hosted-own-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        folder(&dir).unwrap();
        let path = dir.join("a");
        let bytes = vec![7; 100_000];
        // Each round starts from nothing or from a write that was cut.
        for round in 0..100 {
            let _ = std::fs::remove_file(&path);
            if round % 2 == 1 {
                write_new_own(&path, &bytes[..round]).unwrap();
            }
            std::thread::scope(|s| {
                for _ in 0..3 {
                    s.spawn(|| {
                        keep_bytes(&path, &bytes).unwrap();
                        assert!(std::fs::read(&path).unwrap() == bytes);
                    });
                }
            });
        }
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        let why = keep_bytes(&path, b"other").unwrap_err();
        assert!(why.contains("other bytes"), "{why}");
        assert!(std::fs::read(&path).unwrap() == bytes);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
