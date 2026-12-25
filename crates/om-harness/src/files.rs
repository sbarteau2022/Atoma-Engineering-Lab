//! Reading a file whole: only a regular file, and only up to a bound.
//!
//! Provenance: written in this repository (audit of om-harness, 2026-12,
//! finding A5 and fix HAR-3 of
//! `evidence/crate-audit/om-harness/PREREG-FIX.txt`).
//!
//! The store, the loop log and the trace are read from folders other
//! programs can write to. A pipe in a file's place would hold the reader for
//! ever, a link would send it to a file nobody named, and a file without end
//! would fill the memory. All of them are refused before a byte is read.

use crate::executor::MAX_OUTPUT_LIMIT;
use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{Error, Read, Result};
use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt};
use std::path::Path;

/// The longest file read, and the longest the store writes: the largest
/// output an executor may be set to keep.
pub(crate) const MAX_FILE_BYTES: u64 = MAX_OUTPUT_LIMIT;

/// `O_NONBLOCK`, which the standard library does not name: the open of a
/// pipe that took the file's place after the look at it returns instead of
/// waiting for the pipe's other end. It changes nothing for a regular file.
/// Zero on a system whose value is not known here: the look alone guards.
const NONBLOCK: i32 = if cfg!(all(
    any(target_os = "linux", target_os = "android"),
    any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "riscv64"
    )
)) {
    0o4000
} else if cfg!(target_vendor = "apple") {
    0x4
} else {
    0
};

fn kind_of(meta: &Metadata) -> &'static str {
    let kind = meta.file_type();
    if kind.is_symlink() {
        "a link"
    } else if kind.is_dir() {
        "a folder"
    } else if kind.is_fifo() {
        "a pipe"
    } else if kind.is_socket() {
        "a socket"
    } else {
        "a device"
    }
}

fn too_long(len: u64) -> Error {
    Error::other(format!(
        "the file is longer than any this crate reads: len={len}, limit={MAX_FILE_BYTES}"
    ))
}

/// How often a file is looked at and opened again because another one was
/// renamed into its place in between. A writer of the same digest does that
/// at most once per write, so more than a few in a row is no store's work.
const LOOKS: usize = 100;

/// Opens `path` as `options` say if it is a regular file, not longer than
/// [`MAX_FILE_BYTES`]. A link is not followed. `options` must not create.
pub(crate) fn open_regular(path: &Path, options: &mut OpenOptions) -> Result<File> {
    options.custom_flags(NONBLOCK);
    for _ in 0..LOOKS {
        let named = fs::symlink_metadata(path)?;
        if !named.is_file() {
            return Err(Error::other(format!(
                "not a regular file: it is {}",
                kind_of(&named)
            )));
        }
        if named.len() > MAX_FILE_BYTES {
            return Err(too_long(named.len()));
        }
        let file = options.open(path)?;
        let opened = file.metadata()?;
        if (opened.dev(), opened.ino()) == (named.dev(), named.ino()) {
            return Ok(file);
        }
    }
    Err(Error::other(format!(
        "another file took this one's place each time it was opened: tries={LOOKS}"
    )))
}

/// The bytes of the regular file at `path`.
pub(crate) fn read(path: &Path) -> Result<Vec<u8>> {
    let file = open_regular(path, OpenOptions::new().read(true))?;
    let mut bytes = Vec::with_capacity(file.metadata()?.len().min(MAX_FILE_BYTES) as usize);
    // A file that grows while it is read is still cut at the bound.
    file.take(MAX_FILE_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err(too_long(bytes.len() as u64));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// What a second writer of the same digest does to a reader: the file is
    /// replaced by a whole one, again and again, while it is read.
    #[test]
    fn a_file_renamed_into_place_while_it_is_read_is_read_all_the_same() {
        let dir = std::env::temp_dir().join(format!("om-harness-renamed-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let (path, next) = (dir.join("file"), dir.join("next"));
        fs::write(&path, b"whole").unwrap();
        let done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                while !done.load(Ordering::Relaxed) {
                    fs::write(&next, b"whole").unwrap();
                    fs::rename(&next, &path).unwrap();
                }
            });
            let wrong: Vec<_> = (0..20_000)
                .map(|_| read(&path).map_err(|e| e.to_string()))
                .filter(|r| r.as_deref() != Ok(b"whole".as_slice()))
                .collect();
            done.store(true, Ordering::Relaxed);
            assert_eq!(wrong, Vec::<std::result::Result<Vec<u8>, String>>::new());
        });
        fs::remove_dir_all(&dir).unwrap();
    }
}
