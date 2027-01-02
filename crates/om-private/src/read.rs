//! Reading a file of a folder other programs can write to: only a regular
//! file, only up to a bound the caller names.
//!
//! Provenance: written in this repository (audit of om-harness, 2026-12,
//! finding A5 and fix HAR-3, as `crates/om-harness/src/files.rs`; moved here
//! 2027-01-02 so that every reader of a record holds one rule).
//!
//! A pipe in a file's place would hold the reader for ever, a link would send
//! it to a file nobody named, and a file without end would fill the memory.
//! All are refused before a byte is read. The checks are made on the opened
//! file, and the open neither follows a link nor waits for a pipe, so what is
//! checked is what is read. Only the last name is held to this: the
//! directories above it are the caller's to keep ([`crate::keep`]). The file
//! may belong to any account; [`crate::read_own`] is for one that must not.

use crate::plain;
use std::fs::{File, Metadata, OpenOptions};
use std::io::{Error, Read, Result};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileTypeExt, OpenOptionsExt};
use std::path::Path;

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

fn not_regular(meta: &Metadata) -> Error {
    Error::other(format!("not a regular file: it is {}", kind_of(meta)))
}

fn too_long(len: u64, limit: u64) -> Error {
    Error::other(format!(
        "the file is longer than any this crate reads: len={len}, limit={limit}"
    ))
}

/// Opens `path` as `options` say if it is a regular file of at most `largest`
/// bytes, not reached by a link. `options` must not create or truncate, and
/// their custom flags are replaced. A file can still grow: read no further
/// than `largest`.
pub fn open_regular(path: &Path, options: &mut OpenOptions, largest: u64) -> Result<File> {
    // A name written as a folder's is left as it is, for the system to
    // refuse a file by it: made plain it would name the file.
    let bytes = path.as_os_str().as_bytes();
    let path = match bytes.ends_with(b"/") || bytes.ends_with(b"/.") {
        true => path.to_path_buf(),
        false => plain(path),
    };
    options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_NOCTTY);
    let file = match options.open(&path) {
        Ok(file) => file,
        // A link, a socket, and a pipe or folder opened to write fail the
        // open, each with an error that does not say which it was.
        Err(e) => {
            return Err(match std::fs::symlink_metadata(&path) {
                Ok(named) if !named.is_file() => not_regular(&named),
                _ => e,
            })
        }
    };
    let opened = file.metadata()?;
    if !opened.is_file() {
        return Err(not_regular(&opened));
    }
    if opened.len() > largest {
        return Err(too_long(opened.len(), largest));
    }
    Ok(file)
}

/// [`open_regular`] to be read.
pub fn open_to_read(path: &Path, largest: u64) -> Result<File> {
    open_regular(path, OpenOptions::new().read(true), largest)
}

/// The bytes of the file [`open_to_read`] opens, at most `largest`.
pub fn read_regular(path: &Path, largest: u64) -> Result<Vec<u8>> {
    let file = open_to_read(path, largest)?;
    let len = file.metadata()?.len();
    read_up_to(file, len, largest)
}

/// What `from` holds, said to be `len` bytes. A file that grows while it is
/// read is cut one byte past the bound and refused.
fn read_up_to(from: impl Read, len: u64, limit: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(usize::try_from(len.min(limit)).unwrap_or(0));
    from.take(limit.saturating_add(1)).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(too_long(bytes.len() as u64, limit));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without the cut this would never end.
    #[test]
    fn a_source_that_grows_past_the_bound_is_cut_and_refused() {
        assert_eq!(read_up_to(&[7; 100][..], 5, 100).unwrap(), [7; 100]);
        assert_eq!(
            read_up_to(std::io::repeat(7), 5, 100)
                .unwrap_err()
                .to_string(),
            "the file is longer than any this crate reads: len=101, limit=100"
        );
        assert_eq!(read_up_to(&[7; 3][..], 3, u64::MAX).unwrap(), [7; 3]);
    }
}
