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

fn too_long(len: u64, limit: u64) -> Error {
    Error::other(format!(
        "the file is longer than any this crate reads: len={len}, limit={limit}"
    ))
}

/// How often a file is looked at and opened again because another one was
/// renamed into its place in between. A writer of the same digest does that
/// at most once per write, so more than a few in a row is no store's work.
const LOOKS: usize = 100;

/// Opens `path` as `options` say if it is a regular file, not longer than
/// [`MAX_FILE_BYTES`]. A link is not followed. `options` must not create.
pub(crate) fn open_regular(path: &Path, options: &mut OpenOptions) -> Result<File> {
    open_up_to(path, options, MAX_FILE_BYTES, || {})
}

/// Opens the file at `path` to be read, for a crate that reads a folder other
/// programs write to: a regular file, not reached by a link, of at most
/// `largest` bytes, all of it checked on the opened file. The open does not
/// wait. A file can still grow: read no further than `largest`.
pub fn open_to_read(path: &Path, largest: u64) -> Result<File> {
    open_up_to(path, OpenOptions::new().read(true), largest, || {})
}

/// [`open_regular`] with its bound, and with what happens between the look
/// at the name and the open: nothing, except in the tests of that moment.
fn open_up_to(
    path: &Path,
    options: &mut OpenOptions,
    limit: u64,
    mut looked: impl FnMut(),
) -> Result<File> {
    options.custom_flags(NONBLOCK);
    for _ in 0..LOOKS {
        let named = fs::symlink_metadata(path)?;
        if !named.is_file() {
            return Err(Error::other(format!(
                "not a regular file: it is {}",
                kind_of(&named)
            )));
        }
        if named.len() > limit {
            return Err(too_long(named.len(), limit));
        }
        looked();
        let file = options.open(path)?;
        let opened = file.metadata()?;
        // The number alone does not do: a pipe or a longer file made after
        // the first one was removed can be given the same number.
        if (opened.dev(), opened.ino()) == (named.dev(), named.ino())
            && opened.is_file()
            && opened.len() <= limit
        {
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
    let len = file.metadata()?.len();
    read_up_to(file, len, MAX_FILE_BYTES)
}

/// What `from` holds, said to be `len` bytes. A file that grows while it is
/// read is cut at the bound and refused.
fn read_up_to(from: impl Read, len: u64, limit: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(len.min(limit) as usize);
    from.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(too_long(bytes.len() as u64, limit));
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

    /// Opens `file` in a folder of its own while `swap` puts something else
    /// under its name after each look, and gives what came of it. The open
    /// runs on its own thread: one that waits for a pipe's other end fails
    /// the test instead of holding it.
    fn swapped(tag: &str, swap: impl Fn(&Path) + Send + 'static) -> (Result<File>, usize) {
        let dir = std::env::temp_dir().join(format!("om-harness-{tag}-{}", std::process::id()));
        fs::remove_dir_all(&dir).ok();
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("file");
        fs::write(&path, b"looked at").unwrap();
        let (tell, told) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut looks = 0;
            let opened = open_up_to(&path, OpenOptions::new().read(true), 100, || {
                looks += 1;
                swap(&path);
            });
            tell.send((opened, looks)).ok();
        });
        let got = told
            .recv_timeout(std::time::Duration::from_secs(20))
            .expect("the open does not wait");
        fs::remove_dir_all(&dir).unwrap();
        got
    }

    /// Between the look and the open the name can come to stand for another
    /// file. What was opened is then not what was looked at, and it is looked
    /// at anew: a link and a pipe are refused, a file that is swapped every
    /// time is given up.
    #[test]
    fn what_took_the_files_place_after_the_look_is_never_handed_back() {
        let (link, looks) = swapped("swap-link", |path| {
            let outside = path.with_file_name("outside");
            fs::write(&outside, b"nobody named this").unwrap();
            fs::remove_file(path).unwrap();
            std::os::unix::fs::symlink(&outside, path).unwrap();
        });
        assert_eq!(
            link.unwrap_err().to_string(),
            "not a regular file: it is a link"
        );
        assert_eq!(looks, 1);

        let (pipe, looks) = swapped("swap-pipe", |path| {
            fs::remove_file(path).unwrap();
            let made = std::process::Command::new("mkfifo").arg(path).status();
            assert!(made.unwrap().success());
        });
        assert_eq!(
            pipe.unwrap_err().to_string(),
            "not a regular file: it is a pipe"
        );
        assert_eq!(looks, 1);

        // Written longer in place: the same file, and no longer within bounds.
        let (long, looks) = swapped("swap-long", |path| fs::write(path, [7; 101]).unwrap());
        assert_eq!(
            long.unwrap_err().to_string(),
            "the file is longer than any this crate reads: len=101, limit=100"
        );
        assert_eq!(looks, 1);

        let (file, looks) = swapped("swap-file", |path| {
            let next = path.with_file_name("next");
            fs::write(&next, b"another").unwrap();
            fs::rename(&next, path).unwrap();
        });
        assert_eq!(
            file.unwrap_err().to_string(),
            "another file took this one's place each time it was opened: tries=100"
        );
        assert_eq!(looks, LOOKS);
    }

    /// The length is refused at the look, before the file is opened, and a
    /// file that is longer than it said is cut one byte past the bound.
    #[test]
    fn a_file_over_the_bound_is_not_opened_and_one_that_grows_is_cut() {
        let path = std::env::temp_dir().join(format!("om-harness-long-{}", std::process::id()));
        fs::write(&path, [7; 101]).unwrap();
        let mut looks = 0;
        let mut open =
            |limit| open_up_to(&path, OpenOptions::new().read(true), limit, || looks += 1);
        assert_eq!(
            open(100).unwrap_err().to_string(),
            "the file is longer than any this crate reads: len=101, limit=100"
        );
        open(101).unwrap();
        assert_eq!(looks, 1);
        fs::remove_file(&path).unwrap();

        assert_eq!(read_up_to(&[7; 100][..], 5, 100).unwrap(), [7; 100]);
        // Without the cut this would never end.
        assert_eq!(
            read_up_to(std::io::repeat(7), 5, 100)
                .unwrap_err()
                .to_string(),
            "the file is longer than any this crate reads: len=101, limit=100"
        );
    }
}
