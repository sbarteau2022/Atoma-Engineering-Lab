//! Writing and reading the files of a record: a write that fails leaves the
//! file as it was, and a name that is no regular file is refused.
//!
//! Provenance: written in this repository for the crate audit (ONE_MIND
//! 3.3.2, findings SRV-2, SRV-3 and SRV-4).

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

/// The most bytes read of one file of a record: an `edge.log` of about five
/// million requests.
pub const MAX_RECORD_BYTES: u64 = 1 << 30;

/// An append that did not happen.
pub(crate) struct NotAppended {
    pub(crate) why: io::Error,
    /// The file could not be cut back either: it may end in a part of what
    /// was to be appended, so nothing more may be written after it.
    pub(crate) left_torn: bool,
}

/// Writes `bytes` at `end`, where the whole part of `file` ends, syncs them
/// and then does `seal`, which makes them count (the relay writes its head).
/// When any of the three fails the file is cut back to `end`.
pub(crate) fn append_whole(
    file: &mut File,
    end: u64,
    bytes: &[u8],
    seal: impl FnOnce() -> io::Result<()>,
) -> Result<(), NotAppended> {
    file.seek(SeekFrom::Start(end))
        .and_then(|_| file.write_all(bytes))
        .and_then(|()| file.sync_data())
        .and_then(|()| seal())
        .map_err(|why| NotAppended {
            why,
            left_torn: file.set_len(end).and_then(|()| file.sync_data()).is_err(),
        })
}

/// The bytes of the regular file at `path`, `max` at most ([`u64::MAX`]: any
/// size). A pipe or a device is refused before it is opened: opening a pipe
/// waits for a writer.
pub fn read_regular(path: &Path, max: u64) -> io::Result<Vec<u8>> {
    let refused = |why: &str| io::Error::new(io::ErrorKind::InvalidData, why.to_string());
    if !std::fs::metadata(path)?.is_file() {
        return Err(refused("not a regular file"));
    }
    let mut bytes = Vec::new();
    File::open(path)?
        .take(max.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max {
        return Err(refused("larger than a record's file may be"));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(name: &str, holds: &[u8]) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("om-server-{name}-{}", std::process::id()));
        std::fs::write(&p, holds).unwrap();
        p
    }

    /// A handle that can neither write nor cut stands for a disk that
    /// refuses both.
    #[test]
    fn a_file_that_cannot_be_cut_back_is_said_to_be_left_torn() {
        let p = file("no-cut", b"whole");
        let mut f = File::open(&p).unwrap();
        let e = append_whole(&mut f, 5, b"more", || Ok(())).unwrap_err();
        assert!(e.left_torn);
        std::fs::remove_file(&p).unwrap();
    }

    #[test]
    fn what_is_not_sealed_is_cut_off() {
        let p = file("not-sealed", b"whole");
        let mut f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
        let no = || Err(io::Error::other("no head"));
        let e = append_whole(&mut f, 5, b"more", no).unwrap_err();
        assert!(!e.left_torn);
        assert_eq!(std::fs::read(&p).unwrap(), b"whole");
        std::fs::remove_file(&p).unwrap();
    }

    #[test]
    fn a_file_over_the_bound_is_refused_and_one_at_it_is_read() {
        let p = file("bound", b"12345");
        assert_eq!(read_regular(&p, 5).unwrap(), b"12345");
        assert!(read_regular(&p, 4).is_err());
        std::fs::remove_file(&p).unwrap();
    }
}
