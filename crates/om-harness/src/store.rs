//! The deliverable store: output bytes, kept under their SHA-256.
//!
//! Provenance: written in this repository (packet P5-05, ONE_MIND.md §3.6).
//! The research-grade harness
//! (`sbarteau2022/MetaSuperIntelligenceLabs-GlobalHack-A-thon-SoloDevTrack`
//! at `3a2ceca9f1`, record IR-C-HAR-01, audit
//! `evidence/intake/harness/AUDIT.txt`) met neither G-HAR-1 nor G-HAR-2, and
//! no code of it is carried.
//!
//! A receipt names an output by digest; the store is where the bytes are. It
//! is addressed only by content, so a stored file either is what its name says
//! or is refused.
//!
//! What is stored may be private (a command's output, a file of a
//! workspace), so the directory a store makes and every file in it are open
//! to their owner alone. A file is written under a name no other writer has
//! and renamed to its digest when it is whole, so writers of the same bytes,
//! in one process or in many, do not disturb each other.

use crate::digest::sha256;
use crate::files::{self, MAX_FILE_BYTES};
use crate::sealed::Sealed;
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.store: {what} ({detail})"))
}

/// Content-addressed storage for command output. Sealed: the guarantees the
/// loop and replay state hold for the implementations in this crate, each
/// with its own tests.
///
/// A type outside this crate cannot be a store, whatever its `put` and `get`
/// do:
///
/// ```compile_fail,E0277
/// use om_harness::DeliverableStore;
/// use om_ir::{digest::Digest32, OmError};
///
/// struct Mine;
/// impl DeliverableStore for Mine {
///     fn put(&mut self, _: &[u8]) -> Result<Digest32, OmError> {
///         unimplemented!()
///     }
///     fn get(&self, _: &Digest32) -> Result<Option<Vec<u8>>, OmError> {
///         unimplemented!()
///     }
/// }
/// ```
///
/// and it cannot name the seal to get past that:
///
/// ```compile_fail,E0603
/// struct Mine;
/// impl om_harness::sealed::Sealed for Mine {}
/// ```
pub trait DeliverableStore: Sealed {
    /// Stores `bytes` and returns their SHA-256. Storing the same bytes again
    /// is fine; refuses if the store already holds different bytes under that
    /// digest, and never overwrites them.
    fn put(&mut self, bytes: &[u8]) -> Result<Digest32, OmError>;

    /// The bytes stored under `digest`, or `None` if nothing is. Hashes what
    /// it read and refuses, naming the digest, if the bytes are not the ones
    /// the digest names.
    fn get(&self, digest: &Digest32) -> Result<Option<Vec<u8>>, OmError>;
}

/// How many names for an unfinished file are tried before a write is refused.
/// A name is taken only if a process with this one's number left it behind.
const PART_NAMES: usize = 1000;

/// The next number for the name of an unfinished file, over all stores of
/// this process.
static NEXT_PART: AtomicU64 = AtomicU64::new(0);

/// Makes `dir`, for its owner alone, unless it is a directory already.
fn make_dir(dir: &Path) -> std::io::Result<()> {
    if dir.is_dir() {
        return Ok(());
    }
    if let Some(parent) = dir.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    match DirBuilder::new().mode(0o700).create(dir) {
        // Another opener made it first.
        Err(e) if e.kind() == ErrorKind::AlreadyExists && dir.is_dir() => Ok(()),
        made => made,
    }
}

/// A store in one directory: one file per digest, named by its 64 hex digits.
#[derive(Debug)]
pub struct DirStore {
    dir: PathBuf,
    /// [`MAX_FILE_BYTES`], less only in the test of the bound.
    longest: u64,
}

impl DirStore {
    /// Opens the directory, creating it (and its parents) if it is missing.
    /// A directory made here is open to its owner alone (mode 0700); one that
    /// was there keeps its mode, and parents are made as the process makes
    /// any directory. Its files are their owner's alone (mode 0600) in either
    /// case, so two accounts cannot share one store: that is on purpose, the
    /// files hold prompts and answers. A writer that is killed can leave its
    /// unfinished file (`.part-` in the name); no reader takes it for bytes.
    pub fn open(dir: impl Into<PathBuf>) -> Result<DirStore, OmError> {
        let dir = dir.into();
        make_dir(&dir).map_err(|e| {
            refuse(
                "cannot create the store directory",
                format!("dir={}, error=\"{e}\"", dir.display()),
            )
        })?;
        Ok(DirStore {
            dir,
            longest: MAX_FILE_BYTES,
        })
    }

    /// Opens the directory of a run that was recorded, to read it. Refuses
    /// one that is missing, where [`DirStore::open`] would leave a new, empty
    /// folder in the evidence.
    pub fn open_recorded(dir: impl Into<PathBuf>) -> Result<DirStore, OmError> {
        let dir = dir.into();
        if !dir.is_dir() {
            return Err(refuse(
                "the store directory is not there",
                format!("dir={}", dir.display()),
            ));
        }
        DirStore::open(dir)
    }

    fn path_of(&self, digest: &Digest32) -> PathBuf {
        self.dir.join(digest.to_string())
    }

    /// A new, empty file for bytes on their way to `digest`. It is always
    /// made here: whatever holds the name already (a file a dead process
    /// left, a pipe, a folder, a link) is passed by and never opened.
    fn part(&self, digest: &Digest32) -> std::io::Result<(PathBuf, File)> {
        let mut last = None;
        for _ in 0..PART_NAMES {
            let number = NEXT_PART.fetch_add(1, Ordering::Relaxed);
            let part = self
                .dir
                .join(format!("{digest}.part-{}-{number}", std::process::id()));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&part)
            {
                Ok(file) => return Ok((part, file)),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => last = Some(e),
                Err(e) => return Err(e),
            }
        }
        Err(last.expect("at least one name is tried"))
    }

    /// Writes `bytes` beside `path` and renames them into it, so a reader
    /// never sees half a file under a digest. A write that fails leaves no
    /// unfinished file.
    fn place(&self, digest: &Digest32, path: &Path, bytes: &[u8]) -> Result<(), OmError> {
        let io =
            |what: &str, e: std::io::Error| refuse(what, format!("digest={digest}, error=\"{e}\""));
        let (part, mut file) = self
            .part(digest)
            .map_err(|e| io("cannot create the file for the bytes", e))?;
        let placed = file
            .write_all(bytes)
            .and_then(|()| file.sync_all())
            .map_err(|e| io("cannot write the bytes", e))
            .and_then(|()| {
                fs::rename(&part, path).map_err(|e| io("cannot move the bytes into place", e))
            });
        if placed.is_err() {
            // The write's own error is the one to report.
            let _ = fs::remove_file(&part);
        }
        placed
    }
}

impl Sealed for DirStore {}

impl DeliverableStore for DirStore {
    fn put(&mut self, bytes: &[u8]) -> Result<Digest32, OmError> {
        let digest = sha256(bytes);
        let path = self.path_of(&digest);
        if bytes.len() as u64 > self.longest {
            return Err(refuse(
                "the bytes are more than a file of the store may hold",
                format!(
                    "digest={digest}, len={}, limit={}",
                    bytes.len(),
                    self.longest
                ),
            ));
        }
        match files::read(&path) {
            Ok(held) if held == bytes => return Ok(digest),
            Ok(held) => {
                return Err(refuse(
                    "the store holds different bytes under this digest; nothing is overwritten",
                    format!(
                        "digest={digest}, stored_len={}, new_len={}",
                        held.len(),
                        bytes.len()
                    ),
                ))
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => {
                return Err(refuse(
                    "cannot read the file the digest names",
                    format!("digest={digest}, error=\"{e}\""),
                ))
            }
        }
        self.place(&digest, &path, bytes)?;
        Ok(digest)
    }

    fn get(&self, digest: &Digest32) -> Result<Option<Vec<u8>>, OmError> {
        let bytes = match files::read(&self.path_of(digest)) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(refuse(
                    "cannot read the file the digest names",
                    format!("digest={digest}, error=\"{e}\""),
                ))
            }
        };
        let found = sha256(&bytes);
        if found != *digest {
            return Err(refuse(
                "the stored bytes do not hash to the digest they are named by",
                format!("digest={digest}, found={found}, len={}", bytes.len()),
            ));
        }
        Ok(Some(bytes))
    }
}

/// A store for replay over another store: it serves what that store holds
/// and accepts a write only of bytes that store already holds under their
/// digest. It writes nothing, so a replay cannot add to a run's store.
///
/// Two replays read through it, each with its own sentence for bytes the
/// store lacks. [`ReplayStore::over`] is the coordinator's: its refusal names
/// the site `harness.coord`, not `harness.store`, since this store was
/// written there and recorded refusals hold that sentence byte for byte. The
/// loop's replay takes its own, whose refusal names `harness.loop.replay`.
pub struct ReplayStore<'a, S: DeliverableStore + ?Sized> {
    inner: &'a S,
    lacks: fn(&Digest32, usize) -> String,
    missing: Option<(Digest32, usize)>,
}

impl<'a, S: DeliverableStore + ?Sized> ReplayStore<'a, S> {
    pub fn over(inner: &'a S) -> ReplayStore<'a, S> {
        ReplayStore {
            inner,
            // The sentence of the coordinator's replay, this store's first
            // user, kept as it was when the store lived there.
            lacks: |digest, len| {
                format!("harness.coord: replay would store bytes the store does not hold (digest={digest}, len={len})")
            },
            missing: None,
        }
    }

    /// The store of [`crate::replay_loop`].
    pub(crate) fn for_loop(inner: &'a S) -> ReplayStore<'a, S> {
        ReplayStore {
            inner,
            lacks: |digest, len| {
                format!("harness.loop.replay: the store does not hold bytes the replay rebuilt (digest={digest}, len={len})")
            },
            missing: None,
        }
    }

    /// The digest and the length of the first write that was refused because
    /// the store does not hold its bytes.
    pub(crate) fn missing(&self) -> Option<(Digest32, usize)> {
        self.missing
    }
}

impl<S: DeliverableStore + ?Sized> Sealed for ReplayStore<'_, S> {}

impl<S: DeliverableStore + ?Sized> DeliverableStore for ReplayStore<'_, S> {
    fn put(&mut self, bytes: &[u8]) -> Result<Digest32, OmError> {
        let digest = sha256(bytes);
        match self.inner.get(&digest)? {
            Some(held) if held == bytes => Ok(digest),
            _ => {
                self.missing.get_or_insert((digest, bytes.len()));
                Err(OmError::Refused((self.lacks)(&digest, bytes.len())))
            }
        }
    }

    fn get(&self, digest: &Digest32) -> Result<Option<Vec<u8>>, OmError> {
        self.inner.get(digest)
    }
}

/// A store behind a gate: every `put` asks the gate first, and a gate that
/// refuses stops the write before a byte is stored; `get` is the inner
/// store's. The seam for crash tests of code built on a store (a process
/// that dies at a write): the trait is sealed, so the wrapper is here. Only
/// with the off-by-default `test-seam` feature, which tests turn on through
/// a dev-dependency (this crate's own, `om-coord`'s and
/// `om-harness-model`'s); no served build has
/// a store that can be told to fail.
#[cfg(feature = "test-seam")]
pub struct GatedStore<S: DeliverableStore, G: FnMut() -> Result<(), OmError>> {
    inner: S,
    gate: G,
}

#[cfg(feature = "test-seam")]
impl<S: DeliverableStore, G: FnMut() -> Result<(), OmError>> GatedStore<S, G> {
    pub fn new(inner: S, gate: G) -> GatedStore<S, G> {
        GatedStore { inner, gate }
    }

    /// The store behind the gate.
    pub fn inner(&self) -> &S {
        &self.inner
    }
}

#[cfg(feature = "test-seam")]
impl<S: DeliverableStore, G: FnMut() -> Result<(), OmError>> Sealed for GatedStore<S, G> {}

#[cfg(feature = "test-seam")]
impl<S: DeliverableStore, G: FnMut() -> Result<(), OmError>> DeliverableStore for GatedStore<S, G> {
    fn put(&mut self, bytes: &[u8]) -> Result<Digest32, OmError> {
        (self.gate)()?;
        self.inner.put(bytes)
    }

    fn get(&self, digest: &Digest32) -> Result<Option<Vec<u8>>, OmError> {
        self.inner.get(digest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::os::unix::fs::{symlink, FileTypeExt, PermissionsExt};
    use std::process::Command;

    fn folder(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("om-harness-{tag}-{}", std::process::id()));
        fs::remove_dir_all(&dir).ok();
        fs::create_dir(&dir).unwrap();
        dir
    }

    fn names(dir: &Path) -> Vec<PathBuf> {
        fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect()
    }

    /// Bytes no reader would take back are refused before a file is made.
    #[test]
    fn bytes_over_the_bound_are_not_stored() {
        let dir = folder("bound");
        let mut store = DirStore::open(dir.join("store")).unwrap();
        store.longest = 4;
        store.put(b"four").unwrap();
        let digest = sha256(b"fives");
        assert_eq!(
            store.put(b"fives").unwrap_err().to_string(),
            refuse(
                "the bytes are more than a file of the store may hold",
                format!("digest={digest}, len=5, limit=4")
            )
            .to_string()
        );
        assert_eq!(names(&store.dir), [store.path_of(&sha256(b"four"))]);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Reading a recorded run makes no folder in it.
    #[test]
    fn a_recorded_store_that_is_missing_is_refused_and_not_made() {
        let dir = folder("recorded");
        let gone = dir.join("store");
        assert_eq!(
            DirStore::open_recorded(&gone).unwrap_err().to_string(),
            refuse(
                "the store directory is not there",
                format!("dir={}", gone.display())
            )
            .to_string()
        );
        assert!(!gone.exists());
        let digest = DirStore::open(&gone).unwrap().put(b"bytes").unwrap();
        let read = DirStore::open_recorded(&gone).unwrap();
        assert_eq!(read.get(&digest).unwrap(), Some(b"bytes".to_vec()));
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A pipe, a folder, a link and a dead writer's file hold the names the
    /// next unfinished files would get: each is passed by, none is opened.
    #[test]
    fn whatever_holds_the_name_of_an_unfinished_file_is_passed_by() {
        let dir = folder("part-taken");
        let outside = dir.join("outside");
        fs::write(&outside, b"not the store's").unwrap();
        let mut store = DirStore::open(dir.join("store")).unwrap();
        let digest = sha256(b"bytes");
        // Other tests of this process take numbers meanwhile, but not 100.
        let first = NEXT_PART.load(Ordering::Relaxed);
        let taken: Vec<PathBuf> = (first..first + 100)
            .map(|n| {
                store
                    .dir
                    .join(format!("{digest}.part-{}-{n}", std::process::id()))
            })
            .collect();
        for (i, name) in taken.iter().enumerate() {
            match i % 4 {
                0 => assert!(Command::new("mkfifo").arg(name).status().unwrap().success()),
                1 => fs::create_dir(name).unwrap(),
                2 => symlink(&outside, name).unwrap(),
                _ => fs::write(name, b"left behind").unwrap(),
            }
        }
        assert_eq!(store.put(b"bytes").unwrap(), digest);
        assert_eq!(store.get(&digest).unwrap(), Some(b"bytes".to_vec()));
        assert!(NEXT_PART.load(Ordering::Relaxed) > first + 100);
        assert_eq!(fs::read(&outside).unwrap(), b"not the store's");
        for (i, name) in taken.iter().enumerate() {
            let kind = fs::symlink_metadata(name).unwrap().file_type();
            assert!(match i % 4 {
                0 => kind.is_fifo(),
                1 => kind.is_dir(),
                2 => kind.is_symlink(),
                _ => fs::read(name).unwrap() == b"left behind",
            });
        }
        assert_eq!(names(&store.dir).len(), taken.len() + 1);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_store_and_its_files_are_open_to_their_owner_alone() {
        let dir = folder("modes");
        let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o777;
        let mut made = DirStore::open(dir.join("run").join("store")).unwrap();
        let digest = made.put(b"bytes").unwrap();
        assert_eq!(mode(&made.dir), 0o700);
        assert_eq!(mode(&made.path_of(&digest)), 0o600);
        // A folder that was there keeps the mode its owner gave it.
        let given = dir.join("given");
        fs::create_dir(&given).unwrap();
        fs::set_permissions(&given, fs::Permissions::from_mode(0o750)).unwrap();
        DirStore::open(&given).unwrap();
        assert_eq!(mode(&given), 0o750);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// The write itself fails: this test runs itself again in a shell that
    /// lets no file grow past a few KiB.
    #[test]
    fn a_write_that_fails_half_way_leaves_no_part() {
        const DIR: &str = "OM_HARNESS_SMALL_FILES_DIR";
        if let Some(dir) = std::env::var_os(DIR) {
            let said = DirStore::open(dir).unwrap().put(&[7; 1 << 20]).unwrap_err();
            assert!(
                said.to_string().contains("cannot write the bytes"),
                "{said}"
            );
            return;
        }
        let dir = folder("small-files");
        let done = Command::new("/bin/sh")
            .args(["-c", "trap '' XFSZ; ulimit -f 8; exec \"$0\" \"$@\""])
            .arg(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "store::tests::a_write_that_fails_half_way_leaves_no_part",
            ])
            .env(DIR, &dir)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&done.stdout);
        assert!(done.status.success() && text.contains("1 passed"), "{text}");
        assert_eq!(names(&dir), Vec::<PathBuf>::new());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_file_that_cannot_be_moved_into_place_leaves_no_part() {
        let dir = folder("place");
        let store = DirStore::open(&dir).unwrap();
        let digest = sha256(b"bytes");
        // A folder in the way, come after `put` looked.
        let path = store.path_of(&digest);
        fs::create_dir(&path).unwrap();
        let said = store.place(&digest, &path, b"bytes").unwrap_err();
        assert!(said
            .to_string()
            .contains("cannot move the bytes into place"));
        assert_eq!(names(&dir), vec![path]);
        fs::remove_dir_all(&dir).unwrap();
    }
}
