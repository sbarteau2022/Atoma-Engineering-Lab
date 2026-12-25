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

use crate::digest::sha256;
use crate::sealed::Sealed;
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::PathBuf;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.store: {what} ({detail})"))
}

/// Content-addressed storage for command output. Sealed: the guarantees the
/// engine and replay state hold for the implementations in this crate, each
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

/// A store in one directory: one file per digest, named by its 64 hex digits.
#[derive(Debug)]
pub struct DirStore {
    dir: PathBuf,
}

impl DirStore {
    /// Opens the directory, creating it (and its parents) if it is missing.
    pub fn open(dir: impl Into<PathBuf>) -> Result<DirStore, OmError> {
        let dir = dir.into();
        fs::create_dir_all(&dir).map_err(|e| {
            refuse(
                "cannot create the store directory",
                format!("dir={}, error=\"{e}\"", dir.display()),
            )
        })?;
        Ok(DirStore { dir })
    }

    fn path_of(&self, digest: &Digest32) -> PathBuf {
        self.dir.join(digest.to_string())
    }
}

impl Sealed for DirStore {}

impl DeliverableStore for DirStore {
    fn put(&mut self, bytes: &[u8]) -> Result<Digest32, OmError> {
        let digest = sha256(bytes);
        let path = self.path_of(&digest);
        match fs::read(&path) {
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
        // Written beside its final name and renamed into it, so a reader
        // never sees half a file under a digest.
        let part = self
            .dir
            .join(format!("{digest}.part-{}", std::process::id()));
        let io =
            |what: &str, e: std::io::Error| refuse(what, format!("digest={digest}, error=\"{e}\""));
        let mut file: File = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&part)
            .map_err(|e| io("cannot create the file for the bytes", e))?;
        file.write_all(bytes)
            .and_then(|()| file.sync_all())
            .map_err(|e| io("cannot write the bytes", e))?;
        fs::rename(&part, &path).map_err(|e| io("cannot move the bytes into place", e))?;
        Ok(digest)
    }

    fn get(&self, digest: &Digest32) -> Result<Option<Vec<u8>>, OmError> {
        let bytes = match fs::read(self.path_of(digest)) {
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
/// a dev-dependency (this crate's own and `om-coord`'s); no served build has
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
