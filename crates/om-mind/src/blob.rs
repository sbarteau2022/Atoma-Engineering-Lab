//! Content-addressed payload files: where an atom's bytes live (§3.5.1: tensor
//! bytes on local SSD, digest checked; never in the database).
//!
//! Provenance: written in this repository (packet MIND-1, 2026-12-22). No
//! source file is carried.
//!
//! A payload is stored at `DIR/xx/<64 hex>` where `xx` is the digest's first
//! byte. A write goes to a temporary name, is synced, then renamed, so a crash
//! leaves either no file or the whole file. A read hashes the bytes and
//! refuses them unless they match the digest and the expected length
//! (§3.5.1 rule 4: hashes authorize).

use crate::canon::sha256;
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

/// The payload files of one mind.
#[derive(Debug, Clone)]
pub struct Blobs {
    dir: PathBuf,
}

fn io(site: &str, path: &Path, e: std::io::Error) -> OmError {
    OmError::Refused(format!(
        "om-mind blob {site}: {e} (path={})",
        path.display()
    ))
}

impl Blobs {
    /// Opens (and creates) the payload directory.
    pub fn open(dir: &Path) -> Result<Self, OmError> {
        fs::create_dir_all(dir).map_err(|e| io("open", dir, e))?;
        Ok(Self {
            dir: dir.to_path_buf(),
        })
    }

    /// The path a digest is stored at.
    pub fn path(&self, d: &Digest32) -> PathBuf {
        let hex = d.to_string();
        self.dir.join(&hex[..2]).join(hex)
    }

    /// Stores `bytes` and returns their digest. Storing the same bytes twice
    /// is one file.
    pub fn put(&self, bytes: &[u8]) -> Result<Digest32, OmError> {
        let d = sha256(bytes);
        let path = self.path(&d);
        if path.exists() {
            // Checked, not trusted: a damaged file under this name is an error.
            self.get(&d, bytes.len() as u64)?;
            return Ok(d);
        }
        let parent = path.parent().unwrap_or(&self.dir).to_path_buf();
        fs::create_dir_all(&parent).map_err(|e| io("put", &parent, e))?;
        let tmp = parent.join(format!(".{d}.tmp"));
        {
            let mut f = fs::File::create(&tmp).map_err(|e| io("put", &tmp, e))?;
            f.write_all(bytes).map_err(|e| io("put", &tmp, e))?;
            f.sync_all().map_err(|e| io("put", &tmp, e))?;
        }
        fs::rename(&tmp, &path).map_err(|e| io("put", &path, e))?;
        if let Ok(dirf) = fs::File::open(&parent) {
            // A directory sync is best effort where the platform refuses it.
            let _ = dirf.sync_all();
        }
        Ok(d)
    }

    /// Whether a file stands under `d`.
    #[cfg(feature = "surreal")]
    pub(crate) fn holds(&self, d: &Digest32) -> bool {
        self.path(d).exists()
    }

    /// Removes the payload named `d`; one that is not there is not an error.
    #[cfg(feature = "surreal")]
    pub(crate) fn remove(&self, d: &Digest32) -> Result<(), OmError> {
        let path = self.path(d);
        match fs::remove_file(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(io("remove", &path, e)),
            Ok(()) => {
                if let Some(parent) = path.parent() {
                    if let Ok(dirf) = fs::File::open(parent) {
                        let _ = dirf.sync_all();
                    }
                }
                Ok(())
            }
        }
    }

    /// Reads the payload named `d`, refused unless it hashes to `d` and is
    /// `len` bytes.
    pub fn get(&self, d: &Digest32, len: u64) -> Result<Vec<u8>, OmError> {
        let path = self.path(d);
        let bytes = fs::read(&path).map_err(|e| io("get", &path, e))?;
        if bytes.len() as u64 != len {
            return Err(OmError::Refused(format!(
                "om-mind blob get: payload {d} is {} bytes, the atom says {len} (path={})",
                bytes.len(),
                path.display()
            )));
        }
        let got = sha256(&bytes);
        if got != *d {
            return Err(OmError::Refused(format!(
                "om-mind blob get: payload file hashes to {got}, not {d} (path={})",
                path.display()
            )));
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("om-mind-blob-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        p
    }

    #[test]
    fn a_payload_round_trips_and_a_damaged_one_is_refused() {
        let dir = scratch("rt");
        let b = Blobs::open(&dir).unwrap();
        let d = b.put(b"hello mind").unwrap();
        assert_eq!(b.put(b"hello mind").unwrap(), d);
        assert_eq!(b.get(&d, 10).unwrap(), b"hello mind");
        assert!(b.get(&d, 11).is_err());

        fs::write(b.path(&d), b"hellO mind").unwrap();
        let e = b.get(&d, 10).unwrap_err().to_string();
        assert!(e.contains("hashes to"), "{e}");
        assert!(b.put(b"hello mind").is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
