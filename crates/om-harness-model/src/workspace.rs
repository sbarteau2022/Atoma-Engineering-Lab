//! The workspace `om-loop --workspace DIR` opens (packet CTX-2): the files
//! under one directory, read by relative path. The directory's own path is
//! never put in the plan or the record; the plan names the workspace and
//! the commit it is declared to be at.
//!
//! The loop has already refused an absolute path, a `..` component and a
//! path that is not canonical before this port is asked. Here a path is
//! resolved through the file system: one that resolves outside the root
//! (through a symbolic link) is [`WorkspaceFault::Escapes`]; one that
//! resolves to anything but a regular file is
//! [`WorkspaceFault::NotAFile`]; a missing one (a dangling link included)
//! is [`WorkspaceFault::Missing`]; one longer than the limit is
//! [`WorkspaceFault::TooLarge`]. The declared commit is not checked against
//! the directory: nothing here can prove which commit its files are at.
//!
//! Provenance: written in this repository (packet CTX-2, 2026-12-19). No
//! code from other repositories.

use om_harness::{WorkspaceFault, WorkspacePort};
use std::fs;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};

/// The files under one directory.
pub struct DirWorkspace {
    root: PathBuf,
}

impl DirWorkspace {
    /// Opens `dir`, which must be a directory. Its canonical path is kept
    /// to test every read against.
    pub fn open(dir: &Path) -> Result<DirWorkspace, String> {
        let root = fs::canonicalize(dir)
            .map_err(|e| format!("cannot open the workspace {}: {e}", dir.display()))?;
        if !root.is_dir() {
            return Err(format!(
                "the workspace {} is not a directory",
                dir.display()
            ));
        }
        Ok(DirWorkspace { root })
    }
}

impl WorkspacePort for DirWorkspace {
    fn read(&mut self, path: &[u8], limit: u64) -> Result<Vec<u8>, WorkspaceFault> {
        let Ok(text) = std::str::from_utf8(path) else {
            return Err(WorkspaceFault::Unreadable(
                "the path is not UTF-8".to_string(),
            ));
        };
        if Path::new(text).is_absolute() {
            // The loop refuses these first; a direct caller gets the same.
            return Err(WorkspaceFault::Escapes);
        }
        let resolved = match fs::canonicalize(self.root.join(text)) {
            Ok(p) => p,
            Err(e) if e.kind() == ErrorKind::NotFound => return Err(WorkspaceFault::Missing),
            Err(e) => return Err(WorkspaceFault::Unreadable(e.to_string())),
        };
        if !resolved.starts_with(&self.root) {
            return Err(WorkspaceFault::Escapes);
        }
        let meta =
            fs::metadata(&resolved).map_err(|e| WorkspaceFault::Unreadable(e.to_string()))?;
        if !meta.is_file() {
            return Err(WorkspaceFault::NotAFile);
        }
        if meta.len() > limit {
            return Err(WorkspaceFault::TooLarge);
        }
        let file =
            fs::File::open(&resolved).map_err(|e| WorkspaceFault::Unreadable(e.to_string()))?;
        let mut bytes = Vec::new();
        file.take(limit.saturating_add(1))
            .read_to_end(&mut bytes)
            .map_err(|e| WorkspaceFault::Unreadable(e.to_string()))?;
        if bytes.len() as u64 > limit {
            return Err(WorkspaceFault::TooLarge);
        }
        Ok(bytes)
    }
}
