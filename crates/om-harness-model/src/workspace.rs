//! The workspace `om-loop --workspace DIR` opens (packet CTX-2): the files
//! under one directory, read by relative path. The directory's own path is
//! never put in the plan or the record; the plan names the workspace and
//! the commit it is declared to be at.
//!
//! The loop has already refused an absolute path, a `..` component, a path
//! that is not canonical and an excluded path before this port is asked; a
//! direct caller is refused the same way here (an absolute path or a `..`
//! is [`WorkspaceFault::Escapes`], a path that is not canonical is
//! [`WorkspaceFault::Unreadable`]), so no `..` is ever walked.
//!
//! # Check, then use (packet CTX-3)
//!
//! A path is never resolved through a symbolic link. The rule is the
//! simplest one that closes the check-then-use gap without a new
//! dependency:
//!
//! 1. Walk the path from the root one component at a time with
//!    `symlink_metadata` (lstat). A component that is a symbolic link is
//!    [`WorkspaceFault::SymlinkComponent`], whatever it points at: a link
//!    to a file inside the root is refused too. A missing component (or a
//!    non-directory where a directory is needed) is
//!    [`WorkspaceFault::Missing`]; a last component that is not a regular
//!    file is [`WorkspaceFault::NotAFile`]; one longer than the limit is
//!    [`WorkspaceFault::TooLarge`].
//! 2. Open the file, then `fstat` the open handle and take its device and
//!    inode.
//! 3. Walk the components again with lstat. A symbolic link now is
//!    [`WorkspaceFault::SymlinkComponent`]. The handle's device and inode
//!    must equal the last component's in both walks, and the handle must be
//!    a regular file; otherwise something was swapped between the check and
//!    the open, and the read is [`WorkspaceFault::SymlinkComponent`] when
//!    the second walk saw a link and [`WorkspaceFault::Unreadable`] naming
//!    the swap when it did not.
//!
//! The bytes are read from the handle that passed, never from the path
//! again. What this does not cover: the root's own path, which was
//! resolved once at [`DirWorkspace::open`]; and a hard link inside the
//! root to a file outside it, which is the same file by device and inode
//! and is read (a hard link is not a symbolic link and cannot be told from
//! the file's own name). The open is `om_harness::open_to_read`, so a pipe
//! put at the name after the first walk is not waited at.
//!
//! The declared commit is not checked against the directory: nothing here
//! can prove which commit its files are at.
//!
//! Provenance: written in this repository (packets CTX-2 and CTX-3,
//! 2026-12-19). No code from other repositories.

use om_harness::agent::workspace::listable;
use om_harness::ir::harness_loop::{check_workspace_path, Exclusion, PathFault};
use om_harness::{ListFault, Listing, WorkspaceFault, WorkspacePort};
use std::fs::{self, Metadata};
use std::io::{ErrorKind, Read};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

/// The files under one directory.
pub struct DirWorkspace {
    root: PathBuf,
}

/// The device and inode of a file system object.
fn identity(meta: &Metadata) -> (u64, u64) {
    (meta.dev(), meta.ino())
}

impl DirWorkspace {
    /// Opens `dir`, which must be a directory. Its canonical path is kept,
    /// and every read walks down from it.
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

    /// The root this workspace reads under (its canonical path).
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Step 1 and step 3: lstat each component of `text` under the root.
    /// Returns the last component's metadata.
    fn walk(&self, text: &str) -> Result<Metadata, WorkspaceFault> {
        let mut at = self.root.clone();
        let parts: Vec<&str> = text.split('/').collect();
        let mut last = None;
        for (i, part) in parts.iter().enumerate() {
            at.push(part);
            let meta = match fs::symlink_metadata(&at) {
                Ok(m) => m,
                Err(e) if e.kind() == ErrorKind::NotFound => return Err(WorkspaceFault::Missing),
                Err(e) if e.kind() == ErrorKind::NotADirectory => {
                    return Err(WorkspaceFault::Missing)
                }
                Err(e) => return Err(WorkspaceFault::Unreadable(e.to_string())),
            };
            if meta.file_type().is_symlink() {
                return Err(WorkspaceFault::SymlinkComponent);
            }
            if i + 1 < parts.len() && !meta.is_dir() {
                return Err(WorkspaceFault::Missing);
            }
            last = Some(meta);
        }
        last.ok_or(WorkspaceFault::Missing)
    }

    /// The read, with `between` run after the first walk and before the
    /// open, and `opened` run after the open and before the second walk:
    /// the seams the check-then-use tests swap a component in.
    pub(crate) fn read_with(
        &mut self,
        path: &[u8],
        limit: u64,
        between: &mut dyn FnMut(),
        opened: &mut dyn FnMut(),
    ) -> Result<Vec<u8>, WorkspaceFault> {
        let Ok(text) = std::str::from_utf8(path) else {
            return Err(WorkspaceFault::Unreadable(
                "the path is not UTF-8".to_string(),
            ));
        };
        // The loop refuses these first; a direct caller gets the same, so
        // no `..` is ever walked.
        match check_workspace_path(path) {
            Ok(()) => {}
            Err(PathFault::Absolute | PathFault::DotDot) => return Err(WorkspaceFault::Escapes),
            Err(
                PathFault::NotCanonical
                | PathFault::Escapes
                | PathFault::NotAFile
                | PathFault::Missing
                | PathFault::TooLarge
                | PathFault::Unreadable
                | PathFault::NotText { .. }
                | PathFault::LineRange { .. }
                | PathFault::Excluded
                | PathFault::SymlinkComponent
                | PathFault::OutOfSlice,
            ) => {
                return Err(WorkspaceFault::Unreadable(
                    "the path is not canonical".to_string(),
                ))
            }
        }
        let checked = self.walk(text)?;
        if !checked.is_file() {
            return Err(WorkspaceFault::NotAFile);
        }
        if checked.len() > limit {
            return Err(WorkspaceFault::TooLarge);
        }
        between();
        let file = match om_harness::open_to_read(&self.root.join(text), u64::MAX) {
            Ok(f) => f,
            Err(e) if e.kind() == ErrorKind::NotFound => return Err(WorkspaceFault::Missing),
            Err(e) => {
                // The walk says what stands there now, a link by its own name.
                self.walk(text)?;
                return Err(WorkspaceFault::Unreadable(e.to_string()));
            }
        };
        let held = file
            .metadata()
            .map_err(|e| WorkspaceFault::Unreadable(e.to_string()))?;
        opened();
        let again = self.walk(text)?;
        if !held.is_file()
            || identity(&held) != identity(&checked)
            || identity(&held) != identity(&again)
        {
            return Err(WorkspaceFault::Unreadable(
                "the file was swapped between the check and the open".to_string(),
            ));
        }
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

impl WorkspacePort for DirWorkspace {
    fn read(&mut self, path: &[u8], limit: u64) -> Result<Vec<u8>, WorkspaceFault> {
        self.read_with(path, limit, &mut || {}, &mut || {})
    }

    fn list(&mut self, exclusions: &[Exclusion]) -> Listing {
        let mut out = Vec::new();
        list_under(&self.root, &[], exclusions, &mut out)?;
        out.sort();
        Ok(out)
    }
}

/// Every regular file under `dir` (whose path relative to the root is
/// `rel`, empty for the root) into `out`, unsorted; excluded paths are
/// left out and excluded directories are not entered (packet CTX-3).
fn list_under(
    dir: &Path,
    rel: &[u8],
    exclusions: &[Exclusion],
    out: &mut Vec<Vec<u8>>,
) -> Result<(), ListFault> {
    let fault = |path: &[u8], fault: WorkspaceFault| ListFault {
        path: path.to_vec(),
        fault,
    };
    let entries =
        fs::read_dir(dir).map_err(|e| fault(rel, WorkspaceFault::Unreadable(e.to_string())))?;
    for entry in entries {
        let entry = entry.map_err(|e| fault(rel, WorkspaceFault::Unreadable(e.to_string())))?;
        let name = entry.file_name();
        let mut path = rel.to_vec();
        if !path.is_empty() {
            path.push(b'/');
        }
        path.extend_from_slice(name.as_bytes());
        if exclusions.iter().any(|e| e.matches(&path)) {
            continue;
        }
        if !listable(&path) {
            return Err(fault(
                &path,
                WorkspaceFault::Unreadable(
                    "the path is not canonical or holds a control byte".to_string(),
                ),
            ));
        }
        let meta = fs::symlink_metadata(entry.path())
            .map_err(|e| fault(&path, WorkspaceFault::Unreadable(e.to_string())))?;
        let kind = meta.file_type();
        if kind.is_symlink() {
            return Err(fault(&path, WorkspaceFault::SymlinkComponent));
        } else if kind.is_dir() {
            list_under(&entry.path(), &path, exclusions, out)?;
        } else if kind.is_file() {
            out.push(path);
        } else {
            return Err(fault(&path, WorkspaceFault::NotAFile));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    fn temp(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("om-dirworkspace-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// H-SL-7 (the race half): a directory swapped for a link after the
    /// check and before the open is refused, though the link's target is a
    /// file of the same name and the same bytes inside the root.
    #[test]
    fn a_component_swapped_for_a_link_between_the_check_and_the_open_is_refused() {
        let dir = temp("race");
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::create_dir_all(dir.join("other")).unwrap();
        fs::write(dir.join("src/a.rs"), b"one\n").unwrap();
        fs::write(dir.join("other/a.rs"), b"one\n").unwrap();
        let mut ws = DirWorkspace::open(&dir).unwrap();
        assert_eq!(ws.read(b"src/a.rs", 1 << 20), Ok(b"one\n".to_vec()));
        let root = ws.root().to_path_buf();
        let mut swap = || {
            fs::rename(root.join("src"), root.join("src-old")).unwrap();
            symlink(root.join("other"), root.join("src")).unwrap();
        };
        assert_eq!(
            ws.read_with(b"src/a.rs", 1 << 20, &mut swap, &mut || {}),
            Err(WorkspaceFault::SymlinkComponent)
        );
        // A file replaced (not linked) between the check and the open is
        // refused by its identity.
        fs::remove_file(dir.join("src")).unwrap();
        fs::rename(dir.join("src-old"), dir.join("src")).unwrap();
        let root = ws.root().to_path_buf();
        let mut replace = || {
            // Written beside it first, so the new file cannot reuse the
            // old one's inode.
            fs::write(root.join("src/b.rs"), b"two\n").unwrap();
            fs::rename(root.join("src/b.rs"), root.join("src/a.rs")).unwrap();
        };
        assert_eq!(
            ws.read_with(b"src/a.rs", 1 << 20, &mut replace, &mut || {}),
            Err(WorkspaceFault::Unreadable(
                "the file was swapped between the check and the open".to_string()
            ))
        );
        // Nothing swapped: the new file reads.
        assert_eq!(ws.read(b"src/a.rs", 1 << 20), Ok(b"two\n".to_vec()));
        fs::remove_dir_all(&dir).unwrap();
    }

    /// The second walk, after the open: a file replaced at its path once
    /// the handle is open is refused by the second identity check, though
    /// the handle holds the file the first walk checked. Without it the
    /// read would return bytes the path no longer names. Added for packet
    /// HAR-NOTICE after the nightly review's mutant E131 (dropping the
    /// second check) survived.
    #[test]
    fn a_file_replaced_after_the_open_is_refused_by_the_second_walk() {
        let dir = temp("race-after-open");
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("src/a.rs"), b"one\n").unwrap();
        let mut ws = DirWorkspace::open(&dir).unwrap();
        let root = ws.root().to_path_buf();
        let mut replace = || {
            fs::write(root.join("src/b.rs"), b"two\n").unwrap();
            fs::rename(root.join("src/b.rs"), root.join("src/a.rs")).unwrap();
        };
        assert_eq!(
            ws.read_with(b"src/a.rs", 1 << 20, &mut || {}, &mut replace),
            Err(WorkspaceFault::Unreadable(
                "the file was swapped between the check and the open".to_string()
            ))
        );
        // A component swapped for a link after the open: the second walk
        // sees the link.
        fs::create_dir_all(dir.join("other")).unwrap();
        fs::write(dir.join("other/a.rs"), b"two\n").unwrap();
        let mut link = || {
            fs::rename(root.join("src"), root.join("src-old")).unwrap();
            symlink(root.join("other"), root.join("src")).unwrap();
        };
        assert_eq!(
            ws.read_with(b"src/a.rs", 1 << 20, &mut || {}, &mut link),
            Err(WorkspaceFault::SymlinkComponent)
        );
        fs::remove_dir_all(&dir).unwrap();
    }
}
