//! A target's files: walk, digest, copy, compare, snapshot and restore.
//!
//! Provenance: written in this repository for packet PH-3 (C93 a order
//! isolation, C96 a merge and rollback). The walk skips the loop's own folder
//! `frontier-loop/` and `.git/` at the root; symbolic links are refused, never
//! followed, and so is a name that is not UTF-8. Paths are relative,
//! `/`-separated strings in sorted order. A file is its bytes and whether it is
//! executable. Empty folders are not part of a tree.

use crate::codec::{refuse, Dec, Enc};
use om_ir::OmError;
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

/// The loop's own folder in a target.
pub const LOOP_DIR: &str = "frontier-loop";

fn skipped(name: &str) -> bool {
    name == LOOP_DIR || name == ".git"
}

/// Folders a build or a test run writes. A change under one of them is not a
/// change of the work: it neither voids an order nor stops a merge.
const BUILD_OUTPUT: [&str; 4] = ["target", "node_modules", "__pycache__", ".pytest_cache"];

/// Whether `path` lies in a folder of build output.
pub fn build_output(path: &str) -> bool {
    path.split('/').any(|part| BUILD_OUTPUT.contains(&part))
}

/// One file of a tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct File {
    pub bytes: Vec<u8>,
    pub executable: bool,
}

/// The files of a tree by relative path.
pub type Tree = BTreeMap<String, File>;

/// Every regular file of the tree.
pub fn read_tree(root: &Path) -> Result<Tree, OmError> {
    let mut out = BTreeMap::new();
    walk(root, root, &mut out)?;
    Ok(out)
}

fn walk(root: &Path, dir: &Path, out: &mut Tree) -> Result<(), OmError> {
    let mut names: Vec<_> = fs::read_dir(dir)
        .map_err(|e| refuse("cannot list a folder", format!("{}: {e}", dir.display())))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| refuse("cannot list a folder", e))?;
    names.sort_by_key(|e| e.file_name());
    for ent in names {
        let p = ent.path();
        let rel = p
            .strip_prefix(root)
            .map_err(|e| refuse("a path left the root", e))?;
        let rel = rel
            .to_str()
            .ok_or_else(|| refuse("a name in the tree is not UTF-8", rel.display()))?
            .to_string();
        if dir == root && skipped(&rel) {
            continue;
        }
        let meta = fs::symlink_metadata(&p).map_err(|e| refuse("cannot stat a file", e))?;
        if meta.file_type().is_symlink() {
            return Err(refuse("a symbolic link in the target", rel));
        }
        if meta.is_dir() {
            walk(root, &p, out)?;
        } else if meta.is_file() {
            let bytes =
                fs::read(&p).map_err(|e| refuse("cannot read a file", format!("{rel}: {e}")))?;
            let executable = meta.permissions().mode() & 0o111 != 0;
            out.insert(rel, File { bytes, executable });
        }
    }
    Ok(())
}

/// Paths that differ, or that exist on one side only, in order.
pub fn changed_paths(a: &Tree, b: &Tree) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for (p, x) in a {
        if b.get(p) != Some(x) {
            out.push(p.clone());
        }
    }
    for p in b.keys() {
        if !a.contains_key(p) {
            out.push(p.clone());
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Write `files` under `dest`, which must not exist yet.
pub fn write_tree(dest: &Path, files: &Tree) -> Result<(), OmError> {
    if dest.exists() {
        return Err(refuse("a copy's folder already exists", dest.display()));
    }
    fs::create_dir_all(dest).map_err(|e| refuse("cannot create a copy", e))?;
    for (p, f) in files {
        write_file(dest, p, f)?;
    }
    Ok(())
}

fn write_file(root: &Path, rel: &str, file: &File) -> Result<(), OmError> {
    let full = root.join(rel);
    let fail = |e: std::io::Error| refuse("cannot write a file", format!("{rel}: {e}"));
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).map_err(|e| refuse("cannot create a folder", e))?;
    }
    if full.is_dir() {
        remove_empty_folders(&full).map_err(fail)?;
    }
    fs::write(&full, &file.bytes).map_err(fail)?;
    let mut perms = fs::metadata(&full).map_err(fail)?.permissions();
    let mode = perms.mode();
    // Whoever may read an executable file may run it.
    let want = if file.executable {
        mode | ((mode & 0o444) >> 2)
    } else {
        mode & !0o111
    };
    if want != mode {
        perms.set_mode(want);
        fs::set_permissions(&full, perms).map_err(fail)?;
    }
    Ok(())
}

/// Remove `dir` when it holds nothing but folders; a file anywhere in it is an
/// error.
fn remove_empty_folders(dir: &Path) -> std::io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            remove_empty_folders(&entry.path())?;
        }
    }
    fs::remove_dir(dir)
}

/// Whether `path` is one of `allowed` or lies under one of them.
pub fn path_allowed(path: &str, allowed: &[Vec<u8>]) -> bool {
    allowed.iter().any(|a| {
        let a = String::from_utf8_lossy(a);
        let a = a.trim_end_matches('/');
        path == a || path.starts_with(&format!("{a}/"))
    })
}

/// A scope or allowed path must be relative, specific and outside the loop
/// folder (C88).
pub fn check_scope_path(p: &[u8]) -> Result<(), String> {
    let s = std::str::from_utf8(p).map_err(|_| "a scope path is not UTF-8".to_string())?;
    let t = s.trim_end_matches('/');
    if t.is_empty() || t == "." || t == "*" || t == "**" {
        return Err(format!("scope path `{s}` names everything"));
    }
    if t.starts_with('/') || t.contains('\\') {
        return Err(format!("scope path `{s}` is not relative"));
    }
    if t.split('/').any(|c| c.is_empty() || c == "." || c == "..") {
        return Err(format!("scope path `{s}` has an empty, `.` or `..` part"));
    }
    if skipped(t.split('/').next().unwrap_or("")) {
        return Err(format!("scope path `{s}` is the loop's own folder or .git"));
    }
    Ok(())
}

/// `paths` as they are in `tree`, in bytes [`restore`] reads back: a present
/// file with its bytes (tag 1, or 2 when executable), an absent one as absent
/// (tag 0).
pub fn state(tree: &Tree, paths: &[String]) -> Vec<u8> {
    let mut e = Enc::default();
    e.u32(paths.len() as u32);
    for p in paths {
        e.bytes(p.as_bytes());
        match tree.get(p) {
            Some(f) => {
                e.u8(if f.executable { 2 } else { 1 });
                e.bytes(&f.bytes);
            }
            None => e.u8(0),
        }
    }
    e.0
}

/// The paths of a [`state`], each with its file or `None` for absent.
pub fn read_state(snap: &[u8]) -> Result<Vec<(String, Option<File>)>, OmError> {
    let mut d = Dec::new(snap);
    let n = d.u32()?;
    let mut out = Vec::new();
    for _ in 0..n {
        let p = String::from_utf8(d.bytes()?)
            .map_err(|_| refuse("a snapshot path is not UTF-8", "restore"))?;
        let file = match d.u8()? {
            0 => None,
            t @ (1 | 2) => Some(File {
                bytes: d.bytes()?,
                executable: t == 2,
            }),
            t => return Err(refuse("unknown snapshot tag", format!("tag={t}"))),
        };
        out.push((p, file));
    }
    d.end()?;
    Ok(out)
}

/// Put the paths of a [`state`] back: delete the absent ones first, so that a
/// folder can turn into a file and a file into a folder, then write the rest.
pub fn restore(root: &Path, snap: &[u8]) -> Result<(), OmError> {
    let entries = read_state(snap)?;
    for (p, _) in entries.iter().filter(|(_, f)| f.is_none()) {
        let full = root.join(p);
        if full.is_file() {
            fs::remove_file(&full)
                .map_err(|e| refuse("cannot delete a file", format!("{p}: {e}")))?;
        }
    }
    for (p, file) in &entries {
        if let Some(f) = file {
            write_file(root, p, f)?;
        }
    }
    Ok(())
}
