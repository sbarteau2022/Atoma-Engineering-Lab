//! A target's files: walk, digest, copy, compare, snapshot and restore.
//!
//! Provenance: written in this repository for packet PH-3 (C93 a order
//! isolation, C96 a merge and rollback). The walk skips the loop's own folder
//! `frontier-loop/` and `.git/` at the root; symbolic links are refused, never
//! followed. Paths are relative, `/`-separated strings in sorted order (a name
//! that is not UTF-8 is converted lossily), so a tree's digest does not depend
//! on the directory it sits in.

use crate::codec::{refuse, sha, Dec, Enc};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// The loop's own folder in a target.
pub const LOOP_DIR: &str = "frontier-loop";

fn skipped(name: &str) -> bool {
    name == LOOP_DIR || name == ".git"
}

/// Every regular file of the tree, by relative path, with its bytes.
pub fn read_tree(root: &Path) -> Result<BTreeMap<String, Vec<u8>>, OmError> {
    let mut out = BTreeMap::new();
    walk(root, root, &mut out)?;
    Ok(out)
}

fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<String, Vec<u8>>) -> Result<(), OmError> {
    let mut names: Vec<_> = fs::read_dir(dir)
        .map_err(|e| refuse("cannot list a folder", format!("{}: {e}", dir.display())))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| refuse("cannot list a folder", e))?;
    names.sort_by_key(|e| e.file_name());
    for ent in names {
        let p = ent.path();
        let rel = p
            .strip_prefix(root)
            .map_err(|e| refuse("a path left the root", e))?
            .to_string_lossy()
            .replace('\\', "/");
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
            let b =
                fs::read(&p).map_err(|e| refuse("cannot read a file", format!("{rel}: {e}")))?;
            out.insert(rel, b);
        }
    }
    Ok(())
}

/// The digest of a tree: SHA-256 over (path, SHA-256 of bytes) in order.
pub fn tree_digest(files: &BTreeMap<String, Vec<u8>>) -> Digest32 {
    let mut e = Enc::default();
    for (p, b) in files {
        e.bytes(p.as_bytes());
        e.digest(&sha(b));
    }
    sha(&e.0)
}

/// Paths whose bytes differ, or that exist on one side only, in order.
pub fn changed_paths(a: &BTreeMap<String, Vec<u8>>, b: &BTreeMap<String, Vec<u8>>) -> Vec<String> {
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
pub fn write_tree(dest: &Path, files: &BTreeMap<String, Vec<u8>>) -> Result<(), OmError> {
    if dest.exists() {
        return Err(refuse("a copy's folder already exists", dest.display()));
    }
    fs::create_dir_all(dest).map_err(|e| refuse("cannot create a copy", e))?;
    for (p, b) in files {
        write_file(dest, p, b)?;
    }
    Ok(())
}

fn write_file(root: &Path, rel: &str, b: &[u8]) -> Result<(), OmError> {
    let full = root.join(rel);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).map_err(|e| refuse("cannot create a folder", e))?;
    }
    fs::write(&full, b).map_err(|e| refuse("cannot write a file", format!("{rel}: {e}")))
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

/// The bytes needed to put `paths` of a tree back as they are now: present
/// files with their bytes, absent ones as absent.
pub fn snapshot(root: &Path, paths: &[String]) -> Result<Vec<u8>, OmError> {
    let mut e = Enc::default();
    e.u32(paths.len() as u32);
    for p in paths {
        e.bytes(p.as_bytes());
        let full = root.join(p);
        if full.is_file() {
            e.u8(1);
            e.bytes(&fs::read(&full).map_err(|er| refuse("cannot read a file", er))?);
        } else {
            e.u8(0);
        }
    }
    Ok(e.0)
}

/// Put the paths of `snap` back: write present files, delete absent ones.
pub fn restore(root: &Path, snap: &[u8]) -> Result<(), OmError> {
    let mut d = Dec::new(snap);
    let n = d.u32()?;
    for _ in 0..n {
        let p = String::from_utf8(d.bytes()?)
            .map_err(|_| refuse("a snapshot path is not UTF-8", "restore"))?;
        match d.u8()? {
            1 => {
                let b = d.bytes()?;
                write_file(root, &p, &b)?;
            }
            0 => {
                let full = root.join(&p);
                if full.exists() {
                    fs::remove_file(&full).map_err(|e| refuse("cannot delete a file", e))?;
                }
            }
            t => return Err(refuse("unknown snapshot tag", format!("tag={t}"))),
        }
    }
    d.end()
}

/// Copy `paths` from `src` into `dest` (delete where `src` has none).
pub fn apply_paths(src: &Path, dest: &Path, paths: &[String]) -> Result<(), OmError> {
    for p in paths {
        let from = src.join(p);
        if from.is_file() {
            let b = fs::read(&from).map_err(|e| refuse("cannot read a file", e))?;
            write_file(dest, p, &b)?;
        } else {
            let to = dest.join(p);
            if to.exists() {
                fs::remove_file(&to).map_err(|e| refuse("cannot delete a file", e))?;
            }
        }
    }
    Ok(())
}
