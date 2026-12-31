//! The results of a run's checks, for the checks after them (RECALL-CHECK,
//! packet KIT-3, ONE_MIND.md §8.4.43).
//!
//! A check runs in a clean copy whose every byte the harness knows. When the
//! same script is asked for on the same copy again, what it would do is what
//! it did, so [`Results`] answers with the run there was, by name, and the
//! check does not run. [`Named`] is what must be the same: the tree the copy
//! starts from with every permission bit, the texts of a kit tool's call, and
//! the scripts that ran in the copy up to and with this one.
//!
//! What a check expects and what is in scope are not in the name. They are
//! held to the recorded output and the recorded changes again
//! (`work_run.rs`), so a result can be used by a plan that expects something
//! else, and fail there.
//!
//! What a script reads outside its copy is not compared: the system's
//! programs, the network, the clock, the times of the files, and the paths of
//! `--shell-write`. A `change` script may have altered the last, so
//! `work_run.rs` forgets every result when one starts on a run that has them.
//!
//! Provenance: written in this repository (2026-12-24). No source file is
//! carried.

use crate::tree::{Node, Tree};
use om_harness::sha256;
use om_ir::digest::Digest32;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Hashed first in the name of a result.
const SCHEME: &str = "om-loop check result v1";

/// Names the scripts run one after another in one copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Named(Digest32);

impl Named {
    /// No script yet, in a copy of `tree`, with a kit tool's texts.
    pub fn new(tree: &Tree, args: &[(String, String)]) -> Result<Named, String> {
        let mut h = SCHEME.as_bytes().to_vec();
        h.extend_from_slice(&tree.digest()?.0);
        // The tree's digest holds a file's execute bit alone.
        for node in tree.0.values() {
            if let Node::Dir { mode, .. } | Node::File { mode, .. } = node {
                h.extend_from_slice(&mode.to_le_bytes());
            }
        }
        let mut h = sha256(&h).0.to_vec();
        for text in args.iter().flat_map(|(name, text)| [name, text]) {
            h.extend_from_slice(&sha256(text.as_bytes()).0);
        }
        Ok(Named(sha256(&h)))
    }

    /// With `script` run next.
    pub fn then(self, script: &str) -> Named {
        let mut h = self.0 .0.to_vec();
        h.extend_from_slice(script.as_bytes());
        Named(sha256(&h))
    }
}

/// A check that ran alone and ended by itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ran {
    pub exit: i32,
    /// What it changed or removed of what was in its copy, in scope or not.
    /// Looked at only when `exit` is 0; empty otherwise.
    pub changed: Vec<Vec<u8>>,
    /// The digest of its output.
    pub output: Digest32,
    /// Which check of which plan it was.
    pub name: String,
    /// The file under `OUT/plan` that holds its output; none for no output.
    pub file: Option<String>,
}

impl Ran {
    /// Its output, read again from under `plans`.
    pub fn output(&self, plans: &Path) -> Result<Vec<u8>, String> {
        let Some(file) = &self.file else {
            return Ok(Vec::new());
        };
        let path = plans.join(file);
        let bytes = crate::tree::read_record(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        match sha256(&bytes) == self.output {
            true => Ok(bytes),
            false => Err(format!("{} is not the output it was", path.display())),
        }
    }
}

/// Every such check of a run, by its name. It ends with the run.
#[derive(Debug, Default)]
pub struct Results(BTreeMap<Named, Ran>);

impl Results {
    pub fn get(&self, name: Named) -> Option<&Ran> {
        self.0.get(&name)
    }

    pub fn put(&mut self, name: Named, ran: Ran) {
        self.0.insert(name, ran);
    }

    pub fn forget(&mut self) {
        self.0.clear();
    }
}

/// How many checks of the run at `out` ran, and how many were answered with
/// the result of one that did, as the events of its calls say.
pub fn checks_of(out: &Path) -> (usize, usize) {
    let (mut ran, mut again) = (0, 0);
    let calls = fs::read_dir(out.join("plan")).into_iter().flatten();
    for call in calls.flatten() {
        let events =
            crate::tree::read_record_text(&call.path().join("events.txt")).unwrap_or_default();
        for line in events.lines().filter(|l| !l.starts_with("start ")) {
            let check = line.split(NOT_RUN).next().unwrap_or(line);
            match (check.contains("] check"), check.len() < line.len()) {
                (true, true) => again += 1,
                (true, false) => ran += 1,
                _ => {}
            }
        }
    }
    (ran, again)
}

/// What stands before the name of the run a result is from.
pub const NOT_RUN: &str = "not run: the result of ";

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::SystemTime;

    fn tree(bytes: &[u8], mode: u32) -> Tree {
        let mtime = SystemTime::UNIX_EPOCH;
        let file = Node::File {
            mode,
            mtime,
            len: bytes.len() as u64,
            sha256: sha256(bytes),
        };
        let dir = Node::Dir { mode: 0o755, mtime };
        Tree([(b"a".to_vec(), dir), (b"a/b".to_vec(), file)].into())
    }

    /// RC2, for what a name is made of: each part alone gives another.
    #[test]
    fn a_name_is_the_tree_the_texts_and_the_scripts_in_order() {
        let text = |v: &str| vec![("who".to_string(), v.to_string())];
        let name = |t: &Tree, args: &[(String, String)], scripts: &[&str]| {
            let none = Named::new(t, args).unwrap();
            scripts.iter().fold(none, |n, s| n.then(s))
        };
        let same = tree(b"x", 0o644);
        let mut odd = same.clone();
        odd.0.insert(b"c".to_vec(), Node::Link(b"a".to_vec()));
        let mut moved = same.clone();
        let Some(Node::File { mtime, .. }) = moved.0.get_mut(&b"a/b"[..]) else {
            panic!("a/b is a file")
        };
        *mtime = SystemTime::now();
        let base = name(&same, &text("x"), &["one", "two"]);
        assert_eq!(base, name(&moved, &text("x"), &["one", "two"]));
        let others = [
            name(&tree(b"y", 0o644), &text("x"), &["one", "two"]),
            name(&tree(b"x", 0o600), &text("x"), &["one", "two"]),
            name(&odd, &text("x"), &["one", "two"]),
            name(&same, &text("y"), &["one", "two"]),
            name(&same, &[], &["one", "two"]),
            name(&same, &text("x"), &["two", "one"]),
            name(&same, &text("x"), &["one"]),
            name(&same, &text("x"), &["onetwo"]),
            name(&same, &text("x"), &["one", "two", "two"]),
        ];
        for (i, n) in others.iter().enumerate() {
            assert_ne!(*n, base, "{i}");
            assert!(!others[..i].contains(n), "{i}");
        }
    }
}
