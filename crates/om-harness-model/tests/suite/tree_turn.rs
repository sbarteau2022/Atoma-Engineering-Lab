//! Putting a tree in place of another (packet KIT-3, ONE_MIND.md §8.4.43):
//! the whole of it, or nothing.
//!
//! Provenance: written in this repository (2026-12-24). No source file is
//! carried.

use super::common::*;
use om_harness_model::tree::{Fault, Tree};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

struct Two {
    dir: TempDir,
    root: PathBuf,
    from: PathBuf,
}

/// A tree with a file of each fate and the tree it is to become: `gone/a`
/// and its directory go, `edited` changes, `kind` turns from a file into a
/// directory, `ln` goes, and `new/b` is new. `same` stays.
fn two(name: &str) -> Two {
    let dir = TempDir::new(name);
    let base = fs::canonicalize(dir.path()).unwrap();
    let (root, from) = (base.join("root"), base.join("from"));
    let write = |at: &Path, text: &str| {
        fs::create_dir_all(at.parent().unwrap()).unwrap();
        fs::write(at, text).unwrap();
    };
    for (path, text) in [
        ("gone/a", "a"),
        ("edited", "1"),
        ("kind", "k"),
        ("same", "s"),
    ] {
        write(&root.join(path), text);
    }
    fs::set_permissions(root.join("edited"), fs::Permissions::from_mode(0o750)).unwrap();
    std::os::unix::fs::symlink("same", root.join("ln")).unwrap();
    for (path, text) in [
        ("edited", "2"),
        ("kind/x", "x"),
        ("new/b", "b"),
        ("same", "s"),
    ] {
        write(&from.join(path), text);
    }
    Two { dir, root, from }
}

impl Two {
    fn turn(&self, was: &Tree, to: &Tree) -> Result<(), Fault> {
        let aside = self.root.with_file_name("aside");
        let turned = was.turn_into(to, &self.from, &self.root, &aside);
        assert!(!aside.exists(), "nothing is left aside");
        turned
    }
}

#[test]
fn a_tree_is_turned_into_another() {
    let t = two("turn");
    let (was, to) = (Tree::read(&t.root).unwrap(), Tree::read(&t.from).unwrap());
    t.turn(&was, &to).unwrap();
    let is = Tree::read(&t.root).unwrap();
    assert_eq!(is.digest().unwrap(), to.digest().unwrap());
    drop(t.dir);
}

/// Whatever fails, before the first change or after some of them, the tree is
/// as it was: its digest, its permissions and its times.
#[test]
fn a_tree_that_cannot_be_put_in_place_is_as_it_was() {
    type Harm = fn(&Two);
    let harms: [(&str, Harm); 4] = [
        // The last file to copy is not there, or is another.
        ("new-file-gone", |t| {
            fs::remove_file(t.from.join("new/b")).unwrap()
        }),
        ("new-file-other", |t| {
            fs::write(t.from.join("new/b"), "c").unwrap()
        }),
        // A directory that is to go has something in it no one knew of. The
        // file in it has gone by then.
        ("not-empty", |t| {
            fs::write(t.root.join("gone/z"), "").unwrap()
        }),
        // Something stands where a new directory goes, after all else.
        ("in-the-way", |t| fs::write(t.root.join("new"), "").unwrap()),
    ];
    for (name, harm) in harms {
        let t = two(name);
        let (was, to) = (Tree::read(&t.root).unwrap(), Tree::read(&t.from).unwrap());
        harm(&t);
        let before = Tree::read(&t.root).unwrap();
        let fault = t.turn(&was, &to).unwrap_err().to_string();
        assert!(fault.ends_with("; nothing was changed"), "{name}: {fault}");
        let after = Tree::read(&t.root).unwrap();
        // Permissions and times are in the text of a node, and a directory
        // whose entries came and went has a new time.
        let text = |tree: &Tree| {
            let files = tree.0.iter();
            let files =
                files.filter(|(p, _)| !t.root.join(std::str::from_utf8(p).unwrap()).is_dir());
            format!("{:?}", files.collect::<Vec<_>>())
        };
        assert_eq!(before.digest().unwrap(), after.digest().unwrap(), "{name}");
        assert_eq!(text(&before), text(&after), "{name}");
    }
}

/// What an earlier one that was killed left aside is not removed.
#[test]
fn what_is_aside_already_is_left_alone() {
    let t = two("aside-there");
    let (was, to) = (Tree::read(&t.root).unwrap(), Tree::read(&t.from).unwrap());
    let aside = t.root.with_file_name("aside");
    fs::create_dir_all(aside.join("old")).unwrap();
    fs::write(aside.join("old/0"), "a").unwrap();
    let fault = was.turn_into(&to, &t.from, &t.root, &aside).unwrap_err();
    assert!(fault.to_string().contains("cannot create"), "{fault}");
    assert_eq!(fs::read(aside.join("old/0")).unwrap(), b"a");
    let is = Tree::read(&t.root).unwrap();
    assert_eq!(is.digest().unwrap(), was.digest().unwrap());
}
