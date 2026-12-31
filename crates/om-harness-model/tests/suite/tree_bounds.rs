//! What a tree's reading holds to where the file system refuses, what
//! `read_file` takes, and how much of a gate's output is kept.
//!
//! Provenance: written in this repository (2026-12-30).

use super::common::*;
use om_harness_model::gate::{parse_gate, ready, OUTPUT_TAIL_BYTES};
use om_harness_model::tree::{self, Node, Tree};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

fn mode(path: &Path, mode: u32) {
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
}

/// A directory below the root that cannot be listed, or listed and not
/// searched, is named as that and the reading goes on; a file that cannot be
/// read is named too. The root itself in that state is a fault. An account
/// that may read everything reads it all.
#[test]
fn what_cannot_be_read_under_a_tree_is_named_and_the_root_is_a_fault() {
    let dir = TempDir::new("tree-closed");
    let root = dir.path().join("root");
    for d in ["unlisted", "unsearched"] {
        write(&root, &format!("{d}/inside"), "x");
    }
    write(&root, "unread", "secret");
    mode(&root.join("unlisted"), 0o000);
    mode(&root.join("unsearched"), 0o400);
    mode(&root.join("unread"), 0o000);
    // The account that may list every folder.
    let all = fs::read_dir(root.join("unlisted")).is_ok();
    let tree = Tree::read(&root).map_err(String::from);
    for p in ["unlisted", "unsearched"] {
        mode(&root.join(p), 0o755);
    }
    mode(&root.join("unread"), 0o644);
    let tree = tree.unwrap();
    for path in ["unlisted", "unsearched", "unread"] {
        let node = &tree.0[path.as_bytes()];
        assert_eq!(matches!(node, Node::Odd(_)), !all, "{path}: {node:?}");
    }
    for closed in [0o000, 0o400] {
        mode(&root, closed);
        let read = Tree::read(&root);
        mode(&root, 0o755);
        assert_eq!(read.is_err(), !all, "{closed:o}");
    }
}

#[test]
fn a_file_is_read_up_to_the_most_and_no_further() {
    let dir = TempDir::new("tree-most");
    write(dir.path(), "f", "abcd");
    let path = dir.path().join("f");
    assert_eq!(tree::read_file(&path, 4).unwrap(), b"abcd");
    assert!(tree::read_file(&path, 3).is_err());
}

/// The gate keeps the last bytes of what its command wrote, exactly as many
/// as the bound, whether the command wrote less than twice that or more.
#[test]
fn a_gate_keeps_the_end_of_its_output_and_no_more_than_the_bound() {
    let dir = TempDir::new("gate-tail");
    for bytes in [OUTPUT_TAIL_BYTES * 3 / 2, OUTPUT_TAIL_BYTES * 5] {
        let mut gate = parse_gate(b"om-loop gate v1\nprogram awk\nwall-seconds 30\n").unwrap();
        gate.args = vec![format!(
            "BEGIN {{ for (i = 0; i < {bytes}; i++) printf \"x\"; printf \"end\" }}"
        )];
        let run = ready(gate, dir.path(), &|_| None).unwrap().run().unwrap();
        assert_eq!(run.total, bytes as u64 + 3);
        assert_eq!(run.tail.len(), OUTPUT_TAIL_BYTES, "{bytes}");
        assert!(run.tail.ends_with(b"xxend"), "{bytes}");
    }
}

#[test]
fn a_variable_is_named_once_and_a_protected_path_is_plain() {
    let digest = "0".repeat(64);
    for (line, refused) in [
        ("inherit A\ninherit B".to_string(), None),
        ("inherit A\ninherit A".to_string(), Some("named twice")),
        (
            format!("protect a\tb {digest}"),
            Some("not relative inside the workspace"),
        ),
    ] {
        let text = format!("om-loop gate v1\nprogram true\n{line}\nwall-seconds 30\n");
        let said = parse_gate(text.as_bytes()).map(|_| ()).err();
        match refused {
            None => assert_eq!(said, None, "{line}"),
            Some(why) => assert!(
                said.clone().unwrap_or_default().contains(why),
                "{line}: {said:?}"
            ),
        }
    }
}

/// The digest says of each file whether anyone may run it: the value of a
/// tree with one of each is fixed.
#[test]
fn the_digest_holds_which_files_may_be_run() {
    let dir = TempDir::new("tree-digest");
    for (name, bits) in [("plain", 0o644), ("run", 0o755)] {
        write(dir.path(), name, "x");
        mode(&dir.path().join(name), bits);
    }
    let digest = Tree::read(dir.path()).unwrap().digest().unwrap();
    assert_eq!(
        digest.to_string(),
        "140576769cf6222272e5cd265492f4f4d124b8b57210dda754f6839e4aa4fc4d"
    );
}
