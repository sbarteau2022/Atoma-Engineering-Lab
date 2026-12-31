//! What a workspace says of a path it cannot read: nothing there, or there
//! and unreadable.
//!
//! Provenance: written in this repository (2026-12-30).

use super::common::*;
use om_harness::agent::workspace::{WorkspaceFault, WorkspacePort};
use om_harness_model::workspace::DirWorkspace;

#[test]
fn a_path_with_nothing_there_is_told_from_one_that_cannot_be_looked_at() {
    let dir = TempDir::new("workspace-faults");
    write(dir.path(), "src/a.rs", "x");
    let mut at = DirWorkspace::open(dir.path()).unwrap();
    for path in ["src/b.rs", "src/a.rs/b", "src/a.rs/b/c", "none/a"] {
        let said = at.read(path.as_bytes(), 8);
        assert_eq!(said, Err(WorkspaceFault::Missing), "{path}");
    }
    // A name longer than any file system takes is not a name of nothing.
    let long = format!("src/{}", "a".repeat(300));
    let said = at.read(long.as_bytes(), 8);
    assert!(
        matches!(said, Err(WorkspaceFault::Unreadable(_))),
        "{said:?}"
    );
}

#[test]
fn a_file_is_read_to_the_limit_and_one_that_may_not_be_is_not_called_missing() {
    use std::os::unix::fs::PermissionsExt;
    let dir = TempDir::new("workspace-limit");
    write(dir.path(), "a", "12345678");
    let mut at = DirWorkspace::open(dir.path()).unwrap();
    assert_eq!(at.read(b"a", 8), Ok(b"12345678".to_vec()));
    assert_eq!(at.read(b"a", 7), Err(WorkspaceFault::TooLarge));
    let shut = std::fs::Permissions::from_mode(0o000);
    std::fs::set_permissions(dir.path().join("a"), shut).unwrap();
    // Root reads it all the same.
    if std::fs::File::open(dir.path().join("a")).is_err() {
        let said = at.read(b"a", 8);
        assert!(
            matches!(said, Err(WorkspaceFault::Unreadable(_))),
            "{said:?}"
        );
    }
}
