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
    let long = format!("src/{}", "a".repeat(5000));
    let said = at.read(long.as_bytes(), 8);
    assert!(
        matches!(said, Err(WorkspaceFault::Unreadable(_))),
        "{said:?}"
    );
}
