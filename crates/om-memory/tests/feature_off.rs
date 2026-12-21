//! Provenance: written in this repository (packet MEM-1, 2026-12-18). Runs
//! only when the `edge` feature is off, which is the default build.
#![cfg(not(feature = "edge"))]

mod common;

use om_ir::OmError;

#[test]
fn open_without_the_edge_feature_returns_an_error_that_names_it() {
    let dir = common::TempDir::new("feature-off");
    let err = om_memory::open(dir.path()).unwrap_err();
    match &err {
        OmError::Refused(text) => {
            assert!(text.contains("feature `edge`"), "{text}");
            assert!(text.contains("--features edge"), "{text}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn open_without_the_edge_feature_creates_nothing_on_disk() {
    let dir = common::TempDir::new("feature-off-disk");
    assert!(om_memory::open(dir.path()).is_err());
    assert!(!dir.path().exists());
}
