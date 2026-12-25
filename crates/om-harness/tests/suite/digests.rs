//! The digest functions, checked against `sha256sum` output.
//!
//! Provenance: written in this repository (first added in commit dfa1b77,
//! 2026-12-13, "om-harness: tests on real processes and real stores").

use crate::common::*;
use om_harness::sha256;

#[test]
fn sha256_agrees_with_sha256sum_on_known_bytes() {
    assert_eq!(sha256(HELLO), hex(HELLO_SHA));
    assert_eq!(sha256(ONETWO), hex(ONETWO_SHA));
    assert_eq!(sha256(THREE), hex(THREE_SHA));
    assert_eq!(sha256(b""), hex(EMPTY_SHA));
}
