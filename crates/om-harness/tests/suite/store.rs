//! The directory store: content addressed, never overwritten, always re-hashed.
//!
//! Provenance: written in this repository (first added in commit dfa1b77,
//! 2026-12-13, "om-harness: tests on real processes and real stores").

use crate::common::*;
use om_harness::{DeliverableStore, DirStore, GatedStore, ReplayStore};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::cell::Cell;
use std::fs;

#[test]
fn bytes_come_back_under_the_sha256_they_were_stored_by() {
    let dir = TempDir::new("store-roundtrip");
    let mut s = store(dir.path(), "a");
    let digest = s.put(HELLO).unwrap();
    assert_eq!(digest, hex(HELLO_SHA));
    assert_eq!(s.get(&digest).unwrap(), Some(HELLO.to_vec()));
    // One file, named by the 64 hex digits.
    let file = dir.path().join("store-a").join(HELLO_SHA);
    assert_eq!(fs::read(file).unwrap(), HELLO);
}

#[test]
fn empty_output_is_stored_under_the_digest_of_nothing() {
    let dir = TempDir::new("store-empty");
    let mut s = store(dir.path(), "a");
    assert_eq!(s.put(&[]).unwrap(), hex(EMPTY_SHA));
    assert_eq!(s.get(&hex(EMPTY_SHA)).unwrap(), Some(Vec::new()));
}

#[test]
fn an_absent_digest_is_none_not_an_error() {
    let dir = TempDir::new("store-absent");
    let s = store(dir.path(), "a");
    assert_eq!(s.get(&hex(THREE_SHA)).unwrap(), None);
}

#[test]
fn storing_the_same_bytes_again_is_fine_and_changes_nothing() {
    let dir = TempDir::new("store-twice");
    let mut s = store(dir.path(), "a");
    let first = s.put(THREE).unwrap();
    let second = s.put(THREE).unwrap();
    assert_eq!(first, second);
    assert_eq!(fs::read_dir(dir.path().join("store-a")).unwrap().count(), 1);
}

#[test]
fn a_flipped_byte_is_refused_on_read_naming_the_digest() {
    let dir = TempDir::new("store-flip");
    let mut s = store(dir.path(), "a");
    let digest = s.put(HELLO).unwrap();
    let file = dir.path().join("store-a").join(digest.to_string());
    let mut bytes = fs::read(&file).unwrap();
    bytes[0] ^= 0x01;
    fs::write(&file, &bytes).unwrap();
    let found = sha(&bytes);
    let text = refusal(s.get(&digest).unwrap_err());
    assert_eq!(
        text,
        format!(
            "harness.store: the stored bytes do not hash to the digest they are named by \
             (digest={HELLO_SHA}, found={found}, len=6)"
        )
    );
}

#[test]
fn put_never_overwrites_different_bytes_found_under_a_digest() {
    let dir = TempDir::new("store-conflict");
    let mut s = store(dir.path(), "a");
    let digest = s.put(HELLO).unwrap();
    let file = dir.path().join("store-a").join(digest.to_string());
    fs::write(&file, b"someone else").unwrap();
    let text = refusal(s.put(HELLO).unwrap_err());
    assert_eq!(
        text,
        format!(
            "harness.store: the store holds different bytes under this digest; nothing is \
             overwritten (digest={HELLO_SHA}, stored_len=12, new_len=6)"
        )
    );
    assert_eq!(fs::read(&file).unwrap(), b"someone else");
}

#[test]
fn opening_creates_the_directory_and_refuses_a_path_that_is_a_file() {
    let dir = TempDir::new("store-open");
    let nested = dir.path().join("a").join("b");
    let mut s = DirStore::open(&nested).unwrap();
    assert!(nested.is_dir());
    s.put(b"x").unwrap();

    let file = dir.path().join("plain-file");
    fs::write(&file, b"not a directory").unwrap();
    let text = refusal(DirStore::open(&file).unwrap_err());
    assert!(
        text.starts_with("harness.store: cannot create the store directory (dir="),
        "{text}"
    );
}

#[test]
fn a_store_keeps_many_digests_apart() {
    let dir = TempDir::new("store-many");
    let mut s = store(dir.path(), "a");
    let digests: Vec<Digest32> = [HELLO, ONETWO, THREE]
        .iter()
        .map(|b| s.put(b).unwrap())
        .collect();
    assert_eq!(
        digests,
        vec![hex(HELLO_SHA), hex(ONETWO_SHA), hex(THREE_SHA)]
    );
    assert_eq!(s.get(&digests[1]).unwrap(), Some(ONETWO.to_vec()));
}

#[test]
fn a_replay_store_serves_what_is_held_and_writes_nothing() {
    let dir = TempDir::new("store-replay");
    let mut s = store(dir.path(), "a");
    let held = s.put(HELLO).unwrap();
    let mut replay = ReplayStore::over(&s);
    // Bytes the store holds are accepted under their digest, and served.
    assert_eq!(replay.put(HELLO).unwrap(), held);
    assert_eq!(replay.get(&held).unwrap(), Some(HELLO.to_vec()));
    assert_eq!(replay.get(&hex(THREE_SHA)).unwrap(), None);
    // Bytes it does not hold are refused by name, and nothing is written.
    let text = refusal(replay.put(THREE).unwrap_err());
    assert_eq!(
        text,
        format!(
            "harness.coord: replay would store bytes the store does not hold (digest={THREE_SHA}, len=6)"
        )
    );
    assert_eq!(s.get(&hex(THREE_SHA)).unwrap(), None);
    assert_eq!(fs::read_dir(dir.path().join("store-a")).unwrap().count(), 1);
}

#[test]
fn a_gated_store_writes_only_when_its_gate_lets_it() {
    let dir = TempDir::new("store-gated");
    // The gate lets one write through and refuses every one after it.
    let left = Cell::new(1u32);
    let gate = || {
        if left.get() == 0 {
            return Err(OmError::Refused("test: the gate is shut".into()));
        }
        left.set(left.get() - 1);
        Ok(())
    };
    let mut s = GatedStore::new(store(dir.path(), "a"), gate);
    let first = s.put(HELLO).unwrap();
    assert_eq!(first, hex(HELLO_SHA));
    // The refusal is the gate's own, and no byte of the write is stored:
    // not even bytes the store already holds get past a shut gate.
    assert_eq!(refusal(s.put(THREE).unwrap_err()), "test: the gate is shut");
    assert_eq!(refusal(s.put(HELLO).unwrap_err()), "test: the gate is shut");
    assert_eq!(s.get(&hex(THREE_SHA)).unwrap(), None);
    // Reads are not gated, and the store behind the gate is the same one.
    assert_eq!(s.get(&first).unwrap(), Some(HELLO.to_vec()));
    assert_eq!(s.inner().get(&first).unwrap(), Some(HELLO.to_vec()));
    assert_eq!(fs::read_dir(dir.path().join("store-a")).unwrap().count(), 1);
}
