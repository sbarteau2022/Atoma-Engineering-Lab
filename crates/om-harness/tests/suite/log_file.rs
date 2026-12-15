//! The log file: written once, read back only against a head.
//!
//! Provenance: written in this repository (first added in commit dfa1b77,
//! 2026-12-13, "om-harness: tests on real processes and real stores").

use crate::common::*;
use om_harness::{ReceiptLog, LOG_MAGIC, LOG_VERSION, MAX_BODY_BYTES};
use om_ir::harness::{Digest32, Outcome};
use om_ir::OmError;
use std::fs;

fn refusal(e: OmError) -> String {
    match e {
        OmError::Refused(text) => text,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

fn real_log(dir: &TempDir) -> ReceiptLog {
    let mut s = store(dir.path(), "a");
    run_real(&three_packet_plan(), dir.path(), &mut s)
        .log()
        .clone()
}

#[test]
fn a_log_written_to_a_file_reads_back_equal_against_the_head_write_returned() {
    let dir = TempDir::new("log-file");
    let log = real_log(&dir);
    let path = dir.path().join("run.log");
    let head = log.write_new(&path).unwrap();
    assert_eq!(head, log.head());
    assert_eq!(fs::read(&path).unwrap(), log.encode());
    assert_eq!(ReceiptLog::read_verified(&path, head).unwrap(), log);
    // The head the caller must hold is not a property of the file alone.
    let text = refusal(ReceiptLog::read_verified(&path, Digest32([1; 32])).unwrap_err());
    // Three receipts and the three attempt records written before them.
    assert!(text.contains("entries=6"), "{text}");
}

#[test]
fn a_log_file_starts_with_its_kind_tag_and_version_and_an_empty_log_is_only_that() {
    let (bytes, head) = forge_log(Vec::new());
    assert_eq!(head, Digest32::ZERO);
    assert_eq!(&bytes[..14], LOG_MAGIC);
    assert_eq!(&bytes[14..], &LOG_VERSION.to_le_bytes());
    assert_eq!(bytes.len(), 16);
}

#[test]
fn a_log_file_is_never_overwritten() {
    let dir = TempDir::new("log-overwrite");
    let log = real_log(&dir);
    let path = dir.path().join("run.log");
    fs::write(&path, b"earlier").unwrap();
    let text = refusal(log.write_new(&path).unwrap_err());
    assert!(
        text.starts_with("harness.log: cannot create the log file (path="),
        "{text}"
    );
    assert_eq!(fs::read(&path).unwrap(), b"earlier");
}

#[test]
fn a_missing_log_file_is_refused_with_its_path() {
    let dir = TempDir::new("log-missing");
    let path = dir.path().join("absent.log");
    let text = refusal(ReceiptLog::read_verified(&path, Digest32::ZERO).unwrap_err());
    assert!(
        text.starts_with(&format!(
            "harness.log: cannot read the log file (path={}",
            path.display()
        )),
        "{text}"
    );
}

#[test]
fn a_log_with_no_receipt_has_the_zero_head_and_is_refused_against_any_other() {
    let (bytes, head) = forge_log(Vec::new());
    assert_eq!(head, Digest32::ZERO);
    let log = ReceiptLog::decode_verified(&bytes, Digest32::ZERO).unwrap();
    assert!(log.receipts().is_empty());
    assert_eq!(log.head(), Digest32::ZERO);
    let text = refusal(ReceiptLog::decode_verified(&bytes, hex(EMPTY_SHA)).unwrap_err());
    assert_eq!(
        text,
        format!(
            "harness.log: the log's head is not the head the caller holds \
             (entries=0, found_head={}, expected_head={EMPTY_SHA})",
            Digest32::ZERO
        )
    );
}

#[test]
fn a_truncated_header_is_refused_at_the_field_it_ends_inside() {
    let (bytes, head) = forge_log(Vec::new());
    let text = refusal(ReceiptLog::decode_verified(&bytes[..3], head).unwrap_err());
    assert_eq!(
        text,
        "harness.log: input ends inside the header (offset=0, field=kind tag, available=3)"
    );
    let text = refusal(ReceiptLog::decode_verified(&bytes[..15], head).unwrap_err());
    assert_eq!(
        text,
        "harness.log: input ends inside the header (offset=14, field=version, available=15)"
    );
}

#[test]
fn another_kind_and_an_unknown_version_are_refused_at_their_offsets() {
    let (bytes, head) = forge_log(Vec::new());
    let mut other_kind = bytes.clone();
    other_kind[0] = b'X';
    let text = refusal(ReceiptLog::decode_verified(&other_kind, head).unwrap_err());
    assert!(
        text.contains("the input is not a receipt log (offset=0,"),
        "{text}"
    );
    let mut other_version = bytes.clone();
    other_version[14] = 3;
    let text = refusal(ReceiptLog::decode_verified(&other_version, head).unwrap_err());
    assert_eq!(
        text,
        "harness.log: unknown log version (offset=14, version=3, supported=2)"
    );
    // A version 1 log (receipts only) is refused naming version 1.
    other_version[14] = 1;
    let text = refusal(ReceiptLog::decode_verified(&other_version, head).unwrap_err());
    assert_eq!(
        text,
        "harness.log: unknown log version (offset=14, version=1, supported=2)"
    );
}

#[test]
fn a_frame_longer_than_the_limit_is_refused_before_anything_is_allocated_for_it() {
    let (mut bytes, head) = forge_log(Vec::new());
    bytes.extend_from_slice(&u32::MAX.to_le_bytes());
    let text = refusal(ReceiptLog::decode_verified(&bytes, head).unwrap_err());
    assert_eq!(
        text,
        format!(
            "harness.log: a receipt body is longer than the limit \
             (offset=16, entry=0, len=4294967295, max={MAX_BODY_BYTES})"
        )
    );
}

#[test]
fn truncating_inside_a_frame_is_refused_at_the_field_it_ends_inside() {
    let dir = TempDir::new("log-cut");
    let log = real_log(&dir);
    let bytes = log.encode();
    // The chain is attempt 0, receipt 0, attempt 1, receipt 1, ...: receipt 1
    // is entry 3.
    let second = &frames(&bytes)[3];
    // Cut in the middle of receipt 1's body.
    let cut = second.body_at + 10;
    let text = refusal(ReceiptLog::decode_verified(&bytes[..cut], log.head()).unwrap_err());
    assert_eq!(
        text,
        format!(
            "harness.log: input ends inside a frame (offset={}, entry=3, field=body, \
             needed={}, available=10)",
            second.body_at, second.body_len
        )
    );
    // Cut inside the length of receipt 1.
    let text =
        refusal(ReceiptLog::decode_verified(&bytes[..second.start + 2], log.head()).unwrap_err());
    assert!(
        text.contains(&format!(
            "offset={}, entry=3, field=body length",
            second.start
        )),
        "{text}"
    );
    // Bytes after the last frame are a frame that is not whole.
    let mut longer = bytes.clone();
    longer.extend_from_slice(&[0, 0, 0]);
    let text = refusal(ReceiptLog::decode_verified(&longer, log.head()).unwrap_err());
    assert!(
        text.contains(&format!(
            "offset={}, entry=6, field=body length",
            bytes.len()
        )),
        "{text}"
    );
}

#[test]
fn a_digest_that_matches_its_body_but_a_body_that_is_malformed_is_refused_with_the_offset() {
    let dir = TempDir::new("log-malformed-body");
    let log = real_log(&dir);
    let mut body = log.receipts()[0].body().encode();
    body[60] = 0; // the outcome tag
    let digest = sha(&body);
    let mut bytes = b"om-harness-log".to_vec();
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&body);
    bytes.extend_from_slice(&digest.0);
    let text = refusal(ReceiptLog::decode_verified(&bytes, digest).unwrap_err());
    assert_eq!(
        text,
        "harness.log: a receipt body is malformed (entry=0, cause=\"harness.decode: \
         unknown outcome tag (offset=80, tag=0x00)\")"
    );
}

#[test]
fn a_receipt_that_does_not_link_to_the_one_before_it_is_refused_even_with_right_digests() {
    let dir = TempDir::new("log-link");
    let log = real_log(&dir);
    // A second entry with the right sequence number and a correct digest, but
    // a `prev` that is not the first entry's digest. Both are real receipt
    // bodies of the run, renumbered to stand at positions 0 and 1.
    let mut first = log.receipts()[0].body().clone();
    first.seq = 0;
    first.prev = Digest32::ZERO;
    let mut second = log.receipts()[1].body().clone();
    second.seq = 1;
    second.prev = Digest32([0xee; 32]);
    let mut bytes = b"om-harness-log".to_vec();
    bytes.extend_from_slice(&2u16.to_le_bytes());
    for body in [&first, &second] {
        let encoded = body.encode();
        bytes.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&encoded);
        bytes.extend_from_slice(&sha(&encoded).0);
    }
    let head = sha(&second.encode());
    let text = refusal(ReceiptLog::decode_verified(&bytes, head).unwrap_err());
    assert_eq!(
        text,
        format!(
            "harness.log: an entry does not link to the one before it \
             (entry=1, prev={}, expected_prev={})",
            Digest32([0xee; 32]),
            sha(&first.encode())
        )
    );
}

#[test]
fn a_receipt_log_from_a_real_run_has_only_the_outcomes_the_run_had() {
    let dir = TempDir::new("log-outcomes");
    let log = real_log(&dir);
    let outcomes: Vec<Outcome> = log.receipts().iter().map(|r| r.body().outcome).collect();
    assert_eq!(outcomes, vec![Outcome::Pass; 3]);
}
