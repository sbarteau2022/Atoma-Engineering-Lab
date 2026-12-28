//! The seal's bytes, pinned: the same on every machine, and the same as the
//! builds before wrote.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-seal).

use om_ir::digest::Digest32;
use om_seal::{AuthEntry, Seal, SealBody, SealedCall, SealedRecord, ServedAt};
use sha2::{Digest, Sha256};

/// Every field of a seal, each way it can be written.
#[test]
fn a_seal_is_these_bytes_on_every_machine() {
    let d = |n: u8| Digest32([n; 32]);
    let record = |n: u8, unclosed, times| SealedRecord {
        record: d(n),
        identity: d(n + 1),
        activation: d(n + 2),
        manifest: d(n + 3),
        unclosed,
        edge_head: d(n + 4),
        edge_frames: 0x0102_0304_0506_0708,
        times,
    };
    let call = |turn, request_id, at| SealedCall {
        turn,
        attempt: 0x0a0b_0c0d,
        request_id,
        at,
    };
    let served = |record, core| ServedAt {
        record,
        ticket: 0x1112_1314_1516_1718,
        frame: d(30),
        transcript: 0x2122_2324,
        core,
    };
    let seal = Seal {
        body: SealBody {
            plan: d(1),
            loop_head: d(2),
            loop_entries: 0x3132_3334_3536_3738,
            times: Some(d(3)),
            records: vec![record(10, false, None), record(20, true, Some(d(25)))],
            calls: vec![
                call(1, None, None),
                call(2, Some(0x4142_4344_4546_4748), Some(served(1, None))),
                call(0x5152_5354, Some(7), Some(served(0, Some(d(31))))),
            ],
        },
        auth: vec![AuthEntry {
            alg: 0x0010,
            key_id: [40; 32],
            bytes: vec![1, 2, 3],
        }],
    };
    let bytes = seal.encode();
    assert_eq!(Seal::decode(&bytes).unwrap(), seal);
    assert_eq!(
        (
            bytes.len(),
            Digest32(Sha256::digest(&bytes).into()).to_string(),
            seal.body.digest().to_string()
        ),
        (
            707,
            "1c12b438ca9ef1628774ba8a1fac562c5b60cad4941999b66fb0cdcb02e275c3".to_string(),
            "1695f526a4d6fde48f8c25eea35b1f792066e240a2222dc990109700ee5d122a".to_string()
        )
    );
}
