//! The forward log's encoding: what is written is what is read, and damage is
//! refused as what it is.
//!
//! Provenance: written in this repository (2026-12-29, planted faults of the
//! om-drive audit).

use om_drive::record::{ForwardLog, ForwardRecord, ForwardRecordClass};
use om_ir::digest::Digest32;
use om_ir::HoleId;
use om_regulator::ir::regulator::Mode;
use sha2::{Digest, Sha256};

/// Every class, every hole, with and without each optional field.
fn records() -> Vec<ForwardRecord> {
    use ForwardRecordClass::*;
    let holes = [
        HoleId::Engine01,
        HoleId::Tokenizer01,
        HoleId::Discover01,
        HoleId::Kernel01,
        HoleId::Accel01,
        HoleId::Calib01,
        HoleId::Harness01,
        HoleId::Regulator01,
        HoleId::Ledger01,
        HoleId::KernelPin01,
    ];
    let classes = [Prefill, Refused, NoChoice, TooManyToAsk, Ask];
    (0..holes.len())
        .map(|i| {
            let odd = i % 2 == 1;
            ForwardRecord {
                plan_id: i as u64 + 1,
                seq_id: 100 - i as u64,
                class: classes[i % classes.len()],
                enumerated: odd,
                option_count: i as u8,
                option_digest: Digest32([i as u8; 32]),
                regulator_answer: odd.then_some(i as u8),
                taken_answer: (!odd).then_some(9),
                hole: Some(holes[i]),
                cause: (i % 3 == 0).then(|| format!("cause {i}")),
            }
        })
        .collect()
}

#[test]
fn every_field_and_every_hole_is_read_back_as_written() {
    for mode in [Mode::Off, Mode::Shadow, Mode::Acting] {
        let log = ForwardLog::from_records(mode, records()).unwrap();
        assert!(!log.is_empty() && ForwardLog::new(mode).is_empty());
        let back = ForwardLog::decode_verified(&log.encode(), log.head()).unwrap();
        assert_eq!((back.mode(), back.records()), (mode, records()));
    }
}

#[test]
fn a_log_cut_anywhere_inside_a_record_is_refused() {
    let one = vec![ForwardRecord {
        cause: None,
        ..records()[1].clone()
    }];
    let log = ForwardLog::from_records(Mode::Shadow, one).unwrap();
    let bytes = log.encode();
    let header = log.encode_header().len();
    let body = bytes.len() - header - 32;
    for cut in header + 1..bytes.len() {
        let e = ForwardLog::decode_verified(&bytes[..cut], log.head())
            .unwrap_err()
            .to_string();
        let want = if cut - header < body {
            "shorter than its fixed fields"
        } else {
            "ended before a record's digest"
        };
        assert!(e.contains(want), "cut={cut}: {e}");
    }
}

/// A record whose own digest holds is still refused when it names another
/// place in the chain: the number and the link are each checked.
#[test]
fn a_record_out_of_its_place_is_refused_by_number_and_by_link() {
    let two = records()[..2].to_vec();
    let log = ForwardLog::from_records(Mode::Shadow, two.clone()).unwrap();
    let bytes = log.encode();
    let first = ForwardLog::from_records(Mode::Shadow, two[..1].to_vec()).unwrap();
    let at = first.encode().len();
    let body = at..bytes.len() - 32;
    // magic (21), version (2), then the number (8) and the link (32).
    for (name, offset) in [("number", 23), ("link", 31)] {
        let mut forged = bytes.clone();
        forged[body.start + offset] ^= 4;
        let digest: [u8; 32] = Sha256::digest(&forged[body.clone()]).into();
        forged[body.end..].copy_from_slice(&digest);
        let e = ForwardLog::decode_verified(&forged, Digest32(digest))
            .unwrap_err()
            .to_string();
        assert!(e.contains("does not continue the log"), "{name}: {e}");
    }
}
