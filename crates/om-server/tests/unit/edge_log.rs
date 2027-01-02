//! Provenance: written here, moved from src/edge_log.rs. These tests need private frame and file state.

use super::*;

struct Tmp(std::path::PathBuf);
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn tmp(name: &str) -> Tmp {
    let p = std::env::temp_dir().join(format!("om-edge-log-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    Tmp(p)
}

fn id() -> RecordId {
    RecordId::from_nonce(&[7; 32], Digest32([1; 32]), Digest32([2; 32]))
}

fn decided(seq: u64) -> Gated {
    let digest = Digest32([seq as u8 + 1; 32]);
    Gated::Decided { seq, digest }
}

fn asked(decision: u64, body: &[u8]) -> Asked {
    Asked {
        body: body_digest(body),
        gated: decided(decision),
    }
}

/// The bytes of a log of these frames, chained and digested as a forger
/// with the format in hand would.
fn forged(all: &[Gated]) -> Vec<u8> {
    let mut out = EDGE_MAGIC.to_vec();
    out.extend(EDGE_VERSION.to_le_bytes());
    out.extend(id().record.0);
    let mut prev = id().record;
    for (k, gated) in (1u64..).zip(all) {
        let body = frame_bytes(&EdgeFrame {
            seq: k,
            edge_id: k,
            ticket: k,
            gated: *gated,
            body: body_digest(b"x"),
            prompt: prompt_digest(&[1]),
            prompt_tokens: 1,
            prev,
            digest: Digest32::ZERO,
        });
        prev = frame_digest(&body);
        out.extend(body);
        out.extend(prev.0);
    }
    out
}

#[test]
fn a_log_that_cannot_be_cut_back_takes_no_more_frames() {
    let d = tmp("stuck");
    let mut w = EdgeWriter::create(&d.0, Digest32::ZERO).unwrap();
    // A handle that can neither write nor cut.
    w.file = File::open(d.0.join(FILE_EDGE_LOG)).unwrap();
    assert!(w.append(1, 1, asked(1, b"a"), &[1]).is_err());
    let said = w.append(2, 2, asked(2, b"b"), &[1]).unwrap_err();
    assert!(said.to_string().contains("takes no more"), "{said}");
}

/// Every rule about the decision a frame names, on whole logs whose chain
/// and digests hold.
#[test]
fn a_frame_says_which_decision_let_it_in_or_that_there_was_no_gate() {
    let said = |bytes: &[u8]| decode_edge_log(bytes).unwrap_err().to_string();
    let two = decode_edge_log(&forged(&[decided(7), decided(3)])).unwrap();
    assert_eq!(two.frames[1].gated, decided(3), "in any order");
    for (all, words) in [
        (&[decided(7), decided(7)][..], "a sign-in decision twice"),
        (&[decided(7), Gated::NoGate], "had a gate and had none"),
        (&[Gated::NoGate, decided(7)], "had a gate and had none"),
    ] {
        assert!(said(&forged(all)).contains(words), "{words}");
    }
    let mut first = forged(&[decided(7)]);
    first[18] = 1;
    assert!(said(&first).contains("unknown version"));
    // A log with no gate that names one anyway, and a tag nobody writes.
    let none = forged(&[Gated::NoGate]);
    let at = EDGE_HEADER_LEN + GATED_AT;
    for (offset, value, words) in [
        (0, 3, "unknown gate tag"),
        (0, 0, "unknown gate tag"),
        (1, 1, "a decision of a gate it says there was none of"),
        (40, 1, "a decision of a gate it says there was none of"),
    ] {
        let mut bad = none.clone();
        bad[at + offset] = value;
        let end = bad.len() - 32;
        let d = frame_digest(&bad[EDGE_HEADER_LEN..end]);
        bad[end..].copy_from_slice(&d.0);
        assert!(said(&bad).contains(words), "{offset} {value}");
    }
}

#[test]
fn a_record_id_round_trips_and_a_flipped_byte_is_refused() {
    let r = id();
    let b = r.encode();
    assert_eq!(b.len(), RECORD_ID_LEN);
    assert_eq!(RecordId::decode(&b).unwrap(), r);
    for k in [0, 20, 40, RECORD_ID_LEN - 1] {
        let mut bad = b.clone();
        bad[k] ^= 1;
        assert!(RecordId::decode(&bad).is_err(), "byte {k}");
    }
    // Two nonces, two ids.
    let other = RecordId::from_nonce(&[8; 32], r.identity, r.activation);
    assert_ne!(other.record, r.record);
}

#[test]
fn drawn_ids_differ() {
    let a = RecordId::draw(Digest32::ZERO, Digest32::ZERO).unwrap();
    let b = RecordId::draw(Digest32::ZERO, Digest32::ZERO).unwrap();
    assert_ne!(a.record, b.record);
}

#[test]
fn an_edge_log_reads_back_and_a_torn_tail_is_dropped() {
    let d = tmp("round");
    let r = id();
    r.write(&d.0).unwrap();
    let mut w = EdgeWriter::create(&d.0, r.record).unwrap();
    let a = w.append(3, 1, asked(4, b"one"), &[1, 2, 3]).unwrap();
    let b = w.append(5, 2, asked(9, b"two"), &[4]).unwrap();
    assert_eq!(a.gated, decided(4));
    let log = read_edge_log(&d.0).unwrap();
    assert_eq!(log.record, r.record);
    assert_eq!(log.frames, vec![a, b]);
    assert_eq!(log.head(), b.digest);
    let ids: Vec<(u64, u64)> = log.frames.iter().map(|f| (f.edge_id, f.ticket)).collect();
    assert_eq!(ids, [(3, 1), (5, 2)]);
    assert_eq!(log.frames[0].prompt, prompt_digest(&[1, 2, 3]));
    assert_eq!(RecordId::read(&d.0).unwrap(), r);
    // A kill mid-append leaves a part of a frame: dropped, counted.
    let mut bytes = std::fs::read(d.0.join(FILE_EDGE_LOG)).unwrap();
    bytes.extend_from_slice(&[9; 40]);
    let cut = decode_edge_log(&bytes).unwrap();
    assert_eq!(cut.frames.len(), 2);
    assert_eq!(cut.torn, 40);
    // A second record id in the same directory is refused.
    assert!(r.write(&d.0).is_err());
}

#[test]
fn every_edit_of_a_whole_frame_is_refused_by_name() {
    let d = tmp("edit");
    let mut w = EdgeWriter::create(&d.0, id().record).unwrap();
    w.append(1, 1, asked(0, b"a"), &[1]).unwrap();
    w.append(2, 2, asked(1, b"b"), &[2]).unwrap();
    let bytes = std::fs::read(d.0.join(FILE_EDGE_LOG)).unwrap();
    for k in EDGE_HEADER_LEN..bytes.len() {
        let mut bad = bytes.clone();
        bad[k] ^= 0x10;
        let e = decode_edge_log(&bad).unwrap_err().to_string();
        assert!(e.contains("edge.log"), "{k}: {e}");
    }
    // Swapping the tickets of the two frames, digests recomputed as a
    // forger would, still breaks the chain at frame 2.
    let mut swapped = bytes.clone();
    let f1 = EDGE_HEADER_LEN;
    let f2 = EDGE_HEADER_LEN + EDGE_FRAME_LEN;
    swapped[f1 + 16..f1 + 24].copy_from_slice(&2u64.to_le_bytes());
    swapped[f2 + 16..f2 + 24].copy_from_slice(&1u64.to_le_bytes());
    let d1 = frame_digest(&swapped[f1..f1 + EDGE_FRAME_LEN - 32]);
    swapped[f1 + EDGE_FRAME_LEN - 32..f1 + EDGE_FRAME_LEN].copy_from_slice(&d1.0);
    let e = decode_edge_log(&swapped).unwrap_err().to_string();
    assert!(e.contains("frame=2"), "{e}");
}

#[test]
fn group_commit_preserves_the_chain_across_batches_and_a_torn_final_frame() {
    let d = tmp("group");
    let mut w = EdgeWriter::create(&d.0, id().record).unwrap();
    assert_eq!(w.batch_limit(), 64);
    let entries: Vec<_> = (1..=64).map(|i| (i, i, asked(i, b"x"), [1u32])).collect();
    assert!(w.append_batch(&entries[..0]).unwrap().is_none());
    assert_eq!(w.append_batch(&entries).unwrap().unwrap().seq, 64);
    w.append(65, 65, asked(65, b"x"), &[1]).unwrap();
    let bytes = std::fs::read(d.0.join(FILE_EDGE_LOG)).unwrap();
    assert_eq!(bytes, forged(&(1..=65).map(decided).collect::<Vec<_>>()));
    let cut = decode_edge_log(&bytes[..bytes.len() - 1]).unwrap();
    assert_eq!(cut.frames.len(), 64);
    assert_ne!(cut.torn, 0);
}

/// A frame that would pass the most a record's file may be is refused:
/// the log would no longer be read.
#[test]
fn a_log_at_the_most_a_file_may_be_takes_no_more_frames() {
    let d = tmp("full");
    let mut w = EdgeWriter::create(&d.0, id().record).unwrap();
    w.end = MAX_RECORD_BYTES - EDGE_FRAME_LEN as u64;
    assert_eq!(w.batch_limit(), 1);
    assert!(w
        .append_batch(&[(1, 1, asked(1, b"x"), [1]), (2, 2, asked(2, b"x"), [1])])
        .is_err());
    assert_eq!(w.batch_limit(), 1);
    w.append(1, 1, asked(1, b"last"), &[1]).unwrap();
    assert_eq!(w.batch_limit(), 0);
    let said = w.append(2, 2, asked(2, b"over"), &[1]).unwrap_err();
    assert!(said.to_string().contains("takes no more"), "{said}");
}
