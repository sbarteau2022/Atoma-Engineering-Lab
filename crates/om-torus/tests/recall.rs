//! Packet T-B. The three verdicts, each at the edge that produces it.
//!
//! Provenance: ONE_MIND.md §8.4.12 T-B, §3.7.7, §3.7.8.
//! Caller: `cargo test -p om-torus --test recall`.

use om_torus::kernel::Kernel;
use om_torus::recall::{Hold, Read, Sequence};

fn kernel() -> Kernel {
    // ε = 1e-3 is the value the Part K tests and the check script use.
    // ρ = 0 is the exact sum. Both are arguments.
    Kernel::new(1, 1e-3, 0.0).unwrap()
}

#[test]
fn a_stored_key_is_a_recall_and_not_a_hold() {
    let mut seq = Sequence::new(kernel());
    seq.push(1.0, 0.0, 0.5).unwrap();
    let answer = seq.answer(0.0).unwrap();
    let Read::Recall(word) = answer.read else {
        panic!("a stored key was not a recall");
    };
    assert_eq!(answer.hold, Hold::Recall(word));
    assert_eq!(answer.receipt.readout_raw, word.0);
    let again = seq.answer(0.0).unwrap();
    assert_eq!(again.receipt.prev, answer.receipt.digest);
    assert_ne!(again.receipt.digest, answer.receipt.digest);
}

#[test]
fn an_empty_store_is_a_miss() {
    let mut seq = Sequence::new(kernel());
    let answer = seq.answer(0.0).unwrap();
    assert_eq!(answer.read, Read::Miss);
    assert_eq!(answer.receipt.readout_raw, 0);
    assert_eq!(answer.receipt.read_tag, 2);
}

#[test]
fn a_miss_is_a_hold_and_not_a_token() {
    let mut seq = Sequence::new(kernel());
    let answer = seq.answer(0.2).unwrap();
    assert_eq!(answer.read, Read::Miss);
    assert_eq!(answer.hold, Hold::Hold);
    assert_eq!(answer.receipt.hold_tag, 3);
    let filled = {
        let mut seq = Sequence::new(kernel());
        seq.push(1.0, 0.2, 0.25).unwrap();
        seq.answer(0.2).unwrap()
    };
    assert!(matches!(filled.hold, Hold::Recall(_)));
    assert_ne!(filled.hold, Hold::Hold);
}

/// Certifier addition (t-b-R15 F2): the receipt binds every input of the
/// answer. Two answers that differ in one input, with the same readout
/// word, must not share a digest, and the digest must recompute from the
/// receipt alone.
#[test]
fn the_receipt_binds_phase_state_and_kernel() {
    use om_torus::recall::{chain, state_digest};
    // Phase: one stored key at degree 1 reads back its own value at every
    // phase (the hull of one value is a point), so the word is equal and
    // only the phase differs.
    let mut a = Sequence::new(kernel());
    a.push(1.0, 0.0, 0.5).unwrap();
    let mut b = a.clone();
    let ra = a.answer(0.0).unwrap();
    let rb = b.answer(1.0).unwrap();
    assert_eq!(ra.receipt.readout_raw, rb.receipt.readout_raw);
    assert_ne!(ra.receipt.digest, rb.receipt.digest, "phase not bound");
    // State: the same key pushed with twice the weight reads the same word.
    let mut c = Sequence::new(kernel());
    c.push(2.0, 0.0, 0.5).unwrap();
    let rc = c.answer(0.0).unwrap();
    assert_eq!(ra.receipt.readout_raw, rc.receipt.readout_raw);
    assert_ne!(ra.receipt.state, rc.receipt.state);
    assert_ne!(ra.receipt.digest, rc.receipt.digest, "state not bound");
    assert_eq!(rc.receipt.state, state_digest(c.state()));
    // Kernel: a different leak. The leak acts before a push, and the first
    // push lands on an empty state, so the stored words and the read word
    // are the same; only the kernel differs.
    let mut d = Sequence::new(Kernel::new(1, 1e-3, 2f64.powi(-10)).unwrap());
    d.push(1.0, 0.0, 0.5).unwrap();
    let rd = d.answer(0.0).unwrap();
    assert_eq!(ra.receipt.readout_raw, rd.receipt.readout_raw);
    assert_eq!(ra.receipt.state, rd.receipt.state);
    assert_ne!(ra.receipt.digest, rd.receipt.digest, "kernel not bound");
    // Recompute.
    assert_eq!(chain(&ra.receipt), ra.receipt.digest);
    let mut forged = ra.receipt.clone();
    forged.phase_bits = 1.0f64.to_bits();
    assert_ne!(chain(&forged), ra.receipt.digest);
    // The chain: a receipt with another predecessor is another digest.
    let mut relinked = ra.receipt.clone();
    relinked.prev = [1; 32];
    assert_ne!(chain(&relinked), ra.receipt.digest, "prev not bound");
}
