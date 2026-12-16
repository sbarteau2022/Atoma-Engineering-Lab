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
