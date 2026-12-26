//! The recall read over stored keys (packet T-B, ONE_MIND.md §8.4.12).
//!
//! Called by the tests in `crates/om-torus/tests/recall.rs`. The vector file
//! of T-K1 is produced from [`crate::kernel::RunningQ`] alone, not from this
//! module.
//!
//! Provenance: ONE_MIND.md §3.7.1 Part K (the key is a weight, a phase and a
//! value) and §3.7.7 (recall is asked first; a miss is a gap; options are
//! held only on a miss). §3.7.8 names Hold as emission stopping with no
//! degraded token when there is no stored continuation.
//!
//! POSTULATE P-KV. §3.7 does not map a Euclidean key vector onto a phase.
//! The caller passes the phase, the weight and the value. A missing phase
//! is not invented here.
//!
//! The floor `ε` and the leak `ρ` are the kernel's arguments. This module
//! adds none.

use crate::kernel::{Kernel, Refuse, RunningQ};
use om_ir::q32::Q32_31;
use sha2::{Digest, Sha256};

/// What the read itself found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Read {
    /// A readout exists. The word is the Q32.31 quotient.
    Recall(Q32_31),
    /// No positive weight is stored. §3.7.7: the gap of a failed read.
    Miss,
}

/// The hold rule of §3.7.7 and §3.7.8 applied to a [`Read`].
///
/// A recall stays a recall. A miss does not become a token: emission stops,
/// which is Hold. There is no third numeric threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hold {
    Recall(Q32_31),
    Hold,
}

impl Hold {
    pub fn of(read: Read) -> Self {
        match read {
            Read::Recall(word) => Hold::Recall(word),
            Read::Miss => Hold::Hold,
        }
    }
}

/// One answer and the receipt that chains from the previous answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Answer {
    pub read: Read,
    pub hold: Hold,
    pub receipt: Receipt,
}

/// A chained receipt. `prev` is 32 zero bytes for the first answer.
///
/// The digest binds every input of the answer, so a replay can check the
/// answer against them: the kernel (degree, floor and leak as `f64` bits),
/// the query phase (as `f64` bits), and `state`, the SHA-256 of the slot
/// count and the stored state words (z, s, weight sum, value sum, as raw
/// Q32.31 words) the read was taken from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Receipt {
    pub prev: [u8; 32],
    pub index: u64,
    pub degree: u32,
    pub floor_bits: u64,
    pub leak_bits: u64,
    pub phase_bits: u64,
    pub state: [u8; 32],
    /// 1 for a recall, 2 for a miss.
    pub read_tag: u8,
    /// 1 for a recall, 3 for Hold.
    pub hold_tag: u8,
    /// The raw Q32.31 readout; 0 on a miss.
    pub readout_raw: i64,
    pub digest: [u8; 32],
}

/// One sequence. The kernel is fixed at construction.
#[derive(Clone, Debug)]
pub struct Sequence {
    kernel: Kernel,
    state: RunningQ,
    prev: [u8; 32],
    index: u64,
}

impl Sequence {
    pub fn new(kernel: Kernel) -> Self {
        Self {
            state: kernel.start_q(),
            kernel,
            prev: [0; 32],
            index: 0,
        }
    }

    pub fn kernel(&self) -> Kernel {
        self.kernel
    }

    pub fn state(&self) -> &RunningQ {
        &self.state
    }

    /// Store one key. On overflow the state is unchanged, as `RunningQ::push`.
    pub fn push(&mut self, weight: f64, phase: f64, value: f64) -> Result<(), Refuse> {
        self.state.push(self.kernel, weight, phase, value)
    }

    /// The read, before the hold rule.
    pub fn read(&self, phase: f64) -> Result<Read, Refuse> {
        match self.state.readout_q(self.kernel, phase) {
            Ok(word) => Ok(Read::Recall(word)),
            Err(Refuse::Empty) => Ok(Read::Miss),
            Err(other) => Err(other),
        }
    }

    /// The read, the hold rule, and the next receipt.
    pub fn answer(&mut self, phase: f64) -> Result<Answer, Refuse> {
        let read = self.read(phase)?;
        let hold = Hold::of(read);
        let (read_tag, hold_tag, raw) = tags(read, hold);
        let mut receipt = Receipt {
            prev: self.prev,
            index: self.index,
            degree: self.kernel.degree(),
            floor_bits: self.kernel.floor().to_bits(),
            leak_bits: self.kernel.leak().to_bits(),
            phase_bits: phase.to_bits(),
            state: state_digest(&self.state),
            read_tag,
            hold_tag,
            readout_raw: raw,
            digest: [0; 32],
        };
        let digest = chain(&receipt);
        receipt.digest = digest;
        self.prev = digest;
        self.index += 1;
        Ok(Answer {
            read,
            hold,
            receipt,
        })
    }
}

fn tags(read: Read, hold: Hold) -> (u8, u8, i64) {
    let read_tag = match read {
        Read::Recall(_) => 1,
        Read::Miss => 2,
    };
    let hold_tag = match hold {
        Hold::Recall(_) => 1,
        Hold::Hold => 3,
    };
    let raw = match read {
        Read::Recall(word) => word.0,
        Read::Miss => 0,
    };
    (read_tag, hold_tag, raw)
}

/// SHA-256 of the slot count, then the state words in the order z, s, weight
/// sum, value sum.
pub fn state_digest(state: &RunningQ) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update((state.slots() as u64).to_le_bytes());
    for word in state.z().iter().chain(state.s()) {
        hasher.update(word.0.to_le_bytes());
    }
    hasher.update(state.weight_sum().0.to_le_bytes());
    hasher.update(state.value_sum().0.to_le_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(&hasher.finalize());
    out
}

/// The digest of a receipt over every field but the digest itself.
pub fn chain(r: &Receipt) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"om-torus-recall 2");
    hasher.update(r.prev);
    hasher.update(r.index.to_le_bytes());
    hasher.update(r.degree.to_le_bytes());
    hasher.update(r.floor_bits.to_le_bytes());
    hasher.update(r.leak_bits.to_le_bytes());
    hasher.update(r.phase_bits.to_le_bytes());
    hasher.update(r.state);
    hasher.update([r.read_tag, r.hold_tag]);
    hasher.update(r.readout_raw.to_le_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(&hasher.finalize());
    out
}
