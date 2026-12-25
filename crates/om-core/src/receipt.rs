//! Sealed receipts.
//!
//! Provenance: written in this repository (packet P2-37, specification
//! ONE_MIND.md §3.4.5). No code is carried from the CoreLM source (record
//! IR-A-CORE-01, audit `evidence/intake/hypercore/AUDIT.txt`).
//!
//! A [`StepReceipt`] or a [`RequestReceipt`] is a body, its measured part,
//! its digest and its log link in a sealed wrapper. The fields are private
//! and there is no public constructor. In this crate only the log mints one
//! (while recording, after checking the rules and filling in the chain), and
//! the only other way to hold one is to read a log back
//! ([`crate::CoreLog::decode_verified`], `decode_verified_unclosed` or
//! `read_verified`), which accepts it only if every digest and link matches
//! its bytes and the last link is the head the caller holds.
//!
//! A struct literal is refused by the compiler because the fields are
//! private:
//!
//! ```compile_fail,E0451
//! use om_core::StepReceipt;
//! use om_core::ir::{StepDeterministic, StepMeasured};
//! use om_ir::digest::Digest32;
//! fn forge(det: StepDeterministic, measured: StepMeasured, d: Digest32) -> StepReceipt {
//!     StepReceipt { det, measured, digest: d, link: d }
//! }
//! ```
//!
//! There is no constructor:
//!
//! ```compile_fail,E0599
//! use om_core::StepReceipt;
//! use om_core::ir::{StepDeterministic, StepMeasured};
//! fn forge(det: StepDeterministic, measured: StepMeasured) -> StepReceipt {
//!     StepReceipt::new(det, measured)
//! }
//! ```
//!
//! The body behind a receipt cannot be edited, so a recorded token cannot be
//! changed after the fact:
//!
//! ```compile_fail,E0594
//! use om_core::StepReceipt;
//! fn tamper(receipt: &StepReceipt) {
//!     receipt.body().step_index = 7;
//! }
//! ```
//!
//! Nor can a request receipt:
//!
//! ```compile_fail,E0594
//! use om_core::RequestReceipt;
//! fn tamper(receipt: &RequestReceipt) {
//!     receipt.body().output_tokens = 0;
//! }
//! ```

use crate::ir::{RequestDeterministic, RequestMeasured, StepDeterministic, StepMeasured};
use om_ir::digest::Digest32;

/// One step: the deterministic body that is hashed and chained, the measured
/// part that is not, and the two digests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepReceipt {
    pub(crate) det: StepDeterministic,
    pub(crate) measured: StepMeasured,
    pub(crate) digest: Digest32,
    pub(crate) link: Digest32,
}

impl StepReceipt {
    pub fn body(&self) -> &StepDeterministic {
        &self.det
    }

    pub fn measured(&self) -> &StepMeasured {
        &self.measured
    }

    /// SHA-256 of the body's canonical encoding. The measured part is not an
    /// input.
    pub fn digest(&self) -> Digest32 {
        self.digest
    }

    /// The log link: it covers this receipt's digest and measured bytes and
    /// every frame before.
    pub fn link(&self) -> Digest32 {
        self.link
    }
}

/// One request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestReceipt {
    pub(crate) det: RequestDeterministic,
    pub(crate) measured: RequestMeasured,
    pub(crate) digest: Digest32,
    pub(crate) link: Digest32,
}

impl RequestReceipt {
    pub fn body(&self) -> &RequestDeterministic {
        &self.det
    }

    pub fn measured(&self) -> &RequestMeasured {
        &self.measured
    }

    pub fn digest(&self) -> Digest32 {
        self.digest
    }

    pub fn link(&self) -> Digest32 {
        self.link
    }
}

/// A frame of a log.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Entry {
    Step(StepReceipt),
    Request(RequestReceipt),
}

impl Entry {
    pub fn digest(&self) -> Digest32 {
        match self {
            Entry::Step(s) => s.digest,
            Entry::Request(r) => r.digest,
        }
    }

    pub fn link(&self) -> Digest32 {
        match self {
            Entry::Step(s) => s.link,
            Entry::Request(r) => r.link,
        }
    }

    pub fn kind(&self) -> EntryKind {
        match self {
            Entry::Step(_) => EntryKind::Step,
            Entry::Request(_) => EntryKind::Request,
        }
    }
}

/// Which kind of frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryKind {
    Step,
    Request,
}
