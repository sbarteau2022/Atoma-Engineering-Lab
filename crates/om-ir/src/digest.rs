//! The 32-byte digest every One Mind record is named by.
//!
//! Engine and harness records both name things by a [`Digest32`]; it lives
//! here so a crate that needs only the digest does not depend on the harness
//! types (`om_harness::ir`). Moved from `om_ir::harness` unchanged: the bytes
//! and their hex rendering are what they were.
//!
//! Provenance: ours; split out of `om_ir::harness` (packet P5-04), unchanged.

use std::fmt;

/// A 32-byte digest. This type only carries the bytes; `om-harness` computes
/// them (SHA-256).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Digest32(pub [u8; 32]);

impl Digest32 {
    /// All zero bytes. In a receipt it means "no previous receipt" (as `prev`)
    /// and "no executor ran" (as the executor identity).
    pub const ZERO: Digest32 = Digest32([0; 32]);
}

impl fmt::Display for Digest32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for b in self.0 {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

impl fmt::Debug for Digest32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Digest32({self})")
    }
}
