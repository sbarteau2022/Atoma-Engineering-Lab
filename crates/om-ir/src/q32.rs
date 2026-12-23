//! The raw Q32.31 word that fixed-point crates and records share.
//!
//! Provenance: ours; moved from `om_regulator::ir::regulator` (2026-12-23), unchanged.

/// Raw Q32.31 fixed point: the value is `raw / 2^31`. Arithmetic is in
/// `om-fixed`; this is the data.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct Q32_31(pub i64);

impl Q32_31 {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1i64 << 31);
    pub const HALF: Self = Self(1i64 << 30);

    /// Report only. A control decision never reads this.
    pub fn to_f64(self) -> f64 {
        (self.0 as f64) / 2_147_483_648.0
    }
}
