//! The surprise an observation retired, computed by `om-torus` and recorded by
//! `om-regulator`.
//!
//! Provenance: ours; moved from `om_regulator::ir::regulator` (2026-12-23), unchanged.

use crate::q32::Q32_31;

/// Why an observation carries no probability. Not a retired value of zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoSurprise {
    /// The first observation of a key sets the level and predicts nothing.
    First,
    /// The scale before the observation is zero, so there is no spread.
    ScaleZero,
    /// A probability under the level and scale before or after is below what
    /// Q32.31 holds. Not zero and not clamped: no ratio is written.
    OutOfRange,
}

/// `p` and `p'` of postulate P-S, or the reason there is no probability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surprise {
    /// A version-1 observe body. The field was not written.
    Absent,
    /// The receipt says which no-value case this step is.
    None(NoSurprise),
    /// The outcome's probability before the update and after it.
    Ratio { before: Q32_31, after: Q32_31 },
}
