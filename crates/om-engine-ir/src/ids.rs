//! What a step and a kernel are named by: the kind of pass and the ids of the
//! kernel registry ([`crate::kernel`]).
//!
//! Provenance: ours; moved from `om_core::ir` (2026-12-23), unchanged.

/// What kind of pass a step is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Phase {
    PrefillChunk,
    Decode,
    Verify,
}

impl Phase {
    pub const ALL: &'static [Phase] = &[Phase::PrefillChunk, Phase::Decode, Phase::Verify];
}

/// A kernel operation of the registry ([`crate::kernel`], packet P2-34).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OperationId(pub u16);
/// A kernel variant of the registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VariantId(pub u16);
/// The row band and context band chosen for a step (K-R3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BandId(pub u16);
