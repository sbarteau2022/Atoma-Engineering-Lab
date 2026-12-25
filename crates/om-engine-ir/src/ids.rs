//! What a step and a kernel are named by: the kind of pass and the ids of the
//! kernel registry ([`crate::kernel`]).
//!
//! Provenance: ours; moved from `om_core::ir` (2026-12-23).

listed! {
    /// What kind of pass a step is.
    Phase {
        PrefillChunk = 1, "prefill";
        Decode = 2, "decode";
        Verify = 3, "verify";
    }
}

/// A kernel operation of the registry ([`crate::kernel`], packet P2-34).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OperationId(pub u16);
/// A kernel variant of the registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VariantId(pub u16);
/// The band of a step (K-R3): its phase, row band and context octave, with the
/// version of the band layout ([`crate::kernel::Band::id`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BandId(pub u16);
