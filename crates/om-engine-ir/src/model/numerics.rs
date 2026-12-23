//! The numeric facts of a model that the layer shapes do not carry
//! (ONE_MIND.md §3.4.5, item 2, the identity record; hole `H-DISCOVER-01`).
//!
//! Provenance: written in this repository (2026-12-13, ONE_MIND.md §3.4.5
//! item 2, after packet P2-37). No source file is carried.
//!
//! Every type here is a closed enum or plain data. Nothing is a string and
//! nothing is a default: a value is either stated, typed as absent where the
//! model has no such part, or [`Fact::Unknown`], which makes an identity
//! refuse (`om_core::ir`).
//!
//! # Floats in a record: rule F32-1
//!
//! A float that enters the identity is carried as the exact bit pattern of
//! an `f32` ([`F32Bits`]). The rule that gives the bits, applied once, at the
//! edge, by [`F32Bits::positive`]:
//!
//! 1. The configuration's number is read as the `f64` nearest to the decimal
//!    text the file spells (ties to even; `om-discover` enables `serde_json`'s
//!    `float_roundtrip` so that this is exact). This is what every reference
//!    reader does first (Python's `json`).
//! 2. That `f64` is converted to `f32` by round-to-nearest-even, which is the
//!    conversion the reference code performs when it hands the number to a
//!    kernel in single precision.
//! 3. A value that is not finite, is zero or negative, rounds to infinity, or
//!    rounds to zero (it was non-zero and below the smallest `f32`) is
//!    refused. Every float of a record is a positive quantity (an epsilon, a
//!    base, a cap, a scale, a fraction), so `-0.0` and `0.0` are refused too
//!    and no two bit patterns stand for one value.
//!
//! So `1e-6`, `0.000001`, `1.0E-06` and `10e-7` give one record. Two
//! different decimals that round to the same `f32` give one record as well:
//! the engine computes with the `f32`, and an identity says which numbers a
//! page is valid for, not which text produced them. The rule is tested in
//! `om-ir` on `f64` inputs and in `om-discover` on config text.

use super::{FfnKind, RotaryPairs};
use crate::fact::Fact;

/// The exact bit pattern of an `f32` (rule F32-1 above). `Eq` and `Hash`
/// compare the bits, never the value, so no NaN or signed zero can make two
/// records look equal or different by accident.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct F32Bits(u32);

/// Why a float is not a record value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum F32Refusal {
    NotFinite,
    NotPositive,
    /// Rounds to infinity: above the largest `f32`.
    TooLarge,
    /// Non-zero and rounds to zero: below the smallest `f32`.
    TooSmall,
}

impl F32Refusal {
    pub const fn reason(self) -> &'static str {
        match self {
            F32Refusal::NotFinite => "not a finite number",
            F32Refusal::NotPositive => "must be above zero",
            F32Refusal::TooLarge => "above the largest single-precision number",
            F32Refusal::TooSmall => "rounds to zero in single precision",
        }
    }
}

impl F32Bits {
    /// The bits of an `f32` already in hand (a computed attention scale, a
    /// rotary base held as `f32`). Checked by [`F32Bits::check`] where a
    /// record is validated.
    pub const fn from_bits(bits: u32) -> F32Bits {
        F32Bits(bits)
    }

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub fn value(self) -> f32 {
        f32::from_bits(self.0)
    }

    /// Rule F32-1, steps 2 and 3, for a number already read as `f64`.
    pub fn positive(x: f64) -> Result<F32Bits, F32Refusal> {
        if !x.is_finite() {
            return Err(F32Refusal::NotFinite);
        }
        if x <= 0.0 {
            return Err(F32Refusal::NotPositive);
        }
        let y = x as f32;
        if y.is_infinite() {
            return Err(F32Refusal::TooLarge);
        }
        if y == 0.0 {
            return Err(F32Refusal::TooSmall);
        }
        Ok(F32Bits(y.to_bits()))
    }

    /// The same checks on bits that were not made by [`F32Bits::positive`].
    pub fn check(self) -> Result<(), F32Refusal> {
        let v = self.value();
        if !v.is_finite() {
            Err(F32Refusal::NotFinite)
        } else if v <= 0.0 {
            Err(F32Refusal::NotPositive)
        } else {
            Ok(())
        }
    }
}

impl std::fmt::Display for F32Bits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (bits 0x{:08x})", self.value(), self.0)
    }
}

/// The rotary variant a layer states (`rope_type`). Closed: a variant this
/// build cannot represent is refused at discovery, never mapped to one of
/// these.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RopeKind {
    /// `default`: pair `i` rotates at `theta^(-2i / dims)` over the rotated
    /// dimensions.
    Default,
    /// `mrope`: multi-axis rotary; on text-only input every axis carries the
    /// token position, so the angles equal `Default`'s (the section list is
    /// checked to tile the rotated dimensions).
    MRope,
    /// `proportional`: the frequency exponent runs over the whole head, only
    /// part of it rotates.
    Proportional,
}

impl RopeKind {
    pub const ALL: &'static [RopeKind] =
        &[RopeKind::Default, RopeKind::MRope, RopeKind::Proportional];

    pub const fn name(self) -> &'static str {
        match self {
            RopeKind::Default => "default",
            RopeKind::MRope => "mrope",
            RopeKind::Proportional => "proportional",
        }
    }
}

/// The rotary scheme of one attention layer, as a record states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RopeFacts {
    pub kind: RopeKind,
    /// The rotated share of a head (`partial_rotary_factor`); 1 when every
    /// dimension rotates.
    pub fraction: F32Bits,
    pub pairs: RotaryPairs,
    /// The rotary base (`rope_theta`).
    pub theta: F32Bits,
}

/// The position scheme of one attention layer. A layer that uses the
/// toroidal phase encoder has parameters shared by the model that no record
/// carries yet, so its position is [`Fact::Unknown`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PositionFacts {
    /// No positional rotation (the family's attention is position-free).
    None,
    Rope(RopeFacts),
}

/// The tanh cap applied to the output logits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LogitSoftcap {
    /// The model applies no cap. A typed absence, so that "none" is a value
    /// a real kernel family can be attached with.
    Absent,
    /// `logits = cap * tanh(logits / cap)`.
    Tanh(F32Bits),
}

/// A mixture-of-experts feed-forward part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExpertGeometry {
    /// Routed experts.
    pub count: u32,
    /// Experts chosen per token.
    pub top_k: u32,
}

/// How a rotary scaling extension of the checkpoint is stated. Only "none"
/// can be stated: a checkpoint with a scaling extension (`linear`, `yarn`,
/// `llama3`, `longrope`, ...) is refused at discovery, so there is no value
/// to put here for it. (`om_core::ir` re-exports this type.)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RopeScaling {
    None,
}

/// How the weights are stored (`om_core::ir` re-exports this type). Mixed
/// quantization (some modules with their own bits or group size) is a base
/// format and the digest of the overriding modules, which `om-discover`
/// computes (`om-quant-overrides-v1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WeightFormat {
    /// Unquantized: every weight matrix in one element type.
    Dense(super::Dtype),
    /// Affine quantization, `w = scale * q + bias` per group of `group_size`.
    Affine {
        bits: u8,
        group_size: u32,
        scale: super::Dtype,
        bias: super::Dtype,
    },
    /// As `Affine`, and some modules state other bits or another group size.
    /// `overrides` is the digest of those modules' names and formats.
    AffineOverridden {
        bits: u8,
        group_size: u32,
        scale: super::Dtype,
        bias: super::Dtype,
        overrides: [u8; 32],
    },
}

/// The model-level numeric facts (the experts are per layer: see
/// `LayerFacts::experts`). Each is a [`Fact`]: known, not applicable,
/// or unknown (not stated by what discovery read).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelNumerics {
    /// The normalisation epsilon (`rms_norm_eps`, or the family's own key).
    pub norm_eps: Fact<F32Bits>,
    pub logit_softcap: Fact<LogitSoftcap>,
    /// The output head shares the token embedding table.
    pub tied_embeddings: Fact<bool>,
    pub rope_scaling: Fact<RopeScaling>,
    /// How the weights are stored: what the configuration states
    /// (quantization bits, group size, mode) together with what only the
    /// weight files' headers give (the scale and bias element types, and
    /// whether the output head is a tensor of its own). `Unknown` until a
    /// weight file has been read.
    pub weights: Fact<WeightFormat>,
}

impl ModelNumerics {
    /// Nothing stated.
    pub const UNKNOWN: ModelNumerics = ModelNumerics {
        norm_eps: Fact::Unknown,
        logit_softcap: Fact::Unknown,
        tied_embeddings: Fact::Unknown,
        rope_scaling: Fact::Unknown,
        weights: Fact::Unknown,
    };
}

/// The experts of a layer given the model's: only a sparse feed-forward part
/// has any.
pub(crate) fn layer_experts(ffn: FfnKind, model: Fact<ExpertGeometry>) -> Fact<ExpertGeometry> {
    match (ffn, model) {
        (FfnKind::Moe, Fact::Known(e)) => Fact::Known(e),
        (FfnKind::Moe, _) => Fact::Unknown,
        _ => Fact::NotApplicable,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_spellings_of_one_number_are_one_record_and_different_numbers_are_two() {
        // The f64 a reader makes of each spelling is the same f64, hence the
        // same bits. (om-discover tests the spellings through real parsing.)
        let spellings: [f64; 4] = [1e-6, 0.000001, 1.0e-06, 10e-7];
        let bits = F32Bits::positive(spellings[0]).unwrap();
        for s in spellings {
            assert_eq!(F32Bits::positive(s).unwrap(), bits, "{s}");
        }
        assert_eq!(bits.bits(), 0x358637bd);
        // Two f64 that round to one f32 are one record: the engine computes in f32.
        let near = f64::from_bits(1e-6f64.to_bits() + 1);
        assert_ne!(near, 1e-6);
        assert_eq!(F32Bits::positive(near).unwrap(), bits);
        // A number an f32 can tell apart is another record.
        assert_ne!(F32Bits::positive(1.0001e-6).unwrap(), bits);
    }

    #[test]
    fn rule_f32_1_refuses_what_has_no_single_positive_bit_pattern() {
        for (x, why) in [
            (f64::NAN, F32Refusal::NotFinite),
            (f64::INFINITY, F32Refusal::NotFinite),
            (f64::NEG_INFINITY, F32Refusal::NotFinite),
            (0.0, F32Refusal::NotPositive),
            (-0.0, F32Refusal::NotPositive),
            (-1e-6, F32Refusal::NotPositive),
            (1e39, F32Refusal::TooLarge),
            (1e-50, F32Refusal::TooSmall),
        ] {
            assert_eq!(F32Bits::positive(x), Err(why), "{x}");
        }
        // The edges that are representable are accepted.
        assert!(F32Bits::positive(f64::from(f32::MAX)).is_ok());
        assert!(F32Bits::positive(f64::from(f32::MIN_POSITIVE)).is_ok());
        assert!(F32Bits::positive(1e-40).is_ok(), "a subnormal is a number");
        // Bits that were not made by `positive` are checked on their own.
        assert!(F32Bits::from_bits(0x8000_0000).check().is_err());
        assert!(F32Bits::from_bits(f32::NAN.to_bits()).check().is_err());
        assert!(F32Bits::from_bits(1.0f32.to_bits()).check().is_ok());
    }

    #[test]
    fn a_layer_has_experts_exactly_when_its_feed_forward_is_sparse() {
        let e = ExpertGeometry { count: 8, top_k: 2 };
        assert_eq!(layer_experts(FfnKind::Moe, Fact::Known(e)), Fact::Known(e));
        assert_eq!(layer_experts(FfnKind::Moe, Fact::Unknown), Fact::Unknown);
        assert_eq!(
            layer_experts(FfnKind::Dense, Fact::Known(e)),
            Fact::NotApplicable
        );
        assert_eq!(
            layer_experts(FfnKind::None, Fact::Unknown),
            Fact::NotApplicable
        );
    }
}
