//! Conviction law `CONV_DEF = "asym_logodds_v1"`, carried unchanged in
//! arithmetic from `sandbox/regulator/src/rt/predict/law.rs` (design sections
//! 5.1-5.3 of the source's `DESIGN.md`). Frozen: any change is a new
//! `CONV_DEF` plus a dated amendment.
//!
//! Provenance, all at commit `e2ef7dc524` of
//! `sbarteau2022/Rust-TS-Tokio-Inference-Engine`, file
//! `src/rt/predict/law.rs` (the sandbox copy is byte-identical):
//! [`CONV_DEF`] `:9`, [`PHI`] `:13`, [`ASYM_RHO`] `:15`, [`ASYM_Z_MAX`] `:17`,
//! [`KAPPA_NEUTRAL`] `:19`, [`CONVICTION_ATR_N`] `:22`, [`TRIM_MIN_FRACTION`]
//! `:24`, [`STRAINED_Z`] `:26`, [`CHARGED_Z`] `:28`, [`CONSTANTS_DIGEST_HEX`]
//! `:31`, [`canonical_constants`] `:36`, [`step_asymmetric_z`] `:67`,
//! [`kappa_f64`] `:83`, [`status_of`] `:89`. [`Dir`] and [`Status`] (`:52`,
//! `:59`) are closed enums in `crate::ir::regulator`, re-exported here.
//!
//! Arithmetic order matches `elle-worker/src/recovery.ts::stepAsymmetricZ`: no
//! `mul_add`, no reassociation, no `exp` in the update. [`kappa_f64`] is
//! report-only (source law L9); control uses the Q32.31 projection in
//! `fixed.rs`.
//!
//! [`CONVICTION_ATR_N`] and [`TRIM_MIN_FRACTION`] stay here only because they
//! are lines of the frozen digest text (Question Q19, assumed ruling: they
//! remain as inert parts of the definition). Nothing in this crate reads
//! either for arithmetic: the Wilder window of the deviation scale and the
//! level is [`crate::observe::WILDER_WINDOW`], whose value a test pins equal.

pub use crate::ir::regulator::{Dir, Status};

/// Frozen law identifier. Its closed form is `crate::ir::regulator::ConvDef`.
pub const CONV_DEF: &str = "asym_logodds_v1";
/// Golden ratio; bits `0x3FF9E3779B97F4A8` == `(1 + 5f64.sqrt()) / 2`.
/// The design freezes this literal; P-C1 proves its bits equal the computed value.
#[allow(clippy::approx_constant)]
pub const PHI: f64 = 1.618_033_988_749_895;
/// Leak per observation; bits `0x3FB999999999999A`.
pub const ASYM_RHO: f64 = 0.10;
/// Rail scale; bits `0x4008000000000000`.
pub const ASYM_Z_MAX: f64 = 3.0;
/// Neutral kappa; bits `0x3FE0000000000000`.
pub const KAPPA_NEUTRAL: f64 = 0.5;
/// Digest text only (see the module documentation).
pub const CONVICTION_ATR_N: f64 = 22.0;
/// Digest text only (see the module documentation).
pub const TRIM_MIN_FRACTION: f64 = 0.05;
/// Status threshold on `z` (never on kappa): `z < STRAINED_Z` is Strained.
pub const STRAINED_Z: f64 = -ASYM_Z_MAX / 2.0;
/// Status threshold on `z`: `z > CHARGED_Z` is Charged.
pub const CHARGED_Z: f64 = ASYM_Z_MAX / (2.0 * PHI * PHI);

/// SHA-256 of the canonical constants string (design 5.1). Re-verified 2026-12-08.
pub const CONSTANTS_DIGEST_HEX: &str =
    "d8a81ff02c1d6baf682be24867dc3b7d11a76af264c006812c146c2fd6493100";

/// The canonical constants string, built from the constants themselves (LF endings, trailing LF).
/// Its digest must equal `CONSTANTS_DIGEST_HEX`, so a changed constant cannot pass silently.
pub fn canonical_constants() -> String {
    format!(
        "CONV_DEF={CONV_DEF}\nPHI={:016X}\nASYM_RHO={:016X}\nASYM_Z_MAX={:016X}\n\
         KAPPA_NEUTRAL={:016X}\nCONVICTION_ATR_N={}\nTRIM_MIN_FRACTION={:016X}\n\
         STRAINED_Z=-ASYM_Z_MAX/2\nCHARGED_Z=ASYM_Z_MAX/(2*PHI*PHI)\n",
        PHI.to_bits(),
        ASYM_RHO.to_bits(),
        ASYM_Z_MAX.to_bits(),
        KAPPA_NEUTRAL.to_bits(),
        CONVICTION_ATR_N as u64,
        TRIM_MIN_FRACTION.to_bits(),
    )
}

/// The one z update (law L5). Non-finite `z` restarts at 0; non-finite `weight` is 0.
#[inline]
pub fn step_asymmetric_z(z: f64, dir: Dir, weight: f64) -> f64 {
    let s = (ASYM_RHO * ASYM_Z_MAX) / PHI;
    // Design 5.2: this exact form, not `clamp`, for parity with Elle's `Math.max(0, Math.min(1, w))`
    // (`clamp` can yield -0.0 where max/min yields +0.0, which can change the sign of a zero z).
    #[allow(clippy::manual_clamp)]
    let w = if weight.is_finite() {
        weight.max(0.0).min(1.0)
    } else {
        0.0
    };
    let z0 = if z.is_finite() { z } else { 0.0 };
    (1.0 - ASYM_RHO) * z0
        + w * match dir {
            Dir::Recover => s / PHI,
            Dir::Strain => -(PHI * s),
        }
}

/// Logistic of `z`. Report-only: never used for a control decision (law L9).
#[inline]
pub fn kappa_f64(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// Status from `z` (f64 report form; control uses `fixed::status_q`).
#[inline]
pub fn status_of(z: f64) -> Status {
    if z < STRAINED_Z {
        Status::Strained
    } else if z > CHARGED_Z {
        Status::Charged
    } else {
        Status::Holding
    }
}
