//! Conviction law `CONV_DEF = "asym_logodds_v1"` (design `docs/prediction-operator/DESIGN.md`
//! sections 5.1-5.3). Frozen: any change is a new `CONV_DEF` plus a dated amendment.
//!
//! Arithmetic order matches `elle-worker/src/recovery.ts::stepAsymmetricZ`: no `mul_add`, no
//! reassociation, no `exp` in the update. `kappa_f64` is report-only (law L9); control uses the
//! Q32.31 projection in `fixed.rs`.

/// Frozen law identifier.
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
/// Wilder window, observations. In the decode path this is only the `dev_scale` window
/// (Amendment A1.1).
pub const CONVICTION_ATR_N: f64 = 22.0;
/// Elle price-adapter trim floor. Parity use only (Amendment A1.4); never a decode floor.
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

/// Direction of one observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dir {
    Strain,
    Recover,
}

/// Regulator status, a function of `z` only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Strained,
    Holding,
    Charged,
}

/// The one z update (law L5). Non-finite `z` restarts at 0; non-finite `weight` is 0.
#[inline]
pub fn step_asymmetric_z(z: f64, dir: Dir, weight: f64) -> f64 {
    let s = (ASYM_RHO * ASYM_Z_MAX) / PHI;
    // Design 5.2: this exact form, not `clamp`, for parity with Elle's `Math.max(0, Math.min(1, w))`
    // (`clamp` can yield -0.0 where max/min yields +0.0, which can change the sign of a zero z).
    #[allow(clippy::manual_clamp)]
    let w = if weight.is_finite() { weight.max(0.0).min(1.0) } else { 0.0 };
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
