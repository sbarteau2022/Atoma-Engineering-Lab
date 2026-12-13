//! Observation adapters (design section 6 as amended by A1.1).
//!
//! One shared core, `observe_return`, is exactly Elle's `conviction.ts::observeCycle` after the
//! return and its direction are known. The decode loop's adapter `spec_accept_dev_v2` feeds it
//! the prediction error `e_t = q - mu_prev` of draft acceptance; Elle's price adapter exists only
//! in the test-only parity module. The decode path has no price, quantity or trim field.

use super::law::{step_asymmetric_z, Dir, CONVICTION_ATR_N};

/// Regulator state shared by every adapter. `dev_scale` is the Wilder mean of `|ret|` (Elle names
/// it `atr`; Amendment A1.1 renames it because the decode path has no price).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConvState {
    pub z: f64,
    /// Observations taken.
    pub step: u64,
    pub dev_scale: f64,
}

impl ConvState {
    /// Fresh neutral state (`z = 0`, nothing observed).
    pub const FRESH: Self = Self { z: 0.0, step: 0, dev_scale: 0.0 };
}

/// What one law step used: the weight, direction and prior z (for receipts).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepDetail {
    pub w: f64,
    pub dir: Dir,
    pub z_prev: f64,
}

/// Shared core. The first move (or the first move after an all-zero history) seeds the scale,
/// which gives `w = 0.5` for a non-zero move; a zero move is a `w = 0` recover step (leak only).
pub fn observe_return(st: &ConvState, ret: f64, adverse: bool) -> ConvState {
    observe_return_detail(st, ret, adverse).0
}

/// `observe_return` plus the weight and direction it applied. Same arithmetic.
pub fn observe_return_detail(st: &ConvState, ret: f64, adverse: bool) -> (ConvState, StepDetail) {
    let abs_ret = ret.abs();
    let scale_prev = if st.step == 0 || st.dev_scale == 0.0 { abs_ret } else { st.dev_scale };
    let w = if scale_prev > 0.0 { (abs_ret / (2.0 * scale_prev)).min(1.0) } else { 0.0 };
    let dir = if adverse { Dir::Strain } else { Dir::Recover };
    let z = step_asymmetric_z(st.z, dir, w);
    let dev_scale = scale_prev + (abs_ret - scale_prev) / CONVICTION_ATR_N;
    (ConvState { z, step: st.step + 1, dev_scale }, StepDetail { w, dir, z_prev: st.z })
}

/// Largest draft chain one verify step may carry (`draft_count <= 16`).
pub const MAX_DRAFTS: u32 = 16;

/// Per-(sequence, key) state of `spec_accept_dev_v2`: `{ z, step, dev_scale, mu }`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpecState {
    pub conv: ConvState,
    /// Wilder level of the acceptance rate; `None` before the first observation.
    pub mu: Option<f64>,
}

impl SpecState {
    /// State at admission.
    pub const FRESH: Self = Self { conv: ConvState::FRESH, mu: None };
}

/// Why a verify step produced no observation. The state is unchanged in every case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterSkip {
    /// `D == 0`: nothing was drafted.
    NoDrafts,
    /// Counts outside `0 <= A <= D <= 16`: an engine contract violation, never observed.
    InvalidCounts,
}

/// What one observation did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpecObservation {
    pub state: SpecState,
    /// Acceptance rate `q = A / D`.
    pub q: f64,
    /// Prediction error `e_t = q - mu_prev`; `None` on the first observation (no z step).
    pub e: Option<f64>,
    /// Level before this observation; `None` on the first observation.
    pub mu_prev: Option<f64>,
    /// The law step taken; `None` on the first observation.
    pub detail: Option<StepDetail>,
}

/// `OBS_DEF = "spec_accept_dev_v2"`: one completed verify step for one (sequence, key) with
/// `drafted` tokens offered and `accepted` kept. The first observation only sets the level.
pub fn observe_spec(
    st: &SpecState,
    drafted: u32,
    accepted: u32,
) -> Result<SpecObservation, AdapterSkip> {
    if drafted > MAX_DRAFTS || accepted > drafted {
        return Err(AdapterSkip::InvalidCounts);
    }
    if drafted == 0 {
        return Err(AdapterSkip::NoDrafts);
    }
    let q = f64::from(accepted) / f64::from(drafted);
    let Some(mu_prev) = st.mu else {
        return Ok(SpecObservation {
            state: SpecState { conv: st.conv, mu: Some(q) },
            q,
            e: None,
            mu_prev: None,
            detail: None,
        });
    };
    let e = q - mu_prev;
    let (conv, detail) = observe_return_detail(&st.conv, e, e < 0.0);
    let mu = mu_prev + (q - mu_prev) / CONVICTION_ATR_N;
    Ok(SpecObservation {
        state: SpecState { conv, mu: Some(mu) },
        q,
        e: Some(e),
        mu_prev: Some(mu_prev),
        detail: Some(detail),
    })
}
