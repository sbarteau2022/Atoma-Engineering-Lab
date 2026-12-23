//! Observation adapters (design section 6 of the source as amended by A1.1).
//!
//! One shared core, [`observe_return`], is exactly Elle's
//! `conviction.ts::observeCycle` after the return and its direction are known.
//! The decode loop's adapter [`observe_spec`] (`spec_accept_dev_v2`) feeds it
//! the prediction error `e_t = q - mu_prev` of draft acceptance; Elle's price
//! adapter exists only in the parity test. The decode path has no price,
//! quantity or trim field.
//!
//! Provenance: `sandbox/regulator/src/rt/predict/observe.rs` at `e2ef7dc524`:
//! [`observe_return`] `:35`, [`observe_return_detail`] `:40`, [`observe_spec`]
//! `:91`, [`SpecObservation`] `:77`, [`AdapterSkip`] `:68`. The arithmetic and
//! its order are the source's. Three differences, each a finding of the audit:
//! the state types are `crate::ir::regulator::{ConvState, SpecState}` with private
//! fields and checked constructors (audit L1), so the functions return the new
//! state through those constructors and refuse if the law ever left the open
//! interval (`AdapterSkip::StateRefused`, never seen in any sweep); a
//! non-finite return is refused instead of poisoning the scale (audit O5); the
//! step counter refuses to wrap.

use crate::ir::regulator::{ConvState, LawStep, SpecState};
use crate::law::{step_asymmetric_z, Dir};
use om_ir::OmError;

/// The Wilder window of the deviation scale and of the acceptance level
/// (observations). Its value is the source's `CONVICTION_ATR_N` (22.0),
/// pinned equal by a test; see `law.rs` for why the name differs.
pub const WILDER_WINDOW: f64 = 22.0;

/// Largest draft chain one verify step may carry (`draft_count <= 16`).
pub const MAX_DRAFTS: u32 = crate::ir::regulator::MAX_DRAFTS as u32;

/// What one law step used: the weight, direction and prior z (for receipts).
pub type StepDetail = LawStep;

/// Shared core. The first move (or the first move after an all-zero history) seeds the scale,
/// which gives `w = 0.5` for a non-zero move; a zero move is a `w = 0` recover step (leak only).
pub fn observe_return(st: &ConvState, ret: f64, adverse: bool) -> Result<ConvState, OmError> {
    observe_return_detail(st, ret, adverse).map(|(s, _)| s)
}

/// [`observe_return`] plus the weight and direction it applied. Same arithmetic.
pub fn observe_return_detail(
    st: &ConvState,
    ret: f64,
    adverse: bool,
) -> Result<(ConvState, StepDetail), OmError> {
    if !ret.is_finite() {
        return Err(OmError::Refused(format!(
            "regulator.observe: the return is not a finite number (ret_bits={:#018x})",
            ret.to_bits()
        )));
    }
    let abs_ret = ret.abs();
    let scale_prev = if st.step() == 0 || st.dev_scale() == 0.0 {
        abs_ret
    } else {
        st.dev_scale()
    };
    let w = if scale_prev > 0.0 {
        (abs_ret / (2.0 * scale_prev)).min(1.0)
    } else {
        0.0
    };
    let dir = if adverse { Dir::Strain } else { Dir::Recover };
    let z = step_asymmetric_z(st.z(), dir, w);
    let dev_scale = scale_prev + (abs_ret - scale_prev) / WILDER_WINDOW;
    let step = st.step().checked_add(1).ok_or_else(|| {
        OmError::Refused(
            "regulator.observe: the law step counter would wrap (step=u64::MAX)".into(),
        )
    })?;
    let next = ConvState::new(z, step, dev_scale)?;
    Ok((
        next,
        StepDetail {
            w,
            dir,
            z_prev: st.z(),
        },
    ))
}

/// Why a verify step produced no observation. The state is unchanged in every case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterSkip {
    /// `D == 0`: nothing was drafted.
    NoDrafts,
    /// Counts outside `0 <= A <= D <= 16`: an engine contract violation, never observed.
    InvalidCounts,
    /// The law's result was refused by the state type's checks. Not reached by
    /// any stream tried; it fails loud rather than storing a state outside the
    /// open interval.
    StateRefused,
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
    let Some(mu_prev) = st.mu() else {
        let state = SpecState::new(*st.conv(), Some(q)).map_err(|_| AdapterSkip::StateRefused)?;
        return Ok(SpecObservation {
            state,
            q,
            e: None,
            mu_prev: None,
            detail: None,
        });
    };
    let e = q - mu_prev;
    let (conv, detail) =
        observe_return_detail(st.conv(), e, e < 0.0).map_err(|_| AdapterSkip::StateRefused)?;
    let mu = mu_prev + (q - mu_prev) / WILDER_WINDOW;
    let state = SpecState::new(conv, Some(mu)).map_err(|_| AdapterSkip::StateRefused)?;
    Ok(SpecObservation {
        state,
        q,
        e: Some(e),
        mu_prev: Some(mu_prev),
        detail: Some(detail),
    })
}
