//! Prediction operator: conviction kappa as the de-risk observer of the unified MTP /
//! speculative-decode loop. Contract: `docs/prediction-operator/DESIGN.md` v1.0.0 + Amendment A1.
//!
//! Status: PROPOSED. Built so far (implementation order step 1): the frozen law (`law`) and its
//! Q32.31 control projection (`fixed`), gates P-C1 to P-C4. Step 2: the observation core and the
//! decode adapter `spec_accept_dev_v2` (`observe`, gate P-C6), with Elle parity in the test-only
//! `elle_parity` module (gate P-E1). The operator, caps, receipts and wiring are not built.
//! Feature `rt-predict` stays off until QUALIFIED.

#[cfg(feature = "ts-bindings")]
pub mod bindings;
pub mod fixed;
pub mod law;
pub mod observe;
pub mod operator;
pub mod receipts;

#[cfg(test)]
mod elle_parity;
#[cfg(test)]
mod operator_tests;
#[cfg(test)]
mod tests;

/// Composition rules identifier (Amendment A1 replaces `pred_op_v1`, retired unimplemented).
pub const OPERATOR_DEF: &str = "pred_op_v2";
/// Decode-loop observation adapter identifier (Amendment A1.1).
pub const OBS_DEF: &str = "spec_accept_dev_v2";
/// Reserved tag for the PAMI/PFAR seam kappa (Amendment A1.3). Never a control input.
pub const KAPPA_DEF_SEAM: &str = "seam_v1";
/// Tag for the text kappa (section 10). Never a control input (law L4).
pub const KAPPA_DEF_TEXT: &str = "lex2";
