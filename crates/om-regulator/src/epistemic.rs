//! The information a draft is expected to gain about the acceptance probability.
//!
//! Provenance: written in this repository (packet J-10b, ONE_MIND.md §3.6.2 (4)).
//! `I_L = ½·ln(1 + P⁻·J_L(a))` with `J_L(a) = (1 − a^L) / (a·(1 − a)²)`, and
//! `ln` is [`om_fixed::cordic::ln`]. No constant of that formula is stored
//! here. `P⁻` and the draft length are arguments. ρ̂ is an argument because a
//! null estimate means `P⁻` does not exist; the numeric gain is not a term.
//!
//! `I_0 = 0` exactly, including when `a` or ρ̂ is null: a step that drafts
//! nothing exposes no trial. For `L ≥ 1` a null acceptance, a null ρ̂, and
//! `a ∈ {0, 1}` are refused by name and are never scored as zero.
//!
//! Nothing outside this module calls it. The information gain that
//! `Regulator::decide` checks a draft option against is
//! [`crate::belief::AcceptanceBelief::information_gain`].

use crate::holding::{NotEstimable, RhoEstimate};
use crate::ir::regulator::MAX_DRAFTS;
use om_fixed::cordic::{self, LnRefusal};
use om_ir::q32::Q32_31;

/// Why [`information_gain`] refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpistemicRefusal {
    /// No acceptance estimate. Not zero.
    AcceptanceNull,
    /// ρ̂ is null, so there is no `P⁻`. Not zero.
    RhoNull { why: NotEstimable },
    /// `a = 0`. Fisher information is undefined.
    AcceptanceZero,
    /// `a = 1`. Fisher information is undefined.
    AcceptanceOne,
    /// `a` is outside `(0, 1)`.
    AcceptanceOutside { raw: i64 },
    /// A draft longer than [`MAX_DRAFTS`].
    DraftTooLong { length: u8 },
    /// `1 + P⁻·J` is not positive, so `ln` is undefined.
    LnArgument { raw: i64 },
    /// A product or a sum does not fit in Q32.31. Not clamped.
    Overflow { term: &'static str },
    /// `P⁻` is a variance and is below zero. Not clamped to zero.
    VarianceNegative { raw: i64 },
}

impl std::fmt::Display for EpistemicRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let site = "regulator.epistemic";
        match *self {
            EpistemicRefusal::AcceptanceNull => write!(f, "{site}: acceptance is null"),
            EpistemicRefusal::RhoNull { why } => {
                write!(f, "{site}: rho hat is null ({why:?})")
            }
            EpistemicRefusal::AcceptanceZero => {
                write!(f, "{site}: acceptance is 0, so J is undefined")
            }
            EpistemicRefusal::AcceptanceOne => {
                write!(f, "{site}: acceptance is 1, so J is undefined")
            }
            EpistemicRefusal::AcceptanceOutside { raw } => {
                write!(f, "{site}: acceptance raw {raw} is outside (0, 1)")
            }
            EpistemicRefusal::DraftTooLong { length } => {
                write!(f, "{site}: draft length {length} is above {MAX_DRAFTS}")
            }
            EpistemicRefusal::LnArgument { raw } => {
                write!(f, "{site}: the argument of ln is not positive (raw={raw})")
            }
            EpistemicRefusal::Overflow { term } => {
                write!(f, "{site}: the {term} term overflows")
            }
            EpistemicRefusal::VarianceNegative { raw } => {
                write!(f, "{site}: the predictive variance is negative (raw={raw})")
            }
        }
    }
}

impl std::error::Error for EpistemicRefusal {}

/// Half away from zero, of a product already scaled by `2^31`.
fn round_shift31(prod: i128) -> Option<i64> {
    let neg = prod < 0;
    let az = if neg { -prod } else { prod };
    let mag = (az + (1i128 << 30)) >> 31;
    i64::try_from(if neg { -mag } else { mag }).ok()
}

/// `J_L(a) = (1 − a^L) / (a (1−a)^2)` as Q32.31.
///
/// `a^L` is kept at scale `2^62` and rounded once per factor, then the
/// quotient is rounded once. Truncating each factor in Q32.31 biases `a^L`
/// down and `J_L` up by more than the CORDIC bound.
fn fisher(a: Q32_31, length: u8) -> Result<Q32_31, EpistemicRefusal> {
    const WIDE: i128 = 1i128 << 62;
    let a_raw = i128::from(a.0);
    let mut acc = WIDE;
    for _ in 0..length {
        acc = (acc * a_raw + (1i128 << 30)) >> 31;
    }
    if acc > WIDE {
        return Err(EpistemicRefusal::Overflow { term: "a^L" });
    }
    let one_m = i128::from(Q32_31::ONE.0) - a_raw;
    let denom = a_raw * one_m * one_m;
    if denom <= 0 {
        return Err(EpistemicRefusal::Overflow { term: "a(1-a)^2" });
    }
    // J * 2^31 = (1 − a^L) * 2^62 / (a (1−a)^2), rounded half away from zero.
    let numer = (WIDE - acc) << 62;
    let raw = (numer + denom / 2) / denom;
    i64::try_from(raw)
        .map(Q32_31)
        .map_err(|_| EpistemicRefusal::Overflow { term: "J_L" })
}

/// `I_L` in Q32.31 nats.
///
/// `acceptance` null, `rho` not yet estimable, and `a ∈ {0, 1}` refuse when
/// `draft_len ≥ 1`. `draft_len = 0` returns zero and does not read them.
/// `predictive_variance` is `P⁻` and is required; it is not defaulted.
pub fn information_gain(
    acceptance: Option<Q32_31>,
    draft_len: u8,
    rho: RhoEstimate,
    predictive_variance: Q32_31,
) -> Result<Q32_31, EpistemicRefusal> {
    if draft_len == 0 {
        return Ok(Q32_31::ZERO);
    }
    if draft_len > MAX_DRAFTS {
        return Err(EpistemicRefusal::DraftTooLong { length: draft_len });
    }
    let a = acceptance.ok_or(EpistemicRefusal::AcceptanceNull)?;
    // A negative variance would give `I < 0`, a gain that lowers knowledge,
    // or an `ln` argument below one; it is refused, never clamped.
    if predictive_variance.0 < 0 {
        return Err(EpistemicRefusal::VarianceNegative {
            raw: predictive_variance.0,
        });
    }
    if let RhoEstimate::NotYetEstimable(why) = rho {
        return Err(EpistemicRefusal::RhoNull { why });
    }
    if a.0 == 0 {
        return Err(EpistemicRefusal::AcceptanceZero);
    }
    if a.0 == Q32_31::ONE.0 {
        return Err(EpistemicRefusal::AcceptanceOne);
    }
    if a.0 < 0 || a.0 > Q32_31::ONE.0 {
        return Err(EpistemicRefusal::AcceptanceOutside { raw: a.0 });
    }
    let fisher = fisher(a, draft_len)?;
    let prod = round_shift31(i128::from(predictive_variance.0) * i128::from(fisher.0))
        .ok_or(EpistemicRefusal::Overflow { term: "P^- J_L" })?;
    let arg_raw = i128::from(Q32_31::ONE.0) + i128::from(prod);
    let arg_raw = i64::try_from(arg_raw).map_err(|_| EpistemicRefusal::Overflow {
        term: "1 + P^- J_L",
    })?;
    match cordic::ln(Q32_31(arg_raw)) {
        Ok(value) => {
            let half = round_shift31(i128::from(value.0) * i128::from(Q32_31::HALF.0))
                .ok_or(EpistemicRefusal::Overflow { term: "half ln" })?;
            Ok(Q32_31(half))
        }
        Err(LnRefusal::NonPositive { raw }) => Err(EpistemicRefusal::LnArgument { raw }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::process::Command;

    /// Absolute bound against `scripts/verify/epistemic_refs.py`. Same figure
    /// as the hyperbolic CORDIC tests in `om-fixed` (`1e-8`). Stated before
    /// the grid is read.
    const BOUND: f64 = 1e-8;

    fn reference() -> String {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let script = root.join("scripts/verify/epistemic_refs.py");
        let out = Command::new("python3")
            .arg("-I")
            .arg("-B")
            .arg(&script)
            .output()
            .expect("python3 runs the reference");
        assert!(
            out.status.success(),
            "reference exit {:?}\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).expect("reference is utf-8")
    }

    fn rho_present() -> RhoEstimate {
        RhoEstimate::Estimated(Q32_31::ONE)
    }

    #[test]
    fn zero_predictive_variance_gives_zero_gain_for_a_nonempty_draft() {
        let gain = information_gain(Some(Q32_31::HALF), 2, rho_present(), Q32_31::ZERO).unwrap();
        assert_eq!(gain.0, 0);
    }

    #[test]
    fn i_zero_is_exact_and_ignores_a_null_input() {
        let got = information_gain(
            None,
            0,
            RhoEstimate::NotYetEstimable(NotEstimable::TooFew),
            Q32_31::ZERO,
        )
        .unwrap();
        assert_eq!(got.0, 0);
        let again = information_gain(Some(Q32_31::ZERO), 0, rho_present(), Q32_31::ONE).unwrap();
        assert_eq!(again.0, 0);
    }

    #[test]
    fn refusals_are_named_and_are_not_zero() {
        let cases = [
            (
                information_gain(None, 1, rho_present(), Q32_31::ONE),
                "acceptance is null",
            ),
            (
                information_gain(
                    Some(Q32_31::HALF),
                    1,
                    RhoEstimate::NotYetEstimable(NotEstimable::NoNoise),
                    Q32_31::ONE,
                ),
                "rho hat is null",
            ),
            (
                information_gain(Some(Q32_31::ZERO), 1, rho_present(), Q32_31::ONE),
                "acceptance is 0",
            ),
            (
                information_gain(Some(Q32_31::ONE), 1, rho_present(), Q32_31::ONE),
                "acceptance is 1",
            ),
            (
                information_gain(Some(Q32_31(-1)), 4, rho_present(), Q32_31::ONE),
                "outside (0, 1)",
            ),
            (
                information_gain(Some(Q32_31::HALF), 17, rho_present(), Q32_31::ONE),
                "above 16",
            ),
            (
                information_gain(Some(Q32_31::HALF), 2, rho_present(), Q32_31(-1)),
                "variance is negative",
            ),
        ];
        for (got, needle) in cases {
            let err = got.expect_err("a refusal");
            assert!(
                err.to_string().contains(needle),
                "{err} does not name {needle}"
            );
        }
    }

    #[test]
    fn grid_matches_the_reference_and_does_not_decrease_in_l() {
        let text = reference();
        let mut worst_ln = 0.0f64;
        let mut worst_i = 0.0f64;
        let mut ln_rows = 0u32;
        let mut i_rows = 0u32;
        let mut series: Vec<(i64, i64, u8, i64)> = Vec::new();
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            match parts.next() {
                Some("LN") => {
                    let raw: i64 = parts.next().unwrap().parse().unwrap();
                    let want: f64 = parts.next().unwrap().parse().unwrap();
                    let got = cordic::ln(Q32_31(raw)).unwrap();
                    assert_eq!(
                        cordic::ln(Q32_31(raw)).unwrap().0,
                        got.0,
                        "ln not bit-exact"
                    );
                    let err = (got.to_f64() - want).abs();
                    worst_ln = worst_ln.max(err);
                    ln_rows += 1;
                }
                Some("IL") => {
                    let a_raw: i64 = parts.next().unwrap().parse().unwrap();
                    let length: u8 = parts.next().unwrap().parse().unwrap();
                    let p_raw: i64 = parts.next().unwrap().parse().unwrap();
                    let want: f64 = parts.next().unwrap().parse().unwrap();
                    let got =
                        information_gain(Some(Q32_31(a_raw)), length, rho_present(), Q32_31(p_raw))
                            .unwrap();
                    let again =
                        information_gain(Some(Q32_31(a_raw)), length, rho_present(), Q32_31(p_raw))
                            .unwrap();
                    assert_eq!(got.0, again.0, "I_L not bit-exact");
                    if length == 0 {
                        assert_eq!(got.0, 0, "I_0");
                    }
                    let err = (got.to_f64() - want).abs();
                    worst_i = worst_i.max(err);
                    series.push((a_raw, p_raw, length, got.0));
                    i_rows += 1;
                }
                other => panic!("unexpected reference line {other:?}: {line}"),
            }
        }
        assert!(ln_rows > 0 && i_rows > 0, "the reference printed nothing");
        series.sort_unstable();
        for pair in series.windows(2) {
            if pair[0].0 == pair[1].0 && pair[0].1 == pair[1].1 {
                assert!(
                    pair[0].3 <= pair[1].3,
                    "I fell in L at a={} P={} L={}..{} raw {} -> {}",
                    pair[0].0,
                    pair[0].1,
                    pair[0].2,
                    pair[1].2,
                    pair[0].3,
                    pair[1].3
                );
            }
        }
        println!("ln worst abs error on the grid: {worst_ln} (bound {BOUND}, rows {ln_rows})");
        println!("I_L worst abs error on the grid: {worst_i} (bound {BOUND}, rows {i_rows})");
        assert!(worst_ln < BOUND, "ln worst {worst_ln} bound {BOUND}");
        assert!(worst_i < BOUND, "I_L worst {worst_i} bound {BOUND}");
    }
}
