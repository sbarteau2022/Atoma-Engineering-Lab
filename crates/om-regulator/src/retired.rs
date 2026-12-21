//! Surprise retired on one committed outcome (ONE_MIND.md §3.7.1 L7a).
//!
//! Provenance: written in this repository (packet P7-01, ONE_MIND.md §3.7.1
//! L7a). No source file is carried.
//!
//! Postulate P-S, named here and not derived: the prediction is the
//! distribution of greatest entropy on the outcomes `A = 0..D` with the
//! law's location `μ` and scale `b`,
//!
//! ```text
//! p(A) = exp(−|A/D − μ| / b) / Σ_{k=0..D} exp(−|k/D − μ| / b)
//! ```
//!
//! `μ` and `b` are the law's own f64 values. Each enters Q32.31 once through
//! [`om_fixed::cordic::from_f64`]. After that the only operations are
//! [`div`](om_fixed::cordic::div), [`exp_neg`](om_fixed::cordic::exp_neg)
//! and sums. A probability that is zero in Q32.31, or an exponent outside
//! the range where `exp_neg` returns a positive value (`k >= 60` in its
//! range reduction), yields no pair: [`probabilities`] returns `None` and
//! [`distribution`] refuses by name with the inputs. Nothing is clamped.

use om_fixed::cordic::{div, exp_neg, from_f64, LN2_60};
use om_ir::regulator::Q32_31;
use om_ir::OmError;

/// The law's level and scale, as f64, before they enter fixed point.
#[derive(Clone, Copy, Debug)]
pub struct Level {
    pub mu: f64,
    pub scale: f64,
}

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("regulator.retired: {what} ({detail})"))
}

/// `exp_neg` returns zero once its range-reduction count reaches 60. That
/// zero is a clamp. Callers refuse before using it.
fn exp_neg_defined(u: Q32_31) -> bool {
    if u.0 < 0 {
        return false;
    }
    let abs_u60 = (u.0 as i128) << 29;
    let k = (abs_u60 + LN2_60 / 2) / LN2_60;
    k < 60
}

/// Why no probability came back. `Range` is a fact about the state, not a
/// fault of the caller: the outcome's probability under this level and scale
/// is below what Q32.31 holds. `Bad` is an input no caller should pass.
enum Why {
    Range(OmError),
    Bad(OmError),
}

impl Why {
    fn into_error(self) -> OmError {
        match self {
            Why::Range(e) | Why::Bad(e) => e,
        }
    }
}

fn weights(level: Level, drafted: u32) -> Result<([Q32_31; 17], Q32_31), Why> {
    if drafted == 0 || drafted > 16 {
        return Err(Why::Bad(refuse(
            "the draft count is outside 1..=16",
            format!("drafted={drafted}"),
        )));
    }
    if !level.scale.is_finite() || level.scale <= 0.0 || !level.mu.is_finite() {
        return Err(Why::Bad(refuse(
            "the level or the scale is not a usable number",
            format!(
                "mu_bits={:#018x}, b_bits={:#018x}",
                level.mu.to_bits(),
                level.scale.to_bits()
            ),
        )));
    }
    let mu = from_f64(level.mu);
    let scale = from_f64(level.scale);
    if scale.0 <= 0 {
        return Err(Why::Range(refuse(
            "the scale is zero in Q32.31",
            format!(
                "mu_bits={:#018x}, b_bits={:#018x}, b_raw={}",
                level.mu.to_bits(),
                level.scale.to_bits(),
                scale.0
            ),
        )));
    }
    let width = from_f64(f64::from(drafted));
    let mut w = [Q32_31::ZERO; 17];
    let mut sum = 0i64;
    for k in 0..=drafted {
        let q = div(from_f64(f64::from(k)), width);
        let diff = q.0.abs_diff(mu.0);
        let diff = i64::try_from(diff).map_err(|_| {
            Why::Bad(refuse(
                "the distance between k/D and the level does not fit in Q32.31",
                format!(
                    "mu_bits={:#018x}, drafted={drafted}, k={k}, q_raw={}, mu_raw={}",
                    level.mu.to_bits(),
                    q.0,
                    mu.0
                ),
            ))
        })?;
        let exponent = div(Q32_31(diff), scale);
        if !exp_neg_defined(exponent) {
            return Err(Why::Range(refuse(
                "the exponent is outside exp_neg's range",
                format!(
                    "mu_bits={:#018x}, b_bits={:#018x}, drafted={drafted}, k={k}, exponent_raw={}",
                    level.mu.to_bits(),
                    level.scale.to_bits(),
                    exponent.0
                ),
            )));
        }
        let term = exp_neg(exponent);
        if term.0 <= 0 {
            return Err(Why::Range(refuse(
                "a probability is zero in Q32.31",
                format!(
                    "mu_bits={:#018x}, b_bits={:#018x}, drafted={drafted}, k={k}, exponent_raw={}",
                    level.mu.to_bits(),
                    level.scale.to_bits(),
                    exponent.0
                ),
            )));
        }
        w[k as usize] = term;
        sum = sum.checked_add(term.0).ok_or_else(|| {
            Why::Bad(refuse(
                "the normaliser does not fit in Q32.31",
                format!("drafted={drafted}, k={k}"),
            ))
        })?;
    }
    Ok((w, Q32_31(sum)))
}

/// `p(A)` for `A = 0..=drafted`, in Q32.31. The values sum to one within the
/// rounding of `div`.
pub fn distribution(level: Level, drafted: u32) -> Result<Vec<Q32_31>, OmError> {
    let (w, z) = weights(level, drafted).map_err(Why::into_error)?;
    let mut out = Vec::with_capacity(drafted as usize + 1);
    for k in 0..=drafted {
        let p = div(w[k as usize], z);
        if p.0 <= 0 {
            return Err(refuse(
                "a probability is zero in Q32.31",
                format!(
                    "mu_bits={:#018x}, b_bits={:#018x}, drafted={drafted}, k={k}",
                    level.mu.to_bits(),
                    level.scale.to_bits()
                ),
            ));
        }
        out.push(p);
    }
    Ok(out)
}

fn one(
    weights: &[Q32_31; 17],
    normaliser: Q32_31,
    accepted: u32,
    level: Level,
    drafted: u32,
) -> Result<Q32_31, Why> {
    let p = div(weights[accepted as usize], normaliser);
    if p.0 <= 0 {
        return Err(Why::Range(refuse(
            "a probability is zero in Q32.31",
            format!(
                "mu_bits={:#018x}, b_bits={:#018x}, drafted={drafted}, accepted={accepted}",
                level.mu.to_bits(),
                level.scale.to_bits()
            ),
        )));
    }
    Ok(p)
}

/// `(p, p')` of the outcome that occurred, under the state before and after
/// the law's update. Allocates nothing.
///
/// `Ok(None)` when either probability is below what Q32.31 holds (a small
/// scale after many predicted outcomes is the ordinary case): the observation
/// then carries no ratio and the receipt says so. It is not a refusal, because
/// the regulator must go on observing in exactly that state, and it is not a
/// zero or a clamped value. A bad input is still an error.
pub fn probabilities(
    before: Level,
    after: Level,
    drafted: u32,
    accepted: u32,
) -> Result<Option<(Q32_31, Q32_31)>, OmError> {
    if accepted > drafted {
        return Err(refuse(
            "accepted exceeds drafted",
            format!("drafted={drafted}, accepted={accepted}"),
        ));
    }
    let pair = (|| {
        let (earlier, z0) = weights(before, drafted)?;
        let (later, z1) = weights(after, drafted)?;
        Ok((
            one(&earlier, z0, accepted, before, drafted)?,
            one(&later, z1, accepted, after, drafted)?,
        ))
    })();
    match pair {
        Ok(pair) => Ok(Some(pair)),
        Err(Why::Range(_)) => Ok(None),
        Err(Why::Bad(e)) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// States and the script's `predictive` values (`surprise_retired_check.py`).
    /// The bound is absolute. It was measured, then stated: the worst gap on
    /// this list is under `2e-7`.
    const BOUND: f64 = 2e-7;

    struct Case {
        mu: f64,
        scale: f64,
        drafted: u32,
        accepted: u32,
        mu_after: f64,
        scale_after: f64,
        before: &'static [f64],
        at_after: f64,
    }

    fn cases() -> Vec<Case> {
        vec![
            Case {
                mu: 0.5,
                scale: 0.25,
                drafted: 8,
                accepted: 6,
                mu_after: 0.511_363_636_363_636_4,
                scale_after: 0.25,
                before: &[
                    0.036_918_841_451_010_605,
                    0.060_868_879_189_886_77,
                    0.100_355_815_844_042_7,
                    0.165_458_768_220_538_12,
                    0.272_795_390_589_043_6,
                    0.165_458_768_220_538_12,
                    0.100_355_815_844_042_7,
                    0.060_868_879_189_886_77,
                    0.036_918_841_451_010_605,
                ],
                at_after: 0.106_230_636_003_898_91,
            },
            Case {
                mu: 0.7,
                scale: 0.1,
                drafted: 8,
                accepted: 3,
                mu_after: 0.685_227_272_727_272_7,
                scale_after: 0.110_227_272_727_272_73,
                before: &[
                    0.000_611_274_610_209_094_6,
                    0.002_133_558_030_818_546,
                    0.007_446_849_247_203_666,
                    0.025_992_057_825_257_32,
                    0.090_721_195_980_327_82,
                    0.316_648_087_482_452_7,
                    0.406_584_192_473_032_46,
                    0.116_488_321_471_050_6,
                    0.033_374_462_879_647_87,
                ],
                at_after: 0.036_443_809_494_140_17,
            },
            Case {
                mu: 0.13,
                scale: 0.2,
                drafted: 4,
                accepted: 1,
                mu_after: 0.135_454_545_454_545_47,
                scale_after: 0.196_363_636_363_636_38,
                before: &[
                    0.405_929_423_880_104_94,
                    0.426_741_870_493_725_7,
                    0.122_263_592_917_542_45,
                    0.035_029_105_852_237_49,
                    0.010_036_006_856_389_397,
                ],
                at_after: 0.438_740_431_118_701_8,
            },
            Case {
                mu: 0.0,
                scale: 1.0,
                drafted: 1,
                accepted: 0,
                mu_after: 0.0,
                scale_after: 0.954_545_454_545_454_6,
                before: &[0.731_058_578_630_004_9, 0.268_941_421_369_995_1],
                at_after: 0.740_317_428_933_323_2,
            },
            Case {
                mu: 1.0,
                scale: 0.5,
                drafted: 16,
                accepted: 8,
                mu_after: 0.977_272_727_272_727_3,
                scale_after: 0.5,
                before: &[
                    0.018_059_175_959_144_712,
                    0.020_463_727_301_766_45,
                    0.023_188_440_935_978_032,
                    0.026_275_945_975_634_974,
                    0.029_774_547_535_158_27,
                    0.033_738_982_480_229_28,
                    0.038_231_275_805_520_56,
                    0.043_321_711_037_796_81,
                    0.049_089_929_846_687_516,
                    0.055_626_178_066_932_98,
                    0.063_032_717_626_564_93,
                    0.071_425_426_471_140_14,
                    0.080_935_611_515_410_79,
                    0.091_712_062_986_705_35,
                    0.103_923_382_300_952_51,
                    0.117_760_619_891_796_73,
                    0.133_440_264_262_58,
                ],
                at_after: 0.049_665_848_237_678_46,
            },
        ]
    }

    #[test]
    fn the_fixed_point_matches_the_script_and_sums_to_one() {
        let mut worst = 0.0f64;
        for case in cases() {
            let before = Level {
                mu: case.mu,
                scale: case.scale,
            };
            let got = distribution(before, case.drafted).unwrap();
            let mut sum = 0.0f64;
            for (k, want) in case.before.iter().enumerate() {
                let gap = (got[k].to_f64() - want).abs();
                worst = worst.max(gap);
                assert!(gap < BOUND, "k={k} gap={gap} bound={BOUND}");
                sum += got[k].to_f64();
            }
            assert!((sum - 1.0).abs() < BOUND, "sum={sum}");
            let (p, pp) = probabilities(
                before,
                Level {
                    mu: case.mu_after,
                    scale: case.scale_after,
                },
                case.drafted,
                case.accepted,
            )
            .unwrap()
            .expect("in range");
            let gap = (p.to_f64() - case.before[case.accepted as usize]).abs();
            let gap_after = (pp.to_f64() - case.at_after).abs();
            worst = worst.max(gap).max(gap_after);
            assert!(gap < BOUND && gap_after < BOUND, "{gap} {gap_after}");
        }
        assert!(worst < BOUND, "worst {worst}");
    }

    #[test]
    fn a_small_scale_gives_no_pair_and_a_bad_input_is_still_an_error() {
        let tight = Level {
            mu: 0.5,
            scale: 0.01,
        };
        assert_eq!(probabilities(tight, tight, 8, 4).unwrap(), None);
        let wide = Level {
            mu: 0.5,
            scale: 0.25,
        };
        assert_eq!(probabilities(wide, tight, 8, 4).unwrap(), None);
        assert!(probabilities(wide, wide, 8, 4).unwrap().is_some());
        assert!(probabilities(wide, wide, 8, 9).is_err());
        assert!(probabilities(wide, wide, 17, 4).is_err());
    }

    #[test]
    fn an_exponent_past_exp_neg_is_refused_with_its_inputs() {
        let err = distribution(
            Level {
                mu: 0.5,
                scale: 0.01,
            },
            8,
        )
        .unwrap_err();
        let text = err.to_string();
        assert!(
            text.contains("outside exp_neg's range")
                && text.contains(&format!("mu_bits={:#018x}", 0.5f64.to_bits()))
                && text.contains(&format!("b_bits={:#018x}", 0.01f64.to_bits()))
                && text.contains("drafted=8")
                && text.contains("k="),
            "{text}"
        );
    }
}
