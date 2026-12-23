//! The regulator's belief about a stream's per-token acceptance probability,
//! and the expected information gain of a draft under it.
//!
//! Provenance: written in this repository (packet J-10e, ONE_MIND.md §3.6.2,
//! amendment "FEP audit against the literature", 2026-12-21). The literature
//! it follows is cited there: Da Costa et al. 2020 (discrete-state active
//! inference, conjugate Dirichlet learning and the novelty term), Kulhavý and
//! Zarrop 1993 (stabilised forgetting).
//!
//! Generative model (§3.6.2 (0), POSTULATE G). A drafted step of length `L`
//! observes `N` accepted tokens: positions are Bernoulli(`a`) until the first
//! rejection, capped at `L`. So `P(N = n | a) = a^n (1 − a)` for `n < L` and
//! `a^L` for `n = L`. The sufficient statistics of a step are `N` successes
//! and `[N < L]` failures. The tokens drafted after a rejection are not
//! trials; the accepted share `N / L` that the holding governor reads is not
//! an estimate of `a` (it is the owner's κ for the drift ledger, and stays
//! that).
//!
//! Perception. The belief is `Beta(α, β)`. One step is two exact moves:
//! - stabilised forgetting toward the prior `Beta(1, 1)`: the geometric
//!   mixture `q ∝ p^λ · p₀^(1−λ)`, which for Beta is `α ← α₀ + λ(α − α₀)`,
//!   with `λ = 1 − ρ_slow` (the holding governor's slow leak);
//! - Bayes with the step's likelihood: `α += N`, `β += [N < L]`.
//!
//! The update is conjugate, so the posterior is exact and the variational
//! free energy of the step, `F = KL(q ‖ p(a | N)) − ln p(N)`, is at its
//! minimum `−ln p(N)` with the KL term zero. [`AcceptanceBelief::surprise`]
//! is that minimum.
//!
//! Novelty (the epistemic term of the expected free energy, §3.6.2 (2)).
//! `I_L = I(a; N_L) = H[N_L] − E_a H(N_L | a)`, in closed form under the
//! Beta: `P(N = n)` is a ratio of Beta functions and `E[ln P(n | a)]` is a
//! sum of digamma differences. `I_0 = 0` exactly. Fixed point throughout:
//! digamma is the recurrence `ψ(x) = ψ(x + 1) − 1/x` up to 8 and the
//! asymptotic series to `x⁻⁶` there, with `ln` from [`om_fixed::cordic::ln`].

use crate::holding::RHO_SLOW;
use crate::ir::regulator::MAX_DRAFTS;
use om_fixed::cordic::{self, LnRefusal};
use om_ir::q32::Q32_31;

/// Scale of the internal products, `2^62`.
const WIDE_SHIFT: u32 = 62;
const WIDE: i128 = 1i128 << WIDE_SHIFT;

/// `α₀ = β₀ = 1`, the uniform prior. Declared in the amendment, not fitted.
pub const PRIOR: Q32_31 = Q32_31::ONE;

/// `λ = 1 − ρ_slow`: how much of the last posterior a step keeps.
pub const KEEP: Q32_31 = Q32_31(Q32_31::ONE.0 - RHO_SLOW.0);

/// Why the belief refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BeliefRefusal {
    /// More accepted than drafted.
    AcceptedOverDrafted { accepted: u8, drafted: u8 },
    /// A draft longer than [`MAX_DRAFTS`].
    DraftTooLong { length: u8 },
    /// `ln` was given a non-positive argument.
    Ln { raw: i64 },
    /// A value does not fit. Not clamped.
    Overflow { term: &'static str },
    /// A starting belief with a parameter below one.
    BelowPrior { alpha: i64, beta: i64 },
}

impl std::fmt::Display for BeliefRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let site = "regulator.belief";
        match *self {
            BeliefRefusal::AcceptedOverDrafted { accepted, drafted } => {
                write!(f, "{site}: accepted {accepted} is over drafted {drafted}")
            }
            BeliefRefusal::DraftTooLong { length } => {
                write!(f, "{site}: draft length {length} is above {MAX_DRAFTS}")
            }
            BeliefRefusal::Ln { raw } => {
                write!(f, "{site}: the argument of ln is not positive (raw={raw})")
            }
            BeliefRefusal::Overflow { term } => write!(f, "{site}: the {term} term overflows"),
            BeliefRefusal::BelowPrior { alpha, beta } => write!(
                f,
                "{site}: a starting belief is below Beta(1, 1) (alpha_raw={alpha}, beta_raw={beta})"
            ),
        }
    }
}

impl std::error::Error for BeliefRefusal {}

/// `Beta(α, β)` over the acceptance of one (sequence, key).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcceptanceBelief {
    alpha: Q32_31,
    beta: Q32_31,
    steps: u64,
}

impl Default for AcceptanceBelief {
    fn default() -> Self {
        AcceptanceBelief::prior()
    }
}

/// `round(x · y / 2^s)`, half away from zero.
fn round_shift(prod: i128, s: u32) -> i128 {
    let neg = prod < 0;
    let az = if neg { -prod } else { prod };
    let mag = (az + (1i128 << (s - 1))) >> s;
    if neg {
        -mag
    } else {
        mag
    }
}

/// `round(num / den · 2^62)`, half away from zero, for `den > 0`. Both are
/// Q32.31 values held at `2^62` (their low 31 bits are zero: sums of `α`,
/// `β` and whole numbers), so they are narrowed exactly before the divide
/// and the shifted numerator stays below `2^127`.
fn ratio_wide(num: i128, den: i128) -> i128 {
    let neg = num < 0;
    let an = (if neg { -num } else { num }) >> 31;
    let den = den >> 31;
    let q = ((an << WIDE_SHIFT) + den / 2) / den;
    if neg {
        -q
    } else {
        q
    }
}

/// `round(x · y / 2^62)` for `|x| ≤ 2^62` and `|y| < 2^72`: `y` drops to
/// `2^52` first so the product stays inside `i128`.
fn mul_wide(x: i128, y: i128) -> i128 {
    round_shift(x * round_shift(y, 10), WIDE_SHIFT - 10)
}

/// Q32.31 raw to the `2^62` scale.
fn widen(x: Q32_31) -> i128 {
    i128::from(x.0) << (WIDE_SHIFT - 31)
}

/// The `2^62` scale to Q32.31, rounded.
fn narrow(x: i128, term: &'static str) -> Result<Q32_31, BeliefRefusal> {
    i64::try_from(round_shift(x, WIDE_SHIFT - 31))
        .map(Q32_31)
        .map_err(|_| BeliefRefusal::Overflow { term })
}

/// `ln` of a `2^62`-scale positive value, returned at `2^62`. A value below
/// one is first shifted up to `[1, 2)` so its bits are not lost to Q32.31,
/// and `s·ln 2` is taken off: `ln x = ln(x·2^s) − s·ln 2`.
fn ln_wide(x: i128) -> Result<i128, BeliefRefusal> {
    if x <= 0 {
        return Err(BeliefRefusal::Ln {
            raw: i64::try_from(x).unwrap_or(i64::MIN),
        });
    }
    let shift = if x < WIDE {
        (x.leading_zeros() - (127 - WIDE_SHIFT)) as i128
    } else {
        0
    };
    let q = narrow(x << shift, "ln argument")?;
    let ln = cordic::ln(q)
        .map(widen)
        .map_err(|LnRefusal::NonPositive { raw }| BeliefRefusal::Ln { raw })?;
    Ok(ln - shift * (cordic::LN2_60 << 2))
}

/// `ψ(x)` at `2^62` for `x ≥ 1` given at `2^62`.
fn digamma_wide(x: i128) -> Result<i128, BeliefRefusal> {
    let eight = 8 * WIDE;
    let mut y = x;
    let mut acc: i128 = 0;
    while y < eight {
        acc -= ratio_wide(WIDE, y);
        y += WIDE;
    }
    let inv = ratio_wide(WIDE, y);
    let inv2 = round_shift(inv * inv, WIDE_SHIFT);
    let inv4 = round_shift(inv2 * inv2, WIDE_SHIFT);
    let inv6 = round_shift(inv4 * inv2, WIDE_SHIFT);
    let series = ln_wide(y)? - inv / 2 - (inv2 + 6) / 12 + (inv4 + 60) / 120 - (inv6 + 126) / 252;
    Ok(acc + series)
}

impl AcceptanceBelief {
    /// `Beta(1, 1)`, before any drafted step.
    pub const fn prior() -> AcceptanceBelief {
        AcceptanceBelief {
            alpha: PRIOR,
            beta: PRIOR,
            steps: 0,
        }
    }

    pub fn alpha(&self) -> Q32_31 {
        self.alpha
    }
    pub fn beta(&self) -> Q32_31 {
        self.beta
    }
    /// Drafted steps observed.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// The posterior mean `α / (α + β)`, Q32.31.
    pub fn mean(&self) -> Q32_31 {
        let a = i128::from(self.alpha.0);
        let s = a + i128::from(self.beta.0);
        Q32_31(((a << 31) + s / 2).div_euclid(s) as i64)
    }

    fn check(drafted: u8, accepted: u8) -> Result<(), BeliefRefusal> {
        if drafted > MAX_DRAFTS {
            return Err(BeliefRefusal::DraftTooLong { length: drafted });
        }
        if accepted > drafted {
            return Err(BeliefRefusal::AcceptedOverDrafted { accepted, drafted });
        }
        Ok(())
    }

    /// `Beta(α, β)` with no step observed: a stream's starting belief when
    /// it is not the uniform prior (packet J-11, `learning.rs`). Refuses a
    /// parameter below one, where the digamma recurrence is not defined.
    pub fn starting_at(alpha: Q32_31, beta: Q32_31) -> Result<AcceptanceBelief, BeliefRefusal> {
        if alpha < PRIOR || beta < PRIOR {
            return Err(BeliefRefusal::BelowPrior {
                alpha: alpha.0,
                beta: beta.0,
            });
        }
        Ok(AcceptanceBelief {
            alpha,
            beta,
            steps: 0,
        })
    }

    /// One drafted step: forget toward the prior, then the exact Bayes
    /// update. A step that drafts nothing observes no trial and leaves the
    /// belief as it was. Refuses before any state changes.
    pub fn observe(&mut self, drafted: u8, accepted: u8) -> Result<(), BeliefRefusal> {
        self.observe_toward((PRIOR, PRIOR), KEEP, drafted, accepted)
    }

    /// [`AcceptanceBelief::observe`] with the point the forgetting pulls
    /// toward and the share kept stated by the caller (packet J-11): the
    /// same geometric mixture, `α ← a₀ + λ(α − a₀)`, then the same Bayes
    /// step. `anchor = (1, 1)` and `keep = KEEP` is `observe` exactly.
    pub fn observe_toward(
        &mut self,
        anchor: (Q32_31, Q32_31),
        keep: Q32_31,
        drafted: u8,
        accepted: u8,
    ) -> Result<(), BeliefRefusal> {
        Self::check(drafted, accepted)?;
        if drafted == 0 {
            return Ok(());
        }
        let kept = |x: Q32_31, x0: Q32_31| -> i64 {
            let gap = i128::from(x.0 - x0.0) * i128::from(keep.0);
            x0.0 + round_shift(gap, 31) as i64
        };
        let success = i64::from(accepted) << 31;
        let failure = if accepted < drafted { Q32_31::ONE.0 } else { 0 };
        let alpha = kept(self.alpha, anchor.0)
            .checked_add(success)
            .ok_or(BeliefRefusal::Overflow { term: "alpha" })?;
        let beta = kept(self.beta, anchor.1)
            .checked_add(failure)
            .ok_or(BeliefRefusal::Overflow { term: "beta" })?;
        self.alpha = Q32_31(alpha);
        self.beta = Q32_31(beta);
        self.steps += 1;
        Ok(())
    }

    /// The posterior predictive `P(N = n)` for `n = 0..=L`, at `2^62`.
    fn predictive(&self, length: u8) -> [i128; MAX_DRAFTS as usize + 1] {
        let a = widen(self.alpha);
        let b = widen(self.beta);
        let mut out = [0i128; MAX_DRAFTS as usize + 1];
        // r_n = Π_{j<n} (α + j) / (α + β + j), so r_n = E[a^n].
        let mut r = WIDE;
        for (n, slot) in out.iter_mut().enumerate().take(usize::from(length)) {
            let j = (n as i128) * WIDE;
            let total = a + b + j;
            // n < L: E[a^n (1 − a)] = r_n · β / (α + β + n).
            *slot = round_shift(r * ratio_wide(b, total), WIDE_SHIFT);
            r = round_shift(r * ratio_wide(a + j, total), WIDE_SHIFT);
        }
        out[usize::from(length)] = r;
        out
    }

    /// The posterior predictive `E[N_L] = Σ_{i=1..L} E[a^i]`, Q32.31. Not the
    /// plug-in `Σ (E a)^i`, which is below it (Jensen).
    pub fn expected_accepted(&self, length: u8) -> Result<Q32_31, BeliefRefusal> {
        Self::check(length, 0)?;
        let a = widen(self.alpha);
        let b = widen(self.beta);
        let mut r = WIDE;
        let mut sum = 0i128;
        for n in 0..usize::from(length) {
            let j = (n as i128) * WIDE;
            r = round_shift(r * ratio_wide(a + j, a + b + j), WIDE_SHIFT);
            sum += r;
        }
        narrow(sum, "expected accepted")
    }

    /// `−ln P(N = accepted)` under the belief before the step: the variational
    /// free energy of the step at its minimum. Nats, Q32.31. Held to the
    /// reference's bound up to 22 nats (`P ≥ 2^-32`); above that the
    /// predictive has fewer bits and the value is coarser. A predictive that
    /// rounds to zero is refused by name.
    pub fn surprise(&self, drafted: u8, accepted: u8) -> Result<Q32_31, BeliefRefusal> {
        Self::check(drafted, accepted)?;
        if drafted == 0 {
            return Ok(Q32_31::ZERO);
        }
        let p = self.predictive(drafted)[usize::from(accepted)];
        narrow(-ln_wide(p)?, "surprise")
    }

    /// `I(a; N_L)` in Q32.31 nats: the expected information a draft of `L`
    /// gains about the acceptance. `I_0 = 0` exactly.
    pub fn information_gain(&self, length: u8) -> Result<Q32_31, BeliefRefusal> {
        Self::check(length, 0)?;
        if length == 0 {
            return Ok(Q32_31::ZERO);
        }
        let a = widen(self.alpha);
        let b = widen(self.beta);
        let l = i128::from(length);
        let p = self.predictive(length);
        // E_a[ln P(n | a)], weighted by P(n), summed: −E_a H(N | a).
        let psi_b1 = digamma_wide(b + WIDE)?;
        let mut neg_cond = 0i128;
        let mut entropy = 0i128;
        for (n, &w) in p.iter().enumerate().take(usize::from(length) + 1) {
            if w <= 0 {
                continue;
            }
            let ni = n as i128;
            let e = if (n as i128) < l {
                let total = digamma_wide(a + b + (ni + 1) * WIDE)?;
                let head = if n == 0 {
                    0
                } else {
                    ni * (digamma_wide(a + ni * WIDE)? - total)
                };
                head + psi_b1 - total
            } else {
                l * (digamma_wide(a + l * WIDE)? - digamma_wide(a + b + l * WIDE)?)
            };
            neg_cond += mul_wide(w, e);
            entropy -= mul_wide(w, ln_wide(w)?);
        }
        let i = entropy + neg_cond;
        // Mutual information is not negative; rounding can leave a few ulps
        // below zero at a point-mass-like belief. Larger is a defect.
        let floor = -(1i128 << 40);
        if i < floor {
            return Err(BeliefRefusal::Overflow {
                term: "information gain below zero",
            });
        }
        narrow(i.max(0), "information gain")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::process::Command;

    /// Absolute bound against `scripts/verify/belief_refs.py`, stated before
    /// the grid was read. `ln` is good to about 1e-9 and each `I` sums at most
    /// 17 terms with factors up to 16.
    const BOUND: f64 = 1e-7;

    fn reference() -> String {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let out = Command::new("python3")
            .arg("-I")
            .arg("-B")
            .arg(root.join("scripts/verify/belief_refs.py"))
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

    fn at(alpha: i64, beta: i64) -> AcceptanceBelief {
        AcceptanceBelief {
            alpha: Q32_31(alpha),
            beta: Q32_31(beta),
            steps: 1,
        }
    }

    #[test]
    fn the_update_is_the_conjugate_one_with_forgetting() {
        let mut b = AcceptanceBelief::prior();
        // A rejection at the first token: one failure, no success.
        b.observe(16, 0).unwrap();
        assert_eq!((b.alpha, b.beta), (Q32_31::ONE, Q32_31(2 * Q32_31::ONE.0)));
        // A full acceptance: L successes, no failure. β forgets toward 1.
        b.observe(4, 4).unwrap();
        assert_eq!(b.alpha.0, Q32_31::ONE.0 + 4 * Q32_31::ONE.0);
        assert_eq!(b.beta.0, Q32_31::ONE.0 + KEEP.0);
        // Nothing drafted: nothing observed.
        let before = b;
        b.observe(0, 0).unwrap();
        assert_eq!(b, before);
        assert_eq!(b.steps(), 2);
    }

    /// The share `N / L` is not an estimate of `a`; the belief's mean is.
    #[test]
    fn the_mean_tracks_a_where_the_share_does_not() {
        // a = 0.8, L = 16, the accepted counts of a fixed pattern whose
        // first-rejection rate is 0.2: N = 4, 4, 4, 4, 16 (four rejections
        // after 4 successes, one full draft). Trials 5,5,5,5,16 = 36, of which
        // 4 failures: MLE 32/36 = 0.89.
        let mut b = AcceptanceBelief::prior();
        let mut share_sum = 0u32;
        for _ in 0..40 {
            for n in [4u8, 4, 4, 4, 16] {
                b.observe(16, n).unwrap();
                share_sum += u32::from(n);
            }
        }
        let share = f64::from(share_sum) / (200.0 * 16.0);
        let mean = b.mean().to_f64();
        assert!(share < 0.41, "share {share}");
        assert!((mean - 32.0 / 36.0).abs() < 0.02, "mean {mean}");
    }

    #[test]
    fn refusals_are_named() {
        let mut b = AcceptanceBelief::prior();
        let e = b.observe(3, 4).unwrap_err();
        assert!(
            e.to_string().contains("accepted 4 is over drafted 3"),
            "{e}"
        );
        let e = b.observe(17, 0).unwrap_err();
        assert!(e.to_string().contains("above 16"), "{e}");
        let e = b.information_gain(17).unwrap_err();
        assert!(e.to_string().contains("above 16"), "{e}");
        assert_eq!(b, AcceptanceBelief::prior(), "a refusal changes nothing");
        assert_eq!(b.information_gain(0).unwrap().0, 0);
    }

    #[test]
    fn grid_matches_the_reference_and_does_not_decrease_in_l() {
        let text = reference();
        let (mut worst_i, mut worst_e, mut worst_s, mut rows) = (0f64, 0f64, 0f64, 0u32);
        for line in text.lines() {
            let mut p = line.split_whitespace();
            let tag = p.next().unwrap();
            let alpha: i64 = p.next().unwrap().parse().unwrap();
            let beta: i64 = p.next().unwrap().parse().unwrap();
            let length: u8 = p.next().unwrap().parse().unwrap();
            let b = at(alpha, beta);
            match tag {
                "IG" => {
                    let want: f64 = p.next().unwrap().parse().unwrap();
                    let got = b.information_gain(length).unwrap();
                    assert_eq!(got, b.information_gain(length).unwrap(), "bit-exact");
                    if length > 0 {
                        let prev = b.information_gain(length - 1).unwrap();
                        assert!(prev.0 <= got.0, "I fell in L at {alpha} {beta} {length}");
                    }
                    worst_i = worst_i.max((got.to_f64() - want).abs());
                }
                "EN" => {
                    let want: f64 = p.next().unwrap().parse().unwrap();
                    let got = b.expected_accepted(length).unwrap().to_f64();
                    worst_e = worst_e.max((got - want).abs());
                }
                "SU" => {
                    let n: u8 = p.next().unwrap().parse().unwrap();
                    let want: f64 = p.next().unwrap().parse().unwrap();
                    let got = b.surprise(length, n).unwrap().to_f64();
                    worst_s = worst_s.max((got - want).abs());
                }
                other => panic!("unexpected reference line {other}"),
            }
            rows += 1;
        }
        assert!(rows > 300, "the reference printed {rows} rows");
        println!(
            "I worst {worst_i}, E[N] worst {worst_e}, surprise worst {worst_s} (bound {BOUND})"
        );
        assert!(worst_i < BOUND, "I worst {worst_i}");
        assert!(worst_e < BOUND, "E[N] worst {worst_e}");
        assert!(worst_s < BOUND, "surprise worst {worst_s}");
    }
}
