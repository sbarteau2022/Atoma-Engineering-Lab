//! Part K as a fixed-size recurrence.
//!
//! Provenance: written in this repository (packet P6-02, ONE_MIND.md §3.7.1
//! Part K). It is not a port of `orchestrator/src/toroidal_attention.rs` of
//! `sbarteau2022/atoma-rust-runtime` at `d31b11f6fe` (record IR-D-TORUS-01,
//! `evidence/intake/torus-attn/AUDIT.txt`); that file's rank-5 weight is not
//! carried.
//!
//! `k(Δ) = (1 + cos Δ)^n` is the inner product of a feature map of length
//! `2n + 1` (K1, K2). A key of weight `w ≥ 0` contributes `w (ε + k(Δ))`
//! (K4). The running sums are multiplied by `1 − ρ` before the new key is
//! added. `ρ = 0` is the exact sum the check script computes; it is an
//! argument, not a default.

use crate::checked;
use om_fixed::cordic::{cos, sin};
use om_ir::q32::Q32_31;

/// Why a call was refused. The name is the cause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refuse {
    /// `n` was 0 or above [`MAX_DEGREE`], or the state was built for another
    /// kernel than the one passed.
    Degree,
    /// `ε` was not finite and strictly positive. K4 needs that for `Z > 0`.
    Floor,
    /// `ρ` was not finite and inside `[0, 1)`.
    Leak,
    /// `ρ` is above zero and `1 − ρ` rounds to 1 in Q32.31: no leak would be
    /// applied.
    LeakBelowUnit,
    /// A phase, a weight or a value was not finite, or a weight was negative.
    Input,
    /// No positive weight has been stored, so there is no readout.
    /// [`RunningQ::readout_q`] also returns this when the rounded normaliser
    /// is not positive.
    Empty,
    /// A Q32.31 value, product or sum left the representable range. The
    /// state is unchanged. Nothing is clamped.
    Overflow,
}

/// Largest degree accepted. K1 is checked to this degree and no further.
pub const MAX_DEGREE: u32 = 32;

/// The kernel parameters. Construct only with [`Kernel::new`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kernel {
    n: u32,
    eps: f64,
    leak: f64,
}

impl Kernel {
    /// `1 ≤ n ≤ MAX_DEGREE`, `ε > 0`, `ρ` in `[0, 1)`. Anything else is a
    /// refusal.
    pub fn new(n: u32, eps: f64, leak: f64) -> Result<Self, Refuse> {
        if n == 0 || n > MAX_DEGREE {
            return Err(Refuse::Degree);
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(Refuse::Floor);
        }
        if !leak.is_finite() || !(0.0..1.0).contains(&leak) {
            return Err(Refuse::Leak);
        }
        Ok(Self { n, eps, leak })
    }

    pub fn degree(self) -> u32 {
        self.n
    }

    pub fn floor(self) -> f64 {
        self.eps
    }

    pub fn leak(self) -> f64 {
        self.leak
    }

    pub fn start(self) -> Running {
        let width = 2 * self.n as usize + 1;
        Running {
            kernel: self,
            n: self.n,
            z: vec![0.0; width],
            s: vec![0.0; width],
            w: 0.0,
            wv: 0.0,
        }
    }

    pub fn start_q(self) -> RunningQ {
        let width = 2 * self.n as usize + 1;
        RunningQ {
            kernel: self,
            n: self.n,
            z: vec![Q32_31::ZERO; width],
            s: vec![Q32_31::ZERO; width],
            w: Q32_31::ZERO,
            wv: Q32_31::ZERO,
        }
    }
}

/// f64 running state. Its length is fixed by the degree.
#[derive(Clone, Debug, PartialEq)]
pub struct Running {
    kernel: Kernel,
    n: u32,
    z: Vec<f64>,
    s: Vec<f64>,
    w: f64,
    wv: f64,
}

impl Running {
    /// `2(2n+1) + 2`. It does not depend on how many keys have been pushed.
    pub fn slots(&self) -> usize {
        self.z.len() + self.s.len() + 2
    }

    /// Leak, then add the key. The arguments are checked; the sums are not
    /// checked for staying finite.
    pub fn push(
        &mut self,
        kernel: Kernel,
        weight: f64,
        phase: f64,
        value: f64,
    ) -> Result<(), Refuse> {
        if kernel != self.kernel {
            return Err(Refuse::Degree);
        }
        if !weight.is_finite() || weight < 0.0 || !phase.is_finite() || !value.is_finite() {
            return Err(Refuse::Input);
        }
        let keep = 1.0 - kernel.leak;
        for x in &mut self.z {
            *x *= keep;
        }
        for x in &mut self.s {
            *x *= keep;
        }
        self.w *= keep;
        self.wv *= keep;
        let f = phi(self.n, phase)?;
        for ((z, s), fi) in self.z.iter_mut().zip(self.s.iter_mut()).zip(&f) {
            *z += weight * fi;
            *s += weight * fi * value;
        }
        self.w += weight;
        self.wv += weight * value;
        Ok(())
    }

    /// Normalised readout at `phase`. `None` is not used: an empty state is [`Refuse::Empty`].
    pub fn readout(&self, kernel: Kernel, phase: f64) -> Result<f64, Refuse> {
        if kernel != self.kernel {
            return Err(Refuse::Degree);
        }
        if !phase.is_finite() {
            return Err(Refuse::Input);
        }
        if self.w <= 0.0 {
            return Err(Refuse::Empty);
        }
        let q = phi(self.n, phase)?;
        let mut z = kernel.eps * self.w;
        let mut num = kernel.eps * self.wv;
        for ((qi, zi), si) in q.iter().zip(&self.z).zip(&self.s) {
            z += qi * zi;
            num += qi * si;
        }
        Ok(num / z)
    }
}

/// The same recurrence in Q32.31, using [`om_fixed`] `sin` and `cos`.
///
/// **T3 state bound** (§3.7.9 T3).  The accumulator
/// count is `2 · (2n + 1) + 2` (vectors `z` and `s` of length `2n+1`, plus
/// scalars `w` and `wv`).  With all key weights in `[0, W_max]`, all stored
/// values in `[-V_max, V_max]`, and leak `ρ = 0` over `N` tokens, each
/// accumulator satisfies:
///
/// ```text
/// |z_i|  ≤  N · W_max · sqrt(c_max)
/// |s_i|  ≤  N · W_max · V_max · sqrt(c_max)
/// 0  ≤  w  ≤  N · W_max
/// |wv|  ≤  N · W_max · V_max
/// ```
///
/// where `c_max = max_m c_m(n)` is the largest coefficient from [`coeffs`].
/// At `ρ > 0` the geometric decay replaces `N` by `1/ρ`.
/// All these values must fit in Q32.31, whose range is `[−2^32, 2^32)`;
/// inputs outside Q32.31 are refused with [`Refuse::Overflow`] before the
/// state is modified.
#[derive(Clone, Debug, PartialEq)]
pub struct RunningQ {
    kernel: Kernel,
    n: u32,
    z: Vec<Q32_31>,
    s: Vec<Q32_31>,
    w: Q32_31,
    wv: Q32_31,
}

impl RunningQ {
    pub fn slots(&self) -> usize {
        self.z.len() + self.s.len() + 2
    }

    /// State word `z`. Packet T-B reads it into the vector file.
    pub fn z(&self) -> &[Q32_31] {
        &self.z
    }

    /// State word `s`.
    pub fn s(&self) -> &[Q32_31] {
        &self.s
    }

    /// State word `w`, the leaked sum of weights.
    pub fn weight_sum(&self) -> Q32_31 {
        self.w
    }

    /// State word `wv`, the leaked sum of weight times value.
    pub fn value_sum(&self) -> Q32_31 {
        self.wv
    }

    /// Leak, then add the key. Every product and sum is checked. On
    /// [`Refuse::Overflow`] the state is the one before the call.
    pub fn push(
        &mut self,
        kernel: Kernel,
        weight: f64,
        phase: f64,
        value: f64,
    ) -> Result<(), Refuse> {
        if kernel != self.kernel {
            return Err(Refuse::Degree);
        }
        if !weight.is_finite() || weight < 0.0 || !phase.is_finite() || !value.is_finite() {
            return Err(Refuse::Input);
        }
        let keep = q(1.0 - kernel.leak)?;
        if kernel.leak > 0.0 && keep == Q32_31::ONE {
            return Err(Refuse::LeakBelowUnit);
        }
        let wq = q(weight)?;
        let vq = q(value)?;
        let f = phi_q(self.n, phase)?;
        let mut z = Vec::with_capacity(self.z.len());
        let mut s = Vec::with_capacity(self.s.len());
        for ((zi, si), fi) in self.z.iter().zip(&self.s).zip(&f) {
            let wf = mul(wq, *fi)?;
            z.push(add(mul(*zi, keep)?, wf)?);
            s.push(add(mul(*si, keep)?, mul(wf, vq)?)?);
        }
        let w = add(mul(self.w, keep)?, wq)?;
        let wv = add(mul(self.wv, keep)?, mul(wq, vq)?)?;
        self.z = z;
        self.s = s;
        self.w = w;
        self.wv = wv;
        Ok(())
    }

    /// The readout as a Q32.31 word, before it is widened to `f64`.
    ///
    /// Packet T-B pins this raw word. [`Self::readout`] is that word as `f64`.
    pub fn readout_q(&self, kernel: Kernel, phase: f64) -> Result<Q32_31, Refuse> {
        if kernel != self.kernel {
            return Err(Refuse::Degree);
        }
        if !phase.is_finite() {
            return Err(Refuse::Input);
        }
        if self.w.0 <= 0 {
            return Err(Refuse::Empty);
        }
        let query = phi_q(self.n, phase)?;
        let eps = q(kernel.eps)?;
        let mut z = mul(eps, self.w)?;
        let mut num = mul(eps, self.wv)?;
        for ((qi, zi), si) in query.iter().zip(&self.z).zip(&self.s) {
            z = add(z, mul(*qi, *zi)?)?;
            num = add(num, mul(*qi, *si)?)?;
        }
        if z.0 <= 0 {
            return Err(Refuse::Empty);
        }
        // K4 keeps the exact quotient inside the hull of the values. The sums
        // here are cut a product at a time, so this one can leave it (§3.7.12).
        Ok(om_fixed::cordic::div(num, z))
    }

    pub fn readout(&self, kernel: Kernel, phase: f64) -> Result<f64, Refuse> {
        Ok(self.readout_q(kernel, phase)?.to_f64())
    }
}

/// Q32.31 holds magnitudes below `2^32`. Outside that is a refusal, not a clamp.
pub(crate) fn q(x: f64) -> Result<Q32_31, Refuse> {
    checked::q(x).ok_or(Refuse::Overflow)
}

fn add(a: Q32_31, b: Q32_31) -> Result<Q32_31, Refuse> {
    checked::add(a, b).ok_or(Refuse::Overflow)
}

/// The product, shifted by 31 bits as [`om_fixed::cordic::mul`] does, checked.
fn mul(a: Q32_31, b: Q32_31) -> Result<Q32_31, Refuse> {
    checked::mul(a, b).ok_or(Refuse::Overflow)
}

/// `C(n, k)` by the multiplicative formula. Exact for `n ≤ 64`, which is the
/// `2n` of the greatest degree.
fn binom(n: u32, k: u32) -> u64 {
    let k = k.min(n - k);
    let mut c = 1u128;
    for i in 0..k {
        c = c * (u128::from(n - i)) / u128::from(i + 1);
    }
    // C(64, 32) is below 2^61, so every value up to n = 64 fits.
    c as u64
}

/// `c_0 .. c_n` of K1. `c_0 = C(2n,n) / 2^n`, `c_m = 2 C(2n, n−m) / 2^n`.
/// Refused above [`MAX_DEGREE`], where the binomials leave a `u64`.
pub fn coeffs(n: u32) -> Result<Vec<f64>, Refuse> {
    if n > MAX_DEGREE {
        return Err(Refuse::Degree);
    }
    let scale = (1u64 << n) as f64;
    let mut c = Vec::with_capacity(n as usize + 1);
    c.push(binom(2 * n, n) as f64 / scale);
    for m in 1..=n {
        c.push(2.0 * binom(2 * n, n - m) as f64 / scale);
    }
    Ok(c)
}

/// `(1 + cos Δ)^n`.
pub fn kernel_value(n: u32, delta: f64) -> f64 {
    (1.0 + delta.cos()).powi(n as i32)
}

/// Feature map of length `2n + 1`. Refused as [`coeffs`] is.
pub fn phi(n: u32, theta: f64) -> Result<Vec<f64>, Refuse> {
    let c = coeffs(n)?;
    let mut f = Vec::with_capacity(2 * n as usize + 1);
    f.push(c[0].sqrt());
    for (m, coeff) in c.iter().enumerate().skip(1) {
        let s = coeff.sqrt();
        let mt = m as f64 * theta;
        f.push(s * mt.cos());
        f.push(s * mt.sin());
    }
    Ok(f)
}

fn phi_q(n: u32, theta: f64) -> Result<Vec<Q32_31>, Refuse> {
    let c = coeffs(n)?;
    let t = q(theta)?;
    let mut f = Vec::with_capacity(2 * n as usize + 1);
    f.push(q(c[0].sqrt())?);
    for m in 1..=n {
        let s = q(c[m as usize].sqrt())?;
        let ang = mul(q(f64::from(m))?, t)?;
        f.push(mul(s, cos(ang))?);
        f.push(mul(s, sin(ang))?);
    }
    Ok(f)
}

/// Direct prefix sum, the check script's `Zd` and `Nd` at the last index.
///
/// Refuses an empty prefix and slices of different lengths.
pub fn direct(
    n: u32,
    eps: f64,
    phases: &[f64],
    weights: &[f64],
    values: &[f64],
) -> Result<(f64, f64), Refuse> {
    let Some(last) = phases.last().copied() else {
        return Err(Refuse::Empty);
    };
    if weights.len() != phases.len() || values.len() != phases.len() {
        return Err(Refuse::Input);
    }
    let mut z = 0.0;
    let mut num = 0.0;
    for ((phase, weight), value) in phases.iter().zip(weights).zip(values) {
        let a = weight * (eps + kernel_value(n, last - phase));
        z += a;
        num += a * value;
    }
    Ok((z, num))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    /// The source formula, lines 773–797 of the sandboxed file, reduced to one
    /// phase: `3/2 + ρ (2 cos Δ + ½ cos 2Δ)`. Not the rebuilt kernel.
    fn coded_rank5(rho: f64, delta: f64) -> f64 {
        1.5 + rho * (2.0 * delta.cos() + 0.5 * (2.0 * delta).cos())
    }

    #[test]
    fn refusals_name_the_cause() {
        assert_eq!(Kernel::new(0, 1e-3, 0.0), Err(Refuse::Degree));
        assert_eq!(Kernel::new(1, 0.0, 0.0), Err(Refuse::Floor));
        assert_eq!(Kernel::new(1, -1.0, 0.0), Err(Refuse::Floor));
        assert_eq!(Kernel::new(1, f64::NAN, 0.0), Err(Refuse::Floor));
        assert_eq!(Kernel::new(1, 1e-3, 1.0), Err(Refuse::Leak));
        assert_eq!(Kernel::new(1, 1e-3, -0.1), Err(Refuse::Leak));
        let k = Kernel::new(1, 1e-3, 0.0).unwrap();
        let mut s = k.start();
        assert_eq!(s.push(k, -1.0, 0.0, 0.0), Err(Refuse::Input));
        assert_eq!(s.push(k, f64::NAN, 0.0, 0.0), Err(Refuse::Input));
        assert_eq!(s.readout(k, 0.0), Err(Refuse::Empty));
    }

    /// T1. Check K1's bound, on the packet's range n = 1..8.
    #[test]
    fn t1_feature_map_equals_kernel() {
        let mut worst = 0.0f64;
        for n in 1..=8 {
            let peak = (1u64 << n) as f64;
            let sum = binom(2 * n, n) + 2 * (1..=n).map(|m| binom(2 * n, n - m)).sum::<u64>();
            assert_eq!(sum, 1u64 << (2 * n), "integer sum is 4^n");
            assert!(coeffs(n).unwrap().iter().all(|c| *c > 0.0));
            for i in 0..2001 {
                let d = -std::f64::consts::PI + 2.0 * std::f64::consts::PI * (i as f64) / 2000.0;
                let got = dot(&phi(n, 0.0).unwrap(), &phi(n, d).unwrap());
                let want = kernel_value(n, d);
                worst = worst.max((got - want).abs() / peak);
            }
        }
        println!("T1 max |feature − kernel| / 2^n for n=1..8: {worst:.2e} (check K1 bound 1e-12)");
        assert!(worst < 1e-12, "worst {worst}");
    }

    /// T2, T3, T4. The check's ε is `1e-3` (`check_k3_k4`). Leak `0` is the
    /// exact sum that check computes. Both are arguments.
    #[test]
    fn t2_t3_t4_hull_prefix_and_state_size() {
        let eps = 1e-3;
        let mut worst_state = 0.0f64;
        let mut min_margin = f64::INFINITY;
        let mut hull_ok = true;
        for n in [1u32, 2, 4, 8] {
            let k = Kernel::new(n, eps, 0.0).unwrap();
            for trial in 0..4 {
                let t_len = 32usize;
                let query = 0.2 * (trial as f64);
                let mut phases = Vec::with_capacity(t_len);
                let mut weights = Vec::with_capacity(t_len);
                let mut values = Vec::with_capacity(t_len);
                for j in 0..t_len {
                    let phase = if trial % 2 == 1 {
                        query + std::f64::consts::PI + 0.01 * (j as f64 - 16.0)
                    } else {
                        query + 0.17 * (j as f64)
                    };
                    phases.push(phase);
                    weights.push(0.25 + (j % 5) as f64 * 0.1);
                    values.push(((j as f64) * 0.3).sin());
                }
                let mut state = k.start();
                let slots_at_start = state.slots();
                let mut outs = Vec::new();
                for t in 0..t_len {
                    state.push(k, weights[t], phases[t], values[t]).unwrap();
                    let out = state.readout(k, phases[t]).unwrap();
                    let (zd, nd) =
                        direct(n, eps, &phases[..=t], &weights[..=t], &values[..=t]).unwrap();
                    let q = phi(n, phases[t]).unwrap();
                    let z = eps * state.w + dot(&q, &state.z);
                    let num = eps * state.wv + dot(&q, &state.s);
                    worst_state = worst_state.max((z - zd).abs() / zd.max(1e-300));
                    worst_state = worst_state.max((num - nd).abs() / nd.abs().max(1.0));
                    min_margin = min_margin.min(z / (eps * state.w));
                    let lo = values[..=t].iter().copied().fold(f64::INFINITY, f64::min);
                    let hi = values[..=t]
                        .iter()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max);
                    hull_ok &= lo - 1e-9 <= out && out <= hi + 1e-9;
                    outs.push(out);
                }
                assert_eq!(state.slots(), slots_at_start);
                assert_eq!(state.slots(), 2 * (2 * n as usize + 1) + 2);
                assert_eq!(state.z.len(), 2 * n as usize + 1);
                let mut again = k.start();
                for t in 0..(t_len / 2) {
                    again.push(k, weights[t], phases[t], values[t]).unwrap();
                    let out = again.readout(k, phases[t]).unwrap();
                    assert_eq!(out, outs[t], "prefix at {t}");
                }
            }
        }
        println!(
            "T2 min Z / (eps sum w) = {min_margin:.6} (check K3 bound >= 1); hull {hull_ok}; T4 relative {worst_state:.2e} (check bound 1e-9)"
        );
        assert!(min_margin >= 1.0 - 1e-9);
        assert!(hull_ok);
        assert!(worst_state < 1e-9);
    }

    /// The old defect: radial weight on the harmonics only. Check K2.
    #[test]
    fn coded_rank5_is_negative_for_rho_above_one() {
        for rho in [0.5, 1.0, 1.5, 2.0, 4.0] {
            let got = coded_rank5(rho, std::f64::consts::PI);
            let pred = 1.5 * (1.0 - rho);
            assert!((got - pred).abs() < 1e-12, "rho {rho}: {got} vs {pred}");
            if rho > 1.0 {
                assert!(got < 0.0, "rho {rho} should be negative, got {got}");
            }
        }
        let eps = 1e-3;
        let k = Kernel::new(2, eps, 0.0).unwrap();
        let rebuilt = eps + kernel_value(2, std::f64::consts::PI);
        assert!(rebuilt >= eps);
        let mut state = k.start();
        state.push(k, 4.0, std::f64::consts::PI, 1.0).unwrap();
        state.push(k, 4.0, 0.0, -1.0).unwrap();
        let out = state.readout(k, 0.0).unwrap();
        assert!(out.is_finite());
        println!(
            "rebuilt weight at phase reversal: {rebuilt} (floor {eps}); coded rho=2 at π: {}",
            coded_rank5(2.0, std::f64::consts::PI)
        );
    }

    /// K5, the narrower statement from P6-07: the one-sided half-maximum.
    #[test]
    fn k5_one_sided_half_maximum() {
        for n in [1u32, 2, 4, 8] {
            let pred = 2.0 * (2.0f64.powf(-1.0 / (2.0 * f64::from(n)))).acos();
            let mut lo = 0.0;
            let mut hi = std::f64::consts::PI;
            for _ in 0..80 {
                let mid = (lo + hi) / 2.0;
                if kernel_value(n, mid) > (1u64 << (n - 1)) as f64 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            assert!((lo - pred).abs() < 1e-9, "n {n}");
        }
    }

    /// K6 sandwich on `x ≤ 1/2`, the part the review says holds.
    #[test]
    fn k6_sandwich_on_the_half_interval() {
        for n in [1u32, 2, 4, 8] {
            for i in 1..2000 {
                let d = std::f64::consts::PI * (i as f64) / 2000.0;
                let x = (1.0 - d.cos()) / 2.0;
                let lhs = (1.0 - x).powi(n as i32);
                let upper = (-(n as f64) * x).exp();
                assert!(lhs <= upper * (1.0 + 1e-12) && upper <= 1.0);
                if x <= 0.5 {
                    let lower = (-(n as f64) * x - (n as f64) * x * x).exp();
                    assert!(lhs >= lower * (1.0 - 1e-12));
                }
            }
        }
    }

    /// T5. Q32.31 readout against the f64 readout. The bound is printed.
    #[test]
    fn t5_q32_readout_against_f64() {
        let eps = 1e-3;
        let mut worst = 0.0f64;
        for n in 1..=8 {
            let k = Kernel::new(n, eps, 0.0).unwrap();
            let mut f = k.start();
            let mut q = k.start_q();
            for t in 0..256 {
                // Phases sweep the whole circle, so m·θ reaches ±8π at n = 8.
                let phase = -3.1 + 0.377 * (t as f64) % 6.2;
                let weight = 0.25 + 0.01 * ((t % 7) as f64);
                let value = 0.2 * ((t % 11) as f64 - 5.0);
                f.push(k, weight, phase, value).unwrap();
                q.push(k, weight, phase, value).unwrap();
                let a = f.readout(k, phase).unwrap();
                let b = q.readout(k, phase).unwrap();
                worst = worst.max((a - b).abs());
            }
            assert_eq!(q.slots(), f.slots());
        }
        const BOUND: f64 = 1e-8;
        println!("T5 worst |Q32.31 readout − f64 readout|: {worst:.3e} (bound {BOUND})");
        assert!(worst < BOUND, "worst {worst}");
    }

    /// Q32.31 holds magnitudes below 2^32. A key or a sum outside that is a
    /// named refusal and the state is the one before the call. Nothing clamps.
    #[test]
    fn q32_overflow_is_refused_and_leaves_the_state() {
        let k = Kernel::new(2, 1e-3, 0.0).unwrap();
        let mut q = k.start_q();
        assert_eq!(q.push(k, 5.0e9, 0.1, 1.0), Err(Refuse::Overflow));
        assert_eq!(q.push(k, 1.0, 0.1, 5.0e9), Err(Refuse::Overflow));
        assert_eq!(q.push(k, 1.0, 5.0e9, 1.0), Err(Refuse::Overflow));
        assert_eq!(q.readout(k, 0.1), Err(Refuse::Empty));
        // Each key fits. The running sum of weights does not.
        let big = 1.5e9;
        q.push(k, big, 0.1, 1.0).unwrap();
        q.push(k, big, 0.1, 1.0).unwrap();
        let before = q.clone();
        assert_eq!(q.push(k, big, 0.1, 1.0), Err(Refuse::Overflow));
        assert_eq!(q, before);
        assert!(direct(2, 1e-3, &[], &[], &[]) == Err(Refuse::Empty));
        assert!(direct(2, 1e-3, &[0.1], &[], &[1.0]) == Err(Refuse::Input));
    }

    /// T5 at the phase reversal. There the normaliser is close to `ε W` and
    /// the CORDIC error of each feature (2e-9) is divided by it, so the flat
    /// `1e-8` of T5 does not hold. The bound that does is conditioned on `Z`:
    /// `1.6e-8 · W · 2^n · (max|v| + |r|) / Z`. Both are printed.
    #[test]
    fn t5_q32_readout_at_the_reversal_is_bounded_by_its_conditioning() {
        let eps = 1e-3;
        for n in [1u32, 2, 4, 8] {
            let k = Kernel::new(n, eps, 0.0).unwrap();
            let (mut f, mut q) = (k.start(), k.start_q());
            let mut phases = Vec::new();
            let mut weights = Vec::new();
            let mut values = Vec::new();
            for t in 0..64 {
                let phase = 0.01 * (t as f64 - 32.0);
                let value = 0.2 * ((t % 11) as f64 - 5.0);
                f.push(k, 0.5, phase, value).unwrap();
                q.push(k, 0.5, phase, value).unwrap();
                phases.push(phase);
                weights.push(0.5);
                values.push(value);
            }
            let at = std::f64::consts::PI;
            let a = f.readout(k, at).unwrap();
            let b = q.readout(k, at).unwrap();
            phases.push(at);
            weights.push(0.0);
            values.push(0.0);
            let (z, _) = direct(n, eps, &phases, &weights, &values).unwrap();
            let bound = 1.6e-8 * 32.0 * f64::from(1u32 << n) * (1.0 + a.abs()) / z;
            println!(
                "T5 reversal n={n}: Z={z:.4e} |Q32.31 − f64| = {:.3e} (conditioned bound {bound:.3e})",
                (a - b).abs()
            );
            assert!((a - b).abs() <= bound);
            assert!(z > 0.0 && (-1.0..=1.0).contains(&b));
        }
    }

    #[test]
    fn degree_is_bounded_and_the_state_belongs_to_one_kernel() {
        assert_eq!(Kernel::new(MAX_DEGREE + 1, 1e-3, 0.0), Err(Refuse::Degree));
        let top = Kernel::new(MAX_DEGREE, 1e-3, 0.0).unwrap();
        let c = coeffs(top.degree()).unwrap();
        let total: f64 = c.iter().sum();
        assert!((total / 2f64.powi(32) - 1.0).abs() < 1e-12, "sum {total}");
        let a = Kernel::new(2, 1e-3, 0.0).unwrap();
        let other_leak = Kernel::new(2, 1e-3, 0.5).unwrap();
        let other_floor = Kernel::new(2, 1e-2, 0.0).unwrap();
        let mut f = a.start();
        let mut q = a.start_q();
        f.push(a, 1.0, 0.1, 1.0).unwrap();
        q.push(a, 1.0, 0.1, 1.0).unwrap();
        assert_eq!(f.push(other_leak, 1.0, 0.1, 1.0), Err(Refuse::Degree));
        assert_eq!(f.readout(other_floor, 0.1), Err(Refuse::Degree));
        assert_eq!(q.push(other_leak, 1.0, 0.1, 1.0), Err(Refuse::Degree));
        assert_eq!(q.readout(other_floor, 0.1), Err(Refuse::Degree));
    }

    #[test]
    fn leak_is_applied_and_is_not_a_default() {
        let exact = Kernel::new(1, 1e-3, 0.0).unwrap();
        let leaked = Kernel::new(1, 1e-3, 0.5).unwrap();
        let mut a = exact.start();
        let mut b = leaked.start();
        a.push(exact, 1.0, 0.0, 1.0).unwrap();
        b.push(leaked, 1.0, 0.0, 1.0).unwrap();
        a.push(exact, 1.0, 0.4, 1.0).unwrap();
        b.push(leaked, 1.0, 0.4, 1.0).unwrap();
        assert!(a.w > b.w);
    }

    /// **Gate T1 (§3.7.9): Causality.**
    ///
    /// Two streams share a prefix of `PREFIX_LEN` keys and then differ. Each
    /// is run from a fresh state, and the readout at every position is
    /// recorded as it is reached. For every position inside the prefix the
    /// two records must be equal: the Q32.31 state words and readout bit for
    /// bit, the f64 readout bit for bit too (same operations in the same
    /// order). A readout that saw any later key would differ here.
    ///
    /// Rewritten by the certifier (review `evidence/review/v2-R15.txt` F1):
    /// the submitted version read one unchanged state twice and compared it
    /// with itself, so it could not fail.
    #[test]
    fn t1_causality_q32_readout_is_bit_identical_under_suffix() {
        const PREFIX_LEN: usize = 20;
        const SUFFIX_LEN: usize = 10;
        let eps = 1e-3;
        let query = 0.3;
        let key = |t: usize| {
            let x = t as f64;
            (0.05 + 0.01 * (x % 7.0), 0.17 * x, 0.5 * (x * 0.4).sin())
        };
        let suffix = |t: usize, sign: f64| {
            let x = (t - PREFIX_LEN) as f64;
            (0.1, sign * (1.0 + 0.1 * x), sign * 0.2)
        };
        type Record = (Vec<i64>, i64, u64);
        let run = |k: Kernel, sign: f64| -> Vec<Record> {
            let mut f = k.start();
            let mut q = k.start_q();
            let mut out = Vec::new();
            for t in 0..PREFIX_LEN + SUFFIX_LEN {
                let (w, ph, v) = if t < PREFIX_LEN {
                    key(t)
                } else {
                    suffix(t, sign)
                };
                f.push(k, w, ph, v).unwrap();
                q.push(k, w, ph, v).unwrap();
                let words =
                    q.z.iter()
                        .chain(&q.s)
                        .map(|x| x.0)
                        .chain([q.w.0, q.wv.0])
                        .collect();
                out.push((
                    words,
                    q.readout_q(k, query).unwrap().0,
                    f.readout(k, query).unwrap().to_bits(),
                ));
            }
            out
        };
        for n in [1u32, 2, 4] {
            let k = Kernel::new(n, eps, 0.0).unwrap();
            let a = run(k, 1.0);
            let b = run(k, -1.0);
            for t in 0..PREFIX_LEN {
                assert_eq!(a[t], b[t], "n={n}: position {t} depends on a later key");
            }
            // The suffixes are different, so the test can tell them apart.
            assert_ne!(
                a[PREFIX_LEN], b[PREFIX_LEN],
                "n={n}: the suffixes do not differ"
            );
        }
    }

    /// **Gate T3 (§3.7.9): Fixed-size state.**
    ///
    /// Feed 10,000 tokens and assert:
    /// 1. The accumulator count at step 10,000 equals the count at step 1
    ///    (`2·(2n+1) + 2`; no allocation, no growth).
    /// 2. Every Q32.31 scalar stays inside the bound stated in the
    ///    [`RunningQ`] doc comment (quoted here verbatim):
    ///    `|z_i| ≤ N·W_max·sqrt(c_max)`, `|s_i| ≤ N·W_max·V_max·sqrt(c_max)`,
    ///    `0 ≤ w ≤ N·W_max`, `|wv| ≤ N·W_max·V_max`.
    #[test]
    fn t3_fixed_size_state_10000_tokens() {
        const N_TOKENS: usize = 10_000;
        // Weights ≤ W_MAX, values in [-V_MAX, V_MAX]. These must keep the
        // Q32.31 accumulators inside the bound above.
        const W_MAX: f64 = 0.1;
        const V_MAX: f64 = 1.0;
        let eps = 1e-3;
        for n in [1u32, 2, 4, 8] {
            let k = Kernel::new(n, eps, 0.0).unwrap();
            let mut q = k.start_q();
            let count_at_start = q.slots();
            // Stated T3 bound from the RunningQ doc comment.
            let c_max = coeffs(n).unwrap().into_iter().fold(0.0_f64, f64::max);
            let sqrt_c = c_max.sqrt();
            // These are loose Q32.31-representable bounds; actual values are
            // much smaller because the phases mix and the sums partly cancel.
            let z_bound = (N_TOKENS as f64) * W_MAX * sqrt_c;
            let s_bound = (N_TOKENS as f64) * W_MAX * V_MAX * sqrt_c;
            let w_bound = (N_TOKENS as f64) * W_MAX;
            let wv_bound = (N_TOKENS as f64) * W_MAX * V_MAX;
            // All bounds must be representable in Q32.31 (< 2^32).
            assert!(z_bound < 4_294_967_296.0, "n={n}: z_bound overflows Q32.31");
            assert!(s_bound < 4_294_967_296.0, "n={n}: s_bound overflows Q32.31");
            for t in 0..N_TOKENS {
                // Deterministic stream: phase cycles over [0, 2π) with irrational step.
                let phase = (t as f64) * 0.61803398875; // golden-ratio step
                let weight = W_MAX * (1.0 - ((t % 7) as f64) * 0.01);
                let value = V_MAX * ((t as f64) * 0.31416).sin();
                q.push(k, weight, phase, value).unwrap();
            }
            // Accumulator count must not have changed.
            assert_eq!(
                q.slots(),
                count_at_start,
                "n={n}: accumulator count changed after {N_TOKENS} tokens"
            );
            assert_eq!(
                q.slots(),
                2 * (2 * n as usize + 1) + 2,
                "n={n}: slots formula mismatch"
            );
            // Every z_i and s_i must be inside the stated bound.
            for (i, zi) in q.z.iter().enumerate() {
                let v = zi.0.abs() as f64 / 2_147_483_648.0;
                assert!(
                    v <= z_bound + 1.0,
                    "n={n}: z[{i}]={v:.3e} outside z_bound {z_bound:.3e}"
                );
            }
            for (i, si) in q.s.iter().enumerate() {
                let v = si.0.abs() as f64 / 2_147_483_648.0;
                assert!(
                    v <= s_bound + 1.0,
                    "n={n}: s[{i}]={v:.3e} outside s_bound {s_bound:.3e}"
                );
            }
            let w_val = q.w.0 as f64 / 2_147_483_648.0;
            assert!(
                w_val >= 0.0 && w_val <= w_bound + 1.0,
                "n={n}: w={w_val:.3e} outside [0, {w_bound:.3e}]"
            );
            let wv_val = q.wv.0.abs() as f64 / 2_147_483_648.0;
            assert!(
                wv_val <= wv_bound + 1.0,
                "n={n}: wv={wv_val:.3e} outside wv_bound {wv_bound:.3e}"
            );
            println!(
                "T3 n={n}: {N_TOKENS} tokens, slots={count_at_start}, \
                 z_bound={z_bound:.1}, s_bound={s_bound:.1}, w_bound={w_bound:.1}, \
                 wv_bound={wv_bound:.1}. All in range."
            );
        }
    }

    #[test]
    fn kernel_floor_accessor_returns_the_floor() {
        let k = Kernel::new(2, 1e-3, 0.25).unwrap();
        assert_eq!(k.floor(), 1e-3);
        assert_eq!(k.degree(), 2);
        assert_eq!(k.leak(), 0.25);
    }

    #[test]
    fn coeffs_match_an_independent_binomial() {
        fn binom(n: u32, k: u32) -> f64 {
            let kk = k.min(n - k);
            let mut num = 1u128;
            let mut den = 1u128;
            for i in 1..=kk {
                num *= u128::from(n - kk + i);
                den *= u128::from(i);
            }
            (num / den) as f64
        }
        for n in 1u32..=16 {
            let scale = (1u64 << n) as f64;
            let mut want = Vec::with_capacity(n as usize + 1);
            want.push(binom(2 * n, n) / scale);
            for m in 1..=n {
                want.push(2.0 * binom(2 * n, n - m) / scale);
            }
            let got = coeffs(n).unwrap();
            for (g, w) in got.iter().zip(want.iter()) {
                assert!((g - w).abs() < 1e-9, "coeffs differ for n={n}");
            }
        }
    }

    #[test]
    fn running_refuses_every_invalid_input() {
        let k = Kernel::new(1, 1e-3, 0.5).unwrap();
        let mut s = k.start();
        assert_eq!(s.push(k, -1.0, 0.0, 0.0), Err(Refuse::Input));
        assert_eq!(s.push(k, f64::NAN, 0.0, 0.0), Err(Refuse::Input));
        assert_eq!(s.push(k, f64::INFINITY, 0.0, 0.0), Err(Refuse::Input));
        assert_eq!(s.push(k, 0.0, f64::NAN, 0.0), Err(Refuse::Input));
        assert_eq!(s.push(k, 0.0, f64::INFINITY, 0.0), Err(Refuse::Input));
        assert_eq!(s.push(k, 0.0, 0.0, f64::NAN), Err(Refuse::Input));
        assert_eq!(s.push(k, 0.0, 0.0, f64::INFINITY), Err(Refuse::Input));
        assert!(s.push(k, 0.0, 0.0, 0.0).is_ok());
        assert_eq!(s.readout(k, 0.0), Err(Refuse::Empty));
    }

    #[test]
    fn running_leak_multiplies_not_divides() {
        let k = Kernel::new(1, 1e-3, 0.5).unwrap();
        let mut s = k.start();
        s.push(k, 1.0, 0.0, 2.0).unwrap();
        s.push(k, 1.0, 0.0, 0.0).unwrap();
        let out = s.readout(k, 0.0).unwrap();
        assert!((out - 2.0 / 3.0).abs() < 1e-12, "got {out}");
    }

    #[test]
    fn runningq_refuses_every_invalid_input() {
        let k = Kernel::new(1, 1e-3, 0.5).unwrap();
        let mut s = k.start_q();
        assert_eq!(s.push(k, -1.0, 0.0, 0.0), Err(Refuse::Input));
        assert_eq!(s.push(k, f64::NAN, 0.0, 0.0), Err(Refuse::Input));
        assert_eq!(s.push(k, f64::INFINITY, 0.0, 0.0), Err(Refuse::Input));
        assert_eq!(s.push(k, 0.0, f64::NAN, 0.0), Err(Refuse::Input));
        assert_eq!(s.push(k, 0.0, f64::INFINITY, 0.0), Err(Refuse::Input));
        assert_eq!(s.push(k, 0.0, 0.0, f64::NAN), Err(Refuse::Input));
        assert_eq!(s.push(k, 0.0, 0.0, f64::INFINITY), Err(Refuse::Input));
        assert!(s.push(k, 0.0, 0.0, 0.0).is_ok());
    }

    #[test]
    fn runningq_readout_refuses_phase_overflow() {
        let k = Kernel::new(1, 1e-3, 0.0).unwrap();
        let mut s = k.start_q();
        s.push(k, 1.0, 0.0, 0.0).unwrap();
        assert_eq!(s.readout(k, 4.5e9), Err(Refuse::Overflow));
    }

    #[test]
    fn kernel_degree_accessor_and_refusal() {
        assert_eq!(Kernel::new(0, 1e-3, 0.0), Err(Refuse::Degree));
        assert_eq!(Kernel::new(33, 1e-3, 0.0), Err(Refuse::Degree));
        assert!(Kernel::new(32, 1e-3, 0.0).is_ok());
    }
}
