//! Conjunction order: the block-product kernel (B1 to B7).
//!
//! Provenance: written in this repository (packet BLOCK-1, 2026-12-23,
//! ONE_MIND.md §3.7.11; R22 card `evidence/review/block-r22.txt`). No source
//! file is carried. The per-pair feature map, the checked Q32.31 arithmetic
//! and the K4 readout are those of [`crate::kernel`] (packet P6-02).
//!
//! [`crate::kernel`] scores one phase pair: `k(Δ) = (1 + cos Δ)^n`. A head
//! of `P` pairs that sums that score over its pairs is additively separable:
//! no pair can condition another, so the head cannot tell "every pair partly
//! aligned" from "half the pairs aligned and half reversed" (B3). Here the
//! head's pairs are cut into blocks of `b` consecutive pairs. Inside a block
//! the score is the product over its pairs, and the blocks are summed:
//!
//! ```text
//! K(Δ) = Σ_blocks  Π_{p in block} (1 + cos Δ_p)^n
//! ```
//!
//! `b = 1` is the sum over pairs. `b = P` is the product over the whole
//! head, which softmax over the head's summed cosine brackets from above
//! (B5). The feature map of a block is the tensor product of its pairs' K2
//! feature maps, of length `(2n+1)^b` (B1), so causal attention with this
//! score is still a running sum of fixed size: `2 · (P/b) · (2n+1)^b + 2`
//! numbers, whatever the number of keys (B6). A key of weight `w ≥ 0`
//! contributes `w (ε + K(Δ))`, and since `K ≥ 0` the readout is a convex
//! combination of the stored values (B2, which is K4 unchanged).
//!
//! **What the code computes, and where it stops (R15 review, F1).** B2 is a
//! statement in exact arithmetic. The code reaches `K` through the feature
//! map, and that inner product equals `K` only to a rounding error. Near
//! phase reversal the true `K` is close to 0, so only the floor keeps the
//! normaliser positive, and only while it is far above that error. The two
//! paths differ in kind, and each refuses by name ([`Refuse::Resolution`])
//! what it cannot resolve:
//!
//! - `f64` keeps a relative error, measured at about `2^-53 · (P/b) · 2^(nb)`
//!   for each unit of stored weight. [`BlockKernel::new`] asks for
//!   `ε ≥ 2^F64_GUARD_BITS · 2^-53 · (P/b) · 2^(nb)`. Above it the readout
//!   stays within `2^-12` of the largest stored magnitude of the hull of the
//!   values.
//! - Q32.31 keeps an absolute error, whatever the stored weight: measured at
//!   up to about twice `R = (P/b) · (2n+1)^b · 2^ceil(nb/2)` units of `2^-31`
//!   in the normaliser. So the condition is on the normaliser itself, as
//!   `kernel`'s own reversal bound is conditioned on `Z`:
//!   [`BlockRunningQ::readout_q`] refuses a normaliser below
//!   `2^Q_GUARD_BITS · R` units, and [`BlockKernel::start_q`] refuses a floor
//!   that could not carry one unit of weight over that line. Above it the
//!   readout stays within `2^-9` of the hull, as a share of the largest
//!   stored magnitude or of 1, whichever is larger.
//!
//! Both tolerances are CHECKED on states at and near reversal, one key and
//! four, at the smallest floor each path accepts (`reversal_stays_in_the_hull_f64`,
//! `reversal_stays_in_the_hull_q32`), and `without_the_floor_rule_reversal_leaves_the_hull`
//! shows the fault they guard against. They are not proved. At `ε = 10^-3`
//! and one block the rule admits `nb ≤ 29` in `f64`; in Q32.31 it admits a
//! unit of weight at `R ≤ 2,097`, which is `n ≤ 12` at `b = 1`, `n ≤ 4` at
//! `b = 2`, and `n ≤ 2` at `b = 3`.
//!
//! Degree, order, pairs, floor and leak are arguments. None has a default.

use crate::kernel::{self, add, mul, phi, phi_q, q};
use om_ir::q32::Q32_31;

/// Why a call was refused. The name is the cause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refuse {
    /// `n` was 0 or above [`kernel::MAX_DEGREE`].
    Degree,
    /// The order `b` was 0.
    Order,
    /// The state was built for another kernel than the one passed: a
    /// different degree, order, pair count, floor or leak.
    Kernel,
    /// `P` was 0, above [`MAX_PAIRS`], or not a multiple of the order.
    Pairs,
    /// `(2n+1)^b` is above [`MAX_WIDTH`], a cap on the size of the state. B1
    /// is tested directly to width 243 and through one readout to 729.
    Width,
    /// `ε` was not finite and strictly positive. B2 needs that for `Z > 0`.
    Floor,
    /// The path cannot resolve what was asked: a floor under the `f64` rule
    /// of [`BlockKernel::new`]; in Q32.31 a floor or a normaliser under the
    /// grid's rule, or a positive weight or leak below one unit of `2^-31`
    /// that would vanish. The readout could leave the hull of the values.
    Resolution,
    /// A state that holds weight read a normaliser that is not positive.
    /// The floor rule is meant to make this unreachable; it is a fault.
    Sign,
    /// `ρ` was not finite and inside `[0, 1)`.
    Leak,
    /// A phase, a weight or a value was not finite, or a weight was negative.
    Input,
    /// The number of phases given is not the kernel's `P`.
    Arity,
    /// No positive weight has been stored, so there is no readout.
    Empty,
    /// A value, product, sum or quotient left the representable range
    /// (Q32.31) or was not finite (`f64`). The state is unchanged. Nothing is
    /// clamped.
    Overflow,
}

impl From<kernel::Refuse> for Refuse {
    fn from(r: kernel::Refuse) -> Self {
        match r {
            kernel::Refuse::Degree => Refuse::Degree,
            kernel::Refuse::Floor => Refuse::Floor,
            kernel::Refuse::Leak => Refuse::Leak,
            kernel::Refuse::Input => Refuse::Input,
            kernel::Refuse::Empty => Refuse::Empty,
            kernel::Refuse::Overflow => Refuse::Overflow,
        }
    }
}

/// Largest block feature length `(2n+1)^b` accepted.
pub const MAX_WIDTH: usize = 4096;

/// Largest number of phase pairs in one head accepted.
pub const MAX_PAIRS: u32 = 4096;

/// Bits between the floor and the `f64` feature sum's rounding error
/// `2^-53 · (P/b) · 2^(nb)`.
pub const F64_GUARD_BITS: i32 = 14;

/// Bits between a Q32.31 normaliser and the grid's resolution
/// `(P/b) · (2n+1)^b · 2^ceil(nb/2)` units of `2^-31`.
pub const Q_GUARD_BITS: u32 = 10;

/// The kernel parameters. Construct only with [`BlockKernel::new`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockKernel {
    n: u32,
    order: u32,
    pairs: u32,
    width: usize,
    eps: f64,
    leak: f64,
}

/// `(2n+1)^b`, or `None` above [`MAX_WIDTH`].
fn width_of(n: u32, order: u32) -> Option<usize> {
    let base = 2 * n as usize + 1;
    let mut w = 1usize;
    for _ in 0..order {
        w = w.checked_mul(base)?;
        if w > MAX_WIDTH {
            return None;
        }
    }
    Some(w)
}

impl BlockKernel {
    /// `1 ≤ n ≤ MAX_DEGREE`, `b ≥ 1`, `P ≥ 1` a multiple of `b`,
    /// `(2n+1)^b ≤ MAX_WIDTH`, `ε > 0` and at least
    /// `(P/b) · 2^(nb + F64_GUARD_BITS - 53)`, `ρ` in `[0, 1)`. Anything else
    /// is a refusal.
    pub fn new(n: u32, order: u32, pairs: u32, eps: f64, leak: f64) -> Result<Self, Refuse> {
        if n == 0 || n > kernel::MAX_DEGREE {
            return Err(Refuse::Degree);
        }
        if order == 0 {
            return Err(Refuse::Order);
        }
        if pairs == 0 || pairs > MAX_PAIRS || !pairs.is_multiple_of(order) {
            return Err(Refuse::Pairs);
        }
        let Some(width) = width_of(n, order) else {
            return Err(Refuse::Width);
        };
        if !eps.is_finite() || eps <= 0.0 {
            return Err(Refuse::Floor);
        }
        // n ≤ 32 and (2n+1)^b ≤ 4096 keep n·b far inside i32.
        let peak_bits = (n * order) as i32;
        let blocks = f64::from(pairs / order);
        if eps < blocks * 2f64.powi(peak_bits + F64_GUARD_BITS - 53) {
            return Err(Refuse::Resolution);
        }
        if !leak.is_finite() || !(0.0..1.0).contains(&leak) {
            return Err(Refuse::Leak);
        }
        Ok(Self {
            n,
            order,
            pairs,
            width,
            eps,
            leak,
        })
    }

    pub fn degree(self) -> u32 {
        self.n
    }

    /// The conjunction order `b`: how many pairs one block multiplies.
    pub fn order(self) -> u32 {
        self.order
    }

    pub fn pairs(self) -> u32 {
        self.pairs
    }

    pub fn floor(self) -> f64 {
        self.eps
    }

    pub fn leak(self) -> f64 {
        self.leak
    }

    /// `P / b`.
    pub fn blocks(self) -> usize {
        (self.pairs / self.order) as usize
    }

    /// `(2n+1)^b`, the feature length of one block.
    pub fn width(self) -> usize {
        self.width
    }

    /// `2 · (P/b) · (2n+1)^b + 2`. It does not depend on how many keys have
    /// been pushed (B6).
    pub fn slots(self) -> usize {
        2 * self.blocks() * self.width() + 2
    }

    pub fn start(self) -> BlockRunning {
        let len = self.blocks() * self.width();
        BlockRunning {
            kernel: self,
            z: vec![0.0; len],
            s: vec![0.0; len],
            w: 0.0,
            wv: 0.0,
        }
    }

    /// The smallest normaliser, in units of `2^-31`, that the Q32.31 path
    /// reads: `2^Q_GUARD_BITS · (P/b) · (2n+1)^b · 2^ceil(nb/2)`.
    fn q_line(self) -> i128 {
        let half = (self.n * self.order).div_ceil(2) + Q_GUARD_BITS;
        ((self.blocks() * self.width) as i128) << half
    }

    /// The Q32.31 state, where the floor could carry one unit of weight over
    /// the line [`BlockRunningQ::readout_q`] reads above, and a leak that is
    /// not 0 changes the kept share by at least one unit of `2^-31`.
    pub fn start_q(self) -> Result<BlockRunningQ, Refuse> {
        if i128::from(q(self.eps)?.0) < self.q_line() {
            return Err(Refuse::Resolution);
        }
        if self.leak > 0.0 && q(1.0 - self.leak)? == Q32_31::ONE {
            return Err(Refuse::Resolution);
        }
        let len = self.blocks() * self.width();
        Ok(BlockRunningQ {
            kernel: self,
            z: vec![Q32_31::ZERO; len],
            s: vec![Q32_31::ZERO; len],
            w: Q32_31::ZERO,
            wv: Q32_31::ZERO,
        })
    }

    fn check_phases(self, phases: &[f64]) -> Result<(), Refuse> {
        if phases.len() != self.pairs as usize {
            return Err(Refuse::Arity);
        }
        if phases.iter().any(|p| !p.is_finite()) {
            return Err(Refuse::Input);
        }
        Ok(())
    }

    /// The head's feature vector: for each block in order, the tensor
    /// product of its pairs' feature maps, the first pair of the block most
    /// significant. Length `(P/b) · (2n+1)^b`.
    fn features(self, phases: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.blocks() * self.width());
        for block in phases.chunks(self.order as usize) {
            let mut cur = vec![1.0f64];
            for theta in block {
                let f = phi(self.n, *theta);
                let mut next = Vec::with_capacity(cur.len() * f.len());
                for a in &cur {
                    for fi in &f {
                        next.push(a * fi);
                    }
                }
                cur = next;
            }
            out.extend(cur);
        }
        out
    }

    /// [`Self::features`] in Q32.31. The products are taken in the same
    /// fixed order, each one checked, so the words are the same on every
    /// machine.
    fn features_q(self, phases: &[f64]) -> Result<Vec<Q32_31>, Refuse> {
        let mut out = Vec::with_capacity(self.blocks() * self.width());
        for block in phases.chunks(self.order as usize) {
            let mut cur = vec![Q32_31::ONE];
            for theta in block {
                let f = phi_q(self.n, *theta)?;
                let mut next = Vec::with_capacity(cur.len() * f.len());
                for a in &cur {
                    for fi in &f {
                        next.push(mul(*a, *fi)?);
                    }
                }
                cur = next;
            }
            out.extend(cur);
        }
        Ok(out)
    }
}

/// f64 running state. Its length is fixed by the kernel.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockRunning {
    kernel: BlockKernel,
    z: Vec<f64>,
    s: Vec<f64>,
    w: f64,
    wv: f64,
}

impl BlockRunning {
    /// The count [`BlockKernel::slots`] states, read from the state itself.
    pub fn slots(&self) -> usize {
        self.z.len() + self.s.len() + 2
    }

    /// Leak, then add the key. `phases` holds one phase per pair. A sum that
    /// is not finite is [`Refuse::Overflow`]. On any refusal the state is the
    /// one before the call.
    pub fn push(
        &mut self,
        kernel: BlockKernel,
        weight: f64,
        phases: &[f64],
        value: f64,
    ) -> Result<(), Refuse> {
        if kernel != self.kernel {
            return Err(Refuse::Kernel);
        }
        if !weight.is_finite() || weight < 0.0 || !value.is_finite() {
            return Err(Refuse::Input);
        }
        kernel.check_phases(phases)?;
        let keep = 1.0 - kernel.leak;
        let f = kernel.features(phases);
        let mut z = Vec::with_capacity(self.z.len());
        let mut s = Vec::with_capacity(self.s.len());
        for ((zi, si), fi) in self.z.iter().zip(&self.s).zip(&f) {
            z.push(zi * keep + weight * fi);
            s.push(si * keep + weight * fi * value);
        }
        let w = self.w * keep + weight;
        let wv = self.wv * keep + weight * value;
        let finite = |x: &f64| x.is_finite();
        if !(z.iter().all(finite) && s.iter().all(finite) && w.is_finite() && wv.is_finite()) {
            return Err(Refuse::Overflow);
        }
        self.z = z;
        self.s = s;
        self.w = w;
        self.wv = wv;
        Ok(())
    }

    /// Normalised readout at the query's phases. An empty state is
    /// [`Refuse::Empty`]. The result is inside the hull of the stored values
    /// to the tolerance the module's head comment states.
    pub fn readout(&self, kernel: BlockKernel, phases: &[f64]) -> Result<f64, Refuse> {
        if kernel != self.kernel {
            return Err(Refuse::Kernel);
        }
        kernel.check_phases(phases)?;
        if self.w <= 0.0 {
            return Err(Refuse::Empty);
        }
        let query = kernel.features(phases);
        let mut z = kernel.eps * self.w;
        let mut num = kernel.eps * self.wv;
        for ((qi, zi), si) in query.iter().zip(&self.z).zip(&self.s) {
            z += qi * zi;
            num += qi * si;
        }
        if !z.is_finite() || !num.is_finite() {
            return Err(Refuse::Overflow);
        }
        if z <= 0.0 {
            return Err(Refuse::Sign);
        }
        Ok(num / z)
    }
}

/// The same recurrence in Q32.31.
///
/// **State bound.** The accumulator count is `2 · (P/b) · (2n+1)^b + 2`.
/// With key weights in `[0, W_max]`, stored values in `[-V_max, V_max]` and
/// leak `ρ = 0` over `N` keys, every feature of a block is bounded in
/// magnitude by `c_max^{b/2}`, `c_max` the largest coefficient of
/// [`kernel::coeffs`], so
///
/// ```text
/// |z_i|  ≤  N · W_max · c_max^{b/2}
/// |s_i|  ≤  N · W_max · V_max · c_max^{b/2}
/// 0  ≤  w  ≤  N · W_max
/// |wv|  ≤  N · W_max · V_max
/// ```
///
/// All of these must fit in Q32.31, whose range is `[−2^32, 2^32)`. A push
/// that would leave it is refused with [`Refuse::Overflow`] before the
/// state is modified.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockRunningQ {
    kernel: BlockKernel,
    z: Vec<Q32_31>,
    s: Vec<Q32_31>,
    w: Q32_31,
    wv: Q32_31,
}

impl BlockRunningQ {
    pub fn slots(&self) -> usize {
        self.z.len() + self.s.len() + 2
    }

    /// State word `z`, block after block.
    pub fn z(&self) -> &[Q32_31] {
        &self.z
    }

    /// State word `s`, block after block.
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

    /// Leak, then add the key. Every product and sum is checked. A positive
    /// weight below one unit of `2^-31` would store nothing and is
    /// [`Refuse::Resolution`]. On any refusal the state is the one before the
    /// call.
    pub fn push(
        &mut self,
        kernel: BlockKernel,
        weight: f64,
        phases: &[f64],
        value: f64,
    ) -> Result<(), Refuse> {
        if kernel != self.kernel {
            return Err(Refuse::Kernel);
        }
        if !weight.is_finite() || weight < 0.0 || !value.is_finite() {
            return Err(Refuse::Input);
        }
        kernel.check_phases(phases)?;
        let keep = q(1.0 - kernel.leak)?;
        let wq = q(weight)?;
        if weight > 0.0 && wq.0 == 0 {
            return Err(Refuse::Resolution);
        }
        let vq = q(value)?;
        let f = kernel.features_q(phases)?;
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

    /// The normaliser and the numerator at the query's phases, before any
    /// check on their size: `(ε w + q . z, ε wv + q . s)`.
    fn sums(&self, kernel: BlockKernel, phases: &[f64]) -> Result<(Q32_31, Q32_31), Refuse> {
        let query = kernel.features_q(phases)?;
        let eps = q(kernel.eps)?;
        let mut z = mul(eps, self.w)?;
        let mut num = mul(eps, self.wv)?;
        for ((qi, zi), si) in query.iter().zip(&self.z).zip(&self.s) {
            z = add(z, mul(*qi, *zi)?)?;
            num = add(num, mul(*qi, *si)?)?;
        }
        Ok((z, num))
    }

    /// The readout as a Q32.31 word, before it is widened to `f64`. A state
    /// that holds weight and reads a normaliser that is not positive is
    /// [`Refuse::Sign`]; one below the grid's line (the head comment) is
    /// [`Refuse::Resolution`], which a state of little weight read near
    /// reversal can reach; a quotient that leaves Q32.31 is
    /// [`Refuse::Overflow`].
    pub fn readout_q(&self, kernel: BlockKernel, phases: &[f64]) -> Result<Q32_31, Refuse> {
        if kernel != self.kernel {
            return Err(Refuse::Kernel);
        }
        kernel.check_phases(phases)?;
        if self.w.0 <= 0 {
            return Err(Refuse::Empty);
        }
        let (z, num) = self.sums(kernel, phases)?;
        if z.0 <= 0 {
            return Err(Refuse::Sign);
        }
        if i128::from(z.0) < kernel.q_line() {
            return Err(Refuse::Resolution);
        }
        // `om_fixed::cordic::div` without its saturation: the same quotient,
        // rounded toward zero, or a refusal where it does not fit.
        let quotient = (i128::from(num.0) << 31) / i128::from(z.0);
        i64::try_from(quotient)
            .map(Q32_31)
            .map_err(|_| Refuse::Overflow)
    }

    pub fn readout(&self, kernel: BlockKernel, phases: &[f64]) -> Result<f64, Refuse> {
        Ok(self.readout_q(kernel, phases)?.to_f64())
    }
}

/// `Π_p (1 + cos Δ_p)^n` over one block's phase differences.
pub fn block_value(n: u32, deltas: &[f64]) -> f64 {
    deltas.iter().map(|d| kernel::kernel_value(n, *d)).product()
}

/// `K(Δ)`: the sum over the head's blocks of [`block_value`]. `deltas` holds
/// one phase difference per pair.
pub fn head_value(kernel: BlockKernel, deltas: &[f64]) -> Result<f64, Refuse> {
    kernel.check_phases(deltas)?;
    Ok(deltas
        .chunks(kernel.order as usize)
        .map(|block| block_value(kernel.n, block))
        .sum())
}

/// Direct prefix sum with the last key as the query: `(Z, Num)`. The check
/// script computes the same two numbers.
///
/// Refuses an empty prefix, slices of different lengths and a key whose
/// phase count is not `P`.
pub fn direct(
    kernel: BlockKernel,
    phases: &[Vec<f64>],
    weights: &[f64],
    values: &[f64],
) -> Result<(f64, f64), Refuse> {
    let Some(last) = phases.last() else {
        return Err(Refuse::Empty);
    };
    if weights.len() != phases.len() || values.len() != phases.len() {
        return Err(Refuse::Input);
    }
    kernel.check_phases(last)?;
    let mut z = 0.0;
    let mut num = 0.0;
    for ((key, weight), value) in phases.iter().zip(weights).zip(values) {
        kernel.check_phases(key)?;
        let deltas: Vec<f64> = last.iter().zip(key).map(|(a, b)| a - b).collect();
        let a = weight * (kernel.eps + head_value(kernel, &deltas)?);
        z += a;
        num += a * value;
    }
    Ok((z, num))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    /// A fixed, irregular phase for key `j`, pair `p`. Not random: the test
    /// reads the same numbers on every machine.
    fn phase(j: usize, p: usize) -> f64 {
        0.37 * (j as f64) + 1.13 * (p as f64) + 0.05 * ((j * (p + 2)) % 7) as f64
    }

    fn key(j: usize, pairs: usize) -> Vec<f64> {
        (0..pairs).map(|p| phase(j, p)).collect()
    }

    #[test]
    fn refusals_name_the_cause() {
        assert_eq!(BlockKernel::new(0, 1, 1, 1e-3, 0.0), Err(Refuse::Degree));
        assert_eq!(
            BlockKernel::new(kernel::MAX_DEGREE + 1, 1, 1, 1e-3, 0.0),
            Err(Refuse::Degree)
        );
        assert_eq!(BlockKernel::new(1, 0, 4, 1e-3, 0.0), Err(Refuse::Order));
        assert_eq!(BlockKernel::new(1, 2, 0, 1e-3, 0.0), Err(Refuse::Pairs));
        assert_eq!(BlockKernel::new(1, 2, 5, 1e-3, 0.0), Err(Refuse::Pairs));
        assert_eq!(
            BlockKernel::new(1, 1, MAX_PAIRS + 1, 1e-3, 0.0),
            Err(Refuse::Pairs)
        );
        // 3^8 = 6561 is above MAX_WIDTH; 3^7 = 2187 is not.
        assert_eq!(BlockKernel::new(1, 8, 8, 1e-3, 0.0), Err(Refuse::Width));
        assert!(BlockKernel::new(1, 7, 7, 1e-3, 0.0).is_ok());
        assert_eq!(BlockKernel::new(1, 1, 1, 0.0, 0.0), Err(Refuse::Floor));
        assert_eq!(BlockKernel::new(1, 1, 1, f64::NAN, 0.0), Err(Refuse::Floor));
        assert_eq!(BlockKernel::new(1, 1, 1, 1e-3, 1.0), Err(Refuse::Leak));
        assert_eq!(BlockKernel::new(1, 1, 1, 1e-3, -0.1), Err(Refuse::Leak));

        let k = BlockKernel::new(1, 2, 4, 1e-3, 0.0).unwrap();
        let other = BlockKernel::new(1, 1, 4, 1e-3, 0.0).unwrap();
        let ok = [0.0, 0.1, 0.2, 0.3];
        let mut s = k.start();
        assert_eq!(s.readout(k, &ok), Err(Refuse::Empty));
        assert_eq!(s.push(other, 1.0, &ok, 0.0), Err(Refuse::Kernel));
        assert_eq!(s.push(k, -1.0, &ok, 0.0), Err(Refuse::Input));
        assert_eq!(s.push(k, f64::NAN, &ok, 0.0), Err(Refuse::Input));
        assert_eq!(s.push(k, 1.0, &ok, f64::INFINITY), Err(Refuse::Input));
        assert_eq!(s.push(k, 1.0, &ok[..3], 0.0), Err(Refuse::Arity));
        assert_eq!(
            s.push(k, 1.0, &[0.0, f64::NAN, 0.0, 0.0], 0.0),
            Err(Refuse::Input)
        );
        s.push(k, 1.0, &ok, 0.5).unwrap();
        assert_eq!(s.readout(other, &ok), Err(Refuse::Kernel));
        assert_eq!(s.readout(k, &ok[..2]), Err(Refuse::Arity));

        let mut sq = k.start_q().unwrap();
        assert_eq!(sq.readout_q(k, &ok), Err(Refuse::Empty));
        assert_eq!(sq.push(other, 1.0, &ok, 0.0), Err(Refuse::Kernel));
        assert_eq!(sq.push(k, -1.0, &ok, 0.0), Err(Refuse::Input));
        assert_eq!(sq.push(k, 1.0, &ok[..3], 0.0), Err(Refuse::Arity));
        assert_eq!(
            sq.push(k, 1.0, &[0.0, f64::INFINITY, 0.0, 0.0], 0.0),
            Err(Refuse::Input)
        );
        sq.push(k, 1.0, &ok, 0.5).unwrap();
        assert_eq!(sq.readout_q(other, &ok), Err(Refuse::Kernel));
        assert_eq!(sq.readout_q(k, &ok[..2]), Err(Refuse::Arity));
    }

    #[test]
    fn accessors_and_counts() {
        let k = BlockKernel::new(2, 3, 6, 1e-3, 0.25).unwrap();
        assert_eq!(k.degree(), 2);
        assert_eq!(k.order(), 3);
        assert_eq!(k.pairs(), 6);
        assert_eq!(k.floor(), 1e-3);
        assert_eq!(k.leak(), 0.25);
        assert_eq!(k.blocks(), 2);
        assert_eq!(k.width(), 125);
        assert_eq!(k.slots(), 2 * 2 * 125 + 2);
        assert_eq!(k.start().slots(), k.slots());
        assert_eq!(k.start_q().unwrap().slots(), k.slots());
        // B6's table: (2n+1)^b.
        for (n, b, want) in [
            (1u32, 1u32, 3usize),
            (1, 2, 9),
            (1, 3, 27),
            (1, 4, 81),
            (2, 2, 25),
            (2, 3, 125),
            (4, 2, 81),
        ] {
            assert_eq!(width_of(n, b), Some(want));
        }
    }

    /// B1. The tensor product of the pairs' feature maps is a feature map of
    /// the block product, to the bound K1 is checked to.
    #[test]
    fn b1_feature_map_equals_block_product() {
        let mut worst = 0.0f64;
        for (n, b) in [
            (1u32, 1u32),
            (1, 2),
            (1, 3),
            (1, 5),
            (2, 2),
            (2, 3),
            (4, 2),
            (8, 1),
        ] {
            let k = BlockKernel::new(n, b, b, 1e-3, 0.0).unwrap();
            let peak = 2f64.powi((n * b) as i32);
            for j in 0..40usize {
                let a = key(j, b as usize);
                let c = key(j + 17, b as usize);
                let got = dot(&k.features(&a), &k.features(&c));
                let deltas: Vec<f64> = a.iter().zip(&c).map(|(x, y)| x - y).collect();
                let want = block_value(n, &deltas);
                worst = worst.max((got - want).abs() / peak);
            }
            // At Δ = 0 the block product is its peak, 2^(nb).
            let zero = vec![0.0; b as usize];
            assert!((block_value(n, &zero) - peak).abs() < 1e-9 * peak);
            assert_eq!(k.features(&zero).len(), k.width());
        }
        println!("B1 max |feature − product| / 2^(nb): {worst:.2e} (bound 1e-12)");
        assert!(worst < 1e-12, "worst {worst}");
    }

    /// With one pair and order 1 the block state is the pair kernel's state,
    /// bit for bit, in f64 and in Q32.31. This ties the new operator to the
    /// certified one.
    #[test]
    fn order_one_single_pair_is_the_pair_kernel_bit_for_bit() {
        for n in [1u32, 2, 4, 8] {
            for leak in [0.0f64, 2f64.powi(-10)] {
                let bk = BlockKernel::new(n, 1, 1, 1e-3, leak).unwrap();
                let pk = kernel::Kernel::new(n, 1e-3, leak).unwrap();
                let (mut b, mut p) = (bk.start(), pk.start());
                let (mut bq, mut pq) = (bk.start_q().unwrap(), pk.start_q());
                for j in 0..24usize {
                    let (w, th, v) = (
                        0.25 + 0.1 * (j % 5) as f64,
                        phase(j, 0),
                        (0.3 * j as f64).sin(),
                    );
                    b.push(bk, w, &[th], v).unwrap();
                    p.push(pk, w, th, v).unwrap();
                    bq.push(bk, w, &[th], v).unwrap();
                    pq.push(pk, w, th, v).unwrap();
                    let query = phase(j + 3, 0);
                    assert_eq!(
                        b.readout(bk, &[query]).unwrap().to_bits(),
                        p.readout(pk, query).unwrap().to_bits()
                    );
                    assert_eq!(
                        bq.readout_q(bk, &[query]).unwrap(),
                        pq.readout_q(pk, query).unwrap()
                    );
                }
                assert_eq!(bq.z(), pq.z());
                assert_eq!(bq.s(), pq.s());
                assert_eq!(bq.weight_sum(), pq.weight_sum());
                assert_eq!(bq.value_sum(), pq.value_sum());
            }
        }
    }

    /// The running state equals the direct sum, and a prefix read alone
    /// gives the same output (causality in f64).
    #[test]
    fn running_state_equals_the_direct_sum() {
        let mut worst = 0.0f64;
        for (n, b, pairs) in [
            (1u32, 1u32, 4u32),
            (1, 2, 4),
            (2, 2, 4),
            (1, 4, 4),
            (2, 3, 6),
        ] {
            let k = BlockKernel::new(n, b, pairs, 1e-3, 0.0).unwrap();
            let mut state = k.start();
            let (mut phases, mut weights, mut values) = (Vec::new(), Vec::new(), Vec::new());
            for j in 0..32usize {
                let th = key(j, pairs as usize);
                let (w, v) = (0.25 + 0.1 * (j % 5) as f64, (0.3 * j as f64).sin());
                state.push(k, w, &th, v).unwrap();
                phases.push(th.clone());
                weights.push(w);
                values.push(v);
                let (z, num) = direct(k, &phases, &weights, &values).unwrap();
                let got = state.readout(k, &th).unwrap();
                worst = worst.max((got - num / z).abs());
            }
        }
        println!("running − direct, max abs: {worst:.2e} (bound 1e-9)");
        assert!(worst < 1e-9, "worst {worst}");
    }

    /// B2. `Z ≥ ε Σ w` and the readout lies in the hull of the values, with
    /// every pair of every key at phase reversal from the query and with
    /// zero-weight keys interleaved.
    #[test]
    fn b2_normaliser_positive_and_readout_in_the_hull() {
        let eps = 1e-3;
        let mut min_margin = f64::INFINITY;
        for (n, b, pairs) in [
            (1u32, 1u32, 4u32),
            (1, 2, 4),
            (2, 2, 4),
            (1, 4, 4),
            (4, 2, 4),
        ] {
            let k = BlockKernel::new(n, b, pairs, eps, 0.0).unwrap();
            for trial in 0..4usize {
                let query: Vec<f64> = (0..pairs as usize)
                    .map(|p| 0.2 * trial as f64 + 0.3 * p as f64)
                    .collect();
                let mut state = k.start();
                let (mut lo, mut hi, mut wsum) = (f64::INFINITY, f64::NEG_INFINITY, 0.0);
                let (mut phases, mut weights, mut values) = (Vec::new(), Vec::new(), Vec::new());
                for j in 0..32usize {
                    let th: Vec<f64> = if trial % 2 == 1 {
                        query
                            .iter()
                            .map(|q| q + PI + 0.01 * (j as f64 - 16.0))
                            .collect()
                    } else {
                        key(j, pairs as usize)
                    };
                    let w = if j % 4 == 3 {
                        0.0
                    } else {
                        0.25 + 0.1 * (j % 5) as f64
                    };
                    let v = (0.3 * j as f64).sin();
                    state.push(k, w, &th, v).unwrap();
                    if w > 0.0 {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                    wsum += w;
                    phases.push(th);
                    weights.push(w);
                    values.push(v);
                }
                phases.push(query.clone());
                weights.push(0.0);
                values.push(0.0);
                let (z, _) = direct(k, &phases, &weights, &values).unwrap();
                min_margin = min_margin.min(z / (eps * wsum));
                let out = state.readout(k, &query).unwrap();
                assert!(
                    out >= lo - 1e-9 && out <= hi + 1e-9,
                    "{out} outside [{lo}, {hi}]"
                );
            }
        }
        println!("B2 min Z / (ε Σ w): {min_margin:.6} (proof: ≥ 1)");
        assert!(min_margin >= 1.0 - 1e-9, "margin {min_margin}");
    }

    /// B3. The sum over pairs cannot tell a conjunction; the product can.
    ///
    /// Key A is aligned with the query on half the pairs and reversed on the
    /// other half. Key B is offset on every pair by the δ at which one pair
    /// scores half its peak. Order 1 scores them the same for every `P` and
    /// `n`; order `P` scores A zero and B `2^((n−1)P)`.
    #[test]
    fn b3_the_sum_ties_what_the_product_separates() {
        // Every (n, P) here has (2n+1)^P within MAX_WIDTH, so order P exists.
        for (n, pairs) in [(1u32, 2u32), (1, 4), (1, 6), (2, 2), (2, 4), (4, 2)] {
            let half = 2.0 * (2f64.powf(-1.0 / (2.0 * n as f64))).acos();
            let a: Vec<f64> = (0..pairs)
                .map(|p| if p % 2 == 0 { 0.0 } else { PI })
                .collect();
            let b = vec![half; pairs as usize];
            let sum = BlockKernel::new(n, 1, pairs, 1e-3, 0.0).unwrap();
            let prod = BlockKernel::new(n, pairs, pairs, 1e-3, 0.0).unwrap();
            let peak = 2f64.powi(n as i32);
            let (sa, sb) = (head_value(sum, &a).unwrap(), head_value(sum, &b).unwrap());
            assert!(
                (sa - sb).abs() < 1e-9 * peak * pairs as f64,
                "n {n} P {pairs}: {sa} vs {sb}"
            );
            let (pa, pb) = (head_value(prod, &a).unwrap(), head_value(prod, &b).unwrap());
            let want = 2f64.powi(((n - 1) * pairs) as i32);
            assert!(pa.abs() < 1e-9 * want.max(1.0), "A under the product: {pa}");
            assert!(
                (pb - want).abs() < 1e-9 * want,
                "B under the product: {pb} vs {want}"
            );

            // The same thing as a readout: A carries +1, B carries −1,
            // the query sits at phase 0 on every pair.
            let query = vec![0.0; pairs as usize];
            let mut s1 = sum.start();
            s1.push(sum, 1.0, &a, 1.0).unwrap();
            s1.push(sum, 1.0, &b, -1.0).unwrap();
            assert!(
                s1.readout(sum, &query).unwrap().abs() < 1e-9,
                "the sum does not tie"
            );
            let mut sp = prod.start();
            sp.push(prod, 1.0, &a, 1.0).unwrap();
            sp.push(prod, 1.0, &b, -1.0).unwrap();
            let out = sp.readout(prod, &query).unwrap();
            // A contributes the floor alone: out = (ε − (ε + want)) / (2ε + want).
            let exact = -want / (2e-3 + want);
            assert!(
                (out - exact).abs() < 1e-9,
                "product readout {out} vs {exact}"
            );
        }
    }

    /// B3, the general statement. A sum over pairs has a zero mixed second
    /// difference in any two pairs; the product of two pairs has
    /// `[g(a) − g(b)] [g(c) − g(d)]`.
    #[test]
    fn b3_mixed_second_difference() {
        let n = 2u32;
        let g = |d: f64| kernel::kernel_value(n, d);
        let sum = BlockKernel::new(n, 1, 2, 1e-3, 0.0).unwrap();
        let prod = BlockKernel::new(n, 2, 2, 1e-3, 0.0).unwrap();
        let mut worst_sum = 0.0f64;
        for i in 0..12usize {
            let (a, b, c, d) = (
                0.2 * i as f64,
                0.9 + 0.1 * i as f64,
                1.7 - 0.15 * i as f64,
                0.4 + 0.25 * i as f64,
            );
            let mixed = |k: BlockKernel| {
                head_value(k, &[a, c]).unwrap()
                    - head_value(k, &[a, d]).unwrap()
                    - head_value(k, &[b, c]).unwrap()
                    + head_value(k, &[b, d]).unwrap()
            };
            worst_sum = worst_sum.max(mixed(sum).abs());
            let want = (g(a) - g(b)) * (g(c) - g(d));
            assert!(
                (mixed(prod) - want).abs() < 1e-9,
                "product interaction {} vs {want}",
                mixed(prod)
            );
        }
        assert!(worst_sum < 1e-12, "the sum has an interaction: {worst_sum}");
    }

    /// B5. On the half interval of every pair the normalised block product
    /// is bracketed as K6 brackets one pair, with the sums over the block's
    /// pairs in the exponents.
    #[test]
    fn b5_softmax_sandwich_on_the_half_interval() {
        for n in [1u32, 2, 4, 8] {
            for b in [1usize, 2, 3, 4] {
                for i in 0..200usize {
                    // Every |Δ_p| ≤ π/2, so every x_p ≤ 1/2.
                    let deltas: Vec<f64> = (0..b)
                        .map(|p| (PI / 2.0) * (((i * (p + 3) * 37) % 201) as f64 / 100.0 - 1.0))
                        .collect();
                    let xs: Vec<f64> = deltas.iter().map(|d| (1.0 - d.cos()) / 2.0).collect();
                    let sx: f64 = xs.iter().sum();
                    let sx2: f64 = xs.iter().map(|x| x * x).sum();
                    let nf = n as f64;
                    let mid = block_value(n, &deltas) / 2f64.powi((n as usize * b) as i32);
                    let (lower, upper) = ((-nf * sx - nf * sx2).exp(), (-nf * sx).exp());
                    assert!(
                        lower <= mid * (1.0 + 1e-12) && mid <= upper * (1.0 + 1e-12),
                        "n {n} b {b}: {lower} {mid} {upper}"
                    );
                    // The upper bracket is softmax over the summed cosine at inverse temperature n/2.
                    let soft =
                        ((nf / 2.0) * deltas.iter().map(|d| d.cos() - 1.0).sum::<f64>()).exp();
                    assert!((soft - upper).abs() <= 1e-12 * upper.max(1e-300));
                }
            }
        }
    }

    /// B7. Along the diagonal (the same offset on every pair) the block of
    /// `b` pairs at degree `n` is exactly the one pair at degree `n·b`:
    /// same half width, `2 arccos(2^(−1/(2nb)))`. Order buys interaction,
    /// not sharpness.
    #[test]
    fn b7_diagonal_sharpness_is_degree_times_order() {
        for (n, b) in [(1u32, 2usize), (1, 4), (2, 2), (2, 3), (4, 2)] {
            for i in 0..100usize {
                let d = -PI + 2.0 * PI * (i as f64) / 99.0;
                let block = block_value(n, &vec![d; b]);
                let pair = kernel::kernel_value(n * b as u32, d);
                assert!((block - pair).abs() < 1e-9 * 2f64.powi((n as usize * b) as i32));
            }
            let half = 2.0 * (2f64.powf(-1.0 / (2.0 * (n as usize * b) as f64))).acos();
            let at = block_value(n, &vec![half; b]) / 2f64.powi((n as usize * b) as i32);
            assert!((at - 0.5).abs() < 1e-12, "half maximum at {half}: {at}");
        }
    }

    /// Causality in Q32.31: the readout at position t is bit-identical
    /// whatever follows t.
    #[test]
    fn causality_q32_readout_is_bit_identical_under_suffix() {
        for (n, b, pairs) in [(1u32, 2u32, 4u32), (2, 2, 4), (1, 3, 6)] {
            let k = BlockKernel::new(n, b, pairs, 1e-3, 2f64.powi(-10)).unwrap();
            let mut prefix = k.start_q().unwrap();
            let mut snapshots = Vec::new();
            for j in 0..16usize {
                let th = key(j, pairs as usize);
                prefix
                    .push(k, 0.25 + 0.1 * (j % 5) as f64, &th, (0.3 * j as f64).sin())
                    .unwrap();
                snapshots.push((prefix.clone(), prefix.readout_q(k, &th).unwrap()));
            }
            for (suffix_seed, t) in [(100usize, 3usize), (200, 9), (300, 15)] {
                let (state_t, read_t) = &snapshots[t];
                // Rebuild the prefix to t, then run two different suffixes.
                let mut again = k.start_q().unwrap();
                for j in 0..=t {
                    let th = key(j, pairs as usize);
                    again
                        .push(k, 0.25 + 0.1 * (j % 5) as f64, &th, (0.3 * j as f64).sin())
                        .unwrap();
                }
                assert_eq!(&again, state_t);
                assert_eq!(
                    again.readout_q(k, &key(t, pairs as usize)).unwrap(),
                    *read_t
                );
                let mut longer = again.clone();
                for j in 0..8usize {
                    longer
                        .push(k, 0.5, &key(suffix_seed + j, pairs as usize), 0.7)
                        .unwrap();
                }
                assert_ne!(longer, again, "the suffix changed nothing");
                // What follows t reaches the state only through later pushes:
                // the state and the readout at t above were rebuilt from the
                // first t + 1 keys alone.
            }
        }
    }

    /// The Q32.31 readout against f64, on inputs away from the reversal.
    #[test]
    fn q32_readout_against_f64() {
        let mut worst = 0.0f64;
        for (n, b, pairs) in [
            (1u32, 1u32, 4u32),
            (1, 2, 4),
            (2, 2, 4),
            (1, 4, 4),
            (2, 3, 6),
        ] {
            let k = BlockKernel::new(n, b, pairs, 1e-3, 0.0).unwrap();
            let (mut f, mut qd) = (k.start(), k.start_q().unwrap());
            for j in 0..24usize {
                // Keys within a quarter turn of the query on every pair.
                let th: Vec<f64> = (0..pairs as usize)
                    .map(|p| 0.3 * p as f64 + 0.03 * ((j * (p + 1)) % 11) as f64)
                    .collect();
                let (w, v) = (0.25 + 0.1 * (j % 5) as f64, (0.3 * j as f64).sin());
                f.push(k, w, &th, v).unwrap();
                qd.push(k, w, &th, v).unwrap();
            }
            let query: Vec<f64> = (0..pairs as usize).map(|p| 0.3 * p as f64 + 0.1).collect();
            let (a, c) = (
                f.readout(k, &query).unwrap(),
                qd.readout(k, &query).unwrap(),
            );
            worst = worst.max((a - c).abs());
        }
        println!("Q32.31 readout − f64, max abs: {worst:.2e} (bound 1e-7)");
        assert!(worst < 1e-7, "worst {worst}");
    }

    #[test]
    fn q32_overflow_is_refused_and_leaves_the_state() {
        let k = BlockKernel::new(2, 2, 2, 1e-3, 0.0).unwrap();
        let mut state = k.start_q().unwrap();
        let big = 1.5e8;
        let th = [0.1, 0.2];
        let mut pushed = 0usize;
        loop {
            let before = state.clone();
            match state.push(k, big, &th, 1.0) {
                Ok(()) => pushed += 1,
                Err(err) => {
                    assert_eq!(err, Refuse::Overflow);
                    assert_eq!(state, before, "a refused push changed the state");
                    break;
                }
            }
            assert!(pushed < 1000, "no overflow after 1000 pushes");
        }
        assert!(pushed >= 1, "the first push overflowed");
        // A weight outside Q32.31 is refused before anything is computed.
        let before = state.clone();
        assert_eq!(state.push(k, 5e9, &th, 1.0), Err(Refuse::Overflow));
        assert_eq!(state, before);
    }

    /// B6. The state has the stated number of words after one key and after
    /// ten thousand, and the leak keeps it bounded.
    #[test]
    fn b6_fixed_size_state_10000_keys() {
        let k = BlockKernel::new(2, 2, 4, 1e-3, 2f64.powi(-6)).unwrap();
        let mut state = k.start_q().unwrap();
        let want = 2 * 2 * 25 + 2;
        for j in 0..10_000usize {
            state
                .push(k, 0.5, &key(j, 4), (0.3 * j as f64).sin())
                .unwrap();
            if j == 0 || j == 9_999 {
                assert_eq!(state.slots(), want);
                assert_eq!(state.z().len() + state.s().len() + 2, want);
            }
        }
        // Leak ρ: Σ w tends to W / ρ = 0.5 · 64 = 32.
        let w = state.weight_sum().to_f64();
        assert!((w - 32.0).abs() < 1e-3, "weight sum {w}");
        let out = state.readout(k, &key(10_000, 4)).unwrap();
        assert!(
            (-1.0..=1.0).contains(&out),
            "readout {out} outside the hull"
        );
    }

    #[test]
    fn leak_is_applied_and_is_not_a_default() {
        let k0 = BlockKernel::new(1, 2, 2, 1e-3, 0.0).unwrap();
        let k1 = BlockKernel::new(1, 2, 2, 1e-3, 0.5).unwrap();
        let (mut a, mut b) = (k0.start(), k1.start());
        for j in 0..3usize {
            a.push(k0, 1.0, &key(j, 2), j as f64).unwrap();
            b.push(k1, 1.0, &key(j, 2), j as f64).unwrap();
        }
        // Without a leak every key weighs the same; with ρ = ½ the last key weighs most.
        assert!((a.w - 3.0).abs() < 1e-12);
        assert!((b.w - 1.75).abs() < 1e-12);
        assert_ne!(
            a.readout(k0, &key(2, 2)).unwrap(),
            b.readout(k1, &key(2, 2)).unwrap()
        );
    }

    #[test]
    fn direct_refuses_what_it_cannot_sum() {
        let k = BlockKernel::new(1, 2, 2, 1e-3, 0.0).unwrap();
        assert_eq!(direct(k, &[], &[], &[]), Err(Refuse::Empty));
        assert_eq!(
            direct(k, &[vec![0.0, 0.0]], &[], &[1.0]),
            Err(Refuse::Input)
        );
        assert_eq!(direct(k, &[vec![0.0]], &[1.0], &[1.0]), Err(Refuse::Arity));
        assert_eq!(
            direct(k, &[vec![0.0], vec![0.0, 0.0]], &[1.0, 1.0], &[1.0, 1.0]),
            Err(Refuse::Arity)
        );
        assert_eq!(head_value(k, &[0.0]), Err(Refuse::Arity));
    }

    #[test]
    fn kernel_refusals_map_by_name() {
        assert_eq!(Refuse::from(kernel::Refuse::Degree), Refuse::Degree);
        assert_eq!(Refuse::from(kernel::Refuse::Floor), Refuse::Floor);
        assert_eq!(Refuse::from(kernel::Refuse::Leak), Refuse::Leak);
        assert_eq!(Refuse::from(kernel::Refuse::Input), Refuse::Input);
        assert_eq!(Refuse::from(kernel::Refuse::Empty), Refuse::Empty);
        assert_eq!(Refuse::from(kernel::Refuse::Overflow), Refuse::Overflow);
    }

    // ---- Added after the R15 review of BLOCK-1 (evidence/review/block-1-R15.txt) ----

    /// A seeded draw in `[0, 1)`.
    fn draw(g: &mut u64) -> f64 {
        *g = g
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*g >> 11) as f64 / (1u64 << 53) as f64
    }

    /// `count` keys within `spread` of the reversal of `query` on every pair,
    /// with weights in `[0.25, 1.25)` and values in `[-1, 1)`. One key is the
    /// sharp case: the hull is a point, so the readout must be its value.
    fn reversal_keys(
        query: &[f64],
        g: &mut u64,
        spread: f64,
        count: usize,
    ) -> Vec<(Vec<f64>, f64, f64)> {
        (0..count)
            .map(|_| {
                let th = query
                    .iter()
                    .map(|q| q + std::f64::consts::PI + spread * (2.0 * draw(g) - 1.0))
                    .collect();
                (th, 0.25 + draw(g), 2.0 * draw(g) - 1.0)
            })
            .collect()
    }

    /// How far outside the hull of `values` a readout lies; 0 when inside.
    fn beyond(read: f64, values: &[f64]) -> f64 {
        let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (lo - read).max(read - hi).max(0.0)
    }

    /// [`beyond`] as a share of the largest stored magnitude: floating point
    /// keeps a relative error.
    fn outside(read: f64, values: &[f64]) -> f64 {
        beyond(read, values) / values.iter().fold(0.0f64, |m, v| m.max(v.abs()))
    }

    /// [`beyond`] as a share of the largest stored magnitude or of 1,
    /// whichever is larger: fixed point keeps an absolute error, so a value
    /// far below 1 is read to the grid's accuracy and not to its own.
    fn outside_q(read: f64, values: &[f64]) -> f64 {
        beyond(read, values) / values.iter().fold(1.0f64, |m, v| m.max(v.abs()))
    }

    /// The floor `new` accepts for this kernel and no smaller.
    fn f64_edge(n: u32, b: u32, pairs: u32) -> f64 {
        f64::from(pairs / b) * 2f64.powi((n * b) as i32 + F64_GUARD_BITS - 53)
    }

    /// The floor `start_q` accepts for this kernel and no smaller.
    fn q_edge(n: u32, b: u32, pairs: u32) -> f64 {
        let width = f64::from(2 * n + 1).powi(b as i32);
        let half = ((n * b).div_ceil(2) + Q_GUARD_BITS) as i32;
        f64::from(pairs / b) * width * 2f64.powi(half - 31)
    }

    /// R15 F1: at and near phase reversal the true kernel is close to 0 and
    /// the feature sum's rounding error is all that is left of it. At the
    /// smallest floor `new` accepts, the f64 readout stays inside the hull of
    /// the values to 2^-12 of the largest magnitude.
    #[test]
    fn reversal_stays_in_the_hull_f64() {
        let mut worst = 0.0f64;
        let mut g = 20_261_223u64;
        for (n, b, pairs) in [
            (1u32, 2u32, 2u32),
            (4, 2, 2),
            (8, 2, 2),
            (15, 2, 2),
            (31, 1, 2),
            (5, 3, 3),
            (2, 5, 5),
            (1, 7, 7),
            (16, 1, 4),
        ] {
            for eps in [f64_edge(n, b, pairs), 1e-3] {
                if eps < f64_edge(n, b, pairs) {
                    continue;
                }
                let k = BlockKernel::new(n, b, pairs, eps, 0.0).unwrap();
                let mut here = 0.0f64;
                for state in 0..200 {
                    let query: Vec<f64> = (0..pairs).map(|_| 6.0 * draw(&mut g)).collect();
                    let spread = [0.0, 1e-6, 0.05, 0.2][state % 4];
                    let keys = reversal_keys(&query, &mut g, spread, [1, 4][state / 4 % 2]);
                    let mut f = k.start();
                    for (th, w, v) in &keys {
                        f.push(k, *w, th, *v).unwrap();
                    }
                    let values: Vec<f64> = keys.iter().map(|x| x.2).collect();
                    let out = outside(f.readout(k, &query).unwrap(), &values);
                    worst = worst.max(out);
                    here = here.max(out);
                }
                println!("  f64 ({n}, {b}) P={pairs} eps={eps:.3e}: worst {here:.2e}");
            }
        }
        println!("f64 readout outside the hull at reversal, worst share: {worst:.2e}");
        assert!(worst <= 2f64.powi(-12), "worst {worst}");
    }

    /// The same for Q32.31 at the smallest floor `start_q` accepts: every
    /// readout the path gives is inside the hull to 2^-9 of the largest
    /// magnitude or of 1. A state whose normaliser is under the grid's line
    /// is refused by name and counted; states of unit weight and more are
    /// never refused.
    #[test]
    fn reversal_stays_in_the_hull_q32() {
        let (mut worst, mut refused) = (0.0f64, 0usize);
        let mut g = 20_261_224u64;
        for (n, b, pairs) in [
            (1u32, 1u32, 2u32),
            (1, 2, 2),
            (2, 2, 2),
            (4, 2, 2),
            (10, 1, 2),
            (2, 4, 4),
            (1, 7, 7),
            (2, 3, 6),
            (8, 1, 4),
        ] {
            for eps in [q_edge(n, b, pairs), 1e-3] {
                if eps < q_edge(n, b, pairs) {
                    continue;
                }
                let k = BlockKernel::new(n, b, pairs, eps, 0.0).unwrap();
                let mut here = 0.0f64;
                for state in 0..200 {
                    let query: Vec<f64> = (0..pairs).map(|_| 6.0 * draw(&mut g)).collect();
                    let spread = [0.0, 1e-6, 0.05, 0.2][state % 4];
                    let mut keys = reversal_keys(&query, &mut g, spread, [1, 4][state / 4 % 2]);
                    // Weights of 1 and more, or, in a quarter of the states,
                    // a hundredth of that, which the line refuses at reversal.
                    let scale = if state / 8 % 4 == 3 { 0.01 } else { 1.0 };
                    for key in &mut keys {
                        key.1 = (key.1 + 0.75) * scale;
                    }
                    let mut qd = k.start_q().unwrap();
                    for (th, w, v) in &keys {
                        qd.push(k, *w, th, *v).unwrap();
                    }
                    let values: Vec<f64> = keys.iter().map(|x| x.2).collect();
                    let light = keys.iter().map(|x| x.1).sum::<f64>() < 1.0;
                    let out = match qd.readout(k, &query) {
                        Ok(r) => outside_q(r, &values),
                        Err(Refuse::Resolution) if light => {
                            refused += 1;
                            0.0
                        }
                        Err(e) => panic!("({n}, {b}) eps {eps:e}: {e:?}"),
                    };
                    worst = worst.max(out);
                    here = here.max(out);
                }
                println!("  Q32.31 ({n}, {b}) P={pairs} eps={eps:.3e}: worst {here:.2e}");
            }
        }
        println!(
            "Q32.31 readout outside the hull at reversal, worst share: {worst:.2e}; \
             {refused} light states refused"
        );
        assert!(worst <= 2f64.powi(-9), "worst {worst}");
        assert!(refused > 0, "no state reached the grid's line");
    }

    /// The rule itself: what each path refuses, at and either side of its
    /// edge, and the two other things Q32.31 cannot hold.
    #[test]
    fn what_a_path_cannot_resolve_is_refused() {
        // f64: at 10^-3 and one block the rule admits nb <= 29.
        assert!(BlockKernel::new(29, 1, 1, 1e-3, 0.0).is_ok());
        for (n, b, pairs) in [(30u32, 1u32, 1u32), (32, 1, 1), (24, 2, 2), (29, 1, 2)] {
            assert_eq!(
                BlockKernel::new(n, b, pairs, 1e-3, 0.0),
                Err(Refuse::Resolution),
                "({n}, {b}, {pairs})"
            );
        }
        assert!(BlockKernel::new(24, 2, 2, f64_edge(24, 2, 2), 0.0).is_ok());
        let under = f64_edge(4, 2, 2) * (1.0 - 1e-12);
        assert_eq!(
            BlockKernel::new(4, 2, 2, under, 0.0),
            Err(Refuse::Resolution)
        );
        // More blocks need a higher floor: 64 blocks of (4, 2) at 2^-20 are refused.
        assert!(BlockKernel::new(4, 2, 2, 2f64.powi(-31), 0.0).is_ok());
        assert_eq!(
            BlockKernel::new(4, 2, 128, 2f64.powi(-31), 0.0),
            Err(Refuse::Resolution)
        );
        // Q32.31: at 10^-3 the floor carries a unit of weight for R <= 2,097.
        let q_ok = |n, b| BlockKernel::new(n, b, b, 1e-3, 0.0).unwrap().start_q();
        for (n, b) in [(8u32, 1u32), (12, 1), (4, 2), (2, 3), (1, 4), (1, 5)] {
            assert!(q_ok(n, b).is_ok(), "({n}, {b})");
        }
        for (n, b) in [
            (13u32, 1u32),
            (5, 2),
            (8, 2),
            (3, 3),
            (2, 4),
            (1, 6),
            (16, 1),
        ] {
            assert_eq!(q_ok(n, b).unwrap_err(), Refuse::Resolution, "({n}, {b})");
        }
        // At the edge exactly, and just under it. A floor below the Q32.31
        // step is under every edge; the f64 path accepts it.
        let at = BlockKernel::new(1, 2, 2, q_edge(1, 2, 2), 0.0).unwrap();
        assert!(at.start_q().is_ok());
        let below = BlockKernel::new(1, 2, 2, q_edge(1, 2, 2) * 0.999, 0.0).unwrap();
        assert_eq!(below.start_q().unwrap_err(), Refuse::Resolution);
        let k = BlockKernel::new(1, 2, 2, 1e-10, 0.0).unwrap();
        assert_eq!(k.start_q().unwrap_err(), Refuse::Resolution);
        // The line is on the normaliser: at the edge floor a key of unit
        // weight at exact reversal is read, and a key of a hundredth is not.
        let th = [0.3, 0.4];
        let query = [0.3 + std::f64::consts::PI, 0.4 + std::f64::consts::PI];
        let mut heavy = at.start_q().unwrap();
        heavy.push(at, 1.5, &th, 0.5).unwrap();
        assert!((heavy.readout(at, &query).unwrap() - 0.5).abs() < 2f64.powi(-9));
        let mut light = at.start_q().unwrap();
        light.push(at, 0.01, &th, 0.5).unwrap();
        assert_eq!(light.readout_q(at, &query), Err(Refuse::Resolution));
        // Away from reversal the same light state has a normaliser to read.
        assert!((light.readout(at, &th).unwrap() - 0.5).abs() < 2f64.powi(-9));
        // A leak and a weight under one unit of 2^-31 would vanish.
        let leaky = BlockKernel::new(1, 2, 2, 1e-3, 1e-12).unwrap();
        assert_eq!(leaky.start_q().unwrap_err(), Refuse::Resolution);
        let k = BlockKernel::new(1, 2, 2, 1e-3, 0.0).unwrap();
        let mut qd = k.start_q().unwrap();
        let before = qd.clone();
        assert_eq!(qd.push(k, 1e-12, &[0.1, 0.2], 0.5), Err(Refuse::Resolution));
        assert_eq!(qd, before);
        qd.push(k, 0.0, &[0.1, 0.2], 0.5).unwrap();
        // The largest pair count is accepted.
        assert!(BlockKernel::new(1, 1, MAX_PAIRS, 1e-3, 0.0).is_ok());
    }

    /// A state no push can reach, to show the two readout faults by name: a
    /// normaliser that is not positive, and a quotient that leaves Q32.31
    /// (where `om_fixed::cordic::div` would saturate).
    #[test]
    fn a_readout_that_cannot_be_trusted_is_refused_by_name() {
        let k = BlockKernel::new(1, 2, 2, 1e-3, 0.0).unwrap();
        let th = [0.1, 0.2];
        let mut qd = k.start_q().unwrap();
        qd.push(k, 1.0, &th, 0.5).unwrap();
        let query = k.features_q(&th).unwrap();
        let mut negative = qd.clone();
        negative.z = query.iter().map(|x| Q32_31(-x.0)).collect();
        assert_eq!(negative.readout_q(k, &th), Err(Refuse::Sign));
        let mut huge = qd.clone();
        huge.z = vec![Q32_31::ZERO; query.len()];
        huge.s = query.iter().map(|x| Q32_31(x.0 << 22)).collect();
        assert_eq!(huge.readout_q(k, &th), Err(Refuse::Overflow));
        // The same quotient where it fits is the saturating divide's word.
        let (z, num) = qd.sums(k, &th).unwrap();
        assert_eq!(qd.readout_q(k, &th).unwrap(), om_fixed::cordic::div(num, z));

        let mut f = k.start();
        f.push(k, 1.0, &th, 0.5).unwrap();
        let features = k.features(&th);
        let mut negative = f.clone();
        negative.z = features.iter().map(|x| -x).collect();
        assert_eq!(negative.readout(k, &th), Err(Refuse::Sign));
        let mut broken = f.clone();
        broken.s[0] = f64::INFINITY;
        assert_eq!(broken.readout(k, &th), Err(Refuse::Overflow));
        // A push whose sums leave f64 is refused and changes nothing: a
        // product that is not finite, and a second weight of 1e308 (the first
        // is stored; together they would read as NaN).
        let before = f.clone();
        assert_eq!(f.push(k, 1e308, &th, 1e308), Err(Refuse::Overflow));
        assert_eq!(f, before);
        let mut heavy = k.start();
        heavy.push(k, 1e308, &th, 0.5).unwrap();
        let before = heavy.clone();
        assert_eq!(heavy.push(k, 1e308, &th, 0.5), Err(Refuse::Overflow));
        assert_eq!(heavy, before);
        // One such weight is stored, but its kernel sum leaves f64: the
        // readout refuses by name where it would have read NaN or infinity.
        assert_eq!(heavy.readout(k, &th), Err(Refuse::Overflow));
    }

    /// The reversal tests have teeth: with the rule bypassed (kernels that
    /// `new` and `start_q` refuse, built here by hand, and the Q32.31 quotient
    /// taken without the line), one key at reversal is read far from its
    /// value or with a normaliser of the wrong sign. This is the fault the
    /// R15 review found (F1), kept as a test of the rule's reason.
    #[test]
    fn without_the_floor_rule_reversal_leaves_the_hull() {
        let by_hand = |n: u32, b: u32| BlockKernel {
            n,
            order: b,
            pairs: b,
            width: width_of(n, b).unwrap(),
            eps: 1e-3,
            leak: 0.0,
        };
        let (wide, deep) = (by_hand(24, 2), by_hand(16, 2));
        assert_eq!(
            BlockKernel::new(24, 2, 2, 1e-3, 0.0),
            Err(Refuse::Resolution)
        );
        let accepted_in_f64 = BlockKernel::new(12, 2, 2, 1e-3, 0.0).unwrap();
        assert_eq!(accepted_in_f64.start_q(), Err(Refuse::Resolution));
        let mut g = 20_261_225u64;
        let (mut f64_bad, mut q_bad, mut q_refused) = (0, 0, 0);
        for _ in 0..200 {
            let query = [6.0 * draw(&mut g), 6.0 * draw(&mut g)];
            let keys = reversal_keys(&query, &mut g, 0.2, 1);
            let values: Vec<f64> = keys.iter().map(|x| x.2).collect();
            let mut f = wide.start();
            let mut qd = BlockRunningQ {
                kernel: deep,
                z: vec![Q32_31::ZERO; deep.width()],
                s: vec![Q32_31::ZERO; deep.width()],
                w: Q32_31::ZERO,
                wv: Q32_31::ZERO,
            };
            for (th, w, v) in &keys {
                f.push(wide, *w, th, *v).unwrap();
                qd.push(deep, *w, th, *v).unwrap();
            }
            match f.readout(wide, &query) {
                Ok(r) if outside(r, &values) <= 2f64.powi(-12) => {}
                _ => f64_bad += 1,
            }
            // The quotient the path would give with no line.
            let (z, num) = qd.sums(deep, &query).unwrap();
            let unguarded = num.to_f64() / z.to_f64();
            if z.0 <= 0 || outside_q(unguarded, &values) > 2f64.powi(-9) {
                q_bad += 1;
            }
            // With the line, every one of them is refused by name.
            if matches!(
                qd.readout_q(deep, &query),
                Err(Refuse::Resolution | Refuse::Sign)
            ) {
                q_refused += 1;
            }
        }
        println!(
            "without the rule: f64 (24, 2) bad in {f64_bad} of 200; Q32.31 (16, 2) bad in \
             {q_bad}, refused with the line in {q_refused}"
        );
        assert!(f64_bad > 100 && q_bad > 100, "{f64_bad} {q_bad}");
        assert_eq!(q_refused, 200);
    }

    /// The reviewer's test for a checked product (R15 review, mutant R2): at
    /// `n = 2` a feature is sqrt(2) at phase 0, so `wf v` leaves Q32.31 while
    /// `w v` fits. A saturating product would be stored without a refusal.
    #[test]
    fn a_value_product_that_overflows_is_refused() {
        let k = BlockKernel::new(2, 1, 1, 1e-3, 0.0).unwrap();
        let mut qd = k.start_q().unwrap();
        let before = qd.clone();
        assert_eq!(qd.push(k, 1.0, &[0.0], 3.5e9), Err(Refuse::Overflow));
        assert_eq!(qd, before);
        qd.push(k, 0.5, &[0.3], -0.25).unwrap();
        let before = qd.clone();
        assert_eq!(qd.push(k, 1.0, &[0.0], 3.5e9), Err(Refuse::Overflow));
        assert_eq!(qd, before);
    }

    /// The reviewer's test for the f64 push (mutant R3): a refused push leaves
    /// the state, leak included.
    #[test]
    fn a_refused_f64_push_leaves_the_state() {
        let k = BlockKernel::new(1, 2, 2, 1e-3, 0.5).unwrap();
        let mut f = k.start();
        f.push(k, 1.0, &[0.1, 0.2], 0.5).unwrap();
        let before = f.clone();
        assert_eq!(f.push(k, 1.0, &[0.1], 0.5), Err(Refuse::Arity));
        assert_eq!(f.push(k, 1.0, &[0.1, f64::NAN], 0.5), Err(Refuse::Input));
        assert_eq!(f.push(k, -1.0, &[0.1, 0.2], 0.5), Err(Refuse::Input));
        assert_eq!(f, before);
    }

    /// The reviewer's test for the guard (mutant R4): a kernel that differs in
    /// degree only, floor only or leak only is another kernel.
    #[test]
    fn a_state_knows_its_kernel_by_every_argument() {
        let k = BlockKernel::new(2, 1, 2, 1e-3, 0.0).unwrap();
        let (mut f, mut qd) = (k.start(), k.start_q().unwrap());
        f.push(k, 1.0, &[0.1, 0.2], 0.5).unwrap();
        qd.push(k, 1.0, &[0.1, 0.2], 0.5).unwrap();
        for other in [
            BlockKernel::new(1, 1, 2, 1e-3, 0.0).unwrap(),
            BlockKernel::new(2, 1, 2, 2e-3, 0.0).unwrap(),
            BlockKernel::new(2, 1, 2, 1e-3, 0.25).unwrap(),
            BlockKernel::new(2, 2, 2, 1e-3, 0.0).unwrap(),
        ] {
            assert_eq!(f.push(other, 1.0, &[0.1, 0.2], 0.5), Err(Refuse::Kernel));
            assert_eq!(f.readout(other, &[0.1, 0.2]), Err(Refuse::Kernel));
            assert_eq!(qd.push(other, 1.0, &[0.1, 0.2], 0.5), Err(Refuse::Kernel));
            assert_eq!(qd.readout_q(other, &[0.1, 0.2]), Err(Refuse::Kernel));
        }
    }

    /// `base + n (delta - from)`, word by word, in exact integers.
    fn add_scaled(
        base: &BlockRunningQ,
        delta: &BlockRunningQ,
        from: &BlockRunningQ,
        n: i64,
    ) -> BlockRunningQ {
        let f = |b: Q32_31, d: Q32_31, o: Q32_31| Q32_31(b.0 + n * (d.0 - o.0));
        let words = |b: &[Q32_31], d: &[Q32_31], o: &[Q32_31]| {
            b.iter()
                .zip(d)
                .zip(o)
                .map(|((b, d), o)| f(*b, *d, *o))
                .collect()
        };
        BlockRunningQ {
            kernel: base.kernel,
            z: words(&base.z, &delta.z, &from.z),
            s: words(&base.s, &delta.s, &from.s),
            w: f(base.w, delta.w, from.w),
            wv: f(base.wv, delta.wv, from.wv),
        }
    }

    /// The reviewer's test (R15 review, F4): a push refused at `wv` alone
    /// leaves the state. `n = 2`, one pair. Key 0 has weight 2 at a quarter
    /// turn. Then keys of weight four units of 2^-31 and value -(2^32 - 1):
    /// their first feature weighs what the weight does, so `s[0]` and `wv`
    /// fall together and `s[0]` keeps the lead key 0 gave it. After 2^29 of
    /// them (the state is set from the exact increment, which 200,000 real
    /// pushes confirm) one more key overflows `wv` and nothing else. Moving
    /// the assignment of `z` before that check, which the first audit called
    /// an equivalent mutant, would leave a changed state here.
    #[test]
    fn a_push_refused_at_the_value_sum_alone_leaves_the_state() {
        let k = BlockKernel::new(2, 1, 1, 1e-3, 0.0).unwrap();
        let tiny = 4.0 / 2_147_483_648.0;
        let theta = [0.8f64.atan2(0.6)];
        let big_neg = -4_294_967_295.0;
        let mut st = k.start_q().unwrap();
        st.push(k, 2.0, &[std::f64::consts::FRAC_PI_2], 1.0)
            .unwrap();
        let key0 = st.clone();
        st.push(k, tiny, &theta, big_neg).unwrap();
        let one = st.clone();
        for _ in 1..200_000 {
            st.push(k, tiny, &theta, big_neg).unwrap();
        }
        assert_eq!(st, add_scaled(&key0, &one, &key0, 200_000));
        let mut far = add_scaled(&key0, &one, &key0, 1 << 29);
        let before = far.clone();
        assert_eq!(
            far.push(k, tiny, &theta, -1_717_986_918.0),
            Err(Refuse::Overflow)
        );
        assert_eq!(far, before, "a push refused at wv left a changed state");
    }
}
