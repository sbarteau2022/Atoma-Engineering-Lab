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
//! Degree, order, pairs, floor and leak are arguments. None has a default.

use crate::kernel::{self, add, mul, phi, phi_q, q};
use om_ir::q32::Q32_31;

/// Why a call was refused. The name is the cause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refuse {
    /// `n` was 0 or above [`kernel::MAX_DEGREE`].
    Degree,
    /// The order `b` was 0, or the state was built for another kernel than
    /// the one passed.
    Order,
    /// `P` was 0, above [`MAX_PAIRS`], or not a multiple of the order.
    Pairs,
    /// `(2n+1)^b` is above [`MAX_WIDTH`]. B1 is checked to that width and no
    /// further.
    Width,
    /// `ε` was not finite and strictly positive. B2 needs that for `Z > 0`.
    Floor,
    /// `ρ` was not finite and inside `[0, 1)`.
    Leak,
    /// A phase, a weight or a value was not finite, or a weight was negative.
    Input,
    /// The number of phases given is not the kernel's `P`.
    Arity,
    /// No positive weight has been stored, so there is no readout.
    Empty,
    /// A Q32.31 value, product or sum left the representable range. The
    /// state is unchanged. Nothing is clamped.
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
    /// `(2n+1)^b ≤ MAX_WIDTH`, `ε > 0`, `ρ` in `[0, 1)`. Anything else is a
    /// refusal.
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

    pub fn start_q(self) -> BlockRunningQ {
        let len = self.blocks() * self.width();
        BlockRunningQ {
            kernel: self,
            z: vec![Q32_31::ZERO; len],
            s: vec![Q32_31::ZERO; len],
            w: Q32_31::ZERO,
            wv: Q32_31::ZERO,
        }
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

    /// Leak, then add the key. `phases` holds one phase per pair.
    pub fn push(
        &mut self,
        kernel: BlockKernel,
        weight: f64,
        phases: &[f64],
        value: f64,
    ) -> Result<(), Refuse> {
        if kernel != self.kernel {
            return Err(Refuse::Order);
        }
        if !weight.is_finite() || weight < 0.0 || !value.is_finite() {
            return Err(Refuse::Input);
        }
        kernel.check_phases(phases)?;
        let keep = 1.0 - kernel.leak;
        for x in &mut self.z {
            *x *= keep;
        }
        for x in &mut self.s {
            *x *= keep;
        }
        self.w *= keep;
        self.wv *= keep;
        let f = kernel.features(phases);
        for ((z, s), fi) in self.z.iter_mut().zip(self.s.iter_mut()).zip(&f) {
            *z += weight * fi;
            *s += weight * fi * value;
        }
        self.w += weight;
        self.wv += weight * value;
        Ok(())
    }

    /// Normalised readout at the query's phases. An empty state is
    /// [`Refuse::Empty`].
    pub fn readout(&self, kernel: BlockKernel, phases: &[f64]) -> Result<f64, Refuse> {
        if kernel != self.kernel {
            return Err(Refuse::Order);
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

    /// Leak, then add the key. Every product and sum is checked. On
    /// [`Refuse::Overflow`] the state is the one before the call.
    pub fn push(
        &mut self,
        kernel: BlockKernel,
        weight: f64,
        phases: &[f64],
        value: f64,
    ) -> Result<(), Refuse> {
        if kernel != self.kernel {
            return Err(Refuse::Order);
        }
        if !weight.is_finite() || weight < 0.0 || !value.is_finite() {
            return Err(Refuse::Input);
        }
        kernel.check_phases(phases)?;
        let keep = q(1.0 - kernel.leak)?;
        let wq = q(weight)?;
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

    /// The readout as a Q32.31 word, before it is widened to `f64`.
    pub fn readout_q(&self, kernel: BlockKernel, phases: &[f64]) -> Result<Q32_31, Refuse> {
        if kernel != self.kernel {
            return Err(Refuse::Order);
        }
        kernel.check_phases(phases)?;
        if self.w.0 <= 0 {
            return Err(Refuse::Empty);
        }
        let query = kernel.features_q(phases)?;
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
        // The quotient lies inside the hull of the values (B2), which fit.
        Ok(om_fixed::cordic::div(num, z))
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
        assert_eq!(s.push(other, 1.0, &ok, 0.0), Err(Refuse::Order));
        assert_eq!(s.push(k, -1.0, &ok, 0.0), Err(Refuse::Input));
        assert_eq!(s.push(k, f64::NAN, &ok, 0.0), Err(Refuse::Input));
        assert_eq!(s.push(k, 1.0, &ok, f64::INFINITY), Err(Refuse::Input));
        assert_eq!(s.push(k, 1.0, &ok[..3], 0.0), Err(Refuse::Arity));
        assert_eq!(
            s.push(k, 1.0, &[0.0, f64::NAN, 0.0, 0.0], 0.0),
            Err(Refuse::Input)
        );
        s.push(k, 1.0, &ok, 0.5).unwrap();
        assert_eq!(s.readout(other, &ok), Err(Refuse::Order));
        assert_eq!(s.readout(k, &ok[..2]), Err(Refuse::Arity));

        let mut sq = k.start_q();
        assert_eq!(sq.readout_q(k, &ok), Err(Refuse::Empty));
        assert_eq!(sq.push(other, 1.0, &ok, 0.0), Err(Refuse::Order));
        assert_eq!(sq.push(k, -1.0, &ok, 0.0), Err(Refuse::Input));
        assert_eq!(sq.push(k, 1.0, &ok[..3], 0.0), Err(Refuse::Arity));
        assert_eq!(
            sq.push(k, 1.0, &[0.0, f64::INFINITY, 0.0, 0.0], 0.0),
            Err(Refuse::Input)
        );
        sq.push(k, 1.0, &ok, 0.5).unwrap();
        assert_eq!(sq.readout_q(other, &ok), Err(Refuse::Order));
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
        assert_eq!(k.start_q().slots(), k.slots());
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
                let (mut bq, mut pq) = (bk.start_q(), pk.start_q());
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
            let mut prefix = k.start_q();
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
                let mut again = k.start_q();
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
                // The state at t was fixed before any suffix key was read.
                assert_eq!(&again, state_t);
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
            let (mut f, mut qd) = (k.start(), k.start_q());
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
        let mut state = k.start_q();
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
        let mut state = k.start_q();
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
}
