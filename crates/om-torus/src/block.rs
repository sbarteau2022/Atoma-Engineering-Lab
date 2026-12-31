//! Conjunction order: the block-product kernel (B1 to B7).
//!
//! Provenance: written in this repository (packet BLOCK-1, 2026-12-23,
//! ONE_MIND.md §3.7.11; R22 card `evidence/review/block-r22.txt`; the sums
//! rebuilt in packet BLOCK-1c after the second R15 read,
//! `evidence/review/block-1-R15-second.txt`). No source file is carried. The
//! coefficients, the `f64` feature map of a pair and the K4 readout are those
//! of [`crate::kernel`] (packet P6-02); the CORDIC tables are `om_fixed`'s.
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
//! sums, whatever the number of keys (B6). A key of weight `w ≥ 0`
//! contributes `w (ε + K(Δ))`, and since `K ≥ 0` the readout is a convex
//! combination of the stored values (B2, which is K4 unchanged).
//!
//! **Why the readout used to leave the hull, and why it does not now.** Near
//! phase reversal the true `K` is close to 0 and rounding decides. There are
//! two roundings, and they do different harm.
//!
//! 1. *Rounded features.* The words `q_i`, `f_i` that stand for the features
//!    give `K' = Σ q_i f_i` in place of `K`. `K'` is as bilinear as `K`. If
//!    the sums over keys and slots are exact, the numerator is
//!    `Σ_j w_j v_j (ε + K'_j)` and the normaliser is `Σ_j w_j (ε + K'_j)`
//!    with the same `K'_j`, so the readout is a convex combination, exactly,
//!    as soon as `ε + K'_j ≥ 0`. That is a condition on `ε` and the kernel
//!    alone: no weight, no key count.
//! 2. *Rounded sums.* If `z` and `s` are rounded apart from each other, the
//!    numerator and the normaliser no longer share their `K'_j` and nothing
//!    keeps the quotient in the hull. The first form of this module rounded
//!    every push, in Q32.31 always toward minus infinity, so the loss grew as
//!    the number of pushes, leak steps included.
//!
//! So the state is built to have none of the second kind. A product of three
//! words (weight, feature, value) is exact with 93 fractional bits, which an
//! `i128` holds up to `2^34`: the Q32.31 sums are that, and nothing is rounded
//! until the readout. In `f64` a sum is a pair of numbers, high and low, and
//! the products are taken with their error (a fused multiply-add). And the
//! leak does not touch the sums: it multiplies every one of them by the same
//! `1 − ρ`, which cancels in the quotient. The state keeps one common gain
//! and multiplies the *new* weight by it, so the rounding of a leak lands in
//! a weight, where it is harmless (1), and not in a slot (2). A key of weight
//! 0 changes the gain and nothing else. When a positive weight arrives, whole
//! powers of two are taken out of the sums (`lag` halvings, rounded once).
//!
//! **The bound on `K'` (PROVED here, for the arithmetic stated).** With exact
//! features at any angles `K ≥ 0`. A feature vector of one block has length
//! `2^(nb/2)` (B4). If the computed vector is within `e` of an exact one, by
//! Cauchy-Schwarz `K' ≥ −(2 · 2^(nb/2) e + e²)` for that block; call the sum
//! over blocks `δ`.
//!
//! - Q32.31. Every feature is computed with 45 fractional bits or more and
//!   cut to a word once. The cut gives `e ≤ 2^-32 sqrt(width)`. Before it, the
//!   CORDIC leaves an angle of at most `2^-47` (its last table entry) and
//!   48 shifts of `2^-60`; the roots of the coefficients, the products and the
//!   tensor steps round to nearest at `2^-46`: together under
//!   `5 b 2^-46 · 2^(nb/2)`. All the multiples `m θ` are exact multiples
//!   of one word, taken modulo a turn exactly, so there is one angle. Hence
//!   `δ ≤ (P/b) (sqrt(width · 2^(nb)) + 3 b 2^(nb-13))` units of `2^-31`.
//!   [`BlockKernel::start_q`] asks for `ε ≥ 2δ` ([`Q_GUARD_BITS`]).
//! - `f64`. With `u = 2^-53`: a root is within `1.5u` of itself, the angle
//!   `m θ` within `m π u`, the cosine and sine within one unit in the last
//!   place (the premise about the platform's `libm`; not proved here), each
//!   product within `u`. Since `Σ c_m m² = n 2^(n-1)`, `e ≤ 2^(nb/2) b u
//!   (π sqrt(n/2) + 4.5 + (b−1)/b)`; the bracket is at most 17.4, at (31, 2),
//!   over the widths accepted, so `e ≤ 18 b u 2^(nb/2)`, and
//!   `δ ≤ 36 P 2^(nb) u`. [`BlockKernel::new`] asks for
//!   `ε ≥ 2^7 P 2^(nb) u` ([`F64_GUARD_BITS`]), 3.5 times that. It holds at
//!   any finite phase because the phase is first taken modulo a turn, once:
//!   formed from `θ` itself, `m θ` is rounded by `|m θ| u`, differently for
//!   each `m`, and the features of a large phase are not those of any angle.
//!
//! **The hull.** In Q32.31 every sum is within one unit of `2^-93` of its
//! exact value whatever the number of pushes and the leak (halving a sum
//! halves the error it had), and with no leak it is exact. The last positive
//! weight is at least `2^-31` and is stored after the last halving, so the
//! readout is within `2^-28 max(1, |v|)` of the hull of the stored values at
//! any weight the path takes: PROVED, no condition on the normaliser and no
//! push count. In `f64` a push costs a relative `2^-104`, and the quotient at
//! the end rounds three times, so after `N` pushes the readout is within
//! `(N + slots) 2^-56 + 2^-51` of the largest stored magnitude: under `2^-12`
//! for `2^43` pushes. That count is 2^51 times further away than
//! it was and is not enforced. The double-word error constants are from the
//! literature (Joldes, Muller, Popescu 2017), cited and not re-derived.
//!
//! **What the bound does not say.** The share of a key is `w (ε + K')`, right
//! to `δ/ε`. At the smallest floor accepted the hull holds and a key at
//! reversal may be weighed wrong by half (Q32.31) or a third (`f64`) of its
//! floor. A caller who needs the shares themselves gives a floor further
//! above the line. `1 − ρ` is itself rounded, by up to `2^-54`, so the decay
//! of a key of age `j` is right to `j 2^-53` in both paths and no better. In
//! Q32.31 the weight times the gain is rounded to a word besides: under a
//! leak the share of a key of weight `w` is off by up to `2^-32 / w`, which is
//! much for a key of a few units. Neither touches the hull. At weights
//! near [`F64_MIN_WEIGHT`] products underflow, and the `f64` readout has an
//! absolute error of up to `2^-100` besides.
//!
//! `without_the_floor_rule_reversal_leaves_the_hull` shows the fault the floor
//! rule guards against, `tests/block_hull.rs` the long runs. At `ε = 10^-3`
//! `new` admits `nb + log2 P ≤ 36`; `start_q` admits, for one block, `n ≤ 30`
//! at `b = 1`, `n ≤ 14` at `b = 2`, and every accepted width at `b ≥ 3`.
//!
//! Degree, order, pairs, floor and leak are arguments. None has a default.

use crate::kernel::{self, phi, q};
use om_fixed::cordic::{ATAN_PI, CIRCULAR_GAIN};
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
    /// The path cannot resolve what was asked: a floor under the rule of
    /// [`BlockKernel::new`] (`f64`) or [`BlockKernel::start_q`] (Q32.31), so
    /// that a key could weigh less than nothing; a positive weight too small
    /// to store (under half a unit of `2^-31`, or [`F64_MIN_WEIGHT`]); or, in
    /// [`BlockKernel::start_q`] alone, a leak so small that `1 − ρ` is 1. The
    /// `f64` path takes that leak and never leaks.
    Resolution,
    /// A state that holds weight read a normaliser that is not positive. The
    /// floor rule makes this unreachable by pushes (the head comment's bound:
    /// `Z ≥ Σ w (ε − δ) > 0`). It is checked all the same: it would be a fault
    /// of this module, not a property of the input.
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
            kernel::Refuse::Leak | kernel::Refuse::LeakBelowUnit => Refuse::Leak,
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

/// Bits between the `f64` floor and `P · 2^(nb) · 2^-53`. The proved bound on
/// a computed kernel's fall below 0 is 36 of these 128 units (head comment).
pub const F64_GUARD_BITS: i32 = 7;

/// Bits between the Q32.31 floor and the proved bound on a computed kernel's
/// fall below 0. One bit leaves every key at least half its floor.
pub const Q_GUARD_BITS: u32 = 1;

/// The smallest positive weight the `f64` path stores, `2^-900`. The error
/// term of a product is exact only while it stays above `2^-1074`; a lighter
/// key would lose it.
pub const F64_MIN_WEIGHT: f64 = f64::from_bits((1023 - 900) << 52);

/// Fractional bits of a Q32.31 running sum: a weight, a feature and a value
/// of 31 each, so their product is exact.
pub const SUM_BITS: u32 = 93;

/// Fractional bits of the gain, a number in `[1, 2)`.
pub const GAIN_BITS: u32 = 62;

/// Fractional bits a feature is computed with before it is cut to a word.
const FINE_BITS: u32 = 45;

/// `2^62 / π`, to nearest.
const PER_PI_62: i128 = 1_467_945_251_641_000_613;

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

/// `x / 2^bits` to nearest, half up. `bits` is at least 1; past the word it is 0.
fn nearest(x: i128, bits: u32) -> i128 {
    if bits >= 127 {
        return 0;
    }
    (x + (1i128 << (bits - 1))) >> bits
}

/// The cosine and the sine of `m` times the angle `t`, on the scale `2^-60`:
/// the circular CORDIC of `om_fixed::cordic::sin_cos_pi` on its tables, read
/// before it is cut to a word. In half turns the angle is `m t / π` with 93
/// fractional bits. Only the part below one turn matters, 94 bits, so the
/// product may wrap, and every multiple is a multiple of the same angle.
fn circle(m: u32, t: Q32_31) -> (i128, i128) {
    const HALF: i128 = 1 << 59;
    let half_turns = (i128::from(t.0) * i128::from(m)).wrapping_mul(PER_PI_62);
    let mut z = (half_turns << 34) >> 67;
    let mut sign = 1i128;
    if z > HALF {
        z -= 2 * HALF;
        sign = -1;
    } else if z < -HALF {
        z += 2 * HALF;
        sign = -1;
    }
    let (mut x, mut y) = (CIRCULAR_GAIN, 0i128);
    for (i, step) in ATAN_PI.iter().enumerate() {
        let (xs, ys) = (x >> i, y >> i);
        if z >= 0 {
            x -= ys;
            y += xs;
            z -= i128::from(*step);
        } else {
            x += ys;
            y -= xs;
            z += i128::from(*step);
        }
    }
    (sign * x, sign * y)
}

/// `θ` modulo a turn, in `[-π, π]`. The remainder is exact, and so is the
/// subtraction (the two numbers are within a factor of 2). The turn is `f64`'s
/// `2π`, off by `3.9e-17` of itself, which is under half a unit in the last
/// place of any `θ`.
fn reduce(theta: f64) -> f64 {
    use std::f64::consts::{PI, TAU};
    let r = theta % TAU;
    if r > PI {
        r - TAU
    } else if r < -PI {
        r + TAU
    } else {
        r
    }
}

/// The unevaluated sum of two `f64`, the second at most half a unit in the
/// last place of the first. About 106 significant bits.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Double {
    hi: f64,
    lo: f64,
}

impl Double {
    const ZERO: Self = Self { hi: 0.0, lo: 0.0 };

    /// `a + b`, exactly.
    fn sum(a: f64, b: f64) -> Self {
        let hi = a + b;
        let t = hi - a;
        Self {
            hi,
            lo: (a - (hi - t)) + (b - t),
        }
    }

    /// `a · b`, exactly, unless the error term underflows.
    fn product(a: f64, b: f64) -> Self {
        let hi = a * b;
        Self {
            hi,
            lo: a.mul_add(b, -hi),
        }
    }

    fn times(self, c: f64) -> Self {
        let p = Self::product(self.hi, c);
        Self::sum(p.hi, self.lo.mul_add(c, p.lo))
    }

    fn plus(self, other: Self) -> Self {
        let (h, l) = (Self::sum(self.hi, other.hi), Self::sum(self.lo, other.lo));
        let first = Self::sum(h.hi, h.lo + l.hi);
        Self::sum(first.hi, first.lo + l.lo)
    }

    /// Divided by `2^lag`: exact above the subnormal range. In steps, because
    /// `2^-lag` itself can leave `f64` while the quotient does not.
    fn halved(self, lag: u32) -> Self {
        let mut out = self;
        let mut left = lag.min(2200);
        while left > 0 {
            let step = left.min(1000);
            let by = 2f64.powi(-(step as i32));
            out = Self {
                hi: out.hi * by,
                lo: out.lo * by,
            };
            left -= step;
        }
        out
    }

    fn is_finite(self) -> bool {
        self.hi.is_finite() && self.lo.is_finite()
    }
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
    /// `P · 2^(nb + F64_GUARD_BITS - 53)`, `ρ` in `[0, 1)`. Anything else is a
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
        // n ≤ 32 and (2n+1)^b ≤ 4096 keep n·b far inside i32.
        let peak_bits = (n * order) as i32;
        if eps < f64::from(pairs) * 2f64.powi(peak_bits + F64_GUARD_BITS - 53) {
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

    /// `2 · (P/b) · (2n+1)^b + 2`, the running sums. It does not depend on how
    /// many keys have been pushed (B6). The gain and its lag, one of each a
    /// state, are not in the count.
    pub fn slots(self) -> usize {
        2 * self.blocks() * self.width() + 2
    }

    /// Bytes of a state in either path: 16 a sum, 8 for the gain, 4 for its
    /// lag. Fixed by the kernel (B6). The first form took 8 a sum.
    pub fn state_bytes(self) -> usize {
        16 * self.slots() + 12
    }

    pub fn start(self) -> BlockRunning {
        let len = self.blocks() * self.width();
        BlockRunning {
            kernel: self,
            z: vec![Double::ZERO; len],
            s: vec![Double::ZERO; len],
            w: Double::ZERO,
            wv: Double::ZERO,
            gain: 1.0,
            lag: 0,
        }
    }

    /// The smallest floor, in units of `2^-31`, that the Q32.31 path takes:
    /// `2^Q_GUARD_BITS` times the proved bound
    /// `(P/b) · (sqrt(width · 2^(nb)) + 3 b 2^(nb-13))`, each term rounded up.
    fn q_line(self) -> i128 {
        // nb ≤ 62 and width ≤ 2^12.
        let peak = self.n * self.order;
        let square = (self.width as u128) << peak;
        let mut cut = square.isqrt();
        if cut * cut < square {
            cut += 1;
        }
        let fine = (u128::from(3 * self.order) << peak).div_ceil(1 << 13);
        ((self.blocks() as u128 * (cut + fine)) << Q_GUARD_BITS) as i128
    }

    /// The Q32.31 state, where the floor keeps every key's computed weight
    /// positive (the head comment's bound) and a leak that is not 0 leaves
    /// `1 − ρ` below 1.
    pub fn start_q(self) -> Result<BlockRunningQ, Refuse> {
        if i128::from(q(self.eps)?.0) < self.q_line() {
            return Err(Refuse::Resolution);
        }
        if self.leak > 0.0 && 1.0 - self.leak == 1.0 {
            return Err(Refuse::Resolution);
        }
        let len = self.blocks() * self.width();
        Ok(BlockRunningQ {
            kernel: self,
            z: vec![0; len],
            s: vec![0; len],
            w: 0,
            wv: 0,
            gain: 1 << GAIN_BITS,
            lag: 0,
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
    /// significant. Length `(P/b) · (2n+1)^b`. A phase is taken modulo a turn
    /// before its multiples are formed.
    fn features(self, phases: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.blocks() * self.width());
        for block in phases.chunks(self.order as usize) {
            let mut cur = vec![1.0f64];
            for theta in block {
                let f = phi(self.n, reduce(*theta)).expect("new checked the degree");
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

    /// [`Self::features`] in Q32.31. The products are taken in the same fixed
    /// order with [`FINE_BITS`] fractional bits, in integers, and each feature
    /// is cut to a word once, at the end. A phase outside Q32.31 is
    /// [`Refuse::Overflow`]; nothing else here can leave its range, since a
    /// feature is at most `2^(nb/2) ≤ 2^31`.
    fn features_q(self, phases: &[f64]) -> Result<Vec<Q32_31>, Refuse> {
        let scale = (1u64 << FINE_BITS) as f64;
        let roots: Vec<i128> = kernel::coeffs(self.n)
            .expect("new checked the degree")
            .iter()
            .map(|c| (c.sqrt() * scale).round() as i128)
            .collect();
        let mut out = Vec::with_capacity(self.blocks() * self.width());
        for block in phases.chunks(self.order as usize) {
            let mut cur = vec![1i128 << FINE_BITS];
            for theta in block {
                let t = q(*theta)?;
                let mut f = vec![roots[0]];
                for (m, root) in (0u32..).zip(&roots).skip(1) {
                    let (c, s) = circle(m, t);
                    f.push(nearest(root * c, 60));
                    f.push(nearest(root * s, 60));
                }
                let mut next = Vec::with_capacity(cur.len() * f.len());
                for a in &cur {
                    for fi in &f {
                        next.push(nearest(a * fi, FINE_BITS));
                    }
                }
                cur = next;
            }
            for x in cur {
                let word = i64::try_from(nearest(x, FINE_BITS - 31));
                out.push(word.map(Q32_31).map_err(|_| Refuse::Overflow)?);
            }
        }
        Ok(out)
    }
}

/// f64 running state. Its length is fixed by the kernel. The leaked sum a slot
/// stands for is the slot over `gain · 2^lag`; the readout never needs it.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockRunning {
    kernel: BlockKernel,
    z: Vec<Double>,
    s: Vec<Double>,
    w: Double,
    wv: Double,
    gain: f64,
    lag: u32,
}

impl BlockRunning {
    /// The count [`BlockKernel::slots`] states, read from the state itself.
    pub fn slots(&self) -> usize {
        self.z.len() + self.s.len() + 2
    }

    /// The leaked sum of weights.
    pub fn weight_sum(&self) -> f64 {
        self.w.halved(self.lag).hi / self.gain
    }

    /// Leak, then add the key. `phases` holds one phase per pair. The leak
    /// goes into the gain that the new weight is multiplied by, so a key of
    /// weight 0 leaves the sums as they are. A positive weight below
    /// [`F64_MIN_WEIGHT`] is [`Refuse::Resolution`]. A sum that is not finite
    /// is [`Refuse::Overflow`]. On any refusal the state is the one before the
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
        if weight > 0.0 && weight < F64_MIN_WEIGHT {
            return Err(Refuse::Resolution);
        }
        let mut gain = self.gain / (1.0 - kernel.leak);
        let mut lag = self.lag;
        while gain >= 2.0 {
            gain *= 0.5;
            lag = lag.saturating_add(1);
        }
        if weight == 0.0 {
            self.gain = gain;
            self.lag = lag;
            return Ok(());
        }
        let f = kernel.features(phases);
        let weighted = weight * gain;
        let mut z = Vec::with_capacity(self.z.len());
        let mut s = Vec::with_capacity(self.s.len());
        for ((zi, si), fi) in self.z.iter().zip(&self.s).zip(&f) {
            let wf = Double::product(weighted, *fi);
            z.push(zi.halved(lag).plus(wf));
            s.push(si.halved(lag).plus(wf.times(value)));
        }
        let w = self.w.halved(lag).plus(Double::product(weighted, 1.0));
        let wv = self.wv.halved(lag).plus(Double::product(weighted, value));
        if !z.iter().chain(&s).chain([&w, &wv]).all(|x| x.is_finite()) {
            return Err(Refuse::Overflow);
        }
        *self = Self {
            kernel,
            z,
            s,
            w,
            wv,
            gain,
            lag: 0,
        };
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
        if self.w.hi <= 0.0 {
            return Err(Refuse::Empty);
        }
        let query = kernel.features(phases);
        let mut z = self.w.times(kernel.eps);
        let mut num = self.wv.times(kernel.eps);
        for ((qi, zi), si) in query.iter().zip(&self.z).zip(&self.s) {
            z = z.plus(zi.times(*qi));
            num = num.plus(si.times(*qi));
        }
        if !z.is_finite() || !num.is_finite() {
            return Err(Refuse::Overflow);
        }
        if z.hi <= 0.0 {
            return Err(Refuse::Sign);
        }
        Ok(num.hi / z.hi)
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
/// With a leak `N` is replaced by `1/ρ`. All of these must stay under `2^32`
/// in magnitude, the range of Q32.31. A push that would leave it is refused
/// with [`Refuse::Overflow`] before the state is modified.
///
/// **The words.** `z`, `s`, `w` and `wv` are integers in units of
/// `2^-SUM_BITS`, the exact sums of weight times feature times value (1 for
/// `z` and `w`). The leaked sum a word `x` stands for is
/// `x · 2^-SUM_BITS / (gain · 2^-GAIN_BITS · 2^lag)`; with no leak the gain is
/// 1 and the lag 0. `lag` counts halvings that wait for the next positive
/// weight, which takes them out of the words.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockRunningQ {
    kernel: BlockKernel,
    z: Vec<i128>,
    s: Vec<i128>,
    w: i128,
    wv: i128,
    gain: u64,
    lag: u32,
}

impl BlockRunningQ {
    pub fn slots(&self) -> usize {
        self.z.len() + self.s.len() + 2
    }

    /// State words `z`, block after block, in units of `2^-SUM_BITS` before
    /// the gain (see the type). They were Q32.31 words of the leaked sums.
    pub fn z(&self) -> &[i128] {
        &self.z
    }

    /// State words `s`, block after block, as [`Self::z`].
    pub fn s(&self) -> &[i128] {
        &self.s
    }

    /// The state words `w` and `wv`, as [`Self::z`]: the two that carry the
    /// floor into every readout.
    pub fn floor_sums(&self) -> (i128, i128) {
        (self.w, self.wv)
    }

    /// The common gain, `2^GAIN_BITS` for 1, and the halvings that wait.
    pub fn gain(&self) -> (u64, u32) {
        (self.gain, self.lag)
    }

    /// The leaked sum a state word stands for, cut toward 0 to a Q32.31 word.
    /// Below `2^63` because a push keeps every word under `gain · 2^63`.
    pub fn leaked(&self, word: i128) -> Q32_31 {
        let now = word / i128::from(self.gain);
        Q32_31((now / (1i128 << self.lag.min(64))) as i64)
    }

    /// The leaked sum of weights, as [`Self::leaked`] cuts it.
    pub fn weight_sum(&self) -> Q32_31 {
        self.leaked(self.w)
    }

    /// The leaked sum of weight times value, as [`Self::leaked`] cuts it.
    pub fn value_sum(&self) -> Q32_31 {
        self.leaked(self.wv)
    }

    /// Leak, then add the key. The leak divides the gain that the new weight
    /// is multiplied by; a key of weight 0 leaves every word as it is. Every
    /// product and sum is checked and exact, but for the halvings of a leak,
    /// to nearest. A weight is taken to the nearest unit of `2^-31`; a positive
    /// one under half a unit would store nothing and is
    /// [`Refuse::Resolution`]. On any refusal the state is the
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
        let wq = q(weight)?;
        if weight > 0.0 && wq.0 == 0 {
            return Err(Refuse::Resolution);
        }
        let vq = q(value)?;
        let f = kernel.features_q(phases)?;
        // 1 − ρ as an f64 (rounded there, once and the same way at every push)
        // has at most 53 bits and is at least 2^-53, so its product by 2^62 is
        // exact and not 0; the quotient is at least 2^62 and under 2^117.
        let keep = ((1.0 - kernel.leak) * (1u64 << GAIN_BITS) as f64) as u128;
        let raised = (u128::from(self.gain) << GAIN_BITS) / keep;
        let over = raised.ilog2() - GAIN_BITS;
        let gain = (raised >> over) as u64;
        let lag = self.lag.saturating_add(over);
        if wq.0 == 0 {
            self.gain = gain;
            self.lag = lag;
            return Ok(());
        }
        let weighted = nearest(i128::from(wq.0) * i128::from(gain), GAIN_BITS);
        // 2^32 at this gain, in units of 2^-SUM_BITS; at most 2^126.
        let limit = u128::from(gain) << (SUM_BITS + 32 - GAIN_BITS);
        let step = |old: i128, feature: Q32_31, value: Q32_31| {
            let old = if lag > 0 { nearest(old, lag) } else { old };
            weighted
                .checked_mul(i128::from(feature.0))
                .and_then(|x| x.checked_mul(i128::from(value.0)))
                .and_then(|x| x.checked_add(old))
                .filter(|x| x.unsigned_abs() < limit)
                .ok_or(Refuse::Overflow)
        };
        // The first feature of a block is the constant sqrt(c_0)^b >= 1, so z[0]
        // and s[0] leave the range no later than w and wv do.
        let mut z = Vec::with_capacity(self.z.len());
        let mut s = Vec::with_capacity(self.s.len());
        for ((zi, si), fi) in self.z.iter().zip(&self.s).zip(&f) {
            z.push(step(*zi, *fi, Q32_31::ONE)?);
            s.push(step(*si, *fi, vq)?);
        }
        let w = step(self.w, Q32_31::ONE, Q32_31::ONE)?;
        let wv = step(self.wv, Q32_31::ONE, vq)?;
        *self = Self {
            kernel,
            z,
            s,
            w,
            wv,
            gain,
            lag: 0,
        };
        Ok(())
    }

    /// The normaliser and the numerator at the query's phases,
    /// `(ε w + q . z, ε wv + q . s)`, in one common unit that their quotient
    /// does not see. The floor is one more feature, with the query word `ε`
    /// and the key word 1. A word is taken by its digits of 31 bits, so every
    /// product is exact, and each of the two sums is cut once: at `2^-93`, or
    /// higher where the larger of the two would not fit. The quotient is under
    /// `2^32`, so even then the normaliser keeps 90 bits.
    fn sums(&self, kernel: BlockKernel, phases: &[f64]) -> Result<(i128, i128), Refuse> {
        const DIGIT: i128 = (1 << 31) - 1;
        let query = kernel.features_q(phases)?;
        let eps = q(kernel.eps)?;
        // A sum as `high · 2^31 + low`, `0 <= low < 2^31`, in units of 2^-93.
        let dot = |words: &[i128], floor: i128| -> Result<(i128, i128), Refuse> {
            let (mut high, mut mid, mut low) = (0i128, 0i128, 0i128);
            let all = query.iter().zip(words).chain([(&eps, &floor)]);
            for (qi, x) in all {
                let qi = i128::from(qi.0);
                high = qi
                    .checked_mul(x >> 62)
                    .and_then(|p| high.checked_add(p))
                    .ok_or(Refuse::Overflow)?;
                mid += qi * ((x >> 31) & DIGIT);
                low += qi * (x & DIGIT);
            }
            mid += low >> 31;
            let high = high.checked_add(mid >> 31).ok_or(Refuse::Overflow)?;
            Ok((high, mid & DIGIT))
        };
        let (z, num) = (dot(&self.z, self.w)?, dot(&self.s, self.wv)?);
        let bits = 128 - (z.0.unsigned_abs() | num.0.unsigned_abs()).leading_zeros();
        let cut = bits.saturating_sub(95);
        let join = |(high, low): (i128, i128)| match cut {
            0..=31 => (high << (31 - cut)) + (low >> cut),
            _ => high >> (cut - 31),
        };
        Ok((join(z), join(num)))
    }

    /// The readout as a Q32.31 word, before it is widened to `f64`: the
    /// quotient of the two sums, cut toward 0. A normaliser that is not
    /// positive is [`Refuse::Sign`]; a quotient that leaves Q32.31 is
    /// [`Refuse::Overflow`].
    pub fn readout_q(&self, kernel: BlockKernel, phases: &[f64]) -> Result<Q32_31, Refuse> {
        if kernel != self.kernel {
            return Err(Refuse::Kernel);
        }
        kernel.check_phases(phases)?;
        if self.w <= 0 {
            return Err(Refuse::Empty);
        }
        let (z, num) = self.sums(kernel, phases)?;
        if z <= 0 {
            return Err(Refuse::Sign);
        }
        quotient(num, z).ok_or(Refuse::Overflow)
    }

    pub fn readout(&self, kernel: BlockKernel, phases: &[f64]) -> Result<f64, Refuse> {
        Ok(self.readout_q(kernel, phases)?.to_f64())
    }
}

/// `num / z` as a Q32.31 word, cut toward 0, for `z > 0`; `None` where it does
/// not fit. By long division, since `num · 2^31` need not fit an `i128`.
fn quotient(num: i128, z: i128) -> Option<Q32_31> {
    let (top, by) = (num.unsigned_abs(), z.unsigned_abs());
    let (mut whole, mut rest) = (top / by, top % by);
    if whole >> 32 != 0 {
        return None;
    }
    for _ in 0..31 {
        // rest < by < 2^127, so its double fits.
        rest <<= 1;
        whole <<= 1;
        if rest >= by {
            rest -= by;
            whole |= 1;
        }
    }
    let word = i64::try_from(whole).ok()?;
    Some(Q32_31(if num < 0 { -word } else { word }))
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
    fn an_angle_is_brought_within_half_a_turn() {
        let tau = std::f64::consts::TAU;
        for (theta, want) in [(4.0, 4.0 - tau), (-4.0, tau - 4.0), (PI, PI), (-PI, -PI)] {
            assert_eq!(reduce(theta), want, "{theta}");
        }
    }

    #[test]
    fn a_sum_keeps_what_one_word_drops() {
        let a = Double::sum(1.0, 2f64.powi(-60));
        assert_eq!(a.plus(a), Double::sum(2.0, 2f64.powi(-59)));
        let low = Double {
            hi: 1.0,
            lo: f64::NAN,
        };
        assert!(!low.is_finite());
        let tiny = 2f64.powi(-115);
        let b = Double { hi: -1.0, lo: tiny };
        let want = Double {
            hi: 2f64.powi(-60),
            lo: tiny,
        };
        assert_eq!(Double::sum(1.0, 2f64.powi(-60)).plus(b), want);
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
        // The cap itself: 63^2 = 3969 is under it, 65^2 = 4225 and 17^3 = 4913
        // are over.
        assert!(BlockKernel::new(31, 2, 2, 1e6, 0.0).is_ok());
        assert_eq!(BlockKernel::new(32, 2, 2, 1e9, 0.0), Err(Refuse::Width));
        assert_eq!(BlockKernel::new(8, 3, 3, 1e9, 0.0), Err(Refuse::Width));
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
        let (f, qd) = (k.start(), k.start_q().unwrap());
        assert_eq!(f.slots(), k.slots());
        assert_eq!(qd.slots(), k.slots());
        // Bytes, counted from the fields themselves.
        use std::mem::size_of_val;
        let bytes = size_of_val(&f.z[..]) + size_of_val(&f.s[..]);
        let bytes = bytes + size_of_val(&f.w) + size_of_val(&f.wv);
        assert_eq!(
            bytes + size_of_val(&f.gain) + size_of_val(&f.lag),
            k.state_bytes()
        );
        let bytes = size_of_val(&qd.z[..]) + size_of_val(&qd.s[..]);
        let bytes = bytes + size_of_val(&qd.w) + size_of_val(&qd.wv);
        assert_eq!(
            bytes + size_of_val(&qd.gain) + size_of_val(&qd.lag),
            k.state_bytes()
        );
        assert_eq!(k.state_bytes(), 16 * 502 + 12);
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

    /// With one pair and order 1 the block is the pair kernel: the same
    /// function, a different rounding, in f64 and in Q32.31. The two readouts
    /// agree to the pair kernel's own error, and this one is the closer to the
    /// exact value: against the direct sum on ordinary keys (Q32.31), and at
    /// reversal, where every key holds 0.7 and 0.7 is the exact answer. This
    /// ties the new operator to the certified one.
    #[test]
    fn order_one_single_pair_is_the_pair_kernel_and_closer() {
        // Inputs that are words, so that only the arithmetic differs.
        let word = |x: f64| q(x).unwrap().to_f64();
        let (mut apart, mut apart_q) = (0.0f64, 0.0f64);
        let (mut here_q, mut pair_q) = (0.0f64, 0.0f64);
        for n in [1u32, 2, 4, 8] {
            for leak in [0.0f64, 2f64.powi(-10)] {
                let bk = BlockKernel::new(n, 1, 1, 1e-3, leak).unwrap();
                let pk = kernel::Kernel::new(n, 1e-3, leak).unwrap();
                let (mut b, mut p) = (bk.start(), pk.start());
                let (mut bq, mut pq) = (bk.start_q().unwrap(), pk.start_q());
                let (mut keys, mut weights, mut values) = (vec![], vec![], vec![]);
                for j in 0..24usize {
                    let (w, th, v) = (
                        word(0.25 + 0.1 * (j % 5) as f64),
                        word(phase(j, 0)),
                        word((0.3 * j as f64).sin()),
                    );
                    b.push(bk, w, &[th], v).unwrap();
                    p.push(pk, w, th, v).unwrap();
                    bq.push(bk, w, &[th], v).unwrap();
                    pq.push(pk, w, th, v).unwrap();
                    keys.push(th);
                    weights.push(w);
                    values.push(v);
                    let query = word(phase(j + 3, 0));
                    let (x, y) = (b.readout(bk, &[query]), p.readout(pk, query));
                    apart = apart.max((x.unwrap() - y.unwrap()).abs());
                    let (x, y) = (bq.readout(bk, &[query]), pq.readout(pk, query));
                    let (x, y) = (x.unwrap(), y.unwrap());
                    apart_q = apart_q.max((x - y).abs());
                    // The direct sum with each weight decayed to its age.
                    let old: Vec<f64> = (0..=j)
                        .map(|i| weights[i] * (1.0 - leak).powi((j - i) as i32))
                        .collect();
                    let term =
                        |i: usize| old[i] * (1e-3 + kernel::kernel_value(n, query - keys[i]));
                    let z: f64 = (0..=j).map(term).sum();
                    let num: f64 = (0..=j).map(|i| term(i) * values[i]).sum();
                    here_q = here_q.max((x - num / z).abs());
                    pair_q = pair_q.max((y - num / z).abs());
                }
            }
        }
        println!(
            "order 1, one pair, from the pair kernel: f64 {apart:.1e}, Q32.31 {apart_q:.1e}; \
             from the direct sum in Q32.31: {here_q:.1e} here, {pair_q:.1e} there"
        );
        assert!(apart < 1e-12 && apart_q < 1e-6, "{apart} {apart_q}");
        assert!(here_q * 4.0 < pair_q, "here {here_q}, pair kernel {pair_q}");

        // 2,000 keys of 0.7 at reversal: the exact answer is 0.7.
        for n in [2u32, 8] {
            let bk = BlockKernel::new(n, 1, 1, 1e-3, 0.0).unwrap();
            let pk = kernel::Kernel::new(n, 1e-3, 0.0).unwrap();
            let (mut b, mut p) = (bk.start(), pk.start());
            let (mut bq, mut pq) = (bk.start_q().unwrap(), pk.start_q());
            for _ in 0..2_000 {
                b.push(bk, 1e-3, &[0.37], 0.7).unwrap();
                p.push(pk, 1e-3, 0.37, 0.7).unwrap();
                bq.push(bk, 1e-3, &[0.37], 0.7).unwrap();
                pq.push(pk, 1e-3, 0.37, 0.7).unwrap();
            }
            let at = 0.37 + PI;
            let off = |r: f64| (r - 0.7).abs();
            let (x, y) = (
                off(b.readout(bk, &[at]).unwrap()),
                off(p.readout(pk, at).unwrap()),
            );
            let (xq, yq) = (
                off(bq.readout(bk, &[at]).unwrap()),
                off(pq.readout(pk, at).unwrap()),
            );
            println!(
                "2,000 keys at reversal, n = {n}, off by: f64 {x:.1e} here, {y:.1e} in the pair \
                 kernel; Q32.31 {xq:.1e} here, {yq:.1e} there"
            );
            assert!(x <= 2f64.powi(-52) && x < y, "f64 n {n}: {x} {y}");
            assert!(
                xq <= 2f64.powi(-31) && xq * 1e3 < yq,
                "Q32.31 n {n}: {xq} {yq}"
            );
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
        assert!((a.weight_sum() - 3.0).abs() < 1e-12);
        assert!((b.weight_sum() - 1.75).abs() < 1e-12);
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
        f64::from(pairs) * 2f64.powi((n * b) as i32 + F64_GUARD_BITS - 53)
    }

    /// The floor `start_q` accepts for this kernel and no smaller, written out
    /// again from the head comment's formula in f64.
    fn q_edge(n: u32, b: u32, pairs: u32) -> f64 {
        let peak = 2f64.powi((n * b) as i32);
        let width = f64::from(2 * n + 1).powi(b as i32);
        let units = (width * peak).sqrt().ceil() + (3.0 * f64::from(b) * peak / 8192.0).ceil();
        2.0 * f64::from(pairs / b) * units * 2f64.powi(-31)
    }

    /// R15 F1: at and near phase reversal the true kernel is close to 0 and
    /// the feature sum's rounding error is all that is left of it. At the
    /// smallest floor `new` accepts, the f64 readout stays inside the hull of
    /// the values to 2^-49 of the largest magnitude (the quotient's own
    /// rounding). Long runs are in `tests/block_hull.rs`.
    #[test]
    fn reversal_stays_in_the_hull_f64() {
        let mut worst = 0.0f64;
        let mut g = 20_261_223u64;
        for (n, b, pairs) in [
            (1u32, 2u32, 2u32),
            (4, 2, 2),
            (8, 2, 2),
            (15, 2, 2),
            (17, 2, 2),
            (31, 1, 2),
            (32, 1, 1),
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
        assert!(worst <= 2f64.powi(-49), "worst {worst}");
    }

    /// The same for Q32.31 at the smallest floor `start_q` accepts: every state
    /// is read, whatever its weight, inside the hull to the proved 2^-28 of the
    /// largest magnitude or of 1. A quarter of the states hold a few units of
    /// 2^-31 and no more, which the first form of the module refused.
    #[test]
    fn reversal_stays_in_the_hull_q32() {
        let mut worst = 0.0f64;
        let mut g = 20_261_224u64;
        for (n, b, pairs) in [
            (1u32, 1u32, 2u32),
            (1, 2, 2),
            (2, 2, 2),
            (4, 2, 2),
            (5, 2, 2),
            (8, 2, 2),
            (12, 2, 2),
            (10, 1, 2),
            (16, 1, 1),
            (30, 1, 1),
            (2, 4, 4),
            (1, 7, 7),
            (2, 3, 6),
            (8, 1, 4),
        ] {
            for eps in [q_edge(n, b, pairs), 1e-3] {
                let k = BlockKernel::new(n, b, pairs, eps, 0.0).unwrap();
                let mut here = 0.0f64;
                for state in 0..200 {
                    let query: Vec<f64> = (0..pairs).map(|_| 6.0 * draw(&mut g)).collect();
                    let spread = [0.0, 1e-6, 0.05, 0.2][state % 4];
                    let mut keys = reversal_keys(&query, &mut g, spread, [1, 4][state / 4 % 2]);
                    let scale = if state / 8 % 4 == 3 {
                        2f64.powi(-29)
                    } else {
                        1.0
                    };
                    for key in &mut keys {
                        key.1 *= scale;
                    }
                    let mut qd = k.start_q().unwrap();
                    for (th, w, v) in &keys {
                        qd.push(k, *w, th, *v).unwrap();
                    }
                    let values: Vec<f64> = keys.iter().map(|x| x.2).collect();
                    let out = outside_q(qd.readout(k, &query).unwrap(), &values);
                    worst = worst.max(out);
                    here = here.max(out);
                }
                println!("  Q32.31 ({n}, {b}) P={pairs} eps={eps:.3e}: worst {here:.2e}");
            }
        }
        println!("Q32.31 readout outside the hull at reversal, worst share: {worst:.2e}");
        assert!(worst <= 2f64.powi(-28), "worst {worst}");
    }

    /// The rounded features stay above the proved bound: over keys at and
    /// around reversal the exact inner product of the two feature words, taken
    /// in integers, never falls under `-δ`, `δ` the line without its guard.
    /// The largest fall seen is printed as a share of `δ`.
    #[test]
    fn a_computed_kernel_never_falls_under_the_proved_bound() {
        let mut g = 20_261_226u64;
        let mut most = 0.0f64;
        for (n, b, pairs) in [
            (1u32, 1u32, 1u32),
            (4, 2, 2),
            (8, 2, 2),
            (16, 1, 1),
            (24, 1, 1),
            (32, 1, 1),
            (12, 2, 2),
            (2, 3, 6),
            (1, 7, 7),
        ] {
            let k = BlockKernel::new(n, b, pairs, 1.0, 0.0).unwrap();
            let bound = k.q_line() >> Q_GUARD_BITS;
            let mut here = 0.0f64;
            for trial in 0..400 {
                let query: Vec<f64> = (0..pairs).map(|_| 6.0 * draw(&mut g)).collect();
                let spread = [0.0, 1e-3, 0.2, 1.2][trial % 4];
                let key = &reversal_keys(&query, &mut g, spread, 1)[0].0;
                let (a, c) = (k.features_q(&query).unwrap(), k.features_q(key).unwrap());
                let dot: i128 = a
                    .iter()
                    .zip(&c)
                    .map(|(x, y)| i128::from(x.0) * i128::from(y.0))
                    .sum();
                // In units of 2^-31.
                let fall = -(dot as f64) / 2f64.powi(31);
                here = here.max(fall / bound as f64);
            }
            println!("  ({n}, {b}) P={pairs}: falls to {here:.3} of the bound {bound}");
            most = most.max(here);
        }
        assert!(
            most > 0.0,
            "no computed kernel was negative: nothing tested"
        );
        assert!(most <= 1.0, "a kernel fell to {most} of the bound");
    }

    /// The rule itself: what each path refuses, at and either side of its
    /// edge, and the two other things Q32.31 cannot hold.
    #[test]
    fn what_a_path_cannot_resolve_is_refused() {
        // f64: at 10^-3 the rule admits nb + log2 P <= 36.
        for (n, b, pairs) in [(32u32, 1u32, 16u32), (17, 2, 4), (15, 2, 2), (30, 1, 1)] {
            assert!(
                BlockKernel::new(n, b, pairs, 1e-3, 0.0).is_ok(),
                "({n}, {b})"
            );
        }
        for (n, b, pairs) in [(32u32, 1u32, 17u32), (17, 2, 6), (18, 2, 2), (24, 2, 2)] {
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
        // More blocks need a higher floor.
        assert!(BlockKernel::new(4, 2, 2, 2f64.powi(-37), 0.0).is_ok());
        assert_eq!(
            BlockKernel::new(4, 2, 4, 2f64.powi(-37), 0.0),
            Err(Refuse::Resolution)
        );
        // Q32.31: what 10^-3 admits for one block.
        let q_ok = |n, b| BlockKernel::new(n, b, b, 1e-3, 0.0).unwrap().start_q();
        for (n, b) in [
            (30u32, 1u32),
            (16, 1),
            (5, 2),
            (8, 2),
            (14, 2),
            (7, 3),
            (3, 4),
            (2, 5),
            (1, 7),
        ] {
            assert!(q_ok(n, b).is_ok(), "({n}, {b})");
        }
        for (n, b) in [(31u32, 1u32), (15, 2)] {
            assert_eq!(q_ok(n, b).unwrap_err(), Refuse::Resolution, "({n}, {b})");
        }
        // At the edge exactly, and one unit under it, with 1, 8 and 64 blocks
        // (the block count is in the line: R15 second read, S6).
        for blocks in [1u32, 8, 64] {
            let edge = q_edge(2, 2, 2 * blocks);
            let at = BlockKernel::new(2, 2, 2 * blocks, edge, 0.0).unwrap();
            assert_eq!(at.q_line() as f64, edge * 2f64.powi(31));
            assert!(at.start_q().is_ok());
            let under = edge - 2f64.powi(-31);
            let below = BlockKernel::new(2, 2, 2 * blocks, under, 0.0).unwrap();
            assert_eq!(below.start_q().unwrap_err(), Refuse::Resolution);
        }
        let k = BlockKernel::new(1, 2, 2, 1e-10, 0.0).unwrap();
        assert_eq!(k.start_q().unwrap_err(), Refuse::Resolution);
        // No condition on the normaliser: at the edge floor a key of one unit
        // of 2^-31 at exact reversal is read, and so is one of weight 1.
        let at = BlockKernel::new(1, 2, 2, q_edge(1, 2, 2), 0.0).unwrap();
        let th = [0.3, 0.4];
        let query = [0.3 + PI, 0.4 + PI];
        for weight in [1.0, 0.5, 0.01, 2f64.powi(-31)] {
            let mut st = at.start_q().unwrap();
            st.push(at, weight, &th, 0.5).unwrap();
            let off = (st.readout(at, &query).unwrap() - 0.5).abs();
            assert!(off <= 2f64.powi(-31), "weight {weight:e}: off by {off:e}");
        }
        // A leak that leaves 1 − ρ at 1 would vanish; one of 10^-12, under a
        // unit of 2^-31, no longer does: 10^6 keys of weight 0 take 10^-6 off.
        let gone = BlockKernel::new(1, 2, 2, 1e-3, 1e-17).unwrap();
        assert_eq!(gone.start_q().unwrap_err(), Refuse::Resolution);
        let leaky = BlockKernel::new(1, 2, 2, 1e-3, 1e-12).unwrap();
        let mut slow = leaky.start_q().unwrap();
        slow.push(leaky, 1.0, &th, 0.5).unwrap();
        for _ in 0..100_000 {
            slow.push(leaky, 0.0, &[0.0, 0.0], 0.0).unwrap();
        }
        assert!((slow.weight_sum().to_f64() - (1.0 - 1e-7)).abs() < 2f64.powi(-30));
        // A weight under one unit of 2^-31, or under 2^-900 in f64.
        let mut f = BlockKernel::new(1, 2, 2, 1e-3, 0.0).unwrap().start();
        let (k, before) = (f.kernel, f.clone());
        assert_eq!(f.push(k, 1e-318, &th, 0.5), Err(Refuse::Resolution));
        assert_eq!(f, before);
        f.push(k, F64_MIN_WEIGHT, &th, 0.7).unwrap();
        assert!((f.readout(k, &query).unwrap() - 0.7).abs() < 1e-15);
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
        negative.z = query.iter().map(|x| -(i128::from(x.0) << 62)).collect();
        assert_eq!(negative.readout_q(k, &th), Err(Refuse::Sign));
        let mut huge = qd.clone();
        huge.z = vec![0; query.len()];
        huge.s = query.iter().map(|x| i128::from(x.0) << 85).collect();
        assert_eq!(huge.readout_q(k, &th), Err(Refuse::Overflow));
        // The quotient is the saturating divide's word where it fits, for both
        // signs and at the largest it can hold, and is refused one step above.
        for (num, z) in [(7i64, 3i64), (-7, 3), (1 << 40, 1 << 31), (0, 5)] {
            let want = om_fixed::cordic::div(Q32_31(num), Q32_31(z));
            assert_eq!(quotient(num.into(), z.into()), Some(want));
            // The same at the top of an i128, where num · 2^31 does not fit.
            assert_eq!(
                quotient(i128::from(num) << 86, i128::from(z) << 86),
                Some(want)
            );
        }
        assert_eq!(
            quotient((1 << 32) - 1, 1),
            Some(Q32_31(((1 << 32) - 1) << 31))
        );
        assert_eq!(quotient(1 << 32, 1), None);
        assert_eq!(quotient(-(1 << 32), 1), None);
        // Far past a word, where the shifts would lose the top bits.
        assert_eq!(quotient(1 << 100, 1), None);

        let mut f = k.start();
        f.push(k, 1.0, &th, 0.5).unwrap();
        let features = k.features(&th);
        let mut negative = f.clone();
        negative.z = features.iter().map(|x| Double::sum(-x, 0.0)).collect();
        assert_eq!(negative.readout(k, &th), Err(Refuse::Sign));
        let mut broken = f.clone();
        broken.s[0].hi = f64::INFINITY;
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
        // The second read's S16: at n = 2 the first feature is above 1, so z
        // leaves f64 while the weight itself does not.
        let k = BlockKernel::new(2, 1, 1, 1e-3, 0.0).unwrap();
        let mut f = k.start();
        let before = f.clone();
        assert_eq!(f.push(k, 1.5e308, &[0.0], 0.5), Err(Refuse::Overflow));
        assert_eq!(f, before);
    }

    /// A normaliser of exactly 0 (`ε w` and `q . z` cancel, built by hand) is
    /// [`Refuse::Sign`] on both paths, not a division by 0.
    #[test]
    fn a_normaliser_of_zero_is_refused() {
        let k = BlockKernel::new(1, 2, 2, 0.5, 0.0).unwrap();
        let th = [0.1, 0.2];
        let mut zero = k.start();
        zero.push(k, 1.0, &th, 0.5).unwrap();
        let features = k.features(&th);
        // eps · w + q0 · z0 = 0.5 · q0 − q0 · 0.5, each product exact.
        zero.w = Double::sum(features[0], 0.0);
        zero.z = vec![Double::ZERO; features.len()];
        zero.z[0] = Double::sum(-0.5, 0.0);
        assert_eq!(zero.readout(k, &th), Err(Refuse::Sign));
        let mut zero = k.start_q().unwrap();
        zero.push(k, 1.0, &th, 0.5).unwrap();
        let (query, eps) = (k.features_q(&th).unwrap(), q(k.eps).unwrap());
        zero.w = i128::from(query[0].0);
        zero.z = vec![0; query.len()];
        zero.z[0] = -i128::from(eps.0);
        assert_eq!(zero.readout_q(k, &th), Err(Refuse::Sign));
    }

    /// The reversal tests have teeth: with the rule bypassed (kernels that
    /// `new` and `start_q` refuse, built here by hand), two keys at and near
    /// reversal, of values 0 and 1, are read outside [0, 1] or with a
    /// normaliser of the wrong sign. The sums are exact and it does not help:
    /// a computed kernel below `-ε` gives a key a negative weight. This is the
    /// fault the first R15 review found (F1), kept as a test of the rule's
    /// reason. One key alone reads its own value now, to one unit of 2^-31,
    /// wherever its normaliser is positive.
    #[test]
    fn without_the_floor_rule_reversal_leaves_the_hull() {
        let by_hand = |n: u32, b: u32, eps: f64| BlockKernel {
            n,
            order: b,
            pairs: b,
            width: width_of(n, b).unwrap(),
            eps,
            leak: 0.0,
        };
        let (wide, deep) = (by_hand(24, 2, 1e-3), by_hand(12, 2, 1e-8));
        assert_eq!(
            BlockKernel::new(24, 2, 2, 1e-3, 0.0),
            Err(Refuse::Resolution)
        );
        assert_eq!(deep.start_q(), Err(Refuse::Resolution));
        let mut g = 20_261_225u64;
        let (mut f64_bad, mut q_bad, mut alone) = (0, 0, 0.0f64);
        for _ in 0..200 {
            let query = [6.0 * draw(&mut g), 6.0 * draw(&mut g)];
            let keys = reversal_keys(&query, &mut g, 0.2, 2);
            let mut f = wide.start();
            let mut qd = BlockRunningQ {
                kernel: deep,
                z: vec![0; deep.width()],
                s: vec![0; deep.width()],
                w: 0,
                wv: 0,
                gain: 1 << GAIN_BITS,
                lag: 0,
            };
            for ((th, w, _), v) in keys.iter().zip([1.0, 0.0]) {
                f.push(wide, *w, th, v).unwrap();
                qd.push(deep, *w, th, v).unwrap();
                if v == 1.0 {
                    if let Ok(r) = qd.readout(deep, &query) {
                        alone = alone.max((r - 1.0).abs());
                    }
                }
            }
            match f.readout(wide, &query) {
                Ok(r) if outside(r, &[0.0, 1.0]) <= 2f64.powi(-12) => {}
                _ => f64_bad += 1,
            }
            match qd.readout(deep, &query) {
                Ok(r) if outside_q(r, &[0.0, 1.0]) <= 2f64.powi(-28) => {}
                _ => q_bad += 1,
            }
        }
        println!(
            "without the rule: f64 (24, 2) at 1e-3 bad in {f64_bad} of 200; Q32.31 (12, 2) at \
             1e-8 bad in {q_bad}; one key alone off by {alone:e}"
        );
        assert!(f64_bad > 50 && q_bad > 50, "{f64_bad} {q_bad}");
        assert!(alone <= 2f64.powi(-31), "one key alone off by {alone:e}");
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
        n: i128,
    ) -> BlockRunningQ {
        let f = |b: i128, d: i128, o: i128| b + n * (d - o);
        let words = |b: &[i128], d: &[i128], o: &[i128]| {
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
            gain: base.gain,
            lag: base.lag,
        }
    }

    /// The case of the first R15 review's F4 is gone, and this says why. There
    /// a push could be refused at `wv` alone, because the rounded first slot fell
    /// behind it. The first feature of a block is the constant `sqrt(c_0)^b`, so
    /// with exact sums `s[0]` is exactly that many times `wv`, and `z[0]` that
    /// many times `w`, whatever the keys: the slots leave the range first. The
    /// reviewer's state is kept: 2^29 keys of weight four units of 2^-31 and
    /// value -(2^32 - 1), set from the exact increment, which 200,000 real pushes
    /// confirm; one more is refused and changes nothing.
    #[test]
    fn the_first_slot_leads_the_scalars_and_a_refusal_leaves_the_state() {
        let k = BlockKernel::new(2, 1, 1, 1e-3, 0.0).unwrap();
        let first = i128::from(k.features_q(&[0.0]).unwrap()[0].0);
        assert!(first > i128::from(Q32_31::ONE.0));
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
        assert_eq!(st.z[0], (st.w >> 31) * first);
        assert_eq!(st.s[0], (st.wv >> 31) * first);
        assert_eq!(st.wv & ((1 << 31) - 1), 0, "a word of wv is whole");
        // 2^29 of them would have wv at its range; s[0] is past it by then.
        let far = add_scaled(&key0, &one, &key0, 1 << 29);
        let limit = 1u128 << 125;
        assert!(far.wv.unsigned_abs() < limit && far.s[0].unsigned_abs() > limit);
        let mut near = add_scaled(&key0, &one, &key0, 438_000_000);
        assert!(near.s[0].unsigned_abs() < limit);
        let before = near.clone();
        assert_eq!(near.push(k, 1.0, &theta, big_neg), Err(Refuse::Overflow));
        assert_eq!(near, before);
    }

    /// Halving a sum is to nearest: the error it leaves is at most one unit of
    /// 2^-93 for ever, where cutting down would leave up to two, always the
    /// same way. An odd word of either sign, halved once and by three.
    #[test]
    fn a_halving_is_to_nearest() {
        for (leak, halvings) in [(0.5, 1), (0.875, 3)] {
            let k = BlockKernel::new(1, 1, 1, 1e-3, leak).unwrap();
            let mut odd = k.start_q().unwrap();
            odd.push(k, 1.0, &[0.3], 0.5).unwrap();
            odd.lag = 0;
            odd.gain = 1 << GAIN_BITS;
            for word in [7i128, -7, 5, -5, 1, -1, 12, 1_000_003] {
                odd.z = vec![word; 3];
                let mut next = odd.clone();
                next.push(k, 1.0, &[0.3], 0.5).unwrap();
                assert_eq!(next.gain(), (1 << GAIN_BITS, 0));
                let f = k.features_q(&[0.3]).unwrap();
                let left = next.z[1] - (i128::from(f[1].0) << 62);
                let want = (word as f64 / f64::from(1 << halvings) + 0.5).floor();
                assert_eq!(left as f64, want, "{word} halved {halvings} times");
            }
        }
    }
}
