//! The mind read in scaled integers: a power-of-two scale per vector, and
//! fixed-point mantissas inside it (ONE_MIND.md §3.7.10 part 2, packet T-6).
//! Provenance: written in this repository (2026-12-18, audit thread, branch
//! `submit/mind-read-scaled`) at the owner's ask of 2026-12-18 15:34Z: audit
//! the float64 of `mind_read.rs` and use "the mix of float and fixed point.
//! one should keep the container scale invariant while the other allows for
//! the inner product to allow determinism within scales". Caller pattern:
//! `mind_read.rs` (packet V2-2), whose `read_f64` is the oracle here. Callers:
//! `tests/mind_read_scaled.rs`. Review: `evidence/review/mind-read-scaled.txt`;
//! R15 and its fixes: `evidence/review/mind-read-scaled-R15.txt`.
//!
//! # The two parts
//!
//! A vector `x` is held as `x[j] = m[j] · 2^exp`: one exponent for the whole
//! vector (the float part, the *container*) and one signed integer of
//! `bits` bits per element (the fixed part).
//!
//! - **The container is scale invariant.** Multiplying a vector by `2^s`
//!   changes its exponent by `s` and none of its mantissas, so the precision
//!   of a vector does not depend on its magnitude, and no magnitude
//!   overflows a fixed format. A single global fixed-point format (Q32.31
//!   for everything) has neither property.
//! - **The inner product is exact inside the scale.** `h · k` is
//!   `2^(exp_h + exp_k) · Σ m_h[j] · m_k[j]`, and the sum is of integers in
//!   an `i64` that cannot overflow (checked at mint). Integer addition is
//!   associative, so every summation order, every vector width and every
//!   device gives the same bits. A float sum does not: its value depends on
//!   the order (`tests/mind_read_scaled.rs` shows `read_f64`'s own dot
//!   product changing with the order on one input).
//!
//! # What is exact, what is a stated rounding, what is bounded
//!
//! Every operation below is on integers; this file calls no float operation
//! outside [`Scaled::quantize`] (which reads the bits of an `f64`) and
//! [`Read::to_f64`] (a view). So one input gives one output on every
//! machine, bit for bit.
//!
//! 1. *Exact:* the scores as integers with an exponent, their order, the
//!    top-`K` set and its order (ties to the lower atom index).
//! 2. *Stated rounding, deterministic:* the softmax. `Δ_i = (s_max − s_i) /
//!    √d` is floored to Q32.31 with `√d` taken as `floor(√d · 2^31) / 2^31`;
//!    the weight is `om_fixed::exp_neg(Δ_i)` (CORDIC, no platform `exp`);
//!    a `Δ` of 48 or more has weight 0. Two terms whose exponents are more
//!    than 64 apart are aligned by flooring the smaller one.
//! 3. *Bounded, not exact:* the distance from the real-number operator.
//!    Quantising to `bits` bits moves each element by at most half a unit
//!    in the last place of its vector, `2^(exp − 1)`. How far that moves the
//!    output is measured against `read_f64` on the pinned vectors in the
//!    test file and is not derived here.
//!
//! # Cost
//!
//! [`Table::mint`] validates and quantises once. A read validates nothing,
//! allocates one score per atom, and selects the top `K` in time linear in
//! the atom count (`select_nth_unstable_by`), then orders those `K`. It
//! still reads every key: there is no index here, and
//! [`bytes_read_per_token`] says what a read touches.

#![forbid(unsafe_code)]

use core::cmp::Ordering;
use om_fixed::cordic::exp_neg;
use om_ir::regulator::Q32_31;

/// Why a call was refused. The name is the cause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refuse {
    /// A vector of length 0, or a table of no atoms.
    Empty,
    /// Lengths disagree: a row against `d`, keys against values, a query
    /// against the table.
    DimMismatch,
    /// `top_k` was 0, above the atom count, or above [`MAX_TOP_K`].
    TopK,
    /// A scalar was not finite.
    Input,
    /// `bits` outside `2..=16`, or a query of another width than the table.
    Bits,
    /// `d` so large that a sum of `d` mantissa products could leave `i64`.
    Width,
    /// An exponent moved outside `±MAX_EXP`, or an output too wide to
    /// renormalise in 128 bits.
    Range,
    /// A summation order that is not a permutation of `0..d`: an index
    /// repeated or out of range.
    Order,
}

/// The mantissa widths this file accepts.
pub const MIN_BITS: u8 = 2;
pub const MAX_BITS: u8 = 16;

/// The largest `d`: `d` products below `2^30` each stay below `2^62`.
pub const MAX_D: usize = 1 << 32;

/// The largest `top_k`: a weight below `2^33` times a mantissa below `2^15`,
/// lifted by at most 64 binades, is below `2^112`; `2^12` of them stay
/// inside `i128`.
pub const MAX_TOP_K: usize = 1 << 12;

/// The largest exponent magnitude a vector may carry. An `f64` gives at most
/// 1,100; [`Scaled::scaled_by`] refuses to go beyond this, so sums of two
/// exponents cannot leave `i32`.
pub const MAX_EXP: i32 = 1 << 20;

/// A `Δ` at or above this many units has weight zero (`e^-48 < 2^-69`,
/// below the last place of a Q32.31 weight).
const DELTA_CAP: i64 = 48;

/// A vector as one exponent and `bits`-bit mantissas:
/// `x[j] = m[j] · 2^exp`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scaled {
    exp: i32,
    bits: u8,
    m: Vec<i16>,
}

impl Scaled {
    /// The nearest `bits`-bit vector to `x` under one shared exponent: the
    /// exponent puts the largest magnitude's mantissa in
    /// `[2^(bits−2), 2^(bits−1))`, and every element is rounded to the
    /// nearest integer, halves to even. Read from the bits of each `f64`,
    /// with no float operation, so the result is the same on every machine.
    /// A vector of zeros has exponent 0.
    pub fn quantize(x: &[f64], bits: u8) -> Result<Scaled, Refuse> {
        if !(MIN_BITS..=MAX_BITS).contains(&bits) {
            return Err(Refuse::Bits);
        }
        if x.is_empty() {
            return Err(Refuse::Empty);
        }
        let mut parts = Vec::with_capacity(x.len());
        let mut top: Option<i32> = None;
        for &v in x {
            let p = decompose(v)?;
            if p.1 != 0 {
                // Position of the leading bit: value in [2^lead, 2^(lead+1)).
                let lead = p.2 + (63 - p.1.leading_zeros() as i32);
                top = Some(top.map_or(lead, |t| t.max(lead)));
            }
            parts.push(p);
        }
        let Some(top) = top else {
            return Ok(Scaled {
                exp: 0,
                bits,
                m: vec![0; x.len()],
            });
        };
        let limit = 1i64 << (bits - 1);
        let mut exp = top - (i32::from(bits) - 2);
        loop {
            let m: Vec<i64> = parts
                .iter()
                .map(|&(neg, mant, e)| {
                    let r = round_shift(mant, e - exp);
                    if neg {
                        -r
                    } else {
                        r
                    }
                })
                .collect();
            // Rounding can carry the largest element up to the limit; one
            // more binade always fits.
            if m.iter().all(|&v| v.abs() < limit) {
                return Ok(Scaled {
                    exp,
                    bits,
                    m: m.into_iter().map(|v| v as i16).collect(),
                });
            }
            exp += 1;
        }
    }

    pub fn exp(&self) -> i32 {
        self.exp
    }
    pub fn bits(&self) -> u8 {
        self.bits
    }
    pub fn mantissas(&self) -> &[i16] {
        &self.m
    }

    /// The same vector times `2^by`: the exponent moves, no mantissa does.
    pub fn scaled_by(&self, by: i32) -> Result<Scaled, Refuse> {
        let exp = self
            .exp
            .checked_add(by)
            .filter(|e| e.abs() <= MAX_EXP)
            .ok_or(Refuse::Range)?;
        Ok(Scaled {
            exp,
            bits: self.bits,
            m: self.m.clone(),
        })
    }
}

/// `(negative, mantissa, exponent)` with `|v| = mantissa · 2^exponent`,
/// exactly. Zero is `(_, 0, 0)`.
fn decompose(v: f64) -> Result<(bool, u64, i32), Refuse> {
    let b = v.to_bits();
    let neg = b >> 63 == 1;
    let e = ((b >> 52) & 0x7ff) as i32;
    let frac = b & ((1u64 << 52) - 1);
    match e {
        0x7ff => Err(Refuse::Input),
        0 => Ok((neg, frac, if frac == 0 { 0 } else { -1074 })),
        _ => Ok((neg, frac | (1u64 << 52), e - 1075)),
    }
}

/// `mant · 2^shift` rounded to the nearest integer, halves to even.
fn round_shift(mant: u64, shift: i32) -> i64 {
    if mant == 0 {
        return 0;
    }
    if shift >= 0 {
        // Only reached with a result below 2^16 (the exponent was chosen
        // from the largest element), so the shift cannot overflow.
        return (mant << shift) as i64;
    }
    let s = (-shift) as u32;
    if s > 64 {
        return 0;
    }
    let wide = u128::from(mant);
    let whole = (wide >> s) as u64;
    let rest = wide & ((1u128 << s) - 1);
    let half = 1u128 << (s - 1);
    let up = rest > half || (rest == half && whole & 1 == 1);
    (whole + u64::from(up)) as i64
}

/// An integer with a binary exponent: `v · 2^e`.
type Num = (i64, i32);

fn bit_len(v: u64) -> i32 {
    64 - v.leading_zeros() as i32
}

/// The exact order of two numbers `v · 2^e`.
fn cmp_num(a: Num, b: Num) -> Ordering {
    match (a.0.signum(), b.0.signum()) {
        (x, y) if x != y => x.cmp(&y),
        (0, _) => Ordering::Equal,
        (sign, _) => {
            let magnitude = cmp_magnitude(a, b);
            if sign > 0 {
                magnitude
            } else {
                magnitude.reverse()
            }
        }
    }
}

/// `|a|` against `|b|`, both non-zero.
fn cmp_magnitude(a: Num, b: Num) -> Ordering {
    let (ma, mb) = (a.0.unsigned_abs(), b.0.unsigned_abs());
    let (la, lb) = (
        i64::from(bit_len(ma)) + i64::from(a.1),
        i64::from(bit_len(mb)) + i64::from(b.1),
    );
    if la != lb {
        return la.cmp(&lb);
    }
    // Equal leading-bit positions: the exponents differ by the difference
    // of two bit lengths, under 64, so the shift fits.
    if a.1 >= b.1 {
        (u128::from(ma) << (a.1 - b.1)).cmp(&u128::from(mb))
    } else {
        u128::from(ma).cmp(&(u128::from(mb) << (b.1 - a.1)))
    }
}

/// `a − b` for `a >= b`, as `(magnitude, exponent)`. Exact when the two
/// exponents are within 64; otherwise the term of the smaller exponent is
/// floored at `2^-64` of the larger one's unit.
fn sub_num(a: Num, b: Num) -> (u128, i32) {
    let unit = a.1.min(b.1).max(a.1.max(b.1) - 64);
    let lift = |n: Num| -> i128 {
        let up = n.1 - unit;
        if up >= 0 {
            i128::from(n.0) << up
        } else if up <= -64 {
            if n.0 < 0 {
                -1
            } else {
                0
            }
        } else {
            i128::from(n.0) >> -up
        }
    };
    let diff = lift(a) - lift(b);
    (diff.max(0) as u128, unit)
}

/// `floor(√d · 2^31)`: the integer square root of `d · 2^62`.
fn sqrt_q31(d: usize) -> u128 {
    let n = (d as u128) << 62;
    let mut r = 1u128 << ((128 - n.leading_zeros()).div_ceil(2));
    loop {
        let next = (r + n / r) >> 1;
        if next >= r {
            return r;
        }
        r = next;
    }
}

/// `floor(diff · 2^(exp + 62) / root)` in Q32.31 units, capped at
/// [`DELTA_CAP`]: the score gap divided by `√d`.
fn delta_q31(diff: u128, exp: i32, root: u128) -> i64 {
    let cap = DELTA_CAP << 31;
    if diff == 0 {
        return 0;
    }
    let t = i64::from(exp) + 62;
    let len = i64::from(128 - diff.leading_zeros() as i32);
    let root_len = i64::from(128 - root.leading_zeros() as i32);
    // The quotient has at least `len + t − root_len` bits.
    if len + t - root_len > 38 {
        return cap;
    }
    let q = if t >= 0 {
        (diff << t) / root
    } else if -t >= 128 {
        0
    } else {
        (diff >> -t) / root
    };
    q.min(cap as u128) as i64
}

/// Keys and values of `A` atoms, quantised once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Table {
    d: usize,
    bits: u8,
    keys: Vec<Scaled>,
    values: Vec<Scaled>,
}

impl Table {
    /// Quantises `keys` and `values` (one row per atom, each of length `d`)
    /// to `bits`-bit mantissas, each row under its own exponent. Everything
    /// a read would otherwise check is checked here, once.
    pub fn mint(keys: &[Vec<f64>], values: &[Vec<f64>], bits: u8) -> Result<Table, Refuse> {
        if !(MIN_BITS..=MAX_BITS).contains(&bits) {
            return Err(Refuse::Bits);
        }
        if keys.is_empty() {
            return Err(Refuse::Empty);
        }
        if values.len() != keys.len() {
            return Err(Refuse::DimMismatch);
        }
        let d = keys[0].len();
        if d == 0 {
            return Err(Refuse::Empty);
        }
        if d > MAX_D {
            return Err(Refuse::Width);
        }
        let rows = |rows: &[Vec<f64>]| -> Result<Vec<Scaled>, Refuse> {
            rows.iter()
                .map(|r| {
                    if r.len() != d {
                        return Err(Refuse::DimMismatch);
                    }
                    Scaled::quantize(r, bits)
                })
                .collect()
        };
        Ok(Table {
            d,
            bits,
            keys: rows(keys)?,
            values: rows(values)?,
        })
    }

    pub fn d(&self) -> usize {
        self.d
    }
    pub fn atoms(&self) -> usize {
        self.keys.len()
    }
    pub fn bits(&self) -> u8 {
        self.bits
    }
    pub fn key(&self, atom: usize) -> &Scaled {
        &self.keys[atom]
    }
    pub fn value(&self, atom: usize) -> &Scaled {
        &self.values[atom]
    }

    /// The same table with every key times `2^by`.
    pub fn keys_scaled_by(&self, by: i32) -> Result<Table, Refuse> {
        Ok(Table {
            keys: self
                .keys
                .iter()
                .map(|k| k.scaled_by(by))
                .collect::<Result<_, _>>()?,
            ..self.clone()
        })
    }

    /// The same table with every value times `2^by`.
    pub fn values_scaled_by(&self, by: i32) -> Result<Table, Refuse> {
        Ok(Table {
            values: self
                .values
                .iter()
                .map(|v| v.scaled_by(by))
                .collect::<Result<_, _>>()?,
            ..self.clone()
        })
    }

    /// The score of every atom, `h · key`, as an exact integer with an
    /// exponent. `order` is the order in which the `d` products are summed,
    /// a permutation of `0..d`; the answer does not depend on it, which is
    /// the point, and the test file checks it. An `order` that repeats or
    /// leaves out an index would sum another product set, so it is refused.
    pub fn scores_in_order(&self, h: &Scaled, order: &[usize]) -> Result<Vec<(i64, i32)>, Refuse> {
        self.check(h)?;
        if order.len() != self.d {
            return Err(Refuse::DimMismatch);
        }
        let mut seen = vec![false; self.d];
        for &j in order {
            match seen.get_mut(j) {
                Some(s) if !*s => *s = true,
                _ => return Err(Refuse::Order),
            }
        }
        Ok(self
            .keys
            .iter()
            .map(|k| {
                let mut s = 0i64;
                for &j in order {
                    s += i64::from(h.m[j]) * i64::from(k.m[j]);
                }
                (s, h.exp + k.exp)
            })
            .collect())
    }

    fn check(&self, h: &Scaled) -> Result<(), Refuse> {
        if h.m.len() != self.d {
            return Err(Refuse::DimMismatch);
        }
        if h.bits != self.bits {
            return Err(Refuse::Bits);
        }
        Ok(())
    }

    /// The mind read: `softmax(top_K(h · K^T / √d)) · V`, in the rules of
    /// the module doc.
    pub fn read(&self, h: &Scaled, top_k: usize) -> Result<Read, Refuse> {
        self.check(h)?;
        if top_k == 0 || top_k > self.atoms() || top_k > MAX_TOP_K {
            return Err(Refuse::TopK);
        }
        let scores: Vec<Num> = self
            .keys
            .iter()
            .map(|k| {
                let s: i64 =
                    h.m.iter()
                        .zip(&k.m)
                        .map(|(&a, &b)| i64::from(a) * i64::from(b))
                        .sum();
                (s, h.exp + k.exp)
            })
            .collect();

        // Largest score first, ties to the lower index: a strict total
        // order, so the selection is the same whatever the algorithm.
        let by_score = |&a: &usize, &b: &usize| cmp_num(scores[b], scores[a]).then(a.cmp(&b));
        let mut top: Vec<usize> = (0..self.atoms()).collect();
        if top_k < top.len() {
            top.select_nth_unstable_by(top_k - 1, by_score);
            top.truncate(top_k);
        }
        top.sort_unstable_by(by_score);

        let root = sqrt_q31(self.d);
        let best = scores[top[0]];
        let weights: Vec<i64> = top
            .iter()
            .map(|&i| {
                let (diff, exp) = sub_num(best, scores[i]);
                exp_neg(Q32_31(delta_q31(diff, exp, root))).0.max(0)
            })
            .collect();
        let z: i128 = weights.iter().map(|&w| i128::from(w)).sum();
        // The best atom's gap is 0, so its weight is `exp_neg(0)`, not 0.
        debug_assert!(z > 0);

        // Values under one exponent; one more than 64 binades below the
        // largest is floored, as in `sub_num`.
        // `top` holds at least one atom (top_k >= 1 and checked), so these are Some.
        let high = top.iter().map(|&i| self.values[i].exp).max().unwrap_or(0);
        let low = top.iter().map(|&i| self.values[i].exp).min().unwrap_or(0);
        let unit = low.max(high - 64);
        let mut num = vec![0i128; self.d];
        for (&i, &w) in top.iter().zip(&weights) {
            let v = &self.values[i];
            let up = v.exp - unit;
            for (n, &m) in num.iter_mut().zip(&v.m) {
                let term = i128::from(w) * i128::from(m);
                *n += if up >= 0 {
                    term << up
                } else if up <= -127 {
                    if term < 0 {
                        -1
                    } else {
                        0
                    }
                } else {
                    term >> -up
                };
            }
        }
        Ok(Read {
            atoms: top,
            weights,
            num,
            den: z,
            exp: unit,
            bits: self.bits,
        })
    }
}

/// What a read returns: the atoms it used, their weights, and the output as
/// exact integers, `y[j] = num[j] / den · 2^exp`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Read {
    /// The top-`K` atoms, best first.
    pub atoms: Vec<usize>,
    /// Their unnormalised weights in Q32.31, in the same order.
    pub weights: Vec<i64>,
    pub num: Vec<i128>,
    pub den: i128,
    pub exp: i32,
    bits: u8,
}

impl Read {
    /// The output as a [`Scaled`] vector of the table's width, for the next
    /// integer stage: `num / den` rounded to the nearest, halves to even,
    /// under one exponent chosen as [`Scaled::quantize`] chooses it, so the
    /// largest mantissa magnitude is in `[2^(bits−2), 2^(bits−1))`. That is
    /// `quantize` applied to the exact ratio; `quantize(&self.to_f64())`
    /// can differ from it only where `to_f64`'s rounding to 53 bits moves a
    /// ratio across a half unit of the table's width.
    pub fn to_scaled(&self) -> Result<Scaled, Refuse> {
        // `num` has width d >= 1 (checked at read time), so this is Some.
        let largest = self.num.iter().map(|n| n.unsigned_abs()).max().unwrap_or(0);
        if largest == 0 {
            return Ok(Scaled {
                exp: 0,
                bits: self.bits,
                m: vec![0; self.num.len()],
            });
        }
        let den = self.den as u128;
        let (ln, ld) = (
            128 - largest.leading_zeros() as i32,
            128 - den.leading_zeros() as i32,
        );
        let limit = 1u128 << (self.bits - 1);
        // 2^(ln − ld − 1) < largest / den < 2^(ln − ld + 1), so at this
        // shift the largest exact quotient is in (2^(bits−3), 2^(bits−1)).
        // As in `quantize`, the binade is set by the exact value, not by its
        // rounding: if the exact largest quotient is below 2^(bits−2), take
        // one binade more, which puts it in [2^(bits−2), 2^(bits−1)).
        // (Deciding on the rounded value is not the same: a quotient of 3.7
        // at 4 bits rounds to 4, inside the binade, at one exponent too high.)
        let mut shift = i32::from(self.bits) - 2 - (ln - ld);
        let floor_bits = u32::from(self.bits) - 2;
        let below = if shift >= 0 {
            shl(largest, shift.unsigned_abs())? < shl(den, floor_bits)?
        } else {
            largest < shl(den, floor_bits + shift.unsigned_abs())?
        };
        if below {
            shift += 1;
        }
        // `num / den · 2^shift`, each rounded to the nearest, halves to even.
        let round_at = |shift: i32| -> Result<Vec<u128>, Refuse> {
            self.num
                .iter()
                .map(|&n| {
                    let a = n.unsigned_abs();
                    let (p, q) = if shift >= 0 {
                        (shl(a, shift.unsigned_abs())?, den)
                    } else {
                        (a, shl(den, shift.unsigned_abs())?)
                    };
                    // q < 2^127 (`shl`), so `rest * 2` fits.
                    let (whole, rest) = (p / q, p % q);
                    let up = rest * 2 > q || (rest * 2 == q && whole & 1 == 1);
                    Ok(whole + u128::from(up))
                })
                .collect()
        };
        let mut rounded = round_at(shift)?;
        // Rounding can carry the largest up to the limit, as in `quantize`:
        // its quotient was at least 2^(bits−1) − 1/2, so one binade less
        // rounds it to exactly 2^(bits−2). A second carry would mean the
        // bounds above are wrong: refused by name, not looped on.
        if rounded.iter().any(|&r| r >= limit) {
            shift -= 1;
            rounded = round_at(shift)?;
            if rounded.iter().any(|&r| r >= limit) {
                return Err(Refuse::Range);
            }
        }
        let exp = self
            .exp
            .checked_sub(shift)
            .filter(|e| e.abs() <= MAX_EXP)
            .ok_or(Refuse::Range)?;
        let m = self
            .num
            .iter()
            .zip(&rounded)
            .map(|(&n, &r)| if n < 0 { -(r as i64) } else { r as i64 } as i16)
            .collect();
        Ok(Scaled {
            exp,
            bits: self.bits,
            m,
        })
    }

    /// The output as `f64`, to compare with `read_f64`. A view: nothing in
    /// the read depends on it.
    pub fn to_f64(&self) -> Vec<f64> {
        let den = self.den as f64;
        self.num
            .iter()
            .map(|&n| mul_pow2(n as f64 / den, self.exp))
            .collect()
    }
}

/// `x · 2^s`, refused as [`Refuse::Range`] unless it is below `2^127`.
fn shl(x: u128, s: u32) -> Result<u128, Refuse> {
    if x == 0 {
        return Ok(0);
    }
    if x.leading_zeros() <= s {
        return Err(Refuse::Range);
    }
    Ok(x << s)
}

/// `x · 2^e` by exact multiplications (no `powi`).
fn mul_pow2(mut x: f64, mut e: i32) -> f64 {
    while e > 0 {
        let step = e.min(1000);
        x *= f64::from_bits(((1023 + i64::from(step)) as u64) << 52);
        e -= step;
    }
    while e < 0 {
        let step = (-e).min(1000);
        x *= f64::from_bits(((1023 - i64::from(step)) as u64) << 52);
        e += step;
    }
    x
}

/// Bytes a read touches with no index, at `bits`-bit mantissas packed to
/// whole bytes and a 4-byte exponent a row, as a store would hold them:
/// every key, then the `top_k` values. Scores and weights are 8 bytes each.
/// [`Table`] itself holds every width in `i16`, so in memory a width of 8 or
/// less touches what 16 does; the packed row is the store's, not built here.
pub fn bytes_read_per_token(d: usize, atoms: usize, top_k: usize, bits: u8) -> usize {
    let row = d * usize::from(bits).div_ceil(8) + 4;
    atoms * row + top_k * row + top_k * 16
}

/// The same with an index that returns the top `K` without a scan: the
/// `top_k` keys to score and the `top_k` values.
pub fn bytes_read_per_token_indexed(d: usize, top_k: usize, bits: u8) -> usize {
    let row = d * usize::from(bits).div_ceil(8) + 4;
    2 * top_k * row + top_k * 16
}

#[cfg(test)]
mod tests {
    use super::sub_num;

    /// Exponents 65 to 127 apart: the unit is 64 binades below the larger
    /// one, and the other term is floored to it (`>> -up`), toward minus
    /// infinity. No public read reaches this branch with an effect above
    /// Q32.31 (evidence/review/mind-read-scaled-R15.txt F6), so it is
    /// tested here, on the function itself.
    #[test]
    fn a_term_65_to_127_binades_below_is_floored_to_the_unit() {
        // b = 2^30 · 2^0 lies 100 binades below a = 1 · 2^100: unit 36,
        // b floors to 0 there.
        assert_eq!(sub_num((1, 100), (1 << 30, 0)), (1u128 << 64, 36));
        // a = 2^40 · 2^0 against b = −2^100: a floors to 2^4 at unit 36.
        assert_eq!(sub_num((1 << 40, 0), (-1, 100)), ((1u128 << 64) + 16, 36));
        // A negative far term floors down, not toward zero:
        // (−3·2^36 − 1) / 2^36 floors to −4.
        assert_eq!(
            sub_num((-(3i64 << 36) - 1, 0), (-1, 100)),
            ((1u128 << 64) - 4, 36)
        );
        // Within 64 binades nothing is floored.
        assert_eq!(sub_num((1, 64), (-1, 0)), ((1u128 << 64) + 1, 0));
    }
}
