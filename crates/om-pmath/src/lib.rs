//! Pinned float32 math (ONE_MIND.md §3.4.5.3, packet T-S1c).
//!
//! Provenance: written in Atoma-Engineering-Lab for packet T-S1c (owner,
//! 2026-12-20: "Design and build them", on pinned math shipped with the
//! server). No source counterpart. PROPOSED.
//!
//! Every function here is built from IEEE-754 binary32 operations that are
//! correctly rounded on every conforming machine: add, subtract, multiply,
//! fused multiply-add, comparisons, and moves of bits. No division, no square
//! root, no host libm. So the result of each function is the same bit pattern
//! on any machine that runs this code, and on any machine that runs the same
//! algorithm written in another language: `native/rt/rt_pmath.h` is the C++
//! and Metal twin, and the digests in `native/rt/pmath_digests.txt` are
//! asserted by both sides (tests/pmath.rs here, test_pmath.cpp there).
//!
//! One rule keeps the twins equal: no product is ever added to anything
//! except through an explicit fused multiply-add. A C++ or Metal compiler may
//! fuse `a * b + c` on its own (contraction); written this way there is no
//! such expression left to fuse, and the Rust compiler never fuses.
//!
//! Accuracy is measured, not promised: tests/pmath.rs states each function's
//! largest error in units in the last place against a float64 reference over
//! a sweep of the inputs, and ONE_MIND §3.4.5.3 records the exhaustive run.
//! These are not correctly rounded; they are the same everywhere.

#[inline(always)]
fn fb(bits: u32) -> f32 {
    f32::from_bits(bits)
}

#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    // A true fused multiply-add on every target (software where the chip has
    // none), never a multiply and an add.
    a.mul_add(b, c)
}

/// The flush-to-zero contract: a value below the normal range (a subnormal)
/// is a zero of its sign, on the way in and on the way out of every public
/// function of one or two floats ([`scale2`], the building block, does not
/// apply it). Apple's GPUs flush subnormals in float arithmetic (measured on
/// the M1, evidence/m1/ts1c), so this is the one behaviour every device can
/// give; done here by bits, so no device can change it.
#[inline(always)]
pub fn ftz(x: f32) -> f32 {
    let b = x.to_bits();
    if b & 0x7f80_0000 == 0 {
        f32::from_bits(b & 0x8000_0000)
    } else {
        x
    }
}

const LOG2E: u32 = 0x3fb8_aa3b;
const SHIFT: u32 = 0x4b40_0000; // 1.5 * 2^23: adding it rounds to an integer
const LN2_HI: u32 = 0x3f31_7218;
const LN2_LO: u32 = 0xb102_e308;
const LN2_HI9: u32 = 0x3f31_7200; // ln 2 with its low 9 bits zero: k * this is exact
const LN2_LO9: u32 = 0x35bf_be8e;
const SQRT2: u32 = 0x3fb5_04f3;
const EXP_MAX: u32 = 0x42b1_7218; // above this exp overflows
const EXP_MIN: u32 = 0xc2cf_f1b4; // below this exp is 0

/// `p * 2^n` with one rounding, for normal `p` with `|p| < 2^24` and any `n`
/// (held to -300..=300). For `n` below -126 a result below the normal range is
/// a zero; for `n` from -126 to 127 this is the plain product, which may be
/// subnormal.
pub fn scale2(p: f32, n: i32) -> f32 {
    let n = n.clamp(-300, 300);
    let pow = |e: i32| fb(((e + 127) as u32) << 23); // e in [-126, 127]
    if n > 127 {
        let a = p * pow(127);
        let m = n - 127;
        if m > 127 {
            return a * pow(127) * pow(m - 127);
        }
        a * pow(m)
    } else if n < -126 {
        let m = n + 126; // the first product stays normal, so it is exact
        if m < -126 {
            return 0.0 * p;
        }
        // Either the result is below the normal range, which pinned math
        // returns as zero (decided here on the exact value, not after a
        // rounding), or the second product is exact.
        let t = p * pow(m);
        if t.abs() < 1.0 {
            return 0.0 * p;
        }
        t * pow(-126)
    } else {
        p * pow(n)
    }
}

/// e^x = p * 2^k with p in [0.7, 1.42], for x in [EXP_MIN, EXP_MAX].
fn exp_parts(x: f32) -> (f32, i32) {
    // k = round(x / ln 2) by the shift trick, in one fused operation.
    let shift = fb(SHIFT);
    let k = fma(x, fb(LOG2E), shift) - shift;
    // r = x - k ln 2, in two parts.
    let r = fma(-k, fb(LN2_HI), x);
    let r = fma(-k, fb(LN2_LO), r);
    // e^r on |r| <= 0.35: Taylor to degree 7.
    let mut p = fb(0x3950_0d01); // 1/7!
    p = fma(p, r, fb(0x3ab6_0b61)); // 1/6!
    p = fma(p, r, fb(0x3c08_8889)); // 1/5!
    p = fma(p, r, fb(0x3d2a_aaab)); // 1/4!
    p = fma(p, r, fb(0x3e2a_aaab)); // 1/3!
    p = fma(p, r, fb(0x3f00_0000)); // 1/2
    p = fma(p, r, 1.0);
    p = fma(p, r, 1.0);
    (p, k as i32)
}

/// e^x.
fn exp_n(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x > fb(EXP_MAX) {
        return f32::INFINITY;
    }
    if x < fb(EXP_MIN) {
        return 0.0;
    }
    let (p, k) = exp_parts(x);
    scale2(p, k)
}

/// exp under the flush-to-zero contract (see `ftz`).
pub fn exp(x: f32) -> f32 {
    ftz(exp_n(ftz(x)))
}

/// `(m, e)` with `x = m * 2^e` and `m` in [1, 2), for finite `x > 0`.
fn split(x: f32) -> (f32, i32) {
    let mut b = x.to_bits();
    let mut e = ((b >> 23) & 0xff) as i32;
    if e == 0 {
        // subnormal: scale by 2^23 exactly first
        b = (x * fb(0x4b00_0000)).to_bits();
        e = ((b >> 23) & 0xff) as i32 - 23;
    }
    (fb((b & 0x007f_ffff) | 0x3f80_0000), e - 127)
}

/// 1/m for m in [1, 2), by Newton steps from a linear start.
fn recip_unit(m: f32) -> f32 {
    // 24/17 - 8/17 m is within 1/17 of 1/m on [1, 2]
    let mut y = fma(fb(0xbef0_f0f1), m, fb(0x3fb4_b4b5));
    for _ in 0..3 {
        let e = fma(-m, y, 1.0);
        y = fma(y, e, y);
    }
    // a last step with the error formed exactly
    let e = fma(-m, y, 1.0);
    fma(y, e, y)
}

/// 1/x.
fn recip_n(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        };
    }
    if x.is_infinite() {
        return if x < 0.0 { -0.0 } else { 0.0 };
    }
    let (m, e) = split(x.abs());
    let y = scale2(recip_unit(m), -e);
    if x < 0.0 {
        -y
    } else {
        y
    }
}

/// recip under the flush-to-zero contract (see `ftz`).
pub fn recip(x: f32) -> f32 {
    ftz(recip_n(ftz(x)))
}

/// a / b, as a * (1/b) with one correction step.
fn div_core(a: f32, b: f32) -> f32 {
    let y = recip(b);
    let q = a * y;
    if !q.is_finite() || q == 0.0 || !y.is_finite() || y == 0.0 {
        return q;
    }
    let r = fma(-q, b, a);
    fma(r, y, q)
}

/// a / b. An operand below 2^-64 is scaled by 2^80 first, so the
/// correction's residual never falls below the normal range, where a device
/// that flushes it would round differently.
fn div_n(a: f32, b: f32) -> f32 {
    let (ma, mb) = (a.abs(), b.abs());
    let sa = ma != 0.0 && ma < fb(0x1f80_0000); // 2^-64
    let sb = mb != 0.0 && mb < fb(0x1f80_0000);
    let up = fb(0x6780_0000); // 2^80
    let q = div_core(if sa { a * up } else { a }, if sb { b * up } else { b });
    if sa == sb {
        return q;
    }
    if sb {
        return q * up;
    }
    if q.abs() < fb(0x2880_0000) {
        // q * 2^-80 is below the normal range (2^-46 = 2^-126 * 2^80)
        return 0.0 * q;
    }
    q * fb(0x1780_0000) // 2^-80, exact
}

/// a / b under the flush-to-zero contract.
pub fn div(a: f32, b: f32) -> f32 {
    ftz(div_n(ftz(a), ftz(b)))
}

/// 1/sqrt(x).
fn rsqrt_n(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::INFINITY;
    }
    if x.is_infinite() {
        return 0.0;
    }
    let (m, e) = split(x);
    // make the exponent even: x = m' * 2^(2h), m' in [1, 4)
    let (m, e) = if e & 1 != 0 { (m * 2.0, e - 1) } else { (m, e) };
    let h = 0.5 * m;
    // start: the line 4/3 - m/3, held at 0.5 or above; within 21 percent of
    // 1/sqrt(m) on [1, 4]
    let mut y = fma(fb(0xbeaa_aaab), m, fb(0x3faa_aaab)); // -m/3 + 4/3, then refined
    if y < 0.5 {
        y = 0.5;
    }
    for _ in 0..4 {
        let t = y * y;
        let d = fma(-h, t, 0.5);
        y = fma(y, d, y);
    }
    let t = y * y;
    let d = fma(-h, t, 0.5);
    let y = fma(y, d, y);
    scale2(y, -(e / 2))
}

/// rsqrt under the flush-to-zero contract (see `ftz`).
pub fn rsqrt(x: f32) -> f32 {
    ftz(rsqrt_n(ftz(x)))
}

/// The natural logarithm.
fn log_n(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return x;
    }
    let (mut m, mut e) = split(x);
    if m > fb(SQRT2) {
        m *= 0.5;
        e += 1;
    }
    let f = m - 1.0; // exact
    let l = log1p_reduced(f);
    let k = e as f32;
    // k * LN2_HI9 is exact, so this is one rounding of (k ln2_lo + l) + k ln2_hi
    let lo = fma(k, fb(LN2_LO9), l);
    fma(k, fb(LN2_HI9), lo)
}

/// log under the flush-to-zero contract (see `ftz`).
pub fn log(x: f32) -> f32 {
    ftz(log_n(ftz(x)))
}

/// log(1 + f) for f in [sqrt(1/2) - 1, sqrt(2) - 1], in fdlibm's form
/// f - (f^2/2 - s (f^2/2 + R(s^2))) with s = f / (2 + f), so the rounding of
/// s touches only the small correction.
fn log1p_reduced(f: f32) -> f32 {
    let s = div(f, 2.0 + f);
    let z = s * s;
    let mut q = fb(0x3e1d_89d9); // 2/13
    q = fma(q, z, fb(0x3e3a_2e8c)); // 2/11
    q = fma(q, z, fb(0x3e63_8e39)); // 2/9
    q = fma(q, z, fb(0x3e92_4925)); // 2/7
    q = fma(q, z, fb(0x3ecc_cccd)); // 2/5
    q = fma(q, z, fb(0x3f2a_aaab)); // 2/3
    let hfsq = 0.5 * f * f;
    let w = fma(z, q, hfsq); // f^2/2 + R
    let c = fma(-s, w, hfsq); // f^2/2 - s w
    f - c
}

/// log(1 + u).
fn log1p_n(u: f32) -> f32 {
    if u.is_nan() || u < -1.0 {
        return f32::NAN;
    }
    if u == -1.0 {
        return f32::NEG_INFINITY;
    }
    if u.is_infinite() {
        return u;
    }
    let v = 1.0 + u;
    if v == 1.0 {
        return u;
    }
    // log(1 + u) = log(v) + (u - (v - 1)) / v
    let c = u - (v - 1.0);
    fma(c, recip(v), log(v))
}

/// log1p under the flush-to-zero contract (see `ftz`).
pub fn log1p(x: f32) -> f32 {
    ftz(log1p_n(ftz(x)))
}

/// 1 / (1 + e^-x); for x < 0 as e^x / (1 + e^x), so a result below the
/// normal range keeps the precision of e^x.
fn sigmoid_n(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x >= 0.0 {
        return recip(1.0 + exp(-x));
    }
    let e = exp(x);
    e * recip(1.0 + e)
}

/// sigmoid under the flush-to-zero contract (see `ftz`).
pub fn sigmoid(x: f32) -> f32 {
    ftz(sigmoid_n(ftz(x)))
}

/// x * sigmoid(x). Below -64, where 1 + e^x is 1, as x e^x formed from the
/// parts of e^x so that a result near the bottom of the normal range is
/// rounded once.
fn silu_n(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x < -64.0 {
        if x < fb(EXP_MIN) {
            return -0.0;
        }
        let (p, k) = exp_parts(x);
        return scale2(x * p, k);
    }
    mul_low(x, sigmoid(x))
}

/// a * b, where a product at or below 2^-125 is formed with the smaller
/// operand scaled by 2^24: a product that would land just under 2^-126
/// rounds up to it with subnormals kept but flushes on a device that
/// flushes before rounding (x86 FTZ, the M1's GPU); scaled, every step is
/// normal, so both give these bits.
fn mul_low(a: f32, b: f32) -> f32 {
    let p = a * b;
    if p.is_nan() || p.abs() > fb(0x0100_0000) {
        // above 2^-125, or not finite
        return p;
    }
    let up = fb(0x4b80_0000); // 2^24
    let q = if a.abs() < b.abs() {
        (a * up) * b
    } else {
        a * (b * up)
    };
    if q.abs() < fb(0x0c80_0000) {
        // q * 2^-24 is below 2^-126
        return 0.0 * q;
    }
    q * fb(0x3380_0000) // 2^-24, exact
}

/// silu under the flush-to-zero contract (see `ftz`).
pub fn silu(x: f32) -> f32 {
    ftz(silu_n(ftz(x)))
}

/// log(1 + e^x) = max(x, 0) + log1p(e^-|x|).
fn softplus_n(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let m = if x > 0.0 { x } else { 0.0 };
    m + log1p(exp(-x.abs()))
}

/// softplus under the flush-to-zero contract (see `ftz`).
pub fn softplus(x: f32) -> f32 {
    ftz(softplus_n(ftz(x)))
}
