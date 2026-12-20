//! Packet T-S1c: the pinned math against its C++ twin (by digest) and
//! against a float64 reference (by error in units in the last place).
//!
//! Provenance: written in Atoma-Engineering-Lab for packet T-S1c. No source
//! counterpart. PROPOSED.

use om_pmath as pm;

/// Every 4099th bit pattern, then the special values: the sweep both twins
/// hash (`native/rt/pmath_digests.txt`).
fn sweep() -> impl Iterator<Item = f32> {
    const SPECIAL: [u32; 12] = [
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x8000_0001,
        0x007f_ffff,
        0x0080_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x7f7f_ffff,
        0xff7f_ffff,
        0x7f80_0000,
        0xff80_0000,
    ];
    (0u64..=(u32::MAX as u64) / 4099)
        .map(|i| f32::from_bits((i * 4099) as u32))
        .chain(SPECIAL.iter().map(|b| f32::from_bits(*b)))
}

/// FNV-1a 64 over the output bits, NaNs folded to one pattern (a NaN's
/// payload is not part of the contract).
fn digest(f: impl Fn(f32) -> f32) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for x in sweep() {
        let y = f(x);
        let b = if y.is_nan() { 0x7fc0_0000 } else { y.to_bits() };
        for byte in b.to_le_bytes() {
            h ^= byte as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

type Fun = (&'static str, fn(f32) -> f32);
const FUNS: [Fun; 8] = [
    ("exp", pm::exp),
    ("log", pm::log),
    ("log1p", pm::log1p),
    ("recip", pm::recip),
    ("rsqrt", pm::rsqrt),
    ("sigmoid", pm::sigmoid),
    ("silu", pm::silu),
    ("softplus", pm::softplus),
];

fn digests_file() -> Vec<(String, u64)> {
    let text = include_str!("../../../native/rt/pmath_digests.txt");
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let mut it = l.split_whitespace();
            let name = it.next().expect("name").to_string();
            let hex = it.next().expect("digest");
            (name, u64::from_str_radix(hex, 16).expect("hex digest"))
        })
        .collect()
}

#[test]
fn the_digests_are_the_ones_the_cpp_twin_asserts() {
    let want = digests_file();
    let got: Vec<(&str, u64)> = FUNS.iter().map(|(n, f)| (*n, digest(*f))).collect();
    for (name, d) in &got {
        eprintln!("{name} {d:016x}");
    }
    let mut seen = 0;
    for (name, d) in &got {
        let w = want.iter().find(|(n, _)| n == name).map(|(_, d)| *d);
        assert_eq!(w, Some(*d), "{name}: digest {d:016x}");
        seen += 1;
    }
    assert_eq!(
        seen,
        want.len(),
        "the file names a function this test does not run"
    );
}

/// Distance in units in the last place of the f32 result.
fn ulps(got: f32, want: f64) -> f64 {
    let w = want as f32;
    if !w.is_finite() || w == 0.0 {
        return 0.0;
    }
    let ulp = f32::from_bits(w.abs().to_bits() + 1) - w.abs();
    ((got as f64) - want).abs() / ulp as f64
}

/// The largest error over the sweep's finite inputs whose reference result is
/// a normal, finite float, against float64 std (a reference, not a twin).
/// The reference reads its input as the contract does: a subnormal as zero.
fn worst(f: fn(f32) -> f32, r: fn(f64) -> f64) -> f64 {
    let mut worst = 0.0f64;
    for x in sweep().filter(|x| x.is_finite()) {
        let want = r(pm::ftz(x) as f64);
        if !want.is_finite()
            || (want as f32).abs() < f32::MIN_POSITIVE
            || (want as f32).is_infinite()
        {
            continue;
        }
        let e = ulps(f(x), want);
        if e > worst {
            worst = e;
        }
    }
    worst
}

/// A row of the error table: name, pinned function, f64 reference, bound in ulps.
type ErrorRow = (&'static str, fn(f32) -> f32, fn(f64) -> f64, f64);

#[test]
fn the_error_is_measured_and_bounded() {
    let sig = |x: f64| 1.0 / (1.0 + (-x).exp());
    let rows: [ErrorRow; 8] = [
        ("exp", pm::exp, f64::exp, 1.0),
        ("log", pm::log, f64::ln, 1.0),
        ("log1p", pm::log1p, f64::ln_1p, 2.0),
        ("recip", pm::recip, |x| 1.0 / x, 0.5),
        ("rsqrt", pm::rsqrt, |x| 1.0 / x.sqrt(), 1.0),
        ("sigmoid", pm::sigmoid, sig, 3.0),
        ("silu", pm::silu, |x| x / (1.0 + (-x).exp()), 4.0),
        (
            "softplus",
            pm::softplus,
            |x| x.max(0.0) + (-x.abs()).exp().ln_1p(),
            2.0,
        ),
    ];
    for (name, f, r, bound) in rows {
        let w = worst(f, r);
        eprintln!("{name}: worst {w:.3} ulp over the sweep");
        assert!(w <= bound, "{name}: {w} ulp exceeds {bound}");
    }
}

#[test]
fn special_values() {
    assert_eq!(pm::exp(0.0), 1.0);
    assert_eq!(pm::exp(f32::NEG_INFINITY), 0.0);
    assert_eq!(pm::exp(f32::INFINITY), f32::INFINITY);
    assert_eq!(pm::log(1.0), 0.0);
    assert_eq!(pm::log(0.0), f32::NEG_INFINITY);
    assert!(pm::log(-1.0).is_nan());
    assert_eq!(pm::recip(2.0), 0.5);
    assert_eq!(pm::rsqrt(4.0), 0.5);
    assert_eq!(pm::sigmoid(0.0), 0.5);
    assert_eq!(pm::sigmoid(-200.0), 0.0);
    assert_eq!(pm::sigmoid(200.0), 1.0);
    assert_eq!(pm::softplus(200.0), 200.0);
    assert_eq!(pm::div(1.0, 3.0), 1.0f32 / 3.0);
}

/// The flush-to-zero contract, on the values a device that flushes would
/// change (evidence/m1/ts1c: the M1's GPU).
#[test]
fn subnormals_are_zeros_of_their_sign() {
    let sub = f32::from_bits(0x0000_0001);
    assert_eq!(pm::ftz(sub).to_bits(), 0);
    assert_eq!(pm::ftz(-sub).to_bits(), 0x8000_0000);
    assert_eq!(pm::ftz(f32::MIN_POSITIVE), f32::MIN_POSITIVE);
    assert_eq!(pm::log1p(sub).to_bits(), 0); // not the subnormal back
    assert_eq!(pm::log(sub), f32::NEG_INFINITY);
    assert_eq!(pm::rsqrt(sub), f32::INFINITY);
    assert_eq!(pm::exp(-100.0), 0.0); // e^-100 is below the normal range
    assert_eq!(pm::recip(f32::MAX), 0.0);
    assert_eq!(pm::sigmoid(-100.0), 0.0);
    assert_eq!(pm::div(1e-30, 1e10), 0.0);
    assert_eq!(pm::div(1e-30, 1e-10), 1e-30f32 / 1e-10);
}
