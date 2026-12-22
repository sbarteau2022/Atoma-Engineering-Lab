//! The pinned vectors of the circular CORDIC for the fixed-point step's port
//! (ONE_MIND.md §3.4.5.5, packet T-S1e stage FX-3).
//!
//! Provenance: written in this repository (packet T-S1e, FX-3). No source
//! counterpart.
//!
//! `native/rt/rt_fx_trig.h` ports [`om_fixed::cordic::sin_cos_pi`] into the
//! integer text shared by the C++ twin and Metal. The port must equal this
//! function bit for bit. `native/rt/tests/fx_cordic_vectors.txt` holds
//! `angle sin cos` (raw Q32.31, decimal) for a fixed set of angles; the C++
//! test `test_fx_attn` reads it and checks the port. This test checks that the
//! file is exactly what the Rust function gives today, so the pin cannot drift
//! from the Rust. To rewrite the file after a deliberate change of the Rust:
//! `OM_FIXED_WRITE_CORDIC_VECTORS=1 cargo test -p om-fixed --test fx_cordic_vectors`.

use om_fixed::cordic::sin_cos_pi;
use om_ir::regulator::Q32_31;
use std::path::PathBuf;

fn vectors_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native/rt/tests/fx_cordic_vectors.txt")
}

/// SplitMix64, the same generator the C++ tests use.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// The angle set: the special cases and their neighbours, the eighths of a
/// turn, both ends of the wrap, i64's ends, a uniform sweep of one turn, and
/// random raw angles over several widths (so the wrap is exercised).
fn angles() -> Vec<i64> {
    let one = 1i64 << 31;
    let mut a: Vec<i64> = Vec::new();
    for base in [
        0,
        one / 2,
        -(one / 2),
        one,
        -one,
        one / 4,
        -(one / 4),
        3 * one / 4,
        -(3 * one / 4),
    ] {
        for d in -3i64..=3 {
            a.push(base + d);
        }
    }
    for k in -16i64..=16 {
        a.push(k * one / 8);
    }
    a.extend([
        i64::MIN,
        i64::MIN + 1,
        i64::MAX,
        i64::MAX - 1,
        1i64 << 32,
        -(1i64 << 32),
        (1i64 << 40) + 5,
    ]);
    for k in 0..1024i64 {
        a.push(-one + k * (2 * one / 1024) + 7);
    }
    let mut r = Rng(0x5eed_c0d1c);
    for i in 0..1024 {
        let bits = [33u32, 40, 63][i % 3];
        let raw = r.next();
        let mag = (raw & ((1u64 << bits) - 1)) as i64;
        let sign = r.next() & 1;
        a.push(if sign == 1 { -mag } else { mag });
    }
    a
}

fn render() -> String {
    let mut s = String::from(
        "# om_fixed::cordic::sin_cos_pi pinned vectors (crates/om-fixed/tests/fx_cordic_vectors.rs writes and checks\n\
         # this file). Each line: angle sin cos, raw Q32.31 integers; angle is in units of pi.\n",
    );
    for a in angles() {
        let (sn, cs) = sin_cos_pi(Q32_31(a));
        s.push_str(&format!("{a} {} {}\n", sn.0, cs.0));
    }
    s
}

#[test]
fn the_pinned_cordic_vectors_are_the_rust_functions() {
    let want = render();
    let path = vectors_path();
    if std::env::var("OM_FIXED_WRITE_CORDIC_VECTORS").as_deref() == Ok("1") {
        std::fs::write(&path, &want).expect("om-fixed: cannot write the CORDIC vectors file");
    }
    let got = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "om-fixed: CORDIC vectors file {} unreadable: {e}",
            path.display()
        )
    });
    let n = want.lines().filter(|l| !l.starts_with('#')).count();
    assert_eq!(n, angles().len());
    assert!(
        got == want,
        "om-fixed: {} differs from sin_cos_pi today ({n} vectors); rewrite it only after a deliberate change of the Rust",
        path.display()
    );
}
