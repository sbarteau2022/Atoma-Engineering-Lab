//! A digest of every public function over 1,000,000 fixed arguments, the same
//! on every machine (`scripts/verify/crate_bits.sh om-fixed`). A digest that
//! changes is a changed output bit: say which and why, then replace it.
//!
//! Provenance: written in this repository for the crate audit (ONE_MIND 3.3.2).

use om_fixed::cordic::{
    atan2, atan2_pi, cos, cosh_sinh, div, exp_neg, from_f64, ln, mul, saturating_add, sin,
    sin_cos_pi, wrap_pi,
};
use om_ir::q32::Q32_31;

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A word of any width, and one in four within 32 of zero in value, where
    /// the hyperbolic functions have their range.
    fn word(&mut self) -> Q32_31 {
        let how = self.next();
        let raw = self.next() as i64;
        Q32_31(if how.is_multiple_of(4) {
            raw % (32 << 31)
        } else {
            raw >> ((how >> 8) % 64)
        })
    }
}

/// FNV-1a 64 over words, least byte first.
#[derive(Clone, Copy)]
struct Digest(u64);

impl Digest {
    fn put(&mut self, word: i64) {
        for byte in word.to_le_bytes() {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

const NAMES: [&str; 13] = [
    "from_f64",
    "saturating_add",
    "div",
    "mul",
    "cosh_sinh",
    "ln",
    "exp_neg",
    "wrap_pi",
    "sin_cos_pi",
    "atan2_pi",
    "sin",
    "cos",
    "atan2",
];

const WANT: [u64; 13] = [
    0x43f5_b38a_0532_362e,
    0xc2b8_a962_fb4a_3db7,
    0xcdde_7c90_df53_6d94,
    0xce37_9277_ccba_b26b,
    0xd150_5488_4414_383f,
    0x0f36_90a1_ce0b_77f1,
    0x37ec_fa31_70f9_f3af,
    0x9271_b03c_5fb3_b1a0,
    0x1345_3957_af90_67b2,
    0x7205_cc11_8dcc_8abb,
    0x468d_76a1_31ed_2239,
    0x3ae9_561a_ddcf_6073,
    0xc581_ab99_cd55_57dd,
];

#[test]
fn every_public_function_gives_these_bits() {
    let ends = [
        0,
        1,
        -1,
        i64::MAX,
        i64::MIN,
        i64::MIN + 1,
        1 << 31,
        -(1 << 31),
    ];
    let mut rng = Rng(0x006f_6d2d_6669_7865);
    let mut d = [Digest(0xcbf2_9ce4_8422_2325); 13];
    for i in 0..1_000_000usize {
        let (a, b) = match ends.get(i) {
            Some(&raw) => (Q32_31(raw), rng.word()),
            None => (rng.word(), rng.word()),
        };
        d[0].put(from_f64(f64::from_bits(rng.next())).0);
        d[0].put(from_f64(a.0 as f64 / 1e9).0);
        d[1].put(saturating_add(a, b).0);
        d[2].put(div(a, b).0);
        d[3].put(mul(a, b).0);
        let (ch, sh) = cosh_sinh(a);
        d[4].put(ch.0);
        d[4].put(sh.0);
        match ln(a) {
            Ok(v) => d[5].put(v.0),
            Err(_) => d[5].put(i64::MIN),
        }
        d[6].put(exp_neg(a).0);
        d[7].put(wrap_pi(a).0);
        let (s, c) = sin_cos_pi(a);
        d[8].put(s.0);
        d[8].put(c.0);
        d[9].put(atan2_pi(a, b).0);
        d[10].put(sin(a).0);
        d[11].put(cos(a).0);
        d[12].put(atan2(a, b).0);
    }
    let got: Vec<String> = NAMES
        .iter()
        .zip(d)
        .map(|(name, d)| format!("{name} {:#018x}", d.0))
        .collect();
    let want: Vec<String> = NAMES
        .iter()
        .zip(WANT)
        .map(|(name, d)| format!("{name} {d:#018x}"))
        .collect();
    assert_eq!(got, want);
}
