//! `mind_read_scaled.rs`: the scaled-integer mind read against its claims.
//! Provenance: written in this repository (2026-12-18, audit thread, branch
//! `submit/mind-read-scaled`). Review: `evidence/review/mind-read-scaled.txt`.
//!
//! Each test isolates one claim of `om_torus::mind_read_scaled`:
//! the container is scale invariant; the inner product does not depend on
//! the order of summation while `read_f64`'s does; selection is exact with
//! ties to the lower index; one input gives one pinned output; the distance
//! from `read_f64` on the pinned vectors is what the review file states.
//! The inputs are the committed vectors of `scripts/verify/mind_read_vectors.txt`
//! and hand-written cases; the one generated input is in the ignored timing
//! test and is named there.

use om_torus::mind_read::{self, read_f64};
use om_torus::mind_read_scaled::{
    bytes_read_per_token, bytes_read_per_token_indexed, Read, Refuse, Scaled, Table, MAX_BITS,
    MAX_EXP, MAX_TOP_K, MIN_BITS,
};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::PathBuf;

/// The same pin as `tests/mind_read_vectors.rs`.
const VECTORS_SHA256: &str = "a49045b230f500a77c5a85573b2f9fa1a63c8fa624216f8553211a433f6cba36";

struct Case {
    name: String,
    top_k: usize,
    h: Vec<f64>,
    keys: Vec<Vec<f64>>,
    values: Vec<Vec<f64>>,
    y: Vec<f64>,
}

fn hex_row(s: &str) -> Vec<f64> {
    s.split_whitespace()
        .map(|w| f64::from_bits(u64::from_str_radix(w, 16).expect("hex f64")))
        .collect()
}

fn cases() -> Vec<Case> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../scripts/verify/mind_read_vectors.txt");
    let bytes = fs::read(&path).expect("the pinned vector file");
    assert_eq!(hex::encode(Sha256::digest(&bytes)), VECTORS_SHA256);
    String::from_utf8(bytes)
        .expect("UTF-8")
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|line| {
            let parts: Vec<&str> = line.split(" | ").collect();
            assert_eq!(parts.len(), 6);
            let shape: Vec<usize> = parts[1]
                .split_whitespace()
                .map(|n| n.parse().expect("shape"))
                .collect();
            let (d, a) = (shape[0], shape[1]);
            let rows = |flat: Vec<f64>| -> Vec<Vec<f64>> {
                assert_eq!(flat.len(), a * d);
                flat.chunks(d).map(<[f64]>::to_vec).collect()
            };
            Case {
                name: parts[0][3..].to_string(),
                top_k: shape[2],
                h: hex_row(parts[2]),
                keys: rows(hex_row(parts[3])),
                values: rows(hex_row(parts[4])),
                y: hex_row(parts[5]),
            }
        })
        .collect()
}

/// `2^s` exactly, for `s` in the normal range.
fn pow2(s: i32) -> f64 {
    f64::from_bits(((1023 + i64::from(s)) as u64) << 52)
}

fn times(x: &[f64], s: i32) -> Vec<f64> {
    x.iter().map(|v| v * pow2(s)).collect()
}

fn rows_times(rows: &[Vec<f64>], s: i32) -> Vec<Vec<f64>> {
    rows.iter().map(|r| times(r, s)).collect()
}

// ---- the container ---------------------------------------------------

#[test]
fn a_power_of_two_scale_moves_the_exponent_and_no_mantissa() {
    let x = [0.3, -1.75, 0.001, 12.5, -0.0, 7.0e-5];
    for bits in [MIN_BITS, 3, 8, 12, MAX_BITS] {
        let base = Scaled::quantize(&x, bits).unwrap();
        for s in [-900, -40, -1, 1, 17, 600] {
            let moved = Scaled::quantize(&times(&x, s), bits).unwrap();
            assert_eq!(moved.mantissas(), base.mantissas(), "bits={bits} s={s}");
            assert_eq!(moved.exp(), base.exp() + s, "bits={bits} s={s}");
            assert_eq!(moved, base.scaled_by(s).unwrap());
        }
    }
}

#[test]
fn the_largest_mantissa_sits_in_the_top_binade_at_every_magnitude() {
    for bits in MIN_BITS..=MAX_BITS {
        for scale in [1.0e-300, 1.0e-9, 1.0, 3.0e7, 1.0e300] {
            let q = Scaled::quantize(&[0.9 * scale, -0.2 * scale, 0.5 * scale], bits).unwrap();
            let top = q
                .mantissas()
                .iter()
                .map(|m| i32::from(*m).abs())
                .max()
                .unwrap();
            assert!(
                top >= 1 << (bits - 2),
                "bits={bits} scale={scale} top={top}"
            );
            assert!(top < 1 << (bits - 1), "bits={bits} scale={scale} top={top}");
        }
    }
}

#[test]
fn rounding_is_to_nearest_with_halves_to_even() {
    // bits = 4: the largest element 4.0 takes mantissa 4 at exponent 0, so
    // the others round to integers.
    let q = Scaled::quantize(&[4.0, 0.5, 1.5, 2.5, -0.5, -1.5, 2.4999, 2.5001], 4).unwrap();
    assert_eq!(q.exp(), 0);
    assert_eq!(q.mantissas(), &[4, 0, 2, 2, 0, -2, 2, 3]);
}

#[test]
fn a_rounding_carry_to_the_limit_takes_one_more_binade() {
    // 7.75 at 4 bits would round to mantissa 8 = 2^(bits−1) at exponent 0.
    let q = Scaled::quantize(&[7.75, 1.0], 4).unwrap();
    assert_eq!(q.exp(), 1);
    assert_eq!(q.mantissas(), &[4, 0]);
    // At 16 bits the same carry would wrap an i16 if it were kept.
    let just_below = f64::from_bits(32768.0f64.to_bits() - 1);
    let q = Scaled::quantize(&[just_below], 16).unwrap();
    assert_eq!((q.exp(), q.mantissas()), (1, &[16384i16][..]));
}

#[test]
fn zeros_subnormals_and_refusals() {
    let z = Scaled::quantize(&[0.0, -0.0], 8).unwrap();
    assert_eq!((z.exp(), z.mantissas()), (0, &[0i16, 0][..]));
    let tiny = f64::from_bits(1); // the smallest subnormal, 2^-1074
    let q = Scaled::quantize(&[tiny, 3.0 * tiny], 8).unwrap();
    assert_eq!(q.mantissas(), &[32, 96]);
    assert_eq!(q.exp(), -1074 - 5);

    assert_eq!(Scaled::quantize(&[], 8), Err(Refuse::Empty));
    assert_eq!(Scaled::quantize(&[1.0], MIN_BITS - 1), Err(Refuse::Bits));
    assert_eq!(Scaled::quantize(&[1.0], MAX_BITS + 1), Err(Refuse::Bits));
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(Scaled::quantize(&[1.0, bad], 8), Err(Refuse::Input));
    }
    let one = Scaled::quantize(&[1.0], 8).unwrap();
    assert_eq!(one.scaled_by(MAX_EXP + 100), Err(Refuse::Range));
    assert_eq!(one.scaled_by(i32::MAX), Err(Refuse::Range));
    assert!(one.scaled_by(MAX_EXP - 100).is_ok());
}

// ---- the inner product -----------------------------------------------

#[test]
fn the_scores_do_not_depend_on_the_order_of_summation() {
    for c in cases() {
        let d = c.h.len();
        for bits in [8, MAX_BITS] {
            let table = Table::mint(&c.keys, &c.values, bits).unwrap();
            let h = Scaled::quantize(&c.h, bits).unwrap();
            let natural: Vec<usize> = (0..d).collect();
            let reversed: Vec<usize> = (0..d).rev().collect();
            // Odd indices first, then even: a third order.
            let striped: Vec<usize> = (0..d)
                .filter(|j| j % 2 == 1)
                .chain((0..d).filter(|j| j % 2 == 0))
                .collect();
            let want = table.scores_in_order(&h, &natural).unwrap();
            assert_eq!(
                table.scores_in_order(&h, &reversed).unwrap(),
                want,
                "{}",
                c.name
            );
            assert_eq!(
                table.scores_in_order(&h, &striped).unwrap(),
                want,
                "{}",
                c.name
            );
        }
    }
}

/// One mathematical input, its three coordinates written in two orders.
/// In exact arithmetic atom 0 scores `1/√3` and atom 1 scores `0.5/√3`, so
/// atom 0 is the top one in both.
fn two_orders() -> [(Vec<f64>, Vec<Vec<f64>>); 2] {
    let h = vec![1.0, 1.0, 1.0];
    [
        (
            h.clone(),
            vec![vec![1.0e16, 1.0, -1.0e16], vec![0.0, 0.0, 0.5]],
        ),
        (h, vec![vec![1.0e16, -1.0e16, 1.0], vec![0.0, 0.5, 0.0]]),
    ]
}

#[test]
fn the_f64_reference_picks_another_atom_when_the_coordinates_are_reordered() {
    // Values are constant rows, so a coordinate order cannot move them.
    let values = vec![vec![7.0; 3], vec![9.0; 3]];
    let [first, second] = two_orders();
    let a = read_f64(&first.0, &first.1, &values, 1).unwrap();
    let b = read_f64(&second.0, &second.1, &values, 1).unwrap();
    // 1e16 + 1 rounds to 1e16, so the first order scores atom 0 at 0.
    assert_eq!(a, vec![9.0; 3], "first order: atom 1");
    assert_eq!(b, vec![7.0; 3], "second order: atom 0");
}

#[test]
fn the_scaled_read_gives_one_answer_for_both_coordinate_orders() {
    let values = vec![vec![7.0; 3], vec![9.0; 3]];
    let [first, second] = two_orders();
    let read = |(h, keys): &(Vec<f64>, Vec<Vec<f64>>)| {
        let table = Table::mint(keys, &values, MAX_BITS).unwrap();
        table
            .read(&Scaled::quantize(h, MAX_BITS).unwrap(), 1)
            .unwrap()
    };
    let (a, b) = (read(&first), read(&second));
    assert_eq!(a, b);
    // The 1.0 beside 1e16 is below the last place of that key's 16-bit
    // mantissas: it is dropped once, at mint, in the same way in both
    // orders. So the answer is atom 1 here; it is the stated rounding, not
    // a dependence on order. A wider mantissa keeps it (next test).
    assert_eq!(a.atoms, vec![1]);
    assert_eq!(a.to_f64(), vec![9.0; 3]);
}

#[test]
fn what_a_row_can_hold_is_set_by_its_width_and_not_by_its_magnitude() {
    // The same shape at a ratio 16 bits can hold: 2^12 beside 1.
    let keys = vec![vec![4096.0, 1.0, -4096.0], vec![0.0, 0.0, 0.5]];
    let values = vec![vec![7.0; 3], vec![9.0; 3]];
    for s in [-200, 0, 200] {
        let table = Table::mint(&rows_times(&keys, s), &values, MAX_BITS).unwrap();
        let h = Scaled::quantize(&times(&[1.0, 1.0, 1.0], -s), MAX_BITS).unwrap();
        assert_eq!(table.read(&h, 1).unwrap().atoms, vec![0], "s={s}");
    }
}

// ---- selection --------------------------------------------------------

fn full_sort_top(table: &Table, h: &Scaled, k: usize) -> Vec<usize> {
    let d = table.d();
    let natural: Vec<usize> = (0..d).collect();
    let scores = table.scores_in_order(h, &natural).unwrap();
    // Every pinned case holds its scores under exponents within a few
    // binades, so an i128 lift to the smallest exponent is exact.
    let low = scores.iter().map(|s| s.1).min().unwrap();
    let lifted: Vec<i128> = scores
        .iter()
        .map(|&(v, e)| i128::from(v) << (e - low))
        .collect();
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| lifted[b].cmp(&lifted[a]).then(a.cmp(&b)));
    order.truncate(k);
    order
}

#[test]
fn the_selection_is_the_head_of_a_full_sort_for_every_k() {
    for c in cases() {
        for bits in [6, 10, MAX_BITS] {
            let table = Table::mint(&c.keys, &c.values, bits).unwrap();
            let h = Scaled::quantize(&c.h, bits).unwrap();
            for k in 1..=table.atoms() {
                let got = table.read(&h, k).unwrap().atoms;
                assert_eq!(
                    got,
                    full_sort_top(&table, &h, k),
                    "{} bits={bits} k={k}",
                    c.name
                );
            }
        }
    }
}

/// 300 identical keys, read at several K. At this size the standard
/// library's unstable selection and sort do not fall back to insertion
/// sort (R15 F2b: at 5 atoms they do, which is stable, so a deleted tie
/// rule passed), so only the index rule puts the atoms in index order.
#[test]
fn three_hundred_equal_scores_go_to_the_lower_indices_in_order() {
    let atoms = 300usize;
    let keys = vec![vec![1.0, 2.0]; atoms];
    let values: Vec<Vec<f64>> = (0..atoms).map(|i| vec![i as f64, 1.0]).collect();
    let table = Table::mint(&keys, &values, 12).unwrap();
    let h = Scaled::quantize(&[0.5, 0.25], 12).unwrap();
    for k in [1usize, 7, 50, 150, 299, 300] {
        let r = table.read(&h, k).unwrap();
        assert_eq!(r.atoms, (0..k).collect::<Vec<_>>(), "k={k}");
        assert!(r.weights.iter().all(|w| *w == r.weights[0]), "k={k}");
    }
}

#[test]
fn equal_scores_go_to_the_lower_index() {
    // Five identical keys: every score ties.
    let keys = vec![vec![1.0, 2.0]; 5];
    let values: Vec<Vec<f64>> = (0..5).map(|i| vec![f64::from(i), 1.0]).collect();
    let table = Table::mint(&keys, &values, 12).unwrap();
    let h = Scaled::quantize(&[0.5, 0.25], 12).unwrap();
    for k in 1..=5 {
        let r = table.read(&h, k).unwrap();
        assert_eq!(r.atoms, (0..k).collect::<Vec<_>>());
        // Equal gaps of zero: equal weights.
        assert!(r.weights.iter().all(|w| *w == r.weights[0]));
    }
}

#[test]
fn scores_of_opposite_sign_and_zero_are_ordered_exactly() {
    let keys = vec![
        vec![-1.0],
        vec![0.0],
        vec![1.0e-200],
        vec![-1.0e-200],
        vec![1.0e200],
    ];
    let values = vec![vec![0.0]; 5];
    let table = Table::mint(&keys, &values, 8).unwrap();
    let h = Scaled::quantize(&[1.0], 8).unwrap();
    assert_eq!(table.read(&h, 5).unwrap().atoms, vec![4, 2, 1, 3, 0]);
}

// ---- scale invariance of the read --------------------------------------

#[test]
fn keys_times_two_to_the_s_with_the_query_divided_by_it_is_the_same_read() {
    for c in cases() {
        let table = Table::mint(&c.keys, &c.values, MAX_BITS).unwrap();
        let h = Scaled::quantize(&c.h, MAX_BITS).unwrap();
        let want = table.read(&h, c.top_k).unwrap();
        for s in [-300, -7, 5, 250] {
            // Through the exponent alone.
            let moved = table.keys_scaled_by(s).unwrap();
            let got = moved.read(&h.scaled_by(-s).unwrap(), c.top_k).unwrap();
            assert_eq!(got, want, "{} s={s}", c.name);
            // And through the f64 inputs.
            let minted = Table::mint(&rows_times(&c.keys, s), &c.values, MAX_BITS).unwrap();
            let q = Scaled::quantize(&times(&c.h, -s), MAX_BITS).unwrap();
            assert_eq!(minted.read(&q, c.top_k).unwrap(), want, "{} s={s}", c.name);
        }
    }
}

#[test]
fn values_times_two_to_the_s_move_only_the_output_exponent() {
    for c in cases() {
        let table = Table::mint(&c.keys, &c.values, MAX_BITS).unwrap();
        let h = Scaled::quantize(&c.h, MAX_BITS).unwrap();
        let want = table.read(&h, c.top_k).unwrap();
        for s in [-300, -7, 5, 250] {
            let got = table
                .values_scaled_by(s)
                .unwrap()
                .read(&h, c.top_k)
                .unwrap();
            assert_eq!(got.atoms, want.atoms);
            assert_eq!(got.weights, want.weights);
            assert_eq!(got.num, want.num);
            assert_eq!(got.den, want.den);
            assert_eq!(got.exp, want.exp + s);
            let (a, b) = (got.to_scaled().unwrap(), want.to_scaled().unwrap());
            assert_eq!(a.mantissas(), b.mantissas());
            assert_eq!(a.exp(), b.exp() + s);
        }
    }
}

// ---- one input, one output ----------------------------------------------

fn digest(r: &Read) -> String {
    let mut h = Sha256::new();
    h.update((r.atoms.len() as u64).to_le_bytes());
    for a in &r.atoms {
        h.update((*a as u64).to_le_bytes());
    }
    for w in &r.weights {
        h.update(w.to_le_bytes());
    }
    for n in &r.num {
        h.update(n.to_le_bytes());
    }
    h.update(r.den.to_le_bytes());
    h.update(r.exp.to_le_bytes());
    let s = r.to_scaled().unwrap();
    h.update(s.exp().to_le_bytes());
    for m in s.mantissas() {
        h.update(m.to_le_bytes());
    }
    hex::encode(h.finalize())
}

/// The read of every pinned case at 16 and at 8 bits, as integers. A machine
/// that gives another digest computes another function.
///
/// case-01 at 16 and at 8 bits were re-pinned after R15 F1
/// (evidence/review/mind-read-scaled-R15.txt): their `to_scaled` held the
/// output one binade above `quantize`'s exponent, and `to_scaled` now takes
/// the exponent from the exact ratio as `quantize` does. Their atoms,
/// weights, `num`, `den` and `exp` are unchanged; the other eight digests
/// did not move. Old: 16 bits b130bc8e…, 8 bits e12e160f….
const PINNED: [(&str, u8, &str); 10] = [
    (
        "case-01-tiny-d4-A4-K2",
        16,
        "259b27572d859716f599762e5c9d523a19fc1e62eb1365aea7f05f99b96f3877",
    ),
    (
        "case-01-tiny-d4-A4-K2",
        8,
        "f127c435ecef80e76518c7f7867b2a63f966c4ac141c2f03abf9dc5580a23350",
    ),
    (
        "case-02-full-softmax-d4-A4-K4",
        16,
        "476158555c112504742d8301ef0aae406454849cbe0020f3bc43e2fb2687f98d",
    ),
    (
        "case-02-full-softmax-d4-A4-K4",
        8,
        "ee27a5354f1ca3b913e55f3063b7e3a91ec7eb5b7decb3f3ba6da3bb99167bff",
    ),
    (
        "case-03-single-pick-d2-A3-K1",
        16,
        "89532536126cfd804e285da4c33e2afda52bde8cc492536040e08e1d097f5b40",
    ),
    (
        "case-03-single-pick-d2-A3-K1",
        8,
        "58750bca4f560157de24ccd474ba40e57b7d252cecb33a89ced11cf72f83dc9d",
    ),
    (
        "case-04-equal-scores-tie-breaks-low-index-d2-A3-K2",
        16,
        "bd0e40ca4a6724d39b9250c60852a655be1593dbf705c11b666b679e33c5bb1c",
    ),
    (
        "case-04-equal-scores-tie-breaks-low-index-d2-A3-K2",
        8,
        "7e5a4f182c22f7d0bdd197b35aa822a2f5c14ebf0dd04344b98300c92e90a2b4",
    ),
    (
        "case-05-wider-d8-A8-K3",
        16,
        "872bc6c867bc31105e08fe6b791bc8d464d197d6cbab24faa3a1add5045e5813",
    ),
    (
        "case-05-wider-d8-A8-K3",
        8,
        "595943a70df4ff86c8231eff4452a362de0837bc8b51b265afa1d2e6daf8655a",
    ),
];

#[test]
fn every_pinned_case_reads_to_its_pinned_integers() {
    let cases = cases();
    assert_eq!(cases.len() * 2, PINNED.len());
    let mut got = Vec::new();
    for c in &cases {
        for bits in [16u8, 8] {
            let table = Table::mint(&c.keys, &c.values, bits).unwrap();
            let h = Scaled::quantize(&c.h, bits).unwrap();
            got.push((
                c.name.clone(),
                bits,
                digest(&table.read(&h, c.top_k).unwrap()),
            ));
        }
    }
    let want: Vec<(String, u8, String)> = PINNED
        .iter()
        .map(|(n, b, d)| (n.to_string(), *b, d.to_string()))
        .collect();
    assert_eq!(got, want);
}

// ---- distance from the f64 reference ---------------------------------------

/// `max_j |got[j] − want[j]| / max_j |want[j]|`.
fn distance(got: &[f64], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    worst / scale
}

fn scaled_read(h: &[f64], keys: &[Vec<f64>], values: &[Vec<f64>], k: usize, bits: u8) -> Vec<f64> {
    let table = Table::mint(keys, values, bits).unwrap();
    table
        .read(&Scaled::quantize(h, bits).unwrap(), k)
        .unwrap()
        .to_f64()
}

/// The bound `tests/mind_read_vectors.rs` holds `read_f64` to (§8.4.2).
const REFERENCE_BOUND: f64 = 1e-9;

#[test]
fn the_pinned_outputs_are_met_within_the_reference_bound_at_every_width() {
    // Every scalar of the five pinned cases is a short binary fraction that
    // 8 bits already hold exactly, so quantising costs nothing here and the
    // whole distance is the Q32.31 softmax. That is why the three widths
    // print the same number. These cases do not tell the widths apart; the
    // next test does.
    println!("case | bits | relative distance from the 60-digit output");
    for c in cases() {
        for bits in [16u8, 12, 8] {
            let e = distance(&scaled_read(&c.h, &c.keys, &c.values, c.top_k, bits), &c.y);
            println!("{} | {bits} | {e:.3e}", c.name);
            assert!(e < REFERENCE_BOUND, "{} bits={bits}: {e:.3e}", c.name);
        }
    }
}

#[test]
fn inputs_that_a_width_cannot_hold_exactly_show_what_the_width_costs() {
    // The pinned inputs with every scalar divided by 3 (query and values) or
    // by 7 (keys): no finite binary fraction, so each width rounds. The
    // reference for these inputs is `read_f64` on the same f64 values.
    // The printed numbers are in evidence/review/mind-read-scaled.txt
    // section 4. They are five small cases and say nothing about a
    // teacher's weights.
    println!("case | bits | relative distance from read_f64");
    let mut worst = [0.0f64; 3];
    for c in cases() {
        let third = |r: &[f64]| -> Vec<f64> { r.iter().map(|v| v / 3.0).collect() };
        let h = third(&c.h);
        let keys: Vec<Vec<f64>> = c
            .keys
            .iter()
            .map(|r| r.iter().map(|v| v / 7.0).collect())
            .collect();
        let values: Vec<Vec<f64>> = c.values.iter().map(|r| third(r)).collect();
        let want = read_f64(&h, &keys, &values, c.top_k).unwrap();
        for (slot, bits) in [16u8, 12, 8].into_iter().enumerate() {
            let e = distance(&scaled_read(&h, &keys, &values, c.top_k, bits), &want);
            println!("{} | {bits} | {e:.3e}", c.name);
            worst[slot] = worst[slot].max(e);
        }
    }
    println!(
        "worst | 16: {:.3e} | 12: {:.3e} | 8: {:.3e}",
        worst[0], worst[1], worst[2]
    );
    // Each bound is one part in 2^(bits − 4): the last place of a row with
    // room for the few roundings that meet in one output element. A guard
    // on these inputs, not a derived bound.
    assert!(worst[0] < pow2(-12), "16 bits: {:.3e}", worst[0]);
    assert!(worst[1] < pow2(-8), "12 bits: {:.3e}", worst[1]);
    assert!(worst[2] < pow2(-4), "8 bits: {:.3e}", worst[2]);
    assert!(worst[0] < worst[1] && worst[1] < worst[2]);
}

#[test]
fn the_scaled_output_vector_is_the_exact_ratio_rounded_once() {
    for c in cases() {
        for bits in [8u8, MAX_BITS] {
            let table = Table::mint(&c.keys, &c.values, bits).unwrap();
            let h = Scaled::quantize(&c.h, bits).unwrap();
            let r = table.read(&h, c.top_k).unwrap();
            let s = r.to_scaled().unwrap();
            let limit = 1i32 << (bits - 1);
            assert!(s.mantissas().iter().all(|m| i32::from(*m).abs() < limit));
            // And the top binade, which the half-unit check below does not
            // see (R15 F1).
            assert_quantized_exactly(&r, &s, bits, &c.name);
            // |num/den · 2^exp − m · 2^exp_s| <= half a unit of exp_s, checked
            // in integers: |num · 2^(exp − exp_s) − m · den| · 2 <= den.
            let lift = r.exp - s.exp();
            for (n, m) in r.num.iter().zip(s.mantissas()) {
                let scaled_num = if lift >= 0 { n << lift } else { n >> -lift };
                if lift < 0 {
                    assert_eq!(scaled_num << -lift, *n, "a lossless shift is assumed");
                }
                let gap = (scaled_num - i128::from(*m) * r.den).abs();
                assert!(gap * 2 <= r.den, "{} bits={bits}", c.name);
            }
        }
    }
}

// ---- refusals -------------------------------------------------------------

#[test]
fn the_table_and_the_read_refuse_by_cause() {
    let keys = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
    let values = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    assert_eq!(Table::mint(&[], &[], 8), Err(Refuse::Empty));
    assert_eq!(Table::mint(&[vec![]], &[vec![]], 8), Err(Refuse::Empty));
    assert_eq!(
        Table::mint(&keys, &values[..1], 8),
        Err(Refuse::DimMismatch)
    );
    assert_eq!(
        Table::mint(&[vec![1.0, 2.0], vec![3.0]], &values, 8),
        Err(Refuse::DimMismatch)
    );
    assert_eq!(
        Table::mint(&keys, &[vec![1.0, 0.0], vec![0.0]], 8),
        Err(Refuse::DimMismatch)
    );
    assert_eq!(Table::mint(&keys, &values, 1), Err(Refuse::Bits));
    assert_eq!(Table::mint(&keys, &values, 17), Err(Refuse::Bits));
    assert_eq!(
        Table::mint(&keys, &[vec![1.0, f64::NAN], vec![0.0, 1.0]], 8),
        Err(Refuse::Input)
    );

    let table = Table::mint(&keys, &values, 8).unwrap();
    let h = Scaled::quantize(&[1.0, 1.0], 8).unwrap();
    assert_eq!(table.read(&h, 0), Err(Refuse::TopK));
    assert_eq!(table.read(&h, 3), Err(Refuse::TopK));
    assert_eq!(
        table.read(&Scaled::quantize(&[1.0], 8).unwrap(), 1),
        Err(Refuse::DimMismatch)
    );
    assert_eq!(
        table.read(&Scaled::quantize(&[1.0, 1.0], 9).unwrap(), 1),
        Err(Refuse::Bits)
    );
    assert_eq!(table.scores_in_order(&h, &[0]), Err(Refuse::DimMismatch));
    // An order must be a permutation of 0..d (R15 F6): a repeated index
    // would sum another set of products, and an index out of range is
    // refused rather than a panic.
    assert_eq!(table.scores_in_order(&h, &[1, 1]), Err(Refuse::Order));
    assert_eq!(table.scores_in_order(&h, &[0, 0]), Err(Refuse::Order));
    assert_eq!(table.scores_in_order(&h, &[0, 2]), Err(Refuse::Order));
    assert!(table.scores_in_order(&h, &[1, 0]).is_ok());
}

#[test]
fn a_top_k_above_the_stated_limit_is_refused() {
    let atoms = MAX_TOP_K + 1;
    let keys = vec![vec![1.0]; atoms];
    let table = Table::mint(&keys, &keys, 8).unwrap();
    let h = Scaled::quantize(&[1.0], 8).unwrap();
    assert_eq!(table.read(&h, atoms), Err(Refuse::TopK));
    assert_eq!(table.read(&h, MAX_TOP_K).unwrap().atoms.len(), MAX_TOP_K);
}

#[test]
fn a_gap_too_wide_for_the_softmax_has_weight_zero_and_the_best_atom_never_does() {
    // Scores 1e6/√1 apart: far beyond the 48-unit cap.
    let keys = vec![vec![1.0e6], vec![0.0], vec![-1.0e6]];
    let values = vec![vec![3.0], vec![5.0], vec![11.0]];
    let table = Table::mint(&keys, &values, MAX_BITS).unwrap();
    let h = Scaled::quantize(&[1.0], MAX_BITS).unwrap();
    let r = table.read(&h, 3).unwrap();
    assert_eq!(r.atoms, vec![0, 1, 2]);
    assert!(r.weights[0] > 0);
    assert_eq!(&r.weights[1..], &[0, 0]);
    assert_eq!(r.to_f64(), vec![3.0]);
}

// ---- bytes ------------------------------------------------------------------

#[test]
fn the_bytes_a_read_touches_at_each_width() {
    // d and the atom count of this table are arguments; nothing here is a
    // model's constant.
    for (d, atoms, k) in [(1024usize, 4096usize, 32usize), (8, 8, 3)] {
        let f64_scan = mind_read::bytes_read_per_token_full_search(d, atoms, k);
        let wide = bytes_read_per_token(d, atoms, k, 16);
        let narrow = bytes_read_per_token(d, atoms, k, 8);
        assert_eq!(wide, (atoms + k) * (2 * d + 4) + 16 * k);
        assert_eq!(narrow, (atoms + k) * (d + 4) + 16 * k);
        assert_eq!(
            bytes_read_per_token_indexed(d, k, 16),
            2 * k * (2 * d + 4) + 16 * k
        );
        // A row carries a 4-byte exponent, so the ratio to f64 approaches
        // 4 and 8 only as d grows; it is asserted at the wide shape.
        if d >= 1024 {
            assert!(wide * 399 < f64_scan * 100 && wide * 4 > f64_scan);
            assert!(narrow * 796 < f64_scan * 100 && narrow * 8 > f64_scan);
        }
        // What `read_f64` moves is more than its own count says: it tests
        // h, every key and every value for finiteness on every call, then
        // reads h and every key again to score, then the top K values. So
        // its traffic is about three times its count at the wide shape
        // (R15 F5); the count itself is of distinct bytes.
        let f64_validation = (2 * atoms + 1) * d * 8;
        let f64_traffic = (3 * atoms + 2 + k) * d * 8 + 16 * k;
        assert!(f64_validation > f64_scan);
        assert_eq!(
            f64_traffic,
            f64_validation + (atoms + 1 + k) * d * 8 + 16 * k
        );
        if d >= 1024 {
            assert!(f64_traffic * 100 > f64_scan * 298 && f64_traffic < f64_scan * 3);
        }
    }
}

// ---- time, on the machine that runs it ---------------------------------------

/// SplitMix64, to fill a table for timing. The values carry no meaning: the
/// time of these loops does not depend on them. Not a result about a model.
fn fill(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // In (−1, 1) with 53 bits.
    ((z >> 11) as f64) * pow2(-52) - 1.0
}

/// `cargo test --release -p om-torus --test mind_read_scaled -- --ignored --nocapture`
#[test]
#[ignore = "a timing on the machine that runs it; prints and asserts nothing"]
fn time_of_one_read_on_this_machine() {
    use std::time::Instant;
    println!("d | atoms | K | read_f64 ms | scaled16 ms | scaled8 ms | mint16 ms");
    for (d, atoms, k) in [(1024usize, 4096usize, 32usize), (1024, 16384, 32)] {
        let mut seed = 0x6d69_6e64u64;
        let mut rows = |n: usize| -> Vec<Vec<f64>> {
            (0..n)
                .map(|_| (0..d).map(|_| fill(&mut seed)).collect())
                .collect()
        };
        let (keys, values, h) = (rows(atoms), rows(atoms), rows(1).remove(0));
        let median = |f: &mut dyn FnMut()| -> f64 {
            let mut t: Vec<f64> = (0..9)
                .map(|_| {
                    let at = Instant::now();
                    f();
                    at.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            t.sort_by(|a, b| a.partial_cmp(b).unwrap());
            t[4]
        };
        let f = median(&mut || {
            std::hint::black_box(read_f64(&h, &keys, &values, k).unwrap());
        });
        let at = Instant::now();
        let t16 = Table::mint(&keys, &values, 16).unwrap();
        let mint = at.elapsed().as_secs_f64() * 1e3;
        let t8 = Table::mint(&keys, &values, 8).unwrap();
        let (h16, h8) = (
            Scaled::quantize(&h, 16).unwrap(),
            Scaled::quantize(&h, 8).unwrap(),
        );
        let s16 = median(&mut || {
            std::hint::black_box(t16.read(&h16, k).unwrap());
        });
        let s8 = median(&mut || {
            std::hint::black_box(t8.read(&h8, k).unwrap());
        });
        println!("{d} | {atoms} | {k} | {f:.3} | {s16:.3} | {s8:.3} | {mint:.1}");
    }
}

// ---- the softmax and the output rounding, on hand cases ---------------------

#[test]
fn a_gap_of_whole_units_weighs_as_the_exponential_says() {
    // d = 1 and h = 1, so the gap in units is the key difference itself.
    for gap in [0.25f64, 1.0, 3.0, 10.0, 20.0] {
        let keys = vec![vec![gap], vec![0.0]];
        let values = vec![vec![1.0], vec![0.0]];
        let table = Table::mint(&keys, &values, MAX_BITS).unwrap();
        let r = table
            .read(&Scaled::quantize(&[1.0], MAX_BITS).unwrap(), 2)
            .unwrap();
        assert_eq!(r.atoms, vec![0, 1]);
        let ratio = r.weights[1] as f64 / r.weights[0] as f64;
        // The test's own exp is the reference here; a Q32.31 weight is
        // good to a few units of 2^-31.
        assert!(
            (ratio - (-gap).exp()).abs() < 4.0 * pow2(-31),
            "gap={gap}: {ratio}"
        );
        assert!(
            r.weights[1] > 0,
            "gap={gap}: e^-{gap} is above the last place"
        );
    }
}

#[test]
fn an_output_that_rounds_up_to_the_limit_takes_one_more_binade() {
    // Two equal weights over 28 and 3.5: the mean 15.75 is 7.875 · 2^1, and
    // 7.875 rounds to 8 = 2^(bits − 1) at 4 bits. It is held as 4 · 2^2.
    let keys = vec![vec![1.0]; 2];
    let values = vec![vec![28.0], vec![3.5]];
    let table = Table::mint(&keys, &values, 4).unwrap();
    let r = table
        .read(&Scaled::quantize(&[1.0], 4).unwrap(), 2)
        .unwrap();
    assert_eq!(r.to_f64(), vec![15.75]);
    let s = r.to_scaled().unwrap();
    assert_eq!((s.mantissas(), s.exp()), (&[4i16][..], 2));
}

// ---- the output vector: normalised, signed, rounded once (R15 F1, F2c) -----

/// Checks that `s` is `quantize` of the exact ratio `num / den · 2^exp`:
/// the largest mantissa magnitude in `[2^(bits−2), 2^(bits−1))`, the same
/// sign as its numerator, and every mantissa within half a unit of the
/// exact ratio, a tie going to the even one. All in integers.
fn assert_quantized_exactly(r: &Read, s: &Scaled, bits: u8, label: &str) {
    assert_eq!(s.bits(), bits, "{label}");
    assert_eq!(s.mantissas().len(), r.num.len(), "{label}");
    let top = s
        .mantissas()
        .iter()
        .map(|m| i32::from(*m).abs())
        .max()
        .unwrap();
    if r.num.iter().all(|n| *n == 0) {
        assert_eq!((top, s.exp()), (0, 0), "{label}");
        return;
    }
    assert!(
        top >= 1 << (bits - 2),
        "{label}: top {top} below the binade"
    );
    assert!(top < 1 << (bits - 1), "{label}: top {top} at the limit");
    // y = num/den · 2^exp and m · 2^exp_s: in units of 2^exp_s the exact
    // value is num · 2^lift / den. Compare 2·|num·2^lift − m·den| with den,
    // with the power of two moved to the side where it is a left shift.
    let lift = r.exp - s.exp();
    for (j, (n, m)) in r.num.iter().zip(s.mantissas()).enumerate() {
        let m = i128::from(*m);
        assert!(
            m == 0 || n.signum() == m.signum(),
            "{label} j={j}: sign of {n} against {m}"
        );
        let (lhs, den) = if lift >= 0 {
            ((n << lift) - m * r.den, r.den)
        } else {
            (n - ((m * r.den) << -lift), r.den << -lift)
        };
        let twice = lhs.abs() * 2;
        assert!(
            twice < den || (twice == den && m % 2 == 0),
            "{label} j={j}: {m} is not the nearest to the exact ratio"
        );
    }
}

/// A query, its keys and its values.
type Inputs = (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>);

/// `((i · a + j · b + c) mod p) / p − 1/2`: a fixed rule, with `p` prime so
/// that no value is a finite binary fraction and every width rounds. IEEE
/// division and subtraction are correctly rounded, so the inputs are the
/// same bits on every machine. They carry no meaning and are not a model.
fn rule(i: usize, j: usize, (a, b, c, p): (usize, usize, usize, usize)) -> f64 {
    ((i * a + j * b + c) % p) as f64 / p as f64 - 0.5
}

/// A table of `atoms` rows of width `d` and one query, from [`rule`].
fn ruled(d: usize, atoms: usize) -> Inputs {
    let h = (0..d).map(|j| rule(0, j, (0, 37, 11, 101))).collect();
    let keys = (0..atoms)
        .map(|i| (0..d).map(|j| rule(i, j, (13, 29, 5, 97))).collect())
        .collect();
    let values = (0..atoms)
        .map(|i| (0..d).map(|j| rule(i, j, (17, 31, 3, 89))).collect())
        .collect();
    (h, keys, values)
}

/// The pinned cases with query and values divided by 3 and keys by 7, as
/// in `inputs_that_a_width_cannot_hold_exactly_show_what_the_width_costs`.
fn non_representable(c: &Case) -> Inputs {
    let div = |r: &[f64], by: f64| -> Vec<f64> { r.iter().map(|v| v / by).collect() };
    (
        div(&c.h, 3.0),
        c.keys.iter().map(|r| div(r, 7.0)).collect(),
        c.values.iter().map(|r| div(r, 3.0)).collect(),
    )
}

/// R15's own probe for F1, with negative outputs (F2c).
fn r15_probe() -> Inputs {
    (
        vec![1.0, 0.0],
        vec![vec![1.0, 0.0], vec![0.9, 0.0], vec![0.3, 0.0]],
        vec![vec![-5.0, 3.0], vec![-1.0, 7.0], vec![2.0, -9.0]],
    )
}

#[test]
fn the_output_vector_is_normalised_like_quantize_and_keeps_its_sign() {
    let (h, keys, values) = r15_probe();
    let read = |bits: u8, k: usize| {
        Table::mint(&keys, &values, bits)
            .unwrap()
            .read(&Scaled::quantize(&h, bits).unwrap(), k)
            .unwrap()
    };
    // R15's example: before the fix this was [-6289, 10095] · 2^-11, one
    // binade below the top one.
    let s = read(16, 2).to_scaled().unwrap();
    assert_eq!((s.mantissas(), s.exp()), (&[-12578i16, 20190][..], -12));
    // At 4 bits R15 saw [-2, 2] · 2 against quantize's [-3, 5].
    let s = read(4, 2).to_scaled().unwrap();
    assert_eq!((s.mantissas(), s.exp()), (&[-3i16, 5][..], 0));
    for bits in [4u8, 8, 12, 16] {
        for k in 1..=3 {
            let r = read(bits, k);
            let s = r.to_scaled().unwrap();
            assert_quantized_exactly(&r, &s, bits, &format!("probe bits={bits} k={k}"));
            assert!(s.mantissas()[0] < 0, "bits={bits} k={k}: the sign is kept");
        }
    }
}

/// Every read below, at every width from 2 to 16 bits and every K: the
/// output is `quantize` of the exact ratio (checked in integers), and it
/// equals `quantize(&to_f64())`. In general the two can differ: `to_f64`
/// rounds `num`, `den` and their quotient to 53 bits, and a ratio within
/// about 2^-50 of a half unit at the table's width can be moved across it.
/// None of these inputs has such a ratio; a case that did would fail here
/// by name, and the first check says which of the two is the exact one.
#[test]
fn to_scaled_is_quantize_of_the_exact_ratio_on_many_reads() {
    let mut inputs: Vec<(String, Inputs)> = vec![("r15-probe".to_string(), r15_probe())];
    for c in cases() {
        inputs.push((
            c.name.clone(),
            (c.h.clone(), c.keys.clone(), c.values.clone()),
        ));
        inputs.push((format!("{}/3,/7", c.name), non_representable(&c)));
    }
    inputs.push(("rule-d16-A24".to_string(), ruled(16, 24)));
    let mut checked = 0usize;
    for (name, (h, keys, values)) in &inputs {
        for bits in MIN_BITS..=MAX_BITS {
            let table = Table::mint(keys, values, bits).unwrap();
            let q = Scaled::quantize(h, bits).unwrap();
            for k in 1..=table.atoms() {
                let r = table.read(&q, k).unwrap();
                let s = r.to_scaled().unwrap();
                let label = format!("{name} bits={bits} k={k}");
                assert_quantized_exactly(&r, &s, bits, &label);
                assert_eq!(s, Scaled::quantize(&r.to_f64(), bits).unwrap(), "{label}");
                checked += 1;
            }
        }
    }
    println!("reads checked: {checked}");
    assert!(checked > 1000, "{checked}");
}

/// `read()`'s own sum, pinned on inputs no width holds exactly (R15 F2a).
/// The pinned cases are short binary fractions, so their mantissa products
/// are exact even in f32 and their digests cannot see a float in `read()`'s
/// sum. Here the 16-bit products are near 2^30, beyond f32's 24 bits, and
/// `d = 64`, so a float accumulation changes the scores, the weights and the
/// digest. The 8-bit pins hold the narrow width. A machine that gives
/// another digest computes another function (M-1 owes these on the M1 too).
const PINNED_ROUNDED: [(&str, u8, &str); 6] = [
    (
        "rule-d64-A128-K8",
        16,
        "cb1e9e243d18c129d4a8ae849e78fee0c204cbef0052642ba53be4b6272d5bcc",
    ),
    (
        "rule-d64-A128-K8",
        8,
        "c50c5aade09aba850eed9130be757f4d6cde6e862a33357440a40a1787acd094",
    ),
    (
        "case-05/3,/7",
        16,
        "dc4f13823af18a32720944f31f5d8d9d8611f1051c3bbf030fe648d31e75ff59",
    ),
    (
        "case-05/3,/7",
        8,
        "1e4084e8789480143e81129b0027aaed12acfda523a87f7944b40a24611bec9b",
    ),
    (
        "case-02/3,/7",
        16,
        "d572a0590500dff6e76b279564160cbb460e506d81b60ddbf9c3d53b97e6f878",
    ),
    (
        "case-02/3,/7",
        12,
        "8c2ce062cf30a998b67ecf996d1b6be8dca5ebb0fa1cb70e22f2b4501e16c02f",
    ),
];

#[test]
fn reads_of_inputs_no_width_holds_exactly_give_their_pinned_integers() {
    let cases = cases();
    let named = |prefix: &str| -> (Inputs, usize) {
        let c = cases
            .iter()
            .find(|c| c.name.starts_with(prefix))
            .expect("a pinned case");
        (non_representable(c), c.top_k)
    };
    let mut got = Vec::new();
    for (name, bits, _) in PINNED_ROUNDED {
        let ((h, keys, values), k) = match name {
            "rule-d64-A128-K8" => (ruled(64, 128), 8),
            other => named(other.trim_end_matches("/3,/7")),
        };
        let table = Table::mint(&keys, &values, bits).unwrap();
        let r = table.read(&Scaled::quantize(&h, bits).unwrap(), k).unwrap();
        got.push((name.to_string(), bits, digest(&r)));
    }
    let want: Vec<(String, u8, String)> = PINNED_ROUNDED
        .iter()
        .map(|(n, b, d)| (n.to_string(), *b, d.to_string()))
        .collect();
    assert_eq!(got, want);
}
