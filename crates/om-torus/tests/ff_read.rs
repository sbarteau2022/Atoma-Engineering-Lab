//! Tests of the gated feed-forward reference, its top-k reads and the byte
//! meter (ONE_MIND.md §3.7.10 part 2; packet TC-0).
//!
//! Provenance: written in this repository (2026-12-23, packet TC-0; card
//! evidence/review/tc-r22.txt); no source counterpart.
//!
//! Every input is written out or computed from indices by a stated integer
//! formula. No random numbers. Nothing here is a claim about a model: the
//! shapes 1,024 and 3,584 appear only as the pins of the cost arithmetic.

use om_torus::ff_read::{
    block_bytes, break_even_width, read_gated, read_keyed, Gated, Keyed, Refuse, RowCost, Select,
    Touched,
};
use om_torus::mind_read;

/// `n` rows of length `d`, element `(j, i)` by the formula given.
fn rows(n: usize, d: usize, f: impl Fn(i64, i64) -> f64) -> Vec<Vec<f64>> {
    (0..n as i64)
        .map(|j| (0..d as i64).map(|i| f(j, i)).collect())
        .collect()
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// The block by its definition, element first: for each output element, the
/// sum over units of `silu(gate_j . h) (up_j . h) value[j][e]`.
fn slow_gated(h: &[f64], gate: &[Vec<f64>], up: &[Vec<f64>], value: &[Vec<f64>]) -> Vec<f64> {
    let inner = |row: &[f64]| row.iter().zip(h).fold(0.0, |s, (a, b)| s + a * b);
    (0..h.len())
        .map(|e| {
            (0..gate.len()).fold(0.0, |s, j| {
                s + silu(inner(&gate[j])) * inner(&up[j]) * value[j][e]
            })
        })
        .collect()
}

/// Three written cases: mixed signs, negative gates with negative up products,
/// and a wider table.
type Case = (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>);

fn cases() -> Vec<Case> {
    vec![
        (
            vec![0.5, -1.0, 0.25],
            rows(4, 3, |j, i| ((j * 3 + i * 5) % 7 - 3) as f64 / 4.0),
            rows(4, 3, |j, i| ((j * 5 + i * 2) % 9 - 4) as f64 / 3.0),
            rows(4, 3, |j, i| ((j + i * 4) % 5 - 2) as f64 / 2.0),
        ),
        (
            vec![1.0, 2.0],
            rows(3, 2, |j, i| -((j + i + 1) as f64) / 2.0),
            rows(3, 2, |j, i| -((j * 2 + i + 1) as f64) / 3.0),
            rows(3, 2, |j, i| (j - i) as f64 + 0.5),
        ),
        (
            vec![0.125, -0.75, 1.5, -2.0, 0.0],
            rows(9, 5, |j, i| ((j * 7 + i * 3) % 11 - 5) as f64 / 8.0),
            rows(9, 5, |j, i| ((j * 2 + i * 9) % 13 - 6) as f64 / 5.0),
            rows(9, 5, |j, i| ((j * i + j + 1) % 6 - 3) as f64),
        ),
    ]
}

#[test]
fn the_block_equals_its_slow_definition() {
    for (h, gate, up, value) in cases() {
        let ff = Gated {
            gate: &gate,
            up: &up,
            value: &value,
        };
        let (y, touched) = read_gated(&h, &ff, Select::All).unwrap();
        let slow = slow_gated(&h, &gate, &up, &value);
        for (a, b) in y.iter().zip(&slow) {
            assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} {b}");
        }
        assert!(y.iter().any(|x| *x != 0.0));
        let n = gate.len() as u64;
        assert_eq!(
            touched,
            Touched {
                key_rows: 2 * n,
                value_rows: n,
                scalars: 0
            }
        );
    }
    // The second case has every gate product and every up product negative.
    let (h, gate, up, _) = &cases()[1];
    let inner = |row: &[f64]| row.iter().zip(h).fold(0.0, |s, (a, b)| s + a * b);
    assert!(gate.iter().all(|r| inner(r) < 0.0) && up.iter().all(|r| inner(r) < 0.0));
}

#[test]
fn keeping_every_unit_is_the_block_bit_for_bit() {
    for (h, gate, up, value) in cases() {
        let ff = Gated {
            gate: &gate,
            up: &up,
            value: &value,
        };
        let n = gate.len();
        let all = read_gated(&h, &ff, Select::All).unwrap().0;
        for select in [Select::GateTopK(n), Select::CoefTopK(n)] {
            let y = read_gated(&h, &ff, select).unwrap().0;
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&y), bits(&all), "{select:?}");
        }
        // Where no coefficient is zero (the second case: every product is
        // negative), one unit fewer is a different sum.
        if n == 3 {
            let fewer = read_gated(&h, &ff, Select::CoefTopK(n - 1)).unwrap().0;
            assert_ne!(fewer, all);
        }
    }
    // The keyed read at full width is the written ReLU definition.
    let h = [0.5, -1.0, 0.25];
    let key = rows(5, 3, |j, i| ((j * 3 + i * 5) % 7 - 3) as f64 / 4.0);
    let value = rows(5, 3, |j, i| ((j + i * 4) % 5 - 2) as f64 / 2.0);
    let key_bias = [0.25, -0.5, 0.0, 1.0, -2.0];
    let out_bias = [0.125, -0.25, 3.0];
    let ff = Keyed {
        key: &key,
        key_bias: &key_bias,
        value: &value,
        out_bias: &out_bias,
    };
    let (y, _) = read_keyed(&h, &ff, 5).unwrap();
    let mut want = out_bias.to_vec();
    for i in 0..5 {
        let p = key[i].iter().zip(&h).fold(0.0, |s, (a, b)| s + a * b) + key_bias[i];
        for (e, w) in want.iter_mut().enumerate() {
            *w += p.max(0.0) * value[i][e];
        }
    }
    for (a, b) in y.iter().zip(&want) {
        assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} {b}");
    }
}

/// One unit per row at `d = 1`, so the output names the unit that was kept:
/// `y = a_j * value_j`.
fn single(gates: &[f64], ups: &[f64], values: &[f64], select: Select) -> (f64, Touched) {
    let col = |v: &[f64]| v.iter().map(|x| vec![*x]).collect::<Vec<_>>();
    let (gate, up, value) = (col(gates), col(ups), col(values));
    let ff = Gated {
        gate: &gate,
        up: &up,
        value: &value,
    };
    let (y, t) = read_gated(&[1.0], &ff, select).unwrap();
    (y[0], t)
}

#[test]
fn selection_is_by_magnitude_and_the_two_scores_differ() {
    // Unit 0: a strong gate and a small up product. Unit 1: a weak gate and a
    // large negative up product. The largest coefficient by magnitude is
    // unit 1's, and it is negative; the largest gate is unit 0's.
    let (gates, ups, values) = ([2.0, 0.5], [0.1, -5.0], [1.0, 100.0]);
    let (a0, a1) = (silu(2.0) * 0.1, silu(0.5) * -5.0);
    assert!(a1 < 0.0 && a1.abs() > a0.abs());
    let by_coefficient = single(&gates, &ups, &values, Select::CoefTopK(1)).0;
    let by_gate = single(&gates, &ups, &values, Select::GateTopK(1)).0;
    assert_eq!(
        by_coefficient,
        a1 * 100.0,
        "the negative coefficient is kept"
    );
    assert_eq!(by_gate, a0, "the larger gate is kept");
    // A gate whose activation is negative and larger in magnitude than a
    // positive one is kept by the gate selection.
    let (gates, ups, values) = ([-1.278, 0.3], [1.0, 1.0], [1.0, 100.0]);
    assert!(silu(-1.278) < 0.0 && silu(-1.278).abs() > silu(0.3).abs());
    let by_gate = single(&gates, &ups, &values, Select::GateTopK(1)).0;
    assert_eq!(by_gate, silu(-1.278));
}

#[test]
fn equal_scores_keep_the_lower_index() {
    // Three units with the same gate and up rows: every score ties.
    let (gates, ups, values) = ([0.7, 0.7, 0.7], [1.5, 1.5, 1.5], [1.0, 10.0, 100.0]);
    let a = silu(0.7) * 1.5;
    for select in [Select::GateTopK(1), Select::CoefTopK(1)] {
        assert_eq!(single(&gates, &ups, &values, select).0, a, "{select:?}");
    }
    for select in [Select::GateTopK(2), Select::CoefTopK(2)] {
        let y = single(&gates, &ups, &values, select).0;
        assert_eq!(y, a * 1.0 + a * 10.0, "{select:?}");
    }
    // Equal and opposite coefficients tie in magnitude: the lower index.
    let y = single(
        &[1.0, 1.0],
        &[2.0, -2.0],
        &[1.0, 100.0],
        Select::CoefTopK(1),
    )
    .0;
    assert_eq!(y, silu(1.0) * 2.0);
    // The keyed read: two equal scores, the lower index is kept.
    let key = vec![vec![1.0], vec![1.0], vec![0.5]];
    let value = vec![vec![1.0], vec![10.0], vec![100.0]];
    let ff = Keyed {
        key: &key,
        key_bias: &[0.0, 0.0, 0.0],
        value: &value,
        out_bias: &[0.0],
    };
    assert_eq!(read_keyed(&[2.0], &ff, 1).unwrap().0, [2.0]);
    assert_eq!(read_keyed(&[2.0], &ff, 2).unwrap().0, [22.0]);
}

#[test]
fn the_meter_counts_the_rows_each_read_touched() {
    let (h, gate, up, value) = cases().remove(2);
    let ff = Gated {
        gate: &gate,
        up: &up,
        value: &value,
    };
    let touched = |select| read_gated(&h, &ff, select).unwrap().1;
    let t = |key_rows, value_rows, scalars| Touched {
        key_rows,
        value_rows,
        scalars,
    };
    assert_eq!(touched(Select::All), t(18, 9, 0));
    // The gate scan is not free: every gate row, then the kept up rows.
    assert_eq!(touched(Select::GateTopK(2)), t(9 + 2, 2, 0));
    assert_eq!(touched(Select::GateTopK(9)), t(18, 9, 0));
    // A selection by coefficient reads both matrices in full.
    assert_eq!(touched(Select::CoefTopK(2)), t(18, 2, 0));

    // Keyed: every key row, the biases, and the value rows of kept features
    // whose score is above 0. Scores at h = [1]: 3, -1, 2, 0.
    let key = vec![vec![3.0], vec![-1.0], vec![2.0], vec![0.0]];
    let value = vec![vec![1.0], vec![10.0], vec![100.0], vec![1000.0]];
    let ff = Keyed {
        key: &key,
        key_bias: &[0.0; 4],
        value: &value,
        out_bias: &[0.5],
    };
    let (y, got) = read_keyed(&[1.0], &ff, 2).unwrap();
    assert_eq!((y, got), (vec![203.5], t(4, 2, 4 + 1)));
    // Three kept, one of them at a score of 0: two value rows.
    let (y, got) = read_keyed(&[1.0], &ff, 3).unwrap();
    assert_eq!((y, got), (vec![203.5], t(4, 2, 5)));
    // All four kept, one at 0 and one below it: still two value rows.
    assert_eq!(read_keyed(&[1.0], &ff, 4).unwrap().1, t(4, 2, 5));
}

/// The cost arithmetic on the served model's shapes (ONE_MIND line 798,
/// `evidence/m1/bytes/4bit-per-tensor.tsv`): hidden 1,024, 3,584 units, three
/// matrices a block, 4-bit codes with 4 side bytes per 64 elements.
#[test]
fn the_cost_pins_are_the_checkpoints() {
    let four = RowCost {
        bits: 4,
        group: 64,
        side: 4,
    };
    let eight = RowCost {
        bits: 8,
        group: 64,
        side: 4,
    };
    let sixteen = RowCost {
        bits: 16,
        group: 64,
        side: 0,
    };
    assert_eq!(four.row_bytes(1024), Ok(576));
    assert_eq!(four.row_bytes(3584), Ok(2016));
    assert_eq!(eight.row_bytes(1024), Ok(1088));
    assert_eq!(sixteen.row_bytes(1024), Ok(2048));
    // A length that is not a whole number of bytes or groups rounds up.
    assert_eq!(four.row_bytes(65), Ok(33 + 2 * 4));
    assert_eq!(four.row_bytes(0), Ok(0));

    let block4 = block_bytes(1024, 3584, true, four).unwrap();
    assert_eq!(block4, 6_193_152, "three matrices of 3,670,016 codes");
    assert_eq!(block4 * 24, 148_635_648);
    assert_eq!(block_bytes(1024, 3584, false, four), Ok(4_128_768));
    let block8 = block_bytes(1024, 3584, true, eight).unwrap();
    assert_eq!(block8, 11_698_176);

    // Half of the units kept by the gate: the scan and the kept rows.
    let gate_half = Touched {
        key_rows: 3584 + 1792,
        value_rows: 1792,
        scalars: 0,
    };
    assert_eq!(gate_half.bytes(1024, four, four, 0), Ok(4_128_768));
    let coef_half = Touched {
        key_rows: 7168,
        value_rows: 1792,
        scalars: 0,
    };
    assert_eq!(coef_half.bytes(1024, four, four, 0), Ok(5_160_960));
    // The whole block through the meter is the block.
    let all = Touched {
        key_rows: 7168,
        value_rows: 3584,
        scalars: 0,
    };
    assert_eq!(all.bytes(1024, four, four, 0), Ok(block4));

    // The widest fitted table a dense scan reads for fewer bytes than the
    // block, 64 features kept, 2 bytes a bias.
    let width = |block, atoms| break_even_width(1024, 64, block, atoms, atoms, 2).unwrap();
    assert_eq!(width(block4, four), Some(10_647));
    assert_eq!(width(block4, eight), Some(5_616));
    assert_eq!(width(block4, sixteen), Some(2_956));
    assert_eq!(width(block8, eight), Some(10_666));
    assert_eq!(width(block8, four), Some(20_171));
    // Published widths for this hidden size against the line, dense scan. 8
    // times the width is under the 4-bit block at up to 5 bits an atom and 16
    // times is under the 8-bit block at 4 bits (R15 review of this packet,
    // F1: the first text here said neither). 32 times is over the 4-bit block
    // even at one bit an atom, and under the 8-bit one at two bits.
    let of_bits = |bits| RowCost {
        bits,
        group: 64,
        side: 4,
    };
    let published = |times: u64| times * 1024;
    assert_eq!(width(block4, of_bits(5)), Some(8_705));
    assert!(Some(published(8)) < width(block4, of_bits(5)));
    assert!(Some(published(8)) > width(block4, eight));
    assert!(Some(published(16)) < width(block8, four));
    assert!(Some(published(16)) > width(block4, of_bits(3)));
    assert!(Some(published(32)) > width(block8, four));
    assert!(Some(published(32)) > width(block4, of_bits(1)));
    assert!(Some(published(32)) < width(block8, of_bits(2)));
    // At the line the table is under the block, one feature wider it is not,
    // through the meter's own costing; and the shares the text quotes.
    let table = |m: u64, atoms| {
        let touched = Touched {
            key_rows: m,
            value_rows: 64,
            scalars: m + 1024,
        };
        touched.bytes(1024, atoms, atoms, 2).unwrap()
    };
    assert!(table(10_647, four) < block4 && table(10_648, four) >= block4);
    let share = |read: u64, block: u64| read * 1000 / block;
    assert_eq!(share(table(published(8), four), block4), 770);
    assert_eq!(share(table(published(16), four), block8), 812);
    assert_eq!(share(table(published(32), four), block4), 3064);
    // The ceiling: all blocks over the matrix bytes of a decode row.
    let matrices = 422_940_672u64;
    assert_eq!(24 * block4 * 1000 / matrices, 351);
    assert_eq!(matrices * 100 / (matrices - 24 * block4), 154);
    // A block too small for the kept rows alone has no width.
    assert_eq!(break_even_width(1024, 64, 38_912, four, four, 2), Ok(None));
    assert_eq!(break_even_width(1024, 64, 0, four, four, 2), Ok(None));
    // A block with room for fewer features than are kept has none either.
    assert_eq!(
        break_even_width(1024, 64, 38_913 + 63 * 578, four, four, 2),
        Ok(None)
    );
    assert_eq!(
        break_even_width(1024, 64, 38_913 + 64 * 578, four, four, 2),
        Ok(Some(64))
    );
    // A table that costs exactly the block is not under it.
    assert_eq!(
        break_even_width(1024, 64, 38_912 + 64 * 578, four, four, 2),
        Ok(None)
    );
    assert_eq!(
        break_even_width(1024, 64, 38_912 + 65 * 578, four, four, 2),
        Ok(Some(64))
    );
}

/// A softmax read is a convex combination of value rows, so it can never
/// leave their hull. The block does, by an order of magnitude.
#[test]
fn the_block_leaves_the_hull_a_softmax_read_stays_in() {
    let h = [3.0, 0.0];
    let gate = vec![vec![1.0, 0.0], vec![1.0, 0.0]];
    let up = vec![vec![1.0, 0.0], vec![1.0, 0.0]];
    let value = vec![vec![1.0, 1.0], vec![1.0, -1.0]];
    let ff = Gated {
        gate: &gate,
        up: &up,
        value: &value,
    };
    let (y, _) = read_gated(&h, &ff, Select::All).unwrap();
    let a = silu(3.0) * 3.0;
    assert!((y[0] - 2.0 * a).abs() < 1e-12 && y[1].abs() < 1e-12);
    let largest = value.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(y[0].abs() > 10.0 * largest, "{}", y[0]);
    for top_k in [1, 2] {
        let soft = mind_read::read_f64(&h, &gate, &value, top_k).unwrap();
        for (e, s) in soft.iter().enumerate() {
            let (lo, hi) = value
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                    (lo.min(v[e]), hi.max(v[e]))
                });
            assert!(
                *s >= lo - 1e-12 && *s <= hi + 1e-12,
                "{s} not in [{lo}, {hi}]"
            );
        }
    }
}

#[test]
fn each_refusal_names_its_cause() {
    let (h, gate, up, value) = cases().remove(0);
    let ff = Gated {
        gate: &gate,
        up: &up,
        value: &value,
    };
    let gated = |h: &[f64], ff: &Gated<'_>, s| read_gated(h, ff, s).unwrap_err();
    assert_eq!(gated(&[], &ff, Select::All), Refuse::Empty);
    let none: Vec<Vec<f64>> = Vec::new();
    let empty = Gated {
        gate: &none,
        up: &none,
        value: &none,
    };
    assert_eq!(gated(&h, &empty, Select::All), Refuse::Empty);
    // A hidden state of another length, a table with a unit missing, a short row.
    assert_eq!(gated(&[1.0, 2.0], &ff, Select::All), Refuse::DimMismatch);
    let short = Gated { up: &up[..3], ..ff };
    assert_eq!(gated(&h, &short, Select::All), Refuse::DimMismatch);
    let mut ragged = value.clone();
    ragged[2].pop();
    let bad = Gated {
        value: &ragged,
        ..ff
    };
    assert_eq!(gated(&h, &bad, Select::All), Refuse::DimMismatch);
    for k in [0, 5] {
        assert_eq!(gated(&h, &ff, Select::GateTopK(k)), Refuse::TopK);
        assert_eq!(gated(&h, &ff, Select::CoefTopK(k)), Refuse::TopK);
    }
    // A scalar that is not finite, in the state or in a row; and a sum that
    // leaves f64.
    assert_eq!(
        gated(&[f64::NAN, 0.0, 0.0], &ff, Select::All),
        Refuse::Input
    );
    let mut inf = gate.clone();
    inf[1][1] = f64::INFINITY;
    let bad = Gated { gate: &inf, ..ff };
    assert_eq!(gated(&h, &bad, Select::All), Refuse::Input);
    let big = vec![vec![1e200, 0.0, 0.0]; 4];
    let bad = Gated {
        up: &big,
        value: &big,
        ..ff
    };
    assert_eq!(gated(&[1e200, 0.0, 0.0], &bad, Select::All), Refuse::Input);

    let key = vec![vec![1.0], vec![2.0]];
    let value = vec![vec![1.0], vec![1.0]];
    let ok = Keyed {
        key: &key,
        key_bias: &[0.0, 0.0],
        value: &value,
        out_bias: &[0.0],
    };
    let keyed = |h: &[f64], ff: &Keyed<'_>, k| read_keyed(h, ff, k).unwrap_err();
    assert_eq!(keyed(&[], &ok, 1), Refuse::Empty);
    assert_eq!(keyed(&[1.0], &ok, 0), Refuse::TopK);
    assert_eq!(keyed(&[1.0], &ok, 3), Refuse::TopK);
    let bad = Keyed {
        key_bias: &[0.0],
        ..ok
    };
    assert_eq!(keyed(&[1.0], &bad, 1), Refuse::DimMismatch);
    let bad = Keyed {
        out_bias: &[0.0, 0.0],
        ..ok
    };
    assert_eq!(keyed(&[1.0], &bad, 1), Refuse::DimMismatch);
    let bad = Keyed {
        key_bias: &[0.0, f64::NAN],
        ..ok
    };
    assert_eq!(keyed(&[1.0], &bad, 1), Refuse::Input);

    // Costs: no bits, too many, no group; counts that leave u64.
    let cost = |bits, group| RowCost {
        bits,
        group,
        side: 4,
    };
    assert_eq!(cost(0, 64).row_bytes(8), Err(Refuse::Cost));
    assert_eq!(cost(33, 64).row_bytes(8), Err(Refuse::Cost));
    assert_eq!(cost(4, 0).row_bytes(8), Err(Refuse::Cost));
    assert_eq!(cost(32, 1).row_bytes(usize::MAX), Err(Refuse::Cost));
    let huge = Touched {
        key_rows: u64::MAX,
        value_rows: 1,
        scalars: 0,
    };
    assert_eq!(
        huge.bytes(1024, cost(4, 64), cost(4, 64), 0),
        Err(Refuse::Cost)
    );
    assert_eq!(block_bytes(0, 8, true, cost(4, 64)), Err(Refuse::Empty));
    assert_eq!(block_bytes(8, 0, true, cost(4, 64)), Err(Refuse::Empty));
    assert_eq!(block_bytes(8, 8, true, cost(0, 64)), Err(Refuse::Cost));
    let four = cost(4, 64);
    assert_eq!(
        break_even_width(0, 1, 100, four, four, 2),
        Err(Refuse::Empty)
    );
    assert_eq!(
        break_even_width(8, 0, 100, four, four, 2),
        Err(Refuse::TopK)
    );
    assert_eq!(
        break_even_width(8, 1, 100, cost(0, 1), four, 2),
        Err(Refuse::Cost)
    );
}

const K: RowCost = RowCost {
    bits: 4,
    group: 64,
    side: 4,
};
const V: RowCost = RowCost {
    bits: 8,
    group: 64,
    side: 4,
};

fn col(v: &[f64]) -> Vec<Vec<f64>> {
    v.iter().map(|x| vec![*x]).collect()
}

/// The reviewer's asserts for the costing (R15 review F3): the scalars, the
/// two costs and the direction of the output projection each count.
#[test]
fn every_term_of_the_costing_counts() {
    let touched = |key_rows, value_rows, scalars| Touched {
        key_rows,
        value_rows,
        scalars,
    };
    assert_eq!(touched(0, 0, 7).bytes(64, K, V, 2), Ok(14));
    assert_eq!(touched(1, 0, 0).bytes(64, K, V, 0), Ok(36));
    assert_eq!(touched(0, 1, 0).bytes(64, K, V, 0), Ok(68));
    // A key of 36 and 2 a feature, one value row of 68, 64 biases of 2.
    let block = 68 + 128 + 380 + 1;
    assert_eq!(break_even_width(64, 1, block, K, V, 2), Ok(Some(10)));
    // 2 x 70 rows of 100 (50 + 8) and 100 rows of 70 (35 + 8).
    let layout = block_bytes(100, 70, true, K);
    assert_eq!(layout, Ok(140 * 58 + 100 * 43));
    // Off a group's edge the two costings part, as `block_bytes` says.
    assert_ne!(touched(140, 70, 0).bytes(100, K, K, 0), layout);
}

/// The reviewer's asserts for the reads (R15 review F3).
#[test]
fn a_read_keeps_scores_sums_and_checks_as_it_says() {
    // By the activation: the gate -5 is larger in magnitude and silu(-5) is
    // near 0, so the unit with gate 0.5 is kept.
    let (g, u, v) = (col(&[-5.0, 0.5]), col(&[1.0, 1.0]), col(&[1.0, 100.0]));
    let ff = Gated {
        gate: &g,
        up: &u,
        value: &v,
    };
    assert!(read_gated(&[1.0], &ff, Select::GateTopK(1)).unwrap().0[0] > 1.0);
    // A keyed table keeps the largest score, not the largest magnitude.
    let (k, v) = (col(&[-9.0, 1.0]), col(&[1.0, 10.0]));
    let ff = Keyed {
        key: &k,
        key_bias: &[0.0, 0.0],
        value: &v,
        out_bias: &[0.0],
    };
    assert_eq!(read_keyed(&[1.0], &ff, 1).unwrap().0, [10.0]);
    // Every output bias is a scalar read: 2 of the keys and 3 of the output.
    let r = vec![vec![1.0, 0.0, 0.0]; 2];
    let ff = Keyed {
        key: &r,
        key_bias: &[0.0, 0.0],
        value: &r,
        out_bias: &[0.0; 3],
    };
    assert_eq!(read_keyed(&[1.0, 0.0, 0.0], &ff, 1).unwrap().1.scalars, 5);
    // A value table of another length is refused, also when nothing fires.
    let (k, v) = (col(&[1.0, 2.0]), col(&[1.0]));
    let ff = Keyed {
        key: &k,
        key_bias: &[0.0, 0.0],
        value: &v,
        out_bias: &[0.0],
    };
    assert_eq!(
        read_keyed(&[-1.0], &ff, 1).unwrap_err(),
        Refuse::DimMismatch
    );
    // Sums run in index order: 1e16 swallows a 1 that comes before it is
    // taken away again, and not one that comes after.
    let one = vec![vec![1.0, 0.0, 0.0]];
    let sum = |up: [f64; 3]| {
        let up = vec![up.to_vec()];
        let ff = Gated {
            gate: &one,
            up: &up,
            value: &one,
        };
        read_gated(&[1.0; 3], &ff, Select::All).unwrap().0[0]
    };
    assert_eq!(sum([1.0, 1e16, -1e16]), 0.0);
    assert!(sum([-1e16, 1e16, 1.0]) > 0.5);
    // A scalar that is not finite is refused in a row the read does not need.
    let (g, u, v) = (col(&[5.0, 0.1]), col(&[1.0, f64::NAN]), col(&[1.0, 1.0]));
    let ff = Gated {
        gate: &g,
        up: &u,
        value: &v,
    };
    let kept_one = read_gated(&[1.0], &ff, Select::GateTopK(1));
    assert_eq!(kept_one.unwrap_err(), Refuse::Input);
}

/// The chain the pins stand for (R15 review F4): what a read touched, costed,
/// is the block's own cost, and a keyed table's is on the side of the line
/// that `break_even_width` puts it.
#[test]
fn a_real_reads_count_is_costed_against_the_line() {
    let (n, d) = (128usize, 64usize);
    let h: Vec<f64> = (0..d).map(|i| ((i * 7) % 5) as f64 - 2.0).collect();
    let row = |j: i64, i: i64| ((j * 3 + i * 5) % 7 - 3) as f64 / 8.0;
    let (gate, up, value) = (
        rows(n, d, row),
        rows(n, d, |j, i| row(i, j)),
        rows(n, d, row),
    );
    let ff = Gated {
        gate: &gate,
        up: &up,
        value: &value,
    };
    let block = block_bytes(d, n, true, K).unwrap();
    let cost = |t: Touched| t.bytes(d, K, K, 0).unwrap();
    assert_eq!(cost(read_gated(&h, &ff, Select::All).unwrap().1), block);
    // Half the units by the gate: 2n rows of the block's 3n.
    let half = read_gated(&h, &ff, Select::GateTopK(n / 2)).unwrap().1;
    assert_eq!(cost(half) * 3, block * 2);

    let m = 40;
    let (bias, out) = (vec![100.0; m], vec![0.5; d]);
    let (key, value) = (rows(m, d, row), rows(m, d, row));
    let ff = Keyed {
        key: &key,
        key_bias: &bias,
        value: &value,
        out_bias: &out,
    };
    let read = read_keyed(&h, &ff, 5).unwrap().1.bytes(d, K, K, 2).unwrap();
    let widest = |block| break_even_width(d, 5, block, K, K, 2).unwrap();
    assert_eq!(widest(read), Some(39));
    assert_eq!(widest(read + 1), Some(40));
}
