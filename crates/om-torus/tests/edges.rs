//! Limits, refusals and a few pinned whole-number answers of the clock, the
//! ledgers, the readouts and the block head.
//!
//! Provenance: written in this repository for the crate audit (ONE_MIND 3.3.2).

use std::f64::consts::TAU;
use std::fmt::Write;

use om_fixed::cordic::from_f64;
use om_ir::q32::Q32_31;
use om_ir::surprise::{NoSurprise, Surprise};
use om_torus::block::BlockKernel;
use om_torus::clock::{Clock, Refuse};
use om_torus::ff_read::RowCost;
use om_torus::flux::Window;
use om_torus::hold::{Hold, MAX_READ_STEPS, MAX_SURPRISE};
use om_torus::kernel::{direct, kernel_value, Kernel};
use om_torus::ledger::{self, Ledger, LedgerQ};
use om_torus::memory::{Fingerprint, PredictorVersion, Record};
use om_torus::mind_read::read_f64;
use om_torus::mind_read_scaled::{Scaled, Table};
use om_torus::recall::Sequence;
use om_torus::recall_store::{scope_address, Pieces, Rule, Store, CARD_PARAMS, MAX_COMPARE};
use om_torus::scope::Tracker;
use sha2::{Digest, Sha256};

fn pin(out: &str, want: &str) {
    let got: String = Sha256::digest(out.as_bytes())[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(got, want, "{} bytes of answers", out.len());
}

/// The kept part of a phase and its turns. Every step of it is an IEEE basic
/// operation, so the bits are the same everywhere.
#[test]
fn a_phase_is_cut_into_turns_and_a_rest() {
    let still = Clock::new(0.0, 0.0, 0.0, 0.0).unwrap();
    let mut out = String::new();
    for x in [0.0, 0.1, 100.0, -100.0, 1.0e6, -1.0e6] {
        let mut s = still.start_at(x).unwrap();
        assert!((0.0..TAU).contains(&s.fast()), "{x}");
        write!(
            out,
            "{:x} {} {:x} ",
            s.fast().to_bits(),
            s.wind_fast(),
            s.slow().to_bits()
        )
        .unwrap();
        let before = s.fast();
        let _ = s.advance(still, 0.0).unwrap();
        assert_eq!(s.fast().to_bits(), before.to_bits(), "{x}");
    }
    pin(&out, "001ab51fe7c83075");
    let walking = Clock::new(1.0, 0.0, 0.0, 0.0).unwrap();
    let mut s = walking.start_at(0.0).unwrap();
    let _ = s.advance(walking, 0.0).unwrap();
    assert!(s.slow() > 0.0 && s.slow() != 1.0, "{}", s.slow());
    assert_eq!(still.start_at(1.0e30).err(), Some(Refuse::Input));
    let far = still.start_at(9.1e18 * TAU).unwrap();
    assert_eq!(far.lock_turn(), Err(Refuse::Input));
    let edge = Clock::new(0.0, 0.5, -0.5, 0.0).unwrap();
    assert!(edge.fixed_offset().is_ok());
    let past = Clock::new(0.0, 0.5, 0.6, 0.0).unwrap();
    assert_eq!(past.fixed_offset(), Err(Refuse::Unlocked));
    assert_eq!(past.contraction(), Err(Refuse::Unlocked));
    let free = Clock::new(0.0, 0.0, 0.0, 0.0).unwrap();
    assert_eq!(free.contraction(), Err(Refuse::Unlocked));
}

/// The fixed-point clock over slips both ways, its state after every step.
#[test]
fn the_fixed_point_clock_answers_the_same_over_a_stream() {
    let clock = Clock::new(3.0, 0.4, 0.1, 0.0).unwrap();
    let mut s = clock.start_q();
    let mut out = String::new();
    for i in 0..400i32 {
        let push = f64::from((i * 37) % 23 - 11) * if i % 50 == 0 { 7.0 } else { 0.2 };
        let did = s.advance(clock, push);
        write!(
            out,
            "{did:?} {} {} {} {} {} {:?};",
            s.position(),
            s.slips(),
            s.lock_slips(),
            s.wind_fast(),
            s.wind_slow(),
            s.offset_q()
        )
        .unwrap();
    }
    assert!(s.slips() > 1 && s.lock_slips() > 1 && s.wind_fast() > 1 && s.wind_slow() > 1);
    pin(&out, "320d28d6a1ff976b");
}

#[test]
fn the_ledgers_say_what_stopped_them() {
    let new = |c, threshold: f64, octave| Ledger::new(0.0, c, threshold, octave, 1.0).unwrap();
    // With no drive two small gains leave nothing, and two large ones too much.
    let mut low = new(0.0, 5.0, 1.0);
    assert_eq!(low.step(1.0e-200), Ok(()));
    assert_eq!(low.step(1.0e-200), Err(ledger::Refuse::Amplitude));
    let mut huge = new(0.0, 5.0, 1.0);
    huge.step(1.0e300).unwrap();
    assert!(!huge.flat() && huge.amplitude() > 1.0 && huge.amplitude() < 5.0);
    assert_eq!(huge.step(f64::MAX), Err(ledger::Refuse::Amplitude));
    let mut deep = new(0.0, 1.0e-300, 1000.0);
    assert_eq!(deep.step(1.0), Err(ledger::Refuse::Amplitude));
    let mut q = LedgerQ::new(0.1, 0.02, 5.0, 0.7, 1.0).unwrap();
    for g in [f64::NAN, -1.0, 0.0] {
        assert_eq!(q.step(g), Err(ledger::Refuse::Gain));
    }
    let before = q.raw();
    assert!(!q.from_regulator(Surprise::None(NoSurprise::First)).unwrap());
    assert_eq!(q.raw(), before);
    let ratio = Surprise::Ratio {
        before: from_f64(0.25),
        after: from_f64(0.5),
    };
    assert!(q.from_regulator(ratio).unwrap());
    assert_ne!(q.raw(), before);

    let mut run = new(0.02, 5.0, 0.7);
    let mut out = String::new();
    for g in [1.3, 2.0, 40.0, 1.0, 1.0, 0.5, 1.000_000_000_1, 9.0, 1.0] {
        run.step(g).unwrap();
        write!(
            out,
            "{} {} {};",
            run.flat(),
            run.lift_ratio().is_some(),
            run.crossings()
        )
        .unwrap();
    }
    pin(&out, "ccaeb270066bd6cf");
    // The amplitude is 2 - 2^-k after turn k, so the lift is 2^-k and passes
    // under the resolution, 2^-36 of the amplitude, at turn 36.
    let mut settles = Ledger::new(0.5, 1.0, 5.0, 1.0, 1.0).unwrap();
    let mut was_flat = true;
    for turn in 1..=60 {
        settles.step(1.0).unwrap();
        let flat = settles.flat();
        assert!(turn > 33 || !flat, "{turn}");
        assert!(turn < 36 || flat, "{turn}");
        let both = turn > 1 && !was_flat && !flat;
        assert_eq!(settles.lift_ratio().is_some(), both, "{turn}");
        was_flat = flat;
    }
}

#[test]
fn the_direct_sums_weigh_each_key() {
    let (phases, weights, values) = ([0.3, 1.1], [2.0, 3.0], [5.0, 7.0]);
    let (z, num) = direct(3, 0.25, &phases, &weights, &values).unwrap();
    let a = [
        2.0 * (0.25 + kernel_value(3, 1.1 - 0.3)),
        3.0 * (0.25 + kernel_value(3, 0.0)),
    ];
    assert_eq!((z, num), (a[0] + a[1], a[0] * 5.0 + a[1] * 7.0));
    // Two equal keys with a score near 900 still weigh a half each.
    let keys = [vec![30.0], vec![30.0]];
    let read = read_f64(&[30.0], &keys, &[vec![1.0], vec![3.0]], 2).unwrap();
    assert_eq!(read, [2.0]);
}

#[test]
fn small_limits() {
    let row = |bits| RowCost {
        bits,
        group: 8,
        side: 2,
    };
    assert!(row(32).row_bytes(16).is_ok() && row(33).row_bytes(16).is_err());
    let mut window = Window::new(8).unwrap();
    assert!(window.is_empty());
    window.push(from_f64(1.0)).unwrap();
    assert!(!window.is_empty());
}

/// The least floor each block head takes in fixed point: its proved bound,
/// found by halving. And the two leaks that round `1 - leak` to 1 or not.
#[test]
fn the_fixed_point_head_starts_at_its_bound_and_no_lower() {
    let mut out = String::new();
    for (n, order, blocks) in [
        (1, 1, 1),
        (1, 3, 2),
        (2, 2, 3),
        (3, 1, 5),
        (5, 2, 1),
        (4, 3, 2),
    ] {
        let takes = |raw: i64| {
            let eps = raw as f64 / f64::from(1u32 << 31);
            let kernel = BlockKernel::new(n, order, order * blocks, eps, 0.0).unwrap();
            kernel.start_q().is_ok()
        };
        let (mut no, mut yes) = (1i64, 1i64 << 40);
        while yes - no > 1 {
            let mid = no + (yes - no) / 2;
            if takes(mid) {
                yes = mid;
            } else {
                no = mid;
            }
        }
        write!(out, "{yes} ").unwrap();
    }
    pin(&out, "f65e1decde798fd8");
    let leak = |l| BlockKernel::new(1, 1, 1, 1.0, l).unwrap().start_q().is_ok();
    assert!(leak(2f64.powi(-53)) && !leak(2f64.powi(-60)));
}

#[test]
fn every_answer_takes_the_next_place_in_its_chain() {
    let mut seq = Sequence::new(Kernel::new(1, 1e-3, 0.0).unwrap());
    seq.push(1.0, 0.0, 0.5).unwrap();
    let at = |seq: &mut Sequence| seq.answer(0.0).unwrap().receipt.index;
    assert_eq!([at(&mut seq), at(&mut seq), at(&mut seq)], [0, 1, 2]);
}

/// The scope path after every byte of a source that holds each kind of
/// literal, comment, bracket and scope opener once or more.
#[test]
fn the_scope_tracker_answers_the_same_after_every_byte() {
    let source = r####"#[derive(Debug)] pub struct S<'a> { x: &'a str, café: u8 }
impl S<'_> { fn f(a: [u8; 2], b: (u8)) -> u8 { let v = vec![a[0], g(1)(2)[3]];
  // line " ' { /* not open
  let s = "q\"{\\"; let r = r"\"; let h = r#"a"b"##; let i = br##"x"#y"##; let k = r#match;
  /* a /* nested */ still * / ** / x /*/ inner **/ out */ let c = ['{', '\'', '\\', 'é', '\u{7b}', b'}'];
  match x { A => { a > { 1 } } B { n: 1 } => S { n: 2 }, _ => |p| { p | q } }
  for i in 0..9 { if a / b >= c { } else { loop { while t { unsafe { async { } } } } } }
  let f = |x, y| x | y; h(|| { 0 }); m!{ }; x = [1][0] | 2; return S { x } ; } }
} } ) ] mod t { trait U { } enum E { } union W { } const Z: u8 = 1; static Y: u8; type T = u8; use a::b; }
fn né<'é, 'éa: 'é>(x: &'éa u8) { let q = ['\x41', '\n', '\u{1F600}', 'é']; fn g() {} }
x_for i { } y_match z { } a_fn _struct { } né_if { } let ü = |a| { let b { c { } d } e }; match m { X if y { z } => { w } {} v => 1 }
{{{{{{{{((((((((([[[[[[[[ deep fn g 1.0 'x' 'lt: loop { break 'lt } /"####;
    let mut tracker = Tracker::default();
    let (mut out, mut path) = (String::new(), Vec::new());
    for b in source.bytes() {
        tracker.push(b);
        tracker.path(&mut path);
        write!(out, "{path:?}").unwrap();
    }
    pin(&out, "63f9924446f4417e");
}

/// The two exact oracles over amplitudes at both ends and leaks of many sizes.
#[test]
fn the_wide_oracles_answer_the_same_over_a_grid() {
    let mut out = String::new();
    for rho in [
        0.0,
        1.0 / (1u64 << 31) as f64,
        0.001,
        0.25,
        0.5,
        0.9,
        0.999_999_999,
    ] {
        let hold = Hold::new(rho, 1.0).unwrap();
        assert_eq!((hold.leak(), hold.floor()), (rho, 1.0));
        for raw in [i64::MIN, -(1 << 40) - 1, -3, -1, 0, 1, 1 << 31, i64::MAX] {
            for steps in [0, 1, 2, 3, 63, 64, 65, 200] {
                let (a, b) = (
                    hold.leak_eager(Q32_31(raw), steps),
                    hold.leak_lazy(Q32_31(raw), steps),
                );
                assert_eq!(a, b, "{rho} {raw} {steps}");
                write!(out, "{} ", a.0).unwrap();
            }
        }
    }
    pin(&out, "8ed4a7e1698a9b0f");
}

#[test]
fn a_record_at_the_floor_is_still_held() {
    let (f, v) = (Fingerprint([1; 32]), PredictorVersion(1));
    let at_floor = |rho| {
        let mut hold = Hold::new(rho, 1.0).unwrap();
        hold.insert(Record::new(f, 1.0, v, 0).unwrap()).unwrap();
        hold
    };
    let mut still = at_floor(0.0);
    assert_eq!(still.sweep(5), 0);
    assert_eq!(still.query(f, v, 5), Ok(Some(1.0)));
    assert_eq!(still.recall(f, v, 5, 0.0), Ok(Some(1.0)));
    assert_eq!(still.len(), 1);
    assert!(still.recall(f, v, 5, MAX_SURPRISE).unwrap().unwrap() > 50_000.0);
    // As many steps as a read may take are read, not refused.
    let mut slow = Hold::new(2.0 / (1u64 << 31) as f64, 1e-9).unwrap();
    slow.insert(Record::new(f, 2.0, v, 0).unwrap()).unwrap();
    assert!(slow.query(f, v, MAX_READ_STEPS).unwrap().is_some());
    assert!(slow.query(f, v, 5).unwrap().is_some());
    assert_eq!(
        (slow.leak(), slow.floor()),
        (2.0 / (1u64 << 31) as f64, 1e-9)
    );
    // Under the floor already, a record goes at its own step.
    let mut under = Hold::new(0.0, 1.0).unwrap();
    under.insert(Record::new(f, 0.5, v, 0).unwrap()).unwrap();
    assert_eq!((under.sweep(0), under.len()), (1, 0));
}

/// The two exact products of a leak, over amplitudes of both signs and of
/// every size: they agree, and their values are these.
#[test]
fn the_two_products_of_a_leak_agree() {
    let mut next = words(0x0bad_5eed_1234_5678);
    let mut out = String::new();
    for round in 0..200u64 {
        let rho = [0.0, 0.5, 0.25, 0.1, 1.0e-3, 0.999_999][(round % 6) as usize];
        let hold = Hold::new(rho, 1.0).unwrap();
        let amplitude = match round % 5 {
            0 => i64::MIN,
            1 => i64::MAX,
            2 => -1,
            3 => next(1 << 20) as i64 - (1 << 19),
            _ => next(u64::MAX) as i64,
        };
        let steps = [0, 1, 2, 3, 31, 64, 65, 200][next(8) as usize];
        let eager = hold.leak_eager(Q32_31(amplitude), steps);
        assert_eq!(eager, hold.leak_lazy(Q32_31(amplitude), steps));
        write!(out, "{} ", eager.0).unwrap();
    }
    // A factor that rounds to nothing leaves nothing, of either sign.
    let gone = Hold::new(1.0 - 1.0e-12, 1.0).unwrap();
    assert_eq!(gone.leak_eager(Q32_31(-5), 1), Q32_31::ZERO);
    pin(&out, "afcb1b8fb93fce39");
}

/// A fixed stream of words (xorshift).
fn words(mut x: u64) -> impl FnMut(u64) -> u64 {
    move |n| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    }
}

/// The integer mind read over vectors whose exponents lie far apart, with
/// repeated rows for the ties and the exact halves.
#[test]
fn the_scaled_read_answers_the_same_over_far_apart_exponents() {
    let mut next = words(0x2545_f491_4f6c_dd1d);
    let mut out = String::new();
    for round in 0..400u64 {
        let bits = 2 + (round % 15) as u8;
        let d = [1usize, 2, 3, 5, 16][(round % 5) as usize];
        let far = [0i32, 3, 40, 70, 140][(round / 5 % 5) as usize];
        let mut row = |spread: i32| -> Vec<f64> {
            let row_exp = next(2 * spread as u64 + 1) as i32 - spread;
            (0..d)
                .map(|_| {
                    let m = next(9) as f64 - 4.0;
                    m * 2f64.powi(row_exp - next(3) as i32)
                })
                .collect()
        };
        let mut keys: Vec<Vec<f64>> = (0..5).map(|_| row(far)).collect();
        let values: Vec<Vec<f64>> = (0..6).map(|_| row(far)).collect();
        keys.push(keys[0].clone());
        let table = Table::mint(&keys, &values, bits).unwrap();
        assert_eq!(table.bits(), bits);
        let h = Scaled::quantize(&row(3), bits).unwrap();
        for top_k in [1, 2, 6] {
            let read = table.read(&h, top_k).unwrap();
            let next_stage = read.to_scaled();
            write!(
                out,
                "{:?} {:?} {:?} {} {} {next_stage:?};",
                read.atoms, read.weights, read.num, read.den, read.exp
            )
            .unwrap();
        }
    }
    // Far below the largest element, on the last subnormal, and at a half.
    for x in [
        [1.0, 1.0e-300],
        [1.0, -5.0e-324],
        [3.0 * f64::MIN_POSITIVE, 5.0e-324],
        [6.0, 2.5],
        [1.0, -(1.0 + f64::EPSILON)],
    ] {
        for bits in [2, 3, 4, 16] {
            write!(out, "{:?};", Scaled::quantize(&x, bits).unwrap()).unwrap();
        }
    }
    pin(&out, "942952e5842cb86d");
}

/// Every rule of the recall store over short streams of three letters, so
/// that matches are long, voters tie and streams run out mid-read.
#[test]
fn the_recall_store_answers_the_same_over_small_streams() {
    let mut out = String::new();
    for rule in Rule::ALL {
        assert_eq!(Rule::parse(rule.name()), Some(rule));
        write!(out, "{} {};", rule.name(), rule.tag()).unwrap();
    }
    assert_eq!(Rule::parse("none"), None);
    let texts: [&[u8]; 5] = [b"a{", b"b}", b"\nfn f(", b"x.", b")\n"];
    let pieces = Pieces::from_fn(5, |id| Some(texts[id as usize])).unwrap();
    assert!(!pieces.is_empty());
    assert!(Pieces::from_fn(0, |_| None).unwrap().is_empty());
    assert!(Store::build(CARD_PARAMS, &[]).unwrap().is_empty());
    let mut next = words(0x9e37_79b9_7f4a_7c15);
    for round in 0..60 {
        let alphabet = 2 + round % 4;
        let streams: Vec<Vec<u32>> = (0..1 + next(6))
            .map(|_| (0..next(30)).map(|_| next(alphabet) as u32).collect())
            .collect();
        let plain = Store::build(CARD_PARAMS, &streams).unwrap();
        let names = vec![[round as u8; 32]; streams.len()];
        let store = Store::build_named(CARD_PARAMS, &streams, pieces.clone(), names).unwrap();
        write!(out, "{} {};", store.len(), store.is_empty()).unwrap();
        for _ in 0..12 {
            let ctx: Vec<u32> = (0..next(9)).map(|_| next(alphabet) as u32).collect();
            let skip = [None, Some(0), Some(1)][next(3) as usize];
            for s in [&plain, &store] {
                write!(out, "{:?};", s.candidates(&ctx, skip)).unwrap();
                for rule in Rule::ALL {
                    let read = s.read(&ctx, rule, skip);
                    write!(out, "{} {read:?};", read.tag()).unwrap();
                }
            }
        }
        let mut addr = [0u32; 16];
        scope_address(&CARD_PARAMS, &[round as u32, 2, 7], &mut addr);
        write!(out, "{addr:?};").unwrap();
    }
    pin(&out, "97e03e547e234291");
}

/// The block head's two states under a leak: the leaked sum of weights.
#[test]
fn the_block_head_keeps_its_sum_of_weights() {
    let kernel = BlockKernel::new(2, 2, 4, 1.0, 0.25).unwrap();
    let mut one = kernel.start();
    one.push(kernel, 8.0, &[0.0; 4], 1.0).unwrap();
    assert_eq!(one.weight_sum(), 8.0);
    one.push(kernel, 0.0, &[0.0; 4], 1.0).unwrap();
    assert_eq!(one.weight_sum(), 6.0);
}

/// Every key holds the same whole value, so the whole-number readout is that
/// value exactly, whatever the size of the two sums it divides.
#[test]
fn a_readout_of_one_value_is_exact_at_every_size() {
    let mut next = words(0x1234_5678_9abc_def1);
    for (eps, weight, value) in [
        (1.0, 1.0, 1.0),
        (1.0, 1.0e3, 3.0),
        (10.0, 1.0e6, 1.0),
        (1.0e3, 1.0e8, 2.0),
        (1.0e6, 1.0e8, 1.0),
        (1.0e9, 1.0e8, 3.0),
    ] {
        let kernel = BlockKernel::new(2, 2, 4, eps, 0.0).unwrap();
        let mut fixed = kernel.start_q().unwrap();
        for _ in 0..8 {
            let phases: Vec<f64> = (0..4).map(|_| next(6000) as f64 / 1000.0 - 3.0).collect();
            let weight = weight * (1.0 + next(1000) as f64 / 7000.0);
            fixed.push(kernel, weight, &phases, value).unwrap();
            let read = fixed.readout_q(kernel, &phases);
            assert_eq!(read.map(|r| r.0), Ok(value as i64 * Q32_31::ONE.0), "{eps}");
        }
    }
}

/// Scores so small that their gap is under one unit of the weights: every
/// atom weighs as much as the best.
#[test]
fn a_gap_far_under_a_unit_weighs_nothing() {
    let tiny = 2f64.powi(-400);
    let rows = vec![vec![tiny, 0.0], vec![tiny / 2.0, tiny], vec![-tiny, 0.0]];
    let table = Table::mint(&rows, &rows, 8).unwrap();
    let h = Scaled::quantize(&[tiny, tiny / 4.0], 8).unwrap();
    let read = table.read(&h, 3).unwrap();
    assert_eq!(read.weights, [Q32_31::ONE.0; 3]);
}

#[test]
fn a_match_is_compared_back_no_further_than_the_cap() {
    let store = Store::build(CARD_PARAMS, &[vec![7u32; 100]]).unwrap();
    let (_, behind) = store.read_freq(&[7; 80], None);
    assert_eq!(behind.unwrap().longest, MAX_COMPARE);
}
