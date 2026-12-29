//! Port of the source's parity gate P-E1, `sandbox/regulator/src/rt/predict/elle_parity.rs`
//! (design 13.2; Amendments A1.1, A1.5 and A2): the law and the shared Wilder
//! core against Elle's own TypeScript, through Elle's price adapter, which
//! lives in this test file and nowhere else.
//!
//! The fixture `sandbox/regulator/fixtures/predict/elle_conviction_v1.txt` is
//! read at run time from `CARGO_MANIFEST_DIR/../../sandbox/regulator/...`. If
//! it is absent the tests fail loudly; they never skip. The checks, the
//! bounds (z, step, scale, price and trim bit for bit; kappa and target
//! fraction within 2 ulp) and the counts are the source's. Counts are
//! asserted exactly: 408 grid lines, 18,310 steps, 1,196 replays and 4 null
//! replays, 17,775 replay bars. Provenance: Elle at the commit the fixture
//! header pins; the generator ran on macOS arm64 under Node 26.
//!
//! What changed from the source is setup only: the file is read at run time,
//! state is read through accessors, `observe_return_detail` returns a `Result`
//! (never an error on this fixture, whose prices are guarded finite), and the
//! trim floor is this file's own constant pinned equal to the law's.

use om_regulator::ir::regulator::ConvState;
use om_regulator::law::{
    kappa_f64, status_of, step_asymmetric_z, Dir, Status, KAPPA_NEUTRAL,
    TRIM_MIN_FRACTION as LAW_TRIM_MIN_FRACTION,
};
use om_regulator::observe::observe_return_detail;
use std::sync::OnceLock;

const PIN_COMMIT: &str = "58b1ee934a2e61a7a21e86fdc20b8f0aa372dd1c";
const PIN_RECOVERY_SHA256: &str =
    "bce07176a9434d91d17444662596ef07f3882289bec4515b60010cb4eb1eae1f";
const PIN_CONVICTION_SHA256: &str =
    "d0cc34fe66e91254a57bd0cc440c1568b2a02b356bc1ce5fe81fd99eb4d40ed2";
/// Amendment A2: f64 kappa and target fraction may differ from Elle by at most 2 ulp (libm `exp`
/// differs between V8 and Rust; z itself is bitwise). Everything else is bitwise.
const KAPPA_ULP_BOUND: u64 = 2;
/// Elle's trim floor (`conviction.ts`), this test's own: the decode path never uses it.
const TRIM_MIN_FRACTION: f64 = 0.05;

fn fixture() -> &'static str {
    static TEXT: OnceLock<String> = OnceLock::new();
    TEXT.get_or_init(|| {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../sandbox/regulator/fixtures/predict/elle_conviction_v1.txt");
        std::fs::read_to_string(&path).unwrap_or_else(|e| {
            panic!(
                "the parity fixture is missing or unreadable, and this test never skips: path={}, error={e}",
                path.display()
            )
        })
    })
}

#[test]
fn the_trim_floor_of_this_file_is_the_one_in_the_frozen_digest_text() {
    assert_eq!(TRIM_MIN_FRACTION.to_bits(), LAW_TRIM_MIN_FRACTION.to_bits());
}

// ---------- elle_price_v1 (parity only) ----------

/// The numbers Elle records per step. Not `ConvState`: the library's state
/// type refuses what 23 of this fixture's 1,200 paths produce (they start on
/// a NaN price, so every return is NaN and the scale is NaN for ever; audit
/// finding O5 said the fixture never reaches this, and it does).
#[derive(Clone, Copy, Debug)]
struct Raw {
    z: f64,
    step: u64,
    dev_scale: f64,
}

const RAW_FRESH: Raw = Raw {
    z: 0.0,
    step: 0,
    dev_scale: 0.0,
};

/// One step of the shared core. A finite return on a finite scale goes through
/// the library (`observe_return_detail`, which refuses anything else). A non-finite
/// return or a poisoned scale is the source's unvalidated arithmetic
/// (`observe.rs:41-46`, with its `scale_prev > 0.0` guard), written out here
/// because the library's checked state cannot hold it.
fn step_raw(raw: &Raw, ret: f64, adverse: bool) -> Raw {
    if ret.is_finite() && raw.dev_scale.is_finite() {
        let c = ConvState::new(raw.z, raw.step, raw.dev_scale).expect("a state the law produced");
        let (n, _) = observe_return_detail(&c, ret, adverse).expect("a finite return");
        return Raw {
            z: n.z(),
            step: n.step(),
            dev_scale: n.dev_scale(),
        };
    }
    let abs_ret = ret.abs();
    let scale_prev = if raw.step == 0 || raw.dev_scale == 0.0 {
        abs_ret
    } else {
        raw.dev_scale
    };
    let w = if scale_prev > 0.0 {
        (abs_ret / (2.0 * scale_prev)).min(1.0)
    } else {
        0.0
    };
    let dir = if adverse { Dir::Strain } else { Dir::Recover };
    Raw {
        z: step_asymmetric_z(raw.z, dir, w),
        step: raw.step + 1,
        dev_scale: scale_prev + (abs_ret - scale_prev) / 22.0,
    }
}

#[derive(Clone, Copy, Debug)]
struct PriceState {
    conv: Raw,
    prev_price: f64,
    entry_qty: f64,
}

fn fresh(price: f64, qty: f64) -> PriceState {
    PriceState {
        conv: RAW_FRESH,
        prev_price: price,
        entry_qty: qty.abs(),
    }
}

/// `conviction.ts::observeCycle`.
fn observe_cycle(st: &PriceState, price: f64, short: bool) -> PriceState {
    if !price.is_finite() || price <= 0.0 || st.prev_price <= 0.0 {
        let prev = if price.is_finite() && price > 0.0 {
            price
        } else {
            st.prev_price
        };
        return PriceState {
            prev_price: prev,
            ..*st
        };
    }
    let ret = (price - st.prev_price) / st.prev_price;
    let adverse = if short { ret > 0.0 } else { ret < 0.0 };
    PriceState {
        conv: step_raw(&st.conv, ret, adverse),
        prev_price: price,
        ..*st
    }
}

fn target_fraction(kappa: f64) -> f64 {
    (kappa / KAPPA_NEUTRAL).min(1.0)
}

/// `conviction.ts::trimQty`.
fn trim_qty(current_qty: f64, entry_qty: f64, kappa: f64) -> f64 {
    let qty = current_qty.abs();
    let target = (entry_qty * target_fraction(kappa)).floor().max(1.0);
    let trim = (qty - target).floor();
    if trim < 1.0 || trim / qty < TRIM_MIN_FRACTION {
        return 0.0;
    }
    trim
}

struct ReplayStep {
    d: u64,
    c: f64,
    k: f64,
    s: Status,
    tf: f64,
    trim: f64,
}

struct Replay {
    bars: u64,
    final_k: f64,
    min_k: f64,
    min_s: Status,
    ever_strained: bool,
    max_trim_fraction: f64,
    total_trimmed: f64,
    trajectory: Vec<ReplayStep>,
}

/// `conviction.ts::replayBars`; `closes` carries each bar's original index as its date.
fn replay_bars(short: bool, closes: &[(u64, f64)], entry_qty: f64) -> Option<Replay> {
    let clean: Vec<(u64, f64)> = closes
        .iter()
        .copied()
        .filter(|&(_, c)| c.is_finite() && c > 0.0)
        .collect();
    if clean.len() < 2 {
        return None;
    }
    let mut st = fresh(clean[0].1, entry_qty);
    let (mut min_k, mut min_s) = (0.5, Status::Holding);
    let (mut max_tf, mut running, mut total, mut ever) = (0.0f64, entry_qty, 0.0f64, false);
    let mut trajectory = Vec::new();
    for &(d, c) in &clean[1..] {
        st = observe_cycle(&st, c, short);
        let k = kappa_f64(st.conv.z);
        let s = status_of(st.conv.z);
        let trim = trim_qty(running, st.entry_qty, k);
        if trim > 0.0 {
            running -= trim;
            total += trim;
        }
        let trimmed_fraction = 1.0 - running / entry_qty;
        if trimmed_fraction > max_tf {
            max_tf = trimmed_fraction;
        }
        if k < min_k {
            min_k = k;
            min_s = s;
        }
        if s == Status::Strained {
            ever = true;
        }
        trajectory.push(ReplayStep {
            d,
            c,
            k,
            s,
            tf: target_fraction(k),
            trim,
        });
    }
    Some(Replay {
        bars: clean.len() as u64,
        final_k: trajectory.last().map(|t| t.k).unwrap_or(f64::NAN),
        min_k,
        min_s,
        ever_strained: ever,
        max_trim_fraction: max_tf,
        total_trimmed: total,
        trajectory,
    })
}

// ---------- fixture parsing ----------

fn f(tok: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(tok, 16).unwrap_or_else(|_| panic!("bad hex {tok}")))
}

fn status(tok: &str) -> Status {
    match tok {
        "s" => Status::Strained,
        "h" => Status::Holding,
        "c" => Status::Charged,
        other => panic!("bad status {other}"),
    }
}

/// Distance in units in the last place between two finite f64 of the same sign.
fn ulps(a: f64, b: f64) -> u64 {
    assert!(
        a.is_finite() && b.is_finite() && (a >= 0.0) == (b >= 0.0),
        "ulps({a}, {b})"
    );
    (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs()
}

fn header(key: &str) -> &'static str {
    fixture()
        .lines()
        .find_map(|l| {
            l.strip_prefix("# ")
                .and_then(|r| r.strip_prefix(key))
                .and_then(|r| r.strip_prefix('='))
        })
        .unwrap_or_else(|| panic!("fixture header {key} missing"))
}

#[test]
fn p_e1_fixture_is_pinned_to_elle_source() {
    assert_eq!(header("fixture_version"), "elle_conviction_v1");
    assert_eq!(header("elle_worker_commit"), PIN_COMMIT);
    assert_eq!(header("recovery_ts_sha256"), PIN_RECOVERY_SHA256);
    assert_eq!(header("conviction_ts_sha256"), PIN_CONVICTION_SHA256);
}

#[test]
fn p_e1_step_asymmetric_z_grid_is_bitwise() {
    let mut n = 0;
    for l in fixture().lines().filter(|l| l.starts_with("S ")) {
        let t: Vec<&str> = l.split_whitespace().collect();
        let dir = if t[2] == "s" {
            Dir::Strain
        } else {
            Dir::Recover
        };
        let got = step_asymmetric_z(f(t[1]), dir, f(t[3]));
        assert_eq!(got.to_bits(), f(t[4]).to_bits(), "grid line: {l}");
        n += 1;
    }
    assert_eq!(n, 408);
}

#[test]
fn p_e1_observe_cycle_and_replay_match_elle() {
    let (mut obs, mut steps, mut replays, mut nulls) = (0, 0, 0, 0);
    let mut k_hist = std::collections::BTreeMap::<u64, usize>::new();
    let mut seen = [0usize; 3];
    let (mut st, mut short, mut qty) = (fresh(0.0, 0.0), false, 0.0);
    let mut closes: Vec<(u64, f64)> = Vec::new();
    let mut replay: Option<Replay> = None;
    let mut ti = 0usize;
    for l in fixture()
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("S "))
    {
        let t: Vec<&str> = l.split_whitespace().collect();
        match t[0] {
            "P" => {
                short = t[2] == "S";
                qty = f(t[3]);
                let p0 = f(t[4]);
                st = fresh(p0, qty);
                closes = vec![(0, p0)];
            }
            "O" => {
                let price = f(t[2]);
                closes.push((closes.len() as u64, price));
                st = observe_cycle(&st, price, short);
                assert_eq!(st.conv.z.to_bits(), f(t[3]).to_bits(), "z: {l}");
                assert_eq!(st.conv.step, t[4].parse::<u64>().unwrap(), "step: {l}");
                assert_eq!(
                    st.conv.dev_scale.to_bits(),
                    f(t[5]).to_bits(),
                    "atr/dev_scale: {l}"
                );
                assert_eq!(
                    st.prev_price.to_bits(),
                    f(t[6]).to_bits(),
                    "prev_price: {l}"
                );
                let k = kappa_f64(st.conv.z);
                let du = ulps(k, f(t[7]));
                *k_hist.entry(du).or_default() += 1;
                assert!(
                    du <= KAPPA_ULP_BOUND,
                    "kappa beyond {KAPPA_ULP_BOUND} ulp: {l}"
                );
                let s = status_of(st.conv.z);
                assert_eq!(s, status(t[8]), "status: {l}");
                seen[s as usize] += 1;
                assert!(
                    ulps(target_fraction(k), f(t[9])) <= KAPPA_ULP_BOUND,
                    "target fraction: {l}"
                );
                // Unconditional since Amendment A2: no trim may differ, whatever the kappa ulps.
                assert_eq!(
                    trim_qty(qty, st.entry_qty, k).to_bits(),
                    f(t[10]).to_bits(),
                    "trim: {l}"
                );
                obs += 1;
            }
            "R" => {
                replay = replay_bars(short, &closes, qty);
                ti = 0;
                if t[2] == "null" {
                    assert!(replay.is_none(), "replay should be null: {l}");
                    nulls += 1;
                    continue;
                }
                let r = replay
                    .as_ref()
                    .unwrap_or_else(|| panic!("replay unexpectedly null: {l}"));
                assert_eq!(r.bars, t[2].parse::<u64>().unwrap(), "bars: {l}");
                assert!(
                    ulps(r.final_k, f(t[3])) <= KAPPA_ULP_BOUND,
                    "final kappa: {l}"
                );
                assert!(ulps(r.min_k, f(t[4])) <= KAPPA_ULP_BOUND, "min kappa: {l}");
                assert_eq!(r.min_s, status(t[5]), "min status: {l}");
                assert_eq!(r.ever_strained, t[6] == "1", "ever strained: {l}");
                assert_eq!(
                    r.max_trim_fraction.to_bits(),
                    f(t[7]).to_bits(),
                    "max trim fraction: {l}"
                );
                assert_eq!(
                    r.total_trimmed.to_bits(),
                    f(t[8]).to_bits(),
                    "total trimmed: {l}"
                );
                replays += 1;
            }
            "T" => {
                let r = replay.as_ref().expect("T line without a replay");
                let s = &r.trajectory[ti];
                ti += 1;
                assert_eq!(s.d, t[2].parse::<u64>().unwrap(), "bar index: {l}");
                assert_eq!(s.c.to_bits(), f(t[3]).to_bits(), "close: {l}");
                assert!(ulps(s.k, f(t[4])) <= KAPPA_ULP_BOUND, "replay kappa: {l}");
                assert_eq!(s.s, status(t[5]), "replay status: {l}");
                assert!(
                    ulps(s.tf, f(t[6])) <= KAPPA_ULP_BOUND,
                    "replay target fraction: {l}"
                );
                assert_eq!(s.trim.to_bits(), f(t[7]).to_bits(), "replay trim: {l}");
                steps += 1;
            }
            other => panic!("unknown fixture record {other}"),
        }
    }
    println!(
        "P-E1: {obs} observeCycle steps, {replays} replays ({nulls} null), {steps} replay bars; \
         statuses strained/holding/charged = {seen:?}; kappa ulp histogram vs Elle = {k_hist:?}"
    );
    assert_eq!((obs, replays, nulls, steps), (18_310, 1_196, 4, 17_775));
    assert!(
        seen.iter().all(|&n| n > 0),
        "every status must be exercised: {seen:?}"
    );
}

/// Amendment A2 root-cause anchor. V8 recorded `exp(-z) = 0x3FF73E9EE14A3D52` and
/// kappa `0x3FDA17BEB90D5AAB` for this z (fixture path 7, step 15). Rust's libm may round `exp`
/// differently by 1 ulp; the 2-ulp kappa bound must cover exactly that, on any platform.
#[test]
fn p_e1_a2_root_cause_is_a_one_ulp_exp_difference() {
    let z = f64::from_bits(0xBFD7_E72C_1736_45AC);
    let v8_exp = f64::from_bits(0x3FF7_3E9E_E14A_3D52);
    let v8_kappa = f64::from_bits(0x3FDA_17BE_B90D_5AAB);
    let rust_exp = (-z).exp();
    let rust_kappa = kappa_f64(z);
    println!(
        "P-E1/A2: exp V8 {:016X} Rust {:016X}; kappa Elle {:016X} Rust {:016X}",
        v8_exp.to_bits(),
        rust_exp.to_bits(),
        v8_kappa.to_bits(),
        rust_kappa.to_bits()
    );
    assert!(
        ulps(rust_exp, v8_exp) <= 1,
        "exp differs by more than 1 ulp"
    );
    assert!(ulps(rust_kappa, v8_kappa) <= KAPPA_ULP_BOUND);
    // The gap is entirely from exp: feeding V8's exp through the same Rust arithmetic gives Elle's kappa.
    assert_eq!((1.0 / (1.0 + v8_exp)).to_bits(), v8_kappa.to_bits());
}
