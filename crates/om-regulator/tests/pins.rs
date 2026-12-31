//! Pins that tie the carried law to its frozen definition and to the
//! integer control path.
//!
//! Provenance: written in this repository (first added in commit d3adf79,
//! 2026-12-13, "Regulator: typed events, sealed chained receipts, replay,
//! free-energy verdict").

use om_regulator::fixed::{status_q, z_q, CHARGED_Z_Q, STRAINED_Z_Q};
use om_regulator::ir::regulator::{
    ConvDef, ConvState, Mode, SpecState, ThrottleRule, Z_LOWER, Z_UPPER,
};
use om_regulator::law::{
    status_of, Status, ASYM_Z_MAX, CHARGED_Z, CONSTANTS_DIGEST_HEX, CONVICTION_ATR_N, CONV_DEF,
    PHI, STRAINED_Z,
};
use om_regulator::observe::{observe_return_detail, WILDER_WINDOW};
use om_regulator::operator::reading_of;
use sha2::{Digest, Sha256};

#[test]
fn the_wilder_window_the_observer_uses_is_the_frozen_constant() {
    // The digest text names CONVICTION_ATR_N and TRIM_MIN_FRACTION and nothing
    // reads them; the observer's window is a separate constant, pinned equal.
    assert_eq!(WILDER_WINDOW, CONVICTION_ATR_N);
    assert_eq!(WILDER_WINDOW, 22.0);
}

#[test]
fn the_frozen_definition_tag_and_digest_are_unchanged() {
    assert_eq!(CONV_DEF, "asym_logodds_v1");
    assert_eq!(ConvDef::AsymLogOddsV1.tag(), 1);
    let digest = Sha256::digest(om_regulator::law::canonical_constants().as_bytes());
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(hex, CONSTANTS_DIGEST_HEX);
    // Frozen constants by value.
    assert_eq!(ASYM_Z_MAX, 3.0);
    assert_eq!(STRAINED_Z, -1.5);
    // By bits: the nearest f64 to the golden ratio. A decimal literal here is
    // rejected by newer toolchains as an approximated constant.
    assert_eq!(PHI.to_bits(), 0x3FF9_E377_9B97_F4A8);
}

#[test]
fn the_open_interval_of_z_is_the_laws_own_bound() {
    // z's bound: -ASYM_Z_MAX below, ASYM_Z_MAX / phi^2 above.
    assert_eq!(Z_LOWER, -ASYM_Z_MAX);
    let upper = ASYM_Z_MAX / (PHI * PHI);
    assert!(
        (Z_UPPER - upper).abs() <= f64::EPSILON * 2.0,
        "{Z_UPPER} vs {upper}"
    );
    const { assert!(CHARGED_Z < Z_UPPER) };
    assert!(ConvState::new(Z_LOWER, 0, 0.0).is_err());
    assert!(ConvState::new(Z_UPPER, 0, 0.0).is_err());
    assert!(ConvState::new(f64::NAN, 0, 0.0).is_err());
    assert!(ConvState::new(f64::from_bits(Z_UPPER.to_bits() - 1), 0, 0.0).is_ok());
    assert!(ConvState::new(f64::from_bits(Z_LOWER.to_bits() - 1), 0, 0.0).is_ok());
    let m = ConvState::new(0.0, 0, -0.0).unwrap_err().to_string();
    assert!(m.contains("regulator."), "{m}");
}

#[test]
fn the_status_the_regulator_reads_is_the_integer_one() {
    // At z just below -1.5 by less than half a Q32.31 step, f64 says
    // Strained and the integer path says Holding. Control reads the integer.
    let z = STRAINED_Z - 1.0e-11;
    assert_eq!(status_of(z), Status::Strained);
    assert_eq!(z_q(z), STRAINED_Z_Q);
    assert_eq!(status_q(z_q(z)), Status::Holding);
    let st = SpecState::new(ConvState::new(z, 3, 0.1).unwrap(), Some(0.5)).unwrap();
    let bases = om_regulator::ir::regulator::Bases::new(16, 4).unwrap();
    assert_eq!(reading_of(bases, &st).status, Status::Holding);
    // The same at the charged threshold.
    let zc = CHARGED_Z + 1.0e-11;
    assert_eq!(status_of(zc), Status::Charged);
    assert_eq!(z_q(zc), CHARGED_Z_Q);
    assert_eq!(status_q(z_q(zc)), Status::Holding);
}

#[test]
fn a_non_finite_return_is_refused_by_the_library() {
    // 23 of the fixture's 1,200 paths start from a NaN price (see
    // elle_parity.rs, which reproduces the source's arithmetic on them in the
    // test adapter). The library refuses instead of poisoning the state.
    let st = ConvState::new(0.0, 0, 0.0).unwrap();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let m = observe_return_detail(&st, bad, false)
            .unwrap_err()
            .to_string();
        assert!(
            m.contains("regulator.observe") && m.contains("not a finite"),
            "{m}"
        );
    }
    assert!(observe_return_detail(&st, 0.01, false).is_ok());
}

#[test]
fn the_closed_enums_have_distinct_nonzero_tags() {
    let modes = [Mode::Off, Mode::Shadow, Mode::Acting];
    let rules = [ThrottleRule::StrainedBand, ThrottleRule::Proportional];
    let mut tags: Vec<u8> = modes.iter().map(|m| m.tag()).collect();
    tags.sort_unstable();
    tags.dedup();
    assert_eq!(tags.len(), 3);
    assert!(tags.iter().all(|&t| t != 0));
    assert_ne!(rules[0].tag(), rules[1].tag());
}
