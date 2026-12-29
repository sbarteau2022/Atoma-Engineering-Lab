//! Every unit against NIST's own figures, written here from its tables and
//! not from the crate's.
//!
//! Provenance: written in this repository (2026-12-29, crate audit of
//! om-calc). The sources, read 2026-12-29:
//!
//! - B.8: NIST SP 811 (2008), appendix B.8, "Factors for units listed
//!   alphabetically". It prints seven figures, and in bold the factors that
//!   are exact.
//! - T5, T6: the same guide, the SI prefixes (table 5) and the units accepted
//!   for use with the SI (table 6): all exact.
//! - SI: the derived units of the SI (the volt is W/A, the ohm V/A).
//! - F9: the guide's footnote 9: the International Table Btu is exactly
//!   1.055 055 852 62 kJ.
//!
//! One factor is not B.8's: its acre is that of the U.S. survey foot
//! (4 046.873 m2), which NIST withdrew at the end of 2022. The acre here is
//! 43 560 square feet of the international foot, 0.3048 m.

use om_calc::units::parse_unit;
use om_calc::Rat;

/// A unit, NIST's factor, and what one of it is in base units. A factor that
/// starts `=` is exact; else it holds to the figures it is written with.
const NIST: &[(&str, &str, &str)] = &[
    // No unit at all, and the hundredth.
    ("", "=1", ""),
    ("1", "=1", ""),
    ("ratio", "=1", ""),
    ("dimensionless", "=1", ""),
    ("pct", "=1e-2", ""),
    ("%", "=1e-2", ""),
    // Length, area, volume (B.8, T5, T6).
    ("m", "=1", "m"),
    ("mm", "=1e-3", "m"),
    ("cm", "=1e-2", "m"),
    ("um", "=1e-6", "m"),
    ("km", "=1e3", "m"),
    ("ft", "=3.048e-1", "m"),
    ("in", "=2.54e-2", "m"),
    ("yd", "=9.144e-1", "m"),
    ("mi", "=1.609344e3", "m"),
    ("sf", "=9.290304e-2", "m^2"),
    ("sy", "8.361274e-1", "m^2"),
    ("cf", "2.831685e-2", "m^3"),
    ("cy", "7.645549e-1", "m^3"),
    ("acre", "4.046856e3", "m^2"),
    ("ha", "=1e4", "m^2"),
    ("gal", "3.785412e-3", "m^3"),
    ("L", "=1e-3", "m^3"),
    // Time and rates (T6, B.8).
    ("s", "=1", "s"),
    ("ms", "=1e-3", "s"),
    ("Hz", "=1", "s^-1"),
    ("min", "=60", "s"),
    ("hr", "=3600", "s"),
    ("day", "=86400", "s"),
    ("gpm", "6.309020e-5", "m^3/s"),
    ("cfm", "4.719474e-4", "m^3/s"),
    ("cfs", "2.831685e-2", "m^3/s"),
    ("fps", "=3.048e-1", "m/s"),
    ("mph", "=4.4704e-1", "m/s"),
    // Mass, temperature, angle.
    ("g", "=1e-3", "kg"),
    ("t", "=1e3", "kg"),
    ("tonne", "=1e3", "kg"),
    ("kg", "=1", "kg"),
    ("lbm", "4.535924e-1", "kg"),
    ("K", "=1", "K"),
    ("rad", "=1", ""),
    ("deg", "1.745329e-2", ""),
    // Force and force per length.
    ("N", "=1", "kg*m/s^2"),
    ("kN", "=1e3", "kg*m/s^2"),
    ("MN", "=1e6", "kg*m/s^2"),
    ("lb", "4.448222", "kg*m/s^2"),
    ("lbf", "4.448222", "kg*m/s^2"),
    ("kip", "4.448222e3", "kg*m/s^2"),
    ("plf", "1.459390e1", "kg/s^2"),
    ("klf", "1.459390e4", "kg/s^2"),
    // Pressure, and weight per volume.
    ("Pa", "=1", "kg/m/s^2"),
    ("kPa", "=1e3", "kg/m/s^2"),
    ("MPa", "=1e6", "kg/m/s^2"),
    ("GPa", "=1e9", "kg/m/s^2"),
    ("bar", "=1e5", "kg/m/s^2"),
    ("atm", "=1.01325e5", "kg/m/s^2"),
    ("psf", "4.788026e1", "kg/m/s^2"),
    ("ksf", "4.788026e4", "kg/m/s^2"),
    ("psi", "6.894757e3", "kg/m/s^2"),
    ("ksi", "6.894757e6", "kg/m/s^2"),
    // lbf/ft3: a pound per cubic foot (16.01846 kg/m3) under g.
    ("pcf", "1.570875e2", "kg/m^2/s^2"),
    // Power and energy.
    ("W", "=1", "kg*m^2/s^3"),
    ("VA", "=1", "kg*m^2/s^3"),
    ("var", "=1", "kg*m^2/s^3"),
    ("kW", "=1e3", "kg*m^2/s^3"),
    ("kVA", "=1e3", "kg*m^2/s^3"),
    ("kvar", "=1e3", "kg*m^2/s^3"),
    ("MW", "=1e6", "kg*m^2/s^3"),
    ("MVA", "=1e6", "kg*m^2/s^3"),
    ("Mvar", "=1e6", "kg*m^2/s^3"),
    ("hp", "7.456999e2", "kg*m^2/s^3"),
    ("Btu", "=1.05505585262e3", "kg*m^2/s^2"),
    ("J", "=1", "kg*m^2/s^2"),
    ("kJ", "=1e3", "kg*m^2/s^2"),
    ("MJ", "=1e6", "kg*m^2/s^2"),
    ("Wh", "=3.6e3", "kg*m^2/s^2"),
    ("kWh", "=3.6e6", "kg*m^2/s^2"),
    ("MWh", "=3.6e9", "kg*m^2/s^2"),
    // Electricity (SI).
    ("A", "=1", "A"),
    ("mA", "=1e-3", "A"),
    ("kA", "=1e3", "A"),
    ("V", "=1", "kg*m^2/s^3/A"),
    ("kV", "=1e3", "kg*m^2/s^3/A"),
    ("ohm", "=1", "kg*m^2/s^3/A^2"),
];

#[test]
fn every_factor_is_nists() {
    for (unit, factor, base) in NIST {
        let (scale, dims) = parse_unit(unit).unwrap();
        assert_eq!(dims, parse_unit(base).unwrap().1, "{unit}: its base units");
        if let Some(exact) = factor.strip_prefix('=') {
            assert_eq!(scale, Rat::parse(exact).unwrap(), "{unit}");
        } else {
            let figures = factor
                .split('e')
                .next()
                .unwrap()
                .chars()
                .filter(char::is_ascii_digit)
                .count();
            let near = scale.round_sig(u32::try_from(figures).unwrap()).unwrap();
            assert_eq!(near, Rat::parse(factor).unwrap(), "{unit}");
        }
    }
}
