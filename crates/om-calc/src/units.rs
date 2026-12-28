//! Units and quantities: a value in SI with the powers of its base units.
//!
//! Provenance: written in this repository (packet CALC-1, 2026-12-25). The
//! table is the one of `crates/om-ple/bench/calc.py` (PR 230), whose exact
//! definitions are NIST SP 811 appendix B.8: the foot is 0.3048 m, the pound
//! of mass 0.45359237 kg, standard gravity 9.80665 m/s^2, the US gallon 231
//! cubic inches. `lb` is the pound-force, `lbm` the pound of mass.
//!
//! A power is held times [`PART`], so square and cube roots of a unit keep
//! whole numbers. A unit name not in the table is a unit of its own kind,
//! written `[name]`, which never cancels against another.

use crate::num::{refuse, Rat, Refused};
use std::collections::BTreeMap;

/// A power of 1 is held as this, so 1/2, 1/3, 1/4 and 1/5 stay whole.
pub const PART: i64 = 60;

/// Powers of the base units, times [`PART`]; no zero powers.
pub type Dims = BTreeMap<String, i64>;

/// A value in SI, its units, and whether it is exact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Quantity {
    /// The value in SI base units.
    pub si: Rat,
    /// Power of each base unit, scaled by [`PART`]; zero powers are absent.
    pub dims: Dims,
    /// False once any step was not exact.
    pub exact: bool,
}

fn dims(pairs: &[(&str, i64)]) -> Dims {
    pairs
        .iter()
        .filter(|(_, p)| *p != 0)
        .map(|(u, p)| (u.to_string(), p * PART))
        .collect()
}

/// The words of a unit's powers, as `kg m^-1 s^-2`.
pub fn dims_text(d: &Dims) -> String {
    if d.is_empty() {
        return "none".to_string();
    }
    d.iter()
        .map(|(u, p)| match (p % PART, p / PART) {
            (0, 1) => u.clone(),
            (0, k) => format!("{u}^{k}"),
            _ => format!("{u}^({p}/{PART})"),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

impl Quantity {
    /// An exact value with no unit.
    pub fn plain(si: Rat) -> Quantity {
        Quantity {
            si,
            dims: Dims::new(),
            exact: true,
        }
    }

    /// Refuses when the two units differ; `what` names the operation in the
    /// message.
    pub fn like(&self, o: &Quantity, what: &str) -> Result<(), Refused> {
        if self.dims != o.dims {
            return refuse(format!(
                "units do not agree in {what}: {} and {}",
                dims_text(&self.dims),
                dims_text(&o.dims)
            ));
        }
        Ok(())
    }

    /// The product (`sign` 1) or quotient (`sign` -1).
    pub fn times(&self, o: &Quantity, sign: i64) -> Result<Quantity, Refused> {
        let mut d = self.dims.clone();
        for (u, p) in &o.dims {
            *d.entry(u.clone()).or_insert(0) += sign * p;
        }
        d.retain(|_, p| *p != 0);
        let si = if sign > 0 {
            self.si.mul(&o.si)?
        } else {
            self.si.div(&o.si)?
        };
        Ok(Quantity {
            si,
            dims: d,
            exact: self.exact && o.exact,
        })
    }

    /// The units raised to `num/den`; refused where a power stops being whole.
    pub fn dims_pow(&self, num: i64, den: i64) -> Result<Dims, Refused> {
        let mut out = Dims::new();
        for (u, p) in &self.dims {
            let q = p * num;
            if q % den != 0 {
                return refuse(format!(
                    "the unit {} cannot be raised to {num}/{den}",
                    dims_text(&self.dims)
                ));
            }
            out.insert(u.clone(), q / den);
        }
        out.retain(|_, p| *p != 0);
        Ok(out)
    }
}

/// The scale to SI and the powers of one unit name.
fn unit(name: &str) -> Result<(Rat, Dims), Refused> {
    let ft = Rat::parse("0.3048")?;
    let inch = ft.div(&Rat::int(12))?;
    let lbm = Rat::parse("0.45359237")?;
    let g = Rat::parse("9.80665")?;
    let lbf = lbm.mul(&g)?;
    let gal = inch.powi(3)?.mul(&Rat::int(231))?;
    let k = Rat::int;
    let length = dims(&[("m", 1)]);
    let force = dims(&[("kg", 1), ("m", 1), ("s", -2)]);
    let stress = dims(&[("kg", 1), ("m", -1), ("s", -2)]);
    let power = dims(&[("kg", 1), ("m", 2), ("s", -3)]);
    let energy = dims(&[("kg", 1), ("m", 2), ("s", -2)]);
    let flow = dims(&[("m", 3), ("s", -1)]);
    Ok(match name {
        "" | "1" | "ratio" | "dimensionless" => (k(1), Dims::new()),
        "pct" | "%" => (Rat::ratio(1, 100), Dims::new()),
        "m" => (k(1), length),
        "mm" => (Rat::ratio(1, 1000), length),
        "cm" => (Rat::ratio(1, 100), length),
        "um" => (Rat::ratio(1, 1_000_000), length),
        "km" => (k(1000), length),
        "ft" => (ft, length),
        "in" => (inch, length),
        "yd" => (ft.mul(&k(3))?, length),
        "mi" => (ft.mul(&k(5280))?, length),
        "sf" => (ft.powi(2)?, dims(&[("m", 2)])),
        "sy" => (ft.powi(2)?.mul(&k(9))?, dims(&[("m", 2)])),
        "cf" => (ft.powi(3)?, dims(&[("m", 3)])),
        "cy" => (ft.powi(3)?.mul(&k(27))?, dims(&[("m", 3)])),
        "acre" => (ft.powi(2)?.mul(&k(43560))?, dims(&[("m", 2)])),
        "ha" => (k(10_000), dims(&[("m", 2)])),
        "gal" => (gal, dims(&[("m", 3)])),
        "L" => (Rat::ratio(1, 1000), dims(&[("m", 3)])),
        "s" => (k(1), dims(&[("s", 1)])),
        "ms" => (Rat::ratio(1, 1000), dims(&[("s", 1)])),
        "Hz" => (k(1), dims(&[("s", -1)])),
        "min" => (k(60), dims(&[("s", 1)])),
        "hr" => (k(3600), dims(&[("s", 1)])),
        "day" => (k(86400), dims(&[("s", 1)])),
        "gpm" => (gal.div(&k(60))?, flow),
        "cfm" => (ft.powi(3)?.div(&k(60))?, flow),
        "cfs" => (ft.powi(3)?, flow),
        "fps" => (ft, dims(&[("m", 1), ("s", -1)])),
        "mph" => (
            ft.mul(&k(5280))?.div(&k(3600))?,
            dims(&[("m", 1), ("s", -1)]),
        ),
        "g" => (Rat::ratio(1, 1000), dims(&[("kg", 1)])),
        "t" | "tonne" => (k(1000), dims(&[("kg", 1)])),
        "K" => (k(1), dims(&[("K", 1)])),
        "kg" => (k(1), dims(&[("kg", 1)])),
        "lbm" => (lbm, dims(&[("kg", 1)])),
        "rad" => (k(1), Dims::new()),
        "deg" => (crate::num::pi()?.div(&k(180))?, Dims::new()),
        "N" => (k(1), force),
        "kN" => (k(1000), force),
        "lb" | "lbf" => (lbf, force),
        "kip" => (lbf.mul(&k(1000))?, force),
        "plf" => (lbf.div(&ft)?, dims(&[("kg", 1), ("s", -2)])),
        "klf" => (
            lbf.mul(&k(1000))?.div(&ft)?,
            dims(&[("kg", 1), ("s", -2)]),
        ),
        "MN" => (k(1_000_000), force),
        "bar" => (k(100_000), stress),
        "atm" => (k(101_325), stress),
        "ksf" => (lbf.mul(&k(1000))?.div(&ft.powi(2)?)?, stress),
        "Pa" => (k(1), stress),
        "kPa" => (k(1000), stress),
        "MPa" => (k(1_000_000), stress),
        "GPa" => (k(1_000_000_000), stress),
        "psf" => (lbf.div(&ft.powi(2)?)?, stress),
        "psi" => (lbf.div(&inch.powi(2)?)?, stress),
        "ksi" => (lbf.mul(&k(1000))?.div(&inch.powi(2)?)?, stress),
        "pcf" => (
            lbf.div(&ft.powi(3)?)?,
            dims(&[("kg", 1), ("m", -2), ("s", -2)]),
        ),
        "W" | "VA" | "var" => (k(1), power),
        "kW" | "kVA" | "kvar" => (k(1000), power),
        "MW" | "MVA" | "Mvar" => (k(1_000_000), power),
        // 550 ft lbf/s, the mechanical horsepower.
        "hp" => (lbf.mul(&ft)?.mul(&k(550))?, power),
        // The International Table Btu: exactly 1055.05585262 J.
        "Btu" => (Rat::parse("1055.05585262")?, energy),
        "kJ" => (k(1000), energy),
        "MJ" => (k(1_000_000), energy),
        "Wh" => (k(3600), energy),
        "MWh" => (k(3_600_000_000), energy),
        "J" => (k(1), dims(&[("kg", 1), ("m", 2), ("s", -2)])),
        "kWh" => (k(3_600_000), dims(&[("kg", 1), ("m", 2), ("s", -2)])),
        "A" => (k(1), dims(&[("A", 1)])),
        "mA" => (Rat::ratio(1, 1000), dims(&[("A", 1)])),
        "kA" => (k(1000), dims(&[("A", 1)])),
        "V" => (k(1), dims(&[("kg", 1), ("m", 2), ("s", -3), ("A", -1)])),
        "kV" => (k(1000), dims(&[("kg", 1), ("m", 2), ("s", -3), ("A", -1)])),
        "ohm" => (k(1), dims(&[("kg", 1), ("m", 2), ("s", -3), ("A", -2)])),
        // Scales with a zero of their own: no factor carries them.
        "degC" | "degF" | "\u{b0}C" | "\u{b0}F" => {
            return refuse(format!(
                "{name} has its own zero: give a temperature in K, and a difference in K too"
            ))
        }
        "C" | "F" => {
            return refuse(format!(
                "{name} can be read two ways: give a temperature in K, a charge as A*s, a capacitance as A*s/V"
            ))
        }
        "ton" | "tons" => {
            return refuse(
                "which ton? write 2000 lbf or 2000 lbm for the short ton, t for 1000 kg",
            )
        }
        other => match unsigned_power(other) {
            Some((base, power)) => {
                let (scale, dims) = unit(base)?;
                let dims = dims.into_iter().map(|(u, p)| (u, p * power)).collect();
                (scale.powi(power)?, dims)
            }
            None => (k(1), dims(&[(&format!("[{other}]"), 1)])),
        },
    })
}

/// `m3` and `s2` as they are often written: a known unit and a power of 2 to
/// 9. A name that only ends in a digit is no power.
fn unsigned_power(name: &str) -> Option<(&str, i64)> {
    let power = i64::from(name.chars().next_back()?.to_digit(10)?);
    let base = &name[..name.len() - 1];
    let letters = !base.is_empty() && base.chars().all(char::is_alphabetic);
    let known = letters && unit(base).is_ok_and(|(_, d)| !d.keys().any(|u| u.starts_with('[')));
    (power >= 2 && known).then_some((base, power))
}

/// The names in a unit that are not in the table, each a kind of its own.
pub fn strange(text: &str) -> Result<Vec<String>, Refused> {
    let names = parse_unit(text)?.1.into_keys();
    Ok(names
        .filter_map(|n| Some(n.strip_prefix('[')?.strip_suffix(']')?.to_string()))
        .collect())
}

/// Reads `lb/ft`, `kip*ft`, `ft^2`, `units/day`: the scale to SI and the
/// powers. As `calc.py` reads it, a `/` divides by the one name after it
/// only: `kg/m*s` is kg s / m; write `kg/m/s` for kg / (m s).
pub fn parse_unit(text: &str) -> Result<(Rat, Dims), Refused> {
    let mut scale = Rat::int(1);
    let mut out = Dims::new();
    let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.is_empty() {
        return Ok((scale, out));
    }
    let mut sign = 1i64;
    let mut token = String::new();
    for ch in compact.chars().chain(std::iter::once('\0')) {
        if !matches!(ch, '*' | '/' | '\0') {
            token.push(ch);
            continue;
        }
        let (name, power) = match token.split_once('^') {
            Some((n, p)) => (
                n,
                p.parse::<i64>()
                    .map_err(|_| Refused(format!("the unit {text:?} cannot be read")))?,
            ),
            None => (token.as_str(), 1),
        };
        if name.is_empty() {
            return refuse(format!("the unit {text:?} cannot be read"));
        }
        let (k, d) = unit(name)?;
        scale = scale.mul(&k.powi(sign * power)?)?;
        for (u, p) in d {
            *out.entry(u).or_insert(0) += sign * power * p;
        }
        sign = if ch == '/' { -1 } else { 1 };
        token.clear();
    }
    out.retain(|_, p| *p != 0);
    Ok((scale, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_definitions_convert_exactly() {
        let (inch, _) = parse_unit("in").unwrap();
        assert_eq!(
            inch.mul(&Rat::int(12)).unwrap(),
            Rat::parse("0.3048").unwrap()
        );
        let (psi, d) = parse_unit("psi").unwrap();
        assert_eq!(d, parse_unit("Pa").unwrap().1);
        let (ksi, _) = parse_unit("ksi").unwrap();
        assert_eq!(psi.mul(&Rat::int(1000)).unwrap(), ksi);
        assert_eq!(
            parse_unit("kip*ft").unwrap().1,
            parse_unit("N*m").unwrap().1
        );
        assert_eq!(parse_unit("kWh").unwrap().0, parse_unit("kW*hr").unwrap().0);
    }

    #[test]
    fn a_name_not_in_the_table_is_its_own_kind() {
        let (_, d) = parse_unit("units/day").unwrap();
        assert_eq!(dims_text(&d), "[units] s^-1");
        assert!(parse_unit("ft^x").is_err());
        assert!(parse_unit("/ft").is_err());
    }

    #[test]
    fn a_power_may_be_written_without_its_sign_and_a_pure_number_by_name() {
        for (plain, signed) in [("kN/m3", "kN/m^3"), ("m/s2", "m/s^2"), ("cm4", "cm^4")] {
            assert_eq!(parse_unit(plain).unwrap(), parse_unit(signed).unwrap());
            assert!(strange(plain).unwrap().is_empty());
        }
        assert_eq!(
            parse_unit("dimensionless").unwrap(),
            parse_unit("").unwrap()
        );
        // Only of a unit that is known, and only a power.
        for kind in ["PM10", "pipe2", "m1", "m0"] {
            assert_eq!(strange(kind).unwrap(), [kind], "{kind}");
        }
    }

    #[test]
    fn roots_of_units_stay_whole_or_are_refused() {
        let q = Quantity {
            si: Rat::int(4),
            dims: parse_unit("m^2").unwrap().1,
            exact: true,
        };
        assert_eq!(dims_text(&q.dims_pow(1, 2).unwrap()), "m");
        let m = Quantity {
            si: Rat::int(1),
            dims: parse_unit("m").unwrap().1,
            exact: true,
        };
        assert_eq!(dims_text(&m.dims_pow(1, 2).unwrap()), "m^(30/60)");
        assert!(m.dims_pow(1, 7).is_err());
    }
}
