//! A tool call's typed arguments checked against the tool's typed parameters
//! (packet HAR-OFFER): the one check the loop applies before any executor is
//! asked, and the one check a plan applies to a parameter's default.
//!
//! Provenance: written in this repository (packet HAR-OFFER, 2026-12-20). No
//! source is carried. Nothing here is JSON: the edge decoded the arguments
//! into [`ArgValue`]s; this module reads only those and the declarations.
//!
//! # Numbers
//!
//! A number that is not an integer of `i64` is held as the text the model
//! wrote ([`ArgValue::Num`]), never as a float, because a record must
//! replay bit for bit and the forwarded arguments keep that same text
//! (`om_harness_mcp::json::canonical` writes a number exactly as written):
//! a float would round `0.1`, turn `1e400` into infinity and `-0.0` into a
//! sign the text may not have had, and its printing differs between
//! languages. So the one canonical byte form of a validated number is its
//! own text, and two texts that mean one value (`1.0`, `1`, `10e-1`) stay
//! two texts in the record, as they do on the wire.
//!
//! A number text is accepted when it is JSON number grammar
//! (`-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?`), at most
//! [`MAX_NUMBER_BYTES`] bytes, with at most [`MAX_EXPONENT_DIGITS`]
//! significant exponent digits. Bounds compare exactly: both sides are read
//! to a sign, their significant digits and the position of the first one,
//! with no rounding anywhere (`-0` equals `0`). NaN and the infinities are
//! not JSON and cannot reach here as numbers.
//!
//! # Order
//!
//! Members are checked in the order given (the edge gives them strictly
//! ascending by name), each fully before the next, then each required
//! member that is absent, in declaration order: the refusal names the first
//! fault. A list is checked for its item count before its items. The path of
//! a fault is the parameter's name, then `.name` for an object member and
//! `[i]` for a list item (`points[2].x`); a fault inside an unchecked
//! object is named at the unchecked object.

use crate::ir::harness_loop::{ArgValue, ParamDecl, ParamType, SchemaWhy};
use std::cmp::Ordering;

/// Longest number text a value or a bound may be, in bytes.
pub const MAX_NUMBER_BYTES: usize = 64;
/// Most significant digits of a number's exponent (so `|exponent| <=
/// 999_999`): beyond every finite IEEE-754 double by far, and small enough
/// that the exact comparison works in `i64`.
pub const MAX_EXPONENT_DIGITS: usize = 6;
/// Deepest nesting inside an unchecked object, the object itself counted
/// as 1.
pub const MAX_UNCHECKED_DEPTH: usize = 8;
/// Most values inside an unchecked object, every list, map and scalar
/// counted, the object itself included.
pub const MAX_UNCHECKED_VALUES: usize = 4096;

/// A JSON number read exactly: `negative`, the significant `digits` (ASCII,
/// no leading or trailing zero; empty for zero) and `point`, the power of
/// ten of the place just above the first digit, so the value is
/// `0.d1 d2 ... * 10^point`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decimal {
    negative: bool,
    digits: Vec<u8>,
    point: i64,
}

/// True when `text` is JSON number grammar, of any length.
pub fn is_number_grammar(text: &[u8]) -> bool {
    split_number(text).is_some()
}

/// The pieces of a JSON number text, as written.
struct NumberParts<'a> {
    negative: bool,
    int: &'a [u8],
    frac: &'a [u8],
    exp_negative: bool,
    exp: &'a [u8],
}

/// The sign, the integer digits, the fraction digits, the exponent sign and
/// the exponent digits of a JSON number text; `None` if it is not one.
fn split_number(text: &[u8]) -> Option<NumberParts<'_>> {
    let mut i = 0;
    let negative = text.first() == Some(&b'-');
    if negative {
        i += 1;
    }
    let int_start = i;
    match text.get(i) {
        Some(b'0') => i += 1,
        Some(b'1'..=b'9') => {
            while matches!(text.get(i), Some(b'0'..=b'9')) {
                i += 1;
            }
        }
        _ => return None,
    }
    let int = &text[int_start..i];
    let mut frac: &[u8] = &[];
    if text.get(i) == Some(&b'.') {
        i += 1;
        let start = i;
        while matches!(text.get(i), Some(b'0'..=b'9')) {
            i += 1;
        }
        if i == start {
            return None;
        }
        frac = &text[start..i];
    }
    let mut exp_negative = false;
    let mut exp: &[u8] = &[];
    if matches!(text.get(i), Some(b'e' | b'E')) {
        i += 1;
        match text.get(i) {
            Some(b'-') => {
                exp_negative = true;
                i += 1;
            }
            Some(b'+') => i += 1,
            _ => {}
        }
        let start = i;
        while matches!(text.get(i), Some(b'0'..=b'9')) {
            i += 1;
        }
        if i == start {
            return None;
        }
        exp = &text[start..i];
    }
    if i != text.len() {
        return None;
    }
    Some(NumberParts {
        negative,
        int,
        frac,
        exp_negative,
        exp,
    })
}

/// `text` read exactly, or `None` when it is not JSON number grammar, is
/// longer than [`MAX_NUMBER_BYTES`] or has more than
/// [`MAX_EXPONENT_DIGITS`] significant exponent digits.
pub fn read_number(text: &[u8]) -> Option<Decimal> {
    if text.len() > MAX_NUMBER_BYTES {
        return None;
    }
    let NumberParts {
        negative,
        int,
        frac,
        exp_negative,
        exp,
    } = split_number(text)?;
    let exp = {
        let first = exp.iter().position(|d| *d != b'0').unwrap_or(exp.len());
        let significant = &exp[first..];
        if significant.len() > MAX_EXPONENT_DIGITS {
            return None;
        }
        let mut n: i64 = 0;
        for d in significant {
            n = n * 10 + i64::from(d - b'0');
        }
        if exp_negative {
            -n
        } else {
            n
        }
    };
    let all: Vec<u8> = int.iter().chain(frac).copied().collect();
    let lead = all.iter().position(|d| *d != b'0');
    let Some(lead) = lead else {
        return Some(Decimal {
            negative: false,
            digits: Vec::new(),
            point: 0,
        });
    };
    let trail = all.iter().rposition(|d| *d != b'0').unwrap_or(lead);
    let digits = all[lead..=trail].to_vec();
    // The first significant digit sits `int.len() - lead` places left of
    // the decimal point before the exponent moves it.
    let point = int.len() as i64 - lead as i64 + exp;
    Some(Decimal {
        negative,
        digits,
        point,
    })
}

fn of_int(n: i64) -> Decimal {
    read_number(n.to_string().as_bytes()).expect("an i64 is a short JSON integer")
}

/// The exact order of two numbers.
pub fn compare(a: &Decimal, b: &Decimal) -> Ordering {
    let sign = |d: &Decimal| -> i8 {
        if d.digits.is_empty() {
            0
        } else if d.negative {
            -1
        } else {
            1
        }
    };
    match sign(a).cmp(&sign(b)) {
        Ordering::Equal => {}
        other => return other,
    }
    let magnitude = a.point.cmp(&b.point).then_with(|| a.digits.cmp(&b.digits));
    if sign(a) < 0 {
        magnitude.reverse()
    } else {
        magnitude
    }
}

/// The first way `value` breaks `ty`, with the path of the fault, or `Ok`.
/// `path` names `value` (a parameter's name, `points[2]`, ...).
pub fn check_value(
    ty: &ParamType,
    value: &ArgValue,
    path: &[u8],
) -> Result<(), (Vec<u8>, SchemaWhy)> {
    let fail = |why: SchemaWhy| Err((path.to_vec(), why));
    match (ty, value) {
        (ParamType::Str { max_bytes }, ArgValue::Str(s)) => {
            if s.len() > *max_bytes as usize {
                return fail(SchemaWhy::TooLong);
            }
            if std::str::from_utf8(s).is_err() {
                return fail(SchemaWhy::NotText);
            }
            Ok(())
        }
        (ParamType::Int { lo, hi }, ArgValue::Int(n)) => {
            if n < lo || n > hi {
                return fail(SchemaWhy::OutOfRange);
            }
            Ok(())
        }
        (ParamType::Bool, ArgValue::Bool(_)) => Ok(()),
        (ParamType::Number { min, max }, ArgValue::Int(i)) => in_bounds(of_int(*i), min, max, path),
        (ParamType::Number { min, max }, ArgValue::Num(text)) => match read_number(text) {
            Some(n) => in_bounds(n, min, max, path),
            None => fail(SchemaWhy::NumberForm),
        },
        (ParamType::StrEnum { values }, ArgValue::Str(s)) => {
            if values.iter().any(|v| v == s) {
                Ok(())
            } else {
                fail(SchemaWhy::NotListed)
            }
        }
        (ParamType::IntEnum { values }, ArgValue::Int(n)) => {
            if values.contains(n) {
                Ok(())
            } else {
                fail(SchemaWhy::NotListed)
            }
        }
        (
            ParamType::Array {
                items,
                min_items,
                max_items,
                ..
            },
            ArgValue::List(list),
        ) => {
            if list.len() > *max_items as usize {
                return fail(SchemaWhy::TooMany);
            }
            if list.len() < *min_items as usize {
                return fail(SchemaWhy::TooFew);
            }
            for (i, item) in list.iter().enumerate() {
                let mut child = path.to_vec();
                child.extend_from_slice(format!("[{i}]").as_bytes());
                check_value(items, item, &child)?;
            }
            Ok(())
        }
        (ParamType::Object { props }, ArgValue::Map(members)) => {
            check_members(props, members, path)
        }
        (ParamType::UncheckedObject, ArgValue::Map(_)) => {
            let mut count = 0usize;
            match unchecked(value, 1, &mut count) {
                Ok(()) => Ok(()),
                Err(why) => fail(why),
            }
        }
        _ => fail(SchemaWhy::WrongType),
    }
}

/// `n` against inclusive `min` and `max`. A bound that does not read is a
/// fault of the number's form: a plan's bounds are checked when it is made,
/// so only a hand-built declaration can have one.
fn in_bounds(
    n: Decimal,
    min: &Option<Vec<u8>>,
    max: &Option<Vec<u8>>,
    path: &[u8],
) -> Result<(), (Vec<u8>, SchemaWhy)> {
    for (bound, want) in [(min, Ordering::Less), (max, Ordering::Greater)] {
        let Some(bound) = bound else { continue };
        let Some(bound) = read_number(bound) else {
            return Err((path.to_vec(), SchemaWhy::NumberForm));
        };
        if compare(&n, &bound) == want {
            return Err((path.to_vec(), SchemaWhy::OutOfRange));
        }
    }
    Ok(())
}

/// The bounds of an unchecked object: depth, count, UTF-8 strings, number
/// texts within the number bound, and no kind-only value.
fn unchecked(value: &ArgValue, depth: usize, count: &mut usize) -> Result<(), SchemaWhy> {
    *count += 1;
    if *count > MAX_UNCHECKED_VALUES {
        return Err(SchemaWhy::TooMany);
    }
    match value {
        ArgValue::Str(s) if std::str::from_utf8(s).is_err() => Err(SchemaWhy::NotText),
        ArgValue::Num(text) if read_number(text).is_none() => Err(SchemaWhy::NumberForm),
        ArgValue::Other(_) => Err(SchemaWhy::WrongType),
        ArgValue::List(items) => {
            if depth > MAX_UNCHECKED_DEPTH {
                return Err(SchemaWhy::TooDeep);
            }
            items
                .iter()
                .try_for_each(|item| unchecked(item, depth + 1, count))
        }
        ArgValue::Map(members) => {
            if depth > MAX_UNCHECKED_DEPTH {
                return Err(SchemaWhy::TooDeep);
            }
            members
                .iter()
                .try_for_each(|(_, item)| unchecked(item, depth + 1, count))
        }
        ArgValue::Str(_)
        | ArgValue::Int(_)
        | ArgValue::Bool(_)
        | ArgValue::Null
        | ArgValue::Num(_) => Ok(()),
    }
}

fn member_path(prefix: &[u8], name: &[u8]) -> Vec<u8> {
    if prefix.is_empty() {
        name.to_vec()
    } else {
        let mut path = prefix.to_vec();
        path.push(b'.');
        path.extend_from_slice(name);
        path
    }
}

fn check_members(
    params: &[ParamDecl],
    values: &[(Vec<u8>, ArgValue)],
    prefix: &[u8],
) -> Result<(), (Vec<u8>, SchemaWhy)> {
    for (name, value) in values {
        let path = member_path(prefix, name);
        let Some(param) = params.iter().find(|p| p.name == *name) else {
            return Err((path, SchemaWhy::Unknown));
        };
        check_value(&param.ty, value, &path)?;
    }
    for param in params {
        if param.required && !values.iter().any(|(n, _)| *n == param.name) {
            return Err((member_path(prefix, &param.name), SchemaWhy::Missing));
        }
    }
    Ok(())
}

/// The first way a call's arguments break the tool's declared parameters,
/// or `Ok`: supplied arguments first, in the order given, then required
/// parameters in declaration order. The refusal names the path (C24 b).
pub fn check_arguments(
    params: &[ParamDecl],
    values: &[(Vec<u8>, ArgValue)],
) -> Result<(), (Vec<u8>, SchemaWhy)> {
    check_members(params, values, b"")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn num(text: &str) -> Decimal {
        read_number(text.as_bytes()).unwrap_or_else(|| panic!("{text}"))
    }

    #[test]
    fn the_grammar_is_json_number_grammar_and_nothing_else() {
        for ok in [
            "0",
            "-0",
            "1",
            "-1",
            "1.5",
            "0.0",
            "1e5",
            "1E5",
            "1e+5",
            "1e-5",
            "-0.5e-3",
            "123456789012345678901234567890",
        ] {
            assert!(is_number_grammar(ok.as_bytes()), "{ok}");
        }
        for bad in [
            "",
            "-",
            "+1",
            "01",
            "1.",
            ".5",
            "1e",
            "1e+",
            "NaN",
            "Infinity",
            "-Infinity",
            "0x10",
            "1 ",
            " 1",
            "1.5.5",
            "--1",
            "1e5e5",
            "١",
        ] {
            assert!(!is_number_grammar(bad.as_bytes()), "{bad}");
            assert!(read_number(bad.as_bytes()).is_none(), "{bad}");
        }
    }

    #[test]
    fn values_compare_exactly_whatever_the_text() {
        let eq =
            |a: &str, b: &str| assert_eq!(compare(&num(a), &num(b)), Ordering::Equal, "{a} {b}");
        let lt = |a: &str, b: &str| {
            assert_eq!(compare(&num(a), &num(b)), Ordering::Less, "{a} {b}");
            assert_eq!(compare(&num(b), &num(a)), Ordering::Greater, "{b} {a}");
        };
        eq("1", "1.0");
        eq("1", "10e-1");
        eq("100", "1e2");
        eq("0", "-0");
        eq("0", "0.000e7");
        eq("-0.5", "-5e-1");
        eq("12.50", "1.25E1");
        lt("1", "1.0000000000000000000000000001");
        lt("0.1", "0.10000000000000001");
        lt("-1", "0");
        lt("-2", "-1.5");
        lt("-1e5", "-1e4");
        lt("1e-999999", "1e999999");
        lt("0", "1e-999999");
        lt("-1e-999999", "0");
        lt("9", "10");
        lt("0.09", "0.1");
        lt("999", "1e3");
    }

    #[test]
    fn length_and_exponent_bounds() {
        let long = "1".repeat(MAX_NUMBER_BYTES);
        assert!(read_number(long.as_bytes()).is_some());
        let longer = "1".repeat(MAX_NUMBER_BYTES + 1);
        assert!(read_number(longer.as_bytes()).is_none());
        assert!(is_number_grammar(longer.as_bytes()));
        assert!(read_number(b"1e999999").is_some());
        assert!(read_number(b"1e-0000999999").is_some());
        assert!(read_number(b"1e1000000").is_none());
        assert!(read_number(b"1e99999999999999999999").is_none());
    }

    /// A map nested `depth` deep, the outermost counted as 1.
    fn nest(depth: usize) -> ArgValue {
        let mut value = ArgValue::Int(1);
        for _ in 0..depth {
            value = ArgValue::Map(vec![(b"k".to_vec(), value)]);
        }
        value
    }

    #[test]
    fn an_unchecked_object_is_bound_at_its_depth_and_its_count_exactly() {
        let ty = ParamType::UncheckedObject;
        assert_eq!(check_value(&ty, &nest(MAX_UNCHECKED_DEPTH), b"x"), Ok(()));
        assert_eq!(
            check_value(&ty, &nest(MAX_UNCHECKED_DEPTH + 1), b"x"),
            Err((b"x".to_vec(), SchemaWhy::TooDeep))
        );
        // A list counts as deep as a map: an empty list inside eight maps
        // is one level too deep, and inside seven it is not.
        let list = |maps: usize| {
            let mut value = ArgValue::List(Vec::new());
            for _ in 0..maps {
                value = ArgValue::Map(vec![(b"k".to_vec(), value)]);
            }
            value
        };
        assert_eq!(
            check_value(&ty, &list(MAX_UNCHECKED_DEPTH - 1), b"x"),
            Ok(())
        );
        assert_eq!(
            check_value(&ty, &list(MAX_UNCHECKED_DEPTH), b"x"),
            Err((b"x".to_vec(), SchemaWhy::TooDeep))
        );
        // The object and its items: exactly the bound, then one more.
        let items = |n: usize| {
            ArgValue::Map(vec![(
                b"l".to_vec(),
                ArgValue::List(vec![ArgValue::Null; n]),
            )])
        };
        assert_eq!(
            check_value(&ty, &items(MAX_UNCHECKED_VALUES - 2), b"x"),
            Ok(())
        );
        assert_eq!(
            check_value(&ty, &items(MAX_UNCHECKED_VALUES - 1), b"x"),
            Err((b"x".to_vec(), SchemaWhy::TooMany))
        );
    }

    #[test]
    fn an_i64_reads_as_its_decimal() {
        assert_eq!(of_int(i64::MIN), num("-9223372036854775808"));
        assert_eq!(of_int(0), num("0"));
        assert_eq!(of_int(-0), num("-0.0"));
    }

    #[test]
    fn a_whole_number_argument_meets_both_bounds_of_a_number() {
        let ty = ParamType::Number {
            min: Some(b"-1.5".to_vec()),
            max: Some(b"2.5".to_vec()),
        };
        assert_eq!(check_value(&ty, &ArgValue::Int(2), b"x"), Ok(()));
        assert_eq!(check_value(&ty, &ArgValue::Int(-1), b"x"), Ok(()));
        assert_eq!(
            check_value(&ty, &ArgValue::Int(3), b"x"),
            Err((b"x".to_vec(), SchemaWhy::OutOfRange))
        );
        assert_eq!(
            check_value(&ty, &ArgValue::Int(-2), b"x"),
            Err((b"x".to_vec(), SchemaWhy::OutOfRange))
        );
    }
}
