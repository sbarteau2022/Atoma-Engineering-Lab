//! Packet T-K1, finding F4 of `evidence/review/t-b-R15.txt`. The Metal
//! shader's CORDIC constants equal om-fixed's, number by number.
//!
//! Provenance: certifier, 2026-12-16, after the M1 run of
//! `evidence/review/t-k1-gain-fault/`: a one-unit change of the shader's
//! circular gain passes the vector file (outputs keep 31 of its 60 places;
//! changes up to 2^22 units pass). The vector file cannot see a wrong last
//! digit, so this test reads the declarations instead. It needs no Metal and
//! runs in the default `cargo test`.
//! Caller: `cargo test -p om-torus --test metal_constants`.

use om_fixed::cordic::{ATAN_PI, CIRCULAR_GAIN};
use std::path::PathBuf;

fn shader() -> String {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native/rt/rt_torus_kernel.metal");
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("T-K1 F4: cannot read {}: {e}", path.display()))
}

/// The numbers of the one declaration `constant long <name>... = ...;`.
/// Comments are removed first, so a mention in a comment is not read.
fn declared(text: &str, name: &str) -> Vec<i64> {
    let code: String = text
        .lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");
    let head = format!("constant long {name}");
    let mut found = code.match_indices(&head).filter(|(i, _)| {
        let next = code[i + head.len()..].chars().next();
        matches!(next, Some(' ') | Some('[') | Some('='))
    });
    let (start, _) = found
        .next()
        .unwrap_or_else(|| panic!("T-K1 F4: no declaration of {name} in the shader"));
    assert!(found.next().is_none(), "T-K1 F4: {name} declared twice");
    let rest = &code[start + head.len()..];
    let eq = rest.find('=').expect("declaration has no '='");
    let end = rest.find(';').expect("declaration has no ';'");
    rest[eq + 1..end]
        .split(|c: char| !(c.is_ascii_digit() || c == '-'))
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<i64>().expect("a number"))
        .collect()
}

#[test]
fn the_shader_gain_is_om_fixed_s_to_the_last_digit() {
    let gain = declared(&shader(), "kCircularGain");
    assert_eq!(gain.len(), 1, "kCircularGain is one number");
    assert_eq!(
        i128::from(gain[0]),
        CIRCULAR_GAIN,
        "T-K1 F4: kCircularGain differs from om-fixed's CIRCULAR_GAIN"
    );
}

#[test]
fn the_shader_atan_table_is_om_fixed_s_to_the_last_digit() {
    let table = declared(&shader(), "kAtanPi");
    // The `[48]` in the declaration is before '=', so it is not read.
    assert_eq!(
        table.as_slice(),
        &ATAN_PI[..],
        "T-K1 F4: kAtanPi differs from om-fixed's ATAN_PI"
    );
}
