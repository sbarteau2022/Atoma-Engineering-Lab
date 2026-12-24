//! The shared hex reader against the shared printer.
//!
//! Provenance: written in this repository (2026-12-24, packet IR-3456). No
//! source file is carried.

use om_ir::digest::{hex, unhex};

#[test]
fn unhex_reads_back_what_hex_prints_for_every_byte() {
    let all: [u8; 256] = std::array::from_fn(|i| i as u8);
    assert_eq!(unhex(&hex(&all)), Some(all));
    for b in all {
        assert_eq!(unhex(&hex(&[b])), Some([b]));
    }
    assert_eq!(unhex(""), Some([]));
}

#[test]
fn a_pair_is_read_only_when_it_is_the_printers_spelling() {
    let printed: Vec<String> = (0..=255u8).map(|b| hex(&[b])).collect();
    for a in 0..=127u8 {
        for b in 0..=127u8 {
            let pair = String::from_utf8(vec![a, b]).unwrap();
            let byte = printed.iter().position(|p| *p == pair);
            assert_eq!(unhex(&pair), byte.map(|v| [v as u8]), "{pair:?}");
        }
    }
}

#[test]
fn a_text_that_is_not_the_printers_is_refused() {
    let good = "0a".repeat(32);
    assert_eq!(unhex(&good), Some([10u8; 32]));
    for bad in [
        String::new(),
        good[1..].to_string(),
        good[2..].to_string(),
        format!("{good}0"),
        format!("{good}0a"),
        format!("{}\n", &good[1..]),
        format!("{good}\n"),
        format!(" {good}"),
        format!("0x{good}"),
        good.to_uppercase(),
        "+a".repeat(32),
        format!("a\u{e9}{}", "0".repeat(61)),
        "\u{e9}".repeat(32),
    ] {
        assert_eq!(unhex::<32>(&bad), None, "{bad:?}");
    }
}
