//! `om_server::ids` against the byte-level test vocabulary.
//!
//! Provenance: written in this repository (first added in commit 9c34eba,
//! 2026-12-14, "PR-PAGED-1 dry run of the correctness gates on the M1;
//! gates-only mode; om-server ids").

mod common;

use om_server::ids::{encode, token_ids};

#[test]
fn ids_are_the_transducers_ids_of_the_head_and_no_more() {
    let program = om_transduce::compile(&common::vocabulary()).unwrap();
    // "abc" is one piece (257), "aa" one (258), "é" two bytes (C3, A9).
    let text = "abcaaé".as_bytes();
    assert_eq!(
        token_ids(&program, text, 99, 4),
        Ok(vec![257, 258, 0xC3, 0xA9])
    );
    assert_eq!(token_ids(&program, text, 99, 2), Ok(vec![257, 258]));
    // A cut inside "é" drops the whole character, so only two ids exist.
    assert_eq!(token_ids(&program, text, 6, 2), Ok(vec![257, 258]));
    let short = token_ids(&program, text, 6, 3).unwrap_err();
    assert!(
        short.contains("give 2 id(s), and 3 were asked for"),
        "{short}"
    );
    // A cut after "ab" does not reach the "abc" piece.
    assert_eq!(token_ids(&program, text, 2, 1), Ok(vec![256]));
    assert_eq!(encode(&[257]), vec![1, 1, 0, 0]);
}

#[test]
fn text_that_is_not_utf8_is_refused_with_its_offset() {
    let program = om_transduce::compile(&common::vocabulary()).unwrap();
    let e = token_ids(&program, b"ab\xFFcd", 99, 1).unwrap_err();
    assert!(e.contains("not UTF-8") && e.contains("offset=2"), "{e}");
}
