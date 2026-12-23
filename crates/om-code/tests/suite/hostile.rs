//! Hostile input: never a panic, never a stack overflow; a refusal names
//! its line. Each family of construct that makes `syn` recurse without a
//! delimiter is parsed at the bound (it must parse or be refused by `syn`,
//! on the parse thread, in this debug build) and one step past it (it must
//! be refused by the bound).
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19.

use crate::common::{facts_of, parsed, refused};
use om_code::bounds::{MAX_CHAIN, MAX_DELIMITER_DEPTH};
use om_harness::ir::code_graph::{ParseStatus, MAX_UNIT_BYTES};

#[test]
fn hostile_empty_file_parses_to_nothing() {
    let f = parsed("");
    assert!(
        f.symbols.is_empty()
            && f.references.is_empty()
            && f.matches.is_empty()
            && f.holes.is_empty()
    );
    assert_eq!(f.byte_len, 0);
}

#[test]
fn hostile_one_megabyte_of_open_braces_is_refused() {
    let src = "{".repeat(1 << 20);
    let (line, reason) = refused(src.as_bytes());
    assert_eq!(line, 1);
    assert!(reason.contains("lexer"), "{reason}");
}

#[test]
fn hostile_deep_balanced_nesting_is_refused_by_the_bound() {
    let n = 100_000;
    let src = format!("fn f() {{\n{}{}}}", "(".repeat(n), ")".repeat(n));
    let (line, reason) = refused(src.as_bytes());
    assert_eq!(line, 2);
    assert!(
        reason.contains("delimiters nest past the bound"),
        "{reason}"
    );
    // At the bound: the function's brace is one level, the parentheses the rest.
    let k = MAX_DELIMITER_DEPTH - 1;
    let at = format!("fn f() {{ let _ = {}0{}; }}", "(".repeat(k), ")".repeat(k));
    parsed(&at);
    let past = format!(
        "fn f() {{ let _ = {}0{}; }}",
        "(".repeat(k + 1),
        ")".repeat(k + 1)
    );
    let (_, reason) = refused(past.as_bytes());
    assert!(
        reason.contains("delimiters nest past the bound"),
        "{reason}"
    );
}

/// Builds `fn f() { let _ = <prefix * n> x; }`-style sources of one
/// family: `wrap(n)` gives the statement holding n levels.
fn family(name: &str, tokens_per_level: usize, wrap: impl Fn(usize) -> String) {
    // The statement's own tokens before the chain: `fn f ( ) {` is one
    // segment of 4 at the top, then the body's tokens; leave room of 16.
    let n_at = (MAX_CHAIN - 16) / tokens_per_level;
    let at = format!("fn f() {{\n{}\n}}\n", wrap(n_at));
    let f = facts_of("t.rs", at.as_bytes());
    if let ParseStatus::Refused { reason, .. } = &f.status {
        let reason = String::from_utf8_lossy(reason);
        assert!(
            !reason.contains("past the bound"),
            "{name}: refused by the bound at {n_at} levels: {reason}"
        );
    }
    let n_past = MAX_CHAIN / tokens_per_level + 2;
    let past = format!("fn f() {{\n{}\n}}\n", wrap(n_past));
    let (line, reason) = refused(past.as_bytes());
    assert_eq!(line, 2, "{name}");
    assert!(reason.contains("past the bound"), "{name}: {reason}");
}

#[test]
fn hostile_chains_without_delimiters_parse_at_the_bound_and_are_refused_past_it() {
    family("prefix not", 1, |n| format!("let _ = {}x;", "!".repeat(n)));
    family("prefix neg", 1, |n| format!("let _ = {}x;", "- ".repeat(n)));
    family("prefix deref", 1, |n| {
        format!("let _ = {}x;", "* ".repeat(n))
    });
    family("prefix ref", 1, |n| format!("let _ = {}x;", "& ".repeat(n)));
    family("closures", 3, |n| format!("let _ = {}x;", "|a| ".repeat(n)));
    family("return", 1, |n| {
        format!("let _ = {}x;", "return ".repeat(n))
    });
    family("assignment", 2, |n| format!("{}x;", "a = ".repeat(n)));
    family("else if", 4, |n| {
        format!("if a {{}} {}", "else if a {} ".repeat(n))
    });
    family("reference type", 1, |n| {
        format!("let _: {}u8;", "&".repeat(n))
    });
    family("pointer type", 2, |n| {
        format!("let _: {}u8;", "*const ".repeat(n))
    });
    family("generics", 3, |n| {
        format!("let _: {}u8{};", "A<".repeat(n), ">".repeat(n))
    });
    family("generics with commas", 5, |n| {
        format!("let _: {}u8{};", "A<x, ".repeat(n), ">".repeat(n))
    });
    family("reference pattern", 1, |n| {
        format!("let {}x = y;", "&".repeat(n))
    });
    family("impl fn chain", 5, |n| {
        format!("let _: {}u8;", "impl Fn() -> ".repeat(n))
    });
}

#[test]
fn hostile_depth_and_chain_together_stay_inside_the_parse_thread() {
    // Each of the nesting levels holds a prefix chain, so the chain sum is
    // close to the bound and the delimiter depth is close to its bound.
    let levels = MAX_DELIMITER_DEPTH - 8;
    let per = (MAX_CHAIN - 64) / levels - 2;
    let mut s = String::from("fn f() { let _ = ");
    for _ in 0..levels {
        s.push_str(&"!".repeat(per));
        s.push('(');
    }
    s.push('x');
    s.push_str(&")".repeat(levels));
    s.push_str("; }");
    parsed(&s);
}

#[test]
fn hostile_invalid_utf8_is_refused_with_its_line() {
    let (line, reason) = refused(b"fn a() {}\nfn b() {}\n\xff\xfe\n");
    assert_eq!(line, 3);
    assert!(
        reason.contains("not UTF-8") && reason.contains("offset 20"),
        "{reason}"
    );
}

#[test]
fn hostile_lex_and_parse_errors_name_their_line() {
    let (line, reason) = refused(b"fn a() {}\n\nlet s = \"unterminated;\n");
    assert_eq!(line, 3);
    assert!(reason.contains("lexer"), "{reason}");
    let (line, reason) = refused(b"fn a() {}\nstruct ;\n");
    assert_eq!(line, 2);
    assert!(reason.contains("syn refused"), "{reason}");
    let (line, reason) = refused(b"fn a() {}\nfn b(\n");
    assert_eq!(line, 2);
    assert!(reason.contains("lexer"), "{reason}");
}

#[test]
fn hostile_tokens_syn_does_not_model_are_refused_with_their_line() {
    // A free function with no body is accepted by syn as unread tokens.
    let (line, reason) = refused(b"fn a() {}\n\nfn b();\n");
    assert_eq!(line, 3);
    assert!(reason.contains("Verbatim"), "{reason}");
}

#[test]
fn hostile_a_file_longer_than_a_unit_is_refused_not_cut() {
    let mut src = vec![b' '; MAX_UNIT_BYTES as usize];
    src.extend_from_slice(b"\nfn a() {}");
    let f = facts_of("t.rs", &src);
    assert_eq!(f.byte_len, src.len() as u64);
    match &f.status {
        ParseStatus::Refused { line, reason } => {
            assert_eq!(*line, 1);
            assert!(String::from_utf8_lossy(reason).contains("longer than a unit"));
        }
        ParseStatus::Parsed => panic!("must be refused"),
    }
    // The refused facts still encode and decode.
    let enc = f.encode().expect("encodes");
    assert_eq!(
        om_harness::ir::code_graph::UnitFacts::decode(&enc).expect("decodes"),
        f
    );
}
