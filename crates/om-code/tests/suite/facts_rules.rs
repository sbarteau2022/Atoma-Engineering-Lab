//! The rules decoded facts are held to, each broken once in the facts of a
//! small parsed file, and each length or count at its bound and one past it.
//!
//! Provenance: written in this repository, packet of the planted faults, 2026-12-30.

use crate::common::facts_of;
#[cfg(feature = "c-family")]
use om_code::code_graph::HoleKind;
use om_code::code_graph::{
    AbiRole, UnitFacts, MAX_ELEMENTS, MAX_SEGMENTS, MAX_SYMBOL_NAME_BYTES, MAX_UNIT_BYTES,
};

fn refused(f: &UnitFacts, what: &str) {
    let e = f.encode().expect_err(what).to_string();
    assert!(e.contains(what), "{what}: {e}");
}

fn accepted(f: &UnitFacts) {
    let bytes = f.encode().unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        &UnitFacts::decode(&bytes).unwrap_or_else(|e| panic!("{e}")),
        f
    );
}

/// Two matches, a macro nobody parses that claims two names, and two
/// symbols one inside the other.
fn facts() -> UnitFacts {
    let f = facts_of(
        "t.rs",
        b"enum E { A }\nfn f(e: E) { match e { E::A => {} } match e { _ => {} } unknown!(x, y); }\n",
    );
    accepted(&f);
    f
}

#[test]
fn a_parent_comes_before_its_child() {
    let mut f = facts();
    let variant = f
        .symbols
        .iter()
        .position(|s| s.parent.is_some())
        .expect("the variant");
    assert_eq!(f.in_file_path(variant).as_deref(), Some(&b"E::A"[..]));
    f.symbols[variant].parent = Some(variant as u32);
    refused(&f, "a parent index is not an earlier symbol");
}

#[test]
fn matches_and_claimed_names_are_in_the_order_of_their_spans() {
    let mut f = facts();
    f.matches.swap(0, 1);
    refused(&f, "matches are not strictly ascending");
    let mut f = facts();
    f.holes[0].claimed.swap(0, 1);
    refused(&f, "claimed references are not strictly ascending");
}

#[test]
fn an_arm_names_a_pattern_of_its_own_match() {
    let mut f = facts();
    // A reference inside the match that is not a pattern: the scrutinee.
    let span = f.matches[0].span;
    let other = f
        .references
        .iter()
        .position(|r| span.contains(&r.span) && r.place.name() != "pattern")
        .expect("the scrutinee");
    f.matches[0].arms = vec![other as u32];
    refused(&f, "names no pattern reference inside the match");
}

#[test]
fn a_count_of_arms_is_held_to_the_element_bound() {
    let mut f = facts();
    f.matches[0].arms = (0..MAX_ELEMENTS as u32).collect();
    let e = f.encode().expect_err("no such arms").to_string();
    assert!(!e.contains("more elements than the limit"), "{e}");
    f.matches[0].arms.push(MAX_ELEMENTS as u32);
    refused(&f, "more elements than the limit");
}

#[test]
fn a_parsed_file_is_no_longer_than_a_unit_may_be() {
    let mut f = facts();
    f.byte_len = u64::from(MAX_UNIT_BYTES);
    accepted(&f);
    f.byte_len += 1;
    refused(&f, "the file is longer than a unit may be");
}

#[test]
fn a_path_holds_segments_up_to_the_bound() {
    let typed = format!("fn f(x: {}) {{}}\n", vec!["a"; MAX_SEGMENTS].join("::"));
    let f = facts_of("t.rs", typed.as_bytes());
    accepted(&f);
    let at = f
        .references
        .iter()
        .position(|r| r.path.segments.len() == MAX_SEGMENTS)
        .expect("the long path");
    for more in [1, 2] {
        let mut past = f.clone();
        for _ in 0..more {
            past.references[at].path.segments.push(b"a".to_vec());
        }
        refused(&past, "more path segments than the limit");
    }
    // The same count read back: the encoded count is one more.
    let bytes = f.encode().expect("encodes");
    let count = (MAX_SEGMENTS as u32).to_le_bytes();
    let said = bytes
        .windows(4)
        .enumerate()
        .filter(|(_, w)| *w == count)
        .any(|(i, _)| {
            let mut past = bytes.clone();
            past[i..i + 4].copy_from_slice(&(MAX_SEGMENTS as u32 + 1).to_le_bytes());
            UnitFacts::decode(&past)
                .is_err_and(|e| e.to_string().contains("more path segments than the limit"))
        });
    assert!(said, "no count of path segments was read");
}

#[test]
fn a_name_is_read_up_to_its_bound() {
    let mut f = facts();
    f.symbols[0].name = vec![b'a'; MAX_SYMBOL_NAME_BYTES];
    accepted(&f);
    let bytes = f.encode().expect("encodes");
    // The name's length, then the name: one more written than read.
    let len = (MAX_SYMBOL_NAME_BYTES as u32).to_le_bytes();
    let at = bytes
        .windows(5)
        .position(|w| w[..4] == len && w[4] == b'a')
        .expect("the length");
    for more in [1u32, 2] {
        let mut past = bytes.clone();
        past[at..at + 4].copy_from_slice(&(MAX_SYMBOL_NAME_BYTES as u32 + more).to_le_bytes());
        let e = UnitFacts::decode(&past).expect_err("too long").to_string();
        assert!(e.contains("is outside its length range"), "{e}");
    }
}

#[cfg(feature = "c-family")]
#[test]
fn what_a_c_family_unit_may_hold() {
    let floor = facts_of(
        "t.c",
        b"int f( {\n/* room for a symbol of another file */\n",
    );
    accepted(&floor);
    let mut two = floor.clone();
    two.holes[0].claimed[0].path.segments.push(b"x".to_vec());
    refused(&two, "claims something that is not a single name");
    let mut global = floor.clone();
    global.holes[0].claimed[0].path.global = true;
    refused(&global, "claims something that is not a single name");
    let mut qself = floor.clone();
    qself.holes[0].claimed[0].path.qself = true;
    refused(&qself, "claims something that is not a single name");

    let clean = facts_of("t.c", b"int g(void) { return 0; }\n");
    let mut with_symbol = floor.clone();
    with_symbol.symbols = clean.symbols.clone();
    with_symbol.modules = clean.modules.clone();
    refused(&with_symbol, "a unit at the file floor carries");
    // References alone or ABI names alone are enough.
    let rust = facts_of("t.rs", b"fn f(x: u8) {}\nextern \"C\" { fn g(); }\n");
    let mut one = floor.clone();
    one.references = facts_of("t.c", b"#include <a.h>\n").references;
    assert!(!one.references.is_empty());
    refused(&one, "a unit at the file floor carries");
    let mut one = floor.clone();
    one.abi = rust.abi.clone();
    assert!(!one.abi.is_empty());
    refused(&one, "a unit at the file floor carries");

    // A guard hole may touch a symbol and not overlap it.
    let guarded = facts_of(
        "t.h",
        b"int a(void);\n#ifdef __cplusplus\nextern \"C\" {\n#endif\nint b(void);\n#ifdef __cplusplus\n}\n#endif\n",
    );
    accepted(&guarded);
    let hole = guarded
        .holes
        .iter()
        .find(|h| h.kind == HoleKind::LinkageGuard)
        .expect("the guard")
        .span;
    let mut touching = guarded.clone();
    touching.symbols[0].span.end = hole.start;
    accepted(&touching);
    touching.symbols[0].span.end = hole.start + 1;
    refused(&touching, "a linkage-guard hole overlaps a symbol");
    let mut touching = guarded.clone();
    touching.symbols[1].span.start = hole.end;
    accepted(&touching);
    touching.symbols[1].span.start = hole.end - 1;
    refused(&touching, "a linkage-guard hole overlaps a symbol");
}

#[test]
fn a_role_of_an_abi_name_fits_the_kind_of_its_symbol() {
    let mut f = facts_of("t.rs", b"extern \"C\" { fn g(); }\n");
    accepted(&f);
    assert_eq!(f.abi[0].role, AbiRole::RustImport);
    // What is declared here is defined elsewhere: it is no export.
    f.abi[0].role = AbiRole::RustExport;
    refused(&f, "an ABI role does not fit");
    // A name that could not be read is still a function's.
    let mut f = facts_of("t.rs", b"struct S;\nextern \"C\" { fn g(); }\n");
    f.abi[0].role = AbiRole::RustUnreadable;
    accepted(&f);
    f.abi[0].symbol = 0;
    refused(&f, "an ABI role does not fit");
}
