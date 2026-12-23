//! Surface and body digests (D2): reformatting moves neither, comments and
//! doc comments move neither, a new variant moves the enum's surface and
//! body, a changed function body moves the body and not the surface.
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19.

use crate::common::{facts_of, parsed, read};
use om_harness::ir::code_graph::{SymbolKind, UnitFacts};
use om_ir::digest::Digest32;

type Digest32Pair = (Digest32, Digest32);

/// (in-file path, kind, surface, body) of every symbol, in order.
fn table(f: &UnitFacts) -> Vec<(Vec<u8>, SymbolKind, Digest32Pair)> {
    (0..f.symbols.len())
        .map(|i| {
            let s = &f.symbols[i];
            (
                f.in_file_path(i).expect("in-file path"),
                s.kind,
                (s.surface, s.body),
            )
        })
        .collect()
}

fn get(f: &UnitFacts, path: &str) -> Digest32Pair {
    let i = (0..f.symbols.len())
        .find(|&i| f.in_file_path(i).as_deref() == Some(path.as_bytes()))
        .unwrap_or_else(|| panic!("no symbol {path}"));
    (f.symbols[i].surface, f.symbols[i].body)
}

#[test]
fn digests_survive_a_full_reformat_of_a_real_file() {
    for path in [
        "crates/om-harness/src/agent/sitrep.rs",
        "crates/om-harness/src/ir/harness_loop.rs",
        "crates/om-code/src/rust.rs",
    ] {
        let bytes = read(path);
        let text = std::str::from_utf8(&bytes).expect("UTF-8");
        // The lexer's own printing: one line, every comment gone, every doc
        // comment turned into a `#[doc = ".."]` attribute, spacing redone.
        let reformatted = text
            .parse::<proc_macro2::TokenStream>()
            .expect("lexes")
            .to_string();
        assert_ne!(reformatted.as_bytes(), &bytes[..]);
        let a = facts_of(path, &bytes);
        let b = facts_of(path, reformatted.as_bytes());
        assert_eq!(
            table(&a),
            table(&b),
            "{path}: digests moved under reformatting"
        );
        let refs = |f: &UnitFacts| -> Vec<_> {
            f.references
                .iter()
                .map(|r| (r.path.clone(), r.place.clone(), r.enclosing))
                .collect()
        };
        assert_eq!(refs(&a), refs(&b), "{path}: references moved");
        let matches = |f: &UnitFacts| -> Vec<_> {
            f.matches
                .iter()
                .map(|m| (m.arms.clone(), m.catch_all))
                .collect()
        };
        assert_eq!(matches(&a), matches(&b), "{path}: matches moved");
        assert_eq!(a.holes.len(), b.holes.len());
        assert_eq!(a.expr_macros, b.expr_macros);
    }
}

const BASE: &str = r#"
/// An enum.
#[derive(Clone)]
pub enum E {
    A,
    B(u8),
}

pub fn f(x: u8) -> u8 {
    x + 1
}

pub trait T {
    fn m(&self) -> u8 {
        1
    }
}

impl T for E {
    fn m(&self) -> u8 {
        2
    }
}

pub struct S {
    pub a: u8,
}

pub const C: u8 = 3;
"#;

#[test]
fn digests_ignore_comments_blank_lines_and_doc_comments() {
    let changed = BASE
        .replace("/// An enum.", "/// Another doc.\n\n// a comment\n")
        .replace("x + 1", "x /* one */ + 1 // add\n\n")
        .replace(
            "pub struct S {",
            "/** block doc */ pub struct S { // here\n",
        );
    assert_eq!(table(&parsed(BASE)), table(&parsed(&changed)));
}

#[test]
fn digests_a_new_variant_moves_the_enum_surface_and_body() {
    let a = parsed(BASE);
    let b = parsed(&BASE.replace("    B(u8),\n", "    B(u8),\n    C,\n"));
    let (sa, ba) = get(&a, "E");
    let (sb, bb) = get(&b, "E");
    assert_ne!(sa, sb, "enum surface");
    assert_ne!(ba, bb, "enum body");
    // The other symbols do not move, and the old variants keep theirs.
    for p in [
        "E::A",
        "E::B",
        "f",
        "T",
        "T::m",
        "S",
        "C",
        "<impl T for E>",
        "<impl T for E>::m",
    ] {
        assert_eq!(get(&a, p), get(&b, p), "{p}");
    }
    // A field type of a variant is part of the enum's surface.
    let c = parsed(&BASE.replace("B(u8)", "B(u16)"));
    assert_ne!(get(&a, "E").0, get(&c, "E").0);
    assert_ne!(get(&a, "E::B").0, get(&c, "E::B").0);
}

#[test]
fn digests_a_changed_body_moves_only_the_body() {
    let a = parsed(BASE);
    let b = parsed(&BASE.replace("x + 1", "x + 2"));
    assert_eq!(get(&a, "f").0, get(&b, "f").0, "surface of f");
    assert_ne!(get(&a, "f").1, get(&b, "f").1, "body of f");
    // A trait's default body and an impl's method body: the trait's and
    // the impl's surfaces hold signatures only.
    let c = parsed(
        &BASE
            .replace("        1\n", "        10\n")
            .replace("        2\n", "        20\n"),
    );
    for p in ["T", "T::m", "<impl T for E>", "<impl T for E>::m"] {
        assert_eq!(get(&a, p).0, get(&c, p).0, "surface of {p}");
        assert_ne!(get(&a, p).1, get(&c, p).1, "body of {p}");
    }
    // A const's value is not its surface; its type is.
    let d = parsed(&BASE.replace("C: u8 = 3", "C: u8 = 4"));
    assert_eq!(get(&a, "C").0, get(&d, "C").0);
    let e = parsed(&BASE.replace("C: u8 = 3", "C: u16 = 3"));
    assert_ne!(get(&a, "C").0, get(&e, "C").0);
}

#[test]
fn digests_a_changed_signature_or_field_moves_the_surface() {
    let a = parsed(BASE);
    let b = parsed(&BASE.replace("pub fn f(x: u8)", "pub fn f(x: u16)"));
    assert_ne!(get(&a, "f").0, get(&b, "f").0);
    let c = parsed(&BASE.replace(
        "fn m(&self) -> u8 {\n        1",
        "fn m(&self) -> u16 {\n        1",
    ));
    assert_ne!(
        get(&a, "T").0,
        get(&c, "T").0,
        "a trait item's signature is the trait's surface"
    );
    let d = parsed(&BASE.replace("pub a: u8", "a: u8"));
    assert_ne!(get(&a, "S").0, get(&d, "S").0, "field visibility");
    let e = parsed(&BASE.replace("pub fn f", "fn f"));
    assert_ne!(get(&a, "f").0, get(&e, "f").0, "function visibility");
}
