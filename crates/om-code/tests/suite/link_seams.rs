//! Seams over a linked graph (R22 card section 22, D7, D8; packet CODE-2):
//! an enum that gains a variant gives HARD sites (a proven match with no
//! catch-all), SOFT sites (a catch-all, or an ambiguous arm) and FILE
//! sites (whatever the graph cannot rule out); a changed symbol gives its
//! proven uses and the same floor. The expected classes are written here
//! from the source text of each test.
//!
//! Provenance: written in this repository, packet CODE-2, 2026-12-19.

use crate::common::{link_files, unit_path};
use om_code::code_graph::SymbolKind;
use om_code::code_link::CodeGraph;
use om_code::seams::{enum_seams, find_symbols, symbol_seams, Seam, SeamClass};

const A: &str = "[package]\nname = \"a\"\n";

fn graph(files: &[(&str, &str)]) -> CodeGraph {
    let mut all = vec![
        ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
        ("a/Cargo.toml", A),
    ];
    all.extend_from_slice(files);
    link_files(&all).expect("links").graph
}

fn classes(g: &CodeGraph, seams: &[Seam]) -> Vec<(SeamClass, String, u32)> {
    seams
        .iter()
        .map(|s| (s.class, unit_path(g, s.unit), s.line))
        .collect()
}

#[test]
fn hard_soft_and_file_seams_of_an_enum_gaining_a_variant() {
    let lib = "pub mod k;\npub mod user;\npub mod hidden;\npub mod twin;\n";
    let k = "pub enum Kind { A, B }\n";
    let user = "use crate::k::Kind;\n\
pub fn hard(k: Kind) -> u8 { match k { Kind::A => 1, Kind::B => 2 } }\n\
pub fn soft(k: Kind) -> u8 { match k { Kind::A => 1, _ => 2 } }\n\
pub fn other(x: Option<u8>) -> u8 { match x { Some(v) => v, None => 0 } }\n";
    // A macro hole that names the enum: its file is a FILE seam.
    let hidden = "pub fn h(k: crate::k::Kind) -> u8 { my_match!(k, Kind::A) }\n";
    // A match whose arm is ambiguous between two twins, one of them Kind's
    // variant: SOFT.
    let twin = "#[cfg(unix)]\nuse crate::k::Kind as T;\n#[cfg(not(unix))]\nmod t { pub enum T { A } }\n#[cfg(not(unix))]\nuse t::T;\n\
pub fn f(x: T) -> u8 { match x { T::A => 1, _ => 0 } }\n";
    let g = graph(&[
        ("a/src/lib.rs", lib),
        ("a/src/k.rs", k),
        ("a/src/user.rs", user),
        ("a/src/hidden.rs", hidden),
        ("a/src/twin.rs", twin),
    ]);
    let e = find_symbols(&g, "a::k::Kind", Some(SymbolKind::Enum));
    assert_eq!(e.len(), 1);
    let got = classes(&g, &enum_seams(&g, &e));
    assert!(
        got.contains(&(SeamClass::Hard, "a/src/user.rs".into(), 2)),
        "{got:?}"
    );
    assert!(
        got.contains(&(SeamClass::Soft, "a/src/user.rs".into(), 3)),
        "{got:?}"
    );
    assert!(
        !got.iter().any(|(_, p, l)| p == "a/src/user.rs" && *l == 4),
        "a match on another type is no seam: {got:?}"
    );
    assert!(
        got.contains(&(SeamClass::File, "a/src/hidden.rs".into(), 0)),
        "{got:?}"
    );
    assert!(
        got.contains(&(SeamClass::Soft, "a/src/twin.rs".into(), 7)),
        "{got:?}"
    );
    assert_eq!(got.iter().filter(|s| s.0 == SeamClass::Hard).count(), 1);
}

#[test]
fn an_unresolved_arm_naming_the_enum_widens_to_its_file() {
    let lib = "pub mod k;\npub mod far;\n";
    let k = "pub enum Kind { A, B }\n";
    // `Kind` is never imported here: the arm does not resolve, and the
    // site is kept at file level rather than dropped.
    let far = "pub fn f<T>(k: T) -> u8 { match k { Kind::A => 1, _ => 0 } }\n";
    let g = graph(&[
        ("a/src/lib.rs", lib),
        ("a/src/k.rs", k),
        ("a/src/far.rs", far),
    ]);
    let e = find_symbols(&g, "a::k::Kind", Some(SymbolKind::Enum));
    let got = classes(&g, &enum_seams(&g, &e));
    assert_eq!(got, vec![(SeamClass::File, "a/src/far.rs".into(), 0)]);
}

/// Orchestrator's audit of CODE-2: an unresolved arm that names only a
/// VARIANT, behind a name the graph cannot follow (a type alias here), is
/// still kept at file level. The first segment is not the enum's name, so
/// a floor that read only the head of the path would drop this site, and
/// the compiler stops here when `Kind` gains a variant.
#[test]
fn an_unresolved_arm_naming_only_a_variant_widens_to_its_file() {
    let lib = "pub mod k;\npub mod far;\n";
    let k = "pub enum Kind { A, B }\n";
    let far = "type K = crate::k::Kind;\n\
pub fn f(k: K) -> u8 { match k { K::A => 1, K::B => 2 } }\n";
    let g = graph(&[
        ("a/src/lib.rs", lib),
        ("a/src/k.rs", k),
        ("a/src/far.rs", far),
    ]);
    let e = find_symbols(&g, "a::k::Kind", Some(SymbolKind::Enum));
    let got = classes(&g, &enum_seams(&g, &e));
    assert_eq!(got, vec![(SeamClass::File, "a/src/far.rs".into(), 0)]);
}

#[test]
fn a_refused_file_is_always_a_file_seam() {
    let lib = "pub mod k;\npub mod broken;\n";
    let k = "pub enum Kind { A }\n";
    let broken = "pub fn f( {\n";
    let g = graph(&[
        ("a/src/lib.rs", lib),
        ("a/src/k.rs", k),
        ("a/src/broken.rs", broken),
    ]);
    let e = find_symbols(&g, "a::k::Kind", Some(SymbolKind::Enum));
    let got = classes(&g, &enum_seams(&g, &e));
    assert_eq!(got, vec![(SeamClass::File, "a/src/broken.rs".into(), 0)]);
    let f = find_symbols(&g, "a::k::Kind::A", Some(SymbolKind::Variant));
    let got = classes(&g, &symbol_seams(&g, &f));
    assert!(
        got.contains(&(SeamClass::File, "a/src/broken.rs".into(), 0)),
        "{got:?}"
    );
}

#[test]
fn a_changed_symbol_gives_its_proven_uses_and_its_variants_uses() {
    let lib = "pub mod k;\npub mod user;\n";
    let k = "pub enum Kind { A, B }\npub fn make() -> Kind { Kind::A }\n";
    let user = "use crate::k::{make, Kind};\npub fn f() -> bool { matches!(make(), Kind::B) }\n";
    let g = graph(&[
        ("a/src/lib.rs", lib),
        ("a/src/k.rs", k),
        ("a/src/user.rs", user),
    ]);
    let e = find_symbols(&g, "a::k::Kind", Some(SymbolKind::Enum));
    let got = classes(&g, &symbol_seams(&g, &e));
    // k.rs line 2: the return type and `Kind::A`; user.rs line 1: the
    // import; line 2: the match (matches_on the enum) and its arm `Kind::B`
    // (refers_to the variant).
    let want = vec![
        (SeamClass::Use, "a/src/k.rs".into(), 2),
        (SeamClass::Use, "a/src/k.rs".into(), 2),
        (SeamClass::Use, "a/src/user.rs".into(), 1),
        (SeamClass::Use, "a/src/user.rs".into(), 2),
        (SeamClass::Use, "a/src/user.rs".into(), 2),
    ];
    assert_eq!(got, want);
    let mk = find_symbols(&g, "a::k::make", Some(SymbolKind::Function));
    let got = classes(&g, &symbol_seams(&g, &mk));
    assert_eq!(
        got,
        vec![
            (SeamClass::Use, "a/src/user.rs".into(), 1),
            (SeamClass::Use, "a/src/user.rs".into(), 2)
        ]
    );
}

/// A hole that names a raw-identifier variant (`r#type`) is a FILE seam:
/// the query compares `type`, so the hole's `r#` must be stripped as well.
#[test]
fn a_hole_naming_a_raw_identifier_variant_widens_to_its_file() {
    let lib = "pub mod k;\npub mod hidden;\n";
    let k = "#[allow(non_camel_case_types)]\npub enum Kind { r#type, B }\n";
    let hidden = "pub fn h() -> u8 { my_macro!(E::r#type) }\n";
    let g = graph(&[
        ("a/src/lib.rs", lib),
        ("a/src/k.rs", k),
        ("a/src/hidden.rs", hidden),
    ]);
    let e = find_symbols(&g, "a::k::Kind", Some(SymbolKind::Enum));
    let got = classes(&g, &enum_seams(&g, &e));
    assert!(
        got.contains(&(SeamClass::File, "a/src/hidden.rs".into(), 0)),
        "{got:?}"
    );
}

/// The whole text of the seams, one line each.
fn lines(g: &CodeGraph, seams: &[Seam]) -> String {
    seams
        .iter()
        .map(|s| {
            format!(
                "{:?} {}:{} {}\n",
                s.class,
                unit_path(g, s.unit),
                s.line,
                s.why
            )
        })
        .collect()
}

/// Two enums, several sites in one file that each widen to it, a twin
/// whose variant is ambiguous outside a match, and the crate root used.
#[test]
fn the_seams_of_a_small_workspace_are_these() {
    let lib = "pub mod k;\npub mod many;\npub mod twin;\npub mod other;\nmacro_rules! m { () => {} }\npub use k::Kind as Again;\n";
    let k = "pub enum Kind { A, B }\npub enum Colour { Red }\n";
    let many = "type K = crate::k::Kind;\n\
pub fn f(k: K) -> u8 { match k { K::A => 1, K::B => 2 } }\n\
pub fn g() { m!(Kind, A) }\n\
pub fn h(k: K) -> u8 { match k { K::B => 1, _ => 2 } }\n";
    let twin = "#[cfg(unix)]\nuse crate::k::Kind as T;\n#[cfg(not(unix))]\nmod t { pub enum T { A } }\n#[cfg(not(unix))]\nuse t::T;\n\
pub fn f() { let _x = T::A; }\n";
    let other = "pub fn o() { unknown!(Red) }\npub fn p(x: crate::k::Colour) -> u8 { match x { crate::k::Colour::Red => 1 } }\n";
    let g = graph(&[
        ("a/src/lib.rs", lib),
        ("a/src/k.rs", k),
        ("a/src/many.rs", many),
        ("a/src/twin.rs", twin),
        ("a/src/other.rs", other),
    ]);
    let e = find_symbols(&g, "a::k::Kind", Some(SymbolKind::Enum));
    assert_eq!(lines(&g, &enum_seams(&g, &e)), ENUM_WANT);
    assert_eq!(lines(&g, &symbol_seams(&g, &e)), SYMBOL_WANT);
    let root = find_symbols(&g, "a", None);
    assert_eq!(lines(&g, &symbol_seams(&g, &root)), "");
    let c = find_symbols(&g, "a::k::Colour", Some(SymbolKind::Enum));
    assert_eq!(lines(&g, &enum_seams(&g, &c)), COLOUR_WANT);
}

/// A crate is named as written, or with `_` for each `-`.
#[test]
fn a_library_is_found_by_the_name_rust_code_uses() {
    let g = link_files(&[
        ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
        ("a/Cargo.toml", "[package]\nname = \"one-two\"\n"),
        ("a/src/lib.rs", "pub fn f() {}\n"),
    ])
    .expect("links")
    .graph;
    for name in ["one-two::f", "one_two::f"] {
        assert_eq!(find_symbols(&g, name, None).len(), 1, "{name}");
    }
    for name in [
        "one+two::f",
        "one_twx::f",
        "onextwo::f",
        "one_two_::f",
        "one::f",
    ] {
        assert!(find_symbols(&g, name, None).is_empty(), "{name}");
    }
    // The other way round is not a spelling of it.
    let mut under = g.clone();
    under.crates[0].root = b"one_two".to_vec();
    assert!(find_symbols(&under, "one-two::f", None).is_empty());
    // A root that is no plain package name is only itself.
    let mut target = g.clone();
    target.crates[0].root = b"one-two#bin".to_vec();
    assert_eq!(find_symbols(&target, "one-two#bin::f", None).len(), 1);
    assert!(find_symbols(&target, "one_two#bin::f", None).is_empty());
}

const ENUM_WANT: &str = r##"File a/src/many.rs:0 line 2: unresolved (through_type_alias) matches_on link K::A (and 6 more sites in this file)
File a/src/twin.rs:0 line 7: ambiguous refers_to link T::A
"##;
const SYMBOL_WANT: &str = r##"Use a/src/lib.rs:6 imports from a (crate root)
Use a/src/many.rs:1 refers_to from many::K
Use a/src/twin.rs:2 imports from twin
File a/src/many.rs:0 line 2: unresolved (through_type_alias) matches_on link K::A (and 6 more sites in this file)
File a/src/twin.rs:0 line 7: ambiguous refers_to link T::A
"##;
const COLOUR_WANT: &str = r##"Hard a/src/other.rs:2 match in other::p
File a/src/other.rs:0 line 1: macro_call hole: the macro call unknown! is not looked into
"##;

/// A C function named by Rust through a header: a change to either side
/// gives the other as an ABI seam, the header's declaration included.
#[cfg(feature = "c-family")]
#[test]
fn an_abi_link_is_a_seam_of_every_declaration_on_its_c_side() {
    let g = graph(&[
        (
            "a/src/lib.rs",
            "extern \"C\" {\n    pub fn both(x: i32) -> i32;\n}\n",
        ),
        (
            "native/api.h",
            "int both(int x);\nstruct same { int y; };\n",
        ),
        ("native/impl.c", "int both(int x) { return x; }\n"),
    ]);
    let mut all = String::new();
    for i in 0..g.symbols.len() {
        if g.symbols[i].qpath == b"both" {
            all.push_str(&format!(
                "-- {}\n{}",
                unit_path(&g, g.symbols[i].unit),
                lines(&g, &symbol_seams(&g, &[i as u32]))
            ));
        }
    }
    assert_eq!(all, ABI_WANT);
}

#[cfg(feature = "c-family")]
const ABI_WANT: &str = r##"-- native/api.h
Abi a/src/lib.rs:2 the Rust extern item both is joined to it by name (the Rust signature is not compared with the C one)
File native/api.h:0 line 1: declares both; uses inside C-family function bodies are not facts
File native/impl.c:0 line 1: declares both; uses inside C-family function bodies are not facts
-- native/impl.c
Abi a/src/lib.rs:2 the Rust extern item both is joined to it by name (the Rust signature is not compared with the C one)
File native/api.h:0 line 1: declares both; uses inside C-family function bodies are not facts
File native/impl.c:0 line 1: declares both; uses inside C-family function bodies are not facts
-- a/src/lib.rs
Abi native/api.h:1 the C-family declaration both is joined to it by name (the Rust signature is not compared with the C one)
Abi native/impl.c:1 the C-family declaration both is joined to it by name (the Rust signature is not compared with the C one)
"##;
