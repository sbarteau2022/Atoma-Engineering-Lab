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
