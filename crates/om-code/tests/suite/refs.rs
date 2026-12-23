//! References, matches and symbols on small written sources: the places,
//! the catch-all rule, imports, impls and containment.
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19.

use crate::common::{parsed, slice};
use om_harness::ir::code_graph::{Place, SymbolKind, Visibility};

fn catch_all(arms: &str) -> bool {
    let f = parsed(&format!("fn f(e: E) -> u8 {{ match e {{ {arms} }} }}"));
    assert_eq!(f.matches.len(), 1);
    f.matches[0].catch_all
}

#[test]
fn refs_catch_all_rule() {
    assert!(!catch_all("E::A => 1, E::B(x) => 2, E::C { .. } => 3"));
    assert!(catch_all("E::A => 1, _ => 2"));
    assert!(catch_all("E::A => 1, other => 2"));
    assert!(catch_all("E::A => 1, _other => 2"));
    assert!(
        !catch_all("E::A => 1, Other => 2"),
        "an upper-case identifier may be a variant"
    );
    assert!(
        !catch_all("E::A => 1, x if x.ok() => 2"),
        "a guarded arm does not catch all"
    );
    assert!(!catch_all("E::A => 1, _ if g() => 2"));
    assert!(catch_all("E::A => 1, ref x => 2"));
    assert!(catch_all("E::A => 1, mut X => 2"));
    assert!(catch_all("E::A => 1, x @ _ => 2"));
    assert!(!catch_all("E::A => 1, x @ E::B => 2"));
    assert!(catch_all("E::A | _ => 1"));
    assert!(catch_all("(_) => 1"));
    assert!(catch_all("&_ => 1"));
    assert!(catch_all("(E::A, _) => 1, (_, ..) => 2"));
    assert!(!catch_all("(E::A, _) => 1, (_, E::B) => 2"));
    assert!(!catch_all("Some(_) => 1, None => 2"));
}

#[test]
fn refs_match_arms_hold_only_pattern_paths() {
    let src = "fn f(e: E) -> u8 { match e.k() { E::A if g(E::Z) => h(E::Y), E::B(Inner::C) => 2, Self::D { x: X::E } => 3, Lone => 4 } }";
    let f = parsed(src);
    let m = &f.matches[0];
    let arms: Vec<String> = m
        .arms
        .iter()
        .map(|a| f.references[*a as usize].path.text())
        .collect();
    assert_eq!(
        arms,
        ["E::A", "E::B", "Inner::C", "Self::D", "X::E", "Lone"]
    );
    for a in &m.arms {
        assert_eq!(f.references[*a as usize].place, Place::Pattern);
    }
    let exprs: Vec<String> = f
        .references
        .iter()
        .filter(|r| r.place == Place::Expr)
        .map(|r| r.path.text())
        .collect();
    assert_eq!(exprs, ["e", "g", "E::Z", "h", "E::Y"]);
    let methods: Vec<String> = f
        .references
        .iter()
        .filter(|r| r.place == Place::MethodCallName)
        .map(|r| r.path.text())
        .collect();
    assert_eq!(methods, ["k"]);
}

#[test]
fn refs_imports_with_aliases_and_globs() {
    let src = "use ::a::b::{c as d, e::*, self, f};\nextern crate g as h;\nuse super::i;";
    let f = parsed(src);
    let got: Vec<(String, Option<String>, bool, &str)> = f
        .references
        .iter()
        .map(|r| match &r.place {
            Place::Import { alias, glob } => (
                r.path.text(),
                alias
                    .as_ref()
                    .map(|a| String::from_utf8_lossy(a).to_string()),
                *glob,
                slice(src, r.span),
            ),
            other => panic!("not an import: {other:?}"),
        })
        .collect();
    assert_eq!(
        got,
        vec![
            (
                "::a::b::c".to_string(),
                Some("d".to_string()),
                false,
                "c as d"
            ),
            ("::a::b::e".to_string(), None, true, "*"),
            ("::a::b::self".to_string(), None, false, "self"),
            ("::a::b::f".to_string(), None, false, "f"),
            ("g".to_string(), Some("h".to_string()), false, "g as h"),
            ("super::i".to_string(), None, false, "i"),
        ]
    );
}

#[test]
fn refs_impls_are_named_and_hold_their_items() {
    let src = "struct S<T>(T);\nimpl<T: Clone> fmt::Display for S<T> where T: Copy { fn fmt(&self) {} }\nimpl<T> S<T> { pub const N: u8 = 1; type X = u8; }\nimpl !Send for S<u8> {}";
    let f = parsed(src);
    let names: Vec<(String, SymbolKind)> = (0..f.symbols.len())
        .map(|i| {
            (
                String::from_utf8(f.in_file_path(i).expect("path")).expect("UTF-8"),
                f.symbols[i].kind,
            )
        })
        .collect();
    assert_eq!(
        names,
        vec![
            ("S".to_string(), SymbolKind::Struct),
            ("<impl fmt::Display for S<T>>".to_string(), SymbolKind::Impl),
            (
                "<impl fmt::Display for S<T>>::fmt".to_string(),
                SymbolKind::Function
            ),
            ("<impl S<T>>".to_string(), SymbolKind::Impl),
            ("<impl S<T>>::N".to_string(), SymbolKind::Const),
            ("<impl S<T>>::X".to_string(), SymbolKind::TypeAlias),
            ("<impl !Send for S<u8>>".to_string(), SymbolKind::Impl),
        ]
    );
    let places: Vec<(String, &Place)> = f
        .references
        .iter()
        .filter(|r| matches!(r.place, Place::ImplTrait | Place::ImplSelf))
        .map(|r| (r.path.text(), &r.place))
        .collect();
    assert_eq!(
        places,
        vec![
            ("fmt::Display".to_string(), &Place::ImplTrait),
            ("S".to_string(), &Place::ImplSelf),
            ("S".to_string(), &Place::ImplSelf),
            ("Send".to_string(), &Place::ImplTrait),
            ("S".to_string(), &Place::ImplSelf),
        ]
    );
    // The bound and the generic argument are type references.
    let types: Vec<String> = f
        .references
        .iter()
        .filter(|r| r.place == Place::Type)
        .map(|r| r.path.text())
        .collect();
    for t in ["Clone", "T", "Copy", "u8"] {
        assert!(types.contains(&t.to_string()), "{t} in {types:?}");
    }
    assert_eq!(f.symbols[4].visibility, Visibility::Public);
}

#[test]
fn refs_containment_and_inherited_visibility() {
    let src = "pub mod m { pub(crate) fn f() { struct Inner; } pub enum E { A } pub trait T { fn g(); } }";
    let f = parsed(src);
    let rows: Vec<(String, Option<u32>, Visibility)> = (0..f.symbols.len())
        .map(|i| {
            (
                String::from_utf8(f.in_file_path(i).expect("path")).expect("UTF-8"),
                f.symbols[i].parent,
                f.symbols[i].visibility,
            )
        })
        .collect();
    assert_eq!(
        rows,
        vec![
            ("m".to_string(), None, Visibility::Public),
            ("m::f".to_string(), Some(0), Visibility::Restricted),
            ("m::f::Inner".to_string(), Some(1), Visibility::Private),
            ("m::E".to_string(), Some(0), Visibility::Public),
            ("m::E::A".to_string(), Some(3), Visibility::Public),
            ("m::T".to_string(), Some(0), Visibility::Public),
            ("m::T::g".to_string(), Some(5), Visibility::Public),
        ]
    );
    // A reference's enclosing symbol is the innermost item that holds it.
    let g = parsed("fn outer() { let x: Foo = bar(); }");
    for r in &g.references {
        assert_eq!(r.enclosing, Some(0));
    }
}

#[test]
fn refs_cfg_is_not_evaluated_both_sides_are_kept() {
    let f = parsed("#[cfg(unix)]\nfn f() -> u8 { 1 }\n#[cfg(not(unix))]\nfn f() -> u8 { 2 }\n");
    assert_eq!(f.symbols.len(), 2);
    assert_eq!(f.in_file_path(0), f.in_file_path(1));
    assert_ne!(f.symbols[0].body, f.symbols[1].body);
}

#[test]
fn refs_qualified_self_and_turbofish() {
    let f = parsed("fn f() { let _ = <Vec<u8> as Default>::default(); let _ = x.into_iter().collect::<Vec<Y>>(); }");
    let qself: Vec<String> = f
        .references
        .iter()
        .filter(|r| r.path.qself)
        .map(|r| r.path.text())
        .collect();
    assert_eq!(qself, ["Default::default"]);
    let types: Vec<String> = f
        .references
        .iter()
        .filter(|r| r.place == Place::Type)
        .map(|r| r.path.text())
        .collect();
    assert_eq!(types, ["Vec", "u8", "Vec", "Y"]);
}

#[test]
fn refs_a_shorthand_receiver_is_not_a_reference_to_self_type() {
    let src = "impl S { fn a(&self) {} fn b(&mut self) {} fn c(self) {} fn d(self: Box<Self>) {} }";
    let f = parsed(src);
    let types: Vec<(String, &str)> = f
        .references
        .iter()
        .filter(|r| r.place == Place::Type)
        .map(|r| (r.path.text(), slice(src, r.span)))
        .collect();
    assert_eq!(
        types,
        [("Box".to_string(), "Box"), ("Self".to_string(), "Self")],
        "only the written receiver type is a reference"
    );
}
