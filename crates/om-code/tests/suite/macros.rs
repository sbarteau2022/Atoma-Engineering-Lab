//! Standard expression macros parsed as expressions, every other macro call
//! a hole with its claimed references, and both counted.
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19.

use crate::common::{parsed, slice};
use om_harness::ir::code_graph::{HoleKind, Place, UnitFacts};

fn paths(f: &UnitFacts, place: &Place) -> Vec<String> {
    f.references
        .iter()
        .filter(|r| std::mem::discriminant(&r.place) == std::mem::discriminant(place))
        .map(|r| r.path.text())
        .collect()
}

#[test]
fn macros_standard_ones_are_parsed_as_expressions() {
    let f = parsed(
        "fn f() {\n\
         assert_eq!(a, Foo::B);\n\
         std::println!(\"{}\", core::mem::size_of::<Bar>());\n\
         let v = vec![0u8; n];\n\
         let w = vec![p, q,];\n\
         debug_assert!(ok(), \"msg {}\", Baz::C);\n\
         todo!();\n\
         }",
    );
    assert!(f.holes.is_empty(), "{:?}", f.holes);
    assert_eq!(f.expr_macros, 6);
    let exprs = paths(&f, &Place::Expr);
    for p in [
        "a",
        "Foo::B",
        "core::mem::size_of",
        "n",
        "p",
        "q",
        "ok",
        "Baz::C",
    ] {
        assert!(exprs.contains(&p.to_string()), "{p} in {exprs:?}");
    }
    assert!(paths(&f, &Place::Type).contains(&"Bar".to_string()));
}

#[test]
fn macros_named_format_arguments_give_only_their_value() {
    let f = parsed("fn f() { println!(\"{x}\", x = Foo::new()); }");
    let exprs = paths(&f, &Place::Expr);
    assert_eq!(exprs, vec!["Foo::new".to_string()]);
    assert_eq!(f.expr_macros, 1);
}

#[test]
fn macros_matches_is_a_match_that_catches_all() {
    let src = "fn f(e: E) -> bool { matches!(e, E::A | E::B(_) if g()) }";
    let f = parsed(src);
    assert_eq!(f.matches.len(), 1);
    let m = &f.matches[0];
    assert!(m.catch_all);
    assert_eq!(slice(src, m.span), "matches!(e, E::A | E::B(_) if g())");
    let arms: Vec<String> = m
        .arms
        .iter()
        .map(|a| f.references[*a as usize].path.text())
        .collect();
    assert_eq!(arms, vec!["E::A".to_string(), "E::B".to_string()]);
    assert!(
        paths(&f, &Place::Expr).contains(&"g".to_string()),
        "the guard is read"
    );
}

#[test]
fn macros_others_are_holes_with_claimed_references() {
    let src = "fn f() {\n\
               my_macro!(a::b, c, 'life, $d, fn, self::e, ::g::h, 42);\n\
               other::println!(x);\n\
               println!(a b);\n\
               }";
    let f = parsed(src);
    assert_eq!(f.expr_macros, 0);
    assert_eq!(f.holes.len(), 3);
    let h = &f.holes[0];
    let HoleKind::MacroCall { path } = &h.kind else {
        panic!("a Rust unit's hole is a macro call");
    };
    assert_eq!(path.text(), "my_macro");
    let claimed: Vec<String> = h.claimed.iter().map(|c| c.path.text()).collect();
    assert_eq!(claimed, vec!["a::b", "c", "self::e", "::g::h"]);
    for c in &h.claimed {
        let written: String = slice(src, c.span)
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        assert_eq!(written, c.path.text());
    }
    assert_eq!(
        slice(src, h.span),
        "my_macro!(a::b, c, 'life, $d, fn, self::e, ::g::h, 42)"
    );
    let HoleKind::MacroCall { path } = &f.holes[1].kind else {
        panic!("a Rust unit's hole is a macro call");
    };
    assert_eq!(
        path.text(),
        "other::println",
        "only std, core and alloc roots are standard"
    );
    let HoleKind::MacroCall { path } = &f.holes[2].kind else {
        panic!("a Rust unit's hole is a macro call");
    };
    assert_eq!(
        path.text(),
        "println",
        "a standard macro whose tokens do not parse is a hole"
    );
    // Paths inside a hole are claimed, never references.
    assert!(paths(&f, &Place::Expr).is_empty());
}

#[test]
fn macros_a_match_inside_a_hole_is_not_seen() {
    let f = parsed("fn f() { m!(match x { A => 1 }); }");
    assert!(f.matches.is_empty());
    assert_eq!(f.holes.len(), 1);
}

#[test]
fn macros_rules_definitions_are_symbols_whose_bodies_are_holes() {
    // Packet CODE-2: a `macro_rules!` body is code nobody parsed, so it is a
    // hole inside its symbol, with the names it writes claimed (none after
    // `$`).
    let src = "#[macro_export]\nmacro_rules! m { ($x:expr) => { $x + undefined_name } }\nmacro_rules! n { () => {} }";
    let f = parsed(src);
    assert_eq!(f.holes.len(), 2);
    assert_eq!(f.holes[0].enclosing, Some(0));
    assert_eq!(f.holes[1].enclosing, Some(1));
    let claimed: Vec<String> = f.holes[0].claimed.iter().map(|c| c.path.text()).collect();
    assert_eq!(claimed, ["expr", "undefined_name"]);
    assert!(f.holes[1].claimed.is_empty());
    assert_eq!(f.symbols.len(), 2);
    assert_eq!(f.symbols[0].name, b"m");
    assert_eq!(
        f.symbols[0].visibility,
        om_harness::ir::code_graph::Visibility::Public
    );
    assert_eq!(
        f.symbols[1].visibility,
        om_harness::ir::code_graph::Visibility::Private
    );
    assert!(f.references.is_empty());
}
