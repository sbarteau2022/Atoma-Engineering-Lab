//! The whole graph of small workspaces, line by line: every symbol by what
//! defines or holds it, every link with its standing and the `use` lines it
//! went through, and every hole. A change of any resolution rule shows here.
//!
//! Provenance: written in this repository (planted faults, 2026-12-30).

use crate::common::link_files;
use om_code::code_link::{CodeGraph, LinkKind, Site, Standing};

/// One line for each link and hole of `g`, sorted.
fn lines(g: &CodeGraph) -> String {
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    let name = |s: u32| {
        let s = &g.symbols[s as usize];
        let c = &g.crates[s.krate as usize];
        match s.qpath.is_empty() {
            true => text(&c.target),
            false => format!("{}::{}", text(&c.target), text(&s.qpath)),
        }
    };
    let file = |unit: u32| text(&g.units[unit as usize].path);
    let at = |s: &Site| format!("{}:{}", file(s.unit), s.line);
    let mut out = Vec::new();
    for l in &g.proven {
        let (from, to) = (name(l.from), name(l.to));
        if matches!(l.kind, LinkKind::Defines | LinkKind::Contains) {
            out.push(format!("{:?} {from} -> {to}", l.kind));
            continue;
        }
        let mut line = format!("{:?} {from} -> {to} @{}", l.kind, at(&l.site));
        if l.catch_all {
            line.push_str(" catch-all");
        }
        for h in &l.via {
            let src = &g.units[h.unit as usize];
            line.push_str(&format!(" via {}+{}", text(&src.path), h.span.start));
        }
        out.push(line);
    }
    for l in &g.claimed {
        let standing = match &l.standing {
            Standing::Ambiguous { candidates } => {
                let c: Vec<_> = candidates.iter().map(|&s| name(s)).collect();
                format!("ambiguous [{}]", c.join(", "))
            }
            Standing::Unproven { candidates } => {
                let c: Vec<_> = candidates.iter().map(|&s| name(s)).collect();
                format!("unproven [{}]", c.join(", "))
            }
            Standing::ByName { candidates } => format!("by name ({candidates})"),
            Standing::External => "external".into(),
            Standing::Unresolved { reason } => format!("unresolved {reason:?}"),
        };
        let catch = if l.catch_all { " catch-all" } else { "" };
        out.push(format!(
            "{:?}? {} {} @{}{catch}: {standing}",
            l.kind,
            name(l.from),
            l.path.text(),
            at(&l.site),
        ));
    }
    for h in &g.holes {
        let names: Vec<_> = h.names.iter().map(|n| text(n)).collect();
        out.push(format!(
            "hole {:?} {}:{} [{}] {}",
            h.kind,
            file(h.unit),
            h.line,
            names.join(","),
            text(&h.detail)
        ));
    }
    out.sort();
    out.join("\n") + "\n"
}

const WS: &str = "[workspace]\nmembers = [\"a\", \"b\"]\n";
const A: &str = "[package]\nname = \"a\"\nversion = \"0.1.0\"\n";
const B: &str = "[package]\nname = \"b\"\nversion = \"0.1.0\"\n\n[dependencies]\na = { path = \"../a\" }\nserde = \"1\"\n";

#[test]
fn the_graph_of_a_small_workspace_is_this_one() {
    let a_lib = r#"pub mod shapes;
mod inline {
    pub mod deeper;
}
#[path = "odd/place.rs"]
pub mod placed;
pub mod dir;
mod gone;
mod twice;
#[path = "x.rs"]
mod here {}
fn outer() { mod hidden; }
#[macro_use]
mod macros;
pub use crate::macros::mymacro;
"#;
    let a_shapes = r#"pub struct Square;
pub trait Area {
    const SIDES: u32;
    fn area(&self) -> u32;
    fn twice(&self) -> u32 { Self::area(&1) * 2 }
    fn sides() -> u32 { Self::SIDES }
}
impl Area for Square {
    const SIDES: u32 = 4;
    fn area(&self) -> u32 { Self::SIDES }
}
pub enum Kind {
    Round = 1,
    Flat = Self::Round as isize + 1,
}
impl Kind {
    pub fn make() -> Kind { Self::Round }
}
pub type Alias = Square;
pub fn Area() {}
impl Square {
    pub fn nest() { mod inner { pub fn g() { Self::area() } } }
}
impl Area for String {
    const SIDES: u32 = 0;
    fn area(&self) -> u32 { Self::new(); 0 }
}
pub fn free() {
    let s = Square;
    s.area();
    s.twice();
    Square::area(&s);
    Square::twice(&s);
    Square::nothing();
    Alias::area(&s);
    Area::area(&s);
    Area::nothing(&s);
    <Square as Area>::area(&s);
    Kind::make();
    free::inside();
    String::from("x");
    std::mem::drop(s);
    ::core::mem::drop(1);
    ::nowhere::f();
    <Square>::thing();
}
"#;
    let a_deeper = "pub fn down() { super::super::shapes::free(); self::down(); super::down(); super::super::super::x(); }\n";
    let a_placed = "mod below;\npub fn here() { below::f(); }\n";
    let a_below = "pub fn f() {}\n";
    let a_dir = "pub mod inner;\n";
    let a_inner = "pub fn g() {}\n";
    let a_twice = "";
    let a_macros = "#[macro_export]\nmacro_rules! mymacro { () => {}; }\n";
    let b_lib = r#"use a::shapes::{self, Area as _, Kind};
use a::shapes::Square as Block;
use a::{mymacro, placed::here};
use a::absent::Thing;
use serde::Serialize;
use self::{two as again};
mod glob;
mod two;
mod calls;
#[cfg(unix)]
#[path = "y/z.rs"]
mod pick;
#[cfg(windows)]
#[path = "x/a.rs"]
mod pick;
pub fn top(k: Kind, b: Block) {
    match k { Kind::Round => 1, _ => 2 };
    match k { Kind::Flat => 1, Kind::Round => 2 };
    shapes::free();
    again::value();
    again::Name;
    Block.area();
    b.sides();
}
"#;
    let b_two = r#"#[cfg(unix)]
pub struct Name;
#[cfg(windows)]
pub struct Name;
#[cfg(unix)]
pub fn value() {}
#[cfg(windows)]
pub fn value() {}
#[cfg(target_os = "linux")]
pub fn value() {}
#[cfg(unix)]
pub const BOTH: u32 = 0;
#[cfg(windows)]
pub const BOTH: u32 = 1;
pub mod Mix {}
pub fn Mix() {}
pub fn lone() {}
pub mod lone {}
pub fn only() {}
pub fn inner() { use serde::*; qqq(); }
impl Name {
    pub fn q() { Self::q(); }
}
"#;
    let pick = "pub use crate::two::only;\n";
    let b_calls = r#"use crate::two::Name;
use crate::two::value;
use crate::two::Mix;
use crate::two::{self};
use self as me;
use crate::glob::plain::*;
use crate::pick::*;
pub fn g() {
    only();
    zzz();
}
pub fn f(n: u32) {
    value();
    two::BOTH;
    two::Name;
    two::Mix();
    two::lone::missing();
    me::f(0);
    match n { two::BOTH => 1, _ => 2 };
}
"#;
    let b_glob = r#"use serde::*;
use crate::two::*;
mod sub {
    pub use crate::two::lone;
}
use sub::*;
pub fn f() {
    lone();
    unknown();
    Vec::<u8>::new();
}
mod macros_here {
    make_items!();
    pub fn g() { missing(); }
}
mod plain {
    pub use serde::*;
}
pub fn h() {
    macros_here::missing();
    plain::missing();
    plain::g();
}
"#;
    let files = [
        ("Cargo.toml", WS),
        ("a/Cargo.toml", A),
        ("a/src/lib.rs", a_lib),
        ("a/src/shapes.rs", a_shapes),
        ("a/src/inline/deeper.rs", a_deeper),
        ("a/src/odd/place.rs", a_placed),
        ("a/src/odd/below.rs", a_below),
        ("a/src/dir/mod.rs", a_dir),
        ("a/src/dir/inner.rs", a_inner),
        ("a/src/twice.rs", a_twice),
        ("a/src/twice/mod.rs", a_twice),
        ("a/src/macros.rs", a_macros),
        ("b/Cargo.toml", B),
        ("b/src/lib.rs", b_lib),
        ("b/src/two.rs", b_two),
        ("b/src/calls.rs", b_calls),
        ("b/src/glob.rs", b_glob),
        ("b/src/x/a.rs", pick),
        ("b/src/y/z.rs", pick),
    ];
    let g = link_files(&files).expect("links").graph;
    let got = lines(&g);
    assert!(got == WANT, "{got}");
}

const WANT: &str = r#"Calls a::inline::deeper::down -> a::inline::deeper::down @a/src/inline/deeper.rs:1
Calls a::inline::deeper::down -> a::shapes::free @a/src/inline/deeper.rs:1
Calls a::placed::here -> a::placed::below::f @a/src/odd/place.rs:2
Calls a::shapes::Area::twice -> a::shapes::Area::area @a/src/shapes.rs:5
Calls a::shapes::free -> a::shapes::<impl Area for Square>::area @a/src/shapes.rs:32
Calls a::shapes::free -> a::shapes::<impl Kind>::make @a/src/shapes.rs:39
Calls a::shapes::free -> a::shapes::Area::area @a/src/shapes.rs:36
Calls a::shapes::free -> a::shapes::Area::area @a/src/shapes.rs:38
Calls a::shapes::free -> a::shapes::Area::twice @a/src/shapes.rs:33
Calls b::calls::f -> b::calls::f @b/src/calls.rs:18 via b/src/calls.rs+94
Calls b::calls::f -> b::two::Mix @b/src/calls.rs:16 via b/src/calls.rs+83
Calls b::calls::g -> b::two::only @b/src/calls.rs:9 via b/src/calls.rs+150 via b/src/x/a.rs+20
Calls b::glob::f -> b::two::lone @b/src/glob.rs:8 via b/src/glob.rs+30
Calls b::top -> a::shapes::free @b/src/lib.rs:19 via b/src/lib.rs+16
Calls? a::shapes::free area @a/src/shapes.rs:30: by name (3)
Calls? a::shapes::free twice @a/src/shapes.rs:31: by name (1)
Calls? b::calls::f value @b/src/calls.rs:13: ambiguous [b::two::value, b::two::value, b::two::value]
Calls? b::top again::value @b/src/lib.rs:20: ambiguous [b::two::value, b::two::value, b::two::value]
Calls? b::top area @b/src/lib.rs:22: by name (3)
Calls? b::top sides @b/src/lib.rs:23: by name (1)
Contains a::outer -> a::outer::hidden
Contains a::shapes::<impl Area for Square> -> a::shapes::<impl Area for Square>::SIDES
Contains a::shapes::<impl Area for Square> -> a::shapes::<impl Area for Square>::area
Contains a::shapes::<impl Area for String> -> a::shapes::<impl Area for String>::SIDES
Contains a::shapes::<impl Area for String> -> a::shapes::<impl Area for String>::area
Contains a::shapes::<impl Kind> -> a::shapes::<impl Kind>::make
Contains a::shapes::<impl Square> -> a::shapes::<impl Square>::nest
Contains a::shapes::<impl Square>::nest -> a::shapes::<impl Square>::nest::inner
Contains a::shapes::Area -> a::shapes::Area::SIDES
Contains a::shapes::Area -> a::shapes::Area::area
Contains a::shapes::Area -> a::shapes::Area::sides
Contains a::shapes::Area -> a::shapes::Area::twice
Contains a::shapes::Kind -> a::shapes::Kind::Flat
Contains a::shapes::Kind -> a::shapes::Kind::Round
Contains b::two::<impl Name> -> b::two::<impl Name>::q
Defines a -> a::dir
Defines a -> a::gone
Defines a -> a::here
Defines a -> a::inline
Defines a -> a::macros
Defines a -> a::outer
Defines a -> a::placed
Defines a -> a::shapes
Defines a -> a::twice
Defines a::dir -> a::dir::inner
Defines a::dir::inner -> a::dir::inner::g
Defines a::inline -> a::inline::deeper
Defines a::inline::deeper -> a::inline::deeper::down
Defines a::macros -> a::macros::mymacro
Defines a::placed -> a::placed::below
Defines a::placed -> a::placed::here
Defines a::placed::below -> a::placed::below::f
Defines a::shapes -> a::shapes::<impl Area for Square>
Defines a::shapes -> a::shapes::<impl Area for String>
Defines a::shapes -> a::shapes::<impl Kind>
Defines a::shapes -> a::shapes::<impl Square>
Defines a::shapes -> a::shapes::Alias
Defines a::shapes -> a::shapes::Area
Defines a::shapes -> a::shapes::Area
Defines a::shapes -> a::shapes::Kind
Defines a::shapes -> a::shapes::Square
Defines a::shapes -> a::shapes::free
Defines a::shapes::<impl Square>::nest::inner -> a::shapes::<impl Square>::nest::inner::g
Defines b -> b::calls
Defines b -> b::glob
Defines b -> b::pick
Defines b -> b::pick
Defines b -> b::top
Defines b -> b::two
Defines b::calls -> b::calls::f
Defines b::calls -> b::calls::g
Defines b::glob -> b::glob::f
Defines b::glob -> b::glob::h
Defines b::glob -> b::glob::macros_here
Defines b::glob -> b::glob::plain
Defines b::glob -> b::glob::sub
Defines b::glob::macros_here -> b::glob::macros_here::g
Defines b::two -> b::two::<impl Name>
Defines b::two -> b::two::BOTH
Defines b::two -> b::two::BOTH
Defines b::two -> b::two::Mix
Defines b::two -> b::two::Mix
Defines b::two -> b::two::Name
Defines b::two -> b::two::Name
Defines b::two -> b::two::inner
Defines b::two -> b::two::lone
Defines b::two -> b::two::lone
Defines b::two -> b::two::only
Defines b::two -> b::two::value
Defines b::two -> b::two::value
Defines b::two -> b::two::value
Implements a::shapes::<impl Area for Square> -> a::shapes::Area @a/src/shapes.rs:8
Implements a::shapes::<impl Area for String> -> a::shapes::Area @a/src/shapes.rs:24
Imports a -> a::macros::mymacro @a/src/lib.rs:15 via a/src/lib.rs+230
Imports b -> a::macros::mymacro @b/src/lib.rs:3 via b/src/lib.rs+80
Imports b -> a::placed::here @b/src/lib.rs:3 via b/src/lib.rs+97
Imports b -> a::shapes @b/src/lib.rs:1 via b/src/lib.rs+16
Imports b -> a::shapes::Area @b/src/lib.rs:1 via b/src/lib.rs+22
Imports b -> a::shapes::Area @b/src/lib.rs:1 via b/src/lib.rs+22
Imports b -> a::shapes::Kind @b/src/lib.rs:1 via b/src/lib.rs+33
Imports b -> a::shapes::Square @b/src/lib.rs:2 via b/src/lib.rs+55
Imports b -> b::two @b/src/lib.rs:6 via b/src/lib.rs+159
Imports b::calls -> b::calls @b/src/calls.rs:5 via b/src/calls.rs+94
Imports b::calls -> b::glob::plain @b/src/calls.rs:6 via b/src/calls.rs+130
Imports b::calls -> b::two @b/src/calls.rs:4 via b/src/calls.rs+83
Imports b::calls -> b::two::Mix @b/src/calls.rs:3 via b/src/calls.rs+61
Imports b::calls -> b::two::Mix @b/src/calls.rs:3 via b/src/calls.rs+61
Imports b::glob -> b::glob::sub @b/src/glob.rs:6 via b/src/glob.rs+84
Imports b::glob -> b::two @b/src/glob.rs:2 via b/src/glob.rs+30
Imports b::glob::sub -> b::two::lone @b/src/glob.rs:4 via b/src/glob.rs+67
Imports b::glob::sub -> b::two::lone @b/src/glob.rs:4 via b/src/glob.rs+67
Imports b::pick -> b::two::only @b/src/x/a.rs:1 via b/src/x/a.rs+20
Imports b::pick -> b::two::only @b/src/y/z.rs:1 via b/src/y/z.rs+20
Imports? b a::absent::Thing @b/src/lib.rs:4: unresolved NoSuchMember
Imports? b serde::Serialize @b/src/lib.rs:5: external
Imports? b::calls crate::pick @b/src/calls.rs:7: ambiguous [b::pick, b::pick]
Imports? b::calls crate::two::Name @b/src/calls.rs:1: ambiguous [b::two::Name, b::two::Name]
Imports? b::calls crate::two::value @b/src/calls.rs:2: ambiguous [b::two::value, b::two::value, b::two::value]
Imports? b::glob serde @b/src/glob.rs:1: external
Imports? b::glob::plain serde @b/src/glob.rs:17: external
Imports? b::two::inner serde @b/src/two.rs:20: external
MatchesOn b::top -> a::shapes::Kind @b/src/lib.rs:17 catch-all via b/src/lib.rs+33
MatchesOn b::top -> a::shapes::Kind @b/src/lib.rs:18 via b/src/lib.rs+33
MatchesOn? b::calls::f two::BOTH @b/src/calls.rs:19 catch-all: ambiguous [b::two::BOTH, b::two::BOTH]
RefersTo a::shapes::<impl Area for Square> -> a::shapes::Square @a/src/shapes.rs:8
RefersTo a::shapes::<impl Area for Square>::area -> a::shapes::<impl Area for Square>::SIDES @a/src/shapes.rs:10
RefersTo a::shapes::<impl Kind> -> a::shapes::Kind @a/src/shapes.rs:16
RefersTo a::shapes::<impl Kind>::make -> a::shapes::Kind @a/src/shapes.rs:17
RefersTo a::shapes::<impl Kind>::make -> a::shapes::Kind::Round @a/src/shapes.rs:17
RefersTo a::shapes::<impl Square> -> a::shapes::Square @a/src/shapes.rs:21
RefersTo a::shapes::Alias -> a::shapes::Square @a/src/shapes.rs:19
RefersTo a::shapes::Area::sides -> a::shapes::Area::SIDES @a/src/shapes.rs:6
RefersTo a::shapes::Kind::Flat -> a::shapes::Kind::Round @a/src/shapes.rs:14
RefersTo a::shapes::free -> a::shapes::Square @a/src/shapes.rs:29
RefersTo a::shapes::free -> a::shapes::Square @a/src/shapes.rs:38
RefersTo a::shapes::free -> a::shapes::Square @a/src/shapes.rs:45
RefersTo b::top -> a::shapes::Kind @b/src/lib.rs:16 via b/src/lib.rs+33
RefersTo b::top -> a::shapes::Kind::Flat @b/src/lib.rs:18 via b/src/lib.rs+33
RefersTo b::top -> a::shapes::Kind::Round @b/src/lib.rs:17 via b/src/lib.rs+33
RefersTo b::top -> a::shapes::Kind::Round @b/src/lib.rs:18 via b/src/lib.rs+33
RefersTo b::top -> a::shapes::Square @b/src/lib.rs:16 via b/src/lib.rs+55
RefersTo b::top -> a::shapes::Square @b/src/lib.rs:22 via b/src/lib.rs+55
RefersTo? a::inline::deeper::down super::down @a/src/inline/deeper.rs:1: unresolved NoSuchMember
RefersTo? a::inline::deeper::down super::super::super::x @a/src/inline/deeper.rs:1: unresolved SuperAboveRoot
RefersTo? a::shapes::<impl Area for Square>::SIDES u32 @a/src/shapes.rs:9: external
RefersTo? a::shapes::<impl Area for Square>::area u32 @a/src/shapes.rs:10: external
RefersTo? a::shapes::<impl Area for String> String @a/src/shapes.rs:24: external
RefersTo? a::shapes::<impl Area for String>::SIDES u32 @a/src/shapes.rs:25: external
RefersTo? a::shapes::<impl Area for String>::area Self::new @a/src/shapes.rs:26: external
RefersTo? a::shapes::<impl Area for String>::area u32 @a/src/shapes.rs:26: external
RefersTo? a::shapes::<impl Square>::nest::inner::g Self::area @a/src/shapes.rs:22: unresolved SelfNotResolved
RefersTo? a::shapes::Area::SIDES u32 @a/src/shapes.rs:3: external
RefersTo? a::shapes::Area::area u32 @a/src/shapes.rs:4: external
RefersTo? a::shapes::Area::sides u32 @a/src/shapes.rs:6: external
RefersTo? a::shapes::Area::twice u32 @a/src/shapes.rs:5: external
RefersTo? a::shapes::Kind::Flat isize @a/src/shapes.rs:14: external
RefersTo? a::shapes::free ::core::mem::drop @a/src/shapes.rs:43: external
RefersTo? a::shapes::free ::nowhere::f @a/src/shapes.rs:44: unresolved NoSuchName
RefersTo? a::shapes::free ::thing @a/src/shapes.rs:45: unresolved QualifiedSelf
RefersTo? a::shapes::free Alias::area @a/src/shapes.rs:35: unresolved ThroughTypeAlias
RefersTo? a::shapes::free Area::nothing @a/src/shapes.rs:37: unresolved AssocNotFound
RefersTo? a::shapes::free Square::nothing @a/src/shapes.rs:34: unresolved AssocNotFound
RefersTo? a::shapes::free String::from @a/src/shapes.rs:41: external
RefersTo? a::shapes::free free::inside @a/src/shapes.rs:40: unresolved ThroughValue
RefersTo? a::shapes::free s @a/src/shapes.rs:30: unresolved NoSuchName
RefersTo? a::shapes::free s @a/src/shapes.rs:31: unresolved NoSuchName
RefersTo? a::shapes::free s @a/src/shapes.rs:32: unresolved NoSuchName
RefersTo? a::shapes::free s @a/src/shapes.rs:33: unresolved NoSuchName
RefersTo? a::shapes::free s @a/src/shapes.rs:35: unresolved NoSuchName
RefersTo? a::shapes::free s @a/src/shapes.rs:36: unresolved NoSuchName
RefersTo? a::shapes::free s @a/src/shapes.rs:37: unresolved NoSuchName
RefersTo? a::shapes::free s @a/src/shapes.rs:38: unresolved NoSuchName
RefersTo? a::shapes::free s @a/src/shapes.rs:42: unresolved NoSuchName
RefersTo? a::shapes::free std::mem::drop @a/src/shapes.rs:42: external
RefersTo? b::calls::f n @b/src/calls.rs:19: unresolved ExternalGlobInScope
RefersTo? b::calls::f two::BOTH @b/src/calls.rs:14: ambiguous [b::two::BOTH, b::two::BOTH]
RefersTo? b::calls::f two::BOTH @b/src/calls.rs:19: ambiguous [b::two::BOTH, b::two::BOTH]
RefersTo? b::calls::f two::Name @b/src/calls.rs:15: ambiguous [b::two::Name, b::two::Name]
RefersTo? b::calls::f two::lone::missing @b/src/calls.rs:17: unresolved NoSuchMember
RefersTo? b::calls::f u32 @b/src/calls.rs:12: external
RefersTo? b::calls::g zzz @b/src/calls.rs:10: unresolved ExternalGlobInScope
RefersTo? b::glob::f Vec::new @b/src/glob.rs:10: external
RefersTo? b::glob::f u8 @b/src/glob.rs:10: external
RefersTo? b::glob::f unknown @b/src/glob.rs:9: unresolved ExternalGlobInScope
RefersTo? b::glob::h macros_here::missing @b/src/glob.rs:20: unresolved MacroInScope
RefersTo? b::glob::h plain::g @b/src/glob.rs:22: unresolved ExternalGlobInScope
RefersTo? b::glob::h plain::missing @b/src/glob.rs:21: unresolved ExternalGlobInScope
RefersTo? b::glob::macros_here::g missing @b/src/glob.rs:14: unresolved MacroInScope
RefersTo? b::top again::Name @b/src/lib.rs:21: ambiguous [b::two::Name, b::two::Name]
RefersTo? b::top b @b/src/lib.rs:23: unresolved NoSuchName
RefersTo? b::top k @b/src/lib.rs:17: unresolved NoSuchName
RefersTo? b::top k @b/src/lib.rs:18: unresolved NoSuchName
RefersTo? b::two::<impl Name> Name @b/src/two.rs:21: ambiguous [b::two::Name, b::two::Name]
RefersTo? b::two::<impl Name>::q Self::q @b/src/two.rs:22: unresolved SelfNotResolved
RefersTo? b::two::BOTH u32 @b/src/two.rs:12: external
RefersTo? b::two::BOTH u32 @b/src/two.rs:14: external
RefersTo? b::two::inner qqq @b/src/two.rs:20: unresolved ExternalGlobInScope
SameSymbol b::pick -> b::pick @b/src/lib.rs:13
SameSymbol b::two::BOTH -> b::two::BOTH @b/src/two.rs:13
SameSymbol b::two::Name -> b::two::Name @b/src/two.rs:3
SameSymbol b::two::value -> b::two::value @b/src/two.rs:7
SameSymbol b::two::value -> b::two::value @b/src/two.rs:9
hole MacroCall a/src/macros.rs:2 [macro_rules] the macro call macro_rules! is not looked into
hole MacroCall b/src/glob.rs:13 [make_items] the macro call make_items! is not looked into
hole ModuleFile a/src/lib.rs:12 [hidden] the module hidden is declared out of line inside an item that is not a module; its file is not looked for
hole ModuleFile a/src/lib.rs:8 [gone] the file of the module gone is not in the manifest (looked for a/src/gone.rs and a/src/gone/mod.rs)
hole ModuleFile a/src/lib.rs:9 [twice] the module twice has two files (a/src/twice.rs and a/src/twice/mod.rs); cargo refuses this
hole PathAttribute a/src/lib.rs:10 [here] a #[path] attribute on the inline module here is not followed; the modules declared inside it are looked for without it
hole UnplacedFile a/src/twice.rs:1 [] no module declaration of any crate reaches this file; its paths are not resolved
hole UnplacedFile a/src/twice/mod.rs:1 [] no module declaration of any crate reaches this file; its paths are not resolved
"#;

/// The C family beside Rust: what an `#include` names by its written path,
/// and which declarations an `extern "C"` name is.
#[cfg(feature = "c-family")]
#[test]
fn the_graph_of_a_small_c_workspace_is_this_one() {
    let lib = r#"extern "C" {
    fn twice(x: i32) -> i32;
    fn gone();
    fn both();
    fn clash();
}
#[no_mangle]
pub extern "C" fn from_rust() {}
pub fn call() { unsafe { twice(1) }; }
"#;
    let main_c = r#"#include "near.h"
#include <stdio.h>
#include <util.h>
#include "util.h"
#include "missing.h"
#include "../inc/far.h"
#include "inc/far.h"
#include "/abs.h"
#include CHOSEN
#include "../c/near.h"
int twice(int x) { return x; }
int both(void) { return 0; }
void from_rust(void);
"#;
    let near = "int twice(int x);\nint clash(void);\n";
    let far = "long clash(void);\n";
    let util = "int both(void) { return 1; }\n";
    let broken = "int (;\n";
    let files = [
        ("Cargo.toml", WS),
        ("a/Cargo.toml", A),
        ("a/src/lib.rs", lib),
        ("a/c/main.c", main_c),
        ("a/c/near.h", near),
        ("inc/far.h", far),
        ("x/util.h", util),
        ("y/util.h", util),
        ("z/broken.c", broken),
        ("b/Cargo.toml", B),
        ("b/src/lib.rs", ""),
    ];
    let linked = link_files(&files).expect("links");
    let got = format!("{}{:?}\n", lines(&linked.graph), linked.abi_sites);
    assert!(got == WANT_C, "{got}");
}
#[cfg(feature = "c-family")]
const WANT_C: &str = r#"Abi a::from_rust -> a/c/main.c::from_rust @a/src/lib.rs:7
Abi a::twice -> a/c/main.c::twice @a/src/lib.rs:2 via a/c/near.h+0
Abi? a::both both @a/src/lib.rs:4: ambiguous [a/c/main.c::both, x/util.h::both, y/util.h::both]
Abi? a::clash clash @a/src/lib.rs:5: ambiguous [inc/far.h::clash, a/c/near.h::clash]
Abi? a::gone gone @a/src/lib.rs:3: unresolved AbiNoDeclaration
Calls a::call -> a::twice @a/src/lib.rs:9
Defines a -> a::both
Defines a -> a::call
Defines a -> a::clash
Defines a -> a::from_rust
Defines a -> a::gone
Defines a -> a::twice
Defines a/c/main.c -> a/c/main.c::both
Defines a/c/main.c -> a/c/main.c::from_rust
Defines a/c/main.c -> a/c/main.c::twice
Defines a/c/near.h -> a/c/near.h::clash
Defines a/c/near.h -> a/c/near.h::twice
Defines inc/far.h -> inc/far.h::clash
Defines x/util.h -> x/util.h::both
Defines y/util.h -> y/util.h::both
Includes? a/c/main.c ..::c::near.h @a/c/main.c:10: unproven [a/c/near.h]
Includes? a/c/main.c ..::inc::far.h @a/c/main.c:6: unresolved IncludeNoFile
Includes? a/c/main.c ::abs.h @a/c/main.c:8: unresolved IncludeNoFile
Includes? a/c/main.c CHOSEN @a/c/main.c:9: unresolved IncludeComputed
Includes? a/c/main.c inc::far.h @a/c/main.c:7: unproven [inc/far.h]
Includes? a/c/main.c missing.h @a/c/main.c:5: unresolved IncludeNoFile
Includes? a/c/main.c near.h @a/c/main.c:1: unproven [a/c/near.h]
Includes? a/c/main.c stdio.h @a/c/main.c:2: external
Includes? a/c/main.c util.h @a/c/main.c:3: ambiguous [y/util.h, x/util.h]
Includes? a/c/main.c util.h @a/c/main.c:4: ambiguous [y/util.h, x/util.h]
RefersTo? a::twice i32 @a/src/lib.rs:2: external
RefersTo? a::twice i32 @a/src/lib.rs:2: external
hole FlooredFile z/broken.c:1 [int] kept at file level: the grammar's tree holds an ERROR or MISSING node (first at byte 4; 1 error and 0 missing nodes); no symbol of this file is known, only the identifiers it writes
[AbiSite { path: "a/src/lib.rs", line: 2, name: [116, 119, 105, 99, 101], role: RustImport, standing: Proven }, AbiSite { path: "a/src/lib.rs", line: 3, name: [103, 111, 110, 101], role: RustImport, standing: Unresolved(AbiNoDeclaration) }, AbiSite { path: "a/src/lib.rs", line: 4, name: [98, 111, 116, 104], role: RustImport, standing: Ambiguous(3, SeveralDefinitions) }, AbiSite { path: "a/src/lib.rs", line: 5, name: [99, 108, 97, 115, 104], role: RustImport, standing: Ambiguous(2, ConflictingDeclarations) }, AbiSite { path: "a/src/lib.rs", line: 7, name: [102, 114, 111, 109, 95, 114, 117, 115, 116], role: RustExport, standing: Proven }]
"#;

/// A C-family file is a crate of its own, named `c-family#file=` and its
/// path, in 4096 bytes at most.
#[cfg(feature = "c-family")]
#[test]
fn a_path_too_long_to_name_a_c_crate_is_refused() {
    let of = |len: usize| {
        let path = format!("{}.c", "a".repeat(len - 2));
        let files = [
            ("Cargo.toml", WS),
            ("a/Cargo.toml", A),
            ("b/Cargo.toml", B),
            ("a/src/lib.rs", ""),
            ("b/src/lib.rs", ""),
            (path.as_str(), ""),
        ];
        link_files(&files).map(|_| ())
    };
    assert_eq!(of(4082), Ok(()));
    let e = of(4083).unwrap_err();
    assert!(
        e.contains("too long to name a C-family crate (4097 bytes"),
        "{e}"
    );
}
