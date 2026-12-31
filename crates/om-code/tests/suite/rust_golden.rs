//! The whole facts of one Rust source that holds the constructs a syntax
//! tree keeps as written, the patterns and macro arguments read specially,
//! and the tokens of a macro nobody parses; then each limit at its bound
//! and one past it. The expected lines were read against the source; the
//! digest beside each symbol is pinned from the run.
//!
//! Provenance: written in this repository, packet of the planted faults, 2026-12-30.

use crate::common::{facts_of, slice};
use om_code::code_graph::{
    ParseStatus, UnitFacts, MAX_ELEMENTS, MAX_SEGMENTS, MAX_SEGMENT_BYTES, MAX_SYMBOL_NAME_BYTES,
    MAX_UNIT_BYTES,
};

/// `kind name ^parent surface |span text|` for each symbol, then each
/// reference, match, hole and ABI name.
fn dump(src: &str) -> String {
    let f = facts_of("t.rs", src.as_bytes());
    assert_eq!(f.status, ParseStatus::Parsed, "{src}");
    let name = |i: u32| String::from_utf8_lossy(&f.symbols[i as usize].name).into_owned();
    let under = |p: Option<u32>| p.map_or(String::new(), |p| format!(" ^{}", name(p)));
    let path = |segments: &[Vec<u8>], global: bool| {
        let s: Vec<_> = segments
            .iter()
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .collect();
        format!("{}{}", if global { "::" } else { "" }, s.join("::"))
    };
    let mut out = String::new();
    for s in &f.symbols {
        out.push_str(&format!(
            "{} {}{} {} |{}|\n",
            s.kind.name(),
            String::from_utf8_lossy(&s.name),
            under(s.parent),
            &s.surface.to_string()[..8],
            slice(src, s.span).replace('\n', "\\n")
        ));
    }
    for r in &f.references {
        out.push_str(&format!(
            "ref {} {}{}\n",
            r.place.name(),
            path(&r.path.segments, r.path.global),
            under(r.enclosing)
        ));
    }
    for m in &f.matches {
        out.push_str(&format!(
            "match catch_all={} |{}|\n",
            m.catch_all,
            slice(src, m.span).replace('\n', "\\n")
        ));
    }
    for h in &f.holes {
        let claimed: Vec<_> = h
            .claimed
            .iter()
            .map(|c| path(&c.path.segments, c.path.global))
            .collect();
        out.push_str(&format!(
            "hole{} |{}| claims {}\n",
            under(h.enclosing),
            slice(src, h.span).replace('\n', "\\n"),
            claimed.join(" ")
        ));
    }
    for a in &f.abi {
        out.push_str(&format!(
            "abi {} {}\n",
            a.role.name(),
            String::from_utf8_lossy(&a.name)
        ));
    }
    out.push_str(&format!("expr_macros {}\n", f.expr_macros));
    out
}

const SRC: &str = r##"#[must_use = "a"]
pub static COUNT: u8 = LIMIT;
pub union Both { a: A, b: B }
pub trait Alias = Clone + Send;
pub struct G<T: Bound>(T) where T: Other;
pub trait Tr {
    make_items!(First);
    fn sig(x: In) -> Out;
}
impl Tr for u8 {
    const K: Kind = VALUE;
    type Out = Chosen;
    impl_items!(Second);
}
impl <Vec<u8> as Tr>::Out { fn inherent() {} }
extern "C" {
    type Opaque;
    foreign_items!(Third);
    #[link_name = ""]
    fn unnamed_link();
    static errno: Code;
}
#[export_name = ""]
pub extern "C" fn empty_export() {}
#[path = ""]
mod no_path;
fn f(v: Vec<u8>) {
    match v {
        const { LIMIT } => {}
        whole @ Some(inner) => {}
        CONSTANT => {}
        other => {}
    }
    println!("{a}", a = first);
    println!("", m::a = second);
    let _ = vec![third = fourth];
    assert!(matches!(v, Pat::One if guard));
    unknown!(x ::a, ::b::c, 'life, $var, self, fn, r#type, d::e);
    unknown!(::lead);
    unknown!(fn ::z);
    unknown!('q ::y);
}
"##;

#[test]
fn the_facts_of_a_rust_source_are_these() {
    assert_eq!(dump(SRC), WANT);
}

fn status(src: &str) -> ParseStatus {
    facts_of("t.rs", src.as_bytes()).status
}

fn parsed(src: &str) -> UnitFacts {
    let f = facts_of("t.rs", src.as_bytes());
    assert_eq!(f.status, ParseStatus::Parsed);
    f
}

fn refusal(src: &str) -> (u32, String) {
    match status(src) {
        ParseStatus::Refused { line, reason } => {
            (line, String::from_utf8_lossy(&reason).into_owned())
        }
        ParseStatus::Parsed => panic!("must be refused"),
    }
}

#[test]
fn names_and_paths_are_read_up_to_their_bounds() {
    let word = |n: usize| "a".repeat(n);
    let ident = |n: usize| format!("fn {}() {{}}\n", word(n));
    parsed(&ident(MAX_SEGMENT_BYTES));
    let (line, why) = refusal(&ident(MAX_SEGMENT_BYTES + 1));
    assert_eq!(line, 1, "{why}");

    let segments = |n: usize| vec!["a"; n].join("::");
    let used = |n: usize| format!("use {};\n", segments(n));
    parsed(&used(MAX_SEGMENTS));
    refusal(&used(MAX_SEGMENTS + 1));
    let typed = |n: usize| format!("fn f(x: {}) {{}}\n", segments(n));
    parsed(&typed(MAX_SEGMENTS));
    refusal(&typed(MAX_SEGMENTS + 1));
    // In a hole a longer path is left out, and the file stays parsed.
    let held = |n: usize| format!("unknown!({});\n", segments(n));
    assert_eq!(parsed(&held(MAX_SEGMENTS)).holes[0].claimed.len(), 1);
    assert_eq!(parsed(&held(MAX_SEGMENTS + 1)).holes[0].claimed.len(), 0);

    // A symbol's name may be longer than a segment: an impl's is its
    // types as written.
    let named = |n: usize| {
        let head = "<impl ".len() + ">".len();
        let mut parts = vec![word(200); (n - head) / 202];
        let rest = n - head - parts.len() * 202;
        parts.push(word(rest));
        format!("impl ({},) {{}}\n", parts.join(","))
    };
    let around = 4090;
    let more = parsed(&named(around)).symbols[0].name.len() as i64 - around as i64;
    let at = (MAX_SYMBOL_NAME_BYTES as i64 - more) as usize;
    assert_eq!(
        parsed(&named(at)).symbols[0].name.len(),
        MAX_SYMBOL_NAME_BYTES
    );
    refusal(&named(at + 1));
}

#[test]
fn what_the_parser_only_keeps_as_tokens_refuses_the_file() {
    for (src, what) in [
        ("trait T { pub fn seen(); }\n", "trait item"),
        ("impl u8 { fn bodiless(x: K); }\n", "impl item"),
        ("extern \"C\" { fn body() {} }\n", "foreign item"),
        (
            "fn f(v: u8) { match v { box held => {} _ => {} } }\n",
            "pattern",
        ),
    ] {
        let (line, why) = refusal(src);
        assert_eq!(line, 1);
        assert!(
            why.contains(&format!("syn returned {what} tokens it does not model")),
            "{why}"
        );
    }
}

#[test]
fn a_file_is_read_up_to_its_bound() {
    let filled = |n: usize| format!("//{}", " ".repeat(n - 2));
    parsed(&filled(MAX_UNIT_BYTES as usize));
    let (line, _) = refusal(&filled(MAX_UNIT_BYTES as usize + 1));
    assert_eq!(line, 1);
}

#[test]
fn a_refusal_names_a_line_of_the_file() {
    // The end of input is past the last line break, or on no line at all.
    assert_eq!(refusal("fn f(").0, 1);
    assert_eq!(refusal("\n\nfn f(\n").0, 3);
    assert_eq!(refusal("\n\nlet x\n").0, 3);
}

#[test]
fn a_file_holds_references_up_to_the_element_bound() {
    // Each `a;` of a body is one reference.
    let refs = |n: usize| {
        let body = "a;".repeat(1000);
        let mut src = String::new();
        for i in 0..n / 1000 {
            src.push_str(&format!("fn f{i}(){{{body}}}\n"));
        }
        src.push_str(&format!("fn g(){{{}}}\n", "a;".repeat(n % 1000)));
        src
    };
    assert_eq!(parsed(&refs(MAX_ELEMENTS)).references.len(), MAX_ELEMENTS);
    let (line, why) = refusal(&refs(MAX_ELEMENTS + 1));
    assert_eq!(line, 1);
    assert!(
        why.contains("references, more than a unit may hold"),
        "{why}"
    );
}

const WANT: &str = r##"static COUNT ee478f5a |#[must_use = "a"]\npub static COUNT: u8 = LIMIT;|
struct Both 1daa7fc7 |pub union Both { a: A, b: B }|
trait Alias c5a3af64 |pub trait Alias = Clone + Send;|
struct G ec44fc0f |pub struct G<T: Bound>(T) where T: Other;|
trait Tr 29f8ca38 |pub trait Tr {\n    make_items!(First);\n    fn sig(x: In) -> Out;\n}|
function sig ^Tr ffc9aa3b |fn sig(x: In) -> Out;|
impl <impl Tr for u8> 9500ef49 |impl Tr for u8 {\n    const K: Kind = VALUE;\n    type Out = Chosen;\n    impl_items!(Second);\n}|
const K ^<impl Tr for u8> 47305ac2 |const K: Kind = VALUE;|
type_alias Out ^<impl Tr for u8> 65ed16fb |type Out = Chosen;|
impl <impl <Vec<u8>as Tr>::Out> 3adb4ef1 |impl <Vec<u8> as Tr>::Out { fn inherent() {} }|
function inherent ^<impl <Vec<u8>as Tr>::Out> 6728df64 |fn inherent() {}|
type_alias Opaque 9c0bf8ac |type Opaque;|
extern_fn unnamed_link ea8b7bf8 |#[link_name = ""]\n    fn unnamed_link();|
static errno 5a0c79d4 |static errno: Code;|
function empty_export 03dd1ea8 |#[export_name = ""]\npub extern "C" fn empty_export() {}|
module no_path ff10dafb |#[path = ""]\nmod no_path;|
function f 60c36ae5 |fn f(v: Vec<u8>) {\n    match v {\n        const { LIMIT } => {}\n        whole @ Some(inner) => {}\n        CONSTANT => {}\n        other => {}\n    }\n    println!("{a}", a = first);\n    println!("", m::a = second);\n    let _ = vec![third = fourth];\n    assert!(matches!(v, Pat::One if guard));\n    unknown!(x ::a, ::b::c, 'life, $var, self, fn, r#type, d::e);\n    unknown!(::lead);\n    unknown!(fn ::z);\n    unknown!('q ::y);\n}|
ref type u8 ^COUNT
ref expr LIMIT ^COUNT
ref type A ^Both
ref type B ^Both
ref type Clone ^Alias
ref type Send ^Alias
ref type Bound ^G
ref type T ^G
ref type T ^G
ref type Other ^G
ref type In ^sig
ref type Out ^sig
ref impl_trait Tr ^<impl Tr for u8>
ref impl_self u8 ^<impl Tr for u8>
ref type Kind ^K
ref expr VALUE ^K
ref type Chosen ^Out
ref type Vec ^<impl <Vec<u8>as Tr>::Out>
ref type u8 ^<impl <Vec<u8>as Tr>::Out>
ref type Tr::Out ^<impl <Vec<u8>as Tr>::Out>
ref type Code ^errno
ref type Vec ^f
ref type u8 ^f
ref expr v ^f
ref expr LIMIT ^f
ref pattern Some ^f
ref pattern CONSTANT ^f
ref expr first ^f
ref expr m::a ^f
ref expr second ^f
ref expr third ^f
ref expr fourth ^f
ref expr v ^f
ref pattern Pat::One ^f
ref expr guard ^f
match catch_all=true |match v {\n        const { LIMIT } => {}\n        whole @ Some(inner) => {}\n        CONSTANT => {}\n        other => {}\n    }|
match catch_all=true |matches!(v, Pat::One if guard)|
hole ^Tr |make_items!(First)| claims First
hole ^<impl Tr for u8> |impl_items!(Second)| claims Second
hole |foreign_items!(Third)| claims Third
hole ^f |unknown!(x ::a, ::b::c, 'life, $var, self, fn, r#type, d::e)| claims x::a ::b::c self r#type d::e
hole ^f |unknown!(::lead)| claims ::lead
hole ^f |unknown!(fn ::z)| claims fn::z
hole ^f |unknown!('q ::y)| claims y
abi rust_unreadable unnamed_link
abi rust_unreadable empty_export
expr_macros 5
"##;

#[test]
fn a_refusal_far_down_a_short_file_keeps_its_line() {
    assert_eq!(refusal(&format!("{}fn f(", "\n".repeat(20))).0, 21);
}

#[test]
fn what_an_item_is_generic_over_is_part_of_its_surface() {
    let surfaces =
        |src: &str| -> Vec<_> { parsed(src).symbols.iter().map(|s| s.surface).collect() };
    for (with, at) in [
        ("trait T<A> {}\n", "A"),
        ("trait T { type C<A>; }\n", "A"),
        ("impl<A> S {}\n", "A"),
        ("trait T<X> where X: A {}\n", "A"),
    ] {
        let other = with.replace(at, "B");
        assert_ne!(surfaces(with), surfaces(&other), "{with}");
    }
}
