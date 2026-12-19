//! The C-family unit parser (packet CODE-3, feature `c-family`): what a
//! file that parses clean gives, what keeps a file at the file floor, the
//! bounds, hostile input, and the tracked C-family files of this
//! repository.
//!
//! Expected values are written here from the source texts, or derived by a
//! pass of this file (a byte scan for identifiers, a line scan for
//! `#include`), never copied from the parser's output.
//!
//! Provenance: written in this repository, packet CODE-3, 2026-12-19.

use crate::common::{facts_of, read, slice, symbols_of, tracked_c_family};
use om_code::bounds::{
    bracket_depth, MAX_C_BRACKET_DEPTH, MAX_C_SYMBOL_DEPTH, MAX_C_TREE_DEPTH, MAX_C_UNIT_BYTES,
};
use om_ir::code_graph::{
    AbiRole, FloorReason, HoleKind, IncludeForm, Language, ParseStatus, Place, UnitFacts,
};
use std::collections::BTreeSet;

fn clean(path: &str, src: &str) -> UnitFacts {
    let f = facts_of(path, src.as_bytes());
    assert_eq!(f.language, Language::CFamily);
    assert_eq!(f.status, ParseStatus::Parsed);
    assert!(
        f.file_floor().is_none(),
        "must parse clean, got {:?}:\n{src}",
        f.holes[0].kind
    );
    f
}

/// The floor of a file that must be kept at file level: reason, the
/// offset of the fault, the node counts and the names claimed.
fn floored(path: &str, bytes: &[u8]) -> (FloorReason, u32, u32, u32, Vec<String>) {
    let f = facts_of(path, bytes);
    assert_eq!(f.language, Language::CFamily);
    assert_eq!(f.status, ParseStatus::Parsed);
    assert!(f.symbols.is_empty() && f.references.is_empty() && f.abi.is_empty());
    let h = f.file_floor().expect("the file must be at the floor");
    assert_eq!((h.span.start, h.span.end as usize), (0, bytes.len()));
    let HoleKind::FileFloor {
        reason,
        at,
        errors,
        missing,
    } = &h.kind
    else {
        panic!("a floor hole");
    };
    let names = h
        .claimed
        .iter()
        .map(|c| {
            assert_eq!(c.path.segments.len(), 1);
            let name = String::from_utf8(c.path.segments[0].clone()).expect("ASCII");
            assert_eq!(
                &bytes[c.span.start as usize..c.span.end as usize],
                name.as_bytes(),
                "a claimed name is the bytes of its span"
            );
            name
        })
        .collect();
    (*reason, at.start, *errors, *missing, names)
}

fn refused(path: &str, bytes: &[u8]) -> (u32, String) {
    let f = facts_of(path, bytes);
    assert_eq!(f.language, Language::CFamily);
    match f.status {
        ParseStatus::Refused { line, reason } => (line, String::from_utf8(reason).expect("UTF-8")),
        ParseStatus::Parsed => panic!("must be refused"),
    }
}

/// The identifiers of `bytes` by a pass written here: split at every byte
/// that is not an ASCII letter, digit or `_`, drop what starts with a
/// digit, keep the first of each.
fn scan_names(bytes: &[u8]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for w in bytes.split(|b| !(b.is_ascii_alphanumeric() || *b == b'_')) {
        if w.is_empty() || w[0].is_ascii_digit() {
            continue;
        }
        let s = String::from_utf8(w.to_vec()).expect("ASCII");
        if seen.insert(s.clone()) {
            out.push(s);
        }
    }
    out
}

fn pairs(list: &[(&str, &str)]) -> Vec<(String, String)> {
    list.iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect()
}

fn abi_of(f: &UnitFacts) -> Vec<(String, AbiRole)> {
    f.abi
        .iter()
        .map(|a| {
            assert_eq!(
                f.symbols[a.symbol as usize].name, a.name,
                "a C-family ABI name is its symbol's name"
            );
            (String::from_utf8(a.name.clone()).expect("UTF-8"), a.role)
        })
        .collect()
}

#[test]
fn declarations_of_a_c_header_are_symbols() {
    let src = "#ifndef T_H\n\
               #define T_H\n\
               #define TWICE(x) ((x) * 2)\n\
               struct fwd;\n\
               struct point { int x; int y; };\n\
               union both { int i; float f; };\n\
               enum color { RED, GREEN };\n\
               typedef struct point point_t;\n\
               typedef int (*callback_t)(int);\n\
               typedef struct node { struct node *next; } node_t, *node_p;\n\
               int add(int a, int b);\n\
               int *find(const char *name);\n\
               void (*handler)(int);\n\
               extern int counter;\n\
               static int helper(void) { return 1; }\n\
               int add(int a, int b) { return a + b; }\n\
               int first(void), second(void);\n\
               #endif\n";
    let f = clean("t.h", src);
    assert_eq!(
        symbols_of(&f),
        pairs(&[
            ("macro_def", "T_H"),
            ("macro_def", "TWICE"),
            ("struct", "fwd"),
            ("struct", "point"),
            ("struct", "both"),
            ("enum", "color"),
            ("type_alias", "point_t"),
            ("type_alias", "callback_t"),
            ("struct", "node"),
            ("type_alias", "node_t"),
            ("type_alias", "node_p"),
            ("extern_fn", "add"),
            ("extern_fn", "find"),
            ("function", "helper"),
            ("function", "add"),
            ("extern_fn", "first"),
            ("extern_fn", "second"),
        ]),
        "a variable, a pointer to a function and an enumerator are not symbols"
    );
    // Spans: the declaration's own text.
    let text = |name: &str, kind: &str| {
        let i = symbols_of(&f)
            .iter()
            .position(|(k, n)| k == kind && n == name)
            .expect("the symbol");
        slice(src, f.symbols[i].span).trim_end().to_string()
    };
    assert_eq!(text("add", "extern_fn"), "int add(int a, int b);");
    assert_eq!(
        text("add", "function"),
        "int add(int a, int b) { return a + b; }"
    );
    assert_eq!(text("TWICE", "macro_def"), "#define TWICE(x) ((x) * 2)");
    assert_eq!(text("point", "struct"), "struct point { int x; int y; }");
    assert_eq!(text("first", "extern_fn"), "first(void)");
    assert_eq!(text("second", "extern_fn"), "second(void)");
    assert_eq!(
        text("node_t", "type_alias"),
        "node_t",
        "one declarator of several has its own span"
    );
    // The ABI names: every function at file scope that is not static.
    assert_eq!(
        abi_of(&f),
        vec![
            ("add".to_string(), AbiRole::CUnmarked),
            ("find".to_string(), AbiRole::CUnmarked),
            ("add".to_string(), AbiRole::CUnmarked),
            ("first".to_string(), AbiRole::CUnmarked),
            ("second".to_string(), AbiRole::CUnmarked),
        ]
    );
    assert!(f.matches.is_empty() && f.holes.is_empty() && f.expr_macros == 0);
}

#[test]
fn cpp_declarations_nest_and_only_c_linkage_is_an_abi_name() {
    let src = "namespace om {\n\
               namespace { int hidden(); }\n\
               int in_ns(int);\n\
               extern \"C\" int c_in_ns(int);\n\
               class Engine {\n\
               public:\n\
               \x20 Engine();\n\
               \x20 ~Engine();\n\
               \x20 int run(int steps) const;\n\
               \x20 int twice(int x) { return x * 2; }\n\
               \x20 operator bool() const;\n\
               \x20 struct Inner { int v; };\n\
               };\n\
               template <typename T> T pick(T a, T b);\n\
               template <typename T> struct Box { T v; };\n\
               using Id = unsigned long;\n\
               }\n\
               namespace a::b { void deep(); }\n\
               extern \"C\" {\n\
               void c_one(void);\n\
               static void c_static(void);\n\
               int c_two(int x) { return x; }\n\
               }\n\
               extern \"C++\" void cpp_only(void);\n\
               int om::Engine::run(int steps) const { return steps; }\n\
               bool operator==(const om::Engine &a, const om::Engine &b);\n";
    let f = clean("t.cpp", src);
    assert_eq!(
        symbols_of(&f),
        pairs(&[
            ("module", "om"),
            ("module", "om::<anonymous>"),
            ("extern_fn", "om::<anonymous>::hidden"),
            ("extern_fn", "om::in_ns"),
            ("extern_fn", "om::c_in_ns"),
            ("struct", "om::Engine"),
            ("extern_fn", "om::Engine::Engine"),
            ("extern_fn", "om::Engine::~Engine"),
            ("extern_fn", "om::Engine::run"),
            ("function", "om::Engine::twice"),
            ("extern_fn", "om::Engine::operator bool"),
            ("struct", "om::Engine::Inner"),
            ("extern_fn", "om::pick"),
            ("struct", "om::Box"),
            ("type_alias", "om::Id"),
            ("module", "a::b"),
            ("extern_fn", "a::b::deep"),
            ("extern_fn", "c_one"),
            ("extern_fn", "c_static"),
            ("function", "c_two"),
            ("extern_fn", "cpp_only"),
            ("function", "om::Engine::run"),
            ("extern_fn", "operator=="),
        ])
    );
    assert_eq!(
        abi_of(&f),
        vec![
            ("c_in_ns".to_string(), AbiRole::CLinkage),
            ("c_one".to_string(), AbiRole::CLinkage),
            ("c_two".to_string(), AbiRole::CLinkage),
        ],
        "a namespace, a class, a template, static and extern \"C++\" give no ABI name"
    );
    // A template's symbol spans its head.
    let i = symbols_of(&f)
        .iter()
        .position(|(_, n)| n == "om::pick")
        .expect("pick");
    assert_eq!(
        slice(src, f.symbols[i].span),
        "template <typename T> T pick(T a, T b);"
    );
    // Every namespace is a module declared inline.
    assert_eq!(f.modules.len(), 3);
    assert!(f.modules.iter().all(|m| m.inline));
}

#[test]
fn includes_are_references_with_their_form() {
    let src = "#include \"a/b.h\"\n\
               #  include <sys/types.h>\n\
               #include PLATFORM_HEADER\n\
               #include \"../up.h\"\n\
               namespace n {\n\
               #include \"inner.h\"\n\
               }\n";
    let f = clean("dir/t.cpp", src);
    let got: Vec<(String, IncludeForm, String)> = f
        .references
        .iter()
        .map(|r| {
            let Place::Include { form } = &r.place else {
                panic!("a C-family reference is an include");
            };
            (r.path.text(), *form, slice(src, r.span).to_string())
        })
        .collect();
    // `CodePath::text` joins with `::`; the segments are the path's parts.
    assert_eq!(
        got,
        vec![
            (
                "a::b.h".to_string(),
                IncludeForm::Quote,
                "#include \"a/b.h\"".to_string()
            ),
            (
                "sys::types.h".to_string(),
                IncludeForm::Angle,
                "#  include <sys/types.h>".to_string()
            ),
            (
                "PLATFORM_HEADER".to_string(),
                IncludeForm::Computed,
                "#include PLATFORM_HEADER".to_string()
            ),
            (
                "..::up.h".to_string(),
                IncludeForm::Quote,
                "#include \"../up.h\"".to_string()
            ),
            (
                "inner.h".to_string(),
                IncludeForm::Quote,
                "#include \"inner.h\"".to_string()
            ),
        ]
    );
    // The include inside the namespace is enclosed by it.
    assert_eq!(f.references[4].enclosing, Some(0));
    assert_eq!(f.references[0].enclosing, None);
}

/// The preprocessor is not evaluated: both branches of a conditional are
/// facts, so a name declared in each branch is declared twice.
#[test]
fn both_branches_of_a_conditional_are_facts() {
    let src = "#ifdef WIDE\n\
               long size(long a);\n\
               #else\n\
               int size(int a);\n\
               #endif\n\
               #if 0\n\
               void never(void);\n\
               #elif defined(X)\n\
               void maybe(void);\n\
               #endif\n";
    let f = clean("t.h", src);
    assert_eq!(
        symbols_of(&f),
        pairs(&[
            ("extern_fn", "size"),
            ("extern_fn", "size"),
            ("extern_fn", "never"),
            ("extern_fn", "maybe"),
        ])
    );
    assert_ne!(
        f.symbols[0].surface, f.symbols[1].surface,
        "the two branches declare two surfaces"
    );
}

/// A declaration cut in two by a conditional is not something the grammar
/// reads: the file is kept at the floor, and both spellings of the name
/// stay claimed. Nothing picks a branch.
#[test]
fn a_declaration_split_by_a_conditional_is_never_half_read() {
    let src = "int size(\n\
               #ifdef WIDE\n\
               long a\n\
               #else\n\
               int a\n\
               #endif\n\
               );\n\
               #ifdef WIDE\n\
               long tail(\n\
               #else\n\
               int tail(\n\
               #endif\n\
               int x);\n";
    let f = facts_of("t.h", src.as_bytes());
    match f.file_floor() {
        Some(_) => {
            let (reason, _, errors, missing, names) = floored("t.h", src.as_bytes());
            assert_eq!(reason, FloorReason::SyntaxError);
            assert!(errors + missing >= 1);
            assert!(names.contains(&"size".to_string()) && names.contains(&"tail".to_string()));
        }
        None => {
            // If a later grammar reads it, each name must still be there.
            let names: Vec<String> = symbols_of(&f).into_iter().map(|(_, n)| n).collect();
            assert!(names.contains(&"size".to_string()) && names.contains(&"tail".to_string()));
        }
    }
}

#[test]
fn duplicate_declarations_are_each_a_symbol() {
    let src = "void twice(void);\nvoid twice(void);\nvoid twice(void) {}\n";
    let f = clean("t.c", src);
    assert_eq!(
        symbols_of(&f),
        pairs(&[
            ("extern_fn", "twice"),
            ("extern_fn", "twice"),
            ("function", "twice"),
        ])
    );
    assert_eq!(
        f.symbols[0].surface, f.symbols[1].surface,
        "the same tokens are the same surface"
    );
    assert_ne!(f.symbols[0].span, f.symbols[1].span);
    assert_eq!(f.abi.len(), 3);
}

#[test]
fn a_file_that_is_all_macros_declares_only_macros() {
    let mut src = String::new();
    let mut want = Vec::new();
    for i in 0..500 {
        src.push_str(&format!(
            "#define NAME_{i} {i}\n#define FN_{i}(a, b) ((a) + (b) + {i})\n"
        ));
        want.push(("macro_def".to_string(), format!("NAME_{i}")));
        want.push(("macro_def".to_string(), format!("FN_{i}")));
    }
    src.push_str("#undef NAME_0\n#pragma once\n");
    let f = clean("m.h", &src);
    assert_eq!(symbols_of(&f), want);
    assert!(f.abi.is_empty() && f.references.is_empty());
    // A file of macro calls alone declares nothing a parser can prove:
    // either it is at the floor or it has no function symbol.
    let calls = "DECLARE_THING(a)\nDECLARE_THING(b)\nBEGIN_BLOCK\nEND_BLOCK\n";
    let f = facts_of("calls.h", calls.as_bytes());
    if f.file_floor().is_none() {
        assert!(
            symbols_of(&f).iter().all(|(k, _)| k != "function"),
            "{:?}",
            symbols_of(&f)
        );
    } else {
        let (_, _, _, _, names) = floored("calls.h", calls.as_bytes());
        assert_eq!(names, scan_names(calls.as_bytes()));
    }
}

#[test]
fn digests_move_with_tokens_and_not_with_comments_or_spacing() {
    let base = "int f(int a);\nint g(int a) { return a; }\n#define M(x) (x)\n";
    let d = |src: &str| {
        let f = clean("t.c", src);
        f.symbols
            .iter()
            .map(|s| (s.surface, s.body))
            .collect::<Vec<_>>()
    };
    let b = d(base);
    assert_eq!(b.len(), 3);
    // Comments and spacing move nothing.
    let spaced =
        "int  f( int a ) ; // a prototype\nint g(int a)\n{\n  /* body */ return a;\n}\n#  define M(x) (x)\n";
    assert_eq!(d(spaced), b);
    // A changed body moves the body digest of that function alone.
    let body = d("int f(int a);\nint g(int a) { return a + 1; }\n#define M(x) (x)\n");
    assert_eq!(body[0], b[0]);
    assert_eq!(body[1].0, b[1].0, "the surface stays");
    assert_ne!(body[1].1, b[1].1, "the body moves");
    assert_eq!(body[2], b[2]);
    // A changed signature moves the surface.
    let sig = d("int f(long a);\nint g(int a) { return a; }\n#define M(x) (x)\n");
    assert_ne!(sig[0].0, b[0].0);
    assert_eq!(sig[1], b[1]);
    // A changed macro body moves the macro.
    let mac = d("int f(int a);\nint g(int a) { return a; }\n#define M(x) (x + 1)\n");
    assert_ne!(mac[2].0, b[2].0);
    assert_eq!(mac[0], b[0]);
    // The same tokens as a prototype and under another kind differ.
    let f = clean("t.c", "struct s;\nunion s2;\n");
    assert_ne!(f.symbols[0].surface, f.symbols[1].surface);
}

#[test]
fn a_syntax_error_keeps_the_file_at_the_floor_with_its_names() {
    let src = "int ok(void);\nint broken( { ;\nstruct after { int x; };\n// word_in_comment\n";
    let (reason, at, errors, missing, names) = floored("t.c", src.as_bytes());
    assert_eq!(reason, FloorReason::SyntaxError);
    assert!(errors + missing >= 1, "errors={errors} missing={missing}");
    assert!((at as usize) < src.len());
    // The first error node may be a wrapper that starts before the broken
    // token; it never starts after it.
    assert!(at as usize <= src.find("{ ;").expect("there"), "at={at}");
    assert_eq!(
        names,
        scan_names(src.as_bytes()),
        "every identifier, a comment's too, at its first occurrence"
    );
    assert_eq!(
        names,
        [
            "int",
            "ok",
            "void",
            "broken",
            "struct",
            "after",
            "x",
            "word_in_comment"
        ]
    );
    // A missing token alone is a floor too.
    let (reason, _, errors, missing, _) = floored("t.c", b"int f(void)\nint g(void);\n");
    assert_eq!(reason, FloorReason::SyntaxError);
    assert!(errors + missing >= 1);
}

#[test]
fn mm_and_metal_are_always_at_the_floor_with_the_stated_reason() {
    for path in ["a/shader.metal", "a/bridge.mm"] {
        // Valid C: the extension alone decides.
        let src = b"int plain(void);\n";
        let (reason, at, errors, missing, names) = floored(path, src);
        assert_eq!(reason, FloorReason::GrammarDoesNotCover);
        assert_eq!(reason.text(), "grammar does not cover this language");
        assert_eq!((at, errors, missing), (0, 0, 0));
        assert_eq!(names, ["int", "plain", "void"]);
    }
    // An empty one is a floor with nothing claimed.
    let (reason, _, _, _, names) = floored("e.mm", b"");
    assert_eq!(reason, FloorReason::GrammarDoesNotCover);
    assert!(names.is_empty());
}

#[test]
fn hostile_nul_and_non_utf8_bytes_are_typed_floors() {
    let nul = b"int a(void);\n\0int b(void);\n";
    let (reason, at, _, _, names) = floored("t.c", nul);
    assert_eq!(reason, FloorReason::NulByte);
    assert_eq!(at, 13);
    assert_eq!(names, ["int", "a", "void", "b"]);
    let bad = b"int a(void); // caf\xe9\nint b(void);\n";
    let (reason, at, _, _, names) = floored("t.h", bad);
    assert_eq!(reason, FloorReason::NotUtf8);
    assert_eq!(
        at as usize,
        bad.iter().position(|b| *b == 0xe9).expect("there")
    );
    assert_eq!(names, scan_names(bad));
    // A NUL comes before the UTF-8 check, wherever each stands.
    let (reason, _, _, _, _) = floored("t.c", b"\xff\0");
    assert_eq!(reason, FloorReason::NulByte);
    // Valid UTF-8 outside ASCII parses.
    clean("t.c", "// h\u{e9}llo \u{6f22}\nint a(void);\n");
}

#[test]
fn hostile_deep_nesting_is_a_typed_floor_at_each_bound() {
    // Brackets: at the bound it parses, one past it is a floor that names
    // the bracket.
    let nest = |n: usize| format!("int x = {}1{};\n", "(".repeat(n), ")".repeat(n));
    let at = nest(MAX_C_BRACKET_DEPTH);
    assert_eq!(bracket_depth(at.as_bytes()), Ok(MAX_C_BRACKET_DEPTH));
    clean("t.c", &at);
    let past = nest(MAX_C_BRACKET_DEPTH + 1);
    let (reason, off, _, _, names) = floored("t.c", past.as_bytes());
    assert_eq!(reason, FloorReason::NestingBound);
    assert_eq!(off as usize, "int x = ".len() + MAX_C_BRACKET_DEPTH);
    assert_eq!(names, ["int", "x"]);
    // Nesting with no bracket: the tree's depth.
    let bangs = |n: usize| format!("int x = {}1;\n", "!".repeat(n));
    clean("t.c", &bangs(MAX_C_TREE_DEPTH / 2));
    let (reason, _, errors, missing, _) = floored("t.c", bangs(MAX_C_TREE_DEPTH + 1).as_bytes());
    assert_eq!(reason, FloorReason::NestingBound);
    assert_eq!((errors, missing), (0, 0));
    // Symbols inside one another.
    let spaces = |n: usize| {
        let mut s = String::new();
        for i in 0..n {
            s.push_str(&format!("namespace n{i} {{\n"));
        }
        s.push_str("int leaf(void);\n");
        s.push_str(&"}\n".repeat(n));
        s
    };
    let f = clean("t.cpp", &spaces(MAX_C_SYMBOL_DEPTH));
    assert_eq!(f.symbols.len(), MAX_C_SYMBOL_DEPTH + 1);
    let (reason, _, _, _, names) = floored("t.cpp", spaces(MAX_C_SYMBOL_DEPTH + 1).as_bytes());
    assert_eq!(reason, FloorReason::NestingBound);
    assert!(names.contains(&"leaf".to_string()));
}

/// The byte bound, and the parser's time at it. The times are printed,
/// not asserted: no clock decides an outcome.
#[test]
fn hostile_huge_files_are_refused_at_the_bound_and_parse_below_it() {
    // One byte past the bound: refused, nothing known.
    let mut big = "int f(void);\n"
        .repeat(MAX_C_UNIT_BYTES / 13 + 1)
        .into_bytes();
    big.truncate(MAX_C_UNIT_BYTES + 1);
    let (line, reason) = refused("big.c", &big);
    assert_eq!(line, 1);
    assert!(
        reason.contains(&format!(
            "longer than a C-family unit may be ({MAX_C_UNIT_BYTES})"
        )),
        "{reason}"
    );
    // At the bound, all declarations: every one is a symbol.
    let mut src = String::new();
    let mut n = 0usize;
    loop {
        let line = format!("int fn_{n}(int a);\n");
        if src.len() + line.len() > MAX_C_UNIT_BYTES {
            break;
        }
        src.push_str(&line);
        n += 1;
    }
    src.push_str(&" ".repeat(MAX_C_UNIT_BYTES - src.len()));
    assert_eq!(src.len(), MAX_C_UNIT_BYTES);
    let t = std::time::Instant::now();
    let f = clean("at.h", &src);
    eprintln!(
        "c-family at the byte bound: {n} prototypes in {MAX_C_UNIT_BYTES} bytes, {:?}",
        t.elapsed()
    );
    assert_eq!(f.symbols.len(), n);
    assert_eq!(f.abi.len(), n);
    // The worst case found for the parser: `<` nested with no `>`.
    let mut angle = "A".to_string();
    while angle.len() + 2 <= MAX_C_UNIT_BYTES - 4 {
        angle.push_str("<A");
    }
    angle.push_str(" x;\n");
    let t = std::time::Instant::now();
    let f = facts_of("angle.cpp", angle.as_bytes());
    eprintln!(
        "c-family worst case found (nested `<`, {} bytes): {:?}",
        angle.len(),
        t.elapsed()
    );
    assert!(f.file_floor().is_some(), "it is no declaration");
    assert_eq!(f.status, ParseStatus::Parsed);
    // A file of the uncovered kind is only scanned, up to a Rust unit's
    // bound.
    let mm = vec![b'a'; om_code::MAX_UNIT_BYTES as usize + 1];
    let (_, reason) = refused("big.mm", &mm);
    assert!(
        reason.contains("longer than a C-family unit may be"),
        "{reason}"
    );
}

#[test]
fn hostile_names_past_the_encoding_are_typed() {
    // An identifier a floor cannot hold as a claimed name: refused.
    let long = "a".repeat(257);
    let (line, reason) = refused("t.mm", format!("int x;\nint {long};\n").as_bytes());
    assert_eq!(line, 2);
    assert!(
        reason.contains("identifier longer than 256 bytes"),
        "{reason}"
    );
    // The same name in a file that parses is a symbol (a symbol's name may
    // be longer than a path segment).
    let f = clean("t.c", &format!("int {long}(void);\n"));
    assert_eq!(f.symbols[0].name.len(), 257);
    // An include whose part is too long for a path segment: the file is at
    // the floor, and there the long word is one identifier too many.
    let f = facts_of("t.c", format!("#include \"{long}/x.h\"\n").as_bytes());
    assert!(matches!(f.status, ParseStatus::Refused { .. }));
    let dotted = format!("#include \"{}\"\n", "a.".repeat(200));
    let (reason, _, _, _, _) = floored("t.c", dotted.as_bytes());
    assert_eq!(reason, FloorReason::NameBound);
    // An include with nothing in it.
    let (reason, _, _, _, _) = floored("t.c", b"#include \"\"\nint f(void);\n");
    assert!(
        matches!(reason, FloorReason::NotModelled | FloorReason::SyntaxError),
        "{reason:?}"
    );
}

#[test]
fn every_tracked_c_family_file_gives_checked_facts_twice_the_same() {
    let Some(files) =
        tracked_c_family("every_tracked_c_family_file_gives_checked_facts_twice_the_same")
    else {
        return;
    };
    assert!(!files.is_empty(), "this repository tracks C-family files");
    let mut clean_n = 0usize;
    let mut floored_n = 0usize;
    let mut deepest = 0usize;
    let mut longest = 0usize;
    for p in &files {
        let bytes = read(p);
        let a = facts_of(p, &bytes);
        let b = facts_of(p, &bytes);
        let ea = a.encode().expect("the facts encode");
        assert_eq!(ea, b.encode().expect("encodes"), "{p}: two runs differ");
        assert_eq!(UnitFacts::decode(&ea).expect("decodes"), a, "{p}");
        assert_eq!(a.language, Language::CFamily);
        assert_eq!(
            a.status,
            ParseStatus::Parsed,
            "{p}: no tracked file is refused"
        );
        let uncovered = p.ends_with(".mm") || p.ends_with(".metal");
        match a.file_floor() {
            Some(h) => {
                floored_n += 1;
                let HoleKind::FileFloor { reason, .. } = &h.kind else {
                    panic!("a floor");
                };
                assert_eq!(
                    *reason == FloorReason::GrammarDoesNotCover,
                    uncovered,
                    "{p}: {reason:?}"
                );
                let names: Vec<String> = h
                    .claimed
                    .iter()
                    .map(|c| String::from_utf8(c.path.segments[0].clone()).expect("ASCII"))
                    .collect();
                assert_eq!(names, scan_names(&bytes), "{p}");
            }
            None => {
                assert!(!uncovered, "{p}");
                clean_n += 1;
                // Every symbol's span is inside the file and names its text.
                for s in &a.symbols {
                    let text = &bytes[s.span.start as usize..s.span.end as usize];
                    let last = s.name.rsplit(|b| *b == b':').next().unwrap_or(&s.name);
                    let last = last.rsplit(|b| *b == b' ').next().unwrap_or(last);
                    assert!(
                        s.name == b"<anonymous>" || text.windows(last.len()).any(|w| w == last),
                        "{p}: {} is not written in its span",
                        String::from_utf8_lossy(&s.name)
                    );
                }
                deepest = deepest.max(bracket_depth(&bytes).expect("inside the bound"));
            }
        }
        longest = longest.max(bytes.len());
    }
    assert_eq!(clean_n + floored_n, files.len());
    eprintln!(
        "c family here: {} files, {clean_n} parsed to symbols, {floored_n} at file level; deepest bracket nesting of a parsed file {deepest} (bound {MAX_C_BRACKET_DEPTH}); longest file {longest} bytes (bound {MAX_C_UNIT_BYTES})",
        files.len()
    );
    assert!(deepest * 2 <= MAX_C_BRACKET_DEPTH, "the bound has room");
    assert!(longest * 2 <= MAX_C_UNIT_BYTES, "the bound has room");
}

/// An oracle for the includes: in every tracked file that parses clean,
/// the include references are at most the `#include` lines a line scan
/// finds (the scan also sees one inside a function body or a comment,
/// which the walk does not), and every reference's span starts such a
/// line.
#[test]
fn include_references_are_include_lines_of_the_file() {
    let Some(files) = tracked_c_family("include_references_are_include_lines_of_the_file") else {
        return;
    };
    let mut refs = 0usize;
    let mut lines = 0usize;
    for p in &files {
        let bytes = read(p);
        let f = facts_of(p, &bytes);
        if f.file_floor().is_some() {
            continue;
        }
        let mut starts = BTreeSet::new();
        let mut at = 0usize;
        for line in bytes.split_inclusive(|b| *b == b'\n') {
            let t = line.trim_ascii_start();
            if let Some(rest) = t.strip_prefix(b"#") {
                if rest.trim_ascii_start().starts_with(b"include") {
                    starts.insert(at + (line.len() - t.len()));
                }
            }
            at += line.len();
        }
        lines += starts.len();
        refs += f.references.len();
        for r in &f.references {
            assert!(
                starts.contains(&(r.span.start as usize)),
                "{p}: the include at byte {} starts no #include line",
                r.span.start
            );
        }
    }
    eprintln!("includes in the files parsed clean: {refs} references, {lines} lines by the scan");
    assert!(refs > 0 && refs <= lines);
}
