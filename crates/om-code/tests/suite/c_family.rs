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
    angle_depth, bracket_depth, MAX_C_ANGLE_DEPTH, MAX_C_BRACKET_DEPTH, MAX_C_SYMBOL_DEPTH,
    MAX_C_TREE_DEPTH, MAX_C_UNIT_BYTES,
};
use om_harness::ir::code_graph::{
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
    // The slowest input found that passes every bound: statements that
    // each open as many `<` as the angle bound allows. It parses (it is
    // one long comparison); its time is printed, like the one above, and
    // the evidence file of H-PARSE-7 compares the two.
    let one = format!("int x = {}1;\n", "a<".repeat(MAX_C_ANGLE_DEPTH));
    let slow = one.repeat(MAX_C_UNIT_BYTES / one.len());
    assert!(slow.len() <= MAX_C_UNIT_BYTES && slow.len() + one.len() > MAX_C_UNIT_BYTES);
    assert_eq!(angle_depth(slow.as_bytes()), Ok(MAX_C_ANGLE_DEPTH));
    let t = std::time::Instant::now();
    let f = clean("slow.cpp", &slow);
    eprintln!(
        "c-family slowest input found under the bounds ({} statements of {MAX_C_ANGLE_DEPTH} unclosed `<`, {} bytes): {:?}",
        MAX_C_UNIT_BYTES / one.len(),
        slow.len(),
        t.elapsed()
    );
    // It parsed clean; a variable is no symbol of this model.
    assert!(f.symbols.is_empty() && f.holes.is_empty());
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
    let mut angles = 0usize;
    let mut guarded: Vec<&str> = Vec::new();
    for p in &files {
        let bytes = read(p);
        let uncovered = p.ends_with(".mm") || p.ends_with(".metal");
        if !uncovered {
            // No tracked file the grammar covers is near the angle bound.
            angles = angles.max(angle_depth(&bytes).expect("inside the bound"));
        }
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
        let guard: Vec<_> = a
            .holes
            .iter()
            .filter(|h| h.kind == HoleKind::LinkageGuard)
            .collect();
        if !guard.is_empty() {
            assert_eq!(guard.len(), 2, "{p}");
            assert!(a.file_floor().is_none(), "{p}: a kept guard parsed clean");
            // The lines handed over as spaces are the guard's own.
            for h in &guard {
                let text = &bytes[h.span.start as usize..h.span.end as usize];
                let lines: Vec<&[u8]> = text.split(|b| *b == b'\n').collect();
                assert_eq!(lines.len(), 3, "{p}");
                assert_eq!(lines[0], b"#ifdef __cplusplus", "{p}");
                assert!(lines[2].starts_with(b"#endif"), "{p}");
            }
            guarded.push(p);
        }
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
        "c family here: {} files, {clean_n} parsed to symbols, {floored_n} at file level; deepest bracket nesting of a parsed file {deepest} (bound {MAX_C_BRACKET_DEPTH}); most unclosed angles in a statement {angles} (bound {MAX_C_ANGLE_DEPTH}); longest file {longest} bytes (bound {MAX_C_UNIT_BYTES}); linkage guard kept in {} files: {guarded:?}",
        files.len(),
        guarded.len()
    );
    assert!(angles * 2 <= MAX_C_ANGLE_DEPTH, "the bound has room");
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

// ------------------------------------------------------------ the angle bound

#[test]
fn the_angle_count_is_a_count_of_the_bytes() {
    let d = |s: &str| angle_depth(s.as_bytes());
    assert_eq!(d(""), Ok(0));
    assert_eq!(d("a < b;"), Ok(1));
    // A closed pair and a nested one.
    assert_eq!(d("A<B> x;"), Ok(1));
    assert_eq!(d("A<B<C>> x; D<E> y;"), Ok(2));
    // Every statement starts at zero: `;`, `{` and `}` end one.
    assert_eq!(d("a < b; c < d; e < f;"), Ok(1));
    assert_eq!(d("if (a < b) { c < d; } e < f"), Ok(1));
    assert_eq!(d("a < b , c < d , e < f"), Ok(3));
    // Shifts, `<=`, `<<=` and `<=>` open nothing; `->` closes nothing.
    assert_eq!(d("a << b << c <= d <<= e <=> f"), Ok(0));
    assert_eq!(d("a < p->q < r"), Ok(2));
    assert_eq!(d("a < b > c < d"), Ok(1));
    // An odd run is shifts and one `<`; an even run is shifts.
    assert_eq!(d("a <<< b"), Ok(1));
    assert_eq!(d("a <<<< b"), Ok(0));
    assert_eq!(d("a <<<= b"), Ok(0));
    // A `>` with nothing open is not a debt.
    assert_eq!(d("a > b > c < d"), Ok(1));
    // The bound: the offset of the `<` that passes it.
    let run = |n: usize| "a<".repeat(n);
    assert_eq!(d(&run(MAX_C_ANGLE_DEPTH)), Ok(MAX_C_ANGLE_DEPTH));
    assert_eq!(
        d(&run(MAX_C_ANGLE_DEPTH + 1)),
        Err(2 * MAX_C_ANGLE_DEPTH + 1)
    );
    let spaced = "a< <".repeat(MAX_C_ANGLE_DEPTH);
    assert_eq!(d(&spaced), Err(4 * (MAX_C_ANGLE_DEPTH / 2) + 1));
    let odd = "a<<<".repeat(MAX_C_ANGLE_DEPTH + 1);
    assert_eq!(d(&odd), Err(4 * MAX_C_ANGLE_DEPTH + 3));
}

/// The bound fires before the parser runs: the floor has the reason, the
/// offset the byte count gives, and no node count (no tree was built).
/// No clock is read here.
#[test]
fn hostile_unclosed_angles_are_a_typed_floor_at_the_bound() {
    let nest = |n: usize| format!("int x = {}1;\n", "a<".repeat(n));
    let at = nest(MAX_C_ANGLE_DEPTH);
    assert_eq!(angle_depth(at.as_bytes()), Ok(MAX_C_ANGLE_DEPTH));
    clean("t.cpp", &at);
    let past = nest(MAX_C_ANGLE_DEPTH + 1);
    let (reason, off, errors, missing, names) = floored("t.cpp", past.as_bytes());
    assert_eq!(reason, FloorReason::NestingBound);
    assert_eq!(off as usize, "int x = ".len() + 2 * MAX_C_ANGLE_DEPTH + 1);
    assert_eq!((errors, missing), (0, 0), "the parser was not run");
    assert_eq!(names, ["int", "x", "a"]);
    // The megabyte of them that was the slowest input measured: the same
    // floor, at the same offset.
    let mut big = String::from("int x = ");
    while big.len() + 2 < MAX_C_UNIT_BYTES - 4 {
        big.push_str("a<");
    }
    big.push_str("1;\n");
    assert!(big.len() <= MAX_C_UNIT_BYTES);
    let (reason, off, errors, missing, _) = floored("big.cpp", big.as_bytes());
    assert_eq!(reason, FloorReason::NestingBound);
    assert_eq!(off as usize, "int x = ".len() + 2 * MAX_C_ANGLE_DEPTH + 1);
    assert_eq!((errors, missing), (0, 0));
    // Many statements, each under the bound, are not floored by it; nor
    // are shifts and comparisons however many there are.
    let many = "int f(void) { return a < b; }\n".repeat(4 * MAX_C_ANGLE_DEPTH);
    assert_eq!(angle_depth(many.as_bytes()), Ok(1));
    clean("t.c", &many);
    let shifts = format!("int x = {}1;\n", "a << ".repeat(4 * MAX_C_ANGLE_DEPTH));
    assert_eq!(angle_depth(shifts.as_bytes()), Ok(0));
    clean("t.c", &shifts);
    let templates = "std::map<int, std::vector<int>> m;\n".repeat(4 * MAX_C_ANGLE_DEPTH);
    assert_eq!(angle_depth(templates.as_bytes()), Ok(2));
    clean("t.cpp", &templates);
}

// ---------------------------------------------------------- the linkage guard

const OPEN: &str = "#ifdef __cplusplus\nextern \"C\" {\n#endif";
const CLOSE: &str = "#ifdef __cplusplus\n} /* extern \"C\" */\n#endif";

/// The two guard holes of a unit as the text of their spans.
fn guard_holes<'a>(f: &UnitFacts, src: &'a str) -> Vec<&'a str> {
    f.holes
        .iter()
        .filter(|h| h.kind == HoleKind::LinkageGuard)
        .map(|h| {
            assert!(h.claimed.is_empty() && h.enclosing.is_none());
            slice(src, h.span)
        })
        .collect()
}

#[test]
fn the_exact_guard_parses_and_its_declarations_have_c_linkage() {
    let src = format!(
        "#ifndef API_H\n#define API_H\n#include <stddef.h>\nint before(void);\n\n{OPEN}\n\nint f(int a);\nstatic int hidden(void);\nstruct s {{ int x; }};\nnamespace n {{ void inner(void); }}\nextern \"C++\" {{ void cxx(void); }}\n\n{CLOSE}\n\nint after(void);\n#endif\n"
    );
    let f = clean("api.h", &src);
    assert_eq!(guard_holes(&f, &src), [OPEN, CLOSE]);
    assert_eq!(
        abi_of(&f),
        [
            ("before".to_string(), AbiRole::CUnmarked),
            ("f".to_string(), AbiRole::CLinkage),
            ("inner".to_string(), AbiRole::CLinkage),
            ("after".to_string(), AbiRole::CUnmarked)
        ],
        "only what stands between the two triples has the guard's linkage; a static function is no ABI name; a namespace inside the guard does not mangle; a C++ linkage block inside it is not C"
    );
    // Every span is an offset of the original bytes.
    for (i, s) in f.symbols.iter().enumerate() {
        let path = String::from_utf8(f.in_file_path(i).expect("a path")).expect("UTF-8");
        let want = match path.as_str() {
            "API_H" => "#define API_H\n",
            "f" => "int f(int a);",
            "hidden" => "static int hidden(void);",
            "s" => "struct s { int x; }",
            "n" => "namespace n { void inner(void); }",
            "n::inner" => "void inner(void);",
            "before" => "int before(void);",
            "after" => "int after(void);",
            "cxx" => "void cxx(void);",
            other => panic!("an unexpected symbol {other}"),
        };
        assert_eq!(slice(&src, s.span), want, "{path}");
        assert_eq!(
            s.span.start as usize,
            src.find(want).expect("the text is in the source"),
            "{path}"
        );
    }
    // A data member is no symbol of this model.
    assert_eq!(f.symbols.len(), 9);
    // The digests are those of the same declarations with no guard: the
    // guard's lines are no token of any symbol.
    let bare = clean("api.h", "int f(int a);\n");
    let digests = |u: &UnitFacts| {
        let i = (0..u.symbols.len())
            .find(|&i| u.in_file_path(i).expect("a path") == b"f")
            .expect("f");
        let a = u
            .abi
            .iter()
            .find(|a| a.name == b"f")
            .expect("f is an ABI name");
        (u.symbols[i].surface, a.signature)
    };
    assert_eq!(digests(&f), digests(&bare));
    assert_eq!(abi_of(&bare), [("f".to_string(), AbiRole::CUnmarked)]);
    // The facts are a function of the original bytes: they round-trip and
    // a second run gives the same bytes.
    let bytes = f.encode().expect("encodes");
    assert_eq!(UnitFacts::decode(&bytes).expect("decodes"), f);
    assert_eq!(
        facts_of("api.h", src.as_bytes()).encode().expect("encodes"),
        bytes
    );
}

#[test]
fn the_guard_is_read_with_other_spacing_line_ends_and_comments() {
    for (open, close) in [
        // Nothing but the guard and one declaration, from byte zero.
        (
            OPEN.to_string(),
            "#ifdef __cplusplus\n}\n#endif".to_string(),
        ),
        // Spaces and tabs inside the lines, a line comment after each
        // closing line.
        (
            "  #  ifdef\t__cplusplus  \n\textern  \"C\"\t{ \n #endif // c++".to_string(),
            "#ifdef __cplusplus\n}  // extern \"C\"\n#endif  /* __cplusplus */".to_string(),
        ),
        // CRLF line ends.
        (OPEN.replace('\n', "\r\n"), CLOSE.replace('\n', "\r\n")),
    ] {
        let nl = if open.contains('\r') { "\r\n" } else { "\n" };
        let src = format!("{open}{nl}int f(void);{nl}{close}{nl}");
        let f = clean("api.h", &src);
        assert_eq!(
            guard_holes(&f, &src),
            [open.as_str(), close.as_str()],
            "{src:?}"
        );
        assert_eq!(
            abi_of(&f),
            [("f".to_string(), AbiRole::CLinkage)],
            "{src:?}"
        );
        let s = &f.symbols[0];
        assert_eq!(slice(&src, s.span), "int f(void);");
    }
}

/// Every shape that is not the exact form is left alone: the file is read
/// as it stands, which the grammar cannot do across the conditional, so it
/// stays at the floor with a syntax error and no guard hole.
#[test]
fn each_near_miss_of_the_guard_stays_at_the_floor() {
    let decl = "int f(void);";
    let cases: Vec<(&str, String)> = vec![
        (
            "the `#if defined` spelling",
            format!("#if defined(__cplusplus)\nextern \"C\" {{\n#endif\n{decl}\n{CLOSE}\n"),
        ),
        (
            "two opening triples",
            format!("{OPEN}\n{OPEN}\n{decl}\n{CLOSE}\n{CLOSE}\n"),
        ),
        (
            "two pairs one after the other",
            format!("{OPEN}\n{decl}\n{CLOSE}\n{OPEN}\nint g(void);\n{CLOSE}\n"),
        ),
        ("no closing triple", format!("{OPEN}\n{decl}\n")),
        ("no opening triple", format!("{decl}\n{CLOSE}\n")),
        (
            "the closing triple first",
            format!("{CLOSE}\n{decl}\n{OPEN}\n"),
        ),
        (
            "an #else in the opening",
            format!("#ifdef __cplusplus\nextern \"C\" {{\n#else\n#endif\n{decl}\n{CLOSE}\n"),
        ),
        (
            "a token after the brace",
            format!("#ifdef __cplusplus\nextern \"C\" {{ int g(void);\n#endif\n{decl}\n{CLOSE}\n"),
        ),
        (
            "a token after the closing brace",
            format!("{OPEN}\n{decl}\n#ifdef __cplusplus\n}} int g(void);\n#endif\n"),
        ),
        (
            "a comment on the #ifdef line",
            format!("#ifdef __cplusplus // c++\nextern \"C\" {{\n#endif\n{decl}\n{CLOSE}\n"),
        ),
        (
            "a token after the comment of the closing brace",
            format!("{OPEN}\n{decl}\n#ifdef __cplusplus\n}} /* c */ int g(void);\n#endif\n"),
        ),
        (
            "a token after the comment of the #endif",
            format!("{OPEN}\n{decl}\n#ifdef __cplusplus\n}}\n#endif /* c */ int g(void);\n"),
        ),
        (
            "no blank between #ifdef and the name",
            format!("#ifdef__cplusplus\nextern \"C\" {{\n#endif\n{decl}\n{CLOSE}\n"),
        ),
        (
            "the closing triple in another conditional than the opening",
            format!("{OPEN}\n{decl}\n#if WIDE\n{CLOSE}\n#endif\n"),
        ),
        (
            "no blank between extern and the literal",
            format!("#ifdef __cplusplus\nextern\"C\" {{\n#endif\n{decl}\n{CLOSE}\n"),
        ),
        (
            "another macro name",
            format!("#ifdef __cplusplus_\nextern \"C\" {{\n#endif\n{decl}\n{CLOSE}\n"),
        ),
        (
            "another linkage",
            format!("#ifdef __cplusplus\nextern \"C++\" {{\n#endif\n{decl}\n{CLOSE}\n"),
        ),
        (
            "a blank line inside the triple",
            format!("#ifdef __cplusplus\n\nextern \"C\" {{\n#endif\n{decl}\n{CLOSE}\n"),
        ),
        (
            "a line comment that continues onto the next line",
            format!("{OPEN}\n{decl}\n#ifdef __cplusplus\n}} // done \\\n#endif\n"),
        ),
        (
            "a block comment that does not end on the line",
            format!("{OPEN}\n{decl}\n#ifdef __cplusplus\n}} /* done\n#endif */\n"),
        ),
        (
            "a block comment that runs over the #endif and ends on its line",
            format!("{OPEN}\n{decl}\n#ifdef __cplusplus\n}} /* a\n#endif /* b */\n"),
        ),
        (
            "the guard inside a namespace",
            format!("namespace n {{\n{OPEN}\n{decl}\n{CLOSE}\n}}\n"),
        ),
        (
            "the closing triple inside a function body",
            format!("{OPEN}\nint g(void) {{\n{CLOSE}\n"),
        ),
    ];
    for (what, src) in &cases {
        let (reason, _, errors, missing, names) = floored("api.hpp", src.as_bytes());
        assert_eq!(reason, FloorReason::SyntaxError, "{what}:\n{src}");
        assert!(errors + missing > 0, "{what}");
        assert!(
            names.contains(&"f".to_string()) || names.contains(&"g".to_string()),
            "{what}"
        );
        let f = facts_of("api.hpp", src.as_bytes());
        assert_eq!(f.holes.len(), 1, "{what}: only the floor");
    }
}

#[test]
fn a_guard_and_a_real_syntax_error_stay_at_the_floor() {
    // The broken line inside the guard, and after it.
    for src in [
        format!("{OPEN}\nint f(void);\nint )( broken;\n{CLOSE}\n"),
        format!("{OPEN}\nint f(void);\n{CLOSE}\nint )( broken;\n"),
    ] {
        let (reason, at, errors, missing, names) = floored("api.h", src.as_bytes());
        assert_eq!(reason, FloorReason::SyntaxError);
        assert!(errors + missing > 0);
        assert_eq!(names, scan_names(src.as_bytes()));
        let f = facts_of("api.h", src.as_bytes());
        assert_eq!(f.holes.len(), 1, "only the floor, no guard hole");
        // The fault is reported in the bytes as they are, not in the
        // blanked ones. Read as it stands the grammar loses the file at
        // the closing triple at the latest (that is where the four
        // tracked guarded headers were lost before the guard was
        // recognised), so the first fault is never after both.
        let broken = src.find("int )(").expect("the broken line");
        let close = src.find(CLOSE).expect("the closing triple");
        let limit = if broken < close {
            // A node around the broken tokens may start at `int`.
            broken + "int )".len()
        } else {
            close + CLOSE.len()
        };
        assert!((at as usize) < limit, "first fault at byte {at}:\n{src}");
    }
}

#[test]
fn guard_lines_that_are_not_code_are_not_a_guard() {
    // In a block comment: the file parses as it stands and nothing in it
    // has C linkage by a guard.
    // (The closing brace carries no comment here: one would end the
    // comment around it.)
    let src = format!("/*\n{OPEN}\n*/\nint f(void);\n/*\n#ifdef __cplusplus\n}}\n#endif\n*/\n");
    let f = clean("api.h", &src);
    assert!(guard_holes(&f, &src).is_empty());
    assert_eq!(abi_of(&f), [("f".to_string(), AbiRole::CUnmarked)]);
    // No guard at all: no hole, the roles as written.
    let f = clean("api.h", "int f(void);\n");
    assert!(f.holes.is_empty());
}
