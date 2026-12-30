//! The whole facts of small C and C++ sources, one line for each symbol,
//! reference and ABI name, and each limit of the C parser at its bound and
//! one past it. The expected lines were read against the sources.
//!
//! Provenance: written in this repository, packet of the planted faults, 2026-12-30.

use crate::common::{facts_of, slice};
use om_code::bounds;
use om_code::code_graph::{
    FloorReason, HoleKind, ParseStatus, UnitFacts, MAX_SEGMENTS, MAX_SEGMENT_BYTES,
    MAX_SYMBOL_NAME_BYTES, MAX_UNIT_BYTES,
};

/// `kind name ^parent |span text|` for each symbol, then each reference and
/// each ABI name.
fn dump(path: &str, src: &str) -> String {
    let f = facts_of(path, src.as_bytes());
    assert_eq!(f.status, ParseStatus::Parsed, "{path}: {src}");
    if let Some(h) = f.file_floor() {
        panic!("{path} is at the floor: {:?}", h.kind);
    }
    let mut out = String::new();
    for s in &f.symbols {
        let parent = s.parent.map_or(String::new(), |p| {
            format!(" ^{}", String::from_utf8_lossy(&f.symbols[p as usize].name))
        });
        out.push_str(&format!(
            "{} {}{parent} |{}|\n",
            s.kind.name(),
            String::from_utf8_lossy(&s.name),
            slice(src, s.span).replace('\n', "\\n")
        ));
    }
    for r in &f.references {
        let parent = r.enclosing.map_or(String::new(), |p| {
            format!(" ^{}", String::from_utf8_lossy(&f.symbols[p as usize].name))
        });
        let segments: Vec<_> = r
            .path
            .segments
            .iter()
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .collect();
        out.push_str(&format!(
            "ref {:?} {}{}{parent} |{}|\n",
            r.place,
            if r.path.global { "/" } else { "" },
            segments.join(" "),
            slice(src, r.span)
        ));
    }
    for a in &f.abi {
        out.push_str(&format!(
            "abi {} {}\n",
            a.role.name(),
            String::from_utf8_lossy(&a.name)
        ));
    }
    out
}

const CPP: &str = r#"template<class T> struct Box { void put(T v); struct In { int w; }; };
template<class T> void free_one(T v);
namespace ns {
int in_ns(void);
namespace deeper { void low(); }
}
namespace { void unnamed(); }
extern "C" void c_one(void);
extern "C" { int c_two(void) { return 0; } }
extern "C++" void not_c(void);
void plain(void);
static void hidden(void);
struct S {
    void member();
    static void smember();
    union { int a; } u;
};
typedef struct Pair { int l; } PairT, *PairP;
using Alias = int;
struct Conv { operator unsigned int(); Conv& operator new (unsigned long); };
int (paren)(void);
int ((twice))(void);
void (*pointer)(void);
int (*returns_pointer(void))(int);
auto [x, y] = pair;
void takes(void (*cb)(int inner), int value);
#define MANY 1
#define F(a) a
#include "dir//file.h"
#include </abs/sys.h>
#include NAME
#include MACRO(x)
"#;

#[test]
fn the_facts_of_a_cpp_source_are_these() {
    assert_eq!(dump("t.cpp", CPP), CPP_WANT);
}

#[test]
fn an_include_with_no_plain_name_keeps_the_file_at_the_floor() {
    for src in [
        "#include A::B(x)\n",
        "#include \"\"\n",
        "#include \"///\"\n",
    ] {
        let f = facts_of("t.cpp", src.as_bytes());
        assert!(f.file_floor().is_some() && f.references.is_empty(), "{src}");
    }
}

fn floor_of(path: &str, src: &str) -> Option<(FloorReason, u32)> {
    let f = facts_of(path, src.as_bytes());
    assert_eq!(f.status, ParseStatus::Parsed, "{path}");
    f.file_floor().map(|h| match &h.kind {
        HoleKind::FileFloor { reason, at, .. } => (*reason, at.start),
        other => panic!("{other:?}"),
    })
}

fn reason_of(path: &str, src: &str) -> Option<FloorReason> {
    floor_of(path, src).map(|(r, _)| r)
}

#[test]
fn a_symbol_name_and_an_include_are_read_up_to_their_bounds() {
    let name = |n: usize| format!("#define {} 1\n", "a".repeat(n));
    assert_eq!(reason_of("t.c", &name(MAX_SYMBOL_NAME_BYTES)), None);
    // Past the bound the file goes to the floor for the name, and there
    // the name is one identifier too long: refused, naming both.
    let past = facts_of("t.c", name(MAX_SYMBOL_NAME_BYTES + 1).as_bytes());
    let ParseStatus::Refused { reason, .. } = &past.status else {
        panic!("{:?}", past.status);
    };
    let why = String::from_utf8_lossy(reason);
    assert!(why.contains(FloorReason::NameBound.text()), "{why}");
    let parts = |n: usize| format!("#include \"{}\"\n", vec!["a"; n].join("/"));
    assert_eq!(reason_of("t.c", &parts(MAX_SEGMENTS)), None);
    assert_eq!(
        reason_of("t.c", &parts(MAX_SEGMENTS + 1)),
        Some(FloorReason::NameBound)
    );
    let part = |n: usize| format!("#include \"d/{}\"\n", "a".repeat(n));
    assert_eq!(reason_of("t.c", &part(MAX_SEGMENT_BYTES)), None);
    // Past the bound the floor names the include's word, which is one
    // identifier too long for the floor too: the file is refused.
    let past = facts_of("t.c", part(MAX_SEGMENT_BYTES + 1).as_bytes());
    assert!(matches!(past.status, ParseStatus::Refused { .. }));
}

#[test]
fn a_file_at_the_floor_claims_identifiers_up_to_their_bound_and_its_own() {
    let word = |n: usize| format!("x {}", "a".repeat(n));
    let at = facts_of("t.mm", word(MAX_SEGMENT_BYTES).as_bytes());
    assert_eq!(at.status, ParseStatus::Parsed);
    assert_eq!(at.holes[0].claimed.len(), 2);
    let past = facts_of("t.mm", word(MAX_SEGMENT_BYTES + 1).as_bytes());
    assert!(matches!(past.status, ParseStatus::Refused { .. }));

    let filled = |n: usize| format!("x{}", " ".repeat(n - 1));
    let at = facts_of("t.mm", filled(MAX_UNIT_BYTES as usize).as_bytes());
    assert_eq!(at.status, ParseStatus::Parsed);
    let past = facts_of("t.mm", filled(MAX_UNIT_BYTES as usize + 1).as_bytes());
    assert!(matches!(past.status, ParseStatus::Refused { .. }));
}

/// `int a0(void),..;` of `n` functions, the whole declaration `len` bytes.
fn declarators(n: usize, len: usize) -> String {
    let names: Vec<String> = (0..n).map(|i| format!("a{i}(void)")).collect();
    let head = format!("int {}", names.join(","));
    let fill = len - head.len() - "/**/;".len();
    format!("{head}/*{}*/;", " ".repeat(fill))
}

#[test]
fn what_symbols_render_is_bounded_to_the_byte() {
    // Each of the eight is charged the whole declaration.
    let each = bounds::MAX_C_RENDERED_BYTES / 8;
    assert_eq!(each, bounds::MAX_C_UNIT_BYTES);
    assert_eq!(reason_of("t.c", &declarators(8, each)), None);
    // The same bound reached from a later start: the declaration's length
    // counts, not where it ends.
    let later = format!("int z;\n{}", declarators(8, each - 7));
    assert_eq!(reason_of("t.c", &later), None);
    assert_eq!(
        reason_of("t.c", &declarators(9, each - 8)),
        Some(FloorReason::NotModelled)
    );
    // Namespaces one inside another each render what they hold.
    let nested = |n: usize| {
        format!(
            "{}/*{}*/{}",
            "namespace n {".repeat(n),
            " ".repeat(1_000_000),
            "}".repeat(n)
        )
    };
    assert_eq!(reason_of("t.cpp", &nested(8)), None);
    assert_eq!(
        reason_of("t.cpp", &nested(9)),
        Some(FloorReason::NotModelled)
    );
}

#[test]
fn classes_and_namespaces_nest_to_the_bound_and_not_past_it() {
    let classes = |n: usize| {
        let open: String = (0..n).map(|i| format!("struct s{i} {{ ")).collect();
        format!("{open}int m();{}\n", "};".repeat(n))
    };
    let max = bounds::MAX_C_SYMBOL_DEPTH;
    assert_eq!(reason_of("t.cpp", &classes(max)), None);
    assert_eq!(
        reason_of("t.cpp", &classes(max + 1)),
        Some(FloorReason::NestingBound)
    );
    let spaces = |n: usize| format!("{}void f();{}\n", "namespace n { ".repeat(n), "}".repeat(n));
    assert_eq!(reason_of("t.cpp", &spaces(max)), None);
    assert_eq!(
        reason_of("t.cpp", &spaces(max + 1)),
        Some(FloorReason::NestingBound)
    );
}

#[test]
fn the_syntax_tree_is_as_deep_as_its_bound_and_not_deeper() {
    // Each term of a sum is one level of the tree.
    let sum = |n: usize| format!("int x = 1{};\n", "+1".repeat(n));
    let first_past = (bounds::MAX_C_TREE_DEPTH - 16..bounds::MAX_C_TREE_DEPTH + 16)
        .find(|n| floor_of("t.c", &sum(*n)).is_some())
        .expect("a bound");
    assert_eq!(first_past, FIRST_PAST_TREE_DEPTH);
    // Two places as deep as each other: the floor names the first.
    let n = FIRST_PAST_TREE_DEPTH + 4;
    let two = format!("{}{}", sum(n), sum(n));
    let (reason, at) = floor_of("t.c", &two).expect("at the floor");
    assert_eq!(reason, FloorReason::NestingBound);
    assert!((at as usize) < sum(n).len(), "{at}");
}

#[test]
fn a_guard_is_read_at_the_end_of_a_file_with_no_last_line_break() {
    let src =
        "#ifdef __cplusplus\nextern \"C\" {\n#endif\nvoid f(void);\n#ifdef __cplusplus\n}\n#endif";
    for text in [src.to_string(), src.replace('\n', "\r\n")] {
        assert_eq!(
            dump("t.h", &text),
            "extern_fn f |void f(void);|\nabi c_linkage f\n"
        );
    }
}

#[test]
fn a_preprocessor_word_is_one_token_however_it_is_spaced() {
    let surface = |src: &str| {
        let f: UnitFacts = facts_of("t.cpp", src.as_bytes());
        assert!(f.file_floor().is_none(), "{src}");
        (f.symbols[0].surface.0, f.symbols[0].body.0)
    };
    let in_ns = |line: &str| format!("struct s {{\n{line} A\nint x;\n#endif\n}};\n");
    assert_eq!(surface(&in_ns("#ifdef")), surface(&in_ns("#  ifdef")));
    assert_ne!(surface(&in_ns("#ifdef")), surface(&in_ns("#ifndef")));
    // A namespace is its own name; what it holds is each its own symbol.
    assert_eq!(
        surface("namespace n { int a(); }\n"),
        surface("namespace n { int b(); }\n")
    );
}

/// The unit, the declaration, the initialised declarator and the number
/// are four levels around the sum, so this many terms is the first past.
const FIRST_PAST_TREE_DEPTH: usize = bounds::MAX_C_TREE_DEPTH - 3;
const CPP_WANT: &str = r#"struct Box |template<class T> struct Box { void put(T v); struct In { int w; }; };|
extern_fn put ^Box |void put(T v);|
struct In ^Box |struct In { int w; }|
extern_fn free_one |template<class T> void free_one(T v);|
module ns |namespace ns {\nint in_ns(void);\nnamespace deeper { void low(); }\n}|
extern_fn in_ns ^ns |int in_ns(void);|
module deeper ^ns |namespace deeper { void low(); }|
extern_fn low ^deeper |void low();|
module <anonymous> |namespace { void unnamed(); }|
extern_fn unnamed ^<anonymous> |void unnamed();|
extern_fn c_one |void c_one(void);|
function c_two |int c_two(void) { return 0; }|
extern_fn not_c |void not_c(void);|
extern_fn plain |void plain(void);|
extern_fn hidden |static void hidden(void);|
struct S |struct S {\n    void member();\n    static void smember();\n    union { int a; } u;\n}|
extern_fn member ^S |void member();|
extern_fn smember ^S |static void smember();|
struct Pair |struct Pair { int l; }|
type_alias PairT |PairT|
type_alias PairP |*PairP|
type_alias Alias |using Alias = int;|
struct Conv |struct Conv { operator unsigned int(); Conv& operator new (unsigned long); }|
extern_fn operator unsigned int ^Conv |operator unsigned int();|
extern_fn operator new ^Conv |Conv& operator new (unsigned long);|
extern_fn paren |int (paren)(void);|
extern_fn twice |int ((twice))(void);|
extern_fn returns_pointer |int (*returns_pointer(void))(int);|
extern_fn takes |void takes(void (*cb)(int inner), int value);|
macro_def MANY |#define MANY 1\n|
macro_def F |#define F(a) a\n|
ref Include { form: Quote } dir file.h |#include "dir//file.h"|
ref Include { form: Angle } /abs sys.h |#include </abs/sys.h>|
ref Include { form: Computed } NAME |#include NAME|
ref Include { form: Computed } MACRO |#include MACRO(x)|
abi c_linkage c_one
abi c_linkage c_two
abi c_unmarked plain
abi c_unmarked paren
abi c_unmarked twice
abi c_unmarked returns_pointer
abi c_unmarked takes
"#;

#[test]
fn a_name_in_parentheses_still_declares_a_function_with_parameters() {
    // The `a` of the body is the parameter, so it is no reference.
    assert_eq!(
        dump("t.c", "int (f)(int a) { return a; }\n"),
        "function f |int (f)(int a) { return a; }|\nabi c_unmarked f\n"
    );
    // Nor is the parameter's name part of the signature.
    let signature = |src: &str| facts_of("t.c", src.as_bytes()).abi[0].signature;
    assert!(signature("int (f)(int a);\n").is_some());
    assert_eq!(
        signature("int (f)(int a);\n"),
        signature("int (f)(int b);\n")
    );
}

#[test]
fn a_space_stays_between_a_word_and_a_name_that_starts_with_a_line() {
    let got = dump("t.cpp", "struct S { operator _T(); };\n");
    assert!(got.contains("operator _T ^S "), "{got}");
}

#[test]
fn a_constructor_is_no_name_that_c_could_link_to() {
    let got = dump("t.cpp", "struct S { S() {} };\n");
    assert!(
        got.contains("function S ^S ") && !got.contains("abi "),
        "{got}"
    );
}

#[test]
fn a_space_stays_between_two_words_of_a_name_in_angle_brackets() {
    let got = dump("t.cpp", "template<> struct A<const _x> {};\n");
    assert!(got.contains("struct A<const _x> |"), "{got}");
}
