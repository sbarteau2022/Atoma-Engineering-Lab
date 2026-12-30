//! Faults of the crate audit: text that made this crate abort, run for
//! minutes or give a wrong link (CD-1 to CD-15 of the crate's SITREP, and
//! what the review of those fixes found). Each was seen to fail with its
//! fix undone, but two, which hold that what was right before stays right
//! and passed then too: `a_list_of_closures_and_of_blocks_is_still_counted_item_by_item`
//! and `a_modules_body_digest_is_that_of_its_own_tokens_however_it_is_nested`.
//!
//! The link tests run on a thread of 2 MiB, the stack the standard library
//! gives a spawned thread, and fail after a deadline that is many times
//! what the fixed code takes in a debug build.
//!
//! Provenance: written in this repository for the crate audit, 2026-12-29.

use crate::common::{link_files, refused, sym};
use om_code::bounds::{MAX_CHAIN, MAX_DEPTH};
use om_code::code_graph::SymbolKind;
use om_code::code_link::{LinkKind, Reason, Standing};
use om_code::contract::seen;
use om_code::link::Linked;
use om_code::port::LinkedCode;
use std::sync::mpsc;
use std::time::Duration;

/// Links `files` on a thread of 2 MiB and waits at most `seconds`.
fn link_within(seconds: u64, files: Vec<(String, String)>) -> Result<Linked, String> {
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .stack_size(2 << 20)
        .spawn(move || {
            let files: Vec<(&str, &str)> = files
                .iter()
                .map(|(p, t)| (p.as_str(), t.as_str()))
                .collect();
            let _ = tx.send(link_files(&files));
        })
        .expect("a thread starts");
    rx.recv_timeout(Duration::from_secs(seconds))
        .unwrap_or_else(|_| panic!("the link did not end within {seconds} s"))
}

/// A workspace of one package `p` with the given files.
fn package(files: &[(&str, String)]) -> Vec<(String, String)> {
    let mut all = vec![(
        "Cargo.toml".to_string(),
        "[package]\nname = \"p\"\n".to_string(),
    )];
    all.extend(files.iter().map(|(p, t)| (p.to_string(), t.clone())));
    all
}

fn lib(text: String) -> Vec<(String, String)> {
    package(&[("src/lib.rs", text)])
}

/// The reasons of the unresolved claims whose path reads `path`.
fn unresolved(g: &Linked, path: &str) -> Vec<Reason> {
    g.graph
        .claimed
        .iter()
        .filter(|l| l.path.text() == path)
        .filter_map(|l| match l.standing {
            Standing::Unresolved { reason } => Some(reason),
            _ => None,
        })
        .collect()
}

#[test]
fn attributes_and_doc_comments_add_nothing_to_a_chain() {
    let n = 100_000;
    let (outer, inner) = ("/// d\n".repeat(n), "//! d\n".repeat(n));
    for src in [
        format!("{inner}fn f() {{}}\n"),
        format!("{outer}fn f() {{}}\n"),
        format!("mod m {{\n{inner}fn f() {{}}\n}}\n"),
        format!("struct S {{\n{outer}a: u8,\n}}\n"),
        format!("fn f() {{ let x = g(\n{outer}1); }}\n"),
        format!("fn f() {{\n{inner}g(); }}\n"),
        format!("fn f() {{ match 1 {{\n{outer}_ => {{}}\n}} }}\n"),
    ] {
        crate::common::parsed(&src);
    }
}

#[test]
fn a_chain_with_attributes_in_it_is_counted_as_without_them() {
    let n = MAX_CHAIN;
    for (name, body) in [
        ("sums", format!("let _ = {}0;", "#[a] x + ".repeat(n))),
        (
            "assignments of inner and outer",
            format!("{}0;", "#![a] a = #[b] ".repeat(n)),
        ),
        (
            "closures after an attribute",
            format!("let _ = {}0;", "#[a] |a,| ".repeat(n)),
        ),
        (
            "closures after an inner attribute",
            format!("let _ = {}0;", "#![a] |a,| ".repeat(n)),
        ),
        (
            "a value of an attribute",
            format!("#[a = {}0] fn g() {{}}", "- ".repeat(n)),
        ),
    ] {
        let src = format!("fn f() {{\n{body}\n}}\n");
        let (line, reason) = refused(src.as_bytes());
        assert_eq!(line, 2, "{name}");
        assert!(reason.contains("past the bound"), "{name}: {reason}");
    }
}

#[test]
fn a_chain_that_goes_on_past_a_comma_or_a_block_is_counted() {
    let n = MAX_CHAIN;
    for (name, body) in [
        (
            "closures with two parameters",
            format!("let _ = {}0;", "|a, b| ".repeat(n)),
        ),
        (
            "closures with a trailing comma",
            format!("let _ = {}0;", "|_,| ".repeat(n)),
        ),
        (
            "closures after return",
            format!("return {}0;", "|a,| ".repeat(n)),
        ),
        (
            "closures after move",
            format!("let _ = {}0;", "move |a,| ".repeat(n)),
        ),
        ("assigned blocks", format!("{}0;", "a = {} = ".repeat(n))),
        ("sums of blocks", format!("let _ = {}0;", "{} + ".repeat(n))),
        (
            "else if with a block for a condition",
            format!("if a {{}} {}", "else if {a} {} ".repeat(n)),
        ),
        (
            "calls of blocks",
            format!("let _ = {{}}{};", "()".repeat(n)),
        ),
    ] {
        let src = format!("fn f() {{\n{body}\n}}\n");
        let (line, reason) = refused(src.as_bytes());
        assert_eq!(line, 2, "{name}");
        assert!(reason.contains("past the bound"), "{name}: {reason}");
    }
}

#[test]
fn a_list_of_closures_and_of_blocks_is_still_counted_item_by_item() {
    // Each item ends at its comma or after its block: none of these adds up.
    let n = MAX_CHAIN;
    for body in [
        format!("let _ = [{}];", "|a, b| a | b, ".repeat(n)),
        format!("let _ = [{}];", "move || 0, ".repeat(n)),
        format!("let _ = f(x || y, {});", "|a| a, ".repeat(n)),
        "if a { b(); } ".repeat(n),
        "match a { _ => {} } ".repeat(n),
    ] {
        crate::common::parsed(&format!("fn f() {{\n{body}\n}}\n"));
    }
}

#[test]
fn a_long_chain_of_renames_is_claimed_and_does_not_abort() {
    let n = 20_000;
    let mut text: String = (0..n)
        .map(|i| format!("use self::a{} as a{i};\n", i + 1))
        .collect();
    text.push_str(&format!("fn a{n}() {{}}\nfn f() {{ a0(); }}\n"));
    let g = link_within(120, lib(text)).expect("links");
    assert_eq!(unresolved(&g, "a0"), [Reason::ReexportDepth]);
}

#[test]
fn a_long_chain_of_globs_is_claimed_and_does_not_abort() {
    let n = 20_000;
    let mut text: String = (0..n)
        .map(|i| format!("mod m{i} {{ pub use super::m{}::*; }}\n", i + 1))
        .collect();
    text.push_str(&format!(
        "mod m{n} {{ pub fn x() {{}} }}\nuse m0::*;\nfn f() {{ x(); }}\n"
    ));
    let g = link_within(120, lib(text)).expect("links");
    assert_eq!(unresolved(&g, "x"), [Reason::ReexportDepth]);
}

#[test]
fn a_manifest_value_nested_past_the_depth_is_refused() {
    let deep = |n: usize| format!("x = {}{}\n", "[".repeat(n), "]".repeat(n));
    om_code::manifest::read_toml("Cargo.toml", &deep(MAX_DEPTH)).expect("at the depth");
    for n in [MAX_DEPTH + 1, 100_000] {
        for text in [
            deep(n),
            format!("x = {}{}\n", "{ a = ".repeat(n), " }".repeat(n)),
        ] {
            let e = om_code::manifest::read_toml("Cargo.toml", &text).expect_err("too deep");
            assert!(e.what.contains("nests past"), "{}", e.what);
        }
    }
}

#[test]
fn files_that_would_be_placed_without_end_are_refused() {
    // Each file declares the next one twice: 2^21 ways to reach the last.
    let n = 22;
    let files: Vec<(String, String)> = (0..n)
        .map(|i| {
            let text = if i + 1 == n {
                "pub fn x() {}\n".to_string()
            } else {
                let next = i + 1;
                format!("#[path = \"f{next}.rs\"] mod a;\n#[path = \"f{next}.rs\"] mod b;\n")
            };
            let name = if i == 0 {
                "src/lib.rs".to_string()
            } else {
                format!("src/f{i}.rs")
            };
            (name, text)
        })
        .collect();
    let refs: Vec<(&str, String)> = files.iter().map(|(p, t)| (p.as_str(), t.clone())).collect();
    let e = link_within(60, package(&refs)).expect_err("refused");
    assert!(e.contains("budget is spent"), "{e}");
}

#[test]
fn modules_that_glob_each_other_do_not_take_exponential_time() {
    let n = 40;
    let text: String = (0..n)
        .map(|i| {
            let globs: String = (0..n)
                .filter(|j| *j != i)
                .map(|j| format!("pub use super::m{j}::*; "))
                .collect();
            format!("pub mod m{i} {{ {globs} pub fn x{i}() {{}} }}\n")
        })
        .chain(["use m0::*;\nfn f() { nowhere(); x7(); }\n".to_string()])
        .collect();
    let g = link_within(60, lib(text)).expect("links");
    assert_eq!(unresolved(&g, "nowhere"), [Reason::NoSuchName]);
    let x = sym(&g.graph, "p::m7::x7", SymbolKind::Function);
    assert!(g
        .graph
        .proven
        .iter()
        .any(|l| l.kind == LinkKind::Calls && l.to == x));
}

#[test]
fn imports_that_go_round_do_not_take_exponential_time() {
    // Each name is brought in from the next two, the last from the first.
    let n = 60;
    let mut text: String = (0..n)
        .map(|i| {
            format!(
                "use self::n{} as n{i};\nuse self::n{} as n{i};\n",
                (i + 1) % n,
                (i + 2) % n
            )
        })
        .collect();
    text.push_str("fn f() { n0(); }\n");
    let g = link_within(60, lib(text)).expect("links");
    assert_eq!(unresolved(&g, "n0").len(), 1);
}

#[test]
fn many_globs_and_many_unknown_names_end_in_time() {
    let n = 3000;
    let mut text: String = (0..n)
        .map(|i| format!("mod m{i} {{ pub fn x{i}() {{}} }}\nuse m{i}::*;\n"))
        .collect();
    let calls: String = (0..n).map(|i| format!("y{i}(); ")).collect();
    text.push_str(&format!("fn f() {{ {calls} x7(); }}\n"));
    let g = link_within(30, lib(text)).expect("links");
    assert_eq!(unresolved(&g, "y2999"), [Reason::NoSuchName]);
    let x = sym(&g.graph, "p::m7::x7", SymbolKind::Function);
    assert!(g
        .graph
        .proven
        .iter()
        .any(|l| l.kind == LinkKind::Calls && l.to == x));
}

#[test]
fn one_module_declared_once_for_each_target_is_one_module() {
    let text = "#[cfg(unix)]\nmod s;\n#[cfg(windows)]\nmod s;\nfn g() { s::f(); }\n";
    let g = link_within(
        60,
        package(&[
            ("src/lib.rs", text.to_string()),
            ("src/s.rs", "pub fn f() {}\n".to_string()),
        ]),
    )
    .expect("links");
    let f = sym(&g.graph, "p::s::f", SymbolKind::Function);
    assert!(g
        .graph
        .proven
        .iter()
        .any(|l| l.kind == LinkKind::Calls && l.to == f));
}

#[test]
fn a_dependency_is_named_by_the_name_of_its_library() {
    let files = [
        (
            "Cargo.toml",
            "[workspace]\nmembers = [\"a\", \"b\", \"c\"]\n",
        ),
        (
            "a/Cargo.toml",
            "[package]\nname = \"a-pkg\"\n[lib]\nname = \"alib\"\n",
        ),
        ("a/src/lib.rs", "pub fn f() {}\n"),
        (
            "b/Cargo.toml",
            "[package]\nname = \"b\"\n[dependencies]\na-pkg = { path = \"../a\" }\n",
        ),
        ("b/src/lib.rs", "pub fn g() { alib::f(); a_pkg::f(); }\n"),
        (
            "c/Cargo.toml",
            "[package]\nname = \"c\"\n[dependencies]\nother = { path = \"../a\", package = \"a-pkg\" }\n",
        ),
        ("c/src/lib.rs", "pub fn h() { other::f(); }\n"),
    ];
    let g = link_files(&files).expect("links").graph;
    let f = sym(&g, "a-pkg::f", SymbolKind::Function);
    let calls: Vec<String> = g
        .proven
        .iter()
        .filter(|l| l.kind == LinkKind::Calls && l.to == f)
        .map(|l| l.site.line.to_string() + " " + &crate::common::unit_path(&g, l.site.unit))
        .collect();
    assert_eq!(calls, ["1 b/src/lib.rs", "1 c/src/lib.rs"], "{calls:?}");
    let wrong: Vec<_> = g
        .claimed
        .iter()
        .filter(|l| l.path.text() == "a_pkg::f")
        .collect();
    assert_eq!(wrong.len(), 1, "the package name is not a name in code");
}

#[test]
fn modules_nested_around_many_functions_end_in_time() {
    let depth = 60;
    let body = "a + a * a - a; ".repeat(10);
    let fns: String = (0..10_000)
        .map(|i| format!("fn f{i}(a: u32) {{ {body}}}\n"))
        .collect();
    let src = format!("{}{fns}{}", "mod m { ".repeat(depth), "}".repeat(depth));
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(crate::common::parsed(&src).symbols.len());
    });
    let symbols = rx
        .recv_timeout(Duration::from_secs(30))
        .expect("the unit is read within 30 s");
    assert_eq!(symbols, 10_000 + depth);
}

#[cfg(feature = "c-family")]
#[test]
fn one_declaration_of_many_names_ends_in_time() {
    use om_code::code_graph::{HoleKind, UnitFacts};
    let list = |word: &str, n: usize, tail: &str| {
        let names: Vec<String> = (0..n).map(|i| format!("{word}{i}{tail}")).collect();
        format!("int {};\n", names.join(",\n"))
    };
    let read = |src: String| -> UnitFacts {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(crate::common::facts_of("t.c", src.as_bytes()));
        });
        rx.recv_timeout(Duration::from_secs(30))
            .expect("the unit is read within 30 s")
    };
    let floored = |f: &UnitFacts| {
        f.holes
            .iter()
            .any(|h| matches!(h.kind, HoleKind::FileFloor { .. }))
    };
    let at = read(list("f", 700, "(void)"));
    assert!(!floored(&at));
    assert_eq!(at.symbols.len(), 700);
    for tail in ["(void)", ""] {
        let past = if tail.is_empty() {
            format!("typedef {}", list("t", 60_000, tail))
        } else {
            list("f", 8000, tail)
        };
        assert!(floored(&read(past)));
    }
    // Among functions, variables count too: each surface walks past them.
    let mixed = format!(
        "int {}{};\n",
        "v,".repeat(300_000),
        "f(void),".repeat(1000) + "g(void)"
    );
    assert!(floored(&read(mixed)));
    // Variables make no symbol and are read however many there are.
    let variables = read(list("v", 60_000, ""));
    assert!(!floored(&variables) && variables.symbols.is_empty());
    // The count is of the file: many declarations, each short of it alone.
    let names = |head: &str, name: &str| format!("{head}{};\n", vec![name; 1023].join(","));
    for src in [
        names("int ", "f()").repeat(200),
        names("int v,", "f()").repeat(200),
        names("int ", "f(int a,int b,int c,int d)").repeat(30),
    ] {
        assert!(floored(&read(src)));
    }
    // A comment is a child of the definition it stands in.
    let commented = read(format!("int f()\n{}{{}}\n", "/**/".repeat(200_000)));
    assert!(!floored(&commented) && commented.symbols.len() == 1);
}

#[test]
fn a_modules_body_digest_is_that_of_its_own_tokens_however_it_is_nested() {
    let src = "#[cfg(a)]\npub(crate) mod a { //! inner\n    #![allow(y)]\n    /** d */ pub unsafe mod b {\n        use std::fmt; m!(); extern \"C\" { fn z(); }\n        fn f() { mod c { mod d {} } }\n        const _: () = { mod q { trait R { fn r() {} } } };\n        mod n;\n    }\n}\n";
    let facts = crate::common::parsed(src);
    let modules: Vec<_> = facts
        .symbols
        .iter()
        .filter(|s| s.kind == SymbolKind::Module)
        .collect();
    assert_eq!(modules.len(), 6);
    for m in modules {
        let own = crate::common::slice(src, m.span);
        let tokens: proc_macro2::TokenStream = own.parse().expect("lexes");
        assert_eq!(m.body, om_code::render::body_digest(tokens), "{own}");
    }
}

#[test]
fn a_file_that_is_no_longer_what_was_indexed_is_compared_whole() {
    let before = "pub fn f() {}\n\npub fn g() {}\n";
    let paths = std::collections::BTreeSet::from(["src/lib.rs".to_string()]);
    let code = |text: &str| {
        let manifest = "[package]\nname = \"a\"\nversion = \"0.1.0\"\nedition = \"2021\"\n";
        let listed = ["Cargo.toml", "src/lib.rs"].map(String::from).into();
        LinkedCode::build(&listed, b"c", &mut |p| {
            Ok(if p == "src/lib.rs" { text } else { manifest }.into())
        })
        .unwrap()
    };
    let (base, sent) = (code(before), code("pub fn f() {}\n\npub fn g() { f() }\n"));
    // The sent file was cut short after it was indexed.
    let read = |is_sent: bool, _: &str| Some(if is_sent { "pub" } else { before }.into());
    let said = seen(&base, &sent, &paths, &read);
    assert_eq!(said.also, ["src/lib.rs"]);
}

#[test]
fn a_long_parent_chain_is_checked_in_time() {
    let manifest = "[package]\nname = \"a\"\nversion = \"0.1.0\"\nedition = \"2021\"\n";
    let files = [("Cargo.toml", manifest), ("src/lib.rs", "pub fn f() {}\n")];
    let mut graph = link_files(&files).unwrap().graph;
    // 200,000 symbols, each the child of the next, the last one of the root.
    let root = graph
        .symbols
        .iter()
        .find(|s| s.parent.is_none())
        .cloned()
        .unwrap();
    let count = 200_000u32;
    graph.symbols = (0..count)
        .map(|i| {
            let mut s = root.clone();
            s.id.0 = [0; 32];
            s.id.0[28..].copy_from_slice(&i.to_be_bytes());
            if i + 1 < count {
                s.qpath = b"m".to_vec();
                s.parent = Some(i + 1);
            }
            s
        })
        .collect();
    (graph.proven, graph.claimed) = (Vec::new(), Vec::new());
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || tx.send(graph.check().map_err(|e| e.to_string())));
    let said = rx.recv_timeout(Duration::from_secs(10));
    assert_eq!(said, Ok(Ok(())), "not checked within 10 s");
}

/// `n` modules that are all the file `u.rs`, which holds `body`.
fn many_of_one_file(n: usize, body: String) -> Vec<(String, String)> {
    let mods = (0..n)
        .map(|i| format!("#[path = \"u.rs\"] mod a{i};\n"))
        .collect();
    package(&[("src/lib.rs", mods), ("src/u.rs", body)])
}

/// `k` modules inside one another with names of `len` bytes, then `n`
/// functions in the innermost.
fn long_names(k: usize, len: usize, n: usize) -> String {
    let opens: String = (0..k)
        .map(|i| format!("mod {}{i} {{ ", "n".repeat(len)))
        .collect();
    format!("{opens}{}{}", "fn f() {}\n".repeat(n), "}".repeat(k))
}

#[test]
fn what_is_made_from_two_small_numbers_is_refused_by_the_budget() {
    let impls = "impl S { fn f() {} }\n".repeat(8000);
    for (shape, files) in [
        (
            "imports of a file placed many times",
            many_of_one_file(3000, "use a::b;\n".repeat(3000)),
        ),
        (
            "calls of a file placed many times",
            many_of_one_file(3000, format!("fn f() {{ {} }}\n", "g();".repeat(3000))),
        ),
        ("long qualified names", lib(long_names(60, 250, 100_000))),
        (
            "many definitions of one name and many calls of it",
            lib(format!(
                "{}fn g() {{ {} }}\n",
                "fn f() {}\n".repeat(10_000),
                "f();".repeat(10_000)
            )),
        ),
        (
            "many impls and many calls through the type",
            lib(format!(
                "struct S;\n{impls}fn g() {{ {} }}\n",
                "S::f();".repeat(8000)
            )),
        ),
        (
            "one glob of a name that is many modules",
            lib(format!(
                "fn g() {{ {} }}\n{}use a::*;\nmod h {{ {} }}\n",
                (0..20_000).map(|i| format!("q{i}();")).collect::<String>(),
                "mod a {}\n".repeat(20_000),
                (0..20_000)
                    .map(|i| format!("pub fn q{i}() {{}}\n"))
                    .collect::<String>()
            )),
        ),
        (
            "macro calls of a file placed many times",
            many_of_one_file(20_000, "m!();\n".repeat(100_000)),
        ),
        (
            "many candidates copied from a memo again and again",
            lib(format!(
                "mod x {{ {} }}\n{}mod s {{ {} }}\nfn g() {{ s::f(); }}\n",
                "pub fn f() {}\n".repeat(3000),
                (0..3000)
                    .map(|i| format!("pub mod m{i} {{ pub use super::x::*; }}\n"))
                    .collect::<String>(),
                (0..3000)
                    .map(|i| format!("pub use super::m{i}::*;\n"))
                    .collect::<String>()
            )),
        ),
    ] {
        let e = link_within(120, files).expect_err("refused");
        assert!(e.contains("budget is spent"), "{shape}: {e}");
    }
}

#[test]
fn a_qualified_name_past_the_bound_is_refused_where_it_is_made() {
    // Three files, each a module of the last one's innermost, 90 names of
    // 250 bytes deep: one file cannot reach the bound.
    let name = |i: usize| format!("{}{i}", "n".repeat(250));
    let opens: String = (0..90).map(|i| format!("mod {} {{ ", name(i))).collect();
    let dir: String = (0..90).map(|i| format!("{}/", name(i))).collect();
    let body = format!("{opens}mod x; {}", "}".repeat(90));
    let second = format!("src/{dir}x.rs");
    let third = format!("src/{dir}x/{dir}x.rs");
    let files = package(&[
        ("src/lib.rs", body.clone()),
        (second.as_str(), body.clone()),
        (third.as_str(), body),
    ]);
    let e = link_within(60, files).expect_err("refused");
    assert!(e.contains("a qualified name is too long"), "{e}");
}

#[test]
fn the_order_of_two_uses_does_not_change_what_the_depth_bound_says() {
    // m0 reaches m128 through 128 globs; g asks a module in the middle.
    let n = 128;
    let mods: String = (0..n)
        .map(|i| format!("mod m{i} {{ pub use super::m{}::*; }}\n", i + 1))
        .collect();
    let mods = format!("{mods}mod m{n} {{ pub fn x() {{}} }}\n");
    let (far, mid) = ("fn f() { m0::x(); }\n", "fn g() { m28::x(); }\n");
    for text in [format!("{mods}{far}{mid}"), format!("{mods}{mid}{far}")] {
        let g = link_within(60, lib(text)).expect("links");
        assert_eq!(unresolved(&g, "m0::x"), [Reason::ReexportDepth]);
        assert_eq!(unresolved(&g, "m28::x"), [Reason::NoSuchMember]);
    }
}

/// Whether a `Calls` link of `g` ends at the function `to`.
fn called(g: &Linked, to: &str) -> bool {
    let to = sym(&g.graph, to, SymbolKind::Function);
    g.graph
        .proven
        .iter()
        .any(|l| l.kind == LinkKind::Calls && l.to == to)
}

#[test]
fn what_is_found_inside_a_cycle_is_not_taken_for_the_answer_outside_it() {
    // A scope lookup found while an import it needed was held back.
    let held = "use m1::*; pub mod m0 { pub use crate::E::E::*; pub use super::E::*; } \
                pub mod m1 { pub enum E { a, b } } use m0::*; fn g() { crate::a(); }\n";
    let g = link_within(60, lib(held.to_string())).expect("links");
    let a = sym(&g.graph, "p::m1::E::a", SymbolKind::Variant);
    assert!(g
        .graph
        .proven
        .iter()
        .any(|l| l.to == a && l.kind == LinkKind::RefersTo));
    // Two names that no scope binds, one looked up inside the other.
    let unbound = "pub mod m0 { pub use y::*; pub use crate::c; pub use crate::m2::*; } \
                   fn g() { crate::c(); } \
                   pub mod m2 { pub fn c() {} pub use crate::b::x::*; } use m0::*;\n";
    let g = link_within(60, lib(unbound.to_string())).expect("links");
    assert!(called(&g, "p::m2::c"));
    // A glob of a crate nothing names, beside two local globs in one body:
    // the names may come from it, so none of them is linked.
    let outside = "pub enum A { Aa } pub enum B { Bb } \
                   pub fn f() { use other::Op::*; use A::*; use B::*; let _ = (Aa, Bb); }\n";
    let g = link_within(60, lib(outside.to_string())).expect("links");
    assert_eq!(unresolved(&g, "Aa"), [Reason::NoSuchName]);
    assert_eq!(unresolved(&g, "Bb"), [Reason::NoSuchName]);
}

#[test]
fn an_answer_met_again_inside_a_cycle_still_says_what_was_held_back() {
    // Found by a generator: rustc takes it, and `r4` is `f3_0`.
    let text = "\
pub mod m4 { pub use super::m0::*; pub use super::m3::*; pub use super::m1::*; pub use super::m2::*; }
pub mod m0 { pub use super::m1::V3 as r0; pub use super::m4::f3_0; pub use super::m2::f3_0 as r1; pub use super::m2::*; }
pub mod m1 { pub use super::m2::V3 as r2; pub use super::m3::*; pub use super::m0::*; pub use super::m4::*; }
pub mod m2 { pub use super::m3::*; pub use super::m4::W3; }
pub use m3::*;
pub mod m3 { pub fn f3_0() {} pub fn f3_1() {} pub enum E3 { V3, W3 } pub use self::E3::*; pub use super::m1::*; pub use super::m3::W3 as r3; pub use super::m2::r1 as r4; }
pub fn g() { crate::m3::r1; m1::r1; crate::m0::r4; m1::r1; f3_1; m4::f3_0; r3; }
";
    let g = link_within(60, lib(text.to_string())).expect("links");
    assert_eq!(unresolved(&g, "crate::m0::r4"), []);
}

#[test]
fn modules_that_differ_in_where_their_own_modules_are_stay_two() {
    // `s` twice, one with `#[path]`: its `mod t;` is another file in each.
    let files = package(&[
        (
            "src/lib.rs",
            "#[cfg(a)] mod s;\n#[cfg(b)] #[path = \"s.rs\"] mod s;\n".to_string(),
        ),
        ("src/s.rs", "mod t;\n".to_string()),
        ("src/s/t.rs", "pub fn x() {}\n".to_string()),
        ("src/t.rs", "pub fn y() {}\n".to_string()),
    ]);
    let e = link_within(60, files).expect_err("refused");
    assert!(e.contains("two placements"), "{e}");
}

#[test]
fn macro_items_written_from_the_root_are_counted_one_by_one() {
    let src = "::foo::m! { a }\n".repeat(MAX_CHAIN);
    crate::common::parsed(&src);
}

#[test]
fn a_bar_between_two_operands_opens_no_closure() {
    // Were it taken for one, no comma after it would end an item.
    let rest = "1, ".repeat(MAX_CHAIN);
    for first in [
        "x | y", "1 | y", "f() | y", "a[0] | y", "x || y", "f() || y",
    ] {
        crate::common::parsed(&format!("fn f() {{ let _ = [{first}, {rest}]; }}\n"));
    }
}

#[test]
fn a_closure_is_seen_after_every_word_an_expression_follows() {
    for before in [
        "break", "break 'a", "yield", "return", "static", "async", "in", "match", "if", "while",
        "{}", "#[a]",
    ] {
        let body = format!("{before} |a,| ").repeat(MAX_CHAIN);
        let (_, reason) = refused(format!("fn f() {{\n{body}0;\n}}\n").as_bytes());
        assert!(reason.contains("past the bound"), "{before}: {reason}");
    }
}

#[test]
fn a_leading_bar_of_a_pattern_does_not_hold_the_next_arms_open() {
    let arms = "B => 0, ".repeat(MAX_CHAIN);
    crate::common::parsed(&format!(
        "fn f(x: E) {{ match x {{ | A => 0, {arms} }}; }}\n"
    ));
    // Nor what follows the arrow: closures there are still seen as closures.
    let closures = "|a,| ".repeat(MAX_CHAIN);
    let src = format!("fn f(x: E) {{ match x {{ | A => {closures}0, }}; }}\n");
    let (_, reason) = refused(src.as_bytes());
    assert!(reason.contains("past the bound"), "{reason}");
}

#[test]
fn a_glob_of_the_root_reaches_a_macro_it_exports() {
    let text = "mod d { #[macro_export] macro_rules! m { () => {} } }\n\
                mod e { use crate::*; pub use self::m as n; }\n";
    let g = link_within(60, lib(text.to_string())).expect("links");
    let m = sym(&g.graph, "p::d::m", SymbolKind::MacroDef);
    assert!(g
        .graph
        .proven
        .iter()
        .any(|l| l.to == m && l.kind == LinkKind::Imports));
}

#[cfg(feature = "c-family")]
#[test]
fn many_headers_of_one_name_included_many_times_are_refused_by_the_budget() {
    let mut files: Vec<(String, String)> = (0..2000)
        .map(|i| (format!("d{i}/h.h"), "int x;\n".to_string()))
        .collect();
    files.push(("m.c".to_string(), "#include \"h.h\"\n".repeat(20_000)));
    let refs: Vec<(&str, String)> = files.iter().map(|(p, t)| (p.as_str(), t.clone())).collect();
    let e = link_within(120, package(&refs)).expect_err("refused");
    assert!(e.contains("budget is spent"), "{e}");
}
