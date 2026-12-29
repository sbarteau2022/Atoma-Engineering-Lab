//! Faults of the crate audit: text that made this crate abort, run for
//! minutes or give a wrong link. Each test failed on the code before its
//! fix (CD-1 to CD-10 of the crate's SITREP).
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
    // Each file declares the next one twice: 2^17 ways to reach the last.
    let n = 18;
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
    assert!(e.contains("placed"), "{e}");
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
    use om_code::bounds::MAX_C_DECLARATORS;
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
    let at = read(list("f", MAX_C_DECLARATORS, "(void)"));
    assert!(!floored(&at));
    assert_eq!(at.symbols.len(), MAX_C_DECLARATORS);
    for tail in ["(void)", ""] {
        let past = if tail.is_empty() {
            format!("typedef {}", list("t", 60_000, tail))
        } else {
            list("f", 8000, tail)
        };
        assert!(floored(&read(past)));
    }
    // Variables make no symbol and are read however many there are.
    let variables = read(list("v", 60_000, ""));
    assert!(!floored(&variables) && variables.symbols.is_empty());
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
