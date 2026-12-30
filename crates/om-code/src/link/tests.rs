//! What the link step charges against its budget, its bounds on depth and on
//! re-exports, and its refusals.
//!
//! Provenance: written in this repository (planted faults, 2026-12-30).

use super::*;
use std::collections::BTreeSet;

fn linked(files: &[(&str, &str)]) -> Result<(Linked, usize), LinkError> {
    let paths: BTreeSet<String> = files.iter().map(|(p, _)| p.to_string()).collect();
    let manifests: BTreeMap<String, String> = files
        .iter()
        .filter(|(p, _)| p.ends_with("Cargo.toml"))
        .map(|(p, t)| (p.to_string(), t.to_string()))
        .collect();
    let ws = crate::manifest::read_workspace(&manifests, &paths).expect("manifests");
    let units = files
        .iter()
        .filter(|(p, _)| !p.ends_with("Cargo.toml"))
        .map(|(p, t)| {
            let key = crate::render::sha256(t.as_bytes());
            let facts = crate::unit(p, key, t.as_bytes()).expect("facts");
            LinkUnit {
                path: p.to_string(),
                facts_digest: crate::facts_digest(&facts).expect("facts encode"),
                facts,
                line_starts: line_starts(t.as_bytes()),
            }
        })
        .collect();
    link_counted(&ws, units, 0)
}

const WS: &str = "[workspace]\nmembers = [\"a\"]\n";
const A: &str = "[package]\nname = \"a\"\nversion = \"0.1.0\"\n\n[dependencies]\nserde = \"1\"\n";

/// Every kind of charge, in one small workspace: a file placed twice, a
/// qualified name longer than 256 bytes, lookups by import and by glob, two
/// impls of one type, and candidates made, copied and matched on.
#[test]
fn what_the_link_step_charges_is_this_much() {
    let long = "m".repeat(250);
    let lib = format!(
        "#[path = \"x/shared.rs\"]\nmod one;\n#[path = \"y/../x/shared.rs\"]\nmod two;\n\
         mod {long} {{ pub fn far_down() {{}} }}\n\
         pub use one::*;\npub use two::*;\nuse one::Pick as Again;\nuse one::Two as Twin;\n\
         pub struct S;\nimpl S {{ fn a() {{}} }}\nimpl S {{ fn b() {{}} }}\n\
         pub fn go(p: Pick) {{ S::b(); E(); Again::L; match p {{ Pick::L => 1, _ => 2 }}; match p {{ Twin::V => 1, _ => 2 }}; a_macro!(); }}\n"
    );
    let shared = "pub enum Pick { L }\n#[cfg(unix)]\npub enum Two { V }\n#[cfg(windows)]\npub enum Two { V }\n#[no_mangle]\npub extern \"C\" fn named() {}\n\
                  pub fn E() { match 1 { 1 => 2, _ => 3 }; other!(); crate::go(); }\n";
    let files = [
        ("Cargo.toml", WS),
        ("a/Cargo.toml", A),
        ("a/src/lib.rs", lib.as_str()),
        ("a/src/x/shared.rs", shared),
    ];
    let (_, spent) = linked(&files).expect("links");
    assert_eq!(spent, 8859);
}

/// The same for what only the C family makes: an include two files could
/// be, and a name two files declare, asked for by a placed Rust file and by
/// one that nothing places.
#[cfg(feature = "c-family")]
#[test]
fn what_the_c_family_adds_to_the_charge_is_this_much() {
    let lib = "extern \"C\" { fn named(); }\n";
    let files = [
        ("Cargo.toml", WS),
        ("a/Cargo.toml", A),
        ("a/src/lib.rs", lib),
        ("a/src/unplaced.rs", lib),
        ("a/src/main.c", "#include <h.h>\n"),
        ("x/h.h", "void named(void);\n"),
        ("y/h.h", "void named(void);\n"),
    ];
    let (linked, spent) = linked(&files).expect("links");
    assert_eq!(linked.abi_outside.len(), 1);
    assert_eq!(spent, 649);
}

/// What the claimed links of `lib.rs` say, as line and reason.
fn said(lib: &str) -> Vec<(u32, String)> {
    let files = [
        ("Cargo.toml", WS),
        ("a/Cargo.toml", A),
        ("a/src/lib.rs", lib),
    ];
    let graph = linked(&files).expect("links").0.graph;
    let mut out: Vec<_> = graph
        .claimed
        .iter()
        .map(|l| (l.site.line, format!("{:?}", l.standing)))
        .collect();
    out.sort();
    out
}

const DEEP: &str = "Unresolved { reason: ReexportDepth }";
const MISSING: &str = "Unresolved { reason: NoSuchMember }";

/// `c0` is `c1` is ... is `cN`, which nothing names.
fn chain(n: usize) -> String {
    (0..n)
        .map(|i| format!("use self::c{} as c{i};\n", i + 1))
        .collect()
}

/// 128 levels of lookup, two for each link of a chain of imports: from a
/// `use`, 64 links are followed to their end; from a path, which looks in a
/// scope first, 63.
#[test]
fn a_chain_of_imports_is_followed_to_its_depth_and_no_further() {
    let from_use = |n| said(&chain(n))[0].1.clone();
    assert_eq!((from_use(64), from_use(65)), (MISSING.into(), DEEP.into()));
    let from_path = |n| {
        said(&format!("pub fn f() {{ c0(); }}\n{}", chain(n)))[0]
            .1
            .clone()
    };
    assert_eq!(
        (from_path(63), from_path(64)),
        (MISSING.into(), DEEP.into())
    );
}

/// The 65th import of a chain is not looked into, whatever it names.
#[test]
fn a_chain_ends_at_its_depth_even_where_it_leads_outside() {
    let lib = |n: usize| format!("{}use ::std::x as c{n};\n", chain(n));
    assert_eq!(said(&lib(63))[0].1, "External");
    assert_eq!(said(&lib(64))[0].1, DEEP);
}

/// A remembered answer is used again only where it still fits, and what it
/// saves is what the charge shows.
#[test]
fn what_a_chain_asked_for_again_is_charged() {
    let lib = format!(
        "pub fn f() {{ c0(); c30(); }}\n{}use self::c10 as d0;\nuse self::d0 as d1;\n",
        chain(50)
    );
    let files = [
        ("Cargo.toml", WS),
        ("a/Cargo.toml", A),
        ("a/src/lib.rs", lib.as_str()),
    ];
    assert_eq!(linked(&files).expect("links").1, 2201);
}

/// A qualified name may be as long as the graph allows and no longer. Only C++
/// namespaces can spell one that long: a Rust name is at most 256 bytes.
#[cfg(feature = "c-family")]
#[test]
fn a_qualified_name_may_be_65536_bytes_and_no_more() {
    let of = |last: usize| {
        let mut c = String::new();
        for _ in 0..15 {
            c += &format!("namespace {} {{ ", "m".repeat(4095));
        }
        c += &format!("void {}() {{}} ", "f".repeat(last));
        c += &"}".repeat(15);
        let files = [
            ("Cargo.toml", WS),
            ("a/Cargo.toml", A),
            ("x/n.cpp", c.as_str()),
        ];
        let longest = |l: Linked| l.graph.symbols.iter().map(|s| s.qpath.len()).max();
        linked(&files).map(|(l, _)| longest(l)).map_err(|e| e.what)
    };
    let short = of(1).expect("links").expect("symbols");
    let most = MAX_QPATH_BYTES - short + 1;
    assert_eq!(of(most), Ok(Some(65536)));
    let said = "a qualified name is too long (65537 bytes, limit 65536)";
    assert_eq!(of(most + 1), Err(said.to_string()));
}

/// What was found further down the chain and remembered counts as deep as it
/// went: the answer is the same whatever was asked before.
#[test]
fn a_remembered_answer_counts_the_depth_it_took() {
    for first in [&["c40"][..], &["c40", "c20"]] {
        let calls: String = first.iter().map(|c| format!(" {c}();")).collect();
        let lib = format!("pub fn f() {{{calls} c0(); }}\n{}", chain(70));
        let got = said(&lib);
        let f: Vec<_> = got.iter().filter(|x| x.0 == 1).map(|x| &x.1).collect();
        // One claim for each name called, those of the near ones first.
        assert!(f.contains(&&DEEP.to_string()), "{first:?}: {f:?}");
        assert_eq!(f.iter().filter(|x| **x == MISSING).count(), first.len());
    }
}

/// A path through re-exports is proven through 64 `use`s and not through 65.
#[test]
fn a_path_is_proven_through_64_re_exports_and_no_more() {
    // In each of m0..m8, `a1` is the next module through eight `use`s.
    let mut lib = String::new();
    for m in 0..9 {
        lib += &format!("pub mod m{m} {{\n    pub fn f() {{}}\n");
        lib += &format!("    pub use crate::m{} as a8;\n", m + 1);
        for i in 1..8 {
            lib += &format!("    pub use self::a{} as a{i};\n", i + 1);
        }
        lib += "    pub use crate::leaf as b1;\n}\n";
    }
    lib += "pub mod m9 { pub fn f() {} }\npub mod leaf { pub fn f() {} }\n";
    let eight = "crate::m0::a1::a1::a1::a1::a1::a1::a1::a1";
    let at = lib.lines().count() as u32 + 1;
    lib += &format!("pub fn g() {{ {eight}::f(); }}\npub fn h() {{ {eight}::b1::f(); }}\n");
    let got = said(&lib);
    assert_eq!(got, [(at + 1, DEEP.to_string())]);
}

#[test]
fn a_detail_is_cut_to_4096_bytes_at_a_character() {
    let cut = |s: String| clamp_detail(s).len();
    assert_eq!(cut("a".repeat(4096)), 4096);
    assert_eq!(cut("a".repeat(4097)), 4096);
    assert_eq!(cut("a".repeat(4095) + "\u{e9}"), 4095);
    assert_eq!(cut("a".repeat(4094) + "\u{e9}"), 4096);
}

#[test]
fn a_refusal_names_its_line_when_it_has_one() {
    let of = |line| {
        let e = LinkError {
            file: "a/b.rs".into(),
            line,
            what: "no".into(),
        };
        e.to_string()
    };
    assert_eq!(of(0), "om-code link: a/b.rs: no");
    assert_eq!(of(7), "om-code link: a/b.rs:7: no");
}

/// A crate's root is at depth 0, and a module file 64 below it is the last.
#[test]
fn modules_nest_64_files_deep_and_no_deeper() {
    let of = |n: usize| {
        let file = |i: usize| match i {
            0 => "a/src/lib.rs".to_string(),
            i => format!("a/src/f{i}.rs"),
        };
        let texts: Vec<(String, String)> = (0..=n)
            .map(|i| {
                let text = match i < n {
                    true => format!("#[path = \"f{}.rs\"]\nmod m;\n", i + 1),
                    false => String::new(),
                };
                (file(i), text)
            })
            .collect();
        let mut files = vec![("Cargo.toml", WS), ("a/Cargo.toml", A)];
        files.extend(texts.iter().map(|(p, t)| (p.as_str(), t.as_str())));
        files.sort();
        linked(&files).map(|_| ()).map_err(|e| e.what)
    };
    assert_eq!(of(64), Ok(()));
    assert!(of(65).unwrap_err().contains("deeper than 64"));
}

#[test]
fn a_line_starts_after_each_line_break() {
    assert_eq!(super::line_starts(b"a\nbb\n\nc"), [0, 2, 5, 6]);
    assert_eq!(super::line_starts(b""), [0]);
}
