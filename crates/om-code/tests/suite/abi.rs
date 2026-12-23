//! ABI names and the links over them (R22 card section 22, packet CODE-3).
//!
//! The first half needs no feature: which Rust items a linker joins by
//! name alone, and the typed refusal of a C-family file in a build without
//! the `c-family` feature. The second half (feature on) links small mixed
//! workspaces written here and checks each standing of an ABI name and of
//! an `#include` against what the source text of the test says.
//!
//! What a proven `abi` link proves is stated once, in the module
//! documentation of `om_harness::ir::code_link` and of `om_code::link` (step 9):
//! the name is the same byte for byte, every C-family function of that
//! name a parser read has one signature digest, at most one of them has a
//! body, and no C-family file that was not parsed could hold another. It
//! does not prove the Rust signature agrees with the C one; nothing in
//! this crate compares the two languages.
//!
//! Provenance: written in this repository, packet CODE-3, 2026-12-19.

#[cfg(not(feature = "c-family"))]
use crate::common::facts_of;
use om_harness::ir::code_graph::AbiRole;

/// `(name, role)` of every ABI item of a Rust source, in the unit's order.
fn rust_abi(src: &str) -> Vec<(String, AbiRole)> {
    let f = crate::common::parsed(src);
    f.abi
        .iter()
        .map(|a| (String::from_utf8(a.name.clone()).expect("UTF-8"), a.role))
        .collect()
}

#[test]
fn imports_of_a_c_extern_block_are_listed_by_the_name_a_linker_sees() {
    let got = rust_abi(
        "extern \"C\" {\n    fn plain(x: i32) -> i32;\n    #[link_name = \"real_name\"]\n    fn renamed();\n    static COUNTER: i32;\n}\n\
extern {\n    fn bare();\n}\n\
unsafe extern \"C-unwind\" {\n    fn unwinding();\n}\n",
    );
    assert_eq!(
        got,
        vec![
            ("plain".to_string(), AbiRole::RustImport),
            ("real_name".to_string(), AbiRole::RustImport),
            ("bare".to_string(), AbiRole::RustImport),
            ("unwinding".to_string(), AbiRole::RustImport),
        ],
        "a static of an extern block is not a function and is not listed"
    );
}

#[test]
fn another_abi_is_not_the_c_one() {
    let got = rust_abi(
        "extern \"system\" {\n    fn sys();\n}\nextern \"Rust\" {\n    fn rusty();\n}\n\
#[no_mangle]\npub extern \"system\" fn out_sys() {}\n#[no_mangle]\npub fn rust_abi_export() {}\n",
    );
    assert_eq!(got, vec![]);
}

#[test]
fn exports_need_the_c_abi_and_an_unmangled_name() {
    let got = rust_abi(
        "#[no_mangle]\npub extern \"C\" fn plain() {}\n\
#[unsafe(no_mangle)]\npub extern \"C\" fn wrapped() {}\n\
#[export_name = \"given\"]\npub extern \"C\" fn local_name() {}\n\
pub extern \"C\" fn mangled() {}\n\
#[no_mangle]\npub extern \"C\" fn r#match() {}\n\
pub struct S;\nimpl S {\n    #[no_mangle]\n    pub extern \"C\" fn method() {}\n}\n",
    );
    assert_eq!(
        got,
        vec![
            ("plain".to_string(), AbiRole::RustExport),
            ("wrapped".to_string(), AbiRole::RustExport),
            ("given".to_string(), AbiRole::RustExport),
            ("match".to_string(), AbiRole::RustExport),
            ("method".to_string(), AbiRole::RustExport),
        ],
        "`mangled` has a mangled symbol name and is not listed"
    );
}

#[test]
fn a_name_only_a_configuration_decides_is_unreadable_not_guessed() {
    let got = rust_abi(
        "extern \"C\" {\n    #[cfg_attr(unix, link_name = \"unix_name\")]\n    fn either();\n    #[link_name = concat!(\"a\", \"b\")]\n    fn computed();\n}\n\
#[cfg_attr(unix, export_name = \"e\")]\npub extern \"C\" fn exported() {}\n\
#[cfg_attr(unix, no_mangle)]\npub extern \"C\" fn maybe() {}\n",
    );
    assert_eq!(
        got,
        vec![
            ("either".to_string(), AbiRole::RustUnreadable),
            ("computed".to_string(), AbiRole::RustUnreadable),
            ("exported".to_string(), AbiRole::RustUnreadable),
            ("maybe".to_string(), AbiRole::RustExport),
        ]
    );
}

#[test]
fn every_abi_item_points_at_a_function_symbol_of_its_unit() {
    let src = "extern \"C\" {\n    fn a();\n}\n#[no_mangle]\npub extern \"C\" fn b() {}\n";
    let f = crate::common::parsed(src);
    assert_eq!(f.abi.len(), 2);
    for a in &f.abi {
        let s = &f.symbols[a.symbol as usize];
        let want = match a.role {
            AbiRole::RustImport => om_harness::ir::code_graph::SymbolKind::ExternFn,
            _ => om_harness::ir::code_graph::SymbolKind::Function,
        };
        assert_eq!(s.kind, want);
        let text = crate::common::slice(src, s.span);
        let name = std::str::from_utf8(&a.name).expect("UTF-8");
        assert!(text.contains(&format!("fn {name}(")), "{text}");
    }
    let bytes = f.encode().expect("encodes");
    assert_eq!(
        om_harness::ir::code_graph::UnitFacts::decode(&bytes).expect("decodes"),
        f
    );
}

#[test]
fn the_file_classes_are_decided_by_the_extension_alone() {
    use om_code::{classify, FileClass};
    for p in ["a.c", "x/a.h", "a.cc", "a.cpp", "a.hpp", "a.cxx", "a.hh"] {
        assert_eq!(classify(p), Some(FileClass::CFamily), "{p}");
    }
    for p in ["a.mm", "shaders/k.metal"] {
        assert_eq!(classify(p), Some(FileClass::CFamilyUncovered), "{p}");
    }
    assert_eq!(classify("a.rs"), Some(FileClass::Rust));
    for p in ["a.H", "a.C", "a.m", "a.py", "Makefile", "a.c.txt", "c"] {
        assert_eq!(classify(p), None, "{p}");
    }
}

#[test]
fn a_file_that_is_no_code_file_is_refused_by_kind() {
    let key = om_harness::agent::workspace::file_key(b"a.txt", b"test", b"x");
    let e = om_code::unit("a.txt", key, b"x").expect_err("not a code file");
    assert_eq!(e.kind, om_code::CodeErrorKind::NotACodeFile);
    assert_eq!(e.path, "a.txt");
}

#[cfg(not(feature = "c-family"))]
#[test]
fn without_the_feature_a_c_family_file_is_refused_naming_the_feature() {
    assert!(!om_code::c_family_enabled());
    for p in ["a.c", "a.h", "a.cpp", "a.mm", "a.metal"] {
        let key = om_harness::agent::workspace::file_key(p.as_bytes(), b"test", b"int x;");
        let e = om_code::unit(p, key, b"int x;").expect_err("the feature is off");
        assert_eq!(e.kind, om_code::CodeErrorKind::CFamilyFeatureOff, "{p}");
        assert_eq!(e.path, p);
        assert!(
            e.to_string().contains(om_code::C_FAMILY_FEATURE),
            "the refusal names the feature: {e}"
        );
        assert!(!crate::common::is_read(p));
    }
    // The Rust side still lists its ABI names in such a build.
    let f = facts_of("t.rs", b"extern \"C\" { fn a(); }");
    assert_eq!(f.abi.len(), 1);
}

/// A build that cannot read the C-family files of the manifest says so
/// in the reason of every ABI name: nobody looked for a declaration.
#[cfg(not(feature = "c-family"))]
#[test]
fn without_the_feature_an_abi_name_reads_c_family_not_read() {
    use om_harness::ir::code_link::{LinkKind, Reason, Standing};
    let l = crate::common::link_files(&[
        ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
        ("a/Cargo.toml", "[package]\nname = \"a\"\n"),
        ("a/src/lib.rs", "extern \"C\" {\n    fn one();\n}\n"),
        ("native/api.h", "void one(void);\n"),
    ])
    .expect("links");
    let abi: Vec<_> = l
        .graph
        .claimed
        .iter()
        .filter(|c| c.kind == LinkKind::Abi)
        .collect();
    assert_eq!(abi.len(), 1);
    assert_eq!(
        abi[0].standing,
        Standing::Unresolved {
            reason: Reason::AbiCFamilyNotRead
        }
    );
    // With no C-family path in the manifest the same name has no
    // declaration, and that is what is said.
    let l = crate::common::link_files(&[
        ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
        ("a/Cargo.toml", "[package]\nname = \"a\"\n"),
        ("a/src/lib.rs", "extern \"C\" {\n    fn one();\n}\n"),
    ])
    .expect("links");
    let abi: Vec<_> = l
        .graph
        .claimed
        .iter()
        .filter(|c| c.kind == LinkKind::Abi)
        .collect();
    assert_eq!(
        abi[0].standing,
        Standing::Unresolved {
            reason: Reason::AbiNoDeclaration
        }
    );
}

#[cfg(feature = "c-family")]
mod linked {
    use crate::common::{link_files, unit_path};
    use om_code::link::{graph_digest, AbiStanding, AbiWhy, Linked};
    use om_code::seams::{
        enum_seams, find_symbols, refuse_c_family_enum, symbol_seams, Seam, SeamClass,
    };
    use om_harness::ir::code_graph::{AbiRole, Language, SymbolKind};
    use om_harness::ir::code_link::{
        CodeGraph, HoleKind, LinkKind, Reason, Standing, UnitStanding, C_FAMILY_PACKAGE,
    };
    use std::collections::BTreeMap;

    const WS: &str = "[workspace]\nmembers = [\"a\"]\n";
    const A: &str = "[package]\nname = \"a\"\n";

    fn linked(files: &[(&str, &str)]) -> Linked {
        let mut all = vec![("Cargo.toml", WS), ("a/Cargo.toml", A)];
        all.extend_from_slice(files);
        link_files(&all).expect("links")
    }

    fn name_of(g: &CodeGraph, sym: u32) -> String {
        let s = &g.symbols[sym as usize];
        format!(
            "{}::{}",
            String::from_utf8_lossy(&g.crates[s.krate as usize].root),
            String::from_utf8_lossy(&s.qpath)
        )
    }

    /// Every `abi` link of the graph by the Rust item's qualified path:
    /// `proven -> <c symbol>` or the standing of the claim with its
    /// candidates.
    fn abi_links(g: &CodeGraph) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        for l in g.proven.iter().filter(|l| l.kind == LinkKind::Abi) {
            let from = String::from_utf8_lossy(&g.symbols[l.from as usize].qpath).into_owned();
            let old = out.insert(from, format!("proven -> {}", name_of(g, l.to)));
            assert!(old.is_none(), "one abi link per Rust item");
        }
        for l in g.claimed.iter().filter(|l| l.kind == LinkKind::Abi) {
            let from = String::from_utf8_lossy(&g.symbols[l.from as usize].qpath).into_owned();
            let text = match &l.standing {
                Standing::Ambiguous { candidates } => format!(
                    "ambiguous {:?}",
                    candidates
                        .iter()
                        .map(|c| name_of(g, *c))
                        .collect::<Vec<_>>()
                ),
                Standing::Unproven { candidates } => format!(
                    "unproven {:?}",
                    candidates
                        .iter()
                        .map(|c| name_of(g, *c))
                        .collect::<Vec<_>>()
                ),
                Standing::Unresolved { reason } => format!("unresolved {}", reason.name()),
                other => panic!("an abi claim stands as {other:?}"),
            };
            let old = out.insert(from, text);
            assert!(old.is_none(), "one abi link per Rust item");
        }
        out
    }

    const LIB: &str = "extern \"C\" {\n    fn one_decl(x: i32) -> i32;\n    fn two_decls();\n    fn nowhere();\n    fn rival();\n    fn only_floored();\n    #[cfg_attr(unix, link_name = \"u\")]\n    fn unreadable();\n}\n\
#[no_mangle]\npub extern \"C\" fn rust_export() {}\n";

    fn mixed() -> Vec<(&'static str, &'static str)> {
        vec![
            ("a/src/lib.rs", LIB),
            // One declaration of one_decl; the declaration of rust_export
            // a C caller reads; one of two declarations of two_decls; the
            // one parsed declaration of rival.
            (
                "native/api.h",
                "int one_decl(int x);\nvoid rust_export(void);\nvoid two_decls(void);\nvoid rival(void);\n",
            ),
            // The definition of two_decls: the same signature, one body.
            ("native/impl.c", "void two_decls(void) {}\n"),
            // A file the grammar reads with an error: it writes `rival` and
            // `only_floored`, and nobody can say what it declares.
            (
                "native/broken.h",
                "void rival(void);\nvoid only_floored(void);\nint )( broken;\n",
            ),
        ]
    }

    #[test]
    fn each_standing_of_an_abi_name_is_the_one_the_sources_give() {
        let l = linked(&mixed());
        let g = &l.graph;
        let got = abi_links(g);
        let want: BTreeMap<String, String> = [
            (
                "one_decl",
                "proven -> c-family#file=native/api.h::one_decl".to_string(),
            ),
            (
                "rust_export",
                "proven -> c-family#file=native/api.h::rust_export".to_string(),
            ),
            (
                "two_decls",
                "proven -> c-family#file=native/impl.c::two_decls".to_string(),
            ),
            (
                "rival",
                "unproven [\"c-family#file=native/api.h::rival\"]".to_string(),
            ),
            ("only_floored", "unresolved abi_only_in_floored".to_string()),
            ("nowhere", "unresolved abi_no_declaration".to_string()),
            ("unreadable", "unresolved abi_name_unreadable".to_string()),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        assert_eq!(got, want);
        assert!(l.abi_outside.is_empty());
    }

    #[test]
    fn a_proven_abi_link_goes_from_a_rust_function_to_a_c_family_declaration() {
        let l = linked(&mixed());
        let g = &l.graph;
        let proven: Vec<_> = g
            .proven
            .iter()
            .filter(|l| l.kind == LinkKind::Abi)
            .collect();
        assert_eq!(proven.len(), 3);
        for p in proven {
            let from = &g.symbols[p.from as usize];
            let to = &g.symbols[p.to as usize];
            assert_eq!(g.units[from.unit as usize].language, Language::Rust);
            assert_eq!(g.units[to.unit as usize].language, Language::CFamily);
            // An import and a C prototype are both declarations without
            // a body; the export is a definition.
            let export = from.qpath == b"rust_export";
            assert_eq!(
                from.kind,
                if export {
                    SymbolKind::Function
                } else {
                    SymbolKind::ExternFn
                }
            );
            assert_eq!(p.site.unit, from.unit, "the site is the Rust item");
            assert_eq!(p.site.span, from.span);
            assert!(!p.catch_all);
            if from.qpath == b"two_decls" {
                // Prototype and definition: the link goes to the body and
                // the prototype is its one hop.
                assert_eq!(to.kind, SymbolKind::Function);
                assert_eq!(unit_path(g, to.unit), "native/impl.c");
                assert_eq!(p.via.len(), 1);
                assert_eq!(unit_path(g, p.via[0].unit), "native/api.h");
                let proto = find_symbols(
                    g,
                    "c-family#file=native/api.h::two_decls",
                    Some(SymbolKind::ExternFn),
                );
                assert_eq!(proto.len(), 1);
                assert_eq!(p.via[0].span, g.symbols[proto[0] as usize].span);
            } else {
                assert_eq!(to.kind, SymbolKind::ExternFn);
                assert!(p.via.is_empty());
            }
            assert_eq!(
                g.crates[to.krate as usize].package,
                C_FAMILY_PACKAGE.to_vec()
            );
        }
    }

    #[test]
    fn a_floored_file_is_a_unit_with_a_hole_and_only_itself_as_a_symbol() {
        let l = linked(&mixed());
        let g = &l.graph;
        let u = g
            .units
            .iter()
            .position(|u| u.path == b"native/broken.h")
            .expect("the unit is in the graph");
        assert_eq!(g.units[u].standing, UnitStanding::Floored);
        assert_eq!(g.units[u].language, Language::CFamily);
        let own: Vec<_> = g.symbols.iter().filter(|s| s.unit as usize == u).collect();
        assert_eq!(own.len(), 1, "only the file itself, as a link target");
        assert_eq!(own[0].kind, SymbolKind::Module);
        assert!(own[0].qpath.is_empty());
        let holes: Vec<_> = g.holes.iter().filter(|h| h.unit as usize == u).collect();
        assert_eq!(holes.len(), 1);
        assert_eq!(holes[0].kind, HoleKind::FlooredFile);
        let names: Vec<&[u8]> = holes[0].names.iter().map(Vec::as_slice).collect();
        assert!(names.contains(&&b"rival"[..]) && names.contains(&&b"only_floored"[..]));
        assert!(
            String::from_utf8_lossy(&holes[0].detail).contains("ERROR or MISSING"),
            "{}",
            String::from_utf8_lossy(&holes[0].detail)
        );
    }

    #[test]
    fn c_linkage_and_unmarked_declarations_count_alike_and_statics_do_not() {
        let l = linked(&[
            (
                "a/src/lib.rs",
                "extern \"C\" {\n    fn marked();\n    fn hidden();\n    fn in_ns();\n    fn member();\n}\n",
            ),
            (
                "native/k.cpp",
                "extern \"C\" { void marked(void); }\nstatic void hidden(void) {}\nnamespace n { void in_ns(); }\nstruct K { void member(); };\n",
            ),
        ]);
        let got = abi_links(&l.graph);
        assert_eq!(
            got.get("marked").map(String::as_str),
            Some("proven -> c-family#file=native/k.cpp::marked")
        );
        assert_eq!(
            got.get("hidden").map(String::as_str),
            Some("unresolved abi_no_declaration"),
            "a `static` function has internal linkage: no linker joins it"
        );
        assert_eq!(
            got.get("in_ns").map(String::as_str),
            Some("unresolved abi_no_declaration"),
            "a C++ function in a namespace has a mangled name"
        );
        assert_eq!(
            got.get("member").map(String::as_str),
            Some("unresolved abi_no_declaration"),
            "a member function has a mangled name"
        );
    }

    #[test]
    fn a_define_or_a_struct_of_the_name_is_no_abi_declaration() {
        let l = linked(&[
            (
                "a/src/lib.rs",
                "extern \"C\" {\n    fn thing();\n    fn made_by_macro();\n}\n",
            ),
            (
                "native/k.h",
                "struct thing { int x; };\n#define made_by_macro() 0\n",
            ),
        ]);
        let got = abi_links(&l.graph);
        assert_eq!(
            got.get("thing").map(String::as_str),
            Some("unresolved abi_no_declaration")
        );
        assert_eq!(
            got.get("made_by_macro").map(String::as_str),
            Some("unresolved abi_no_declaration"),
            "the preprocessor is not run: a macro of the name declares no function"
        );
    }

    #[test]
    fn abi_names_of_rust_files_outside_the_members_are_listed_with_a_standing() {
        let l = linked(&[
            ("a/src/lib.rs", "pub fn f() {}\n"),
            // In the member, reached by no module declaration.
            ("a/src/orphan.rs", "extern \"C\" { fn one_decl(); }\n"),
            // In no member.
            (
                "tools/t.rs",
                "extern \"C\" {\n    fn one_decl();\n    fn nowhere();\n}\n",
            ),
            ("native/api.h", "void one_decl(void);\n"),
        ]);
        assert!(abi_links(&l.graph).is_empty(), "no symbol, no link");
        let got: Vec<(String, u32, String, AbiRole, bool, String)> = l
            .abi_outside
            .iter()
            .map(|o| {
                (
                    o.path.clone(),
                    o.line,
                    String::from_utf8_lossy(&o.name).into_owned(),
                    o.role,
                    o.unplaced,
                    o.standing.text(),
                )
            })
            .collect();
        assert_eq!(
            got,
            vec![
                (
                    "a/src/orphan.rs".to_string(),
                    1,
                    "one_decl".to_string(),
                    AbiRole::RustImport,
                    true,
                    "proven".to_string()
                ),
                (
                    "tools/t.rs".to_string(),
                    2,
                    "one_decl".to_string(),
                    AbiRole::RustImport,
                    false,
                    "proven".to_string()
                ),
                (
                    "tools/t.rs".to_string(),
                    3,
                    "nowhere".to_string(),
                    AbiRole::RustImport,
                    false,
                    "unresolved:abi_no_declaration".to_string()
                ),
            ]
        );
        assert_eq!(
            AbiStanding::Unresolved(Reason::AbiOnlyInFloored).text(),
            "unresolved:abi_only_in_floored"
        );
        assert_eq!(
            AbiStanding::Ambiguous(3, AbiWhy::ConflictingDeclarations).text(),
            "ambiguous:3 (conflicting declarations)"
        );
        assert_eq!(
            AbiStanding::Ambiguous(2, AbiWhy::SeveralDefinitions).text(),
            "ambiguous:2 (several definitions)"
        );
        assert_eq!(
            AbiStanding::Unresolved(Reason::AbiCFamilyNotRead).text(),
            "unresolved:abi_c_family_not_read"
        );
        assert_eq!(AbiStanding::Unproven.text(), "unproven");
    }

    /// Every `includes` claim as `(includer, line, written, standing)`.
    fn includes(g: &CodeGraph) -> Vec<(String, u32, String, String)> {
        assert!(
            g.proven.iter().all(|l| l.kind != LinkKind::Includes),
            "an include is never proven"
        );
        let mut out: Vec<_> = g
            .claimed
            .iter()
            .filter(|l| l.kind == LinkKind::Includes)
            .map(|l| {
                let written = l
                    .path
                    .segments
                    .iter()
                    .map(|s| String::from_utf8_lossy(s).into_owned())
                    .collect::<Vec<_>>()
                    .join("/");
                let standing = match &l.standing {
                    Standing::Unproven { candidates } => format!(
                        "unproven {:?}",
                        candidates
                            .iter()
                            .map(|c| unit_path(g, g.symbols[*c as usize].unit))
                            .collect::<Vec<_>>()
                    ),
                    Standing::Ambiguous { candidates } => format!(
                        "ambiguous {:?}",
                        candidates
                            .iter()
                            .map(|c| unit_path(g, g.symbols[*c as usize].unit))
                            .collect::<Vec<_>>()
                    ),
                    Standing::External => "external".to_string(),
                    Standing::Unresolved { reason } => format!("unresolved {}", reason.name()),
                    other => panic!("an include stands as {other:?}"),
                };
                (unit_path(g, l.site.unit), l.site.line, written, standing)
            })
            .collect();
        out.sort();
        out
    }

    #[test]
    fn an_include_is_a_claim_with_every_file_its_text_could_mean() {
        let l = linked(&[
            ("a/src/lib.rs", "pub fn f() {}\n"),
            (
                "native/src/main.c",
                "#include \"util.h\"\n#include \"../inc/api.h\"\n#include \"twice.h\"\n#include <stdio.h>\n#include \"gone.h\"\n#include <inc/api.h>\n#include HEADER\n",
            ),
            ("native/src/util.h", "void u(void);\n"),
            ("native/inc/api.h", "void a(void);\n"),
            // Ends with the bytes `inc/api.h` and is not that path: the
            // written path must match whole components.
            ("native/xinc/api.h", "void x(void);\n"),
            ("native/x/twice.h", "void t1(void);\n"),
            ("native/y/twice.h", "void t2(void);\n"),
        ]);
        let got = includes(&l.graph);
        let m = "native/src/main.c".to_string();
        assert_eq!(
            got,
            vec![
                (
                    m.clone(),
                    1,
                    "util.h".to_string(),
                    "unproven [\"native/src/util.h\"]".to_string()
                ),
                (
                    m.clone(),
                    2,
                    "../inc/api.h".to_string(),
                    "unproven [\"native/inc/api.h\"]".to_string()
                ),
                (
                    m.clone(),
                    3,
                    "twice.h".to_string(),
                    "ambiguous [\"native/x/twice.h\", \"native/y/twice.h\"]".to_string()
                ),
                (m.clone(), 4, "stdio.h".to_string(), "external".to_string()),
                (
                    m.clone(),
                    5,
                    "gone.h".to_string(),
                    "unresolved include_no_file".to_string()
                ),
                (
                    m.clone(),
                    6,
                    "inc/api.h".to_string(),
                    "unproven [\"native/inc/api.h\"]".to_string()
                ),
                (
                    m,
                    7,
                    "HEADER".to_string(),
                    "unresolved include_computed".to_string()
                ),
            ]
        );
    }

    fn classes(g: &CodeGraph, seams: &[Seam]) -> Vec<(SeamClass, String, u32)> {
        seams
            .iter()
            .map(|s| (s.class, unit_path(g, s.unit), s.line))
            .collect()
    }

    fn seam_fixture() -> Linked {
        linked(&[
            (
                "a/src/lib.rs",
                "pub mod ffi;\npub mod user;\n",
            ),
            (
                "a/src/ffi.rs",
                "extern \"C\" {\n    pub fn one_decl(x: i32) -> i32;\n}\n#[no_mangle]\npub extern \"C\" fn rust_export() {}\n",
            ),
            (
                "a/src/user.rs",
                "pub fn call() -> i32 { unsafe { crate::ffi::one_decl(1) } }\n",
            ),
            (
                "native/api.h",
                "int one_decl(int x);\n\nvoid rust_export(void);\nenum color { RED };\n",
            ),
            ("native/user.c", "#include \"api.h\"\nint g(void) { return one_decl(2); }\n"),
            ("native/far.c", "#include \"mid.h\"\n"),
            ("native/mid.h", "#include \"api.h\"\n"),
            ("native/alone.c", "int alone(void) { return 0; }\n"),
        ])
    }

    #[test]
    fn a_changed_c_declaration_marks_the_rust_item_and_the_c_family_floor() {
        let l = seam_fixture();
        let g = &l.graph;
        let c = find_symbols(
            g,
            "c-family#file=native/api.h::one_decl",
            Some(SymbolKind::ExternFn),
        );
        assert_eq!(c.len(), 1);
        let got = classes(g, &symbol_seams(g, &c));
        assert!(
            got.contains(&(SeamClass::Abi, "a/src/ffi.rs".into(), 2)),
            "the Rust import is an ABI seam: {got:?}"
        );
        for p in [
            "native/api.h",
            "native/user.c",
            "native/mid.h",
            "native/far.c",
        ] {
            assert!(
                got.contains(&(SeamClass::File, p.into(), 0)),
                "{p} is on the C-family floor: {got:?}"
            );
        }
        assert!(
            !got.iter().any(|(_, p, _)| p == "native/alone.c"),
            "a file that neither names it nor includes its header is no seam: {got:?}"
        );
        assert!(
            !got.iter().any(|(_, p, _)| p == "a/src/user.rs"),
            "the Rust caller uses the Rust item, whose surface did not move: {got:?}"
        );
    }

    #[test]
    fn a_changed_rust_extern_item_marks_the_c_declaration_and_its_rust_uses() {
        let l = seam_fixture();
        let g = &l.graph;
        let r = find_symbols(g, "a::ffi::one_decl", Some(SymbolKind::ExternFn));
        assert_eq!(r.len(), 1);
        let got = classes(g, &symbol_seams(g, &r));
        assert!(
            got.contains(&(SeamClass::Abi, "native/api.h".into(), 1)),
            "{got:?}"
        );
        assert!(
            got.contains(&(SeamClass::Use, "a/src/user.rs".into(), 1)),
            "{got:?}"
        );
        let e = find_symbols(g, "a::ffi::rust_export", Some(SymbolKind::Function));
        let got = classes(g, &symbol_seams(g, &e));
        assert!(
            got.contains(&(SeamClass::Abi, "native/api.h".into(), 3)),
            "{got:?}"
        );
    }

    #[test]
    fn an_abi_link_that_is_not_proven_gives_file_seams_not_abi_seams() {
        // Two texts for one name: ambiguous, so no ABI seam.
        let c = linked(&[
            ("a/src/lib.rs", "extern \"C\" {\n    fn two_texts();\n}\n"),
            ("native/api.h", "void two_texts(void);\n"),
            ("native/impl.c", "void two_texts(int n) {}\n"),
        ]);
        let two = find_symbols(&c.graph, "a::two_texts", Some(SymbolKind::ExternFn));
        let got = classes(&c.graph, &symbol_seams(&c.graph, &two));
        assert!(!got.iter().any(|(c, _, _)| *c == SeamClass::Abi), "{got:?}");
        for p in ["native/api.h", "native/impl.c"] {
            assert!(got.contains(&(SeamClass::File, p.into(), 0)), "{got:?}");
        }
        let l = linked(&mixed());
        let g = &l.graph;
        let rival = find_symbols(g, "a::rival", Some(SymbolKind::ExternFn));
        let got = classes(g, &symbol_seams(g, &rival));
        for p in ["native/api.h", "native/broken.h"] {
            assert!(
                got.contains(&(SeamClass::File, p.into(), 0)),
                "{p}: {got:?}"
            );
        }
        let only = find_symbols(g, "a::only_floored", Some(SymbolKind::ExternFn));
        let got = classes(g, &symbol_seams(g, &only));
        assert!(
            got.contains(&(SeamClass::File, "native/broken.h".into(), 0)),
            "the floored file writes the name: {got:?}"
        );
    }

    #[test]
    fn an_enum_query_on_a_c_family_enum_is_refused_by_type() {
        let l = seam_fixture();
        let g = &l.graph;
        let e = find_symbols(
            g,
            "c-family#file=native/api.h::color",
            Some(SymbolKind::Enum),
        );
        assert_eq!(e.len(), 1);
        let err = refuse_c_family_enum(g, &e).expect_err("a C enum");
        assert_eq!(err.path, "native/api.h");
        assert_eq!(err.line, 4);
        assert!(err.to_string().contains("switch"));
        // Asked anyway, the answer is the file floor and never a HARD or
        // SOFT site: a `switch` is not a fact.
        let got = classes(g, &enum_seams(g, &e));
        assert!(got.iter().all(|(c, _, _)| *c == SeamClass::File), "{got:?}");
        assert!(got.contains(&(SeamClass::File, "native/user.c".into(), 0)));
    }

    #[test]
    fn the_mixed_graph_is_the_same_bytes_in_any_order_and_round_trips() {
        let files = mixed();
        let a = linked(&files).graph;
        let mut rev = files.clone();
        rev.reverse();
        let b = linked(&rev).graph;
        let ea = a.encode().expect("encodes");
        assert_eq!(
            ea,
            b.encode().expect("encodes"),
            "the order given moves bytes"
        );
        assert_eq!(ea, linked(&files).graph.encode().expect("encodes"));
        assert_eq!(
            graph_digest(&a).expect("digest"),
            graph_digest(&b).expect("digest")
        );
        let back = CodeGraph::decode(&ea).expect("decodes");
        assert_eq!(back, a);
        for cut in 0..ea.len() {
            assert!(CodeGraph::decode(&ea[..cut]).is_err(), "cut at {cut}");
        }
    }

    #[test]
    fn a_changed_c_surface_moves_the_graph_digest_and_a_comment_does_not() {
        let base = linked(&mixed()).graph;
        let mut files = mixed();
        files[1].1 = "int one_decl(long x);\nvoid rust_export(void);\nvoid two_decls(void);\nvoid rival(void);\n";
        let moved = linked(&files).graph;
        assert_ne!(
            graph_digest(&base).expect("digest"),
            graph_digest(&moved).expect("digest")
        );
        // The surface digest lives in the unit facts; the graph holds the
        // digest of those facts, which is what moved.
        let surface = |text: &str, name: &str| {
            let f = crate::common::facts_of("native/api.h", text.as_bytes());
            let i = (0..f.symbols.len())
                .find(|&i| f.in_file_path(i).expect("a path") == name.as_bytes())
                .expect("the declaration is a symbol");
            f.symbols[i].surface
        };
        let (old, new) = (mixed()[1].1, files[1].1);
        assert_ne!(
            surface(old, "one_decl"),
            surface(new, "one_decl"),
            "the signature tokens changed"
        );
        assert_eq!(
            surface(old, "rust_export"),
            surface(new, "rust_export"),
            "another declaration's surface holds"
        );
        let unit = |g: &CodeGraph, p: &str| {
            g.units
                .iter()
                .find(|u| u.path == p.as_bytes())
                .expect("the unit")
                .facts
        };
        assert_ne!(unit(&base, "native/api.h"), unit(&moved, "native/api.h"));
        assert_eq!(unit(&base, "native/impl.c"), unit(&moved, "native/impl.c"));
    }

    const ONE_IMPORT: &str = "extern \"C\" {\n    fn one();\n}\n";

    /// The standing of the one ABI name of `a/src/lib.rs`.
    fn standing_of_one(files: &[(&str, &str)]) -> String {
        let l = linked(files);
        assert_eq!(l.abi_sites.len(), 1, "{:?}", l.abi_sites);
        let text = l.abi_sites[0].standing.text();
        // The printed standing and the graph agree on the class.
        let got = abi_links(&l.graph);
        assert_eq!(got.len(), 1);
        let class = got.values().next().expect("one").split(' ').next();
        assert_eq!(class, Some(l.abi_sites[0].standing.class()));
        text
    }

    #[test]
    fn a_refused_c_family_unit_keeps_a_parsed_declaration_unproven() {
        // A file one byte past the byte bound is refused: nobody knows
        // what it declares, so one parsed declaration proves nothing.
        let big = format!("/*{}*/\n", "x".repeat(om_code::bounds::MAX_C_UNIT_BYTES));
        let l = linked(&[
            ("a/src/lib.rs", ONE_IMPORT),
            ("native/api.h", "void one(void);\n"),
            ("native/big.c", &big),
        ]);
        let g = &l.graph;
        let u = g
            .units
            .iter()
            .find(|u| u.path == b"native/big.c")
            .expect("the unit");
        assert_eq!(u.standing, UnitStanding::Refused);
        assert_eq!(
            abi_links(g).get("one").map(String::as_str),
            Some("unproven [\"c-family#file=native/api.h::one\"]")
        );
        assert_eq!(l.abi_sites[0].standing, AbiStanding::Unproven);
        // Without the refused file the same declaration is proof.
        assert_eq!(
            standing_of_one(&[
                ("a/src/lib.rs", ONE_IMPORT),
                ("native/api.h", "void one(void);\n"),
            ]),
            "proven"
        );
        // A refused file and no declaration at all: the reason names the
        // unparsed file, not the absence of a declaration.
        assert_eq!(
            standing_of_one(&[("a/src/lib.rs", ONE_IMPORT), ("native/big.c", &big)]),
            "unresolved:abi_only_in_floored"
        );
    }

    #[test]
    fn a_refused_rust_file_takes_no_proof_away() {
        // Only a C-family file nobody parsed could hold another
        // declaration of a C function. A Rust file the Rust parser
        // refuses is no such file.
        let l = linked(&[
            ("a/src/lib.rs", ONE_IMPORT),
            ("a/src/broken.rs", "fn ( {\n"),
            ("native/api.h", "void one(void);\n"),
        ]);
        let g = &l.graph;
        let u = g
            .units
            .iter()
            .find(|u| u.path == b"a/src/broken.rs")
            .expect("the unit");
        assert_eq!(u.standing, UnitStanding::Refused);
        assert_eq!(u.language, Language::Rust);
        assert_eq!(
            abi_links(g).get("one").map(String::as_str),
            Some("proven -> c-family#file=native/api.h::one")
        );
    }

    #[test]
    fn an_abi_name_longer_than_a_path_segment_is_unreadable() {
        use om_harness::ir::code_graph::MAX_SEGMENT_BYTES;
        let name = |n: usize| "n".repeat(n);
        let lib = |n: usize| {
            format!(
                "extern \"C\" {{\n    #[link_name = \"{}\"]\n    fn renamed();\n}}\n",
                name(n)
            )
        };
        // One byte past the bound: the name cannot be a path segment of a
        // claim, and it is said to be unreadable (not to have no
        // declaration: nobody compared it).
        let past = lib(MAX_SEGMENT_BYTES + 1);
        let l = linked(&[("a/src/lib.rs", &past)]);
        assert_eq!(l.abi_sites.len(), 1);
        assert_eq!(l.abi_sites[0].name.len(), MAX_SEGMENT_BYTES + 1);
        assert_eq!(
            l.abi_sites[0].standing.text(),
            "unresolved:abi_name_unreadable"
        );
        assert_eq!(
            abi_links(&l.graph).get("renamed").map(String::as_str),
            Some("unresolved abi_name_unreadable")
        );
        // At the bound the name is compared like any other.
        let at = lib(MAX_SEGMENT_BYTES);
        let header = format!("void {}(void);\n", name(MAX_SEGMENT_BYTES));
        let l = linked(&[("a/src/lib.rs", &at), ("native/api.h", &header)]);
        assert_eq!(l.abi_sites[0].standing.text(), "proven");
        let l = linked(&[("a/src/lib.rs", &at)]);
        assert_eq!(
            l.abi_sites[0].standing.text(),
            "unresolved:abi_no_declaration"
        );
    }

    #[test]
    fn a_prototype_and_its_definition_are_one_declaration() {
        // Three texts of one function: the parameter is named `a`, `b`
        // and not at all, and one carries `extern`. One has a body.
        let l = linked(&[
            ("a/src/lib.rs", ONE_IMPORT),
            ("native/api.h", "int one(int a, void (*done)(int code));\n"),
            (
                "native/impl.c",
                "int one(int b, void (*cb)(int)) { cb(b); return b; }\n",
            ),
            ("native/other.h", "extern int one(int, void (*)(int));\n"),
        ]);
        let g = &l.graph;
        assert_eq!(l.abi_sites[0].standing, AbiStanding::Proven);
        let proven: Vec<_> = g
            .proven
            .iter()
            .filter(|p| p.kind == LinkKind::Abi)
            .collect();
        assert_eq!(proven.len(), 1);
        assert_eq!(
            name_of(g, proven[0].to),
            "c-family#file=native/impl.c::one",
            "the link goes to the definition"
        );
        let hops: Vec<String> = proven[0].via.iter().map(|h| unit_path(g, h.unit)).collect();
        assert_eq!(
            hops,
            ["native/api.h", "native/other.h"],
            "the other declarations, by path"
        );
        // The surface digests of the three differ (kind and parameter
        // names are in a surface); the signature digests are one.
        let abi = |path: &str, text: &str| {
            let f = crate::common::facts_of(path, text.as_bytes());
            assert_eq!(f.abi.len(), 1);
            (
                f.symbols[f.abi[0].symbol as usize].surface,
                f.abi[0].signature.expect("a C-family ABI name"),
            )
        };
        let p = abi("native/api.h", "int one(int a, void (*done)(int code));\n");
        let d = abi(
            "native/impl.c",
            "int one(int b, void (*cb)(int)) { cb(b); return b; }\n",
        );
        let o = abi("native/other.h", "extern int one(int, void (*)(int));\n");
        assert_eq!(p.1, d.1);
        assert_eq!(p.1, o.1);
        assert_ne!(p.0, d.0);
        assert_ne!(p.0, o.0);
    }

    #[test]
    fn with_no_definition_the_first_declaration_by_path_is_the_target() {
        let files = [
            ("a/src/lib.rs", ONE_IMPORT),
            ("native/z.h", "void one(void);\n"),
            ("native/m.h", "int pad;\nvoid one(void);\nvoid one(void);\n"),
        ];
        let l = linked(&files);
        let g = &l.graph;
        let p = g
            .proven
            .iter()
            .find(|p| p.kind == LinkKind::Abi)
            .expect("proven");
        let to = &g.symbols[p.to as usize];
        assert_eq!(unit_path(g, to.unit), "native/m.h");
        let hops: Vec<(String, u32)> = p
            .via
            .iter()
            .map(|h| (unit_path(g, h.unit), h.span.start))
            .collect();
        let first = "int pad;\n".len() as u32;
        let second = first + "void one(void);\n".len() as u32;
        assert_eq!(to.span.start, first);
        assert_eq!(
            hops,
            [
                ("native/m.h".to_string(), second),
                ("native/z.h".to_string(), 0)
            ]
        );
        // The order the files are given in moves nothing.
        let mut rev = files.to_vec();
        rev.reverse();
        assert_eq!(
            linked(&rev).graph.encode().expect("encodes"),
            g.encode().expect("encodes")
        );
    }

    #[test]
    fn declarations_that_differ_are_conflicting_and_two_bodies_are_several() {
        let conflicting = |h: &str, c: &str| {
            standing_of_one(&[
                ("a/src/lib.rs", ONE_IMPORT),
                ("native/api.h", h),
                ("native/impl.c", c),
            ])
        };
        // The return type differs.
        assert_eq!(
            conflicting("int one(int a);\n", "long one(int a) { return a; }\n"),
            "ambiguous:2 (conflicting declarations)"
        );
        // A parameter type differs, the names agree.
        assert_eq!(
            conflicting("void one(int a);\n", "void one(long a) {}\n"),
            "ambiguous:2 (conflicting declarations)"
        );
        // A parameter type differs inside a function-pointer parameter.
        assert_eq!(
            conflicting(
                "void one(void (*cb)(int));\n",
                "void one(void (*cb)(long)) {}\n"
            ),
            "ambiguous:2 (conflicting declarations)"
        );
        // The arity differs.
        assert_eq!(
            conflicting("void one(void);\n", "void one(int n) {}\n"),
            "ambiguous:2 (conflicting declarations)"
        );
        // A specifier other than `extern` is part of the signature.
        assert_eq!(
            conflicting("void one(void);\n", "inline void one(void) {}\n"),
            "ambiguous:2 (conflicting declarations)"
        );
        // A name that is a type, not a parameter name, is kept.
        assert_eq!(
            conflicting("void one(alpha);\n", "void one(beta);\n"),
            "ambiguous:2 (conflicting declarations)"
        );
        // One signature, two bodies: which one a binary links is not a
        // fact of the bytes.
        assert_eq!(
            conflicting("void one(void) {}\n", "void one(void) {}\n"),
            "ambiguous:2 (several definitions)"
        );
        // Conflict is said before the count of bodies.
        assert_eq!(
            conflicting("void one(void) {}\n", "void one(int n) {}\n"),
            "ambiguous:2 (conflicting declarations)"
        );
        // Two branches of a conditional that both define it.
        assert_eq!(
            standing_of_one(&[
                ("a/src/lib.rs", ONE_IMPORT),
                (
                    "native/impl.c",
                    "#ifdef FAST\nvoid one(void) {}\n#else\nvoid one(void) {}\n#endif\n"
                ),
            ]),
            "ambiguous:2 (several definitions)"
        );
    }

    #[test]
    fn one_group_and_a_file_nobody_parsed_is_unproven_with_every_candidate() {
        let l = linked(&[
            ("a/src/lib.rs", ONE_IMPORT),
            ("native/api.h", "void one(void);\n"),
            ("native/impl.c", "void one(void) {}\n"),
            ("native/broken.h", "void one(void);\nint )( broken;\n"),
        ]);
        let g = &l.graph;
        let claim = g
            .claimed
            .iter()
            .find(|c| c.kind == LinkKind::Abi)
            .expect("an abi claim");
        let Standing::Unproven { candidates } = &claim.standing else {
            panic!("the claim stands as {:?}", claim.standing);
        };
        let mut names: Vec<String> = candidates.iter().map(|c| name_of(g, *c)).collect();
        names.sort();
        assert_eq!(
            names,
            [
                "c-family#file=native/api.h::one",
                "c-family#file=native/impl.c::one"
            ],
            "both parsed declarations are candidates; the floored file is the doubt"
        );
        // A floored file that does not write the name takes nothing away.
        assert_eq!(
            standing_of_one(&[
                ("a/src/lib.rs", ONE_IMPORT),
                ("native/api.h", "void one(void);\n"),
                ("native/impl.c", "void one(void) {}\n"),
                ("native/broken.h", "int )( broken;\n"),
            ]),
            "proven"
        );
    }

    #[test]
    fn more_declarations_than_a_link_has_hops_is_unproven() {
        use om_harness::ir::code_link::MAX_HOPS;
        let build = |n: usize| {
            let paths: Vec<String> = (0..n).map(|i| format!("native/h{i:03}.h")).collect();
            let mut files = vec![("a/src/lib.rs", ONE_IMPORT)];
            for p in &paths {
                files.push((p.as_str(), "void one(void);\n"));
            }
            let l = linked(&files);
            let hops = l
                .graph
                .proven
                .iter()
                .find(|p| p.kind == LinkKind::Abi)
                .map(|p| p.via.len());
            (l.abi_sites[0].standing.text(), hops)
        };
        // The target and MAX_HOPS others: every one fits.
        assert_eq!(build(MAX_HOPS + 1), ("proven".to_string(), Some(MAX_HOPS)));
        // One more cannot be listed, so the link is not called proven.
        assert_eq!(build(MAX_HOPS + 2), ("unproven".to_string(), None));
    }

    #[test]
    fn a_change_to_any_declaration_of_the_group_is_an_abi_seam() {
        let l = linked(&[
            ("a/src/lib.rs", "pub mod ffi;\n"),
            (
                "a/src/ffi.rs",
                "extern \"C\" {\n    pub fn one(x: i32) -> i32;\n}\n",
            ),
            ("native/api.h", "\nint one(int x);\n"),
            ("native/impl.c", "\n\nint one(int x) { return x; }\n"),
        ]);
        let g = &l.graph;
        for (name, kind) in [
            ("c-family#file=native/api.h::one", SymbolKind::ExternFn),
            ("c-family#file=native/impl.c::one", SymbolKind::Function),
        ] {
            let c = find_symbols(g, name, Some(kind));
            assert_eq!(c.len(), 1, "{name}");
            let got = classes(g, &symbol_seams(g, &c));
            assert!(
                got.contains(&(SeamClass::Abi, "a/src/ffi.rs".into(), 2)),
                "{name}: {got:?}"
            );
        }
        // The Rust item changed: both C declarations are ABI seams.
        let r = find_symbols(g, "a::ffi::one", Some(SymbolKind::ExternFn));
        let got = classes(g, &symbol_seams(g, &r));
        assert!(
            got.contains(&(SeamClass::Abi, "native/api.h".into(), 2)),
            "{got:?}"
        );
        assert!(
            got.contains(&(SeamClass::Abi, "native/impl.c".into(), 3)),
            "{got:?}"
        );
    }

    #[test]
    fn c_family_paths_that_were_not_read_are_the_reason_and_take_proof_away() {
        use om_code::link::{line_starts, link, LinkUnit};
        use std::collections::{BTreeMap, BTreeSet};
        // The same units, linked with a count of C-family paths the
        // caller left out (what `--rust-only` passes).
        let with = |not_read: usize| {
            let files = [
                ("Cargo.toml", WS),
                ("a/Cargo.toml", A),
                (
                    "a/src/lib.rs",
                    "extern \"C\" {\n    fn one();\n    fn nowhere();\n}\n",
                ),
                ("native/api.h", "void one(void);\n"),
            ];
            let paths: BTreeSet<String> = files.iter().map(|(p, _)| p.to_string()).collect();
            let manifests: BTreeMap<String, String> = files[..2]
                .iter()
                .map(|(p, t)| (p.to_string(), t.to_string()))
                .collect();
            let ws = om_code::manifest::read_workspace(&manifests, &paths).expect("workspace");
            let units = files[2..]
                .iter()
                .map(|(p, t)| {
                    let facts = crate::common::facts_of(p, t.as_bytes());
                    LinkUnit {
                        path: p.to_string(),
                        facts_digest: om_code::facts_digest(&facts).expect("encodes"),
                        facts,
                        line_starts: line_starts(t.as_bytes()),
                    }
                })
                .collect();
            let l = link(&ws, units, not_read).expect("links");
            let got = abi_links(&l.graph);
            (
                got.get("one").cloned().expect("one"),
                got.get("nowhere").cloned().expect("nowhere"),
            )
        };
        assert_eq!(
            with(0),
            (
                "proven -> c-family#file=native/api.h::one".to_string(),
                "unresolved abi_no_declaration".to_string()
            )
        );
        assert_eq!(
            with(1),
            (
                "unproven [\"c-family#file=native/api.h::one\"]".to_string(),
                "unresolved abi_c_family_not_read".to_string()
            )
        );
    }

    #[test]
    fn a_guarded_header_gives_c_linkage_names_that_link_like_any_other() {
        let header = "#ifdef __cplusplus\nextern \"C\" {\n#endif\nvoid one(void);\n#ifdef __cplusplus\n}\n#endif\n";
        let f = crate::common::facts_of("native/api.h", header.as_bytes());
        assert_eq!(f.abi.len(), 1);
        assert_eq!(f.abi[0].role, AbiRole::CLinkage);
        assert_eq!(
            standing_of_one(&[
                ("a/src/lib.rs", ONE_IMPORT),
                ("native/api.h", header),
                ("native/impl.cpp", "extern \"C\" void one(void) {}\n"),
            ]),
            "proven"
        );
    }
}
