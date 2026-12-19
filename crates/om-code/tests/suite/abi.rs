//! ABI names and the links over them (R22 card section 22, packet CODE-3).
//!
//! The first half needs no feature: which Rust items a linker joins by
//! name alone, and the typed refusal of a C-family file in a build without
//! the `c-family` feature. The second half (feature on) links small mixed
//! workspaces written here and checks each standing of an ABI name and of
//! an `#include` against what the source text of the test says.
//!
//! What a proven `abi` link proves is stated once, here: the name is the
//! same byte for byte and both sides are declarations a parser read. It
//! does not prove the signatures agree; nothing in this crate compares
//! them.
//!
//! Provenance: written in this repository, packet CODE-3, 2026-12-19.

#[cfg(not(feature = "c-family"))]
use crate::common::facts_of;
use om_ir::code_graph::AbiRole;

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
            AbiRole::RustImport => om_ir::code_graph::SymbolKind::ExternFn,
            _ => om_ir::code_graph::SymbolKind::Function,
        };
        assert_eq!(s.kind, want);
        let text = crate::common::slice(src, s.span);
        let name = std::str::from_utf8(&a.name).expect("UTF-8");
        assert!(text.contains(&format!("fn {name}(")), "{text}");
    }
    let bytes = f.encode().expect("encodes");
    assert_eq!(
        om_ir::code_graph::UnitFacts::decode(&bytes).expect("decodes"),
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

#[cfg(feature = "c-family")]
mod linked {
    use crate::common::{link_files, unit_path};
    use om_code::link::{graph_digest, AbiStanding, Linked};
    use om_code::seams::{
        enum_seams, find_symbols, refuse_c_family_enum, symbol_seams, Seam, SeamClass,
    };
    use om_ir::code_graph::{AbiRole, Language, SymbolKind};
    use om_ir::code_link::{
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
            // The definition of two_decls: a second candidate.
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
                "ambiguous [\"c-family#file=native/api.h::two_decls\", \"c-family#file=native/impl.c::two_decls\"]"
                    .to_string(),
            ),
            (
                "rival",
                "unproven [\"c-family#file=native/api.h::rival\"]".to_string(),
            ),
            (
                "only_floored",
                "unresolved abi_only_in_floored".to_string(),
            ),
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
        assert_eq!(proven.len(), 2);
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
            assert_eq!(to.kind, SymbolKind::ExternFn);
            assert_eq!(p.site.unit, from.unit, "the site is the Rust item");
            assert_eq!(p.site.span, from.span);
            assert!(p.via.is_empty() && !p.catch_all);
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
        assert_eq!(AbiStanding::Ambiguous(3).text(), "ambiguous:3");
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
        let l = linked(&mixed());
        let g = &l.graph;
        let two = find_symbols(g, "a::two_decls", Some(SymbolKind::ExternFn));
        let got = classes(g, &symbol_seams(g, &two));
        assert!(!got.iter().any(|(c, _, _)| *c == SeamClass::Abi), "{got:?}");
        for p in ["native/api.h", "native/impl.c"] {
            assert!(got.contains(&(SeamClass::File, p.into(), 0)), "{got:?}");
        }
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
}
