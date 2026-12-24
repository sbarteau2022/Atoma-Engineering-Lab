//! The link step (R22 card section 22, D4, D5; packet CODE-2) over small
//! workspaces written here and over this repository: crates from the
//! manifests, the module tree, imports with aliases, groups, globs,
//! `self`, `super`, `crate` and re-export chains, and the standing of
//! every link. Each expected target is named here by hand from the source
//! text of the test, never read from the linker's output.
//!
//! Provenance: written in this repository, packet CODE-2, 2026-12-19.

use crate::common::{link_files, link_repo, listed_files, repo_graph, root, sym, unit_path};
use om_code::link::graph_digest;
use om_harness::ir::code_graph::SymbolKind;
use om_harness::ir::code_link::{CodeGraph, HoleKind, LinkKind, Reason, Standing, REEXPORT_DEPTH};

const WS: &str = "[workspace]\nmembers = [\"a\", \"b\"]\n";
const A: &str = "[package]\nname = \"a\"\nversion = \"0.1.0\"\n";
const B: &str =
    "[package]\nname = \"b\"\nversion = \"0.1.0\"\n\n[dependencies]\na = { path = \"../a\" }\n";

/// The line (1-based) of the first occurrence of `needle` in `text`.
fn line_of(text: &str, needle: &str) -> u32 {
    let at = text
        .find(needle)
        .unwrap_or_else(|| panic!("{needle:?} is not in the source"));
    text[..at].matches('\n').count() as u32 + 1
}

/// The proven links of `kind` from file `path` at `line`, as their targets.
fn proven_at(g: &CodeGraph, kind: LinkKind, path: &str, line: u32) -> Vec<u32> {
    g.proven
        .iter()
        .filter(|l| l.kind == kind && unit_path(g, l.site.unit) == path && l.site.line == line)
        .map(|l| l.to)
        .collect()
}

/// The claimed links of `kind` from file `path` at `line`.
fn claimed_at<'g>(g: &'g CodeGraph, kind: LinkKind, path: &str, line: u32) -> Vec<&'g Standing> {
    g.claimed
        .iter()
        .filter(|l| l.kind == kind && unit_path(g, l.site.unit) == path && l.site.line == line)
        .map(|l| &l.standing)
        .collect()
}

#[test]
fn two_enums_of_one_name_in_two_crates_are_told_apart() {
    let a_lib = "pub mod receipt;\n";
    let a_receipt = "pub enum EntryKind { Step, Request }\n";
    let b_lib = "pub mod harness_loop;\npub mod sitrep;\n";
    let b_loop = "pub enum EntryKind { Opened, Closed }\n";
    let b_sitrep = "use crate::harness_loop::EntryKind;\nuse a::receipt::EntryKind as CoreKind;\n\
pub fn f(k: &EntryKind, c: &CoreKind) -> u8 {\n\
    let x = match k { EntryKind::Opened => 1, EntryKind::Closed => 2 };\n\
    let y = match c { CoreKind::Step => 1, CoreKind::Request => 2 };\n\
    x + y\n}\n";
    let files = [
        ("Cargo.toml", WS),
        ("a/Cargo.toml", A),
        ("a/src/lib.rs", a_lib),
        ("a/src/receipt.rs", a_receipt),
        ("b/Cargo.toml", B),
        ("b/src/lib.rs", b_lib),
        ("b/src/harness_loop.rs", b_loop),
        ("b/src/sitrep.rs", b_sitrep),
    ];
    let g = link_files(&files).expect("links").graph;
    let core = sym(&g, "a::receipt::EntryKind", SymbolKind::Enum);
    let ours = sym(&g, "b::harness_loop::EntryKind", SymbolKind::Enum);
    assert_ne!(g.symbols[core as usize].id, g.symbols[ours as usize].id);
    let first = line_of(b_sitrep, "let x");
    let second = line_of(b_sitrep, "let y");
    assert_eq!(
        proven_at(&g, LinkKind::MatchesOn, "b/src/sitrep.rs", first),
        vec![ours]
    );
    assert_eq!(
        proven_at(&g, LinkKind::MatchesOn, "b/src/sitrep.rs", second),
        vec![core]
    );
    // The imports: the plain one to ours, the aliased one to the core's.
    assert_eq!(
        proven_at(&g, LinkKind::Imports, "b/src/sitrep.rs", 1),
        vec![ours]
    );
    assert_eq!(
        proven_at(&g, LinkKind::Imports, "b/src/sitrep.rs", 2),
        vec![core]
    );
}

/// The repository's own two `EntryKind` enums (om-core's receipt kinds and
/// om-harness's loop kinds (its `ir` module)): no proven link crosses from one to the other's
/// users. om-core does not depend on om-harness, so no proven link
/// from om-core reaches that enum, and every proven `matches_on` link to
/// om-core's enum is in a crate of the om-core package.
#[test]
fn the_repositorys_two_entry_kinds_are_told_apart() {
    let Some(listed) = listed_files("the_repositorys_two_entry_kinds_are_told_apart") else {
        return;
    };
    let g = repo_graph(&listed);
    let core = sym(g, "om-core::receipt::EntryKind", SymbolKind::Enum);
    let ir = sym(
        g,
        "om-harness::ir::harness_loop::EntryKind",
        SymbolKind::Enum,
    );
    assert_ne!(g.symbols[core as usize].id, g.symbols[ir as usize].id);
    let package_of = |s: u32| {
        let c = &g.crates[g.symbols[s as usize].krate as usize];
        String::from_utf8_lossy(&c.package).into_owned()
    };
    let core_variants: Vec<u32> = (0..g.symbols.len() as u32)
        .filter(|&s| g.symbols[s as usize].parent == Some(core))
        .collect();
    let ir_variants: Vec<u32> = (0..g.symbols.len() as u32)
        .filter(|&s| g.symbols[s as usize].parent == Some(ir))
        .collect();
    assert_eq!(
        core_variants.len(),
        2,
        "om-core's EntryKind has Step and Request"
    );
    assert!(ir_variants.len() > 2);
    let mut to_ir = 0;
    for l in &g.proven {
        let from_pkg = package_of(l.from);
        if l.to == ir || ir_variants.contains(&l.to) {
            to_ir += 1;
            assert_ne!(from_pkg, "om-core", "om-core cannot name om-harness's enum");
        }
        if l.to == core || core_variants.contains(&l.to) {
            assert_eq!(from_pkg, "om-core", "only om-core names its own enum");
        }
    }
    assert!(to_ir > 0, "om-harness's EntryKind has proven users");
    // The seam that broke the second wave: sitrep's matches over the loop's
    // kinds go to om-harness's enum.
    let sitrep = g
        .proven
        .iter()
        .filter(|l| {
            l.kind == LinkKind::MatchesOn
                && l.to == ir
                && unit_path(g, l.site.unit) == "crates/om-harness/src/agent/sitrep.rs"
        })
        .count();
    assert!(sitrep > 0, "sitrep.rs matches on om-harness's EntryKind");
}

#[test]
fn aliases_nested_groups_globs_self_super_and_crate_resolve() {
    let lib = "pub mod m;\npub mod n;\n\
use crate::{m::{self, Kind as K}, n::*};\n\
pub fn f(k: K) -> u8 { match k { K::A => m::one(), K::B => two() } }\n\
mod inner {\n    use super::m::Kind;\n    pub fn g(k: Kind) -> bool { matches!(k, self::super::m::Kind::A) }\n}\n";
    let m = "pub enum Kind { A, B }\npub fn one() -> u8 { 1 }\n";
    let n = "pub fn two() -> u8 { 2 }\n";
    let files = [
        ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
        ("a/Cargo.toml", A),
        ("a/src/lib.rs", lib),
        ("a/src/m.rs", m),
        ("a/src/n.rs", n),
    ];
    let g = link_files(&files).expect("links").graph;
    let kind = sym(&g, "a::m::Kind", SymbolKind::Enum);
    let one = sym(&g, "a::m::one", SymbolKind::Function);
    let two = sym(&g, "a::n::two", SymbolKind::Function);
    let module_m = sym(&g, "a::m", SymbolKind::Module);
    let f_line = line_of(lib, "pub fn f");
    // The alias K is Kind.
    assert_eq!(
        proven_at(&g, LinkKind::MatchesOn, "a/src/lib.rs", f_line),
        vec![kind]
    );
    let calls = proven_at(&g, LinkKind::Calls, "a/src/lib.rs", f_line);
    assert!(calls.contains(&one), "m::one() through `self` in a group");
    assert!(calls.contains(&two), "two() through the glob n::*");
    // The group's `self` imports the module m.
    let imports = proven_at(
        &g,
        LinkKind::Imports,
        "a/src/lib.rs",
        line_of(lib, "use crate::"),
    );
    assert!(
        imports.contains(&module_m) && imports.contains(&kind),
        "{imports:?}"
    );
    // `super::m::Kind` and `self::super::m::Kind::A`.
    assert_eq!(
        proven_at(
            &g,
            LinkKind::Imports,
            "a/src/lib.rs",
            line_of(lib, "use super::")
        ),
        vec![kind]
    );
    assert_eq!(
        proven_at(
            &g,
            LinkKind::MatchesOn,
            "a/src/lib.rs",
            line_of(lib, "pub fn g")
        ),
        vec![kind]
    );
}

#[test]
fn an_enum_glob_brings_its_variants() {
    let lib = "pub enum Kind { A, B }\nuse Kind::*;\npub fn f(k: Kind) -> u8 { match k { A => 1, B => 2 } }\n";
    let files = [
        ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
        ("a/Cargo.toml", A),
        ("a/src/lib.rs", lib),
    ];
    let g = link_files(&files).expect("links").graph;
    let kind = sym(&g, "a::Kind", SymbolKind::Enum);
    let m = g
        .proven
        .iter()
        .find(|l| l.kind == LinkKind::MatchesOn)
        .expect("a proven match");
    assert_eq!(m.to, kind);
    assert!(!m.catch_all);
    assert_eq!(m.via.len(), 1, "one hop: the glob import");
}

/// A chain of `pub use` re-exports: modules r0 .. r{n}, each re-exporting
/// the previous one's `Kind`, and a match through the last.
fn chain(n: usize) -> (String, CodeGraph) {
    let mut lib = String::from("pub mod r0 { pub enum Kind { A, B } }\n");
    for i in 1..=n {
        lib.push_str(&format!(
            "pub mod r{i} {{ pub use super::r{}::Kind; }}\n",
            i - 1
        ));
    }
    lib.push_str(&format!(
        "pub fn f(k: r{n}::Kind) -> u8 {{ match k {{ r{n}::Kind::A => 1, r{n}::Kind::B => 2 }} }}\n"
    ));
    let files = [
        ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
        ("a/Cargo.toml", A),
        ("a/src/lib.rs", lib.as_str()),
    ];
    let g = link_files(&files).expect("links").graph;
    (lib, g)
}

#[test]
fn reexport_chains_are_followed_to_depth_eight_and_no_further() {
    assert_eq!(REEXPORT_DEPTH, 8);
    let (lib, g) = chain(REEXPORT_DEPTH);
    let kind = sym(&g, "a::r0::Kind", SymbolKind::Enum);
    let line = line_of(&lib, "pub fn f");
    let m: Vec<_> = g
        .proven
        .iter()
        .filter(|l| l.kind == LinkKind::MatchesOn && l.site.line == line)
        .collect();
    assert_eq!(m.len(), 1);
    assert_eq!(m[0].to, kind);
    assert_eq!(m[0].via.len(), REEXPORT_DEPTH, "one hop per re-export");

    let (lib, g) = chain(REEXPORT_DEPTH + 1);
    let line = line_of(&lib, "pub fn f");
    assert!(
        proven_at(&g, LinkKind::MatchesOn, "a/src/lib.rs", line).is_empty(),
        "nine hops are never proven"
    );
    let claims = claimed_at(&g, LinkKind::MatchesOn, "a/src/lib.rs", line);
    assert_eq!(claims.len(), 2, "both arms are claimed");
    for c in claims {
        assert_eq!(
            c,
            &Standing::Unresolved {
                reason: Reason::ReexportDepth
            }
        );
    }
}

#[test]
fn a_cycle_of_imports_is_never_proven() {
    let lib = "pub mod a { pub use super::b::X; }\npub mod b { pub use super::a::X; }\npub fn f() -> u8 { a::X }\n";
    let files = [
        ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
        ("a/Cargo.toml", A),
        ("a/src/lib.rs", lib),
    ];
    let g = link_files(&files).expect("links").graph;
    assert!(g
        .proven
        .iter()
        .all(|l| l.kind == LinkKind::Defines || l.kind == LinkKind::Contains));
    let line = line_of(lib, "pub fn f");
    let c: Vec<_> = g
        .claimed
        .iter()
        .filter(|l| l.site.line == line && l.path.text() == "a::X")
        .collect();
    assert_eq!(c.len(), 1);
    assert!(
        matches!(c[0].standing, Standing::Unresolved { .. }),
        "{c:?}"
    );
}

#[test]
fn path_attributes_place_files_and_a_missing_module_file_is_a_hole() {
    let lib = "#[path = \"elsewhere/k.rs\"]\npub mod k;\npub mod gone;\npub fn f(x: k::Kind) -> u8 { match x { k::Kind::A => 1 } }\npub fn g() -> u8 { gone::h() }\n";
    let k = "pub enum Kind { A }\n";
    let files = [
        ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
        ("a/Cargo.toml", A),
        ("a/src/lib.rs", lib),
        ("a/src/elsewhere/k.rs", k),
    ];
    let g = link_files(&files).expect("links").graph;
    let kind = sym(&g, "a::k::Kind", SymbolKind::Enum);
    assert_eq!(g.symbols[kind as usize].unit, {
        g.units
            .iter()
            .position(|u| u.path == b"a/src/elsewhere/k.rs")
            .expect("the unit") as u32
    });
    assert_eq!(
        proven_at(
            &g,
            LinkKind::MatchesOn,
            "a/src/lib.rs",
            line_of(lib, "pub fn f")
        ),
        vec![kind]
    );
    let holes: Vec<_> = g
        .holes
        .iter()
        .filter(|h| h.kind == HoleKind::ModuleFile)
        .collect();
    assert_eq!(holes.len(), 1);
    assert_eq!(holes[0].line, line_of(lib, "pub mod gone"));
    let line = line_of(lib, "pub fn g");
    let all: Vec<_> = g
        .claimed
        .iter()
        .filter(|l| l.site.line == line && l.path.text() == "gone::h")
        .map(|l| &l.standing)
        .collect();
    assert_eq!(
        all,
        vec![&Standing::Unresolved {
            reason: Reason::ModuleWithoutFile
        }]
    );
}

#[test]
fn an_unreadable_path_attribute_is_a_hole_and_never_guessed() {
    let lib = "#[cfg_attr(unix, path = \"u.rs\")]\npub mod k;\n";
    let files = [
        ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
        ("a/Cargo.toml", A),
        ("a/src/lib.rs", lib),
        ("a/src/k.rs", "pub fn f() {}\n"),
        ("a/src/u.rs", "pub fn f() {}\n"),
    ];
    let g = link_files(&files).expect("links").graph;
    assert!(
        g.holes
            .iter()
            .any(|h| h.kind == HoleKind::PathAttribute && h.line == 1),
        "{:?}",
        g.holes
    );
    // Neither file is placed under k: both are unplaced, at file level.
    assert!(om_code::seams::find_symbols(&g, "a::k::f", None).is_empty());
    assert_eq!(
        g.holes
            .iter()
            .filter(|h| h.kind == HoleKind::UnplacedFile)
            .count(),
        2
    );
}

#[test]
fn outside_names_are_external_and_unknown_ones_unresolved() {
    let b_lib = "use std::fmt;\nuse a::Thing;\nuse serde::Deserialize;\nuse nowhere::Gone;\n\
pub fn f(t: Thing) -> fmt::Result { let _ = t; Ok(()) }\n";
    let b = "[package]\nname = \"b\"\n\n[dependencies]\na = { path = \"../a\" }\nserde = \"1\"\n";
    let files = [
        ("Cargo.toml", WS),
        ("a/Cargo.toml", A),
        ("a/src/lib.rs", "pub struct Thing;\n"),
        ("b/Cargo.toml", b),
        ("b/src/lib.rs", b_lib),
    ];
    let g = link_files(&files).expect("links").graph;
    let thing = sym(&g, "a::Thing", SymbolKind::Struct);
    assert_eq!(
        claimed_at(&g, LinkKind::Imports, "b/src/lib.rs", 1),
        vec![&Standing::External]
    );
    assert_eq!(
        proven_at(&g, LinkKind::Imports, "b/src/lib.rs", 2),
        vec![thing]
    );
    assert_eq!(
        claimed_at(&g, LinkKind::Imports, "b/src/lib.rs", 3),
        vec![&Standing::External]
    );
    assert_eq!(
        claimed_at(&g, LinkKind::Imports, "b/src/lib.rs", 4),
        vec![&Standing::Unresolved {
            reason: Reason::NoSuchName
        }]
    );
}

#[test]
fn twin_definitions_are_ambiguous_and_never_proven() {
    let lib = "#[cfg(unix)]\npub enum Kind { A }\n#[cfg(not(unix))]\npub enum Kind { A }\n\
pub fn f(k: Kind) -> u8 { match k { Kind::A => 1 } }\n";
    let files = [
        ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
        ("a/Cargo.toml", A),
        ("a/src/lib.rs", lib),
    ];
    let g = link_files(&files).expect("links").graph;
    let line = line_of(lib, "pub fn f");
    assert!(proven_at(&g, LinkKind::MatchesOn, "a/src/lib.rs", line).is_empty());
    let c = claimed_at(&g, LinkKind::MatchesOn, "a/src/lib.rs", line);
    assert_eq!(c.len(), 1);
    match c[0] {
        Standing::Ambiguous { candidates } => assert_eq!(candidates.len(), 2),
        other => panic!("expected ambiguous, got {other:?}"),
    }
    // The twins share an identity, and so do their variants: one
    // same_symbol link joins each pair.
    assert_eq!(
        g.proven
            .iter()
            .filter(|l| l.kind == LinkKind::SameSymbol)
            .count(),
        2
    );
}

#[test]
fn a_use_naming_a_module_and_a_function_imports_both() {
    let lib = "pub mod replay;\npub use replay::replay;\n";
    let replay = "pub fn replay() {}\n";
    let b_lib = "use a::replay;\npub fn f() { replay::replay(); replay(); }\n";
    let files = [
        ("Cargo.toml", WS),
        ("a/Cargo.toml", A),
        ("a/src/lib.rs", lib),
        ("a/src/replay.rs", replay),
        ("b/Cargo.toml", B),
        ("b/src/lib.rs", b_lib),
    ];
    let g = link_files(&files).expect("links").graph;
    let module = sym(&g, "a::replay", SymbolKind::Module);
    let func = sym(&g, "a::replay::replay", SymbolKind::Function);
    let mut imported = proven_at(&g, LinkKind::Imports, "b/src/lib.rs", 1);
    imported.sort_unstable();
    let mut want = vec![module, func];
    want.sort_unstable();
    assert_eq!(imported, want);
    assert!(claimed_at(&g, LinkKind::Imports, "b/src/lib.rs", 1).is_empty());
    let calls = proven_at(&g, LinkKind::Calls, "b/src/lib.rs", 2);
    assert_eq!(calls, vec![func, func]);
}

#[test]
fn a_name_missing_beside_an_item_macro_says_so() {
    let lib = "macro_rules! make { ($n:ident) => { pub enum $n { A } }; }\nmake!(Kind);\n\
pub fn f(k: Kind) -> u8 { match k { Kind::A => 1 } }\n";
    let files = [
        ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
        ("a/Cargo.toml", A),
        ("a/src/lib.rs", lib),
    ];
    let g = link_files(&files).expect("links").graph;
    let line = line_of(lib, "pub fn f");
    assert_eq!(
        claimed_at(&g, LinkKind::MatchesOn, "a/src/lib.rs", line),
        vec![&Standing::Unresolved {
            reason: Reason::MacroInScope
        }]
    );
}

#[test]
fn a_catch_all_arm_is_flagged_on_the_link() {
    let lib =
        "pub enum Kind { A, B }\npub fn f(k: Kind) -> u8 { match k { Kind::A => 1, _ => 2 } }\n\
pub fn g(k: Kind) -> u8 { match k { Kind::A => 1, other => { let _ = other; 2 } } }\n\
pub fn h(k: Kind) -> u8 { match k { Kind::A => 1, Kind::B => 2 } }\n";
    let files = [
        ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
        ("a/Cargo.toml", A),
        ("a/src/lib.rs", lib),
    ];
    let g = link_files(&files).expect("links").graph;
    let mut flags: Vec<(u32, bool)> = g
        .proven
        .iter()
        .filter(|l| l.kind == LinkKind::MatchesOn)
        .map(|l| (l.site.line, l.catch_all))
        .collect();
    flags.sort_unstable();
    assert_eq!(flags, vec![(2, true), (3, true), (4, false)]);
}

#[test]
fn a_bin_and_its_library_are_two_crates() {
    let a = "[package]\nname = \"a\"\n";
    let lib = "pub enum Kind { A }\n";
    let main = "enum Kind { Z }\nfn main() { let _ = match Kind::Z { Kind::Z => 0 }; let _ = a::Kind::A; }\n";
    let files = [
        ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
        ("a/Cargo.toml", a),
        ("a/src/lib.rs", lib),
        ("a/src/main.rs", main),
    ];
    let g = link_files(&files).expect("links").graph;
    let lib_kind = sym(&g, "a::Kind", SymbolKind::Enum);
    let bin_kind = sym(&g, "a#bin=a::Kind", SymbolKind::Enum);
    assert_ne!(
        g.symbols[lib_kind as usize].id,
        g.symbols[bin_kind as usize].id
    );
    assert_eq!(
        proven_at(&g, LinkKind::MatchesOn, "a/src/main.rs", 2),
        vec![bin_kind]
    );
    let refs = proven_at(&g, LinkKind::RefersTo, "a/src/main.rs", 2);
    let lib_a = (0..g.symbols.len() as u32)
        .find(|&s| g.symbols[s as usize].parent == Some(lib_kind))
        .expect("variant A");
    assert!(
        refs.contains(&lib_a),
        "a::Kind::A is the library's: {refs:?}"
    );
}

/// The digest of a graph does not depend on the order the units are given
/// in (H-PARSE-5's same-digest half, and D5's determinism).
#[test]
fn the_digest_is_independent_of_unit_order() {
    let lib = "pub mod m;\npub mod n;\npub use m::Kind;\n";
    let m = "pub enum Kind { A, B }\n";
    let n = "use crate::Kind;\npub fn f(k: Kind) -> u8 { match k { Kind::A => 1, _ => 0 } }\n";
    let files = vec![
        ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
        ("a/Cargo.toml", A),
        ("a/src/lib.rs", lib),
        ("a/src/m.rs", m),
        ("a/src/n.rs", n),
    ];
    let first = graph_digest(&link_files(&files).expect("links").graph).expect("digest");
    let mut reversed = files.clone();
    reversed.reverse();
    let second = graph_digest(&link_files(&reversed).expect("links").graph).expect("digest");
    assert_eq!(first, second);
}

#[test]
fn the_repositorys_digest_is_independent_of_manifest_order() {
    let Some(mut listed) = listed_files("the_repositorys_digest_is_independent_of_manifest_order")
    else {
        return;
    };
    let root = root();
    let a = graph_digest(repo_graph(&listed)).expect("digest");
    // A fixed shuffle: reverse, then rotate by a third.
    listed.reverse();
    let k = listed.len() / 3;
    listed.rotate_left(k);
    let b = graph_digest(&link_repo(&root, &listed).graph).expect("digest");
    assert_eq!(a, b);
}

#[test]
fn the_encoded_graph_reads_back_through_the_strict_decoder() {
    let Some(listed) = listed_files("the_encoded_graph_reads_back_through_the_strict_decoder")
    else {
        return;
    };
    let g = repo_graph(&listed);
    let bytes = g.encode().expect("encodes");
    let back = CodeGraph::decode(&bytes).expect("decodes");
    assert!(back == *g, "the graph round-trips");
    assert_eq!(back.encode().expect("encodes"), bytes);
}

#[test]
fn an_item_or_a_named_import_shadows_a_glob() {
    let lib = "pub mod other { pub enum Kind { A } pub fn f() {} pub fn g() {} }\n\
pub mod third { pub fn g() {} }\n\
use other::*;\nuse third::g;\n\
pub enum Kind { Z }\n\
pub fn h(k: Kind) -> u8 { f(); g(); match k { Kind::Z => 0 } }\n";
    let files = [
        ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
        ("a/Cargo.toml", A),
        ("a/src/lib.rs", lib),
    ];
    let g = link_files(&files).expect("links").graph;
    let ours = sym(&g, "a::Kind", SymbolKind::Enum);
    let f = sym(&g, "a::other::f", SymbolKind::Function);
    let third_g = sym(&g, "a::third::g", SymbolKind::Function);
    let line = line_of(lib, "pub fn h");
    assert_eq!(
        proven_at(&g, LinkKind::MatchesOn, "a/src/lib.rs", line),
        vec![ours]
    );
    let mut calls = proven_at(&g, LinkKind::Calls, "a/src/lib.rs", line);
    calls.sort_unstable();
    let mut want = vec![f, third_g];
    want.sort_unstable();
    assert_eq!(calls, want, "f from the glob, g from the named import");
}

#[test]
fn a_package_at_the_root_is_a_member_with_or_without_a_workspace() {
    use om_code::port::LinkedCode;
    use om_harness::agent::code::CodePort;
    let build = |root: &str| {
        let files = [
            ("Cargo.toml", root),
            ("src/lib.rs", "pub mod a;\npub mod b;\n"),
            ("src/a.rs", "pub fn one() -> u32 {\n    1\n}\n"),
            (
                "src/b.rs",
                "pub fn two() -> u32 {\n    crate::a::one() + 1\n}\n",
            ),
            (
                "k/Cargo.toml",
                "[package]\nname = \"k\"\n[dependencies]\nr = { path = \"..\" }\n",
            ),
            (
                "k/src/lib.rs",
                "pub fn three() -> u32 {\n    r::a::one() + 2\n}\n",
            ),
        ];
        let paths = files.iter().map(|f| f.0.to_string()).collect();
        LinkedCode::build(&paths, b"c0", &mut |p| {
            let f = files.iter().find(|f| f.0 == p).ok_or("not listed")?;
            Ok(f.1.as_bytes().to_vec())
        })
    };
    let callers = |root: &str| -> Vec<String> {
        let code = build(root).unwrap_or_else(|e| panic!("{e}"));
        let of = [(b"src/a.rs".to_vec(), b"one".to_vec())];
        let (seams, _) = code.seams_of(&of, true).unwrap();
        assert!(code.symbol(b"src/a.rs", b"one").is_ok());
        let path = |p: &[u8]| String::from_utf8_lossy(p).into_owned();
        let mut out: Vec<String> = seams.iter().map(|s| path(&s.path)).collect();
        out.dedup();
        out
    };
    let package = "[package]\nname = \"r\"\n";
    // Alone, the folder `k` is no member, and its call is not linked.
    assert_eq!(callers(package), ["src/b.rs"]);
    // Cargo makes the root package a member whether it is listed or not.
    for members in ["[\"k\"]", "[\".\", \"k\"]"] {
        let root = format!("{package}\n[workspace]\nmembers = {members}\n");
        assert_eq!(callers(&root), ["k/src/lib.rs", "src/b.rs"], "{members}");
    }
    let none = build("[profile.dev]\nopt-level = 1\n").err().unwrap();
    assert!(none
        .to_string()
        .contains("no [workspace] table and no [package] table"));
}
