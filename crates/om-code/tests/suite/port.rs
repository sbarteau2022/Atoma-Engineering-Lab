//! Packet CODE-4: [`om_code::port::LinkedCode`], the linked graph behind
//! the harness's code port, and [`om_code::seams::method_floor`]. The
//! trees are small real Rust workspaces held as byte strings and read
//! through the same build the `om-loop` binary runs.
//!
//! Provenance: written in this repository, packet CODE-4, 2026-12-19; no
//! source carried. Every file of the trees is written in this file.

use om_code::port::LinkedCode;
use om_code::seams::{method_floor, SeamClass as GraphClass};
use om_harness::agent::code::{
    outside_digest_of, CodePort, CodeRefusal, CodeSeam, FileLevel, SeamClass, SymbolKind,
};
use om_harness::agent::workspace::file_key;
use std::collections::BTreeSet;

const COMMIT: [u8; 20] = [0x5a; 20];

const WS: &str = "[workspace]\nmembers = [\"k\"]\n";
const K: &str = "[package]\nname = \"k\"\n";
const LIB: &str = "pub mod kind;\npub mod user;\npub mod wide;\n";
const KIND: &str = "/// The kinds.\npub enum Kind {\n    A,\n    B,\n}\n\nimpl Kind {\n    pub fn tag(&self) -> u8 {\n        match self {\n            Kind::A => 1,\n            Kind::B => 2,\n        }\n    }\n}\n\npub fn count() -> u32 {\n    2\n}\n";
const USER: &str = "use crate::kind::Kind;\n\npub fn hard(k: Kind) -> u8 {\n    match k {\n        Kind::A => 1,\n        Kind::B => 2,\n    }\n}\n\npub fn soft(k: Kind) -> u8 {\n    match k {\n        Kind::A => 1,\n        _ => 0,\n    }\n}\n";
// No import of Kind: the only tie to it is a method call by name.
const WIDE: &str = "pub fn calls<T: Tagged>(k: &T) -> u8 {\n    k.tag()\n}\n\npub trait Tagged {\n    fn tag(&self) -> u8;\n}\n\npub fn other(v: &[u8]) -> usize {\n    v.len()\n}\n";

fn base() -> Vec<(&'static str, &'static str)> {
    vec![
        ("Cargo.toml", WS),
        ("README.md", "# k\n"),
        ("k/Cargo.toml", K),
        ("k/src/kind.rs", KIND),
        ("k/src/lib.rs", LIB),
        ("k/src/user.rs", USER),
        ("k/src/wide.rs", WIDE),
        ("native/n.c", "int n(void) { return 1; }\n"),
        ("scratch/loose.rs", "pub fn loose() {}\n"),
    ]
}

fn build(files: &[(&str, &str)]) -> LinkedCode {
    let paths: BTreeSet<String> = files.iter().map(|(p, _)| p.to_string()).collect();
    LinkedCode::build(&paths, &COMMIT, &mut |p| {
        files
            .iter()
            .find(|(q, _)| *q == p)
            .map(|(_, t)| t.as_bytes().to_vec())
            .ok_or_else(|| format!("{p} is not listed"))
    })
    .unwrap_or_else(|e| panic!("{e}"))
}

fn kind() -> Vec<(Vec<u8>, Vec<u8>)> {
    vec![(b"k/src/kind.rs".to_vec(), b"Kind".to_vec())]
}

fn shape(seams: &[CodeSeam]) -> Vec<(SeamClass, &str, u32, Option<&str>)> {
    seams
        .iter()
        .map(|s| {
            (
                s.class,
                std::str::from_utf8(&s.path).unwrap(),
                s.line,
                s.within.as_deref().map(|w| std::str::from_utf8(w).unwrap()),
            )
        })
        .collect()
}

#[test]
fn the_graph_is_a_function_of_the_listed_bytes() {
    let files = base();
    let a = build(&files);
    let b = build(&files);
    assert_eq!(a.graph_digest(), b.graph_digest());
    assert_eq!(a.seams(&kind()).unwrap(), b.seams(&kind()).unwrap());
    assert_eq!(
        a.symbols_of(b"k/src/kind.rs").unwrap(),
        b.symbols_of(b"k/src/kind.rs").unwrap()
    );
    // One byte of one code file moves the digest; a byte of a file that is
    // no code does not, and neither does the order the paths are given in
    // (a set).
    let mut changed = files.clone();
    changed[3].1 = "/// The kinds.\npub enum Kind {\n    A,\n    B,\n    C,\n}\n";
    assert_ne!(build(&changed).graph_digest(), a.graph_digest());
    let mut readme = files.clone();
    readme[1].1 = "# another\n";
    assert_eq!(build(&readme).graph_digest(), a.graph_digest());
    // The declared commit is part of every file key, so of the graph.
    let paths: BTreeSet<String> = files.iter().map(|(p, _)| p.to_string()).collect();
    let other_commit = LinkedCode::build(&paths, &[1; 20], &mut |p| {
        Ok(files
            .iter()
            .find(|(q, _)| *q == p)
            .unwrap()
            .1
            .as_bytes()
            .to_vec())
    })
    .unwrap();
    assert_ne!(other_commit.graph_digest(), a.graph_digest());
    // A listed code file that cannot be read stops the build, naming it.
    let e = LinkedCode::build(&paths, &COMMIT, &mut |p| {
        if p == "k/src/user.rs" {
            Err("gone".to_string())
        } else {
            Ok(files
                .iter()
                .find(|(q, _)| *q == p)
                .unwrap()
                .1
                .as_bytes()
                .to_vec())
        }
    })
    .err()
    .expect("the build passed")
    .to_string();
    assert!(e.contains("cannot read k/src/user.rs: gone"), "{e}");
}

#[test]
fn a_symbol_is_found_by_path_and_name_with_its_span_and_digests() {
    let g = build(&base());
    let found = g.symbol(b"k/src/kind.rs", b"Kind").unwrap();
    assert_eq!(found.len(), 1);
    let k = &found[0];
    assert_eq!(k.kind, SymbolKind::Enum);
    // The span runs from the item's first outer attribute (its doc line)
    // to its last token.
    let text = &KIND[k.start as usize..k.end as usize];
    assert_eq!(text, "/// The kinds.\npub enum Kind {\n    A,\n    B,\n}");
    assert_eq!(k.line, 1);
    assert_eq!(
        k.file_key,
        file_key(b"k/src/kind.rs", &COMMIT, KIND.as_bytes())
    );
    assert_eq!(g.file(b"k/src/kind.rs").unwrap().key, k.file_key);
    assert_eq!(g.file(b"k/src/kind.rs").unwrap().level, FileLevel::Symbols);
    assert_eq!(g.bytes(b"k/src/kind.rs").unwrap(), KIND.as_bytes());
    // A method is named inside its impl block.
    let tag = &g.symbol(b"k/src/kind.rs", b"<impl Kind>::tag").unwrap()[0];
    assert!(KIND[tag.start as usize..tag.end as usize].starts_with("pub fn tag(&self) -> u8 {"));
    assert_eq!(tag.line, 8);
    // The file's symbols come in span order.
    let all = g.symbols_of(b"k/src/kind.rs").unwrap();
    let names: Vec<&str> = all
        .iter()
        .map(|s| std::str::from_utf8(&s.name).unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "Kind",
            "Kind::A",
            "Kind::B",
            "<impl Kind>",
            "<impl Kind>::tag",
            "count"
        ]
    );
    assert!(all
        .windows(2)
        .all(|w| (w[0].start, w[0].end) <= (w[1].start, w[1].end)));
    // A changed body moves the body digest and not the surface; a changed
    // variant list moves the surface.
    let body = KIND.replace("    2\n}", "    3\n}");
    let mut files = base();
    files[3].1 = &body;
    let g2 = build(&files);
    let (c1, c2) = (
        &g.symbol(b"k/src/kind.rs", b"count").unwrap()[0],
        &g2.symbol(b"k/src/kind.rs", b"count").unwrap()[0],
    );
    assert_eq!(c1.surface, c2.surface);
    assert_ne!(c1.body, c2.body);
    assert_eq!(
        g.symbol(b"k/src/kind.rs", b"Kind").unwrap()[0].surface,
        g2.symbol(b"k/src/kind.rs", b"Kind").unwrap()[0].surface
    );
    let wider = KIND.replace("    B,\n}", "    B,\n    C,\n}");
    files[3].1 = &wider;
    assert_ne!(
        build(&files).symbol(b"k/src/kind.rs", b"Kind").unwrap()[0].surface,
        k.surface
    );
    // The outside digest is the one the harness defines, of these bytes.
    assert_eq!(
        g.outside_digest(b"k/src/kind.rs", &[(k.start, k.end)])
            .unwrap(),
        outside_digest_of(KIND.as_bytes(), &[(k.start, k.end)]).unwrap()
    );
    assert!(matches!(
        g.outside_digest(b"k/src/kind.rs", &[(5, 4)]),
        Err(CodeRefusal::BadSpan { .. })
    ));
}

#[test]
fn refusals_name_the_hole() {
    let mut files = base();
    files.push(("k/src/broken.rs", "pub fn broken( {\n"));
    files.sort();
    let g = build(&files);
    // A name the file does not define.
    assert_eq!(
        g.symbol(b"k/src/kind.rs", b"Nope"),
        Err(CodeRefusal::NoSuchSymbol {
            path: b"k/src/kind.rs".to_vec(),
            name: b"Nope".to_vec()
        })
    );
    // A path that is no code, and one that was not listed.
    for path in [&b"README.md"[..], b"Cargo.toml", b"k/src/none.rs"] {
        assert_eq!(
            g.symbols_of(path),
            Err(CodeRefusal::NoSuchFile {
                path: path.to_vec()
            }),
        );
        assert!(g.file(path).is_err());
    }
    // File level only, each with its reason: a Rust file in no workspace
    // member, and one the parser refused.
    let why = |path: &[u8]| match g.symbols_of(path) {
        Err(CodeRefusal::FileLevelOnly { why, .. }) => why,
        other => panic!("{other:?}"),
    };
    assert!(why(b"scratch/loose.rs").contains("in no workspace member"));
    assert!(
        why(b"k/src/broken.rs").contains("refused"),
        "{}",
        why(b"k/src/broken.rs")
    );
    // A file at file level is still a listed file with its key and bytes.
    let loose = g.file(b"scratch/loose.rs").unwrap();
    assert!(matches!(loose.level, FileLevel::FileOnly(_)));
    assert_eq!(loose.byte_len, 18);
    // A seam query for a symbol the graph does not hold is a refusal.
    assert!(matches!(
        g.seams(&[(b"scratch/loose.rs".to_vec(), b"loose".to_vec())]),
        Err(CodeRefusal::FileLevelOnly { .. })
    ));
    assert!(matches!(
        g.seams(&[(b"k/src/kind.rs".to_vec(), b"Nope".to_vec())]),
        Err(CodeRefusal::NoSuchSymbol { .. })
    ));
}

/// Without the `c-family` feature a C-family file is not read: it is at
/// file level only, the port says so, and the count is kept.
#[cfg(not(feature = "c-family"))]
#[test]
fn without_the_feature_a_c_family_file_is_file_level_only() {
    let g = build(&base());
    assert!(!g.c_family());
    assert_eq!(g.c_family_not_read(), 1);
    match g.symbols_of(b"native/n.c") {
        Err(CodeRefusal::FileLevelOnly { why, .. }) => {
            assert!(why.contains("the c-family feature is off"), "{why}")
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(g.file_counts(), (6, 2));
}

/// With the feature the same file is parsed into symbols.
#[cfg(feature = "c-family")]
#[test]
fn with_the_feature_a_c_family_file_has_symbols() {
    let g = build(&base());
    assert!(g.c_family());
    assert_eq!(g.c_family_not_read(), 0);
    let names: Vec<Vec<u8>> = g
        .symbols_of(b"native/n.c")
        .unwrap()
        .into_iter()
        .map(|s| s.name)
        .collect();
    assert_eq!(names, [b"n".to_vec()]);
    assert_eq!(g.file_counts(), (6, 1));
}

#[test]
fn a_changed_enum_has_hard_and_soft_seams_and_the_method_floor() {
    let g = build(&base());
    let seams = g.seams(&kind()).unwrap();
    let got = shape(&seams);
    // The exhaustive matches are hard, the one with a catch-all arm soft.
    assert!(
        got.contains(&(
            SeamClass::Hard,
            "k/src/kind.rs",
            9,
            Some("<impl Kind>::tag")
        )),
        "{got:?}"
    );
    assert!(
        got.contains(&(SeamClass::Hard, "k/src/user.rs", 4, Some("hard"))),
        "{got:?}"
    );
    assert!(
        got.contains(&(SeamClass::Soft, "k/src/user.rs", 11, Some("soft"))),
        "{got:?}"
    );
    assert_eq!(got.iter().filter(|s| s.0 == SeamClass::Hard).count(), 2);
    assert_eq!(got.iter().filter(|s| s.0 == SeamClass::Soft).count(), 1);
    // `k.tag()` in wide.rs: no import, no type. Kind has a method `tag`,
    // so the call's file is a FILE seam, once, with no line of its own.
    let floor: Vec<&CodeSeam> = seams
        .iter()
        .filter(|s| s.class == SeamClass::File && s.path == b"k/src/wide.rs")
        .collect();
    assert_eq!(floor.len(), 1, "{got:?}");
    assert_eq!((floor[0].line, floor[0].start, floor[0].end), (0, 0, 0));
    assert!(floor[0].why.contains(".tag()"), "{}", floor[0].why);
    // Sorted, each once, and the same twice.
    let mut sorted = seams.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(sorted, seams);
    // A page is the head of the list with the whole count.
    let (page, total) = g.seam_page(&kind(), 2).unwrap();
    assert_eq!(
        (page.as_slice(), total as usize),
        (&seams[..2], seams.len())
    );
    // A changed method floors its by-name callers; a changed free function
    // floors nothing, and `v.len()` is no call of a changed name.
    let tag = g
        .seams(&[(b"k/src/kind.rs".to_vec(), b"<impl Kind>::tag".to_vec())])
        .unwrap();
    assert_eq!(shape(&tag), [(SeamClass::File, "k/src/wide.rs", 0, None)]);
    let count = g
        .seams(&[(b"k/src/kind.rs".to_vec(), b"count".to_vec())])
        .unwrap();
    assert_eq!(shape(&count), []);
    // The floor itself, on the graph: one FILE line for the file, for the
    // name asked and for no other.
    let names: BTreeSet<Vec<u8>> = [b"tag".to_vec()].into_iter().collect();
    let floor = method_floor(g.graph(), &names);
    assert_eq!(floor.len(), 1);
    assert_eq!(floor[0].class, GraphClass::File);
    assert_eq!(
        g.graph().units[floor[0].unit as usize].path,
        b"k/src/wide.rs"
    );
    let names: BTreeSet<Vec<u8>> = [b"nothing".to_vec()].into_iter().collect();
    assert_eq!(method_floor(g.graph(), &names), []);
    let both: BTreeSet<Vec<u8>> = [b"tag".to_vec(), b"len".to_vec()].into_iter().collect();
    assert_eq!(
        method_floor(g.graph(), &both).len(),
        1,
        "one line for one file"
    );
}

/// Two crates that do not know each other, and in the first a file with
/// several reasons to widen to it, a twin, and a trait-asked method.
fn two_crates() -> Vec<(&'static str, &'static str)> {
    vec![
        ("Cargo.toml", "[workspace]\nmembers = [\"k\", \"w\", \"y\", \"z\"]\n"),
        ("k/Cargo.toml", K),
        (
            "k/src/lib.rs",
            "pub mod kind;\npub mod lone;\npub mod many;\n#[cfg(unix)]\npub fn twin() {}\n#[cfg(windows)]\npub fn twin() {}\n",
        ),
        (
            "k/src/kind.rs",
            "pub enum Kind {\n    A,\n}\nimpl Kind {\n    pub fn tag(&self) -> u8 {\n        1\n    }\n}\npub struct Held;\n",
        ),
        // No link ties this file to the changed one.
        ("k/src/lone.rs", "pub fn lonely() {}\nunknown!(tag);\n"),
        (
            "k/src/many.rs",
            "use crate::kind::Kind;\npub fn one(k: &Kind) -> u8 {\n    k.tag()\n}\npub fn two(k: &Kind) -> u8 {\n    k.tag()\n}\npub fn three() {\n    unknown!(Kind, tag);\n}\npub fn four(k: Kind) -> u8 {\n    match k {\n        Kind::A => 1,\n    }\n}\n",
        ),
        // It names `k` only by a call that two twins answer.
        (
            "w/Cargo.toml",
            "[package]\nname = \"w\"\n[dependencies]\nk = { path = \"../k\" }\n",
        ),
        ("w/src/lib.rs", "pub fn f() {\n    k::twin();\n    unknown!(Kind);\n}\n"),
        ("y/Cargo.toml", "[package]\nname = \"y\"\n"),
        ("y/src/lib.rs", "unknown!(Held);\n"),
        ("z/Cargo.toml", "[package]\nname = \"z\"\n"),
        (
            "z/src/lib.rs",
            "pub fn far(v: &Far) -> u8 {\n    unknown!(Kind);\n    v.tag()\n        + v.tag()\n}\n",
        ),
    ]
}

/// Each seam on a line, and how many files the narrowing left out.
fn listed(found: (Vec<CodeSeam>, usize)) -> String {
    let mut out = String::new();
    for s in &found.0 {
        out.push_str(&format!(
            "{:?} {}:{} {} | {}\n",
            s.class,
            String::from_utf8_lossy(&s.path),
            s.line,
            s.within
                .as_deref()
                .map_or("-".into(), |w| String::from_utf8_lossy(w).into_owned()),
            s.why
        ));
    }
    out.push_str(&format!("left out {}\n", found.1));
    out
}

#[test]
fn the_seams_of_two_crates_wide_and_narrowed_are_these() {
    let g = build(&two_crates());
    let changed = |name: &str| vec![(b"k/src/kind.rs".to_vec(), name.as_bytes().to_vec())];
    let mut got = String::new();
    for name in ["Kind", "<impl Kind>::tag", "Held"] {
        for narrow in [false, true] {
            got.push_str(&format!("== {name} {narrow}\n"));
            got.push_str(&listed(g.seams_of(&changed(name), narrow).expect("seams")));
        }
    }
    assert_eq!(got, TWO_WANT);
}

#[test]
fn what_this_build_reads_is_said_as_it_is() {
    let g = build(&base());
    let built = cfg!(feature = "c-family");
    assert_eq!(g.c_family(), built);
    assert_eq!(om_code::c_family_enabled(), built);
    // The one C file of the tree is not read without the parser.
    assert_eq!(g.c_family_not_read(), usize::from(!built));
    let e = om_code::unit(
        "notes.txt",
        om_harness::agent::workspace::file_key(b"notes.txt", &COMMIT, b""),
        b"",
    )
    .expect_err("not code");
    assert_eq!(e.to_string(), format!("om-code: {} (notes.txt)", e.what));
}

const TWO_WANT: &str = r##"== Kind false
Hard k/src/many.rs:12 four | match in many::four
Use k/src/kind.rs:4 <impl Kind> | refers_to from kind::<impl Kind>
Use k/src/many.rs:1 - | imports from many
Use k/src/many.rs:2 one | refers_to from many::one
Use k/src/many.rs:5 two | refers_to from many::two
Use k/src/many.rs:11 four | refers_to from many::four
Use k/src/many.rs:13 four | refers_to from many::four
File k/src/many.rs:0 - | line 3: a call .tag() claimed by name only: its receiver may be the changed type (and 1 more sites in this file) (and more sites in this file)
File w/src/lib.rs:0 - | line 3: macro_call hole: the macro call unknown! is not looked into
File z/src/lib.rs:0 - | line 2: macro_call hole: the macro call unknown! is not looked into (and more sites in this file)
left out 0
== Kind true
Hard k/src/many.rs:12 four | match in many::four
Use k/src/kind.rs:4 <impl Kind> | refers_to from kind::<impl Kind>
Use k/src/many.rs:1 - | imports from many
Use k/src/many.rs:2 one | refers_to from many::one
Use k/src/many.rs:5 two | refers_to from many::two
Use k/src/many.rs:11 four | refers_to from many::four
Use k/src/many.rs:13 four | refers_to from many::four
File k/src/many.rs:0 - | line 3: a call .tag() claimed by name only: its receiver may be the changed type (and 1 more sites in this file) (and more sites in this file)
File w/src/lib.rs:0 - | line 3: macro_call hole: the macro call unknown! is not looked into
left out 1
== <impl Kind>::tag false
File k/src/lone.rs:0 - | line 2: macro_call hole: the macro call unknown! is not looked into
File k/src/many.rs:0 - | line 3: a call .tag() claimed by name only: its receiver may be the changed type (and 1 more sites in this file) (and more sites in this file)
File z/src/lib.rs:0 - | line 3: a call .tag() claimed by name only: its receiver may be the changed type (and 1 more sites in this file)
left out 0
== <impl Kind>::tag true
File k/src/many.rs:0 - | line 3: a call .tag() claimed by name only: its receiver may be the changed type (and 1 more sites in this file) (and more sites in this file)
left out 2
== Held false
File y/src/lib.rs:0 - | line 1: macro_call hole: the macro call unknown! is not looked into
left out 0
== Held true
left out 1
"##;
