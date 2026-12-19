//! Packet CODE-4, symbol slices: a version 2 decomposition read against a
//! code graph. Each rule of `om_harness::agent::slice`'s module docs has a
//! test here; the graphs are built from the fixtures' bytes by
//! [`super::code_kit::code_of`].
//!
//! Provenance: written in this repository, packet CODE-4, 2026-12-19; no
//! code from other repositories. The fixtures are byte strings of this
//! file and of `agent_graph`; the version 1 goldens were taken at commit
//! 16de2c2, before this packet's change.

use super::agent_graph::{Files, A_RS, B_RS, COMMIT};
use super::code_kit::{code_of, tree, with_file, Tree};
use om_harness::agent::code::{CodePort, SeamClass};
use om_harness::agent::slice::{
    dispatch_check, dispatch_check_code, merge, merge_code, submission_check,
    submission_check_code, CodeMoved, CodeSubmission, Decomposition, Dispatch, Manifest, Merged,
};
use om_harness::sha256;
use om_ir::harness_loop::{SliceRole, SymbolRule};

pub(super) const KIND_RS: &str = "pub enum Kind {\n    A,\n    B,\n}\n\nimpl Kind {\n    pub fn tag(&self) -> u8 {\n        match self {\n            Kind::A => 1,\n            Kind::B => 2,\n        }\n    }\n}\n\npub fn count() -> u32 {\n    2\n}\n";
pub(super) const USE_RS: &str = "use crate::kind::Kind;\n\npub fn hard(k: Kind) -> u8 {\n    match k {\n        Kind::A => 1,\n        Kind::B => 2,\n    }\n}\n\npub fn soft(k: Kind) -> u8 {\n    match k {\n        Kind::A => 1,\n        _ => 0,\n    }\n}\n";
pub(super) const CALLS_RS: &str =
    "use crate::kind::Kind;\n\npub fn calls(k: Kind) -> u8 {\n    k.tag()\n}\n";
pub(super) const FREE_RS: &str = "pub fn free() -> u32 {\n    7\n}\n";
const K_C: &str = "int Kind = 1;\n";
const NOTES: &str = "# notes\n";

/// The base tree of these tests.
pub(super) const BASE: [(&str, &str); 6] = [
    ("docs/notes.md", NOTES),
    ("native/k.c", K_C),
    ("src/calls.rs", CALLS_RS),
    ("src/free.rs", FREE_RS),
    ("src/kind.rs", KIND_RS),
    ("src/use.rs", USE_RS),
];

/// `KIND_RS` with a third variant.
fn kind_with_c() -> String {
    KIND_RS.replace("    B,\n}", "    B,\n    C,\n}")
}

/// `KIND_RS` with another body of `count`.
fn kind_with_count_3() -> String {
    KIND_RS.replace("    2\n}", "    3\n}")
}

fn decomp(t: &Tree, body: &str) -> Decomposition {
    let text = format!(
        "om-decomposition v2\nbase {}\ncode {}\n{body}",
        t.manifest.digest(),
        t.code.graph_digest()
    );
    Decomposition::parse(text.as_bytes())
        .unwrap_or_else(|e| panic!("the decomposition does not parse: {e}"))
}

fn dispatched(t: &Tree, body: &str) -> Result<Dispatch, String> {
    dispatch_check_code(&decomp(t, body), &t.manifest, &t.code).map_err(|e| e.to_string())
}

fn refused(t: &Tree, body: &str) -> String {
    dispatched(t, body)
        .map(|d| d.text())
        .expect_err("the dispatch check passed")
}

/// Loop owns the enum, report owns the file that matches on it, misc owns
/// another symbol of the enum's file. Nothing names a boundary.
const THREE: &str = "slice loop\ninterior-symbol src/kind.rs::Kind\nslice misc\ninterior-symbol src/kind.rs::count\nslice report\ninterior src/use.rs\n";

// ------------------------------------------------------------ version 1 parity

/// The digests of a version 1 flow (manifest, decomposition, dispatch
/// text, each resolved slice, a submission's change set and a merge) at
/// commit 16de2c2, before any CODE-4 change, printed there by this same
/// flow. The symbol form is a new version of the text: the old text gives
/// the old bytes.
#[test]
fn a_version_1_decomposition_gives_the_bytes_it_gave_before() {
    let files = [
        ("ledger.md", "# ledger\n- packet one\n"),
        ("src/a.rs", A_RS),
        ("src/b.rs", B_RS),
        ("src/gen/x.rs", "pub fn x() {}\n"),
        ("tests/a.rs", "#[test]\nfn a() {}\n"),
    ];
    let base = Manifest::build(&mut Files::new(&files), b"ws", &COMMIT, &[]).unwrap();
    let text = format!("om-decomposition v1\nbase {}\nslice alpha\ninterior src/a.rs\nboundary src/b.rs\nboundary tests/a.rs\nslice beta\ninterior src/b.rs\nboundary src/a.rs\nslice gamma\ninterior tests/\nnew docs/\n", base.digest());
    let d = Decomposition::parse(text.as_bytes()).unwrap();
    assert_eq!(d.code, None);
    assert_eq!(
        base.digest().to_string(),
        "63b503699c400ac26c61a54fa3961a2eb13c4b9c125e1194e9d8734f84c6ca85"
    );
    assert_eq!(
        d.digest().to_string(),
        "edcc472e232c5f3b93ebc17a225906d96856e91affae3a05e8559a185bdca0de"
    );
    let dispatch = dispatch_check(&d, &base).unwrap();
    assert_eq!(
        sha256(dispatch.text().as_bytes()).to_string(),
        "190eda8adcfe6872d7bb41cb50fc07682c6375bf196859603d459df85bd4d044"
    );
    let resolved: Vec<String> = dispatch
        .slices
        .iter()
        .map(|s| s.digest().to_string())
        .collect();
    assert_eq!(
        resolved,
        [
            "9b1a7f1ff2d9ed91ef9d88f5b8c640c962532d3126df3255daadc3f2a415dae9",
            "2081551a5fc6e305101633fd831ed3a84e22b5efdfa4f6ce4502eecb59ab0f81",
            "3cc38f7abfe8cd29922575f8ed96149c53e146f6b1c25f95d7b678c897f53884",
        ]
    );
    for s in &dispatch.slices {
        let r = s.slice_ref();
        assert!(r.interior_symbols.is_empty() && r.boundary_symbols.is_empty());
        assert_eq!(s.code, None);
    }
    assert_eq!(
        (
            dispatch.code,
            dispatch.partial.len(),
            dispatch.symbol_seams.len()
        ),
        (None, 0, 0)
    );
    let submitted = with_file(&files, "src/a.rs", "pub fn a() {}\n");
    let alpha = Manifest::build(&mut Files::new(&submitted), b"ws", &COMMIT, &[]).unwrap();
    let set = submission_check(&base, d.slice(b"alpha").unwrap(), &alpha).unwrap();
    assert!(set.symbols.is_empty());
    assert_eq!(
        sha256(set.text().as_bytes()).to_string(),
        "f871a58e765e70748aff924431b14bec76c1575c2f1ddb982fc41c30d7a08054"
    );
    let merged = merge(&d, &base, &[(b"alpha".to_vec(), alpha)]).unwrap();
    assert_eq!(
        sha256(merged.text().as_bytes()).to_string(),
        "2f655543bb09f57d11d5f82ec6dfdafbc1a02e1d25eda615a5dea88e2978693f"
    );
    assert_eq!(merged.code, None);
    assert!(
        merged.moved_symbols.is_empty()
            && merged.code_moved.is_empty()
            && merged.spliced.is_empty()
    );
    // Under a version 1 header the new words are unknown lines, as any
    // unknown word was.
    for line in ["interior-symbol src/a.rs::a", "boundary-symbol src/a.rs::a"] {
        let text = format!(
            "om-decomposition v1\nbase {}\nslice alpha\n{line}\n",
            base.digest()
        );
        let e = Decomposition::parse(text.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(e.contains("line=4"), "{e}");
    }
    let text = format!(
        "om-decomposition v1\nbase {}\ncode {}\nslice alpha\ninterior src/a.rs\n",
        base.digest(),
        base.digest()
    );
    let e = Decomposition::parse(text.as_bytes())
        .unwrap_err()
        .to_string();
    assert!(e.contains("line=3"), "{e}");
}

// ------------------------------------------------------------- the v2 text

#[test]
fn the_version_2_text_is_strict_and_its_encoding_is_canonical() {
    let t = tree(&BASE);
    let d = decomp(&t, THREE);
    assert_eq!(d.code, Some(t.code.graph_digest()));
    let lp = d.slice(b"loop").unwrap();
    assert_eq!(
        lp.interior_symbols,
        [SymbolRule {
            path: b"src/kind.rs".to_vec(),
            name: b"Kind".to_vec()
        }]
    );
    // The order of lines does not move the encoding; the version does.
    let other = decomp(
        &t,
        "slice report\ninterior src/use.rs\nslice misc\ninterior-symbol src/kind.rs::count\nslice loop\ninterior-symbol src/kind.rs::Kind\n",
    );
    assert_eq!(other.encode(), d.encode());
    assert_eq!(&d.encode()[16..18], &[2, 0]);
    // A rule is split at its first `::`: the rest is the in-file name.
    let nested = decomp(
        &t,
        "slice a\nboundary-symbol src/kind.rs::<impl Kind>::tag\n",
    );
    assert_eq!(
        nested.slices[0].boundary_symbols[0],
        SymbolRule {
            path: b"src/kind.rs".to_vec(),
            name: b"<impl Kind>::tag".to_vec()
        }
    );
    let head = format!("om-decomposition v2\nbase {}\n", t.manifest.digest());
    let code = format!("code {}\n", t.code.graph_digest());
    for (body, line, what) in [
        // No code line before the first slice.
        ("slice a\ninterior src/use.rs\n".to_string(), 3, "code"),
        // The code line twice.
        (format!("{code}{code}slice a\ninterior src/use.rs\n"), 4, "code"),
        // The code line after a slice.
        (format!("slice a\n{code}"), 3, "code"),
        // A symbol rule with no `::`.
        (format!("{code}slice a\ninterior-symbol src/kind.rs\n"), 5, "symbol"),
        // An empty name.
        (format!("{code}slice a\ninterior-symbol src/kind.rs::\n"), 5, "symbol"),
        // A path that is not canonical.
        (format!("{code}slice a\ninterior-symbol ./src/kind.rs::Kind\n"), 5, "symbol"),
        // The same rule twice.
        (
            format!("{code}slice a\ninterior-symbol src/kind.rs::Kind\ninterior-symbol src/kind.rs::Kind\n"),
            6,
            "twice",
        ),
        // A digest that is not 64 hex digits.
        ("code abc\nslice a\ninterior src/use.rs\n".to_string(), 3, "code"),
    ] {
        let e = Decomposition::parse(format!("{head}{body}").as_bytes())
            .expect_err(&body)
            .to_string();
        assert!(e.contains(&format!("line={line}")), "{body:?}: {e}");
        assert!(e.contains(what), "{body:?}: {e}");
    }
    // A version 2 decomposition with no graph is refused by the file-level
    // check: it cannot read a symbol.
    let e = dispatch_check(&d, &t.manifest).unwrap_err().to_string();
    assert!(e.contains("code graph"), "{e}");
    // And a version 1 one names no graph for the symbol-level check.
    let v1 = Decomposition::parse(
        format!(
            "om-decomposition v1\nbase {}\nslice a\ninterior src/use.rs\n",
            t.manifest.digest()
        )
        .as_bytes(),
    )
    .unwrap();
    let e = dispatch_check_code(&v1, &t.manifest, &t.code)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("version 1 decomposition names no code graph"),
        "{e}"
    );
}

// ------------------------------------------------------------ the overlap rule

#[test]
fn two_slices_may_own_different_symbols_of_one_file() {
    let t = tree(&BASE);
    let dispatch = dispatched(&t, THREE).unwrap();
    assert_eq!(dispatch.code, Some(t.code.graph_digest()));
    assert_eq!(dispatch.partial, [b"src/kind.rs".to_vec()]);
    // A file owned by symbol only is neither uncovered nor shared.
    assert_eq!(
        dispatch.uncovered,
        [
            b"docs/notes.md".to_vec(),
            b"native/k.c".to_vec(),
            b"src/calls.rs".to_vec(),
            b"src/free.rs".to_vec()
        ]
    );
    let lp = dispatch.slice(b"loop").unwrap();
    let kind = &t.code.symbol(b"src/kind.rs", b"Kind").unwrap()[0];
    assert_eq!(lp.interior_symbols.len(), 1);
    let def = &lp.interior_symbols[0].defs[0];
    assert_eq!(
        (def.start, def.end, def.surface, def.body),
        (kind.start, kind.end, kind.surface, kind.body)
    );
    assert_eq!((def.start, def.end), (0, 31));
    assert_eq!(lp.interior_symbols[0].file_key, kind.file_key);
    // The slice a run carries: the symbol rules, no file rule.
    let r = lp.slice_ref();
    assert!(r.interior.is_empty());
    assert_eq!(
        r.symbol_role(b"src/kind.rs", b"Kind"),
        Some(SliceRole::Interior)
    );
    assert_eq!(r.symbol_role(b"src/kind.rs", b"count"), None);
    assert_eq!(r.role_of(b"src/kind.rs"), None);
    // The same input, the same bytes.
    let again = dispatched(&t, THREE).unwrap();
    assert_eq!(again.text(), dispatch.text());
    assert_eq!(again.slice(b"loop").unwrap().encode(), lp.encode());
    assert!(dispatch.text().contains("partial 1\n  src/kind.rs\n"));
    // The resolved slice's digest names the graph: another graph digest in
    // the decomposition gives another slice digest (the symbol version).
    assert_eq!(&lp.encode()[8..10], &[2, 0]);
}

#[test]
fn the_same_symbol_or_a_symbol_and_its_file_is_refused_at_dispatch() {
    let t = tree(&BASE);
    // The same symbol in two slices.
    let e = refused(
        &t,
        "slice a\ninterior-symbol src/kind.rs::Kind\nslice b\ninterior-symbol src/kind.rs::Kind\n",
    );
    assert!(e.contains("two slices own a common symbol"), "{e}");
    assert!(
        e.contains("slices=\"a\",\"b\"") && e.contains("src/kind.rs::Kind"),
        "{e}"
    );
    // A symbol and a symbol inside it.
    let e = refused(
        &t,
        "slice a\ninterior-symbol src/kind.rs::<impl Kind>\nslice b\ninterior-symbol src/kind.rs::<impl Kind>::tag\n",
    );
    assert!(e.contains("two slices own a common symbol"), "{e}");
    // One slice owns the symbol, another its whole file: by an exact rule,
    // by a directory rule, and by a `new` prefix.
    for file_rule in ["interior src/kind.rs", "interior src/", "new src/"] {
        for order in [0, 1] {
            let (a, b) = if order == 0 {
                ("interior-symbol src/kind.rs::Kind", file_rule)
            } else {
                (file_rule, "interior-symbol src/kind.rs::Kind")
            };
            let e = refused(&t, &format!("slice a\n{a}\nslice b\n{b}\n"));
            assert!(
                e.contains("one slice owns a symbol and another owns its whole file"),
                "{file_rule}: {e}"
            );
            assert!(e.contains("symbol=src/kind.rs::Kind"), "{e}");
        }
    }
    // Inside one slice: a symbol and its whole file.
    let e = refused(
        &t,
        "slice a\ninterior src/kind.rs\ninterior-symbol src/kind.rs::Kind\n",
    );
    assert!(
        e.contains("a symbol and its whole file are both interior in one slice"),
        "{e}"
    );
    // Inside one slice: an outer symbol and one inside it.
    let e = refused(
        &t,
        "slice a\ninterior-symbol src/kind.rs::<impl Kind>\ninterior-symbol src/kind.rs::<impl Kind>::tag\n",
    );
    assert!(e.contains("name the outer one alone"), "{e}");
    // Inside one slice: a symbol both interior and boundary, and a
    // boundary symbol in an interior file.
    let e = refused(
        &t,
        "slice a\ninterior-symbol src/kind.rs::Kind\nboundary-symbol src/kind.rs::Kind\n",
    );
    assert!(e.contains("both interior and boundary"), "{e}");
    let e = refused(
        &t,
        "slice a\ninterior src/kind.rs\nboundary-symbol src/kind.rs::Kind\n",
    );
    assert!(
        e.contains("boundary in a file that is interior in the same slice"),
        "{e}"
    );
    // Allowed beside those: disjoint symbols of one file in one slice, and
    // a boundary symbol of a file another slice owns whole.
    dispatched(
        &t,
        "slice a\ninterior-symbol src/kind.rs::Kind\ninterior-symbol src/kind.rs::count\nslice b\ninterior src/use.rs\nboundary-symbol src/kind.rs::<impl Kind>::tag\n",
    )
    .unwrap();
}

// ---------------------------------------------------- what the graph cannot prove

#[test]
fn a_symbol_rule_the_graph_cannot_prove_is_refused_naming_the_hole() {
    let t = tree(&BASE);
    // A name the file does not define.
    let e = refused(&t, "slice a\ninterior-symbol src/kind.rs::Nope\n");
    assert!(
        e.contains("hole=no_such_symbol") && e.contains("src/kind.rs::Nope"),
        "{e}"
    );
    // A file the graph holds at file level only: name the file instead.
    let e = refused(&t, "slice a\ninterior-symbol native/k.c::Kind\n");
    assert!(e.contains("hole=file_level_only"), "{e}");
    // A file that is no code.
    let e = refused(&t, "slice a\nboundary-symbol docs/notes.md::notes\n");
    assert!(e.contains("hole=no_such_file"), "{e}");
    // A file the manifest does not hold: an excluded file is never listed,
    // so a symbol of it cannot be named, whatever the graph holds.
    let mut all = BASE.to_vec();
    all.push(("vendor/v.rs", "pub fn v() {}\n"));
    all.sort();
    let wide = code_of(&all);
    let text = format!(
        "om-decomposition v2\nbase {}\ncode {}\nslice a\ninterior-symbol vendor/v.rs::v\n",
        t.manifest.digest(),
        wide.graph_digest()
    );
    let d = Decomposition::parse(text.as_bytes()).unwrap();
    let e = dispatch_check_code(&d, &t.manifest, &wide)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("a symbol rule names no file of the base manifest"),
        "{e}"
    );
    // A graph that is not the one the decomposition names.
    let other = code_of(&with_file(
        &BASE,
        "src/free.rs",
        "pub fn free() -> u32 {\n    8\n}\n",
    ));
    let d = decomp(&t, THREE);
    let e = dispatch_check_code(&d, &t.manifest, &other)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("the code graph is not the one the decomposition names"),
        "{e}"
    );
    // A stale graph: the decomposition names it, and its bytes of the
    // symbol's file are not the manifest's.
    let stale_text = kind_with_count_3();
    let stale = code_of(&with_file(&BASE, "src/kind.rs", &stale_text));
    let text = format!(
        "om-decomposition v2\nbase {}\ncode {}\n{THREE}",
        t.manifest.digest(),
        stale.graph_digest()
    );
    let d = Decomposition::parse(text.as_bytes()).unwrap();
    let e = dispatch_check_code(&d, &t.manifest, &stale)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("the code graph was not built from the base manifest's bytes"),
        "{e}"
    );
    assert!(
        e.contains("manifest_key=") && e.contains("graph_key="),
        "{e}"
    );
}

// ---------------------------------------------------------------- submissions

fn submit(t: &Tree, body: &str, slice: &str, sub: &Tree) -> Result<Vec<(String, bool)>, String> {
    let dispatch = dispatched(t, body).unwrap();
    submission_check_code(
        &t.manifest,
        dispatch.slice(slice.as_bytes()).unwrap(),
        &sub.manifest,
        &t.code,
        &sub.code,
    )
    .map(|set| {
        set.symbols
            .iter()
            .map(|s| (String::from_utf8(s.name.clone()).unwrap(), s.surface))
            .collect()
    })
    .map_err(|e| e.to_string())
}

#[test]
fn a_submission_may_change_only_inside_its_interior_symbols() {
    let t = tree(&BASE);
    // The body of the owned function: allowed, and the surface did not move.
    let body = kind_with_count_3();
    let sub = tree(&with_file(&BASE, "src/kind.rs", &body));
    assert_eq!(
        submit(&t, THREE, "misc", &sub).unwrap(),
        [("count".to_string(), false)]
    );
    // Its signature: allowed, and the surface moved.
    let sig = KIND_RS.replace("pub fn count() -> u32", "pub fn count() -> u64");
    let sub = tree(&with_file(&BASE, "src/kind.rs", &sig));
    assert_eq!(
        submit(&t, THREE, "misc", &sub).unwrap(),
        [("count".to_string(), true)]
    );
    // Nothing changed: an empty set.
    assert_eq!(submit(&t, THREE, "misc", &tree(&BASE)).unwrap(), []);
    // A longer body moves every later byte of the file and is still inside.
    let long = KIND_RS.replace("    B,\n}", "    B,\n    C,\n    D,\n}");
    let sub = tree(&with_file(&BASE, "src/kind.rs", &long));
    assert_eq!(
        submit(&t, THREE, "loop", &sub).unwrap(),
        [("Kind".to_string(), true)]
    );
    // The change set's text names the symbols.
    let dispatch = dispatched(&t, THREE).unwrap();
    let set = submission_check_code(
        &t.manifest,
        dispatch.slice(b"loop").unwrap(),
        &sub.manifest,
        &t.code,
        &sub.code,
    )
    .unwrap();
    assert!(set.text().contains("src/kind.rs::Kind"), "{}", set.text());
}

#[test]
fn a_submission_that_changes_bytes_outside_its_symbols_is_refused() {
    let t = tree(&BASE);
    let outside = |sub_files: &[(&str, &str)], slice: &str| -> String {
        let e = submit(&t, THREE, slice, &tree(sub_files)).expect_err("the submission passed");
        assert!(
            e.contains("a submission changes paths outside its slice's interior"),
            "{e}"
        );
        e
    };
    // Another symbol of the same file (misc owns `count`, not `Kind`).
    let e = outside(&with_file(&BASE, "src/kind.rs", &kind_with_c()), "misc");
    assert!(
        e.contains("changed src/kind.rs (bytes outside its interior symbols' spans changed: Kind)"),
        "{e}"
    );
    // Its own symbol and another one together.
    let both = kind_with_c().replace("    2\n}", "    3\n}");
    let e = outside(&with_file(&BASE, "src/kind.rs", &both), "misc");
    assert!(e.contains("spans changed: Kind"), "{e}");
    // Bytes between items: a comment the graph holds in no symbol.
    let comment = KIND_RS.replace("\npub fn count", "\n// a note\npub fn count");
    let e = outside(&with_file(&BASE, "src/kind.rs", &comment), "misc");
    assert!(e.contains("in no symbol the graph holds"), "{e}");
    // A new item beside the owned one.
    let added = format!("{KIND_RS}\npub fn extra() -> u32 {{\n    0\n}}\n");
    let e = outside(&with_file(&BASE, "src/kind.rs", &added), "misc");
    assert!(e.contains("spans changed: extra"), "{e}");
    // A second definition of the owned name is not the owned definition.
    let twin = format!("{KIND_RS}\npub fn count() -> u32 {{\n    9\n}}\n");
    let e = outside(&with_file(&BASE, "src/kind.rs", &twin), "misc");
    assert!(
        e.contains("has 1 definitions in the base and 2 in the submission"),
        "{e}"
    );
    // The owned symbol removed.
    let gone = KIND_RS.replace("\npub fn count() -> u32 {\n    2\n}\n", "");
    let e = outside(&with_file(&BASE, "src/kind.rs", &gone), "misc");
    assert!(
        e.contains("interior symbol src/kind.rs::count in the submitted tree"),
        "{e}"
    );
    // The file deleted: a symbol rule never allows that.
    let without: Vec<(&str, &str)> = BASE
        .iter()
        .copied()
        .filter(|(p, _)| *p != "src/kind.rs")
        .collect();
    let e = outside(&without, "misc");
    assert!(e.contains("deleted src/kind.rs"), "{e}");
    // A file the slice names no symbol of, changed or added.
    let e = outside(
        &with_file(&BASE, "src/free.rs", "pub fn free() -> u32 {\n    8\n}\n"),
        "misc",
    );
    assert!(e.contains("outside=[changed src/free.rs]"), "{e}");
    let e = outside(&with_file(&BASE, "src/new.rs", "pub fn n() {}\n"), "misc");
    assert!(e.contains("outside=[added src/new.rs]"), "{e}");
    // A file rule still allows what it allowed: report owns src/use.rs whole.
    let sub = tree(&with_file(&BASE, "src/use.rs", "pub fn hard() {}\n"));
    assert_eq!(submit(&t, THREE, "report", &sub).unwrap(), []);
}

#[test]
fn a_submission_the_graphs_cannot_prove_is_outside() {
    let t = tree(&BASE);
    let dispatch = dispatched(&t, THREE).unwrap();
    let misc = dispatch.slice(b"misc").unwrap();
    let body = kind_with_count_3();
    let sub = tree(&with_file(&BASE, "src/kind.rs", &body));
    // The submitted tree's graph was built from other bytes than its
    // manifest's (here: from the base tree).
    let e = submission_check_code(&t.manifest, misc, &sub.manifest, &t.code, &t.code)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains(
            "the submitted tree's code graph was not built from the submitted manifest's bytes"
        ),
        "{e}"
    );
    // The submitted tree's graph holds the file at file level only.
    let mut floored = sub.code.clone();
    floored
        .set_floor("src/kind.rs", "the parser refused this file")
        .unwrap();
    let e = submission_check_code(&t.manifest, misc, &sub.manifest, &t.code, &floored)
        .unwrap_err()
        .to_string();
    assert!(e.contains("file level only"), "{e}");
    // The submitted tree's graph was not built from the file at all.
    let narrow = code_of(&[("src/use.rs", USE_RS)]);
    let e = submission_check_code(&t.manifest, misc, &sub.manifest, &t.code, &narrow)
        .unwrap_err()
        .to_string();
    assert!(e.contains("the submitted tree's code graph"), "{e}");
    // The base graph is not the one the slice was resolved in.
    let e = submission_check_code(&t.manifest, misc, &sub.manifest, &sub.code, &sub.code)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("the base code graph is not the one the slice was resolved in"),
        "{e}"
    );
    // A slice of a version 1 decomposition has no graph to be read against.
    let v1 = Decomposition::parse(
        format!(
            "om-decomposition v1\nbase {}\nslice a\ninterior src/kind.rs\n",
            t.manifest.digest()
        )
        .as_bytes(),
    )
    .unwrap();
    let d1 = dispatch_check(&v1, &t.manifest).unwrap();
    let e = submission_check_code(
        &t.manifest,
        d1.slice(b"a").unwrap(),
        &sub.manifest,
        &t.code,
        &sub.code,
    )
    .unwrap_err()
    .to_string();
    assert!(
        e.contains("version 1 decomposition names no code graph"),
        "{e}"
    );
    // Another commit.
    let other = Manifest::build(&mut Files::new(&BASE), b"ws", &[0xcd; 20], &[]).unwrap();
    let e = submission_check_code(&t.manifest, misc, &other, &t.code, &sub.code)
        .unwrap_err()
        .to_string();
    assert!(e.contains("another workspace or commit"), "{e}");
}

// ---------------------------------------------------------------------- merge

fn merged(t: &Tree, body: &str, subs: &[(&str, &Tree)]) -> Result<Merged, String> {
    let submissions: Vec<CodeSubmission<'_>> = subs
        .iter()
        .map(|(name, tree)| CodeSubmission {
            slice: name.as_bytes().to_vec(),
            manifest: &tree.manifest,
            code: &tree.code,
        })
        .collect();
    merge_code(&decomp(t, body), &t.manifest, &t.code, &submissions).map_err(|e| e.to_string())
}

/// A computed seam as the tests read it: class, reader, tree, path,
/// enclosing symbol.
fn rows(m: &[CodeMoved]) -> Vec<(SeamClass, String, String, String, Option<String>)> {
    let s = |b: &[u8]| String::from_utf8(b.to_vec()).unwrap();
    m.iter()
        .map(|c| {
            (
                c.class,
                s(&c.reader),
                s(&c.tree),
                s(&c.path),
                c.within.as_deref().map(s),
            )
        })
        .collect()
}

fn row(
    class: SeamClass,
    reader: &str,
    tree: &str,
    path: &str,
    within: Option<&str>,
) -> (SeamClass, String, String, String, Option<String>) {
    (
        class,
        reader.to_string(),
        tree.to_string(),
        path.to_string(),
        within.map(str::to_string),
    )
}

#[test]
fn a_changed_enum_marks_hard_and_soft_seams_in_other_slices_unasked() {
    let t = tree(&BASE);
    let loop_tree = tree(&with_file(&BASE, "src/kind.rs", &kind_with_c()));
    let m = merged(&t, THREE, &[("loop", &loop_tree)]).unwrap();
    assert_eq!(m.code, Some(t.code.graph_digest()));
    // Audit order: soft first, then hard, file, abi, use. No slice named
    // src/kind.rs or src/use.rs as boundary: the graph found the sites.
    assert_eq!(
        rows(&m.code_moved),
        [
            row(
                SeamClass::Soft,
                "report",
                "base",
                "src/use.rs",
                Some("soft")
            ),
            row(
                SeamClass::Hard,
                "-",
                "base",
                "src/kind.rs",
                Some("<impl Kind>::tag")
            ),
            row(
                SeamClass::Hard,
                "report",
                "base",
                "src/use.rs",
                Some("hard")
            ),
            // The C file is at file level and writes the name; the call
            // `k.tag()` has no receiver type and Kind has a method `tag`.
            row(SeamClass::File, "-", "base", "native/k.c", None),
            row(SeamClass::File, "-", "base", "src/calls.rs", None),
            row(SeamClass::Use, "-", "base", "src/calls.rs", None),
            row(SeamClass::Use, "report", "base", "src/use.rs", None),
        ]
    );
    assert!(m.code_moved.iter().all(|c| c.owner == b"loop"));
    let hard = &m.code_moved[2];
    assert_eq!(hard.line, 4);
    assert!(
        m.code_moved[4].why.contains(".tag()"),
        "{}",
        m.code_moved[4].why
    );
    // A FILE seam is the whole file: no line, no span.
    assert_eq!(
        (
            m.code_moved[3].line,
            m.code_moved[3].start,
            m.code_moved[3].end
        ),
        (0, 0, 0)
    );
    let text = m.text();
    assert!(
        text.contains("computed seams 7\n  soft 1\n  hard 2\n  file 2\n  abi 0\n  use 2\n"),
        "{text}"
    );
    // The merged file is the owner's.
    assert_eq!(
        m.manifest.get(b"src/kind.rs").unwrap().content,
        sha256(kind_with_c().as_bytes())
    );
    assert!(m.spliced.is_empty());
    // The same inputs, the same bytes.
    assert_eq!(
        merged(&t, THREE, &[("loop", &loop_tree)]).unwrap().text(),
        text
    );
    // A change that moves no surface computes no seam.
    let body_only = tree(&with_file(&BASE, "src/kind.rs", &kind_with_count_3()));
    let m = merged(&t, THREE, &[("misc", &body_only)]).unwrap();
    assert_eq!(m.code_moved, []);
    // A changed free function's signature reaches no match and no method:
    // nothing is floored for it.
    let sig = KIND_RS.replace("pub fn count() -> u32", "pub fn count() -> u64");
    let m = merged(
        &t,
        THREE,
        &[("misc", &tree(&with_file(&BASE, "src/kind.rs", &sig)))],
    )
    .unwrap();
    assert_eq!(m.code_moved, []);
}

#[test]
fn the_owners_own_sites_are_left_out_and_another_slices_new_code_is_found() {
    let t = tree(&BASE);
    // One slice owns the enum's whole file: the match inside it is its own.
    let body = "slice loop\ninterior src/kind.rs\nslice report\ninterior src/use.rs\n";
    let loop_tree = tree(&with_file(&BASE, "src/kind.rs", &kind_with_c()));
    // Report, working against the old enum, adds a third exhaustive match.
    let third = format!(
        "{USE_RS}\npub fn third(k: Kind) -> u8 {{\n    match k {{\n        Kind::A => 3,\n        Kind::B => 4,\n    }}\n}}\n"
    );
    let report_tree = tree(&with_file(&BASE, "src/use.rs", &third));
    let m = merged(&t, body, &[("loop", &loop_tree), ("report", &report_tree)]).unwrap();
    let got = rows(&m.code_moved);
    assert!(
        !got.iter().any(|r| r.3 == "src/kind.rs"),
        "the owner's own match is no seam: {got:?}"
    );
    // The new match exists only in report's tree, and is found there.
    assert!(got.contains(&row(
        SeamClass::Hard,
        "report",
        "report",
        "src/use.rs",
        Some("third")
    )));
    assert!(got.contains(&row(
        SeamClass::Hard,
        "report",
        "base",
        "src/use.rs",
        Some("hard")
    )));
    assert!(got.contains(&row(
        SeamClass::Soft,
        "report",
        "base",
        "src/use.rs",
        Some("soft")
    )));
    // In report's tree only report's own files are read: the uncovered
    // src/calls.rs is listed once, from the base.
    assert_eq!(
        got.iter()
            .filter(|r| r.3 == "src/calls.rs" && r.0 == SeamClass::File)
            .count(),
        1
    );
    assert!(got.iter().all(|r| r.2 == "base" || r.3 == "src/use.rs"));
}

#[test]
fn what_the_graph_cannot_place_widens_to_the_file() {
    // A macro call that is not looked into; a second enum of the same
    // name in another file; and a match that names `Kind` with nothing in
    // its file saying which one.
    let macro_rs = "pub fn m() {\n    check!(Kind::A);\n}\n";
    let twin_rs = "pub enum Kind {\n    A,\n}\n\npub fn t(k: Kind) -> u8 {\n    match k {\n        Kind::A => 1,\n    }\n}\n";
    let amb_rs = "pub fn amb(k: u8) -> u8 {\n    match k {\n        Kind::A => 1,\n    }\n}\n";
    let mut files = BASE.to_vec();
    files.push(("src/amb.rs", amb_rs));
    files.push(("src/macro.rs", macro_rs));
    files.push(("src/twin.rs", twin_rs));
    files.sort();
    let t = tree(&files);
    let body = "slice loop\ninterior-symbol src/kind.rs::Kind\nslice other\ninterior src/amb.rs\ninterior native/\n";
    let kind_c = kind_with_c();
    let loop_tree = tree(&with_file(&files, "src/kind.rs", &kind_c));
    let m = merged(&t, body, &[("loop", &loop_tree)]).unwrap();
    let files_marked: Vec<(String, String)> = rows(&m.code_moved)
        .into_iter()
        .filter(|r| r.0 == SeamClass::File)
        .map(|r| (r.3, r.1))
        .collect();
    assert_eq!(
        files_marked,
        [
            // A method call by name.
            ("src/calls.rs".to_string(), "-".to_string()),
            // An unresolved name inside a macro call.
            ("src/macro.rs".to_string(), "-".to_string()),
            // At file level in the graph, and writes the name.
            ("native/k.c".to_string(), "other".to_string()),
            // An ambiguous path.
            ("src/amb.rs".to_string(), "other".to_string()),
        ]
    );
    // The ambiguous match is also a soft seam: it may be a match on the
    // changed enum and nothing proves it exhaustive.
    assert!(rows(&m.code_moved).contains(&row(
        SeamClass::Soft,
        "other",
        "base",
        "src/amb.rs",
        Some("amb")
    )));
    // The other enum of the same name, matched in its own file, is proven
    // to be another symbol: its file is not marked at all.
    assert!(!m.code_moved.iter().any(|c| c.path == b"src/twin.rs"));
    // No unproven site was claimed as a hard seam of the changed enum:
    // the hard seams lie where the base graph proves a match on
    // src/kind.rs's Kind.
    for c in m.code_moved.iter().filter(|c| c.class == SeamClass::Hard) {
        assert!(c.path == b"src/kind.rs" || c.path == b"src/use.rs", "{c:?}");
    }
    // A changed file the graph holds at file level only: one FILE line
    // says the graphs cannot compare its symbols.
    let c_tree = tree(&with_file(&files, "native/k.c", "int Kind = 2;\n"));
    let m = merged(&t, body, &[("other", &c_tree)]).unwrap();
    assert_eq!(m.code_moved.len(), 1);
    let line = &m.code_moved[0];
    assert_eq!(
        (
            line.class,
            line.path.as_slice(),
            line.owner.as_slice(),
            line.reader.as_slice()
        ),
        (
            SeamClass::File,
            &b"native/k.c"[..],
            &b"other"[..],
            &b"-"[..]
        )
    );
    assert!(
        line.why.contains("cannot compare this file's symbols"),
        "{}",
        line.why
    );
    // A changed file that is no code is the file rules' alone: no line.
    let body = "slice docs\ninterior docs/\n";
    let d_tree = tree(&with_file(&files, "docs/notes.md", "# notes\nmore\n"));
    let m = merged(&t, body, &[("docs", &d_tree)]).unwrap();
    assert_eq!(m.code_moved, []);
}

#[test]
fn a_file_two_slices_changed_by_symbol_is_put_together() {
    let t = tree(&BASE);
    let loop_tree = tree(&with_file(&BASE, "src/kind.rs", &kind_with_c()));
    let misc_tree = tree(&with_file(&BASE, "src/kind.rs", &kind_with_count_3()));
    let both = kind_with_c().replace("    2\n}", "    3\n}");
    for order in [0, 1] {
        let subs: Vec<(&str, &Tree)> = if order == 0 {
            vec![("loop", &loop_tree), ("misc", &misc_tree)]
        } else {
            vec![("misc", &misc_tree), ("loop", &loop_tree)]
        };
        let m = merged(&t, THREE, &subs).unwrap();
        assert_eq!(
            m.spliced,
            [(b"src/kind.rs".to_vec(), both.as_bytes().to_vec())]
        );
        let entry = m.manifest.get(b"src/kind.rs").unwrap();
        assert_eq!(entry.content, sha256(both.as_bytes()));
        // The merged key is the key of those bytes at the base commit.
        let again = tree(&with_file(&BASE, "src/kind.rs", &both));
        assert_eq!(entry.key, again.manifest.get(b"src/kind.rs").unwrap().key);
        assert_eq!(m.digest, again.manifest.digest());
        assert!(m.text().contains("spliced 1\n  src/kind.rs sha256="));
    }
    // Twice is refused, and a slice of no decomposition is refused.
    let e = merged(&t, THREE, &[("loop", &loop_tree), ("loop", &loop_tree)]).unwrap_err();
    assert!(e.contains("a slice submits twice"), "{e}");
    let e = merged(&t, THREE, &[("nobody", &loop_tree)]).unwrap_err();
    assert!(e.contains("names no slice"), "{e}");
    // A submission that fails its own check fails the merge.
    let e = merged(&t, THREE, &[("misc", &loop_tree)]).unwrap_err();
    assert!(e.contains("outside its slice's interior"), "{e}");
}

#[test]
fn a_declared_symbol_seam_moves_with_the_owners_surface() {
    let t = tree(&BASE);
    // Report reads the enum; loop owns it by symbol, or owns its file.
    for owner_rule in ["interior-symbol src/kind.rs::Kind", "interior src/kind.rs"] {
        let body = format!(
            "slice loop\n{owner_rule}\nslice report\ninterior src/use.rs\nboundary-symbol src/kind.rs::Kind\n"
        );
        let dispatch = dispatched(&t, &body).unwrap();
        assert_eq!(dispatch.symbol_seams.len(), 1, "{owner_rule}");
        let seam = &dispatch.symbol_seams[0];
        assert_eq!(
            (
                seam.owner.as_slice(),
                seam.reader.as_slice(),
                seam.name.as_slice()
            ),
            (&b"loop"[..], &b"report"[..], &b"Kind"[..])
        );
        assert!(dispatch
            .text()
            .contains("symbol-seam owner=loop reader=report symbol=src/kind.rs::Kind"));
        // The surface moved.
        let loop_tree = tree(&with_file(&BASE, "src/kind.rs", &kind_with_c()));
        let m = merged(&t, &body, &[("loop", &loop_tree)]).unwrap();
        assert_eq!(m.moved_symbols.len(), 1);
        assert_eq!(m.moved_symbols[0].how, "surface");
        // Nothing submitted, nothing moved.
        let m = merged(&t, &body, &[]).unwrap();
        assert_eq!((m.moved_symbols.len(), m.code_moved.len()), (0, 0));
    }
    // The owner of the whole file may delete the symbol: the seam is gone.
    let body = "slice loop\ninterior src/kind.rs\nslice report\ninterior src/use.rs\nboundary-symbol src/kind.rs::count\n";
    let gone = KIND_RS.replace("\npub fn count() -> u32 {\n    2\n}\n", "");
    let m = merged(
        &t,
        body,
        &[("loop", &tree(&with_file(&BASE, "src/kind.rs", &gone)))],
    )
    .unwrap();
    assert_eq!(m.moved_symbols.len(), 1);
    assert_eq!(m.moved_symbols[0].how, "gone");
    // A body change of the read symbol moves no seam: the reader depends
    // on the surface.
    let m = merged(
        &t,
        body,
        &[(
            "loop",
            &tree(&with_file(&BASE, "src/kind.rs", &kind_with_count_3())),
        )],
    )
    .unwrap();
    assert_eq!(m.moved_symbols, []);
    // The file-level seam of version 1 is still named beside it.
    let body = "slice loop\ninterior src/kind.rs\nslice report\ninterior src/use.rs\nboundary src/kind.rs\n";
    let m = merged(
        &t,
        body,
        &[(
            "loop",
            &tree(&with_file(&BASE, "src/kind.rs", &kind_with_count_3())),
        )],
    )
    .unwrap();
    assert_eq!(m.moved.len(), 1);
    assert_eq!(m.moved[0].path, b"src/kind.rs");
}
