//! Workspace exclusions and scoped slices of packet CTX-3 (R22 card section
//! 14): the plan bytes that do not move (H-SL-1), the dispatch check
//! (H-SL-2), the submission check (H-SL-3), the merge (H-SL-4, its on-disk
//! half is in `om-harness-model`), a run scoped to a slice (H-SL-5) and the
//! exclusions in a run and a manifest (H-SL-6). H-SL-7 (symbolic links) is
//! a property of the folder port and is tested in `om-harness-model`.
//!
//! Provenance: written in this repository (packet CTX-3, 2026-12-19). No
//! code from other repositories. The workspace is the hand-built [`Files`]
//! port of `agent_graph`, whose files are byte strings written here; every
//! run is a real run of the loop and every replay a real replay.

use super::agent_graph::{
    full_run, handed_of, key_of, read, run_ws, walk, with_work, Files, A_RS, B_RS, COMMIT, DEPTH_2,
};
use super::agent_kit::*;
use super::agent_reset::{big, kinds_of, rechain, restate, shown_in, with_reset, GOAL};
use om_harness::agent::graph::{self, Node};
use om_harness::agent::sitrep::{facts, render, SliceFact};
use om_harness::agent::slice::{
    dispatch_check, merge, submission_check, ChangeKind, Decomposition, Manifest, Seam,
};
use om_harness::ir::harness_loop::{
    CallRefusal, Disposition, EntryKind, Exclusion, LoopOutcome, LoopPlan, Message, PathFault,
    SliceRef, SliceRole,
};
use om_harness::{replay_loop, sha256, Listing, LoopLog, LoopRun, WorkspaceFault, WorkspacePort};
use om_ir::digest::Digest32;

// ------------------------------------------------------------------ helpers

/// A port that ignores the exclusions it is given when listing.
struct ListsAll<'a>(&'a mut Files);

impl WorkspacePort for ListsAll<'_> {
    fn read(&mut self, path: &[u8], limit: u64) -> Result<Vec<u8>, WorkspaceFault> {
        self.0.read(path, limit)
    }

    fn list(&mut self, _exclusions: &[Exclusion]) -> Listing {
        self.0.list(&[])
    }
}

const LEDGER: &str = "# ledger\n- packet one\n";
const C_RS: &str = "pub fn c() {}\n";
const X_RS: &str = "pub fn x() {}\n";
const T_RS: &str = "#[test]\nfn a() {}\n";

/// The base workspace of the dispatch and submission tests.
fn base_files() -> Files {
    Files::new(&[
        ("ledger.md", LEDGER),
        ("src/a.rs", A_RS),
        ("src/b.rs", B_RS),
        ("src/gen/x.rs", X_RS),
        ("tests/a.rs", T_RS),
    ])
}

fn manifest_of(files: &mut Files) -> Manifest {
    Manifest::build(files, b"ws", &COMMIT, &[]).unwrap()
}

fn decomposition(base: &Manifest, body: &str) -> Decomposition {
    Decomposition::parse(format!("om-decomposition v1\nbase {}\n{body}", base.digest()).as_bytes())
        .unwrap_or_else(|e| panic!("the decomposition does not parse: {e}"))
}

fn refusal(base: &Manifest, body: &str) -> String {
    dispatch_check(&decomposition(base, body), base)
        .map(|d| d.text())
        .expect_err("the dispatch check passed")
        .to_string()
}

// ------------------------------------------------------------------ H-SL-1

/// The digests the CTX-2 full run (`agent_graph::full_run`: a workspace
/// and a graph policy, no exclusion, no slice) gave at commit f543b0c,
/// before any CTX-3 change: its plan, its chain head, its work graph and
/// its facts. Computed there with this script.
const CTX2_PLAN: &str = "fbe9486c092c23974b904547f423e1415844a2174c62d6121b703ecc75bac458";
const CTX2_HEAD: &str = "6771aaa807deb70b06c99690625cdb8e0c469e4f5ba93ed5c5d032a6ddd412c2";
const CTX2_GRAPH: &str = "7d007c9ecccd382b9024abb2ca89afbffdc33057d160774af5628c6e4551630f";
const CTX2_FACTS: &str = "c1448f5e19ecef5bd9f0cf5860884cda034ad35d8504054d81b083d90f814177";

/// H-SL-1: a plan with neither an exclusion nor a slice keeps its bytes:
/// the CTX-2 run gives the plan, chain, graph and facts it gave before
/// this packet, with graph version 1 and facts version 3. An exclusion or
/// a slice makes the plan version 7, which round trips.
#[test]
fn h_sl_1_a_plan_without_exclusions_or_a_slice_keeps_its_bytes() {
    let mut rig = Rig::new("ctx3-parity");
    let (plan, run, _) = full_run(&mut rig);
    assert_eq!(&plan.encode()[12..14], &[6, 0]);
    assert_eq!(sha256(&plan.encode()).to_string(), CTX2_PLAN);
    assert_eq!(run.log.head().to_string(), CTX2_HEAD);
    let g = graph::build(&run.log, &plan, &rig.store).unwrap();
    assert!(!g.sliced);
    assert!(g.encode().starts_with(b"om-work-graph\x01\x00"));
    assert_eq!(g.digest().to_string(), CTX2_GRAPH);
    let f = facts(&run.log, &plan, &rig.store).unwrap();
    assert_eq!(f.slice, None);
    assert!(f.encode().starts_with(b"om-sitrep-facts\x03\x00"));
    assert_eq!(f.digest().to_string(), CTX2_FACTS);

    let mut excluded = plan.parts().clone();
    excluded.policy.workspace.as_mut().unwrap().exclusions = Exclusion::defaults();
    let excluded = LoopPlan::new(excluded).unwrap();
    let bytes = excluded.encode();
    assert_eq!(&bytes[12..14], &[7, 0]);
    assert_eq!(LoopPlan::decode(&bytes).unwrap(), excluded);
    // Version 7 appends to version 6: the version 6 bytes are its prefix.
    assert_eq!(&bytes[14..plan.encode().len()], &plan.encode()[14..]);
}

// ------------------------------------------------------------------ H-SL-2

/// H-SL-2: overlapping slices, in every listed form, are refused naming
/// both slices and the path; so is a path both interior and boundary in
/// one slice, a rule matching nothing and a base that is not the manifest.
#[test]
fn h_sl_2_overlapping_slices_are_refused_naming_the_slices_and_the_path() {
    let base = manifest_of(&mut base_files());
    let cases = [
        (
            "slice alpha\ninterior ledger.md\nslice beta\ninterior ledger.md\n",
            "two slices own a common path (slices=\"alpha\",\"beta\", path=\"ledger.md\", alpha.interior=\"ledger.md\", beta.interior=\"ledger.md\")",
        ),
        (
            "slice alpha\ninterior src/\nslice beta\ninterior src/a.rs\n",
            "two slices own a common path (slices=\"alpha\",\"beta\", path=\"src/a.rs\", alpha.interior=\"src/\", beta.interior=\"src/a.rs\")",
        ),
        (
            "slice alpha\ninterior src/a.rs\nslice beta\ninterior src/\n",
            "two slices own a common path (slices=\"alpha\",\"beta\", path=\"src/a.rs\", alpha.interior=\"src/a.rs\", beta.interior=\"src/\")",
        ),
        (
            "slice alpha\nnew src/\nslice beta\ninterior src/b.rs\n",
            "two slices own a common path (slices=\"alpha\",\"beta\", path=\"src/b.rs\", alpha.new=\"src/\", beta.interior=\"src/b.rs\")",
        ),
        (
            "slice alpha\nnew src/gen/\nslice beta\nnew src/\n",
            "two slices own a common path (slices=\"alpha\",\"beta\", path=\"src/gen/\", alpha.new=\"src/gen/\", beta.new=\"src/\")",
        ),
        (
            "slice alpha\ninterior src/\nslice beta\nnew src/gen/\n",
            "two slices own a common path (slices=\"alpha\",\"beta\", path=\"src/gen/\", alpha.interior=\"src/\", beta.new=\"src/gen/\")",
        ),
        (
            "slice alpha\ninterior src/\nboundary src/a.rs\n",
            "a path is both interior and boundary in one slice (slice=\"alpha\", path=\"src/a.rs\", interior=\"src/\", boundary=\"src/a.rs\")",
        ),
        (
            "slice alpha\ninterior ledger.md\nnew src/gen/\nboundary src/\n",
            "a path is both interior and boundary in one slice (slice=\"alpha\", path=\"src/gen/\", new=\"src/gen/\", boundary=\"src/\")",
        ),
        (
            "slice alpha\ninterior src/none.rs\n",
            "a rule matches no file of the base manifest (slice=\"alpha\", interior=\"src/none.rs\")",
        ),
        (
            "slice alpha\ninterior src/a.rs\nboundary docs/\n",
            "a rule matches no file of the base manifest (slice=\"alpha\", boundary=\"docs/\")",
        ),
    ];
    for (body, want) in cases {
        let got = refusal(&base, body);
        assert_eq!(got, format!("harness.slice: {want}"), "{body}");
    }
    // A base that is not the manifest named.
    let mut other = base_files().with("extra.md", vec![Ok(b"x\n".to_vec())]);
    let other = manifest_of(&mut other);
    let d = decomposition(&base, "slice alpha\ninterior ledger.md\n");
    let e = dispatch_check(&d, &other).unwrap_err().to_string();
    assert_eq!(
        e,
        format!(
            "harness.slice: the base manifest is not the one the decomposition names (decomposition_base={}, manifest={})",
            base.digest(),
            other.digest()
        )
    );
    // A `new` prefix that matches nothing is allowed.
    assert!(dispatch_check(
        &decomposition(&base, "slice alpha\ninterior ledger.md\nnew docs/\n"),
        &base
    )
    .is_ok());
}

/// H-SL-2: a clean decomposition resolves to the same bytes whatever the
/// order of its lines, its comments and blank lines, and from a manifest
/// built again from the same files; boundary files owned by another slice
/// are seams, the rest are shared, and files no interior covers are
/// listed.
#[test]
fn h_sl_2_a_clean_decomposition_resolves_to_the_same_bytes() {
    let base = manifest_of(&mut base_files());
    let one = decomposition(
        &base,
        "slice alpha\ninterior src/a.rs\nboundary src/b.rs\nboundary ledger.md\nslice beta\ninterior src/b.rs\ninterior src/gen/\n",
    );
    let two = decomposition(
        &base,
        "# the same slices, the other way round\n\nslice beta\ninterior src/gen/\ninterior src/b.rs\n\nslice alpha\nboundary ledger.md\nboundary src/b.rs\ninterior src/a.rs\n",
    );
    assert_eq!(one, two);
    assert_eq!(one.encode(), two.encode());
    let again = manifest_of(&mut base_files());
    assert_eq!(again.text(), base.text());
    let d1 = dispatch_check(&one, &base).unwrap();
    let d2 = dispatch_check(&two, &again).unwrap();
    assert_eq!(d1, d2);
    assert_eq!(d1.text(), d2.text());
    assert_eq!(d1.decomposition, one.digest());
    let alpha = d1.slice(b"alpha").unwrap();
    assert_eq!(
        alpha.interior,
        [(b"src/a.rs".to_vec(), key_of("src/a.rs", A_RS))]
    );
    assert_eq!(
        alpha.boundary,
        [
            (b"ledger.md".to_vec(), key_of("ledger.md", LEDGER)),
            (b"src/b.rs".to_vec(), key_of("src/b.rs", B_RS))
        ]
    );
    assert_eq!(alpha.digest(), sha256(&alpha.encode()));
    assert_ne!(alpha.digest(), d1.slice(b"beta").unwrap().digest());
    assert_eq!(
        d1.seams,
        [Seam {
            owner: b"beta".to_vec(),
            reader: b"alpha".to_vec(),
            path: b"src/b.rs".to_vec(),
            key: key_of("src/b.rs", B_RS),
        }]
    );
    assert_eq!(d1.shared, [b"ledger.md".to_vec()]);
    assert_eq!(
        d1.uncovered,
        [b"ledger.md".to_vec(), b"tests/a.rs".to_vec()]
    );
    let text = d1.text();
    assert!(text.starts_with(&format!(
        "decomposition sha256={}\nbase sha256={}\nslices 2\nslice alpha sha256={} interior=1 boundary=2 new=0\n",
        one.digest(),
        base.digest(),
        alpha.digest()
    )));
    assert!(text.ends_with(&format!(
        "seams 1\n  seam owner=beta reader=alpha path=src/b.rs key={}\n",
        key_of("src/b.rs", B_RS)
    )));
}

/// The decomposition text is strict: each refusal names its line.
#[test]
fn the_decomposition_text_refuses_every_malformed_line_by_number() {
    let base = "base ".to_string() + &"0".repeat(64);
    let cases = [
        ("", "a decomposition has no header line (lines=blank_or_comment)"),
        ("om-decomposition v3\n", "a decomposition does not begin with `om-decomposition v1` (line=1)"),
        (
            &format!("om-decomposition v1\n{base}\nslice a\nownership x\n"),
            "an unknown decomposition line (line=4, word=\"ownership\")",
        ),
        (
            &format!("om-decomposition v1\n{base}\nslice a\ninterior\tx\n"),
            "a decomposition line holds a carriage return or a tab, or ends in a space (line=4)",
        ),
        (
            &format!("om-decomposition v1\n{base}\nslice a \n"),
            "a decomposition line holds a carriage return or a tab, or ends in a space (line=3)",
        ),
        (
            &format!("om-decomposition v1\n{base}\r\n"),
            "a decomposition line holds a carriage return or a tab, or ends in a space (line=2)",
        ),
        (
            &format!("om-decomposition v1\n{base}\ninterior x\n"),
            "a rule comes before any slice (line=3, kind=interior)",
        ),
        (
            "om-decomposition v1\nslice a\n",
            "a slice comes before the base (line=2)",
        ),
        (
            &format!("om-decomposition v1\n{base}\n{base}\n"),
            "a decomposition states its base twice, or after a slice (line=3)",
        ),
        (
            "om-decomposition v1\nbase 00\n",
            "a base is not 64 lowercase hex digits (line=2)",
        ),
        (
            &format!("om-decomposition v1\n{base}\nslice a/b\n"),
            "a slice name is not 1 to 64 bytes of [A-Za-z0-9_-] (line=3, name=\"a/b\")",
        ),
        (
            &format!("om-decomposition v1\n{base}\nslice a\nslice a\n"),
            "a slice name is used twice (line=4, name=\"a\")",
        ),
        (
            &format!("om-decomposition v1\n{base}\nslice a\ninterior x\ninterior x\n"),
            "a rule is stated twice in one list (line=5, kind=interior, rule=\"x\")",
        ),
        (
            &format!("om-decomposition v1\n{base}\nslice a\nnew src\n"),
            "a new rule is not a directory prefix ending in '/' (line=4, rule=\"src\")",
        ),
        (
            &format!("om-decomposition v1\n{base}\nslice a\ninterior ../x\n"),
            "a slice rule is not a canonical workspace path, or that path followed by one '/' (line=4, rule=\"../x\")",
        ),
        (
            &format!("om-decomposition v1\n{base}\nslice a\ninterior src//\n"),
            "a slice rule is not a canonical workspace path, or that path followed by one '/' (line=4, rule=\"src//\")",
        ),
        (
            &format!("om-decomposition v1\n{base}\n"),
            "a decomposition states no slice (slices=0)",
        ),
        ("om-decomposition v1\n# only a comment\n", "a decomposition states no base (base=none)"),
    ];
    for (text, want) in cases {
        let got = Decomposition::parse(text.as_bytes())
            .unwrap_err()
            .to_string();
        assert_eq!(got, format!("harness.slice: {want}"), "{text:?}");
    }
}

/// The manifest text round trips and refuses anything else by line.
#[test]
fn the_manifest_text_round_trips_and_refuses_by_line() {
    let base = manifest_of(&mut base_files());
    let text = base.text();
    assert!(text.starts_with(&format!(
        "om-manifest v1\nworkspace ws\ncommit {}\nfile {} {} ledger.md\n",
        "ab".repeat(20),
        sha256(LEDGER.as_bytes()),
        key_of("ledger.md", LEDGER)
    )));
    assert_eq!(Manifest::parse(text.as_bytes()).unwrap(), base);
    assert_eq!(base.digest(), sha256(text.as_bytes()));
    // A repository of SHA-256 object names, as this one is.
    let long = Manifest::build(&mut base_files(), b"ws", &[0xab; 32], &[]).unwrap();
    assert_eq!(Manifest::parse(long.text().as_bytes()).unwrap(), long);
    let lines: Vec<&str> = text.lines().collect();
    let swapped = [lines[0], lines[1], lines[2], lines[4], lines[3]].join("\n") + "\n";
    let cases = [
        (
            text.trim_end().to_string(),
            "a manifest does not end in a line feed (last_line)",
        ),
        (
            text.replacen("om-manifest v1", "om-manifest v2", 1),
            "a manifest does not begin with its header line (line=1)",
        ),
        (
            text.replacen("workspace ws", "workspace w s", 1),
            "a manifest's second line is not `workspace <name>` (line=2)",
        ),
        (
            text.replacen("commit ab", "commit AB", 1),
            "a manifest's third line is not `commit <40 or 64 lowercase hex digits>` (line=3)",
        ),
        (
            swapped,
            "a manifest's paths are not strictly ascending (line=5)",
        ),
        (
            text.clone() + "files x\n",
            "a manifest line is not `file <content> <key> <path>` (line=9)",
        ),
        (
            text.clone() + "file 00 11 x\n",
            "a manifest line's digests are not 64 lowercase hex digits each (line=9)",
        ),
        (
            format!("{text}file {} {} ../x\n", "0".repeat(64), "1".repeat(64)),
            "a manifest path is not canonical or holds a control byte (line=9)",
        ),
    ];
    for (bad, want) in cases {
        let got = Manifest::parse(bad.as_bytes()).unwrap_err().to_string();
        assert_eq!(got, format!("harness.slice: {want}"));
    }
}

// ------------------------------------------------------------------ H-SL-3

/// H-SL-3: a submission that changes, adds or deletes anything outside its
/// interior is refused naming each path and what happened to it; one that
/// changes only its interior and adds under `new` passes with its change
/// set. A `new` prefix allows additions only.
#[test]
fn h_sl_3_a_submission_outside_its_interior_is_refused_naming_it() {
    let base = manifest_of(&mut base_files());
    let d = decomposition(
        &base,
        "slice alpha\ninterior src/a.rs\nnew src/gen/\nboundary ledger.md\nslice beta\ninterior tests/\n",
    );
    let alpha = d.slice(b"alpha").unwrap();
    let edited = |changes: &[(&str, Option<&str>)]| -> Manifest {
        let mut files: Vec<(String, String)> = [
            ("ledger.md", LEDGER),
            ("src/a.rs", A_RS),
            ("src/b.rs", B_RS),
            ("src/gen/x.rs", X_RS),
            ("tests/a.rs", T_RS),
        ]
        .iter()
        .map(|(p, t)| (p.to_string(), t.to_string()))
        .collect();
        for (path, text) in changes {
            files.retain(|(p, _)| p != path);
            if let Some(t) = text {
                files.push((path.to_string(), t.to_string()));
            }
        }
        let refs: Vec<(&str, &str)> = files
            .iter()
            .map(|(p, t)| (p.as_str(), t.as_str()))
            .collect();
        manifest_of(&mut Files::new(&refs))
    };
    let outside = [
        (
            vec![("ledger.md", Some("# ledger\n- mine\n"))],
            "changed ledger.md",
        ),
        (vec![("docs/new.md", Some("new\n"))], "added docs/new.md"),
        (vec![("tests/a.rs", None)], "deleted tests/a.rs"),
        (
            vec![("src/gen/x.rs", Some("changed\n"))],
            "changed src/gen/x.rs",
        ),
        (
            vec![
                ("ledger.md", Some("# ledger\n- mine\n")),
                ("docs/new.md", Some("new\n")),
                ("src/a.rs", Some("ok\n")),
                ("tests/a.rs", None),
            ],
            "added docs/new.md, changed ledger.md, deleted tests/a.rs",
        ),
    ];
    for (changes, named) in outside {
        let e = submission_check(&base, alpha, &edited(&changes))
            .unwrap_err()
            .to_string();
        assert_eq!(
            e,
            format!("harness.slice: a submission changes paths outside its slice's interior (slice=\"alpha\", outside=[{named}])")
        );
    }
    let inside = edited(&[
        ("src/a.rs", Some("pub fn a() -> u32 {\n    2\n}\n")),
        ("src/gen/y.rs", Some("pub fn y() {}\n")),
    ]);
    let set = submission_check(&base, alpha, &inside).unwrap();
    assert_eq!(set.slice, b"alpha");
    let kinds: Vec<(&[u8], ChangeKind)> = set
        .changes
        .iter()
        .map(|c| (c.path.as_slice(), c.kind))
        .collect();
    assert_eq!(
        kinds,
        [
            (&b"src/a.rs"[..], ChangeKind::Changed),
            (&b"src/gen/y.rs"[..], ChangeKind::Added)
        ]
    );
    assert_eq!(set.changes[0].old, Some(key_of("src/a.rs", A_RS)));
    assert_eq!(set.changes[1].old, None);
    // Nothing changed: an empty change set.
    assert!(submission_check(&base, alpha, &base)
        .unwrap()
        .changes
        .is_empty());
    // A submission at another commit is refused.
    let mut moved = base.clone();
    moved.commit = vec![0xcd; 20];
    let e = submission_check(&base, alpha, &moved)
        .unwrap_err()
        .to_string();
    assert!(
        e.starts_with("harness.slice: a submission names another workspace or commit than the base (slice=\"alpha\""),
        "{e}"
    );
}

// ------------------------------------------------------------------ H-SL-4

/// H-SL-4 (the in-memory half): the merge takes each path from its owner,
/// names exactly the seams whose path moved, and refuses a failing
/// submission, an unknown slice and a slice submitting twice.
#[test]
fn h_sl_4_the_merge_takes_each_path_from_its_owner_and_names_moved_seams() {
    let base = manifest_of(&mut base_files());
    let d = decomposition(
        &base,
        "slice alpha\ninterior src/a.rs\nboundary src/b.rs\nboundary tests/a.rs\nslice beta\ninterior src/b.rs\nboundary src/a.rs\nslice gamma\ninterior tests/\nnew docs/\n",
    );
    let alpha = manifest_of(&mut Files::new(&[
        ("ledger.md", LEDGER),
        ("src/a.rs", "pub fn a() {}\n"),
        ("src/b.rs", B_RS),
        ("src/gen/x.rs", X_RS),
        ("tests/a.rs", T_RS),
    ]));
    let gamma = manifest_of(&mut Files::new(&[
        ("docs/plan.md", "plan\n"),
        ("ledger.md", LEDGER),
        ("src/a.rs", A_RS),
        ("src/b.rs", B_RS),
        ("src/gen/x.rs", X_RS),
    ]));
    let merged = merge(
        &d,
        &base,
        &[
            (b"gamma".to_vec(), gamma.clone()),
            (b"alpha".to_vec(), alpha.clone()),
        ],
    )
    .unwrap();
    let paths: Vec<&[u8]> = merged
        .manifest
        .entries
        .iter()
        .map(|e| e.path.as_slice())
        .collect();
    assert_eq!(
        paths,
        [
            &b"docs/plan.md"[..],
            b"ledger.md",
            b"src/a.rs",
            b"src/b.rs",
            b"src/gen/x.rs"
        ]
    );
    assert_eq!(merged.manifest.get(b"src/a.rs"), alpha.get(b"src/a.rs"));
    assert_eq!(
        merged.manifest.get(b"docs/plan.md"),
        gamma.get(b"docs/plan.md")
    );
    assert_eq!(merged.manifest.get(b"src/b.rs"), base.get(b"src/b.rs"));
    assert_eq!(merged.digest, merged.manifest.digest());
    // Two seams moved: alpha's src/a.rs read by beta, and gamma's deleted
    // tests/a.rs read by alpha; beta's src/b.rs read by alpha did not.
    type Moved<'a> = (&'a [u8], &'a [u8], &'a [u8], Option<Digest32>);
    let moved: Vec<Moved> = merged
        .moved
        .iter()
        .map(|m| {
            (
                m.owner.as_slice(),
                m.reader.as_slice(),
                m.path.as_slice(),
                m.new,
            )
        })
        .collect();
    assert_eq!(
        moved,
        [
            (
                &b"alpha"[..],
                &b"beta"[..],
                &b"src/a.rs"[..],
                alpha.get(b"src/a.rs").map(|e| e.key)
            ),
            (&b"gamma"[..], &b"alpha"[..], &b"tests/a.rs"[..], None),
        ]
    );
    assert_eq!(merged.moved[0].old, key_of("src/a.rs", A_RS));
    assert_eq!(merged.changes.len(), 2);
    assert_eq!(merged.changes[0].slice, b"alpha");
    // Nothing submitted: the base again, no seam moved.
    let none = merge(&d, &base, &[]).unwrap();
    assert_eq!(none.manifest, base);
    assert!(none.moved.is_empty());
    for (subs, want) in [
        (
            vec![(b"delta".to_vec(), base.clone())],
            "harness.slice: a submission names no slice of the decomposition (slice=\"delta\")".to_string(),
        ),
        (
            vec![(b"alpha".to_vec(), alpha.clone()), (b"alpha".to_vec(), alpha.clone())],
            "harness.slice: a slice submits twice (slice=\"alpha\")".to_string(),
        ),
        (
            vec![(b"beta".to_vec(), alpha.clone())],
            "harness.slice: a submission changes paths outside its slice's interior (slice=\"beta\", outside=[changed src/a.rs])".to_string(),
        ),
    ] {
        assert_eq!(merge(&d, &base, &subs).unwrap_err().to_string(), want);
    }
}

// ------------------------------------------------------------------ H-SL-5

/// The run's workspace: two slice files, one outside the slice, one
/// excluded, and its decomposition (alpha owns src/a.rs and reads src/b.rs,
/// which beta owns).
pub(super) fn sliced_workspace() -> (Files, SliceRef, Vec<Exclusion>) {
    let exclusions = vec![Exclusion::Name(b".env".to_vec())];
    let mut files = Files::new(&[
        (".env", "SECRET=1\n"),
        ("lib/c.rs", C_RS),
        ("src/a.rs", A_RS),
        ("src/b.rs", B_RS),
    ]);
    let base = Manifest::build(&mut files, b"ws", &COMMIT, &exclusions).unwrap();
    assert!(
        base.get(b".env").is_none(),
        "an excluded file is never listed"
    );
    let d = decomposition(
        &base,
        "slice alpha\ninterior src/a.rs\nboundary src/b.rs\nslice beta\ninterior src/b.rs\ninterior lib/\n",
    );
    let dispatch = dispatch_check(&d, &base).unwrap();
    let slice = dispatch.slice(b"alpha").unwrap().slice_ref();
    files.asked.clear();
    (files, slice, exclusions)
}

pub(super) fn sliced_plan(slice: SliceRef, exclusions: Vec<Exclusion>) -> LoopPlan {
    let mut p = with_work(with_reset(parts(), 500, 100, 3), Some(DEPTH_2));
    p.policy.workspace.as_mut().unwrap().exclusions = exclusions;
    p.policy.slice = Some(slice);
    plan(p)
}

fn sliced_run(rig: &mut Rig) -> (LoopPlan, LoopRun, HandBuilt, Files) {
    let (mut files, slice, exclusions) = sliced_workspace();
    let plan = sliced_plan(slice, exclusions);
    let ka = key_of("src/a.rs", A_RS);
    let mut model = HandBuilt::replies(vec![
        calling(vec![
            read("r1", "src/a.rs"),
            read("r2", "src/b.rs"),
            read("r3", "lib/c.rs"),
            read("r4", ".env"),
            read("r5", "src/../lib/c.rs"),
        ]),
        big(vec![read("r6", "src/a.rs")]),
        calling(vec![restate("s1", GOAL, "", "")]),
        calling(vec![walk("w1", &format!("file:{ka}"), "read")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run_ws(rig, &plan, &mut model, &mut files, None, None);
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    (plan, run, model, files)
}

fn refusals(run: &LoopRun) -> Vec<PathFault> {
    run.log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Turn(t) => Some(t.calls.clone()),
            _ => None,
        })
        .flatten()
        .filter_map(|c| match c.disposition {
            Disposition::Refused(CallRefusal::PathRefused(f)) => Some(f),
            _ => None,
        })
        .collect()
}

/// H-SL-5: in a run with a slice, a read outside the slice is a receipted
/// refusal and the workspace is not asked; an excluded read is refused
/// first, and a `..` before both; the files handed in at the reset are the
/// slice's; every file node of the graph carries its role and the walk and
/// the report mark it; the facts and the report name the slice; and the
/// run replays with no workspace.
#[test]
fn h_sl_5_a_sliced_run_reads_and_pins_only_its_slice() {
    let mut rig = Rig::new("ctx3-sliced");
    let (plan, run, model, mut files) = sliced_run(&mut rig);
    assert_eq!(&plan.encode()[12..14], &[7, 0]);
    assert_eq!(LoopPlan::decode(&plan.encode()).unwrap(), plan);
    assert_eq!(
        files.asked,
        [
            b"src/a.rs".to_vec(),
            b"src/b.rs".to_vec(),
            b"src/a.rs".to_vec()
        ]
    );
    assert_eq!(
        refusals(&run),
        [
            PathFault::OutOfSlice,
            PathFault::Excluded,
            PathFault::DotDot
        ]
    );
    assert_eq!(
        shown_in(&model, 1, "r3"),
        "refused: cannot read lib/c.rs: the path is outside this run's slice: read only its interior and boundary paths"
    );
    let (ka, kb) = (key_of("src/a.rs", A_RS), key_of("src/b.rs", B_RS));
    let handed = handed_of(&run);
    assert_eq!(handed.len(), 1);
    assert_eq!(handed[0].1.handed, [ka, kb]);
    assert!(handed[0].1.cut.is_empty());

    let g = graph::build(&run.log, &plan, &rig.store).unwrap();
    assert!(g.sliced);
    assert!(g.encode().starts_with(b"om-work-graph\x02\x00"));
    let mut roles: Vec<(Vec<u8>, Option<SliceRole>)> = g
        .nodes
        .iter()
        .filter_map(|n| n.file.as_ref())
        .map(|f| (f.path.clone(), f.role))
        .collect();
    roles.sort();
    assert_eq!(
        roles,
        [
            (b"src/a.rs".to_vec(), Some(SliceRole::Interior)),
            (b"src/b.rs".to_vec(), Some(SliceRole::Boundary)),
        ]
    );
    assert_eq!(g.shown(&Node::File(ka)), format!("file:{ka} [interior]"));
    assert_eq!(g.shown(&Node::File(kb)), format!("file:{kb} [boundary]"));
    assert!(shown_in(&model, 4, "w1").contains(&format!("of file:{ka} [interior]")));

    let f = facts(&run.log, &plan, &rig.store).unwrap();
    let slice = plan.parts().policy.slice.clone().unwrap();
    assert_eq!(
        f.slice,
        Some(SliceFact {
            name: b"alpha".to_vec(),
            decomposition: slice.decomposition,
            slice: slice.slice,
            interior: vec![b"src/a.rs".to_vec()],
            boundary: vec![b"src/b.rs".to_vec()],
            new: Vec::new(),
        })
    );
    assert!(f.encode().starts_with(b"om-sitrep-facts\x04\x00"));
    let report = render(&f, 1 << 20).unwrap().text;
    assert!(
        report.contains(&format!(
            "== slice \"alpha\" (decomposition sha256={}, slice sha256={}): read only its interior (yours to change) and boundary (read only) paths\n  interior \"src/a.rs\"\n  boundary \"src/b.rs\"\n",
            slice.decomposition, slice.slice
        )),
        "{report}"
    );
    // The report the reset injected names the slice.
    let injected = model.requests[3].messages.iter().any(|m| match m {
        Message::Notice { text, .. } => {
            String::from_utf8_lossy(text).contains("== slice \"alpha\"")
        }
        _ => false,
    });
    assert!(injected);
    // Replay asks no workspace.
    replays(&mut rig, &plan, &run);
    misses_every_file(&rig, &plan, &run);
    let again = replay_loop(&plan, &run.log, &rig.store).unwrap();
    assert_eq!(again.log.head(), run.log.head());
    files.files_cleared();
    let again = replay_loop(&plan, &run.log, &rig.store).unwrap();
    assert_eq!(again.log.encode(), run.log.encode());
}

/// H-SL-5 and H-SL-6: the facts recheck each path refusal the loop made
/// before the workspace against the plan: a record that says a slice
/// refusal where the plan gives an exclusion, or the reverse, is refused.
#[test]
fn h_sl_5_a_forged_scope_refusal_is_refused_by_the_facts() {
    let mut rig = Rig::new("ctx3-forged");
    let (plan, run, _, _) = sliced_run(&mut rig);
    let kinds = kinds_of(&run.log);
    let at = kinds
        .iter()
        .position(|k| matches!(k, EntryKind::Turn(t) if t.calls.len() == 5))
        .unwrap();
    for (call, forged) in [(2, PathFault::Excluded), (3, PathFault::OutOfSlice)] {
        let mut altered = kinds.clone();
        let EntryKind::Turn(t) = &mut altered[at] else {
            unreachable!()
        };
        t.calls[call].disposition = Disposition::Refused(CallRefusal::PathRefused(forged));
        let (bytes, head) = rechain(&run.log, &altered);
        let forged_log = LoopLog::decode_verified(&bytes, head).unwrap();
        let e = facts(&forged_log, &plan, &rig.store)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("a path refusal the loop makes before the workspace is not the refusal of the reply's path"),
            "{call}: {e}"
        );
    }
}

// ------------------------------------------------------------------ H-SL-6

/// H-SL-6: excluded paths, default and declared, are refused before the
/// port is asked, never pinned, and never listed in a manifest; the
/// matching rule is exact per component.
#[test]
fn h_sl_6_excluded_paths_are_refused_before_the_port_and_never_listed() {
    let mut rig = Rig::new("ctx3-excluded");
    let mut exclusions = Exclusion::defaults();
    exclusions.push(Exclusion::Path(b"secrets".to_vec()));
    exclusions.sort();
    let mut p = with_work(with_reset(parts(), 500, 100, 3), Some(DEPTH_2));
    p.policy.workspace.as_mut().unwrap().exclusions = exclusions.clone();
    let plan = plan(p);
    let mut files = Files::new(&[
        (".env.local", "X=1\n"),
        ("a/.git/HEAD", "ref\n"),
        ("certs/server.pem", "pem\n"),
        ("deploy.key", "key\n"),
        ("home/.ssh/id_ed25519.pub", "pub\n"),
        ("secrets/token.txt", "t\n"),
        ("secrets.txt", "not excluded\n"),
        ("src/a.rs", A_RS),
    ]);
    let listed = Manifest::build(&mut files, b"ws", &COMMIT, &exclusions).unwrap();
    let paths: Vec<&[u8]> = listed.entries.iter().map(|e| e.path.as_slice()).collect();
    assert_eq!(paths, [&b"secrets.txt"[..], b"src/a.rs"]);
    // A port that lists what it was told to leave out is refused, naming
    // the first excluded path it listed.
    let e = Manifest::build(&mut ListsAll(&mut files), b"ws", &COMMIT, &exclusions).unwrap_err();
    assert_eq!(
        e.to_string(),
        "harness.slice: the workspace listed an excluded path (path=\".env.local\")"
    );
    files.asked.clear();
    let excluded = [
        ".env.local",
        "a/.git/HEAD",
        "certs/server.pem",
        "deploy.key",
        "home/.ssh/id_ed25519.pub",
        "secrets/token.txt",
        "secrets",
    ];
    let mut calls: Vec<_> = excluded
        .iter()
        .enumerate()
        .map(|(i, p)| read(&format!("x{i}"), p))
        .collect();
    calls.push(read("ok", "src/a.rs"));
    let mut model = HandBuilt::replies(vec![
        big(calls),
        calling(vec![restate("s1", GOAL, "", "")]),
        calling(vec![finish("f1", "done")]),
    ]);
    let run = run_ws(&mut rig, &plan, &mut model, &mut files, None, None);
    assert_eq!(run.outcome, LoopOutcome::Finished, "{:?}", run.faults);
    assert_eq!(files.asked, [b"src/a.rs".to_vec()]);
    assert_eq!(refusals(&run), vec![PathFault::Excluded; excluded.len()]);
    assert_eq!(handed_of(&run)[0].1.handed, [key_of("src/a.rs", A_RS)]);
    replays(&mut rig, &plan, &run);

    // The rule, exactly.
    let name = Exclusion::Name(b".git".to_vec());
    for (path, hit) in [
        (&b".git"[..], true),
        (b".git/config", true),
        (b"a/.git/HEAD", true),
        (b"a.git", false),
        (b".gitignore", false),
        (b"a/b.git/x", false),
    ] {
        assert_eq!(name.matches(path), hit, "{}", String::from_utf8_lossy(path));
    }
    let path = Exclusion::Path(b"secrets".to_vec());
    for (p, hit) in [
        (&b"secrets"[..], true),
        (b"secrets/a", true),
        (b"secrets.txt", false),
        (b"a/secrets", false),
    ] {
        assert_eq!(path.matches(p), hit, "{}", String::from_utf8_lossy(p));
    }
    let suffix = Exclusion::NameSuffix(b".pem".to_vec());
    assert!(suffix.matches(b"a/b.pem"));
    assert!(suffix.matches(b"x.pem/y"));
    assert!(!suffix.matches(b"a.pem.txt"));
    let prefix = Exclusion::NamePrefix(b"id_rsa".to_vec());
    assert!(prefix.matches(b"k/id_rsa.pub"));
    assert!(!prefix.matches(b"k/my_id_rsa"));
    assert_eq!(
        Exclusion::defaults()
            .iter()
            .map(|e| e.text())
            .collect::<Vec<_>>(),
        [
            "name:.aws",
            "name:.env",
            "name:.git",
            "name:.netrc",
            "name:.npmrc",
            "name:.ssh",
            "name-prefix:.env.",
            "name-prefix:id_ed25519",
            "name-prefix:id_rsa",
            "name-suffix:.key",
            "name-suffix:.pem",
        ]
    );
}

/// The plan checker refuses a malformed exclusion or slice, naming it.
#[test]
fn a_malformed_exclusion_or_slice_is_refused_naming_it() {
    let (_, slice, _) = sliced_workspace();
    let good = || {
        let mut p = with_work(parts(), None);
        p.policy.workspace.as_mut().unwrap().exclusions = vec![Exclusion::Name(b".env".to_vec())];
        p.policy.slice = Some(slice.clone());
        p
    };
    assert!(LoopPlan::new(good()).is_ok());
    type Break = Box<dyn Fn(&mut om_harness::ir::harness_loop::LoopPlanParts)>;
    let cases: Vec<(&str, Break)> = vec![
        (
            "an excluded path is not a canonical workspace path",
            Box::new(|p| {
                p.policy.workspace.as_mut().unwrap().exclusions =
                    vec![Exclusion::Path(b"a/".to_vec())]
            }),
        ),
        (
            "an excluded name is '.' or '..'",
            Box::new(|p| {
                p.policy.workspace.as_mut().unwrap().exclusions =
                    vec![Exclusion::Name(b"..".to_vec())]
            }),
        ),
        (
            "an excluded name is empty",
            Box::new(|p| {
                p.policy.workspace.as_mut().unwrap().exclusions =
                    vec![Exclusion::NameSuffix(b"a/b".to_vec())]
            }),
        ),
        (
            "the exclusions are not strictly ascending",
            Box::new(|p| {
                p.policy.workspace.as_mut().unwrap().exclusions = vec![
                    Exclusion::Name(b"b".to_vec()),
                    Exclusion::Name(b"a".to_vec()),
                ]
            }),
        ),
        (
            "a slice needs a workspace",
            Box::new(|p| {
                p.policy.workspace = None;
                p.tools.retain(|t| t.offer.name != b"file_read");
            }),
        ),
        (
            "a slice name is not 1 to 64 bytes",
            Box::new(|p| p.policy.slice.as_mut().unwrap().name = b"a b".to_vec()),
        ),
        (
            "a new rule is not a directory prefix",
            Box::new(|p| p.policy.slice.as_mut().unwrap().new = vec![b"src".to_vec()]),
        ),
        (
            "the slice rules are not strictly ascending",
            Box::new(|p| {
                p.policy.slice.as_mut().unwrap().interior =
                    vec![b"src/b.rs".to_vec(), b"src/a.rs".to_vec()]
            }),
        ),
        (
            "a path is both interior and boundary in one slice",
            Box::new(|p| p.policy.slice.as_mut().unwrap().boundary = vec![b"src/".to_vec()]),
        ),
    ];
    for (want, breaker) in cases {
        let mut p = good();
        breaker(&mut p);
        let e = LoopPlan::new(p).unwrap_err().to_string();
        assert!(e.contains(want), "{want}: {e}");
    }
}
