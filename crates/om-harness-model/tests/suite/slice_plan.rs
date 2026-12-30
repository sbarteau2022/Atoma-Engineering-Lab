//! `om-loop slice plan` (packet PLAN-L) as the program it is: a small cargo
//! workspace the test writes is cut into allocations of at most N lines,
//! the decomposition it writes passes `slice check`, a submission inside an
//! allocation's lines is taken and one outside them (a kept line) refused,
//! and each refusal of the planner names its cause.
//!
//! Provenance: written in this repository (packet PLAN-L, 2026-12-25). No
//! code from other repositories; every file below is written by the test.

use super::common::om_loop_args as om_loop;
use super::common::*;
use std::path::{Path, PathBuf};

/// 1 `use` line, a blank, then an `impl` block of three methods: 20 lines.
const BIG_RS: &str = "\
use crate::small::Small;

impl Small {
    pub fn one(&self) -> u32 {
        let a = 1;
        let b = 2;
        a + b
    }

    pub fn two(&self) -> u32 {
        let a = 3;
        a * 2
    }

    pub fn three(&self) -> u32 {
        let a = 4;
        a * 3
    }
}
";

const SMALL_RS: &str = "pub struct Small;\n";

fn repo(dir: &TempDir, name: &str, big: &str) -> PathBuf {
    let root = dir.path().join(name);
    write(
        &root,
        "Cargo.toml",
        "[workspace]\nmembers = [\"k\"]\nresolver = \"2\"\n",
    );
    write(
        &root,
        "k/Cargo.toml",
        "[package]\nname = \"k\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write(&root, "k/src/lib.rs", "pub mod big;\npub mod small;\n");
    write(&root, "k/src/small.rs", SMALL_RS);
    write(&root, "k/src/big.rs", big);
    write(&root, "notes.md", "# notes\n");
    root
}

fn plan_args<'a>(root: &'a Path, extra: &[&'a str]) -> Vec<&'a str> {
    let mut v = vec![
        "slice",
        "plan",
        "--workspace",
        s(root),
        "--workspace-commit",
        COMMIT,
    ];
    v.extend_from_slice(extra);
    v
}

fn manifest(root: &Path, out: &Path) {
    ok_stdout(&om_loop(&[
        "manifest",
        "--workspace",
        s(root),
        "--workspace-commit",
        COMMIT,
        s(out),
    ]));
}

/// The area `k/src/` at 6 lines an allocation: `big.rs` (19 lines) is cut
/// into its three methods (the `impl` block is 17 lines, so it is cut
/// again), the two small files stay whole, `notes.md` is outside the area,
/// and the `use` line and the `impl` header are kept by no one.
#[test]
fn an_area_is_cut_into_allocations_the_checks_take() {
    let dir = TempDir::new("plan-cut");
    let root = repo(&dir, "base", BIG_RS);
    let decomp = dir.path().join("plan.decomp");
    let base = dir.path().join("base.manifest");
    let out = ok_stdout(&om_loop(&plan_args(
        &root,
        &[
            "--max-lines",
            "6",
            "--area",
            "k/src/",
            "--manifest-out",
            s(&base),
            s(&decomp),
        ],
    )));
    assert!(
        out.contains("files=3 allocations=4 allocated_lines=16 kept_lines=6\n"),
        "{out}"
    );
    assert!(
        out.contains("slice s01 lines=5\n  k/src/big.rs L4-8 items=1 lines=5\n    k/src/big.rs::<impl Small>::one L4-8\n"),
        "{out}"
    );
    assert!(
        out.contains("slice s02 lines=4\n  k/src/big.rs L10-13 items=1 lines=4\n"),
        "{out}"
    );
    assert!(
        out.contains("slice s03 lines=6\n  k/src/big.rs L15-18 items=1 lines=4\n")
            && out.contains("slice s04 lines=1\n  k/src/small.rs L1-1 items=1 lines=1\n"),
        "{out}"
    );
    assert!(out.contains("kept k/src/big.rs lines=6\n"), "{out}");
    assert!(!out.contains("notes.md"), "{out}");
    let text = std::fs::read_to_string(&decomp).unwrap();
    assert!(text.starts_with("om-decomposition v2\n"), "{text}");
    assert!(
        text.contains("interior-symbol k/src/big.rs::<impl Small>::two\n"),
        "{text}"
    );
    assert!(text.contains("interior k/src/small.rs\n"), "{text}");

    // The same bytes in, the same bytes out.
    let again = dir.path().join("again.decomp");
    let out2 = ok_stdout(&om_loop(&plan_args(
        &root,
        &["--max-lines", "6", "--area", "k/src/", s(&again)],
    )));
    assert_eq!(text, std::fs::read_to_string(&again).unwrap());
    assert_eq!(out, out2);

    // The decomposition is the one the dispatch check takes.
    let check = ok_stdout(&om_loop(&[
        "slice",
        "check",
        s(&decomp),
        s(&base),
        "--workspace",
        s(&root),
    ]));
    assert!(check.contains("slices 4\n"), "{check}");

    // A change inside `two`'s lines is taken from the allocation that owns it.
    let inside = repo(&dir, "inside", &BIG_RS.replace("a * 2", "a * 20"));
    let inside_m = dir.path().join("inside.manifest");
    manifest(&inside, &inside_m);
    let taken = ok_stdout(&om_loop(&[
        "slice",
        "submit",
        s(&decomp),
        s(&base),
        "s02",
        s(&inside_m),
        "--workspace",
        s(&root),
        "--submitted-workspace",
        s(&inside),
    ]));
    assert!(taken.contains("slice s02 changes=1\n"), "{taken}");

    // The same change from another allocation, and a change to a kept
    // line, are refused.
    refused(
        &om_loop(&[
            "slice",
            "submit",
            s(&decomp),
            s(&base),
            "s01",
            s(&inside_m),
            "--workspace",
            s(&root),
            "--submitted-workspace",
            s(&inside),
        ]),
        1,
    );
    let kept = repo(
        &dir,
        "kept",
        &BIG_RS.replace(
            "use crate::small::Small;",
            "use crate::small::Small as Small;",
        ),
    );
    let kept_m = dir.path().join("kept.manifest");
    manifest(&kept, &kept_m);
    refused(
        &om_loop(&[
            "slice",
            "submit",
            s(&decomp),
            s(&base),
            "s01",
            s(&kept_m),
            "--workspace",
            s(&root),
            "--submitted-workspace",
            s(&kept),
        ]),
        1,
    );
}

/// With a budget every file fits, each file is a whole-file unit and the
/// decomposition is version 1.
#[test]
fn files_that_fit_stay_whole() {
    let dir = TempDir::new("plan-whole");
    let root = repo(&dir, "base", BIG_RS);
    let decomp = dir.path().join("plan.decomp");
    let out = ok_stdout(&om_loop(&plan_args(
        &root,
        &["--max-lines", "1000", "--prefix", "agent-", s(&decomp)],
    )));
    assert!(out.contains("allocations=1 "), "{out}");
    assert!(out.contains("slice agent-01 lines="), "{out}");
    let text = std::fs::read_to_string(&decomp).unwrap();
    assert!(text.starts_with("om-decomposition v1\n"), "{text}");
    assert!(!text.contains("interior-symbol"), "{text}");
    assert!(
        text.contains("interior k/src/big.rs\n") && text.contains("interior notes.md\n"),
        "{text}"
    );
}

/// A file with nothing to cut is one unit over the budget, and marked.
#[test]
fn a_unit_that_cannot_be_cut_is_marked_over() {
    let dir = TempDir::new("plan-over");
    let root = repo(&dir, "base", BIG_RS);
    write(&root, "notes.md", "# notes\n\na\nb\nc\nd\ne\n");
    let decomp = dir.path().join("plan.decomp");
    let out = ok_stdout(&om_loop(&plan_args(
        &root,
        &["--max-lines", "4", "--area", "notes.md", s(&decomp)],
    )));
    assert!(out.contains("slice s01 lines=7 over\n"), "{out}");
}

/// Each refusal names its cause, and nothing is written.
#[test]
fn the_planner_refuses_by_name() {
    let dir = TempDir::new("plan-refuse");
    let root = repo(&dir, "base", BIG_RS);
    let decomp = dir.path().join("plan.decomp");
    let e = refused(
        &om_loop(&plan_args(&root, &["--max-lines", "0", s(&decomp)])),
        1,
    );
    assert!(e.contains("--max-lines must be 1 to"), "{e}");
    let e = refused(
        &om_loop(&plan_args(
            &root,
            &["--max-lines", "6", "--area", "none/", s(&decomp)],
        )),
        1,
    );
    assert!(
        e.contains("--area \"none/\" matches no file of the workspace"),
        "{e}"
    );
    let e = refused(
        &om_loop(&plan_args(
            &root,
            &[
                "--max-lines",
                "6",
                "--area",
                "k/src/",
                "--max-slices",
                "3",
                s(&decomp),
            ],
        )),
        1,
    );
    assert!(
        e.contains("the area needs 4 allocations of at most 6 lines, more than --max-slices 3"),
        "{e}"
    );
    let long = "p".repeat(49);
    for (extra, code, words) in [
        (&["--prefix", "a b"][..], 1, "--prefix must be"),
        (&["--prefix", ""], 1, "--prefix must be"),
        (&["--prefix", &long], 1, "--prefix must be"),
        (
            &["--prefix", "a", "--prefix", "b"],
            2,
            "--prefix is given twice",
        ),
    ] {
        let args = [&["--max-lines", "6"], extra, &[s(&decomp)]].concat();
        let e = refused(&om_loop(&plan_args(&root, &args)), code);
        assert!(e.contains(words), "{extra:?}: {e}");
    }
    assert!(!decomp.exists());
    refused(&om_loop(&plan_args(&root, &[s(&decomp)])), 2);
}
