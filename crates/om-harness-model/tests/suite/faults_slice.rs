//! `om-loop slice`: the planner's bounds and the arguments each verb takes.
//!
//! Provenance: written in this repository (2026-12-30), for planted faults
//! that no test noticed.

use super::common::*;
use om_harness::ir::harness_loop::MAX_EXCLUSIONS;
use std::process::{Command, Output};

const COMMIT: &str = "0a0b0c0d0a0b0c0d0a0b0c0d0a0b0c0d0a0b0c0d";

fn slice(args: &[&str]) -> Output {
    let mut c = Command::new(recorder_path());
    c.arg("slice").args(args).output().unwrap()
}

#[test]
fn a_verb_takes_each_argument_once_and_no_unknown_one() {
    let base = ["--workspace", "w", "--workspace-commit", COMMIT];
    for (verb, extra, code, says) in [
        (
            "manifest",
            &["--bogus", "out"][..],
            2,
            "unknown option --bogus",
        ),
        (
            "manifest",
            &["out", "more"],
            2,
            "one OUT file, got a second",
        ),
        ("plan", &["--bogus", "out"], 2, "unknown option --bogus"),
        ("plan", &["out", "more"], 2, "one OUT file, got a second"),
        (
            "plan",
            &["--max-lines", "1", "--max-lines", "2"],
            2,
            "--max-lines is given twice",
        ),
        (
            "plan",
            &["--max-slices", "1", "--max-slices", "2"],
            2,
            "--max-slices is given twice",
        ),
        (
            "plan",
            &["--manifest-out", "a", "--manifest-out", "b"],
            2,
            "--manifest-out is given twice",
        ),
    ] {
        let mut args = vec![verb];
        args.extend(base);
        args.extend(extra);
        let why = refused(
            &match verb {
                "plan" => slice(&args),
                _ => om_loop_args(&args),
            },
            code,
        );
        assert!(why.contains(says), "{verb} {extra:?}: {why}");
    }
    let why = refused(&slice(&["merge", "decomposition", "base"]), 2);
    assert!(why.contains("wrong number of arguments"), "{why}");
}

/// The plan of `source` alone, cut at `max` lines: what the planner says.
fn plan(dir: &TempDir, name: &str, source: &str, max: &str, prefix: &str) -> Output {
    let root = dir.path().join(name);
    let cargo = "[package]\nname = \"k\"\nversion = \"0.1.0\"\nedition = \"2021\"\n";
    write(&root, "Cargo.toml", cargo);
    write(&root, "src/lib.rs", source);
    let out = dir.path().join(format!("{name}.decomposition"));
    slice(&[
        "plan",
        "--workspace",
        s(&root),
        "--workspace-commit",
        COMMIT,
        "--area",
        "src/",
        "--max-lines",
        max,
        "--prefix",
        prefix,
        s(&out),
    ])
}

#[test]
fn the_planner_counts_lines_and_cuts_only_what_it_can_own() {
    let dir = TempDir::new("slice-bounds");
    let prefix = "p".repeat(48);
    // Five lines, the last one ended: five fit in five.
    let five = "pub fn a() {}\npub fn b() {}\npub fn c() {}\npub fn d() {}\npub fn e() {}\n";
    let said = ok_stdout(&plan(&dir, "five", five, "5", &prefix));
    assert!(said.contains("allocations=1 "), "{said}");
    assert!(said.contains(" lines=5\n"), "{said}");
    assert!(said.contains(" kept_lines=0\n"), "{said}");
    let most = ok_stdout(&plan(&dir, "most", five, "1000000", "s"));
    assert!(most.contains("allocations=1 "), "{most}");
    let why = refused(&plan(&dir, "past", five, "1000001", "s"), 1);
    assert!(why.contains("--max-lines must be 1 to 1000000"), "{why}");
    // A definition inside another is part of it.
    let nested = "pub struct A;\nimpl A {\n    pub fn b(&self) {}\n    pub fn c(&self) {}\n}\n";
    let cut = ok_stdout(&plan(&dir, "nested", nested, "2", "s"));
    // One definition longer than the budget, with nothing inside it, is one
    // unit over the budget and not dropped.
    let long = "pub fn a() {\n    let _ = 1;\n    let _ = 2;\n}\n";
    let whole = ok_stdout(&plan(&dir, "long", long, "2", "s"));
    assert!(whole.contains(" over\n"), "{whole}");
    assert!(cut.contains("allocations=2 allocated_lines=3 "), "{cut}");
    // A file's units in one allocation are one window, counted.
    assert!(
        cut.contains("\n  src/lib.rs L1-3 items=2 lines=2\n"),
        "{cut}"
    );
}

/// The options of a version 2 decomposition are given once, and not at all
/// to a decomposition of version 1.
#[test]
fn a_version_1_decomposition_takes_no_tree() {
    let dir = TempDir::new("slice-version");
    let root = dir.path().join("tree");
    write(
        &root,
        "Cargo.toml",
        "[package]\nname = \"a\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write(&root, "src/lib.rs", "pub fn a() {}\n");
    let manifest = dir.path().join("manifest");
    let decomposition = dir.path().join("plan.decomp");
    ok(&slice(&[
        "plan",
        "--workspace",
        s(&root),
        "--workspace-commit",
        COMMIT,
        "--max-lines",
        "1000",
        "--max-slices",
        "1",
        "--manifest-out",
        s(&manifest),
        s(&decomposition),
    ]));
    let text = std::fs::read_to_string(&decomposition).unwrap();
    assert!(text.starts_with("om-decomposition v1\n"), "{text}");
    let base = ["check", s(&decomposition), s(&manifest)];
    ok(&slice(&base));
    for flag in [
        "--workspace",
        "--submitted-workspace",
        "--spliced-out",
        "--seams-out",
    ] {
        let mut once = base.to_vec();
        once.extend([flag, "x"]);
        let why = refused(&slice(&once), 1);
        assert!(why.contains("belong to a version 2"), "{flag}: {why}");
        once.extend([flag, "y"]);
        let why = refused(&slice(&once), 2);
        assert!(why.contains("is given twice"), "{flag}: {why}");
    }
}

/// A manifest names no more exclusions than the plan's format holds.
#[test]
fn a_manifest_takes_no_more_exclusions_than_the_bound() {
    let dir = TempDir::new("manifest-exclusions");
    write(&dir.path().join("tree"), "a", "a\n");
    let tree = dir.path().join("tree");
    for over in 0..3 {
        let names: Vec<String> = (0..MAX_EXCLUSIONS + over)
            .map(|i| format!("x{i}"))
            .collect();
        let out = dir.path().join(format!("m{over}"));
        let mut args = vec![
            "manifest",
            "--workspace",
            s(&tree),
            "--workspace-commit",
            COMMIT,
            "--workspace-no-default-excludes",
        ];
        for n in &names {
            args.extend(["--workspace-exclude", n.as_str()]);
        }
        args.push(s(&out));
        let done = om_loop_args(&args);
        match over {
            0 => ok(&done),
            _ => {
                let why = refused(&done, 2);
                assert!(why.contains("workspace exclusions, got"), "{why}");
            }
        };
    }
}

/// A version 2 decomposition is read against its base tree: `check` and
/// `submit` take the trees they need, and no other verb's.
#[test]
fn a_version_2_decomposition_takes_the_trees_of_its_verb() {
    let dir = TempDir::new("slice-trees");
    let root = dir.path().join("tree");
    let cargo = "[package]\nname = \"k\"\nversion = \"0.1.0\"\nedition = \"2021\"\n";
    write(&root, "Cargo.toml", cargo);
    write(&root, "src/lib.rs", "pub fn a() {}\npub fn b() {}\n");
    let (manifest, decomposition) = (dir.path().join("m"), dir.path().join("d"));
    ok(&slice(&[
        "plan",
        "--workspace",
        s(&root),
        "--workspace-commit",
        COMMIT,
        "--area",
        "src/",
        "--max-lines",
        "1",
        "--manifest-out",
        s(&manifest),
        s(&decomposition),
    ]));
    let (d, m, tree) = (s(&decomposition), s(&manifest), s(&root));
    let other = s(dir.path());
    for (args, says) in [
        (vec!["check", d, m], "give --workspace DIR"),
        // Said before what another verb's option would be.
        (
            vec!["check", d, m, "--spliced-out", "x"],
            "give --workspace DIR",
        ),
        // Said before a base tree that is not the manifest's is read.
        (
            vec!["submit", d, m, "s01", m, "--workspace", other],
            "needs --submitted-workspace",
        ),
        (
            vec![
                "check",
                d,
                m,
                "--workspace",
                tree,
                "--submitted-workspace",
                tree,
            ],
            "belongs to slice submit",
        ),
    ] {
        let why = refused(&slice(&args), 1);
        assert!(why.contains(says), "{args:?}: {why}");
    }
}

/// A C macro's span ends with its line break, and its lines are still the
/// lines it is written on.
#[cfg(feature = "c-family")]
#[test]
fn a_definition_that_ends_in_a_line_break_takes_its_own_lines_only() {
    let dir = TempDir::new("slice-macro");
    let root = dir.path().join("tree");
    let source = "#define A 1\n#define B 2\n#define C 3\n";
    write(&root, "src/a.c", source);
    let cargo = "[package]\nname = \"k\"\nversion = \"0.1.0\"\nedition = \"2021\"\n";
    write(&root, "Cargo.toml", cargo);
    write(&root, "src/lib.rs", "");
    let out = dir.path().join("d");
    let said = ok_stdout(&slice(&[
        "plan",
        "--workspace",
        s(&root),
        "--workspace-commit",
        COMMIT,
        "--area",
        "src/a.c",
        "--max-lines",
        "1",
        s(&out),
    ]));
    assert!(said.contains("allocations=3 allocated_lines=3 "), "{said}");
}
