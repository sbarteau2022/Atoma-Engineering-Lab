//! The strict manifest reader (packet CODE-2): what it refuses, with the
//! file and line, and the targets and extern preludes it finds, each
//! checked against cargo's rules written out here by hand.
//!
//! Provenance: written in this repository, packet CODE-2, 2026-12-19.

use om_code::code_link::TargetKind;
use om_code::manifest::{read_toml, read_workspace, Extern, Value};
use std::collections::{BTreeMap, BTreeSet};

fn refused(text: &str) -> (u32, String) {
    let e = read_toml("x/Cargo.toml", text).expect_err("refused");
    assert_eq!(e.file, "x/Cargo.toml");
    (e.line, e.what)
}

#[test]
fn the_reader_refuses_what_it_does_not_know_naming_the_line() {
    let (line, what) = refused("[package]\nname = \"a\"\n[target.'cfg(unix)'.dependencies]\n");
    assert_eq!(line, 3);
    assert!(what.contains("does not know"), "{what}");
    let (line, what) = refused("[package]\nname = \"a\\n\"\n");
    assert_eq!(line, 2);
    assert!(what.contains("backslash"), "{what}");
    let (line, what) = refused("[package]\nname = \"a\"\nname = \"b\"\n");
    assert_eq!(line, 3);
    assert!(what.contains("given twice"), "{what}");
    let (line, what) = refused("[a]\n[b]\n[a]\n");
    assert_eq!(line, 3);
    assert!(what.contains("given twice"), "{what}");
    let (_, what) = refused("[package]\nxs = [1,\n2,\n");
    assert!(what.contains("ends inside an array"), "{what}");
    let (line, what) = refused("[package]\nname = 1.5\n");
    assert_eq!(line, 2);
    assert!(
        what.contains("text after a value") || what.contains("does not know"),
        "{what}"
    );
    let (line, _) = refused("just words\n");
    assert_eq!(line, 1);
    let (line, what) = refused("x = \"\"\"long\"\"\"\n");
    assert_eq!(line, 1);
    assert!(!what.is_empty());
}

#[test]
fn the_reader_reads_the_subset() {
    let t = read_toml(
        "Cargo.toml",
        "# top\n[package]\nname = \"a\" # trailing\nflag = true\nn = 3\n\n[dependencies]\nb = { path = \"../b\", package = \"bee\" }\nc.workspace = false\nxs = [\n  \"p\", # one\n  'q',\n]\n[[bin]]\nname = \"t\"\n",
    )
    .expect("reads");
    // The keys before the first header are a table of their own (none here).
    assert_eq!(t.len(), 4);
    assert_eq!(t[0].header, "");
    assert!(t[0].entries.is_empty());
    assert_eq!(t[1].header, "package");
    assert_eq!(t[1].line, 2);
    assert_eq!(t[1].get("name"), Some(&Value::Str("a".into())));
    assert_eq!(t[1].get("flag"), Some(&Value::Bool(true)));
    assert_eq!(t[1].get("n"), Some(&Value::Int(3)));
    assert_eq!(
        t[2].get("xs"),
        Some(&Value::Array(vec![
            Value::Str("p".into()),
            Value::Str("q".into())
        ]))
    );
    assert_eq!(
        t[2].get("b"),
        Some(&Value::Table(vec![
            ("path".into(), Value::Str("../b".into())),
            ("package".into(), Value::Str("bee".into()))
        ]))
    );
    assert!(t[3].array);
    assert_eq!(t[3].header, "bin");
}

fn ws(files: &[(&str, &str)], extra: &[&str]) -> Result<om_code::manifest::Workspace, String> {
    let manifests: BTreeMap<String, String> = files
        .iter()
        .map(|(p, t)| (p.to_string(), t.to_string()))
        .collect();
    let paths: BTreeSet<String> = files
        .iter()
        .map(|(p, _)| p.to_string())
        .chain(extra.iter().map(|p| p.to_string()))
        .collect();
    read_workspace(&manifests, &paths).map_err(|e| e.to_string())
}

#[test]
fn targets_follow_cargos_rules_over_the_list() {
    let a = "[package]\nname = \"my-pkg\"\n\n[[test]]\nname = \"named\"\n\n[[example]]\nname = \"ex\"\npath = \"demo/ex.rs\"\n";
    let w = ws(
        &[
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/a\"]\n"),
            ("crates/a/Cargo.toml", a),
        ],
        &[
            "crates/a/src/lib.rs",
            "crates/a/src/main.rs",
            "crates/a/src/bin/tool.rs",
            "crates/a/src/bin/big/main.rs",
            "crates/a/tests/plain.rs",
            "crates/a/tests/suite/main.rs",
            "crates/a/tests/suite/helper.rs",
            "crates/a/tests/named.rs",
            "crates/a/demo/ex.rs",
            "crates/a/build.rs",
            "crates/a/benches/b.rs",
        ],
    )
    .expect("reads");
    let p = &w.packages[0];
    assert_eq!(p.dir, "crates/a");
    let got: BTreeSet<(TargetKind, String, String)> = p
        .targets
        .iter()
        .map(|t| (t.kind, t.name.clone(), t.root.clone()))
        .collect();
    let want: BTreeSet<(TargetKind, String, String)> = [
        (TargetKind::Lib, "my_pkg", "crates/a/src/lib.rs"),
        (TargetKind::Bin, "my-pkg", "crates/a/src/main.rs"),
        (TargetKind::Bin, "tool", "crates/a/src/bin/tool.rs"),
        (TargetKind::Bin, "big", "crates/a/src/bin/big/main.rs"),
        (TargetKind::Test, "plain", "crates/a/tests/plain.rs"),
        (TargetKind::Test, "suite", "crates/a/tests/suite/main.rs"),
        (TargetKind::Test, "named", "crates/a/tests/named.rs"),
        (TargetKind::Example, "ex", "crates/a/demo/ex.rs"),
        (TargetKind::Bench, "b", "crates/a/benches/b.rs"),
        (TargetKind::Build, "build-script-build", "crates/a/build.rs"),
    ]
    .into_iter()
    .map(|(k, n, r)| (k, n.to_string(), r.to_string()))
    .collect();
    assert_eq!(got, want);
}

#[test]
fn the_extern_prelude_has_dependencies_by_their_code_names() {
    let a = "[package]\nname = \"om-a\"\n";
    let b = "[package]\nname = \"b\"\n\n[dependencies]\nom-a = { path = \"../a\" }\nserde_json = \"1\"\nrenamed = { package = \"other\", version = \"1\" }\n\n[dev-dependencies]\ntempdir = \"0.3\"\n\n[build-dependencies]\ncc = \"1\"\n";
    let w = ws(
        &[
            ("Cargo.toml", "[workspace]\nmembers = [\"a\", \"b\"]\n"),
            ("a/Cargo.toml", a),
            ("b/Cargo.toml", b),
        ],
        &["a/src/lib.rs", "b/src/lib.rs", "b/tests/t.rs", "b/build.rs"],
    )
    .expect("reads");
    let pb = w.package("b").expect("b");
    let lib = w.extern_prelude(pb, TargetKind::Lib);
    let names: Vec<&str> = lib.keys().map(String::as_str).collect();
    assert_eq!(names, vec!["om_a", "renamed", "serde_json", "tempdir"]);
    assert_eq!(lib["om_a"], Extern::Member("om-a".into()));
    assert_eq!(lib["serde_json"], Extern::Outside);
    let test = w.extern_prelude(pb, TargetKind::Test);
    assert_eq!(
        test["b"],
        Extern::Member("b".into()),
        "a test sees its own library"
    );
    let build = w.extern_prelude(pb, TargetKind::Build);
    assert_eq!(
        build.keys().map(String::as_str).collect::<Vec<_>>(),
        vec!["cc"]
    );
}

/// `[dependencies.NAME]` is cargo's table form of `NAME = { .. }`: the
/// dependency is in the extern prelude, its `path` names the member, and a
/// name given in both forms is refused.
#[test]
fn a_dependency_in_table_form_is_read() {
    let a = "[package]\nname = \"om-a\"\n";
    let b = "[package]\nname = \"b\"\n\n[dependencies]\nserde = \"1\"\n\n[dependencies.om-a]\npath = \"../a\"\n\n[dev-dependencies.tempdir]\nversion = \"0.3\"\n";
    let files = |b: &'static str| {
        [
            ("Cargo.toml", "[workspace]\nmembers = [\"a\", \"b\"]\n"),
            ("a/Cargo.toml", a),
            ("b/Cargo.toml", b),
        ]
    };
    let w = ws(&files(b), &["a/src/lib.rs", "b/src/lib.rs"]).expect("reads");
    let pb = w.package("b").expect("b");
    let lib = w.extern_prelude(pb, TargetKind::Lib);
    let names: Vec<&str> = lib.keys().map(String::as_str).collect();
    assert_eq!(names, vec!["om_a", "serde", "tempdir"]);
    assert_eq!(lib["om_a"], Extern::Member("om-a".into()));
    let twice = "[package]\nname = \"b\"\n\n[dependencies]\nom-a = \"1\"\n\n[dependencies.om-a]\npath = \"../a\"\n";
    let e = ws(&files(twice), &["a/src/lib.rs", "b/src/lib.rs"]).expect_err("refused");
    assert!(e.contains("om-a") && e.contains("twice"), "{e}");
    let deep = "[package]\nname = \"b\"\n\n[dependencies.om-a.features]\nx = true\n";
    let e = ws(&files(deep), &["a/src/lib.rs", "b/src/lib.rs"]).expect_err("refused");
    assert!(e.contains("dependencies.om-a.features"), "{e}");
}

#[test]
fn a_workspace_that_does_not_hold_together_is_refused() {
    let e = ws(
        &[("Cargo.toml", "[workspace]\nmembers = [\"crates/*\"]\n")],
        &[],
    )
    .expect_err("glob");
    assert!(e.contains("glob"), "{e}");
    let e = ws(&[("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n")], &[]).expect_err("missing");
    assert!(
        e.contains("a/Cargo.toml") && e.contains("not in the list"),
        "{e}"
    );
    let e = ws(
        &[
            ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
            (
                "a/Cargo.toml",
                "[package]\nname = \"a\"\n\n[dependencies]\nx = { workspace = true }\n",
            ),
        ],
        &["a/src/lib.rs"],
    )
    .expect_err("workspace dependency");
    assert!(e.starts_with("a/Cargo.toml:"), "{e}");
    let e = ws(
        &[
            ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
            (
                "a/Cargo.toml",
                "[package]\nname = \"a\"\n\n[lib]\npath = \"src/gone.rs\"\n",
            ),
        ],
        &["a/src/lib.rs"],
    )
    .expect_err("lib path not listed");
    assert!(e.starts_with("a/Cargo.toml:"), "{e}");
}

/// Review of 2026-12-25 of packet GOVERN-2, 10: the package at the root has
/// the files under it, and not those of a crate that is no member.
#[test]
fn the_package_at_the_root_does_not_take_another_crates_files() {
    let root = (
        "Cargo.toml",
        "[package]\nname = \"top\"\n[workspace]\nmembers = [\"a\"]\n",
    );
    let a = ("a/Cargo.toml", "[package]\nname = \"a\"\n");
    let paths = [
        "src/lib.rs",
        "a/src/lib.rs",
        "a/fuzz/Cargo.toml",
        "own/Cargo.toml",
    ];
    let ws = ws(&[root, a], &paths).unwrap();
    let of = |p: &str| ws.package_of(p).map(|p| p.name.as_str());
    assert_eq!(of("src/deep/x.rs"), Some("top"));
    assert_eq!(of("ownership.rs"), Some("top"));
    assert_eq!(of("a/src/x.rs"), Some("a"));
    assert_eq!(of("own/src/lib.rs"), None);
    // As before the root could be a package: a member has what is under it.
    assert_eq!(of("a/fuzz/x.rs"), Some("a"));
}
