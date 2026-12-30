//! The whole text the command prints for one small workspace: `link` and
//! `index` with its C paths left out, and `unit` over two of its files.
//! The sources hold each thing a line of the output counts, so a count
//! that moves shows as a changed line. The expected text was read against
//! the sources; the digests in it are pinned from the run.
//!
//! Provenance: written in this repository, packet of the planted faults, 2026-12-30.

use std::path::{Path, PathBuf};
use std::process::Command;

const FILES: &[(&str, &str)] = &[
    ("Cargo.toml", "[workspace]\nmembers = [\"a\", \"b\"]\n"),
    (
        "a/Cargo.toml",
        "[package]\nname = \"a\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    ),
    (
        "b/Cargo.toml",
        "[package]\nname = \"b\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\na = { path = \"../a\" }\n",
    ),
    (
        "a/src/lib.rs",
        r#"pub mod m;
pub mod gone;

pub enum Colour { Red, Green }

pub fn pick(c: Colour) -> u8 {
    match c {
        Colour::Red => 1,
        Colour::Green => 2,
    }
}

pub fn any(c: u8) -> u8 {
    match c {
        0 => 1,
        _ => 2,
    }
}

#[cfg(unix)]
pub fn dup() {}
#[cfg(not(unix))]
pub fn dup() {}

pub fn calls() {
    dup();
    m::absent();
}

#[no_mangle]
pub extern "C" fn twice_defined() {}

#[no_mangle]
pub extern "C" fn once_defined() {}

extern "C" {
    fn nowhere_at_all();
    fn once_defined();
}
"#,
    ),
    (
        "a/src/main.rs",
        "mod m;\n\nfn main() {\n    m::f();\n    println!(\"{}\", std::mem::size_of::<u8>());\n    not_there();\n}\n",
    ),
    (
        "a/src/m.rs",
        "pub fn f() {\n    let v = 1;\n    let _ = v.to_string();\n    other::thing();\n    missing!(Vec::new());\n}\n",
    ),
    ("a/src/orphan.rs", "pub fn o() { match 1 { 1 => {} _ => {} } }\n"),
    (
        "b/src/lib.rs",
        r#"use a::Colour;

#[no_mangle]
pub extern "C" fn twice_defined() {}

pub fn g() -> u8 {
    a::pick(Colour::Red)
}

extern "C" {
    fn twice_defined();
    fn nowhere_at_all();
}
"#,
    ),
    ("ext/lib/x.rs", "pub fn x() {}\n"),
    ("ext/lib/y.rs", "pub fn y() {}\nfn z() { assert!(true); }\n"),
    (
        "ext/lone.rs",
        "extern \"C\" { fn p(); fn q(); fn r(); fn s(); fn t(); fn u(); fn v(); }\n",
    ),
    ("top.rs", "fn t( {\n"),
    ("NOTES.md", "words\n"),
    ("c/one.c", "int one(void) { return 1; }\n"),
    ("c/two.h", "int two(void);\n"),
];

fn tree(test: &str) -> PathBuf {
    tree_of(test, FILES)
}

fn tree_of(test: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("om-code-golden-{test}"));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).unwrap_or_else(|e| panic!("clear {}: {e}", dir.display()));
    }
    let mut list = String::new();
    for (path, text) in files {
        let p = dir.join("root").join(path);
        let parent = p.parent().expect("a parent");
        std::fs::create_dir_all(parent).expect("create the directory");
        std::fs::write(&p, text).expect("write the source");
        list.push_str(path);
        list.push('\n');
    }
    std::fs::write(dir.join("list.txt"), list).expect("write the list");
    dir
}

/// The exit code and what was printed, run inside `dir`.
fn run(dir: &Path, args: &[&str]) -> (Option<i32>, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_om-code"))
        .current_dir(dir)
        .args(args)
        .output()
        .expect("run om-code");
    (
        o.status.code(),
        String::from_utf8(o.stdout).expect("UTF-8"),
        String::from_utf8(o.stderr).expect("UTF-8"),
    )
}

fn printed(dir: &Path, args: &[&str]) -> String {
    let (code, out, err) = run(dir, args);
    assert_eq!(code, Some(0), "{args:?}: {err}");
    out
}

/// Counts that the workspace above leaves alike: more matches without a
/// catch-all arm than with one, and a list with no C file in it.
#[test]
fn the_counts_that_the_one_workspace_leaves_alike_are_told_apart() {
    let lib = "pub fn m(a: u8) { match a { 0 => {} 1 => {} } match a { 2 => {} 3 => {} } match a { _ => {} } }\n";
    let dir = tree_of(
        "rare",
        &[
            ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
            ("a/Cargo.toml", A),
            ("a/src/lib.rs", lib),
        ],
    );
    let out = printed(&dir, &["link", "root", "--list", "list.txt", "--out", "g"]);
    assert!(!out.contains("left out"), "{out}");
    let unit = printed(&dir, &["unit", "root/a/src/lib.rs"]);
    assert!(
        unit.contains("matches: 3 (2 with no catch-all arm)\n"),
        "{unit}"
    );
}

const A: &str = "[package]\nname = \"a\"\nversion = \"0.1.0\"\n";

/// A name that C defines twice, declared by a placed file and by one that
/// nothing places: the line counts both.
#[cfg(feature = "c-family")]
#[test]
fn a_c_name_defined_twice_is_counted_in_the_graph_and_outside_it() {
    let lib = "extern \"C\" { fn d(); }\npub fn x() {}\nextern \"C\" { fn d(); }\n";
    let dir = tree_of(
        "twice",
        &[
            ("Cargo.toml", "[workspace]\nmembers = [\"a\"]\n"),
            ("a/Cargo.toml", A),
            ("a/src/lib.rs", lib),
            ("out/x.rs", "extern \"C\" { fn d(); }\n"),
            ("c/x.c", "void d(void) {}\n"),
            ("c/y.c", "void d(void) {}\n"),
        ],
    );
    let out = printed(&dir, &["link", "root", "--list", "list.txt", "--out", "g"]);
    let ambiguous = "  abi ambiguous, several definitions: 2 in the graph, 1 outside\n";
    assert!(out.contains(ambiguous), "{out}");
}

/// A build without the C parsers says how many C paths it was given.
#[cfg(not(feature = "c-family"))]
#[test]
fn a_build_without_the_c_parsers_counts_what_it_cannot_read() {
    let dir = tree("no-parsers");
    let (code, _, err) = run(&dir, &["link", "root", "--list", "list.txt", "--out", "g"]);
    assert_ne!(code, Some(0));
    assert!(
        err.contains("the list holds 2 C-family paths (the first is c/one.c)"),
        "{err}"
    );
}

#[test]
fn link_prints_exactly_this() {
    let dir = tree("link");
    let out = printed(
        &dir,
        &[
            "link",
            "root",
            "--list",
            "list.txt",
            "--out",
            "g",
            "--rust-only",
        ],
    );
    assert_eq!(out, LINK);
}

#[test]
fn index_prints_exactly_this() {
    let dir = tree("index");
    let out = printed(
        &dir,
        &[
            "index",
            "root",
            "--list",
            "list.txt",
            "--out",
            "o",
            "--rust-only",
        ],
    );
    assert_eq!(out, INDEX);
}

#[test]
fn unit_prints_exactly_this() {
    let dir = tree("unit");
    assert_eq!(printed(&dir, &["unit", "root/a/src/lib.rs"]), UNIT_LIB);
    assert_eq!(printed(&dir, &["unit", "root/a/src/m.rs"]), UNIT_M);
}

#[test]
fn each_option_that_a_command_takes_no_is_named() {
    let dir = tree("options");
    for extra in [&["--list", "x"][..], &["--out", "x"], &["--rust-only"]] {
        let mut args = vec!["unit", "root/a/src/m.rs"];
        args.extend_from_slice(extra);
        let (code, out, err) = run(&dir, &args);
        assert_eq!((code, out.as_str()), (Some(2), ""), "{extra:?}");
        assert!(
            err.contains("unit takes no --list, --out or --rust-only"),
            "{err}"
        );
    }
    let (code, _, err) = run(&dir, &["unit", "--bogus"]);
    assert_eq!(code, Some(2));
    assert!(err.contains("unknown option --bogus"), "{err}");
}

/// The C files of the second run: a header that declares names Rust
/// writes, a second definition that conflicts with it, three files kept
/// at file level (two for one reason), and one refused.
#[cfg(feature = "c-family")]
fn c_tree(test: &str) -> PathBuf {
    let dir = tree(test);
    let long = "a".repeat(257);
    let deep = format!("int x = {}1{};\n", "(".repeat(5000), ")".repeat(5000));
    let files = [
        (
            "c/api.h",
            "void twice_defined(void);\nint once_defined(void);\nvoid p(void);\n".to_string(),
        ),
        ("c/other.c", "long once_defined(long a);\n".to_string()),
        ("c/bad1.c", "int f( {\n".to_string()),
        ("c/bad2.cpp", "int g(void) { return 1 +; }\n}\n".to_string()),
        ("c/deep.c", deep),
        ("c/long.mm", format!("int x;\nint {long};\n")),
        (
            "ext/lone.rs",
            "extern \"C\" { fn once_defined(); fn nowhere_at_all(); }\nmod m { extern \"C\" { fn once_defined(); } }\n".to_string(),
        ),
    ];
    let mut list = std::fs::read_to_string(dir.join("list.txt")).expect("the list");
    for (path, text) in &files {
        let p = dir.join("root").join(path);
        std::fs::create_dir_all(p.parent().expect("a parent")).expect("create the directory");
        std::fs::write(&p, text).expect("write the source");
        if !list.lines().any(|l| l == *path) {
            list.push_str(path);
            list.push('\n');
        }
    }
    std::fs::write(dir.join("list.txt"), list).expect("write the list");
    dir
}

#[cfg(feature = "c-family")]
#[test]
fn link_over_c_files_prints_exactly_this() {
    let dir = c_tree("c-link");
    let out = printed(&dir, &["link", "root", "--list", "list.txt", "--out", "g"]);
    assert_eq!(out, C_LINK);
}

#[cfg(feature = "c-family")]
#[test]
fn index_over_c_files_prints_exactly_this() {
    let dir = c_tree("c-index");
    let out = printed(&dir, &["index", "root", "--list", "list.txt", "--out", "o"]);
    assert_eq!(out, C_INDEX);
}

#[cfg(feature = "c-family")]
const C_LINK: &str = r#"outside ext/lib: 2 Rust files in no workspace member, not linked
outside ext/lone.rs: 1 Rust files in no workspace member, not linked
outside top.rs: 1 Rust files in no workspace member, not linked
units: 13 (5 rust in workspace members, 8 c family); 8 placed, 1 unplaced, 1 refused, 3 floored; 4 rust outside
unplaced a/src/orphan.rs
crates: 11
symbols: 39
links defines: 26 proven, 0 ambiguous, 0 unproven, 0 external, 0 unresolved, 0 by name
links contains: 2 proven, 0 ambiguous, 0 unproven, 0 external, 0 unresolved, 0 by name
links imports: 1 proven, 0 ambiguous, 0 unproven, 0 external, 0 unresolved, 0 by name
links refers_to: 4 proven, 0 ambiguous, 0 unproven, 6 external, 8 unresolved, 0 by name
links calls: 2 proven, 1 ambiguous, 0 unproven, 0 external, 0 unresolved, 2 by name
links matches_on: 1 proven, 0 ambiguous, 0 unproven, 0 external, 0 unresolved, 0 by name
links implements: 0 proven, 0 ambiguous, 0 unproven, 0 external, 0 unresolved, 0 by name
links same_symbol: 1 proven, 0 ambiguous, 0 unproven, 0 external, 0 unresolved, 0 by name
links includes: 0 proven, 0 ambiguous, 0 unproven, 0 external, 0 unresolved, 0 by name
links abi: 0 proven, 2 ambiguous, 3 unproven, 0 external, 2 unresolved, 0 by name
path references: 20; proven 7 (35.00%), ambiguous 1 (5.00%), external 6 (30.00%), unresolved 6 (30.00%); proven or external 65.00%
  unresolved no_such_name: 5 (25.00%)
  unresolved no_such_member: 1 (5.00%)
path references less the single names found in no scope (locals and generic parameters, which the facts do not record): 15; proven or external 86.67%
method calls claimed by name: 2
abi names in the graph: 7 sites; 0 proven, 2 ambiguous, 3 unproven, 2 unresolved
abi names outside the graph: 3 (3 in files outside every workspace member, 0 in unplaced files); 0 proven, 2 ambiguous, 0 unproven, 1 unresolved
  abi ambiguous, conflicting declarations: 2 in the graph, 2 outside
  abi unresolved abi_only_in_floored: 2 in the graph, 1 outside
abi unproven twice_defined a/src/lib.rs:30
abi ambiguous:2 (conflicting declarations) once_defined a/src/lib.rs:33
abi unresolved:abi_only_in_floored nowhere_at_all a/src/lib.rs:37
abi ambiguous:2 (conflicting declarations) once_defined a/src/lib.rs:38
abi unproven twice_defined b/src/lib.rs:3
abi unproven twice_defined b/src/lib.rs:11
abi unresolved:abi_only_in_floored nowhere_at_all b/src/lib.rs:12
abi outside unresolved:abi_only_in_floored nowhere_at_all ext/lone.rs:1
abi outside ambiguous:2 (conflicting declarations) once_defined ext/lone.rs:1
abi outside ambiguous:2 (conflicting declarations) once_defined ext/lone.rs:2
holes refused_file: 1
holes macro_call: 1
holes module_file: 1
holes path_attribute: 0
holes unplaced_file: 1
holes floored_file: 3
hole a/src/lib.rs:2: module_file: the file of the module gone is not in the manifest (looked for a/src/gone.rs and a/src/gone/mod.rs)
hole c/bad1.c:1: floored_file: kept at file level: the grammar's tree holds an ERROR or MISSING node (first at byte 0; 1 error and 0 missing nodes); no symbol of this file is known, only the identifiers it writes
hole c/bad2.cpp:1: floored_file: kept at file level: the grammar's tree holds an ERROR or MISSING node (first at byte 24; 1 error and 1 missing nodes); no symbol of this file is known, only the identifiers it writes
hole c/deep.c:1: floored_file: kept at file level: the grammar's tree nests past the bound (first at byte 264; 0 error and 0 missing nodes); no symbol of this file is known, only the identifiers it writes
hole c/long.mm:2: refused_file: the parser refused the file: a file at the floor (grammar does not cover this language) writes an identifier longer than 256 bytes
graph bytes: 7496
graph_digest: 64f14c7ac64cea4f72ffc0581f098a36c7a8db5e0584ea1ae03baa931cb2a9c5
"#;
#[cfg(feature = "c-family")]
const C_INDEX: &str = r#"file level c/bad1.c: the grammar's tree holds an ERROR or MISSING node (first at byte 0)
file level c/bad2.cpp: the grammar's tree holds an ERROR or MISSING node (first at byte 24)
file level c/deep.c: the grammar's tree nests past the bound (first at byte 264)
refused c/long.mm:2: a file at the floor (grammar does not cover this language) writes an identifier longer than 256 bytes
refused top.rs:1: the lexer refused the file: cannot parse string into token stream
files: 9 rust, 8 parsed, 1 refused, 4 other paths skipped
c family: 8 files, 4 parsed to symbols, 3 at file level, 1 refused; 0 paths left out (--rust-only)
  .c: 2 parsed to symbols, 2 at file level, 0 refused
  .cpp: 0 parsed to symbols, 1 at file level, 0 refused
  .h: 2 parsed to symbols, 0 at file level, 0 refused
  .mm: 0 parsed to symbols, 0 at file level, 1 refused
  file level, the grammar's tree holds an ERROR or MISSING node: 2
  file level, the grammar's tree nests past the bound: 1
bytes: 11560
symbols: 35
references: 21
matches: 3 (1 with no catch-all arm)
holes: 4 (9 claimed references)
expression macros parsed: 2
abi names: 16
index_digest: 0972421d34919e19c3e8cb847279bd131dfb3bb810281dcf420c0202f9d6ac85
"#;
const LINK: &str = r#"c family: 2 paths left out (--rust-only)
outside ext/lib: 2 Rust files in no workspace member, not linked
outside ext/lone.rs: 1 Rust files in no workspace member, not linked
outside top.rs: 1 Rust files in no workspace member, not linked
units: 5 (5 rust in workspace members, 0 c family); 4 placed, 1 unplaced, 0 refused, 0 floored; 4 rust outside
unplaced a/src/orphan.rs
crates: 3
symbols: 25
links defines: 20 proven, 0 ambiguous, 0 unproven, 0 external, 0 unresolved, 0 by name
links contains: 2 proven, 0 ambiguous, 0 unproven, 0 external, 0 unresolved, 0 by name
links imports: 1 proven, 0 ambiguous, 0 unproven, 0 external, 0 unresolved, 0 by name
links refers_to: 4 proven, 0 ambiguous, 0 unproven, 6 external, 8 unresolved, 0 by name
links calls: 2 proven, 1 ambiguous, 0 unproven, 0 external, 0 unresolved, 2 by name
links matches_on: 1 proven, 0 ambiguous, 0 unproven, 0 external, 0 unresolved, 0 by name
links implements: 0 proven, 0 ambiguous, 0 unproven, 0 external, 0 unresolved, 0 by name
links same_symbol: 1 proven, 0 ambiguous, 0 unproven, 0 external, 0 unresolved, 0 by name
links includes: 0 proven, 0 ambiguous, 0 unproven, 0 external, 0 unresolved, 0 by name
links abi: 0 proven, 0 ambiguous, 0 unproven, 0 external, 7 unresolved, 0 by name
path references: 20; proven 7 (35.00%), ambiguous 1 (5.00%), external 6 (30.00%), unresolved 6 (30.00%); proven or external 65.00%
  unresolved no_such_name: 5 (25.00%)
  unresolved no_such_member: 1 (5.00%)
path references less the single names found in no scope (locals and generic parameters, which the facts do not record): 15; proven or external 86.67%
method calls claimed by name: 2
abi names in the graph: 7 sites; 0 proven, 0 ambiguous, 0 unproven, 7 unresolved
abi names outside the graph: 7 (7 in files outside every workspace member, 0 in unplaced files); 0 proven, 0 ambiguous, 0 unproven, 7 unresolved
  abi unresolved abi_c_family_not_read: 7 in the graph, 7 outside
abi unresolved:abi_c_family_not_read twice_defined a/src/lib.rs:30
abi unresolved:abi_c_family_not_read once_defined a/src/lib.rs:33
abi unresolved:abi_c_family_not_read nowhere_at_all a/src/lib.rs:37
abi unresolved:abi_c_family_not_read once_defined a/src/lib.rs:38
abi unresolved:abi_c_family_not_read twice_defined b/src/lib.rs:3
abi unresolved:abi_c_family_not_read twice_defined b/src/lib.rs:11
abi unresolved:abi_c_family_not_read nowhere_at_all b/src/lib.rs:12
abi outside unresolved:abi_c_family_not_read p ext/lone.rs:1
abi outside unresolved:abi_c_family_not_read q ext/lone.rs:1
abi outside unresolved:abi_c_family_not_read r ext/lone.rs:1
abi outside unresolved:abi_c_family_not_read s ext/lone.rs:1
abi outside unresolved:abi_c_family_not_read t ext/lone.rs:1
abi outside unresolved:abi_c_family_not_read u ext/lone.rs:1
abi outside unresolved:abi_c_family_not_read v ext/lone.rs:1
holes refused_file: 0
holes macro_call: 1
holes module_file: 1
holes path_attribute: 0
holes unplaced_file: 1
holes floored_file: 0
hole a/src/lib.rs:2: module_file: the file of the module gone is not in the manifest (looked for a/src/gone.rs and a/src/gone/mod.rs)
graph bytes: 4480
graph_digest: 5dfe0406cc8ca0de122b7dd18d05f600f3adaa93399598255c0d62a28d79e295
"#;
const INDEX: &str = r#"refused top.rs:1: the lexer refused the file: cannot parse string into token stream
files: 9 rust, 8 parsed, 1 refused, 4 other paths skipped
c family: 0 files, 0 parsed to symbols, 0 at file level, 0 refused; 2 paths left out (--rust-only)
bytes: 1078
symbols: 32
references: 21
matches: 3 (1 with no catch-all arm)
holes: 1 (1 claimed references)
expression macros parsed: 2
abi names: 14
index_digest: 889c09543221b750841b9d877a50b25220cef7466495767264c0b8afb4d4005e
"#;
const UNIT_LIB: &str = r#"file: root/a/src/lib.rs
commit: (none declared)
file_key: 09acc74b60efa783cc0cb448273414b1c269cee48a0965d2a1c8e5f4a8e8b5df
facts_digest: df9e86194f31ebac9adacc163482c39732423021350fd8429ebceb9aabc345ec
language: rust
bytes: 523
status: parsed
symbols: 14 (module 2, function 7, enum 1, variant 2, extern_fn 2)
references: 10 (type 4, expr 4, pattern 2)
matches: 2 (1 with no catch-all arm)
holes: 0 (0 claimed references)
expression macros parsed: 0
abi names: 4 (rust_import 2, rust_export 2)
"#;
const UNIT_M: &str = r#"file: root/a/src/m.rs
commit: (none declared)
file_key: 11561195ffc1933b395e004ca3828354507a9ed1c87695f6716b7be9f567864e
facts_digest: 33e32251f6da8440105ba29d73df453570dfefc240c87814d4c86514a86ddc3e
language: rust
bytes: 103
status: parsed
symbols: 1 (function 1)
references: 3 (expr 2, method_call_name 1)
matches: 0 (0 with no catch-all arm)
holes: 1 (1 claimed references)
expression macros parsed: 0
abi names: 0 ()
"#;
