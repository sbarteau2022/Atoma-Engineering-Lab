//! Integration tests for `check wiring` (gate G-WIRE, ONE_MIND.md §8.7).
//!
//! Provenance: written in this repository (the owner's standing order of
//! 2026-12-17 that work pushed to main is wired in). Each test builds a small
//! workspace on disk and reads it the way `om-freeze check wiring` does.

use om_freeze::wiring::{check_wiring, clean, Finding};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

struct Scratch {
    path: PathBuf,
}

impl Scratch {
    fn new() -> Self {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("om-freeze-wire-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create scratch");
        Self { path: dir }
    }
    fn root(&self) -> &Path {
        &self.path
    }
    fn write(&self, rel: &str, text: &str) {
        let p = self.path.join(rel);
        fs::create_dir_all(p.parent().expect("parent")).expect("mkdir");
        fs::write(p, text).expect("write");
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// A crate `name` with `deps` under `[dependencies]` and `dev` under
/// `[dev-dependencies]`.
fn krate(s: &Scratch, name: &str, deps: &[&str], dev: &[&str], lib: &str) {
    let mut toml = format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n[dependencies]\n");
    for d in deps {
        toml.push_str(&format!("{d} = {{ path = \"../{d}\" }}\n"));
    }
    toml.push_str("\n[dev-dependencies]\n");
    for d in dev {
        toml.push_str(&format!("{d} = {{ path = \"../{d}\" }}\n"));
    }
    s.write(&format!("crates/{name}/Cargo.toml"), &toml);
    s.write(&format!("crates/{name}/src/lib.rs"), lib);
}

fn workspace(s: &Scratch, members: &[&str], rows: &str) {
    let list: Vec<String> = members.iter().map(|m| format!("\"crates/{m}\"")).collect();
    s.write(
        "Cargo.toml",
        &format!(
            "[workspace]\nmembers = [\n    {},\n]\n",
            list.join(",\n    ")
        ),
    );
    s.write(
        "ONE_MIND.md",
        &format!(
            "# doc\n\n### 8.7 Wiring ledger\n\n| Item | Kind | State | Owed |\n|---|---|---|---|\n\
             | app | entry | the binary | |\n{rows}\n## 9. Results ledger\n"
        ),
    );
}

fn run(s: &Scratch) -> Vec<String> {
    check_wiring(s.root())
        .expect("check runs")
        .iter()
        .map(ToString::to_string)
        .collect()
}

#[test]
fn a_called_module_and_a_reached_crate_pass() {
    let s = Scratch::new();
    krate(&s, "core", &[], &[], "pub mod a;\n");
    s.write("crates/core/src/a.rs", "pub fn go() {}\n");
    krate(
        &s,
        "app",
        &["core"],
        &[],
        "pub fn main() { core::a::go(); }\n",
    );
    workspace(&s, &["app", "core"], "");
    assert_eq!(run(&s), Vec::<String>::new());
}

#[test]
fn an_unreached_crate_is_a_finding_until_listed() {
    let s = Scratch::new();
    krate(&s, "core", &[], &[], "");
    krate(&s, "app", &[], &["core"], ""); // a dev-dependency does not reach
    workspace(&s, &["app", "core"], "");
    let f = check_wiring(s.root()).expect("runs");
    assert_eq!(
        f,
        vec![Finding::UnreachedCrate {
            krate: "core".into()
        }]
    );
    workspace(
        &s,
        &["app", "core"],
        "| core | crate | built | a caller |\n",
    );
    assert_eq!(run(&s), Vec::<String>::new());
}

#[test]
fn a_crate_row_for_a_reached_crate_is_stale() {
    let s = Scratch::new();
    krate(&s, "core", &[], &[], "");
    krate(&s, "app", &["core"], &[], "");
    workspace(
        &s,
        &["app", "core"],
        "| core | crate | built | a caller |\n",
    );
    let f = check_wiring(s.root()).expect("runs");
    assert_eq!(
        f,
        vec![Finding::StaleRow {
            item: "core".into(),
            kind: "crate".into()
        }]
    );
}

#[test]
fn test_comment_and_string_mentions_do_not_call_a_module() {
    let s = Scratch::new();
    krate(&s, "core", &[], &[], "pub mod a;\n");
    s.write("crates/core/src/a.rs", "pub fn go() {}\n");
    krate(
        &s,
        "app",
        &["core"],
        &[],
        "// core::a::go()\n/* core::a::go() */\npub const S: &str = \"core::a::go()\";\n\
         pub const R: &str = r#\"core::a::go()\"#;\n\
         #[cfg(test)]\nmod tests {\n    #[test]\n    fn t() { core::a::go(); }\n}\n",
    );
    workspace(&s, &["app", "core"], "");
    let f = check_wiring(s.root()).expect("runs");
    assert_eq!(
        f,
        vec![Finding::UncalledModule {
            krate: "core".into(),
            module: "a".into()
        }]
    );
    // Listed, it passes; called, the row turns stale.
    workspace(
        &s,
        &["app", "core"],
        "| core::a | module | built | a caller |\n",
    );
    assert_eq!(run(&s), Vec::<String>::new());
    s.write(
        "crates/app/src/lib.rs",
        "pub fn main() { core::a::go(); }\n",
    );
    let f = check_wiring(s.root()).expect("runs");
    assert_eq!(
        f,
        vec![Finding::StaleRow {
            item: "core::a".into(),
            kind: "module".into()
        }]
    );
}

#[test]
fn a_test_only_file_module_is_not_a_caller() {
    let s = Scratch::new();
    krate(&s, "core", &[], &[], "pub mod a;\n");
    s.write("crates/core/src/a.rs", "pub fn go() {}\n");
    krate(&s, "app", &["core"], &[], "#[cfg(test)]\nmod tests;\n");
    s.write("crates/app/src/tests.rs", "fn t() { core::a::go(); }\n");
    workspace(&s, &["app", "core"], "");
    assert_eq!(run(&s).len(), 1);
}

#[test]
fn reexports_groups_extension_methods_and_binaries_count() {
    let s = Scratch::new();
    krate(
        &s,
        "core",
        &[],
        &[],
        "pub mod a;\npub mod b;\nmod c;\npub mod d;\npub use a::{Go as Run, Other};\npub struct Prog;\n",
    );
    s.write(
        "crates/core/src/a.rs",
        "pub struct Go;\npub struct Other;\n",
    );
    s.write("crates/core/src/b.rs", "pub fn x() {}\n");
    s.write(
        "crates/core/src/c.rs",
        "impl crate::Prog {\n    pub fn render_chat(&self) {}\n}\n",
    );
    s.write("crates/core/src/d.rs", "pub fn y() {}\n");
    krate(
        &s,
        "app",
        &["core"],
        &[],
        "use core::{Run, b::x};\npub fn f(p: &core::Prog) { p.render_chat(); x(); }\n",
    );
    s.write(
        "crates/app/src/main.rs",
        "fn main() { app::f(&core::Prog); core::d::y(); }\n",
    );
    workspace(&s, &["app", "core"], "");
    assert_eq!(run(&s), Vec::<String>::new());
}

#[test]
fn inside_a_crate_crate_paths_and_bare_paths_count() {
    let s = Scratch::new();
    krate(
        &s,
        "app",
        &[],
        &[],
        "pub mod a;\npub mod b;\npub mod c;\npub mod d;\npub mod e;\npub fn top() { d::z(); }\n",
    );
    s.write("crates/app/src/a.rs", "pub fn go() {}\n");
    s.write("crates/app/src/b.rs", "pub fn h() { crate::a::go(); }\n");
    s.write("crates/app/src/c.rs", "pub fn k() { super::b::h(); }\n");
    s.write(
        "crates/app/src/d.rs",
        "use crate::{c};\npub fn z() { c::k(); }\n",
    );
    s.write("crates/app/src/e.rs", "pub fn unused() {}\n");
    workspace(&s, &["app"], "| app::e | module | built | a caller |\n");
    assert_eq!(run(&s), Vec::<String>::new());
}

#[test]
fn modules_that_call_only_each_other_are_not_wired() {
    // f and g call each other and h, nothing live calls any of them; the
    // other crate's k is called only from f. A chain from a root still counts.
    let s = Scratch::new();
    krate(
        &s,
        "app",
        &["lib2"],
        &[],
        "pub mod f;\npub mod g;\npub mod h;\npub mod r;\npub use f::F;\npub fn top() { r::go(); }\n",
    );
    s.write(
        "crates/app/src/f.rs",
        "pub struct F;\npub fn f() { crate::g::g(); lib2::k::k(); }\n",
    );
    s.write(
        "crates/app/src/g/mod.rs",
        "pub fn g() { super::super::f::f(); crate::h::h(); }\n",
    );
    s.write("crates/app/src/h.rs", "pub fn h() {}\n");
    s.write("crates/app/src/r.rs", "pub fn go() {}\n");
    krate(&s, "lib2", &[], &[], "pub mod k;\n");
    s.write("crates/lib2/src/k.rs", "pub fn k() {}\n");
    workspace(&s, &["app", "lib2"], "");
    let mut got = run(&s);
    got.sort();
    let mut want: Vec<String> = ["app::f", "app::g", "app::h", "lib2::k"]
        .iter()
        .map(|m| {
            let (k, m) = m.split_once("::").expect("pair");
            Finding::UncalledModule {
                krate: k.into(),
                module: m.into(),
            }
            .to_string()
        })
        .collect();
    want.sort();
    assert_eq!(got, want);
    // A live caller of f wires all four.
    s.write("crates/app/src/r.rs", "pub fn go() { crate::f::f(); }\n");
    assert_eq!(run(&s), Vec::<String>::new());
}

#[test]
fn a_caller_only_in_a_tool_does_not_wire_a_served_module() {
    let s = Scratch::new();
    krate(&s, "core", &[], &[], "pub mod a;\n");
    s.write("crates/core/src/a.rs", "pub fn go() {}\n");
    krate(&s, "app", &["core"], &[], "");
    krate(
        &s,
        "bench",
        &["core"],
        &[],
        "pub fn b() { core::a::go(); }\n",
    );
    workspace(
        &s,
        &["app", "core", "bench"],
        "| bench | tool | by hand | |\n",
    );
    let f = check_wiring(s.root()).expect("runs");
    assert_eq!(
        f,
        vec![Finding::UncalledModule {
            krate: "core".into(),
            module: "a".into()
        }]
    );
}

#[test]
fn a_tools_own_modules_are_checked_against_the_tool() {
    let s = Scratch::new();
    krate(&s, "app", &[], &[], "");
    krate(&s, "bench", &[], &[], "pub mod used;\npub mod unused;\n");
    s.write("crates/bench/src/used.rs", "pub fn u() {}\n");
    s.write("crates/bench/src/unused.rs", "pub fn v() {}\n");
    s.write(
        "crates/bench/src/main.rs",
        "fn main() { bench::used::u(); }\n",
    );
    workspace(&s, &["app", "bench"], "| bench | tool | by hand | |\n");
    let f = check_wiring(s.root()).expect("runs");
    assert_eq!(
        f,
        vec![Finding::UncalledModule {
            krate: "bench".into(),
            module: "unused".into()
        }]
    );
}

#[test]
fn unknown_items_and_bad_tables_fail() {
    let s = Scratch::new();
    krate(&s, "app", &[], &[], "");
    workspace(
        &s,
        &["app"],
        "| ghost | crate | x | y |\n| app::nope | module | x | y |\n| app --x | flag | off | y |\n",
    );
    let f = check_wiring(s.root()).expect("runs");
    assert_eq!(f.len(), 2, "{f:?}");
    assert!(f.iter().all(|x| matches!(x, Finding::UnknownItem { .. })));

    workspace(&s, &["app"], "| app::a | module | built | |\n");
    let e = check_wiring(s.root()).unwrap_err();
    assert!(e.contains("must say what is owed"), "{e}");

    workspace(&s, &["app"], "| x | widget | built | y |\n");
    let e = check_wiring(s.root()).unwrap_err();
    assert!(e.contains("is not entry"), "{e}");

    s.write("ONE_MIND.md", "# doc\n\n## 9. Results ledger\n");
    let e = check_wiring(s.root()).unwrap_err();
    assert!(e.contains("no §8.7"), "{e}");
}

#[test]
fn clean_keeps_offsets_and_blanks_only_comments_literals_and_tests() {
    let src = "let a = 'x'; let l: &'static str = \"q//\"; // c\n\
               fn f<'a>(x: &'a u8) {} /* n /* m */ */ let b = b'\\n';\n\
               #[cfg(test)]\n#[allow(dead_code)]\nfn t() { keep(); }\nfn after() {}\n";
    let out = clean(src);
    assert_eq!(out.len(), src.len());
    assert_eq!(out.matches('\n').count(), src.matches('\n').count());
    assert!(out.contains("fn f<'a>(x: &'a u8)"));
    assert!(out.contains("&'static str"));
    assert!(!out.contains("q//"));
    assert!(!out.contains("keep"));
    assert!(out.contains("fn after() {}"));
    assert!(!out.contains("/*"));
}
