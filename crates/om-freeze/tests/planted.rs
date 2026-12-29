//! Faults planted in small trees, one test for each way a gate let a change
//! through that it should stop. The findings are those of
//! `.10x/notes/SITREP.md`.
//!
//! Provenance: written in this repository for the crate audit of 2026-12-29.

use om_freeze::claims::check_claims_from_doc;
use om_freeze::doc::check_ledger;
use om_freeze::{
    block, check_boundary_paths, check_boundary_with_doc, check_doc_with,
    check_intake_parity_with_doc, check_prov_syn_with, check_wiring, enter, sha256_hex,
    verify_root, FREEZE_FILE,
};
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

struct Tree(PathBuf);

impl Tree {
    fn new() -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "om-freeze-planted-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Tree(dir)
    }

    fn write(&self, rel: &str, text: &str) {
        let p = self.0.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, text).unwrap();
    }

    fn git(&self, args: &[&str]) -> String {
        git_in(&self.0, args)
    }

    fn commit(&self) {
        self.git(&["add", "-A"]);
        self.git(&["commit", "--quiet", "--allow-empty", "-m", "c"]);
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn git_in(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .args(["-c", "user.name=t", "-c", "user.email=t@example.invalid"])
        .args([
            "-c",
            "commit.gpgsign=false",
            "-c",
            "init.defaultBranch=main",
        ])
        .args(args)
        .current_dir(dir)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

/// A refusal is an error or at least one finding.
fn refused<T: std::fmt::Debug>(r: Result<Vec<T>, String>) -> String {
    match r {
        Err(e) => e,
        Ok(f) => {
            assert!(!f.is_empty(), "the gate passed");
            format!("{f:?}")
        }
    }
}

const LEDGER: &str = "\
## 9. Results ledger

| Row | Date | Claim | Label | Tier | Commit | Evidence | Reproduce |
|---|---|---|---|---|---|---|---|
| R-001 | d | c | MEASURED | T-CPU | `aaa` | e | r |

### 9.1 Claims table

| Claim | Row | Tier |
|---|---|---|
| A claim. | R-001 | T-CPU |

## 10. Next
";

#[test]
fn fz1_a_quoted_heading_is_not_the_ledger() {
    let doc = format!(
        "## 1. About\n\nSee `## 9. ` below.\n\n| Row | Date | Claim | Label | Tier |\n|---|---|---|---|---|\n| R-777 | d | c | MEASURED | T-CPU |\n\n## 2. More\n\n{LEDGER}"
    )
    .replace("| R-001 | T-CPU |\n", "| R-777 | T-CPU |\n");
    refused(check_claims_from_doc(&doc));
}

#[test]
fn fz1_claim_rows_that_cannot_be_read_are_refused() {
    for bad in [
        "| Another claim. | R-404 |\n",
        "Another claim. | R-404 | T-CPU |\n",
    ] {
        let doc = LEDGER.replace("R-001 | T-CPU |\n", &format!("R-001 | T-CPU |\n{bad}"));
        refused(check_claims_from_doc(&doc));
    }
    let doc = LEDGER
        .replace("### 9.1 Claims", "### 9.1. Claims")
        .replace("| R-001 | T-CPU |\n", "| R-404 | T-CPU |\n");
    refused(check_claims_from_doc(&doc));
    refused(check_claims_from_doc(
        &LEDGER.replace("| MEASURED |", "| MEASUREDNOT |"),
    ));
    assert_eq!(check_claims_from_doc(LEDGER).unwrap(), []);
}

#[test]
fn fz2_a_ledger_row_after_a_gap_is_still_read() {
    let t = Tree::new();
    t.git(&["init", "--quiet"]);
    t.write("e", "x");
    t.commit();
    let head = t.git(&["rev-parse", "HEAD"]);
    let labels = "### 0.2 Labels\n\n| Label | Meaning |\n|---|---|\n| **MEASURED** | m |\n\n";
    let good = format!("| R-001 | d | c | MEASURED | T-CPU | `{head}` | `./e` | `true` |\n");
    let bad = "| R-002 | d | c | MEASURED | T-CPU | `0000000` | `./e` | `true` |\n";
    for gap in ["\n", "  ", "\nNote.\n\n"] {
        let doc = format!("{labels}{LEDGER}").replace(
            "| R-001 | d | c | MEASURED | T-CPU | `aaa` | e | r |\n",
            &format!("{good}{gap}{bad}"),
        );
        let text = refused(check_ledger(&t.0, &doc));
        assert!(text.contains("R-002"), "{text}");
    }
}

#[test]
fn fz12_a_ledger_that_ends_in_a_heading_mark_does_not_panic() {
    let doc = LEDGER.split("### 9.1").next().unwrap().to_string() + "\n## ";
    let _ = check_claims_from_doc(&doc);
}

#[test]
fn fz3_no_form_of_a_forbidden_dependency_passes() {
    for manifest in [
        "dependencies = { serde_json = \"1\" }\n[package]\nname = \"x\"\n",
        "dependencies.serde_json = \"1\"\n[package]\nname = \"x\"\n",
        "[package]\nname = \"x\"\n[dependencies]\n\"serde\\u005fjson\" = \"1\"\n",
        "[package]\nname = \"x\"\n[dependencies]\nj = { package = \"serde\\u005fjson\", version = \"1\" }\n",
        "[package]\nname = \"x\"\n[\"dependencie\\u0073\"]\nserde_json = \"1\"\n",
        "target = { 'cfg(unix)' = { dependencies = { serde_json = \"1\" } } }\n",
    ] {
        let t = Tree::new();
        t.write("crates/x/Cargo.toml", manifest);
        let text = refused(check_boundary_paths(&t.0, &["crates/x"]));
        assert!(text.contains("Cargo.toml"), "{manifest}: {text}");
    }
}

#[test]
fn fz4_a_word_after_a_quote_is_still_seen() {
    for (file, code) in [
        (
            "a.rs",
            "let q = '\"'; /* */\nlet s = \"/*\";\nlet zzword = 1;\n",
        ),
        (
            "b.rs",
            "let r = r#\"a \" b\"#; let s = \"/*\";\nlet zzword = 1;\n",
        ),
        ("c.rs", "let s = \"one\ntwo /*\n\";\nlet zzword = 1;\n"),
        (
            "d.cpp",
            "auto r = R\"x(a \" b)x\"; auto s = \"/*\";\nint zzword = 1;\n",
        ),
        ("e.c", "/* /* */ int zzword = 1;\n"),
    ] {
        let t = Tree::new();
        t.write(
            &format!("crates/x/{file}"),
            &format!("// Provenance: t\n{code}"),
        );
        let text = refused(check_prov_syn_with(&t.0, &["crates"], &["zzword"]));
        assert!(text.contains("ForbiddenWord"), "{file}: {text}");
    }
}

#[test]
fn fz5_nothing_hides_from_the_walk() {
    let word = "// Provenance: t\nlet zzword = 1;\n";
    for rel in ["crates/x/src/target/a.rs", "crates/x/src/a.RS"] {
        let t = Tree::new();
        t.write("crates/x/Cargo.toml", "[package]\nname = \"x\"\n");
        t.write(rel, word);
        refused(check_prov_syn_with(&t.0, &["crates"], &["zzword"]));
    }
    let t = Tree::new();
    t.write("outside/a.rs", word);
    fs::create_dir_all(t.0.join("crates/x/src")).unwrap();
    symlink(t.0.join("outside/a.rs"), t.0.join("crates/x/src/a.rs")).unwrap();
    let text = refused(check_prov_syn_with(&t.0, &["crates"], &["zzword"]));
    assert!(text.contains("a.rs"), "{text}");
    fs::remove_file(t.0.join("crates/x/src/a.rs")).unwrap();
    symlink(t.0.join("outside"), t.0.join("loose")).unwrap();
    let text = refused(check_doc_with(&t.0, &[], &["crates", "outside"], &[]));
    assert!(text.contains("loose"), "{text}");
}

#[test]
fn fz5_a_linked_or_unreadably_named_crate_is_seen() {
    let doc = "### 3.2 x\n\nAllowed at the edge:\n\n- `om-e`.\n\n### 3.3 y\n\n```text\nR/\n  crates/\n    om-a  a\n    om-e  e\n```\n";
    let t = Tree::new();
    t.write("crates/om-e/Cargo.toml", "");
    t.write("elsewhere/x.rs", "");
    symlink(t.0.join("elsewhere"), t.0.join("crates/om-a")).unwrap();
    refused(check_boundary_with_doc(&t.0, doc));
    fs::remove_file(t.0.join("crates/om-a")).unwrap();
    t.write("crates/om-a/x.JSON", "{}");
    refused(check_boundary_with_doc(&t.0, doc));
    fs::remove_file(t.0.join("crates/om-a/x.JSON")).unwrap();
    assert_eq!(check_boundary_with_doc(&t.0, doc).unwrap(), []);
    // Apple's file system refuses to make such a name.
    match fs::create_dir(
        t.0.join("crates")
            .join(std::ffi::OsStr::from_bytes(b"om-\xff")),
    ) {
        Ok(()) => {
            refused(check_boundary_with_doc(&t.0, doc));
        }
        Err(e) => assert_eq!(std::env::consts::OS, "macos", "{e}"),
    }
}

/// A repository with one frozen block, entered and committed.
fn frozen() -> Tree {
    let t = Tree::new();
    t.git(&["init", "--quiet"]);
    t.write(
        "ONE_MIND.md",
        "<!-- PREREG:PR-X:BEGIN -->\nFrozen 2026-12-14\nalpha\n<!-- PREREG:PR-X:END -->\n",
    );
    t.commit();
    enter(&t.0, "PR-X", "2026-12-14").unwrap();
    t.commit();
    t.write("other", "x");
    t.commit();
    assert_eq!(verify_root(&t.0).unwrap(), 1);
    t
}

#[test]
fn fz6_verify_refuses_a_shallow_clone() {
    let t = frozen();
    let doc = fs::read_to_string(t.0.join("ONE_MIND.md")).unwrap();
    t.write("ONE_MIND.md", &doc.replace("alpha", "beta"));
    fs::remove_file(t.0.join(FREEZE_FILE)).unwrap();
    t.commit();
    enter(&t.0, "PR-X", "2026-12-14").unwrap();
    t.commit();
    assert!(verify_root(&t.0).unwrap_err().contains("changed entry"));
    let shallow = Tree::new();
    let url = format!("file://{}", t.0.display());
    git_in(&shallow.0, &["clone", "--quiet", "--depth", "2", &url, "c"]);
    let err = verify_root(&shallow.0.join("c")).unwrap_err();
    assert!(err.contains("shallow"), "{err}");
}

#[test]
fn fz7_verify_refuses_a_rewritten_date_and_a_commit_off_the_history() {
    let t = frozen();
    let line = fs::read_to_string(t.0.join(FREEZE_FILE)).unwrap();
    t.write(FREEZE_FILE, &line.replace("2026-12-14", "2026-12-01"));
    let err = verify_root(&t.0).unwrap_err();
    assert!(err.contains("changed entry PR-X"), "{err}");

    let t = Tree::new();
    t.git(&["init", "--quiet"]);
    let doc = "<!-- PREREG:PR-X:BEGIN -->\nFrozen\n<!-- PREREG:PR-X:END -->\n";
    t.write("ONE_MIND.md", doc);
    t.commit();
    t.git(&["checkout", "--quiet", "-b", "side"]);
    t.write("other", "x");
    t.commit();
    let off = t.git(&["rev-parse", "HEAD"]);
    t.git(&["checkout", "--quiet", "main"]);
    let sha = sha256_hex(block(doc, "PR-X").unwrap().as_bytes());
    t.write(FREEZE_FILE, &format!("PR-X {sha} {off} 2026-12-14\n"));
    t.commit();
    let err = verify_root(&t.0).unwrap_err();
    assert!(err.contains("history of HEAD"), "{err}");
}

/// A workspace of an entry crate `om-a` and `om-b` with one module `m`.
fn wired(a_lib: &str, a_deps: &str, members_note: &str) -> Tree {
    let t = Tree::new();
    t.write(
        "Cargo.toml",
        &format!(
            "[workspace]\nmembers = [\n{members_note}  \"crates/om-a\",\n  \"crates/om-b\",\n]\n"
        ),
    );
    t.write(
        "ONE_MIND.md",
        "### 8.7 Wiring\n\n| Item | Kind | State | Owed |\n|---|---|---|---|\n| om-a | entry | - | - |\n",
    );
    t.write(
        "crates/om-a/Cargo.toml",
        &format!("[package]\nname = \"om-a\"\n{a_deps}"),
    );
    t.write("crates/om-a/src/lib.rs", a_lib);
    t.write("crates/om-b/Cargo.toml", "[package]\nname = \"om-b\"\n");
    t.write("crates/om-b/src/lib.rs", "pub mod m;\n");
    t.write("crates/om-b/src/m.rs", "pub fn f() {}\n");
    t
}

const DEPS: &str = "[dependencies]\nom-b = { path = \"../om-b\" }\n";
const CALL: &str = "pub fn g() { om_b::m::f() }\n";

#[test]
fn fz9_a_caller_that_is_never_compiled_wires_nothing() {
    assert_eq!(check_wiring(&wired(CALL, DEPS, "").0).unwrap(), []);
    for lib in [
        "#[cfg(all(test, unix))]\nfn g() { om_b::m::f() }\n",
        "#[cfg(any())]\nfn g() { om_b::m::f() }\n",
        "macro_rules! never { () => { om_b::m::f() }; }\n",
    ] {
        refused(check_wiring(&wired(lib, DEPS, "").0));
    }
    let used = "macro_rules! call { () => { om_b::m::f() }; }\npub fn g() { call!() }\n";
    assert_eq!(check_wiring(&wired(used, DEPS, "").0).unwrap(), []);
}

#[test]
fn fz9_an_optional_dependency_off_by_default_wires_nothing() {
    for deps in [
        "[dependencies]\nom-b = { path = \"../om-b\", optional = true }\n",
        "[dependencies.om-b]\npath = \"../om-b\"\noptional = true\n",
    ] {
        refused(check_wiring(&wired(CALL, deps, "").0));
        let on = format!("[features]\ndefault = [\"x\"]\nx = [\"dep:om-b\"]\n{deps}");
        assert_eq!(check_wiring(&wired(CALL, &on, "").0).unwrap(), []);
    }
}

#[test]
fn fz9_a_bracket_in_a_comment_does_not_end_the_member_list() {
    let t = wired(CALL, DEPS, "  # see [workspace]\n");
    assert_eq!(check_wiring(&t.0).unwrap(), []);
}

const INTAKE: &str = "## 4. Intake\n\n### 4.6 Records\n\n| Record | I1 |\n|---|---|\n| IR-X | `sandbox/x/MANIFEST.sha256` |\n\n## 5. Gates\n";

#[test]
fn fz10_a_manifest_holds_the_copy_and_nothing_else() {
    let t = Tree::new();
    let sum = sha256_hex(b"a\n");
    t.write("sandbox/x/a.rs", "a\n");
    t.write("evidence/e.txt", "a\n");
    let run = |manifest: &str| {
        t.write("sandbox/x/MANIFEST.sha256", manifest);
        check_intake_parity_with_doc(&t.0, INTAKE)
    };
    let listed = format!("{sum}  a.rs\n");
    assert_eq!(run(&listed).unwrap(), []);
    refused(run("# nothing\n"));
    let text = refused(run(&format!("{listed}{sum}  ../../evidence/e.txt\n")));
    assert!(text.contains("line: 2"), "{text}");

    t.write("sandbox/x/harness/run.rs", "ours\n");
    t.write("sandbox/x/parity/cases.txt", "ours\n");
    assert_eq!(run(&listed).unwrap(), []);
    t.write("sandbox/x/src/extra.rs", "not listed\n");
    let text = refused(run(&listed));
    assert!(text.contains("src/extra.rs"), "{text}");
    fs::remove_file(t.0.join("sandbox/x/src/extra.rs")).unwrap();

    fs::remove_file(t.0.join("sandbox/x/a.rs")).unwrap();
    symlink(t.0.join("evidence/e.txt"), t.0.join("sandbox/x/a.rs")).unwrap();
    refused(run(&listed));
}

// The findings of the review of the fix round, F1 to F24.

#[test]
fn f1_only_a_fence_opens_a_fenced_block() {
    let bad = LEDGER.replace("| R-001 | T-CPU |\n", "| R-404 | T-CPU |\n");
    for before in [
        "```x``` is code\n",
        "````\n```\n````\n",
        "~~~\n```\n~~~\n",
        "``` a ` b\n",
    ] {
        let doc = bad.replace("## 9. Results", &format!("{before}\n## 9. Results"));
        let text = refused(check_claims_from_doc(&doc));
        assert!(text.contains("R-404"), "{before}: {text}");
    }
    let without = LEDGER.split("### 9.1").next().unwrap();
    assert!(check_claims_from_doc(without).is_err());
}

#[test]
fn f10_no_claim_passes_unread() {
    for under in [
        "Another claim on R-404\n",
        "a `b | R-404 | T-CPU\n",
        "`x | R-404 | y`\n",
        "\na ` b | R-404 | T-CPU\n",
    ] {
        let doc = LEDGER.replace("R-001 | T-CPU |\n", &format!("R-001 | T-CPU |\n{under}"));
        let text = refused(check_claims_from_doc(&doc));
        assert!(!text.is_empty(), "{under}");
    }
    let spaced = LEDGER
        .replace("### 9.1 Claims", "###  9.1 Claims")
        .replace("| R-001 | T-CPU |\n", "| R-404 | T-CPU |\n");
    let text = refused(check_claims_from_doc(&spaced));
    assert!(text.contains("R-404"), "{text}");
    for label in ["MEASURED_NOT", "MEASURED-not", "MEASURED not"] {
        refused(check_claims_from_doc(
            &LEDGER.replace("| MEASURED |", &format!("| {label} |")),
        ));
    }
    let base = LEDGER.replace("| MEASURED |", "| MEASURED (baseline) |");
    assert_eq!(check_claims_from_doc(&base).unwrap(), []);
    let escaped = LEDGER.replace("| d | c |", "| d | a \\| b |");
    assert_eq!(check_claims_from_doc(&escaped).unwrap(), []);
}

#[test]
fn f2_no_manifest_form_and_no_folder_hides_a_dependency() {
    let member = "[package]\nname = \"x\"\n";
    let js = "[package]\nname = \"x\"\n[dependencies]\njs.workspace = true\n";
    for (root, manifest) in [
        (
            "",
            format!(
                "{member}[target]\n'cfg(unix)' = {{ dependencies = {{ serde_json = \"1\" }} }}\n"
            ),
        ),
        (
            "",
            format!("{member}[dev_dependencies]\nserde_json = \"1\"\n"),
        ),
        (
            "",
            format!("{member}[build_dependencies]\nserde_json = \"1\"\n"),
        ),
        (
            "[workspace.dependencies]\njs = { package = \"serde\\u005fjson\" }\n",
            js.into(),
        ),
        (
            "[workspace]\ndependencies = { js = { package = \"serde_json\" } }\n",
            js.into(),
        ),
        (
            "[workspace]\ndependencies.js = { package = \"serde_json\" }\n",
            js.into(),
        ),
    ] {
        let t = Tree::new();
        t.write("Cargo.toml", root);
        t.write("crates/x/Cargo.toml", &manifest);
        refused(check_boundary_paths(&t.0, &["crates/x"]));
    }
    let doc = "### 3.2 x\n\nAllowed at the edge:\n\n- `om-e`.\n\n### 3.3 y\n\n```text\nR/\n  crates/\n    om-a  a\n    om-e  e\n```\n";
    let t = Tree::new();
    t.write("crates/om-e/Cargo.toml", "");
    t.write("crates/om-a/x.rs", "");
    assert_eq!(check_boundary_with_doc(&t.0, doc).unwrap(), []);
    for hidden in [
        "crates/target/Cargo.toml",
        "crates/.z/Cargo.toml",
        "crates/om-a/.json",
        "crates/om-a/target/x.json",
    ] {
        t.write(hidden, "");
        refused(check_boundary_with_doc(&t.0, doc));
        let top = t.0.join(
            hidden
                .split('/')
                .take(if hidden.contains("om-a") { 3 } else { 2 })
                .collect::<Vec<_>>()
                .join("/"),
        );
        let _ = fs::remove_file(&top);
        let _ = fs::remove_dir_all(&top);
    }
    // Build output that git ignores is not a source.
    t.git(&["init", "--quiet"]);
    t.write(".gitignore", "target/\n");
    t.write("crates/om-a/target/x.json", "");
    t.write("crates/target/y", "");
    assert_eq!(check_boundary_with_doc(&t.0, doc).unwrap(), []);
}

#[test]
fn f7_an_invented_digest_and_a_path_out_of_the_tree_are_findings() {
    let t = Tree::new();
    t.git(&["init", "--quiet"]);
    t.write("a/e", "x");
    t.commit();
    let head = t.git(&["rev-parse", "HEAD"]);
    let labels = "### 0.2 Labels\n\n| Label | Meaning |\n|---|---|\n| **MEASURED** | m |\n\n";
    let run = |commit: &str, evidence: &str| {
        let row =
            format!("| R-001 | d | c | MEASURED | T-CPU | {commit} | {evidence} | `true` |\n");
        let doc = format!("{labels}{LEDGER}").replace(
            "| R-001 | d | c | MEASURED | T-CPU | `aaa` | e | r |\n",
            &row,
        );
        check_ledger(&t.0, &doc)
    };
    let good = format!("`{head}`");
    assert_eq!(run(&good, "`a/e`").unwrap(), []);
    refused(run(&format!("{good} `{}`", "ab".repeat(32)), "`a/e`"));
    for path in ["`../../../../etc/hosts`", "`a/../a/e`", "`/etc/hosts`"] {
        let text = refused(run(&good, &format!("`a/e` {path}")));
        assert!(text.contains("Evidence"), "{path}: {text}");
    }
}

#[test]
fn f8_an_entry_rewritten_on_a_side_branch_is_seen() {
    let t = frozen();
    t.git(&["checkout", "--quiet", "-b", "side"]);
    let doc = fs::read_to_string(t.0.join("ONE_MIND.md")).unwrap();
    let block_y = "<!-- PREREG:PR-Y:BEGIN -->\nFrozen 2026-12-14\none\n<!-- PREREG:PR-Y:END -->\n";
    let kept = fs::read_to_string(t.0.join(FREEZE_FILE)).unwrap();
    t.write("ONE_MIND.md", &format!("{doc}{block_y}"));
    t.commit();
    enter(&t.0, "PR-Y", "2026-12-14").unwrap();
    t.commit();
    t.write(
        "ONE_MIND.md",
        &format!("{doc}{}", block_y.replace("one", "two")),
    );
    t.write(FREEZE_FILE, &kept);
    t.commit();
    enter(&t.0, "PR-Y", "2026-12-14").unwrap();
    t.commit();
    t.git(&["checkout", "--quiet", "main"]);
    t.git(&["merge", "--quiet", "--no-ff", "-m", "m", "side"]);
    let err = verify_root(&t.0).unwrap_err();
    assert!(err.contains("changed entry PR-Y"), "{err}");
}

#[test]
fn f22_a_replaced_history_does_not_change_what_verify_reads() {
    let t = frozen();
    let doc = fs::read_to_string(t.0.join("ONE_MIND.md")).unwrap();
    t.write("ONE_MIND.md", &doc.replace("alpha", "beta"));
    fs::remove_file(t.0.join(FREEZE_FILE)).unwrap();
    t.commit();
    let cut = t.git(&["rev-parse", "HEAD"]);
    enter(&t.0, "PR-X", "2026-12-14").unwrap();
    t.commit();
    assert!(verify_root(&t.0).is_err());
    t.git(&["replace", "--graft", &cut]);
    let err = verify_root(&t.0).unwrap_err();
    assert!(err.contains("changed entry"), "{err}");
}

/// Three crates: `om-b` takes `om-c` only with its feature `c`.
fn featured(a_toml: &str) -> Tree {
    let t = wired("pub fn g() { om_b::m::f() }\n", a_toml, "");
    t.write(
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/om-a\", \"crates/om-b\", \"crates/om-c\"]\n",
    );
    t.write(
        "crates/om-b/Cargo.toml",
        "[package]\nname = \"om-b\"\n[dependencies]\nom-c = { path = \"../om-c\", optional = true }\n[features]\nc = [\"dep:om-c\"]\n",
    );
    t.write("crates/om-b/src/m.rs", "pub fn f() { om_c::n::h() }\n");
    t.write("crates/om-c/Cargo.toml", "[package]\nname = \"om-c\"\n");
    t.write("crates/om-c/src/lib.rs", "pub mod n;\n");
    t.write("crates/om-c/src/n.rs", "pub fn h() {}\n");
    t
}

#[test]
fn f9_code_no_build_compiles_wires_nothing() {
    for lib in [
        "#[test]\nfn t() { om_b::m::f() }\n",
        "#[cfg(false)]\nfn g() { om_b::m::f() }\n",
        "#[cfg(test)]\nfn t(_: [u8; 1]) { om_b::m::f() }\n",
        "#![cfg(test)]\nfn g() { om_b::m::f() }\n",
        "mod x {\n    #![cfg(test)]\n    fn g() { om_b::m::f() }\n}\n",
        "macro_rules! r { () => { r!(); om_b::m::f() }; }\n",
        "macro_rules! r ( () => ( om_b::m::f() ); );\n",
    ] {
        let t = wired(lib, DEPS, "");
        let got = refused(check_wiring(&t.0));
        assert!(
            got.contains("om-b") || got.contains("\"m\""),
            "{lib}: {got}"
        );
    }
}

#[test]
fn f9_code_that_is_compiled_still_wires() {
    for lib in [
        "macro_rules! u ( () => (1) );\npub fn g() { om_b::m::f() }\n",
        "pub struct S {\n    #[cfg(test)]\n    a: u8,\n}\npub fn g() { om_b::m::f() }\n",
        "pub enum E {\n    #[cfg(test)]\n    A,\n}\npub fn g() { om_b::m::f() }\n",
        "pub struct S {\n    #[cfg(test)]\n    pub(crate) a: (u8, u8)\n}\npub fn g() { om_b::m::f() }\n",
        "#[cfg(test)]\nfn t<A, B>() {}\npub fn g() { om_b::m::f() }\n",
    ] {
        let t = wired(lib, DEPS, "");
        assert_eq!(check_wiring(&t.0).unwrap(), [], "{lib}");
    }
    let asked = "[dependencies]\nom-b = { path = \"../om-b\", features = [\"c\"] }\n";
    assert_eq!(check_wiring(&featured(asked).0).unwrap(), []);
    let table = "[dependencies.om-b]\npath = \"../om-b\"\nfeatures = [\"c\"]\n";
    assert_eq!(check_wiring(&featured(table).0).unwrap(), []);
    let through =
        "[features]\ndefault = [\"om-b/c\"]\n[dependencies]\nom-b = { path = \"../om-b\" }\n";
    assert_eq!(check_wiring(&featured(through).0).unwrap(), []);
    refused(check_wiring(&featured(DEPS).0));
}

#[test]
fn f9_no_wiring_row_is_ignored() {
    for after in ["\n| om-z | crate | - | x |\n", "om-z | crate | - | x |\n"] {
        let t = wired(CALL, DEPS, "");
        let doc = fs::read_to_string(t.0.join("ONE_MIND.md")).unwrap();
        t.write("ONE_MIND.md", &format!("{doc}{after}"));
        refused(check_wiring(&t.0));
    }
}

#[test]
fn f11_no_word_hides_from_the_scan() {
    for (file, code) in [
        (
            "a.rs",
            "// Provenance: t\nlet c = cr#\"a \" b\"#; let s = \"/*\";\nlet zzword = 1;\n",
        ),
        ("a.sh", "# Provenance: t\necho ${y#z} zzword\n"),
        ("b.sh", "# Provenance: t\necho $# zzword\n"),
        ("a.m", "// Provenance: t\nint zzword;\n"),
        ("a.js", "// Provenance: t\nlet zzword;\n"),
        ("a.cxx", "// Provenance: t\nint zzword;\n"),
        ("a.hh", "// Provenance: t\nint zzword;\n"),
        ("a.inc", "// Provenance: t\nint zzword;\n"),
        ("tool", "#!/bin/sh\n# Provenance: t\nzzword=1\n"),
        ("Dockerfile", "# Provenance: t\nRUN zzword\n"),
        ("zzword_a.rs", "// Provenance: t\n"),
        ("zzword/a.rs", "// Provenance: t\n"),
        ("Cargo.toml", "[features]\nzzword = []\n"),
    ] {
        let t = Tree::new();
        t.write(&format!("crates/x/{file}"), code);
        let text = refused(check_prov_syn_with(&t.0, &["crates"], &["zzword"]));
        assert!(text.contains("ForbiddenWord"), "{file}: {text}");
    }
}

#[test]
fn f23_an_unread_row_or_an_unlisted_copy_is_refused() {
    let t = Tree::new();
    t.write("sandbox/x/a.rs", "a\n");
    let sum = sha256_hex(b"a\n");
    t.write("sandbox/x/MANIFEST.sha256", &format!("{sum}  a.rs\n"));
    let extra = INTAKE.replace("sha256` |\n", "sha256` |\nIR-Y | `sandbox/nowhere/a` |\n");
    refused(check_intake_parity_with_doc(&t.0, &extra));
    t.write("sandbox/y/a.rs", "a\n");
    let text = refused(check_intake_parity_with_doc(&t.0, INTAKE));
    assert!(text.contains("sandbox/y"), "{text}");

    let holes = [("H-A-01", "1")];
    let doc = "### 8.6 Holes\n\n| Hole | Specified in |\n|---|---|\n| H-A-01 | §1 |\n";
    om_freeze::check_holes(doc, &holes).unwrap();
    for more in ["H-B-01 | §1 |\n", "\nH-B-01 | §1\n"] {
        assert!(
            om_freeze::check_holes(&format!("{doc}{more}"), &holes).is_err(),
            "{more}"
        );
    }
}

#[test]
fn f24_honest_input_is_not_refused() {
    let t = Tree::new();
    t.write("sandbox/x/a.rs", "a\n");
    let sum = sha256_hex(b"a\n");
    t.write("sandbox/x/MANIFEST.sha256", &format!("{sum} *a.rs\n"));
    assert_eq!(check_intake_parity_with_doc(&t.0, INTAKE).unwrap(), []);
    for manifest in [
        "[package]\nname = \"x\"\n[package.metadata.dependencies]\njson = 1\nserde_json = 1\n",
        "[package]\nname = \"x\"\n[dependencies]\na = { path = \"..\\\\a\" }\n",
    ] {
        t.write("crates/x/Cargo.toml", manifest);
        assert_eq!(
            check_boundary_paths(&t.0, &["crates/x"]).unwrap(),
            [],
            "{manifest}"
        );
    }
    let t = Tree::new();
    t.write(
        "crates/x/a.cpp",
        "// Provenance: t\n// a path \\\nzzword\nint a;\n",
    );
    assert_eq!(
        check_prov_syn_with(&t.0, &["crates"], &["zzword"]).unwrap(),
        []
    );
}
