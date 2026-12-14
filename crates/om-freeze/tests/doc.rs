//! Integration tests for `check doc` (packet H-2, gates G-DOC-1 and G-DOC-3).

use om_freeze::doc::{
    check_doc, check_doc_with, Finding as DocFinding, ALLOWED_MARKDOWN, ALLOWED_ROOT_DIRS,
    ALLOWED_ROOT_FILES,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

struct Scratch {
    path: PathBuf,
}

impl Scratch {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "om-freeze-h2-{prefix}-{}-{nanos}-{n}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create scratch");
        Self { path: dir }
    }
    fn root(&self) -> &Path {
        &self.path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Populate a scratch root with the minimum of allowed root files and dirs.
/// `.git` is on both lists because real worktrees have it as a file and
/// plain checkouts as a directory. Tests use the directory form here (and
/// a separate test uses the file form).
fn populate_clean(root: &Path) {
    for f in ALLOWED_ROOT_FILES {
        if *f == ".git" {
            continue;
        }
        fs::write(root.join(f), b"").unwrap();
    }
    for d in ALLOWED_ROOT_DIRS {
        fs::create_dir_all(root.join(d)).unwrap();
    }
}

#[test]
fn a_clean_tree_passes() {
    let scratch = Scratch::new("clean");
    populate_clean(scratch.root());
    let findings = check_doc(scratch.root()).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn a_planted_second_design_document_fails_by_name() {
    let scratch = Scratch::new("second-doc");
    populate_clean(scratch.root());
    // Plant a second plan-like markdown under a crate.
    let planted = scratch.root().join("crates/om-fake/DESIGN.md");
    fs::create_dir_all(planted.parent().unwrap()).unwrap();
    fs::write(&planted, b"# Design\n").unwrap();
    let findings = check_doc(scratch.root()).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, DocFinding::StrayMarkdown { file } if file == &planted)),
        "{findings:?}"
    );
}

#[test]
fn a_planted_loose_root_file_fails_by_name() {
    let scratch = Scratch::new("loose-file");
    populate_clean(scratch.root());
    let planted = scratch.root().join("notes.txt");
    fs::write(&planted, b"stray note\n").unwrap();
    let findings = check_doc(scratch.root()).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, DocFinding::LooseRootFile { file } if file == &planted)),
        "{findings:?}"
    );
}

#[test]
fn a_planted_loose_root_dir_fails_by_name() {
    let scratch = Scratch::new("loose-dir");
    populate_clean(scratch.root());
    let planted = scratch.root().join("docs");
    fs::create_dir_all(&planted).unwrap();
    let findings = check_doc(scratch.root()).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, DocFinding::LooseRootDir { dir } if dir == &planted)),
        "{findings:?}"
    );
}

#[test]
fn a_per_crate_readme_is_allowed() {
    let scratch = Scratch::new("crate-readme");
    populate_clean(scratch.root());
    let readme = scratch.root().join("crates/om-fake/README.md");
    fs::create_dir_all(readme.parent().unwrap()).unwrap();
    fs::write(&readme, b"om-fake\n").unwrap();
    let findings = check_doc(scratch.root()).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn a_stray_md_in_a_nested_crate_subdir_is_caught() {
    let scratch = Scratch::new("nested-md");
    populate_clean(scratch.root());
    let stray = scratch.root().join("crates/om-fake/docs/NOTES.md");
    fs::create_dir_all(stray.parent().unwrap()).unwrap();
    fs::write(&stray, b"notes\n").unwrap();
    let findings = check_doc(scratch.root()).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, DocFinding::StrayMarkdown { file } if file == &stray)),
        "{findings:?}"
    );
}

#[test]
fn a_target_or_git_subdir_inside_a_crate_is_skipped() {
    let scratch = Scratch::new("skip-target");
    populate_clean(scratch.root());
    let hidden_md = scratch.root().join("crates/om-fake/target/release/x.md");
    fs::create_dir_all(hidden_md.parent().unwrap()).unwrap();
    fs::write(&hidden_md, b"build output\n").unwrap();
    let dotgit_md = scratch.root().join("crates/om-fake/.git/HEAD.md");
    fs::create_dir_all(dotgit_md.parent().unwrap()).unwrap();
    fs::write(&dotgit_md, b"vcs md\n").unwrap();
    let findings = check_doc(scratch.root()).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn allowed_lists_are_known_to_the_tests() {
    // A guard: a change to the default allowed lists is seen by the tests
    // and surfaces in the next run instead of silently passing.
    assert!(ALLOWED_MARKDOWN.contains(&"ONE_MIND.md"));
    assert!(ALLOWED_MARKDOWN.contains(&"README.md"));
    assert!(ALLOWED_MARKDOWN.contains(&"FRONTIER.md"));
    assert!(ALLOWED_ROOT_FILES.contains(&"ONE_MIND.md"));
    assert!(ALLOWED_ROOT_FILES.contains(&"preregistrations.freeze"));
    assert!(ALLOWED_ROOT_DIRS.contains(&"crates"));
    assert!(ALLOWED_ROOT_DIRS.contains(&"evidence"));
}

#[test]
fn check_doc_with_explicit_lists_is_used_by_the_tests_above() {
    // One call with explicit lists to pin the alternate entry point.
    let scratch = Scratch::new("explicit");
    populate_clean(scratch.root());
    let findings = check_doc_with(
        scratch.root(),
        ALLOWED_ROOT_FILES,
        ALLOWED_ROOT_DIRS,
        ALLOWED_MARKDOWN,
    )
    .unwrap();
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn a_root_dot_git_file_the_worktree_form_is_allowed() {
    let scratch = Scratch::new("worktree-dotgit");
    // Populate every allowed root file and dir except `.git`: write `.git`
    // as a worktree pointer file afterwards and run the scan.
    for f in ALLOWED_ROOT_FILES {
        if *f == ".git" {
            continue;
        }
        fs::write(scratch.root().join(f), b"").unwrap();
    }
    for d in ALLOWED_ROOT_DIRS {
        if *d == ".git" {
            continue;
        }
        fs::create_dir_all(scratch.root().join(d)).unwrap();
    }
    fs::write(
        scratch.root().join(".git"),
        b"gitdir: /some/path/.git/worktrees/x\n",
    )
    .unwrap();
    let findings = check_doc(scratch.root()).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn check_doc_on_the_real_workspace_root_passes_today() {
    let root = workspace_root();
    let findings = check_doc(&root).unwrap();
    assert!(
        findings.is_empty(),
        "main must pass check doc today; got:\n{}",
        findings
            .iter()
            .map(|f| format!("  {f}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
}

fn workspace_root() -> PathBuf {
    let mut dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    loop {
        if dir.join("Cargo.toml").exists() {
            let body = fs::read_to_string(dir.join("Cargo.toml")).unwrap();
            if body.contains("crates/om-freeze") {
                return dir;
            }
        }
        if !dir.pop() {
            panic!("could not find workspace root");
        }
    }
}
