//! Integration tests for `check doc` (packet H-2, gates G-DOC-1 and G-DOC-3).
//!
//! Provenance: written in this repository (packets H-2 and K-5, ONE_MIND.md §8.4.5, §8.4.6).

mod common;
use common::*;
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

/// The layout half of `check doc` (G-DOC-1) with the default lists.
fn layout(root: &Path) -> Result<Vec<DocFinding>, String> {
    check_doc_with(
        root,
        ALLOWED_ROOT_FILES,
        ALLOWED_ROOT_DIRS,
        ALLOWED_MARKDOWN,
    )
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
    let findings = layout(scratch.root()).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn a_planted_second_design_document_fails_by_name() {
    let scratch = Scratch::new("second-doc");
    populate_clean(scratch.root());
    // Plant a second plan-like markdown under a crate.
    let planted = scratch.root().join("crates/om-other/DESIGN.md");
    fs::create_dir_all(planted.parent().unwrap()).unwrap();
    fs::write(&planted, b"# Design\n").unwrap();
    let findings = layout(scratch.root()).unwrap();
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
    let findings = layout(scratch.root()).unwrap();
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
    let findings = layout(scratch.root()).unwrap();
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
    let readme = scratch.root().join("crates/om-other/README.md");
    fs::create_dir_all(readme.parent().unwrap()).unwrap();
    fs::write(&readme, b"om-other\n").unwrap();
    let findings = layout(scratch.root()).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn a_stray_md_in_a_nested_crate_subdir_is_caught() {
    let scratch = Scratch::new("nested-md");
    populate_clean(scratch.root());
    let stray = scratch.root().join("crates/om-other/docs/NOTES.md");
    fs::create_dir_all(stray.parent().unwrap()).unwrap();
    fs::write(&stray, b"notes\n").unwrap();
    let findings = layout(scratch.root()).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, DocFinding::StrayMarkdown { file } if file == &stray)),
        "{findings:?}"
    );
}

/// The owner's exception of 2026-12-27: a crate's audit notes, there and nowhere else.
#[test]
fn a_crate_audit_note_is_allowed_only_in_its_notes_folder() {
    let scratch = Scratch::new("audit-notes");
    populate_clean(scratch.root());
    let put = |p: &str| {
        let path = scratch.root().join(p);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"notes\n").unwrap();
        path
    };
    put("crates/om-other/.10x/notes/SITREP.md");
    assert_eq!(layout(scratch.root()).unwrap(), []);
    for stray in [
        "crates/om-other/.10x/status.md",
        "crates/om-other/.10x/notes/deep/plan.md",
        "crates/om-other/.10x/decisions/plan.md",
        "crates/om-other/docs/notes/plan.md",
        "crates/om-other/src/.10x/notes/plan.md",
        "crates/.10x/notes/plan.md",
    ] {
        let file = put(stray);
        assert_eq!(
            layout(scratch.root()).unwrap(),
            [DocFinding::StrayMarkdown { file: file.clone() }]
        );
        fs::remove_file(file).unwrap();
    }
}

#[test]
fn a_target_or_git_subdir_inside_a_crate_is_skipped() {
    let scratch = Scratch::new("skip-target");
    populate_clean(scratch.root());
    common::ignore_target(scratch.root());
    let hidden_md = scratch.root().join("crates/om-other/target/release/x.md");
    fs::create_dir_all(hidden_md.parent().unwrap()).unwrap();
    fs::write(&hidden_md, b"build output\n").unwrap();
    let dotgit_md = scratch.root().join("crates/om-other/.git/HEAD.md");
    fs::create_dir_all(dotgit_md.parent().unwrap()).unwrap();
    fs::write(&dotgit_md, b"vcs md\n").unwrap();
    let findings = layout(scratch.root()).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn the_ci_workflow_directory_at_the_root_is_allowed_and_a_look_alike_is_not() {
    // H-5 puts the CI workflow in `.github/workflows/`; §3.3 lists `.github/`.
    // The allowance is that one name: a neighbour spelled alike is a loose dir.
    let scratch = Scratch::new("dot-github");
    populate_clean(scratch.root());
    fs::create_dir_all(scratch.root().join(".github/workflows")).unwrap();
    fs::write(
        scratch.root().join(".github/workflows/gate.yml"),
        b"name: gate\n",
    )
    .unwrap();
    let findings = layout(scratch.root()).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
    let planted = scratch.root().join(".gitlab");
    fs::create_dir_all(&planted).unwrap();
    let findings = layout(scratch.root()).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, DocFinding::LooseRootDir { dir } if dir == &planted)),
        "{findings:?}"
    );
}

#[test]
fn the_adjustment_log_directory_at_the_root_is_allowed_and_a_look_alike_is_not() {
    // §11 rows of a pull request travel as `adjustment-log/<date>-<topic>.row`
    // until `scripts/docs/fold_log.py` folds them (§3.3). The CI gate folds
    // before `check doc`, so CI never sees the directory; this test does.
    let scratch = Scratch::new("adjustment-log");
    populate_clean(scratch.root());
    fs::create_dir_all(scratch.root().join("adjustment-log")).unwrap();
    fs::write(
        scratch.root().join("adjustment-log/2026-12-18-x.row"),
        b"| 2026-12-18 | a | b |\n",
    )
    .unwrap();
    let findings = layout(scratch.root()).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
    let planted = scratch.root().join("adjustment-logs");
    fs::create_dir_all(&planted).unwrap();
    let findings = layout(scratch.root()).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, DocFinding::LooseRootDir { dir } if dir == &planted)),
        "{findings:?}"
    );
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
    assert!(ALLOWED_ROOT_DIRS.contains(&".github"));
    assert!(ALLOWED_ROOT_DIRS.contains(&"adjustment-log"));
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
    let findings = layout(scratch.root()).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
}

/// The live checker runs on the live root and reports in the right form. It
/// asserts nothing about which violations exist.
#[test]
fn check_doc_layout_on_the_live_root_runs_and_names_its_gate() {
    let root = workspace_root();
    let findings = layout(&root).unwrap();
    for f in &findings {
        assert!(f.to_string().contains("G-DOC-1"), "{f}");
    }
}

// ---------------------------------------------------------------------------
// K-5: G-DOC-3, the ledger of section 9.
// ---------------------------------------------------------------------------

/// Run git in `root` with a fixed identity; returns trimmed stdout.
fn git(root: &Path, args: &[&str]) -> String {
    let out = std::process::Command::new("git")
        .current_dir(root)
        .args([
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.invalid",
            "-c",
            "commit.gpgsign=false",
        ])
        .args(args)
        .output()
        .expect("git runs");
    assert!(
        out.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

/// A root with the allowed layout (no `.git`), the files a ledger row can
/// point at, and one commit. Returns the short id of that commit.
fn ledger_root(scratch: &Scratch) -> String {
    let root = scratch.root();
    for f in ALLOWED_ROOT_FILES {
        if *f != ".git" {
            fs::write(root.join(f), b"").unwrap();
        }
    }
    for d in ALLOWED_ROOT_DIRS {
        if *d != ".git" {
            fs::create_dir_all(root.join(d)).unwrap();
        }
    }
    fs::create_dir_all(root.join("evidence/x")).unwrap();
    fs::write(root.join("evidence/x/receipt.txt"), b"receipt\n").unwrap();
    fs::create_dir_all(root.join("scripts")).unwrap();
    fs::write(root.join("scripts/run.sh"), b"true\n").unwrap();
    git(root, &["init", "-q"]);
    git(root, &["add", "-A"]);
    git(root, &["commit", "-q", "-m", "first"]);
    git(root, &["rev-parse", "--short=7", "HEAD"])
}

const LEDGER_HEAD: &str = "### 0.2 Evidence labels\n\n| Label | Meaning |\n|---|---|\n| **MEASURED** | m |\n| **OPEN** | o |\n\n## 9. Results ledger\n\nAppend only.\n\n| Row | Date | Claim | Label | Tier | Commit | Evidence | Reproduce |\n|---|---|---|---|---|---|---|---|\n";

fn ledger_row(id: &str, label: &str, commit: &str, evidence: &str, command: &str) -> String {
    format!(
        "| {id} | 2026-12-15 | a claim | {label} | T-CPU | {commit} | {evidence} | {command} |\n"
    )
}

fn write_ledger(scratch: &Scratch, rows: &[String]) {
    let mut doc = String::from(LEDGER_HEAD);
    for r in rows {
        doc.push_str(r);
    }
    doc.push_str("\n## 10. What we learned\n");
    fs::write(scratch.root().join("ONE_MIND.md"), doc).unwrap();
}

fn texts(findings: &[DocFinding]) -> String {
    findings
        .iter()
        .map(|f| f.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

const GOOD_EVIDENCE: &str = "`evidence/x/receipt.txt`";
const GOOD_COMMAND: &str = "`scripts/run.sh`";

#[test]
fn k5_a_clean_ledger_passes_and_a_short_id_is_resolved() {
    let scratch = Scratch::new("k5-clean");
    let short = ledger_root(&scratch);
    let full = git(scratch.root(), &["rev-parse", "HEAD"]);
    write_ledger(
        &scratch,
        &[
            ledger_row(
                "R-001",
                "MEASURED",
                &format!("`{short}`"),
                GOOD_EVIDENCE,
                GOOD_COMMAND,
            ),
            ledger_row(
                "R-002",
                "MEASURED (baseline)",
                &format!("`{full}` (the full id)"),
                GOOD_EVIDENCE,
                GOOD_COMMAND,
            ),
        ],
    );
    let findings = check_doc(scratch.root()).unwrap();
    assert!(findings.is_empty(), "{}", texts(&findings));
}

#[test]
fn k5_a_row_with_a_missing_evidence_file_fails_by_row_id_and_path() {
    let scratch = Scratch::new("k5-evidence");
    let short = ledger_root(&scratch);
    write_ledger(
        &scratch,
        &[
            ledger_row(
                "R-001",
                "MEASURED",
                &format!("`{short}`"),
                GOOD_EVIDENCE,
                GOOD_COMMAND,
            ),
            ledger_row(
                "R-002",
                "MEASURED",
                &format!("`{short}`"),
                "`evidence/x/gone.txt`",
                GOOD_COMMAND,
            ),
        ],
    );
    let findings = check_doc(scratch.root()).unwrap();
    let text = texts(&findings);
    assert_eq!(findings.len(), 1, "{text}");
    assert!(
        text.contains("R-002") && text.contains("evidence/x/gone.txt") && !text.contains("R-001"),
        "{text}"
    );
}

#[test]
fn k5_a_missing_evidence_path_with_its_literal_reason_passes() {
    let scratch = Scratch::new("k5-reason");
    let short = ledger_root(&scratch);
    write_ledger(
        &scratch,
        &[
            ledger_row(
                "R-001",
                "MEASURED",
                &format!("`{short}`"),
                "`evidence/x/gone.txt` (no longer in the tree; read it in the history)",
                GOOD_COMMAND,
            ),
            ledger_row(
                "R-002",
                "MEASURED",
                &format!("`{short}`"),
                "Command output as reported from the M1; not yet committed as an evidence file",
                GOOD_COMMAND,
            ),
        ],
    );
    let findings = check_doc(scratch.root()).unwrap();
    assert!(findings.is_empty(), "{}", texts(&findings));
}

#[test]
fn k5_an_evidence_cell_with_no_path_and_no_reason_fails_by_row_id() {
    let scratch = Scratch::new("k5-no-evidence");
    let short = ledger_root(&scratch);
    write_ledger(
        &scratch,
        &[ledger_row(
            "R-007",
            "MEASURED",
            &format!("`{short}`"),
            "see above",
            GOOD_COMMAND,
        )],
    );
    let text = texts(&check_doc(scratch.root()).unwrap());
    assert!(
        text.contains("R-007") && text.contains("Evidence"),
        "{text}"
    );
}

#[test]
fn k5_a_row_with_an_unknown_commit_fails_by_row_id_and_id() {
    let scratch = Scratch::new("k5-commit");
    let short = ledger_root(&scratch);
    write_ledger(
        &scratch,
        &[
            ledger_row(
                "R-001",
                "MEASURED",
                &format!("`{short}`"),
                GOOD_EVIDENCE,
                GOOD_COMMAND,
            ),
            ledger_row(
                "R-002",
                "MEASURED",
                "`deadbee`",
                GOOD_EVIDENCE,
                GOOD_COMMAND,
            ),
        ],
    );
    let findings = check_doc(scratch.root()).unwrap();
    let text = texts(&findings);
    assert_eq!(findings.len(), 1, "{text}");
    assert!(
        text.contains("R-002") && text.contains("deadbee") && text.contains("Commit"),
        "{text}"
    );
}

#[test]
fn k5_a_commit_that_exists_but_is_not_in_the_history_of_head_fails() {
    let scratch = Scratch::new("k5-not-ancestor");
    let short = ledger_root(&scratch);
    git(scratch.root(), &["checkout", "-q", "-b", "side"]);
    fs::write(scratch.root().join("side.txt"), b"x\n").unwrap();
    git(scratch.root(), &["add", "-A"]);
    git(scratch.root(), &["commit", "-q", "-m", "side"]);
    let side = git(scratch.root(), &["rev-parse", "--short=7", "HEAD"]);
    git(scratch.root(), &["checkout", "-q", "-"]);
    write_ledger(
        &scratch,
        &[
            ledger_row(
                "R-001",
                "MEASURED",
                &format!("`{short}`"),
                GOOD_EVIDENCE,
                GOOD_COMMAND,
            ),
            ledger_row(
                "R-002",
                "MEASURED",
                &format!("`{side}`"),
                GOOD_EVIDENCE,
                GOOD_COMMAND,
            ),
        ],
    );
    let text = texts(&check_doc(scratch.root()).unwrap());
    assert!(
        text.contains("R-002") && text.contains(&side) && text.contains("history"),
        "{text}"
    );
}

#[test]
fn k5_a_row_with_no_commit_cell_text_fails_by_row_id() {
    let scratch = Scratch::new("k5-no-commit");
    ledger_root(&scratch);
    write_ledger(
        &scratch,
        &[ledger_row(
            "R-003",
            "MEASURED",
            "pending",
            GOOD_EVIDENCE,
            GOOD_COMMAND,
        )],
    );
    let text = texts(&check_doc(scratch.root()).unwrap());
    assert!(text.contains("R-003") && text.contains("Commit"), "{text}");
}

#[test]
fn k5_a_row_with_an_empty_command_fails_by_row_id() {
    let scratch = Scratch::new("k5-command");
    let short = ledger_root(&scratch);
    write_ledger(
        &scratch,
        &[
            ledger_row(
                "R-001",
                "MEASURED",
                &format!("`{short}`"),
                GOOD_EVIDENCE,
                GOOD_COMMAND,
            ),
            ledger_row(
                "R-002",
                "MEASURED",
                &format!("`{short}`"),
                GOOD_EVIDENCE,
                "",
            ),
        ],
    );
    let findings = check_doc(scratch.root()).unwrap();
    let text = texts(&findings);
    assert_eq!(findings.len(), 1, "{text}");
    assert!(
        text.contains("R-002") && text.contains("Reproduce"),
        "{text}"
    );
}

#[test]
fn k5_a_command_that_names_a_script_missing_from_the_tree_fails() {
    let scratch = Scratch::new("k5-script");
    let short = ledger_root(&scratch);
    write_ledger(
        &scratch,
        &[ledger_row(
            "R-004",
            "MEASURED",
            &format!("`{short}`"),
            GOOD_EVIDENCE,
            "`scripts/nope.sh m1`",
        )],
    );
    let text = texts(&check_doc(scratch.root()).unwrap());
    assert!(
        text.contains("R-004") && text.contains("scripts/nope.sh"),
        "{text}"
    );
}

#[test]
fn k5_a_label_that_section_0_2_does_not_define_fails_by_row_id() {
    let scratch = Scratch::new("k5-label");
    let short = ledger_root(&scratch);
    write_ledger(
        &scratch,
        &[
            ledger_row(
                "R-001",
                "PROVEN",
                &format!("`{short}`"),
                GOOD_EVIDENCE,
                GOOD_COMMAND,
            ),
            ledger_row(
                "R-002",
                "",
                &format!("`{short}`"),
                GOOD_EVIDENCE,
                GOOD_COMMAND,
            ),
        ],
    );
    let text = texts(&check_doc(scratch.root()).unwrap());
    assert!(text.contains("R-001") && text.contains("PROVEN"), "{text}");
    assert!(text.contains("R-002") && text.contains("Label"), "{text}");
}

#[test]
fn k5_a_row_whose_cells_do_not_match_the_header_fails_by_row_id() {
    let scratch = Scratch::new("k5-shape");
    ledger_root(&scratch);
    write_ledger(
        &scratch,
        &["| R-009 | 2026-12-15 | a claim | MEASURED | `evidence/x/receipt.txt` | `scripts/run.sh` |\n".to_string()],
    );
    let text = texts(&check_doc(scratch.root()).unwrap());
    assert!(
        text.contains("R-009") && text.contains("6 cells") && text.contains("8"),
        "{text}"
    );
}

#[test]
fn k5_a_repeated_row_id_fails() {
    let scratch = Scratch::new("k5-dup");
    let short = ledger_root(&scratch);
    let row = ledger_row(
        "R-001",
        "MEASURED",
        &format!("`{short}`"),
        GOOD_EVIDENCE,
        GOOD_COMMAND,
    );
    write_ledger(&scratch, &[row.clone(), row]);
    let text = texts(&check_doc(scratch.root()).unwrap());
    assert!(text.contains("R-001") && text.contains("twice"), "{text}");
}

#[test]
fn k5_a_tree_that_is_not_a_git_repository_is_refused_not_passed() {
    let scratch = Scratch::new("k5-no-git");
    let root = scratch.root();
    populate_clean(root);
    fs::remove_dir_all(root.join(".git")).unwrap();
    write_ledger(
        &scratch,
        &[ledger_row(
            "R-001",
            "MEASURED",
            "`abc1234`",
            GOOD_EVIDENCE,
            GOOD_COMMAND,
        )],
    );
    let err = check_doc(root).unwrap_err();
    assert!(err.contains("git"), "{err}");
}

#[test]
fn k5_a_document_with_no_ledger_is_refused() {
    let scratch = Scratch::new("k5-no-ledger");
    ledger_root(&scratch);
    fs::write(
        scratch.root().join("ONE_MIND.md"),
        "### 0.2 Evidence labels\n\n| **MEASURED** | m |\n\n## 10. Next\n",
    )
    .unwrap();
    let err = check_doc(scratch.root()).unwrap_err();
    assert!(err.contains("§9"), "{err}");
}

/// A constructed ledger with the two row shapes the live ledger has gone
/// wrong with: six cells, and four cells, under an eight-cell header. Each
/// is reported by its row id and the sound row beside them is not.
#[test]
fn k5_a_constructed_ledger_with_short_rows_reports_exactly_those_rows() {
    let scratch = Scratch::new("k5-short-rows");
    let short = ledger_root(&scratch);
    write_ledger(
        &scratch,
        &[
            ledger_row("R-001", "MEASURED", &format!("`{short}`"), GOOD_EVIDENCE, GOOD_COMMAND),
            "| R-002 | 2026-12-15 | a claim | MEASURED | `evidence/x/receipt.txt` | `scripts/run.sh` |\n"
                .to_string(),
            "| R-003 | 2026-12-15 | a claim | MEASURED |\n".to_string(),
        ],
    );
    let findings = check_doc(scratch.root()).unwrap();
    let mut rows: Vec<String> = findings
        .iter()
        .filter_map(|f| {
            f.to_string()
                .split_whitespace()
                .skip_while(|w| *w != "row")
                .nth(1)
                .map(|r| r.trim_end_matches(':').to_string())
        })
        .collect();
    rows.dedup();
    assert_eq!(rows, ["R-002", "R-003"], "{}", texts(&findings));
    let text = texts(&findings);
    assert!(
        text.contains("6 cells") && text.contains("4 cells"),
        "{text}"
    );
}

/// Packet R-1 audit: §9.1 adds a second table to §9. G-DOC-3 reads only the
/// first contiguous table, so the claims table is not read as ledger rows,
/// and a malformed ledger row (an id that is not `R-###`) is still checked
/// instead of being filtered out.
#[test]
fn k5_the_claims_table_is_not_ledger_and_a_malformed_row_is_still_checked() {
    let scratch = Scratch::new("k5-claims-table");
    let short = ledger_root(&scratch);
    let mut doc = String::from(LEDGER_HEAD);
    doc.push_str(&ledger_row(
        "R-001",
        "MEASURED",
        &format!("`{short}`"),
        GOOD_EVIDENCE,
        GOOD_COMMAND,
    ));
    doc.push_str(&ledger_row(
        "R7",
        "GUESSED",
        &format!("`{short}`"),
        GOOD_EVIDENCE,
        GOOD_COMMAND,
    ));
    doc.push_str("\n### 9.1 Claims table\n\n| Claim | Row | Tier |\n|---|---|---|\n| a claim | R-001 | T-CPU |\n");
    doc.push_str("\n## 10. What we learned\n");
    fs::write(scratch.root().join("ONE_MIND.md"), doc).unwrap();
    let findings = check_doc(scratch.root()).unwrap();
    let text = texts(&findings);
    assert!(text.contains("R7") && text.contains("GUESSED"), "{text}");
    assert!(!text.contains("a claim | R-001"), "{text}");
    assert!(
        !text.contains("Claim"),
        "the claims header was read as a ledger row: {text}"
    );
    assert_eq!(findings.len(), 1, "{text}");
}

/// The live checker runs on the live ledger and reports in the right form. It
/// asserts nothing about which rows are open. It needs the full history, so it
/// stays silent in a shallow clone.
#[test]
fn k5_the_live_ledger_check_runs_and_every_finding_names_its_gate() {
    let root = workspace_root();
    if git(&root, &["rev-parse", "--is-shallow-repository"]) == "true" {
        eprintln!("shallow clone: the ledger's commits cannot be resolved; skipped");
        return;
    }
    let findings = check_doc(&root).unwrap();
    for f in &findings {
        assert!(f.to_string().contains("(G-DOC-"), "{f}");
    }
}

#[test]
fn an_unknown_commit_says_whether_the_clone_is_shallow() {
    let scratch = Scratch::new("shallow");
    let root = scratch.root();
    for args in [
        &["init", "--quiet"][..],
        &["commit", "--quiet", "--allow-empty", "-m", "c"],
    ] {
        let made = std::process::Command::new("git")
            .args(["-c", "user.name=t", "-c", "user.email=t@example.invalid"])
            .args(["-c", "commit.gpgsign=false"])
            .args(args)
            .current_dir(root)
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .status();
        assert!(made.unwrap().success(), "{args:?}");
    }
    let cell = format!("`{}`", "0".repeat(40));
    for shallow in [false, true] {
        let found = om_freeze::doc::check_ledger_commit(root, "R-1", &cell, shallow).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(
            found[0].to_string().contains("shallow"),
            shallow,
            "{}",
            found[0]
        );
    }
}
