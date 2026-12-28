//! Integration tests for `check intake parity` (packet H-4, gates G-INTAKE and G-PARITY).
//!
//! Provenance: written in this repository (packets H-4 and K-4, ONE_MIND.md §8.4.5, §8.4.6).

use om_freeze::hex_lower;
mod common;
use common::*;
use om_freeze::intake::{
    check_intake_parity, check_intake_parity_with_doc, Finding as IntakeFinding,
};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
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
            "om-freeze-h4-{prefix}-{}-{nanos}-{n}",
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

/// Write a file with `bytes` and return `(relative path, sha256-hex)`.
fn write_blob(root: &Path, rel: &str, bytes: &[u8]) -> String {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, bytes).unwrap();
    hex_lower(&Sha256::digest(bytes))
}

/// One intake row of §4.6: the record id and the text of its stage cells.
fn row(id: &str, cells: &str) -> String {
    format!("| {id} | a component | A-X | {cells} | - | - | - | - | - | - | - | - |\n")
}

/// Minimal §4 for the tests: the §4.6 table with the given rows.
fn make_doc_rows(rows: &[String]) -> String {
    let mut doc = String::from(
        "## 4. Intake protocol and source map\n\n### 4.6 Intake records\n\n\
         | Record | Component | Aspect | I1 | I2 | I3 | I4 | I5 | I6 | I7 | I8 | I9 |\n\
         |---|---|---|---|---|---|---|---|---|---|---|---|\n",
    );
    for r in rows {
        doc.push_str(r);
    }
    doc.push_str("\n### 4.7 Next\n\n## 5. Gates\n");
    doc
}

/// A §4.6 with one row per reference: each reference is the whole I1 cell.
fn make_doc(refs: &[&str]) -> String {
    let rows: Vec<String> = refs
        .iter()
        .enumerate()
        .map(|(i, r)| row(&format!("IR-T-{i:02}"), &format!("2026-12-14, `{r}`")))
        .collect();
    make_doc_rows(&rows)
}

fn text_of(findings: &[IntakeFinding]) -> String {
    findings
        .iter()
        .map(|f| f.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Plant a `sandbox/<name>/MANIFEST.sha256` with the given `(file, hash)` lines.
fn plant_manifest(root: &Path, record: &str, entries: &[(&str, &str)]) -> PathBuf {
    let dir = root.join(format!("sandbox/{record}"));
    fs::create_dir_all(&dir).unwrap();
    let mut body = String::from("# intake\n");
    for (path, hash) in entries {
        body.push_str(&format!("{hash}  {path}\n"));
    }
    let manifest = dir.join("MANIFEST.sha256");
    fs::write(&manifest, body).unwrap();
    manifest
}

#[test]
fn a_clean_tree_passes() {
    let scratch = Scratch::new("clean");
    let h1 = write_blob(
        scratch.root(),
        "sandbox/sample_record/a.rs",
        b"pub fn a() {}\n",
    );
    let h2 = write_blob(
        scratch.root(),
        "sandbox/sample_record/b.rs",
        b"pub fn b() {}\n",
    );
    plant_manifest(
        scratch.root(),
        "sample_record",
        &[("a.rs", &h1), ("b.rs", &h2)],
    );
    let doc = make_doc(&["sandbox/sample_record/MANIFEST.sha256"]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn a_planted_changed_byte_under_a_manifest_fails_by_name() {
    let scratch = Scratch::new("changed-byte");
    let h1 = write_blob(
        scratch.root(),
        "sandbox/sample_record/a.rs",
        b"pub fn a() {}\n",
    );
    plant_manifest(scratch.root(), "sample_record", &[("a.rs", &h1)]);
    // Change the file after the manifest was planted.
    fs::write(
        scratch.root().join("sandbox/sample_record/a.rs"),
        b"pub fn a() { let _ = 1; }\n",
    )
    .unwrap();
    let doc = make_doc(&["sandbox/sample_record/MANIFEST.sha256"]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, IntakeFinding::ManifestDigestMismatch { .. })),
        "{findings:?}"
    );
}

#[test]
fn a_missing_manifested_file_fails_by_name() {
    let scratch = Scratch::new("missing-file");
    plant_manifest(
        scratch.root(),
        "sample_record",
        &[("a.rs", &"0".repeat(64))],
    );
    // a.rs is never written.
    let doc = make_doc(&["sandbox/sample_record/MANIFEST.sha256"]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, IntakeFinding::MissingManifestedFile { .. })),
        "{findings:?}"
    );
}

#[test]
fn a_manifest_named_but_absent_fails_by_name() {
    let scratch = Scratch::new("manifest-absent");
    write_blob(scratch.root(), "sandbox/sample_record/a.rs", b"x\n");
    let doc = make_doc(&["sandbox/sample_record/MANIFEST.sha256"]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, IntakeFinding::MissingManifest { .. })),
        "{findings:?}"
    );
}

#[test]
fn a_manifest_on_disk_not_named_in_section_4_is_an_orphan() {
    let scratch = Scratch::new("orphan");
    plant_manifest(scratch.root(), "orphan_record", &[]);
    let h = write_blob(scratch.root(), "sandbox/named/a.rs", b"x\n");
    plant_manifest(scratch.root(), "named", &[("a.rs", &h)]);
    let doc = make_doc(&["sandbox/named/MANIFEST.sha256"]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, IntakeFinding::OrphanManifest { .. })),
        "{findings:?}"
    );
}

#[test]
fn a_missing_parity_artifact_fails_by_name() {
    let scratch = Scratch::new("missing-parity");
    let doc = make_doc_rows(&[row(
        "IR-P-01",
        "2026-12-14, `evidence/intake/sample_record/parity/RECEIPT.txt`",
    )]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, IntakeFinding::MissingParityArtifact { .. })),
        "{findings:?}"
    );
}

#[test]
fn a_present_parity_artifact_passes() {
    let scratch = Scratch::new("present-parity");
    let receipt = scratch
        .root()
        .join("evidence/intake/sample_record/parity/RECEIPT.txt");
    fs::create_dir_all(receipt.parent().unwrap()).unwrap();
    fs::write(&receipt, b"receipt\n").unwrap();
    let h = write_blob(scratch.root(), "sandbox/sample_record/a.rs", b"x\n");
    plant_manifest(scratch.root(), "sample_record", &[("a.rs", &h)]);
    write_blob(
        scratch.root(),
        "sandbox/sample_record/harness/run.rs",
        b"fn main() {}\n",
    );
    let doc = make_doc_rows(&[row(
        "IR-P-01",
        "2026-12-14, `sandbox/sample_record/MANIFEST.sha256`; parity `evidence/intake/sample_record/parity/RECEIPT.txt` through `sandbox/sample_record/harness/run.rs`",
    )]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
}

#[test]
fn a_malformed_manifest_line_fails_by_name() {
    let scratch = Scratch::new("malformed");
    let dir = scratch.root().join("sandbox/bad_record");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("MANIFEST.sha256"), b"this line has no tab\n").unwrap();
    let doc = make_doc(&["sandbox/bad_record/MANIFEST.sha256"]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    assert!(
        findings
            .iter()
            .any(|f| matches!(f, IntakeFinding::MalformedManifestLine { .. })),
        "{findings:?}"
    );
}

#[test]
fn k4_a_row_that_names_no_sandbox_fails_by_record() {
    let scratch = Scratch::new("k4-no-sandbox");
    let doc = make_doc_rows(&[row("IR-N-01", "owed (no copy made)")]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    let text = text_of(&findings);
    assert_eq!(findings.len(), 1, "{text}");
    assert!(
        text.contains("IR-N-01") && text.contains("no sandbox"),
        "{text}"
    );
}

#[test]
fn k4_a_row_naming_a_directory_with_no_manifest_fails_by_record() {
    let scratch = Scratch::new("k4-no-manifest");
    write_blob(scratch.root(), "sandbox/bare/a.rs", b"x\n");
    let doc = make_doc_rows(&[row("IR-B-01", "2026-12-14, copy in `sandbox/bare/a.rs`")]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    let text = text_of(&findings);
    assert!(
        text.contains("IR-B-01") && text.contains("sandbox/bare/MANIFEST.sha256"),
        "{text}"
    );
}

#[test]
fn k4_a_row_naming_a_missing_directory_fails_by_record_and_path() {
    let scratch = Scratch::new("k4-missing-dir");
    let doc = make_doc_rows(&[row("IR-M-01", "2026-12-14, `sandbox/gone/MANIFEST.sha256`")]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    let text = text_of(&findings);
    assert_eq!(findings.len(), 1, "{text}");
    assert!(
        matches!(&findings[0], IntakeFinding::MissingSandboxDir { record, dir }
            if record == "IR-M-01" && dir == "sandbox/gone"),
        "{text}"
    );
    assert!(
        text.contains("IR-M-01")
            && text.contains("sandbox/gone")
            && text.contains("does not exist"),
        "{text}"
    );
}

#[test]
fn k4_a_manifest_with_one_wrong_hash_fails_by_record_file_and_hash() {
    let scratch = Scratch::new("k4-wrong-hash");
    let h1 = write_blob(scratch.root(), "sandbox/rec/a.rs", b"pub fn a() {}\n");
    let h2 = write_blob(scratch.root(), "sandbox/rec/b.rs", b"pub fn b() {}\n");
    // One hex digit of b.rs's hash is changed.
    let mut bad = h2.clone();
    let first = if bad.starts_with('0') { "1" } else { "0" };
    bad.replace_range(0..1, first);
    plant_manifest(scratch.root(), "rec", &[("a.rs", &h1), ("b.rs", &bad)]);
    let doc = make_doc_rows(&[row("IR-H-01", "2026-12-14, `sandbox/rec/MANIFEST.sha256`")]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    let text = text_of(&findings);
    assert_eq!(findings.len(), 1, "{text}");
    assert!(
        text.contains("IR-H-01")
            && text.contains("sandbox/rec/b.rs")
            && text.contains(&bad)
            && text.contains(&h2),
        "{text}"
    );
}

#[test]
fn k4_a_row_that_claims_parity_and_names_no_harness_fails_by_record() {
    let scratch = Scratch::new("k4-no-harness");
    let h = write_blob(scratch.root(), "sandbox/rec/a.rs", b"x\n");
    plant_manifest(scratch.root(), "rec", &[("a.rs", &h)]);
    write_blob(
        scratch.root(),
        "evidence/intake/rec/parity/RECEIPT.txt",
        b"receipt\n",
    );
    let doc = make_doc_rows(&[row(
        "IR-C-01",
        "2026-12-14, `sandbox/rec/MANIFEST.sha256`, parity receipt `evidence/intake/rec/parity/RECEIPT.txt`",
    )]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    let text = text_of(&findings);
    assert_eq!(findings.len(), 1, "{text}");
    assert!(
        text.contains("IR-C-01") && text.contains("harness"),
        "{text}"
    );
}

#[test]
fn k4_a_named_harness_that_does_not_exist_fails_by_record_and_path() {
    let scratch = Scratch::new("k4-harness-missing");
    let h = write_blob(scratch.root(), "sandbox/rec/a.rs", b"x\n");
    plant_manifest(scratch.root(), "rec", &[("a.rs", &h)]);
    write_blob(
        scratch.root(),
        "evidence/intake/rec/parity/RECEIPT.txt",
        b"receipt\n",
    );
    let doc = make_doc_rows(&[row(
        "IR-C-02",
        "2026-12-14, `sandbox/rec/MANIFEST.sha256`, `evidence/intake/rec/parity/RECEIPT.txt`, harness `sandbox/rec/harness/run.rs`",
    )]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    let text = text_of(&findings);
    assert!(
        text.contains("IR-C-02") && text.contains("sandbox/rec/harness/run.rs"),
        "{text}"
    );
}

#[test]
fn k4_a_parity_script_named_bare_is_found_in_the_tree() {
    let scratch = Scratch::new("k4-script");
    let h = write_blob(scratch.root(), "sandbox/rec/a.rs", b"x\n");
    plant_manifest(scratch.root(), "rec", &[("a.rs", &h)]);
    write_blob(scratch.root(), "native/rt/tests/run_parity.sh", b"true\n");
    let doc = make_doc_rows(&[row(
        "IR-S-01",
        "2026-12-14, `sandbox/rec/MANIFEST.sha256`, criterion in `run_parity.sh`",
    )]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    assert!(findings.is_empty(), "{findings:?}");
    fs::remove_file(scratch.root().join("native/rt/tests/run_parity.sh")).unwrap();
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    let text = text_of(&findings);
    assert!(
        text.contains("IR-S-01") && text.contains("run_parity.sh"),
        "{text}"
    );
}

#[test]
fn k4_a_document_with_no_section_4_6_rows_is_refused() {
    let scratch = Scratch::new("k4-no-rows");
    let err =
        check_intake_parity_with_doc(scratch.root(), "## 4. Intake\n\nnothing\n\n## 5. Next\n")
            .unwrap_err();
    assert!(err.contains("4.6"), "{err}");
    let err = check_intake_parity_with_doc(scratch.root(), &make_doc_rows(&[])).unwrap_err();
    assert!(err.contains("no intake row"), "{err}");
}

/// One constructed §4.6 holds the two row shapes the live table has gone
/// wrong with: a row that owes its copy (no sandbox directory), and a row that
/// names parity receipts and no harness. A sound row beside them is not
/// reported.
#[test]
fn k4_a_constructed_table_reports_exactly_the_owed_row_and_the_harnessless_row() {
    let scratch = Scratch::new("k4-two-rows");
    let h = write_blob(scratch.root(), "sandbox/ok/a.rs", b"x\n");
    plant_manifest(scratch.root(), "ok", &[("a.rs", &h)]);
    let h2 = write_blob(scratch.root(), "sandbox/rec/a.rs", b"y\n");
    plant_manifest(scratch.root(), "rec", &[("a.rs", &h2)]);
    write_blob(
        scratch.root(),
        "evidence/intake/rec/parity/RECEIPT.txt",
        b"receipt\n",
    );
    let doc = make_doc_rows(&[
        row("IR-S-01", "2026-12-14, `sandbox/ok/MANIFEST.sha256`"),
        row("IR-S-02", "owed (no copy made)"),
        row(
            "IR-S-03",
            "2026-12-14, `sandbox/rec/MANIFEST.sha256`, parity receipt `evidence/intake/rec/parity/RECEIPT.txt`",
        ),
    ]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    let lines: Vec<String> = findings
        .iter()
        .map(|f| f.to_string().split(':').next().unwrap_or("").to_string())
        .collect();
    assert_eq!(
        lines,
        ["row IR-S-02", "row IR-S-03"],
        "{}",
        text_of(&findings)
    );
}

/// The live checker runs on the live tree and reports in the right form. It
/// asserts nothing about which rows are open.
#[test]
fn k4_the_live_checker_runs_and_every_finding_names_its_gate() {
    let root = workspace_root();
    let findings = check_intake_parity(&root).expect("scan");
    for f in &findings {
        assert!(f.to_string().contains("(G-"), "{f}");
    }
}

fn git(root: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .args(["-c", "user.name=t", "-c", "user.email=t@example.com"])
        .args(["-c", "commit.gpgsign=false"])
        .args(args)
        .current_dir(root)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "git {args:?}: {err}");
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

fn commit_all(root: &Path) -> String {
    git(root, &["add", "--all"]);
    git(root, &["commit", "--quiet", "--no-verify", "-m", "t"]);
    git(root, &["rev-parse", "HEAD"])
}

const REMOVED: &str = "evidence/intake/old/MANIFEST.sha256";

/// A repository whose commit, returned, held the copy `sandbox/old`, removed
/// since, with its manifest moved to `evidence/intake/old/`. `listed` is the
/// manifest's second line.
fn with_a_removed_copy(prefix: &str, listed: Option<(&str, &str)>) -> (Scratch, String) {
    let scratch = Scratch::new(prefix);
    let root = scratch.root();
    let a = write_blob(root, "sandbox/old/src/a.rs", b"fn a() {}\n");
    let mut entries = vec![("src/a.rs", a.as_str())];
    entries.extend(listed);
    let manifest = plant_manifest(root, "old", &entries);
    let bytes = fs::read(manifest).unwrap();
    git(root, &["init", "--quiet", "--initial-branch=main"]);
    let held = commit_all(root);
    fs::remove_dir_all(root.join("sandbox/old")).unwrap();
    write_blob(root, REMOVED, &bytes);
    commit_all(root);
    (scratch, held)
}

fn removed_row(commit: &str) -> String {
    make_doc_rows(&[row(
        "IR-R-01",
        &format!("2026-12-14, `{REMOVED}`. Copy removed, last held at lab commit `{commit}`"),
    )])
}

#[test]
fn a_removed_copy_is_proven_by_the_lab_commit_that_held_it() {
    let (scratch, held) = with_a_removed_copy("removed", None);
    let findings = check_intake_parity_with_doc(scratch.root(), &removed_row(&held)).unwrap();
    assert!(findings.is_empty(), "{}", text_of(&findings));
}

#[test]
fn a_removed_copy_the_history_does_not_prove_is_refused_by_name() {
    let (scratch, held) = with_a_removed_copy("removed-bad", None);
    let root = scratch.root();
    let head = git(root, &["rev-parse", "HEAD"]);
    let only = |doc: &str, why: &str| {
        let findings = check_intake_parity_with_doc(root, doc).unwrap();
        let text = text_of(&findings);
        assert_eq!(findings.len(), 1, "{text}");
        assert!(
            matches!(&findings[0], IntakeFinding::RemovedCopy { record, .. } if record == "IR-R-01"),
            "{text}"
        );
        assert!(text.contains(why), "{text}");
    };
    // No commit, a short one, one that is not there, and one after the removal.
    only(
        &make_doc_rows(&[row("IR-R-01", &format!("`{REMOVED}`"))]),
        "no full commit id",
    );
    only(&removed_row(&held[..12]), "no full commit id");
    only(
        &removed_row(&"0".repeat(held.len())),
        "not in the history of HEAD",
    );
    only(&removed_row(&head), "is not the manifest");
    // A commit of another branch.
    git(root, &["checkout", "--quiet", "--orphan", "side"]);
    let side = commit_all(root);
    git(root, &["checkout", "--quiet", "main"]);
    only(&removed_row(&side), "not in the history of HEAD");
    // A copy that came back, and a manifest edited since.
    fs::create_dir_all(root.join("sandbox/old")).unwrap();
    only(&removed_row(&held), "still in the tree");
    fs::remove_dir_all(root.join("sandbox/old")).unwrap();
    write_blob(root, REMOVED, b"# nothing listed\n");
    only(&removed_row(&held), "is not the manifest");
    fs::remove_file(root.join(REMOVED)).unwrap();
    only(&removed_row(&held), "does not exist");
}

#[test]
fn a_removed_copy_is_checked_file_by_file() {
    let wrong = "0".repeat(64);
    let (scratch, held) = with_a_removed_copy("removed-gone", Some(("src/b.rs", &wrong)));
    let findings = check_intake_parity_with_doc(scratch.root(), &removed_row(&held)).unwrap();
    let text = text_of(&findings);
    assert_eq!(findings.len(), 1, "{text}");
    assert!(
        matches!(&findings[0], IntakeFinding::MissingManifestedFile { file, .. }
            if file == Path::new("sandbox/old/src/b.rs")),
        "{text}"
    );
    let (scratch, held) = with_a_removed_copy("removed-changed", Some(("src/a.rs", &wrong)));
    let findings = check_intake_parity_with_doc(scratch.root(), &removed_row(&held)).unwrap();
    let text = text_of(&findings);
    assert_eq!(findings.len(), 1, "{text}");
    assert!(
        matches!(
            &findings[0],
            IntakeFinding::ManifestDigestMismatch { line: 3, .. }
        ),
        "{text}"
    );
}

#[test]
fn the_manifest_of_a_removed_copy_that_no_row_names_is_an_orphan() {
    let scratch = Scratch::new("removed-orphan");
    let h = write_blob(scratch.root(), "sandbox/named/a.rs", b"x\n");
    plant_manifest(scratch.root(), "named", &[("a.rs", &h)]);
    write_blob(scratch.root(), REMOVED, b"# intake\n");
    let doc = make_doc(&["sandbox/named/MANIFEST.sha256"]);
    let findings = check_intake_parity_with_doc(scratch.root(), &doc).unwrap();
    assert!(
        matches!(&findings[..], [IntakeFinding::OrphanManifest { path }]
            if path == Path::new(REMOVED)),
        "{}",
        text_of(&findings)
    );
}
