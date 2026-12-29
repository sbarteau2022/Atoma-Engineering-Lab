//! Freeze and verify, on copies. Nothing here writes the workspace's
//! `ONE_MIND.md` or `preregistrations.freeze`.
//!
//! Provenance: written in this repository (packet P7-04, ONE_MIND.md §8.4.3).

use om_freeze::{
    block, document_at, enter, find_root, freeze_commit, sha256_hex, verify_root, verify_text,
    FREEZE_FILE,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

/// Oldest commit that changed the number of times this id's BEGIN marker
/// appears in `ONE_MIND.md`.
fn introducing_commit(root: &Path, id: &str) -> Result<String, String> {
    let marker = format!("<!-- PREREG:{id}:BEGIN -->");
    let out = Command::new("git")
        .args(["--no-pager", "log", "--reverse", "--format=%H", "-S"])
        .args([&marker, "--", "ONE_MIND.md"])
        .current_dir(root)
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned());
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let first = text.lines().next();
    Ok(first
        .ok_or_else(|| format!("no commit adds the block markers for {id}"))?
        .to_string())
}

fn read_doc() -> String {
    fs::read_to_string(repo_root().join("ONE_MIND.md")).unwrap()
}

#[test]
fn find_root_walks_up_from_the_crate_directory() {
    let found = find_root(Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap();
    assert_eq!(found.canonicalize().unwrap(), repo_root());
}

#[test]
fn the_pr_mlx_1_freeze_commit_is_the_one_that_added_the_block() {
    let root = repo_root();
    let commit = introducing_commit(&root, "PR-MLX-1").unwrap();
    assert_eq!(
        commit,
        "a44d7321f4e5a76040184b9dbff772ce53c8fd7d386cdf495b18ac2097e931c9"
    );
    let now = read_doc();
    let then = document_at(&root, &commit).unwrap();
    assert_eq!(
        block(&now, "PR-MLX-1").unwrap(),
        block(&then, "PR-MLX-1").unwrap()
    );
    assert_eq!(
        freeze_commit(&root, "PR-MLX-1", block(&now, "PR-MLX-1").unwrap()).unwrap(),
        commit
    );
}

#[test]
fn pr_mlx_1_block_hash_is_the_bytes_between_the_markers() {
    let doc = read_doc();
    let body = block(&doc, "PR-MLX-1").unwrap();
    assert!(body.starts_with("\n\nFrozen 2026-12-13"));
    assert!(body.ends_with("outside the model boundary.\n"));
    assert!(!body.contains("PREREG:PR-MLX-1"));
    assert_eq!(
        sha256_hex(body.as_bytes()),
        "4f727677693bca2571d0c303e3ec5e619fe52340bd88775eade2b1acf5f7c7dd"
    );
}

#[test]
fn verify_fails_after_one_character_of_a_frozen_block_is_changed() {
    let doc = read_doc();
    let body = block(&doc, "PR-MLX-1").unwrap();
    let hash = sha256_hex(body.as_bytes());
    let commit = "a44d7321f4e5a76040184b9dbff772ce53c8fd7d386cdf495b18ac2097e931c9";
    let freeze = format!("PR-MLX-1 {hash} {commit} 2026-12-14\n");
    assert_eq!(verify_text(&doc, &freeze).unwrap(), 1);

    let mut copy = doc.clone();
    let at = copy.find("Frozen 2026-12-13, stage I8").unwrap();
    copy.replace_range(at..at + 1, "X");
    let err = verify_text(&copy, &freeze).unwrap_err();
    assert!(err.contains("changed block"), "{err}");
    assert!(err.contains("PR-MLX-1"), "{err}");

    let outside = doc.clone() + "\nAmendment after the block.\n";
    assert_eq!(verify_text(&outside, &freeze).unwrap(), 1);

    let again = read_doc();
    assert_eq!(again, doc);
}

#[test]
fn verify_fails_on_a_missing_block() {
    let doc = "no markers here\n";
    let freeze = format!("PR-X {} {} 2026-12-14\n", sha256_hex(b"\n"), "a".repeat(64));
    let err = verify_text(doc, &freeze).unwrap_err();
    assert!(err.contains("missing block"), "{err}");
    assert!(err.contains("PR-X"), "{err}");
}

#[test]
fn verify_fails_on_a_second_entry_for_one_id() {
    let doc = "<!-- PREREG:PR-X:BEGIN -->\nhello\n<!-- PREREG:PR-X:END -->\n";
    let hash = sha256_hex(block(doc, "PR-X").unwrap().as_bytes());
    let commit = "b".repeat(64);
    let line = format!("PR-X {hash} {commit} 2026-12-14");
    let err = verify_text(doc, &format!("{line}\n{line}\n")).unwrap_err();
    assert!(err.contains("second entry for PR-X"), "{err}");
}

#[test]
fn refuses_to_enter_a_block_whose_text_at_the_freeze_commit_differs() {
    let tmp = Tmp::new("refuse");
    let doc = "<!-- PREREG:PR-X:BEGIN -->\nFrozen 2026-12-14\nalpha\n<!-- PREREG:PR-X:END -->\n";
    write_and_commit(tmp.path(), doc);
    let changed = doc.replace("alpha", "beta");
    fs::write(tmp.path().join("ONE_MIND.md"), &changed).unwrap();
    let err = enter(tmp.path(), "PR-X", "2026-12-14").unwrap_err();
    assert!(err.contains("refuse to enter PR-X"), "{err}");
    assert!(err.contains("differs from the text now"), "{err}");
    assert!(!tmp.path().join(FREEZE_FILE).exists());
}

#[test]
fn a_draft_frozen_by_a_later_commit_is_entered_at_the_later_commit() {
    let tmp = Tmp::new("draft");
    let draft = "<!-- PREREG:PR-X:BEGIN -->\ndraft\n<!-- PREREG:PR-X:END -->\n";
    write_and_commit(tmp.path(), draft);
    let first = introducing_commit(tmp.path(), "PR-X").unwrap();
    let frozen = draft.replace("draft", "Frozen 2026-12-14\nfrozen");
    commit_again(tmp.path(), &frozen, "freeze");
    let after = format!("{frozen}\nAmendment outside the block.\n");
    commit_again(tmp.path(), &after, "amend outside");
    let entry = enter(tmp.path(), "PR-X", "2026-12-14").unwrap();
    assert_ne!(entry.commit, first);
    let then = document_at(tmp.path(), &entry.commit).unwrap();
    assert_eq!(
        block(&then, "PR-X").unwrap(),
        "\nFrozen 2026-12-14\nfrozen\n"
    );
    let parent = format!("{}~1", entry.commit);
    let out = Command::new("git")
        .args(["rev-parse", &parent])
        .current_dir(tmp.path())
        .output()
        .unwrap();
    assert_eq!(String::from_utf8(out.stdout).unwrap().trim(), first);
    assert_eq!(entry.sha256, sha256_hex(b"\nFrozen 2026-12-14\nfrozen\n"));
}

#[test]
fn a_block_restored_to_earlier_text_is_entered_at_the_restoring_commit() {
    let tmp = Tmp::new("restore");
    let a = "<!-- PREREG:PR-X:BEGIN -->\nalpha\n<!-- PREREG:PR-X:END -->\n";
    write_and_commit(tmp.path(), a);
    let first = introducing_commit(tmp.path(), "PR-X").unwrap();
    commit_again(tmp.path(), &a.replace("alpha", "beta"), "change");
    commit_again(tmp.path(), a, "restore");
    let commit = freeze_commit(tmp.path(), "PR-X", "\nalpha\n").unwrap();
    assert_ne!(commit, first);
}

#[test]
fn a_merged_side_branch_cut_before_the_block_does_not_move_the_freeze_commit() {
    let tmp = Tmp::new("merge");
    let base = "top\n\n\n\n\n\nmiddle\n\n\n\n\n\nbottom\n";
    write_and_commit(tmp.path(), base);
    git(tmp.path(), &["branch", "side"]);
    let with_block =
        format!("{base}\n<!-- PREREG:PR-X:BEGIN -->\nalpha\n<!-- PREREG:PR-X:END -->\n");
    commit_again(tmp.path(), &with_block, "freeze");
    let frozen_at = freeze_commit(tmp.path(), "PR-X", "\nalpha\n").unwrap();
    git(tmp.path(), &["checkout", "--quiet", "side"]);
    fs::write(tmp.path().join("ONE_MIND.md"), base.replace("top", "TOP")).unwrap();
    git(tmp.path(), &["add", "ONE_MIND.md"]);
    git_dated(
        tmp.path(),
        &[
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--no-verify",
            "-m",
            "side",
        ],
        "2099-01-01T00:00:00Z",
    );
    git(tmp.path(), &["checkout", "--quiet", "main"]);
    git_dated(
        tmp.path(),
        &[
            "-c",
            "commit.gpgsign=false",
            "merge",
            "--no-ff",
            "--no-verify",
            "-m",
            "merge side",
            "side",
        ],
        "2099-01-02T00:00:00Z",
    );
    let doc = fs::read_to_string(tmp.path().join("ONE_MIND.md")).unwrap();
    assert!(doc.starts_with("TOP"));
    assert_eq!(
        freeze_commit(tmp.path(), "PR-X", block(&doc, "PR-X").unwrap()).unwrap(),
        frozen_at
    );
}

#[test]
fn verify_fails_when_a_block_and_its_recorded_hash_are_changed_together() {
    let tmp = Tmp::new("together");
    let doc = "<!-- PREREG:PR-X:BEGIN -->\nFrozen 2026-12-14\nalpha\n<!-- PREREG:PR-X:END -->\n";
    write_and_commit(tmp.path(), doc);
    let entry = enter(tmp.path(), "PR-X", "2026-12-14").unwrap();
    assert_eq!(verify_root(tmp.path()).unwrap(), 1);
    fs::write(tmp.path().join("ONE_MIND.md"), doc.replace("alpha", "beta")).unwrap();
    let forged = format!(
        "PR-X {} {} 2026-12-14\n",
        sha256_hex(b"\nFrozen 2026-12-14\nbeta\n"),
        entry.commit
    );
    fs::write(tmp.path().join(FREEZE_FILE), forged).unwrap();
    let err = verify_root(tmp.path()).unwrap_err();
    assert!(err.contains("changed block PR-X"), "{err}");
    assert!(err.contains("recorded commit"), "{err}");
}

#[test]
fn repeated_markers_for_one_id_are_refused() {
    let one = "<!-- PREREG:PR-X:BEGIN -->\nalpha\n<!-- PREREG:PR-X:END -->\n";
    let two = format!("{one}{}", one.replace("alpha", "beta"));
    let err = block(&two, "PR-X").unwrap_err();
    assert!(err.contains("repeated markers for block PR-X"), "{err}");
    let freeze = format!(
        "PR-X {} {} 2026-12-14\n",
        sha256_hex(b"\nalpha\n"),
        "c".repeat(64)
    );
    assert_eq!(verify_text(one, &freeze).unwrap(), 1);
    let err = verify_text(&two, &freeze).unwrap_err();
    assert!(err.contains("repeated markers"), "{err}");
}

#[test]
fn a_matching_block_is_entered_at_the_introducing_commit() {
    let tmp = Tmp::new("enter");
    let doc = "<!-- PREREG:PR-X:BEGIN -->\nFrozen 2026-12-14\nalpha\n<!-- PREREG:PR-X:END -->\n";
    write_and_commit(tmp.path(), doc);
    let entry = enter(tmp.path(), "PR-X", "2026-12-14").unwrap();
    assert_eq!(entry.id, "PR-X");
    assert_eq!(entry.date, "2026-12-14");
    assert_eq!(
        entry.commit,
        introducing_commit(tmp.path(), "PR-X").unwrap()
    );
    assert_eq!(entry.sha256, sha256_hex(b"\nFrozen 2026-12-14\nalpha\n"));
    assert_eq!(verify_root(tmp.path()).unwrap(), 1);
    let err = enter(tmp.path(), "PR-X", "2026-12-14").unwrap_err();
    assert!(err.contains("second entry for PR-X"), "{err}");
}

#[test]
fn verify_passes_on_this_tree() {
    let root = repo_root();
    let text = fs::read_to_string(root.join(FREEZE_FILE)).unwrap();
    let commit = "a44d7321f4e5a76040184b9dbff772ce53c8fd7d386cdf495b18ac2097e931c9";
    let hash = "4f727677693bca2571d0c303e3ec5e619fe52340bd88775eade2b1acf5f7c7dd";
    assert!(text.starts_with(&format!("PR-MLX-1 {hash} {commit} 2026-12-14\n")));
    assert_eq!(verify_root(&root).unwrap(), text.lines().count());
}

#[test]
fn verify_fails_on_an_empty_freeze_file() {
    let doc = "<!-- PREREG:PR-X:BEGIN -->\nFrozen 2026-12-14\nalpha\n<!-- PREREG:PR-X:END -->\n";
    let err = verify_text(doc, "").unwrap_err();
    assert!(err.contains(FREEZE_FILE), "{err}");

    let tmp = Tmp::new("empty-freeze");
    write_and_commit(tmp.path(), doc);
    fs::write(tmp.path().join(FREEZE_FILE), "").unwrap();
    let err = verify_root(tmp.path()).unwrap_err();
    assert!(err.contains(FREEZE_FILE), "{err}");
}

#[test]
fn verify_fails_when_an_entry_is_removed_after_an_earlier_commit() {
    let tmp = Tmp::new("removed-entry");
    let doc = concat!(
        "<!-- PREREG:PR-A:BEGIN -->\nFrozen 2026-12-14\nalpha\n<!-- PREREG:PR-A:END -->\n",
        "<!-- PREREG:PR-B:BEGIN -->\nStatus: **FROZEN 2026-12-14**\nbeta\n<!-- PREREG:PR-B:END -->\n",
    );
    write_and_commit(tmp.path(), doc);
    let _a = enter(tmp.path(), "PR-A", "2026-12-14").unwrap();
    let b = enter(tmp.path(), "PR-B", "2026-12-14").unwrap();
    git(tmp.path(), &["add", FREEZE_FILE]);
    git(
        tmp.path(),
        &[
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--no-verify",
            "-m",
            "record both",
        ],
    );
    assert_eq!(verify_root(tmp.path()).unwrap(), 2);

    // Uncommitted removal from HEAD
    fs::write(tmp.path().join(FREEZE_FILE), format!("{}\n", b.line())).unwrap();
    let err = verify_root(tmp.path()).unwrap_err();
    assert!(err.contains("PR-A"), "{err}");

    // Committed removal in HEAD (checked against HEAD~ of the file's last change)
    git(tmp.path(), &["add", FREEZE_FILE]);
    git(
        tmp.path(),
        &[
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--no-verify",
            "-m",
            "remove PR-A",
        ],
    );
    let err = verify_root(tmp.path()).unwrap_err();
    assert!(err.contains("PR-A"), "{err}");
}

#[test]
fn verify_fails_when_a_committed_entry_hash_and_commit_are_rewritten_together() {
    let tmp = Tmp::new("rewritten-entry");
    let doc1 = "<!-- PREREG:PR-A:BEGIN -->\nFrozen 2026-12-14\nalpha\n<!-- PREREG:PR-A:END -->\n";
    write_and_commit(tmp.path(), doc1);
    let _e1 = enter(tmp.path(), "PR-A", "2026-12-14").unwrap();
    git(tmp.path(), &["add", FREEZE_FILE]);
    git(
        tmp.path(),
        &[
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--no-verify",
            "-m",
            "freeze PR-A",
        ],
    );

    let doc2 = doc1.replace("alpha", "beta");
    commit_again(tmp.path(), &doc2, "rewrite PR-A");
    fs::remove_file(tmp.path().join(FREEZE_FILE)).unwrap();
    let _e2 = enter(tmp.path(), "PR-A", "2026-12-14").unwrap();
    let err = verify_root(tmp.path()).unwrap_err();
    assert!(err.contains("changed entry PR-A"), "{err}");
}

#[test]
fn unterminated_block_says_unterminated_not_missing() {
    let doc = "<!-- PREREG:PR-X:BEGIN -->\nFrozen 2026-12-14\nhello\n";
    let err = block(doc, "PR-X").unwrap_err();
    assert!(err.contains("unterminated block"), "{err}");
    assert!(err.contains("PR-X"), "{err}");
    assert!(!err.contains("missing block"), "{err}");

    let freeze = format!("PR-X {} {} 2026-12-14\n", sha256_hex(b"\n"), "a".repeat(64));
    let err = verify_text(doc, &freeze).unwrap_err();
    assert!(err.contains("unterminated block"), "{err}");
    assert!(!err.contains("missing block"), "{err}");
}

#[test]
fn freeze_refuses_real_unfrozen_block_pr_inf_1() {
    let tmp = Tmp::new("unfrozen-real");
    let doc = read_doc();
    write_and_commit(tmp.path(), &doc);

    let err = enter(tmp.path(), "PR-INF-1", "2026-12-14").unwrap_err();
    assert!(err.contains("PR-INF-1"), "{err}");
    assert!(err.contains("not frozen"), "{err}");
    assert!(!tmp.path().join(FREEZE_FILE).exists());
}

#[test]
fn freeze_accepts_all_four_frozen_blocks_and_refuses_other_forms() {
    let tmp = Tmp::new("frozen-forms");
    let doc = read_doc();
    write_and_commit(tmp.path(), &doc);

    for id in ["PR-MLX-1", "PR-MLX-2", "PR-PAGED-1", "PR-MEM-3"] {
        let entry = enter(tmp.path(), id, "2026-12-14").unwrap();
        assert_eq!(entry.id, id);
    }

    // Also verify status-line rules on boundary cases.
    let tmp2 = Tmp::new("frozen-boundary");
    let custom = concat!(
        "<!-- PREREG:PR-LATER:BEGIN -->\n### PR-LATER — draft\n\nSome prose.\n\nStatus: **FROZEN 2026-12-14**\n<!-- PREREG:PR-LATER:END -->\n",
        "<!-- PREREG:PR-NOTRAIL:BEGIN -->\nFrozen\n<!-- PREREG:PR-NOTRAIL:END -->\n",
        "<!-- PREREG:PR-LOWER:BEGIN -->\nStatus: **frozen 2026-12-14**\n<!-- PREREG:PR-LOWER:END -->\n",
        "<!-- PREREG:PR-EMPTY:BEGIN -->\n### PR-EMPTY\n\n<!-- PREREG:PR-EMPTY:END -->\n",
    );
    write_and_commit(tmp2.path(), custom);
    for id in ["PR-LATER", "PR-NOTRAIL", "PR-LOWER", "PR-EMPTY"] {
        let err = enter(tmp2.path(), id, "2026-12-14").unwrap_err();
        assert!(err.contains(id), "{id}: {err}");
        assert!(err.contains("not frozen"), "{id}: {err}");
    }
    assert!(!tmp2.path().join(FREEZE_FILE).exists());
}

struct Tmp(PathBuf);

impl Tmp {
    fn new(name: &str) -> Self {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "om-freeze-{name}-{}-{nanos}-{n}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_and_commit(dir: &Path, doc: &str) {
    fs::write(dir.join("ONE_MIND.md"), doc).unwrap();
    git(dir, &["init", "--quiet", "--initial-branch=main"]);
    git(dir, &["add", "ONE_MIND.md"]);
    git(
        dir,
        &[
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--no-verify",
            "-m",
            "add block",
        ],
    );
}

fn commit_again(dir: &Path, doc: &str, message: &str) {
    fs::write(dir.join("ONE_MIND.md"), doc).unwrap();
    git(dir, &["add", "ONE_MIND.md"]);
    git(
        dir,
        &[
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--no-verify",
            "-m",
            message,
        ],
    );
}

fn git(dir: &Path, args: &[&str]) {
    git_dated(dir, args, "2026-12-14T00:00:00Z");
}

fn git_dated(dir: &Path, args: &[&str], date: &str) {
    let out = Command::new("git")
        .args(args)
        .env("GIT_AUTHOR_DATE", date)
        .env("GIT_COMMITTER_DATE", date)
        .current_dir(dir)
        .env("GIT_AUTHOR_NAME", "om-freeze")
        .env("GIT_AUTHOR_EMAIL", "om-freeze@example.com")
        .env("GIT_COMMITTER_NAME", "om-freeze")
        .env("GIT_COMMITTER_EMAIL", "om-freeze@example.com")
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "git {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&out.stderr)
    );
}
