//! Hash the bytes between a preregistration's markers and record the line.
//!
//! Provenance: written in this repository (packet P7-04, ONE_MIND.md §8.4.3).
//! The freezer of packet P0-07 was never built, so this is its first
//! implementation. No source file is carried.
//!
//! The commit on the line is the freeze commit: the commit that last changed
//! the bytes between the markers. A block written as a draft and frozen by a
//! later commit is entered at that later commit. Entering is refused when the
//! bytes in the working tree are not the bytes at `HEAD`: an uncommitted block
//! has no freeze commit. The hash does not cover the markers. Text after END
//! is an amendment and is not part of the block. A document that holds the
//! markers of one id twice is refused.
//!
//! The format itself (the markers, the lines of the freeze file) is
//! the crate `om-prereg`, which the harness reads too; what is here needs the
//! repository: its files and its history.

use om_ir::digest::hex;
pub use om_ir::digest::hex as hex_lower;
pub use om_prereg::{block, parse_freeze, Entry, DOCUMENT, FREEZE_FILE};
use om_prereg::{check_commit, check_date, check_id};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

/// SHA-256 of `bytes` as lowercase hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

/// Walk up from `start` to the workspace that holds `ONE_MIND.md`.
pub fn find_root(start: &Path) -> Result<PathBuf, String> {
    let mut dir = start.to_path_buf();
    if dir.is_file() {
        dir.pop();
    }
    loop {
        if dir.join(DOCUMENT).is_file() && dir.join("Cargo.toml").is_file() {
            return Ok(dir);
        }
        if !dir.pop() {
            break;
        }
    }
    Err(format!("no {DOCUMENT} found from {}", start.display()))
}

/// Recompute every entry against the text. Fails on an empty freeze file,
/// a changed block, a missing or unterminated block, repeated markers, or a
/// second entry for one id. It does not look at git; [`verify_root`] does.
pub fn verify_text(doc: &str, freeze: &str) -> Result<usize, String> {
    let entries = parse_freeze(freeze)?;
    if entries.is_empty() {
        return Err(format!("{FREEZE_FILE} is empty"));
    }
    for entry in &entries {
        let body = block(doc, &entry.id)?;
        let got = sha256_hex(body.as_bytes());
        if got != entry.sha256 {
            return Err(format!(
                "changed block {}: recorded {} recomputed {got}",
                entry.id, entry.sha256
            ));
        }
    }
    Ok(entries.len())
}

/// [`verify_text`] on the files at `root`, then the two checks that need git
/// history: each block at its recorded commit still has the recorded hash, and
/// no entry an earlier freeze file held has been removed or changed.
pub fn verify_root(root: &Path) -> Result<usize, String> {
    let doc = crate::files::read_text(&root.join(DOCUMENT))?;
    let path = root.join(FREEZE_FILE);
    let freeze = crate::files::read_text(&path)?;
    let entries = parse_freeze(&freeze)?;
    let n = verify_text(&doc, &freeze)?;
    if crate::doc::git_is_shallow(root)? {
        return Err(
            "verify reads the history of HEAD and this clone is shallow; fetch the full history"
                .into(),
        );
    }
    check_no_removed_entries(root, &entries)?;
    for entry in entries {
        let ancestor = ["merge-base", "--is-ancestor", &entry.commit, "HEAD"];
        git(root, &ancestor).map_err(|e| {
            format!(
                "entry {}: its commit {} is not in the history of HEAD ({e})",
                entry.id, entry.commit
            )
        })?;
        let then = document_at(root, &entry.commit)?;
        let body = block(&then, &entry.id)
            .map_err(|e| format!("{e} at the recorded commit {}", entry.commit))?;
        let got = sha256_hex(body.as_bytes());
        if got != entry.sha256 {
            return Err(format!(
                "changed block {}: recorded {} but the block at the recorded commit {} is {got}",
                entry.id, entry.sha256, entry.commit
            ));
        }
    }
    Ok(n)
}

fn check_no_removed_entries(root: &Path, current: &[Entry]) -> Result<(), String> {
    // Every version of the file that any commit made, side branches and
    // merges included. One command lists them, and each is read once.
    let stdout = git(
        root,
        &[
            "log",
            "--full-history",
            "-m",
            "--raw",
            "--no-abbrev",
            "--no-renames",
            "--format=%H",
            "--",
            FREEZE_FILE,
        ],
    )?;
    let log_text = String::from_utf8(stdout).map_err(|e| format!("git log: {e}"))?;
    let mut versions: Vec<(&str, &str)> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let mut commit = "";
    for line in log_text.lines().filter(|l| !l.is_empty()) {
        let Some(change) = line.strip_prefix(':') else {
            commit = line;
            continue;
        };
        // `mode mode old new status`; an object of zeros is no file.
        let new = change.split_whitespace().nth(3).unwrap_or("");
        if new.bytes().any(|b| b != b'0') && seen.insert(new) {
            versions.push((commit, new));
        }
    }
    let current_map: std::collections::BTreeMap<&str, &Entry> =
        current.iter().map(|e| (e.id.as_str(), e)).collect();
    for (commit, object) in versions {
        let bytes = git(root, &["cat-file", "blob", object])?;
        let old_freeze = String::from_utf8(bytes)
            .map_err(|e| format!("{FREEZE_FILE} at {commit} is not UTF-8: {e}"))?;
        let old_entries =
            parse_freeze(&old_freeze).map_err(|e| format!("{FREEZE_FILE} at {commit}: {e}"))?;
        for old in old_entries {
            let Some(now) = current_map.get(old.id.as_str()) else {
                return Err(format!(
                    "removed entry {}: recorded in {FREEZE_FILE} at {commit} and missing now",
                    old.id
                ));
            };
            if **now != old {
                return Err(format!(
                    "changed entry {}: recorded in {FREEZE_FILE} at {commit} as `{}`, now `{}`",
                    old.id,
                    old.line(),
                    now.line()
                ));
            }
        }
    }
    Ok(())
}

/// Append one id. Writes nothing when the block does not state it is frozen,
/// when the block in the working tree is not the block at `HEAD`, or when the
/// id is already recorded.
pub fn enter(root: &Path, id: &str, date: &str) -> Result<Entry, String> {
    check_id(id)?;
    check_date(date)?;
    let path = root.join(DOCUMENT);
    let now = crate::files::read_text(&path)?;
    let body_now = block(&now, id)?;
    require_frozen_marker(id, body_now)?;
    let commit = freeze_commit(root, id, body_now)?;
    let entry = Entry::new(id, &sha256_hex(body_now.as_bytes()), &commit, date)?;
    let freeze_path = root.join(FREEZE_FILE);
    let existing = if freeze_path.is_file() {
        crate::files::read_text(&freeze_path)?
    } else {
        String::new()
    };
    let updated = append_entry(&existing, &entry)?;
    fs::write(&freeze_path, updated).map_err(|e| format!("{}: {e}", freeze_path.display()))?;
    Ok(entry)
}

fn require_frozen_marker(id: &str, body: &str) -> Result<(), String> {
    let line = first_status_line(body, id)
        .ok_or_else(|| format!("refuse to enter {id}: block is not frozen (empty block)"))?;
    if line.starts_with("Status: **FROZEN") || line.starts_with("Frozen ") {
        Ok(())
    } else {
        Err(format!(
            "refuse to enter {id}: block is not frozen (first line is {line:?}, expected \"Status: **FROZEN\" or \"Frozen \")"
        ))
    }
}

fn first_status_line<'a>(body: &'a str, id: &str) -> Option<&'a str> {
    let mut lines = body.lines().filter(|l| !l.trim().is_empty());
    let first = lines.next()?;
    let heading_prefix = format!("### {id}");
    if first == heading_prefix
        || first
            .strip_prefix(&heading_prefix)
            .is_some_and(|rest| rest.starts_with(char::is_whitespace))
    {
        lines.next()
    } else {
        Some(first)
    }
}

fn append_entry(existing: &str, entry: &Entry) -> Result<String, String> {
    let entries = parse_freeze(existing)?;
    if entries.iter().any(|e| e.id == entry.id) {
        return Err(format!("second entry for {}", entry.id));
    }
    let mut out = String::new();
    for old in &entries {
        out.push_str(&old.line());
        out.push('\n');
    }
    out.push_str(&entry.line());
    out.push('\n');
    Ok(out)
}

/// The commit that last changed the bytes of this block: the oldest commit in
/// the unbroken run, back from `HEAD` along first parents, of commits to
/// `ONE_MIND.md` whose block equals `body_now`. A side branch merged in later,
/// cut before the block existed, is not on that line and does not break the
/// run. Refuses when the block at `HEAD` is not `body_now`.
pub fn freeze_commit(root: &Path, id: &str, body_now: &str) -> Result<String, String> {
    check_id(id)?;
    let head = String::from_utf8(git(root, &["rev-parse", "HEAD"])?)
        .map_err(|e| format!("git rev-parse: {e}"))?;
    let head = head.trim().to_string();
    let at_head = document_at(root, &head)?;
    if block(&at_head, id).ok() != Some(body_now) {
        return Err(format!(
            "refuse to enter {id}: the block at {head} differs from the text now"
        ));
    }
    let stdout = git(
        root,
        &["log", "--first-parent", "--format=%H", "--", DOCUMENT],
    )?;
    let text = String::from_utf8(stdout).map_err(|e| format!("git log: {e}"))?;
    let mut found = None;
    for commit in text.lines().map(str::trim) {
        let then = document_at(root, commit)?;
        if block(&then, id).ok() != Some(body_now) {
            break;
        }
        found = Some(commit.to_string());
    }
    found.ok_or_else(|| format!("no commit of {DOCUMENT} holds the block {id} as it is now"))
}

/// The text of `ONE_MIND.md` as committed at `commit`, not the working tree.
pub fn document_at(root: &Path, commit: &str) -> Result<String, String> {
    check_commit(commit)?;
    let spec = format!("{commit}:{DOCUMENT}");
    let bytes = git(root, &["show", &spec])?;
    String::from_utf8(bytes).map_err(|e| format!("{DOCUMENT} at {commit} is not UTF-8: {e}"))
}

/// `git` in `root`, deaf to the variables that would point it elsewhere, and
/// reading the history as it was written: no replaced objects, no grafts.
pub(crate) fn git_command(root: &Path, args: &[&str]) -> Command {
    let mut git = Command::new("git");
    git.arg("--no-pager").args(args).current_dir(root);
    for var in [
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_REPLACE_REF_BASE",
        "GIT_SHALLOW_FILE",
        "GIT_NAMESPACE",
    ] {
        git.env_remove(var);
    }
    git.env("GIT_NO_REPLACE_OBJECTS", "1");
    git.env("GIT_GRAFT_FILE", "/dev/null");
    git
}

pub(crate) fn git(root: &Path, args: &[&str]) -> Result<Vec<u8>, String> {
    let shown = args.join(" ");
    let out = git_command(root, args)
        .output()
        .map_err(|e| format!("git {shown}: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let err = err.trim();
        return Err(format!("git {shown}: {err}"));
    }
    Ok(out.stdout)
}

/// Today's date in UTC as `YYYY-MM-DD`.
pub fn utc_date() -> Result<String, String> {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| format!("system clock is before 1970-01-01: {e}"))?
        .as_secs();
    Ok(civil_from_unix(secs))
}

/// Gregorian date of a Unix timestamp, UTC. Howard Hinnant's `civil_from_days`.
fn civil_from_unix(secs: u64) -> String {
    let z = (secs / 86_400) as i64 + 719_468;
    let era = z / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }
    format!("{y:04}-{m:02}-{d:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_of_empty_is_the_standard_digest() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn utc_dates_of_known_instants() {
        assert_eq!(civil_from_unix(0), "1970-01-01");
        assert_eq!(civil_from_unix(86_400), "1970-01-02");
        assert_eq!(civil_from_unix(1_709_164_800), "2024-02-29");
        assert_eq!(civil_from_unix(1_709_251_200), "2024-03-01");
        assert_eq!(civil_from_unix(1_797_206_400), "2026-12-14");
        assert_eq!(civil_from_unix(94608000), "1972-12-31");
        assert_eq!(civil_from_unix(946598400), "1999-12-31");
        assert_eq!(civil_from_unix(951782400), "2000-02-29");
        assert_eq!(civil_from_unix(951868800), "2000-03-01");
        assert_eq!(civil_from_unix(978220800), "2000-12-31");
        assert_eq!(civil_from_unix(978307200), "2001-01-01");
        assert_eq!(civil_from_unix(4007750400), "2096-12-31");
        assert_eq!(civil_from_unix(4107456000), "2100-02-28");
        assert_eq!(civil_from_unix(4107542400), "2100-03-01");
        assert_eq!(civil_from_unix(13569379200), "2399-12-31");
        assert_eq!(civil_from_unix(13574563200), "2400-02-29");
        assert_eq!(civil_from_unix(13601001600), "2400-12-31");
        assert_eq!(civil_from_unix(13601088000), "2401-01-01");
    }
}
