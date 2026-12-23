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

use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

pub const DOCUMENT: &str = "ONE_MIND.md";
pub const FREEZE_FILE: &str = "preregistrations.freeze";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub id: String,
    pub sha256: String,
    pub commit: String,
    pub date: String,
}

impl Entry {
    pub fn new(id: &str, sha256: &str, commit: &str, date: &str) -> Result<Self, String> {
        check_id(id)?;
        check_hash(sha256)?;
        check_commit(commit)?;
        check_date(date)?;
        Ok(Self {
            id: id.to_string(),
            sha256: sha256.to_string(),
            commit: commit.to_string(),
            date: date.to_string(),
        })
    }

    /// One freeze line, without the trailing newline.
    pub fn line(&self) -> String {
        format!("{} {} {} {}", self.id, self.sha256, self.commit, self.date)
    }
}

/// Bytes strictly between `<!-- PREREG:<id>:BEGIN -->` and `<!-- PREREG:<id>:END -->`.
pub fn block<'a>(doc: &'a str, id: &str) -> Result<&'a str, String> {
    check_id(id)?;
    let begin = format!("<!-- PREREG:{id}:BEGIN -->");
    let end = format!("<!-- PREREG:{id}:END -->");
    let Some(at) = doc.find(&begin) else {
        return Err(format!("missing block {id}"));
    };
    let rest = &doc[at + begin.len()..];
    let Some(end_at) = rest.find(&end) else {
        return Err(format!("unterminated block {id}"));
    };
    if doc.matches(&begin).count() != 1 || doc.matches(&end).count() != 1 {
        return Err(format!("repeated markers for block {id}"));
    }
    Ok(&rest[..end_at])
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Hex-lower of arbitrary bytes (lowercase). Shared helper used by intake
/// and its tests; distinct body from [`hex`] above.
pub fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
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

/// Walk up from the crate directory to the workspace root whose `Cargo.toml`
/// mentions `crates/om-freeze`.
pub fn workspace_root() -> PathBuf {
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

/// Recompute every entry against the text. Fails on an empty freeze file,
/// a changed block, a missing or unterminated block, repeated markers, or a
/// second entry for one id. [`verify_root`] also reads the block at each
/// recorded commit and refuses when an entry recorded in an earlier commit's
/// freeze file has been removed.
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

pub fn verify_root(root: &Path) -> Result<usize, String> {
    let doc = read_string(&root.join(DOCUMENT))?;
    let path = root.join(FREEZE_FILE);
    let freeze = read_string(&path)?;
    let entries = parse_freeze(&freeze)?;
    let n = verify_text(&doc, &freeze)?;
    check_no_removed_entries(root, &entries)?;
    for entry in entries {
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
    let stdout = git(
        root,
        &["log", "--first-parent", "--format=%H", "--", FREEZE_FILE],
    )?;
    let log_text = String::from_utf8(stdout).map_err(|e| format!("git log: {e}"))?;
    let mut commits: Vec<String> = log_text
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    if let Some(last) = commits.first().cloned() {
        let parent_spec = format!("{last}~1");
        if let Some(parent) = rev_parse_optional(root, &parent_spec)? {
            if !commits.contains(&parent) {
                commits.push(parent);
            }
        }
    }
    let current_map: std::collections::BTreeMap<&str, &Entry> =
        current.iter().map(|e| (e.id.as_str(), e)).collect();
    for commit in commits {
        let Some(old_freeze) = freeze_at_optional(root, &commit)? else {
            continue;
        };
        let old_entries =
            parse_freeze(&old_freeze).map_err(|e| format!("{FREEZE_FILE} at {commit}: {e}"))?;
        for old in old_entries {
            let Some(now) = current_map.get(old.id.as_str()) else {
                return Err(format!(
                    "removed entry {}: recorded in {FREEZE_FILE} at {commit} and missing now",
                    old.id
                ));
            };
            if now.sha256 != old.sha256 || now.commit != old.commit {
                return Err(format!(
                    "changed entry {}: recorded in {FREEZE_FILE} at {commit} as {} at {}, now {} at {}",
                    old.id, old.sha256, old.commit, now.sha256, now.commit
                ));
            }
        }
    }
    Ok(())
}

fn rev_parse_optional(root: &Path, spec: &str) -> Result<Option<String>, String> {
    let rev = format!("{spec}^{{commit}}");
    let out = Command::new("git")
        .arg("--no-pager")
        .args(["rev-parse", "--verify", "--quiet", &rev])
        .current_dir(root)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .output()
        .map_err(|e| format!("git rev-parse {spec}: {e}"))?;
    if !out.status.success() {
        return Ok(None);
    }
    let sha = String::from_utf8(out.stdout)
        .map_err(|e| format!("git rev-parse {spec}: {e}"))?
        .trim()
        .to_string();
    check_commit(&sha)?;
    Ok(Some(sha))
}

fn freeze_at_optional(root: &Path, commit: &str) -> Result<Option<String>, String> {
    check_commit(commit)?;
    let listed = git(root, &["ls-tree", "--name-only", commit, "--", FREEZE_FILE])?;
    let listed = String::from_utf8(listed).map_err(|e| format!("git ls-tree {commit}: {e}"))?;
    if listed.trim() != FREEZE_FILE {
        return Ok(None);
    }
    let spec = format!("{commit}:{FREEZE_FILE}");
    let bytes = git(root, &["show", &spec])?;
    String::from_utf8(bytes)
        .map(Some)
        .map_err(|e| format!("{FREEZE_FILE} at {commit} is not UTF-8: {e}"))
}

pub fn parse_freeze(text: &str) -> Result<Vec<Entry>, String> {
    if text.is_empty() {
        return Ok(Vec::new());
    }
    if text.contains('\r') {
        return Err("preregistrations.freeze must use LF line endings".into());
    }
    if !text.ends_with('\n') {
        return Err("preregistrations.freeze must end with a newline".into());
    }
    let mut entries = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for (i, line) in text.lines().enumerate() {
        let n = i + 1;
        if line.is_empty() {
            return Err(format!(
                "line {n}: need id, SHA-256, commit and date separated by single spaces"
            ));
        }
        let entry = parse_line(line, n)?;
        if !seen.insert(entry.id.clone()) {
            return Err(format!("second entry for {}", entry.id));
        }
        entries.push(entry);
    }
    Ok(entries)
}

fn parse_line(line: &str, n: usize) -> Result<Entry, String> {
    let parts: Vec<&str> = line.split(' ').collect();
    if parts.len() != 4 || parts.iter().any(|p| p.is_empty()) {
        return Err(format!(
            "line {n}: need id, SHA-256, commit and date separated by single spaces"
        ));
    }
    Entry::new(parts[0], parts[1], parts[2], parts[3]).map_err(|e| format!("line {n}: {e}"))
}

/// Append one id. Writes nothing when the block does not state it is frozen,
/// when the block in the working tree is not the block at `HEAD`, or when the
/// id is already recorded.
pub fn enter(root: &Path, id: &str, date: &str) -> Result<Entry, String> {
    check_id(id)?;
    check_date(date)?;
    let path = root.join(DOCUMENT);
    let now = read_string(&path)?;
    let body_now = block(&now, id)?;
    require_frozen_marker(id, body_now)?;
    let commit = freeze_commit(root, id, body_now)?;
    let entry = Entry::new(id, &sha256_hex(body_now.as_bytes()), &commit, date)?;
    let freeze_path = root.join(FREEZE_FILE);
    let existing = if freeze_path.is_file() {
        read_string(&freeze_path)?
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
/// cut before the block existed, is not on that line and does not break the run. Refuses when the block at `HEAD` is not `body_now`.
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

/// Oldest commit that changed the number of times this id's BEGIN marker
/// appears in `ONE_MIND.md`.
pub fn introducing_commit(root: &Path, id: &str) -> Result<String, String> {
    check_id(id)?;
    let marker = format!("<!-- PREREG:{id}:BEGIN -->");
    let stdout = git(
        root,
        &[
            "log",
            "--reverse",
            "--format=%H",
            "-S",
            &marker,
            "--",
            DOCUMENT,
        ],
    )?;
    let text = String::from_utf8(stdout).map_err(|e| format!("git log: {e}"))?;
    let commit = text
        .lines()
        .next()
        .ok_or_else(|| format!("no commit adds the block markers for {id}"))?
        .trim();
    check_commit(commit)?;
    Ok(commit.to_string())
}

pub fn document_at(root: &Path, commit: &str) -> Result<String, String> {
    check_commit(commit)?;
    let spec = format!("{commit}:{DOCUMENT}");
    let bytes = git(root, &["show", &spec])?;
    String::from_utf8(bytes).map_err(|e| format!("{DOCUMENT} at {commit} is not UTF-8: {e}"))
}

fn git(root: &Path, args: &[&str]) -> Result<Vec<u8>, String> {
    let shown = args.join(" ");
    let out = Command::new("git")
        .arg("--no-pager")
        .args(args)
        .current_dir(root)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .output()
        .map_err(|e| format!("git {shown}: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let err = err.trim();
        return Err(format!("git {shown}: {err}"));
    }
    Ok(out.stdout)
}

fn read_string(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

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
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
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

fn check_id(id: &str) -> Result<(), String> {
    let ok = id.starts_with(|c: char| c.is_ascii_alphabetic())
        && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-');
    if ok {
        Ok(())
    } else {
        Err(format!(
            "id {id}: need letters, digits and hyphens, starting with a letter"
        ))
    }
}

fn check_hash(hash: &str) -> Result<(), String> {
    if hash.len() == 64 && hash.bytes().all(is_lower_hex) {
        Ok(())
    } else {
        Err(format!("hash {hash}: need 64 lowercase hex characters"))
    }
}

fn check_commit(commit: &str) -> Result<(), String> {
    let n = commit.len();
    if (n == 40 || n == 64) && commit.bytes().all(is_lower_hex) {
        Ok(())
    } else {
        Err(format!(
            "commit {commit}: need 40 or 64 lowercase hex characters"
        ))
    }
}

fn is_lower_hex(b: u8) -> bool {
    b.is_ascii_digit() || (b'a'..=b'f').contains(&b)
}

fn check_date(date: &str) -> Result<(), String> {
    let b = date.as_bytes();
    if b.len() != 10
        || b[4] != b'-'
        || b[7] != b'-'
        || !b[..4].iter().all(u8::is_ascii_digit)
        || !b[5..7].iter().all(u8::is_ascii_digit)
        || !b[8..10].iter().all(u8::is_ascii_digit)
    {
        return Err(format!("date {date}: need YYYY-MM-DD"));
    }
    let month = two(b[5], b[6]);
    let day = two(b[8], b[9]);
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return Err(format!("date {date}: need YYYY-MM-DD"));
    }
    Ok(())
}

fn two(hi: u8, lo: u8) -> u32 {
    u32::from(hi - b'0') * 10 + u32::from(lo - b'0')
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
    }

    #[test]
    fn the_hash_excludes_the_markers() {
        let doc = "<!-- PREREG:PR-X:BEGIN -->\nhello\n<!-- PREREG:PR-X:END -->\n";
        assert_eq!(block(doc, "PR-X").unwrap(), "\nhello\n");
    }
}
