//! The format of a frozen preregistration (ONE_MIND.md §0.3): the block
//! between an id's markers in the document, and one line an id in the freeze
//! file. Text in, typed entries out. Nothing here opens a file, runs git or
//! hashes, and the crate has no dependencies: each reader takes the SHA-256 of
//! the block with its own side's function.
//!
//! Two crates read it: `om-freeze`, which enters and verifies blocks against
//! the repository, and `om-harness-model`, whose `om-loop govern` holds a run
//! to its frozen block. It is its own crate so the harness does not depend on
//! the repository's checks to do so (ONE_MIND.md §3.3.1).
//!
//! Provenance: moved from `om-freeze`'s `freeze.rs` on 2026-12-24, written in
//! this repository (packet P7-04, ONE_MIND.md §8.4.3); the code is unchanged but
//! for three checks that `om-freeze` calls and are now public.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

/// The document that holds the blocks, at the repository root.
pub const DOCUMENT: &str = "ONE_MIND.md";
/// The file of freeze lines, at the repository root.
pub const FREEZE_FILE: &str = "preregistrations.freeze";

/// One freeze line: the fields in the order the line holds them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// The preregistration id, as [`check_id`] takes it.
    pub id: String,
    /// SHA-256 of the block's bytes, 64 lowercase hex characters.
    pub sha256: String,
    /// The commit the line names, 40 or 64 lowercase hex characters.
    pub commit: String,
    /// `YYYY-MM-DD`, as [`check_date`] takes it.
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

/// Every entry of the freeze file's text, in file order. An empty text has
/// none. Refused: a CR, a missing final newline, a blank or malformed line,
/// and a second line for one id.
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

/// ASCII letters, digits and hyphens, the first a letter.
pub fn check_id(id: &str) -> Result<(), String> {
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

/// The shape only: 40 or 64 lowercase hex characters. Whether the commit
/// exists is not asked.
pub fn check_commit(commit: &str) -> Result<(), String> {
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

/// `YYYY-MM-DD`, a day of the Gregorian calendar.
pub fn check_date(date: &str) -> Result<(), String> {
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
    let year = two(b[0], b[1]) * 100 + two(b[2], b[3]);
    let leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    let length = match month {
        2 => 28 + u32::from(leap),
        4 | 6 | 9 | 11 => 30,
        1..=12 => 31,
        _ => 0,
    };
    if !(1..=length).contains(&day) {
        return Err(format!("date {date}: need YYYY-MM-DD"));
    }
    Ok(())
}

fn two(hi: u8, lo: u8) -> u32 {
    u32::from(hi - b'0') * 10 + u32::from(lo - b'0')
}
