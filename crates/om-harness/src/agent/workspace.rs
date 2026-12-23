//! The workspace a plan names (packet CTX-2): the port that reads its
//! files, the file identity, and the path and line rules the loop applies
//! before and after the port is asked.
//!
//! A file's identity is [`file_key`]: SHA-256 of `"om-file-v1" 0x00 path
//! 0x00 commit 0x00 bytes`. The commit is the plan's declared commit, so
//! the key names one version of one path at one commit; no parent is in
//! it. The commit is declared by whoever writes the plan and is not checked
//! against the directory: a workspace port has no way to prove which
//! commit its files are at (a hole stated in the R22 card).
//!
//! No absolute path enters the plan or the record: the plan names the
//! workspace (a name and a commit), each read names a path relative to its
//! root, and the root itself is known only to the port.
//!
//! Provenance: written in this repository (packet CTX-2, 2026-12-19). No
//! code from other repositories.

use crate::digest::sha256;
use crate::ir::harness_loop::{
    check_workspace_path, Exclusion, PathFault, RunPolicy, MAX_WORKSPACE_FILE_BYTES,
};
use om_ir::digest::Digest32;

/// What the workspace answered instead of a file's bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkspaceFault {
    /// The path leaves the root through a symbolic link.
    Escapes,
    /// The path names something that is not a regular file.
    NotAFile,
    /// The path names nothing.
    Missing,
    /// The file is longer than the limit the loop gave.
    TooLarge,
    /// The file could not be read; the words go to the run's faults.
    Unreadable(String),
    /// A component of the path is a symbolic link (packet CTX-3), a link
    /// to a file inside the root included.
    SymlinkComponent,
}

impl WorkspaceFault {
    /// The receipted refusal of this fault.
    pub fn path_fault(&self) -> PathFault {
        match self {
            WorkspaceFault::Escapes => PathFault::Escapes,
            WorkspaceFault::NotAFile => PathFault::NotAFile,
            WorkspaceFault::Missing => PathFault::Missing,
            WorkspaceFault::TooLarge => PathFault::TooLarge,
            WorkspaceFault::Unreadable(_) => PathFault::Unreadable,
            WorkspaceFault::SymlinkComponent => PathFault::SymlinkComponent,
        }
    }
}

/// The files of the workspace a plan names. `read` is asked only with a
/// path [`check_path`] accepted, and `limit` is
/// [`MAX_WORKSPACE_FILE_BYTES`]; a file longer than `limit` is
/// [`WorkspaceFault::TooLarge`]. The loop stores every answer by digest,
/// so replay never asks a workspace.
pub trait WorkspacePort {
    fn read(&mut self, path: &[u8], limit: u64) -> Result<Vec<u8>, WorkspaceFault>;

    /// Every regular file under the root (packet CTX-3), as canonical
    /// relative paths sorted by their bytes, leaving out every path one of
    /// `exclusions` matches (an excluded directory is not entered). A
    /// symbolic link anywhere is refused as
    /// [`WorkspaceFault::SymlinkComponent`] naming its path; so is, as
    /// [`WorkspaceFault::NotAFile`], an entry that is neither a regular
    /// file nor a directory, and, as [`WorkspaceFault::Unreadable`], a path
    /// that is not canonical or holds a control byte (it could not be
    /// written on one manifest line). A run never lists; the manifest and
    /// the slice commands do.
    fn list(&mut self, exclusions: &[Exclusion]) -> Listing;
}

/// Why a listing stopped: the path, relative to the root, and the fault.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListFault {
    pub path: Vec<u8>,
    pub fault: WorkspaceFault,
}

/// What [`WorkspacePort::list`] answers.
pub type Listing = Result<Vec<Vec<u8>>, ListFault>;

/// True when a listed path may be written on one manifest line: the path
/// rule holds and no byte is a control byte.
pub fn listable(path: &[u8]) -> bool {
    check_path(path).is_ok() && !path.iter().any(|b| *b < 0x20 || *b == 0x7f)
}

/// The identity of one version of one workspace file.
pub fn file_key(path: &[u8], commit: &[u8], bytes: &[u8]) -> Digest32 {
    let mut pre = Vec::with_capacity(13 + path.len() + commit.len() + bytes.len());
    pre.extend_from_slice(b"om-file-v1");
    pre.push(0);
    pre.extend_from_slice(path);
    pre.push(0);
    pre.extend_from_slice(commit);
    pre.push(0);
    pre.extend_from_slice(bytes);
    sha256(&pre)
}

/// The loop's own path rule, applied before the workspace is asked: a
/// relative path of UTF-8 components separated by single `/`, none empty,
/// `.` or `..`, with no backslash or NUL, at most
/// [`crate::ir::harness_loop::MAX_WORKSPACE_PATH_BYTES`] bytes
/// ([`check_workspace_path`]).
pub fn check_path(path: &[u8]) -> Result<(), PathFault> {
    check_workspace_path(path)
}

/// Every refusal the loop makes of a path before the workspace is asked,
/// in this order: the path rule ([`check_path`]), then the workspace's
/// exclusions (packet CTX-3, [`PathFault::Excluded`]), then the run's
/// slice ([`PathFault::OutOfSlice`]: a path in neither its interior nor
/// its boundary).
pub fn scope_check(path: &[u8], policy: &RunPolicy) -> Result<(), PathFault> {
    check_path(path)?;
    if let Some(w) = &policy.workspace {
        if w.exclusions.iter().any(|e| e.matches(path)) {
            return Err(PathFault::Excluded);
        }
    }
    if let Some(slice) = &policy.slice {
        if slice.role_of(path).is_none() {
            return Err(PathFault::OutOfSlice);
        }
    }
    Ok(())
}

/// [`scope_check`] for a symbol call (packet CODE-4): the path rule and
/// the exclusions, and not the slice's file rules, which the caller asks
/// at symbol level ([`crate::ir::harness_loop::SliceRef::symbol_role`]).
pub fn scope_check_symbol(path: &[u8], policy: &RunPolicy) -> Result<(), PathFault> {
    check_path(path)?;
    if let Some(w) = &policy.workspace {
        if w.exclusions.iter().any(|e| e.matches(path)) {
            return Err(PathFault::Excluded);
        }
    }
    Ok(())
}

/// The lines of a text: each ends at a `\n`, and a last line without one
/// counts. An empty text has no line.
pub fn line_count(text: &str) -> u32 {
    let n = text.split_inclusive('\n').count();
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// What a read shows: the lines `first..=last` (each `None` meaning the
/// file's first or last line) of `bytes`, or the refusal. Returns the
/// lines shown (`0..=0` for an empty file read whole) and their text.
pub fn lines_shown(
    bytes: &[u8],
    content: Digest32,
    first: Option<u32>,
    last: Option<u32>,
) -> Result<(u32, u32, String), PathFault> {
    let Ok(text) = std::str::from_utf8(bytes) else {
        return Err(PathFault::NotText { content });
    };
    let lines = line_count(text);
    let range = || PathFault::LineRange { content, lines };
    if lines == 0 {
        return match (first, last) {
            (None, None) => Ok((0, 0, String::new())),
            (Some(_), _) | (_, Some(_)) => Err(range()),
        };
    }
    let a = first.unwrap_or(1);
    let b = last.unwrap_or(lines);
    if a == 0 || a > b || b > lines {
        return Err(range());
    }
    let shown: String = text
        .split_inclusive('\n')
        .skip(a as usize - 1)
        .take((b - a + 1) as usize)
        .collect();
    Ok((a, b, shown))
}

/// The bytes of a file's longest allowed read, for the port's `limit`.
pub const READ_LIMIT: u64 = MAX_WORKSPACE_FILE_BYTES;

/// The text of a file handed in whole at a reset: one header line naming
/// the path, the commit, the key and the size, then the file. It names no
/// reset, so the same file at two resets is the same message.
pub fn pinned_text(path: &str, commit: &[u8], key: &Digest32, text: &str) -> Vec<u8> {
    let commit_hex: String = commit.iter().map(|b| format!("{b:02x}")).collect();
    let mut out = format!(
        "== file {path} at commit {commit_hex} (key sha256={key}, {} bytes, {} lines), whole, as read in this run\n",
        text.len(),
        line_count(text)
    )
    .into_bytes();
    out.extend_from_slice(text.as_bytes());
    out
}

/// One symbol of a file pinned by its symbols (packet CODE-PIN): its
/// in-file name, its byte span in the file and the code graph's digests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedSymbol<'a> {
    pub name: &'a str,
    pub start: u32,
    pub end: u32,
    pub surface: Digest32,
    pub body: Digest32,
}

/// The text of a file handed in at a reset by its symbols (packet
/// CODE-PIN): one header line naming the path, the commit, the key, the
/// size of the whole file and how many symbols follow; then each symbol, a
/// line naming it, its span (bytes and lines) and digests, then its bytes,
/// ended by a newline if they do not end in one. Like [`pinned_text`] it
/// names no reset. `symbols` are ascending and do not overlap; `None` if a
/// span is empty, out of the text, not on character boundaries or not after
/// the one before it.
pub fn symbol_pinned_text(
    path: &str,
    commit: &[u8],
    key: &Digest32,
    text: &str,
    symbols: &[PinnedSymbol<'_>],
) -> Option<Vec<u8>> {
    let commit_hex: String = commit.iter().map(|b| format!("{b:02x}")).collect();
    let mut out = format!(
        "== file {path} at commit {commit_hex} (key sha256={key}, {} bytes, {} lines), {} symbols as read in this run; the rest of the file is not shown\n",
        text.len(),
        line_count(text),
        symbols.len()
    )
    .into_bytes();
    let mut after = 0usize;
    for s in symbols {
        let (start, end) = (s.start as usize, s.end as usize);
        if start >= end || start < after {
            return None;
        }
        let cut = text.get(start..end)?;
        let first = text.get(..start)?.matches('\n').count() + 1;
        let last = first + cut.strip_suffix('\n').unwrap_or(cut).matches('\n').count();
        out.extend_from_slice(
            format!(
                "-- symbol {} at bytes {start}..{end}, lines {first}..{last} (sha256={}, surface sha256={}, body sha256={})\n",
                s.name,
                sha256(cut.as_bytes()),
                s.surface,
                s.body
            )
            .as_bytes(),
        );
        out.extend_from_slice(cut.as_bytes());
        if !cut.ends_with('\n') {
            out.push(b'\n');
        }
        after = end;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::harness_loop::MAX_WORKSPACE_PATH_BYTES;

    fn d(n: u8) -> Digest32 {
        Digest32([n; 32])
    }

    #[test]
    fn the_path_rule_refuses_each_shape_naming_it() {
        assert_eq!(check_path(b"src/lib.rs"), Ok(()));
        assert_eq!(check_path(b"/etc/passwd"), Err(PathFault::Absolute));
        assert_eq!(check_path(b"a/../b"), Err(PathFault::DotDot));
        assert_eq!(check_path(b".."), Err(PathFault::DotDot));
        for bad in [&b""[..], b"a//b", b"a/", b"./a", b"a\\b", b"a\0b", b"\xff"] {
            assert_eq!(check_path(bad), Err(PathFault::NotCanonical), "{bad:?}");
        }
        let long = vec![b'a'; MAX_WORKSPACE_PATH_BYTES + 1];
        assert_eq!(check_path(&long), Err(PathFault::NotCanonical));
    }

    #[test]
    fn lines_are_counted_and_sliced_exactly() {
        assert_eq!(line_count(""), 0);
        assert_eq!(line_count("a"), 1);
        assert_eq!(line_count("a\n"), 1);
        assert_eq!(line_count("a\nb"), 2);
        let text = b"one\ntwo\nthree";
        assert_eq!(
            lines_shown(text, d(1), None, None),
            Ok((1, 3, "one\ntwo\nthree".to_string()))
        );
        assert_eq!(
            lines_shown(text, d(1), Some(2), Some(2)),
            Ok((2, 2, "two\n".to_string()))
        );
        assert_eq!(
            lines_shown(text, d(1), Some(3), Some(4)),
            Err(PathFault::LineRange {
                content: d(1),
                lines: 3
            })
        );
        assert_eq!(
            lines_shown(text, d(1), Some(3), Some(2)),
            Err(PathFault::LineRange {
                content: d(1),
                lines: 3
            })
        );
        assert_eq!(
            lines_shown(b"", d(1), None, None),
            Ok((0, 0, String::new()))
        );
        assert!(lines_shown(b"", d(1), Some(1), None).is_err());
        assert_eq!(
            lines_shown(b"\xff", d(2), None, None),
            Err(PathFault::NotText { content: d(2) })
        );
    }

    #[test]
    fn the_key_holds_path_commit_and_bytes_with_separators() {
        let k = file_key(b"a", b"c", b"x");
        assert_eq!(k, sha256(b"om-file-v1\0a\0c\0x"));
        assert_ne!(k, file_key(b"a", b"c", b"y"));
        assert_ne!(k, file_key(b"a", b"d", b"x"));
        assert_ne!(k, file_key(b"b", b"c", b"x"));
        // The separators alone would not keep a path with a NUL apart from
        // a commit with one: the path rule refuses NUL and a commit is a
        // fixed 20 or 32 bytes, which is what makes the split unique.
        assert_eq!(file_key(b"a\0c", b"", b"x"), file_key(b"a", b"c\0", b"x"));
        assert_eq!(check_path(b"a\0c"), Err(PathFault::NotCanonical));
    }

    /// Packet CODE-PIN: the symbol message's exact form (lines counted from
    /// 1, a newline added after a span without one), and `None` for each
    /// span that is not a text span after the one before it.
    #[test]
    fn a_symbol_pin_text_has_one_form_and_refuses_a_bad_span() {
        let text = "ab\ncd\né\nlast";
        let one = |start, end| PinnedSymbol {
            name: "x",
            start,
            end,
            surface: d(1),
            body: d(2),
        };
        let key = d(3);
        let got =
            symbol_pinned_text("p.rs", &[0xab; 2], &key, text, &[one(3, 6), one(9, 13)]).unwrap();
        let want = format!(
            "== file p.rs at commit abab (key sha256={key}, {} bytes, 4 lines), 2 symbols as read in this run; the rest of the file is not shown\n\
             -- symbol x at bytes 3..6, lines 2..2 (sha256={}, surface sha256={}, body sha256={})\ncd\n\
             -- symbol x at bytes 9..13, lines 4..4 (sha256={}, surface sha256={}, body sha256={})\nlast\n",
            text.len(),
            sha256(b"cd\n"),
            d(1),
            d(2),
            sha256(b"last"),
            d(1),
            d(2)
        );
        assert_eq!(String::from_utf8(got).unwrap(), want);
        // A span over two lines.
        let two = symbol_pinned_text("p.rs", &[], &key, text, &[one(0, 5)]).unwrap();
        assert!(
            String::from_utf8(two).unwrap().contains(" lines 1..2 "),
            "a span of two lines"
        );
        for (what, spans) in [
            ("empty", vec![one(3, 3)]),
            ("past the end", vec![one(9, 14)]),
            ("inside a character", vec![one(7, 8)]),
            ("before the one before it", vec![one(3, 6), one(0, 2)]),
            ("overlapping the one before it", vec![one(0, 5), one(3, 6)]),
        ] {
            assert_eq!(
                symbol_pinned_text("p.rs", &[], &key, text, &spans),
                None,
                "{what}"
            );
        }
    }
}
