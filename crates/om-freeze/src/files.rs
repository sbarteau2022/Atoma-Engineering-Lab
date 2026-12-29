//! The file and table readers every gate shares: one file read with the
//! path in its error, one walk of a source tree, one split of a markdown
//! table row. Before this module each gate carried its own copy (three
//! walks, two file reads, three row splitters).
//!
//! Provenance: ours.

use std::fs;
use std::path::{Path, PathBuf};

/// The whole file as text; an error names the path.
pub(crate) fn read_text(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// Every regular file under `dir`, depth first. Not entered: `.git`, and a
/// `target` folder, Cargo's build output, unless it stands among sources
/// (under `src`, `tests`, `benches` or `examples`). A link, `dir` itself included, is an error: what it leads to
/// would go unread.
pub(crate) fn walk_files(
    dir: &Path,
    mut each: impl FnMut(&Path) -> Result<(), String>,
) -> Result<(), String> {
    let link = |p: &Path| format!("{}: a link, and the gates read plain files", p.display());
    if dir.is_symlink() {
        return Err(link(dir));
    }
    let mut stack: Vec<PathBuf> = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let sources = d.strip_prefix(dir).is_ok_and(|p| {
            p.iter().any(|c| {
                ["src", "tests", "benches", "examples"]
                    .iter()
                    .any(|s| c == *s)
            })
        });
        let entries = fs::read_dir(&d).map_err(|e| format!("read_dir {}: {e}", d.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("{}: {e}", d.display()))?;
            let path = entry.path();
            let ft = entry
                .file_type()
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let name = entry.file_name();
            if ft.is_dir() {
                if name != ".git" && (name != "target" || sources) {
                    stack.push(path);
                }
            } else if ft.is_symlink() {
                return Err(link(&path));
            } else if ft.is_file() {
                each(&path)?;
            }
        }
    }
    Ok(())
}

/// Each line of `doc` with its number from 1 and whether it is inside a fenced
/// block, fences included.
fn lines(doc: &str) -> impl Iterator<Item = (usize, &str, bool)> {
    let mut fenced = false;
    doc.lines().enumerate().map(move |(i, l)| {
        let fence = l.trim_start().starts_with("```");
        let inside = fenced || fence;
        fenced ^= fence;
        (i + 1, l, inside)
    })
}

/// The lines under the one heading `key` (`## 9`, `### 8.6`), to the next
/// heading of its level or higher, each with its number in `doc`. `None`
/// without such a heading; an error when two lines are one, since either could
/// be meant.
pub(crate) fn section<'a>(
    doc: &'a str,
    key: &str,
) -> Result<Option<Vec<(usize, &'a str)>>, String> {
    let level = key.bytes().take_while(|&c| c == b'#').count();
    let is_key = |l: &str| {
        l.trim_start().strip_prefix(key).is_some_and(|rest| {
            let mut c = rest.chars();
            match c.next() {
                Some('.') => !c.next().is_some_and(|d| d.is_ascii_digit()),
                next => !next.is_some_and(char::is_alphanumeric),
            }
        })
    };
    let mut found: Option<(usize, Vec<(usize, &str)>)> = None;
    let mut open = false;
    for (n, l, fenced) in lines(doc) {
        if !fenced && is_key(l) {
            if let Some((first, _)) = found {
                return Err(format!(
                    "ONE_MIND.md: the heading `{key}` is on line {first} and on line {n}"
                ));
            }
            found = Some((n, Vec::new()));
            open = true;
            continue;
        }
        let marks = l.bytes().take_while(|&c| c == b'#').count();
        if !fenced && marks > 0 && marks <= level && l[marks..].starts_with(' ') {
            open = false;
        }
        if let (true, Some((_, body))) = (open, found.as_mut()) {
            body.push((n, l));
        }
    }
    Ok(found.map(|(_, body)| body))
}

/// The lines of a [`section`] as one text.
pub(crate) fn text_of(section: &[(usize, &str)]) -> String {
    section.iter().flat_map(|(_, l)| [*l, "\n"]).collect()
}

/// The table rows of a [`section`], separator rows left out, as cells. A line
/// with a `|` outside code that is not a whole row is refused: it is a row to
/// a reader and would not be one to a gate.
pub(crate) fn table<'a>(
    section: &[(usize, &'a str)],
    what: &str,
) -> Result<Vec<(usize, Vec<&'a str>)>, String> {
    let mut rows = Vec::new();
    let mut fenced = false;
    for &(n, l) in section {
        let l = l.trim();
        if l.starts_with("```") {
            fenced = !fenced;
        }
        if fenced || !l.split('`').step_by(2).any(|out| out.contains('|')) {
            continue;
        }
        let row = cells(l).ok_or_else(|| {
            format!(
                "ONE_MIND.md:{n}: {what} row cannot be read (it opens and closes with '|'): {l}"
            )
        })?;
        if !is_separator(&row) {
            rows.push((n, row));
        }
    }
    Ok(rows)
}

/// `src` with comments blanked and, with `literals`, the inside of string and
/// character literals too. Line ends stay, so line numbers do. `rust` picks
/// nested block comments and `r#"…"#`; without it the C forms, `R"x(…)x"`
/// included.
pub(crate) fn blank(src: &str, rust: bool, literals: bool) -> String {
    let b = src.as_bytes();
    let mut out = b.to_vec();
    let mut i = 0;
    while i < b.len() {
        if !matches!(b[i], b'/' | b'"' | b'\'' | b'r' | b'b' | b'R') {
            i += 1;
            continue;
        }
        // What starts here ends at `next`; `gone` is the part to blank.
        let (next, gone) = if b[i..].starts_with(b"//") {
            let end = src[i..].find('\n').map_or(b.len(), |j| i + j);
            (end, Some(i..end))
        } else if b[i..].starts_with(b"/*") {
            let mut depth = 1;
            let mut j = i + 2;
            while j < b.len() && depth > 0 {
                if rust && b[j..].starts_with(b"/*") {
                    depth += 1;
                    j += 2;
                } else if b[j..].starts_with(b"*/") {
                    depth -= 1;
                    j += 2;
                } else {
                    j += 1;
                }
            }
            (j, Some(i..j))
        } else if let Some((body, close)) = opens_raw(b, i, rust)
            .then(|| raw_start(&src[i..], rust))
            .flatten()
        {
            let body = i + body;
            let end = src[body..].find(&close).map_or(b.len(), |j| body + j);
            let next = (end + close.len()).min(b.len());
            (next, literals.then_some(body..end))
        } else if b[i] == b'"' || (b[i] == b'\'' && is_char_literal(&src[i + 1..])) {
            let mut j = i + 1;
            while j < b.len() && b[j] != b[i] {
                j += if b[j] == b'\\' { 2 } else { 1 };
            }
            let end = j.min(b.len());
            (end + 1, literals.then_some(i + 1..end))
        } else {
            (i + 1, None)
        };
        for c in gone.map(|g| &mut out[g]).into_iter().flatten() {
            if *c != b'\n' {
                *c = b' ';
            }
        }
        i = next;
    }
    // Whole characters were replaced, so the result is still UTF-8.
    String::from_utf8(out).unwrap_or_default()
}

/// Whether byte `i` can begin a raw string: `r` or `br` in Rust, `R` with or
/// without an encoding prefix in C.
fn opens_raw(b: &[u8], i: usize, rust: bool) -> bool {
    let word = i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
    if rust {
        matches!(b[i], b'r' | b'b') && !word
    } else {
        b[i] == b'R' && (!word || matches!(b[i - 1], b'u' | b'U' | b'L' | b'8'))
    }
}

/// After a `'`: a character literal, not a lifetime, a label or a digit
/// separator.
fn is_char_literal(rest: &str) -> bool {
    let mut c = rest.chars();
    match c.next() {
        Some('\\') => true,
        Some(_) => c.next() == Some('\''),
        None => false,
    }
}

/// A raw string opening at the start of `s`: the bytes before its body and
/// what closes it.
fn raw_start(s: &str, rust: bool) -> Option<(usize, String)> {
    if rust {
        let after = s.strip_prefix('b').unwrap_or(s).strip_prefix('r')?;
        let hashes = after.len() - after.trim_start_matches('#').len();
        after[hashes..].strip_prefix('"')?;
        let close = format!("\"{}", "#".repeat(hashes));
        Some((s.len() - after.len() + hashes + 1, close))
    } else {
        let after = s.strip_prefix("R\"")?;
        let delim = &after[..after.find('(')?];
        Some((delim.len() + 3, format!("){delim}\"")))
    }
}

/// The trimmed cells of a markdown table row `| a | b |`; `None` unless the
/// line opens and closes with `|`.
pub(crate) fn cells(line: &str) -> Option<Vec<&str>> {
    let inner = line.strip_prefix('|')?.strip_suffix('|')?;
    Some(inner.split('|').map(str::trim).collect())
}

/// A header separator row: every cell is dashes, with an optional `:` at
/// either end for alignment.
pub(crate) fn is_separator(cells: &[&str]) -> bool {
    !cells.is_empty()
        && cells.iter().all(|c| {
            let c = c.strip_prefix(':').unwrap_or(c);
            let c = c.strip_suffix(':').unwrap_or(c);
            !c.is_empty() && c.bytes().all(|b| b == b'-')
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_need_both_pipes() {
        assert_eq!(cells("| a | b |"), Some(vec!["a", "b"]));
        assert_eq!(cells("| a | b"), None);
        assert_eq!(cells("a | b |"), None);
    }

    #[test]
    fn separator_takes_alignment_colons_only() {
        assert!(is_separator(&["---", ":--", "--:", ":-:"]));
        assert!(!is_separator(&["---", ""]));
        assert!(!is_separator(&["-x-"]));
        assert!(!is_separator(&[]));
        assert!(!is_separator(&[":"]));
    }

    #[test]
    fn a_table_is_its_whole_rows() {
        let at = |l: &'static str| (1, l);
        let rows = table(
            &[
                at("| a | b | c |"),
                at("| --- | --- | --- |"),
                at("plain `a|b`"),
            ],
            "t",
        );
        assert_eq!(rows.unwrap(), [(1, vec!["a", "b", "c"])]);
        for bad in ["a | b |", "| a | b"] {
            assert!(table(&[at(bad)], "t").is_err(), "{bad}");
        }
    }

    #[test]
    fn walk_skips_target_and_git_only() {
        let dir = std::env::temp_dir().join(format!("om-freeze-walk-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        for sub in ["a/b", "target/x", ".git/y", "tests"] {
            fs::create_dir_all(dir.join(sub)).unwrap();
            fs::write(dir.join(sub).join("f.rs"), "").unwrap();
        }
        let mut seen = Vec::new();
        walk_files(&dir, |p| {
            seen.push(p.strip_prefix(&dir).unwrap().to_path_buf());
            Ok(())
        })
        .unwrap();
        seen.sort();
        assert_eq!(
            seen,
            [PathBuf::from("a/b/f.rs"), PathBuf::from("tests/f.rs")]
        );
        let err = walk_files(&dir, |_| Err("stop".into())).unwrap_err();
        assert_eq!(err, "stop");
        fs::remove_dir_all(&dir).unwrap();
    }
}
