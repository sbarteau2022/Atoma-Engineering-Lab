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

/// Whether git ignores `path`. Outside a repository nothing is ignored.
pub(crate) fn ignored(path: &Path) -> bool {
    let (Some(parent), Some(name)) = (path.parent(), path.file_name().and_then(|n| n.to_str()))
    else {
        return false;
    };
    crate::freeze::git_command(parent, &["check-ignore", "-q", "--", name])
        .output()
        .is_ok_and(|o| o.status.success())
}

/// Every regular file under `dir`, depth first. Not entered: `.git`, and a
/// `target` folder that git ignores, Cargo's build output, unless it stands
/// among sources (under `src`, `tests`, `benches` or `examples`). A link,
/// `dir` itself included, is an error: what it leads to would go unread.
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
                if name != ".git" && (name != "target" || sources || !ignored(&path)) {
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

/// The one rule for fenced blocks, CommonMark's: three or more backticks or
/// tildes open one, a backtick fence only when no backtick follows on the
/// line, and the same mark, at least as many, alone on a line closes it.
#[derive(Default)]
struct Fence(Option<(char, usize)>);

impl Fence {
    /// Whether `line` is inside a fenced block, the fences included.
    fn holds(&mut self, line: &str) -> bool {
        let t = line.trim_start();
        let Some(mark @ ('`' | '~')) = t.chars().next() else {
            return self.0.is_some();
        };
        let n = t.len() - t.trim_start_matches(mark).len();
        match self.0 {
            Some((m, len)) => {
                if m == mark && n >= len && t[n..].trim().is_empty() {
                    self.0 = None;
                }
                true
            }
            None if n >= 3 && !(mark == '`' && t[n..].contains('`')) => {
                self.0 = Some((mark, n));
                true
            }
            None => false,
        }
    }
}

/// Each line of `doc` with its number from 1 and whether it is inside a fenced
/// block, fences included.
fn lines(doc: &str) -> impl Iterator<Item = (usize, &str, bool)> {
    let mut fence = Fence::default();
    doc.lines()
        .enumerate()
        .map(move |(i, l)| (i + 1, l, fence.holds(l)))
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
    let number = key[level..].trim();
    // The marks, any number of spaces, then the number.
    let is_key = |l: &str| {
        let l = l.trim_start();
        let marks = l.bytes().take_while(|&c| c == b'#').count();
        let title = &l[marks..];
        let title = (marks == level && title.starts_with([' ', '\t'])).then(|| title.trim_start());
        title
            .and_then(|t| t.strip_prefix(number))
            .is_some_and(|rest| {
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

/// Where the `|` of `s` that no backslash escapes stand.
fn pipes(s: &str) -> impl Iterator<Item = usize> + '_ {
    let mut escaped = false;
    s.bytes().enumerate().filter_map(move |(i, c)| {
        let pipe = c == b'|' && !escaped;
        escaped = c == b'\\' && !escaped;
        pipe.then_some(i)
    })
}

/// A `|` outside code spans. A backtick with no partner opens none.
fn pipe_outside_code(l: &str) -> bool {
    let parts: Vec<&str> = l.split('`').collect();
    parts.iter().enumerate().any(|(i, part)| {
        let code = i % 2 == 1 && i + 1 < parts.len();
        !code && pipes(part).next().is_some()
    })
}

/// The table rows of a [`section`], separator rows left out, as cells. A line
/// that is a row to a reader and would not be one to a gate is refused: one
/// with a `|` outside code, and every line directly under a row, as markdown
/// takes it for a row too.
pub(crate) fn table<'a>(
    section: &[(usize, &'a str)],
    what: &str,
) -> Result<Vec<(usize, Vec<&'a str>)>, String> {
    let mut rows = Vec::new();
    let mut fence = Fence::default();
    let mut under_row = false;
    for &(n, l) in section {
        let l = l.trim();
        if fence.holds(l) || l.is_empty() || l.starts_with(['#', '>']) {
            under_row = false;
            continue;
        }
        if !under_row && !l.starts_with('|') && !pipe_outside_code(l) {
            continue;
        }
        let row = cells(l).ok_or_else(|| {
            format!(
                "ONE_MIND.md:{n}: {what} row cannot be read (it opens and closes with '|'): {l}"
            )
        })?;
        under_row = true;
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
        if !matches!(b[i], b'/' | b'"' | b'\'' | b'r' | b'b' | b'c' | b'R') {
            i += 1;
            continue;
        }
        // What starts here ends at `next`; `gone` is the part to blank.
        let (next, gone) = if b[i..].starts_with(b"//") {
            let mut end = src[i..].find('\n').map_or(b.len(), |j| i + j);
            // In C a backslash at the end of the line carries the comment on.
            while !rust && end < b.len() && src[..end].trim_end_matches('\r').ends_with('\\') {
                end = src[end + 1..].find('\n').map_or(b.len(), |j| end + 1 + j);
            }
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

/// Whether byte `i` can begin a raw string: `r`, `br` or `cr` in Rust, `R` with or
/// without an encoding prefix in C.
fn opens_raw(b: &[u8], i: usize, rust: bool) -> bool {
    let word = i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
    if rust {
        matches!(b[i], b'r' | b'b' | b'c') && !word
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
        let after = s.strip_prefix(['b', 'c']).unwrap_or(s).strip_prefix('r')?;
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
/// line opens and closes with `|`. A `\|` is text in a cell.
pub(crate) fn cells(line: &str) -> Option<Vec<&str>> {
    let ends: Vec<usize> = pipes(line).collect();
    if ends.len() < 2 || ends[0] != 0 || *ends.last()? != line.len() - 1 {
        return None;
    }
    Some(
        ends.windows(2)
            .map(|w| line[w[0] + 1..w[1]].trim())
            .collect(),
    )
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

    /// `~` marks a blanked byte.
    #[test]
    fn comments_and_literals_are_blanked_by_the_language() {
        // (source, Rust, C)
        let cases: &[(&str, &str, &str)] = &[
            ("a // x\nb", "a ~~~~\nb", "a ~~~~\nb"),
            ("a // x\\\ny\nz", "a ~~~~~\ny\nz", "a ~~~~~\n~\nz"),
            (
                "// x\\\r\ny\\\nz\nw",
                "~~~~~~\ny\\\nz\nw",
                "~~~~~~\n~~\n~\nw",
            ),
            ("// x\\", "~~~~~", "~~~~~"),
            (
                "a /* b /* c */ d */ e",
                "a ~~~~~~~~~~~~~~~~~ e",
                "a ~~~~~~~~~~~~ d */ e",
            ),
            ("a /* b\nc", "a ~~~~\n~", "a ~~~~\n~"),
            ("f(\"a\\\"b\", x)", "f(\"~~~~\", x)", "f(\"~~~~\", x)"),
            ("x = \"ab", "x = \"~~", "x = \"~~"),
            ("'\"' y 'a z", "'~' y 'a z", "'~' y 'a z"),
            ("'\\'' y", "'~~' y", "'~~' y"),
            ("é r\"\\\" // c", "é r\"~\" ~~~~", "é r\"~~~~~~~"),
            (
                "x r#\"a\"b\"# // c",
                "x r#\"~~~\"# ~~~~",
                "x r#\"~\"b\"~~~~~~",
            ),
            ("br##\"a\"#\"## k", "br##\"~~~\"## k", "br##\"~\"#\"~~~~"),
            ("cr\"\\\" k", "cr\"~\" k", "cr\"~~~~"),
            ("R\"x(a)\" )x\" k", "R\"~~~~\" )x\"~~", "R\"x(~~~~)x\" k"),
            ("u8R\"(a\"b)\" k", "u8R\"~~\"b)\"~~", "u8R\"(~~~)\" k"),
            ("LR\"(\\)\" k", "LR\"~~~\" k", "LR\"(~)\" k"),
        ];
        for (src, rust, c) in cases {
            for (is_rust, want) in [(true, rust), (false, c)] {
                let want = want.replace('~', " ");
                assert_eq!(blank(src, is_rust, true), want, "{src:?} rust {is_rust}");
            }
        }
        assert_eq!(blank("a(\"b\") // c", true, false), "a(\"b\")     ");
        assert_eq!(blank("r\"/*\" k", true, false), "r\"/*\" k");
    }

    #[test]
    fn a_raw_string_is_not_the_end_of_a_name() {
        let at = |s: &str, rust| opens_raw(s.as_bytes(), s.find(['r', 'R']).unwrap(), rust);
        for s in ["r\"", " r\"", "(r\""] {
            assert!(at(s, true), "{s}");
        }
        for s in ["ar\"", "_r\"", "1r\""] {
            assert!(!at(s, true), "{s}");
        }
        for s in ["R\"", " R\"", "uR\"", "UR\"", "LR\"", "8R\""] {
            assert!(at(s, false), "{s}");
        }
        for s in ["xR\"", "_R\""] {
            assert!(!at(s, false), "{s}");
        }
        assert!(!at("r\"", false));
        assert!(!at("R\"", true));
    }

    #[test]
    fn a_fence_closes_on_its_own_mark_alone() {
        // Each line, and whether it is inside a block.
        let doc = [
            ("a", false),
            ("``x``", false),
            ("``` a`b", false),
            ("```", true),
            ("x", true),
            ("~~~", true),
            ("``` x", true),
            ("````", true),
            ("b", false),
            ("~~~~ a`b", true),
            ("~~~", true),
            ("  ~~~~  ", true),
            ("c", false),
        ];
        let mut fence = Fence::default();
        for (n, (line, inside)) in doc.iter().enumerate() {
            assert_eq!(fence.holds(line), *inside, "line {n} {line:?}");
        }
    }

    #[test]
    fn a_section_is_under_the_heading_of_its_level() {
        let got = |doc: &str| {
            section(doc, "## 9")
                .unwrap()
                .map(|l| l.iter().map(|r| r.1).collect::<Vec<_>>().join(","))
        };
        assert_eq!(
            got("## 9. T\na\n### 9.1\nb\n# c\nd"),
            Some("a,### 9.1,b".into())
        );
        assert_eq!(got("##  9 T\na\n#x\n## 10\nd"), Some("a,#x".into()));
        for other in [
            "##9\na",
            "### 9\na",
            "# 9\na",
            "## 9.1\na",
            "## 90\na",
            "## 9b\na",
            "```\n## 9\n```",
        ] {
            assert_eq!(got(other), None, "{other}");
        }
        assert!(section("## 9\n## 9.\n", "## 9").is_err());
    }

    #[test]
    fn a_row_of_one_cell_is_a_row() {
        assert_eq!(cells("| a |"), Some(vec!["a"]));
        assert_eq!(cells("||"), Some(vec![""]));
        assert_eq!(cells("|"), None);
        assert_eq!(cells("| a \\| b |"), Some(vec!["a \\| b"]));
    }

    #[test]
    fn walk_reads_a_target_that_holds_sources_or_that_git_keeps() {
        let dir = std::env::temp_dir().join(format!("om-freeze-walk2-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let made = crate::freeze::git_command(&dir, &["init", "--quiet"]).output();
        assert!(made.unwrap().status.success());
        for sub in ["src/target", "examples/x/target", "target"] {
            fs::create_dir_all(dir.join(sub)).unwrap();
            fs::write(dir.join(sub).join("f.rs"), "").unwrap();
        }
        let seen = |exclude: &str| {
            fs::write(dir.join(".git/info/exclude"), exclude).unwrap();
            let mut seen = Vec::new();
            walk_files(&dir, |p| {
                seen.push(p.strip_prefix(&dir).unwrap().to_path_buf());
                Ok(())
            })
            .unwrap();
            seen.sort();
            seen
        };
        let kept = ["examples/x/target/f.rs", "src/target/f.rs"].map(PathBuf::from);
        assert_eq!(seen("target/\n"), kept);
        assert_eq!(seen("").len(), 3);
        fs::remove_dir_all(&dir).unwrap();
    }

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
                at(""),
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
        fs::create_dir_all(&dir).unwrap();
        let made = crate::freeze::git_command(&dir, &["init", "--quiet"]).output();
        assert!(made.unwrap().status.success());
        fs::write(dir.join(".git/info/exclude"), "target/\n").unwrap();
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
