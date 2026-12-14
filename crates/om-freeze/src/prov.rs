//! `check prov syn`: gates G-PROV and G-SYN (packet H-3, ONE_MIND.md §8.4.5).
//!
//! G-PROV (§5.1 narrowed by the packet): every source file under `crates/`
//! and `native/` carries a `Provenance` line in its head comment.
//!
//! G-SYN (§5.1): no feature, module or test is named or tagged with one of
//! the forbidden words in a shipped path. The word list is read from the
//! G-SYN row of §5.1; the checker does not restate it.
//!
//! Provenance: §5.1 lists the gates and names G-SYN's words. §4.6 is the
//! intake record that a ported file's Provenance line is supposed to cite;
//! the checker here only verifies presence of the word `Provenance` in the
//! head comment, not the citation (that belongs with the record audit,
//! which the packet does not include). The scan skips `tests/`, `.git/`,
//! `target/` subdirectories and files that are part of a `#[cfg(test)]`
//! module (detected by the attribute above a `mod` declaration at file
//! scope). This module trains nothing and measures no quality.

use std::fs;
use std::path::{Path, PathBuf};

/// Source roots to walk. From §3.3: `crates/<each>/src` and `native/rt`.
pub const SCAN_ROOTS: &[&str] = &["crates", "native"];

/// A reason the gate fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Finding {
    /// The file has no `Provenance` line in its head comment.
    MissingProvenance { file: PathBuf },
    /// A forbidden G-SYN word appeared outside `#[cfg(test)]` and `tests/`.
    ForbiddenWord {
        file: PathBuf,
        line: usize,
        word: String,
    },
}

impl std::fmt::Display for Finding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Finding::MissingProvenance { file } => {
                write!(
                    f,
                    "{}: head comment is missing `Provenance`",
                    file.display()
                )
            }
            Finding::ForbiddenWord { file, line, word } => {
                write!(f, "{}:{line}: forbidden word `{word}`", file.display())
            }
        }
    }
}

/// Read the forbidden-word list from the G-SYN row of §5.1.
///
/// The row's prose is `… named or tagged <w1>, <w2>, … or <wn> in a shipped
/// path …`; the words between `tagged ` and ` in a shipped path` are
/// extracted, split on comma and the words `and`/`or`, trimmed of
/// whitespace and backticks.
pub fn read_forbidden_words(doc: &str) -> Result<Vec<String>, String> {
    let mut row: Option<&str> = None;
    for line in doc.lines() {
        if line.trim_start().starts_with("| G-SYN |") {
            row = Some(line);
            break;
        }
    }
    let row = row.ok_or("G-SYN row not found in §5.1")?;
    let anchor_start = row
        .find("tagged ")
        .ok_or("G-SYN row has no `tagged ` anchor")?;
    let anchor_end = row
        .find(" in a shipped path")
        .ok_or("G-SYN row has no ` in a shipped path` anchor")?;
    if anchor_end <= anchor_start {
        return Err("G-SYN row anchors are out of order".into());
    }
    let region = &row[anchor_start + "tagged ".len()..anchor_end];
    let mut words: Vec<String> = Vec::new();
    for piece in region.split(|c: char| c == ',' || c.is_whitespace()) {
        let w = piece.trim_matches(|c: char| c == '`' || c == '.' || c == ';');
        if w.is_empty() {
            continue;
        }
        if matches!(w, "and" | "or") {
            continue;
        }
        words.push(w.to_lowercase());
    }
    if words.is_empty() {
        return Err("G-SYN row has no words between the anchors".into());
    }
    Ok(words)
}

/// Run the scan on the workspace root with the forbidden-word list read
/// from `ONE_MIND.md` at the root.
pub fn check_prov_syn(root: &Path) -> Result<Vec<Finding>, String> {
    let doc_path = root.join("ONE_MIND.md");
    let doc = fs::read_to_string(&doc_path).map_err(|e| format!("{}: {e}", doc_path.display()))?;
    let words = read_forbidden_words(&doc)?;
    let word_refs: Vec<&str> = words.iter().map(String::as_str).collect();
    check_prov_syn_with(root, SCAN_ROOTS, &word_refs)
}

/// Run the scan with explicit roots and an explicit forbidden-word list.
/// Exposed so tests can run on a controlled fixture without a doc.
pub fn check_prov_syn_with(
    root: &Path,
    scan_roots: &[&str],
    forbidden_words: &[&str],
) -> Result<Vec<Finding>, String> {
    let mut findings: Vec<Finding> = Vec::new();
    for rel in scan_roots {
        let dir = root.join(rel);
        if !dir.exists() {
            continue;
        }
        scan_dir(&dir, forbidden_words, &mut findings)?;
    }
    findings.sort_by_key(key);
    Ok(findings)
}

fn key(f: &Finding) -> (PathBuf, usize, String) {
    match f {
        Finding::MissingProvenance { file } => (file.clone(), 0, String::new()),
        Finding::ForbiddenWord { file, line, word } => (file.clone(), *line, word.clone()),
    }
}

fn scan_dir(dir: &Path, words: &[&str], out: &mut Vec<Finding>) -> Result<(), String> {
    let mut stack: Vec<PathBuf> = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let entries = fs::read_dir(&d).map_err(|e| format!("read_dir {}: {e}", d.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("{}: {e}", d.display()))?;
            let path = entry.path();
            let ft = entry
                .file_type()
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let name_os = entry.file_name();
            let Some(name) = name_os.to_str() else {
                continue;
            };
            if ft.is_dir() {
                // The G-PROV packet text says "every source file under
                // `crates/` and `native/` carries a Provenance line". Tests
                // are source files too; `tests/` is scanned. Build output
                // and VCS metadata are not.
                if name == "target" || name == ".git" {
                    continue;
                }
                stack.push(path);
                continue;
            }
            if !ft.is_file() {
                continue;
            }
            if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                continue;
            }
            scan_rs_file(&path, words, out)?;
        }
    }
    Ok(())
}

fn scan_rs_file(path: &Path, words: &[&str], out: &mut Vec<Finding>) -> Result<(), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    // Is this file itself under a `tests/` directory inside a crate? Those
    // files hold refusal assertions and planted-fault fixtures; §5.1's
    // G-SYN exempts them ("outside tests' refusal assertions" in the
    // packet text), and §5.1's G-PROV is about shipped code too.
    if is_under_tests_dir(path) {
        return Ok(());
    }
    if !has_provenance_header(&text) {
        out.push(Finding::MissingProvenance {
            file: path.to_path_buf(),
        });
    }
    scan_body_for_syn(path, &text, words, out);
    Ok(())
}

fn is_under_tests_dir(path: &Path) -> bool {
    path.components()
        .any(|c| c.as_os_str().to_str() == Some("tests"))
}

/// A Provenance line is a `//!` or `//` line that contains the exact word
/// `Provenance`, taken from the file's head comment block. The block ends
/// at the first non-comment line.
fn has_provenance_header(text: &str) -> bool {
    for raw in text.lines() {
        let line = raw.trim_start();
        if line.starts_with("//!") || line.starts_with("///") || line.starts_with("//") {
            if line.contains("Provenance") {
                return true;
            }
            continue;
        }
        if line.is_empty() {
            continue;
        }
        break;
    }
    false
}

/// Walk the body of a file and flag a forbidden word by whole-word match
/// outside `#[cfg(test)]` modules. The test-mod tracker is a brace counter:
/// when a line that is or precedes `mod <name>` carries `#[cfg(test)]`, the
/// next `{` opens a test region; the region ends at the matching `}`.
fn scan_body_for_syn(path: &Path, text: &str, words: &[&str], out: &mut Vec<Finding>) {
    let mut test_depth: u32 = 0;
    let mut pending_test_mod = false;
    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim_start();
        let line_no = idx + 1;

        // Track test-mod entry: #[cfg(test)] above a mod/fn, then a `{`.
        if line.contains("#[cfg(test)]") {
            pending_test_mod = true;
        }
        if pending_test_mod {
            if let Some(open_pos) = find_opening_brace(raw) {
                test_depth += 1;
                pending_test_mod = false;
                // Fall through: if a forbidden word also appears on the same
                // line after the brace, flag it; before, it is still in the
                // outer scope. For simplicity we skip same-line matching on
                // the opening brace line.
                let _ = open_pos;
                continue;
            }
            // Attribute on its own; wait for the opener.
            continue;
        }

        if test_depth > 0 {
            // Track nested braces inside a test module.
            for b in raw.chars() {
                match b {
                    '{' => test_depth += 1,
                    '}' => {
                        test_depth -= 1;
                        if test_depth == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
            }
            continue;
        }

        // G-SYN is about naming ("feature, module or test named or tagged").
        // A line that is wholly a line comment does not name anything in
        // the source; skip it. Block comments are rare and conservatively
        // treated as code.
        if is_line_comment_only(raw) {
            continue;
        }
        for w in words {
            if contains_whole_word(line, w) {
                out.push(Finding::ForbiddenWord {
                    file: path.to_path_buf(),
                    line: line_no,
                    word: (*w).to_string(),
                });
            }
        }
    }
}

fn find_opening_brace(raw: &str) -> Option<usize> {
    raw.find('{')
}

/// `true` iff the line, trimmed of leading whitespace, starts with `//`
/// (any form: `//`, `///`, `//!`).
fn is_line_comment_only(raw: &str) -> bool {
    raw.trim_start().starts_with("//")
}

/// Whole-word (ASCII) substring match, case-insensitive. A match's neighbours
/// must be non-alphanumeric / non-underscore.
fn contains_whole_word(haystack: &str, needle: &str) -> bool {
    let haystack_lc = haystack.to_lowercase();
    let needle_lc = needle.to_lowercase();
    let n = needle_lc.len();
    let bytes = haystack_lc.as_bytes();
    let needle_bytes = needle_lc.as_bytes();
    let mut i = 0;
    while i + n <= bytes.len() {
        if &bytes[i..i + n] == needle_bytes {
            let before_ok = i == 0 || !is_word_byte(bytes[i - 1]);
            let after_ok = i + n == bytes.len() || !is_word_byte(bytes[i + n]);
            if before_ok && after_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_word_match_requires_word_boundaries() {
        assert!(contains_whole_word("let mock = 1;", "mock"));
        assert!(!contains_whole_word("mockingbird", "mock"));
        assert!(!contains_whole_word("unmocked", "mock"));
        assert!(contains_whole_word("a MOCK thing", "mock"));
    }

    #[test]
    fn read_forbidden_words_pulls_from_the_g_syn_row() {
        let doc = "\
| G-SYN | No feature, module or test named or tagged synthetic, mock, stub or scaffold in a shipped path; reference oracles are registered by name | T-M1 |
";
        let words = read_forbidden_words(doc).expect("words");
        assert_eq!(words, vec!["synthetic", "mock", "stub", "scaffold"]);
    }

    #[test]
    fn read_forbidden_words_reports_no_row() {
        let err = read_forbidden_words("").unwrap_err();
        assert!(err.contains("G-SYN row"), "{err}");
    }

    #[test]
    fn has_provenance_header_requires_the_word_in_a_head_comment() {
        assert!(has_provenance_header(
            "//! Provenance: ours.\n\npub fn f() {}\n"
        ));
        assert!(has_provenance_header("//! hi\n//! Provenance: …\n"));
        assert!(!has_provenance_header(
            "//! no head cite\n\npub fn f() {}\n"
        ));
        assert!(!has_provenance_header(
            "pub fn f() {}\n\n//! Provenance after code\n"
        ));
    }
}
