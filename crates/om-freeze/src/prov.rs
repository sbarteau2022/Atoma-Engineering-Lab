//! `check prov syn`: gates G-PROV and G-SYN (packets H-3 and K-6, ONE_MIND.md
//! §8.4.5, §8.4.6).
//!
//! G-PROV: every source file under `crates/`, `native/` and `scripts/`
//! carries a `Provenance` line in its head comment. Every source kind is
//! read: `.rs`, `.cpp`, `.cc`, `.c`, `.h`, `.hpp`, `.mm`, `.metal`, `.cu`,
//! `.sh` and `.py`. A path is never skipped because it is named `tests`; a
//! test file is a source file.
//!
//! G-SYN: no source file holds a forbidden word in code. A word counts as a
//! whole identifier and as a part of one (`MockEngine`, `fake_clock`,
//! `stub_`), compared without case, in every source kind, in `tests/`
//! directories and `#[cfg(test)]` modules too. Comments, and in Python every
//! triple-quoted string (docstrings), name nothing and are not read. The only file allowed to hold
//! the words is the checker's own word list file, [`WORD_LIST_FILE`]; this
//! document (ONE_MIND.md) is markdown and is not a source kind. The words
//! are read from the document: the G-SYN row of §5.1, and `fake`, which §0.4
//! rules 1 and 4 forbid (the G-SYN row does not list it, and K-6 names
//! `fake_clock` as a case that must be caught).
//!
//! `sandbox/` holds unchanged source copies that carry no header of ours and
//! `evidence/` holds receipts; neither is scanned. Both rules are about code
//! this repository writes.
//!
//! Provenance: written in this repository (packets H-3 and K-6). §5.1 lists
//! the gates and G-SYN's words; §0.4 names the fakes; §3.3 requires a
//! Provenance line on every code file. This checker only looks for the word
//! `Provenance` in the head comment, not at the citation (the record audit
//! owns that).

use std::fs;
use std::path::{Path, PathBuf};

/// Source roots to walk: the homes of code this repository writes.
pub const SCAN_ROOTS: &[&str] = &["crates", "native", "scripts"];

/// File extensions read as source.
pub const SOURCE_EXTS: &[&str] = &[
    "rs", "cpp", "cc", "cxx", "c", "h", "hh", "hpp", "inc", "m", "mm", "metal", "cu", "js", "sh",
    "py",
];

/// The one file allowed to hold the forbidden words: the checker's own.
pub const WORD_LIST_FILE: &str = "crates/om-freeze/src/prov.rs";

/// A reason the gate fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Finding {
    /// The file has no `Provenance` line in its head comment.
    MissingProvenance { file: PathBuf },
    /// A forbidden word appears in code; `ident` is the identifier or token
    /// that holds it.
    ForbiddenWord {
        file: PathBuf,
        line: usize,
        word: String,
        ident: String,
    },
}

impl std::fmt::Display for Finding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Finding::MissingProvenance { file } => {
                write!(
                    f,
                    "{}: head comment has no `Provenance` line (G-PROV, §3.3)",
                    file.display()
                )
            }
            Finding::ForbiddenWord {
                file,
                line,
                word,
                ident,
            } => {
                write!(
                    f,
                    "{}:{line}: forbidden word `{word}` in `{ident}` (G-SYN, §5.1)",
                    file.display()
                )
            }
        }
    }
}

/// Read the forbidden-word list from the document: the G-SYN row of §5.1,
/// and `fake` when §0.4 names it.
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
    let s04 = crate::files::section(doc, "### 0.4")?.ok_or("§0.4 (`### 0.4 `) not found")?;
    let names_fake = crate::files::text_of(&s04)
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| w == "fake");
    if names_fake && !words.iter().any(|w| w == "fake") {
        words.push("fake".to_string());
    }
    Ok(words)
}

/// Run the scan on the workspace root with the forbidden-word list read
/// from `ONE_MIND.md` at the root.
pub fn check_prov_syn(root: &Path) -> Result<Vec<Finding>, String> {
    let doc_path = root.join("ONE_MIND.md");
    let doc = crate::files::read_text(&doc_path)?;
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
        scan_dir(root, &dir, forbidden_words, &mut findings)?;
    }
    findings.sort_by_key(key);
    Ok(findings)
}

fn key(f: &Finding) -> (PathBuf, usize, String) {
    match f {
        Finding::MissingProvenance { file } => (file.clone(), 0, String::new()),
        Finding::ForbiddenWord {
            file, line, word, ..
        } => (file.clone(), *line, word.clone()),
    }
}

fn scan_dir(root: &Path, dir: &Path, words: &[&str], out: &mut Vec<Finding>) -> Result<(), String> {
    // Build output and VCS metadata are not source; no other directory is
    // skipped, `tests` included.
    crate::files::walk_files(dir, |path| {
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let ext = path.extension().and_then(|s| s.to_str());
        match ext.map(str::to_ascii_lowercase) {
            Some(ext) if SOURCE_EXTS.contains(&ext.as_str()) => {
                scan_file(root, path, &ext, words, out)
            }
            _ if name == "Cargo.toml" => scan_features(root, path, words, out),
            _ if name.starts_with("Dockerfile") || name == "Makefile" => {
                scan_file(root, path, "sh", words, out)
            }
            None => match shebang(path)? {
                Some(first) if first.contains("python") => scan_file(root, path, "py", words, out),
                Some(_) => scan_file(root, path, "sh", words, out),
                None => Ok(()),
            },
            _ => Ok(()),
        }
    })
}

/// The first line of a file that names its interpreter.
fn shebang(path: &Path) -> Result<Option<String>, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let first = bytes.split(|&c| c == b'\n').next().unwrap_or_default();
    Ok(first
        .starts_with(b"#!")
        .then(|| String::from_utf8_lossy(first).into_owned()))
}

/// One finding for each word that `ident`, a name on `line` of `file`, holds.
fn named(file: &Path, line: usize, ident: &str, words: &[&str], out: &mut Vec<Finding>) {
    let lower = ident.to_ascii_lowercase();
    for w in words {
        let word = w.to_ascii_lowercase();
        if lower.contains(&word) {
            out.push(Finding::ForbiddenWord {
                file: file.to_path_buf(),
                line,
                word,
                ident: ident.to_string(),
            });
        }
    }
}

/// G-SYN names features too: the keys under `[features]`.
fn scan_features(
    root: &Path,
    path: &Path,
    words: &[&str],
    out: &mut Vec<Finding>,
) -> Result<(), String> {
    let text = crate::files::read_text(path)?;
    let rel = path.strip_prefix(root).unwrap_or(path);
    let mut features = false;
    for st in crate::boundary::statements(&text) {
        if st.text.starts_with('[') {
            features = st.text == "[features]";
        } else if let Some((key, _)) = crate::boundary::split_assignment(&st.text) {
            if features {
                named(rel, st.line, key.trim(), words, out);
            }
        }
    }
    Ok(())
}

/// How a source kind writes comments.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Style {
    /// Rust: `//`, nested `/* */`.
    Slash,
    /// The C family: `//` and `/* */`.
    C,
    /// `#`, and for Python `"""` and `'''` docstrings.
    Hash,
}

fn style_of(ext: &str) -> Style {
    match ext {
        "sh" | "py" => Style::Hash,
        "rs" => Style::Slash,
        _ => Style::C,
    }
}

fn scan_file(
    root: &Path,
    path: &Path,
    ext: &str,
    words: &[&str],
    out: &mut Vec<Finding>,
) -> Result<(), String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let text = String::from_utf8_lossy(&bytes);
    let rel = path.strip_prefix(root).unwrap_or(path).to_path_buf();
    let style = style_of(ext);
    let python = ext == "py";
    if !has_provenance_header(&text, style, python) {
        out.push(Finding::MissingProvenance { file: rel.clone() });
    }
    if rel == Path::new(WORD_LIST_FILE) {
        return Ok(());
    }
    // A file or a folder name is a module name.
    named(&rel, 0, &rel.to_string_lossy(), words, out);
    for (idx, code) in code_lines(&text, style, python).iter().enumerate() {
        let lower = code.to_ascii_lowercase();
        for w in words {
            let w = w.to_ascii_lowercase();
            if let Some(at) = lower.find(&w) {
                out.push(Finding::ForbiddenWord {
                    file: rel.clone(),
                    line: idx + 1,
                    word: w.clone(),
                    ident: token_around(code, at, w.len()),
                });
            }
        }
    }
    Ok(())
}

/// The identifier-like run of characters around `code[at..at + len]`.
fn token_around(code: &str, at: usize, len: usize) -> String {
    let is_id = |c: char| c.is_alphanumeric() || c == '_' || c == '-';
    let start = code[..at]
        .char_indices()
        .rev()
        .take_while(|(_, c)| is_id(*c))
        .last()
        .map_or(at, |(i, _)| i);
    let end = code[at + len..]
        .char_indices()
        .find(|(_, c)| !is_id(*c))
        .map_or(code.len(), |(i, _)| at + len + i);
    code[start..end].to_string()
}

/// A Provenance line is a comment line that contains the exact word
/// `Provenance`, taken from the file's head comment. The head comment is the
/// run of comment lines (and for C-like kinds a leading block comment, for
/// Python a leading docstring) at the top; blank lines and a `#!` line do not
/// end it. It ends at the first line of code.
fn has_provenance_header(text: &str, style: Style, python: bool) -> bool {
    let mut in_block: Option<&str> = None;
    for raw in text.lines() {
        let line = raw.trim_start();
        if let Some(close) = in_block {
            if line.contains("Provenance") {
                return true;
            }
            if line.contains(close) {
                in_block = None;
            }
            continue;
        }
        if line.is_empty() {
            continue;
        }
        match style {
            Style::Slash | Style::C => {
                if line.starts_with("//") {
                    if line.contains("Provenance") {
                        return true;
                    }
                    continue;
                }
                if let Some(rest) = line.strip_prefix("/*") {
                    if line.contains("Provenance") {
                        return true;
                    }
                    if !rest.contains("*/") {
                        in_block = Some("*/");
                    }
                    continue;
                }
            }
            Style::Hash => {
                if line.starts_with('#') {
                    if line.contains("Provenance") {
                        return true;
                    }
                    continue;
                }
                if python {
                    if let Some(q) = DOCSTRING_QUOTES.iter().find(|q| line.starts_with(**q)) {
                        if line.contains("Provenance") {
                            return true;
                        }
                        if !line[3..].contains(q) {
                            in_block = Some(q);
                        }
                        continue;
                    }
                }
            }
        }
        break;
    }
    false
}

const DOCSTRING_QUOTES: [&str; 2] = ["\"\"\"", "'''"];

/// The lines of `text` with comments (and Python docstrings) blanked out, so
/// a word is looked for only where code names something. Line numbers are
/// kept: the result has one entry per line.
fn code_lines(text: &str, style: Style, python: bool) -> Vec<String> {
    if style != Style::Hash {
        let code = crate::files::blank(text, style == Style::Slash, false);
        return code.lines().map(str::to_string).collect();
    }
    let mut out: Vec<String> = Vec::new();
    let mut in_block: Option<&str> = None;
    for raw in text.lines() {
        let chars: Vec<char> = raw.chars().collect();
        let mut code = String::new();
        let mut i = 0usize;
        let mut quote: Option<char> = None;
        while i < chars.len() {
            let c = chars[i];
            if let Some(close) = in_block {
                let cl: Vec<char> = close.chars().collect();
                if chars[i..].starts_with(&cl) {
                    i += cl.len();
                    in_block = None;
                } else {
                    i += 1;
                }
                continue;
            }
            if let Some(q) = quote {
                code.push(c);
                if c == '\\' {
                    if let Some(n) = chars.get(i + 1) {
                        code.push(*n);
                        i += 2;
                        continue;
                    }
                }
                if c == q {
                    quote = None;
                }
                i += 1;
                continue;
            }
            // In a shell `#` opens a comment only where a word could start:
            // `$#` and `${y#z}` are code.
            let starts = i == 0 || chars[i - 1].is_whitespace() || ";|&()".contains(chars[i - 1]);
            if c == '#' && (python || starts) {
                break;
            }
            if python && (c == '"' || c == '\'') {
                let triple = chars.get(i + 1) == Some(&c) && chars.get(i + 2) == Some(&c);
                if triple {
                    in_block = DOCSTRING_QUOTES.iter().find(|q| q.starts_with(c)).copied();
                    i += 3;
                    continue;
                }
            }
            if c == '"' || c == '\'' {
                quote = Some(c);
            }
            code.push(c);
            i += 1;
        }
        out.push(code);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_is_what_is_left_of_a_line_without_its_comments() {
        let sh = |t: &str| code_lines(t, Style::Hash, false).join("\n");
        let py = |t: &str| code_lines(t, Style::Hash, true).join("\n");
        for (src, want) in [
            ("a $# ${y#z} b#c # d", "a $# ${y#z} b#c "),
            ("a;#x\nb|#x\nc&#x\n(#x\n)#x\n#x", "a;\nb|\nc&\n(\n)\n"),
            ("a '#' \"#\" b", "a '#' \"#\" b"),
            ("\"a\\\" # b\" c # d", "\"a\\\" # b\" c "),
            ("'a' #b", "'a' "),
            ("\"\"\" #b", "\"\"\" #b"),
        ] {
            assert_eq!(sh(src), want, "{src:?}");
        }
        for (src, want) in [
            ("a#b", "a"),
            ("x \"\"\"d # e\"\"\" y # z", "x  y "),
            ("x = '''\nd\n'' '\n''' + 1", "x = \n\n\n + 1"),
            ("\"\"\"\"d\"\"\" z", " z"),
            ("\"d\" \"\" 'e' '' #f", "\"d\" \"\" 'e' '' "),
            ("\"a\"\"b\" c", "\"a\"\"b\" c"),
            ("é = '#é\\'#' #é", "é = '#é\\'#' "),
        ] {
            assert_eq!(py(src), want, "{src:?}");
        }
    }

    #[test]
    fn the_words_of_the_row_lose_their_marks() {
        let doc = |s04: &str| {
            format!(
                "### 0.4 x\n{s04}\n| G-SYN | tagged `aa`, bb. cc; or dd and ee in a shipped path |\n"
            )
        };
        let words = read_forbidden_words(&doc("unfaked")).unwrap();
        assert_eq!(words, ["aa", "bb", "cc", "dd", "ee"]);
        let words = read_forbidden_words(&doc("A Fake.")).unwrap();
        assert_eq!(words.len(), 6);
    }

    #[test]
    fn each_kind_of_file_is_read_as_its_own() {
        let dir = std::env::temp_dir().join(format!("om-freeze-prov-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        // (file, text, whether its head comment is missing)
        let files = [
            ("Dockerfile.x", "x", true),
            ("Makefile", "x", true),
            ("a.rs", "x", true),
            ("b.md", "x", false),
            ("notes", "x", false),
            ("run", "#!/bin/sh\n\"\"\"Provenance: a.\"\"\"\n", true),
            ("run2", "#!/bin/sh\n# Provenance: a.\n", false),
            (
                "tool",
                "#!/usr/bin/env python3\n\"\"\"Provenance: a.\"\"\"\n",
                false,
            ),
        ];
        for (name, text, _) in files {
            fs::write(dir.join(name), text).unwrap();
        }
        let found = check_prov_syn_with(&dir, &["."], &[]).unwrap();
        let got: Vec<String> = found
            .iter()
            .map(|f| match f {
                Finding::MissingProvenance { file } => file.display().to_string(),
                other => panic!("{other}"),
            })
            .collect();
        let want: Vec<String> = files
            .iter()
            .filter(|f| f.2)
            .map(|f| f.0.to_string())
            .collect();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(got, want);
    }

    #[test]
    fn findings_come_by_file_line_and_word() {
        let word = |file: &str, line, word: &str| Finding::ForbiddenWord {
            file: file.into(),
            line,
            word: word.into(),
            ident: String::new(),
        };
        let want = [
            Finding::MissingProvenance { file: "a".into() },
            word("a", 1, "a"),
            word("a", 1, "b"),
            word("a", 2, "a"),
            word("b", 1, "a"),
        ];
        let mut got: Vec<Finding> = want.iter().rev().cloned().collect();
        got.sort_by_key(key);
        assert_eq!(got, want);
    }

    #[test]
    fn read_forbidden_words_pulls_from_the_g_syn_row_and_section_0_4() {
        let doc = "\
### 0.4 What it means

1. No stubs, mocks or fake executors in any shipped path.

## 5. Gates

| G-SYN | No feature, module or test named or tagged synthetic, mock, stub or scaffold in a shipped path; reference oracles are registered by name | T-M1 |
";
        let words = read_forbidden_words(doc).expect("words");
        assert_eq!(words, vec!["synthetic", "mock", "stub", "scaffold", "fake"]);
    }

    #[test]
    fn read_forbidden_words_reports_no_row() {
        let err = read_forbidden_words("").unwrap_err();
        assert!(err.contains("G-SYN row"), "{err}");
    }

    #[test]
    fn a_word_is_found_inside_an_identifier() {
        let code = code_lines(
            "struct MockEngine;\nlet fake_clock = stub_();\n",
            Style::Slash,
            false,
        );
        assert!(code[0].to_ascii_lowercase().contains("mock"));
        assert_eq!(token_around(&code[0], 7, 4), "MockEngine");
        assert_eq!(token_around(&code[1], 4, 4), "fake_clock");
    }

    #[test]
    fn comments_and_docstrings_are_not_code() {
        let rs = code_lines(
            "let a = 1; // mock\n/* stub\n still */ let b = 2;\n",
            Style::Slash,
            false,
        );
        assert_eq!(rs[0].trim(), "let a = 1;");
        assert_eq!(rs[1].trim(), "");
        assert_eq!(rs[2].trim(), "let b = 2;");
        let py = code_lines(
            "x = 1  # mock\n\"\"\"doc stub\nmore\"\"\"\ny = 2\n",
            Style::Hash,
            true,
        );
        assert_eq!(py[0].trim(), "x = 1");
        assert_eq!(py[1].trim(), "");
        assert_eq!(py[3].trim(), "y = 2");
        // A comment marker inside a string is not a comment.
        let s = code_lines("let u = \"http://x\";\n", Style::Slash, false);
        assert!(s[0].contains("http://x"));
    }

    #[test]
    fn has_provenance_header_requires_the_word_in_a_head_comment() {
        let rs = |t: &str| has_provenance_header(t, Style::Slash, false);
        assert!(rs("//! Provenance: ours.\n\npub fn f() {}\n"));
        assert!(rs("//! hi\n//! Provenance: …\n"));
        assert!(!rs("//! no head cite\n\npub fn f() {}\n"));
        assert!(!rs("pub fn f() {}\n\n//! Provenance after code\n"));
        assert!(rs("/* header\n   Provenance: ours */\nint f();\n"));
        let sh = |t: &str| has_provenance_header(t, Style::Hash, false);
        assert!(sh("#!/bin/sh\n# Provenance: ours\ntrue\n"));
        assert!(!sh("#!/bin/sh\ntrue\n# Provenance: late\n"));
        let py = |t: &str| has_provenance_header(t, Style::Hash, true);
        assert!(py(
            "#!/usr/bin/env python3\n\"\"\"Doc.\n\nProvenance: ours.\n\"\"\"\nimport os\n"
        ));
        assert!(!py("import os\n# Provenance: late\n"));
    }
}
