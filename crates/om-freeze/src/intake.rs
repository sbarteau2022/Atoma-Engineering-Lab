//! `check intake parity`: gates G-INTAKE and G-PARITY (packets H-4 and K-4,
//! ONE_MIND.md §8.4.5, §8.4.6).
//!
//! The check walks every intake row of §4.6, one record per row, and fails
//! naming the record:
//!
//! - G-INTAKE: the row names a `sandbox/<name>/` directory; the directory
//!   exists; it holds a `MANIFEST.sha256`; every entry of the manifest names
//!   a file that exists with that SHA-256. A `MANIFEST.sha256` on disk that
//!   no row names is an orphan.
//!   A copy the owner had removed (§4.0) is checked in the history instead:
//!   its row names `evidence/intake/<name>/MANIFEST.sha256` and, after
//!   [`HELD_AT`], the full id of the lab commit that last held the copy. That
//!   commit is in the history of `HEAD`, the manifest is byte for byte the one
//!   it holds in `sandbox/<name>/`, and it holds every file of the manifest
//!   with that SHA-256. `git checkout <commit> -- sandbox/<name>` brings the
//!   copy back.
//! - G-PARITY: a row that claims parity (it names a receipt under
//!   `evidence/intake/<name>/parity/` or a parity script such as
//!   `run_parity.sh`) names a receipt that exists and a harness that exists:
//!   a path under `sandbox/<name>/harness` or `sandbox/<name>/parity`, or the
//!   parity script, found in the tree.
//!
//! Rows are read by content, not by column: some rows of §4.6 do not line up
//! with the header, so a stage is never taken from its column number.
//!
//! Provenance: written in this repository (packets H-4 and K-4). §4.6 is the
//! intake table and §3.3 names `sandbox/<record>/harness/` and `parity/` as
//! the harness homes. The manifest
//! format is the one `sha256sum --check` reads: optional `#` comment lines,
//! then one entry per line as `<64 hex>  <path>` with the path taken
//! relative to the manifest's own directory. This checker computes SHA-256
//! with the existing `sha2` crate (already used by the freezer). A listed file
//! that cannot be read for a reason other than "not found" is an error of the
//! run, not a finding.

use crate::freeze::git;
use crate::hex_lower;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Component, Path, PathBuf};

/// Parity artifacts live under this prefix.
pub const PARITY_PREFIX: &str = "evidence/intake/";
pub const PARITY_INFIX: &str = "/parity/";
/// Manifests live under this prefix.
pub const SANDBOX_PREFIX: &str = "sandbox/";
pub const MANIFEST_SUFFIX: &str = "/MANIFEST.sha256";
/// What stands in a row before the backticked lab commit that last held a
/// removed copy.
pub const HELD_AT: &str = "last held at lab commit `";

/// A reason the gate fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Finding {
    /// A row of §4.6 names no `sandbox/<name>/` directory at all.
    NoSandboxNamed { record: String },
    /// A row names a sandbox directory that is not on disk.
    MissingSandboxDir { record: String, dir: String },
    /// A row's sandbox directory has no `MANIFEST.sha256`.
    MissingManifest { record: String, path: PathBuf },
    /// A manifest line could not be parsed.
    MalformedManifestLine {
        record: String,
        manifest: PathBuf,
        line: usize,
    },
    /// A file listed in a manifest does not exist on disk.
    MissingManifestedFile {
        record: String,
        manifest: PathBuf,
        line: usize,
        file: PathBuf,
    },
    /// A file listed in a manifest does exist, but its SHA-256 differs from
    /// the one the manifest records.
    ManifestDigestMismatch {
        record: String,
        manifest: PathBuf,
        line: usize,
        file: PathBuf,
        expected: String,
        actual: String,
    },
    /// The manifest of a removed copy is not proven by the lab's history.
    RemovedCopy {
        record: String,
        manifest: String,
        problem: String,
    },
    /// A manifest lists no file.
    EmptyManifest { record: String, manifest: PathBuf },
    /// A manifest line names a path that leaves its copy.
    OutsideCopy {
        record: String,
        manifest: PathBuf,
        line: usize,
        file: PathBuf,
    },
    /// A file of a copy that no line of its manifest lists, outside the
    /// folders for files of our own.
    UnlistedFile { record: String, file: PathBuf },
    /// A parity receipt named by a row does not exist on disk.
    MissingParityArtifact { record: String, path: PathBuf },
    /// A row claims parity and names no harness.
    ParityWithoutHarness { record: String, artifact: String },
    /// A row names a harness that does not exist.
    MissingHarness { record: String, path: String },
    /// A folder of `sandbox/`, or a manifest of a removed copy, that no row
    /// of §4.6 names.
    OrphanManifest { path: PathBuf },
}

impl std::fmt::Display for Finding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Finding::NoSandboxNamed { record } => write!(
                f,
                "row {record}: names no sandbox/<record>/ directory, so there is no copy and no MANIFEST.sha256 to verify (G-INTAKE, §4.6)"
            ),
            Finding::MissingSandboxDir { record, dir } => write!(
                f,
                "row {record}: names `{dir}` and the directory does not exist (G-INTAKE, §4.6)"
            ),
            Finding::MissingManifest { record, path } => write!(
                f,
                "row {record}: `{}` does not exist (G-INTAKE, §4.6)",
                path.display()
            ),
            Finding::MalformedManifestLine {
                record,
                manifest,
                line,
            } => write!(
                f,
                "row {record}: {}:{line}: manifest line is not `<sha256>  <path>` (G-INTAKE)",
                manifest.display()
            ),
            Finding::MissingManifestedFile {
                record,
                manifest,
                line,
                file,
            } => write!(
                f,
                "row {record}: {}:{line}: `{}` does not exist (G-INTAKE)",
                manifest.display(),
                file.display()
            ),
            Finding::ManifestDigestMismatch {
                record,
                manifest,
                line,
                file,
                expected,
                actual,
            } => write!(
                f,
                "row {record}: {}:{line}: `{}` SHA-256 is {actual}, manifest says {expected} (G-INTAKE)",
                manifest.display(),
                file.display()
            ),
            Finding::RemovedCopy {
                record,
                manifest,
                problem,
            } => write!(
                f,
                "row {record}: removed copy `{manifest}`: {problem} (G-INTAKE, §4.0)"
            ),
            Finding::EmptyManifest { record, manifest } => write!(
                f,
                "row {record}: {}: lists no file, so it holds the copy to nothing (G-INTAKE)",
                manifest.display()
            ),
            Finding::OutsideCopy {
                record,
                manifest,
                line,
                file,
            } => write!(
                f,
                "row {record}: {}:{line}: `{}` leaves the copy (G-INTAKE)",
                manifest.display(),
                file.display()
            ),
            Finding::UnlistedFile { record, file } => write!(
                f,
                "row {record}: `{}` is in the copy and no line of its manifest lists it; files of our own go under harness/ or parity/ (G-INTAKE, §3.3)",
                file.display()
            ),
            Finding::MissingParityArtifact { record, path } => write!(
                f,
                "row {record}: parity artifact `{}` named in §4.6 does not exist (G-PARITY)",
                path.display()
            ),
            Finding::ParityWithoutHarness { record, artifact } => write!(
                f,
                "row {record}: claims parity (names `{artifact}`) and names no harness: a path under sandbox/<record>/harness or sandbox/<record>/parity, or the parity script (G-PARITY, §3.3)"
            ),
            Finding::MissingHarness { record, path } => write!(
                f,
                "row {record}: names harness `{path}` and it does not exist (G-PARITY)"
            ),
            Finding::OrphanManifest { path } => write!(
                f,
                "{}: manifest on disk and no row of §4.6 names it (G-INTAKE)",
                path.display()
            ),
        }
    }
}

/// One intake row of §4.6: the record id (first cell) and the whole line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub record: String,
    pub text: String,
}

/// Run the scan on the workspace root; reads `ONE_MIND.md` for §4.6.
pub fn check_intake_parity(root: &Path) -> Result<Vec<Finding>, String> {
    let doc_path = root.join("ONE_MIND.md");
    let doc = crate::files::read_text(&doc_path)?;
    check_intake_parity_with_doc(root, &doc)
}

/// The rows of the table under `### 4.6 ` inside §4.
pub fn read_rows(doc: &str) -> Result<Vec<Row>, String> {
    let section_4 = extract_section_4(doc)?;
    let records = crate::files::section(&section_4, "### 4.6")?
        .ok_or("§4.6 (`### 4.6 `) not found inside §4")?;
    let mut rows = Vec::new();
    for (n, cells) in crate::files::table(&records, "§4.6")? {
        let first = cells.first().copied().unwrap_or_default();
        if first == "Record" {
            continue;
        }
        let line = records.iter().find(|r| r.0 == n).map_or("", |r| r.1);
        rows.push(Row {
            record: first.trim_matches('`').to_string(),
            text: line.to_string(),
        });
    }
    if rows.is_empty() {
        return Err("§4.6 has no intake row".into());
    }
    Ok(rows)
}

/// The first path component after `sandbox/` of every token in `text`.
fn sandbox_dirs(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for tok in extract_path_tokens(text, SANDBOX_PREFIX) {
        let name = tok[SANDBOX_PREFIX.len()..].split('/').next().unwrap_or("");
        if name.is_empty() || name.contains(['<', '>', '*']) {
            continue;
        }
        let dir = format!("sandbox/{name}");
        if !out.contains(&dir) {
            out.push(dir);
        }
    }
    out
}

/// Each `evidence/intake/<name>/MANIFEST.sha256` a row names, as
/// `(manifest, name)`: the manifest of a copy that was removed.
fn removed_copies(text: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for tok in extract_path_tokens(text, PARITY_PREFIX) {
        let name = tok[PARITY_PREFIX.len()..].strip_suffix(MANIFEST_SUFFIX);
        let Some(name) = name.filter(|n| !n.is_empty() && !n.contains('/')) else {
            continue;
        };
        let name = name.to_string();
        if !out.iter().any(|(t, _)| *t == tok) {
            out.push((tok, name));
        }
    }
    out
}

/// The full commit id a row gives after [`HELD_AT`].
fn held_at(text: &str) -> Option<&str> {
    let (_, tail) = text.split_once(HELD_AT)?;
    let (id, _) = tail.split_once('`')?;
    let full =
        matches!(id.len(), 40 | 64) && id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    full.then_some(id)
}

/// Checks a removed copy against the lab's history: see the module text.
fn verify_removed(
    root: &Path,
    row: &Row,
    manifest: &str,
    name: &str,
    out: &mut Vec<Finding>,
) -> Result<(), String> {
    let mut problem = |problem: String| {
        out.push(Finding::RemovedCopy {
            record: row.record.clone(),
            manifest: manifest.to_string(),
            problem,
        });
    };
    let dir = format!("{SANDBOX_PREFIX}{name}");
    if root.join(&dir).exists() {
        problem(format!("`{dir}` is still in the tree"));
        return Ok(());
    }
    let Some(commit) = held_at(&row.text) else {
        problem(format!(
            "the row gives no full commit id after \"{HELD_AT}\""
        ));
        return Ok(());
    };
    let abs = root.join(manifest);
    if !abs.is_file() {
        problem("the manifest does not exist".into());
        return Ok(());
    }
    if git(root, &["merge-base", "--is-ancestor", commit, "HEAD"]).is_err() {
        problem(format!("{commit} is not in the history of HEAD"));
        return Ok(());
    }
    let held = |file: &Path| {
        let at = format!("{commit}:{dir}/{}", file.display());
        git(root, &["cat-file", "blob", &at]).ok()
    };
    let bytes = fs::read(&abs).map_err(|e| format!("{}: {e}", abs.display()))?;
    if held(Path::new("MANIFEST.sha256")).as_deref() != Some(&bytes[..]) {
        problem(format!("it is not the manifest {commit} holds in `{dir}`"));
        return Ok(());
    }
    let text = String::from_utf8(bytes).map_err(|e| format!("{}: {e}", abs.display()))?;
    verify_manifest(
        &row.record,
        manifest,
        Path::new(&dir),
        &text,
        |file| Ok(held(file)),
        out,
    )
}

/// Harness tokens of a row: a path under `sandbox/<name>/harness` or
/// `sandbox/<name>/parity`, or a script whose file name holds `parity`.
fn harness_tokens(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for tok in row_tokens(text) {
        let mut parts = tok.split('/');
        let is_sandbox_harness = parts.next() == Some("sandbox")
            && parts.next().is_some()
            && matches!(parts.next(), Some("harness" | "parity"));
        if (is_sandbox_harness || is_parity_script(&tok)) && !out.contains(&tok) {
            out.push(tok);
        }
    }
    out
}

fn is_parity_script(token: &str) -> bool {
    let name = token.rsplit('/').next().unwrap_or("");
    name.contains("parity") && [".sh", ".py", ".rs"].iter().any(|e| name.ends_with(e))
}

/// Whitespace, backtick and punctuation separated tokens of a row.
fn row_tokens(text: &str) -> Vec<String> {
    text.split(|c: char| c.is_whitespace() || matches!(c, '`' | ',' | ';' | '(' | ')' | '|'))
        .map(|w| w.trim_matches(|c: char| matches!(c, '.' | ':' | '\'' | '"')))
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

/// A parity script named without its directory, found by file name under
/// the code directories of the tree.
fn find_script(root: &Path, name: &str) -> bool {
    let mut stack: Vec<PathBuf> = ["native", "scripts", "crates", "sandbox"]
        .iter()
        .map(|d| root.join(d))
        .filter(|d| d.is_dir())
        .collect();
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(ft) = entry.file_type() else { continue };
            if ft.is_dir() {
                let n = entry.file_name();
                if n != "target" && n != ".git" {
                    stack.push(path);
                }
            } else if entry.file_name().to_str() == Some(name) {
                return true;
            }
        }
    }
    false
}

/// Run the scan with an explicit document body. Exposed for tests.
pub fn check_intake_parity_with_doc(root: &Path, doc: &str) -> Result<Vec<Finding>, String> {
    let rows = read_rows(doc)?;
    let mut findings: Vec<Finding> = Vec::new();
    let mut named_manifests: Vec<String> = Vec::new();
    let mut verified: Vec<String> = Vec::new();

    for row in &rows {
        let record = row.record.clone();

        // G-INTAKE: the row's sandbox directory, its manifest, its hashes.
        let dirs = sandbox_dirs(&row.text);
        let removed = removed_copies(&row.text);
        for (manifest, name) in &removed {
            named_manifests.push(manifest.clone());
            // A copy still on disk is reported as that, not as unnamed too.
            named_manifests.push(format!("{SANDBOX_PREFIX}{name}{MANIFEST_SUFFIX}"));
            verify_removed(root, row, manifest, name, &mut findings)?;
        }
        if dirs.is_empty() && removed.is_empty() {
            findings.push(Finding::NoSandboxNamed {
                record: record.clone(),
            });
        }
        for dir in dirs {
            let manifest_rel = format!("{dir}{MANIFEST_SUFFIX}");
            if !named_manifests.contains(&manifest_rel) {
                named_manifests.push(manifest_rel.clone());
            }
            if !root.join(&dir).is_dir() {
                findings.push(Finding::MissingSandboxDir {
                    record: record.clone(),
                    dir,
                });
                continue;
            }
            let abs = root.join(&manifest_rel);
            if !abs.is_file() {
                findings.push(Finding::MissingManifest {
                    record: record.clone(),
                    path: PathBuf::from(manifest_rel),
                });
                continue;
            }
            if verified.contains(&manifest_rel) {
                continue;
            }
            verified.push(manifest_rel.clone());
            let text = crate::files::read_text(&abs)?;
            let copy = root.join(&dir);
            unlisted(&record, root, &copy, &text, &mut findings)?;
            verify_manifest(
                &record,
                &manifest_rel,
                Path::new(&dir),
                &text,
                |file| read_if_there(&copy.join(file)),
                &mut findings,
            )?;
        }

        // G-PARITY: receipts, and a harness for a row that claims parity.
        let receipts = find_parity_references(&row.text);
        for rel in &receipts {
            if !root.join(rel).exists() {
                findings.push(Finding::MissingParityArtifact {
                    record: record.clone(),
                    path: PathBuf::from(rel),
                });
            }
        }
        let harness = harness_tokens(&row.text);
        let claim = receipts
            .first()
            .cloned()
            .or_else(|| harness.iter().find(|h| is_parity_script(h)).cloned());
        if let Some(artifact) = claim {
            for h in &harness {
                let exists = if h.contains('/') {
                    root.join(h).exists()
                } else {
                    find_script(root, h)
                };
                if !exists {
                    findings.push(Finding::MissingHarness {
                        record: record.clone(),
                        path: h.clone(),
                    });
                }
            }
            if harness.is_empty() {
                findings.push(Finding::ParityWithoutHarness { record, artifact });
            }
        }
    }

    // A manifest on disk that no row names.
    for rel in list_disk_manifests(root)? {
        if !named_manifests.contains(&rel) {
            findings.push(Finding::OrphanManifest {
                path: PathBuf::from(rel),
            });
        }
    }

    findings.sort_by_key(key);
    Ok(findings)
}

fn key(f: &Finding) -> (u8, String, PathBuf, usize) {
    match f {
        Finding::NoSandboxNamed { record } => (0, record.clone(), PathBuf::new(), 0),
        Finding::MissingSandboxDir { record, dir } => (1, record.clone(), PathBuf::from(dir), 0),
        Finding::MissingManifest { record, path } => (2, record.clone(), path.clone(), 0),
        Finding::MalformedManifestLine {
            record,
            manifest,
            line,
        } => (3, record.clone(), manifest.clone(), *line),
        Finding::MissingManifestedFile {
            record,
            manifest,
            line,
            ..
        } => (4, record.clone(), manifest.clone(), *line),
        Finding::ManifestDigestMismatch {
            record,
            manifest,
            line,
            ..
        } => (5, record.clone(), manifest.clone(), *line),
        Finding::EmptyManifest { record, manifest } => (3, record.clone(), manifest.clone(), 0),
        Finding::OutsideCopy {
            record,
            manifest,
            line,
            ..
        } => (3, record.clone(), manifest.clone(), *line),
        Finding::UnlistedFile { record, file } => (5, record.clone(), file.clone(), 0),
        Finding::MissingParityArtifact { record, path } => (6, record.clone(), path.clone(), 0),
        Finding::ParityWithoutHarness { record, artifact } => {
            (7, record.clone(), PathBuf::from(artifact), 0)
        }
        Finding::MissingHarness { record, path } => (8, record.clone(), PathBuf::from(path), 0),
        Finding::RemovedCopy {
            record, manifest, ..
        } => (5, record.clone(), PathBuf::from(manifest), 0),
        Finding::OrphanManifest { path } => (9, String::new(), path.clone(), 0),
    }
}

/// The text of §4 of ONE_MIND.md.
pub fn extract_section_4(doc: &str) -> Result<String, String> {
    let lines = crate::files::section(doc, "## 4")?.ok_or("§4 header not found")?;
    Ok(crate::files::text_of(&lines))
}

/// Each distinct token of `text` that starts with `evidence/intake/` and holds
/// `/parity/`.
pub fn find_parity_references(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for raw in extract_path_tokens(text, PARITY_PREFIX) {
        if raw.contains(PARITY_INFIX) && !out.contains(&raw) {
            out.push(raw);
        }
    }
    out
}

/// Break `text` into whitespace- and backtick-delimited tokens starting with
/// `prefix`. Trailing punctuation that is not valid in a path is stripped.
fn extract_path_tokens(text: &str, prefix: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for word in text.split(|c: char| {
        c.is_whitespace() || c == '`' || c == ',' || c == ';' || c == '(' || c == ')'
    }) {
        let trimmed = word.trim_matches(['.', ':']);
        if trimmed.starts_with(prefix) {
            out.push(trimmed.to_string());
        }
    }
    out
}

/// Folders of `sandbox/` that no row of §4.6 names because they are no
/// copies: this repository's own audit scripts and tokenizer parity programs,
/// which §8.9 keeps.
const OWN_RECORDS: &[&str] = &["crate-audit", "tokenizer"];

/// The manifests in the tree, of the copies and of the removed ones, and the
/// one each folder of `sandbox/` should have.
fn list_disk_manifests(root: &Path) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    for prefix in [SANDBOX_PREFIX, PARITY_PREFIX] {
        let home = root.join(prefix);
        if !home.exists() {
            continue;
        }
        let entries =
            fs::read_dir(&home).map_err(|e| format!("read_dir {}: {e}", home.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("{}: {e}", home.display()))?;
            let name_os = entry.file_name();
            let Some(name) = name_os.to_str() else {
                continue;
            };
            // Every folder of `sandbox/` needs a row, with a manifest or
            // without one, but those that hold files of our own.
            let copy =
                prefix == SANDBOX_PREFIX && entry.path().is_dir() && !OWN_RECORDS.contains(&name);
            if copy || entry.path().join("MANIFEST.sha256").exists() {
                out.push(format!("{prefix}{name}{MANIFEST_SUFFIX}"));
            }
        }
    }
    out.sort();
    Ok(out)
}

/// The entries of a manifest: line number, then hash and path, or `None` for a
/// line that is not one.
fn entries(text: &str) -> impl Iterator<Item = (usize, Option<(&str, &str)>)> {
    let lines = text
        .lines()
        .enumerate()
        .map(|(i, l)| (i + 1, l.trim_start()));
    lines
        .filter(|(_, l)| !l.is_empty() && !l.starts_with('#'))
        .map(|(n, l)| {
            let entry = split_hash_and_path(l);
            let hex = |h: &str| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit());
            (n, entry.filter(|(h, _)| hex(h)))
        })
}

/// The files of a copy on disk that its manifest does not list. Files of our
/// own stand under `harness/` and `parity/` (§3.3) and are not held to it.
fn unlisted(
    record: &str,
    root: &Path,
    copy: &Path,
    text: &str,
    out: &mut Vec<Finding>,
) -> Result<(), String> {
    let listed: Vec<&Path> = entries(text)
        .filter_map(|(_, e)| e)
        .map(|(_, p)| Path::new(p.strip_prefix("./").unwrap_or(p)))
        .collect();
    crate::files::walk_files(copy, |path| {
        let rel = path.strip_prefix(copy).unwrap_or(path);
        let ours = rel.starts_with("harness") || rel.starts_with("parity");
        if !ours && rel != Path::new("MANIFEST.sha256") && !listed.contains(&rel) {
            out.push(Finding::UnlistedFile {
                record: record.to_string(),
                file: path.strip_prefix(root).unwrap_or(path).to_path_buf(),
            });
        }
        Ok(())
    })
}

/// The bytes of a file, or `None` when there is no such file.
fn read_if_there(path: &Path) -> Result<Option<Vec<u8>>, String> {
    match fs::read(path) {
        Ok(b) => Ok(Some(b)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// Verify every entry of the manifest `rel`, whose text is `text`. `read`
/// gives the bytes of a listed file; `copy_dir` is where the copy stands or
/// stood, for the findings.
fn verify_manifest(
    record: &str,
    rel: &str,
    copy_dir: &Path,
    text: &str,
    read: impl Fn(&Path) -> Result<Option<Vec<u8>>, String>,
    out: &mut Vec<Finding>,
) -> Result<(), String> {
    let mut listed = false;
    for (line_no, entry) in entries(text) {
        listed = true;
        let Some((hash_part, path_part)) = entry else {
            out.push(Finding::MalformedManifestLine {
                record: record.to_string(),
                manifest: PathBuf::from(rel),
                line: line_no,
            });
            continue;
        };
        let inside = |c| matches!(c, Component::Normal(_) | Component::CurDir);
        if !Path::new(path_part).components().all(inside) {
            out.push(Finding::OutsideCopy {
                record: record.to_string(),
                manifest: PathBuf::from(rel),
                line: line_no,
                file: PathBuf::from(path_part),
            });
            continue;
        }
        let file_rel = copy_dir.join(path_part);
        let Some(bytes) = read(Path::new(path_part))? else {
            out.push(Finding::MissingManifestedFile {
                record: record.to_string(),
                manifest: PathBuf::from(rel),
                line: line_no,
                file: file_rel,
            });
            continue;
        };
        let actual = hex_lower(&Sha256::digest(&bytes));
        let expected = hash_part.to_lowercase();
        if actual != expected {
            out.push(Finding::ManifestDigestMismatch {
                record: record.to_string(),
                manifest: PathBuf::from(rel),
                line: line_no,
                file: file_rel,
                expected,
                actual,
            });
        }
    }
    if !listed {
        out.push(Finding::EmptyManifest {
            record: record.to_string(),
            manifest: PathBuf::from(rel),
        });
    }
    Ok(())
}

fn split_hash_and_path(line: &str) -> Option<(&str, &str)> {
    // Split on the first run of whitespace.
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i == 0 || i == bytes.len() {
        return None;
    }
    let (hash, rest) = line.split_at(i);
    let path = rest.trim_start();
    // `sha256sum -b` marks the path of a file read as binary.
    let path = path.strip_prefix('*').unwrap_or(path);
    if path.is_empty() {
        return None;
    }
    Some((hash, path))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_manifest_line_is_a_digest_and_a_path() {
        assert_eq!(split_hash_and_path("ab  c d"), Some(("ab", "c d")));
        assert_eq!(split_hash_and_path("ab *c"), Some(("ab", "c")));
        for bad in ["", "ab", "ab ", "ab  *", " ab"] {
            assert_eq!(split_hash_and_path(bad), None, "{bad:?}");
        }
        let h = "a".repeat(64);
        let text = format!("# c\n\n{h}  p\nx  p\n{h}x  p\n  {h}  q\n");
        let got: Vec<_> = entries(&text).map(|(n, e)| (n, e.map(|e| e.1))).collect();
        assert_eq!(got, [(3, Some("p")), (4, None), (5, None), (6, Some("q"))]);
    }

    #[test]
    fn paths_are_cut_from_prose_and_name_their_copy() {
        for text in [
            "a sandbox/x/y.",
            "`sandbox/x`",
            "a,sandbox/x;b",
            "(sandbox/x)",
            "sandbox/x: y",
            "1\tsandbox/x\n",
        ] {
            assert_eq!(sandbox_dirs(text), ["sandbox/x"], "{text:?}");
        }
        let text = "sandbox/ sandbox/<n> sandbox/* sandbox/a> sandbox/a/b sandbox/a";
        assert_eq!(sandbox_dirs(text), ["sandbox/a"]);
        let m = |n: &str| format!("evidence/intake/{n}/MANIFEST.sha256");
        let text = format!(
            "{} {} {} {} evidence/intake/b/parity/x",
            m("a"),
            m("a"),
            m(""),
            m("a/b")
        );
        assert_eq!(removed_copies(&text), [(m("a"), "a".to_string())]);
    }

    #[test]
    fn a_manifest_that_lists_nothing_or_cannot_be_read_is_told() {
        let empty = hex_lower(&Sha256::digest(b""));
        let run = |text: &str| {
            let mut out = Vec::new();
            let read = |_: &Path| Ok(Some(Vec::new()));
            verify_manifest("r", "m", Path::new("c"), text, read, &mut out).unwrap();
            out
        };
        assert!(run(&format!("{empty}  a\n{}  b", empty.to_uppercase())).is_empty());
        assert!(run(&format!("\n# note\n{empty}  a\n")).is_empty());
        for bad in ["abc", &"z".repeat(64)] {
            assert!(matches!(
                run(&format!("{bad}  a"))[..],
                [Finding::MalformedManifestLine { .. }]
            ));
        }
        assert!(matches!(
            run("# none\n")[..],
            [Finding::EmptyManifest { .. }]
        ));
        assert!(read_if_there(Path::new("/nonexistent/x"))
            .unwrap()
            .is_none());
        assert!(read_if_there(Path::new("/")).is_err());
    }

    #[test]
    fn a_script_is_looked_for_in_the_source_folders_only() {
        let dir = std::env::temp_dir().join(format!("om-freeze-script-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        for (folder, name) in [
            ("scripts/a", "a.sh"),
            ("scripts/target", "t.sh"),
            ("crates/.git", "g.sh"),
            ("docs", "d.sh"),
        ] {
            fs::create_dir_all(dir.join(folder)).unwrap();
            fs::write(dir.join(folder).join(name), "").unwrap();
        }
        let got: Vec<bool> = ["a.sh", "t.sh", "g.sh", "d.sh", "a"]
            .iter()
            .map(|n| find_script(&dir, n))
            .collect();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(got, [true, false, false, false, false]);
    }

    #[test]
    fn findings_come_by_kind_record_path_and_line() {
        let line = |record: &str, manifest: &str, line| Finding::MalformedManifestLine {
            record: record.into(),
            manifest: manifest.into(),
            line,
        };
        let want = [
            Finding::NoSandboxNamed { record: "z".into() },
            line("a", "a", 1),
            line("a", "a", 2),
            line("a", "b", 1),
            line("b", "a", 1),
            Finding::OrphanManifest { path: "a".into() },
        ];
        let mut got: Vec<Finding> = want.iter().rev().cloned().collect();
        got.sort_by_key(key);
        assert_eq!(got, want);
    }

    #[test]
    fn find_parity_references_pulls_the_parity_paths() {
        let text = "`evidence/intake/discover/parity/CRITERION.txt` and `evidence/intake/engine-core/parity/linux-x86_64/RECEIPT.txt`.";
        let refs = find_parity_references(text);
        assert!(refs
            .iter()
            .any(|r| r == "evidence/intake/discover/parity/CRITERION.txt"));
        assert!(refs
            .iter()
            .any(|r| r == "evidence/intake/engine-core/parity/linux-x86_64/RECEIPT.txt"));
    }

    #[test]
    fn split_hash_and_path_reads_the_sha_and_the_rest() {
        let (h, p) = split_hash_and_path(
            "f9a8bbc09e131bf53250e5b46db0fa27f59b6ec7853204aa7be90baca9d47af4  src/rt/abi.rs",
        )
        .unwrap();
        assert_eq!(h.len(), 64);
        assert_eq!(p, "src/rt/abi.rs");
    }

    #[test]
    fn extract_section_4_takes_header_to_header() {
        let doc = "hi\n\n## 4. Intake\nrow 1\nrow 2\n\n## 5. Gates\nnot this\n";
        let body = extract_section_4(doc).unwrap();
        assert!(body.contains("row 1"));
        assert!(body.contains("row 2"));
        assert!(!body.contains("not this"));
    }

    #[test]
    fn extract_section_4_reports_missing_header() {
        let err = extract_section_4("no §4 here").unwrap_err();
        assert!(err.contains("§4 header"), "{err}");
    }
}
