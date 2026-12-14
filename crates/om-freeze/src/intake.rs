//! `check intake parity`: gates G-INTAKE and G-PARITY (packet H-4, ONE_MIND.md §8.4.5).
//!
//! G-INTAKE (§5.1 narrowed by the packet): every intake row of §4 names a
//! manifest that exists and whose hashes match the files.
//!
//! G-PARITY (§5.1): every parity claim names a receipt that exists.
//!
//! Provenance: §4.6 is the intake table; each row's I1 cell names a
//! `sandbox/<record>/MANIFEST.sha256`, and each closed I8 cell names a
//! parity receipt under `evidence/intake/<record>/parity/`. The manifest
//! format is the one `sha256sum --check` reads: optional `#` comment lines,
//! then one entry per line as `<64 hex>  <path>` with the path taken
//! relative to the manifest's own directory. This checker computes SHA-256
//! with the existing `sha2` crate (already used by the freezer) and does
//! not restat a file whose read fails for a reason other than "not found".

use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};

/// Names the three pieces of §4 the check reads.
pub const SECTION_START: &str = "## 4. ";
pub const SECTION_END: &str = "\n## ";
/// Parity artifacts live under this prefix.
pub const PARITY_PREFIX: &str = "evidence/intake/";
pub const PARITY_INFIX: &str = "/parity/";
/// Manifests live under this prefix.
pub const SANDBOX_PREFIX: &str = "sandbox/";
pub const MANIFEST_SUFFIX: &str = "/MANIFEST.sha256";

/// A reason the gate fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Finding {
    /// A `sandbox/<record>/MANIFEST.sha256` named in §4 does not exist on disk.
    MissingManifest { path: PathBuf },
    /// A manifest line could not be parsed.
    MalformedManifestLine { manifest: PathBuf, line: usize },
    /// A file listed in a manifest does not exist on disk.
    MissingManifestedFile {
        manifest: PathBuf,
        line: usize,
        file: PathBuf,
    },
    /// A file listed in a manifest does exist, but its SHA-256 differs from
    /// the one the manifest records.
    ManifestDigestMismatch {
        manifest: PathBuf,
        line: usize,
        file: PathBuf,
        expected: String,
        actual: String,
    },
    /// A parity artifact path named in §4 does not exist on disk.
    MissingParityArtifact { path: PathBuf },
    /// A `sandbox/<record>/MANIFEST.sha256` exists on disk but is not named
    /// in §4. The sandbox is orphaned.
    OrphanManifest { path: PathBuf },
}

impl std::fmt::Display for Finding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Finding::MissingManifest { path } => {
                write!(f, "{}: manifest named in §4 does not exist", path.display())
            }
            Finding::MalformedManifestLine { manifest, line } => {
                write!(
                    f,
                    "{}:{line}: manifest line is not `<sha256>  <path>`",
                    manifest.display()
                )
            }
            Finding::MissingManifestedFile {
                manifest,
                line,
                file,
            } => {
                write!(
                    f,
                    "{}:{line}: `{}` does not exist",
                    manifest.display(),
                    file.display()
                )
            }
            Finding::ManifestDigestMismatch {
                manifest,
                line,
                file,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "{}:{line}: `{}` SHA-256 is {actual}, manifest says {expected}",
                    manifest.display(),
                    file.display()
                )
            }
            Finding::MissingParityArtifact { path } => {
                write!(
                    f,
                    "{}: parity artifact named in §4 does not exist",
                    path.display()
                )
            }
            Finding::OrphanManifest { path } => {
                write!(f, "{}: manifest on disk not named in §4", path.display())
            }
        }
    }
}

/// Run the scan on the workspace root; reads `ONE_MIND.md` for §4 references.
pub fn check_intake_parity(root: &Path) -> Result<Vec<Finding>, String> {
    let doc_path = root.join("ONE_MIND.md");
    let doc = fs::read_to_string(&doc_path).map_err(|e| format!("{}: {e}", doc_path.display()))?;
    check_intake_parity_with_doc(root, &doc)
}

/// Run the scan with an explicit §4 document body. Exposed for tests.
pub fn check_intake_parity_with_doc(root: &Path, doc: &str) -> Result<Vec<Finding>, String> {
    let section_4 = extract_section_4(doc)?;
    let named_manifests = find_manifest_references(&section_4);
    let named_parity = find_parity_references(&section_4);

    let mut findings: Vec<Finding> = Vec::new();

    // G-INTAKE: every named manifest must exist, and its entries must match.
    for rel in &named_manifests {
        let abs = root.join(rel);
        if !abs.exists() {
            findings.push(Finding::MissingManifest {
                path: PathBuf::from(rel),
            });
            continue;
        }
        verify_manifest(root, rel, &abs, &mut findings)?;
    }

    // Orphan check: every `sandbox/*/MANIFEST.sha256` on disk must be named
    // in §4.
    let on_disk = list_disk_manifests(root)?;
    for rel in &on_disk {
        if !named_manifests.iter().any(|n| n == rel) {
            findings.push(Finding::OrphanManifest {
                path: PathBuf::from(rel),
            });
        }
    }

    // G-PARITY: every named parity artifact must exist.
    for rel in &named_parity {
        let abs = root.join(rel);
        if !abs.exists() {
            findings.push(Finding::MissingParityArtifact {
                path: PathBuf::from(rel),
            });
        }
    }

    findings.sort_by_key(key);
    Ok(findings)
}

fn key(f: &Finding) -> (PathBuf, usize) {
    match f {
        Finding::MissingManifest { path } => (path.clone(), 0),
        Finding::MalformedManifestLine { manifest, line } => (manifest.clone(), *line),
        Finding::MissingManifestedFile { manifest, line, .. } => (manifest.clone(), *line),
        Finding::ManifestDigestMismatch { manifest, line, .. } => (manifest.clone(), *line),
        Finding::MissingParityArtifact { path } => (path.clone(), 0),
        Finding::OrphanManifest { path } => (path.clone(), 0),
    }
}

/// Isolate the bytes of ONE_MIND.md between the `## 4.` header and the next
/// `## N.` section header.
pub fn extract_section_4(doc: &str) -> Result<String, String> {
    let start_idx = doc.find(SECTION_START).ok_or("§4 header not found")?;
    let tail = &doc[start_idx..];
    // Skip past the header's first line, then find the next `## ` at line start.
    let after_hdr = match tail.find('\n') {
        Some(i) => &tail[i..],
        None => tail,
    };
    let end_in_tail = after_hdr
        .find(SECTION_END)
        .ok_or("§4 end not found (no next `## N.` header)")?;
    Ok(tail[..(after_hdr.as_ptr() as usize - tail.as_ptr() as usize) + end_in_tail].to_string())
}

/// Every occurrence of `sandbox/<name>/MANIFEST.sha256` in `text`.
pub fn find_manifest_references(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for raw in extract_path_tokens(text, SANDBOX_PREFIX) {
        if raw.ends_with(MANIFEST_SUFFIX) && !out.contains(&raw) {
            out.push(raw);
        }
    }
    out
}

/// Every occurrence of `evidence/intake/<name>/parity/<file>` in `text`.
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
        let trimmed = word.trim_matches(|c: char| {
            c == '.' || c == ',' || c == ';' || c == ':' || c == ')' || c == '(' || c == '`'
        });
        if trimmed.starts_with(prefix) {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn list_disk_manifests(root: &Path) -> Result<Vec<String>, String> {
    let sandbox = root.join("sandbox");
    let mut out: Vec<String> = Vec::new();
    if !sandbox.exists() {
        return Ok(out);
    }
    let entries =
        fs::read_dir(&sandbox).map_err(|e| format!("read_dir {}: {e}", sandbox.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("{}: {e}", sandbox.display()))?;
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        let manifest = entry.path().join("MANIFEST.sha256");
        if manifest.exists() {
            out.push(format!("sandbox/{name}/MANIFEST.sha256"));
        }
    }
    out.sort();
    Ok(out)
}

/// Read `manifest` (at absolute path `abs`, relative to root as `rel`) and
/// verify every entry.
fn verify_manifest(
    root: &Path,
    rel: &str,
    abs: &Path,
    out: &mut Vec<Finding>,
) -> Result<(), String> {
    let manifest_dir = match Path::new(rel).parent() {
        Some(p) => p.to_path_buf(),
        None => PathBuf::new(),
    };
    let text = fs::read_to_string(abs).map_err(|e| format!("{}: {e}", abs.display()))?;
    for (idx, raw) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw.trim_start();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        // Expect `<64 hex>  <path>` (two spaces between). `sha256sum`
        // tolerates one or two; be strict on two but accept one.
        let Some((hash_part, path_part)) = split_hash_and_path(line) else {
            out.push(Finding::MalformedManifestLine {
                manifest: PathBuf::from(rel),
                line: line_no,
            });
            continue;
        };
        if hash_part.len() != 64 || !hash_part.chars().all(|c| c.is_ascii_hexdigit()) {
            out.push(Finding::MalformedManifestLine {
                manifest: PathBuf::from(rel),
                line: line_no,
            });
            continue;
        }
        let file_rel = manifest_dir.join(path_part);
        let file_abs = root.join(&file_rel);
        let bytes = match fs::read(&file_abs) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                out.push(Finding::MissingManifestedFile {
                    manifest: PathBuf::from(rel),
                    line: line_no,
                    file: file_rel.clone(),
                });
                continue;
            }
            Err(e) => return Err(format!("{}: {e}", file_abs.display())),
        };
        let actual = hex_lower(&Sha256::digest(&bytes));
        let expected = hash_part.to_lowercase();
        if actual != expected {
            out.push(Finding::ManifestDigestMismatch {
                manifest: PathBuf::from(rel),
                line: line_no,
                file: file_rel,
                expected,
                actual,
            });
        }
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
    if path.is_empty() {
        return None;
    }
    Some((hash, path))
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_manifest_references_pulls_from_backticked_text() {
        let text =
            "cell: `sandbox/torus-attn/MANIFEST.sha256`, next cell: `sandbox/engine-core/MANIFEST.sha256`.";
        let refs = find_manifest_references(text);
        assert_eq!(refs.len(), 2);
        assert!(refs.contains(&"sandbox/torus-attn/MANIFEST.sha256".to_string()));
        assert!(refs.contains(&"sandbox/engine-core/MANIFEST.sha256".to_string()));
    }

    #[test]
    fn find_manifest_references_de_duplicates() {
        let text = "a `sandbox/x/MANIFEST.sha256` also `sandbox/x/MANIFEST.sha256`";
        let refs = find_manifest_references(text);
        assert_eq!(refs, vec!["sandbox/x/MANIFEST.sha256"]);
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
