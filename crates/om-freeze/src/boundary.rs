//! `check boundary`: gate G-BND-1 (packet H-1, ONE_MIND.md §8.4.5).
//!
//! The rule is stated in §3.2: "No Python interpreter, no `serde_json`, no
//! stringly typed ids or ops" inside the model boundary. §5.1 pins it as a
//! gate. §3.3 names the repository layout and the Reads for this packet.
//!
//! Provenance: the authoritative list of what sits inside the boundary is
//! §3.2. §3.3 lists more crates than §3.2 because the JSON edges
//! (`om-server`, `om-discover`) and the tooling, telemetry and research
//! crates live outside the boundary but inside the repository. This file
//! encodes the §3.2 list literally. Adding a crate to §3.2 is the only
//! lawful reason to extend [`BOUNDARY_PATHS`].
//!
//! The scan has two parts. First every boundary crate's `Cargo.toml` is
//! walked for a forbidden dependency name in any table whose header ends
//! with `dependencies`. Second every file under a boundary directory is
//! walked for a forbidden extension. The findings name the file and the
//! line (the dependency scan) or the file alone (the extension scan). The
//! checker fixes nothing and does not read `.py` or `.json` content.

use std::fs;
use std::path::{Path, PathBuf};

/// Dependency names that are forbidden inside the boundary (H-1).
pub const FORBIDDEN_DEPS: &[&str] = &["serde_json", "json", "simd-json", "pyo3", "cpython"];

/// Source-file extensions that are forbidden inside the boundary (H-1).
pub const FORBIDDEN_EXTS: &[&str] = &["py", "json"];

/// Paths that sit inside the model boundary, relative to the workspace root.
/// Written from §3.2: `om-sched`, `om-dag`, `om-store` (hot paths),
/// `om-regulator`, `om-predict`, `om-engine-sys`, `om-intel`, `om-ir`, and
/// `native/rt`. A crate that §3.2 names but that is not written yet is
/// listed here and skipped when it is missing; a crate that is written but
/// that §3.2 does not name is not added.
pub const BOUNDARY_PATHS: &[&str] = &[
    "crates/om-sched",
    "crates/om-dag",
    "crates/om-store",
    "crates/om-regulator",
    "crates/om-predict",
    "crates/om-engine-sys",
    "crates/om-intel",
    "crates/om-ir",
    "native/rt",
];

/// A reason the gate fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Finding {
    /// A forbidden dependency was declared in a `Cargo.toml` of a boundary crate.
    ForbiddenDep {
        file: PathBuf,
        line: usize,
        dep: String,
    },
    /// A file with a forbidden extension sits under a boundary directory.
    ForbiddenFile { file: PathBuf, ext: String },
}

impl std::fmt::Display for Finding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Finding::ForbiddenDep { file, line, dep } => {
                write!(f, "{}:{line}: forbidden dependency `{dep}`", file.display())
            }
            Finding::ForbiddenFile { file, ext } => {
                write!(f, "{}: forbidden file (.{ext})", file.display())
            }
        }
    }
}

/// Run the scan over the default [`BOUNDARY_PATHS`].
pub fn check_boundary(root: &Path) -> Result<Vec<Finding>, String> {
    check_boundary_paths(root, BOUNDARY_PATHS)
}

/// Run the scan over an explicit list of boundary-relative paths. Exposed so
/// tests can run on a controlled fixture tree instead of the workspace.
pub fn check_boundary_paths(root: &Path, paths: &[&str]) -> Result<Vec<Finding>, String> {
    let mut findings: Vec<Finding> = Vec::new();
    for rel in paths {
        let dir = root.join(rel);
        if !dir.exists() {
            // A §3.2 member that is not written yet.
            continue;
        }
        let cargo = dir.join("Cargo.toml");
        if cargo.exists() {
            scan_cargo_toml(&cargo, &mut findings)?;
        }
        scan_crate_dir(&dir, &mut findings)?;
    }
    findings.sort_by_key(key);
    Ok(findings)
}

/// A total order on findings so the report is deterministic.
fn key(f: &Finding) -> (PathBuf, usize, String) {
    match f {
        Finding::ForbiddenDep { file, line, dep } => (file.clone(), *line, dep.clone()),
        Finding::ForbiddenFile { file, ext } => (file.clone(), 0, ext.clone()),
    }
}

/// Parse a `Cargo.toml` just far enough to pick dependency table headers and
/// the left-hand side of each assignment under one of them.
fn scan_cargo_toml(path: &Path, out: &mut Vec<Finding>) -> Result<(), String> {
    let bytes = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut in_deps = false;
    for (idx, raw) in bytes.lines().enumerate() {
        let line_no = idx + 1;
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if let Some(header) = table_header(line) {
            in_deps = header.ends_with("dependencies");
            continue;
        }
        if !in_deps {
            continue;
        }
        let Some(name) = left_of_eq(line) else {
            continue;
        };
        if FORBIDDEN_DEPS.contains(&name) {
            out.push(Finding::ForbiddenDep {
                file: path.to_path_buf(),
                line: line_no,
                dep: name.to_string(),
            });
        }
    }
    Ok(())
}

/// Walk `dir` and every subdirectory for files with a forbidden extension.
fn scan_crate_dir(dir: &Path, out: &mut Vec<Finding>) -> Result<(), String> {
    let mut stack: Vec<PathBuf> = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let entries = fs::read_dir(&d).map_err(|e| format!("{}: {e}", d.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("{}: {e}", d.display()))?;
            let path = entry.path();
            let ft = entry
                .file_type()
                .map_err(|e| format!("{}: {e}", path.display()))?;
            if ft.is_dir() {
                let name = entry.file_name();
                // Skip Cargo's target directory and VCS metadata.
                if name == "target" || name == ".git" {
                    continue;
                }
                stack.push(path);
                continue;
            }
            if !ft.is_file() {
                continue;
            }
            let ext = match path.extension().and_then(|s| s.to_str()) {
                Some(s) => s.to_string(),
                None => continue,
            };
            if FORBIDDEN_EXTS.contains(&ext.as_str()) {
                out.push(Finding::ForbiddenFile { file: path, ext });
            }
        }
    }
    Ok(())
}

fn strip_comment(line: &str) -> &str {
    match line.find('#') {
        Some(idx) => &line[..idx],
        None => line,
    }
}

fn table_header(line: &str) -> Option<&str> {
    let line = line.trim();
    if let Some(rest) = line.strip_prefix('[') {
        if let Some(inner) = rest.strip_suffix(']') {
            return Some(inner);
        }
    }
    None
}

fn left_of_eq(line: &str) -> Option<&str> {
    let (lhs, _) = line.split_once('=')?;
    let name = lhs.trim();
    if name.is_empty() {
        return None;
    }
    Some(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_header_matches_the_bracket_form() {
        assert_eq!(table_header("[dependencies]"), Some("dependencies"));
        assert_eq!(
            table_header("[target.'cfg(unix)'.dependencies]"),
            Some("target.'cfg(unix)'.dependencies")
        );
        assert_eq!(table_header("[package]"), Some("package"));
        assert_eq!(table_header("something = 1"), None);
    }

    #[test]
    fn left_of_eq_takes_the_name() {
        assert_eq!(left_of_eq("serde_json = \"1\""), Some("serde_json"));
        assert_eq!(
            left_of_eq("serde_json = { version = \"1\" }"),
            Some("serde_json")
        );
        assert_eq!(left_of_eq("= 1"), None);
    }

    #[test]
    fn strip_comment_cuts_at_hash() {
        assert_eq!(strip_comment("foo = 1 # note"), "foo = 1 ");
        assert_eq!(strip_comment("no hash here"), "no hash here");
    }
}
