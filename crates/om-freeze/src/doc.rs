//! `check doc`: gates G-DOC-1 and G-DOC-3 (packet H-2, ONE_MIND.md §8.4.5).
//!
//! G-DOC-1 (§5.1): ONE_MIND.md is the only plan-like markdown in the repo.
//! The named exceptions are `README.md` (at the root and per crate), and
//! `FRONTIER.md` (at the root, literature only; §4.7).
//!
//! The packet's reading of G-DOC-3 is a layout check: "nothing loose at the
//! root beyond the allowed root files of §3.3". The root holds only the
//! listed files plus the subdirectories §3.3 names.
//!
//! Provenance: §3.3 names the root-file inventory (`ONE_MIND.md`,
//! `README.md`, `Cargo.toml`, `preregistrations.freeze`). §11 (2026-12-12)
//! adds `FRONTIER.md`. `Cargo.lock`, `LICENSE` and `.gitignore` are not
//! called out in §3.3 but are standard files a Rust workspace and a GitHub
//! repository cannot remove; this file permits them with this note. A §3.3
//! edit that adds or removes a root file is reflected in [`ALLOWED_ROOT_FILES`]
//! in the same packet. The markdown scan covers the repository root and every
//! `crates/<name>` directory recursively; `evidence/`, `sandbox/`, `apps/`,
//! `schema/`, `bindings/`, `scripts/` are not scanned because they hold
//! source copies and audit records, not plan-like documents.

use std::fs;
use std::path::{Path, PathBuf};

/// Files that are allowed to sit directly at the repository root.
///
/// `ONE_MIND.md`, `README.md`, `Cargo.toml`, `preregistrations.freeze` are
/// from §3.3. `FRONTIER.md` is allowed by G-DOC-1. `Cargo.lock`, `LICENSE`,
/// `.gitignore` are the standard root files a Rust/git repository needs.
/// `.git` appears as a file at the root of a git worktree (a pointer to the
/// shared `.git/` directory), and as a directory in a plain checkout; both
/// forms are allowed, the file here and the directory in [`ALLOWED_ROOT_DIRS`].
pub const ALLOWED_ROOT_FILES: &[&str] = &[
    ".git",
    ".gitignore",
    "Cargo.lock",
    "Cargo.toml",
    "FRONTIER.md",
    "LICENSE",
    "ONE_MIND.md",
    "README.md",
    "preregistrations.freeze",
];

/// Directories that are allowed to sit directly at the repository root.
///
/// `crates`, `native`, `schema`, `apps`, `bindings`, `evidence`, `sandbox`,
/// `prereg` come from §3.3. `scripts` is allowed because §3.2 refers to
/// `scripts/verify/*.py` by name. `.git` and `target` are the git working
/// copy and Cargo's build output; they are skipped, not flagged.
pub const ALLOWED_ROOT_DIRS: &[&str] = &[
    ".git", "apps", "bindings", "crates", "evidence", "native", "prereg", "sandbox", "schema",
    "scripts", "target",
];

/// Markdown file names that are allowed inside the scan scope.
pub const ALLOWED_MARKDOWN: &[&str] = &["ONE_MIND.md", "README.md", "FRONTIER.md"];

/// A reason the gate fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Finding {
    /// A file at the repository root is not on the allowed list.
    LooseRootFile { file: PathBuf },
    /// A directory at the repository root is not on the allowed list.
    LooseRootDir { dir: PathBuf },
    /// A markdown document is not on the allowed list.
    StrayMarkdown { file: PathBuf },
}

impl std::fmt::Display for Finding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Finding::LooseRootFile { file } => {
                write!(f, "{}: loose root file", file.display())
            }
            Finding::LooseRootDir { dir } => {
                write!(f, "{}: loose root directory", dir.display())
            }
            Finding::StrayMarkdown { file } => {
                write!(
                    f,
                    "{}: stray plan-like markdown (G-DOC-1 allows only ONE_MIND.md, README.md, FRONTIER.md)",
                    file.display()
                )
            }
        }
    }
}

/// Run the scan over the workspace root, using the default lists.
pub fn check_doc(root: &Path) -> Result<Vec<Finding>, String> {
    check_doc_with(
        root,
        ALLOWED_ROOT_FILES,
        ALLOWED_ROOT_DIRS,
        ALLOWED_MARKDOWN,
    )
}

/// Run the scan with explicit allowed-file/dir/markdown lists. Exposed so
/// tests can run on a controlled fixture without editing the default sets.
pub fn check_doc_with(
    root: &Path,
    allowed_files: &[&str],
    allowed_dirs: &[&str],
    allowed_md: &[&str],
) -> Result<Vec<Finding>, String> {
    let mut findings: Vec<Finding> = Vec::new();

    let entries = fs::read_dir(root).map_err(|e| format!("read_dir {}: {e}", root.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("{}: {e}", root.display()))?;
        let path = entry.path();
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            // A root entry whose name is not valid UTF-8 is not something
            // the layout rules will have anticipated; flag it.
            findings.push(Finding::LooseRootFile { file: path });
            continue;
        };
        let ft = entry
            .file_type()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if ft.is_dir() && !allowed_dirs.contains(&name) {
            findings.push(Finding::LooseRootDir { dir: path });
        } else if ft.is_file() && !allowed_files.contains(&name) {
            findings.push(Finding::LooseRootFile { file: path });
        }
        // Symlinks and others fall through without being flagged; the
        // workspace has none, and a new policy will be its own packet.
    }

    // Root markdown already covered by the root-file scan (ONE_MIND.md etc.
    // are on the allowed list). For the markdown scan we walk every
    // `crates/<name>` directory recursively.
    let crates = root.join("crates");
    if crates.exists() {
        scan_crates_for_markdown(&crates, allowed_md, &mut findings)?;
    }

    findings.sort_by_key(key);
    Ok(findings)
}

fn key(f: &Finding) -> PathBuf {
    match f {
        Finding::LooseRootFile { file } => file.clone(),
        Finding::LooseRootDir { dir } => dir.clone(),
        Finding::StrayMarkdown { file } => file.clone(),
    }
}

fn scan_crates_for_markdown(
    crates_dir: &Path,
    allowed_md: &[&str],
    out: &mut Vec<Finding>,
) -> Result<(), String> {
    let mut stack: Vec<PathBuf> = vec![crates_dir.to_path_buf()];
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
                // Skip build output and VCS metadata inside a crate.
                if name == "target" || name == ".git" {
                    continue;
                }
                stack.push(path);
                continue;
            }
            if !ft.is_file() {
                continue;
            }
            if !name.to_lowercase().ends_with(".md") {
                continue;
            }
            if !allowed_md.contains(&name) {
                out.push(Finding::StrayMarkdown { file: path });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allowed_lists_are_sorted_ascii() {
        // The lists are shown to the owner in refusal messages; stable order
        // makes diffs readable.
        for pair in ALLOWED_ROOT_FILES.windows(2) {
            assert!(pair[0] < pair[1], "unsorted: {} {}", pair[0], pair[1]);
        }
        for pair in ALLOWED_ROOT_DIRS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted: {} {}", pair[0], pair[1]);
        }
    }
}
