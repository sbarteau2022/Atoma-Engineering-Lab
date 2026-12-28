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

/// Every regular file under `dir`, depth first. Cargo's `target` and VCS
/// `.git` directories are not source and are not entered; every other
/// directory is, including one whose name is not UTF-8. Symlinks and other
/// non-regular entries are not followed.
pub(crate) fn walk_files(
    dir: &Path,
    mut each: impl FnMut(&Path) -> Result<(), String>,
) -> Result<(), String> {
    let mut stack: Vec<PathBuf> = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let entries = fs::read_dir(&d).map_err(|e| format!("read_dir {}: {e}", d.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("{}: {e}", d.display()))?;
            let path = entry.path();
            let ft = entry
                .file_type()
                .map_err(|e| format!("{}: {e}", path.display()))?;
            if ft.is_dir() {
                let name = entry.file_name();
                if name != "target" && name != ".git" {
                    stack.push(path);
                }
            } else if ft.is_file() {
                each(&path)?;
            }
        }
    }
    Ok(())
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
