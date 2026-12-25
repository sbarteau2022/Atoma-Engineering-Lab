//! `check doc`: gates G-DOC-1 and G-DOC-3 (packets H-2 and K-5, ONE_MIND.md
//! §8.4.5, §8.4.6).
//!
//! G-DOC-1 (§5.1): ONE_MIND.md is the only plan-like markdown in the repo.
//! The named exceptions are `README.md` (at the root and per crate), and
//! `FRONTIER.md` (at the root, literature only; §4.7), and a skill a crate
//! ships in its kit ([`is_kit_skill`]): the runtime reads it, nobody plans
//! in it. The root holds only
//! the files listed in §3.3 plus the subdirectories it names.
//!
//! G-DOC-3 (§5.1, K-5): every row of the results ledger of §9 has
//! - a label that §0.2 defines;
//! - a commit: each backticked hex id in the Commit cell resolves in git
//!   (short ids are resolved; an ambiguous one fails) and is in the history
//!   of `HEAD`;
//! - evidence: each path in the Evidence cell exists, or the cell says why it
//!   does not in one of the phrases of [`REASON_MARKERS`], or, when it names
//!   no path, says why there is none;
//! - a command: the Reproduce cell has a backticked command, and a command
//!   that starts with a path in the tree names a file that exists.
//!
//! A row whose cells do not match the ledger header is one finding, not a
//! guess at which cell is which. A finding names the row id and the cell.
//!
//! Provenance: written in this repository (packets H-2 and K-5). §3.3 names
//! the root-file inventory (`ONE_MIND.md`, `README.md`, `Cargo.toml`,
//! `preregistrations.freeze`). §11 (2026-12-12)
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
/// `prereg` come from §3.3, and `third_party` (crates patched through
/// `[patch.crates-io]`, MIND-1). `scripts` is allowed because §3.2 refers to
/// `scripts/verify/*.py` by name. `.git` and `target` are the git working
/// copy and Cargo's build output; they are skipped, not flagged. `.github`
/// holds the CI workflow (packet H-5, `.github/workflows/gate.yml`); §3.3
/// lists it. `adjustment-log` holds §11 rows of pull requests, one `.row`
/// file each, until `scripts/docs/fold_log.py` folds them into ONE_MIND.md
/// (§3.3): in the CI gate, and on main by `.github/workflows/fold-log.yml`
/// after the merge, so on main it is present from a merge until that fold
/// (and until a fold by hand if the workflow fails). G-DOC-1 allows the
/// directory and does not look inside it; `fold_log.py` refuses anything in
/// it but `<date>-<topic>.row` files.
pub const ALLOWED_ROOT_DIRS: &[&str] = &[
    ".git",
    ".github",
    "adjustment-log",
    "apps",
    "bindings",
    "crates",
    "evidence",
    "native",
    "prereg",
    "sandbox",
    "schema",
    "scripts",
    "target",
    "third_party",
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
    /// A row of the §9 ledger breaks G-DOC-3. `field` is the ledger column.
    Ledger {
        row: String,
        field: String,
        problem: String,
    },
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
                    "{}: stray plan-like markdown (G-DOC-1 allows only ONE_MIND.md, README.md, FRONTIER.md and crates/CRATE/kit/skills/NAME/SKILL.md with front matter for NAME)",
                    file.display()
                )
            }
            Finding::Ledger {
                row,
                field,
                problem,
            } => write!(f, "ONE_MIND.md §9 row {row}: {field}: {problem} (G-DOC-3)"),
        }
    }
}

/// Run both gates over the workspace root: the layout (G-DOC-1) with the
/// default lists, then the ledger of `ONE_MIND.md` (G-DOC-3).
pub fn check_doc(root: &Path) -> Result<Vec<Finding>, String> {
    let mut findings = check_doc_with(
        root,
        ALLOWED_ROOT_FILES,
        ALLOWED_ROOT_DIRS,
        ALLOWED_MARKDOWN,
    )?;
    let doc_path = root.join("ONE_MIND.md");
    let doc = fs::read_to_string(&doc_path).map_err(|e| format!("{}: {e}", doc_path.display()))?;
    findings.extend(check_ledger(root, &doc)?);
    Ok(findings)
}

/// Run the layout scan (G-DOC-1) with explicit allowed-file/dir/markdown
/// lists. Exposed so tests can run on a controlled fixture without editing the
/// default sets.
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
        Finding::Ledger { row, .. } => PathBuf::from(row),
    }
}

/// Whether `path` is a skill in the kit format of `om-loop --kit`:
/// `<crate>/kit/skills/<name>/SKILL.md` exactly, opening with front matter
/// that names its own folder and describes the skill. Any other place, name
/// or opening is a stray document.
fn is_kit_skill(crates_dir: &Path, path: &Path) -> Result<bool, String> {
    let Ok(rel) = path.strip_prefix(crates_dir) else {
        return Ok(false);
    };
    let parts: Vec<_> = rel.iter().filter_map(|p| p.to_str()).collect();
    let [_, "kit", "skills", folder, "SKILL.md"] = parts[..] else {
        return Ok(false);
    };
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let Some((front, _)) = text
        .strip_prefix("---\n")
        .and_then(|t| t.split_once("\n---\n"))
    else {
        return Ok(false);
    };
    let value = |key: &str| {
        front
            .lines()
            .find_map(|l| l.strip_prefix(key)?.strip_prefix(':'))
            .map(str::trim)
    };
    Ok(value("name") == Some(folder) && value("description").is_some_and(|d| !d.is_empty()))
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
            if !allowed_md.contains(&name) && !is_kit_skill(crates_dir, &path)? {
                out.push(Finding::StrayMarkdown { file: path });
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// G-DOC-3: the results ledger of §9.
// ---------------------------------------------------------------------------

/// Phrases a ledger row uses to say why an evidence path does not exist, or
/// why a row has none. A cell with a missing path or no path passes only if it
/// holds one of these (compared without case). §9 rows use them today, for
/// example "(no longer in the tree; read it in the history up to ...)".
pub const REASON_MARKERS: &[&str] = &[
    "no longer in the tree",
    "not in the tree",
    "not yet committed",
    "not committed",
    "reported by",
    "reported from",
    "produced by",
];

/// The lines of the section whose heading starts with `heading`, up to the
/// next heading of the same or a higher level.
fn section_lines<'a>(doc: &'a str, heading: &str) -> Option<Vec<&'a str>> {
    let level = heading.chars().take_while(|c| *c == '#').count();
    let mut lines = doc.lines();
    lines.by_ref().find(|l| l.starts_with(heading))?;
    let mut out = Vec::new();
    for line in lines {
        let l = line.chars().take_while(|c| *c == '#').count();
        if l > 0 && l <= level && line[l..].starts_with(' ') {
            break;
        }
        out.push(line);
    }
    Some(out)
}

/// The labels §0.2 defines: the bold first cell of its table.
fn read_labels(doc: &str) -> Result<Vec<String>, String> {
    let lines = section_lines(doc, "### 0.2 ").ok_or("§0.2 (`### 0.2 `) not found")?;
    let labels: Vec<String> = lines
        .iter()
        .filter(|l| l.starts_with('|'))
        .filter_map(|l| l.split('|').nth(1))
        .filter_map(|c| {
            let c = c.trim();
            c.strip_prefix("**")?.strip_suffix("**").map(str::to_string)
        })
        .collect();
    if labels.is_empty() {
        return Err("§0.2 defines no label (a `| **MEASURED** |` row)".into());
    }
    Ok(labels)
}

fn cells(line: &str) -> Vec<String> {
    let mut parts: Vec<&str> = line.split('|').collect();
    parts.remove(0);
    parts.pop();
    parts.iter().map(|c| c.trim().to_string()).collect()
}

/// The text between backticks, in order.
fn code_spans(cell: &str) -> Vec<&str> {
    cell.split('`')
        .skip(1)
        .step_by(2)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect()
}

fn finding(row: &str, field: &str, problem: impl Into<String>) -> Finding {
    Finding::Ledger {
        row: row.to_string(),
        field: field.to_string(),
        problem: problem.into(),
    }
}

fn run_git(root: &Path, args: &[&str]) -> Result<std::process::Output, String> {
    std::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(args)
        .output()
        .map_err(|e| format!("git {}: {e}", args.join(" ")))
}

/// Where a commit id stands in the history of `HEAD`.
enum Standing {
    InHistory,
    Unknown,
    Ambiguous,
    NotAncestor,
}

fn standing(root: &Path, id: &str) -> Result<Standing, String> {
    let spec = format!("{id}^{{commit}}");
    let out = run_git(root, &["rev-parse", "--verify", "--quiet", &spec])?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Ok(if err.contains("ambiguous") {
            Standing::Ambiguous
        } else {
            Standing::Unknown
        });
    }
    let full = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let anc = run_git(root, &["merge-base", "--is-ancestor", &full, "HEAD"])?;
    match anc.status.code() {
        Some(0) => Ok(Standing::InHistory),
        Some(1) => Ok(Standing::NotAncestor),
        _ => Err(format!(
            "git merge-base --is-ancestor {full} HEAD: {}",
            String::from_utf8_lossy(&anc.stderr).trim()
        )),
    }
}

fn is_commit_id(span: &str) -> bool {
    (7..=40).contains(&span.len()) && span.chars().all(|c| c.is_ascii_hexdigit())
}

fn is_path_span(span: &str) -> bool {
    !span.contains(char::is_whitespace)
        && span.contains('/')
        && !span.starts_with(['/', '-', '~'])
        && !span.contains(['<', '>', '*', '…'])
}

fn has_reason(cell: &str) -> bool {
    let lower = cell.to_lowercase();
    REASON_MARKERS.iter().any(|m| lower.contains(m))
}

/// G-DOC-3 over the ledger of `doc`, with commits resolved in the git
/// repository at `root`. Fails (an error, not a finding) when `doc` has no
/// ledger or `root` is not a git repository, since nothing could be checked.
pub fn check_ledger(root: &Path, doc: &str) -> Result<Vec<Finding>, String> {
    let labels = read_labels(doc)?;
    let (header, rows) = parse_ledger_table(doc)?;
    if rows.is_empty() {
        return Err("§9 has no ledger row".into());
    }
    let (c_label, c_commit, c_evidence, c_command) = ledger_columns(&header)?;
    let shallow = git_is_shallow(root)?;

    let mut findings: Vec<Finding> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    let ctx = LedgerRowContext {
        root,
        header: &header,
        labels: &labels,
        c_label,
        c_commit,
        c_evidence,
        c_command,
        shallow,
    };
    for c in &rows {
        check_ledger_row(&ctx, c, &mut seen, &mut findings)?;
    }
    Ok(findings)
}

/// Parse the first contiguous table of §9 into its header and data rows.
pub fn parse_ledger_table(doc: &str) -> Result<(Vec<String>, Vec<Vec<String>>), String> {
    let section = section_lines(doc, "## 9. ").ok_or("§9 (`## 9. `) not found")?;
    // The ledger is the first contiguous table of §9. Later tables in §9
    // (such as §9.1 Claims, packet R-1) are read by their own gate.
    let mut table = section
        .iter()
        .skip_while(|l| !l.starts_with('|'))
        .take_while(|l| l.starts_with('|'));
    let header = cells(table.next().ok_or("§9 has no ledger table")?);
    let rows: Vec<Vec<String>> = table
        .map(|l| cells(l))
        .filter(|c| !c.is_empty() && !c[0].chars().all(|ch| ch == '-' || ch == ':'))
        .collect();
    Ok((header, rows))
}

/// Resolve the four ledger columns by name.
pub fn ledger_columns(header: &[String]) -> Result<(usize, usize, usize, usize), String> {
    let col = |name: &str| -> Result<usize, String> {
        header
            .iter()
            .position(|h| h.trim_matches('*') == name)
            .ok_or(format!("§9 ledger header has no `{name}` column"))
    };
    Ok((
        col("Label")?,
        col("Commit")?,
        col("Evidence")?,
        col("Reproduce")?,
    ))
}

/// Probe git and report whether the repository is shallow.
pub fn git_is_shallow(root: &Path) -> Result<bool, String> {
    let probe = run_git(root, &["rev-parse", "--git-dir"])?;
    if !probe.status.success() {
        return Err(format!(
            "G-DOC-3 resolves ledger commits with git and {} is not a git repository: {}",
            root.display(),
            String::from_utf8_lossy(&probe.stderr).trim()
        ));
    }
    let shallow =
        String::from_utf8_lossy(&run_git(root, &["rev-parse", "--is-shallow-repository"])?.stdout)
            .trim()
            == "true";
    Ok(shallow)
}

/// Context shared while checking the rows of one ledger.
pub struct LedgerRowContext<'a> {
    pub root: &'a Path,
    pub header: &'a [String],
    pub labels: &'a [String],
    pub c_label: usize,
    pub c_commit: usize,
    pub c_evidence: usize,
    pub c_command: usize,
    pub shallow: bool,
}

/// Check one ledger row, appending findings. Returns an error only when a
/// git command fails while resolving a commit.
pub fn check_ledger_row(
    ctx: &LedgerRowContext<'_>,
    c: &[String],
    seen: &mut Vec<String>,
    findings: &mut Vec<Finding>,
) -> Result<(), String> {
    let row = c[0].trim_matches('`').to_string();
    if seen.contains(&row) {
        findings.push(finding(&row, "Row", "the id appears twice in the ledger"));
    }
    seen.push(row.clone());
    if c.len() != ctx.header.len() {
        findings.push(finding(
            &row,
            "cells",
            format!(
                "has {} cells and the ledger header has {} ({}), so the fields cannot be read",
                c.len(),
                ctx.header.len(),
                ctx.header.join(", ")
            ),
        ));
        return Ok(());
    }

    findings.extend(check_ledger_label(&row, &c[ctx.c_label], ctx.labels));
    findings.extend(check_ledger_commit(
        ctx.root,
        &row,
        &c[ctx.c_commit],
        ctx.shallow,
    )?);
    findings.extend(check_ledger_evidence(ctx.root, &row, &c[ctx.c_evidence]));
    findings.extend(check_ledger_reproduce(ctx.root, &row, &c[ctx.c_command]));
    Ok(())
}

/// Check the Label cell of one ledger row.
pub fn check_ledger_label(row: &str, label_cell: &str, labels: &[String]) -> Vec<Finding> {
    let mut findings = Vec::new();
    let label = label_cell.trim_matches('*').trim();
    let word = label
        .split(|ch: char| !ch.is_alphanumeric())
        .next()
        .unwrap_or("");
    if label.is_empty() {
        findings.push(finding(row, "Label", "empty"));
    } else if !labels.iter().any(|l| l == word) {
        findings.push(finding(
            row,
            "Label",
            format!("`{word}` is not a label of §0.2 ({})", labels.join(", ")),
        ));
    }
    findings
}

/// Check the Commit cell of one ledger row.
pub fn check_ledger_commit(
    root: &Path,
    row: &str,
    commit_cell: &str,
    shallow: bool,
) -> Result<Vec<Finding>, String> {
    let mut findings = Vec::new();
    let ids: Vec<&str> = code_spans(commit_cell)
        .into_iter()
        .filter(|s| is_commit_id(s))
        .collect();
    if ids.is_empty() {
        findings.push(finding(
            row,
            "Commit",
            "has no commit id (a backticked hex id of 7 to 40 digits)",
        ));
    }
    for id in ids {
        let problem = match standing(root, id)? {
            Standing::InHistory => continue,
            Standing::Unknown if shallow => format!(
                "`{id}` is not in this repository; the clone is shallow, so fetch the full history"
            ),
            Standing::Unknown => format!("`{id}` is not a commit in this repository"),
            Standing::Ambiguous => format!("`{id}` is an ambiguous short id; write more digits"),
            Standing::NotAncestor => {
                format!("`{id}` exists but is not in the history of HEAD")
            }
        };
        findings.push(finding(row, "Commit", problem));
    }
    Ok(findings)
}

/// Check the Evidence cell of one ledger row.
pub fn check_ledger_evidence(root: &Path, row: &str, evidence_cell: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    let paths: Vec<&str> = code_spans(evidence_cell)
        .into_iter()
        .filter(|s| is_path_span(s))
        .collect();
    if evidence_cell.is_empty() {
        findings.push(finding(row, "Evidence", "empty"));
    } else if paths.is_empty() {
        if !has_reason(evidence_cell) {
            findings.push(finding(
                row,
                "Evidence",
                "names no evidence path and gives no reason there is none",
            ));
        }
    } else if !has_reason(evidence_cell) {
        // A short path such as `run/` may sit beside another path of the
        // same cell, so the parent of each path is a base too.
        let bases: Vec<PathBuf> = paths
            .iter()
            .filter_map(|p| Path::new(p.trim_end_matches('/')).parent())
            .map(Path::to_path_buf)
            .collect();
        for p in &paths {
            let p = p.trim_end_matches('/');
            let found =
                root.join(p).exists() || bases.iter().any(|b| root.join(b).join(p).exists());
            if !found {
                findings.push(finding(
                    row,
                    "Evidence",
                    format!("`{p}` does not exist and the cell gives no reason"),
                ));
            }
        }
    }
    findings
}

/// Check the Reproduce cell of one ledger row.
pub fn check_ledger_reproduce(root: &Path, row: &str, command_cell: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    let spans = code_spans(command_cell);
    if spans.is_empty() {
        findings.push(finding(
            row,
            "Reproduce",
            "has no command (a backticked command)",
        ));
    }
    for span in spans {
        let first = span.split_whitespace().next().unwrap_or("");
        let top = first.split('/').next().unwrap_or("");
        if first.contains('/')
            && !first.contains(['=', '<', '>', '*'])
            && !first.starts_with(['/', '-', '~'])
            && root.join(top).is_dir()
            && !root.join(first).exists()
        {
            findings.push(finding(
                row,
                "Reproduce",
                format!("the command starts with `{first}`, which does not exist"),
            ));
        }
    }
    findings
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

    #[test]
    fn the_adjustment_log_directory_stays_allowed() {
        // The §11 row files of a pull request live in `adjustment-log/`
        // until `scripts/docs/fold_log.py` folds them. The CI gate folds
        // before `check doc` runs, so the live-root tests never see the
        // directory there; this pins the allowance on its own (review of
        // PR 129, S3-9).
        assert!(ALLOWED_ROOT_DIRS.contains(&"adjustment-log"));
    }
}
