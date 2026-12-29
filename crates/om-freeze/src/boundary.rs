//! `check boundary`: gate G-BND-1 (packets H-1 and K-3, ONE_MIND.md §8.4.5, §8.4.6).
//!
//! The rule is stated in §3.2: "No Python interpreter, no `serde_json`, no
//! stringly typed ids or ops" inside the model boundary. §5.1 pins it as a
//! gate.
//!
//! Which crates are inside is read from the document, not from a list in
//! this file. §3.3 names every crate of the repository in its layout block;
//! §3.2, from "Allowed at the edge" to "Outside the boundary entirely", names
//! the crates that may hold JSON (every backticked `om-` name in those lines
//! counts). A crate named in §3.3 and not at the edge is inside, which is how
//! H-1 states the boundary ("the crates of §3.3"). Editing the two sections of
//! the document is the only way to change the boundary.
//!
//! The check fails, naming the path and the rule, when
//! - a crate named in §3.3 or in the edge list is missing on disk;
//! - a crate whose §3.3 line starts its description with `(planned)` is on
//!   disk (a planned crate is one that does not exist yet; it is not listed
//!   as inside, and it may not be both planned and built);
//! - a directory under `crates/` is named in neither the inside nor the edge
//!   list;
//! - an inside crate's `Cargo.toml` declares a forbidden dependency, in any
//!   form Cargo accepts: `x = "1"`, `x = { .. }` (also over several lines),
//!   `x.workspace = true`, a `[dependencies.x]` table, and a renamed
//!   `package = "x"` (in the crate or through `[workspace.dependencies]`), in
//!   any `dependencies`, `dev-dependencies` or `build-dependencies` table
//!   including `[target.*.dependencies]`;
//! - a `.py` or `.json` file sits under an inside crate.
//!
//! Provenance: written in this repository (packets H-1, K-3 and K-8). The
//! rules come from §3.2, §3.3, §5.1 and the K-3 row of §8.4.6; K-8 added the
//! `(planned)` marker that §3.3 states for a crate not yet built. No source
//! file is carried. The checker fixes nothing and does not read `.py` or `.json`
//! content.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Dependency names that are forbidden inside the boundary (H-1).
pub const FORBIDDEN_DEPS: &[&str] = &["serde_json", "json", "simd-json", "pyo3", "cpython"];

/// What a §3.3 crate line's description starts with when the crate is named
/// and not yet built (K-8).
pub const PLANNED_MARK: &str = "(planned)";

/// Source-file extensions that are forbidden inside the boundary (H-1).
pub const FORBIDDEN_EXTS: &[&str] = &["py", "json"];

/// A reason the gate fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Finding {
    /// A forbidden dependency was declared in a `Cargo.toml` of a boundary
    /// crate. `dep` is the package that is depended on; `alias` is the key it
    /// is declared under when that differs (a rename).
    ForbiddenDep {
        file: PathBuf,
        line: usize,
        dep: String,
        alias: Option<String>,
    },
    /// A file with a forbidden extension sits under a boundary directory.
    ForbiddenFile { file: PathBuf, ext: String },
    /// A path named in §3.3 or in the §3.2 edge list does not exist on disk.
    MissingCrate { path: String },
    /// A directory under `crates/` is named in neither the inside list (§3.3)
    /// nor the edge list (§3.2).
    UnlistedCrate { path: String },
    /// A crate marked `(planned)` in §3.3 exists on disk: the marker is
    /// stale, or the crate is not the one the document plans.
    PlannedButPresent { path: String },
}

impl std::fmt::Display for Finding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Finding::ForbiddenDep {
                file,
                line,
                dep,
                alias,
            } => {
                write!(f, "{}:{line}: forbidden dependency `{dep}`", file.display())?;
                if let Some(alias) = alias {
                    write!(f, " (declared as `{alias}`, a rename)")?;
                }
                write!(f, " in a crate inside the boundary (G-BND-1, §3.2)")
            }
            Finding::ForbiddenFile { file, ext } => {
                write!(
                    f,
                    "{}: forbidden file (.{ext}) under a crate inside the boundary (G-BND-1, §3.2)",
                    file.display()
                )
            }
            Finding::MissingCrate { path } => {
                write!(
                    f,
                    "{path}: named in §3.3 or in the §3.2 edge list and missing on disk (G-BND-1, K-3)"
                )
            }
            Finding::UnlistedCrate { path } => {
                write!(
                    f,
                    "{path}: on disk under crates/ and named in neither the inside list (§3.3) nor the edge list (§3.2) (G-BND-1, K-3)"
                )
            }
            Finding::PlannedButPresent { path } => {
                write!(
                    f,
                    "{path}: marked `(planned)` in §3.3 and present on disk; list it as built (G-BND-1, K-8)"
                )
            }
        }
    }
}

/// The boundary as the document states it. Paths are relative to the root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Every crate or folder named in the §3.3 layout block (`crates/<name>`
    /// and `native/rt`), in document order, including the edge crates and
    /// excluding the planned ones.
    pub listed: Vec<String>,
    /// The crates §3.3 marks `(planned)`: named, not built. They are neither
    /// inside nor at the edge until the marker is removed, and they must not
    /// be on disk.
    pub planned: Vec<String>,
    /// The crates §3.2 allows JSON in, under "Allowed at the edge".
    pub edge: Vec<String>,
}

impl Layout {
    /// The crates inside the boundary: listed in §3.3 and not at the edge.
    pub fn inside(&self) -> Vec<String> {
        self.listed
            .iter()
            .filter(|p| !self.edge.contains(p))
            .cloned()
            .collect()
    }
}

/// The lines of subsection `number`, which the document must have.
fn section<'a>(doc: &'a str, number: &str) -> Result<Vec<&'a str>, String> {
    let head = format!("### {number}");
    let lines = crate::files::section(doc, &head)?;
    let lines = lines.ok_or(format!(
        "§{number} heading (`{head}`) not found in ONE_MIND.md"
    ))?;
    Ok(lines.into_iter().map(|(_, l)| l).collect())
}

/// Read the boundary from `ONE_MIND.md`: §3.3 for the crates, §3.2 for the
/// edge. Fails, naming the section, when either yields nothing.
pub fn read_layout(doc: &str) -> Result<Layout, String> {
    let mut listed: Vec<String> = Vec::new();
    let mut planned: Vec<String> = Vec::new();
    let s33 = section(doc, "3.3")?;
    let mut in_block = false;
    let mut in_crates = false;
    for line in &s33 {
        if line.trim_start().starts_with("```") {
            if in_block {
                break;
            }
            in_block = true;
            continue;
        }
        if !in_block {
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        let token = line.split_whitespace().next().unwrap_or("");
        if token.is_empty() {
            continue;
        }
        match indent {
            2 => {
                in_crates = token == "crates/";
                if token == "native/rt/" {
                    listed.push("native/rt".to_string());
                }
            }
            4 if in_crates => {
                let path = format!("crates/{}", token.trim_end_matches('/'));
                let description = line.trim_start()[token.len()..].trim_start();
                if description.starts_with(PLANNED_MARK) {
                    planned.push(path);
                } else {
                    listed.push(path);
                }
            }
            _ => {}
        }
    }
    if !listed.iter().any(|p| p.starts_with("crates/")) {
        return Err("§3.3 names no crate under `crates/` in its layout block".to_string());
    }

    let s32 = section(doc, "3.2")?;
    let mut edge: Vec<String> = Vec::new();
    let mut in_edge = false;
    for line in &s32 {
        if line.contains("Allowed at the edge") {
            in_edge = true;
            continue;
        }
        if line.contains("Outside the boundary entirely") {
            break;
        }
        if !in_edge {
            continue;
        }
        for (n, piece) in line.split('`').enumerate() {
            if n % 2 == 1
                && piece.starts_with("om-")
                && !piece.contains(|c: char| !(c.is_ascii_alphanumeric() || c == '-'))
            {
                let path = format!("crates/{piece}");
                if !edge.contains(&path) {
                    edge.push(path);
                }
            }
        }
    }
    if edge.is_empty() {
        return Err("§3.2 names no edge crate under \"Allowed at the edge\"".to_string());
    }
    Ok(Layout {
        listed,
        planned,
        edge,
    })
}

/// Run the scan over the repository at `root`, reading `ONE_MIND.md` there.
pub fn check_boundary(root: &Path) -> Result<Vec<Finding>, String> {
    let doc_path = root.join("ONE_MIND.md");
    let doc = crate::files::read_text(&doc_path)?;
    check_boundary_with_doc(root, &doc)
}

/// Run the scan with an explicit document body. Exposed so tests can plant a
/// controlled layout.
pub fn check_boundary_with_doc(root: &Path, doc: &str) -> Result<Vec<Finding>, String> {
    let layout = read_layout(doc)?;
    let mut findings: Vec<Finding> = Vec::new();

    for path in layout.listed.iter().chain(layout.edge.iter()) {
        if !root.join(path).is_dir()
            && !findings
                .iter()
                .any(|f| matches!(f, Finding::MissingCrate { path: p } if p == path))
        {
            findings.push(Finding::MissingCrate { path: path.clone() });
        }
    }

    for path in &layout.planned {
        if root.join(path).exists() {
            findings.push(Finding::PlannedButPresent { path: path.clone() });
        }
    }

    let crates = root.join("crates");
    if crates.is_dir() {
        let entries = fs::read_dir(&crates).map_err(|e| format!("{}: {e}", crates.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("{}: {e}", crates.display()))?;
            let ft = entry
                .file_type()
                .map_err(|e| format!("{}: {e}", entry.path().display()))?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let skip = name == ".git" || crate::files::ignored(&entry.path());
            if !(ft.is_dir() || ft.is_symlink()) || skip {
                continue;
            }
            let path = format!("crates/{name}");
            if !layout.listed.contains(&path)
                && !layout.edge.contains(&path)
                && !layout.planned.contains(&path)
            {
                findings.push(Finding::UnlistedCrate { path });
            }
        }
    }

    let inside = layout.inside();
    let inside_refs: Vec<&str> = inside.iter().map(String::as_str).collect();
    findings.extend(check_boundary_paths(root, &inside_refs)?);
    findings.sort_by_key(key);
    Ok(findings)
}

/// Scan an explicit list of root-relative paths as boundary crates: their
/// `Cargo.toml` for forbidden dependencies and their files for forbidden
/// extensions. A path that is not on disk is skipped here; the document
/// check reports it.
pub fn check_boundary_paths(root: &Path, paths: &[&str]) -> Result<Vec<Finding>, String> {
    let renames = workspace_renames(&root.join("Cargo.toml"))?;
    let mut findings: Vec<Finding> = Vec::new();
    for rel in paths {
        let dir = root.join(rel);
        if !dir.exists() {
            continue;
        }
        let cargo = dir.join("Cargo.toml");
        if cargo.exists() {
            scan_cargo_toml(root, &cargo, &renames, &mut findings)?;
        }
        scan_crate_dir(root, &dir, &mut findings)?;
    }
    findings.sort_by_key(key);
    Ok(findings)
}

/// A total order on findings so the report is deterministic.
fn key(f: &Finding) -> (u8, PathBuf, usize, String) {
    match f {
        Finding::MissingCrate { path } => (0, PathBuf::from(path), 0, String::new()),
        Finding::UnlistedCrate { path } => (1, PathBuf::from(path), 0, String::new()),
        Finding::PlannedButPresent { path } => (1, PathBuf::from(path), 1, String::new()),
        Finding::ForbiddenDep {
            file, line, dep, ..
        } => (2, file.clone(), *line, dep.clone()),
        Finding::ForbiddenFile { file, ext } => (3, file.clone(), 0, ext.clone()),
    }
}

// ---------------------------------------------------------------------------
// A reader for the part of TOML that dependency declarations use.
// ---------------------------------------------------------------------------

/// One logical statement of a manifest: a table header or `key = value`,
/// with a value that runs over several lines kept whole. `line` is the first
/// physical line (1-based).
pub(crate) struct Statement {
    pub(crate) line: usize,
    pub(crate) text: String,
}

/// Split a manifest into statements, removing comments and honouring strings
/// (basic, literal, and the multi-line forms) and bracket depth.
pub(crate) fn statements(src: &str) -> Vec<Statement> {
    let mut out: Vec<Statement> = Vec::new();
    let mut cur = String::new();
    let mut start = 0usize;
    let mut depth: i32 = 0;
    // Some(quote char) while inside a multi-line string spanning lines.
    let mut multi: Option<char> = None;
    for (idx, raw) in src.lines().enumerate() {
        let mut clean = String::new();
        let chars: Vec<char> = raw.chars().collect();
        let mut i = 0usize;
        // A single-line string state, reset at each line end.
        let mut single: Option<char> = None;
        while i < chars.len() {
            let c = chars[i];
            if let Some(q) = multi {
                clean.push(c);
                if c == q && chars.get(i + 1) == Some(&q) && chars.get(i + 2) == Some(&q) {
                    clean.push(q);
                    clean.push(q);
                    i += 3;
                    multi = None;
                    continue;
                }
                i += 1;
                continue;
            }
            if let Some(q) = single {
                clean.push(c);
                if q == '"' && c == '\\' {
                    if let Some(n) = chars.get(i + 1) {
                        clean.push(*n);
                        i += 2;
                        continue;
                    }
                }
                if c == q {
                    single = None;
                }
                i += 1;
                continue;
            }
            match c {
                '#' => break,
                '"' | '\'' => {
                    if chars.get(i + 1) == Some(&c) && chars.get(i + 2) == Some(&c) {
                        clean.push(c);
                        clean.push(c);
                        clean.push(c);
                        i += 3;
                        multi = Some(c);
                        continue;
                    }
                    single = Some(c);
                    clean.push(c);
                }
                '[' | '{' => {
                    depth += 1;
                    clean.push(c);
                }
                ']' | '}' => {
                    depth -= 1;
                    clean.push(c);
                }
                _ => clean.push(c),
            }
            i += 1;
        }
        if cur.is_empty() {
            if clean.trim().is_empty() {
                continue;
            }
            start = idx + 1;
        } else {
            cur.push('\n');
        }
        cur.push_str(clean.trim_end());
        if depth <= 0 && multi.is_none() {
            out.push(Statement {
                line: start,
                text: cur.trim().to_string(),
            });
            cur.clear();
            depth = 0;
        }
    }
    if !cur.trim().is_empty() {
        out.push(Statement {
            line: start,
            text: cur.trim().to_string(),
        });
    }
    out
}

/// Split `a.b."c.d".'e'` into `["a", "b", "c.d", "e"]`.
pub(crate) fn split_dotted(s: &str) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for c in s.chars() {
        match quote {
            Some(q) => {
                if c == q {
                    quote = None;
                } else {
                    cur.push(c);
                }
            }
            None => match c {
                '"' | '\'' => quote = Some(c),
                '.' => {
                    parts.push(cur.trim().to_string());
                    cur.clear();
                }
                _ => cur.push(c),
            },
        }
    }
    parts.push(cur.trim().to_string());
    parts
}

/// Split `key = value` at the first `=` that is outside a quoted key.
pub(crate) fn split_assignment(text: &str) -> Option<(&str, &str)> {
    let mut quote: Option<char> = None;
    for (i, c) in text.char_indices() {
        match quote {
            Some(q) => {
                if c == q {
                    quote = None;
                }
            }
            None => match c {
                '"' | '\'' => quote = Some(c),
                '=' => return Some((text[..i].trim(), text[i + 1..].trim())),
                _ => {}
            },
        }
    }
    None
}

/// `"abc"` or `'abc'` to `abc`; anything else is `None`.
fn unquote(v: &str) -> Option<String> {
    let v = v.trim();
    for q in ['"', '\''] {
        if v.len() >= 2 && v.starts_with(q) && v.ends_with(q) {
            return Some(v[1..v.len() - 1].to_string());
        }
    }
    None
}

/// The `package` of an inline table value `{ .. }`, read at its top level.
fn inline_package(value: &str) -> Option<String> {
    let v = value.trim();
    let inner = v.strip_prefix('{')?.strip_suffix('}')?;
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut entry = String::new();
    let mut entries: Vec<String> = Vec::new();
    for c in inner.chars() {
        match quote {
            Some(q) => {
                entry.push(c);
                if c == q {
                    quote = None;
                }
            }
            None => match c {
                '"' | '\'' => {
                    quote = Some(c);
                    entry.push(c);
                }
                '[' | '{' => {
                    depth += 1;
                    entry.push(c);
                }
                ']' | '}' => {
                    depth -= 1;
                    entry.push(c);
                }
                ',' if depth == 0 => {
                    entries.push(std::mem::take(&mut entry));
                }
                _ => entry.push(c),
            },
        }
    }
    entries.push(entry);
    for e in entries {
        if let Some((k, val)) = split_assignment(&e) {
            if split_dotted(k) == ["package"] {
                return unquote(val);
            }
        }
    }
    None
}

/// What one dependency key declares in one table.
#[derive(Default)]
struct Dep {
    line: usize,
    package: Option<String>,
    workspace: bool,
}

const DEP_KINDS: &[&str] = &[
    "dependencies",
    "dev-dependencies",
    "build-dependencies",
    "dev_dependencies",
    "build_dependencies",
];

/// Where a path names a dependency table: first, or after `target.<cfg>` or
/// `workspace`.
fn dep_at(path: &[String]) -> Option<usize> {
    let at = match path.first()?.as_str() {
        "target" => 2,
        "workspace" => 1,
        _ => 0,
    };
    DEP_KINDS.contains(&path.get(at)?.as_str()).then_some(at)
}

/// Where the statements after a header belong.
enum Ctx {
    /// Not a dependency table.
    Other,
    /// A `dependencies`-like table: each key is a dependency.
    Deps,
    /// A `[dependencies.<name>]` table: the keys describe one dependency.
    DepTable(String),
}

fn context_of(header: &[String]) -> Ctx {
    let Some(i) = dep_at(header) else {
        return Ctx::Other;
    };
    match header.len() - i {
        1 => Ctx::Deps,
        2 => Ctx::DepTable(header[i + 1].clone()),
        _ => Ctx::Other,
    }
}

/// The dependencies a manifest declares, as `(key, Dep)` in order of first
/// appearance. `[workspace.dependencies]` of a root manifest reads the same way.
fn declared_deps(src: &str) -> Vec<(String, Dep)> {
    let mut deps: Vec<(String, Dep)> = Vec::new();
    let mut ctx = Ctx::Other;
    for st in statements(src) {
        let text = st.text.as_str();
        if text.starts_with('[') {
            let inner = text.trim_start_matches('[').trim_end_matches(']');
            ctx = if text.starts_with("[[") {
                Ctx::Other
            } else {
                context_of(&split_dotted(inner))
            };
            if let Ctx::DepTable(name) = &ctx {
                entry(&mut deps, name, st.line);
            }
            continue;
        }
        let Some((lhs, value)) = split_assignment(text) else {
            continue;
        };
        let path = split_dotted(lhs);
        match &ctx {
            Ctx::Other => {}
            Ctx::Deps => {
                let name = path[0].clone();
                let dep = entry(&mut deps, &name, st.line);
                match path.len() {
                    1 => dep.package = dep.package.take().or_else(|| inline_package(value)),
                    2 if path[1] == "package" => dep.package = unquote(value),
                    2 if path[1] == "workspace" => dep.workspace = value.trim() == "true",
                    _ => {}
                }
                if path.len() == 1 && inline_has_workspace(value) {
                    dep.workspace = true;
                }
            }
            Ctx::DepTable(name) => {
                let dep = entry(&mut deps, name, st.line);
                match path.as_slice() {
                    [k] if k == "package" => dep.package = unquote(value),
                    [k] if k == "workspace" => dep.workspace = value.trim() == "true",
                    _ => {}
                }
            }
        }
    }
    deps
}

fn inline_has_workspace(value: &str) -> bool {
    let v: String = value.chars().filter(|c| !c.is_whitespace()).collect();
    v.contains("workspace=true")
}

/// The record for `name`, created at `line` on first sight.
fn entry<'a>(deps: &'a mut Vec<(String, Dep)>, name: &str, line: usize) -> &'a mut Dep {
    if let Some(i) = deps.iter().position(|(n, _)| n == name) {
        return &mut deps[i].1;
    }
    deps.push((
        name.to_string(),
        Dep {
            line,
            ..Dep::default()
        },
    ));
    let last = deps.len() - 1;
    &mut deps[last].1
}

/// Whether `s` writes a character by its number, which could spell any name.
fn escapes(s: &str) -> bool {
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' && matches!(chars.next(), Some('u' | 'U')) {
            return true;
        }
    }
    false
}

/// The line of the first dependency declaration [`declared_deps`] would not
/// see as cargo does: one written with an escape, or a table of dependencies
/// given as a value or a dotted key instead of under its header.
fn unreadable(src: &str) -> Option<usize> {
    let mut header: Vec<String> = Vec::new();
    for st in statements(src) {
        let bad = if st.text.starts_with('[') {
            header = split_dotted(st.text.trim_matches(['[', ']']));
            escapes(&st.text)
        } else if let Some((key, value)) = split_assignment(&st.text) {
            let full = [header.clone(), split_dotted(key)].concat();
            let table = dep_at(&header).is_some();
            let holds_tables = matches!(full[0].as_str(), "target" | "workspace");
            escapes(key)
                || table && escapes(value)
                || !table
                    && (dep_at(&full).is_some() || holds_tables && value.contains("dependencies"))
        } else {
            false
        };
        if bad {
            return Some(st.line);
        }
    }
    None
}

fn readable(path: &Path, src: &str) -> Result<(), String> {
    match unreadable(src) {
        Some(line) => Err(format!(
            "{}:{line}: a dependency declaration this gate cannot read; write each under its own table, without escapes (G-BND-1)",
            path.display()
        )),
        None => Ok(()),
    }
}

/// Renames declared in the root `[workspace.dependencies]`: key to package.
fn workspace_renames(root_manifest: &Path) -> Result<BTreeMap<String, String>, String> {
    let mut map = BTreeMap::new();
    if !root_manifest.is_file() {
        return Ok(map);
    }
    let src = crate::files::read_text(root_manifest)?;
    readable(root_manifest, &src)?;
    for (name, dep) in declared_deps(&src) {
        if let Some(pkg) = dep.package {
            map.insert(name, pkg);
        }
    }
    Ok(map)
}

/// `serde_json` and `serde-json` name the same package for this check.
fn normal(name: &str) -> String {
    name.replace('_', "-").to_lowercase()
}

fn is_forbidden(package: &str) -> bool {
    FORBIDDEN_DEPS.iter().any(|f| normal(f) == normal(package))
}

fn scan_cargo_toml(
    root: &Path,
    path: &Path,
    renames: &BTreeMap<String, String>,
    out: &mut Vec<Finding>,
) -> Result<(), String> {
    let src = crate::files::read_text(path)?;
    readable(&relative(root, path), &src)?;
    for (name, dep) in declared_deps(&src) {
        let package = match (&dep.package, dep.workspace) {
            (Some(p), _) => p.clone(),
            (None, true) => renames.get(&name).cloned().unwrap_or_else(|| name.clone()),
            (None, false) => name.clone(),
        };
        if is_forbidden(&package) {
            out.push(Finding::ForbiddenDep {
                file: relative(root, path),
                line: dep.line,
                alias: (normal(&package) != normal(&name)).then(|| name.clone()),
                dep: package,
            });
        }
    }
    Ok(())
}

/// `path` relative to `root`, for a report that reads the same on every machine.
fn relative(root: &Path, path: &Path) -> PathBuf {
    path.strip_prefix(root).unwrap_or(path).to_path_buf()
}

/// Walk `dir` and every subdirectory for files with a forbidden extension.
fn scan_crate_dir(root: &Path, dir: &Path, out: &mut Vec<Finding>) -> Result<(), String> {
    crate::files::walk_files(dir, |path| {
        // By the end of the name: a file called `.json` has no extension.
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if let Some((_, ext)) = name.rsplit_once('.') {
            if FORBIDDEN_EXTS.contains(&ext.to_ascii_lowercase().as_str()) {
                out.push(Finding::ForbiddenFile {
                    file: relative(root, path),
                    ext: ext.to_string(),
                });
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_manifest_splits_into_its_statements() {
        let split = |src: &str| {
            statements(src)
                .iter()
                .map(|s| (s.line, s.text.clone()))
                .collect::<Vec<_>>()
        };
        for value in [
            "a = \"#[{\"",
            "a = '#[{'",
            "a = \"\\\"#[\"",
            "a = 'x\\'",
            "a = \"\"\"#[\"\"\"",
            "a = '''#{'''",
            "a = \"\"\"\n#[ \" \"\"\n\"\"\"",
            "a = '''\n' ''\n{'''",
            "a = [\n\"]\",\n]",
            "a = {\nb = [1]\n}",
            "a = \"\"",
            "a = ]",
        ] {
            let got = split(&format!("{value}\nk = 1"));
            let last = 2 + value.matches('\n').count();
            assert_eq!(
                got,
                [(1, value.to_string()), (last, "k = 1".into())],
                "{value:?}"
            );
        }
        assert_eq!(split("a = 1 # \"[\nk = 1")[0].1, "a = 1");
        assert_eq!(split("\n\nk = [\n1"), [(3, "k = [\n1".to_string())]);
        assert_eq!(
            split("a=]\nb=[\n]"),
            [(1, "a=]".into()), (2, "b=[\n]".into())]
        );
    }

    #[test]
    fn keys_and_values_are_told_apart_outside_quotes() {
        assert_eq!(split_assignment("\"a=b\" = c"), Some(("\"a=b\"", "c")));
        assert_eq!(split_assignment("'a=b'=c=d"), Some(("'a=b'", "c=d")));
        assert_eq!(split_assignment("\"a=b\""), None);
        assert_eq!(unquote(" 'x' "), Some("x".into()));
        assert_eq!(unquote("\"x\""), Some("x".into()));
        for bad in ["\"x", "x\"", "'x\"", "\"", "x"] {
            assert_eq!(unquote(bad), None, "{bad}");
        }
    }

    #[test]
    fn the_package_of_an_inline_table_is_read_at_its_top() {
        for v in [
            "{ package = 'p' }",
            "{ a = 1, package = \"p\" }",
            "{ a = \"},{\", package = 'p' }",
            "{ a = [1, 2], package = 'p' }",
            "{ a = { b = 1, c = 2 }, package = 'p' }",
        ] {
            assert_eq!(inline_package(v), Some("p".into()), "{v}");
        }
        for v in [
            "{ a = { b = 1, package = 'p' } }",
            "{ a = [ 1, package = 'p' ] }",
            "{ a = \", package = 'p'\" }",
            "'p'",
        ] {
            assert_eq!(inline_package(v), None, "{v}");
        }
    }

    #[test]
    fn a_dependency_is_found_however_its_package_is_written() {
        for (src, line) in [
            ("[dependencies]\njs.package = 'pyo3'", 2),
            ("[target.x.dependencies.js]\npackage = 'pyo3'", 1),
            ("[workspace.dependencies]\njs = { package = 'pyo3' }", 2),
            ("[dependencies]\njs = { path = \"{\", package = 'pyo3' }", 2),
        ] {
            let want = [("pyo3".to_string(), Some("js".to_string()), line)];
            assert_eq!(found(src), want, "{src}");
        }
        for src in [
            "[[bin]]\njson = 1",
            "[[dependencies]]\njson = 1",
            "[dependencies.a.b]\njson = 1",
            "[dependencies]\na.version = 'pyo3'",
            "[dependencies.a]\nversion = 'pyo3'",
            "[dependencies]\na = { m = { x = 1, package = 'pyo3', y = 2 } }",
        ] {
            assert!(found(src).is_empty(), "{src}");
        }
        let workspace = |src: &str| declared_deps(src)[0].1.workspace;
        for src in [
            "[dependencies]\na.workspace = true",
            "[dependencies]\na = { workspace = true }",
            "[dependencies.a]\nworkspace = true",
        ] {
            assert!(workspace(src), "{src}");
        }
        for src in [
            "[dependencies]\na.workspace = false",
            "[dependencies]\na = { workspace = false }",
            "[dependencies]\na = '1'",
            "[dependencies.a]\nworkspace = false",
            "[dependencies]\na.optional = true",
            "[dependencies.a]\noptional = true",
            "[dependencies]\na.version = 'workspace=true'",
        ] {
            assert!(!workspace(src), "{src}");
        }
    }

    #[test]
    fn what_the_reader_would_miss_is_refused() {
        for src in [
            "[\"a\\u0062\"]",
            "[dependencies]\n\"a\\u0062\" = 1",
            "[dependencies]\na = \"\\U0062\"",
            "[x]\n\"a\\u0062\" = 1",
            "[target]\nx = { dependencies = {} }",
            "[workspace]\ndependencies.a = '1'",
            "x = 1\ndependencies = {}",
            "[target.x]\ndependencies = {}",
        ] {
            assert!(unreadable(src).is_some(), "{src}");
        }
        for src in [
            "[x]\na = \"\\u0062\"",
            "[x]\na = 'dependencies'",
            "[dependencies]\na = '1'",
            "[dependencies]\na = \"\\\\\"",
            "[workspace]\nmembers = []",
        ] {
            assert_eq!(unreadable(src), None, "{src}");
        }
    }

    #[test]
    fn findings_come_in_one_order() {
        let dep = |file: &str, line| Finding::ForbiddenDep {
            file: file.into(),
            line,
            dep: "d".into(),
            alias: None,
        };
        let file = |f: &str| Finding::ForbiddenFile {
            file: f.into(),
            ext: "py".into(),
        };
        let want = [
            Finding::MissingCrate { path: "a".into() },
            Finding::MissingCrate { path: "b".into() },
            Finding::UnlistedCrate { path: "a".into() },
            Finding::PlannedButPresent { path: "a".into() },
            Finding::UnlistedCrate { path: "b".into() },
            dep("a", 1),
            dep("a", 2),
            dep("b", 1),
            file("a"),
            file("b"),
        ];
        let mut got: Vec<Finding> = want.iter().rev().cloned().collect();
        got.sort_by_key(key);
        assert_eq!(got, want);
    }

    #[test]
    fn only_the_block_under_crates_names_crates() {
        let doc = "### 3.2 x\nAllowed at the edge:\n`om-e`, `om-e`, `om-x y`, `x`.\n\
                   ### 3.3 y\n    om-prose\n```\n  crates/\n    om-a  d\n\n  native/\n    om-no\n```\n\
                   ```\n  crates/\n    om-later\n```\n";
        let layout = read_layout(doc).unwrap();
        assert_eq!(layout.listed, ["crates/om-a"]);
        assert_eq!(layout.edge, ["crates/om-e"]);
    }

    fn found(src: &str) -> Vec<(String, Option<String>, usize)> {
        let mut v = Vec::new();
        for (name, dep) in declared_deps(src) {
            let pkg = match (&dep.package, dep.workspace) {
                (Some(p), _) => p.clone(),
                _ => name.clone(),
            };
            if is_forbidden(&pkg) {
                v.push((pkg, (pkg_alias(&name, &dep)), dep.line));
            }
        }
        v
    }

    fn pkg_alias(name: &str, dep: &Dep) -> Option<String> {
        dep.package
            .as_ref()
            .filter(|p| normal(p) != normal(name))
            .map(|_| name.to_string())
    }

    #[test]
    fn split_dotted_honours_quotes() {
        assert_eq!(
            split_dotted("target.'cfg(unix)'.dependencies"),
            ["target", "cfg(unix)", "dependencies"]
        );
        assert_eq!(
            split_dotted("dependencies.\"a.b\""),
            ["dependencies", "a.b"]
        );
    }

    #[test]
    fn comments_and_strings_are_not_dependencies() {
        let src = "[package]\ndescription = \"no serde_json here\" # serde_json\n\n[dependencies]\n# serde_json = \"1\"\nserde = \"1\"\n\n[features]\njson = []\n\n[package.metadata]\nserde_json = 1\n";
        assert!(found(src).is_empty(), "{:?}", found(src));
    }

    #[test]
    fn a_multi_line_inline_table_keeps_its_package() {
        let src = "[dependencies]\njs = {\n  version = \"1\",\n  package = \"serde_json\",\n}\n";
        assert_eq!(
            found(src),
            vec![("serde_json".to_string(), Some("js".to_string()), 2)]
        );
    }

    #[test]
    fn package_in_a_dependency_table_is_a_rename() {
        let src = "[dependencies.js]\nversion = \"1\"\npackage = \"pyo3\"\n";
        assert_eq!(
            found(src),
            vec![("pyo3".to_string(), Some("js".to_string()), 1)]
        );
    }

    #[test]
    fn a_key_renamed_away_from_a_forbidden_name_is_not_that_package() {
        let src = "[dependencies]\njson = { package = \"serde\", version = \"1\" }\n";
        assert!(found(src).is_empty());
    }

    #[test]
    fn hyphen_and_underscore_are_the_same_package() {
        assert!(is_forbidden("simd_json"));
        assert!(is_forbidden("serde-json"));
        assert!(!is_forbidden("serde"));
    }

    #[test]
    fn a_layout_is_read_from_the_document() {
        let doc = "### 3.2 The model boundary\n\nAllowed at the edge, decoded once:\n\n- JSON in `om-server`.\n- `config.json` in `om-discover`.\n\nOutside the boundary entirely: `om-bench`.\n\n### 3.3 Repository layout\n\n```text\nRepo/\n  crates/\n    om-ir                typed IR\n    om-server            edge\n    om-discover          edge\n  native/rt/             engine\n  schema/                FlatBuffers\n```\n";
        let layout = read_layout(doc).unwrap();
        assert_eq!(
            layout.listed,
            [
                "crates/om-ir",
                "crates/om-server",
                "crates/om-discover",
                "native/rt"
            ]
        );
        assert_eq!(layout.edge, ["crates/om-server", "crates/om-discover"]);
        assert_eq!(layout.inside(), ["crates/om-ir", "native/rt"]);
    }

    #[test]
    fn a_document_with_no_edge_or_no_crates_is_refused_by_section() {
        let no_edge = "### 3.2 The model boundary\n\nNothing here.\n\n### 3.3 Repository layout\n\n```text\nRepo/\n  crates/\n    om-ir  typed\n```\n";
        assert!(read_layout(no_edge).unwrap_err().contains("§3.2"));
        let no_crates =
            "### 3.2 x\n\nAllowed at the edge: `om-server`.\n\n### 3.3 y\n\n```text\nRepo/\n```\n";
        assert!(read_layout(no_crates).unwrap_err().contains("§3.3"));
        assert!(read_layout("no sections").unwrap_err().contains("§3.3"));
    }
}
