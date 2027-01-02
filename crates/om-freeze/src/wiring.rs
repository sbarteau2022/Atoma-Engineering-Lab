//! G-WIRE: work on main is connected to something that runs, or ONE_MIND.md
//! §8.7 says why it is not yet and what is owed.
//!
//! Provenance: written in this repository after the owner's standing order
//! of 2026-12-17 that every implementation pushed to main is wired in, not
//! only merged. No source file is carried.
//!
//! Two mechanical rules, read from the §8.7 table (`| Item | Kind | State |
//! Owed |`):
//!
//! 1. Every workspace crate is reached, through `[dependencies]` (not dev or
//!    build dependencies), from a crate whose row has kind `entry` (the
//!    served binary), or has a row of its own with kind `tool` (a program
//!    that is not the served path, such as this one) or kind `crate` (built,
//!    not connected, with what is owed).
//! 2. Every file module declared at the top of a crate's `lib.rs` has a
//!    caller in code that is not a test, outside the module's own files, or
//!    has a row with kind `module`. A caller counts only from crates on the
//!    same path: the crates reached from the entries for a crate on the
//!    served path, the tool's crates for a crate reached only from a tool.
//!    Callers are `krate::m`, `krate::{.. m ..}`, a name that `lib.rs`
//!    re-exports from `m`, and inside the crate `crate::m`, `super::m`, bare
//!    `m::` and the re-exported names through `crate::`. A caller counts
//!    only from a live file: a crate root (`lib.rs` less its re-exports, a
//!    binary) or a module that is itself called, found to a fixed point, so
//!    modules that call only each other are not wired. A `pub` or
//!    `pub(crate)` method that a module adds, in an `impl` block, to a type it
//!    does not declare counts by its own name: `.name(` or `::name(` is a caller of that module.
//!
//! A row is stale, and a finding, when what it lists is now connected: the
//! table then says something that is no longer true. Rows of kind `flag`
//! record a switch on the served path that is off by default; they are not
//! checked mechanically.
//!
//! Limits: `native/` (C++ and Metal) is not scanned; the check reads text,
//! so a caller that only a macro writes, an `as` rename of a crate, or a
//! `#[path]` module is not seen. The only binary read is `src/main.rs`;
//! `src/bin/` is not.

use crate::boundary::{split_assignment, split_dotted, statements};
use crate::files::{cells, is_separator};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};

/// One G-WIRE finding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Finding {
    /// A crate that no entry reaches and §8.7 does not list.
    UnreachedCrate { krate: String },
    /// A module with no caller on its path that §8.7 does not list.
    UncalledModule { krate: String, module: String },
    /// A §8.7 row whose item is now connected.
    StaleRow { item: String, kind: String },
    /// A §8.7 row naming a crate or module that does not exist.
    UnknownItem { item: String, kind: String },
}

impl fmt::Display for Finding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Finding::UnreachedCrate { krate } => write!(
                f,
                "crate {krate} is not reached from an entry crate and has no §8.7 row: \
                 call it from the served path, or add a `crate` row saying what is owed"
            ),
            Finding::UncalledModule { krate, module } => write!(
                f,
                "module {krate}::{module} has no caller outside tests on its path: \
                 call it, or add a `module` row to §8.7 saying what is owed"
            ),
            Finding::StaleRow { item, kind } => write!(
                f,
                "§8.7 row {item} ({kind}) is stale: it is connected now, remove the row"
            ),
            Finding::UnknownItem { item, kind } => write!(
                f,
                "§8.7 row {item} ({kind}) names no crate or module in the workspace"
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    Entry,
    Tool,
    Crate,
    Module,
    Flag,
}

impl Kind {
    fn parse(cell: &str) -> Option<Kind> {
        Some(match cell {
            "entry" => Kind::Entry,
            "tool" => Kind::Tool,
            "crate" => Kind::Crate,
            "module" => Kind::Module,
            "flag" => Kind::Flag,
            _ => return None,
        })
    }
    fn word(self) -> &'static str {
        match self {
            Kind::Entry => "entry",
            Kind::Tool => "tool",
            Kind::Crate => "crate",
            Kind::Module => "module",
            Kind::Flag => "flag",
        }
    }
}

/// A row of the §8.7 table.
#[derive(Debug, Clone)]
struct Row {
    item: String,
    kind: Kind,
}

/// A workspace crate as read from disk.
#[derive(Debug, Clone)]
pub struct CrateSrc {
    /// Package name, `om-x`.
    pub name: String,
    /// Workspace crates named under `[dependencies]`.
    pub deps: BTreeSet<String>,
    /// Top-level file modules of `lib.rs` that are not under `#[cfg(test)]`.
    pub modules: Vec<String>,
    /// `lib.rs` with comments, literals and test items blanked; empty when
    /// the crate has no library.
    pub lib: String,
    /// Every non-test source file of the crate reached from `lib.rs` or
    /// `main.rs`, by path relative to the crate's `src`, blanked.
    pub files: BTreeMap<PathBuf, String>,
}

/// Read the workspace at `root` and run G-WIRE against ONE_MIND.md.
pub fn check_wiring(root: &Path) -> Result<Vec<Finding>, String> {
    let doc_path = root.join(crate::DOCUMENT);
    let doc = crate::files::read_text(&doc_path)?;
    let crates = read_workspace(root)?;
    check_wiring_with(&doc, &crates)
}

/// G-WIRE over crates already read.
pub fn check_wiring_with(doc: &str, crates: &[CrateSrc]) -> Result<Vec<Finding>, String> {
    let rows = read_rows(&section_8_7(doc)?)?;
    let by_name: BTreeMap<&str, &CrateSrc> = crates.iter().map(|c| (c.name.as_str(), c)).collect();
    let mut found = Vec::new();

    let mut entries = Vec::new();
    let mut tools = Vec::new();
    let mut crate_rows = BTreeSet::new();
    let mut module_rows = BTreeSet::new();
    for row in &rows {
        match row.kind {
            Kind::Entry | Kind::Tool | Kind::Crate => {
                if !by_name.contains_key(row.item.as_str()) {
                    found.push(Finding::UnknownItem {
                        item: row.item.clone(),
                        kind: row.kind.word().into(),
                    });
                    continue;
                }
                match row.kind {
                    Kind::Entry => entries.push(row.item.clone()),
                    Kind::Tool => tools.push(row.item.clone()),
                    _ => {
                        crate_rows.insert(row.item.clone());
                    }
                }
            }
            Kind::Module => {
                let known = row.item.split_once("::").is_some_and(|(k, m)| {
                    by_name
                        .get(k)
                        .is_some_and(|c| c.modules.iter().any(|x| x == m))
                });
                if known {
                    module_rows.insert(row.item.clone());
                } else {
                    found.push(Finding::UnknownItem {
                        item: row.item.clone(),
                        kind: "module".into(),
                    });
                }
            }
            Kind::Flag => {}
        }
    }
    if entries.is_empty() {
        return Err("§8.7 has no row of kind `entry`".into());
    }

    let served = closure(&entries, &by_name);
    let tool_closures: Vec<(String, BTreeSet<String>)> = tools
        .iter()
        .map(|t| (t.clone(), closure(std::slice::from_ref(t), &by_name)))
        .collect();

    // Rule 1.
    for c in crates {
        let listed = crate_rows.contains(&c.name);
        let reached = served.contains(&c.name);
        let is_tool = tools.contains(&c.name);
        if reached && listed {
            found.push(Finding::StaleRow {
                item: c.name.clone(),
                kind: "crate".into(),
            });
        } else if !reached && !listed && !is_tool {
            found.push(Finding::UnreachedCrate {
                krate: c.name.clone(),
            });
        }
    }

    // Rule 2. A module is called when a file outside it calls it and that
    // file is live: a crate root (`lib.rs` less its re-exports, a binary) or
    // a module already found called. Found to a fixed point, so modules that
    // only call each other, with no live caller, stay uncalled.
    let mut scopes: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    for c in crates {
        let scope: BTreeSet<String> = if served.contains(&c.name) {
            served.clone()
        } else {
            let mut s = BTreeSet::new();
            for (_, cl) in tool_closures.iter().filter(|(_, cl)| cl.contains(&c.name)) {
                s.extend(cl.iter().cloned());
            }
            if s.is_empty() {
                continue; // a `crate` row covers it, or rule 1 already found it
            }
            s
        };
        scopes.insert(c.name.as_str(), scope);
    }
    let mut live: BTreeSet<(String, String)> = BTreeSet::new();
    loop {
        let mut grew = false;
        for c in crates {
            let Some(scope) = scopes.get(c.name.as_str()) else {
                continue;
            };
            for m in &c.modules {
                let key = (c.name.clone(), m.clone());
                if !live.contains(&key) && module_called(c, m, scope, &by_name, &live) {
                    live.insert(key);
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }
    for c in crates {
        if !scopes.contains_key(c.name.as_str()) {
            continue;
        }
        for m in &c.modules {
            let item = format!("{}::{m}", c.name);
            let called = live.contains(&(c.name.clone(), m.clone()));
            let listed = module_rows.contains(&item);
            if called && listed {
                found.push(Finding::StaleRow {
                    item,
                    kind: "module".into(),
                });
            } else if !called && !listed {
                found.push(Finding::UncalledModule {
                    krate: c.name.clone(),
                    module: m.clone(),
                });
            }
        }
    }
    Ok(found)
}

fn closure(start: &[String], by_name: &BTreeMap<&str, &CrateSrc>) -> BTreeSet<String> {
    let mut seen = BTreeSet::new();
    let mut stack: Vec<String> = start.to_vec();
    while let Some(n) = stack.pop() {
        if !seen.insert(n.clone()) {
            continue;
        }
        if let Some(c) = by_name.get(n.as_str()) {
            stack.extend(c.deps.iter().cloned());
        }
    }
    seen
}

fn ident(name: &str) -> String {
    name.replace('-', "_")
}

fn module_called(
    c: &CrateSrc,
    m: &str,
    scope: &BTreeSet<String>,
    by_name: &BTreeMap<&str, &CrateSrc>,
    live: &BTreeSet<(String, String)>,
) -> bool {
    let me = ident(&c.name);
    let names = reexported_names(c, m);
    let methods = extension_methods(c, m);
    // `m` is not live while it is asked about, so its own files are not read.
    for other in scope {
        let Some(oc) = by_name.get(other.as_str()) else {
            continue;
        };
        let inside = oc.name == c.name;
        let dead = |p: &Path| {
            owner(oc, p).is_some_and(|o| !live.contains(&(oc.name.clone(), o.to_string())))
        };
        for (path, text) in &oc.files {
            if dead(path) {
                continue;
            }
            if methods.iter().any(|n| method_call(text, n)) {
                return true;
            }
        }
        for (path, text) in &oc.files {
            if dead(path) {
                continue;
            }
            if inside {
                let is_lib = path == Path::new("lib.rs");
                let t = if is_lib {
                    drop_reexports(text)
                } else {
                    text.clone()
                };
                if path_use(&t, "crate", m)
                    || path_use(&t, "super", m)
                    || (is_lib && path_use(&t, "self", m))
                    || bare_use(&t, m)
                    || names.iter().any(|n| path_use(&t, "crate", n))
                    || (!is_lib && names.iter().any(|n| path_use(&t, "super", n)))
                {
                    return true;
                }
                // A binary of the same crate names the library by its crate name.
                if !is_lib
                    && (path_use(text, &me, m) || names.iter().any(|n| path_use(text, &me, n)))
                {
                    return true;
                }
            } else if path_use(text, &me, m) || names.iter().any(|n| path_use(text, &me, n)) {
                return true;
            }
        }
    }
    false
}

/// The top-level module of crate `c` that file `p` (relative to `src/`)
/// belongs to; `None` for a crate root (`lib.rs`, a binary).
fn owner<'a>(c: &'a CrateSrc, p: &Path) -> Option<&'a str> {
    let first = p.components().next()?.as_os_str().to_str()?;
    let stem = first.strip_suffix(".rs").unwrap_or(first);
    c.modules.iter().map(String::as_str).find(|m| *m == stem)
}

/// `head::name` or `head::{.. name ..}` with word boundaries.
fn path_use(text: &str, head: &str, name: &str) -> bool {
    let b = text.as_bytes();
    let pat = format!("{head}::");
    let mut from = 0;
    while let Some(i) = text[from..].find(&pat) {
        let at = from + i;
        from = at + pat.len();
        if at > 0 && is_word(b[at - 1]) {
            continue;
        }
        if at > 1 && b[at - 1] == b':' && b[at - 2] == b':' {
            continue; // `x::crate::` is not a path head
        }
        let rest = &text[at + pat.len()..];
        if starts_with_word(rest, name) {
            return true;
        }
        if rest.starts_with('{') {
            if let Some(end) = matching(rest, b'{', b'}') {
                if group_has(&rest[1..end], name) {
                    return true;
                }
            }
        }
    }
    false
}

/// `name` at the start of a path segment inside a `{ .. }` group.
fn group_has(group: &str, name: &str) -> bool {
    let b = group.as_bytes();
    let mut from = 0;
    while let Some(i) = group[from..].find(name) {
        let at = from + i;
        from = at + 1;
        let before = group[..at].trim_end();
        let ok_before = before.is_empty() || before.ends_with('{') || before.ends_with(',');
        let end = at + name.len();
        let ok_after = end >= b.len() || !is_word(b[end]);
        if ok_before && ok_after {
            return true;
        }
    }
    false
}

/// `m::` not preceded by a word byte or `::`.
fn bare_use(text: &str, m: &str) -> bool {
    let b = text.as_bytes();
    let pat = format!("{m}::");
    let mut from = 0;
    while let Some(i) = text[from..].find(&pat) {
        let at = from + i;
        from = at + 1;
        if at > 0 && (is_word(b[at - 1]) || b[at - 1] == b':') {
            continue;
        }
        return true;
    }
    false
}

fn starts_with_word(rest: &str, name: &str) -> bool {
    rest.starts_with(name) && rest.as_bytes().get(name.len()).is_none_or(|&c| !is_word(c))
}

fn is_word(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// Index of the byte closing the bracket that opens `s`.
fn matching(s: &str, open: u8, close: u8) -> Option<usize> {
    let mut depth = 0usize;
    for (i, &c) in s.as_bytes().iter().enumerate() {
        if c == open {
            depth += 1;
        } else if c == close {
            depth = depth.checked_sub(1)?;
            if depth == 0 {
                return Some(i);
            }
        }
    }
    None
}

/// `lib.rs` without its `pub use` and `pub(..) use` statements.
fn drop_reexports(lib: &str) -> String {
    let mut out = String::with_capacity(lib.len());
    let mut rest = lib;
    loop {
        let next = ["pub use ", "pub(crate) use ", "pub(super) use "]
            .iter()
            .filter_map(|p| rest.find(p))
            .min();
        let Some(i) = next else {
            out.push_str(rest);
            return out;
        };
        out.push_str(&rest[..i]);
        match rest[i..].find(';') {
            Some(j) => rest = &rest[i + j + 1..],
            None => return out,
        }
    }
}

/// Names `lib.rs` re-exports from module `m`.
fn reexported_names(c: &CrateSrc, m: &str) -> Vec<String> {
    let mut names = Vec::new();
    let lib = &c.lib;
    let mut from = 0;
    while let Some(i) = lib[from..].find("pub use ") {
        let at = from + i + "pub use ".len();
        let Some(j) = lib[at..].find(';') else {
            break;
        };
        let stmt = lib[at..at + j].trim();
        from = at + j;
        let path = stmt
            .strip_prefix("self::")
            .or_else(|| stmt.strip_prefix("crate::"))
            .unwrap_or(stmt);
        let Some(tail) = path.strip_prefix(m).and_then(|t| t.strip_prefix("::")) else {
            continue;
        };
        if tail.trim() == "*" {
            names.extend(public_items(c, m));
            continue;
        }
        names.extend(leaf_names(tail));
    }
    names.sort();
    names.dedup();
    names
}

/// The names a use tree binds: the last segment of each path, or its `as`.
fn leaf_names(tree: &str) -> Vec<String> {
    let mut out = Vec::new();
    let flat: String = tree
        .chars()
        .map(|c| if c == '{' || c == '}' { ',' } else { c })
        .collect();
    for part in flat.split(',') {
        let part = part.trim();
        let name = match part.split_once(" as ") {
            Some((_, alias)) => alias.trim(),
            None => part.rsplit("::").next().unwrap_or(part).trim(),
        };
        if !name.is_empty() && name != "*" && name != "self" && name.bytes().all(is_word) {
            out.push(name.to_string());
        }
    }
    out
}

/// Methods shown outside module `m` that it adds, in `impl` blocks, to a type
/// that `m` does not declare. Their callers name the method, not the module.
fn extension_methods(c: &CrateSrc, m: &str) -> Vec<String> {
    let declared = public_items(c, m);
    let mut out = Vec::new();
    for (path, text) in &c.files {
        if !(path == Path::new(&format!("{m}.rs")) || path.starts_with(m)) {
            continue;
        }
        let b = text.as_bytes();
        let mut from = 0;
        while let Some(i) = text[from..].find("impl") {
            let at = from + i;
            from = at + 4;
            if (at > 0 && is_word(b[at - 1])) || b.get(at + 4).is_some_and(|&x| is_word(x)) {
                continue;
            }
            let Some(open) = text[at..].find('{').map(|j| at + j) else {
                break;
            };
            if text[at..open].contains(';') {
                continue;
            }
            let header = &text[at + 4..open];
            let target = header.rsplit(" for ").next().unwrap_or(header);
            let target = target.split('<').next().unwrap_or(target).trim();
            let ty = target.rsplit("::").next().unwrap_or(target).trim();
            let Some(close) = matching(&text[open..], b'{', b'}').map(|j| open + j) else {
                break;
            };
            if !ty.is_empty() && !declared.iter().any(|d| d == ty) {
                let body = &text[open..close];
                let shown = ["pub fn ", "pub(crate) fn "];
                for after in shown.iter().flat_map(|head| body.split(head).skip(1)) {
                    let name: String = after
                        .bytes()
                        .take_while(|&x| is_word(x))
                        .map(char::from)
                        .collect();
                    if !name.is_empty() {
                        out.push(name);
                    }
                }
            }
            from = close;
        }
    }
    out
}

/// `.name(` or `::name(`, with a word boundary after the name.
fn method_call(text: &str, name: &str) -> bool {
    for head in [".", "::"] {
        let pat = format!("{head}{name}");
        let mut from = 0;
        while let Some(i) = text[from..].find(&pat) {
            let end = from + i + pat.len();
            from = end;
            let rest = text[end..].trim_start();
            if rest.starts_with('(') || rest.starts_with("::<") {
                return true;
            }
        }
    }
    false
}

/// `pub` items declared in module `m`'s own file.
fn public_items(c: &CrateSrc, m: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (path, text) in &c.files {
        if path != Path::new(&format!("{m}.rs")) && path != Path::new(&format!("{m}/mod.rs")) {
            continue;
        }
        for kw in [
            "pub fn ",
            "pub struct ",
            "pub enum ",
            "pub trait ",
            "pub const ",
            "pub static ",
            "pub type ",
            "pub mod ",
            "pub union ",
        ] {
            let mut from = 0;
            while let Some(i) = text[from..].find(kw) {
                let at = from + i + kw.len();
                from = at;
                let name: String = text[at..]
                    .bytes()
                    .take_while(|&b| is_word(b))
                    .map(char::from)
                    .collect();
                if !name.is_empty() {
                    out.push(name);
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------- reading

fn section_8_7(doc: &str) -> Result<String, String> {
    let lines = crate::files::section(doc, "### 8.7")?;
    let lines = lines.ok_or("ONE_MIND.md has no §8.7 heading (the wiring ledger)")?;
    crate::files::table(&lines, "§8.7")?;
    Ok(crate::files::text_of(&lines))
}

fn read_rows(section: &str) -> Result<Vec<Row>, String> {
    let mut rows = Vec::new();
    let mut in_table = false;
    let mut saw_sep = false;
    let mut ended = false;
    let mut seen = BTreeSet::new();
    for (idx, raw) in section.lines().enumerate() {
        let line = raw.trim();
        let n = idx + 1;
        if !in_table {
            if cells(line).is_some_and(|c| c.first() == Some(&"Item")) {
                let c = cells(line).unwrap_or_default();
                if c != ["Item", "Kind", "State", "Owed"] {
                    return Err(format!(
                        "§8.7 table header must be `| Item | Kind | State | Owed |`: {line}"
                    ));
                }
                in_table = true;
            }
            continue;
        }
        if !line.starts_with('|') {
            ended = true;
            continue;
        }
        if ended {
            return Err(format!("§8.7 row {n} stands after the table ended: {line}"));
        }
        let c = cells(line)
            .ok_or_else(|| format!("§8.7 row {n} cannot be read (no closing '|'): {line}"))?;
        if c.len() != 4 {
            return Err(format!(
                "§8.7 row {n} cannot be read (expected 4 columns, got {}): {line}",
                c.len()
            ));
        }
        if !saw_sep {
            if is_separator(&c) {
                saw_sep = true;
                continue;
            }
            return Err("§8.7 table has no separator row".into());
        }
        let item = c[0].trim_matches('`').to_string();
        let kind = Kind::parse(c[1]).ok_or_else(|| {
            format!(
                "§8.7 row {n}: kind {:?} is not entry, tool, crate, module or flag",
                c[1]
            )
        })?;
        if item.is_empty() || c[2].is_empty() {
            return Err(format!("§8.7 row {n}: item and state must not be empty"));
        }
        if matches!(kind, Kind::Crate | Kind::Module | Kind::Flag) && c[3].is_empty() {
            return Err(format!(
                "§8.7 row {n}: a {} row must say what is owed",
                kind.word()
            ));
        }
        if !seen.insert((item.clone(), kind)) {
            return Err(format!("§8.7 lists {item} ({}) twice", kind.word()));
        }
        rows.push(Row { item, kind });
    }
    if !in_table {
        return Err("§8.7 has no wiring table (header `| Item | Kind | State | Owed |`)".into());
    }
    Ok(rows)
}

/// Read every member of the workspace at `root`.
pub fn read_workspace(root: &Path) -> Result<Vec<CrateSrc>, String> {
    let manifest = root.join("Cargo.toml");
    let text = crate::files::read_text(&manifest)?;
    let members = workspace_members(&text)?;
    let mut tomls = Vec::new();
    for m in &members {
        let p = root.join(m).join("Cargo.toml");
        let t = crate::files::read_text(&p)?;
        let name = package_name(&t).ok_or_else(|| format!("{}: no package name", p.display()))?;
        tomls.push((root.join(m), name, t));
    }
    let names: BTreeSet<String> = tomls.iter().map(|(_, n, _)| n.clone()).collect();
    let manifests: BTreeMap<String, Manifest> = tomls
        .iter()
        .map(|(_, n, t)| (n.clone(), read_manifest(t, &names)))
        .collect();
    let mut links = runtime_deps(&manifests);
    let mut out = Vec::new();
    for (dir, name, _) in tomls {
        let deps = links.remove(&name).unwrap_or_default();
        let src = dir.join("src");
        let mut files = BTreeMap::new();
        let mut modules = Vec::new();
        let mut lib = String::new();
        for top in ["lib.rs", "main.rs"] {
            let p = src.join(top);
            if !p.is_file() {
                continue;
            }
            let text = clean(&crate::files::read_text(&p)?);
            let decls = mod_decls(&text);
            if top == "lib.rs" {
                modules = decls.clone();
                lib = text.clone();
            }
            files.insert(PathBuf::from(top), text);
            walk(&src, Path::new(""), &decls, &mut files)?;
        }
        out.push(CrateSrc {
            name,
            deps,
            modules,
            lib,
            files,
        });
    }
    strip_unused_macros(&mut out);
    Ok(out)
}

/// Add the files of `decls`, declared by a file whose children live in
/// `src/dir`, and their children.
fn walk(
    src: &Path,
    dir: &Path,
    decls: &[String],
    files: &mut BTreeMap<PathBuf, String>,
) -> Result<(), String> {
    for d in decls {
        let flat = dir.join(format!("{d}.rs"));
        let nested = dir.join(d).join("mod.rs");
        let rel = if src.join(&flat).is_file() {
            flat
        } else if src.join(&nested).is_file() {
            nested
        } else {
            continue; // `#[path]` or an inline module: not followed
        };
        if files.contains_key(&rel) {
            continue;
        }
        let text = clean(&crate::files::read_text(&src.join(&rel))?);
        let kids = mod_decls(&text);
        files.insert(rel, text);
        walk(src, &dir.join(d), &kids, files)?;
    }
    Ok(())
}

fn workspace_members(toml: &str) -> Result<Vec<String>, String> {
    let mut header = String::new();
    for st in statements(toml) {
        if st.text.starts_with('[') {
            header = st.text;
        } else if let Some(("members", list)) = split_assignment(&st.text) {
            if header == "[workspace]" {
                let list = list.strip_prefix('[').and_then(|l| l.strip_suffix(']'));
                return Ok(list
                    .ok_or("members is not a list")?
                    .split(',')
                    .map(|s| s.trim().trim_matches(['"', '\'']).to_string())
                    .filter(|s| !s.is_empty())
                    .collect());
            }
        }
    }
    Err("root Cargo.toml has no workspace members".into())
}

fn package_name(toml: &str) -> Option<String> {
    let mut in_pkg = false;
    for line in toml.lines() {
        let l = line.trim();
        if l.starts_with('[') {
            in_pkg = l == "[package]";
            continue;
        }
        if in_pkg {
            if let Some(v) = l.strip_prefix("name") {
                let v = v.trim_start().strip_prefix('=')?.trim();
                return Some(v.trim_matches('"').to_string());
            }
        }
    }
    None
}

/// What one manifest says of its workspace dependencies and its features.
#[derive(Default)]
struct Manifest {
    /// Workspace crates under `[dependencies]` and `[target.*.dependencies]`:
    /// whether optional, and the features asked of each.
    deps: BTreeMap<String, (bool, Vec<String>)>,
    features: BTreeMap<String, Vec<String>>,
}

/// The strings of an array, or of one value.
fn strings(value: &str) -> impl Iterator<Item = String> + '_ {
    value
        .split(['"', '\''])
        .skip(1)
        .step_by(2)
        .map(str::to_string)
}

fn read_manifest(toml: &str, names: &BTreeSet<String>) -> Manifest {
    let mut header: Vec<String> = Vec::new();
    let mut out = Manifest::default();
    for st in statements(toml) {
        let (full, value) = if st.text.starts_with('[') {
            header = split_dotted(st.text.trim_matches(['[', ']']));
            (header.clone(), String::new())
        } else if let Some((key, value)) = split_assignment(&st.text) {
            let path = split_dotted(key);
            let value: String = value.split_whitespace().collect();
            ([header.clone(), path].concat(), value)
        } else {
            continue;
        };
        if full.len() == 2 && full[0] == "features" {
            out.features
                .insert(full[1].clone(), strings(&value).collect());
        }
        let at = match full.first().map(String::as_str) {
            Some("dependencies") => 1,
            Some("target") if full.get(2).is_some_and(|k| k == "dependencies") => 3,
            _ => continue,
        };
        let Some(name) = full.get(at).filter(|n| names.contains(*n)) else {
            continue;
        };
        let (optional, asked) = out.deps.entry(name.clone()).or_default();
        match full.get(at + 1).map(String::as_str) {
            Some("optional") => *optional |= value == "true",
            Some("features") => asked.extend(strings(&value)),
            _ => {
                *optional |= value.contains("optional=true");
                let list = ["{features=[", ",features=["]
                    .iter()
                    .find_map(|k| value.split_once(k));
                if let Some((_, list)) = list {
                    asked.extend(strings(list.split(']').next().unwrap_or(list)));
                }
            }
        }
    }
    out
}

/// The workspace crates each member links when every member is built with its
/// default features and whatever its users ask of it: an optional one only
/// when a feature turns it on.
fn runtime_deps(manifests: &BTreeMap<String, Manifest>) -> BTreeMap<String, BTreeSet<String>> {
    let mut on: BTreeMap<&str, BTreeSet<String>> = manifests
        .keys()
        .map(|n| (n.as_str(), BTreeSet::from(["default".to_string()])))
        .collect();
    loop {
        let mut grew: Vec<(String, String)> = Vec::new();
        let mut links = BTreeMap::new();
        for (name, m) in manifests {
            // Features of this crate, and the dependencies they name.
            let mut turned = BTreeSet::new();
            let mut stack: Vec<String> = on[name.as_str()].iter().cloned().collect();
            let mut seen = BTreeSet::new();
            while let Some(item) = stack.pop() {
                if !seen.insert(item.clone()) {
                    continue;
                }
                stack.extend(m.features.get(&item).cloned().unwrap_or_default());
                let plain = item.trim_start_matches("dep:");
                match plain.split_once('/') {
                    Some((dep, feature)) => {
                        let weak = dep.ends_with('?');
                        let dep = dep.trim_end_matches('?');
                        if !weak {
                            turned.insert(dep.to_string());
                        }
                        grew.push((dep.to_string(), feature.to_string()));
                    }
                    None => {
                        turned.insert(plain.to_string());
                    }
                }
            }
            let linked: BTreeSet<String> = m
                .deps
                .iter()
                .filter(|(d, (optional, _))| !optional || turned.contains(*d))
                .map(|(d, _)| d.clone())
                .collect();
            for d in &linked {
                grew.extend(m.deps[d].1.iter().map(|f| (d.clone(), f.clone())));
            }
            links.insert(name.clone(), linked);
        }
        let mut changed = false;
        for (krate, feature) in grew {
            if let Some(set) = on.get_mut(krate.as_str()) {
                changed |= set.insert(feature);
            }
        }
        if !changed {
            return links;
        }
    }
}

/// Blank the body of each `macro_rules!` that nothing compiled calls: one is
/// called from outside every macro body, or from the body of a called one.
fn strip_unused_macros(crates: &mut [CrateSrc]) {
    // Name, and the body as (crate, file, start, end).
    let mut defs: Vec<(String, usize, PathBuf, usize, usize)> = Vec::new();
    for (krate, c) in crates.iter().enumerate() {
        for (path, text) in &c.files {
            let mut from = 0;
            while let Some(i) = text[from..].find("macro_rules!") {
                from += i + "macro_rules!".len();
                let rest = text[from..].trim_start();
                let name: String = rest.chars().take_while(|c| is_word(*c as u8)).collect();
                let Some(open) = text[from..].find(['{', '(', '[']).map(|j| from + j) else {
                    break;
                };
                let (a, z) = match text.as_bytes()[open] {
                    b'{' => (b'{', b'}'),
                    b'(' => (b'(', b')'),
                    _ => (b'[', b']'),
                };
                let end = matching(&text[open..], a, z).map_or(text.len(), |j| open + j);
                defs.push((name, krate, path.clone(), open + 1, end.max(open + 1)));
            }
        }
    }
    let blank = |text: &mut String, start: usize, end: usize| {
        let gone: String = text[start..end]
            .bytes()
            .map(|c| if c == b'\n' { '\n' } else { ' ' })
            .collect();
        text.replace_range(start..end, &gone);
    };
    let mut outside: Vec<BTreeMap<PathBuf, String>> =
        crates.iter().map(|c| c.files.clone()).collect();
    for (_, krate, path, start, end) in &defs {
        if let Some(text) = outside[*krate].get_mut(path) {
            blank(text, *start, *end);
        }
    }
    let calls = |text: &str, name: &str| {
        text.match_indices(&format!("{name}!"))
            .any(|(i, _)| i == 0 || !is_word(text.as_bytes()[i - 1]))
    };
    let mut live: BTreeSet<&str> = BTreeSet::new();
    let mut texts: Vec<&str> = outside
        .iter()
        .flat_map(|c| c.values().map(String::as_str))
        .collect();
    while let Some(text) = texts.pop() {
        for (name, krate, path, start, end) in &defs {
            if !live.contains(name.as_str()) && calls(text, name) {
                live.insert(name);
                texts.extend(crates[*krate].files.get(path).map(|t| &t[*start..*end]));
            }
        }
    }
    let dead: Vec<_> = defs
        .iter()
        .filter(|d| !live.contains(d.0.as_str()))
        .collect();
    for (_, krate, path, start, end) in dead {
        if let Some(text) = crates[*krate].files.get_mut(path) {
            blank(text, *start, *end);
        }
    }
}

/// `mod name;` declarations at depth 0 of a cleaned file.
fn mod_decls(text: &str) -> Vec<String> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'{' => depth += 1,
            b'}' => depth -= 1,
            b'm' if depth == 0
                && text[i..].starts_with("mod ")
                && (i == 0 || !is_word(b[i - 1])) =>
            {
                let rest = &text[i + 4..];
                let name: String = rest
                    .trim_start()
                    .bytes()
                    .take_while(|&c| is_word(c))
                    .map(char::from)
                    .collect();
                let after = rest.trim_start()[name.len()..].trim_start();
                if !name.is_empty() && after.starts_with(';') {
                    out.push(name);
                }
            }
            _ => {}
        }
        i += 1;
    }
    out
}

// ---------------------------------------------------------------- lexing

/// Blank comments and the insides of string and char literals, then blank
/// every item no build without tests compiles. Newlines stay, so offsets stay.
pub fn clean(src: &str) -> String {
    strip_cfg_test(&crate::files::blank(src, true, true))
}

/// The value of a `cfg` predicate in a build without tests, when the text
/// alone decides it.
fn cfg_value(predicate: &str) -> Option<bool> {
    let p = predicate.trim();
    match p {
        "test" | "false" => return Some(false),
        "true" => return Some(true),
        _ => {}
    }
    let (head, rest) = p.split_once('(')?;
    let mut parts = Vec::new();
    let (mut depth, mut from) = (0i32, 0);
    let rest = rest.strip_suffix(')')?;
    for (i, c) in rest.bytes().enumerate() {
        match c {
            b'(' => depth += 1,
            b')' => depth -= 1,
            b',' if depth == 0 => {
                parts.push(&rest[from..i]);
                from = i + 1;
            }
            _ => {}
        }
    }
    parts.push(&rest[from..]);
    let values: Vec<_> = parts
        .iter()
        .filter(|p| !p.trim().is_empty())
        .map(|p| cfg_value(p))
        .collect();
    // `any` holds with one true part, `all` fails with one false part.
    let decides = match head.trim() {
        "any" => true,
        "all" => false,
        "not" => return values.first().copied()?.map(|v| !v),
        _ => return None,
    };
    if values.contains(&Some(decides)) {
        Some(decides)
    } else {
        values
            .iter()
            .all(|v| *v == Some(!decides))
            .then_some(!decides)
    }
}

/// `text` with every item no build without tests compiles blanked: under
/// `#[test]`, `#[bench]` or a `cfg` that is false, and the whole block or file
/// that holds such a `#![cfg(..)]`.
fn strip_cfg_test(text: &str) -> String {
    let mut out = text.as_bytes().to_vec();
    let b = text.as_bytes();
    let mut from = 0;
    while let Some(i) = text[from..].find('#') {
        let at = from + i;
        from = at + 1;
        let inner = b.get(at + 1) == Some(&b'!');
        let open = at + 1 + usize::from(inner);
        if b.get(open) != Some(&b'[') {
            continue;
        }
        let Some(close) = matching(&text[open..], b'[', b']').map(|j| open + j) else {
            continue;
        };
        let attr = text[open + 1..close].trim();
        let test = !inner && matches!(attr, "test" | "bench");
        let off = attr
            .strip_prefix("cfg")
            .map(str::trim_start)
            .and_then(|a| a.strip_prefix('(')?.strip_suffix(')'))
            .is_some_and(|p| cfg_value(p) == Some(false));
        if !test && !off {
            continue;
        }
        let (start, end) = if inner {
            enclosing(b, at)
        } else {
            (at, item_end(text, close + 1))
        };
        for c in &mut out[start..end] {
            if *c != b'\n' {
                *c = b' ';
            }
        }
        from = end.max(at + 1);
    }
    String::from_utf8(out).unwrap_or_default()
}

/// The inside of the braces that hold byte `at`, or the whole text.
fn enclosing(b: &[u8], at: usize) -> (usize, usize) {
    let mut depth = 0usize;
    let start = b[..at]
        .iter()
        .rposition(|&c| {
            depth += usize::from(c == b'}');
            let opens = c == b'{' && depth == 0;
            depth -= usize::from(c == b'{' && !opens);
            opens
        })
        .map_or(0, |i| i + 1);
    let mut depth = 0usize;
    let end = b[at..]
        .iter()
        .position(|&c| {
            depth += usize::from(c == b'{');
            let closes = c == b'}' && depth == 0;
            depth -= usize::from(c == b'}' && !closes);
            closes
        })
        .map_or(b.len(), |i| at + i);
    (start, end)
}

/// Where the item that follows an attribute at `from` ends: past its `;` or
/// `{ .. }` outside brackets. A field, a variant or a match arm ends at its
/// `,`, or before the bracket that holds it.
fn item_end(text: &str, from: usize) -> usize {
    let b = text.as_bytes();
    let mut j = from;
    // Further attributes.
    loop {
        while j < b.len() && b[j].is_ascii_whitespace() {
            j += 1;
        }
        if !text[j..].starts_with("#[") {
            break;
        }
        match matching(&text[j + 1..], b'[', b']') {
            Some(k) => j += k + 2,
            None => break,
        }
    }
    let word = |s: &str| s.len() - s.trim_start_matches(|c: char| is_word(c as u8)).len();
    let mut head = &text[j..];
    if &head[..word(head)] == "pub" {
        head = head[3..].trim_start();
        if head.starts_with('(') {
            head = matching(head, b'(', b')').map_or("", |k| head[k + 1..].trim_start());
        }
    }
    let item = [
        "async",
        "const",
        "enum",
        "extern",
        "fn",
        "impl",
        "let",
        "macro_rules",
        "mod",
        "static",
        "struct",
        "trait",
        "type",
        "union",
        "unsafe",
        "use",
    ]
    .contains(&&head[..word(head)]);
    let (mut depth, mut angle) = (0usize, 0usize);
    // Past the `=>` of a match arm a `<` compares, unless `::` is before it.
    let mut arm = false;
    for k in j..b.len() {
        match b[k] {
            b'(' | b'[' => depth += 1,
            b')' | b']' | b'}' if depth == 0 => return k,
            b')' | b']' => depth -= 1,
            b'<' if !arm || b[k - 1] == b':' => angle += 1,
            b'>' if depth == 0 && k > 0 && b[k - 1] == b'=' => (arm, angle) = (true, 0),
            b'>' if k > 0 && b[k - 1] != b'-' && b[k - 1] != b'=' => {
                angle = angle.saturating_sub(1)
            }
            b';' if depth == 0 => return k + 1,
            b',' if depth == 0 && angle == 0 && !item => return k + 1,
            b'{' if depth == 0 => {
                return matching(&text[k..], b'{', b'}').map_or(b.len(), |m| k + m + 1);
            }
            _ => {}
        }
    }
    b.len()
}

#[cfg(test)]
mod tables {
    use super::*;

    /// What `clean` keeps: `gone` names are blanked, `kept` names stay.
    #[test]
    fn what_no_build_compiles_is_blanked_and_no_more() {
        let cases: &[(&str, &str, &str)] = &[
            ("#[cfg(test)]\nfn a() { b(); }\nfn keep() {}", "a b", "keep"),
            ("#[cfg(false)] use a; use keep;", "a", "keep"),
            ("#[cfg(not(test))] fn keep() {}", "", "keep"),
            ("#[cfg(test)]", "test", ""),
            (
                "#[cfg(test)]\n#[derive(X)]\nstruct A; struct Keep;",
                "A X",
                "Keep",
            ),
            ("#[derive(Debug)] struct Keep;", "", "Keep Debug"),
            // A field or a variant ends at its comma, or at its holder.
            ("struct S { #[cfg(test)] a: T, keep: U }", "a T", "keep U"),
            (
                "struct S { #[cfg(test)] a: T }\nfn keep() {}",
                "a T",
                "keep",
            ),
            ("struct S(#[cfg(test)] A, Keep);", "A", "Keep"),
            (
                "struct S { #[cfg(test)] a: M<K, V>, keep: u8 }",
                "a M K V",
                "keep",
            ),
            (
                "struct S { #[cfg(test)] a: fn(X) -> Y, keep: u8 }",
                "a X Y",
                "keep",
            ),
            (
                "struct S { #[cfg(test)] a: Box<dyn F() -> (A, B)>, keep: u8 }",
                "a A B",
                "keep",
            ),
            (
                "match x { #[cfg(test)] A => b, K => keep, }",
                "A b",
                "K keep",
            ),
            (
                "match x { #[cfg(test)] A if a < b => c < d, K => keep, }",
                "A a b c d",
                "K keep",
            ),
            (
                "match x { #[cfg(test)] A => c::<D, E>(), K => keep, }",
                "A c D E",
                "K keep",
            ),
            (
                "struct S { #[cfg(test)] pub a: T, keep: U }",
                "a T",
                "keep U",
            ),
            (
                "struct S { #[cfg(test)] pub(crate) a: T, keep: U }",
                "a T",
                "keep U",
            ),
            // An item does not end at a comma of its `where` clause.
            (
                "#[cfg(test)] fn f<A>() where A: B, A: C { z(); }\nfn keep() {}",
                "B C z",
                "keep",
            ),
            (
                "#[cfg(test)] pub fn f<A>() where A: B, A: C { z(); }\nfn keep() {}",
                "B C z",
                "keep",
            ),
            (
                "#[cfg(test)] pub(in a::b) fn f<A>() where A: B, A: C { z(); }\nfn keep() {}",
                "B C z",
                "keep",
            ),
            (
                "#[cfg(test)] impl<A> S<A> where A: B, A: C { fn z() {} }\nfn keep() {}",
                "B C z",
                "keep",
            ),
            // `;`, `,` and `{` inside brackets end nothing.
            ("#[cfg(test)] const A: [u8; N] = M; keep", "A N M", "keep"),
            ("#[cfg(test)] static A: (B, C) = M; keep", "A B C M", "keep"),
            (
                "#[cfg(test)] fn a(x: [u8; { N }]) { z(); } keep",
                "a N z",
                "keep",
            ),
            // The whole block or file of an inner attribute.
            (
                "mod m { fn h() { i(); } #![cfg(test)] fn t() { u(); } } fn keep() {}",
                "h i t u",
                "keep",
            ),
            (
                "fn keep() {} mod m { mod n {} #![cfg(test)] mod o {} } mod keep2 {}",
                "n o",
                "keep keep2",
            ),
            ("fn a() {}\n#![cfg(test)]\nfn b() {}", "a b", ""),
            ("#![allow(x)]\nfn keep() {}", "", "allow keep"),
            (
                "#[test] fn t() {} #[bench] fn b() {} fn keep() {}",
                "t b",
                "keep",
            ),
        ];
        for (src, gone, kept) in cases {
            let out = clean(src);
            assert_eq!(out.len(), src.len(), "{src}");
            let has = |w: &str| out.split(|c: char| !is_word(c as u8)).any(|x| x == w);
            for w in gone.split_whitespace() {
                assert!(!has(w), "{w} is left in {out:?} from {src:?}");
            }
            for w in kept.split_whitespace() {
                assert!(has(w), "{w} is gone from {out:?} from {src:?}");
            }
        }
    }

    #[test]
    fn a_cfg_is_decided_only_when_its_words_decide_it() {
        let cases = [
            ("test", Some(false)),
            ("false", Some(false)),
            ("true", Some(true)),
            ("unix", None),
            ("feature = \"x\"", None),
            ("not(test)", Some(true)),
            ("not(true)", Some(false)),
            ("not(unix)", None),
            ("not()", None),
            ("all(unix, test)", Some(false)),
            ("all(unix, true)", None),
            ("all(true, not(test))", Some(true)),
            ("any(test, false)", Some(false)),
            ("any(test,)", Some(false)),
            ("any(test, unix)", None),
            ("any(unix, true)", Some(true)),
            ("any(all(a, test), true)", Some(true)),
            ("all(any(a, b), test)", Some(false)),
            ("any(all(test, a), b)", None),
            ("any(x(a, true), test)", None),
            ("xor(test)", None),
            ("all(test", None),
            ("all(x(a, test, b), unix)", None),
        ];
        for (predicate, value) in cases {
            assert_eq!(cfg_value(predicate), value, "{predicate}");
        }
    }

    #[test]
    fn a_path_head_names_a_module_only_where_it_is_one() {
        let used = [
            "crate::m",
            "x; crate::m::f()",
            "<crate::m::T>",
            "crate::{m}",
            "crate::{a, m::B}",
            "crate::{a::{b}, m}",
            "crate::{ m }",
        ];
        let unused = [
            "crate::mm",
            "crate::m_",
            "xcrate::m",
            "x::crate::m",
            "crate::{am}",
            "crate::{a::m}",
            "crate::{mm}",
            "crate::{a} m",
            "crate::{",
        ];
        for t in used {
            assert!(path_use(t, "crate", "m"), "{t}");
        }
        for t in unused {
            assert!(!path_use(t, "crate", "m"), "{t}");
        }
        // One colon before the head is no path.
        assert!(path_use(" :crate::m", "crate", "m"));
        assert!(path_use(":crate::m", "crate", "m"));
        assert!(path_use(":: crate::m", "crate", "m"));
        for t in ["m::f()", " m::f", "(m::A)"] {
            assert!(bare_use(t, "m"), "{t}");
        }
        for t in ["am::f", "a::m::f", "_m::f", "m.f"] {
            assert!(!bare_use(t, "m"), "{t}");
        }
        for t in ["x.f()", "x.f ()", "T::f::<u8>()", "x.f\n(1)"] {
            assert!(method_call(t, "f"), "{t}");
        }
        for t in ["x.ff()", "x.f", "f()", "x.f + 1", "T::f::B"] {
            assert!(!method_call(t, "f"), "{t}");
        }
    }

    #[test]
    fn a_use_tree_binds_its_leaves() {
        assert_eq!(
            leaf_names("{a, b as c, d::e, f::{self, g}, *, h::*}"),
            ["a", "c", "e", "g"]
        );
        assert_eq!(leaf_names("x as _"), ["_"]);
        assert_eq!(leaf_names("a b"), Vec::<String>::new());
        assert_eq!(
            drop_reexports("a; pub use m::b; c; pub(crate) use m::d; e; pub(super) use m::f; g"),
            "a;  c;  e;  g"
        );
        assert_eq!(drop_reexports("a; pub use m::b"), "a; ");
    }

    fn library(name: &str, deps: &[&str], files: &[(&str, &str)]) -> CrateSrc {
        let files: BTreeMap<PathBuf, String> = files
            .iter()
            .map(|(p, t)| (PathBuf::from(p), clean(t)))
            .collect();
        let lib = files.get(Path::new("lib.rs")).cloned().unwrap_or_default();
        CrateSrc {
            name: name.into(),
            deps: deps.iter().map(|d| d.to_string()).collect(),
            modules: mod_decls(&lib),
            lib,
            files,
        }
    }

    fn uncalled(files: &[(&str, &str)], app: &str) -> Vec<String> {
        let doc = "### 8.7 w\n\n| Item | Kind | State | Owed |\n|---|---|---|---|\n\
                   | `app` | entry | s | |\n";
        let crates = [
            library("app", &["a-b"], &[("main.rs", app)]),
            library("a-b", &[], files),
        ];
        let found = check_wiring_with(doc, &crates).unwrap();
        found
            .into_iter()
            .map(|f| match f {
                Finding::UncalledModule { module, .. } => module,
                other => panic!("{other}"),
            })
            .collect()
    }

    /// Module `m` of crate `a-b`: what calls it, and what only looks like it.
    #[test]
    fn a_module_is_called_only_by_running_code_outside_it() {
        const M: (&str, &str) = ("m.rs", "pub fn go() { crate::m::go() }\n");
        // (lib.rs, main of the entry crate, whether `m` is called)
        let cases = [
            ("mod m;", "", false),
            ("mod m;\nfn f() { crate::m::go() }", "", true),
            ("mod m;\nfn f() { super::m::go() }", "", true),
            ("mod m;\nfn f() { self::m::go() }", "", true),
            ("mod m;\nfn f() { m::go() }", "", true),
            ("mod m;\npub use m::go;", "", false),
            ("mod m;\npub use m::go;", "fn f() { a_b::go() }", true),
            ("mod m;\npub use self::m::go;", "fn f() { a_b::go() }", true),
            (
                "mod m;\npub use crate::m::go as run;",
                "fn f() { a_b::run() }",
                true,
            ),
            ("mod m;\npub use m::*;", "fn f() { a_b::go() }", true),
            ("mod m;\npub use m::{go};", "fn f() { a_b::go() }", true),
            ("mod m;", "fn f() { a_b::m::go() }", true),
            ("mod m;", "fn f() { other::m::go() }", false),
            ("mod m;\npub use m::go;\nfn f() { crate::go() }", "", true),
            // `super` from the library root names nothing of this crate.
            ("mod m;\npub use m::go;\nfn f() { super::go() }", "", false),
        ];
        for (lib, app, called) in cases {
            let got = uncalled(&[("lib.rs", lib), M], app);
            assert_eq!(got.is_empty(), called, "{lib} | {app}");
        }
        // A sibling that is called reaches a name `m` shows through `super`.
        let near = ("n.rs", "pub fn f() { super::go() }");
        let lib = (
            "lib.rs",
            "mod m;\nmod n;\npub use m::go;\nfn x() { n::f() }",
        );
        assert!(uncalled(&[lib, M, near], "").is_empty());
        // A sibling counts once it is itself called, and a method that `m`
        // adds to another's type counts by its name.
        let other = ("n.rs", "pub fn f() { super::m::go() }");
        let lib = ("lib.rs", "mod m;\nmod n;");
        assert_eq!(uncalled(&[lib, M, other], ""), ["m", "n"]);
        assert!(uncalled(&[lib, M, other], "fn f() { a_b::n::f() }").is_empty());
        let adds = (
            "m.rs",
            "pub struct Own; impl Own { pub fn own(&self) {} }\n\
             impl<T> Trait for x::Their<T> { pub fn added(&self) {} pub fn more() {} \
             pub(crate) fn inner(&self) {} }",
        );
        let lib = ("lib.rs", "mod m;");
        // Words that only hold `impl` open no block.
        let words = (
            "m.rs",
            "simpl T { pub fn bad(&self) {} }\nimpls U { pub fn worse() {} }",
        );
        for app in ["fn f(t: T) { t.bad() }", "fn f() { U::worse() }"] {
            assert_eq!(
                uncalled(&[("lib.rs", "mod m;"), words], app),
                ["m"],
                "{app}"
            );
        }
        for (app, called) in [
            ("fn f(t: T) { t.added() }", true),
            ("fn f() { T::more() }", true),
            ("fn f(t: T) { t.inner() }", true),
            ("fn f(t: T) { t.own() }", false),
        ] {
            let got = uncalled(&[lib, adds], app);
            assert_eq!(got.is_empty(), called, "{app}");
        }
    }

    #[test]
    fn the_names_a_module_shows() {
        let text = "pub fn a() {} pub struct B; pub enum C {} pub trait D {} pub const E: u8 = 0;\
                    pub static F: u8 = 0; pub type G = u8; pub mod h {} pub union I {} fn j() {}";
        let c = library("x", &[], &[("lib.rs", "mod m;"), ("m.rs", text)]);
        let mut got = public_items(&c, "m");
        got.sort();
        assert_eq!(got, ["B", "C", "D", "E", "F", "G", "I", "a", "h"]);
        let nested = library(
            "x",
            &[],
            &[("m/mod.rs", "pub fn a() {}"), ("m/k.rs", "pub fn k() {}")],
        );
        assert_eq!(public_items(&nested, "m"), ["a"]);
    }

    #[test]
    fn a_wiring_table_is_read_whole_or_refused() {
        let table =
            |rows: &str| format!("| Item | Kind | State | Owed |\n|---|---|---|---|\n{rows}");
        let ok = table("| `a` | entry | s | |\n| b | tool | s | |\n\ntext\n");
        assert_eq!(read_rows(&ok).unwrap().len(), 2);
        for (rows, says) in [
            ("| a | entry | s |\n", "4 columns"),
            ("| a | nothing | s | o |\n", "kind"),
            ("| a | entry | s | o\n", "closing"),
            ("| | entry | s | o |\n", "empty"),
            ("| a | entry | | o |\n", "empty"),
            ("| a | crate | s | |\n", "a crate row must say"),
            ("| a | module | s | |\n", "a module row must say"),
            ("| a | flag | s | |\n", "a flag row must say"),
            ("| a | tool | s | |\n| a | tool | s | |\n", "a (tool) twice"),
            (
                "| a | entry | s | |\n\n| b | tool | s | |\n",
                "after the table",
            ),
        ] {
            let Err(e) = read_rows(&table(rows)) else {
                panic!("{rows}")
            };
            assert!(e.contains(says), "{rows}: {e}");
        }
        // Lines are counted from 1 in the section.
        let e = read_rows(&table("| a |\n")).err().unwrap();
        assert!(e.contains("row 3 "), "{e}");
        assert!(read_rows("| Item | Kind |\n")
            .err()
            .unwrap()
            .contains("header"));
        assert!(read_rows("none").err().unwrap().contains("no wiring table"));
        let bare = "| Item | Kind | State | Owed |\n| a | entry | s | |\n";
        assert!(read_rows(bare).err().unwrap().contains("separator"));
    }

    #[test]
    fn a_crate_links_what_its_tables_and_features_turn_on() {
        let names: BTreeSet<String> = ["a", "b", "c", "d", "e"].map(String::from).into();
        let links = |root: &str| {
            let dep = |t: &str| read_manifest(t, &names);
            let manifests: BTreeMap<String, Manifest> = [
                ("a", dep(root)),
                ("b", dep("[features]\nf = [\"dep:c\"]\n[dependencies]\nc = { path = \"c\", optional = true }\n")),
                ("c", Manifest::default()),
                ("d", Manifest::default()),
                ("e", Manifest::default()),
            ]
            .map(|(n, m)| (n.to_string(), m))
            .into();
            let links = runtime_deps(&manifests);
            let of = |n: &str| links[n].iter().cloned().collect::<Vec<_>>().join(" ");
            format!("{}|{}", of("a"), of("b"))
        };
        let cases = [
            ("[dependencies]\nb.path = \"b\"\n", "b|"),
            ("[dev-dependencies]\nb.path = \"b\"\n", "|"),
            ("[dependencies]\nzz = \"1\"\n", "|"),
            ("[target.'cfg(unix)'.dependencies]\nb = \"1\"\n", "b|"),
            ("[target.'cfg(unix)'.dev-dependencies]\nb = \"1\"\n", "|"),
            ("[dependencies]\nd = { optional = true }\n", "|"),
            ("[dependencies]\nd.optional = true\n", "|"),
            ("[dependencies.d]\noptional = true\n", "|"),
            ("[dependencies.d]\noptional = false\n", "d|"),
            ("[dependencies]\nd = { optional = true }\n[features]\ndefault = [\"d\"]\n", "d|"),
            ("[dependencies]\nd = { optional = true }\n[features]\ndefault = [\"x\"]\nx = [\"dep:d\"]\n", "d|"),
            ("[dependencies]\nd = { optional = true }\n[features]\ndefault = [\"d/f\"]\n", "d|"),
            ("[dependencies]\nd = { optional = true }\n[features]\ndefault = [\"d?/f\"]\n", "|"),
            ("[dependencies]\nd = { optional = true }\n[features]\nother = [\"d\"]\n", "|"),
            ("[dependencies]\nb = { features = [\"f\"] }\n", "b|c"),
            ("[dependencies]\nb = { path = \"b\", features = [\"f\"] }\n", "b|c"),
            ("[dependencies.b]\nfeatures = [\"f\"]\n", "b|c"),
            ("[dependencies]\nb.features = [\"f\"]\n", "b|c"),
            ("[dependencies]\nb = \"1\"\n[features]\ndefault = [\"b/f\"]\n", "b|c"),
        ];
        for (root, want) in cases {
            assert_eq!(links(root), want, "{root}");
        }
    }

    #[test]
    fn a_macro_nobody_calls_names_nothing() {
        let run = |text: &str| {
            let mut crates = [library("x", &[], &[("lib.rs", text)])];
            strip_unused_macros(&mut crates);
            crates[0].files[Path::new("lib.rs")].clone()
        };
        for (open, close) in [("{", "}"), ("(", ")"), ("[", "]")] {
            let def = format!("macro_rules! u {open} () => {{ gone() }} {close}");
            assert!(!run(&def).contains("gone"), "{def}");
            assert!(
                !run(&format!("{def} fn f() {{ xu!() }}")).contains("gone"),
                "{def}"
            );
            let called = format!("{def} fn f() {{ u!() }}");
            assert!(run(&called).contains("gone"), "{called}");
            assert!(run(&format!("u!();\n{def}")).contains("gone"), "{def}");
        }
        // A call from a macro that is itself called counts; one from itself
        // or from a macro nobody calls does not.
        let chain = "macro_rules! a { () => { b!() } }\nmacro_rules! b { () => { kept() } }\n";
        assert!(run(&format!("{chain}a!();")).contains("kept"));
        assert!(!run(chain).contains("kept"));
        assert!(!run("macro_rules! s { () => { s!(); gone() } }").contains("gone"));
        assert_eq!(run("macro_rules! x"), "macro_rules! x");
        // The body goes and its brackets stay.
        assert_eq!(run("macro_rules! u {ab}"), "macro_rules! u {  }");
        assert!(run("macro_rules! a {\n gone\n}").lines().count() == 3);
    }

    /// What is left after the item, to the byte.
    #[test]
    fn an_item_ends_exactly_where_it_does() {
        for (text, rest) in [
            ("fn a() { b(); c } x", " x"),
            ("use a; x", " x"),
            (" #[a] #[b(c)] x: T, y", " y"),
            // The item starts on the byte after the attribute.
            ("#[a]{ b; c } x", " x"),
            ("#[doc(a, b)] f: T, y", " y"),
            ("pub(crate) fn f<A>() where A: B, A: C {} x", " x"),
            ("x: T }", "}"),
            ("x: M<K, V>, y", " y"),
            ("x: M<fn() -> A, B>, y", " y"),
            ("x: fn() -> A, y", " y"),
            ("> a, y", " y"),
            ("-> a, y", " y"),
        ] {
            assert_eq!(&text[item_end(text, 0)..], rest, "{text}");
        }
    }

    #[test]
    fn an_inner_cfg_blanks_the_inside_of_its_braces_alone() {
        let text = "mod a { #![cfg(test)] fn f() { x() } y } keep {}";
        let inside = " ".repeat(" #![cfg(test)] fn f() { x() } y ".len());
        assert_eq!(clean(text), format!("mod a {{{inside}}} keep {{}}"));
        let after = "{ fn f() {} mod a { #![cfg(test)] } k }";
        let inside = " ".repeat(" #![cfg(test)] ".len());
        assert_eq!(
            clean(after),
            format!("{{ fn f() {{}} mod a {{{inside}}} k }}")
        );
    }

    #[test]
    fn only_outer_mod_lines_declare_files() {
        let text =
            "mod a; pub mod b ; mod c {} mod d { mod e; } xmod f; mod ; mod g;\nfn h() {} mod i;";
        assert_eq!(mod_decls(text), ["a", "b", "g", "i"]);
    }

    #[test]
    fn a_finding_names_what_to_do() {
        let stale = Finding::StaleRow {
            item: "x".into(),
            kind: Kind::Flag.word().into(),
        };
        assert!(stale.to_string().contains("x (flag) is stale"));
        let words = ["entry", "tool", "crate", "module", "flag"];
        for w in words {
            assert_eq!(Kind::parse(w).map(Kind::word), Some(w));
        }
    }
}
