//! The workspace's crates, read from its `Cargo.toml` files by a strict
//! line reader (R22 card section 22, D4; packet CODE-2): the members, each
//! package's name, its targets (each target is a crate of its own) and the
//! names its code may use for other crates (the extern prelude).
//!
//! Provenance: written in this repository, packet CODE-2, 2026-12-19; no
//! source carried. No TOML crate: the lab's lock has none, and the subset
//! these manifests write is small.
//!
//! # The subset read, and nothing else
//!
//! Lines are read one at a time. A line is blank, a comment (`#` to the end
//! of the line, also after a value), a table header `[a.b-c]` or an array of
//! tables header `[[a]]` (bare keys joined by `.`; a quoted key in a header,
//! as in `[target.'cfg(unix)'.dependencies]`, is refused), or `key = value`
//! with a bare or dotted key. A value is a basic string `".."` with no
//! backslash, a literal string `'..'`, `true`, `false`, a decimal integer,
//! an array `[v, ..]` (trailing comma allowed; it may continue over lines,
//! with comments between its values) or an inline table `{ k = v, .. }` on
//! one line. Anything else is refused with the file, the line and what was
//! not understood. A key given twice in one table is refused.
//!
//! # What is taken from it
//!
//! - The root manifest: `[workspace] members`, a list of directories (a
//!   glob is refused). A `[package]` in the root manifest is a member too,
//!   listed or not, and then `[workspace]` or its `members` may be absent.
//! - Each member: `[package] name`, `build`, `autobins`, `autotests`,
//!   `autoexamples`, `autobenches`; `[lib] name, path`; `[[bin]]`,
//!   `[[test]]`, `[[example]]`, `[[bench]]` `name, path`; and the keys of
//!   `[dependencies]`, `[dev-dependencies]`, `[build-dependencies]` with
//!   their `path`, a `[dependencies.NAME]` table read as `NAME = { .. }`
//!   (a deeper header such as `[dependencies.NAME.features]` is refused).
//!   Other keys, `package` among them, are read for their
//!   syntax and not used; `workspace = true` and a dotted dependency key are
//!   refused.
//!
//! Targets follow cargo's rules, applied to the manifest's file list (not
//! the disk): the library at `src/lib.rs` unless `[lib] path` says
//! otherwise; binaries at `src/main.rs` and `src/bin/*.rs` (or
//! `src/bin/*/main.rs`); tests, examples and benches at `tests/`,
//! `examples/`, `benches/` likewise; a build script at `build.rs` or
//! `build`. An explicit target replaces an inferred one of the same name or
//! path.
//!
//! The extern prelude of a target: every normal dependency and every dev
//! dependency (the configuration is not evaluated, D9, so `#[cfg(test)]`
//! code inside a library sees its dev dependencies), the package's own
//! library for any target but the library, and the build dependencies for
//! the build script alone (which sees nothing else). A dependency with a
//! `path` that names a workspace member is that member's library; any other
//! dependency is outside the workspace.

use crate::bounds::MAX_DEPTH;
use crate::code_link::TargetKind;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// A manifest the reader refused, or a workspace that does not hold
/// together: the file, the line (0 when no line is meant) and what.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestError {
    pub file: String,
    pub line: u32,
    pub what: String,
}

impl fmt::Display for ManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line == 0 {
            write!(f, "{}: {}", self.file, self.what)
        } else {
            write!(f, "{}:{}: {}", self.file, self.line, self.what)
        }
    }
}

impl std::error::Error for ManifestError {}

/// A value of the subset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Str(String),
    Bool(bool),
    Int(i64),
    Array(Vec<Value>),
    Table(Vec<(String, Value)>),
}

/// One table of a manifest: its header (empty for the keys before the
/// first header), whether it is an `[[array]]` element, its line, and its
/// keys in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Table {
    pub header: String,
    pub array: bool,
    pub line: u32,
    pub entries: Vec<(String, Value, u32)>,
}

impl Table {
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.entries.iter().find(|e| e.0 == key).map(|e| &e.1)
    }
}

struct Lexer<'a> {
    file: &'a str,
    lines: Vec<&'a str>,
    line: usize,
    rest: &'a str,
}

impl<'a> Lexer<'a> {
    fn fail(&self, what: impl Into<String>) -> ManifestError {
        ManifestError {
            file: self.file.to_string(),
            line: u32::try_from(self.line + 1).unwrap_or(u32::MAX),
            what: what.into(),
        }
    }

    /// Skips spaces and tabs, and a comment to the end of the line.
    fn skip_inline(&mut self) {
        self.rest = self.rest.trim_start_matches([' ', '\t']);
        if self.rest.starts_with('#') {
            self.rest = "";
        }
    }

    /// Inside an array: skips blanks, comments and line ends.
    fn skip_across_lines(&mut self) -> Result<(), ManifestError> {
        loop {
            self.skip_inline();
            if !self.rest.is_empty() {
                return Ok(());
            }
            self.line += 1;
            match self.lines.get(self.line) {
                Some(l) => self.rest = l,
                None => return Err(self.fail("the file ends inside an array")),
            }
        }
    }

    fn key(&mut self) -> Result<String, ManifestError> {
        let end = self
            .rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.'))
            .unwrap_or(self.rest.len());
        let key = &self.rest[..end];
        if key.is_empty() || key.starts_with('.') || key.ends_with('.') || key.contains("..") {
            return Err(self.fail(format!("a key this reader does not know: {:?}", self.rest)));
        }
        self.rest = &self.rest[end..];
        Ok(key.to_string())
    }

    /// Reads one value inside `outer` arrays and tables.
    fn value(&mut self, multiline: bool, outer: usize) -> Result<Value, ManifestError> {
        let r = self.rest;
        if let Some(body) = r.strip_prefix('"') {
            let end = body
                .find('"')
                .ok_or_else(|| self.fail("a string is not closed on its line"))?;
            let s = &body[..end];
            if s.contains('\\') {
                return Err(self.fail("a string with a backslash escape is not read"));
            }
            self.rest = &body[end + 1..];
            return Ok(Value::Str(s.to_string()));
        }
        if let Some(body) = r.strip_prefix('\'') {
            let end = body
                .find('\'')
                .ok_or_else(|| self.fail("a literal string is not closed on its line"))?;
            self.rest = &body[end + 1..];
            return Ok(Value::Str(body[..end].to_string()));
        }
        for (word, v) in [("true", true), ("false", false)] {
            if let Some(after) = r.strip_prefix(word) {
                if !after.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_') {
                    self.rest = after;
                    return Ok(Value::Bool(v));
                }
            }
        }
        if r.starts_with(|c: char| c.is_ascii_digit()) {
            let end = r.find(|c: char| !c.is_ascii_digit()).unwrap_or(r.len());
            let n: i64 = r[..end]
                .parse()
                .map_err(|_| self.fail("an integer out of range"))?;
            self.rest = &r[end..];
            return Ok(Value::Int(n));
        }
        if r.starts_with(['[', '{']) && outer == MAX_DEPTH {
            return Err(self.fail(format!("a value nests past the bound of {MAX_DEPTH}")));
        }
        if let Some(after) = r.strip_prefix('[') {
            self.rest = after;
            let mut items = Vec::new();
            loop {
                if multiline {
                    self.skip_across_lines()?;
                } else {
                    self.skip_inline();
                }
                if let Some(after) = self.rest.strip_prefix(']') {
                    self.rest = after;
                    return Ok(Value::Array(items));
                }
                items.push(self.value(multiline, outer + 1)?);
                if multiline {
                    self.skip_across_lines()?;
                } else {
                    self.skip_inline();
                }
                if let Some(after) = self.rest.strip_prefix(',') {
                    self.rest = after;
                } else if !self.rest.starts_with(']') {
                    return Err(self.fail("an array item is followed by neither `,` nor `]`"));
                }
            }
        }
        if let Some(after) = r.strip_prefix('{') {
            self.rest = after;
            let mut entries: Vec<(String, Value)> = Vec::new();
            loop {
                self.skip_inline();
                if let Some(after) = self.rest.strip_prefix('}') {
                    self.rest = after;
                    return Ok(Value::Table(entries));
                }
                let k = self.key()?;
                self.skip_inline();
                self.rest = self
                    .rest
                    .strip_prefix('=')
                    .ok_or_else(|| self.fail("an inline table key has no `=`"))?;
                self.skip_inline();
                let v = self.value(false, outer + 1)?;
                if entries.iter().any(|e| e.0 == k) {
                    return Err(self.fail(format!("the key {k} is given twice")));
                }
                entries.push((k, v));
                self.skip_inline();
                if let Some(after) = self.rest.strip_prefix(',') {
                    self.rest = after;
                } else if !self.rest.starts_with('}') {
                    return Err(self.fail(
                        "an inline table item is followed by neither `,` nor `}` on its line",
                    ));
                }
            }
        }
        Err(self.fail(format!("a value this reader does not know: {r:?}")))
    }
}

/// Reads one manifest into its tables, refusing any form outside the
/// subset of the module documentation.
pub fn read_toml(file: &str, text: &str) -> Result<Vec<Table>, ManifestError> {
    let mut lx = Lexer {
        file,
        lines: text.lines().collect(),
        line: 0,
        rest: "",
    };
    let mut tables = vec![Table {
        header: String::new(),
        array: false,
        line: 1,
        entries: Vec::new(),
    }];
    while lx.line < lx.lines.len() {
        lx.rest = lx.lines[lx.line];
        lx.skip_inline();
        if lx.rest.is_empty() {
            lx.line += 1;
            continue;
        }
        let line_no = u32::try_from(lx.line + 1).unwrap_or(u32::MAX);
        if let Some(after) = lx.rest.strip_prefix('[') {
            let (array, inner) = match after.strip_prefix('[') {
                Some(a) => (true, a),
                None => (false, after),
            };
            lx.rest = inner.trim_start_matches([' ', '\t']);
            let header = lx.key()?;
            lx.skip_inline();
            let close = if array { "]]" } else { "]" };
            lx.rest = lx.rest.strip_prefix(close).ok_or_else(|| {
                lx.fail("a table header this reader does not know (a quoted key, or no closing bracket)")
            })?;
            lx.skip_inline();
            if !lx.rest.is_empty() {
                return Err(lx.fail("text after a table header"));
            }
            if !array && tables.iter().any(|t| !t.array && t.header == header) {
                return Err(lx.fail(format!("the table [{header}] is given twice")));
            }
            tables.push(Table {
                header,
                array,
                line: line_no,
                entries: Vec::new(),
            });
            lx.line += 1;
            continue;
        }
        let key = lx.key()?;
        lx.skip_inline();
        lx.rest = lx
            .rest
            .strip_prefix('=')
            .ok_or_else(|| lx.fail("a line that is neither a table header nor `key = value`"))?;
        lx.skip_inline();
        let value = lx.value(true, 0)?;
        lx.skip_inline();
        if !lx.rest.is_empty() {
            return Err(lx.fail(format!("text after a value: {:?}", lx.rest)));
        }
        let table = tables
            .last_mut()
            .ok_or_else(|| lx.fail("no table to hold a key"))?;
        if table.entries.iter().any(|e| e.0 == key) {
            return Err(lx.fail(format!("the key {key} is given twice")));
        }
        table.entries.push((key, value, line_no));
        lx.line += 1;
    }
    Ok(tables)
}

/// One target: a crate of its own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    pub kind: TargetKind,
    /// The name cargo gives the target (the library's name has `_` for `-`).
    pub name: String,
    /// Repository-relative path of its root file.
    pub root: String,
}

/// A dependency: the name the code uses, and the workspace member it is
/// (by package name), or none when it lies outside the workspace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dep {
    pub name: String,
    pub member: Option<String>,
}

/// One workspace member.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Package {
    /// Repository-relative directory, no trailing `/`.
    pub dir: String,
    pub name: String,
    /// Library first, then the build script, binaries, tests, examples and
    /// benches, each kind by name.
    pub targets: Vec<Target>,
    pub deps: Vec<Dep>,
    pub dev_deps: Vec<Dep>,
    pub build_deps: Vec<Dep>,
}

impl Package {
    pub fn lib(&self) -> Option<&Target> {
        self.targets.iter().find(|t| t.kind == TargetKind::Lib)
    }
}

/// The workspace: its members by directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Workspace {
    pub packages: Vec<Package>,
    /// The directories with a manifest of their own that no member has.
    pub apart: BTreeSet<String>,
}

/// What a name in a target's extern prelude is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Extern {
    /// The library of the workspace member with this package name.
    Member(String),
    /// A crate outside the workspace.
    Outside,
}

impl Workspace {
    /// The member whose directory holds `path`, the longest match. The
    /// package at the root has no file of a crate that is no member.
    pub fn package_of(&self, path: &str) -> Option<&Package> {
        let under = |dir: &str| path.strip_prefix(dir).is_some_and(|r| r.starts_with('/'));
        let named = self.packages.iter().filter(|p| under(&p.dir));
        named.max_by_key(|p| p.dir.len()).or_else(|| {
            let mut root = self.packages.iter().filter(|p| p.dir.is_empty());
            root.next().filter(|_| !self.apart.iter().any(|d| under(d)))
        })
    }

    pub fn package(&self, name: &str) -> Option<&Package> {
        self.packages.iter().find(|p| p.name == name)
    }

    /// The extern prelude of one target of `pkg`: the names its code may
    /// start a path with, besides `std`, `core` and `alloc`.
    pub fn extern_prelude(&self, pkg: &Package, kind: TargetKind) -> BTreeMap<String, Extern> {
        let mut out = BTreeMap::new();
        let deps: Vec<&Dep> = if kind == TargetKind::Build {
            pkg.build_deps.iter().collect()
        } else {
            pkg.deps.iter().chain(pkg.dev_deps.iter()).collect()
        };
        for d in deps {
            let Some(m) = &d.member else {
                out.insert(d.name.clone(), Extern::Outside);
                continue;
            };
            // Code names a dependency by its key when the key renames it,
            // and by the name of its library when it does not.
            let lib = self.package(m).and_then(Package::lib);
            let name = match lib {
                Some(lib) if d.name == m.replace('-', "_") => lib.name.replace('-', "_"),
                _ => d.name.clone(),
            };
            out.insert(name, Extern::Member(m.clone()));
        }
        if kind != TargetKind::Lib && kind != TargetKind::Build {
            if let Some(lib) = pkg.lib() {
                out.insert(lib.name.clone(), Extern::Member(pkg.name.clone()));
            }
        }
        out
    }
}

/// `a/b/../c` to `a/c`; `.` dropped. `None` when `..` climbs above the
/// repository root.
pub fn normalize(path: &str) -> Option<String> {
    let mut parts: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            s => parts.push(s),
        }
    }
    Some(parts.join("/"))
}

fn join(dir: &str, rel: &str) -> String {
    if dir.is_empty() {
        rel.to_string()
    } else {
        format!("{dir}/{rel}")
    }
}

fn str_of<'a>(t: &'a Table, key: &str, file: &str) -> Result<Option<&'a str>, ManifestError> {
    match t.get(key) {
        None => Ok(None),
        Some(Value::Str(s)) => Ok(Some(s)),
        Some(_) => Err(ManifestError {
            file: file.to_string(),
            line: t
                .entries
                .iter()
                .find(|e| e.0 == key)
                .map_or(t.line, |e| e.2),
            what: format!("[{}] {key} is not a string", t.header),
        }),
    }
}

fn bool_of(t: &Table, key: &str) -> Option<bool> {
    match t.get(key) {
        Some(Value::Bool(b)) => Some(*b),
        _ => None,
    }
}

/// Reads the workspace from the root manifest and each member's manifest.
/// `files` maps a repository-relative manifest path to its text; `paths`
/// is every path of the manifest list (targets are found in it, not on a
/// disk).
pub fn read_workspace(
    files: &BTreeMap<String, String>,
    paths: &BTreeSet<String>,
) -> Result<Workspace, ManifestError> {
    let root_file = "Cargo.toml";
    let root_text = files.get(root_file).ok_or_else(|| ManifestError {
        file: root_file.to_string(),
        line: 0,
        what: "the root manifest is not in the list".to_string(),
    })?;
    let tables = read_toml(root_file, root_text)?;
    let table = |name: &str| tables.iter().find(|t| t.header == name && !t.array);
    // A package at the root is a member of its workspace, listed or not, and
    // without a [workspace] table it is the whole of one (packet GOVERN-2).
    let package_at_root = table("package").is_some();
    let ws = table("workspace")
        .or(table("package"))
        .ok_or_else(|| ManifestError {
            file: root_file.to_string(),
            line: 0,
            what: "no [workspace] table and no [package] table".to_string(),
        })?;
    let none = Vec::new();
    let members = match ws.get("members") {
        Some(Value::Array(items)) => items,
        None if package_at_root => &none,
        _ => {
            return Err(ManifestError {
                file: root_file.to_string(),
                line: ws.line,
                what: "[workspace] has no members array".to_string(),
            })
        }
    };
    let mut dirs = Vec::new();
    if package_at_root {
        dirs.push(String::new());
    }
    for m in members {
        match m {
            Value::Str(s) if !s.contains('*') && !s.contains('?') => {
                let d = normalize(s).ok_or_else(|| ManifestError {
                    file: root_file.to_string(),
                    line: ws.line,
                    what: format!("the member {s} climbs above the root"),
                })?;
                // `.` is the package at the root, which is in already.
                if !(d.is_empty() && package_at_root) {
                    dirs.push(d);
                }
            }
            other => {
                return Err(ManifestError {
                    file: root_file.to_string(),
                    line: ws.line,
                    what: format!(
                        "a member this reader does not take (a glob or not a string): {other:?}"
                    ),
                })
            }
        }
    }
    // First pass: names and directories, so path dependencies can be named.
    let mut by_dir: BTreeMap<String, (String, Vec<Table>)> = BTreeMap::new();
    for d in &dirs {
        let file = join(d, "Cargo.toml");
        let text = files.get(&file).ok_or_else(|| ManifestError {
            file: file.clone(),
            line: 0,
            what: "a member's manifest is not in the list".to_string(),
        })?;
        let tables = read_toml(&file, text)?;
        let pkg = tables
            .iter()
            .find(|t| t.header == "package" && !t.array)
            .ok_or_else(|| ManifestError {
                file: file.clone(),
                line: 0,
                what: "no [package] table".to_string(),
            })?;
        let name = str_of(pkg, "name", &file)?
            .ok_or_else(|| ManifestError {
                file: file.clone(),
                line: pkg.line,
                what: "[package] has no name".to_string(),
            })?
            .to_string();
        if by_dir.insert(d.clone(), (name, tables)).is_some() {
            return Err(ManifestError {
                file: root_file.to_string(),
                line: ws.line,
                what: format!("the member {d} is listed twice"),
            });
        }
    }
    let mut names = BTreeSet::new();
    for (name, _) in by_dir.values() {
        if !names.insert(name.clone()) {
            return Err(ManifestError {
                file: root_file.to_string(),
                line: ws.line,
                what: format!("two members are named {name}"),
            });
        }
    }
    let mut packages = Vec::new();
    for (dir, (name, tables)) in &by_dir {
        let file = join(dir, "Cargo.toml");
        packages.push(package(dir, name, tables, &file, &by_dir, paths)?);
    }
    let manifests = paths.iter().filter_map(|p| p.strip_suffix("/Cargo.toml"));
    let apart = manifests.filter(|d| !by_dir.contains_key(*d));
    Ok(Workspace {
        packages,
        apart: apart.map(str::to_string).collect(),
    })
}

fn deps_of(
    tables: &[Table],
    header: &str,
    dir: &str,
    file: &str,
    by_dir: &BTreeMap<String, (String, Vec<Table>)>,
) -> Result<Vec<Dep>, ManifestError> {
    // `[header] NAME = ..` and cargo's table form `[header.NAME]`, read as
    // `NAME = { .. }` at the header's line.
    let mut given: Vec<(String, Value, u32)> = tables
        .iter()
        .filter(|t| t.header == header && !t.array)
        .flat_map(|t| t.entries.iter().cloned())
        .collect();
    for t in tables.iter().filter(|t| !t.array) {
        let Some(name) = t
            .header
            .strip_prefix(header)
            .and_then(|r| r.strip_prefix('.'))
        else {
            continue;
        };
        let fail = |what: String| ManifestError {
            file: file.to_string(),
            line: t.line,
            what,
        };
        if name.contains('.') {
            return Err(fail(format!("the table [{}] is not read", t.header)));
        }
        if given.iter().any(|g| g.0 == name) {
            return Err(fail(format!("the dependency {name} is given twice")));
        }
        let entries = t.entries.iter().map(|(k, v, _)| (k.clone(), v.clone()));
        given.push((name.to_string(), Value::Table(entries.collect()), t.line));
    }
    let mut out = Vec::new();
    for (key, value, line) in &given {
        let fail = |what: String| ManifestError {
            file: file.to_string(),
            line: *line,
            what,
        };
        if key.contains('.') {
            return Err(fail(format!("a dotted dependency key ({key}) is not read")));
        }
        let member = match value {
            Value::Str(_) => None,
            Value::Table(entries) => {
                let get = |k: &str| entries.iter().find(|e| e.0 == k).map(|e| &e.1);
                if let Some(Value::Bool(true)) = get("workspace") {
                    return Err(fail(format!(
                        "the dependency {key} inherits from the workspace, which this reader does not follow"
                    )));
                }
                match get("path") {
                    None => None,
                    Some(Value::Str(p)) => {
                        let target = normalize(&join(dir, p)).ok_or_else(|| {
                            fail(format!("the path of {key} climbs above the root"))
                        })?;
                        by_dir.get(&target).map(|(n, _)| n.clone())
                    }
                    Some(_) => return Err(fail(format!("the path of {key} is not a string"))),
                }
            }
            _ => {
                return Err(fail(format!(
                    "the dependency {key} is neither a string nor a table"
                )))
            }
        };
        out.push(Dep {
            name: key.replace('-', "_"),
            member,
        });
    }
    Ok(out)
}

fn package(
    dir: &str,
    name: &str,
    tables: &[Table],
    file: &str,
    by_dir: &BTreeMap<String, (String, Vec<Table>)>,
    paths: &BTreeSet<String>,
) -> Result<Package, ManifestError> {
    let pkg = tables
        .iter()
        .find(|t| t.header == "package" && !t.array)
        .ok_or_else(|| ManifestError {
            file: file.to_string(),
            line: 0,
            what: "no [package] table".to_string(),
        })?;
    let rel = |p: &str| join(dir, p);
    let has = |p: &str| paths.contains(&rel(p));
    let fail = |line: u32, what: String| ManifestError {
        file: file.to_string(),
        line,
        what,
    };
    let mut targets: Vec<Target> = Vec::new();

    // The library.
    let lib_table = tables.iter().find(|t| t.header == "lib" && !t.array);
    let lib_name = match lib_table.map(|t| str_of(t, "name", file)).transpose()? {
        Some(Some(n)) => n.to_string(),
        _ => name.replace('-', "_"),
    };
    let lib_path = match lib_table.map(|t| str_of(t, "path", file)).transpose()? {
        Some(Some(p)) => Some(p.to_string()),
        _ if has("src/lib.rs") => Some("src/lib.rs".to_string()),
        _ => None,
    };
    if let Some(p) = lib_path {
        let root = normalize(&rel(&p))
            .ok_or_else(|| fail(0, format!("the library path {p} climbs above the root")))?;
        targets.push(Target {
            kind: TargetKind::Lib,
            name: lib_name,
            root,
        });
    } else if let Some(t) = lib_table {
        return Err(fail(t.line, "a [lib] table with no file found".to_string()));
    }

    // The build script.
    let build = match pkg.get("build") {
        Some(Value::Str(p)) => Some(p.clone()),
        Some(Value::Bool(false)) => None,
        Some(_) => {
            return Err(fail(
                pkg.line,
                "[package] build is neither a path nor false".to_string(),
            ))
        }
        None if has("build.rs") => Some("build.rs".to_string()),
        None => None,
    };
    if let Some(p) = build {
        let root = normalize(&rel(&p)).ok_or_else(|| {
            fail(
                pkg.line,
                format!("the build path {p} climbs above the root"),
            )
        })?;
        targets.push(Target {
            kind: TargetKind::Build,
            name: "build-script-build".to_string(),
            root,
        });
    }

    // Binaries, tests, examples, benches.
    for (kind, header, auto_key, auto_dir) in [
        (TargetKind::Bin, "bin", "autobins", "src/bin"),
        (TargetKind::Test, "test", "autotests", "tests"),
        (TargetKind::Example, "example", "autoexamples", "examples"),
        (TargetKind::Bench, "bench", "autobenches", "benches"),
    ] {
        let mut explicit: Vec<Target> = Vec::new();
        for t in tables.iter().filter(|t| t.header == header && t.array) {
            let tname = str_of(t, "name", file)?
                .ok_or_else(|| fail(t.line, format!("a [[{header}]] has no name")))?
                .to_string();
            let path = match str_of(t, "path", file)? {
                Some(p) => p.to_string(),
                None => {
                    let candidates: Vec<String> = if kind == TargetKind::Bin && tname == name {
                        vec!["src/main.rs".to_string()]
                    } else {
                        vec![
                            format!("{auto_dir}/{tname}.rs"),
                            format!("{auto_dir}/{tname}/main.rs"),
                        ]
                    };
                    candidates
                        .into_iter()
                        .find(|c| has(c))
                        .ok_or_else(|| {
                            fail(t.line, format!("the [[{header}]] {tname} has no path and no file where cargo looks"))
                        })?
                }
            };
            let root = normalize(&rel(&path))
                .ok_or_else(|| fail(t.line, format!("the path {path} climbs above the root")))?;
            if explicit.iter().any(|e| e.name == tname) {
                return Err(fail(t.line, format!("two [[{header}]] are named {tname}")));
            }
            explicit.push(Target {
                kind,
                name: tname,
                root,
            });
        }
        let auto = bool_of(pkg, auto_key).unwrap_or(true);
        let mut inferred: Vec<Target> = Vec::new();
        if auto {
            if kind == TargetKind::Bin && has("src/main.rs") {
                inferred.push(Target {
                    kind,
                    name: name.to_string(),
                    root: rel("src/main.rs"),
                });
            }
            let prefix = format!("{}/", rel(auto_dir));
            for p in paths.range(prefix.clone()..) {
                let Some(rest) = p.strip_prefix(&prefix) else {
                    break;
                };
                let stem = match rest.split('/').collect::<Vec<_>>().as_slice() {
                    [f] => f.strip_suffix(".rs").map(str::to_string),
                    [d, "main.rs"] => Some((*d).to_string()),
                    _ => None,
                };
                if let Some(stem) = stem {
                    inferred.push(Target {
                        kind,
                        name: stem,
                        root: p.clone(),
                    });
                }
            }
        }
        for i in inferred {
            if explicit
                .iter()
                .any(|e| e.name == i.name || e.root == i.root)
            {
                continue;
            }
            explicit.push(i);
        }
        explicit.sort_by(|a, b| a.name.cmp(&b.name));
        targets.extend(explicit);
    }
    for t in &targets {
        if !paths.contains(&t.root) {
            return Err(fail(
                0,
                format!(
                    "the {} target {} has its root at {}, which is not in the list",
                    t.kind.name(),
                    t.name,
                    t.root
                ),
            ));
        }
    }
    Ok(Package {
        dir: dir.to_string(),
        name: name.to_string(),
        targets,
        deps: deps_of(tables, "dependencies", dir, file, by_dir)?,
        dev_deps: deps_of(tables, "dev-dependencies", dir, file, by_dir)?,
        build_deps: deps_of(tables, "build-dependencies", dir, file, by_dir)?,
    })
}
