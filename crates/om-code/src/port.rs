//! The linked graph behind the harness's code port (packet CODE-4):
//! [`LinkedCode`] answers [`om_harness::agent::code::CodePort`] from one
//! index and link pass over a list of files. No JSON, no Python, no
//! compiler: the facts are this crate's parsers', the links this crate's
//! link step's, and the seams [`crate::seams`]'s.
//!
//! The graph is a pure function of the listed paths, their bytes and the
//! declared commit, in this build (the same build with and without the
//! `c-family` feature gives different graphs, which is why a plan names
//! the feature beside the digest).
//!
//! What is at file level only here, each named when asked:
//!
//! - a file the parser refused;
//! - a C-family file kept at the file floor (`.mm`, `.metal`, or one of the
//!   causes in `c_family`'s module documentation);
//! - a C-family file not read because this build has no C-family parser;
//! - a `.rs` file in no workspace member, or one no module tree reaches.
//!
//! A path that is not code (a manifest, a document) is not a file of the
//! graph at all.
//!
//! The seams of a symbol are [`crate::seams::enum_seams`] (for an enum)
//! and [`crate::seams::symbol_seams`], and then the method floor, which
//! those two leave out: the link step claims a method call by name only,
//! with no type, so when a method of the changed symbol is in play
//! ([`om_harness::agent::code::method_names`]) every by-name call of such
//! a name is a FILE seam of its file ([`crate::seams::method_floor`]).
//!
//! Provenance: written in this repository (packet CODE-4, 2026-12-19). No
//! code from other repositories.

use crate::code_graph::{ParseStatus, SymbolKind};
use crate::code_link::{CodeGraph, LinkKind, Standing, UnitStanding};
use crate::link::{graph_digest, line_starts, link, LinkUnit};
use crate::manifest::read_workspace;
use crate::seams::{enum_seams, method_floor, symbol_seams, Seam, SeamClass as GraphClass};
use crate::{c_family_enabled, classify, facts_digest, line_of_starts, FileClass};
use om_contract::MAX_EVIDENCE;
use om_harness::agent::code::{
    last_name, method_names, outside_digest_of, parent_name, CodePort, CodeRefusal, CodeSeam,
    FileFact, FileLevel, SeamClass, SymbolFact,
};
use om_harness::agent::workspace::file_key;
use om_ir::digest::Digest32;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path};

struct LinkedFile {
    key: Digest32,
    bytes: Vec<u8>,
    level: FileLevel,
    /// The file's index among the graph's units.
    unit: Option<u32>,
    /// Ascending by span, then name. Empty at file level.
    symbols: Vec<SymbolFact>,
    /// For each of `symbols`, its symbol in the graph.
    ids: Vec<Option<u32>>,
}

/// A linked code graph and the bytes it was built from.
pub struct LinkedCode {
    digest: Digest32,
    graph: CodeGraph,
    files: BTreeMap<Vec<u8>, LinkedFile>,
    /// Every symbol: path, in-file name, kind.
    all: Vec<(Vec<u8>, Vec<u8>, SymbolKind)>,
    c_family_not_read: usize,
}

/// The bytes of a regular file of the tree at `root`: no path that leaves it,
/// no link, no pipe or device, nothing over [`MAX_EVIDENCE`] bytes. A tree
/// under review is another's work, and every file of it is read through here.
pub fn plain(root: impl AsRef<Path>, path: &str) -> Result<Vec<u8>, String> {
    let inside = |c| matches!(c, Component::Normal(_));
    if path.is_empty() || !Path::new(path).components().all(inside) {
        return Err("the path leaves the tree".into());
    }
    let mut at = root.as_ref().to_path_buf();
    let mut meta = None;
    for part in Path::new(path).components() {
        at.push(part);
        let found = at.symlink_metadata().map_err(|e| e.to_string())?;
        if found.is_symlink() {
            return Err("it is a link, or lies behind one".into());
        }
        meta = Some(found);
    }
    if !meta.is_some_and(|m| m.is_file() && m.len() <= MAX_EVIDENCE) {
        return Err(format!(
            "it is no regular file of at most {MAX_EVIDENCE} bytes"
        ));
    }
    std::fs::read(at).map_err(|e| e.to_string())
}

/// What [`LinkedCode::build`] could not do, in words that name the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildError(pub String);

impl std::fmt::Display for BuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "code graph: {}", self.0)
    }
}

impl std::error::Error for BuildError {}

/// `Port` of `<impl a::Port<X> for T>`: the last word of the trait's path.
fn trait_of_impl(name: &[u8]) -> Option<&[u8]> {
    // Its own part of the name: a `::` inside the brackets separates nothing.
    let own = parent_name(name).map_or(name, |p| &name[p.len() + 2..]);
    let inner = own.strip_prefix(b"<impl ")?;
    let mut depth = 0i32;
    let mut end = None;
    for (i, b) in inner.iter().enumerate() {
        match b {
            b'<' => depth += 1,
            b'>' => depth -= 1,
            b' ' if depth == 0 && inner[i..].starts_with(b" for ") => {
                end = Some(i);
                break;
            }
            _ => {}
        }
    }
    let path = &inner[..end?];
    let path = &path[..path.iter().position(|b| *b == b'<').unwrap_or(path.len())];
    Some(last_name(path))
}

impl LinkedCode {
    /// Every file of the graph, by path.
    pub fn paths(&self) -> impl Iterator<Item = &[u8]> {
        self.files.keys().map(Vec::as_slice)
    }

    /// The definitions in other files that the symbols `own` name, each with
    /// the kind of the first proven link to it, and how many links inside
    /// them are claimed rather than proven, whatever their standing
    /// (packet WHY-1).
    pub fn dependencies(&self, own: &[SymbolFact]) -> (Vec<(&'static str, SymbolFact)>, usize) {
        let inside = |unit: u32, start: u32| {
            self.graph.units.get(unit as usize).is_some_and(|u| {
                own.iter()
                    .any(|s| s.path == u.path && s.start <= start && start < s.end)
            })
        };
        let mut out: BTreeMap<SymbolFact, &'static str> = BTreeMap::new();
        for l in &self.graph.proven {
            if matches!(
                l.kind,
                LinkKind::Defines | LinkKind::Contains | LinkKind::SameSymbol
            ) || !inside(l.site.unit, l.site.span.start)
            {
                continue;
            }
            let to = &self.graph.symbols[l.to as usize];
            // A module names a place to look, not a thing depended on.
            if to.unit == l.site.unit || to.kind == SymbolKind::Module {
                continue;
            }
            let file = &self.files[&self.graph.units[to.unit as usize].path];
            let at = file.ids.iter().position(|id| *id == Some(l.to));
            if let Some(at) = at {
                out.entry(file.symbols[at].clone()).or_insert(l.kind.name());
            }
        }
        let unresolved = self
            .graph
            .claimed
            .iter()
            .filter(|l| inside(l.site.unit, l.site.span.start))
            .count();
        (out.into_iter().map(|(s, k)| (k, s)).collect(), unresolved)
    }

    /// [`CodePort::seams`], and with `narrow` the file floor without the files
    /// that cannot hold a value of a changed type, and without those of crates
    /// that cannot name a changed item (packet WHY-1).
    ///
    /// The floor lists every file that calls *some* method of the name: 366
    /// of them for a method called `push`. A file can call the changed one
    /// only on a value of its type, and gets such a value only from an item
    /// that names the type, or from one that names that item, and so on; so a
    /// file that no chain of links ties to a changed file is left out, and
    /// counted. A method a trait asks for is also called on `&dyn Trait` and
    /// on `T: Trait` by files that never name the type, so for one the files
    /// that can hold a value known by the trait are in too
    /// (`LinkedCode::reach_through_traits`). The floor also lists every file
    /// that writes a changed name where the graph could not follow it
    /// (`main`, `run`, `Command`); such a file is left out when no chain of
    /// links leads from its crate to the crate of the change: nothing can name
    /// an item of a binary from outside it.
    ///
    /// What this leans on: a name inside a macro the graph did not look into,
    /// or one it could not resolve, makes no link, so a file tied by those
    /// alone is left out; and so is a caller through a trait of another
    /// workspace (`Iterator`, `Drop`), which has no file here.
    pub fn seams_of(
        &self,
        changed: &[(Vec<u8>, Vec<u8>)],
        narrow: bool,
    ) -> Result<(Vec<CodeSeam>, usize), CodeRefusal> {
        let mut enums: Vec<u32> = Vec::new();
        // Methods apart: a method's name alone ties nothing to it.
        let mut ids: [Vec<u32>; 2] = Default::default();
        let mut methods: BTreeSet<Vec<u8>> = BTreeSet::new();
        let all: Vec<(&[u8], &[u8], SymbolKind)> = self
            .all
            .iter()
            .map(|(p, n, k)| (p.as_slice(), n.as_slice(), *k))
            .collect();
        for (path, name) in changed {
            let file = self.at_symbols(path)?;
            let mut found = false;
            for (fact, id) in file.symbols.iter().zip(&file.ids) {
                if fact.name != *name {
                    continue;
                }
                found = true;
                let Some(id) = id else {
                    return Err(CodeRefusal::FileLevelOnly {
                        path: path.clone(),
                        why: format!(
                            "the linked graph holds no symbol for the definition of {} at bytes {}..{}",
                            String::from_utf8_lossy(name),
                            fact.start,
                            fact.end
                        ),
                    });
                };
                let method = !method_names((path, name, fact.kind), &all).is_empty()
                    && fact.kind == SymbolKind::Function;
                ids[usize::from(method)].push(*id);
                if fact.kind == SymbolKind::Enum {
                    enums.push(*id);
                }
                methods.extend(method_names((path, name, fact.kind), &all));
            }
            if !found {
                return Err(CodeRefusal::NoSuchSymbol {
                    path: path.clone(),
                    name: name.clone(),
                });
            }
        }
        let [others, own_methods] = ids;
        let mut dropped: BTreeSet<u32> = BTreeSet::new();
        let mut seams: Vec<Seam> = symbol_seams(&self.graph, &others);
        if !enums.is_empty() {
            seams.extend(enum_seams(&self.graph, &enums));
        }
        if narrow {
            let crates = self.crates_that_can_name(changed);
            seams.retain(|s| {
                let keep = s.class != GraphClass::File || crates.contains(&s.unit);
                if !keep {
                    dropped.insert(s.unit);
                }
                keep
            });
        }
        let mut by_name = method_floor(&self.graph, &methods);
        by_name.extend(symbol_seams(&self.graph, &own_methods));
        if narrow {
            let reach = self.reach(changed);
            by_name.retain(|s| {
                let keep = s.class != GraphClass::File || reach.contains(&s.unit);
                if !keep {
                    dropped.insert(s.unit);
                }
                keep
            });
        }
        seams.extend(by_name);
        // A match is a hard or a soft seam; the same site as a plain use
        // says nothing more.
        let matched: BTreeSet<(u32, u32, u32)> = seams
            .iter()
            .filter(|s| matches!(s.class, GraphClass::Hard | GraphClass::Soft))
            .map(|s| (s.unit, s.start, s.end))
            .collect();
        seams
            .retain(|s| s.class != GraphClass::Use || !matched.contains(&(s.unit, s.start, s.end)));
        seams.sort();
        seams.dedup();
        let mut out: Vec<CodeSeam> = Vec::new();
        for s in seams {
            let Some(unit) = self.graph.units.get(s.unit as usize) else {
                continue;
            };
            let class = class_of(s.class);
            if class == SeamClass::File {
                // One FILE line for each file: the first reason is kept
                // and the others are counted in it.
                if let Some(first) = out
                    .iter_mut()
                    .find(|o| o.class == SeamClass::File && o.path == unit.path)
                {
                    if !first.why.ends_with(" (and more sites in this file)") {
                        first.why.push_str(" (and more sites in this file)");
                    }
                    continue;
                }
            }
            out.push(CodeSeam {
                class,
                path: unit.path.clone(),
                line: s.line,
                start: s.start,
                end: s.end,
                within: if class == SeamClass::File {
                    None
                } else {
                    self.within(s.unit, s.start)
                },
                why: s.why,
            });
        }
        out.sort();
        dropped.retain(|u| {
            let path = self.graph.units.get(*u as usize).map(|u| &u.path);
            !out.iter().any(|s| Some(&s.path) == path)
        });
        Ok((out, dropped.len()))
    }

    /// The sites that write one of the names `types` in a path the link step
    /// could not resolve, in the crates that can name an item of `path`.
    /// `T::default()` on a derived `Default`
    /// is one: no `impl` is written, so there is nothing to link to.
    pub fn unresolved_through(&self, path: &[u8], types: &[&[u8]]) -> Vec<CodeSeam> {
        let crates = self.crates_that_can_name(&[(path.to_vec(), Vec::new())]);
        let mut out = Vec::new();
        for l in &self.graph.claimed {
            let through = matches!(l.standing, Standing::Unresolved { .. })
                && crates.contains(&l.site.unit)
                && l.path
                    .segments
                    .iter()
                    .any(|s| types.contains(&s.as_slice()));
            if through {
                out.push(CodeSeam {
                    class: SeamClass::Use,
                    path: self.graph.units[l.site.unit as usize].path.clone(),
                    line: l.site.line,
                    start: l.site.span.start,
                    end: l.site.span.end,
                    within: self.within(l.site.unit, l.site.span.start),
                    why: format!("{}, a path the graph could not resolve", l.path.text()),
                });
            }
        }
        out
    }

    /// The files of the crates from which a chain of links leads to a crate
    /// of `changed`, that crate among them.
    fn crates_that_can_name(&self, changed: &[(Vec<u8>, Vec<u8>)]) -> BTreeSet<u32> {
        let g = &self.graph;
        let krate = |symbol: &u32| g.symbols.get(*symbol as usize).map(|s| s.krate);
        let mut links: BTreeSet<(u32, u32)> = BTreeSet::new();
        for l in &g.proven {
            links.extend(krate(&l.to).zip(krate(&l.from)));
        }
        for l in &g.claimed {
            // Candidates of one crate (two `cfg` twins) lead there whichever
            // is meant. Candidates of several are a name several crates have,
            // and lead nowhere for certain.
            if let Standing::Ambiguous { candidates } = &l.standing {
                let to: BTreeSet<Option<u32>> = candidates.iter().map(krate).collect();
                if to.len() == 1 {
                    links.extend(to.into_iter().flatten().zip(krate(&l.from)));
                }
            }
        }
        let units: BTreeSet<u32> = changed
            .iter()
            .filter_map(|(path, _)| self.files.get(path)?.unit)
            .collect();
        let mut out: BTreeSet<u32> = g
            .symbols
            .iter()
            .filter(|s| units.contains(&s.unit))
            .map(|s| s.krate)
            .collect();
        loop {
            let more: Vec<u32> = links
                .iter()
                .filter(|(to, from)| out.contains(to) && !out.contains(from))
                .map(|(_, from)| *from)
                .collect();
            if more.is_empty() {
                break;
            }
            out.extend(more);
        }
        g.symbols
            .iter()
            .filter(|s| out.contains(&s.krate))
            .map(|s| s.unit)
            .collect()
    }

    /// The files tied to the files of `changed` by a chain of links, each
    /// naming something the next defines.
    fn reach(&self, changed: &[(Vec<u8>, Vec<u8>)]) -> BTreeSet<u32> {
        let g = &self.graph;
        let unit_of = |symbol: &u32| g.symbols.get(*symbol as usize).map(|s| s.unit);
        let mut users: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
        for l in &g.proven {
            if !matches!(l.kind, LinkKind::Defines | LinkKind::Contains) {
                if let Some(to) = unit_of(&l.to) {
                    users.entry(to).or_default().insert(l.site.unit);
                }
            }
        }
        for l in &g.claimed {
            if let Standing::Ambiguous { candidates } = &l.standing {
                for to in candidates.iter().filter_map(unit_of) {
                    users.entry(to).or_default().insert(l.site.unit);
                }
            }
        }
        let mut next: Vec<u32> = changed
            .iter()
            .filter_map(|(path, _)| self.files.get(path)?.unit)
            .collect();
        let mut out: BTreeSet<u32> = next.iter().copied().collect();
        while let Some(u) = next.pop() {
            for v in users.get(&u).into_iter().flatten() {
                if out.insert(*v) {
                    next.push(*v);
                }
            }
        }
        out.extend(self.reach_through_traits(changed));
        out
    }

    /// The files that can hold a value known only by a trait whose method is
    /// among `changed`: by symbols and not by files, since a trait's file is
    /// named by most of a workspace for other things. A symbol can when it
    /// names the trait or a symbol that can; and with it go what holds it (a
    /// field's struct, a method's `impl`) and the type an `impl` is for.
    fn reach_through_traits(&self, changed: &[(Vec<u8>, Vec<u8>)]) -> BTreeSet<u32> {
        let g = &self.graph;
        let traits: BTreeSet<&[u8]> = changed
            .iter()
            .filter_map(|(_, name)| trait_of_impl(parent_name(name)?))
            .collect();
        let kind = |s: u32| g.symbols.get(s as usize).map(|s| s.kind);
        let mut next: Vec<u32> = (0..g.symbols.len() as u32)
            .filter(|s| kind(*s) == Some(SymbolKind::Trait))
            .filter(|s| traits.contains(last_name(&g.symbols[*s as usize].qpath)))
            .collect();
        if next.is_empty() {
            return BTreeSet::new();
        }
        // Who names a symbol, and in which file: a module that a file is stands
        // where it is declared, which is another file.
        let mut users: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
        let mut names: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for l in &g.proven {
            if !matches!(l.kind, LinkKind::Defines | LinkKind::Contains) {
                users.entry(l.to).or_default().push((l.from, l.site.unit));
                names.entry(l.from).or_default().push(l.to);
            }
        }
        for l in &g.claimed {
            if let Standing::Ambiguous { candidates } = &l.standing {
                for to in candidates {
                    users.entry(*to).or_default().push((l.from, l.site.unit));
                    names.entry(l.from).or_default().push(*to);
                }
            }
        }
        let mut out: BTreeSet<u32> = BTreeSet::new();
        let mut seen: BTreeSet<u32> = next.iter().copied().collect();
        while let Some(s) = next.pop() {
            // A file's top level that names the trait imports it: the file is
            // in, and naming another thing of that file says nothing.
            if kind(s) == Some(SymbolKind::Module) {
                continue;
            }
            out.insert(g.symbols[s as usize].unit);
            let by = users.get(&s).map_or(&[][..], Vec::as_slice);
            out.extend(by.iter().map(|u| u.1));
            let mut more: Vec<u32> = by.iter().map(|u| u.0).collect();
            let parent = g.symbols[s as usize].parent;
            more.extend(parent.filter(|p| kind(*p) != Some(SymbolKind::Module)));
            if kind(s) == Some(SymbolKind::Impl) {
                let named = names.get(&s).into_iter().flatten();
                more.extend(named.filter(|t| {
                    use SymbolKind::{Enum, Struct, TypeAlias};
                    matches!(kind(**t), Some(Struct | Enum | TypeAlias))
                }));
            }
            next.extend(more.into_iter().filter(|m| seen.insert(*m)));
        }
        out
    }

    /// Indexes and links `paths` (every listed path of the tree: the code
    /// files, the Cargo manifests the workspace is read from, and whatever
    /// else is listed, which is not read). `read` gives a listed file's
    /// bytes. `commit` is the declared commit every file key names.
    ///
    /// With the `c-family` feature the C-family files are parsed; without
    /// it they are not parsed and are at file level only.
    pub fn build(
        paths: &BTreeSet<String>,
        commit: &[u8],
        read: &mut dyn FnMut(&str) -> Result<Vec<u8>, String>,
    ) -> Result<LinkedCode, BuildError> {
        let mut manifests = BTreeMap::new();
        let mut units = Vec::new();
        let mut files: BTreeMap<Vec<u8>, LinkedFile> = BTreeMap::new();
        let mut facts_by_path = BTreeMap::new();
        let mut c_family_not_read = 0usize;
        for p in paths {
            if p == "Cargo.toml" || p.ends_with("/Cargo.toml") {
                let bytes = read(p).map_err(|e| BuildError(format!("cannot read {p}: {e}")))?;
                let text = String::from_utf8(bytes)
                    .map_err(|_| BuildError(format!("{p} is not UTF-8")))?;
                manifests.insert(p.clone(), text);
                continue;
            }
            let c_family = match classify(p) {
                None => continue,
                Some(FileClass::Rust) => false,
                Some(FileClass::CFamily | FileClass::CFamilyUncovered) => true,
            };
            let bytes = read(p).map_err(|e| BuildError(format!("cannot read {p}: {e}")))?;
            let key = file_key(p.as_bytes(), commit, &bytes);
            let mut file = LinkedFile {
                key,
                bytes,
                level: FileLevel::Symbols,
                unit: None,
                symbols: Vec::new(),
                ids: Vec::new(),
            };
            if c_family && !c_family_enabled() {
                c_family_not_read += 1;
                file.level = FileLevel::FileOnly(
                    "a C-family file, and this build has no C-family parser (the c-family feature is off)"
                        .to_string(),
                );
                files.insert(p.as_bytes().to_vec(), file);
                continue;
            }
            let facts = crate::unit(p, key, &file.bytes).map_err(|e| BuildError(e.to_string()))?;
            let digest = facts_digest(&facts).map_err(|e| BuildError(format!("{p}: {e}")))?;
            let starts = line_starts(&file.bytes);
            facts_by_path.insert(p.clone(), (facts.clone(), starts.clone()));
            units.push(LinkUnit {
                path: p.clone(),
                facts,
                facts_digest: digest,
                line_starts: starts,
            });
            files.insert(p.as_bytes().to_vec(), file);
        }
        let ws = read_workspace(&manifests, paths).map_err(|e| BuildError(e.to_string()))?;
        let linked = link(&ws, units, c_family_not_read).map_err(|e| BuildError(e.to_string()))?;
        let graph = linked.graph;
        let digest = graph_digest(&graph).map_err(|e| BuildError(e.to_string()))?;
        for outside in &linked.outside {
            if let Some(file) = files.get_mut(outside.as_bytes()) {
                file.level = FileLevel::FileOnly(
                    "a Rust file in no workspace member: it is not linked".to_string(),
                );
            }
        }
        let mut all = Vec::new();
        // The first graph symbol of each unit, span and kind.
        let mut by_site: BTreeMap<(u32, u32, u32, u8), usize> = BTreeMap::new();
        for (i, g) in graph.symbols.iter().enumerate() {
            by_site
                .entry((g.unit, g.span.start, g.span.end, g.kind.tag()))
                .or_insert(i);
        }
        for (index, unit) in graph.units.iter().enumerate() {
            let Some(file) = files.get_mut(&unit.path) else {
                return Err(BuildError(format!(
                    "the graph holds a unit that was not listed: {}",
                    String::from_utf8_lossy(&unit.path)
                )));
            };
            if unit.file_key != file.key {
                return Err(BuildError(format!(
                    "the graph's file key of {} is not the key of the bytes read",
                    String::from_utf8_lossy(&unit.path)
                )));
            }
            file.unit = Some(index as u32);
            let path_text = String::from_utf8_lossy(&unit.path).into_owned();
            let Some((facts, starts)) = facts_by_path.get(&path_text) else {
                continue;
            };
            let floor = match unit.standing {
                UnitStanding::Placed => None,
                UnitStanding::Unplaced => {
                    Some("no module tree of the workspace reaches this file: it is not linked")
                }
                UnitStanding::Refused => Some("the parser refused this file"),
                UnitStanding::Floored => Some(
                    "a C-family file kept at the file floor: its items are not read as symbols",
                ),
            };
            let floor = floor.or(match facts.status {
                ParseStatus::Parsed => None,
                ParseStatus::Refused { .. } => Some("the parser refused this file"),
            });
            if let Some(why) = floor {
                file.level = FileLevel::FileOnly(why.to_string());
                continue;
            }
            let mut rows: Vec<(SymbolFact, Option<u32>)> = Vec::new();
            for (i, s) in facts.symbols.iter().enumerate() {
                let Some(name) = facts.in_file_path(i) else {
                    return Err(BuildError(format!(
                        "{path_text}: symbol {i} has no in-file path"
                    )));
                };
                let id = by_site
                    .get(&(index as u32, s.span.start, s.span.end, s.kind.tag()))
                    .copied();
                rows.push((
                    SymbolFact {
                        path: unit.path.clone(),
                        name,
                        kind: s.kind,
                        start: s.span.start,
                        end: s.span.end,
                        line: line_of_starts(starts, s.span.start),
                        file_key: file.key,
                        surface: s.surface,
                        body: s.body,
                    },
                    id.map(|i| i as u32),
                ));
            }
            rows.sort_by(|a, b| {
                (a.0.start, a.0.end, &a.0.name).cmp(&(b.0.start, b.0.end, &b.0.name))
            });
            for (fact, id) in rows {
                all.push((fact.path.clone(), fact.name.clone(), fact.kind));
                file.symbols.push(fact);
                file.ids.push(id);
            }
        }
        // A code file that is no unit of the graph and was not floored
        // above was left out by the link step: say so rather than claim
        // symbols nothing links.
        for (path, file) in files.iter_mut() {
            if file.unit.is_none() && file.level == FileLevel::Symbols {
                let _ = path;
                file.level =
                    FileLevel::FileOnly("the link step holds no unit for this file".to_string());
            }
        }
        Ok(LinkedCode {
            digest,
            graph,
            files,
            all,
            c_family_not_read,
        })
    }

    /// The linked graph.
    pub fn graph(&self) -> &CodeGraph {
        &self.graph
    }

    /// How many C-family files were listed and not parsed (the build has no
    /// C-family parser): each is at file level only.
    pub fn c_family_not_read(&self) -> usize {
        self.c_family_not_read
    }

    /// The files of the graph: how many, and how many of them are at file
    /// level only.
    pub fn file_counts(&self) -> (usize, usize) {
        let floored = self
            .files
            .values()
            .filter(|f| f.level != FileLevel::Symbols)
            .count();
        (self.files.len(), floored)
    }

    /// Whether `bytes` are the bytes `path` was indexed from: its symbols'
    /// spans are offsets into those and into no others.
    pub(crate) fn holds(&self, path: &str, bytes: &[u8]) -> bool {
        matches!(self.listed(path.as_bytes()), Ok(f) if f.bytes == bytes)
    }

    fn listed(&self, path: &[u8]) -> Result<&LinkedFile, CodeRefusal> {
        self.files.get(path).ok_or_else(|| CodeRefusal::NoSuchFile {
            path: path.to_vec(),
        })
    }

    fn at_symbols(&self, path: &[u8]) -> Result<&LinkedFile, CodeRefusal> {
        let file = self.listed(path)?;
        match &file.level {
            FileLevel::Symbols => Ok(file),
            FileLevel::FileOnly(why) => Err(CodeRefusal::FileLevelOnly {
                path: path.to_vec(),
                why: why.clone(),
            }),
        }
    }

    /// The innermost symbol of the unit that holds byte `at`.
    fn within(&self, unit: u32, at: u32) -> Option<Vec<u8>> {
        let path = &self.graph.units.get(unit as usize)?.path;
        self.files
            .get(path)?
            .symbols
            .iter()
            .filter(|s| s.start <= at && at < s.end)
            .min_by_key(|s| s.end - s.start)
            .map(|s| s.name.clone())
    }
}

fn class_of(class: GraphClass) -> SeamClass {
    match class {
        GraphClass::Hard => SeamClass::Hard,
        GraphClass::Soft => SeamClass::Soft,
        GraphClass::Use => SeamClass::Use,
        GraphClass::Abi => SeamClass::Abi,
        GraphClass::File => SeamClass::File,
    }
}

impl CodePort for LinkedCode {
    fn graph_digest(&self) -> Digest32 {
        self.digest
    }

    fn c_family(&self) -> bool {
        c_family_enabled()
    }

    fn file(&self, path: &[u8]) -> Result<FileFact, CodeRefusal> {
        let file = self.listed(path)?;
        Ok(FileFact {
            path: path.to_vec(),
            key: file.key,
            byte_len: file.bytes.len() as u64,
            level: file.level.clone(),
        })
    }

    fn symbols_of(&self, path: &[u8]) -> Result<Vec<SymbolFact>, CodeRefusal> {
        Ok(self.at_symbols(path)?.symbols.clone())
    }

    fn seams(&self, changed: &[(Vec<u8>, Vec<u8>)]) -> Result<Vec<CodeSeam>, CodeRefusal> {
        self.seams_of(changed, false).map(|(seams, _)| seams)
    }

    fn outside_digest(&self, path: &[u8], cuts: &[(u32, u32)]) -> Result<Digest32, CodeRefusal> {
        let file = self.listed(path)?;
        outside_digest_of(&file.bytes, cuts).ok_or(CodeRefusal::BadSpan {
            path: path.to_vec(),
            byte_len: file.bytes.len() as u64,
        })
    }

    fn bytes(&self, path: &[u8]) -> Result<Vec<u8>, CodeRefusal> {
        Ok(self.listed(path)?.bytes.clone())
    }
}

#[cfg(test)]
mod tests {
    //! Provenance: written in this repository, packet of the planted
    //! faults, 2026-12-30.

    use super::trait_of_impl;

    #[test]
    fn the_trait_of_an_impl_name_is_the_last_word_of_its_path() {
        let of = |name: &str| {
            trait_of_impl(name.as_bytes()).map(|t| String::from_utf8_lossy(t).into_owned())
        };
        assert_eq!(of("<impl Port for T>").as_deref(), Some("Port"));
        assert_eq!(of("m::<impl a::Port<X> for T>").as_deref(), Some("Port"));
        assert_eq!(
            of("<impl a::Port<for<'a> fn()> for T>").as_deref(),
            Some("Port")
        );
        // No trait, even where the type is written with a space.
        assert_eq!(of("<impl dyn Tr>"), None);
        assert_eq!(of("<impl T>"), None);
        assert_eq!(of("plain"), None);
    }
}
