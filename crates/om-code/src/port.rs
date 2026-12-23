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
//! - a C-family file kept at the file floor (`.mm`, `.metal`, a file whose
//!   preprocessor guards its items);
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

use crate::link::{graph_digest, line_starts, link, LinkUnit};
use crate::manifest::read_workspace;
use crate::seams::{enum_seams, method_floor, symbol_seams, Seam, SeamClass as GraphClass};
use crate::{c_family_enabled, classify, facts_digest, line_of_starts, FileClass};
use om_harness::agent::code::{
    method_names, outside_digest_of, CodePort, CodeRefusal, CodeSeam, FileFact, FileLevel,
    SeamClass, SymbolFact,
};
use om_harness::agent::workspace::file_key;
use om_harness::ir::code_graph::{ParseStatus, SymbolKind};
use om_harness::ir::code_link::{CodeGraph, UnitStanding};
use om_ir::digest::Digest32;
use std::collections::{BTreeMap, BTreeSet};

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

/// What [`LinkedCode::build`] could not do, in words that name the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildError(pub String);

impl std::fmt::Display for BuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "code graph: {}", self.0)
    }
}

impl std::error::Error for BuildError {}

impl LinkedCode {
    /// Indexes and links `paths` (every listed path of the tree: the code
    /// files, the Cargo manifests the workspace is read from, and whatever
    /// else is listed, which is not read). `read` gives a listed file's
    /// bytes. `commit` is the declared commit every file key names.
    ///
    /// With the `c-family` feature the C-family files are parsed; without
    /// it they are not read and are at file level only.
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

    /// How many C-family files were listed and not read (the build has no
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
        let mut enums: Vec<u32> = Vec::new();
        let mut ids: Vec<u32> = Vec::new();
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
                ids.push(*id);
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
        let mut seams: Vec<Seam> = Vec::new();
        if !enums.is_empty() {
            seams.extend(enum_seams(&self.graph, &enums));
        }
        seams.extend(symbol_seams(&self.graph, &ids));
        seams.extend(method_floor(&self.graph, &methods));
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
        Ok(out)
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
