//! The in-memory code graph of the tests (the documentation of
//! [`super`]). Behind the feature `test-seam`.
//!
//! Provenance: written in this repository (packet CODE-4, 2026-12-19), moved
//! out of `code.rs` unchanged on 2026-12-25 (crate audit HAR-7). No code from
//! other repositories.

use super::*;
use crate::agent::workspace::file_key;
use std::collections::BTreeMap;

/// A link of a [`MemoryCode`]. A site is a path and a byte span of that
/// file; a target is a path and an in-file name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemoryLink {
    /// A `match` whose arms name `on` (an enum), proven.
    Match {
        on: (Vec<u8>, Vec<u8>),
        site: (Vec<u8>, u32, u32),
        catch_all: bool,
    },
    /// A proven reference to `to`.
    Use {
        to: (Vec<u8>, Vec<u8>),
        site: (Vec<u8>, u32, u32),
    },
    /// A method call by name: no receiver type, never proven.
    MethodCall {
        name: Vec<u8>,
        site: (Vec<u8>, u32, u32),
    },
    /// A path that resolved to nothing in scope; the names it writes.
    Unresolved {
        names: Vec<Vec<u8>>,
        site: (Vec<u8>, u32, u32),
    },
    /// A path with two or more candidates. `matches` is true when the
    /// path is a match arm.
    Ambiguous {
        candidates: Vec<(Vec<u8>, Vec<u8>)>,
        site: (Vec<u8>, u32, u32),
        matches: bool,
    },
    /// A proven ABI join of a Rust `extern "C"` item and a C-family
    /// declaration of the same name.
    Abi {
        rust: (Vec<u8>, Vec<u8>),
        c: (Vec<u8>, Vec<u8>),
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MemorySymbol {
    name: Vec<u8>,
    kind: SymbolKind,
    start: u32,
    end: u32,
    surface_end: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MemoryFile {
    bytes: Vec<u8>,
    floor: Option<String>,
    symbols: Vec<MemorySymbol>,
}

/// A code graph held in memory (the module docs). Its digests are of raw
/// bytes: a symbol's body digest is SHA-256 of its span's bytes and its
/// surface digest is SHA-256 of the head of the span that was declared its
/// surface, so, unlike `om-code`'s token digests, a comment inside an item
/// moves them. Its graph digest is SHA-256 of a canonical listing of its
/// files, symbols and links.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryCode {
    commit: Vec<u8>,
    c_family: bool,
    files: BTreeMap<Vec<u8>, MemoryFile>,
    links: Vec<MemoryLink>,
}

fn find_once(hay: &[u8], needle: &[u8]) -> Result<usize, String> {
    let mut found = hay
        .windows(needle.len().max(1))
        .enumerate()
        .filter(|(_, w)| *w == needle)
        .map(|(i, _)| i);
    match (found.next(), found.next()) {
        (Some(i), None) if !needle.is_empty() => Ok(i),
        (None, _) => Err(format!(
            "the text {:?} is not in the file",
            String::from_utf8_lossy(needle)
        )),
        (Some(_), _) => Err(format!(
            "the text {:?} is empty or is in the file more than once",
            String::from_utf8_lossy(needle)
        )),
    }
}

impl MemoryCode {
    /// An empty graph at a declared commit (the commit enters each file
    /// key, as a workspace's does).
    pub fn new(commit: &[u8], c_family: bool) -> MemoryCode {
        MemoryCode {
            commit: commit.to_vec(),
            c_family,
            files: BTreeMap::new(),
            links: Vec::new(),
        }
    }

    /// Adds a file with its bytes. A path given twice is refused.
    pub fn add_file(&mut self, path: &str, bytes: &[u8]) -> Result<(), String> {
        let fresh = self.files.insert(
            path.as_bytes().to_vec(),
            MemoryFile {
                bytes: bytes.to_vec(),
                floor: None,
                symbols: Vec::new(),
            },
        );
        match fresh {
            None => Ok(()),
            Some(_) => Err(format!("the file {path} is in the graph already")),
        }
    }

    /// Keeps a file at file level, with the reason. Its symbols are
    /// dropped; it then matches a seam query by the identifiers its bytes
    /// write.
    pub fn set_floor(&mut self, path: &str, why: &str) -> Result<(), String> {
        let f = self
            .files
            .get_mut(path.as_bytes())
            .ok_or_else(|| format!("the file {path} is not in the graph"))?;
        f.floor = Some(why.to_string());
        f.symbols.clear();
        Ok(())
    }

    /// Adds a symbol of `path`: `item` is the item's whole text, which
    /// must be in the file exactly once (its position is the span), and
    /// `surface` is the head of `item` a user depends on (a function's
    /// signature; the whole item for an enum or a struct).
    pub fn add_symbol(
        &mut self,
        path: &str,
        name: &str,
        kind: SymbolKind,
        item: &str,
        surface: &str,
    ) -> Result<(), String> {
        if !item.starts_with(surface) || surface.is_empty() {
            return Err(format!(
                "the surface of {name} is not a non-empty head of its item"
            ));
        }
        let f = self
            .files
            .get_mut(path.as_bytes())
            .ok_or_else(|| format!("the file {path} is not in the graph"))?;
        if f.floor.is_some() {
            return Err(format!(
                "the file {path} is at file level and holds no symbol"
            ));
        }
        let start = find_once(&f.bytes, item.as_bytes())?;
        let sym = MemorySymbol {
            name: name.as_bytes().to_vec(),
            kind,
            start: start as u32,
            end: (start + item.len()) as u32,
            surface_end: (start + surface.len()) as u32,
        };
        if f.symbols.contains(&sym) {
            return Err(format!("the symbol {name} is stated twice"));
        }
        f.symbols.push(sym);
        f.symbols.sort_by(|a, b| {
            (a.start, a.end, a.kind, &a.name).cmp(&(b.start, b.end, b.kind, &b.name))
        });
        Ok(())
    }

    /// The span of `text` in `path`, where it is exactly once: a site.
    pub fn site(&self, path: &str, text: &str) -> Result<(Vec<u8>, u32, u32), String> {
        let f = self
            .files
            .get(path.as_bytes())
            .ok_or_else(|| format!("the file {path} is not in the graph"))?;
        let start = find_once(&f.bytes, text.as_bytes())?;
        Ok((
            path.as_bytes().to_vec(),
            start as u32,
            (start + text.len()) as u32,
        ))
    }

    /// Adds a link. Every target must be a symbol of the graph and every
    /// site must lie in a file of it.
    pub fn add_link(&mut self, link: MemoryLink) -> Result<(), String> {
        let has = |t: &(Vec<u8>, Vec<u8>)| {
            self.files
                .get(&t.0)
                .is_some_and(|f| f.symbols.iter().any(|s| s.name == t.1))
        };
        let in_file = |s: &(Vec<u8>, u32, u32)| {
            self.files
                .get(&s.0)
                .is_some_and(|f| s.1 <= s.2 && s.2 as usize <= f.bytes.len())
        };
        let ok = match &link {
            MemoryLink::Match { on, site, .. } => has(on) && in_file(site),
            MemoryLink::Use { to, site } => has(to) && in_file(site),
            MemoryLink::MethodCall { name, site } => !name.is_empty() && in_file(site),
            MemoryLink::Unresolved { names, site } => !names.is_empty() && in_file(site),
            MemoryLink::Ambiguous {
                candidates, site, ..
            } => candidates.len() >= 2 && candidates.iter().all(has) && in_file(site),
            MemoryLink::Abi { rust, c } => has(rust) && has(c),
        };
        if !ok {
            return Err(format!(
                "a link names a symbol or a site the graph does not hold: {link:?}"
            ));
        }
        self.links.push(link);
        Ok(())
    }

    fn fact(&self, path: &[u8], f: &MemoryFile, s: &MemorySymbol) -> SymbolFact {
        let (a, b, c) = (s.start as usize, s.end as usize, s.surface_end as usize);
        let tagged = |domain: &[u8], bytes: &[u8]| {
            let mut pre = domain.to_vec();
            pre.push(0);
            pre.push(s.kind.tag());
            pre.extend_from_slice(bytes);
            sha256(&pre)
        };
        SymbolFact {
            path: path.to_vec(),
            name: s.name.clone(),
            kind: s.kind,
            start: s.start,
            end: s.end,
            line: 1 + f.bytes[..a].iter().filter(|x| **x == b'\n').count() as u32,
            file_key: file_key(path, &self.commit, &f.bytes),
            surface: tagged(b"om-memory-code-surface-v1", &f.bytes[a..c]),
            body: tagged(b"om-memory-code-body-v1", &f.bytes[a..b]),
        }
    }

    fn listed(&self, path: &[u8]) -> Result<&MemoryFile, CodeRefusal> {
        self.files.get(path).ok_or_else(|| CodeRefusal::NoSuchFile {
            path: path.to_vec(),
        })
    }

    /// The innermost symbol of the site's file that holds the site.
    fn within(&self, site: &(Vec<u8>, u32, u32)) -> Option<Vec<u8>> {
        self.files.get(&site.0).and_then(|f| {
            f.symbols
                .iter()
                .filter(|s| s.start <= site.1 && site.2 <= s.end)
                .min_by_key(|s| s.end - s.start)
                .map(|s| s.name.clone())
        })
    }

    fn line_of(&self, site: &(Vec<u8>, u32, u32)) -> u32 {
        self.files.get(&site.0).map_or(1, |f| {
            1 + f.bytes[..site.1 as usize]
                .iter()
                .filter(|x| **x == b'\n')
                .count() as u32
        })
    }
}

/// The identifiers a byte string writes (ASCII letters, digits and `_`,
/// not starting with a digit), each once.
fn identifiers(bytes: &[u8]) -> BTreeSet<&[u8]> {
    let mut out = BTreeSet::new();
    let word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut i = 0;
    while i < bytes.len() {
        if word(bytes[i]) {
            let start = i;
            while i < bytes.len() && word(bytes[i]) {
                i += 1;
            }
            if !bytes[start].is_ascii_digit() {
                out.insert(&bytes[start..i]);
            }
        } else {
            i += 1;
        }
    }
    out
}

impl CodePort for MemoryCode {
    fn graph_digest(&self) -> Digest32 {
        let mut pre = b"om-memory-code-graph-v1\0".to_vec();
        let put = |pre: &mut Vec<u8>, b: &[u8]| {
            pre.extend_from_slice(&(b.len() as u32).to_le_bytes());
            pre.extend_from_slice(b);
        };
        pre.push(u8::from(self.c_family));
        for (path, f) in &self.files {
            put(&mut pre, path);
            pre.extend_from_slice(&file_key(path, &self.commit, &f.bytes).0);
            put(&mut pre, f.floor.as_deref().unwrap_or("").as_bytes());
            pre.extend_from_slice(&(f.symbols.len() as u32).to_le_bytes());
            for s in &f.symbols {
                let fact = self.fact(path, f, s);
                put(&mut pre, &s.name);
                pre.push(s.kind.tag());
                pre.extend_from_slice(&s.start.to_le_bytes());
                pre.extend_from_slice(&s.end.to_le_bytes());
                pre.extend_from_slice(&fact.surface.0);
                pre.extend_from_slice(&fact.body.0);
            }
        }
        let mut links: Vec<Vec<u8>> = self
            .links
            .iter()
            .map(|l| format!("{l:?}").into_bytes())
            .collect();
        links.sort();
        for l in &links {
            put(&mut pre, l);
        }
        sha256(&pre)
    }

    fn c_family(&self) -> bool {
        self.c_family
    }

    fn file(&self, path: &[u8]) -> Result<FileFact, CodeRefusal> {
        let f = self.listed(path)?;
        Ok(FileFact {
            path: path.to_vec(),
            key: file_key(path, &self.commit, &f.bytes),
            byte_len: f.bytes.len() as u64,
            level: match &f.floor {
                Some(why) => FileLevel::FileOnly(why.clone()),
                None => FileLevel::Symbols,
            },
        })
    }

    fn symbols_of(&self, path: &[u8]) -> Result<Vec<SymbolFact>, CodeRefusal> {
        let f = self.listed(path)?;
        if let Some(why) = &f.floor {
            return Err(CodeRefusal::FileLevelOnly {
                path: path.to_vec(),
                why: why.clone(),
            });
        }
        Ok(f.symbols.iter().map(|s| self.fact(path, f, s)).collect())
    }

    fn seams(&self, changed: &[(Vec<u8>, Vec<u8>)]) -> Result<Vec<CodeSeam>, CodeRefusal> {
        let mut kinds: Vec<(&[u8], &[u8], SymbolKind)> = Vec::new();
        for (path, name) in changed {
            for s in self.symbol(path, name)? {
                kinds.push((path, name, s.kind));
            }
        }
        let all: Vec<(&[u8], &[u8], SymbolKind)> = self
            .files
            .iter()
            .flat_map(|(p, f)| {
                f.symbols
                    .iter()
                    .map(move |s| (p.as_slice(), s.name.as_slice(), s.kind))
            })
            .collect();
        let is = |t: &(Vec<u8>, Vec<u8>)| changed.contains(t);
        let names: BTreeSet<&[u8]> = changed.iter().map(|(_, n)| last_name(n)).collect();
        let methods: BTreeSet<Vec<u8>> =
            kinds.iter().flat_map(|c| method_names(*c, &all)).collect();
        let text = |t: &(Vec<u8>, Vec<u8>)| String::from_utf8_lossy(&t.1).into_owned();
        let at = |class: SeamClass, site: &(Vec<u8>, u32, u32), why: String| CodeSeam {
            class,
            path: site.0.clone(),
            line: self.line_of(site),
            start: site.1,
            end: site.2,
            within: self.within(site),
            why,
        };
        let whole = |path: &[u8], why: String| CodeSeam {
            class: SeamClass::File,
            path: path.to_vec(),
            line: 0,
            start: 0,
            end: 0,
            within: None,
            why,
        };
        let mut out: Vec<CodeSeam> = Vec::new();
        for l in &self.links {
            match l {
                MemoryLink::Match {
                    on,
                    site,
                    catch_all,
                } if is(on) => out.push(at(
                    if *catch_all {
                        SeamClass::Soft
                    } else {
                        SeamClass::Hard
                    },
                    site,
                    format!(
                        "match on {}{}",
                        text(on),
                        if *catch_all {
                            " with a catch-all arm"
                        } else {
                            ""
                        }
                    ),
                )),
                MemoryLink::Use { to, site } if is(to) => {
                    out.push(at(SeamClass::Use, site, format!("refers to {}", text(to))))
                }
                MemoryLink::MethodCall { name, site } if methods.contains(name) => {
                    out.push(whole(
                        &site.0,
                        format!(
                            "line {}: a method call .{}() has no receiver type; it may reach a method of the changed symbol",
                            self.line_of(site),
                            String::from_utf8_lossy(name)
                        ),
                    ))
                }
                MemoryLink::Unresolved { names: written, site }
                    if written.iter().any(|n| names.contains(n.as_slice())) =>
                {
                    out.push(whole(
                        &site.0,
                        format!(
                            "line {}: an unresolved path writes the changed name",
                            self.line_of(site)
                        ),
                    ))
                }
                MemoryLink::Ambiguous {
                    candidates,
                    site,
                    matches,
                } if candidates.iter().any(is) => {
                    if *matches {
                        out.push(at(
                            SeamClass::Soft,
                            site,
                            format!(
                                "match whose arm is ambiguous ({} candidates, the changed symbol among them)",
                                candidates.len()
                            ),
                        ));
                    }
                    out.push(whole(
                        &site.0,
                        format!(
                            "line {}: an ambiguous path ({} candidates, the changed symbol among them)",
                            self.line_of(site),
                            candidates.len()
                        ),
                    ))
                }
                MemoryLink::Abi { rust, c } if is(rust) || is(c) => {
                    let other = if is(rust) { c } else { rust };
                    if let Some(s) = self
                        .files
                        .get(&other.0)
                        .and_then(|f| f.symbols.iter().find(|s| s.name == other.1))
                    {
                        out.push(at(
                            SeamClass::Abi,
                            &(other.0.clone(), s.start, s.end),
                            format!(
                                "{} is joined to it by name (signatures are not compared)",
                                text(other)
                            ),
                        ));
                    }
                }
                MemoryLink::Match { .. }
                | MemoryLink::Use { .. }
                | MemoryLink::MethodCall { .. }
                | MemoryLink::Unresolved { .. }
                | MemoryLink::Ambiguous { .. }
                | MemoryLink::Abi { .. } => {}
            }
        }
        for (path, f) in &self.files {
            if let Some(why) = &f.floor {
                let written = identifiers(&f.bytes);
                if names.iter().any(|n| written.contains(n)) {
                    out.push(whole(
                        path,
                        format!("the file is at file level ({why}) and writes the changed name"),
                    ));
                }
            }
        }
        out.sort();
        out.dedup();
        // One FILE line for each file: the first reason.
        let mut kept: Vec<CodeSeam> = Vec::new();
        for s in out {
            if s.class == SeamClass::File
                && kept
                    .iter()
                    .any(|k| k.class == SeamClass::File && k.path == s.path)
            {
                continue;
            }
            kept.push(s);
        }
        Ok(kept)
    }

    fn outside_digest(&self, path: &[u8], cuts: &[(u32, u32)]) -> Result<Digest32, CodeRefusal> {
        let f = self.listed(path)?;
        outside_digest_of(&f.bytes, cuts).ok_or(CodeRefusal::BadSpan {
            path: path.to_vec(),
            byte_len: f.bytes.len() as u64,
        })
    }

    fn bytes(&self, path: &[u8]) -> Result<Vec<u8>, CodeRefusal> {
        Ok(self.listed(path)?.bytes.clone())
    }
}
