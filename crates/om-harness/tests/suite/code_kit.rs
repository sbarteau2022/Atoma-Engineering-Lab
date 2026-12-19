//! A small code graph for the CODE-4 tests: [`code_of`] reads a list of
//! files by fixed, stated rules and builds an in-memory graph
//! ([`om_harness::agent::code::MemoryCode`]) from their bytes, so the graph
//! of a changed tree is built the same way as the graph of its base and no
//! answer is written by hand. It is not a Rust parser; the fixtures are
//! written to its rules:
//!
//! - a `.rs` file is read; a `.c` file is kept at file level; any other
//!   path is no file of the graph;
//! - an item starts at a line in column 0 that begins `pub enum `,
//!   `pub struct `, `pub fn `, `fn ` or `impl `, and ends at the next line
//!   that is exactly `}` (or on its own line when that line ends in `}` or
//!   `;`);
//! - inside an `impl T {` block a line beginning with four spaces and
//!   `pub fn ` or `fn ` starts a method `<impl T>::name`, which ends at the
//!   next line that is exactly four spaces and `}`;
//! - a function's surface is its first line up to ` {`; any other item's
//!   surface is the item;
//! - a name resolves, in a file, to that file's own definition of it;
//!   else to `src/<m>.rs`'s when the file holds `use crate::<m>::Name;` and
//!   that file defines it; else to the one file of the tree that defines
//!   it; else it is ambiguous among every file that does;
//! - a `match` runs from the word to the next line holding only its own
//!   indentation and `}`; it is a match on each enum whose name it writes
//!   before `::` (with a catch-all arm when it holds `_ =>`), an ambiguous
//!   one when the name is;
//! - a line `use ...::Name;` refers to `Name` when it resolves;
//! - `.name(` is a method call by name;
//! - `word!(...)` on one line is a macro call that is not looked into: the
//!   identifiers inside it are unresolved names.
//!
//! Provenance: written in this repository (packet CODE-4, 2026-12-19). No
//! code from other repositories.

use super::agent_graph::{Files, COMMIT};
use om_harness::agent::code::{MemoryCode, MemoryLink, SymbolKind};
use om_harness::agent::slice::Manifest;
use std::collections::BTreeMap;

/// One item found: its name, kind, span and surface length.
struct Item {
    name: String,
    kind: SymbolKind,
    start: usize,
    end: usize,
    surface: usize,
}

fn word_after<'a>(line: &'a str, prefix: &str) -> Option<&'a str> {
    let rest = line.strip_prefix(prefix)?;
    let end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(rest.len());
    (end > 0).then(|| &rest[..end])
}

/// The items of one `.rs` text, by the module's rules.
fn items(text: &str) -> Vec<Item> {
    let mut out = Vec::new();
    let mut lines: Vec<(usize, &str)> = Vec::new();
    let mut at = 0;
    for line in text.split_inclusive('\n') {
        lines.push((at, line.trim_end_matches('\n')));
        at += line.len();
    }
    let end_of = |from: usize, close: &str| -> usize {
        let (start, first) = lines[from];
        if first.ends_with('}') || first.ends_with(';') {
            return start + first.len();
        }
        lines[from + 1..]
            .iter()
            .find(|(_, l)| *l == close)
            .map(|(s, l)| s + l.len())
            .unwrap_or_else(|| panic!("the item at byte {start} has no closing line {close:?}"))
    };
    let mut i = 0;
    while i < lines.len() {
        let (start, line) = lines[i];
        let found = [
            ("pub enum ", SymbolKind::Enum),
            ("pub struct ", SymbolKind::Struct),
            ("pub fn ", SymbolKind::Function),
            ("fn ", SymbolKind::Function),
            ("impl ", SymbolKind::Impl),
        ]
        .into_iter()
        .find_map(|(prefix, kind)| word_after(line, prefix).map(|w| (w, kind)));
        let Some((word, kind)) = found else {
            i += 1;
            continue;
        };
        let end = end_of(i, "}");
        let surface = match kind {
            SymbolKind::Function => line.find(" {").unwrap_or(line.len()),
            _ => end - start,
        };
        let name = match kind {
            SymbolKind::Impl => format!("<impl {word}>"),
            _ => word.to_string(),
        };
        if kind == SymbolKind::Impl {
            let mut j = i + 1;
            while j < lines.len() && lines[j].0 < end {
                let (ms, ml) = lines[j];
                let method = word_after(ml, "    pub fn ").or_else(|| word_after(ml, "    fn "));
                if let Some(m) = method {
                    out.push(Item {
                        name: format!("{name}::{m}"),
                        kind: SymbolKind::Function,
                        start: ms + 4,
                        end: end_of(j, "    }"),
                        surface: ml.find(" {").unwrap_or(ml.len()) - 4,
                    });
                }
                j += 1;
            }
        }
        out.push(Item {
            name,
            kind,
            start,
            end,
            surface,
        });
        while i < lines.len() && lines[i].0 < end {
            i += 1;
        }
    }
    out
}

/// The identifiers of a text.
fn idents(text: &str) -> Vec<&str> {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|w| !w.is_empty() && !w.as_bytes()[0].is_ascii_digit())
        .collect()
}

/// The code graph of `files` (path and text), by the module's rules.
pub(super) fn code_of(files: &[(&str, &str)]) -> MemoryCode {
    let mut g = MemoryCode::new(&COMMIT, false);
    // Where each enum, struct and free function is defined.
    let mut defined: BTreeMap<String, Vec<(String, SymbolKind)>> = BTreeMap::new();
    for (path, text) in files {
        if path.ends_with(".c") {
            g.add_file(path, text.as_bytes()).unwrap();
            g.set_floor(path, "this build has no C-family parser")
                .unwrap();
            continue;
        }
        if !path.ends_with(".rs") {
            continue;
        }
        g.add_file(path, text.as_bytes()).unwrap();
        for item in items(text) {
            g.add_symbol(
                path,
                &item.name,
                item.kind,
                &text[item.start..item.end],
                &text[item.start..item.start + item.surface],
            )
            .unwrap_or_else(|e| panic!("{path}: {e}"));
            if !item.name.contains("::") && item.kind != SymbolKind::Impl {
                defined
                    .entry(item.name.clone())
                    .or_default()
                    .push((path.to_string(), item.kind));
            }
        }
    }
    let target = |path: &str, name: &str| (path.as_bytes().to_vec(), name.as_bytes().to_vec());
    for (path, text) in files {
        if !path.ends_with(".rs") {
            continue;
        }
        let site = |start: usize, end: usize| (path.as_bytes().to_vec(), start as u32, end as u32);
        // The files a name may mean here, by the module's rule.
        let resolve = |name: &str| -> Vec<String> {
            let Some(defs) = defined.get(name) else {
                return Vec::new();
            };
            if defs.iter().any(|(p, _)| p == path) {
                return vec![path.to_string()];
            }
            let imported = text.lines().find_map(|l| {
                let module = l
                    .strip_prefix("use crate::")?
                    .strip_suffix(&format!("::{name};"))?;
                let file = format!("src/{module}.rs");
                defs.iter().any(|(p, _)| *p == file).then_some(file)
            });
            match imported {
                Some(file) => vec![file],
                None => defs.iter().map(|(p, _)| p.clone()).collect(),
            }
        };
        let mut at = 0;
        for line in text.split_inclusive('\n') {
            let start = at;
            at += line.len();
            let body = line.trim_end_matches('\n');
            // A macro call on one line: not looked into.
            if let Some(bang) = body.find("!(") {
                let names: Vec<Vec<u8>> = idents(&body[bang + 2..])
                    .into_iter()
                    .map(|w| w.as_bytes().to_vec())
                    .collect();
                if !names.is_empty() {
                    g.add_link(MemoryLink::Unresolved {
                        names,
                        site: site(start, start + body.len()),
                    })
                    .unwrap();
                }
                continue;
            }
            if let Some(name) = body
                .strip_prefix("use ")
                .and_then(|r| r.strip_suffix(';'))
                .and_then(|r| r.rsplit("::").next())
            {
                if let [def] = resolve(name).as_slice() {
                    g.add_link(MemoryLink::Use {
                        to: target(def, name),
                        site: site(start, start + body.len()),
                    })
                    .unwrap();
                }
            }
            let mut from = 0;
            while let Some(dot) = body[from..].find('.') {
                let rest = &body[from + dot + 1..];
                let len = rest
                    .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .unwrap_or(rest.len());
                if len > 0 && rest[len..].starts_with('(') {
                    let s = start + from + dot;
                    g.add_link(MemoryLink::MethodCall {
                        name: rest.as_bytes()[..len].to_vec(),
                        site: site(s, s + 1 + len + 1),
                    })
                    .unwrap();
                }
                from += dot + 1;
            }
            if let Some(m) = body.find("match ") {
                let indent = &body[..body.len() - body.trim_start().len()];
                let close = format!("\n{indent}}}");
                let open = start + m;
                let end = text[open..]
                    .find(&close)
                    .map(|e| open + e + close.len())
                    .unwrap_or_else(|| panic!("{path}: the match at byte {open} is not closed"));
                let block = &text[open..end];
                let catch_all = block.contains("_ =>");
                for (name, defs) in &defined {
                    if !defs.iter().all(|(_, k)| *k == SymbolKind::Enum)
                        || !block.contains(&format!("{name}::"))
                    {
                        continue;
                    }
                    match resolve(name).as_slice() {
                        [def] => g.add_link(MemoryLink::Match {
                            on: target(def, name),
                            site: site(open, end),
                            catch_all,
                        }),
                        many => g.add_link(MemoryLink::Ambiguous {
                            candidates: many.iter().map(|def| target(def, name)).collect(),
                            site: site(open, end),
                            matches: true,
                        }),
                    }
                    .unwrap();
                }
            }
        }
    }
    g
}

/// A tree: its files, the workspace port over them, its manifest (workspace
/// `ws`, the suite's commit, no exclusion) and its code graph.
pub(super) struct Tree {
    pub(super) files: Files,
    pub(super) manifest: Manifest,
    pub(super) code: MemoryCode,
}

pub(super) fn tree(files: &[(&str, &str)]) -> Tree {
    let mut ws = Files::new(files);
    let manifest = Manifest::build(&mut ws, b"ws", &COMMIT, &[]).unwrap();
    ws.asked.clear();
    Tree {
        files: ws,
        manifest,
        code: code_of(files),
    }
}

/// `files` with the text of `path` replaced (or the file added).
pub(super) fn with_file<'a>(
    files: &[(&'a str, &'a str)],
    path: &'a str,
    text: &'a str,
) -> Vec<(&'a str, &'a str)> {
    let mut out: Vec<(&str, &str)> = files.iter().copied().filter(|(p, _)| *p != path).collect();
    out.push((path, text));
    out.sort();
    out
}
