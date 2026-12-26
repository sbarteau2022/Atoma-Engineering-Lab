//! Seams over a linked graph (R22 card section 22, D7, D8; packet CODE-2):
//! given a changed symbol, or an enum that gained a variant, the sites that
//! depend on it, each with how sure the graph is.
//!
//! Provenance: written in this repository, packet CODE-2, 2026-12-19; no
//! source carried.
//!
//! # For an enum that gained a variant ([`enum_seams`])
//!
//! - HARD: a `matches_on` link to the enum that is proven and whose match
//!   has no catch-all arm. The build stops there.
//! - SOFT: a proven `matches_on` link whose match catches all (the build
//!   passes and the new case falls through), and a claimed `matches_on`
//!   link whose candidates include the enum or one of its variants.
//! - FILE (the sound floor, D7): every file where the graph cannot rule a
//!   dependency out: a claimed link of any kind whose ambiguous or unproven
//!   candidates include the enum or a variant; an unresolved link whose path
//!   names the enum or a variant by any segment; a hole of any kind whose
//!   names include one of them; and every refused file. An ambiguous or
//!   unresolved site is never dropped: it widens to its file.
//!
//! # For a changed symbol ([`symbol_seams`])
//!
//! USE: every proven link to it (and to every definition sharing its
//! identity). FILE: as above, with the symbol's own name.
//!
//! # Across the ABI and inside the C family (packet CODE-3)
//!
//! - ABI: a proven `abi` link, read both ways. A changed C-family
//!   declaration marks the Rust `extern "C"` item joined to it by name; a
//!   changed Rust `extern "C"` item marks the C-family declaration. The
//!   link proves a shared name and nothing about signatures, so the seam
//!   says where to look, not that the two disagree.
//! - FILE, for an `abi` link that is not proven: an ambiguous or unproven
//!   one whose candidates include the changed C-family symbol marks the
//!   Rust file; one that starts at the changed Rust item marks the file of
//!   every candidate, and its name is looked for in the holes (so a
//!   floored C-family file that writes it is marked).
//! - FILE, for a changed C-family symbol (the floor of the C family, where
//!   calls and uses inside function bodies are not facts): its own file;
//!   every C-family file that declares the same name; every C-family file
//!   whose `#include` lines reach one of those, directly or through other
//!   files, by any candidate of the claimed `includes` links; and, through
//!   the holes, every floored file that writes the name and every refused
//!   file. A use built by token pasting in a floored file, and an include
//!   whose operand is a macro, escape this (limits, stated).
//!
//! [`enum_seams`] is for a Rust enum. A C-family `switch` is not a fact of
//! this build, so for a C-family enum there is no HARD or SOFT seam to
//! find: [`refuse_c_family_enum`] is the typed refusal the command line
//! gives, and the function itself answers with the C-family floor above.
//!
//! Unresolved paths, method calls and hole names are compared after a
//! leading `r#` is stripped; an alias that
//! renames a variant through an import that did resolve is followed by the
//! resolution itself, so only a renaming hidden in a hole escapes, and a
//! hole is file level already only when it writes one of the names (a
//! limit, stated).

use crate::code_graph::{Language, SymbolKind};
use crate::code_link::{CodeGraph, HoleKind, LinkKind, Standing};
use std::collections::BTreeSet;
use std::fmt;

/// How sure a seam is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SeamClass {
    Hard,
    Soft,
    Use,
    /// The other side of a proven `abi` link: the same name across the
    /// language boundary, signatures not compared.
    Abi,
    File,
}

impl SeamClass {
    pub fn name(self) -> &'static str {
        match self {
            SeamClass::Hard => "hard",
            SeamClass::Soft => "soft",
            SeamClass::Use => "use",
            SeamClass::Abi => "abi",
            SeamClass::File => "file",
        }
    }
}

/// One seam: its class, the unit (index into the graph's units), the line
/// and span of the site (the whole file for a file-level seam: line 0 and
/// an empty span), and why, in words.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Seam {
    pub class: SeamClass,
    pub unit: u32,
    pub line: u32,
    pub start: u32,
    pub end: u32,
    pub why: String,
}

/// A symbol named as `<crate root>::<qualified path>` (the root alone for a
/// crate's root module): every definition with that root, path and, when
/// given, kind. Several when `cfg` twins share the identity. A library's
/// root may be written as its package name or as the crate name Rust code
/// uses (`-` as `_`).
pub fn find_symbols(g: &CodeGraph, name: &str, kind: Option<SymbolKind>) -> Vec<u32> {
    let (root, qpath) = match name.split_once("::") {
        Some((r, q)) => (r, q),
        None => (name, ""),
    };
    let root_matches = |c: &[u8]| {
        c == root.as_bytes()
            || (!c.contains(&b'#')
                && c.len() == root.len()
                && c.iter()
                    .zip(root.bytes())
                    .all(|(a, b)| a == &b || (*a == b'-' && b == b'_')))
    };
    g.symbols
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            g.crates
                .get(s.krate as usize)
                .is_some_and(|c| root_matches(&c.root))
                && s.qpath == qpath.as_bytes()
                && kind.is_none_or(|k| s.kind == k)
        })
        .map(|(i, _)| i as u32)
        .collect()
}

fn in_c_family(g: &CodeGraph, sym: u32) -> bool {
    g.symbols
        .get(sym as usize)
        .and_then(|s| g.units.get(s.unit as usize))
        .is_some_and(|u| u.language == Language::CFamily)
}

/// An enum query that names a C-family enum.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CFamilyEnum {
    /// The file that defines it.
    pub path: String,
    pub line: u32,
}

impl fmt::Display for CFamilyEnum {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the enum is a C-family one ({}:{}): a `switch` is not a fact of this build, so no match site can be listed; ask with --symbol for the file-level floor",
            self.path, self.line
        )
    }
}

impl std::error::Error for CFamilyEnum {}

/// Refuses an enum query when one of `enums` is defined in a C-family
/// unit, naming the first.
pub fn refuse_c_family_enum(g: &CodeGraph, enums: &[u32]) -> Result<(), CFamilyEnum> {
    for &e in enums {
        if in_c_family(g, e) {
            let s = &g.symbols[e as usize];
            return Err(CFamilyEnum {
                path: String::from_utf8_lossy(&g.units[s.unit as usize].path).into_owned(),
                line: s.line,
            });
        }
    }
    Ok(())
}

/// The file-level floor of the C family for the C-family symbols among
/// `defs`: their files, the files that declare the same names, and every
/// file whose includes reach one of those.
fn c_family_floor(g: &CodeGraph, defs: &BTreeSet<u32>, out: &mut Vec<Seam>) {
    let names: BTreeSet<Vec<u8>> = defs
        .iter()
        .filter(|&&d| in_c_family(g, d))
        .map(|&d| last_name(&g.symbols[d as usize].qpath))
        .filter(|n| !n.is_empty())
        .collect();
    if names.is_empty() {
        return;
    }
    let mut why: Vec<Option<String>> = vec![None; g.units.len()];
    for (i, s) in g.symbols.iter().enumerate() {
        if !in_c_family(g, i as u32) || !names.contains(&last_name(&s.qpath)) {
            continue;
        }
        let slot = &mut why[s.unit as usize];
        if slot.is_none() {
            *slot = Some(format!(
                "line {}: declares {}; uses inside C-family function bodies are not facts",
                s.line,
                String::from_utf8_lossy(&s.qpath)
            ));
        }
    }
    // Who includes whom, by every candidate of a claimed include.
    let mut includers: Vec<Vec<(u32, u32)>> = vec![Vec::new(); g.units.len()];
    for l in &g.claimed {
        if l.kind != LinkKind::Includes {
            continue;
        }
        let (Standing::Ambiguous { candidates } | Standing::Unproven { candidates }) = &l.standing
        else {
            continue;
        };
        for c in candidates {
            if let Some(s) = g.symbols.get(*c as usize) {
                includers[s.unit as usize].push((l.site.unit, l.site.line));
            }
        }
    }
    let mut work: Vec<usize> = (0..why.len()).filter(|&u| why[u].is_some()).collect();
    while let Some(u) = work.pop() {
        for &(by, line) in &includers[u] {
            if why[by as usize].is_none() {
                why[by as usize] = Some(format!(
                    "line {line}: its include may read {}, which declares or reaches the changed name",
                    String::from_utf8_lossy(&g.units[u].path)
                ));
                work.push(by as usize);
            }
        }
    }
    for (u, w) in why.into_iter().enumerate() {
        if let Some(why) = w {
            out.push(Seam {
                class: SeamClass::File,
                unit: u as u32,
                line: 0,
                start: 0,
                end: 0,
                why,
            });
        }
    }
}

/// The ABI seams of `defs`, and the names their unproven ABI links write
/// (added to `names` for the file floor).
fn abi_seams(
    g: &CodeGraph,
    defs: &BTreeSet<u32>,
    names: &mut BTreeSet<Vec<u8>>,
    out: &mut Vec<Seam>,
) {
    for l in &g.proven {
        if l.kind != LinkKind::Abi {
            continue;
        }
        // The C-family side of the link: its target and the other
        // declarations of the same function (the link's hops).
        let mut c_side: Vec<u32> = vec![l.to];
        for h in &l.via {
            c_side.extend(
                g.symbols
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| {
                        s.unit == h.unit
                            && s.span == h.span
                            && matches!(s.kind, SymbolKind::Function | SymbolKind::ExternFn)
                    })
                    .map(|(i, _)| i as u32),
            );
        }
        if c_side.iter().any(|c| defs.contains(c)) {
            // The Rust item joined to the changed C-family declaration.
            out.push(Seam {
                class: SeamClass::Abi,
                unit: l.site.unit,
                line: l.site.line,
                start: l.site.span.start,
                end: l.site.span.end,
                why: format!(
                    "the Rust extern item {} is joined to it by name (the Rust signature is not compared with the C one)",
                    qpath_of(g, l.from)
                ),
            });
        }
        if defs.contains(&l.from) {
            // Every C-family declaration joined to the changed Rust item.
            for c in &c_side {
                if let Some(sym) = g.symbols.get(*c as usize) {
                    out.push(Seam {
                        class: SeamClass::Abi,
                        unit: sym.unit,
                        line: sym.line,
                        start: sym.span.start,
                        end: sym.span.end,
                        why: format!(
                            "the C-family declaration {} is joined to it by name (the Rust signature is not compared with the C one)",
                            qpath_of(g, *c)
                        ),
                    });
                }
            }
        }
    }
    for l in &g.claimed {
        if l.kind != LinkKind::Abi || !defs.contains(&l.from) {
            continue;
        }
        names.extend(l.path.segments.iter().cloned());
        let (Standing::Ambiguous { candidates } | Standing::Unproven { candidates }) = &l.standing
        else {
            continue;
        };
        for c in candidates {
            if let Some(s) = g.symbols.get(*c as usize) {
                out.push(Seam {
                    class: SeamClass::File,
                    unit: s.unit,
                    line: 0,
                    start: 0,
                    end: 0,
                    why: format!(
                        "line {}: one of {} C-family declarations of {} ({} abi link, not proven)",
                        s.line,
                        candidates.len(),
                        l.path.text(),
                        l.standing.name()
                    ),
                });
            }
        }
    }
}

/// Every symbol that shares an identity with one of `syms`.
fn same_identity(g: &CodeGraph, syms: &[u32]) -> BTreeSet<u32> {
    let ids: BTreeSet<[u8; 32]> = syms
        .iter()
        .filter_map(|&s| g.symbols.get(s as usize).map(|x| x.id.0))
        .collect();
    g.symbols
        .iter()
        .enumerate()
        .filter(|(_, s)| ids.contains(&s.id.0))
        .map(|(i, _)| i as u32)
        .collect()
}

fn last_name(qpath: &[u8]) -> Vec<u8> {
    let s = qpath
        .rsplit(|b| *b == b':')
        .next()
        .unwrap_or(qpath)
        .to_vec();
    s.strip_prefix(b"r#").map(<[u8]>::to_vec).unwrap_or(s)
}

fn qpath_of(g: &CodeGraph, s: u32) -> String {
    match g.symbols.get(s as usize) {
        Some(x) if x.qpath.is_empty() => g
            .crates
            .get(x.krate as usize)
            .map(|c| format!("{} (crate root)", String::from_utf8_lossy(&c.root)))
            .unwrap_or_default(),
        Some(x) => String::from_utf8_lossy(&x.qpath).into_owned(),
        None => String::new(),
    }
}

/// The file-level seams for `targets` (symbols) and `names`.
fn file_floor(
    g: &CodeGraph,
    targets: &BTreeSet<u32>,
    names: &BTreeSet<Vec<u8>>,
    out: &mut Vec<Seam>,
) {
    let file = |unit: u32, why: String| Seam {
        class: SeamClass::File,
        unit,
        line: 0,
        start: 0,
        end: 0,
        why,
    };
    for l in &g.claimed {
        let hit = match &l.standing {
            Standing::Ambiguous { candidates } | Standing::Unproven { candidates } => {
                candidates.iter().any(|c| targets.contains(c))
            }
            Standing::Unresolved { .. } => l.path.segments.iter().any(|s| {
                let s = s.strip_prefix(b"r#").unwrap_or(s);
                names.contains(s)
            }),
            Standing::External | Standing::ByName { .. } => false,
        };
        if hit {
            let what = match &l.standing {
                Standing::Unresolved { reason } => format!("unresolved ({})", reason.name()),
                other => other.name().to_string(),
            };
            out.push(file(
                l.site.unit,
                format!(
                    "line {}: {} {} link {}",
                    l.site.line,
                    what,
                    l.kind.name(),
                    l.path.text()
                ),
            ));
        }
    }
    for h in &g.holes {
        let hit = h.kind == HoleKind::RefusedFile
            || h.names.iter().any(|n| {
                let n = n.strip_prefix(b"r#").unwrap_or(n);
                names.contains(n)
            });
        if hit {
            out.push(file(
                h.unit,
                format!(
                    "line {}: {} hole: {}",
                    h.line,
                    h.kind.name(),
                    String::from_utf8_lossy(&h.detail)
                ),
            ));
        }
    }
}

/// The method floor (packet CODE-4): every call the link step claimed by
/// name alone (`x.name()`, no type known) whose name is one of `names`, as
/// a file-level seam of its file. [`enum_seams`] and [`symbol_seams`] leave
/// these out, since a by-name claim names no symbol; a caller that changes
/// a method, or a type or trait that has methods, passes their names here
/// so that no caller is missed for want of type inference. Raw identifiers
/// match without their `r#`. One line for each file.
pub fn method_floor(g: &CodeGraph, names: &BTreeSet<Vec<u8>>) -> Vec<Seam> {
    let mut out = Vec::new();
    for l in &g.claimed {
        if !matches!(l.standing, Standing::ByName { .. }) {
            continue;
        }
        let Some(called) = l.path.segments.first() else {
            continue;
        };
        let called = called.strip_prefix(b"r#").unwrap_or(called);
        if names.contains(called) {
            out.push(Seam {
                class: SeamClass::File,
                unit: l.site.unit,
                line: 0,
                start: 0,
                end: 0,
                why: format!(
                    "line {}: a call .{}() claimed by name only: its receiver may be the changed type",
                    l.site.line,
                    String::from_utf8_lossy(called)
                ),
            });
        }
    }
    finish(out)
}

fn finish(mut out: Vec<Seam>) -> Vec<Seam> {
    out.sort();
    out.dedup();
    // One file-level line per file: the first reason is kept, the others are
    // counted in it.
    let mut kept: Vec<Seam> = Vec::new();
    let mut extra = 0usize;
    for s in out {
        if let Some(last) = kept.last_mut() {
            if last.class == SeamClass::File && s.class == SeamClass::File && last.unit == s.unit {
                extra += 1;
                continue;
            }
            if extra > 0 {
                last.why
                    .push_str(&format!(" (and {extra} more sites in this file)"));
                extra = 0;
            }
        }
        kept.push(s);
    }
    if extra > 0 {
        if let Some(last) = kept.last_mut() {
            last.why
                .push_str(&format!(" (and {extra} more sites in this file)"));
        }
    }
    kept
}

/// The seams of enum `enums` (its definitions) gaining a variant.
pub fn enum_seams(g: &CodeGraph, enums: &[u32]) -> Vec<Seam> {
    let defs = same_identity(g, enums);
    let mut targets = defs.clone();
    let mut names: BTreeSet<Vec<u8>> = BTreeSet::new();
    for &e in &defs {
        names.insert(last_name(&g.symbols[e as usize].qpath));
    }
    for (i, s) in g.symbols.iter().enumerate() {
        if s.kind == SymbolKind::Variant && s.parent.is_some_and(|p| defs.contains(&p)) {
            targets.insert(i as u32);
            names.insert(last_name(&s.qpath));
        }
    }
    let mut out = Vec::new();
    for l in &g.proven {
        if l.kind == LinkKind::MatchesOn && defs.contains(&l.to) {
            out.push(Seam {
                class: if l.catch_all {
                    SeamClass::Soft
                } else {
                    SeamClass::Hard
                },
                unit: l.site.unit,
                line: l.site.line,
                start: l.site.span.start,
                end: l.site.span.end,
                why: format!(
                    "match in {}{}",
                    qpath_of(g, l.from),
                    if l.catch_all {
                        " with a catch-all arm"
                    } else {
                        ""
                    }
                ),
            });
        }
    }
    for l in &g.claimed {
        if l.kind != LinkKind::MatchesOn {
            continue;
        }
        if let Standing::Ambiguous { candidates } = &l.standing {
            if candidates.iter().any(|c| targets.contains(c)) {
                out.push(Seam {
                    class: SeamClass::Soft,
                    unit: l.site.unit,
                    line: l.site.line,
                    start: l.site.span.start,
                    end: l.site.span.end,
                    why: format!(
                        "match in {} whose arm {} is ambiguous ({} candidates, the enum among them)",
                        qpath_of(g, l.from),
                        l.path.text(),
                        candidates.len()
                    ),
                });
            }
        }
    }
    c_family_floor(g, &defs, &mut out);
    file_floor(g, &targets, &names, &mut out);
    finish(out)
}

/// The seams of a change to `syms` (their definitions). An enum's
/// variants are part of it: a use of a variant is a use of the enum.
pub fn symbol_seams(g: &CodeGraph, syms: &[u32]) -> Vec<Seam> {
    let mut defs = same_identity(g, syms);
    let variants: Vec<u32> = g
        .symbols
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            s.kind == SymbolKind::Variant && s.parent.is_some_and(|p| defs.contains(&p))
        })
        .map(|(i, _)| i as u32)
        .collect();
    defs.extend(variants);
    let mut names: BTreeSet<Vec<u8>> = defs
        .iter()
        .map(|&s| last_name(&g.symbols[s as usize].qpath))
        .filter(|n| !n.is_empty())
        .collect();
    let mut out = Vec::new();
    abi_seams(g, &defs, &mut names, &mut out);
    c_family_floor(g, &defs, &mut out);
    for l in &g.proven {
        if defs.contains(&l.to)
            && !matches!(
                l.kind,
                LinkKind::Defines | LinkKind::Contains | LinkKind::SameSymbol | LinkKind::Abi
            )
        {
            out.push(Seam {
                class: SeamClass::Use,
                unit: l.site.unit,
                line: l.site.line,
                start: l.site.span.start,
                end: l.site.span.end,
                why: format!("{} from {}", l.kind.name(), qpath_of(g, l.from)),
            });
        }
    }
    file_floor(g, &defs, &names, &mut out);
    finish(out)
}
