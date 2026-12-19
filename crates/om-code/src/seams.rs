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
//!   dependency out: a claimed link of any kind whose ambiguous candidates
//!   include the enum or a variant; an unresolved link whose path names the
//!   enum or a variant by any segment; a macro hole, an unplaced file or a
//!   module-file hole whose names include one of them; and every refused
//!   file. An ambiguous or unresolved site is never dropped: it widens to
//!   its file.
//!
//! # For a changed symbol ([`symbol_seams`])
//!
//! USE: every proven link to it (and to every definition sharing its
//! identity). FILE: as above, with the symbol's own name.
//!
//! The names are compared as written, after a leading `r#`; an alias that
//! renames a variant through an import that did resolve is followed by the
//! resolution itself, so only a renaming hidden in a hole escapes, and a
//! hole is file level already only when it writes one of the names (a
//! limit, stated).

use om_ir::code_graph::SymbolKind;
use om_ir::code_link::{CodeGraph, HoleKind, LinkKind, Standing};
use std::collections::BTreeSet;

/// How sure a seam is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SeamClass {
    Hard,
    Soft,
    Use,
    File,
}

impl SeamClass {
    pub fn name(self) -> &'static str {
        match self {
            SeamClass::Hard => "hard",
            SeamClass::Soft => "soft",
            SeamClass::Use => "use",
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
            Standing::Ambiguous { candidates } => candidates.iter().any(|c| targets.contains(c)),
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
        let hit =
            h.kind == HoleKind::RefusedFile || h.names.iter().any(|n| names.contains(n.as_slice()));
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
    let names: BTreeSet<Vec<u8>> = defs
        .iter()
        .map(|&s| last_name(&g.symbols[s as usize].qpath))
        .filter(|n| !n.is_empty())
        .collect();
    let mut out = Vec::new();
    for l in &g.proven {
        if defs.contains(&l.to)
            && !matches!(
                l.kind,
                LinkKind::Defines | LinkKind::Contains | LinkKind::SameSymbol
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
