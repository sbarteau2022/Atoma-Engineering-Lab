//! The orchestrator's side of the subagent contract, over the linked graph
//! (packet WHY-1, ONE_MIND.md §3.6.5): which places a change is tied to, and
//! which symbols two trees differ in. The records and the check are
//! [`om_harness::coord::contract`]'s.
//!
//! Provenance: written in this repository, packet WHY-1, 2026-12-23; no
//! source carried.
//!
//! The neighbourhood of a change is read both ways. *Callers* are the seams
//! of [`LinkedCode::seams_of`], every class of them, the file floor included,
//! so where the graph cannot rule a dependency out the place is issued and
//! not dropped; the one thing left out is a file that writes a touched name
//! and that no chain of links ties to what it names, and those are counted. *Dependencies* are the definitions in other files that the
//! touched symbols name, by proven links alone: a name the link step could
//! not resolve is not issued, and is counted.
//!
//! What the graph does not hold is outside the contract: a document, a
//! script, a manifest, a C-family file in a build without its parser.

use crate::port::LinkedCode;
use om_harness::agent::code::{
    impl_names_type, last_name, parent_name, CodePort, CodeSeam, FileLevel, SeamClass, SymbolFact,
    SymbolKind,
};
use om_harness::coord::contract::{Contract, Place, Side, Site};
use std::collections::{BTreeMap, BTreeSet};

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn is_type(kind: SymbolKind) -> bool {
    use SymbolKind::{Enum, Struct, Trait, TypeAlias};
    matches!(kind, Struct | Enum | Trait | TypeAlias)
}

/// What [`issue`] is asked for besides the graph.
#[derive(Clone, Debug, Default)]
pub struct Ask {
    pub packet: String,
    pub base: String,
    /// Path and in-file symbol name.
    pub touched: Vec<(String, String)>,
    pub context: Vec<String>,
    pub may_leave: u32,
}

/// What a contract leaves out, in counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LeftOut {
    /// Names the touched symbols write that the graph could not resolve.
    pub unresolved: usize,
    /// Files that write a touched name and that no chain of links ties to it,
    /// counted once for each touched file.
    pub untied: usize,
}

/// The contract for a change to `ask.touched`, and what it leaves out.
pub fn issue(code: &LinkedCode, ask: &Ask) -> Result<(Contract, LeftOut), String> {
    let mut touched = ask.touched.clone();
    touched.sort();
    touched.dedup();
    let named: Vec<(Vec<u8>, Vec<u8>)> = touched
        .iter()
        .map(|(p, n)| (p.clone().into_bytes(), n.clone().into_bytes()))
        .collect();
    let mut own: Vec<SymbolFact> = Vec::new();
    for (p, n) in &named {
        own.extend(code.symbol(p, n).map_err(|e| e.to_string())?);
    }
    let inside = |path: &[u8], start: u32| {
        own.iter()
            .any(|s| s.path == path && s.start <= start && start < s.end)
    };
    let mut places: BTreeMap<(Side, String, String), (String, BTreeSet<Site>)> = BTreeMap::new();
    let mut add = |side, path: &[u8], within: Option<&[u8]>, class: &str, site: Option<Site>| {
        let within = within.map_or("-".to_string(), text);
        let p = places
            .entry((side, text(path), within))
            .or_insert_with(|| (class.to_string(), BTreeSet::new()));
        p.1.extend(site);
    };
    // File by file: what can reach a library cannot always reach the binary
    // beside it.
    let mut seams: BTreeSet<CodeSeam> = BTreeSet::new();
    let mut untied = 0;
    let mut read = named.clone();
    read.extend(members(code, &own));
    read.sort();
    read.dedup();
    for of in read.chunk_by(|a, b| a.0 == b.0) {
        let (found, dropped) = code.seams_of(of, true).map_err(|e| e.to_string())?;
        seams.extend(found);
        untied += dropped;
    }
    for s in &seams {
        if s.class == SeamClass::File {
            add(Side::Caller, &s.path, None, s.class.name(), None);
        } else if !inside(&s.path, s.start) {
            let site = Site {
                line: s.line,
                start: s.start,
                end: s.end,
            };
            let within = s.within.as_deref();
            add(Side::Caller, &s.path, within, s.class.name(), Some(site));
        }
    }
    for t in own.iter().filter(|s| is_type(s.kind)) {
        for u in code.unresolved_through(&t.path, &[last_name(&t.name)]) {
            if !inside(&u.path, u.start) {
                let site = Site {
                    line: u.line,
                    start: u.start,
                    end: u.end,
                };
                add(
                    Side::Caller,
                    &u.path,
                    u.within.as_deref(),
                    "claimed",
                    Some(site),
                );
            }
        }
    }
    let (deps, unresolved) = code.dependencies(&own);
    for (kind, d) in &deps {
        if inside(&d.path, d.start) {
            continue;
        }
        let site = Site {
            line: d.line,
            start: d.start,
            end: d.end,
        };
        add(Side::Dependency, &d.path, Some(&d.name), kind, Some(site));
    }
    let places = places
        .into_iter()
        .map(|((side, path, within), (class, sites))| Place {
            side,
            class,
            path,
            within,
            sites: sites.into_iter().collect(),
        })
        .collect();
    let contract = Contract {
        packet: ask.packet.clone(),
        base: ask.base.clone(),
        graph: code.graph_digest(),
        may_leave: ask.may_leave,
        touched,
        places,
        context: ask.context.clone(),
    };
    Ok((contract, LeftOut { unresolved, untied }))
}

/// The functions and constants of every `impl` of the types among `own`: a
/// place that writes `Type::new(..)` is linked to `new` and not to `Type`,
/// and it is a place of the type all the same.
fn members(code: &LinkedCode, own: &[SymbolFact]) -> Vec<(Vec<u8>, Vec<u8>)> {
    let types: Vec<&[u8]> = own
        .iter()
        .filter(|s| is_type(s.kind))
        .map(|s| last_name(&s.name))
        .collect();
    if types.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for path in code.paths() {
        for s in code.symbols_of(path).unwrap_or_default() {
            let of_one = parent_name(&s.name)
                .is_some_and(|p| types.iter().any(|t| impl_names_type(last_name(p), t)));
            if of_one && matches!(s.kind, SymbolKind::Function | SymbolKind::Const) {
                out.push((path.to_vec(), s.name));
            }
        }
    }
    out
}

/// Every symbol of `base` whose bytes are not the same in `sent`, a removed
/// one included: the innermost ones, so a changed method is named and not its
/// `impl` and its module with it. A symbol only `sent` has is not here: it
/// had no neighbours to read.
pub fn moved(base: &LinkedCode, sent: &LinkedCode) -> Vec<(String, String)> {
    let mut out: BTreeSet<(String, String)> = BTreeSet::new();
    for path in base.paths() {
        let Ok(before) = base.symbols_of(path) else {
            continue;
        };
        let after = match sent.file(path) {
            Ok(f) if f.level == FileLevel::Symbols => sent.symbols_of(path).unwrap_or_default(),
            _ => Vec::new(),
        };
        let same = |s: &SymbolFact| {
            after
                .iter()
                .any(|a| a.name == s.name && a.kind == s.kind && a.body == s.body)
        };
        let gone: Vec<&SymbolFact> = before.iter().filter(|s| !same(s)).collect();
        for s in &gone {
            let holds = |t: &&&SymbolFact| {
                (t.start, t.end) != (s.start, s.end) && s.start <= t.start && t.end <= s.end
            };
            if !gone.iter().any(|t| holds(&t)) {
                out.insert((text(path), text(&s.name)));
            }
        }
    }
    out.into_iter().collect()
}
