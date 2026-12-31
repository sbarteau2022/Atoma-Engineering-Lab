//! The orchestrator's side of the subagent contract, over the linked graph
//! (packet WHY-1, ONE_MIND.md §3.6.5): which places a change is tied to, and
//! which symbols two trees differ in. The records and the check are
//! [`om_contract`]'s.
//!
//! Provenance: written in this repository, packet WHY-1, 2026-12-23; no
//! source carried.
//!
//! The neighbourhood of a change is read both ways. *Callers* are the seams
//! of [`LinkedCode::seams_of`], every class of them, the file floor included,
//! so where the graph cannot rule a dependency out the place is issued and
//! not dropped; the one thing left out is a file that writes a touched name
//! and that no chain of links ties to what it names, and those are counted
//! in the contract. *Dependencies* are the definitions in other files that
//! the touched symbols name, by proven links alone: a claimed link inside a
//! touched symbol issues nothing, and is counted there too.
//!
//! What the graph does not hold has no place: a document, a script, a
//! manifest, a C-family file in a build without its parser. A change to one
//! is found all the same ([`seen`]), by its bytes.

use crate::port::LinkedCode;
use om_contract::{
    check_handback, site_lines_differ, writes, Contract, Handback, Place, Seen, Side, Site, Verdict,
};
use om_harness::agent::code::{
    impl_names_type, last_name, parent_name, CodePort, CodeSeam, FileLevel, SeamClass, SymbolFact,
    SymbolKind,
};
use om_ir::digest::Digest32;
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

/// The contract for a change to `ask.touched`.
pub fn issue(code: &LinkedCode, ask: &Ask) -> Result<Contract, String> {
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
    // What stands inside a touched symbol may change with it.
    let mut read = named.clone();
    read.extend(members(code, &own));
    for path in own.iter().map(|s| &s.path).collect::<BTreeSet<_>>() {
        let all = code.symbols_of(path).map_err(|e| e.to_string())?;
        let within = all.into_iter().filter(|s| inside(path, s.start));
        read.extend(within.map(|s| (path.clone(), s.name)));
    }
    read.sort();
    read.dedup();
    let mut names: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for of in read.chunk_by(|a, b| a.0 == b.0) {
        let (found, dropped) = code.seams_of(of, true).map_err(|e| e.to_string())?;
        for s in found.iter().filter(|s| s.class == SeamClass::File) {
            let bytes = code.bytes(&s.path).map_err(|e| e.to_string())?;
            let file = text(&bytes);
            // The names it calls as methods, or, where it calls none of them,
            // those it writes.
            let of_file = of.iter().map(|(_, n)| text(last_name(n)));
            let written: BTreeSet<String> = of_file
                .filter(|n| !n.contains(['<', ',', ' ']) && writes(&file, n))
                .collect();
            let calls = |n: &&String| {
                file.contains(&format!(".{n}(")) || file.contains(&format!(".{n}::<"))
            };
            let called: BTreeSet<String> = written.iter().filter(calls).cloned().collect();
            let known = names.entry(text(&s.path)).or_default();
            known.extend(if called.is_empty() { written } else { called });
        }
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
        .map(|((side, path, within), (class, sites))| {
            let whole = sites.is_empty();
            let called = names.get(&path).filter(|_| whole).cloned();
            Place {
                side,
                class,
                path,
                within,
                sites: sites.into_iter().collect(),
                writes: called.unwrap_or_default().into_iter().collect(),
            }
        })
        .collect();
    let count = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    let contract = Contract {
        unresolved: count(unresolved),
        untied: count(untied),
        packet: ask.packet.clone(),
        base: ask.base.clone(),
        graph: code.graph_digest(),
        may_leave: ask.may_leave,
        touched,
        places,
        context: ask.context.clone(),
    };
    Ok(contract)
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

/// The contract over what was to change and what did (packet GOVERN-2): the
/// one asked for, issued again with every symbol of `moved` that does not
/// stand inside one it names already. The same contract when there is none.
pub fn issue_over(
    code: &LinkedCode,
    ask: &Ask,
    moved: &[(String, String)],
) -> Result<Contract, String> {
    let mut ask = ask.clone();
    let named = ask.touched.clone();
    let inside = |(path, name): &(String, String)| {
        named.iter().any(|(p, n)| {
            p == path
                && name
                    .strip_prefix(n.as_str())
                    .is_some_and(|r| r.is_empty() || r.starts_with("::"))
        })
    };
    ask.touched
        .extend(moved.iter().filter(|m| !inside(m)).cloned());
    issue(code, &ask)
}

/// One tree as a check reads it.
pub trait Tree {
    fn code(&self) -> &LinkedCode;
    /// The paths its list names.
    fn paths(&self) -> &BTreeSet<String>;
    /// The bytes of a listed regular file; `None` for anything else.
    fn read(&self, path: &str) -> Option<Vec<u8>>;
    /// Whether the file may be run; `None` where `read` answers nothing.
    fn runs(&self, path: &str) -> Option<bool>;
}

/// Everything in which two trees differ, by their bytes, by what kind of file
/// a path is, by whether it may be run, and by their graphs.
pub fn differences(base: &dyn Tree, sent: &dyn Tree) -> Seen {
    let of = |is_sent: bool| if is_sent { sent } else { base };
    let read = |is_sent: bool, p: &str| of(is_sent).read(p);
    // A path that is listed and is no regular file has no bytes to compare, so
    // it counts as a difference, in one tree or in both.
    let same = |p: &String| {
        let kind = |is_sent| of(is_sent).paths().contains(p).then(|| of(is_sent).runs(p));
        let (was, is) = (read(false, p), read(true, p));
        was.is_some() && was == is && kind(false) == kind(true)
    };
    let all = base.paths().union(sent.paths());
    let differ: BTreeSet<String> = all.filter(|p| !same(p)).cloned().collect();
    // Where the bytes are the same and the kind or the mode is not, the graph
    // has nothing to say of it and the file is named.
    let mut out = seen(base.code(), sent.code(), &differ, &read);
    let bytes_same = |p: &&String| read(false, p) == read(true, p);
    out.also.extend(differ.iter().filter(bytes_same).cloned());
    out.also.sort();
    out.also.dedup();
    out
}

/// The orchestrator's check of a handback by its own reading of both trees.
/// Refused before anything is judged when the contract is not the one this
/// base tree gives for its symbols.
pub fn check(
    contract: &Contract,
    handback: &Handback,
    base: &dyn Tree,
    sent: &dyn Tree,
) -> Result<(Verdict, Seen), String> {
    if issue(base.code(), &ask_of(contract))? != *contract {
        return Err("the contract is not the one this base tree gives for its symbols".into());
    }
    let seen = differences(base, sent);
    let v = check_handback(
        contract,
        handback,
        &|p| base.read(p),
        // Of the submitted tree only what its list names is kept.
        &|p| sent.read(p),
        &seen,
    );
    Ok((v, seen))
}

/// What a contract was asked for with.
pub fn ask_of(contract: &Contract) -> Ask {
    Ask {
        packet: contract.packet.clone(),
        base: contract.base.clone(),
        touched: contract.touched.clone(),
        context: contract.context.clone(),
        may_leave: contract.may_leave,
    }
}

/// Where a merge is not what a handback was written over (packet GOVERN-2).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Crossing {
    /// The place of this number (from 1), which the handback answered as its
    /// own tree had it, is another in the merge.
    Moved { place: u32 },
    /// The merge holds a place of the change that its own tree did not.
    Added {
        side: Side,
        path: String,
        within: String,
    },
    /// A sibling's file names, in more lines than before, a symbol the change
    /// took away.
    Gone { path: String, name: String },
}

/// The crossings of one submission: what the merge changed under a handback
/// that was true of `own`, the submitted tree. `own` and `merged` both came
/// from `base`. A place is held by its symbol; outside every symbol, by the
/// lines of its sites; a whole file, by its bytes.
pub fn crossings(
    contract: &Contract,
    base: &dyn Tree,
    own: &dyn Tree,
    merged: &dyn Tree,
) -> Result<Vec<Crossing>, String> {
    let between = moved(own.code(), merged.code());
    let mut out = BTreeSet::new();
    for (n, p) in contract.places.iter().enumerate() {
        let (one, other) = (own.read(&p.path), merged.read(&p.path));
        let text = |b: &Option<Vec<u8>>| b.clone().unwrap_or_default();
        let lines = || {
            let was = base.read(&p.path).unwrap_or_default();
            site_lines_differ(p, &was, &text(&one), &text(&other))
        };
        let of_place = |exact: bool| {
            between.iter().any(|(path, name)| {
                let rest = name.strip_prefix(p.within.as_str());
                *path == p.path
                    && rest.is_some_and(|r| r.is_empty() || (!exact && r.starts_with("::")))
            })
        };
        let crossed = if p.sites.is_empty() {
            one != other
        } else if p.within == "-" {
            lines()
        } else {
            of_place(true) || (of_place(false) && lines())
        };
        if crossed {
            let place = u32::try_from(n + 1).unwrap_or(u32::MAX);
            out.insert(Crossing::Moved { place });
        }
    }
    // The places of the change as each tree has them now. A symbol the change
    // took away has none, and is looked for by its name.
    let has = |t: &dyn Tree, (path, name): &(String, String)| {
        t.code().symbol(path.as_bytes(), name.as_bytes()).is_ok()
    };
    let (stand, gone): (Vec<_>, Vec<_>) = contract
        .touched
        .iter()
        .cloned()
        .partition(|t| has(own, t) && has(merged, t));
    let places = |t: &dyn Tree| -> Result<BTreeSet<(Side, String, String)>, String> {
        let ask = Ask {
            touched: stand.clone(),
            ..Ask::default()
        };
        let c = issue(t.code(), &ask)?;
        Ok(c.places
            .into_iter()
            .map(|p| (p.side, p.path, p.within))
            .collect())
    };
    let known = places(own)?;
    let more = places(merged)?;
    out.extend(
        more.difference(&known)
            .cloned()
            .map(|(side, path, within)| Crossing::Added { side, path, within }),
    );
    for (path, name) in gone {
        let last = text(last_name(name.as_bytes()));
        for file in merged.paths() {
            let (Some(is), was) = (merged.read(file), own.read(file).unwrap_or_default()) else {
                continue;
            };
            let count = |b: &[u8]| text(b).lines().filter(|l| writes(l, &last)).count();
            if *file != path && count(&is) > count(&was) {
                out.insert(Crossing::Gone {
                    path: file.clone(),
                    name: name.clone(),
                });
            }
        }
    }
    Ok(out.into_iter().collect())
}

/// The lines of a text that hold something. Indentation and blank lines
/// aside, and no other white space: a program may stand in a string.
fn solid(b: &[u8]) -> Vec<&[u8]> {
    let lines = b.split(|c| *c == b'\n').map(<[u8]>::trim_ascii);
    lines.filter(|l| !l.is_empty()).collect()
}

/// The symbols that hold no other, in the order they stand in.
fn innermost(mut all: Vec<&SymbolFact>) -> Vec<&SymbolFact> {
    all.sort_by_key(|s| (s.start, std::cmp::Reverse(s.end)));
    let holds_none = |(n, s): (usize, &&SymbolFact)| {
        let mut after = all[n..].iter().take_while(|t| t.start < s.end);
        !after.any(|t| (t.start, t.end) != (s.start, s.end) && t.end <= s.end)
    };
    let of = all.iter().enumerate();
    let kept: Vec<bool> = of.map(holds_none).collect();
    let mut kept = kept.into_iter();
    all.retain(|_| kept.next() == Some(true));
    all
}

/// One piece of a file, in its order.
#[derive(PartialEq, Eq)]
enum Piece<'a> {
    /// A line no symbol holds.
    Line(&'a [u8]),
    /// An innermost symbol, with its body where the other tree has the same
    /// one. One that changed has none: [`moved`] names it.
    Symbol(&'a [u8], Option<Digest32>),
}

/// A file as [`seen`] compares it.
struct Parts<'a> {
    names: BTreeSet<&'a [u8]>,
    /// The order counts: of two macros of one name the nearer one is meant.
    row: Vec<Piece<'a>>,
    /// The text of each innermost symbol by its name and by the digest of its
    /// code, which does not see a comment.
    own: BTreeMap<(&'a [u8], Digest32), Vec<&'a [u8]>>,
}

impl<'a> Parts<'a> {
    fn of((all, bytes): &'a (Vec<SymbolFact>, Vec<u8>), others: &[SymbolFact]) -> Parts<'a> {
        let names: BTreeSet<&[u8]> = others.iter().map(|s| &s.name[..]).collect();
        let bodies: BTreeSet<_> = others
            .iter()
            .map(|s| (&s.name[..], s.kind, s.body))
            .collect();
        let mut p = Parts {
            names: all.iter().map(|s| &s.name[..]).collect(),
            row: Vec::new(),
            own: BTreeMap::new(),
        };
        let mut at = 0;
        for s in innermost(all.iter().collect()) {
            let (start, end) = (s.start as usize, s.end as usize);
            let before = bytes.get(at..start).unwrap_or_default();
            p.row.extend(solid(before).into_iter().map(Piece::Line));
            at = at.max(end);
            // One that is gone is named by [`moved`], and one that is new by
            // its file.
            if names.contains(&s.name[..]) {
                let same = bodies.contains(&(&s.name[..], s.kind, s.body));
                p.row.push(Piece::Symbol(&s.name, same.then_some(s.body)));
            }
            p.own.insert((&s.name, s.body), solid(&bytes[start..end]));
        }
        p.row
            .extend(solid(&bytes[at..]).into_iter().map(Piece::Line));
        p
    }
}

/// How two trees differ, as [`om_contract::check_handback`]
/// is told it. `differ` holds every path whose bytes are not the
/// same in both, or that only one of them has; `read` gives a file's bytes in
/// the base tree (`false`) or the submitted one (`true`).
pub fn seen(
    base: &LinkedCode,
    sent: &LinkedCode,
    differ: &BTreeSet<String>,
    read: &dyn Fn(bool, &str) -> Option<Vec<u8>>,
) -> Seen {
    let symbols = |code: &LinkedCode, path: &str| {
        let whole = matches!(code.file(path.as_bytes()), Ok(f) if f.level == FileLevel::Symbols);
        code.symbols_of(path.as_bytes()).ok().filter(|_| whole)
    };
    let mut out = Seen {
        moved: moved(base, sent),
        ..Seen::default()
    };
    for path in differ {
        let indexed = |code: &LinkedCode, is_sent| {
            let bytes = read(is_sent, path).filter(|b| code.holds(path, b));
            symbols(code, path).zip(bytes)
        };
        let (was, is) = (indexed(base, false), indexed(sent, true));
        let (Some(was), Some(is)) = (was, is) else {
            out.also.push(path.clone());
            continue;
        };
        let (one, other) = (Parts::of(&was, &is.0), Parts::of(&is, &was.0));
        for (k, b) in &other.own {
            if one.own.get(k).is_some_and(|a| a != b) {
                out.reworded.push((path.clone(), text(k.0)));
            }
        }
        let new = is.0.iter().any(|s| !one.names.contains(&s.name[..]));
        if new || one.row != other.row {
            out.also.push(path.clone());
        }
    }
    out
}

/// Every symbol of `base` with no symbol of the same name, kind and body
/// digest in `sent`, a removed one included. The body digest is over tokens,
/// so a change of comments or layout alone does not count. The innermost
/// ones, so a changed method is named and not its `impl` and its module with
/// it. A symbol only `sent` has is not here; its file is in [`Seen::also`].
pub fn moved(base: &LinkedCode, sent: &LinkedCode) -> Vec<(String, String)> {
    let mut out: BTreeSet<(String, String)> = BTreeSet::new();
    for path in base.paths() {
        let Ok(before) = base.symbols_of(path) else {
            continue;
        };
        let after = match sent.file(path) {
            // The same bytes hold the same symbols.
            Ok(f) if base.file(path).is_ok_and(|was| was == f) => continue,
            // A file at file level only has no symbols.
            Ok(_) => sent.symbols_of(path).unwrap_or_default(),
            Err(_) => Vec::new(),
        };
        let after: BTreeSet<_> = after.iter().map(|a| (&a.name, a.kind, a.body)).collect();
        let gone = before.iter();
        let gone = gone.filter(|s| !after.contains(&(&s.name, s.kind, s.body)));
        let named = innermost(gone.collect());
        out.extend(named.iter().map(|s| (text(path), text(&s.name))));
    }
    out.into_iter().collect()
}

#[cfg(test)]
mod tests {
    //! Provenance: written in this repository, packet of the planted
    //! faults, 2026-12-30.

    use super::{innermost, SymbolFact, SymbolKind};
    use om_ir::digest::Digest32;

    fn at(start: u32, end: u32) -> SymbolFact {
        SymbolFact {
            path: b"a.rs".to_vec(),
            name: format!("{start}-{end}").into_bytes(),
            kind: SymbolKind::Function,
            start,
            end,
            line: 1,
            file_key: Digest32([0; 32]),
            surface: Digest32([0; 32]),
            body: Digest32([0; 32]),
        }
    }

    #[test]
    fn the_symbols_that_hold_no_other_are_kept() {
        let all = [
            at(6, 8),
            at(0, 20),
            at(12, 20),
            at(0, 4),
            at(5, 10),
            at(6, 8),
            at(13, 14),
        ];
        let kept: Vec<(u32, u32)> = innermost(all.iter().collect())
            .iter()
            .map(|s| (s.start, s.end))
            .collect();
        // Two of one span hold each other as little as they hold themselves.
        assert_eq!(kept, [(0, 4), (6, 8), (6, 8), (13, 14)]);
    }
}
