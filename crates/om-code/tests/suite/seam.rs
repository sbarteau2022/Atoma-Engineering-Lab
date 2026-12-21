//! The seam that broke the second wave (R22 card sections 20 and 22.1):
//! the matches of `crates/om-harness/src/agent/sitrep.rs` over the five
//! enums the loop packet extended. The facts must hold every match whose
//! arms name `EntryKind::X`, `Disposition::X`, `CallRefusal::X`,
//! `SchemaWhy::X` or `LoopOutcome::X`, with its catch-all flag.
//!
//! The expected counts come from a second pass written here that does not
//! use `syn`: a scan of the lexer's tokens that finds each `match` keyword,
//! takes the first brace group after it as the arms, splits the arms at
//! `=>` and the commas between them, and calls an arm catch-all when its
//! whole pattern is `_` or one identifier that starts lower-case or with
//! `_`, with no guard. A `matches!(e, P)` is a match too: its pattern is
//! what follows the first comma (up to an `if` guard), and its hidden
//! `_ => false` arm catches all.
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19.

use crate::common::{facts_of, read};
use proc_macro2::{Delimiter, TokenStream, TokenTree};
use std::collections::BTreeMap;
use std::str::FromStr;

const ENUMS: [&str; 5] = [
    "EntryKind",
    "Disposition",
    "CallRefusal",
    "SchemaWhy",
    "LoopOutcome",
];
const FILE: &str = "crates/om-harness/src/agent/sitrep.rs";

/// One match found by the token scan: the enums its arm patterns name and
/// whether an arm catches all.
struct Seen {
    enums: Vec<&'static str>,
    catch_all: bool,
}

fn punct(t: Option<&TokenTree>, c: char) -> bool {
    matches!(t, Some(TokenTree::Punct(p)) if p.as_char() == c)
}

/// The enums named as `E :: Ident` anywhere in `pattern` (nested groups
/// included).
fn enums_in(pattern: &[TokenTree], out: &mut Vec<&'static str>) {
    for (i, t) in pattern.iter().enumerate() {
        match t {
            TokenTree::Ident(id) => {
                if punct(pattern.get(i + 1), ':')
                    && punct(pattern.get(i + 2), ':')
                    && matches!(pattern.get(i + 3), Some(TokenTree::Ident(_)))
                {
                    if let Some(e) = ENUMS.iter().find(|e| id == *e) {
                        out.push(e);
                    }
                }
            }
            TokenTree::Group(g) => {
                let inner: Vec<TokenTree> = g.stream().into_iter().collect();
                enums_in(&inner, out);
            }
            _ => {}
        }
    }
}

fn arm_catches_all(pattern: &[TokenTree]) -> bool {
    match pattern {
        [TokenTree::Ident(id)] => {
            let s = id.to_string();
            s == "_" || s.starts_with('_') || s.chars().next().is_some_and(char::is_lowercase)
        }
        _ => false,
    }
}

/// Splits the arms block of a match into (pattern, guarded) pairs.
fn arms(block: &[TokenTree]) -> Vec<(Vec<TokenTree>, bool)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < block.len() {
        // Pattern: up to `=>`; a top-level `if` starts a guard.
        let mut pattern = Vec::new();
        let mut guarded = false;
        while i < block.len() && !(punct(block.get(i), '=') && punct(block.get(i + 1), '>')) {
            if matches!(&block[i], TokenTree::Ident(id) if id == "if") {
                guarded = true;
            }
            if !guarded {
                pattern.push(block[i].clone());
            }
            i += 1;
        }
        i += 2;
        if pattern.first().is_some_and(|t| punct(Some(t), '|')) {
            pattern.remove(0);
        }
        // Body: a brace group alone, or up to the next top-level comma.
        // (A brace group followed by `.` is a block expression with a
        // method call, which runs to the comma.)
        let brace_alone = matches!(block.get(i), Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Brace)
            && !punct(block.get(i + 1), '.');
        if brace_alone {
            i += 1;
            if punct(block.get(i), ',') {
                i += 1;
            }
        } else {
            while i < block.len() && !punct(block.get(i), ',') {
                i += 1;
            }
            i += 1;
        }
        if !pattern.is_empty() {
            out.push((pattern, guarded));
        }
    }
    out
}

fn scan(level: &[TokenTree], found: &mut Vec<Seen>) {
    for (i, t) in level.iter().enumerate() {
        if let TokenTree::Ident(id) = t {
            if id == "matches" && punct(level.get(i + 1), '!') {
                if let Some(TokenTree::Group(g)) = level.get(i + 2) {
                    let inner: Vec<TokenTree> = g.stream().into_iter().collect();
                    let comma = inner.iter().position(|t| punct(Some(t), ','));
                    let pattern: Vec<TokenTree> = comma
                        .map(|c| {
                            inner[c + 1..]
                                .iter()
                                .take_while(|t| !matches!(t, TokenTree::Ident(id) if id == "if"))
                                .cloned()
                                .collect()
                        })
                        .unwrap_or_default();
                    let mut enums = Vec::new();
                    enums_in(&pattern, &mut enums);
                    enums.sort_unstable();
                    enums.dedup();
                    found.push(Seen {
                        enums,
                        catch_all: true,
                    });
                }
            }
            if id == "match" {
                let block = level[i + 1..].iter().find_map(|t| match t {
                    TokenTree::Group(g) if g.delimiter() == Delimiter::Brace => Some(g),
                    _ => None,
                });
                if let Some(g) = block {
                    let inner: Vec<TokenTree> = g.stream().into_iter().collect();
                    let mut enums = Vec::new();
                    let mut catch_all = false;
                    for (pattern, guarded) in arms(&inner) {
                        enums_in(&pattern, &mut enums);
                        if !guarded && arm_catches_all(&pattern) {
                            catch_all = true;
                        }
                    }
                    enums.sort_unstable();
                    enums.dedup();
                    found.push(Seen { enums, catch_all });
                }
            }
        }
        if let TokenTree::Group(g) = t {
            let inner: Vec<TokenTree> = g.stream().into_iter().collect();
            scan(&inner, found);
        }
    }
}

/// Per enum: (matches naming it, of those with no catch-all arm).
type Counts = BTreeMap<&'static str, (usize, usize)>;

fn token_scan_counts(text: &str) -> Counts {
    let tokens: Vec<TokenTree> = TokenStream::from_str(text)
        .expect("lexes")
        .into_iter()
        .collect();
    let mut found = Vec::new();
    scan(&tokens, &mut found);
    let mut counts = Counts::new();
    for e in ENUMS {
        let named: Vec<&Seen> = found.iter().filter(|s| s.enums.contains(&e)).collect();
        let open = named.iter().filter(|s| !s.catch_all).count();
        counts.insert(e, (named.len(), open));
    }
    counts
}

#[test]
fn seam_matches_of_sitrep_are_all_in_the_facts() {
    let bytes = read(FILE);
    let text = std::str::from_utf8(&bytes).expect("UTF-8");
    let facts = facts_of(FILE, &bytes);
    let mut ours = Counts::new();
    for e in ENUMS {
        let mut named = 0;
        let mut open = 0;
        for m in &facts.matches {
            let names_it = m.arms.iter().any(|a| {
                let segs = &facts.references[*a as usize].path.segments;
                segs.len() >= 2 && segs[segs.len() - 2] == e.as_bytes()
            });
            if names_it {
                named += 1;
                if !m.catch_all {
                    open += 1;
                }
            }
        }
        ours.insert(e, (named, open));
    }
    let theirs = token_scan_counts(text);
    eprintln!("seam in {FILE}: facts {ours:?}, token scan {theirs:?}");
    assert_eq!(ours, theirs);
    // The seam exists: every one of the five enums is matched here by a
    // match with no catch-all arm, the matches the loop packet broke.
    for e in ENUMS {
        let (_, open) = ours[e];
        assert!(open > 0, "{e} is matched with no catch-all arm in {FILE}");
    }
}

#[test]
fn seam_arm_paths_end_in_the_variant() {
    let bytes = read(FILE);
    let facts = facts_of(FILE, &bytes);
    let text = std::str::from_utf8(&bytes).expect("UTF-8");
    let mut checked = 0;
    for m in facts.matches.iter().filter(|m| !m.catch_all) {
        for a in &m.arms {
            let r = &facts.references[*a as usize];
            let segs = &r.path.segments;
            if segs.len() >= 2 && ENUMS.iter().any(|e| segs[segs.len() - 2] == e.as_bytes()) {
                // The span is the path as written in the file.
                let written: String = text[r.span.start as usize..r.span.end as usize]
                    .chars()
                    .filter(|c| !c.is_whitespace())
                    .collect();
                assert_eq!(written, r.path.text(), "span of an arm path");
                assert!(m.span.contains(&r.span));
                checked += 1;
            }
        }
    }
    assert!(checked > 0);
}
