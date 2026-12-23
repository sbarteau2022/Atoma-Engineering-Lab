//! H-PARSE-3, the compiler cross-check (R22 card section 22.6; packet
//! CODE-2). The compiler is an oracle here and only here, in a test that
//! is ignored by default: the product never runs it.
//!
//! For each of the five enums the loop packet extended (`EntryKind`,
//! `Disposition`, `CallRefusal`, `SchemaWhy`, `LoopOutcome` in
//! `crates/om-harness/src/ir/harness_loop.rs`), on a scratch copy of the listed
//! files:
//!
//! 1. add a unit variant `OracleProbe` to the enum;
//! 2. run `cargo check --workspace --all-targets --keep-going
//!    --message-format=short` and collect every `error[E0004]` site;
//! 3. patch each flagged match with a leading `_ => unreachable!(),` arm,
//!    on the line of its opening brace (lines never move), so the crates
//!    that depend on the patched one are checked in the next round;
//! 4. repeat until no E0004 is left; any other error stops the test.
//!
//! Each compiler site is mapped back to the unpatched file and to the
//! innermost match of the unit facts that contains it. It is covered when
//! that match is a HARD seam of `om-code seams --enum`. Recall is the
//! share of compiler sites covered (the card asks 100%); precision is the
//! share of HARD seams the compiler flagged. Every miss and every HARD seam
//! the compiler did not flag is listed with what the graph says of it.
//!
//! Run it:
//!
//! ```text
//! OM_CODE_ORACLE_DIR=<empty scratch dir> OM_CODE_ORACLE_OUT=<report file> \
//!   cargo test -p om-code --test suite -- --ignored oracle --nocapture
//! ```
//!
//! The inner `cargo check` uses `$CARGO_TARGET_DIR/oracle` (or
//! `target/oracle`), so it never contends with the outer build's lock.
//!
//! Provenance: written in this repository, packet CODE-2, 2026-12-19.

use crate::common::{facts_of, link_repo, listed_files, root};
use om_code::seams::{enum_seams, find_symbols, SeamClass};
use om_harness::ir::code_graph::SymbolKind;
use proc_macro2::{Delimiter, TokenStream, TokenTree};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::str::FromStr;

const ENUMS: [&str; 5] = [
    "EntryKind",
    "Disposition",
    "CallRefusal",
    "SchemaWhy",
    "LoopOutcome",
];
const FILE: &str = "crates/om-harness/src/ir/harness_loop.rs";
const ARM: &str = " _ => unreachable!(),";
const MAX_ROUNDS: usize = 40;

/// A compiler site: path, line, column (1-based, as rustc prints them).
type CSite = (String, u32, u32);

fn env_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| {
        panic!(
            "{name} is not set: this ignored test needs OM_CODE_ORACLE_DIR and OM_CODE_ORACLE_OUT"
        )
    }))
}

fn copy_tree(from: &Path, to: &Path, listed: &[String]) {
    for p in listed {
        let src = from.join(p);
        if !src.is_file() {
            continue;
        }
        let dst = to.join(p);
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent)
                .unwrap_or_else(|e| panic!("create {}: {e}", parent.display()));
        }
        std::fs::copy(&src, &dst).unwrap_or_else(|e| panic!("copy {p}: {e}"));
    }
}

/// Runs the check and returns its E0004 sites and every other error line.
fn check(dir: &Path, target: &Path) -> (BTreeSet<CSite>, Vec<String>) {
    let o = Command::new(env!("CARGO"))
        .current_dir(dir)
        .env("CARGO_TARGET_DIR", target)
        .args([
            "check",
            "--workspace",
            "--all-targets",
            "--keep-going",
            "--message-format=short",
            "--quiet",
        ])
        .output()
        .expect("run cargo check");
    let text = String::from_utf8_lossy(&o.stderr).into_owned();
    let mut sites = BTreeSet::new();
    let mut other = Vec::new();
    for l in text.lines() {
        if let Some((loc, _)) = l.split_once(": error[E0004]") {
            let mut parts = loc.rsplitn(3, ':');
            let col: u32 = parts.next().and_then(|c| c.parse().ok()).expect("a column");
            let line: u32 = parts.next().and_then(|c| c.parse().ok()).expect("a line");
            let path = parts.next().expect("a path").to_string();
            sites.insert((path, line, col));
        } else if l.contains("error")
            && !l.starts_with("error: could not compile")
            && !l.contains("warning")
        {
            other.push(l.to_string());
        }
    }
    (sites, other)
}

/// The line and 0-based char column of the opening brace of the match
/// whose scrutinee starts at `line`, `col0`: the first brace group after
/// the token that starts there, at the same level.
fn brace_after(ts: Vec<TokenTree>, line: usize, col0: usize) -> Option<(usize, usize)> {
    let pos = (line, col0);
    let start = |t: &TokenTree| {
        let s = t.span().start();
        (s.line, s.column)
    };
    let end = |t: &TokenTree| {
        let s = t.span().end();
        (s.line, s.column)
    };
    let at = ts.iter().position(|t| start(t) >= pos);
    // Inside a group that starts before the position: descend.
    for t in &ts {
        if let TokenTree::Group(g) = t {
            if start(t) < pos && pos < end(t) {
                return brace_after(g.stream().into_iter().collect(), line, col0);
            }
        }
    }
    let i = at?;
    ts[i..].iter().find_map(|t| match t {
        TokenTree::Group(g) if g.delimiter() == Delimiter::Brace => {
            let s = g.span_open().start();
            Some((s.line, s.column))
        }
        _ => None,
    })
}

/// Byte offset of (1-based line, 0-based char column) in `text`.
fn offset(text: &str, line: usize, col0: usize) -> usize {
    let start: usize = text
        .split_inclusive('\n')
        .take(line - 1)
        .map(str::len)
        .sum();
    let rest = &text[start..];
    start + rest.char_indices().nth(col0).map_or(rest.len(), |(b, _)| b)
}

#[test]
#[ignore = "runs cargo check over a scratch copy of the workspace: minutes; see the module docs"]
fn oracle_h_parse_3_compiler_sites_are_hard_seams() {
    let dir = env_path("OM_CODE_ORACLE_DIR");
    let out_file = env_path("OM_CODE_ORACLE_OUT");
    let target = std::env::var("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| root().join("target"))
        .join("oracle");
    if dir.exists() {
        assert!(
            std::fs::read_dir(&dir)
                .expect("read the scratch dir")
                .next()
                .is_none(),
            "{} must be empty",
            dir.display()
        );
    }
    let listed = listed_files("oracle").expect("git lists the files");
    copy_tree(&root(), &dir, &listed);
    let g = link_repo(&dir, &listed).graph;
    let original = std::fs::read_to_string(dir.join(FILE)).expect("read the enums' file");
    let mut report = String::new();
    let mut all_covered = true;
    for name in ENUMS {
        let e = find_symbols(
            &g,
            &format!("om-harness::ir::harness_loop::{name}"),
            Some(SymbolKind::Enum),
        );
        assert_eq!(e.len(), 1, "{name}");
        let seams = enum_seams(&g, &e);
        let path_of = |u: u32| String::from_utf8_lossy(&g.units[u as usize].path).into_owned();
        let hard: BTreeSet<(String, u32, u32)> = seams
            .iter()
            .filter(|s| s.class == SeamClass::Hard)
            .map(|s| (path_of(s.unit), s.start, s.end))
            .collect();
        let soft: BTreeSet<(String, u32, u32)> = seams
            .iter()
            .filter(|s| s.class == SeamClass::Soft)
            .map(|s| (path_of(s.unit), s.start, s.end))
            .collect();
        let file_level: BTreeSet<String> = seams
            .iter()
            .filter(|s| s.class == SeamClass::File)
            .map(|s| path_of(s.unit))
            .collect();

        // Fresh files: the enum's file with the probe, the rest as copied.
        let mut originals: BTreeMap<String, String> = BTreeMap::new();
        originals.insert(FILE.to_string(), original.clone());
        let head = format!("pub enum {name} {{");
        let at = original
            .find(&head)
            .unwrap_or_else(|| panic!("{head} not in {FILE}"));
        let mut probed = original.clone();
        probed.insert_str(at + head.len(), "\n    OracleProbe,");
        // The probe adds one line after the enum's head: sites after it in
        // this file are one line down.
        let probe_line = original[..at].matches('\n').count() as u32 + 1;
        std::fs::write(dir.join(FILE), &probed).expect("write the probe");
        let mut inserts: BTreeMap<(String, u32), Vec<(usize, usize)>> = BTreeMap::new();
        let mut sites: BTreeSet<CSite> = BTreeSet::new();
        let mut rounds = 0;
        loop {
            rounds += 1;
            assert!(
                rounds <= MAX_ROUNDS,
                "{name}: no fixed point in {MAX_ROUNDS} rounds"
            );
            let (found, other) = check(&dir, &target);
            assert!(
                other.is_empty(),
                "{name}: errors other than E0004:\n{}",
                other.join("\n")
            );
            if found.is_empty() {
                break;
            }
            for (path, line, col) in found {
                let cur = std::fs::read_to_string(dir.join(&path)).expect("read a flagged file");
                originals.entry(path.clone()).or_insert_with(|| cur.clone());
                let ts = TokenStream::from_str(&cur).expect("a flagged file lexes");
                let (bl, bc) =
                    brace_after(ts.into_iter().collect(), line as usize, col as usize - 1)
                        .unwrap_or_else(|| {
                            panic!("{path}:{line}:{col}: no brace after the scrutinee")
                        });
                let off = offset(&cur, bl, bc + 1);
                let mut patched = cur.clone();
                patched.insert_str(off, ARM);
                std::fs::write(dir.join(&path), patched).expect("write a patch");
                // Back to the unpatched columns, then the unprobed lines.
                let ins = inserts.entry((path.clone(), line)).or_default();
                let shift: usize = ins
                    .iter()
                    .filter(|(c, _)| *c < col as usize - 1)
                    .map(|(_, n)| n)
                    .sum();
                let ocol = col - shift as u32;
                inserts
                    .entry((path.clone(), bl as u32))
                    .or_default()
                    .push((bc + 1, ARM.chars().count()));
                let oline = if path == FILE && line > probe_line {
                    line - 1
                } else {
                    line
                };
                sites.insert((path, oline, ocol));
            }
        }
        // Restore every file this enum touched.
        for (p, text) in &originals {
            std::fs::write(dir.join(p), text).expect("restore");
        }

        // Compare.
        let mut covered = 0;
        let mut misses = Vec::new();
        let mut flagged_hard: BTreeSet<(String, u32, u32)> = BTreeSet::new();
        for (path, line, col) in &sites {
            let text = std::fs::read_to_string(dir.join(path)).expect("read");
            let off = offset(&text, *line as usize, *col as usize - 1) as u32;
            let facts = facts_of(path, text.as_bytes());
            let innermost = facts
                .matches
                .iter()
                .filter(|m| m.span.start <= off && off < m.span.end)
                .min_by_key(|m| m.span.end - m.span.start);
            match innermost {
                Some(m) if hard.contains(&(path.clone(), m.span.start, m.span.end)) => {
                    covered += 1;
                    flagged_hard.insert((path.clone(), m.span.start, m.span.end));
                }
                Some(m) => {
                    let key = (path.clone(), m.span.start, m.span.end);
                    let says = if soft.contains(&key) {
                        "a SOFT seam"
                    } else if file_level.contains(path) {
                        "inside a FILE seam"
                    } else {
                        "no seam"
                    };
                    misses.push(format!("{path}:{line}:{col}: the match is {says}"));
                }
                None => {
                    let says = if file_level.contains(path) {
                        "inside a FILE seam"
                    } else {
                        "no seam"
                    };
                    misses.push(format!(
                        "{path}:{line}:{col}: no match in the facts here (a macro body?); {says}"
                    ));
                }
            }
        }
        let false_hard: Vec<String> = hard
            .iter()
            .filter(|k| !flagged_hard.contains(*k))
            .map(|(p, s, _)| {
                let text = std::fs::read_to_string(dir.join(p)).expect("read");
                let line = text[..*s as usize].matches('\n').count() + 1;
                let snippet: String = text[*s as usize..]
                    .lines()
                    .next()
                    .unwrap_or("")
                    .chars()
                    .take(100)
                    .collect();
                format!("{p}:{line}: {snippet}")
            })
            .collect();
        let recall = if sites.is_empty() {
            100.0
        } else {
            100.0 * covered as f64 / sites.len() as f64
        };
        let precision = if hard.is_empty() {
            100.0
        } else {
            100.0 * flagged_hard.len() as f64 / hard.len() as f64
        };
        all_covered &= covered == sites.len();
        let _ = writeln!(report, "## {name}");
        let _ = writeln!(
            report,
            "compiler sites: {}  hard seams: {}  soft: {}  file: {}  rounds: {rounds}",
            sites.len(),
            hard.len(),
            soft.len(),
            file_level.len()
        );
        let _ = writeln!(
            report,
            "recall: {covered}/{} = {recall:.1}%  precision: {}/{} = {precision:.1}%",
            sites.len(),
            flagged_hard.len(),
            hard.len()
        );
        let _ = writeln!(report, "compiler E0004 sites (unpatched coordinates):");
        for (p, l, c) in &sites {
            let _ = writeln!(report, "  {p}:{l}:{c}");
        }
        let _ = writeln!(report, "graph HARD seams:");
        for (p, s, e) in &hard {
            let text = std::fs::read_to_string(dir.join(p)).expect("read");
            let line = text[..*s as usize].matches('\n').count() + 1;
            let _ = writeln!(report, "  {p}:{line} (bytes {s}..{e})");
        }
        let _ = writeln!(report, "misses (compiler sites not HARD):");
        for m in &misses {
            let _ = writeln!(report, "  {m}");
        }
        let _ = writeln!(report, "HARD seams the compiler did not flag:");
        for f in &false_hard {
            let _ = writeln!(report, "  {f}");
        }
        let _ = writeln!(report);
        eprintln!(
            "{name}: {} compiler sites, {} hard, recall {recall:.1}%, precision {precision:.1}%",
            sites.len(),
            hard.len()
        );
    }
    std::fs::write(&out_file, &report)
        .unwrap_or_else(|e| panic!("write {}: {e}", out_file.display()));
    assert!(
        all_covered,
        "a compiler site is not a HARD seam; see {}",
        out_file.display()
    );
}
