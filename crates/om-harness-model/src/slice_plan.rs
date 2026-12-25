//! `om-loop slice plan` (packet PLAN-L, ONE_MIND.md §8.4.71): the
//! orchestrator's planner. Over a workspace, or over a declared area of it
//! (the brigade's block scope), it cuts the code into allocations of at
//! most `--max-lines` lines each, one per subagent, and writes them as a
//! decomposition that `om-loop slice check` and `om-loop dispatch` already
//! take. Every allocation is listed by path and line range (`src/a.rs
//! L235-310`), so an auditor reads exactly the lines a subagent was given.
//!
//! ```text
//! om-loop slice plan --workspace DIR --workspace-commit HEX [--workspace-exclude PATH]...
//!                    [--workspace-exclude-name NAME]... [--workspace-no-default-excludes]
//!                    --max-lines N [--area RULE]... [--prefix NAME] [--max-slices K]
//!                    [--manifest-out FILE] OUT
//! ```
//!
//! # How the cut is made
//!
//! The unit an allocation is made of is the smallest one the slice checks
//! can prove, never a bare line number:
//!
//! - a file of at most N lines is one unit, named by its path (an
//!   `interior <path>` rule: the whole file, its imports included);
//! - a longer file the code graph holds symbols for is cut into its
//!   top-level items (`interior-symbol <path>::<name>`), and an item longer
//!   than N lines is cut again into the items it encloses (the methods of
//!   an `impl` block), as deep as needed;
//! - a file the graph holds at file level only (not code, or a file the
//!   parser refused) and an item with nothing inside it to cut are one
//!   unit however long, and the allocation that holds it is marked `over`.
//!   So is an item whose inner items share a name with a definition outside
//!   it, since a rule of the cut could not own one without the other.
//!
//! A line range is how the cut is shown, not how it is bound. Lines move
//! with every edit; a symbol rule is bound to the span the graph gives at
//! the base commit, and the submission check proves every changed byte lies
//! inside it (ONE_MIND.md §8.4.71, "why symbols, not line numbers").
//!
//! The lines of a cut file outside every allocated item (its `use` lines,
//! module docs, the header and braces of an `impl` block that was cut) are
//! in no allocation: no subagent may change them. They are counted per
//! file, and printed, so the orchestrator sees what it kept.
//!
//! Units are packed in path order, then by position in the file, so an
//! allocation is a run of neighbouring code. A unit starts a new
//! allocation when it would take the current one over N.
//!
//! The planner proves its own output: the text it writes is parsed and put
//! through the dispatch check ([`crate::slice_command::check_tree`]) before
//! anything is written. A plan that fails the check is a fault of the
//! planner and is refused, naming why.
//!
//! Provenance: written in this repository (packet PLAN-L, 2026-12-25). No
//! code from other repositories.

use crate::code_command::linked_code;
use crate::slice_command::{
    canonical_exclusions, check_tree, commit_hex, exclusion_flag, manifest_of,
};
use crate::workspace::DirWorkspace;
use om_harness::agent::code::{CodePort, SymbolFact};
use om_harness::agent::slice::{Decomposition, Manifest};
use om_harness::agent::workspace::READ_LIMIT;
use om_harness::ir::harness_loop::{slice_rule_fault, slice_rule_matches};
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

/// How the planner reads a file's bytes by its workspace path.
pub type ReadFile<'a> = dyn FnMut(&[u8]) -> Result<Vec<u8>, String> + 'a;

/// The largest line budget an allocation may be given.
pub const MAX_LINES_LIMIT: u32 = 1_000_000;

/// What the planner is asked for.
#[derive(Clone, Debug)]
pub struct PlanAsk {
    /// At most this many lines in one allocation (1 ..= [`MAX_LINES_LIMIT`]).
    pub max_lines: u32,
    /// The area: slice rules (an exact path, or a directory prefix ending in
    /// `/`). Empty: every file of the manifest.
    pub areas: Vec<Vec<u8>>,
    /// The allocations are named `<prefix><n>`, `n` from 1 and zero-padded to
    /// at least two digits. 1 to 48 bytes of `[A-Za-z0-9_-]`; the command's
    /// default is `s`.
    pub prefix: String,
    /// Refuse a plan that needs more allocations than this.
    pub max_slices: Option<u32>,
}

/// One unit of an allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unit {
    pub path: Vec<u8>,
    /// `None`: the whole file.
    pub symbol: Option<Vec<u8>>,
    /// The 1-based line ranges, inclusive, in file order (a symbol with
    /// several definitions has one range for each).
    pub ranges: Vec<(u32, u32)>,
    /// The lines of all its ranges.
    pub lines: u32,
    /// Longer than the budget and not cut further (the module docs).
    pub over: bool,
}

impl Unit {
    /// `src/a.rs L235-310` or `src/a.rs::f L235-310`.
    pub fn text(&self) -> String {
        let mut t = String::from_utf8_lossy(&self.path).into_owned();
        if let Some(s) = &self.symbol {
            t.push_str("::");
            t.push_str(&String::from_utf8_lossy(s));
        }
        if self.ranges.is_empty() {
            t.push_str(" (empty)");
        }
        for (a, b) in &self.ranges {
            t.push_str(&format!(" L{a}-{b}"));
        }
        t
    }
}

/// One allocation: one subagent's lines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Allocation {
    pub name: String,
    pub units: Vec<Unit>,
    /// The sum of its units' lines; above the budget only when a unit is.
    pub lines: u32,
}

impl Allocation {
    pub fn over(&self) -> bool {
        self.units.iter().any(|u| u.over)
    }

    /// The window of each file the allocation holds, in order: the path,
    /// the first and last line of its units there, the count of units and
    /// of their lines. Lines inside a window that no unit holds belong to
    /// no allocation (they are the file's kept lines).
    pub fn windows(&self) -> Vec<(Vec<u8>, u32, u32, usize, u32)> {
        let mut out: Vec<(Vec<u8>, u32, u32, usize, u32)> = Vec::new();
        for u in &self.units {
            let first = u.ranges.first().map_or(0, |r| r.0);
            let last = u.ranges.iter().map(|r| r.1).max().unwrap_or(0);
            match out.last_mut() {
                Some(w) if w.0 == u.path => {
                    w.1 = w.1.min(first);
                    w.2 = w.2.max(last);
                    w.3 += 1;
                    w.4 += u.lines;
                }
                _ => out.push((u.path.clone(), first, last, 1, u.lines)),
            }
        }
        out
    }
}

/// The planner's answer.
#[derive(Clone, Debug)]
pub struct Plan {
    pub allocations: Vec<Allocation>,
    /// Files that were cut, with the count of their lines in no allocation.
    pub kept: Vec<(Vec<u8>, u32)>,
    /// The decomposition text (version 1 when no file was cut, else 2).
    pub text: String,
    /// Files of the area, whether cut or not.
    pub files: usize,
}

impl Plan {
    /// The report `om-loop slice plan` prints.
    pub fn report(&self, d: &Decomposition) -> String {
        let total: u64 = self.allocations.iter().map(|a| u64::from(a.lines)).sum();
        let kept: u64 = self.kept.iter().map(|(_, n)| u64::from(*n)).sum();
        let mut t = format!(
            "decomposition sha256={}\nfiles={} allocations={} allocated_lines={} kept_lines={}\n",
            d.digest(),
            self.files,
            self.allocations.len(),
            total,
            kept
        );
        for a in &self.allocations {
            t.push_str(&format!(
                "slice {} lines={}{}\n",
                a.name,
                a.lines,
                if a.over() { " over" } else { "" }
            ));
            for (path, first, last, items, lines) in a.windows() {
                t.push_str(&format!(
                    "  {} L{first}-{last} items={items} lines={lines}\n",
                    String::from_utf8_lossy(&path)
                ));
            }
            for u in &a.units {
                t.push_str(&format!("    {}\n", u.text()));
            }
        }
        for (p, n) in &self.kept {
            t.push_str(&format!("kept {} lines={n}\n", String::from_utf8_lossy(p)));
        }
        t
    }
}

/// Line starts of `bytes`: the byte offset where each line begins.
fn line_starts(bytes: &[u8]) -> Vec<u32> {
    let mut v = vec![0u32];
    for (i, b) in bytes.iter().enumerate() {
        if *b == b'\n' && i + 1 < bytes.len() {
            v.push(u32::try_from(i + 1).unwrap_or(u32::MAX));
        }
    }
    v
}

/// The count of lines of `bytes` (a last line without `\n` counts).
fn line_count(bytes: &[u8]) -> u32 {
    if bytes.is_empty() {
        return 0;
    }
    u32::try_from(line_starts(bytes).len()).unwrap_or(u32::MAX)
}

/// The 1-based line of byte `at`.
fn line_of(starts: &[u32], at: u32) -> u32 {
    u32::try_from(starts.partition_point(|s| *s <= at)).unwrap_or(u32::MAX)
}

/// The inclusive line range of a span (`end` is exclusive).
fn span_lines(starts: &[u32], s: &SymbolFact) -> (u32, u32) {
    let first = line_of(starts, s.start);
    let last = line_of(starts, s.end.saturating_sub(1).max(s.start));
    (first, last.max(first))
}

fn encloses(outer: &SymbolFact, inner: &SymbolFact) -> bool {
    outer.start <= inner.start && inner.end <= outer.end
}

/// The symbols of `pool` not enclosed by another of `pool`; of two with the
/// same span, the first in order.
fn outermost<'a>(pool: &[&'a SymbolFact]) -> Vec<&'a SymbolFact> {
    pool.iter()
        .enumerate()
        .filter(|(i, s)| {
            !pool.iter().enumerate().any(|(j, o)| {
                j != *i && encloses(o, s) && ((o.start, o.end) != (s.start, s.end) || j < *i)
            })
        })
        .map(|(_, s)| *s)
        .collect()
}

/// The outermost symbols, grouped by name (a symbol rule names every
/// definition of its name in the file), in order of first definition.
fn groups<'a>(outer: &[&'a SymbolFact]) -> Vec<Vec<&'a SymbolFact>> {
    let mut out: Vec<Vec<&SymbolFact>> = Vec::new();
    for s in outer {
        match out.iter_mut().find(|g| g[0].name == s.name) {
            Some(g) => g.push(s),
            None => out.push(vec![s]),
        }
    }
    out
}

/// Cut one name group of `path` into units of at most `max` lines.
fn cut(
    path: &[u8],
    all: &[SymbolFact],
    starts: &[u32],
    group: &[&SymbolFact],
    max: u32,
    out: &mut Vec<Unit>,
) {
    let mut ranges: Vec<(u32, u32)> = group.iter().map(|s| span_lines(starts, s)).collect();
    ranges.sort_unstable();
    let lines: u32 = ranges.iter().map(|(a, b)| b - a + 1).sum();
    let whole = |over: bool, out: &mut Vec<Unit>| {
        out.push(Unit {
            path: path.to_vec(),
            symbol: Some(group[0].name.clone()),
            ranges: ranges.clone(),
            lines,
            over,
        })
    };
    if lines <= max {
        return whole(false, out);
    }
    // The items strictly inside the group's definitions.
    let inside: Vec<&SymbolFact> = all
        .iter()
        .filter(|s| {
            group
                .iter()
                .any(|g| encloses(g, s) && (g.start, g.end) != (s.start, s.end))
        })
        .collect();
    let children = groups(&outermost(&inside));
    // A child name with a definition outside this group cannot be owned by
    // a rule of this cut alone: keep the group whole.
    let leaks = children.iter().any(|c| {
        all.iter()
            .filter(|s| s.name == c[0].name)
            .any(|s| !group.iter().any(|g| encloses(g, s)))
    });
    if children.is_empty() || leaks {
        return whole(true, out);
    }
    for c in &children {
        cut(path, all, starts, c, max, out);
    }
}

/// Whether `path` is in the area.
fn in_area(areas: &[Vec<u8>], path: &[u8]) -> bool {
    areas.is_empty() || areas.iter().any(|r| slice_rule_matches(r, path))
}

/// Plan `manifest`'s area under `ask`, reading each file's bytes through
/// `read` and its symbols from `code`.
pub fn plan(
    manifest: &Manifest,
    code: &dyn CodePort,
    read: &mut ReadFile<'_>,
    ask: &PlanAsk,
) -> Result<Plan, String> {
    if ask.max_lines == 0 || ask.max_lines > MAX_LINES_LIMIT {
        return Err(format!(
            "--max-lines must be 1 to {MAX_LINES_LIMIT}, got {}",
            ask.max_lines
        ));
    }
    if ask.prefix.is_empty()
        || ask.prefix.len() > 48
        || !ask
            .prefix
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(format!(
            "--prefix must be 1 to 48 bytes of [A-Za-z0-9_-], got {:?}",
            ask.prefix
        ));
    }
    for r in &ask.areas {
        if let Some(why) = slice_rule_fault(r, false) {
            return Err(format!("--area {:?}: {why}", String::from_utf8_lossy(r)));
        }
        if !manifest
            .entries
            .iter()
            .any(|e| slice_rule_matches(r, &e.path))
        {
            return Err(format!(
                "--area {:?} matches no file of the workspace",
                String::from_utf8_lossy(r)
            ));
        }
    }
    let mut units: Vec<Unit> = Vec::new();
    let mut kept: Vec<(Vec<u8>, u32)> = Vec::new();
    let mut files = 0usize;
    for e in manifest
        .entries
        .iter()
        .filter(|e| in_area(&ask.areas, &e.path))
    {
        files += 1;
        let bytes = read(&e.path)?;
        let n = line_count(&bytes);
        let whole_file = |over: bool| Unit {
            path: e.path.clone(),
            symbol: None,
            ranges: if n == 0 { vec![] } else { vec![(1, n)] },
            lines: n,
            over,
        };
        if n <= ask.max_lines {
            units.push(whole_file(false));
            continue;
        }
        let Ok(symbols) = code.symbols_of(&e.path) else {
            // File level only: nothing the checks can prove smaller.
            units.push(whole_file(true));
            continue;
        };
        let starts = line_starts(&bytes);
        let pool: Vec<&SymbolFact> = symbols.iter().collect();
        let top = groups(&outermost(&pool));
        if top.is_empty() {
            units.push(whole_file(true));
            continue;
        }
        let before = units.len();
        for g in &top {
            cut(&e.path, &symbols, &starts, g, ask.max_lines, &mut units);
        }
        units[before..].sort_by_key(|u| u.ranges.first().copied());
        let owned: u32 = units[before..].iter().map(|u| u.lines).sum();
        kept.push((e.path.clone(), n.saturating_sub(owned)));
    }
    if units.is_empty() {
        return Err("the area holds no file".to_string());
    }
    // Pack in order: a unit opens a new allocation when it would take the
    // current one over the budget.
    let mut packs: Vec<(Vec<Unit>, u32)> = Vec::new();
    for u in units {
        match packs.last_mut() {
            Some((us, lines)) if !us.is_empty() && *lines + u.lines <= ask.max_lines => {
                *lines += u.lines;
                us.push(u);
            }
            _ => {
                let l = u.lines;
                packs.push((vec![u], l));
            }
        }
    }
    if let Some(k) = ask.max_slices {
        if packs.len() > k as usize {
            return Err(format!(
                "the area needs {} allocations of at most {} lines, more than --max-slices {k}: raise --max-lines or narrow --area",
                packs.len(),
                ask.max_lines
            ));
        }
    }
    let width = packs.len().to_string().len().max(2);
    let allocations: Vec<Allocation> = packs
        .into_iter()
        .enumerate()
        .map(|(i, (units, lines))| Allocation {
            name: format!("{}{:0width$}", ask.prefix, i + 1),
            units,
            lines,
        })
        .collect();
    let v2 = allocations
        .iter()
        .any(|a| a.units.iter().any(|u| u.symbol.is_some()));
    let mut text = String::new();
    text.push_str(if v2 {
        "om-decomposition v2\n"
    } else {
        "om-decomposition v1\n"
    });
    text.push_str(&format!(
        "# written by om-loop slice plan: at most {} lines an allocation, area {}\n",
        ask.max_lines,
        if ask.areas.is_empty() {
            "the whole workspace".to_string()
        } else {
            ask.areas
                .iter()
                .map(|r| String::from_utf8_lossy(r).into_owned())
                .collect::<Vec<_>>()
                .join(" ")
        }
    ));
    text.push_str(&format!("base {}\n", manifest.digest()));
    if v2 {
        text.push_str(&format!("code {}\n", code.graph_digest()));
    }
    for a in &allocations {
        text.push_str(&format!(
            "\nslice {}\n# {} lines{}\n",
            a.name,
            a.lines,
            if a.over() { ", over the budget" } else { "" }
        ));
        for u in &a.units {
            text.push_str(&format!("# {}\n", u.text()));
            let path = String::from_utf8_lossy(&u.path);
            match &u.symbol {
                None => text.push_str(&format!("interior {path}\n")),
                Some(s) => text.push_str(&format!(
                    "interior-symbol {path}::{}\n",
                    String::from_utf8_lossy(s)
                )),
            }
        }
    }
    Ok(Plan {
        allocations,
        kept,
        text,
        files,
    })
}

fn usage(why: &str) -> ExitCode {
    eprintln!("om-loop slice plan: {why}");
    eprintln!(
        "usage: om-loop slice plan --workspace DIR --workspace-commit HEX [--workspace-exclude PATH...] \
         [--workspace-exclude-name NAME...] [--workspace-no-default-excludes] --max-lines N \
         [--area RULE...] [--prefix NAME] [--max-slices K] [--manifest-out FILE] OUT"
    );
    ExitCode::from(2)
}

/// `om-loop slice plan ...` (the arguments after `plan`).
pub fn plan_command(args: &[String]) -> ExitCode {
    let mut dir: Option<PathBuf> = None;
    let mut commit: Option<Vec<u8>> = None;
    let mut declared = Vec::new();
    let mut no_defaults = false;
    let mut max_lines: Option<u32> = None;
    let mut areas: Vec<Vec<u8>> = Vec::new();
    let mut prefix: Option<String> = None;
    let mut max_slices: Option<u32> = None;
    let mut manifest_out: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or(format!("{name} needs a value"));
        let num = |name: &str, v: String| {
            v.parse::<u32>()
                .map_err(|_| format!("{name} needs a whole number, got {v:?}"))
        };
        let step: Result<(), String> = match a.as_str() {
            "--workspace" => value(a).map(|v| dir = Some(PathBuf::from(v))),
            "--workspace-commit" => value(a)
                .and_then(|v| commit_hex(&v))
                .map(|c| commit = Some(c)),
            "--workspace-exclude" | "--workspace-exclude-name" => value(a)
                .and_then(|v| exclusion_flag(a, v))
                .map(|e| declared.push(e)),
            "--workspace-no-default-excludes" => {
                no_defaults = true;
                Ok(())
            }
            "--max-lines" if max_lines.is_none() => value(a)
                .and_then(|v| num("--max-lines", v))
                .map(|n| max_lines = Some(n)),
            "--max-slices" if max_slices.is_none() => value(a)
                .and_then(|v| num("--max-slices", v))
                .map(|n| max_slices = Some(n)),
            "--area" => value(a).map(|v| areas.push(v.into_bytes())),
            "--prefix" if prefix.is_none() => value(a).map(|v| prefix = Some(v)),
            "--manifest-out" if manifest_out.is_none() => {
                value(a).map(|v| manifest_out = Some(PathBuf::from(v)))
            }
            "--max-lines" | "--max-slices" | "--prefix" | "--manifest-out" => {
                Err(format!("{a} is given twice"))
            }
            flag if flag.starts_with("--") => Err(format!("unknown option {flag}")),
            path if out.is_none() => {
                out = Some(PathBuf::from(path));
                Ok(())
            }
            extra => Err(format!("one OUT file, got a second: {extra:?}")),
        };
        if let Err(why) = step {
            return usage(&why);
        }
    }
    let (Some(dir), Some(commit), Some(max_lines), Some(out)) = (dir, commit, max_lines, out)
    else {
        return usage("--workspace, --workspace-commit, --max-lines and OUT are required");
    };
    let exclusions = match canonical_exclusions(declared, no_defaults) {
        Ok(e) => e,
        Err(why) => return usage(&why),
    };
    let ask = PlanAsk {
        max_lines,
        areas,
        prefix: prefix.unwrap_or_else(|| "s".to_string()),
        max_slices,
    };
    let result = (|| -> Result<String, String> {
        let mut ws = DirWorkspace::open(&dir)?;
        let m = manifest_of(&mut ws, &commit, &exclusions)?;
        let paths: Vec<Vec<u8>> = m.entries.iter().map(|e| e.path.clone()).collect();
        let code = linked_code(&mut ws, &paths, &m.commit)?;
        let mut read = |p: &[u8]| {
            use om_harness::agent::workspace::WorkspacePort;
            ws.read(p, READ_LIMIT)
                .map_err(|fault| format!("cannot read {}: {fault:?}", String::from_utf8_lossy(p)))
        };
        let p = plan(&m, &code, &mut read, &ask)?;
        // The planner proves its own output before anything is written.
        let d = Decomposition::parse(p.text.as_bytes()).map_err(|e| {
            format!("the planner wrote a decomposition it cannot read (a planner fault): {e}")
        })?;
        check_tree(&d, &m, d.code.map(|_| &code)).map_err(|e| {
            format!("the planner's decomposition fails the dispatch check (a planner fault): {e}")
        })?;
        fs::write(&out, &p.text)
            .map_err(|e| format!("cannot write the decomposition {}: {e}", out.display()))?;
        if let Some(mo) = &manifest_out {
            fs::write(mo, m.text())
                .map_err(|e| format!("cannot write the manifest {}: {e}", mo.display()))?;
        }
        Ok(format!("base sha256={}\n{}", m.digest(), p.report(&d)))
    })();
    match result {
        Ok(text) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Err(why) => {
            eprintln!("om-loop: {why}");
            ExitCode::from(1)
        }
    }
}
