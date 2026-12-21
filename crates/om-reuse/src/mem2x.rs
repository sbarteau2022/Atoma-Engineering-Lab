//! PR-MEM-2B: the joined session graph and lookup across sessions.
//!
//! Provenance: written in this repository (packet DAG-4, after the owner's
//! objection of 2026-12-21 to R-044). The walk is personalised PageRank
//! (Page et al. 1999; Haveliwala 2002), restart 0.15, as HippoRAG uses it
//! over a knowledge graph; BM25 as in [`crate::mem2`].
//!
//! One graph over every session: a node per session, per file and per symbol;
//! edges `reads` (a session to what it read), `contains` (a file to its
//! symbol), `seam` (a walked symbol to the file of each HARD, SOFT, USE or
//! ABI site its `seam_walk` result lists; FILE sites are name-only claims and
//! are not relations) and `cites` (K-CODE, between two file nodes). A lookup
//! in session `k` at request `i` ranks the files earlier sessions read and
//! this one has not; a positive is one this session reads later.

use crate::corpus::{bad, Split};
use crate::mem2::{load_all, power_line, terms, B, BOOT_SEED, K1, PRESSURE_CENTRE, RESAMPLES};
use crate::opt;
use crate::reads::Session;
use crate::stats::{boot_median, median};
use om_ir::OmError;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

/// Restart probability and iterations of the walk.
pub const RESTART: f64 = 0.15;
pub const ITERATIONS: usize = 50;
/// Seam kinds that are relations.
pub const SEAM_KINDS: [&str; 4] = ["HARD ", "SOFT ", "USE ", "ABI "];

/// One read, with what its text names.
struct Ev<'a> {
    sess: usize,
    req: usize,
    file: &'a str,
    symbol: Option<String>,
    seams: Vec<String>,
    cost: u64,
    text: &'a str,
}

/// The symbol `P::S` a `symbol` or `seams of` result names, and the files of
/// the seam sites it lists.
pub fn names(text: &str) -> (Option<String>, Vec<String>) {
    let first = text.lines().next().unwrap_or("");
    let rest = first
        .strip_prefix("symbol ")
        .or_else(|| first.strip_prefix("seams of "));
    let symbol = rest
        .and_then(|r| r.split(' ').next())
        .filter(|w| w.contains("::"))
        .map(str::to_string);
    let mut seams = Vec::new();
    if first.starts_with("seams of ") {
        for l in text.lines().skip(1) {
            let Some(r) = SEAM_KINDS.iter().find_map(|k| l.strip_prefix(k)) else {
                continue;
            };
            let site = r.split([' ', ':']).next().unwrap_or("");
            if !site.is_empty() {
                seams.push(site.to_string());
            }
        }
    }
    (symbol, seams)
}

fn events(sessions: &[Session]) -> Vec<Ev<'_>> {
    let mut out = Vec::new();
    for (k, s) in sessions.iter().enumerate() {
        for (i, r) in s.reqs.iter().enumerate() {
            for x in &r.reads {
                let (symbol, seams) = names(&x.text);
                out.push(Ev {
                    sess: k,
                    req: i,
                    file: &s.files[x.file as usize],
                    symbol,
                    seams,
                    cost: u64::from(x.cost),
                    text: &x.text,
                });
            }
        }
    }
    out
}

/// The graph of the events given: node names and undirected edges.
fn graph<'a>(
    evs: impl Iterator<Item = &'a Ev<'a>>,
    sessions: &[Session],
    code: &BTreeSet<(String, String)>,
) -> (BTreeMap<String, usize>, BTreeSet<(usize, usize)>) {
    let mut id: BTreeMap<String, usize> = BTreeMap::new();
    let mut edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut files: BTreeSet<String> = BTreeSet::new();
    fn node(id: &mut BTreeMap<String, usize>, name: String) -> usize {
        let n = id.len();
        *id.entry(name).or_insert(n)
    }
    let mut join = |a: usize, b: usize| {
        if a != b {
            edges.insert((a.min(b), a.max(b)));
        }
    };
    for e in evs {
        let s = node(&mut id, format!("session {}", sessions[e.sess].name));
        let f = node(&mut id, format!("file {}", e.file));
        files.insert(e.file.to_string());
        match &e.symbol {
            Some(sym) => {
                let y = node(&mut id, format!("symbol {sym}"));
                join(s, y);
                join(f, y);
                for site in &e.seams {
                    let g = node(&mut id, format!("file {site}"));
                    files.insert(site.clone());
                    join(y, g);
                }
            }
            None => join(s, f),
        }
    }
    for (a, b) in code {
        if files.contains(a) && files.contains(b) {
            let (x, y) = (id[&format!("file {a}")], id[&format!("file {b}")]);
            join(x, y);
        }
    }
    (id, edges)
}

/// Personalised PageRank from `query`, uniform edge weights.
fn walk(n: usize, edges: &BTreeSet<(usize, usize)>, query: &BTreeSet<usize>) -> Vec<f64> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(a, b) in edges {
        adj[a].push(b);
        adj[b].push(a);
    }
    let mut p = vec![0.0; n];
    if query.is_empty() {
        return p;
    }
    let e = 1.0 / query.len() as f64;
    for &q in query {
        p[q] = e;
    }
    for _ in 0..ITERATIONS {
        let mut next = vec![0.0; n];
        for (u, out) in adj.iter().enumerate() {
            if out.is_empty() || p[u] == 0.0 {
                continue;
            }
            let share = (1.0 - RESTART) * p[u] / out.len() as f64;
            for &v in out {
                next[v] += share;
            }
        }
        for &q in query {
            next[q] += RESTART * e;
        }
        p = next;
    }
    p
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Arm {
    Walk,
    Mru,
    Bm25,
}

/// What is known of a candidate: its latest read in an earlier session.
struct Cand<'a> {
    at: (usize, usize),
    cost: u64,
    text: &'a str,
}

struct Lookup<'a> {
    cands: BTreeMap<&'a str, Cand<'a>>,
    pos: BTreeSet<&'a str>,
    total: u64,
}

/// The lookup of session `k` at request `i`, if it has a positive.
fn lookup<'a>(evs: &'a [Ev<'a>], k: usize, i: usize) -> Option<Lookup<'a>> {
    let own: BTreeSet<&str> = evs
        .iter()
        .filter(|e| e.sess == k && e.req <= i)
        .map(|e| e.file)
        .collect();
    let mut cands: BTreeMap<&str, Cand<'_>> = BTreeMap::new();
    for e in evs.iter().filter(|e| e.sess < k && !own.contains(e.file)) {
        cands.insert(
            e.file,
            Cand {
                at: (e.sess, e.req),
                cost: e.cost,
                text: e.text,
            },
        );
    }
    let pos: BTreeSet<&str> = evs
        .iter()
        .filter(|e| e.sess == k && e.req > i && cands.contains_key(e.file))
        .map(|e| e.file)
        .collect();
    if pos.is_empty() {
        return None;
    }
    let total = cands.values().map(|c| c.cost).sum();
    Some(Lookup { cands, pos, total })
}

fn rank<'a>(
    arm: Arm,
    l: &Lookup<'a>,
    evs: &'a [Ev<'a>],
    sessions: &[Session],
    code: &BTreeSet<(String, String)>,
    k: usize,
    i: usize,
) -> Vec<&'a str> {
    let mut c: Vec<&str> = l.cands.keys().copied().collect();
    let base = |a: &&str, b: &&str| {
        l.cands[b]
            .at
            .cmp(&l.cands[a].at)
            .then_with(|| a.as_bytes().cmp(b.as_bytes()))
    };
    let score: BTreeMap<&str, f64> = match arm {
        Arm::Mru => BTreeMap::new(),
        Arm::Walk => {
            let known = evs
                .iter()
                .filter(|e| e.sess < k || (e.sess == k && e.req <= i));
            let (id, edges) = graph(known, sessions, code);
            let mut q = BTreeSet::new();
            for e in evs.iter().filter(|e| e.sess == k && e.req <= i) {
                q.insert(id[&format!("file {}", e.file)]);
                if let Some(s) = &e.symbol {
                    q.insert(id[&format!("symbol {s}")]);
                }
            }
            let p = walk(id.len(), &edges, &q);
            c.iter()
                .map(|f| (*f, p[id[&format!("file {f}")]]))
                .collect()
        }
        Arm::Bm25 => {
            let docs: BTreeMap<&str, Vec<String>> =
                c.iter().map(|f| (*f, terms(l.cands[f].text))).collect();
            let n = docs.len() as f64;
            let avgdl = docs.values().map(|d| d.len() as f64).sum::<f64>() / n.max(1.0);
            let mut q: BTreeSet<String> = BTreeSet::new();
            for r in &sessions[k].reqs[..=i] {
                q.extend(terms(&r.text));
            }
            let mut df: BTreeMap<&str, f64> = BTreeMap::new();
            for d in docs.values() {
                let set: BTreeSet<&str> = d.iter().map(String::as_str).collect();
                for t in set {
                    *df.entry(t).or_default() += 1.0;
                }
            }
            let mut out = BTreeMap::new();
            for (f, d) in &docs {
                let mut tf: BTreeMap<&str, f64> = BTreeMap::new();
                for t in d {
                    *tf.entry(t.as_str()).or_default() += 1.0;
                }
                let dl = d.len() as f64;
                let mut sc = 0.0;
                for (t, &tft) in &tf {
                    if !q.contains(*t) {
                        continue;
                    }
                    let nt = df[t];
                    let idf = (1.0 + (n - nt + 0.5) / (nt + 0.5)).ln();
                    sc +=
                        idf * tft * (K1 + 1.0) / (tft + K1 * (1.0 - B + B * dl / avgdl.max(1e-12)));
                }
                out.insert(*f, sc);
            }
            out
        }
    };
    c.sort_by(|a, b| {
        let (x, y) = (
            score.get(a).copied().unwrap_or(0.0),
            score.get(b).copied().unwrap_or(0.0),
        );
        y.total_cmp(&x).then_with(|| base(a, b))
    });
    c
}

/// Rank order kept while costs fit, skipping what does not fit.
fn keep<'a>(order: &[&'a str], l: &Lookup<'a>, budget: u64) -> BTreeSet<&'a str> {
    let mut used = 0;
    let mut out = BTreeSet::new();
    for f in order {
        let c = l.cands[f].cost;
        if used + c <= budget {
            used += c;
            out.insert(*f);
        }
    }
    out
}

/// `om-reuse mem2x --sessions DIR --tokenizer DIR --code-repo REPO --split FILE [--arms]`.
pub fn cmd_mem2x(args: &[String]) -> Result<(), OmError> {
    let (sessions, code) = load_all(args)?;
    let evs = events(&sessions);
    let mut all: Vec<(usize, usize, Lookup<'_>)> = Vec::new();
    for (k, s) in sessions.iter().enumerate() {
        for i in 0..s.reqs.len() {
            if let Some(l) = lookup(&evs, k, i) {
                all.push((k, i, l));
            }
        }
    }
    if all.is_empty() {
        return Err(bad("no scored cross-session lookup".into()));
    }
    let totals: Vec<f64> = all.iter().map(|l| l.2.total as f64).collect();
    let med = median(&totals);
    let mut best = (1024u64, f64::INFINITY);
    let mut b = 1024u64;
    while (b as f64) <= med {
        let d = (med / b as f64 - PRESSURE_CENTRE).abs();
        if d < best.1 {
            best = (b, d);
        }
        b += 1024;
    }
    let budget = best.0;
    let mut out = format!(
        "budget {budget} median_candidate_ids {med:.1} median_pressure {:.4} scored_lookups {}\n",
        med / budget as f64,
        all.len()
    );
    if !args.iter().any(|a| a == "--arms") {
        print!("{out}");
        return Ok(());
    }
    let arms = [(Arm::Walk, "W"), (Arm::Mru, "MRU"), (Arm::Bm25, "BM25")];
    let mut held: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    for (k, s) in sessions.iter().enumerate() {
        let ls: Vec<&(usize, usize, Lookup<'_>)> = all.iter().filter(|l| l.0 == k).collect();
        if ls.is_empty() {
            let _ = writeln!(
                out,
                "session {} {} excluded no_scored_lookup",
                s.name,
                s.split.name()
            );
            continue;
        }
        let pn: usize = ls.iter().map(|l| l.2.pos.len()).sum();
        let mut line = format!("session {} {} lookups {}", s.name, s.split.name(), ls.len());
        for (arm, name) in arms {
            let mut hits = 0;
            for (_, i, l) in &ls {
                let order = rank(arm, l, &evs, &sessions, &code, k, *i);
                hits += keep(&order, l, budget).intersection(&l.pos).count();
            }
            let r = hits as f64 * 10_000.0 / pn as f64;
            let _ = write!(line, " {name}={hits}/{pn} ({r:.0}bp)");
            if s.split == Split::Held {
                held.entry(name).or_default().push(r);
            }
        }
        let _ = writeln!(out, "{line}");
    }
    for x in ["MRU", "BM25"] {
        let gaps: Vec<f64> = held["W"].iter().zip(&held[x]).map(|(a, b)| a - b).collect();
        let (m, lo, hi) = boot_median(&gaps, RESAMPLES, BOOT_SEED);
        let verdict = if lo > 0.0 {
            "ABOVE_0"
        } else if hi <= 0.0 {
            "AT_OR_BELOW_0"
        } else {
            "CONTAINS_0"
        };
        let _ = writeln!(
            out,
            "gap W-{x} held n={} median {m:.1}bp ci95 [{lo:.1}, {hi:.1}] {verdict}",
            gaps.len()
        );
        if verdict == "CONTAINS_0" {
            let _ = writeln!(out, "{}", power_line(x, &gaps));
        }
    }
    print!("{out}");
    Ok(())
}

/// `om-reuse ktrace2 ... --out DIR`: the joined graph of every session as an
/// `om-edges 1` file for PR-MEM-3's measurer.
pub fn cmd_ktrace2(args: &[String]) -> Result<(), OmError> {
    let out = opt(args, "--out").ok_or_else(|| bad("--out DIR".into()))?;
    let (sessions, code) = load_all(args)?;
    let evs = events(&sessions);
    let (id, edges) = graph(evs.iter(), &sessions, &code);
    let mut names = vec![""; id.len()];
    for (name, &n) in &id {
        names[n] = name.as_str();
    }
    let mut e = format!("om-edges 1\nnodes {}\n", names.len());
    for (u, v) in &edges {
        let _ = writeln!(e, "{u} {v}");
    }
    om_bench::graph::parse_edge_file(e.as_bytes())
        .map_err(|x| bad(format!("ktrace2 edge file: {x}")))?;
    let dir = Path::new(out);
    std::fs::create_dir_all(dir).map_err(|x| OmError::Refused(format!("om-reuse: {out} ({x})")))?;
    let w = |name: &str, bytes: &[u8]| {
        std::fs::write(dir.join(name), bytes)
            .map_err(|x| OmError::Refused(format!("om-reuse: {name} ({x})")))
    };
    w("trace2-c1.edges", e.as_bytes())?;
    let mut nl = names.join("\n");
    nl.push('\n');
    w("trace2-c1.nodes", nl.as_bytes())?;
    let count = |p: &str| names.iter().filter(|n| n.starts_with(p)).count();
    println!(
        "nodes {} edges {} sessions {} files {} symbols {}",
        names.len(),
        edges.len(),
        count("session "),
        count("file "),
        count("symbol ")
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_result_names_its_symbol_and_its_typed_seam_sites() {
        let t = "seams of a/b.rs::S (graph x): 3 seams, 3 listed\nhard 1\nHARD a/c.rs:29 in f: m\nUSE a/d.rs:8: imports\nFILE a/e.rs:0: line 1: by name only\n";
        let (s, seams) = names(t);
        assert_eq!(s.as_deref(), Some("a/b.rs::S"));
        assert_eq!(seams, ["a/c.rs", "a/d.rs"]);
        assert_eq!(
            names("file a/b.rs lines 1..=2 of 2 (k)\nUSE x:1"),
            (None, vec![])
        );
        assert_eq!(
            names("symbol a/b.rs::T bytes 1..2").0.as_deref(),
            Some("a/b.rs::T")
        );
    }

    #[test]
    fn the_walk_keeps_its_mass_and_prefers_the_near_node() {
        // 0 - 1 - 2 - 3, query 0: nearer nodes score higher.
        let edges: BTreeSet<(usize, usize)> = [(0, 1), (1, 2), (2, 3)].into();
        let p = walk(4, &edges, &[0].into());
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(p[1] > p[2] && p[2] > p[3] && p[3] > 0.0);
        assert!(walk(4, &edges, &BTreeSet::new()).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn the_constants_are_the_blocks() {
        assert!((RESTART - 0.15).abs() < 1e-12);
        assert_eq!(ITERATIONS, 50);
    }
}
