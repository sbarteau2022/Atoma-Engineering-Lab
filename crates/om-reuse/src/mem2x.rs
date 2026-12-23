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
use crate::stats::{boot_median, gap_verdict, median};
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
pub(crate) struct Ev<'a> {
    pub(crate) sess: usize,
    pub(crate) req: usize,
    pub(crate) file: &'a str,
    pub(crate) symbol: Option<String>,
    pub(crate) seams: Vec<String>,
    pub(crate) cost: u64,
    pub(crate) text: &'a str,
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

pub(crate) fn events(sessions: &[Session]) -> Vec<Ev<'_>> {
    let mut out = Vec::new();
    for (k, s) in sessions.iter().enumerate() {
        for (i, r) in s.reqs.iter().enumerate() {
            for x in &r.reads {
                let (symbol, seams) = names(x.result());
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
pub(crate) fn graph<'a>(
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
pub(crate) enum Arm {
    Walk,
    Mru,
    Bm25,
    /// How many earlier sessions read the candidate: what session hubs
    /// alone would give the walk.
    Pop,
}

/// What is known of a candidate: its latest read in an earlier session.
pub(crate) struct Cand<'a> {
    pub(crate) at: (usize, usize),
    pub(crate) cost: u64,
    pub(crate) text: &'a str,
}

pub(crate) struct Lookup<'a> {
    pub(crate) cands: BTreeMap<&'a str, Cand<'a>>,
    pub(crate) pos: BTreeSet<&'a str>,
    pub(crate) total: u64,
}

/// The lookup of session `k` at request `i`, if it has a positive.
pub(crate) fn lookup<'a>(evs: &'a [Ev<'a>], k: usize, i: usize) -> Option<Lookup<'a>> {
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

/// Higher score first; ties to the later latest read, then the path's bytes.
/// A candidate with no score has score 0.
pub(crate) fn sort_by_score<'a>(c: &mut [&'a str], score: &BTreeMap<&'a str, f64>, l: &Lookup<'a>) {
    c.sort_by(|a, b| {
        let (x, y) = (
            score.get(a).copied().unwrap_or(0.0),
            score.get(b).copied().unwrap_or(0.0),
        );
        y.total_cmp(&x)
            .then_with(|| l.cands[b].at.cmp(&l.cands[a].at))
            .then_with(|| a.as_bytes().cmp(b.as_bytes()))
    });
}

pub(crate) fn rank<'a>(
    arm: Arm,
    l: &Lookup<'a>,
    evs: &'a [Ev<'a>],
    sessions: &[Session],
    code: &BTreeSet<(String, String)>,
    k: usize,
    i: usize,
) -> Vec<&'a str> {
    let mut c: Vec<&str> = l.cands.keys().copied().collect();
    let score: BTreeMap<&str, f64> = match arm {
        Arm::Mru => BTreeMap::new(),
        Arm::Pop => {
            let mut by: BTreeMap<&str, BTreeSet<usize>> = BTreeMap::new();
            for e in evs.iter().filter(|e| e.sess < k) {
                by.entry(e.file).or_default().insert(e.sess);
            }
            c.iter().map(|f| (*f, by[f].len() as f64)).collect()
        }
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
    sort_by_score(&mut c, &score, l);
    c
}

/// Rank order kept while costs fit, skipping what does not fit.
pub(crate) fn keep<'a>(order: &[&'a str], l: &Lookup<'a>, budget: u64) -> BTreeSet<&'a str> {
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

/// Every scored lookup `(k, i, lookup)`, the budget PR-MEM-2's rule gives
/// them, and the line that states it.
pub(crate) type Scored<'a> = (Vec<(usize, usize, Lookup<'a>)>, u64, String);

pub(crate) fn scored<'a>(sessions: &[Session], evs: &'a [Ev<'a>]) -> Result<Scored<'a>, OmError> {
    let mut all: Vec<(usize, usize, Lookup<'_>)> = Vec::new();
    for (k, s) in sessions.iter().enumerate() {
        for i in 0..s.reqs.len() {
            if let Some(l) = lookup(evs, k, i) {
                all.push((k, i, l));
            }
        }
    }
    if all.is_empty() {
        return Err(bad("no scored cross-session lookup".into()));
    }
    let totals: Vec<f64> = all.iter().map(|l| l.2.total as f64).collect();
    let med = median(&totals);
    if med < 1024.0 {
        return Err(bad(format!(
            "median candidate cost {med} is under 1,024 ids: the budget rule has no value"
        )));
    }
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
    let out = format!(
        "budget {budget} median_candidate_ids {med:.1} median_pressure {:.4} scored_lookups {}\n",
        med / budget as f64,
        all.len()
    );
    Ok((all, budget, out))
}

/// `om-reuse mem2x --sessions DIR --tokenizer DIR --code-repo REPO --split FILE [--arms]`.
pub fn cmd_mem2x(args: &[String]) -> Result<(), OmError> {
    let (sessions, code) = load_all(args)?;
    let evs = events(&sessions);
    let (all, budget, mut out) = scored(&sessions, &evs)?;
    if !args.iter().any(|a| a == "--arms") {
        print!("{out}");
        return Ok(());
    }
    let arms = [
        (Arm::Walk, "W"),
        (Arm::Mru, "MRU"),
        (Arm::Bm25, "BM25"),
        (Arm::Pop, "POP"),
    ];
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
    for x in ["MRU", "BM25", "POP"] {
        let gaps: Vec<f64> = held["W"].iter().zip(&held[x]).map(|(a, b)| a - b).collect();
        let (m, lo, hi) = boot_median(&gaps, RESAMPLES, BOOT_SEED);
        let verdict = gap_verdict(lo, hi);
        let _ = writeln!(
            out,
            "gap W-{x} held n={} median {m:.1}bp ci95 [{lo:.1}, {hi:.1}] {verdict}",
            gaps.len()
        );
        if verdict == "CONTAINS_0" {
            let _ = writeln!(out, "{}", power_line("W", x, &gaps));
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

    use crate::reads::{CallNode, ReadEv, Req};

    /// Sessions from (file, text) reads per request; files are named as given.
    fn sess(name: &str, reqs: &[&[(&str, &str)]]) -> Session {
        let mut files: Vec<String> = Vec::new();
        let mut out = Vec::new();
        for r in reqs {
            let mut reads = Vec::new();
            for (f, t) in *r {
                let ix = files.iter().position(|x| x == f).unwrap_or_else(|| {
                    files.push((*f).to_string());
                    files.len() - 1
                });
                reads.push(ReadEv {
                    result: None,
                    call: 0,
                    file: ix as u32,
                    cost: 10,
                    text_sha: [0; 32],
                    text: (*t).to_string(),
                });
            }
            out.push(Req {
                calls: vec![],
                reads,
                calls_known: 0,
                text: r.iter().map(|x| x.1).collect::<Vec<_>>().join("\n"),
            });
        }
        Session {
            name: name.to_string(),
            split: Split::Held,
            files,
            calls: vec![CallNode { file: None }],
            reqs: out,
        }
    }

    fn orders(ss: &[Session], k: usize, i: usize) -> Vec<Vec<String>> {
        let evs = events(ss);
        let l = lookup(&evs, k, i).expect("scored");
        let code = BTreeSet::new();
        [Arm::Walk, Arm::Mru, Arm::Bm25, Arm::Pop]
            .iter()
            .map(|&a| {
                rank(a, &l, &evs, ss, &code, k, i)
                    .into_iter()
                    .map(str::to_string)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn a_lookup_takes_earlier_sessions_files_and_later_reads_as_positives() {
        let ss = [
            sess(
                "s1",
                &[
                    &[("a", "file a one")],
                    &[("b", "file b"), ("a", "file a two")],
                ],
            ),
            sess(
                "s2",
                &[&[("c", "file c")], &[("a", "file a")], &[("b", "file b")]],
            ),
        ];
        let evs = events(&ss);
        assert!(
            lookup(&evs, 0, 0).is_none(),
            "the first session has no candidates"
        );
        let l = lookup(&evs, 1, 0).expect("scored");
        assert_eq!(l.cands.keys().copied().collect::<Vec<_>>(), ["a", "b"]);
        assert_eq!(l.pos, ["a", "b"].into());
        assert_eq!(l.cands["a"].text, "file a two");
        assert_eq!(l.cands["a"].at, (0, 1));
        // Once read by this session a file is no candidate.
        let l = lookup(&evs, 1, 1).expect("scored");
        assert_eq!(l.cands.keys().copied().collect::<Vec<_>>(), ["b"]);
        assert!(lookup(&evs, 1, 2).is_none());
    }

    #[test]
    fn no_arm_sees_this_sessions_future_or_a_later_session() {
        let early = sess(
            "s1",
            &[
                &[("a", "file a alpha")],
                &[("b", "file b beta"), ("d", "file d")],
            ],
        );
        let now = |later: &str| {
            sess(
                "s2",
                &[
                    &[("c", "file c alpha")],
                    &[(later, "file x")],
                    &[("a", "file a")],
                ],
            )
        };
        let base = [early.clone(), now("b"), sess("s3", &[&[("a", "file a")]])];
        let other = [
            early,
            now("d"),
            sess("s3", &[&[("d", "file d")], &[("b", "file b")]]),
        ];
        assert_eq!(orders(&base, 1, 0), orders(&other, 1, 0));
    }

    #[test]
    fn a_symbol_joins_its_file_and_only_typed_seams_are_edges() {
        let ss = [sess(
            "s1",
            &[&[(
                "a.rs",
                "seams of a.rs::S (g): 2 seams\nUSE b.rs:1: imports\nFILE c.rs:0: by name",
            )]],
        )];
        let evs = events(&ss);
        let code: BTreeSet<(String, String)> = [("a.rs".to_string(), "b.rs".to_string())].into();
        let (id, edges) = graph(evs.iter(), &ss, &code);
        let n = |x: &str| id[x];
        let has = |a: &str, b: &str| edges.contains(&(n(a).min(n(b)), n(a).max(n(b))));
        assert!(!id.contains_key("file c.rs"));
        assert!(has("session s1", "symbol a.rs::S") && has("file a.rs", "symbol a.rs::S"));
        assert!(has("symbol a.rs::S", "file b.rs") && has("file a.rs", "file b.rs"));
        assert!(!has("session s1", "file a.rs"));
        assert_eq!(edges.len(), 4);
    }

    #[test]
    fn the_constants_are_the_blocks() {
        assert!((RESTART - 0.15).abs() < 1e-12);
        assert_eq!(ITERATIONS, 50);
    }
}
