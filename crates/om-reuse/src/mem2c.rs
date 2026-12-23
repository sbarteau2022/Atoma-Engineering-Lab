//! PR-MEM-2C: lookup across sessions by node address.
//!
//! Provenance: written in this repository (packet DAG-4, after R-045 and
//! R-046). The addresses are PR-SIG-1's product space (a hyperboloid times a
//! Euclidean factor, Gu et al. 2019) fitted to graph distances by
//! `om_bench::signature::fit_until`; the lookup is nearest neighbour in that
//! space. The controls: the flat space of the same dimension, the same radii
//! with random directions, the same fit on a type-preserving rewired graph
//! (`crate::sig2::typed_rewire`), and the exact graph distance with no space.
//!
//! In session `k` the space is fitted once, on the joined graph of the
//! sessions before `k`. What `k` has touched by request `i` is the query: an
//! addressed node stands for itself, an unaddressed one for its addressed
//! neighbours in the graph known at the lookup.

use crate::corpus::{bad, Split};
use crate::mem2::{load_split, BOOT_SEED, RESAMPLES};
use crate::mem2x::{events, graph, keep, rank, scored, sort_by_score, Arm, Ev, Lookup};
use crate::opt;
use crate::reads::Session;
use crate::sig2::{largest, typed_rewire};
use crate::stats::{boot_mean, boot_median, gap_verdict, Mix};
use om_bench::signature::{
    distance, draw_split_and_init, fit_seed, fit_until, Pairs, STOP_CEILING, TOTAL_DIM,
};
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

/// Hyperbolic dimensions of the address space (of `TOTAL_DIM`): the split
/// R-046 found best on corpus c1.
pub const A_HYP: usize = 4;
/// Ids the kept set may cost: a quarter of the served 32,768-id window.
pub const BUDGET_IDS: u64 = 8192;
/// A component under this many nodes gets no addresses.
pub const FLOOR: usize = 8;
/// More than this share of scored sessions with an unsettled fit leaves the
/// geometric readings UNDETERMINED (one tenth).
pub const UNSETTLED_TENTHS: usize = 1;

/// Fitted addresses of one graph's largest component.
pub struct Space {
    pub a: usize,
    pub sigma: f64,
    /// Node name to its `TOTAL_DIM` coordinates.
    pub x: BTreeMap<String, Vec<f64>>,
    pub steps: usize,
    pub settled: bool,
    pub loss: f64,
}

pub(crate) fn digest(n: usize, edges: &BTreeSet<(usize, usize)>) -> [u8; 32] {
    let mut e = format!("om-edges 1\nnodes {n}\n");
    for (u, v) in edges {
        let _ = writeln!(e, "{u} {v}");
    }
    Sha256::digest(e.as_bytes()).into()
}

pub(crate) fn tagged_seed(d: &[u8; 32], tag: &[u8]) -> u64 {
    let mut h = Sha256::new();
    h.update(d);
    h.update(tag);
    let o: [u8; 32] = h.finalize().into();
    u64::from_le_bytes([o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]])
}

pub(crate) fn adjacency(n: usize, edges: &BTreeSet<(usize, usize)>) -> Vec<Vec<usize>> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(u, v) in edges {
        adj[u].push(v);
        adj[v].push(u);
    }
    adj
}

/// Distances from the sources, `u32::MAX` where unreachable.
pub(crate) fn bfs(adj: &[Vec<usize>], from: impl Iterator<Item = usize>) -> Vec<u32> {
    let mut d = vec![u32::MAX; adj.len()];
    let mut q = VecDeque::new();
    for s in from {
        if d[s] == u32::MAX {
            d[s] = 0;
            q.push_back(s);
        }
    }
    while let Some(u) = q.pop_front() {
        for &v in &adj[u] {
            if d[v] == u32::MAX {
                d[v] = d[u] + 1;
                q.push_back(v);
            }
        }
    }
    d
}

/// Fit split `a` to the graph distances of the largest component, every pair
/// in the loss. `None` under the floor.
pub fn embed(names: &[String], edges: &BTreeSet<(usize, usize)>, a: usize) -> Option<Space> {
    embed_dim(names, edges, TOTAL_DIM, a)
}

/// `embed` in a space of `total` dimensions, `a` of them hyperbolic
/// (PR-MEM-2D's dimension sweep).
pub fn embed_dim(
    names: &[String],
    edges: &BTreeSet<(usize, usize)>,
    total: usize,
    a: usize,
) -> Option<Space> {
    let members: Vec<usize> = largest(names.len(), edges).into_iter().collect();
    let m = members.len();
    if m < FLOOR {
        return None;
    }
    let adj = adjacency(names.len(), edges);
    let mut p = Pairs {
        i: Vec::new(),
        j: Vec::new(),
        g: Vec::new(),
    };
    for (li, &u) in members.iter().enumerate() {
        let d = bfs(&adj, std::iter::once(u));
        for (lj, &v) in members.iter().enumerate().skip(li + 1) {
            p.i.push(li as u32);
            p.j.push(lj as u32);
            p.g.push(f64::from(d[v]));
        }
    }
    let seed = fit_seed(&digest(names.len(), edges), 1);
    let (_, init) = draw_split_and_init(seed, p.len(), m, total);
    let held = vec![false; p.len()];
    let (x, sigma, loss, steps, settled) = fit_until(&p, &held, &init, total, a, STOP_CEILING);
    let x = members
        .iter()
        .enumerate()
        .map(|(l, &g)| (names[g].clone(), x[l * total..(l + 1) * total].to_vec()))
        .collect();
    Some(Space {
        a,
        sigma,
        x,
        steps,
        settled,
        loss,
    })
}

/// The same space with every node's direction drawn afresh in each factor,
/// its norm in each factor kept.
pub fn random_directions(s: &Space, seed: u64) -> Space {
    let mut g = Mix(seed);
    let unit = |g: &mut Mix| (g.next() >> 11) as f64 / (1u64 << 53) as f64;
    let gauss = |g: &mut Mix| {
        let (u, v) = (unit(g).max(f64::MIN_POSITIVE), unit(g));
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    };
    let x =
        s.x.iter()
            .map(|(name, row)| {
                let mut out = vec![0.0; row.len()];
                for (lo, hi) in [(0, s.a), (s.a, row.len())] {
                    if lo == hi {
                        continue;
                    }
                    let norm = row[lo..hi].iter().map(|c| c * c).sum::<f64>().sqrt();
                    let dir: Vec<f64> = (lo..hi).map(|_| gauss(&mut g)).collect();
                    let dn = dir.iter().map(|c| c * c).sum::<f64>().sqrt().max(1e-300);
                    for (k, c) in dir.iter().enumerate() {
                        out[lo + k] = c / dn * norm;
                    }
                }
                (name.clone(), out)
            })
            .collect();
    Space {
        a: s.a,
        sigma: s.sigma,
        x,
        steps: s.steps,
        settled: s.settled,
        loss: s.loss,
    }
}

/// What session `k` starts with: the spaces fitted on the earlier sessions.
pub struct Start {
    pub nodes: usize,
    pub th: Option<Space>,
    pub te: Option<Space>,
    pub thr: Option<Space>,
    pub tht: Option<Space>,
}

pub(crate) fn start(
    evs: &[Ev<'_>],
    sessions: &[Session],
    code: &BTreeSet<(String, String)>,
    k: usize,
) -> Start {
    let (id, edges) = graph(evs.iter().filter(|e| e.sess < k), sessions, code);
    let mut names = vec![String::new(); id.len()];
    for (name, &n) in &id {
        names[n].clone_from(name);
    }
    let th = embed(&names, &edges, A_HYP);
    let te = embed(&names, &edges, 0);
    let d = digest(names.len(), &edges);
    let thr = th
        .as_ref()
        .map(|s| random_directions(s, tagged_seed(&d, b"random-direction")));
    let kinds: Vec<&str> = names
        .iter()
        .map(|n| n.split(' ').next().unwrap_or(""))
        .collect();
    let rewired = typed_rewire(&kinds, &edges, tagged_seed(&d, b"typed-rewire-lookup"));
    let tht = embed(&names, &rewired, A_HYP);
    Start {
        nodes: names.len(),
        th,
        te,
        thr,
        tht,
    }
}

/// The graph known at the lookup and the nodes session `k` has touched.
pub(crate) struct Known {
    pub(crate) names: Vec<String>,
    pub(crate) adj: Vec<Vec<usize>>,
    pub(crate) touched: BTreeSet<usize>,
}

pub(crate) fn known(
    evs: &[Ev<'_>],
    sessions: &[Session],
    code: &BTreeSet<(String, String)>,
    k: usize,
    i: usize,
) -> Known {
    let (id, edges) = graph(
        evs.iter()
            .filter(|e| e.sess < k || (e.sess == k && e.req <= i)),
        sessions,
        code,
    );
    let mut touched = BTreeSet::new();
    for e in evs.iter().filter(|e| e.sess == k && e.req <= i) {
        touched.insert(id[&format!("file {}", e.file)]);
        if let Some(s) = &e.symbol {
            touched.insert(id[&format!("symbol {s}")]);
        }
    }
    let mut names = vec![String::new(); id.len()];
    for (name, &n) in &id {
        names[n].clone_from(name);
    }
    Known {
        adj: adjacency(names.len(), &edges),
        names,
        touched,
    }
}

/// The query of a lookup in a space: the rows of what the session has
/// touched, an unaddressed node standing for its addressed neighbours.
pub(crate) fn query_rows<'s>(s: &'s Space, kn: &Known) -> Vec<&'s Vec<f64>> {
    let mut q: Vec<&Vec<f64>> = Vec::new();
    for &t in &kn.touched {
        match s.x.get(&kn.names[t]) {
            Some(row) => q.push(row),
            None => q.extend(kn.adj[t].iter().filter_map(|&v| s.x.get(&kn.names[v]))),
        }
    }
    q
}

/// Nearest first by address: a candidate's score is minus its least distance
/// to the query rows. Unaddressed candidates come last; with no query row the
/// order is MRU's.
pub(crate) fn by_address<'a>(space: Option<&Space>, kn: &Known, l: &Lookup<'a>) -> Vec<&'a str> {
    let mut c: Vec<&str> = l.cands.keys().copied().collect();
    let mut score = BTreeMap::new();
    if let Some(s) = space {
        let q = query_rows(s, kn);
        if !q.is_empty() {
            for f in &c {
                let sc = match s.x.get(&format!("file {f}")) {
                    Some(row) => -q
                        .iter()
                        .map(|r| distance(row, r, s.a, s.sigma))
                        .fold(f64::INFINITY, f64::min),
                    None => f64::NEG_INFINITY,
                };
                score.insert(*f, sc);
            }
        }
    }
    sort_by_score(&mut c, &score, l);
    c
}

/// Nearest first by exact graph distance from what the session has touched.
pub(crate) fn by_path<'a>(kn: &Known, l: &Lookup<'a>) -> Vec<&'a str> {
    let mut c: Vec<&str> = l.cands.keys().copied().collect();
    let d = bfs(&kn.adj, kn.touched.iter().copied());
    let at: BTreeMap<&str, usize> = kn
        .names
        .iter()
        .enumerate()
        .map(|(n, name)| (name.as_str(), n))
        .collect();
    let score: BTreeMap<&str, f64> = c
        .iter()
        .map(|f| {
            let n = at[format!("file {f}").as_str()];
            let sc = if d[n] == u32::MAX {
                f64::NEG_INFINITY
            } else {
                -f64::from(d[n])
            };
            (*f, sc)
        })
        .collect();
    sort_by_score(&mut c, &score, l);
    c
}

pub const ARMS: [&str; 12] = [
    "TH", "TE", "THR", "THT", "SP", "W", "MRU", "BM25", "POP", "THP", "THRP", "THTP",
];
/// Reciprocal rank fusion's constant (Cormack, Clarke and Buettcher 2009).
pub const RRF_K: f64 = 60.0;
/// A gap is `ABOVE_0` only with at least this many sessions off 0: six
/// sessions of one sign is the fewest a two-sided sign test puts under 5%.
pub const MIN_UNTIED: usize = 6;
/// More than this share of the split's sessions left out voids the corpus
/// (one quarter).
pub const MAX_LEFT_OUT_QUARTERS: usize = 1;

/// Reciprocal rank fusion of two orders of the same candidates.
fn fuse<'a>(x: &[&'a str], y: &[&'a str], l: &Lookup<'a>) -> Vec<&'a str> {
    let mut score: BTreeMap<&str, f64> = BTreeMap::new();
    for o in [x, y] {
        for (r, f) in o.iter().enumerate() {
            *score.entry(*f).or_default() += 1.0 / (RRF_K + r as f64 + 1.0);
        }
    }
    let mut c: Vec<&str> = x.to_vec();
    sort_by_score(&mut c, &score, l);
    c
}

/// The verdicts of the gaps `a - b` named, joined: every one above 0 gives
/// `yes`; any at or below 0 gives `no`; else `UNDETERMINED`.
pub fn joint(verdicts: &[&str], yes: &'static str, no: &'static str) -> &'static str {
    if verdicts.iter().all(|v| *v == "ABOVE_0") {
        yes
    } else if verdicts.contains(&"AT_OR_BELOW_0") {
        no
    } else {
        "UNDETERMINED"
    }
}

/// A session whose fits cannot carry a geometric reading: a fit that did not
/// settle, or a rewired control that addresses fewer than nine tenths of the
/// nodes TH addresses (PR-SIG-2's rule, counted on TH's own nodes: a rewire
/// that breaks the component can leave another one largest), so that
/// TH - THT would measure who has an address and not how the graph is wired.
pub fn unfit(st: &Start) -> bool {
    let loose = |sp: &Option<Space>| sp.as_ref().is_some_and(|x| !x.settled);
    let thin = match (&st.th, &st.tht) {
        (Some(t), Some(c)) => {
            t.x.keys().filter(|n| c.x.contains_key(*n)).count() * 10 < t.x.len() * 9
        }
        (Some(_), None) => true,
        (None, _) => false,
    };
    loose(&st.th) || loose(&st.te) || loose(&st.tht) || thin
}

/// More than one tenth of the scored sessions unfit.
pub fn over_tenth(unfit: usize, scored: usize) -> bool {
    unfit * 10 > scored * UNSETTLED_TENTHS
}

/// G-STAT's verdict with the tie floor: an interval above 0 that rests on
/// fewer than `MIN_UNTIED` sessions off 0 only contains 0.
pub fn verdict(gaps: &[f64], lo: f64, hi: f64) -> &'static str {
    let untied = gaps.iter().filter(|g| **g != 0.0).count();
    match gap_verdict(lo, hi) {
        "ABOVE_0" if untied < MIN_UNTIED => "CONTAINS_0",
        v => v,
    }
}

/// A reading: its name, whether it is geometric (gated by the unfit rule),
/// the gaps it joins, and its two words.
pub type Reading = (
    &'static str,
    bool,
    &'static [(&'static str, &'static str)],
    &'static str,
    &'static str,
);
pub const READINGS: [Reading; 4] = [
    (
        "address_lookup",
        true,
        &[
            ("TH", "MRU"),
            ("TH", "POP"),
            ("TH", "BM25"),
            ("TH", "THR"),
            ("TH", "THT"),
        ],
        "HELPS",
        "NEGATIVE",
    ),
    (
        "hyperbolic_over_flat",
        true,
        &[("TH", "TE")],
        "HOLDS",
        "FAILS",
    ),
    (
        "walk_over_baselines",
        false,
        &[("W", "MRU"), ("W", "BM25"), ("W", "POP")],
        "HOLDS",
        "NEGATIVE",
    ),
    (
        "address_adds_to_popularity",
        true,
        &[("THP", "POP"), ("THP", "THRP"), ("THP", "THTP")],
        "HOLDS",
        "NEGATIVE",
    ),
];
/// Gaps printed and claimed by nothing: what the controls do against the
/// baselines, and the address against the walk and the exact path.
pub const SHOWN: [(&str, &str); 6] = [
    ("TH", "W"),
    ("TH", "SP"),
    ("THR", "MRU"),
    ("THR", "POP"),
    ("THR", "BM25"),
    ("THRP", "POP"),
];

/// One reading's line: its word and, where a gap at or below 0 decided it,
/// that gap.
pub fn read_line(r: &Reading, v: &BTreeMap<(&str, &str), &str>, too_many: bool) -> String {
    let (name, geometric, pairs, yes, no) = *r;
    if geometric && too_many {
        return format!("reading {name} UNDETERMINED (unfit sessions)");
    }
    let vs: Vec<&str> = pairs.iter().map(|p| v[p]).collect();
    let word = joint(&vs, yes, no);
    let mut line = format!("reading {name} {word}");
    if word == no {
        for (p, x) in pairs.iter().zip(&vs) {
            if *x == "AT_OR_BELOW_0" {
                let _ = write!(line, " by {}-{}", p.0, p.1);
            }
        }
    }
    line
}

/// `om-reuse mem2c --sessions DIR --tokenizer DIR --code-repo REPO --split FILE
/// [--excluded FILE] [--budget-ids ruled]`.
pub fn cmd_mem2c(args: &[String]) -> Result<(), OmError> {
    let excluded: BTreeSet<String> = match opt(args, "--excluded") {
        Some(f) => std::fs::read_to_string(f)
            .map_err(|e| OmError::Refused(format!("om-reuse: {f} ({e})")))?
            .lines()
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect(),
        None => BTreeSet::new(),
    };
    let (sessions, code, skipped) = load_split(args, &excluded, opt(args, "--excluded").is_some())?;
    let evs = events(&sessions);
    let (all, ruled, mut out) = scored(&sessions, &evs)?;
    for (name, why) in &skipped {
        let _ = writeln!(out, "left_out {name} {why}");
    }
    let named = sessions.len() + skipped.len();
    let _ = writeln!(out, "left_out_total {} of {named}", skipped.len());
    if skipped.len() * 4 > named * MAX_LEFT_OUT_QUARTERS {
        print!("{out}");
        return Err(bad(
            "over one quarter of the split's sessions are left out: the corpus is void".into(),
        ));
    }
    let budget = match opt(args, "--budget-ids") {
        Some("ruled") => ruled,
        Some(b) => return Err(bad(format!("--budget-ids {b}: only `ruled` is a reading"))),
        None => BUDGET_IDS,
    };
    let _ = writeln!(out, "budget_used {budget}");
    let (mut pos_all, mut pos_over) = (0usize, 0usize);
    for (_, _, l) in &all {
        pos_all += l.pos.len();
        pos_over += l.pos.iter().filter(|f| l.cands[*f].cost > budget).count();
    }
    let _ = writeln!(out, "positives {pos_all} cost_over_budget {pos_over}");
    let ks: Vec<usize> = (0..sessions.len())
        .filter(|k| all.iter().any(|l| l.0 == *k))
        .collect();
    for (k, s) in sessions.iter().enumerate() {
        if !ks.contains(&k) {
            let _ = writeln!(out, "session {} {} lookups 0", s.name, s.split.name());
        }
    }
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let mut starts: BTreeMap<usize, Start> = BTreeMap::new();
    for chunk in ks.chunks(threads) {
        let done: Vec<(usize, Start)> = std::thread::scope(|sc| {
            let hs: Vec<_> = chunk
                .iter()
                .map(|&k| {
                    let (evs, sessions, code) = (&evs, &sessions, &code);
                    sc.spawn(move || (k, start(evs, sessions, code, k)))
                })
                .collect();
            hs.into_iter()
                .map(|h| h.join().map_err(|_| bad("a fit thread panicked".into())))
                .collect::<Result<_, _>>()
        })?;
        starts.extend(done);
    }
    let mut held: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let (mut scored_held, mut unfit_n) = (0usize, 0usize);
    for &k in &ks {
        let s = &sessions[k];
        let st = &starts[&k];
        let fit = |name: &str, sp: &Option<Space>| match sp {
            Some(x) => format!(
                " {name} nodes {} steps {} settled {} loss {:.6}",
                x.x.len(),
                x.steps,
                u8::from(x.settled),
                x.loss
            ),
            None => format!(" {name} none"),
        };
        let _ = writeln!(
            out,
            "fit session {} graph_nodes {}{}{}{} unfit {}",
            s.name,
            st.nodes,
            fit("TH", &st.th),
            fit("TE", &st.te),
            fit("THT", &st.tht),
            u8::from(unfit(st))
        );
        let ls: Vec<&(usize, usize, Lookup<'_>)> = all.iter().filter(|l| l.0 == k).collect();
        let pn: usize = ls.iter().map(|l| l.2.pos.len()).sum();
        let mut hits = [0usize; 12];
        for (_, i, l) in &ls {
            let kn = known(&evs, &sessions, &code, k, *i);
            let th = by_address(st.th.as_ref(), &kn, l);
            let thr = by_address(st.thr.as_ref(), &kn, l);
            let tht = by_address(st.tht.as_ref(), &kn, l);
            let pop = rank(Arm::Pop, l, &evs, &sessions, &code, k, *i);
            let orders = [
                th.clone(),
                by_address(st.te.as_ref(), &kn, l),
                thr.clone(),
                tht.clone(),
                by_path(&kn, l),
                rank(Arm::Walk, l, &evs, &sessions, &code, k, *i),
                rank(Arm::Mru, l, &evs, &sessions, &code, k, *i),
                rank(Arm::Bm25, l, &evs, &sessions, &code, k, *i),
                pop.clone(),
                fuse(&th, &pop, l),
                fuse(&thr, &pop, l),
                fuse(&tht, &pop, l),
            ];
            for (h, o) in hits.iter_mut().zip(&orders) {
                *h += keep(o, l, budget).intersection(&l.pos).count();
            }
        }
        let mut line = format!("session {} {} lookups {}", s.name, s.split.name(), ls.len());
        for (name, h) in ARMS.iter().zip(hits) {
            let r = h as f64 * 10_000.0 / pn as f64;
            let _ = write!(line, " {name}={h}/{pn} ({r:.0}bp)");
            if s.split == Split::Held {
                held.entry(name).or_default().push(r);
            }
        }
        let _ = writeln!(out, "{line}");
        if s.split == Split::Held {
            scored_held += 1;
            unfit_n += usize::from(unfit(st));
        }
    }
    if scored_held == 0 {
        return Err(bad("no held session has a scored lookup".into()));
    }
    let mut v: BTreeMap<(&str, &str), &str> = BTreeMap::new();
    let claimed = READINGS.iter().flat_map(|r| r.2.iter().copied());
    for (a, b) in claimed.chain(SHOWN) {
        let gaps: Vec<f64> = held[a].iter().zip(&held[b]).map(|(x, y)| x - y).collect();
        let (mean, lo, hi) = boot_mean(&gaps, RESAMPLES, BOOT_SEED);
        let word = verdict(&gaps, lo, hi);
        v.insert((a, b), word);
        let (med, mlo, mhi) = boot_median(&gaps, RESAMPLES, BOOT_SEED);
        let (up, down) = (
            gaps.iter().filter(|g| **g > 0.0).count(),
            gaps.iter().filter(|g| **g < 0.0).count(),
        );
        let _ = writeln!(
            out,
            "gap {a}-{b} held n={} mean {mean:.1}bp ci95 [{lo:.1}, {hi:.1}] {word} above {up} below {down} median {med:.1}bp [{mlo:.1}, {mhi:.1}]",
            gaps.len()
        );
    }
    let too_many = over_tenth(unfit_n, scored_held);
    let _ = writeln!(
        out,
        "unfit_sessions {unfit_n} of {scored_held}{}",
        if too_many {
            " (over one tenth: geometric readings UNDETERMINED)"
        } else {
            ""
        }
    );
    for r in &READINGS {
        let _ = writeln!(out, "{}", read_line(r, &v, too_many));
    }
    print!("{out}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path(n: usize) -> (Vec<String>, BTreeSet<(usize, usize)>) {
        (
            (0..n).map(|i| format!("file f{i}")).collect(),
            (1..n).map(|i| (i - 1, i)).collect(),
        )
    }

    #[test]
    fn a_fit_replays_and_orders_a_path_by_distance() {
        let (names, edges) = path(12);
        let s = embed(&names, &edges, A_HYP).expect("12 nodes are over the floor");
        let t = embed(&names, &edges, A_HYP).expect("same");
        assert_eq!(s.x, t.x, "a fit is a function of the graph");
        assert_eq!(s.x.len(), 12);
        let d = |a: usize, b: usize| distance(&s.x[&names[a]], &s.x[&names[b]], s.a, s.sigma);
        assert!(d(0, 1) < d(0, 5) && d(0, 5) < d(0, 11));
        assert!(embed(&names[..FLOOR - 1], &path(FLOOR - 1).1, 0).is_none());
    }

    #[test]
    fn random_directions_keep_each_factors_norm_and_move_the_points() {
        let (names, edges) = path(12);
        let s = embed(&names, &edges, A_HYP).expect("fit");
        let r = random_directions(&s, 7);
        let norm = |v: &[f64]| v.iter().map(|c| c * c).sum::<f64>().sqrt();
        for (name, row) in &s.x {
            let q = &r.x[name];
            assert!((norm(&row[..A_HYP]) - norm(&q[..A_HYP])).abs() < 1e-9);
            assert!((norm(&row[A_HYP..]) - norm(&q[A_HYP..])).abs() < 1e-9);
        }
        assert_ne!(s.x, r.x);
        assert_eq!(r.x, random_directions(&s, 7).x);
    }

    #[test]
    fn bfs_reads_distances_and_leaves_the_unreachable_unreached() {
        let adj = adjacency(5, &[(0, 1), (1, 2), (3, 4)].into_iter().collect());
        assert_eq!(bfs(&adj, [0].into_iter()), [0, 1, 2, u32::MAX, u32::MAX]);
        assert_eq!(bfs(&adj, [0, 4].into_iter()), [0, 1, 2, 1, 0]);
    }

    #[test]
    fn fusion_sums_reciprocal_ranks_and_breaks_ties_as_every_arm_does() {
        use crate::mem2x::Cand;
        let cand = |at| Cand {
            at,
            cost: 1,
            text: "",
        };
        let l = Lookup {
            cands: [
                ("a", cand((0, 1))),
                ("b", cand((0, 2))),
                ("c", cand((0, 3))),
            ]
            .into_iter()
            .collect(),
            pos: BTreeSet::new(),
            total: 3,
        };
        // a: ranks 1 and 3; b: 2 and 2; c: 3 and 1. a and c tie, c is the later read.
        assert_eq!(
            fuse(&["a", "b", "c"], &["c", "b", "a"], &l),
            ["c", "a", "b"]
        );
        assert_eq!(
            fuse(&["a", "b", "c"], &["a", "c", "b"], &l),
            ["a", "c", "b"]
        );
    }

    #[test]
    fn a_joint_reading_needs_every_gap_above_0_and_one_at_or_below_is_no() {
        assert_eq!(joint(&["ABOVE_0", "ABOVE_0"], "Y", "N"), "Y");
        assert_eq!(joint(&["ABOVE_0", "CONTAINS_0"], "Y", "N"), "UNDETERMINED");
        assert_eq!(joint(&["ABOVE_0", "AT_OR_BELOW_0"], "Y", "N"), "N");
        assert_eq!(joint(&["CONTAINS_0", "AT_OR_BELOW_0"], "Y", "N"), "N");
    }

    fn row(h: f64, e: f64) -> Vec<f64> {
        let mut r = vec![0.0; TOTAL_DIM];
        r[0] = h;
        r[A_HYP] = e;
        r
    }

    #[test]
    fn nearest_by_address_first_then_the_unaddressed_and_no_query_is_mru() {
        use crate::mem2x::Cand;
        let cand = |at| Cand {
            at,
            cost: 1,
            text: "",
        };
        let l = Lookup {
            cands: [
                ("far", cand((0, 3))),
                ("near", cand((0, 1))),
                ("none", cand((0, 2))),
            ]
            .into_iter()
            .collect(),
            pos: BTreeSet::new(),
            total: 3,
        };
        let space = Space {
            a: A_HYP,
            sigma: 0.0,
            x: [
                ("file q".to_string(), row(0.0, 0.0)),
                ("file near".to_string(), row(0.1, 0.1)),
                ("file far".to_string(), row(2.0, 3.0)),
            ]
            .into_iter()
            .collect(),
            steps: 0,
            settled: true,
            loss: 0.0,
        };
        // Node 0 is addressed; node 1 is not and stands for its neighbour 0.
        let names: Vec<String> = ["file q", "symbol u"].map(String::from).to_vec();
        let adj = vec![vec![1], vec![0]];
        for touched in [[0usize], [1]] {
            let kn = Known {
                names: names.clone(),
                adj: adj.clone(),
                touched: touched.into_iter().collect(),
            };
            assert_eq!(by_address(Some(&space), &kn, &l), ["near", "far", "none"]);
        }
        let empty = Known {
            names,
            adj,
            touched: BTreeSet::new(),
        };
        assert_eq!(
            by_address(Some(&space), &empty, &l),
            ["far", "none", "near"]
        );
        assert_eq!(by_address(None, &empty, &l), ["far", "none", "near"]);
    }

    use crate::mem2x::Cand;
    use crate::reads::{CallNode, ReadEv, Req};

    fn cand(at: (usize, usize)) -> Cand<'static> {
        Cand {
            at,
            cost: 1,
            text: "",
        }
    }

    fn look(c: &[(&'static str, usize)]) -> Lookup<'static> {
        Lookup {
            cands: c.iter().map(|(f, at)| (*f, cand((0, *at)))).collect(),
            pos: BTreeSet::new(),
            total: c.len() as u64,
        }
    }

    fn space(rows: &[(&str, f64)]) -> Space {
        Space {
            a: A_HYP,
            sigma: 0.0,
            x: rows
                .iter()
                .map(|(n, e)| ((*n).to_string(), row(0.0, *e)))
                .collect(),
            steps: 0,
            settled: true,
            loss: 0.0,
        }
    }

    #[test]
    fn the_constants_are_the_blocks() {
        assert_eq!((A_HYP, TOTAL_DIM, BUDGET_IDS, FLOOR), (4, 8, 8192, 8));
        assert_eq!((RRF_K, UNSETTLED_TENTHS, MIN_UNTIED), (60.0, 1, 6));
        assert_eq!(MAX_LEFT_OUT_QUARTERS, 1);
        assert_eq!((RESAMPLES, BOOT_SEED), (10_000, 20_261_221));
        let d = [7u8; 32];
        assert_ne!(
            tagged_seed(&d, b"random-direction"),
            tagged_seed(&d, b"typed-rewire-lookup")
        );
        // The generator script pins the same four draws.
        let mut m = Mix(20_261_221);
        assert_eq!([(); 4].map(|()| m.below(176)), [157, 4, 94, 136]);
    }

    #[test]
    fn over_one_tenth_unfit_is_strictly_over() {
        assert!(!over_tenth(0, 10) && !over_tenth(1, 10) && over_tenth(2, 10));
        assert!(!over_tenth(9, 96) && over_tenth(10, 96));
    }

    #[test]
    fn a_thin_or_missing_rewired_control_or_a_loose_fit_is_unfit() {
        let sp = |n: usize, settled: bool| {
            let rows: Vec<(String, f64)> = (0..n).map(|i| (format!("file f{i}"), 0.0)).collect();
            let rows: Vec<(&str, f64)> = rows.iter().map(|(a, b)| (a.as_str(), *b)).collect();
            let mut s = space(&rows);
            s.settled = settled;
            Some(s)
        };
        let st = |th, te, tht| Start {
            nodes: 20,
            th,
            te,
            thr: None,
            tht,
        };
        assert!(!unfit(&st(sp(20, true), sp(20, true), sp(18, true))));
        assert!(unfit(&st(sp(20, true), sp(20, true), sp(17, true))));
        assert!(unfit(&st(sp(20, true), sp(20, true), None)));
        // As many nodes, but other ones: the control addresses none of TH's.
        let mut other = sp(20, true).expect("a space");
        other.x = other
            .x
            .into_iter()
            .map(|(n, r)| (format!("{n}x"), r))
            .collect();
        assert!(unfit(&st(sp(20, true), sp(20, true), Some(other))));
        assert!(unfit(&st(sp(20, false), sp(20, true), sp(20, true))));
        assert!(unfit(&st(sp(20, true), sp(20, false), sp(20, true))));
        assert!(unfit(&st(sp(20, true), sp(20, true), sp(20, false))));
        assert!(!unfit(&st(None, None, None)));
    }

    #[test]
    fn an_interval_above_0_on_under_six_untied_sessions_only_contains_0() {
        let gaps = |up: usize| {
            let mut g = vec![0.0; 96];
            for x in g.iter_mut().take(up) {
                *x = 10_000.0;
            }
            g
        };
        // Four sessions of one sign among 96 ties: the mean's interval leaves 0.
        let (_, lo, hi) = boot_mean(&gaps(4), RESAMPLES, BOOT_SEED);
        assert_eq!(gap_verdict(lo, hi), "ABOVE_0");
        assert_eq!(verdict(&gaps(4), lo, hi), "CONTAINS_0");
        assert_eq!(verdict(&gaps(5), 1.0, 2.0), "CONTAINS_0");
        assert_eq!(verdict(&gaps(6), 1.0, 2.0), "ABOVE_0");
        // The floor is on the claim's side only.
        assert_eq!(verdict(&gaps(0), 0.0, 0.0), "AT_OR_BELOW_0");
        assert_eq!(verdict(&gaps(1), -2.0, -1.0), "AT_OR_BELOW_0");
        assert_eq!(verdict(&gaps(9), -1.0, 1.0), "CONTAINS_0");
    }

    #[test]
    fn each_reading_joins_exactly_its_gaps_and_names_what_decided_a_no() {
        let all: Vec<(&str, &str)> = READINGS.iter().flat_map(|r| r.2.iter().copied()).collect();
        assert_eq!(all.len(), 12);
        assert!(SHOWN.iter().all(|p| !all.contains(p)));
        let geo: Vec<bool> = READINGS.iter().map(|r| r.1).collect();
        assert_eq!(geo, [true, true, false, true]);
        let up: BTreeMap<(&str, &str), &str> = all.iter().map(|p| (*p, "ABOVE_0")).collect();
        let lines = |v: &BTreeMap<(&str, &str), &str>, many: bool| -> Vec<String> {
            READINGS.iter().map(|r| read_line(r, v, many)).collect()
        };
        assert_eq!(
            lines(&up, false),
            [
                "reading address_lookup HELPS",
                "reading hyperbolic_over_flat HOLDS",
                "reading walk_over_baselines HOLDS",
                "reading address_adds_to_popularity HOLDS"
            ]
        );
        // The unfit rule gates the three geometric readings and not the walk's.
        let gated = lines(&up, true);
        assert!(gated[0].ends_with("UNDETERMINED (unfit sessions)"));
        assert!(gated[1].ends_with("UNDETERMINED (unfit sessions)"));
        assert_eq!(gated[2], "reading walk_over_baselines HOLDS");
        assert!(gated[3].ends_with("UNDETERMINED (unfit sessions)"));
        // Each gap moves its own reading and no other.
        for (n, r) in READINGS.iter().enumerate() {
            for p in r.2 {
                let mut v = up.clone();
                v.insert(*p, "AT_OR_BELOW_0");
                let got = lines(&v, false);
                for (m, line) in got.iter().enumerate() {
                    if m == n {
                        assert_eq!(*line, format!("reading {} {} by {}-{}", r.0, r.4, p.0, p.1));
                    } else {
                        assert_eq!(*line, lines(&up, false)[m]);
                    }
                }
                v.insert(*p, "CONTAINS_0");
                assert_eq!(lines(&v, false)[n], format!("reading {} UNDETERMINED", r.0));
            }
        }
    }

    #[test]
    fn a_joint_of_one_gap_is_that_gap_and_of_none_is_yes() {
        assert_eq!(joint(&["ABOVE_0"], "Y", "N"), "Y");
        assert_eq!(joint(&["AT_OR_BELOW_0"], "Y", "N"), "N");
        assert_eq!(joint(&["CONTAINS_0"], "Y", "N"), "UNDETERMINED");
        assert_eq!(joint(&[], "Y", "N"), "Y");
    }

    #[test]
    fn the_path_arm_orders_by_hops_from_any_touched_node_and_the_unreachable_last() {
        // q0 - a - b, q1 - c, d alone. Later read: d, then c, b, a.
        let names: Vec<String> = ["file q0", "file a", "file b", "file q1", "file c", "file d"]
            .map(String::from)
            .to_vec();
        let edges = [(0, 1), (1, 2), (3, 4)].into_iter().collect();
        let l = look(&[("a", 1), ("b", 2), ("c", 3), ("d", 4)]);
        let kn = |t: &[usize]| Known {
            names: names.clone(),
            adj: adjacency(6, &edges),
            touched: t.iter().copied().collect(),
        };
        assert_eq!(by_path(&kn(&[0]), &l), ["a", "b", "d", "c"]);
        // Two sources: a and c are both one hop away; the tie goes to the later read.
        assert_eq!(by_path(&kn(&[0, 3]), &l), ["c", "a", "b", "d"]);
        assert_eq!(by_path(&kn(&[]), &l), ["d", "c", "b", "a"]);
    }

    #[test]
    fn fusion_uses_the_constant_60_and_fuses_with_an_mru_order() {
        // x is 1st and 10th, y is 3rd and 4th: with the constant 60 y wins
        // (1/63 + 1/64 > 1/61 + 1/70); with a constant near 0 x would.
        let names = ["x", "y", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8"];
        let c: Vec<(&'static str, usize)> =
            names.iter().enumerate().map(|(i, n)| (*n, i)).collect();
        let l = look(&c);
        let o1 = ["x", "p1", "y", "p2", "p3", "p4", "p5", "p6", "p7", "p8"];
        let o2 = ["p1", "p2", "p3", "y", "p4", "p5", "p6", "p7", "p8", "x"];
        let f = fuse(&o1, &o2, &l);
        let at = |n: &str| f.iter().position(|v| *v == n).expect("present");
        assert!(at("y") < at("x"));
        // Fusing an order with itself keeps it.
        assert_eq!(fuse(&o1, &o1, &l), o1);
    }

    #[test]
    fn an_unaddressed_touched_node_stands_for_its_addressed_neighbours_only() {
        let sp = space(&[
            ("file q", 0.0),
            ("file n", 5.0),
            ("file near", 5.1),
            ("file far", 0.2),
        ]);
        // 0 = file q (addressed), 1 = symbol u (not), 2 = file n (addressed, u's neighbour),
        // 3 = symbol lone (not addressed, no addressed neighbour).
        let names: Vec<String> = ["file q", "symbol u", "file n", "symbol lone"]
            .map(String::from)
            .to_vec();
        let adj = vec![vec![2], vec![2], vec![0, 1], vec![]];
        let l = look(&[("near", 1), ("far", 2), ("n", 3), ("none", 4), ("zero", 5)]);
        let kn = |t: &[usize]| Known {
            names: names.clone(),
            adj: adj.clone(),
            touched: t.iter().copied().collect(),
        };
        // Touching u: the query is n, so the candidate n is first, then near;
        // the two unaddressed candidates keep MRU order at the end.
        assert_eq!(
            by_address(Some(&sp), &kn(&[1]), &l),
            ["n", "near", "far", "zero", "none"]
        );
        // Touching q, itself addressed: its neighbour n is not added to the query.
        assert_eq!(
            by_address(Some(&sp), &kn(&[0]), &l),
            ["far", "n", "near", "zero", "none"]
        );
        // Touching only a node with no address and no addressed neighbour: MRU.
        assert_eq!(
            by_address(Some(&sp), &kn(&[3]), &l),
            ["zero", "none", "n", "far", "near"]
        );
    }

    fn sess(name: &str, reqs: &[&[&str]]) -> Session {
        let mut files: Vec<String> = Vec::new();
        let mut out = Vec::new();
        for r in reqs {
            let mut reads = Vec::new();
            for f in *r {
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
                    text: String::new(),
                });
            }
            out.push(Req {
                calls: vec![],
                reads,
                calls_known: 0,
                text: String::new(),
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

    #[test]
    fn a_sessions_spaces_and_known_graph_hold_nothing_from_its_future() {
        let s0 = sess("s0", &[&["a", "b", "c", "d", "e"]]);
        let s1 = sess("s1", &[&["e", "f", "g", "h", "i"]]);
        let code = BTreeSet::new();
        let fit = |last: Session| {
            let ss = vec![s0.clone(), s1.clone(), last];
            let evs = events(&ss);
            let st = start(&evs, &ss, &code, 2);
            let kn = known(&evs, &ss, &code, 2, 0);
            (
                st.nodes,
                st.th.map(|s| s.x),
                st.tht.map(|s| s.x),
                kn.names,
                kn.touched,
            )
        };
        let x = fit(sess("s2", &[&["a"], &["z1", "z2"]]));
        let y = fit(sess("s2", &[&["a"], &["b", "f", "y9"]]));
        assert!(
            x.1.is_some(),
            "two sessions and nine files are over the floor"
        );
        assert_eq!(x, y, "what follows request 0 of session 2 changes nothing");
        assert!(!x.3.iter().any(|n| n.contains("z1")));
        // The spaces are the earlier sessions' alone: session 2's own request 0 is not in them.
        let z = fit(sess("s2", &[&["q7"], &[]]));
        assert_eq!((x.0, &x.1, &x.2), (z.0, &z.1, &z.2));
        assert!(z.3.iter().any(|n| n == "file q7"));
    }
}
