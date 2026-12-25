//! PR-MEM-2D: PR-MEM-2C's lookup on a corpus of real work sessions, with a
//! dimension sweep and a search that touches a bounded number of nodes.
//!
//! Provenance: written in this repository (packet DAG-4, after R-050 and the
//! owner's question of 2026-12-21: does the hyperbolic address let an agent
//! find what it needs without traversing the whole graph). The arms of
//! PR-MEM-2C are kept as they were (`crate::mem2c`). Added here:
//!
//! - the sweep: the same fit in 2, 4 and 8 dimensions, all hyperbolic (`H2`,
//!   `H4`, `H8`) and all flat (`E2`, `E4`; `TE` is the flat fit in 8);
//! - the bounded search: best-first search over the joined graph's own edges
//!   from what the session has touched, always expanding the evaluated node
//!   whose address is nearest the query, until `B` nodes have been evaluated
//!   (greedy routing by coordinates, Kleinberg 2007; Boguna, Papadopoulos and
//!   Krioukov 2010; the search of a navigable graph, Malkov and Yashunin
//!   2018). `GH` is guided by the address space of arm TH, `GE` by the flat
//!   one, `GR` by TH's radii with random directions (the control); `SB` is
//!   the unguided search of the same budget, breadth first, and `SBA` ranks
//!   the nodes `SB` read by TH's address instead of by hops;
//! - what each lookup costs in nodes and edges read, by arm.

use crate::corpus::{bad, Split};
use crate::mem2::{load_split, BOOT_SEED, RESAMPLES};
use crate::mem2c::{
    bfs, by_address, by_path, embed_dim, known, over_tenth, query_rows, start, unfit, verdict,
    Known, Space, Start, BUDGET_IDS, MAX_LEFT_OUT_QUARTERS, MIN_UNTIED,
};
use crate::mem2x::{events, graph, keep, rank, scored, sort_by_score, Arm, Ev, Lookup};
use crate::opt;
use crate::reads::Session;
use crate::stats::boot_mean;
use om_bench::signature::distance;
use om_ir::OmError;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

/// Nodes a bounded search may evaluate. The claims are read at `CLAIM_B`.
pub const BOUNDS: [usize; 3] = [16, 64, 256];
pub const CLAIM_B: usize = 64;
/// The sweep's spaces: name, dimensions, hyperbolic dimensions.
pub const SWEEP: [(&str, usize, usize); 5] = [
    ("H2", 2, 2),
    ("E2", 2, 0),
    ("H4", 4, 4),
    ("E4", 4, 0),
    ("H8", 8, 8),
];

/// The arms in the order of every session line.
pub fn arms() -> Vec<String> {
    let mut a: Vec<String> = ["TH", "TE", "THR", "THT", "SP", "W", "MRU", "BM25", "POP"]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    a.extend(SWEEP.iter().map(|s| s.0.to_string()));
    for g in ["GH", "GE", "GR", "SB", "SBA"] {
        a.extend(BOUNDS.iter().map(|b| format!("{g}{b}")));
    }
    a
}

/// Clock names of the bounded arms, by arm then bound.
const G_CLOCK: [[&str; 3]; 5] = [
    ["GH16", "GH64", "GH256"],
    ["GE16", "GE64", "GE256"],
    ["GR16", "GR64", "GR256"],
    ["SB16", "SB64", "SB256"],
    ["SBA16", "SBA64", "SBA256"],
];
const G_ENDS: [&str; 3] = ["GH_edge_ends", "GE_edge_ends", "GR_edge_ends"];

/// What a reading is gated by: nothing, PR-MEM-2C's unfit rule, or that rule
/// and the sweep's own fits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Gate {
    None,
    Base,
    Sweep,
}

/// A reading: name, gate, the gaps it joins, its two words.
pub type Reading = (
    &'static str,
    Gate,
    &'static [(&'static str, &'static str)],
    &'static str,
    &'static str,
);
pub const READINGS: [Reading; 7] = [
    (
        "address_lookup",
        Gate::Base,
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
        Gate::Base,
        &[("TH", "TE")],
        "HOLDS",
        "FAILS",
    ),
    (
        "walk_over_baselines",
        Gate::None,
        &[("W", "MRU"), ("W", "BM25"), ("W", "POP")],
        "HOLDS",
        "NEGATIVE",
    ),
    (
        "low_dimension",
        Gate::Sweep,
        &[("H2", "E2"), ("H4", "E4")],
        "HOLDS",
        "FAILS",
    ),
    (
        "guided_search",
        Gate::Base,
        &[("GH64", "SB64"), ("GH64", "GR64")],
        "HOLDS",
        "NEGATIVE",
    ),
    (
        "search_direction",
        Gate::Base,
        &[("GH64", "SBA64")],
        "HOLDS",
        "FAILS",
    ),
    (
        "hyperbolic_guides",
        Gate::Base,
        &[("GH64", "GE64")],
        "HOLDS",
        "FAILS",
    ),
];
/// Readings that rank every candidate: with a budget that holds them all the
/// arms tie by construction, so these are shut when the budget does not bind.
pub const RANKED: [&str; 4] = [
    "address_lookup",
    "hyperbolic_over_flat",
    "walk_over_baselines",
    "low_dimension",
];
/// Readings of the bounded searches: when the guided search mostly read the
/// very nodes the unguided one read, their arms differ by nothing a search
/// chose, so these are shut.
pub const BOUNDED: [&str; 3] = ["guided_search", "search_direction", "hyperbolic_guides"];
/// The budget when shell reads are on (corpus c3): a quarter of its relay
/// window of 131,072 ids, as 8,192 was of corpus c2's 32,768.
pub const BUDGET_WORK: u64 = 32_768;
/// Gaps printed and claimed by nothing.
pub const SHOWN: [(&str, &str); 15] = [
    ("SBA64", "SB64"),
    ("TH", "W"),
    ("TH", "SP"),
    ("H8", "TE"),
    ("H4", "TE"),
    ("H2", "TE"),
    ("H2", "E4"),
    ("GH16", "SB16"),
    ("GH256", "SB256"),
    ("GH16", "GE16"),
    ("GH256", "GE256"),
    ("GE64", "SB64"),
    ("GR64", "SB64"),
    ("GH64", "TH"),
    ("GH64", "W"),
];

/// PR-MEM-2C's verdict with the tie floor on both sides: a word either way
/// rests on at least `MIN_UNTIED` sessions off 0, so a gap that is 0 in
/// (nearly) every session only contains 0.
pub fn verdict2(gaps: &[f64], lo: f64, hi: f64) -> &'static str {
    let untied = gaps.iter().filter(|g| **g != 0.0).count();
    match verdict(gaps, lo, hi) {
        "AT_OR_BELOW_0" if untied < MIN_UNTIED => "CONTAINS_0",
        v => v,
    }
}

/// One reading's line. No reading is taken where more than half of the held
/// positives cost more than the budget. A [`RANKED`] reading is UNDETERMINED
/// where the budget does not bind (`slack`), a [`BOUNDED`] one where the
/// search had no choice (`forced`), and a gated one when its gate is shut;
/// otherwise every gap above 0 gives the first word, any gap at or below 0
/// the second (and names that gap), else UNDETERMINED.
pub fn read_line(
    r: &Reading,
    v: &BTreeMap<(&str, &str), &str>,
    base: bool,
    sweep: bool,
    slack: bool,
    forced: bool,
    oversize: bool,
) -> String {
    if oversize {
        return format!("{} UNDETERMINED (the positives do not fit)", r.0);
    }
    if slack && RANKED.contains(&r.0) {
        return format!("{} UNDETERMINED (the budget does not bind)", r.0);
    }
    if forced && BOUNDED.contains(&r.0) {
        return format!("{} UNDETERMINED (the search had no choice)", r.0);
    }
    let shut = match r.1 {
        Gate::None => false,
        Gate::Base => base,
        Gate::Sweep => base || sweep,
    };
    if shut {
        return format!("{} UNDETERMINED (too many unfit sessions)", r.0);
    }
    if let Some((a, b)) = r.2.iter().find(|g| v[*g] == "AT_OR_BELOW_0") {
        return format!("{} {} by {a}-{b}", r.0, r.4);
    }
    if r.2.iter().all(|g| v[g] == "ABOVE_0") {
        format!("{} {}", r.0, r.3)
    } else {
        format!("{} UNDETERMINED", r.0)
    }
}

/// The least distance from a node's address to the query rows; infinite for
/// an unaddressed node.
fn to_query(s: &Space, q: &[&Vec<f64>], name: &str) -> f64 {
    match s.x.get(name) {
        Some(row) => q
            .iter()
            .map(|r| distance(row, r, s.a, s.sigma))
            .fold(f64::INFINITY, f64::min),
        None => f64::INFINITY,
    }
}

/// The candidates a search evaluated, best first: by `found`'s value, least
/// first. A candidate the search did not evaluate is not in the order, so it
/// is never kept: a bounded arm is scored on what it read.
fn order_found<'a>(found: &BTreeMap<usize, f64>, kn: &Known, l: &Lookup<'a>) -> Vec<&'a str> {
    let at: BTreeMap<&str, usize> = kn
        .names
        .iter()
        .enumerate()
        .map(|(n, name)| (name.as_str(), n))
        .collect();
    let score: BTreeMap<&str, f64> = l
        .cands
        .keys()
        .filter_map(|f| {
            let d = found.get(at.get(format!("file {f}").as_str())?)?;
            Some((*f, if d.is_finite() { -d } else { f64::NEG_INFINITY }))
        })
        .collect();
    let mut c: Vec<&str> = score.keys().copied().collect();
    sort_by_score(&mut c, &score, l);
    c
}

/// What a bounded search read: each evaluated node with its value (address
/// distance to the query, or hops), and the edge ends of the nodes expanded.
pub(crate) struct Found {
    pub nodes: BTreeMap<usize, f64>,
    pub edge_ends: usize,
}

/// Best-first search over the graph's edges guided by address. The touched
/// nodes are expanded first, in node order (the order the graph first saw
/// them); expanding a node evaluates its neighbours not yet seen, in node
/// order (one evaluation reads one node's address and compares it with the
/// query). After that the evaluated node nearest the query is expanded, ties
/// to the lower node, until `bound` nodes are evaluated or none is left. An
/// evaluated node without an address is at infinite distance: expanded last.
/// With no space or no addressed query point there is nothing to guide by
/// and the search is [`ball`].
pub(crate) fn guided(space: Option<&Space>, kn: &Known, bound: usize) -> Found {
    let q = space.map(|s| query_rows(s, kn)).unwrap_or_default();
    let (Some(s), false) = (space, q.is_empty()) else {
        return ball(kn, bound);
    };
    let mut f = Found {
        nodes: BTreeMap::new(),
        edge_ends: 0,
    };
    // Non-negative distances order as their bits do; the node breaks ties.
    let mut open: BTreeSet<(u64, usize)> = BTreeSet::new();
    let mut next: VecDeque<usize> = kn.touched.iter().copied().collect();
    'search: loop {
        let u = match next.pop_front() {
            Some(u) => u,
            None => match open.pop_first() {
                Some((_, u)) => u,
                None => break,
            },
        };
        f.edge_ends += kn.adj[u].len();
        let mut out = kn.adj[u].clone();
        out.sort_unstable();
        out.dedup();
        for v in out {
            if kn.touched.contains(&v) || f.nodes.contains_key(&v) {
                continue;
            }
            if f.nodes.len() == bound {
                break 'search;
            }
            let d = to_query(s, &q, &kn.names[v]);
            f.nodes.insert(v, d);
            open.insert((d.to_bits(), v));
        }
    }
    f
}

/// The unguided search of the same budget: breadth first from the touched
/// nodes in the same order, `bound` nodes evaluated, valued by hops.
pub(crate) fn ball(kn: &Known, bound: usize) -> Found {
    let mut f = Found {
        nodes: BTreeMap::new(),
        edge_ends: 0,
    };
    let mut next: VecDeque<(usize, f64)> = kn.touched.iter().map(|&t| (t, 0.0)).collect();
    'search: while let Some((u, d)) = next.pop_front() {
        f.edge_ends += kn.adj[u].len();
        let mut out = kn.adj[u].clone();
        out.sort_unstable();
        out.dedup();
        for v in out {
            if kn.touched.contains(&v) || f.nodes.contains_key(&v) {
                continue;
            }
            if f.nodes.len() == bound {
                break 'search;
            }
            f.nodes.insert(v, d + 1.0);
            next.push_back((v, d + 1.0));
        }
    }
    f
}

/// The unguided search's nodes valued by address instead of hops: the same
/// nodes read as [`ball`], ranked as the guided search ranks. With nothing to
/// value by, the hops stay.
pub(crate) fn ball_by_address(space: Option<&Space>, kn: &Known, bound: usize) -> Found {
    let mut f = ball(kn, bound);
    let q = space.map(|s| query_rows(s, kn)).unwrap_or_default();
    if let (Some(s), false) = (space, q.is_empty()) {
        for (v, d) in &mut f.nodes {
            *d = to_query(s, &q, &kn.names[*v]);
        }
    }
    f
}

/// What the unbounded arms read at one lookup: nodes the walk's mass reaches
/// in its iterations and the edge ends it relaxes over them, and the nodes
/// and edge ends the exact path's breadth-first search reads.
pub(crate) fn full_costs(kn: &Known, iterations: usize) -> (usize, usize, usize, usize) {
    let d = bfs(&kn.adj, kn.touched.iter().copied());
    let (mut w_nodes, mut w_relax, mut sp_nodes, mut sp_relax) = (0, 0, 0, 0);
    for (u, &du) in d.iter().enumerate() {
        if du == u32::MAX {
            continue;
        }
        sp_nodes += 1;
        sp_relax += kn.adj[u].len();
        let du = du as usize;
        if du <= iterations {
            w_nodes += 1;
            // A node first holding mass after `du` steps pushes it in each later step.
            w_relax += kn.adj[u].len() * (iterations - du.min(iterations));
        }
    }
    (w_nodes, w_relax, sp_nodes, sp_relax)
}

/// What session `k` starts with: PR-MEM-2C's spaces and the sweep's.
struct Start2 {
    base: Start,
    sweep: Vec<Option<Space>>,
}

fn start2(
    evs: &[Ev<'_>],
    sessions: &[Session],
    code: &BTreeSet<(String, String)>,
    k: usize,
) -> Start2 {
    let base = start(evs, sessions, code, k);
    let (id, edges) = graph(evs.iter().filter(|e| e.sess < k), sessions, code);
    let mut names = vec![String::new(); id.len()];
    for (name, &n) in &id {
        names[n].clone_from(name);
    }
    let sweep = SWEEP
        .iter()
        .map(|(_, total, a)| embed_dim(&names, &edges, *total, *a))
        .collect();
    Start2 { base, sweep }
}

/// The sweep arms a reading joins. `H8` is printed only, so its fit gates nothing.
const SWEEP_READ: [&str; 4] = ["H2", "E2", "H4", "E4"];

/// A fit of a sweep arm that a reading joins, which exists and did not
/// settle, makes the session unfit for the sweep's reading.
fn sweep_unfit(st: &Start2) -> bool {
    SWEEP
        .iter()
        .zip(&st.sweep)
        .any(|(a, s)| SWEEP_READ.contains(&a.0) && s.as_ref().is_some_and(|s| !s.settled))
}

/// `om-reuse mem2d --sessions DIR --tokenizer DIR --code-repo REPO --code-commit HEX
/// --split FILE [--excluded FILE] [--shell-root ROOT --pin-tree DIR] [--budget-ids ruled]
/// [--ruled-out FILE] [--timing]`.
#[allow(clippy::too_many_lines)]
pub fn cmd_mem2d(args: &[String]) -> Result<(), OmError> {
    let excluded: BTreeSet<String> = match opt(args, "--excluded") {
        Some(f) => std::fs::read_to_string(f)
            .map_err(|e| OmError::Refused(format!("om-reuse: {f} ({e})")))?
            .lines()
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect(),
        None => BTreeSet::new(),
    };
    if opt(args, "--code-commit").is_none() {
        return Err(bad("--code-commit HEX: the corpus's pin".into()));
    }
    let timing = args.iter().any(|a| a == "--timing");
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
    let ks: Vec<usize> = (0..sessions.len())
        .filter(|k| all.iter().any(|l| l.0 == *k))
        .collect();
    for (k, s) in sessions.iter().enumerate() {
        if !ks.contains(&k) {
            let _ = writeln!(out, "session {} {} lookups 0", s.name, s.split.name());
        }
    }
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let mut starts: BTreeMap<usize, Start2> = BTreeMap::new();
    for chunk in ks.chunks(threads) {
        let done: Vec<(usize, Start2)> = std::thread::scope(|sc| {
            let hs: Vec<_> = chunk
                .iter()
                .map(|&k| {
                    let (evs, sessions, code) = (&evs, &sessions, &code);
                    sc.spawn(move || (k, start2(evs, sessions, code, k)))
                })
                .collect();
            hs.into_iter()
                .map(|h| h.join().map_err(|_| bad("a fit thread panicked".into())))
                .collect::<Result<_, _>>()
        })?;
        starts.extend(done);
    }
    let main_budget = match opt(args, "--budget-ids") {
        Some("ruled") => ruled,
        Some(b) => return Err(bad(format!("--budget-ids {b}: only `ruled` is a reading"))),
        None if opt(args, "--shell-root").is_some() => BUDGET_WORK,
        None => BUDGET_IDS,
    };
    // The fits do not depend on the budget: `--ruled-out FILE` writes the same
    // report at PR-MEM-2B's budget from this run's fits.
    let mut passes = vec![(main_budget, None)];
    if let Some(f) = opt(args, "--ruled-out") {
        passes.push((ruled, Some(f)));
    }
    let base_out = out;
    for (budget, sink) in passes {
        let mut out = base_out.clone();
        let _ = writeln!(
            out,
            "code_commit {} shell_root {} pin_tree {}",
            opt(args, "--code-commit").unwrap_or("-"),
            opt(args, "--shell-root").unwrap_or("-"),
            opt(args, "--pin-tree").unwrap_or("-")
        );
        let _ = writeln!(out, "budget_used {budget}");
        // A lookup whose candidates all fit in the budget cannot tell two rankings apart.
        let held_lookups: Vec<&Lookup<'_>> = all
            .iter()
            .filter(|l| sessions[l.0].split == Split::Held)
            .map(|l| &l.2)
            .collect();
        let fit_all = held_lookups
            .iter()
            .filter(|l| l.cands.values().map(|c| c.cost).sum::<u64>() <= budget)
            .count();
        let slack = fit_all * 2 > held_lookups.len();
        let _ = writeln!(
            out,
            "budget_holds_every_candidate {fit_all} of {} held lookups",
            held_lookups.len()
        );
        let (mut pos_all, mut pos_over) = (0usize, 0usize);
        for (_, _, l) in &all {
            pos_all += l.pos.len();
            pos_over += l.pos.iter().filter(|f| l.cands[*f].cost > budget).count();
        }
        let _ = writeln!(out, "positives {pos_all} cost_over_budget {pos_over}");
        // A positive no arm can keep scores 0 for every arm: where most are such, nothing is read.
        let held_pos: usize = held_lookups.iter().map(|l| l.pos.len()).sum();
        let held_over: usize = held_lookups
            .iter()
            .map(|l| l.pos.iter().filter(|f| l.cands[*f].cost > budget).count())
            .sum();
        let oversize = held_over * 2 > held_pos;
        let _ = writeln!(
            out,
            "held_positives {held_pos} cost_over_budget {held_over}"
        );
        // The files most often a positive, with their cost: what the lookups are asked for.
        let mut asked: BTreeMap<&str, (usize, u64)> = BTreeMap::new();
        for (_, _, l) in &all {
            for f in &l.pos {
                let e = asked.entry(f).or_insert((0, l.cands[f].cost));
                e.0 += 1;
            }
        }
        let mut top: Vec<(&str, (usize, u64))> = asked.into_iter().collect();
        top.sort_by(|x, y| y.1 .0.cmp(&x.1 .0).then(x.0.cmp(y.0)));
        for (f, (n, cost)) in top.iter().take(10) {
            let _ = writeln!(out, "positive_file {n} cost {cost} {f}");
        }
        let names = arms();
        let mut held: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        // Per held session: graph nodes at its start, and mean nodes read per lookup by arm.
        let mut grown: Vec<(usize, BTreeMap<&str, f64>)> = Vec::new();
        let (mut scored_held, mut unfit_n, mut sweep_n) = (0usize, 0usize, 0usize);
        let (mut same_held, mut lookups_held) = (0usize, 0usize);
        let mut clock: BTreeMap<&str, (u128, usize)> = BTreeMap::new();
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
            let mut line = format!(
                "fit session {} graph_nodes {}{}{}{}",
                s.name,
                st.base.nodes,
                fit("TH", &st.base.th),
                fit("TE", &st.base.te),
                fit("THT", &st.base.tht)
            );
            for ((name, _, _), sp) in SWEEP.iter().zip(&st.sweep) {
                line.push_str(&fit(name, sp));
            }
            let _ = writeln!(
                out,
                "{line} unfit {} sweep_unfit {}",
                u8::from(unfit(&st.base)),
                u8::from(sweep_unfit(st))
            );
            let ls: Vec<&(usize, usize, Lookup<'_>)> = all.iter().filter(|l| l.0 == k).collect();
            let pn: usize = ls.iter().map(|l| l.2.pos.len()).sum();
            let mut hits = vec![0usize; names.len()];
            let mut read: BTreeMap<&str, usize> = BTreeMap::new();
            let (mut known_nodes, mut known_ends, mut same) = (0usize, 0usize, 0usize);
            for (_, i, l) in &ls {
                let kn = known(&evs, &sessions, &code, k, *i);
                known_nodes += kn.names.len();
                known_ends += kn.adj.iter().map(Vec::len).sum::<usize>();
                let mut orders: Vec<Vec<&str>> = Vec::with_capacity(names.len());
                let mut run = |name: &'static str, f: &mut dyn FnMut()| {
                    let t = std::time::Instant::now();
                    f();
                    let e = clock.entry(name).or_default();
                    e.0 += t.elapsed().as_micros();
                    e.1 += 1;
                };
                let spaces = [&st.base.th, &st.base.te, &st.base.thr, &st.base.tht];
                for (name, sp) in ["TH", "TE", "THR", "THT"].into_iter().zip(spaces) {
                    run(name, &mut || orders.push(by_address(sp.as_ref(), &kn, l)));
                }
                run("SP", &mut || orders.push(by_path(&kn, l)));
                for (name, arm) in [
                    ("W", Arm::Walk),
                    ("MRU", Arm::Mru),
                    ("BM25", Arm::Bm25),
                    ("POP", Arm::Pop),
                ] {
                    run(name, &mut || {
                        orders.push(rank(arm, l, &evs, &sessions, &code, k, *i));
                    });
                }
                for ((name, _, _), sp) in SWEEP.iter().zip(&st.sweep) {
                    run(name, &mut || orders.push(by_address(sp.as_ref(), &kn, l)));
                }
                let guides = [
                    ("GH", &st.base.th),
                    ("GE", &st.base.te),
                    ("GR", &st.base.thr),
                ];
                let mut sets: BTreeMap<&str, BTreeSet<usize>> = BTreeMap::new();
                for (g, (name, sp)) in guides.into_iter().enumerate() {
                    for (b, bound) in BOUNDS.into_iter().enumerate() {
                        let mut got = None;
                        run(G_CLOCK[g][b], &mut || {
                            let f = guided(sp.as_ref(), &kn, bound);
                            orders.push(order_found(&f.nodes, &kn, l));
                            got = Some(f);
                        });
                        if let (Some(f), true) = (got, bound == CLAIM_B) {
                            *read.entry(name).or_default() += f.nodes.len();
                            *read.entry(G_ENDS[g]).or_default() += f.edge_ends;
                            sets.insert(name, f.nodes.into_keys().collect());
                        }
                    }
                }
                for (b, bound) in BOUNDS.into_iter().enumerate() {
                    let mut got = None;
                    run(G_CLOCK[3][b], &mut || {
                        let f = ball(&kn, bound);
                        orders.push(order_found(&f.nodes, &kn, l));
                        got = Some(f);
                    });
                    if let (Some(f), true) = (got, bound == CLAIM_B) {
                        *read.entry("SB").or_default() += f.nodes.len();
                        *read.entry("SB_edge_ends").or_default() += f.edge_ends;
                        sets.insert("SB", f.nodes.into_keys().collect());
                    }
                }
                for (b, bound) in BOUNDS.into_iter().enumerate() {
                    run(G_CLOCK[4][b], &mut || {
                        let f = ball_by_address(st.base.th.as_ref(), &kn, bound);
                        orders.push(order_found(&f.nodes, &kn, l));
                    });
                }
                // Lookups where the guided search read exactly the unguided one's nodes.
                same += usize::from(sets["GH"] == sets["SB"]);
                let addressed = st.base.th.as_ref().map_or(0, |sp| {
                    l.cands
                        .keys()
                        .filter(|f| sp.x.contains_key(&format!("file {f}")))
                        .count()
                });
                *read.entry("TH").or_default() += addressed;
                let (wn, wr, spn, spr) = full_costs(&kn, crate::mem2x::ITERATIONS);
                *read.entry("W").or_default() += wn;
                *read.entry("W_edge_ends").or_default() += wr;
                *read.entry("SP").or_default() += spn;
                *read.entry("SP_edge_ends").or_default() += spr;
                for (h, o) in hits.iter_mut().zip(&orders) {
                    *h += keep(o, l, budget).intersection(&l.pos).count();
                }
            }
            let mut line = format!("session {} {} lookups {}", s.name, s.split.name(), ls.len());
            for (name, h) in names.iter().zip(&hits) {
                let r = *h as f64 * 10_000.0 / pn as f64;
                let _ = write!(line, " {name}={h}/{pn} ({r:.0}bp)");
                if s.split == Split::Held {
                    held.entry(name.clone()).or_default().push(r);
                }
            }
            let _ = writeln!(out, "{line}");
            let n = ls.len() as f64;
            let mut line = format!(
                "cost session {} GH_same_as_SB {same} of {} known_nodes {:.1} known_edge_ends {:.1}",
                s.name,
                ls.len(),
                known_nodes as f64 / n,
                known_ends as f64 / n
            );
            let mut means = BTreeMap::new();
            for (name, total) in &read {
                let _ = write!(line, " {name} {:.1}", *total as f64 / n);
                means.insert(*name, *total as f64 / n);
            }
            let _ = writeln!(out, "{line}");
            if s.split == Split::Held {
                scored_held += 1;
                same_held += same;
                lookups_held += ls.len();
                unfit_n += usize::from(unfit(&st.base));
                sweep_n += usize::from(sweep_unfit(st));
                means.insert("known_nodes", known_nodes as f64 / n);
                grown.push((st.base.nodes, means));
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
            let word = verdict2(&gaps, lo, hi);
            v.insert((a, b), word);
            let (up, down) = (
                gaps.iter().filter(|g| **g > 0.0).count(),
                gaps.iter().filter(|g| **g < 0.0).count(),
            );
            let _ = writeln!(
                out,
                "gap {a}-{b} held n={} mean {mean:.1}bp ci95 [{lo:.1}, {hi:.1}] {word} above {up} below {down}",
                gaps.len()
            );
        }
        // Printed only: the held sessions in corpus order cut in thirds, so the graph grows down the table.
        let third = scored_held.div_ceil(3);
        for (t, part) in grown.chunks(third).enumerate() {
            let n = part.len() as f64;
            let from = t * third;
            let mean = |name: &str| {
                part.iter()
                    .map(|p| p.1.get(name).copied().unwrap_or(0.0))
                    .sum::<f64>()
                    / n
            };
            let recall = |name: &str| held[name][from..from + part.len()].iter().sum::<f64>() / n;
            let _ = writeln!(
                out,
                "growth third {} sessions {} start_nodes {:.0} known_nodes {:.0} recall_bp TH {:.0} W {:.0} GH64 {:.0} GE64 {:.0} SB64 {:.0} nodes_read TH {:.1} W {:.1} SP {:.1} GH64 {:.1} SB64 {:.1} edge_ends_read W {:.0} SP {:.0}",
                t + 1,
                part.len(),
                part.iter().map(|p| p.0 as f64).sum::<f64>() / n,
                mean("known_nodes"),
                recall("TH"),
                recall("W"),
                recall("GH64"),
                recall("GE64"),
                recall("SB64"),
                mean("TH"),
                mean("W"),
                mean("SP"),
                mean("GH"),
                mean("SB"),
                mean("W_edge_ends"),
                mean("SP_edge_ends"),
            );
        }
        let (base, sweep) = (
            over_tenth(unfit_n, scored_held),
            over_tenth(sweep_n, scored_held),
        );
        let _ = writeln!(
            out,
            "unfit_sessions {unfit_n} of {scored_held} sweep_unfit_sessions {sweep_n} of {scored_held}"
        );
        // A bounded search that read what the unguided one read had no choice to make.
        let forced = same_held * 2 > lookups_held;
        let _ = writeln!(
            out,
            "guided_search_read_the_unguided_nodes {same_held} of {lookups_held} held lookups"
        );
        for r in &READINGS {
            let _ = writeln!(
                out,
                "{}",
                read_line(r, &v, base, sweep, slack, forced, oversize)
            );
        }
        match sink {
            Some(f) => std::fs::write(f, &out)
                .map_err(|e| OmError::Refused(format!("om-reuse: {f} ({e})")))?,
            None => {
                print!("{out}");
                if timing {
                    // Machine-dependent, so on standard error and in no reading.
                    for (name, (micros, n)) in &clock {
                        eprintln!(
                            "timing {name} lookups {n} mean_micros {:.1}",
                            *micros as f64 / *n as f64
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem2c::adjacency;
    use crate::mem2x::Cand;

    fn lookup(files: &[&'static str]) -> Lookup<'static> {
        Lookup {
            cands: files
                .iter()
                .enumerate()
                .map(|(n, f)| {
                    (
                        *f,
                        Cand {
                            at: (0, n),
                            cost: 1,
                            text: "",
                        },
                    )
                })
                .collect(),
            pos: BTreeSet::new(),
            total: files.len() as u64,
        }
    }

    /// q - a - b - c and q - x - y - z: two chains from the query node.
    fn two_chains() -> Known {
        let names: Vec<String> = ["q", "a", "b", "c", "x", "y", "z"]
            .iter()
            .map(|n| format!("file {n}"))
            .collect();
        let edges: BTreeSet<(usize, usize)> = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6)]
            .into_iter()
            .collect();
        Known {
            adj: adjacency(names.len(), &edges),
            names,
            touched: [0].into_iter().collect(),
        }
    }

    fn flat(points: &[(&str, f64)]) -> Space {
        Space {
            a: 0,
            sigma: 0.0,
            x: points
                .iter()
                .map(|(n, x)| (format!("file {n}"), vec![*x, 0.0]))
                .collect(),
            steps: 0,
            settled: true,
            loss: 0.0,
        }
    }

    fn names(f: &Found, kn: &Known, l: &Lookup<'static>) -> Vec<&'static str> {
        order_found(&f.nodes, kn, l)
    }

    #[test]
    fn the_guided_search_follows_the_chain_whose_addresses_are_near_the_query() {
        let kn = two_chains();
        let l = lookup(&["a", "b", "c", "x", "y", "z"]);
        // The x chain sits by the query; the a chain is far.
        let s = flat(&[
            ("q", 0.0),
            ("x", 0.1),
            ("y", 0.2),
            ("z", 0.3),
            ("a", 5.0),
            ("b", 6.0),
            ("c", 7.0),
        ]);
        // Four evaluations: a and x (the query's neighbours), then y, then z.
        // It expanded q, x, y, z and then a, where the bound stopped it: 2 + 2 + 2 + 1 + 2 edge ends.
        let f = guided(Some(&s), &kn, 4);
        assert_eq!((f.nodes.len(), f.edge_ends), (4, 9));
        assert_eq!(names(&f, &kn, &l), ["x", "y", "z", "a"]);
        // The unguided search of the same budget reads both chains two deep,
        // and what it did not read is not in its order.
        let f = ball(&kn, 4);
        assert_eq!(f.nodes.len(), 4);
        let o = names(&f, &kn, &l);
        assert_eq!(o.len(), 4);
        let found: BTreeSet<&str> = o.iter().copied().collect();
        assert_eq!(found, ["a", "b", "x", "y"].into_iter().collect());
        // The same four nodes ranked by address: the x chain first.
        let f = ball_by_address(Some(&s), &kn, 4);
        assert_eq!(names(&f, &kn, &l), ["x", "y", "a", "b"]);
    }

    #[test]
    fn a_search_stops_at_its_bound_and_at_the_end_of_the_graph() {
        let kn = two_chains();
        let s = flat(&[("q", 0.0), ("a", 1.0), ("x", 2.0)]);
        assert_eq!(guided(Some(&s), &kn, 2).nodes.len(), 2);
        assert_eq!(guided(Some(&s), &kn, 100).nodes.len(), 6);
        assert_eq!(ball(&kn, 1).nodes.len(), 1);
        assert_eq!(ball(&kn, 100).nodes.len(), 6);
        // No space, or a space that addresses nothing the session touched:
        // nothing guides, and the search is the unguided one.
        let plain: Vec<(usize, f64)> = ball(&kn, 4).nodes.into_iter().collect();
        for sp in [None, Some(flat(&[("zz", 0.0)]))] {
            let got: Vec<(usize, f64)> = guided(sp.as_ref(), &kn, 4).nodes.into_iter().collect();
            assert_eq!(got, plain);
            let got: Vec<(usize, f64)> = ball_by_address(sp.as_ref(), &kn, 4)
                .nodes
                .into_iter()
                .collect();
            assert_eq!(got, plain);
        }
    }

    #[test]
    fn an_unaddressed_node_is_evaluated_and_expanded_last() {
        let kn = two_chains();
        let l = lookup(&["a", "b", "c", "x", "y", "z"]);
        // x has no address: the search reads it, then goes down the a chain first.
        let s = flat(&[("q", 0.0), ("a", 1.0), ("b", 2.0), ("c", 3.0), ("y", 0.1)]);
        let f = guided(Some(&s), &kn, 4);
        assert_eq!(f.nodes.len(), 4);
        // Evaluated but unaddressed, x is ranked after every addressed node; y was never read.
        assert_eq!(names(&f, &kn, &l), ["a", "b", "c", "x"]);
    }

    #[test]
    fn full_costs_count_what_the_walk_and_the_path_search_read() {
        let kn = two_chains();
        // Everything is within 3 hops: 7 nodes; edge ends are 12.
        let (wn, wr, spn, spr) = full_costs(&kn, 50);
        assert_eq!((wn, spn, spr), (7, 7, 12));
        // q (2 ends) pushes 50 times, a and x (2 ends each) 49, b and y 48, c and z (1 end) 47.
        assert_eq!(wr, 2 * 50 + 4 * 49 + 4 * 48 + 2 * 47);
        // With one iteration only the query has pushed.
        assert_eq!(full_costs(&kn, 1).0, 3);
        assert_eq!(full_costs(&kn, 1).1, 2);
    }

    #[test]
    fn a_word_either_way_needs_six_untied_sessions_and_positives_that_fit() {
        // Ties everywhere: the interval is [0, 0], which only contains 0.
        assert_eq!(verdict2(&[0.0; 40], 0.0, 0.0), "CONTAINS_0");
        let mut g = [0.0; 40];
        for x in g.iter_mut().take(5) {
            *x = -100.0;
        }
        assert_eq!(verdict2(&g, -30.0, -2.0), "CONTAINS_0");
        g[5] = -100.0;
        assert_eq!(verdict2(&g, -30.0, -2.0), "AT_OR_BELOW_0");
        let v: BTreeMap<(&str, &str), &str> = READINGS
            .iter()
            .flat_map(|r| r.2.iter().copied())
            .map(|g| (g, "ABOVE_0"))
            .collect();
        for r in &READINGS {
            let line = read_line(r, &v, false, false, false, false, true);
            assert!(
                line.ends_with("UNDETERMINED (the positives do not fit)"),
                "{line}"
            );
        }
    }

    #[test]
    fn a_reading_is_shut_by_its_own_gate_only() {
        let all = |w: &'static str| -> BTreeMap<(&str, &str), &str> {
            READINGS
                .iter()
                .flat_map(|r| r.2.iter().copied())
                .map(|g| (g, w))
                .collect()
        };
        let v = all("ABOVE_0");
        let low = READINGS.iter().find(|r| r.0 == "low_dimension").unwrap();
        let walk = READINGS
            .iter()
            .find(|r| r.0 == "walk_over_baselines")
            .unwrap();
        let addr = READINGS.iter().find(|r| r.0 == "address_lookup").unwrap();
        assert_eq!(
            read_line(low, &v, false, false, false, false, false),
            "low_dimension HOLDS"
        );
        assert!(read_line(low, &v, false, true, false, false, false).contains("UNDETERMINED"));
        assert_eq!(
            read_line(addr, &v, false, true, false, false, false),
            "address_lookup HELPS"
        );
        assert!(read_line(addr, &v, true, false, false, false, false).contains("UNDETERMINED"));
        assert_eq!(
            read_line(walk, &v, true, true, false, false, false),
            "walk_over_baselines HOLDS"
        );
        // A budget that holds every candidate shuts the readings that rank them all,
        // the walk's too, and leaves the bounded searches' open.
        let guided = READINGS.iter().find(|r| r.0 == "guided_search").unwrap();
        assert!(read_line(walk, &v, false, false, true, false, false).contains("does not bind"));
        assert!(read_line(addr, &v, false, false, true, false, false).contains("does not bind"));
        assert_eq!(
            read_line(guided, &v, false, false, true, false, false),
            "guided_search HOLDS"
        );
        // A search with no choice shuts the bounded readings and no other.
        assert!(read_line(guided, &v, false, false, false, true, false).contains("had no choice"));
        assert_eq!(
            read_line(addr, &v, false, false, false, true, false),
            "address_lookup HELPS"
        );
        for name in BOUNDED {
            assert!(READINGS.iter().any(|r| r.0 == name), "{name}");
        }
        let mut v = all("ABOVE_0");
        v.insert(("H4", "E4"), "AT_OR_BELOW_0");
        assert_eq!(
            read_line(low, &v, false, false, false, false, false),
            "low_dimension FAILS by H4-E4"
        );
        v.insert(("H4", "E4"), "CONTAINS_0");
        assert_eq!(
            read_line(low, &v, false, false, false, false, false),
            "low_dimension UNDETERMINED"
        );
    }

    #[test]
    fn every_gap_names_an_arm_and_the_claims_are_read_at_the_claim_bound() {
        let a = arms();
        assert_eq!(a.len(), 9 + SWEEP.len() + 5 * BOUNDS.len());
        for (x, y) in READINGS.iter().flat_map(|r| r.2.iter()).chain(SHOWN.iter()) {
            assert!(
                a.iter().any(|n| n == x) && a.iter().any(|n| n == y),
                "{x} {y}"
            );
        }
        assert!(BOUNDS.contains(&CLAIM_B));
        let b = CLAIM_B.to_string();
        for name in RANKED {
            assert!(READINGS.iter().any(|r| r.0 == name), "{name}");
        }
        for r in READINGS
            .iter()
            .filter(|r| r.0.contains("guide") || r.0.contains("search"))
        {
            for (x, y) in r.2 {
                assert!(x.ends_with(&b) && y.ends_with(&b));
            }
        }
    }
}
