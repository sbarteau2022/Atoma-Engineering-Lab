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
use crate::mem2::{load_all, BOOT_SEED, RESAMPLES};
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

fn digest(n: usize, edges: &BTreeSet<(usize, usize)>) -> [u8; 32] {
    let mut e = format!("om-edges 1\nnodes {n}\n");
    for (u, v) in edges {
        let _ = writeln!(e, "{u} {v}");
    }
    Sha256::digest(e.as_bytes()).into()
}

fn tagged_seed(d: &[u8; 32], tag: &[u8]) -> u64 {
    let mut h = Sha256::new();
    h.update(d);
    h.update(tag);
    let o: [u8; 32] = h.finalize().into();
    u64::from_le_bytes([o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]])
}

fn adjacency(n: usize, edges: &BTreeSet<(usize, usize)>) -> Vec<Vec<usize>> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(u, v) in edges {
        adj[u].push(v);
        adj[v].push(u);
    }
    adj
}

/// Distances from the sources, `u32::MAX` where unreachable.
fn bfs(adj: &[Vec<usize>], from: impl Iterator<Item = usize>) -> Vec<u32> {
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
    let (_, init) = draw_split_and_init(seed, p.len(), m, TOTAL_DIM);
    let held = vec![false; p.len()];
    let (x, sigma, loss, steps, settled) = fit_until(&p, &held, &init, TOTAL_DIM, a, STOP_CEILING);
    let x = members
        .iter()
        .enumerate()
        .map(|(l, &g)| {
            (
                names[g].clone(),
                x[l * TOTAL_DIM..(l + 1) * TOTAL_DIM].to_vec(),
            )
        })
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

fn start(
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
struct Known {
    names: Vec<String>,
    adj: Vec<Vec<usize>>,
    touched: BTreeSet<usize>,
}

fn known(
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

/// Nearest first by address: a candidate's score is minus its least distance
/// to the query rows. Unaddressed candidates come last; with no query row the
/// order is MRU's.
fn by_address<'a>(space: Option<&Space>, kn: &Known, l: &Lookup<'a>) -> Vec<&'a str> {
    let mut c: Vec<&str> = l.cands.keys().copied().collect();
    let mut score = BTreeMap::new();
    if let Some(s) = space {
        let mut q: Vec<&Vec<f64>> = Vec::new();
        for &t in &kn.touched {
            match s.x.get(&kn.names[t]) {
                Some(row) => q.push(row),
                None => q.extend(kn.adj[t].iter().filter_map(|&v| s.x.get(&kn.names[v]))),
            }
        }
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
fn by_path<'a>(kn: &Known, l: &Lookup<'a>) -> Vec<&'a str> {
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

pub const ARMS: [&str; 11] = [
    "TH", "TE", "THR", "THT", "SP", "W", "MRU", "BM25", "POP", "THP", "THRP",
];
/// Reciprocal rank fusion's constant (Cormack, Clarke and Buettcher 2009).
pub const RRF_K: f64 = 60.0;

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

/// `om-reuse mem2c --sessions DIR --tokenizer DIR --code-repo REPO --split FILE`.
pub fn cmd_mem2c(args: &[String]) -> Result<(), OmError> {
    let (sessions, code) = load_all(args)?;
    let evs = events(&sessions);
    let (all, ruled, mut out) = scored(&sessions, &evs)?;
    let budget = match opt(args, "--budget-ids") {
        Some("ruled") => ruled,
        Some(b) => b.parse().map_err(|_| bad(format!("--budget-ids {b}")))?,
        None => BUDGET_IDS,
    };
    let _ = writeln!(out, "budget_used {budget}");
    let ks: Vec<usize> = (0..sessions.len())
        .filter(|k| all.iter().any(|l| l.0 == *k))
        .collect();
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
    let (mut scored_held, mut unsettled) = (0usize, 0usize);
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
            "fit session {} graph_nodes {}{}{}{}",
            s.name,
            st.nodes,
            fit("TH", &st.th),
            fit("TE", &st.te),
            fit("THT", &st.tht)
        );
        let ls: Vec<&(usize, usize, Lookup<'_>)> = all.iter().filter(|l| l.0 == k).collect();
        let pn: usize = ls.iter().map(|l| l.2.pos.len()).sum();
        let mut hits = [0usize; 11];
        for (_, i, l) in &ls {
            let kn = known(&evs, &sessions, &code, k, *i);
            let th = by_address(st.th.as_ref(), &kn, l);
            let thr = by_address(st.thr.as_ref(), &kn, l);
            let pop = rank(Arm::Pop, l, &evs, &sessions, &code, k, *i);
            let orders = [
                th.clone(),
                by_address(st.te.as_ref(), &kn, l),
                thr.clone(),
                by_address(st.tht.as_ref(), &kn, l),
                by_path(&kn, l),
                rank(Arm::Walk, l, &evs, &sessions, &code, k, *i),
                rank(Arm::Mru, l, &evs, &sessions, &code, k, *i),
                rank(Arm::Bm25, l, &evs, &sessions, &code, k, *i),
                pop.clone(),
                fuse(&th, &pop, l),
                fuse(&thr, &pop, l),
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
            let bad_fit = |sp: &Option<Space>| sp.as_ref().is_some_and(|x| !x.settled);
            if bad_fit(&st.th) || bad_fit(&st.te) || bad_fit(&st.tht) {
                unsettled += 1;
            }
        }
    }
    if scored_held == 0 {
        return Err(bad("no held session has a scored lookup".into()));
    }
    let mut v: BTreeMap<(&str, &str), &str> = BTreeMap::new();
    let pairs = [
        ("TH", "MRU"),
        ("TH", "POP"),
        ("TH", "BM25"),
        ("TH", "THR"),
        ("TH", "THT"),
        ("TH", "TE"),
        ("TH", "W"),
        ("TH", "SP"),
        ("W", "MRU"),
        ("W", "BM25"),
        ("W", "POP"),
        ("THP", "POP"),
        ("THP", "THRP"),
    ];
    for (a, b) in pairs {
        let gaps: Vec<f64> = held[a].iter().zip(&held[b]).map(|(x, y)| x - y).collect();
        let (mean, lo, hi) = boot_mean(&gaps, RESAMPLES, BOOT_SEED);
        let verdict = gap_verdict(lo, hi);
        v.insert((a, b), verdict);
        let (med, mlo, mhi) = boot_median(&gaps, RESAMPLES, BOOT_SEED);
        let (up, down) = (
            gaps.iter().filter(|g| **g > 0.0).count(),
            gaps.iter().filter(|g| **g < 0.0).count(),
        );
        let _ = writeln!(
            out,
            "gap {a}-{b} held n={} mean {mean:.1}bp ci95 [{lo:.1}, {hi:.1}] {verdict} above {up} below {down} median {med:.1}bp [{mlo:.1}, {mhi:.1}]",
            gaps.len()
        );
    }
    let too_many = unsettled * 10 > scored_held * UNSETTLED_TENTHS;
    let _ = writeln!(
        out,
        "unsettled_sessions {unsettled} of {scored_held}{}",
        if too_many {
            " (over one tenth: geometric readings UNDETERMINED)"
        } else {
            ""
        }
    );
    let geo = |r: &'static str| if too_many { "UNDETERMINED" } else { r };
    let g = |a, b| v[&(a, b)];
    let _ = writeln!(
        out,
        "reading address_lookup {}",
        geo(joint(
            &[
                g("TH", "MRU"),
                g("TH", "POP"),
                g("TH", "BM25"),
                g("TH", "THR"),
                g("TH", "THT")
            ],
            "HELPS",
            "NEGATIVE"
        ))
    );
    let _ = writeln!(
        out,
        "reading hyperbolic_over_flat {}",
        geo(joint(&[g("TH", "TE")], "HOLDS", "FAILS"))
    );
    let _ = writeln!(
        out,
        "reading walk_over_baselines {}",
        joint(
            &[g("W", "MRU"), g("W", "BM25"), g("W", "POP")],
            "HOLDS",
            "NEGATIVE"
        )
    );
    let _ = writeln!(
        out,
        "reading address_adds_to_popularity {}",
        geo(joint(
            &[g("THP", "POP"), g("THP", "THRP")],
            "HOLDS",
            "NEGATIVE"
        ))
    );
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
}
