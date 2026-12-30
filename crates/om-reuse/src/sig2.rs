//! PR-SIG-2: does a hyperbolic space fit the joined session graph better than
//! a flat one, and is that the content or the construction?
//!
//! Provenance: written in this repository (packet DAG-4). The spaces, seeds,
//! held-out pairs and initial points are PR-SIG-1's (a hyperboloid times a
//! Euclidean factor at total dimension 8, Gu et al. 2019); each fit runs to
//! PR-SIG-2's stop (`om_bench::signature::fits_until_of`). The control is a
//! double-edge swap (Maslov and Sneppen 2002) held inside each edge class, so
//! every node keeps its degree toward every node type and no edge joins two
//! types the construction never joins.

use crate::corpus::{bad, read};
use crate::opt;
use crate::report::edge_bytes;
use crate::stats::{median, Mix};
use om_ir::digest::hex;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

/// Control graphs, and swap attempts per edge of a class.
pub const CONTROLS: u64 = 5;
pub const ATTEMPTS_PER_EDGE: usize = 10;
/// The splits and seeds PR-SIG-1's fit writes.
pub const SPLITS: [usize; 5] = [0, 2, 4, 6, 8];
pub const SEEDS: usize = 5;
pub const STEM: &str = "trace2-c1";
/// The one real graph the block names.
pub const REAL_SHA256: &str = "32ebca503f8b08e4ecbfef2dd945d40111386413f0586e558d0b554a22db459d";

fn io(what: &str, e: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("om-reuse: {what} ({e})"))
}

/// A node's type: the first word of its name.
fn kind(name: &str) -> &str {
    name.split(' ').next().unwrap_or("")
}

/// The seed of control `j`: the first eight bytes, little-endian, of
/// SHA-256(edge file digest, `typed-rewire`, `j` as eight little-endian bytes).
pub fn control_seed(edge_sha: &[u8; 32], j: u64) -> u64 {
    let mut h = Sha256::new();
    h.update(edge_sha);
    h.update(b"typed-rewire");
    h.update(j.to_le_bytes());
    let d: [u8; 32] = h.finalize().into();
    u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]])
}

/// The node set of the largest connected component (the first found among
/// equals, in node order, as `om-bench` takes it).
pub fn largest(n: usize, edges: &BTreeSet<(usize, usize)>) -> BTreeSet<usize> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(u, v) in edges {
        adj[u].push(v);
        adj[v].push(u);
    }
    let mut seen = vec![false; n];
    let mut best: BTreeSet<usize> = BTreeSet::new();
    for start in 0..n {
        if seen[start] {
            continue;
        }
        let mut comp = BTreeSet::new();
        let mut stack = vec![start];
        seen[start] = true;
        while let Some(u) = stack.pop() {
            comp.insert(u);
            for &v in &adj[u] {
                if !seen[v] {
                    seen[v] = true;
                    stack.push(v);
                }
            }
        }
        if comp.len() > best.len() {
            best = comp;
        }
    }
    best
}

/// Swap edge ends inside each class (the unordered pair of its ends' types),
/// among the edges of the largest component only; every other edge stays.
pub fn typed_rewire(
    kinds: &[&str],
    edges: &BTreeSet<(usize, usize)>,
    seed: u64,
) -> BTreeSet<(usize, usize)> {
    let inside = largest(kinds.len(), edges);
    let mut classes: BTreeMap<(&str, &str), Vec<(usize, usize)>> = BTreeMap::new();
    for &(u, v) in edges.iter().filter(|e| inside.contains(&e.0)) {
        // Oriented so the first end has the smaller type name.
        let (a, b) = if kinds[u] <= kinds[v] { (u, v) } else { (v, u) };
        classes
            .entry((kinds[a], kinds[b]))
            .or_default()
            .push((a, b));
    }
    let key = |a: usize, b: usize| (a.min(b), a.max(b));
    let mut all = edges.clone();
    let mut g = Mix(seed);
    for ((ka, kb), list) in &mut classes {
        let m = list.len() as u64;
        if m < 2 {
            continue;
        }
        for _ in 0..ATTEMPTS_PER_EDGE * list.len() {
            let (i, j) = (g.below(m) as usize, g.below(m) as usize);
            // In a class of one type either end may be swapped.
            let flip = ka == kb && g.below(2) == 1;
            if i == j {
                continue;
            }
            let (a, b) = list[i];
            let (c, d) = if flip {
                (list[j].1, list[j].0)
            } else {
                list[j]
            };
            if a == d || c == b || all.contains(&key(a, d)) || all.contains(&key(c, b)) {
                continue;
            }
            all.remove(&key(a, b));
            all.remove(&key(c, d));
            all.insert(key(a, d));
            all.insert(key(c, b));
            list[i] = (a, d);
            list[j] = (c, b);
        }
    }
    all
}

type Parsed = (Vec<String>, BTreeSet<(usize, usize)>, [u8; 32]);

fn parse(dir: &Path) -> Result<Parsed, OmError> {
    let ep = dir.join(format!("{STEM}.edges"));
    let bytes = read(&ep)?;
    let names: Vec<String> = String::from_utf8(read(&dir.join(format!("{STEM}.nodes")))?)
        .map_err(|e| io("node list", e))?
        .lines()
        .map(str::to_string)
        .collect();
    let text = String::from_utf8(bytes.clone()).map_err(|e| io("edge file", e))?;
    let mut edges = BTreeSet::new();
    for l in text.lines().skip(2) {
        let mut t = l.split(' ');
        let p = |x: Option<&str>| {
            x.and_then(|v| v.parse::<usize>().ok())
                .ok_or_else(|| bad(format!("edge line `{l}`")))
        };
        let (u, v) = (p(t.next())?, p(t.next())?);
        if u >= names.len() || v >= names.len() {
            return Err(bad(format!("edge `{l}` names no node")));
        }
        edges.insert((u.min(v), u.max(v)));
    }
    Ok((names, edges, Sha256::digest(&bytes).into()))
}

fn stems() -> Vec<String> {
    let mut v = vec![STEM.to_string()];
    v.extend((1..=CONTROLS).map(|j| format!("{STEM}.typed-{j:02}")));
    v
}

/// One graph's fits: component size, D(a, r), and per split how many fits
/// reached the ceiling without settling.
#[derive(Clone, Debug, PartialEq)]
pub struct Fits {
    pub nodes: usize,
    pub d: [[f64; SEEDS]; 5],
    pub unsettled: [usize; 5],
    pub steps: (usize, usize),
}

/// Parse a raw file; `None` when the fit refused the graph.
fn table(raw: &str) -> Result<Option<Fits>, OmError> {
    if raw.starts_with("refused ") {
        return Ok(None);
    }
    if raw.lines().next() != Some("om-bench sig raw 2") {
        return Err(bad("a raw file is not `om-bench sig raw 2`".into()));
    }
    let mut nodes = None;
    let mut f = Fits {
        nodes: 0,
        d: [[f64::NAN; SEEDS]; 5],
        unsettled: [0; 5],
        steps: (usize::MAX, 0),
    };
    for l in raw.lines() {
        if let Some(n) = l.strip_prefix("component_nodes ") {
            nodes = Some(n.parse().map_err(|_| bad(format!("`{l}`")))?);
        }
        let Some(rest) = l.strip_prefix("fit ") else {
            continue;
        };
        let w: Vec<&str> = rest.split(' ').collect();
        let keys = [
            "a",
            "r",
            "held_out_pairs",
            "steps",
            "converged",
            "loss",
            "sigma",
            "d_held",
        ];
        if w.len() != 16 || (0..8).any(|k| w[2 * k] != keys[k]) {
            return Err(bad(format!("fit line `{l}`")));
        }
        let u = |k: usize| {
            w[2 * k + 1]
                .parse::<usize>()
                .map_err(|_| bad(format!("fit line `{l}`")))
        };
        let d = w[15]
            .parse::<f64>()
            .map_err(|_| bad(format!("fit line `{l}`")))?;
        let (r, steps) = (u(1)?, u(3)?);
        let s = SPLITS.iter().position(|x| Some(*x) == u(0).ok());
        match s {
            Some(s) if (1..=SEEDS).contains(&r) && d.is_finite() && f.d[s][r - 1].is_nan() => {
                f.d[s][r - 1] = d;
                f.unsettled[s] += usize::from(u(4)? == 0);
                f.steps = (f.steps.0.min(steps), f.steps.1.max(steps));
            }
            _ => return Err(bad(format!("fit line `{l}`"))),
        }
    }
    if f.d.iter().flatten().any(|d| d.is_nan()) {
        return Err(bad("a raw file lacks one of its 25 fits".into()));
    }
    f.nodes = nodes.ok_or_else(|| bad("a raw file lacks its component_nodes line".into()))?;
    Ok(Some(f))
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// (best split index, rho) of a table: rho = (D̄_flat − D̄_best) / D̄_flat.
pub fn rho(t: &[[f64; SEEDS]; 5]) -> (usize, f64) {
    let means: Vec<f64> = t.iter().map(|r| mean(r)).collect();
    let mut best = 0;
    for s in 1..5 {
        if means[s] < means[best] {
            best = s;
        }
    }
    (best, (means[0] - means[best]) / means[0])
}

/// The block's reading of the real graph's fits and the controls'.
pub fn reading(real: &Fits, controls: &[Option<Fits>]) -> String {
    let mut out = String::new();
    let (best, r) = rho(&real.d);
    let margin = |c: usize| -> f64 {
        (0..SEEDS)
            .map(|k| real.d[c][k] - real.d[best][k])
            .fold(f64::INFINITY, f64::min)
    };
    let hyperbolic = best != 0 && margin(0) > 0.0;
    let fits = if best == 0 {
        "FLAT-PREFERRED".to_string()
    } else if hyperbolic {
        format!("HYPERBOLIC-FITS a {}", SPLITS[best])
    } else {
        "NO-PREFERENCE".to_string()
    };
    let _ = writeln!(
        out,
        "geometry {fits} rho {r:.6} least_margin_over_flat {:.6} unsettled_flat {} unsettled_best {}",
        margin(0),
        real.unsettled[0],
        real.unsettled[best]
    );
    let mixed = best != 0 && best != 4;
    let bet = if mixed && margin(0) > 0.0 && margin(4) > 0.0 {
        "HOLDS"
    } else if !mixed && (0..5).filter(|c| *c != best).all(|c| margin(c) > 0.0) {
        "FAILS"
    } else {
        "NO-PREFERENCE"
    };
    let _ = writeln!(out, "owner_bet mixed_curvature {bet}");
    if !hyperbolic {
        let _ = writeln!(out, "source NOT-READ (geometry is not HYPERBOLIC-FITS)");
        return out;
    }
    let settled = |f: &Fits| {
        let b = rho(&f.d).0;
        f.unsettled[0] == 0 && f.unsettled[b] == 0
    };
    let mut why = Vec::new();
    let mut rc = Vec::new();
    if controls.len() != CONTROLS as usize {
        why.push("a control is missing".to_string());
    }
    if !settled(real) {
        why.push("the real graph has an unsettled fit in its flat or best split".to_string());
    }
    for (j, c) in controls.iter().enumerate() {
        match c {
            None => why.push(format!("control {} was refused", j + 1)),
            Some(f) if f.nodes * 10 < real.nodes * 9 => {
                why.push(format!("control {} has {} nodes", j + 1, f.nodes));
            }
            Some(f) if !settled(f) => why.push(format!("control {} has an unsettled fit", j + 1)),
            Some(f) => rc.push(rho(&f.d).1),
        }
    }
    let _ = writeln!(out, "controls rho {rc:?}");
    let source = if !why.is_empty() {
        format!("UNDETERMINED ({})", why.join("; "))
    } else if r > rc.iter().copied().fold(f64::NEG_INFINITY, f64::max) {
        "CONTENT".to_string()
    } else if r <= median(&rc) {
        "NOT-DISTINGUISHED".to_string()
    } else {
        "UNDETERMINED (between the median and the largest control)".to_string()
    };
    let _ = writeln!(out, "source {source}");
    out
}

/// The digests `SHA256SUMS` lists, by file name.
fn sums(dir: &Path) -> Result<BTreeMap<String, String>, OmError> {
    let text =
        String::from_utf8(read(&dir.join("SHA256SUMS"))?).map_err(|e| io("SHA256SUMS", e))?;
    Ok(text
        .lines()
        .filter_map(|l| l.split_once("  "))
        .map(|(h, n)| (n.to_string(), h.to_string()))
        .collect())
}

/// `om-reuse sig2 controls DIR` | `sig2 run DIR [--only STEM]` | `sig2 read DIR`,
/// DIR the folder holding `trace2-c1.edges` and `.nodes`.
pub fn cmd_sig2(args: &[String]) -> Result<(), OmError> {
    let usage = || bad("sig2 controls|run|read DIR [--only STEM]".into());
    let (verb, dir) = (
        args.first().ok_or_else(usage)?,
        args.get(1).ok_or_else(usage)?,
    );
    let dir = Path::new(dir);
    let sig = dir.join("sig2");
    match verb.as_str() {
        "controls" => {
            let (names, edges, sha) = parse(dir)?;
            if hex(&sha) != REAL_SHA256 {
                return Err(bad(format!("{STEM}.edges is not the block's graph")));
            }
            let kinds: Vec<&str> = names.iter().map(|n| kind(n)).collect();
            std::fs::create_dir_all(&sig).map_err(|e| io("sig2", e))?;
            let mut sums = String::new();
            println!(
                "real component_nodes {}",
                largest(names.len(), &edges).len()
            );
            for j in 1..=CONTROLS {
                let e = typed_rewire(&kinds, &edges, control_seed(&sha, j));
                let moved = e.difference(&edges).count();
                let bytes = edge_bytes(names.len(), &e);
                let name = format!("{STEM}.typed-{j:02}.edges");
                std::fs::write(sig.join(&name), &bytes).map_err(|x| io(&name, x))?;
                let _ = writeln!(sums, "{}  {name}", hex(&Sha256::digest(&bytes)));
                println!(
                    "control {j} edges {} moved {moved} component_nodes {}",
                    e.len(),
                    largest(names.len(), &e).len()
                );
            }
            std::fs::write(sig.join("SHA256SUMS"), sums).map_err(|e| io("SHA256SUMS", e))
        }
        "run" => {
            let only = opt(args, "--only");
            if let Some(o) = only {
                if !stems().iter().any(|s| s == o) {
                    return Err(bad(format!("--only {o}: no graph has that name")));
                }
            }
            let listed = sums(&sig)?;
            for stem in stems() {
                if only.is_some_and(|o| o != stem) {
                    continue;
                }
                let name = format!("{stem}.edges");
                let (p, want) = if stem == STEM {
                    (dir.join(&name), Some(REAL_SHA256))
                } else {
                    (sig.join(&name), listed.get(&name).map(String::as_str))
                };
                let bytes = read(&p)?;
                if want != Some(hex(&Sha256::digest(&bytes)).as_str()) {
                    return Err(bad(format!("{name} is not the committed file")));
                }
                let raw = match om_bench::signature::fits_until_of(
                    &bytes,
                    om_bench::signature::STOP_CEILING,
                ) {
                    Ok(raw) => raw,
                    Err(e) => format!("refused {e}\n"),
                };
                std::fs::write(sig.join(format!("{stem}.raw.txt")), raw)
                    .map_err(|e| io(&stem, e))?;
                println!("fitted {stem}");
            }
            Ok(())
        }
        "read" => {
            let mut all = Vec::new();
            for stem in stems() {
                let p = sig.join(format!("{stem}.raw.txt"));
                let raw = String::from_utf8(read(&p)?).map_err(|e| io(&stem, e))?;
                let f = table(&raw)?;
                match &f {
                    None => println!("graph {stem} refused"),
                    Some(f) => {
                        let means: Vec<String> =
                            f.d.iter().map(|r| format!("{:.6}", mean(r))).collect();
                        let (best, r) = rho(&f.d);
                        println!(
                            "graph {stem} component_nodes {} mean_d_held a0,2,4,6,8 [{}] best a {} rho {r:.6} unsettled {:?} steps {}..{}",
                            f.nodes,
                            means.join(", "),
                            SPLITS[best],
                            f.unsettled,
                            f.steps.0,
                            f.steps.1
                        );
                    }
                }
                all.push(f);
            }
            let real = all[0]
                .clone()
                .ok_or_else(|| bad("the real graph was refused".into()))?;
            print!("{}", reading(&real, &all[1..]));
            Ok(())
        }
        _ => Err(usage()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_typed_rewire_keeps_every_degree_toward_every_type() {
        // A component of 7 nodes and a separate pair (7, 8) that must not move.
        let kinds = [
            "session", "session", "file", "file", "file", "file", "symbol", "session", "file",
        ];
        let edges: BTreeSet<(usize, usize)> = [
            (0, 2),
            (0, 3),
            (1, 4),
            (1, 5),
            (2, 4),
            (3, 5),
            (6, 2),
            (0, 6),
            (7, 8),
        ]
        .into();
        let deg = |e: &BTreeSet<(usize, usize)>| {
            let mut d: BTreeMap<(usize, &str), usize> = BTreeMap::new();
            for &(u, v) in e {
                *d.entry((u, kinds[v])).or_default() += 1;
                *d.entry((v, kinds[u])).or_default() += 1;
            }
            d
        };
        let mut moved = false;
        for seed in 0..20 {
            let r = typed_rewire(&kinds, &edges, seed);
            assert_eq!(r.len(), edges.len());
            assert_eq!(deg(&r), deg(&edges));
            assert!(r.iter().all(|(u, v)| u != v) && r.contains(&(7, 8)));
            moved |= r != edges;
            assert_eq!(r, typed_rewire(&kinds, &edges, seed), "a seed replays");
        }
        assert!(moved, "some seed moves an edge");
        assert_eq!(largest(9, &edges).len(), 7);
    }

    /// The committed graph: the rewire reproduces the committed digests,
    /// keeps typed degrees and moves edges of every class.
    #[test]
    fn the_committed_controls_reproduce() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/mem/mem2b/ktrace2");
        let (names, edges, sha) = parse(&dir).expect("the committed graph");
        assert_eq!(hex(&sha), REAL_SHA256);
        let kinds: Vec<&str> = names.iter().map(|n| kind(n)).collect();
        let listed = sums(&dir.join("sig2")).expect("SHA256SUMS");
        let inside = largest(names.len(), &edges);
        for j in 1..=CONTROLS {
            let e = typed_rewire(&kinds, &edges, control_seed(&sha, j));
            let name = format!("{STEM}.typed-{j:02}.edges");
            assert_eq!(
                listed[&name],
                hex(&Sha256::digest(edge_bytes(names.len(), &e)))
            );
            let class = |&(u, v): &(usize, usize)| {
                let (a, b) = (kinds[u].min(kinds[v]), kinds[u].max(kinds[v]));
                (a, b)
            };
            let moved: BTreeSet<_> = e.difference(&edges).map(class).collect();
            let all: BTreeSet<_> = edges
                .iter()
                .filter(|x| inside.contains(&x.0))
                .map(class)
                .collect();
            assert_eq!(moved, all, "every class moves");
            assert!(edges
                .iter()
                .filter(|x| !inside.contains(&x.0))
                .all(|x| e.contains(x)));
        }
    }

    fn fits(flat: f64, mid: f64, hyp: f64) -> Fits {
        Fits {
            nodes: 100,
            d: [
                [flat; SEEDS],
                [flat; SEEDS],
                [mid; SEEDS],
                [flat; SEEDS],
                [hyp; SEEDS],
            ],
            unsettled: [0; 5],
            steps: (4000, 4000),
        }
    }

    #[test]
    fn the_reading_follows_the_blocks_rules() {
        let c = |hyp: f64| vec![Some(fits(0.2, 0.2, hyp)); 5];
        let real = fits(0.2, 0.2, 0.1);
        let r = reading(&real, &c(0.19));
        assert!(r.contains("geometry HYPERBOLIC-FITS a 8") && r.contains("source CONTENT"));
        assert!(r.contains("owner_bet mixed_curvature FAILS"));
        assert!(reading(&real, &c(0.05)).contains("source NOT-DISTINGUISHED"));
        // Equal to the largest control is not above it.
        assert!(reading(&real, &c(0.1)).contains("source NOT-DISTINGUISHED"));
        let mut mixed = c(0.19);
        mixed[0] = Some(fits(0.2, 0.2, 0.01));
        assert!(reading(&real, &mixed).contains("between the median and the largest"));
        assert!(reading(&fits(0.1, 0.1, 0.2), &c(0.19)).contains("source NOT-READ"));
        assert!(
            reading(&fits(0.2, 0.1, 0.15), &c(0.19)).contains("owner_bet mixed_curvature HOLDS")
        );
        assert!(reading(&real, &c(0.19)[..4]).contains("a control is missing"));
        let mut refused = c(0.19);
        refused[2] = None;
        assert!(reading(&real, &refused).contains("control 3 was refused"));
        let mut small = c(0.19);
        small[1].as_mut().expect("some").nodes = 89;
        assert!(reading(&real, &small).contains("control 2 has 89 nodes"));
        // Exactly nine tenths is not "fewer than nine tenths" (the block's
        // rule): 90 of 100 nodes is read (night review 2026-12-21).
        small[1].as_mut().expect("some").nodes = 90;
        assert!(reading(&real, &small).contains("source CONTENT"));
        let mut loose = real.clone();
        loose.unsettled[4] = 1;
        assert!(reading(&loose, &c(0.19)).contains("the real graph has an unsettled fit"));
        assert_eq!(rho(&fits(0.1, 0.1, 0.2).d), (0, 0.0));
    }

    #[test]
    fn a_fit_parses_and_a_refusal_is_no_table() {
        let mut e = String::from("om-edges 1\nnodes 70\n");
        for i in 0..69 {
            e.push_str(&format!("{i} {}\n", i + 1));
        }
        let raw = om_bench::signature::fits_until_of(e.as_bytes(), 400).expect("fits");
        let f = table(&raw).expect("parses").expect("a table");
        assert_eq!((f.nodes, f.steps), (70, (400, 400)));
        assert_eq!(f.unsettled, [5; 5]);
        assert_eq!(table("refused too small\n").expect("parses"), None);
        assert!(table("om-bench sig raw 1\n").is_err());
    }

    #[test]
    fn a_tie_is_no_win() {
        let c = vec![Some(fits(0.2, 0.2, 0.19)); 5];
        // One seed of the best split equals the flat one.
        let mut tie = fits(0.2, 0.2, 0.1);
        tie.d[4][0] = 0.2;
        let r = reading(&tie, &c);
        assert!(r.contains("geometry NO-PREFERENCE") && r.contains("curvature NO-PREFERENCE"));
        assert!(r.contains("source NOT-READ"));
        // Mixed curvature is best, and one seed ties the hyperbolic end, then
        // the flat end.
        for (split, level) in [(4, 0.15), (0, 0.2)] {
            let mut t = fits(0.2, 0.1, 0.15);
            t.d[split][0] = level;
            t.d[2][0] = level;
            assert!(
                reading(&t, &c).contains("curvature NO-PREFERENCE"),
                "{split}"
            );
        }
        let mut loose = c.clone();
        loose[1].as_mut().expect("some").unsettled[0] = 1;
        assert!(reading(&fits(0.2, 0.2, 0.1), &loose).contains("control 2 has an unsettled fit"));
    }

    #[test]
    fn the_first_of_two_equal_components_and_a_class_of_two() {
        assert_eq!(largest(4, &[(0, 1), (2, 3)].into()), [0, 1].into());
        let edges: BTreeSet<(usize, usize)> = [(0, 1), (0, 2), (1, 3)].into();
        let kinds = ["a", "a", "b", "b"];
        assert!((0..20).any(|seed| typed_rewire(&kinds, &edges, seed) != edges));
    }

    #[test]
    fn a_bad_edge_or_fit_line_is_refused() {
        let dir = std::env::temp_dir().join(format!("om-reuse-sig2-edge-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        std::fs::write(dir.join(format!("{STEM}.nodes")), "a 0\na 1\n").expect("nodes");
        std::fs::write(dir.join(format!("{STEM}.edges")), "h\nn\n0 2\n").expect("edges");
        let e = parse(&dir).expect_err("node 2 of 2").to_string();
        assert!(e.contains("names no node"), "{e}");
        std::fs::remove_dir_all(&dir).expect("clean");

        let mut raw = String::from("om-bench sig raw 2\ncomponent_nodes 9\n");
        for a in SPLITS {
            for r in 1..=SEEDS {
                let _ = writeln!(
                    raw,
                    "fit a {a} r {r} held_out_pairs 1 steps 1 converged 1 loss 1 sigma 1 d_held 0.5"
                );
            }
        }
        assert!(table(&raw).expect("parses").is_some());
        let first = raw.lines().nth(2).expect("a fit");
        for wrong in [
            format!("{raw}{first}\n"),
            raw.replacen("d_held 0.5", "d_held inf", 1),
            raw.replacen("sigma", "sigme", 1),
            raw.replacen(" r 1 ", " r 6 ", 1),
        ] {
            assert!(table(&wrong).is_err(), "{wrong}");
        }
    }

    /// `controls` on a copy of the committed graph writes the committed
    /// digests; `run` refuses a file that is not the committed one before any
    /// fit starts.
    #[test]
    fn the_command_writes_and_checks_the_committed_files() {
        let from = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/mem/mem2b/ktrace2");
        let dir = std::env::temp_dir().join(format!("om-reuse-sig2-cmd-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        for f in [format!("{STEM}.edges"), format!("{STEM}.nodes")] {
            std::fs::copy(from.join(&f), dir.join(&f)).expect("copy");
        }
        let run = |a: &[&str]| {
            let mut args = vec![a[0].to_string(), dir.display().to_string()];
            args.extend(a[1..].iter().map(|x| x.to_string()));
            cmd_sig2(&args).map_err(|e| e.to_string())
        };
        run(&["controls"]).expect("controls");
        assert_eq!(
            sums(&dir.join("sig2")).expect("written"),
            sums(&from.join("sig2")).expect("committed")
        );
        let typed = format!("{STEM}.typed-01");
        for (stem, path) in [
            (
                typed.as_str(),
                dir.join("sig2").join(format!("{typed}.edges")),
            ),
            (STEM, dir.join(format!("{STEM}.edges"))),
        ] {
            std::fs::write(&path, "junk\n").expect("tamper");
            let e = run(&["run", "--only", stem]).expect_err("tampered");
            assert!(e.contains("is not the committed file"), "{stem}: {e}");
        }
        let e = run(&["controls"]).expect_err("not the graph");
        assert!(e.contains("is not the block's graph"), "{e}");
        std::fs::remove_dir_all(&dir).expect("clean");
    }
}
