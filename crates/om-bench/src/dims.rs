//! PR-DIM-1: how many coordinates, and of which curvature, an atom's address
//! needs before anything is minted.
//!
//! Called by the `om-bench` binary (`dim run`, `dim read`) and by the crate
//! tests. Outside the model boundary (§3.2): Rust, f64. The model, the loss,
//! the held-out draw and the stop are PR-SIG-2's, by the same code
//! ([`crate::signature`]); what is new here is the set of spaces (two
//! three-dimensional ones, the current address among them, and three
//! eight-dimensional ones) and the
//! reading, which ranks neighbours from coordinates rounded to the grid the
//! store keeps.
//!
//! Provenance: the block PR-DIM-1 in ONE_MIND.md §6, committed before any fit.

use crate::graph::{largest_component, parse_edge_file};
use crate::sha256_hex;
use crate::signature::{
    distance, draw_split_and_init, fit_seed, fit_until, mean_distortion, Pairs, SigFail, SEEDS,
    STOP_CEILING,
};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// One space: its name, total dimension and hyperbolic dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Arm {
    pub name: &'static str,
    pub dim: usize,
    /// Hyperbolic dimensions; the other `dim - a` are Euclidean.
    pub a: usize,
}

/// The block's spaces. `H3` is the address `om-mind` stores today.
pub const ARMS: [Arm; 5] = [
    Arm {
        name: "H3",
        dim: 3,
        a: 3,
    },
    Arm {
        name: "E3",
        dim: 3,
        a: 0,
    },
    Arm {
        name: "E8",
        dim: 8,
        a: 0,
    },
    Arm {
        name: "H4E4",
        dim: 8,
        a: 4,
    },
    Arm {
        name: "H8",
        dim: 8,
        a: 8,
    },
];
/// The least mean gain over `H3`, on every graph, that pays for a wider address.
pub const LEAST_GAIN: f64 = 0.05;
/// Seeds of five on which the gain must be positive, on every graph.
pub const LEAST_SEEDS: usize = 4;
/// The block decides on the graphs of three corpora.
pub const LEAST_GRAPHS: usize = 3;
/// The fractional grid of Q32.31.
const GRID: f64 = (1u64 << 31) as f64;

/// The coordinates as an address would keep them: the fitted scale folded into
/// the flat part (which leaves every ranking unchanged), then every number
/// rounded to the Q32.31 grid. `None` when a number is outside Q32.31.
pub fn stored(coords: &[f64], sigma: f64, dim: usize, a: usize) -> Option<Vec<f64>> {
    let s = if a > 0 { sigma.exp() } else { 1.0 };
    coords
        .iter()
        .enumerate()
        .map(|(k, x)| {
            let v = if k % dim < a { *x } else { *x / s };
            let q = (v * GRID).round();
            (q.abs() < GRID * GRID * 2.0).then_some(q / GRID)
        })
        .collect()
}

/// Mean average precision of the held-out neighbours: for each node with at
/// least one held-out partner at graph distance 1, its held-out partners are
/// ranked by `d` (ties to the lower index) and the average precision of the
/// ones at distance 1 is taken. Returns the mean and the number of nodes read.
pub fn held_out_ap(
    coords: &[f64],
    dim: usize,
    a: usize,
    pairs: &Pairs,
    held: &[bool],
) -> (f64, usize) {
    let n = coords.len() / dim;
    let mut of: Vec<Vec<(f64, u32, bool)>> = vec![Vec::new(); n];
    for (p, _) in held.iter().enumerate().filter(|(_, h)| **h) {
        let (i, j) = (pairs.i[p] as usize, pairs.j[p] as usize);
        let d = distance(
            &coords[i * dim..(i + 1) * dim],
            &coords[j * dim..(j + 1) * dim],
            a,
            0.0,
        );
        let near = pairs.g[p] == 1.0;
        of[i].push((d, j as u32, near));
        of[j].push((d, i as u32, near));
    }
    let (mut sum, mut read) = (0.0, 0usize);
    for row in &mut of {
        let want = row.iter().filter(|r| r.2).count();
        if want == 0 {
            continue;
        }
        row.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
        let (mut hit, mut ap) = (0usize, 0.0);
        for (rank, r) in row.iter().enumerate() {
            if r.2 {
                hit += 1;
                ap += hit as f64 / (rank + 1) as f64;
            }
        }
        sum += ap / want as f64;
        read += 1;
    }
    if read == 0 {
        (f64::NAN, 0)
    } else {
        (sum / read as f64, read)
    }
}

/// Every fit of the block on one edge file, `threads` at a time. The lines
/// are in arm and seed order whatever the thread count.
pub fn run(bytes: &[u8], threads: usize) -> Result<String, SigFail> {
    let graph = parse_edge_file(bytes).map_err(SigFail::Graph)?;
    let comp = largest_component(&graph).map_err(SigFail::Graph)?;
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    let pairs = Pairs::of(&comp);
    let jobs: Vec<(Arm, u64)> = ARMS
        .iter()
        .flat_map(|arm| (1..=SEEDS).map(move |r| (*arm, r)))
        .collect();
    let next = AtomicUsize::new(0);
    let lines = Mutex::new(vec![String::new(); jobs.len()]);
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| loop {
                let at = next.fetch_add(1, Ordering::Relaxed);
                let Some((arm, r)) = jobs.get(at) else { break };
                let line = one(&pairs, comp.n, &digest, *arm, *r);
                lines
                    .lock()
                    .expect("no fit panics while it holds the lines")[at] = line;
            });
        }
    });
    let mut out = String::from("om-bench dim raw 1\n");
    let _ = writeln!(out, "edge_file_sha256 {}", sha256_hex(bytes));
    let _ = writeln!(out, "component_nodes {} pairs {}", comp.n, pairs.len());
    for l in lines
        .into_inner()
        .expect("the scope has joined every thread")
    {
        out.push_str(&l);
    }
    Ok(out)
}

fn one(pairs: &Pairs, n: usize, digest: &[u8; 32], arm: Arm, r: u64) -> String {
    // The held-out draw comes first in the stream, so one seed holds out the
    // same pairs in every arm whatever its dimension.
    let (held, init) = draw_split_and_init(fit_seed(digest, r), pairs.len(), n, arm.dim);
    let (x, sigma, loss, steps, ok) = fit_until(pairs, &held, &init, arm.dim, arm.a, STOP_CEILING);
    let d = mean_distortion(&x, sigma, arm.a, arm.dim, pairs, &held, true);
    let (ap, read) = match stored(&x, sigma, arm.dim, arm.a) {
        Some(q) => held_out_ap(&q, arm.dim, arm.a, pairs, &held),
        None => (f64::NAN, 0),
    };
    format!(
        "fit {} r {r} steps {steps} converged {} loss {loss} sigma {sigma} d_held {d} nodes_read {read} ap {ap}\n",
        arm.name,
        u8::from(ok)
    )
}

/// One graph's table: `ap[arm][seed]` and whether each arm's fits all settled.
struct Table {
    /// The digest of the edge file the fits were made on.
    edges: String,
    ap: [[f64; SEEDS as usize]; ARMS.len()],
    d: [[f64; SEEDS as usize]; ARMS.len()],
    unsettled: [usize; ARMS.len()],
}

fn parse(text: &str) -> Result<Table, SigFail> {
    let bad = |l: &str| SigFail::Malformed(format!("dim line `{l}`"));
    if text.lines().next() != Some("om-bench dim raw 1") {
        return Err(bad("first line is not `om-bench dim raw 1`"));
    }
    for key in ["edge_file_sha256 ", "component_nodes "] {
        if let Some(twice) = text.lines().filter(|l| l.starts_with(key)).nth(1) {
            return Err(bad(twice));
        }
    }
    let edges = text
        .lines()
        .find_map(|l| l.strip_prefix("edge_file_sha256 "))
        .unwrap_or("");
    // A digest spelled another way would pass for another graph.
    let hex = |c: u8| matches!(c, b'0'..=b'9' | b'a'..=b'f');
    if !edges.is_empty() && !(edges.len() == 64 && edges.bytes().all(hex)) {
        return Err(bad(edges));
    }
    let mut t = Table {
        edges: edges.to_string(),
        ap: [[f64::NAN; SEEDS as usize]; ARMS.len()],
        d: [[f64::NAN; SEEDS as usize]; ARMS.len()],
        unsettled: [0; ARMS.len()],
    };
    for line in text.lines().filter(|l| l.starts_with("fit ")) {
        let f: Vec<&str> = line.split(' ').collect();
        if f.len() != 18 || f[2] != "r" || f[6] != "converged" || f[12] != "d_held" || f[16] != "ap"
        {
            return Err(bad(line));
        }
        let arm = ARMS
            .iter()
            .position(|a| a.name == f[1])
            .ok_or_else(|| bad(line))?;
        let r: usize = f[3].parse().map_err(|_| bad(line))?;
        if r == 0 || r > SEEDS as usize || !t.ap[arm][r - 1].is_nan() {
            return Err(bad(line));
        }
        t.ap[arm][r - 1] = f[17].parse().map_err(|_| bad(line))?;
        t.d[arm][r - 1] = f[13].parse().map_err(|_| bad(line))?;
        let d = t.d[arm][r - 1];
        if !(0.0..=1.0).contains(&t.ap[arm][r - 1]) || !(d.is_finite() && d >= 0.0) {
            return Err(bad(line));
        }
        t.unsettled[arm] += usize::from(f[7] != "1");
    }
    match t.ap.iter().flatten().any(|v| v.is_nan()) {
        true => Err(bad("a fit of the block is missing")),
        false => Ok(t),
    }
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// The block's reading over its graphs' raw texts, in the order given.
pub fn read(graphs: &[(String, String)]) -> Result<String, SigFail> {
    let mut out = String::new();
    let mut tables = Vec::new();
    for (name, text) in graphs {
        let t = parse(text)?;
        for (k, arm) in ARMS.iter().enumerate() {
            let _ = writeln!(
                out,
                "graph {name} arm {} ap {:.4} d_held {:.4} unsettled {}",
                arm.name,
                mean(&t.ap[k]),
                mean(&t.d[k]),
                t.unsettled[k]
            );
        }
        tables.push(t);
    }
    // The block decides on three graphs, so one graph given again is not two.
    let digests: BTreeSet<&str> = tables.iter().map(|t| t.edges.as_str()).collect();
    if tables.len() < LEAST_GRAPHS || digests.len() != tables.len() || digests.contains("") {
        return Err(SigFail::Malformed(format!(
            "a reading needs at least {LEAST_GRAPHS} graphs with different edge_file_sha256 lines, not {} graphs of which {} differ",
            tables.len(),
            digests.len()
        )));
    }
    let over = |k: usize| mean(&tables.iter().map(|t| mean(&t.ap[k])).collect::<Vec<_>>());
    let mut wide = 2;
    for k in 3..ARMS.len() {
        if over(k) > over(wide) {
            wide = k;
        }
    }
    let _ = writeln!(out, "best_wide {}", ARMS[wide].name);
    let mut pays = true;
    let mut settled = true;
    for ((name, _), t) in graphs.iter().zip(&tables) {
        let gains: Vec<f64> = (0..SEEDS as usize)
            .map(|r| t.ap[wide][r] - t.ap[0][r])
            .collect();
        let up = gains.iter().filter(|g| **g > 0.0).count();
        pays &= mean(&gains) >= LEAST_GAIN && up >= LEAST_SEEDS;
        settled &= t.unsettled[0] == 0 && t.unsettled[wide] == 0;
        let _ = writeln!(
            out,
            "gain {name} {} over H3 {:.4} seeds_up {up}",
            ARMS[wide].name,
            mean(&gains)
        );
    }
    let decision = match (pays, settled) {
        (true, true) => format!("WIDEN {}", ARMS[wide].name),
        (true, false) => "KEEP H3 (the gain is read from fits at the ceiling)".into(),
        (false, _) => "KEEP H3".into(),
    };
    let _ = writeln!(out, "decision {decision}");
    Ok(out)
}
