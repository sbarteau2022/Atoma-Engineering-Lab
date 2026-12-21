//! PR-SIG-2: does a hyperbolic space fit the joined session graph better than
//! a flat one, and is that the content or the construction?
//!
//! Provenance: written in this repository (packet DAG-4). The fits are
//! PR-SIG-1's, unchanged (`om_bench::signature::fits_of`: a hyperboloid times
//! a Euclidean factor at total dimension 8, Gu et al. 2019). The control is a
//! double-edge swap (Maslov and Sneppen 2002) held inside each edge class, so
//! every node keeps its degree toward every node type and no edge joins two
//! types the construction never joins.

use crate::corpus::{bad, read};
use crate::opt;
use crate::stats::{median, Mix};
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

fn hex(b: &[u8]) -> String {
    b.iter().fold(String::new(), |mut s, x| {
        let _ = write!(s, "{x:02x}");
        s
    })
}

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

/// Swap edge ends inside each class (the unordered pair of its ends' types).
pub fn typed_rewire(
    kinds: &[&str],
    edges: &BTreeSet<(usize, usize)>,
    seed: u64,
) -> BTreeSet<(usize, usize)> {
    let mut classes: BTreeMap<(&str, &str), Vec<(usize, usize)>> = BTreeMap::new();
    for &(u, v) in edges {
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

fn edge_bytes(n: usize, edges: &BTreeSet<(usize, usize)>) -> Vec<u8> {
    let mut e = format!("om-edges 1\nnodes {n}\n");
    for (u, v) in edges {
        let _ = writeln!(e, "{u} {v}");
    }
    e.into_bytes()
}

fn stems() -> Vec<String> {
    let mut v = vec![STEM.to_string()];
    v.extend((1..=CONTROLS).map(|j| format!("{STEM}.typed-{j:02}")));
    v
}

/// D(a, r) of one raw file, and its component size.
fn table(raw: &str) -> Result<(usize, [[f64; SEEDS]; 5]), OmError> {
    let mut t = [[f64::NAN; SEEDS]; 5];
    let mut nodes = 0;
    for l in raw.lines() {
        if let Some(n) = l.strip_prefix("component_nodes ") {
            nodes = n.parse().map_err(|_| bad(format!("`{l}`")))?;
        }
        let Some(rest) = l.strip_prefix("fit a ") else {
            continue;
        };
        let w: Vec<&str> = rest.split(' ').collect();
        let (a, r, d) = (
            w.first().and_then(|x| x.parse::<usize>().ok()),
            w.get(2).and_then(|x| x.parse::<usize>().ok()),
            w.last().and_then(|x| x.parse::<f64>().ok()),
        );
        match (a.and_then(|a| SPLITS.iter().position(|s| *s == a)), r, d) {
            (Some(s), Some(r), Some(d)) if (1..=SEEDS).contains(&r) && d.is_finite() => {
                t[s][r - 1] = d;
            }
            _ => return Err(bad(format!("fit line `{l}`"))),
        }
    }
    if t.iter().flatten().any(|d| d.is_nan()) {
        return Err(bad("a raw file lacks one of its 25 fits".into()));
    }
    Ok((nodes, t))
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

/// The block's reading of the real table and the control tables.
pub fn reading(real: &[[f64; SEEDS]; 5], controls: &[[[f64; SEEDS]; 5]]) -> String {
    let mut out = String::new();
    let (best, r) = rho(real);
    let margin = |c: usize| -> f64 {
        (0..SEEDS)
            .map(|k| real[c][k] - real[best][k])
            .fold(f64::INFINITY, f64::min)
    };
    let fits = if best == 0 {
        "FLAT-PREFERRED".to_string()
    } else if margin(0) > 0.0 {
        format!("HYPERBOLIC-FITS a {}", SPLITS[best])
    } else {
        "NO-PREFERENCE".to_string()
    };
    let _ = writeln!(
        out,
        "geometry {fits} rho {r:.6} least_margin_over_flat {:.6}",
        margin(0)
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
    let rc: Vec<f64> = controls.iter().map(|t| rho(t).1).collect();
    let max = rc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let source = if controls.len() != CONTROLS as usize {
        "UNDETERMINED (a control is missing)"
    } else if r > max {
        "CONTENT"
    } else if r <= median(&rc) {
        "CONSTRUCTION"
    } else {
        "UNDETERMINED"
    };
    let _ = writeln!(out, "controls rho {rc:?}");
    let _ = writeln!(out, "source {source}");
    out
}

/// `om-reuse sig2 controls DIR` | `sig2 run DIR` | `sig2 read DIR`, DIR the
/// folder holding `trace2-c1.edges` and `.nodes`.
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
            let kinds: Vec<&str> = names.iter().map(|n| kind(n)).collect();
            std::fs::create_dir_all(&sig).map_err(|e| io("sig2", e))?;
            let mut sums = String::new();
            for j in 1..=CONTROLS {
                let e = typed_rewire(&kinds, &edges, control_seed(&sha, j));
                let moved = e.difference(&edges).count();
                let bytes = edge_bytes(names.len(), &e);
                let name = format!("{STEM}.typed-{j:02}.edges");
                std::fs::write(sig.join(&name), &bytes).map_err(|x| io(&name, x))?;
                let _ = writeln!(sums, "{}  {name}", hex(&Sha256::digest(&bytes)));
                println!("control {j} edges {} moved {moved}", e.len());
            }
            std::fs::write(sig.join("SHA256SUMS"), sums).map_err(|e| io("SHA256SUMS", e))
        }
        "run" => {
            let only = opt(args, "--only");
            for stem in stems() {
                if only.is_some_and(|o| o != stem) {
                    continue;
                }
                let p = if stem == STEM {
                    dir.join(format!("{stem}.edges"))
                } else {
                    sig.join(format!("{stem}.edges"))
                };
                let raw = om_bench::signature::fits_of(&read(&p)?)
                    .map_err(|e| OmError::Refused(format!("om-reuse: {stem}: {e}")))?;
                std::fs::create_dir_all(&sig).map_err(|e| io("sig2", e))?;
                std::fs::write(sig.join(format!("{stem}.raw.txt")), raw)
                    .map_err(|e| io(&stem, e))?;
                println!("fitted {stem}");
            }
            Ok(())
        }
        "read" => {
            let mut tables = Vec::new();
            for stem in stems() {
                let p = sig.join(format!("{stem}.raw.txt"));
                let raw = String::from_utf8(read(&p)?).map_err(|e| io(&stem, e))?;
                let (nodes, t) = table(&raw)?;
                let means: Vec<String> = t.iter().map(|r| format!("{:.6}", mean(r))).collect();
                let (best, r) = rho(&t);
                println!(
                    "graph {stem} component_nodes {nodes} mean_d_held a0,2,4,6,8 [{}] best a {} rho {r:.6}",
                    means.join(", "),
                    SPLITS[best]
                );
                tables.push(t);
            }
            print!("{}", reading(&tables[0], &tables[1..]));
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
        let kinds = [
            "session", "session", "file", "file", "file", "file", "symbol",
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
            assert!(r.iter().all(|(u, v)| u != v));
            moved |= r != edges;
            assert_eq!(r, typed_rewire(&kinds, &edges, seed), "a seed replays");
        }
        assert!(moved, "some seed moves an edge");
    }

    #[test]
    fn the_reading_separates_content_from_construction() {
        let t = |flat: f64, hyp: f64| -> [[f64; SEEDS]; 5] {
            [
                [flat; SEEDS],
                [flat; SEEDS],
                [flat; SEEDS],
                [flat; SEEDS],
                [hyp; SEEDS],
            ]
        };
        let weak = vec![t(0.2, 0.19); 5];
        let r = reading(&t(0.2, 0.1), &weak);
        assert!(r.contains("geometry HYPERBOLIC-FITS a 8") && r.contains("source CONTENT"));
        assert!(r.contains("owner_bet mixed_curvature FAILS"));
        let strong = vec![t(0.2, 0.05); 5];
        assert!(reading(&t(0.2, 0.1), &strong).contains("source CONSTRUCTION"));
        assert!(reading(&t(0.1, 0.2), &weak).contains("geometry FLAT-PREFERRED"));
        assert!(reading(&t(0.2, 0.1), &weak[..4]).contains("a control is missing"));
        assert_eq!(rho(&t(0.1, 0.2)), (0, 0.0));
    }
}
