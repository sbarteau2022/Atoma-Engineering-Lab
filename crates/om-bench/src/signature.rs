//! The curvature signature of PR-SIG-1 (packet M-9, batch V4-2).
//!
//! Called by the `om-bench` binary (`sig run`, `sig read`), by
//! [`crate::dims`], by `om-reuse` and by the crate tests. Outside the model
//! boundary (§3.2): Rust, f64; a fit runs on one thread. Nothing here trains
//! a model or scores quality; a distortion is not a quality score.
//!
//! Provenance: the frozen block PR-SIG-1 in ONE_MIND.md §6 (written and
//! frozen before any fit). The space is the product of a hyperboloid of
//! curvature `-1/s²` (`s = exp(σ)` fitted) and a Euclidean factor at total
//! dimension 8 ([`TOTAL_DIM`]; [`fit`] and [`fit_until`] take any), with the `l2` product distance of Gu et al., "Learning
//! Mixed-Curvature Representations in Product Spaces" (ICLR 2019). A
//! hyperbolic point is held as free coordinates `x` and lifted to
//! `(sqrt(1+|x|²), x)`, so radius and angle are fitted together by plain
//! Adam on the coordinates, with no projection step.
//!
//! The loss is the mean over training pairs of `(d/g - 1)²`; its gradient is
//! analytic (see [`loss_and_grad`]) and is checked against finite differences
//! in `tests/signature.rs`.

// Index loops follow the pair order the block fixes; the loss takes the mask and
// its wanted value explicitly so training and held-out sums share one code path.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use crate::graph::{largest_component, parse_edge_file, Component, Refuse};
use crate::hyperbolicity::SplitMix64;
use crate::sha256_hex;
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

/// Total dimension of the product space (PR-SIG-1 "Spaces").
pub const TOTAL_DIM: usize = 8;
/// The hyperbolic dimensions of the five splits, flat dimension `8 - a`.
pub const SPLITS: [usize; 5] = [0, 2, 4, 6, 8];
/// Fits per split, seeds `r = 1..=5`.
pub const SEEDS: u64 = 5;
/// Adam steps per fit.
pub const STEPS: usize = 4000;
/// The step whose training loss is compared with the last for convergence.
pub const CHECK_STEP: usize = 3600;
/// Relative loss change over the last 400 steps above which a fit is marked
/// not converged.
pub const CONVERGED_REL: f64 = 0.01;
/// Adam constants of the block.
pub const RATE: f64 = 0.01;
pub const BETA1: f64 = 0.9;
pub const BETA2: f64 = 0.999;
pub const ADAM_EPS: f64 = 1e-8;
/// A pair is held out when `below(10)` draws 0.
pub const HELD_OUT_DRAW: u64 = 10;
/// Initial coordinate: `(below(2^20)/2^20 - 0.5) * 0.2`.
pub const INIT_BITS: u64 = 1 << 20;
pub const INIT_SPAN: f64 = 0.2;

/// The one graph the block names, by the SHA-256 of its edge file.
pub const SIG_EDGE_SHA256: &str =
    "620ef1d840f65bc24dbba8c5a4ed45bd0f3ed02089cfd6a62d65845582fd6e91";

/// Seed of fit `r`: first eight bytes, little-endian, of
/// SHA-256(edge-file SHA-256 bytes ‖ `signature` ‖ r as 8 LE bytes).
pub fn fit_seed(edge_file_sha256: &[u8; 32], r: u64) -> u64 {
    let mut h = Sha256::new();
    h.update(edge_file_sha256);
    h.update(b"signature");
    h.update(r.to_le_bytes());
    let out = h.finalize();
    let mut b = [0u8; 8];
    b.copy_from_slice(&out[..8]);
    u64::from_le_bytes(b)
}

/// Every unordered pair of distinct component-local nodes, `(i, j)` with
/// `i < j`, ascending, with its graph distance.
#[derive(Debug, Clone)]
pub struct Pairs {
    /// First node of each pair, a component-local index.
    pub i: Vec<u32>,
    pub j: Vec<u32>,
    /// Graph distance of the pair, in edges.
    pub g: Vec<f64>,
}

impl Pairs {
    pub fn of(comp: &Component) -> Self {
        let n = comp.n;
        let cap = n * n.saturating_sub(1) / 2;
        let mut p = Pairs {
            i: Vec::with_capacity(cap),
            j: Vec::with_capacity(cap),
            g: Vec::with_capacity(cap),
        };
        for a in 0..n {
            for b in (a + 1)..n {
                p.i.push(a as u32);
                p.j.push(b as u32);
                p.g.push(f64::from(comp.distance(a, b)));
            }
        }
        p
    }
    pub fn len(&self) -> usize {
        self.g.len()
    }
    pub fn is_empty(&self) -> bool {
        self.g.is_empty()
    }
}

/// The held-out mask and the initial coordinates (`n * dim`, node-major) of
/// one seed, drawn from one SplitMix64 stream in the block's order.
pub fn draw_split_and_init(seed: u64, pairs: usize, n: usize, dim: usize) -> (Vec<bool>, Vec<f64>) {
    let mut rng = SplitMix64::new(seed);
    let held: Vec<bool> = (0..pairs).map(|_| rng.below(HELD_OUT_DRAW) == 0).collect();
    let init: Vec<f64> = (0..n * dim)
        .map(|_| (rng.below(INIT_BITS) as f64 / INIT_BITS as f64 - 0.5) * INIT_SPAN)
        .collect();
    (held, init)
}

/// Product distance between nodes `p` and `q` and its parts.
///
/// Returns `(d, h, z, e2)`: `h = s·arccosh(max(1, z))` with
/// `z = sqrt(1+|x|²)sqrt(1+|y|²) - x·y` over the first `a` coordinates, and
/// `e2 = |u - v|²` over the rest.
fn distance_parts(x: &[f64], y: &[f64], a: usize, s: f64) -> (f64, f64, f64, f64) {
    let (mut nx, mut ny, mut dot) = (0.0, 0.0, 0.0);
    for k in 0..a {
        nx += x[k] * x[k];
        ny += y[k] * y[k];
        dot += x[k] * y[k];
    }
    let (h, z) = if a > 0 {
        let z = (1.0 + nx).sqrt() * (1.0 + ny).sqrt() - dot;
        (s * z.max(1.0).acosh(), z)
    } else {
        (0.0, 1.0)
    };
    let mut e2 = 0.0;
    for k in a..x.len() {
        let t = x[k] - y[k];
        e2 += t * t;
    }
    ((h * h + e2).sqrt(), h, z, e2)
}

/// The product distance of two coordinate rows (public for the tests).
pub fn distance(x: &[f64], y: &[f64], a: usize, sigma: f64) -> f64 {
    distance_parts(x, y, a, sigma.exp()).0
}

/// Mean of `(d/g - 1)²` over the pairs where `mask[p] == want`, and its
/// gradient into `grad` (same layout as `coords`) and the returned `dσ`.
///
/// `dL/dd = 2(d/g - 1)/(g·N)`; `dd/dh = h/d`; `dh/dσ = h`;
/// `dh/dz = s/sqrt(z²-1)` for `z > 1` (0 at `z ≤ 1`, the place `x = y`);
/// `dz/dx = sqrt(1+|y|²)·x/sqrt(1+|x|²) - y`; `dd/du = (u-v)/d`.
pub fn loss_and_grad(
    coords: &[f64],
    sigma: f64,
    a: usize,
    dim: usize,
    pairs: &Pairs,
    mask: &[bool],
    want: bool,
    grad: &mut [f64],
) -> (f64, f64) {
    for v in grad.iter_mut() {
        *v = 0.0;
    }
    let s = sigma.exp();
    let count = mask.iter().filter(|m| **m == want).count();
    if count == 0 {
        return (0.0, 0.0);
    }
    let inv_n = 1.0 / count as f64;
    let mut loss = 0.0;
    let mut gsig = 0.0;
    for p in 0..pairs.len() {
        if mask[p] != want {
            continue;
        }
        let pi = pairs.i[p] as usize * dim;
        let qi = pairs.j[p] as usize * dim;
        let g = pairs.g[p];
        let (d, h, z, _e2) = distance_parts(&coords[pi..pi + dim], &coords[qi..qi + dim], a, s);
        let res = d / g - 1.0;
        loss += res * res;
        if d <= 0.0 {
            continue;
        }
        let c = 2.0 * res / g * inv_n / d; // dL/dd divided by d
        for k in a..dim {
            let t = c * (coords[pi + k] - coords[qi + k]);
            grad[pi + k] += t;
            grad[qi + k] -= t;
        }
        if a > 0 {
            let dl_dh = c * h; // (dL/dd)(h/d)
            gsig += dl_dh * h;
            if z > 1.0 {
                let dh_dz = s / (z * z - 1.0).sqrt();
                let (mut nx, mut ny) = (0.0, 0.0);
                for k in 0..a {
                    nx += coords[pi + k] * coords[pi + k];
                    ny += coords[qi + k] * coords[qi + k];
                }
                let ax = (1.0 + nx).sqrt();
                let ay = (1.0 + ny).sqrt();
                let w = dl_dh * dh_dz;
                for k in 0..a {
                    let xk = coords[pi + k];
                    let yk = coords[qi + k];
                    grad[pi + k] += w * (ay * xk / ax - yk);
                    grad[qi + k] += w * (ax * yk / ay - xk);
                }
            }
        }
    }
    (loss * inv_n, gsig)
}

/// Mean of `|d/g - 1|` over the pairs where `mask[p] == want`.
pub fn mean_distortion(
    coords: &[f64],
    sigma: f64,
    a: usize,
    dim: usize,
    pairs: &Pairs,
    mask: &[bool],
    want: bool,
) -> f64 {
    let s = sigma.exp();
    let (mut sum, mut cnt) = (0.0, 0usize);
    for p in 0..pairs.len() {
        if mask[p] != want {
            continue;
        }
        let pi = pairs.i[p] as usize * dim;
        let qi = pairs.j[p] as usize * dim;
        let d = distance_parts(&coords[pi..pi + dim], &coords[qi..qi + dim], a, s).0;
        sum += (d / pairs.g[p] - 1.0).abs();
        cnt += 1;
    }
    if cnt == 0 {
        f64::NAN
    } else {
        sum / cnt as f64
    }
}

/// One fit's record.
#[derive(Debug, Clone, PartialEq)]
pub struct FitRecord {
    /// Hyperbolic dimensions of the split fitted.
    pub a: usize,
    /// Fit number; with the edge file's digest it gives the seed ([`fit_seed`]).
    pub r: u64,
    pub held_out_pairs: usize,
    /// Training loss at [`CHECK_STEP`].
    pub loss_check: f64,
    /// Training loss after the last step.
    pub loss_final: f64,
    /// Fitted log scale: the curvature is `-1/exp(sigma)²`.
    pub sigma: f64,
    /// Mean distortion on the held-out pairs.
    pub d_held: f64,
}

impl FitRecord {
    pub fn converged(&self) -> bool {
        converged(self.loss_check, self.loss_final)
    }
}

/// The block's convergence rule: the loss moved by at most 1% over the last
/// 400 steps.
pub fn converged(loss_check: f64, loss_final: f64) -> bool {
    if loss_check == 0.0 {
        return loss_final == 0.0;
    }
    ((loss_check - loss_final) / loss_check).abs() <= CONVERGED_REL
}

/// Fit split `a` at total dimension `dim` from `init` on the training pairs
/// (`held == false`) for `steps` Adam steps. `check` is the step whose loss
/// is recorded beside the last. Deterministic in its inputs.
pub fn fit(
    pairs: &Pairs,
    held: &[bool],
    init: &[f64],
    dim: usize,
    a: usize,
    steps: usize,
    check: usize,
) -> (Vec<f64>, f64, f64, f64) {
    assert!(a <= dim, "split a = {a} above dimension {dim}");
    assert_eq!(held.len(), pairs.len(), "held-out mask is not one per pair");
    let mut x = init.to_vec();
    let mut sigma = 0.0f64;
    let mut grad = vec![0.0; x.len()];
    let mut m = vec![0.0; x.len()];
    let mut v = vec![0.0; x.len()];
    let (mut ms, mut vs) = (0.0f64, 0.0f64);
    let mut loss_check = f64::NAN;
    let (mut b1t, mut b2t) = (1.0f64, 1.0f64);
    for t in 0..steps {
        let (loss, gsig) = loss_and_grad(&x, sigma, a, dim, pairs, held, false, &mut grad);
        if t == check {
            loss_check = loss;
        }
        b1t *= BETA1;
        b2t *= BETA2;
        for k in 0..x.len() {
            m[k] = BETA1 * m[k] + (1.0 - BETA1) * grad[k];
            v[k] = BETA2 * v[k] + (1.0 - BETA2) * grad[k] * grad[k];
            let mh = m[k] / (1.0 - b1t);
            let vh = v[k] / (1.0 - b2t);
            x[k] -= RATE * mh / (vh.sqrt() + ADAM_EPS);
        }
        if a > 0 {
            ms = BETA1 * ms + (1.0 - BETA1) * gsig;
            vs = BETA2 * vs + (1.0 - BETA2) * gsig * gsig;
            sigma -= RATE * (ms / (1.0 - b1t)) / ((vs / (1.0 - b2t)).sqrt() + ADAM_EPS);
        }
    }
    let (loss_final, _) = loss_and_grad(&x, sigma, a, dim, pairs, held, false, &mut grad);
    if check >= steps {
        loss_check = loss_final;
    }
    (x, sigma, loss_check, loss_final)
}

/// Fit every split and seed of the block on an edge file's bytes and return
/// the raw lines. Refuses an edge file whose digest is not the block's.
pub fn run_bytes(bytes: &[u8]) -> Result<String, SigFail> {
    let sha_hex = sha256_hex(bytes);
    if sha_hex != SIG_EDGE_SHA256 {
        return Err(SigFail::WrongGraph { found: sha_hex });
    }
    fits_of(bytes)
}

/// The same fits and raw lines for any edge file, with no digest check: the
/// caller's own frozen block names its graphs.
/// PR-SIG-1's `sig run` and `sig read` still refuse every graph but theirs.
pub fn fits_of(bytes: &[u8]) -> Result<String, SigFail> {
    let sha_hex = sha256_hex(bytes);
    let graph = parse_edge_file(bytes).map_err(SigFail::Graph)?;
    let comp = largest_component(&graph).map_err(SigFail::Graph)?;
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    let pairs = Pairs::of(&comp);
    let mut out = String::new();
    let _ = writeln!(out, "om-bench sig raw 1");
    let _ = writeln!(out, "edge_file_sha256 {sha_hex}");
    let _ = writeln!(out, "component_nodes {}", comp.n);
    let _ = writeln!(out, "pairs {}", pairs.len());
    let _ = writeln!(
        out,
        "dim {TOTAL_DIM} steps {STEPS} check {CHECK_STEP} rate {RATE}"
    );
    for r in 1..=SEEDS {
        let (held, init) =
            draw_split_and_init(fit_seed(&digest, r), pairs.len(), comp.n, TOTAL_DIM);
        let held_n = held.iter().filter(|h| **h).count();
        for a in SPLITS {
            let (x, sigma, lc, lf) = fit(&pairs, &held, &init, TOTAL_DIM, a, STEPS, CHECK_STEP);
            let d = mean_distortion(&x, sigma, a, TOTAL_DIM, &pairs, &held, true);
            let _ = writeln!(
                out,
                "fit a {a} r {r} held_out_pairs {held_n} loss_{CHECK_STEP} {lc} loss_{STEPS} {lf} sigma {sigma} d_held {d}"
            );
        }
    }
    Ok(out)
}

/// PR-SIG-2's stop (lesson L25): the window, the bound and the ceiling.
pub const STOP_WINDOW: usize = 400;
/// Most Adam steps a PR-SIG-2 or PR-DIM-1 fit takes before it is given up as not settled.
pub const STOP_CEILING: usize = 20_000;
/// A loss that moves by no more than this over a window has also settled
/// (a relative bound alone never closes on a loss that tends to 0).
pub const STOP_ABS: f64 = 1e-6;

/// Fit split `a` until the training loss moves by at most `CONVERGED_REL`
/// (relative) or `STOP_ABS` (absolute) over a window of `STOP_WINDOW` steps, checked every window from step
/// `STEPS` on, or until `ceiling` steps. Returns the coordinates, sigma, the
/// last loss, the steps taken and whether the stop was met. The Adam update
/// is [`fit`]'s.
pub fn fit_until(
    pairs: &Pairs,
    held: &[bool],
    init: &[f64],
    dim: usize,
    a: usize,
    ceiling: usize,
) -> (Vec<f64>, f64, f64, usize, bool) {
    assert!(a <= dim, "split a = {a} above dimension {dim}");
    assert_eq!(held.len(), pairs.len(), "held-out mask is not one per pair");
    let mut x = init.to_vec();
    let mut sigma = 0.0f64;
    let mut grad = vec![0.0; x.len()];
    let mut m = vec![0.0; x.len()];
    let mut v = vec![0.0; x.len()];
    let (mut ms, mut vs) = (0.0f64, 0.0f64);
    let (mut b1t, mut b2t) = (1.0f64, 1.0f64);
    let mut at_window = f64::NAN;
    let mut t = 0;
    loop {
        let (loss, gsig) = loss_and_grad(&x, sigma, a, dim, pairs, held, false, &mut grad);
        if t % STOP_WINDOW == 0 {
            if t >= STEPS && (converged(at_window, loss) || (at_window - loss).abs() <= STOP_ABS) {
                return (x, sigma, loss, t, true);
            }
            if t >= ceiling {
                return (x, sigma, loss, t, false);
            }
            at_window = loss;
        }
        b1t *= BETA1;
        b2t *= BETA2;
        for k in 0..x.len() {
            m[k] = BETA1 * m[k] + (1.0 - BETA1) * grad[k];
            v[k] = BETA2 * v[k] + (1.0 - BETA2) * grad[k] * grad[k];
            let mh = m[k] / (1.0 - b1t);
            let vh = v[k] / (1.0 - b2t);
            x[k] -= RATE * mh / (vh.sqrt() + ADAM_EPS);
        }
        if a > 0 {
            ms = BETA1 * ms + (1.0 - BETA1) * gsig;
            vs = BETA2 * vs + (1.0 - BETA2) * gsig * gsig;
            sigma -= RATE * (ms / (1.0 - b1t)) / ((vs / (1.0 - b2t)).sqrt() + ADAM_EPS);
        }
        t += 1;
    }
}

/// PR-SIG-2's raw lines for any edge file: PR-SIG-1's spaces, seeds, held-out
/// pairs and initial points, each fit run by [`fit_until`].
pub fn fits_until_of(bytes: &[u8], ceiling: usize) -> Result<String, SigFail> {
    let sha_hex = sha256_hex(bytes);
    let graph = parse_edge_file(bytes).map_err(SigFail::Graph)?;
    let comp = largest_component(&graph).map_err(SigFail::Graph)?;
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    let pairs = Pairs::of(&comp);
    let mut out = String::new();
    let _ = writeln!(out, "om-bench sig raw 2");
    let _ = writeln!(out, "edge_file_sha256 {sha_hex}");
    let _ = writeln!(out, "component_nodes {}", comp.n);
    let _ = writeln!(out, "pairs {}", pairs.len());
    let _ = writeln!(
        out,
        "dim {TOTAL_DIM} window {STOP_WINDOW} bound {CONVERGED_REL} abs {STOP_ABS} floor {STEPS} ceiling {ceiling} rate {RATE}"
    );
    for r in 1..=SEEDS {
        let (held, init) =
            draw_split_and_init(fit_seed(&digest, r), pairs.len(), comp.n, TOTAL_DIM);
        let held_n = held.iter().filter(|h| **h).count();
        for a in SPLITS {
            let (x, sigma, loss, steps, ok) =
                fit_until(&pairs, &held, &init, TOTAL_DIM, a, ceiling);
            let d = mean_distortion(&x, sigma, a, TOTAL_DIM, &pairs, &held, true);
            let _ = writeln!(
                out,
                "fit a {a} r {r} held_out_pairs {held_n} steps {steps} converged {} loss {loss} sigma {sigma} d_held {d}",
                u8::from(ok)
            );
        }
    }
    Ok(out)
}

/// `sig run`: read the edge file, fit, write `raw.txt` into `out_dir`.
pub fn run_file(edges: &Path, out_dir: &Path) -> Result<(), SigFail> {
    let bytes = fs::read(edges).map_err(SigFail::Io)?;
    let raw = run_bytes(&bytes)?;
    fs::create_dir_all(out_dir).map_err(SigFail::Io)?;
    fs::write(out_dir.join("raw.txt"), raw).map_err(SigFail::Io)
}

/// Why a fit command or its reader (`sig`, `dim`) refused. The name is the
/// cause.
#[derive(Debug)]
pub enum SigFail {
    /// The edge file is not the one the block names.
    WrongGraph {
        found: String,
    },
    Graph(Refuse),
    /// The raw lines are not the layout `sig run` or `dim run` writes.
    Malformed(String),
    /// A split does not have exactly five fits, or a split outside the five.
    FitCount {
        a: usize,
        found: usize,
    },
    Io(io::Error),
}

impl std::fmt::Display for SigFail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SigFail::WrongGraph { found } => write!(
                f,
                "edge file sha256 {found} is not the graph PR-SIG-1 names ({SIG_EDGE_SHA256})"
            ),
            SigFail::Graph(e) => write!(f, "sig: {e}"),
            SigFail::Malformed(d) => write!(f, "malformed sig raw lines: {d}"),
            SigFail::FitCount { a, found } => {
                write!(
                    f,
                    "split a {a} has {found} fits, PR-SIG-1 wants exactly {SEEDS}"
                )
            }
            SigFail::Io(e) => write!(f, "sig: {e}"),
        }
    }
}

impl std::error::Error for SigFail {}

/// Parse the raw lines `sig run` writes.
pub fn parse_raw(text: &str) -> Result<Vec<FitRecord>, SigFail> {
    let mut lines = text.lines();
    if lines.next() != Some("om-bench sig raw 1") {
        return Err(SigFail::Malformed(
            "first line is not `om-bench sig raw 1`".into(),
        ));
    }
    let sha_line = lines
        .next()
        .ok_or_else(|| SigFail::Malformed("no edge_file_sha256 line".into()))?;
    match sha_line.strip_prefix("edge_file_sha256 ") {
        Some(s) if s == SIG_EDGE_SHA256 => {}
        Some(s) => {
            return Err(SigFail::WrongGraph {
                found: s.to_string(),
            })
        }
        None => {
            return Err(SigFail::Malformed(
                "second line is not edge_file_sha256".into(),
            ))
        }
    }
    let mut fits = Vec::new();
    for line in lines {
        let Some(rest) = line.strip_prefix("fit ") else {
            continue;
        };
        let t: Vec<&str> = rest.split(' ').collect();
        let want_keys = [
            "a",
            "r",
            "held_out_pairs",
            "loss_3600",
            "loss_4000",
            "sigma",
            "d_held",
        ];
        if t.len() != 14 || (0..7).any(|k| t[2 * k] != want_keys[k]) {
            return Err(SigFail::Malformed(format!("fit line `{line}`")));
        }
        let pf = |s: &str| -> Result<f64, SigFail> {
            s.parse::<f64>()
                .map_err(|_| SigFail::Malformed(format!("number `{s}` in `{line}`")))
        };
        let pu = |s: &str| -> Result<u64, SigFail> {
            s.parse::<u64>()
                .map_err(|_| SigFail::Malformed(format!("integer `{s}` in `{line}`")))
        };
        fits.push(FitRecord {
            a: pu(t[1])? as usize,
            r: pu(t[3])?,
            held_out_pairs: pu(t[5])? as usize,
            loss_check: pf(t[7])?,
            loss_final: pf(t[9])?,
            sigma: pf(t[11])?,
            d_held: pf(t[13])?,
        });
    }
    Ok(fits)
}

/// The block's reading of a set of fits, as printed lines.
pub fn read_fits(fits: &[FitRecord]) -> Result<String, SigFail> {
    for f in fits {
        if !SPLITS.contains(&f.a) {
            return Err(SigFail::FitCount { a: f.a, found: 1 });
        }
        if !f.d_held.is_finite() {
            return Err(SigFail::Malformed(format!(
                "a {} r {} d_held is not finite",
                f.a, f.r
            )));
        }
    }
    // D(a, r) for r = 1..=5, exactly once each.
    let mut table = [[f64::NAN; SEEDS as usize]; SPLITS.len()];
    for (si, a) in SPLITS.iter().enumerate() {
        let of: Vec<&FitRecord> = fits.iter().filter(|f| f.a == *a).collect();
        if of.len() != SEEDS as usize {
            return Err(SigFail::FitCount {
                a: *a,
                found: of.len(),
            });
        }
        for f in of {
            if f.r < 1 || f.r > SEEDS || !table[si][(f.r - 1) as usize].is_nan() {
                return Err(SigFail::FitCount {
                    a: *a,
                    found: SEEDS as usize + 1,
                });
            }
            table[si][(f.r - 1) as usize] = f.d_held;
        }
    }
    let mean = |si: usize| table[si].iter().sum::<f64>() / SEEDS as f64;
    let mut out = String::new();
    let mut best = 0usize;
    for si in 0..SPLITS.len() {
        let a = SPLITS[si];
        let nc = fits.iter().filter(|f| f.a == a && !f.converged()).count();
        let _ = writeln!(
            out,
            "split a {a} flat {} mean_d_held {} fits {SEEDS} not_converged {nc}",
            TOTAL_DIM - a,
            mean(si)
        );
        if mean(si) < mean(best) {
            best = si;
        }
    }
    let margins = |c: usize| -> (f64, f64) {
        let ms: Vec<f64> = (0..SEEDS as usize)
            .map(|r| table[c][r] - table[best][r])
            .collect();
        (
            ms.iter().copied().fold(f64::INFINITY, f64::min),
            ms.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        )
    };
    let a_best = SPLITS[best];
    let flat = 0usize;
    let hyp = SPLITS.len() - 1;
    let _ = writeln!(out, "best a {a_best} flat {}", TOTAL_DIM - a_best);
    for c in 0..SPLITS.len() {
        if c == best {
            continue;
        }
        let (lo, hi) = margins(c);
        let _ = writeln!(out, "margin a {} over best min {lo} max {hi}", SPLITS[c]);
    }
    let vs_flat = if best == flat {
        "flat preferred".to_string()
    } else if margins(flat).0 > 0.0 {
        format!("a {a_best} preferred to flat")
    } else {
        "no preference".to_string()
    };
    let _ = writeln!(out, "vs_flat {vs_flat}");
    let mixed = best != flat && best != hyp;
    let bet = if mixed && margins(flat).0 > 0.0 && margins(hyp).0 > 0.0 {
        "HOLDS"
    } else if !mixed
        && (0..SPLITS.len())
            .filter(|c| *c != best)
            .all(|c| margins(c).0 > 0.0)
    {
        "FAILS"
    } else {
        "NO-PREFERENCE"
    };
    let _ = writeln!(out, "owner_bet mixed_curvature {bet}");
    let nc_best = fits
        .iter()
        .filter(|f| f.a == a_best && !f.converged())
        .count();
    if nc_best > 0 {
        let _ = writeln!(out, "note best split has {nc_best} not-converged fits");
    }
    let _ = writeln!(
        out,
        "scope one K-CODE graph (elle-worker); not K-MIND, not retrieval, not the transformer; a distortion is not a quality score"
    );
    Ok(out)
}

/// `sig read`: parse `raw.txt` in `dir` and print the reading.
pub fn read_dir(dir: &Path) -> Result<String, SigFail> {
    let text = fs::read_to_string(dir.join("raw.txt")).map_err(SigFail::Io)?;
    read_fits(&parse_raw(&text)?)
}
