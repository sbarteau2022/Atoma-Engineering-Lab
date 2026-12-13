//! Typed context trie (L1) and its H3 x T2 cone geometry (L3). PROPOSED.
//! Design: docs/RT_CONTEXT_TRIE_DESIGN.md. Preregistration (frozen 1.0.0):
//! docs/RT_CONTEXT_TRIE_PLACEMENT_PREREGISTRATION.md.
//!
//! Nodes never authorize byte reuse (that is the page chain, L0); they give
//! the policy a typed, hierarchical view of what is cached. Identity:
//! `n = SHA256(parent or 0^32 || "rt-node-v1" || kind || len(salt) || salt || tokens)`.
//! Geometry (`rt-ctx-trie-cones-v1`), computed online from the parent only:
//! radius `R (1 - exp(-d/lambda))`, cone half-angle pi (root), pi/4 (depth 1),
//! then `max(kappa * parent, theta_min)`, child axis rotated from the parent
//! axis by `(theta_p - theta_c) * sqrt(h1)` toward azimuth `2 pi h2`.

use crate::cordic::q32_31::{self, LorentzVector, Q32_31};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::ops::Range;

pub const GEOMETRY_VERSION: &str = "rt-ctx-trie-cones-v1";
pub const R_MAX: f64 = 10.0;
pub const LAMBDA: f64 = 8.0;
pub const KAPPA: f64 = 0.7;
pub const THETA_MIN: f64 = 1e-6;
pub const THETA_DEPTH1: f64 = std::f64::consts::FRAC_PI_4;
/// Deepest node depth at which `cosh(radius(d))` is still strictly greater
/// than at `d - 1` in f64; deeper nodes share the rim radius (measured by the
/// `floor_behaviour_is_as_documented` test).
pub const STRICT_DEPTH_LIMIT: u32 = 157;

pub type NodeHash = [u8; 32];

/// Closed set of node kinds (v1). Adding one requires a preregistration amendment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NodeKind {
    System,
    ToolSchema,
    Document,
    UserTurn,
    AssistantTurn,
    ToolCall,
    ToolResult,
    Code,
    MediaRef,
    Span,
}

impl NodeKind {
    pub const ALL: [NodeKind; 10] = [
        NodeKind::System,
        NodeKind::ToolSchema,
        NodeKind::Document,
        NodeKind::UserTurn,
        NodeKind::AssistantTurn,
        NodeKind::ToolCall,
        NodeKind::ToolResult,
        NodeKind::Code,
        NodeKind::MediaRef,
        NodeKind::Span,
    ];

    pub fn index(self) -> u32 {
        Self::ALL.iter().position(|k| *k == self).expect("in ALL") as u32
    }

    pub fn name(self) -> &'static str {
        match self {
            NodeKind::System => "system",
            NodeKind::ToolSchema => "tool_schema",
            NodeKind::Document => "document",
            NodeKind::UserTurn => "user_turn",
            NodeKind::AssistantTurn => "assistant_turn",
            NodeKind::ToolCall => "tool_call",
            NodeKind::ToolResult => "tool_result",
            NodeKind::Code => "code",
            NodeKind::MediaRef => "media_ref",
            NodeKind::Span => "span",
        }
    }

    /// H0t eviction rank (frozen in the preregistration): lower is evicted first.
    pub fn evict_rank(self) -> u32 {
        match self {
            NodeKind::ToolResult => 0,
            NodeKind::AssistantTurn => 1,
            NodeKind::ToolCall => 2,
            NodeKind::Span => 3,
            NodeKind::UserTurn => 4,
            NodeKind::Code => 5,
            NodeKind::Document | NodeKind::MediaRef => 6,
            NodeKind::ToolSchema => 7,
            NodeKind::System => 8,
        }
    }
}

pub fn node_hash(parent: Option<&NodeHash>, kind: NodeKind, salt: &[u8], tokens: &[u32]) -> NodeHash {
    let mut h = Sha256::new();
    h.update(parent.copied().unwrap_or([0u8; 32]));
    h.update(b"rt-node-v1");
    h.update(kind.index().to_le_bytes());
    h.update((salt.len() as u64).to_le_bytes());
    h.update(salt);
    for t in tokens {
        h.update(t.to_le_bytes());
    }
    h.finalize().into()
}

fn frac(h: &NodeHash, i: usize) -> f64 {
    f64::from(u32::from_le_bytes([h[i], h[i + 1], h[i + 2], h[i + 3]])) / 4_294_967_296.0
}

pub fn radius(depth: u32) -> f64 {
    radius_q3231(depth).to_f64()
}

/// Q32.31 radius `min(11, 10 * (1 - exp(-depth / 8)))` using integer CORDIC `exp_neg` (RC1).
pub fn radius_q3231(depth: u32) -> Q32_31 {
    let u = Q32_31::from_i32(depth as i32).div(Q32_31::from_i32(8));
    let one_minus_e = Q32_31::ONE.saturating_sub(q32_31::exp_neg(u));
    let r = Q32_31::from_i32(10).mul(one_minus_e);
    if r.0 > Q32_31::MAX_RADIUS.0 { Q32_31::MAX_RADIUS } else { r }
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalize(a: [f64; 3]) -> [f64; 3] {
    let n = dot(&a, &a).sqrt();
    [a[0] / n, a[1] / n, a[2] / n]
}

fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Angle between unit vectors, accurate for small angles.
pub fn angle(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let c = cross(a, b);
    dot(&c, &c).sqrt().atan2(dot(a, b))
}

/// Rotate unit `u` by `psi` toward azimuth `phi` (around a fixed frame orthogonal to `u`).
fn rotate(u: &[f64; 3], psi: f64, phi: f64) -> [f64; 3] {
    let a = if u[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let d = dot(&a, u);
    let e1 = normalize([a[0] - d * u[0], a[1] - d * u[1], a[2] - d * u[2]]);
    let e2 = cross(u, &e1);
    let (s, c) = psi.sin_cos();
    let (sp, cp) = phi.sin_cos();
    normalize([
        c * u[0] + s * (cp * e1[0] + sp * e2[0]),
        c * u[1] + s * (cp * e1[1] + sp * e2[1]),
        c * u[2] + s * (cp * e1[2] + sp * e2[2]),
    ])
}

/// Minkowski bilinear form <x, y> = -x0 y0 + x1 y1 + x2 y2 + x3 y3.
pub fn minkowski(x: &[f64; 4], y: &[f64; 4]) -> f64 {
    -x[0] * y[0] + x[1] * y[1] + x[2] * y[2] + x[3] * y[3]
}

/// Hyperbolic distance on the hyperboloid model.
pub fn lorentz_distance(x: &[f64; 4], y: &[f64; 4]) -> f64 {
    (-minkowski(x, y)).max(1.0).acosh()
}

/// Exact `i128` Minkowski inner product `x0*y0 - x1*y1 - x2*y2 - x3*y3` (RC1).
/// Monotone with hyperbolic distance; rank directly without `acosh`.
pub fn lorentz_rank_key(x: &LorentzVector, y: &LorentzVector) -> i128 {
    x.inner_product_wide(y)
}

#[derive(Clone, Debug, PartialEq)]
pub struct NodeInfo {
    pub hash: NodeHash,
    pub parent: Option<NodeHash>,
    pub kind: NodeKind,
    pub depth: u32,
    /// Token range of the node within any prompt that contains it.
    pub start: u32,
    pub end: u32,
    pub axis: [f64; 3],
    pub theta: f64,
    pub address: [f64; 4],
    pub t2: [f64; 2],
    pub address_q3231: LorentzVector,
    pub t2_pi_q3231: [Q32_31; 2],
}

/// What a restart needs to rebuild a node exactly (the tokens re-derive the hash).
#[derive(Clone, Debug, PartialEq)]
pub struct NodeRecord {
    pub parent: Option<NodeHash>,
    pub kind: NodeKind,
    pub start: u32,
    pub salt: Vec<u8>,
    pub tokens: Vec<u32>,
    pub hash: NodeHash,
}

fn child_geometry(parent: Option<&NodeInfo>, kind: NodeKind, hash: &NodeHash) -> (u32, [f64; 3], f64, LorentzVector, [Q32_31; 2]) {
    let (h1, h2, h3) = (frac(hash, 0), frac(hash, 4), frac(hash, 8));
    let tau = std::f64::consts::TAU;
    let (depth, axis, theta) = match parent {
        None => {
            // Depth 1: axis uniform on S^2 via pi-unit circular CORDIC, cone pi/4.
            let z = 1.0 - 2.0 * h1;
            let s = (1.0 - z * z).max(0.0).sqrt();
            let (sp, cp) = q32_31::sin_cos_pi(Q32_31::from_f64(2.0 * h2));
            (1, normalize([s * cp.to_f64(), s * sp.to_f64(), z]), THETA_DEPTH1)
        }
        Some(p) => {
            let theta = (KAPPA * p.theta).max(THETA_MIN);
            let psi = (p.theta - theta).max(0.0) * h1.sqrt();
            (p.depth + 1, rotate(&p.axis, psi, tau * h2), theta)
        }
    };
    let r_q = radius_q3231(depth);
    let axis_q = [Q32_31::from_f64(axis[0]), Q32_31::from_f64(axis[1]), Q32_31::from_f64(axis[2])];
    let addr_q = LorentzVector::from_radial(r_q, axis_q);
    let t2_pi_q = [
        Q32_31::from_f64(2.0 * (f64::from(kind.index()) + 0.5) / NodeKind::ALL.len() as f64),
        Q32_31::from_f64(2.0 * h3),
    ];
    (depth, axis, theta, addr_q, t2_pi_q)
}

/// L1 typed trie: nodes by hash, plus each node's record for restart.
#[derive(Clone, Debug, Default)]
pub struct ContextTrie {
    nodes: BTreeMap<NodeHash, NodeInfo>,
    records: BTreeMap<NodeHash, NodeRecord>,
}

impl ContextTrie {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn get(&self, h: &NodeHash) -> Option<&NodeInfo> {
        self.nodes.get(h)
    }

    pub fn nodes(&self) -> impl Iterator<Item = &NodeInfo> {
        self.nodes.values()
    }

    /// Insert (or find) the node path of one prompt. `spans` must be
    /// non-empty, start at 0, be contiguous and stay inside `tokens`; an empty
    /// list means one `Span` node over the whole prompt. Returns the path.
    pub fn insert_path(&mut self, spans: &[(NodeKind, Range<u32>)], tokens: &[u32], salt: &[u8]) -> Result<Vec<NodeHash>, String> {
        let whole;
        let spans = if spans.is_empty() {
            whole = [(NodeKind::Span, 0..tokens.len() as u32)];
            &whole[..]
        } else {
            spans
        };
        let mut at = 0u32;
        for (_, r) in spans {
            if r.start != at || r.end <= r.start || r.end as usize > tokens.len() {
                return Err(format!("spans must be contiguous, non-empty and inside the prompt (at {at}, got {r:?})"));
            }
            at = r.end;
        }
        let mut path = Vec::with_capacity(spans.len());
        let mut parent: Option<NodeHash> = None;
        for (kind, r) in spans {
            let toks = &tokens[r.start as usize..r.end as usize];
            let h = node_hash(parent.as_ref(), *kind, salt, toks);
            if !self.nodes.contains_key(&h) {
                let p = parent.and_then(|p| self.nodes.get(&p));
                let (depth, axis, theta, addr_q, t2_pi_q) = child_geometry(p, *kind, &h);
                let address = addr_q.to_f64();
                let t2 = [t2_pi_q[0].to_f64() * std::f64::consts::PI, t2_pi_q[1].to_f64() * std::f64::consts::PI];
                self.nodes.insert(
                    h,
                    NodeInfo {
                        hash: h,
                        parent,
                        kind: *kind,
                        depth,
                        start: r.start,
                        end: r.end,
                        axis,
                        theta,
                        address,
                        t2,
                        address_q3231: addr_q,
                        t2_pi_q3231: t2_pi_q,
                    },
                );
                self.records.insert(
                    h,
                    NodeRecord { parent, kind: *kind, start: r.start, salt: salt.to_vec(), tokens: toks.to_vec(), hash: h },
                );
            }
            path.push(h);
            parent = Some(h);
        }
        Ok(path)
    }

    /// Records of every node, parents before children (by depth, then hash).
    pub fn export(&self) -> Vec<NodeRecord> {
        let mut v: Vec<(u32, NodeHash)> = self.nodes.values().map(|n| (n.depth, n.hash)).collect();
        v.sort();
        v.into_iter().map(|(_, h)| self.records[&h].clone()).collect()
    }

    /// Rebuild from records: every hash is recomputed and every address is
    /// recomputed from the parent (addresses are never trusted from storage).
    /// Returns the number of records refused (bad hash or missing parent).
    pub fn import(&mut self, records: &[NodeRecord]) -> usize {
        let mut refused = 0;
        for r in records {
            let h = node_hash(r.parent.as_ref(), r.kind, &r.salt, &r.tokens);
            let parent_ok = r.parent.is_none_or(|p| self.nodes.contains_key(&p));
            if h != r.hash || !parent_ok || r.tokens.is_empty() {
                refused += 1;
                continue;
            }
            if self.nodes.contains_key(&h) {
                continue;
            }
            let p = r.parent.and_then(|p| self.nodes.get(&p));
            let (depth, axis, theta, addr_q, t2_pi_q) = child_geometry(p, r.kind, &h);
            let address = addr_q.to_f64();
            let t2 = [t2_pi_q[0].to_f64() * std::f64::consts::PI, t2_pi_q[1].to_f64() * std::f64::consts::PI];
            let end = r.start + r.tokens.len() as u32;
            self.nodes.insert(h, NodeInfo { hash: h, parent: r.parent, kind: r.kind, depth, start: r.start, end, axis, theta, address, t2, address_q3231: addr_q, t2_pi_q3231: t2_pi_q });
            self.records.insert(h, r.clone());
        }
        refused
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic random tree via splitmix64.
    fn tree(n_paths: usize, seed: u64) -> (ContextTrie, Vec<Vec<NodeHash>>) {
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut t = ContextTrie::new();
        let mut paths = Vec::new();
        for _ in 0..n_paths {
            // Branchy prefix pool: few distinct first spans, deeper divergence.
            let depth = 1 + (next() % 60) as usize;
            let mut tokens = Vec::new();
            let mut spans = Vec::new();
            for d in 0..depth {
                let choices = if d < 3 { 3 } else { 2 };
                let tok = (next() % choices) as u32 + 10 * d as u32;
                let start = tokens.len() as u32;
                tokens.push(tok);
                spans.push((NodeKind::ALL[(next() % 10) as usize], start..start + 1));
            }
            // Kinds randomize identity too, so make kinds a function of the prefix:
            for (i, sp) in spans.iter_mut().enumerate() {
                sp.0 = NodeKind::ALL[(tokens[i] as usize) % 10];
            }
            paths.push(t.insert_path(&spans, &tokens, b"s").unwrap());
        }
        (t, paths)
    }

    fn on_hyperboloid(x: &[f64; 4]) -> bool {
        (minkowski(x, x) + 1.0).abs() <= 1e-9 * x[0] * x[0] && x[0] > 0.0
    }

    #[test]
    fn identity_is_a_typed_chain() {
        let mut t = ContextTrie::new();
        let toks = [1, 2, 3, 4, 5];
        let a = t.insert_path(&[(NodeKind::System, 0..2), (NodeKind::UserTurn, 2..5)], &toks, b"x").unwrap();
        let b = t.insert_path(&[(NodeKind::System, 0..2), (NodeKind::Document, 2..5)], &toks, b"x").unwrap();
        assert_eq!(a[0], b[0], "shared typed prefix is one node");
        assert_ne!(a[1], b[1], "kind is part of identity");
        let c = t.insert_path(&[(NodeKind::System, 0..2), (NodeKind::UserTurn, 2..5)], &toks, b"y").unwrap();
        assert_ne!(a[0], c[0], "salt is part of identity");
        assert_eq!(t.len(), 5);
        assert_eq!(t.get(&a[1]).unwrap().parent, Some(a[0]));
        assert!(t.insert_path(&[(NodeKind::System, 1..2)], &toks, b"x").is_err(), "must start at 0");
        assert!(t.insert_path(&[(NodeKind::System, 0..2), (NodeKind::Span, 3..4)], &toks, b"x").is_err(), "gap");
        assert!(t.insert_path(&[(NodeKind::System, 0..6)], &toks, b"x").is_err(), "past the prompt");
        let whole = t.insert_path(&[], &toks, b"x").unwrap();
        assert_eq!(t.get(&whole[0]).unwrap().kind, NodeKind::Span);
    }

    /// S-G4 structural part: hyperboloid, ancestor radius order, subtree containment.
    #[test]
    fn geometry_invariants_hold_on_a_deep_branchy_tree() {
        let (t, paths) = tree(400, 11);
        let mut checked = 0u64;
        for path in &paths {
            for (i, h) in path.iter().enumerate() {
                let n = t.get(h).unwrap();
                assert!(on_hyperboloid(&n.address), "depth {}", n.depth);
                assert_eq!(n.depth as usize, i + 1);
                assert!(n.t2.iter().all(|p| (0.0..std::f64::consts::TAU).contains(p)));
                for a in &path[..i] {
                    let an = t.get(a).unwrap();
                    assert!(an.address[0] < n.address[0], "ancestor strictly nearer the centre");
                    let off = angle(&an.axis, &n.axis) + n.theta;
                    assert!(off <= an.theta + 1e-9, "cone of depth {} escapes ancestor depth {}: {off} > {}", n.depth, an.depth, an.theta);
                    checked += 1;
                }
            }
        }
        assert!(checked > 10_000);
    }

    #[test]
    fn floor_behaviour_is_as_documented() {
        let mut theta = THETA_DEPTH1;
        let mut d = 1;
        while theta > THETA_MIN {
            theta = (KAPPA * theta).max(THETA_MIN);
            d += 1;
        }
        assert_eq!(d, 40, "floor reached at depth 40 (design: 'about 39 levels')");
        // Strict radial order (on the Lorentz time component, which is what the
        // distance uses) holds up to STRICT_DEPTH_LIMIT, then f64 saturates.
        let first_flat = (1..2000u32).find(|&d| radius(d + 1).cosh() <= radius(d).cosh()).unwrap();
        assert_eq!(first_flat, STRICT_DEPTH_LIMIT + 1, "documented limit");
        assert!(radius(5000) <= R_MAX && radius(5000).cosh().is_finite());
        assert!(lorentz_distance(&[1.0, 0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0]) == 0.0);
    }

    #[test]
    fn export_import_rebuilds_exactly_and_refuses_tampering() {
        let (t, _) = tree(120, 5);
        let recs = t.export();
        let mut u = ContextTrie::new();
        assert_eq!(u.import(&recs), 0);
        assert_eq!(u.len(), t.len());
        for n in t.nodes() {
            assert_eq!(u.get(&n.hash), Some(n), "identical node incl. address");
        }
        let mut bad = recs.clone();
        bad[0].tokens[0] ^= 1;
        let mut w = ContextTrie::new();
        assert!(w.import(&bad) >= 1, "tampered root and its now-orphaned descendants are refused");
        assert!(w.len() < t.len());
    }

    #[test]
    fn distance_tracks_tree_distance() {
        // Sanity form of the S-G4 rho gate on one tree (the gate itself runs on dev traces).
        let (t, _) = tree(300, 3);
        let nodes: Vec<&NodeInfo> = t.nodes().collect();
        let depth_of = |h: &NodeHash| t.get(h).unwrap().depth;
        let ancestors = |mut h: NodeHash| {
            let mut v = vec![h];
            while let Some(p) = t.get(&h).unwrap().parent {
                v.push(p);
                h = p;
            }
            v
        };
        let tree_dist = |a: &NodeHash, b: &NodeHash| {
            let aa = ancestors(*a);
            let bb = ancestors(*b);
            let lca_depth = aa.iter().filter(|x| bb.contains(x)).map(depth_of).max().unwrap_or(0);
            (depth_of(a) + depth_of(b) - 2 * lca_depth) as f64
        };
        let mut pairs = Vec::new();
        let mut k = 1u64;
        for _ in 0..3000 {
            k = k.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let i = (k >> 33) as usize % nodes.len();
            k = k.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let j = (k >> 33) as usize % nodes.len();
            if i != j {
                pairs.push((tree_dist(&nodes[i].hash, &nodes[j].hash), lorentz_distance(&nodes[i].address, &nodes[j].address)));
            }
        }
        let rho = spearman(&pairs);
        assert!(rho > 0.5, "rho {rho}");
    }

    pub(crate) fn spearman(pairs: &[(f64, f64)]) -> f64 {
        fn ranks(v: &[f64]) -> Vec<f64> {
            let mut idx: Vec<usize> = (0..v.len()).collect();
            idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
            let mut r = vec![0.0; v.len()];
            let mut i = 0;
            while i < idx.len() {
                let mut j = i;
                while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
                    j += 1;
                }
                let avg = (i + j) as f64 / 2.0;
                for &k in &idx[i..=j] {
                    r[k] = avg;
                }
                i = j + 1;
            }
            r
        }
        let a: Vec<f64> = pairs.iter().map(|p| p.0).collect();
        let b: Vec<f64> = pairs.iter().map(|p| p.1).collect();
        let (ra, rb) = (ranks(&a), ranks(&b));
        let n = ra.len() as f64;
        let (ma, mb) = (ra.iter().sum::<f64>() / n, rb.iter().sum::<f64>() / n);
        let cov: f64 = ra.iter().zip(&rb).map(|(x, y)| (x - ma) * (y - mb)).sum();
        let va: f64 = ra.iter().map(|x| (x - ma).powi(2)).sum();
        let vb: f64 = rb.iter().map(|y| (y - mb).powi(2)).sum();
        cov / (va * vb).sqrt()
    }
}
