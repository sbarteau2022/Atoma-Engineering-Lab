//! Page eviction / placement policies (scheduler side). Evidence label: PROPOSED.
//!
//! Policies decide which refcount-0 pages leave device memory and whether a
//! victim is spilled to a host slot (`Placement::Host`) or dropped
//! (`Placement::Drop`). They never change what is reusable: reuse is
//! exact-prefix only (see `pages.rs`). Only pages with a block hash can be
//! found again by a later prefix lookup, so only those are worth spilling.
//!
//! Arms (for a later preregistered one-variable A/B; no results exist):
//! - H0 `LruPolicy`: least-recently-used first.
//! - H1 `HyperbolicPolicy`: EXPERIMENTAL and UNQUALIFIED. Places each page at a
//!   radius in the Poincaré ball and evicts from the boundary inward. It is a
//!   candidate arm pending its own preregistered A/B against H0; nothing here
//!   claims it performs better.
//!
//! Both policies are deterministic: the same calls give the same victims.

use super::abi;
use super::ctx_trie;
use super::pages;
use crate::cordic::q32_31::{LorentzVector, Q32_31};
use std::cmp::Ordering;
use std::collections::HashMap;

/// What the scheduler knows about one eviction candidate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageMeta {
    pub page: abi::rt_page_ref,
    /// Block hash when the page holds a registered full block.
    pub hash: Option<pages::BlockHash>,
    /// Scheduler tick of the last access known to the caller.
    pub last_access: u64,
    /// Number of prefix-cache hits on this page.
    pub hits: u64,
    /// Block position within its prefix (0 = first block).
    pub prefix_depth: u32,
    /// Typed context node owning the block's last token (None: untyped tail).
    pub node: Option<ctx_trie::NodeHash>,
    pub kind: Option<ctx_trie::NodeKind>,
}

/// Typed-trie context for placement (docs/RT_CONTEXT_TRIE_DESIGN.md).
pub struct PlacementCtx<'a> {
    /// Addresses of the active frontier (tail nodes of running and waiting requests).
    pub frontier: &'a [[f64; 4]],
    pub trie: &'a ctx_trie::ContextTrie,
}

/// Where an evicted page goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Placement {
    /// Spill to a host slot (`rt_page_spill`); restorable later.
    Host,
    /// Free outright (`rt_page_free`).
    Drop,
}

/// A page eviction policy. Implementations must be deterministic.
pub trait PagePolicy: Send {
    fn name(&self) -> &'static str;
    /// Record an access to `page` at scheduler tick `tick`.
    fn on_access(&mut self, page: abi::rt_page_ref, tick: u64);
    /// Pick up to `need` victims among `candidates` (all refcount 0), in
    /// eviction order. Returns all candidates when `need >= candidates.len()`.
    fn choose_victims(&mut self, need: usize, candidates: &[PageMeta]) -> Vec<(abi::rt_page_ref, Placement)>;
    /// Context-aware entry point the scheduler calls. Policies that ignore the
    /// typed trie keep the default, which is exactly `choose_victims`.
    fn choose_victims_ctx(
        &mut self,
        need: usize,
        candidates: &[PageMeta],
        _ctx: &PlacementCtx<'_>,
    ) -> Vec<(abi::rt_page_ref, Placement)> {
        self.choose_victims(need, candidates)
    }
}

/// Deterministic tie-break: page index, then generation.
fn page_order(a: &abi::rt_page_ref, b: &abi::rt_page_ref) -> Ordering {
    (a.index, a.generation).cmp(&(b.index, b.generation))
}

/// Arm H0: least-recently-used eviction.
#[derive(Clone, Debug, Default)]
pub struct LruPolicy {
    last: HashMap<abi::rt_page_ref, u64>,
}

impl LruPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    /// Tick recorded by `on_access`, else the candidate's `last_access`.
    fn last_access(&self, m: &PageMeta) -> u64 {
        self.last.get(&m.page).copied().unwrap_or(m.last_access)
    }
}

impl PagePolicy for LruPolicy {
    fn name(&self) -> &'static str {
        "lru"
    }

    fn on_access(&mut self, page: abi::rt_page_ref, tick: u64) {
        let t = self.last.entry(page).or_insert(tick);
        *t = (*t).max(tick);
    }

    /// Oldest first; ties by page index. `Host` when the page has a hash.
    /// Victims are dropped from the access table (their refs go stale).
    fn choose_victims(&mut self, need: usize, candidates: &[PageMeta]) -> Vec<(abi::rt_page_ref, Placement)> {
        let mut ranked: Vec<(u64, &PageMeta)> = candidates.iter().map(|m| (self.last_access(m), m)).collect();
        ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| page_order(&a.1.page, &b.1.page)));
        let out: Vec<(abi::rt_page_ref, Placement)> = ranked
            .into_iter()
            .take(need)
            .map(|(_, m)| (m.page, if m.hash.is_some() { Placement::Host } else { Placement::Drop }))
            .collect();
        for (p, _) in &out {
            self.last.remove(p);
        }
        out
    }
}

/// Arm H1 (EXPERIMENTAL, UNQUALIFIED): Poincaré-ball placement.
///
/// For each candidate, with `now` the largest tick seen (via `on_access` or
/// any candidate's last access) and `age = now - last_access`:
///
/// ```text
/// d = max(0, ln(1 + age) - ln(1 + hits)) + 0.1 * prefix_depth
/// r = tanh(d / 2)            // Poincaré radius, in [0, 1)
/// ```
///
/// `d` is the hyperbolic distance from the origin. Recently used, frequently
/// reused, shallow pages sit near the centre; victims are taken from the
/// boundary inward (largest `r` first, ties by page index). A victim is
/// spilled to host when `r < 0.9` and it has a hash, otherwise dropped.
/// Ordering uses `d` (strictly monotone with `r`), so pages whose `tanh`
/// rounds to 1.0 in f64 still order correctly; `r` is clamped below 1.
#[derive(Clone, Debug, Default)]
pub struct HyperbolicPolicy {
    last: HashMap<abi::rt_page_ref, u64>,
    now: u64,
}

/// Radius at or above which a victim is dropped rather than spilled.
const HOST_RADIUS_LIMIT: f64 = 0.9;
/// Weight of prefix depth in the hyperbolic distance.
const DEPTH_WEIGHT: f64 = 0.1;
/// Largest f64 strictly below 1.
const MAX_RADIUS: f64 = 1.0 - f64::EPSILON / 2.0;

impl HyperbolicPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    /// Hyperbolic distance from the origin (see the type doc).
    fn distance(last_access: u64, hits: u64, prefix_depth: u32, now: u64) -> f64 {
        let age = now.saturating_sub(last_access) as f64;
        let recency = (age.ln_1p() - (hits as f64).ln_1p()).max(0.0);
        recency + DEPTH_WEIGHT * f64::from(prefix_depth)
    }

    /// Poincaré radius `tanh(d / 2)`, clamped into `[0, 1)`.
    fn radius(d: f64) -> f64 {
        (d / 2.0).tanh().clamp(0.0, MAX_RADIUS)
    }

    fn last_access(&self, m: &PageMeta) -> u64 {
        self.last.get(&m.page).copied().unwrap_or(m.last_access)
    }
}

impl PagePolicy for HyperbolicPolicy {
    fn name(&self) -> &'static str {
        "hyperbolic"
    }

    fn on_access(&mut self, page: abi::rt_page_ref, tick: u64) {
        let t = self.last.entry(page).or_insert(tick);
        *t = (*t).max(tick);
        self.now = self.now.max(tick);
    }

    fn choose_victims(&mut self, need: usize, candidates: &[PageMeta]) -> Vec<(abi::rt_page_ref, Placement)> {
        for m in candidates {
            self.now = self.now.max(self.last_access(m));
        }
        let now = self.now;
        let mut ranked: Vec<(f64, &PageMeta)> = candidates
            .iter()
            .map(|m| (Self::distance(self.last_access(m), m.hits, m.prefix_depth, now), m))
            .collect();
        // Largest distance (radius) first; ties by page index.
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| page_order(&a.1.page, &b.1.page)));
        let out: Vec<(abi::rt_page_ref, Placement)> = ranked
            .into_iter()
            .take(need)
            .map(|(d, m)| {
                let place = if Self::radius(d) < HOST_RADIUS_LIMIT && m.hash.is_some() {
                    Placement::Host
                } else {
                    Placement::Drop
                };
                (m.page, place)
            })
            .collect();
        for (p, _) in &out {
            self.last.remove(p);
        }
        out
    }
}

/// Arm H0t (docs/RT_CONTEXT_TRIE_PLACEMENT_PREREGISTRATION.md, frozen 1.0.0):
/// typed priority, then H0 order. Rank from `NodeKind::evict_rank` (lower is
/// evicted first); untyped pages rank as `span`. No geometry.
#[derive(Clone, Debug, Default)]
pub struct TypedLruPolicy {
    lru: LruPolicy,
}

impl TypedLruPolicy {
    pub fn new() -> Self {
        Self::default()
    }
}

fn kind_rank(m: &PageMeta) -> u32 {
    m.kind.unwrap_or(ctx_trie::NodeKind::Span).evict_rank()
}

impl PagePolicy for TypedLruPolicy {
    fn name(&self) -> &'static str {
        "typed-lru"
    }

    fn on_access(&mut self, page: abi::rt_page_ref, tick: u64) {
        self.lru.on_access(page, tick);
    }

    fn choose_victims(&mut self, need: usize, candidates: &[PageMeta]) -> Vec<(abi::rt_page_ref, Placement)> {
        let mut ranked: Vec<(u32, u64, &PageMeta)> =
            candidates.iter().map(|m| (kind_rank(m), self.lru.last_access(m), m)).collect();
        ranked.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then_with(|| page_order(&a.2.page, &b.2.page)));
        let out: Vec<(abi::rt_page_ref, Placement)> = ranked
            .into_iter()
            .take(need)
            .map(|(_, _, m)| (m.page, if m.hash.is_some() { Placement::Host } else { Placement::Drop }))
            .collect();
        for (p, _) in &out {
            self.lru.last.remove(p);
        }
        out
    }
}

/// Integer relational storage value `V = P * C` (RC2, `RT_Q3231_BOUNDARY_RECONSIDER.md`).
/// `P` is Q32.31 in `[0, ONE]` with bit-shift idle decay `P >> (idle_ticks / half_life)`.
pub fn relational_value_q3231(p: Q32_31, prefill_tokens_at_risk: u64, idle_ticks: u64, half_life: u64) -> i128 {
    let p_clamped = p.0.clamp(0, Q32_31::ONE.0);
    let decayed = if half_life > 0 {
        let shift = (idle_ticks / half_life).min(63) as u32;
        p_clamped >> shift
    } else {
        p_clamped
    };
    (decayed as i128) * (prefill_tokens_at_risk as i128)
}

/// Arm H1 (frozen 1.0.0): evict the leaf whose typed node is farthest, in
/// Lorentz distance (ranked by raw `i128` Minkowski inner product without `acosh`),
/// from the active frontier; with an empty frontier, the farthest from the origin.
/// Ties (and pages without a node, which score `i128::MAX`) fall back to H0 order.
#[derive(Clone, Debug, Default)]
pub struct TrieHyperbolicPolicy {
    lru: LruPolicy,
}

impl TrieHyperbolicPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    /// Raw `i128` rank key of one candidate (larger = farther = evicted earlier).
    pub fn score_q3231(m: &PageMeta, ctx: &PlacementCtx<'_>) -> i128 {
        let Some(n) = m.node.and_then(|h| ctx.trie.get(&h)) else {
            return i128::MAX;
        };
        if ctx.frontier.is_empty() {
            return n.address_q3231.inner_product_wide(&LorentzVector::ORIGIN);
        }
        ctx.frontier
            .iter()
            .map(|f| {
                let fq = LorentzVector([Q32_31::from_f64(f[0]), Q32_31::from_f64(f[1]), Q32_31::from_f64(f[2]), Q32_31::from_f64(f[3])]);
                ctx_trie::lorentz_rank_key(&n.address_q3231, &fq)
            })
            .min()
            .unwrap_or(i128::MAX)
    }

    /// Derived f64 score (kept for callers inspecting scalar values).
    pub fn score(m: &PageMeta, ctx: &PlacementCtx<'_>) -> f64 {
        let Some(n) = m.node.and_then(|h| ctx.trie.get(&h)) else {
            return f64::INFINITY;
        };
        if ctx.frontier.is_empty() {
            return n.address[0].max(1.0).acosh();
        }
        ctx.frontier.iter().map(|f| ctx_trie::lorentz_distance(&n.address, f)).fold(f64::INFINITY, f64::min)
    }
}

impl PagePolicy for TrieHyperbolicPolicy {
    fn name(&self) -> &'static str {
        "trie-hyperbolic"
    }

    fn on_access(&mut self, page: abi::rt_page_ref, tick: u64) {
        self.lru.on_access(page, tick);
    }

    /// Without context there is no geometry: H0 order.
    fn choose_victims(&mut self, need: usize, candidates: &[PageMeta]) -> Vec<(abi::rt_page_ref, Placement)> {
        self.lru.choose_victims(need, candidates)
    }

    fn choose_victims_ctx(
        &mut self,
        need: usize,
        candidates: &[PageMeta],
        ctx: &PlacementCtx<'_>,
    ) -> Vec<(abi::rt_page_ref, Placement)> {
        let mut ranked: Vec<(i128, u64, &PageMeta)> =
            candidates.iter().map(|m| (Self::score_q3231(m, ctx), self.lru.last_access(m), m)).collect();
        ranked.sort_by(|a, b| {
            b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then_with(|| page_order(&a.2.page, &b.2.page))
        });
        let out: Vec<(abi::rt_page_ref, Placement)> = ranked
            .into_iter()
            .take(need)
            .map(|(_, _, m)| (m.page, if m.hash.is_some() { Placement::Host } else { Placement::Drop }))
            .collect();
        for (p, _) in &out {
            self.lru.last.remove(p);
        }
        out
    }
}

/// Active eviction regime selected by [`WorkloadAwarePolicy`] (WAKMan).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkloadRegime {
    /// Low-reuse / streaming traffic: pure LRU recency order.
    Recency,
    /// High-reuse / hot-prefix traffic: S3-FIFO / frequency-weighted order
    /// (zero-hit one-hit wonders evicted first, then lowest hit-value).
    Frequency,
}

/// Configuration for [`WorkloadAwarePolicy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkloadAwareConfig {
    /// Minimum access events in a window before regime evaluation. Default: 16.
    pub window_size: u64,
    /// Reuse percentage `[0..=100]` at or above which `Frequency` regime activates. Default: 25.
    pub frequency_threshold_pct: u64,
}

impl Default for WorkloadAwareConfig {
    fn default() -> Self {
        Self { window_size: 16, frequency_threshold_pct: 25 }
    }
}

/// WAKMan-inspired deterministic workload-aware [`PagePolicy`].
///
/// Observes live `on_access` reuse signals over deterministic windows and
/// adapts between [`WorkloadRegime::Recency`] (LRU) and
/// [`WorkloadRegime::Frequency`] (S3-FIFO / value-weighted: evicts zero-hit
/// pages first by recency, then lowest `(hits, last_access)`).
#[derive(Clone, Debug)]
pub struct WorkloadAwarePolicy {
    cfg: WorkloadAwareConfig,
    last: HashMap<abi::rt_page_ref, u64>,
    seen_hits: HashMap<abi::rt_page_ref, u64>,
    window_accesses: u64,
    window_reuses: u64,
    regime: WorkloadRegime,
}

impl Default for WorkloadAwarePolicy {
    fn default() -> Self {
        Self::new(WorkloadAwareConfig::default())
    }
}

impl WorkloadAwarePolicy {
    pub fn new(cfg: WorkloadAwareConfig) -> Self {
        Self {
            cfg: WorkloadAwareConfig {
                window_size: cfg.window_size.max(1),
                frequency_threshold_pct: cfg.frequency_threshold_pct.min(100),
            },
            last: HashMap::new(),
            seen_hits: HashMap::new(),
            window_accesses: 0,
            window_reuses: 0,
            regime: WorkloadRegime::Recency,
        }
    }

    pub fn regime(&self) -> WorkloadRegime {
        self.regime
    }

    fn last_access(&self, m: &PageMeta) -> u64 {
        self.last.get(&m.page).copied().unwrap_or(m.last_access)
    }

    fn effective_hits(&self, m: &PageMeta) -> u64 {
        m.hits.max(self.seen_hits.get(&m.page).copied().unwrap_or(0))
    }

    fn maybe_adapt(&mut self) {
        if self.window_accesses < self.cfg.window_size {
            return;
        }
        let reuse_pct = (self.window_reuses.saturating_mul(100)) / self.window_accesses;
        self.regime = if reuse_pct >= self.cfg.frequency_threshold_pct {
            WorkloadRegime::Frequency
        } else {
            WorkloadRegime::Recency
        };
        self.window_accesses = 0;
        self.window_reuses = 0;
    }
}

impl PagePolicy for WorkloadAwarePolicy {
    fn name(&self) -> &'static str {
        "wakman"
    }

    fn on_access(&mut self, page: abi::rt_page_ref, tick: u64) {
        let is_reuse = self.last.contains_key(&page);
        let t = self.last.entry(page).or_insert(tick);
        *t = (*t).max(tick);
        if is_reuse {
            *self.seen_hits.entry(page).or_insert(0) += 1;
            self.window_reuses += 1;
        } else {
            self.seen_hits.entry(page).or_insert(0);
        }
        self.window_accesses += 1;
        self.maybe_adapt();
    }

    fn choose_victims(&mut self, need: usize, candidates: &[PageMeta]) -> Vec<(abi::rt_page_ref, Placement)> {
        if need == 0 || candidates.is_empty() {
            return Vec::new();
        }
        let mut ranked: Vec<(u8, u64, u64, &PageMeta)> = candidates
            .iter()
            .map(|m| {
                let last = self.last_access(m);
                let hits = self.effective_hits(m);
                match self.regime {
                    WorkloadRegime::Recency => (0u8, 0u64, last, m),
                    WorkloadRegime::Frequency => {
                        // S3-FIFO / value-weighted: tier 0 (hits == 0) evicted first,
                        // then tier 1 ordered by lowest hits, then oldest last_access.
                        let tier = if hits == 0 { 0u8 } else { 1u8 };
                        (tier, hits, last, m)
                    }
                }
            })
            .collect();
        ranked.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then(a.1.cmp(&b.1))
                .then(a.2.cmp(&b.2))
                .then_with(|| page_order(&a.3.page, &b.3.page))
        });
        let out: Vec<(abi::rt_page_ref, Placement)> = ranked
            .into_iter()
            .take(need)
            .map(|(_, _, _, m)| (m.page, if m.hash.is_some() { Placement::Host } else { Placement::Drop }))
            .collect();
        for (p, _) in &out {
            self.last.remove(p);
            self.seen_hits.remove(p);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pg(index: u32) -> abi::rt_page_ref {
        abi::rt_page_ref { index, generation: 1 }
    }

    fn meta(index: u32, last_access: u64, hits: u64, depth: u32, hashed: bool) -> PageMeta {
        PageMeta {
            page: pg(index),
            hash: if hashed { Some([index as u8; 32]) } else { None },
            last_access,
            hits,
            prefix_depth: depth,
            ..PageMeta::default()
        }
    }

    fn pages_of(v: &[(abi::rt_page_ref, Placement)]) -> Vec<u32> {
        v.iter().map(|(p, _)| p.index).collect()
    }

    fn policies() -> Vec<Box<dyn PagePolicy>> {
        vec![Box::new(LruPolicy::new()), Box::new(HyperbolicPolicy::new())]
    }

    #[test]
    fn lru_orders_oldest_first_with_index_ties() {
        let mut p = LruPolicy::new();
        let c = [meta(4, 10, 0, 0, false), meta(1, 5, 0, 0, false), meta(3, 5, 0, 0, false), meta(2, 7, 0, 0, false)];
        assert_eq!(pages_of(&p.choose_victims(4, &c)), vec![1, 3, 2, 4]);
        assert_eq!(pages_of(&p.choose_victims(2, &c)), vec![1, 3]);
    }

    #[test]
    fn lru_on_access_overrides_meta() {
        let mut p = LruPolicy::new();
        let c = [meta(1, 1, 0, 0, false), meta(2, 5, 0, 0, false)];
        p.on_access(pg(1), 9);
        assert_eq!(pages_of(&p.choose_victims(1, &c)), vec![2]);
    }

    #[test]
    fn lru_placement_by_hash() {
        let mut p = LruPolicy::new();
        let c = [meta(1, 1, 0, 0, true), meta(2, 2, 0, 0, false)];
        assert_eq!(p.choose_victims(2, &c), vec![(pg(1), Placement::Host), (pg(2), Placement::Drop)]);
    }

    #[test]
    fn need_zero_and_need_above_candidates() {
        for mut p in policies() {
            let c = [meta(1, 1, 0, 0, false), meta(2, 2, 0, 0, false)];
            assert!(p.choose_victims(0, &c).is_empty(), "{}", p.name());
            let mut all = pages_of(&p.choose_victims(10, &c));
            all.sort_unstable();
            assert_eq!(all, vec![1, 2], "{}", p.name());
            assert!(p.choose_victims(3, &[]).is_empty(), "{}", p.name());
        }
    }

    #[test]
    fn policies_are_deterministic() {
        let c: Vec<PageMeta> = (0..20).map(|i| meta(i, (i as u64 * 7) % 5, (i as u64 * 3) % 4, i % 3, i % 2 == 0)).collect();
        for _ in 0..3 {
            let (mut a, mut b) = (HyperbolicPolicy::new(), HyperbolicPolicy::new());
            assert_eq!(a.choose_victims(8, &c), b.choose_victims(8, &c));
            let (mut a, mut b) = (LruPolicy::new(), LruPolicy::new());
            assert_eq!(a.choose_victims(8, &c), b.choose_victims(8, &c));
        }
    }

    #[test]
    fn hyperbolic_orders_boundary_first() {
        let mut p = HyperbolicPolicy::new();
        // now = 100. Page 1: old, no hits. Page 2: recent. Page 3: old but heavily reused.
        let c = [meta(2, 99, 0, 0, true), meta(3, 0, 1000, 0, true), meta(1, 0, 0, 0, true), meta(4, 100, 0, 0, true)];
        let v = p.choose_victims(4, &c);
        assert_eq!(pages_of(&v)[0], 1);
        // Pages 3 and 4 both have d = 0 (centre): tie broken by index.
        assert_eq!(pages_of(&v), vec![1, 2, 3, 4]);
    }

    #[test]
    fn hyperbolic_ties_by_index_and_depth_breaks_ties() {
        let mut p = HyperbolicPolicy::new();
        let c = [meta(5, 10, 0, 0, false), meta(3, 10, 0, 0, false), meta(4, 10, 0, 2, false)];
        assert_eq!(pages_of(&p.choose_victims(3, &c)), vec![4, 3, 5]);
    }

    #[test]
    fn hyperbolic_placement_threshold() {
        let mut p = HyperbolicPolicy::new();
        p.on_access(pg(99), 1_000_000);
        // Near centre with hash -> Host; far out -> Drop; no hash -> Drop.
        let c = [meta(1, 1_000_000, 0, 0, true), meta(2, 0, 0, 0, true), meta(3, 1_000_000, 0, 0, false)];
        let v = p.choose_victims(3, &c);
        assert_eq!(v, vec![(pg(2), Placement::Drop), (pg(1), Placement::Host), (pg(3), Placement::Drop)]);
    }

    #[test]
    fn radius_monotonic_in_age_and_hits() {
        let now = 10_000;
        let mut prev = -1.0;
        for age in [0u64, 1, 2, 5, 10, 100, 1000, 10_000] {
            let r = HyperbolicPolicy::radius(HyperbolicPolicy::distance(now - age, 3, 0, now));
            assert!(r >= prev, "age {age}");
            prev = r;
        }
        let mut prev = 2.0;
        for hits in [0u64, 1, 2, 5, 10, 100, 1000] {
            let r = HyperbolicPolicy::radius(HyperbolicPolicy::distance(0, hits, 0, now));
            assert!(r <= prev, "hits {hits}");
            prev = r;
        }
        // Strict where the recency term is positive.
        let r0 = HyperbolicPolicy::radius(HyperbolicPolicy::distance(0, 0, 0, 100));
        let r1 = HyperbolicPolicy::radius(HyperbolicPolicy::distance(0, 0, 0, 200));
        let r2 = HyperbolicPolicy::radius(HyperbolicPolicy::distance(0, 5, 0, 200));
        assert!(r0 < r1 && r2 < r1);
    }

    #[test]
    fn radius_always_in_unit_interval() {
        for &(last, hits, depth, now) in &[
            (0u64, 0u64, 0u32, 0u64),
            (0, u64::MAX, 0, u64::MAX),
            (0, 0, u32::MAX, u64::MAX),
            (u64::MAX, 0, 0, 0),
            (5, 0, 1000, 10),
        ] {
            let d = HyperbolicPolicy::distance(last, hits, depth, now);
            assert!(d >= 0.0 && d.is_finite());
            let r = HyperbolicPolicy::radius(d);
            assert!((0.0..1.0).contains(&r), "r = {r}");
        }
    }

    #[test]
    fn typed_lru_ranks_kinds_then_age() {
        use ctx_trie::NodeKind;
        let mk = |i: u32, t: u64, k: NodeKind| PageMeta { kind: Some(k), ..meta(i, t, 0, 0, true) };
        let mut p = TypedLruPolicy::new();
        let c = [mk(1, 1, NodeKind::System), mk(2, 9, NodeKind::ToolResult), mk(3, 5, NodeKind::ToolResult), mk(4, 0, NodeKind::Document)];
        assert_eq!(pages_of(&p.choose_victims(4, &c)), vec![3, 2, 4, 1]);
        let untyped = [PageMeta { kind: None, ..meta(7, 0, 0, 0, true) }, mk(8, 0, NodeKind::UserTurn)];
        assert_eq!(pages_of(&p.choose_victims(1, &untyped)), vec![7], "untyped ranks as span (3) < user_turn (4)");
    }

    #[test]
    fn trie_hyperbolic_evicts_farthest_from_frontier() {
        use ctx_trie::{ContextTrie, NodeKind};
        let mut t = ContextTrie::new();
        let a = t.insert_path(&[(NodeKind::System, 0..1), (NodeKind::UserTurn, 1..2)], &[1, 2], b"s").unwrap();
        let b = t.insert_path(&[(NodeKind::System, 0..1), (NodeKind::UserTurn, 1..2)], &[9, 3], b"s").unwrap();
        // frontier = a's tail; a's system node is closer to it than b's tail.
        let frontier = [t.get(&a[1]).unwrap().address];
        let ctx = PlacementCtx { frontier: &frontier, trie: &t };
        let m = |i: u32, n: ctx_trie::NodeHash| PageMeta { node: Some(n), kind: t.get(&n).map(|x| x.kind), ..meta(i, 0, 0, 0, true) };
        let cands = [m(1, a[0]), m(2, b[1]), m(3, a[1])];
        let mut p = TrieHyperbolicPolicy::new();
        assert_eq!(pages_of(&p.choose_victims_ctx(3, &cands, &ctx)), vec![2, 1, 3]);
        // Empty frontier: farthest from the origin first (deeper first).
        let ctx0 = PlacementCtx { frontier: &[], trie: &t };
        let v = pages_of(&p.choose_victims_ctx(3, &cands, &ctx0));
        assert_eq!(v[2], 1, "the depth-1 node is nearest the origin");
        // Pages without a node go first; without context the policy is H0.
        let none = [PageMeta { node: None, ..meta(5, 9, 0, 0, true) }, m(6, a[1])];
        assert_eq!(pages_of(&p.choose_victims_ctx(1, &none, &ctx)), vec![5]);
        assert_eq!(pages_of(&p.choose_victims(2, &[meta(1, 5, 0, 0, true), meta(2, 1, 0, 0, true)])), vec![2, 1]);
    }

    #[test]
    fn wakman_adapts_between_recency_and_frequency_deterministically() {
        let mut p = WorkloadAwarePolicy::new(WorkloadAwareConfig {
            window_size: 4,
            frequency_threshold_pct: 50,
        });
        assert_eq!(p.regime(), WorkloadRegime::Recency);
        // Low-reuse window: 4 distinct pages -> stays in Recency (LRU).
        for i in 1..=4 {
            p.on_access(pg(i), i as u64);
        }
        assert_eq!(p.regime(), WorkloadRegime::Recency);
        let c_lru = [
            meta(1, 1, 10, 0, true),
            meta(2, 2, 0, 0, true),
            meta(3, 3, 0, 0, false),
        ];
        assert_eq!(
            p.choose_victims(3, &c_lru),
            vec![(pg(1), Placement::Host), (pg(2), Placement::Host), (pg(3), Placement::Drop)]
        );

        // High-reuse window: repeat accesses on page 10 and 11 -> switches to Frequency.
        p.on_access(pg(10), 10);
        p.on_access(pg(11), 11);
        p.on_access(pg(10), 12);
        p.on_access(pg(11), 13);
        assert_eq!(p.regime(), WorkloadRegime::Frequency);

        // In Frequency regime, zero-hit one-hit wonder (pg 20, newer) is evicted before
        // older reused pages (pg 10 with hits, pg 11 with more hits).
        let c_freq = [
            meta(10, 12, 2, 0, true),
            meta(11, 13, 5, 0, true),
            meta(20, 20, 0, 0, true),
        ];
        assert_eq!(pages_of(&p.choose_victims(3, &c_freq)), vec![20, 10, 11]);

        // Subsequent streaming window switches back to Recency.
        for i in 30..34 {
            p.on_access(pg(i), i as u64);
        }
        assert_eq!(p.regime(), WorkloadRegime::Recency);
    }
}
