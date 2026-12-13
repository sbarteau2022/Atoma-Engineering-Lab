//! M6 round 3: S0' (hazard-correct, session-aware) eviction ranking and the selective spill rule for
//! the real scheduler. Evidence label: COMPONENT-TESTED (unit tests below; the policy itself was
//! measured only in the simulator, `m6_r2_sim.rs`, see evidence/rt-m6/HEADROOM_R2.md and SPILL_COST_R3.md).
//!
//! Pure integer, deterministic, NO clocks: time enters only through [`SessionHazard::set_now`] (the
//! caller passes its logical time, as the B4 governor takes measured receipts). Everything is
//! `BTreeMap`-ordered, so the same event sequence gives the same ranking.
//!
//! Model (mirrors `Sim2` in `m6_r2_sim.rs`):
//! - a session is *pending* after a turn that ended in an unanswered tool_call (near-certain
//!   continuation, cut at 60 s), otherwise *thinking* (cut at 180 s);
//! - P(continue) is estimated online from (continued, expired) counters per class;
//! - expected remaining time to the next request tau is the mean residual life of the observed
//!   gap histogram above the current idle time;
//! - a block's eviction key is `min(tau / P(continue), cross-session reuse interval)`, larger is
//!   evicted first. Leaf-first is enforced by the scheduler (candidates are leaves only).
use super::pages::BlockHash;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub const NO_SESSION: u64 = u64::MAX;
pub const CUT_TOOL_MS: u64 = 60_000;
pub const CUT_THINK_MS: u64 = 180_000;
pub const PRIOR_TAU_TOOL_MS: u64 = 1_500;
pub const PRIOR_TAU_THINK_MS: u64 = 20_000;
pub const MIN_TAU_MS: u64 = 100;
pub const HIST_MIN_SAMPLES: u64 = 8;
pub const MRL_MIN_TAIL: u64 = 3;
pub const P_CROSS_HORIZON_MS: u64 = 180_000;
const BINS: usize = 128;
const INF_KEY: u128 = u128::MAX;

fn bin_of(g: u64) -> usize {
    if g < 4 {
        g as usize
    } else {
        let e = 63 - g.leading_zeros() as u64;
        ((e * 4 + ((g >> (e - 2)) & 3)) as usize).min(BINS - 1)
    }
}

#[derive(Clone)]
struct Hist {
    cnt: [u64; BINS],
    sum: [u64; BINS],
    total: u64,
}
impl Hist {
    fn new() -> Self {
        Hist { cnt: [0; BINS], sum: [0; BINS], total: 0 }
    }
    fn add(&mut self, g: u64) {
        let b = bin_of(g);
        self.cnt[b] += 1;
        self.sum[b] = self.sum[b].saturating_add(g);
        self.total += 1;
    }
    /// Mean residual life at `idle`.
    fn mrl(&self, idle: u64, prior: u64) -> u64 {
        if self.total < HIST_MIN_SAMPLES {
            return prior.max(MIN_TAU_MS);
        }
        let (mut n, mut s) = (0u64, 0u64);
        for b in bin_of(idle) + 1..BINS {
            n += self.cnt[b];
            s = s.saturating_add(self.sum[b]);
        }
        if n < MRL_MIN_TAIL {
            return idle.max(1_000);
        }
        (s.saturating_sub(idle.saturating_mul(n)) / n).max(MIN_TAU_MS)
    }
}

#[derive(Clone, Copy)]
struct SessSt {
    pending: bool,
    dead: bool,
    tools: bool,
    turns: u32,
    last_end: u64,
}

#[derive(Clone, Copy)]
struct HBlock {
    owner: u64,
    cross_hits: u32,
    birth_ms: u64,
    /// a descendant was spilled: this block must be spilled when it is evicted (restore needs the whole chain).
    commit: bool,
}

/// Write budget for the selective spill rule (the second knapsack).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpillBudget {
    /// Average bytes per second of the caller's logical time the tier may be written with.
    pub budget_bytes_per_s: u64,
    pub block_bytes: u64,
    /// recompute / restore time of one block at depth 0, microseconds (value = saved time).
    pub recompute_us_block: u64,
    pub restore_us_block: u64,
    /// pages of context at which recompute cost is doubled (attention-aware depth weight): 32768 / page_tokens.
    pub depth_scale_blocks: u64,
    /// break-even reuse probability, ppm (write / (recompute - restore)).
    pub pstar_ppm: u64,
    /// blocks remembered as already written (FIFO), so a re-eviction costs no write.
    pub tier_blocks: u64,
    /// true = value-ranked admission (fractional knapsack on p_hat x saved time); false (default) = first-come
    /// under the same hard cap. Round-3 measurement: with chain commit the two are within 1 point of each other,
    /// so the simpler rule is the default.
    pub ranked: bool,
}

impl SpillBudget {
    /// Qwen3.6 numbers measured in the M6 rounds: 1.25 MiB blocks, 28.16 ms recompute, 203 us restore
    /// and write per 64-token block, 16 GiB tier.
    pub fn qwen36(budget_bytes_per_s: u64) -> Self {
        SpillBudget {
            budget_bytes_per_s,
            block_bytes: 1_310_720,
            recompute_us_block: 28_160,
            restore_us_block: 203,
            depth_scale_blocks: 512,
            pstar_ppm: 203 * 1_000_000 / (28_160 - 203),
            tier_blocks: 13_107,
            ranked: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SessionPolicyConfig {
    /// `Some`: also decide, at eviction, which victims are written to the SSD tier.
    pub spill: Option<SpillBudget>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpillVerdict {
    Spill,
    AlreadyWritten,
    SkipBelowPstar,
    SkipValue,
    SkipBudget,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HazardStats {
    pub evictions: u64,
    pub spilled: u64,
    pub already_written: u64,
    pub skipped_pstar: u64,
    pub skipped_value: u64,
    pub skipped_budget: u64,
}

pub struct SessionHazard {
    cfg: SessionPolicyConfig,
    now_ms: u64,
    sess: BTreeMap<u64, SessSt>,
    h_tool: Hist,
    h_think: [Hist; 2],
    cont_tool: (u64, u64),
    cont_think: [[(u64, u64); 9]; 2],
    cache: BTreeMap<u64, (u64, u64)>,
    blocks: BTreeMap<BlockHash, HBlock>,
    // spill selector
    vhist: [u64; BINS],
    frac_acc: [u64; BINS],
    written: u64,
    written_set: BTreeSet<BlockHash>,
    written_order: VecDeque<BlockHash>,
    stats: HazardStats,
}

impl SessionHazard {
    pub fn new(cfg: SessionPolicyConfig) -> Self {
        SessionHazard {
            cfg,
            now_ms: 0,
            sess: BTreeMap::new(),
            h_tool: Hist::new(),
            h_think: [Hist::new(), Hist::new()],
            cont_tool: (99, 1),
            cont_think: [[(1, 1); 9]; 2],
            cache: BTreeMap::new(),
            blocks: BTreeMap::new(),
            vhist: [0; BINS],
            frac_acc: [0; BINS],
            written: 0,
            written_set: BTreeSet::new(),
            written_order: VecDeque::new(),
            stats: HazardStats::default(),
        }
    }

    pub fn config(&self) -> SessionPolicyConfig {
        self.cfg
    }
    pub fn stats(&self) -> HazardStats {
        self.stats
    }
    pub fn spill_enabled(&self) -> bool {
        self.cfg.spill.is_some()
    }
    pub fn now_ms(&self) -> u64 {
        self.now_ms
    }

    /// Advance the logical clock (monotone) and expire sessions whose continuation window passed.
    pub fn set_now(&mut self, now_ms: u64) {
        self.now_ms = self.now_ms.max(now_ms);
        self.cache.clear();
        let now = self.now_ms;
        let (mut tool_dead, mut think_dead): (u64, Vec<(usize, usize)>) = (0, Vec::new());
        for s in self.sess.values_mut() {
            if s.dead {
                continue;
            }
            let idle = now.saturating_sub(s.last_end);
            if s.pending && idle > CUT_TOOL_MS {
                s.dead = true;
                tool_dead += 1;
            } else if !s.pending && idle > CUT_THINK_MS {
                s.dead = true;
                think_dead.push((s.tools as usize, s.turns.min(8) as usize));
            }
        }
        self.cont_tool.1 += tool_dead;
        for (t, k) in think_dead {
            self.cont_think[t][k].1 += 1;
        }
    }

    /// A request of `session` arrived (call after `set_now(arrival)`): observe the gap and continuation.
    pub fn on_arrival(&mut self, session: u64) {
        self.cache.clear();
        let now = self.now_ms;
        let Some(&s) = self.sess.get(&session) else { return };
        let gap = now.saturating_sub(s.last_end);
        if s.pending {
            self.h_tool.add(gap);
            if !s.dead {
                self.cont_tool.0 += 1;
            }
        } else {
            self.h_think[s.tools as usize].add(gap);
            if !s.dead {
                self.cont_think[s.tools as usize][s.turns.min(8) as usize].0 += 1;
            }
        }
    }

    /// The session's request finished at `end_ms`; `tool_call` = its decode ended in an unanswered tool call.
    pub fn on_done(&mut self, session: u64, tool_call: bool, end_ms: u64) {
        self.cache.clear();
        let s = self.sess.entry(session).or_insert(SessSt { pending: false, dead: false, tools: false, turns: 0, last_end: end_ms });
        s.dead = false;
        s.pending = tool_call;
        if tool_call {
            s.tools = true;
        } else {
            s.turns += 1;
        }
        s.last_end = end_ms;
        self.now_ms = self.now_ms.max(end_ms);
    }

    pub fn on_block_cached(&mut self, hash: BlockHash, session: u64) {
        self.blocks.insert(hash, HBlock { owner: session, cross_hits: 0, birth_ms: self.now_ms, commit: false });
        self.cache.clear();
    }

    pub fn on_block_hit(&mut self, hash: &BlockHash, session: u64) {
        if let Some(b) = self.blocks.get_mut(hash) {
            if b.owner != session {
                b.cross_hits += 1;
            }
            b.owner = session;
            self.cache.clear();
        }
    }

    fn sess_est(&mut self, si: u64) -> (u64, u64) {
        if let Some(&e) = self.cache.get(&si) {
            return e;
        }
        let now = self.now_ms;
        let e = match self.sess.get(&si).copied() {
            Some(s) if !s.dead => {
                let idle = now.saturating_sub(s.last_end);
                if s.pending {
                    let (c, e) = self.cont_tool;
                    (c * 1_000_000 / (c + e), self.h_tool.mrl(idle, PRIOR_TAU_TOOL_MS))
                } else {
                    let (c, e) = self.cont_think[s.tools as usize][s.turns.min(8) as usize];
                    (c * 1_000_000 / (c + e), self.h_think[s.tools as usize].mrl(idle, PRIOR_TAU_THINK_MS))
                }
            }
            _ => (0, 0),
        };
        self.cache.insert(si, e);
        e
    }

    fn e_next(p: u64, tau: u64) -> u128 {
        if p == 0 {
            INF_KEY
        } else {
            tau as u128 * 1_000_000 / p.max(1000) as u128
        }
    }

    fn tau_x(&self, b: &HBlock) -> u128 {
        if b.cross_hits == 0 {
            INF_KEY
        } else {
            (self.now_ms.saturating_sub(b.birth_ms) + 10_000) as u128 / b.cross_hits as u128
        }
    }

    fn p_cross_ppm(&self, b: &HBlock) -> u64 {
        (b.cross_hits as u64 * P_CROSS_HORIZON_MS * 1_000_000 / (self.now_ms.saturating_sub(b.birth_ms) + 10_000)).min(1_000_000)
    }

    /// Eviction key of a cached block: larger = evict first. Unknown / ownerless / dead-owner blocks
    /// without cross-session reuse get the maximum key (evicted first, LRU breaks ties in the caller).
    pub fn evict_key(&mut self, hash: &BlockHash) -> u128 {
        let Some(b) = self.blocks.get(hash).copied() else { return INF_KEY };
        let (p, tau) = self.sess_est(b.owner);
        Self::e_next(p, tau).min(self.tau_x(&b))
    }

    /// P(reuse) of a block in ppm: the owner's continuation probability or its cross-session rate.
    pub fn p_hat_ppm(&mut self, hash: &BlockHash) -> u64 {
        let Some(b) = self.blocks.get(hash).copied() else { return 0 };
        let (p, _) = self.sess_est(b.owner);
        p.max(self.p_cross_ppm(&b))
    }

    /// The block leaves the cache: forget it. Call exactly once, after `spill_decision`.
    pub fn on_block_evicted(&mut self, hash: &BlockHash) {
        self.blocks.remove(hash);
        self.stats.evictions += 1;
        self.cache.clear();
    }

    /// Second knapsack on write bandwidth, chain-closed. Value = p_hat x time saved per reuse; among the
    /// spill-eligible evictions (p_hat >= P*) admit the top fraction the cumulative byte budget affords
    /// (hard cap on non-inherited writes; whole histogram bins while they fit, the boundary bin at its
    /// remaining fraction via a deterministic accumulator). A spilled block commits its parent: the
    /// parent is written when it is evicted, because a restore needs the whole prefix chain.
    /// Call once per victim, before `on_block_evicted`; `parent` is the victim's cached parent.
    pub fn spill_decision(&mut self, hash: &BlockHash, depth_blocks: u64, parent: Option<&BlockHash>) -> SpillVerdict {
        let Some(sb) = self.cfg.spill else { return SpillVerdict::SkipBudget };
        let committed = self.blocks.get(hash).is_some_and(|b| b.commit);
        let p = self.p_hat_ppm(hash);
        let eligible = p >= sb.pstar_ppm;
        let c = sb.recompute_us_block * (sb.depth_scale_blocks + depth_blocks) / sb.depth_scale_blocks;
        let v = (p / 100) * c.saturating_sub(sb.restore_us_block);
        let out = if self.written_set.contains(hash) {
            self.stats.already_written += 1;
            SpillVerdict::AlreadyWritten
        } else if committed {
            SpillVerdict::Spill
        } else if !eligible {
            self.stats.skipped_pstar += 1;
            SpillVerdict::SkipBelowPstar
        } else {
            self.vhist[bin_of(v)] += 1; // only eligible evictions compete for the budget
            let total: u64 = self.vhist.iter().sum();
            let rate_milli = sb.budget_bytes_per_s * 1000 / sb.block_bytes; // milli-blocks per second
            let burst = (rate_milli * 30 / 1000).max(64);
            let afforded = rate_milli * self.now_ms / 1_000_000; // blocks over elapsed ms
            if self.written >= burst + afforded {
                self.stats.skipped_budget += 1;
                SpillVerdict::SkipBudget
            } else if !sb.ranked {
                SpillVerdict::Spill
            } else if v == 0 {
                self.stats.skipped_value += 1;
                SpillVerdict::SkipValue
            } else {
                let want = (afforded + 1).min(total);
                let (mut acc, mut b_star) = (0u64, BINS);
                for b in (0..BINS).rev() {
                    if acc + self.vhist[b] > want {
                        b_star = b;
                        break;
                    }
                    acc += self.vhist[b];
                }
                let vb = bin_of(v);
                let ok = if b_star == BINS || vb > b_star {
                    true
                } else if vb == b_star {
                    self.frac_acc[b_star] += (want - acc) * 1_000_000 / self.vhist[b_star].max(1);
                    if self.frac_acc[b_star] >= 1_000_000 {
                        self.frac_acc[b_star] -= 1_000_000;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                if ok {
                    SpillVerdict::Spill
                } else {
                    self.stats.skipped_value += 1;
                    SpillVerdict::SkipValue
                }
            }
        };
        if out == SpillVerdict::Spill {
            self.written += 1;
            self.stats.spilled += 1;
            self.written_set.insert(*hash);
            self.written_order.push_back(*hash);
            while self.written_set.len() as u64 > sb.tier_blocks {
                match self.written_order.pop_front() {
                    Some(old) => {
                        self.written_set.remove(&old);
                    }
                    None => break,
                }
            }
            if let Some(pb) = parent.and_then(|ph| self.blocks.get_mut(ph)) {
                pb.commit = true;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(n: u8) -> BlockHash {
        [n; 32]
    }

    #[test]
    fn constants_match_the_simulator() {
        use crate::rt::m6_r2_sim as s;
        assert_eq!(
            (CUT_TOOL_MS, CUT_THINK_MS, PRIOR_TAU_TOOL_MS, PRIOR_TAU_THINK_MS, MIN_TAU_MS, HIST_MIN_SAMPLES, MRL_MIN_TAIL, P_CROSS_HORIZON_MS),
            (s::CUT_TOOL_MS, s::CUT_THINK_MS, s::PRIOR_TAU_TOOL_MS, s::PRIOR_TAU_THINK_MS, s::MIN_TAU_MS, s::HIST_MIN_SAMPLES, s::MRL_MIN_TAIL, s::P_CROSS_HORIZON_MS)
        );
        let b = SpillBudget::qwen36(1);
        assert_eq!(b.pstar_ppm, s::spill_pstar_ppm(s::RECOMPUTE_US_BLOCK_LO));
        assert_eq!(b.block_bytes, s::BLOCK_BYTES);
        assert_eq!(b.tier_blocks, s::SSD_TIER_BLOCKS);
    }

    /// Two sessions, one waiting on a tool result and one that finished a chat turn long ago.
    fn two_sessions() -> SessionHazard {
        let mut z = SessionHazard::new(SessionPolicyConfig::default());
        z.set_now(1_000);
        z.on_arrival(1);
        z.on_arrival(2);
        z.on_block_cached(h(1), 1);
        z.on_block_cached(h(2), 2);
        z.on_done(1, true, 1_500); // pending tool call
        z.on_done(2, false, 1_500); // thinking
        z
    }

    #[test]
    fn open_session_tail_is_protected_while_tool_call_pending() {
        let mut z = two_sessions();
        z.set_now(10_000);
        let (k1, k2) = (z.evict_key(&h(1)), z.evict_key(&h(2)));
        assert!(k1 < k2, "pending tool call (tau 1.5 s prior, P~0.99) must rank below a thinking session: {k1} vs {k2}");
        // still protected near the tool cut, then ages out past it
        z.set_now(1_500 + CUT_TOOL_MS);
        assert!(z.evict_key(&h(1)) < INF_KEY);
        z.set_now(1_500 + CUT_TOOL_MS + 1);
        assert_eq!(z.evict_key(&h(1)), INF_KEY, "an unanswered tool call past the cut is dead");
    }

    #[test]
    fn finished_session_tail_ages_out() {
        let mut z = two_sessions();
        z.set_now(1_500 + CUT_THINK_MS);
        assert!(z.evict_key(&h(2)) < INF_KEY);
        z.set_now(1_500 + CUT_THINK_MS + 1);
        assert_eq!(z.evict_key(&h(2)), INF_KEY);
        // a returning session is live again
        z.set_now(1_500 + CUT_THINK_MS + 10);
        z.on_arrival(2);
        z.on_done(2, false, 1_500 + CUT_THINK_MS + 20);
        assert!(z.evict_key(&h(2)) < INF_KEY);
    }

    #[test]
    fn unknown_and_ownerless_blocks_are_evicted_first() {
        let mut z = two_sessions();
        z.on_block_cached(h(3), NO_SESSION);
        assert_eq!(z.evict_key(&h(3)), INF_KEY);
        assert_eq!(z.evict_key(&h(99)), INF_KEY);
    }

    #[test]
    fn deterministic_same_events_same_keys() {
        let run = || {
            let mut z = SessionHazard::new(SessionPolicyConfig::default());
            let mut out = Vec::new();
            for i in 0..40u64 {
                z.set_now(i * 700);
                z.on_arrival(i % 5);
                z.on_block_cached(h(i as u8), i % 5);
                z.on_done(i % 5, i % 3 == 0, i * 700 + 300);
                out.push(z.evict_key(&h((i / 2) as u8)));
            }
            out
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn cross_session_reuse_lowers_the_key() {
        let mut z = two_sessions();
        z.set_now(CUT_THINK_MS * 2);
        assert_eq!(z.evict_key(&h(2)), INF_KEY);
        z.on_block_hit(&h(2), 7);
        assert!(z.evict_key(&h(2)) < INF_KEY, "a block shared across sessions keeps a finite reuse interval");
    }

    #[test]
    fn selective_spill_respects_the_hard_budget_and_dedups() {
        let mut z = SessionHazard::new(SessionPolicyConfig { spill: Some(SpillBudget::qwen36(1_310_720)) }); // 1 block/s
        z.set_now(0);
        z.on_arrival(1);
        z.on_done(1, true, 10);
        let mut spilled = 0;
        for i in 0..500u32 {
            let mut hh = [0u8; 32];
            hh[..4].copy_from_slice(&i.to_le_bytes());
            z.on_block_cached(hh, 1);
            if z.spill_decision(&hh, 10, None) == SpillVerdict::Spill {
                spilled += 1;
            }
            z.on_block_evicted(&hh);
        }
        // burst = max(30 s x 1 block/s, 64) = 64, plus ~0 afforded at t ~ 0
        assert!(spilled <= 65, "hard cap: {spilled}");
        assert!(spilled > 0);
        // a block that was written is never written twice (i = 0 above was the all-zero hash)
        let hh = [0u8; 32];
        z.on_block_cached(hh, 1);
        assert_eq!(z.spill_decision(&hh, 10, None), SpillVerdict::AlreadyWritten);
        z.on_block_evicted(&hh);
    }

    #[test]
    fn spilled_victim_commits_its_ancestors_past_the_cap() {
        // budget 1 block / 1000 s: only the burst (64) is allowed, then everything not committed is skipped
        let mut z = SessionHazard::new(SessionPolicyConfig { spill: Some(SpillBudget::qwen36(1_311)) });
        z.set_now(0);
        z.on_arrival(1);
        z.on_done(1, true, 10);
        let (a, b, c) = (h(1), h(2), h(3)); // chain a <- b <- c, c is the leaf
        z.on_block_cached(a, 1);
        z.on_block_cached(b, 1);
        z.on_block_cached(c, 1);
        // exhaust the burst with unrelated blocks
        for i in 0..200u32 {
            let mut x = [9u8; 32];
            x[..4].copy_from_slice(&i.to_le_bytes());
            z.on_block_cached(x, 1);
            z.spill_decision(&x, 5, None);
            z.on_block_evicted(&x);
        }
        assert_eq!(z.stats().spilled, 64, "hard cap = burst");
        // the leaf is refused by the cap, so it does not commit; but a committed parent is written past the cap
        assert_eq!(z.spill_decision(&c, 2, Some(&b)), SpillVerdict::SkipBudget);
        z.on_block_evicted(&c);
        assert_eq!(z.spill_decision(&b, 1, Some(&a)), SpillVerdict::SkipBudget);
        z.blocks.get_mut(&b).unwrap().commit = true; // as if a descendant had been spilled
        assert_eq!(z.spill_decision(&b, 1, Some(&a)), SpillVerdict::Spill);
        z.on_block_evicted(&b);
        assert_eq!(z.spill_decision(&a, 0, None), SpillVerdict::Spill, "commit propagates up the chain");
    }
}
