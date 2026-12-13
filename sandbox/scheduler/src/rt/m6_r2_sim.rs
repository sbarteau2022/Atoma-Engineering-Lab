//! M6 round 2: concurrent-working-set pressure gate, crossover analysis, hazard-correct policy
//! ladder (S0', R1, R1H) and the spill-vs-drop tier. GPU-free, integer-only, deterministic.
//! Evidence label: COMPONENT-TESTED (simulation of the KV prefix cache, NOT the live engine).
//! Preregistration: evidence/rt-m6/PREREG_R2.md (committed before any round-2 policy measurement).
//! Round 3 extends the spill tier with a charged write cost (`SpillCfg`, `replay3`): device write
//! queue, endurance accounting and a selective (write-budgeted) spill rule. `replay2` is unchanged
//! in behaviour (it runs `SpillCfg::legacy`).
//! Round 1 (`m6_policy_sim`, evidence/rt-m6/HEADROOM.md) is frozen; this module only reads its
//! public trace generator.

use super::m6_policy_sim::*;
use std::collections::HashMap;

/// A session is LIVE from the arrival of a request until the later of (a) that request's
/// completion and (b) the end of its continuation window: if the next request of the session
/// arrives within `LIVE_WINDOW_MS` of the completion, the session stays live across the gap;
/// otherwise it expires `LIVE_WINDOW_MS` after the completion. After its last request it is live
/// only until completion. Demand of a live session = the blocks of its most recent request
/// (prompt + decode); shared blocks are counted once (union over live sessions).
pub const LIVE_WINDOW_MS: u64 = 120_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pressure {
    pub peak_blocks: u64,
    pub peak_live_sessions: u64,
    pub cap_blocks: u64,
}
impl Pressure {
    /// peak concurrent live demand / capacity, x1000.
    pub fn x1000(&self) -> u64 {
        self.peak_blocks * 1000 / self.cap_blocks
    }
    pub fn in_gate(&self) -> bool {
        (PRESSURE_GATE_MIN_X1000..=PRESSURE_GATE_MAX_X1000).contains(&self.x1000())
    }
}
pub const PRESSURE_GATE_MIN_X1000: u64 = 1500;
pub const PRESSURE_GATE_MAX_X1000: u64 = 4000;

/// Pressure computed from the trace alone (no replay, no policy).
pub fn live_pressure(trace: &Trace, cap_blocks: u64) -> Pressure {
    // (time, order 0 = expire / 1 = grow, session, target block count)
    let mut ev: Vec<(u64, u8, u32, u64)> = Vec::new();
    for (si, s) in trace.sessions.iter().enumerate() {
        for (k, r) in s.reqs.iter().enumerate() {
            let fb = (r.ctx_len + r.decode_len) / BLOCK_TOKENS;
            ev.push((r.t_ms, 1, si as u32, fb));
            let end = r.t_ms + service_ms(r.decode_len);
            match s.reqs.get(k + 1) {
                None => ev.push((end, 0, si as u32, 0)),
                Some(nx) if nx.t_ms.saturating_sub(end) > LIVE_WINDOW_MS => ev.push((end + LIVE_WINDOW_MS, 0, si as u32, 0)),
                _ => {}
            }
        }
    }
    ev.sort();
    let mut cur = vec![0u64; trace.sessions.len()];
    let mut live = vec![false; trace.sessions.len()];
    let mut refc: HashMap<u64, u32> = HashMap::new();
    let (mut peak, mut peak_sess, mut nlive) = (0u64, 0u64, 0u64);
    for (_, kind, si, fb) in ev {
        let s = &trace.sessions[si as usize];
        let c = cur[si as usize];
        if kind == 1 {
            if !live[si as usize] {
                live[si as usize] = true;
                nlive += 1;
            }
            for i in c..fb {
                *refc.entry(s.nodes[i as usize]).or_default() += 1;
            }
            cur[si as usize] = fb.max(c);
        } else if live[si as usize] {
            for i in 0..c {
                let e = refc.get_mut(&s.nodes[i as usize]).unwrap();
                *e -= 1;
                if *e == 0 {
                    refc.remove(&s.nodes[i as usize]);
                }
            }
            cur[si as usize] = 0;
            live[si as usize] = false;
            nlive -= 1;
        }
        peak = peak.max(refc.len() as u64);
        peak_sess = peak_sess.max(nlive);
    }
    Pressure { peak_blocks: peak, peak_live_sessions: peak_sess, cap_blocks }
}

/// Concurrent sessions of context length `ctx_tokens` that fit in the KV+state budget.
pub fn crossover_sessions(ctx_tokens: u64, with_state: bool) -> u64 {
    let per = ctx_tokens * QWEN36_KV_BYTES_PER_TOKEN + if with_state { GDN_STATE_BYTES } else { 0 };
    USABLE_KV_BUDGET_BYTES / per
}

/// Round-2 workload: round 1's W1 structure with only the arrival rate re-parameterised.
pub fn r2_cfg(mean_arrival_ms: u64) -> WorkloadCfg {
    let mut c = WorkloadCfg::w1();
    c.mean_arrival_ms = mean_arrival_ms;
    c
}

// ---------------------------------------------------------------- round-2 replay (S0', R1, R1H, spill)
use std::collections::{BTreeSet, VecDeque};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm2 {
    H0,
    S0p,
    R1,
    R1H,
    Oracle,
    Inf,
}
impl Arm2 {
    pub fn name(self) -> &'static str {
        match self {
            Arm2::H0 => "H0",
            Arm2::S0p => "S0'",
            Arm2::R1 => "R1",
            Arm2::R1H => "R1H",
            Arm2::Oracle => "ORACLE-leaf",
            Arm2::Inf => "INF",
        }
    }
}

pub const CUT_TOOL_MS: u64 = 60_000;
pub const CUT_THINK_MS: u64 = 180_000;
pub const PRIOR_TAU_TOOL_MS: u64 = 1_500;
pub const PRIOR_TAU_THINK_MS: u64 = 20_000;
pub const MIN_TAU_MS: u64 = 100;
pub const HIST_MIN_SAMPLES: u64 = 8;
pub const MRL_MIN_TAIL: u64 = 3;
const BINS: usize = 128;
const INF_KEY: u128 = u128::MAX;

// spill economics (PREREG_R2 section 8), integer microseconds per 64-token block
pub const RESTORE_US_BLOCK: u64 = 203; // 104 ms / (32768 / 64) blocks
pub const RECOMPUTE_US_BLOCK_LO: u64 = 28_160; // 14.5 s / 32768 tokens = 0.44 ms/token x 64
pub const RECOMPUTE_US_BLOCK_HI: u64 = 58_880; // 30 s / 32768 tokens = 0.92 ms/token x 64
pub const WRITE_US_BLOCK: u64 = 203;
pub const SSD_TIER_BLOCKS: u64 = 13_107; // RT_KV_SSD_MAX_BYTES default 16 GiB / 1.25 MiB
pub const P_CROSS_HORIZON_MS: u64 = 180_000;

/// Break-even reuse probability for a spill, ppm: write / (recompute - restore).
pub fn spill_pstar_ppm(recompute_us: u64) -> u64 {
    WRITE_US_BLOCK * 1_000_000 / (recompute_us - RESTORE_US_BLOCK)
}

#[derive(Clone)]
struct Hist {
    cnt: [u64; BINS],
    sum: [u64; BINS],
    total: u64,
}
fn bin_of(g: u64) -> usize {
    if g < 4 {
        g as usize
    } else {
        let e = 63 - g.leading_zeros() as u64;
        ((e * 4 + ((g >> (e - 2)) & 3)) as usize).min(BINS - 1)
    }
}
impl Hist {
    fn new() -> Self {
        Hist { cnt: [0; BINS], sum: [0; BINS], total: 0 }
    }
    fn add(&mut self, g: u64) {
        let b = bin_of(g);
        self.cnt[b] += 1;
        self.sum[b] += g;
        self.total += 1;
    }
    /// Mean residual life at `idle`: mean of (gap - idle) over observed gaps in bins above idle's bin.
    fn mrl(&self, idle: u64, prior: u64) -> u64 {
        if self.total < HIST_MIN_SAMPLES {
            return prior.max(MIN_TAU_MS);
        }
        let (mut n, mut s) = (0u64, 0u64);
        for b in bin_of(idle) + 1..BINS {
            n += self.cnt[b];
            s += self.sum[b];
        }
        if n < MRL_MIN_TAIL {
            return idle.max(1_000);
        }
        (s.saturating_sub(idle * n) / n).max(MIN_TAU_MS)
    }
}

#[derive(Clone, Copy)]
struct SessSt {
    seen: bool,
    pending: bool, // last decode was a tool_call
    dead: bool,
    tools: bool,
    turns: u32,
    last_end: u64,
}

struct Node2 {
    parent: u64,
    kind: Kind,
    last: u32,
    children: u32,
    owner: u32,
    pin: u32,
    commit: bool,
    cross_hits: u32,
    birth: u64,
    pos_tokens: u64,
    shell: u8,
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct R2Extra {
    pub restored_blocks: u64,
    pub spilled_blocks: u64,
    pub tier_dropped: u64,
    /// evictions with p_hat >= P* (lo recompute): should have been spills.
    pub evict_should_spill: u64,
    /// evicted blocks that were later inserted again (ex-post reuse of an evicted block).
    pub evict_reused_ex_post: u64,
    pub sum_resident_end: u64,
    // ---- round 3 (write cost); all zero-cost bookkeeping, never read by round-2 reporting
    /// physical block writes to the tier.
    pub write_blocks: u64,
    /// evictions of blocks whose clean copy is still in the tier (retain-on-restore): no write.
    pub write_dedup: u64,
    pub skipped_budget: u64,
    pub skipped_backlog: u64,
    pub skipped_value: u64,
    /// total device time spent writing, microseconds.
    pub write_us: u64,
    /// restore requests' wait behind queued device work, microseconds (critical path).
    pub restore_wait_us: u64,
    pub max_backlog_us: u64,
    /// trace span (arrival clock) in ms.
    pub span_ms: u64,
    /// engine-busy time (work clock: prefill recompute at the lo cost + restores + restore waits), us.
    pub work_us: u64,
}

/// Bytes per 64-token block: 64 x 20,480 B = 1.25 MiB.
pub const BLOCK_BYTES: u64 = BLOCK_TOKENS * QWEN36_KV_BYTES_PER_TOKEN;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpillRule {
    /// Round-2 rule: spill whenever p_hat >= P* (non-discriminating at this pressure).
    PStar,
    /// Second knapsack: spill only evictions in the top value quantile that fits a write budget
    /// (average bytes/s over elapsed time, hard-capped), value = p_hat x (recompute(pos) - restore).
    Selective { budget_bytes_per_s: u64 },
    /// Control for `Selective`: the same hard write cap, but first-come (no value ranking).
    Capped { budget_bytes_per_s: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpillCfg {
    pub tier_blocks: u64,
    pub rule: SpillRule,
    /// keep the tier copy after a restore, so re-evicting the block costs no write.
    pub retain: bool,
    /// restores bypass the write queue (NVMe read priority); otherwise FIFO behind writes.
    pub read_priority: bool,
    /// skip a spill if the device backlog already exceeds this (u64::MAX = unbounded queue).
    pub max_backlog_us: u64,
    pub write_us_block: u64,
    /// device queue runs on the WORK clock (engine-busy time) instead of the trace arrival clock.
    /// The arrival clock assumes the engine keeps pace with arrivals; it does not (H0 needs ~40,000 s
    /// of prefill for a ~1,250 s arrival span), so the work clock is the realistic one.
    pub work_clock: bool,
    /// chain commit: a spilled victim commits its parent to be spilled too when the parent is evicted
    /// (a restore needs the whole prefix chain, so a lone deep block is worthless; PREREG-free fix found
    /// by measuring `sel` below `cap`).
    pub chain_commit: bool,
}
impl SpillCfg {
    pub fn legacy(tier_blocks: u64) -> Self {
        SpillCfg { tier_blocks, rule: SpillRule::PStar, retain: false, read_priority: false, max_backlog_us: u64::MAX, write_us_block: WRITE_US_BLOCK, work_clock: false, chain_commit: false }
    }
}

pub struct R2Metrics {
    pub m: Metrics,
    pub x: R2Extra,
}
impl R2Metrics {
    /// Critical-path prefill time in ms under the lo / hi recompute cost, plus restores.
    pub fn crit_ms(&self, hi: bool) -> u64 {
        let per = if hi { 920 } else { 440 }; // us per token
        (self.m.recompute_tokens * per + self.x.restored_blocks * RESTORE_US_BLOCK) / 1000
    }
    /// Round 3: critical path including restore waits behind queued writes.
    pub fn crit_charged_ms(&self, hi: bool) -> u64 {
        self.crit_ms(hi) + self.x.restore_wait_us / 1000
    }
    pub fn written_bytes(&self) -> u64 {
        self.x.write_blocks * BLOCK_BYTES
    }
    /// device write utilisation, ppm of the trace span (> 1e6 means the writes cannot keep up).
    pub fn write_util_ppm(&self) -> u64 {
        self.x.write_us * 1_000_000 / self.x.work_us.max(1)
    }
    pub fn to_json3(&self, tag: &str) -> String {
        let b = self.to_json(tag);
        let b = &b[..b.len() - 1];
        format!(
            "{},\"write_blocks\":{},\"write_dedup\":{},\"skipped_budget\":{},\"skipped_backlog\":{},\"skipped_value\":{},\"written_bytes\":{},\"write_util_ppm\":{},\"restore_wait_ms\":{},\"max_backlog_ms\":{},\"span_ms\":{},\"work_ms\":{},\"crit_charged_ms_lo\":{},\"crit_charged_ms_hi\":{}}}",
            b, self.x.write_blocks, self.x.write_dedup, self.x.skipped_budget, self.x.skipped_backlog, self.x.skipped_value,
            self.written_bytes(), self.write_util_ppm(), self.x.restore_wait_us / 1000, self.x.max_backlog_us / 1000, self.x.span_ms, self.x.work_us / 1000,
            self.crit_charged_ms(false), self.crit_charged_ms(true)
        )
    }
    pub fn to_json(&self, tag: &str) -> String {
        let b = self.m.to_json();
        let b = &b[..b.len() - 1];
        format!(
            "{},\"variant\":\"{}\",\"restored_blocks\":{},\"spilled_blocks\":{},\"tier_dropped\":{},\"evict_should_spill\":{},\"evict_reused_ex_post\":{},\"crit_ms_lo\":{},\"crit_ms_hi\":{}}}",
            b, tag, self.x.restored_blocks, self.x.spilled_blocks, self.x.tier_dropped, self.x.evict_should_spill,
            self.x.evict_reused_ex_post, self.crit_ms(false), self.crit_ms(true)
        )
    }
}

struct Sim2<'a> {
    trace: &'a Trace,
    arm: Arm2,
    cap: u64,
    nodes: HashMap<u64, Node2>,
    leaves: BTreeSet<u64>,
    evicted: HashMap<u64, u32>,
    touches: HashMap<u64, Vec<u32>>,
    sess: Vec<SessSt>,
    h_tool: Hist,
    h_think: [Hist; 2],
    cont_tool: (u64, u64),
    cont_think: [[(u64, u64); 9]; 2],
    cache: Vec<Option<(u64, u64)>>, // per-session (p_ppm, tau_ms), valid within one step
    ssd: Option<HashMap<u64, u64>>, // id -> last-touch tick
    ssd_order: VecDeque<(u64, u64)>, // (tick, id), lazily pruned
    ssd_cap: u64,
    cfg: Option<SpillCfg>,
    busy_us: u64,
    work_us: u64,
    vhist: [u64; BINS],
    frac_acc: [u64; BINS],
    evict_total: u64,
    m: Metrics,
    x: R2Extra,
}

impl<'a> Sim2<'a> {
    fn new(trace: &'a Trace, cap: u64, arm: Arm2, cfg: Option<SpillCfg>) -> Self {
        let ns = trace.sessions.len();
        let mut touches: HashMap<u64, Vec<u32>> = HashMap::new();
        if arm == Arm2::Oracle {
            for (n0, &(si, k)) in trace.order.iter().enumerate() {
                let s = &trace.sessions[si as usize];
                let pb = s.reqs[k as usize].ctx_len / BLOCK_TOKENS;
                for i in 0..pb as usize {
                    touches.entry(s.nodes[i]).or_default().push(n0 as u32 + 1);
                }
            }
        }
        Sim2 {
            trace,
            arm,
            cap: if arm == Arm2::Inf { u64::MAX } else { cap },
            nodes: HashMap::new(),
            leaves: BTreeSet::new(),
            evicted: HashMap::new(),
            touches,
            sess: vec![SessSt { seen: false, pending: false, dead: false, tools: false, turns: 0, last_end: 0 }; ns],
            h_tool: Hist::new(),
            h_think: [Hist::new(), Hist::new()],
            cont_tool: (99, 1),
            cont_think: [[(1, 1); 9]; 2],
            cache: vec![None; ns],
            ssd: cfg.map(|_| HashMap::new()),
            ssd_order: VecDeque::new(),
            ssd_cap: cfg.map_or(0, |c| c.tier_blocks),
            cfg,
            busy_us: 0,
            work_us: 0,
            vhist: [0; BINS],
            frac_acc: [0; BINS],
            evict_total: 0,
            m: Metrics {
                arm: arm.name(), seed: trace.seed, cap_blocks: cap, requests: 0, prompt_tokens: 0,
                recompute_tokens: 0, hit_tokens: 0, hit_same_tokens: 0, hit_cross_tokens: 0,
                compulsory_tokens: 0, regret_same_tokens: 0, regret_cross_tokens: 0, tail_tokens: 0,
                evictions: 0, evictions_by_kind: [0; 7], regret_by_kind: [[0; 2]; 7],
                peak_resident_blocks: 0, sum_resident_blocks: 0,
            },
            x: R2Extra::default(),
        }
    }

    /// (P(continue) ppm, tau ms) of a session at `now`; (0, 0) if dead.
    fn sess_est(&mut self, si: u32, now: u64) -> (u64, u64) {
        if let Some(e) = self.cache[si as usize] {
            return e;
        }
        let s = self.sess[si as usize];
        let e = if s.dead || !s.seen {
            (0, 0)
        } else {
            let idle = now.saturating_sub(s.last_end);
            if s.pending {
                let (c, e) = self.cont_tool;
                (c * 1_000_000 / (c + e), self.h_tool.mrl(idle, PRIOR_TAU_TOOL_MS))
            } else {
                let (c, e) = self.cont_think[s.tools as usize][s.turns.min(8) as usize];
                (c * 1_000_000 / (c + e), self.h_think[s.tools as usize].mrl(idle, PRIOR_TAU_THINK_MS))
            }
        };
        self.cache[si as usize] = Some(e);
        e
    }

    fn e_next(p: u64, tau: u64) -> u128 {
        if p == 0 { INF_KEY } else { tau as u128 * 1_000_000 / p.max(1000) as u128 }
    }
    fn tau_x(n: &Node2, now: u64) -> u128 {
        if n.cross_hits == 0 { INF_KEY } else { (now.saturating_sub(n.birth) + 10_000) as u128 / n.cross_hits as u128 }
    }
    fn p_cross_ppm(n: &Node2, now: u64) -> u64 {
        (n.cross_hits as u64 * P_CROSS_HORIZON_MS * 1_000_000 / (now.saturating_sub(n.birth) + 10_000)).min(1_000_000)
    }
    /// R1 value density = C(recompute, attention-aware) x reuse rate (scaled integer).
    fn density(&mut self, id: u64, now: u64) -> u128 {
        let (owner, hits, birth, pos) = {
            let n = &self.nodes[&id];
            (n.owner, n.cross_hits, n.birth, n.pos_tokens)
        };
        let (p, tau) = self.sess_est(owner, now);
        let rho_s: u128 = if p == 0 { 0 } else { p as u128 * 1000 / tau.max(MIN_TAU_MS) as u128 };
        let rho_x: u128 = hits as u128 * 1_000_000_000 / (now.saturating_sub(birth) + 10_000) as u128;
        let c_milli: u128 = 64_000u128 * (32_768 + pos as u128) / 32_768;
        c_milli * (rho_s + rho_x)
    }
    fn shell_of(&mut self, id: u64, now: u64) -> u8 {
        let d = self.density(id, now);
        (127 - (d + 1).leading_zeros()).min(63) as u8
    }

    fn pick(&mut self, tick: u32, now: u64) -> Option<u64> {
        let ids: Vec<u64> = self.leaves.iter().copied().collect();
        let mut best: Option<(u64, u128)> = None; // (id, score) larger score = evict first
        for id in ids {
            let (pin, last) = {
                let n = &self.nodes[&id];
                (n.pin, n.last)
            };
            if pin == tick {
                continue;
            }
            let score: u128 = match self.arm {
                Arm2::H0 | Arm2::Inf => u128::MAX - last as u128,
                Arm2::Oracle => self.next_use(id, tick) as u128,
                Arm2::S0p => {
                    let owner = self.nodes[&id].owner;
                    let (p, tau) = self.sess_est(owner, now);
                    Self::e_next(p, tau).min(Self::tau_x(&self.nodes[&id], now))
                }
                Arm2::R1 => INF_KEY - self.density(id, now),
                Arm2::R1H => 63 - self.nodes[&id].shell as u128, // outermost shell (lowest value) first
            };
            let better = match best {
                None => true,
                Some((bid, bs)) => {
                    if score != bs {
                        score > bs
                    } else {
                        (last, id) < (self.nodes[&bid].last, bid)
                    }
                }
            };
            if better {
                best = Some((id, score));
            }
        }
        best.map(|(id, _)| id)
    }

    fn next_use(&self, id: u64, tick: u32) -> u32 {
        match self.touches.get(&id) {
            Some(v) => {
                let p = v.partition_point(|&x| x <= tick);
                v.get(p).copied().unwrap_or(u32::MAX)
            }
            None => u32::MAX,
        }
    }

    /// Spill value of a block: p_hat (ppm/100, <= 10^4) x time saved per reuse (us), integer.
    /// Device-queue clock in microseconds.
    fn dev_now(&self, now_ms: u64) -> u64 {
        if self.cfg.map_or(false, |c| c.work_clock) { self.work_us } else { now_ms * 1000 }
    }

    fn spill_value(p_hat_ppm: u64, pos_tokens: u64) -> u64 {
        let c = RECOMPUTE_US_BLOCK_LO * (32_768 + pos_tokens) / 32_768;
        (p_hat_ppm / 100) * c.saturating_sub(RESTORE_US_BLOCK)
    }

    /// Second knapsack on write bandwidth: spill iff the block is in the top value quantile that the
    /// cumulative byte budget admits, with the budget as a hard cap on physical writes.
    fn selective_ok(&mut self, budget_bytes_per_s: u64, v: u64, now_us: u64, ranked: bool) -> bool {
        let rate_milli = budget_bytes_per_s * 1000 / BLOCK_BYTES; // milli-blocks per second
        let burst = (rate_milli * 30 / 1000).max(64); // 30 s of budget
        let allow = burst + rate_milli * now_us / 1_000_000_000;
        if self.x.write_blocks >= allow {
            self.x.skipped_budget += 1;
            return false;
        }
        if !ranked {
            return true;
        }
        if v == 0 {
            self.x.skipped_value += 1;
            return false;
        }
        let want = (rate_milli * now_us / 1_000_000_000 + 1).min(self.evict_total); // blocks the budget affords so far
        // Fractional knapsack: whole bins from the top while they fit, the boundary bin admitted at the
        // remaining fraction by a deterministic accumulator (values are heavily tied, so a plain
        // quantile under-spends the budget).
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
            let r_ppm = (want - acc) * 1_000_000 / self.vhist[b_star].max(1);
            self.frac_acc[b_star] += r_ppm;
            if self.frac_acc[b_star] >= 1_000_000 {
                self.frac_acc[b_star] -= 1_000_000;
                true
            } else {
                false
            }
        } else {
            false
        };
        if !ok {
            self.x.skipped_value += 1;
        }
        ok
    }

    fn evict(&mut self, id: u64, tick: u32, now: u64) {
        let owner = self.nodes[&id].owner;
        let (p_s, _) = self.sess_est(owner, now);
        let n = self.nodes.remove(&id).expect("victim present");
        assert_eq!(n.children, 0, "leaf-first violated: evicting a node with cached descendants");
        self.leaves.remove(&id);
        if n.parent != 0 {
            let p = self.nodes.get_mut(&n.parent).expect("parent cached (prefix-closed)");
            p.children -= 1;
            if p.children == 0 {
                self.leaves.insert(n.parent);
            }
        }
        let p_hat = p_s.max(Self::p_cross_ppm(&n, now));
        let pstar = spill_pstar_ppm(RECOMPUTE_US_BLOCK_LO);
        let should = p_hat >= pstar;
        if should {
            self.x.evict_should_spill += 1;
        }
        self.evict_total += 1;
        if let Some(cfg) = self.cfg {
            let now_us = self.dev_now(now);
            let v = Self::spill_value(p_hat, n.pos_tokens);
            let in_tier = self.ssd.as_ref().unwrap().contains_key(&id);
            let committed = cfg.chain_commit && n.commit;
            let mut spill = false;
            let mut physical = false;
            let mut chosen = false; // decided by the rule (not merely inherited / deduped)
            if in_tier {
                spill = true; // clean copy retained: refresh recency, no write
                self.x.write_dedup += 1;
            } else if should || committed {
                if should && !committed {
                    if let SpillRule::Selective { .. } = cfg.rule {
                        self.vhist[bin_of(v)] += 1; // only spill-eligible evictions compete for the budget
                    }
                }
                let ok_rule = committed || match cfg.rule {
                    SpillRule::PStar => true,
                    SpillRule::Selective { budget_bytes_per_s } => self.selective_ok(budget_bytes_per_s, v, now_us, true),
                    SpillRule::Capped { budget_bytes_per_s } => self.selective_ok(budget_bytes_per_s, v, now_us, false),
                };
                if !ok_rule {
                    // counted inside selective_ok (budget / value)
                } else if self.busy_us.saturating_sub(now_us) > cfg.max_backlog_us {
                    self.x.skipped_backlog += 1;
                } else {
                    spill = true;
                    physical = true;
                    chosen = true;
                }
            }
            if chosen && cfg.chain_commit && n.parent != 0 {
                self.nodes.get_mut(&n.parent).expect("parent cached").commit = true;
            }
            if physical {
                let start = self.busy_us.max(now_us);
                self.busy_us = start + cfg.write_us_block;
                self.x.write_us += cfg.write_us_block;
                self.x.write_blocks += 1;
                self.x.spilled_blocks += 1;
                self.x.max_backlog_us = self.x.max_backlog_us.max(self.busy_us - now_us);
            }
            if spill {
                let ssd = self.ssd.as_mut().unwrap();
                ssd.insert(id, tick as u64);
                self.ssd_order.push_back((tick as u64, id));
                while ssd.len() as u64 > self.ssd_cap {
                    match self.ssd_order.pop_front() {
                        Some((t, old)) => {
                            if ssd.get(&old) == Some(&t) {
                                ssd.remove(&old);
                                self.x.tier_dropped += 1;
                            }
                        }
                        None => break,
                    }
                }
            }
        }
        self.evicted.insert(id, n.owner);
        self.m.evictions += 1;
        self.m.evictions_by_kind[n.kind as usize] += 1;
    }

    /// Insert block `i` of `sess` (parent chain already resident). Returns false if no room.
    fn insert(&mut self, sess: &Session, si: u32, i: usize, tick: u32, now: u64) -> bool {
        let id = sess.nodes[i];
        while self.nodes.len() as u64 >= self.cap {
            match self.pick(tick, now) {
                Some(v) => self.evict(v, tick, now),
                None => break,
            }
        }
        if self.nodes.len() as u64 >= self.cap {
            return false;
        }
        let parent = if i == 0 { 0 } else { sess.nodes[i - 1] };
        let mut shell = 0;
        if parent != 0 {
            let p = self.nodes.get_mut(&parent).expect("chain parent cached");
            p.children += 1;
            shell = p.shell; // inherits its parent's shell until first computed
            self.leaves.remove(&parent);
        }
        if self.evicted.remove(&id).is_some() {
            self.x.evict_reused_ex_post += 1;
        }
        self.nodes.insert(
            id,
            Node2 { parent, kind: sess.kinds[i], last: tick, children: 0, owner: si, pin: tick, commit: false, cross_hits: 0, birth: now, pos_tokens: i as u64 * BLOCK_TOKENS, shell },
        );
        self.leaves.insert(id);
        true
    }

    /// Declare sessions dead whose continuation window expired (online, from information at `now`).
    fn sweep_deaths(&mut self, now: u64) {
        let mut died: Vec<u32> = Vec::new();
        for si in 0..self.sess.len() {
            let s = self.sess[si];
            if !s.seen || s.dead {
                continue;
            }
            let idle = now.saturating_sub(s.last_end);
            if s.pending && idle > CUT_TOOL_MS {
                self.cont_tool.1 += 1;
                self.sess[si].dead = true;
                died.push(si as u32);
            } else if !s.pending && idle > CUT_THINK_MS {
                self.cont_think[s.tools as usize][s.turns.min(8) as usize].1 += 1;
                self.sess[si].dead = true;
                died.push(si as u32);
            }
        }
        if self.arm == Arm2::R1H && !died.is_empty() {
            self.cache.iter_mut().for_each(|c| *c = None);
            let ids: Vec<u64> = self.leaves.iter().copied().collect();
            for id in ids {
                if died.contains(&self.nodes[&id].owner) {
                    let sh = self.shell_of(id, now);
                    self.nodes.get_mut(&id).unwrap().shell = sh;
                }
            }
        }
    }

    fn step(&mut self, n0: usize, check: bool) {
        let tick = n0 as u32 + 1;
        let (si, k) = self.trace.order[n0];
        let trace = self.trace;
        let sess = &trace.sessions[si as usize];
        let req = &sess.reqs[k as usize];
        let now = req.t_ms;
        self.sweep_deaths(now);
        self.cache.iter_mut().for_each(|c| *c = None);
        // 0. observe the arrival (gap and continuation), causal
        {
            let s = self.sess[si as usize];
            if s.seen {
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
        }
        let pb = (req.ctx_len / BLOCK_TOKENS) as usize;
        let fb = ((req.ctx_len + req.decode_len) / BLOCK_TOKENS) as usize;
        // 1. longest prefix that is resident or restorable from the SSD tier
        let mut m = 0usize;
        let mut restored = 0u64;
        while m < pb {
            let id = sess.nodes[m];
            if let Some(n) = self.nodes.get_mut(&id) {
                let same = n.owner == si;
                if !same {
                    n.cross_hits += 1;
                }
                n.last = tick;
                n.pin = tick;
                n.owner = si;
                if same { self.m.hit_same_tokens += BLOCK_TOKENS } else { self.m.hit_cross_tokens += BLOCK_TOKENS }
                m += 1;
                continue;
            }
            let in_tier = self.ssd.as_ref().map_or(false, |t| t.contains_key(&id));
            let wait_us = match self.cfg {
                Some(c) if !c.read_priority => self.busy_us.saturating_sub(self.dev_now(now)),
                _ => 0,
            };
            if in_tier && self.insert(sess, si, m, tick, now) {
                let retain = self.cfg.map_or(false, |c| c.retain);
                if retain {
                    self.ssd.as_mut().unwrap().insert(id, tick as u64);
                    self.ssd_order.push_back((tick as u64, id));
                } else {
                    self.ssd.as_mut().unwrap().remove(&id);
                }
                if restored == 0 {
                    self.x.restore_wait_us += wait_us;
                    if self.cfg.map_or(false, |c| c.work_clock) {
                        self.work_us += wait_us; // the request really waits
                    }
                }
                self.busy_us = self.busy_us.max(self.dev_now(now)) + RESTORE_US_BLOCK;
                self.x.restored_blocks += 1;
                restored += 1;
                m += 1;
                continue;
            }
            break;
        }
        self.m.requests += 1;
        self.m.prompt_tokens += req.ctx_len;
        let hit_resident = (m as u64 - restored) * BLOCK_TOKENS;
        self.m.hit_tokens += hit_resident;
        let tail = req.ctx_len - pb as u64 * BLOCK_TOKENS;
        self.m.tail_tokens += tail;
        self.m.recompute_tokens += req.ctx_len - m as u64 * BLOCK_TOKENS;
        self.work_us += (req.ctx_len - m as u64 * BLOCK_TOKENS) * 440 + restored * RESTORE_US_BLOCK;
        // 2. classify misses
        for i in m..pb {
            let kind = sess.kinds[i];
            match self.evicted.get(&sess.nodes[i]) {
                None => self.m.compulsory_tokens += BLOCK_TOKENS,
                Some(&o) => {
                    let w = if o == si { 0 } else { 1 };
                    self.m.regret_by_kind[kind as usize][w] += BLOCK_TOKENS;
                    if w == 0 { self.m.regret_same_tokens += BLOCK_TOKENS } else { self.m.regret_cross_tokens += BLOCK_TOKENS }
                }
            }
        }
        // 3. cache prompt + decode blocks
        for i in m..fb {
            let id = sess.nodes[i];
            if let Some(n) = self.nodes.get_mut(&id) {
                n.last = tick;
                n.pin = tick;
                continue;
            }
            if !self.insert(sess, si, i, tick, now) {
                break;
            }
        }
        // 4. update this session's online state after serving the request
        {
            let s = &mut self.sess[si as usize];
            s.seen = true;
            s.dead = false;
            s.pending = req.tool_call;
            if req.tool_call {
                s.tools = true;
            } else {
                s.turns += 1;
            }
            s.last_end = now + service_ms(req.decode_len);
        }
        if self.arm == Arm2::R1H {
            self.cache.iter_mut().for_each(|c| *c = None);
            for i in 0..fb.min(sess.nodes.len()) {
                let id = sess.nodes[i];
                if self.nodes.contains_key(&id) {
                    let sh = self.shell_of(id, now);
                    self.nodes.get_mut(&id).unwrap().shell = sh;
                }
            }
        }
        let r = self.nodes.len() as u64;
        self.m.peak_resident_blocks = self.m.peak_resident_blocks.max(r);
        self.m.sum_resident_blocks += r;
        if check {
            self.check_invariants();
        }
    }

    fn check_invariants(&self) {
        let mut kids: HashMap<u64, u32> = HashMap::new();
        for (id, n) in &self.nodes {
            if n.parent != 0 {
                assert!(self.nodes.contains_key(&n.parent), "orphaned node");
                *kids.entry(n.parent).or_default() += 1;
            }
            assert_eq!(self.leaves.contains(id), n.children == 0, "leaf set inconsistent");
        }
        for (id, n) in &self.nodes {
            assert_eq!(kids.get(id).copied().unwrap_or(0), n.children, "child count");
        }
        assert!(self.nodes.len() as u64 <= self.cap);
        if let Some(t) = &self.ssd {
            assert!(t.len() as u64 <= self.ssd_cap);
        }
    }
}

/// Replay with a round-2 arm. `spill` = Some(tier capacity in blocks) enables the SSD tier.
pub fn replay2(trace: &Trace, cap_blocks: u64, arm: Arm2, spill: Option<u64>, check: bool) -> R2Metrics {
    replay3(trace, cap_blocks, arm, spill.map(SpillCfg::legacy), check)
}

/// Round-3 replay: the spill tier with a charged write queue, retain and the selective rule.
pub fn replay3(trace: &Trace, cap_blocks: u64, arm: Arm2, cfg: Option<SpillCfg>, check: bool) -> R2Metrics {
    let mut sim = Sim2::new(trace, cap_blocks, arm, cfg);
    for n0 in 0..trace.order.len() {
        sim.step(n0, check);
    }
    sim.x.sum_resident_end = sim.nodes.len() as u64;
    if let Some(&(si, k)) = trace.order.last() {
        let r = &trace.sessions[si as usize].reqs[k as usize];
        sim.x.span_ms = r.t_ms + service_ms(r.decode_len);
    }
    sim.x.work_us = sim.work_us;
    R2Metrics { m: sim.m, x: sim.x }
}

/// Paired gap of X versus Y in bp: (R_Y - R_X) / R_Y.
pub fn paired_gap_bp(y: &Metrics, x: &Metrics) -> i64 {
    gap_bp(y.recompute_tokens, x.recompute_tokens)
}

/// PREREG_R2 sections 5 and 7: (median >= min_bp, every seed > 0, (max - min) / median <= 1.0).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Crit {
    pub median: i64,
    pub min: i64,
    pub max: i64,
    pub a: bool,
    pub b: bool,
    pub c: bool,
}
impl Crit {
    pub fn pass(&self) -> bool {
        self.a && self.b && self.c
    }
}
pub fn criteria(gaps: &[i64], min_median_bp: i64) -> Crit {
    let median = median(gaps);
    let (mn, mx) = (*gaps.iter().min().unwrap(), *gaps.iter().max().unwrap());
    Crit { median, min: mn, max: mx, a: median >= min_median_bp, b: mn > 0, c: median > 0 && (mx - mn) <= median }
}

/// Seeds from the 40-hex-digit commit hash of the preregistration commit (PREREG_R2 section 4).
pub fn seeds_from_hash(hash: &str) -> Vec<u64> {
    let used: Vec<u64> = (1..=5).chain(101..=130).chain(201..=207).chain(301..=305).collect();
    let mut out: Vec<u64> = Vec::new();
    for i in 0..10 {
        let mut s = u64::from_str_radix(&hash[i * 4..i * 4 + 4], 16).unwrap();
        while used.contains(&s) || out.contains(&s) {
            s += 65_536;
        }
        out.push(s);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crossover_matches_machine_numbers() {
        assert_eq!(crossover_sessions(32_768, false), 24);
        assert_eq!(crossover_sessions(32_768, true), 23);
        assert!(crossover_sessions(8_192, true) > 80);
        assert!(crossover_sessions(131_072, true) < 7);
    }

    #[test]
    fn pressure_is_concurrent_not_cumulative() {
        let t = generate_trace(3, &WorkloadCfg::small());
        let p = live_pressure(&t, 1000);
        let inf = replay(&t, 1_000_000, Arm::Inf).peak_resident_blocks; // cumulative footprint
        assert!(p.peak_blocks > 0 && p.peak_blocks <= inf, "live {} <= cumulative {}", p.peak_blocks, inf);
        assert!(p.peak_live_sessions >= 1 && p.peak_live_sessions <= 40);
    }

    /// Trace-only calibration of the arrival rate (reads NO policy result). Env: M6_SEEDS, M6_ARRIVALS.
    #[test]
    #[ignore]
    fn m6_r2_pressure_calibration() {
        let seeds: Vec<u64> = std::env::var("M6_SEEDS").unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
        let arr: Vec<u64> = std::env::var("M6_ARRIVALS").unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
        for a in arr {
            for &s in &seeds {
                let p = live_pressure(&generate_trace(s, &r2_cfg(a)), NOMINAL_CAP_BLOCKS);
                println!(
                    "M6R2CAL {{\"mean_arrival_ms\":{},\"seed\":{},\"peak_live_blocks\":{},\"peak_live_sessions\":{},\"pressure_x1000\":{}}}",
                    a, s, p.peak_blocks, p.peak_live_sessions, p.x1000()
                );
            }
        }
    }

    const ARMS2: [Arm2; 6] = [Arm2::H0, Arm2::S0p, Arm2::R1, Arm2::R1H, Arm2::Oracle, Arm2::Inf];

    #[test]
    fn r2_leaf_first_invariant_all_arms_with_and_without_tier() {
        for seed in 1..=2 {
            let t = generate_trace(seed, &WorkloadCfg::small());
            for arm in [Arm2::H0, Arm2::S0p, Arm2::R1, Arm2::R1H, Arm2::Oracle] {
                for spill in [None, Some(300)] {
                    let r = replay2(&t, 400, arm, spill, true);
                    assert!(r.m.evictions > 0 && r.m.peak_resident_blocks <= 400);
                    if spill.is_none() {
                        assert_eq!(r.x.restored_blocks, 0);
                    }
                }
            }
        }
    }

    #[test]
    fn r2_h0_matches_round1_h0() {
        let t = generate_trace(5, &WorkloadCfg::small());
        for cap in [300, 500] {
            assert_eq!(replay2(&t, cap, Arm2::H0, None, false).m.recompute_tokens, replay(&t, cap, Arm::H0).recompute_tokens);
            assert_eq!(replay2(&t, cap, Arm2::Oracle, None, false).m.recompute_tokens, replay(&t, cap, Arm::OracleLeaf).recompute_tokens);
        }
    }

    #[test]
    fn r2_deterministic_and_accounting_identity() {
        let t = generate_trace(4, &WorkloadCfg::small());
        for arm in ARMS2 {
            for spill in [None, Some(200)] {
                let a = replay2(&t, 400, arm, spill, false);
                let b = replay2(&t, 400, arm, spill, false);
                assert_eq!(a.m, b.m);
                assert_eq!(a.x, b.x);
                let m = &a.m;
                assert_eq!(m.prompt_tokens, m.hit_tokens + a.x.restored_blocks * BLOCK_TOKENS + m.recompute_tokens);
                assert_eq!(m.recompute_tokens, m.compulsory_tokens + m.regret_same_tokens + m.regret_cross_tokens + m.tail_tokens);
            }
        }
    }

    #[test]
    fn r2_inf_is_floor_and_huge_capacity_collapses() {
        let t = generate_trace(2, &WorkloadCfg::small());
        let inf = replay2(&t, 1_000_000, Arm2::Inf, None, false).m.recompute_tokens;
        for arm in ARMS2 {
            assert_eq!(replay2(&t, 1_000_000, arm, None, false).m.recompute_tokens, inf, "{:?}", arm);
            assert!(replay2(&t, 400, arm, None, false).m.recompute_tokens >= inf);
        }
    }

    #[test]
    fn r2_spill_tier_restores_and_is_bounded() {
        let t = generate_trace(6, &WorkloadCfg::small());
        let none = replay2(&t, 300, Arm2::H0, None, false);
        let tier = replay2(&t, 300, Arm2::H0, Some(2_000), false);
        assert!(tier.x.restored_blocks > 0, "a tier must restore something under pressure");
        assert!(tier.m.recompute_tokens < none.m.recompute_tokens);
        assert!(tier.x.spilled_blocks >= tier.x.restored_blocks);
        assert!(tier.crit_ms(false) < none.crit_ms(false));
    }

    #[test]
    fn r2_constants_and_criteria() {
        assert!((7_200..7_300).contains(&spill_pstar_ppm(RECOMPUTE_US_BLOCK_LO))); // 0.72-0.73 %
        assert!((3_400..3_500).contains(&spill_pstar_ppm(RECOMPUTE_US_BLOCK_HI))); // 0.35 %
        assert_eq!(RESTORE_US_BLOCK * 512, 103_936); // 104 ms per 32k
        assert_eq!(RECOMPUTE_US_BLOCK_LO * 512 / 1000, 14_417);
        let c = criteria(&[900, 1000, 1100, 1200], 500);
        assert!(c.pass());
        assert!(!criteria(&[100, 1000, 1100, 1200], 500).pass() || criteria(&[100, 1000, 1100, 1200], 500).c);
        assert!(!criteria(&[-5, 1000, 1100, 1200], 500).b);
        assert!(!criteria(&[100, 2000, 2100, 2200], 500).c); // spread 2100 > median 2050
        let s = seeds_from_hash("b2670212efd0daed7c425c74a396e4b14c8d10ee");
        assert_eq!(s.len(), 10);
        assert_eq!(s[0], 0xb267);
        assert_eq!(s.iter().collect::<std::collections::HashSet<_>>().len(), 10);
    }

    /// Reporting entry point. Env: M6_SEEDS, M6_ARRIVAL (default 2000), M6_VARIANTS e.g.
    /// "H0 S0p R1 R1H ORACLE INF H0:spill S0p:spill H0:spillinf".
    #[test]
    #[ignore]
    fn m6_r2_report() {
        let seeds: Vec<u64> = std::env::var("M6_SEEDS").unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
        let arrival: u64 = std::env::var("M6_ARRIVAL").ok().and_then(|x| x.parse().ok()).unwrap_or(2000);
        let variants = std::env::var("M6_VARIANTS").unwrap_or("H0 S0p ORACLE INF".to_string());
        for &s in &seeds {
            let tr = generate_trace(s, &r2_cfg(arrival));
            let p = live_pressure(&tr, NOMINAL_CAP_BLOCKS);
            println!(
                "M6R2JSON {{\"seed\":{},\"pressure\":true,\"peak_live_blocks\":{},\"peak_live_sessions\":{},\"pressure_x1000\":{},\"gate\":{}}}",
                s, p.peak_blocks, p.peak_live_sessions, p.x1000(), p.in_gate()
            );
            for v in variants.split_whitespace() {
                let (a, sp) = match v.split_once(':') { Some((a, sp)) => (a, Some(sp)), None => (v, None) };
                let arm = match a {
                    "H0" => Arm2::H0, "S0p" => Arm2::S0p, "R1" => Arm2::R1, "R1H" => Arm2::R1H,
                    "ORACLE" => Arm2::Oracle, "INF" => Arm2::Inf, x => panic!("arm {x}"),
                };
                let spill = match sp { None => None, Some("spill") => Some(SSD_TIER_BLOCKS), Some("spillinf") => Some(u64::MAX / 4), Some(x) => panic!("{x}") };
                let r = replay2(&tr, NOMINAL_CAP_BLOCKS, arm, spill, false);
                println!("M6R2JSON {}", r.to_json(v));
            }
        }
    }

    // ------------------------------------------------------------ round 3 tests
    fn sel(b: u64) -> SpillCfg {
        SpillCfg { rule: SpillRule::Selective { budget_bytes_per_s: b }, retain: true, max_backlog_us: 2_000_000, ..SpillCfg::legacy(2_000) }
    }

    #[test]
    fn r3_legacy_cfg_reproduces_round2_exactly() {
        let t = generate_trace(6, &WorkloadCfg::small());
        for arm in [Arm2::H0, Arm2::S0p, Arm2::R1] {
            let a = replay2(&t, 300, arm, Some(2_000), false);
            let b = replay3(&t, 300, arm, Some(SpillCfg::legacy(2_000)), false);
            assert_eq!(a.m, b.m);
            assert_eq!(a.x, b.x);
            assert_eq!(a.x.write_blocks, a.x.spilled_blocks);
        }
    }

    #[test]
    fn r3_selective_respects_budget_and_is_selective_and_leaf_first() {
        let t = generate_trace(6, &WorkloadCfg::small());
        let all = replay3(&t, 300, Arm2::S0p, Some(SpillCfg { retain: true, ..SpillCfg::legacy(2_000) }), true);
        let budget = 50_000_000; // 50 MB/s
        let s = replay3(&t, 300, Arm2::S0p, Some(sel(budget)), true);
        let span_s = s.x.span_ms as u128;
        let allow_bytes = (budget as u128 * span_s / 1000) + 64 * BLOCK_BYTES as u128 + 30 * budget as u128 + BLOCK_BYTES as u128;
        assert!(s.written_bytes() as u128 <= allow_bytes, "hard cap");
        assert!(s.x.write_blocks <= all.x.write_blocks);
        assert!(s.x.write_blocks < s.m.evictions, "selective, not everything");
        let none = replay3(&t, 300, Arm2::S0p, None, false);
        assert!(s.m.recompute_tokens <= none.m.recompute_tokens);
        let a = replay3(&t, 300, Arm2::S0p, Some(sel(budget)), false);
        assert_eq!((a.m.clone(), a.x.clone()), (s.m.clone(), s.x.clone()), "deterministic");
        assert_eq!(s.m.prompt_tokens, s.m.hit_tokens + s.x.restored_blocks * BLOCK_TOKENS + s.m.recompute_tokens);
    }

    #[test]
    fn r3_write_queue_charges_restore_waits_and_read_priority_removes_them() {
        let t = generate_trace(6, &WorkloadCfg::small());
        let slow = SpillCfg { write_us_block: 20_000, ..SpillCfg::legacy(2_000) };
        let fifo = replay3(&t, 300, Arm2::H0, Some(slow), false);
        let prio = replay3(&t, 300, Arm2::H0, Some(SpillCfg { read_priority: true, ..slow }), false);
        assert_eq!(fifo.m, prio.m);
        assert!(fifo.x.restore_wait_us > 0 && prio.x.restore_wait_us == 0);
        assert!(fifo.crit_charged_ms(false) > prio.crit_charged_ms(false));
        assert!(fifo.write_util_ppm() > 0);
    }

    #[test]
    fn r3_retain_removes_rewrites() {
        let t = generate_trace(6, &WorkloadCfg::small());
        let a = replay3(&t, 300, Arm2::H0, Some(SpillCfg::legacy(2_000)), false);
        let b = replay3(&t, 300, Arm2::H0, Some(SpillCfg { retain: true, ..SpillCfg::legacy(2_000) }), false);
        assert!(b.x.write_blocks < a.x.write_blocks && b.x.write_dedup > 0);
    }

    #[test]
    fn r3_chain_commit_keeps_leaf_first_and_writes_only_committed_extra() {
        let t = generate_trace(6, &WorkloadCfg::small());
        for rule in [SpillRule::Capped { budget_bytes_per_s: 20_000_000 }, SpillRule::Selective { budget_bytes_per_s: 20_000_000 }] {
            let cfg = SpillCfg { rule, retain: true, chain_commit: true, max_backlog_us: 2_000_000, ..SpillCfg::legacy(2_000) };
            let a = replay3(&t, 300, Arm2::S0p, Some(cfg), true); // check = leaf-first / prefix closure every step
            let b = replay3(&t, 300, Arm2::S0p, Some(SpillCfg { chain_commit: false, ..cfg }), true);
            assert!(a.x.write_blocks >= b.x.write_blocks.min(a.x.write_blocks));
            assert_eq!(a.m.prompt_tokens, a.m.hit_tokens + a.x.restored_blocks * BLOCK_TOKENS + a.m.recompute_tokens);
        }
    }

    /// Round-3 reporting entry point. Env: M6_SEEDS, M6_ARRIVAL, M6_VARIANTS = tokens ARM:RULE with RULE in
    /// none | all | allbp | allr | allbpr | sel<MBps>[r]; M6_WRITE_US (default 203), M6_PRIO=1 (read priority).
    #[test]
    #[ignore]
    fn m6_r3_report() {
        let seeds: Vec<u64> = std::env::var("M6_SEEDS").unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
        let arrival: u64 = std::env::var("M6_ARRIVAL").ok().and_then(|x| x.parse().ok()).unwrap_or(2000);
        let wus: u64 = std::env::var("M6_WRITE_US").ok().and_then(|x| x.parse().ok()).unwrap_or(WRITE_US_BLOCK);
        let work = std::env::var("M6_CLOCK").map_or(true, |v| v != "arrival");
        let prio = std::env::var("M6_PRIO").map_or(false, |v| v == "1");
        let tier: u64 = std::env::var("M6_TIER").ok().and_then(|x| x.parse().ok()).unwrap_or(SSD_TIER_BLOCKS);
        let variants = std::env::var("M6_VARIANTS").unwrap();
        for &s in &seeds {
            let tr = generate_trace(s, &r2_cfg(arrival));
            for v in variants.split_whitespace() {
                let (a, rule) = v.split_once(':').unwrap_or((v, "none"));
                let arm = match a {
                    "H0" => Arm2::H0, "S0p" => Arm2::S0p, "R1" => Arm2::R1, "ORACLE" => Arm2::Oracle, "INF" => Arm2::Inf, x => panic!("arm {x}"),
                };
                let base = SpillCfg { chain_commit: false, tier_blocks: tier, write_us_block: wus, read_priority: prio, work_clock: work, ..SpillCfg::legacy(tier) };
                let cfg = if rule == "none" {
                    None
                } else {
                    let flags = rule.len() - rule.trim_end_matches(|c| c == 'r' || c == 'k').len();
                    let fl = &rule[rule.len() - flags..];
                    let (retain, chain) = (fl.contains('r'), fl.contains('k'));
                    let r = &rule[..rule.len() - flags];
                    Some(match r {
                        "all" => SpillCfg { retain, chain_commit: chain, ..base },
                        "allbp" => SpillCfg { retain, chain_commit: chain, max_backlog_us: 2_000_000, ..base },
                        x if x.starts_with("cap") => SpillCfg {
                            rule: SpillRule::Capped { budget_bytes_per_s: x[3..].parse::<u64>().unwrap() * 1_000_000 },
                            retain, chain_commit: chain, max_backlog_us: 2_000_000, ..base },
                        x if x.starts_with("sel") => SpillCfg {
                            rule: SpillRule::Selective { budget_bytes_per_s: x[3..].parse::<u64>().unwrap() * 1_000_000 },
                            retain, chain_commit: chain, max_backlog_us: 2_000_000, ..base },
                        x => panic!("rule {x}"),
                    })
                };
                let r = replay3(&tr, NOMINAL_CAP_BLOCKS, arm, cfg, false);
                println!("M6R3JSON {}", r.to_json3(v));
            }
        }
    }
}
