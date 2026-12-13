//! M6 round 1: storage-policy HEADROOM / POWER simulation (GPU-free, deterministic).
//! Evidence label: COMPONENT-TESTED (simulation of the KV prefix cache, NOT the live engine).
//! Spec: docs/RT_STORAGE_POLICY_DESIGN.md. Why: docs/RT_CONTEXT_TRIE_AUDIT.md (D1 no power, D2
//! no sharing, D3 no open-session notion). Report: evidence/rt-m6/HEADROOM.md.
//!
//! Everything is integer arithmetic; there are no clocks and no floating point. A trace is a pure
//! function of (seed, WorkloadCfg). A replay is a pure function of (trace, capacity, arm).
//!
//! # Pre-stated decision rule (frozen BEFORE any measurement; see HEADROOM.md section 1)
//! Candidate workload `WorkloadCfg::w1()` at the nominal capacity `NOMINAL_CAP_BLOCKS`, dev seeds
//! `DEV_SEEDS` (>= 5). Let gap(seed) = (R_H0 - R_ORACLE) / R_H0 in basis points, R = recomputed
//! prefill tokens. Verdict GO iff ALL of
//!   (a) median gap >= `GO_MIN_MEDIAN_GAP_BP` (500 bp = 5.00 %, the audit's HP1 threshold),
//!   (b) min gap > 0 on every seed,
//!   (c) min gap >= `GO_SPREAD_MULT` (2) x (max gap - min gap)   [margin clearly above seed noise].
//! Otherwise NO-GO: no leaf-first eviction policy can win on this workload; the output is a
//! recorded negative result and a redesigned workload, not an implementation.
//! Workload validity gate (a property of the workload, not a policy result): the unbounded-cache
//! (INF) peak residency must be between `PRESSURE_MIN_X100` and `PRESSURE_MAX_X100` percent of
//! capacity on every seed, otherwise the workload is invalid and is re-parameterised (arrival
//! rate only) without reading any policy gap.
//!
//! # Model
//! Blocks of `BLOCK_TOKENS` tokens. A block id is a chain hash of (parent id, content id), the
//! same structure as `pages::BlockManager` (a shared prefix yields shared ids). A request walks
//! its prompt blocks from the root, stops at the first miss, recomputes the rest, then caches its
//! prompt and decode blocks. Requests are processed atomically in arrival order (no batching or
//! concurrency effects: those are arm-independent and out of scope). Arrival times are fixed by
//! the trace with a nominal service time (200 ms + 25 ms/decoded token), identical for all arms.
//! Segments are block-aligned in the shared trunk (system -> documents -> tool_schema); the
//! per-session region starts on a block boundary. Unique per-session content is never shared.
//!
//! Arms: H0 leaf-first LRU (control). S0 session-aware leaf-first: evict the leaf whose owning
//! session has the largest idle / (EWMA inter-request gap) ratio (open-session tails are
//! protected by a small ratio; heterogeneous think times are normalised; no future knowledge).
//! ORACLE-leaf: evict the leaf whose next reuse is furthest in the future (headroom ceiling for
//! leaf-first policies; empirically, not provably, <= H0). INF: unbounded cache = compulsory floor.
//!
//! # Closed-form bounds (also in HEADROOM.md)
//! See `QWEN36_KV_BYTES_PER_TOKEN`, `usable_budget_blocks`, `spill_breakeven_ppm`,
//! `gdn_snapshot_overhead_ppm`, `knapsack_density`.

use std::collections::{BTreeSet, HashMap};

pub const BLOCK_TOKENS: u64 = 64;

// ---------------------------------------------------------------- closed-form bounds
/// KV bytes per token = attention layers x 2 (K,V) x kv heads x head_dim x dtype bytes.
pub const fn kv_bytes_per_token(attn_layers: u64, kv_heads: u64, head_dim: u64, dtype_bytes: u64) -> u64 {
    attn_layers * 2 * kv_heads * head_dim * dtype_bytes
}
/// Qwen3.6Cyber: 10 attention layers x 2 x 2 heads x 256 dims x 2 B = 20,480 B/token.
pub const QWEN36_KV_BYTES_PER_TOKEN: u64 = kv_bytes_per_token(10, 2, 256, 2);
/// GDN recurrent state ~31.5 MiB per sequence (independent of context length).
pub const GDN_STATE_BYTES: u64 = 31_500 * 1024 * 1024 / 1000;
/// Usable KV budget ~15.4 GiB (48 GiB machine, 18.63 GiB weights, OS and scratch headroom).
pub const USABLE_KV_BUDGET_BYTES: u64 = 15_400 * 1024 * 1024 * 1024 / 1000;
pub const BLOCK_BYTES: u64 = BLOCK_TOKENS * QWEN36_KV_BYTES_PER_TOKEN;
pub fn usable_budget_blocks() -> u64 {
    USABLE_KV_BUDGET_BYTES / BLOCK_BYTES
}
pub fn usable_budget_tokens() -> u64 {
    USABLE_KV_BUDGET_BYTES / QWEN36_KV_BYTES_PER_TOKEN
}
/// Nominal pool capacity of the candidate workload: the real KV budget in 64-token blocks (12,615).
pub const NOMINAL_CAP_BLOCKS: u64 = 12_615;

/// Spill beats drop iff restore cost < recompute cost (per hit).
pub fn spill_beats_recompute(restore_ms: u64, recompute_ms: u64) -> bool {
    restore_ms < recompute_ms
}
/// Break-even reuse probability (ppm) for spilling a block: spill pays iff
/// P * (recompute - restore) > write, i.e. P* = write / (recompute - restore). Writes are
/// asynchronous (off the critical path), so `write_ms` is the amortised SSD write cost.
/// Returns 1_000_000 (never) when restore >= recompute.
pub fn spill_breakeven_ppm(write_ms: u64, restore_ms: u64, recompute_ms: u64) -> u64 {
    if restore_ms >= recompute_ms {
        return 1_000_000;
    }
    (write_ms * 1_000_000 / (recompute_ms - restore_ms)).min(1_000_000)
}
/// GDN snapshot overhead relative to the KV it covers when a snapshot is taken every
/// `every_tokens` tokens: state_bytes / (every_tokens x kv_bytes_per_token), in ppm.
pub fn gdn_snapshot_overhead_ppm(every_tokens: u64) -> u64 {
    GDN_STATE_BYTES * 1_000_000 / (every_tokens * QWEN36_KV_BYTES_PER_TOKEN)
}
/// Knapsack density V/bytes, V = P(reuse) x C(tokens), P in ppm: tokens-saved per MiB x 1e6/1e6.
/// For equal-size blocks the ordering is by P x C alone.
pub fn knapsack_density(p_ppm: u64, recompute_tokens: u64, bytes: u64) -> u128 {
    (p_ppm as u128 * recompute_tokens as u128 * (1 << 20)) / bytes as u128
}

// ---------------------------------------------------------------- RNG (integer only)
#[derive(Clone)]
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in lo..=hi.
    pub fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.next() % (hi - lo + 1)
    }
    /// Integer exponential with the given mean (piecewise-linear log2, mean within ~5 %).
    pub fn exp(&mut self, mean: u64) -> u64 {
        let u = ((self.next() >> 48) | 1) & 0xFFFF; // 1..=65535
        let u = u.max(1);
        let e = 63 - u.leading_zeros() as u64;
        let l = e * 1024 + (((u - (1 << e)) << 10) >> e);
        let neg = 16 * 1024 - l.min(16 * 1024);
        mean * neg * 693 / (1024 * 1000)
    }
    pub fn exp_capped(&mut self, floor: u64, mean: u64, cap: u64) -> u64 {
        (floor + self.exp(mean)).min(cap)
    }
}

fn mix(a: u64, b: u64) -> u64 {
    let mut z = a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)) | 1
}

// ---------------------------------------------------------------- workload
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    System = 0,
    ToolSchema,
    Document,
    UserTurn,
    AssistantTurn,
    ToolCall,
    ToolResult,
}
pub const KINDS: [Kind; 7] = [
    Kind::System,
    Kind::ToolSchema,
    Kind::Document,
    Kind::UserTurn,
    Kind::AssistantTurn,
    Kind::ToolCall,
    Kind::ToolResult,
];
impl Kind {
    pub fn name(self) -> &'static str {
        ["system", "tool_schema", "document", "user_turn", "assistant_turn", "tool_call", "tool_result"][self as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Interactive,
    Agent,
    OneShot,
}

#[derive(Clone, Debug)]
pub struct WorkloadCfg {
    pub sessions: u32,
    pub mean_arrival_ms: u64,
    pub interactive_pct: u64,
    pub agent_pct: u64, // remainder = one-shot RAG
    pub doc_library: u64,
}
impl WorkloadCfg {
    /// Candidate workload W1 (documented assumptions, uncalibrated against recorded traces):
    /// 45 % interactive chat/coding (3-10 turns, 0-2 tool loops/turn, think time ~ 3 s + Exp(22 s)),
    /// 40 % autonomous agents (1-3 turns, 5-20 tool loops/turn, tool latency ~ 0.3 s + Exp(1.2 s)),
    /// 15 % one-shot RAG (1-2 turns over 2-3 shared documents, think ~ 5 s + Exp(35 s)).
    /// Canonical prefix: system (3 variants, 2k tok) -> documents (library of 48 with Zipf(1)
    /// popularity, 2k-12k tok, sorted by id) -> tool_schema (4 variants, 1k tok) -> session turns.
    pub fn w1() -> Self {
        WorkloadCfg { sessions: 400, mean_arrival_ms: 3_000, interactive_pct: 45, agent_pct: 40, doc_library: 48 }
    }
    pub fn small() -> Self {
        WorkloadCfg { sessions: 40, mean_arrival_ms: 3_000, interactive_pct: 45, agent_pct: 40, doc_library: 12 }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Req {
    pub t_ms: u64,
    pub ctx_len: u64,
    pub decode_len: u64,
    /// Round 2: true iff this request's decode is a tool_call (a tool_result request follows).
    pub tool_call: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Session {
    pub class_id: u8,
    pub trunk_blocks: u64,
    pub reqs: Vec<Req>,
    /// Chain-hash block ids for blocks 0..max_blocks.
    pub nodes: Vec<u64>,
    pub kinds: Vec<Kind>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trace {
    pub seed: u64,
    pub sessions: Vec<Session>,
    /// (session index, request index) sorted by (t_ms, session, request).
    pub order: Vec<(u32, u32)>,
}

struct Seg {
    start: u64,
    end: u64,
    kind: Kind,
}

pub fn service_ms(decode: u64) -> u64 {
    200 + decode * 25
}

fn gen_session(rng: &mut Rng, cfg: &WorkloadCfg, start_ms: u64) -> Session {
    let r = rng.range(0, 99);
    let class = if r < cfg.interactive_pct {
        Class::Interactive
    } else if r < cfg.interactive_pct + cfg.agent_pct {
        Class::Agent
    } else {
        Class::OneShot
    };
    // Trunk: system -> documents -> tool_schema.
    let mut contents: Vec<u64> = Vec::new();
    let mut segs: Vec<Seg> = Vec::new();
    let push_trunk = |segs: &mut Vec<Seg>, contents: &mut Vec<u64>, kind: Kind, tag: u64, id: u64, blocks: u64| {
        let start = contents.len() as u64 * BLOCK_TOKENS;
        for j in 0..blocks {
            contents.push(mix(mix(tag, id), j));
        }
        segs.push(Seg { start, end: contents.len() as u64 * BLOCK_TOKENS, kind });
    };
    let sv = { let x = rng.range(0, 99); if x < 70 { 0 } else if x < 90 { 1 } else { 2 } };
    push_trunk(&mut segs, &mut contents, Kind::System, 0xA, sv, 32);
    let n_docs = match class {
        Class::Interactive => { let x = rng.range(0, 99); if x < 40 { 0 } else if x < 90 { 1 } else { 2 } }
        Class::Agent => rng.range(1, 2),
        Class::OneShot => rng.range(2, 3),
    };
    let weights: Vec<u64> = (0..cfg.doc_library).map(|r| 1000 / (r + 1)).collect();
    let total: u64 = weights.iter().sum();
    let mut docs: Vec<u64> = Vec::new();
    for _ in 0..(8 * n_docs) {
        if docs.len() as u64 == n_docs {
            break;
        }
        let mut x = rng.range(0, total - 1);
        let mut d = 0;
        for (i, w) in weights.iter().enumerate() {
            if x < *w { d = i as u64; break; }
            x -= *w;
        }
        if !docs.contains(&d) {
            docs.push(d);
        }
    }
    docs.sort();
    for d in &docs {
        push_trunk(&mut segs, &mut contents, Kind::Document, 0xB, *d, 32 + mix(0xE, *d) % 160);
    }
    let tv = rng.range(0, 3);
    push_trunk(&mut segs, &mut contents, Kind::ToolSchema, 0xC, tv, 16);
    let trunk_blocks = contents.len() as u64;
    let mut pos = trunk_blocks * BLOCK_TOKENS;

    let (turns, think_floor, think_mean, tool_floor, tool_mean, tr_mean, tr_cap) = match class {
        Class::Interactive => (rng.range(3, 10), 3_000, 22_000, 500, 1_000, 900, 8_000),
        Class::Agent => (rng.range(1, 3), 2_000, 6_000, 300, 1_200, 1_500, 12_000),
        Class::OneShot => (rng.range(1, 2), 5_000, 35_000, 500, 1_000, 900, 8_000),
    };
    let mut t = start_ms;
    let mut reqs: Vec<Req> = Vec::new();
    for turn in 0..turns {
        if turn > 0 {
            t += rng.exp_capped(think_floor, think_mean, 20 * think_mean);
        }
        let a = rng.exp_capped(30, 150, 1_500);
        segs.push(Seg { start: pos, end: pos + a, kind: Kind::UserTurn });
        pos += a;
        let loops = match class {
            Class::Interactive => rng.range(0, 2),
            Class::Agent => rng.range(5, 20),
            Class::OneShot => 0,
        };
        for l in 0..=loops {
            if l > 0 {
                t += rng.exp_capped(tool_floor, tool_mean, 10 * tool_mean);
                let a = rng.exp_capped(150, tr_mean, tr_cap);
                segs.push(Seg { start: pos, end: pos + a, kind: Kind::ToolResult });
                pos += a;
            }
            let last = l == loops;
            let (dk, d) = if last {
                (Kind::AssistantTurn, rng.exp_capped(120, 350, 2_500))
            } else {
                (Kind::ToolCall, rng.exp_capped(40, 80, 400))
            };
            reqs.push(Req { t_ms: t, ctx_len: pos, decode_len: d, tool_call: !last });
            segs.push(Seg { start: pos, end: pos + d, kind: dk });
            pos += d;
            t += service_ms(d);
        }
    }
    let nb = pos / BLOCK_TOKENS;
    let sid_tag = rng.next();
    let mut nodes = Vec::with_capacity(nb as usize);
    let mut kinds = Vec::with_capacity(nb as usize);
    let mut prev = 0u64;
    for i in 0..nb {
        let content = if i < trunk_blocks { contents[i as usize] } else { mix(mix(0xD, sid_tag), i) };
        prev = mix(prev, content);
        nodes.push(prev);
        let s = i * BLOCK_TOKENS;
        let k = segs.iter().find(|g| g.start <= s && s < g.end).map(|g| g.kind).unwrap_or(Kind::AssistantTurn);
        kinds.push(k);
    }
    Session {
        class_id: match class { Class::Interactive => 0, Class::Agent => 1, Class::OneShot => 2 },
        trunk_blocks,
        reqs,
        nodes,
        kinds,
    }
}

pub fn generate_trace(seed: u64, cfg: &WorkloadCfg) -> Trace {
    let mut rng = Rng::new(seed);
    let mut sessions = Vec::new();
    let mut start = 0u64;
    for _ in 0..cfg.sessions {
        start += rng.exp(cfg.mean_arrival_ms);
        sessions.push(gen_session(&mut rng, cfg, start));
    }
    let mut order: Vec<(u64, u32, u32)> = Vec::new();
    for (si, s) in sessions.iter().enumerate() {
        for (k, r) in s.reqs.iter().enumerate() {
            order.push((r.t_ms, si as u32, k as u32));
        }
    }
    order.sort();
    Trace { seed, sessions, order: order.into_iter().map(|(_, s, k)| (s, k)).collect() }
}

// ---------------------------------------------------------------- replay
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    H0,
    S0,
    OracleLeaf,
    Inf,
}
impl Arm {
    pub fn name(self) -> &'static str {
        match self {
            Arm::H0 => "H0",
            Arm::S0 => "S0",
            Arm::OracleLeaf => "ORACLE-leaf",
            Arm::Inf => "INF",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Metrics {
    pub arm: &'static str,
    pub seed: u64,
    pub cap_blocks: u64,
    pub requests: u64,
    pub prompt_tokens: u64,
    /// PRIMARY: prompt tokens that had to be prefilled (= compulsory + regret + tail).
    pub recompute_tokens: u64,
    pub hit_tokens: u64,
    pub hit_same_tokens: u64,
    pub hit_cross_tokens: u64,
    pub compulsory_tokens: u64,
    pub regret_same_tokens: u64,
    pub regret_cross_tokens: u64,
    pub tail_tokens: u64,
    pub evictions: u64,
    pub evictions_by_kind: [u64; 7],
    /// [kind][0 = same-session, 1 = cross-session] regret tokens.
    pub regret_by_kind: [[u64; 2]; 7],
    pub peak_resident_blocks: u64,
    pub sum_resident_blocks: u64,
}
impl Metrics {
    pub fn peak_resident_bytes(&self) -> u64 {
        self.peak_resident_blocks * BLOCK_BYTES
    }
    pub fn mean_resident_bytes(&self) -> u64 {
        if self.requests == 0 { 0 } else { self.sum_resident_blocks / self.requests * BLOCK_BYTES }
    }
    pub fn to_json(&self) -> String {
        let arr = |f: &dyn Fn(usize) -> String| {
            KINDS.iter().enumerate().map(|(i, k)| format!("\"{}\":{}", k.name(), f(i))).collect::<Vec<_>>().join(",")
        };
        format!(
            "{{\"arm\":\"{}\",\"seed\":{},\"cap_blocks\":{},\"requests\":{},\"prompt_tokens\":{},\"recompute_tokens\":{},\"hit_tokens\":{},\"hit_same_tokens\":{},\"hit_cross_tokens\":{},\"compulsory_tokens\":{},\"regret_same_tokens\":{},\"regret_cross_tokens\":{},\"tail_tokens\":{},\"evictions\":{},\"peak_resident_bytes\":{},\"mean_resident_bytes\":{},\"evictions_by_kind\":{{{}}},\"regret_same_by_kind\":{{{}}},\"regret_cross_by_kind\":{{{}}},\"label\":\"COMPONENT-TESTED simulation\"}}",
            self.arm, self.seed, self.cap_blocks, self.requests, self.prompt_tokens, self.recompute_tokens,
            self.hit_tokens, self.hit_same_tokens, self.hit_cross_tokens, self.compulsory_tokens,
            self.regret_same_tokens, self.regret_cross_tokens, self.tail_tokens, self.evictions,
            self.peak_resident_bytes(), self.mean_resident_bytes(),
            arr(&|i| self.evictions_by_kind[i].to_string()),
            arr(&|i| self.regret_by_kind[i][0].to_string()),
            arr(&|i| self.regret_by_kind[i][1].to_string()),
        )
    }
}

struct Node {
    parent: u64,
    kind: Kind,
    last: u32,
    children: u32,
    owner: u32,
    pin: u32,
}

const PRIOR_GAP_MS: u64 = 10_000;
const MIN_GAP_MS: u64 = 200;

struct Sim<'a> {
    trace: &'a Trace,
    arm: Arm,
    cap: u64,
    nodes: HashMap<u64, Node>,
    leaves: BTreeSet<u64>,
    evicted: HashMap<u64, u32>,
    touches: HashMap<u64, Vec<u32>>,
    sess_last_ms: Vec<u64>,
    sess_gap: Vec<u64>,
    m: Metrics,
}

impl<'a> Sim<'a> {
    fn new(trace: &'a Trace, cap: u64, arm: Arm) -> Self {
        let ns = trace.sessions.len();
        let mut touches: HashMap<u64, Vec<u32>> = HashMap::new();
        if arm == Arm::OracleLeaf {
            for (n0, &(si, k)) in trace.order.iter().enumerate() {
                let s = &trace.sessions[si as usize];
                let pb = s.reqs[k as usize].ctx_len / BLOCK_TOKENS;
                for i in 0..pb as usize {
                    touches.entry(s.nodes[i]).or_default().push(n0 as u32 + 1);
                }
            }
        }
        Sim {
            trace,
            arm,
            cap: if arm == Arm::Inf { u64::MAX } else { cap },
            nodes: HashMap::new(),
            leaves: BTreeSet::new(),
            evicted: HashMap::new(),
            touches,
            sess_last_ms: vec![0; ns],
            sess_gap: vec![PRIOR_GAP_MS; ns],
            m: Metrics {
                arm: arm.name(), seed: trace.seed, cap_blocks: cap, requests: 0, prompt_tokens: 0,
                recompute_tokens: 0, hit_tokens: 0, hit_same_tokens: 0, hit_cross_tokens: 0,
                compulsory_tokens: 0, regret_same_tokens: 0, regret_cross_tokens: 0, tail_tokens: 0,
                evictions: 0, evictions_by_kind: [0; 7], regret_by_kind: [[0; 2]; 7],
                peak_resident_blocks: 0, sum_resident_blocks: 0,
            },
        }
    }

    /// Choose a leaf to evict: never pinned by the current request, never an interior node.
    fn pick(&self, tick: u32, now_ms: u64) -> Option<u64> {
        let mut best: Option<(u64, &Node)> = None;
        for &id in &self.leaves {
            let n = &self.nodes[&id];
            if n.pin == tick {
                continue;
            }
            let better = match best {
                None => true,
                Some((bid, b)) => match self.arm {
                    Arm::H0 | Arm::Inf => (n.last, id) < (b.last, bid),
                    Arm::S0 => {
                        let idle_n = now_ms.saturating_sub(self.sess_last_ms[n.owner as usize]) as u128;
                        let idle_b = now_ms.saturating_sub(self.sess_last_ms[b.owner as usize]) as u128;
                        let gn = self.sess_gap[n.owner as usize] as u128;
                        let gb = self.sess_gap[b.owner as usize] as u128;
                        let (l, r) = (idle_n * gb, idle_b * gn); // idle/gap, larger = evict first
                        if l != r { l > r } else { (n.last, id) < (b.last, bid) }
                    }
                    Arm::OracleLeaf => {
                        let nu = self.next_use(id, tick);
                        let bu = self.next_use(bid, tick);
                        if nu != bu { nu > bu } else { (n.last, id) < (b.last, bid) }
                    }
                },
            };
            if better {
                best = Some((id, n));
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

    fn evict(&mut self, id: u64) {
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
        self.evicted.insert(id, n.owner);
        self.m.evictions += 1;
        self.m.evictions_by_kind[n.kind as usize] += 1;
    }

    fn step(&mut self, n0: usize, check: bool) {
        let tick = n0 as u32 + 1;
        let (si, k) = self.trace.order[n0];
        let trace = self.trace;
        let sess = &trace.sessions[si as usize];
        let req = &sess.reqs[k as usize];
        let now = req.t_ms;
        // S0 session statistics, from information available at arrival only.
        if k > 0 {
            let obs = (now - self.sess_last_ms[si as usize]).max(MIN_GAP_MS);
            self.sess_gap[si as usize] = if k == 1 { obs } else { (self.sess_gap[si as usize] + obs) / 2 };
        }
        self.sess_last_ms[si as usize] = now;
        let pb = (req.ctx_len / BLOCK_TOKENS) as usize;
        let fb = ((req.ctx_len + req.decode_len) / BLOCK_TOKENS) as usize;
        // 1. longest cached prefix
        let mut m = 0usize;
        while m < pb {
            match self.nodes.get_mut(&sess.nodes[m]) {
                Some(n) => {
                    let same = n.owner == si;
                    n.last = tick;
                    n.pin = tick;
                    n.owner = si;
                    if same { self.m.hit_same_tokens += BLOCK_TOKENS } else { self.m.hit_cross_tokens += BLOCK_TOKENS }
                    m += 1;
                }
                None => break,
            }
        }
        self.m.requests += 1;
        self.m.prompt_tokens += req.ctx_len;
        self.m.hit_tokens += m as u64 * BLOCK_TOKENS;
        let tail = req.ctx_len - pb as u64 * BLOCK_TOKENS;
        self.m.tail_tokens += tail;
        self.m.recompute_tokens += req.ctx_len - m as u64 * BLOCK_TOKENS;
        // 2. classify misses: compulsory (never cached / dropped by nobody) vs regret (evicted before)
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
        // 3. cache prompt + decode blocks, evicting leaves as needed
        for i in m..fb {
            let id = sess.nodes[i];
            if let Some(n) = self.nodes.get_mut(&id) {
                n.last = tick;
                n.pin = tick;
                continue;
            }
            while self.nodes.len() as u64 >= self.cap {
                match self.pick(tick, now) {
                    Some(v) => self.evict(v),
                    None => break,
                }
            }
            if self.nodes.len() as u64 >= self.cap {
                break; // nothing evictable: the remaining blocks are not cached
            }
            let parent = if i == 0 { 0 } else { sess.nodes[i - 1] };
            if parent != 0 {
                let p = self.nodes.get_mut(&parent).expect("chain parent cached");
                p.children += 1;
                self.leaves.remove(&parent);
            }
            self.evicted.remove(&id);
            self.nodes.insert(id, Node { parent, kind: sess.kinds[i], last: tick, children: 0, owner: si, pin: tick });
            self.leaves.insert(id);
        }
        let r = self.nodes.len() as u64;
        self.m.peak_resident_blocks = self.m.peak_resident_blocks.max(r);
        self.m.sum_resident_blocks += r;
        if check {
            self.check_invariants();
        }
    }

    /// Prefix-closure + leaf-set consistency + capacity.
    fn check_invariants(&self) {
        let mut kids: HashMap<u64, u32> = HashMap::new();
        for (id, n) in &self.nodes {
            if n.parent != 0 {
                assert!(self.nodes.contains_key(&n.parent), "orphaned node: parent evicted while child cached");
                *kids.entry(n.parent).or_default() += 1;
            }
            assert_eq!(self.leaves.contains(id), n.children == 0, "leaf set inconsistent");
        }
        for (id, n) in &self.nodes {
            assert_eq!(kids.get(id).copied().unwrap_or(0), n.children, "child count");
        }
        assert!(self.nodes.len() as u64 <= self.cap);
    }
}

pub fn replay(trace: &Trace, cap_blocks: u64, arm: Arm) -> Metrics {
    replay_checked(trace, cap_blocks, arm, false)
}
pub fn replay_checked(trace: &Trace, cap_blocks: u64, arm: Arm, check: bool) -> Metrics {
    let mut sim = Sim::new(trace, cap_blocks, arm);
    for n0 in 0..trace.order.len() {
        sim.step(n0, check);
    }
    sim.m
}

// ---------------------------------------------------------------- headroom analysis
pub const DEV_SEEDS: [u64; 7] = [201, 202, 203, 204, 205, 206, 207];
pub const GO_MIN_MEDIAN_GAP_BP: i64 = 500;
pub const GO_SPREAD_MULT: i64 = 2;
pub const PRESSURE_MIN_X100: u64 = 150;
pub const PRESSURE_MAX_X100: u64 = 400;

pub fn gap_bp(h0: u64, other: u64) -> i64 {
    if h0 == 0 { 0 } else { ((h0 as i128 - other as i128) * 10_000 / h0 as i128) as i64 }
}
pub fn median(v: &[i64]) -> i64 {
    let mut s = v.to_vec();
    s.sort();
    let n = s.len();
    if n % 2 == 1 { s[n / 2] } else { (s[n / 2 - 1] + s[n / 2]) / 2 }
}

#[derive(Clone, Debug)]
pub struct SeedRow {
    pub seed: u64,
    pub h0: Metrics,
    pub s0: Metrics,
    pub oracle: Metrics,
    pub inf: Metrics,
}
impl SeedRow {
    pub fn oracle_gap_bp(&self) -> i64 { gap_bp(self.h0.recompute_tokens, self.oracle.recompute_tokens) }
    pub fn s0_gap_bp(&self) -> i64 { gap_bp(self.h0.recompute_tokens, self.s0.recompute_tokens) }
    /// INF peak residency as a percentage of capacity (workload validity gate).
    pub fn pressure_x100(&self) -> u64 { self.inf.peak_resident_blocks * 100 / self.h0.cap_blocks }
}

pub fn run_seed(seed: u64, cfg: &WorkloadCfg, cap: u64) -> SeedRow {
    let trace = generate_trace(seed, cfg);
    SeedRow {
        seed,
        h0: replay(&trace, cap, Arm::H0),
        s0: replay(&trace, cap, Arm::S0),
        oracle: replay(&trace, cap, Arm::OracleLeaf),
        inf: replay(&trace, cap, Arm::Inf),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verdict {
    pub go: bool,
    pub valid_workload: bool,
    pub median_gap_bp: i64,
    pub min_gap_bp: i64,
    pub max_gap_bp: i64,
    pub spread_bp: i64,
    pub s0_median_bp: i64,
    pub s0_min_bp: i64,
    pub s0_max_bp: i64,
}
pub fn verdict(rows: &[SeedRow]) -> Verdict {
    let g: Vec<i64> = rows.iter().map(|r| r.oracle_gap_bp()).collect();
    let s: Vec<i64> = rows.iter().map(|r| r.s0_gap_bp()).collect();
    let (mn, mx) = (*g.iter().min().unwrap(), *g.iter().max().unwrap());
    let med = median(&g);
    let spread = mx - mn;
    let valid = rows.iter().all(|r| (PRESSURE_MIN_X100..=PRESSURE_MAX_X100).contains(&r.pressure_x100()));
    Verdict {
        go: rows.len() >= 5 && valid && med >= GO_MIN_MEDIAN_GAP_BP && mn > 0 && mn >= GO_SPREAD_MULT * spread,
        valid_workload: valid,
        median_gap_bp: med,
        min_gap_bp: mn,
        max_gap_bp: mx,
        spread_bp: spread,
        s0_median_bp: median(&s),
        s0_min_bp: *s.iter().min().unwrap(),
        s0_max_bp: *s.iter().max().unwrap(),
    }
}

// ---------------------------------------------------------------- tests
#[cfg(test)]
mod tests {
    use super::*;

    const ARMS: [Arm; 4] = [Arm::H0, Arm::S0, Arm::OracleLeaf, Arm::Inf];

    #[test]
    fn trace_is_reproducible_and_seed_sensitive() {
        let a = generate_trace(7, &WorkloadCfg::small());
        let b = generate_trace(7, &WorkloadCfg::small());
        let c = generate_trace(8, &WorkloadCfg::small());
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(a.order.len() > 100);
        // sorted by arrival time
        let ts: Vec<u64> = a.order.iter().map(|&(s, k)| a.sessions[s as usize].reqs[k as usize].t_ms).collect();
        assert!(ts.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn replay_is_deterministic() {
        let t = generate_trace(3, &WorkloadCfg::small());
        for arm in ARMS {
            assert_eq!(replay(&t, 600, arm), replay(&t, 600, arm), "{:?}", arm);
        }
    }

    #[test]
    fn leaf_first_invariant_never_orphans_and_capacity_holds() {
        for seed in 1..=3 {
            let t = generate_trace(seed, &WorkloadCfg::small());
            for arm in [Arm::H0, Arm::S0, Arm::OracleLeaf] {
                let m = replay_checked(&t, 400, arm, true); // asserts after every request
                assert!(m.evictions > 0, "pressure expected");
                assert!(m.peak_resident_blocks <= 400);
            }
        }
    }

    #[test]
    fn accounting_identity() {
        let t = generate_trace(5, &WorkloadCfg::small());
        for arm in ARMS {
            let m = replay(&t, 500, arm);
            assert_eq!(m.prompt_tokens, m.hit_tokens + m.recompute_tokens);
            assert_eq!(m.recompute_tokens, m.compulsory_tokens + m.regret_same_tokens + m.regret_cross_tokens + m.tail_tokens);
            assert_eq!(m.hit_tokens, m.hit_same_tokens + m.hit_cross_tokens);
            let by_kind: u64 = m.regret_by_kind.iter().map(|r| r[0] + r[1]).sum();
            assert_eq!(by_kind, m.regret_same_tokens + m.regret_cross_tokens);
        }
    }

    #[test]
    fn inf_is_floor_and_oracle_not_worse_than_h0() {
        // INF is a true lower bound. ORACLE <= H0 is empirical (Belady-style greedy on a prefix
        // tree is not a theorem); this test pins it on several seeds and capacities.
        for seed in 1..=4 {
            let t = generate_trace(seed, &WorkloadCfg::small());
            for cap in [300, 500, 900] {
                let h0 = replay(&t, cap, Arm::H0).recompute_tokens;
                let s0 = replay(&t, cap, Arm::S0).recompute_tokens;
                let or = replay(&t, cap, Arm::OracleLeaf).recompute_tokens;
                let inf = replay(&t, cap, Arm::Inf).recompute_tokens;
                assert!(inf <= or && inf <= h0 && inf <= s0, "seed {seed} cap {cap}");
                assert!(or <= h0, "ORACLE {or} > H0 {h0} (seed {seed} cap {cap})");
            }
        }
    }

    #[test]
    fn huge_capacity_collapses_all_arms_to_compulsory() {
        let t = generate_trace(2, &WorkloadCfg::small());
        let inf = replay(&t, 1_000_000, Arm::Inf).recompute_tokens;
        for arm in [Arm::H0, Arm::S0, Arm::OracleLeaf] {
            let m = replay(&t, 1_000_000, arm);
            assert_eq!(m.recompute_tokens, inf);
            assert_eq!(m.evictions, 0);
        }
    }

    #[test]
    fn workload_has_documented_sharing_structure() {
        let t = generate_trace(9, &WorkloadCfg::small());
        let inf = replay(&t, 1_000_000, Arm::Inf);
        assert!(inf.hit_cross_tokens > 0, "shared system/document prefixes must produce cross-session hits");
        assert!(inf.hit_same_tokens > inf.hit_cross_tokens, "session continuation dominates, as in the audit");
        // every session starts with a system block drawn from <= 3 variants
        let heads: std::collections::HashSet<u64> = t.sessions.iter().map(|s| s.nodes[0]).collect();
        assert!(heads.len() <= 3);
        // tool loops exist: some session has many requests per user turn
        assert!(t.sessions.iter().any(|s| s.reqs.len() > 8));
        // idle gaps are real: some inter-request gap exceeds 3 s in a session
        assert!(t.sessions.iter().any(|s| s.reqs.windows(2).any(|w| w[1].t_ms - w[0].t_ms > 3_000)));
    }

    #[test]
    fn closed_form_bounds() {
        assert_eq!(QWEN36_KV_BYTES_PER_TOKEN, 20_480);
        assert_eq!(GDN_STATE_BYTES, 33_030_144);
        assert_eq!(usable_budget_blocks(), NOMINAL_CAP_BLOCKS);
        assert!((807_000..808_000).contains(&usable_budget_tokens()));
        assert!(spill_beats_recompute(104, 14_500));
        assert!(!spill_beats_recompute(104, 80));
        // write ~ restore assumed 104 ms: P* = 104/(14500-104) = 0.72 %; 30 s -> 0.35 %
        assert!((7_000..7_300).contains(&spill_breakeven_ppm(104, 0, 14_500)));
        assert!((3_400..3_600).contains(&spill_breakeven_ppm(104, 0, 30_000)));
        // a GDN snapshot per 4096 tokens costs ~39 % of the KV it covers
        assert!((390_000..395_000).contains(&gdn_snapshot_overhead_ppm(4096)));
    }

    #[test]
    fn knapsack_order_is_prefix_closed_for_monotone_reach() {
        // P(reach depth j) is non-increasing along a chain, equal block cost: sorting by V = P x C
        // yields a down-set, so leaf-first loses nothing against the unconstrained knapsack.
        let p = [900_000u64, 700_000, 700_000, 400_000, 100_000];
        let mut idx: Vec<usize> = (0..p.len()).collect();
        idx.sort_by_key(|&i| std::cmp::Reverse(knapsack_density(p[i], BLOCK_TOKENS, BLOCK_BYTES)));
        for keep in 1..=p.len() {
            let set: std::collections::BTreeSet<usize> = idx[..keep].iter().copied().collect();
            assert!(set.iter().enumerate().all(|(n, &i)| i == n || p[i] == p[n]), "not a down-set at keep={keep}");
        }
    }

    /// Reporting entry point (run by scripts/bench/m6_policy_headroom.sh; not part of the normal
    /// suite because it replays the full W1 workload). Env: M6_SEEDS="201 202 ...", M6_CAP_BLOCKS, M6_SESSIONS.
    #[test]
    #[ignore]
    fn m6_headroom_report() {
        let seeds: Vec<u64> = match std::env::var("M6_SEEDS") {
            Ok(s) => s.split_whitespace().map(|x| x.parse().unwrap()).collect(),
            Err(_) => DEV_SEEDS.to_vec(),
        };
        let cap: u64 = std::env::var("M6_CAP_BLOCKS").ok().and_then(|x| x.parse().ok()).unwrap_or(NOMINAL_CAP_BLOCKS);
        let mut cfg = WorkloadCfg::w1();
        if let Some(n) = std::env::var("M6_SESSIONS").ok().and_then(|x| x.parse().ok()) {
            cfg.sessions = n;
        }
        let mut rows = Vec::new();
        for s in seeds {
            let r = run_seed(s, &cfg, cap);
            for m in [&r.h0, &r.s0, &r.oracle, &r.inf] {
                println!("M6JSON {}", m.to_json());
            }
            println!(
                "M6JSON {{\"seed\":{},\"oracle_gap_bp\":{},\"s0_gap_bp\":{},\"pressure_x100\":{}}}",
                s, r.oracle_gap_bp(), r.s0_gap_bp(), r.pressure_x100()
            );
            rows.push(r);
        }
        let v = verdict(&rows);
        println!(
            "M6JSON {{\"summary\":true,\"cap_blocks\":{},\"seeds\":{},\"go\":{},\"valid_workload\":{},\"oracle_gap_bp\":{{\"median\":{},\"min\":{},\"max\":{},\"spread\":{}}},\"s0_gap_bp\":{{\"median\":{},\"min\":{},\"max\":{}}}}}",
            cap, rows.len(), v.go, v.valid_workload, v.median_gap_bp, v.min_gap_bp, v.max_gap_bp, v.spread_bp,
            v.s0_median_bp, v.s0_min_bp, v.s0_max_bp
        );
    }
}
