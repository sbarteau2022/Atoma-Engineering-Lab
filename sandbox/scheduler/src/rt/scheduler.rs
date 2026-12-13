//! Recurrent scheduler for the rt engine. Evidence label: PROPOSED.
//! Design: docs/RT_SCHEDULER_DESIGN.md.
//!
//! [`SchedulerCore`] is a synchronous, deterministic state machine: it decides
//! every step plan from its own state and the engine's results, with no clock,
//! no awaits and only ordered collections, so the same submissions and the
//! same engine results always produce the same plans. [`driver`] (feature
//! `rt-engine`) is the recurrent tokio loop that feeds it and awaits the
//! engine.
//!
//! v2/v3 policy (M3): FCFS admission with lazy per-block page assignment and
//! recompute preemption of the most recently admitted sequence, decode-first
//! step building, exact-prefix caching with block-aligned recurrent snapshots,
//! and eviction of refcount-0 cached blocks through a [`PagePolicy`].

use super::abi::{self, rt_page_ref, rt_snapshot_ref};
use super::ctx_trie::{ContextTrie, NodeHash, NodeKind, NodeRecord};
use super::determinism::{derive_seed, Mode};
use super::m6_hazard::{HazardStats, SessionHazard, SessionPolicyConfig, SpillVerdict, NO_SESSION};
use super::pages::{BlockHash, BlockManager};
use super::plan::{PlanLimits, Sampling, SeqStep, StepPlan};
use super::policy::{PageMeta, PagePolicy, Placement, PlacementCtx};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::ops::Range;

/// Static scheduler configuration. `page_tokens`, `page_count`,
/// `snapshot_count`, `vocab_size` and `has_recurrent` must match the engine.
#[derive(Clone, Debug, PartialEq)]
pub struct SchedulerConfig {
    pub page_tokens: u32,
    pub page_count: u32,
    pub snapshot_count: u32,
    pub vocab_size: u32,
    pub has_recurrent: bool,
    pub mode: Mode,
    /// Sequences admitted at once.
    pub max_running: usize,
    /// Sequences per step plan (<= 256).
    pub max_seqs_per_step: usize,
    /// Query tokens per step plan.
    pub token_budget: u32,
    /// Prefill tokens per sequence per step.
    pub prefill_chunk: u32,
    pub prefix_cache: bool,
}

/// VelServe-style weighted, context-aware step budget (pure integer, deterministic).
///
/// In flat mode (`decode_weight = 1, prefill_weight = 1, context_block_weight = 0`),
/// each query token costs 1 unit and the step budget equals `cfg.token_budget`.
/// When weighted, decode tokens and prefill tokens carry distinct weights, and
/// each sequence's KV context depth (`computed / page_tokens` blocks) adds a
/// context cost so deep-context steps throttle prefill chunks to prevent decode jitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepBudget {
    /// Cost per decode token (`pending == 1`). Default: 1.
    pub decode_weight: u32,
    /// Cost per prefill token (`pending > 1`). Default: 1.
    pub prefill_weight: u32,
    /// Extra cost per cached KV block (`computed / page_tokens`) touched by a sequence. Default: 0.
    pub context_block_weight: u32,
}

impl StepBudget {
    pub const FLAT: Self = Self { decode_weight: 1, prefill_weight: 1, context_block_weight: 0 };
}

impl Default for StepBudget {
    fn default() -> Self {
        Self::FLAT
    }
}

/// How a request samples. Seeded draws use
/// `derive_seed(seed, request_id, generated_index)`, independent of batching.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RequestSampling {
    Greedy,
    Seeded { seed: u64, temperature: f32, top_p: f32, top_k: u32 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    /// Unique among live requests; also the engine `seq_id`.
    pub id: u64,
    pub prompt: Vec<u32>,
    /// >= 1.
    pub max_new_tokens: u32,
    pub sampling: RequestSampling,
    pub stop_tokens: Vec<u32>,
    /// Anything besides tokens that changes K/V (model identity, adapter,
    /// template). Requests only share cached blocks with equal salt.
    pub cache_salt: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Length,
    Stop,
    /// The engine reported this `RT_*` status for the sequence.
    Engine(i32),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Completion {
    pub id: u64,
    /// Generated tokens (including a stop token, if one ended the request).
    pub tokens: Vec<u32>,
    pub reason: FinishReason,
    /// Prompt tokens served from the prefix cache.
    pub prefix_hit_tokens: u32,
    /// Engine steps this request took part in.
    pub steps: u32,
}

/// The engine's answer for one sequence of a step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeqResult {
    pub seq_id: u64,
    pub tokens: Vec<u32>,
    pub status: i32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SchedStats {
    pub steps: u64,
    pub admitted: u64,
    pub finished: u64,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub prefix_hit_tokens: u64,
    pub evicted_pages: u64,
    /// Victims the policy wanted on a host tier; dropped in v1.
    pub host_placements_dropped: u64,
    pub cached_snapshots: u64,
    pub evicted_snapshots: u64,
    /// Blocks put back into the prefix cache by [`SchedulerCore::adopt_block`].
    pub adopted_blocks: u64,
    /// Recompute preemptions triggered by lazy page assignment (M3).
    pub preemptions: u64,
}

/// Persistence work the core asks its driver to do (sans-IO). Emitted only
/// after [`SchedulerCore::set_persist`]`(true)`. The driver must execute the
/// queue from [`SchedulerCore::take_io`] after `complete_step` and before the
/// next `next_step`: only then are the named page and snapshot unpinned and
/// guaranteed to still hold the block / state they name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IoAction {
    /// A full block entered the prefix cache on `page`.
    PersistBlock {
        hash: BlockHash,
        parent: Option<BlockHash>,
        block_index: u32,
        tokens: Vec<u32>,
        salt: Vec<u8>,
        page: rt_page_ref,
        /// Typed context node owning the block's last token (None: untyped tail).
        node: Option<NodeHash>,
    },
    /// The recurrent state at the end of block `hash` was cached in `snap`.
    PersistSnapshot { hash: BlockHash, snap: rt_snapshot_ref },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchedError(pub String);

impl fmt::Display for SchedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "scheduler: {}", self.0)
    }
}

impl std::error::Error for SchedError {}

fn serr<T>(m: impl Into<String>) -> Result<T, SchedError> {
    Err(SchedError(m.into()))
}

fn pkey(p: rt_page_ref) -> (u32, u32) {
    (p.index, p.generation)
}

fn skey(s: rt_snapshot_ref) -> (u32, u32) {
    (s.index, s.generation)
}

struct Seq {
    req: Request,
    /// Prompt followed by generated tokens.
    tokens: Vec<u32>,
    /// Tokens whose K/V and state are computed (the next context_len).
    computed: u32,
    /// Block table: cached pages acquired at admission, then lazily assigned own pages.
    pages: Vec<rt_page_ref>,
    /// Chain hashes of the full blocks accounted so far.
    hashes: Vec<BlockHash>,
    /// Current recurrent state (None before the first step).
    snap: Option<rt_snapshot_ref>,
    /// Snapshot slots this sequence owns (2 for recurrent models).
    own_snaps: Vec<rt_snapshot_ref>,
    generated: u32,
    prefix_hit: u32,
    steps: u32,
}

impl Seq {
    fn pending(&self) -> u32 {
        self.tokens.len() as u32 - self.computed
    }
}

/// What the core remembers about each cached block (for leaf-first eviction
/// and for restart).
#[derive(Clone, Debug)]
struct BlockInfo {
    parent: Option<BlockHash>,
    tokens: Vec<u32>,
    salt: Vec<u8>,
    node: Option<NodeHash>,
    /// Cached children (blocks whose parent is this block).
    children: u32,
}

/// A cached block as a restart needs it (parents before children).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedBlock {
    pub hash: BlockHash,
    pub parent: Option<BlockHash>,
    pub tokens: Vec<u32>,
    pub salt: Vec<u8>,
    pub node: Option<NodeHash>,
    /// Engine page currently holding the block (differs across a restart).
    pub page: rt_page_ref,
}

struct CachedSnap {
    snap: rt_snapshot_ref,
    /// Sequences whose current state is this snapshot.
    users: u32,
    last_access: u64,
}

struct InFlightEntry {
    seq_id: u64,
    query_len: u32,
    out: Option<rt_snapshot_ref>,
}

struct InFlight {
    plan_id: u64,
    entries: Vec<InFlightEntry>,
}

/// Deterministic synchronous scheduling core. See the module docs.
pub struct SchedulerCore {
    cfg: SchedulerConfig,
    policy: Box<dyn PagePolicy>,
    free_pages: BTreeSet<(u32, u32)>,
    free_snaps: BTreeSet<(u32, u32)>,
    all_pages: usize,
    all_snaps: usize,
    blocks: BlockManager,
    /// Mirror of successful registrations (we are the only BlockManager caller).
    cached_pages: BTreeMap<(u32, u32), BlockHash>,
    hash_page: BTreeMap<BlockHash, rt_page_ref>,
    meta: BTreeMap<(u32, u32), PageMeta>,
    snap_cache: BTreeMap<BlockHash, CachedSnap>,
    waiting: VecDeque<Request>,
    /// Running sequences in admission order.
    running: Vec<Seq>,
    in_flight: Option<InFlight>,
    tick: u64,
    next_plan_id: u64,
    stats: SchedStats,
    persist: bool,
    emit_logits: bool,
    io: Vec<IoAction>,
    /// L1 typed trie (never authorizes reuse; see ctx_trie).
    trie: ContextTrie,
    /// Live request id -> typed node path with token ranges.
    paths: BTreeMap<u64, Vec<(NodeHash, Range<u32>)>>,
    /// Original prompt length per live request (preserved across preemption).
    orig_prompt_len: BTreeMap<u64, usize>,
    /// Prior generated token count before preemption (for seeded RNG parity).
    generated_offset: BTreeMap<u64, u32>,
    blocks_info: BTreeMap<BlockHash, BlockInfo>,
    /// Only cached leaves are eviction candidates (default true).
    leaf_first: bool,
    /// Weighted, context-aware step budget (VelServe).
    step_budget: StepBudget,
    /// B4 item (a): optional calibrated token budget (None = cfg.token_budget).
    budget_override: Option<u32>,
    /// B4 item (b), default off: budget-sized, page-aligned recurrent prefill chunks.
    recurrent_budget_chunks: bool,
    /// B4 item (c), default off: superpage handout (contiguous runs of 2^k base pages).
    superpage_alloc: bool,
    /// B4 item (c): band governor choosing k (used only when superpage_alloc is on).
    sp_gov: super::b4_superpage::SuperpageGovernor,
    /// B4 c-fix: id of the last completed step; measured receipts are accepted only for it.
    last_plan_id: Option<u64>,
    /// B4 item (d), default off: shortest-remaining-first prefill order.
    srpt_prefill: bool,
    /// B4 item (e), default off: prefix-hit-aware waiting order.
    prefix_hit_order: bool,
    /// Requests re-queued by preemption at the front of `waiting`.
    requeued: BTreeSet<u64>,
    /// Waiting requests that are not re-queued: block-chain hashes and the current
    /// exact-prefix hit key (the order key used by the hit-order reorder).
    wait_hits: BTreeMap<u64, WaitHit>,
    /// Waiting request ids indexed by each block-chain hash of their prompt.
    chain_index: BTreeMap<BlockHash, BTreeSet<u64>>,
    /// Lookups issued by the hit-order reorder (test observability).
    hit_recomputes: u64,
    /// Audit only: every evicted block, when enabled.
    eviction_log: Option<Vec<EvictedBlock>>,
    /// M6 round 3, default OFF (None): S0' hazard-correct session-aware eviction order and, when its
    /// config carries a spill budget, the selective spill decision. See `m6_hazard`.
    haz: Option<SessionHazard>,
    /// Request id -> session id (`bind_session`); only populated while `haz` is on.
    req_session: BTreeMap<u64, u64>,
    /// Spill actions decided at eviction (`PersistBlock` / `PersistSnapshot`); the driver must drain
    /// them right after `next_step` and BEFORE executing that plan (the victim's page may be rewritten
    /// by the plan itself).
    spill_io: Vec<IoAction>,
}

/// Waiting request state for the hit-order reorder (B4 item e).
struct WaitHit {
    chain: Vec<BlockHash>,
    key: usize,
}

/// Exact-prefix hit key for a block chain, computed exactly as `lookup` does:
/// leading blocks that are cached, then (recurrent) truncated to the last block
/// that has a snapshot.
fn hit_key(
    hash_page: &BTreeMap<BlockHash, rt_page_ref>,
    snap_cache: &BTreeMap<BlockHash, CachedSnap>,
    recurrent: bool,
    chain: &[BlockHash],
) -> usize {
    let mut k = 0;
    while k < chain.len() && hash_page.contains_key(&chain[k]) {
        k += 1;
    }
    if recurrent {
        while k > 0 && !snap_cache.contains_key(&chain[k - 1]) {
            k -= 1;
        }
    }
    k
}

/// Audit record of one evicted block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvictedBlock {
    pub hash: BlockHash,
    pub kind: Option<NodeKind>,
    pub node: Option<NodeHash>,
    pub prefix_depth: u32,
    pub hits: u64,
}

impl SchedulerCore {
    /// `pages` and `snapshots` are every engine page/snapshot this scheduler
    /// may use, allocated by the caller and owned by the core from now on.
    pub fn new(
        cfg: SchedulerConfig,
        pages: Vec<rt_page_ref>,
        snapshots: Vec<rt_snapshot_ref>,
        policy: Box<dyn PagePolicy>,
    ) -> Result<Self, SchedError> {
        if cfg.page_tokens == 0 || !cfg.page_tokens.is_power_of_two() {
            return serr("page_tokens must be a power of two");
        }
        if cfg.max_running == 0 || cfg.max_seqs_per_step == 0 || cfg.max_seqs_per_step > 256 {
            return serr("max_running >= 1 and 1 <= max_seqs_per_step <= 256 required");
        }
        if cfg.token_budget == 0 || cfg.prefill_chunk == 0 || cfg.vocab_size == 0 {
            return serr("token_budget, prefill_chunk and vocab_size must be > 0");
        }
        let free_pages: BTreeSet<_> = pages.iter().map(|&p| pkey(p)).collect();
        let free_snaps: BTreeSet<_> = snapshots.iter().map(|&s| skey(s)).collect();
        if free_pages.len() != pages.len() || free_snaps.len() != snapshots.len() {
            return serr("duplicate page or snapshot refs");
        }
        if pages.iter().any(|p| p.generation == 0 || p.index >= cfg.page_count)
            || snapshots.iter().any(|s| s.generation == 0 || s.index >= cfg.snapshot_count)
        {
            return serr("page/snapshot refs must be live and inside the engine pool");
        }
        if cfg.has_recurrent && snapshots.len() < 2 {
            return serr("recurrent models need at least 2 snapshots");
        }
        let page_tokens = cfg.page_tokens;
        Ok(Self {
            cfg,
            policy,
            all_pages: free_pages.len(),
            all_snaps: free_snaps.len(),
            free_pages,
            free_snaps,
            blocks: BlockManager::new(page_tokens),
            cached_pages: BTreeMap::new(),
            hash_page: BTreeMap::new(),
            meta: BTreeMap::new(),
            snap_cache: BTreeMap::new(),
            waiting: VecDeque::new(),
            running: Vec::new(),
            in_flight: None,
            tick: 0,
            next_plan_id: 1,
            stats: SchedStats::default(),
            persist: false,
            emit_logits: false,
            io: Vec::new(),
            trie: ContextTrie::new(),
            paths: BTreeMap::new(),
            orig_prompt_len: BTreeMap::new(),
            generated_offset: BTreeMap::new(),
            blocks_info: BTreeMap::new(),
            leaf_first: true,
            step_budget: StepBudget::FLAT,
            budget_override: None,
            recurrent_budget_chunks: false,
            superpage_alloc: false,
            sp_gov: super::b4_superpage::SuperpageGovernor::new(0, 4, 2, 8, 2, 1),
            last_plan_id: None,
            srpt_prefill: false,
            prefix_hit_order: false,
            requeued: BTreeSet::new(),
            wait_hits: BTreeMap::new(),
            chain_index: BTreeMap::new(),
            hit_recomputes: 0,
            eviction_log: None,
            haz: None,
            req_session: BTreeMap::new(),
            spill_io: Vec::new(),
        })
    }

    pub fn stats(&self) -> SchedStats {
        self.stats
    }

    /// Configure VelServe-style weighted, context-aware step budgeting.
    /// B4 item (a): cap the per-step token budget with a calibrated value (None: off).
    pub fn set_budget_override(&mut self, n: Option<u32>) {
        self.budget_override = n;
    }

    /// B4 item (b): true = recurrent chunks take the largest page multiple within the
    /// budget and start on a page boundary; false (default) = page-sized chunks.
    pub fn set_recurrent_budget_chunks(&mut self, on: bool) {
        self.recurrent_budget_chunks = on;
    }

    /// B4 item (c): superpage handout behind the band governor (default off).
    pub fn set_superpage_alloc(&mut self, on: bool) {
        self.superpage_alloc = on;
    }

    /// M6 round 3: S0' session-aware eviction (default None = off = exactly the configured `PagePolicy`).
    /// `Some(cfg)` replaces victim selection by the hazard-correct order (leaf-first still enforced by
    /// the candidate filter) and, with `cfg.spill`, replaces creation-time `PersistBlock` writes by
    /// selective spill-at-eviction (`take_spill_io`). The core reads no clock: the caller feeds
    /// `note_session_clock`, `bind_session` (before `submit`) and `note_session_done`.
    pub fn set_session_policy(&mut self, cfg: Option<SessionPolicyConfig>) {
        self.haz = cfg.map(SessionHazard::new);
        if self.haz.is_none() {
            self.req_session.clear();
            self.spill_io.clear();
        }
    }

    /// Associate request `id` with `session` (call before `submit`). No-op while the policy is off.
    pub fn bind_session(&mut self, request_id: u64, session: u64) {
        if self.haz.is_some() {
            self.req_session.insert(request_id, session);
        }
    }

    /// Caller's logical time in milliseconds (monotone; never read from a clock here).
    pub fn note_session_clock(&mut self, now_ms: u64) {
        if let Some(h) = self.haz.as_mut() {
            h.set_now(now_ms);
        }
    }

    /// A request of `session` completed at `end_ms`; `tool_call` = its decode ended in an unanswered
    /// tool call (the session is then expected back within seconds).
    pub fn note_session_done(&mut self, session: u64, tool_call: bool, end_ms: u64) {
        if let Some(h) = self.haz.as_mut() {
            h.on_done(session, tool_call, end_ms);
        }
    }

    /// Spill actions decided during the last `next_step`(s); empty while the policy or its spill is off.
    pub fn take_spill_io(&mut self) -> Vec<IoAction> {
        std::mem::take(&mut self.spill_io)
    }

    pub fn session_policy_stats(&self) -> Option<HazardStats> {
        self.haz.as_ref().map(|h| h.stats())
    }

    fn spill_gates_persist(&self) -> bool {
        self.haz.as_ref().is_some_and(|h| h.spill_enabled())
    }

    /// S0' victim: the candidate with the largest eviction key (ties: oldest access, then page index).
    fn hazard_pick(&mut self, candidates: &[PageMeta]) -> Vec<(rt_page_ref, Placement)> {
        let mut haz = self.haz.take().expect("hazard policy on");
        let mut best: Option<(u128, PageMeta)> = None;
        for m in candidates {
            let key = m.hash.map_or(u128::MAX, |h| haz.evict_key(&h));
            let better = match &best {
                None => true,
                Some((bk, bm)) => {
                    key > *bk
                        || (key == *bk
                            && (m.last_access, m.page.index, m.page.generation) < (bm.last_access, bm.page.index, bm.page.generation))
                }
            };
            if better {
                best = Some((key, *m));
            }
        }
        self.haz = Some(haz);
        best.map(|(_, m)| vec![(m.page, Placement::Drop)]).unwrap_or_default()
    }

    /// B4 item (d): shortest-remaining-first ordering of the prefill phase (default off).
    pub fn set_srpt_prefill(&mut self, on: bool) {
        self.srpt_prefill = on;
    }

    /// B4 item (e): prefix-hit-aware waiting order (default off).
    pub fn set_prefix_hit_order(&mut self, on: bool) {
        self.prefix_hit_order = on;
    }

    /// B4 c-fix: feed the superpage governor one measured step receipt (microseconds)
    /// for the last completed step. The core reads no clock; the caller measures.
    /// Each receipt counts once; a receipt for any other plan is rejected.
    pub fn observe_step_receipt(&mut self, plan_id: u64, measured_us: u64) -> Result<(), SchedError> {
        match self.last_plan_id {
            Some(p) if p == plan_id => {}
            other => return serr(format!("receipt for plan {plan_id}, last completed is {other:?}")),
        }
        self.last_plan_id = None;
        self.sp_gov.observe(measured_us);
        Ok(())
    }

    pub fn set_step_budget(&mut self, budget: StepBudget) {
        self.step_budget = budget;
    }

    pub fn step_budget(&self) -> StepBudget {
        self.step_budget
    }

    /// Ask the engine for the final-row logits of every sequence of every step (evidence runs; off by default).
    pub fn set_emit_logits(&mut self, on: bool) {
        self.emit_logits = on;
    }

    /// Emit [`IoAction`]s for newly cached blocks and boundary states.
    pub fn set_persist(&mut self, on: bool) {
        self.persist = on;
    }

    /// Drain pending persistence work (oldest first).
    pub fn take_io(&mut self) -> Vec<IoAction> {
        std::mem::take(&mut self.io)
    }

    /// Restart path: put a restored full block back into the prefix cache.
    ///
    /// Only while idle. The chain hash is recomputed from `parent`, `tokens`
    /// and `salt`, so a record can never be adopted under the wrong identity;
    /// `parent` must already be cached (prefix closure) and `tokens` must be
    /// exactly one block. Returns the hash, the page the caller must fill with
    /// the block's bytes and, when `with_snapshot` on a recurrent model, the
    /// snapshot slot the caller must fill with the state at the block's end.
    /// The block is cached with refcount 0 (evictable), like a block whose
    /// request ended. The caller must write the bytes before the next
    /// `next_step`; on a write failure it must stop using this core.
    pub fn adopt_block(
        &mut self,
        parent: Option<BlockHash>,
        tokens: &[u32],
        salt: &[u8],
        with_snapshot: bool,
    ) -> Result<(BlockHash, rt_page_ref, Option<rt_snapshot_ref>), SchedError> {
        self.adopt_block_typed(parent, tokens, salt, with_snapshot, None)
    }

    /// [`adopt_block`](Self::adopt_block) with the block's owning typed node,
    /// which must already be in the trie (import it first).
    pub fn adopt_block_typed(
        &mut self,
        parent: Option<BlockHash>,
        tokens: &[u32],
        salt: &[u8],
        with_snapshot: bool,
        node: Option<NodeHash>,
    ) -> Result<(BlockHash, rt_page_ref, Option<rt_snapshot_ref>), SchedError> {
        if let Some(n) = node {
            if self.trie.get(&n).is_none() {
                return serr("adopt_block: owning node is not in the trie");
            }
        }
        if !self.is_idle() {
            return serr("adopt_block: scheduler is not idle");
        }
        if !self.cfg.prefix_cache {
            return serr("adopt_block: prefix cache is off");
        }
        if tokens.len() != self.cfg.page_tokens as usize {
            return serr("adopt_block: tokens must be exactly one block");
        }
        if let Some(t) = tokens.iter().find(|&&t| t >= self.cfg.vocab_size) {
            return serr(format!("adopt_block: token {t} >= vocab_size"));
        }
        let depth = match parent {
            None => 0u32,
            Some(p) => match self.hash_page.get(&p) {
                Some(&pp) => self.meta.get(&pkey(pp)).map_or(0, |m| m.prefix_depth) + 1,
                None => return serr("adopt_block: parent block is not cached"),
            },
        };
        let hash = BlockManager::chain_hash(parent.as_ref(), tokens, salt);
        if self.hash_page.contains_key(&hash) {
            return serr("adopt_block: block already cached");
        }
        let want_snap = with_snapshot && self.cfg.has_recurrent;
        // Keep two snapshots free so a request can still be admitted.
        if self.free_pages.is_empty() || (want_snap && self.free_snaps.len() <= 2) {
            return serr("adopt_block: no free page or snapshot");
        }
        let page = self.pop_page();
        let k = pkey(page);
        self.blocks.register_full_block(hash, page);
        self.cached_pages.insert(k, hash);
        self.hash_page.insert(hash, page); self.note_cache_change(hash);
        self.tick += 1;
        let kind = node.and_then(|n| self.trie.get(&n)).map(|n| n.kind);
        self.meta.insert(k, PageMeta { page, hash: Some(hash), last_access: self.tick, hits: 0, prefix_depth: depth, node, kind });
        self.policy.on_access(page, self.tick);
        self.note_cached(hash, parent, tokens.to_vec(), salt.to_vec(), node);
        let snap = if want_snap {
            let s = self.pop_snap();
            self.snap_cache.insert(hash, CachedSnap { snap: s, users: 0, last_access: self.tick }); self.note_cache_change(hash);
            Some(s)
        } else {
            None
        };
        self.stats.adopted_blocks += 1;
        Ok((hash, page, snap))
    }

    /// Audit only: ids of submitted requests not yet admitted.
    pub fn waiting_ids(&self) -> Vec<u64> {
        self.waiting.iter().map(|r| r.id).collect()
    }

    /// Nothing waiting, running or in flight.
    pub fn is_idle(&self) -> bool {
        self.waiting.is_empty() && self.running.is_empty() && self.in_flight.is_none()
    }

    pub fn has_in_flight(&self) -> bool {
        self.in_flight.is_some()
    }

    /// Free pages + pages held only by the prefix cache (refcount 0).
    pub fn reclaimable_pages(&self) -> usize {
        self.free_pages.len() + self.blocks.evictable().len()
    }

    pub fn free_page_count(&self) -> usize {
        self.free_pages.len()
    }

    pub fn free_snapshot_count(&self) -> usize {
        self.free_snaps.len()
    }

    pub fn cached_snapshot_count(&self) -> usize {
        self.snap_cache.len()
    }

    /// Pages required for the prompt alone (admission never reserves for `max_new_tokens`).
    fn prompt_pages(&self, req: &Request) -> u64 {
        (req.prompt.len() as u64).div_ceil(u64::from(self.cfg.page_tokens))
    }

    /// Validate and queue an untyped request (one `span` node over the prompt).
    pub fn submit(&mut self, req: Request) -> Result<(), SchedError> {
        self.submit_typed(req, &[])
    }

    /// Validate and queue a request with typed spans (contiguous from 0,
    /// inside the prompt; empty = one `span` node). Rejections are final.
    pub fn submit_typed(&mut self, req: Request, spans: &[(NodeKind, Range<u32>)]) -> Result<(), SchedError> {
        if req.prompt.is_empty() {
            return serr(format!("request {}: empty prompt", req.id));
        }
        if req.max_new_tokens == 0 {
            return serr(format!("request {}: max_new_tokens must be >= 1", req.id));
        }
        if let Some(t) = req.prompt.iter().find(|&&t| t >= self.cfg.vocab_size) {
            return serr(format!("request {}: token {t} >= vocab_size", req.id));
        }
        if req.prompt.len() as u64 + u64::from(req.max_new_tokens) > u64::from(u32::MAX) {
            return serr(format!("request {}: positions exceed u32", req.id));
        }
        if let RequestSampling::Seeded { temperature, top_p, .. } = req.sampling {
            if !(temperature.is_finite() && temperature > 0.0 && top_p > 0.0 && top_p <= 1.0) {
                return serr(format!("request {}: seeded sampling needs temperature > 0 and 0 < top_p <= 1", req.id));
            }
        }
        if self.prompt_pages(&req) > self.all_pages as u64 {
            return serr(format!(
                "request {}: prompt needs {} pages, pool has {}",
                req.id,
                self.prompt_pages(&req),
                self.all_pages
            ));
        }
        if self.waiting.iter().any(|r| r.id == req.id) || self.running.iter().any(|s| s.req.id == req.id) {
            return serr(format!("request {}: duplicate live id", req.id));
        }
        // insert_path validates every span before inserting any node.
        let hashes = self
            .trie
            .insert_path(spans, &req.prompt, &req.cache_salt)
            .map_err(|e| SchedError(format!("request {}: {e}", req.id)))?;
        let ranges: Vec<Range<u32>> = if spans.is_empty() {
            std::iter::once(0..req.prompt.len() as u32).collect()
        } else {
            spans.iter().map(|(_, r)| r.clone()).collect()
        };
        self.paths.insert(req.id, hashes.into_iter().zip(ranges).collect());
        self.orig_prompt_len.insert(req.id, req.prompt.len());
        self.generated_offset.insert(req.id, 0);
        self.index_wait(req.id, &req.prompt, &req.cache_salt);
        if let (Some(h), Some(&sess)) = (self.haz.as_mut(), self.req_session.get(&req.id)) {
            h.on_arrival(sess);
        }
        self.waiting.push_back(req);
        Ok(())
    }

    /// Longest usable cached prefix for `req`: (block hashes, pages, snapshot).
    fn lookup(&self, req: &Request) -> (Vec<BlockHash>, Vec<rt_page_ref>, Option<rt_snapshot_ref>) {
        if !self.cfg.prefix_cache {
            return (Vec::new(), Vec::new(), None);
        }
        let pt = self.cfg.page_tokens as usize;
        // At least one prompt token must remain to compute (the step samples).
        let max_blocks = (req.prompt.len() - 1) / pt;
        let mut hits = self.blocks.lookup_prefix(&req.prompt[..max_blocks * pt], &req.cache_salt);
        let mut snap = None;
        if self.cfg.has_recurrent {
            // Recurrent state must resume exactly at the last reused block.
            while let Some((h, _)) = hits.last() {
                if let Some(c) = self.snap_cache.get(h) {
                    snap = Some(c.snap);
                    break;
                }
                hits.pop();
            }
        }
        let hashes = hits.iter().map(|(h, _)| *h).collect();
        let pages = hits.iter().map(|(_, p)| *p).collect();
        (hashes, pages, snap)
    }

    /// Record a newly cached block (parent's child count, restart info).
    fn note_cached(&mut self, hash: BlockHash, parent: Option<BlockHash>, tokens: Vec<u32>, salt: Vec<u8>, node: Option<NodeHash>) {
        if let Some(p) = parent {
            if let Some(pi) = self.blocks_info.get_mut(&p) {
                pi.children += 1;
            }
        }
        self.blocks_info.insert(hash, BlockInfo { parent, tokens, salt, node, children: 0 });
    }

    /// Addresses of the tail typed nodes of running and waiting requests.
    fn frontier(&self) -> Vec<[f64; 4]> {
        let ids = self.running.iter().map(|s| s.req.id).chain(self.waiting.iter().map(|r| r.id));
        ids.filter_map(|id| self.paths.get(&id))
            .filter_map(|p| p.last())
            .filter_map(|(h, _)| self.trie.get(h))
            .map(|n| n.address)
            .collect()
    }

    /// Evict up to `need` refcount-0 cached blocks through the policy. With
    /// `leaf_first`, only blocks without cached children are candidates; a
    /// parent becomes a candidate once its last cached child is gone.
    fn evict_pages(&mut self, need: usize) {
        let mut left = need;
        let frontier = if left > 0 { self.frontier() } else { Vec::new() };
        while left > 0 {
            let candidates: Vec<PageMeta> = self
                .blocks
                .evictable()
                .into_iter()
                .filter(|(h, _)| !self.leaf_first || h.and_then(|h| self.blocks_info.get(&h)).is_none_or(|b| b.children == 0))
                .filter_map(|(_, p)| self.meta.get(&pkey(p)).copied())
                .collect();
            if candidates.is_empty() {
                break;
            }
            let victims = if self.haz.is_some() {
                self.hazard_pick(&candidates)
            } else {
                let ctx = PlacementCtx { frontier: &frontier, trie: &self.trie };
                self.policy.choose_victims_ctx(left.min(candidates.len()), &candidates, &ctx)
            };
            let mut evicted = 0;
            for (page, placement) in victims {
                let k = pkey(page);
                if self.blocks.refcount(page) != 0 || !self.cached_pages.contains_key(&k) {
                    continue; // policy returned something not evictable; ignore it
                }
                if placement == Placement::Host {
                    self.stats.host_placements_dropped += 1;
                }
                let hash = self.cached_pages.remove(&k).expect("checked above");
                if self.leaf_first && self.blocks_info.get(&hash).is_some_and(|b| b.children > 0) {
                    self.cached_pages.insert(k, hash); // policy picked a non-leaf; refuse it
                    continue;
                }
                self.hash_page.remove(&hash); self.note_cache_change(hash);
                let meta = self.meta.remove(&k);
                if let Some(mut hz) = self.haz.take() {
                    if hz.spill_enabled() {
                        let depth = meta.map_or(0, |m| m.prefix_depth);
                        let parent = self.blocks_info.get(&hash).and_then(|b| b.parent);
                        if hz.spill_decision(&hash, u64::from(depth), parent.as_ref()) == SpillVerdict::Spill {
                            if let Some(bi) = self.blocks_info.get(&hash) {
                                self.spill_io.push(IoAction::PersistBlock {
                                    hash,
                                    parent: bi.parent,
                                    block_index: depth,
                                    tokens: bi.tokens.clone(),
                                    salt: bi.salt.clone(),
                                    page,
                                    node: bi.node,
                                });
                            }
                            if let Some(c) = self.snap_cache.get(&hash) {
                                self.spill_io.push(IoAction::PersistSnapshot { hash, snap: c.snap });
                            }
                        }
                    }
                    hz.on_block_evicted(&hash);
                    self.haz = Some(hz);
                }
                self.blocks.forget(page);
                if let Some(log) = self.eviction_log.as_mut() {
                    log.push(EvictedBlock {
                        hash,
                        kind: meta.and_then(|m| m.kind),
                        node: meta.and_then(|m| m.node),
                        prefix_depth: meta.map_or(0, |m| m.prefix_depth),
                        hits: meta.map_or(0, |m| m.hits),
                    });
                }
                if let Some(info) = self.blocks_info.remove(&hash) {
                    if let Some(pi) = info.parent.and_then(|p| self.blocks_info.get_mut(&p)) {
                        pi.children = pi.children.saturating_sub(1);
                    }
                }
                if let Some(c) = { let r = self.snap_cache.remove(&hash); self.note_cache_change(hash); r } {
                    debug_assert_eq!(c.users, 0, "a cached snapshot in use implies its pages are referenced");
                    self.free_snaps.insert(skey(c.snap));
                    self.stats.evicted_snapshots += 1;
                }
                self.free_pages.insert(k);
                self.stats.evicted_pages += 1;
                evicted += 1;
            }
            if evicted == 0 {
                break; // the policy returned nothing usable
            }
            left -= evicted.min(left);
        }
    }

    /// Audit only: start (or stop) recording evicted blocks.
    pub fn set_eviction_log(&mut self, on: bool) {
        self.eviction_log = if on { Some(Vec::new()) } else { None };
    }

    /// Audit only: drain the eviction log.
    pub fn take_evicted(&mut self) -> Vec<EvictedBlock> {
        self.eviction_log.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Only evict cached leaves (default true). `false` restores the
    /// pre-registration behaviour, kept only to measure HP3.
    pub fn set_leaf_first(&mut self, on: bool) {
        self.leaf_first = on;
    }

    /// Cached blocks whose parent block is not cached: unreachable by
    /// lookup, pure waste (HP3, S-G5).
    pub fn orphaned_cached_pages(&self) -> usize {
        self.blocks_info
            .values()
            .filter(|b| b.parent.is_some_and(|p| !self.hash_page.contains_key(&p)))
            .count()
    }

    pub fn trie(&self) -> &ContextTrie {
        &self.trie
    }

    /// Rebuild the typed trie on restart (hashes and addresses recomputed).
    /// Returns the number of records refused.
    pub fn import_trie(&mut self, records: &[NodeRecord]) -> usize {
        self.trie.import(records)
    }

    /// Every cached block, parents before children, for a restart.
    pub fn cached_blocks(&self) -> Vec<CachedBlock> {
        let mut v: Vec<(u32, BlockHash)> = self
            .hash_page
            .iter()
            .map(|(h, p)| (self.meta.get(&pkey(*p)).map_or(0, |m| m.prefix_depth), *h))
            .collect();
        v.sort();
        v.into_iter()
            .filter_map(|(_, h)| {
                self.blocks_info.get(&h).map(|b| CachedBlock {
                    hash: h,
                    parent: b.parent,
                    tokens: b.tokens.clone(),
                    salt: b.salt.clone(),
                    node: b.node,
                    page: self.hash_page[&h],
                })
            })
            .collect()
    }

    /// Evict unused cached snapshots (oldest first, ties by hash), never `keep`.
    fn evict_snapshots(&mut self, need: usize, keep: Option<&BlockHash>) {
        let mut idle: Vec<(u64, BlockHash)> = self
            .snap_cache
            .iter()
            .filter(|(h, c)| c.users == 0 && Some(*h) != keep)
            .map(|(h, c)| (c.last_access, *h))
            .collect();
        idle.sort();
        for (_, h) in idle.into_iter().take(need) {
            let c = { let r = self.snap_cache.remove(&h); self.note_cache_change(h); r }.expect("listed above");
            self.free_snaps.insert(skey(c.snap));
            self.stats.evicted_snapshots += 1;
        }
    }

    /// Block-chain hashes of a prompt, as `lookup` computes them (full blocks only, and
    /// never the block holding the last prompt token).
    fn prompt_chain(&self, prompt: &[u32], salt: &[u8]) -> Vec<BlockHash> {
        if !self.cfg.prefix_cache || prompt.is_empty() {
            return Vec::new();
        }
        let pt = self.cfg.page_tokens as usize;
        let max_blocks = (prompt.len() - 1) / pt;
        let mut out = Vec::with_capacity(max_blocks);
        let mut parent: Option<BlockHash> = None;
        for block in prompt[..max_blocks * pt].chunks_exact(pt) {
            let h = BlockManager::chain_hash(parent.as_ref(), block, salt);
            out.push(h);
            parent = Some(h);
        }
        out
    }

    /// Index a request that joins the waiting queue (not re-queued).
    fn index_wait(&mut self, id: u64, prompt: &[u32], salt: &[u8]) {
        let chain = self.prompt_chain(prompt, salt);
        for h in &chain {
            self.chain_index.entry(*h).or_default().insert(id);
        }
        let key = hit_key(&self.hash_page, &self.snap_cache, self.cfg.has_recurrent, &chain);
        self.hit_recomputes += 1;
        self.wait_hits.insert(id, WaitHit { chain, key });
    }

    /// Drop a request from the hit index (admitted, cancelled). No-op if not indexed.
    fn unindex_wait(&mut self, id: u64) {
        let Some(w) = self.wait_hits.remove(&id) else { return };
        for h in &w.chain {
            if let Some(ids) = self.chain_index.get_mut(h) {
                ids.remove(&id);
                if ids.is_empty() {
                    self.chain_index.remove(h);
                }
            }
        }
    }

    /// A block or snapshot was cached or dropped under `hash`. Only waiting requests whose
    /// prompt chain contains `hash` can see a different hit key, so only those are looked up.
    fn note_cache_change(&mut self, hash: BlockHash) {
        let Some(ids) = self.chain_index.get(&hash) else { return };
        let ids: Vec<u64> = ids.iter().copied().collect();
        for id in ids {
            let w = self.wait_hits.get_mut(&id).expect("indexed ids are waiting");
            w.key = hit_key(&self.hash_page, &self.snap_cache, self.cfg.has_recurrent, &w.chain);
            self.hit_recomputes += 1;
        }
    }

    /// Remove a waiting request (new or re-queued by preemption) before admission.
    /// Returns false when no waiting request has this id.
    pub fn cancel_waiting(&mut self, id: u64) -> bool {
        let Some(pos) = self.waiting.iter().position(|r| r.id == id) else {
            return false;
        };
        self.waiting.remove(pos);
        self.requeued.remove(&id);
        self.unindex_wait(id);
        self.paths.remove(&id);
        self.orig_prompt_len.remove(&id);
        self.generated_offset.remove(&id);
        self.req_session.remove(&id);
        true
    }

    /// B4 item (e): stable-sort the non-requeued waiting requests by exact-prefix hit
    /// pages, descending (FCFS on ties). Preempted (requeued) requests stay in front.
    fn reorder_waiting_by_hits(&mut self) {
        let n = self.waiting.len();
        let skip = self.waiting.iter().take_while(|r| self.requeued.contains(&r.id)).count();
        let mut keyed: Vec<(usize, usize)> = (skip..n)
            .map(|i| (self.wait_hits.get(&self.waiting[i].id).expect("indexed on submit").key, i))
            .collect();
        keyed.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut slots: Vec<Option<Request>> = self.waiting.drain(..).map(Some).collect();
        let mut out: VecDeque<Request> = VecDeque::with_capacity(n);
        for slot in slots.iter_mut().take(skip) {
            out.push_back(slot.take().expect("front slot"));
        }
        for &(_, i) in &keyed {
            out.push_back(slots[i].take().expect("each index once"));
        }
        self.waiting = out;
    }

    /// B4 item (c): hand out `n` base pages as contiguous runs of the governor's
    /// superpage length when a run exists; otherwise the lowest free page, and the
    /// governor is told about the fallback. Block-table entries stay one per base page.
    fn take_superpage_pages(&mut self, n: usize) -> Vec<rt_page_ref> {
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let want = (1usize << self.sp_gov.k()).min(n - out.len()) as u32;
            match super::b4_superpage::lowest_run(self.free_pages.iter().map(|&(i, _)| i), want) {
                Some(indices) => {
                    for i in indices {
                        out.push(self.take_free_page(i));
                    }
                }
                None => {
                    self.sp_gov.fragmented();
                    out.push(self.pop_page());
                }
            }
        }
        out
    }

    /// Remove the free page with base index `index` (any generation) from the free set.
    fn take_free_page(&mut self, index: u32) -> rt_page_ref {
        let key = *self
            .free_pages
            .range((index, 0)..=(index, u32::MAX))
            .next()
            .expect("run indices are free");
        self.free_pages.remove(&key);
        rt_page_ref { index: key.0, generation: key.1 }
    }

    fn pop_page(&mut self) -> rt_page_ref {
        let (index, generation) = self.free_pages.pop_first().expect("reserved by caller");
        rt_page_ref { index, generation }
    }

    fn pop_snap(&mut self) -> rt_snapshot_ref {
        let (index, generation) = self.free_snaps.pop_first().expect("reserved by caller");
        rt_snapshot_ref { index, generation }
    }

    /// FCFS admission with lazy per-block assignment (no `max_new_tokens` reservation).
    fn admit(&mut self) {
        if self.prefix_hit_order {
            self.reorder_waiting_by_hits();
        }
        let mut committed_pages = 0usize;
        while self.running.len() < self.cfg.max_running {
            let Some(req) = self.waiting.front() else { break };
            let (hashes, hit_pages, hit_snap) = self.lookup(req);
            let hit_tokens = (hit_pages.len() as u32) * self.cfg.page_tokens;
            let eff_chunk = if self.cfg.has_recurrent { self.cfg.page_tokens } else { self.cfg.prefill_chunk };
            let first_q = (req.prompt.len() as u32 - hit_tokens).min(eff_chunk).max(1);
            let need_pages = ((hit_tokens + first_q).div_ceil(self.cfg.page_tokens) as usize)
                .saturating_sub(hit_pages.len());
            let need_snaps = if self.cfg.has_recurrent { 2 } else { 0 };
            for &p in &hit_pages {
                self.blocks.acquire(p);
            }
            let total_need_pages = committed_pages + need_pages;
            if self.free_pages.len() < total_need_pages {
                self.evict_pages(total_need_pages - self.free_pages.len());
            }
            if self.free_snaps.len() < need_snaps {
                let keep = if hit_snap.is_some() { hashes.last().copied() } else { None };
                self.evict_snapshots(need_snaps - self.free_snaps.len(), keep.as_ref());
            }
            if self.free_pages.len() < total_need_pages || self.free_snaps.len() < need_snaps {
                for &p in &hit_pages {
                    self.blocks.release(p);
                }
                break;
            }
            committed_pages += need_pages;
            let req = self.waiting.pop_front().expect("peeked");
            self.requeued.remove(&req.id);
            self.unindex_wait(req.id);
            let own_snaps: Vec<rt_snapshot_ref> = (0..need_snaps).map(|_| self.pop_snap()).collect();
            self.tick += 1;
            let hit_sess = self.req_session.get(&req.id).copied();
            for &p in &hit_pages {
                if let (Some(hz), Some(sess), Some(bh)) = (self.haz.as_mut(), hit_sess, self.cached_pages.get(&pkey(p))) {
                    hz.on_block_hit(bh, sess);
                }
                self.policy.on_access(p, self.tick);
                if let Some(m) = self.meta.get_mut(&pkey(p)) {
                    m.hits += 1;
                    m.last_access = self.tick;
                }
            }
            let snap = if self.cfg.has_recurrent && !hit_pages.is_empty() {
                let h = hashes.last().expect("non-empty hits");
                let c = self.snap_cache.get_mut(h).expect("lookup only returns hits with snapshots");
                c.users += 1;
                c.last_access = self.tick;
                Some(c.snap)
            } else {
                None
            };
            self.stats.admitted += 1;
            self.stats.prefix_hit_tokens += u64::from(hit_tokens);
            self.running.push(Seq {
                tokens: req.prompt.clone(),
                req,
                computed: hit_tokens,
                pages: hit_pages,
                hashes,
                snap,
                own_snaps,
                generated: 0,
                prefix_hit: hit_tokens,
                steps: 0,
            });
        }
    }

    /// Preempt `running[idx]` by recompute: release its pages and snapshots and
    /// requeue it at the front of `waiting` with all tokens generated so far.
    fn preempt(&mut self, idx: usize) {
        let seq = self.running.remove(idx);
        for p in &seq.pages {
            if self.cached_pages.contains_key(&pkey(*p)) {
                self.blocks.release(*p);
            } else {
                self.free_pages.insert(pkey(*p));
            }
        }
        for s in &seq.own_snaps {
            self.free_snaps.insert(skey(*s));
        }
        if let Some(cur) = seq.snap {
            if !seq.own_snaps.contains(&cur) {
                self.release_cached_snap(cur);
            }
        }
        let off = self.generated_offset.entry(seq.req.id).or_insert(0);
        *off += seq.generated;
        let remaining = seq.req.max_new_tokens.saturating_sub(seq.generated).max(1);
        self.requeued.insert(seq.req.id);
        self.waiting.push_front(Request {
            id: seq.req.id,
            prompt: seq.tokens,
            max_new_tokens: remaining,
            sampling: seq.req.sampling,
            stop_tokens: seq.req.stop_tokens,
            cache_salt: seq.req.cache_salt,
        });
        self.stats.preemptions += 1;
    }

    fn sampling(&self, seq: &Seq) -> Sampling {
        let gen_idx = self.generated_offset.get(&seq.req.id).copied().unwrap_or(0) + seq.generated;
        match seq.req.sampling {
            RequestSampling::Greedy => Sampling::Greedy,
            RequestSampling::Seeded { seed, temperature, top_p, top_k } => Sampling::Seeded {
                seed: derive_seed(seed, seq.req.id, u64::from(gen_idx)),
                temperature,
                top_p,
                top_k,
            },
        }
    }

    /// Decide the next step plan, or `None` when a step is already in flight
    /// or there is nothing admissible to run.
    pub fn next_step(&mut self) -> Result<Option<StepPlan>, SchedError> {
        if self.in_flight.is_some() {
            return Ok(None);
        }
        self.admit();
        let pt = self.cfg.page_tokens;
        let align = self.cfg.has_recurrent && self.cfg.prefix_cache;
        let cap = self.budget_override.map_or(self.cfg.token_budget, |n| n.min(self.cfg.token_budget));
        let mut budget = u64::from(cap);
        let decode_w = u64::from(self.step_budget.decode_weight.max(1));
        let prefill_w = u64::from(self.step_budget.prefill_weight.max(1));
        let ctx_w = u64::from(self.step_budget.context_block_weight);
        let mut chosen: Vec<(u64, u32, u64)> = Vec::new();
        for phase_decode in [true, false] {
            let mut order: Vec<u64> = self.running.iter().map(|s| s.req.id).collect();
            if !phase_decode && self.srpt_prefill {
                // B4 item (d): shortest remaining prefill first; stable on admission order.
                let pend: BTreeMap<u64, u32> = self.running.iter().map(|s| (s.req.id, s.pending())).collect();
                order.sort_by_key(|id| pend[id]);
            }
            for seq_id in order {
                if chosen.len() >= self.cfg.max_seqs_per_step || budget == 0 {
                    break;
                }
                let Some(mut i) = self.running.iter().position(|s| s.req.id == seq_id) else {
                    continue;
                };
                let pending = self.running[i].pending();
                if (pending == 1) != phase_decode {
                    continue;
                }
                let ctx_cost = u64::from(self.running[i].computed / pt).saturating_mul(ctx_w);
                let (q, cost) = if phase_decode {
                    let cost = decode_w.saturating_add(ctx_cost);
                    if !chosen.is_empty() && cost > budget {
                        continue;
                    }
                    (1u32, cost)
                } else {
                    if !chosen.is_empty() && budget < ctx_cost.saturating_add(prefill_w) {
                        continue;
                    }
                    let avail = if chosen.is_empty() {
                        budget.saturating_sub(ctx_cost).max(prefill_w)
                    } else {
                        budget - ctx_cost
                    };
                    let max_q = (avail / prefill_w).min(u64::from(u32::MAX)) as u32;
                    let mut q = if self.cfg.has_recurrent && self.recurrent_budget_chunks {
                        // B4 item (b): largest page multiple within the budget, starting on a boundary.
                        let m = pending.min(max_q);
                        let computed = self.running[i].computed;
                        if computed % pt == 0 && m >= pt { (m / pt) * pt } else { m }
                    } else {
                        let eff_chunk = if self.cfg.has_recurrent { pt } else { self.cfg.prefill_chunk };
                        pending.min(eff_chunk).min(max_q)
                    };
                    if align {
                        // M1b: even the final prefill chunk is trimmed to the last
                        // page boundary it crosses, so a boundary snapshot is
                        // cached; the < page_tokens tail finishes next step.
                        let end = self.running[i].computed + q;
                        let aligned = end - end % pt;
                        if aligned > self.running[i].computed && aligned < end {
                            q = aligned - self.running[i].computed;
                        }
                    }
                    let cost = ctx_cost.saturating_add(u64::from(q).saturating_mul(prefill_w));
                    (q, cost)
                };
                let need = (self.running[i].computed + q).div_ceil(pt) as usize;
                let missing = need.saturating_sub(self.running[i].pages.len());
                if self.free_pages.len() < missing {
                    self.evict_pages(missing - self.free_pages.len());
                    while self.free_pages.len() < missing {
                        let Some(v_idx) = (0..self.running.len()).rev().find(|&idx| idx != i) else {
                            break;
                        };
                        let victim_id = self.running[v_idx].req.id;
                        if let Some(pos) = chosen.iter().position(|&(id, _, _)| id == victim_id) {
                            let (_, _, refunded) = chosen.remove(pos);
                            budget = budget.saturating_add(refunded);
                        }
                        self.preempt(v_idx);
                        i = self.running.iter().position(|s| s.req.id == seq_id).expect("not victim");
                        if self.free_pages.len() < missing {
                            self.evict_pages(missing - self.free_pages.len());
                        }
                    }
                }
                if self.free_pages.len() < missing {
                    if chosen.is_empty() && self.running.len() == 1 {
                        return serr(format!("request {seq_id}: page pool exhausted during generation"));
                    }
                    continue;
                }
                if self.superpage_alloc {
                    let new_pages = self.take_superpage_pages(missing);
                    self.running[i].pages.extend(new_pages);
                } else {
                    for _ in 0..missing {
                        let p = self.pop_page();
                        self.running[i].pages.push(p);
                    }
                }
                chosen.push((seq_id, q, cost));
                budget = budget.saturating_sub(cost);
            }
        }
        if chosen.is_empty() {
            return Ok(None);
        }
        let mut steps = Vec::with_capacity(chosen.len());
        let mut entries = Vec::with_capacity(chosen.len());
        for &(seq_id, q, _) in &chosen {
            let i = self.running.iter().position(|s| s.req.id == seq_id).expect("chosen is running");
            let sample = self.sampling(&self.running[i]);
            let seq = &self.running[i];
            let out = if self.cfg.has_recurrent {
                Some(*seq.own_snaps.iter().find(|s| Some(**s) != seq.snap).expect("two owned snapshots"))
            } else {
                None
            };
            let start = seq.computed as usize;
            steps.push(SeqStep {
                seq_id: seq.req.id,
                tokens: seq.tokens[start..start + q as usize].to_vec(),
                context_len: seq.computed,
                pages: seq.pages.clone(),
                snapshot_in: if self.cfg.has_recurrent { seq.snap } else { None },
                snapshot_out: out,
                sample,
                drafts: Vec::new(),
                emit_logits: self.emit_logits,
                embed_spans: Vec::new(),
            });
            entries.push(InFlightEntry { seq_id: seq.req.id, query_len: q, out });
        }
        let limits = PlanLimits {
            page_tokens: pt,
            page_count: self.cfg.page_count,
            snapshot_count: self.cfg.snapshot_count,
            vocab_size: self.cfg.vocab_size,
            has_recurrent: self.cfg.has_recurrent,
        };
        let plan_id = self.next_plan_id;
        let plan = StepPlan::build(plan_id, self.cfg.mode, steps, &limits)
            .map_err(|e| SchedError(format!("internal: scheduler built an invalid plan: {e}")))?;
        self.next_plan_id += 1;
        self.stats.steps += 1;
        self.in_flight = Some(InFlight { plan_id, entries });
        Ok(Some(plan))
    }

    /// Register every block of `seq` that became full; returns whether the
    /// block ending exactly at `seq.computed` was registered to this seq's page.
    fn register_full_blocks(&mut self, idx: usize) -> bool {
        let pt = self.cfg.page_tokens as usize;
        let mut last_registered_here = false;
        loop {
            let seq = &self.running[idx];
            let b = seq.hashes.len();
            if (b + 1) * pt > seq.computed as usize {
                break;
            }
            let h = BlockManager::chain_hash(seq.hashes.last(), &seq.tokens[b * pt..(b + 1) * pt], &seq.req.cache_salt);
            let page = seq.pages[b];
            let k = pkey(page);
            let ok = !self.hash_page.contains_key(&h) && !self.cached_pages.contains_key(&k);
            if ok {
                let seq = &self.running[idx];
                let parent = seq.hashes.last().copied();
                let tokens = seq.tokens[b * pt..(b + 1) * pt].to_vec();
                let salt = seq.req.cache_salt.clone();
                // Owning node: the typed node containing the block's last token.
                let last = ((b + 1) * pt - 1) as u32;
                let node = self
                    .paths
                    .get(&seq.req.id)
                    .and_then(|p| p.iter().find(|(_, r)| r.contains(&last)))
                    .map(|(n, _)| *n);
                let kind = node.and_then(|n| self.trie.get(&n)).map(|n| n.kind);
                if self.persist && !self.spill_gates_persist() {
                    self.io.push(IoAction::PersistBlock {
                        hash: h,
                        parent,
                        block_index: b as u32,
                        tokens: tokens.clone(),
                        salt: salt.clone(),
                        page,
                        node,
                    });
                }
                self.note_cached(h, parent, tokens, salt, node);
                self.blocks.register_full_block(h, page);
                self.blocks.acquire(page);
                self.cached_pages.insert(k, h);
                self.hash_page.insert(h, page); self.note_cache_change(h);
                self.tick += 1;
                self.meta.insert(
                    k,
                    PageMeta { page, hash: Some(h), last_access: self.tick, hits: 0, prefix_depth: b as u32, node, kind },
                );
                self.policy.on_access(page, self.tick);
                let rid = self.running[idx].req.id;
                let owner = self.req_session.get(&rid).copied().unwrap_or(NO_SESSION);
                if let Some(hz) = self.haz.as_mut() {
                    hz.on_block_cached(h, owner);
                }
            }
            last_registered_here = ok;
            self.running[idx].hashes.push(h);
        }
        last_registered_here
    }

    /// Release everything `running[idx]` holds and produce its completion.
    fn finish(&mut self, idx: usize, reason: FinishReason) -> Completion {
        let seq = self.running.remove(idx);
        self.paths.remove(&seq.req.id);
        self.req_session.remove(&seq.req.id);
        let orig_len = self.orig_prompt_len.remove(&seq.req.id).unwrap_or(seq.req.prompt.len());
        self.generated_offset.remove(&seq.req.id);
        for p in &seq.pages {
            if self.cached_pages.contains_key(&pkey(*p)) {
                self.blocks.release(*p);
            } else {
                self.free_pages.insert(pkey(*p));
            }
        }
        for s in &seq.own_snaps {
            self.free_snaps.insert(skey(*s));
        }
        if let Some(cur) = seq.snap {
            if !seq.own_snaps.contains(&cur) {
                self.release_cached_snap(cur);
            }
        }
        self.stats.finished += 1;
        Completion {
            id: seq.req.id,
            tokens: seq.tokens[orig_len..].to_vec(),
            reason,
            prefix_hit_tokens: seq.prefix_hit,
            steps: seq.steps,
        }
    }

    fn release_cached_snap(&mut self, snap: rt_snapshot_ref) {
        if let Some(c) = self.snap_cache.values_mut().find(|c| c.snap == snap) {
            c.users = c.users.saturating_sub(1);
        }
    }

    /// Apply the engine's results for the in-flight plan. Results must cover
    /// exactly the plan's sequences (any order).
    pub fn complete_step(&mut self, plan_id: u64, results: &[SeqResult]) -> Result<Vec<Completion>, SchedError> {
        let Some(inflight) = self.in_flight.take() else {
            return serr("complete_step without a step in flight");
        };
        if inflight.plan_id != plan_id {
            let want = inflight.plan_id;
            self.in_flight = Some(inflight);
            return serr(format!("complete_step for plan {plan_id}, in flight is {want}"));
        }
        self.last_plan_id = Some(plan_id);
        let by_id: BTreeMap<u64, &SeqResult> = results.iter().map(|r| (r.seq_id, r)).collect();
        if by_id.len() != results.len() || by_id.len() != inflight.entries.len()
            || inflight.entries.iter().any(|e| !by_id.contains_key(&e.seq_id))
        {
            self.in_flight = Some(inflight); // nothing applied; the caller may retry
            return serr("results do not match the in-flight plan's sequences");
        }
        let mut done = Vec::new();
        for e in &inflight.entries {
            let r = by_id[&e.seq_id];
            let idx = self
                .running
                .iter()
                .position(|s| s.req.id == e.seq_id)
                .ok_or_else(|| SchedError(format!("request {} vanished while in flight", e.seq_id)))?;
            if r.status != abi::RT_OK {
                done.push(self.finish(idx, FinishReason::Engine(r.status)));
                continue;
            }
            {
                let seq = &mut self.running[idx];
                seq.computed += e.query_len;
                seq.steps += 1;
                if seq.generated == 0 {
                    self.stats.prefill_tokens += u64::from(e.query_len);
                } else {
                    self.stats.decode_tokens += u64::from(e.query_len);
                }
            }
            if let Some(out) = e.out {
                let prev = self.running[idx].snap;
                if let Some(p) = prev {
                    if !self.running[idx].own_snaps.contains(&p) {
                        self.release_cached_snap(p);
                    }
                }
                self.running[idx].snap = Some(out);
            }
            if self.cfg.prefix_cache {
                let boundary_registered = self.register_full_blocks(idx);
                let seq = &self.running[idx];
                let at_boundary = seq.computed.is_multiple_of(self.cfg.page_tokens)
                    && seq.hashes.len() as u32 * self.cfg.page_tokens == seq.computed;
                if self.cfg.has_recurrent && boundary_registered && at_boundary && !self.free_snaps.is_empty() {
                    // Align mode: keep this boundary state for future prefix hits.
                    let h = *seq.hashes.last().expect("at a registered boundary");
                    let cur = seq.snap.expect("recurrent step wrote a snapshot");
                    let fresh = self.pop_snap();
                    let seq = &mut self.running[idx];
                    let slot = seq.own_snaps.iter().position(|s| *s == cur).expect("current state is owned");
                    seq.own_snaps[slot] = fresh;
                    self.tick += 1;
                    self.snap_cache.insert(h, CachedSnap { snap: cur, users: 1, last_access: self.tick }); self.note_cache_change(h);
                    self.stats.cached_snapshots += 1;
                    if self.persist && !self.spill_gates_persist() {
                        self.io.push(IoAction::PersistSnapshot { hash: h, snap: cur });
                    }
                }
            }
            let seq = &mut self.running[idx];
            if seq.pending() == 0 {
                let tok = *r
                    .tokens
                    .last()
                    .ok_or_else(|| SchedError(format!("request {}: engine returned no token", e.seq_id)))?;
                if tok >= self.cfg.vocab_size {
                    return serr(format!("request {}: engine token {tok} >= vocab_size", e.seq_id));
                }
                seq.tokens.push(tok);
                seq.generated += 1;
                let reason = if seq.req.stop_tokens.contains(&tok) {
                    Some(FinishReason::Stop)
                } else if seq.generated >= seq.req.max_new_tokens {
                    Some(FinishReason::Length)
                } else {
                    None
                };
                if let Some(reason) = reason {
                    done.push(self.finish(idx, reason));
                }
            }
        }
        Ok(done)
    }

    /// Resource conservation check (gate 4): every page is free, cached, or
    /// held by a running sequence exactly once; every snapshot likewise.
    pub fn check_conservation(&self) -> Result<(), SchedError> {
        let mut seen: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for k in &self.free_pages {
            *seen.entry(*k).or_default() += 1;
        }
        for k in self.cached_pages.keys() {
            *seen.entry(*k).or_default() += 1;
        }
        for s in &self.running {
            for p in &s.pages {
                if !self.cached_pages.contains_key(&pkey(*p)) {
                    *seen.entry(pkey(*p)).or_default() += 1;
                }
            }
        }
        if seen.len() != self.all_pages || seen.values().any(|&n| n != 1) {
            return serr(format!("page accounting broken: {} distinct of {}", seen.len(), self.all_pages));
        }
        let mut snaps: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for k in &self.free_snaps {
            *snaps.entry(*k).or_default() += 1;
        }
        for c in self.snap_cache.values() {
            *snaps.entry(skey(c.snap)).or_default() += 1;
        }
        for s in &self.running {
            for o in &s.own_snaps {
                *snaps.entry(skey(*o)).or_default() += 1;
            }
        }
        if snaps.len() != self.all_snaps || snaps.values().any(|&n| n != 1) {
            return serr(format!("snapshot accounting broken: {} distinct of {}", snaps.len(), self.all_snaps));
        }
        Ok(())
    }
}

/// The recurrent tokio loop around [`SchedulerCore`] and an [`Engine`](super::engine::Engine).
#[cfg(feature = "rt-engine")]
pub mod driver {
    use super::*;
    use crate::rt::engine::Engine;
    use std::sync::Arc;
    use tokio::sync::{mpsc, oneshot};

    struct Submission {
        req: Request,
        reply: oneshot::Sender<Result<Completion, SchedError>>,
    }

    type Replies = BTreeMap<u64, oneshot::Sender<Result<Completion, SchedError>>>;

    fn accept(core: &mut SchedulerCore, replies: &mut Replies, s: Submission) {
        let id = s.req.id;
        if replies.contains_key(&id) {
            let _ = s.reply.send(serr(format!("request {id}: duplicate live id")));
            return;
        }
        match core.submit(s.req) {
            Ok(()) => {
                replies.insert(id, s.reply);
            }
            Err(e) => {
                let _ = s.reply.send(Err(e));
            }
        }
    }

    /// Cloneable handle for submitting requests to a running driver.
    #[derive(Clone)]
    pub struct SchedulerHandle {
        tx: mpsc::UnboundedSender<Submission>,
    }

    impl SchedulerHandle {
        /// Submit and wait for the completion.
        pub async fn generate(&self, req: Request) -> Result<Completion, SchedError> {
            let (reply, rx) = oneshot::channel();
            self.tx
                .send(Submission { req, reply })
                .map_err(|_| SchedError("driver stopped".into()))?;
            rx.await.map_err(|_| SchedError("driver dropped the request".into()))?
        }
    }

    /// One newly cached block, copied out of the engine (engine float layout).
    #[derive(Clone, Debug, PartialEq)]
    pub struct BlockRecord {
        pub hash: BlockHash,
        pub parent: Option<BlockHash>,
        pub block_index: u32,
        pub tokens: Vec<u32>,
        pub salt: Vec<u8>,
        pub page: Vec<f32>,
        pub node: Option<NodeHash>,
    }

    /// The recurrent state at the end of block `hash` (engine snapshot layout).
    #[derive(Clone, Debug, PartialEq)]
    pub struct StateRecord {
        pub hash: BlockHash,
        pub state: Vec<f32>,
    }

    /// Where the driver sends persistence work. Called on the driver task
    /// between steps, so implementations must not block: queue and return.
    /// A sink failure never affects generation (write-behind).
    pub trait PersistSink: Send + 'static {
        fn block(&mut self, record: BlockRecord);
        fn state(&mut self, record: StateRecord);
    }

    /// A block read back from the store for the restart path. `hash` is the
    /// identity the store claims; the core recomputes it and refuses a mismatch.
    #[derive(Clone, Debug, PartialEq)]
    pub struct RestoredBlock {
        pub hash: BlockHash,
        pub parent: Option<BlockHash>,
        pub tokens: Vec<u32>,
        pub salt: Vec<u8>,
        pub page: Vec<f32>,
        pub state: Option<Vec<f32>>,
        /// Owning typed node; must be in the core's trie (import it first).
        pub node: Option<NodeHash>,
    }

    /// Persistence for [`spawn_with`]: blocks to adopt before the first step
    /// (parents first), and the sink for blocks cached from now on.
    pub struct Persistence {
        pub restore: Vec<RestoredBlock>,
        pub sink: Box<dyn PersistSink>,
    }

    /// Outcome of the restart path.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct RestoreReport {
        pub offered: u64,
        pub adopted: u64,
        pub with_state: u64,
        /// Refused by the core (hash mismatch, missing parent, pool full).
        pub refused: u64,
    }

    pub fn restore_blocks(core: &mut SchedulerCore, engine: &Engine, blocks: Vec<RestoredBlock>) -> Result<RestoreReport, SchedError> {
        let mut rep = RestoreReport { offered: blocks.len() as u64, ..RestoreReport::default() };
        for b in blocks {
            // Recompute the identity before taking any engine slot.
            let h = BlockManager::chain_hash(b.parent.as_ref(), &b.tokens, &b.salt);
            if h != b.hash {
                rep.refused += 1;
                continue;
            }
            let (hash, page, snap) = match core.adopt_block_typed(b.parent, &b.tokens, &b.salt, b.state.is_some(), b.node) {
                Ok(x) => x,
                Err(_) => {
                    rep.refused += 1;
                    continue;
                }
            };
            debug_assert_eq!(hash, b.hash);
            // From here a write failure would leave a cached block with wrong
            // bytes: fail the whole start instead.
            engine.write_page(page, &b.page).map_err(|e| SchedError(format!("restore write_page: {e}")))?;
            if let (Some(s), Some(state)) = (snap, b.state.as_ref()) {
                engine.write_snapshot(s, state).map_err(|e| SchedError(format!("restore write_snapshot: {e}")))?;
                rep.with_state += 1;
            }
            rep.adopted += 1;
        }
        Ok(rep)
    }

    /// M6 round 3: write the victims the S0' spill rule selected during the last `next_step`. Must run
    /// after `next_step` and BEFORE `engine.run` of that plan (the freed pages may be rewritten by it).
    pub fn drain_spills(core: &mut SchedulerCore, engine: &Engine, sink: &mut dyn PersistSink) -> Result<(), SchedError> {
        let actions = core.take_spill_io();
        drain_actions(actions, engine, sink)
    }

    pub fn drain_io(core: &mut SchedulerCore, engine: &Engine, sink: &mut dyn PersistSink) -> Result<(), SchedError> {
        let actions = core.take_io();
        drain_actions(actions, engine, sink)
    }

    fn drain_actions(actions: Vec<IoAction>, engine: &Engine, sink: &mut dyn PersistSink) -> Result<(), SchedError> {
        for a in actions {
            match a {
                IoAction::PersistBlock { hash, parent, block_index, tokens, salt, page, node } => {
                    let page = engine.read_page(page).map_err(|e| SchedError(format!("persist read_page: {e}")))?;
                    sink.block(BlockRecord { hash, parent, block_index, tokens, salt, page, node });
                }
                IoAction::PersistSnapshot { hash, snap } => {
                    let state =
                        engine.read_snapshot(snap).map_err(|e| SchedError(format!("persist read_snapshot: {e}")))?;
                    sink.state(StateRecord { hash, state });
                }
            }
        }
        Ok(())
    }

    /// Start the driver. It allocates every engine page and snapshot up front
    /// and runs until every handle is dropped and all work has finished,
    /// returning the final stats.
    pub fn spawn(
        engine: Arc<Engine>,
        cfg: SchedulerConfig,
        policy: Box<dyn PagePolicy>,
    ) -> Result<(SchedulerHandle, tokio::task::JoinHandle<Result<SchedStats, SchedError>>), SchedError> {
        spawn_with(engine, cfg, policy, None).map(|(h, j, _)| (h, j))
    }

    /// [`spawn`] plus optional persistence: restored blocks are adopted
    /// before the driver starts (the report is returned), and every block
    /// cached afterwards goes to the sink.
    #[allow(clippy::type_complexity)]
    pub fn spawn_with(
        engine: Arc<Engine>,
        cfg: SchedulerConfig,
        policy: Box<dyn PagePolicy>,
        persistence: Option<Persistence>,
    ) -> Result<(SchedulerHandle, tokio::task::JoinHandle<Result<SchedStats, SchedError>>, RestoreReport), SchedError>
    {
        spawn_full(engine, cfg, policy, persistence, None)
    }

    /// Receives `(seq_id, final-row logits)` for every sequence of every step (evidence runs).
    pub type LogitsTap = Box<dyn FnMut(u64, &[f32]) + Send>;

    /// [`spawn_with`] plus an optional logits tap (turns `emit_logits` on for every step).
    #[allow(clippy::type_complexity)]
    pub fn spawn_full(
        engine: Arc<Engine>,
        cfg: SchedulerConfig,
        policy: Box<dyn PagePolicy>,
        persistence: Option<Persistence>,
        mut tap: Option<LogitsTap>,
    ) -> Result<(SchedulerHandle, tokio::task::JoinHandle<Result<SchedStats, SchedError>>, RestoreReport), SchedError>
    {
        let caps = *engine.caps();
        if caps.page_tokens != cfg.page_tokens || caps.page_count != cfg.page_count
            || caps.snapshot_count != cfg.snapshot_count
            || (caps.recurrent_layers > 0) != cfg.has_recurrent
        {
            return serr("scheduler config does not match the engine caps");
        }
        let pages = engine.alloc_pages(cfg.page_count).map_err(|e| SchedError(format!("alloc pages: {e}")))?;
        let snaps = engine
            .alloc_snapshots(cfg.snapshot_count)
            .map_err(|e| SchedError(format!("alloc snapshots: {e}")))?;
        let mut core = SchedulerCore::new(cfg, pages, snaps, policy)?;
        core.set_emit_logits(tap.is_some());
        let mut report = RestoreReport::default();
        let mut sink = match persistence {
            Some(p) => {
                report = restore_blocks(&mut core, &engine, p.restore)?;
                core.set_persist(true);
                Some(p.sink)
            }
            None => None,
        };
        let (tx, mut rx) = mpsc::unbounded_channel::<Submission>();
        let task = tokio::spawn(async move {
            let mut replies: Replies = BTreeMap::new();
            let mut open = true;
            loop {
                while open {
                    match rx.try_recv() {
                        Ok(s) => accept(&mut core, &mut replies, s),
                        Err(mpsc::error::TryRecvError::Empty) => break,
                        Err(mpsc::error::TryRecvError::Disconnected) => open = false,
                    }
                }
                match core.next_step()? {
                    Some(plan) => {
                        match sink.as_mut() {
                            Some(s) => drain_spills(&mut core, &engine, s.as_mut())?,
                            None => drop(core.take_spill_io()),
                        }
                        let out = engine.run(&plan).await.map_err(|e| SchedError(format!("engine: {e}")))?;
                        if let Some(t) = tap.as_mut() {
                            for sq in &out.seqs {
                                if let Some(l) = &sq.logits {
                                    t(sq.seq_id, l);
                                }
                            }
                        }
                        let results: Vec<SeqResult> = out
                            .seqs
                            .iter()
                            .map(|s| SeqResult { seq_id: s.seq_id, tokens: s.tokens.clone(), status: s.status })
                            .collect();
                        let done = core.complete_step(plan.plan_id(), &results)?;
                        // Before the next step: the pages/snapshots named by
                        // the IO queue are unpinned and still hold their data.
                        if let Some(s) = sink.as_mut() {
                            drain_io(&mut core, &engine, s.as_mut())?;
                        }
                        for c in done {
                            if let Some(reply) = replies.remove(&c.id) {
                                let _ = reply.send(Ok(c));
                            }
                        }
                    }
                    None if core.is_idle() => {
                        if !open {
                            break;
                        }
                        match rx.recv().await {
                            Some(s) => accept(&mut core, &mut replies, s),
                            None => open = false,
                        }
                    }
                    None => {
                        // Work exists but nothing is admissible with nothing running:
                        // impossible under worst-case reservation (submit rejects
                        // requests larger than the pool and an idle pool can evict
                        // every cached block). Treat as a scheduler bug.
                        return serr("stalled: waiting work but nothing admissible");
                    }
                }
            }
            core.check_conservation()?;
            Ok(core.stats())
        });
        Ok((SchedulerHandle { tx }, task, report))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rt::policy::LruPolicy;
    use sha2::{Digest, Sha256};

    fn cfg(recurrent: bool, prefix: bool) -> SchedulerConfig {
        SchedulerConfig {
            page_tokens: 4,
            page_count: 32,
            snapshot_count: 8,
            vocab_size: 512,
            has_recurrent: recurrent,
            mode: Mode::Deterministic,
            max_running: 4,
            max_seqs_per_step: 8,
            token_budget: 16,
            prefill_chunk: 6,
            prefix_cache: prefix,
        }
    }

    fn core(c: SchedulerConfig) -> SchedulerCore {
        let pages = (0..c.page_count).map(|i| rt_page_ref { index: i, generation: 1 }).collect();
        let snaps = (0..c.snapshot_count).map(|i| rt_snapshot_ref { index: i, generation: 1 }).collect();
        SchedulerCore::new(c, pages, snaps, Box::new(LruPolicy::new())).unwrap()
    }

    fn req(id: u64, prompt: Vec<u32>, max_new: u32) -> Request {
        Request {
            id,
            prompt,
            max_new_tokens: max_new,
            sampling: RequestSampling::Greedy,
            stop_tokens: vec![],
            cache_salt: b"test".to_vec(),
        }
    }

    /// Fake engine: next token = hash(seq_id, last position) % 500 + 1 (never 0).
    fn fake(plan: &StepPlan) -> Vec<SeqResult> {
        plan.seqs()
            .iter()
            .map(|s| {
                let last = u64::from(s.context_len + s.query_len - 1);
                let t = (s.seq_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ last.wrapping_mul(0xBF58_476D_1CE4_E5B9)) % 500 + 1;
                SeqResult { seq_id: s.seq_id, tokens: vec![t as u32], status: abi::RT_OK }
            })
            .collect()
    }

    fn digest(plan: &StepPlan) -> [u8; 32] {
        let mut h = Sha256::new();
        for s in plan.seqs() {
            h.update(s.seq_id.to_le_bytes());
            h.update(s.context_len.to_le_bytes());
            h.update(s.query_len.to_le_bytes());
            h.update(s.snapshot_in.index.to_le_bytes());
            h.update(s.snapshot_out.index.to_le_bytes());
            h.update(s.sample.seed.to_le_bytes());
        }
        for t in plan.tokens() {
            h.update(t.to_le_bytes());
        }
        for p in plan.block_table() {
            h.update(p.index.to_le_bytes());
        }
        h.finalize().into()
    }

    /// Drive to completion; returns completions in finish order and plan digests.
    fn run(core: &mut SchedulerCore, mut engine: impl FnMut(&StepPlan) -> Vec<SeqResult>) -> (Vec<Completion>, Vec<[u8; 32]>) {
        let mut done = Vec::new();
        let mut digests = Vec::new();
        for _ in 0..10_000 {
            match core.next_step().unwrap() {
                Some(plan) => {
                    digests.push(digest(&plan));
                    let r = engine(&plan);
                    done.extend(core.complete_step(plan.plan_id(), &r).unwrap());
                    core.check_conservation().unwrap();
                }
                None => {
                    assert!(core.is_idle(), "stalled with work pending");
                    return (done, digests);
                }
            }
        }
        panic!("did not finish");
    }

    #[test]
    fn b4_srpt_shorter_prefill_goes_first() {
        let mut c = core(cfg(false, false));
        c.set_srpt_prefill(true);
        c.submit(req(1, (1..=20).collect(), 2)).unwrap();
        c.submit(req(2, vec![1, 2, 3], 2)).unwrap();
        let p = c.next_step().unwrap().unwrap();
        assert_eq!(p.seqs()[0].seq_id, 2, "3 pending tokens before 20");
        assert_eq!(p.seqs()[1].seq_id, 1);
    }

    #[test]
    fn b4_srpt_off_and_ties_keep_admission_order() {
        let mut off = core(cfg(false, false));
        off.submit(req(1, (1..=20).collect(), 2)).unwrap();
        off.submit(req(2, vec![1, 2, 3], 2)).unwrap();
        let p = off.next_step().unwrap().unwrap();
        assert_eq!(p.seqs()[0].seq_id, 1, "flag off: admission order");
        let mut tie = core(cfg(false, false));
        tie.set_srpt_prefill(true);
        tie.submit(req(1, vec![1, 2, 3], 2)).unwrap();
        tie.submit(req(2, vec![4, 5, 6], 2)).unwrap();
        let p = tie.next_step().unwrap().unwrap();
        assert_eq!(p.seqs()[0].seq_id, 1, "equal pending: stable");
    }

    #[test]
    fn b4_prefixhit_higher_hit_admitted_first() {
        let mut c = core(cfg(false, true));
        c.set_prefix_hit_order(true);
        c.submit(req(1, (1..=12).collect(), 1)).unwrap();
        run(&mut c, fake);
        c.submit(req(2, (100..=111).collect(), 1)).unwrap();
        let mut shared: Vec<u32> = (1..=12).collect();
        shared.extend([50, 51]);
        c.submit(req(3, shared, 1)).unwrap();
        let p = c.next_step().unwrap().unwrap();
        assert_eq!(p.seqs()[0].seq_id, 3, "cached prefix admitted first");
    }

    #[test]
    fn b4_prefixhit_off_keeps_fcfs_order() {
        let mut c = core(cfg(false, true));
        c.submit(req(1, (1..=12).collect(), 1)).unwrap();
        run(&mut c, fake);
        c.submit(req(2, (100..=111).collect(), 1)).unwrap();
        let mut shared: Vec<u32> = (1..=12).collect();
        shared.extend([50, 51]);
        c.submit(req(3, shared, 1)).unwrap();
        let p = c.next_step().unwrap().unwrap();
        assert_eq!(p.seqs()[0].seq_id, 2, "flag off: FCFS");
    }

    #[test]
    fn b4_superpage_receipt_api_checks_plan_id() {
        let mut c = core(cfg(false, false));
        c.set_superpage_alloc(true);
        c.submit(req(1, (1..=8).collect(), 2)).unwrap();
        let p = c.next_step().unwrap().unwrap();
        let r = fake(&p);
        c.complete_step(p.plan_id(), &r).unwrap();
        assert!(c.observe_step_receipt(p.plan_id() + 1, 100).is_err(), "wrong plan id");
        assert!(c.observe_step_receipt(p.plan_id(), 100).is_ok());
        assert!(c.observe_step_receipt(p.plan_id(), 100).is_err(), "each receipt counts once");
    }

    /// Every waiting request's stored key equals the uncached lookup result.
    fn assert_keys_match_lookup(c: &SchedulerCore) {
        for r in &c.waiting {
            if c.requeued.contains(&r.id) {
                continue;
            }
            let want = c.lookup(r).1.len();
            assert_eq!(c.wait_hits[&r.id].key, want, "request {}", r.id);
        }
    }

    #[test]
    fn b4_prefixhit_cache_lookups_amortized() {
        let mut c = core(cfg(false, true));
        c.submit(req(1, (1..=12).collect(), 1)).unwrap();
        run(&mut c, fake);
        let before = c.hit_recomputes;
        for id in 2..=9u64 {
            let base = 20 * id as u32;
            c.submit(req(id, (base..base + 12).collect(), 1)).unwrap();
        }
        assert_eq!(c.hit_recomputes - before, 8, "one key computation per arrival");
        let before = c.hit_recomputes;
        c.reorder_waiting_by_hits();
        c.reorder_waiting_by_hits();
        assert_eq!(c.hit_recomputes - before, 0, "reorder reads stored keys only");
    }

    #[test]
    fn b4_prefixhit_block_event_touches_only_affected_requests() {
        let mut c = core(cfg(false, true));
        c.set_prefix_hit_order(true);
        for id in 1..=64u64 {
            c.submit(req(id, vec![id as u32; 12], 1)).unwrap(); // unrelated prompts
        }
        let hot: Vec<u32> = (1..=13).collect();
        c.submit(req(100, hot.clone(), 1)).unwrap();
        let chain = c.prompt_chain(&hot, b"test");
        assert_eq!(chain.len(), 3);
        for (step, h) in chain.iter().enumerate() {
            let before = c.hit_recomputes;
            c.hash_page.insert(*h, rt_page_ref { index: step as u32, generation: 1 });
            c.note_cache_change(*h);
            assert_eq!(c.hit_recomputes - before, 1, "step {step}: only the hot request is looked up");
        }
        assert_eq!(c.wait_hits[&100].key, 3);
        c.reorder_waiting_by_hits();
        assert_eq!(c.waiting_ids()[0], 100, "hot request moves to the front");
    }

    #[test]
    fn b4_prefixhit_keys_match_lookup_with_evictions() {
        let mut c = core(cfg(false, true));
        c.submit(req(1, (1..=12).collect(), 1)).unwrap();
        run(&mut c, fake);
        let mut b: Vec<u32> = (1..=12).collect();
        b.push(50);
        let mut cc: Vec<u32> = (1..=8).collect();
        cc.extend([60, 61, 62, 63, 64]);
        let mut d: Vec<u32> = (1..=12).collect();
        d.push(70);
        c.submit(req(2, (100..=111).collect(), 1)).unwrap();
        c.submit(req(3, b, 1)).unwrap();
        c.submit(req(4, (200..=205).collect(), 1)).unwrap();
        c.submit(req(5, cc, 1)).unwrap();
        c.submit(req(6, d, 1)).unwrap();
        assert_keys_match_lookup(&c);
        assert_eq!(c.wait_hits[&3].key, 3);
        c.evict_pages(1);
        assert_keys_match_lookup(&c);
        assert!(c.wait_hits[&3].key < 3, "the eviction shrank the hit");
        c.evict_pages(2);
        assert_keys_match_lookup(&c);
        c.set_prefix_hit_order(true);
        c.reorder_waiting_by_hits();
        assert_keys_match_lookup(&c);
    }

    #[test]
    fn b4_prefixhit_keys_match_lookup_recurrent_snapshots() {
        let mut c = core(cfg(true, true));
        c.submit(req(1, (1..=12).collect(), 1)).unwrap();
        run(&mut c, fake);
        let mut b: Vec<u32> = (1..=12).collect();
        b.push(50);
        let mut cc: Vec<u32> = (1..=8).collect();
        cc.extend([60, 61, 62, 63, 64]);
        c.submit(req(2, (100..=111).collect(), 1)).unwrap();
        c.submit(req(3, b, 1)).unwrap();
        c.submit(req(4, cc, 1)).unwrap();
        assert_keys_match_lookup(&c);
        c.evict_pages(1);
        assert_keys_match_lookup(&c);
        c.evict_pages(2);
        assert_keys_match_lookup(&c);
    }

    #[test]
    fn b4_prefixhit_order_matches_uncached_on_mixed_trace() {
        let mut c = core(cfg(false, true));
        c.submit(req(1, (1..=12).collect(), 1)).unwrap();
        run(&mut c, fake);
        let mut b: Vec<u32> = (1..=12).collect();
        b.push(50);
        let mut cc: Vec<u32> = (1..=8).collect();
        cc.extend([60, 61, 62, 63, 64]);
        let mut d: Vec<u32> = (1..=12).collect();
        d.push(70);
        c.submit(req(2, (100..=111).collect(), 1)).unwrap(); // no hits
        c.submit(req(3, b, 1)).unwrap(); // 3 hit blocks
        c.submit(req(4, (200..=205).collect(), 1)).unwrap(); // no hits
        c.submit(req(5, cc, 1)).unwrap(); // 2 hit blocks
        c.submit(req(6, d, 1)).unwrap(); // 3 hit blocks
        // Uncached reference: look up every waiting request, stable sort by hits descending.
        let mut keyed: Vec<(usize, u64)> = c.waiting.iter().map(|r| (c.lookup(r).1.len(), r.id)).collect();
        keyed.sort_by(|a, b| b.0.cmp(&a.0));
        let expected: Vec<u64> = keyed.iter().map(|k| k.1).collect();
        assert_eq!(expected, vec![3, 6, 5, 2, 4]);
        c.set_prefix_hit_order(true);
        c.reorder_waiting_by_hits();
        assert_eq!(c.waiting_ids(), expected);
    }

    #[test]
    fn b4_prefixhit_requeue_cancel_front() {
        let mut c = core(cfg(false, false));
        c.submit(req(1, vec![1, 2, 3], 4)).unwrap();
        let p = c.next_step().unwrap().unwrap();
        let r = fake(&p);
        c.complete_step(p.plan_id(), &r).unwrap();
        c.submit(req(2, vec![4, 5, 6], 4)).unwrap();
        c.preempt(0);
        assert_eq!(c.waiting_ids(), vec![1, 2]);
        assert!(c.cancel_waiting(1), "requeued request at the front is cancelled");
        assert_eq!(c.waiting_ids(), vec![2]);
        assert!(c.requeued.is_empty());
        assert!(!c.cancel_waiting(1), "second cancel finds nothing");
    }

    #[test]
    fn b4_prefixhit_requeue_preempt_twice_with_arrivals() {
        let mut c = core(cfg(false, false));
        c.set_prefix_hit_order(true);
        c.submit(req(1, vec![1, 2, 3], 4)).unwrap();
        c.submit(req(2, vec![4, 5, 6], 4)).unwrap();
        let p = c.next_step().unwrap().unwrap();
        let r = fake(&p);
        c.complete_step(p.plan_id(), &r).unwrap();
        c.preempt(0); // id 1
        c.preempt(0); // id 2, now in front of 1
        assert_eq!(c.waiting_ids(), vec![2, 1], "later preemption goes in front");
        assert_eq!(c.requeued.len(), 2);
        c.submit(req(3, vec![7, 8, 9], 4)).unwrap();
        c.reorder_waiting_by_hits();
        assert_eq!(c.waiting_ids(), vec![2, 1, 3], "requeued stay in front, arrivals after");
        assert!(c.cancel_waiting(3));
        c.submit(req(3, vec![7, 8, 9], 4)).unwrap();
        let p = c.next_step().unwrap().unwrap();
        assert_eq!(p.seqs()[0].seq_id, 2, "front requeued request admitted first");
        assert!(c.waiting_ids().is_empty(), "all three admitted in one pass");
        assert!(c.requeued.is_empty(), "admission removes every requeued id");
    }

    #[test]
    fn submit_rejects_invalid_requests() {
        let mut c = core(cfg(false, false));
        assert!(c.submit(req(1, vec![], 4)).is_err());
        assert!(c.submit(req(1, vec![1], 0)).is_err());
        assert!(c.submit(req(1, vec![512], 4)).is_err());
        assert!(c.submit(req(1, vec![1; 200], 1)).is_err(), "needs 50 pages, pool has 32");
        let mut r = req(1, vec![1], 1);
        r.sampling = RequestSampling::Seeded { seed: 1, temperature: 0.0, top_p: 1.0, top_k: 0 };
        assert!(c.submit(r).is_err());
        c.submit(req(1, vec![1, 2], 2)).unwrap();
        assert!(c.submit(req(1, vec![3], 2)).is_err(), "duplicate id");
    }

    #[test]
    fn single_request_runs_to_length_and_returns_every_page() {
        let mut c = core(cfg(false, false));
        c.submit(req(7, (1..=10).collect(), 5)).unwrap();
        let (done, digests) = run(&mut c, fake);
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].reason, FinishReason::Length);
        assert_eq!(done[0].tokens.len(), 5);
        // prefill 10 tokens in chunks of 6 -> 2 steps, then 4 decode steps.
        assert_eq!(digests.len(), 6);
        assert_eq!(done[0].steps, 6);
        assert_eq!(c.free_page_count(), 32);
        assert_eq!(c.stats().prefill_tokens, 10);
        assert_eq!(c.stats().decode_tokens, 4);
    }

    #[test]
    fn stop_token_ends_early() {
        let mut c = core(cfg(false, false));
        let mut r = req(3, vec![5, 6, 7], 50);
        let first = fake(&{
            let mut probe = core(cfg(false, false));
            probe.submit(req(3, vec![5, 6, 7], 50)).unwrap();
            probe.next_step().unwrap().unwrap()
        })[0]
            .tokens[0];
        r.stop_tokens = vec![first];
        c.submit(r).unwrap();
        let (done, _) = run(&mut c, fake);
        assert_eq!(done[0].reason, FinishReason::Stop);
        assert_eq!(done[0].tokens, vec![first]);
    }

    #[test]
    fn decode_first_then_prefill_within_budget() {
        let mut c = core(cfg(false, false));
        c.submit(req(1, vec![1, 2], 8)).unwrap();
        let p = c.next_step().unwrap().unwrap();
        let r = fake(&p);
        c.complete_step(p.plan_id(), &r).unwrap();
        c.submit(req(2, (1..=30).collect(), 2)).unwrap();
        let p = c.next_step().unwrap().unwrap();
        let rows = p.seqs();
        assert_eq!(rows[0].seq_id, 1, "decoding sequence first");
        assert_eq!(rows[0].query_len, 1);
        assert_eq!(rows[1].seq_id, 2);
        assert_eq!(rows[1].query_len, 6, "prefill_chunk caps the chunk");
        assert!(p.token_count() as u32 <= 16);
    }

    #[test]
    fn token_budget_and_seq_cap_hold() {
        let mut k = cfg(false, false);
        k.token_budget = 5;
        k.max_seqs_per_step = 2;
        let mut c = core(k);
        for id in 1..=4 {
            c.submit(req(id, (1..=9).collect(), 1)).unwrap();
        }
        while let Some(p) = c.next_step().unwrap() {
            assert!(p.token_count() <= 5);
            assert!(p.seq_count() <= 2);
            let r = fake(&p);
            c.complete_step(p.plan_id(), &r).unwrap();
        }
        assert!(c.is_idle());
    }

    #[test]
    fn prefix_hit_reuses_cached_pages_and_skips_compute() {
        let mut c = core(cfg(false, true));
        let prompt: Vec<u32> = (1..=11).collect(); // 2 full blocks + 3
        c.submit(req(1, prompt.clone(), 2)).unwrap();
        let (a, _) = run(&mut c, fake);
        let mut b = prompt.clone();
        b.extend([400, 401]);
        c.submit(req(2, b, 2)).unwrap();
        let p = c.next_step().unwrap().unwrap();
        assert_eq!(p.seqs()[0].context_len, 8, "two cached blocks reused");
        assert_eq!(p.seqs()[0].query_len, 5);
        let r = fake(&p);
        c.complete_step(p.plan_id(), &r).unwrap();
        let (rest, _) = run(&mut c, fake);
        assert_eq!(rest[0].prefix_hit_tokens, 8);
        assert_eq!(a[0].prefix_hit_tokens, 0);
        assert_eq!(c.stats().prefix_hit_tokens, 8);
    }

    #[test]
    fn fully_cached_prompt_still_computes_one_token() {
        let mut c = core(cfg(false, true));
        let prompt: Vec<u32> = (1..=8).collect(); // exactly 2 blocks
        c.submit(req(1, prompt.clone(), 3)).unwrap();
        run(&mut c, fake);
        c.submit(req(2, prompt, 1)).unwrap();
        let p = c.next_step().unwrap().unwrap();
        assert_eq!(p.seqs()[0].context_len, 4, "hit capped to leave the last block's tokens");
        assert_eq!(p.seqs()[0].query_len, 4);
    }

    #[test]
    fn different_salt_never_shares() {
        let mut c = core(cfg(false, true));
        let prompt: Vec<u32> = (1..=9).collect();
        c.submit(req(1, prompt.clone(), 1)).unwrap();
        run(&mut c, fake);
        let mut r = req(2, prompt, 1);
        r.cache_salt = b"other-model".to_vec();
        c.submit(r).unwrap();
        let p = c.next_step().unwrap().unwrap();
        assert_eq!(p.seqs()[0].context_len, 0);
    }

    #[test]
    fn recurrent_align_mode_chunks_on_boundaries_and_resumes_from_snapshot() {
        let mut k = cfg(true, true);
        k.prefill_chunk = 6;
        let mut c = core(k);
        let prompt: Vec<u32> = (1..=13).collect();
        c.submit(req(1, prompt.clone(), 2)).unwrap();
        let mut ends = Vec::new();
        while let Some(p) = c.next_step().unwrap() {
            let s = p.seqs()[0];
            ends.push(s.context_len + s.query_len);
            let r = fake(&p);
            c.complete_step(p.plan_id(), &r).unwrap();
            c.check_conservation().unwrap();
        }
        // M1b: every chunk that crosses a page boundary is trimmed to it, so the
        // final 5-token tail (8..13) becomes 4 + 1 and its boundary (12) is
        // cached; then the 1-token tail (13) finishes the prompt; then decode (14).
        assert_eq!(ends, vec![4, 8, 12, 13, 14]);
        assert_eq!(c.cached_snapshot_count(), 3, "states at positions 4, 8 and 12");
        let mut b = prompt.clone();
        b.push(99);
        c.submit(req(2, b, 1)).unwrap();
        let p = c.next_step().unwrap().unwrap();
        let s = p.seqs()[0];
        // M1b caches a boundary snapshot at 12, so a hybrid model resumes
        // at 12 rather than 8.
        assert_eq!(s.context_len, 12);
        assert_ne!(s.snapshot_in.generation, 0, "from a cached snapshot");
        assert_ne!(s.snapshot_out, s.snapshot_in);
    }

    #[test]
    fn recurrent_resume_uses_the_state_written_at_that_exact_position() {
        let mut c = core(cfg(true, true));
        let prompt: Vec<u32> = (1..=13).collect();
        c.submit(req(1, prompt.clone(), 2)).unwrap();
        // position at the end of each step -> snapshot that step wrote
        let mut written: BTreeMap<u32, rt_snapshot_ref> = BTreeMap::new();
        while let Some(p) = c.next_step().unwrap() {
            let s = p.seqs()[0];
            written.insert(s.context_len + s.query_len, s.snapshot_out);
            let r = fake(&p);
            c.complete_step(p.plan_id(), &r).unwrap();
        }
        let mut b = prompt.clone();
        b.push(99);
        c.submit(req(2, b, 1)).unwrap();
        let p = c.next_step().unwrap().unwrap();
        let s = p.seqs()[0];
        assert_eq!(s.context_len, 12);
        assert_eq!(s.snapshot_in, written[&12], "must resume from the state written after exactly 12 tokens");
        assert_ne!(s.snapshot_in, written[&8]);
    }

    #[test]
    fn recurrent_hit_without_snapshot_is_not_used() {
        let mut k = cfg(true, true);
        k.snapshot_count = 2; // no spare snapshot to cache boundary states
        let mut c = core(k);
        let prompt: Vec<u32> = (1..=13).collect();
        c.submit(req(1, prompt.clone(), 1)).unwrap();
        run(&mut c, fake);
        assert_eq!(c.cached_snapshot_count(), 0);
        c.submit(req(2, prompt, 1)).unwrap();
        let p = c.next_step().unwrap().unwrap();
        assert_eq!(p.seqs()[0].context_len, 0, "cached KV without state cannot resume a hybrid model");
    }

    #[test]
    fn eviction_frees_cached_blocks_for_new_admissions() {
        let mut k = cfg(false, true);
        k.page_count = 6;
        let mut c = core(k);
        c.submit(req(1, (1..=17).collect(), 1)).unwrap(); // 17 positions -> 5 pages, 4 cached
        run(&mut c, fake);
        assert_eq!(c.free_page_count(), 2);
        assert_eq!(c.reclaimable_pages(), 6);
        c.submit(req(2, (100..=120).collect(), 1)).unwrap(); // 21 positions -> 6 pages
        let (done, _) = run(&mut c, fake);
        assert_eq!(done.len(), 1);
        assert_eq!(c.stats().evicted_pages, 4);
        assert_eq!(c.stats().host_placements_dropped, 4, "LRU asked for host tier; v1 drops");
    }

    #[test]
    fn head_of_line_waits_for_pages() {
        let mut k = cfg(false, false);
        k.page_count = 3;
        let mut c = core(k);
        c.submit(req(1, (1..=12).collect(), 1)).unwrap(); // first chunk (6 tokens) needs 2 of 3 pages
        c.submit(req(2, (1..=8).collect(), 1)).unwrap(); // first chunk needs 2 pages: must wait FCFS
        c.submit(req(3, vec![1], 1)).unwrap(); // needs 1 page (would fit), but FCFS
        let p = c.next_step().unwrap().unwrap();
        assert_eq!(p.seq_ids(), vec![1]);
        let (done, _) = {
            let r = fake(&p);
            let mut first = c.complete_step(p.plan_id(), &r).unwrap();
            let (more, d) = run(&mut c, fake);
            first.extend(more);
            (first, d)
        };
        let order: Vec<u64> = done.iter().map(|d| d.id).collect();
        assert_eq!(order[0], 1);
        assert_eq!(done.len(), 3);
    }

    #[test]
    fn lazy_assignment_preempts_and_matches_unpressured_greedy_and_seeded() {
        let workload = || {
            vec![
                Request {
                    id: 1,
                    prompt: (1..=10).collect(),
                    max_new_tokens: 10,
                    sampling: RequestSampling::Greedy,
                    stop_tokens: vec![],
                    cache_salt: b"t6".to_vec(),
                },
                Request {
                    id: 2,
                    prompt: (20..=29).collect(),
                    max_new_tokens: 10,
                    sampling: RequestSampling::Seeded { seed: 99, temperature: 0.8, top_p: 0.9, top_k: 20 },
                    stop_tokens: vec![],
                    cache_salt: b"t6".to_vec(),
                },
                Request {
                    id: 3,
                    prompt: (40..=49).collect(),
                    max_new_tokens: 10,
                    sampling: RequestSampling::Seeded { seed: 77, temperature: 0.7, top_p: 0.95, top_k: 10 },
                    stop_tokens: vec![],
                    cache_salt: b"t6".to_vec(),
                },
            ]
        };
        let mut k_big = cfg(false, false);
        k_big.page_count = 64;
        let mut c_big = core(k_big);
        for r in workload() {
            c_big.submit(r).unwrap();
        }
        let (mut want, _) = run(&mut c_big, fake);
        want.sort_by_key(|c| c.id);

        let mut k_small = cfg(false, false);
        k_small.page_count = 8;
        let mut c_small = core(k_small);
        for r in workload() {
            c_small.submit(r).unwrap();
        }
        let (mut got, _) = run(&mut c_small, fake);
        got.sort_by_key(|c| c.id);
        assert!(c_small.stats().preemptions > 0, "small pool must force recompute preemption");
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.id, w.id);
            assert_eq!(g.tokens, w.tokens, "request {} diverged under preemption", g.id);
        }
    }

    #[test]
    fn engine_error_finishes_only_that_request() {
        let mut c = core(cfg(false, false));
        c.submit(req(1, vec![1, 2, 3], 3)).unwrap();
        c.submit(req(2, vec![4, 5, 6], 3)).unwrap();
        let (done, _) = run(&mut c, |p: &StepPlan| {
            let mut r = fake(p);
            for x in &mut r {
                if x.seq_id == 2 {
                    x.status = abi::RT_UNSUPPORTED;
                }
            }
            r
        });
        let two = done.iter().find(|d| d.id == 2).unwrap();
        assert_eq!(two.reason, FinishReason::Engine(abi::RT_UNSUPPORTED));
        let one = done.iter().find(|d| d.id == 1).unwrap();
        assert_eq!(one.reason, FinishReason::Length);
        assert_eq!(c.free_page_count(), 32);
    }

    #[test]
    fn mismatched_results_are_rejected() {
        let mut c = core(cfg(false, false));
        c.submit(req(1, vec![1], 2)).unwrap();
        let p = c.next_step().unwrap().unwrap();
        assert!(c.complete_step(p.plan_id() + 1, &fake(&p)).is_err());
        assert!(c.complete_step(p.plan_id(), &[]).is_err());
        assert!(c.next_step().unwrap().is_none(), "the failed result set consumed the in-flight step");
    }

    #[test]
    fn replay_is_deterministic() {
        let work = |c: &mut SchedulerCore| {
            for id in 1..=6u64 {
                let mut p: Vec<u32> = (1..=9).collect();
                p.push(id as u32 * 10);
                let mut r = req(id, p, 3 + id as u32);
                if id % 2 == 0 {
                    r.sampling = RequestSampling::Seeded { seed: 42, temperature: 0.8, top_p: 0.9, top_k: 20 };
                }
                c.submit(r).unwrap();
            }
        };
        let mut k = cfg(true, true);
        k.snapshot_count = 16; // spare snapshots so boundary states get cached
        let mut a = core(k.clone());
        work(&mut a);
        let (da, pa) = run(&mut a, fake);
        let mut b = core(k);
        work(&mut b);
        let (db, pb) = run(&mut b, fake);
        assert_eq!(pa, pb, "identical plan sequence");
        assert_eq!(da, db, "identical completions");
        assert!(a.stats().prefix_hit_tokens > 0, "later requests reuse the shared 8-token prefix");
    }

    #[test]
    fn persist_off_emits_nothing() {
        let mut c = core(cfg(true, true));
        c.submit(req(1, (1..=13).collect(), 2)).unwrap();
        run(&mut c, fake);
        assert!(c.take_io().is_empty());
    }

    #[test]
    fn persist_emits_each_new_block_once_with_its_chain() {
        let mut c = core(cfg(true, true));
        c.set_persist(true);
        let prompt: Vec<u32> = (1..=13).collect();
        c.submit(req(1, prompt.clone(), 2)).unwrap();
        // Drain after every step, as the driver does.
        let mut io = Vec::new();
        while let Some(plan) = c.next_step().unwrap() {
            let r = fake(&plan);
            c.complete_step(plan.plan_id(), &r).unwrap();
            io.extend(c.take_io());
        }
        let blocks: Vec<_> = io
            .iter()
            .filter_map(|a| match a {
                IoAction::PersistBlock { hash, parent, block_index, tokens, salt, .. } => {
                    Some((*hash, *parent, *block_index, tokens.clone(), salt.clone()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(blocks.len(), 3, "13 prompt + 1 fed-back token -> 3 full blocks");
        let mut parent = None;
        for (i, (h, p, bi, toks, salt)) in blocks.iter().enumerate() {
            assert_eq!(*bi, i as u32);
            assert_eq!(*p, parent);
            assert_eq!(*h, BlockManager::chain_hash(p.as_ref(), toks, salt));
            parent = Some(*h);
        }
        assert_eq!(blocks[0].3, vec![1, 2, 3, 4]);
        let states = io.iter().filter(|a| matches!(a, IoAction::PersistSnapshot { .. })).count();
        assert_eq!(states as u64, c.stats().cached_snapshots, "one state record per cached boundary state");
        assert!(states > 0);

        // A second identical request hits the cache and persists nothing new.
        c.submit(req(2, prompt, 2)).unwrap();
        run(&mut c, fake);
        assert!(c.take_io().iter().all(|a| !matches!(a, IoAction::PersistBlock { block_index: 0..=2, .. })));
    }

    #[test]
    fn adopted_blocks_serve_prefix_hits_like_computed_ones() {
        // Reference run: compute, then a second request hits the cache.
        let k = cfg(false, true);
        let prompt: Vec<u32> = (1..=13).collect();
        let mut a = core(k.clone());
        a.set_persist(true);
        a.submit(req(1, prompt.clone(), 2)).unwrap();
        run(&mut a, fake);
        let records: Vec<_> = a
            .take_io()
            .into_iter()
            .filter_map(|x| match x {
                IoAction::PersistBlock { parent, tokens, salt, .. } => Some((parent, tokens, salt)),
                _ => None,
            })
            .collect();
        a.submit(req(2, prompt.clone(), 3)).unwrap();
        let (da, _) = run(&mut a, fake);

        // "Restart": a fresh core adopts the persisted blocks, then serves request 2.
        let mut b = core(k);
        for (parent, tokens, salt) in &records {
            b.adopt_block(*parent, tokens, salt, false).unwrap();
        }
        b.check_conservation().unwrap();
        assert_eq!(b.stats().adopted_blocks, 3);
        b.submit(req(2, prompt, 3)).unwrap();
        let (db, _) = run(&mut b, fake);
        assert_eq!(da, db, "same completion and prefix hit after restart");
        assert_eq!(db[0].prefix_hit_tokens, 12);
    }

    #[test]
    fn adopt_block_refuses_bad_records() {
        let mut c = core(cfg(true, true));
        let toks = [1u32, 2, 3, 4];
        assert!(c.adopt_block(Some([9u8; 32]), &toks, b"test", true).is_err(), "unknown parent");
        assert!(c.adopt_block(None, &toks[..3], b"test", true).is_err(), "partial block");
        assert!(c.adopt_block(None, &[1, 2, 3, 512], b"test", true).is_err(), "token >= vocab");
        let (h, _, s) = c.adopt_block(None, &toks, b"test", true).unwrap();
        assert!(s.is_some(), "recurrent block carries a state slot");
        assert!(c.adopt_block(None, &toks, b"test", true).is_err(), "duplicate");
        let (_, _, s2) = c.adopt_block(Some(h), &[5, 6, 7, 8], b"test", false).unwrap();
        assert!(s2.is_none());
        c.check_conservation().unwrap();
        let mut off = core(cfg(false, false));
        assert!(off.adopt_block(None, &toks, b"test", false).is_err(), "prefix cache off");
        let mut busy = core(cfg(false, true));
        busy.submit(req(1, vec![1, 2], 1)).unwrap();
        assert!(busy.adopt_block(None, &toks, b"test", false).is_err(), "not idle");
    }

    #[test]
    fn adopt_keeps_two_snapshots_free() {
        let mut k = cfg(true, true);
        k.snapshot_count = 4;
        let mut c = core(k);
        let (h0, _, s0) = c.adopt_block(None, &[1, 2, 3, 4], b"x", true).unwrap();
        let (_, _, s1) = c.adopt_block(Some(h0), &[5, 6, 7, 8], b"x", true).unwrap();
        assert!(s0.is_some() && s1.is_some());
        assert!(c.adopt_block(None, &[9, 9, 9, 9], b"x", true).is_err(), "would leave < 2 free");
        c.check_conservation().unwrap();
    }

    #[test]
    fn weighted_step_budget_accounts_for_decode_prefill_and_context_depth() {
        let mut k = cfg(false, false);
        k.token_budget = 10;
        k.prefill_chunk = 8;
        let mut c = core(k);
        c.set_step_budget(StepBudget {
            decode_weight: 4,
            prefill_weight: 1,
            context_block_weight: 1,
        });
        // Seq 1: 4-token prompt (1 block) -> prefill first step, then enters decode.
        c.submit(req(1, vec![1, 2, 3, 4], 4)).unwrap();
        let p1 = c.next_step().unwrap().unwrap();
        let r1 = fake(&p1);
        c.complete_step(p1.plan_id(), &r1).unwrap();
        // Now seq 1 is decoding at computed = 4 (1 block): cost = decode_w(4) + 1*1 = 5.
        // Remaining budget = 10 - 5 = 5, so seq 2 (prefill at computed = 0) gets 5 tokens.
        c.submit(req(2, (10..=20).collect(), 2)).unwrap();
        let p2 = c.next_step().unwrap().unwrap();
        let rows = p2.seqs();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].seq_id, 1);
        assert_eq!(rows[0].query_len, 1);
        assert_eq!(rows[1].seq_id, 2);
        assert_eq!(rows[1].query_len, 5);
    }

    // ---- B4 replay (gate R; amendment A1) --------------------------------
    // Cost model calibrated to measured engine numbers (owner-supplied), integer
    // microseconds. Decode: 12.4 ms at 8k context, 14.9 ms at 32k, linear between
    // and extrapolated outside. Prefill: 2048-token chunk 1.29 s at context 0 and
    // 2.13 s at context 30k, i.e. 630 us/token rising linearly by 410 us per 30k.
    const DEC_US_8K: i64 = 12_400;
    const DEC_US_32K: i64 = 14_900;
    const PF_TOKEN_US: i64 = 630;
    const PF_TOKEN_CTX_US: i64 = 410;

    fn dec_step_us(ctx: i64) -> i64 {
        DEC_US_8K + (ctx - 8_192) * (DEC_US_32K - DEC_US_8K) / (32_768 - 8_192)
    }

    fn pf_token_us(ctx: i64) -> i64 {
        PF_TOKEN_US + ctx.max(0) * PF_TOKEN_CTX_US / 30_000
    }

    /// Step time: one batched decode step (at the longest decode context), plus each
    /// prefill chunk at its own context. Assumption: a decode batch costs one decode
    /// step, because the measured decode number is per step.
    fn plan_cost_us(plan: &StepPlan) -> i64 {
        let mut dec = 0i64;
        let mut pf = 0i64;
        for s in plan.seqs() {
            let ctx = i64::from(s.context_len);
            if s.query_len == 1 {
                dec = dec.max(dec_step_us(ctx));
            } else {
                pf += i64::from(s.query_len) * pf_token_us(ctx);
            }
        }
        dec + pf
    }

    struct Job {
        id: u64,
        arrival_us: i64,
        prompt: Vec<u32>,
        max_new: u32,
    }

    /// 96 requests: prompt classes 512 / 2k / 8k / 32k (40 / 30 / 20 / 10 %),
    /// outputs 16..=255 tokens, and a quarter of them start with one shared
    /// 1024-token prefix. Arrivals are spaced so that the offered load is
    /// `load_pct` percent of serial capacity, where capacity is 1 / mean serial
    /// service time (prefill at context 0 plus decode steps at 8k).
    fn replay_jobs(load_pct: i64) -> Vec<Job> {
        fn lcg(st: &mut u64) -> u64 {
            *st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            *st >> 33
        }
        let mut st = 0x5EED_B4u64;
        let prefix: Vec<u32> = (0..1024u32).map(|i| i % 499 + 1).collect();
        let mut raw: Vec<(u64, Vec<u32>, u32)> = Vec::new();
        for id in 1..=96u64 {
            let class = match lcg(&mut st) % 100 {
                0..=39 => 512usize,
                40..=69 => 2_048,
                70..=89 => 8_192,
                _ => 32_768,
            };
            let shared = lcg(&mut st) % 4 == 0;
            let max_new = 16 + (lcg(&mut st) % 240) as u32;
            let mut prompt: Vec<u32> = if shared { prefix.clone() } else { Vec::new() };
            prompt.extend((0..class).map(|_| (lcg(&mut st) % 499) as u32 + 1));
            raw.push((id, prompt, max_new));
        }
        let total: i64 = raw
            .iter()
            .map(|(_, p, m)| p.len() as i64 * PF_TOKEN_US + i64::from(*m) * DEC_US_8K)
            .sum();
        let mean_service = total / raw.len() as i64;
        let gap = mean_service * 100 / load_pct;
        raw.into_iter()
            .enumerate()
            .map(|(i, (id, prompt, max_new))| Job { id, arrival_us: i as i64 * gap, prompt, max_new })
            .collect()
    }

    struct Replay {
        p99_tbt_us: i64,
        p99_ttft_us: i64,
        prefix_hit_tokens: u64,
        preemptions: u64,
        digest: u64,
    }

    fn p99(v: &mut [i64]) -> i64 {
        if v.is_empty() {
            return 0;
        }
        v.sort_unstable();
        v[(v.len() * 99).div_ceil(100) - 1]
    }

    /// Runs the replay at `load_pct` with `setup` applied to the core (the flag
    /// under test). The schedule digest folds every plan's SHA-256 digest in order.
    fn run_policy(load_pct: i64, setup: impl FnOnce(&mut SchedulerCore)) -> Replay {
        let jobs = replay_jobs(load_pct);
        let arrival: BTreeMap<u64, i64> = jobs.iter().map(|j| (j.id, j.arrival_us)).collect();
        let prompt_len: BTreeMap<u64, i64> = jobs.iter().map(|j| (j.id, j.prompt.len() as i64)).collect();
        let cfg = SchedulerConfig {
            page_tokens: 16,
            page_count: 32_768,
            // Align-mode boundary states need room: 64 starved the cache (zero hits).
            snapshot_count: 4_096,
            vocab_size: 512,
            has_recurrent: true,
            mode: Mode::Deterministic,
            max_running: 8,
            max_seqs_per_step: 16,
            token_budget: 512,
            prefill_chunk: 256,
            prefix_cache: true,
        };
        let mut c = core(cfg);
        setup(&mut c);
        let mut gen: BTreeMap<u64, i64> = BTreeMap::new();
        let mut last_at: BTreeMap<u64, i64> = BTreeMap::new();
        let mut tbt = Vec::new();
        let mut ttft = Vec::new();
        let mut acc: u64 = 0xcbf2_9ce4_8422_2325;
        let mut clock = 0i64;
        let mut next = 0usize;
        loop {
            while next < jobs.len() && jobs[next].arrival_us <= clock {
                let j = &jobs[next];
                c.submit(req(j.id, j.prompt.clone(), j.max_new)).unwrap();
                next += 1;
            }
            let Some(plan) = c.next_step().unwrap() else {
                if next < jobs.len() {
                    clock = clock.max(jobs[next].arrival_us);
                    continue;
                }
                break;
            };
            clock += plan_cost_us(&plan);
            for b in digest(&plan) {
                acc = (acc ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            }
            let results = fake(&plan);
            for s in plan.seqs() {
                let id = s.seq_id;
                let known = prompt_len[&id] + gen.get(&id).copied().unwrap_or(0);
                let end = i64::from(s.context_len) + i64::from(s.query_len);
                if end == known {
                    *gen.entry(id).or_insert(0) += 1;
                    match last_at.insert(id, clock) {
                        None => ttft.push(clock - arrival[&id]),
                        Some(prev) => tbt.push(clock - prev),
                    }
                }
            }
            c.complete_step(plan.plan_id(), &results).unwrap();
        }
        c.check_conservation().unwrap();
        let st = c.stats();
        assert_eq!(st.finished, jobs.len() as u64, "every request finishes");
        Replay {
            p99_tbt_us: p99(&mut tbt),
            p99_ttft_us: p99(&mut ttft),
            prefix_hit_tokens: st.prefix_hit_tokens,
            preemptions: st.preemptions,
            digest: acc,
        }
    }

    fn print_replay(load: i64, name: &str, r: &Replay) {
        println!(
            "B4-REPLAY load={load} policy={name} p99_tbt_ms={} p99_ttft_ms={} prefix_hit_tokens={} preemptions={} schedule_digest={:016x}",
            r.p99_tbt_us / 1000,
            r.p99_ttft_us / 1000,
            r.prefix_hit_tokens,
            r.preemptions,
            r.digest
        );
    }

    /// B4 candidate configuration (amendment A2): every policy flag this campaign has kept,
    /// enabled together. Cycles extend this function only; the replay harness above is the
    /// gate and must not change inside a cycle.
    fn b4_candidate(c: &mut SchedulerCore) {
        // Items (a) and (b): VelServe calibrated budget, and budget-sized chunks inside it.
        if let Some(n) = b4_calibrated_budget() {
            c.set_budget_override(Some(n));
            c.set_recurrent_budget_chunks(true);
        }
        // Item (c): superpage handout behind its band governor.
        c.set_superpage_alloc(true);
        // Item (e): prefix-hit-aware waiting order. Item (d) (SRPT) is implemented and
        // tested but not enabled: its replay falsifier F-d failed (TTFT rose at 50% and 80%).
        c.set_prefix_hit_order(true);
    }

    /// Calibrated budget for the replay (B4 item a): fit Eq. (1) to a synthetic log
    /// built from the same cost terms, then N* for S_D = 100 ms, delta = 5 ms, 1 %
    /// share (beta 1, alpha 0.99, k 0, o_bar 100), reference 8 decode seqs at 8k.
    fn b4_calibrated_budget() -> Option<u32> {
        use crate::rt::b4_policy::{calibrate, CalibSample};
        let mut log = Vec::new();
        for p in [0i64, 128, 256, 512] {
            for b in [1i64, 8, 16] {
                for ctx in [1_024i64, 8_192, 16_384, 30_000] {
                    let t = dec_step_us(ctx) + p * pf_token_us(ctx);
                    log.push(CalibSample { prefill_tokens: p, decode_seqs: b, ctx_term: ctx, t_us: t });
                }
            }
        }
        let (_, budget) = calibrate(&log, 1_000_000, 990_000, 0, 100, 95_000, 8, 8_192, 512).ok()?;
        (!budget.infeasible).then_some(budget.n_star as u32)
    }

    #[test]
    fn b4_velserve_budget_override_caps_step() {
        let mut k = cfg(false, false);
        k.prefill_chunk = 6;
        let mut c = core(k);
        c.set_budget_override(Some(4));
        c.submit(req(1, (1..=13).collect(), 2)).unwrap();
        let p = c.next_step().unwrap().unwrap();
        assert_eq!(p.seqs()[0].query_len, 4, "calibrated budget caps the step");
    }

    #[test]
    fn b4_velserve_budget_override_off_is_default() {
        let mut k = cfg(false, false);
        k.prefill_chunk = 6;
        let mut c = core(k);
        c.submit(req(1, (1..=13).collect(), 2)).unwrap();
        let p = c.next_step().unwrap().unwrap();
        assert_eq!(p.seqs()[0].query_len, 6, "no override: configured chunk");
    }

    #[test]
    fn b4_chunk_budget_sized_recurrent_aligned() {
        let mut c = core(cfg(true, false));
        c.set_recurrent_budget_chunks(true);
        c.submit(req(1, (1..=13).collect(), 2)).unwrap();
        assert_eq!(chunk_trace(&mut c), vec![(0, 12), (12, 1), (13, 1)]);
    }

    #[test]
    fn b4_chunk_default_is_page_sized() {
        let mut c = core(cfg(true, false));
        c.submit(req(1, (1..=13).collect(), 2)).unwrap();
        assert_eq!(chunk_trace(&mut c), vec![(0, 4), (4, 4), (8, 4), (12, 1), (13, 1)]);
    }

    #[test]
    fn b4_candidate_differs_from_baseline() {
        let base = run_policy(80, |_| {});
        let cand = run_policy(80, b4_candidate);
        assert_ne!(base.digest, cand.digest, "flag not wired: candidate schedule identical to baseline");
    }

    /// (context_len, query_len) of every step of a single-request run.
    fn chunk_trace(c: &mut SchedulerCore) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        while let Some(p) = c.next_step().unwrap() {
            let s = p.seqs()[0];
            out.push((s.context_len, s.query_len));
            let r = fake(&p);
            c.complete_step(p.plan_id(), &r).unwrap();
            c.check_conservation().unwrap();
        }
        out
    }

    #[test]
    fn b4_replay_runs_and_prints() {
        for load in [50i64, 80] {
            let base = run_policy(load, |_| {});
            print_replay(load, "baseline", &base);
            let cand = run_policy(load, b4_candidate);
            print_replay(load, "candidate", &cand);
        }
    }

    #[test]
    fn b4_replay_is_deterministic() {
        let a = run_policy(80, |_| {});
        let b = run_policy(80, |_| {});
        assert_eq!(a.digest, b.digest);
        assert_eq!((a.p99_tbt_us, a.p99_ttft_us, a.prefix_hit_tokens), (b.p99_tbt_us, b.p99_ttft_us, b.prefix_hit_tokens));
    }

    // ------------------------------------------------------------ M6 round 3: S0' session-aware eviction
    use crate::rt::m6_hazard::{SessionPolicyConfig, SpillBudget, CUT_THINK_MS};

    fn tight(pages: u32) -> SchedulerConfig {
        let mut k = cfg(false, true);
        k.page_count = pages;
        k
    }

    fn blocks_of(prompt: &[u32]) -> Vec<BlockHash> {
        let mut out: Vec<BlockHash> = Vec::new();
        for ch in prompt.chunks_exact(4) {
            let h = BlockManager::chain_hash(out.last(), ch, b"test");
            out.push(h);
        }
        out
    }

    fn serve(c: &mut SchedulerCore, id: u64, session: u64, prompt: Vec<u32>) {
        c.bind_session(id, session);
        c.submit(req(id, prompt, 1)).unwrap();
        run(c, fake);
    }

    fn evicted_hashes(c: &mut SchedulerCore) -> Vec<BlockHash> {
        c.take_evicted().into_iter().map(|e| e.hash).collect()
    }

    #[test]
    fn m6_open_session_tail_protected_while_tool_call_pending() {
        let (p1, p2): (Vec<u32>, Vec<u32>) = ((1..=9).collect(), (101..=109).collect());
        let mut c = core(tight(5));
        c.set_session_policy(Some(SessionPolicyConfig::default()));
        c.set_eviction_log(true);
        c.note_session_clock(1_000);
        serve(&mut c, 1, 1, p1.clone());
        c.note_session_done(1, true, 1_500); // unanswered tool_call
        serve(&mut c, 2, 2, p2.clone());
        c.note_session_done(2, false, 1_500); // chat turn done, user thinking
        c.note_session_clock(20_000);
        serve(&mut c, 3, 3, (201..=206).collect()); // needs 2 pages, 1 free -> evicts exactly one leaf
        let ev = evicted_hashes(&mut c);
        assert_eq!(ev, vec![*blocks_of(&p2).last().unwrap()], "the thinking session's tail goes, not the pending tool call's");
        // control: the configured LRU policy evicts the older (session 1) tail instead
        let mut l = core(tight(5));
        l.set_eviction_log(true);
        serve(&mut l, 1, 1, p1.clone());
        serve(&mut l, 2, 2, p2);
        serve(&mut l, 3, 3, (201..=206).collect());
        assert_eq!(evicted_hashes(&mut l), vec![*blocks_of(&p1).last().unwrap()]);
    }

    #[test]
    fn m6_finished_session_tail_ages_out() {
        let (p1, p2): (Vec<u32>, Vec<u32>) = ((1..=9).collect(), (101..=109).collect());
        let mut c = core(tight(5));
        c.set_session_policy(Some(SessionPolicyConfig::default()));
        c.set_eviction_log(true);
        serve(&mut c, 1, 1, p1.clone()); // older in LRU order
        c.note_session_done(1, false, 100_000);
        serve(&mut c, 2, 2, p2.clone()); // newer in LRU order, but logically finished long ago
        c.note_session_done(2, false, 0);
        c.note_session_clock(100_000 + CUT_THINK_MS); // session 2 idle > 180 s -> dead; session 1 idle 180 s -> alive
        serve(&mut c, 3, 3, (201..=206).collect());
        assert_eq!(evicted_hashes(&mut c), vec![*blocks_of(&p2).last().unwrap()]);
    }

    fn pressure_workload(c: &mut SchedulerCore, policy: bool) -> (Vec<[u8; 32]>, Vec<BlockHash>, SchedStats) {
        let mut digests = Vec::new();
        for i in 0..14u64 {
            let sess = i % 4;
            let base = 1 + (sess as u32) * 40;
            let prompt: Vec<u32> = (base..base + 9 + (i as u32 % 3) * 4).collect(); // shared per-session prefixes
            if policy {
                c.note_session_clock(1_000 * i);
                c.bind_session(i, sess);
            }
            c.submit(req(i, prompt, 2)).unwrap();
            let (_, d) = run(c, fake);
            digests.extend(d);
            if policy {
                c.note_session_done(sess, i % 3 == 0, 1_000 * i + 300);
            }
            // leaf-first: the cached set is prefix-closed after every request
            let cached: BTreeSet<BlockHash> = c.cached_blocks().iter().map(|b| b.hash).collect();
            for b in c.cached_blocks() {
                if let Some(p) = b.parent {
                    assert!(cached.contains(&p), "orphaned cached block: leaf-first violated");
                }
            }
        }
        (digests, c.take_evicted().into_iter().map(|e| e.hash).collect(), c.stats())
    }

    #[test]
    fn m6_deterministic_and_leaf_first_under_pressure() {
        let mk = || {
            let mut c = core(tight(9));
            c.set_session_policy(Some(SessionPolicyConfig::default()));
            c.set_eviction_log(true);
            c
        };
        let (mut a, mut b) = (mk(), mk());
        let ra = pressure_workload(&mut a, true);
        let rb = pressure_workload(&mut b, true);
        assert_eq!(ra, rb, "same inputs -> same eviction order, plans and stats");
        assert!(ra.2.evicted_pages > 0, "workload must evict");
        assert_eq!(a.session_policy_stats().unwrap().evictions, ra.2.evicted_pages);
    }

    #[test]
    fn m6_flag_off_reproduces_h0_exactly() {
        let mut plain = core(tight(9));
        plain.set_eviction_log(true);
        let r0 = pressure_workload(&mut plain, false);
        // the API is inert while off, including after being switched on and off again
        let mut off = core(tight(9));
        off.set_eviction_log(true);
        off.set_session_policy(Some(SessionPolicyConfig::default()));
        off.set_session_policy(None);
        off.set_persist(true);
        for i in 0..14u64 {
            off.bind_session(i, i % 4);
            off.note_session_clock(7 * i);
            off.note_session_done(i % 4, true, 7 * i);
        }
        let r1 = pressure_workload(&mut off, false);
        assert_eq!(r0, r1);
        assert!(off.take_spill_io().is_empty() && off.session_policy_stats().is_none());
    }

    #[test]
    fn m6_spill_decision_wires_to_the_io_queue_at_eviction_not_creation() {
        let mut c = core(tight(3));
        c.set_persist(true);
        c.set_session_policy(Some(SessionPolicyConfig { spill: Some(SpillBudget::qwen36(1_000_000_000)) }));
        c.set_eviction_log(true);
        let p1: Vec<u32> = (1..=9).collect();
        c.note_session_clock(1_000);
        serve(&mut c, 1, 1, p1.clone());
        c.note_session_done(1, true, 1_500);
        assert!(c.take_io().iter().all(|a| !matches!(a, IoAction::PersistBlock { .. })), "no creation-time writes while spill gating is on");
        assert!(c.take_spill_io().is_empty());
        serve(&mut c, 2, 2, (201..=206).collect()); // 3 pages: 2 cached + 1 free, needs 2 -> evicts session 1's leaf
        let spills = c.take_spill_io();
        let leaf = *blocks_of(&p1).last().unwrap();
        assert_eq!(evicted_hashes(&mut c), vec![leaf]);
        match spills.as_slice() {
            [IoAction::PersistBlock { hash, block_index, tokens, parent, .. }] => {
                assert_eq!((*hash, *block_index, tokens.as_slice()), (leaf, 1, &p1[4..8]));
                assert_eq!(*parent, Some(blocks_of(&p1)[0]));
            }
            other => panic!("expected exactly the victim's PersistBlock, got {other:?}"),
        }
        assert_eq!(c.session_policy_stats().unwrap().spilled, 1);
    }
}

/// Gates 2-4 of docs/RT_SCHEDULER_DESIGN.md against the reference engine.
#[cfg(all(test, feature = "rt-engine"))]
mod engine_gates {
    use super::driver::spawn;
    use super::*;
    use crate::rt::discover::{reference_test_model, ModelDesc};
    use crate::rt::engine::{Engine, ExecutorKind, PoolConfig};
    use crate::rt::policy::{HyperbolicPolicy, LruPolicy};
    use std::sync::Arc;

    fn attention_only() -> ModelDesc {
        let mut m = reference_test_model();
        m.layers[2] = m.layers[0];
        m.recurrent_state_bytes = 0;
        m
    }

    fn pool(page_count: u32) -> PoolConfig {
        PoolConfig {
            page_tokens: 4,
            page_count,
            host_page_count: 0,
            snapshot_count: 16,
            max_in_flight: 2,
            executor: ExecutorKind::Reference,
        }
    }

    fn sched_cfg(model: &ModelDesc, page_count: u32) -> SchedulerConfig {
        SchedulerConfig {
            page_tokens: 4,
            page_count,
            snapshot_count: 16,
            vocab_size: model.vocab_size,
            has_recurrent: model.has_recurrent(),
            mode: Mode::Deterministic,
            max_running: 4,
            max_seqs_per_step: 8,
            token_budget: 24,
            prefill_chunk: 6,
            prefix_cache: true,
        }
    }

    fn request(id: u64, prompt: Vec<u32>, max_new: u32, seeded: bool) -> Request {
        Request {
            id,
            prompt,
            max_new_tokens: max_new,
            sampling: if seeded {
                RequestSampling::Seeded { seed: 7, temperature: 0.9, top_p: 0.95, top_k: 40 }
            } else {
                RequestSampling::Greedy
            },
            stop_tokens: vec![],
            cache_salt: b"reference".to_vec(),
        }
    }

    /// One request alone on a fresh engine and scheduler.
    async fn cold(model: &ModelDesc, r: Request) -> Completion {
        let engine = Arc::new(Engine::create(model, &pool(64)).unwrap());
        let (h, task) = spawn(engine, sched_cfg(model, 64), Box::new(LruPolicy::new())).unwrap();
        let c = h.generate(r).await.unwrap();
        drop(h);
        task.await.unwrap().unwrap();
        c
    }

    fn workload() -> Vec<Request> {
        let shared: Vec<u32> = (1..=13).map(|t| t * 7 % 500).collect();
        (1..=6u64)
            .map(|id| {
                let mut p = shared.clone();
                p.extend((0..id as u32).map(|k| 300 + k + id as u32));
                request(id, p, 6 + id as u32 % 3, id % 2 == 0)
            })
            .collect()
    }

    async fn warm_sequential_equals_cold(model: ModelDesc) {
        let engine = Arc::new(Engine::create(&model, &pool(64)).unwrap());
        let (h, task) = spawn(engine, sched_cfg(&model, 64), Box::new(LruPolicy::new())).unwrap();
        let mut hits = 0;
        for r in workload() {
            let warm = h.generate(r.clone()).await.unwrap();
            let base = cold(&model, r).await;
            assert_eq!(warm.tokens, base.tokens, "request {}: warm cache changed the output", warm.id);
            assert_eq!(warm.reason, FinishReason::Length);
            hits += warm.prefix_hit_tokens;
        }
        drop(h);
        let stats = task.await.unwrap().unwrap();
        assert!(hits > 0, "later requests must hit the shared prefix");
        assert_eq!(u64::from(hits), stats.prefix_hit_tokens);
    }

    #[tokio::test]
    async fn gate2_prefix_cache_exact_attention_only() {
        warm_sequential_equals_cold(attention_only()).await;
    }

    #[tokio::test]
    async fn gate2_prefix_cache_exact_hybrid_align_mode() {
        warm_sequential_equals_cold(reference_test_model()).await;
    }

    #[tokio::test]
    async fn gate3_concurrent_requests_equal_cold_runs() {
        for model in [attention_only(), reference_test_model()] {
            let engine = Arc::new(Engine::create(&model, &pool(64)).unwrap());
            let (h, task) = spawn(engine, sched_cfg(&model, 64), Box::new(HyperbolicPolicy::new())).unwrap();
            let joins: Vec<_> = workload()
                .into_iter()
                .map(|r| {
                    let h = h.clone();
                    tokio::spawn(async move { h.generate(r).await })
                })
                .collect();
            let mut got = Vec::new();
            for j in joins {
                got.push(j.await.unwrap().unwrap());
            }
            drop(h);
            task.await.unwrap().unwrap(); // includes the conservation check (gate 4)
            for (c, r) in got.iter().zip(workload()) {
                assert_eq!(c.id, r.id);
                assert_eq!(c.tokens, cold(&model, r).await.tokens, "request {} differs under concurrency", c.id);
            }
        }
    }

    /// RoPE/TPPE A/B, H1 (docs/RT_ROPE_TPPE_AB_PREREGISTRATION.md): the TPPE arm
    /// keeps prefix-cache exactness and concurrency exactness.
    #[tokio::test]
    async fn ab_h1_tppe_arm_prefix_cache_exact() {
        use crate::rt::discover::frozen_tppe_arm_b;
        warm_sequential_equals_cold(attention_only().with_tppe(frozen_tppe_arm_b())).await;
        warm_sequential_equals_cold(reference_test_model().with_tppe(frozen_tppe_arm_b())).await;
    }

    #[tokio::test]
    async fn ab_h1_tppe_arm_concurrency_exact_and_tppe_is_active() {
        use crate::rt::discover::frozen_tppe_arm_b;
        let a = reference_test_model();
        let b = a.with_tppe(frozen_tppe_arm_b());
        let engine = Arc::new(Engine::create(&b, &pool(64)).unwrap());
        let (h, task) = spawn(engine, sched_cfg(&b, 64), Box::new(LruPolicy::new())).unwrap();
        let joins: Vec<_> = workload()
            .into_iter()
            .map(|r| {
                let h = h.clone();
                tokio::spawn(async move { h.generate(r).await })
            })
            .collect();
        let mut differs = false;
        for (j, r) in joins.into_iter().zip(workload()) {
            let got = j.await.unwrap().unwrap();
            assert_eq!(got.tokens, cold(&b, r.clone()).await.tokens, "TPPE request {} differs under concurrency", got.id);
            differs |= got.tokens != cold(&a, r).await.tokens;
        }
        drop(h);
        task.await.unwrap().unwrap();
        assert!(differs, "TPPE arm must change outputs relative to RoPE (otherwise the arm is inert)");
    }

    #[tokio::test]
    async fn gate4_eviction_under_pressure_stays_exact() {
        // 12 pages: requests must evict each other's cached blocks.
        let model = attention_only();
        let engine = Arc::new(Engine::create(&model, &pool(12)).unwrap());
        let (h, task) = spawn(engine, sched_cfg(&model, 12), Box::new(LruPolicy::new())).unwrap();
        for r in workload() {
            let warm = h.generate(r.clone()).await.unwrap();
            assert_eq!(warm.tokens, cold(&model, r).await.tokens);
        }
        drop(h);
        let stats = task.await.unwrap().unwrap();
        assert!(stats.evicted_pages > 0, "pressure must force eviction");
    }

    use super::driver::{spawn_with, BlockRecord, Persistence, PersistSink, RestoredBlock, StateRecord};
    use std::sync::Mutex;

    #[derive(Default)]
    struct Mem {
        blocks: Vec<BlockRecord>,
        states: Vec<StateRecord>,
    }
    struct MemSink(Arc<Mutex<Mem>>);
    impl PersistSink for MemSink {
        fn block(&mut self, r: BlockRecord) {
            self.0.lock().unwrap().blocks.push(r);
        }
        fn state(&mut self, r: StateRecord) {
            self.0.lock().unwrap().states.push(r);
        }
    }

    fn restored(mem: &Mem) -> Vec<RestoredBlock> {
        mem.blocks
            .iter()
            .map(|b| RestoredBlock {
                hash: b.hash,
                parent: b.parent,
                tokens: b.tokens.clone(),
                salt: b.salt.clone(),
                page: b.page.clone(),
                state: mem.states.iter().find(|s| s.hash == b.hash).map(|s| s.state.clone()),
                node: None,
            })
            .collect()
    }

    /// Run the workload on a persisting engine, "restart" (fresh engine and
    /// scheduler adopting the persisted blocks), rerun: every output equals
    /// its cold run, and the restarted engine serves prefix hits from the
    /// first request on.
    async fn restart_warm_equals_cold(model: ModelDesc) {
        let mem = Arc::new(Mutex::new(Mem::default()));
        let engine = Arc::new(Engine::create(&model, &pool(64)).unwrap());
        let p = Persistence { restore: Vec::new(), sink: Box::new(MemSink(mem.clone())) };
        let (h, task, rep) = spawn_with(engine, sched_cfg(&model, 64), Box::new(LruPolicy::new()), Some(p)).unwrap();
        assert_eq!(rep.offered, 0);
        for r in workload() {
            h.generate(r).await.unwrap();
        }
        drop(h);
        let s1 = task.await.unwrap().unwrap();
        let blocks = restored(&mem.lock().unwrap());
        assert!(!blocks.is_empty());
        if model.has_recurrent() {
            assert!(blocks.iter().any(|b| b.state.is_some()), "hybrid model must persist boundary states");
            assert_eq!(mem.lock().unwrap().states.len() as u64, s1.cached_snapshots);
        }

        let engine = Arc::new(Engine::create(&model, &pool(64)).unwrap());
        let p = Persistence { restore: blocks.clone(), sink: Box::new(MemSink(Arc::new(Mutex::new(Mem::default())))) };
        let (h, task, rep) = spawn_with(engine, sched_cfg(&model, 64), Box::new(LruPolicy::new()), Some(p)).unwrap();
        assert_eq!(rep.offered, blocks.len() as u64);
        assert_eq!(rep.refused, 0, "{rep:?}");
        assert_eq!(rep.adopted, rep.offered);
        let mut first = true;
        for r in workload() {
            let warm = h.generate(r.clone()).await.unwrap();
            assert_eq!(warm.tokens, cold(&model, r).await.tokens, "request {}: restored cache changed the output", warm.id);
            if first {
                assert!(warm.prefix_hit_tokens > 0, "first request after restart must hit restored blocks");
                first = false;
            }
        }
        drop(h);
        let s2 = task.await.unwrap().unwrap();
        assert_eq!(s2.adopted_blocks, rep.adopted);
    }

    #[tokio::test]
    async fn gate5_restart_warm_equals_cold_attention_only() {
        restart_warm_equals_cold(attention_only()).await;
    }

    #[tokio::test]
    async fn gate5_restart_warm_equals_cold_hybrid() {
        restart_warm_equals_cold(reference_test_model()).await;
    }

    #[tokio::test]
    async fn gate5_restart_warm_equals_cold_tppe_arm() {
        use crate::rt::discover::frozen_tppe_arm_b;
        restart_warm_equals_cold(reference_test_model().with_tppe(frozen_tppe_arm_b())).await;
    }

    /// Mutation check for gate 5: a restored page with wrong bytes must change
    /// outputs (otherwise the gate could not see a corrupted restore), and a
    /// record whose tokens do not match its claimed hash is refused.
    #[tokio::test]
    async fn gate5_detects_corruption() {
        let model = attention_only();
        let mem = Arc::new(Mutex::new(Mem::default()));
        let engine = Arc::new(Engine::create(&model, &pool(64)).unwrap());
        let p = Persistence { restore: Vec::new(), sink: Box::new(MemSink(mem.clone())) };
        let (h, task, _) = spawn_with(engine, sched_cfg(&model, 64), Box::new(LruPolicy::new()), Some(p)).unwrap();
        let r0 = workload().remove(0);
        h.generate(r0.clone()).await.unwrap();
        drop(h);
        task.await.unwrap().unwrap();
        let good = restored(&mem.lock().unwrap());

        let mut bad_tokens = good.clone();
        bad_tokens[0].tokens[0] ^= 1;
        let mut bad_bytes = good.clone();
        for v in &mut bad_bytes[0].page {
            *v += 0.25;
        }
        let engine = Arc::new(Engine::create(&model, &pool(64)).unwrap());
        let p = Persistence { restore: bad_tokens, sink: Box::new(MemSink(Arc::new(Mutex::new(Mem::default())))) };
        let (h, task, rep) = spawn_with(engine, sched_cfg(&model, 64), Box::new(LruPolicy::new()), Some(p)).unwrap();
        assert!(rep.refused >= 1, "token tamper must be refused: {rep:?}");
        drop(h);
        task.await.unwrap().unwrap();

        let engine = Arc::new(Engine::create(&model, &pool(64)).unwrap());
        let p = Persistence { restore: bad_bytes, sink: Box::new(MemSink(Arc::new(Mutex::new(Mem::default())))) };
        let (h, task, rep) = spawn_with(engine, sched_cfg(&model, 64), Box::new(LruPolicy::new()), Some(p)).unwrap();
        assert_eq!(rep.refused, 0, "byte integrity is the store's digest gate, not the core's");
        let warm = h.generate(r0.clone()).await.unwrap();
        assert!(warm.prefix_hit_tokens > 0);
        assert_ne!(warm.tokens, cold(&model, r0).await.tokens, "corrupted restored bytes must be visible in outputs");
        drop(h);
        task.await.unwrap().unwrap();
    }

    /// S-G2 (docs/RT_CONTEXT_TRIE_PLACEMENT_PREREGISTRATION.md): the same
    /// tokens under different node kinds and span boundaries produce
    /// bitwise-identical K/V pages and identical outputs.
    #[tokio::test]
    async fn sg2_kind_cannot_change_bytes() {
        use crate::rt::ctx_trie::NodeKind;
        let model = attention_only();
        let prompt: Vec<u32> = (1..=45).map(|t| t * 11 % 500).collect();
        let typings: [Vec<(NodeKind, std::ops::Range<u32>)>; 3] = [
            vec![],
            vec![(NodeKind::System, 0..10), (NodeKind::Document, 10..30), (NodeKind::UserTurn, 30..45)],
            vec![(NodeKind::ToolResult, 0..3), (NodeKind::Code, 3..45)],
        ];
        let mut outs = Vec::new();
        for spans in &typings {
            let engine = Engine::create(&model, &pool(64)).unwrap();
            let pages = engine.alloc_pages(64).unwrap();
            let snaps = engine.alloc_snapshots(16).unwrap();
            let mut core = SchedulerCore::new(sched_cfg(&model, 64), pages, snaps, Box::new(LruPolicy::new())).unwrap();
            core.submit_typed(request(1, prompt.clone(), 3, false), spans).unwrap();
            let mut tokens = Vec::new();
            while let Some(plan) = core.next_step().unwrap() {
                let out = engine.run(&plan).await.unwrap();
                let r: Vec<SeqResult> =
                    out.seqs.iter().map(|s| SeqResult { seq_id: s.seq_id, tokens: s.tokens.clone(), status: s.status }).collect();
                for c in core.complete_step(plan.plan_id(), &r).unwrap() {
                    tokens = c.tokens;
                }
            }
            let mut blocks: Vec<(BlockHash, Vec<u32>)> = core
                .cached_blocks()
                .iter()
                .map(|b| (b.hash, engine.read_page(b.page).unwrap().iter().map(|x| x.to_bits()).collect()))
                .collect();
            blocks.sort();
            assert_eq!(blocks.len(), 11, "45 prompt + 2 fed-back tokens -> 11 full blocks");
            outs.push((tokens, blocks));
        }
        assert_eq!(outs[0], outs[1], "typed vs untyped");
        assert_eq!(outs[0], outs[2], "different kinds and boundaries");
    }

    #[tokio::test]
    async fn driver_rejects_oversized_and_duplicate_requests() {
        let model = attention_only();
        let engine = Arc::new(Engine::create(&model, &pool(8)).unwrap());
        let (h, task) = spawn(engine, sched_cfg(&model, 8), Box::new(LruPolicy::new())).unwrap();
        assert!(h.generate(request(1, vec![1; 40], 1, false)).await.is_err());
        assert!(h.generate(request(2, vec![1, 2], 1, false)).await.is_ok());
        drop(h);
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn g5_prefix_reuse_exact_recurrent() {
        let model = reference_test_model();
        let engine = Arc::new(Engine::create(&model, &pool(64)).unwrap());
        let cfg = sched_cfg(&model, 64);
        let (h, task) = spawn(engine.clone(), cfg.clone(), Box::new(LruPolicy::new())).unwrap();
        let prefix: Vec<u32> = (1..=20).collect();
        let _ = h.generate(request(1, prefix.clone(), 1, false)).await.unwrap();
        let mut p2 = prefix.clone();
        p2.extend([100u32, 101, 102, 103, 104]);
        let warm = h.generate(request(2, p2.clone(), 5, false)).await.unwrap();
        drop(h);
        task.await.unwrap().unwrap();

        let engine2 = Arc::new(Engine::create(&model, &pool(64)).unwrap());
        let (h2, task2) = spawn(engine2, cfg, Box::new(LruPolicy::new())).unwrap();
        let cold = h2.generate(request(3, p2, 5, false)).await.unwrap();
        drop(h2);
        task2.await.unwrap().unwrap();

        println!("warm tokens: {:?}", warm.tokens);
        println!("cold tokens: {:?}", cold.tokens);
        println!("warm prefix_hit: {}", warm.prefix_hit_tokens);
        assert!(warm.prefix_hit_tokens >= 4, "prefix hit too small");
        assert_eq!(warm.tokens, cold.tokens, "prefix reuse not exact");
    }
}
