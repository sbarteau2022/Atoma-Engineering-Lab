//! The scheduling state machine.
//!
//! [`SchedulerCore`] decides every step plan from its own state and the
//! inputs it is given. It has no clock, no randomness, no awaits and only
//! ordered collections, so the same input log always produces the same plans
//! and the same decisions. Every input is one [`InputEvent`] given to
//! [`SchedulerCore::apply`], which seals the input into the input chain
//! *before* anything is decided, decides, seals each decision into the
//! decision chain, and returns the receipts together with the typed output.
//! Of the logs the core keeps only the two chain heads, so whoever calls it
//! decides what to keep. Its own memory does not grow with the number of
//! events (finding F8's growth, G-S6), except under stage OFF
//! (`spill_snapshots`), where it remembers every block on disk.
//!
//! Provenance: the rules of lookup, admission, eviction, preemption, planning,
//! block registration, finishing and conservation are carried from
//! `sandbox/scheduler/src/rt/scheduler.rs` of
//! `sbarteau2022/Rust-TS-Tokio-Inference-Engine` at `e2ef7dc524`, with the
//! source tests that pin them (`machine/source_tests.rs`). Written here: the
//! result check before anything is applied (F4, F7), cancel, tick and step
//! failure (F5, F6), the records, the step ahead, the disk. What was left out,
//! and why, is in `evidence/intake/scheduler/AUDIT.txt`.
//!
//! # Map
//!
//! | Module | What it does |
//! |---|---|
//! | `open` | what a configuration and a pool must hold |
//! | `input` | submit, cancel, tick |
//! | `cache` | lookup, the pools, eviction |
//! | `admission` | which waiting request runs next, preemption |
//! | `planning` | one step plan, and the one ahead |
//! | `results` | the engine's result, the end of a request |
//! | `typed` | the typed-DAG prefix index |
//! | `disk` | evicted pages and checkpoints on disk |
//!
//! # One step ahead
//!
//! At most two steps are in flight (ONE_MIND.md §3.4.1.1). `RequestStep` with any step in flight is answered
//! `NoPlan(InFlight)`. `RequestStepAhead` with exactly one in flight plans
//! the step after it, before its result is known, only where that result
//! cannot change the plan: nothing waits for admission, every running
//! sequence is in the step in flight and samples in it, none ends there by
//! length, is cancelled or replies under teacher forcing, no recurrent state,
//! no typed index, no drafts, and the free pages cover every page the step
//! ahead could need. Each sequence of the step ahead is a relay
//! (`RT_SEQ_RELAY`): its query token is the one the engine produces for it in
//! the step before. Of the policy only [`Policy::take`] is asked, row by row
//! in admission order; [`Policy::width`] and [`Policy::take_order`] are not.
//! Under a policy that answers either (`fcfs-lane`, `fcfs-lane+width`), the
//! step ahead may order its rows otherwise than depth 1 would, and does not
//! ask the width again where depth 1 would, so the decision logs of the two
//! depths can differ for the same requests; each replays from its own
//! inputs. Asking them here would change what recorded depth-2 runs decided.
//! Under a policy that answers neither, the plan is the one depth 1 builds
//! after the result, unless a sequence ends in the step in flight by a stop
//! token, an engine failure or a cancel. Such a sequence is then in the step
//! ahead too: it is marked to finish, keeps what
//! it holds until that step completes, and the token that step gives it is
//! dropped (`SchedStats::late_finishes`). Results come back in plan order.

use crate::abi::{
    PageRef, PlanLimits, Sampling, SeqResult, SeqStep, SnapRef, StepPlan, StepResult, MAX_DRAFTS,
    MAX_SEQS_PER_PLAN, MAX_TOKENS_PER_PLAN, RT_ABI_VERSION, RT_OK,
};
use crate::determinism::derive_seed;
use crate::log::{sha256, Chain, DecisionBody, DecisionReceipt, InputBody, InputReceipt};
use crate::pages::{key as pkey, BlockHash, BlockManager};
use crate::policy::{
    buckets_of, calibrated_probability, policy_digest, reuse_probability, Admission,
    AdmissionPreemptView, AdmissionView, DraftView, EvictionView, PageMeta, Phase, Placement,
    Policy, PreemptView, Ratio, ReuseCalibration, RowCost, RowKind, RunView, SeqView, Settled,
    ShrinkView, Take, TakeEntry, TakeOrderView, WaitingEntry, WaitingView, WidthCost,
    WidthObservation, WidthView, MAX_ADMISSION_WINDOW,
};
use crate::record::{
    CancelState, Decision, EvictStop, InputEvent, NoPlanReason, PlanEntry, PlanLimit, Release,
    SkipReason, VictimOutcome, VictimRecord,
};
use crate::refusal::{InvariantSite, Refusal, RefusalKind};
use crate::types::{
    CachedBlock, Completion, FinishReason, IoAction, PrefixIndex, Request, RequestSampling,
    SchedStats, SchedulerConfig, MAX_POOL_ENTRIES, MAX_PROMPT_TOKENS, MAX_SALT_BYTES,
    MAX_STOP_TOKENS,
};
use om_dag::{next_turn_cut, turn_edges};
use om_ir::digest::Digest32;
use om_ir::text::Span;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

mod admission;
mod cache;
mod disk;
mod input;
mod open;
mod planning;
mod results;
#[cfg(test)]
mod session;
mod typed;
mod value;

use open::{eff_chunk, validate_open};
#[cfg(test)]
pub(crate) use session::Session;

/// Steps in flight at most: the step running and the step planned ahead of its
/// result.
pub const MAX_IN_FLIGHT: usize = 2;

/// Why a configuration can never plan a step ahead, whatever its requests: the
/// conditions of `build_ahead` that hold for a whole run. A driver asked for
/// two steps in flight under one of them runs one, and says which.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoAhead {
    /// The model has a recurrent layer: the state the step in flight writes
    /// is the next step's input.
    RecurrentLayers,
    /// The typed (DAG) prefix index (`PrefixIndex::Dag`).
    TypedIndex,
    /// The policy drafts (the draft lane, packet B1-LANE).
    DraftLane,
}

impl NoAhead {
    /// The name reports and records use.
    pub fn name(self) -> &'static str {
        match self {
            NoAhead::RecurrentLayers => "recurrent_layers",
            NoAhead::TypedIndex => "typed_index",
            NoAhead::DraftLane => "draft_lane",
        }
    }
}

/// The first run-long reason `cfg` can never plan a step ahead, `None` when
/// some step may be. `drafts` is whether the policy drafts
/// ([`Policy::draft_rules`] is `Some`). `build_ahead` asks this, so the two
/// cannot disagree.
pub fn never_ahead(cfg: &SchedulerConfig, drafts: bool) -> Option<NoAhead> {
    if cfg.has_recurrent {
        Some(NoAhead::RecurrentLayers)
    } else if cfg.prefix_index.typed() {
        Some(NoAhead::TypedIndex)
    } else if drafts {
        Some(NoAhead::DraftLane)
    } else {
        None
    }
}

/// The policy decision point a [`RefusalKind::PolicyAnswer`] names.
pub(crate) const POINT_EVICT: u64 = 2;
/// See [`POINT_EVICT`].
pub(crate) const POINT_TAKE: u64 = 3;
/// See [`POINT_EVICT`].
pub(crate) const POINT_PREEMPT: u64 = 4;
/// See [`POINT_EVICT`]. Packet SC-1.
pub(crate) const POINT_SHRINK: u64 = 5;
/// See [`POINT_EVICT`]. Packet SC-2: the admission order.
pub(crate) const POINT_ORDER: u64 = 6;
/// See [`POINT_EVICT`]. Packet SC-2b: the take order.
pub(crate) const POINT_TAKE_ORDER: u64 = 7;
/// See [`POINT_EVICT`]. Packet SC-2b: admission preemption.
pub(crate) const POINT_ADMIT_PREEMPT: u64 = 8;
/// The most step measurements kept between two asks of the width; older ones
/// are dropped first.
const MAX_WIDTH_OBSERVED: usize = 8;
/// See [`POINT_EVICT`]. Packet SC-4: the width.
pub(crate) const POINT_WIDTH: u64 = 9;

/// Preemptions after which a running request is kept: chosen as a victim once
/// more, it stays, goes first in every step and may preempt every other one,
/// until it ends. One request is kept at a time. A policy alone cannot promise
/// an end: two requests that each fit the pool, and not together, can preempt
/// each other for ever just before each reaches its next token. The bound is
/// [`crate::policy::OVERTAKE_LIMIT`]'s, so a class rule never meets it.
const KEEP_AFTER: u32 = crate::policy::OVERTAKE_LIMIT;

fn skey(s: SnapRef) -> (u32, u32) {
    (s.index, s.generation)
}

/// Packet SV-2, ONE_MIND.md §8.4.9. Identity of a prompt-end checkpoint.
/// Not a block hash: the domain string keeps it off the page chain.
fn prompt_end_key(tokens: &[u32], salt: &[u8]) -> BlockHash {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"sv2-prompt-end");
    h.update((salt.len() as u64).to_le_bytes());
    h.update(salt);
    h.update((tokens.len() as u64).to_le_bytes());
    for t in tokens {
        h.update(t.to_le_bytes());
    }
    h.finalize().into()
}

fn inv(site: InvariantSite, a: u64, b: u64) -> Refusal {
    Refusal::invariant(site, a, b)
}

struct Seq {
    req: Request,
    /// Prompt followed by generated tokens.
    tokens: Vec<u32>,
    /// Tokens whose K/V and state are computed (the next context length).
    computed: u32,
    /// Block table: cached pages acquired at admission, then lazily granted.
    pages: Vec<PageRef>,
    /// Chain hashes of the full blocks accounted so far.
    hashes: Vec<BlockHash>,
    /// The same chain, kept for the draft rule when the prefix cache is off
    /// and `hashes` stays empty (LANE-LINEAR): extended in `ask_drafts`, one
    /// page hash per full computed page, so the rule never hashes or
    /// compares the whole sequence.
    draft_chain: Vec<BlockHash>,
    /// Current recurrent state (None before the first step).
    snap: Option<SnapRef>,
    /// Snapshot slots this sequence owns (2 for recurrent models).
    own_snaps: Vec<SnapRef>,
    generated: u32,
    prefix_hit: u32,
    steps: u32,
    /// Set while a step with this sequence is in flight and the request was
    /// cancelled or expired, or (packet ASYNC-1) it ended in a step while
    /// already in the step planned ahead: the sequence is finished with this
    /// reason when the last step naming it completes.
    doomed: Option<FinishReason>,
}

impl Seq {
    fn pending(&self) -> u32 {
        self.tokens.len() as u32 - self.computed
    }

    /// Whether the next token it is given is the last it may have.
    fn next_is_last(&self) -> bool {
        self.generated + 1 >= self.req.max_new_tokens
    }
}

/// What the core remembers about each cached block (for leaf-first
/// eviction and for the disk).
#[derive(Clone, Debug)]
struct BlockInfo {
    parent: Option<BlockHash>,
    tokens: Vec<u32>,
    salt: Vec<u8>,
    /// Cached children (blocks whose parent is this block).
    children: u32,
}

struct CachedSnap {
    snap: SnapRef,
    /// Sequences whose current state is this snapshot.
    users: u32,
    last_access: u64,
    /// Packet SV-2, ONE_MIND.md §8.4.9. The page this checkpoint slab is keyed by.
    page: PageRef,
}

/// A lookup's answer: the hit blocks' hashes, their pages (`None`: stage
/// OFF page runs, on disk only, so an admission restores it into a fresh
/// page), and the checkpoint at the hit's end for a recurrent model.
type Hit = (Vec<BlockHash>, Vec<Option<PageRef>>, HitSnap);

/// Stage OFF, page runs (ONE_MIND.md §3.4.5.6 revision 3). What a spilled
/// block needs to enter the cache again: what `note_cached` and the page's
/// metadata hold, which the eviction removed.
#[derive(Clone, Debug)]
struct SpilledBlock {
    parent: Option<BlockHash>,
    tokens: Vec<u32>,
    salt: Vec<u8>,
    prefix_depth: u32,
    /// The block was computed again while its page was on its way to the
    /// disk: the file is an earlier writer's and is not listed.
    stale: bool,
}

/// Where the checkpoint at a hit's end is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HitSnap {
    /// No checkpoint (no hit, or a model with no recurrent layer).
    None,
    /// In a slot of the snapshot pool.
    Resident(SnapRef),
    /// Stage OFF: on disk only; an admission restores it into a fresh slot.
    Spilled,
}

/// A fault and the text of the error behind it, where an index gave one
/// (review B1-DAG F4). The log keeps the typed refusal; the text is kept
/// beside the latched fault for whoever reads it.
struct Fault {
    refusal: Refusal,
    cause: Option<String>,
}

impl From<Refusal> for Fault {
    fn from(refusal: Refusal) -> Fault {
        Fault {
            refusal,
            cause: None,
        }
    }
}

struct InFlightEntry {
    seq_id: u64,
    query_len: u32,
    out: Option<SnapRef>,
    /// The drafts planned after the query token (packet B1-LANE); empty for
    /// every plan of a policy that does not draft.
    drafts: Vec<u32>,
}

struct InFlight {
    plan_id: u64,
    entries: Vec<InFlightEntry>,
    /// The width in force when the plan was built.
    width: u32,
}

/// What an input produced, besides its decisions.
#[derive(Clone, Debug, PartialEq)]
pub enum Output {
    /// The core opened.
    Opened,
    /// A request was queued.
    Queued,
    /// The input was refused and changed no scheduling state (a refused submit
    /// is counted in `SchedStats::rejected`), or, for a fault, the core
    /// stopped (see [`SchedulerCore::fault`]).
    Refused(Refusal),
    /// A request was cancelled. `finished` is empty when the request is in a
    /// step in flight: it finishes when that step completes.
    Cancelled { finished: Vec<Completion> },
    /// The clock advanced; requests past their deadline finished or, if in
    /// flight, will finish when their step completes.
    Ticked { finished: Vec<Completion> },
    /// A step was planned. `finished` holds requests that ended while it was
    /// planned (see [`FinishReason::PoolExhausted`]).
    Plan {
        plan: StepPlan,
        finished: Vec<Completion>,
    },
    /// No step was planned.
    NoPlan {
        reason: NoPlanReason,
        finished: Vec<Completion>,
    },
    /// The result of the step in flight was applied.
    Stepped { finished: Vec<Completion> },
    /// The step in flight was failed as a whole.
    StepFailed { finished: Vec<Completion> },
    /// Stage OFF. A spilled checkpoint was noted as on disk.
    Spilled,
    /// Stage OFF, page runs. A spilled page was noted as on disk.
    PageSpilled,
    /// The disk budget is in force.
    DiskBudget,
}

/// Everything one input did: its sealed receipt, the sealed decisions it
/// caused in order, the persistence work it asks for, and its output.
#[derive(Clone, Debug)]
pub struct Applied {
    pub input: InputReceipt,
    pub decisions: Vec<DecisionReceipt>,
    pub io: Vec<IoAction>,
    pub output: Output,
}

/// One remembered eviction: the block, its calibration cell and the probability
/// predicted for it when it was evicted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Evicted {
    hash: BlockHash,
    buckets: (u8, u8),
    predicted: Ratio,
    laplace: Ratio,
}

/// Deterministic synchronous scheduling core. See the module documentation.
pub struct SchedulerCore {
    cfg: SchedulerConfig,
    policy: Box<dyn Policy>,
    policy_digest: Digest32,
    free_pages: BTreeSet<(u32, u32)>,
    free_snaps: BTreeSet<(u32, u32)>,
    /// Packet MEM-8. Under a byte budget, the pages and slots of the pools
    /// that are out of use because the budget's bytes are elsewhere.
    held_pages: BTreeSet<(u32, u32)>,
    held_snaps: BTreeSet<(u32, u32)>,
    /// The cached state the request being admitted resumes from, while room
    /// is made for it (packet MEM-8): never given up.
    hit_state: Option<BlockHash>,
    all_pages: usize,
    all_snaps: usize,
    blocks: BlockManager,
    /// Mirror of successful registrations (we are the only `BlockManager` caller).
    meta: BTreeMap<(u32, u32), PageMeta>,
    snap_cache: BTreeMap<BlockHash, CachedSnap>,
    /// Prompt-end checkpoints (LMCache unfull chunk). Packet SV-2, §8.4.9.
    /// Kept only while the page they are keyed by is still held or cached.
    prompt_ends: BTreeMap<BlockHash, CachedSnap>,
    waiting: VecDeque<Request>,
    /// Running sequences in admission order.
    running: Vec<Seq>,
    /// Pages hashed into `Seq::draft_chain` so far (LANE-LINEAR): the count
    /// the "one hash per full page" bound is tested on.
    #[cfg(test)]
    draft_chain_hashed: u64,
    /// Steps in flight in plan order, at most [`MAX_IN_FLIGHT`]; results come
    /// back in this order.
    in_flight: VecDeque<InFlight>,
    /// Logical access counter (not the caller's clock).
    tick: u64,
    /// The caller's last `Tick`.
    now: u64,
    next_plan_id: u64,
    /// The ABI version plans are written in: this build's, or, in a replay,
    /// the version of the build that made the record.
    plan_version: u32,
    last_completed: Option<u64>,
    stats: SchedStats,
    /// Original prompt length per live request (preserved across preemption).
    orig_prompt_len: BTreeMap<u64, usize>,
    /// Tokens generated before preemptions (seeded sampling continues from
    /// here).
    generated_offset: BTreeMap<u64, u32>,
    /// Preemptions per live request (the thrash count).
    times_preempted: BTreeMap<u64, u32>,
    /// The one running request nothing may preempt any more ([`KEEP_AFTER`]).
    kept: Option<u64>,
    blocks_info: BTreeMap<BlockHash, BlockInfo>,
    /// The hashes of the last `page_count` evicted blocks, by eviction order,
    /// and the same keyed by hash: the ground truth of
    /// `SchedStats::evicted_reasked_blocks`. Bounded by the pool, so it does
    /// not grow with the requests served.
    evicted_order: BTreeMap<u64, Evicted>,
    evicted_hashes: BTreeMap<BlockHash, u64>,
    evicted_next: u64,
    /// Calibration counts of the evictions settled so far, handed to the policy
    /// in every eviction view.
    calibration: ReuseCalibration,
    /// The typed-DAG prefix index, under `PrefixIndex::Dag` only (DAG-2).
    typed: Option<typed::TypedIndex>,
    /// Where the pieces of each live request's prompt also end, with
    /// `piece_tokens` and no typed index, which holds them itself.
    edges: BTreeMap<u64, Vec<u32>>,
    /// Requests put back by preemption, at the front of `waiting`.
    requeued: BTreeSet<u64>,
    /// Per waiting request, how many requests behind it were admitted while it
    /// waited. Kept only under a policy with an admission order; bounded by the
    /// queue.
    overtaken: BTreeMap<u64, u32>,
    /// Per request held at admission, the chain hashes of its prompt's first
    /// blocks, so that asking again hashes nothing twice. Dropped when it is
    /// admitted or ends.
    waiting_chains: BTreeMap<u64, Vec<BlockHash>>,
    /// The width in force: `max_running` until a policy answers one.
    width: u32,
    /// Per row count (index `rows - 1`), the steps measured and the sum of
    /// their nanoseconds per row: bounded by `max_running`.
    width_costs: Vec<(u64, u128)>,
    /// The steps measured since the width was last asked, at most
    /// `MAX_WIDTH_OBSERVED`.
    width_new: Vec<WidthObservation>,
    /// Per kind and row count, the steps measured and the sum of their
    /// nanoseconds per row: bounded by the kinds times the rows a plan can
    /// hold.
    step_costs: BTreeMap<(RowKind, u32), (u64, u128)>,
    fault: Option<Refusal>,
    /// The text of the error behind `fault`, when an index gave one. Not in
    /// the log, which holds the typed refusal.
    fault_cause: Option<String>,
    /// The text behind a fault of the input being applied, until the fault
    /// latches.
    cause: Option<String>,
    input_chain: Chain,
    decision_chain: Chain,
    pending: Vec<Decision>,
    io: Vec<IoAction>,
    finished: Vec<Completion>,
    /// Stage OFF. Evicted checkpoints asked to be spilled by this input and
    /// not yet confirmed by an `InputEvent::Spilled`; true when the block's
    /// checkpoint was computed again meanwhile, so the file is not listed.
    spill_pending: BTreeMap<BlockHash, bool>,
    /// Stage OFF. Checkpoints the driver confirmed on disk. A lookup counts
    /// them as hits; an admission on one restores it into a fresh slot.
    spilled: BTreeSet<BlockHash>,
    /// Stage OFF, page runs. Evicted pages asked to be spilled, by this input
    /// or an earlier one, and not yet confirmed by an
    /// `InputEvent::PageSpilled`.
    page_spill_pending: BTreeMap<BlockHash, SpilledBlock>,
    /// Stage OFF, page runs. Pages the driver confirmed on disk, resident
    /// again or not. A lookup's chain may run through one that is not
    /// resident; an admission writes it back into a fresh page.
    spilled_pages: BTreeMap<BlockHash, SpilledBlock>,
    /// Stage OFF, page runs. For a block, how many of its children's pages
    /// went to disk: the block's page is part of their restore point. Under
    /// a disk budget (packet MEM-2) a page leaving the disk takes its count
    /// away, so this is exact. Without one it only grows, one entry per
    /// parent a child was ever spilled under, and such a parent is spilled
    /// when evicted even once no child is listed on disk: runs recorded
    /// before the budget decided so, and replay so.
    spilled_children: BTreeMap<BlockHash, u32>,
    /// For a block, in the cache or not, how many of its children are cached:
    /// they need its page to be found.
    cached_children: BTreeMap<BlockHash, u32>,
    /// The budget of the files on disk, when the driver gave one.
    disk: disk::DiskBudget,
}

impl SchedulerCore {
    /// Opens a core over a pool and seals the opening input. `pages` and
    /// `snapshots` are every engine page and snapshot this scheduler may use,
    /// allocated by the caller and owned by the core from now on.
    ///
    /// Source: `SchedulerCore::new`, 369-442, with the checks of the audit's
    /// findings F17 added: `max_running <= max_seqs_per_step` (so every
    /// running sequence can be in a step) and `token_budget` within the plan
    /// limit (so a plan cannot be refused by the validator for its size).
    pub fn open(
        cfg: SchedulerConfig,
        pages: Vec<PageRef>,
        snapshots: Vec<SnapRef>,
        policy: Box<dyn Policy>,
    ) -> Result<(SchedulerCore, Applied), Refusal> {
        validate_open(&cfg, &pages, &snapshots)?;
        let typed = match cfg.prefix_index {
            PrefixIndex::Pages => None,
            PrefixIndex::Dag | PrefixIndex::DagDecoded => Some(
                typed::TypedIndex::new(
                    eff_chunk(&cfg),
                    cfg.page_tokens,
                    u64::from(cfg.page_count) * u64::from(cfg.page_tokens),
                )
                .map(|t| t.with_turns(cfg.piece_tokens.is_some()))
                .map_err(|_| inv(InvariantSite::Dag, 0, 0))?,
            ),
        };
        let free_pages: BTreeSet<_> = pages.iter().map(|&p| pkey(p)).collect();
        let free_snaps: BTreeSet<_> = snapshots.iter().map(|&s| skey(s)).collect();
        let digest = policy_digest(policy.as_ref());
        let event = InputEvent::Open {
            config: cfg.clone(),
            pages: pages.clone(),
            snapshots: snapshots.clone(),
        };
        let max_running = cfg.max_running;
        let mut core = SchedulerCore {
            cfg,
            policy,
            policy_digest: digest,
            all_pages: free_pages.len(),
            all_snaps: free_snaps.len(),
            free_pages,
            free_snaps,
            held_pages: BTreeSet::new(),
            held_snaps: BTreeSet::new(),
            hit_state: None,
            blocks: BlockManager::default(),
            meta: BTreeMap::new(),
            snap_cache: BTreeMap::new(),
            prompt_ends: BTreeMap::new(),
            waiting: VecDeque::new(),
            running: Vec::new(),
            #[cfg(test)]
            draft_chain_hashed: 0,
            in_flight: VecDeque::new(),
            tick: 0,
            now: 0,
            next_plan_id: 1,
            plan_version: RT_ABI_VERSION,
            last_completed: None,
            stats: SchedStats::default(),
            orig_prompt_len: BTreeMap::new(),
            generated_offset: BTreeMap::new(),
            times_preempted: BTreeMap::new(),
            kept: None,
            evicted_order: BTreeMap::new(),
            evicted_hashes: BTreeMap::new(),
            evicted_next: 0,
            calibration: ReuseCalibration::new(),
            blocks_info: BTreeMap::new(),
            typed,
            edges: BTreeMap::new(),
            requeued: BTreeSet::new(),
            overtaken: BTreeMap::new(),
            waiting_chains: BTreeMap::new(),
            width: max_running,
            width_costs: vec![(0, 0); max_running as usize],
            step_costs: BTreeMap::new(),
            width_new: Vec::new(),
            fault: None,
            fault_cause: None,
            cause: None,
            input_chain: Chain::new(),
            decision_chain: Chain::new(),
            pending: Vec::new(),
            io: Vec::new(),
            finished: Vec::new(),
            spill_pending: BTreeMap::new(),
            spilled: BTreeSet::new(),
            page_spill_pending: BTreeMap::new(),
            spilled_pages: BTreeMap::new(),
            spilled_children: BTreeMap::new(),
            cached_children: BTreeMap::new(),
            disk: disk::DiskBudget::default(),
        };
        core.hold_back_at_open();
        let (np, ns) = (pages.len() as u32, snapshots.len() as u32);
        let applied = core.record_and_run(event, |core, _| {
            core.pending.push(Decision::Opened {
                pages: np,
                snapshots: ns,
            });
            Output::Opened
        });
        Ok((core, applied))
    }

    // ------------------------------------------------------------- reading

    pub fn config(&self) -> &SchedulerConfig {
        &self.cfg
    }

    /// The digest of the policy this core runs under.
    pub fn policy_digest(&self) -> Digest32 {
        self.policy_digest
    }

    pub fn stats(&self) -> SchedStats {
        self.stats
    }

    /// The head of the input chain: the digest of the last input receipt.
    pub fn input_head(&self) -> Digest32 {
        self.input_chain.head()
    }

    /// The head of the decision chain.
    pub fn decision_head(&self) -> Digest32 {
        self.decision_chain.head()
    }

    /// The first internal fault, if the core stopped on one.
    pub fn fault(&self) -> Option<Refusal> {
        self.fault
    }

    /// The text of the error behind the latched fault, when the typed index
    /// gave one (its lookup refused a path); the refusal itself carries only
    /// the site and its numbers.
    pub fn fault_cause(&self) -> Option<&str> {
        self.fault_cause.as_deref()
    }

    /// Why this core can never plan a step ahead, or `None` (see
    /// [`never_ahead`]).
    pub fn never_ahead(&self) -> Option<NoAhead> {
        never_ahead(&self.cfg, self.policy.draft_rules().is_some())
    }

    /// The caller's last tick.
    pub fn now(&self) -> u64 {
        self.now
    }

    /// Ids of submitted requests not yet admitted, in queue order.
    pub fn waiting_ids(&self) -> Vec<u64> {
        self.waiting.iter().map(|r| r.id).collect()
    }

    /// Ids of running sequences, in admission order.
    pub fn running_ids(&self) -> Vec<u64> {
        self.running.iter().map(|s| s.req.id).collect()
    }

    /// What the measured steps so far cost, by kind and rows: a function of the
    /// input log, like every number the core holds.
    pub fn row_costs(&self) -> Vec<RowCost> {
        self.step_costs
            .iter()
            .map(|(&(kind, rows), &(count, sum))| RowCost {
                kind,
                rows,
                count,
                mean_ns_per_row: u64::try_from(sum / u128::from(count)).unwrap_or(u64::MAX),
            })
            .collect()
    }

    /// Nothing waiting, running or in flight.
    pub fn is_idle(&self) -> bool {
        self.waiting.is_empty() && self.running.is_empty() && self.in_flight.is_empty()
    }

    pub fn has_in_flight(&self) -> bool {
        !self.in_flight.is_empty()
    }

    /// The policy, back from a core that is done with. A policy answers from
    /// its arguments alone, so it can serve another core.
    pub(crate) fn into_policy(self) -> Box<dyn Policy> {
        self.policy
    }

    /// Writes the plans that follow in ABI version `v` ([`crate::replay`]).
    pub(crate) fn write_plans_in(&mut self, v: u32) {
        self.plan_version = v;
    }

    /// Steps in flight, 0 to [`MAX_IN_FLIGHT`].
    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    /// Packet AHEAD-HOLD. Whether the newest step in flight gives a sequence
    /// its last allowed token: the step after it then names other sequences.
    /// A sequence that ends otherwise is not known here.
    pub fn ends_by_length(&self) -> bool {
        self.in_flight.back().is_some_and(|step| {
            self.running.iter().any(|s| {
                s.next_is_last()
                    && (step.entries.iter())
                        .any(|e| e.seq_id == s.req.id && e.query_len == s.pending())
            })
        })
    }

    /// Whether `id` is running and marked to finish when the last step naming
    /// it completes (cancelled, past its deadline, or ended in a step while
    /// already in the step planned ahead): the tokens a step gives it from now
    /// on are dropped.
    pub fn is_doomed(&self, id: u64) -> bool {
        self.running
            .iter()
            .any(|s| s.req.id == id && s.doomed.is_some())
    }

    /// Free pages plus pages held only by the prefix cache (refcount 0).
    pub fn reclaimable_pages(&self) -> usize {
        self.free_pages.len() + self.blocks.evictable_count()
    }

    pub fn free_page_count(&self) -> usize {
        self.free_pages.len()
    }

    pub fn free_snapshot_count(&self) -> usize {
        self.free_snaps.len()
    }

    pub fn cached_snapshot_count(&self) -> usize {
        self.snap_cache.len() + self.prompt_ends.len()
    }

    /// How many pages the pool holds.
    pub fn pool_pages(&self) -> usize {
        self.all_pages
    }

    /// How many pages running sequences hold privately (not in the cache).
    pub fn held_page_count(&self) -> usize {
        self.running
            .iter()
            .flat_map(|s| s.pages.iter())
            .filter(|p| self.blocks.hash_of(**p).is_none())
            .count()
    }

    /// Every cached block, parents before children.
    pub fn cached_blocks(&self) -> Vec<CachedBlock> {
        let mut v: Vec<(u32, BlockHash)> = self
            .blocks
            .cached()
            .map(|(h, p)| (self.meta.get(&pkey(p)).map_or(0, |m| m.prefix_depth), h))
            .collect();
        v.sort();
        v.into_iter()
            .filter_map(|(_, h)| {
                let info = self.blocks_info.get(&h)?;
                let page = self.blocks.page_of(&h)?;
                Some(CachedBlock {
                    hash: h,
                    parent: info.parent,
                    tokens: info.tokens.clone(),
                    salt: info.salt.clone(),
                    page,
                })
            })
            .collect()
    }

    /// Resource conservation (source gate 4, `check_conservation`, 1581-1615):
    /// every page is free, cached, or held by a running sequence exactly
    /// once; every snapshot likewise.
    pub fn check_conservation(&self) -> Result<(), Refusal> {
        let mut seen: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for k in self.free_pages.iter().chain(&self.held_pages) {
            *seen.entry(*k).or_default() += 1;
        }
        for (_, p) in self.blocks.cached() {
            *seen.entry(pkey(p)).or_default() += 1;
        }
        for s in &self.running {
            for p in &s.pages {
                if self.blocks.hash_of(*p).is_none() {
                    *seen.entry(pkey(*p)).or_default() += 1;
                }
            }
        }
        if seen.len() != self.all_pages || seen.values().any(|&n| n != 1) {
            return Err(inv(
                InvariantSite::PagesConservation,
                seen.len() as u64,
                self.all_pages as u64,
            ));
        }
        let mut snaps: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for k in self.free_snaps.iter().chain(&self.held_snaps) {
            *snaps.entry(*k).or_default() += 1;
        }
        for c in self.snap_cache.values() {
            *snaps.entry(skey(c.snap)).or_default() += 1;
        }
        for c in self.prompt_ends.values() {
            *snaps.entry(skey(c.snap)).or_default() += 1;
        }
        for s in &self.running {
            for o in &s.own_snaps {
                *snaps.entry(skey(*o)).or_default() += 1;
            }
        }
        if snaps.len() != self.all_snaps || snaps.values().any(|&n| n != 1) {
            return Err(inv(
                InvariantSite::SnapshotsConservation,
                snaps.len() as u64,
                self.all_snaps as u64,
            ));
        }
        // Packet MEM-8: what is in use fits the budget of bytes.
        if let Some((b, _)) = self.bytes_left() {
            let pages = (self.all_pages - self.held_pages.len()) as u64;
            let states = (self.all_snaps - self.held_snaps.len()) as u64;
            let used = pages * b.page_bytes + states * b.state_bytes;
            if used > b.bytes {
                return Err(inv(InvariantSite::PagesConservation, used, b.bytes));
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------- applying

    /// Applies one input: seals it, decides, seals the decisions, returns all.
    ///
    /// The input is sealed before any decision is taken. A refusal changes no
    /// scheduling state; a fault (a broken invariant or a policy answer
    /// outside its options) latches the core, and every later input is refused
    /// with
    /// [`RefusalKind::Faulted`].
    pub fn apply(&mut self, event: InputEvent) -> Applied {
        self.record_and_run(event, |core, event| core.dispatch(event))
    }

    fn record_and_run(
        &mut self,
        event: InputEvent,
        run: impl FnOnce(&mut SchedulerCore, InputEvent) -> Output,
    ) -> Applied {
        self.pending.clear();
        self.io.clear();
        self.finished.clear();
        self.cause = None;
        let input = self.input_chain.mint(InputBody {
            seq: 0,
            prev: Digest32::ZERO,
            policy: self.policy_digest,
            event: event.clone(),
        });
        let input_seq = input.body().seq;
        let output = run(self, event);
        if let Output::Refused(r) = &output {
            if r.is_fault() {
                if self.fault.is_none() {
                    self.fault = Some(*r);
                    self.fault_cause = self.cause.take();
                }
                self.pending.push(Decision::Faulted { refusal: *r });
            } else {
                self.pending.push(Decision::Refused { refusal: *r });
            }
        }
        let policy = self.policy_digest;
        let pending = std::mem::take(&mut self.pending);
        let decisions = pending
            .into_iter()
            .map(|decision| {
                self.decision_chain.mint(DecisionBody {
                    seq: 0,
                    prev: Digest32::ZERO,
                    policy,
                    input: input_seq,
                    decision,
                })
            })
            .collect();
        Applied {
            input,
            decisions,
            io: std::mem::take(&mut self.io),
            output,
        }
    }

    fn dispatch(&mut self, event: InputEvent) -> Output {
        if let Some(f) = self.fault {
            return Output::Refused(Refusal::new(
                RefusalKind::Faulted,
                0,
                [u64::from(f.kind.code()), f.detail[0], f.detail[1]],
            ));
        }
        let result = match event {
            InputEvent::Open { .. } => Err(Refusal::of(RefusalKind::AlreadyOpen)),
            InputEvent::Submit(req) => self.handle_submit(req, None),
            InputEvent::SubmitTyped { request, spans } => self.handle_submit(request, Some(spans)),
            InputEvent::Cancel { request } => self.handle_cancel(request),
            InputEvent::Tick { now } => self.handle_tick(now),
            InputEvent::RequestStep => self.handle_request_step(),
            InputEvent::RequestStepAhead => self.handle_request_step_ahead(),
            InputEvent::StepResult(result) => self.handle_step_result(result),
            InputEvent::StepFailed { plan_id, status } => self.handle_step_failed(plan_id, status),
            InputEvent::Spilled { hash } => self.handle_spilled(hash),
            InputEvent::PageSpilled { hash } => self.handle_page_spilled(hash),
            InputEvent::DiskBudget {
                bytes,
                page_bytes,
                snapshot_bytes,
            } => self.handle_disk_budget(bytes, page_bytes, snapshot_bytes),
        };
        if result.is_ok() {
            self.fit_disk();
        }
        match result {
            Ok(output) => output,
            Err(refusal) => Output::Refused(refusal),
        }
    }
}

#[cfg(test)]
mod admission_tests;
#[cfg(test)]
mod ahead_tests;
#[cfg(test)]
mod defect_tests;
#[cfg(test)]
mod disk_tests;
#[cfg(test)]
mod draft_tests;
#[cfg(test)]
mod forced_tests;
#[cfg(test)]
mod fuzz_tests;
#[cfg(test)]
mod limit_tests;
#[cfg(test)]
mod log_tests;
#[cfg(test)]
mod reuse_tests;
#[cfg(test)]
mod source_tests;
#[cfg(test)]
mod spill_tests;
#[cfg(test)]
mod support;
#[cfg(test)]
mod typed_tests;
#[cfg(test)]
mod value_tests;
#[cfg(test)]
mod writer_tests;
