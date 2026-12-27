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
//! (`spill_snapshots`), where it remembers every block on disk. [`Session`] is
//! the caller that keeps everything in memory, for small drivers and tests.
//!
//! # Provenance, per function
//!
//! Source paths are in `sandbox/scheduler/src/rt/scheduler.rs` at commit
//! e2ef7dc524 (line numbers of that file). "Carried" means the rule and its
//! arithmetic are the source's and the source tests that pin it are ported.
//!
//! | Here | Source | State |
//! |---|---|---|
//! | `lookup` | `lookup`, 760-782 | carried |
//! | `admit` | `admit`, 1105-1177 | carried; the admit-or-hold step is [`Policy::admission`]; every admit and hold is recorded (F10); packet SC-2: under a policy with an admission order ([`Policy::admission_order`]) the order's requests are asked in turn and an admission at queue index above 0 is recorded (`AdmittedAhead`); packet SC-2b: a request the order names that cannot be admitted (no slot, or held) is offered to [`Policy::admission_preempt`], which may preempt one running sequence for it; packet SC-7: that sequence's slot is the request's whatever the width (no cascade under a width below what runs) |
//! | `evict_pages` | `evict_pages`, 807-896 | carried; leaf-first filter and refcount rule kept; victims come from [`Policy::evict`]; each round is one typed record with a per-victim outcome (F12); the Host placement is recorded as not honoured |
//! | `evict_snapshots` | `evict_snapshots`, 956-969 | carried |
//! | `preempt` | `preempt`, 1181-1211 | carried; adds a per-request thrash count (F14) |
//! | `build_step` | `next_step`, 1228-1380 | carried with flat weights; the take decision is [`Policy::take`], the victim is [`Policy::preempt`]; running out of pages ends only that request (F2); packet SC-2b: within each phase the sequences are taken in [`Policy::take_order`] (admission order by default); packet SC-4: at most min(`max_seqs_per_step`, width) rows, the width asked of [`Policy::width`] at each step request (admission also stops at it); packet SC-7: under a width below what runs, the rows go to the first sequences of the take order, decode before prefill among them |
//! | `register_full_blocks` | `register_full_blocks`, 1384-1442 | carried without the typed trie and the session hazard |
//! | `finish` | `finish`, 1445-1474 | carried |
//! | `complete_step` | `complete_step`, 1484-1577 | rebuilt: validate everything, then apply (F4, F7) |
//! | `check_conservation` | `check_conservation`, 1581-1615 | carried; also run after every cancel, every failure and every deadline (audit section i) |
//! | `adopt_block` | `adopt_block_typed`, 604-664 | carried without the trie node; refusals are typed (F18) |
//! | `submit` | `submit_typed`, 709-757 | carried; adds the pool bound (F2), the queue bound and the deadline (F6) |
//! | `cancel`, `tick`, `fail_step` | `cancel_waiting`, 1027-1039 (waiting only) | rebuilt: waiting and running, typed finish reasons (F5); new |
//!
//! # What was left out, and why
//!
//! - The B4 flags (calibrated budget override, budget-sized recurrent chunks,
//!   superpage handout and its governor, SRPT prefill order, prefix-hit
//!   waiting order, the weighted step budget) and the M6 session hazard and
//!   spill: off by default in the source, no caller in its driver or
//!   examples, evidence only from a simulation with owner-supplied constants
//!   (audit F11, F24). They are not here, not even switched off. Stage OFF's
//!   spill of evicted pages and checkpoints
//!   ([`SchedulerConfig::spill_snapshots`]) is this repository's own.
//! - The source's typed context trie (audit F8): see the crate
//!   documentation.
//! - The driver task (`driver`, 1620-1905), which is rebuilt in `om-drive`,
//!   and `set_leaf_first(false)`, kept in the source only to measure a
//!   rejected design.
//!
//! Depth-2 planning (packet ASYNC-1, ONE_MIND.md §3.4.1.1, owner's word of
//! 2026-12-18 lifting the PR-SCHED-1 build ban): at most two steps are in
//! flight. `RequestStep` with any step in flight is answered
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
    MAX_SEQS_PER_PLAN, MAX_TOKENS_PER_PLAN, RT_OK,
};
use crate::determinism::derive_seed;
use crate::log::{
    sha256, Chain, DecisionBody, DecisionLog, DecisionReceipt, InputBody, InputLog, InputReceipt,
};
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
    CachedBlock, Completion, DiskFile, FinishReason, IoAction, PrefixIndex, Request,
    RequestSampling, SchedStats, SchedulerConfig, MAX_POOL_ENTRIES, MAX_PROMPT_TOKENS,
    MAX_SALT_BYTES, MAX_STOP_TOKENS,
};
use om_dag::{next_turn_cut, turn_edges};
use om_ir::digest::Digest32;
use om_ir::text::Span;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

mod disk;
mod typed;

/// Packet ASYNC-1. Steps in flight at most: the step running and the step
/// planned ahead of its result.
pub const MAX_IN_FLIGHT: usize = 2;

/// Packet F3-CAPTURE. Why a configuration can never plan a step ahead,
/// whatever its requests: the conditions of `build_ahead` that hold for a
/// whole run. A driver asked for two steps in flight under one of them runs
/// one, and says which.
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

/// Packet F3-CAPTURE. The first run-long reason `cfg` can never plan a step
/// ahead, `None` when some step may be. `drafts` is whether the policy
/// drafts ([`Policy::draft_rules`] is `Some`). `build_ahead` asks this, so
/// the two cannot disagree.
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
pub const POINT_EVICT: u64 = 2;
/// See [`POINT_EVICT`].
pub const POINT_TAKE: u64 = 3;
/// See [`POINT_EVICT`].
pub const POINT_PREEMPT: u64 = 4;
/// See [`POINT_EVICT`]. Packet SC-1.
pub const POINT_SHRINK: u64 = 5;
/// See [`POINT_EVICT`]. Packet SC-2: the admission order.
pub const POINT_ORDER: u64 = 6;
/// See [`POINT_EVICT`]. Packet SC-2b: the take order.
pub const POINT_TAKE_ORDER: u64 = 7;
/// See [`POINT_EVICT`]. Packet SC-2b: admission preemption.
pub const POINT_ADMIT_PREEMPT: u64 = 8;
/// Packet SC-4. The most step measurements kept between two asks of the
/// width; older ones are dropped first.
const MAX_WIDTH_OBSERVED: usize = 8;
/// See [`POINT_EVICT`]. Packet SC-4: the width.
pub const POINT_WIDTH: u64 = 9;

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

/// The input a [`Session`] method applied, as the number a refusal carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InputCode {
    Submit = 1,
    Cancel = 2,
    Tick = 3,
    RequestStep = 4,
    StepResult = 5,
    StepFailed = 6,
    Adopt = 7,
    RequestStepAhead = 8,
    Spilled = 9,
    PageSpilled = 10,
    DiskBudget = 11,
}

impl Output {
    /// The output's variant as a number: the second number of an
    /// [`InvariantSite::UnexpectedOutput`] refusal.
    pub(crate) const fn code(&self) -> u64 {
        match self {
            Output::Opened => 1,
            Output::Queued => 2,
            Output::Refused(_) => 3,
            Output::Cancelled { .. } => 4,
            Output::Ticked { .. } => 5,
            Output::Plan { .. } => 6,
            Output::NoPlan { .. } => 7,
            Output::Stepped { .. } => 8,
            Output::StepFailed { .. } => 9,
            Output::Adopted { .. } => 10,
            Output::Spilled => 11,
            Output::PageSpilled => 12,
            Output::DiskBudget => 13,
        }
    }
}

/// The refusal for an output that `input` never gets. A session method that
/// met one would otherwise have to call it success or invent an answer.
pub(crate) fn unexpected(input: InputCode, got: &Output) -> Refusal {
    inv(InvariantSite::UnexpectedOutput, input as u64, got.code())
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
}

/// What the core remembers about each cached block (for leaf-first eviction
/// and for restart).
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
    /// Packet SC-4. The width in force when the plan was built.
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
    /// A restored block was cached.
    Adopted {
        hash: BlockHash,
        page: PageRef,
        snapshot: Option<SnapRef>,
    },
    /// Stage OFF. A spilled checkpoint was noted as on disk.
    Spilled,
    /// Stage OFF, page runs. A spilled page was noted as on disk.
    PageSpilled,
    /// Packet MEM-2. The disk budget is in force.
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

/// Packet SC-1b. One remembered eviction: the block, its calibration cell
/// and the probability predicted for it when it was evicted.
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
    all_pages: usize,
    all_snaps: usize,
    blocks: BlockManager,
    /// Mirror of successful registrations (we are the only `BlockManager` caller).
    cached_pages: BTreeMap<(u32, u32), BlockHash>,
    hash_page: BTreeMap<BlockHash, PageRef>,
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
    draft_chain_hashed: u64,
    /// Steps in flight in plan order, at most [`MAX_IN_FLIGHT`]; results come
    /// back in this order.
    in_flight: VecDeque<InFlight>,
    /// Logical access counter (not the caller's clock).
    tick: u64,
    /// The caller's last `Tick`.
    now: u64,
    next_plan_id: u64,
    last_completed: Option<u64>,
    stats: SchedStats,
    /// Original prompt length per live request (preserved across preemption).
    orig_prompt_len: BTreeMap<u64, usize>,
    /// Tokens generated before preemptions (seeded sampling continues from
    /// here).
    generated_offset: BTreeMap<u64, u32>,
    /// Preemptions per live request (the thrash count).
    times_preempted: BTreeMap<u64, u32>,
    blocks_info: BTreeMap<BlockHash, BlockInfo>,
    /// Packet SC-1. The hashes of the last `page_count` evicted blocks, by
    /// eviction order, and the same keyed by hash: the ground truth of
    /// `SchedStats::evicted_reasked_blocks`. Bounded by the pool, so it does
    /// not grow with the requests served.
    evicted_order: BTreeMap<u64, Evicted>,
    evicted_hashes: BTreeMap<BlockHash, u64>,
    evicted_next: u64,
    /// Packet SC-1b. Calibration counts of the evictions settled so far,
    /// handed to the policy in every eviction view.
    calibration: ReuseCalibration,
    /// The typed-DAG prefix index, under `PrefixIndex::Dag` only (DAG-2).
    typed: Option<typed::TypedIndex>,
    /// Where the pieces of each live request's prompt also end, with
    /// `piece_tokens` and no typed index, which holds them itself.
    edges: BTreeMap<u64, Vec<u32>>,
    /// Requests put back by preemption, at the front of `waiting`.
    requeued: BTreeSet<u64>,
    /// Packet SC-2. Per waiting request, how many requests behind it were
    /// admitted while it waited. Kept only under a policy with an admission
    /// order; bounded by the queue.
    overtaken: BTreeMap<u64, u32>,
    /// Packet SC-4. The width in force: `max_running` until a policy
    /// answers one.
    width: u32,
    /// Packet SC-4. Per row count (index `rows - 1`), the steps measured
    /// and the sum of their nanoseconds per row: bounded by `max_running`.
    width_costs: Vec<(u64, u128)>,
    /// Packet SC-4. The steps measured since the width was last asked, at
    /// most `MAX_WIDTH_OBSERVED`.
    width_new: Vec<WidthObservation>,
    /// Packet INT-7. Per kind and row count, the steps measured and the sum
    /// of their nanoseconds per row: bounded by the kinds times the rows a
    /// plan can hold.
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
    /// Packet MEM-2. For a block, in the cache or not, how many of its
    /// children are cached: they need its page to be found.
    cached_children: BTreeMap<BlockHash, u32>,
    /// Packet MEM-2. The budget of the files on disk, when the driver gave
    /// one.
    disk: disk::DiskBudget,
}

/// The prefill chunk length the batching rule uses: a page for a recurrent
/// model, `prefill_chunk` otherwise, or the length of a piece. The typed index plans with the same.
fn eff_chunk(cfg: &SchedulerConfig) -> u32 {
    if let Some(piece) = cfg.piece_tokens {
        piece
    } else if cfg.has_recurrent {
        cfg.page_tokens
    } else {
        cfg.prefill_chunk
    }
}

fn validate_open(
    cfg: &SchedulerConfig,
    pages: &[PageRef],
    snapshots: &[SnapRef],
) -> Result<(), Refusal> {
    if cfg.prefix_index.typed() && (!cfg.prefix_cache || cfg.persist) {
        return Err(Refusal::new(
            RefusalKind::ConfigPrefixIndex,
            0,
            [u64::from(cfg.prefix_cache), u64::from(cfg.persist), 0],
        ));
    }
    // A planned chunk is never trimmed, and decodes are planned first, so a
    // budget below chunk + (max_running - 1) can hold a prompt back while
    // other requests decode (outside review of DAG-2a, N1). Refused here.
    if (cfg.prefix_index.typed() || cfg.piece_tokens.is_some())
        && u64::from(cfg.token_budget)
            < u64::from(eff_chunk(cfg)) + u64::from(cfg.max_running.saturating_sub(1))
    {
        return Err(Refusal::new(
            RefusalKind::ConfigDagBudget,
            0,
            [
                u64::from(cfg.token_budget),
                u64::from(eff_chunk(cfg)),
                u64::from(cfg.max_running),
            ],
        ));
    }
    if cfg.page_tokens == 0 || !cfg.page_tokens.is_power_of_two() {
        return Err(Refusal::new(
            RefusalKind::ConfigPageTokens,
            0,
            [u64::from(cfg.page_tokens), 0, 0],
        ));
    }
    if let Some(piece) = cfg.piece_tokens {
        let every = cfg.prefix_index == PrefixIndex::Dag && cfg.checkpoint_stride == Some(1);
        if !cfg.has_recurrent
            || piece == 0
            || !piece.is_multiple_of(cfg.page_tokens)
            || (cfg.prefix_cache && !every)
        {
            return Err(Refusal::new(
                RefusalKind::ConfigPieces,
                0,
                [
                    u64::from(piece),
                    u64::from(cfg.page_tokens),
                    cfg.checkpoint_stride.map_or(0, u64::from),
                ],
            ));
        }
    }
    let cap = MAX_SEQS_PER_PLAN as u64;
    if cfg.max_running == 0
        || cfg.max_seqs_per_step == 0
        || cfg.max_seqs_per_step as usize > MAX_SEQS_PER_PLAN
        || cfg.max_running > cfg.max_seqs_per_step
    {
        return Err(Refusal::new(
            RefusalKind::ConfigLimits,
            0,
            [
                u64::from(cfg.max_running),
                u64::from(cfg.max_seqs_per_step),
                cap,
            ],
        ));
    }
    if cfg.token_budget == 0
        || cfg.prefill_chunk == 0
        || cfg.vocab_size == 0
        || u64::from(cfg.token_budget) > MAX_TOKENS_PER_PLAN
        || u64::from(cfg.prefill_chunk) > MAX_TOKENS_PER_PLAN
    {
        return Err(Refusal::new(
            RefusalKind::ConfigBudget,
            0,
            [
                u64::from(cfg.token_budget),
                u64::from(cfg.prefill_chunk),
                u64::from(cfg.vocab_size),
            ],
        ));
    }
    if cfg.max_waiting == 0 {
        return Err(Refusal::new(RefusalKind::ConfigQueue, 0, [0, 0, 0]));
    }
    let free_pages: BTreeSet<_> = pages.iter().map(|&p| pkey(p)).collect();
    let free_snaps: BTreeSet<_> = snapshots.iter().map(|&s| skey(s)).collect();
    let bad_pool = free_pages.len() != pages.len()
        || free_snaps.len() != snapshots.len()
        || pages.len() > MAX_POOL_ENTRIES
        || snapshots.len() > MAX_POOL_ENTRIES
        || pages
            .iter()
            .any(|p| p.generation == 0 || p.index >= cfg.page_count)
        || snapshots
            .iter()
            .any(|s| s.generation == 0 || s.index >= cfg.snapshot_count);
    if bad_pool {
        return Err(Refusal::new(
            RefusalKind::ConfigPool,
            0,
            [pages.len() as u64, snapshots.len() as u64, 0],
        ));
    }
    if cfg.spill_snapshots && (!cfg.has_recurrent || !cfg.prefix_cache || cfg.persist) {
        return Err(Refusal::new(
            RefusalKind::ConfigSpill,
            0,
            [
                u64::from(cfg.has_recurrent),
                u64::from(cfg.prefix_cache),
                u64::from(cfg.persist),
            ],
        ));
    }
    if cfg.has_recurrent && snapshots.len() < 2 {
        return Err(Refusal::new(
            RefusalKind::ConfigRecurrentSnapshots,
            0,
            [snapshots.len() as u64, 0, 0],
        ));
    }
    // Packet SV-2, ONE_MIND.md §8.4.9. No default: a recurrent plan that does
    // not supply a stride refuses by name. A model with no recurrent layer
    // does not require one.
    if cfg.has_recurrent {
        match cfg.checkpoint_stride {
            None => {
                return Err(Refusal::new(
                    RefusalKind::ConfigCheckpointStride,
                    0,
                    [0, 0, 0],
                ))
            }
            Some(0) => {
                return Err(Refusal::new(
                    RefusalKind::ConfigCheckpointStrideZero,
                    0,
                    [0, 0, 0],
                ))
            }
            Some(_) => {}
        }
    }
    Ok(())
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
        let page_tokens = cfg.page_tokens;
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
            blocks: BlockManager::new(page_tokens),
            cached_pages: BTreeMap::new(),
            hash_page: BTreeMap::new(),
            meta: BTreeMap::new(),
            snap_cache: BTreeMap::new(),
            prompt_ends: BTreeMap::new(),
            waiting: VecDeque::new(),
            running: Vec::new(),
            draft_chain_hashed: 0,
            in_flight: VecDeque::new(),
            tick: 0,
            now: 0,
            next_plan_id: 1,
            last_completed: None,
            stats: SchedStats::default(),
            orig_prompt_len: BTreeMap::new(),
            generated_offset: BTreeMap::new(),
            times_preempted: BTreeMap::new(),
            evicted_order: BTreeMap::new(),
            evicted_hashes: BTreeMap::new(),
            evicted_next: 0,
            calibration: ReuseCalibration::new(),
            blocks_info: BTreeMap::new(),
            typed,
            edges: BTreeMap::new(),
            requeued: BTreeSet::new(),
            overtaken: BTreeMap::new(),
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

    /// Packet F3-CAPTURE. Why this core can never plan a step ahead, or
    /// `None` (see [`never_ahead`]).
    pub fn never_ahead(&self) -> Option<NoAhead> {
        never_ahead(&self.cfg, self.policy.draft_rules().is_some())
    }

    /// The caller's last tick.
    pub fn now(&self) -> u64 {
        self.now
    }

    /// The last plan whose result was applied or whose step was failed.
    pub fn last_completed_plan(&self) -> Option<u64> {
        self.last_completed
    }

    /// Ids of submitted requests not yet admitted, in queue order.
    pub fn waiting_ids(&self) -> Vec<u64> {
        self.waiting.iter().map(|r| r.id).collect()
    }

    /// Pages hashed for the draft rule's chain while the prefix cache is
    /// off (LANE-LINEAR). At most one per full page a sequence computes
    /// between two of its admissions.
    pub fn draft_chain_pages_hashed(&self) -> u64 {
        self.draft_chain_hashed
    }

    /// Ids of running sequences, in admission order.
    pub fn running_ids(&self) -> Vec<u64> {
        self.running.iter().map(|s| s.req.id).collect()
    }

    /// Packet INT-7. What the measured steps so far cost, by kind and rows:
    /// a function of the input log, like every number the core holds.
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

    /// Packet ASYNC-1. Steps in flight, 0 to [`MAX_IN_FLIGHT`].
    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    /// Packet ASYNC-1. Whether `id` is running and marked to finish when the
    /// last step naming it completes (cancelled, past its deadline, or ended
    /// in a step while already in the step planned ahead): the tokens a step
    /// gives it from now on are dropped.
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
            .filter(|p| !self.cached_pages.contains_key(&pkey(**p)))
            .count()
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
                let info = self.blocks_info.get(&h)?;
                let page = *self.hash_page.get(&h)?;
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

    /// Cached blocks whose parent block is not cached: unreachable by lookup.
    pub fn orphaned_cached_pages(&self) -> usize {
        self.blocks_info
            .values()
            .filter(|b| b.parent.is_some_and(|p| !self.hash_page.contains_key(&p)))
            .count()
    }

    /// Resource conservation (source gate 4, `check_conservation`, 1581-1615):
    /// every page is free, cached, or held by a running sequence exactly
    /// once; every snapshot likewise.
    pub fn check_conservation(&self) -> Result<(), Refusal> {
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
            return Err(inv(
                InvariantSite::PagesConservation,
                seen.len() as u64,
                self.all_pages as u64,
            ));
        }
        let mut snaps: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for k in &self.free_snaps {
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
            InputEvent::Adopt {
                parent,
                tokens,
                salt,
                with_snapshot,
            } => self.handle_adopt(parent, &tokens, &salt, with_snapshot),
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

    // --------------------------------------------------------------- submit

    /// Source `submit_typed`, 709-757. Every check runs before the first
    /// change, so a refusal leaves the core as it was but for the rejected
    /// count.
    fn handle_submit(&mut self, req: Request, spans: Option<Vec<Span>>) -> Result<Output, Refusal> {
        match self
            .check_submit(&req)
            .and_then(|()| self.check_spans(&req, spans.as_deref()))
        {
            Ok(()) => {}
            Err(r) => {
                self.stats.rejected += 1;
                return Err(r);
            }
        }
        if let Some(t) = self.typed.as_mut() {
            let spans = spans.unwrap_or_else(|| typed::TypedIndex::raw_span(req.prompt.len()));
            t.add(req.id, spans, &req.prompt, &req.cache_salt)
                .map_err(|_| inv(InvariantSite::Dag, req.id, 1))?;
        } else if self.cfg.piece_tokens.is_some() {
            let whole = typed::TypedIndex::raw_span(req.prompt.len());
            let edges = turn_edges(spans.as_ref().unwrap_or(&whole), self.cfg.page_tokens);
            self.edges.insert(req.id, edges);
        }
        let position = self.waiting.len() as u32;
        let (prompt_len, max_new, id) = (req.prompt.len() as u32, req.max_new_tokens, req.id);
        self.orig_prompt_len.insert(id, req.prompt.len());
        self.generated_offset.insert(id, 0);
        self.waiting.push_back(req);
        self.pending.push(Decision::Queued {
            request: id,
            position,
            prompt_len,
            max_new,
        });
        Ok(Output::Queued)
    }

    /// The end of the planned piece that starts at `at`, for a request whose
    /// tokens are `total` long. `None`: no plan, the policy sizes the piece.
    fn planned_cut(&self, id: u64, at: u32, total: u32) -> Option<u32> {
        if let Some(t) = &self.typed {
            return t.next_cut(id, at, total);
        }
        let edges = self.edges.get(&id)?;
        Some(next_turn_cut(at, total, eff_chunk(&self.cfg), edges))
    }

    /// Packet DAG-2. A typed submit needs the typed index or pieces that end
    /// where spans end, and its spans must tile the prompt.
    fn check_spans(&self, req: &Request, spans: Option<&[Span]>) -> Result<(), Refusal> {
        let Some(spans) = spans else {
            return Ok(());
        };
        if self.typed.is_none() && self.cfg.piece_tokens.is_none() {
            return Err(Refusal::new(RefusalKind::TypedNeedsDag, req.id, [0; 3]));
        }
        if !typed::TypedIndex::tiles(spans, req.prompt.len()) {
            return Err(Refusal::new(
                RefusalKind::SpansNotTiled,
                req.id,
                [spans.len() as u64, req.prompt.len() as u64, 0],
            ));
        }
        Ok(())
    }

    fn check_submit(&self, req: &Request) -> Result<(), Refusal> {
        let id = req.id;
        let r = |kind: RefusalKind, detail: [u64; 3]| Refusal::new(kind, id, detail);
        if id == 0 {
            return Err(Refusal::of(RefusalKind::ZeroId));
        }
        if req.prompt.is_empty() {
            return Err(r(RefusalKind::EmptyPrompt, [0; 3]));
        }
        if req.max_new_tokens == 0 {
            return Err(r(RefusalKind::ZeroMaxNew, [0; 3]));
        }
        for (field, len, max) in [
            (1u64, req.prompt.len(), MAX_PROMPT_TOKENS),
            (2, req.stop_tokens.len(), MAX_STOP_TOKENS),
            (3, req.cache_salt.len(), MAX_SALT_BYTES),
        ] {
            if len > max {
                return Err(r(
                    RefusalKind::FieldTooLong,
                    [field, len as u64, max as u64],
                ));
            }
        }
        if let Some(&t) = req.prompt.iter().find(|&&t| t >= self.cfg.vocab_size) {
            return Err(r(
                RefusalKind::TokenOutOfVocab,
                [u64::from(t), u64::from(self.cfg.vocab_size), 0],
            ));
        }
        if req.prompt.len() as u64 + u64::from(req.max_new_tokens) > u64::from(u32::MAX) {
            return Err(r(
                RefusalKind::PositionsOverflow,
                [req.prompt.len() as u64, u64::from(req.max_new_tokens), 0],
            ));
        }
        if let RequestSampling::Seeded {
            temperature, top_p, ..
        } = req.sampling
        {
            if !(temperature.is_finite() && temperature > 0.0 && top_p > 0.0 && top_p <= 1.0) {
                return Err(r(RefusalKind::BadSampling, [0; 3]));
            }
        }
        // Packet SYS-1: a forced reply is the whole generation, so it ends on
        // its own length, never on a stop token met before its end.
        if let Some(forced) = req.sampling.forced() {
            let n = forced.len() as u64;
            if n != u64::from(req.max_new_tokens) {
                return Err(r(
                    RefusalKind::ForcedReply,
                    [n, u64::from(req.max_new_tokens), 0],
                ));
            }
            let last = forced.len().saturating_sub(1);
            for (i, &t) in forced.iter().enumerate() {
                if t >= self.cfg.vocab_size || (i < last && req.stop_tokens.contains(&t)) {
                    return Err(r(
                        RefusalKind::ForcedReply,
                        [n, u64::from(req.max_new_tokens), u64::from(t)],
                    ));
                }
            }
        }
        // Finding F2. The positions a request ever holds in the cache are its
        // prompt and every generated token but the last, which is never fed
        // back. Pages for that many positions must fit the pool, or the
        // request could take the whole pool and still need more.
        let positions = req.prompt.len() as u64 + u64::from(req.max_new_tokens) - 1;
        let need_pages = positions.div_ceil(u64::from(self.cfg.page_tokens));
        if need_pages > self.all_pages as u64 {
            return Err(r(
                RefusalKind::ExceedsPool,
                [
                    need_pages,
                    self.all_pages as u64,
                    u64::from(self.cfg.page_tokens),
                ],
            ));
        }
        if self.waiting.iter().any(|w| w.id == id) || self.running.iter().any(|s| s.req.id == id) {
            return Err(r(RefusalKind::DuplicateId, [0; 3]));
        }
        if self.waiting.len() >= self.cfg.max_waiting as usize {
            return Err(r(
                RefusalKind::QueueFull,
                [
                    self.waiting.len() as u64,
                    u64::from(self.cfg.max_waiting),
                    0,
                ],
            ));
        }
        if let Some(d) = req.deadline {
            if d <= self.now {
                return Err(r(RefusalKind::DeadlinePassed, [d, self.now, 0]));
            }
        }
        Ok(())
    }

    // --------------------------------------------------------------- cancel

    fn handle_cancel(&mut self, id: u64) -> Result<Output, Refusal> {
        let mut finished = Vec::new();
        if let Some(pos) = self.waiting.iter().position(|r| r.id == id) {
            self.pending.push(Decision::Cancelling {
                request: id,
                state: CancelState::Waiting,
                release: Release::Now,
            });
            finished.push(self.finish_waiting(pos, FinishReason::Cancelled)?);
        } else if let Some(idx) = self.running.iter().position(|s| s.req.id == id) {
            if self.running[idx].doomed.is_some() {
                return Err(Refusal::new(RefusalKind::AlreadyCancelling, id, [0; 3]));
            }
            if self.is_in_flight(id) {
                self.pending.push(Decision::Cancelling {
                    request: id,
                    state: CancelState::InFlight,
                    release: Release::AtStepBoundary,
                });
                self.running[idx].doomed = Some(FinishReason::Cancelled);
                self.stats.cancelled += 1;
            } else {
                self.pending.push(Decision::Cancelling {
                    request: id,
                    state: CancelState::Running,
                    release: Release::Now,
                });
                finished.push(self.finish(idx, FinishReason::Cancelled)?);
            }
        } else {
            return Err(Refusal::new(RefusalKind::UnknownRequest, id, [0; 3]));
        }
        self.check_conservation()?;
        Ok(Output::Cancelled { finished })
    }

    fn is_in_flight(&self, id: u64) -> bool {
        self.in_flight
            .iter()
            .any(|f| f.entries.iter().any(|e| e.seq_id == id))
    }

    // ----------------------------------------------------------------- tick

    fn handle_tick(&mut self, now: u64) -> Result<Output, Refusal> {
        if now < self.now {
            return Err(Refusal::new(
                RefusalKind::TickRegressed,
                0,
                [now, self.now, 0],
            ));
        }
        self.now = now;
        let due = |r: &Request| r.deadline.is_some_and(|d| d <= now);
        let waiting_due: Vec<u64> = self
            .waiting
            .iter()
            .filter(|r| due(r))
            .map(|r| r.id)
            .collect();
        let running_due: Vec<u64> = self
            .running
            .iter()
            .filter(|s| due(&s.req) && s.doomed.is_none())
            .map(|s| s.req.id)
            .collect();
        let expired = (waiting_due.len() + running_due.len()) as u32;
        let mut finished = Vec::new();
        for id in waiting_due {
            let pos = self
                .waiting
                .iter()
                .position(|r| r.id == id)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, id, 0))?;
            self.pending.push(Decision::Cancelling {
                request: id,
                state: CancelState::Waiting,
                release: Release::Now,
            });
            finished.push(self.finish_waiting(pos, FinishReason::Deadline)?);
        }
        for id in running_due {
            let idx = self
                .running
                .iter()
                .position(|s| s.req.id == id)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, id, 0))?;
            if self.is_in_flight(id) {
                self.pending.push(Decision::Cancelling {
                    request: id,
                    state: CancelState::InFlight,
                    release: Release::AtStepBoundary,
                });
                self.running[idx].doomed = Some(FinishReason::Deadline);
                self.stats.cancelled += 1;
            } else {
                self.pending.push(Decision::Cancelling {
                    request: id,
                    state: CancelState::Running,
                    release: Release::Now,
                });
                finished.push(self.finish(idx, FinishReason::Deadline)?);
            }
        }
        self.pending.push(Decision::Ticked { now, expired });
        if expired > 0 {
            self.check_conservation()?;
        }
        Ok(Output::Ticked { finished })
    }

    // ------------------------------------------------------------ lookup

    /// Longest usable cached prefix for `req`: block hashes, pages, snapshot.
    /// Source `lookup`, 760-782.
    /// `from_disk`: whether a checkpoint on disk may end the hit (stage OFF;
    /// restoring one takes a slot more, see `try_admit`).
    fn lookup(&self, req: &Request, from_disk: bool) -> Result<Hit, Fault> {
        if !self.cfg.prefix_cache {
            return Ok((Vec::new(), Vec::new(), HitSnap::None));
        }
        if let Some(t) = &self.typed {
            // Packet DAG-2: by span path, at a planned cut, never past the
            // prompt less one id.
            let recurrent = self.cfg.has_recurrent;
            let hit = t
                .lookup(
                    req.id,
                    &req.prompt,
                    &req.cache_salt,
                    |h, p| self.hash_page.get(h) == Some(p) || self.on_disk_only(h),
                    |h| !recurrent || self.has_checkpoint(h, from_disk),
                )
                .map_err(|e| Fault {
                    refusal: inv(InvariantSite::Dag, req.id, 2),
                    cause: Some(e.to_string()),
                })?;
            // The DAG names blocks by span identity; the pages are keyed by
            // the token chain. Every reused block must be the chain of this
            // prompt, or the index has listed a block it does not own.
            let pt = self.cfg.page_tokens as usize;
            let mut parent: Option<&BlockHash> = None;
            for (i, h) in hit.hashes.iter().enumerate() {
                let ids = &req.prompt[i * pt..(i + 1) * pt];
                let salt = t.block_salt(req.id, i as u32, &req.cache_salt);
                if BlockManager::chain_hash(parent, ids, &salt) != *h {
                    return Err(inv(InvariantSite::Dag, req.id, 6).into());
                }
                parent = Some(h);
            }
            let pages = hit
                .hashes
                .iter()
                .map(|h| match self.hash_page.get(h) {
                    Some(p) => Ok(Some(*p)),
                    None if self.on_disk_only(h) => Ok(None),
                    None => Err(inv(InvariantSite::Dag, req.id, 3)),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let snap = if recurrent {
                hit.hashes
                    .last()
                    .map_or(HitSnap::None, |h| self.checkpoint(h, from_disk))
            } else {
                HitSnap::None
            };
            return Ok((hit.hashes, pages, snap));
        }
        let pt = self.cfg.page_tokens as usize;
        // At least one prompt token must remain to compute (the step samples).
        let max_blocks = req.prompt.len().saturating_sub(1) / pt;
        let mut hits: Vec<(BlockHash, Option<PageRef>)> = self
            .blocks
            .lookup_prefix(&req.prompt[..max_blocks * pt], &req.cache_salt)
            .into_iter()
            .map(|(h, p)| (h, Some(p)))
            .collect();
        if self.cfg.spill_snapshots {
            // Stage OFF, page runs: the chain goes on through blocks whose
            // pages are on disk only.
            while hits.len() < max_blocks {
                let b = hits.len();
                let parent = hits.last().map(|(h, _)| *h);
                let ids = &req.prompt[b * pt..(b + 1) * pt];
                let h = BlockManager::chain_hash(parent.as_ref(), ids, &req.cache_salt);
                if !self.on_disk_only(&h) {
                    break;
                }
                hits.push((h, None));
            }
        }
        let mut snap = HitSnap::None;
        if self.cfg.has_recurrent {
            // Packet SV-2, ONE_MIND.md §8.4.9. The recurrent group's hit is
            // its deepest stored checkpoint. The page group's hit is the
            // matched prefix. Across groups the hit is the minimum, and a
            // group with no checkpoint contributes 0.
            let mut deepest: Option<u32> = None;
            for (i, (h, _)) in hits.iter().enumerate() {
                if self.has_checkpoint(h, from_disk) {
                    deepest = Some((i as u32) + 1);
                }
            }
            let hit_pages = crate::pages::prefix_hit_pages(&[Some(hits.len() as u32), deepest]);
            hits.truncate(hit_pages as usize);
            snap = hits
                .last()
                .map_or(HitSnap::None, |(h, _)| self.checkpoint(h, from_disk));
        }
        let hashes = hits.iter().map(|(h, _)| *h).collect();
        let pages = hits.iter().map(|(_, p)| *p).collect();
        Ok((hashes, pages, snap))
    }

    /// Stage OFF, page runs. Whether block `h`'s page is on disk and not in
    /// the cache: a hit on it writes it back into a fresh page.
    fn on_disk_only(&self, h: &BlockHash) -> bool {
        self.spilled_pages.contains_key(h) && !self.hash_page.contains_key(h)
    }

    /// Stage OFF, page runs. Block `h`, on disk only, comes back into a
    /// fresh page for `request`'s admission: cached as `register_full_blocks`
    /// caches a computed block (acquired, as a hit page is), relisted in the
    /// typed index, and its bytes asked for ([`IoAction::RestorePage`]).
    fn restore_page(&mut self, request: u64, h: BlockHash) -> Result<PageRef, Refusal> {
        let b = self
            .spilled_pages
            .get(&h)
            .cloned()
            .ok_or_else(|| inv(InvariantSite::BlockBookkeeping, request, 8))?;
        if b.parent.is_some_and(|p| !self.hash_page.contains_key(&p)) {
            // The chain is restored parent first; a parent not cached here
            // is a lookup that skipped a block.
            return Err(inv(InvariantSite::BlockBookkeeping, request, 9));
        }
        let page = self.pop_page()?;
        let k = pkey(page);
        self.note_cached(h, b.parent, b.tokens, b.salt);
        self.blocks.register_full_block(h, page);
        self.blocks.acquire(page);
        self.cached_pages.insert(k, h);
        self.hash_page.insert(h, page);
        self.forget_evicted(&h, false);
        self.meta.insert(
            k,
            PageMeta {
                page,
                hash: h,
                last_access: self.tick,
                hits: 1,
                prefix_depth: b.prefix_depth,
            },
        );
        if let Some(t) = self.typed.as_mut() {
            t.relist(&h, page);
        }
        self.stats.restored_pages += 1;
        self.io.push(IoAction::RestorePage { hash: h, page });
        self.pending.push(Decision::PageRestored {
            request,
            hash: h,
            page,
        });
        Ok(page)
    }

    /// Whether block `h` has a checkpoint a hit can resume from: in a slot,
    /// or (stage OFF) on disk.
    fn has_checkpoint(&self, h: &BlockHash, from_disk: bool) -> bool {
        self.snap_cache.contains_key(h) || (from_disk && self.spilled.contains(h))
    }

    /// Where block `h`'s checkpoint is; a slot is preferred to the disk.
    fn checkpoint(&self, h: &BlockHash, from_disk: bool) -> HitSnap {
        match self.snap_cache.get(h) {
            Some(c) => HitSnap::Resident(c.snap),
            None if from_disk && self.spilled.contains(h) => HitSnap::Spilled,
            None => HitSnap::None,
        }
    }

    // -------------------------------------------------------------- pools

    fn pop_page(&mut self) -> Result<PageRef, Refusal> {
        let (index, generation) = self
            .free_pages
            .pop_first()
            .ok_or_else(|| inv(InvariantSite::FreePage, self.free_pages.len() as u64, 0))?;
        Ok(PageRef { index, generation })
    }

    fn pop_snap(&mut self) -> Result<SnapRef, Refusal> {
        let (index, generation) = self
            .free_snaps
            .pop_first()
            .ok_or_else(|| inv(InvariantSite::FreeSnapshot, self.free_snaps.len() as u64, 0))?;
        Ok(SnapRef { index, generation })
    }

    fn release_cached_snap(&mut self, snap: SnapRef) {
        if let Some(c) = self.snap_cache.values_mut().find(|c| c.snap == snap) {
            c.users = c.users.saturating_sub(1);
            return;
        }
        if let Some(c) = self.prompt_ends.values_mut().find(|c| c.snap == snap) {
            c.users = c.users.saturating_sub(1);
        }
    }

    /// Packet SV-2, ONE_MIND.md §8.4.9. A page run takes its checkpoint with it.
    fn drop_prompt_ends_for_page(&mut self, page: PageRef) -> Result<(), Refusal> {
        let keys: Vec<BlockHash> = self
            .prompt_ends
            .iter()
            .filter(|(_, c)| c.page == page)
            .map(|(h, _)| *h)
            .collect();
        for h in keys {
            let c = self
                .prompt_ends
                .remove(&h)
                .ok_or_else(|| inv(InvariantSite::CachedSnapshot, 0, 0))?;
            if c.users != 0 {
                return Err(inv(
                    InvariantSite::CachedSnapshot,
                    u64::from(c.snap.index),
                    u64::from(c.users),
                ));
            }
            self.free_snaps.insert(skey(c.snap));
            self.stats.evicted_snapshots += 1;
        }
        Ok(())
    }

    /// Record a newly cached block (parent's child count, restart info).
    fn note_cached(
        &mut self,
        hash: BlockHash,
        parent: Option<BlockHash>,
        tokens: Vec<u32>,
        salt: Vec<u8>,
    ) {
        if let Some(p) = parent {
            *self.cached_children.entry(p).or_default() += 1;
            if let Some(pi) = self.blocks_info.get_mut(&p) {
                pi.children += 1;
            }
        }
        self.blocks_info.insert(
            hash,
            BlockInfo {
                parent,
                tokens,
                salt,
                children: 0,
            },
        );
    }

    // ------------------------------------------------------------ eviction

    /// Evicts up to `need` refcount-0 cached leaf blocks through the policy.
    /// A parent becomes a candidate once its last cached child is gone.
    /// Source `evict_pages`, 807-896. Each round is one decision record with
    /// an outcome per victim, and why the round ended (finding F12).
    fn evict_pages(&mut self, need: usize, class: u8) -> Result<(), Refusal> {
        let mut left = need;
        while left > 0 {
            let candidates: Vec<PageMeta> = self
                .blocks
                .evictable()
                .into_iter()
                .filter(|(h, _)| {
                    h.and_then(|h| self.blocks_info.get(&h))
                        .is_none_or(|b| b.children == 0)
                })
                .filter_map(|(_, p)| self.meta.get(&pkey(p)).copied())
                .collect();
            if candidates.is_empty() {
                self.pending.push(Decision::Evicted {
                    need: left as u32,
                    candidates: 0,
                    victims: Vec::new(),
                    stop: EvictStop::NoCandidates,
                });
                break;
            }
            let ask = left.min(candidates.len());
            let victims = self.policy.evict(&EvictionView {
                need: ask as u32,
                candidates: &candidates,
                now: self.tick,
                page_tokens: self.cfg.page_tokens,
                calibration: &self.calibration,
                class,
            });
            if victims.len() > ask {
                return Err(Refusal::new(
                    RefusalKind::PolicyAnswer,
                    0,
                    [POINT_EVICT, victims.len() as u64, ask as u64],
                ));
            }
            let mut taken: BTreeSet<usize> = BTreeSet::new();
            let mut records = Vec::with_capacity(victims.len());
            let mut evicted = 0usize;
            for v in victims {
                let Some(meta) = candidates.get(v.candidate).copied() else {
                    return Err(Refusal::new(
                        RefusalKind::PolicyAnswer,
                        0,
                        [POINT_EVICT, v.candidate as u64, candidates.len() as u64],
                    ));
                };
                let honoured = v.placement == Placement::Drop;
                if !taken.insert(v.candidate) {
                    records.push(VictimRecord {
                        page: meta.page,
                        hash: meta.hash,
                        requested: v.placement,
                        honoured: false,
                        outcome: VictimOutcome::Duplicate,
                    });
                    continue;
                }
                self.evict_one(meta)?;
                if v.placement == Placement::Host {
                    self.stats.host_placements_dropped += 1;
                }
                records.push(VictimRecord {
                    page: meta.page,
                    hash: meta.hash,
                    requested: v.placement,
                    honoured,
                    outcome: VictimOutcome::Evicted,
                });
                evicted += 1;
            }
            let remaining = left - evicted.min(left);
            let stop = if evicted == 0 {
                EvictStop::NoUsableVictim
            } else if remaining == 0 {
                EvictStop::Satisfied
            } else {
                EvictStop::More
            };
            self.pending.push(Decision::Evicted {
                need: left as u32,
                candidates: candidates.len() as u32,
                victims: records,
                stop,
            });
            if evicted == 0 {
                break;
            }
            left = remaining;
        }
        Ok(())
    }

    /// Evicts up to `need` idle blocks that have cached children, the deepest
    /// first, for a request that runs alone and would end without a page.
    /// Packet MEM-2 found the case: a request that cannot resume from a
    /// cached run (no checkpoint in it) computes its own copy, and the blocks
    /// it adds become children of the cached run. They are in use, so no
    /// block of that run was ever a leaf, and the run stayed until the
    /// request had ended for want of a page. A child whose parent is gone is
    /// not found by a lookup and leaves as any other block does.
    fn evict_under_children(&mut self, need: usize) -> Result<(), Refusal> {
        let mut idle: Vec<PageMeta> = self
            .blocks
            .evictable()
            .into_iter()
            .filter_map(|(_, p)| self.meta.get(&pkey(p)).copied())
            .collect();
        idle.sort_by_key(|m| (std::cmp::Reverse(m.prefix_depth), pkey(m.page)));
        let candidates = idle.len();
        idle.truncate(need);
        let mut victims = Vec::with_capacity(idle.len());
        for meta in idle {
            self.evict_one(meta)?;
            victims.push(VictimRecord {
                page: meta.page,
                hash: meta.hash,
                requested: Placement::Drop,
                honoured: true,
                outcome: VictimOutcome::Evicted,
            });
        }
        if !victims.is_empty() {
            self.pending.push(Decision::Evicted {
                need: need as u32,
                candidates: candidates as u32,
                stop: if victims.len() == need {
                    EvictStop::Satisfied
                } else {
                    EvictStop::NoUsableVictim
                },
                victims,
            });
        }
        Ok(())
    }

    /// Source `evict_pages`, 836-889, for one victim. Stage OFF, page runs
    /// (ONE_MIND.md §3.4.5.6 revision 3): a block whose page belongs to a
    /// restore point (it has a checkpoint, or a child's page went to disk)
    /// is spilled, page and checkpoint, instead of thrown away, and the
    /// typed index keeps listing it.
    fn evict_one(&mut self, meta: PageMeta) -> Result<(), Refusal> {
        let k = pkey(meta.page);
        let hash = self
            .cached_pages
            .remove(&k)
            .ok_or_else(|| inv(InvariantSite::BlockBookkeeping, u64::from(k.0), 0))?;
        self.hash_page.remove(&hash);
        let info = self.blocks_info.remove(&hash);
        let spill = self.cfg.spill_snapshots
            && self.disk_takes_one()
            && info.is_some()
            && (self.spilled_pages.contains_key(&hash)
                || self.snap_cache.contains_key(&hash)
                || self.spilled.contains(&hash)
                || self.spill_pending.contains_key(&hash)
                || self.spilled_children.get(&hash).is_some_and(|&n| n > 0));
        if !spill {
            if let Some(t) = self.typed.as_mut() {
                t.forget(&hash);
            }
        }
        self.meta.remove(&k);
        self.blocks.forget(meta.page);
        if let Some(pi) = info
            .as_ref()
            .and_then(|i| i.parent)
            .and_then(|p| self.blocks_info.get_mut(&p))
        {
            pi.children = pi.children.saturating_sub(1);
        }
        let parent = info.as_ref().and_then(|i| i.parent);
        if let Some(n) = parent.and_then(|p| self.cached_children.get_mut(&p)) {
            *n -= 1;
            if *n == 0 {
                parent.map(|p| self.cached_children.remove(&p));
            }
        }
        if let Some(c) = self.snap_cache.remove(&hash) {
            if c.users != 0 {
                return Err(inv(
                    InvariantSite::CachedSnapshot,
                    u64::from(c.snap.index),
                    u64::from(c.users),
                ));
            }
            self.free_snaps.insert(skey(c.snap));
            self.stats.evicted_snapshots += 1;
            if spill && !self.spilled.contains(&hash) && !self.spill_pending.contains_key(&hash) {
                self.spill_pending.insert(hash, false);
                self.io.push(IoAction::SpillSnapshot { hash, snap: c.snap });
            }
        }
        if let (true, Some(info)) = (spill, info) {
            if !self.spilled_pages.contains_key(&hash)
                && !self.page_spill_pending.contains_key(&hash)
            {
                // The page is free from here on: the driver copies it out
                // before any step this input planned runs.
                if let Some(p) = info.parent {
                    *self.spilled_children.entry(p).or_insert(0) += 1;
                }
                self.page_spill_pending.insert(
                    hash,
                    SpilledBlock {
                        parent: info.parent,
                        tokens: info.tokens,
                        salt: info.salt,
                        prefix_depth: meta.prefix_depth,
                        stale: false,
                    },
                );
                self.io.push(IoAction::SpillPage {
                    hash,
                    page: meta.page,
                });
            }
        }
        self.drop_unneeded_pages(parent);
        // Packet SV-2, ONE_MIND.md §8.4.9. The page's prompt-end checkpoint goes with it.
        self.drop_prompt_ends_for_page(meta.page)?;
        self.free_pages.insert(k);
        self.stats.evicted_pages += 1;
        self.stats.evicted_depth_sum += u64::from(meta.prefix_depth);
        if meta.hits > 0 {
            self.stats.evicted_hit_pages += 1;
        }
        self.remember_evicted(meta);
        Ok(())
    }

    /// Packet SC-1. Remembers an evicted block, forgetting the oldest
    /// beyond `page_count`. Packet SC-1b: with it, its calibration cell and
    /// the calibrated probability read before it is counted; a block pushed
    /// out of the memory settles as not asked again.
    fn remember_evicted(&mut self, meta: PageMeta) {
        let hash = meta.hash;
        if let Some(old) = self.evicted_hashes.remove(&hash) {
            // Not reached: a block cached again is forgotten first. Were it
            // reached, the block came back, so it was asked again.
            if let Some(e) = self.evicted_order.remove(&old) {
                self.settle(e, true);
            }
        }
        let at = self.evicted_next;
        self.evicted_next += 1;
        let e = Evicted {
            hash,
            buckets: buckets_of(&meta, self.tick),
            predicted: calibrated_probability(&self.calibration, &meta, self.tick),
            laplace: reuse_probability(&meta, self.tick),
        };
        self.evicted_order.insert(at, e);
        self.evicted_hashes.insert(hash, at);
        while self.evicted_order.len() > self.cfg.page_count as usize {
            if let Some((_, e)) = self.evicted_order.pop_first() {
                self.evicted_hashes.remove(&e.hash);
                self.settle(e, false);
            }
        }
    }

    /// Packet SC-1b. Counts one settled eviction in the calibration and
    /// reports it to the policy.
    fn settle(&mut self, e: Evicted, asked_again: bool) {
        self.calibration.settle(e.buckets, asked_again);
        self.policy.settled(&Settled {
            hash: e.hash,
            buckets: e.buckets,
            predicted: e.predicted,
            laplace: e.laplace,
            asked_again,
        });
    }

    /// Packet SC-1. A block enters the cache again: if it was evicted and
    /// is still remembered, it is forgotten, and when `counted` (it was
    /// computed again, not adopted) the eviction is counted as one whose
    /// block was asked again. Packet SC-1b: either way the eviction settles
    /// as asked again (an adopted block was asked for too).
    fn forget_evicted(&mut self, hash: &BlockHash, counted: bool) {
        if let Some(at) = self.evicted_hashes.remove(hash) {
            if let Some(e) = self.evicted_order.remove(&at) {
                self.settle(e, true);
            }
            if counted {
                self.stats.evicted_reasked_blocks += 1;
            }
        }
    }

    /// Packet SC-1b. The calibration counts settled so far.
    pub fn calibration(&self) -> &ReuseCalibration {
        &self.calibration
    }

    /// Evicts unused cached boundary snapshots (oldest first, ties by hash),
    /// never `keep`. Prompt-end checkpoints are not candidates. Source
    /// `evict_snapshots`, 956-969.
    fn evict_snapshots(&mut self, need: usize, keep: Option<&BlockHash>) -> Result<(), Refusal> {
        let mut idle: Vec<(u64, BlockHash)> = self
            .snap_cache
            .iter()
            .filter(|(h, c)| c.users == 0 && Some(*h) != keep)
            .map(|(h, c)| (c.last_access, *h))
            .collect();
        idle.sort();
        let mut evicted = Vec::new();
        for (_, h) in idle.into_iter().take(need) {
            let c = self
                .snap_cache
                .remove(&h)
                .ok_or_else(|| inv(InvariantSite::CachedSnapshot, 0, 0))?;
            self.free_snaps.insert(skey(c.snap));
            self.stats.evicted_snapshots += 1;
            if self.cfg.spill_snapshots
                && self.disk_takes_one()
                && !self.spilled.contains(&h)
                && !self.spill_pending.contains_key(&h)
            {
                // Stage OFF. The slot is free from here on, so the driver
                // copies it out before any step this input planned runs.
                self.spill_pending.insert(h, false);
                self.io.push(IoAction::SpillSnapshot {
                    hash: h,
                    snap: c.snap,
                });
            }
            evicted.push(h);
        }
        self.pending.push(Decision::SnapshotsEvicted {
            need: need as u32,
            evicted,
        });
        Ok(())
    }

    // ----------------------------------------------------------- admission

    /// FCFS admission with lazy per-block assignment (no `max_new_tokens`
    /// reservation). Source `admit`, 1105-1177. Under a policy without an
    /// admission order only the front request is asked and a hold ends the
    /// pass (the source's head of line). Packet SC-2: under a policy with an
    /// order ([`Policy::admission_order`]), the requests it names are asked
    /// in its order, a hold moves on to the next, and the order is asked
    /// again after every admission.
    fn admit(&mut self) -> Result<(), Refusal> {
        let mut committed_pages = 0usize;
        let mut held: BTreeSet<u64> = BTreeSet::new();
        // Packet SC-7: a request a sequence was preempted for has that
        // sequence's slot, whatever the width. Under a width below what runs
        // (a lowered width preempts nobody), one preemption does not bring
        // the running set under the width, and without this the request
        // would be offered a victim again and again until it did.
        let mut slot_of: Option<u64> = None;
        loop {
            if self.waiting.is_empty() {
                break;
            }
            let over = self.running.len() >= self.width as usize;
            let entries: Vec<WaitingEntry> = self
                .waiting
                .iter()
                .map(|r| WaitingEntry {
                    request: r.id,
                    class: r.lane.class.rank(),
                    requeued: self.requeued.contains(&r.id),
                    overtaken: self.overtaken.get(&r.id).copied().unwrap_or(0),
                })
                .collect();
            let order = self.policy.admission_order(&WaitingView {
                waiting: &entries,
                running: self.running.len() as u32,
                max_running: self.cfg.max_running,
            });
            let Some(order) = order else {
                // Head of line: the front only, a hold ends the pass.
                if over || !self.try_admit(0, &mut committed_pages)? {
                    break;
                }
                continue;
            };
            let mut seen = BTreeSet::new();
            for &i in &order {
                if order.len() > MAX_ADMISSION_WINDOW || i >= entries.len() || !seen.insert(i) {
                    return Err(Refusal::new(
                        RefusalKind::PolicyAnswer,
                        entries.first().map_or(0, |e| e.request),
                        [POINT_ORDER, i as u64, entries.len() as u64],
                    ));
                }
            }
            let Some(&pick) = order.iter().find(|&&i| !held.contains(&entries[i].request)) else {
                break;
            };
            let full = over && slot_of != Some(entries[pick].request);
            if !full && self.try_admit(pick, &mut committed_pages)? {
                slot_of = None;
                continue;
            }
            // Packet SC-2b: not admitted (no slot, or held); the policy may
            // preempt a running sequence for it, and then it is asked again.
            // Packet SC-7: the victim's slot is the request's; a further
            // victim for it is for pages (the view says the slot is free).
            if self.admission_preempt(entries[pick], !full)? {
                if over {
                    slot_of = Some(entries[pick].request);
                }
                continue;
            }
            if full {
                break;
            }
            held.insert(entries[pick].request);
        }
        Ok(())
    }

    /// Packet SC-2b. Asks the policy whether to preempt a running sequence
    /// for the waiting request `w`, and preempts it if so; answers whether
    /// it did.
    fn admission_preempt(&mut self, w: WaitingEntry, slot_free: bool) -> Result<bool, Refusal> {
        let candidates: Vec<RunView> = self.running.iter().map(|s| self.run_view(s)).collect();
        let Some(pick) = self.policy.admission_preempt(&AdmissionPreemptView {
            waiting: w,
            candidates: &candidates,
            slot_free,
        }) else {
            return Ok(false);
        };
        if pick >= candidates.len() {
            return Err(Refusal::new(
                RefusalKind::PolicyAnswer,
                w.request,
                [POINT_ADMIT_PREEMPT, pick as u64, candidates.len() as u64],
            ));
        }
        self.preempt(pick, w.request)?;
        Ok(true)
    }

    /// One running sequence as the preemption rules read it.
    fn run_view(&self, s: &Seq) -> RunView {
        RunView {
            seq_id: s.req.id,
            pages_held: s.pages.len() as u32,
            generated: s.generated,
            times_preempted: self.times_preempted.get(&s.req.id).copied().unwrap_or(0),
            computed: s.computed,
            steps: s.steps,
            class: s.req.lane.class.rank(),
        }
    }

    /// Packet SC-2b. The running sequences' ids in the order the policy
    /// offers them the step's budget: its take order, else admission order.
    fn take_order(&self) -> Result<Vec<u64>, Refusal> {
        let entries: Vec<TakeEntry> = self
            .running
            .iter()
            .map(|s| TakeEntry {
                seq_id: s.req.id,
                class: s.req.lane.class.rank(),
            })
            .collect();
        let Some(order) = self.policy.take_order(&TakeOrderView { running: &entries }) else {
            return Ok(entries.iter().map(|e| e.seq_id).collect());
        };
        // A permutation: every index once, in range.
        let fault = |i: usize| {
            Refusal::new(
                RefusalKind::PolicyAnswer,
                entries.first().map_or(0, |e| e.seq_id),
                [POINT_TAKE_ORDER, i as u64, entries.len() as u64],
            )
        };
        if order.len() != entries.len() {
            return Err(fault(order.len()));
        }
        let mut seen = vec![false; entries.len()];
        for &i in &order {
            if i >= entries.len() || seen[i] {
                return Err(fault(i));
            }
            seen[i] = true;
        }
        Ok(order.iter().map(|&i| entries[i].seq_id).collect())
    }

    /// Asks the policy about `waiting[idx]` and admits it if it fits and
    /// the policy admits it; answers whether it was admitted. A hold is
    /// recorded. An admission at `idx > 0` (packet SC-2) is recorded with
    /// its index and counts one overtake for each request ahead of it.
    fn try_admit(&mut self, idx: usize, committed_pages: &mut usize) -> Result<bool, Refusal> {
        let pt = self.cfg.page_tokens;
        let Some(front) = self.waiting.get(idx) else {
            return Err(inv(InvariantSite::RunningLookup, idx as u64, 7));
        };
        let mut found = self.lookup(front, true);
        if let Ok((_, _, HitSnap::Spilled)) = &found {
            // Stage OFF. Restoring a checkpoint takes a third slot. When the
            // free slots and the idle cached checkpoints cannot give it,
            // the request would be held for ever (prompt-end checkpoints
            // are not evicted for it; found by the page-run fuzz), so the
            // hit ends at a checkpoint in a slot instead.
            let idle = self.snap_cache.values().filter(|c| c.users == 0).count();
            if self.free_snaps.len() + idle < 3 {
                found = self.lookup(front, false);
            }
        }
        let (hashes, hit_slots, hit_snap) = match found {
            Ok(hit) => hit,
            Err(f) => {
                self.cause = f.cause;
                return Err(f.refusal);
            }
        };
        let (request, prompt_len) = (front.id, front.prompt.len() as u32);
        let class = front.lane.class.rank();
        let was_requeued = self.requeued.contains(&request);
        // Stage OFF, page runs: the resident pages of the hit, and how many
        // of its blocks come back from disk into fresh pages.
        let hit_pages: Vec<PageRef> = hit_slots.iter().flatten().copied().collect();
        let restored_pages = hit_slots.len() - hit_pages.len();
        let hit_tokens = (hit_slots.len() as u32) * pt;
        let first_q = match self.planned_cut(request, hit_tokens, prompt_len) {
            Some(cut) => cut - hit_tokens,
            None => (prompt_len - hit_tokens).min(eff_chunk(&self.cfg)).max(1),
        };
        let need_pages =
            ((hit_tokens + first_q).div_ceil(pt) as usize).saturating_sub(hit_pages.len());
        debug_assert!(need_pages >= restored_pages);
        // Stage OFF: a hit on a spilled checkpoint takes one slot more, the
        // one its bytes are written back into.
        let restore = hit_snap == HitSnap::Spilled && !hit_slots.is_empty();
        let need_snaps = if self.cfg.has_recurrent {
            2 + usize::from(restore)
        } else {
            0
        };
        for &p in &hit_pages {
            self.blocks.acquire(p);
        }
        let total_need_pages = *committed_pages + need_pages;
        if self.free_pages.len() < total_need_pages {
            self.evict_pages(total_need_pages - self.free_pages.len(), class)?;
        }
        if self.free_snaps.len() < need_snaps {
            let keep = if matches!(hit_snap, HitSnap::Resident(_)) {
                hashes.last().copied()
            } else {
                None
            };
            self.evict_snapshots(need_snaps - self.free_snaps.len(), keep.as_ref())?;
        }
        let view = AdmissionView {
            request,
            pages_needed: total_need_pages as u32,
            pages_free: self.free_pages.len() as u32,
            snapshots_needed: need_snaps as u32,
            snapshots_free: self.free_snaps.len() as u32,
            hit_tokens,
            running: self.running.len() as u32,
            max_running: self.cfg.max_running,
            class,
            position: idx as u32,
            requeued: was_requeued,
            prompt_pages: (*committed_pages
                + (prompt_len.div_ceil(pt) as usize).saturating_sub(hit_slots.len())
                + restored_pages) as u32,
        };
        let short = self.free_pages.len() < total_need_pages || self.free_snaps.len() < need_snaps;
        // The policy may hold a request that fits. It may not admit one
        // that does not fit: the core cannot honour that, so it holds.
        if short || self.policy.admission(&view) == Admission::Hold {
            for &p in &hit_pages {
                self.blocks.release(p);
            }
            self.pending.push(Decision::Held {
                request,
                pages_needed: view.pages_needed,
                pages_free: view.pages_free,
                snapshots_needed: view.snapshots_needed,
                snapshots_free: view.snapshots_free,
            });
            return Ok(false);
        }
        *committed_pages += need_pages;
        let Some(req) = self.waiting.remove(idx) else {
            return Err(inv(InvariantSite::RunningLookup, request, 1));
        };
        self.requeued.remove(&req.id);
        self.overtaken.remove(&req.id);
        if idx > 0 {
            // Packet SC-2: admitted ahead of `idx` waiting requests.
            for w in self.waiting.iter().take(idx) {
                *self.overtaken.entry(w.id).or_insert(0) += 1;
            }
            self.pending.push(Decision::AdmittedAhead {
                request,
                index: idx as u32,
                class,
            });
        }
        let mut own_snaps = Vec::with_capacity(2);
        for _ in 0..need_snaps - usize::from(restore) {
            own_snaps.push(self.pop_snap()?);
        }
        self.tick += 1;
        for &p in &hit_pages {
            if let Some(m) = self.meta.get_mut(&pkey(p)) {
                m.hits += 1;
                m.last_access = self.tick;
            }
        }
        // Stage OFF, page runs. Each block of the hit that is on disk only
        // comes back into a fresh page, cached as if this request had just
        // computed it; the driver writes its bytes before the step this
        // input plans runs. In chain order, so a parent is cached first.
        let mut hit_pages = Vec::with_capacity(hit_slots.len());
        for (h, slot) in hashes.iter().zip(&hit_slots) {
            let page = match slot {
                Some(p) => *p,
                None => self.restore_page(request, *h)?,
            };
            hit_pages.push(page);
        }
        // Those pages are taken now, not granted later: no longer owed.
        *committed_pages -= restored_pages;
        if restore {
            // Stage OFF. The checkpoint comes back into a fresh slot, cached
            // as if this request's prefix had just computed it; the driver
            // writes its bytes before the step this input plans runs.
            let h = *hashes
                .last()
                .ok_or_else(|| inv(InvariantSite::CachedSnapshot, request, 4))?;
            let page = *hit_pages
                .last()
                .ok_or_else(|| inv(InvariantSite::CachedSnapshot, request, 5))?;
            let slot = self.pop_snap()?;
            self.snap_cache.insert(
                h,
                CachedSnap {
                    snap: slot,
                    users: 0,
                    last_access: self.tick,
                    page,
                },
            );
            self.stats.restored_snapshots += 1;
            self.io.push(IoAction::RestoreSnapshot {
                hash: h,
                snap: slot,
            });
            self.pending.push(Decision::SnapshotRestored {
                request,
                hash: h,
                snap: slot,
            });
        }
        let snap = if self.cfg.has_recurrent && !hit_pages.is_empty() {
            let h = hashes
                .last()
                .ok_or_else(|| inv(InvariantSite::CachedSnapshot, request, 2))?;
            let c = self
                .snap_cache
                .get_mut(h)
                .ok_or_else(|| inv(InvariantSite::CachedSnapshot, request, 3))?;
            c.users += 1;
            c.last_access = self.tick;
            Some(c.snap)
        } else {
            None
        };
        if let Some(t) = self.typed.as_mut() {
            t.record_reuse(request, hit_tokens)
                .map_err(|_| inv(InvariantSite::Dag, request, 4))?;
        }
        if let Some(h) = hashes.last() {
            // Packet MEM-2: a request resumed from it, so its file stays longer.
            self.used_on_disk(h);
        }
        self.stats.admitted += 1;
        self.stats.prefix_hit_tokens += u64::from(hit_tokens);
        self.pending.push(Decision::Admitted {
            request,
            requeued: was_requeued,
            hit_tokens,
            hit_blocks: hit_pages.len() as u32,
            pages_needed: view.pages_needed,
            pages_free: view.pages_free,
            snapshots_needed: view.snapshots_needed,
            snapshots_free: view.snapshots_free,
        });
        self.running.push(Seq {
            tokens: req.prompt.clone(),
            req,
            computed: hit_tokens,
            pages: hit_pages,
            hashes,
            draft_chain: Vec::new(),
            snap,
            own_snaps,
            generated: 0,
            prefix_hit: hit_tokens,
            steps: 0,
            doomed: None,
        });
        Ok(true)
    }

    // ---------------------------------------------------------- preemption

    /// Preempts `running[idx]` by recompute: releases its pages and
    /// snapshots and requeues it at the front of `waiting` with all tokens
    /// generated so far. Source `preempt`, 1181-1211.
    fn preempt(&mut self, idx: usize, for_seq: u64) -> Result<(), Refusal> {
        let seq = self.running.remove(idx);
        let id = seq.req.id;
        let pages_freed = seq.pages.len() as u32;
        let mut released_pages = Vec::new();
        for p in &seq.pages {
            if self.cached_pages.contains_key(&pkey(*p)) {
                self.blocks.release(*p);
            } else {
                released_pages.push(*p);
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
        for p in released_pages {
            self.drop_prompt_ends_for_page(p)?;
        }
        let off = self
            .generated_offset
            .get_mut(&id)
            .ok_or_else(|| inv(InvariantSite::RequestMaps, id, 1))?;
        *off += seq.generated;
        let times = {
            let t = self.times_preempted.entry(id).or_insert(0);
            *t += 1;
            *t
        };
        let remaining = seq.req.max_new_tokens.saturating_sub(seq.generated).max(1);
        self.requeued.insert(id);
        self.stats.preempted_tokens += u64::from(seq.computed);
        self.pending.push(Decision::Preempted {
            victim: id,
            for_seq,
            pages_freed,
            snapshots_freed: seq.own_snaps.len() as u32,
            generated: seq.generated,
            times,
        });
        self.waiting.push_front(Request {
            id,
            prompt: seq.tokens,
            max_new_tokens: remaining,
            sampling: seq.req.sampling,
            stop_tokens: seq.req.stop_tokens,
            cache_salt: seq.req.cache_salt,
            deadline: seq.req.deadline,
            lane: seq.req.lane,
        });
        self.stats.preemptions += 1;
        Ok(())
    }

    fn sampling_of(&self, seq: &Seq) -> Result<Sampling, Refusal> {
        self.sampling_at(seq, seq.generated)
    }

    /// The sampling of the token a sequence generates after `generated`
    /// tokens (a step ahead samples one past what is applied).
    fn sampling_at(&self, seq: &Seq, generated: u32) -> Result<Sampling, Refusal> {
        let id = seq.req.id;
        let off = self
            .generated_offset
            .get(&id)
            .copied()
            .ok_or_else(|| inv(InvariantSite::RequestMaps, id, 2))?;
        let gen_idx = off + generated;
        Ok(match seq.req.sampling {
            // Packet SYS-1: the engine samples greedily; the core commits the
            // forced token in its place when the result comes back.
            RequestSampling::Greedy | RequestSampling::Forced(_) => Sampling::Greedy,
            RequestSampling::Seeded {
                seed,
                temperature,
                top_p,
                top_k,
            } => Sampling::Seeded {
                seed: derive_seed(seed, id, u64::from(gen_idx)),
                temperature,
                top_p,
                top_k,
            },
        })
    }

    // ------------------------------------------------------------ planning

    /// Packets SC-4 and INT-7. Records one measured step, the result's
    /// `encode_ns` (a logged input) over the rows of its plan, under the
    /// plan's kind, and a decode step for the width rule as well.
    fn observe_width(&mut self, flight: &InFlight, result: &StepResult) {
        let sequences = flight.entries.len();
        if sequences == 0 || result.encode_ns == 0 {
            return;
        }
        let drafts: usize = flight.entries.iter().map(|e| e.drafts.len()).sum();
        let kind = RowKind::of(flight.entries.iter().map(|e| e.query_len), drafts as u32);
        let rows = kind.rows(sequences as u32, drafts as u32) as usize;
        let ns_per_row = (result.encode_ns / rows as u64).max(1);
        let c = self.step_costs.entry((kind, rows as u32)).or_default();
        c.0 += 1;
        c.1 += u128::from(ns_per_row);
        // The width rule reads decode steps and no others (packet INT-7).
        if kind != RowKind::Decode || rows > self.width_costs.len() {
            return;
        }
        let c = &mut self.width_costs[rows - 1];
        c.0 += 1;
        c.1 += u128::from(ns_per_row);
        if self.width_new.len() >= MAX_WIDTH_OBSERVED {
            self.width_new.remove(0);
        }
        self.width_new.push(WidthObservation {
            plan_width: flight.width,
            rows: rows as u32,
            ns_per_row,
        });
    }

    /// Packet SC-4. Asks the policy for the width and records an answer.
    fn ask_width(&mut self) -> Result<(), Refusal> {
        let table: Vec<WidthCost> = self
            .width_costs
            .iter()
            .enumerate()
            .filter(|(_, c)| c.0 > 0)
            .map(|(i, c)| WidthCost {
                rows: i as u32 + 1,
                count: c.0,
                mean_ns_per_row: u64::try_from(c.1 / u128::from(c.0)).unwrap_or(u64::MAX),
            })
            .collect();
        let observed = std::mem::take(&mut self.width_new);
        let answer = self.policy.width(&WidthView {
            max_running: self.cfg.max_running,
            running: self.running.len() as u32,
            waiting: self.waiting.len() as u32,
            table: &table,
            observed: &observed,
        });
        if let Some(w) = answer {
            if w == 0 || w > self.cfg.max_running {
                return Err(Refusal::new(
                    RefusalKind::PolicyAnswer,
                    0,
                    [POINT_WIDTH, u64::from(w), u64::from(self.cfg.max_running)],
                ));
            }
            self.width = w;
            self.pending.push(Decision::Width { width: w });
        }
        Ok(())
    }

    fn handle_request_step(&mut self) -> Result<Output, Refusal> {
        if !self.in_flight.is_empty() {
            self.pending.push(Decision::NoPlan {
                reason: NoPlanReason::InFlight,
            });
            return Ok(Output::NoPlan {
                reason: NoPlanReason::InFlight,
                finished: Vec::new(),
            });
        }
        self.ask_width()?;
        self.admit()?;
        let mut plan = self.build_step()?;
        if plan.is_none() && self.running.is_empty() && !self.waiting.is_empty() {
            // The step preempted the last running request for want of pages
            // and so planned nothing, though the pages it freed may now admit
            // the head of the queue. Admit once more rather than answer
            // Stalled: a caller takes Stalled with work waiting as a fault
            // (review om-dag-2a-R15, re-review). Once only, so it ends.
            self.admit()?;
            plan = self.build_step()?;
        }
        let finished = std::mem::take(&mut self.finished);
        Ok(match plan {
            Some(plan) => Output::Plan { plan, finished },
            None => {
                let reason = if self.waiting.is_empty() && self.running.is_empty() {
                    NoPlanReason::Idle
                } else {
                    NoPlanReason::Stalled
                };
                self.pending.push(Decision::NoPlan { reason });
                Output::NoPlan { reason, finished }
            }
        })
    }

    /// Source `next_step`, 1233-1380: decode sequences first, then prefill
    /// sequences, each in admission order (packet SC-2b: in the policy's
    /// take order when it states one), within the token budget and the
    /// per-step sequence cap, with pages assigned lazily.
    fn build_step(&mut self) -> Result<Option<StepPlan>, Refusal> {
        let pt = self.cfg.page_tokens;
        let align = self.cfg.has_recurrent && self.cfg.prefix_cache;
        let cap = u64::from(self.cfg.token_budget);
        let mut budget = cap;
        let mut chosen: Vec<(u64, u32, u64)> = Vec::new();
        // Packet SC-4: a width below max_running caps the step's rows too.
        let seq_cap = if self.width < self.cfg.max_running {
            self.cfg.max_seqs_per_step.min(self.width) as usize
        } else {
            self.cfg.max_seqs_per_step as usize
        };
        // Packet SC-7: under a width below what runs, the rows go to the
        // first `seq_cap` sequences of the take order, whichever phase they
        // are in (decode before prefill among them); otherwise every decode
        // would take a row before an interactive request's prefill.
        let rows_for: Option<BTreeSet<u64>> = if (self.width as usize) < self.running.len() {
            Some(self.take_order()?.into_iter().take(seq_cap).collect())
        } else {
            None
        };
        for phase_decode in [true, false] {
            let order = self.take_order()?;
            for seq_id in order {
                if chosen.len() >= seq_cap || budget == 0 {
                    break;
                }
                if rows_for.as_ref().is_some_and(|r| !r.contains(&seq_id)) {
                    continue;
                }
                let Some(mut i) = self.running.iter().position(|s| s.req.id == seq_id) else {
                    continue; // preempted earlier in this step
                };
                let pending = self.running[i].pending();
                if (pending == 1) != phase_decode {
                    continue;
                }
                let view = SeqView {
                    seq_id,
                    phase: if phase_decode {
                        Phase::Decode
                    } else {
                        Phase::Prefill
                    },
                    pending,
                    computed: self.running[i].computed,
                    page_tokens: pt,
                    prefill_chunk: self.cfg.prefill_chunk,
                    recurrent: self.cfg.has_recurrent,
                    align,
                    budget_left: budget,
                    first: chosen.is_empty(),
                    cut: if phase_decode {
                        None
                    } else {
                        let s = &self.running[i];
                        self.planned_cut(seq_id, s.computed, s.tokens.len() as u32)
                            .map(|c| c - s.computed)
                    },
                };
                let mut q = match self.policy.take(&view) {
                    Take::Skip => {
                        self.pending.push(Decision::Skipped {
                            seq: seq_id,
                            reason: SkipReason::Declined,
                        });
                        continue;
                    }
                    Take::Query(q) => q,
                };
                if q == 0
                    || q > pending
                    || (phase_decode && q != 1)
                    || view.cut.is_some_and(|c| q != c)
                {
                    return Err(Refusal::new(
                        RefusalKind::PolicyAnswer,
                        seq_id,
                        [POINT_TAKE, u64::from(q), u64::from(pending)],
                    ));
                }
                let mut cost = u64::from(q);
                if !chosen.is_empty() && cost > budget {
                    self.pending.push(Decision::Skipped {
                        seq: seq_id,
                        reason: SkipReason::OverBudget,
                    });
                    continue;
                }
                let need = (self.running[i].computed + q).div_ceil(pt) as usize;
                let mut missing = need.saturating_sub(self.running[i].pages.len());
                let class = self.running[i].req.lane.class.rank();
                if self.free_pages.len() < missing {
                    self.evict_pages(missing - self.free_pages.len(), class)?;
                    // Packet SC-1: a prefill still short of pages may take a
                    // smaller piece that fits instead of preempting.
                    if self.free_pages.len() < missing
                        && !phase_decode
                        && view.cut.is_none()
                        && !self.cfg.has_recurrent
                    {
                        let held = self.running[i].pages.len() as u64;
                        let room = (held + self.free_pages.len() as u64) * u64::from(pt);
                        let fits = room
                            .saturating_sub(u64::from(self.running[i].computed))
                            .min(u64::from(q) - 1) as u32;
                        if fits >= 1 {
                            let shrink = ShrinkView {
                                seq_id,
                                asked: q,
                                fits,
                                pending,
                            };
                            if let Some(s) = self.policy.shrink(&shrink) {
                                if s == 0 || s > fits {
                                    return Err(Refusal::new(
                                        RefusalKind::PolicyAnswer,
                                        seq_id,
                                        [POINT_SHRINK, u64::from(s), u64::from(fits)],
                                    ));
                                }
                                q = s;
                                cost = u64::from(q);
                                let need = (self.running[i].computed + q).div_ceil(pt) as usize;
                                missing = need.saturating_sub(self.running[i].pages.len());
                            }
                        }
                    }
                    while self.free_pages.len() < missing {
                        let candidates: Vec<RunView> = self
                            .running
                            .iter()
                            .filter(|s| s.req.id != seq_id)
                            .map(|s| self.run_view(s))
                            .collect();
                        let grower = self.run_view(&self.running[i]);
                        let answer = self.policy.preempt(&PreemptView {
                            growing: seq_id,
                            candidates: &candidates,
                            grower,
                            step_empty: chosen.is_empty(),
                        });
                        let Some(pick) = answer else {
                            break;
                        };
                        let Some(victim) = candidates.get(pick) else {
                            return Err(Refusal::new(
                                RefusalKind::PolicyAnswer,
                                seq_id,
                                [POINT_PREEMPT, pick as u64, candidates.len() as u64],
                            ));
                        };
                        let victim_id = victim.seq_id;
                        let v_idx = self
                            .running
                            .iter()
                            .position(|s| s.req.id == victim_id)
                            .ok_or_else(|| inv(InvariantSite::RunningLookup, victim_id, 2))?;
                        if let Some(pos) = chosen.iter().position(|&(id, _, _)| id == victim_id) {
                            let (_, _, refunded) = chosen.remove(pos);
                            budget = budget.saturating_add(refunded);
                        }
                        self.preempt(v_idx, seq_id)?;
                        i = self
                            .running
                            .iter()
                            .position(|s| s.req.id == seq_id)
                            .ok_or_else(|| inv(InvariantSite::RunningLookup, seq_id, 3))?;
                        if self.free_pages.len() < missing {
                            self.evict_pages(missing - self.free_pages.len(), class)?;
                        }
                    }
                }
                // Only under a disk budget: records older than the budget
                // hold such an ending, and must replay with it.
                if self.free_pages.len() < missing
                    && chosen.is_empty()
                    && self.running.len() == 1
                    && self.has_disk_budget()
                {
                    self.evict_under_children(missing - self.free_pages.len())?;
                }
                if self.free_pages.len() < missing {
                    if chosen.is_empty() && self.running.len() == 1 {
                        // Finding F2: the source returned an error for the
                        // whole core here. The submit bound makes this
                        // unreachable under a disk budget, where idle pages
                        // with children go too. Without one it is reached
                        // (`evict_under_children`); only this request ends.
                        let done = self.finish(i, FinishReason::PoolExhausted)?;
                        self.finished.push(done);
                        self.check_conservation()?;
                    } else {
                        self.pending.push(Decision::Skipped {
                            seq: seq_id,
                            reason: SkipReason::PagesShort,
                        });
                    }
                    continue;
                }
                if missing > 0 {
                    let mut granted = Vec::with_capacity(missing);
                    for _ in 0..missing {
                        granted.push(self.pop_page()?);
                    }
                    self.running[i].pages.extend_from_slice(&granted);
                    self.pending.push(Decision::Granted {
                        seq: seq_id,
                        pages: granted,
                    });
                }
                chosen.push((seq_id, q, cost));
                budget = budget.saturating_sub(cost);
            }
        }
        if chosen.is_empty() {
            return Ok(None);
        }
        let limit = if chosen.len() >= seq_cap {
            PlanLimit::SeqCap
        } else if budget == 0 {
            PlanLimit::TokenBudget
        } else {
            PlanLimit::Runnable
        };
        // Packet SYS-1: a forced request takes no drafts; an accepted draft
        // would be committed as the engine's token, not the forced one.
        let forced_only = chosen.len() == 1
            && self
                .running
                .iter()
                .any(|s| s.req.id == chosen[0].0 && s.req.sampling.forced().is_some());
        let drafts = if self.policy.draft_rules().is_some() && chosen.len() == 1 && !forced_only {
            self.ask_drafts(chosen[0].0, chosen[0].1)?
        } else {
            Vec::new()
        };
        let mut steps = Vec::with_capacity(chosen.len());
        let mut entries = Vec::with_capacity(chosen.len());
        for &(seq_id, q, _) in &chosen {
            let i = self
                .running
                .iter()
                .position(|s| s.req.id == seq_id)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, seq_id, 4))?;
            let sample = self.sampling_of(&self.running[i])?;
            let seq = &self.running[i];
            let out = if self.cfg.has_recurrent {
                Some(
                    *seq.own_snaps
                        .iter()
                        .find(|s| Some(**s) != seq.snap)
                        .ok_or_else(|| inv(InvariantSite::OwnedSnapshot, seq_id, 1))?,
                )
            } else {
                None
            };
            let start = seq.computed as usize;
            let query = seq
                .tokens
                .get(start..start + q as usize)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, seq_id, 5))?
                .to_vec();
            // A sequence may hold pages past this step's rows: the draft pages
            // of an earlier step whose drafts were not all accepted. The plan
            // names exactly the pages its rows fall on.
            let need = (seq.computed + q + drafts.len() as u32).div_ceil(pt) as usize;
            let pages = seq
                .pages
                .get(..need)
                .ok_or_else(|| inv(InvariantSite::PagesConservation, seq_id, need as u64))?
                .to_vec();
            steps.push(SeqStep {
                seq_id,
                tokens: query,
                context_len: seq.computed,
                pages,
                snapshot_in: if self.cfg.has_recurrent {
                    seq.snap
                } else {
                    None
                },
                snapshot_out: out,
                sample,
                drafts: drafts.clone(),
                emit_logits: false,
                embed_spans: Vec::new(),
            });
            entries.push(InFlightEntry {
                seq_id,
                query_len: q,
                out,
                drafts: drafts.clone(),
            });
        }
        let limits = PlanLimits {
            page_tokens: pt,
            page_count: self.cfg.page_count,
            snapshot_count: self.cfg.snapshot_count,
            vocab_size: self.cfg.vocab_size,
            has_recurrent: self.cfg.has_recurrent,
        };
        let plan_id = self.next_plan_id;
        let plan = StepPlan::build(plan_id, self.cfg.mode, steps, &limits).map_err(|e| {
            inv(
                InvariantSite::PlanInvalid,
                e.seq.map_or(u64::MAX, |s| s as u64),
                plan_id,
            )
        })?;
        self.next_plan_id += 1;
        self.stats.steps += 1;
        let tokens_used: u64 = chosen.iter().map(|c| u64::from(c.1)).sum();
        self.pending.push(Decision::Planned {
            plan_id,
            entries: entries
                .iter()
                .map(|e| PlanEntry {
                    seq_id: e.seq_id,
                    query_len: e.query_len,
                })
                .collect(),
            token_budget: self.cfg.token_budget,
            tokens: tokens_used as u32,
            limit,
            digest: sha256(&plan.encode()),
        });
        self.in_flight.push_back(InFlight {
            plan_id,
            entries,
            width: self.width,
        });
        Ok(Some(plan))
    }

    /// Packet ASYNC-1. See the module documentation.
    fn handle_request_step_ahead(&mut self) -> Result<Output, Refusal> {
        let plan = match self.in_flight.len() {
            0 => Err(NoPlanReason::NothingInFlight),
            1 => self.build_ahead()?.ok_or(NoPlanReason::AheadUnsafe),
            _ => Err(NoPlanReason::InFlight),
        };
        Ok(match plan {
            Ok(plan) => Output::Plan {
                plan,
                finished: Vec::new(),
            },
            Err(reason) => {
                self.pending.push(Decision::NoPlan { reason });
                Output::NoPlan {
                    reason,
                    finished: Vec::new(),
                }
            }
        })
    }

    /// Packet ASYNC-1. The step after the one in flight, or `None` where that
    /// step's result could change it. Rows are in admission order and the
    /// policy is asked only [`Policy::take`] (see the module documentation).
    /// Every check runs before the policy is asked anything.
    fn build_ahead(&mut self) -> Result<Option<StepPlan>, Refusal> {
        let pt = self.cfg.page_tokens;
        let Some(flight) = self.in_flight.front() else {
            return Ok(None);
        };
        if self.never_ahead().is_some()
            || !self.waiting.is_empty()
            || flight.entries.len() != self.running.len()
        {
            return Ok(None);
        }
        // (seq_id, context after the step in flight, pages it needs)
        let mut next: Vec<(u64, u32, usize)> = Vec::with_capacity(self.running.len());
        let mut short = 0usize;
        for seq in &self.running {
            let id = seq.req.id;
            let Some(e) = flight.entries.iter().find(|e| e.seq_id == id) else {
                return Ok(None);
            };
            // Packet SYS-1: a step ahead would feed the engine's own token
            // back, where a forced request's next input is the forced one.
            if seq.doomed.is_some()
                || seq.req.sampling.forced().is_some()
                || !e.drafts.is_empty()
                || seq.pending() != e.query_len
                || seq.generated + 1 >= seq.req.max_new_tokens
            {
                return Ok(None);
            }
            let ctx = seq.computed + e.query_len;
            let need = (ctx + 1).div_ceil(pt) as usize;
            short += need.saturating_sub(seq.pages.len());
            next.push((id, ctx, need));
        }
        if short > self.free_pages.len() {
            return Ok(None);
        }
        // The decode phase of `build_step`, after the result: every sequence
        // decodes one token, in admission order.
        let cap = u64::from(self.cfg.token_budget);
        let mut budget = cap;
        let mut chosen: Vec<(u64, u32, usize)> = Vec::new();
        for &(seq_id, ctx, need) in &next {
            if chosen.len() >= self.cfg.max_seqs_per_step as usize || budget == 0 {
                break;
            }
            let view = SeqView {
                seq_id,
                phase: Phase::Decode,
                pending: 1,
                computed: ctx,
                page_tokens: pt,
                prefill_chunk: self.cfg.prefill_chunk,
                recurrent: false,
                align: false,
                budget_left: budget,
                first: chosen.is_empty(),
                cut: None,
            };
            match self.policy.take(&view) {
                Take::Skip => {
                    self.pending.push(Decision::Skipped {
                        seq: seq_id,
                        reason: SkipReason::Declined,
                    });
                    continue;
                }
                Take::Query(1) => {}
                Take::Query(q) => {
                    return Err(Refusal::new(
                        RefusalKind::PolicyAnswer,
                        seq_id,
                        [POINT_TAKE, u64::from(q), 1],
                    ));
                }
            }
            if !chosen.is_empty() && budget < 1 {
                self.pending.push(Decision::Skipped {
                    seq: seq_id,
                    reason: SkipReason::OverBudget,
                });
                continue;
            }
            let i = self
                .running
                .iter()
                .position(|s| s.req.id == seq_id)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, seq_id, 13))?;
            let missing = need.saturating_sub(self.running[i].pages.len());
            if missing > 0 {
                let mut granted = Vec::with_capacity(missing);
                for _ in 0..missing {
                    granted.push(self.pop_page()?);
                }
                self.running[i].pages.extend_from_slice(&granted);
                self.pending.push(Decision::Granted {
                    seq: seq_id,
                    pages: granted,
                });
            }
            chosen.push((seq_id, ctx, need));
            budget -= 1;
        }
        if chosen.is_empty() {
            return Ok(None);
        }
        let limit = if chosen.len() >= self.cfg.max_seqs_per_step as usize {
            PlanLimit::SeqCap
        } else if budget == 0 {
            PlanLimit::TokenBudget
        } else {
            PlanLimit::Runnable
        };
        let mut steps = Vec::with_capacity(chosen.len());
        let mut entries = Vec::with_capacity(chosen.len());
        for &(seq_id, ctx, need) in &chosen {
            let i = self
                .running
                .iter()
                .position(|s| s.req.id == seq_id)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, seq_id, 14))?;
            let seq = &self.running[i];
            let sample = self.sampling_at(seq, seq.generated + 1)?;
            let pages = seq
                .pages
                .get(..need)
                .ok_or_else(|| inv(InvariantSite::PagesConservation, seq_id, need as u64))?
                .to_vec();
            steps.push(SeqStep {
                seq_id,
                tokens: vec![0],
                context_len: ctx,
                pages,
                snapshot_in: None,
                snapshot_out: None,
                sample,
                drafts: Vec::new(),
                emit_logits: false,
                embed_spans: Vec::new(),
            });
            entries.push(InFlightEntry {
                seq_id,
                query_len: 1,
                out: None,
                drafts: Vec::new(),
            });
        }
        let limits = PlanLimits {
            page_tokens: pt,
            page_count: self.cfg.page_count,
            snapshot_count: self.cfg.snapshot_count,
            vocab_size: self.cfg.vocab_size,
            has_recurrent: false,
        };
        let plan_id = self.next_plan_id;
        let relay: Vec<u64> = chosen.iter().map(|c| c.0).collect();
        let plan = StepPlan::build(plan_id, self.cfg.mode, steps, &limits)
            .and_then(|p| p.with_relay(&relay))
            .map_err(|e| {
                inv(
                    InvariantSite::PlanInvalid,
                    e.seq.map_or(u64::MAX, |s| s as u64),
                    plan_id,
                )
            })?;
        self.next_plan_id += 1;
        self.stats.steps += 1;
        self.stats.ahead_steps += 1;
        self.pending.push(Decision::Planned {
            plan_id,
            entries: entries
                .iter()
                .map(|e| PlanEntry {
                    seq_id: e.seq_id,
                    query_len: e.query_len,
                })
                .collect(),
            token_budget: self.cfg.token_budget,
            tokens: chosen.len() as u32,
            limit,
            digest: sha256(&plan.encode()),
        });
        self.in_flight.push_back(InFlight {
            plan_id,
            entries,
            width: self.width,
        });
        Ok(Some(plan))
    }

    /// Packet ASYNC-1. Whether a step in flight (after the one whose result
    /// is being applied, which is already taken off) names `seq_id`.
    fn in_later_step(&self, seq_id: u64) -> bool {
        self.is_in_flight(seq_id)
    }

    /// Packet B1-LANE. Asks the policy's draft rule for the one sequence of
    /// a step and grants the pages the drafts' rows fall on. Asks only for a
    /// decode of one query token after a context with greedy sampling (the
    /// shape whose verify is exact, U-1). The cap is the ABI maximum, what
    /// the request may still generate after the step's own token, and what
    /// the held and free pages hold, so drafts never evict or preempt.
    fn ask_drafts(&mut self, seq_id: u64, q: u32) -> Result<Vec<u32>, Refusal> {
        let pt = self.cfg.page_tokens;
        let i = self
            .running
            .iter()
            .position(|s| s.req.id == seq_id)
            .ok_or_else(|| inv(InvariantSite::RunningLookup, seq_id, 11))?;
        let seq = &self.running[i];
        if q != 1
            || seq.pending() != 1
            || seq.computed == 0
            || seq.req.sampling != RequestSampling::Greedy
        {
            return Ok(Vec::new());
        }
        let by_len = seq
            .req
            .max_new_tokens
            .saturating_sub(seq.generated)
            .saturating_sub(1);
        let room = (seq.pages.len() + self.free_pages.len()) as u64 * u64::from(pt);
        let by_pages = room.saturating_sub(u64::from(seq.computed) + 1);
        let cap = (MAX_DRAFTS as u64).min(u64::from(by_len)).min(by_pages) as u32;
        if cap == 0 {
            return Ok(Vec::new());
        }
        if !self.cfg.prefix_cache {
            let seq = &mut self.running[i];
            let full = (seq.computed / pt) as usize;
            seq.draft_chain.truncate(full);
            for b in seq.draft_chain.len()..full {
                let block = seq
                    .tokens
                    .get(b * pt as usize..(b + 1) * pt as usize)
                    .ok_or_else(|| inv(InvariantSite::BlockBookkeeping, seq_id, 5))?;
                let h =
                    BlockManager::chain_hash(seq.draft_chain.last(), block, &seq.req.cache_salt);
                seq.draft_chain.push(h);
                self.draft_chain_hashed += 1;
            }
        }
        let seq = &self.running[i];
        let chain: &[BlockHash] = if self.cfg.prefix_cache {
            &seq.hashes
        } else {
            &seq.draft_chain
        };
        let view = DraftView {
            seq_id,
            tokens: &seq.tokens,
            chain,
            salt: &seq.req.cache_salt,
            stop_tokens: &seq.req.stop_tokens,
            page_tokens: pt,
            steps: seq.steps,
            cap,
        };
        let drafts = self.policy.draft(&view);
        if drafts.len() as u64 > u64::from(cap) {
            return Err(Refusal::new(
                RefusalKind::DraftAnswer,
                seq_id,
                [drafts.len() as u64, u64::from(cap), 0],
            ));
        }
        if let Some(&bad) = drafts
            .iter()
            .find(|&&t| t >= self.cfg.vocab_size || seq.req.stop_tokens.contains(&t))
        {
            return Err(Refusal::new(
                RefusalKind::DraftAnswer,
                seq_id,
                [drafts.len() as u64, u64::from(cap), u64::from(bad)],
            ));
        }
        let need = (seq.computed + 1 + drafts.len() as u32).div_ceil(pt) as usize;
        let missing = need.saturating_sub(seq.pages.len());
        if missing > 0 {
            let mut granted = Vec::with_capacity(missing);
            for _ in 0..missing {
                granted.push(self.pop_page()?);
            }
            self.running[i].pages.extend_from_slice(&granted);
            self.pending.push(Decision::Granted {
                seq: seq_id,
                pages: granted,
            });
        }
        if !drafts.is_empty() {
            self.pending.push(Decision::Drafted {
                seq: seq_id,
                drafts: drafts.len() as u32,
            });
        }
        Ok(drafts)
    }

    // --------------------------------------------------------- completion

    /// Registers every block of `running[idx]` that became full. Returns
    /// whether the last of them was registered to this sequence's page
    /// (`false` when none became full; it ends at `computed` only if
    /// `computed` is a page edge), and how many blocks were registered. Source
    /// `register_full_blocks`, 1384-1442.
    fn register_full_blocks(&mut self, idx: usize) -> Result<(bool, u32), Refusal> {
        let pt = self.cfg.page_tokens as usize;
        let mut last_registered_here = false;
        let mut count = 0u32;
        loop {
            let seq = &self.running[idx];
            let b = seq.hashes.len();
            if (b + 1) * pt > seq.computed as usize {
                break;
            }
            let block = seq
                .tokens
                .get(b * pt..(b + 1) * pt)
                .ok_or_else(|| inv(InvariantSite::BlockBookkeeping, seq.req.id, 1))?;
            let salt = match &self.typed {
                Some(t) => t.block_salt(seq.req.id, b as u32, &seq.req.cache_salt),
                None => Cow::Borrowed(&seq.req.cache_salt[..]),
            };
            let h = BlockManager::chain_hash(seq.hashes.last(), block, &salt);
            let page = *seq
                .pages
                .get(b)
                .ok_or_else(|| inv(InvariantSite::BlockBookkeeping, seq.req.id, 2))?;
            let k = pkey(page);
            // Packet MEM-7: under the typed index only a page it lists is kept.
            let (id, computed) = (seq.req.id, seq.computed);
            let read = match &self.typed {
                Some(t) if self.cfg.prefix_index == PrefixIndex::Dag => {
                    t.lists(id, b as u32, computed)
                }
                _ => true,
            };
            let ok =
                read && !self.hash_page.contains_key(&h) && !self.cached_pages.contains_key(&k);
            if ok {
                let parent = seq.hashes.last().copied();
                let tokens = block.to_vec();
                let salt = salt.into_owned();
                if self.cfg.persist {
                    self.io.push(IoAction::PersistBlock {
                        hash: h,
                        parent,
                        block_index: b as u32,
                        tokens: tokens.clone(),
                        salt: salt.clone(),
                        page,
                    });
                }
                self.note_cached(h, parent, tokens, salt);
                self.blocks.register_full_block(h, page);
                self.blocks.acquire(page);
                self.cached_pages.insert(k, h);
                self.hash_page.insert(h, page);
                self.forget_evicted(&h, true);
                self.tick += 1;
                self.meta.insert(
                    k,
                    PageMeta {
                        page,
                        hash: h,
                        last_access: self.tick,
                        hits: 0,
                        prefix_depth: b as u32,
                    },
                );
                count += 1;
            }
            last_registered_here = ok;
            if ok {
                // Stage OFF: computed again rather than restored. What is on
                // disk for `h`, page and checkpoint, may be another writer's
                // (the page-run fuzz found pages and checkpoints written by
                // decode steps and by adopted blocks, which the writer rule
                // keeps out of the typed index), so both are dropped, the
                // listing of the spilled page gives way to this one, and a
                // later eviction spills what this writer computed.
                // Packet MEM-2: under a budget both files are deleted too.
                let on_disk = self.spilled_pages.remove(&h).is_some();
                // A spill still waiting for its confirm keeps its listing too
                // (`evict_one` skips `forget` when it spills); it is marked,
                // and its confirm lists nothing.
                if on_disk | self.outdate_pending(&h, true) {
                    if let Some(t) = self.typed.as_mut() {
                        t.forget(&h);
                    }
                }
                if on_disk {
                    self.drop_stale_page(&h, self.running[idx].hashes.last().copied());
                }
                self.drop_disk_snapshot(&h);
                self.spilled.remove(&h);
            }
            if let Some(t) = self.typed.as_mut() {
                t.note_block(id, b as u32, h, page, ok, computed)
                    .map_err(|_| inv(InvariantSite::Dag, id, 7))?;
            }
            self.running[idx].hashes.push(h);
        }
        Ok((last_registered_here, count))
    }

    /// Releases everything `running[idx]` holds and produces its completion.
    /// Source `finish`, 1445-1474.
    fn finish(&mut self, idx: usize, reason: FinishReason) -> Result<Completion, Refusal> {
        let seq = self.running.remove(idx);
        let id = seq.req.id;
        self.requeued.remove(&id);
        if let Some(t) = self.typed.as_mut() {
            t.remove(id);
        }
        self.edges.remove(&id);
        let orig_len = self
            .orig_prompt_len
            .remove(&id)
            .ok_or_else(|| inv(InvariantSite::RequestMaps, id, 3))?;
        self.generated_offset.remove(&id);
        self.times_preempted.remove(&id);
        let mut released_pages = Vec::new();
        for p in &seq.pages {
            if self.cached_pages.contains_key(&pkey(*p)) {
                self.blocks.release(*p);
            } else {
                released_pages.push(*p);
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
        for p in released_pages {
            self.drop_prompt_ends_for_page(p)?;
        }
        self.stats.finished += 1;
        let tokens = seq
            .tokens
            .get(orig_len..)
            .ok_or_else(|| inv(InvariantSite::RequestMaps, id, 4))?
            .to_vec();
        self.pending.push(Decision::Finished {
            request: id,
            reason,
            generated: tokens.len() as u32,
            steps: seq.steps,
            pages_released: seq.pages.len() as u32,
            snapshots_released: seq.own_snaps.len() as u32,
        });
        if matches!(reason, FinishReason::Cancelled | FinishReason::Deadline) {
            self.stats.cancelled += u64::from(seq.doomed.is_none());
        }
        Ok(Completion {
            id,
            tokens,
            reason,
            prefix_hit_tokens: seq.prefix_hit,
            steps: seq.steps,
        })
    }

    /// Finishes `waiting[pos]` (a queued or a preempted request) without
    /// running it.
    fn finish_waiting(&mut self, pos: usize, reason: FinishReason) -> Result<Completion, Refusal> {
        let req = self
            .waiting
            .remove(pos)
            .ok_or_else(|| inv(InvariantSite::RunningLookup, pos as u64, 6))?;
        let id = req.id;
        self.requeued.remove(&id);
        self.overtaken.remove(&id);
        if let Some(t) = self.typed.as_mut() {
            t.remove(id);
        }
        self.edges.remove(&id);
        let orig_len = self
            .orig_prompt_len
            .remove(&id)
            .ok_or_else(|| inv(InvariantSite::RequestMaps, id, 5))?;
        self.generated_offset.remove(&id);
        self.times_preempted.remove(&id);
        let tokens = req
            .prompt
            .get(orig_len..)
            .ok_or_else(|| inv(InvariantSite::RequestMaps, id, 6))?
            .to_vec();
        self.stats.finished += 1;
        self.stats.cancelled += 1;
        self.pending.push(Decision::Finished {
            request: id,
            reason,
            generated: tokens.len() as u32,
            steps: 0,
            pages_released: 0,
            snapshots_released: 0,
        });
        Ok(Completion {
            id,
            tokens,
            reason,
            prefix_hit_tokens: 0,
            steps: 0,
        })
    }

    /// The step in flight must be `plan_id`, or the refusal names why not.
    fn check_in_flight(&self, plan_id: u64) -> Result<&InFlight, Refusal> {
        match self.in_flight.front() {
            None => Err(if self.last_completed == Some(plan_id) {
                Refusal::new(RefusalKind::PlanAlreadyCompleted, 0, [plan_id, 0, 0])
            } else {
                Refusal::new(RefusalKind::NoStepInFlight, 0, [plan_id, 0, 0])
            }),
            Some(f) if f.plan_id != plan_id => Err(if self.last_completed == Some(plan_id) {
                Refusal::new(RefusalKind::PlanAlreadyCompleted, 0, [plan_id, 0, 0])
            } else {
                Refusal::new(RefusalKind::PlanIdMismatch, 0, [plan_id, f.plan_id, 0])
            }),
            Some(f) => Ok(f),
        }
    }

    /// Validates a whole result set against the step in flight without
    /// changing anything (finding F4). Source `complete_step`, 1484-1500, and
    /// the checks that the source made while applying (1555-1560), moved in
    /// front of the first change.
    fn validate_result(&self, result: &StepResult) -> Result<(), Refusal> {
        let flight = self.check_in_flight(result.plan_id)?;
        let mut by_id: BTreeMap<u64, &SeqResult> = BTreeMap::new();
        for row in &result.seqs {
            if by_id.insert(row.seq_id, row).is_some() {
                return Err(Refusal::new(
                    RefusalKind::ResultSetMismatch,
                    0,
                    [
                        result.seqs.len() as u64,
                        flight.entries.len() as u64,
                        row.seq_id,
                    ],
                ));
            }
        }
        if by_id.len() != flight.entries.len() {
            return Err(Refusal::new(
                RefusalKind::ResultSetMismatch,
                0,
                [result.seqs.len() as u64, flight.entries.len() as u64, 0],
            ));
        }
        let mut expected_status = RT_OK;
        for e in &flight.entries {
            let Some(row) = by_id.get(&e.seq_id) else {
                return Err(Refusal::new(
                    RefusalKind::ResultSetMismatch,
                    0,
                    [
                        result.seqs.len() as u64,
                        flight.entries.len() as u64,
                        e.seq_id,
                    ],
                ));
            };
            if row.status != RT_OK {
                if expected_status == RT_OK {
                    expected_status = row.status;
                }
                continue;
            }
            let Some(tokens) = result.tokens_of(row) else {
                return Err(Refusal::new(
                    RefusalKind::ResultTokensOutside,
                    e.seq_id,
                    [
                        u64::from(row.token_offset),
                        u64::from(row.token_count),
                        result.tokens.len() as u64,
                    ],
                ));
            };
            let accepted = row.accepted_drafts as usize;
            if tokens.len() != accepted + 1 {
                return Err(Refusal::new(
                    RefusalKind::ResultTokens,
                    e.seq_id,
                    [
                        u64::from(row.token_count),
                        u64::from(row.accepted_drafts),
                        0,
                    ],
                ));
            }
            // Packet B1-LANE: the tokens a verify pass returns before its own
            // are the drafts it accepted, in order.
            if accepted > e.drafts.len() {
                return Err(Refusal::new(
                    RefusalKind::ResultDrafts,
                    e.seq_id,
                    [accepted as u64, e.drafts.len() as u64, 0],
                ));
            }
            if let Some(j) = (0..accepted).find(|&j| tokens[j] != e.drafts[j]) {
                return Err(Refusal::new(
                    RefusalKind::ResultDrafts,
                    e.seq_id,
                    [accepted as u64, e.drafts.len() as u64, j as u64],
                ));
            }
            let last = tokens[accepted];
            if last >= self.cfg.vocab_size {
                return Err(Refusal::new(
                    RefusalKind::ResultTokenOutOfVocab,
                    e.seq_id,
                    [u64::from(last), u64::from(self.cfg.vocab_size), 0],
                ));
            }
        }
        if result.status != expected_status {
            return Err(Refusal::new(
                RefusalKind::StatusInconsistent,
                0,
                [
                    result.status as u32 as u64,
                    expected_status as u32 as u64,
                    0,
                ],
            ));
        }
        Ok(())
    }

    fn handle_step_result(&mut self, result: StepResult) -> Result<Output, Refusal> {
        self.validate_result(&result)?;
        let Some(flight) = self.in_flight.pop_front() else {
            return Err(inv(InvariantSite::RunningLookup, result.plan_id, 7));
        };
        self.observe_width(&flight, &result);
        let by_id: BTreeMap<u64, &SeqResult> = result.seqs.iter().map(|r| (r.seq_id, r)).collect();
        let mut done = Vec::new();
        let mut abnormal = false;
        let (mut tokens_out, mut blocks_cached, mut snapshots_cached) = (0u32, 0u32, 0u32);
        for e in &flight.entries {
            let idx = self
                .running
                .iter()
                .position(|s| s.req.id == e.seq_id)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, e.seq_id, 8))?;
            let row = by_id
                .get(&e.seq_id)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, e.seq_id, 9))?;
            let later = self.in_later_step(e.seq_id);
            if let Some(reason) = self.running[idx].doomed {
                if !later {
                    done.push(self.finish(idx, reason)?);
                    abnormal = true;
                }
                continue;
            }
            if row.status != RT_OK {
                if later {
                    self.running[idx].doomed = Some(FinishReason::Engine(row.status));
                    self.stats.late_finishes += 1;
                } else {
                    done.push(self.finish(idx, FinishReason::Engine(row.status))?);
                    abnormal = true;
                }
                continue;
            }
            let row_tokens = result
                .tokens_of(row)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, e.seq_id, 10))?;
            let accepted = row.accepted_drafts as usize;
            let token = *row_tokens
                .get(accepted)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, e.seq_id, 10))?;
            {
                let seq = &mut self.running[idx];
                if seq.generated == 0 {
                    self.stats.prefill_tokens += u64::from(e.query_len);
                } else {
                    self.stats.decode_tokens += u64::from(e.query_len);
                }
                // Packet B1-LANE: accepted drafts are generated tokens whose
                // K/V this step wrote; the step's own token stays pending.
                seq.tokens.extend_from_slice(&row_tokens[..accepted]);
                seq.generated += accepted as u32;
                seq.computed += e.query_len + accepted as u32;
                seq.steps += 1;
                tokens_out += accepted as u32;
            }
            if let Some(out) = e.out {
                if let Some(p) = self.running[idx].snap {
                    if !self.running[idx].own_snaps.contains(&p) {
                        self.release_cached_snap(p);
                    }
                }
                self.running[idx].snap = Some(out);
            }
            if self.cfg.prefix_cache {
                let (boundary_registered, n) = self.register_full_blocks(idx)?;
                blocks_cached += n;
                if let Some(t) = self.typed.as_mut() {
                    let s = &self.running[idx];
                    t.progress(e.seq_id, s.computed, &s.tokens, &s.req.cache_salt)
                        .map_err(|_| inv(InvariantSite::Dag, e.seq_id, 5))?;
                }
                let seq = &self.running[idx];
                let at_boundary = seq.computed.is_multiple_of(self.cfg.page_tokens)
                    && seq.hashes.len() as u32 * self.cfg.page_tokens == seq.computed;
                let stride = self.cfg.checkpoint_stride.unwrap_or(0);
                let depth = seq.hashes.len() as u32;
                // Packet SV-2, ONE_MIND.md §8.4.9. A checkpoint every `stride`
                // pages, not every page. Stride 1 is the source tests' choice.
                let at_stride = stride > 0 && depth > 0 && depth.is_multiple_of(stride);
                if self.cfg.has_recurrent
                    && boundary_registered
                    && at_boundary
                    && at_stride
                    && !self.free_snaps.is_empty()
                {
                    // Align mode: keep this boundary state for future prefix hits.
                    let h = *seq
                        .hashes
                        .last()
                        .ok_or_else(|| inv(InvariantSite::BlockBookkeeping, e.seq_id, 3))?;
                    let cur = seq
                        .snap
                        .ok_or_else(|| inv(InvariantSite::OwnedSnapshot, e.seq_id, 2))?;
                    let fresh = self.pop_snap()?;
                    let page = *self.running[idx]
                        .pages
                        .get(self.running[idx].hashes.len().saturating_sub(1))
                        .ok_or_else(|| inv(InvariantSite::BlockBookkeeping, e.seq_id, 4))?;
                    let slot = self.running[idx]
                        .own_snaps
                        .iter()
                        .position(|s| *s == cur)
                        .ok_or_else(|| inv(InvariantSite::OwnedSnapshot, e.seq_id, 3))?;
                    self.running[idx].own_snaps[slot] = fresh;
                    self.tick += 1;
                    // Stage OFF: a checkpoint on disk for `h` is another
                    // writer's (its pages were computed again here, so the
                    // writer rule may not hold for it); this one replaces it
                    // and is the one a later eviction spills.
                    self.drop_disk_snapshot(&h);
                    self.spilled.remove(&h);
                    if let Some(stale) = self.spill_pending.get_mut(&h) {
                        *stale = true;
                    }
                    self.snap_cache.insert(
                        h,
                        CachedSnap {
                            snap: cur,
                            users: 1,
                            last_access: self.tick,
                            page,
                        },
                    );
                    self.stats.cached_snapshots += 1;
                    snapshots_cached += 1;
                    if self.cfg.persist {
                        self.io
                            .push(IoAction::PersistSnapshot { hash: h, snap: cur });
                    }
                }
                // Packet SV-2, ONE_MIND.md §8.4.9. LMCache unfull chunk: if the
                // prompt length is not a multiple of the stride, also keep a
                // checkpoint at the prompt end. A rule, not a tuned constant.
                // When the prompt ends on a stride boundary, `unfull` is false
                // and the boundary checkpoint above is the only one.
                // Packet MEM-6: only to replay a record made before it. No
                // lookup ever read these states.
                let stride = self.cfg.checkpoint_stride.unwrap_or(0);
                let page_tokens = self.cfg.page_tokens;
                let chunk = stride.saturating_mul(page_tokens);
                let prompt_len = self.orig_prompt_len.get(&e.seq_id).copied().unwrap_or(0) as u32;
                let unfull = self.cfg.prompt_end_states
                    && self.cfg.has_recurrent
                    && chunk > 0
                    && !prompt_len.is_multiple_of(chunk);
                if unfull && self.running[idx].computed == prompt_len && !self.free_snaps.is_empty()
                {
                    let page_i = (prompt_len as usize).saturating_sub(1) / page_tokens as usize;
                    let page = self.running[idx].pages.get(page_i).copied();
                    let salt = self.running[idx].req.cache_salt.clone();
                    let prompt_tokens = self.running[idx].tokens.clone();
                    let cur = self.running[idx].snap;
                    if let (Some(page), Some(cur)) = (page, cur) {
                        if prompt_tokens.len() >= prompt_len as usize
                            && self.running[idx].own_snaps.contains(&cur)
                        {
                            let key = prompt_end_key(&prompt_tokens[..prompt_len as usize], &salt);
                            if !self.prompt_ends.contains_key(&key) {
                                let fresh = self.pop_snap()?;
                                let slot =
                                    self.running[idx].own_snaps.iter().position(|s| *s == cur);
                                if let Some(slot) = slot {
                                    self.running[idx].own_snaps[slot] = fresh;
                                    self.tick += 1;
                                    self.prompt_ends.insert(
                                        key,
                                        CachedSnap {
                                            snap: cur,
                                            users: 1,
                                            last_access: self.tick,
                                            page,
                                        },
                                    );
                                    self.stats.cached_snapshots += 1;
                                    snapshots_cached += 1;
                                    if self.cfg.persist {
                                        self.io.push(IoAction::PersistSnapshot {
                                            hash: key,
                                            snap: cur,
                                        });
                                    }
                                } else {
                                    self.free_snaps.insert(skey(fresh));
                                }
                            }
                        }
                    }
                }
            }
            let seq = &mut self.running[idx];
            if seq.pending() == 0 {
                // Packet SYS-1: under teacher forcing the committed token is
                // the forced one at this index; the engine's stays in its
                // step receipt.
                let token = match seq.req.sampling.forced() {
                    Some(f) => *f
                        .get(seq.generated as usize)
                        .ok_or_else(|| inv(InvariantSite::RunningLookup, e.seq_id, 15))?,
                    None => token,
                };
                tokens_out += 1;
                seq.tokens.push(token);
                seq.generated += 1;
                let reason = if seq.req.stop_tokens.contains(&token) {
                    Some(FinishReason::Stop)
                } else if seq.generated >= seq.req.max_new_tokens {
                    Some(FinishReason::Length)
                } else {
                    None
                };
                if let Some(reason) = reason {
                    if later {
                        seq.doomed = Some(reason);
                        self.stats.late_finishes += 1;
                    } else {
                        done.push(self.finish(idx, reason)?);
                    }
                }
            }
        }
        self.last_completed = Some(flight.plan_id);
        self.pending.push(Decision::StepApplied {
            plan_id: flight.plan_id,
            sequences: flight.entries.len() as u32,
            tokens_out,
            blocks_cached,
            snapshots_cached,
            finished: done.len() as u32,
        });
        if abnormal {
            self.check_conservation()?;
        }
        Ok(Output::Stepped { finished: done })
    }

    fn handle_step_failed(&mut self, plan_id: u64, status: i32) -> Result<Output, Refusal> {
        self.check_in_flight(plan_id)?;
        if status == RT_OK {
            return Err(Refusal::new(RefusalKind::StepStatusOk, 0, [plan_id, 0, 0]));
        }
        let Some(flight) = self.in_flight.pop_front() else {
            return Err(inv(InvariantSite::RunningLookup, plan_id, 11));
        };
        let mut done = Vec::new();
        for e in &flight.entries {
            let idx = self
                .running
                .iter()
                .position(|s| s.req.id == e.seq_id)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, e.seq_id, 12))?;
            let reason = self.running[idx]
                .doomed
                .unwrap_or(FinishReason::StepFailed(status));
            if self.in_later_step(e.seq_id) {
                if self.running[idx].doomed.is_none() {
                    self.running[idx].doomed = Some(reason);
                    self.stats.late_finishes += 1;
                }
            } else {
                done.push(self.finish(idx, reason)?);
            }
        }
        self.last_completed = Some(plan_id);
        self.pending.push(Decision::StepFailed {
            plan_id,
            status,
            sequences: flight.entries.len() as u32,
        });
        self.check_conservation()?;
        Ok(Output::StepFailed { finished: done })
    }

    // ------------------------------------------------------------ stage OFF

    /// Block `h` was computed again or adopted: what is on its way to the disk
    /// for it is another writer's. Answers whether its page was.
    fn outdate_pending(&mut self, h: &BlockHash, snapshot: bool) -> bool {
        if snapshot {
            if let Some(stale) = self.spill_pending.get_mut(h) {
                *stale = true;
            }
        }
        match self.page_spill_pending.get_mut(h) {
            Some(b) => {
                b.stale = true;
                true
            }
            None => false,
        }
    }

    /// Stage OFF. The driver confirms the evicted checkpoint of block `hash`
    /// is on disk; from now on a lookup counts it as a hit. Only a spill
    /// this core asked for and has not yet been told of is accepted.
    fn handle_spilled(&mut self, hash: BlockHash) -> Result<Output, Refusal> {
        let Some(stale) = self.spill_pending.remove(&hash) else {
            return Err(Refusal::of(RefusalKind::SpillNotPending));
        };
        if stale {
            // A checkpoint for this block was written again while the spill
            // was in flight, and may be gone from its slot since: the file
            // is the earlier writer's (see `handle_page_spilled`).
            if self.has_disk_budget() {
                self.drop_file(hash, DiskFile::Snapshot);
                self.drop_unneeded_pages(Some(hash));
            }
            return Ok(Output::Spilled);
        }
        self.spilled.insert(hash);
        self.stats.spilled_snapshots += 1;
        self.pending.push(Decision::SnapshotSpilled { hash });
        self.used_on_disk(&hash);
        Ok(Output::Spilled)
    }

    /// Stage OFF, page runs. The driver confirms the evicted page of block
    /// `hash` is on disk; from now on a lookup's chain may run through it.
    fn handle_page_spilled(&mut self, hash: BlockHash) -> Result<Output, Refusal> {
        let Some(b) = self.page_spill_pending.remove(&hash) else {
            return Err(Refusal::of(RefusalKind::PageSpillNotPending));
        };
        if b.stale {
            // Computed again and registered while the spill was in flight:
            // what the driver wrote is the earlier writer's. Not listed as
            // on disk, so a later eviction spills the page over it. (Seeds
            // 1800 and 2964 of the page-run fuzz: such a block evicted again
            // before the confirm was listed with the earlier writer's bytes.)
            if !self.hash_page.contains_key(&hash) {
                if let Some(t) = self.typed.as_mut() {
                    t.forget(&hash);
                }
            }
            self.drop_stale_page(&hash, b.parent);
            return Ok(Output::PageSpilled);
        }
        self.spilled_pages.insert(hash, b);
        if let Some(t) = self.typed.as_mut() {
            t.page_on_disk();
        }
        self.stats.spilled_pages += 1;
        self.pending.push(Decision::PageSpilled { hash });
        self.drop_unneeded_pages(Some(hash));
        Ok(Output::PageSpilled)
    }

    // ------------------------------------------------------------- adoption

    /// Restart path: puts a restored full block back into the prefix cache.
    /// Only while idle. The chain hash is recomputed from `parent`, `tokens`
    /// and `salt`, so a record can never be adopted under the wrong identity.
    /// Source `adopt_block_typed`, 604-664.
    fn handle_adopt(
        &mut self,
        parent: Option<BlockHash>,
        tokens: &[u32],
        salt: &[u8],
        with_snapshot: bool,
    ) -> Result<Output, Refusal> {
        let r = |kind: RefusalKind, d: [u64; 3]| Refusal::new(kind, 0, d);
        if !self.is_idle() {
            return Err(r(RefusalKind::AdoptNotIdle, [0; 3]));
        }
        if !self.cfg.prefix_cache {
            return Err(r(RefusalKind::AdoptCacheOff, [0; 3]));
        }
        if tokens.len() != self.cfg.page_tokens as usize {
            return Err(r(
                RefusalKind::AdoptBlockSize,
                [tokens.len() as u64, u64::from(self.cfg.page_tokens), 0],
            ));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t >= self.cfg.vocab_size) {
            return Err(r(
                RefusalKind::AdoptTokenOutOfVocab,
                [u64::from(t), u64::from(self.cfg.vocab_size), 0],
            ));
        }
        let depth = match parent {
            None => 0u32,
            Some(p) => match self.hash_page.get(&p) {
                Some(&pp) => self.meta.get(&pkey(pp)).map_or(0, |m| m.prefix_depth) + 1,
                None => return Err(r(RefusalKind::AdoptParentMissing, [0; 3])),
            },
        };
        let hash = BlockManager::chain_hash(parent.as_ref(), tokens, salt);
        if self.hash_page.contains_key(&hash) {
            return Err(r(RefusalKind::AdoptDuplicate, [0; 3]));
        }
        let want_snap = with_snapshot && self.cfg.has_recurrent;
        // Keep two snapshots free so a request can still be admitted.
        if self.free_pages.is_empty() || (want_snap && self.free_snaps.len() <= 2) {
            return Err(r(
                RefusalKind::AdoptNoRoom,
                [
                    self.free_pages.len() as u64,
                    self.free_snaps.len() as u64,
                    0,
                ],
            ));
        }
        let page = self.pop_page()?;
        let k = pkey(page);
        // Stage OFF, page runs: the adopted bytes replace a disk copy.
        if self.spilled_pages.remove(&hash).is_some() {
            if let Some(t) = self.typed.as_mut() {
                t.forget(&hash);
            }
            self.drop_stale_page(&hash, parent);
        }
        self.outdate_pending(&hash, want_snap);
        if want_snap {
            self.drop_disk_snapshot(&hash);
            self.spilled.remove(&hash);
        }
        self.blocks.register_full_block(hash, page);
        self.cached_pages.insert(k, hash);
        self.hash_page.insert(hash, page);
        self.forget_evicted(&hash, false);
        self.tick += 1;
        self.meta.insert(
            k,
            PageMeta {
                page,
                hash,
                last_access: self.tick,
                hits: 0,
                prefix_depth: depth,
            },
        );
        self.note_cached(hash, parent, tokens.to_vec(), salt.to_vec());
        let snap = if want_snap {
            let s = self.pop_snap()?;
            self.snap_cache.insert(
                hash,
                CachedSnap {
                    snap: s,
                    users: 0,
                    last_access: self.tick,
                    page,
                },
            );
            Some(s)
        } else {
            None
        };
        self.stats.adopted_blocks += 1;
        self.pending.push(Decision::Adopted {
            hash,
            page,
            snapshot: snap.unwrap_or(SnapRef::NONE),
        });
        Ok(Output::Adopted {
            hash,
            page,
            snapshot: snap,
        })
    }
}

// ----------------------------------------------------------------- session

/// A [`SchedulerCore`] with its logs kept in memory, and typed methods for
/// each input. It exists for small drivers and tests: it grows with the
/// number of inputs, which the bare core does not. A driver that must run
/// without bound calls [`SchedulerCore::apply`] and writes the receipts
/// where it likes.
pub struct Session {
    core: SchedulerCore,
    inputs: InputLog,
    decisions: DecisionLog,
    io: Vec<IoAction>,
    stray: Vec<Completion>,
}

impl std::ops::Deref for Session {
    type Target = SchedulerCore;
    fn deref(&self) -> &SchedulerCore {
        &self.core
    }
}

impl Session {
    /// Opens a core and keeps its logs.
    pub fn open(
        cfg: SchedulerConfig,
        pages: Vec<PageRef>,
        snapshots: Vec<SnapRef>,
        policy: Box<dyn Policy>,
    ) -> Result<Session, Refusal> {
        let (core, applied) = SchedulerCore::open(cfg, pages, snapshots, policy)?;
        Session::from_open(core, applied)
    }

    /// Wraps a core that was opened elsewhere, with the receipt of its
    /// opening, so that the logs start at that receipt. Refuses a receipt that
    /// is not this core's: its digests must be the core's chain heads.
    pub fn from_open(core: SchedulerCore, applied: Applied) -> Result<Session, Refusal> {
        if applied.input.digest() != core.input_head()
            || applied
                .decisions
                .last()
                .map_or(Digest32::ZERO, |d| d.digest())
                != core.decision_head()
        {
            return Err(inv(InvariantSite::LogChain, 0, 0));
        }
        let mut s = Session {
            core,
            inputs: InputLog::new(),
            decisions: DecisionLog::new(),
            io: Vec::new(),
            stray: Vec::new(),
        };
        match s.keep(applied) {
            Output::Refused(r) => Err(r),
            _ => Ok(s),
        }
    }

    /// Appends the receipts of one input to the logs. The receipts come from
    /// this core's chains, in order, so a failure here means the logs and the
    /// core disagree; that is reported as a fault, never passed over.
    fn keep(&mut self, applied: Applied) -> Output {
        let Applied {
            input,
            decisions,
            io,
            output,
        } = applied;
        let seq = input.body().seq;
        if self.inputs.push(input).is_err() {
            return Output::Refused(inv(InvariantSite::LogChain, 1, seq));
        }
        for d in decisions {
            let dseq = d.body().seq;
            if self.decisions.push(d).is_err() {
                return Output::Refused(inv(InvariantSite::LogChain, 2, dseq));
            }
        }
        self.io.extend(io);
        output
    }

    /// The core.
    pub fn core(&self) -> &SchedulerCore {
        &self.core
    }

    pub fn input_log(&self) -> &InputLog {
        &self.inputs
    }

    pub fn decision_log(&self) -> &DecisionLog {
        &self.decisions
    }

    /// Persistence work since the last call, oldest first.
    pub fn take_io(&mut self) -> Vec<IoAction> {
        std::mem::take(&mut self.io)
    }

    /// Completions of requests that ended while a step was planned (see
    /// [`FinishReason::PoolExhausted`]), since the last call.
    pub fn take_stray_completions(&mut self) -> Vec<Completion> {
        std::mem::take(&mut self.stray)
    }

    /// Applies one input and keeps its receipts.
    pub fn apply(&mut self, event: InputEvent) -> Output {
        let applied = self.core.apply(event);
        self.keep(applied)
    }

    /// Submits a request.
    pub fn submit(&mut self, req: Request) -> Result<(), Refusal> {
        match self.apply(InputEvent::Submit(req)) {
            Output::Refused(r) => Err(r),
            Output::Queued => Ok(()),
            other => Err(unexpected(InputCode::Submit, &other)),
        }
    }

    /// Submits a request with the typed spans that tile its prompt (packet
    /// DAG-2; only under `PrefixIndex::Dag`).
    pub fn submit_typed(&mut self, req: Request, spans: Vec<Span>) -> Result<(), Refusal> {
        match self.apply(InputEvent::SubmitTyped {
            request: req,
            spans,
        }) {
            Output::Refused(r) => Err(r),
            Output::Queued => Ok(()),
            other => Err(unexpected(InputCode::Submit, &other)),
        }
    }

    /// Cancels a request, waiting or running. The completions are those that
    /// finished at once; a request in flight finishes when its step does.
    pub fn cancel(&mut self, id: u64) -> Result<Vec<Completion>, Refusal> {
        match self.apply(InputEvent::Cancel { request: id }) {
            Output::Refused(r) => Err(r),
            Output::Cancelled { finished } => Ok(finished),
            other => Err(unexpected(InputCode::Cancel, &other)),
        }
    }

    /// Advances the logical clock.
    pub fn tick(&mut self, now: u64) -> Result<Vec<Completion>, Refusal> {
        match self.apply(InputEvent::Tick { now }) {
            Output::Refused(r) => Err(r),
            Output::Ticked { finished } => Ok(finished),
            other => Err(unexpected(InputCode::Tick, &other)),
        }
    }

    /// Asks for the next step. `None` means no plan was built (nothing to do,
    /// work that cannot be planned, or a step in flight).
    pub fn next_step(&mut self) -> Result<Option<StepPlan>, Refusal> {
        match self.apply(InputEvent::RequestStep) {
            Output::Refused(r) => Err(r),
            Output::Plan { plan, finished } => {
                self.stray.extend(finished);
                Ok(Some(plan))
            }
            Output::NoPlan { finished, .. } => {
                self.stray.extend(finished);
                Ok(None)
            }
            other => Err(unexpected(InputCode::RequestStep, &other)),
        }
    }

    /// Packet ASYNC-1. Asks for the step after the one in flight. `None`
    /// means none was planned ahead (see the module documentation); the
    /// caller asks with [`Self::next_step`] once the step in flight is done.
    pub fn next_step_ahead(&mut self) -> Result<Option<StepPlan>, Refusal> {
        match self.apply(InputEvent::RequestStepAhead) {
            Output::Refused(r) => Err(r),
            Output::Plan { plan, finished } => {
                self.stray.extend(finished);
                Ok(Some(plan))
            }
            Output::NoPlan { finished, .. } => {
                self.stray.extend(finished);
                Ok(None)
            }
            other => Err(unexpected(InputCode::RequestStepAhead, &other)),
        }
    }

    /// Applies the engine's result for the step in flight.
    pub fn complete_step(&mut self, result: StepResult) -> Result<Vec<Completion>, Refusal> {
        match self.apply(InputEvent::StepResult(result)) {
            Output::Refused(r) => Err(r),
            Output::Stepped { finished } => Ok(finished),
            other => Err(unexpected(InputCode::StepResult, &other)),
        }
    }

    /// Fails the step in flight as a whole.
    pub fn fail_step(&mut self, plan_id: u64, status: i32) -> Result<Vec<Completion>, Refusal> {
        match self.apply(InputEvent::StepFailed { plan_id, status }) {
            Output::Refused(r) => Err(r),
            Output::StepFailed { finished } => Ok(finished),
            other => Err(unexpected(InputCode::StepFailed, &other)),
        }
    }

    /// Stage OFF. Confirms that the evicted checkpoint of `hash` is on disk.
    pub fn spilled(&mut self, hash: BlockHash) -> Result<(), Refusal> {
        match self.apply(InputEvent::Spilled { hash }) {
            Output::Refused(r) => Err(r),
            Output::Spilled => Ok(()),
            other => Err(unexpected(InputCode::Spilled, &other)),
        }
    }

    /// Stage OFF, page runs. Confirms that the evicted page of `hash` is on
    /// disk.
    pub fn page_spilled(&mut self, hash: BlockHash) -> Result<(), Refusal> {
        match self.apply(InputEvent::PageSpilled { hash }) {
            Output::Refused(r) => Err(r),
            Output::PageSpilled => Ok(()),
            other => Err(unexpected(InputCode::PageSpilled, &other)),
        }
    }

    /// Packet MEM-2. The folder of restore points may hold `bytes`.
    pub fn disk_budget(
        &mut self,
        bytes: u64,
        page_bytes: u64,
        snapshot_bytes: u64,
    ) -> Result<(), Refusal> {
        match self.apply(InputEvent::DiskBudget {
            bytes,
            page_bytes,
            snapshot_bytes,
        }) {
            Output::Refused(r) => Err(r),
            Output::DiskBudget => Ok(()),
            other => Err(unexpected(InputCode::DiskBudget, &other)),
        }
    }

    /// Adopts a restored block. Returns the hash, the page the caller must
    /// fill, and the snapshot slot to fill when one was asked for.
    pub fn adopt_block(
        &mut self,
        parent: Option<BlockHash>,
        tokens: &[u32],
        salt: &[u8],
        with_snapshot: bool,
    ) -> Result<(BlockHash, PageRef, Option<SnapRef>), Refusal> {
        match self.apply(InputEvent::Adopt {
            parent,
            tokens: tokens.to_vec(),
            salt: salt.to_vec(),
            with_snapshot,
        }) {
            Output::Refused(r) => Err(r),
            Output::Adopted {
                hash,
                page,
                snapshot,
            } => Ok((hash, page, snapshot)),
            other => Err(unexpected(InputCode::Adopt, &other)),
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
mod writer_tests;
