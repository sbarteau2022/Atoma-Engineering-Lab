//! The decision points of the scheduler, as a typed interface, the default
//! policy that implements them, the reuse policy of packet SC-1, the lane
//! policy of packet SC-2 and the prefix-depth challenger of packet PB-1.
//!
//! Provenance: the rules are the source's (table below;
//! `sandbox/scheduler/src/rt/scheduler.rs` and `policy.rs` at `e2ef7dc524` of
//! `sbarteau2022/Rust-TS-Tokio-Inference-Engine`, record IR-A-SCHED-01). The
//! `Policy` interface, its closed option sets and the policy digest are
//! written in this repository.
//!
//! Each decision the source's scheduler took with a rule written inline is a
//! method of [`Policy`]: it is given a view of exactly what the rule read, and
//! it answers with a value from a closed set. The core validates the answer
//! (an answer outside the options latches a fault; it is never "repaired"),
//! executes it, and records the decision. A later regulator can therefore
//! choose among enumerated options at each point without touching the core.
//!
//! | Method | Source rule it carries | Source lines (e2ef7dc524) |
//! |---|---|---|
//! | [`Policy::admission`] | head-of-line FCFS: admit the front request iff its first chunk's pages and its snapshots are free after eviction, else hold | `scheduler.rs:1130-1135` |
//! | [`Policy::evict`] | `LruPolicy::choose_victims`: oldest access first, ties by page index; a hashed page is asked for a host tier | `policy.rs:100-115`, `scheduler.rs:825` |
//! | [`Policy::take`] | decode takes 1 token; prefill takes `min(pending, chunk, budget)`, trimmed to the last page boundary on a recurrent model with a prefix cache | `scheduler.rs:1256-1297` |
//! | [`Policy::preempt`] | recompute preemption of the most recently admitted other sequence | `scheduler.rs:1303` |
//! | [`Policy::shrink`] | none in the source: added by packet SC-1; the default never shrinks | |
//!
//! The second policy, [`FcfsReuse`] (`fcfs-reuse`, version 3, packets SC-1, SC-1b and SC-1c,
//! `evidence/review/sched-concurrency-r22.txt` D3), is written in this
//! repository; its rules text ([`REUSE_RULES`]) states every rule:
//!
//! | Method | Rule |
//! |---|---|
//! | [`Policy::admission`], [`Policy::take`] | the default's |
//! | [`Policy::evict`] | lowest predicted reuse first ([`reuse_probability`], Laplace's rule over hits and age; exact ratios), ties by LRU, then page index |
//! | [`Policy::shrink`] | a prefill short of pages after eviction takes the most tokens that fit instead of preempting |
//! | [`Policy::preempt`] | lowest [`expected_loss`] among the unprotected ([`protected`], [`PROTECT_STEPS`]), ties to the latest admitted |
//!
//! The order of moves when a sequence needs pages is: evict cached pages,
//! then shrink, then preempt. Packet SC-1b: the core settles every eviction
//! (its block cached again, or `page_count` later evictions past it),
//! counts it in [`ReuseCalibration`], and reports it through
//! [`Policy::settled`]; the regulated policy of `om-drive` scores it in the
//! regulator's ledger. On the SC-1b stand-in trace version 2's calibrated
//! order ([`calibrated_probability`] over the cells, kept as
//! `FcfsReuse::rank_cells`) lost to its own reverse and to Laplace's rule
//! alone (`om-drive` `tests/sc1b_eviction.rs`), so version 3 ranks by
//! Laplace again. Packet SC-1c: each settled eviction carries both
//! predictions (Laplace's and the cells'), and which one prices an
//! eviction is the regulator's choice, by accumulated surprise.
//!
//! The third policy, [`FcfsLane`] (`fcfs-lane`, version 2, packet SC-2,
//! the same report's D4; version 2 is packet SC-2b), is `fcfs-reuse` with the admission and victim
//! rules below; its rules text is [`LANE_OWN_RULES`] followed by the whole
//! of [`REUSE_RULES`], so a change to `fcfs-reuse` changes its digest:
//!
//! | Method | Rule | Frontier |
//! |---|---|---|
//! | [`Policy::admission_order`] | the barrier alone (the first waiting request overtaken [`OVERTAKE_LIMIT`] = 8 times or more), else the waiting requests by (class rank, queue position), the first [`SKIP_AHEAD_WINDOW`] = 4 | bounded skip-ahead and quotas (LIT-A-SCHED-27, -44); the overtake bound is JustFit's (-44) |
//! | [`Policy::admission`] | the default's fit rule, asked for each request of the order; a hold moves on to the next; version 2: while any sequence runs, a request put back by a preemption is held until its whole recompute fits (`prompt_pages`) | |
//! | [`Policy::preempt`] | re-admission guard: a grower preempted before, fewer than [`PROTECT_STEPS`] steps since re-admission, preempts nobody while the step holds another sequence; else the highest class rank present, then `fcfs-reuse`'s rule; version 2: a victim of the grower's own class whose [`expected_loss`] exceeds the grower's is not taken while the step holds another sequence (the grower waits instead) | two classes, interactive over background (LIT-A-SCHED-46) |
//! | [`Policy::take_order`] (v2) | the running sequences by (class rank, admission order) | class order inside a step |
//! | [`Policy::admission_preempt`] (v2) | a running sequence of a less urgent class than the waiting request, not [`protected`] and preempted fewer than [`OVERTAKE_LIMIT`] times: the least urgent class present, then the lowest [`expected_loss`], ties to the latest admitted | the overtake bound again (LIT-A-SCHED-44) as the starvation bound |
//! | [`Policy::evict`], [`Policy::take`], [`Policy::shrink`] | `fcfs-reuse`'s | |
//!
//! Why the guard and not "hold a re-admission until its first chunk fits
//! without preempting": the core admits no request whose first chunk does
//! not fit, so that rule changes nothing at admission; P1's preemptions
//! come from the later chunks of a recompute, which the guard reaches. It
//! is the anti-thrash protection's predicate and window, applied to the
//! grower instead of the victim, with the same escape (an empty step may
//! still preempt, so the core cannot stall on it). The class quota is the
//! overtake bound: a background request is overtaken by at most 8
//! admissions of any class, then nothing behind it is admitted before it.
//!
//! Packet PB-1 adds [`FcfsPrefixDepth`] (`fcfs-prefix-depth`, version 1),
//! the challenger of PR-SCHED-4 (ONE_MIND.md §6): `fcfs-reuse` with one
//! rule replaced, ablated against `fcfs-reuse` itself:
//!
//! | Method | Rule |
//! |---|---|
//! | [`Policy::evict`] | lowest [`prefix_value`] first: Laplace's ratio times `prefix_depth + 1`, exact ratios; ties by LRU, then page index |
//! | every other method | `fcfs-reuse`'s |
//!
//! Its rules text is [`PREFIX_DEPTH_RULES`] followed by the whole of
//! [`REUSE_RULES`] ([`prefix_depth_rules`]). It is off unless a run names
//! it, and nothing measures it before PR-SCHED-4 is frozen.
//!
//! Packet SC-4 adds [`Policy::width`], answered by no policy of this crate
//! (default `None`: `max_running`, so every decision head above is
//! unchanged). An answer caps the running set and the rows of a step; a
//! lowered width preempts nobody. The core shows it only what the input
//! log holds: each measured step's `encode_ns` over its rows
//! ([`WidthObservation`], at most 8 kept between asks, oldest dropped) and
//! their means by rows ([`WidthCost`]). `om-drive`'s `fcfs-lane+width`
//! answers it with SV-8's selection controller.
//!
//! Fixed structure, not a decision point: decode sequences are considered
//! before prefill sequences, each in the take order ([`Policy::take_order`],
//! admission order by default; the step-ahead decode plan keeps admission
//! order); the waiting queue is
//! FIFO with preempted requests in front; leaf-first eviction restricts the
//! candidates; the budget is flat (one unit per query token).
//!
//! # Identity
//!
//! A policy has a name and a version and states its rules in words
//! ([`Policy::rules`]). [`policy_digest`] hashes the three, and the draft
//! rule of a policy that drafts ([`Policy::draft_rules`]); that digest is in
//! every input and decision receipt, so a log names the rules it was made
//! under, and a replay under other rules is refused.
//!
//! # Purity
//!
//! A policy takes `&self`. It must be a pure function of the view it is
//! given: no clock, no randomness, no state of its own. The replay test of
//! this crate cannot prove that for a policy it has not seen; it is a rule of
//! the interface, and the three policies here keep it.

use crate::abi::PageRef;
use crate::pages::BlockHash;
use om_ir::digest::Digest32;
use sha2::{Digest, Sha256};

/// A policy's name and version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolicyId {
    pub name: &'static str,
    pub version: u32,
}

/// What the scheduler knows about one eviction candidate: a cached block with
/// no live reference and no cached child.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageMeta {
    pub page: PageRef,
    /// The chain hash of the block the page holds.
    pub hash: BlockHash,
    /// The scheduler's logical access counter at the last access.
    pub last_access: u64,
    /// Prefix-cache hits on this page.
    pub hits: u64,
    /// Block position within its prefix (0 = first block).
    pub prefix_depth: u32,
}

/// Where an evicted page goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// Spill to a host slot. This core has no host tier: the request is
    /// recorded as made and as not honoured, and the page is freed. (Under
    /// `spill_snapshots` an evicted page may still be copied to disk, whatever
    /// the placement says.)
    Host,
    /// Free outright.
    Drop,
}

/// Admission of the front waiting request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admission {
    Admit,
    /// Hold the front request, and every request behind it.
    Hold,
}

/// What the admission rule reads. Evictions to make room have already been
/// tried when the policy is asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionView {
    pub request: u64,
    /// Pages the front request's first chunk needs beyond its cache hit, plus
    /// the pages that requests admitted earlier in this pass still draw at
    /// their first step.
    pub pages_needed: u32,
    pub pages_free: u32,
    pub snapshots_needed: u32,
    pub snapshots_free: u32,
    /// Prompt tokens served from the prefix cache.
    pub hit_tokens: u32,
    pub running: u32,
    pub max_running: u32,
    /// Packet SC-2. The rank of the request's lane class
    /// ([`om_ir::lane::LaneClass::rank`], 0 = interactive, 1 = background).
    pub class: u8,
    /// Packet SC-2. The request's index in the waiting queue (0 = front).
    pub position: u32,
    /// Packet SC-2. The request was put back by a preemption.
    pub requeued: bool,
    /// Packet SC-2b. Pages its whole prompt needs beyond its cache hit (for
    /// a request put back by a preemption, its whole recompute), plus the
    /// pages that requests admitted earlier in this pass still draw at
    /// their first step, as `pages_needed` counts them.
    pub prompt_pages: u32,
}

/// Packet SC-2. One waiting request as the admission order reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaitingEntry {
    pub request: u64,
    /// The rank of its lane class (0 = interactive, 1 = background).
    pub class: u8,
    /// It was put back by a preemption.
    pub requeued: bool,
    /// How many requests behind it in the queue were admitted while it
    /// waited (the overtake count; kept by the core from its inputs only).
    pub overtaken: u32,
}

/// Packet SC-2. What the admission order reads: the waiting queue, front
/// first (index = queue position).
#[derive(Clone, Copy, Debug)]
pub struct WaitingView<'a> {
    pub waiting: &'a [WaitingEntry],
    pub running: u32,
    pub max_running: u32,
}

/// Packet SC-2b. One running sequence as the take order reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TakeEntry {
    pub seq_id: u64,
    /// The rank of its lane class (0 = interactive, 1 = background).
    pub class: u8,
}

/// Packet SC-2b. What the take order reads: the running sequences, in
/// admission order (index = position in that order).
#[derive(Clone, Copy, Debug)]
pub struct TakeOrderView<'a> {
    pub running: &'a [TakeEntry],
}

/// Packet SC-2b. What the admission-preemption rule reads: a waiting request
/// the admission order named that cannot be admitted now (no running slot
/// is free, or it was held), and the running sequences it could displace.
#[derive(Clone, Copy, Debug)]
pub struct AdmissionPreemptView<'a> {
    pub waiting: WaitingEntry,
    /// Every running sequence, in admission order.
    pub candidates: &'a [RunView],
    /// A running slot is free (the request was held for pages or snapshots).
    pub slot_free: bool,
}

/// Packet SC-4. One measured step, as the width rule reads it: the width in
/// force when the step was planned, the rows it held, and the executor's
/// `encode_ns` for it (from the logged step result) divided by its rows,
/// rounded down, at least 1. A step whose `encode_ns` is 0 is no
/// measurement and gives none. Only a decode step ([`RowKind::Decode`]) is
/// read (packet INT-7): the width is the rows of a decode step, and a prompt
/// chunk or a verify pass costs another amount per row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WidthObservation {
    pub plan_width: u32,
    pub rows: u32,
    pub ns_per_row: u64,
}

/// Packet SC-4. The cost table E(n) at one row count: the steps measured at
/// it and the mean of their `ns_per_row`, rounded down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WidthCost {
    pub rows: u32,
    pub count: u64,
    pub mean_ns_per_row: u64,
}

/// Packet INT-7. What a step's rows are, read from its plan and from
/// nothing else. A prompt chunk, a decode token and a verify pass cost
/// differently per row, so a measured step is filed under its kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RowKind {
    /// Every sequence of the step holds one query token and no draft.
    Decode,
    /// Some sequence holds more than one query token (a prompt chunk).
    Prompt,
    /// A sequence holds drafts after its query token. The core drafts only
    /// for a step of one sequence, so these are rows of one sequence.
    Verify,
}

impl RowKind {
    /// The kind of a plan whose sequences hold `query_lens` query tokens and,
    /// together, `drafts` drafts.
    pub fn of(query_lens: impl IntoIterator<Item = u32>, drafts: u32) -> RowKind {
        if drafts > 0 {
            RowKind::Verify
        } else if query_lens.into_iter().all(|q| q == 1) {
            RowKind::Decode
        } else {
            RowKind::Prompt
        }
    }

    /// The rows a step of this kind is filed under: the query token and the
    /// drafts of a verify pass, the sequences of any other step.
    pub fn rows(self, sequences: u32, drafts: u32) -> u32 {
        match self {
            RowKind::Verify => sequences + drafts,
            RowKind::Decode | RowKind::Prompt => sequences,
        }
    }
}

/// Packet INT-7. The measured steps of one kind at one row count: how many,
/// and the mean of their `encode_ns` over rows, rounded down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowCost {
    pub kind: RowKind,
    pub rows: u32,
    pub count: u64,
    pub mean_ns_per_row: u64,
}

/// Packet SC-4. What the width rule reads. Every number is a function of
/// the input log: no clock is read by the core.
#[derive(Clone, Copy, Debug)]
pub struct WidthView<'a> {
    pub max_running: u32,
    pub running: u32,
    pub waiting: u32,
    /// The cost table so far, by row count, rows with no measurement left
    /// out.
    pub table: &'a [WidthCost],
    /// The steps measured since the width was last asked, oldest first.
    pub observed: &'a [WidthObservation],
}

/// What the eviction rule reads.
#[derive(Clone, Copy, Debug)]
pub struct EvictionView<'a> {
    /// Pages still wanted.
    pub need: u32,
    /// Cached leaf blocks with refcount 0, in `(index, generation)` order.
    pub candidates: &'a [PageMeta],
    /// Packet SC-1. The scheduler's logical access counter now (the counter
    /// each candidate's `last_access` was read from; not a clock). A
    /// candidate's age is `now - last_access`.
    pub now: u64,
    /// Packet SC-1. Tokens a page holds.
    pub page_tokens: u32,
    /// Packet SC-1b. The calibration counts of settled evictions, read by
    /// [`calibrated_probability`]. Derived by the core from its inputs only,
    /// so a replay rebuilds it exactly; the policy reads it and stays pure.
    pub calibration: &'a ReuseCalibration,
    /// Packet SC-2. The class rank of the request the pages are wanted for.
    pub class: u8,
}

/// One chosen eviction: an index into the candidates and where the page goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Victim {
    pub candidate: usize,
    pub placement: Placement,
}

/// Which phase of a step a sequence is considered in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// One token pending.
    Decode,
    /// More than one token pending.
    Prefill,
}

/// What the batching rule reads for one sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeqView {
    pub seq_id: u64,
    pub phase: Phase,
    /// Tokens not yet computed.
    pub pending: u32,
    /// Tokens already computed (the context length).
    pub computed: u32,
    pub page_tokens: u32,
    pub prefill_chunk: u32,
    pub recurrent: bool,
    /// A recurrent model with a prefix cache: chunks end on page boundaries.
    pub align: bool,
    /// Query tokens the step can still take.
    pub budget_left: u64,
    /// This is the first sequence of the step.
    pub first: bool,
    /// Under the typed-DAG prefix index (packet DAG-2), a prefill runs whole
    /// planned chunks: the only query the core accepts is this one (the ids
    /// up to the next cut of the request's chunk plan), or a skip. The core
    /// skips it, as over budget, when it does not fit. `None` otherwise.
    pub cut: Option<u32>,
}

/// The batching answer for one sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Take {
    /// Take this many query tokens, at least 1 and at most `pending`.
    Query(u32),
    /// Leave the sequence out of this step.
    Skip,
}

/// One preemption candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunView {
    pub seq_id: u64,
    pub pages_held: u32,
    pub generated: u32,
    /// How often this request has been preempted before (the thrash count).
    pub times_preempted: u32,
    /// Packet SC-1. Tokens whose K/V the sequence has computed: what a
    /// recompute preemption throws away (an upper bound on the recompute
    /// when a prefix cache may serve part of it back).
    pub computed: u32,
    /// Packet SC-1. Steps the sequence has completed since it was last
    /// admitted. With `times_preempted > 0`, the steps since its last
    /// re-admission.
    pub steps: u32,
    /// Packet SC-2. The rank of the sequence's lane class (0 = interactive,
    /// 1 = background; higher is less urgent).
    pub class: u8,
}

/// What the preemption rule reads.
#[derive(Clone, Copy, Debug)]
pub struct PreemptView<'a> {
    /// The sequence that needs pages.
    pub growing: u64,
    /// Every other running sequence, in admission order.
    pub candidates: &'a [RunView],
    /// Packet SC-2. The sequence that needs pages, as a candidate would be
    /// described (`grower.seq_id == growing`).
    pub grower: RunView,
    /// Packet SC-2. No sequence is in the step yet: if the grower takes
    /// nothing, the step may hold nothing.
    pub step_empty: bool,
}

/// Packet SC-1. What the shrink rule reads: a prefill that wants `asked`
/// query tokens and, after eviction, is short of pages for them. The core
/// asks only for a prefill of a model without recurrent layers and without
/// a planned chunk (`SeqView::cut`), and only when `fits >= 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShrinkView {
    pub seq_id: u64,
    /// The take the policy answered for this step.
    pub asked: u32,
    /// The most query tokens, below `asked`, whose pages the free pages and
    /// the pages the sequence holds cover now.
    pub fits: u32,
    /// Tokens not yet computed.
    pub pending: u32,
}

/// What the draft rule reads for the one decode sequence of a step (packet
/// B1-LANE). The core asks only when the step holds exactly one sequence, a
/// decode of one query token after a context, with greedy sampling: the only
/// shape whose verify is exact on every engine this core drives (U-1).
#[derive(Clone, Copy, Debug)]
pub struct DraftView<'a> {
    pub seq_id: u64,
    /// Every token the sequence holds: the prompt, then what was generated.
    /// The last one is the query token of this step.
    pub tokens: &'a [u32],
    /// The chain hashes (`BlockManager::chain_hash`, salted with `salt`) of
    /// the full pages of `tokens` the core has accounted: the first
    /// `chain.len() * page_tokens` tokens. A draft rule that binds its draft
    /// to the prefix hashes on from the last entry instead of from the start.
    pub chain: &'a [BlockHash],
    /// The request's cache salt (what else changes the K/V of a prefix).
    pub salt: &'a [u8],
    /// The request's stop tokens. A draft holding one is refused
    /// (`DraftAnswer`), so a draft rule cuts its draft before the first.
    pub stop_tokens: &'a [u32],
    pub page_tokens: u32,
    /// Steps the sequence has completed.
    pub steps: u32,
    /// At most this many drafts: the ABI maximum, what the request may still
    /// generate after the step's own token, and what the free pages hold.
    pub cap: u32,
}

/// The decision points. See the module documentation.
pub trait Policy {
    /// Name and version.
    fn id(&self) -> PolicyId;

    /// The rules, in words. Hashed into the policy digest, so a change of
    /// rule is a change of digest.
    fn rules(&self) -> &'static str;

    /// Admit or hold one waiting request: the front one, or under an
    /// admission order ([`Policy::admission_order`]) the one the order names.
    fn admission(&self, view: &AdmissionView) -> Admission;

    /// Packet SC-2. The waiting requests to consider for admission, as
    /// indices into `view.waiting`, in the order to consider them; at most
    /// [`MAX_ADMISSION_WINDOW`], distinct, each in range, else the core
    /// faults. A request the admission rule holds does not stop the pass:
    /// the next in the order is asked, and after every admission the order
    /// is asked again. `None` (the default) is head-of-line FCFS: only the
    /// front is asked and a hold ends the pass, and the digest of a policy
    /// that answers `None` is not changed by this method.
    fn admission_order(&self, _view: &WaitingView<'_>) -> Option<Vec<usize>> {
        None
    }

    /// Packet SC-2b. The order in which the running sequences are offered
    /// the step's token budget, as a permutation of the indices of
    /// `view.running`; asked once per phase of a step (decodes, then
    /// prefills, as before), and the core faults on anything but a
    /// permutation. `None` (the default) is admission order, and the digest
    /// of a policy that answers `None` is not changed by this method.
    fn take_order(&self, _view: &TakeOrderView<'_>) -> Option<Vec<usize>> {
        None
    }

    /// Packet SC-2b. A waiting request named by the admission order cannot
    /// be admitted now: preempt one running sequence for it (an index into
    /// `view.candidates`, which the core preempts by recompute and then asks
    /// admission again), or `None`. Asked only under a policy with an
    /// admission order. The default answers `None`, and the digest of a
    /// policy that answers `None` is not changed by this method.
    fn admission_preempt(&self, _view: &AdmissionPreemptView<'_>) -> Option<usize> {
        None
    }

    /// Packet SC-4. How many sequences may run, and be in one step, until it
    /// is asked again: from 1 to `view.max_running`; asked once per
    /// `RequestStep`, before admission. Admission stops at the width, and a
    /// step holds at most `min(max_seqs_per_step, width)` sequences; a
    /// lowered width preempts nobody. The core faults on an answer outside
    /// `1..=max_running`. `None` (the default) is `max_running`, and the
    /// digest of a policy that answers `None` is not changed by this method.
    fn width(&self, _view: &WidthView<'_>) -> Option<u32> {
        None
    }

    /// Choose eviction victims among the candidates, in eviction order, at
    /// most `need` of them.
    fn evict(&self, view: &EvictionView<'_>) -> Vec<Victim>;

    /// Choose how many query tokens one sequence takes in this step.
    fn take(&self, view: &SeqView) -> Take;

    /// Choose the sequence to preempt: an index into the candidates, or `None`
    /// to preempt nobody.
    fn preempt(&self, view: &PreemptView<'_>) -> Option<usize>;

    /// Packet SC-1. A prefill is short of pages after eviction: take a
    /// smaller piece that fits (`Some(q)`, `1 <= q <= view.fits`) instead of
    /// preempting, or `None` to go on to preemption. The core refuses any
    /// other answer. A policy that never shrinks (the default) answers
    /// `None`, and its digest is the one it had before this method existed.
    fn shrink(&self, _view: &ShrinkView) -> Option<u32> {
        None
    }

    /// Packet SC-1b. The core reports the settled outcome of one eviction:
    /// the block's window closed (it was not asked again) or it was asked
    /// again inside it. The answer is nothing and the core does not read the
    /// policy afterwards; a policy that keeps a ledger outside the core (the
    /// regulated policy of `om-drive`) records it there. The default does
    /// nothing, and the digest of a policy is not changed by this method.
    fn settled(&self, _outcome: &Settled) {}

    /// The draft rule, in words, or `None` for a policy that never drafts.
    /// When `Some`, it is hashed into the policy digest (packet B1-LANE), so
    /// a log made with drafts names a policy that drafts.
    fn draft_rules(&self) -> Option<String> {
        None
    }

    /// Draft tokens to verify after the step's query token: at most
    /// `view.cap`, each below the vocabulary and none a stop token of the
    /// request. Asked only when [`Policy::draft_rules`] is `Some`. A policy
    /// that does not draft never answers anything but no drafts.
    fn draft(&self, _view: &DraftView<'_>) -> Vec<u32> {
        Vec::new()
    }
}

/// The digest of a policy: SHA-256 of `"om-sched-policy-v1"`, 0x00, the name,
/// 0x00, the version as `u32` little endian, 0x00, the rules text; for a
/// policy with a draft rule, then 0x00, `"drafts"`, 0x00, the draft rule text.
pub fn policy_digest(policy: &dyn Policy) -> Digest32 {
    let id = policy.id();
    policy_digest_of(
        id.name,
        id.version,
        policy.rules(),
        policy.draft_rules().as_deref(),
    )
}

/// [`policy_digest`] from the four things it hashes, for a reader that must
/// name a policy's digest without holding the policy (a replay that reads
/// which policy a record was made under).
pub fn policy_digest_of(name: &str, version: u32, rules: &str, drafts: Option<&str>) -> Digest32 {
    let mut h = Sha256::new();
    h.update(b"om-sched-policy-v1");
    h.update([0u8]);
    h.update(name.as_bytes());
    h.update([0u8]);
    h.update(version.to_le_bytes());
    h.update([0u8]);
    h.update(rules.as_bytes());
    if let Some(drafts) = drafts {
        // Only a drafting policy adds these bytes: every other policy's
        // digest is the one it had before drafts existed.
        h.update([0u8]);
        h.update(b"drafts");
        h.update([0u8]);
        h.update(drafts.as_bytes());
    }
    Digest32(h.finalize().into())
}

/// The source scheduler's rules: FCFS head-of-line admission, lazy page
/// assignment, LRU eviction of leaf blocks, decode before prefill, and
/// recompute preemption of the most recently admitted sequence. Version 1.
#[derive(Clone, Copy, Debug, Default)]
pub struct FcfsLazyLru;

/// The name of the default policy.
pub const DEFAULT_POLICY_NAME: &str = "fcfs-lazy-lru";
/// The version of the default policy.
pub const DEFAULT_POLICY_VERSION: u32 = 1;

const DEFAULT_RULES: &str = "\
admission: admit the front waiting request iff pages_free >= pages_needed and snapshots_free >= snapshots_needed after eviction, else hold it and everything behind it; \
evict: least recently used first, ties by page index, a hashed page asked for a host tier; \
take: decode takes 1 token, prefill takes min(pending, chunk, budget left) where chunk is page_tokens on a recurrent model, and on a recurrent model with a prefix cache a chunk is trimmed to the last page boundary it crosses, the first sequence of a step takes at least 1 token whatever the budget; under the typed-DAG prefix index prefill takes the planned chunk the core names, never trimmed, and the core skips it when it does not fit; \
preempt: the most recently admitted running sequence other than the one that needs pages; \
budget: one unit per query token";

impl Policy for FcfsLazyLru {
    fn id(&self) -> PolicyId {
        PolicyId {
            name: DEFAULT_POLICY_NAME,
            version: DEFAULT_POLICY_VERSION,
        }
    }

    fn rules(&self) -> &'static str {
        DEFAULT_RULES
    }

    /// Source `scheduler.rs:1130-1135`.
    fn admission(&self, view: &AdmissionView) -> Admission {
        if view.pages_free < view.pages_needed || view.snapshots_free < view.snapshots_needed {
            Admission::Hold
        } else {
            Admission::Admit
        }
    }

    /// Source `LruPolicy::choose_victims` (`policy.rs:100-115`): the source
    /// kept its own access table, which always equals the access tick the
    /// scheduler stores in the candidate (both are written at the same ticks),
    /// so the candidate's `last_access` is used and the policy holds no state.
    fn evict(&self, view: &EvictionView<'_>) -> Vec<Victim> {
        let mut ranked: Vec<(usize, &PageMeta)> = view.candidates.iter().enumerate().collect();
        ranked.sort_by(|a, b| {
            a.1.last_access.cmp(&b.1.last_access).then_with(|| {
                (a.1.page.index, a.1.page.generation).cmp(&(b.1.page.index, b.1.page.generation))
            })
        });
        ranked
            .into_iter()
            .take(view.need as usize)
            .map(|(candidate, _)| Victim {
                candidate,
                placement: Placement::Host,
            })
            .collect()
    }

    /// Source `scheduler.rs:1256-1297` with the flat weights (1, 1, 0) that
    /// the source defaults to.
    fn take(&self, view: &SeqView) -> Take {
        if !view.first && view.budget_left < 1 {
            return Take::Skip;
        }
        if view.phase == Phase::Decode {
            return Take::Query(1);
        }
        if let Some(c) = view.cut {
            // A planned chunk is not trimmed by the budget: the state at a
            // cut must not depend on load (§3.5.2, finding b of the DAG-1
            // review). The core skips a chunk that does not fit what is left
            // (recorded as over budget); the first of a step always fits.
            // The core refuses any other answer; DEFAULT_RULES states the
            // rule (outside review of DAG-2a, N3).
            return Take::Query(c);
        }
        let avail = if view.first {
            view.budget_left.max(1)
        } else {
            view.budget_left
        };
        let max_q = u32::try_from(avail).unwrap_or(u32::MAX);
        let chunk = if view.recurrent {
            view.page_tokens
        } else {
            view.prefill_chunk
        };
        let mut q = view.pending.min(chunk).min(max_q);
        if view.align && view.page_tokens > 0 {
            let end = view.computed + q;
            let aligned = end - end % view.page_tokens;
            if aligned > view.computed && aligned < end {
                q = aligned - view.computed;
            }
        }
        Take::Query(q)
    }

    /// Source `scheduler.rs:1303`: the last running sequence that is not the
    /// one being grown.
    fn preempt(&self, view: &PreemptView<'_>) -> Option<usize> {
        view.candidates.len().checked_sub(1)
    }
}

// ------------------------------------------------------- packet SC-1: reuse

/// Packet SC-1. A probability as an exact ratio of two integers,
/// `num / den`, `den > 0`. Compared exactly ([`Ratio::cmp_exact`]), never as a
/// float.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ratio {
    pub num: u128,
    pub den: u128,
}

impl Ratio {
    /// The exact order of two ratios, by Euclid's continued-fraction
    /// comparison (integer parts, then the reciprocals of the remainders,
    /// with the order flipped), so no product can overflow.
    pub fn cmp_exact(&self, other: &Ratio) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        let (mut an, mut ad, mut bn, mut bd) = (self.num, self.den, other.num, other.den);
        loop {
            let (qa, qb) = (an / ad, bn / bd);
            if qa != qb {
                return qa.cmp(&qb);
            }
            let (ra, rb) = (an % ad, bn % bd);
            match (ra == 0, rb == 0) {
                (true, true) => return Ordering::Equal,
                (true, false) => return Ordering::Less,
                (false, true) => return Ordering::Greater,
                // ra/ad against rb/bd is bd/rb against ad/ra.
                (false, false) => (an, ad, bn, bd) = (bd, rb, ad, ra),
            }
        }
    }
}

/// Packet SC-1. The predicted probability that a cached page is reused,
/// from what the eviction view holds, as an exact ratio:
///
/// `P(reuse) = (hits + 1) / (hits + age + 2)`, `age = now - last_access`.
///
/// This is Laplace's rule of succession (`(s + 1) / (n + 2)` after `s`
/// successes in `n` trials) with each access of the scheduler's logical
/// counter since the page's last use counted as a trial the page was not
/// reused in, and each prefix hit as a trial it was. It is in the
/// frequency-recency family of LRFU (Lee et al., "LRFU: a spectrum of
/// policies that subsumes the least recently used and least frequently used
/// policies", IEEE Trans. Computers 50(12), 2001) and LRU-K (O'Neil, O'Neil
/// and Weikum, SIGMOD 1993): at equal hits an older page is less likely to
/// be reused (LRU's order), at equal age a page hit more often is more
/// likely (LFU's order). It is not LRFU's combined recency-frequency value
/// nor LRU-K's K-th reference time: both need every reference time, and the
/// view holds only the count and the last one. The trials it counts are
/// those since the last use, not the page's whole life (the core keeps no
/// more), so it overstates P for a page that went unused for long before
/// its last hit. `prefix_depth` is not read: leaf-first eviction already
/// takes a block's children before it, and no measurement here says how
/// depth moves reuse. No float, no learned weight, no clock.
pub fn reuse_probability(meta: &PageMeta, now: u64) -> Ratio {
    let hits = u128::from(meta.hits);
    let age = u128::from(now.saturating_sub(meta.last_access));
    Ratio {
        num: hits + 1,
        den: hits + age + 2,
    }
}

/// Packet SC-1b. The log2 bucket of a count: its bit length, so 0 is
/// bucket 0, 1 is bucket 1, 2..=3 is bucket 2, 4..=7 is bucket 3, and
/// `u64::MAX` is bucket 64.
pub fn log2_bucket(x: u64) -> u8 {
    (64 - x.leading_zeros()) as u8
}

/// Packet SC-1b. The calibration cell of a candidate: the log2 buckets of
/// its prefix hits and of its age (`now - last_access`).
pub fn buckets_of(meta: &PageMeta, now: u64) -> (u8, u8) {
    (
        log2_bucket(meta.hits),
        log2_bucket(now.saturating_sub(meta.last_access)),
    )
}

/// Packet SC-1b. The counts of one calibration cell: settled evictions of
/// blocks in the cell, and how many of them were asked again inside their
/// window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cell {
    /// Evictions whose outcome is settled: the block was asked again, or
    /// its window closed. An eviction whose window is still open is not
    /// counted.
    pub evicted: u64,
    /// Of those, the ones asked again inside the window.
    pub reasked: u64,
}

/// Packet SC-1b. Calibration counts by (hits bucket, age bucket), built by
/// the core from the evictions it settles ([`Settled`]). The window of an
/// eviction is the core's memory of evicted blocks: it closes when
/// `page_count` later evictions have pushed the block out of that memory.
/// Integers only; derived from the inputs only, so a replay rebuilds it
/// byte for byte. At most 65 x 65 cells.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReuseCalibration {
    cells: std::collections::BTreeMap<(u8, u8), Cell>,
}

impl ReuseCalibration {
    pub fn new() -> ReuseCalibration {
        ReuseCalibration::default()
    }

    /// The counts of one cell, `None` when nothing in it has settled.
    pub fn cell(&self, buckets: (u8, u8)) -> Option<Cell> {
        self.cells.get(&buckets).copied()
    }

    /// Every non-empty cell, in bucket order.
    pub fn cells(&self) -> impl Iterator<Item = ((u8, u8), Cell)> + '_ {
        self.cells.iter().map(|(k, c)| (*k, *c))
    }

    /// Counts one settled eviction of a block from cell `buckets`.
    pub fn settle(&mut self, buckets: (u8, u8), reasked: bool) {
        let c = self.cells.entry(buckets).or_default();
        c.evicted += 1;
        if reasked {
            c.reasked += 1;
        }
    }
}

/// Packet SC-1b. The settled outcome of one eviction, as the core reports
/// it to [`Policy::settled`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settled {
    /// The block's chain hash.
    pub hash: BlockHash,
    /// Its calibration cell when it was evicted.
    pub buckets: (u8, u8),
    /// [`calibrated_probability`] of the block when it was evicted, read
    /// from the counts settled before it.
    pub predicted: Ratio,
    /// Packet SC-1c. [`reuse_probability`] (Laplace's rule) of the block
    /// when it was evicted.
    pub laplace: Ratio,
    /// Whether it was asked again inside its window.
    pub asked_again: bool,
}

/// Packet SC-1b. The learned estimate of the probability that a candidate
/// is asked again inside its window: with `(e, r)` the counts of the
/// candidate's cell ([`buckets_of`]), `(r + 1) / (e + 2)`; when the cell
/// has no settled eviction, Laplace's rule of [`reuse_probability`]. An
/// exact ratio of integers.
pub fn calibrated_probability(cal: &ReuseCalibration, meta: &PageMeta, now: u64) -> Ratio {
    match cal.cell(buckets_of(meta, now)) {
        Some(c) if c.evicted > 0 => Ratio {
            num: u128::from(c.reasked) + 1,
            den: u128::from(c.evicted) + 2,
        },
        _ => reuse_probability(meta, now),
    }
}

/// Packet SC-1. The expected loss of preempting a running sequence: the
/// tokens it would recompute times one more than the times it has been
/// preempted (`computed * (times_preempted + 1)`), so a sequence thrown
/// out before costs more to throw out again.
pub fn expected_loss(run: &RunView) -> u64 {
    u64::from(run.computed) * (u64::from(run.times_preempted) + 1)
}

/// Packet SC-1. Steps after a re-admission during which a sequence that was
/// preempted before is not chosen again, unless every candidate is
/// protected. A stated constant: set before the policy was run on any
/// trace and not fitted to one (the R22 report forbids tuning it on P1's);
/// the freezer of PR-SCHED-3 settles it.
pub const PROTECT_STEPS: u32 = 8;

/// Packet SC-1. Whether `run` is protected from preemption: it was
/// preempted before and has completed fewer than [`PROTECT_STEPS`] steps
/// since its last admission.
pub fn protected(run: &RunView) -> bool {
    run.times_preempted > 0 && run.steps < PROTECT_STEPS
}

/// Packet SC-1. The second policy: `fcfs-lazy-lru` with the victims chosen
/// by predicted reuse and expected loss, and a shrink before a preemption.
/// Version 3 ([`REUSE_POLICY_VERSION`]): the predicted reuse is Laplace's
/// rule; version 2's calibrated order is kept as [`FcfsReuse::rank_cells`].
/// The default policy is not changed and keeps its digest.
#[derive(Clone, Copy, Debug, Default)]
pub struct FcfsReuse;

/// The name of the reuse policy.
pub const REUSE_POLICY_NAME: &str = "fcfs-reuse";
/// The version of the reuse policy. Version 3 (packet SC-1c) ranks by
/// Laplace's rule again, as version 1 did; version 2 (packet SC-1b) ranked
/// by the calibrated cells, which lost to Laplace's rule on the SC-1b
/// stand-in trace. The choice between the two predictors is the
/// regulator's (model selection by surprise, `om-drive`).
pub const REUSE_POLICY_VERSION: u32 = 3;

/// The rules of [`FcfsReuse`]. Every constant the code reads is stated.
pub const REUSE_RULES: &str = "\
admission: admit the front waiting request iff pages_free >= pages_needed and snapshots_free >= snapshots_needed after eviction, else hold it and everything behind it; \
evict: lowest predicted reuse first, where the predicted reuse of a cached page is the exact ratio (hits + 1) / (hits + age + 2) with age = the scheduler's access counter now minus the page's last access, compared exactly as integers; ties by least recently used, then by page index; a hashed page asked for a host tier; \
calibration (read by no rule of this policy, handed to the view for a regulator): counts per cell (bit length of hits, bit length of age) of settled evictions and of those asked again; an eviction settles when its block is cached again (asked again) or when page_count later evictions have passed it (not asked again); every settled eviction is reported with both predictions, Laplace's rule above and the cell's (r + 1) / (e + 2), the rule above when the cell is empty, each read when the block was evicted; \
take: decode takes 1 token, prefill takes min(pending, chunk, budget left) where chunk is page_tokens on a recurrent model, and on a recurrent model with a prefix cache a chunk is trimmed to the last page boundary it crosses, the first sequence of a step takes at least 1 token whatever the budget; under the typed-DAG prefix index prefill takes the planned chunk the core names, never trimmed, and the core skips it when it does not fit; \
shrink: when a prefill of a model without recurrent layers and without a planned chunk is still short of pages after eviction, it takes the most query tokens below its take that the free pages and the pages it holds cover (at least 1), instead of preempting; the order of moves is evict cached pages, then shrink, then preempt; \
preempt: among the running sequences other than the one that needs pages, a sequence preempted before is protected for 8 steps after its re-admission (steps it has completed since it was last admitted below 8); among the unprotected, or among all when every one is protected, the lowest expected loss = computed tokens x (times preempted + 1); ties go to the most recently admitted; \
budget: one unit per query token";

impl FcfsReuse {
    /// The eviction order of version 3: every candidate index, lowest
    /// [`reuse_probability`] first, ties by `last_access`, then by
    /// `(index, generation)`.
    pub fn rank(view: &EvictionView<'_>) -> Vec<usize> {
        Self::rank_by(view, |m| reuse_probability(m, view.now))
    }

    /// Packet SC-1c. Version 2's order: lowest [`calibrated_probability`]
    /// first, the same ties. Offered to a regulator as an option.
    pub fn rank_cells(view: &EvictionView<'_>) -> Vec<usize> {
        Self::rank_by(view, |m| {
            calibrated_probability(view.calibration, m, view.now)
        })
    }

    /// The order of a predictor: lowest probability first, ties by
    /// `last_access`, then by `(index, generation)`.
    pub fn rank_by(view: &EvictionView<'_>, p: impl Fn(&PageMeta) -> Ratio) -> Vec<usize> {
        let mut ranked: Vec<usize> = (0..view.candidates.len()).collect();
        ranked.sort_by(|&a, &b| {
            let (pa, pb) = (&view.candidates[a], &view.candidates[b]);
            p(pa)
                .cmp_exact(&p(pb))
                .then_with(|| pa.last_access.cmp(&pb.last_access))
                .then_with(|| {
                    (pa.page.index, pa.page.generation).cmp(&(pb.page.index, pb.page.generation))
                })
        });
        ranked
    }
}

impl Policy for FcfsReuse {
    fn id(&self) -> PolicyId {
        PolicyId {
            name: REUSE_POLICY_NAME,
            version: REUSE_POLICY_VERSION,
        }
    }

    fn rules(&self) -> &'static str {
        REUSE_RULES
    }

    fn admission(&self, view: &AdmissionView) -> Admission {
        FcfsLazyLru.admission(view)
    }

    fn evict(&self, view: &EvictionView<'_>) -> Vec<Victim> {
        Self::rank(view)
            .into_iter()
            .take(view.need as usize)
            .map(|candidate| Victim {
                candidate,
                placement: Placement::Host,
            })
            .collect()
    }

    fn take(&self, view: &SeqView) -> Take {
        FcfsLazyLru.take(view)
    }

    fn shrink(&self, view: &ShrinkView) -> Option<u32> {
        (view.fits >= 1).then_some(view.fits)
    }

    fn preempt(&self, view: &PreemptView<'_>) -> Option<usize> {
        let all_protected = view.candidates.iter().all(protected);
        let mut best: Option<(usize, u64)> = None;
        for (i, c) in view.candidates.iter().enumerate() {
            if !all_protected && protected(c) {
                continue;
            }
            let loss = expected_loss(c);
            // `<=`: a later candidate (admitted later) wins a tie.
            if best.is_none_or(|(_, b)| loss <= b) {
                best = Some((i, loss));
            }
        }
        best.map(|(i, _)| i)
    }
}

// ------------------------------------------------ packet PB-1: prefix depth

/// Packet PB-1, the challenger of PR-SCHED-4 (ONE_MIND.md §6): `fcfs-reuse`
/// with the eviction value of a candidate multiplied by its prefix depth
/// plus one. Version 1. Off by default; a run takes it only by name.
///
/// What it claims and what it does not. Its author's reason (branch
/// `codex/prefix-bundle-policy`, 2026-12-27, there named
/// `fcfs-prefix-bundle`): a deeper page stands for more earlier context, so
/// keeping it keeps more reusable prefix tokens. Against that, read in this
/// crate: the candidates are leaves ([`EvictionView::candidates`]), so
/// keeping a leaf at depth `d` saves its own `page_tokens` whatever `d` is,
/// and [`reuse_probability`] leaves `prefix_depth` unread on purpose, for
/// want of a measurement. It models no bundle of K/V pages and recurrent
/// checkpoint and no restore cost: [`PageMeta`] holds neither. It is renamed
/// for what it reads. Whether the depth term helps is PR-SCHED-4's question,
/// answered against [`FcfsReuse`] (the same rules with the term removed),
/// not assumed here.
#[derive(Clone, Copy, Debug, Default)]
pub struct FcfsPrefixDepth;

/// The name of the prefix-depth policy.
pub const PREFIX_DEPTH_POLICY_NAME: &str = "fcfs-prefix-depth";
/// The version of the prefix-depth policy.
pub const PREFIX_DEPTH_POLICY_VERSION: u32 = 1;
/// The rules of [`FcfsPrefixDepth`]: its own eviction rule, then the whole
/// of [`REUSE_RULES`], whose evict rule its own replaces; so a change to
/// `fcfs-reuse` changes its digest.
pub const PREFIX_DEPTH_RULES: &str = "\
evict (replaces fcfs-reuse's evict below): lowest prefix value first, where the prefix value of a cached leaf page is the exact ratio (hits + 1) x (prefix_depth + 1) / (hits + age + 2), with age = the scheduler's access counter now minus the page's last access and prefix_depth = the page's block position in its prefix (0 = first block), compared exactly as integers; ties by least recently used, then by page index and generation; a hashed page asked for a host tier; \
everything else is fcfs-reuse's: ";

/// The prefix value of a candidate: [`reuse_probability`] times
/// `prefix_depth + 1`, an exact ratio (it may exceed one; it is an order,
/// not a probability).
pub fn prefix_value(meta: &PageMeta, now: u64) -> Ratio {
    let p = reuse_probability(meta, now);
    Ratio {
        num: p.num * (u128::from(meta.prefix_depth) + 1),
        den: p.den,
    }
}

impl FcfsPrefixDepth {
    /// Every candidate index, lowest [`prefix_value`] first, ties by
    /// `last_access`, then by `(index, generation)`: [`FcfsReuse::rank_by`]
    /// with the depth term.
    pub fn rank(view: &EvictionView<'_>) -> Vec<usize> {
        FcfsReuse::rank_by(view, |m| prefix_value(m, view.now))
    }
}

impl Policy for FcfsPrefixDepth {
    fn id(&self) -> PolicyId {
        PolicyId {
            name: PREFIX_DEPTH_POLICY_NAME,
            version: PREFIX_DEPTH_POLICY_VERSION,
        }
    }

    fn rules(&self) -> &'static str {
        prefix_depth_rules()
    }

    fn admission(&self, view: &AdmissionView) -> Admission {
        FcfsReuse.admission(view)
    }

    fn evict(&self, view: &EvictionView<'_>) -> Vec<Victim> {
        Self::rank(view)
            .into_iter()
            .take(view.need as usize)
            .map(|candidate| Victim {
                candidate,
                placement: Placement::Host,
            })
            .collect()
    }

    fn take(&self, view: &SeqView) -> Take {
        FcfsReuse.take(view)
    }

    fn shrink(&self, view: &ShrinkView) -> Option<u32> {
        FcfsReuse.shrink(view)
    }

    fn preempt(&self, view: &PreemptView<'_>) -> Option<usize> {
        FcfsReuse.preempt(view)
    }
}

/// [`PREFIX_DEPTH_RULES`] followed by [`REUSE_RULES`], built once.
pub fn prefix_depth_rules() -> &'static str {
    static RULES: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    RULES.get_or_init(|| format!("{PREFIX_DEPTH_RULES}{REUSE_RULES}"))
}

// ------------------------------------------------------- packet SC-2: lanes

/// Packet SC-2. How many waiting requests one admission round considers:
/// the bounded skip-ahead of LIT-A-SCHED-27 and -44, at the k of H-SC-2
/// (`evidence/review/sched-concurrency-r22.txt` §5). A stated constant, not
/// fitted to any trace; the freezer of PR-SCHED-3 settles it.
pub const SKIP_AHEAD_WINDOW: usize = 4;

/// Packet SC-2. The overtakes after which a waiting request becomes a
/// barrier (nothing behind it is admitted before it): JustFit's bound, "a
/// blocked request can be overtaken at most eight times" (LIT-A-SCHED-44).
/// It is the class quota too: a background request is overtaken by at most
/// this many admissions, of any class, before it is next. Taken from the
/// frontier, not tuned here.
pub const OVERTAKE_LIMIT: u32 = 8;

/// Packet SC-2. The most indices an admission order may name; a longer
/// answer is refused by the core as a policy answer outside its options.
pub const MAX_ADMISSION_WINDOW: usize = 16;

/// Packet SC-2. The third policy: `fcfs-reuse` with admission beyond the
/// front request (bounded skip-ahead), class order with an overtake bound,
/// a re-admission guard and class-first victims. Version 2 (packet SC-2b)
/// adds the class take order, admission preemption of a less urgent class
/// and the own-class victim cost check.
#[derive(Clone, Copy, Debug, Default)]
pub struct FcfsLane;

/// The name of the lane policy.
pub const LANE_POLICY_NAME: &str = "fcfs-lane";
/// The version of the lane policy.
pub const LANE_POLICY_VERSION: u32 = 2;

/// The rules `fcfs-lane` adds to or replaces in `fcfs-reuse`. Every constant
/// the code reads is stated. [`FcfsLane::rules`] is this text followed by
/// `fcfs-reuse`'s whole rules text ([`REUSE_RULES`]), so a change of
/// `fcfs-reuse`'s rules is a change of this policy's digest.
pub const LANE_OWN_RULES: &str = "admission: the waiting queue is FIFO with requests put back by a preemption in front; a request's overtake count is the number of requests behind it in the queue admitted while it waited; when a waiting request has been overtaken 8 times or more, the first such in queue order is the barrier and is the only request considered, so nothing behind it is admitted before it; otherwise the waiting requests are ordered by class rank (0 interactive first, then 1 background, then higher ranks), queue order within a class, and the first 4 of that order are the window; each request of the window, in that order, is admitted iff pages_free >= pages_needed and snapshots_free >= snapshots_needed after eviction (pages_needed counting the first-step pages of the requests admitted earlier in the pass), else it is held and the next is considered; after every admission the window is taken again; the pass ends when max_running sequences run or every request of the window is held; an admission at queue index i > 0 is recorded with i, and adds 1 to the overtake count of each of the i requests ahead of it; \
admission of a recompute: while any sequence runs, a request put back by a preemption is admitted only iff pages_free after eviction covers the pages of its whole prompt (what it had computed, recomputed) beyond its cache hit, counted as pages_needed counts them, else it is held as above; \
admission preemption: when the request the order names first (and not yet held in the pass) cannot be admitted, because max_running sequences run or because it was held, one running sequence is preempted for it iff one is eligible, and the request is asked again; eligible: a class rank above the waiting request's, not protected (preempted before and fewer than 8 steps completed since its re-admission), and preempted fewer than 8 times in all; among the eligible, the highest class rank present, then the lowest expected loss = computed tokens x (times preempted + 1), ties to the most recently admitted; so a background request loses its slot to an admission at most 8 times, and waiting it is overtaken at most 8 times before it is the barrier; \
take order: inside each phase of a step (decodes, then prefills) the running sequences are offered the budget by class rank, admission order within a class; \
preempt: re-admission guard: a sequence that needs pages, was preempted before and has completed fewer than 8 steps since its re-admission preempts nobody while the step already holds another sequence (it is left out of the step, short of pages); otherwise, among the running sequences other than the one that needs pages, only those of the highest class rank present (the least urgent) are candidates, and among them fcfs-reuse's preempt rule chooses; when the victim so chosen is of the class rank of the sequence that needs pages and its expected loss exceeds that sequence's own, nobody is preempted while the step already holds another sequence (the cheaper loss is the one that waits); \
every other point, and these points where the text above does not replace them, as fcfs-reuse version 3, whose rules are: ";

impl FcfsLane {
    /// The admission order of [`LANE_OWN_RULES`]: the barrier alone, else
    /// the first [`SKIP_AHEAD_WINDOW`] by (class rank, queue position).
    pub fn order(view: &WaitingView<'_>) -> Vec<usize> {
        if let Some(b) = view
            .waiting
            .iter()
            .position(|w| w.overtaken >= OVERTAKE_LIMIT)
        {
            return vec![b];
        }
        let mut idx: Vec<usize> = (0..view.waiting.len()).collect();
        idx.sort_by_key(|&i| (view.waiting[i].class, i));
        idx.truncate(SKIP_AHEAD_WINDOW);
        idx
    }
}

impl Policy for FcfsLane {
    fn id(&self) -> PolicyId {
        PolicyId {
            name: LANE_POLICY_NAME,
            version: LANE_POLICY_VERSION,
        }
    }

    fn rules(&self) -> &'static str {
        static RULES: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        RULES.get_or_init(|| format!("{LANE_OWN_RULES}{REUSE_RULES}"))
    }

    fn admission(&self, view: &AdmissionView) -> Admission {
        // Version 2: a recompute is admitted only when it fits whole.
        if view.requeued && view.running > 0 && view.pages_free < view.prompt_pages {
            return Admission::Hold;
        }
        FcfsLazyLru.admission(view)
    }

    fn admission_order(&self, view: &WaitingView<'_>) -> Option<Vec<usize>> {
        Some(Self::order(view))
    }

    fn take_order(&self, view: &TakeOrderView<'_>) -> Option<Vec<usize>> {
        let mut idx: Vec<usize> = (0..view.running.len()).collect();
        idx.sort_by_key(|&i| (view.running[i].class, i));
        Some(idx)
    }

    fn admission_preempt(&self, view: &AdmissionPreemptView<'_>) -> Option<usize> {
        let eligible = |c: &RunView| {
            c.class > view.waiting.class && !protected(c) && c.times_preempted < OVERTAKE_LIMIT
        };
        let top = view
            .candidates
            .iter()
            .filter(|c| eligible(c))
            .map(|c| c.class)
            .max()?;
        let mut best: Option<(usize, u64)> = None;
        for (i, c) in view.candidates.iter().enumerate() {
            if !eligible(c) || c.class != top {
                continue;
            }
            let loss = expected_loss(c);
            // `<=`: a later candidate (admitted later) wins a tie.
            if best.is_none_or(|(_, b)| loss <= b) {
                best = Some((i, loss));
            }
        }
        best.map(|(i, _)| i)
    }

    fn evict(&self, view: &EvictionView<'_>) -> Vec<Victim> {
        FcfsReuse.evict(view)
    }

    fn take(&self, view: &SeqView) -> Take {
        FcfsReuse.take(view)
    }

    fn shrink(&self, view: &ShrinkView) -> Option<u32> {
        FcfsReuse.shrink(view)
    }

    fn preempt(&self, view: &PreemptView<'_>) -> Option<usize> {
        // The re-admission guard: the same predicate and window as the
        // anti-thrash protection, applied to the grower.
        if protected(&view.grower) && !view.step_empty {
            return None;
        }
        let top = view.candidates.iter().map(|c| c.class).max()?;
        let idx: Vec<usize> = (0..view.candidates.len())
            .filter(|&i| view.candidates[i].class == top)
            .collect();
        let sub: Vec<RunView> = idx.iter().map(|&i| view.candidates[i]).collect();
        let pick = FcfsReuse
            .preempt(&PreemptView {
                candidates: &sub,
                ..*view
            })
            .map(|j| idx[j])?;
        // Version 2: within the grower's own class the cheaper loss waits.
        let victim = &view.candidates[pick];
        if victim.class == view.grower.class
            && expected_loss(victim) > expected_loss(&view.grower)
            && !view.step_empty
        {
            return None;
        }
        Some(pick)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grower never preempted: no guard applies to it.
    fn grower(seq_id: u64) -> RunView {
        RunView {
            seq_id,
            pages_held: 1,
            generated: 0,
            times_preempted: 0,
            computed: 0,
            steps: 0,
            class: 0,
        }
    }

    fn pm(index: u32, last_access: u64) -> PageMeta {
        PageMeta {
            page: PageRef {
                index,
                generation: 1,
            },
            hash: [index as u8; 32],
            last_access,
            hits: 0,
            prefix_depth: 0,
        }
    }

    fn view(phase: Phase, pending: u32, computed: u32, budget_left: u64, first: bool) -> SeqView {
        SeqView {
            seq_id: 1,
            phase,
            pending,
            computed,
            page_tokens: 4,
            prefill_chunk: 6,
            recurrent: false,
            align: false,
            budget_left,
            first,
            cut: None,
        }
    }

    /// Source `LruPolicy::choose_victims`: oldest first, ties by page index.
    #[test]
    fn lru_orders_by_age_then_page_and_stops_at_need() {
        let cands = [pm(3, 5), pm(1, 5), pm(2, 1), pm(0, 9)];
        let victims = FcfsLazyLru.evict(&EvictionView {
            need: 3,
            candidates: &cands,
            now: 10,
            page_tokens: 4,
            calibration: &ReuseCalibration::new(),
            class: 0,
        });
        let pages: Vec<u32> = victims
            .iter()
            .map(|v| cands[v.candidate].page.index)
            .collect();
        assert_eq!(pages, vec![2, 1, 3]);
        assert!(victims.iter().all(|v| v.placement == Placement::Host));
        let all = FcfsLazyLru.evict(&EvictionView {
            need: 99,
            candidates: &cands,
            now: 10,
            page_tokens: 4,
            calibration: &ReuseCalibration::new(),
            class: 0,
        });
        assert_eq!(all.len(), 4, "all candidates when need >= candidates");
    }

    #[test]
    fn take_rules_follow_the_source() {
        let p = FcfsLazyLru;
        assert_eq!(p.take(&view(Phase::Decode, 1, 9, 5, true)), Take::Query(1));
        assert_eq!(
            p.take(&view(Phase::Prefill, 30, 0, 16, false)),
            Take::Query(6)
        );
        assert_eq!(
            p.take(&view(Phase::Prefill, 30, 0, 3, false)),
            Take::Query(3)
        );
        assert_eq!(
            p.take(&view(Phase::Prefill, 30, 0, 3, true)),
            Take::Query(3)
        );
        assert_eq!(
            p.take(&view(Phase::Prefill, 2, 0, 16, false)),
            Take::Query(2)
        );
        // Nothing left in the budget: a later sequence is skipped, the first never is.
        assert_eq!(p.take(&view(Phase::Decode, 1, 4, 0, false)), Take::Skip);
        assert_eq!(p.take(&view(Phase::Prefill, 9, 0, 0, false)), Take::Skip);
        assert_eq!(
            p.take(&view(Phase::Prefill, 9, 0, 0, true)),
            Take::Query(1),
            "the first takes at least one"
        );
        // A recurrent model's chunk is a page; align trims to the last boundary crossed.
        let mut v = view(Phase::Prefill, 5, 8, 16, false);
        v.recurrent = true;
        v.align = true;
        assert_eq!(p.take(&v), Take::Query(4), "chunk is page_tokens");
        v.pending = 5;
        v.computed = 2;
        assert_eq!(
            p.take(&v),
            Take::Query(2),
            "2 + 4 = 6 trimmed to the boundary at 4"
        );
        v.pending = 1;
        v.computed = 12;
        assert_eq!(
            p.take(&v),
            Take::Query(1),
            "a tail below a page is taken whole"
        );
    }

    #[test]
    fn admission_and_preemption_rules() {
        let p = FcfsLazyLru;
        let mut v = AdmissionView {
            request: 1,
            pages_needed: 2,
            pages_free: 2,
            snapshots_needed: 2,
            snapshots_free: 2,
            hit_tokens: 0,
            running: 0,
            max_running: 4,
            class: 0,
            position: 0,
            requeued: false,
            prompt_pages: 0,
        };
        assert_eq!(p.admission(&v), Admission::Admit);
        v.pages_free = 1;
        assert_eq!(p.admission(&v), Admission::Hold);
        v.pages_free = 2;
        v.snapshots_free = 1;
        assert_eq!(p.admission(&v), Admission::Hold);
        let run = |id| RunView {
            seq_id: id,
            pages_held: 1,
            generated: 0,
            times_preempted: 0,
            computed: 0,
            steps: 0,
            class: 0,
        };
        let c = [run(2), run(3)];
        assert_eq!(
            p.preempt(&PreemptView {
                growing: 1,
                candidates: &c,
                grower: grower(1),
                step_empty: true,
            }),
            Some(1)
        );
        assert_eq!(
            p.preempt(&PreemptView {
                growing: 1,
                candidates: &[],
                grower: grower(1),
                step_empty: true,
            }),
            None
        );
    }

    #[test]
    fn the_digest_names_name_version_and_rules() {
        struct Other(u32, &'static str, &'static str);
        impl Policy for Other {
            fn id(&self) -> PolicyId {
                PolicyId {
                    name: self.1,
                    version: self.0,
                }
            }
            fn rules(&self) -> &'static str {
                self.2
            }
            fn admission(&self, v: &AdmissionView) -> Admission {
                FcfsLazyLru.admission(v)
            }
            fn evict(&self, v: &EvictionView<'_>) -> Vec<Victim> {
                FcfsLazyLru.evict(v)
            }
            fn take(&self, v: &SeqView) -> Take {
                FcfsLazyLru.take(v)
            }
            fn preempt(&self, v: &PreemptView<'_>) -> Option<usize> {
                FcfsLazyLru.preempt(v)
            }
        }
        let d = policy_digest(&FcfsLazyLru);
        assert_eq!(d, policy_digest(&FcfsLazyLru));
        assert_ne!(
            d,
            policy_digest(&Other(2, DEFAULT_POLICY_NAME, DEFAULT_RULES)),
            "version"
        );
        assert_ne!(d, policy_digest(&Other(1, "other", DEFAULT_RULES)), "name");
        assert_ne!(
            d,
            policy_digest(&Other(1, DEFAULT_POLICY_NAME, "other rules")),
            "rules"
        );
    }

    // ------------------------------------------------- packet SC-1: reuse

    fn meta(index: u32, last_access: u64, hits: u64) -> PageMeta {
        PageMeta {
            hits,
            ..pm(index, last_access)
        }
    }

    fn r(num: u128, den: u128) -> Ratio {
        Ratio { num, den }
    }

    #[test]
    fn the_ratio_order_is_exact_and_never_overflows() {
        use std::cmp::Ordering::*;
        assert_eq!(r(1, 2).cmp_exact(&r(2, 4)), Equal);
        assert_eq!(r(1, 3).cmp_exact(&r(1, 2)), Less);
        assert_eq!(r(2, 3).cmp_exact(&r(3, 5)), Greater);
        assert_eq!(r(0, 7).cmp_exact(&r(0, 1)), Equal);
        assert_eq!(r(5, 5).cmp_exact(&r(9, 10)), Greater);
        // Two ratios whose cross products overflow u128.
        let big = u128::MAX / 3;
        assert_eq!(r(big, big + 1).cmp_exact(&r(big - 1, big)), Greater);
        assert_eq!(r(big - 1, big).cmp_exact(&r(big, big + 1)), Less);
        assert_eq!(r(big, big + 1).cmp_exact(&r(big, big + 1)), Equal);
    }

    #[test]
    fn the_reuse_estimate_is_the_rule_of_succession_over_hits_and_age() {
        // (hits + 1) / (hits + age + 2).
        assert_eq!(reuse_probability(&meta(0, 10, 0), 10), r(1, 2));
        assert_eq!(reuse_probability(&meta(0, 4, 3), 10), r(4, 11));
        assert_eq!(reuse_probability(&meta(0, 0, 0), 98), r(1, 100));
        // An access after `now` (never written by the core) is age 0.
        assert_eq!(reuse_probability(&meta(0, 12, 1), 10), r(2, 3));
        // Recency at equal hits, frequency at equal age.
        let older = reuse_probability(&meta(0, 1, 2), 10);
        let newer = reuse_probability(&meta(1, 5, 2), 10);
        assert_eq!(older.cmp_exact(&newer), std::cmp::Ordering::Less);
        let fewer = reuse_probability(&meta(0, 5, 0), 10);
        let more = reuse_probability(&meta(1, 5, 4), 10);
        assert_eq!(fewer.cmp_exact(&more), std::cmp::Ordering::Less);
    }

    fn ev(cands: &[PageMeta], need: u32, now: u64) -> Vec<u32> {
        FcfsReuse
            .evict(&EvictionView {
                need,
                candidates: cands,
                now,
                page_tokens: 4,
                calibration: &ReuseCalibration::new(),
                class: 0,
            })
            .iter()
            .map(|v| cands[v.candidate].page.index)
            .collect()
    }

    #[test]
    fn reuse_evicts_lowest_predicted_reuse_then_lru_then_page_index() {
        // now 20. P: page 3 (hits 5, last 10) = 6/17; page 1 (0, 18) = 1/4;
        // page 2 (0, 12) = 1/10; page 0 (1, 16) = 2/7.
        let cands = [
            meta(3, 10, 5),
            meta(1, 18, 0),
            meta(2, 12, 0),
            meta(0, 16, 1),
        ];
        assert_eq!(ev(&cands, 4, 20), vec![2, 1, 0, 3]);
        assert_eq!(ev(&cands, 2, 20), vec![2, 1], "stops at need");
        // LRU would take page 3 first (oldest access): reuse keeps it.
        let lru: Vec<u32> = FcfsLazyLru
            .evict(&EvictionView {
                need: 1,
                candidates: &cands,
                now: 20,
                page_tokens: 4,
                calibration: &ReuseCalibration::new(),
                class: 0,
            })
            .iter()
            .map(|v| cands[v.candidate].page.index)
            .collect();
        assert_eq!(lru, vec![3]);
        // page 7: 2/(1+3+2) = 1/3; page 6: 1/(1+2) = 1/3; page 7 is older.
        let tie = [meta(7, 17, 1), meta(6, 19, 0)];
        assert_eq!(ev(&tie, 2, 20), vec![7, 6]);
        // Equal P and equal access: the lower page index first.
        let tie = [meta(9, 19, 0), meta(8, 19, 0)];
        assert_eq!(ev(&tie, 2, 20), vec![8, 9]);
        let all = FcfsReuse.evict(&EvictionView {
            need: 99,
            candidates: &cands,
            now: 20,
            page_tokens: 4,
            calibration: &ReuseCalibration::new(),
            class: 0,
        });
        assert_eq!(all.len(), 4);
        assert!(all.iter().all(|v| v.placement == Placement::Host));
    }

    fn ev_depth(cands: &[PageMeta], need: u32, now: u64) -> Vec<u32> {
        FcfsPrefixDepth
            .evict(&EvictionView {
                need,
                candidates: cands,
                now,
                page_tokens: 4,
                calibration: &ReuseCalibration::new(),
                class: 0,
            })
            .iter()
            .map(|v| cands[v.candidate].page.index)
            .collect()
    }

    fn at_depth(m: PageMeta, prefix_depth: u32) -> PageMeta {
        PageMeta { prefix_depth, ..m }
    }

    /// Packet PB-1. The prefix value is Laplace's ratio times depth + 1,
    /// exactly; it orders where `fcfs-reuse` does not; with every depth 0 it
    /// is `fcfs-reuse`'s order, ties included.
    #[test]
    fn prefix_depth_evicts_lowest_prefix_value_then_lru_then_page_index() {
        // now 20. Page 4: depth 0, hits 0, last 19: 1 x 1 / 3 = 1/3.
        // Page 5: depth 3, hits 0, last 10: 1 x 4 / 12 = 1/3, older.
        // Page 6: depth 0, hits 3, last 17: 4 x 1 / 8 = 1/2.
        // Page 7: depth 9, hits 0, last 2: 1 x 10 / 20 = 1/2, older.
        let cands = [
            at_depth(meta(4, 19, 0), 0),
            at_depth(meta(5, 10, 0), 3),
            at_depth(meta(6, 17, 3), 0),
            at_depth(meta(7, 2, 0), 9),
        ];
        assert_eq!(
            prefix_value(&cands[1], 20).cmp_exact(&r(1, 3)),
            std::cmp::Ordering::Equal
        );
        // Equal values break by the older access: 5 before 4, 7 before 6.
        assert_eq!(ev_depth(&cands, 4, 20), vec![5, 4, 7, 6]);
        assert_eq!(ev_depth(&cands, 1, 20), vec![5], "stops at need");
        // fcfs-reuse (no depth term) takes the deep, old page 7 first.
        assert_eq!(ev(&cands, 4, 20), vec![7, 5, 4, 6]);
        // The case the audit named: a hot shallow page against a stale deep
        // one. Page 8: depth 0, hits 3, last 10 = 4/15; page 9: depth 30,
        // hits 0, last 0 = 31/22. The challenger evicts the hot page.
        let hot = [at_depth(meta(8, 10, 3), 0), at_depth(meta(9, 0, 0), 30)];
        assert_eq!(ev_depth(&hot, 1, 20), vec![8]);
        assert_eq!(ev(&hot, 1, 20), vec![9]);
        // Every depth 0: the challenger's order is fcfs-reuse's.
        let flat = [
            meta(3, 10, 5),
            meta(1, 18, 0),
            meta(2, 12, 0),
            meta(0, 16, 1),
        ];
        assert_eq!(ev_depth(&flat, 4, 20), ev(&flat, 4, 20));
        // No overflow at the extremes of the view's fields.
        let big = [at_depth(
            PageMeta {
                hits: u64::MAX,
                last_access: 0,
                ..pm(1, 0)
            },
            u32::MAX,
        )];
        assert_eq!(ev_depth(&big, 1, u64::MAX), vec![1]);
    }

    /// Packet PB-1. The challenger has an identity of its own, its rules
    /// are its evict rule followed by the whole of `fcfs-reuse`'s, and every
    /// other decision is `fcfs-reuse`'s.
    #[test]
    fn prefix_depth_has_its_own_digest_and_follows_reuse_rules() {
        assert_eq!(
            FcfsPrefixDepth.rules(),
            format!("{PREFIX_DEPTH_RULES}{REUSE_RULES}")
        );
        let d = policy_digest(&FcfsPrefixDepth);
        assert_ne!(d, policy_digest(&FcfsReuse));
        assert_ne!(d, policy_digest(&FcfsLazyLru));
        assert_ne!(d, policy_digest(&FcfsLane));
        assert_eq!(
            d,
            policy_digest_of(
                PREFIX_DEPTH_POLICY_NAME,
                PREFIX_DEPTH_POLICY_VERSION,
                &format!("{PREFIX_DEPTH_RULES}{REUSE_RULES}"),
                None
            )
        );
        let runs = [rv(1, 40, 0, 20), rv(2, 8, 0, 20), rv(3, 16, 1, 2)];
        let view = PreemptView {
            growing: 9,
            candidates: &runs,
            grower: rv(9, 8, 0, 5),
            step_empty: false,
        };
        assert_eq!(FcfsPrefixDepth.preempt(&view), FcfsReuse.preempt(&view));
        let shrink = ShrinkView {
            seq_id: 9,
            asked: 8,
            fits: 3,
            pending: 20,
        };
        assert_eq!(FcfsPrefixDepth.shrink(&shrink), FcfsReuse.shrink(&shrink));
    }

    fn rv(seq_id: u64, computed: u32, times_preempted: u32, steps: u32) -> RunView {
        RunView {
            seq_id,
            pages_held: computed.div_ceil(4),
            generated: 0,
            times_preempted,
            computed,
            steps,
            class: 0,
        }
    }

    fn pre(c: &[RunView]) -> Option<u64> {
        FcfsReuse
            .preempt(&PreemptView {
                growing: 99,
                candidates: c,
                grower: grower(99),
                step_empty: true,
            })
            .map(|i| c[i].seq_id)
    }

    #[test]
    fn reuse_preempts_the_lowest_expected_loss_and_a_tie_goes_to_the_latest() {
        assert_eq!(expected_loss(&rv(1, 10, 0, 0)), 10);
        assert_eq!(expected_loss(&rv(1, 10, 2, 9)), 30);
        // 60, 12, 20 (10 x 2): the 12.
        assert_eq!(
            pre(&[rv(1, 60, 0, 0), rv(2, 12, 0, 0), rv(3, 10, 1, 9)]),
            Some(2)
        );
        // A tie of 12 and 12 (6 x 2): the later admitted.
        assert_eq!(pre(&[rv(1, 12, 0, 0), rv(2, 6, 1, 8)]), Some(2));
        assert_eq!(pre(&[rv(1, 6, 1, 8), rv(2, 12, 0, 0)]), Some(2));
        assert_eq!(pre(&[]), None);
    }

    #[test]
    fn a_readmitted_victim_is_protected_for_the_stated_steps_unless_all_are() {
        assert_eq!(PROTECT_STEPS, 8);
        assert!(REUSE_RULES.contains("protected for 8 steps"));
        assert!(REUSE_RULES.contains("below 8"));
        // Sequence 2 is the cheapest but was re-admitted 7 steps ago.
        let c = [rv(1, 40, 0, 0), rv(2, 4, 1, 7), rv(3, 30, 0, 0)];
        assert!(protected(&c[1]));
        assert_eq!(pre(&c), Some(3));
        // At 8 steps it is no longer protected.
        let c = [rv(1, 40, 0, 0), rv(2, 4, 1, 8), rv(3, 30, 0, 0)];
        assert!(!protected(&c[1]));
        assert_eq!(pre(&c), Some(2));
        // Never preempted: never protected, whatever its steps.
        assert!(!protected(&rv(4, 4, 0, 0)));
        // Every candidate protected: the lowest loss among all.
        let c = [rv(1, 40, 1, 0), rv(2, 4, 2, 3)];
        assert_eq!(pre(&c), Some(2));
    }

    #[test]
    fn reuse_shrinks_to_what_fits_and_the_default_never_does() {
        let v = ShrinkView {
            seq_id: 1,
            asked: 8,
            fits: 3,
            pending: 20,
        };
        assert_eq!(FcfsReuse.shrink(&v), Some(3));
        assert_eq!(FcfsLazyLru.shrink(&v), None);
        let none = ShrinkView { fits: 0, ..v };
        assert_eq!(FcfsReuse.shrink(&none), None);
    }

    /// `fcfs-lane` version 2, "admission of a recompute": while a sequence
    /// runs, a request put back by a preemption is admitted iff pages_free
    /// covers its whole prompt (`prompt_pages`), at the line and on either
    /// side of it; with nothing running, or for a request never preempted,
    /// the default rule answers.
    #[test]
    fn lane_admits_a_recompute_iff_its_whole_prompt_fits() {
        let at = |requeued: bool, running: u32, pages_free: u32| AdmissionView {
            request: 1,
            pages_needed: 2,
            pages_free,
            snapshots_needed: 0,
            snapshots_free: 0,
            hit_tokens: 0,
            running,
            max_running: 4,
            class: 0,
            position: 0,
            requeued,
            prompt_pages: 6,
        };
        assert_eq!(FcfsLane.admission(&at(true, 1, 5)), Admission::Hold);
        assert_eq!(FcfsLane.admission(&at(true, 1, 6)), Admission::Admit);
        assert_eq!(FcfsLane.admission(&at(true, 1, 7)), Admission::Admit);
        for v in [at(true, 0, 5), at(false, 1, 5), at(true, 1, 1)] {
            assert_eq!(FcfsLane.admission(&v), FcfsLazyLru.admission(&v));
        }
    }

    #[test]
    fn reuse_admits_and_takes_as_the_default() {
        let a = AdmissionView {
            request: 1,
            pages_needed: 2,
            pages_free: 1,
            snapshots_needed: 0,
            snapshots_free: 0,
            hit_tokens: 0,
            running: 0,
            max_running: 4,
            class: 0,
            position: 0,
            requeued: false,
            prompt_pages: 0,
        };
        assert_eq!(FcfsReuse.admission(&a), FcfsLazyLru.admission(&a));
        for v in [
            view(Phase::Decode, 1, 9, 5, true),
            view(Phase::Prefill, 30, 0, 16, false),
            view(Phase::Prefill, 9, 0, 0, false),
        ] {
            assert_eq!(FcfsReuse.take(&v), FcfsLazyLru.take(&v));
        }
    }

    /// The default policy's digest is the one main had before packet SC-1
    /// (computed at main `98dcc7b`): a log made under it still replays.
    #[test]
    fn the_default_digest_did_not_move_and_the_reuse_digest_is_its_own() {
        let hex = |d: Digest32| d.0.iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(
            hex(policy_digest(&FcfsLazyLru)),
            "d0881f6ca1f1f3dd09748412f8fa89585ea78bd4d29a16d9efa38b8c85eb0cc6"
        );
        assert_ne!(policy_digest(&FcfsReuse), policy_digest(&FcfsLazyLru));
        assert_eq!(
            policy_digest(&FcfsReuse),
            policy_digest_of(REUSE_POLICY_NAME, REUSE_POLICY_VERSION, REUSE_RULES, None)
        );
    }

    #[test]
    fn log2_buckets_are_bit_lengths() {
        assert_eq!(log2_bucket(0), 0);
        assert_eq!(log2_bucket(1), 1);
        assert_eq!(log2_bucket(2), 2);
        assert_eq!(log2_bucket(3), 2);
        assert_eq!(log2_bucket(4), 3);
        assert_eq!(log2_bucket(7), 3);
        assert_eq!(log2_bucket(8), 4);
        assert_eq!(log2_bucket(u64::MAX), 64);
        assert_eq!(buckets_of(&meta(0, 12, 5), 20), (3, 4));
    }

    #[test]
    fn the_calibrated_estimate_reads_its_cell_and_falls_back_to_laplace() {
        let m = meta(0, 12, 5);
        let mut cal = ReuseCalibration::new();
        // Empty table: Laplace's rule, (5 + 1) / (5 + 8 + 2).
        assert_eq!(calibrated_probability(&cal, &m, 20), r(6, 15));
        // Another cell's counts are not read.
        cal.settle((0, 0), true);
        assert_eq!(calibrated_probability(&cal, &m, 20), r(6, 15));
        // Its own cell: 3 settled, 1 asked again, (1 + 1) / (3 + 2).
        cal.settle((3, 4), true);
        cal.settle((3, 4), false);
        cal.settle((3, 4), false);
        assert_eq!(
            cal.cell((3, 4)),
            Some(Cell {
                evicted: 3,
                reasked: 1
            })
        );
        assert_eq!(calibrated_probability(&cal, &m, 20), r(2, 5));
        // The cells' ranking (version 2's, `rank_cells`) reads the table:
        // the cell that was never asked again goes first although Laplace's
        // rule would keep it; version 3's `rank` is Laplace's and does not.
        let hot = meta(1, 18, 0); // cell (0, 1), Laplace 1/3
        let cold = meta(2, 12, 5); // cell (3, 4), 2/5 by the table
        let mut cal = ReuseCalibration::new();
        for _ in 0..8 {
            cal.settle((3, 4), false);
        }
        let cands = [hot, cold];
        let order: Vec<u32> = FcfsReuse::rank_cells(&EvictionView {
            need: 2,
            candidates: &cands,
            now: 20,
            page_tokens: 4,
            calibration: &cal,
            class: 0,
        })
        .iter()
        .map(|&i| cands[i].page.index)
        .collect();
        // cold: 1/10 by the table, below hot's 1/3.
        assert_eq!(order, vec![2, 1]);
        // Version 3's own order is Laplace's and keeps cold.
        let v3: Vec<u32> = FcfsReuse::rank(&EvictionView {
            need: 2,
            candidates: &cands,
            now: 20,
            page_tokens: 4,
            calibration: &cal,
            class: 0,
        })
        .iter()
        .map(|&i| cands[i].page.index)
        .collect();
        assert_eq!(v3, vec![1, 2]);
        // With an empty table Laplace keeps cold (6/15 > 1/3).
        let order: Vec<u32> = FcfsReuse::rank_cells(&EvictionView {
            need: 2,
            candidates: &cands,
            now: 20,
            page_tokens: 4,
            calibration: &ReuseCalibration::new(),
            class: 0,
        })
        .iter()
        .map(|&i| cands[i].page.index)
        .collect();
        assert_eq!(order, vec![1, 2]);
    }

    // ------------------------------------------------- packet SC-2: lanes

    fn we(request: u64, class: u8, overtaken: u32) -> WaitingEntry {
        WaitingEntry {
            request,
            class,
            requeued: false,
            overtaken,
        }
    }

    fn order_of(w: &[WaitingEntry]) -> Vec<u64> {
        FcfsLane
            .admission_order(&WaitingView {
                waiting: w,
                running: 0,
                max_running: 4,
            })
            .unwrap()
            .into_iter()
            .map(|i| w[i].request)
            .collect()
    }

    #[test]
    fn the_lane_order_is_class_then_queue_and_stops_at_the_window() {
        assert_eq!((SKIP_AHEAD_WINDOW, OVERTAKE_LIMIT), (4, 8));
        assert!(LANE_OWN_RULES.contains("the first 4 of that order"));
        assert!(LANE_OWN_RULES.contains("8 times or more"));
        assert!(LANE_OWN_RULES.contains("fewer than 8 steps"));
        // Background in front, interactive behind: interactive first, FCFS
        // within each class, four at most.
        let w = [
            we(1, 1, 0),
            we(2, 1, 0),
            we(3, 0, 0),
            we(4, 1, 0),
            we(5, 0, 0),
            we(6, 0, 0),
        ];
        assert_eq!(order_of(&w), vec![3, 5, 6, 1]);
        // An unnamed rank comes after background.
        let w = [we(1, 7, 0), we(2, 1, 0), we(3, 2, 0)];
        assert_eq!(order_of(&w), vec![2, 3, 1]);
        assert_eq!(order_of(&[]), Vec::<u64>::new());
        // The default has no order: head of line.
        assert_eq!(
            FcfsLazyLru.admission_order(&WaitingView {
                waiting: &w,
                running: 0,
                max_running: 4
            }),
            None
        );
        assert_eq!(
            FcfsReuse.admission_order(&WaitingView {
                waiting: &w,
                running: 0,
                max_running: 4
            }),
            None
        );
    }

    #[test]
    fn a_request_overtaken_eight_times_is_a_barrier() {
        let w = [we(1, 1, 7), we(2, 0, 0)];
        assert_eq!(order_of(&w), vec![2, 1]);
        let w = [we(1, 1, 8), we(2, 0, 0), we(3, 1, 9)];
        assert_eq!(order_of(&w), vec![1], "the first barrier in queue order");
    }

    fn rc(id: u64, computed: u32, times_preempted: u32, steps: u32, class: u8) -> RunView {
        RunView {
            seq_id: id,
            pages_held: computed.div_ceil(4),
            generated: 0,
            times_preempted,
            computed,
            steps,
            class,
        }
    }

    #[test]
    fn lane_victims_are_the_least_urgent_class_first_then_reuse_rule() {
        let pick = |c: &[RunView], grower: RunView, step_empty: bool| {
            FcfsLane
                .preempt(&PreemptView {
                    growing: grower.seq_id,
                    candidates: c,
                    grower,
                    step_empty,
                })
                .map(|i| c[i].seq_id)
        };
        let g = rc(9, 8, 0, 0, 0);
        // The cheapest is interactive; the background one goes.
        let c = [rc(1, 4, 0, 0, 0), rc(2, 40, 0, 0, 1)];
        assert_eq!(pick(&c, g, false), Some(2));
        assert_eq!(
            FcfsReuse
                .preempt(&PreemptView {
                    growing: 9,
                    candidates: &c,
                    grower: g,
                    step_empty: false
                })
                .map(|i| c[i].seq_id),
            Some(1)
        );
        // Within the class, fcfs-reuse's rule: lowest loss, protection.
        let c = [
            rc(1, 40, 0, 0, 1),
            rc(2, 4, 1, 3, 1),
            rc(3, 12, 0, 0, 1),
            rc(4, 1, 0, 0, 0),
        ];
        assert_eq!(pick(&c, g, false), Some(3));
        assert_eq!(pick(&[], g, true), None);
    }

    #[test]
    fn a_readmitted_grower_preempts_nobody_while_its_step_holds_another() {
        let c = [rc(1, 40, 0, 0, 0), rc(2, 12, 0, 0, 0)];
        let pick = |grower: RunView, step_empty: bool| {
            FcfsLane.preempt(&PreemptView {
                growing: 9,
                candidates: &c,
                grower,
                step_empty,
            })
        };
        // Re-admitted 7 steps ago: guarded unless the step is empty. (The
        // grower's loss, 20 x 2 or 20, exceeds the victim's 12, so the
        // version 2 cost check does not apply.)
        assert_eq!(pick(rc(9, 20, 1, 7, 0), false), None);
        assert_eq!(pick(rc(9, 20, 1, 7, 0), true), Some(1));
        // At 8 steps, or never preempted: not guarded.
        assert_eq!(pick(rc(9, 20, 1, 8, 0), false), Some(1));
        assert_eq!(pick(rc(9, 20, 0, 0, 0), false), Some(1));
    }

    #[test]
    fn a_grower_cheaper_than_its_own_class_victim_waits() {
        let pick = |c: &[RunView], grower: RunView, step_empty: bool| {
            FcfsLane.preempt(&PreemptView {
                growing: 9,
                candidates: c,
                grower,
                step_empty,
            })
        };
        // Same class: the victim's loss 12 exceeds the grower's 8.
        let c = [rc(1, 40, 0, 0, 0), rc(2, 12, 0, 0, 0)];
        assert_eq!(pick(&c, rc(9, 8, 0, 0, 0), false), None);
        assert_eq!(pick(&c, rc(9, 8, 0, 0, 0), true), Some(1));
        // Equal losses: the victim is taken.
        assert_eq!(pick(&c, rc(9, 12, 0, 0, 0), false), Some(1));
        // A less urgent victim is taken whatever it costs.
        let c = [rc(1, 40, 0, 0, 1)];
        assert_eq!(pick(&c, rc(9, 1, 0, 0, 0), false), Some(0));
    }

    #[test]
    fn the_take_order_is_class_then_admission() {
        let r = [
            TakeEntry {
                seq_id: 5,
                class: 1,
            },
            TakeEntry {
                seq_id: 6,
                class: 0,
            },
            TakeEntry {
                seq_id: 7,
                class: 1,
            },
            TakeEntry {
                seq_id: 8,
                class: 0,
            },
        ];
        assert_eq!(
            FcfsLane.take_order(&TakeOrderView { running: &r }),
            Some(vec![1, 3, 0, 2])
        );
        assert_eq!(FcfsReuse.take_order(&TakeOrderView { running: &r }), None);
        assert_eq!(FcfsLazyLru.take_order(&TakeOrderView { running: &r }), None);
    }

    #[test]
    fn admission_preempts_only_a_less_urgent_unprotected_unspent_class() {
        let w = |class| WaitingEntry {
            request: 20,
            class,
            requeued: false,
            overtaken: 0,
        };
        let ask = |c: &[RunView], class| {
            FcfsLane.admission_preempt(&AdmissionPreemptView {
                waiting: w(class),
                candidates: c,
                slot_free: false,
            })
        };
        // Lowest expected loss among the background: 30 x 1 < 20 x 2.
        let c = [rc(1, 4, 0, 0, 0), rc(2, 20, 1, 9, 1), rc(3, 30, 0, 0, 1)];
        assert_eq!(ask(&c, 0), Some(2));
        // A background request waiting preempts nobody of its own class.
        assert_eq!(ask(&c, 1), None);
        // Protected (re-admitted 3 steps ago) and spent (8 preemptions)
        // background sequences are not eligible.
        let c = [rc(2, 20, 1, 3, 1), rc(3, 30, 8, 50, 1), rc(4, 4, 0, 0, 0)];
        assert_eq!(ask(&c, 0), None);
        // Ties go to the most recently admitted.
        let c = [rc(2, 10, 0, 0, 1), rc(3, 10, 0, 0, 1)];
        assert_eq!(ask(&c, 0), Some(1));
        assert_eq!(
            FcfsReuse.admission_preempt(&AdmissionPreemptView {
                waiting: w(0),
                candidates: &c,
                slot_free: false,
            }),
            None
        );
    }

    #[test]
    fn the_lane_digest_is_its_own_and_follows_reuse_rules() {
        assert_eq!(FcfsLane.rules(), format!("{LANE_OWN_RULES}{REUSE_RULES}"));
        assert!(LANE_OWN_RULES.contains("as fcfs-reuse version 3"));
        assert_eq!(REUSE_POLICY_VERSION, 3, "update LANE_OWN_RULES");
        let d = policy_digest(&FcfsLane);
        assert_ne!(d, policy_digest(&FcfsReuse));
        assert_ne!(d, policy_digest(&FcfsLazyLru));
        assert_eq!(
            d,
            policy_digest_of(
                LANE_POLICY_NAME,
                LANE_POLICY_VERSION,
                FcfsLane.rules(),
                None
            )
        );
    }
}
