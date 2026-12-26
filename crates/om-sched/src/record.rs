//! The two record types of the scheduler, and their canonical encodings.
//!
//! Provenance: written in this repository (2026-12-13, record IR-A-SCHED-01,
//! ONE_MIND.md §4.6). The source
//! (`sbarteau2022/Rust-TS-Tokio-Inference-Engine` at `e2ef7dc524`) kept no
//! record of its inputs or its decisions (audit F9 and F10,
//! `evidence/intake/scheduler/AUDIT.txt`). No source file is carried.
//!
//! An [`InputEvent`] is everything that can change a decision: the opening
//! configuration, a submit (plain or typed), a cancel, a logical tick, a
//! request for the next step (or for the step after the one in flight), the
//! engine's result for a step (or the news that a whole step failed), an
//! adoption of a restored block, and the confirmation of a spilled checkpoint
//! or page. Nothing else reaches the core. A [`Decision`] is one thing the
//! core decided because of an input: a
//! refusal, an admission or a hold, an eviction round, a page grant, a
//! preemption, a batch, a finish.
//!
//! # The canonical encoding (input version 3, decision and plan version 1)
//!
//! The byte rules are those of the crate's `codec` module. Offsets below are
//! the offsets a refusal reports.
//!
//! ```text
//! input body    = "om-sched-input" (14 bytes)  version:u16 (=3)
//!                 seq:u64  prev:digest  policy:digest  event
//! decision body = "om-sched-decision" (17 bytes)  version:u16 (=1)
//!                 seq:u64  prev:digest  policy:digest  input:u64  decision
//! plan          = "om-sched-plan" (13 bytes)  version:u16 (=1)  abi_version:u32  mode:u32
//!                 plan_id:u64  seqs  tokens  cu_seqlens  block_table  draft_tokens
//!                 embed_spans  reserved_v3:u32
//!
//! event    = 0x01 config pages snapshots      Open
//!          | 0x02 request                     Submit
//!          | 0x03 request:u64                 Cancel
//!          | 0x04 now:u64                     Tick
//!          | 0x05                             RequestStep
//!          | 0x06 step_result                 StepResult
//!          | 0x07 plan_id:u64 status:i32      StepFailed
//!          | 0x08 parent:opt_digest tokens:u32s salt:bytes with_snapshot:bool   Adopt
//!          | 0x09 request spans                 SubmitTyped
//!          | 0x0a                             RequestStepAhead
//!          | 0x0b hash:digest                 Spilled (stage OFF)
//!          | 0x0c hash:digest                 PageSpilled (stage OFF, page runs)
//!          | 0x0d bytes:u64 page_bytes:u64 snapshot_bytes:u64   DiskBudget (MEM-2)
//! spans    = count:u32 (kind:u8 start:u32 end:u32)*   kind = index in SpanKind::ALL
//! request  = id:u64 prompt:u32s max_new:u32 sampling stop:u32s salt:bytes deadline lane
//! sampling = 0x01 | 0x02 seed:u64 temperature:f32 top_p:f32 top_k:u32
//!          | 0x03 tokens:u32s                 Forced (packet SYS-1)
//! deadline = 0x01 | 0x02 tick:u64
//! lane     = class:u8 (<= 7) agent:opt_id workflow:opt_id   (om_ir::lane)
//! opt_id   = 0x01 | 0x02 id:u64 (id not 0)
//! config   = page_tokens vocab.. prefix_index:u8 (see `put_config`)
//! ```
//!
//! `bool` is `0x01` false, `0x02` true; an optional digest is `0x01` or `0x02`
//! and 32 bytes. Decisions are one tag byte and their fields in declaration
//! order (see [`Decision`]). Tag 20 (`AdmittedAhead`, packet SC-2) was
//! added without a version change: only a policy with an admission order
//! writes it, so every log of another policy is byte for byte what it was,
//! and a reader older than the tag refuses it by name. Tag 21 (`Width`, packet
//! SC-4) likewise: only a policy that answers a width writes it, and tag 26
//! (`Drafted`, packet INT-7) only a policy that drafts. Event 0x0b and
//! tags 22 and 23 (stage OFF) likewise: only a run with `spill_snapshots`
//! writes them; event 0x0c and tags 24 and 25 (page runs, §3.4.5.6
//! revision 3) likewise, and the config's `persist` byte (once a bool) reads 0x03 for
//! spill (0x04, both, is read back but refused at open). Event 0x0d and tag 27 (packet MEM-2) likewise: only a run whose
//! driver gives a disk budget writes them. The tag before the checkpoint
//! stride reads 0x03 where no state is kept at a prompt's exact end (packet
//! MEM-6); 0x02, the only one older records hold, keeps one. `decode(encode(x)) == x` and
//! `encode(decode(b)) == b` for every accepted `b`: one value has one byte
//! string. The record and log sealing is in [`crate::log`].
//!
//! No wall-clock time is read by the core. The only clock-like inputs are
//! `Tick`, whose logical value the caller supplies (a decision or a refusal
//! may repeat it), and the engine's `encode_ns` and `gpu_ns` in a step result,
//! which are measurements the caller took.

use crate::abi::{
    EmbedRef, EmbedSpan, PageRef, Sample, SeqPlan, SeqResult, SnapRef, StepPlan, StepResult,
    MAX_DRAFTS, MAX_SEQS_PER_PLAN,
};
use crate::codec::{Reader, Writer};
use crate::determinism::Mode;
use crate::policy::Placement;
use crate::refusal::{Refusal, RefusalKind};
use crate::types::{
    DiskFile, FinishReason, PrefixIndex, Request, RequestSampling, SchedulerConfig,
    MAX_POOL_ENTRIES, MAX_PROMPT_TOKENS, MAX_SALT_BYTES, MAX_STOP_TOKENS,
};
use om_ir::digest::Digest32;
use om_ir::text::{Span, SpanKind};
use om_ir::OmError;

/// First bytes of an input body.
pub const INPUT_MAGIC: &[u8; 14] = b"om-sched-input";
/// First bytes of a decision body.
pub const DECISION_MAGIC: &[u8; 17] = b"om-sched-decision";
/// First bytes of a plan encoding.
pub const PLAN_MAGIC: &[u8; 13] = b"om-sched-plan";
/// The encoding version of decision bodies and plans.
pub const RECORD_VERSION: u16 = 1;
/// The encoding version of input bodies. Version 2 (packet DAG-2a) added the
/// config's `prefix_index` byte and the `SubmitTyped` event (0x09). Version 3
/// (packet SC-3) added the request's lane after its deadline. A log written
/// at an earlier version is refused by name (`refuse_old_input_version`),
/// never read as a malformed record (outside review of DAG-2a, N2) and never
/// read as if its requests held a lane: a version 2 submit has no lane, and
/// giving it one would put a value in the record that nobody sent.
pub const INPUT_VERSION: u16 = 3;

/// What each earlier input version lacks, for the refusal that names it.
const OLD_INPUT_VERSIONS: [(u16, &str); 2] = [
    (
        1,
        "it predates the config's prefix_index and the typed submit (packet DAG-2a)",
    ),
    (
        2,
        "it predates the request lane (packet SC-3); its submits carry no lane",
    ),
];

/// Refuses an input body written at an earlier version, by name. `bytes` is
/// the body from its start; `base` the offset of `bytes[0]` in its stream.
/// Answers `Ok` for anything that is not an earlier input version, which the
/// ordinary header check then reads or refuses.
pub(crate) fn refuse_old_input_version(bytes: &[u8], base: usize) -> Result<(), OmError> {
    let at = INPUT_MAGIC.len();
    if bytes.len() < at + 2 || &bytes[..at] != INPUT_MAGIC {
        return Ok(());
    }
    let v = u16::from_le_bytes([bytes[at], bytes[at + 1]]);
    match OLD_INPUT_VERSIONS.iter().find(|(old, _)| *old == v) {
        Some((_, why)) => Err(crate::codec::refuse(
            &format!("input version {v} is no longer read"),
            format!(
                "offset={}, version={v}, supported={INPUT_VERSION}; {why}",
                base + at
            ),
        )),
        None => Ok(()),
    }
}

const MAX_STEP_TOKENS: usize = MAX_SEQS_PER_PLAN * (MAX_DRAFTS + 1);
const MAX_BLOCK_TOKENS: usize = 1 << 20;

macro_rules! tagged {
    ($(#[$m:meta])* $name:ident { $( $(#[$vm:meta])* $v:ident = $c:literal ),* $(,)? }) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $name { $( $(#[$vm])* $v, )* }
        impl $name {
            /// The tag written to the log. Tag 0 is never used.
            pub const fn tag(self) -> u8 { match self { $( $name::$v => $c, )* } }
            /// The value a tag names.
            pub fn from_tag(tag: u8) -> Option<$name> {
                match tag { $( $c => Some($name::$v), )* _ => None }
            }
        }
    };
}

tagged! {
    /// Where a request was when it was cancelled.
    CancelState { Waiting = 1, Running = 2, InFlight = 3 }
}
tagged! {
    /// When a cancelled request's pages go back.
    Release { Now = 1, AtStepBoundary = 2 }
}
tagged! {
    /// Why a sequence is not in a step.
    SkipReason {
        /// The policy left it out.
        Declined = 1,
        /// The policy asked for more tokens than the step has left.
        OverBudget = 2,
        /// No page could be found for it, and nothing could be preempted.
        PagesShort = 3,
    }
}
tagged! {
    /// What stopped the batch from taking more sequences.
    PlanLimit {
        /// Every runnable sequence was considered.
        Runnable = 1,
        /// `max_seqs_per_step` was reached.
        SeqCap = 2,
        /// The token budget was spent.
        TokenBudget = 3,
    }
}
tagged! {
    /// Why no plan was built.
    NoPlanReason {
        /// A step is still in flight.
        InFlight = 1,
        /// Nothing is waiting or running.
        Idle = 2,
        /// Work exists and nothing could be planned. Not expected; the log
        /// says so when it happens.
        Stalled = 3,
        /// Packet ASYNC-1. A step ahead was asked for with no step in
        /// flight: the driver asks with `RequestStep` instead.
        NothingInFlight = 4,
        /// Packet ASYNC-1. The result of the step in flight can change the
        /// next plan (a request waits for admission, a prefill continues,
        /// recurrent state, the typed index, drafts, a forced reply, a
        /// sequence that ends by length or is cancelled, or pages that only an
        /// eviction or a preemption could give), so it is planned after the
        /// result.
        AheadUnsafe = 5,
    }
}
tagged! {
    /// Why an eviction round ended.
    EvictStop {
        /// The pages wanted were freed.
        Satisfied = 1,
        /// No cached leaf block could be evicted.
        NoCandidates = 2,
        /// The policy named nothing usable.
        NoUsableVictim = 3,
        /// The round freed pages and more are wanted; another round follows.
        More = 4,
    }
}
tagged! {
    /// What became of one named victim.
    VictimOutcome {
        Evicted = 1,
        /// The policy named this candidate twice; the second is refused.
        Duplicate = 2,
    }
}

impl Placement {
    /// The tag written to the log.
    pub const fn tag(self) -> u8 {
        match self {
            Placement::Host => 1,
            Placement::Drop => 2,
        }
    }
    /// The placement a tag names.
    pub fn from_tag(tag: u8) -> Option<Placement> {
        match tag {
            1 => Some(Placement::Host),
            2 => Some(Placement::Drop),
            _ => None,
        }
    }
}

/// One victim of an eviction round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VictimRecord {
    pub page: PageRef,
    pub hash: [u8; 32],
    /// What the policy asked for.
    pub requested: Placement,
    /// Whether the request was carried out. `Host` is never honoured here.
    pub honoured: bool,
    pub outcome: VictimOutcome,
}

/// One sequence of a planned step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanEntry {
    pub seq_id: u64,
    pub query_len: u32,
}

/// Everything that can change a decision of the core.
#[derive(Clone, Debug, PartialEq)]
pub enum InputEvent {
    /// The first input of every log: the configuration and the pool.
    Open {
        config: SchedulerConfig,
        pages: Vec<PageRef>,
        snapshots: Vec<SnapRef>,
    },
    /// A request arrives. Its place in the log is its arrival order.
    Submit(Request),
    /// The caller cancels a request, waiting or running.
    Cancel { request: u64 },
    /// The caller's logical clock advanced to `now`. Never below the last tick.
    Tick { now: u64 },
    /// The driver asks for the next step.
    RequestStep,
    /// Packet ASYNC-1 (ONE_MIND.md §3.4.1.1). The driver asks for the step
    /// after the one in flight, to be planned before that step's result is
    /// known. Planned only where the result cannot change the plan a
    /// `RequestStep` after it would build (see `SchedulerCore`); otherwise
    /// answered `NoPlan`.
    RequestStepAhead,
    /// The engine's result for the step in flight.
    StepResult(StepResult),
    /// The step in flight failed as a whole.
    StepFailed { plan_id: u64, status: i32 },
    /// A restored block is put back into the prefix cache.
    Adopt {
        parent: Option<[u8; 32]>,
        tokens: Vec<u32>,
        salt: Vec<u8>,
        with_snapshot: bool,
    },
    /// A request arrives with the typed spans that tile its prompt (packet
    /// DAG-2). Only under `PrefixIndex::Dag`.
    SubmitTyped { request: Request, spans: Vec<Span> },
    /// Stage OFF (ONE_MIND.md §3.4.5.6). The driver confirms that the
    /// evicted checkpoint of block `hash`, which the core asked it to spill,
    /// is on disk. Only under `spill_snapshots`.
    Spilled { hash: [u8; 32] },
    /// Stage OFF, page runs. The driver confirms that the evicted page of
    /// block `hash`, which the core asked it to spill, is on disk. Only
    /// under `spill_snapshots`.
    PageSpilled { hash: [u8; 32] },
    /// Packet MEM-2. The folder of restore points may hold `bytes`; a page
    /// file weighs `page_bytes` and a checkpoint file `snapshot_bytes`
    /// (tag 0x0d).
    DiskBudget {
        bytes: u64,
        page_bytes: u64,
        snapshot_bytes: u64,
    },
}

/// One thing the core decided because of an input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Decision {
    /// The core opened with this many pages and snapshots.
    Opened { pages: u32, snapshots: u32 },
    /// The input was refused and changed nothing.
    Refused { refusal: Refusal },
    /// A request was queued at `position` (its place in the waiting queue).
    Queued {
        request: u64,
        position: u32,
        prompt_len: u32,
        max_new: u32,
    },
    /// A waiting request was admitted to run: the front one, unless an
    /// `AdmittedAhead` for it was written just before.
    Admitted {
        request: u64,
        requeued: bool,
        hit_tokens: u32,
        hit_blocks: u32,
        pages_needed: u32,
        pages_free: u32,
        snapshots_needed: u32,
        snapshots_free: u32,
    },
    /// A request was held. Under head-of-line admission it is the front one
    /// and everything behind it waits; under an admission order the next
    /// request of the order is still considered.
    Held {
        request: u64,
        pages_needed: u32,
        pages_free: u32,
        snapshots_needed: u32,
        snapshots_free: u32,
    },
    /// One eviction round.
    Evicted {
        need: u32,
        candidates: u32,
        victims: Vec<VictimRecord>,
        stop: EvictStop,
    },
    /// Cached recurrent snapshots dropped to free slots.
    SnapshotsEvicted { need: u32, evicted: Vec<[u8; 32]> },
    /// Pages granted to a sequence, lazily.
    Granted { seq: u64, pages: Vec<PageRef> },
    /// A running sequence was put back in the queue to free its pages.
    Preempted {
        victim: u64,
        for_seq: u64,
        pages_freed: u32,
        snapshots_freed: u32,
        generated: u32,
        /// How often this request has now been preempted (the thrash count).
        times: u32,
    },
    /// A sequence is not in this step.
    Skipped { seq: u64, reason: SkipReason },
    /// A step was planned.
    Planned {
        plan_id: u64,
        entries: Vec<PlanEntry>,
        token_budget: u32,
        tokens: u32,
        limit: PlanLimit,
        /// SHA-256 of the plan's canonical encoding.
        digest: Digest32,
    },
    /// No plan was built.
    NoPlan { reason: NoPlanReason },
    /// The result of a step was validated and applied.
    StepApplied {
        plan_id: u64,
        sequences: u32,
        tokens_out: u32,
        blocks_cached: u32,
        snapshots_cached: u32,
        finished: u32,
    },
    /// A whole step failed and its sequences were finished.
    StepFailed {
        plan_id: u64,
        status: i32,
        sequences: u32,
    },
    /// A request is being cancelled or has expired.
    Cancelling {
        request: u64,
        state: CancelState,
        release: Release,
    },
    /// A request finished and its resources went back.
    Finished {
        request: u64,
        reason: FinishReason,
        generated: u32,
        steps: u32,
        pages_released: u32,
        snapshots_released: u32,
    },
    /// The logical clock advanced; `expired` requests passed their deadline.
    Ticked { now: u64, expired: u32 },
    /// A restored block was cached.
    Adopted {
        hash: [u8; 32],
        page: PageRef,
        snapshot: SnapRef,
    },
    /// An internal invariant broke, or a policy answered outside its options;
    /// the core stopped and refuses everything after this.
    Faulted { refusal: Refusal },
    /// Packet SC-2. The request at index `index > 0` of the waiting queue
    /// was admitted ahead of the `index` requests in front of it (bounded
    /// skip-ahead or class order). Written just before its `Admitted`, and
    /// only under a policy with an admission order
    /// ([`crate::policy::Policy::admission_order`]): a log made under any
    /// other policy holds no tag 20, so its bytes did not change.
    AdmittedAhead { request: u64, index: u32, class: u8 },
    /// Packet SC-4. The policy answered a width ([`crate::policy::Policy::width`]),
    /// from 1 to `max_running`. Written only when a policy answers one: a
    /// log made under a policy that does not holds no tag 21.
    Width { width: u32 },
    /// Packet INT-7. The plan being built holds `drafts` drafts after the
    /// query token of `seq` (tag 26). Written before that plan's `Planned`,
    /// after any page the drafts were granted, and only when the policy
    /// drafted: a log made under a
    /// policy that does not draft holds no tag 26.
    Drafted { seq: u64, drafts: u32 },
    /// Stage OFF. The checkpoint of block `hash` is on disk (tag 22). Only a
    /// run with `spill_snapshots` writes tags 22 and 23.
    SnapshotSpilled { hash: [u8; 32] },
    /// Stage OFF. `request` was admitted on a spilled checkpoint, which goes
    /// back into slot `snap` (tag 23).
    SnapshotRestored {
        request: u64,
        hash: [u8; 32],
        snap: SnapRef,
    },
    /// Stage OFF, page runs. The page of block `hash` is on disk (tag 24).
    PageSpilled { hash: [u8; 32] },
    /// Stage OFF, page runs. `request` was admitted on a prefix that runs
    /// through spilled block `hash`, whose bytes go back into `page`
    /// (tag 25).
    PageRestored {
        request: u64,
        hash: [u8; 32],
        page: PageRef,
    },
    /// Packet MEM-2. The file of block `hash` was dropped from the disk
    /// (tag 27, then 1 for a checkpoint or 2 for a page).
    SpilledDropped { hash: [u8; 32], file: DiskFile },
}

// ------------------------------------------------------------------ writing

fn put_refusal(w: &mut Writer, r: &Refusal) {
    w.u8(r.kind.code());
    w.u64(r.request);
    for d in r.detail {
        w.u64(d);
    }
}

fn get_refusal(r: &mut Reader<'_>) -> Result<Refusal, OmError> {
    let kat = r.at();
    let code = r.u8("refusal kind")?;
    let kind =
        RefusalKind::from_code(code).ok_or_else(|| r.unknown_tag("refusal kind", kat, code))?;
    let request = r.u64("request")?;
    let detail = [r.u64("detail 0")?, r.u64("detail 1")?, r.u64("detail 2")?];
    Ok(Refusal::new(kind, request, detail))
}

fn put_page(w: &mut Writer, p: &PageRef) {
    w.u32(p.index);
    w.u32(p.generation);
}

fn put_snap(w: &mut Writer, s: &SnapRef) {
    w.u32(s.index);
    w.u32(s.generation);
}

fn put_opt_digest(w: &mut Writer, d: &Option<[u8; 32]>) {
    match d {
        None => w.u8(0x01),
        Some(d) => {
            w.u8(0x02);
            w.raw(d);
        }
    }
}

/// Set in the config's `prefix_index` byte when `piece_tokens` follows it.
const PIECES: u8 = 0x10;

fn put_config(w: &mut Writer, c: &SchedulerConfig) {
    w.u32(c.page_tokens);
    w.u32(c.page_count);
    w.u32(c.snapshot_count);
    w.u32(c.vocab_size);
    w.bool(c.has_recurrent);
    w.u32(c.mode.raw());
    w.u32(c.max_running);
    w.u32(c.max_seqs_per_step);
    w.u32(c.token_budget);
    w.u32(c.prefill_chunk);
    w.bool(c.prefix_cache);
    w.u32(c.max_waiting);
    // One byte for restart persistence and stage OFF's spill: 0x01 neither
    // and 0x02 persist are the bool this byte was, so every log before
    // stage OFF reads the same; 0x03 is spill and 0x04 both. Both on is
    // refused at open, so no log holds 0x04; the reader takes it back all
    // the same, so the codec round-trips every config and opening one so
    // read is refused there, by name.
    w.u8(match (c.persist, c.spill_snapshots) {
        (false, false) => 0x01,
        (true, false) => 0x02,
        (false, true) => 0x03,
        (true, true) => 0x04,
    });
    // Packet SV-2, ONE_MIND.md §8.4.9. Absent is not a default stride.
    match c.checkpoint_stride {
        None => w.u8(0x01),
        Some(s) => {
            // Packet MEM-6: 0x02 is a run that also kept prompt-end states.
            w.u8(if c.prompt_end_states { 0x02 } else { 0x03 });
            w.u32(s);
        }
    }
    // Packet DAG-2, ONE_MIND.md §8.4.13. With PIECES added, the length of a
    // piece follows (PR-PIECE-PLAN); without it, the byte is what it was.
    match c.piece_tokens {
        None => w.u8(c.prefix_index.raw()),
        Some(n) => {
            w.u8(c.prefix_index.raw() | PIECES);
            w.u32(n);
        }
    }
}

fn put_spans(w: &mut Writer, spans: &[Span]) {
    w.u32(spans.len() as u32);
    for s in spans {
        w.u8(s.kind.index() as u8);
        w.u32(s.start);
        w.u32(s.end);
    }
}

fn get_spans(r: &mut Reader<'_>) -> Result<Vec<Span>, OmError> {
    let at = r.at();
    let n = r.u32("span count")? as usize;
    if n > MAX_PROMPT_TOKENS {
        return Err(r.refuse_at(at, "too many spans", format!("spans={n}")));
    }
    let mut v = Vec::with_capacity(n.min(4096));
    for _ in 0..n {
        let at = r.at();
        let k = r.u8("span kind")?;
        let kind = SpanKind::ALL
            .get(k as usize)
            .copied()
            .ok_or_else(|| r.unknown_tag("span kind", at, k))?;
        v.push(Span {
            kind,
            start: r.u32("span start")?,
            end: r.u32("span end")?,
        });
    }
    Ok(v)
}

fn put_request(w: &mut Writer, r: &Request) {
    w.u64(r.id);
    w.u32s(&r.prompt);
    w.u32(r.max_new_tokens);
    match r.sampling {
        RequestSampling::Greedy => w.u8(0x01),
        RequestSampling::Seeded {
            seed,
            temperature,
            top_p,
            top_k,
        } => {
            w.u8(0x02);
            w.u64(seed);
            w.f32(temperature);
            w.f32(top_p);
            w.u32(top_k);
        }
        // Packet SYS-1. A tag the earlier input version-3 readers refuse by
        // name (`unknown tag`); no byte string they accept changes meaning,
        // so the version stays 3 and every recorded log still reads.
        RequestSampling::Forced(ref tokens) => {
            w.u8(0x03);
            w.u32s(tokens);
        }
    }
    w.u32s(&r.stop_tokens);
    w.bytes(&r.cache_salt);
    match r.deadline {
        None => w.u8(0x01),
        Some(t) => {
            w.u8(0x02);
            w.u64(t);
        }
    }
    let mut lane = Vec::with_capacity(om_ir::lane::LANE_MAX_BYTES);
    r.lane.encode_into(&mut lane);
    w.raw(&lane);
}

fn put_seq_result(w: &mut Writer, s: &SeqResult) {
    w.u64(s.seq_id);
    w.u32(s.token_offset);
    w.u32(s.token_count);
    w.u32(s.accepted_drafts);
    w.i32(s.status);
    put_snap(w, &s.snapshot_out);
}

fn put_step_result(w: &mut Writer, s: &StepResult) {
    w.u64(s.plan_id);
    w.i32(s.status);
    w.len(s.seqs.len());
    for row in &s.seqs {
        put_seq_result(w, row);
    }
    w.u32s(&s.tokens);
    w.u64(s.encode_ns);
    w.u64(s.gpu_ns);
    w.raw(&s.receipt_sha256);
}

fn put_reason(w: &mut Writer, r: &FinishReason) {
    match r {
        FinishReason::Length => w.u8(1),
        FinishReason::Stop => w.u8(2),
        FinishReason::Engine(s) => {
            w.u8(3);
            w.i32(*s);
        }
        FinishReason::StepFailed(s) => {
            w.u8(4);
            w.i32(*s);
        }
        FinishReason::Cancelled => w.u8(5),
        FinishReason::Deadline => w.u8(6),
        FinishReason::PoolExhausted => w.u8(7),
    }
}

impl InputEvent {
    /// The canonical encoding of the event (the `event` production).
    pub(crate) fn encode_into(&self, w: &mut Writer) {
        match self {
            InputEvent::Open {
                config,
                pages,
                snapshots,
            } => {
                w.u8(0x01);
                put_config(w, config);
                w.len(pages.len());
                for p in pages {
                    put_page(w, p);
                }
                w.len(snapshots.len());
                for s in snapshots {
                    put_snap(w, s);
                }
            }
            InputEvent::Submit(r) => {
                w.u8(0x02);
                put_request(w, r);
            }
            InputEvent::Cancel { request } => {
                w.u8(0x03);
                w.u64(*request);
            }
            InputEvent::Tick { now } => {
                w.u8(0x04);
                w.u64(*now);
            }
            InputEvent::RequestStep => w.u8(0x05),
            InputEvent::RequestStepAhead => w.u8(0x0a),
            InputEvent::StepResult(s) => {
                w.u8(0x06);
                put_step_result(w, s);
            }
            InputEvent::StepFailed { plan_id, status } => {
                w.u8(0x07);
                w.u64(*plan_id);
                w.i32(*status);
            }
            InputEvent::Adopt {
                parent,
                tokens,
                salt,
                with_snapshot,
            } => {
                w.u8(0x08);
                put_opt_digest(w, parent);
                w.u32s(tokens);
                w.bytes(salt);
                w.bool(*with_snapshot);
            }
            InputEvent::SubmitTyped { request, spans } => {
                w.u8(0x09);
                put_request(w, request);
                put_spans(w, spans);
            }
            InputEvent::Spilled { hash } => {
                w.u8(0x0b);
                w.raw(hash);
            }
            InputEvent::PageSpilled { hash } => {
                w.u8(0x0c);
                w.raw(hash);
            }
            InputEvent::DiskBudget {
                bytes,
                page_bytes,
                snapshot_bytes,
            } => {
                w.u8(0x0d);
                w.u64(*bytes);
                w.u64(*page_bytes);
                w.u64(*snapshot_bytes);
            }
        }
    }
}

impl Decision {
    /// The canonical encoding of the decision.
    pub(crate) fn encode_into(&self, w: &mut Writer) {
        match self {
            Decision::Opened { pages, snapshots } => {
                put_opened(w, *pages, *snapshots);
            }
            Decision::Refused { refusal } => {
                put_refused(w, refusal);
            }
            Decision::Queued {
                request,
                position,
                prompt_len,
                max_new,
            } => {
                put_queued(w, *request, *position, *prompt_len, *max_new);
            }
            Decision::Admitted {
                request,
                requeued,
                hit_tokens,
                hit_blocks,
                pages_needed,
                pages_free,
                snapshots_needed,
                snapshots_free,
            } => {
                put_admitted(
                    w,
                    *request,
                    *requeued,
                    *hit_tokens,
                    *hit_blocks,
                    *pages_needed,
                    *pages_free,
                    *snapshots_needed,
                    *snapshots_free,
                );
            }
            Decision::Held {
                request,
                pages_needed,
                pages_free,
                snapshots_needed,
                snapshots_free,
            } => {
                put_held(
                    w,
                    *request,
                    *pages_needed,
                    *pages_free,
                    *snapshots_needed,
                    *snapshots_free,
                );
            }
            Decision::Evicted {
                need,
                candidates,
                victims,
                stop,
            } => {
                put_evicted(w, *need, *candidates, victims, *stop);
            }
            Decision::SnapshotsEvicted { need, evicted } => {
                put_snapshots_evicted(w, *need, evicted);
            }
            Decision::Granted { seq, pages } => {
                put_granted(w, *seq, pages);
            }
            Decision::Preempted {
                victim,
                for_seq,
                pages_freed,
                snapshots_freed,
                generated,
                times,
            } => {
                put_preempted(
                    w,
                    *victim,
                    *for_seq,
                    *pages_freed,
                    *snapshots_freed,
                    *generated,
                    *times,
                );
            }
            Decision::Skipped { seq, reason } => {
                put_skipped(w, *seq, *reason);
            }
            Decision::Planned {
                plan_id,
                entries,
                token_budget,
                tokens,
                limit,
                digest,
            } => {
                put_planned(w, *plan_id, entries, *token_budget, *tokens, *limit, digest);
            }
            Decision::NoPlan { reason } => {
                put_no_plan(w, *reason);
            }
            Decision::StepApplied {
                plan_id,
                sequences,
                tokens_out,
                blocks_cached,
                snapshots_cached,
                finished,
            } => {
                put_step_applied(
                    w,
                    *plan_id,
                    *sequences,
                    *tokens_out,
                    *blocks_cached,
                    *snapshots_cached,
                    *finished,
                );
            }
            Decision::StepFailed {
                plan_id,
                status,
                sequences,
            } => {
                put_step_failed(w, *plan_id, *status, *sequences);
            }
            Decision::Cancelling {
                request,
                state,
                release,
            } => {
                put_cancelling(w, *request, *state, *release);
            }
            Decision::Finished {
                request,
                reason,
                generated,
                steps,
                pages_released,
                snapshots_released,
            } => {
                put_finished(
                    w,
                    *request,
                    reason,
                    *generated,
                    *steps,
                    *pages_released,
                    *snapshots_released,
                );
            }
            Decision::Ticked { now, expired } => {
                put_ticked(w, *now, *expired);
            }
            Decision::Adopted {
                hash,
                page,
                snapshot,
            } => {
                put_adopted(w, hash, page, snapshot);
            }
            Decision::AdmittedAhead {
                request,
                index,
                class,
            } => {
                put_admitted_ahead(w, *request, *index, *class);
            }
            Decision::Width { width } => {
                put_width(w, *width);
            }
            Decision::Drafted { seq, drafts } => {
                w.u8(26);
                w.u64(*seq);
                w.u32(*drafts);
            }
            Decision::SnapshotSpilled { hash } => {
                w.u8(22);
                w.raw(hash);
            }
            Decision::SnapshotRestored {
                request,
                hash,
                snap,
            } => {
                w.u8(23);
                w.u64(*request);
                w.raw(hash);
                put_snap(w, snap);
            }
            Decision::PageSpilled { hash } => {
                w.u8(24);
                w.raw(hash);
            }
            Decision::PageRestored {
                request,
                hash,
                page,
            } => {
                w.u8(25);
                w.u64(*request);
                w.raw(hash);
                put_page(w, page);
            }
            Decision::SpilledDropped { hash, file } => {
                w.u8(27);
                w.u8(match file {
                    DiskFile::Snapshot => 1,
                    DiskFile::Page => 2,
                });
                w.raw(hash);
            }
            Decision::Faulted { refusal } => {
                put_faulted(w, refusal);
            }
        }
    }
}

fn put_opened(w: &mut Writer, pages: u32, snapshots: u32) {
    w.u8(1);
    w.u32(pages);
    w.u32(snapshots);
}

fn put_refused(w: &mut Writer, refusal: &Refusal) {
    w.u8(2);
    put_refusal(w, refusal);
}

fn put_queued(w: &mut Writer, request: u64, position: u32, prompt_len: u32, max_new: u32) {
    w.u8(3);
    w.u64(request);
    w.u32(position);
    w.u32(prompt_len);
    w.u32(max_new);
}

#[allow(clippy::too_many_arguments)]
fn put_admitted(
    w: &mut Writer,
    request: u64,
    requeued: bool,
    hit_tokens: u32,
    hit_blocks: u32,
    pages_needed: u32,
    pages_free: u32,
    snapshots_needed: u32,
    snapshots_free: u32,
) {
    w.u8(4);
    w.u64(request);
    w.bool(requeued);
    w.u32(hit_tokens);
    w.u32(hit_blocks);
    w.u32(pages_needed);
    w.u32(pages_free);
    w.u32(snapshots_needed);
    w.u32(snapshots_free);
}

fn put_held(
    w: &mut Writer,
    request: u64,
    pages_needed: u32,
    pages_free: u32,
    snapshots_needed: u32,
    snapshots_free: u32,
) {
    w.u8(5);
    w.u64(request);
    w.u32(pages_needed);
    w.u32(pages_free);
    w.u32(snapshots_needed);
    w.u32(snapshots_free);
}

fn put_evicted(
    w: &mut Writer,
    need: u32,
    candidates: u32,
    victims: &[VictimRecord],
    stop: EvictStop,
) {
    w.u8(6);
    w.u32(need);
    w.u32(candidates);
    w.len(victims.len());
    for v in victims {
        put_page(w, &v.page);
        w.raw(&v.hash);
        w.u8(v.requested.tag());
        w.bool(v.honoured);
        w.u8(v.outcome.tag());
    }
    w.u8(stop.tag());
}

fn put_snapshots_evicted(w: &mut Writer, need: u32, evicted: &[[u8; 32]]) {
    w.u8(7);
    w.u32(need);
    w.len(evicted.len());
    for h in evicted {
        w.raw(h);
    }
}

fn put_granted(w: &mut Writer, seq: u64, pages: &[PageRef]) {
    w.u8(8);
    w.u64(seq);
    w.len(pages.len());
    for p in pages {
        put_page(w, p);
    }
}

fn put_preempted(
    w: &mut Writer,
    victim: u64,
    for_seq: u64,
    pages_freed: u32,
    snapshots_freed: u32,
    generated: u32,
    times: u32,
) {
    w.u8(9);
    w.u64(victim);
    w.u64(for_seq);
    w.u32(pages_freed);
    w.u32(snapshots_freed);
    w.u32(generated);
    w.u32(times);
}

fn put_skipped(w: &mut Writer, seq: u64, reason: SkipReason) {
    w.u8(10);
    w.u64(seq);
    w.u8(reason.tag());
}

fn put_planned(
    w: &mut Writer,
    plan_id: u64,
    entries: &[PlanEntry],
    token_budget: u32,
    tokens: u32,
    limit: PlanLimit,
    digest: &Digest32,
) {
    w.u8(11);
    w.u64(plan_id);
    w.len(entries.len());
    for e in entries {
        w.u64(e.seq_id);
        w.u32(e.query_len);
    }
    w.u32(token_budget);
    w.u32(tokens);
    w.u8(limit.tag());
    w.digest(digest);
}

fn put_no_plan(w: &mut Writer, reason: NoPlanReason) {
    w.u8(12);
    w.u8(reason.tag());
}

fn put_step_applied(
    w: &mut Writer,
    plan_id: u64,
    sequences: u32,
    tokens_out: u32,
    blocks_cached: u32,
    snapshots_cached: u32,
    finished: u32,
) {
    w.u8(13);
    w.u64(plan_id);
    w.u32(sequences);
    w.u32(tokens_out);
    w.u32(blocks_cached);
    w.u32(snapshots_cached);
    w.u32(finished);
}

fn put_step_failed(w: &mut Writer, plan_id: u64, status: i32, sequences: u32) {
    w.u8(14);
    w.u64(plan_id);
    w.i32(status);
    w.u32(sequences);
}

fn put_cancelling(w: &mut Writer, request: u64, state: CancelState, release: Release) {
    w.u8(15);
    w.u64(request);
    w.u8(state.tag());
    w.u8(release.tag());
}

fn put_finished(
    w: &mut Writer,
    request: u64,
    reason: &FinishReason,
    generated: u32,
    steps: u32,
    pages_released: u32,
    snapshots_released: u32,
) {
    w.u8(16);
    w.u64(request);
    put_reason(w, reason);
    w.u32(generated);
    w.u32(steps);
    w.u32(pages_released);
    w.u32(snapshots_released);
}

fn put_ticked(w: &mut Writer, now: u64, expired: u32) {
    w.u8(17);
    w.u64(now);
    w.u32(expired);
}

fn put_adopted(w: &mut Writer, hash: &[u8; 32], page: &PageRef, snapshot: &SnapRef) {
    w.u8(18);
    w.raw(hash);
    put_page(w, page);
    put_snap(w, snapshot);
}

fn put_admitted_ahead(w: &mut Writer, request: u64, index: u32, class: u8) {
    w.u8(20);
    w.u64(request);
    w.u32(index);
    w.u8(class);
}

fn put_width(w: &mut Writer, width: u32) {
    w.u8(21);
    w.u32(width);
}

fn put_faulted(w: &mut Writer, refusal: &Refusal) {
    w.u8(19);
    put_refusal(w, refusal);
}

impl StepPlan {
    /// The canonical encoding of the plan (the `plan` production). Its
    /// SHA-256 is the plan digest that the log records and that two runs
    /// compare.
    pub fn encode(&self) -> Vec<u8> {
        let mut w = Writer::default();
        w.raw(PLAN_MAGIC);
        w.u16(RECORD_VERSION);
        w.u32(self.abi_version());
        w.u32(self.mode());
        w.u64(self.plan_id());
        w.len(self.seqs().len());
        for s in self.seqs() {
            w.u64(s.seq_id);
            w.u32(s.query_len);
            w.u32(s.context_len);
            w.u32(s.first_position);
            w.u32(s.block_offset);
            w.u32(s.block_count);
            w.u32(s.flags);
            put_snap(&mut w, &s.snapshot_in);
            put_snap(&mut w, &s.snapshot_out);
            w.u32(s.sample.kind);
            w.f32(s.sample.temperature);
            w.f32(s.sample.top_p);
            w.u32(s.sample.top_k);
            w.u64(s.sample.seed);
            w.u32(s.draft_offset);
            w.u32(s.draft_count);
            w.u32(s.emit_logits);
            w.u32(s.reserved);
            w.u32(s.embed_offset);
            w.u32(s.embed_count);
        }
        w.u32s(self.tokens());
        w.u32s(self.cu_seqlens());
        w.len(self.block_table().len());
        for p in self.block_table() {
            put_page(&mut w, p);
        }
        w.u32s(self.draft_tokens());
        w.len(self.embed_spans().len());
        for e in self.embed_spans() {
            w.u32(e.query_offset);
            w.u32(e.rows);
            w.u32(e.embed.index);
            w.u32(e.embed.generation);
            w.u32(e.embed_row);
            w.u32(e.reserved);
        }
        w.u32(self.reserved_v3());
        w.0
    }
}

// ------------------------------------------------------------------ reading

fn get_page(r: &mut Reader<'_>) -> Result<PageRef, OmError> {
    Ok(PageRef {
        index: r.u32("page index")?,
        generation: r.u32("page generation")?,
    })
}

fn get_snap(r: &mut Reader<'_>) -> Result<SnapRef, OmError> {
    Ok(SnapRef {
        index: r.u32("snapshot index")?,
        generation: r.u32("snapshot generation")?,
    })
}

fn get_hash(r: &mut Reader<'_>, field: &str) -> Result<[u8; 32], OmError> {
    Ok(r.digest(field)?.0)
}

fn get_opt_digest(r: &mut Reader<'_>, field: &str) -> Result<Option<[u8; 32]>, OmError> {
    let at = r.at();
    match r.u8(field)? {
        0x01 => Ok(None),
        0x02 => Ok(Some(get_hash(r, field)?)),
        tag => Err(r.unknown_tag(field, at, tag)),
    }
}

fn get_config(r: &mut Reader<'_>) -> Result<SchedulerConfig, OmError> {
    let page_tokens = r.u32("page_tokens")?;
    let page_count = r.u32("page_count")?;
    let snapshot_count = r.u32("snapshot_count")?;
    let vocab_size = r.u32("vocab_size")?;
    let has_recurrent = r.bool("has_recurrent")?;
    let at = r.at();
    let raw = r.u32("mode")?;
    let mode = Mode::from_raw(raw)
        .ok_or_else(|| r.refuse_at(at, "unknown mode", format!("mode={raw}")))?;
    let max_running = r.u32("max_running")?;
    let max_seqs_per_step = r.u32("max_seqs_per_step")?;
    let token_budget = r.u32("token_budget")?;
    let prefill_chunk = r.u32("prefill_chunk")?;
    let prefix_cache = r.bool("prefix_cache")?;
    let max_waiting = r.u32("max_waiting")?;
    let at = r.at();
    let (persist, spill_snapshots) = match r.u8("persistence")? {
        0x01 => (false, false),
        0x02 => (true, false),
        0x03 => (false, true),
        0x04 => (true, true),
        tag => return Err(r.unknown_tag("persistence", at, tag)),
    };
    let at = r.at();
    let (checkpoint_stride, prompt_end_states) = match r.u8("checkpoint_stride")? {
        0x01 => (None, false),
        0x02 => (Some(r.u32("checkpoint_stride")?), true),
        0x03 => (Some(r.u32("checkpoint_stride")?), false),
        tag => return Err(r.unknown_tag("checkpoint_stride", at, tag)),
    };
    let at = r.at();
    let raw = r.u8("prefix_index")?;
    let prefix_index = PrefixIndex::from_raw(raw & !PIECES)
        .ok_or_else(|| r.unknown_tag("prefix_index", at, raw))?;
    let piece_tokens = match raw & PIECES {
        0 => None,
        _ => Some(r.u32("piece_tokens")?),
    };
    Ok(SchedulerConfig {
        page_tokens,
        page_count,
        snapshot_count,
        vocab_size,
        has_recurrent,
        mode,
        max_running,
        max_seqs_per_step,
        token_budget,
        prefill_chunk,
        prefix_cache,
        max_waiting,
        persist,
        spill_snapshots,
        checkpoint_stride,
        prompt_end_states,
        prefix_index,
        piece_tokens,
    })
}

fn get_request(r: &mut Reader<'_>) -> Result<Request, OmError> {
    let id = r.u64("request id")?;
    let prompt = r.u32s("prompt", MAX_PROMPT_TOKENS)?;
    let max_new_tokens = r.u32("max_new_tokens")?;
    let at = r.at();
    let sampling = match r.u8("sampling")? {
        0x01 => RequestSampling::Greedy,
        0x02 => RequestSampling::Seeded {
            seed: r.u64("seed")?,
            temperature: r.f32("temperature")?,
            top_p: r.f32("top_p")?,
            top_k: r.u32("top_k")?,
        },
        0x03 => RequestSampling::Forced(r.u32s("forced tokens", MAX_PROMPT_TOKENS)?),
        tag => return Err(r.unknown_tag("sampling", at, tag)),
    };
    let stop_tokens = r.u32s("stop tokens", MAX_STOP_TOKENS)?;
    let cache_salt = r.bytes("cache salt", MAX_SALT_BYTES)?;
    let at = r.at();
    let deadline = match r.u8("deadline")? {
        0x01 => None,
        0x02 => Some(r.u64("deadline tick")?),
        tag => return Err(r.unknown_tag("deadline", at, tag)),
    };
    let lane = r.lane()?;
    Ok(Request {
        id,
        prompt,
        max_new_tokens,
        sampling,
        stop_tokens,
        cache_salt,
        deadline,
        lane,
    })
}

fn get_step_result(r: &mut Reader<'_>) -> Result<StepResult, OmError> {
    let plan_id = r.u64("plan id")?;
    let status = r.i32("status")?;
    let n = r.count("result rows", 32, MAX_SEQS_PER_PLAN)?;
    let mut seqs = Vec::with_capacity(n);
    for _ in 0..n {
        seqs.push(SeqResult {
            seq_id: r.u64("seq id")?,
            token_offset: r.u32("token offset")?,
            token_count: r.u32("token count")?,
            accepted_drafts: r.u32("accepted drafts")?,
            status: r.i32("seq status")?,
            snapshot_out: get_snap(r)?,
        });
    }
    let tokens = r.u32s("result tokens", MAX_STEP_TOKENS)?;
    let encode_ns = r.u64("encode_ns")?;
    let gpu_ns = r.u64("gpu_ns")?;
    let receipt_sha256 = get_hash(r, "receipt digest")?;
    Ok(StepResult {
        plan_id,
        status,
        seqs,
        tokens,
        encode_ns,
        gpu_ns,
        receipt_sha256,
    })
}

fn get_reason(r: &mut Reader<'_>) -> Result<FinishReason, OmError> {
    let at = r.at();
    Ok(match r.u8("finish reason")? {
        1 => FinishReason::Length,
        2 => FinishReason::Stop,
        3 => FinishReason::Engine(r.i32("engine status")?),
        4 => FinishReason::StepFailed(r.i32("step status")?),
        5 => FinishReason::Cancelled,
        6 => FinishReason::Deadline,
        7 => FinishReason::PoolExhausted,
        tag => return Err(r.unknown_tag("finish reason", at, tag)),
    })
}

fn get_tagged<T>(
    r: &mut Reader<'_>,
    field: &str,
    from: impl Fn(u8) -> Option<T>,
) -> Result<T, OmError> {
    let at = r.at();
    let tag = r.u8(field)?;
    from(tag).ok_or_else(|| r.unknown_tag(field, at, tag))
}

impl InputEvent {
    /// Reads one event.
    pub(crate) fn decode_from(r: &mut Reader<'_>) -> Result<InputEvent, OmError> {
        let at = r.at();
        Ok(match r.u8("event")? {
            0x01 => {
                let config = get_config(r)?;
                let n = r.count("pages", 8, MAX_POOL_ENTRIES)?;
                let mut pages = Vec::with_capacity(n);
                for _ in 0..n {
                    pages.push(get_page(r)?);
                }
                let n = r.count("snapshots", 8, MAX_POOL_ENTRIES)?;
                let mut snapshots = Vec::with_capacity(n);
                for _ in 0..n {
                    snapshots.push(get_snap(r)?);
                }
                InputEvent::Open {
                    config,
                    pages,
                    snapshots,
                }
            }
            0x02 => InputEvent::Submit(get_request(r)?),
            0x03 => InputEvent::Cancel {
                request: r.u64("request")?,
            },
            0x04 => InputEvent::Tick { now: r.u64("now")? },
            0x05 => InputEvent::RequestStep,
            0x0a => InputEvent::RequestStepAhead,
            0x06 => InputEvent::StepResult(get_step_result(r)?),
            0x07 => InputEvent::StepFailed {
                plan_id: r.u64("plan id")?,
                status: r.i32("status")?,
            },
            0x08 => InputEvent::Adopt {
                parent: get_opt_digest(r, "parent")?,
                tokens: r.u32s("block tokens", MAX_BLOCK_TOKENS)?,
                salt: r.bytes("cache salt", MAX_SALT_BYTES)?,
                with_snapshot: r.bool("with_snapshot")?,
            },
            0x09 => InputEvent::SubmitTyped {
                request: get_request(r)?,
                spans: get_spans(r)?,
            },
            0x0b => InputEvent::Spilled {
                hash: get_hash(r, "block hash")?,
            },
            0x0c => InputEvent::PageSpilled {
                hash: get_hash(r, "block hash")?,
            },
            0x0d => InputEvent::DiskBudget {
                bytes: r.u64("bytes")?,
                page_bytes: r.u64("page_bytes")?,
                snapshot_bytes: r.u64("snapshot_bytes")?,
            },
            tag => return Err(r.unknown_tag("event", at, tag)),
        })
    }
}

impl Decision {
    /// Reads one decision.
    pub(crate) fn decode_from(r: &mut Reader<'_>) -> Result<Decision, OmError> {
        let at = r.at();
        Ok(match r.u8("decision")? {
            1 => Decision::Opened {
                pages: r.u32("pages")?,
                snapshots: r.u32("snapshots")?,
            },
            2 => Decision::Refused {
                refusal: get_refusal(r)?,
            },
            3 => Decision::Queued {
                request: r.u64("request")?,
                position: r.u32("position")?,
                prompt_len: r.u32("prompt_len")?,
                max_new: r.u32("max_new")?,
            },
            4 => Decision::Admitted {
                request: r.u64("request")?,
                requeued: r.bool("requeued")?,
                hit_tokens: r.u32("hit_tokens")?,
                hit_blocks: r.u32("hit_blocks")?,
                pages_needed: r.u32("pages_needed")?,
                pages_free: r.u32("pages_free")?,
                snapshots_needed: r.u32("snapshots_needed")?,
                snapshots_free: r.u32("snapshots_free")?,
            },
            5 => Decision::Held {
                request: r.u64("request")?,
                pages_needed: r.u32("pages_needed")?,
                pages_free: r.u32("pages_free")?,
                snapshots_needed: r.u32("snapshots_needed")?,
                snapshots_free: r.u32("snapshots_free")?,
            },
            6 => {
                let need = r.u32("need")?;
                let candidates = r.u32("candidates")?;
                let n = r.count("victims", 8 + 32 + 3, MAX_POOL_ENTRIES)?;
                let mut victims = Vec::with_capacity(n);
                for _ in 0..n {
                    let page = get_page(r)?;
                    let hash = get_hash(r, "victim hash")?;
                    let requested = get_tagged(r, "placement", Placement::from_tag)?;
                    let honoured = r.bool("honoured")?;
                    let outcome = get_tagged(r, "victim outcome", VictimOutcome::from_tag)?;
                    victims.push(VictimRecord {
                        page,
                        hash,
                        requested,
                        honoured,
                        outcome,
                    });
                }
                let stop = get_tagged(r, "evict stop", EvictStop::from_tag)?;
                Decision::Evicted {
                    need,
                    candidates,
                    victims,
                    stop,
                }
            }
            7 => {
                let need = r.u32("need")?;
                let n = r.count("evicted snapshots", 32, MAX_POOL_ENTRIES)?;
                let mut evicted = Vec::with_capacity(n);
                for _ in 0..n {
                    evicted.push(get_hash(r, "snapshot hash")?);
                }
                Decision::SnapshotsEvicted { need, evicted }
            }
            8 => {
                let seq = r.u64("seq")?;
                let n = r.count("granted pages", 8, MAX_POOL_ENTRIES)?;
                let mut pages = Vec::with_capacity(n);
                for _ in 0..n {
                    pages.push(get_page(r)?);
                }
                Decision::Granted { seq, pages }
            }
            9 => Decision::Preempted {
                victim: r.u64("victim")?,
                for_seq: r.u64("for_seq")?,
                pages_freed: r.u32("pages_freed")?,
                snapshots_freed: r.u32("snapshots_freed")?,
                generated: r.u32("generated")?,
                times: r.u32("times")?,
            },
            10 => Decision::Skipped {
                seq: r.u64("seq")?,
                reason: get_tagged(r, "skip reason", SkipReason::from_tag)?,
            },
            11 => {
                let plan_id = r.u64("plan_id")?;
                let n = r.count("entries", 12, MAX_SEQS_PER_PLAN)?;
                let mut entries = Vec::with_capacity(n);
                for _ in 0..n {
                    entries.push(PlanEntry {
                        seq_id: r.u64("entry seq")?,
                        query_len: r.u32("entry query_len")?,
                    });
                }
                Decision::Planned {
                    plan_id,
                    entries,
                    token_budget: r.u32("token_budget")?,
                    tokens: r.u32("tokens")?,
                    limit: get_tagged(r, "plan limit", PlanLimit::from_tag)?,
                    digest: r.digest("plan digest")?,
                }
            }
            12 => Decision::NoPlan {
                reason: get_tagged(r, "no-plan reason", NoPlanReason::from_tag)?,
            },
            13 => Decision::StepApplied {
                plan_id: r.u64("plan_id")?,
                sequences: r.u32("sequences")?,
                tokens_out: r.u32("tokens_out")?,
                blocks_cached: r.u32("blocks_cached")?,
                snapshots_cached: r.u32("snapshots_cached")?,
                finished: r.u32("finished")?,
            },
            14 => Decision::StepFailed {
                plan_id: r.u64("plan_id")?,
                status: r.i32("status")?,
                sequences: r.u32("sequences")?,
            },
            15 => Decision::Cancelling {
                request: r.u64("request")?,
                state: get_tagged(r, "cancel state", CancelState::from_tag)?,
                release: get_tagged(r, "release", Release::from_tag)?,
            },
            16 => Decision::Finished {
                request: r.u64("request")?,
                reason: get_reason(r)?,
                generated: r.u32("generated")?,
                steps: r.u32("steps")?,
                pages_released: r.u32("pages_released")?,
                snapshots_released: r.u32("snapshots_released")?,
            },
            17 => Decision::Ticked {
                now: r.u64("now")?,
                expired: r.u32("expired")?,
            },
            18 => Decision::Adopted {
                hash: get_hash(r, "block hash")?,
                page: get_page(r)?,
                snapshot: get_snap(r)?,
            },
            19 => Decision::Faulted {
                refusal: get_refusal(r)?,
            },
            20 => {
                let request = r.u64("request")?;
                let iat = r.at();
                let index = r.u32("index")?;
                if index == 0 {
                    return Err(r.refuse_at(
                        iat,
                        "an admission ahead is at a queue index above 0",
                        "index=0",
                    ));
                }
                let cat = r.at();
                let class = r.u8("class")?;
                if class > om_ir::lane::LaneClass::MAX.rank() {
                    return Err(r.refuse_at(
                        cat,
                        "an admission ahead names a class rank above the most a lane may have",
                        format!("class={class}, max={}", om_ir::lane::LaneClass::MAX.rank()),
                    ));
                }
                Decision::AdmittedAhead {
                    request,
                    index,
                    class,
                }
            }
            21 => {
                let cat = r.at();
                let width = r.u32("width")?;
                if width == 0 {
                    return Err(r.refuse_at(cat, "a width of zero is no width", "width=0"));
                }
                Decision::Width { width }
            }
            22 => Decision::SnapshotSpilled {
                hash: get_hash(r, "block hash")?,
            },
            23 => Decision::SnapshotRestored {
                request: r.u64("request")?,
                hash: get_hash(r, "block hash")?,
                snap: get_snap(r)?,
            },
            24 => Decision::PageSpilled {
                hash: get_hash(r, "block hash")?,
            },
            25 => Decision::PageRestored {
                request: r.u64("request")?,
                hash: get_hash(r, "block hash")?,
                page: get_page(r)?,
            },
            26 => {
                let seq = r.u64("sequence")?;
                let cat = r.at();
                let drafts = r.u32("drafts")?;
                if drafts == 0 {
                    return Err(r.refuse_at(cat, "no drafts is not written", "drafts=0"));
                }
                Decision::Drafted { seq, drafts }
            }
            27 => {
                let at = r.at();
                let file = match r.u8("file")? {
                    1 => DiskFile::Snapshot,
                    2 => DiskFile::Page,
                    tag => return Err(r.unknown_tag("file", at, tag)),
                };
                let hash = get_hash(r, "block hash")?;
                Decision::SpilledDropped { hash, file }
            }
            tag => return Err(r.unknown_tag("decision", at, tag)),
        })
    }
}

impl StepPlan {
    /// Reads a plan encoding back. The plan is not re-validated: a plan that
    /// is decoded is a plan that was encoded, and `build` is the only door to
    /// a new one. This exists so tests and tools can compare bytes.
    pub fn decode(bytes: &[u8]) -> Result<StepPlanParts, OmError> {
        let mut r = Reader::new(bytes, 0);
        r.header(PLAN_MAGIC, RECORD_VERSION, "plan")?;
        let abi_version = r.u32("abi_version")?;
        let mode = r.u32("mode")?;
        let plan_id = r.u64("plan_id")?;
        let n = r.count("seqs", 96, MAX_SEQS_PER_PLAN)?;
        let mut seqs = Vec::with_capacity(n);
        for _ in 0..n {
            seqs.push(SeqPlan {
                seq_id: r.u64("seq_id")?,
                query_len: r.u32("query_len")?,
                context_len: r.u32("context_len")?,
                first_position: r.u32("first_position")?,
                block_offset: r.u32("block_offset")?,
                block_count: r.u32("block_count")?,
                flags: r.u32("flags")?,
                snapshot_in: get_snap(&mut r)?,
                snapshot_out: get_snap(&mut r)?,
                sample: Sample {
                    kind: r.u32("sample kind")?,
                    temperature: r.f32("temperature")?,
                    top_p: r.f32("top_p")?,
                    top_k: r.u32("top_k")?,
                    seed: r.u64("seed")?,
                },
                draft_offset: r.u32("draft_offset")?,
                draft_count: r.u32("draft_count")?,
                emit_logits: r.u32("emit_logits")?,
                reserved: r.u32("reserved")?,
                embed_offset: r.u32("embed_offset")?,
                embed_count: r.u32("embed_count")?,
            });
        }
        let tokens = r.u32s("tokens", 1 << 20)?;
        let cu_seqlens = r.u32s("cu_seqlens", MAX_SEQS_PER_PLAN + 1)?;
        let n = r.count("block table", 8, 1 << 22)?;
        let mut block_table = Vec::with_capacity(n);
        for _ in 0..n {
            block_table.push(get_page(&mut r)?);
        }
        let draft_tokens = r.u32s("draft tokens", MAX_SEQS_PER_PLAN * MAX_DRAFTS)?;
        let n = r.count("embed spans", 24, 1 << 20)?;
        let mut embed_spans = Vec::with_capacity(n);
        for _ in 0..n {
            embed_spans.push(EmbedSpan {
                query_offset: r.u32("query_offset")?,
                rows: r.u32("rows")?,
                embed: EmbedRef {
                    index: r.u32("embed index")?,
                    generation: r.u32("embed generation")?,
                },
                embed_row: r.u32("embed_row")?,
                reserved: r.u32("reserved")?,
            });
        }
        let reserved_v3 = r.u32("reserved_v3")?;
        r.finish("plan")?;
        Ok(StepPlanParts {
            abi_version,
            mode,
            plan_id,
            seqs,
            tokens,
            cu_seqlens,
            block_table,
            draft_tokens,
            embed_spans,
            reserved_v3,
        })
    }
}

/// The fields of a decoded plan encoding, unchecked (see [`StepPlan::decode`]).
#[derive(Clone, Debug, PartialEq)]
pub struct StepPlanParts {
    pub abi_version: u32,
    pub mode: u32,
    pub plan_id: u64,
    pub seqs: Vec<SeqPlan>,
    pub tokens: Vec<u32>,
    pub cu_seqlens: Vec<u32>,
    pub block_table: Vec<PageRef>,
    pub draft_tokens: Vec<u32>,
    pub embed_spans: Vec<EmbedSpan>,
    pub reserved_v3: u32,
}
