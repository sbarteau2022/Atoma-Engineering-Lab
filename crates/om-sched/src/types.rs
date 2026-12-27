//! The scheduler's configuration, requests, finish reasons and counters.
//!
//! Provenance: `SchedulerConfig`, `Request`, `RequestSampling`,
//! `FinishReason`, `Completion` and `SchedStats` are the source's
//! (`sandbox/scheduler/src/rt/scheduler.rs:27-142` at commit e2ef7dc524). The
//! source's `StepBudget` (B4 weights) is not carried; see the crate
//! documentation. Added here: `max_waiting` (finding F6), `persist` (the
//! source's `set_persist` as a setting that the log records), a request
//! `deadline` in logical ticks (F6), and the finish reasons `Cancelled` (F5),
//! `Deadline` (F6), `StepFailed` (F1, F3) and `PoolExhausted` (F2).

use crate::abi::{PageRef, SnapRef};
use crate::determinism::Mode;
use crate::pages::BlockHash;
pub use om_ir::lane::{Lane, LaneClass};

/// Longest prompt, in tokens, that the encoding accepts.
pub const MAX_PROMPT_TOKENS: usize = 1 << 24;
/// Most stop tokens of one request.
pub const MAX_STOP_TOKENS: usize = 64;
/// Longest cache salt, in bytes.
pub const MAX_SALT_BYTES: usize = 1024;
/// Most pages or snapshots a pool may hold (bounds the `Open` record).
pub const MAX_POOL_ENTRIES: usize = 1 << 22;

/// Static scheduler configuration. `page_tokens`, `page_count`,
/// `snapshot_count`, `vocab_size` and `has_recurrent` must match the engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchedulerConfig {
    pub page_tokens: u32,
    pub page_count: u32,
    pub snapshot_count: u32,
    pub vocab_size: u32,
    pub has_recurrent: bool,
    pub mode: Mode,
    /// Sequences admitted at once. At most `max_seqs_per_step`, so every
    /// running sequence can be in a step (finding F17).
    pub max_running: u32,
    /// Sequences per step plan, at most 256.
    pub max_seqs_per_step: u32,
    /// Query tokens per step plan, at most 1,048,576 (finding F17).
    pub token_budget: u32,
    /// Prefill tokens per sequence per step.
    pub prefill_chunk: u32,
    /// PR-PIECE-PLAN (ONE_MIND.md §8.4.76). The pieces of a recurrent model's
    /// prompt end at every multiple of this, whole pages, and at the last page
    /// edge inside every span; a state is kept at each. `None` is a page a
    /// piece, the plan of every run before it. A reply's bits depend on the
    /// plan, so a server states the one its checkpoint was proven with.
    pub piece_tokens: Option<u32>,
    pub prefix_cache: bool,
    /// Most requests in the waiting queue before a submit is refused
    /// (finding F6). Preemption puts a request back into that queue whatever
    /// the limit, and it counts in the queue length a later submit is checked
    /// against.
    pub max_waiting: u32,
    /// Emit [`IoAction::PersistBlock`] and [`IoAction::PersistSnapshot`] for
    /// newly cached blocks and checkpoints.
    pub persist: bool,
    /// Packet GDN-REPLAY stage OFF (ONE_MIND.md §3.4.5.6). Keep evicted
    /// recurrent checkpoints off the device: an eviction asks the driver to
    /// copy the slot out ([`IoAction::SpillSnapshot`]), the driver confirms
    /// with [`crate::InputEvent::Spilled`], and a later prefix hit on a
    /// spilled checkpoint whose pages are still cached takes a fresh slot
    /// and asks for the bytes back ([`IoAction::RestoreSnapshot`]) instead
    /// of computing the prefix again. Evicted pages of such a run are spilled
    /// and restored too ([`IoAction::SpillPage`], [`IoAction::RestorePage`]).
    /// Needs a recurrent model, the prefix cache on and `persist` off. Off is
    /// every run before the packet, byte for byte.
    pub spill_snapshots: bool,
    /// Checkpoint stride in pages. Packet SV-2, ONE_MIND.md §8.4.9.
    /// Required when `has_recurrent` is true: `None` is not a default, and
    /// open refuses with "checkpoint stride is absent". A model with no
    /// recurrent layer leaves this `None`.
    pub checkpoint_stride: Option<u32>,
    /// The rule of packet SV-2 that also kept a state at each prompt's exact
    /// end. Nothing ever resumed from one, and it held its slot until its
    /// page was evicted, so packet MEM-6 (ONE_MIND.md §3.5.6) ended it. True
    /// only in a record made before that, so that it replays.
    pub prompt_end_states: bool,
    /// How a request finds its cached prefix. Packet DAG-2, ONE_MIND.md
    /// §3.5.2 and §8.4.13.
    pub prefix_index: PrefixIndex,
}

/// How the prefix cache is searched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixIndex {
    /// Page by page from the first id, by chain hash (the source's index).
    Pages,
    /// By typed span path through `om-dag`: reuse only along spans,
    /// only prefill-written state, and only at a cut of the chunk plan
    /// (`om_dag::next_cut`) that is also a page edge. Prefill steps run whole
    /// planned chunks. Needs the prefix cache on and persistence
    /// off (persisting the DAG is not built), and a `token_budget` of at
    /// least one chunk plus `max_running - 1`. A page decoding wrote is not
    /// cached (packet MEM-7, ONE_MIND.md §3.5.6): no prompt may resume from
    /// it, and it held the hash its tokens have when a prefill computes them.
    Dag,
    /// [`PrefixIndex::Dag`] as it was before packet MEM-7, which cached those
    /// pages. Only in a record made then, so that it replays.
    DagDecoded,
}

impl PrefixIndex {
    /// Whether requests are found by their typed spans.
    pub const fn typed(self) -> bool {
        !matches!(self, PrefixIndex::Pages)
    }

    /// The byte the record stores.
    pub const fn raw(self) -> u8 {
        match self {
            PrefixIndex::Pages => 1,
            PrefixIndex::DagDecoded => 2,
            PrefixIndex::Dag => 3,
        }
    }

    pub const fn from_raw(raw: u8) -> Option<PrefixIndex> {
        match raw {
            1 => Some(PrefixIndex::Pages),
            2 => Some(PrefixIndex::DagDecoded),
            3 => Some(PrefixIndex::Dag),
            _ => None,
        }
    }
}

/// How a request samples. Seeded draws use
/// `derive_seed(seed, request_id, generated_index)`, independent of batching.
#[derive(Clone, Debug, PartialEq)]
pub enum RequestSampling {
    Greedy,
    Seeded {
        seed: u64,
        temperature: f32,
        top_p: f32,
        top_k: u32,
    },
    /// Packet SYS-1 (RELAY-2, ONE_MIND.md §8.4.50): teacher forcing. The
    /// engine samples greedily, as for [`RequestSampling::Greedy`], and the
    /// core commits the token at the same index of this list instead of the
    /// engine's, so the next step's input and every K/V written after it are
    /// the recorded reply's. The engine's own token stays in its step receipt
    /// (the core log's outputs), so a replay of the steps recomputes it.
    /// `max_new_tokens` must equal the list's length, and no step of such a
    /// request is planned ahead of its result or given drafts: the engine
    /// would feed its own token back. Not offered on the HTTP edge; only the
    /// in-process load driver (`om-server relay-load`) submits it.
    Forced(Vec<u32>),
}

impl RequestSampling {
    /// The forced reply, when the request is teacher-forced.
    pub fn forced(&self) -> Option<&[u32]> {
        match self {
            RequestSampling::Forced(t) => Some(t),
            _ => None,
        }
    }
}

/// One request.
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    /// Unique among live requests; also the engine `seq_id`. Not 0: a refusal
    /// uses 0 for "no request".
    pub id: u64,
    pub prompt: Vec<u32>,
    /// At least 1.
    pub max_new_tokens: u32,
    pub sampling: RequestSampling,
    pub stop_tokens: Vec<u32>,
    /// Anything besides tokens that changes K/V (model identity, adapter,
    /// template). Requests share cached blocks only with an equal salt.
    pub cache_salt: Vec<u8>,
    /// A logical tick (see `InputEvent::Tick`) at which the request must be
    /// finished if it is not already. `None` means no deadline. A deadline not
    /// after the current tick is refused at submit.
    pub deadline: Option<u64>,
    /// Packet SC-3. The priority class and the agent and workflow that sent
    /// the request ([`om_ir::lane`]). Recorded with the submit and hashed into
    /// its input receipt. The core hands the class rank to the policy; only
    /// `fcfs-lane` ([`crate::policy::FcfsLane`]) acts on it. The agent and
    /// workflow ids are recorded and not read by the core.
    pub lane: Lane,
}

/// Why a request finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// `max_new_tokens` tokens were generated.
    Length,
    /// A stop token was generated.
    Stop,
    /// The engine reported this `RT_*` status for this sequence only.
    Engine(i32),
    /// The whole step failed with this status, and this request was in it
    /// (finding F1, F3).
    StepFailed(i32),
    /// The caller cancelled it (finding F5).
    Cancelled,
    /// Its deadline tick passed (finding F6).
    Deadline,
    /// The page pool could not give it a page although nothing else could be
    /// taken from. The submit-time bound makes this unreachable for a sound
    /// core; it ends this request and no other (finding F2).
    PoolExhausted,
}

/// A finished request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Completion {
    pub id: u64,
    /// Generated tokens, including a stop token if one ended the request.
    pub tokens: Vec<u32>,
    pub reason: FinishReason,
    /// Prompt tokens served from the prefix cache.
    pub prefix_hit_tokens: u32,
    /// Engine steps the request took part in.
    pub steps: u32,
}

/// Counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SchedStats {
    pub steps: u64,
    pub admitted: u64,
    pub finished: u64,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub prefix_hit_tokens: u64,
    pub evicted_pages: u64,
    /// Victims the policy asked to place on a host tier and the core dropped,
    /// because no host tier exists in this core. Counted only for a victim
    /// that was in fact evicted (finding F12).
    pub host_placements_dropped: u64,
    pub cached_snapshots: u64,
    pub evicted_snapshots: u64,
    /// Stage OFF. Evicted checkpoints the driver confirmed on disk.
    pub spilled_snapshots: u64,
    /// Stage OFF. Spilled checkpoints taken back into a slot for a prefix hit.
    pub restored_snapshots: u64,
    /// Stage OFF, page runs. Evicted pages the driver confirmed on disk.
    pub spilled_pages: u64,
    /// Stage OFF, page runs. Spilled pages written back into a fresh page
    /// for a prefix hit.
    pub restored_pages: u64,
    /// Packet MEM-2. Files dropped from the disk: checkpoints and pages.
    pub dropped_snapshots: u64,
    pub dropped_pages: u64,
    /// Blocks put back into the prefix cache by an `Adopt` input.
    pub adopted_blocks: u64,
    /// Recompute preemptions triggered by lazy page assignment.
    pub preemptions: u64,
    /// Requests refused at submit.
    pub rejected: u64,
    /// Requests that finished as cancelled or past their deadline.
    pub cancelled: u64,
    /// Packet ASYNC-1. Steps planned ahead, while the step before them was
    /// in flight.
    pub ahead_steps: u64,
    /// Packet ASYNC-1. Sequences whose end (a stop token, an engine or step
    /// failure, a cancel) was learnt while they were already in the step
    /// planned ahead: they finish when that step completes, and its token for
    /// them is dropped.
    pub late_finishes: u64,
    /// Packet SC-1. Evicted blocks computed again later: an evicted block
    /// whose hash enters the cache again by a step (not by an `Adopt`)
    /// while it is among the last `page_count` evicted. The ground truth an
    /// eviction rule's prediction is scored against.
    pub evicted_reasked_blocks: u64,
    /// Packet SC-1. Tokens recompute preemptions threw away: the sum of the
    /// victims' computed tokens at each preemption.
    pub preempted_tokens: u64,
    /// Packet PB-1. The sum of the evicted pages' `prefix_depth` (block
    /// position in its prefix, 0 = first): with `evicted_pages`, the mean
    /// depth of what a policy threw out. Counted at every page eviction,
    /// whichever rule chose it. Not encoded in any record.
    pub evicted_depth_sum: u64,
    /// Packet PB-1. Evicted pages that had served at least one prefix hit
    /// (`PageMeta::hits > 0`) when they were evicted. Not encoded in any
    /// record.
    pub evicted_hit_pages: u64,
}

/// Copy work the core asks its driver to do (sans-IO). The `Persist` actions
/// are emitted only when `SchedulerConfig::persist` is set, the `Spill` and
/// `Restore` actions only when `SchedulerConfig::spill_snapshots` is. The
/// driver must execute the actions of an input before it asks for the next
/// step: only then are the named page and snapshot guaranteed to still hold
/// what they name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IoAction {
    /// A full block entered the prefix cache on `page`.
    PersistBlock {
        hash: BlockHash,
        parent: Option<BlockHash>,
        block_index: u32,
        tokens: Vec<u32>,
        salt: Vec<u8>,
        page: PageRef,
    },
    /// The recurrent state at the end of block `hash` was cached in `snap`.
    PersistSnapshot { hash: BlockHash, snap: SnapRef },
    /// Stage OFF (`spill_snapshots`). The checkpoint of block `hash` was
    /// evicted from `snap`: copy the slot's bytes out now, before any step
    /// this input planned runs (the slot is free and may be written by it),
    /// then confirm with [`crate::InputEvent::Spilled`].
    SpillSnapshot { hash: BlockHash, snap: SnapRef },
    /// Stage OFF. Write the spilled bytes of block `hash` into `snap` before
    /// the step this input planned is submitted: a sequence admitted by it
    /// resumes from that slot.
    RestoreSnapshot { hash: BlockHash, snap: SnapRef },
    /// Stage OFF, page runs (ONE_MIND.md §3.4.5.6 revision 3). Block `hash`
    /// left the cache from `page`: copy the page's bytes out now, before any
    /// step this input planned runs (the page is free and may be written by
    /// it), then confirm with [`crate::InputEvent::PageSpilled`]. A restore
    /// point is the page run of its chain plus the checkpoint at its end, so
    /// a page eviction no longer throws the run away.
    SpillPage { hash: BlockHash, page: PageRef },
    /// Stage OFF, page runs. Write the spilled bytes of block `hash` into
    /// `page` before the step this input planned is submitted: a sequence
    /// admitted by it reads the page as its prefix.
    RestorePage { hash: BlockHash, page: PageRef },
    /// Packet MEM-2. Delete the file written for block `hash`: nothing will
    /// ask for it again unless it is spilled anew. Done in its place in the
    /// list, after a restore of the same file.
    DropSpilled { hash: BlockHash, file: DiskFile },
}

/// Which file of a block on disk: its checkpoint or its page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiskFile {
    Snapshot,
    Page,
}

/// A cached block as a restart needs it (parents before children).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedBlock {
    pub hash: BlockHash,
    pub parent: Option<BlockHash>,
    pub tokens: Vec<u32>,
    pub salt: Vec<u8>,
    /// The engine page holding the block now (differs across a restart).
    pub page: PageRef,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_index_raw_round_trips() {
        for v in [
            PrefixIndex::Pages,
            PrefixIndex::DagDecoded,
            PrefixIndex::Dag,
        ] {
            assert_eq!(PrefixIndex::from_raw(v.raw()), Some(v));
        }
        assert_eq!(PrefixIndex::from_raw(0), None);
        assert_eq!(PrefixIndex::from_raw(4), None);
    }
}
