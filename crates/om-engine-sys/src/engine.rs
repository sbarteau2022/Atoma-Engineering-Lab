//! The engine shell of `native/rt`, bound with the CPU reference executor
//! (ONE_MIND.md §3.3; packet P2-37).
//!
//! Provenance: written in this repository (packet P2-37). It binds the C ABI
//! of `native/rt`, which is carried under record IR-A-ENG-01 (ONE_MIND.md
//! §4.6) and has its own provenance there. No Rust source file is carried.
//!
//! What is bound: create and destroy an engine, describe it, allocate and
//! free pages and recurrent-state snapshots, copy a page or a snapshot out
//! (and in), submit a step plan and collect its result with the step
//! timeline. What is not: host spill and restore, the embedding pool, the
//! completion modes and the engine timing and fault calls. A plan with embeds
//! cannot be built from the types here. Drafts go in beside a plan of one
//! sequence, by [`Engine::run_drafted`] alone (packet U-1).
//!
//! The C++ is compiled by `build.rs` from `native/rt` unchanged, without
//! `RT_TESTING` and without the MLX executor. The engine runs its own worker
//! thread; this binding passes no completion callback and polls
//! `rt_collect_detail`, which answers `RT_NOT_READY` until the step is done.
//!
//! # What is unsafe, and why it is small
//!
//! Every `unsafe` block is in the private module `sys`, one block per C call,
//! each with a `// SAFETY:` comment. Everything the C side may read or write
//! is passed as a Rust reference or slice (a `&`/`&mut` to a `#[repr(C)]`
//! struct whose size and field offsets are checked against the header,
//! [`crate::abi::verify_layout`]); the raw structs that hold pointers
//! (`rt_step_plan`, `rt_step_result`) are built inside `sys`, from borrowed
//! vectors, in the same function that makes the call, so no pointer outlives
//! the borrow it came from. The engine handle is created by one function and
//! destroyed by `Drop`, so a handle that exists is a live engine.
//!
//! # Stated limits
//!
//! - The reference executor is a hash-based toy (see its header in
//!   `native/rt/rt_reference_executor.cpp`): its pages, states and tokens
//!   are deterministic functions of the plan and not of any weight bytes.
//! - The engine's receipt, the step timeline and the page and snapshot bytes
//!   are all this binding reads. The engine reports no kernel, variant,
//!   per-kernel byte, compile, graph-build or store counter; nothing here
//!   invents one.

use crate::abi;
use crate::raw::RawModel;
use crate::weights::WeightsDesc;
use om_engine_ir::model::{Dtype, ModelDescription};
use om_ir::OmError;
use std::ffi::{c_char, CString};
use std::path::Path;
use std::time::{Duration, Instant};

/// How long [`Engine::run`] waits for a step before it refuses. The reference
/// executor takes microseconds per step; this bounds a hung engine.
#[cfg(not(any(om_mlx_cpu, om_mlx_cuda)))]
pub const COLLECT_DEADLINE: Duration = Duration::from_secs(60);
/// On MLX's CPU backend (`OM_MLX_DEVICE=cpu`, packet PORT-0) the bound is 30
/// minutes. That backend's matmul is scalar and single-threaded on x86, so one
/// 256-token prefill step of Qwen3.5-0.8B takes over 60 s in the cloud
/// container (measured 2026-12-22, case p1-256 of PR-MLX-3). The bound still
/// catches a hung engine; it is not a speed claim.
///
/// The CUDA build (`OM_MLX_DEVICE=cuda`) takes the same bound. Under
/// `--math fixed` (packet FX-5a) a prefill is one engine step that feeds the
/// prompt one token at a time through the integer kernels, and the first step
/// also compiles every FX kernel with NVRTC. On the Kaggle T4 that first step
/// of a 14-token prompt passed 60 s (fixed-run1, 2026-12-23, commit 216c3ada;
/// the T4's FX step time is not measured yet), so 60 s refused a working run.
#[cfg(any(om_mlx_cpu, om_mlx_cuda))]
pub const COLLECT_DEADLINE: Duration = Duration::from_secs(30 * 60);

/// Whether this build holds the paged decode kernel (`AttnRead::PagedDecode`).
/// It is Metal only: on MLX's CPU or CUDA backend (packets PORT-0, PORT-2) the
/// executor refuses that read by name at construction, and
/// `AttnRead::GatherSdpa` is the read.
pub const PAGED_DECODE_BUILT: bool = cfg!(not(any(om_mlx_cpu, om_mlx_cuda)));

fn refuse(site: &str, what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("engine.{site}: {what} ({detail})"))
}

fn status_name(status: i32) -> &'static str {
    match status {
        abi::RT_OK => "OK",
        abi::RT_INVALID_ARGUMENT => "INVALID_ARGUMENT",
        abi::RT_STALE_REF => "STALE_REF",
        abi::RT_OUT_OF_PAGES => "OUT_OF_PAGES",
        abi::RT_BUSY => "BUSY",
        abi::RT_NOT_READY => "NOT_READY",
        abi::RT_UNSUPPORTED => "UNSUPPORTED",
        abi::RT_INTERNAL => "INTERNAL",
        abi::RT_SHUTDOWN => "SHUTDOWN",
        abi::RT_UNKNOWN_TICKET => "UNKNOWN_TICKET",
        _ => "UNKNOWN_STATUS",
    }
}

/// The text of an `rt_error`, up to its first NUL.
fn message(err: &abi::rt_error) -> String {
    let bytes: Vec<u8> = err
        .message
        .iter()
        .take_while(|c| **c != 0)
        .map(|c| *c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn engine_error(site: &str, status: i32, err: &abi::rt_error) -> OmError {
    refuse(
        site,
        "the engine refused",
        format!(
            "status={} ({}), message=\"{}\"",
            status,
            status_name(status),
            message(err)
        ),
    )
}

fn blank_error() -> abi::rt_error {
    abi::rt_error {
        status: 0,
        message: [0; 256],
    }
}

/// A page in the engine's pool: its slot and generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PageId {
    pub index: u32,
    pub generation: u32,
}

impl PageId {
    /// One `u64` for receipts: the generation in the high half.
    pub fn packed(self) -> u64 {
        (u64::from(self.generation) << 32) | u64::from(self.index)
    }

    fn raw(self) -> abi::rt_page_ref {
        abi::rt_page_ref {
            index: self.index,
            generation: self.generation,
        }
    }

    fn from_raw(r: abi::rt_page_ref) -> PageId {
        PageId {
            index: r.index,
            generation: r.generation,
        }
    }
}

/// A recurrent-state snapshot in the engine's store.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SnapshotId {
    pub index: u32,
    pub generation: u32,
}

impl SnapshotId {
    pub fn packed(self) -> u64 {
        (u64::from(self.generation) << 32) | u64::from(self.index)
    }

    fn raw(self) -> abi::rt_snapshot_ref {
        abi::rt_snapshot_ref {
            index: self.index,
            generation: self.generation,
        }
    }

    /// The "none" reference (generation 0) is `None`.
    fn from_raw(r: abi::rt_snapshot_ref) -> Option<SnapshotId> {
        (r.generation != 0).then_some(SnapshotId {
            index: r.index,
            generation: r.generation,
        })
    }
}

/// The pool the engine is created with. The executor is the reference
/// executor, always; there is no host spill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolConfig {
    /// Tokens per page; a power of two.
    pub page_tokens: u32,
    pub page_count: u32,
    pub snapshot_count: u32,
    /// 1 to 3.
    pub max_in_flight: u32,
}

/// What `rt_engine_describe` reported.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Caps {
    pub layer_count: u32,
    pub attention_layers: u32,
    pub recurrent_layers: u32,
    pub page_tokens: u32,
    pub page_count: u32,
    pub snapshot_count: u32,
    /// Plans the engine holds in flight at most, as its pool was created
    /// with (`rt_pool_desc.max_in_flight`, read back from the engine).
    pub max_in_flight: u32,
    /// K+V bytes of one page across all attention layers.
    pub page_bytes: u64,
    /// Bytes of one recurrent snapshot; 0 when the model has no recurrence.
    pub snapshot_bytes: u64,
    pub page_dtype: Dtype,
    pub snapshot_dtype: Dtype,
}

fn dtype_of(code: u32) -> Result<Dtype, OmError> {
    match code {
        abi::RT_DTYPE_F32 => Ok(Dtype::F32),
        abi::RT_DTYPE_BF16 => Ok(Dtype::Bf16),
        abi::RT_DTYPE_F16 => Ok(Dtype::F16),
        other => Err(refuse(
            "describe",
            "the engine reported an element type this binding does not know",
            format!("code={other}"),
        )),
    }
}

/// How the MLX executor reads past K/V (`RT_MLX_ATTN_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttnRead {
    /// Gather the pages and run MLX's own attention. Every step shape.
    GatherSdpa,
    /// Single-token steps with context read the pages through the paged
    /// kernel; multi-token steps gather. A single-token shape the kernel does
    /// not have is refused by name.
    PagedDecode,
}

impl AttnRead {
    pub const fn code(self) -> u32 {
        match self {
            AttnRead::GatherSdpa => abi::RT_MLX_ATTN_GATHER_SDPA,
            AttnRead::PagedDecode => abi::RT_MLX_ATTN_PAGED_DECODE,
        }
    }

    /// The name a run of record is filed under.
    pub const fn name(self) -> &'static str {
        match self {
            AttnRead::GatherSdpa => "gather-sdpa",
            AttnRead::PagedDecode => "paged-decode",
        }
    }
}

/// Which path MoE layers take in the MLX executor (`RT_MLX_MOE_*`). Read only
/// when the model has MoE layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MoePath {
    /// Single-token steps take the view-free path.
    DecodeFast,
    /// Every step takes the general path.
    General,
}

impl MoePath {
    pub const fn code(self) -> u32 {
        match self {
            MoePath::DecodeFast => abi::RT_MLX_MOE_DECODE_FAST,
            MoePath::General => abi::RT_MLX_MOE_GENERAL,
        }
    }
}

/// The test arms of the MLX executor. Everything else states `Off`. The
/// overlapped step, once a K-11 arm, is [`Engine::set_overlap`] (packet S-7b);
/// the K-10 condense arms and the K-11 CPU head share were removed (DEL-2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TestArm {
    Off,
    /// Packet U-1's gate (PR-VERIFY-M-1), not a timed arm: the only setting
    /// under which the engine runs the drafts of [`Engine::run_drafted`].
    Verify,
}

impl TestArm {
    pub const fn code(self) -> u32 {
        match self {
            TestArm::Off => abi::RT_MLX_ARM_NONE,
            TestArm::Verify => abi::RT_MLX_ARM_VERIFY,
        }
    }
}

/// The typed form of `rt_mlx_settings`: every switch the MLX executor has.
/// There is no default: a caller states each one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlxSettings {
    pub attn_read: AttnRead,
    pub moe_path: MoePath,
    /// One timing line per sequence step on stderr. Not a measurement.
    pub profile: bool,
    pub test_arm: TestArm,
    /// The math the engine is created with (ABI v4, packet FX-5a). `Fixed`
    /// is taken only here; `Library`, `Pinned` and `Exact` may still be
    /// changed by `set_math` before the first step.
    pub math: Math,
    /// Tensor-name prefixes of towers the executor does not run. A tensor
    /// outside the weights' prefix and under none of these is refused.
    pub ignored_prefixes: Vec<String>,
}

/// What became of the steps the executor enqueued ahead, counted by sequence.
/// `enqueued` is `used + dropped`, and more only while steps are `held`: one
/// for each sequence of the last pass. A pass is used or dropped whole.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OverlapStats {
    pub on: bool,
    pub held: bool,
    pub enqueued: u64,
    pub used: u64,
    pub dropped: u64,
}

/// The persistent step program (`rt_engine_set_step_program`, packet
/// T-S1a): `Compiled` runs a single-token greedy step of one sequence as a
/// program traced once per key and replayed after; `Fused` is `Compiled`
/// with each layer's projections that read one input (q|k|v, gate|up, the
/// gated-delta input projections) stacked into one launch; `Off` builds every
/// step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StepProgram {
    #[default]
    Off,
    Compiled,
    Fused,
}

/// The step program's setting and counts: `programs` keys traced, `steps`
/// steps that ran through one, `traces` traces MLX made for them, `stacked`
/// projection groups `Fused` stacked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepProgramStats {
    pub mode: StepProgram,
    pub programs: u64,
    pub steps: u64,
    pub traces: u64,
    pub stacked: u64,
}

/// The math of the executor's transcendental ops (`rt_engine_set_math`,
/// packet T-S1c): `Library` is MLX's own; `Pinned` computes silu, swiglu,
/// x * sigmoid(gate) and the gated-delta gates with the pinned functions of
/// `native/rt/rt_pmath.h` (IEEE add, multiply and fma only), the same code
/// on the CPU and the GPU and not fused by a compiled step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Math {
    #[default]
    Library,
    Pinned,
    /// Pinned math plus the exact quantized matrix-vector product in every
    /// quantized product of the step (packet T-S1d, ONE_MIND 3.4.5.4).
    Exact,
    /// The whole step in block fixed point (packet FX-5a, ONE_MIND 3.4.5.5):
    /// integer sums and one defined rounding an op, so the tokens and the
    /// K/V and state bytes do not depend on the device. Chosen at creation
    /// (`MlxSettings::math`) and never changed after; the pools then hold
    /// fixed-point words, so the float page and snapshot calls are refused.
    Fixed,
}

impl Math {
    /// The `RT_MATH_*` code.
    pub const fn code(self) -> u32 {
        match self {
            Math::Library => abi::RT_MATH_LIBRARY,
            Math::Pinned => abi::RT_MATH_PINNED,
            Math::Exact => abi::RT_MATH_EXACT,
            Math::Fixed => abi::RT_MATH_FIXED,
        }
    }
}

/// How a verify pass keeps the gated-delta state of its rows (packet
/// GDN-REPLAY, ONE_MIND 3.4.5.6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GdnVerify {
    /// The state after every row is kept; the accepted row's is committed (U-1).
    #[default]
    Keep,
    /// No row's state is kept: the accepted rows are replayed from the state
    /// before the pass at commit (llama.cpp d35dc4d, #31669).
    Replay,
}

/// The verify mode and what replay has run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GdnVerifyStats {
    pub mode: GdnVerify,
    /// Verify passes committed by replay.
    pub replays: u64,
    /// Row updates those replays ran (accepted + 1 a pass).
    pub replayed_rows: u64,
}

/// The math setting and the pinned ops the executor has put in its graphs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MathStats {
    pub mode: Math,
    pub pinned_nodes: u64,
}

/// A snapshot's bytes, kept by the arrays they were computed into
/// ([`Engine::lease_snapshot`]). Does not depend on the engine and may be read
/// on another thread.
pub struct StateLease {
    lease: sys::Lease,
    bytes: usize,
}

impl StateLease {
    /// The bytes as pieces: end to end they are the snapshot.
    pub fn parts(&mut self) -> Result<Vec<&[u8]>, OmError> {
        let (mut out, mut err) = (Vec::new(), blank_error());
        let status = sys::lease_read(&mut self.lease, &mut out, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("state_lease_read", status, &err));
        }
        let got: usize = out.iter().map(|p| p.len()).sum();
        if got != self.bytes {
            return Err(refuse(
                "state_lease_read",
                "the parts of a lease are not one snapshot long",
                format!("got={got}, snapshot_bytes={}", self.bytes),
            ));
        }
        Ok(out)
    }
}

/// What became of the recurrent states steps wrote (packet RES,
/// `rt_engine_state_get`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateCounts {
    /// Snapshots whose contents are a step's arrays now, not their pool row.
    pub held: u64,
    /// States put in a snapshot as arrays.
    pub kept: u64,
    /// Of those, the ones whose pool row was written after all.
    pub settled: u64,
    /// Leases given out.
    pub leased: u64,
}

/// What MLX's allocator holds, for the whole process: every engine in it
/// reads the same numbers (packet MEM-1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryStats {
    /// Bytes arrays use now.
    pub active_bytes: u64,
    /// Bytes no array uses, kept for reuse.
    pub cache_bytes: u64,
    /// The most `active_bytes` has been since the process started.
    pub peak_active_bytes: u64,
    /// The bound on `cache_bytes`, summed over the live engines that stated
    /// one. `None`: none has, and MLX's default stands.
    pub cache_limit_bytes: Option<u64>,
}

/// How a sequence's last row becomes a token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sample {
    /// The lowest index among equal maxima.
    Greedy,
    Seeded {
        seed: u64,
        temperature: f32,
        top_p: f32,
        top_k: u32,
    },
}

/// One sequence's work in a step.
#[derive(Clone, Debug, PartialEq)]
pub struct SeqPlan {
    pub seq_id: u64,
    /// Tokens already in the sequence's pages; the first row sits at this
    /// position.
    pub context_len: u32,
    /// The query tokens, one row each.
    pub tokens: Vec<u32>,
    /// The sequence's pages, in position order; the engine requires
    /// `ceil((context_len + tokens) / page_tokens)` of them.
    pub pages: Vec<PageId>,
    /// The state after `context_len` tokens; `None` iff `context_len == 0`.
    pub snapshot_in: Option<SnapshotId>,
    /// Where the state after this step goes; required when the model has
    /// recurrent layers.
    pub snapshot_out: Option<SnapshotId>,
    pub sample: Sample,
    /// Copy the final row's logits into the result.
    pub emit_logits: bool,
}

/// A step plan: sequences batched into one engine step.
#[derive(Clone, Debug, PartialEq)]
pub struct StepPlan {
    pub plan_id: u64,
    pub seqs: Vec<SeqPlan>,
}

/// One sequence's result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeqOutcome {
    pub seq_id: u64,
    pub status: i32,
    /// The token the sequence's last row produced (one per sequence:
    /// [`Engine::run`] plans no drafts).
    pub tokens: Vec<u32>,
    pub snapshot_out: Option<SnapshotId>,
}

/// The engine's own step timeline, on its monotonic clock whose zero is the
/// engine's creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timeline {
    pub submit_ns: u64,
    pub start_ns: u64,
    pub exec_end_ns: u64,
    pub done_ns: u64,
}

/// What a completed step returned.
#[derive(Clone, Debug, PartialEq)]
pub struct StepOutcome {
    pub plan_id: u64,
    pub seqs: Vec<SeqOutcome>,
    /// `vocab` floats for each sequence that asked for logits, in plan order.
    pub logits: Vec<f32>,
    /// SHA-256 the engine computed over the ABI version, its weights
    /// fingerprint, the canonical plan bytes, the input generations and the
    /// output tokens.
    pub receipt_sha256: [u8; 32],
    /// Executor wall time (`rt_step_result.encode_ns`).
    pub encode_ns: u64,
    /// As the engine reports it; 0 for a CPU executor, which is not a timing.
    pub gpu_ns: u64,
    pub timeline: Timeline,
}

/// One sequence's answer exactly as the engine gave it, status included.
/// [`Engine::run`] turns any non-`RT_OK` status into an error; this keeps it
/// as data, so a caller can end one sequence and carry on with the others.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeqReport {
    pub seq_id: u64,
    /// `rt_seq_result::status`: `RT_OK` (0) or the `RT_*` code that refused
    /// this sequence.
    pub status: i32,
    /// The tokens the sequence produced: one per kept row, so
    /// `accepted_drafts + 1` of them ([`Engine::run_drafted`]: each accepted
    /// draft, then the token after the last); empty when `status` is not
    /// `RT_OK`.
    pub tokens: Vec<u32>,
    /// `rt_seq_result::accepted_drafts`. 0 unless the step came from
    /// [`Engine::run_drafted`].
    pub accepted_drafts: u32,
    pub snapshot_out: Option<SnapshotId>,
}

/// What a collected step returned, with every status kept: the plan's and each
/// sequence's. [`Engine::run`] is this, refused whole unless every status is
/// `RT_OK`.
#[derive(Clone, Debug, PartialEq)]
pub struct StepReport {
    pub plan_id: u64,
    /// `rt_step_result::status`: the first failing sequence's status in plan
    /// order, or `RT_OK`.
    pub status: i32,
    /// The engine's own text for the step's first failure
    /// (`rt_step_detail::failure`), empty when nothing failed.
    pub failure: String,
    pub seqs: Vec<SeqReport>,
    pub logits: Vec<f32>,
    pub receipt_sha256: [u8; 32],
    pub encode_ns: u64,
    pub gpu_ns: u64,
    pub timeline: Timeline,
    /// With step capture on ([`Engine::set_capture`]), the bytes the step
    /// left in every page and snapshot it may have written, taken by the
    /// engine at the end of the step (packet ASYNC-1); `None` with capture off.
    pub capture: Option<StepCapture>,
}

/// What one step left in the pages and snapshots it may have written: for
/// each sequence the pages holding positions `[context_len, context_len +
/// rows + drafts)` and its `snapshot_out`, whatever the step's status, as the
/// engine copied them before the next step could run (packet ASYNC-1).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepCapture {
    pub pages: Vec<(PageId, Vec<u8>)>,
    pub snapshots: Vec<(SnapshotId, Vec<u8>)>,
}

impl StepCapture {
    /// The captured bytes of `page`, when the step wrote it.
    pub fn page(&self, page: PageId) -> Option<&[u8]> {
        self.pages
            .iter()
            .find(|(p, _)| *p == page)
            .map(|(_, b)| b.as_slice())
    }

    /// The captured bytes of `snap`, when it was a `snapshot_out` of the step.
    pub fn snapshot(&self, snap: SnapshotId) -> Option<&[u8]> {
        self.snapshots
            .iter()
            .find(|(s, _)| *s == snap)
            .map(|(_, b)| b.as_slice())
    }
}

/// A submitted step that has not been collected: what [`Engine::submit`]
/// returns and [`Engine::collect`] takes (packet ASYNC-1). Dropping it
/// without collecting leaves the ticket to the engine, which drops it when it
/// is destroyed.
#[derive(Debug)]
pub struct Pending {
    ticket: u64,
    plan_id: u64,
    seq_ids: Vec<u64>,
    /// The pages and snapshots each sequence may write, for the capture.
    writes: Vec<(Vec<PageId>, Option<SnapshotId>)>,
    drafts: usize,
    logits_floats: usize,
}

impl Pending {
    pub fn plan_id(&self) -> u64 {
        self.plan_id
    }
}

/// An engine call the engine itself refused, with the `RT_*` status it
/// returned and its own message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineRefusal {
    /// The binding call that was refused: `submit` or `collect`.
    pub site: &'static str,
    pub status: i32,
    pub message: String,
}

/// Why [`Engine::run_detailed`] returned no report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunFailure {
    /// The engine refused the plan (its validator or its pool) or the
    /// collection, with a status code. The engine is still sound.
    Engine(EngineRefusal),
    /// The binding could not build the plan, did not get an answer of the
    /// shape it asked for, or ran out of time waiting. No `RT_*` status
    /// describes this; it is a broken contract, not a refused plan.
    Binding(OmError),
}

impl std::fmt::Display for RunFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RunFailure::Engine(r) => write!(
                f,
                "engine.{}: the engine refused (status={} ({}), message=\"{}\")",
                r.site,
                r.status,
                status_name(r.status),
                r.message
            ),
            RunFailure::Binding(e) => write!(f, "{e}"),
        }
    }
}

/// Plain buffers for one `rt_submit`, built from a [`StepPlan`].
struct PlanBuf {
    plan_id: u64,
    seqs: Vec<abi::rt_seq_plan>,
    tokens: Vec<u32>,
    cu_seqlens: Vec<u32>,
    block_table: Vec<abi::rt_page_ref>,
    /// The drafts of the plan's one sequence; empty for every other plan.
    drafts: Vec<u32>,
}

fn to_u32(site: &str, what: &str, n: usize) -> Result<u32, OmError> {
    u32::try_from(n).map_err(|_| {
        refuse(
            site,
            "a count does not fit the header's 32 bits",
            format!("{what}={n}"),
        )
    })
}

impl PlanBuf {
    /// The buffers for `plan`, with `relay` naming the sequences whose one query
    /// token is relayed (`RT_SEQ_RELAY`): each must be in the plan once, with
    /// the placeholder token 0 as its only query token, and no drafts.
    fn relayed(plan: &StepPlan, drafts: &[u32], relay: &[u64]) -> Result<PlanBuf, OmError> {
        for (k, id) in relay.iter().enumerate() {
            if relay[..k].contains(id) {
                return Err(refuse(
                    "submit",
                    "a relayed sequence is named twice",
                    format!("plan_id={}, seq_id={id}", plan.plan_id),
                ));
            }
            match plan.seqs.iter().find(|s| s.seq_id == *id) {
                None => {
                    return Err(refuse(
                        "submit",
                        "a relayed sequence is not in the plan",
                        format!("plan_id={}, seq_id={id}", plan.plan_id),
                    ))
                }
                Some(s) if s.tokens != [0] || !drafts.is_empty() => {
                    return Err(refuse(
                        "submit",
                        "a relayed sequence must have the one placeholder token 0 and no drafts",
                        format!(
                            "plan_id={}, seq_id={id}, tokens={}, drafts={}",
                            plan.plan_id,
                            s.tokens.len(),
                            drafts.len()
                        ),
                    ))
                }
                Some(_) => {}
            }
        }
        if !drafts.is_empty() && plan.seqs.len() != 1 {
            return Err(refuse(
                "submit",
                "drafts belong to a plan of one sequence",
                format!("seqs={}, drafts={}", plan.seqs.len(), drafts.len()),
            ));
        }
        let draft_count = to_u32("submit", "draft_count", drafts.len())?;
        let mut seqs = Vec::with_capacity(plan.seqs.len());
        let mut tokens = Vec::new();
        let mut cu_seqlens = vec![0u32];
        let mut block_table = Vec::new();
        for s in &plan.seqs {
            let sample = match s.sample {
                Sample::Greedy => abi::rt_sample_spec {
                    kind: abi::RT_SAMPLE_GREEDY,
                    temperature: 0.0,
                    top_p: 0.0,
                    top_k: 0,
                    seed: 0,
                },
                Sample::Seeded {
                    seed,
                    temperature,
                    top_p,
                    top_k,
                } => abi::rt_sample_spec {
                    kind: abi::RT_SAMPLE_SEEDED,
                    temperature,
                    top_p,
                    top_k,
                    seed,
                },
            };
            let block_offset = to_u32("submit", "block_table_len", block_table.len())?;
            let block_count = to_u32("submit", "pages", s.pages.len())?;
            block_table.extend(s.pages.iter().map(|p| p.raw()));
            tokens.extend_from_slice(&s.tokens);
            let query_len = to_u32("submit", "query_len", s.tokens.len())?;
            cu_seqlens.push(to_u32("submit", "token_count", tokens.len())?);
            let none = abi::rt_snapshot_ref {
                index: 0,
                generation: 0,
            };
            seqs.push(abi::rt_seq_plan {
                seq_id: s.seq_id,
                query_len,
                context_len: s.context_len,
                first_position: s.context_len,
                block_offset,
                block_count,
                flags: if relay.contains(&s.seq_id) {
                    abi::RT_SEQ_RELAY
                } else {
                    0
                },
                snapshot_in: s.snapshot_in.map_or(none, SnapshotId::raw),
                snapshot_out: s.snapshot_out.map_or(none, SnapshotId::raw),
                sample,
                draft_offset: 0,
                draft_count,
                emit_logits: u32::from(s.emit_logits),
                reserved: 0,
                embed_offset: 0,
                embed_count: 0,
            });
        }
        to_u32("submit", "seq_count", seqs.len())?;
        to_u32("submit", "block_table_len", block_table.len())?;
        Ok(PlanBuf {
            plan_id: plan.plan_id,
            seqs,
            tokens,
            cu_seqlens,
            block_table,
            drafts: drafts.to_vec(),
        })
    }
}

/// The buffers one `rt_collect_detail` fills, and what it filled.
struct ResultBuf {
    seqs: Vec<abi::rt_seq_result>,
    tokens: Vec<u32>,
    logits: Vec<f32>,
    result: abi::rt_step_result,
    detail: abi::rt_step_detail,
}

impl ResultBuf {
    fn new(seq_count: usize, token_count: usize, logits_floats: usize) -> ResultBuf {
        let none = abi::rt_snapshot_ref {
            index: 0,
            generation: 0,
        };
        ResultBuf {
            seqs: vec![
                abi::rt_seq_result {
                    seq_id: 0,
                    token_offset: 0,
                    token_count: 0,
                    accepted_drafts: 0,
                    status: 0,
                    snapshot_out: none,
                };
                seq_count
            ],
            tokens: vec![0; token_count],
            logits: vec![0.0; logits_floats],
            result: abi::rt_step_result {
                plan_id: 0,
                status: 0,
                seq_count: 0,
                seqs: std::ptr::null_mut(),
                seq_capacity: 0,
                token_capacity: 0,
                tokens: std::ptr::null_mut(),
                token_count: 0,
                reserved: 0,
                logits: std::ptr::null_mut(),
                logits_capacity: 0,
                logits_count: 0,
                encode_ns: 0,
                gpu_ns: 0,
                receipt_sha256: [0; 32],
            },
            detail: abi::rt_step_detail {
                ticket: 0,
                prev_ticket: 0,
                submit_ns: 0,
                start_ns: 0,
                exec_end_ns: 0,
                done_ns: 0,
                collect_ns: 0,
                gap_ns: 0,
                prev_callback_ns: 0,
                submit_cost_ns: 0,
                receipt_ns: 0,
                gpu_ns: 0,
                digest_check_ns: 0,
                seq_count: 0,
                failed_seqs: 0,
                tokens_out: 0,
                queue_depth: 0,
                failure: blank_error(),
                reserved: 0,
            },
        }
    }
}

/// The only module with `unsafe`: one block per C call.
mod sys {
    #![allow(unsafe_code)]

    use super::{PlanBuf, ResultBuf};
    use crate::abi;
    use std::ffi::c_void;
    use std::ptr::NonNull;

    /// The opaque `rt_engine`.
    #[repr(C)]
    pub struct RtEngine {
        _opaque: [u8; 0],
    }

    /// The opaque `rt_state_lease`.
    #[repr(C)]
    pub struct RtStateLease {
        _opaque: [u8; 0],
    }

    type CompleteFn = unsafe extern "C" fn(*mut c_void, u64);

    extern "C" {
        fn rt_engine_create(
            model: *const abi::rt_model_desc,
            pool: *const abi::rt_pool_desc,
            on_complete: Option<CompleteFn>,
            ctx: *mut c_void,
            err: *mut abi::rt_error,
        ) -> *mut RtEngine;
        fn rt_engine_create_mlx_conv(
            model: *const abi::rt_model_desc,
            weights: *const abi::rt_weights_desc,
            conventions: *const abi::rt_weight_conventions,
            settings: *const abi::rt_mlx_settings,
            pool: *const abi::rt_pool_desc,
            on_complete: Option<CompleteFn>,
            ctx: *mut c_void,
            err: *mut abi::rt_error,
        ) -> *mut RtEngine;
        fn rt_engine_destroy(engine: *mut RtEngine);
        fn rt_engine_describe(
            engine: *const RtEngine,
            out: *mut abi::rt_engine_caps,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_page_alloc(
            engine: *mut RtEngine,
            count: u32,
            out: *mut abi::rt_page_ref,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_page_free(
            engine: *mut RtEngine,
            pages: *const abi::rt_page_ref,
            count: u32,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_snapshot_alloc(
            engine: *mut RtEngine,
            count: u32,
            out: *mut abi::rt_snapshot_ref,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_snapshot_free(
            engine: *mut RtEngine,
            snaps: *const abi::rt_snapshot_ref,
            count: u32,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_page_read_raw(
            engine: *mut RtEngine,
            page: abi::rt_page_ref,
            out: *mut c_void,
            bytes: u64,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_page_write_raw(
            engine: *mut RtEngine,
            page: abi::rt_page_ref,
            input: *const c_void,
            bytes: u64,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_snapshot_read_raw(
            engine: *mut RtEngine,
            snap: abi::rt_snapshot_ref,
            out: *mut c_void,
            bytes: u64,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_snapshot_write_raw(
            engine: *mut RtEngine,
            snap: abi::rt_snapshot_ref,
            input: *const c_void,
            bytes: u64,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_submit(
            engine: *mut RtEngine,
            plan: *const abi::rt_step_plan,
            ticket: *mut u64,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_engine_set_content_check(
            engine: *mut RtEngine,
            on: u32,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_engine_set_overlap(engine: *mut RtEngine, on: u32, err: *mut abi::rt_error) -> i32;
        fn rt_engine_set_state_residency(
            engine: *mut RtEngine,
            on: u32,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_engine_state_get(
            engine: *const RtEngine,
            held: *mut u64,
            kept: *mut u64,
            settled: *mut u64,
            leased: *mut u64,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_snapshot_lease(
            engine: *mut RtEngine,
            snap: abi::rt_snapshot_ref,
            out: *mut *mut RtStateLease,
            parts: *mut u32,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_state_lease_read(
            lease: *mut RtStateLease,
            data: *mut *const c_void,
            bytes: *mut u64,
            count: u32,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_state_lease_free(lease: *mut RtStateLease);
        fn rt_engine_end_sequence(
            engine: *mut RtEngine,
            seq_id: u64,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_engine_set_capture(engine: *mut RtEngine, on: u32, err: *mut abi::rt_error) -> i32;
        fn rt_capture_read(
            engine: *mut RtEngine,
            ticket: u64,
            kind: u32,
            index: u32,
            generation: u32,
            out: *mut c_void,
            bytes: u64,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_capture_release(engine: *mut RtEngine, ticket: u64, err: *mut abi::rt_error) -> i32;
        fn rt_engine_overlap_get(
            engine: *const RtEngine,
            out: *mut abi::rt_overlap_stats,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_engine_rows_get(
            engine: *const RtEngine,
            passes: *mut u64,
            rows: *mut u64,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_engine_set_step_program(
            engine: *mut RtEngine,
            mode: u32,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_engine_step_program_get(
            engine: *const RtEngine,
            mode: *mut u32,
            programs: *mut u64,
            steps: *mut u64,
            traces: *mut u64,
            stacked: *mut u64,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_engine_set_math(engine: *mut RtEngine, mode: u32, err: *mut abi::rt_error) -> i32;
        fn rt_engine_math_get(
            engine: *const RtEngine,
            mode: *mut u32,
            pinned_nodes: *mut u64,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_engine_set_gdn_verify(
            engine: *mut RtEngine,
            mode: u32,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_engine_gdn_verify_get(
            engine: *const RtEngine,
            mode: *mut u32,
            replays: *mut u64,
            replayed_rows: *mut u64,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_engine_rows_joined_get(
            engine: *const RtEngine,
            joined: *mut u64,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_engine_memory_get(
            engine: *const RtEngine,
            out: *mut abi::rt_memory_stats,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_engine_set_cache_limit(
            engine: *mut RtEngine,
            bytes: u64,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_engine_kernel_answer(
            engine: *const RtEngine,
            out: *mut u8,
            err: *mut abi::rt_error,
        ) -> i32;
        fn rt_collect_detail(
            engine: *mut RtEngine,
            ticket: u64,
            out: *mut abi::rt_step_result,
            detail: *mut abi::rt_step_detail,
            err: *mut abi::rt_error,
        ) -> i32;
    }

    /// A live engine. Only [`create`] makes one and only `Drop` ends it, so
    /// a value of this type is always a pointer to an engine that exists.
    pub struct Handle(NonNull<RtEngine>);

    impl Drop for Handle {
        fn drop(&mut self) {
            // SAFETY: the pointer came from a successful `rt_engine_create`,
            // has not been destroyed (this is the only place that does it,
            // and `Drop` runs once), and no reference to the engine outlives
            // this call.
            unsafe { rt_engine_destroy(self.0.as_ptr()) }
        }
    }

    /// A live lease and how many parts it has. Only [`snapshot_lease`] makes
    /// one and only `Drop` ends it.
    pub struct Lease(NonNull<RtStateLease>, u32);

    // SAFETY: rt_abi.h says any thread may read or free a lease, one at a
    // time, and that it does not depend on the engine. Every use below takes
    // the lease by `&mut` or in `Drop`, and it is not `Sync`.
    unsafe impl Send for Lease {}

    impl Drop for Lease {
        fn drop(&mut self) {
            // SAFETY: the pointer came from a successful `rt_snapshot_lease`
            // and this is the only place that frees it. The slices
            // [`lease_read`] gave borrow the lease, so none outlives it.
            unsafe { rt_state_lease_free(self.0.as_ptr()) }
        }
    }

    pub fn snapshot_lease(
        h: &mut Handle,
        snap: abi::rt_snapshot_ref,
        err: &mut abi::rt_error,
    ) -> (i32, Option<Lease>) {
        let (mut out, mut parts) = (std::ptr::null_mut(), 0);
        // SAFETY: `h` is live; the other three are exclusive references.
        let status = unsafe { rt_snapshot_lease(h.0.as_ptr(), snap, &mut out, &mut parts, err) };
        (status, NonNull::new(out).map(|p| Lease(p, parts)))
    }

    pub fn lease_read<'a>(
        lease: &'a mut Lease,
        out: &mut Vec<&'a [u8]>,
        err: &mut abi::rt_error,
    ) -> i32 {
        let n = lease.1 as usize;
        let (mut data, mut bytes) = (vec![std::ptr::null(); n], vec![0u64; n]);
        // SAFETY: the lease is live and exclusively borrowed; `data` and
        // `bytes` have the `n` elements the callee writes.
        let status = unsafe {
            rt_state_lease_read(
                lease.0.as_ptr(),
                data.as_mut_ptr(),
                bytes.as_mut_ptr(),
                lease.1,
                err,
            )
        };
        if status == abi::RT_OK {
            for (p, n) in data.into_iter().zip(bytes) {
                // SAFETY: after RT_OK each pointer is to `n` readable bytes
                // that do not change until the lease is freed (rt_abi.h), and
                // the slice borrows the lease. A part is never empty, so the
                // pointer is not null.
                out.push(unsafe { std::slice::from_raw_parts(p.cast::<u8>(), n as usize) });
            }
        }
        status
    }

    /// Creates an engine with no completion callback.
    pub fn create(
        model: &abi::rt_model_desc,
        pool: &abi::rt_pool_desc,
        err: &mut abi::rt_error,
    ) -> Option<Handle> {
        // SAFETY: `model`, `pool` and `err` are references, so valid and
        // aligned for the call. The model's pointer fields point into a
        // `RawModel` the caller holds for the call (the engine copies what it
        // needs). No callback and a null context: the engine accepts a NULL
        // `on_complete` (`rt_engine.cpp`, `if (on_complete)`).
        let p = unsafe { rt_engine_create(model, pool, None, std::ptr::null_mut(), err) };
        NonNull::new(p).map(Handle)
    }

    /// Creates a real-weight engine on the MLX executor, with no completion
    /// callback.
    pub fn create_mlx(
        model: &abi::rt_model_desc,
        weights: &abi::rt_weights_desc,
        conventions: &abi::rt_weight_conventions,
        settings: &abi::rt_mlx_settings,
        pool: &abi::rt_pool_desc,
        err: &mut abi::rt_error,
    ) -> Option<Handle> {
        // SAFETY: every argument is a reference, so valid and aligned for the
        // call; `conventions` holds no pointer. The pointer fields of `model`,
        // `weights` and `settings` point
        // into a `RawModel`, a `RawWeights` and a vector of C strings that
        // the caller holds across the call; the header states that the engine
        // reads them during this call only and copies what it keeps. No
        // callback and a null context, as in `create`.
        let p = unsafe {
            rt_engine_create_mlx_conv(
                model,
                weights,
                conventions,
                settings,
                pool,
                None,
                std::ptr::null_mut(),
                err,
            )
        };
        NonNull::new(p).map(Handle)
    }

    pub fn describe(h: &Handle, out: &mut abi::rt_engine_caps, err: &mut abi::rt_error) -> i32 {
        // SAFETY: `h` is a live engine; `out` and `err` are exclusive
        // references to correctly sized `#[repr(C)]` structs.
        unsafe { rt_engine_describe(h.0.as_ptr(), out, err) }
    }

    /// A slice length as the `uint32_t` count the ABI takes. A length above
    /// `u32::MAX` used to be cut by `as u32`, so the engine would allocate,
    /// free or read fewer entries than the slice holds and report success
    /// (outside audit 2026-12-19, ONE_MIND.md 8.4.21). It is refused here
    /// instead: `err` is written as the engine writes it and the call
    /// returns `RT_INVALID_ARGUMENT` without crossing into C.
    pub(super) fn count_u32(
        len: usize,
        site: &str,
        what: &str,
        err: &mut abi::rt_error,
    ) -> Result<u32, i32> {
        u32::try_from(len).map_err(|_| {
            let text = format!(
                "{site}: {what} does not fit the ABI's uint32 count (len={len}, limit={})",
                u32::MAX
            );
            err.status = abi::RT_INVALID_ARGUMENT;
            err.message = [0; 256];
            for (dst, src) in err.message.iter_mut().zip(text.bytes().take(255)) {
                *dst = src as std::ffi::c_char;
            }
            abi::RT_INVALID_ARGUMENT
        })
    }

    pub fn page_alloc(
        h: &mut Handle,
        out: &mut [abi::rt_page_ref],
        err: &mut abi::rt_error,
    ) -> i32 {
        let count = match count_u32(out.len(), "rt_page_alloc", "out", err) {
            Ok(n) => n,
            Err(status) => return status,
        };
        // SAFETY: `h` is live; `out` is a slice of exactly `count` entries,
        // which the engine fills.
        unsafe { rt_page_alloc(h.0.as_ptr(), count, out.as_mut_ptr(), err) }
    }

    pub fn page_free(h: &mut Handle, pages: &[abi::rt_page_ref], err: &mut abi::rt_error) -> i32 {
        let count = match count_u32(pages.len(), "rt_page_free", "pages", err) {
            Ok(n) => n,
            Err(status) => return status,
        };
        // SAFETY: `h` is live; `pages` is a slice of exactly `count` entries
        // the engine only reads.
        unsafe { rt_page_free(h.0.as_ptr(), pages.as_ptr(), count, err) }
    }

    pub fn snapshot_alloc(
        h: &mut Handle,
        out: &mut [abi::rt_snapshot_ref],
        err: &mut abi::rt_error,
    ) -> i32 {
        let count = match count_u32(out.len(), "rt_snapshot_alloc", "out", err) {
            Ok(n) => n,
            Err(status) => return status,
        };
        // SAFETY: as `page_alloc`.
        unsafe { rt_snapshot_alloc(h.0.as_ptr(), count, out.as_mut_ptr(), err) }
    }

    pub fn snapshot_free(
        h: &mut Handle,
        snaps: &[abi::rt_snapshot_ref],
        err: &mut abi::rt_error,
    ) -> i32 {
        let count = match count_u32(snaps.len(), "rt_snapshot_free", "snaps", err) {
            Ok(n) => n,
            Err(status) => return status,
        };
        // SAFETY: as `page_free`.
        unsafe { rt_snapshot_free(h.0.as_ptr(), snaps.as_ptr(), count, err) }
    }

    pub fn page_read_raw(
        h: &mut Handle,
        page: abi::rt_page_ref,
        out: &mut [u8],
        err: &mut abi::rt_error,
    ) -> i32 {
        // SAFETY: `h` is live; the engine writes at most `bytes` bytes (it
        // requires `bytes` to equal the page size, else it refuses without
        // writing) into the exclusively borrowed slice of that length.
        unsafe {
            rt_page_read_raw(
                h.0.as_ptr(),
                page,
                out.as_mut_ptr().cast(),
                out.len() as u64,
                err,
            )
        }
    }

    pub fn page_write_raw(
        h: &mut Handle,
        page: abi::rt_page_ref,
        bytes: &[u8],
        err: &mut abi::rt_error,
    ) -> i32 {
        // SAFETY: `h` is live; the engine reads `bytes.len()` bytes from the
        // borrowed slice.
        unsafe {
            rt_page_write_raw(
                h.0.as_ptr(),
                page,
                bytes.as_ptr().cast(),
                bytes.len() as u64,
                err,
            )
        }
    }

    pub fn snapshot_read_raw(
        h: &mut Handle,
        snap: abi::rt_snapshot_ref,
        out: &mut [u8],
        err: &mut abi::rt_error,
    ) -> i32 {
        // SAFETY: as `page_read_raw`.
        unsafe {
            rt_snapshot_read_raw(
                h.0.as_ptr(),
                snap,
                out.as_mut_ptr().cast(),
                out.len() as u64,
                err,
            )
        }
    }

    pub fn snapshot_write_raw(
        h: &mut Handle,
        snap: abi::rt_snapshot_ref,
        bytes: &[u8],
        err: &mut abi::rt_error,
    ) -> i32 {
        // SAFETY: as `page_write_raw`.
        unsafe {
            rt_snapshot_write_raw(
                h.0.as_ptr(),
                snap,
                bytes.as_ptr().cast(),
                bytes.len() as u64,
                err,
            )
        }
    }

    /// Submits a plan. The `rt_step_plan` is built here from the buffers
    /// borrowed for the call; the engine copies the plan before returning.
    pub fn submit(h: &mut Handle, buf: &PlanBuf, ticket: &mut u64, err: &mut abi::rt_error) -> i32 {
        let mut counts = [0u32; 4];
        for (slot, (len, what)) in counts.iter_mut().zip([
            (buf.seqs.len(), "seqs"),
            (buf.tokens.len(), "tokens"),
            (buf.block_table.len(), "block_table"),
            (buf.drafts.len(), "draft_tokens"),
        ]) {
            *slot = match count_u32(len, "rt_submit", what, err) {
                Ok(n) => n,
                Err(status) => return status,
            };
        }
        let [seq_count, token_count, block_table_len, draft_token_count] = counts;
        let plan = abi::rt_step_plan {
            abi_version: abi::RT_ABI_VERSION,
            mode: abi::RT_MODE_DETERMINISTIC,
            plan_id: buf.plan_id,
            seqs: buf.seqs.as_ptr(),
            seq_count,
            token_count,
            tokens: buf.tokens.as_ptr(),
            cu_seqlens: buf.cu_seqlens.as_ptr(),
            block_table: buf.block_table.as_ptr(),
            block_table_len,
            draft_token_count,
            draft_tokens: if buf.drafts.is_empty() {
                std::ptr::null()
            } else {
                buf.drafts.as_ptr()
            },
            embed_spans: std::ptr::null(),
            embed_span_count: 0,
            reserved_v3: 0,
        };
        // SAFETY: `h` is live. Every pointer in `plan` points into a vector
        // of `buf`, which is borrowed for this whole call, with the length
        // the plan states (counts checked to fit 32 bits when `buf` was
        // built). `rt_submit` copies the plan, so nothing is kept after it
        // returns. `ticket` and `err` are exclusive references.
        unsafe { rt_submit(h.0.as_ptr(), &plan, ticket, err) }
    }

    pub fn set_content_check(h: &mut Handle, on: bool, err: &mut abi::rt_error) -> i32 {
        // SAFETY: `h` is live and exclusively borrowed, and `err` is an
        // exclusive reference.
        unsafe { rt_engine_set_content_check(h.0.as_ptr(), u32::from(on), err) }
    }

    pub fn set_overlap(h: &mut Handle, on: bool, err: &mut abi::rt_error) -> i32 {
        // SAFETY: `h` is live and exclusively borrowed, and `err` is an
        // exclusive reference.
        unsafe { rt_engine_set_overlap(h.0.as_ptr(), u32::from(on), err) }
    }

    pub fn set_state_residency(h: &mut Handle, on: bool, err: &mut abi::rt_error) -> i32 {
        // SAFETY: as `set_overlap`.
        unsafe { rt_engine_set_state_residency(h.0.as_ptr(), u32::from(on), err) }
    }

    pub fn state_get(h: &Handle, out: &mut super::StateCounts, err: &mut abi::rt_error) -> i32 {
        // SAFETY: `h` is live; the counts and `err` are exclusive references
        // to five separate places.
        unsafe {
            rt_engine_state_get(
                h.0.as_ptr(),
                &mut out.held,
                &mut out.kept,
                &mut out.settled,
                &mut out.leased,
                err,
            )
        }
    }

    pub fn set_capture(h: &mut Handle, on: bool, err: &mut abi::rt_error) -> i32 {
        // SAFETY: as `set_overlap`.
        unsafe { rt_engine_set_capture(h.0.as_ptr(), u32::from(on), err) }
    }

    pub fn capture_read(
        h: &mut Handle,
        ticket: u64,
        kind: u32,
        r: (u32, u32),
        out: &mut [u8],
        err: &mut abi::rt_error,
    ) -> i32 {
        // SAFETY: `h` is live; `out` is `out.len()` writable bytes, the count
        // passed, which is all the callee writes; `err` is exclusive.
        unsafe {
            rt_capture_read(
                h.0.as_ptr(),
                ticket,
                kind,
                r.0,
                r.1,
                out.as_mut_ptr().cast::<c_void>(),
                out.len() as u64,
                err,
            )
        }
    }

    pub fn capture_release(h: &mut Handle, ticket: u64, err: &mut abi::rt_error) -> i32 {
        // SAFETY: as `set_overlap`.
        unsafe { rt_capture_release(h.0.as_ptr(), ticket, err) }
    }

    pub fn end_sequence(h: &mut Handle, seq_id: u64, err: &mut abi::rt_error) -> i32 {
        // SAFETY: as `set_overlap`.
        unsafe { rt_engine_end_sequence(h.0.as_ptr(), seq_id, err) }
    }

    pub fn overlap_get(
        h: &Handle,
        out: &mut abi::rt_overlap_stats,
        err: &mut abi::rt_error,
    ) -> i32 {
        // SAFETY: `h` is live; `out` and `err` are exclusive references.
        unsafe { rt_engine_overlap_get(h.0.as_ptr(), out, err) }
    }

    pub fn rows_get(h: &Handle, passes: &mut u64, rows: &mut u64, err: &mut abi::rt_error) -> i32 {
        // SAFETY: `h` is live; the other three are exclusive references.
        unsafe { rt_engine_rows_get(h.0.as_ptr(), passes, rows, err) }
    }

    pub fn set_step_program(h: &mut Handle, mode: u32, err: &mut abi::rt_error) -> i32 {
        // SAFETY: as `set_overlap`.
        unsafe { rt_engine_set_step_program(h.0.as_ptr(), mode, err) }
    }

    pub fn step_program_get(
        h: &Handle,
        out: &mut (u32, u64, u64, u64, u64),
        err: &mut abi::rt_error,
    ) -> i32 {
        // SAFETY: `h` is live; the five counters and `err` are exclusive
        // references, each written once by the callee.
        unsafe {
            rt_engine_step_program_get(
                h.0.as_ptr(),
                &mut out.0,
                &mut out.1,
                &mut out.2,
                &mut out.3,
                &mut out.4,
                err,
            )
        }
    }

    pub fn set_math(h: &mut Handle, mode: u32, err: &mut abi::rt_error) -> i32 {
        // SAFETY: as `set_overlap`.
        unsafe { rt_engine_set_math(h.0.as_ptr(), mode, err) }
    }

    pub fn math_get(h: &Handle, out: &mut (u32, u64), err: &mut abi::rt_error) -> i32 {
        // SAFETY: `h` is live; the two outputs and `err` are exclusive
        // references, each written once by the callee.
        unsafe { rt_engine_math_get(h.0.as_ptr(), &mut out.0, &mut out.1, err) }
    }

    pub fn set_gdn_verify(h: &mut Handle, mode: u32, err: &mut abi::rt_error) -> i32 {
        // SAFETY: as `set_overlap`.
        unsafe { rt_engine_set_gdn_verify(h.0.as_ptr(), mode, err) }
    }

    pub fn gdn_verify_get(h: &Handle, out: &mut (u32, u64, u64), err: &mut abi::rt_error) -> i32 {
        // SAFETY: `h` is live; the three outputs and `err` are exclusive
        // references, each written once by the callee.
        unsafe { rt_engine_gdn_verify_get(h.0.as_ptr(), &mut out.0, &mut out.1, &mut out.2, err) }
    }

    pub fn rows_joined_get(h: &Handle, joined: &mut u64, err: &mut abi::rt_error) -> i32 {
        // SAFETY: `h` is live; the other two are exclusive references.
        unsafe { rt_engine_rows_joined_get(h.0.as_ptr(), joined, err) }
    }

    pub fn memory_get(h: &Handle, out: &mut abi::rt_memory_stats, err: &mut abi::rt_error) -> i32 {
        // SAFETY: `h` is live; `out` and `err` are exclusive references.
        unsafe { rt_engine_memory_get(h.0.as_ptr(), out, err) }
    }

    pub fn set_cache_limit(h: &mut Handle, bytes: u64, err: &mut abi::rt_error) -> i32 {
        // SAFETY: as `set_overlap`.
        unsafe { rt_engine_set_cache_limit(h.0.as_ptr(), bytes, err) }
    }

    pub fn kernel_answer(h: &Handle, out: &mut [u8; 32], err: &mut abi::rt_error) -> i32 {
        // SAFETY: `h` is live; `out` is 32 writable bytes, which is what the
        // callee writes; `err` is an exclusive reference.
        unsafe { rt_engine_kernel_answer(h.0.as_ptr(), out.as_mut_ptr(), err) }
    }

    /// Collects a ticket into `buf`. The `rt_step_result` pointers are set
    /// here, from `buf`'s vectors, which are exclusively borrowed for the
    /// call and have the capacities the result states.
    pub fn collect_detail(
        h: &mut Handle,
        ticket: u64,
        buf: &mut ResultBuf,
        err: &mut abi::rt_error,
    ) -> i32 {
        buf.result.seqs = buf.seqs.as_mut_ptr();
        buf.result.seq_capacity = match count_u32(buf.seqs.len(), "rt_collect", "seqs", err) {
            Ok(n) => n,
            Err(status) => return status,
        };
        buf.result.tokens = buf.tokens.as_mut_ptr();
        buf.result.token_capacity = match count_u32(buf.tokens.len(), "rt_collect", "tokens", err) {
            Ok(n) => n,
            Err(status) => return status,
        };
        buf.result.logits = if buf.logits.is_empty() {
            std::ptr::null_mut()
        } else {
            buf.logits.as_mut_ptr()
        };
        buf.result.logits_capacity = buf.logits.len() as u64;
        // SAFETY: `h` is live. `buf.result` points at `buf`'s own vectors
        // with their true capacities (set just above), and `&mut buf` is the
        // only access to them for the call. `detail` and `err` are
        // exclusive references.
        unsafe { rt_collect_detail(h.0.as_ptr(), ticket, &mut buf.result, &mut buf.detail, err) }
    }
}

/// A live engine over the reference executor.
pub struct Engine {
    handle: sys::Handle,
    /// Kept alive for the engine's life although the engine copies it.
    _model: RawModel,
    vocab: u32,
    hidden: u32,
    caps: Caps,
    /// One stamp per page slot, changed every time this binding lets the
    /// engine write the slot: an allocation, a free, [`Engine::write_page`], or a
    /// submitted step whose positions fall on it. Every write of page bytes
    /// goes through one of those calls (an overlapped step writes no page
    /// until a plan uses it, `rt_engine_set_overlap`), so a reader that saw a
    /// slot at a stamp has the bytes it would read now while the stamp is the
    /// same. See [`Engine::page_write_stamp`].
    write_stamps: Vec<u64>,
    next_stamp: u64,
    /// Step capture is on ([`Engine::set_capture`], packet ASYNC-1).
    capture: bool,
}

impl Engine {
    /// Creates a reference-executor engine for `model`.
    ///
    /// `kv_dtype` is the element type asked of the pool; `fingerprint` goes
    /// into `rt_model_desc.weights_sha256` and so into every engine receipt.
    /// The reference executor loads no weights; the fingerprint is the
    /// caller's statement of which weights the run stands for.
    pub fn reference(
        model: &ModelDescription,
        kv_dtype: Dtype,
        fingerprint: [u8; 32],
        pool: PoolConfig,
    ) -> Result<Engine, OmError> {
        crate::abi::verify_layout()?;
        let raw = RawModel::new(model, kv_dtype, None, fingerprint)?;
        let pool_desc = abi::rt_pool_desc {
            page_tokens: pool.page_tokens,
            page_count: pool.page_count,
            host_page_count: 0,
            snapshot_count: pool.snapshot_count,
            max_in_flight: pool.max_in_flight,
            executor: abi::RT_EXECUTOR_REFERENCE,
        };
        let mut err = blank_error();
        let handle = sys::create(raw.raw(), &pool_desc, &mut err)
            .ok_or_else(|| engine_error("create", err.status, &err))?;
        Engine::opened(handle, raw, (model.vocab_size, model.hidden_size))
    }

    /// Creates an engine that runs `model` with real weights on the MLX
    /// executor (`rt_engine_create_mlx`).
    ///
    /// `checkpoint` is the directory the shards of `weights` were found in;
    /// `fingerprint` goes into `rt_model_desc.weights_sha256` and so into
    /// every engine receipt. This call does not prove the fingerprint is that
    /// of the files: `om_core::mlx_engine` is the entry that checks an
    /// attached identity against them first.
    ///
    /// Refuses, naming the cause: a weights descriptor that breaks the
    /// header's rules for this model; a settings text with a NUL byte; and
    /// whatever the engine refuses, with its message. An engine built without
    /// the `mlx` feature refuses with `UNSUPPORTED`.
    pub fn mlx(
        model: &ModelDescription,
        weights: &WeightsDesc,
        settings: &MlxSettings,
        checkpoint: &Path,
        fingerprint: [u8; 32],
        pool: PoolConfig,
    ) -> Result<Engine, OmError> {
        crate::abi::verify_layout()?;
        weights.check_against(model)?;
        // The MLX executor keeps K/V and state in bfloat16 pools and refuses
        // any other.
        let raw = RawModel::new(model, Dtype::Bf16, Some(checkpoint), fingerprint)?;
        let raw_weights = weights.to_raw()?;
        let mut prefixes = Vec::with_capacity(settings.ignored_prefixes.len());
        for (i, text) in settings.ignored_prefixes.iter().enumerate() {
            if text.is_empty() {
                return Err(refuse(
                    "mlx",
                    "an ignored tensor prefix is empty, which would ignore every tensor",
                    format!("index={i}"),
                ));
            }
            prefixes.push(CString::new(text.as_bytes()).map_err(|e| {
                refuse(
                    "mlx",
                    "an ignored tensor prefix contains a NUL byte, which would end it early in C",
                    format!("index={i}, nul_at_byte={}", e.nul_position()),
                )
            })?);
        }
        let pointers: Vec<*const c_char> = prefixes.iter().map(|c| c.as_ptr()).collect();
        let raw_settings = abi::rt_mlx_settings {
            abi_version: abi::RT_ABI_VERSION,
            attn_read: settings.attn_read.code(),
            moe_path: settings.moe_path.code(),
            profile: u32::from(settings.profile),
            ignored_prefix_count: u32::try_from(pointers.len()).map_err(|_| {
                refuse(
                    "mlx",
                    "the ignored prefixes do not fit the header's 32-bit count",
                    format!("count={}", pointers.len()),
                )
            })?,
            test_arm: settings.test_arm.code(),
            math: settings.math.code(),
            reserved: 0,
            ignored_prefixes: if pointers.is_empty() {
                std::ptr::null()
            } else {
                pointers.as_ptr()
            },
        };
        let pool_desc = abi::rt_pool_desc {
            page_tokens: pool.page_tokens,
            page_count: pool.page_count,
            host_page_count: 0,
            snapshot_count: pool.snapshot_count,
            max_in_flight: pool.max_in_flight,
            executor: abi::RT_EXECUTOR_MLX,
        };
        let mut err = blank_error();
        let handle = sys::create_mlx(
            raw.raw(),
            raw_weights.raw(),
            raw_weights.conventions(),
            &raw_settings,
            &pool_desc,
            &mut err,
        )
        .ok_or_else(|| engine_error("create_mlx", err.status, &err))?;
        Engine::opened(handle, raw, (model.vocab_size, model.hidden_size))
    }

    /// Reads the capabilities of a new engine and wraps it.
    fn opened(
        handle: sys::Handle,
        raw: RawModel,
        (vocab, hidden): (u32, u32),
    ) -> Result<Engine, OmError> {
        let mut err = blank_error();
        let mut caps = abi::rt_engine_caps {
            abi_version: 0,
            layer_count: 0,
            attention_layers: 0,
            recurrent_layers: 0,
            max_kv_heads: 0,
            max_head_dim: 0,
            page_tokens: 0,
            page_count: 0,
            snapshot_count: 0,
            determinism_modes: 0,
            max_in_flight: 0,
            executor: 0,
            page_bytes: 0,
            snapshot_bytes: 0,
            page_dtype: 0,
            snapshot_dtype: 0,
        };
        let status = sys::describe(&handle, &mut caps, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("describe", status, &err));
        }
        if caps.abi_version != abi::RT_ABI_VERSION {
            return Err(refuse(
                "describe",
                "the engine is another ABI version",
                format!(
                    "engine={}, binding={}",
                    caps.abi_version,
                    abi::RT_ABI_VERSION
                ),
            ));
        }
        let caps = Caps {
            layer_count: caps.layer_count,
            attention_layers: caps.attention_layers,
            recurrent_layers: caps.recurrent_layers,
            page_tokens: caps.page_tokens,
            page_count: caps.page_count,
            snapshot_count: caps.snapshot_count,
            max_in_flight: caps.max_in_flight,
            page_bytes: caps.page_bytes,
            snapshot_bytes: caps.snapshot_bytes,
            page_dtype: dtype_of(caps.page_dtype)?,
            snapshot_dtype: dtype_of(caps.snapshot_dtype)?,
        };
        Ok(Engine {
            handle,
            vocab,
            hidden,
            _model: raw,
            write_stamps: vec![0; caps.page_count as usize],
            capture: false,
            next_stamp: 0,
            caps,
        })
    }

    /// Turns the content check of pages and recurrent snapshots on or off
    /// (`rt_engine_set_content_check`, packet SV-7b). The engine refuses with
    /// `BUSY` once a step has been submitted.
    pub fn set_content_check(&mut self, on: bool) -> Result<(), OmError> {
        let mut err = blank_error();
        let status = sys::set_content_check(&mut self.handle, on, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("set_content_check", status, &err));
        }
        Ok(())
    }

    /// Turns the overlapped step on or off (`rt_engine_set_overlap`, packet
    /// S-7b). The engine refuses with `BUSY` once a step has been submitted or
    /// with the content check on, and with `UNSUPPORTED` on an executor that
    /// has no such step.
    pub fn set_overlap(&mut self, on: bool) -> Result<(), OmError> {
        let mut err = blank_error();
        let status = sys::set_overlap(&mut self.handle, on, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("set_overlap", status, &err));
        }
        Ok(())
    }

    /// Whether a snapshot a step wrote may stay the step's arrays, its pool
    /// row written only when something needs it (packet RES,
    /// `rt_engine_set_state_residency`; on unless this turns it off). What any
    /// call returns is the same. `BUSY` once a step has been submitted.
    pub fn set_state_residency(&mut self, on: bool) -> Result<(), OmError> {
        let mut err = blank_error();
        let status = sys::set_state_residency(&mut self.handle, on, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("set_state_residency", status, &err));
        }
        Ok(())
    }

    pub fn state_counts(&self) -> Result<StateCounts, OmError> {
        let (mut out, mut err) = (StateCounts::default(), blank_error());
        let status = sys::state_get(&self.handle, &mut out, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("state_counts", status, &err));
        }
        Ok(out)
    }

    /// Says that a sequence takes no more steps (`rt_engine_end_sequence`). A
    /// pass enqueued ahead with it is discarded and no longer reads its pages,
    /// so this comes before the pages are used for anything else.
    pub fn end_sequence(&mut self, seq_id: u64) -> Result<(), OmError> {
        let mut err = blank_error();
        let status = sys::end_sequence(&mut self.handle, seq_id, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("end_sequence", status, &err));
        }
        Ok(())
    }

    pub fn overlap_stats(&self) -> Result<OverlapStats, OmError> {
        let mut raw = abi::rt_overlap_stats {
            on: 0,
            held: 0,
            enqueued: 0,
            used: 0,
            dropped: 0,
        };
        let mut err = blank_error();
        let status = sys::overlap_get(&self.handle, &mut raw, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("overlap_stats", status, &err));
        }
        Ok(OverlapStats {
            on: raw.on == 1,
            held: raw.held != 0,
            enqueued: raw.enqueued,
            used: raw.used,
            dropped: raw.dropped,
        })
    }

    /// How many passes computed one token of each of several sequences, and
    /// the sequences' steps in them (`rt_engine_rows_get`, packet S-7c).
    pub fn rows_in_one_pass(&self) -> Result<(u64, u64), OmError> {
        let (mut passes, mut rows, mut err) = (0, 0, blank_error());
        let status = sys::rows_get(&self.handle, &mut passes, &mut rows, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("rows_in_one_pass", status, &err));
        }
        Ok((passes, rows))
    }

    /// Turns the persistent step program on or off
    /// (`rt_engine_set_step_program`, packet T-S1a). The engine refuses with
    /// `BUSY` once a step has been submitted or with the overlapped step on,
    /// and with `UNSUPPORTED` on an executor that has no step program.
    pub fn set_step_program(&mut self, mode: StepProgram) -> Result<(), OmError> {
        let mut err = blank_error();
        let raw = match mode {
            StepProgram::Off => abi::RT_STEP_PROGRAM_OFF,
            StepProgram::Compiled => abi::RT_STEP_PROGRAM_COMPILED,
            StepProgram::Fused => abi::RT_STEP_PROGRAM_FUSED,
        };
        let status = sys::set_step_program(&mut self.handle, raw, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("set_step_program", status, &err));
        }
        Ok(())
    }

    /// How many of those passes, discarded ones included, had to copy their
    /// sequences' recurrent states side by side
    /// (`rt_engine_rows_joined_get`, packet GDB).
    pub fn passes_joined(&self) -> Result<u64, OmError> {
        let (mut joined, mut err) = (0, blank_error());
        let status = sys::rows_joined_get(&self.handle, &mut joined, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("passes_joined", status, &err));
        }
        Ok(joined)
    }

    /// Bounds the freed buffers MLX keeps for reuse on this engine's behalf
    /// (`rt_engine_set_cache_limit`, packet MEM-1). Before the first step.
    pub fn set_cache_limit(&mut self, bytes: u64) -> Result<(), OmError> {
        let mut err = blank_error();
        let status = sys::set_cache_limit(&mut self.handle, bytes, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("set_cache_limit", status, &err));
        }
        Ok(())
    }

    /// The step program's setting and counts (`rt_engine_step_program_get`).
    pub fn step_program_stats(&self) -> Result<StepProgramStats, OmError> {
        let (mut raw, mut err) = ((0u32, 0u64, 0u64, 0u64, 0u64), blank_error());
        let status = sys::step_program_get(&self.handle, &mut raw, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("step_program_stats", status, &err));
        }
        let mode = match raw.0 {
            abi::RT_STEP_PROGRAM_OFF => StepProgram::Off,
            abi::RT_STEP_PROGRAM_COMPILED => StepProgram::Compiled,
            abi::RT_STEP_PROGRAM_FUSED => StepProgram::Fused,
            other => {
                return Err(OmError::Refused(format!(
                    "engine.step_program_stats: the engine reports a mode this crate does not know (mode={other})"
                )))
            }
        };
        Ok(StepProgramStats {
            mode,
            programs: raw.1,
            steps: raw.2,
            traces: raw.3,
            stacked: raw.4,
        })
    }

    /// Sets the math of the executor's transcendental ops
    /// (`rt_engine_set_math`, packet T-S1c). The engine refuses with `BUSY`
    /// once a step has been submitted, and with `UNSUPPORTED` on an executor
    /// that has no pinned math.
    pub fn set_math(&mut self, mode: Math) -> Result<(), OmError> {
        let mut err = blank_error();
        let status = sys::set_math(&mut self.handle, mode.code(), &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("set_math", status, &err));
        }
        Ok(())
    }

    /// The math setting and the pinned ops built (`rt_engine_math_get`).
    pub fn math_stats(&self) -> Result<MathStats, OmError> {
        let (mut raw, mut err) = ((0u32, 0u64), blank_error());
        let status = sys::math_get(&self.handle, &mut raw, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("math_stats", status, &err));
        }
        let mode = match raw.0 {
            abi::RT_MATH_LIBRARY => Math::Library,
            abi::RT_MATH_PINNED => Math::Pinned,
            abi::RT_MATH_EXACT => Math::Exact,
            abi::RT_MATH_FIXED => Math::Fixed,
            other => {
                return Err(OmError::Refused(format!(
                    "engine.math_stats: the engine reports a math this crate does not know (mode={other})"
                )))
            }
        };
        Ok(MathStats {
            mode,
            pinned_nodes: raw.1,
        })
    }

    /// How a verify pass keeps the gated-delta state of its rows
    /// (`rt_engine_set_gdn_verify`, packet GDN-REPLAY): `Keep` keeps every
    /// row's state, `Replay` keeps the inputs and replays the accepted rows at
    /// commit. Both commit the same bits. `BUSY` while a step is in flight,
    /// `UNSUPPORTED` for `Replay` on an executor with no verify pass.
    pub fn set_gdn_verify(&mut self, mode: GdnVerify) -> Result<(), OmError> {
        let mut err = blank_error();
        let raw = match mode {
            GdnVerify::Keep => abi::RT_GDN_VERIFY_KEEP,
            GdnVerify::Replay => abi::RT_GDN_VERIFY_REPLAY,
        };
        let status = sys::set_gdn_verify(&mut self.handle, raw, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("set_gdn_verify", status, &err));
        }
        Ok(())
    }

    /// The verify mode and the replays run (`rt_engine_gdn_verify_get`).
    pub fn gdn_verify_stats(&self) -> Result<GdnVerifyStats, OmError> {
        let (mut raw, mut err) = ((0u32, 0u64, 0u64), blank_error());
        let status = sys::gdn_verify_get(&self.handle, &mut raw, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("gdn_verify_stats", status, &err));
        }
        let mode = match raw.0 {
            abi::RT_GDN_VERIFY_KEEP => GdnVerify::Keep,
            abi::RT_GDN_VERIFY_REPLAY => GdnVerify::Replay,
            other => {
                return Err(OmError::Refused(format!(
                    "engine.gdn_verify_stats: the engine reports a verify mode this crate does not know (mode={other})"
                )))
            }
        };
        Ok(GdnVerifyStats {
            mode,
            replays: raw.1,
            replayed_rows: raw.2,
        })
    }

    /// What MLX's allocator holds, for the whole process
    /// (`rt_engine_memory_get`, packet MEM-1).
    pub fn memory(&self) -> Result<MemoryStats, OmError> {
        let mut raw = abi::rt_memory_stats {
            active_bytes: 0,
            cache_bytes: 0,
            peak_active_bytes: 0,
            cache_limit_bytes: 0,
        };
        let mut err = blank_error();
        let status = sys::memory_get(&self.handle, &mut raw, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("memory", status, &err));
        }
        Ok(MemoryStats {
            active_bytes: raw.active_bytes,
            cache_bytes: raw.cache_bytes,
            peak_active_bytes: raw.peak_active_bytes,
            cache_limit_bytes: (raw.cache_limit_bytes > 0).then_some(raw.cache_limit_bytes),
        })
    }

    /// What the executor's recurrent layer gives for fixed inputs, hashed
    /// (`rt_engine_kernel_answer`): it tells the kernels MLX may choose apart.
    pub fn kernel_answer(&self) -> Result<[u8; 32], OmError> {
        let (mut out, mut err) = ([0u8; 32], blank_error());
        let status = sys::kernel_answer(&self.handle, &mut out, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("kernel_answer", status, &err));
        }
        Ok(out)
    }

    pub fn caps(&self) -> Caps {
        self.caps
    }

    pub fn vocab(&self) -> u32 {
        self.vocab
    }

    /// Marks a page slot as possibly written: its stamp changes. A slot
    /// outside the pool is left alone; the engine refuses the call that names
    /// it.
    fn touch(&mut self, index: u32) {
        if let Some(st) = self.write_stamps.get_mut(index as usize) {
            self.next_stamp += 1;
            *st = self.next_stamp;
        }
    }

    /// The write stamp of `page`'s slot (see the field `write_stamps`): equal
    /// stamps for the same [`PageId`] mean no write through this binding in
    /// between, so a digest taken at the earlier stamp still holds. `None`
    /// for a slot outside the pool. Callers key a cache by the packed id,
    /// which carries the generation, and by this stamp.
    pub fn page_write_stamp(&self, page: PageId) -> Option<u64> {
        self.write_stamps.get(page.index as usize).copied()
    }

    /// Allocates `count` pages.
    pub fn alloc_pages(&mut self, count: u32) -> Result<Vec<PageId>, OmError> {
        let mut out = vec![
            abi::rt_page_ref {
                index: 0,
                generation: 0
            };
            count as usize
        ];
        let mut err = blank_error();
        let status = sys::page_alloc(&mut self.handle, &mut out, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("page_alloc", status, &err));
        }
        for r in &out {
            self.touch(r.index);
        }
        Ok(out.into_iter().map(PageId::from_raw).collect())
    }

    pub fn free_pages(&mut self, pages: &[PageId]) -> Result<(), OmError> {
        // A freed slot's bytes are no one's until it is allocated again; the
        // stamp moves so no cached digest of the old page is taken as current.
        for p in pages {
            self.touch(p.index);
        }
        let raw: Vec<abi::rt_page_ref> = pages.iter().map(|p| p.raw()).collect();
        let mut err = blank_error();
        let status = sys::page_free(&mut self.handle, &raw, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("page_free", status, &err));
        }
        Ok(())
    }

    /// Allocates `count` snapshots; refuses for a model with no recurrence.
    pub fn alloc_snapshots(&mut self, count: u32) -> Result<Vec<SnapshotId>, OmError> {
        let mut out = vec![
            abi::rt_snapshot_ref {
                index: 0,
                generation: 0
            };
            count as usize
        ];
        let mut err = blank_error();
        let status = sys::snapshot_alloc(&mut self.handle, &mut out, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("snapshot_alloc", status, &err));
        }
        out.into_iter()
            .map(|r| {
                SnapshotId::from_raw(r).ok_or_else(|| {
                    refuse(
                        "snapshot_alloc",
                        "the engine returned a snapshot with generation 0",
                        format!("index={}", r.index),
                    )
                })
            })
            .collect()
    }

    pub fn free_snapshots(&mut self, snaps: &[SnapshotId]) -> Result<(), OmError> {
        let raw: Vec<abi::rt_snapshot_ref> = snaps.iter().map(|s| s.raw()).collect();
        let mut err = blank_error();
        let status = sys::snapshot_free(&mut self.handle, &raw, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("snapshot_free", status, &err));
        }
        Ok(())
    }

    fn sized(&self, site: &str, what: &str, bytes: u64) -> Result<usize, OmError> {
        usize::try_from(bytes).map_err(|_| {
            refuse(
                site,
                &format!("the {what} size does not fit usize"),
                format!("bytes={bytes}"),
            )
        })
    }

    /// The pool's own bytes of one page (no conversion). The page must be
    /// live and not in a step in flight.
    pub fn read_page(&mut self, page: PageId) -> Result<Vec<u8>, OmError> {
        let mut out = vec![0u8; self.sized("page_read", "page", self.caps.page_bytes)?];
        let mut err = blank_error();
        let status = sys::page_read_raw(&mut self.handle, page.raw(), &mut out, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("page_read", status, &err));
        }
        Ok(out)
    }

    /// Overwrites a page's bytes. `bytes` must be exactly one page.
    pub fn write_page(&mut self, page: PageId, bytes: &[u8]) -> Result<(), OmError> {
        // Before the call: a refused write may still have changed bytes.
        self.touch(page.index);
        let mut err = blank_error();
        let status = sys::page_write_raw(&mut self.handle, page.raw(), bytes, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("page_write", status, &err));
        }
        Ok(())
    }

    /// The pool's own bytes of one recurrent snapshot.
    pub fn read_snapshot(&mut self, snap: SnapshotId) -> Result<Vec<u8>, OmError> {
        let mut out = Vec::new();
        self.read_snapshot_into(snap, &mut out)?;
        Ok(out)
    }

    /// As [`Engine::read_snapshot`], into `out`, which ends exactly one
    /// snapshot long. A buffer already that long is reused as it is: no new
    /// allocation and no zero-fill, which on a 20 MB snapshot cost the
    /// driver's thread about a third of the copy (throughput gap assessment
    /// 2026-12-22). Every byte is then overwritten by the copy.
    pub fn read_snapshot_into(
        &mut self,
        snap: SnapshotId,
        out: &mut Vec<u8>,
    ) -> Result<(), OmError> {
        let n = self.sized("snapshot_read", "snapshot", self.caps.snapshot_bytes)?;
        out.resize(n, 0);
        let mut err = blank_error();
        let status = sys::snapshot_read_raw(&mut self.handle, snap.raw(), out, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("snapshot_read", status, &err));
        }
        Ok(())
    }

    /// The same bytes without a copy, for as long as the lease is kept and
    /// whatever happens to the snapshot (packet RES). `None` when the
    /// snapshot's contents are its pool row, which the next step may write:
    /// then they are read with [`Engine::read_snapshot_into`].
    pub fn lease_snapshot(&mut self, snap: SnapshotId) -> Result<Option<StateLease>, OmError> {
        let bytes = self.sized("snapshot_lease", "snapshot", self.caps.snapshot_bytes)?;
        let mut err = blank_error();
        let (status, lease) = sys::snapshot_lease(&mut self.handle, snap.raw(), &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("snapshot_lease", status, &err));
        }
        Ok(lease.map(|lease| StateLease { lease, bytes }))
    }

    /// Overwrites a snapshot's bytes. `bytes` must be exactly one snapshot.
    pub fn write_snapshot(&mut self, snap: SnapshotId, bytes: &[u8]) -> Result<(), OmError> {
        let mut err = blank_error();
        let status = sys::snapshot_write_raw(&mut self.handle, snap.raw(), bytes, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("snapshot_write", status, &err));
        }
        Ok(())
    }

    /// Submits `plan`, waits for it and returns what the engine reported.
    ///
    /// Refuses when the engine rejects the plan, when a sequence or the plan
    /// fails (with the engine's own message), when the answer does not have
    /// the shape the plan asked for, or when the step is not done within
    /// [`COLLECT_DEADLINE`]. A caller that must end one sequence and keep the
    /// others uses [`Engine::run_detailed`], which keeps every status.
    pub fn run(&mut self, plan: &StepPlan) -> Result<StepOutcome, OmError> {
        let report = self.run_detailed(plan).map_err(|f| match f {
            RunFailure::Engine(r) => refuse(
                r.site,
                "the engine refused",
                format!(
                    "status={} ({}), message=\"{}\"",
                    r.status,
                    status_name(r.status),
                    r.message
                ),
            ),
            RunFailure::Binding(e) => e,
        })?;
        if report.status != abi::RT_OK {
            return Err(refuse(
                "run",
                "the engine failed the step",
                format!(
                    "plan_id={}, status={} ({}), message=\"{}\"",
                    plan.plan_id,
                    report.status,
                    status_name(report.status),
                    report.failure
                ),
            ));
        }
        let mut seqs = Vec::with_capacity(report.seqs.len());
        for (planned, got) in plan.seqs.iter().zip(report.seqs) {
            if got.seq_id != planned.seq_id || got.status != abi::RT_OK {
                return Err(refuse(
                    "run",
                    "a sequence's result is not the sequence planned or did not succeed",
                    format!(
                        "plan_id={}, seq_id={}, result_seq_id={}, status={} ({})",
                        plan.plan_id,
                        planned.seq_id,
                        got.seq_id,
                        got.status,
                        status_name(got.status)
                    ),
                ));
            }
            seqs.push(SeqOutcome {
                seq_id: got.seq_id,
                status: got.status,
                tokens: got.tokens,
                snapshot_out: got.snapshot_out,
            });
        }
        Ok(StepOutcome {
            plan_id: report.plan_id,
            seqs,
            logits: report.logits,
            receipt_sha256: report.receipt_sha256,
            encode_ns: report.encode_ns,
            gpu_ns: report.gpu_ns,
            timeline: report.timeline,
        })
    }

    /// Submits `plan`, waits for it and returns the engine's answer with
    /// every status kept: the plan's and each sequence's. A sequence the
    /// engine refused is a [`SeqReport`] with its `RT_*` status and no token,
    /// not an error, so the caller can end that sequence alone. What is an
    /// error: the engine refusing the plan or the collection
    /// ([`RunFailure::Engine`], with the status code), and a broken contract
    /// of the binding ([`RunFailure::Binding`]: an unbuildable plan, an answer
    /// for another plan or another number of sequences, a sequence's tokens
    /// outside the returned tokens, no answer within [`COLLECT_DEADLINE`]).
    pub fn run_detailed(&mut self, plan: &StepPlan) -> Result<StepReport, RunFailure> {
        self.run_drafted(plan, &[])
    }

    /// [`Engine::run_detailed`] with `drafts` proposed after the query of the
    /// plan's one sequence, whose pages must cover them too. The sequence's
    /// tokens are the accepted drafts and one more, and with `emit_logits`
    /// the logits are `1 + drafts` rows, those after the first rejected draft
    /// included. The MLX engine refuses drafts unless it was made with
    /// [`TestArm::Verify`].
    pub fn run_drafted(
        &mut self,
        plan: &StepPlan,
        drafts: &[u32],
    ) -> Result<StepReport, RunFailure> {
        let pending = self.submit(plan, drafts, &[])?;
        self.collect(pending)
    }

    /// [`Engine::run_detailed`] for a plan of one sequence that asks for its
    /// logits, with that row's hidden state after the final norm beside the
    /// report (`emit_logits` 2, packet DIST-5): `hidden_size` float32 values,
    /// from which the logits were read. The step is otherwise the one
    /// `emit_logits` runs. The reference executor has no hidden state and
    /// fails the sequence by name.
    pub fn run_tapped(&mut self, plan: &StepPlan) -> Result<(StepReport, Vec<f32>), RunFailure> {
        if plan.seqs.len() != 1 || !plan.seqs[0].emit_logits {
            return Err(RunFailure::Binding(refuse(
                "run_tapped",
                "the hidden state is read for one sequence that asks for its logits",
                format!("plan_id={}, seqs={}", plan.plan_id, plan.seqs.len()),
            )));
        }
        let mut buf = PlanBuf::relayed(plan, &[], &[]).map_err(RunFailure::Binding)?;
        buf.seqs[0].emit_logits = 2;
        let floats = self.vocab as usize + self.hidden as usize;
        let pending = self.submit_buf(plan, &buf, 0, floats)?;
        let mut report = self.collect(pending)?;
        // A failed step returns no logits, and so no hidden state.
        let hidden = if report.logits.is_empty() {
            Vec::new()
        } else {
            report.logits.split_off(self.vocab as usize)
        };
        Ok((report, hidden))
    }

    /// Whether step capture is on ([`Engine::set_capture`]).
    pub fn capture(&self) -> bool {
        self.capture
    }

    /// Turns step capture on or off (`rt_engine_set_capture`, packet
    /// ASYNC-1): with it on, every report carries [`StepReport::capture`].
    /// Only before the first step; the engine refuses with `BUSY` after.
    pub fn set_capture(&mut self, on: bool) -> Result<(), OmError> {
        let mut err = blank_error();
        let status = sys::set_capture(&mut self.handle, on, &mut err);
        if status != abi::RT_OK {
            return Err(engine_error("set_capture", status, &err));
        }
        self.capture = on;
        Ok(())
    }

    /// Submits `plan` without waiting (packet ASYNC-1): the depth-2 loop
    /// holds two of these. `drafts` as [`Engine::run_drafted`]; `relay` names
    /// the sequences whose one query token (the placeholder 0) is the token
    /// the engine sampled for them in the step it runs just before this one
    /// (`RT_SEQ_RELAY`). Steps run in the order they are submitted;
    /// [`Engine::collect`] takes them in any order.
    pub fn submit(
        &mut self,
        plan: &StepPlan,
        drafts: &[u32],
        relay: &[u64],
    ) -> Result<Pending, RunFailure> {
        let buf = PlanBuf::relayed(plan, drafts, relay).map_err(RunFailure::Binding)?;
        let emitting = plan.seqs.iter().filter(|s| s.emit_logits).count() * (1 + drafts.len());
        let logits_floats = emitting.checked_mul(self.vocab as usize).ok_or_else(|| {
            RunFailure::Binding(refuse(
                "run",
                "the logits size does not fit usize",
                format!("rows={emitting}"),
            ))
        })?;
        self.submit_buf(plan, &buf, drafts.len(), logits_floats)
    }

    /// Hands `buf`, the buffers of `plan` with `drafts` draft tokens, to the
    /// engine; the answer is to carry `logits_floats` floats.
    fn submit_buf(
        &mut self,
        plan: &StepPlan,
        buf: &PlanBuf,
        drafts: usize,
        logits_floats: usize,
    ) -> Result<Pending, RunFailure> {
        // The step may write rows at [context_len, context_len + rows), drafts
        // included, whether or not it succeeds.
        let pt = u64::from(self.caps.page_tokens.max(1));
        for s in &plan.seqs {
            let first = u64::from(s.context_len) / pt;
            let end = u64::from(s.context_len) + (s.tokens.len() + drafts) as u64;
            let last = end.div_ceil(pt);
            for p in s.pages.iter().take(last as usize).skip(first as usize) {
                self.touch(p.index);
            }
        }
        let mut ticket = 0u64;
        let mut err = blank_error();
        let status = sys::submit(&mut self.handle, buf, &mut ticket, &mut err);
        if status != abi::RT_OK {
            return Err(RunFailure::Engine(EngineRefusal {
                site: "submit",
                status,
                message: message(&err),
            }));
        }
        let writes = plan
            .seqs
            .iter()
            .map(|s| {
                let first = u64::from(s.context_len) / pt;
                let end = u64::from(s.context_len) + (s.tokens.len() + drafts) as u64;
                let last = end.div_ceil(pt);
                let mut pages: Vec<PageId> = Vec::new();
                for p in s.pages.iter().take(last as usize).skip(first as usize) {
                    if !pages.contains(p) {
                        pages.push(*p);
                    }
                }
                (pages, s.snapshot_out)
            })
            .collect();
        Ok(Pending {
            ticket,
            plan_id: plan.plan_id,
            seq_ids: plan.seqs.iter().map(|s| s.seq_id).collect(),
            writes,
            drafts,
            logits_floats,
        })
    }

    /// Waits for a submitted step and returns its report, as
    /// [`Engine::run_drafted`] does; with capture on, the report carries what
    /// the step left in its pages and snapshots, and the engine's copy is
    /// released.
    pub fn collect(&mut self, pending: Pending) -> Result<StepReport, RunFailure> {
        let mut err = blank_error();
        let mut result = ResultBuf::new(
            pending.seq_ids.len(),
            pending.seq_ids.len() + pending.drafts,
            pending.logits_floats,
        );
        self.await_collect_detail(&pending, &mut result, &mut err)?;
        let logits_floats = pending.logits_floats;
        let capture = if self.capture {
            Some(self.take_capture(&pending).map_err(RunFailure::Binding)?)
        } else {
            None
        };
        let r = &result.result;
        self.check_result_identity(&pending, &result)?;
        let failed_step = r.status != abi::RT_OK;
        // A failed step may return fewer logits than it was asked for; the
        // count is checked only for a step that succeeded.
        if !failed_step {
            self.check_logits_count(&pending, &result, logits_floats)?;
        }
        let seqs = self.build_seqs(&pending, &result)?;
        let logits = if failed_step {
            Vec::new()
        } else {
            result.logits[..logits_floats].to_vec()
        };
        Ok(StepReport {
            plan_id: r.plan_id,
            status: r.status,
            failure: message(&result.detail.failure),
            seqs,
            logits,
            receipt_sha256: r.receipt_sha256,
            encode_ns: r.encode_ns,
            gpu_ns: r.gpu_ns,
            timeline: Timeline {
                submit_ns: result.detail.submit_ns,
                start_ns: result.detail.start_ns,
                exec_end_ns: result.detail.exec_end_ns,
                done_ns: result.detail.done_ns,
            },
            capture,
        })
    }

    /// Waits for `sys::collect_detail` to report the step finished, polling
    /// with the collect deadline. Returns `RunFailure::Binding` on timeout and
    /// `RunFailure::Engine` on any other non-OK status.
    fn await_collect_detail(
        &mut self,
        pending: &Pending,
        result: &mut ResultBuf,
        err: &mut abi::rt_error,
    ) -> Result<(), RunFailure> {
        let started = Instant::now();
        loop {
            let status = sys::collect_detail(&mut self.handle, pending.ticket, result, err);
            match status {
                abi::RT_OK => break,
                abi::RT_NOT_READY => {
                    if started.elapsed() > COLLECT_DEADLINE {
                        return Err(RunFailure::Binding(refuse(
                            "collect",
                            "the step was not done in time",
                            format!(
                                "ticket={}, plan_id={}, waited_ms={}",
                                pending.ticket,
                                pending.plan_id,
                                started.elapsed().as_millis()
                            ),
                        )));
                    }
                    std::thread::sleep(Duration::from_micros(50));
                }
                other => {
                    return Err(RunFailure::Engine(EngineRefusal {
                        site: "collect",
                        status: other,
                        message: message(err),
                    }))
                }
            }
        }
        Ok(())
    }

    /// Checks that the collected result belongs to the submitted plan: same
    /// plan id and the same number of sequences.
    fn check_result_identity(
        &self,
        pending: &Pending,
        result: &ResultBuf,
    ) -> Result<(), RunFailure> {
        let r = &result.result;
        if r.plan_id != pending.plan_id || r.seq_count as usize != pending.seq_ids.len() {
            return Err(RunFailure::Binding(refuse(
                "run",
                "the result is not for the plan submitted",
                format!(
                    "plan_id={}, result_plan_id={}, seqs={}, result_seqs={}",
                    pending.plan_id,
                    r.plan_id,
                    pending.seq_ids.len(),
                    r.seq_count
                ),
            )));
        }
        Ok(())
    }

    /// Checks that a successful step returned the number of logits the plan
    /// asked for.
    fn check_logits_count(
        &self,
        pending: &Pending,
        result: &ResultBuf,
        logits_floats: usize,
    ) -> Result<(), RunFailure> {
        let r = &result.result;
        if r.logits_count != logits_floats as u64 {
            return Err(RunFailure::Binding(refuse(
                "run",
                "the engine returned another number of logits than the plan asked for",
                format!(
                    "plan_id={}, expected={logits_floats}, got={}",
                    pending.plan_id, r.logits_count
                ),
            )));
        }
        Ok(())
    }

    /// Builds the per-sequence reports, slicing each sequence's tokens out of
    /// the returned token buffer and validating their range.
    fn build_seqs(
        &self,
        pending: &Pending,
        result: &ResultBuf,
    ) -> Result<Vec<SeqReport>, RunFailure> {
        let r = &result.result;
        let mut seqs = Vec::with_capacity(pending.seq_ids.len());
        for (planned, got) in pending.seq_ids.iter().zip(&result.seqs) {
            if got.seq_id != *planned {
                return Err(RunFailure::Binding(refuse(
                    "run",
                    "a sequence's result is not the sequence planned",
                    format!(
                        "plan_id={}, seq_id={}, result_seq_id={}",
                        pending.plan_id, planned, got.seq_id
                    ),
                )));
            }
            let tokens = if got.status == abi::RT_OK {
                let start = got.token_offset as usize;
                let end = start
                    .checked_add(got.token_count as usize)
                    .filter(|e| *e <= (r.token_count as usize).min(result.tokens.len()))
                    .ok_or_else(|| {
                        RunFailure::Binding(refuse(
                            "run",
                            "a sequence's tokens lie outside the returned tokens",
                            format!(
                                "plan_id={}, seq_id={}, token_offset={}, token_count={}, returned={}",
                                pending.plan_id,
                                got.seq_id,
                                got.token_offset,
                                got.token_count,
                                r.token_count
                            ),
                        ))
                    })?;
                result.tokens[start..end].to_vec()
            } else {
                Vec::new()
            };
            seqs.push(SeqReport {
                seq_id: got.seq_id,
                status: got.status,
                tokens,
                accepted_drafts: got.accepted_drafts,
                snapshot_out: SnapshotId::from_raw(got.snapshot_out),
            });
        }
        Ok(seqs)
    }

    /// Reads every page and snapshot `pending` may have written from the
    /// engine's capture, then releases it. A ref the engine did not capture
    /// is a broken contract (the engine captures by the same write rule).
    fn take_capture(&mut self, pending: &Pending) -> Result<StepCapture, OmError> {
        let mut cap = StepCapture::default();
        let page_bytes = self.caps.page_bytes as usize;
        let snap_bytes = self.caps.snapshot_bytes as usize;
        let mut err = blank_error();
        for (pages, snap) in &pending.writes {
            for p in pages {
                if cap.page(*p).is_some() {
                    continue;
                }
                let mut bytes = vec![0u8; page_bytes];
                let st = sys::capture_read(
                    &mut self.handle,
                    pending.ticket,
                    abi::RT_CAPTURE_PAGE,
                    (p.index, p.generation),
                    &mut bytes,
                    &mut err,
                );
                if st != abi::RT_OK {
                    return Err(engine_error("capture_read", st, &err));
                }
                cap.pages.push((*p, bytes));
            }
            if let Some(sn) = snap {
                let mut bytes = vec![0u8; snap_bytes];
                let st = sys::capture_read(
                    &mut self.handle,
                    pending.ticket,
                    abi::RT_CAPTURE_SNAPSHOT,
                    (sn.index, sn.generation),
                    &mut bytes,
                    &mut err,
                );
                if st != abi::RT_OK {
                    return Err(engine_error("capture_read", st, &err));
                }
                cap.snapshots.push((*sn, bytes));
            }
        }
        let st = sys::capture_release(&mut self.handle, pending.ticket, &mut err);
        if st != abi::RT_OK {
            return Err(engine_error("capture_release", st, &err));
        }
        Ok(cap)
    }
}

#[cfg(test)]
mod count_tests {
    use super::{abi, sys};

    /// Outside audit 2026-12-19 (ONE_MIND.md 8.4.21): a length the ABI's
    /// uint32 count cannot hold is refused with the engine's error shape,
    /// and one it can hold passes unchanged.
    #[test]
    fn a_length_above_u32_is_refused_by_name_and_not_cut() {
        let mut err = abi::rt_error {
            status: 0,
            message: [0; 256],
        };
        assert_eq!(sys::count_u32(0, "rt_page_free", "pages", &mut err), Ok(0));
        assert_eq!(
            sys::count_u32(u32::MAX as usize, "rt_page_free", "pages", &mut err),
            Ok(u32::MAX)
        );
        assert_eq!(err.status, 0);
        // Before the fix `as u32` turned this length into 1.
        let over = u32::MAX as usize + 2;
        assert_eq!(
            sys::count_u32(over, "rt_page_free", "pages", &mut err),
            Err(abi::RT_INVALID_ARGUMENT)
        );
        assert_eq!(err.status, abi::RT_INVALID_ARGUMENT);
        let text: Vec<u8> = err
            .message
            .iter()
            .take_while(|c| **c != 0)
            .map(|c| *c as u8)
            .collect();
        assert_eq!(
            String::from_utf8(text).unwrap(),
            "rt_page_free: pages does not fit the ABI's uint32 count (len=4294967297, \
             limit=4294967295)"
        );
    }
}
