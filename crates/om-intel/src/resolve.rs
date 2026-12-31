//! The rules (ONE_MIND.md §3.4.4). Every function here is pure.
//!
//! Provenance: written in this repository (AtomaIntelligence, 2026-12-12,
//! ONE_MIND.md §3.4.4). No source file is carried.

use crate::kernels::{bands_within, bind_bands, bound_storage, needs, Machine, Registry};
use crate::registry::{certify_bound, KernelClass, KernelSetId, Storage, SubstrateClass, REGISTRY};
use crate::rule::{Evidence, RuleId};
use om_engine_ir::ids::Phase;
use om_engine_ir::kernel::{Band, ContextSpan, RowSpan};
use om_engine_ir::model::{Dtype, FfnKind, LayerKind, ModelFacts};
use om_engine_ir::substrate::{AcceleratorArch, Substrate};
use om_ir::{HoleId, OmError};
use std::fmt;

/// Rule AI-P1.
pub const PAGE_TOKENS: u32 = 16;
/// `kMaxSeqsPerPlan` in `native/rt/rt_internal.h`.
const MAX_SEQS_PER_PLAN: u32 = 256;
/// `kMaxBlockTableLen` in `native/rt/rt_internal.h`: pages one sequence may name.
const MAX_BLOCK_TABLE_LEN: u64 = 1 << 22;
/// Rule AI-Q2.
const TOKEN_BUDGET: u32 = 512;
/// Rule AI-Q2: the most query rows one prefill step takes.
pub const PREFILL_CHUNK: u32 = 512;
/// The in-flight pair. The plan validator forbids a step's output snapshot
/// from aliasing its input. Packet SV-2, ONE_MIND.md §8.4.9: this is not the
/// reuse count. Reuse checkpoints are additional slabs.
const IN_FLIGHT_SNAPSHOTS: u64 = 2;
/// The ABI returns float32 logits.
const LOGIT_BYTES: u64 = 4;

/// What the activation is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Purpose {
    /// Check answers against the oracle. No weights are loaded.
    Verify,
    /// Serve requests from a loaded checkpoint.
    Serve,
}

/// What the operator states. Nothing here is defaulted: a `None` the rules
/// need is answered with the hole that would have supplied it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Operator {
    pub purpose: Purpose,
    /// The longest context one sequence may reach, in tokens.
    pub context_tokens: u32,
    /// Bytes the engine may hold on the device, as stated. `None` answers
    /// `H-ACCEL-01`. The server's serving plan starts instead from the
    /// accelerator's working set, which a stated value may lower (rule AI-M0).
    pub device_budget_bytes: Option<u64>,
    /// Bytes kept free for activations and scratch. Calibration at attach
    /// will measure this (hole `H-CALIB-01`).
    pub working_reserve_bytes: Option<u64>,
    /// Resident bytes of the loaded checkpoint, which model discovery reads
    /// from it. `None` in a serving plan answers `H-DISCOVER-01`. Must be
    /// `None` when verifying.
    pub weights_bytes: Option<u64>,
    /// `None`: as many sequences as fit.
    pub max_running: Option<u32>,
    /// Whether a later request may take up what an earlier one computed.
    /// Without it no reuse checkpoint is kept and none is counted.
    pub prefix_reuse: bool,
    /// Checkpoint stride in pages. Packet SV-2, ONE_MIND.md §8.4.9.
    /// Required when the model has a recurrent layer and `prefix_reuse` is
    /// on. `None` is not a default: [`size_memory`] refuses with "checkpoint
    /// stride is absent". A model with no recurrent layer does not require a
    /// stride. Refused with `prefix_reuse` off, where nothing would read it.
    pub checkpoint_stride: Option<u32>,
    /// Recurrent states each running sequence has in memory outside the
    /// snapshot pool from one step to the next, because the executor keeps
    /// them as arrays (packet RES, ONE_MIND.md §8.4.25). 0 when every state
    /// is a pool row.
    pub states_outside_pool: u32,
}

/// Rule AI-A1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Style {
    pub global_attention: bool,
    pub sliding_attention: bool,
    pub gated_delta: bool,
    pub mamba2: bool,
    /// Any layer's feed-forward is a sparse mixture of experts.
    pub moe: bool,
}

impl Style {
    pub fn of(model: &ModelFacts) -> Self {
        let has = |k| model.layers.iter().any(|l| l.kind == k);
        Self {
            global_attention: has(LayerKind::FullAttention),
            sliding_attention: has(LayerKind::SlidingAttention),
            gated_delta: has(LayerKind::GatedDelta),
            mamba2: has(LayerKind::Mamba2),
            moe: model.layers.iter().any(|l| l.ffn == FfnKind::Moe),
        }
    }
}

impl fmt::Display for Style {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mixers = [
            (self.global_attention, "global attention"),
            (self.sliding_attention, "sliding attention"),
            (self.gated_delta, "gated-delta"),
            (self.mamba2, "mamba2"),
        ];
        let mut first = true;
        for (present, name) in mixers {
            if present {
                if !first {
                    f.write_str(" + ")?;
                }
                f.write_str(name)?;
                first = false;
            }
        }
        f.write_str(if self.moe {
            ", sparse MoE"
        } else {
            ", dense feed-forward"
        })
    }
}

/// The rows of a verify pass the MLX executor takes: a sequence's own token
/// and 1, 3, 7 or 15 drafts (`validate_mlx_step`, R-036's widths).
pub const VERIFY_ROWS: [u32; 4] = [2, 4, 8, 16];

/// The bands a served step can fall in (K-R3): a prefill chunk of 1 to
/// `prefill_rows` rows at any context, a decode pass of any number of
/// one-token rows once a prompt is held (a context of two or more after the
/// step), and a verify pass of [`VERIFY_ROWS`]. The server binds these at
/// attach with its page as the chunk; [`select_kernels`] binds them with
/// [`PREFILL_CHUNK`].
pub fn served_bands(prefill_rows: u32) -> Vec<Band> {
    let mut bands = bands_within(
        Phase::PrefillChunk,
        RowSpan {
            min: 1,
            max: prefill_rows,
        },
        ContextSpan {
            min: 1,
            max: u32::MAX,
        },
    );
    bands.extend(bands_within(
        Phase::Decode,
        RowSpan::ANY,
        ContextSpan {
            min: 2,
            max: u32::MAX,
        },
    ));
    for rows in VERIFY_ROWS {
        bands.extend(bands_within(
            Phase::Verify,
            RowSpan {
                min: rows,
                max: rows,
            },
            ContextSpan {
                min: rows + 1,
                max: u32::MAX,
            },
        ));
    }
    bands
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelPlan {
    pub set: KernelSetId,
    pub class: KernelClass,
    /// The element types the kernels keep K/V pages and recurrent state in.
    pub storage: Storage,
    /// The §9 ledger rows that certify the kernels on this machine.
    pub receipts: Vec<&'static str>,
    /// One binding per layer kind the model uses, in `LayerKind::ALL` order.
    pub bindings: Vec<(LayerKind, KernelSetId)>,
}

fn bindings(model: &ModelFacts, set: KernelSetId) -> Vec<(LayerKind, KernelSetId)> {
    LayerKind::ALL
        .iter()
        .filter(|k| model.count(**k) > 0)
        .map(|k| (*k, set))
        .collect()
}

/// Rules AI-K1 to AI-K3 and AI-S2. Verifying takes a set of the coarse
/// registry, keyed by substrate class; `arch` is not read. Serving binds the
/// kernel network, the same one the server binds, keyed by the arch id.
pub fn select_kernels(
    machine: &Machine<'_>,
    arch: &Result<Option<AcceleratorArch>, OmError>,
    model: &ModelFacts,
    purpose: Purpose,
) -> Result<KernelPlan, OmError> {
    match purpose {
        Purpose::Verify => oracle(machine.substrate, model),
        Purpose::Serve => served(machine, arch, model),
    }
}

fn oracle(substrate: &Substrate, model: &ModelFacts) -> Result<KernelPlan, OmError> {
    let mut reasons = Vec::new();
    for set in REGISTRY.iter().filter(|s| s.class == KernelClass::Oracle) {
        match set.eligible(substrate, model) {
            Ok(receipt) => {
                return Ok(KernelPlan {
                    set: set.id,
                    class: set.class,
                    storage: set.storage,
                    receipts: vec![receipt],
                    bindings: bindings(model, set.id),
                });
            }
            Err(why) => reasons.push(format!("{}: {why}", set.id.name())),
        }
    }
    Err(OmError::Refused(format!(
        "intel.kernels: no oracle kernel set is eligible ({})",
        reasons.join("; ")
    )))
}

fn served(
    machine: &Machine<'_>,
    arch: &Result<Option<AcceleratorArch>, OmError>,
    model: &ModelFacts,
) -> Result<KernelPlan, OmError> {
    let refused = |hole: HoleId, why: &dyn fmt::Display| {
        OmError::Refused(format!("intel.kernels: {}: {why}", hole.code()))
    };
    let model_needs = needs(model).map_err(|e| match e.hole() {
        Some(hole) => refused(hole, &e),
        None => OmError::Refused(format!("intel.kernels: {e}")),
    })?;
    let bound = bind_bands(
        &Registry::shipped()?,
        machine,
        &model_needs,
        Purpose::Serve,
        &served_bands(PREFILL_CHUNK),
    )
    // With no device there is nothing to say about one operation: the answer
    // is the bare hole.
    .map_err(|e| match machine.accelerator {
        None => OmError::hole(e.hole()),
        Some(_) => refused(e.hole(), &e),
    })?;
    let receipts = certify_bound(machine.substrate, arch, &bound)?.receipts;
    let storage = bound_storage(model, &bound)?;
    Ok(KernelPlan {
        set: KernelSetId::MlxNetwork,
        class: KernelClass::Throughput,
        storage,
        receipts,
        bindings: bindings(model, KernelSetId::MlxNetwork),
    })
}

/// Threads the engine shell runs: its execution thread, which also calls the
/// completion callback (`RT_COMPLETION_INLINE`, the engine's default). No
/// rule sets the engine's detached mode, which would add a second.
const ENGINE_THREADS: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThreadPlan {
    /// Worker threads of the HTTP edge runtime.
    pub edge_threads: u32,
    /// Threads the engine shell runs (§3.4.3).
    pub engine_threads: u32,
    /// The planner runs on its own thread (§3.4.1 S3).
    pub planner_threads: u32,
}

/// Rule AI-T1.
pub fn thread_plan(substrate: &Substrate) -> ThreadPlan {
    let engine_threads = ENGINE_THREADS;
    let planner_threads = 1;
    ThreadPlan {
        edge_threads: substrate
            .logical_cores
            .saturating_sub(engine_threads + planner_threads)
            .max(1),
        engine_threads,
        planner_threads,
    }
}

/// Rule AI-M1. `kv` is the element type of the pages.
pub fn page_bytes(model: &ModelFacts, kv: Dtype) -> u64 {
    (PAGE_TOKENS as u64)
        .saturating_mul(model.kv_elems_per_token())
        .saturating_mul(kv.bytes())
}

fn pages_for(context_tokens: u32) -> u64 {
    (context_tokens as u64).div_ceil(PAGE_TOKENS as u64)
}

/// Rule AI-M4, the cost of one sequence at `context_tokens`.
pub fn per_sequence_bytes(
    context_tokens: u32,
    page_bytes: u64,
    snapshot_bytes: u64,
    snapshots: u64,
) -> u64 {
    checked_cost(context_tokens, page_bytes, snapshot_bytes, snapshots).unwrap_or(u64::MAX)
}

fn checked_cost(
    context_tokens: u32,
    page_bytes: u64,
    snapshot_bytes: u64,
    snapshots: u64,
) -> Option<u64> {
    pages_for(context_tokens)
        .checked_mul(page_bytes)?
        .checked_add(snapshots.checked_mul(snapshot_bytes)?)
}

/// Rule AI-M4, how many sequences fit. `per_sequence` must not be zero.
pub fn fit(usable: u64, per_sequence: u64) -> u64 {
    usable / per_sequence
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryPlan {
    pub page_tokens: u32,
    /// K and V bytes of one page over all attention layers; 0 with no
    /// attention layer.
    pub page_bytes: u64,
    pub snapshot_bytes: u64,
    /// The device budget less the weights and the working reserve.
    pub usable_bytes: u64,
    pub per_sequence_bytes: u64,
    pub max_running: u32,
    /// `Derived` when the rules chose it, `Declared` when the operator did.
    pub max_running_evidence: Evidence,
    /// `max_running`, capped at `MAX_SEQS_PER_PLAN`.
    pub max_seqs_per_step: u32,
    pub page_count: u32,
    pub snapshot_count: u32,
    /// Host spill pages. This plan sets 0.
    pub host_page_count: u32,
    /// Step plans in flight. This plan sets 1.
    pub max_in_flight: u32,
    pub token_budget: u32,
    pub prefill_chunk: u32,
    pub prefix_cache: bool,
    /// Bytes of the logits buffer of one full step. A working reserve below
    /// this is refused.
    pub logits_bytes: u64,
    /// 0 when the model has no recurrent layer or prefix reuse is off.
    pub checkpoint_stride: u32,
    /// Reuse checkpoints for one sequence, from the stride and the context.
    pub reuse_checkpoints: u64,
    /// 0, or 2 when the model has recurrent layers (the in-flight pair).
    pub in_flight_snapshots: u64,
    /// Snapshot memory per stride: the bytes of the one checkpoint slab taken
    /// at each stride boundary. 0 where none is kept: no recurrent layer, or
    /// prefix reuse off.
    pub snapshot_bytes_per_stride: u64,
}

/// Packet SV-2, ONE_MIND.md §8.4.9.
/// One checkpoint per stride boundary that fits in `context_tokens`, plus
/// the prompt-end slab when the prompt length is not a multiple of the
/// stride. LMCache unfull chunk: a rule, not a tuned constant.
/// Since packet MEM-6 the scheduler keeps no prompt-end state: that slab is
/// one more slot in the pool every request shares.
/// `stride_pages` and `page_tokens` are required. Neither has a default.
pub fn reuse_checkpoints(context_tokens: u32, stride_pages: u32, page_tokens: u32) -> u64 {
    let chunk = u64::from(stride_pages).saturating_mul(u64::from(page_tokens));
    if chunk == 0 {
        return 0;
    }
    let tokens = u64::from(context_tokens);
    let full = tokens / chunk;
    let unfull = tokens % chunk != 0;
    full + u64::from(unfull)
}

fn refuse(text: String) -> OmError {
    OmError::Refused(text)
}

fn unstored(what: &str, field: &str) -> OmError {
    refuse(format!(
        "intel.memory: {}: the model keeps {what} and the kernels state no element type for it \
         ({field}=none)",
        RuleId::K3
    ))
}

/// The bytes a device kernel set's plan divides, and where they came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceBudget {
    pub bytes: u64,
    /// `Probed`: the device's working set. `Declared`: the operator's number.
    pub evidence: Evidence,
}

/// Rule AI-M0: the working set the device reports, lowered by the operator's
/// number. Nothing is taken off it for a margin (open question Q10). A number
/// above the working set is refused with both; with neither figure the answer
/// is the hole.
pub fn device_budget(
    working_set: Option<u64>,
    stated: Option<u64>,
) -> Result<DeviceBudget, OmError> {
    let (bytes, evidence) = match (working_set, stated) {
        (Some(set), Some(n)) if n > set => {
            return Err(refuse(format!(
                "intel.budget: the stated device budget is above the working set the device \
                 reports (stated={n}, working_set_bytes={set})"
            )))
        }
        (_, Some(n)) => (n, Evidence::Declared),
        (Some(set), None) => (set, Evidence::Probed),
        (None, None) => return Err(OmError::hole(HoleId::Accel01)),
    };
    Ok(DeviceBudget { bytes, evidence })
}

/// Bytes of one unit of each pool, for an executor that does not keep the
/// model's elements one by one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolUnits {
    /// A page of [`PAGE_TOKENS`] tokens.
    pub page_bytes: u64,
    /// One sequence's recurrent state.
    pub snapshot_bytes: u64,
}

/// How the executor lays its two pools out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolLayout {
    /// The model's elements, each in the type the kernels keep (rule AI-M1).
    Elements(Storage),
    /// Units of the executor's own layout, stated by the caller.
    Units(PoolUnits),
}

impl From<Storage> for PoolLayout {
    fn from(storage: Storage) -> Self {
        PoolLayout::Elements(storage)
    }
}

impl From<PoolUnits> for PoolLayout {
    fn from(units: PoolUnits) -> Self {
        PoolLayout::Units(units)
    }
}

impl PoolLayout {
    fn units(self, model: &ModelFacts) -> Result<PoolUnits, OmError> {
        let storage = match self {
            PoolLayout::Units(units) => return Ok(units),
            PoolLayout::Elements(storage) => storage,
        };
        Ok(PoolUnits {
            page_bytes: match storage.kv {
                Some(kv) => page_bytes(model, kv),
                None if model.kv_elems_per_token() == 0 => 0,
                None => return Err(unstored("K/V pages", "storage.kv")),
            },
            snapshot_bytes: match storage.state {
                Some(state) => model
                    .state_elems_per_sequence()
                    .saturating_mul(state.bytes()),
                None if model.state_elems_per_sequence() == 0 => 0,
                None => return Err(unstored("recurrent state", "storage.state")),
            },
        })
    }
}

/// Rules AI-M1 to AI-M4, AI-P1 to AI-P5, AI-Q1 to AI-Q3 and AI-V1.
/// `layout` is the two element types of the chosen kernels (AI-K3), or the
/// units of an executor that lays its pools out otherwise. `model` is
/// validated here: its fields are public, and the bound on its element counts
/// is what keeps the byte counts below from wrapping.
pub fn size_memory(
    model: &ModelFacts,
    layout: impl Into<PoolLayout>,
    op: &Operator,
) -> Result<MemoryPlan, OmError> {
    model.validate()?;
    if op.context_tokens == 0 {
        return Err(refuse("intel.memory: context_tokens is zero".into()));
    }
    let pages = pages_for(op.context_tokens);
    if pages > MAX_BLOCK_TABLE_LEN {
        return Err(refuse(format!(
            "intel.memory: one sequence would name more pages than a plan may carry \
             (context_tokens={}, pages={pages}, max_pages={MAX_BLOCK_TABLE_LEN})",
            op.context_tokens
        )));
    }
    let budget = op
        .device_budget_bytes
        .ok_or(OmError::hole(HoleId::Accel01))?;
    let reserve = op
        .working_reserve_bytes
        .ok_or(OmError::hole(HoleId::Calib01))?;
    let weights = match (op.purpose, op.weights_bytes) {
        (Purpose::Serve, Some(w)) => w,
        (Purpose::Serve, None) => return Err(OmError::hole(HoleId::Discover01)),
        (Purpose::Verify, None) => 0,
        (Purpose::Verify, Some(w)) => {
            return Err(refuse(format!(
                "intel.memory: the oracle loads no weights, so verifying takes layer facts only \
                 (weights_bytes={w})"
            )))
        }
    };
    let fixed = weights.saturating_add(reserve);
    if fixed >= budget {
        return Err(refuse(format!(
            "intel.memory: the model does not fit the device budget \
             (device_budget_bytes={budget}, weights_bytes={weights}, working_reserve_bytes={reserve})"
        )));
    }
    let usable = budget - fixed;

    let PoolUnits {
        page_bytes,
        snapshot_bytes,
    } = layout.into().units(model)?;
    // Explicit executor units must pay for every pool the model uses.
    // Otherwise even a nonzero cost can silently omit half a hybrid model.
    if page_bytes == 0 && model.kv_elems_per_token() != 0 {
        return Err(refuse(
            "intel.memory: K/V pages require nonzero page_bytes".into(),
        ));
    }
    if snapshot_bytes == 0 && model.has_recurrent() {
        return Err(refuse(
            "intel.memory: recurrent state requires nonzero snapshot_bytes".into(),
        ));
    }
    // Packet SV-2, ONE_MIND.md §8.4.9. After the holes, so a missing budget
    // is still that hole. A recurrent model with no stride refuses by name.
    if let (false, Some(s)) = (op.prefix_reuse, op.checkpoint_stride) {
        return Err(refuse(format!(
            "intel.memory: a checkpoint stride does nothing with prefix reuse off \
             (prefix_reuse=false, checkpoint_stride={s})"
        )));
    }
    let (in_flight, stride, reuse) = if !model.has_recurrent() {
        (0, 0, 0)
    } else if !op.prefix_reuse {
        (IN_FLIGHT_SNAPSHOTS, 0, 0)
    } else {
        let stride = match op.checkpoint_stride {
            None => return Err(refuse("checkpoint stride is absent".into())),
            Some(0) => return Err(refuse("checkpoint stride is zero".into())),
            Some(s) => s,
        };
        (
            IN_FLIGHT_SNAPSHOTS,
            stride,
            reuse_checkpoints(op.context_tokens, stride, PAGE_TOKENS),
        )
    };
    let snapshots_per_running = in_flight + reuse;
    let outside = u64::from(op.states_outside_pool);
    let per_sequence = checked_cost(
        op.context_tokens,
        page_bytes,
        snapshot_bytes,
        snapshots_per_running + outside,
    ).ok_or_else(|| refuse(format!(
        "intel.memory: sequence cost overflows u64 (page_bytes={page_bytes}, snapshot_bytes={snapshot_bytes}, context_tokens={})", op.context_tokens
    )))?;
    let fits = fit(usable, per_sequence);
    if fits == 0 {
        return Err(refuse(format!(
            "intel.memory: not one sequence of this context fits \
             (usable_bytes={usable}, per_sequence_bytes={per_sequence}, context_tokens={})",
            op.context_tokens
        )));
    }
    let (max_running, max_running_evidence) = match op.max_running {
        None => (fits.min(u32::MAX as u64) as u32, Evidence::Derived),
        Some(0) => return Err(refuse("intel.memory: max_running is zero".into())),
        Some(n) if n as u64 > fits => {
            return Err(refuse(format!(
                "intel.memory: max_running does not fit (asked={n}, fits={fits}, \
                 usable_bytes={usable}, per_sequence_bytes={per_sequence})"
            )))
        }
        Some(n) => (n, Evidence::Declared),
    };
    let max_seqs_per_step = max_running.min(MAX_SEQS_PER_PLAN);
    let logits_bytes = max_seqs_per_step as u64 * model.vocab_size as u64 * LOGIT_BYTES;
    if reserve < logits_bytes {
        return Err(refuse(format!(
            "intel.memory: the working reserve is smaller than the logits buffer alone \
             (working_reserve_bytes={reserve}, logits_bytes={logits_bytes}, \
             max_seqs_per_step={max_seqs_per_step}, vocab_size={})",
            model.vocab_size
        )));
    }

    let snapshot_count = snapshots_per_running * max_running as u64;
    let snapshot_count = u32::try_from(snapshot_count).map_err(|_| {
        refuse(format!(
            "intel.memory: snapshot_count exceeds the ABI's 32-bit field (snapshots={snapshot_count})"
        ))
    })?;
    // Cannot underflow: usable >= max_running x per_sequence, and that
    // product already contains these states. A model with no attention layer
    // has page_bytes 0 and takes no pages.
    let states = u64::from(snapshot_count) + outside * u64::from(max_running);
    let page_count = (usable - states * snapshot_bytes)
        .checked_div(page_bytes)
        .unwrap_or(0);
    let page_count = u32::try_from(page_count).map_err(|_| {
        refuse(format!(
            "intel.memory: page_count exceeds the ABI's 32-bit field \
             (pages={page_count}, page_bytes={page_bytes}, usable_bytes={usable})"
        ))
    })?;

    Ok(MemoryPlan {
        page_tokens: PAGE_TOKENS,
        page_bytes,
        snapshot_bytes,
        usable_bytes: usable,
        per_sequence_bytes: per_sequence,
        max_running,
        max_running_evidence,
        max_seqs_per_step,
        page_count,
        snapshot_count,
        host_page_count: 0,
        max_in_flight: 1,
        token_budget: TOKEN_BUDGET,
        prefill_chunk: PREFILL_CHUNK,
        prefix_cache: op.prefix_reuse,
        logits_bytes,
        checkpoint_stride: stride,
        reuse_checkpoints: reuse,
        in_flight_snapshots: in_flight,
        snapshot_bytes_per_stride: if stride == 0 { 0 } else { snapshot_bytes },
    })
}

/// Something the rules can see and this build cannot act on. A note never
/// changes a value; it names a cost the plan is carrying.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Note {
    /// K/V and state are stored in a different element type from the model's.
    StorageDiffers { model: Dtype, stored: Storage },
    /// The checkpoint's configuration states no element type, so the kernel
    /// set's storage type could not be compared with it.
    ModelDtypeUnstated { stored: Storage },
    /// One page holds every attention layer's slot, so sliding layers keep
    /// K/V for every token. Past the window it is never read again.
    SlidingKvRetained {
        layers: u32,
        /// Bytes per sequence, at the operator's context, more than a window
        /// behind the sequence head. That sequence never reads them again; a
        /// branch from an earlier restore point reads only the window before it.
        dead_bytes_per_sequence: u64,
        /// The same as a share of the sequence's K/V, in thousandths.
        dead_per_mille: u32,
    },
    /// AI-M0 takes the whole device budget: open question Q10 has no ruling.
    NoBudgetMargin,
    /// The device reports no largest buffer, so AI-M0's buffer clause was not
    /// checked.
    BufferLimitUnreported,
}

impl fmt::Display for Note {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Note::StorageDiffers { model, stored } => write!(
                f,
                "storage differs from the model: the model is {} and this kernel set stores {stored}",
                model.name()
            ),
            Note::ModelDtypeUnstated { stored } => write!(
                f,
                "the model states no element type: this kernel set stores {stored} and that \
                 could not be compared with the checkpoint"
            ),
            Note::SlidingKvRetained {
                layers,
                dead_bytes_per_sequence,
                dead_per_mille,
            } => write!(
                f,
                "sliding K/V retained past the window: {layers} sliding layers hold \
                 {dead_bytes_per_sequence} bytes per sequence more than a window behind its \
                 head, which that sequence never reads again ({}.{}% of its K/V)",
                dead_per_mille / 10,
                dead_per_mille % 10
            ),
            Note::NoBudgetMargin => f.write_str(
                "no margin below the device budget and no free-memory bound are applied (open \
                 question Q10)",
            ),
            Note::BufferLimitUnreported => f.write_str(
                "the device reports no largest buffer: the page pool and the snapshot store, one \
                 array each, are not checked against one",
            ),
        }
    }
}

fn notes(model: &ModelFacts, storage: Storage, op: &Operator) -> Vec<Note> {
    let mut out = Vec::new();
    match model.dtype {
        Some(stated)
            if [storage.kv, storage.state]
                .iter()
                .flatten()
                .any(|t| *t != stated) =>
        {
            out.push(Note::StorageDiffers {
                model: stated,
                stored: storage,
            })
        }
        Some(_) => {}
        None => out.push(Note::ModelDtypeUnstated { stored: storage }),
    }
    let mut layers = 0u32;
    let mut dead = 0u64;
    // No store of pages, no page kept past a window.
    let kv_bytes = storage.kv.map_or(0, Dtype::bytes);
    for l in &model.layers {
        if l.kind == LayerKind::SlidingAttention {
            // Nothing is past the window of a context that fits in it.
            let past = u64::from(op.context_tokens.saturating_sub(l.window));
            let bytes = past * l.kv_elems_per_token() * kv_bytes;
            if bytes > 0 {
                layers += 1;
                dead += bytes;
            }
        }
    }
    if dead > 0 {
        let total = op.context_tokens as u64 * model.kv_elems_per_token() * kv_bytes;
        out.push(Note::SlidingKvRetained {
            layers,
            dead_bytes_per_sequence: dead,
            dead_per_mille: (dead as u128 * 1000 / total as u128) as u32,
        });
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValueKind {
    Count(u64),
    Bytes(u64),
    Switch(bool),
    Name(&'static str),
    Text(String),
}

/// One resolved value with the rule that produced it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Value {
    pub name: &'static str,
    pub value: ValueKind,
    pub rule: RuleId,
    pub evidence: Evidence,
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}=", self.name)?;
        match &self.value {
            ValueKind::Count(n) | ValueKind::Bytes(n) => write!(f, "{n}")?,
            ValueKind::Switch(b) => f.write_str(if *b { "on" } else { "off" })?,
            ValueKind::Name(s) => f.write_str(s)?,
            ValueKind::Text(s) => write!(f, "\"{s}\"")?,
        }
        write!(f, " [{} {}]", self.rule, self.evidence.name())
    }
}

/// What AtomaIntelligence resolved for one machine, one model and one
/// operator statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Activation {
    pub class: SubstrateClass,
    pub style: Style,
    pub kernels: KernelPlan,
    pub threads: ThreadPlan,
    pub memory: MemoryPlan,
    pub notes: Vec<Note>,
}

impl Activation {
    /// Every resolved value, in a fixed order, each with its rule.
    pub fn values(&self) -> Vec<Value> {
        let mut out = choice_values(self.class, self.style, &self.kernels, &self.threads);
        out.extend(self.memory_core_values());
        out.extend(self.memory_pool_values());
        out.extend(self.memory_step_values());
        out.extend(self.memory_checkpoint_values());
        out
    }

    pub fn memory_core_values(&self) -> Vec<Value> {
        let m = &self.memory;
        use Evidence::{Derived, Inherited};
        use ValueKind::{Bytes, Count};
        vec![
            v(
                "page_tokens",
                Count(m.page_tokens as u64),
                RuleId::P1,
                Inherited,
            ),
            v("page_bytes", Bytes(m.page_bytes), RuleId::M1, Derived),
            v(
                "snapshot_bytes",
                Bytes(m.snapshot_bytes),
                RuleId::M2,
                Derived,
            ),
            v("usable_bytes", Bytes(m.usable_bytes), RuleId::M3, Derived),
            v(
                "per_sequence_bytes",
                Bytes(m.per_sequence_bytes),
                RuleId::M4,
                Derived,
            ),
            v(
                "max_running",
                Count(m.max_running as u64),
                RuleId::M4,
                m.max_running_evidence,
            ),
            v(
                "max_seqs_per_step",
                Count(m.max_seqs_per_step as u64),
                RuleId::Q1,
                Derived,
            ),
        ]
    }

    pub fn memory_pool_values(&self) -> Vec<Value> {
        let m = &self.memory;
        use Evidence::{Derived, Designed};
        use ValueKind::Count;
        vec![
            v(
                "page_count",
                Count(m.page_count as u64),
                RuleId::P2,
                Derived,
            ),
            v(
                "snapshot_count",
                Count(m.snapshot_count as u64),
                RuleId::P3,
                Derived,
            ),
            v(
                "host_page_count",
                Count(m.host_page_count as u64),
                RuleId::P5,
                Designed,
            ),
            v(
                "max_in_flight",
                Count(m.max_in_flight as u64),
                RuleId::P4,
                Designed,
            ),
        ]
    }

    pub fn memory_step_values(&self) -> Vec<Value> {
        let m = &self.memory;
        use Evidence::{Derived, Inherited};
        use ValueKind::{Bytes, Count, Switch};
        vec![
            v(
                "token_budget",
                Count(m.token_budget as u64),
                RuleId::Q2,
                Inherited,
            ),
            v(
                "prefill_chunk",
                Count(m.prefill_chunk as u64),
                RuleId::Q2,
                Inherited,
            ),
            v(
                "prefix_cache",
                Switch(m.prefix_cache),
                RuleId::Q3,
                Inherited,
            ),
            v("logits_bytes", Bytes(m.logits_bytes), RuleId::V1, Derived),
        ]
    }

    pub fn memory_checkpoint_values(&self) -> Vec<Value> {
        let m = &self.memory;
        use Evidence::Derived;
        use ValueKind::{Bytes, Count};
        vec![
            v(
                "checkpoint_stride",
                Count(m.checkpoint_stride as u64),
                RuleId::P3,
                Derived,
            ),
            v(
                "snapshot_bytes_per_stride",
                Bytes(m.snapshot_bytes_per_stride),
                RuleId::P3,
                Derived,
            ),
        ]
    }
}

fn v(name: &'static str, value: ValueKind, rule: RuleId, evidence: Evidence) -> Value {
    Value {
        name,
        value,
        rule,
        evidence,
    }
}

/// The first values of [`Activation::values`], the ones no memory figure
/// enters. The server's report takes its memory values from the plan it
/// serves instead.
pub fn choice_values(
    class: SubstrateClass,
    style: Style,
    kernels: &KernelPlan,
    threads: &ThreadPlan,
) -> Vec<Value> {
    use Evidence::{Derived, Designed, Probed};
    use ValueKind::{Count, Name, Text};
    let stored = |t: Option<Dtype>| Name(t.map_or("none", Dtype::name));
    vec![
        v(
            "substrate_class",
            Text(class.to_string()),
            RuleId::S1,
            Probed,
        ),
        v(
            "attention_style",
            Text(style.to_string()),
            RuleId::A1,
            Derived,
        ),
        v("kernel_set", Name(kernels.set.name()), RuleId::K1, Derived),
        v(
            "kernel_class",
            Name(kernels.class.name()),
            RuleId::K2,
            Derived,
        ),
        v(
            "kv_storage",
            stored(kernels.storage.kv),
            RuleId::K3,
            Derived,
        ),
        v(
            "state_storage",
            stored(kernels.storage.state),
            RuleId::K3,
            Derived,
        ),
        v(
            "edge_threads",
            Count(threads.edge_threads as u64),
            RuleId::T1,
            Designed,
        ),
    ]
}

/// Resolve one verify plan: the oracle's kernels and the pools they are
/// checked in. A serving plan is the server's own, from [`select_kernels`]
/// and [`size_memory`], and a serving statement is refused here.
pub fn resolve(
    substrate: &Substrate,
    model: &ModelFacts,
    op: &Operator,
) -> Result<Activation, OmError> {
    if op.purpose != Purpose::Verify {
        return Err(refuse(
            "intel.resolve: resolves verify plans only; a serving plan is the server's".into(),
        ));
    }
    model.validate()?;
    let kernels = oracle(substrate, model)?;
    let memory = size_memory(model, kernels.storage, op)?;
    Ok(Activation {
        class: SubstrateClass::of(substrate),
        style: Style::of(model),
        threads: thread_plan(substrate),
        notes: notes(model, kernels.storage, op),
        kernels,
        memory,
    })
}

#[cfg(test)]
mod tests {
    use super::{MAX_BLOCK_TABLE_LEN, MAX_SEQS_PER_PLAN};

    /// The engine's header is the one source of the two plan limits. The
    /// copies above are checked against its text, so a change there fails
    /// here (review finding 1 of `evidence/review/engine-core-R15.txt`).
    #[test]
    fn the_plan_limits_are_the_ones_the_engine_header_states() {
        let header = include_str!("../../../native/rt/rt_internal.h");
        let stated = |name: &str| -> String {
            let line = header
                .lines()
                .find(|l| l.contains(&format!("{name} =")))
                .unwrap_or_else(|| panic!("rt_internal.h no longer defines {name}"));
            let value = line.split('=').nth(1).unwrap();
            value.trim().trim_end_matches(';').to_string()
        };
        assert_eq!(stated("kMaxSeqsPerPlan"), MAX_SEQS_PER_PLAN.to_string());
        assert_eq!(stated("kMaxBlockTableLen"), "1u << 22");
        assert_eq!(MAX_BLOCK_TABLE_LEN, 1u64 << 22);
    }
}
