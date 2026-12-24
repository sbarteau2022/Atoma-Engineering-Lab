//! The vocabulary of the kernel network (ONE_MIND.md §3.4.5, rules K-R1,
//! K-R2, K-R3; packet P2-34).
//!
//! A kernel network is the set of kernel variants registered for a machine
//! plus the rule that picks one per operation per step. This module holds
//! what both sides of that rule speak: the closed set of operations a model
//! can need, the band a step falls in, and the facts a registry entry states
//! about itself. The entries and the rule are in `om-intel`
//! (`om_intel::kernels`), which may read the machine; nothing here does.
//!
//! Provenance: ours, written against §3.4.5. No source file had a registry
//! or a band: the source chose kernels from transient shapes and environment
//! variables (`evidence/intake/paged-attention/AUDIT.txt` F2, F3).
//!
//! # The band (K-R3)
//!
//! A kernel is chosen for a band, never for a shape. [`Band::of`] is a pure
//! function of three integers a step plan states (phase, rows of the pass,
//! context tokens) and of nothing else: not the registry, not the machine,
//! not the clock. Its id ([`Band::id`]) therefore means the same thing in
//! every receipt of every build, because the id carries the version of the
//! layout it was cut by ([`BAND_VERSION`]) and [`Band::from_id`] refuses a
//! version it does not read.
//!
//! ```text
//! band id (u16) = version:2 bits (1..=3; 0 is no version)
//!                 phase:2 bits   (1 prefill, 2 decode, 3 verify)
//!                 rows:6 bits    (RowBand code)
//!                 context:6 bits (ContextOctave)
//! rows code     = the row count itself for 1..=32 (K-R2 speaks of rows up
//!                 to 32, and a tile fills at an exact count, so these are
//!                 not merged);
//!                 32 + k for 2^(4+k) < rows <= 2^(5+k), k = 1..=27
//! context       = 0 for 0 or 1 tokens; else ceil(log2(tokens)), 1..=32
//! ```
//!
//! The cuts are DESIGNED: exact rows where the row-invariance rule lives,
//! octaves everywhere else, so that no threshold in this file was tuned to a
//! machine. A registry entry states the rows and context it serves as
//! inclusive spans, and serves a band only when its spans hold the band's
//! whole range ([`RowSpan::holds`], [`ContextSpan::holds`]); so two requests
//! in one band can never be given two variants.

use crate::ids::{BandId, OperationId, Phase, VariantId};
use crate::model::{Dtype, LayerKind, WeightFormat};
use crate::substrate::AcceleratorKind;
use om_ir::OmError;
use std::fmt;
use std::num::NonZeroU32;

/// The version of the band layout above, written into the two high bits of
/// every id. A change to a cut is a new version and a new set of ids, never
/// a reuse; two bits hold versions 1 to 3.
pub const BAND_VERSION: u16 = 1;

/// The largest row count for which a decode pass must come from one
/// row-invariant family (K-R2; the source's R3 decision). A verify pass
/// must at every width ([`Band::needs_row_invariance`]).
pub const ROW_INVARIANT_MAX_ROWS: u32 = 32;

fn refuse(site: &str, what: &str, detail: impl fmt::Display) -> OmError {
    OmError::Refused(format!("{site}: {what} ({detail})"))
}

// ------------------------------------------------------------- operations

/// What a model can ask a kernel to do, at the grain the registry speaks
/// (K-R7: mixers, feed-forward, embedding, norms, output head).
///
/// The set is closed over what [`crate::model::ModelFacts`] can express. A
/// layer kind the facts cannot state (looped depth, a hyperbolic layer,
/// latent attention, attention sinks) has no operation here: it enters with
/// the field that states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Operation {
    /// Token ids to rows of the embedding table.
    Embed,
    /// A normalisation of the residual stream.
    Norm,
    /// A weight matrix applied to rows (one row: GEMV; many: GEMM), dense or
    /// quantized as the checkpoint stores it. Projections of every mixer and
    /// the dense feed-forward part.
    Linear,
    /// The position scheme applied to query and key head vectors.
    Position,
    /// Causal softmax attention over K/V pages, all earlier positions.
    /// Multi-head, grouped-query and multi-query are one operation: they
    /// differ in head counts, which the kernel is handed.
    AttentionPaged,
    /// As `AttentionPaged`, over a window of the most recent positions.
    AttentionSliding,
    /// The gated-delta recurrent state update.
    GatedDeltaUpdate,
    /// The Mamba2 selective state update.
    Mamba2Update,
    /// The router of a sparse mixture of experts: scores and the chosen set.
    MoeRoute,
    /// The chosen experts' weights gathered and applied.
    MoeExperts,
    /// The output head: the residual stream to vocabulary logits.
    Head,
    /// The elementwise activation of a feed-forward part (SwiGLU of a dense
    /// or expert feed-forward: `silu(gate) * up`).
    Activation,
    /// The choice of the next token from a row's logits.
    Sample,
}

impl Operation {
    pub const ALL: &'static [Operation] = &[
        Operation::Embed,
        Operation::Norm,
        Operation::Linear,
        Operation::Position,
        Operation::AttentionPaged,
        Operation::AttentionSliding,
        Operation::GatedDeltaUpdate,
        Operation::Mamba2Update,
        Operation::MoeRoute,
        Operation::MoeExperts,
        Operation::Head,
        Operation::Activation,
        Operation::Sample,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Operation::Embed => "embed",
            Operation::Norm => "norm",
            Operation::Linear => "linear",
            Operation::Position => "position",
            Operation::AttentionPaged => "attention_paged",
            Operation::AttentionSliding => "attention_sliding",
            Operation::GatedDeltaUpdate => "gated_delta_update",
            Operation::Mamba2Update => "mamba2_update",
            Operation::MoeRoute => "moe_route",
            Operation::MoeExperts => "moe_experts",
            Operation::Head => "head",
            Operation::Activation => "activation",
            Operation::Sample => "sample",
        }
    }

    /// The id a step receipt's launch carries. Never 0, never reused.
    pub const fn id(self) -> OperationId {
        OperationId(match self {
            Operation::Embed => 1,
            Operation::Norm => 2,
            Operation::Linear => 3,
            Operation::Position => 4,
            Operation::AttentionPaged => 5,
            Operation::AttentionSliding => 6,
            Operation::GatedDeltaUpdate => 7,
            Operation::Mamba2Update => 8,
            Operation::MoeRoute => 9,
            Operation::MoeExperts => 10,
            Operation::Head => 11,
            Operation::Activation => 12,
            Operation::Sample => 13,
        })
    }

    pub fn from_id(id: OperationId) -> Option<Operation> {
        Operation::ALL.iter().copied().find(|o| o.id() == id)
    }

    /// Whether the operation reads the checkpoint's weight matrices, so that
    /// the weight format decides which variant can do it.
    pub const fn reads_weights(self) -> bool {
        matches!(
            self,
            Operation::Embed
                | Operation::Norm
                | Operation::Linear
                | Operation::MoeRoute
                | Operation::MoeExperts
                | Operation::Head
        )
    }
}

impl fmt::Display for Operation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Every kernel variant in this source tree. One variant per kernel that an
/// executor in `native/` runs and that holds a parity receipt; the registry
/// row that describes it is in `om_intel::kernels`. A kernel that exists
/// only in a source repository or under `sandbox/` has no variant.
///
/// The `Mlx*` and `Rt*` variants are what the served MLX executor
/// (`native/rt/rt_mlx_model_executor.cpp`, compiled only with the `mlx`
/// feature) runs. `Mlx*` names a kernel of the MLX library the executor
/// calls; `Rt*` names a kernel of this repository it calls
/// (`native/rt/rt_qmv_rows.h`, `native/rt/rt_paged_sdpa.cpp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KernelVariant {
    /// `native/rt/rt_attention_reference.cpp`: paged causal attention and
    /// the K/V write, scalar, float32, on the CPU.
    ReferenceAttention,
    /// `native/rt/rt_position.cpp`: rotary and toroidal-phase position
    /// transforms, angles in double, on the CPU.
    ReferencePosition,
    /// The executor's `embed`: `mx::take` of the quantized rows, scales and
    /// biases of the token ids, then `mx::dequantize` to bfloat16.
    MlxEmbed,
    /// The executor's `rms`: `mx::fast::rms_norm` with the stored weight.
    MlxRmsNorm,
    /// The executor's `linear` on one row: `mx::quantized_matmul`, affine,
    /// which MLX gives to its vector kernel (`qmv_fast` on the M1; ONE_MIND
    /// §3.4.5.1 K-LIN-2). Dequantization form: factored (MLX `qdot`,
    /// K-LIN-6).
    MlxQmv,
    /// The executor's `linear` on enough rows that MLX gives every matrix to
    /// its matrix kernels, `qmm` or `qmm_splitk` (K-LIN-4).
    /// Dequantization form: per weight (K-LIN-6, K-E2 read). It rounds
    /// differently from [`KernelVariant::MlxQmv`] (`native/rt/rt_qmv_rows.h`).
    MlxQmm,
    /// The executor's `linear_rows`: `rt_qmv_rows` (`native/rt/rt_qmv_rows.h`,
    /// packet S-7c), every row summed as MLX's vector kernel sums it alone,
    /// the matrix read once for all rows.
    RtQmvRows,
    /// `mx::fast::rope`, not traditional: the half-split rotary layout.
    MlxRope,
    /// The gather read: the context pages gathered into one array, then
    /// `mx::fast::scaled_dot_product_attention`.
    MlxSdpa,
    /// The paged read: `rt::paged_sdpa` (`native/rt/rt_paged_sdpa.cpp`),
    /// MLX's vector attention kernel reading the page pool through the
    /// block table.
    RtPagedSdpa,
    /// The executor's `gated_delta`: `mx::conv1d` and SiLU on the window,
    /// `mx::fast::rms_norm` of q and k, then `mx::fast::gated_delta_update`.
    MlxGatedDelta,
    /// The executor's compiled `swiglu`: `silu(gate) * up`.
    MlxSwiglu,
    /// Greedy choice on the device: `mx::argmax` over a row's logits.
    MlxArgmax,
    /// The executor's `linear` on a prefill piece of a few rows:
    /// `mx::quantized_matmul`, affine, which MLX gives to a kernel per
    /// matrix by its dispatch rule (MLX 0.32.5 `quantized.cpp`, read in
    /// `evidence/intake/qmv-rows/AUDIT.txt` §3): one or two rows go to the
    /// vector kernel (`qmv_fast`, factored); three or more go to `qmv_mma`
    /// (per weight) for a matrix that passes its gate (K a multiple of 128,
    /// N and K at least 512, N a multiple of 16, N x K at least 2^21) and
    /// stay on `qmv_fast` for one that does not, until the rows reach the
    /// matrix's vector limit, where `qmm` takes it. The variant is that
    /// rule, not one kernel: its form is [`DequantForm::ByMatrix`].
    MlxQmatmulDispatch,
}

impl KernelVariant {
    pub const ALL: &'static [KernelVariant] = &[
        KernelVariant::ReferenceAttention,
        KernelVariant::ReferencePosition,
        KernelVariant::MlxEmbed,
        KernelVariant::MlxRmsNorm,
        KernelVariant::MlxQmv,
        KernelVariant::MlxQmm,
        KernelVariant::RtQmvRows,
        KernelVariant::MlxRope,
        KernelVariant::MlxSdpa,
        KernelVariant::RtPagedSdpa,
        KernelVariant::MlxGatedDelta,
        KernelVariant::MlxSwiglu,
        KernelVariant::MlxArgmax,
        KernelVariant::MlxQmatmulDispatch,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            KernelVariant::ReferenceAttention => "reference-attention",
            KernelVariant::ReferencePosition => "reference-position",
            KernelVariant::MlxEmbed => "mlx-embed",
            KernelVariant::MlxRmsNorm => "mlx-rms-norm",
            KernelVariant::MlxQmv => "mlx-qmv",
            KernelVariant::MlxQmm => "mlx-qmm",
            KernelVariant::RtQmvRows => "rt-qmv-rows",
            KernelVariant::MlxRope => "mlx-rope",
            KernelVariant::MlxSdpa => "mlx-sdpa",
            KernelVariant::RtPagedSdpa => "rt-paged-sdpa",
            KernelVariant::MlxGatedDelta => "mlx-gated-delta",
            KernelVariant::MlxSwiglu => "mlx-swiglu",
            KernelVariant::MlxArgmax => "mlx-argmax",
            KernelVariant::MlxQmatmulDispatch => "mlx-qmatmul-dispatch",
        }
    }

    /// The id a step receipt carries. Never 0, never reused.
    pub const fn id(self) -> VariantId {
        VariantId(match self {
            KernelVariant::ReferenceAttention => 1,
            KernelVariant::ReferencePosition => 2,
            KernelVariant::MlxEmbed => 3,
            KernelVariant::MlxRmsNorm => 4,
            KernelVariant::MlxQmv => 5,
            KernelVariant::MlxQmm => 6,
            KernelVariant::RtQmvRows => 7,
            KernelVariant::MlxRope => 8,
            KernelVariant::MlxSdpa => 9,
            KernelVariant::RtPagedSdpa => 10,
            KernelVariant::MlxGatedDelta => 11,
            KernelVariant::MlxSwiglu => 12,
            KernelVariant::MlxArgmax => 13,
            KernelVariant::MlxQmatmulDispatch => 14,
        })
    }

    pub fn from_id(id: VariantId) -> Option<KernelVariant> {
        KernelVariant::ALL.iter().copied().find(|v| v.id() == id)
    }
}

impl fmt::Display for KernelVariant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

// ------------------------------------------------------------------ bands

const fn phase_tag(phase: Phase) -> u16 {
    match phase {
        Phase::PrefillChunk => 1,
        Phase::Decode => 2,
        Phase::Verify => 3,
    }
}

const fn phase_name(phase: Phase) -> &'static str {
    match phase {
        Phase::PrefillChunk => "prefill",
        Phase::Decode => "decode",
        Phase::Verify => "verify",
    }
}

/// `ceil(log2(v))` for `v >= 2`.
const fn ceil_log2(v: u32) -> u8 {
    (32 - (v - 1).leading_zeros()) as u8
}

/// The rows of one pass over the weights, banded: exact up to
/// [`ROW_INVARIANT_MAX_ROWS`], octaves above.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RowBand(u8);

impl RowBand {
    /// Refuses zero rows: a pass with no row is not a pass.
    pub fn of(rows: u32) -> Result<RowBand, OmError> {
        match NonZeroU32::new(rows) {
            None => Err(refuse("kernel.band", "a pass has no rows", "rows=0")),
            Some(rows) => Ok(RowBand::of_rows(rows)),
        }
    }

    /// The band of a row count that is typed as not zero.
    pub const fn of_rows(rows: NonZeroU32) -> RowBand {
        let rows = rows.get();
        if rows <= ROW_INVARIANT_MAX_ROWS {
            RowBand(rows as u8)
        } else {
            RowBand(32 + ceil_log2(rows) - 5)
        }
    }

    /// The band's code, 1..=59.
    pub const fn code(self) -> u8 {
        self.0
    }

    /// The fewest and the most rows of the band, inclusive.
    pub const fn range(self) -> (u32, u32) {
        if self.0 <= 32 {
            (self.0 as u32, self.0 as u32)
        } else {
            let k = (self.0 - 32) as u32;
            let hi = if k == 27 { u32::MAX } else { 1u32 << (5 + k) };
            ((1u32 << (4 + k)) + 1, hi)
        }
    }

    fn from_code(code: u8) -> Option<RowBand> {
        (1..=59).contains(&code).then_some(RowBand(code))
    }
}

/// The context of a sequence after the step, banded by octave.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContextOctave(u8);

impl ContextOctave {
    pub const fn of(context_tokens: u32) -> ContextOctave {
        if context_tokens <= 1 {
            ContextOctave(0)
        } else {
            ContextOctave(ceil_log2(context_tokens))
        }
    }

    /// The octave, 0..=32.
    pub const fn code(self) -> u8 {
        self.0
    }

    /// The fewest and the most tokens of the octave, inclusive.
    pub const fn range(self) -> (u32, u32) {
        match self.0 {
            0 => (0, 1),
            32 => ((1u32 << 31) + 1, u32::MAX),
            k => ((1u32 << (k - 1)) + 1, 1u32 << k),
        }
    }

    fn from_code(code: u8) -> Option<ContextOctave> {
        (code <= 32).then_some(ContextOctave(code))
    }
}

/// Where a step falls (K-R3). Built only by [`Band::of`] and [`Band::from_id`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Band {
    phase: Phase,
    rows: RowBand,
    context: ContextOctave,
}

impl Band {
    /// The band of a pass.
    ///
    /// `rows` is every row the pass carries over the weights: the query rows
    /// of all sequences in the plan, drafted rows included. `context_tokens`
    /// is the longest context any sequence of the pass has once the step is
    /// done (its context plus its query rows), which is what attention reads.
    pub fn of(phase: Phase, rows: u32, context_tokens: u32) -> Result<Band, OmError> {
        Ok(Band {
            phase,
            rows: RowBand::of(rows)?,
            context: ContextOctave::of(context_tokens),
        })
    }

    /// As [`Band::of`], for a row count typed as not zero: nothing to refuse.
    pub const fn of_rows(phase: Phase, rows: NonZeroU32, context_tokens: u32) -> Band {
        Band {
            phase,
            rows: RowBand::of_rows(rows),
            context: ContextOctave::of(context_tokens),
        }
    }

    pub const fn phase(self) -> Phase {
        self.phase
    }
    pub const fn rows(self) -> RowBand {
        self.rows
    }
    pub const fn context(self) -> ContextOctave {
        self.context
    }

    /// The id written into a step receipt: the layout's version, then the
    /// band. Never 0.
    pub const fn id(self) -> BandId {
        BandId(
            (BAND_VERSION << 14)
                | (phase_tag(self.phase) << 12)
                | ((self.rows.0 as u16) << 6)
                | self.context.0 as u16,
        )
    }

    /// The band an id names, or a refusal naming the part that is not one.
    /// An id cut by another version of the layout is refused, never decoded
    /// as if it were this one's.
    pub fn from_id(id: BandId) -> Result<Band, OmError> {
        let bad = |what: &str| refuse("kernel.band", what, format!("id={:#06x}", id.0));
        match id.0 >> 14 {
            BAND_VERSION => {}
            0 => return Err(bad("the id carries no band version")),
            version => {
                return Err(refuse(
                    "kernel.band",
                    "the id was cut by a band version this build does not read",
                    format!("id={:#06x}, version={version}, reads={BAND_VERSION}", id.0),
                ))
            }
        }
        let phase = match (id.0 >> 12) & 0x3 {
            1 => Phase::PrefillChunk,
            2 => Phase::Decode,
            3 => Phase::Verify,
            _ => return Err(bad("the id names no phase")),
        };
        let rows = RowBand::from_code(((id.0 >> 6) & 0x3f) as u8)
            .ok_or_else(|| bad("the id names no row band"))?;
        let context = ContextOctave::from_code((id.0 & 0x3f) as u8)
            .ok_or_else(|| bad("the id names no context octave"))?;
        Ok(Band {
            phase,
            rows,
            context,
        })
    }

    /// Whether a variant must be shown row-invariant to serve this band.
    ///
    /// A decode pass of at most [`ROW_INVARIANT_MAX_ROWS`] rows (K-R2). A
    /// verify pass of any width: a verify pass exists only to stand for
    /// one-row decode steps (§3.6), which it does exactly only when each of
    /// its rows equals that row computed alone. No prefill band.
    pub const fn needs_row_invariance(self) -> bool {
        match self.phase {
            Phase::PrefillChunk => false,
            Phase::Decode => self.rows.range().1 <= ROW_INVARIANT_MAX_ROWS,
            Phase::Verify => true,
        }
    }
}

impl fmt::Display for Band {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (r0, r1) = self.rows.range();
        let (c0, c1) = self.context.range();
        write!(f, "{} rows=", phase_name(self.phase))?;
        if r0 == r1 {
            write!(f, "{r0}")?;
        } else {
            write!(f, "{r0}..={r1}")?;
        }
        write!(f, " context={c0}..={c1} id={:#06x}", self.id().0)
    }
}

// ------------------------------------------------- what an entry states

/// The rows of a pass an entry serves, inclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RowSpan {
    pub min: u32,
    pub max: u32,
}

impl RowSpan {
    pub const ANY: RowSpan = RowSpan {
        min: 1,
        max: u32::MAX,
    };

    /// Whether every row count of `band` is inside the span.
    pub const fn holds(self, band: RowBand) -> bool {
        let (lo, hi) = band.range();
        self.min <= lo && hi <= self.max
    }
}

/// The context an entry serves, in tokens, inclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContextSpan {
    pub min: u32,
    pub max: u32,
}

impl ContextSpan {
    pub const ANY: ContextSpan = ContextSpan {
        min: 0,
        max: u32::MAX,
    };

    /// Whether every context length of `octave` is inside the span.
    pub const fn holds(self, octave: ContextOctave) -> bool {
        let (lo, hi) = octave.range();
        self.min <= lo && hi <= self.max
    }
}

/// A set of layer kinds (K-R1 "layer kinds"): the layers an entry serves an
/// operation in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KindSet(u8);

impl KindSet {
    pub const NONE: KindSet = KindSet(0);

    const fn bit(kind: LayerKind) -> u8 {
        match kind {
            LayerKind::FullAttention => 1,
            LayerKind::SlidingAttention => 2,
            LayerKind::GatedDelta => 4,
            LayerKind::Mamba2 => 8,
            LayerKind::MlpOnly => 16,
        }
    }

    /// Every kind.
    pub const ALL: KindSet = KindSet(1 | 2 | 4 | 8 | 16);

    /// The set of these kinds.
    pub const fn of(kinds: &[LayerKind]) -> KindSet {
        let mut bits = 0u8;
        let mut i = 0;
        while i < kinds.len() {
            bits |= KindSet::bit(kinds[i]);
            i += 1;
        }
        KindSet(bits)
    }

    pub const fn with(self, kind: LayerKind) -> KindSet {
        KindSet(self.0 | KindSet::bit(kind))
    }

    pub const fn contains(self, kind: LayerKind) -> bool {
        self.0 & KindSet::bit(kind) != 0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Whether every kind of `other` is in this set.
    pub const fn holds(self, other: KindSet) -> bool {
        other.0 & !self.0 == 0
    }

    /// The kinds of `other` this set lacks.
    pub const fn missing(self, other: KindSet) -> KindSet {
        KindSet(other.0 & !self.0)
    }

    /// The kinds in `LayerKind::ALL` order.
    pub fn kinds(self) -> Vec<LayerKind> {
        LayerKind::ALL
            .iter()
            .copied()
            .filter(|k| self.contains(*k))
            .collect()
    }
}

impl fmt::Display for KindSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            return f.write_str("none");
        }
        for (i, k) in self.kinds().iter().enumerate() {
            if i > 0 {
                f.write_str("|")?;
            }
            f.write_str(k.name())?;
        }
        Ok(())
    }
}

/// What an entry needs of its device beyond the device being there (K-R1
/// "device capability").
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Capability {
    /// Nothing beyond the device.
    None,
    /// The device shares memory with the CPU: the host writes K/V rows into
    /// the page pool the kernel reads (`rt_mlx_model_executor.cpp`).
    UnifiedMemory,
}

impl Capability {
    pub const fn name(self) -> &'static str {
        match self {
            Capability::None => "none",
            Capability::UnifiedMemory => "unified_memory",
        }
    }
}

/// Where an entry applies `w = scale * q + bias` of an affine-quantized
/// weight (ONE_MIND §3.4.5.1 K-LIN-6). Forms change the bits a kernel
/// computes, so the form is part of a variant's identity: one variant has
/// one form, and a variant is stated bit-equal to another only when both
/// have the same form (`om_intel::kernels::check`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DequantForm {
    /// Integer codes times x summed per group; scale and bias applied once
    /// per group: `scale * (x . q) + bias * sum(x)` (MLX `qdot`,
    /// `rt_qmv_rows`).
    Factored,
    /// Each weight dequantized before its multiply (MLX `qmv_mma`, the `qmm`
    /// tile loader, `affine_dequantize`).
    PerWeight,
    /// The weights expanded to bfloat16 once, before any kernel reads them.
    ExpandedOnce,
    /// The form depends on the matrix: a dispatch rule that gives each
    /// matrix of the pass to a kernel of its own form by the matrix's shape
    /// and the pass's rows ([`KernelVariant::MlxQmatmulDispatch`]). The rule
    /// is the identity; two variants of this form are bit-equal only if
    /// their rules are.
    ByMatrix,
}

impl DequantForm {
    pub const fn name(self) -> &'static str {
        match self {
            DequantForm::Factored => "factored",
            DequantForm::PerWeight => "per_weight",
            DequantForm::ExpandedOnce => "expanded_once",
            DequantForm::ByMatrix => "by_matrix",
        }
    }
}

impl fmt::Display for DequantForm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// One affine-quantized format an entry reads exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AffineAccept {
    pub bits: u8,
    pub group_size: u32,
    pub scale: Dtype,
    pub bias: Dtype,
}

/// Which stored weights an entry can read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WeightAccept {
    /// The kernel reads no weight matrix (attention, a position transform).
    ReadsNone,
    /// Unquantized weights in one of these element types.
    Dense(&'static [Dtype]),
    /// Affine-quantized weights of exactly these bits and this group size,
    /// with scales and biases of exactly these element types, and no
    /// per-module overrides.
    Affine {
        bits: u8,
        group_size: u32,
        scale: Dtype,
        bias: Dtype,
    },
    /// Affine-quantized weights of exactly one of these formats, with no
    /// per-module overrides.
    AffineOneOf(&'static [AffineAccept]),
    /// Unquantized weights in one of these element types, which the
    /// executor itself checks when it loads them: a format the facts do not
    /// state is accepted, because the load refuses any tensor outside
    /// `types`, by the check `check` names. Used for the vectors of a
    /// normalisation, whose format discovery does not state
    /// (`H-DISCOVER-01`, `kernels::stored_as`).
    DenseCheckedAtLoad {
        types: &'static [Dtype],
        check: &'static str,
    },
}

impl WeightAccept {
    /// Whether the entry reads affine-quantized weights, so that it must
    /// state a dequantization form ([`DequantForm`]).
    pub const fn reads_quantized(&self) -> bool {
        matches!(
            self,
            WeightAccept::Affine { .. } | WeightAccept::AffineOneOf(_)
        )
    }

    /// The executor check that stands for a format the facts do not state,
    /// when the entry has one.
    pub const fn checked_at_load(&self) -> Option<&'static str> {
        match self {
            WeightAccept::DenseCheckedAtLoad { check, .. } => Some(check),
            _ => None,
        }
    }

    /// Whether the entry can read weights stored as `format`. An entry that
    /// reads none accepts every format: the format is not its input.
    pub fn accepts(&self, format: &WeightFormat) -> bool {
        match (self, format) {
            (WeightAccept::ReadsNone, _) => true,
            (WeightAccept::Dense(types), WeightFormat::Dense(t)) => types.contains(t),
            (
                WeightAccept::Affine {
                    bits,
                    group_size,
                    scale,
                    bias,
                },
                WeightFormat::Affine {
                    bits: b,
                    group_size: g,
                    scale: s,
                    bias: z,
                },
            ) => bits == b && group_size == g && scale == s && bias == z,
            (
                WeightAccept::AffineOneOf(list),
                WeightFormat::Affine {
                    bits,
                    group_size,
                    scale,
                    bias,
                },
            ) => list.contains(&AffineAccept {
                bits: *bits,
                group_size: *group_size,
                scale: *scale,
                bias: *bias,
            }),
            (WeightAccept::DenseCheckedAtLoad { types, .. }, WeightFormat::Dense(t)) => {
                types.contains(t)
            }
            _ => false,
        }
    }
}

/// Where an entry's kernel runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Device {
    Cpu,
    /// The accelerator of this kind, which the hardware record must hold.
    Accelerator(AcceleratorKind),
}

impl Device {
    pub const fn name(self) -> &'static str {
        match self {
            Device::Cpu => "cpu",
            Device::Accelerator(kind) => kind.name(),
        }
    }
}

/// Whether row `r` of an `M`-row call equals that row computed alone, bit
/// for bit (K-R2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RowInvariance {
    /// Shown by tests in this repository, which `evidence` names.
    Proven { evidence: &'static str },
    /// Not shown. Such an entry serves no band that
    /// [`Band::needs_row_invariance`] names.
    NotShown,
}

impl RowInvariance {
    pub const fn is_proven(&self) -> bool {
        matches!(self, RowInvariance::Proven { .. })
    }
}

/// The family an entry's arithmetic belongs to (K-R2: "one row-invariant
/// family").
///
/// Row invariance says a variant's row inside a pass equals that variant on
/// the row alone. It says nothing about two variants agreeing with each
/// other. A family is the set of variants shown to give one variant's bits,
/// row for row, and it is named by that variant. A verify pass may stand for
/// decode steps only when the variants of both are of one family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Family {
    /// The entry's own variant names the family: its bits are the family's
    /// by definition.
    Own,
    /// Each row is bit-equal to the row `variant` computes, shown by the
    /// test `evidence` names.
    EqualTo {
        variant: KernelVariant,
        evidence: &'static str,
    },
}

impl Family {
    /// The variant that names the family of an entry whose variant is `own`.
    pub const fn name_for(self, own: KernelVariant) -> KernelVariant {
        match self {
            Family::Own => own,
            Family::EqualTo { variant, .. } => variant,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PHASES: [Phase; 3] = [Phase::PrefillChunk, Phase::Decode, Phase::Verify];

    /// Row counts at and beside every cut of the layout.
    fn row_probes() -> Vec<u32> {
        let mut v: Vec<u32> = (1..=40).collect();
        for k in 5..32u32 {
            let p = 1u32 << k;
            v.extend([p - 1, p, p + 1]);
        }
        v.extend([u32::MAX - 1, u32::MAX]);
        v
    }

    fn context_probes() -> Vec<u32> {
        let mut v: Vec<u32> = (0..=20).collect();
        for k in 4..32u32 {
            let p = 1u32 << k;
            v.extend([p - 1, p, p + 1]);
        }
        v.extend([u32::MAX - 1, u32::MAX]);
        v
    }

    #[test]
    fn every_row_count_is_inside_the_range_of_its_band_and_ranges_tile_the_integers() {
        for rows in row_probes() {
            let b = RowBand::of(rows).unwrap();
            let (lo, hi) = b.range();
            assert!(lo <= rows && rows <= hi, "rows={rows} band={b:?}");
        }
        // Codes 1..=59 in order cover 1..=u32::MAX with no gap and no overlap.
        let mut next = 1u64;
        for code in 1..=59u8 {
            let (lo, hi) = RowBand::from_code(code).unwrap().range();
            assert_eq!(u64::from(lo), next, "code={code}");
            assert!(hi >= lo);
            next = u64::from(hi) + 1;
        }
        assert_eq!(next, u64::from(u32::MAX) + 1);
        assert!(RowBand::from_code(0).is_none());
        assert!(RowBand::from_code(60).is_none());
    }

    #[test]
    fn rows_up_to_32_are_each_a_band_of_their_own_and_octaves_start_at_33() {
        for rows in 1..=32u32 {
            assert_eq!(RowBand::of(rows).unwrap().range(), (rows, rows));
        }
        assert_eq!(RowBand::of(33).unwrap().range(), (33, 64));
        assert_eq!(RowBand::of(64).unwrap(), RowBand::of(33).unwrap());
        assert_eq!(RowBand::of(65).unwrap().range(), (65, 128));
        assert_eq!(RowBand::of(512).unwrap().range(), (257, 512));
    }

    #[test]
    fn every_context_is_inside_its_octave_and_octaves_tile_the_integers() {
        for c in context_probes() {
            let (lo, hi) = ContextOctave::of(c).range();
            assert!(lo <= c && c <= hi, "context={c}");
        }
        let mut next = 0u64;
        for code in 0..=32u8 {
            let (lo, hi) = ContextOctave::from_code(code).unwrap().range();
            assert_eq!(u64::from(lo), next, "code={code}");
            next = u64::from(hi) + 1;
        }
        assert_eq!(next, u64::from(u32::MAX) + 1);
        assert!(ContextOctave::from_code(33).is_none());
        assert_eq!(ContextOctave::of(8192).range(), (4097, 8192));
        assert_eq!(ContextOctave::of(32768).range(), (16385, 32768));
    }

    #[test]
    fn zero_rows_is_refused_by_name() {
        assert_eq!(
            Band::of(Phase::Decode, 0, 10).unwrap_err().to_string(),
            "kernel.band: a pass has no rows (rows=0)"
        );
    }

    #[test]
    fn a_band_id_round_trips_is_never_zero_and_no_two_bands_share_one() {
        let mut seen = std::collections::BTreeMap::new();
        for phase in PHASES {
            for rows in row_probes() {
                for c in context_probes() {
                    let b = Band::of(phase, rows, c).unwrap();
                    let id = b.id();
                    assert_ne!(id.0, 0);
                    assert_eq!(Band::from_id(id).unwrap(), b);
                    if let Some(other) = seen.insert(id, b) {
                        assert_eq!(other, b, "two bands share id {:#06x}", id.0);
                    }
                }
            }
        }
        // 3 phases x 59 row bands x 33 octaves, all reached by the probes.
        assert_eq!(seen.len(), 3 * 59 * 33);
    }

    #[test]
    fn an_id_that_names_no_band_is_refused_with_the_part_that_is_wrong() {
        const V: u16 = BAND_VERSION << 14;
        let cases: [(u16, &str); 6] = [
            (0x0000, "the id carries no band version"),
            // A whole band of this layout with the version bits cleared, as a
            // receipt written before the version travelled in the id.
            (0x204d, "the id carries no band version"),
            (V, "the id names no phase"),
            (V | 0x1000, "the id names no row band"),
            (V | 0x1000 | (60 << 6), "the id names no row band"),
            (V | 0x1000 | (1 << 6) | 33, "the id names no context octave"),
        ];
        for (id, what) in cases {
            assert_eq!(
                Band::from_id(BandId(id)).unwrap_err().to_string(),
                format!("kernel.band: {what} (id={id:#06x})")
            );
        }
    }

    #[test]
    fn the_band_version_travels_in_the_id_and_another_version_is_refused_by_number() {
        let band = Band::of(Phase::Decode, 1, 8192).unwrap();
        assert_eq!(band.id().0 >> 14, BAND_VERSION);
        assert_eq!(band.id().0, 0x604d);
        // The same band bits under the two other versions two bits can hold.
        for version in [2u16, 3] {
            assert_ne!(version, BAND_VERSION);
            let other = (band.id().0 & 0x3fff) | (version << 14);
            assert_eq!(
                Band::from_id(BandId(other)).unwrap_err().to_string(),
                format!(
                    "kernel.band: the id was cut by a band version this build does not read \
                     (id={other:#06x}, version={version}, reads=1)"
                )
            );
        }
    }

    #[test]
    fn a_row_count_typed_as_not_zero_gives_the_band_of_the_checked_constructor() {
        for phase in PHASES {
            for rows in row_probes() {
                for c in [0, 1, 100, 8192] {
                    assert_eq!(
                        Band::of_rows(phase, NonZeroU32::new(rows).unwrap(), c),
                        Band::of(phase, rows, c).unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn row_invariance_binds_decode_up_to_32_rows_every_verify_pass_and_no_prefill() {
        for rows in row_probes() {
            let small = rows <= ROW_INVARIANT_MAX_ROWS;
            assert_eq!(
                Band::of(Phase::Decode, rows, 100)
                    .unwrap()
                    .needs_row_invariance(),
                small
            );
            // A verify pass stands for one-row decode steps at any width.
            assert!(Band::of(Phase::Verify, rows, 100)
                .unwrap()
                .needs_row_invariance());
            assert!(!Band::of(Phase::PrefillChunk, rows, 100)
                .unwrap()
                .needs_row_invariance());
        }
    }

    #[test]
    fn a_band_prints_its_phase_its_ranges_and_its_id() {
        let phases: Vec<String> = Phase::ALL
            .iter()
            .map(|p| format!("{p:?} {}", Band::of(*p, 1, 0).unwrap()))
            .collect();
        assert_eq!(
            phases,
            [
                "PrefillChunk prefill rows=1 context=0..=1 id=0x5040",
                "Decode decode rows=1 context=0..=1 id=0x6040",
                "Verify verify rows=1 context=0..=1 id=0x7040",
            ]
        );
        assert_eq!(
            Band::of(Phase::Decode, 1, 8192).unwrap().to_string(),
            "decode rows=1 context=4097..=8192 id=0x604d"
        );
        assert_eq!(
            Band::of(Phase::PrefillChunk, 512, 600).unwrap().to_string(),
            "prefill rows=257..=512 context=513..=1024 id=0x590a"
        );
    }

    #[test]
    fn a_span_holds_a_band_only_when_it_holds_the_whole_range() {
        let octave = RowBand::of(40).unwrap(); // 33..=64
        assert!(RowSpan { min: 33, max: 64 }.holds(octave));
        assert!(RowSpan::ANY.holds(octave));
        // Serving 33..=48 is not serving the band: 49..=64 are in it too.
        assert!(!RowSpan { min: 33, max: 48 }.holds(octave));
        assert!(!RowSpan { min: 34, max: 64 }.holds(octave));
        let ctx = ContextOctave::of(5000); // 4097..=8192
        assert!(ContextSpan { min: 0, max: 8192 }.holds(ctx));
        assert!(!ContextSpan { min: 0, max: 8191 }.holds(ctx));
        assert!(!ContextSpan {
            min: 4098,
            max: u32::MAX
        }
        .holds(ctx));
    }

    /// Receipts and registry digests hold these ids and names: a row may be
    /// added at the end, and none may change.
    #[test]
    fn every_operation_and_variant_keeps_its_id_and_name() {
        let mut rows = Vec::new();
        for o in Operation::ALL {
            assert_eq!(Operation::from_id(o.id()), Some(*o));
            rows.push(format!("{} {o:?} {o} {}", o.id().0, o.reads_weights()));
        }
        for v in KernelVariant::ALL {
            assert_eq!(KernelVariant::from_id(v.id()), Some(*v));
            rows.push(format!("{} {v:?} {v}", v.id().0));
        }
        assert_eq!(
            rows,
            [
                "1 Embed embed true",
                "2 Norm norm true",
                "3 Linear linear true",
                "4 Position position false",
                "5 AttentionPaged attention_paged false",
                "6 AttentionSliding attention_sliding false",
                "7 GatedDeltaUpdate gated_delta_update false",
                "8 Mamba2Update mamba2_update false",
                "9 MoeRoute moe_route true",
                "10 MoeExperts moe_experts true",
                "11 Head head true",
                "12 Activation activation false",
                "13 Sample sample false",
                "1 ReferenceAttention reference-attention",
                "2 ReferencePosition reference-position",
                "3 MlxEmbed mlx-embed",
                "4 MlxRmsNorm mlx-rms-norm",
                "5 MlxQmv mlx-qmv",
                "6 MlxQmm mlx-qmm",
                "7 RtQmvRows rt-qmv-rows",
                "8 MlxRope mlx-rope",
                "9 MlxSdpa mlx-sdpa",
                "10 RtPagedSdpa rt-paged-sdpa",
                "11 MlxGatedDelta mlx-gated-delta",
                "12 MlxSwiglu mlx-swiglu",
                "13 MlxArgmax mlx-argmax",
                "14 MlxQmatmulDispatch mlx-qmatmul-dispatch"
            ]
        );
        for none in [0, Operation::ALL.len() as u16 + 1] {
            assert_eq!(Operation::from_id(OperationId(none)), None);
        }
        for none in [0, KernelVariant::ALL.len() as u16 + 1] {
            assert_eq!(KernelVariant::from_id(VariantId(none)), None);
        }
    }

    #[test]
    fn a_kind_set_holds_exactly_its_kinds_and_names_what_it_lacks() {
        let attn = KindSet::of(&[LayerKind::FullAttention, LayerKind::SlidingAttention]);
        for k in LayerKind::ALL {
            assert_eq!(attn.contains(*k), k.is_attention(), "{k:?}");
            assert!(KindSet::ALL.contains(*k));
            assert!(!KindSet::NONE.contains(*k));
        }
        let full = KindSet::NONE.with(LayerKind::FullAttention);
        assert!(attn.holds(full));
        assert!(!full.holds(attn));
        assert_eq!(
            full.missing(attn),
            KindSet::of(&[LayerKind::SlidingAttention])
        );
        assert!(attn.missing(full).is_empty());
        assert_eq!(attn.to_string(), "full_attention|sliding_attention");
        assert_eq!(KindSet::NONE.to_string(), "none");
        assert_eq!(KindSet::ALL.kinds(), LayerKind::ALL.to_vec());
    }

    #[test]
    fn a_list_of_affine_formats_reads_each_exactly_and_nothing_else() {
        const LIST: &[AffineAccept] = &[
            AffineAccept {
                bits: 4,
                group_size: 64,
                scale: Dtype::Bf16,
                bias: Dtype::Bf16,
            },
            AffineAccept {
                bits: 8,
                group_size: 64,
                scale: Dtype::Bf16,
                bias: Dtype::Bf16,
            },
        ];
        let accept = WeightAccept::AffineOneOf(LIST);
        let affine = |bits, group_size, scale| WeightFormat::Affine {
            bits,
            group_size,
            scale,
            bias: Dtype::Bf16,
        };
        assert!(accept.accepts(&affine(4, 64, Dtype::Bf16)));
        assert!(accept.accepts(&affine(8, 64, Dtype::Bf16)));
        assert!(!accept.accepts(&affine(6, 64, Dtype::Bf16)));
        assert!(!accept.accepts(&affine(4, 32, Dtype::Bf16)));
        assert!(!accept.accepts(&affine(4, 64, Dtype::F16)));
        assert!(!accept.accepts(&WeightFormat::Dense(Dtype::Bf16)));
        assert_eq!(accept.checked_at_load(), None);
        assert!(accept.reads_quantized());
        assert!(!WeightAccept::Dense(&[Dtype::Bf16]).reads_quantized());
        assert!(!WeightAccept::ReadsNone.reads_quantized());
        let forms = [
            DequantForm::Factored,
            DequantForm::PerWeight,
            DequantForm::ExpandedOnce,
            DequantForm::ByMatrix,
        ];
        assert_eq!(
            forms.map(|f| f.to_string()),
            ["factored", "per_weight", "expanded_once", "by_matrix"]
        );
        let devices = [Device::Cpu, Device::Accelerator(AcceleratorKind::Cuda)];
        assert_eq!(devices.map(Device::name), ["cpu", "cuda"]);
    }

    #[test]
    fn a_format_checked_at_load_names_its_check_and_reads_only_its_types() {
        let accept = WeightAccept::DenseCheckedAtLoad {
            types: &[Dtype::Bf16],
            check: "the load refuses another type",
        };
        assert_eq!(
            accept.checked_at_load(),
            Some("the load refuses another type")
        );
        assert!(accept.accepts(&WeightFormat::Dense(Dtype::Bf16)));
        assert!(!accept.accepts(&WeightFormat::Dense(Dtype::F32)));
        assert!(!accept.accepts(&WeightFormat::Affine {
            bits: 4,
            group_size: 64,
            scale: Dtype::Bf16,
            bias: Dtype::Bf16,
        }));
        assert_eq!(WeightAccept::ReadsNone.checked_at_load(), None);
        assert_eq!(Capability::UnifiedMemory.name(), "unified_memory");
    }

    #[test]
    fn a_family_is_named_by_the_entrys_own_variant_or_by_the_one_it_is_shown_equal_to() {
        let a = KernelVariant::ReferenceAttention;
        let p = KernelVariant::ReferencePosition;
        assert_eq!(Family::Own.name_for(a), a);
        assert_eq!(Family::Own.name_for(p), p);
        let equal = Family::EqualTo {
            variant: a,
            evidence: "none: an input to this test",
        };
        assert_eq!(equal.name_for(p), a);
    }

    #[test]
    fn weight_acceptance_matches_the_stored_format_exactly() {
        let q8 = WeightFormat::Affine {
            bits: 8,
            group_size: 64,
            scale: Dtype::F16,
            bias: Dtype::F16,
        };
        let q4 = WeightFormat::Affine {
            bits: 4,
            group_size: 64,
            scale: Dtype::F16,
            bias: Dtype::F16,
        };
        let overridden = WeightFormat::AffineOverridden {
            bits: 8,
            group_size: 64,
            scale: Dtype::F16,
            bias: Dtype::F16,
            overrides: [7; 32],
        };
        let dense = WeightFormat::Dense(Dtype::Bf16);
        let affine8 = WeightAccept::Affine {
            bits: 8,
            group_size: 64,
            scale: Dtype::F16,
            bias: Dtype::F16,
        };
        assert!(affine8.accepts(&q8));
        assert!(!affine8.accepts(&q4));
        // The same bits in groups of 32, or with scales or biases of another
        // element type, are other tensors: each is refused on its own.
        let stored = |group_size, scale, bias| WeightFormat::Affine {
            bits: 8,
            group_size,
            scale,
            bias,
        };
        assert!(affine8.accepts(&stored(64, Dtype::F16, Dtype::F16)));
        assert!(!affine8.accepts(&stored(32, Dtype::F16, Dtype::F16)));
        assert!(!affine8.accepts(&stored(64, Dtype::F32, Dtype::F16)));
        assert!(!affine8.accepts(&stored(64, Dtype::F16, Dtype::Bf16)));
        // Per-module overrides are another format: some matrices are not 8-bit.
        assert!(!affine8.accepts(&overridden));
        assert!(!affine8.accepts(&dense));
        assert!(WeightAccept::Dense(&[Dtype::Bf16, Dtype::F16]).accepts(&dense));
        assert!(!WeightAccept::Dense(&[Dtype::F32]).accepts(&dense));
        assert!(!WeightAccept::Dense(&[Dtype::Bf16]).accepts(&q8));
        for f in [q8, q4, overridden, dense] {
            assert!(WeightAccept::ReadsNone.accepts(&f));
        }
    }
}
