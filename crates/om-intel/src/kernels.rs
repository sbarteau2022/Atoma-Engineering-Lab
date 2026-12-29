//! The kernel network: the variants registered in this build and the rule
//! that picks one per operation per band (ONE_MIND.md §3.4.5, K-R1 to K-R3,
//! K-R6, K-R7; packet P2-34).
//!
//! Provenance: ours. The vocabulary is `om_engine_ir::kernel`.
//!
//! # What is registered
//!
//! A row of [`VARIANTS`] is a kernel that is in `native/` and holds a parity
//! receipt in ONE_MIND.md §9. Two kinds of row:
//!
//! - The scalar CPU references (oracle class): paged attention and the
//!   position transform, certified by R-001 and R-003. The CPU oracle's
//!   recurrences and logits (`rt_reference_executor.cpp`) are a
//!   hash-generated toy for scheduling and paging tests and are not rows:
//!   they are not the layer's arithmetic.
//! - The kernels the served MLX executor runs (throughput class,
//!   `rt_mlx_model_executor.cpp`, compiled only with the `mlx` feature):
//!   each row is certified by the ledger rows that passed on the served path
//!   on the M1 and ran that row's code at their pins (R-030 PR-MLX-3 at
//!   `eadef0c`, R-033 replies under load at `58f02cb` and `d1c347e`, R-034
//!   the served 64-token schedule at `2a45776`; the joint pass of several
//!   sequences, `rt_qmv_rows`, only by R-036 at `d2c3cec`, the first pin
//!   that holds it), and none has a measured cost: every cost is hole
//!   `H-CALIB-01`. Each band has at most one fit among them, so no ranking
//!   is needed for the served path (rule "one fit is chosen" below). The
//!   MLX and Metal kernels of the source under `sandbox/` are not rows.
//!
//! # The rule ([`select`])
//!
//! Pure: it reads its arguments and nothing else. For one operation in one
//! band it keeps the entries that
//!
//! 1. implement the operation,
//! 2. are of the class the purpose asks for (verifying uses an oracle,
//!    serving needs a throughput kernel; AI-K2),
//! 3. run on this machine: backend compiled in, device present with the
//!    capability the entry needs, a parity receipt for the substrate class
//!    (AI-K1),
//! 4. serve the band: its phase, its whole row range and its whole context
//!    octave, and every layer kind the operation is needed in,
//! 5. can read the weights as stored, when the operation reads weights (a
//!    format the facts do not state is read only by an entry whose executor
//!    checks it at load and names that check),
//! 6. are row-invariant by a named test, when the band is a decode pass of
//!    at most 32 rows or a verify pass of any width (K-R2;
//!    `Band::needs_row_invariance`).
//!
//! No entry left: the answer is [`NoVariant`], which names the operation,
//! the band, the hole (`H-KERNEL-01`, or `H-DISCOVER-01` when only a stated
//! weight format is missing) and why each registered entry for the
//! operation was set aside (K-R6). There is no generic kernel to fall into.
//!
//! One entry left: it is chosen.
//!
//! Several left: the one with the lowest measured cost for this substrate
//! class in this band is chosen (time per row, then bytes read per row). A
//! cost counts only where it was measured: on this substrate class, in the
//! band's phase, over spans that hold the band. An entry among the fits with
//! no such cost cannot be ranked, and the answer is [`NoVariant`] naming
//! hole `H-CALIB-01` and the unmeasured entries: a variant is kept only
//! where it is measured to win, and an unmeasured one is not assumed to.
//!
//! Equal cost: a tie on both measured time and bytes per row is not a win.
//! Neither is measured to beat the other, so [`select`] refuses with
//! [`NoVariant`] naming hole `H-CALIB-01` and the tied variants (ordered by
//! variant id so the refusal does not depend on registry order).
//!
//! # Precondition: a checked registry
//!
//! [`select`] takes a [`Registry`], which can only be made by
//! [`Registry::new`] and holds only entries [`check`] accepted. On such a
//! registry the answer does not depend on the order of the entries (tested
//! over every ordering), on the clock, or on any shape beyond the band. A
//! list that `check` refuses (two entries of one variant that overlap, two
//! cost rows that overlap) has no single answer, and it cannot reach
//! `select`.

use crate::registry::{KernelClass, Storage, SubstrateClass};
use crate::resolve::Purpose;
use crate::rule::RuleId;
use om_engine_ir::fact::Fact;
use om_engine_ir::ids::Phase;
use om_engine_ir::kernel::{
    AffineAccept, Band, Capability, ContextSpan, DequantForm, Device, Family, KernelVariant,
    KindSet, Operation, RowInvariance, RowSpan, WeightAccept,
};
use om_engine_ir::model::{
    Dtype, FfnKind, LayerKind, ModelFacts, ModelNumerics, PositionFacts, WeightFormat,
};
use om_engine_ir::substrate::{Accelerator, AcceleratorKind, Arch, Backend, Os, Substrate};
use om_ir::{HoleId, OmError};
use std::collections::BTreeMap;
use std::fmt;

/// A measured cost of one entry on one substrate class in one phase (K-R1).
/// Every row names the §9 ledger row it was read from. It ranks a band only
/// of its own class and phase whose rows and context its spans hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cost {
    pub class: SubstrateClass,
    /// The phase the measurement was taken in.
    pub phase: Phase,
    pub rows: RowSpan,
    pub context: ContextSpan,
    /// Nanoseconds per row of the pass.
    pub ns_per_row: u64,
    /// Bytes of weights, K/V and state read per row of the pass (K-R8).
    pub bytes_per_row: u64,
    pub ledger: &'static str,
}

/// One registry entry (K-R1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub variant: KernelVariant,
    /// The row-invariant family of the variant (K-R2). Read by the
    /// speculation enumerator: a verify pass stands for decode steps only
    /// within one family.
    pub family: Family,
    pub class: KernelClass,
    pub backend: Backend,
    pub device: Device,
    /// What the entry needs of its device beyond its presence.
    pub capability: Capability,
    pub operations: &'static [Operation],
    /// The layer kinds the entry serves its operations in. Empty for an
    /// entry whose operations only the model as a whole needs.
    pub layer_kinds: KindSet,
    /// The phases the variant's executor runs it in.
    pub phases: &'static [Phase],
    pub rows: RowSpan,
    pub context: ContextSpan,
    pub weights: WeightAccept,
    /// Where the entry applies scale and bias of affine-quantized weights
    /// (K-LIN-6). Stated exactly when it reads quantized weights; `check`
    /// refuses a missing one by name.
    pub form: Option<DequantForm>,
    /// Element type of the rows it computes.
    pub element: Dtype,
    /// Element types of the K/V pages and the recurrent state it keeps.
    /// `check` refuses one missing where an operation keeps that kind, and
    /// one stated where none does.
    pub stores: Storage,
    pub row_invariance: RowInvariance,
    /// Substrate classes with a parity receipt, and the §9 ledger row.
    pub certified: &'static [(SubstrateClass, &'static str)],
    /// Measured costs. Empty until a measurement is in the ledger.
    pub costs: &'static [Cost],
}

const LINUX_X86_64: SubstrateClass = SubstrateClass {
    os: Os::Linux,
    arch: Arch::X86_64,
};
const MACOS_ARM64: SubstrateClass = SubstrateClass {
    os: Os::Macos,
    arch: Arch::Arm64,
};

/// The affine formats the served MLX kernels are certified on: the two
/// checkpoints of R-030 (Qwen3.5-0.8B at 4 and 8 bits), group 64, scales and
/// biases in bfloat16 (ONE_MIND §3.4.5.1 K-LIN-2 item 9; the executor's
/// `expect_qlinear` reads bfloat16 scales and biases). A format outside this
/// list has no parity run here and no entry reads it.
pub const SERVED_AFFINE: &[AffineAccept] = &[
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

/// The parity receipts of the served MLX path on the M1: PR-MLX-3 on both
/// checkpoints and both reads (R-030, at `eadef0c`), and its gates on the
/// served 64-token schedule (R-034, at `2a45776`). Each pin holds the code
/// of every entry certified by it (checked by `git show <pin>:` of
/// `native/rt/rt_mlx_model_executor.cpp`; listed in PR 108). Neither pin
/// holds a pass of several sequences: the executor of that time computed
/// each sequence as its own pass (R-035).
const SERVED: &[(SubstrateClass, &str)] = &[(MACOS_ARM64, "R-030"), (MACOS_ARM64, "R-034")];

/// As [`SERVED`], with R-033 (400 of 400 replies under load, at `58f02cb`
/// and `d1c347e`): every sequence still its own pass, so R-033 certifies a
/// kernel that a served decode step of one sequence runs (the paged read,
/// the device argmax), not a joint pass.
const SERVED_UNDER_LOAD: &[(SubstrateClass, &str)] = &[
    (MACOS_ARM64, "R-030"),
    (MACOS_ARM64, "R-033"),
    (MACOS_ARM64, "R-034"),
];

/// The receipt of the joint pass of several rows (`rt_qmv_rows`,
/// `build_rows`, `build_verify`): R-036 (PR-VERIFY-M-1 at `d2c3cec`, the
/// first pin holding `native/rt/rt_qmv_rows.h`), as card K-LIN-3 §9 names
/// it.
const JOINT: &[(SubstrateClass, &str)] = &[(MACOS_ARM64, "R-036")];

/// Row invariance of a served MLX kernel in a pass of several rows: shown
/// end to end on the served executor, not kernel by kernel (card K-LIN-3
/// §9). R-030's gate 7 is not evidence for it: at `eadef0c` two sequences
/// in one plan ran as two passes.
const JOINT_EQUALS_SOLO: &str =
    "R-036 property 1 (a verify pass of M rows equals M single steps at M = 2, 4, 8 and 16, \
     both checkpoints, runs A and B) and crates/om-server/tests/rows.rs (200 sequence steps \
     in 42 shared passes equal solo in tokens, logits, pages and snapshots; \
     evidence/review/s7c-R15.txt); a pass of one row is that row alone";

const TWO_PHASES: &[Phase] = &[Phase::PrefillChunk, Phase::Decode];
const ATTN_AND_GD: KindSet = KindSet::of(&[LayerKind::FullAttention, LayerKind::GatedDelta]);
const FULL_ATTN: KindSet = KindSet::of(&[LayerKind::FullAttention]);
/// From one row up: the served pass widths have no upper bound here.
const ONE_UP: RowSpan = RowSpan::ANY;
const ONE_ROW: RowSpan = RowSpan { min: 1, max: 1 };
const TWO_UP: RowSpan = RowSpan {
    min: 2,
    max: u32::MAX,
};
/// The prefill rows where MLX 0.32.5 may give a matrix to a kernel other
/// than `qmm`: `dispatch_qmm_t` sends up to 16 rows to `qmv_mma` for a
/// matrix that passes its gate (`quantized.cpp` 2226-2229), and the largest
/// vector limit on generation 13 is 14 (`quantized.cpp` 108-120); both read
/// in `evidence/intake/qmv-rows/AUDIT.txt` §3. A fact of the MLX release
/// the executor links, not of a model.
const DISPATCH_ROWS: RowSpan = RowSpan { min: 2, max: 16 };
/// From 17 rows: every matrix goes to `qmm` or `qmm_splitk`. Read for
/// generation 13 (the M1 every certifying row ran on), where the vector limit
/// is 14, 10 or 6 rows by shape; a generation with a limit above 16 needs a
/// fresh reading before these spans hold there.
const QMM_ROWS: RowSpan = RowSpan {
    min: 17,
    max: u32::MAX,
};
/// A context of at least two tokens after the step: the sequence held at
/// least one before it.
const AFTER_ONE: ContextSpan = ContextSpan {
    min: 2,
    max: u32::MAX,
};
/// A context of at most one token after the step: the sequence held none
/// before it.
const FIRST: ContextSpan = ContextSpan { min: 0, max: 1 };

/// What the attention entries of the served path keep: pages in bfloat16.
const MLX_PAGES: Storage = Storage {
    kv: Some(Dtype::Bf16),
    state: None,
};

/// What the gated-delta entries keep: the recurrent state in float32.
const GD_STATE: Storage = Storage {
    kv: None,
    state: Some(Dtype::F32),
};

/// The stored normalisation vectors.
const NORM_WEIGHTS: WeightAccept = WeightAccept::DenseCheckedAtLoad {
    types: &[Dtype::F32, Dtype::F16, Dtype::Bf16],
    check: "native/rt/rt_mlx_model_executor.cpp at 333d0de: the constructor runs \
            load() then check_tensors() (lines 481-482); load() converts every float32 \
            or float16 tensor but A_log and dt_bias to bfloat16 (line 634); \
            check_tensors() calls expect(name, bfloat16, shape) on model.norm.weight \
            (728), input_layernorm and post_attention_layernorm (736-737), q_norm and \
            k_norm (745-746) and linear_attn.norm (758); expect() fails \
            RT_INVALID_ARGUMENT on a missing tensor or another element type or shape \
            (663-672)",
};

/// `rt_qmv_rows`, and `rt_qmv_rows_few` for the counts of rows it takes
/// (`qmv_rows_few_held`), against MLX's vector kernel.
const ROWS_AS_QMV: Family = Family::EqualTo {
    variant: KernelVariant::MlxQmv,
    evidence: "native/rt/rt_qmv_rows.h sums every row as MLX's qmv_fast sums it alone, \
               factored as it is (K-LIN-3, K-LIN-6); R-036 property 1 (M rows equal M \
               single steps at M = 2, 4, 8, 16); the text rebuilt since (b6880a8a) gave \
               MLX's bits on the M1 (evidence/m1/nightly-2026-12-21/pr117), and so did \
               native/rt/rt_qmv_rows_few.h on a hosted one (evidence/metal4/rows-few)",
};

/// The served MLX entries' common fields; each row below overrides what is
/// its own.
const MLX: Entry = Entry {
    variant: KernelVariant::MlxRope,
    family: Family::Own,
    class: KernelClass::Throughput,
    backend: Backend::Mlx,
    device: Device::Accelerator(AcceleratorKind::Metal),
    capability: Capability::None,
    operations: &[Operation::Position],
    layer_kinds: FULL_ATTN,
    phases: TWO_PHASES,
    rows: ONE_UP,
    context: ContextSpan::ANY,
    weights: WeightAccept::ReadsNone,
    form: None,
    element: Dtype::Bf16,
    stores: Storage::NONE,
    row_invariance: RowInvariance::Proven {
        evidence: JOINT_EQUALS_SOLO,
    },
    certified: SERVED,
    costs: &[],
};

/// The paged read's row invariance on the served path: in a joint pass the
/// executor hands it every row, each with its own pages. R-036 ran one call a
/// row; since `b514522c` Metal makes one for all, which an engine compares
/// with the rows alone at every width before it starts.
const PAGED_ROWS: &str = "rt::paged_sdpa reads each sequence's own pages through its own block \
                          table (native/rt/rt_paged_sdpa.cpp); R-036 property 1 and \
                          crates/om-server/tests/rows.rs (s7c-R15) show the joint pass equal to \
                          solo with one call a row; one call for all (b514522c) is held to that \
                          by check_attention_widths at every start";

/// A verify pass (`build_verify`): a sequence's own row and up to 15 drafts.
const VERIFY: Entry = Entry {
    phases: &[Phase::Verify],
    rows: RowSpan { min: 2, max: 16 },
    context: ContextSpan {
        min: 3,
        max: u32::MAX,
    },
    certified: JOINT,
    ..MLX
};

/// The same read in a verify pass: one sequence, each row at its own context.
const VERIFY_PAGED_ROWS: &str = "rt::paged_sdpa reads each row's context through its own block \
                                 table, the rows before it among them (build_verify in \
                                 native/rt/rt_mlx_model_executor.cpp); R-036 property 1: M rows \
                                 equal M single steps at M = 2, 4, 8 and 16";

/// Every kernel variant in this source tree.
///
/// The two references run inside the oracle's executor. Their suites are
/// among those of ledger rows R-001 (Linux) and R-003 (the M1), which ran
/// when that executor refused every plan with drafts, so neither entry
/// serves the verify phase. The executor verifies drafts since packet
/// B1-LANE (`rt_reference_executor.cpp`, one pass of 1 + D rows); no ledger
/// row certifies these entries for that phase yet, so a verify band stays
/// without a reference variant (H-KERNEL-01).
///
/// The MLX rows are what `rt_mlx_model_executor.cpp` runs under the served
/// settings, read from the executor's code: per band at most one of them
/// fits each operation, so the served path needs no cost to choose. A verify
/// pass (`build_verify`, 2 to 16 rows of one sequence, `om-server --draft`)
/// has rows of its own, each the decode kernel of its operation, certified by
/// R-036 alone: no other ledger row ran such a pass. The executor implements
/// full-attention and gated-delta layers with a dense feed-forward; MoE is
/// refused by it and has no row here.
///
/// The paged read for decode is registered because it is what the server
/// runs and what R-030, R-033 and R-034 ran; ledger rows R-021 and
/// R-038 to R-040 measured it slower than the gather read in the
/// microbenchmark and say it is not registered for decode until changed and
/// measured. Registering both reads for decode would leave two unranked fits
/// and refuse serving (`H-CALIB-01`); registering only the gather read would
/// not describe the kernel served. The measurement that ranks them is
/// PR-PAGED-5's arm W.
pub const VARIANTS: &[Entry] = &[
    Entry {
        variant: KernelVariant::ReferenceAttention,
        family: Family::Own,
        class: KernelClass::Oracle,
        backend: Backend::Reference,
        device: Device::Cpu,
        capability: Capability::None,
        operations: &[Operation::AttentionPaged, Operation::AttentionSliding],
        layer_kinds: KindSet::of(&[LayerKind::FullAttention, LayerKind::SlidingAttention]),
        phases: TWO_PHASES,
        rows: RowSpan::ANY,
        context: ContextSpan::ANY,
        weights: WeightAccept::ReadsNone,
        form: None,
        element: Dtype::F32,
        stores: Storage {
            kv: Some(Dtype::F32),
            state: None,
        },
        row_invariance: RowInvariance::Proven {
            evidence: "native/rt/tests/test_attention.cpp batch_invariance_bitwise (a sequence's \
                       rows are bit-equal alone and inside a three-sequence plan, full and \
                       sliding); test_reference_executor.cpp chunked_prefill_continuity (a \
                       prefill split at 1, 4, 5, 8 and N-1 gives the logits of the unsplit one)",
        },
        certified: &[(LINUX_X86_64, "R-001"), (MACOS_ARM64, "R-003")],
        costs: &[],
    },
    Entry {
        variant: KernelVariant::ReferencePosition,
        family: Family::Own,
        class: KernelClass::Oracle,
        backend: Backend::Reference,
        device: Device::Cpu,
        capability: Capability::None,
        operations: &[Operation::Position],
        layer_kinds: KindSet::of(&[LayerKind::FullAttention, LayerKind::SlidingAttention]),
        phases: TWO_PHASES,
        rows: RowSpan::ANY,
        context: ContextSpan::ANY,
        weights: WeightAccept::ReadsNone,
        form: None,
        element: Dtype::F32,
        stores: Storage::NONE,
        row_invariance: RowInvariance::Proven {
            evidence: "native/rt/rt_position.cpp apply_position takes one head vector and its \
                       absolute position and nothing of any other row; \
                       native/rt/tests/test_position.cpp",
        },
        certified: &[(LINUX_X86_64, "R-001"), (MACOS_ARM64, "R-003")],
        costs: &[],
    },
    // The embedding: `mx::take` of the token's rows, scales and biases, then
    // `mx::dequantize` (per weight, K-LIN-1).
    Entry {
        variant: KernelVariant::MlxEmbed,
        operations: &[Operation::Embed],
        layer_kinds: KindSet::NONE,
        weights: WeightAccept::AffineOneOf(SERVED_AFFINE),
        form: Some(DequantForm::PerWeight),
        ..MLX
    },
    // The normalisations: `mx::fast::rms_norm` with the stored vector.
    Entry {
        variant: KernelVariant::MlxRmsNorm,
        operations: &[Operation::Norm],
        layer_kinds: ATTN_AND_GD,
        weights: NORM_WEIGHTS,
        ..MLX
    },
    // One row (a decode step of one sequence, or a one-token prefill
    // chunk): MLX's vector kernel, factored (K-LIN-2).
    Entry {
        variant: KernelVariant::MlxQmv,
        operations: &[Operation::Linear, Operation::Head],
        layer_kinds: ATTN_AND_GD,
        rows: ONE_ROW,
        weights: WeightAccept::AffineOneOf(SERVED_AFFINE),
        form: Some(DequantForm::Factored),
        row_invariance: RowInvariance::Proven {
            evidence: "a pass of one row is that row alone",
        },
        ..MLX
    },
    // The head of a prefill chunk of several rows: the executor takes the
    // last row only (`build_step` in `rt_mlx_model_executor.cpp`: `last`
    // is the final norm's last row, then `linear(last, ...)`), one row, so
    // MLX's vector kernel (K-LIN-2, K-LIN-5 §2). R-030 (whole prompts of
    // 13 to 1,024 rows) and R-034 (pieces of 13 to 64 rows) ran it at their
    // pins.
    Entry {
        variant: KernelVariant::MlxQmv,
        operations: &[Operation::Head],
        // The model needs a head; no layer does.
        layer_kinds: KindSet::NONE,
        phases: &[Phase::PrefillChunk],
        rows: TWO_UP,
        weights: WeightAccept::AffineOneOf(SERVED_AFFINE),
        form: Some(DequantForm::Factored),
        row_invariance: RowInvariance::Proven {
            evidence: "the head reads one row of the pass, the last \
                       (rt_mlx_model_executor.cpp, build_step: `last` is the \
                       final norm's last row, then `linear(last, ...)`)",
        },
        ..MLX
    },
    // A prefill chunk of 2 to 16 rows: MLX's per-matrix dispatch (the
    // variant's own text). Certified by the rows that ran such a piece at
    // their pins: case chat-b02, 13 rows, fed whole by R-030 and as one
    // piece by R-034 (`evidence/m1/mlx3/cases-mlx3.txt`, SHA-256
    // `ca8c13df...`, the `cases_sha256` both runs print). No ledger row ran
    // a piece of 2 to 12 or 14 to 16 rows.
    Entry {
        variant: KernelVariant::MlxQmatmulDispatch,
        operations: &[Operation::Linear],
        layer_kinds: ATTN_AND_GD,
        phases: &[Phase::PrefillChunk],
        rows: DISPATCH_ROWS,
        weights: WeightAccept::AffineOneOf(SERVED_AFFINE),
        form: Some(DequantForm::ByMatrix),
        row_invariance: RowInvariance::NotShown,
        ..MLX
    },
    // A prefill chunk of 17 rows or more: every matrix goes to MLX's matrix
    // kernels `qmm` or `qmm_splitk`, per weight (K-LIN-4). Not
    // row-invariant, so no decode band. The head is not among its
    // operations (above).
    Entry {
        variant: KernelVariant::MlxQmm,
        operations: &[Operation::Linear],
        layer_kinds: ATTN_AND_GD,
        phases: &[Phase::PrefillChunk],
        rows: QMM_ROWS,
        weights: WeightAccept::AffineOneOf(SERVED_AFFINE),
        form: Some(DequantForm::PerWeight),
        row_invariance: RowInvariance::NotShown,
        ..MLX
    },
    // Two or more decode rows of one token each: `rt_qmv_rows`, a pass of up
    // to `kQmvRowsMax` = 8 rows (K-LIN-3) in one launch; since 2026-12-21 a
    // thread's state does not grow with the rows (H-ROWS-SPILL). Passes of 2,
    // 3, 4 and 8 rows at 4 bits and of 8 at 8 bits run its form for few rows,
    // `rt_qmv_rows_few`, with the same bits (packet ROWS-FEW).
    Entry {
        variant: KernelVariant::RtQmvRows,
        family: ROWS_AS_QMV,
        operations: &[Operation::Linear, Operation::Head],
        layer_kinds: ATTN_AND_GD,
        phases: &[Phase::Decode],
        rows: TWO_UP,
        weights: WeightAccept::AffineOneOf(SERVED_AFFINE),
        form: Some(DequantForm::Factored),
        certified: JOINT,
        ..MLX
    },
    // Half-split RoPE: `mx::fast::rope`, not traditional.
    Entry {
        variant: KernelVariant::MlxRope,
        ..MLX
    },
    // The gather read and MLX's attention: every prefill chunk of two or
    // more rows, and a one-token first chunk.
    Entry {
        variant: KernelVariant::MlxSdpa,
        operations: &[Operation::AttentionPaged],
        capability: Capability::UnifiedMemory,
        stores: MLX_PAGES,
        phases: &[Phase::PrefillChunk],
        rows: TWO_UP,
        row_invariance: RowInvariance::NotShown,
        ..MLX
    },
    Entry {
        variant: KernelVariant::MlxSdpa,
        operations: &[Operation::AttentionPaged],
        capability: Capability::UnifiedMemory,
        stores: MLX_PAGES,
        phases: &[Phase::PrefillChunk],
        rows: ONE_ROW,
        context: FIRST,
        row_invariance: RowInvariance::NotShown,
        ..MLX
    },
    // The paged read: every one-token step of a sequence that holds context
    // (`paged_step` in the executor: one query row, a context before it).
    Entry {
        variant: KernelVariant::RtPagedSdpa,
        operations: &[Operation::AttentionPaged],
        capability: Capability::UnifiedMemory,
        stores: MLX_PAGES,
        phases: &[Phase::Decode],
        rows: ONE_UP,
        context: AFTER_ONE,
        row_invariance: RowInvariance::Proven {
            evidence: PAGED_ROWS,
        },
        certified: SERVED_UNDER_LOAD,
        ..MLX
    },
    Entry {
        variant: KernelVariant::RtPagedSdpa,
        operations: &[Operation::AttentionPaged],
        capability: Capability::UnifiedMemory,
        stores: MLX_PAGES,
        phases: &[Phase::PrefillChunk],
        rows: ONE_ROW,
        context: AFTER_ONE,
        row_invariance: RowInvariance::Proven {
            evidence: PAGED_ROWS,
        },
        certified: SERVED_UNDER_LOAD,
        ..MLX
    },
    // The gated-delta update: conv1d and SiLU on the window, rms_norm of q
    // and k, then `mx::fast::gated_delta_update`, state in float32.
    Entry {
        variant: KernelVariant::MlxGatedDelta,
        operations: &[Operation::GatedDeltaUpdate],
        // The snapshot store reads and writes its rows from the host.
        capability: Capability::UnifiedMemory,
        layer_kinds: KindSet::of(&[LayerKind::GatedDelta]),
        stores: GD_STATE,
        ..MLX
    },
    // The dense feed-forward's activation: the compiled `swiglu`.
    Entry {
        variant: KernelVariant::MlxSwiglu,
        operations: &[Operation::Activation],
        layer_kinds: ATTN_AND_GD,
        ..MLX
    },
    // Greedy choice on the device. The served path plans no seeded draw.
    Entry {
        variant: KernelVariant::MlxArgmax,
        operations: &[Operation::Sample],
        layer_kinds: KindSet::NONE,
        certified: SERVED_UNDER_LOAD,
        ..MLX
    },
    // A verify pass, row by row the decode step's kernels.
    Entry {
        variant: KernelVariant::MlxEmbed,
        operations: &[Operation::Embed],
        layer_kinds: KindSet::NONE,
        weights: WeightAccept::AffineOneOf(SERVED_AFFINE),
        form: Some(DequantForm::PerWeight),
        ..VERIFY
    },
    Entry {
        variant: KernelVariant::MlxRmsNorm,
        operations: &[Operation::Norm],
        layer_kinds: ATTN_AND_GD,
        weights: NORM_WEIGHTS,
        ..VERIFY
    },
    Entry {
        variant: KernelVariant::RtQmvRows,
        family: ROWS_AS_QMV,
        operations: &[Operation::Linear, Operation::Head],
        layer_kinds: ATTN_AND_GD,
        weights: WeightAccept::AffineOneOf(SERVED_AFFINE),
        form: Some(DequantForm::Factored),
        ..VERIFY
    },
    VERIFY,
    Entry {
        variant: KernelVariant::RtPagedSdpa,
        operations: &[Operation::AttentionPaged],
        capability: Capability::UnifiedMemory,
        stores: MLX_PAGES,
        row_invariance: RowInvariance::Proven {
            evidence: VERIFY_PAGED_ROWS,
        },
        ..VERIFY
    },
    Entry {
        variant: KernelVariant::MlxGatedDelta,
        operations: &[Operation::GatedDeltaUpdate],
        capability: Capability::UnifiedMemory,
        layer_kinds: KindSet::of(&[LayerKind::GatedDelta]),
        stores: GD_STATE,
        ..VERIFY
    },
    Entry {
        variant: KernelVariant::MlxSwiglu,
        operations: &[Operation::Activation],
        layer_kinds: ATTN_AND_GD,
        ..VERIFY
    },
    Entry {
        variant: KernelVariant::MlxArgmax,
        operations: &[Operation::Sample],
        layer_kinds: KindSet::NONE,
        ..VERIFY
    },
];

/// The machine a choice is made for: the two halves of the hardware record.
#[derive(Clone, Copy, Debug)]
pub struct Machine<'a> {
    pub substrate: &'a Substrate,
    /// `None`: the probe found no device, or there is no probe here.
    pub accelerator: Option<&'a Accelerator>,
}

/// What is asked of the network for one operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ask {
    pub operation: Operation,
    pub band: Band,
    pub purpose: Purpose,
    /// The layer kinds the operation is needed in ([`Need::kinds`]); empty
    /// for an operation only the model as a whole needs.
    pub layer_kinds: KindSet,
    /// How the weights this operation reads are stored ([`stored_as`]).
    /// Read only for an operation that reads weights.
    pub weights: Fact<WeightFormat>,
}

/// Why one entry cannot answer one ask. Ordered, so that a refusal lists its
/// reasons the same way whatever the order of the registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Unfit {
    Class {
        is: KernelClass,
        wanted: KernelClass,
    },
    BackendNotCompiled(Backend),
    NoDevice(Device),
    /// The device is there and lacks what the entry needs of it.
    Capability(Capability),
    NotCertified(SubstrateClass),
    Phase(Phase),
    Rows {
        serves: RowSpan,
    },
    Context {
        serves: ContextSpan,
    },
    /// The operation is needed in layer kinds the entry does not serve.
    LayerKinds {
        missing: KindSet,
    },
    /// The format the operation's weights are stored in is not one the
    /// entry reads.
    Weights,
    /// The operation reads weights and the model facts state no format for
    /// them (no weight file was read, or the facts do not cover this kind
    /// of tensor).
    WeightsUnknown,
    /// K-R2: the band is a decode pass of at most 32 rows or a verify pass,
    /// and the entry is not shown to be row-invariant.
    NotRowInvariant,
}

impl fmt::Display for Unfit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Unfit::Class { is, wanted } => write!(
                f,
                "it is of class {}, and the purpose needs class {}",
                is.name(),
                wanted.name()
            ),
            Unfit::BackendNotCompiled(b) => {
                write!(f, "backend {} is not compiled into this build", b.name())
            }
            Unfit::NoDevice(d) => write!(
                f,
                "it runs on device {} and the hardware record holds none",
                d.name()
            ),
            Unfit::Capability(c) => write!(
                f,
                "it needs device capability {} and the hardware record does not state it",
                c.name()
            ),
            Unfit::NotCertified(c) => {
                write!(f, "it holds no parity receipt for substrate class {c}")
            }
            Unfit::Phase(p) => write!(f, "it does not run in the {} phase", p.name()),
            Unfit::Rows { serves } => write!(
                f,
                "it serves rows {}..={}, which do not hold the band's rows",
                serves.min, serves.max
            ),
            Unfit::Context { serves } => write!(
                f,
                "it serves contexts {}..={}, which do not hold the band's octave",
                serves.min, serves.max
            ),
            Unfit::LayerKinds { missing } => write!(
                f,
                "it does not serve the operation in layer kinds {missing}, which the model needs"
            ),
            Unfit::Weights => f.write_str("it does not read weights stored in this format"),
            Unfit::WeightsUnknown => write!(
                f,
                "the model facts state no format for the weights this operation reads ({})",
                HoleId::Discover01
            ),
            Unfit::NotRowInvariant => f.write_str(
                "it is not shown to be row-invariant, which a decode pass of at most 32 rows and \
                 every verify pass require (K-R2)",
            ),
        }
    }
}

const fn wanted_class(purpose: Purpose) -> KernelClass {
    match purpose {
        Purpose::Verify => KernelClass::Oracle,
        Purpose::Serve => KernelClass::Throughput,
    }
}

impl Entry {
    /// The variant that names this entry's family.
    pub const fn family_name(&self) -> KernelVariant {
        self.family.name_for(self.variant)
    }

    /// The cost measured for `class` in the band's phase whose spans hold
    /// `band`, if one is recorded. In a checked registry at most one is
    /// (`check` refuses overlapping cost rows of one class and phase).
    pub fn cost(&self, class: SubstrateClass, band: Band) -> Option<&Cost> {
        self.costs.iter().find(|c| {
            c.class == class
                && c.phase == band.phase()
                && c.rows.holds(band.rows())
                && c.context.holds(band.context())
        })
    }

    /// The cost measured for `class` in `band`, or the hole that stands for
    /// it (`H-CALIB-01`): a cost is never assumed.
    pub fn cost_or_hole(&self, class: SubstrateClass, band: Band) -> Result<&Cost, HoleId> {
        self.cost(class, band).ok_or(HoleId::Calib01)
    }

    /// Conditions 2 to 6 of the module's rule, in that order; the first that
    /// fails is the answer.
    pub fn fit(&self, machine: &Machine<'_>, ask: &Ask) -> Result<(), Unfit> {
        let wanted = wanted_class(ask.purpose);
        if self.class != wanted {
            return Err(Unfit::Class {
                is: self.class,
                wanted,
            });
        }
        if !machine.substrate.backends.has(self.backend) {
            return Err(Unfit::BackendNotCompiled(self.backend));
        }
        if let Device::Accelerator(kind) = self.device {
            if machine.accelerator.map(|a| a.kind) != Some(kind) {
                return Err(Unfit::NoDevice(self.device));
            }
        }
        match self.capability {
            Capability::None => {}
            Capability::UnifiedMemory => {
                if !machine.accelerator.is_some_and(|a| a.unified_memory) {
                    return Err(Unfit::Capability(self.capability));
                }
            }
        }
        let class = SubstrateClass::of(machine.substrate);
        if !self.certified.iter().any(|(c, _)| *c == class) {
            return Err(Unfit::NotCertified(class));
        }
        if !self.phases.contains(&ask.band.phase()) {
            return Err(Unfit::Phase(ask.band.phase()));
        }
        if !self.rows.holds(ask.band.rows()) {
            return Err(Unfit::Rows { serves: self.rows });
        }
        if !self.context.holds(ask.band.context()) {
            return Err(Unfit::Context {
                serves: self.context,
            });
        }
        if !self.layer_kinds.holds(ask.layer_kinds) {
            return Err(Unfit::LayerKinds {
                missing: self.layer_kinds.missing(ask.layer_kinds),
            });
        }
        if ask.operation.reads_weights() {
            match &ask.weights {
                Fact::Known(format) => {
                    if !self.weights.accepts(format) {
                        return Err(Unfit::Weights);
                    }
                }
                // Not stated: read only by an entry whose executor checks
                // the format at load, by the check the entry names.
                Fact::Unknown | Fact::NotApplicable => {
                    if self.weights.checked_at_load().is_none() {
                        return Err(Unfit::WeightsUnknown);
                    }
                }
            }
        }
        if ask.band.needs_row_invariance() && !self.row_invariance.is_proven() {
            return Err(Unfit::NotRowInvariant);
        }
        Ok(())
    }
}

/// No variant answers an ask (K-R6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoVariant {
    pub operation: Operation,
    pub band: Band,
    pub purpose: Purpose,
    /// Every registered entry for the operation and why it was set aside,
    /// by variant id, each (variant, reason) pair once: entries of one
    /// variant set aside for the same reason are one line. Empty when none
    /// is registered for the operation.
    pub set_aside: Vec<(KernelVariant, Unfit)>,
    /// Entries that fit and could not be ranked, by variant id: at least
    /// two fit, and these have no cost measured on this substrate class in
    /// this band's phase.
    pub unranked: Vec<KernelVariant>,
    /// Entries that fit and tied on the lowest measured cost (time and bytes
    /// per row), by variant id: a tie is not a win, so selection refuses with
    /// `H-CALIB-01`.
    pub tied: Vec<KernelVariant>,
    /// The substrate class the ask was made for.
    pub class: SubstrateClass,
}

impl NoVariant {
    /// The hole to close for this ask to be answered.
    ///
    /// `H-CALIB-01` when entries fit and could not be ranked or tied on
    /// measured cost. `H-DISCOVER-01` when entries serving the band's phase,
    /// rows and context are registered for the operation and the only thing
    /// each of those lacks is a stated format for the weights it reads (an
    /// entry for another phase, row count or context is not one this band
    /// could have had). Else `H-KERNEL-01`: no registered variant does this
    /// here.
    pub fn hole(&self) -> HoleId {
        let in_band: Vec<&Unfit> = self
            .set_aside
            .iter()
            .map(|(_, why)| why)
            .filter(|why| {
                !matches!(
                    why,
                    Unfit::Phase(_) | Unfit::Rows { .. } | Unfit::Context { .. }
                )
            })
            .collect();
        // An entry of another device than the machine's says nothing about
        // what is missing here: when some entry got past the device check,
        // the device reasons are left out (entries may name different
        // devices; every shipped MLX row is on Metal). With no entry past it, the missing device is the hole.
        let past_device: Vec<&Unfit> = in_band
            .iter()
            .copied()
            .filter(|why| !matches!(why, Unfit::NoDevice(_)))
            .collect();
        let in_band = if past_device.is_empty() {
            in_band
        } else {
            past_device
        };
        if !self.unranked.is_empty() || !self.tied.is_empty() {
            HoleId::Calib01
        } else if !in_band.is_empty() && in_band.iter().all(|why| **why == Unfit::WeightsUnknown) {
            HoleId::Discover01
        } else {
            HoleId::Kernel01
        }
    }
}

impl fmt::Display for NoVariant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let class = wanted_class(self.purpose).name();
        if !self.unranked.is_empty() {
            write!(
                f,
                "intel.kernel: several {class} variants fit {} in band [{}] and cannot be ranked \
                 (hole={}, class={}, no measured cost for: ",
                self.operation,
                self.band,
                self.hole(),
                self.class
            )?;
            for (i, v) in self.unranked.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{v}")?;
            }
            return f.write_str(")");
        }
        if !self.tied.is_empty() {
            write!(
                f,
                "intel.kernel: several {class} variants fit {} in band [{}] and tied on measured \
                 cost (hole={}, class={}, tied: ",
                self.operation,
                self.band,
                self.hole(),
                self.class
            )?;
            for (i, v) in self.tied.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{v}")?;
            }
            return f.write_str(")");
        }
        write!(
            f,
            "intel.kernel: no {class} variant for {} in band [{}] (hole={}, ",
            self.operation,
            self.band,
            self.hole()
        )?;
        if self.set_aside.is_empty() {
            f.write_str("registered for the operation: none)")
        } else {
            for (i, (v, why)) in self.set_aside.iter().enumerate() {
                if i > 0 {
                    f.write_str("; ")?;
                }
                write!(f, "{v}: {why}")?;
            }
            f.write_str(")")
        }
    }
}

/// A list of entries [`check`] accepted. The only way to hand entries to
/// [`select`], so that its answer is one answer.
#[derive(Clone, Copy, Debug)]
pub struct Registry<'r> {
    entries: &'r [Entry],
}

impl<'r> Registry<'r> {
    /// Refuses what [`check`] refuses.
    pub fn new(entries: &'r [Entry]) -> Result<Registry<'r>, OmError> {
        check(entries)?;
        Ok(Registry { entries })
    }

    /// The registry of this build: [`VARIANTS`], checked.
    pub fn shipped() -> Result<Registry<'static>, OmError> {
        Registry::new(VARIANTS)
    }

    pub const fn entries(&self) -> &'r [Entry] {
        self.entries
    }

    /// SHA-256 over every field of every entry that [`Entry::fit`] or the
    /// family rule reads, in registry order: variant, family, class,
    /// backend, device, capability, operations, layer kinds, phases, spans,
    /// accepted weights, dequantization form, element and store types, row invariance
    /// and certified substrate classes. A calibration store is filed under
    /// it, so a registry that gains or loses an entry, or changes one in any
    /// of those fields, voids the store. Measured costs (`costs`) and the
    /// evidence and ledger strings are left out: they do not change what an
    /// entry is. The check string of a form checked at load is hashed.
    pub fn digest(&self) -> [u8; 32] {
        digest_of(self.entries)
    }
}

/// [`Registry::digest`] of entries as they stand, checked or not.
pub fn digest_of(entries: &[Entry]) -> [u8; 32] {
    {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(b"om-intel-registry-v3");
        h.update((entries.len() as u32).to_le_bytes());
        let name = |h: &mut Sha256, text: &str| {
            h.update((text.len() as u32).to_le_bytes());
            h.update(text.as_bytes());
        };
        for e in entries {
            h.update(e.variant.id().0.to_le_bytes());
            h.update(e.family_name().id().0.to_le_bytes());
            name(&mut h, e.class.name());
            name(&mut h, e.backend.name());
            name(&mut h, e.device.name());
            h.update((e.operations.len() as u32).to_le_bytes());
            for o in e.operations {
                h.update(o.id().0.to_le_bytes());
            }
            h.update((e.phases.len() as u32).to_le_bytes());
            for p in e.phases {
                let at = Phase::ALL.iter().position(|q| q == p).expect("a phase");
                h.update([at as u8]);
            }
            for v in [e.rows.min, e.rows.max, e.context.min, e.context.max] {
                h.update(v.to_le_bytes());
            }
            name(&mut h, e.capability.name());
            let kinds = e.layer_kinds.kinds();
            h.update((kinds.len() as u32).to_le_bytes());
            for k in kinds {
                name(&mut h, k.name());
            }
            let types = |h: &mut Sha256, types: &[Dtype]| {
                h.update((types.len() as u32).to_le_bytes());
                for t in types {
                    name(h, t.name());
                }
            };
            let affine = |h: &mut Sha256, bits: u8, group: u32, scale: Dtype, bias: Dtype| {
                h.update([bits]);
                h.update(group.to_le_bytes());
                name(h, scale.name());
                name(h, bias.name());
            };
            match e.weights {
                WeightAccept::ReadsNone => h.update([0]),
                WeightAccept::Dense(list) => {
                    h.update([1]);
                    types(&mut h, list);
                }
                WeightAccept::Affine {
                    bits,
                    group_size,
                    scale,
                    bias,
                } => {
                    h.update([2]);
                    affine(&mut h, bits, group_size, scale, bias);
                }
                WeightAccept::AffineOneOf(list) => {
                    h.update([3]);
                    h.update((list.len() as u32).to_le_bytes());
                    for a in list {
                        affine(&mut h, a.bits, a.group_size, a.scale, a.bias);
                    }
                }
                WeightAccept::DenseCheckedAtLoad { types: list, check } => {
                    h.update([4]);
                    types(&mut h, list);
                    name(&mut h, check);
                }
            }
            match e.form {
                None => h.update([0]),
                Some(form) => {
                    h.update([1]);
                    name(&mut h, form.name());
                }
            }
            name(&mut h, e.element.name());
            for kept in [e.stores.kv, e.stores.state] {
                name(&mut h, kept.map_or("none", Dtype::name));
            }
            h.update([u8::from(e.row_invariance.is_proven())]);
            h.update((e.certified.len() as u32).to_le_bytes());
            for (class, _) in e.certified {
                name(&mut h, class.os.name());
                name(&mut h, class.arch.name());
            }
        }
        h.finalize().into()
    }
}

/// The lossless alternatives for one ask: the fits whose rows are bit-equal,
/// one family (K-R2). Which of them runs changes cost only, so the choice
/// among them may be made in motion (`om_regulator::selection`), with the
/// calibration store's records as seed costs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Choices<'r> {
    pub operation: Operation,
    pub band: Band,
    /// The variant that names the family.
    pub family: KernelVariant,
    /// By variant id. Never empty.
    pub entries: Vec<&'r Entry>,
    /// [`Registry::digest`] of the registry the alternatives were read from.
    pub registry: [u8; 32],
}

/// Every lossless alternative for `ask`.
///
/// Where [`select`] answers, the alternatives are the fits of the answer's
/// family. Where it refuses because fits have no measured cost or tie
/// (`H-CALIB-01`), and every fit is of one family, the fits are the
/// alternatives: nothing but cost separates them, and cost is what the
/// controller measures. Fits of several families without a ranking stay
/// refused, since their bits differ and no measurement here may choose
/// between different bits.
///
/// Ties: `choices` breaks none. Where [`select`] refuses an exact tie of
/// cost, fits of several families stay refused, and fits of one family are
/// all returned. The controller that takes them names in its ledger any tie
/// it meets and the rule it applied (`om_regulator::selection`).
pub fn choices<'r>(
    registry: &Registry<'r>,
    machine: &Machine<'_>,
    ask: &Ask,
) -> Result<Choices<'r>, NoVariant> {
    let mut fits: Vec<&'r Entry> = registry
        .entries
        .iter()
        .filter(|e| e.operations.contains(&ask.operation) && e.fit(machine, ask).is_ok())
        .collect();
    fits.sort_by_key(|e| e.variant.id());
    let family = match select(registry, machine, ask) {
        Ok(chosen) => chosen.family_name(),
        Err(refusal) => match fits.first() {
            Some(first) if fits.iter().all(|e| e.family_name() == first.family_name()) => {
                first.family_name()
            }
            _ => return Err(refusal),
        },
    };
    fits.retain(|e| e.family_name() == family);
    Ok(Choices {
        operation: ask.operation,
        band: ask.band,
        family,
        entries: fits,
        registry: registry.digest(),
    })
}

/// The module's rule. See the module text.
///
/// Precondition, held by the type: `registry` passed [`check`].
///
/// Equal cost: a tie on both measured time and bytes per row is not a win and
/// is refused with `H-CALIB-01`, listing the tied variants by variant id.
pub fn select<'r>(
    registry: &Registry<'r>,
    machine: &Machine<'_>,
    ask: &Ask,
) -> Result<&'r Entry, NoVariant> {
    let class = SubstrateClass::of(machine.substrate);
    let mut fits: Vec<&'r Entry> = Vec::new();
    let mut set_aside: Vec<(KernelVariant, Unfit)> = Vec::new();
    for entry in registry
        .entries
        .iter()
        .filter(|e| e.operations.contains(&ask.operation))
    {
        match entry.fit(machine, ask) {
            Ok(()) => fits.push(entry),
            Err(why) => set_aside.push((entry.variant, why)),
        }
    }
    set_aside.sort_by_key(|(v, why)| (v.id(), *why));
    // A variant registered as several entries (one per phase or row span)
    // set aside for the same reason by each is one reason, stated once.
    set_aside.dedup();
    let none = |set_aside, unranked, tied| NoVariant {
        operation: ask.operation,
        band: ask.band,
        purpose: ask.purpose,
        set_aside,
        unranked,
        tied,
        class,
    };
    match fits.len() {
        0 => Err(none(set_aside, Vec::new(), Vec::new())),
        1 => Ok(fits[0]),
        _ => {
            let mut unranked: Vec<KernelVariant> = fits
                .iter()
                .filter(|e| e.cost(class, ask.band).is_none())
                .map(|e| e.variant)
                .collect();
            if !unranked.is_empty() {
                // No variant is listed twice: two entries of one variant that
                // both fit one ask overlap, and `check` refused that.
                unranked.sort_by_key(|v| v.id());
                return Err(none(set_aside, unranked, Vec::new()));
            }
            // Every fit has a cost here (checked just above). Order by
            // measured (time, bytes); a tie on both is not a win.
            let cost_key = |e: &Entry| {
                let c = e.cost(class, ask.band).expect("checked above");
                (c.ns_per_row, c.bytes_per_row)
            };
            fits.sort_by_key(|e| (cost_key(e), e.variant.id()));
            let best = cost_key(fits[0]);
            if cost_key(fits[1]) == best {
                let mut tied: Vec<KernelVariant> = fits
                    .iter()
                    .take_while(|e| cost_key(e) == best)
                    .map(|e| e.variant)
                    .collect();
                tied.sort_by_key(|v| v.id());
                return Err(none(set_aside, Vec::new(), tied));
            }
            Ok(fits[0])
        }
    }
}

const fn rows_overlap(a: RowSpan, b: RowSpan) -> bool {
    a.min <= b.max && b.min <= a.max
}

const fn contexts_overlap(a: ContextSpan, b: ContextSpan) -> bool {
    a.min <= b.max && b.min <= a.max
}

/// Whether a list of entries is one [`select`] can answer from without
/// ambiguity.
///
/// Refuses: an entry with no operation, no phase or no certified class; an
/// empty span; an entry that lists a weight-reading operation and reads no
/// weights, or the reverse; a family stated equal to the entry's own
/// variant, with no evidence, or to a variant no entry registers as a
/// family of its own; two entries of one variant that state two families; a
/// cost row with no ledger row, in a phase the entry does not run in, or
/// with a span outside the entry's own; two cost rows of one entry for one
/// substrate class and phase whose spans overlap (which of the two is the
/// cost would depend on their order); and two entries of one variant that
/// serve one operation in overlapping phases, rows and contexts (the tie
/// between them would have no rule).
///
/// Also refuses: an entry that lists an operation only layers need and
/// serves it in no layer kind; an entry that keeps K/V pages or recurrent
/// state and does not state their element type, or states one and keeps
/// none; a device capability on the CPU; an accepted
/// format list with nothing in it, or a check at load that names no check;
/// an entry that reads quantized weights and states no dequantization form,
/// or states one and reads none (K-LIN-6); two quantized entries of one
/// variant that state two forms (the form is part of the variant's
/// identity); and a quantized entry whose family's quantized entries have
/// another form, or none (forms change bits).
pub fn check(registry: &[Entry]) -> Result<(), OmError> {
    let bad = |e: &Entry, what: &str| {
        OmError::Refused(format!(
            "intel.kernel.registry: {what} (variant={})",
            e.variant
        ))
    };
    for (i, e) in registry.iter().enumerate() {
        if e.operations.is_empty() {
            return Err(bad(e, "an entry implements no operation"));
        }
        if e.phases.is_empty() {
            return Err(bad(e, "an entry runs in no phase"));
        }
        if e.certified.is_empty() {
            return Err(bad(e, "an entry holds no parity receipt"));
        }
        if e.rows.min == 0 || e.rows.min > e.rows.max || e.context.min > e.context.max {
            return Err(bad(e, "an entry's row or context span is empty"));
        }
        let reads = e.weights != WeightAccept::ReadsNone;
        if e.operations.iter().any(|o| o.reads_weights() != reads) {
            return Err(bad(
                e,
                "an entry's weight acceptance disagrees with an operation it lists",
            ));
        }
        if e.layer_kinds.is_empty() && e.operations.iter().any(|o| layer_only(*o)) {
            return Err(bad(
                e,
                "an entry serves an operation only layers need in no layer kind",
            ));
        }
        for (kept, stated, what) in [
            (KEEPS_PAGES, e.stores.kv, "K/V pages"),
            (KEEPS_STATE, e.stores.state, "recurrent state"),
        ] {
            if e.operations.iter().any(|o| kept.contains(o)) != stated.is_some() {
                return Err(bad(
                    e,
                    &format!(
                        "an entry's stated store of {what} disagrees with the operations it lists"
                    ),
                ));
            }
        }
        if e.capability != Capability::None && e.device == Device::Cpu {
            return Err(bad(e, "an entry on the CPU states a device capability"));
        }
        match e.weights {
            WeightAccept::Dense(types) | WeightAccept::DenseCheckedAtLoad { types, .. }
                if types.is_empty() =>
            {
                return Err(bad(e, "an entry accepts an empty list of element types"));
            }
            WeightAccept::AffineOneOf([]) => {
                return Err(bad(e, "an entry accepts an empty list of affine formats"));
            }
            WeightAccept::DenseCheckedAtLoad { check: "", .. } => {
                return Err(bad(e, "an entry's check at load names no check"));
            }
            _ => {}
        }
        match (e.weights.reads_quantized(), e.form) {
            (true, None) => {
                return Err(bad(
                    e,
                    "an entry reads quantized weights and states no dequantization form (K-LIN-6)",
                ))
            }
            (false, Some(form)) => {
                return Err(OmError::Refused(format!(
                    "intel.kernel.registry: an entry states a dequantization form and reads no \
                     quantized weights (variant={}, form={form})",
                    e.variant
                )))
            }
            _ => {}
        }
        if let Family::EqualTo { variant, evidence } = e.family {
            if variant == e.variant {
                return Err(bad(
                    e,
                    "an entry's family is stated equal to its own variant",
                ));
            }
            if evidence.is_empty() {
                return Err(bad(e, "an entry's family names no evidence"));
            }
            let own: Vec<&Entry> = registry
                .iter()
                .filter(|r| r.variant == variant && r.family == Family::Own)
                .collect();
            if own.is_empty() {
                return Err(bad(
                    e,
                    "an entry's family names a variant no entry registers as a family of its own",
                ));
            }
            // Forms change bits: a quantized entry is bit-equal only to a
            // family whose quantized entries have its form.
            if let Some(form) = e.form {
                let theirs = own.iter().find_map(|r| r.form);
                if theirs != Some(form) {
                    return Err(OmError::Refused(format!(
                        "intel.kernel.registry: an entry's family names a variant of another \
                         dequantization form, and forms change bits (variant={}, form={form}, \
                         family={variant}, family_form={})",
                        e.variant,
                        theirs.map_or("none", DequantForm::name)
                    )));
                }
            }
        }
        for (k, c) in e.costs.iter().enumerate() {
            if c.ledger.is_empty() {
                return Err(bad(e, "a cost names no ledger row"));
            }
            if !e.phases.contains(&c.phase) {
                return Err(bad(
                    e,
                    "a cost is measured in a phase the entry does not run in",
                ));
            }
            if c.rows.min < e.rows.min
                || c.rows.max > e.rows.max
                || c.context.min < e.context.min
                || c.context.max > e.context.max
            {
                return Err(bad(e, "a cost is measured outside the entry's own spans"));
            }
            let twice = e.costs[..k].iter().any(|o| {
                o.class == c.class
                    && o.phase == c.phase
                    && rows_overlap(o.rows, c.rows)
                    && contexts_overlap(o.context, c.context)
            });
            if twice {
                return Err(bad(
                    e,
                    "two cost rows of one substrate class and phase overlap",
                ));
            }
        }
        for other in registry[..i].iter().filter(|o| o.variant == e.variant) {
            if other.family != e.family {
                return Err(bad(e, "two entries of one variant state two families"));
            }
            if other.form.is_some() && e.form.is_some() && other.form != e.form {
                return Err(bad(
                    e,
                    "two entries of one variant state two dequantization forms",
                ));
            }
            // Entries on two devices never tie: `fit` keeps only the
            // machine's own device.
            let overlap = other.device == e.device
                && other.operations.iter().any(|o| e.operations.contains(o))
                && other.phases.iter().any(|p| e.phases.contains(p))
                && rows_overlap(other.rows, e.rows)
                && contexts_overlap(other.context, e.context);
            if overlap {
                return Err(bad(e, "two entries of one variant overlap"));
            }
        }
    }
    Ok(())
}

/// Operations that read and write K/V pages.
const KEEPS_PAGES: &[Operation] = &[Operation::AttentionPaged, Operation::AttentionSliding];
/// Operations that read and write recurrent state.
const KEEPS_STATE: &[Operation] = &[Operation::GatedDeltaUpdate, Operation::Mamba2Update];

/// Operations only a layer needs, never the model as a whole.
const fn layer_only(o: Operation) -> bool {
    matches!(
        o,
        Operation::Position
            | Operation::AttentionPaged
            | Operation::AttentionSliding
            | Operation::GatedDeltaUpdate
            | Operation::Mamba2Update
            | Operation::MoeRoute
            | Operation::MoeExperts
            | Operation::Activation
    )
}

// ---------------------------------------------------------------- coverage

/// How the model facts say the weights `operation` reads are stored, per
/// kind of tensor (the facts carry no single answer for a checkpoint).
///
/// - An operation that reads no weights: not applicable.
/// - The weight matrices (embedding table, projections, router, experts,
///   output head): the checkpoint's stated format. `Dense` is discovery's
///   reading of every tensor of two or more dimensions; `Affine` is its
///   reading of every module that has quantization scales.
/// - A normalisation's weights: not stated. They are vectors; discovery
///   reads the element type of tensors of two or more dimensions and of
///   quantization scales and biases only, and an affine checkpoint keeps
///   them unquantized in a type no fact carries. Until discovery states it
///   (`H-DISCOVER-01`), a format is not assumed for it: only an entry whose
///   executor checks the format at load
///   ([`WeightAccept::checked_at_load`], read by [`Entry::fit`])
///   is chosen for a normalisation, today `MlxRmsNorm`.
pub fn stored_as(operation: Operation, numerics: &ModelNumerics) -> Fact<WeightFormat> {
    match operation {
        Operation::Position
        | Operation::AttentionPaged
        | Operation::AttentionSliding
        | Operation::GatedDeltaUpdate
        | Operation::Mamba2Update
        | Operation::Activation
        | Operation::Sample => Fact::NotApplicable,
        Operation::Norm => Fact::Unknown,
        Operation::Embed
        | Operation::Linear
        | Operation::MoeRoute
        | Operation::MoeExperts
        | Operation::Head => numerics.weights,
    }
}

/// One operation a model needs, and the layers that need it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Need {
    pub operation: Operation,
    /// Layers that need it, ascending. Empty for an operation only the
    /// model as a whole needs.
    pub layers: Vec<u16>,
    /// The kinds of those layers.
    pub kinds: KindSet,
    /// The model as a whole needs it once more (the embedding, the final
    /// normalisation, the output head).
    pub model_level: bool,
    /// How the weights it reads are stored, as far as the facts state it
    /// ([`stored_as`]).
    pub weights: Fact<WeightFormat>,
}

/// Why a model's needs cannot be read off its facts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeedsRefusal {
    /// A launch names a layer in 16 bits and the model has more layers.
    TooManyLayers { layer: usize },
    /// An attention layer does not state its position scheme, so whether it
    /// needs the position transform is not known.
    PositionNotStated { layer: u16 },
}

impl NeedsRefusal {
    /// The hole behind the refusal, when there is one.
    pub const fn hole(&self) -> Option<HoleId> {
        match self {
            NeedsRefusal::TooManyLayers { .. } => None,
            NeedsRefusal::PositionNotStated { .. } => Some(HoleId::Discover01),
        }
    }
}

impl fmt::Display for NeedsRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NeedsRefusal::TooManyLayers { layer } => write!(
                f,
                "intel.kernel.needs: the model has more layers than a launch can name \
                 (layer={layer}, max={})",
                u16::MAX
            ),
            NeedsRefusal::PositionNotStated { layer } => write!(
                f,
                "intel.kernel.needs: layer {layer} does not state its position scheme, so \
                 whether it needs the position transform is not known ({})",
                HoleId::Discover01
            ),
        }
    }
}

/// The operations a model's forward pass needs (K-R7), in
/// `Operation::ALL` order, each with the format its weights are stored in.
///
/// DESIGNED decomposition, at the registry's grain: the embedding, a final
/// normalisation, the output head and the choice of the next token for the
/// model; per layer a normalisation, the mixer's projections (`linear`) with
/// its mixer operation, the position transform when the layer's scheme is
/// rotary, and the feed-forward part (`linear` and its activation when
/// dense; router, experts and activation when sparse).
///
/// Refuses an attention layer whose position scheme is not stated: whether
/// the layer needs the position transform cannot be read off it.
pub fn needs(model: &ModelFacts) -> Result<Vec<Need>, NeedsRefusal> {
    let mut layers: BTreeMap<Operation, (Vec<u16>, KindSet)> = BTreeMap::new();
    for (i, l) in model.layers.iter().enumerate() {
        let index = u16::try_from(i).map_err(|_| NeedsRefusal::TooManyLayers { layer: i })?;
        let mut ops: Vec<Operation> = vec![Operation::Norm];
        match l.kind {
            LayerKind::FullAttention | LayerKind::SlidingAttention => {
                ops.push(Operation::Linear);
                match l.position {
                    Fact::Known(PositionFacts::Rope(_)) => ops.push(Operation::Position),
                    Fact::Known(PositionFacts::None) => {}
                    Fact::Unknown | Fact::NotApplicable => {
                        return Err(NeedsRefusal::PositionNotStated { layer: index });
                    }
                }
                ops.push(if l.kind == LayerKind::FullAttention {
                    Operation::AttentionPaged
                } else {
                    Operation::AttentionSliding
                });
            }
            LayerKind::GatedDelta => ops.extend([Operation::Linear, Operation::GatedDeltaUpdate]),
            LayerKind::Mamba2 => ops.extend([Operation::Linear, Operation::Mamba2Update]),
            LayerKind::MlpOnly => {}
        }
        match l.ffn {
            FfnKind::None => {}
            FfnKind::Dense => ops.extend([Operation::Linear, Operation::Activation]),
            FfnKind::Moe => ops.extend([
                Operation::MoeRoute,
                Operation::MoeExperts,
                Operation::Activation,
            ]),
        }
        for o in ops {
            let (list, kinds) = layers.entry(o).or_insert((Vec::new(), KindSet::NONE));
            if list.last() != Some(&index) {
                list.push(index);
            }
            *kinds = kinds.with(l.kind);
        }
    }
    let model_level = [
        Operation::Embed,
        Operation::Norm,
        Operation::Head,
        Operation::Sample,
    ];
    let mut out = Vec::new();
    for o in Operation::ALL {
        let at_model = model_level.contains(o);
        let weights = stored_as(*o, &model.numerics);
        match layers.remove(o) {
            Some((layers, kinds)) => out.push(Need {
                operation: *o,
                layers,
                kinds,
                model_level: at_model,
                weights,
            }),
            // No layer needs it, and the model as a whole does.
            None if at_model => out.push(Need {
                operation: *o,
                layers: Vec::new(),
                kinds: KindSet::NONE,
                model_level: true,
                weights,
            }),
            None => {}
        }
    }
    Ok(out)
}

/// One row of a model's coverage in one band.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Covered<'r> {
    pub need: Need,
    pub answer: Result<&'r Entry, NoVariant>,
}

/// For each need, the entry chosen in `band` or why there is none (K-R7).
pub fn coverage<'r>(
    registry: &Registry<'r>,
    machine: &Machine<'_>,
    needs: &[Need],
    purpose: Purpose,
    band: Band,
) -> Vec<Covered<'r>> {
    needs
        .iter()
        .map(|need| {
            let ask = Ask {
                operation: need.operation,
                band,
                purpose,
                layer_kinds: need.kinds,
                weights: need.weights,
            };
            Covered {
                need: need.clone(),
                answer: select(registry, machine, &ask),
            }
        })
        .collect()
}

/// The entry bound to every need in `band`, or the first need, in the order
/// given, that has none. The refusal is the typed one: it keeps the band,
/// the entries set aside and the hole ([`NoVariant::hole`]); a caller that
/// must answer with an `OmError` makes `OmError::hole` of that id at its
/// own edge.
pub fn bind<'r>(
    registry: &Registry<'r>,
    machine: &Machine<'_>,
    needs: &[Need],
    purpose: Purpose,
    band: Band,
) -> Result<Vec<(Operation, &'r Entry)>, NoVariant> {
    coverage(registry, machine, needs, purpose, band)
        .into_iter()
        .map(|c| c.answer.map(|entry| (c.need.operation, entry)))
        .collect()
}

/// Every band of `phase` whose row range meets `rows` and whose context
/// octave meets `context`, each once, by ascending rows then context. A
/// server binds these at attach: the bands its steps can fall in.
pub fn bands_within(phase: Phase, rows: RowSpan, context: ContextSpan) -> Vec<Band> {
    // The cuts of both layouts are at powers of two (and every row count up
    // to 32), so the ends of the spans and the values at and above each power
    // of two inside them meet every band the spans meet.
    let cuts = |min: u32, max: u32, exact: u32| {
        let mut v = vec![min, max];
        v.extend(min..=max.min(exact));
        for k in 0..32 {
            let p = 1u32 << k;
            for q in [p, p.saturating_add(1)] {
                if min <= q && q <= max {
                    v.push(q);
                }
            }
        }
        v.sort_unstable();
        v.dedup();
        v
    };
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    for r in cuts(rows.min.max(1), rows.max, 32) {
        for c in cuts(context.min, context.max, 1) {
            if let Ok(band) = Band::of(phase, r, c) {
                if seen.insert(band.id()) {
                    out.push(band);
                }
            }
        }
    }
    out
}

/// For each band, the entry bound for each operation, as [`bind_bands`]
/// gives them.
pub type BoundBands<'r> = Vec<(Band, Vec<(Operation, &'r Entry)>)>;

/// The element types the bound entries keep K/V pages and recurrent state in
/// (rule AI-K3), checked against the type `model` states.
///
/// Refuses two bound entries that keep one pool in two types, and a stated
/// type of which a bound store does not hold every value. A model that states
/// no type is not compared.
pub fn bound_storage(model: &ModelFacts, bound: &BoundBands<'_>) -> Result<Storage, OmError> {
    let one = |what: &str, of: fn(&Storage) -> Option<Dtype>| -> Result<Option<Dtype>, OmError> {
        let mut found: Option<(Dtype, KernelVariant)> = None;
        for (_, entry) in bound.iter().flat_map(|(_, chosen)| chosen) {
            let Some(kept) = of(&entry.stores) else {
                continue;
            };
            match found {
                None => found = Some((kept, entry.variant)),
                Some((first, by)) if first != kept => {
                    return Err(OmError::Refused(format!(
                        "intel.kernels: {}: two bound kernels store the {what} in two element \
                         types ({by}={}, {}={})",
                        RuleId::K3,
                        first.name(),
                        entry.variant,
                        kept.name()
                    )))
                }
                Some(_) => {}
            }
        }
        let kept = found.map(|(t, _)| t);
        if let (Some(store), Some(stated)) = (kept, model.dtype) {
            // Float32 holds every value of the two 16-bit types; neither of
            // those holds the other's or float32's.
            if store != stated && store != Dtype::F32 {
                return Err(OmError::Refused(format!(
                    "intel.kernels: {}: the model states {stated} (dtype) and the bound kernels \
                     store its {what} in {}, which does not hold every {stated} value",
                    RuleId::K3,
                    store.name(),
                    stated = stated.name()
                )));
            }
        }
        Ok(kept)
    };
    Ok(Storage {
        kv: one("K/V pages", |s| s.kv)?,
        state: one("recurrent state", |s| s.state)?,
    })
}

/// The entries bound in each of `bands`, in the order given, each as
/// [`bind`] gives it; or the first band, in that order, with a need that
/// has none (K-R6). What a server binds at attach for every band it can
/// step in.
pub fn bind_bands<'r>(
    registry: &Registry<'r>,
    machine: &Machine<'_>,
    needs: &[Need],
    purpose: Purpose,
    bands: &[Band],
) -> Result<BoundBands<'r>, NoVariant> {
    bands
        .iter()
        .map(|band| Ok((*band, bind(registry, machine, needs, purpose, *band)?)))
        .collect()
}

#[cfg(test)]
mod claims;

#[cfg(test)]
mod tests {
    use super::*;
    use om_engine_ir::substrate::Backends;

    /// The cloud host of ledger row R-001.
    fn linux() -> Substrate {
        Substrate {
            os: Os::Linux,
            arch: Arch::X86_64,
            logical_cores: 4,
            perf_cores: None,
            memory_bytes: 16 << 30,
            page_bytes: 4096,
            backends: Backends::of(&[Backend::Reference]),
            cpu_name: None,
        }
    }

    fn on(substrate: &Substrate) -> Machine<'_> {
        Machine {
            substrate,
            accelerator: None,
        }
    }

    fn ask(operation: Operation, phase: Phase, rows: u32, context: u32) -> Ask {
        Ask {
            operation,
            band: Band::of(phase, rows, context).unwrap(),
            purpose: Purpose::Verify,
            layer_kinds: KindSet::NONE,
            weights: Fact::Unknown,
        }
    }

    fn shipped() -> Registry<'static> {
        Registry::shipped().unwrap()
    }

    /// The real reference attention, for the tests that are about it.
    const ATTN: &Entry = &VARIANTS[0];

    // ---------------------------------------------------------- stand-ins
    //
    // NO BUILD SHIPS what follows. `STAND` is an entry made for the tests of
    // the rule: it describes no kernel, holds no parity receipt and was
    // measured by nobody, and each of its strings says so, so that a refusal
    // printed from it cannot be read as a claim about ledger rows R-001 or
    // R-003. It borrows a variant id because the ids are a closed set of the
    // kernels in `native/`; where a test needs a second variant it borrows
    // the other id. The costs are inputs to the ranking rule.

    const NO_PARITY_RUN: &str = "none: a test stand-in, no parity run";
    const NO_TEST: &str = "none: a test stand-in, shown by no test";
    const NOBODY: &str = "none: an input to the ranking test, measured by nobody";

    const STAND: Entry = Entry {
        variant: KernelVariant::ReferenceAttention,
        family: Family::Own,
        class: KernelClass::Oracle,
        backend: Backend::Reference,
        device: Device::Cpu,
        capability: Capability::None,
        operations: &[Operation::AttentionPaged, Operation::AttentionSliding],
        layer_kinds: KindSet::of(&[LayerKind::FullAttention, LayerKind::SlidingAttention]),
        phases: &[Phase::PrefillChunk, Phase::Decode],
        rows: RowSpan::ANY,
        context: ContextSpan::ANY,
        weights: WeightAccept::ReadsNone,
        form: None,
        element: Dtype::F32,
        stores: Storage {
            kv: Some(Dtype::F32),
            state: None,
        },
        row_invariance: RowInvariance::Proven { evidence: NO_TEST },
        certified: &[(LINUX_X86_64, NO_PARITY_RUN), (MACOS_ARM64, NO_PARITY_RUN)],
        costs: &[],
    };

    const SMALL: RowSpan = RowSpan { min: 1, max: 32 };

    const fn cost(phase: Phase, rows: RowSpan, ns_per_row: u64, bytes_per_row: u64) -> Cost {
        Cost {
            class: LINUX_X86_64,
            phase,
            rows,
            context: ContextSpan::ANY,
            ns_per_row,
            bytes_per_row,
            ledger: NOBODY,
        }
    }

    fn narrowed(rows: RowSpan, context: ContextSpan) -> Entry {
        Entry {
            rows,
            context,
            ..STAND
        }
    }

    /// Two stand-ins that both fit paged attention on rows 1..=32: one for
    /// all rows and one, under the other id, for small passes.
    fn two(wide: &'static [Cost], small: &'static [Cost]) -> [Entry; 2] {
        [
            Entry {
                costs: wide,
                ..STAND
            },
            Entry {
                variant: KernelVariant::ReferencePosition,
                operations: &[Operation::AttentionPaged],
                rows: SMALL,
                costs: small,
                ..STAND
            },
        ]
    }

    fn chosen(entries: &[Entry], s: &Substrate, a: &Ask) -> Result<KernelVariant, NoVariant> {
        select(&Registry::new(entries).unwrap(), &on(s), a).map(|e| e.variant)
    }

    // ------------------------------------------------- the shipped registry

    #[test]
    fn the_shipped_registry_is_well_formed_and_holds_the_references_and_the_served_mlx_kernels() {
        check(VARIANTS).unwrap();
        assert_eq!(shipped().entries(), VARIANTS);
        // Every variant the IR names has a row, but for the one an executor
        // setting turns on, and no row names another.
        let mut named: Vec<_> = VARIANTS.iter().map(|e| e.variant).collect();
        named.sort();
        named.dedup();
        let mut chosen_here = KernelVariant::ALL.to_vec();
        chosen_here.retain(|v| *v != KernelVariant::RtGdnOne);
        assert_eq!(named, chosen_here);
        for e in VARIANTS {
            let reference = matches!(
                e.variant,
                KernelVariant::ReferenceAttention | KernelVariant::ReferencePosition
            );
            if reference {
                assert_eq!(e.class, KernelClass::Oracle, "{}", e.variant);
                assert_eq!(e.backend, Backend::Reference, "{}", e.variant);
            } else {
                // The served MLX kernels: throughput, on Metal, certified on
                // the M1 by rows whose pin holds the entry's code. The joint
                // pass `rt_qmv_rows` exists from R-036's pin on and is
                // certified by R-036 alone (card K-LIN-3 §9), and so is a
                // verify pass, which has entries of its own; every other entry
                // ran at the pins of R-030, R-033 and R-034, which hold no
                // joint pass.
                assert_eq!(e.class, KernelClass::Throughput, "{}", e.variant);
                assert_eq!(e.backend, Backend::Mlx, "{}", e.variant);
                assert_eq!(e.device, Device::Accelerator(AcceleratorKind::Metal));
                let verify = e.phases == [Phase::Verify];
                assert_eq!(e.phases.contains(&Phase::Verify), verify, "{}", e.variant);
                let rows: Vec<&str> = e.certified.iter().map(|(_, r)| *r).collect();
                assert!(e.certified.iter().all(|(c, _)| *c == MACOS_ARM64));
                if verify || e.variant == KernelVariant::RtQmvRows {
                    assert_eq!(rows, ["R-036"], "{}", e.variant);
                } else {
                    assert!(
                        !rows.is_empty()
                            && rows.iter().all(|r| ["R-030", "R-033", "R-034"].contains(r)),
                        "{}: {rows:?}",
                        e.variant
                    );
                }
                // No row-invariance or family evidence of a served entry
                // cites R-030's gate 7: it ran two sequences as two passes.
                if let RowInvariance::Proven { evidence } = e.row_invariance {
                    assert!(!evidence.contains("gate 7"), "{}", e.variant);
                }
                if let Family::EqualTo { evidence, .. } = e.family {
                    assert!(!evidence.contains("gate 7"), "{}", e.variant);
                }
            }
            // A quantized reader states its form; nothing else does.
            assert_eq!(
                e.form.is_some(),
                e.weights.reads_quantized(),
                "{}",
                e.variant
            );
        }
        // One family is stated equal to another: the rows kernel to qmv.
        for e in VARIANTS {
            let expected = if e.variant == KernelVariant::RtQmvRows {
                KernelVariant::MlxQmv
            } else {
                e.variant
            };
            assert_eq!(e.family_name(), expected, "{}", e.variant);
        }
        // No cost is in the ledger, so none is recorded: every one is the
        // calibration hole.
        assert!(VARIANTS.iter().all(|e| e.costs.is_empty()));
        let band = Band::of(Phase::Decode, 1, 100).unwrap();
        assert!(VARIANTS
            .iter()
            .all(|e| e.cost_or_hole(MACOS_ARM64, band) == Err(HoleId::Calib01)));
    }

    #[test]
    fn the_reference_attention_answers_prefill_and_decode_in_every_band_probed() {
        let s = linux();
        for op in [Operation::AttentionPaged, Operation::AttentionSliding] {
            for phase in [Phase::PrefillChunk, Phase::Decode] {
                for rows in [1, 2, 16, 32, 33, 512, 4096] {
                    for ctx in [0, 1, 16, 8192, 32768, 262_144] {
                        let got = select(&shipped(), &on(&s), &ask(op, phase, rows, ctx)).unwrap();
                        assert_eq!(got.variant, KernelVariant::ReferenceAttention);
                    }
                }
            }
        }
    }

    #[test]
    fn an_operation_with_no_entry_is_refused_naming_the_band_and_the_hole() {
        let s = linux();
        let e = select(
            &shipped(),
            &on(&s),
            &ask(Operation::Mamba2Update, Phase::Decode, 1, 8192),
        )
        .unwrap_err();
        assert_eq!(e.hole(), HoleId::Kernel01);
        assert_eq!(
            e.to_string(),
            "intel.kernel: no oracle variant for mamba2_update in band [decode rows=1 \
             context=4097..=8192 id=0x604d] (hole=H-KERNEL-01, registered for the operation: none)"
        );
        // The served linear kernels are there, and are not the oracle.
        let e = select(
            &shipped(),
            &on(&s),
            &ask(Operation::Linear, Phase::Decode, 1, 8192),
        )
        .unwrap_err();
        assert_eq!(e.hole(), HoleId::Kernel01);
        assert_eq!(
            e.to_string(),
            "intel.kernel: no oracle variant for linear in band [decode rows=1 \
             context=4097..=8192 id=0x604d] (hole=H-KERNEL-01, mlx-qmv: it is of class \
             throughput, and the purpose needs class oracle; mlx-qmm: it is of class throughput, \
             and the purpose needs class oracle; rt-qmv-rows: it is of class throughput, and the \
             purpose needs class oracle; mlx-qmatmul-dispatch: it is of class throughput, and the \
             purpose needs class oracle)"
        );
    }

    #[test]
    fn a_verify_pass_is_refused_because_the_oracle_runs_no_drafts() {
        let s = linux();
        let e = select(
            &shipped(),
            &on(&s),
            &ask(Operation::AttentionPaged, Phase::Verify, 2, 100),
        )
        .unwrap_err();
        let text = e.to_string();
        assert!(
            text.starts_with(
                "intel.kernel: no oracle variant for attention_paged in band [verify rows=2 \
                 context=65..=128 id=0x7087] (hole=H-KERNEL-01, reference-attention: it does not \
                 run in the verify phase; "
            ),
            "{text}"
        );
        assert_eq!(
            e.set_aside[0],
            (
                KernelVariant::ReferenceAttention,
                Unfit::Phase(Phase::Verify)
            )
        );
    }

    #[test]
    fn serving_on_a_host_without_the_mlx_backend_is_refused_naming_each_entry() {
        let s = linux();
        let mut a = ask(Operation::AttentionPaged, Phase::Decode, 1, 100);
        a.purpose = Purpose::Serve;
        let e = select(&shipped(), &on(&s), &a).unwrap_err();
        assert_eq!(
            e.to_string(),
            "intel.kernel: no throughput variant for attention_paged in band [decode rows=1 \
             context=65..=128 id=0x6047] (hole=H-KERNEL-01, reference-attention: it is of class \
             oracle, and the purpose needs class throughput; mlx-sdpa: backend mlx is not \
             compiled into this build; rt-paged-sdpa: backend mlx is not compiled into this \
             build)"
        );
    }

    #[test]
    fn each_machine_condition_is_refused_by_its_own_name() {
        let a = ask(Operation::AttentionPaged, Phase::Decode, 1, 100);
        // The backend is not in the build.
        let mut s = linux();
        s.backends = Backends::of(&[Backend::Mlx]);
        assert_eq!(
            ATTN.fit(&on(&s), &a),
            Err(Unfit::BackendNotCompiled(Backend::Reference))
        );
        // No parity receipt for Linux on arm64: the parity script never ran there.
        let mut s = linux();
        s.arch = Arch::Arm64;
        let class = SubstrateClass::of(&s);
        assert_eq!(ATTN.fit(&on(&s), &a), Err(Unfit::NotCertified(class)));
        assert_eq!(
            Unfit::NotCertified(class).to_string(),
            "it holds no parity receipt for substrate class linux/arm64"
        );
    }

    // --------------------------------------------------- the rule's conditions

    #[test]
    fn an_entry_serves_a_band_only_when_its_spans_hold_all_of_it() {
        let s = linux();
        let reg = [narrowed(
            RowSpan { min: 1, max: 48 },
            ContextSpan {
                min: 0,
                max: 10_000,
            },
        )];
        let reg = Registry::new(&reg).unwrap();
        let op = Operation::AttentionPaged;
        // Rows 33..=64 is one band; serving up to 48 does not hold it, so
        // 40 rows is refused although 40 <= 48: two requests in one band
        // must get one answer.
        assert!(select(&reg, &on(&s), &ask(op, Phase::PrefillChunk, 32, 100)).is_ok());
        let e = select(&reg, &on(&s), &ask(op, Phase::PrefillChunk, 40, 100)).unwrap_err();
        assert_eq!(
            e.set_aside,
            vec![(
                KernelVariant::ReferenceAttention,
                Unfit::Rows {
                    serves: RowSpan { min: 1, max: 48 }
                }
            )]
        );
        // The same for the context octave 8193..=16384.
        assert!(select(&reg, &on(&s), &ask(op, Phase::Decode, 1, 8192)).is_ok());
        let e = select(&reg, &on(&s), &ask(op, Phase::Decode, 1, 9000)).unwrap_err();
        assert_eq!(
            e.set_aside[0].1,
            Unfit::Context {
                serves: ContextSpan {
                    min: 0,
                    max: 10_000
                }
            }
        );
    }

    #[test]
    fn an_entry_not_shown_row_invariant_serves_prefill_and_wide_decode_only() {
        let s = linux();
        let reg = [Entry {
            phases: Phase::ALL,
            row_invariance: RowInvariance::NotShown,
            ..STAND
        }];
        let op = Operation::AttentionPaged;
        for rows in [1, 2, 32] {
            let e = chosen(&reg, &s, &ask(op, Phase::Decode, rows, 100)).unwrap_err();
            assert_eq!(e.set_aside[0].1, Unfit::NotRowInvariant);
        }
        // K-R2 binds decode up to 32 rows and no prefill band.
        assert!(chosen(&reg, &s, &ask(op, Phase::Decode, 33, 100)).is_ok());
        assert!(chosen(&reg, &s, &ask(op, Phase::PrefillChunk, 1, 100)).is_ok());
        // A verify pass stands for one-row decode steps, so it is refused at
        // every width, above 32 rows as below.
        for rows in [2, 32, 33, 34, 64, 600] {
            let e = chosen(&reg, &s, &ask(op, Phase::Verify, rows, 100)).unwrap_err();
            assert_eq!(e.set_aside[0].1, Unfit::NotRowInvariant, "rows={rows}");
            assert_eq!(e.hole(), HoleId::Kernel01);
        }
        assert_eq!(
            Unfit::NotRowInvariant.to_string(),
            "it is not shown to be row-invariant, which a decode pass of at most 32 rows and \
             every verify pass require (K-R2)"
        );
        // The same entry shown row-invariant serves them.
        let proven = [Entry {
            phases: Phase::ALL,
            ..STAND
        }];
        for rows in [2, 34, 600] {
            assert!(chosen(&proven, &s, &ask(op, Phase::Verify, rows, 100)).is_ok());
        }
    }

    #[test]
    fn an_accelerator_entry_needs_the_device_in_the_hardware_record() {
        use om_engine_ir::substrate::AcceleratorKind;
        let s = linux();
        let reg = [Entry {
            device: Device::Accelerator(AcceleratorKind::Metal),
            ..STAND
        }];
        let reg = Registry::new(&reg).unwrap();
        let a = ask(Operation::AttentionPaged, Phase::Decode, 1, 100);
        let e = select(&reg, &on(&s), &a).unwrap_err();
        assert_eq!(
            e.set_aside[0].1.to_string(),
            "it runs on device metal and the hardware record holds none"
        );
        // The record the M1 measured (ledger row R-006).
        let metal = Accelerator {
            kind: AcceleratorKind::Metal,
            unified_memory: true,
            working_set_bytes: Some(5_726_633_984),
            max_buffer_bytes: Some(4_294_967_296),
            name: None,
        };
        let with = Machine {
            substrate: &s,
            accelerator: Some(&metal),
        };
        assert!(select(&reg, &with, &a).is_ok());
    }

    /// An entry for another phase is not one the band could have had: when
    /// the entries that serve the band lack only the stated format, the hole
    /// is still discovery's. One that fails for another reason in the band
    /// makes it the kernel's.
    #[test]
    fn the_hole_counts_only_the_entries_that_serve_the_band() {
        let s = linux();
        let reads = WeightAccept::Affine {
            bits: 4,
            group_size: 64,
            scale: Dtype::Bf16,
            bias: Dtype::Bf16,
        };
        let decode = Entry {
            operations: &[Operation::Linear],
            stores: Storage::NONE,
            weights: reads,
            form: Some(DequantForm::Factored),
            ..STAND
        };
        let prefill_only = Entry {
            variant: KernelVariant::ReferencePosition,
            phases: &[Phase::PrefillChunk],
            ..decode
        };
        let a = ask(Operation::Linear, Phase::Decode, 1, 100);
        let e = chosen(&[decode, prefill_only], &s, &a).unwrap_err();
        assert_eq!(e.set_aside.len(), 2);
        assert_eq!(e.hole(), HoleId::Discover01, "{e}");
        // Only band-shape misses: no entry this band could have had.
        let e = chosen(&[prefill_only], &s, &a).unwrap_err();
        assert_eq!(e.hole(), HoleId::Kernel01, "{e}");
        // An entry for another context or other rows is not in band either
        // (each clause of the rule, so dropping one is seen).
        let short_context = Entry {
            variant: KernelVariant::ReferencePosition,
            context: ContextSpan { min: 0, max: 8 },
            ..decode
        };
        let wide_only = Entry {
            variant: KernelVariant::ReferencePosition,
            rows: RowSpan {
                min: 2,
                max: u32::MAX,
            },
            ..decode
        };
        for other in [short_context, wide_only] {
            let e = chosen(&[decode, other], &s, &a).unwrap_err();
            assert!(
                e.set_aside
                    .iter()
                    .any(|(_, why)| matches!(why, Unfit::Context { .. } | Unfit::Rows { .. })),
                "{e}"
            );
            assert_eq!(e.hole(), HoleId::Discover01, "{e}");
        }
        // An entry on a device this machine does not have says nothing about
        // what is missing here, unless every entry in the band is one.
        let elsewhere = Entry {
            variant: KernelVariant::ReferencePosition,
            device: Device::Accelerator(AcceleratorKind::Metal),
            ..decode
        };
        let e = chosen(&[decode, elsewhere], &s, &a).unwrap_err();
        assert_eq!(e.hole(), HoleId::Discover01, "{e}");
        let e = chosen(&[elsewhere], &s, &a).unwrap_err();
        assert_eq!(e.hole(), HoleId::Kernel01, "{e}");
        // An in-band entry unfit for another reason is the kernel's hole.
        let oracle_only = Entry {
            variant: KernelVariant::ReferencePosition,
            class: KernelClass::Throughput,
            ..decode
        };
        let e = chosen(&[decode, oracle_only], &s, &a).unwrap_err();
        assert_eq!(e.hole(), HoleId::Kernel01, "{e}");
    }

    #[test]
    fn a_weight_reading_operation_needs_a_stated_format_the_entry_reads_exactly() {
        let s = linux();
        let reg = [Entry {
            operations: &[Operation::Linear],
            stores: Storage::NONE,
            weights: WeightAccept::Affine {
                bits: 8,
                group_size: 64,
                scale: Dtype::F16,
                bias: Dtype::F16,
            },
            form: Some(DequantForm::Factored),
            ..STAND
        }];
        let mut a = ask(Operation::Linear, Phase::Decode, 1, 100);
        // No format stated: the entry is there, and the fact is what is
        // missing, so the hole is discovery's and not the kernel's.
        let e = chosen(&reg, &s, &a).unwrap_err();
        assert_eq!(e.set_aside[0].1, Unfit::WeightsUnknown);
        assert_eq!(e.hole(), HoleId::Discover01);
        assert_eq!(
            e.to_string(),
            "intel.kernel: no oracle variant for linear in band [decode rows=1 context=65..=128 \
             id=0x6047] (hole=H-DISCOVER-01, reference-attention: the model facts state no \
             format for the weights this operation reads (H-DISCOVER-01))"
        );
        a.weights = Fact::NotApplicable;
        assert_eq!(
            chosen(&reg, &s, &a).unwrap_err().set_aside[0].1,
            Unfit::WeightsUnknown
        );
        let stored = |bits, group_size, scale, bias| {
            Fact::Known(WeightFormat::Affine {
                bits,
                group_size,
                scale,
                bias,
            })
        };
        // Each part of the format is the entry's or the entry does not read it.
        for other in [
            stored(4, 64, Dtype::F16, Dtype::F16),
            stored(8, 32, Dtype::F16, Dtype::F16),
            stored(8, 64, Dtype::F32, Dtype::F16),
            stored(8, 64, Dtype::F16, Dtype::F32),
            Fact::Known(WeightFormat::Dense(Dtype::F16)),
        ] {
            a.weights = other;
            let e = chosen(&reg, &s, &a).unwrap_err();
            assert_eq!(e.set_aside[0].1, Unfit::Weights, "{other:?}");
            assert_eq!(e.hole(), HoleId::Kernel01);
        }
        a.weights = stored(8, 64, Dtype::F16, Dtype::F16);
        assert!(chosen(&reg, &s, &a).is_ok());
    }

    // ------------------------------------------------------------- ranking

    #[test]
    fn several_fits_are_ranked_by_measured_cost_and_never_by_position() {
        let s = linux();
        let a = ask(Operation::AttentionPaged, Phase::Decode, 8, 100);
        static WIDE_SLOW: [Cost; 1] = [cost(Phase::Decode, RowSpan::ANY, 900, 10)];
        static SMALL_FAST: [Cost; 1] = [cost(Phase::Decode, SMALL, 400, 10)];
        let reg = two(&WIDE_SLOW, &SMALL_FAST);
        assert_eq!(chosen(&reg, &s, &a), Ok(KernelVariant::ReferencePosition));
        // Outside the small entry's rows only the wide one fits: no ranking,
        // so no cost is asked for (the wide one has none for prefill).
        let wide = ask(Operation::AttentionPaged, Phase::PrefillChunk, 100, 100);
        assert_eq!(
            chosen(&reg, &s, &wide),
            Ok(KernelVariant::ReferenceAttention)
        );
        // Time decides before bytes: the faster entry wins although it reads
        // more.
        static FAST_HEAVY: [Cost; 1] = [cost(Phase::Decode, SMALL, 400, 500)];
        assert_eq!(
            chosen(&two(&WIDE_SLOW, &FAST_HEAVY), &s, &a),
            Ok(KernelVariant::ReferencePosition)
        );
        // Equal time: fewer bytes wins.
        static T900_B5: [Cost; 1] = [cost(Phase::Decode, SMALL, 900, 5)];
        assert_eq!(
            chosen(&two(&WIDE_SLOW, &T900_B5), &s, &a),
            Ok(KernelVariant::ReferencePosition)
        );
        static T900_B20: [Cost; 1] = [cost(Phase::Decode, SMALL, 900, 20)];
        assert_eq!(
            chosen(&two(&WIDE_SLOW, &T900_B20), &s, &a),
            Ok(KernelVariant::ReferenceAttention)
        );
    }

    #[test]
    fn equal_cost_tie_is_refused_with_calibration_hole_in_any_order() {
        // A tie on both measured time and bytes per row is not a win: both
        // registry orders refuse with H-CALIB-01 and name the tied variants.
        let s = linux();
        let a = ask(Operation::AttentionPaged, Phase::Decode, 8, 100);
        static WIDE: [Cost; 1] = [cost(Phase::Decode, RowSpan::ANY, 900, 10)];
        static SAME: [Cost; 1] = [cost(Phase::Decode, SMALL, 900, 10)];
        let [attention, position] = two(&WIDE, &SAME);
        assert!(attention.variant.id() < position.variant.id());
        let first = chosen(&[attention, position], &s, &a).unwrap_err();
        let second = chosen(&[position, attention], &s, &a).unwrap_err();
        assert_eq!(first, second);
        assert_eq!(first.hole(), HoleId::Calib01);
        assert_eq!(
            first.tied,
            vec![
                KernelVariant::ReferenceAttention,
                KernelVariant::ReferencePosition
            ]
        );
        assert_eq!(
            first.to_string(),
            "intel.kernel: several oracle variants fit attention_paged in band [decode rows=8 \
             context=65..=128 id=0x6207] and tied on measured cost (hole=H-CALIB-01, \
             class=linux/x86_64, tied: reference-attention, reference-position)"
        );
    }

    #[test]
    fn a_cost_ranks_only_the_phase_it_was_measured_in() {
        let s = linux();
        // Both measured in prefill chunks, over rows and contexts that hold
        // the decode band too.
        static WIDE: [Cost; 1] = [cost(Phase::PrefillChunk, RowSpan::ANY, 900, 10)];
        static SMALL_FAST: [Cost; 1] = [cost(Phase::PrefillChunk, SMALL, 400, 10)];
        let reg = two(&WIDE, &SMALL_FAST);
        let prefill = ask(Operation::AttentionPaged, Phase::PrefillChunk, 8, 100);
        assert_eq!(
            chosen(&reg, &s, &prefill),
            Ok(KernelVariant::ReferencePosition)
        );
        // In decode neither has a cost: the prefill figures decide nothing.
        let decode = ask(Operation::AttentionPaged, Phase::Decode, 8, 100);
        let e = chosen(&reg, &s, &decode).unwrap_err();
        assert_eq!(e.hole(), HoleId::Calib01);
        assert_eq!(
            e.unranked,
            vec![
                KernelVariant::ReferenceAttention,
                KernelVariant::ReferencePosition
            ]
        );
        // One of the two measured in decode is still not a ranking.
        static SMALL_DECODE: [Cost; 1] = [cost(Phase::Decode, SMALL, 400, 10)];
        let e = chosen(&two(&WIDE, &SMALL_DECODE), &s, &decode).unwrap_err();
        assert_eq!(e.unranked, vec![KernelVariant::ReferenceAttention]);
        assert_eq!(
            SMALL_DECODE[0].phase,
            Phase::Decode,
            "the cost row carries its phase"
        );
    }

    #[test]
    fn a_cost_ranks_only_the_rows_and_contexts_its_spans_hold() {
        let s = linux();
        static WIDE: [Cost; 1] = [cost(Phase::Decode, RowSpan::ANY, 900, 10)];
        // Cost covers rows 1..=4 only; asking at 8 rows must treat it as unranked.
        static TINY_ROWS: [Cost; 1] = [cost(Phase::Decode, RowSpan { min: 1, max: 4 }, 100, 1)];
        let e = chosen(
            &two(&WIDE, &TINY_ROWS),
            &s,
            &ask(Operation::AttentionPaged, Phase::Decode, 8, 100),
        )
        .unwrap_err();
        assert_eq!(e.hole(), HoleId::Calib01);
        assert_eq!(e.unranked, vec![KernelVariant::ReferencePosition]);
        // Cost covers context 0..=1024 only; asking at 5000 tokens must treat it as unranked.
        static SHORT_CTX: [Cost; 1] = [Cost {
            class: LINUX_X86_64,
            phase: Phase::Decode,
            rows: SMALL,
            context: ContextSpan { min: 0, max: 1024 },
            ns_per_row: 100,
            bytes_per_row: 1,
            ledger: "NO BUILD SHIPS: test stand-in short-context cost",
        }];
        let e = chosen(
            &two(&WIDE, &SHORT_CTX),
            &s,
            &ask(Operation::AttentionPaged, Phase::Decode, 8, 5000),
        )
        .unwrap_err();
        assert_eq!(e.hole(), HoleId::Calib01);
        assert_eq!(e.unranked, vec![KernelVariant::ReferencePosition]);
    }

    #[test]
    fn several_fits_with_one_unmeasured_are_refused_naming_it_and_the_calibration_hole() {
        let s = linux();
        let a = ask(Operation::AttentionPaged, Phase::Decode, 8, 100);
        static WIDE: [Cost; 1] = [cost(Phase::Decode, RowSpan::ANY, 900, 10)];
        static SMALL_COST: [Cost; 1] = [cost(Phase::Decode, SMALL, 900, 10)];
        let e = chosen(&two(&WIDE, &[]), &s, &a).unwrap_err();
        assert_eq!(e.hole(), HoleId::Calib01);
        assert_eq!(
            e.to_string(),
            "intel.kernel: several oracle variants fit attention_paged in band [decode rows=8 \
             context=65..=128 id=0x6207] and cannot be ranked (hole=H-CALIB-01, \
             class=linux/x86_64, no measured cost for: reference-position)"
        );
        // A cost measured on another substrate class is not a cost here. The
        // unranked variants are listed by id whatever the registry's order.
        let mut mac = linux();
        mac.os = Os::Macos;
        mac.arch = Arch::Arm64;
        let [attention, position] = two(&WIDE, &SMALL_COST);
        for reg in [[attention, position], [position, attention]] {
            let e = chosen(&reg, &mac, &a).unwrap_err();
            assert_eq!(
                e.unranked,
                vec![
                    KernelVariant::ReferenceAttention,
                    KernelVariant::ReferencePosition
                ],
                "{:?}",
                reg.map(|e| e.variant)
            );
            assert_eq!(
                e.to_string(),
                "intel.kernel: several oracle variants fit attention_paged in band [decode \
                 rows=8 context=65..=128 id=0x6207] and cannot be ranked (hole=H-CALIB-01, \
                 class=macos/arm64, no measured cost for: reference-attention, \
                 reference-position)"
            );
        }
    }

    /// Every ordering of `items` (Heap's algorithm).
    fn orderings<T: Clone>(items: &[T]) -> Vec<Vec<T>> {
        fn go<T: Clone>(k: usize, a: &mut Vec<T>, out: &mut Vec<Vec<T>>) {
            if k <= 1 {
                out.push(a.clone());
                return;
            }
            for i in 0..k {
                go(k - 1, a, out);
                a.swap(if k.is_multiple_of(2) { i } else { 0 }, k - 1);
            }
        }
        let mut out = Vec::new();
        go(items.len(), &mut items.to_vec(), &mut out);
        out
    }

    #[test]
    fn the_choice_does_not_depend_on_registry_order_or_on_being_asked_again() {
        let s = linux();
        static FAST: [Cost; 2] = [
            cost(Phase::PrefillChunk, SMALL, 400, 10),
            cost(Phase::Decode, SMALL, 400, 10),
        ];
        // Measured in decode only, so that the prefill bands where both fit
        // are refused for calibration and the decode bands are ranked.
        static SLOW: [Cost; 1] = [cost(Phase::Decode, RowSpan::ANY, 900, 10)];
        // Five entries that pass `check`: two ranked ones for paged
        // attention, the shipped position entry, one for sliding attention
        // that never fits a small decode pass (not row-invariant, decode
        // only) and one for sliding attention on long prefill contexts only.
        let reg = vec![
            Entry {
                operations: &[Operation::AttentionPaged],
                costs: &SLOW,
                ..STAND
            },
            Entry {
                variant: KernelVariant::ReferencePosition,
                operations: &[Operation::AttentionPaged],
                rows: SMALL,
                costs: &FAST,
                ..STAND
            },
            VARIANTS[1],
            Entry {
                operations: &[Operation::AttentionSliding],
                phases: &[Phase::Decode],
                rows: SMALL,
                row_invariance: RowInvariance::NotShown,
                ..STAND
            },
            Entry {
                operations: &[Operation::AttentionSliding],
                phases: &[Phase::PrefillChunk],
                context: ContextSpan {
                    min: 4097,
                    max: u32::MAX,
                },
                ..STAND
            },
        ];
        let mut asks = Vec::new();
        for op in Operation::ALL {
            for phase in Phase::ALL {
                for rows in [1, 8, 32, 33, 600] {
                    for ctx in [1, 100, 5000, 40_000] {
                        asks.push(ask(*op, *phase, rows, ctx));
                    }
                }
            }
        }
        let answer = |reg: &[Entry], a: &Ask| {
            select(&Registry::new(reg).unwrap(), &on(&s), a).map(|e| (e.variant, e.rows, e.context))
        };
        let first: Vec<_> = asks.iter().map(|a| answer(&reg, a)).collect();
        // Some asks are answered and some are refused, for each of the holes.
        assert!(first.iter().any(|r| r.is_ok()));
        for hole in [HoleId::Kernel01, HoleId::Calib01] {
            assert!(
                first
                    .iter()
                    .any(|r| matches!(r, Err(n) if n.hole() == hole)),
                "{hole}"
            );
        }
        let all = orderings(&reg);
        assert_eq!(all.len(), 120);
        for shuffled in &all {
            for (a, expected) in asks.iter().zip(&first) {
                assert_eq!(&answer(shuffled, a), expected, "{a:?}");
                assert_eq!(&answer(shuffled, a), expected, "asked twice: {a:?}");
            }
        }
    }

    // ------------------------------------------------------- the registry check

    fn refused(entries: &[Entry]) -> String {
        let text = check(entries).unwrap_err().to_string();
        // What `check` refuses cannot be made a registry, so it cannot reach
        // `select`: that is select's precondition, held by the type.
        assert_eq!(Registry::new(entries).unwrap_err().to_string(), text);
        text
    }

    #[test]
    fn a_list_select_would_answer_from_by_position_cannot_be_made_a_registry() {
        // The reviewer's case: one variant twice with overlapping spans and
        // nothing to rank them by. Given to an unchecked choice, the order of
        // the two would pick which entry (and so which spans) comes back.
        let small = narrowed(SMALL, ContextSpan::ANY);
        for entries in [[small, STAND], [STAND, small]] {
            assert_eq!(
                refused(&entries),
                "intel.kernel.registry: two entries of one variant overlap \
                 (variant=reference-attention)"
            );
        }
        // The same variant in two disjoint row spans is two claims, not a
        // tie: each band has one of them, in either order.
        let wide = narrowed(
            RowSpan {
                min: 33,
                max: u32::MAX,
            },
            ContextSpan::ANY,
        );
        let s = linux();
        for entries in [[small, wide], [wide, small]] {
            let reg = Registry::new(&entries).unwrap();
            let got = |rows| {
                select(
                    &reg,
                    &on(&s),
                    &ask(Operation::AttentionPaged, Phase::PrefillChunk, rows, 100),
                )
                .map(|e| e.rows)
            };
            assert_eq!(got(8), Ok(SMALL));
            assert_eq!(got(40), Ok(wide.rows));
        }
    }

    #[test]
    fn overlapping_cost_rows_of_one_class_and_phase_are_refused() {
        // The reviewer's case: [100 ns, 1000 ns] over one span. Which is the
        // cost would depend on which comes first, in either order.
        static BOTH: [Cost; 2] = [
            cost(Phase::Decode, RowSpan::ANY, 100, 10),
            cost(Phase::Decode, SMALL, 1000, 10),
        ];
        static BOTH_REVERSED: [Cost; 2] = [
            cost(Phase::Decode, SMALL, 1000, 10),
            cost(Phase::Decode, RowSpan::ANY, 100, 10),
        ];
        for costs in [&BOTH, &BOTH_REVERSED] {
            assert_eq!(
                refused(&[Entry { costs, ..STAND }]),
                "intel.kernel.registry: two cost rows of one substrate class and phase overlap \
                 (variant=reference-attention)"
            );
        }
        // Not an overlap: another phase, another class, disjoint rows, or
        // disjoint contexts.
        static PHASES: [Cost; 2] = [
            cost(Phase::Decode, RowSpan::ANY, 100, 10),
            cost(Phase::PrefillChunk, RowSpan::ANY, 1000, 10),
        ];
        static CLASSES: [Cost; 2] = [
            cost(Phase::Decode, RowSpan::ANY, 100, 10),
            Cost {
                class: MACOS_ARM64,
                ..cost(Phase::Decode, RowSpan::ANY, 1000, 10)
            },
        ];
        static ROWS: [Cost; 2] = [
            cost(Phase::Decode, SMALL, 100, 10),
            cost(
                Phase::Decode,
                RowSpan {
                    min: 33,
                    max: u32::MAX,
                },
                1000,
                10,
            ),
        ];
        static CONTEXTS: [Cost; 2] = [
            Cost {
                context: ContextSpan { min: 0, max: 4096 },
                ..cost(Phase::Decode, RowSpan::ANY, 100, 10)
            },
            Cost {
                context: ContextSpan {
                    min: 4097,
                    max: u32::MAX,
                },
                ..cost(Phase::Decode, RowSpan::ANY, 1000, 10)
            },
        ];
        let cases: [&'static [Cost]; 4] = [&PHASES, &CLASSES, &ROWS, &CONTEXTS];
        for costs in cases {
            check(&[Entry { costs, ..STAND }]).unwrap();
        }
    }

    #[test]
    fn a_malformed_entry_is_refused_by_what_is_wrong() {
        static NO_LEDGER: [Cost; 1] = [Cost {
            ledger: "",
            ..cost(Phase::Decode, RowSpan::ANY, 1, 1)
        }];
        static VERIFY_COST: [Cost; 1] = [cost(Phase::Verify, RowSpan::ANY, 1, 1)];
        let cases: [(Entry, &str); 7] = [
            (
                Entry {
                    operations: &[],
                    ..STAND
                },
                "an entry implements no operation",
            ),
            (
                Entry {
                    phases: &[],
                    ..STAND
                },
                "an entry runs in no phase",
            ),
            (
                Entry {
                    certified: &[],
                    ..STAND
                },
                "an entry holds no parity receipt",
            ),
            (
                narrowed(RowSpan { min: 0, max: 4 }, ContextSpan::ANY),
                "an entry's row or context span is empty",
            ),
            (
                Entry {
                    operations: &[Operation::Linear],
                    ..STAND
                },
                "an entry's weight acceptance disagrees with an operation it lists",
            ),
            (
                Entry {
                    costs: &NO_LEDGER,
                    ..STAND
                },
                "a cost names no ledger row",
            ),
            (
                // STAND runs in prefill and decode, not in verify.
                Entry {
                    costs: &VERIFY_COST,
                    ..STAND
                },
                "a cost is measured in a phase the entry does not run in",
            ),
        ];
        for (entry, what) in cases {
            assert_eq!(
                refused(&[entry]),
                format!("intel.kernel.registry: {what} (variant=reference-attention)")
            );
        }
    }

    /// A span whose ends are one value holds it; one whose ends are the wrong
    /// way round holds nothing, in rows as in contexts.
    #[test]
    fn a_span_of_one_value_is_a_span_and_a_reversed_one_is_refused() {
        let rows = |min, max| narrowed(RowSpan { min, max }, ContextSpan::ANY);
        let context = |min, max| narrowed(RowSpan::ANY, ContextSpan { min, max });
        for entry in [rows(4, 4), context(4, 4), context(0, 0)] {
            assert_eq!(check(&[entry]), Ok(()));
        }
        for entry in [rows(5, 4), context(5, 4)] {
            assert_eq!(
                refused(&[entry]),
                "intel.kernel.registry: an entry's row or context span is empty \
                 (variant=reference-attention)"
            );
        }
    }

    #[test]
    fn a_cost_measured_outside_the_entrys_own_rows_or_contexts_is_refused() {
        const OUTSIDE: &str = "intel.kernel.registry: a cost is measured outside the entry's own \
                               spans (variant=reference-attention)";
        // Each of the four edges on its own: rows above, rows below, context
        // above, context below. The other three edges are inside, so each
        // comparison is the only one that can refuse its row.
        const fn spans(rows: RowSpan, context: ContextSpan) -> [Cost; 1] {
            [Cost {
                context,
                ..cost(Phase::Decode, rows, 1, 1)
            }]
        }
        const ROWS: RowSpan = RowSpan { min: 4, max: 32 };
        const CONTEXT: ContextSpan = ContextSpan {
            min: 100,
            max: 8192,
        };
        static ROWS_ABOVE: [Cost; 1] = spans(RowSpan { min: 4, max: 33 }, CONTEXT);
        static ROWS_BELOW: [Cost; 1] = spans(RowSpan { min: 3, max: 32 }, CONTEXT);
        static CONTEXT_ABOVE: [Cost; 1] = spans(
            ROWS,
            ContextSpan {
                min: 100,
                max: 8193,
            },
        );
        static CONTEXT_BELOW: [Cost; 1] = spans(ROWS, ContextSpan { min: 99, max: 8192 });
        static INSIDE: [Cost; 1] = spans(ROWS, CONTEXT);
        let entry = |costs| Entry {
            costs,
            ..narrowed(ROWS, CONTEXT)
        };
        check(&[entry(&INSIDE)]).unwrap();
        let outside: [&'static [Cost]; 4] =
            [&ROWS_ABOVE, &ROWS_BELOW, &CONTEXT_ABOVE, &CONTEXT_BELOW];
        for costs in outside {
            assert_eq!(refused(&[entry(costs)]), OUTSIDE, "{costs:?}");
        }
    }

    #[test]
    fn a_family_must_name_another_registered_variant_with_evidence_and_one_per_variant() {
        let equal = |variant, evidence| Entry {
            variant: KernelVariant::ReferencePosition,
            operations: &[Operation::AttentionPaged],
            phases: &[Phase::Verify],
            family: Family::EqualTo { variant, evidence },
            ..STAND
        };
        let good = equal(KernelVariant::ReferenceAttention, NO_TEST);
        check(&[STAND, good]).unwrap();
        assert_eq!(good.family_name(), KernelVariant::ReferenceAttention);
        assert_eq!(STAND.family_name(), KernelVariant::ReferenceAttention);
        assert_eq!(
            refused(&[STAND, equal(KernelVariant::ReferencePosition, NO_TEST)]),
            "intel.kernel.registry: an entry's family is stated equal to its own variant \
             (variant=reference-position)"
        );
        assert_eq!(
            refused(&[STAND, equal(KernelVariant::ReferenceAttention, "")]),
            "intel.kernel.registry: an entry's family names no evidence \
             (variant=reference-position)"
        );
        // The named variant is not registered at all.
        assert_eq!(
            refused(&[good]),
            "intel.kernel.registry: an entry's family names a variant no entry registers as a \
             family of its own (variant=reference-position)"
        );
        // One variant, two entries, two families.
        let own = Entry {
            variant: KernelVariant::ReferencePosition,
            operations: &[Operation::Position],
            stores: Storage::NONE,
            ..STAND
        };
        for entries in [[STAND, good, own], [STAND, own, good]] {
            assert_eq!(
                refused(&entries),
                "intel.kernel.registry: two entries of one variant state two families \
                 (variant=reference-position)"
            );
        }
    }

    #[test]
    fn a_family_is_named_in_one_step_and_never_through_another_equal_to() {
        // `family_name` is read in one step, so the variant an entry names
        // must itself be a family of its own. With the two variants there
        // are, the shortest chain is the one that closes on itself: each is
        // stated equal to the other and neither is a family. A longer chain
        // (A equal to B, B equal to C) breaks the same rule at A.
        let attention = Entry {
            family: Family::EqualTo {
                variant: KernelVariant::ReferencePosition,
                evidence: NO_TEST,
            },
            ..STAND
        };
        let position = Entry {
            variant: KernelVariant::ReferencePosition,
            operations: &[Operation::Position],
            stores: Storage::NONE,
            family: Family::EqualTo {
                variant: KernelVariant::ReferenceAttention,
                evidence: NO_TEST,
            },
            ..STAND
        };
        // Each names a registered variant, with evidence, and not itself:
        // only the "of its own" part of the rule can refuse these.
        assert_eq!(
            refused(&[attention, position]),
            "intel.kernel.registry: an entry's family names a variant no entry registers as a \
             family of its own (variant=reference-attention)"
        );
        assert_eq!(
            refused(&[position, attention]),
            "intel.kernel.registry: an entry's family names a variant no entry registers as a \
             family of its own (variant=reference-position)"
        );
        // One end made a family of its own and the same pair is a registry.
        let own = Entry {
            family: Family::Own,
            ..position
        };
        check(&[attention, own]).unwrap();
        assert_eq!(attention.family_name(), own.family_name());
    }

    // ------------------------------------------------------ weights per tensor

    #[test]
    fn the_stored_format_is_read_per_kind_of_tensor_and_never_assumed_for_a_norm() {
        let q8 = WeightFormat::Affine {
            bits: 8,
            group_size: 64,
            scale: Dtype::F16,
            bias: Dtype::F16,
        };
        for stated in [
            Fact::Known(q8),
            Fact::Known(WeightFormat::Dense(Dtype::Bf16)),
            Fact::Unknown,
        ] {
            let numerics = ModelNumerics {
                weights: stated,
                ..ModelNumerics::UNKNOWN
            };
            for op in Operation::ALL {
                let expected = match op {
                    // A vector the facts carry no element type for, in a
                    // quantized checkpoint as in a dense one.
                    Operation::Norm => Fact::Unknown,
                    o if o.reads_weights() => stated,
                    _ => Fact::NotApplicable,
                };
                assert_eq!(stored_as(*op, &numerics), expected, "{op} {stated:?}");
            }
        }
    }

    // ------------------------------------------- K-R1 fields added by B2-NET

    /// A stand-in that reads affine weights in the given form.
    fn quantized(variant: KernelVariant, form: Option<DequantForm>) -> Entry {
        Entry {
            variant,
            operations: &[Operation::Linear],
            stores: Storage::NONE,
            weights: WeightAccept::AffineOneOf(SERVED_AFFINE),
            form,
            ..STAND
        }
    }

    #[test]
    fn a_quantized_entry_states_its_dequantization_form_and_no_other_entry_does() {
        check(&[quantized(
            KernelVariant::ReferenceAttention,
            Some(DequantForm::Factored),
        )])
        .unwrap();
        assert_eq!(
            refused(&[quantized(KernelVariant::ReferenceAttention, None)]),
            "intel.kernel.registry: an entry reads quantized weights and states no \
             dequantization form (K-LIN-6) (variant=reference-attention)"
        );
        assert_eq!(
            refused(&[Entry {
                form: Some(DequantForm::PerWeight),
                ..STAND
            }]),
            "intel.kernel.registry: an entry states a dequantization form and reads no \
             quantized weights (variant=reference-attention, form=per_weight)"
        );
        // One variant has one form: two quantized entries of it in two forms
        // (disjoint phases, so they do not overlap) are refused.
        let prefill = Entry {
            phases: &[Phase::PrefillChunk],
            ..quantized(
                KernelVariant::ReferenceAttention,
                Some(DequantForm::Factored),
            )
        };
        let decode = Entry {
            phases: &[Phase::Decode],
            ..quantized(
                KernelVariant::ReferenceAttention,
                Some(DequantForm::PerWeight),
            )
        };
        assert_eq!(
            refused(&[prefill, decode]),
            "intel.kernel.registry: two entries of one variant state two dequantization forms \
             (variant=reference-attention)"
        );
    }

    #[test]
    fn two_variants_differing_only_in_form_are_not_treated_as_equal() {
        // The family's variant computes in one form; an entry identical in
        // every other field that is stated bit-equal to it in another form
        // is refused, since forms change bits (K-LIN-6).
        let named = quantized(
            KernelVariant::ReferenceAttention,
            Some(DequantForm::Factored),
        );
        let equal = |form| Entry {
            variant: KernelVariant::ReferencePosition,
            family: Family::EqualTo {
                variant: KernelVariant::ReferenceAttention,
                evidence: NO_TEST,
            },
            phases: &[Phase::Verify],
            ..quantized(KernelVariant::ReferencePosition, Some(form))
        };
        check(&[named, equal(DequantForm::Factored)]).unwrap();
        for form in [DequantForm::PerWeight, DequantForm::ExpandedOnce] {
            for entries in [[named, equal(form)], [equal(form), named]] {
                assert_eq!(
                    refused(&entries),
                    format!(
                        "intel.kernel.registry: an entry's family names a variant of another \
                         dequantization form, and forms change bits (variant=reference-position, \
                         form={form}, family=reference-attention, family_form=factored)"
                    )
                );
            }
        }
        // A family whose entries read no quantized weights has no form to
        // be equal to.
        assert_eq!(
            refused(&[STAND, equal(DequantForm::Factored)]),
            "intel.kernel.registry: an entry's family names a variant of another dequantization \
             form, and forms change bits (variant=reference-position, form=factored, \
             family=reference-attention, family_form=none)"
        );
        // The shipped rows kernel is equal to qmv, both factored.
        let rows = VARIANTS
            .iter()
            .find(|e| e.variant == KernelVariant::RtQmvRows)
            .unwrap();
        let qmv = VARIANTS
            .iter()
            .find(|e| e.variant == KernelVariant::MlxQmv)
            .unwrap();
        assert_eq!(rows.form, qmv.form);
        let mut per_weight = rows.to_owned();
        per_weight.form = Some(DequantForm::PerWeight);
        let mut planted: Vec<Entry> = VARIANTS.to_vec();
        let at = planted
            .iter()
            .position(|e| e.variant == KernelVariant::RtQmvRows)
            .unwrap();
        planted[at] = per_weight;
        assert!(check(&planted)
            .unwrap_err()
            .to_string()
            .contains("an entry's family names a variant of another dequantization form"));
    }

    #[test]
    fn the_new_k_r1_fields_are_refused_by_what_is_wrong_with_them() {
        assert_eq!(
            refused(&[Entry {
                layer_kinds: KindSet::NONE,
                ..STAND
            }]),
            "intel.kernel.registry: an entry serves an operation only layers need in no layer \
             kind (variant=reference-attention)"
        );
        assert_eq!(
            refused(&[Entry {
                capability: Capability::UnifiedMemory,
                ..STAND
            }]),
            "intel.kernel.registry: an entry on the CPU states a device capability \
             (variant=reference-attention)"
        );
        assert_eq!(
            refused(&[Entry {
                weights: WeightAccept::AffineOneOf(&[]),
                ..quantized(
                    KernelVariant::ReferenceAttention,
                    Some(DequantForm::Factored)
                )
            }]),
            "intel.kernel.registry: an entry accepts an empty list of affine formats \
             (variant=reference-attention)"
        );
        let norm = |types: &'static [Dtype], check: &'static str| Entry {
            operations: &[Operation::Norm],
            stores: Storage::NONE,
            weights: WeightAccept::DenseCheckedAtLoad { types, check },
            ..STAND
        };
        check(&[norm(&[Dtype::Bf16], "a named check")]).unwrap();
        assert_eq!(
            refused(&[norm(&[], "a named check")]),
            "intel.kernel.registry: an entry accepts an empty list of element types \
             (variant=reference-attention)"
        );
        assert_eq!(
            refused(&[norm(&[Dtype::Bf16], "")]),
            "intel.kernel.registry: an entry's check at load names no check \
             (variant=reference-attention)"
        );
    }

    #[test]
    fn layer_kinds_and_capability_are_conditions_of_the_fit() {
        let s = linux();
        let mut a = ask(Operation::AttentionPaged, Phase::Decode, 1, 100);
        a.layer_kinds = KindSet::of(&[LayerKind::FullAttention]);
        assert!(chosen(&[STAND], &s, &a).is_ok());
        a.layer_kinds = KindSet::of(&[LayerKind::FullAttention, LayerKind::GatedDelta]);
        let e = chosen(&[STAND], &s, &a).unwrap_err();
        assert_eq!(
            e.set_aside,
            vec![(
                KernelVariant::ReferenceAttention,
                Unfit::LayerKinds {
                    missing: KindSet::of(&[LayerKind::GatedDelta])
                }
            )]
        );
        assert_eq!(e.hole(), HoleId::Kernel01);
        assert!(e.to_string().contains(
            "reference-attention: it does not serve the operation in layer kinds gated_delta, \
             which the model needs"
        ));
        // A capability is checked after the device and before the receipt.
        let on_metal = Entry {
            device: Device::Accelerator(AcceleratorKind::Metal),
            capability: Capability::UnifiedMemory,
            ..STAND
        };
        let a = ask(Operation::AttentionPaged, Phase::Decode, 1, 100);
        let mut record = Accelerator {
            kind: AcceleratorKind::Metal,
            unified_memory: false,
            working_set_bytes: None,
            max_buffer_bytes: None,
            name: None,
        };
        let m = Machine {
            substrate: &s,
            accelerator: Some(&record),
        };
        assert_eq!(
            on_metal.fit(&m, &a),
            Err(Unfit::Capability(Capability::UnifiedMemory))
        );
        record.unified_memory = true;
        let m = Machine {
            substrate: &s,
            accelerator: Some(&record),
        };
        assert_eq!(on_metal.fit(&m, &a), Ok(()));
    }

    #[test]
    fn the_bands_within_two_spans_are_every_band_that_meets_them_once() {
        let rows = RowSpan { min: 1, max: 64 };
        let context = ContextSpan {
            min: 1,
            max: u32::MAX,
        };
        let got = bands_within(Phase::PrefillChunk, rows, context);
        let mut ids: Vec<u16> = got.iter().map(|b| b.id().0).collect();
        let n = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), n, "each band once");
        // 32 exact row counts and the octave 33..=64; 33 context octaves.
        assert_eq!(n, 33 * 33);
        // Every probe inside the spans lands in a listed band, and every
        // listed band holds a probe inside them.
        for r in [1u32, 2, 31, 32, 33, 40, 63, 64] {
            for c in [1u32, 2, 3, 4, 5, 1000, 1 << 20, u32::MAX] {
                let b = Band::of(Phase::PrefillChunk, r, c).unwrap();
                assert!(got.contains(&b), "{b}");
            }
        }
        for b in &got {
            assert_eq!(b.phase(), Phase::PrefillChunk);
            let (lo, _) = b.rows().range();
            assert!(lo <= 64);
        }
        let decode = bands_within(Phase::Decode, RowSpan::ANY, ContextSpan { min: 2, max: 9 });
        // Context octaves 1 (2), 2 (3..=4), 3 (5..=8), 4 (9..=16).
        assert_eq!(decode.len(), 59 * 4);
    }
}
