//! The MLX backend: real weights behind the scheduler driver (`--engine mlx`,
//! packet S-2, ONE_MIND.md §8.4.7).
//!
//! Provenance: written in this repository (2026-12-15, packet S-2). The C++
//! executor it reaches is carried under record IR-A-MLX-01 (§4.6) and has its
//! own provenance there. No source file is carried.
//!
//! # What may be served
//!
//! Only a checkpoint whose weights digest, computed from the files at start,
//! has a passing PR-MLX-3 row in [`PROVEN`], and whose configuration and
//! tokenizer are the ones of that row ([`proven`]). Anything else, and a build
//! without the `mlx` feature or against another MLX version than the rows were
//! taken on, is refused at start with `H-ENGINE-01` and what was found.
//!
//! Greedy only. The scheduler plans no embed spans, no seeded draw and no
//! request for logits, and the edge serves none of them; it plans drafts only
//! under `--draft`, for the one decode sequence of a step. Both
//! proven checkpoints are dense, so no mixture-of-experts path is reached.
//!
//! # Why a reply does not depend on what else is running
//!
//! A prefill chunk is computed for its sequence alone. The decode rows of
//! several sequences may run as one pass, written to give each row the bits it
//! has alone (`linear_rows` in the executor), and R-030 gate 7 found a joint
//! step bit-identical to the solo ones. What is left is that a prompt must be
//! cut into the same chunks whatever the load, since another cut is another
//! sequence of floating-point operations. Three settings make that hold by
//! construction; [`plan_sourced`] sets them and this module's tests pin them.
//!
//! - **The token budget never cuts a chunk.** A recurrent model prefills one
//!   piece a step ([`MlxConfig::piece`], packet PIECE-SERVE): by default up to
//!   [`PIECE_TOKENS_DEFAULT`] tokens, ending also at the last page edge inside
//!   each span of the prompt, so where a piece ends follows from the prompt
//!   alone; with `--piece-tokens page`, one page (the PR-MLX-3 row's size,
//!   [`Proven::page_tokens`]). The budget is one piece and a row for every
//!   other running sequence (with no pieces, a page for each), so a planned
//!   piece always fits whole and waits a step rather than being cut.
//!   It also bounds a step: a long prompt adds one piece of work a step to the
//!   streams already decoding (a longest gap of 0.54 to 0.67 s at 512 tokens on
//!   GitHub's hosted M1, medians, PR-PIECE-WAIT). Pieces of 512 give other bits than pieces of 64,
//!   within PR-MLX-3's bounds on both checkpoints (packet PIECE-PARITY), and
//!   so do pieces of 256 (packet PIECE-256).
//! - **No recompute.** A preempted sequence would have its generated tokens
//!   prefilled in chunks instead of decoded one by one. Every sequence has its
//!   whole context's pages and its own snapshot pair in the pool, so none is
//!   ever short and none is preempted. A longer request is refused.
//! - **No prefix cache by default.** Under the page index a block written by
//!   decode steps could be handed to a later prompt that holds the same tokens
//!   and would have been prefilled, so that index is refused. Reuse under the
//!   typed DAG (`--prefix dag`) passed gate G-DAG-1 and is off unless asked
//!   for ([`MlxConfig::prefix`]).
//!
//! # Prefill and decode
//!
//! They are separate phases of every plan: the scheduler takes the decode rows
//! first, one token each, then the prefill chunks. A sequence's K/V and
//! recurrent state are held in the page pool pages and snapshot store slots
//! that the plan names. With state residency ([`MlxConfig::state_residency`],
//! on by default) a slot keeps the arrays of its last step, and its pool row is
//! written only when something needs it. With the overlapped step the executor
//! also holds the step it enqueued ahead.
//!
//! # Where each value comes from (packet B1-FACTS)
//!
//! No fact of a model is written here. [`attach_checkpoint`] reads them and
//! [`MlxFacts`] carries each with its [`Source`], which the server prints at
//! start and returns in `GET /v1/engine`:
//!
//! - the tensor prefixes the executor leaves unread: the checkpoint's own
//!   files (`om_discover::Checkpoint::towers`), and they must be the ones the
//!   admitting row ran without;
//! - the page size: the admitting PR-MLX-3 row ([`Proven::page_tokens`]),
//!   since a reply's bytes depend on where a prompt is cut;
//! - the K/V and state element types: the executor's requirement, the same
//!   for every model, which the engine reports again at open and `drive.open`
//!   checks against the identity;
//! - the running width: the operator's `--max-running`, else what the memory
//!   plan holds, at most a default cap whose source is named;
//! - the memory the plan divides: the device's working set, or the
//!   operator's lower `--device-budget` (rule AI-M0), with each pool array
//!   held to the largest buffer the device reports.

use crate::backend::engine_entries;
use crate::backend::{Backend, BackendConfig, PrefixChoice, RegulatorChoice};
use crate::engine::{AttachFact, EngineHandle, EngineKind};
use om_core::ir::{
    AdapterDigest, ElementTypes, KernelFamily, KernelTypes, MathClass, NumericProfile,
};
use om_core::ir::{KernelChoice, NotReportedReason, Reported};
use om_core::{Attach, GeometryExtras, Identity, ModelSource};
use om_discover::{discover, template, vocabulary, Checkpoint, Towers};
use om_drive::DraftLane;
use om_drive::{EngineSpec, Executor, MlxSource, PlannedMemory};
use om_engine_ir::fact::Fact;
use om_engine_ir::ids::{BandId, Phase};
use om_engine_ir::kernel::{Band, KernelVariant, Operation};
use om_engine_ir::model::{Dtype, LayerKind, ModelFacts};
use om_engine_ir::substrate::{Accelerator, AcceleratorArch, AcceleratorKind};
use om_engine_sys::engine::{
    AttnRead, Math, MlxSettings, MoePath, Recurrence, StepProgram, TestArm,
};
use om_engine_sys::weights::{GatedDeltaGeometry, NormOffsets, WeightConventions, WeightsDesc};
use om_intel::kernels::{bind_bands, bound_storage, needs, BoundBands, Machine, Registry};
use om_intel::{
    certify_bound, device_budget, fit, native_sources, per_sequence_bytes, served_bands,
    size_memory, Certified, DeviceBudget, Evidence, Note, Operator, PoolLayout, PoolUnits, Purpose,
    RuleId, Standing, Storage,
};
use om_ir::digest::Digest32;
use om_ir::digest::{hex, unhex};
use om_ir::text::Vocabulary;
use om_ir::{HoleId, OmError};
use om_sched::determinism::Mode as DetMode;
use om_sched::types::SchedulerConfig;
use std::path::{Path, PathBuf};

/// A checkpoint with a passing PR-MLX-3 row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Proven {
    /// `om-weights-digest-v1`, in hex.
    pub weights_digest: &'static str,
    /// `Checkpoint::manifest_fingerprint` in hex: the bytes of `config.json`
    /// and the weight files' names and sizes. The weights digest does not
    /// cover the configuration, which states the model those weights are.
    pub manifest_fingerprint: &'static str,
    /// `om-vocab-digest-v1` in hex: the tokenizer the ids are read with.
    pub vocabulary_digest: &'static str,
    pub name: &'static str,
    pub row: &'static str,
    /// The engine's known answer (`Engine::kernel_answer`) with the recurrent
    /// kernel the row judged, taken on [`PROVEN_MLX_VERSION`] and the M1. Any
    /// other answer is refused at start with `H-KERNEL-PIN-01`.
    pub kernel_answer: &'static str,
    /// The PR-MLX-3 rows of this checkpoint on devices other than Metal,
    /// each with the known answer its device gives (packet PORT-1). `row`
    /// and `kernel_answer` above are Metal's.
    pub off_metal: &'static [DeviceProof],
    /// The row and known answer on Metal with the one-token recurrent kernel
    /// ([`Recurrence::OneToken`], packet GDN-ONE). Where there is one, it is
    /// the kernel served by default.
    pub one_token: Option<DeviceProof>,
    /// Tokens in a page, and in a prefill chunk, when the row was taken
    /// (`page_tokens` in its run files). A reply's bytes depend on where a
    /// prompt is cut, so the checkpoint is served at this size only.
    pub page_tokens: u32,
    /// The tensor prefixes the row's run left unread (`ignored_prefixes` in
    /// its run files). The prefixes read from the checkpoint at attach must
    /// be these, or the executor would run otherwise than the row proved.
    pub ran_without: &'static [&'static str],
}

/// A checkpoint's PR-MLX-3 row on one MLX device, and the known answer of
/// the recurrent kernel on that device. MLX's backends compute the
/// gated-delta update differently, so each device has its own pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceProof {
    pub device: AcceleratorKind,
    pub row: &'static str,
    pub kernel_answer: &'static str,
    /// Where the row's run files are; they state the page size it ran at,
    /// which must be [`Proven::page_tokens`] (a test reads them back).
    pub run_files: &'static str,
}

/// Where the run files of the Metal rows (R-030) are.
pub const METAL_RUN_FILES: &str = "evidence/m1/mlx3/run/";

/// R-057 with this known answer: PR-MLX-3 with the one-token kernel, on
/// GitHub's hosted M1. That machine gives MLX's kernel the answer the owner's
/// M1 pinned (`evidence/metal4/draft-m1/stage1-4bit.txt`, 4 bit).
const fn one_token(kernel_answer: &'static str) -> Option<DeviceProof> {
    Some(DeviceProof {
        device: AcceleratorKind::Metal,
        row: "R-057",
        kernel_answer,
        run_files: "evidence/metal4/gdn-one/",
    })
}

/// Every checkpoint that may be served. A line is added only with a ledger row
/// (ONE_MIND.md §9) that passed PR-MLX-3 on that digest. `page_tokens` and
/// `ran_without` are what that row's run files record
/// (`evidence/m1/mlx3/run/*/<width>-ours-{A,B}.txt`); the fingerprint and the
/// vocabulary digest are what the M1 read from the same folders
/// (`evidence/m1/v1-audit/intel-{8,4}bit.txt`). Tests read both back.
pub const PROVEN: &[Proven] = &[
    Proven {
        weights_digest: "7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93",
        manifest_fingerprint: "553dba35e489c8e91c79c73ab6949d0cdb058c6ce83192f11dcfd675b37e442a",
        vocabulary_digest: "dbd5f7d743eafcf8d604c3dc7ceda933d350e79493e1a313d865a89916317cc3",
        name: "Qwen3.5-0.8B 8-bit",
        row: "R-030",
        kernel_answer: "77223f953303d476708f7c401634dda11691987ec37439d398f298fc82bd2cb9",
        // R-052 (PR-MLX-3 judged on the MLX CPU build) failed gate 2 on
        // both checkpoints, so neither is served off Metal.
        off_metal: &[],
        one_token: one_token("8ad9ae9618cc8401be484a8684db93c5cf26e1424f92ed8729103d544229faff"),
        page_tokens: 64,
        ran_without: &["vision_tower."],
    },
    Proven {
        weights_digest: "b4e3f20b0fa40db5736291506428343ad0c1ea2fb9a376472a8c6ef4d547e469",
        manifest_fingerprint: "f31ab0d15c355258e5e41fe2b059a1e125b5d94f5b95b7c87955d70ee47ede91",
        vocabulary_digest: "dbd5f7d743eafcf8d604c3dc7ceda933d350e79493e1a313d865a89916317cc3",
        name: "Qwen3.5-0.8B 4-bit",
        row: "R-030",
        kernel_answer: "efc9f28742677c91d9aea111ba2a178d8580616aaf665adc0a6d76780635b68b",
        // R-052 (PR-MLX-3 judged on the MLX CPU build) failed gate 2 on
        // both checkpoints, so neither is served off Metal.
        off_metal: &[],
        one_token: one_token("057f06a89c8676a465f65bf933e98103c5f8a12b47ea4efe596c3509115fc69f"),
        page_tokens: 64,
        ran_without: &["vision_tower."],
    },
];

/// The MLX version R-030 was taken on.
pub const PROVEN_MLX_VERSION: &str = "0.32.5";

/// The longest prefill piece served (PR-PIECE-PLAN, ONE_MIND.md §8.4.76). PR-MLX-3
/// passed on prompts read in pieces of up to 512 tokens, with and without cuts
/// at turns, on both proven checkpoints, on GitHub's hosted M1 under the
/// library math (packet PIECE-PARITY, `evidence/metal4/piece-parity/RESULTS.txt`).
/// Not on the owner's M1: the owner took the hosted machine's evidence as
/// enough to serve on and left the real machine's bench for later
/// (2026-12-27). The served kernels are bound for prefill passes of up to this
/// many rows whatever piece is chosen ([`served_rows`]), so a served run and
/// its verification attach the same kernels.
pub const PIECE_TOKENS_MAX: u32 = 512;

/// The prefill piece served when none is asked for (owner, 2026-12-28; packet
/// PIECE-256, `evidence/metal4/piece-256/RESULTS.txt`). It has PR-MLX-3's
/// verdict of its own, since a piece of another length gives other bits. Its
/// longest pause of other streams is 0.55 to 0.62 of that of 512 and its first
/// token within 4 % (PR-PIECE-WAIT). `--piece-tokens 512` is for long prompts
/// under light load.
pub const PIECE_TOKENS_DEFAULT: u32 = 256;

/// The prefill rows the served kernels are bound for: the longest piece, or a
/// page if a page is longer.
pub fn served_rows(page_tokens: u32) -> u32 {
    page_tokens.max(PIECE_TOKENS_MAX)
}

/// How long the pieces of a recurrent model's prompt are (`--piece-tokens`,
/// packet PIECE-SERVE).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieceChoice {
    /// One page a piece: the plan every run took before PIECE-SERVE.
    Page,
    /// Pieces of this many tokens: a whole number of pages, at most
    /// [`PIECE_TOKENS_MAX`].
    Tokens(u32),
}

/// The MLX version this build links; `None` without the `mlx` feature.
pub const LINKED_MLX_VERSION: Option<&str> = option_env!("OM_MLX_VERSION");

/// The element types of the executor's pools: K/V pages and recurrent state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pools {
    pages: Dtype,
    state: Dtype,
}

/// What the MLX executor keeps in its pools, whatever the model: it refuses
/// any other (`native/rt/rt_mlx_model_executor.cpp`, S4 and S14), and the
/// engine reports its pools again at open, where `drive.open` refuses an
/// identity that states other types (`om-drive/src/pipeline.rs`). Under
/// `--math fixed` the arrays keep these types and hold other words, more of
/// them: [`MlxFacts::layout`] sizes both.
const EXECUTOR_POOLS: Pools = Pools {
    pages: Dtype::Bf16,
    state: Dtype::F32,
};

/// Where [`EXECUTOR_POOLS`] is stated and checked.
const EXECUTOR_POOLS_SITE: &str =
    "rt_mlx_model_executor.cpp S4 and S14 refuse any other; drive.open checks the engine's report";

/// The running width when the operator states none and the memory holds at
/// least this many: one full decode pass (native/rt/rt_qmv_rows.h,
/// kQmvRowsMax). 4 until 2026-12-28, the widest width of R-033 and R-035; 8 by
/// the owner's decision of that day. In PR-PASS-M1 (hosted M1, in process) 8
/// streams give 145 tokens a second against 119 for 4 on 8 bit, and 136
/// against 129 on 4 bit. No served run on a real M1 has timed it.
pub const DEFAULT_MAX_RUNNING: u32 = 8;

/// The same under `--math fixed`, which has no pass of several rows: there a
/// wider batch only holds more memory.
const FIXED_DEFAULT_MAX_RUNNING: u32 = 4;

/// The least width a server is started with (packet S-2): R-030 gate 7 found
/// a joint step bit-identical to the solo ones, so a reply does not depend
/// on running beside others.
pub const MIN_RUNNING: u32 = 2;

/// Where an attach-time value was read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// The checkpoint's own files: the file, and the fields read in it.
    Checkpoint { file: String, field: String },
    /// The PR-MLX-3 row that admits the checkpoint ([`Proven`]): the field,
    /// as its run files record it.
    Proof {
        row: &'static str,
        field: &'static str,
        /// Where the row's run files are.
        files: &'static str,
    },
    /// A requirement of the executor, refused by it when not met.
    Executor { site: &'static str },
    /// A flag the operator gave.
    Operator { flag: &'static str },
    /// A rule of this module's memory plan.
    Plan { rule: String },
}

impl std::fmt::Display for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Source::Checkpoint { file, field } => write!(f, "checkpoint {file}: {field}"),
            Source::Proof { row, field, files } => {
                write!(f, "PR-MLX-3 row {row}: {field} in its run files ({files})")
            }
            Source::Executor { site } => write!(f, "executor requirement: {site}"),
            Source::Operator { flag } => write!(f, "operator: {flag}"),
            Source::Plan { rule } => write!(f, "memory plan: {rule}"),
        }
    }
}

/// A value and where it was read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sourced<T> {
    pub value: T,
    pub source: Source,
}

/// The facts the MLX backend is attached with, each with its source. None
/// is written in this module for a model; see the module documentation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlxFacts {
    /// Tokens in a page and in a prefill chunk.
    pub page_tokens: Sourced<u32>,
    /// The element type of the K/V pages.
    pub kv_dtype: Sourced<Dtype>,
    /// The element type recurrent state is kept in.
    pub state_dtype: Sourced<Dtype>,
    /// Tensor-name prefixes of towers the executor does not run.
    pub ignored_prefixes: Sourced<Vec<String>>,
    /// The gated-delta layers' widths, from the weight headers. Fixed-point
    /// math keeps exponents beside the state, one a head or a row, so its size
    /// needs them. `None`: the checkpoint states none.
    pub gated_delta: Option<GatedDeltaGeometry>,
}

impl MlxFacts {
    /// One line per fact except `gated_delta` (the gated-delta widths), for
    /// the start line and `GET /v1/engine`.
    pub fn lines(&self) -> Vec<AttachFact> {
        let line = |name: &str, value: String, source: &Source| {
            AttachFact::new(name, value, source.to_string())
        };
        vec![
            line(
                "page_tokens",
                self.page_tokens.value.to_string(),
                &self.page_tokens.source,
            ),
            line(
                "kv_dtype",
                self.kv_dtype.value.name().to_string(),
                &self.kv_dtype.source,
            ),
            line(
                "state_dtype",
                self.state_dtype.value.name().to_string(),
                &self.state_dtype.source,
            ),
            line(
                "ignored_prefixes",
                if self.ignored_prefixes.value.is_empty() {
                    "none".to_string()
                } else {
                    self.ignored_prefixes.value.join("|")
                },
                &self.ignored_prefixes.source,
            ),
        ]
    }
}

/// The weight conventions the executor was handed (packet MC-1), one line
/// each, with where discovery read them. These used to be literals in the
/// executor; the attach report now shows what it runs with.
pub fn convention_lines(conventions: &WeightConventions) -> Vec<AttachFact> {
    let line = |name: &str, value: String| AttachFact::new(name, value, conventions.source.clone());
    let offsets = NormOffsets::ROLES
        .iter()
        .zip(conventions.norm_offsets.as_array())
        .map(|(role, offset)| format!("{role}={offset}"))
        .collect::<Vec<_>>()
        .join("|");
    let mut lines = vec![
        line(
            "ffn_activation",
            conventions.ffn_activation.name().to_string(),
        ),
        line("norm_offsets", offsets),
    ];
    match &conventions.gated_delta {
        Some(g) => lines.extend([
            line("gd_conv_layout", g.conv_layout.name().to_string()),
            line("gd_conv_activation", g.conv_activation.name().to_string()),
            line("gd_gate_activation", g.gate_activation.name().to_string()),
            line("gd_l2_eps", g.l2_eps.to_string()),
        ]),
        None => lines.push(line("gated_delta", "none".to_string())),
    }
    lines
}

/// The facts of a checkpoint whose towers are read and whose row is found.
///
/// Refuses, naming the row and the values: a row that states no page size,
/// and towers that are not the ones the row ran without (`H-ENGINE-01`: the
/// executor would run otherwise than the row proved).
fn read_facts(towers: &Towers, proof: &Proven) -> Result<MlxFacts, OmError> {
    if proof.page_tokens == 0 {
        return Err(unproven(
            "the PR-MLX-3 row states no page size, and none is guessed",
            format!(
                "checkpoint={}, row={}, page_tokens=0",
                proof.name, proof.row
            ),
        ));
    }
    let mut ran_without: Vec<String> = proof.ran_without.iter().map(|p| p.to_string()).collect();
    ran_without.sort();
    ran_without.dedup();
    if towers.prefixes != ran_without {
        let show = |v: &[String]| {
            if v.is_empty() {
                "none".to_string()
            } else {
                v.join("|")
            }
        };
        return Err(unproven(
            "the towers this checkpoint's own files leave outside the text model are not the \
             ones its PR-MLX-3 row ran without",
            format!(
                "read={}, ran_without={}, text_prefix={:?}, row={}",
                show(&towers.prefixes),
                show(&ran_without),
                towers.text_prefix,
                proof.row
            ),
        ));
    }
    let field = if towers.prefixes.is_empty() {
        format!(
            "no tensor outside the text prefix {:?} in the weight headers",
            towers.text_prefix
        )
    } else {
        format!(
            "{} declared; tensor names outside the text prefix {:?} in the weight headers",
            towers.declared.join(" and "),
            towers.text_prefix
        )
    };
    let executor = Source::Executor {
        site: EXECUTOR_POOLS_SITE,
    };
    Ok(MlxFacts {
        page_tokens: Sourced {
            value: proof.page_tokens,
            source: Source::Proof {
                row: proof.row,
                field: "page_tokens",
                files: METAL_RUN_FILES,
            },
        },
        kv_dtype: Sourced {
            value: EXECUTOR_POOLS.pages,
            source: executor.clone(),
        },
        state_dtype: Sourced {
            value: EXECUTOR_POOLS.state,
            source: executor,
        },
        ignored_prefixes: Sourced {
            value: towers.prefixes.clone(),
            source: Source::Checkpoint {
                file: "config.json".to_string(),
                field,
            },
        },
        gated_delta: None,
    })
}

impl MlxFacts {
    /// The element types of the two pools, as the memory plan takes them.
    pub fn storage(&self) -> Storage {
        Storage {
            kv: Some(self.kv_dtype.value),
            state: Some(self.state_dtype.value),
        }
    }

    /// How the executor lays the two pools out under `math`. It chooses by
    /// the one test `math == RT_MATH_FIXED` (`KvLayout::page_elements`): the
    /// library, pinned and exact maths keep the same elements.
    pub fn layout(&self, model: &ModelFacts, math: Math) -> Result<PoolLayout, OmError> {
        match math {
            Math::Library | Math::Pinned | Math::Exact => Ok(self.storage().into()),
            Math::Fixed => fixed_units(model, self.gated_delta.as_ref()).map(PoolLayout::from),
        }
    }
}

/// The pools under `--math fixed` (packet FX-5a), the one statement of its
/// layout on this side; `drive.open` holds the plan to what the engine reports.
/// A number is an integer mantissa and each block of them has an int32
/// exponent:
///
/// - a page, `native/rt/rt_internal.h` `KvLayout::fx_slot_words`: for each
///   token, layer that owns pages and K/V head, a row of K and one of V, each
///   `head_dim` int32 mantissas and one exponent;
/// - a state, `native/rt/rt_mlx_model_executor.cpp` `fx_freeze`: for each
///   gated-delta layer the int64 state `[Hv, Dv, Dk]` with an exponent a value
///   head, and the int32 convolution history `[K-1, cd]` with one a row.
fn fixed_units(
    model: &ModelFacts,
    widths: Option<&GatedDeltaGeometry>,
) -> Result<PoolUnits, OmError> {
    let (mut token_bytes, mut snapshot_bytes) = (0u64, 0u64);
    for (i, layer) in model.layers.iter().enumerate() {
        if layer.kv_elems_per_token() > 0 {
            let row = 4 * (u64::from(layer.head_dim) + 1);
            token_bytes =
                token_bytes.saturating_add((2 * u64::from(layer.kv_heads)).saturating_mul(row));
        }
        if layer.state_elems == 0 {
            continue;
        }
        let of = widths.filter(|_| layer.kind == LayerKind::GatedDelta);
        let sized = of.map(|g| {
            let [hk, hv, dk, dv] =
                [g.key_heads, g.value_heads, g.key_dim, g.value_dim].map(u64::from);
            let rows = u64::from(g.conv_kernel).saturating_sub(1);
            let state = hv.saturating_mul(dv).saturating_mul(dk);
            let width = (2 * hk)
                .saturating_mul(dk)
                .saturating_add(hv.saturating_mul(dv));
            let history = rows.saturating_mul(width);
            let bytes = [
                state.saturating_mul(8),
                hv * 4,
                history.saturating_mul(4),
                rows * 4,
            ];
            (
                state.saturating_add(history),
                bytes.into_iter().fold(0, u64::saturating_add),
            )
        });
        match sized {
            Some((elems, bytes)) if elems == layer.state_elems => {
                snapshot_bytes = snapshot_bytes.saturating_add(bytes);
            }
            _ => {
                return Err(OmError::Refused(format!(
                    "server.mlx: --math fixed: the recurrent state of layer {i} cannot be sized: \
                     its widths are not stated or do not give the elements the model states \
                     (kind={}, state_elems={}, elems_of_the_widths={}, widths={widths:?})",
                    layer.kind.name(),
                    layer.state_elems,
                    sized.map_or("none".to_owned(), |(n, _)| n.to_string()),
                )))
            }
        }
    }
    Ok(PoolUnits {
        page_bytes: token_bytes.saturating_mul(u64::from(om_intel::PAGE_TOKENS)),
        snapshot_bytes,
    })
}

/// What the MLX backend is started with. The defaults are chosen, not tuned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlxConfig {
    /// Most positions one request may take: its prompt plus its new tokens
    /// less the last. Every running sequence has this many reserved.
    pub context_tokens: u32,
    /// Bytes kept free for activations and scratch. Nothing sizes it yet
    /// (hole `H-CALIB-01`), so this is the operator's statement; what a run
    /// really needs is reported beside it (packet AIN-8, [`om_drive::memory`]).
    pub working_reserve_bytes: u64,
    /// The operator's `--gpu-throughput`: the default width asked for by name,
    /// so a stated width or `--math fixed` beside it is refused.
    pub gpu_throughput: bool,
    /// `None`: size automatically, up to [`DEFAULT_MAX_RUNNING`].
    /// `Some`: the operator's `--max-running`.
    pub max_running: Option<u32>,
    /// The operator's `--device-budget`, which lowers the device's working
    /// set (rule AI-M0). `None`: the working set.
    pub device_budget_bytes: Option<u64>,
    pub max_waiting: u32,
    pub ingress: usize,
    pub queue: usize,
    pub regulator: RegulatorChoice,
    /// The overlapped step (packets S-7b, RES): when every running sequence
    /// is decoding, the next step of each is enqueued before the tokens of
    /// this one are read.
    pub overlap: bool,
    /// The persistent step program (`--step-program`, packet T-S1a): `Off`
    /// (the default) builds every step; `Compiled` runs a single-token
    /// greedy step of one sequence as a program traced once per key and
    /// replayed; `Fused` is `Compiled` with the projections of a layer that
    /// read one input stacked into one launch. Both are refused with the
    /// overlapped step ([`check_step_program`]):
    /// nothing has measured the two together. Off by default until the M1
    /// measures it (MC-T-S1a).
    pub step_program: StepProgram,
    /// The math of the transcendental ops (`--math`, packet T-S1c): `Library`
    /// (the default, MLX's own) or `Pinned` (rt_pmath: the same bits on the
    /// CPU and the GPU, compiled or not). Library by default until the M1
    /// measures the pinned kernels (MC-T-S1b). `Exact` (packet T-S1d) is
    /// `Pinned` plus the exact quantized matrix-vector product. `Fixed`
    /// (packet FX-5a) runs
    /// the whole step in block fixed point; the engine is created with it
    /// (om-drive does that), and it serves with `--overlap off` and
    /// `--step-program off` only ([`check_math`]).
    pub math: Math,
    /// The kernel of a recurrent update of one token (`--recurrence`, packet
    /// GDN-ONE). `None` is the default ([`served_recurrence`]): `OneToken`
    /// under the library math where a row judged it, else `Library`, MLX's
    /// own. One kernel serves every decode step at every width, so a reply
    /// does not depend on what runs beside it.
    pub recurrence: Option<Recurrence>,
    /// One `RT_PROFILE` timing line per sequence step on stderr
    /// (`--step-profile`): build, encode (Metal commands recorded on the host),
    /// GPU wait, write-back and the graph's node count. Off by default; it
    /// changes no token or byte. The M1's per-step profile reads it
    /// (ONE_MIND.md 3.4.5.5, H-FX-5).
    pub step_profile: bool,
    /// Whether a sequence's recurrent state stays the arrays its last step
    /// made, instead of being copied to the snapshot pool every step (packet
    /// RES, ONE_MIND.md 8.4.25). The bytes and the replies are the same.
    pub state_residency: bool,
    /// The draft lane (`--draft`). `None`: no draft is planned and the
    /// executor takes none, which `--draft off` asks for. A server started
    /// without the flag gets [`default_draft`].
    pub draft: Option<DraftLane>,
    /// Prefix reuse (`--prefix`, packet DAG-2b): `Off` (the default) or `Dag`.
    /// The page index is refused: it can hand a block that decode steps wrote
    /// to a prompt that would have prefilled it, and then the bytes differ.
    /// `Dag` passed gate G-DAG-1 on the M1 (ledger R-037, stride 1, one live
    /// sequence); it stays off by default until the gate covers more.
    pub prefix: PrefixChoice,
    /// With `Dag` on a recurrent model: a reuse checkpoint every this many
    /// pages. Reuse ends only where one is kept, so 1 lets it end at any page
    /// edge; each costs one recurrent state per sequence, counted in the
    /// memory plan. Required there and refused anywhere else.
    pub checkpoint_stride: Option<u32>,
    /// Steps in flight (`--pipeline-depth`, packet ASYNC-1). 1 by default:
    /// depth 2 is built and tested on the CPU reference engine only. The
    /// MLX executor's relay and step capture are checked on the M1 by packet
    /// ASYNC-M1; until then depth 2 is opt-in here, and two steps served
    /// are refused with the overlapped step, whose interaction with them
    /// nothing has measured ([`check_overlap`]). A configuration that can
    /// never plan a step ahead is served 1 whatever is asked (F3-CAPTURE).
    pub pipeline_depth: u32,
    /// The scheduler policy (packet SC-7, `--sched-policy`): the same
    /// `DriveConfig::sched_policy` the reference engine's run gets.
    pub sched_policy: om_drive::SchedPolicy,
    /// The file of measured width costs (`--width-costs`, packet INT-4).
    pub width_costs: Option<std::path::PathBuf>,
    /// The directory to spill evicted recurrent checkpoints to and restore
    /// them from (`--restore-points`, stage OFF, ONE_MIND.md §3.4.5.6). It
    /// may hold the restore points of an earlier run. The start makes it
    /// this account's own closed folder (mode 0700) and refuses it unless
    /// every entry in it is this account's own file or directory (packet
    /// HARDEN-1). `None` here is off; the command line gives a run with
    /// reuse a folder of its own (packet SSD-ON).
    pub restore_points: Option<PathBuf>,
    /// Packet SSD-ON: the folder is the server's own, removed with the run.
    pub restore_points_by_default: bool,
    /// Steps between run-journal checkpoints (packet WAL-1,
    /// `--checkpoint-every`, default 1); see `BackendConfig`.
    pub checkpoint_every: u32,
    /// The pieces a recurrent model's prompt is read in (`--piece-tokens`,
    /// packet PIECE-SERVE). `None`: pieces of [`PIECE_TOKENS_DEFAULT`] where they
    /// passed PR-MLX-3 (the library math, no prefix reuse), else one page;
    /// [`served_piece`] says which and why.
    pub piece: Option<PieceChoice>,
}

impl MlxConfig {
    /// Recurrent states of each running sequence in memory beside the
    /// snapshot pool: its last two stay arrays, and a step enqueued ahead has
    /// made one more (packet RES, ONE_MIND.md 8.4.25).
    pub fn states_outside_pool(&self) -> u32 {
        2 * u32::from(self.state_residency) + u32::from(self.overlap)
    }
}

impl Default for MlxConfig {
    fn default() -> Self {
        Self {
            context_tokens: 8192,
            working_reserve_bytes: 1 << 30,
            max_running: None,
            gpu_throughput: false,
            device_budget_bytes: None,
            max_waiting: 128,
            ingress: 64,
            queue: 128,
            regulator: RegulatorChoice::Shadow,
            overlap: true,
            step_program: StepProgram::Off,
            math: Math::Library,
            recurrence: None,
            step_profile: false,
            state_residency: true,
            draft: None,
            prefix: PrefixChoice::Off,
            checkpoint_stride: None,
            pipeline_depth: 1,
            sched_policy: om_drive::SchedPolicy::FcfsLazyLru,
            width_costs: None,
            restore_points: None,
            restore_points_by_default: false,
            checkpoint_every: 1,
            piece: None,
        }
    }
}

fn unproven(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!(
        "server.mlx: {}: {what} ({detail})",
        HoleId::Engine01.code()
    ))
}

impl Proven {
    /// This checkpoint's row and known answer on `device`, or the refusal
    /// that names the device and the devices it has rows on.
    pub fn on(&self, device: AcceleratorKind) -> Result<DeviceProof, OmError> {
        if device == AcceleratorKind::Metal {
            return Ok(DeviceProof {
                device,
                row: self.row,
                kernel_answer: self.kernel_answer,
                run_files: METAL_RUN_FILES,
            });
        }
        self.off_metal
            .iter()
            .find(|p| p.device == device)
            .copied()
            .ok_or_else(|| {
                let has: Vec<&str> = std::iter::once("metal")
                    .chain(self.off_metal.iter().map(|p| p.device.name()))
                    .collect();
                unproven(
                    "this checkpoint has no passing PR-MLX-3 row on this build's device, so it is \
                     not served there",
                    format!(
                        "checkpoint={}, device={}, rows_on={}",
                        self.name,
                        device.name(),
                        has.join("|")
                    ),
                )
            })
    }

    /// The row and known answer of `recurrence` on `device`, or the refusal
    /// that says no row judged that kernel there.
    pub fn judged(
        &self,
        device: AcceleratorKind,
        recurrence: Recurrence,
    ) -> Result<DeviceProof, OmError> {
        match (recurrence, self.one_token) {
            (Recurrence::Library, _) => self.on(device),
            (Recurrence::OneToken, Some(p)) if p.device == device => Ok(p),
            (Recurrence::OneToken, _) => Err(unproven(
                "this checkpoint has no passing PR-MLX-3 row with this recurrent kernel on this \
                 build's device; pass --recurrence library",
                format!(
                    "checkpoint={}, device={}, recurrence={}",
                    self.name,
                    device.name(),
                    recurrence_name(recurrence)
                ),
            )),
        }
    }

    /// The known answer pinned for `device` with `recurrence`
    /// ([`Proven::judged`]).
    pub fn pinned_answer_on(
        &self,
        device: AcceleratorKind,
        recurrence: Recurrence,
    ) -> Result<[u8; 32], OmError> {
        Proven {
            kernel_answer: self.judged(device, recurrence)?.kernel_answer,
            ..*self
        }
        .pinned_answer()
    }

    /// The pinned known answer of MLX's kernel on Metal, as bytes.
    pub fn pinned_answer(&self) -> Result<[u8; 32], OmError> {
        let text = self.kernel_answer;
        unhex(text).ok_or_else(|| {
            OmError::Refused(format!(
                "server.mlx: {}: the pinned known answer is not 64 lowercase hex digits (checkpoint={}, pinned={text})",
                HoleId::KernelPin01.code(),
                self.name
            ))
        })
    }
}

/// The row of a checkpoint, or the refusal that names what is not the row's.
/// The one way to a row: the weights, the configuration and the tokenizer are
/// asked for together, so none can be left unchecked.
pub fn proven(
    checkpoint: &Checkpoint,
    weights_digest: &[u8; 32],
    vocabulary: &Vocabulary,
) -> Result<&'static Proven, OmError> {
    let found = hex(weights_digest);
    let row = PROVEN
        .iter()
        .find(|p| p.weights_digest == found)
        .ok_or_else(|| {
            unproven(
                "this checkpoint has no passing PR-MLX-3 row, so it is not served",
                format!("weights_digest={found}"),
            )
        })?;
    for (what, field, found, pinned) in [
        (
            "configuration, or a weight file's name or size",
            "manifest_fingerprint",
            hex(&checkpoint.manifest_fingerprint),
            row.manifest_fingerprint,
        ),
        (
            "tokenizer",
            "vocabulary_digest",
            hex(vocabulary.digest()),
            row.vocabulary_digest,
        ),
    ] {
        if found != pinned {
            return Err(unproven(
                &format!("the weights are a proven checkpoint's, but not its {what}"),
                format!(
                    "checkpoint={}, row={}, {field}={found}, proven={pinned}",
                    row.name, row.row
                ),
            ));
        }
    }
    Ok(row)
}

/// Refuses a build that cannot run what the rows proved.
pub fn check_build(linked: Option<&str>) -> Result<(), OmError> {
    match linked {
        None => Err(unproven(
            "this build has no MLX executor; build om-server with --features mlx",
            "feature=off",
        )),
        Some(v) if v != PROVEN_MLX_VERSION => Err(unproven(
            "this build links another MLX than the PR-MLX-3 rows were taken on",
            format!("linked={v}, proven={PROVEN_MLX_VERSION}"),
        )),
        Some(_) => Ok(()),
    }
}

// ------------------------------------------------------------- kernels

/// What `rt_mlx_model_executor.cpp` runs for `operation` in `band` under
/// `read`, read from its code; `None` for an operation it does not run.
///
/// - `linear` hands one row to `mx::quantized_matmul` (MLX `qmv_fast`); a
///   prefill chunk of 2 to [`DISPATCH_ROWS_MAX`] rows to it too, where MLX
///   picks a kernel per matrix ([`KernelVariant::MlxQmatmulDispatch`]); a
///   longer chunk to it, where every matrix goes to `qmm` or `qmm_splitk`;
///   two or more decode rows to `linear_rows` (`rt_qmv_rows`), which the
///   executor turns on only under the paged read (`rows_`).
/// - The head reads the last row of a single-sequence pass only
///   (`build_step` in `rt_mlx_model_executor.cpp`: `linear(last, ...)`, one
///   row, so MLX `qmv_fast`) in every prefill chunk and lone decode row; in a
///   joint decode pass it is `linear_rows` like every matrix.
/// - `paged_step` is the paged read with one query row and a context before
///   it: every decode row, every row of a verify pass, and a one-token
///   prefill chunk that follows another (a context of two or more after it).
///   Every other pass gathers and runs MLX's attention.
///
/// [`served_kernels`] refuses a selection that is not this: the registry
/// and the executor must name the same kernel for every band served.
///
/// Off Metal (the MLX CPU and CUDA devices, packet PORT-1) no variant names
/// what MLX runs for `linear` and the head: R-052, PR-MLX-3 judged on the CPU
/// build, failed, and no CUDA row exists. So they have none here and serving
/// is refused (H-KERNEL-01). The paged read and `rt_qmv_rows` are Metal
/// kernels a non-Metal build refuses.
pub fn executor_runs(
    device: AcceleratorKind,
    read: AttnRead,
    operation: Operation,
    band: Band,
) -> Option<KernelVariant> {
    use KernelVariant::*;
    if device != AcceleratorKind::Metal {
        return Some(match operation {
            Operation::Linear | Operation::Head => return None,
            Operation::AttentionPaged if read == AttnRead::GatherSdpa => MlxSdpa,
            Operation::AttentionPaged => return None,
            Operation::Embed => MlxEmbed,
            Operation::Norm => MlxRmsNorm,
            Operation::Position => MlxRope,
            Operation::GatedDeltaUpdate => MlxGatedDelta,
            Operation::Activation => MlxSwiglu,
            Operation::Sample => MlxArgmax,
            Operation::AttentionSliding
            | Operation::Mamba2Update
            | Operation::MoeRoute
            | Operation::MoeExperts => return None,
        });
    }
    let one_row = band.rows().range() == (1, 1);
    let decode = matches!(band.phase(), Phase::Decode | Phase::Verify);
    let held_before = band.context().range().0 >= 2;
    let paged = read == AttnRead::PagedDecode && read_row_by_row(band) && held_before;
    Some(match operation {
        Operation::Embed => MlxEmbed,
        Operation::Norm => MlxRmsNorm,
        Operation::Linear | Operation::Head if one_row => MlxQmv,
        Operation::Linear | Operation::Head if decode && read == AttnRead::PagedDecode => RtQmvRows,
        Operation::Linear | Operation::Head if decode => MlxQmv,
        Operation::Head => MlxQmv,
        Operation::Linear if band.rows().range().1 <= DISPATCH_ROWS_MAX => MlxQmatmulDispatch,
        Operation::Linear => MlxQmm,
        Operation::Position => MlxRope,
        Operation::AttentionPaged if paged => RtPagedSdpa,
        Operation::AttentionPaged => MlxSdpa,
        Operation::GatedDeltaUpdate => MlxGatedDelta,
        Operation::Activation => MlxSwiglu,
        Operation::Sample => MlxArgmax,
        Operation::AttentionSliding
        | Operation::Mamba2Update
        | Operation::MoeRoute
        | Operation::MoeExperts => return None,
    })
}

/// The most rows of a prefill chunk for which MLX 0.32.5 may still give a
/// matrix to a kernel other than `qmm`: `dispatch_qmm_t` sends up to 16 rows
/// to `qmv_mma` for a matrix that passes its gate (`quantized.cpp`
/// 2226-2229, read in `evidence/intake/qmv-rows/AUDIT.txt` §3), and the
/// largest vector limit on the M1 is 14 (`quantized.cpp` 108-120). From 17
/// rows every matrix goes to `qmm` or `qmm_splitk`. A fact of the MLX
/// release the executor links, not of a model.
pub const DISPATCH_ROWS_MAX: u32 = 16;

/// Whether each query row of a pass in `band` is read alone: every decode
/// pass, every verify pass (`build_verify`), and a prefill pass of one row.
fn read_row_by_row(band: Band) -> bool {
    band.phase() != Phase::PrefillChunk || band.rows().range() == (1, 1)
}

/// The served kernels of one checkpoint on one machine: for every served
/// band, the variant `select` chose for each operation the model needs, and
/// the attention read that makes the executor run exactly those.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServedKernels {
    pub bands: Vec<(Band, Vec<(Operation, KernelVariant)>)>,
    pub attn_read: AttnRead,
    /// The machine's certification key and the rows read on it (AI-S2).
    pub certified: Certified,
}

impl ServedKernels {
    /// The same kernels with `recurrence` named wherever a pass updates a
    /// recurrent state one token at a time: every decode and verify row, and
    /// a prefill chunk of one (`recur` in `rt_mlx_model_executor.cpp`). The
    /// registry names MLX's kernel for all of them.
    pub fn with_recurrence(mut self, recurrence: Recurrence) -> ServedKernels {
        for (band, chosen) in &mut self.bands {
            if !read_row_by_row(*band) {
                continue;
            }
            for (_, variant) in chosen
                .iter_mut()
                .filter(|(o, _)| *o == Operation::GatedDeltaUpdate)
            {
                *variant = match recurrence {
                    Recurrence::Library => KernelVariant::MlxGatedDelta,
                    Recurrence::OneToken => KernelVariant::RtGdnOne,
                };
            }
        }
        self
    }

    /// The rows read on this machine's key: a line of the start line, of
    /// `GET /v1/engine` and of a run's record. Which engine they were read on
    /// is [`Self::engine_line`]'s to say.
    fn line(&self) -> AttachFact {
        AttachFact::new(
            "parity_receipts",
            self.certified.receipts.join("|"),
            format!("rule AI-S2, key {}", self.certified.key),
        )
    }

    /// Which of those rows prove the engine this build runs. Not in a run's
    /// record, which holds the build itself (`engine_build`).
    fn engine_line(&self) -> AttachFact {
        AttachFact::new(
            "parity_of_this_engine",
            on_this_engine(&self.certified.receipts),
            format!(
                "each row's native sources against this build's {}",
                native_sources(om_engine_sys::ENGINE_BUILD)
                    .map_or("not known".to_owned(), |d| d.to_string())
            ),
        )
    }

    /// The variants as the step receipts name them (K-R3). The executor
    /// counts no bytes per kernel, so each kernel's bytes read is the named
    /// hole `no_per_kernel_counters` (K-R8).
    pub fn binding(&self) -> Result<om_core::KernelBinding, OmError> {
        om_core::KernelBinding::new(
            self.bands
                .iter()
                .map(|(band, chosen)| {
                    let mut list: Vec<KernelChoice> = chosen
                        .iter()
                        .map(|(o, v)| KernelChoice {
                            operation: o.id(),
                            variant: v.id(),
                            bytes_read: Reported::NotReported(
                                NotReportedReason::NoPerKernelCounters,
                            ),
                        })
                        .collect();
                    list.sort_by_key(|k| k.operation);
                    (band.id(), list)
                })
                .collect::<Vec<(BandId, Vec<KernelChoice>)>>(),
        )
    }
}

/// `rows` of the ledger, parted by whether they were read on the native
/// sources this build was compiled from ([`Standing`]).
pub(crate) fn on_this_engine(rows: &[&'static str]) -> String {
    match native_sources(om_engine_sys::ENGINE_BUILD) {
        Ok(here) => Standing::of(rows, &here).to_string(),
        Err(e) => format!("not known: {e}"),
    }
}

/// Refuses a process that tells MLX its GPU is another than the device says.
/// MLX picks kernels by the name in `MLX_METAL_GPU_ARCH` when it is set, and
/// the certification key is the device's own name, so the rows would be read
/// for kernels that do not run.
fn check_told_arch(
    told: Option<&str>,
    arch: &Result<Option<AcceleratorArch>, OmError>,
) -> Result<(), OmError> {
    let Some(told) = told.filter(|t| !t.is_empty()) else {
        return Ok(());
    };
    let device = match arch {
        Ok(Some(a)) if a.kind == AcceleratorKind::Metal => a.arch_id.as_ref(),
        // No Metal device: MLX does not read the name.
        _ => return Ok(()),
    };
    if device.is_some_and(|d| d.as_str() == told) {
        return Ok(());
    }
    Err(OmError::Refused(format!(
        "server.mlx: MLX is told another GPU than the device names, so it may run kernels no \
         parity row was read on; unset MLX_METAL_GPU_ARCH (told={told}, device={})",
        device.map_or("not-reported", |d| d.as_str())
    )))
}

/// Binds the served kernels through the registry (K-R3, K-R6): every
/// operation `facts` needs, in every [`served_bands`] band of a page of
/// `page_tokens`, for serving on `machine`. Refuses by name, with the hole, the first band an operation
/// has no single fit in; refuses, in the words of `om-server intel`, a device
/// whose arch no certifying row was read on ([`certify_bound`], AI-S2, asked
/// of the arch probe's answer `arch`); refuses a model whose decode passes
/// would need two attention reads; refuses a model whose stated element type
/// the bound kernels do not store (AI-K3, [`bound_storage`]); and refuses a selection the executor would not run
/// ([`executor_runs`]), naming the band, the operation and both variants.
pub fn served_kernels(
    machine: &Machine<'_>,
    arch: &Result<Option<AcceleratorArch>, OmError>,
    facts: &ModelFacts,
    page_tokens: u32,
) -> Result<ServedKernels, OmError> {
    let model_needs = needs(facts).map_err(|e| match e.hole() {
        Some(hole) => OmError::Refused(format!("server.mlx: {}: {e}", hole.code())),
        None => OmError::Refused(format!("server.mlx: {e}")),
    })?;
    let registry = Registry::shipped()?;
    let bound = bind_bands(
        &registry,
        machine,
        &model_needs,
        Purpose::Serve,
        &served_bands(page_tokens),
    )
    .map_err(|e| {
        OmError::Refused(format!(
            "server.mlx: {}: a band the server steps in has no served kernel for an operation \
             the model needs ({e})",
            e.hole().code()
        ))
    })?;
    let certified = certify_bound(machine.substrate, arch, &bound)?;
    executor_stores(bound_storage(facts, &bound)?)?;
    // The read is one setting of the executor: the decode attention chosen
    // decides it.
    let attn_read = match bound
        .iter()
        .filter(|(b, _)| b.phase() == Phase::Decode)
        .flat_map(|(_, chosen)| chosen.iter())
        .find(|(o, _)| *o == Operation::AttentionPaged)
    {
        None => AttnRead::PagedDecode,
        Some((_, e)) if e.variant == KernelVariant::RtPagedSdpa => AttnRead::PagedDecode,
        Some(_) => AttnRead::GatherSdpa,
    };
    // Every served entry runs on a device, so a binding exists only with one.
    let device = machine.accelerator.map(|a| a.kind).ok_or_else(|| {
        OmError::Refused(
            "server.mlx: the registry bound MLX kernels on a machine whose record holds no \
             device"
                .to_owned(),
        )
    })?;
    agree(&bound, device, attn_read, certified)
}

/// Refuses kernels registered as keeping a pool in another element type than
/// the executor's ([`EXECUTOR_POOLS`]): the plan would size a pool that is
/// not the one allocated.
fn executor_stores(bound: Storage) -> Result<(), OmError> {
    for (pool, registered, executor) in [
        ("K/V pages", bound.kv, EXECUTOR_POOLS.pages),
        ("recurrent state", bound.state, EXECUTOR_POOLS.state),
    ] {
        if let Some(registered) = registered.filter(|t| *t != executor) {
            return Err(OmError::Refused(format!(
                "server.mlx: the registry's kernels store the {pool} in another element type \
                 than the executor (registry={}, executor={}, {EXECUTOR_POOLS_SITE})",
                registered.name(),
                executor.name()
            )));
        }
    }
    Ok(())
}

/// The kernels `bound` names, once each is what the executor runs under
/// `attn_read` ([`executor_runs`]); otherwise refused naming the band, the
/// operation, both variants and the read.
fn agree(
    bound: &BoundBands<'_>,
    device: AcceleratorKind,
    attn_read: AttnRead,
    certified: Certified,
) -> Result<ServedKernels, OmError> {
    let mut out = Vec::with_capacity(bound.len());
    for (band, chosen) in bound {
        let mut list = Vec::with_capacity(chosen.len());
        for (operation, entry) in chosen {
            let runs = executor_runs(device, attn_read, *operation, *band);
            if runs != Some(entry.variant) {
                return Err(OmError::Refused(format!(
                    "server.mlx: the registry chose a kernel the executor does not run in this \
                     band (band=[{band}], operation={operation}, chosen={}, executor={}, \
                     device={}, attn_read={attn_read:?})",
                    entry.variant,
                    runs.map_or("none", KernelVariant::name),
                    device.name()
                )));
            }
            list.push((*operation, entry.variant));
        }
        out.push((*band, list));
    }
    Ok(ServedKernels {
        bands: out,
        attn_read,
        certified,
    })
}

/// A checkpoint that may be served, read and hashed.
#[derive(Clone, Debug)]
pub struct Attached {
    pub identity: Identity,
    pub spec: EngineSpec,
    pub proof: &'static Proven,
    /// The checkpoint's row on the device this build runs on.
    pub device_proof: DeviceProof,
    /// Bytes of the tensors the executor reads
    /// ([`om_discover::Checkpoint::read_bytes`]).
    pub weights_bytes: u64,
    /// The kernels bound for every served band ([`served_kernels`]).
    pub kernels: ServedKernels,
    /// What the backend is attached with, each value with its source.
    pub facts: MlxFacts,
}

/// The executor's settings for a checkpoint attached with `facts`: the paged
/// read and the expert path of the PR-MLX-3 runs (`setting paged-decode`,
/// `moe_path decode-fast` in their run files), and the towers the facts
/// leave unread.
pub fn settings(facts: &MlxFacts) -> MlxSettings {
    MlxSettings {
        attn_read: AttnRead::PagedDecode,
        moe_path: MoePath::DecodeFast,
        profile: false,
        test_arm: TestArm::Off,
        recurrence: Default::default(),
        math: Math::Library,
        ignored_prefixes: facts.ignored_prefixes.value.clone(),
    }
}

/// What a checkpoint's own files and its row say of it.
pub(crate) struct Read {
    pub(crate) proof: &'static Proven,
    pub(crate) weights: WeightsDesc,
    pub(crate) facts: MlxFacts,
    /// Bytes of the tensors the executor reads: the towers it is told to
    /// leave unread are not in it.
    pub(crate) weights_bytes: u64,
}

/// The row of the checkpoint ([`proven`]), its weights descriptor, and the
/// facts and weight bytes it is planned with. The server's attach,
/// `om-server intel` and `om-tap` take them from here.
pub(crate) fn checkpoint_facts(
    checkpoint: &Checkpoint,
    weights_digest: &[u8; 32],
    vocabulary: &Vocabulary,
) -> Result<Read, OmError> {
    read_checkpoint(checkpoint, proven(checkpoint, weights_digest, vocabulary)?)
}

/// [`checkpoint_facts`] of a checkpoint whose row is found.
fn read_checkpoint(checkpoint: &Checkpoint, proof: &'static Proven) -> Result<Read, OmError> {
    let weights = checkpoint.weights()?;
    let mut facts = read_facts(&checkpoint.towers(&weights.prefix)?, proof)?;
    facts.gated_delta = weights.gated_delta;
    Ok(Read {
        proof,
        weights_bytes: checkpoint.read_bytes(&facts.ignored_prefixes.value),
        weights,
        facts,
    })
}

/// What an attach reads of a test's own files, which are no proven checkpoint's.
#[cfg(test)]
pub(crate) fn read_unproven(checkpoint: &Checkpoint) -> Read {
    read_checkpoint(checkpoint, &PROVEN[0]).unwrap()
}

/// The row and known answer of `device` with `recurrence`, and `facts` naming
/// that row as the page size's source (the size is the same in every row of a
/// checkpoint).
pub(crate) fn on_device(
    proof: &'static Proven,
    mut facts: MlxFacts,
    device: AcceleratorKind,
    recurrence: Recurrence,
) -> Result<(DeviceProof, MlxFacts), OmError> {
    let device_proof = proof.judged(device, recurrence)?;
    facts.page_tokens.source = Source::Proof {
        row: device_proof.row,
        field: "page_tokens",
        files: device_proof.run_files,
    };
    Ok((device_proof, facts))
}

/// The recurrent kernel served when none is asked for: the one-token kernel
/// under the library math on a device where a row judged it, else MLX's. The
/// other maths were judged with MLX's kernel or have a recurrence of their own.
pub fn served_recurrence(proof: &Proven, device: AcceleratorKind, math: Math) -> Recurrence {
    match proof.one_token {
        Some(p) if p.device == device && math == Math::Library => Recurrence::OneToken,
        _ => Recurrence::Library,
    }
}

impl Attached {
    /// The same checkpoint with this recurrent kernel, and the row and known
    /// answer that judged it.
    pub fn with_recurrence(mut self, recurrence: Recurrence) -> Result<Attached, OmError> {
        let device = self.device_proof.device;
        (self.device_proof, self.facts) = on_device(self.proof, self.facts, device, recurrence)?;
        self.kernels = self.kernels.with_recurrence(recurrence);
        let answer = self.proof.pinned_answer_on(device, recurrence)?;
        if let Executor::Mlx(source) = &mut self.spec.executor {
            source.settings.recurrence = recurrence;
            source.kernel_answer = Some(answer);
        }
        Ok(self)
    }
}

/// The recurrent kernel a run was served with, from its record. A run that
/// states none was made before there was a choice, with MLX's.
pub fn recorded_recurrence(run_dir: &Path) -> Result<Recurrence, OmError> {
    let recorded = om_drive::run::recorded_activation(run_dir)?;
    match recorded.as_ref().and_then(|a| a.get("recurrence")) {
        None => Ok(Recurrence::Library),
        Some(e) => parse_recurrence(&e.value)
            .map_err(|why| OmError::Refused(format!("server.mlx: the run's record: {why}"))),
    }
}

/// Reads the folder, hashes its weight files and attaches the identity.
/// Refuses an unproven checkpoint before anything is planned or loaded. The
/// recurrent kernel is the default of [`served_recurrence`];
/// [`Attached::with_recurrence`] takes another.
pub fn attach_checkpoint(dir: &Path) -> Result<Attached, OmError> {
    check_build(LINKED_MLX_VERSION)?;
    let checkpoint = discover(dir)?;
    let vocabulary = vocabulary(dir)?;
    let weights_digest = checkpoint.weights_digest()?;
    let Read {
        proof,
        weights,
        facts,
        weights_bytes,
    } = checkpoint_facts(&checkpoint, &weights_digest, &vocabulary)?;
    // The served kernels, chosen through the registry for this machine
    // (K-R3); the executor's attention read follows from the choice.
    let substrate = om_engine_sys::describe()?;
    let accelerator = om_engine_sys::describe_accelerator()?;
    let arch = om_engine_sys::describe_accelerator_arch();
    let told = std::env::var_os("MLX_METAL_GPU_ARCH");
    check_told_arch(told.as_ref().map(|t| t.to_string_lossy()).as_deref(), &arch)?;
    let kernels = served_kernels(
        &Machine {
            substrate: &substrate,
            accelerator: accelerator.as_ref(),
        },
        &arch,
        &checkpoint.description.facts(),
        served_rows(facts.page_tokens.value),
    )?;
    let device = accelerator.as_ref().map(|a| a.kind).ok_or_else(|| {
        OmError::Refused("server.mlx: kernels were bound with no device in the record".to_owned())
    })?;
    let recurrence = served_recurrence(proof, device, Math::Library);
    let kernels = kernels.with_recurrence(recurrence);
    let (device_proof, facts) = on_device(proof, facts, device, recurrence)?;
    let mut elements = ElementTypes::for_model(
        &checkpoint.description.facts(),
        KernelTypes {
            store: facts.kv_dtype.value,
            activation: facts.kv_dtype.value,
            accumulation: Dtype::F32,
        },
    );
    // `for_model` states one type for pages and state; this executor has two.
    if elements.state != Fact::NotApplicable {
        elements.state = Fact::Known(facts.state_dtype.value);
    }
    let identity = Identity::attach(Attach {
        weights_digest,
        vocabulary: &vocabulary,
        template: &template(dir)?,
        model: ModelSource::Description(&checkpoint.description),
        extras: GeometryExtras::UNKNOWN,
        elements,
        profile: NumericProfile {
            kernel_family: KernelFamily::MlxGeneric,
            math_class: MathClass::MlxLazyGraph,
        },
        adapter: AdapterDigest::NONE,
    })?;
    Ok(Attached {
        identity,
        spec: EngineSpec {
            executor: Executor::Mlx(Box::new(MlxSource {
                dir: checkpoint.dir,
                files: checkpoint.files,
                stated_conventions: weights.conventions.clone(),
                weights,
                weights_digest,
                kernel_answer: Some(proof.pinned_answer_on(device, recurrence)?),
                // The read follows the kernels bound through the registry
                // (`served_kernels`); the rest is what the facts give.
                settings: MlxSettings {
                    attn_read: kernels.attn_read,
                    recurrence,
                    ..settings(&facts)
                },
                // Serving sets these from its own flags. `verify-run` leaves
                // the overlapped step off (it changes no bit) and residency
                // off, so a record is replayed with every state in its pool
                // row; it sets the step program from its own --step-program:
                // a record served through the program is replayed through it,
                // since a program keeps the lazy step's tokens but not always
                // the last bits of its state (test_mlx_step_program, CI
                // 2026-12-19).
                overlap: false,
                state_residency: false,
                step_program: StepProgram::Off,
                // and the math from its own --math: the pinned and the
                // library ops are different computations.
                math: Math::Library,
                // No bound is stated yet: that waits on H-MEM-1 (ONE_MIND.md
                // 8.4.22). MLX's default stands.
                cache_limit_bytes: None,
            })),
            model: checkpoint.description,
            kv_dtype: facts.kv_dtype.value,
            // Every step receipt names the variants of its band (K-R3).
            kernels: Some(kernels.binding()?),
            // Serving and `verify-run` set it from their --draft.
            draft: None,
        },
        proof,
        device_proof,
        weights_bytes,
        kernels,
        facts,
    })
}

/// A scheduler configuration, where its running width came from, and the
/// memory it was sized against (rule AI-M0).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Planned {
    pub sched: SchedulerConfig,
    pub max_running: Sourced<u32>,
    pub budget: DeviceBudget,
    /// What the plan counts, part by part. The page pool and the snapshot
    /// store are as the executor allocates them, one array each.
    pub memory: PlannedMemory,
    /// The largest buffer the device reports.
    pub max_buffer_bytes: Option<u64>,
    /// Packet PIECE-SERVE. The pieces a recurrent model's prompt is read in
    /// (`None`: one page a piece), with where the choice came from.
    pub piece_tokens: Sourced<Option<u32>>,
}

impl Planned {
    /// The plan's facts as lines, for the start line and `GET /v1/engine`.
    pub fn lines(&self) -> Vec<AttachFact> {
        let line = |name: &str, value: String, source: Source| {
            AttachFact::new(name, value, source.to_string())
        };
        let plan = |rule: &str| Source::Plan {
            rule: rule.to_string(),
        };
        let m0 = RuleId::M0;
        let budget = match self.budget.evidence {
            Evidence::Declared => Source::Operator {
                flag: "--device-budget (rule AI-M0, declared)",
            },
            e => plan(&format!(
                "rule {m0}, {}: the working set the device reports",
                e.name()
            )),
        };
        let pool = plan(&format!("one array, held to max_buffer_bytes (rule {m0})"));
        let mut lines = vec![
            line(
                "max_running",
                self.max_running.value.to_string(),
                self.max_running.source.clone(),
            ),
            line("device_budget_bytes", self.budget.bytes.to_string(), budget),
            line(
                "working_reserve_bytes",
                self.memory.working_reserve_bytes.to_string(),
                plan("kept free for the forward pass, --working-reserve; unmeasured (H-CALIB-01)"),
            ),
            line(
                "page_count",
                self.sched.page_count.to_string(),
                plan("max_running x the pages of one context"),
            ),
            line(
                "snapshot_count",
                self.sched.snapshot_count.to_string(),
                plan("max_running x the snapshots of one sequence"),
            ),
            line(
                "page_pool_bytes",
                self.memory.page_pool_bytes.to_string(),
                pool.clone(),
            ),
            line(
                "snapshot_store_bytes",
                self.memory.snapshot_store_bytes.to_string(),
                pool,
            ),
            line(
                "max_buffer_bytes",
                self.max_buffer_bytes
                    .map_or("not reported".to_string(), |n| n.to_string()),
                plan("the largest buffer the device reports"),
            ),
            line(
                "piece_tokens",
                self.piece_tokens
                    .value
                    .map_or("page".to_string(), |n| n.to_string()),
                self.piece_tokens.source.clone(),
            ),
        ];
        let unchecked = self
            .max_buffer_bytes
            .is_none()
            .then_some(Note::BufferLimitUnreported);
        lines.extend(
            std::iter::once(Note::NoBudgetMargin)
                .chain(unchecked)
                .map(|n| line("note", n.to_string(), plan(&format!("rule {m0}")))),
        );
        lines
    }
}

/// Packet PIECE-SERVE. The pieces a recurrent model's prompt is read in, with
/// where the choice came from; `None` is one page a piece. Pieces of
/// [`PIECE_TOKENS_DEFAULT`] are the default where PIECE-256 proved them: under
/// the library math with no prefix reuse. Under the typed DAG with a
/// checkpoint at every page edge (the scheduler's rule for pieces, refusal
/// `ConfigPieces`) the default is a page and a piece is taken when asked,
/// since the judge reused nothing. Elsewhere the default is a page, and a
/// piece the operator asks for is refused by name, as is one that is not a
/// whole number of pages or is longer than [`PIECE_TOKENS_MAX`]. A model with no recurrent layer is read
/// in chunks of `prefill_chunk`, so pieces do not apply to it.
pub fn served_piece(
    cfg: &MlxConfig,
    has_recurrent: bool,
    page_tokens: u32,
) -> Result<Sourced<Option<u32>>, OmError> {
    let plan = |value: Option<u32>, rule: String| Sourced {
        value,
        source: Source::Plan { rule },
    };
    let asked = match cfg.piece {
        Some(PieceChoice::Page) => {
            return Ok(Sourced {
                value: None,
                source: Source::Operator {
                    flag: "--piece-tokens page",
                },
            })
        }
        Some(PieceChoice::Tokens(n)) => Some(n),
        None => None,
    };
    if !has_recurrent {
        return match asked {
            None => Ok(plan(
                None,
                "no recurrent layer, so the prefill chunk is a page".to_string(),
            )),
            Some(n) => Err(OmError::Refused(format!(
                "server.mlx: pieces are a recurrent model's plan and this model has no recurrent \
                 layer (piece_tokens={n})"
            ))),
        };
    }
    let unproven = if cfg.math != Math::Library {
        Some(format!(
            "PIECE-PARITY proved pieces under the library math only (math={})",
            math_name(cfg.math)
        ))
    } else if cfg.prefix != PrefixChoice::Off
        && !(cfg.prefix == PrefixChoice::Dag && cfg.checkpoint_stride == Some(1))
    {
        Some(format!(
            "under prefix reuse a piece ends where a state may be kept, which needs the typed DAG \
             with one at every page edge (prefix={:?}, checkpoint_stride={})",
            cfg.prefix,
            cfg.checkpoint_stride
                .map_or("absent".to_string(), |s| s.to_string())
        ))
    } else if page_tokens == 0 || !PIECE_TOKENS_MAX.is_multiple_of(page_tokens) {
        Some(format!(
            "a piece is a whole number of pages (page_tokens={page_tokens}, \
             piece_tokens_max={PIECE_TOKENS_MAX})"
        ))
    } else {
        None
    };
    match (asked, unproven) {
        (None, Some(why)) => Ok(plan(None, format!("one page a piece, since {why}"))),
        (None, None) if page_tokens >= PIECE_TOKENS_DEFAULT => Ok(plan(
            None,
            "one page a piece, since a page is as long as the default piece".to_string(),
        )),
        // The scheduler resumes a reused prompt in the pieces a fresh one is
        // read in (PIECE-SCHED), but PIECE-PARITY read prompts with nothing
        // reused: taken when asked, not the default.
        (None, None) if cfg.prefix != PrefixChoice::Off => Ok(plan(
            None,
            "one page a piece, since PIECE-PARITY read prompts with nothing reused; under the \
             typed DAG pieces are served when asked (--piece-tokens)"
                .to_string(),
        )),
        (None, None) => Ok(plan(
            Some(PIECE_TOKENS_DEFAULT),
            "pieces of up to 256 tokens, also cut at the last page edge inside each span \
             (PR-PIECE-PLAN; PR-MLX-3 passed on GitHub's hosted M1, packet PIECE-256)"
                .to_string(),
        )),
        (Some(n), Some(why)) => Err(OmError::Refused(format!(
            "server.mlx: --piece-tokens {n} is not served here: {why}; pass --piece-tokens page"
        ))),
        (Some(n), None) => {
            if n == 0 || !n.is_multiple_of(page_tokens) || n > PIECE_TOKENS_MAX {
                return Err(OmError::Refused(format!(
                    "server.mlx: a piece is a whole number of pages and at most the longest piece \
                     PR-MLX-3 passed on (piece_tokens={n}, page_tokens={page_tokens}, \
                     piece_tokens_max={PIECE_TOKENS_MAX})"
                )));
            }
            Ok(Sourced {
                value: (n > page_tokens).then_some(n),
                source: Source::Operator {
                    flag: "--piece-tokens",
                },
            })
        }
    }
}

/// The plan `serve` starts with on `device`: the width from the device
/// budget, the settings that make a reply independent of the load (module
/// documentation), and each figure with its source. `model` is the
/// checkpoint's description, `facts` what it was attached with.
/// `om-server intel --purpose serve` prints this same plan.
pub fn plan_sourced(
    model: &ModelFacts,
    facts: &MlxFacts,
    weights_bytes: u64,
    device: Option<&Accelerator>,
    cfg: &MlxConfig,
) -> Result<Planned, OmError> {
    if cfg.gpu_throughput && (cfg.max_running.is_some() || cfg.math == Math::Fixed) {
        return Err(OmError::Refused(
            "--gpu-throughput sizes the batch automatically and needs row kernels; omit --max-running and --math fixed".into(),
        ));
    }
    let working_set_bytes = device.and_then(|d| d.working_set_bytes);
    let max_buffer_bytes = device.and_then(|d| d.max_buffer_bytes);
    let page_tokens = facts.page_tokens.value;
    if page_tokens == 0 || !page_tokens.is_multiple_of(om_intel::PAGE_TOKENS) {
        return Err(OmError::Refused(format!(
            "server.mlx: the memory plan counts in om-intel's pages, so a page must hold a whole \
             number of them, at least one (page_tokens={page_tokens}, intel_page_tokens={}, \
             source={})",
            om_intel::PAGE_TOKENS,
            facts.page_tokens.source
        )));
    }
    let has_recurrent = model.has_recurrent();
    let context_pages = cfg.context_tokens.div_ceil(page_tokens).max(1);
    // Packet DAG-2b. The stride of reuse checkpoints, in this module's pages.
    let reuse_stride =
        match (cfg.prefix, has_recurrent, cfg.checkpoint_stride) {
            (PrefixChoice::Pages, _, _) => return Err(OmError::Refused(
                "server.mlx: the page index can hand a block that decode steps wrote to a prompt \
                 that would have prefilled it, and the bytes differ; use the typed DAG \
                 (prefix=pages, need=off|dag)"
                    .into(),
            )),
            (PrefixChoice::Dag, true, None | Some(0)) => {
                return Err(OmError::Refused(
                    "server.mlx: reuse on a recurrent model ends only where a checkpoint is kept; \
                 state the stride in pages (prefix=dag, checkpoint_stride=absent)"
                        .into(),
                ))
            }
            (PrefixChoice::Dag, true, Some(s)) => Some(s),
            (_, _, Some(s)) => {
                return Err(OmError::Refused(format!(
                    "server.mlx: a checkpoint stride does nothing here; it serves reuse under the \
                 typed DAG on a recurrent model (prefix={:?}, recurrent={has_recurrent}, \
                 checkpoint_stride={s})",
                    cfg.prefix
                )))
            }
            (_, _, None) => None,
        };
    // Packet PIECE-SERVE, after the reuse refusals so theirs come first.
    let piece = served_piece(cfg, has_recurrent, page_tokens)?;
    // `om-intel` counts in pages of its own size, so it is given whole pages of
    // this one.
    let reserved_tokens = context_pages.saturating_mul(page_tokens);
    let intel_stride = |pages: u32| pages.saturating_mul(page_tokens) / om_intel::PAGE_TOKENS;
    let budget = device_budget(working_set_bytes, cfg.device_budget_bytes)?;
    let memory = size_memory(
        model,
        facts.layout(model, cfg.math)?,
        &Operator {
            purpose: Purpose::Serve,
            context_tokens: reserved_tokens,
            device_budget_bytes: Some(budget.bytes),
            working_reserve_bytes: Some(cfg.working_reserve_bytes),
            weights_bytes: Some(weights_bytes),
            max_running: cfg.max_running,
            prefix_reuse: cfg.prefix != PrefixChoice::Off,
            checkpoint_stride: reuse_stride.map(intel_stride),
            states_outside_pool: cfg.states_outside_pool(),
        },
    )?;
    // Each sequence's rows of the snapshot pool, as the memory plan counted
    // them: its in-flight pair, and under the DAG its reuse checkpoints.
    let per_sequence_snapshots =
        u32::try_from(memory.in_flight_snapshots + memory.reuse_checkpoints).map_err(|_| {
            OmError::Refused(format!(
                "server.mlx: snapshots per sequence are above 32 bits (reuse_checkpoints={})",
                memory.reuse_checkpoints
            ))
        })?;
    // AI-M0's buffer clause. What one sequence puts in each pool, by the
    // plan's own page and snapshot, and the sequences one buffer of the device
    // then holds.
    let page_sequence_bytes = per_sequence_bytes(reserved_tokens, memory.page_bytes, 0, 0);
    let state_sequence_bytes =
        u64::from(per_sequence_snapshots).saturating_mul(memory.snapshot_bytes);
    let tightest = max_buffer_bytes.and_then(|limit| {
        [
            ("page pool", page_sequence_bytes),
            ("snapshot store", state_sequence_bytes),
        ]
        .into_iter()
        .filter(|(_, each)| *each > 0)
        .map(|(pool, each)| (fit(limit, each), pool, each, limit))
        .min_by_key(|t| t.0)
    });
    let (cap, why) = if cfg.math == Math::Fixed {
        (
            FIXED_DEFAULT_MAX_RUNNING,
            "--math fixed runs each row alone",
        )
    } else {
        (DEFAULT_MAX_RUNNING, "one GPU decode pass")
    };
    let mut max_running = match cfg.max_running {
        Some(n) => Sourced {
            value: n,
            source: Source::Operator {
                flag: "--max-running",
            },
        },
        None if memory.max_running < cap => Sourced {
            value: memory.max_running,
            source: Source::Plan {
                rule: format!(
                    "what the device budget holds (usable_bytes={}, per_sequence_bytes={})",
                    memory.usable_bytes, memory.per_sequence_bytes
                ),
            },
        },
        None => Sourced {
            value: cap,
            source: Source::Plan {
                rule: format!("the default cap, {why} (fits={})", memory.max_running),
            },
        },
    };
    // The buffer clause lowers a width the rules chose; one the operator
    // stated is refused.
    let asked = u64::from(max_running.value);
    if let Some((holds, pool, each, limit)) = tightest.filter(|t| asked > t.0) {
        let why = format!(
            "the {pool} is one array and {asked} sequences of {each} bytes are {} bytes, above \
             the device's largest buffer (max_buffer_bytes={limit})",
            asked.saturating_mul(each)
        );
        if cfg.max_running.is_some() || holds < u64::from(MIN_RUNNING) {
            return Err(OmError::Refused(format!(
                "server.mlx: {}: {why}",
                RuleId::M0
            )));
        }
        max_running = Sourced {
            // Below the width asked about, which is 32 bits.
            value: holds as u32,
            source: Source::Plan {
                rule: format!("rule {}: {why}", RuleId::M0),
            },
        };
    }
    let sourced_width = max_running.clone();
    let max_running = max_running.value;
    if max_running < MIN_RUNNING {
        return Err(OmError::Refused(format!(
            "server.mlx: the server batches at least {MIN_RUNNING} sequences (max_running={max_running}, \
             fits={}, context_tokens={}, per_sequence_bytes={}, usable_bytes={})",
            memory.max_running, cfg.context_tokens, memory.per_sequence_bytes, memory.usable_bytes
        )));
    }
    let product = |a: u32, b: u32, what: &str| {
        a.checked_mul(b).ok_or_else(|| {
            OmError::Refused(format!(
                "server.mlx: {what} is above 32 bits (max_running={a}, each={b})"
            ))
        })
    };
    let (prefix_cache, prefix_index) = cfg.prefix.sched();
    // Packet PIECE-SERVE. A step holds one piece and a row for every other
    // running sequence (the scheduler's refusal `ConfigDagBudget` asks no
    // less) and no more: eight pages would be two pieces of 256, and the
    // streams that decode would wait for both.
    let token_budget = match piece.value {
        None => product(max_running, page_tokens, "the token budget")?,
        Some(p) => p.checked_add(max_running - 1).ok_or_else(|| {
            OmError::Refused(format!(
                "server.mlx: the token budget is above 32 bits (piece_tokens={p}, \
                 max_running={max_running})"
            ))
        })?,
    };
    let sched = SchedulerConfig {
        prompt_end_states: false,
        piece_tokens: piece.value,
        resume_value: false,
        byte_budget: None,
        page_tokens,
        page_count: product(max_running, context_pages, "the page count")?,
        snapshot_count: product(max_running, per_sequence_snapshots, "the snapshot count")?,
        vocab_size: model.vocab_size,
        has_recurrent,
        mode: DetMode::Deterministic,
        max_running,
        max_seqs_per_step: max_running,
        token_budget,
        prefill_chunk: page_tokens,
        prefix_cache,
        max_waiting: cfg.max_waiting,
        spill_snapshots: cfg.restore_points.is_some(),
        prefix_index,
        // The scheduler refuses a recurrent model with no stride, and reads it
        // only where the prefix cache is on. Off, the whole context is stated.
        checkpoint_stride: has_recurrent.then_some(reuse_stride.unwrap_or(context_pages)),
    };
    Ok(Planned {
        max_running: sourced_width,
        budget,
        memory: PlannedMemory {
            weights_bytes,
            // At most one buffer each where the device states one.
            page_pool_bytes: u64::from(max_running).saturating_mul(page_sequence_bytes),
            snapshot_store_bytes: u64::from(max_running).saturating_mul(state_sequence_bytes),
            states_outside_pool_bytes: (u64::from(max_running)
                * u64::from(cfg.states_outside_pool()))
            .saturating_mul(memory.snapshot_bytes),
            working_reserve_bytes: cfg.working_reserve_bytes,
        },
        max_buffer_bytes,
        piece_tokens: piece,
        sched,
    })
}

/// Refuses the overlapped step (S-7b) with two steps served: nothing has
/// measured the two together (packet ASYNC-M1). Keyed on the depth served,
/// not asked (review of F3-CAPTURE, N7): a configuration that can never plan
/// a step ahead (`om_sched::never_ahead`, the function `om_drive::served_depth`
/// reads: recurrent layers, the typed index, the draft lane) runs one step in
/// flight whatever is asked, and the overlapped step at one is the served
/// default. So on Qwen3.5-0.8B, the only proven checkpoints (gated-delta
/// layers), `--pipeline-depth 2 --overlap on` starts and is served 1. Not yet
/// run on the M1.
pub fn check_overlap(cfg: &MlxConfig, sched: &SchedulerConfig, lane: bool) -> Result<(), OmError> {
    if cfg.pipeline_depth > 1 && cfg.overlap && om_sched::never_ahead(sched, lane).is_none() {
        return Err(OmError::Refused(format!(
            "server.mlx: --pipeline-depth {} with --overlap on: this configuration is served two \
             steps in flight, and nothing has measured the overlapped step with two (packet \
             ASYNC-M1); pass --overlap off",
            cfg.pipeline_depth
        )));
    }
    Ok(())
}

/// What an attached engine states about itself: the facts it was attached
/// with, what was planned, and the receipts its kernels are served under.
pub(crate) fn attach_lines(
    facts: &MlxFacts,
    planned: &Planned,
    kernels: &ServedKernels,
) -> Vec<AttachFact> {
    let mut lines = facts.lines();
    lines.extend(planned.lines());
    lines.push(kernels.line());
    lines.push(kernels.engine_line());
    lines
}

/// The attached part of an MLX run's activation, what `verify-run` computes
/// again: the device's records, the build, the kernels bound for every served
/// band and the facts the checkpoint was attached with.
pub fn attached_entries(attached: &Attached) -> Result<Vec<AttachFact>, OmError> {
    let no_device = || OmError::Refused("server.mlx: no device in the record".to_owned());
    let device = om_engine_sys::describe_accelerator()?.ok_or_else(no_device)?;
    let mut arch = om_engine_sys::describe_accelerator_arch()?.ok_or_else(no_device)?;
    // The probe's free text, not one of its answers.
    arch.note = None;
    let bytes = |v: Option<u64>| v.map_or("not-reported".to_string(), |n| n.to_string());
    let registry = Digest32(Registry::shipped()?.digest()).to_string();
    let mut out = engine_entries("mlx")?;
    let mut entry = |name: &str, value: String, source: &str| {
        out.push(AttachFact::new(name, value, source));
    };
    entry(
        "accelerator",
        format!(
            "kind={} unified_memory={} working_set_bytes={} max_buffer_bytes={}",
            device.kind.name(),
            device.unified_memory,
            bytes(device.working_set_bytes),
            bytes(device.max_buffer_bytes)
        ),
        "probed: the accelerator record",
    );
    entry(
        "accelerator_arch",
        arch.to_string(),
        "probed: the accelerator arch",
    );
    entry("kernel_registry", registry, "built: the shipped registry");
    entry(
        "mlx_version",
        LINKED_MLX_VERSION.unwrap_or("none").to_string(),
        "built: the linked MLX",
    );
    entry(
        "proven_by",
        attached.device_proof.row.to_string(),
        "the PR-MLX-3 row of this device",
    );
    entry(
        "attn_read",
        format!("{:?}", attached.kernels.attn_read),
        "follows the decode attention bound (K-R3)",
    );
    entry(
        "moe_path",
        format!("{:?}", settings(&attached.facts).moe_path),
        "executor setting of the PR-MLX-3 runs",
    );
    for (band, chosen) in &attached.kernels.bands {
        let list: Vec<String> = chosen.iter().map(|(o, v)| format!("{o}={v}")).collect();
        entry(
            &format!("kernels.{:05}", band.id().0),
            format!("band=[{band}] {}", list.join(" ")),
            "registry selection for this machine (K-R3)",
        );
    }
    out.extend(attached.facts.lines());
    if let Executor::Mlx(source) = &attached.spec.executor {
        out.extend(convention_lines(&source.weights.conventions));
    }
    out.push(attached.kernels.line());
    Ok(out)
}

/// Refuses the step program (T-S1a) with the overlapped step on: the
/// executor runs a step ahead from the graph of the one before, and the
/// program reads its state from the pools, so the two are not built
/// together, and nothing has measured them together.
pub fn check_step_program(cfg: &MlxConfig) -> Result<(), OmError> {
    if cfg.step_program != StepProgram::Off && cfg.overlap {
        return Err(OmError::Refused(format!(
            "server.mlx: --step-program {} with --overlap on: the step program is not built \
             for the overlapped step, and nothing has measured the two together (packet T-S1a); \
             pass --overlap off",
            step_program_name(cfg.step_program)
        )));
    }
    Ok(())
}

/// Refuses a draft lane with a step program or fixed-point math: the pass that
/// checks drafts is built for neither, and the engine refuses it at creation.
pub fn check_draft(cfg: &MlxConfig) -> Result<(), OmError> {
    let with = match (&cfg.draft, cfg.step_program, cfg.math) {
        (None, ..) | (_, StepProgram::Off, Math::Library | Math::Pinned | Math::Exact) => {
            return Ok(())
        }
        (_, StepProgram::Off, Math::Fixed) => "--math fixed".to_owned(),
        (_, p, _) => format!("--step-program {}", step_program_name(p)),
    };
    Err(OmError::Refused(format!(
        "server.mlx: --draft with {with}: the pass that checks drafts is not built for it (packet SPEC-D8)"
    )))
}

/// Packet DRAFT-ON (ONE_MIND.md §3.7.23). The draft lane of a server started
/// without `--draft`: lane N, at the prices the driver measures when it opens
/// and off by itself where checking a draft is dear ([`om_drive::DEAR`]). `None`
/// with a step program, fixed-point math or two steps in flight, which that
/// pass or that measurement is not built for.
pub fn default_draft(cfg: &MlxConfig) -> Option<DraftLane> {
    let with = MlxConfig {
        draft: Some(DraftLane::counted_where_cheap()),
        ..cfg.clone()
    };
    if cfg.pipeline_depth != 1 || check_draft(&with).is_err() {
        return None;
    }
    with.draft
}

/// Packet FX-5a. `--math fixed` serves the lazy step only: the engine refuses
/// the overlapped step and the step program under fixed-point math, so the
/// server refuses the flags first and says which flag to change.
pub fn check_math(cfg: &MlxConfig) -> Result<(), OmError> {
    if cfg.math != Math::Fixed {
        return Ok(());
    }
    if cfg.recurrence == Some(Recurrence::OneToken) {
        return Err(OmError::Refused(
            "server.mlx: --math fixed with --recurrence one-token: fixed-point math has a \
             recurrence of its own; leave --recurrence out"
                .into(),
        ));
    }
    if cfg.overlap {
        return Err(OmError::Refused(
            "server.mlx: --math fixed with --overlap on: fixed-point math has no overlapped step \
             (packet FX-5a serves the lazy step only); pass --overlap off"
                .into(),
        ));
    }
    if cfg.step_program != StepProgram::Off {
        return Err(OmError::Refused(format!(
            "server.mlx: --math fixed with --step-program {}: fixed-point math has no step \
             program (packet FX-5a serves the lazy step only); pass --step-program off",
            step_program_name(cfg.step_program)
        )));
    }
    Ok(())
}

/// The `--step-program` value of a mode.
pub fn step_program_name(p: StepProgram) -> &'static str {
    match p {
        StepProgram::Off => "off",
        StepProgram::Compiled => "compiled",
        StepProgram::Fused => "fused",
    }
}

/// A `--step-program` value (`serve` and `verify-run`).
pub fn parse_step_program(v: &str) -> Result<StepProgram, String> {
    match v {
        "off" => Ok(StepProgram::Off),
        "compiled" => Ok(StepProgram::Compiled),
        "fused" => Ok(StepProgram::Fused),
        v => Err(format!("--step-program {v}: need off, compiled or fused")),
    }
}

/// The `--recurrence` value of a kernel.
pub fn recurrence_name(r: Recurrence) -> &'static str {
    match r {
        Recurrence::Library => "library",
        Recurrence::OneToken => "one-token",
    }
}

/// A `--recurrence` value (`serve` and `verify-run`).
pub fn parse_recurrence(v: &str) -> Result<Recurrence, String> {
    match v {
        "library" => Ok(Recurrence::Library),
        "one-token" => Ok(Recurrence::OneToken),
        v => Err(format!("--recurrence {v}: need library or one-token")),
    }
}

/// The `--math` value of a mode.
pub fn math_name(m: Math) -> &'static str {
    match m {
        Math::Library => "library",
        Math::Pinned => "pinned",
        Math::Exact => "exact",
        Math::Fixed => "fixed",
    }
}

/// A `--math` value (`serve` and `verify-run`).
pub fn parse_math(v: &str) -> Result<Math, String> {
    match v {
        "library" => Ok(Math::Library),
        "pinned" => Ok(Math::Pinned),
        "exact" => Ok(Math::Exact),
        "fixed" => Ok(Math::Fixed),
        v => Err(format!("--math {v}: need library, pinned, exact or fixed")),
    }
}

/// What the backend is given of a plan: the scheduler's settings, and the
/// memory the engine is held to when it opens and followed beside.
fn backend_config(planned: Planned, cfg: &MlxConfig) -> BackendConfig {
    BackendConfig {
        memory: Some(planned.memory),
        sched: planned.sched,
        ingress: cfg.ingress,
        queue: cfg.queue,
        regulator: cfg.regulator,
        max_positions: Some(cfg.context_tokens),
        pipeline_depth: cfg.pipeline_depth,
        sched_policy: cfg.sched_policy,
        width_costs: cfg.width_costs.clone(),
        attached: Vec::new(),
        planned: Vec::new(),
        restore_points: cfg.restore_points.clone(),
        restore_points_by_default: cfg.restore_points_by_default,
        checkpoint_every: cfg.checkpoint_every,
    }
}

/// Starts the MLX backend for an attached checkpoint ([`Backend::start`]).
/// `device` is the accelerator record the plan is sized against.
pub fn start(
    attached: Attached,
    device: Option<&Accelerator>,
    cfg: &MlxConfig,
    run_dir: &Path,
) -> Result<(Backend, EngineHandle), OmError> {
    check_math(cfg)?;
    let recurrence = cfg.recurrence.unwrap_or_else(|| {
        served_recurrence(attached.proof, attached.device_proof.device, cfg.math)
    });
    let attached = attached.with_recurrence(recurrence)?;
    let entries = attached_entries(&attached)?;
    let Attached {
        identity,
        mut spec,
        proof,
        device_proof,
        weights_bytes,
        facts,
        kernels,
    } = attached;
    if let Executor::Mlx(source) = &mut spec.executor {
        source.overlap = cfg.overlap;
        source.step_program = cfg.step_program;
        source.math = cfg.math;
        source.settings.profile = cfg.step_profile;
        source.state_residency = cfg.state_residency;
    }
    spec.draft.clone_from(&cfg.draft);
    let planned = plan_sourced(&spec.model.facts(), &facts, weights_bytes, device, cfg)?;
    check_overlap(cfg, &planned.sched, spec.draft.is_some())?;
    check_step_program(cfg)?;
    check_draft(cfg)?;
    let mut lines = attach_lines(&facts, &planned, &kernels);
    if let Executor::Mlx(source) = &spec.executor {
        lines.extend(convention_lines(&source.weights.conventions));
    }
    let mut chosen = planned.lines();
    for (name, value, flag) in [
        ("overlap", cfg.overlap, "--overlap"),
        ("state_residency", cfg.state_residency, "--state-residency"),
    ] {
        chosen.push(AttachFact::new(name, value.to_string(), flag));
    }
    // Packets T-S1a and T-S1c: GET /v1/engine and the activation say which way
    // each single-token step is built and with which math, so a timing read
    // names them.
    for (name, value, flag) in [
        (
            "step_program",
            step_program_name(cfg.step_program),
            "--step-program",
        ),
        ("math", math_name(cfg.math), "--math"),
        ("recurrence", recurrence_name(recurrence), "--recurrence"),
    ] {
        let fact = AttachFact::new(name, value.to_string(), flag);
        lines.push(fact.clone());
        chosen.push(fact);
    }
    let backend = BackendConfig {
        attached: entries,
        planned: chosen,
        ..backend_config(planned, cfg)
    };
    let kind = EngineKind::Mlx {
        weights_digest: proof.weights_digest.to_string(),
        row: device_proof.row,
        mlx_version: LINKED_MLX_VERSION.unwrap_or("none"),
        facts: lines,
    };
    Backend::start(kind, identity, spec, backend, run_dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Packet T-S1a: the step program is off by default and refused with the
    /// overlapped step on, by name.
    #[test]
    fn the_step_program_is_off_by_default_and_refused_with_the_overlap() {
        let d = MlxConfig::default();
        assert_eq!(d.step_program, StepProgram::Off);
        check_step_program(&d).unwrap();
        let on = MlxConfig {
            step_program: StepProgram::Compiled,
            ..MlxConfig::default()
        };
        let e = check_step_program(&on).unwrap_err().to_string();
        assert!(
            e.starts_with("server.mlx: --step-program compiled with --overlap on")
                && e.ends_with("pass --overlap off"),
            "{e}"
        );
        check_step_program(&MlxConfig {
            overlap: false,
            ..on
        })
        .unwrap();
        let fused = MlxConfig {
            step_program: StepProgram::Fused,
            ..MlxConfig::default()
        };
        let e = check_step_program(&fused).unwrap_err().to_string();
        assert!(
            e.starts_with("server.mlx: --step-program fused with --overlap on"),
            "{e}"
        );
        for p in [StepProgram::Off, StepProgram::Compiled, StepProgram::Fused] {
            assert_eq!(parse_step_program(step_program_name(p)), Ok(p));
        }
        assert!(parse_step_program("lazy").is_err());
    }

    #[test]
    fn fixed_math_is_refused_with_the_overlapped_step_or_a_step_program() {
        let fixed = MlxConfig {
            math: Math::Fixed,
            ..MlxConfig::default()
        };
        let e = check_math(&fixed).unwrap_err().to_string();
        assert!(e.contains("--overlap off"), "{e}");
        let e = check_math(&MlxConfig {
            overlap: false,
            step_program: StepProgram::Compiled,
            ..fixed.clone()
        })
        .unwrap_err()
        .to_string();
        assert!(e.contains("--step-program off"), "{e}");
        assert!(check_math(&MlxConfig {
            overlap: false,
            ..fixed
        })
        .is_ok());
        assert!(check_math(&MlxConfig::default()).is_ok());
    }

    #[test]
    fn a_draft_lane_is_refused_with_a_step_program_or_fixed_math() {
        let with = |step_program, math| {
            check_draft(&MlxConfig {
                draft: Some(DraftLane {
                    length: om_drive::DraftLength::MatchLength,
                    source: om_drive::DraftSource::Session,
                    efe_beta: None,
                }),
                step_program,
                math,
                ..MlxConfig::default()
            })
            .map_err(|e| e.to_string())
        };
        with(StepProgram::Off, Math::Library).unwrap();
        let e = with(StepProgram::Compiled, Math::Library).unwrap_err();
        assert!(e.contains("--step-program compiled"), "{e}");
        let e = with(StepProgram::Off, Math::Fixed).unwrap_err();
        assert!(e.contains("--math fixed"), "{e}");
        check_draft(&MlxConfig {
            math: Math::Fixed,
            ..MlxConfig::default()
        })
        .unwrap();
        // Packet DRAFT-ON: on by default exactly where it is built.
        let default = |step_program, math, pipeline_depth| {
            default_draft(&MlxConfig {
                step_program,
                math,
                pipeline_depth,
                ..MlxConfig::default()
            })
        };
        let on = Some(DraftLane::counted_where_cheap());
        assert_eq!(default(StepProgram::Off, Math::Library, 1), on);
        assert_eq!(default(StepProgram::Off, Math::Exact, 1), on);
        assert_eq!(default(StepProgram::Fused, Math::Library, 1), None);
        assert_eq!(default(StepProgram::Off, Math::Fixed, 1), None);
        assert_eq!(default(StepProgram::Off, Math::Library, 2), None);
    }

    #[test]
    fn the_math_is_the_library_by_default_and_parses_both_names() {
        assert_eq!(MlxConfig::default().math, Math::Library);
        for m in [Math::Library, Math::Pinned, Math::Exact, Math::Fixed] {
            assert_eq!(parse_math(math_name(m)), Ok(m));
        }
        assert!(parse_math("fast").is_err());
        for r in [Recurrence::Library, Recurrence::OneToken] {
            assert_eq!(parse_recurrence(recurrence_name(r)), Ok(r));
        }
        assert!(parse_recurrence("packed").is_err());
        assert_eq!(MlxConfig::default().recurrence, None);
    }

    #[test]
    fn the_weight_conventions_are_reported_with_their_source() {
        use om_engine_sys::weights::{Activation, ConvLayout, GatedDeltaConventions};
        let mut c = WeightConventions {
            ffn_activation: Activation::Silu,
            norm_offsets: NormOffsets {
                input: 1.0,
                ..NormOffsets::default()
            },
            gated_delta: Some(GatedDeltaConventions {
                l2_eps: 1e-6,
                conv_activation: Activation::Silu,
                gate_activation: Activation::Silu,
                conv_layout: ConvLayout::ChannelKernel,
            }),
            source: "cited".into(),
        };
        let shown = |c: &WeightConventions| -> Vec<(String, String, String)> {
            convention_lines(c)
                .into_iter()
                .map(|l| (l.name.to_string(), l.value, l.source))
                .collect()
        };
        let row = |n: &str, v: &str| (n.to_string(), v.to_string(), "cited".to_string());
        assert_eq!(
            shown(&c),
            [
                row("ffn_activation", "silu"),
                row(
                    "norm_offsets",
                    "input=1|post_attention=0|final=0|q=0|k=0|gated=0"
                ),
                row("gd_conv_layout", "channel_kernel"),
                row("gd_conv_activation", "silu"),
                row("gd_gate_activation", "silu"),
                row("gd_l2_eps", "0.000001"),
            ]
        );
        c.gated_delta = None;
        assert_eq!(shown(&c)[2], row("gated_delta", "none"));
    }

    #[test]
    fn every_pinned_answer_reads_back_and_a_bad_one_is_refused_by_name() {
        for p in PROVEN {
            assert_eq!(hex(&p.pinned_answer().unwrap()), p.kernel_answer);
        }
        for text in [
            "",
            "77",
            &"g".repeat(64),
            &"+1".repeat(32),
            &"AB".repeat(32),
        ] {
            let bad = Proven {
                kernel_answer: Box::leak(text.to_string().into_boxed_str()),
                ..PROVEN[0]
            };
            let e = bad.pinned_answer().unwrap_err().to_string();
            assert!(e.contains("H-KERNEL-PIN-01"), "{e}");
        }
    }

    /// PORT-1: each device has its own row and known answer; a device with
    /// no row is refused by name, and Metal keeps the M1's pin.
    #[test]
    fn each_device_has_its_own_row_and_known_answer() {
        for p in PROVEN {
            let metal = p.on(AcceleratorKind::Metal).unwrap();
            assert_eq!((metal.row, metal.kernel_answer), (p.row, p.kernel_answer));
            assert_eq!(
                p.pinned_answer_on(AcceleratorKind::Metal, Recurrence::Library),
                p.pinned_answer()
            );
            // R-052 failed: the MLX CPU device and CUDA are both refused by
            // name, and only Metal holds a row.
            for device in [AcceleratorKind::MlxCpu, AcceleratorKind::Cuda] {
                let e = p.on(device).unwrap_err().to_string();
                assert!(
                    e.contains("H-ENGINE-01")
                        && e.contains(&format!("device={}", device.name()))
                        && e.contains("rows_on=metal")
                        && !e.contains("rows_on=metal|"),
                    "{e}"
                );
                for r in [Recurrence::Library, Recurrence::OneToken] {
                    assert!(p.pinned_answer_on(device, r).is_err());
                }
            }
        }
    }

    /// A checkpoint with rows off Metal gives each device its own, not the
    /// first other one. No shipped checkpoint has such a row, so these two
    /// are the test's.
    #[test]
    fn a_row_off_metal_is_given_to_its_own_device() {
        let rows = [
            (AcceleratorKind::MlxCpu, "R-cpu"),
            (AcceleratorKind::Cuda, "R-cuda"),
        ];
        let rows = rows.map(|(device, row)| DeviceProof {
            device,
            row,
            ..PROVEN[0].on(AcceleratorKind::Metal).unwrap()
        });
        let both = Proven {
            off_metal: Box::leak(Box::new(rows)),
            ..PROVEN[0]
        };
        for want in rows {
            assert_eq!(both.on(want.device).unwrap().row, want.row);
        }
    }

    /// GDN-ONE: the one-token kernel is the default where its row judged it,
    /// under the library math only, and its pin is the answer its run files
    /// state, which is not the pin of MLX's kernel.
    #[test]
    fn the_one_token_kernel_is_served_where_its_row_judged_it() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for (p, width) in PROVEN.iter().zip(["8bit", "4bit"]) {
            let metal = AcceleratorKind::Metal;
            let one = p.judged(metal, Recurrence::OneToken).unwrap();
            assert_ne!(one.kernel_answer, p.kernel_answer);
            for feed in ["paged-decode-256-one", "paged-decode-256-turns-one"] {
                for run in ["A", "B"] {
                    let read = |kind: &str| {
                        let file = format!("{}{feed}/{width}-{kind}-{run}.txt", one.run_files);
                        std::fs::read_to_string(root.join(&file))
                            .unwrap_or_else(|e| panic!("{file}: {e}"))
                    };
                    assert!(read("said").contains(&format!("kernel_answer={}", one.kernel_answer)));
                    let ours = read("ours");
                    assert!(ours.contains(&format!("weights_digest {}", p.weights_digest)));
                    assert!(ours.contains(&format!("page_tokens {}\n", p.page_tokens)));
                }
            }
            assert_eq!(
                served_recurrence(p, metal, Math::Library),
                Recurrence::OneToken
            );
            for math in [Math::Pinned, Math::Exact, Math::Fixed] {
                assert_eq!(served_recurrence(p, metal, math), Recurrence::Library);
            }
            let cpu = AcceleratorKind::MlxCpu;
            assert_eq!(
                served_recurrence(p, cpu, Math::Library),
                Recurrence::Library
            );
            let unjudged = Proven {
                one_token: None,
                ..*p
            };
            assert_eq!(
                served_recurrence(&unjudged, metal, Math::Library),
                Recurrence::Library
            );
            let e = unjudged.judged(metal, Recurrence::OneToken).unwrap_err();
            assert!(e.to_string().contains("H-ENGINE-01"), "{e}");
        }
    }

    /// A run is replayed with the kernel its record states, and one that
    /// states none with MLX's.
    #[test]
    fn the_recurrence_of_a_run_is_read_from_its_record() {
        use om_drive::{Activation, ActivationEntry};
        let dir = std::env::temp_dir().join(format!("om-recurrence-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(recorded_recurrence(&dir).unwrap(), Recurrence::Library);
        let write = |planned| {
            let a = Activation::new(vec![], planned).unwrap();
            std::fs::write(dir.join(om_drive::run::FILE_ACTIVATION), a.encode()).unwrap();
            recorded_recurrence(&dir)
        };
        let stated = |v: &str| vec![ActivationEntry::new("recurrence", v, "--recurrence")];
        assert_eq!(write(vec![]).unwrap(), Recurrence::Library);
        assert_eq!(write(stated("library")).unwrap(), Recurrence::Library);
        assert_eq!(write(stated("one-token")).unwrap(), Recurrence::OneToken);
        assert!(write(stated("packed")).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_build_without_the_proven_mlx_is_refused_with_the_hole() {
        assert!(check_build(Some(PROVEN_MLX_VERSION)).is_ok());
        for linked in [None, Some("0.32.4")] {
            let e = check_build(linked).unwrap_err().to_string();
            assert!(e.contains("H-ENGINE-01"), "{e}");
        }
    }

    /// A real hybrid configuration: gated-delta layers with attention between.
    fn hybrid() -> ModelFacts {
        let json = include_str!("../../om-discover/testdata/qwen3_6_moe_text_config.json");
        om_discover::from_config_json(json).unwrap().facts()
    }

    /// The towers the PR-MLX-3 rows ran without, as the checkpoint's files
    /// state them. The repository holds no configuration of those
    /// checkpoints; `attach_checkpoint` reads the real ones on the Mac.
    fn proven_towers() -> Towers {
        Towers {
            text_prefix: "language_model.".to_string(),
            declared: vec!["vision_config"],
            prefixes: vec!["vision_tower.".to_string()],
        }
    }

    /// The facts the first PR-MLX-3 row attaches with.
    fn mlx() -> MlxFacts {
        read_facts(&proven_towers(), &PROVEN[0]).unwrap()
    }

    fn page() -> u32 {
        mlx().page_tokens.value
    }

    /// The scheduler settings planned on a device that reports `working_set`
    /// and no largest buffer; with `None`, on a machine with no device.
    fn sched_on(
        model: &ModelFacts,
        facts: &MlxFacts,
        weights_bytes: u64,
        working_set: Option<u64>,
        cfg: &MlxConfig,
    ) -> Result<SchedulerConfig, OmError> {
        let device = working_set.map(|set| reports(set, None));
        plan_sourced(model, facts, weights_bytes, device.as_ref(), cfg).map(|p| p.sched)
    }

    fn budget(gib: u64) -> Option<u64> {
        Some(gib << 30)
    }

    /// The three settings the module documentation rests on, at every width:
    /// no chunk is cut, no sequence is short of a page or a snapshot, and no
    /// block is reused.
    #[test]
    fn the_plan_leaves_nothing_of_a_reply_to_the_load() {
        let facts = hybrid();
        assert!(facts.has_recurrent());
        for n in [2, 3, 4, 16] {
            for context_tokens in [64, 65, 2048] {
                let cfg = MlxConfig {
                    max_running: Some(n),
                    context_tokens,
                    ..MlxConfig::default()
                };
                let s = sched_on(&facts, &mlx(), 1 << 30, budget(1024), &cfg).unwrap();
                assert_eq!((s.max_running, s.max_seqs_per_step), (n, n));
                // One piece and a row for every other sequence.
                let piece = s.piece_tokens.unwrap();
                assert_eq!((piece, s.token_budget), (256, piece + n - 1));
                assert_eq!((s.prefill_chunk, s.page_tokens), (page(), page()));
                assert_eq!(s.page_count, n * context_tokens.div_ceil(page()));
                assert_eq!(s.snapshot_count, n * 2);
                assert!(!s.prefix_cache);
                assert_eq!(s.mode, DetMode::Deterministic);
            }
        }
    }

    /// Review of F3-CAPTURE, N7: the overlapped step is refused with two
    /// steps served, not asked. Linux checks the decision; the M1 has not run
    /// `--pipeline-depth 2 --overlap on` (owed with ASYNC-M1).
    #[test]
    fn the_overlap_is_refused_with_two_steps_served_not_asked() {
        let facts = hybrid();
        let two = MlxConfig {
            pipeline_depth: 2,
            ..MlxConfig::default()
        };
        assert!(two.overlap, "the overlapped step is on by default");
        let recurrent = sched_on(&facts, &mlx(), 1 << 30, budget(1024), &two).unwrap();
        assert!(recurrent.has_recurrent);
        // Gated-delta layers: served 1 whatever is asked, so it starts.
        check_overlap(&two, &recurrent, false).unwrap();
        // A configuration that may plan ahead is served 2: refused by name.
        let dense = SchedulerConfig {
            has_recurrent: false,
            snapshot_count: 0,
            checkpoint_stride: None,
            ..recurrent.clone()
        };
        let e = check_overlap(&two, &dense, false).unwrap_err().to_string();
        assert!(
            e.starts_with("server.mlx: --pipeline-depth 2 with --overlap on: this configuration is served two steps in flight")
                && e.ends_with("pass --overlap off"),
            "{e}"
        );
        // Served 1 another way, or asked 1, or the overlap off: it starts.
        let dag = SchedulerConfig {
            prefix_index: om_sched::PrefixIndex::Dag,
            ..dense.clone()
        };
        check_overlap(&two, &dag, false).unwrap();
        check_overlap(&two, &dense, true).unwrap();
        let one = MlxConfig {
            pipeline_depth: 1,
            ..two.clone()
        };
        check_overlap(&one, &dense, false).unwrap();
        let off = MlxConfig {
            overlap: false,
            ..two.clone()
        };
        check_overlap(&off, &dense, false).unwrap();
    }

    #[test]
    fn gpu_throughput_sizes_one_pass_within_both_device_limits() {
        let cfg = MlxConfig {
            gpu_throughput: true,
            ..MlxConfig::default()
        };
        let plan = |bytes, buffer, config: &MlxConfig| {
            plan_sourced(
                &hybrid(),
                &mlx(),
                1 << 30,
                Some(&reports(bytes, buffer)),
                config,
            )
        };
        let wide = plan(1024 << 30, None, &cfg).unwrap();
        assert_eq!(wide.sched.max_running, 8);
        assert_eq!(wide.sched.max_seqs_per_step, 8);
        assert!(wide.lines()[0].source.contains("one GPU decode pass"));
        // The flag names the default and changes no plan (owner, 2026-12-28).
        let served = plan(1024 << 30, None, &MlxConfig::default()).unwrap();
        assert_eq!(served.sched, wide.sched);
        let m = &wide.memory;
        let per_sequence =
            (m.page_pool_bytes + m.snapshot_store_bytes + m.states_outside_pool_bytes) / 8;
        let five = m.weights_bytes + m.working_reserve_bytes + 5 * per_sequence;
        assert_eq!(plan(five, None, &cfg).unwrap().sched.max_running, 5);
        assert_eq!(plan(five - 1, None, &cfg).unwrap().sched.max_running, 4);
        let buffer = m.page_pool_bytes.max(m.snapshot_store_bytes) / 8;
        let bounded = plan(1024 << 30, Some(6 * buffer), &cfg).unwrap();
        assert_eq!(bounded.sched.max_running, 6);
        assert!(plan(1024 << 30, Some(buffer), &cfg).is_err());
        assert!(plan(
            1024 << 30,
            None,
            &MlxConfig {
                math: Math::Fixed,
                ..cfg.clone()
            }
        )
        .is_err());
        assert!(plan(
            1024 << 30,
            None,
            &MlxConfig {
                max_running: Some(3),
                ..cfg
            }
        )
        .is_err());
    }

    #[test]
    fn the_width_is_what_the_device_holds_and_never_one() {
        let facts = hybrid();
        let cfg = MlxConfig::default();
        let wide = sched_on(&facts, &mlx(), 1 << 30, budget(1024), &cfg).unwrap();
        assert_eq!(wide.max_running, DEFAULT_MAX_RUNNING);
        let memory = |bytes| sched_on(&facts, &mlx(), 1 << 30, Some(bytes), &cfg);
        // The first budget that starts is the one that holds two.
        let (mut none, mut some) = (2u64 << 30, 1024u64 << 30);
        while some - none > 1 {
            let mid = none + (some - none) / 2;
            match memory(mid) {
                Ok(_) => some = mid,
                Err(_) => none = mid,
            }
        }
        assert_eq!(memory(some).unwrap().max_running, MIN_RUNNING);
        let one = MlxConfig {
            max_running: Some(1),
            ..cfg.clone()
        };
        let e = sched_on(&facts, &mlx(), 1 << 30, budget(1024), &one).unwrap_err();
        assert!(e.to_string().contains("at least 2"), "{e}");
        // A width the memory does not hold, and a device that told no budget.
        let many = MlxConfig {
            max_running: Some(1000),
            ..cfg.clone()
        };
        assert!(sched_on(&facts, &mlx(), 1 << 30, budget(8), &many).is_err());
        assert!(sched_on(&facts, &mlx(), 1 << 30, None, &cfg).is_err());
    }

    /// Packet DAG-2b. Reuse is the typed DAG or nothing; under it a recurrent
    /// model keeps a checkpoint every `stride` pages, each counted in the
    /// memory plan and in the snapshot store, and the step budget still never
    /// cuts a chunk.
    #[test]
    fn the_dag_keeps_its_checkpoints_and_the_page_index_is_refused() {
        let facts = hybrid();
        for (n, context_tokens, stride) in [(2u32, 1024u32, 1u32), (4, 1024, 2), (3, 2048, 4)] {
            let dag = MlxConfig {
                max_running: Some(n),
                context_tokens,
                prefix: PrefixChoice::Dag,
                checkpoint_stride: Some(stride),
                ..MlxConfig::default()
            };
            let s = sched_on(&facts, &mlx(), 1 << 30, budget(1024), &dag).unwrap();
            let pages = context_tokens / page();
            assert!(s.prefix_cache);
            assert_eq!(s.prefix_index, om_sched::PrefixIndex::Dag);
            assert_eq!(s.checkpoint_stride, Some(stride));
            assert_eq!(s.snapshot_count, n * (2 + pages.div_ceil(stride)));
            assert_eq!(s.page_count, n * pages);
            // Refusal 46 of the scheduler: a planned chunk always fits.
            assert!(s.token_budget >= s.prefill_chunk + n - 1);
            // The checkpoints cost memory: a budget that held the plan without
            // them holds fewer sequences with them.
            let off = MlxConfig {
                max_running: None,
                context_tokens,
                ..MlxConfig::default()
            };
            let roomy = |c: &MlxConfig| {
                sched_on(&facts, &mlx(), 1 << 30, budget(6), c).map(|s| s.max_running)
            };
            let with = MlxConfig {
                max_running: None,
                ..dag.clone()
            };
            if stride == 1 {
                assert!(roomy(&with).unwrap_or(0) <= roomy(&off).unwrap());
            }
        }
        let refused = |c: MlxConfig, needle: &str| {
            let e = sched_on(&facts, &mlx(), 1 << 30, budget(1024), &c)
                .unwrap_err()
                .to_string();
            assert!(e.contains(needle), "{e}");
            assert!(!e.contains("  "), "a refusal reads as one sentence: {e}");
        };
        let base = MlxConfig {
            max_running: Some(2),
            ..MlxConfig::default()
        };
        refused(
            MlxConfig {
                prefix: PrefixChoice::Pages,
                ..base.clone()
            },
            "prefix=pages",
        );
        refused(
            MlxConfig {
                prefix: PrefixChoice::Dag,
                ..base.clone()
            },
            "checkpoint_stride=absent",
        );
        refused(
            MlxConfig {
                checkpoint_stride: Some(1),
                ..base.clone()
            },
            "checkpoint_stride=1",
        );
        // Off is the default and plans as before.
        let s = sched_on(&facts, &mlx(), 1 << 30, budget(1024), &base).unwrap();
        assert!(!s.prefix_cache);
        assert_eq!(s.snapshot_count, 4);
    }

    // ------------------------------------------------------------ kernels

    use om_engine_ir::fact::Fact;
    use om_engine_ir::model::{FfnKind, LayerKind, WeightFormat};
    use om_engine_ir::substrate::{
        AcceleratorArch, AcceleratorKind, Arch, ArchId, Backend, Backends, Os, Substrate,
    };

    /// The M1 of ledger row R-006 with the MLX backend compiled in.
    fn m1_mlx() -> Substrate {
        Substrate {
            os: Os::Macos,
            arch: Arch::Arm64,
            logical_cores: 8,
            perf_cores: Some(4),
            memory_bytes: 8_589_934_592,
            page_bytes: 16_384,
            backends: Backends::of(&[Backend::Reference, Backend::Mlx]),
            cpu_name: Some("Apple M1".into()),
        }
    }

    /// The accelerator record of R-006.
    fn m1_metal() -> Accelerator {
        Accelerator {
            kind: AcceleratorKind::Metal,
            unified_memory: true,
            working_set_bytes: Some(5_726_633_984),
            max_buffer_bytes: Some(4_294_967_296),
            name: Some("Apple M1".into()),
        }
    }

    /// A test input, not a checkpoint's facts: the hybrid configuration with
    /// each sparse feed-forward made dense, as both proven checkpoints are,
    /// and the weights stated as the 4-bit affine format of
    /// `evidence/m1/v1-audit/intel-4bit.txt` (group 64, bfloat16 scales and
    /// biases).
    fn dense_4bit() -> ModelFacts {
        let mut facts = hybrid();
        for l in &mut facts.layers {
            l.ffn = FfnKind::Dense;
            l.experts = Fact::NotApplicable;
        }
        facts.numerics.weights = Fact::Known(WeightFormat::Affine {
            bits: 4,
            group_size: 64,
            scale: Dtype::Bf16,
            bias: Dtype::Bf16,
        });
        facts
    }

    /// The architecture the probe states for `device`, under `id`.
    fn arch_on(device: &Accelerator, id: &str) -> Result<Option<AcceleratorArch>, OmError> {
        AcceleratorArch::from_masks(
            device.kind,
            Some(ArchId::new(id).unwrap()),
            0,
            0,
            0,
            0,
            None,
        )
        .map(Some)
    }

    /// The architecture id the certifying row of each MLX device was read on.
    fn certified_id(kind: AcceleratorKind) -> &'static str {
        match kind {
            AcceleratorKind::Metal => "applegpu_g13g",
            AcceleratorKind::MlxCpu => "mlx-cpu:x86_64",
            AcceleratorKind::Cuda => "mlx-cuda:sm_75",
        }
    }

    /// What the probe states on `machine` when it is the certified one.
    fn arch_of(machine: &Machine<'_>) -> Result<Option<AcceleratorArch>, OmError> {
        match machine.accelerator {
            Some(d) => arch_on(d, certified_id(d.kind)),
            None => Ok(None),
        }
    }

    /// What AI-S2 finds for `bound` on the certified M1.
    fn certified(bound: &BoundBands<'_>) -> Certified {
        let arch = arch_on(&m1_metal(), certified_id(AcceleratorKind::Metal));
        certify_bound(&m1_mlx(), &arch, bound).unwrap()
    }

    /// The start line and `GET /v1/engine` state the receipts the attached
    /// kernels are served under, and the key they were read on.
    #[test]
    fn the_attach_lines_carry_the_receipts_and_the_arch_key() {
        let (substrate, metal) = (m1_mlx(), m1_metal());
        let cfg = MlxConfig {
            max_running: Some(2),
            context_tokens: 2048,
            ..MlxConfig::default()
        };
        let device = reports(1024 << 30, None);
        let planned = plan_sourced(&hybrid(), &mlx(), 1 << 30, Some(&device), &cfg).unwrap();
        {
            let (substrate, accelerator, value, source) =
                (substrate, metal, "R-030|R-036", "mlx@applegpu_g13g");
            let machine = Machine {
                substrate: &substrate,
                accelerator: Some(&accelerator),
            };
            let k = served_kernels(&machine, &arch_of(&machine), &dense_4bit(), page()).unwrap();
            let lines = attach_lines(&mlx(), &planned, &k);
            let [.., line, engine] = lines.as_slice() else {
                panic!("{lines:?}")
            };
            assert_eq!(
                (
                    line.name.as_str(),
                    line.value.as_str(),
                    line.source.as_str()
                ),
                (
                    "parity_receipts",
                    value,
                    &*format!("rule AI-S2, key {source}")
                )
            );
            assert_eq!(lines.len(), mlx().lines().len() + planned.lines().len() + 2);
            // The rows are older than this build, and the server says so and
            // still binds.
            assert_eq!(engine.name, "parity_of_this_engine");
            assert_eq!(
                engine.value,
                "none for this engine (read on older native sources: R-030|R-036)"
            );
        }
    }

    /// The digest a served build states is the one the script gives for the
    /// same files, so a row pinned by the script can match a build.
    #[cfg(all(feature = "mlx", target_os = "macos"))]
    #[test]
    fn a_served_builds_native_sources_are_the_scripts() {
        let run = std::process::Command::new("python3")
            .args(["-I", "-B", "scripts/verify/native_sources.py", "--tree"])
            .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
            .output()
            .unwrap();
        assert!(run.status.success(), "{run:?}");
        let here = native_sources(om_engine_sys::ENGINE_BUILD).unwrap();
        assert_eq!(
            here.to_string(),
            String::from_utf8(run.stdout).unwrap().trim()
        );
    }

    /// The proof is of the kernels MLX runs on the device's own name.
    #[test]
    fn a_name_told_to_mlx_must_be_the_devices_own() {
        let metal = arch_on(&m1_metal(), "applegpu_g13g");
        for told in [None, Some(""), Some("applegpu_g13g")] {
            assert_eq!(check_told_arch(told, &metal), Ok(()), "{told:?}");
        }
        let e = check_told_arch(Some("applegpu_g17s"), &metal)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("(told=applegpu_g17s, device=applegpu_g13g)"),
            "{e}"
        );
        assert_eq!(check_told_arch(Some("applegpu_g17s"), &Ok(None)), Ok(()));
    }

    /// AI-S2 at the server's own binding: a Metal architecture no certifying
    /// row was read on is refused there with the words `intel` refuses it in.
    #[test]
    fn a_device_intel_refuses_is_refused_at_the_servers_binding_in_the_same_words() {
        let (substrate, metal) = (m1_mlx(), m1_metal());
        let machine = Machine {
            substrate: &substrate,
            accelerator: Some(&metal),
        };
        let arch = arch_on(&metal, "applegpu_g15s");
        let intel =
            om_intel::select_kernels(&machine, &arch, &dense_4bit(), Purpose::Serve).unwrap_err();
        let server = served_kernels(&machine, &arch, &dense_4bit(), page())
            .expect_err("the server bound kernels on an architecture intel refuses");
        assert_eq!(server.to_string(), intel.to_string());
        assert!(
            server
                .to_string()
                .starts_with("kernel set mlx-network: no parity receipt for mlx@applegpu_g15s"),
            "{server}"
        );
    }

    fn band(phase: Phase, rows: u32, context: u32) -> Band {
        Band::of(phase, rows, context).unwrap()
    }

    fn chosen(k: &ServedKernels, b: Band, op: Operation) -> KernelVariant {
        let (_, list) = k.bands.iter().find(|(x, _)| *x == b).unwrap();
        list.iter().find(|(o, _)| *o == op).unwrap().1
    }

    /// H-INT-1: `om-server intel` reports the network the server binds: the
    /// rows of its serving report are the server's variants in the server's
    /// bands, and the kernel plan beside them reads the same ledger rows.
    #[test]
    fn intel_reports_exactly_the_kernels_the_server_binds() {
        // Metal only: R-052 (the MLX CPU build) failed, so that device binds
        // nothing (`the_mlx_cpu_device_is_refused_while_no_cpu_row_certifies_its_kernels`).
        let (m1, metal) = (m1_mlx(), m1_metal());
        {
            let (substrate, accelerator, id) = (m1, metal, "applegpu_g13g");
            let machine = Machine {
                substrate: &substrate,
                accelerator: Some(&accelerator),
            };
            let arch = arch_on(&accelerator, id);
            let cfg = MlxConfig {
                context_tokens: 4096,
                ..MlxConfig::default()
            };
            let text = serving_report(&machine, &arch, &dense_4bit(), 625_000_000, &cfg);
            assert!(text.contains("  kernel_set=mlx-network ["), "{id}\n{text}");
            assert!(text.contains("  parity_receipts=R-0"), "{text}");
            let served = served_kernels(&machine, &arch, &dense_4bit(), page())
                .unwrap()
                .with_recurrence(Recurrence::OneToken);
            let mut rows: std::collections::BTreeMap<Operation, std::collections::BTreeSet<&str>> =
                std::collections::BTreeMap::new();
            for (operation, variant) in served.bands.iter().flat_map(|(_, list)| list) {
                rows.entry(*operation).or_default().insert(variant.name());
            }
            // On Metal, prefill above 16 rows has its own variant, so these
            // rows are the 64-token page's and not a 16-token one's.
            if id == "applegpu_g13g" {
                assert!(rows[&Operation::Linear].contains("mlx-qmm"), "{rows:?}");
            }
            for (operation, variants) in rows {
                let names: Vec<_> = variants.into_iter().collect();
                let line = format!("  {operation} -> {}\n", names.join(", "));
                assert!(text.contains(&line), "{id}: missing {line}in\n{text}");
            }
            let kernels =
                om_intel::select_kernels(&machine, &arch, &dense_4bit(), Purpose::Serve).unwrap();
            assert_eq!(kernels.receipts, served.certified.receipts, "{id}");
        }
    }

    #[test]
    fn every_served_band_binds_the_kernel_the_executor_runs_and_the_receipt_names_it() {
        let (substrate, metal) = (m1_mlx(), m1_metal());
        let machine = Machine {
            substrate: &substrate,
            accelerator: Some(&metal),
        };
        let k = served_kernels(&machine, &arch_of(&machine), &dense_4bit(), page()).unwrap();
        assert_eq!(k.attn_read, AttnRead::PagedDecode);
        assert_eq!(k.bands.len(), served_bands(page()).len());
        use KernelVariant::*;
        let decode4 = band(Phase::Decode, 4, 300);
        let prefill13 = band(Phase::PrefillChunk, 13, 300);
        let prefill16 = band(Phase::PrefillChunk, 16, 300);
        let prefill17 = band(Phase::PrefillChunk, 17, 300);
        let prefill64 = band(Phase::PrefillChunk, 64, 300);
        let prefill1 = band(Phase::PrefillChunk, 1, 300);
        let first = band(Phase::PrefillChunk, 1, 1);
        assert_eq!(chosen(&k, decode4, Operation::Linear), RtQmvRows);
        assert_eq!(chosen(&k, decode4, Operation::Head), RtQmvRows);
        assert_eq!(chosen(&k, decode4, Operation::AttentionPaged), RtPagedSdpa);
        // A short prefill piece is MLX's per-matrix dispatch, not one kernel;
        // from 17 rows every matrix is `qmm`.
        assert_eq!(chosen(&k, prefill13, Operation::Linear), MlxQmatmulDispatch);
        assert_eq!(chosen(&k, prefill16, Operation::Linear), MlxQmatmulDispatch);
        assert_eq!(chosen(&k, prefill17, Operation::Linear), MlxQmm);
        assert_eq!(chosen(&k, prefill64, Operation::Linear), MlxQmm);
        // The head of a prefill chunk reads its last row only: MLX's vector
        // kernel, factored, at every width.
        for b in [prefill13, prefill16, prefill17, prefill64] {
            assert_eq!(chosen(&k, b, Operation::Head), MlxQmv, "{b}");
        }
        assert_eq!(chosen(&k, prefill16, Operation::AttentionPaged), MlxSdpa);
        assert_eq!(chosen(&k, prefill1, Operation::Head), MlxQmv);
        assert_eq!(chosen(&k, prefill1, Operation::AttentionPaged), RtPagedSdpa);
        assert_eq!(chosen(&k, first, Operation::AttentionPaged), MlxSdpa);
        // A verify pass has a band of its own, each row the decode step's
        // kernels, in every length the executor takes a draft.
        for rows in om_intel::VERIFY_ROWS {
            for context in [rows + 1, 300, 262_144] {
                let b = band(Phase::Verify, rows, context);
                assert_eq!(chosen(&k, b, Operation::Linear), RtQmvRows, "{b}");
                assert_eq!(chosen(&k, b, Operation::Head), RtQmvRows, "{b}");
                assert_eq!(chosen(&k, b, Operation::AttentionPaged), RtPagedSdpa, "{b}");
            }
        }
        // The registry names MLX's recurrence; the one-token kernel stands in
        // its place where the executor updates one token at a time.
        let one = k.clone().with_recurrence(Recurrence::OneToken);
        for b in [decode4, prefill1, band(Phase::Verify, 2, 300)] {
            assert_eq!(chosen(&k, b, Operation::GatedDeltaUpdate), MlxGatedDelta);
            assert_eq!(chosen(&one, b, Operation::GatedDeltaUpdate), RtGdnOne);
        }
        assert_eq!(
            chosen(&one, prefill13, Operation::GatedDeltaUpdate),
            MlxGatedDelta
        );
        assert_eq!(one.with_recurrence(Recurrence::Library), k);
        // The receipt binding names one variant per operation in every band,
        // each with its bytes read as the named hole (K-R8).
        let binding = k.binding().unwrap();
        assert!(k.bands.iter().all(|(b, _)| binding.get(b.id()).is_some()));
        let list = binding.get(decode4.id()).unwrap();
        assert!(list
            .iter()
            .any(|c| c.operation == Operation::Linear.id() && c.variant == RtQmvRows.id()));
        assert!(
            list.iter()
                .all(|c| c.bytes_read
                    == Reported::NotReported(NotReportedReason::NoPerKernelCounters))
        );
    }

    /// The cloud container of R-052 with the MLX CPU build: Linux x86-64,
    /// both backends compiled in. Its accelerator record is what
    /// `rt_accel_mlx.cpp` stated there (`OM_MLX_DEVICE=cpu`, MLX 0.32.5).
    fn cloud_mlx_cpu() -> (Substrate, Accelerator) {
        (
            Substrate {
                os: Os::Linux,
                arch: Arch::X86_64,
                logical_cores: 4,
                perf_cores: None,
                memory_bytes: 16_868_519_936,
                page_bytes: 4096,
                backends: Backends::of(&[Backend::Reference, Backend::Mlx]),
                cpu_name: Some("Intel(R) Xeon(R) Processor @ 2.80GHz".into()),
            },
            Accelerator {
                kind: AcceleratorKind::MlxCpu,
                unified_memory: true,
                working_set_bytes: Some(13_494_815_948),
                max_buffer_bytes: None,
                name: Some("Intel(R) Xeon(R) Processor @ 2.80GHz".into()),
            },
        )
    }

    /// PORT-1: R-052 (PR-MLX-3 judged on the MLX CPU build) failed, so the
    /// registry holds no entry on the MLX CPU device and serving there is
    /// refused by name, as on CUDA.
    #[test]
    fn the_mlx_cpu_device_is_refused_while_no_cpu_row_certifies_its_kernels() {
        let (substrate, cpu) = cloud_mlx_cpu();
        let machine = Machine {
            substrate: &substrate,
            accelerator: Some(&cpu),
        };
        let e = served_kernels(&machine, &arch_of(&machine), &dense_4bit(), page())
            .unwrap_err()
            .to_string();
        assert!(e.contains("H-KERNEL-01"), "{e}");
        assert!(om_intel::kernels::VARIANTS.iter().all(
            |v| v.device != om_engine_ir::kernel::Device::Accelerator(AcceleratorKind::MlxCpu)
        ));
        // The same machine on Metal's record binds Metal's kernels: the
        // device, not the substrate class, picks the set. On Linux they are
        // not certified, so the Metal record is refused there by name.
        let metal = m1_metal();
        let e = served_kernels(
            &Machine {
                substrate: &substrate,
                accelerator: Some(&metal),
            },
            &arch_on(&metal, certified_id(metal.kind)),
            &dense_4bit(),
            page(),
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("H-KERNEL-01"), "{e}");
        // And the CPU record on the M1's class is not certified there.
        let m1 = m1_mlx();
        let e = served_kernels(
            &Machine {
                substrate: &m1,
                accelerator: Some(&cpu),
            },
            &arch_on(&cpu, certified_id(cpu.kind)),
            &dense_4bit(),
            page(),
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("H-KERNEL-01"), "{e}");
    }

    /// PORT-1: the CUDA device has an accelerator record and no kernel
    /// entries; serving on it is refused by name until a CUDA parity row
    /// certifies some.
    #[test]
    fn the_cuda_device_is_refused_until_a_cuda_row_certifies_its_kernels() {
        let (substrate, cpu) = cloud_mlx_cpu();
        let cuda = Accelerator {
            kind: AcceleratorKind::Cuda,
            unified_memory: false,
            name: Some("Tesla T4".into()),
            working_set_bytes: Some(15_000_000_000),
            ..cpu
        };
        let e = served_kernels(
            &Machine {
                substrate: &substrate,
                accelerator: Some(&cuda),
            },
            &arch_on(&cuda, certified_id(cuda.kind)),
            &dense_4bit(),
            page(),
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("H-KERNEL-01"), "{e}");
        // The executor check names no CUDA linear either.
        let b = band(Phase::Decode, 1, 300);
        assert_eq!(
            executor_runs(
                AcceleratorKind::Cuda,
                AttnRead::GatherSdpa,
                Operation::Linear,
                b
            ),
            None
        );
        assert_eq!(
            executor_runs(
                AcceleratorKind::MlxCpu,
                AttnRead::PagedDecode,
                Operation::AttentionPaged,
                b
            ),
            None,
            "the paged read is a Metal kernel"
        );
        // R-052 failed: off Metal no band names a kernel for `linear` or the
        // head, on either device and either read (night review 2026-12-23;
        // a CPU arm put back here passed every other test).
        for device in [AcceleratorKind::MlxCpu, AcceleratorKind::Cuda] {
            for read in [AttnRead::GatherSdpa, AttnRead::PagedDecode] {
                for b in served_bands(page()) {
                    for op in [Operation::Linear, Operation::Head] {
                        assert_eq!(
                            executor_runs(device, read, op, b),
                            None,
                            "{} {op} {b}",
                            device.name()
                        );
                    }
                }
            }
        }
    }

    /// Off Metal the gathered attention is MLX's own; on Metal a decode pass
    /// of several rows under the gathered read multiplies with MLX's vector
    /// kernel, not the dispatch a prefill chunk of as many rows takes.
    #[test]
    fn the_gathered_read_runs_mlx_s_own_kernels() {
        let many = |phase| band(phase, 8, 300);
        let runs = |device, op, phase| executor_runs(device, AttnRead::GatherSdpa, op, many(phase));
        for device in [AcceleratorKind::MlxCpu, AcceleratorKind::Cuda] {
            assert_eq!(
                runs(device, Operation::AttentionPaged, Phase::Decode),
                Some(KernelVariant::MlxSdpa)
            );
        }
        let linear = |phase| runs(AcceleratorKind::Metal, Operation::Linear, phase);
        assert_eq!(linear(Phase::Decode), Some(KernelVariant::MlxQmv));
        assert_eq!(
            linear(Phase::PrefillChunk),
            Some(KernelVariant::MlxQmatmulDispatch)
        );
    }

    #[test]
    fn a_band_with_no_served_kernel_is_refused_by_name() {
        let (substrate, metal) = (m1_mlx(), m1_metal());
        let on_m1 = Machine {
            substrate: &substrate,
            accelerator: Some(&metal),
        };
        // A sparse feed-forward: the executor runs no expert kernel.
        let e = served_kernels(
            &on_m1,
            &arch_of(&on_m1),
            &{
                let mut f = dense_4bit();
                f.layers[0].ffn = hybrid().layers[0].ffn;
                f
            },
            page(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("server.mlx: H-KERNEL-01") && e.contains("moe_route"),
            "{e}"
        );
        // No device record: the shared-memory kernels do not fit.
        let e = served_kernels(
            &Machine {
                substrate: &substrate,
                accelerator: None,
            },
            &Ok(None),
            &dense_4bit(),
            page(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("H-KERNEL-01")
                && e.contains(
                    "mlx-embed: it runs on device metal and the hardware record holds none"
                ),
            "{e}"
        );
        // A device without unified memory.
        let discrete = Accelerator {
            unified_memory: false,
            ..m1_metal()
        };
        let e = served_kernels(
            &Machine {
                substrate: &substrate,
                accelerator: Some(&discrete),
            },
            &arch_on(&discrete, certified_id(discrete.kind)),
            &dense_4bit(),
            page(),
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("unified_memory"), "{e}");
        // A host without the MLX backend.
        let reference = Substrate {
            backends: Backends::of(&[Backend::Reference]),
            ..m1_mlx()
        };
        let e = served_kernels(
            &Machine {
                substrate: &reference,
                accelerator: Some(&metal),
            },
            &arch_on(&metal, certified_id(metal.kind)),
            &dense_4bit(),
            page(),
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("H-KERNEL-01"), "{e}");
    }

    /// The executor check is live: the same registry choice under the
    /// gather read is refused, naming the band, both variants and the read.
    #[test]
    fn a_selection_the_executor_would_not_run_is_refused_naming_both() {
        let (substrate, metal) = (m1_mlx(), m1_metal());
        let machine = Machine {
            substrate: &substrate,
            accelerator: Some(&metal),
        };
        let registry = Registry::shipped().unwrap();
        let bound = bind_bands(
            &registry,
            &machine,
            &needs(&dense_4bit()).unwrap(),
            Purpose::Serve,
            &served_bands(page()),
        )
        .unwrap();
        assert!(agree(
            &bound,
            AcceleratorKind::Metal,
            AttnRead::PagedDecode,
            certified(&bound)
        )
        .is_ok());
        let e = agree(
            &bound,
            AcceleratorKind::Metal,
            AttnRead::GatherSdpa,
            certified(&bound),
        )
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("executor does not run")
                && e.contains("chosen=rt-paged-sdpa")
                && e.contains("executor=mlx-sdpa")
                && e.contains("attn_read=GatherSdpa"),
            "{e}"
        );
    }

    /// The reading of PR 108's first version, planted: `mlx-qmm` named for
    /// the head and for every prefill chunk of two rows or more. The executor
    /// check refuses it at the first band where the executor runs something
    /// else (the review's blocker B2): the band probe and `agree` read the
    /// executor, not the registry.
    #[test]
    fn the_registry_reading_qmm_for_the_head_and_short_pieces_is_refused() {
        use om_engine_ir::kernel::RowSpan;
        use om_intel::kernels::{Entry, VARIANTS};
        let (substrate, metal) = (m1_mlx(), m1_metal());
        let machine = Machine {
            substrate: &substrate,
            accelerator: Some(&metal),
        };
        let qmm = VARIANTS
            .iter()
            .find(|e| e.variant == KernelVariant::MlxQmm)
            .unwrap();
        let old_qmm = Entry {
            operations: &[Operation::Linear, Operation::Head],
            rows: RowSpan {
                min: 2,
                max: u32::MAX,
            },
            ..*qmm
        };
        let planted: Vec<Entry> = VARIANTS
            .iter()
            .filter(|e| {
                !(e.variant == KernelVariant::MlxQmatmulDispatch
                    || e.variant == KernelVariant::MlxQmm
                    || (e.variant == KernelVariant::MlxQmv && e.rows.min >= 2))
            })
            .copied()
            .chain([old_qmm])
            .collect();
        let registry = Registry::new(&planted).unwrap();
        let bound = bind_bands(
            &registry,
            &machine,
            &needs(&dense_4bit()).unwrap(),
            Purpose::Serve,
            &served_bands(page()),
        )
        .unwrap();
        let e = agree(
            &bound,
            AcceleratorKind::Metal,
            AttnRead::PagedDecode,
            certified(&bound),
        )
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("executor does not run")
                && e.contains("prefill rows=2")
                && e.contains("chosen=mlx-qmm")
                && e.contains("executor=mlx-qmatmul-dispatch"),
            "{e}"
        );
        // With only the short pieces taken out of the old entry, the head is
        // what is refused.
        let wide = Entry {
            rows: RowSpan {
                min: 17,
                max: u32::MAX,
            },
            ..old_qmm
        };
        let planted: Vec<Entry> = VARIANTS
            .iter()
            .filter(|e| {
                !(e.variant == KernelVariant::MlxQmm
                    || (e.variant == KernelVariant::MlxQmv && e.rows.min >= 2))
            })
            .copied()
            .chain([wide])
            .collect();
        let registry = Registry::new(&planted).unwrap();
        let needs_head: Vec<_> = needs(&dense_4bit())
            .unwrap()
            .into_iter()
            .filter(|n| n.operation == Operation::Head)
            .collect();
        let bands: Vec<Band> = served_bands(page())
            .into_iter()
            .filter(|b| b.phase() == Phase::PrefillChunk && b.rows().range().0 >= 17)
            .collect();
        let bound = bind_bands(&registry, &machine, &needs_head, Purpose::Serve, &bands).unwrap();
        let e = agree(
            &bound,
            AcceleratorKind::Metal,
            AttnRead::PagedDecode,
            certified(&bound),
        )
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("operation=head")
                && e.contains("chosen=mlx-qmm")
                && e.contains("executor=mlx-qmv"),
            "{e}"
        );
    }

    /// Packet B1-FACTS. `page_tokens` and `ran_without` of every row are what
    /// its run files record, file by file.
    #[test]
    fn the_proven_rows_state_what_their_run_files_record() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/m1/mlx3/run");
        let mut seen = vec![0usize; PROVEN.len()];
        for read in ["gather-sdpa", "paged-decode"] {
            for width in ["4bit", "8bit"] {
                for run in ["A", "B"] {
                    let path = root.join(read).join(format!("{width}-ours-{run}.txt"));
                    let text = std::fs::read_to_string(&path)
                        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                    let field = |key: &str| -> Vec<&str> {
                        let lines: Vec<&str> = text
                            .lines()
                            .filter_map(|l| l.strip_prefix(key)?.strip_prefix(' '))
                            .collect();
                        assert_eq!(lines.len(), 1, "{}: {key}", path.display());
                        lines[0].split_whitespace().collect()
                    };
                    let digest = field("weights_digest")[0];
                    let i = PROVEN
                        .iter()
                        .position(|p| p.weights_digest == digest)
                        .unwrap_or_else(|| panic!("{}: no row for {digest}", path.display()));
                    seen[i] += 1;
                    let page: u32 = field("page_tokens")[0].parse().unwrap();
                    assert_eq!(PROVEN[i].page_tokens, page, "{}", path.display());
                    assert_eq!(
                        PROVEN[i].ran_without,
                        field("ignored_prefixes").as_slice(),
                        "{}",
                        path.display()
                    );
                }
            }
        }
        assert_eq!(seen, vec![4; PROVEN.len()], "each row in four run files");
    }

    /// Packet B1-FACTS. With the facts each row attaches with, the plan is
    /// main's before the literals were moved, input for input, refusals
    /// included. The repository holds no configuration of the proven
    /// checkpoints, so the models are the real extracts of `om-discover`.
    /// That plan counted no state outside the pool, so none is made here.
    ///
    /// Main sized the pages in the state's type. Sized so again the plan is
    /// main's to the letter; in the pages' own type (AIN-1) every plan main
    /// made with a width it chose freely or was told is still main's, and only
    /// widths the memory held down, and refusals, move.
    #[test]
    fn each_proven_row_plans_as_main_did() {
        // The pin still names `persist`, off in every plan; the setting is gone.
        let pin = include_str!("../testdata/mlx-plan-0b7998f.txt").replace("persist: false, ", "");
        let want: Vec<&str> = pin.lines().filter(|l| !l.starts_with('#')).collect();
        for (p, as_main) in PROVEN.iter().flat_map(|p| [(p, true), (p, false)]) {
            let mut facts = read_facts(&proven_towers(), p).unwrap();
            if as_main {
                facts.kv_dtype.value = facts.state_dtype.value;
            }
            let mut got = Vec::new();
            for (name, json) in [
                (
                    "hybrid",
                    include_str!("../../om-discover/testdata/qwen3_6_moe_text_config.json"),
                ),
                (
                    "qwq",
                    include_str!("../../om-discover/testdata/qwq_32b_qwen2.json"),
                ),
            ] {
                let model = om_discover::from_config_json(json).unwrap().facts();
                for budget in [Some(6u64 << 30), Some(8u64 << 30), Some(1024u64 << 30)] {
                    for mr in [None, Some(2u32), Some(3)] {
                        for ctx in [64u32, 65, 2048, 8192] {
                            for (prefix, stride) in [
                                (PrefixChoice::Off, None),
                                (PrefixChoice::Dag, Some(1u32)),
                                (PrefixChoice::Dag, Some(2)),
                            ] {
                                let cfg = MlxConfig {
                                    max_running: mr,
                                    context_tokens: ctx,
                                    prefix,
                                    checkpoint_stride: stride,
                                    state_residency: false,
                                    overlap: false,
                                    // The pin is main's plan, a page a piece
                                    // (PIECE-SERVE made pieces the default).
                                    piece: Some(PieceChoice::Page),
                                    ..MlxConfig::default()
                                };
                                let mut r = sched_on(&model, &facts, 1 << 30, budget, &cfg);
                                // Main's default was 4; a plan made wider
                                // since is main's when told 4.
                                if r.as_ref().is_ok_and(|s| s.max_running > 4) {
                                    let four = MlxConfig {
                                        max_running: Some(4),
                                        ..cfg.clone()
                                    };
                                    r = sched_on(&model, &facts, 1 << 30, budget, &four);
                                }
                                // Stage OFF added `spill_snapshots`, after the
                                // pin; with no `--restore-points` it is off,
                                // and the rest must still be main's.
                                let r = r.map(|s| {
                                    assert!(!s.spill_snapshots);
                                    assert!(!s.prompt_end_states); // MEM-6, after the pin
                                    format!("{s:?}")
                                        .replace(", spill_snapshots: false", "")
                                        .replace(", prompt_end_states: false", "")
                                        .replace(", piece_tokens: None", "") // PR-PIECE-PLAN
                                        // MEM-8, after the pin: off in every plan.
                                        .replace(", resume_value: false, byte_budget: None", "")
                                });
                                let line = format!(
                                    "{name} {budget:?} {mr:?} {ctx} {prefix:?} {stride:?} => {}",
                                    match r {
                                        Ok(s) => s,
                                        Err(e) => format!("ERR {e}"),
                                    }
                                );
                                got.push((mr, line));
                            }
                        }
                    }
                }
            }
            assert_eq!(got.len(), want.len(), "{}", p.name);
            let mut kept = 0;
            for ((stated, g), w) in got.iter().zip(&want) {
                let held_down = stated.is_none() && !w.contains("max_running: 4,");
                if as_main || !(w.contains("=> ERR") || held_down) {
                    assert_eq!(g, w, "{}", p.name);
                    kept += 1;
                }
            }
            // Of the 122 plans main made, the memory held 2 down.
            assert_eq!(kept, if as_main { want.len() } else { 120 }, "{}", p.name);
        }
    }

    /// Packet RES. As served, each sequence of a recurrent model needs room
    /// for three more states than its pool rows.
    #[test]
    fn the_plan_counts_the_states_kept_as_arrays() {
        let facts = read_facts(&proven_towers(), &PROVEN[0]).unwrap();
        let json = include_str!("../../om-discover/testdata/qwen3_6_moe_text_config.json");
        let model = om_discover::from_config_json(json).unwrap().facts();
        let per_sequence = |state_residency, overlap| {
            let cfg = MlxConfig {
                context_tokens: 2048,
                state_residency,
                overlap,
                ..MlxConfig::default()
            };
            // At most one sequence fits, so the refusal states the bytes it needs.
            let e = sched_on(&model, &facts, 1 << 30, Some(2_450_000_000), &cfg)
                .unwrap_err()
                .to_string();
            let tail = e.split_once("per_sequence_bytes=").expect(&e).1;
            let digits: String = tail.chars().take_while(char::is_ascii_digit).collect();
            digits.parse::<u64>().unwrap()
        };
        let pool_only = per_sequence(false, false);
        const STATE: u64 = 65_863_680;
        assert_eq!(per_sequence(false, true), pool_only + STATE);
        assert_eq!(per_sequence(true, false), pool_only + 2 * STATE);
        let served = MlxConfig::default();
        assert_eq!(
            per_sequence(served.state_residency, served.overlap),
            pool_only + 3 * STATE
        );
    }

    /// AIN-10: the memory plan sizes a sequence for the states the server
    /// holds for it and no others: its rows of the snapshot pool, and those
    /// outside the pool.
    #[test]
    fn the_states_planned_are_the_rows_opened_and_those_outside_the_pool() {
        const STATE: u64 = 65_863_680;
        const PAGES: u64 = 2048 * 20_480;
        for (prefix, stride, rows) in [
            (PrefixChoice::Off, None, 2),
            (PrefixChoice::Dag, Some(1), 2 + 32),
            (PrefixChoice::Dag, Some(5), 2 + 7),
            (PrefixChoice::Dag, Some(32), 2 + 1),
        ] {
            for (overlap, state_residency) in
                [(false, false), (false, true), (true, false), (true, true)]
            {
                let cfg = MlxConfig {
                    context_tokens: 2048,
                    prefix,
                    checkpoint_stride: stride,
                    overlap,
                    state_residency,
                    ..MlxConfig::default()
                };
                let s = sched_on(&hybrid(), &mlx(), 1 << 30, budget(1024), &cfg).unwrap();
                assert_eq!(s.snapshot_count, rows * s.max_running, "{cfg:?}");
                // No sequence fits this budget: the refusal states its bytes.
                let e = sched_on(&hybrid(), &mlx(), 1 << 30, Some((2 << 30) + 1), &cfg)
                    .unwrap_err()
                    .to_string();
                let tail = e.split_once("per_sequence_bytes=").expect(&e).1;
                let digits: String = tail.chars().take_while(char::is_ascii_digit).collect();
                let states = u64::from(rows + cfg.states_outside_pool());
                assert_eq!(
                    digits.parse::<u64>().unwrap(),
                    PAGES + states * STATE,
                    "{cfg:?}"
                );
            }
        }
    }

    /// Packet B1-FACTS. Each fact is reported with where it was read.
    #[test]
    fn every_fact_names_its_source() {
        let lines = mlx().lines();
        let got: Vec<(&str, &str)> = lines
            .iter()
            .map(|l| (l.name.as_str(), l.value.as_str()))
            .collect();
        assert_eq!(
            got,
            [
                ("page_tokens", "64"),
                ("kv_dtype", "bf16"),
                ("state_dtype", "f32"),
                ("ignored_prefixes", "vision_tower.")
            ]
        );
        assert_eq!(
            lines[0].source,
            "PR-MLX-3 row R-030: page_tokens in its run files (evidence/m1/mlx3/run/)"
        );
        for l in &lines[1..3] {
            assert!(
                l.source
                    .starts_with("executor requirement: rt_mlx_model_executor.cpp S4 and S14"),
                "{l:?}"
            );
        }
        assert_eq!(
            lines[3].source,
            "checkpoint config.json: vision_config declared; tensor names outside the text \
             prefix \"language_model.\" in the weight headers"
        );
        // The width: the operator's, what the memory holds, or the default cap.
        let facts = hybrid();
        let width = |max_running, bytes| {
            let cfg = MlxConfig {
                max_running,
                ..MlxConfig::default()
            };
            let device = reports(bytes, None);
            let p = plan_sourced(&facts, &mlx(), 1 << 30, Some(&device), &cfg).ok()?;
            assert_eq!(p.lines()[0].name, "max_running");
            Some((p.max_running.value, p.lines()[0].source.clone()))
        };
        assert_eq!(
            width(Some(3), 1024 << 30),
            Some((3, "operator: --max-running".to_string()))
        );
        let (n, why) = width(None, 1024 << 30).unwrap();
        assert!(
            n == DEFAULT_MAX_RUNNING && why.contains("default cap, one GPU decode pass"),
            "{why}"
        );
        // The first budget that starts holds fewer than the cap.
        let (n, why) = (2u64..).find_map(|step| width(None, step << 26)).unwrap();
        assert!(
            (MIN_RUNNING..DEFAULT_MAX_RUNNING).contains(&n)
                && why.starts_with("memory plan: what the device budget holds (usable_bytes="),
            "{n} {why}"
        );
    }

    /// Packet B1-FACTS. The page size is the attached one, not a constant:
    /// another row's size plans at that size, and one the memory plan cannot
    /// count in is refused with its source.
    #[test]
    fn the_page_size_is_the_attached_one_and_a_bad_one_is_refused() {
        let facts = hybrid();
        let cfg = MlxConfig {
            max_running: Some(2),
            context_tokens: 2048,
            ..MlxConfig::default()
        };
        let mut other = mlx();
        other.page_tokens.value = 32;
        let s = sched_on(&facts, &other, 1 << 30, budget(1024), &cfg).unwrap();
        assert_eq!((s.page_tokens, s.prefill_chunk), (32, 32));
        // Pieces of 256 are 8 of these pages (PIECE-256).
        assert_eq!(s.piece_tokens, Some(256));
        assert_eq!((s.page_count, s.token_budget), (2 * 64, 256 + 1));
        let paged = MlxConfig {
            piece: Some(PieceChoice::Page),
            ..cfg.clone()
        };
        let s = sched_on(&facts, &other, 1 << 30, budget(1024), &paged).unwrap();
        assert_eq!((s.page_count, s.token_budget), (2 * 64, 2 * 32));
        for bad in [0, 8, 24, 65] {
            other.page_tokens.value = bad;
            let e = sched_on(&facts, &other, 1 << 30, budget(1024), &cfg)
                .unwrap_err()
                .to_string();
            assert!(
                e.starts_with("server.mlx: the memory plan counts in om-intel's pages")
                    && e.contains(&format!("page_tokens={bad}, intel_page_tokens=16"))
                    && e.contains("source=PR-MLX-3 row R-030"),
                "{e}"
            );
        }
    }

    /// Packet PIECE-SERVE. A recurrent model under the library math reads a
    /// prompt in pieces of 256 unless asked for 512 or for pages; the step holds one
    /// piece and a row for every other sequence; nothing else in the plan
    /// moves, and the plan says where the piece came from.
    #[test]
    fn a_recurrent_model_is_read_in_pieces_of_256_by_default() {
        assert_eq!(PIECE_TOKENS_MAX, om_intel::PREFILL_CHUNK);
        assert_eq!((served_rows(64), served_rows(1024)), (512, 1024));
        let facts = hybrid();
        let plan = |cfg: &MlxConfig| {
            plan_sourced(
                &facts,
                &mlx(),
                1 << 30,
                Some(&reports(1024 << 30, None)),
                cfg,
            )
        };
        for (n, stride, prefix, piece) in [
            (2u32, None, PrefixChoice::Off, None),
            (3, None, PrefixChoice::Off, None),
            (16, None, PrefixChoice::Off, None),
            // The longest piece, for long prompts under light load.
            (2, None, PrefixChoice::Off, Some(PieceChoice::Tokens(512))),
            // Under the typed DAG, taken when asked.
            (
                4,
                Some(1),
                PrefixChoice::Dag,
                Some(PieceChoice::Tokens(512)),
            ),
        ] {
            let cfg = MlxConfig {
                max_running: Some(n),
                context_tokens: 2048,
                prefix,
                checkpoint_stride: stride,
                piece,
                ..MlxConfig::default()
            };
            let p = plan(&cfg).unwrap();
            let s = p.sched.clone();
            let tokens = if piece.is_some() { 512 } else { 256 };
            assert_eq!((s.piece_tokens, s.prefill_chunk), (Some(tokens), page()));
            assert_eq!(s.token_budget, tokens + n - 1);
            let line = p
                .lines()
                .into_iter()
                .find(|l| l.name == "piece_tokens")
                .unwrap();
            assert_eq!(line.value, tokens.to_string());
            let named = match piece {
                None => "PIECE-256",
                Some(_) => "operator: --piece-tokens",
            };
            assert!(line.source.contains(named), "{}", line.source);
            let paged = plan(&MlxConfig {
                piece: Some(PieceChoice::Page),
                ..cfg.clone()
            })
            .unwrap();
            assert_eq!(
                (paged.sched.piece_tokens, paged.sched.token_budget),
                (None, n * page())
            );
            let line = paged
                .lines()
                .into_iter()
                .find(|l| l.name == "piece_tokens")
                .unwrap();
            assert_eq!(line.value, "page");
            let flag = Source::Operator {
                flag: "--piece-tokens page",
            };
            assert_eq!(line.source, flag.to_string());
            // The rest of the plan, memory included, is the same either way.
            assert_eq!(
                SchedulerConfig {
                    piece_tokens: None,
                    token_budget: 0,
                    ..s
                },
                SchedulerConfig {
                    token_budget: 0,
                    ..paged.sched.clone()
                }
            );
            assert_eq!(p.memory, paged.memory);
        }
    }

    /// Packet PIECE-SERVE. Where PIECE-PARITY did not prove pieces the
    /// default is a page and a piece asked for is refused by name, as is one
    /// the scheduler would refuse (`ConfigPieces`) or longer than the rows
    /// the kernels are bound for.
    #[test]
    fn a_piece_where_parity_did_not_prove_it_is_a_page_or_refused() {
        let at = |cfg: &MlxConfig, recurrent: bool| served_piece(cfg, recurrent, 64);
        let ask = |n: u32| MlxConfig {
            piece: Some(PieceChoice::Tokens(n)),
            ..MlxConfig::default()
        };
        // Asked for: whole pages up to 512; a page is one page a piece.
        for (n, want) in [
            (512, Some(512)),
            (256, Some(256)),
            (128, Some(128)),
            (64, None),
        ] {
            let got = at(&ask(n), true).unwrap();
            assert_eq!(got.value, want, "{n}");
            assert_eq!(
                got.source,
                Source::Operator {
                    flag: "--piece-tokens"
                }
            );
        }
        for n in [0, 96, 576, 1024] {
            let e = at(&ask(n), true).unwrap_err().to_string();
            assert!(
                e.contains(&format!("piece_tokens={n}, page_tokens=64")),
                "{e}"
            );
        }
        // A page of 512 or more: one page a piece by default.
        assert_eq!(
            served_piece(&MlxConfig::default(), true, 512)
                .unwrap()
                .value,
            None
        );
        // No recurrent layer: pieces are not its plan.
        assert_eq!(at(&MlxConfig::default(), false).unwrap().value, None);
        assert_eq!(
            at(
                &MlxConfig {
                    piece: Some(PieceChoice::Page),
                    ..MlxConfig::default()
                },
                false
            )
            .unwrap()
            .value,
            None
        );
        let e = at(&ask(256), false).unwrap_err().to_string();
        assert!(e.contains("no recurrent layer"), "{e}");
        // Unproven: another math, the typed DAG without a state at every page
        // edge, a page that 512 is not a whole number of.
        let unproven = [
            (
                MlxConfig {
                    math: Math::Pinned,
                    ..MlxConfig::default()
                },
                64,
                "library math only (math=pinned)",
            ),
            (
                MlxConfig {
                    math: Math::Fixed,
                    ..MlxConfig::default()
                },
                64,
                "library math only (math=fixed)",
            ),
            (
                MlxConfig {
                    prefix: PrefixChoice::Dag,
                    checkpoint_stride: Some(4),
                    ..MlxConfig::default()
                },
                64,
                "every page edge (prefix=Dag, checkpoint_stride=4)",
            ),
            (
                MlxConfig {
                    prefix: PrefixChoice::Pages,
                    ..MlxConfig::default()
                },
                64,
                "every page edge (prefix=Pages, checkpoint_stride=absent)",
            ),
            (MlxConfig::default(), 48, "page_tokens=48"),
        ];
        for (cfg, page_tokens, why) in unproven {
            let d = served_piece(&cfg, true, page_tokens).unwrap();
            assert_eq!(d.value, None, "{why}");
            assert!(d.source.to_string().contains(why), "{}", d.source);
            let asked = MlxConfig {
                piece: Some(PieceChoice::Tokens(page_tokens * 2)),
                ..cfg.clone()
            };
            let e = served_piece(&asked, true, page_tokens)
                .unwrap_err()
                .to_string();
            assert!(
                e.contains("is not served here")
                    && e.contains(why)
                    && e.contains("--piece-tokens page"),
                "{e}"
            );
            let paged = MlxConfig {
                piece: Some(PieceChoice::Page),
                ..cfg
            };
            assert_eq!(served_piece(&paged, true, page_tokens).unwrap().value, None);
        }
        // The typed DAG with a state at every page edge: a page by default,
        // since PIECE-PARITY reused nothing, and a piece when asked.
        let every = MlxConfig {
            prefix: PrefixChoice::Dag,
            checkpoint_stride: Some(1),
            ..MlxConfig::default()
        };
        let d = at(&every, true).unwrap();
        assert_eq!(d.value, None);
        assert!(
            d.source.to_string().contains("nothing reused"),
            "{}",
            d.source
        );
        let asked = MlxConfig {
            piece: Some(PieceChoice::Tokens(512)),
            ..every
        };
        assert_eq!(at(&asked, true).unwrap().value, Some(512));
        // Through the plan: the DAG at a stride of 4 pages plans a page a
        // piece, and refuses a piece asked for.
        let facts = hybrid();
        let dag = MlxConfig {
            max_running: Some(2),
            context_tokens: 2048,
            prefix: PrefixChoice::Dag,
            checkpoint_stride: Some(4),
            ..MlxConfig::default()
        };
        let s = sched_on(&facts, &mlx(), 1 << 30, budget(1024), &dag).unwrap();
        assert_eq!((s.piece_tokens, s.token_budget), (None, 2 * page()));
        let e = sched_on(
            &facts,
            &mlx(),
            1 << 30,
            budget(1024),
            &MlxConfig {
                piece: Some(PieceChoice::Tokens(512)),
                ..dag
            },
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("--piece-tokens 512 is not served here"), "{e}");
    }

    /// Packet B1-FACTS. A row with no page size, and a checkpoint whose files
    /// leave other towers out than its row ran without, are refused by name.
    #[test]
    fn a_missing_page_size_and_other_towers_are_refused_by_name() {
        let bad = Proven {
            page_tokens: 0,
            ..PROVEN[1]
        };
        let e = read_facts(&proven_towers(), &bad).unwrap_err().to_string();
        assert_eq!(
            e,
            "server.mlx: H-ENGINE-01: the PR-MLX-3 row states no page size, and none is guessed \
             (checkpoint=Qwen3.5-0.8B 4-bit, row=R-030, page_tokens=0)"
        );
        for (prefixes, read) in [
            (vec![], "none"),
            (vec!["visual.".to_string()], "visual."),
            (
                vec!["mtp.".to_string(), "vision_tower.".to_string()],
                "mtp.|vision_tower.",
            ),
        ] {
            let towers = Towers {
                prefixes,
                ..proven_towers()
            };
            let e = read_facts(&towers, &PROVEN[0]).unwrap_err().to_string();
            assert_eq!(
                e,
                format!(
                    "server.mlx: H-ENGINE-01: the towers this checkpoint's own files leave \
                     outside the text model are not the ones its PR-MLX-3 row ran without \
                     (read={read}, ran_without=vision_tower., text_prefix=\"language_model.\", \
                     row=R-030)"
                )
            );
        }
        // The real Qwen3.6 extract states no tower: with text tensors only it
        // reads none, which is not what the rows ran without.
        let towers = om_discover::towers_from_config(
            include_str!("../../om-discover/testdata/qwen3_6_moe_text_config.json"),
            &["language_model.model.layers.0.input_layernorm.weight".to_string()],
            "language_model.",
        )
        .unwrap();
        let e = read_facts(&towers, &PROVEN[0]).unwrap_err().to_string();
        assert!(e.contains("(read=none, ran_without=vision_tower."), "{e}");
        // What the executor is told to leave unread is what was read.
        assert_eq!(
            settings(&mlx()).ignored_prefixes,
            vec!["vision_tower.".to_string()]
        );
        // A row's list is compared as a set.
        let twice = Proven {
            ran_without: &["vision_tower.", "vision_tower."],
            ..PROVEN[0]
        };
        assert_eq!(read_facts(&proven_towers(), &twice).unwrap(), mlx());
    }

    // ------------------------------------------------------------ AI-M0

    /// The M1's record with another working set and largest buffer: a test
    /// input, not a device anyone probed.
    fn reports(working_set: u64, max_buffer_bytes: Option<u64>) -> Accelerator {
        Accelerator {
            working_set_bytes: Some(working_set),
            max_buffer_bytes,
            ..m1_metal()
        }
    }

    /// The baseline model, Qwen3.5-0.8B, as ledger row R-008 recorded it: 24
    /// layers, 6 full attention (2 K/V heads of 256, ONE_MIND.md §3.7) and 18
    /// gated-delta holding 5,050,368 state elements a sequence, vocabulary
    /// 248,320. The layer records are the 35B extract's with those figures.
    fn baseline() -> ModelFacts {
        let mut facts = dense_4bit();
        let of = |kind| *facts.layers.iter().find(|l| l.kind == kind).unwrap();
        let mut attention = of(LayerKind::FullAttention);
        (attention.kv_heads, attention.head_dim) = (2, 256);
        let mut delta = of(LayerKind::GatedDelta);
        delta.state_elems = 5_050_368 / 18;
        facts.layers = (0..24)
            .map(|i| if i % 4 == 3 { attention } else { delta })
            .collect();
        facts.vocab_size = 248_320;
        facts
    }

    /// Tensor bytes of the two proven checkpoints' weight files, 4-bit and
    /// 8-bit, the vision tower with them (`evidence/weights/m1/*-stdout-facts-20261213.txt`).
    const BASELINE_WEIGHTS: [u64; 2] = [625_124_032, 1_001_071_296];

    /// The bytes of the 8-bit one the executor reads: 201,185,792 are the
    /// tower's (`evidence/crate-audit/om-intel/PREREG-FIX.txt`, AIN-9).
    const BASELINE_READ_8BIT: u64 = 799_885_504;

    /// AIN-1, AIN-9 and AIN-10, how many sequences of 8,192 tokens fit the M1
    /// as served, five states a sequence: with pages and weights sized as
    /// before 12, with the pages in their own type 18, with the tower left
    /// out 19. Without the overlapped step a sequence has one state fewer.
    #[test]
    fn the_m1_fits_the_sequences_its_page_type_and_read_weights_allow() {
        let fits = |facts: &MlxFacts, weights, overlap| {
            let cfg = MlxConfig {
                overlap,
                ..MlxConfig::default()
            };
            let p = plan_sourced(&baseline(), facts, weights, Some(&m1_metal()), &cfg).unwrap();
            // What the server chooses, and the shape of a step.
            assert_eq!(p.sched.max_running, DEFAULT_MAX_RUNNING);
            assert_eq!((p.sched.page_tokens, p.sched.prefill_chunk), (64, 64));
            assert_eq!((p.sched.page_count, p.sched.snapshot_count), (1024, 16));
            let source = p.max_running.source.to_string();
            let (_, n) = source.split_once("(fits=").unwrap();
            n.trim_end_matches(')').parse::<u64>().unwrap()
        };
        let mut wide = mlx();
        wide.kv_dtype.value = wide.state_dtype.value;
        let whole = BASELINE_WEIGHTS[1];
        assert_eq!(fits(&wide, whole, true), 12);
        assert_eq!(fits(&mlx(), whole, true), 18);
        assert_eq!(fits(&mlx(), BASELINE_READ_8BIT, true), 19);
        assert_eq!(fits(&mlx(), BASELINE_READ_8BIT, false), 21);
    }

    /// The baseline's gated-delta widths, as its `config.json` states them.
    const WIDTHS: GatedDeltaGeometry = GatedDeltaGeometry {
        key_heads: 16,
        value_heads: 16,
        key_dim: 128,
        value_dim: 128,
        conv_kernel: 4,
    };

    fn plan_in(math: Math, cfg: MlxConfig) -> Result<Planned, OmError> {
        let facts = MlxFacts {
            gated_delta: Some(WIDTHS),
            ..mlx()
        };
        let cfg = MlxConfig {
            math,
            overlap: false,
            ..cfg
        };
        plan_sourced(
            &baseline(),
            &facts,
            BASELINE_READ_8BIT,
            Some(&m1_metal()),
            &cfg,
        )
    }

    /// AIN-11: each math's plan is of the pools the engine allocates for it.
    /// The bytes are the engine's own report on the 8-bit checkpoint
    /// (`the_8bit_engine_reports_the_pools_of_each_math`, om-drive), and the
    /// allocated totals are those of `REVIEW.txt`, finding 1.
    #[test]
    fn each_math_is_planned_with_the_pools_the_engine_allocates() {
        let float = (786_432, 20_201_472);
        for (math, width, (page, state)) in [
            (Math::Library, 8u32, float),
            (Math::Pinned, 8, float),
            (Math::Exact, 8, float),
            // No pass of several rows: the default stays 4.
            (Math::Fixed, 4, (1_579_008, 39_077_208)),
        ] {
            let p = plan_in(math, MlxConfig::default()).unwrap();
            let (pages, states) = (128 * width, 2 * width);
            assert_eq!(
                (p.sched.page_count, p.sched.snapshot_count),
                (pages, states)
            );
            assert_eq!(
                p.memory.page_pool_bytes,
                u64::from(pages) * page,
                "{math:?}"
            );
            assert_eq!(
                p.memory.snapshot_store_bytes,
                u64::from(states) * state,
                "{math:?}"
            );
        }
        let p = plan_in(Math::Fixed, MlxConfig::default()).unwrap().memory;
        assert_eq!(p.page_pool_bytes + p.snapshot_store_bytes, 1_121_069_760);
    }

    /// AIN-11: key and value heads are told apart, and a layer that reads
    /// another's pages adds none. The widths are chosen all different, so no
    /// two can be swapped; the bytes are worked out by hand from the layout.
    #[test]
    fn fixed_math_tells_the_head_counts_apart_and_leaves_out_shared_pages() {
        let widths = GatedDeltaGeometry {
            key_heads: 2,
            value_heads: 4,
            key_dim: 8,
            value_dim: 16,
            conv_kernel: 4,
        };
        let mut model = baseline();
        let recurrent = |l: &&mut om_engine_ir::model::LayerFacts| l.kind == LayerKind::GatedDelta;
        let layers = model.layers.iter_mut().filter(recurrent);
        // [4, 16, 8] of state and 3 rows of 2 * 2 * 8 + 4 * 16 of history.
        let layers = layers.map(|l| l.state_elems = 512 + 288).count() as u64;
        let own = fixed_units(&model, Some(&widths)).unwrap();
        assert_eq!(own.snapshot_bytes, layers * (512 * 8 + 16 + 288 * 4 + 12));
        // A page of 16 tokens: in each of 6 layers, K and V, 8 heads, 256
        // mantissas and an exponent of 4 bytes. (Two heads would not tell a
        // product of the head count from a sum.)
        let mut heads = model.clone();
        for l in heads.layers.iter_mut().filter(|l| l.kind.is_attention()) {
            l.kv_heads = 8;
        }
        let eight = fixed_units(&heads, Some(&widths)).unwrap();
        assert_eq!(eight.page_bytes, 16 * 6 * 2 * 8 * 257 * 4);

        let attention = |l: &om_engine_ir::model::LayerFacts| l.kind.is_attention();
        let first = model.layers.iter().position(attention).unwrap();
        let last = model.layers.iter().rposition(attention).unwrap();
        let owners = model.layers.iter().filter(|l| attention(l)).count() as u64;
        model.layers[last].kv_source = Some(first as u32);
        let shared = fixed_units(&model, Some(&widths)).unwrap();
        assert_eq!(shared.page_bytes, own.page_bytes / owners * (owners - 1));
        assert_eq!(shared.snapshot_bytes, own.snapshot_bytes);
    }

    /// AIN-11, the widths of the M1 under `--math fixed`: ten sequences of
    /// 8,192 tokens and not the 21 the float pools would fit, and AI-M0's
    /// buffer clause over the pages as they are allocated. (Before AIN-1 it
    /// said twelve: the pages came out right by accident, the states half.)
    #[test]
    fn fixed_math_fits_the_sequences_its_own_pools_leave_room_for() {
        let width = |n| MlxConfig {
            max_running: Some(n),
            ..MlxConfig::default()
        };
        assert!(plan_in(Math::Library, width(21)).is_ok());
        assert!(plan_in(Math::Fixed, width(10)).is_ok());
        for n in [11, 21] {
            let e = plan_in(Math::Fixed, width(n)).unwrap_err().to_string();
            assert!(e.contains(&format!("(asked={n}, fits=10,")), "{e}");
        }
        let context = |context_tokens| MlxConfig {
            context_tokens,
            ..MlxConfig::default()
        };
        let long = plan_in(Math::Fixed, context(65_536)).unwrap();
        assert_eq!(long.sched.max_running, 2);
        assert!(plan_in(Math::Fixed, context(98_304)).is_err());
        // The clause itself: two sequences of 65,536 tokens are 2,048 pages.
        let facts = MlxFacts {
            gated_delta: Some(WIDTHS),
            ..mlx()
        };
        let cfg = MlxConfig {
            math: Math::Fixed,
            overlap: false,
            max_running: Some(2),
            ..context(65_536)
        };
        let on = |buffer| {
            let device = reports(1 << 40, Some(buffer));
            plan_sourced(&baseline(), &facts, 1 << 30, Some(&device), &cfg)
        };
        assert!(on(2048 * 1_579_008).is_ok());
        let e = on(2048 * 1_579_008 - 1).unwrap_err().to_string();
        assert!(e.starts_with("server.mlx: AI-M0: the page pool"), "{e}");
    }

    /// Fixed-point math is sized from the layers' widths: without them, or
    /// with widths that are not this model's, nothing is planned.
    #[test]
    fn fixed_math_is_not_planned_without_the_layers_own_widths() {
        let cfg = MlxConfig {
            math: Math::Fixed,
            overlap: false,
            ..MlxConfig::default()
        };
        let other = GatedDeltaGeometry {
            conv_kernel: 5,
            ..WIDTHS
        };
        for (gated_delta, elems) in [(None, "none"), (Some(other), "286720")] {
            let facts = MlxFacts {
                gated_delta,
                ..mlx()
            };
            let e = plan_sourced(&baseline(), &facts, 1 << 30, Some(&m1_metal()), &cfg)
                .unwrap_err()
                .to_string();
            assert!(
                e.contains("--math fixed") && e.contains(&format!("elems_of_the_widths={elems},")),
                "{e}"
            );
        }
    }

    /// The backend is handed the plan the scheduler's settings came from: the
    /// engine is held to it at open, and the working memory shown beside it.
    #[test]
    fn the_backend_is_given_the_memory_plan() {
        let planned = plan_in(Math::Fixed, MlxConfig::default()).unwrap();
        let backend = backend_config(planned.clone(), &MlxConfig::default());
        assert_eq!(backend.memory, Some(planned.memory));
        assert_eq!(backend.sched, planned.sched);
    }

    /// On the 8-bit checkpoint itself: the facts attach and `intel` both take
    /// give the weights without the tower and both layouts' pools.
    #[test]
    fn the_8bit_checkpoint_is_read_as_the_plan_needs_it() {
        let Some(dir) = std::env::var_os("OM_MLX_MODEL_8BIT") else {
            println!("not run: OM_MLX_MODEL_8BIT is unset");
            return;
        };
        let checkpoint = discover(Path::new(&dir)).unwrap();
        let model = checkpoint.description.facts();
        let read = read_checkpoint(&checkpoint, &PROVEN[0]).unwrap();
        assert_eq!(read.weights_bytes, BASELINE_READ_8BIT);
        assert_eq!(read.facts.gated_delta, Some(WIDTHS));
        assert_eq!(
            read.facts.layout(&model, Math::Fixed).unwrap(),
            PoolLayout::Units(PoolUnits {
                page_bytes: 1_579_008 / 4,
                snapshot_bytes: 39_077_208,
            })
        );
    }

    /// AIN-4: the server's own binding refuses a stated element type the bound
    /// kernels do not store, in the words `intel` refuses it in, and a
    /// registry whose stores are not the executor's.
    #[test]
    fn a_type_the_bound_kernels_do_not_store_is_refused_at_the_servers_binding() {
        let (substrate, metal) = (m1_mlx(), m1_metal());
        let machine = Machine {
            substrate: &substrate,
            accelerator: Some(&metal),
        };
        let arch = arch_of(&machine);
        let mut model = dense_4bit();
        assert_eq!(model.dtype, Some(Dtype::Bf16));
        assert!(served_kernels(&machine, &arch, &model, page()).is_ok());
        model.dtype = Some(Dtype::F16);
        let server = served_kernels(&machine, &arch, &model, page())
            .unwrap_err()
            .to_string();
        assert!(
            server.starts_with("intel.kernels: AI-K3: the model states f16 (dtype)"),
            "{server}"
        );
        let intel = om_intel::select_kernels(&machine, &arch, &model, Purpose::Serve);
        assert_eq!(server, intel.unwrap_err().to_string());
        executor_stores(mlx().storage()).unwrap();
        let e = executor_stores(Storage {
            state: Some(Dtype::Bf16),
            ..mlx().storage()
        })
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("store the recurrent state in another element type")
                && e.contains("registry=bf16, executor=f32"),
            "{e}"
        );
    }

    /// H-INT-2: on the M1 of R-006 both baseline checkpoints are planned as
    /// they are when the server passes the working set with no rule: at the
    /// default width of 8 (4 until 2026-12-28), 1024 pages, 16 snapshots.
    /// Neither pool is near the largest buffer.
    #[test]
    fn the_m1_plans_the_baseline_as_before_with_the_budget_rule_named() {
        for (weights, fits) in BASELINE_WEIGHTS.into_iter().zip([19, 18]) {
            let cfg = MlxConfig::default();
            let p = plan_sourced(&baseline(), &mlx(), weights, Some(&m1_metal()), &cfg).unwrap();
            let before = sched_on(&baseline(), &mlx(), weights, Some(5_726_633_984), &cfg);
            assert_eq!(p.sched, before.unwrap());
            assert_eq!(
                (
                    p.sched.max_running,
                    p.sched.page_count,
                    p.sched.snapshot_count
                ),
                (8, 1024, 16)
            );
            assert_eq!(
                p.max_running.source.to_string(),
                format!("memory plan: the default cap, one GPU decode pass (fits={fits})")
            );
            assert_eq!(
                (p.memory.page_pool_bytes, p.memory.snapshot_store_bytes),
                (1024 * 786_432, 16 * 20_201_472)
            );
            // The parts the working memory is reported beside (AIN-8): every
            // admitted sequence's three states outside the pool with them.
            assert_eq!(p.memory.weights_bytes, weights);
            assert_eq!(p.memory.states_outside_pool_bytes, 8 * 3 * 20_201_472);
            assert_eq!(p.memory.working_reserve_bytes, 1 << 30);
            let lines = p.lines();
            let line = |name: &str| {
                let f = lines.iter().find(|f| f.name == name).unwrap();
                (f.value.as_str(), f.source.as_str())
            };
            assert_eq!(
                line("device_budget_bytes"),
                (
                    "5726633984",
                    "memory plan: rule AI-M0, probed: the working set the device reports"
                )
            );
            assert_eq!(line("page_pool_bytes").0, "805306368");
            assert_eq!(line("snapshot_store_bytes").0, "323223552");
            assert_eq!(line("max_buffer_bytes").0, "4294967296");
            let notes: Vec<&str> = lines
                .iter()
                .filter(|f| f.name == "note")
                .map(|f| f.value.as_str())
                .collect();
            assert_eq!(notes, [Note::NoBudgetMargin.to_string()]);
        }
    }

    /// The buffer clause, page pool. A page of the 35B extract is 64 tokens x
    /// 20,480 bytes in bf16, and a context of 65,536 tokens takes 1,024.
    #[test]
    fn the_page_pool_is_held_to_the_largest_buffer_in_the_bytes_allocated() {
        const SEQUENCE: u64 = 1024 * 64 * 20_480;
        let cfg = MlxConfig {
            context_tokens: 65_536,
            ..MlxConfig::default()
        };
        let plan_on = |max_buffer, cfg: &MlxConfig| {
            let device = reports(1 << 40, max_buffer);
            plan_sourced(&hybrid(), &mlx(), 1 << 30, Some(&device), cfg)
        };
        // The default width exactly: the clause changes nothing.
        let exact = plan_on(Some(8 * SEQUENCE), &cfg).unwrap();
        assert_eq!(
            (exact.sched.max_running, exact.memory.page_pool_bytes),
            (8, 8 * SEQUENCE)
        );
        let why = exact.max_running.source.to_string();
        assert!(why.contains("the default cap"), "{why}");
        let four = MlxConfig {
            max_running: Some(4),
            ..cfg.clone()
        };
        assert!(plan_on(Some(4 * SEQUENCE), &four).is_ok());
        // One byte less: seven, and the plan says why with both numbers.
        let held = plan_on(Some(8 * SEQUENCE - 1), &cfg).unwrap();
        assert_eq!(
            (held.sched.max_running, held.sched.page_count),
            (7, 7 * 1024)
        );
        assert_eq!(
            held.max_running.source.to_string(),
            "memory plan: rule AI-M0: the page pool is one array and 8 sequences of 1342177280 \
             bytes are 10737418240 bytes, above the device's largest buffer \
             (max_buffer_bytes=10737418239)"
        );
        // The operator's width is refused, not lowered.
        let e = plan_on(Some(4 * SEQUENCE - 1), &four)
            .unwrap_err()
            .to_string();
        assert!(
            e.starts_with("server.mlx: AI-M0: the page pool is one array and 4 sequences")
                && e.contains("5368709120 bytes")
                && e.ends_with("(max_buffer_bytes=5368709119)"),
            "{e}"
        );
        // Room for exactly the fewest sequences the server batches: planned.
        let fewest = plan_on(Some(2 * SEQUENCE), &cfg).unwrap();
        assert_eq!(fewest.sched.max_running, MIN_RUNNING);
        // Fewer than the server batches: refused.
        let e = plan_on(Some(2 * SEQUENCE - 1), &cfg)
            .unwrap_err()
            .to_string();
        assert!(e.starts_with("server.mlx: AI-M0: the page pool"), "{e}");
        // A device that states no largest buffer: planned, and said.
        let open = plan_on(None, &cfg).unwrap();
        assert_eq!(open.sched.max_running, DEFAULT_MAX_RUNNING);
        let lines = open.lines();
        assert!(lines
            .iter()
            .any(|f| f.name == "max_buffer_bytes" && f.value == "not reported"));
        assert!(lines
            .iter()
            .any(|f| f.name == "note" && f.value == Note::BufferLimitUnreported.to_string()));
    }

    /// The buffer clause counts the pages the scheduler reserves: a context
    /// of one token more than 1,024 pages takes 1,025.
    #[test]
    fn the_page_pool_counts_whole_pages_of_a_context() {
        const SEQUENCE: u64 = 1025 * 64 * 20_480;
        let cfg = MlxConfig {
            context_tokens: 65_537,
            ..MlxConfig::default()
        };
        let plan_on = |max_buffer| {
            let device = reports(1 << 40, Some(max_buffer));
            plan_sourced(&hybrid(), &mlx(), 1 << 30, Some(&device), &cfg).unwrap()
        };
        let exact = plan_on(4 * SEQUENCE);
        assert_eq!(
            (exact.sched.max_running, exact.memory.page_pool_bytes),
            (4, 4 * SEQUENCE)
        );
        assert_eq!(plan_on(4 * SEQUENCE - 1).sched.max_running, 3);
    }

    /// The buffer clause, snapshot store: one array too, in f32. Under the
    /// DAG with a checkpoint every 4 pages, a context of 4,096 tokens keeps
    /// 2 + 16 states of 65,863,680 bytes a sequence.
    #[test]
    fn the_snapshot_store_is_held_to_the_largest_buffer_too() {
        const SEQUENCE: u64 = 18 * 65_863_680;
        let cfg = MlxConfig {
            context_tokens: 4096,
            prefix: PrefixChoice::Dag,
            checkpoint_stride: Some(4),
            ..MlxConfig::default()
        };
        let device = reports(1 << 40, Some(4 * SEQUENCE - 1));
        let p = plan_sourced(&hybrid(), &mlx(), 1 << 30, Some(&device), &cfg).unwrap();
        assert_eq!((p.sched.max_running, p.sched.snapshot_count), (3, 3 * 18));
        assert_eq!(p.memory.snapshot_store_bytes, 3 * SEQUENCE);
        let why = p.max_running.source.to_string();
        assert!(why.contains("the snapshot store is one array"), "{why}");
    }

    /// A model with no recurrent layer has no snapshot pool, and the buffer
    /// clause asks nothing of a pool that holds nothing.
    #[test]
    fn a_pool_that_holds_nothing_is_not_held_to_the_buffer() {
        let mut dense = hybrid();
        dense.layers.retain(|l| l.kind.is_attention());
        let device = reports(1 << 40, Some(1 << 40));
        let p = plan_sourced(
            &dense,
            &mlx(),
            1 << 30,
            Some(&device),
            &MlxConfig::default(),
        );
        let p = p.unwrap();
        assert_eq!(p.memory.snapshot_store_bytes, 0);
        assert_eq!(p.sched.max_running, DEFAULT_MAX_RUNNING);
    }

    /// A budget that holds exactly the default width is said to give the
    /// default, and one sequence less is said to be the budget's.
    #[test]
    fn a_budget_that_holds_exactly_the_cap_gives_the_default() {
        let device = reports(1 << 40, None);
        let plan_on = |budget| {
            let cfg = MlxConfig {
                device_budget_bytes: budget,
                ..MlxConfig::default()
            };
            plan_sourced(&hybrid(), &mlx(), 1 << 30, Some(&device), &cfg).unwrap()
        };
        // The budget that is just what the plan of the default width holds.
        let m = plan_on(None).memory;
        let exactly = m.weights_bytes
            + m.page_pool_bytes
            + m.snapshot_store_bytes
            + m.states_outside_pool_bytes
            + m.working_reserve_bytes;
        for (budget, said) in [
            (exactly, "the default cap"),
            (exactly - 1, "what the device budget holds"),
        ] {
            let why = plan_on(Some(budget)).max_running.source.to_string();
            assert!(why.contains(said), "{why}");
        }
    }

    /// The operator's number lowers the budget the plan divides, and a number
    /// above the working set is refused with both.
    #[test]
    fn the_operators_budget_lowers_the_plan_and_never_raises_it() {
        let plan_with = |stated| {
            let cfg = MlxConfig {
                device_budget_bytes: stated,
                ..MlxConfig::default()
            };
            plan_sourced(
                &baseline(),
                &mlx(),
                BASELINE_WEIGHTS[0],
                Some(&m1_metal()),
                &cfg,
            )
        };
        // Room for two sequences of 201,670,656 bytes after weights and reserve.
        let two = 625_124_032 + (1 << 30) + 2 * 201_670_656;
        let p = plan_with(Some(two)).unwrap();
        assert_eq!((p.sched.max_running, p.budget.bytes), (2, two));
        let budget = &p.lines()[1];
        assert_eq!(
            (budget.name.as_str(), budget.source.as_str()),
            (
                "device_budget_bytes",
                "operator: --device-budget (rule AI-M0, declared)"
            )
        );
        let e = plan_with(Some(5_726_633_985)).unwrap_err().to_string();
        assert!(
            e.contains("stated=5726633985, working_set_bytes=5726633984"),
            "{e}"
        );
    }

    /// The serving report on `machine`, the checkpoint standing for one of
    /// `weights` tensor bytes under the first PR-MLX-3 row.
    fn serving_report(
        machine: &Machine<'_>,
        arch: &Result<Option<AcceleratorArch>, OmError>,
        facts: &ModelFacts,
        weights: u64,
        cfg: &MlxConfig,
    ) -> String {
        let mut text = String::new();
        let checkpoint = || Ok((&PROVEN[0], mlx(), weights));
        crate::intel::write_served(&mut text, machine, arch, facts, checkpoint, cfg);
        text
    }

    /// `intel --purpose serve` prints, with no budget typed, the lines the
    /// server attaches with; it prints no second memory plan.
    #[test]
    fn intel_prints_the_plan_the_server_starts_with() {
        let (substrate, metal) = (m1_mlx(), m1_metal());
        let machine = Machine {
            substrate: &substrate,
            accelerator: Some(&metal),
        };
        let arch = arch_of(&machine);
        let cfg = MlxConfig::default();
        let text = serving_report(&machine, &arch, &baseline(), BASELINE_WEIGHTS[0], &cfg);
        let served = served_kernels(&machine, &arch, &baseline(), served_rows(page())).unwrap();
        let (_, facts) = on_device(&PROVEN[0], mlx(), metal.kind, Recurrence::OneToken).unwrap();
        assert!(
            text.contains("  gated_delta_update -> mlx-gated-delta, rt-gdn-one\n"),
            "{text}"
        );
        let planned =
            plan_sourced(&baseline(), &facts, BASELINE_WEIGHTS[0], Some(&metal), &cfg).unwrap();
        for f in attach_lines(&facts, &planned, &served) {
            let line = format!("  {}={} [{}]\n", f.name, f.value, f.source);
            assert!(text.contains(&line), "missing {line}in\n{text}");
        }
        assert!(text.contains("Capacity probes"), "{text}");
        assert_eq!(text.matches("max_running=").count(), 1, "{text}");
        assert!(!text.contains("usable_bytes=4"), "{text}");
        assert!(!text.contains("page_tokens=16"), "{text}");
        // Refusals are the server's too.
        let high = MlxConfig {
            device_budget_bytes: Some(1 << 40),
            ..cfg
        };
        let text = serving_report(&machine, &arch, &baseline(), BASELINE_WEIGHTS[0], &high);
        assert!(!text.contains("Capacity probes"), "{text}");
        assert!(
            text.starts_with("  not resolved: intel.budget: the stated device budget is above"),
            "{text}"
        );
    }
}
