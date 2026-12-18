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
//! has a passing PR-MLX-3 row in [`PROVEN`]. Anything else, and a build
//! without the `mlx` feature or against another MLX version than the rows were
//! taken on, is refused at start with `H-ENGINE-01` and what was found.
//!
//! Greedy only. The scheduler plans no drafts, no embed spans, no seeded draw
//! and no request for logits, and the edge has no field for any of them. Both
//! proven checkpoints are dense, so no mixture-of-experts path is reached.
//!
//! # Why a reply does not depend on what else is running
//!
//! The executor computes each sequence of a step on its own, and a joint step
//! is bit-identical to the solo ones (R-030, gate 7). What is left is that a
//! prompt must be cut into the same chunks whatever the load, since another
//! cut is another sequence of floating-point operations. Three settings make
//! that hold by construction; [`plan`] sets them and its tests pin them.
//!
//! - **The token budget never cuts a chunk.** A recurrent model prefills one
//!   page ([`PAGE_TOKENS`]) a step, and the budget is `max_running` pages, so
//!   every running sequence always fits whole. It also bounds a step: a long
//!   prompt adds one page of work a step to the streams already decoding.
//! - **No recompute.** A preempted sequence would have its generated tokens
//!   prefilled in chunks instead of decoded one by one. Every sequence has its
//!   whole context's pages and its own snapshot pair in the pool, so none is
//!   ever short and none is preempted. A longer request is refused.
//! - **No prefix cache.** A block written by decode steps could be handed to a
//!   later prompt that holds the same tokens and would have been prefilled.
//!   Reuse stays off until a gate shows it keeps the bytes.
//!
//! # Prefill and decode
//!
//! They are separate phases of every plan: the scheduler takes the decode rows
//! first, one token each, then the prefill chunks. A sequence's K/V and
//! recurrent state live only in the page pool and the snapshot store that the
//! plan names; the executor keeps nothing by sequence. A phase can therefore
//! be moved to another device by moving pages, with no change of interface.

use crate::backend::{Backend, BackendConfig, PrefixChoice, RegulatorChoice};
use crate::engine::{EngineHandle, EngineKind};
use om_core::{Attach, GeometryExtras, Identity, ModelSource};
use om_discover::{discover, discover_weights, template, vocabulary};
use om_drive::{EngineSpec, Executor, MlxSource};
use om_engine_sys::engine::{AttnRead, MlxSettings, MoePath, TestArm};
use om_intel::kernels::{bands_within, bind_bands, needs, BoundBands, Machine, Registry};
use om_intel::{size_memory, Operator, Purpose};
use om_ir::core::{
    AdapterDigest, ElementTypes, Fact, KernelFamily, KernelTypes, MathClass, NumericProfile,
};
use om_ir::core::{BandId, KernelChoice, NotReportedReason, Phase, Reported};
use om_ir::kernel::{Band, ContextSpan, KernelVariant, Operation, RowSpan};
use om_ir::model::{Dtype, ModelFacts};
use om_ir::{HoleId, OmError};
use om_sched::determinism::Mode as DetMode;
use om_sched::types::SchedulerConfig;
use std::path::Path;

/// A checkpoint with a passing PR-MLX-3 row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Proven {
    /// `om-weights-digest-v1`, in hex.
    pub weights_digest: &'static str,
    pub name: &'static str,
    pub row: &'static str,
    /// The engine's known answer (`Engine::kernel_answer`) with the recurrent
    /// kernel the row judged, taken on [`PROVEN_MLX_VERSION`] and the M1. Any
    /// other answer is refused at start with `H-KERNEL-PIN-01`.
    pub kernel_answer: &'static str,
}

/// Every checkpoint that may be served. A line is added only with a ledger row
/// (ONE_MIND.md §9) that passed PR-MLX-3 on that digest.
pub const PROVEN: &[Proven] = &[
    Proven {
        weights_digest: "7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93",
        name: "Qwen3.5-0.8B 8-bit",
        row: "R-030",
        kernel_answer: "77223f953303d476708f7c401634dda11691987ec37439d398f298fc82bd2cb9",
    },
    Proven {
        weights_digest: "b4e3f20b0fa40db5736291506428343ad0c1ea2fb9a376472a8c6ef4d547e469",
        name: "Qwen3.5-0.8B 4-bit",
        row: "R-030",
        kernel_answer: "efc9f28742677c91d9aea111ba2a178d8580616aaf665adc0a6d76780635b68b",
    },
];

/// The MLX version R-030 was taken on.
pub const PROVEN_MLX_VERSION: &str = "0.32.5";

/// The MLX version this build links; `None` without the `mlx` feature.
pub const LINKED_MLX_VERSION: Option<&str> = option_env!("OM_MLX_VERSION");

/// Tokens in a page, and in a prefill chunk: the size R-030 was taken at
/// (`page_tokens 64` in its run files).
pub const PAGE_TOKENS: u32 = 64;

/// The towers R-030 ran without. A text request never reaches them.
const IGNORED_PREFIXES: &[&str] = &["vision_tower."];

/// The element type of the executor's K/V pages for these models.
const PAGES: Dtype = Dtype::Bf16;

/// The element type its snapshot store keeps recurrent state in. Memory is
/// sized as if the pages were this wide too, which overstates them.
const STATE: Dtype = Dtype::F32;

/// Sequences run at once unless the operator asks for another number or the
/// memory holds fewer. Chosen, not tuned.
pub const DEFAULT_MAX_RUNNING: u32 = 4;

/// The least width a server is started with (packet S-2).
pub const MIN_RUNNING: u32 = 2;

/// What the MLX backend is started with. The defaults are chosen, not tuned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlxConfig {
    /// Most positions one request may take: its prompt plus its new tokens
    /// less the last. Every running sequence has this many reserved.
    pub context_tokens: u32,
    /// Bytes kept free for activations and scratch. Nothing measures it yet
    /// (hole `H-CALIB-01`), so this is the operator's statement.
    pub working_reserve_bytes: u64,
    /// `None`: what the device budget holds, at most [`DEFAULT_MAX_RUNNING`].
    pub max_running: Option<u32>,
    pub max_waiting: u32,
    pub ingress: usize,
    pub queue: usize,
    pub regulator: RegulatorChoice,
    /// The overlapped step (packet S-7b): with one sequence running, its next
    /// step is enqueued before the token of this one is read.
    pub overlap: bool,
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
}

impl Default for MlxConfig {
    fn default() -> Self {
        Self {
            context_tokens: 8192,
            working_reserve_bytes: 1 << 30,
            max_running: None,
            max_waiting: 128,
            ingress: 64,
            queue: 128,
            regulator: RegulatorChoice::Shadow,
            overlap: true,
            prefix: PrefixChoice::Off,
            checkpoint_stride: None,
        }
    }
}

fn unproven(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!(
        "server.mlx: {}: {what} ({detail})",
        HoleId::Engine01.code()
    ))
}

fn hex(bytes: &[u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

impl Proven {
    /// The pinned known answer as bytes.
    pub fn pinned_answer(&self) -> Result<[u8; 32], OmError> {
        let text = self.kernel_answer;
        let mut out = [0u8; 32];
        let parsed = text.len() == 64
            && text.is_ascii()
            && out.iter_mut().enumerate().all(|(i, b)| {
                u8::from_str_radix(&text[2 * i..2 * i + 2], 16)
                    .map(|v| *b = v)
                    .is_ok()
            });
        if !parsed || hex(&out) != text {
            return Err(OmError::Refused(format!(
                "server.mlx: {}: the pinned known answer is not 64 hex digits (checkpoint={}, pinned={text})",
                HoleId::KernelPin01.code(),
                self.name
            )));
        }
        Ok(out)
    }
}

/// The proof of a weights digest, or the refusal that names the digest.
pub fn proven(weights_digest: &[u8; 32]) -> Result<&'static Proven, OmError> {
    let found = hex(weights_digest);
    PROVEN
        .iter()
        .find(|p| p.weights_digest == found)
        .ok_or_else(|| {
            unproven(
                "this checkpoint has no passing PR-MLX-3 row, so it is not served",
                format!("weights_digest={found}"),
            )
        })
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

/// The bands a served step can fall in (K-R3): a prefill chunk of 1 to
/// [`PAGE_TOKENS`] rows at any context, and a decode pass of any number of
/// one-token rows once a prompt is held (a context of two or more after the
/// step). The scheduler's `prefill_chunk` is [`PAGE_TOKENS`] ([`plan`]).
pub fn served_bands() -> Vec<Band> {
    let mut bands = bands_within(
        Phase::PrefillChunk,
        RowSpan {
            min: 1,
            max: PAGE_TOKENS,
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
    bands
}

/// What `rt_mlx_model_executor.cpp` runs for `operation` in `band` under
/// `read`, read from its code; `None` for an operation it does not run.
///
/// - `linear` hands one row to `mx::quantized_matmul` (MLX `qmv`); several
///   rows of a prefill chunk to it too (MLX `qmm` and kin); two or more
///   decode rows to `linear_rows` (`rt_qmv_rows`), which the executor turns
///   on only under the paged read (`rows_`).
/// - `paged_step` is the paged read with one query row and a context before
///   it: every decode row, and a one-token prefill chunk that follows
///   another (a context of two or more after it). Every other pass gathers
///   and runs MLX's attention.
///
/// [`served_kernels`] refuses a selection that is not this: the registry
/// and the executor must name the same kernel for every band served.
pub fn executor_runs(read: AttnRead, operation: Operation, band: Band) -> Option<KernelVariant> {
    use KernelVariant::*;
    let one_row = band.rows().range() == (1, 1);
    let decode = band.phase() == Phase::Decode;
    let held_before = band.context().range().0 >= 2;
    let paged = read == AttnRead::PagedDecode && one_row_per_sequence(band) && held_before;
    Some(match operation {
        Operation::Embed => MlxEmbed,
        Operation::Norm => MlxRmsNorm,
        Operation::Linear | Operation::Head if one_row => MlxQmv,
        Operation::Linear | Operation::Head if decode && read == AttnRead::PagedDecode => RtQmvRows,
        Operation::Linear | Operation::Head if decode => MlxQmv,
        Operation::Linear | Operation::Head => MlxQmm,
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

/// Whether each sequence of a pass in `band` brings one query row: every
/// decode pass, and a prefill pass of one row.
fn one_row_per_sequence(band: Band) -> bool {
    band.phase() == Phase::Decode || band.rows().range() == (1, 1)
}

/// The served kernels of one checkpoint on one machine: for every served
/// band, the variant `select` chose for each operation the model needs, and
/// the attention read that makes the executor run exactly those.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServedKernels {
    pub bands: Vec<(Band, Vec<(Operation, KernelVariant)>)>,
    pub attn_read: AttnRead,
}

impl ServedKernels {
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

/// Binds the served kernels through the registry (K-R3, K-R6): every
/// operation `facts` needs, in every [`served_bands`] band, for serving on
/// `machine`. Refuses by name, with the hole, the first band an operation
/// has no single fit in; refuses a model whose decode passes would need two
/// attention reads; and refuses a selection the executor would not run
/// ([`executor_runs`]), naming the band, the operation and both variants.
pub fn served_kernels(machine: &Machine<'_>, facts: &ModelFacts) -> Result<ServedKernels, OmError> {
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
        &served_bands(),
    )
    .map_err(|e| {
        OmError::Refused(format!(
            "server.mlx: {}: a band the server steps in has no served kernel for an operation \
             the model needs ({e})",
            e.hole().code()
        ))
    })?;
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
    agree(&bound, attn_read)
}

/// The kernels `bound` names, once each is what the executor runs under
/// `attn_read` ([`executor_runs`]); otherwise refused naming the band, the
/// operation, both variants and the read.
fn agree(bound: &BoundBands<'_>, attn_read: AttnRead) -> Result<ServedKernels, OmError> {
    let mut out = Vec::with_capacity(bound.len());
    for (band, chosen) in bound {
        let mut list = Vec::with_capacity(chosen.len());
        for (operation, entry) in chosen {
            let runs = executor_runs(attn_read, *operation, *band);
            if runs != Some(entry.variant) {
                return Err(OmError::Refused(format!(
                    "server.mlx: the registry chose a kernel the executor does not run in this \
                     band (band=[{band}], operation={operation}, chosen={}, executor={}, \
                     attn_read={attn_read:?})",
                    entry.variant,
                    runs.map_or("none", KernelVariant::name)
                )));
            }
            list.push((*operation, entry.variant));
        }
        out.push((*band, list));
    }
    Ok(ServedKernels {
        bands: out,
        attn_read,
    })
}

/// A checkpoint that may be served, read and hashed.
#[derive(Clone, Debug)]
pub struct Attached {
    pub identity: Identity,
    pub spec: EngineSpec,
    pub proof: &'static Proven,
    /// Bytes of the tensors in the weight files.
    pub weights_bytes: u64,
    /// The kernels bound for every served band ([`served_kernels`]).
    pub kernels: ServedKernels,
}

/// Reads the folder, hashes its weight files and attaches the identity.
/// Refuses an unproven checkpoint before anything else is read from it.
pub fn attach_checkpoint(dir: &Path) -> Result<Attached, OmError> {
    check_build(LINKED_MLX_VERSION)?;
    let checkpoint = discover(dir)?;
    let weights_digest = checkpoint.weights_digest()?;
    let proof = proven(&weights_digest)?;
    // The served kernels, chosen through the registry for this machine
    // (K-R3); the executor's attention read follows from the choice.
    let substrate = om_engine_sys::describe()?;
    let accelerator = om_engine_sys::describe_accelerator()?;
    let kernels = served_kernels(
        &Machine {
            substrate: &substrate,
            accelerator: accelerator.as_ref(),
        },
        &checkpoint.description.facts(),
    )?;
    let weights = discover_weights(dir)?;
    let mut elements = ElementTypes::for_model(
        &checkpoint.description.facts(),
        KernelTypes {
            store: PAGES,
            activation: PAGES,
            accumulation: Dtype::F32,
        },
    );
    // `for_model` states one type for pages and state; this executor has two.
    if elements.state != Fact::NotApplicable {
        elements.state = Fact::Known(STATE);
    }
    let identity = Identity::attach(Attach {
        weights_digest,
        vocabulary: &vocabulary(dir)?,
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
    let weights_bytes = checkpoint.tensor_bytes();
    Ok(Attached {
        identity,
        spec: EngineSpec {
            executor: Executor::Mlx(Box::new(MlxSource {
                dir: checkpoint.dir,
                weights,
                weights_digest,
                kernel_answer: Some(proof.pinned_answer()?),
                settings: MlxSettings {
                    attn_read: kernels.attn_read,
                    // Not read: a model with a sparse feed-forward has no
                    // served kernel (`served_kernels` refuses it by name).
                    moe_path: MoePath::DecodeFast,
                    profile: false,
                    test_arm: TestArm::Off,
                    ignored_prefixes: IGNORED_PREFIXES.iter().map(|p| p.to_string()).collect(),
                },
                // Serving sets this from its own flag. `verify-run` leaves it
                // off, so a record is replayed without the overlapped step.
                overlap: false,
            })),
            model: checkpoint.description,
            kv_dtype: PAGES,
        },
        proof,
        weights_bytes,
        kernels,
    })
}

/// The scheduler's configuration: the width from the device budget, and the
/// settings that make a reply independent of the load (module documentation).
pub fn plan(
    facts: &ModelFacts,
    weights_bytes: u64,
    device_budget_bytes: Option<u64>,
    cfg: &MlxConfig,
) -> Result<SchedulerConfig, OmError> {
    let has_recurrent = facts.has_recurrent();
    let context_pages = cfg.context_tokens.div_ceil(PAGE_TOKENS).max(1);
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
    // `om-intel` counts in pages of its own size, so it is given whole pages of
    // this one. A stride of the whole context asks for one checkpoint each.
    let reserved_tokens = context_pages.saturating_mul(PAGE_TOKENS);
    let intel_stride = |pages: u32| pages.saturating_mul(PAGE_TOKENS) / om_intel::PAGE_TOKENS;
    let memory = size_memory(
        facts,
        STATE,
        &Operator {
            purpose: Purpose::Serve,
            context_tokens: reserved_tokens,
            device_budget_bytes,
            working_reserve_bytes: Some(cfg.working_reserve_bytes),
            weights_bytes: Some(weights_bytes),
            max_running: cfg.max_running,
            checkpoint_stride: has_recurrent
                .then_some(intel_stride(reuse_stride.unwrap_or(context_pages))),
        },
    )?;
    let max_running = match cfg.max_running {
        Some(n) => n,
        None => memory.max_running.min(DEFAULT_MAX_RUNNING),
    };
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
    // Each sequence's in-flight pair, and under the DAG its reuse checkpoints
    // as the memory plan counted them.
    let per_sequence_snapshots = match reuse_stride {
        Some(_) => {
            u32::try_from(memory.in_flight_snapshots + memory.reuse_checkpoints).map_err(|_| {
                OmError::Refused(format!(
                    "server.mlx: snapshots per sequence are above 32 bits (reuse_checkpoints={})",
                    memory.reuse_checkpoints
                ))
            })?
        }
        None => 2,
    };
    let (prefix_cache, prefix_index) = cfg.prefix.sched();
    Ok(SchedulerConfig {
        page_tokens: PAGE_TOKENS,
        page_count: product(max_running, context_pages, "the page count")?,
        snapshot_count: if has_recurrent {
            product(max_running, per_sequence_snapshots, "the snapshot count")?
        } else {
            0
        },
        vocab_size: facts.vocab_size,
        has_recurrent,
        mode: DetMode::Deterministic,
        max_running,
        max_seqs_per_step: max_running,
        token_budget: product(max_running, PAGE_TOKENS, "the token budget")?,
        prefill_chunk: PAGE_TOKENS,
        prefix_cache,
        max_waiting: cfg.max_waiting,
        persist: false,
        prefix_index,
        checkpoint_stride: has_recurrent.then_some(reuse_stride.unwrap_or(context_pages)),
    })
}

/// Starts the MLX backend for an attached checkpoint ([`Backend::start`]).
/// `device_budget_bytes` is the accelerator record's working set.
pub fn start(
    attached: Attached,
    device_budget_bytes: Option<u64>,
    cfg: &MlxConfig,
    run_dir: &Path,
) -> Result<(Backend, EngineHandle), OmError> {
    let Attached {
        identity,
        mut spec,
        proof,
        weights_bytes,
        kernels: _,
    } = attached;
    if let Executor::Mlx(source) = &mut spec.executor {
        source.overlap = cfg.overlap;
    }
    let sched = plan(&spec.model.facts(), weights_bytes, device_budget_bytes, cfg)?;
    let backend = BackendConfig {
        sched,
        ingress: cfg.ingress,
        queue: cfg.queue,
        regulator: cfg.regulator,
        max_positions: Some(cfg.context_tokens),
    };
    let kind = EngineKind::Mlx {
        weights_digest: proof.weights_digest.to_string(),
        row: proof.row,
        mlx_version: LINKED_MLX_VERSION.unwrap_or("none"),
    };
    Backend::start(kind, identity, spec, backend, run_dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_digest_with_a_row_is_served_and_the_refusal_names_the_hole() {
        for p in PROVEN {
            let bytes = om_discover::identity_bytes(p.weights_digest).unwrap();
            assert_eq!(proven(&bytes).unwrap(), p);
            // One bit away is another checkpoint.
            let mut other = bytes;
            other[31] ^= 1;
            let e = proven(&other).unwrap_err().to_string();
            assert!(e.contains("H-ENGINE-01") && e.contains(&hex(&other)), "{e}");
        }
    }

    #[test]
    fn every_pinned_answer_reads_back_and_a_bad_one_is_refused_by_name() {
        for p in PROVEN {
            assert_eq!(hex(&p.pinned_answer().unwrap()), p.kernel_answer);
        }
        for text in ["", "77", &"g".repeat(64), &"+1".repeat(32)] {
            let bad = Proven {
                kernel_answer: Box::leak(text.to_string().into_boxed_str()),
                ..PROVEN[0]
            };
            let e = bad.pinned_answer().unwrap_err().to_string();
            assert!(e.contains("H-KERNEL-PIN-01"), "{e}");
        }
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
                let s = plan(&facts, 1 << 30, budget(1024), &cfg).unwrap();
                assert_eq!((s.max_running, s.max_seqs_per_step), (n, n));
                assert!(s.token_budget >= n * s.prefill_chunk);
                assert_eq!((s.prefill_chunk, s.page_tokens), (PAGE_TOKENS, PAGE_TOKENS));
                assert_eq!(s.page_count, n * context_tokens.div_ceil(PAGE_TOKENS));
                assert_eq!(s.snapshot_count, n * 2);
                assert!(!s.prefix_cache && !s.persist);
                assert_eq!(s.mode, DetMode::Deterministic);
            }
        }
    }

    #[test]
    fn the_width_is_what_the_device_holds_and_never_one() {
        let facts = hybrid();
        let cfg = MlxConfig::default();
        let wide = plan(&facts, 1 << 30, budget(1024), &cfg).unwrap();
        assert_eq!(wide.max_running, DEFAULT_MAX_RUNNING);
        let memory = |bytes| plan(&facts, 1 << 30, Some(bytes), &cfg);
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
        let e = plan(&facts, 1 << 30, budget(1024), &one).unwrap_err();
        assert!(e.to_string().contains("at least 2"), "{e}");
        // A width the memory does not hold, and a device that told no budget.
        let many = MlxConfig {
            max_running: Some(1000),
            ..cfg.clone()
        };
        assert!(plan(&facts, 1 << 30, budget(8), &many).is_err());
        assert!(plan(&facts, 1 << 30, None, &cfg).is_err());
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
            let s = plan(&facts, 1 << 30, budget(1024), &dag).unwrap();
            let pages = context_tokens / PAGE_TOKENS;
            assert!(s.prefix_cache && !s.persist);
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
            let roomy = |c: &MlxConfig| plan(&facts, 1 << 30, budget(6), c).map(|s| s.max_running);
            let with = MlxConfig {
                max_running: None,
                ..dag.clone()
            };
            if stride == 1 {
                assert!(roomy(&with).unwrap_or(0) <= roomy(&off).unwrap());
            }
        }
        let refused = |c: MlxConfig, needle: &str| {
            let e = plan(&facts, 1 << 30, budget(1024), &c)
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
        let s = plan(&facts, 1 << 30, budget(1024), &base).unwrap();
        assert!(!s.prefix_cache);
        assert_eq!(s.snapshot_count, 4);
    }

    // ------------------------------------------------------------ kernels

    use om_ir::core::Fact;
    use om_ir::model::{FfnKind, WeightFormat};
    use om_ir::substrate::{Accelerator, AcceleratorKind, Arch, Backend, Backends, Os, Substrate};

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
        }
        facts.numerics.weights = Fact::Known(WeightFormat::Affine {
            bits: 4,
            group_size: 64,
            scale: Dtype::Bf16,
            bias: Dtype::Bf16,
        });
        facts
    }

    fn band(phase: Phase, rows: u32, context: u32) -> Band {
        Band::of(phase, rows, context).unwrap()
    }

    fn chosen(k: &ServedKernels, b: Band, op: Operation) -> KernelVariant {
        let (_, list) = k.bands.iter().find(|(x, _)| *x == b).unwrap();
        list.iter().find(|(o, _)| *o == op).unwrap().1
    }

    #[test]
    fn every_served_band_binds_the_kernel_the_executor_runs_and_the_receipt_names_it() {
        let (substrate, metal) = (m1_mlx(), m1_metal());
        let machine = Machine {
            substrate: &substrate,
            accelerator: Some(&metal),
        };
        let k = served_kernels(&machine, &dense_4bit()).unwrap();
        assert_eq!(k.attn_read, AttnRead::PagedDecode);
        assert_eq!(k.bands.len(), served_bands().len());
        use KernelVariant::*;
        let decode4 = band(Phase::Decode, 4, 300);
        let prefill16 = band(Phase::PrefillChunk, 16, 300);
        let prefill1 = band(Phase::PrefillChunk, 1, 300);
        let first = band(Phase::PrefillChunk, 1, 1);
        assert_eq!(chosen(&k, decode4, Operation::Linear), RtQmvRows);
        assert_eq!(chosen(&k, decode4, Operation::AttentionPaged), RtPagedSdpa);
        assert_eq!(chosen(&k, prefill16, Operation::Linear), MlxQmm);
        assert_eq!(chosen(&k, prefill16, Operation::AttentionPaged), MlxSdpa);
        assert_eq!(chosen(&k, prefill1, Operation::Head), MlxQmv);
        assert_eq!(chosen(&k, prefill1, Operation::AttentionPaged), RtPagedSdpa);
        assert_eq!(chosen(&k, first, Operation::AttentionPaged), MlxSdpa);
        // The receipt binding names one variant per operation in every band,
        // each with its bytes read as the named hole (K-R8).
        let binding = k.binding().unwrap();
        assert_eq!(binding.bands().count(), k.bands.len());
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

    #[test]
    fn a_band_with_no_served_kernel_is_refused_by_name() {
        let (substrate, metal) = (m1_mlx(), m1_metal());
        let on_m1 = Machine {
            substrate: &substrate,
            accelerator: Some(&metal),
        };
        // A sparse feed-forward: the executor runs no expert kernel.
        let e = served_kernels(&on_m1, &{
            let mut f = dense_4bit();
            f.layers[0].ffn = hybrid().layers[0].ffn;
            f
        })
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
            &dense_4bit(),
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
            &dense_4bit(),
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
            &dense_4bit(),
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
            &served_bands(),
        )
        .unwrap();
        assert!(agree(&bound, AttnRead::PagedDecode).is_ok());
        let e = agree(&bound, AttnRead::GatherSdpa).unwrap_err().to_string();
        assert!(
            e.contains("executor does not run")
                && e.contains("chosen=rt-paged-sdpa")
                && e.contains("executor=mlx-sdpa")
                && e.contains("attn_read=GatherSdpa"),
            "{e}"
        );
    }
}
