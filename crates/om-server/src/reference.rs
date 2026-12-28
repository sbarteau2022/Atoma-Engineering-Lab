//! The reference-executor backend: generation requests run through the
//! scheduler driver `om-drive` (ONE_MIND.md sections 3.2, 3.3, 3.4.1, 3.4.5,
//! 3.6; hole `H-ENGINE-01`).
//!
//! Provenance: written in this repository (2026-12-13, ONE_MIND.md §3.4.1 and
//! §3.4.5, hole H-ENGINE-01). It drives `om-drive`; the source's driver
//! (record IR-A-SCHED-01) is not carried. No source file is carried.
//!
//! # What this is, and what it is not
//!
//! The CPU **reference executor** bound in `om-engine-sys`; the engine that
//! runs a model is [`crate::mlx`]. It loads no weights: its tokens are a deterministic
//! function of the step plan, so they prove the machinery (admission,
//! scheduling, stepping, streaming, cancellation, the logs and their replay),
//! not a model's numbers. This backend is therefore opt-in
//! (`om-server --engine reference`) and says so everywhere: the startup line,
//! `x-om-engine` on every response the edge makes, an `engine` object in
//! every JSON body and event stream a generation route makes of a request it
//! has read ([`crate::http`] says which refusals come before that), and
//! `GET /v1/engine` ([`crate::engine::REFERENCE_LABEL`]). Without the flag nothing here runs
//! and every generation request still answers `H-ENGINE-01`.
//!
//! The reference executor refuses a model whose vocabulary is above 4,096
//! ids (`vocab_size above the CPU oracle limit`), so a real checkpoint such
//! as Qwen3.5-0.8B (248,320 ids) cannot be served by it. The start then fails
//! with that refusal; no vocabulary is shrunk or invented.
//!
//! The wire from the edge to the driver is [`crate::backend`].
//!
//! # Kernels: none bound, by design
//!
//! This path binds no kernels ([`REFERENCE_KERNELS`]), so every step receipt
//! it writes is version 1 (its kernels `NotReported(NoKernelRegistry)`), and
//! a replay of it binds none either. That is a choice, not a gap to fill in
//! place: the reference executor computes no whole model (its tokens are a
//! function of the plan, and only the position and paged-attention reference
//! operations are registered variants), so a receipt naming kernels for every
//! operation of a band would name arithmetic that did not run. It stays so
//! until the reference executor computes a whole model; then each of its
//! operations enters the registry with its oracle variant and this constant
//! changes with them.

use crate::backend::{engine_entries, Backend, BackendConfig, PrefixChoice, RegulatorChoice};
use crate::engine::{EngineHandle, EngineKind};
use om_core::ir::{
    AdapterDigest, ElementTypes, KernelFamily, KernelTypes, MathClass, NumericProfile,
};
use om_core::{Attach, GeometryExtras, Identity, ModelSource};
use om_discover::{discover, template, vocabulary, Checkpoint};
use om_drive::{ActivationEntry, DraftLane, EngineSpec, Executor};
use om_engine_ir::model::Dtype;
use om_ir::text::{Template, Vocabulary};
use om_ir::OmError;
use om_sched::determinism::Mode as DetMode;
use om_sched::types::SchedulerConfig;
use std::path::{Path, PathBuf};

/// Tokens per page of the reference pool.
pub const PAGE_TOKENS: u32 = 16;
/// Query tokens per step plan.
const TOKEN_BUDGET: u32 = 256;
/// Prefill tokens per sequence per step.
const PREFILL_CHUNK: u32 = 64;
/// The element type the reference executor computes and stores in.
const REFERENCE_DTYPE: Dtype = Dtype::F32;

/// What the reference backend is started with. Every field has a default; none
/// is a tuned value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceConfig {
    /// Pages in the reference pool, [`PAGE_TOKENS`] tokens each.
    pub pages: u32,
    /// Sequences the scheduler runs at once.
    pub max_running: u32,
    /// Requests that may wait before a submit is refused (`QueueFull`).
    pub max_waiting: u32,
    /// Messages the driver's ingress holds before a submit is refused
    /// (`IngressFull`).
    pub ingress: usize,
    /// Submissions the edge may queue before it answers 429 itself.
    pub queue: usize,
    pub regulator: RegulatorChoice,
    /// Checkpoint stride in pages for a recurrent model. Packet SV-2,
    /// ONE_MIND.md §8.4.9. `None` is not a number: a recurrent model is
    /// refused until the caller states one. A model with no recurrent layer
    /// leaves this `None`.
    pub checkpoint_stride: Option<u32>,
    /// Prefix reuse (`--prefix`). The page index by default, as before DAG-2b.
    pub prefix: PrefixChoice,
    /// Packet PIECE-SERVE (`--prefill-piece`, ONE_MIND.md §8.4.76): a
    /// recurrent model's prompt is read in pieces of up to this many tokens,
    /// whole pages, cut also at the last page edge inside every span. Under
    /// the typed DAG a state is made where every piece ends and given up by
    /// what resumes from it (packet MEM-8), whatever stride is stated. `None`
    /// (the default) is a page a piece.
    pub prefill_piece: Option<u32>,
    /// The draft lane (`--draft lookup`, packet B1-LANE, ONE_MIND.md
    /// §8.4.15). Off (`None`) by default.
    pub draft: Option<DraftLane>,
    /// Steps in flight (`--pipeline-depth`, packet ASYNC-1, ONE_MIND.md
    /// §3.4.1.1). 2 by default: the scheduler plans step N+1 while the engine
    /// runs step N, wherever the result of N cannot change that plan.
    pub pipeline_depth: u32,
    /// The scheduler policy (packet SC-7, `--sched-policy`). `fcfs-lazy-lru`
    /// by default, the path every run before the packet took.
    pub sched_policy: om_drive::SchedPolicy,
    /// The file of measured width costs (`--width-costs`, packet INT-4).
    pub width_costs: Option<std::path::PathBuf>,
    /// The directory to spill evicted recurrent checkpoints to and restore
    /// them from (`--restore-points`, stage OFF, ONE_MIND.md §3.4.5.6). It
    /// may hold the restore points of an earlier run. The start makes it
    /// this account's own closed folder (mode 0700) and refuses it unless
    /// every entry in it is this account's own file or directory (packet
    /// HARDEN-1). Off (`None`) by default: evicted checkpoints are dropped.
    pub restore_points: Option<PathBuf>,
    /// Steps between run-journal checkpoints (packet WAL-1,
    /// `--checkpoint-every`, default 1). The run record is written into the
    /// run directory as the run goes; a run that dies keeps its record up to
    /// the last checkpoint, which `verify-run --unclosed` checks.
    pub checkpoint_every: u32,
}

impl Default for ReferenceConfig {
    fn default() -> Self {
        Self {
            pages: 256,
            max_running: 4,
            max_waiting: 64,
            ingress: 64,
            queue: 64,
            regulator: RegulatorChoice::Shadow,
            checkpoint_stride: None,
            prefix: PrefixChoice::Pages,
            prefill_piece: None,
            draft: None,
            pipeline_depth: 2,
            sched_policy: om_drive::SchedPolicy::FcfsLazyLru,
            width_costs: None,
            restore_points: None,
            checkpoint_every: 1,
        }
    }
}

/// The identity and the engine spec of a checkpoint folder, for the reference
/// executor: the model's shape and facts from `config.json` and the weight
/// files' headers, the weights digest over every tensor (`om-weights-digest-v1`:
/// the folder's weight files are read once, here), the vocabulary and the
/// chat template from the same folder. The reference executor loads none of
/// the weights; the digest is the statement of which weights the run stands
/// for, and the profile (`CpuReference`) says no kernel set computed with
/// them.
///
/// Every refusal of discovery and of the attach passes through unchanged.
pub fn attach_checkpoint(dir: &Path) -> Result<(Identity, EngineSpec), OmError> {
    let checkpoint = discover(dir)?;
    attach(checkpoint, &vocabulary(dir)?, &template(dir)?)
}

/// As [`attach_checkpoint`], with the vocabulary and the template given by the
/// caller instead of read from the folder.
pub fn attach(
    checkpoint: Checkpoint,
    vocabulary: &Vocabulary,
    template: &Template,
) -> Result<(Identity, EngineSpec), OmError> {
    let weights_digest = checkpoint.weights_digest()?;
    let facts = checkpoint.description.facts();
    let elements = ElementTypes::for_model(
        &facts,
        KernelTypes {
            store: REFERENCE_DTYPE,
            activation: REFERENCE_DTYPE,
            accumulation: REFERENCE_DTYPE,
        },
    );
    let identity = Identity::attach(Attach {
        weights_digest,
        vocabulary,
        template,
        model: ModelSource::Description(&checkpoint.description),
        extras: GeometryExtras::REFERENCE_EXECUTOR,
        elements,
        profile: NumericProfile {
            kernel_family: KernelFamily::CpuReference,
            math_class: MathClass::PlainLoopPlatformLibm,
        },
        adapter: AdapterDigest::NONE,
    })?;
    Ok((
        identity,
        EngineSpec {
            model: checkpoint.description,
            kv_dtype: REFERENCE_DTYPE,
            executor: Executor::Reference,
            kernels: REFERENCE_KERNELS,
            draft: None,
        },
    ))
}

/// The kernels the reference serving path binds: none, by design (see the
/// module's "Kernels" section). Every reference run and every replay of one
/// is built with this value.
pub const REFERENCE_KERNELS: Option<om_core::KernelBinding> = None;

/// The attached part of a reference run's activation, what `verify-run`
/// computes again. It binds no kernels ([`REFERENCE_KERNELS`]) and runs on no
/// device, so it states neither.
pub fn attached_entries() -> Result<Vec<ActivationEntry>, OmError> {
    engine_entries("reference-executor")
}

/// The engine spec of a checkpoint folder, as a run of it was made: what
/// `om_drive::verify_run` is handed to replay on a fresh reference engine.
/// Reads `config.json` and the weight headers only; no weight is hashed.
pub fn engine_spec(dir: &Path) -> Result<EngineSpec, OmError> {
    Ok(EngineSpec {
        model: discover(dir)?.description,
        kv_dtype: REFERENCE_DTYPE,
        executor: Executor::Reference,
        kernels: REFERENCE_KERNELS,
        draft: None,
    })
}

/// The scheduler's configuration for a model on the reference pool.
pub fn scheduler_config(spec: &EngineSpec, cfg: &ReferenceConfig) -> SchedulerConfig {
    let (prefix_cache, prefix_index) = cfg.prefix.sched();
    let has_recurrent = spec
        .model
        .facts()
        .layers
        .iter()
        .any(|l| l.kind.is_recurrent());
    // With pieces under the typed index a state is made where every piece
    // ends and given up by what resumes from it (packet MEM-8). Anything the
    // scheduler cannot cut so (no recurrent layer, a piece of part pages, the
    // page index) it refuses by name when the driver opens.
    let by_value = cfg.prefill_piece.is_some() && has_recurrent && cfg.prefix == PrefixChoice::Dag;
    SchedulerConfig {
        prompt_end_states: false,
        piece_tokens: cfg.prefill_piece,
        resume_value: by_value,
        byte_budget: None,
        page_tokens: PAGE_TOKENS,
        page_count: cfg.pages,
        snapshot_count: if has_recurrent {
            (4 * cfg.max_running).max(8)
        } else {
            0
        },
        vocab_size: spec.model.vocab_size,
        has_recurrent,
        mode: DetMode::Deterministic,
        max_running: cfg.max_running,
        max_seqs_per_step: cfg.max_running,
        // A planned piece is never trimmed and decodes are planned first, so
        // the budget holds a piece beside a decode row of every other sequence.
        token_budget: match cfg.prefill_piece {
            Some(piece) => TOKEN_BUDGET.max(piece.saturating_add(cfg.max_running)),
            None => TOKEN_BUDGET,
        },
        prefill_chunk: PREFILL_CHUNK,
        prefix_cache,
        max_waiting: cfg.max_waiting,
        spill_snapshots: cfg.restore_points.is_some(),
        prefix_index,
        checkpoint_stride: match (has_recurrent, by_value) {
            (true, true) => Some(1),
            (true, false) => cfg.checkpoint_stride,
            (false, _) => None,
        },
    }
}

/// Starts the reference backend ([`Backend::start`]). Among the refusals is
/// the executor's own on open, for example a vocabulary above its limit. The
/// draft lane of `cfg` goes into the engine spec, where the driver checks it.
pub fn start(
    identity: Identity,
    spec: EngineSpec,
    cfg: ReferenceConfig,
    run_dir: &Path,
) -> Result<(Backend, EngineHandle), OmError> {
    let spec = EngineSpec {
        draft: cfg.draft.clone(),
        ..spec
    };
    let backend = BackendConfig {
        sched: scheduler_config(&spec, &cfg),
        ingress: cfg.ingress,
        queue: cfg.queue,
        regulator: cfg.regulator,
        max_positions: None,
        pipeline_depth: cfg.pipeline_depth,
        sched_policy: cfg.sched_policy,
        width_costs: cfg.width_costs.clone(),
        attached: attached_entries()?,
        planned: Vec::new(),
        restore_points: cfg.restore_points.clone(),
        checkpoint_every: cfg.checkpoint_every,
        memory: None,
    };
    Backend::start(EngineKind::Reference, identity, spec, backend, run_dir)
}
