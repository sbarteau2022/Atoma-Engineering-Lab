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

use crate::backend::{Backend, BackendConfig, RegulatorChoice};
use crate::engine::{EngineHandle, EngineKind};
use om_core::{Attach, GeometryExtras, Identity, ModelSource};
use om_discover::{discover, discover_weights, template, vocabulary};
use om_drive::{EngineSpec, Executor, MlxSource};
use om_engine_sys::engine::{AttnRead, MlxSettings, MoePath};
use om_intel::{size_memory, Operator, Purpose, PAGE_TOKENS};
use om_ir::core::{
    AdapterDigest, ElementTypes, KernelFamily, KernelTypes, MathClass, NumericProfile,
};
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
}

/// Every checkpoint that may be served. A line is added only with a ledger row
/// (ONE_MIND.md §9) that passed PR-MLX-3 on that digest.
pub const PROVEN: &[Proven] = &[
    Proven {
        weights_digest: "7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93",
        name: "Qwen3.5-0.8B 8-bit",
        row: "R-030",
    },
    Proven {
        weights_digest: "b4e3f20b0fa40db5736291506428343ad0c1ea2fb9a376472a8c6ef4d547e469",
        name: "Qwen3.5-0.8B 4-bit",
        row: "R-030",
    },
];

/// The MLX version R-030 was taken on.
pub const PROVEN_MLX_VERSION: &str = "0.32.5";

/// The MLX version this build links; `None` without the `mlx` feature.
pub const LINKED_MLX_VERSION: Option<&str> = option_env!("OM_MLX_VERSION");

/// The towers R-030 ran without. A text request never reaches them.
const IGNORED_PREFIXES: &[&str] = &["vision_tower."];

/// The element type the executor stores K/V and state in for these models.
const STORE: Dtype = Dtype::Bf16;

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

/// A checkpoint that may be served, read and hashed.
#[derive(Clone, Debug)]
pub struct Attached {
    pub identity: Identity,
    pub spec: EngineSpec,
    pub proof: &'static Proven,
    /// Bytes of the tensors in the weight files.
    pub weights_bytes: u64,
}

/// Reads the folder, hashes its weight files and attaches the identity.
/// Refuses an unproven checkpoint before anything else is read from it.
pub fn attach_checkpoint(dir: &Path) -> Result<Attached, OmError> {
    check_build(LINKED_MLX_VERSION)?;
    let checkpoint = discover(dir)?;
    let weights_digest = checkpoint.weights_digest()?;
    let proof = proven(&weights_digest)?;
    let weights = discover_weights(dir)?;
    let elements = ElementTypes::for_model(
        &checkpoint.description.facts(),
        KernelTypes {
            store: STORE,
            activation: STORE,
            accumulation: Dtype::F32,
        },
    );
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
                settings: MlxSettings {
                    attn_read: AttnRead::PagedDecode,
                    moe_path: MoePath::DecodeFast,
                    profile: false,
                    ignored_prefixes: IGNORED_PREFIXES.iter().map(|p| p.to_string()).collect(),
                },
            })),
            model: checkpoint.description,
            kv_dtype: STORE,
        },
        proof,
        weights_bytes,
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
    let memory = size_memory(
        facts,
        STORE,
        &Operator {
            purpose: Purpose::Serve,
            context_tokens: cfg.context_tokens,
            device_budget_bytes,
            working_reserve_bytes: Some(cfg.working_reserve_bytes),
            weights_bytes: Some(weights_bytes),
            max_running: cfg.max_running,
            checkpoint_stride: has_recurrent.then_some(context_pages),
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
    Ok(SchedulerConfig {
        page_tokens: PAGE_TOKENS,
        page_count: product(max_running, context_pages, "the page count")?,
        snapshot_count: if has_recurrent {
            product(max_running, 2, "the snapshot count")?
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
        prefix_cache: false,
        max_waiting: cfg.max_waiting,
        persist: false,
        checkpoint_stride: has_recurrent.then_some(context_pages),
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
        spec,
        proof,
        weights_bytes,
    } = attached;
    let sched = plan(
        &spec.model.facts(),
        weights_bytes,
        device_budget_bytes,
        cfg,
    )?;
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
    fn a_build_without_the_proven_mlx_is_refused_with_the_hole() {
        assert!(check_build(Some(PROVEN_MLX_VERSION)).is_ok());
        for linked in [None, Some("0.32.4")] {
            let e = check_build(linked).unwrap_err().to_string();
            assert!(e.contains("H-ENGINE-01"), "{e}");
        }
    }
}
