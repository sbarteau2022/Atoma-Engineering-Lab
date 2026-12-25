//! The checked way to an engine that runs real weights on the MLX executor
//! (`mlx` feature).
//!
//! Provenance: written in this repository (2026-12-13, the checked entry to
//! the MLX executor of record IR-A-MLX-01, ONE_MIND.md §3.4.5 and §4.6). The
//! C++ executor it reaches is carried under that record and has its own
//! provenance there; this Rust file is new. No source file is carried.
//!
//! [`om_engine_sys::engine::Engine::mlx`] takes whatever descriptors it is
//! handed. This entry is the one a caller with an attached [`Identity`] uses:
//! it refuses unless the checkpoint about to be loaded is the one the
//! identity was attached from, by the weights digest computed from the files
//! now and by the geometry the description gives, and then passes the
//! identity's weights digest to the engine as the fingerprint every receipt
//! carries.
//!
//! Nothing here reads a file: `om-discover` reads the folder and the caller
//! hands over what it read (`Checkpoint::description`,
//! `Checkpoint::weights_digest`, `Checkpoint::weights`). What it can check is
//! that the files are still the ones that were read: their size, times and
//! place on the disk, once the engine has read them itself.
//!
//! Proven by a ledger row or not at all: `om-server` serves an engine built
//! here only for a checkpoint with a passing PR-MLX-3 row (R-030; the list is
//! `om_server::mlx::PROVEN`).

use crate::ir::Geometry;
use crate::Identity;
use om_engine_ir::model::ModelDescription;
use om_engine_sys::engine::{Engine, MlxSettings, PoolConfig};
use om_engine_sys::weights::{FileSeen, WeightConventions, WeightsDesc};
use om_ir::digest::hex;
use om_ir::{HoleId, OmError};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("core.mlx: {what} ({detail})"))
}

/// What `om-discover` read from the checkpoint folder, as it is now.
#[derive(Clone, Copy, Debug)]
pub struct MlxCheckpoint<'a> {
    /// The folder the shards of `weights` are in.
    pub dir: &'a Path,
    /// The files as they were when `description` and `weights` were read
    /// (`Checkpoint::files`).
    pub files: &'a [FileSeen],
    pub description: &'a ModelDescription,
    pub weights: &'a WeightsDesc,
    /// The weight conventions discovery stated (packet MC-1), kept apart
    /// from `weights.conventions`, which the engine is handed. They must be
    /// equal; the first that differs is refused by name.
    pub stated_conventions: &'a WeightConventions,
    /// `om-weights-digest-v1` of the files (`Checkpoint::weights_digest`).
    pub weights_digest: [u8; 32],
    /// The [`Engine::kernel_answer`] the checkpoint's parity row stands on.
    /// `None` runs whatever kernel MLX chose: for measuring, not for serving.
    pub kernel_answer: Option<[u8; 32]>,
}

/// Creates the engine for `identity` over `checkpoint`.
///
/// Refuses, naming the cause and both values: a weights digest that is not
/// the identity's; a layer list, vocabulary size or hidden size that is not
/// the identity's; weight conventions that are not the ones discovery stated,
/// naming the convention; whatever [`Engine::mlx`] refuses; and, as `H-KERNEL-PIN-01`,
/// an engine whose known answer is not the pinned one.
pub fn mlx_engine(
    identity: &Identity,
    checkpoint: MlxCheckpoint<'_>,
    settings: &MlxSettings,
    pool: PoolConfig,
) -> Result<Engine, OmError> {
    let parts = identity.record().parts();
    if parts.weights.0 != checkpoint.weights_digest {
        return Err(refuse(
            "the checkpoint's weights are not the ones the identity was attached from",
            format!(
                "attached={}, found={}",
                hex(&parts.weights.0),
                hex(&checkpoint.weights_digest)
            ),
        ));
    }
    let found = Geometry::from_description(checkpoint.description)?;
    let attached = &parts.geometry;
    if found.layers.len() != attached.layers.len() {
        return Err(refuse(
            "the checkpoint's layer count is not the identity's",
            format!(
                "attached={}, found={}",
                attached.layers.len(),
                found.layers.len()
            ),
        ));
    }
    if let Some(layer) = (0..found.layers.len()).find(|&i| found.layers[i] != attached.layers[i]) {
        return Err(refuse(
            "a layer of the checkpoint is not the identity's",
            format!(
                "layer={layer}, attached={:?}, found={:?}",
                attached.layers[layer], found.layers[layer]
            ),
        ));
    }
    if found.vocab_size != attached.vocab_size {
        return Err(refuse(
            "the checkpoint's vocabulary size is not the identity's",
            format!(
                "attached={}, found={}",
                attached.vocab_size, found.vocab_size
            ),
        ));
    }
    if found.hidden_size != attached.hidden_size {
        return Err(refuse(
            "the checkpoint's hidden size is not the identity's",
            format!(
                "attached={:?}, found={:?}",
                attached.hidden_size, found.hidden_size
            ),
        ));
    }
    // Packet MC-1 (MC-1-M1 step 3): a descriptor changed after discovery is
    // refused naming the convention and both values, before any weight is
    // loaded, not left for the kernel pin to catch without a name.
    if let Some((field, handed, stated)) = checkpoint
        .weights
        .conventions
        .first_difference(checkpoint.stated_conventions)
    {
        return Err(refuse(
            "the weight conventions handed to the engine are not the ones discovery stated",
            format!("convention={field}, handed={handed}, stated={stated}"),
        ));
    }
    let seen: HashSet<&PathBuf> = checkpoint.files.iter().map(|f| &f.path).collect();
    if let Some(path) = checkpoint.weights.shards.iter().find(|p| !seen.contains(p)) {
        return Err(refuse(
            "a weight file is to be loaded and `files` does not say how it was when it was read",
            format!("path={}", path.display()),
        ));
    }
    let engine = Engine::mlx(
        checkpoint.description,
        checkpoint.weights,
        settings,
        checkpoint.dir,
        parts.weights.0,
        pool,
    )?;
    // The engine has opened and loaded the weight files by now, so a file that
    // is still the one discovery read is the one the engine read, but for the
    // writes `FileSeen` cannot see.
    for file in checkpoint.files {
        file.check_unchanged()?;
    }
    if let Some(pinned) = checkpoint.kernel_answer {
        let found = engine.kernel_answer()?;
        if found != pinned {
            return Err(refuse(
                &format!(
                    "{}: MLX runs another recurrent kernel than the one this checkpoint was judged on",
                    HoleId::KernelPin01.code()
                ),
                format!("pinned={}, found={}", hex(&pinned), hex(&found)),
            ));
        }
    }
    Ok(engine)
}
