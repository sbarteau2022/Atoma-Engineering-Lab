//! Provenance: written in this repository (packet MIND-1, 2026-12-22). Not a
//! substitute store: with the `surreal` feature off there is no store, so this
//! file holds the one error `Mind::open` returns and types that have no value
//! (the pattern of `om-memory`'s `absent.rs`).

use om_ir::OmError;
use std::path::PathBuf;

/// Where a mind lives and where its home is. See the `surreal` build.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MindConfig {
    pub dir: PathBuf,
    pub home: Option<String>,
}

/// See the `surreal` build. No value exists without the feature.
#[derive(Debug)]
pub enum OpenReport {}

/// The persistent embedded mind. Without the `surreal` feature it cannot be
/// built: [`Mind::open`] is the only way to ask for one and it refuses.
#[derive(Debug)]
pub enum Mind {}

impl Mind {
    /// Without the `surreal` feature this always returns an error that names
    /// the feature; nothing is created on disk.
    pub fn open(cfg: &MindConfig) -> Result<(Mind, OpenReport), OmError> {
        Err(OmError::Refused(format!(
            "om-mind open: the Cargo feature `surreal` is off, so this build holds no store; \
             rebuild with `--features surreal`, or `--features mind` on om-harness-model \
             for om-loop (feature=surreal, dir={})",
            cfg.dir.display()
        )))
    }
}
