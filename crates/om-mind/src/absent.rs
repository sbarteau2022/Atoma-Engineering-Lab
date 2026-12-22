//! Provenance: written in this repository (packet MIND-1, 2026-12-22). Not a
//! substitute store: with the `surreal` feature off there is no store, so this
//! file holds the one error `Mind::open` returns and a type that cannot be
//! built (the pattern of `om-memory`'s `absent.rs`).

use crate::record::{Atom, Link, Withdrawal};
use crate::view::MindView;
use om_ir::harness::Digest32;
use om_ir::OmError;
use std::convert::Infallible;
use std::path::PathBuf;

/// Where a mind lives and where its home is. See the `surreal` build.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MindConfig {
    pub dir: PathBuf,
    pub home: Option<String>,
}

/// See the `surreal` build. No value exists without the feature.
#[derive(Debug)]
pub struct OpenReport(Infallible);

/// See the `surreal` build.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MintAtom {
    pub class: crate::record::AtomClass,
    pub payload: Vec<u8>,
    pub address: crate::record::Address,
}

/// The persistent embedded mind. Without the `surreal` feature it cannot be
/// built: [`Mind::open`] is the only way to ask for one and it refuses.
#[derive(Debug)]
pub struct Mind(Infallible);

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

    /// See the `surreal` build.
    pub fn view(&self) -> &MindView {
        match self.0 {}
    }

    /// See the `surreal` build.
    pub fn mint(
        &mut self,
        _run: Digest32,
        _receipt: Digest32,
        _atoms: &[MintAtom],
        _trajectory: bool,
    ) -> Result<Vec<Digest32>, OmError> {
        match self.0 {}
    }

    /// See the `surreal` build.
    pub fn link(&mut self, _link: Link) -> Result<Digest32, OmError> {
        match self.0 {}
    }

    /// See the `surreal` build.
    pub fn withdraw(&mut self, _w: Withdrawal) -> Result<usize, OmError> {
        match self.0 {}
    }

    /// See the `surreal` build.
    pub fn payload(&self, _atom: &Atom) -> Result<Vec<u8>, OmError> {
        match self.0 {}
    }
}
