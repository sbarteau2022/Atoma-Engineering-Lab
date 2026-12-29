//! Provenance: written in this repository (packet MEM-1, 2026-12-18). Not a
//! substitute store: with the `edge` feature off there is no store, so this
//! file holds the one error `open` returns and a type that cannot be built.
//!
//! [`Memory`] here wraps an uninhabited type. No value of it exists, so none
//! of its methods can run; each is the empty `match` that proves it. The
//! public API stays the same in both builds, which lets a caller compile
//! either way and meet the named error at `open`.

use crate::entry::{Answer, Committed, Entry};
use crate::identity::Identity;
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::convert::Infallible;
use std::path::Path;

/// The embedded short-term memory. Without the `edge` feature it cannot be
/// built: [`open`] is the only way to ask for one and it refuses.
#[derive(Debug)]
pub struct Memory(Infallible);

/// Opens the memory at `dir`. Without the `edge` feature this always returns
/// an error that names the feature; nothing is created on disk.
pub fn open(dir: &Path) -> Result<Memory, OmError> {
    Err(OmError::Refused(format!(
        "om-memory open: the Cargo feature `edge` is off, so this build holds no store; \
         rebuild with `--features edge` (feature=edge, dir={})",
        dir.display()
    )))
}

impl Memory {
    /// See the `edge` build.
    pub fn migrated(&self) -> Option<usize> {
        match self.0 {}
    }

    /// See the `edge` build.
    pub fn identity(&self) -> Identity {
        match self.0 {}
    }

    /// See the `edge` build.
    pub fn commit(&mut self, _entry: &Entry) -> Result<Committed, OmError> {
        match self.0 {}
    }

    /// See the `edge` build.
    pub fn recall(&self, _query: &str, _k: usize) -> Result<Answer, OmError> {
        match self.0 {}
    }

    /// See the `edge` build.
    pub fn withdraw(&mut self, _receipt: Digest32) -> Result<usize, OmError> {
        match self.0 {}
    }

    /// See the `edge` build.
    pub fn verify(&self) -> Result<usize, OmError> {
        match self.0 {}
    }

    /// See the `edge` build.
    pub fn len(&self) -> Result<usize, OmError> {
        match self.0 {}
    }

    /// See the `edge` build.
    pub fn is_empty(&self) -> Result<bool, OmError> {
        match self.0 {}
    }

    /// See the `edge` build.
    pub fn optimize(&mut self) -> Result<bool, OmError> {
        match self.0 {}
    }

    /// See the `edge` build.
    pub fn flush(&self) -> Result<(), OmError> {
        match self.0 {}
    }
}
