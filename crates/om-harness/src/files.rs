//! The harness's bound on a file it reads whole. The rule (a regular file,
//! no link, no waiting) is `om_private`'s.
//!
//! Provenance: written in this repository (audit of om-harness, 2026-12,
//! finding A5 and fix HAR-3 of
//! `evidence/crate-audit/om-harness/PREREG-FIX.txt`).
//!
//! The store, the loop log and the trace are read from folders other
//! programs can write to.

use crate::executor::MAX_OUTPUT_LIMIT;
use std::fs::{File, OpenOptions};
use std::io::Result;
use std::path::Path;

/// The longest file read, and the longest the store writes: the largest
/// output an executor may be set to keep.
pub(crate) const MAX_FILE_BYTES: u64 = MAX_OUTPUT_LIMIT;

/// Opens `path` as `options` say if it is a regular file, not longer than
/// [`MAX_FILE_BYTES`]. A link is not followed. `options` must not create.
pub(crate) fn open_regular(path: &Path, options: &mut OpenOptions) -> Result<File> {
    om_private::open_regular(path, options, MAX_FILE_BYTES)
}

/// The bytes of the regular file at `path`.
pub(crate) fn read(path: &Path) -> Result<Vec<u8>> {
    om_private::read_regular(path, MAX_FILE_BYTES)
}
