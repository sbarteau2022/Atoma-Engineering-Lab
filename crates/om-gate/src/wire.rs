//! The words of the gate's refusals, and what its records are read with.
//!
//! Provenance: written in this repository (2026-12-23, packet SEC-1). No
//! source file is carried.

use om_ir::digest::Digest32;
use om_ir::reader::Reader;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::fmt;

const SITE: &str = "edge.auth";

pub(crate) fn refused(what: impl fmt::Display) -> OmError {
    OmError::Refused(format!("{SITE}: {what}"))
}

/// The refusal `e`, saying also in what part of a record it was met.
pub(crate) fn refused_in(part: impl fmt::Display, e: OmError) -> OmError {
    match e {
        OmError::Refused(why) => {
            let bare = why.strip_prefix(SITE).and_then(|w| w.strip_prefix(": "));
            refused(format_args!("{part}: {}", bare.unwrap_or(&why)))
        }
        other => other,
    }
}

pub(crate) fn sha256(bytes: &[u8]) -> Digest32 {
    Digest32(Sha256::digest(bytes).into())
}

/// A reader of `bytes`, which start at `base` in their file, so that a
/// refusal names the byte the reader of the file will find.
pub(crate) fn reader(bytes: &[u8], base: usize) -> Reader<'_> {
    Reader::new(bytes, base, SITE)
}

/// The refusal of what stands at the offset `at`.
pub(crate) fn bad(what: impl fmt::Display, at: usize) -> OmError {
    refused(format_args!("{what} (offset={at})"))
}

/// The byte just read is no value of `what`.
pub(crate) fn unknown(r: &Reader<'_>, what: &str) -> OmError {
    bad(format_args!("unknown {what}"), r.at() - 1)
}

/// The kind a record begins with, and its version, which must be `known`.
/// The refusal of a version says both: a file of an earlier version is read
/// by the build that wrote it.
pub(crate) fn head(
    r: &mut Reader<'_>,
    magic: &[u8],
    known: u16,
    what: &str,
) -> Result<(), OmError> {
    let at = r.at();
    if r.take(magic.len(), "magic")? != magic {
        return Err(bad(format_args!("not a {what}"), at));
    }
    let at = r.at();
    let found = r.u16("version")?;
    if found != known {
        let words = format_args!("unknown {what} version {found}, this build reads {known}");
        return Err(bad(words, at));
    }
    Ok(())
}
