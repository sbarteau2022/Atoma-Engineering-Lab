//! Reading the gate's records field by field.
//!
//! Provenance: written in this repository (2026-12-23, packet SEC-1). No
//! source file is carried.

use om_ir::digest::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::fmt;

const TAG: &str = "edge.auth: ";

pub(crate) fn refused(what: impl fmt::Display) -> OmError {
    OmError::Refused(format!("{TAG}{what}"))
}

/// The refusal `e`, saying also in what part of a record it was met.
pub(crate) fn refused_in(part: impl fmt::Display, e: OmError) -> OmError {
    match e {
        OmError::Refused(why) => refused(format_args!(
            "{part}: {}",
            why.strip_prefix(TAG).unwrap_or(&why)
        )),
        other => other,
    }
}

pub(crate) fn sha256(bytes: &[u8]) -> Digest32 {
    Digest32(Sha256::digest(bytes).into())
}

/// Reads fields in order. `base` is where `bytes` starts in its file, so a
/// refusal names the byte the reader of the file will find.
pub(crate) struct Reader<'a> {
    bytes: &'a [u8],
    pub(crate) at: usize,
    base: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(bytes: &'a [u8], base: usize) -> Reader<'a> {
        Reader { bytes, at: 0, base }
    }

    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8], OmError> {
        let rest = &self.bytes[self.at..];
        let Some(field) = rest.get(..n) else {
            return Err(self.bad("the input ends inside a field", self.at));
        };
        self.at += n;
        Ok(field)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], OmError> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }

    pub(crate) fn u8(&mut self) -> Result<u8, OmError> {
        self.array::<1>().map(|[b]| b)
    }

    pub(crate) fn u16(&mut self) -> Result<u16, OmError> {
        self.array().map(u16::from_le_bytes)
    }

    pub(crate) fn u32(&mut self) -> Result<u32, OmError> {
        self.array().map(u32::from_le_bytes)
    }

    pub(crate) fn u64(&mut self) -> Result<u64, OmError> {
        self.array().map(u64::from_le_bytes)
    }

    pub(crate) fn digest(&mut self) -> Result<Digest32, OmError> {
        self.array().map(Digest32)
    }

    pub(crate) fn magic(&mut self, want: &[u8], what: &str) -> Result<(), OmError> {
        let at = self.at;
        if self.take(want.len())? != want {
            return Err(self.bad(&format!("not a {what}"), at));
        }
        Ok(())
    }

    /// The version, which must be `known`. The refusal says both: a file of an
    /// earlier version is read by the build that wrote it.
    pub(crate) fn version(&mut self, known: u16, what: &str) -> Result<(), OmError> {
        let at = self.at;
        let found = self.u16()?;
        if found != known {
            let words = format!("unknown {what} version {found}, this build reads {known}");
            return Err(self.bad(&words, at));
        }
        Ok(())
    }

    pub(crate) fn done(&self) -> bool {
        self.at >= self.bytes.len()
    }

    pub(crate) fn end(&self, what: &str) -> Result<(), OmError> {
        if !self.done() {
            return Err(self.bad(&format!("bytes after the {what}"), self.at));
        }
        Ok(())
    }

    /// The byte just read is no value of `what`.
    pub(crate) fn unknown_tag(&self, what: &str) -> OmError {
        self.bad(&format!("unknown {what}"), self.at - 1)
    }

    pub(crate) fn bad(&self, what: &str, at: usize) -> OmError {
        refused(format_args!("{what} (offset={})", self.base + at))
    }
}
