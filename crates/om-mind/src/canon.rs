//! The canonical byte encoding every record of the mind is stored as.
//!
//! Provenance: written in this repository (packet MIND-1, 2026-12-22). No
//! source file is carried.
//!
//! A record is: a 4-byte magic, a 1-byte version, then fixed-width fields,
//! little-endian, and nothing after the last field. [`Reader`] refuses a wrong
//! magic, a version the record is not read in, a short read and any trailing
//! byte, each by name, so a record that decodes has exactly one encoding and
//! its SHA-256 names it.

use om_ir::digest::Digest32;
use om_ir::q32::Q32_31;
use om_ir::OmError;
use sha2::{Digest, Sha256};

/// SHA-256 of `bytes`.
pub fn sha256(bytes: &[u8]) -> Digest32 {
    Digest32(Sha256::digest(bytes).into())
}

/// Builds one canonical encoding.
pub(crate) struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    pub(crate) fn new(magic: &[u8; 4], version: u8) -> Self {
        let mut buf = Vec::with_capacity(128);
        buf.extend_from_slice(magic);
        buf.push(version);
        Self { buf }
    }

    pub(crate) fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    pub(crate) fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(crate) fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(crate) fn q(&mut self, v: Q32_31) {
        self.buf.extend_from_slice(&v.0.to_le_bytes());
    }

    pub(crate) fn digest(&mut self, d: &Digest32) {
        self.buf.extend_from_slice(&d.0);
    }

    pub(crate) fn finish(self) -> Vec<u8> {
        self.buf
    }
}

/// Reads one canonical encoding and refuses anything else: the header here,
/// the fields through the reader every crate shares.
pub(crate) struct Reader<'a> {
    what: &'static str,
    fields: om_ir::reader::Reader<'a>,
}

impl<'a> Reader<'a> {
    pub(crate) fn open(
        what: &'static str,
        bytes: &'a [u8],
        magic: &[u8; 4],
        version: u8,
    ) -> Result<Self, OmError> {
        Self::open_one_of(what, bytes, magic, &[version]).map(|(r, _)| r)
    }

    /// As [`Reader::open`] for a record this build reads in more than one
    /// version; says which version the bytes are.
    pub(crate) fn open_one_of(
        what: &'static str,
        bytes: &'a [u8],
        magic: &[u8; 4],
        versions: &[u8],
    ) -> Result<(Self, u8), OmError> {
        if bytes.len() < 5 {
            return Err(OmError::Refused(format!(
                "om-mind decode: {what} is {} bytes, shorter than its header (need=5)",
                bytes.len()
            )));
        }
        if &bytes[..4] != magic {
            return Err(OmError::Refused(format!(
                "om-mind decode: {what} has the wrong magic (found={:02x?}, want={:02x?})",
                &bytes[..4],
                magic
            )));
        }
        if !versions.contains(&bytes[4]) {
            return Err(OmError::Refused(format!(
                "om-mind decode: {what} has version {} and this build reads only {versions:?} \
                 (found={}, want={versions:?})",
                bytes[4], bytes[4]
            )));
        }
        let fields = om_ir::reader::Reader::new(&bytes[5..], 5, "om-mind decode");
        Ok((Self { what, fields }, bytes[4]))
    }

    pub(crate) fn u8(&mut self) -> Result<u8, OmError> {
        self.fields.u8(self.what)
    }

    pub(crate) fn u32(&mut self) -> Result<u32, OmError> {
        self.fields.u32(self.what)
    }

    pub(crate) fn u64(&mut self) -> Result<u64, OmError> {
        self.fields.u64(self.what)
    }

    pub(crate) fn q(&mut self) -> Result<Q32_31, OmError> {
        self.fields.i64(self.what).map(Q32_31)
    }

    pub(crate) fn digest(&mut self) -> Result<Digest32, OmError> {
        self.fields.digest(self.what)
    }

    /// Refuses any byte after the last field.
    pub(crate) fn end(self) -> Result<(), OmError> {
        match self.fields.remaining() {
            0 => Ok(()),
            extra => Err(OmError::Refused(format!(
                "om-mind decode: {} has {extra} trailing bytes (at={}, len={})",
                self.what,
                self.fields.at(),
                self.fields.at() + extra
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reader_refuses_magic_version_short_and_trailing_bytes() {
        let mut w = Writer::new(b"TEST", 1);
        w.u32(7);
        let good = w.finish();

        let mut r = Reader::open("t", &good, b"TEST", 1).unwrap();
        assert_eq!(r.u32().unwrap(), 7);
        r.end().unwrap();

        assert!(Reader::open("t", &good, b"TESX", 1).is_err());
        assert!(Reader::open("t", &good, b"TEST", 2).is_err());
        assert!(Reader::open("t", &good[..3], b"TEST", 1).is_err());

        let mut short = Reader::open("t", &good[..7], b"TEST", 1).unwrap();
        assert!(short.u32().is_err());

        let mut long = good.clone();
        long.push(0);
        let mut r = Reader::open("t", &long, b"TEST", 1).unwrap();
        r.u32().unwrap();
        let e = r.end().unwrap_err().to_string();
        assert!(e.contains("1 trailing bytes"), "{e}");
    }
}
