//! The canonical byte encoding every record of the mind is stored as.
//!
//! Provenance: written in this repository (packet MIND-1, 2026-12-22). No
//! source file is carried.
//!
//! A record is: a 4-byte magic, a 1-byte version, then fixed-width fields,
//! little-endian, and nothing after the last field. [`Reader`] refuses a wrong
//! magic, a wrong version, a short read and any trailing byte, each by name, so
//! a record that decodes has exactly one encoding and its SHA-256 names it.

use om_ir::harness::Digest32;
use om_ir::regulator::Q32_31;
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

/// Reads one canonical encoding and refuses anything else.
pub(crate) struct Reader<'a> {
    what: &'static str,
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn open(
        what: &'static str,
        bytes: &'a [u8],
        magic: &[u8; 4],
        version: u8,
    ) -> Result<Self, OmError> {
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
        if bytes[4] != version {
            return Err(OmError::Refused(format!(
                "om-mind decode: {what} has version {} and this build reads only {version} \
                 (found={}, want={version})",
                bytes[4], bytes[4]
            )));
        }
        Ok(Self { what, bytes, at: 5 })
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], OmError> {
        let end = self.at.checked_add(n).filter(|e| *e <= self.bytes.len());
        match end {
            Some(end) => {
                let s = &self.bytes[self.at..end];
                self.at = end;
                Ok(s)
            }
            None => Err(OmError::Refused(format!(
                "om-mind decode: {} ends early (at={}, need={n}, len={})",
                self.what,
                self.at,
                self.bytes.len()
            ))),
        }
    }

    pub(crate) fn u8(&mut self) -> Result<u8, OmError> {
        Ok(self.take(1)?[0])
    }

    pub(crate) fn u32(&mut self) -> Result<u32, OmError> {
        let mut a = [0u8; 4];
        a.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(a))
    }

    pub(crate) fn u64(&mut self) -> Result<u64, OmError> {
        let mut a = [0u8; 8];
        a.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(a))
    }

    pub(crate) fn q(&mut self) -> Result<Q32_31, OmError> {
        let mut a = [0u8; 8];
        a.copy_from_slice(self.take(8)?);
        Ok(Q32_31(i64::from_le_bytes(a)))
    }

    pub(crate) fn digest(&mut self) -> Result<Digest32, OmError> {
        let mut a = [0u8; 32];
        a.copy_from_slice(self.take(32)?);
        Ok(Digest32(a))
    }

    /// Refuses any byte after the last field.
    pub(crate) fn end(self) -> Result<(), OmError> {
        if self.at == self.bytes.len() {
            Ok(())
        } else {
            Err(OmError::Refused(format!(
                "om-mind decode: {} has {} trailing bytes (at={}, len={})",
                self.what,
                self.bytes.len() - self.at,
                self.at,
                self.bytes.len()
            )))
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
