//! The byte writer and reader behind every canonical encoding of this crate.
//!
//! Provenance: written in this repository (2026-12-13, record IR-A-SCHED-01,
//! ONE_MIND.md §4.6). The source
//! (`sbarteau2022/Rust-TS-Tokio-Inference-Engine` at `e2ef7dc524`) kept no
//! record of its inputs or its decisions (audit F9 and F10,
//! `evidence/intake/scheduler/AUDIT.txt`). No source file is carried.
//!
//! Integers are fixed width and little endian (`i32` is two's complement, a
//! float is its IEEE bit pattern as `u32`). A byte string is a `u32` length
//! and then that many bytes. A list is a `u32` count and then its elements.
//! A digest is 32 raw bytes. An enum is one tag byte, and tag 0 is never
//! used. The reader refuses input that ends inside a field (reporting where
//! the field starts), an unknown tag (the tag's offset), a count larger
//! than the input behind it (the offset of the count), and bytes after the
//! last field. It reserves no more elements than the bytes that exist can hold,
//! whatever a count says. It has no limit of its own on a list: what the core
//! seals it must read back, a request refused for its length too.
//! Every refusal has the shape `sched.decode: <what> (offset=N, ...)`.

use om_ir::digest::Digest32;
use om_ir::OmError;
use std::fmt;

/// A count or length as it is stored. A longer list has no encoding, and
/// writing a smaller count would seal a false record.
pub(crate) fn len_bytes(n: usize) -> [u8; 4] {
    u32::try_from(n)
        .expect("a list in a record has fewer than 2^32 elements")
        .to_le_bytes()
}

#[derive(Default)]
pub(crate) struct Writer(pub Vec<u8>);

impl Writer {
    pub fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    pub fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }
    pub fn raw(&mut self, v: &[u8]) {
        self.0.extend_from_slice(v);
    }
    /// A count or length.
    pub fn len(&mut self, n: usize) {
        self.raw(&len_bytes(n));
    }
    pub fn bytes(&mut self, v: &[u8]) {
        self.len(v.len());
        self.raw(v);
    }
    pub fn digest(&mut self, d: &Digest32) {
        self.raw(&d.0);
    }
    pub fn bool(&mut self, v: bool) {
        self.u8(if v { 0x02 } else { 0x01 });
    }
    pub fn u32s(&mut self, v: &[u32]) {
        self.len(v.len());
        for x in v {
            self.u32(*x);
        }
    }
}

/// The shared record reader ([`om_ir::reader`]) at site `sched.decode`,
/// with the scheduler's own fields, header and end.
pub(crate) struct Reader<'a>(om_ir::reader::Reader<'a>);

pub(crate) fn refuse(what: &str, detail: impl fmt::Display) -> OmError {
    OmError::Refused(format!("sched.decode: {what} ({detail})"))
}

impl<'a> std::ops::Deref for Reader<'a> {
    type Target = om_ir::reader::Reader<'a>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for Reader<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8], base: usize) -> Self {
        Reader(om_ir::reader::Reader::new(bytes, base, "sched.decode"))
    }

    pub fn f32(&mut self, field: &str) -> Result<f32, OmError> {
        Ok(f32::from_bits(self.u32(field)?))
    }
    pub fn bool(&mut self, field: &str) -> Result<bool, OmError> {
        let at = self.at();
        match self.u8(field)? {
            0x01 => Ok(false),
            0x02 => Ok(true),
            tag => Err(self.unknown_tag(field, at, tag)),
        }
    }

    /// A count of elements of `elem_size` bytes each, no more than the
    /// remaining input can hold.
    pub fn count(&mut self, field: &str, elem_size: usize) -> Result<usize, OmError> {
        let at = self.at();
        let n = self.u32(field)? as usize;
        let remaining = self.remaining();
        if n.saturating_mul(elem_size) > remaining {
            return Err(self.refuse_at(
                at,
                "a count is larger than the input that follows",
                format!("field={field}, count={n}, available={remaining}"),
            ));
        }
        Ok(n)
    }

    pub fn bytes(&mut self, field: &str) -> Result<Vec<u8>, OmError> {
        let n = self.count(field, 1)?;
        Ok(self.take(n, field)?.to_vec())
    }

    pub fn u32s(&mut self, field: &str) -> Result<Vec<u32>, OmError> {
        let n = self.count(field, 4)?;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(self.u32(field)?);
        }
        Ok(v)
    }

    /// A request's lane ([`om_ir::lane`]), refused under this reader's
    /// `sched.decode:` shape with the offset of the field.
    pub fn lane(&mut self) -> Result<om_ir::lane::Lane, OmError> {
        let at = self.at();
        match om_ir::lane::Lane::decode_prefix(self.rest(), at) {
            Ok((lane, used)) => {
                self.take(used, "request lane")?;
                Ok(lane)
            }
            Err(e) => Err(refuse("a request lane is not readable", e)),
        }
    }

    /// Reads the kind tag and version that start a record.
    pub fn header(&mut self, magic: &[u8], version: u16, kind: &str) -> Result<(), OmError> {
        let start = self.at();
        let got = self.take(magic.len(), "kind tag").map_err(|_| {
            self.refuse_at(
                start,
                "input ends inside the header",
                format!("field=kind tag, available={}", self.remaining()),
            )
        })?;
        if got != magic {
            return Err(self.refuse_at(
                start,
                &format!("the input is not a {kind}"),
                format!("expected={}", String::from_utf8_lossy(magic)),
            ));
        }
        let at = self.at();
        let v = self.u16("version")?;
        if v != version {
            return Err(self.refuse_at(
                at,
                &format!("unknown {kind} version"),
                format!("version={v}, supported={version}"),
            ));
        }
        Ok(())
    }

    /// Refuses bytes left after the last field.
    pub fn finish(&self, kind: &str) -> Result<(), OmError> {
        if self.remaining() != 0 {
            return Err(self.refuse_at(
                self.at(),
                &format!("bytes after the end of the {kind}"),
                format!("extra={}", self.remaining()),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_count_may_claim_what_follows_it_and_no_more() {
        let held = [2u8, 0, 0, 0, 0, 0];
        let mut r = Reader::new(&held, 0);
        assert_eq!(r.count("x", 1).unwrap(), 2);
        assert_eq!(r.at(), 4);
        let short = [2u8, 0, 0, 0, 0];
        assert!(Reader::new(&short, 0).count("x", 1).is_err());
        assert!(Reader::new(&held, 0).count("x", 2).is_err());
    }
}
