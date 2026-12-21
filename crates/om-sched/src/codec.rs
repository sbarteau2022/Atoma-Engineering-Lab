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
//! the field starts), an unknown tag (the tag's offset), a count above its
//! limit (the offset of the count), and bytes after the last field. It
//! allocates nothing larger than the bytes that exist, whatever a count says.
//! Every refusal has the shape `sched.decode: <what> (offset=N, ...)`.

use om_ir::harness::Digest32;
use om_ir::OmError;
use std::fmt;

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
    /// A count or length. Every list the crate writes is far below `u32::MAX`
    /// (limits are checked before a record is built).
    pub fn len(&mut self, n: usize) {
        self.u32(n as u32);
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

pub(crate) struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    base: usize,
}

pub(crate) fn refuse(what: &str, detail: impl fmt::Display) -> OmError {
    OmError::Refused(format!("sched.decode: {what} ({detail})"))
}

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8], base: usize) -> Self {
        Reader {
            bytes,
            pos: 0,
            base,
        }
    }

    /// The offset of the next byte, counted from the start of the stream.
    pub fn at(&self) -> usize {
        self.base + self.pos
    }

    pub fn refuse_at(&self, offset: usize, what: &str, detail: impl fmt::Display) -> OmError {
        refuse(what, format!("offset={offset}, {detail}"))
    }

    pub fn unknown_tag(&self, field: &str, offset: usize, tag: u8) -> OmError {
        self.refuse_at(
            offset,
            &format!("unknown {field} tag"),
            format!("tag={tag:#04x}"),
        )
    }

    fn take(&mut self, n: usize, field: &str) -> Result<&'a [u8], OmError> {
        let available = self.bytes.len() - self.pos;
        match self
            .pos
            .checked_add(n)
            .and_then(|end| self.bytes.get(self.pos..end))
        {
            Some(s) => {
                self.pos += n;
                Ok(s)
            }
            None => Err(self.refuse_at(
                self.at(),
                "input ends inside a field",
                format!("field={field}, needed={n}, available={available}"),
            )),
        }
    }

    pub fn u8(&mut self, field: &str) -> Result<u8, OmError> {
        Ok(self.take(1, field)?[0])
    }
    pub fn u16(&mut self, field: &str) -> Result<u16, OmError> {
        let b = self.take(2, field)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    pub fn u32(&mut self, field: &str) -> Result<u32, OmError> {
        let b = self.take(4, field)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    pub fn i32(&mut self, field: &str) -> Result<i32, OmError> {
        let b = self.take(4, field)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    pub fn u64(&mut self, field: &str) -> Result<u64, OmError> {
        let b = self.take(8, field)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_le_bytes(a))
    }
    pub fn f32(&mut self, field: &str) -> Result<f32, OmError> {
        Ok(f32::from_bits(self.u32(field)?))
    }
    pub fn digest(&mut self, field: &str) -> Result<Digest32, OmError> {
        let b = self.take(32, field)?;
        let mut a = [0u8; 32];
        a.copy_from_slice(b);
        Ok(Digest32(a))
    }
    pub fn bool(&mut self, field: &str) -> Result<bool, OmError> {
        let at = self.at();
        match self.u8(field)? {
            0x01 => Ok(false),
            0x02 => Ok(true),
            tag => Err(self.unknown_tag(field, at, tag)),
        }
    }

    /// A count of elements of `elem_size` bytes each, at most `max`, and no
    /// more than the remaining input can hold.
    pub fn count(&mut self, field: &str, elem_size: usize, max: usize) -> Result<usize, OmError> {
        let at = self.at();
        let n = self.u32(field)? as usize;
        if n > max {
            return Err(self.refuse_at(
                at,
                "a count is above its limit",
                format!("field={field}, count={n}, max={max}"),
            ));
        }
        let remaining = self.bytes.len() - self.pos;
        if n.saturating_mul(elem_size) > remaining {
            return Err(self.refuse_at(
                at,
                "a count is larger than the input that follows",
                format!("field={field}, count={n}, available={remaining}"),
            ));
        }
        Ok(n)
    }

    pub fn bytes(&mut self, field: &str, max: usize) -> Result<Vec<u8>, OmError> {
        let n = self.count(field, 1, max)?;
        Ok(self.take(n, field)?.to_vec())
    }

    pub fn u32s(&mut self, field: &str, max: usize) -> Result<Vec<u32>, OmError> {
        let n = self.count(field, 4, max)?;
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
        let rest = &self.bytes[self.pos..];
        match om_ir::lane::Lane::decode_prefix(rest, at) {
            Ok((lane, used)) => {
                self.pos += used;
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
                format!("field=kind tag, available={}", self.bytes.len() - self.pos),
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
        if self.pos != self.bytes.len() {
            return Err(self.refuse_at(
                self.at(),
                &format!("bytes after the end of the {kind}"),
                format!("extra={}", self.bytes.len() - self.pos),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_accepts_exact_max_and_refuses_one_more() {
        let accepted = [2u8, 0, 0, 0, 0, 0];
        let mut r = Reader::new(&accepted, 0);
        assert_eq!(r.count("x", 1, 2).unwrap(), 2);
        assert_eq!(r.pos, 4);

        let refused = [3u8, 0, 0, 0, 0, 0, 0];
        let mut r = Reader::new(&refused, 0);
        assert!(r.count("x", 1, 2).is_err());
    }
}
