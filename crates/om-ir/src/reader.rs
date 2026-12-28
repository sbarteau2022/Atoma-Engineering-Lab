//! The one reader of the canonical little-endian record encodings.
//!
//! The engine core, the scheduler, the regulator and the harness each read
//! their records field by field and refuse a short or malformed input with
//! the same words: `{site}: {what} (offset={offset}, {detail})`, the offset
//! counted from the start of the stream. Each crate had its own copy of this
//! reader; they now wrap this one and keep only their own fields and record
//! headers. The `site` (`core.decode`, `sched.decode`, ...) is what tells the
//! refusals apart, so every message reads as it did.
//!
//! Provenance: ours; the common part of the four copies in om-core,
//! om-sched, om-regulator and om-harness (2026-12-27), unchanged in output.

use crate::digest::Digest32;
use crate::error::OmError;
use std::fmt;

/// A position in one record's bytes.
pub struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    base: usize,
    site: &'static str,
}

impl<'a> Reader<'a> {
    /// A reader of `bytes`, which start at offset `base` of the stream,
    /// whose refusals name `site`.
    pub fn new(bytes: &'a [u8], base: usize, site: &'static str) -> Self {
        Reader {
            bytes,
            pos: 0,
            base,
            site,
        }
    }

    /// The offset of the next byte, counted from the start of the stream.
    pub fn at(&self) -> usize {
        self.base + self.pos
    }

    /// How many bytes are left to read.
    pub fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    /// The bytes left to read, without taking them.
    pub fn rest(&self) -> &'a [u8] {
        &self.bytes[self.pos..]
    }

    /// The refusal `{site}: {what} (offset={offset}, {detail})`.
    pub fn refuse_at(&self, offset: usize, what: &str, detail: impl fmt::Display) -> OmError {
        OmError::Refused(format!("{}: {what} (offset={offset}, {detail})", self.site))
    }

    /// The refusal of a tag byte no variant of `field` has.
    pub fn unknown_tag(&self, field: &str, offset: usize, tag: u8) -> OmError {
        self.refuse_at(
            offset,
            &format!("unknown {field} tag"),
            format!("tag={tag:#04x}"),
        )
    }

    /// The next `n` bytes, or a refusal that names `field` when the input
    /// ends first.
    pub fn take(&mut self, n: usize, field: &str) -> Result<&'a [u8], OmError> {
        let available = self.remaining();
        match self
            .pos
            .checked_add(n)
            .and_then(|end| self.bytes.get(self.pos..end))
        {
            Some(slice) => {
                self.pos += n;
                Ok(slice)
            }
            None => Err(self.refuse_at(
                self.at(),
                "input ends inside a field",
                format!("field={field}, needed={n}, available={available}"),
            )),
        }
    }

    fn array<const N: usize>(&mut self, field: &str) -> Result<[u8; N], OmError> {
        let mut a = [0u8; N];
        a.copy_from_slice(self.take(N, field)?);
        Ok(a)
    }

    pub fn u8(&mut self, field: &str) -> Result<u8, OmError> {
        Ok(self.take(1, field)?[0])
    }

    pub fn u16(&mut self, field: &str) -> Result<u16, OmError> {
        self.array(field).map(u16::from_le_bytes)
    }

    pub fn u32(&mut self, field: &str) -> Result<u32, OmError> {
        self.array(field).map(u32::from_le_bytes)
    }

    pub fn i32(&mut self, field: &str) -> Result<i32, OmError> {
        self.array(field).map(i32::from_le_bytes)
    }

    pub fn u64(&mut self, field: &str) -> Result<u64, OmError> {
        self.array(field).map(u64::from_le_bytes)
    }

    pub fn i64(&mut self, field: &str) -> Result<i64, OmError> {
        self.array(field).map(i64::from_le_bytes)
    }

    pub fn i128(&mut self, field: &str) -> Result<i128, OmError> {
        self.array(field).map(i128::from_le_bytes)
    }

    pub fn digest(&mut self, field: &str) -> Result<Digest32, OmError> {
        self.array(field).map(Digest32)
    }

    /// Refuses bytes after the end of a `kind` record.
    pub fn finish(&self, kind: &str) -> Result<(), OmError> {
        let extra = self.remaining();
        if extra == 0 {
            Ok(())
        } else {
            Err(self.refuse_at(
                self.at(),
                &format!("bytes follow the end of the {kind}"),
                format!("extra={extra}"),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refused(e: OmError) -> String {
        match e {
            OmError::Refused(s) => s,
            other => panic!("not a refusal: {other:?}"),
        }
    }

    #[test]
    fn fields_read_little_endian_and_offsets_count_from_the_base() {
        let bytes = [1u8, 2, 0, 3, 0, 0, 0, 0xff];
        let mut r = Reader::new(&bytes, 10, "t.decode");
        assert_eq!(r.u8("a").unwrap(), 1);
        assert_eq!(r.u16("b").unwrap(), 2);
        assert_eq!(r.u32("c").unwrap(), 3);
        assert_eq!(r.at(), 17);
        assert_eq!(r.rest(), &[0xff]);
        assert_eq!(
            refused(r.finish("thing").unwrap_err()),
            "t.decode: bytes follow the end of the thing (offset=17, extra=1)"
        );
        assert_eq!(
            refused(r.u16("d").unwrap_err()),
            "t.decode: input ends inside a field (offset=17, field=d, needed=2, available=1)"
        );
        assert_eq!(r.u8("e").unwrap(), 0xff);
        r.finish("thing").unwrap();
        assert_eq!(
            refused(r.unknown_tag("kind", 3, 7)),
            "t.decode: unknown kind tag (offset=3, tag=0x07)"
        );
    }
}
