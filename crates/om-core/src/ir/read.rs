//! The record reader of the core's encodings, the refusal every rule uses and
//! the helpers for a [`Fact`] that the geometry and the element types share.
//!
//! Provenance: ours, split out of `ir.rs` on 2026-12-27.
//! `ir.rs` was written against section 10 of
//! `evidence/intake/hypercore/AUDIT.txt` and findings H1, H2, H3, H8; no code
//! was carried over from the CoreLM source.

use super::{CORE_VERSION, MAX_LIST};
use om_engine_ir::fact::Fact;
use om_engine_ir::model::Dtype;
use om_ir::OmError;
use std::fmt;

pub(super) fn refuse(site: &str, what: &str, detail: impl fmt::Display) -> OmError {
    OmError::Refused(format!("{site}: {what} ({detail})"))
}

pub(super) fn read_dtype(r: &mut Reader<'_>, field: &str) -> Result<Dtype, OmError> {
    let at = r.at();
    match r.u8(field)? {
        1 => Ok(Dtype::F32),
        2 => Ok(Dtype::Bf16),
        3 => Ok(Dtype::F16),
        tag => Err(r.unknown_tag(field, at, tag)),
    }
}

pub(super) const fn dtype_tag(d: Dtype) -> u8 {
    match d {
        Dtype::F32 => 1,
        Dtype::Bf16 => 2,
        Dtype::F16 => 3,
    }
}

/// The bytes of a fact. An unknown fact has no encoding: `None`, unless
/// `keyed`, which gives it the byte 0x03 so that two records can be compared
/// before either is complete. Keyed bytes are never written to a log.
pub(super) fn fact_bytes<T>(
    fact: &Fact<T>,
    keyed: bool,
    put: impl FnOnce(&mut Vec<u8>, &T),
) -> Option<Vec<u8>> {
    match fact {
        Fact::Known(v) => {
            let mut out = vec![0x01];
            put(&mut out, v);
            Some(out)
        }
        Fact::NotApplicable => Some(vec![0x02]),
        Fact::Unknown => keyed.then(|| vec![0x03]),
    }
}

pub(super) fn read_fact<'a, T>(
    r: &mut Reader<'a>,
    field: &str,
    read: impl FnOnce(&mut Reader<'a>, &str) -> Result<T, OmError>,
) -> Result<Fact<T>, OmError> {
    let at = r.at();
    match r.u8(field)? {
        0x01 => Ok(Fact::Known(read(r, field)?)),
        0x02 => Ok(Fact::NotApplicable),
        tag => Err(r.unknown_tag(field, at, tag)),
    }
}

/// The shared record reader ([`om_ir::reader`]) at site `core.decode`,
/// with the core's own count limit and record header.
pub(super) struct Reader<'a>(om_ir::reader::Reader<'a>);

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
    pub(super) fn new(bytes: &'a [u8], base: usize) -> Self {
        Reader(om_ir::reader::Reader::new(bytes, base, "core.decode"))
    }

    /// Refuses a count above `max` or whose elements (each at least
    /// `min_bytes`) cannot fit in what is left, before anything is allocated.
    pub(super) fn limit(
        &self,
        offset: usize,
        field: &str,
        count: u64,
        min_bytes: u64,
        max: usize,
    ) -> Result<(), OmError> {
        if count > max as u64 {
            return Err(self.refuse_at(
                offset,
                &format!("a {field} above the limit"),
                format!("count={count}, max={max}"),
            ));
        }
        let need = count.saturating_mul(min_bytes);
        if need > self.remaining() as u64 {
            return Err(self.refuse_at(
                offset,
                &format!("a {field} larger than the input that follows"),
                format!(
                    "count={count}, needed={need}, available={}",
                    self.remaining()
                ),
            ));
        }
        Ok(())
    }

    /// A list: a `u32` count of at most [`MAX_LIST`] elements, each at least
    /// `min_bytes` long, and then the elements.
    pub(super) fn list<T>(
        &mut self,
        field: &str,
        min_bytes: u64,
        mut item: impl FnMut(&mut Self) -> Result<T, OmError>,
    ) -> Result<Vec<T>, OmError> {
        let at = self.at();
        let count = self.u32(field)?;
        self.limit(at, field, u64::from(count), min_bytes, MAX_LIST)?;
        let mut out = Vec::with_capacity(count as usize);
        for _ in 0..count {
            out.push(item(self)?);
        }
        Ok(out)
    }

    pub(super) fn header(&mut self, magic: &'static [u8], kind: &str) -> Result<(), OmError> {
        self.header_of(magic, kind, &[CORE_VERSION]).map(drop)
    }

    /// The header of a record that is read in any of `versions`; returns
    /// the version found.
    pub(super) fn header_of(
        &mut self,
        magic: &'static [u8],
        kind: &str,
        versions: &[u16],
    ) -> Result<u16, OmError> {
        let at = self.at();
        if self.take(magic.len(), "kind tag")? != magic {
            return Err(self.refuse_at(
                at,
                &format!("the input is not a {kind} encoding"),
                format!("expected={}", String::from_utf8_lossy(magic)),
            ));
        }
        let at = self.at();
        let found = self.u16("version")?;
        if !versions.contains(&found) {
            let supported: Vec<String> = versions.iter().map(|v| v.to_string()).collect();
            return Err(self.refuse_at(
                at,
                &format!("unknown {kind} encoding version"),
                format!("version={found}, supported={}", supported.join("|")),
            ));
        }
        Ok(found)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use om_ir::OmError;
    use std::fmt;

    pub(in crate::ir) fn message(r: Result<impl fmt::Debug, OmError>) -> String {
        match r {
            Err(OmError::Refused(m)) => m,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }
}
