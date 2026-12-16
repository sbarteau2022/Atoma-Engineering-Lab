//! Canonical byte encoding of the frontier log's entries.
//!
//! Provenance: written in this repository for packet PH-3 (ONE_MIND.md
//! §8.4.8), in the form of the hand-written canonical encodings of `om-ir`
//! (§3.2 amended: no FlatBuffers toolchain yet). Integers are little-endian,
//! byte strings carry a `u32` length, an `f64` is its IEEE-754 bits. A decoder
//! refuses a short read, a trailing byte and an unknown tag by name.

use om_ir::harness::Digest32;
use om_ir::OmError;

pub(crate) fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("frontier: {what} ({detail})"))
}

#[derive(Default)]
pub(crate) struct Enc(pub Vec<u8>);

impl Enc {
    pub fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    pub fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub fn f64(&mut self, v: f64) {
        self.u64(v.to_bits());
    }
    pub fn bool(&mut self, v: bool) {
        self.u8(u8::from(v));
    }
    pub fn bytes(&mut self, v: &[u8]) {
        self.u32(u32::try_from(v.len()).unwrap_or(u32::MAX));
        self.0.extend_from_slice(v);
    }
    pub fn digest(&mut self, d: &Digest32) {
        self.0.extend_from_slice(&d.0);
    }
    pub fn opt_f64(&mut self, v: Option<f64>) {
        match v {
            None => self.u8(0),
            Some(x) => {
                self.u8(1);
                self.f64(x);
            }
        }
    }
}

pub(crate) struct Dec<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Dec<'a> {
    pub fn new(b: &'a [u8]) -> Self {
        Dec { b, at: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], OmError> {
        if self.b.len() - self.at < n {
            return Err(refuse("short entry", format!("at={}, want={n}", self.at)));
        }
        let s = &self.b[self.at..self.at + n];
        self.at += n;
        Ok(s)
    }
    pub fn u8(&mut self) -> Result<u8, OmError> {
        Ok(self.take(1)?[0])
    }
    pub fn u32(&mut self) -> Result<u32, OmError> {
        let mut a = [0u8; 4];
        a.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(a))
    }
    pub fn u64(&mut self) -> Result<u64, OmError> {
        let mut a = [0u8; 8];
        a.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(a))
    }
    pub fn f64(&mut self) -> Result<f64, OmError> {
        Ok(f64::from_bits(self.u64()?))
    }
    pub fn bool(&mut self) -> Result<bool, OmError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            t => Err(refuse("a bool byte is not 0 or 1", format!("byte={t}"))),
        }
    }
    pub fn bytes(&mut self) -> Result<Vec<u8>, OmError> {
        let n = self.u32()? as usize;
        Ok(self.take(n)?.to_vec())
    }
    pub fn digest(&mut self) -> Result<Digest32, OmError> {
        let mut a = [0u8; 32];
        a.copy_from_slice(self.take(32)?);
        Ok(Digest32(a))
    }
    pub fn opt_f64(&mut self) -> Result<Option<f64>, OmError> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.f64()?)),
            t => Err(refuse("an option tag is not 0 or 1", format!("byte={t}"))),
        }
    }
    pub fn end(&self) -> Result<(), OmError> {
        if self.at != self.b.len() {
            return Err(refuse(
                "trailing bytes after an entry",
                format!("left={}", self.b.len() - self.at),
            ));
        }
        Ok(())
    }
}

pub(crate) fn sha(bytes: &[u8]) -> Digest32 {
    om_harness::sha256(bytes)
}

pub(crate) fn hex(d: &Digest32) -> String {
    d.0.iter().map(|b| format!("{b:02x}")).collect()
}
