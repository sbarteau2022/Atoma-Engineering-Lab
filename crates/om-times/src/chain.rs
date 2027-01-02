//! The one form of a log that stands beside a run: a header, then frames that
//! each carry the digest of the one before. `times.log` (this crate) and
//! `energy.log` (`om-energy`) are written and read by it, each under its own
//! name and domain.
//!
//! Provenance: written in this repository (2027-01-02, crate audit), from the
//! two copies this crate (packet TAP) and `om-energy` (packet ENERGY-1) held.
//!
//! ```text
//! log    = header frame*
//! frame  = len:u32 body digest:32
//! body   = seq:u64 (1, 2, ...) prev:32 at:u64 payload (a kind:u8, then fields)
//! digest = SHA-256( domain 0x00 || body )
//! prev   = the digest of the frame before; of the first, SHA-256(header)
//! ```
//!
//! Integers are little endian. `at` is nanoseconds since the log was opened,
//! on the process's monotonic clock, and never goes down in a log.

use om_ir::digest::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// The longest log read, and the longest written.
pub const LARGEST_LOG: u64 = 1 << 32;

/// `seq`, `prev`, `at` and the kind.
const BODY_MIN: usize = 8 + 32 + 8 + 1;

/// What tells one kind of log from another.
#[derive(Clone, Copy, Debug)]
pub struct Form {
    /// The word its errors start with.
    pub name: &'static str,
    /// The domain of a frame's digest.
    pub domain: &'static [u8],
    /// What is lost when a frame cannot be written.
    pub lost: &'static str,
    /// The longest body of a frame.
    pub max_body: usize,
}

impl Form {
    pub fn refuse(&self, what: &str, detail: impl std::fmt::Display) -> OmError {
        OmError::Refused(format!("{}: {what} ({detail})", self.name))
    }
}

fn sha(parts: &[&[u8]]) -> Digest32 {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p);
    }
    Digest32(h.finalize().into())
}

/// Milliseconds since 1970, which a header holds to say what day it was.
pub fn unix_ms(form: Form, path: &Path) -> Result<u64, OmError> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| u64::try_from(d.as_millis()).ok())
        .ok_or_else(|| form.refuse("the wall clock stands before 1970", path.display()))
}

/// A log being written.
pub struct Appender {
    form: Form,
    file: File,
    path: PathBuf,
    opened: Instant,
    seq: u64,
    prev: Digest32,
    last_at: u64,
    written: u64,
    /// Why nothing more is written: the first failure, kept.
    broken: Option<OmError>,
    closed: bool,
}

impl Appender {
    /// Makes the file, which must not be there, for this account alone, and
    /// writes its header.
    pub fn create(form: Form, path: PathBuf, header: &[u8]) -> Result<Appender, OmError> {
        let failed = |e: std::io::Error| {
            form.refuse(
                "the log cannot be made",
                format!("path={}, error=\"{e}\"", path.display()),
            )
        };
        let mut file = om_private::new_own(&path).map_err(failed)?;
        file.write_all(header).map_err(failed)?;
        Ok(Appender {
            form,
            file,
            opened: Instant::now(),
            seq: 0,
            prev: sha(&[header]),
            last_at: 0,
            written: header.len() as u64,
            broken: None,
            closed: false,
            path,
        })
    }

    /// The reading of a moment; one before the log was opened reads 0.
    pub fn reading(&self, at: Instant) -> u64 {
        u64::try_from(at.saturating_duration_since(self.opened).as_nanos()).unwrap_or(u64::MAX)
    }

    /// The failure that ended the log, if one did.
    pub fn check(&self) -> Result<(), OmError> {
        self.broken.clone().map_or(Ok(()), Err)
    }

    /// Appends one frame, read now, whose kind and fields `put` writes. The
    /// first failure ends the log: this call and every later one return it.
    pub fn append(
        &mut self,
        put: impl FnOnce(&mut Vec<u8>) -> Result<(), OmError>,
    ) -> Result<Digest32, OmError> {
        self.check()?;
        let done = self.write(put);
        if let Err(e) = &done {
            self.broken = Some(e.clone());
        }
        done
    }

    fn write(
        &mut self,
        put: impl FnOnce(&mut Vec<u8>) -> Result<(), OmError>,
    ) -> Result<Digest32, OmError> {
        if self.closed {
            return Err(self.form.refuse("the log is closed", self.path.display()));
        }
        let at = self.reading(Instant::now()).max(self.last_at);
        let mut payload = Vec::with_capacity(64);
        put(&mut payload)?;
        let (frame, digest) = frame(self.form, self.seq + 1, self.prev, at, &payload);
        let lost = |error: &dyn std::fmt::Display| {
            self.form.refuse(
                &format!("a frame cannot be written, so {}", self.form.lost),
                format!(
                    "path={}, frame={}, error=\"{error}\"",
                    self.path.display(),
                    self.seq + 1
                ),
            )
        };
        let written = self.written + frame.len() as u64;
        if written > LARGEST_LOG {
            return Err(lost(&"the log would be longer than is read"));
        }
        self.file.write_all(&frame).map_err(|e| lost(&e))?;
        self.written = written;
        self.seq += 1;
        self.prev = digest;
        self.last_at = at;
        Ok(digest)
    }

    /// Appends the closing frame and syncs the file. Returns the head.
    pub fn close(
        &mut self,
        put: impl FnOnce(&mut Vec<u8>) -> Result<(), OmError>,
    ) -> Result<Digest32, OmError> {
        let head = self.append(put)?;
        self.closed = true;
        self.file.sync_all().map_err(|e| {
            self.form.refuse(
                "the log cannot be synced",
                format!("path={}, error=\"{e}\"", self.path.display()),
            )
        })?;
        Ok(head)
    }

    /// For a test of a failed write: the handle replaced by one of no use.
    #[cfg(test)]
    pub(crate) fn write_to(&mut self, file: File) {
        self.file = file;
    }

    /// For a test of the bound: the log taken to be this long.
    #[cfg(test)]
    pub(crate) fn length(&mut self, written: u64) {
        self.written = written;
    }
}

/// The bytes of one frame and its digest.
pub(crate) fn frame(
    form: Form,
    seq: u64,
    prev: Digest32,
    at: u64,
    payload: &[u8],
) -> (Vec<u8>, Digest32) {
    let len = 8 + 32 + 8 + payload.len();
    let mut out = Vec::with_capacity(4 + len + 32);
    out.extend_from_slice(&(len as u32).to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(&prev.0);
    out.extend_from_slice(&at.to_le_bytes());
    out.extend_from_slice(payload);
    let digest = sha(&[form.domain, &[0], &out[4..]]);
    out.extend_from_slice(&digest.0);
    (out, digest)
}

/// The bytes of a header or a body, taken in order.
pub struct Cut<'a> {
    form: Form,
    bytes: &'a [u8],
    at: usize,
    frame: u64,
}

impl<'a> Cut<'a> {
    /// Reads `bytes` from `at`, which is not past their end.
    pub fn new(form: Form, bytes: &'a [u8], at: usize) -> Cut<'a> {
        Cut {
            form,
            bytes,
            at,
            frame: 0,
        }
    }
    /// A refusal that says where the reading stood.
    pub fn bad(&self, what: &str) -> OmError {
        self.form
            .refuse(what, format!("frame={}, offset={}", self.frame, self.at))
    }
    /// The bytes not yet taken.
    pub fn left(&self) -> usize {
        self.bytes.len() - self.at
    }
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], OmError> {
        let got = self
            .at
            .checked_add(n)
            .and_then(|end| self.bytes.get(self.at..end))
            .ok_or_else(|| self.bad("the bytes end inside a field"))?;
        self.at += n;
        Ok(got)
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N], OmError> {
        let mut out = [0; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }
    pub fn u8(&mut self) -> Result<u8, OmError> {
        Ok(self.array::<1>()?[0])
    }
    pub fn u16(&mut self) -> Result<u16, OmError> {
        self.array().map(u16::from_le_bytes)
    }
    pub fn u32(&mut self) -> Result<u32, OmError> {
        self.array().map(u32::from_le_bytes)
    }
    pub fn u64(&mut self) -> Result<u64, OmError> {
        self.array().map(u64::from_le_bytes)
    }
    pub fn digest(&mut self) -> Result<Digest32, OmError> {
        self.array().map(Digest32)
    }

    /// The frames from here to the end, after a header of the bytes before.
    /// Each is held to its length, its digest, its number, the frame before
    /// it and its reading, and `each` is given its number of nanoseconds, its
    /// digest and its payload, which it takes whole; it answers whether the
    /// frame closes the log.
    pub fn frames(
        mut self,
        mut each: impl FnMut(u64, u64, Digest32, &mut Cut<'a>) -> Result<bool, OmError>,
    ) -> Result<Walked, OmError> {
        let mut head = sha(&[&self.bytes[..self.at]]);
        let (mut last_at, mut closed, mut torn) = (0, false, 0);
        while self.left() > 0 {
            self.frame += 1;
            if closed {
                return Err(self.bad("bytes after the frame that closes the log"));
            }
            let left = self.left();
            if left < 4 {
                torn = left;
                break;
            }
            let len = self.u32()? as usize;
            if !(BODY_MIN..=self.form.max_body).contains(&len) {
                return Err(self.bad("a frame's length is out of range"));
            }
            if left < 4 + len + 32 {
                torn = left;
                break;
            }
            let body = self.take(len)?;
            let digest = self.digest()?;
            if sha(&[self.form.domain, &[0], body]) != digest {
                return Err(self.bad("a frame does not match its digest"));
            }
            let mut b = Cut {
                bytes: body,
                at: 0,
                ..self
            };
            if b.u64()? != self.frame {
                return Err(b.bad("a frame is out of its place"));
            }
            if b.digest()? != head {
                return Err(b.bad("a frame does not follow the one before it"));
            }
            let at = b.u64()?;
            if at < last_at {
                return Err(b.bad("a reading goes back"));
            }
            closed = each(self.frame, at, digest, &mut b)?;
            if b.left() != 0 {
                return Err(b.bad("bytes after a frame's last field"));
            }
            last_at = at;
            head = digest;
        }
        Ok(Walked { head, closed, torn })
    }
}

/// How a log ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Walked {
    /// The last whole frame's digest; the header's when there is none.
    pub head: Digest32,
    /// Whether the last frame closes the log.
    pub closed: bool,
    /// Bytes of a last frame cut short, dropped (0 when none).
    pub torn: usize,
}

/// The bytes of the log at `path`; `None` when nothing is there. A link, what
/// is no regular file and a file over [`LARGEST_LOG`] are refused.
pub fn read_log(form: Form, path: &Path) -> Result<Option<Vec<u8>>, OmError> {
    match om_private::read_regular(path, LARGEST_LOG) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(form.refuse(
            "the log cannot be read",
            format!("path={}, error=\"{e}\"", path.display()),
        )),
    }
}
