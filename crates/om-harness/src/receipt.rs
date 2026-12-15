//! Receipts, attempt records and their chained log.
//!
//! Provenance: written in this repository (packet P5-05, ONE_MIND.md §3.6).
//! The research-grade harness
//! (`sbarteau2022/MetaSuperIntelligenceLabs-GlobalHack-A-thon-SoloDevTrack`
//! at `3a2ceca9f1`, record IR-C-HAR-01, audit
//! `evidence/intake/harness/AUDIT.txt`) met neither G-HAR-1 nor G-HAR-2, and
//! no code of it is carried.
//!
//! A [`Receipt`] is a [`ReceiptBody`] and its digest in a sealed wrapper. It
//! has private fields and no public constructor. In this crate only the
//! engine mints one (after an executor was asked, or after the engine found
//! there was none, or refused the call at the gate), and the only other way to
//! hold one is [`ReceiptLog::decode_verified`], which accepts a log only if
//! every digest matches its bytes, the chain is unbroken, and the last digest
//! is the head the caller supplies.
//!
//! An [`Attempt`] is the same kind of sealed wrapper around an
//! [`AttemptBody`]: the record the engine appends *before* it asks an
//! executor to run an action. The chain holds both kinds in one sequence, so a
//! run that dies between the question and the answer leaves an attempt with no
//! receipt after it, which replay reports as an interrupted attempt.
//! [`AuditFile`] writes each entry to disk, synced, as it is minted; with it
//! the write-ahead record exists on disk before the call is made.
//!
//! # Why no public API builds a Pass receipt
//!
//! `Receipt` has private fields, so a struct literal is refused by the
//! compiler. It has no `new`. `ReceiptLog::mint`, the one function that turns
//! a body into a receipt, is private to the crate, and `Engine` is its only
//! caller. A receipt behind `&` cannot be edited, so a Fail cannot be turned
//! into a Pass after the fact. The `compile_fail` examples on [`Receipt`] and
//! [`ReceiptLog`] check each of these.
//!
//! # The log file, `om-harness-log` version 2
//!
//! ```text
//! log   = "om-harness-log" (14 bytes)  version:u16 (=2)  frame*
//! frame = body_len:u32 (<= 4096)  body  digest:32
//! ```
//!
//! `body` is `ReceiptBody::encode()` or `AttemptBody::encode()` (told apart by
//! their first bytes) and `digest` is SHA-256 of `body`. The head of a log is
//! the last frame's digest, or 32 zero bytes for a log with no frame. The
//! first entry has `seq` 0 and `prev` all zero; each later one has the next
//! `seq` and the previous entry's digest as `prev`. Version 1 logs (receipts
//! only, version 1 bodies) are refused at the version field, which the
//! refusal names.
//!
//! # What this detects, and what it does not
//!
//! There is no secret key. A chain detects an edit, a truncation or a
//! reordering of the log relative to the head digest the caller holds, and
//! nothing more. Whoever can rewrite both the log and the head the caller
//! compares against can build a different log that verifies. The head must be
//! kept somewhere the log's writer cannot reach.

use crate::digest::sha256;
use om_ir::harness::{AttemptBody, Digest32, ReceiptBody, ATTEMPT_MAGIC, RECEIPT_MAGIC};
use om_ir::OmError;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::Path;

/// First bytes of a log file.
pub const LOG_MAGIC: &[u8; 14] = b"om-harness-log";
/// The log file version this build writes and reads.
pub const LOG_VERSION: u16 = 2;
/// The longest receipt body a log frame may hold (a body is under 600 bytes).
pub const MAX_BODY_BYTES: usize = 4096;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.log: {what} ({detail})"))
}

/// `n` bytes of `bytes` from offset `from`, or a refusal naming the field that
/// the input ends inside.
fn take_frame<'a>(
    bytes: &'a [u8],
    receipt: usize,
    from: usize,
    n: usize,
    field: &str,
) -> Result<&'a [u8], OmError> {
    from.checked_add(n)
        .and_then(|end| bytes.get(from..end))
        .ok_or_else(|| {
            refuse(
                "input ends inside a frame",
                format!(
                    "offset={from}, entry={receipt}, field={field}, needed={n}, available={}",
                    bytes.len().saturating_sub(from)
                ),
            )
        })
}

/// A receipt: a body and the SHA-256 of its encoding. Only an engine mints
/// one, and a verified log hands out the ones it holds.
///
/// A struct literal is refused, because the fields are private:
///
/// ```compile_fail,E0451
/// use om_harness::Receipt;
/// use om_ir::harness::{Digest32, ReceiptBody};
/// fn forge(body: ReceiptBody, digest: Digest32) -> Receipt {
///     Receipt { body, digest }
/// }
/// ```
///
/// There is no constructor:
///
/// ```compile_fail,E0599
/// use om_harness::Receipt;
/// use om_ir::harness::{Digest32, ReceiptBody};
/// fn forge(body: ReceiptBody, digest: Digest32) -> Receipt {
///     Receipt::new(body, digest)
/// }
/// ```
///
/// The body behind a receipt cannot be edited, so a Fail cannot become a Pass:
///
/// ```compile_fail,E0594
/// use om_harness::Receipt;
/// use om_ir::harness::Outcome;
/// fn promote(receipt: &Receipt) {
///     receipt.body().outcome = Outcome::Pass;
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Receipt {
    body: ReceiptBody,
    digest: Digest32,
}

impl Receipt {
    pub fn body(&self) -> &ReceiptBody {
        &self.body
    }

    /// SHA-256 of the body's canonical encoding.
    pub fn digest(&self) -> Digest32 {
        self.digest
    }
}

/// An ordered, chained list of receipts. Obtained only from an engine run or
/// from [`ReceiptLog::decode_verified`], so every one is internally
/// consistent: digests match, `prev` links hold, `seq` counts from 0.
///
/// Appending is not public:
///
/// ```compile_fail,E0624
/// use om_harness::ReceiptLog;
/// use om_ir::harness::ReceiptBody;
/// fn append(log: &mut ReceiptLog, body: ReceiptBody) {
///     log.mint(body);
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReceiptLog {
    receipts: Vec<Receipt>,
    attempts: Vec<Attempt>,
    order: Vec<Slot>,
}

/// An attempt record: an [`AttemptBody`] and the SHA-256 of its encoding.
/// Sealed like [`Receipt`]: only the engine mints one.
///
/// ```compile_fail,E0451
/// use om_harness::Attempt;
/// use om_ir::harness::{AttemptBody, Digest32};
/// fn forge(body: AttemptBody, digest: Digest32) -> Attempt {
///     Attempt { body, digest }
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Attempt {
    body: AttemptBody,
    digest: Digest32,
}

impl Attempt {
    pub fn body(&self) -> &AttemptBody {
        &self.body
    }

    /// SHA-256 of the body's canonical encoding.
    pub fn digest(&self) -> Digest32 {
        self.digest
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    Attempt(usize),
    Receipt(usize),
}

/// One entry of the chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entry<'a> {
    Attempt(&'a Attempt),
    Receipt(&'a Receipt),
}

impl Entry<'_> {
    pub fn digest(&self) -> Digest32 {
        match self {
            Entry::Attempt(a) => a.digest,
            Entry::Receipt(r) => r.digest,
        }
    }
}

/// The bytes of one log frame.
fn frame_bytes(body: &[u8], digest: &Digest32) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 36);
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    out.extend_from_slice(&digest.0);
    out
}

fn header_bytes() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(LOG_MAGIC);
    out.extend_from_slice(&LOG_VERSION.to_le_bytes());
    out
}

impl ReceiptLog {
    pub(crate) fn empty() -> ReceiptLog {
        ReceiptLog {
            receipts: Vec::new(),
            attempts: Vec::new(),
            order: Vec::new(),
        }
    }

    /// Appends a receipt for `body`, filling in `prev` and `seq` from the log
    /// so the chain cannot be built wrong, and returns the new receipt's
    /// index among the receipts. Only the engine calls this.
    pub(crate) fn mint(&mut self, mut body: ReceiptBody) -> usize {
        body.prev = self.head();
        body.seq = self.order.len() as u64;
        let digest = sha256(&body.encode());
        self.receipts.push(Receipt { body, digest });
        self.order.push(Slot::Receipt(self.receipts.len() - 1));
        self.receipts.len() - 1
    }

    /// Appends an attempt record for `body`, as [`ReceiptLog::mint`] does for
    /// a receipt. Only the engine calls this.
    pub(crate) fn mint_attempt(&mut self, mut body: AttemptBody) -> usize {
        body.prev = self.head();
        body.seq = self.order.len() as u64;
        let digest = sha256(&body.encode());
        self.attempts.push(Attempt { body, digest });
        self.order.push(Slot::Attempt(self.attempts.len() - 1));
        self.attempts.len() - 1
    }

    /// The frame bytes of the last entry, for the audit file.
    pub(crate) fn last_frame(&self) -> Option<Vec<u8>> {
        let last = *self.order.last()?;
        Some(match last {
            Slot::Receipt(i) => {
                frame_bytes(&self.receipts[i].body.encode(), &self.receipts[i].digest)
            }
            Slot::Attempt(i) => {
                frame_bytes(&self.attempts[i].body.encode(), &self.attempts[i].digest)
            }
        })
    }

    /// The receipts, in chain order. Attempt records are not in this list; see
    /// [`ReceiptLog::entries`].
    pub fn receipts(&self) -> &[Receipt] {
        &self.receipts
    }

    /// The attempt records, in chain order.
    pub fn attempts(&self) -> &[Attempt] {
        &self.attempts
    }

    /// The number of entries in the chain, attempts and receipts together.
    pub fn len(&self) -> usize {
        self.order.len()
    }

    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// Every entry of the chain, in order.
    pub fn entries(&self) -> impl Iterator<Item = Entry<'_>> {
        self.order.iter().map(|slot| match *slot {
            Slot::Attempt(i) => Entry::Attempt(&self.attempts[i]),
            Slot::Receipt(i) => Entry::Receipt(&self.receipts[i]),
        })
    }

    /// The digest of the last entry, or all zero for an empty log. The
    /// caller keeps this: it is what a later verification is checked against.
    pub fn head(&self) -> Digest32 {
        match self.order.last() {
            None => Digest32::ZERO,
            Some(Slot::Receipt(i)) => self.receipts[*i].digest,
            Some(Slot::Attempt(i)) => self.attempts[*i].digest,
        }
    }

    /// The log file bytes (see the module documentation).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = header_bytes();
        for entry in self.entries() {
            match entry {
                Entry::Receipt(r) => {
                    out.extend_from_slice(&frame_bytes(&r.body.encode(), &r.digest))
                }
                Entry::Attempt(a) => {
                    out.extend_from_slice(&frame_bytes(&a.body.encode(), &a.digest))
                }
            }
        }
        out
    }

    /// Reads a log back, and accepts it only if all of these hold. Every
    /// refusal names the receipt index (counted from 0) or the byte offset.
    ///
    /// - the bytes are a well-formed log (kind, version, frames, no trailing
    ///   byte);
    /// - every stored digest is the SHA-256 of its body;
    /// - every body decodes, its `seq` is its index, and its `prev` is the
    ///   digest of the receipt before it (zero for the first);
    /// - the last digest equals `expected_head`.
    ///
    /// The last check is what makes the others mean something: a log rebuilt
    /// to be self-consistent still has a head, and the caller holds the real
    /// one.
    pub fn decode_verified(bytes: &[u8], expected_head: Digest32) -> Result<ReceiptLog, OmError> {
        let header = LOG_MAGIC.len() + 2;
        if bytes.len() < header {
            let (offset, field) = if bytes.len() < LOG_MAGIC.len() {
                (0, "kind tag")
            } else {
                (LOG_MAGIC.len(), "version")
            };
            return Err(refuse(
                "input ends inside the header",
                format!("offset={offset}, field={field}, available={}", bytes.len()),
            ));
        }
        if &bytes[..LOG_MAGIC.len()] != LOG_MAGIC {
            return Err(refuse(
                "the input is not a receipt log",
                format!("offset=0, expected={}", String::from_utf8_lossy(LOG_MAGIC)),
            ));
        }
        let version = u16::from_le_bytes([bytes[LOG_MAGIC.len()], bytes[LOG_MAGIC.len() + 1]]);
        if version != LOG_VERSION {
            return Err(refuse(
                "unknown log version",
                format!(
                    "offset={}, version={version}, supported={LOG_VERSION}",
                    LOG_MAGIC.len()
                ),
            ));
        }

        let mut log = ReceiptLog::empty();
        let mut pos = header;
        while pos < bytes.len() {
            let index = log.order.len();
            let frame_at = pos;
            let len_bytes = take_frame(bytes, index, pos, 4, "body length")?;
            let body_len =
                u32::from_le_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]])
                    as usize;
            if body_len > MAX_BODY_BYTES {
                return Err(refuse(
                    "a receipt body is longer than the limit",
                    format!(
                        "offset={frame_at}, entry={index}, len={body_len}, max={MAX_BODY_BYTES}"
                    ),
                ));
            }
            let body_at = pos + 4;
            let body_bytes = take_frame(bytes, index, body_at, body_len, "body")?;
            let digest_at = body_at + body_len;
            let stored = take_frame(bytes, index, digest_at, 32, "digest")?;
            let mut stored_digest = [0u8; 32];
            stored_digest.copy_from_slice(stored);
            let stored_digest = Digest32(stored_digest);

            let computed = sha256(body_bytes);
            if computed != stored_digest {
                return Err(refuse(
                    "an entry's digest is not the digest of its bytes",
                    format!(
                        "entry={index}, offset={body_at}, stored={stored_digest}, \
                         computed={computed}"
                    ),
                ));
            }
            let (seq, prev) = if body_bytes.starts_with(RECEIPT_MAGIC) {
                let body = ReceiptBody::decode(body_bytes, body_at).map_err(|cause| {
                    refuse(
                        "a receipt body is malformed",
                        format!("entry={index}, cause=\"{cause}\""),
                    )
                })?;
                let (seq, prev) = (body.seq, body.prev);
                log.receipts.push(Receipt {
                    body,
                    digest: stored_digest,
                });
                log.order.push(Slot::Receipt(log.receipts.len() - 1));
                (seq, prev)
            } else if body_bytes.starts_with(ATTEMPT_MAGIC) {
                let body = AttemptBody::decode(body_bytes, body_at).map_err(|cause| {
                    refuse(
                        "an attempt body is malformed",
                        format!("entry={index}, cause=\"{cause}\""),
                    )
                })?;
                let (seq, prev) = (body.seq, body.prev);
                log.attempts.push(Attempt {
                    body,
                    digest: stored_digest,
                });
                log.order.push(Slot::Attempt(log.attempts.len() - 1));
                (seq, prev)
            } else {
                return Err(refuse(
                    "a frame body is neither a receipt nor an attempt",
                    format!("entry={index}, offset={body_at}"),
                ));
            };
            let expected_prev = if index == 0 {
                Digest32::ZERO
            } else {
                match log.order[index - 1] {
                    Slot::Receipt(i) => log.receipts[i].digest,
                    Slot::Attempt(i) => log.attempts[i].digest,
                }
            };
            if seq != index as u64 {
                return Err(refuse(
                    "an entry's sequence number is not its position",
                    format!("entry={index}, seq={seq}"),
                ));
            }
            if prev != expected_prev {
                return Err(refuse(
                    "an entry does not link to the one before it",
                    format!("entry={index}, prev={prev}, expected_prev={expected_prev}"),
                ));
            }
            pos = digest_at + 32;
        }

        if log.head() != expected_head {
            return Err(refuse(
                "the log's head is not the head the caller holds",
                format!(
                    "entries={}, found_head={}, expected_head={expected_head}",
                    log.order.len(),
                    log.head()
                ),
            ));
        }
        Ok(log)
    }

    /// Writes the log to a new file and returns its head digest, which the
    /// caller must keep to verify it later. Refuses if `path` exists: a log is
    /// never overwritten.
    pub fn write_new(&self, path: &Path) -> Result<Digest32, OmError> {
        let io = |what: &str, e: std::io::Error| {
            refuse(what, format!("path={}, error=\"{e}\"", path.display()))
        };
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| io("cannot create the log file", e))?;
        file.write_all(&self.encode())
            .and_then(|()| file.sync_all())
            .map_err(|e| io("cannot write the log file", e))?;
        Ok(self.head())
    }

    /// Reads a log file and verifies it with [`ReceiptLog::decode_verified`].
    pub fn read_verified(path: &Path, expected_head: Digest32) -> Result<ReceiptLog, OmError> {
        let bytes = fs::read(path).map_err(|e| {
            refuse(
                "cannot read the log file",
                format!("path={}, error=\"{e}\"", path.display()),
            )
        })?;
        ReceiptLog::decode_verified(&bytes, expected_head)
    }
}

/// A log file that is written as the run goes: each entry is appended and
/// synced to disk the moment the engine mints it, so an attempt record is on
/// disk before the call it announces is made. A write that fails stops the
/// run, and for an attempt record the call is not made.
///
/// The file is the same bytes [`ReceiptLog::encode`] gives for the finished
/// log. Nothing is written until the first entry (the header goes out with
/// it), so a run that mints nothing leaves an empty file. The directory entry
/// is not synced; nothing here claims more than the file's own contents.
#[derive(Debug)]
pub struct AuditFile {
    file: File,
    pending: Vec<u8>,
}

impl AuditFile {
    /// Creates a new file at `path`. Refuses if it exists.
    pub fn create(path: &Path) -> Result<AuditFile, OmError> {
        AuditFile::open_new(path, header_bytes())
    }

    /// Creates a new file at `path` that starts with the whole of `prior`,
    /// for a resumed run: the file is then `prior`'s bytes and each new entry.
    pub fn create_continuing(path: &Path, prior: &ReceiptLog) -> Result<AuditFile, OmError> {
        AuditFile::open_new(path, prior.encode())
    }

    fn open_new(path: &Path, start: Vec<u8>) -> Result<AuditFile, OmError> {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| {
                refuse(
                    "cannot create the audit file",
                    format!("path={}, error=\"{e}\"", path.display()),
                )
            })?;
        Ok(AuditFile {
            file,
            pending: start,
        })
    }

    /// Writes to a handle that is already open, positioned where the log
    /// starts (a device, a pipe). The header goes out with the first entry.
    pub fn over(file: File) -> AuditFile {
        AuditFile {
            file,
            pending: header_bytes(),
        }
    }

    /// Appends one frame and syncs it.
    pub(crate) fn append(&mut self, frame: &[u8]) -> Result<(), OmError> {
        self.pending.extend_from_slice(frame);
        let io = |what: &str, e: std::io::Error| refuse(what, format!("error=\"{e}\""));
        self.file
            .write_all(&self.pending)
            .map_err(|e| io("cannot write the audit file", e))?;
        self.file
            .sync_data()
            .map_err(|e| io("cannot sync the audit file", e))?;
        self.pending.clear();
        Ok(())
    }
}
