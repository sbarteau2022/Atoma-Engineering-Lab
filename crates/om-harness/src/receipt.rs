//! Receipts and their chained log.
//!
//! A [`Receipt`] is a [`ReceiptBody`] and its digest in a sealed wrapper. It
//! has private fields and no public constructor. In this crate only the
//! engine mints one (after an executor was asked, or after the engine found
//! there was none), and the only other way to hold one is
//! [`ReceiptLog::decode_verified`], which accepts a log only if every digest
//! matches its bytes, the chain is unbroken, and the last digest is the head
//! the caller supplies.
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
//! # The log file, `om-harness-log` version 1
//!
//! ```text
//! log   = "om-harness-log" (14 bytes)  version:u16 (=1)  frame*
//! frame = body_len:u32 (<= 4096)  body  digest:32
//! ```
//!
//! `body` is `ReceiptBody::encode()` and `digest` is SHA-256 of `body`. The
//! head of a log is the last frame's digest, or 32 zero bytes for a log with
//! no frame. The first receipt has `seq` 0 and `prev` all zero; each later
//! one has the next `seq` and the previous receipt's digest as `prev`.
//!
//! # What this detects, and what it does not
//!
//! There is no secret key. A chain detects an edit, a truncation or a
//! reordering of the log relative to the head digest the caller holds, and
//! nothing more. Whoever can rewrite both the log and the head the caller
//! compares against can build a different log that verifies. The head must be
//! kept somewhere the log's writer cannot reach.

use crate::digest::sha256;
use om_ir::harness::{Digest32, ReceiptBody};
use om_ir::OmError;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

/// First bytes of a log file.
pub const LOG_MAGIC: &[u8; 14] = b"om-harness-log";
/// The log file version this build writes and reads.
pub const LOG_VERSION: u16 = 1;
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
                    "offset={from}, receipt={receipt}, field={field}, needed={n}, available={}",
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
}

impl ReceiptLog {
    pub(crate) fn empty() -> ReceiptLog {
        ReceiptLog {
            receipts: Vec::new(),
        }
    }

    /// Appends a receipt for `body`, filling in `prev` and `seq` from the log
    /// so the chain cannot be built wrong, and returns the new receipt's
    /// index. Only the engine calls this.
    pub(crate) fn mint(&mut self, mut body: ReceiptBody) -> usize {
        body.prev = self.head();
        body.seq = self.receipts.len() as u64;
        let digest = sha256(&body.encode());
        self.receipts.push(Receipt { body, digest });
        self.receipts.len() - 1
    }

    pub fn receipts(&self) -> &[Receipt] {
        &self.receipts
    }

    /// The digest of the last receipt, or all zero for an empty log. The
    /// caller keeps this: it is what a later verification is checked against.
    pub fn head(&self) -> Digest32 {
        self.receipts.last().map_or(Digest32::ZERO, Receipt::digest)
    }

    /// The log file bytes (see the module documentation).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(LOG_MAGIC);
        out.extend_from_slice(&LOG_VERSION.to_le_bytes());
        for receipt in &self.receipts {
            let body = receipt.body.encode();
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(&body);
            out.extend_from_slice(&receipt.digest.0);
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

        let mut receipts: Vec<Receipt> = Vec::new();
        let mut pos = header;
        while pos < bytes.len() {
            let index = receipts.len();
            let frame_at = pos;
            let len_bytes = take_frame(bytes, index, pos, 4, "body length")?;
            let body_len =
                u32::from_le_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]])
                    as usize;
            if body_len > MAX_BODY_BYTES {
                return Err(refuse(
                    "a receipt body is longer than the limit",
                    format!(
                        "offset={frame_at}, receipt={index}, len={body_len}, max={MAX_BODY_BYTES}"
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
                    "a receipt's digest is not the digest of its bytes",
                    format!(
                        "receipt={index}, offset={body_at}, stored={stored_digest}, \
                         computed={computed}"
                    ),
                ));
            }
            let body = ReceiptBody::decode(body_bytes, body_at).map_err(|cause| {
                refuse(
                    "a receipt body is malformed",
                    format!("receipt={index}, cause=\"{cause}\""),
                )
            })?;
            if body.seq != index as u64 {
                return Err(refuse(
                    "a receipt's sequence number is not its position",
                    format!("receipt={index}, seq={}", body.seq),
                ));
            }
            let expected_prev = receipts.last().map_or(Digest32::ZERO, Receipt::digest);
            if body.prev != expected_prev {
                return Err(refuse(
                    "a receipt does not link to the one before it",
                    format!(
                        "receipt={index}, prev={}, expected_prev={expected_prev}",
                        body.prev
                    ),
                ));
            }
            receipts.push(Receipt {
                body,
                digest: stored_digest,
            });
            pos = digest_at + 32;
        }

        let log = ReceiptLog { receipts };
        if log.head() != expected_head {
            return Err(refuse(
                "the log's head is not the head the caller holds",
                format!(
                    "receipts={}, found_head={}, expected_head={expected_head}",
                    log.receipts.len(),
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
