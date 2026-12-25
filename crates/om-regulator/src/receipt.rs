//! Sealed receipts and their chained log.
//!
//! Provenance: written in this repository (2026-12-13, ONE_MIND.md §3.6). The
//! source (record IR-C-REG-01, audit `evidence/intake/regulator/AUDIT.txt`)
//! had no receipts, verdict, F, modes, replay or drift types; the conviction
//! law it does have is carried in `law.rs`, `fixed.rs`, `observe.rs` and
//! `operator.rs`. No source file is carried.
//!
//! A [`Receipt`] is a [`ReceiptBody`] and its SHA-256 in a sealed wrapper. It
//! has private fields and no public constructor. The only function that makes
//! one from a body is private to the crate and its only caller is the
//! [`crate::Regulator`], which fills `prev` and `seq` from its own chain, so a
//! receipt cannot be built with a forged link. The only other way to hold one
//! is [`RegulatorLog::decode_verified`], which accepts a log only if every
//! digest matches its bytes, the chain is unbroken, and the last digest is the
//! head the caller holds.
//!
//! # Digests, all SHA-256
//!
//! - receipt digest: SHA-256 of `ReceiptBody::encode()`, which starts with
//!   `om-regulator-receipt` and its version;
//! - policy digest: SHA-256 of `Policy::encode()`, which starts with
//!   `om-regulator-policy` and its version. Every receipt body carries it, so
//!   the bases, the weights, the throttle rule and the mode are bound.
//!
//! The digest is computed by streaming the encoding into the hasher: no
//! buffer, no heap.
//!
//! # The log file, `om-regulator-log` version 1
//!
//! ```text
//! log   = "om-regulator-log" (16 bytes)  version:u16 (=1)
//!         policy_len:u16  policy (Policy::encode)  frame*
//! frame = body_len:u32 (<= 2048)  body  digest:32
//! ```
//!
//! `digest` is SHA-256 of `body`. The head of a log is the last frame's
//! digest, or 32 zero bytes for a log with no frame. The first receipt has
//! `seq` 0 and `prev` all zero; each later one has the next `seq` and the
//! previous receipt's digest as `prev`.
//!
//! # What this detects, and what it does not
//!
//! There is no secret key. The chain detects an edit, a removal, a swap, a
//! repeat or a truncation relative to the head digest the caller holds, and
//! nothing more. Whoever can rewrite both the log and the head can build a
//! different log that verifies. The head must be kept where the log's writer
//! cannot reach.

use crate::ir::regulator::{ByteSink, Policy, ReceiptBody, MAX_BODY_BYTES};
use om_ir::digest::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};

/// First bytes of a log file.
pub const LOG_MAGIC: &[u8] = b"om-regulator-log";
/// The log file version this build writes and reads.
pub const LOG_VERSION: u16 = 1;

struct HashSink(Sha256);

impl ByteSink for HashSink {
    fn put(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }
}

/// The digest of a receipt body's canonical encoding. Allocates nothing.
pub fn body_digest(body: &ReceiptBody) -> Digest32 {
    let mut sink = HashSink(Sha256::new());
    body.encode_into(&mut sink);
    Digest32(sink.0.finalize().into())
}

/// The digest of a policy's canonical encoding.
pub fn policy_digest(policy: &Policy) -> Digest32 {
    let mut sink = HashSink(Sha256::new());
    policy.encode_into(&mut sink);
    Digest32(sink.0.finalize().into())
}

fn sha256(bytes: &[u8]) -> Digest32 {
    Digest32(Sha256::digest(bytes).into())
}

/// A receipt: a body and the SHA-256 of its encoding. Only a regulator mints
/// one, and a verified log hands out the ones it holds.
///
/// A struct literal is refused, because the fields are private:
///
/// ```compile_fail,E0451
/// use om_regulator::Receipt;
/// use om_ir::digest::Digest32;
/// use om_regulator::ir::regulator::ReceiptBody;
/// fn forge(body: ReceiptBody, digest: Digest32) -> Receipt {
///     Receipt { body, digest }
/// }
/// ```
///
/// There is no constructor:
///
/// ```compile_fail,E0599
/// use om_regulator::Receipt;
/// use om_ir::digest::Digest32;
/// use om_regulator::ir::regulator::ReceiptBody;
/// fn forge(body: ReceiptBody, digest: Digest32) -> Receipt {
///     Receipt::new(body, digest)
/// }
/// ```
///
/// The sealing function is not public:
///
/// ```compile_fail,E0603
/// use om_regulator::receipt::seal;
/// ```
///
/// The body behind a receipt cannot be edited:
///
/// ```compile_fail,E0594
/// use om_regulator::Receipt;
/// fn retag(receipt: &Receipt) {
///     receipt.body().seq = 7;
/// }
/// ```
#[derive(Clone, Debug, PartialEq)]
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

/// Makes a receipt from a body. Private to the crate: the regulator is its
/// only caller.
pub(crate) fn seal(body: ReceiptBody) -> Receipt {
    let digest = body_digest(&body);
    Receipt { body, digest }
}

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("regulator.log: {what} ({detail})"))
}

/// An ordered, chained list of receipts under one policy. Appending takes a
/// receipt that a regulator minted and checks it extends this chain.
///
/// The list cannot be edited from outside:
///
/// ```compile_fail,E0616
/// use om_regulator::RegulatorLog;
/// fn clear(log: &mut RegulatorLog) {
///     log.receipts.clear();
/// }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct RegulatorLog {
    policy: Policy,
    policy_digest: Digest32,
    receipts: Vec<Receipt>,
    /// Receipts given away before those in `receipts`
    /// ([`RegulatorLog::take_frames`]).
    taken: usize,
    /// The digest of the last receipt, zero for an empty log.
    head: Digest32,
}

impl RegulatorLog {
    /// An empty log for `policy`.
    pub fn new(policy: Policy) -> RegulatorLog {
        RegulatorLog {
            policy_digest: policy_digest(&policy),
            policy,
            receipts: Vec::new(),
            taken: 0,
            head: Digest32::ZERO,
        }
    }

    pub fn policy(&self) -> &Policy {
        &self.policy
    }

    /// The receipts held: all of a whole log ([`RegulatorLog::whole`]).
    pub fn receipts(&self) -> &[Receipt] {
        &self.receipts
    }

    /// Receipts of the chain, those given away included.
    pub fn len(&self) -> usize {
        self.taken + self.receipts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// This log, if it holds every receipt of its chain. Refuses one that
    /// gave receipts away: what is left would read as a run cut short.
    pub fn whole(&self) -> Result<&Self, OmError> {
        if self.taken > 0 {
            return Err(refuse(
                "the log gave its first receipts away and is not whole",
                format!("taken={}, held={}", self.taken, self.receipts.len()),
            ));
        }
        Ok(self)
    }

    /// The digest of the last receipt, or all zero for an empty log. The
    /// caller keeps this: it is what a later verification is checked against.
    pub fn head(&self) -> Digest32 {
        self.head
    }

    /// Appends a receipt. Refuses one that is not the next link of this chain
    /// under this policy.
    pub fn append(&mut self, receipt: Receipt) -> Result<(), OmError> {
        let body = receipt.body();
        if body.policy != self.policy_digest {
            return Err(refuse(
                "the receipt was written under another policy",
                format!(
                    "receipt_policy={}, log_policy={}",
                    body.policy, self.policy_digest
                ),
            ));
        }
        if body.seq != self.len() as u64 {
            return Err(refuse(
                "the receipt's sequence number is not the next one",
                format!("seq={}, expected={}", body.seq, self.len()),
            ));
        }
        if body.prev != self.head() {
            return Err(refuse(
                "the receipt does not link to the head of the log",
                format!("prev={}, head={}", body.prev, self.head()),
            ));
        }
        self.head = receipt.digest;
        self.receipts.push(receipt);
        Ok(())
    }

    /// The log file bytes (see the module documentation): the header, then
    /// every frame. Panics for a log that is not whole
    /// ([`RegulatorLog::whole`]): its file would lack its beginning.
    pub fn encode(&self) -> Vec<u8> {
        assert_eq!(self.taken, 0, "the log gave receipts away");
        let mut out = self.encode_header();
        self.put_frames(&mut out);
        out
    }

    /// The file's header alone (magic, version, policy): what a log written
    /// as it grows starts with.
    pub fn encode_header(&self) -> Vec<u8> {
        let policy = self.policy.encode();
        let mut out = Vec::new();
        out.extend_from_slice(LOG_MAGIC);
        out.extend_from_slice(&LOG_VERSION.to_le_bytes());
        out.extend_from_slice(&(policy.len() as u16).to_le_bytes());
        out.extend_from_slice(&policy);
        out
    }

    /// Gives away the receipts held, as the frames that follow those given
    /// away before them in the file. The header and every such piece in order
    /// are byte for byte what [`RegulatorLog::encode`] writes of a log that
    /// gave nothing away. The log goes on from its head.
    pub fn take_frames(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        self.put_frames(&mut out);
        self.taken += self.receipts.len();
        self.receipts.clear();
        out
    }

    fn put_frames(&self, out: &mut Vec<u8>) {
        for receipt in &self.receipts {
            let body = receipt.body.encode();
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(&body);
            out.extend_from_slice(&receipt.digest.0);
        }
    }

    fn decode_header(bytes: &[u8]) -> Result<(Policy, Digest32, usize), OmError> {
        let magic = LOG_MAGIC.len();
        let fixed = magic + 2 + 2;
        if bytes.len() < fixed {
            return Err(refuse(
                "input ends inside the header",
                format!("offset=0, available={}", bytes.len()),
            ));
        }
        if &bytes[..magic] != LOG_MAGIC {
            return Err(refuse(
                "the input is not a regulator log",
                format!("offset=0, expected={}", String::from_utf8_lossy(LOG_MAGIC)),
            ));
        }
        let version = u16::from_le_bytes([bytes[magic], bytes[magic + 1]]);
        if version != LOG_VERSION {
            return Err(refuse(
                "unknown log version",
                format!("offset={magic}, version={version}, supported={LOG_VERSION}"),
            ));
        }
        let policy_len = u16::from_le_bytes([bytes[magic + 2], bytes[magic + 3]]) as usize;
        let policy_at = fixed;
        let policy_bytes = bytes
            .get(policy_at..policy_at + policy_len)
            .ok_or_else(|| {
                refuse(
                    "input ends inside the policy",
                    format!("offset={policy_at}, needed={policy_len}"),
                )
            })?;
        let policy = Policy::decode(policy_bytes, policy_at)?;
        let want_policy = sha256(policy_bytes);

        Ok((policy, want_policy, policy_at + policy_len))
    }

    fn decode_frames(
        bytes: &[u8],
        start: usize,
        want_policy: Digest32,
    ) -> Result<Vec<Receipt>, OmError> {
        let mut receipts: Vec<Receipt> = Vec::new();
        let mut pos = start;
        while pos < bytes.len() {
            let index = receipts.len();
            let frame_at = pos;
            let take = |from: usize, n: usize, field: &str| -> Result<&[u8], OmError> {
                from.checked_add(n)
                    .and_then(|end| bytes.get(from..end))
                    .ok_or_else(|| {
                        refuse(
                            "input ends inside a frame",
                            format!("offset={from}, receipt={index}, field={field}, needed={n}"),
                        )
                    })
            };
            let len_bytes = take(pos, 4, "body length")?;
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
            let body_bytes = take(body_at, body_len, "body")?;
            let digest_at = body_at + body_len;
            let stored = take(digest_at, 32, "digest")?;
            let mut stored_digest = [0u8; 32];
            stored_digest.copy_from_slice(stored);
            let stored_digest = Digest32(stored_digest);
            let computed = sha256(body_bytes);
            if computed != stored_digest {
                return Err(refuse(
                    "a receipt's digest is not the digest of its bytes",
                    format!("receipt={index}, offset={body_at}, stored={stored_digest}, computed={computed}"),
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
            if body.policy != want_policy {
                return Err(refuse(
                    "a receipt was written under another policy than the header's",
                    format!(
                        "receipt={index}, policy={}, header_policy={want_policy}",
                        body.policy
                    ),
                ));
            }
            receipts.push(Receipt {
                body,
                digest: stored_digest,
            });
            pos = digest_at + 32;
        }

        Ok(receipts)
    }

    /// Reads a log back and accepts it only if all of these hold. Every
    /// refusal names the receipt index (counted from 0) or the byte offset.
    ///
    /// - the bytes are a well-formed log (kind, version, policy, frames, no
    ///   trailing byte);
    /// - every stored digest is the SHA-256 of its body;
    /// - every body decodes, its `seq` is its index, its `prev` is the digest
    ///   of the receipt before it (zero for the first), and its policy digest
    ///   is the digest of the policy in the header;
    /// - the last digest equals `expected_head`.
    ///
    /// The last check is what makes the others mean something: a log rebuilt
    /// to be self-consistent still has a head, and the caller holds the real
    /// one.
    pub fn decode_verified(bytes: &[u8], expected_head: Digest32) -> Result<RegulatorLog, OmError> {
        let (policy, want_policy, pos) = Self::decode_header(bytes)?;
        let receipts = Self::decode_frames(bytes, pos, want_policy)?;
        let log = RegulatorLog {
            policy,
            policy_digest: want_policy,
            head: receipts.last().map_or(Digest32::ZERO, Receipt::digest),
            receipts,
            taken: 0,
        };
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
}
