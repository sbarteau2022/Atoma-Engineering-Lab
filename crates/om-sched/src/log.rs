//! Sealed receipts and the chained logs of inputs and decisions.
//!
//! Provenance: written in this repository (2026-12-13, record IR-A-SCHED-01,
//! ONE_MIND.md §4.6). The source
//! (`sbarteau2022/Rust-TS-Tokio-Inference-Engine` at `e2ef7dc524`) kept no
//! record of its inputs or its decisions (audit F9 and F10,
//! `evidence/intake/scheduler/AUDIT.txt`). No source file is carried.
//!
//! The pattern is `om-harness`'s: a receipt is a body and the SHA-256 of the
//! body's canonical encoding in a sealed wrapper, and a log is receipts
//! chained by `prev`. Two logs are kept, one of inputs and one of decisions.
//! Every body carries the digest of the policy it was made under
//! ([`crate::policy::policy_digest`]).
//!
//! # The log file, `om-sched-input-log` and `om-sched-decision-log`, version 1
//!
//! ```text
//! log   = kind (18 bytes input, 21 bytes decision)  version:u16 (=1)  frame*
//! frame = body_len:u32 (<= 268435456)  body  digest:32
//! ```
//!
//! `body` is the body's canonical encoding (see [`crate::record`]) and
//! `digest` is SHA-256 of `body`. The head of a log is the last frame's digest,
//! or 32 zero bytes for a log with no frame. The first receipt has `seq` 0 and
//! `prev` all zero; each later one has the next `seq` and the previous
//! receipt's digest as `prev`.
//!
//! # What this detects, and what it does not
//!
//! There is no secret key. The chain detects an edit, a truncation or a
//! reordering relative to the head digest the caller holds, and nothing more;
//! whoever can rewrite both a log and the head it is compared with can build
//! another log that verifies. The head must be kept where the log's writer
//! cannot reach.
//!
//! # Sealing
//!
//! A [`Receipt`] has private fields and no public constructor. Only the core
//! mints one, and [`Log::decode_verified`] hands back receipts only if their
//! digests, links and head check out. A receipt cannot be edited:
//!
//! ```compile_fail,E0451
//! use om_sched::log::InputReceipt;
//! use om_ir::digest::Digest32;
//! use om_sched::record::InputEvent;
//! fn forge(body: om_sched::log::InputBody, digest: Digest32) -> InputReceipt {
//!     InputReceipt { body, digest }
//! }
//! ```
//!
//! ```compile_fail,E0594
//! use om_sched::log::InputReceipt;
//! fn tamper(receipt: &InputReceipt) {
//!     receipt.body().seq = 7;
//! }
//! ```

use crate::codec::{Reader, Writer};
use crate::record::{
    Decision, InputEvent, DECISION_MAGIC, INPUT_MAGIC, INPUT_VERSION, RECORD_VERSION,
};
use om_ir::digest::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};

/// First bytes of an input log file.
pub const INPUT_LOG_MAGIC: &[u8; 18] = b"om-sched-input-log";
/// First bytes of a decision log file.
pub const DECISION_LOG_MAGIC: &[u8; 21] = b"om-sched-decision-log";
/// The log file version this build writes and reads.
pub const LOG_VERSION: u16 = 1;
/// The longest body a log frame may hold; [`Log::decode_verified`] refuses a
/// longer one. A prompt may be 16 Mi tokens, 64 MiB.
pub const MAX_BODY_BYTES: usize = 1 << 28;

/// SHA-256 of `bytes`.
pub fn sha256(bytes: &[u8]) -> Digest32 {
    Digest32(Sha256::digest(bytes).into())
}

/// A record body: something with a sequence number, a link, a canonical
/// encoding and a decoder. Sealed: only the two bodies of this crate exist.
pub trait Body: Clone + PartialEq + std::fmt::Debug + sealed::Sealed {
    /// What a log of these is called in refusals.
    const NAME: &'static str;
    /// The first bytes of a log file of these.
    const LOG_MAGIC: &'static [u8];
    /// Position in the log, from 0.
    fn seq(&self) -> u64;
    /// The digest of the receipt before this one, zero for the first.
    fn prev(&self) -> Digest32;
    /// The canonical encoding.
    fn encode(&self) -> Vec<u8>;
    /// Reads a body back. `base` is the offset of `bytes[0]` in its stream.
    fn decode(bytes: &[u8], base: usize) -> Result<Self, OmError>;
    #[doc(hidden)]
    fn link(&mut self, seq: u64, prev: Digest32);
}

pub(crate) mod sealed {
    pub trait Sealed {}
}

/// An input, with its place in the chain and the policy it was made under.
#[derive(Clone, Debug, PartialEq)]
pub struct InputBody {
    pub seq: u64,
    pub prev: Digest32,
    pub policy: Digest32,
    pub event: InputEvent,
}

/// A decision, with its place in the chain, the policy and the input that
/// caused it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecisionBody {
    pub seq: u64,
    pub prev: Digest32,
    pub policy: Digest32,
    /// The `seq` of the input receipt this decision answers.
    pub input: u64,
    pub decision: Decision,
}

impl sealed::Sealed for InputBody {}
impl sealed::Sealed for DecisionBody {}

impl Body for InputBody {
    const NAME: &'static str = "input";
    const LOG_MAGIC: &'static [u8] = INPUT_LOG_MAGIC;
    fn seq(&self) -> u64 {
        self.seq
    }
    fn prev(&self) -> Digest32 {
        self.prev
    }
    fn encode(&self) -> Vec<u8> {
        let mut w = Writer::default();
        w.raw(INPUT_MAGIC);
        w.u16(INPUT_VERSION);
        w.u64(self.seq);
        w.digest(&self.prev);
        w.digest(&self.policy);
        self.event.encode_into(&mut w);
        w.0
    }
    fn decode(bytes: &[u8], base: usize) -> Result<Self, OmError> {
        crate::record::refuse_old_input_version(bytes, base)?;
        let mut r = Reader::new(bytes, base);
        r.header(INPUT_MAGIC, INPUT_VERSION, "input")?;
        let seq = r.u64("seq")?;
        let prev = r.digest("prev")?;
        let policy = r.digest("policy")?;
        let event = InputEvent::decode_from(&mut r)?;
        r.finish("input")?;
        Ok(InputBody {
            seq,
            prev,
            policy,
            event,
        })
    }
    fn link(&mut self, seq: u64, prev: Digest32) {
        self.seq = seq;
        self.prev = prev;
    }
}

impl Body for DecisionBody {
    const NAME: &'static str = "decision";
    const LOG_MAGIC: &'static [u8] = DECISION_LOG_MAGIC;
    fn seq(&self) -> u64 {
        self.seq
    }
    fn prev(&self) -> Digest32 {
        self.prev
    }
    fn encode(&self) -> Vec<u8> {
        let mut w = Writer::default();
        w.raw(DECISION_MAGIC);
        w.u16(RECORD_VERSION);
        w.u64(self.seq);
        w.digest(&self.prev);
        w.digest(&self.policy);
        w.u64(self.input);
        self.decision.encode_into(&mut w);
        w.0
    }
    fn decode(bytes: &[u8], base: usize) -> Result<Self, OmError> {
        let mut r = Reader::new(bytes, base);
        r.header(DECISION_MAGIC, RECORD_VERSION, "decision")?;
        let seq = r.u64("seq")?;
        let prev = r.digest("prev")?;
        let policy = r.digest("policy")?;
        let input = r.u64("input")?;
        let decision = Decision::decode_from(&mut r)?;
        r.finish("decision")?;
        Ok(DecisionBody {
            seq,
            prev,
            policy,
            input,
            decision,
        })
    }
    fn link(&mut self, seq: u64, prev: Digest32) {
        self.seq = seq;
        self.prev = prev;
    }
}

/// A receipt: a body and the SHA-256 of its encoding.
#[derive(Clone, Debug, PartialEq)]
pub struct Receipt<B: Body> {
    body: B,
    digest: Digest32,
}

/// A sealed input.
pub type InputReceipt = Receipt<InputBody>;
/// A sealed decision.
pub type DecisionReceipt = Receipt<DecisionBody>;

impl<B: Body> Receipt<B> {
    pub fn body(&self) -> &B {
        &self.body
    }
    /// SHA-256 of the body's canonical encoding.
    pub fn digest(&self) -> Digest32 {
        self.digest
    }
}

/// The running head of one chain: where the next receipt goes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Chain {
    next_seq: u64,
    head: Digest32,
}

impl Chain {
    pub fn new() -> Chain {
        Chain {
            next_seq: 0,
            head: Digest32::ZERO,
        }
    }

    pub fn head(&self) -> Digest32 {
        self.head
    }

    /// Links `body` to the chain and seals it.
    pub fn mint<B: Body>(&mut self, mut body: B) -> Receipt<B> {
        body.link(self.next_seq, self.head);
        let digest = sha256(&body.encode());
        self.next_seq += 1;
        self.head = digest;
        Receipt { body, digest }
    }
}

/// An ordered, chained list of receipts.
///
/// A log being written may give its receipts away as the frames of a file
/// ([`Log::take_frames`]). It goes on from their count and the last digest,
/// and [`Log::whole`] then refuses it by name.
#[derive(Clone, Debug, PartialEq)]
pub struct Log<B: Body> {
    receipts: Vec<Receipt<B>>,
    /// Receipts given away before those in `receipts`.
    taken: usize,
    /// The digest of the last receipt, zero for an empty log.
    head: Digest32,
}

/// The log of inputs.
pub type InputLog = Log<InputBody>;
/// The log of decisions.
pub type DecisionLog = Log<DecisionBody>;

fn log_refuse(name: &str, what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("sched.log: {what} (log={name}, {detail})"))
}

impl<B: Body> Default for Log<B> {
    fn default() -> Self {
        Log::new()
    }
}

impl<B: Body> Log<B> {
    pub fn new() -> Self {
        Log {
            receipts: Vec::new(),
            taken: 0,
            head: Digest32::ZERO,
        }
    }

    /// The receipts held: all of a whole log ([`Log::whole`]).
    pub fn receipts(&self) -> &[Receipt<B>] {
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
            return Err(log_refuse(
                B::NAME,
                "the log gave its first receipts away and is not whole",
                format!("taken={}, held={}", self.taken, self.receipts.len()),
            ));
        }
        Ok(self)
    }

    /// The digest of the last receipt, or zero for an empty log.
    pub fn head(&self) -> Digest32 {
        self.head
    }

    /// Appends a receipt that was minted by a core, refusing one that does not
    /// follow this log's head: a gap, a repeat or another chain.
    pub fn push(&mut self, receipt: Receipt<B>) -> Result<(), OmError> {
        if receipt.body.seq() != self.len() as u64 {
            return Err(log_refuse(
                B::NAME,
                "a receipt does not continue the log",
                format!("seq={}, expected={}", receipt.body.seq(), self.len()),
            ));
        }
        if receipt.body.prev() != self.head() {
            return Err(log_refuse(
                B::NAME,
                "a receipt does not link to the log's head",
                format!(
                    "seq={}, prev={}, head={}",
                    receipt.body.seq(),
                    receipt.body.prev(),
                    self.head()
                ),
            ));
        }
        self.head = receipt.digest;
        self.receipts.push(receipt);
        Ok(())
    }

    /// The log file bytes (see the module documentation): the header, then
    /// every frame. Panics for a log that is not whole ([`Log::whole`]): its
    /// file would lack its beginning.
    pub fn encode(&self) -> Vec<u8> {
        assert_eq!(self.taken, 0, "the log gave receipts away");
        let mut out = Self::encode_header();
        self.put_frames(&mut out);
        out
    }

    /// The file's header alone: what a log written as it grows starts with.
    pub fn encode_header() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(B::LOG_MAGIC);
        out.extend_from_slice(&LOG_VERSION.to_le_bytes());
        out
    }

    /// Gives away the receipts held, as the frames that follow those given
    /// away before them in the file. The header and every such piece in order
    /// are byte for byte what [`Log::encode`] writes of a log that gave
    /// nothing away. The log goes on from its head.
    pub fn take_frames(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        self.put_frames(&mut out);
        self.taken += self.receipts.len();
        self.receipts.clear();
        out
    }

    fn put_frames(&self, out: &mut Vec<u8>) {
        for r in &self.receipts {
            let body = r.body.encode();
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(&body);
            out.extend_from_slice(&r.digest.0);
        }
    }

    /// Reads a log back and accepts it only if the bytes are a well-formed
    /// log, every stored digest is the SHA-256 of its body, every body
    /// decodes, its `seq` is its index, its `prev` is the digest before it,
    /// and the last digest equals `expected_head`.
    pub fn decode_verified(bytes: &[u8], expected_head: Digest32) -> Result<Log<B>, OmError> {
        let magic = B::LOG_MAGIC;
        let header = magic.len() + 2;
        if bytes.len() < header {
            return Err(log_refuse(
                B::NAME,
                "input ends inside the header",
                format!("offset=0, available={}", bytes.len()),
            ));
        }
        if &bytes[..magic.len()] != magic {
            return Err(log_refuse(
                B::NAME,
                "the input is not this kind of log",
                format!("offset=0, expected={}", String::from_utf8_lossy(magic)),
            ));
        }
        let version = u16::from_le_bytes([bytes[magic.len()], bytes[magic.len() + 1]]);
        if version != LOG_VERSION {
            return Err(log_refuse(
                B::NAME,
                "unknown log version",
                format!(
                    "offset={}, version={version}, supported={LOG_VERSION}",
                    magic.len()
                ),
            ));
        }
        let mut receipts: Vec<Receipt<B>> = Vec::new();
        let mut pos = header;
        while pos < bytes.len() {
            let index = receipts.len();
            let frame_at = pos;
            let len_end = pos + 4;
            let Some(len_bytes) = bytes.get(pos..len_end) else {
                return Err(log_refuse(
                    B::NAME,
                    "input ends inside a frame",
                    format!("offset={pos}, receipt={index}, field=body length"),
                ));
            };
            let body_len =
                u32::from_le_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]])
                    as usize;
            if body_len > MAX_BODY_BYTES {
                return Err(log_refuse(
                    B::NAME,
                    "a body is longer than the limit",
                    format!(
                        "offset={frame_at}, receipt={index}, len={body_len}, max={MAX_BODY_BYTES}"
                    ),
                ));
            }
            let body_at = len_end;
            let digest_at = body_at + body_len;
            let end = digest_at + 32;
            let (Some(body_bytes), Some(stored)) =
                (bytes.get(body_at..digest_at), bytes.get(digest_at..end))
            else {
                return Err(log_refuse(
                    B::NAME,
                    "input ends inside a frame",
                    format!(
                        "offset={body_at}, receipt={index}, needed={}, available={}",
                        body_len + 32,
                        bytes.len().saturating_sub(body_at)
                    ),
                ));
            };
            let mut sd = [0u8; 32];
            sd.copy_from_slice(stored);
            let stored_digest = Digest32(sd);
            let computed = sha256(body_bytes);
            if computed != stored_digest {
                return Err(log_refuse(
                    B::NAME,
                    "a receipt's digest is not the digest of its bytes",
                    format!("receipt={index}, offset={body_at}, stored={stored_digest}, computed={computed}"),
                ));
            }
            let body = B::decode(body_bytes, body_at).map_err(|cause| {
                log_refuse(
                    B::NAME,
                    "a receipt body is malformed",
                    format!("receipt={index}, cause=\"{cause}\""),
                )
            })?;
            if body.seq() != index as u64 {
                return Err(log_refuse(
                    B::NAME,
                    "a receipt's sequence number is not its position",
                    format!("receipt={index}, seq={}", body.seq()),
                ));
            }
            let expected_prev = receipts.last().map_or(Digest32::ZERO, |r| r.digest);
            if body.prev() != expected_prev {
                return Err(log_refuse(
                    B::NAME,
                    "a receipt does not link to the one before it",
                    format!(
                        "receipt={index}, prev={}, expected_prev={expected_prev}",
                        body.prev()
                    ),
                ));
            }
            receipts.push(Receipt {
                body,
                digest: stored_digest,
            });
            pos = end;
        }
        let log = Log {
            head: receipts.last().map_or(Digest32::ZERO, |r| r.digest),
            receipts,
            taken: 0,
        };
        if log.head() != expected_head {
            return Err(log_refuse(
                B::NAME,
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
