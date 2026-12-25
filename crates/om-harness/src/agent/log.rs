//! The loop's chained receipts and their log file.
//!
//! Provenance: written in this repository (the agent loop, 2026-12-13,
//! ONE_MIND.md §3.6 and the §11 log), against the 110 rules of
//! `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` (packet P5-03, a read of
//! the loop of `sbarteau2022/PLE-Harness` at `8dc2ff0b39`). The rules are
//! carried as a contract; no code of that loop is carried.
//!
//! A [`LoopReceipt`] is a [`LoopEntryBody`] and its SHA-256 in a sealed
//! wrapper: private fields, no public constructor. The one function that turns
//! a body into a receipt (`LoopLog::mint`) is private to the crate and the
//! loop is its only caller; the other door is [`LoopLog::decode_verified`],
//! which hands back receipts minted elsewhere only if every digest matches its
//! bytes, the chain is unbroken, the entries are in the order a run makes
//! them, and the last digest is the head the caller holds.
//!
//! # The log file, `om-loop-log` version 1
//!
//! ```text
//! log   = "om-loop-log" (11 bytes)  version:u16 (=1)  frame*
//! frame = body_len:u32 (<= 65536)  body  digest:32
//! ```
//!
//! `body` is `LoopEntryBody::encode()` and `digest` is SHA-256 of `body`. The
//! head of a log is the last frame's digest, or 32 zero bytes for a log with
//! no frame. The first entry has `seq` 0 and `prev` all zero.
//!
//! # The order of a run
//!
//! `Open`, then for each turn `1, 2, ...` the entries made while it is in
//! progress (its `Input` and `Intent` entries, and others a plan asks for; see
//! [`LoopLog::decode_verified`]) and then its `Turn` receipt, then at most one
//! `Close`, last. A log without
//! a `Close` is a run that was cut off; it is a log, not a refusal, and
//! [`LoopLog::closed`] says it has no outcome.
//!
//! What this detects: an edit, a truncation or a reordering relative to a
//! head the caller holds, and nothing more. There is no secret key.

use crate::digest::{frame_bytes, sha256};
use crate::ir::harness_loop::{
    Disposition, EntryKind, InputPoint, LoopEntryBody, LoopOutcome, ENTRY_MAGIC,
};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

/// First bytes of a loop log file.
pub const LOOP_LOG_MAGIC: &[u8; 11] = b"om-loop-log";
/// The loop log version this build writes and reads.
pub const LOOP_LOG_VERSION: u16 = 1;
/// The longest entry body a frame may hold.
pub const MAX_ENTRY_BYTES: usize = 65_536;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.loop.log: {what} ({detail})"))
}

/// A receipt of the loop: a body and the SHA-256 of its encoding. Only the
/// loop mints one, and a verified log hands out the ones it holds.
///
/// ```compile_fail,E0451
/// use om_harness::LoopReceipt;
/// use om_ir::digest::Digest32;
/// use om_harness::ir::harness_loop::LoopEntryBody;
/// fn forge(body: LoopEntryBody, digest: Digest32) -> LoopReceipt {
///     LoopReceipt { body, digest }
/// }
/// ```
///
/// There is no constructor:
///
/// ```compile_fail,E0599
/// use om_harness::LoopReceipt;
/// use om_ir::digest::Digest32;
/// use om_harness::ir::harness_loop::LoopEntryBody;
/// fn forge(body: LoopEntryBody, digest: Digest32) -> LoopReceipt {
///     LoopReceipt::new(body, digest)
/// }
/// ```
///
/// What a receipt says cannot be edited behind a reference:
///
/// ```compile_fail,E0594
/// use om_harness::LoopReceipt;
/// use om_harness::ir::harness_loop::LoopOutcome;
/// use om_harness::ir::harness_loop::EntryKind;
/// fn promote(receipt: &LoopReceipt) {
///     receipt.body().seq = 7;
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopReceipt {
    body: LoopEntryBody,
    digest: Digest32,
}

impl LoopReceipt {
    pub fn body(&self) -> &LoopEntryBody {
        &self.body
    }

    /// SHA-256 of the body's canonical encoding.
    pub fn digest(&self) -> Digest32 {
        self.digest
    }

    /// This receipt's frame of the log file, the bytes [`LoopLog::encode`]
    /// writes for it (packet LOOP-WAL).
    pub fn frame(&self) -> Vec<u8> {
        frame_bytes(&self.body.encode(), &self.digest)
    }
}

/// An ordered, chained list of loop receipts. Obtained only from a run of the
/// loop or from [`LoopLog::decode_verified`].
///
/// Appending is not public:
///
/// ```compile_fail,E0624
/// use om_harness::LoopLog;
/// use om_harness::ir::harness_loop::EntryKind;
/// fn append(log: &mut LoopLog, kind: EntryKind) {
///     log.mint(kind);
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopLog {
    entries: Vec<LoopReceipt>,
}

/// The first bytes of a log file: its kind and version, before any frame.
pub fn header_bytes() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(LOOP_LOG_MAGIC);
    out.extend_from_slice(&LOOP_LOG_VERSION.to_le_bytes());
    out
}

fn take_frame<'a>(
    bytes: &'a [u8],
    entry: usize,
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
                    "offset={from}, entry={entry}, field={field}, needed={n}, available={}",
                    bytes.len().saturating_sub(from)
                ),
            )
        })
}

impl LoopLog {
    pub(crate) fn empty() -> LoopLog {
        LoopLog {
            entries: Vec::new(),
        }
    }

    /// Appends a receipt for `kind`, filling in `prev` and `seq` from the log
    /// so the chain cannot be built wrong. Returns the new receipt's index.
    /// Only the loop calls this.
    pub(crate) fn mint(&mut self, kind: EntryKind) -> usize {
        let body = LoopEntryBody {
            prev: self.head(),
            seq: self.entries.len() as u64,
            kind,
        };
        let digest = sha256(&body.encode());
        self.entries.push(LoopReceipt { body, digest });
        self.entries.len() - 1
    }

    /// The first `n` receipts as a log of their own (packet CTX-1b): the
    /// chain as it stood before entry `n` was minted. Refuses an `n` past the
    /// end.
    pub fn prefix(&self, n: usize) -> Result<LoopLog, OmError> {
        if n > self.entries.len() {
            return Err(refuse(
                "a prefix longer than the log",
                format!("n={n}, entries={}", self.entries.len()),
            ));
        }
        Ok(LoopLog {
            entries: self.entries[..n].to_vec(),
        })
    }

    /// The receipts, in chain order.
    pub fn entries(&self) -> &[LoopReceipt] {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The digest of the last entry, or all zero for an empty log. The caller
    /// keeps this: it is what a later verification is checked against.
    pub fn head(&self) -> Digest32 {
        self.entries.last().map_or(Digest32::ZERO, |e| e.digest)
    }

    /// The outcome of the run, if the log ends with a `Close`.
    pub fn closed(&self) -> Option<LoopOutcome> {
        match self.entries.last().map(|e| &e.body.kind) {
            Some(EntryKind::Close { outcome, .. }) => Some(*outcome),
            _ => None,
        }
    }

    /// The log file bytes.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = header_bytes();
        for e in &self.entries {
            out.extend_from_slice(&frame_bytes(&e.body.encode(), &e.digest));
        }
        out
    }

    /// Reads a log back and accepts it only if all of these hold. Every
    /// refusal names the entry index (from 0) or the byte offset.
    ///
    /// - the bytes are a well-formed log (kind, version, frames, no trailing
    ///   byte);
    /// - every stored digest is the SHA-256 of its body;
    /// - every body decodes, its `seq` is its index and its `prev` is the
    ///   digest of the entry before it (zero for the first);
    /// - the entries are in the order of a run: `Open` first and only first,
    ///   nothing after a `Close`, each `Turn` receipt the next turn;
    /// - `Input`, `Intent`, `Attempt`, `Governed`, `Served`, `Sealed`,
    ///   `Reset`, `Archive` and `TextYield` entries belong to the turn in
    ///   progress;
    /// - resets, archive steps, redesigns, user turns and the bus messages
    ///   each way (`Outbox`, `Inbox`) are each numbered from 1 without a gap;
    /// - a `Reset` comes right after its turn's `TurnStart` reading, and a
    ///   `Handed` entry right after the reset of its number, over the entries
    ///   before that reset;
    /// - a `Restated` disposition names the latest reset and is its only
    ///   readback (packet CTX-1b);
    /// - user turn 1 comes right after `Open` and a later one in the turn in
    ///   progress (packet HAR-TURN); a text yield answers the user turn
    ///   received last, once per model turn (packet HAR-YIELD);
    /// - the last digest equals `expected_head`.
    pub fn decode_verified(bytes: &[u8], expected_head: Digest32) -> Result<LoopLog, OmError> {
        let header = LOOP_LOG_MAGIC.len() + 2;
        if bytes.len() < header {
            let (offset, field) = if bytes.len() < LOOP_LOG_MAGIC.len() {
                (0, "kind tag")
            } else {
                (LOOP_LOG_MAGIC.len(), "version")
            };
            return Err(refuse(
                "input ends inside the header",
                format!("offset={offset}, field={field}, available={}", bytes.len()),
            ));
        }
        if &bytes[..LOOP_LOG_MAGIC.len()] != LOOP_LOG_MAGIC {
            return Err(refuse(
                "the input is not a loop log",
                format!(
                    "offset=0, expected={}",
                    String::from_utf8_lossy(LOOP_LOG_MAGIC)
                ),
            ));
        }
        let version =
            u16::from_le_bytes([bytes[LOOP_LOG_MAGIC.len()], bytes[LOOP_LOG_MAGIC.len() + 1]]);
        if version != LOOP_LOG_VERSION {
            return Err(refuse(
                "unknown log version",
                format!(
                    "offset={}, version={version}, supported={LOOP_LOG_VERSION}",
                    LOOP_LOG_MAGIC.len()
                ),
            ));
        }

        let mut log = LoopLog::empty();
        let mut pos = header;
        let mut turn_seen: u32 = 0;
        let mut archives_seen: u32 = 0;
        // Packet CTX-1b: the resets so far, and the latest one read back.
        let mut resets_seen: u32 = 0;
        let mut restated_seen: u32 = 0;
        let mut user_turns_seen: u32 = 0;
        // Packet HAR-YIELD: the model turn of the last text yield entry.
        let mut text_yield_seen: Option<u32> = None;
        // Packet COORD-1: the last redesign and the last bus message each
        // way.
        let mut redesigns_seen: u32 = 0;
        let mut sent_seen: u32 = 0;
        let mut taken_seen: u32 = 0;
        while pos < bytes.len() {
            let index = log.entries.len();
            let frame_at = pos;
            let len_bytes = take_frame(bytes, index, pos, 4, "body length")?;
            let body_len =
                u32::from_le_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]])
                    as usize;
            if body_len > MAX_ENTRY_BYTES {
                return Err(refuse(
                    "an entry body is longer than the limit",
                    format!(
                        "offset={frame_at}, entry={index}, len={body_len}, max={MAX_ENTRY_BYTES}"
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
                        "entry={index}, offset={body_at}, stored={stored_digest}, computed={computed}"
                    ),
                ));
            }
            if !body_bytes.starts_with(ENTRY_MAGIC) {
                return Err(refuse(
                    "a frame body is not a loop entry",
                    format!("entry={index}, offset={body_at}"),
                ));
            }
            let body = LoopEntryBody::decode(body_bytes, body_at).map_err(|cause| {
                refuse(
                    "an entry body is malformed",
                    format!("entry={index}, cause=\"{cause}\""),
                )
            })?;
            let expected_prev = log.head();
            if body.seq != index as u64 {
                return Err(refuse(
                    "an entry's sequence number is not its position",
                    format!("entry={index}, seq={}", body.seq),
                ));
            }
            if body.prev != expected_prev {
                return Err(refuse(
                    "an entry does not link to the one before it",
                    format!(
                        "entry={index}, prev={}, expected_prev={expected_prev}",
                        body.prev
                    ),
                ));
            }
            let place = |what: &str| refuse(what, format!("entry={index}, offset={body_at}"));
            match &body.kind {
                EntryKind::Open { .. } => {
                    if index != 0 {
                        return Err(place("an Open entry that is not the first"));
                    }
                }
                _ if index == 0 => return Err(place("the first entry is not an Open")),
                EntryKind::Input { turn, .. } | EntryKind::Intent { turn, .. } => {
                    if *turn != turn_seen + 1 {
                        return Err(place(
                            "an input or intent that does not belong to the turn in progress",
                        ));
                    }
                }
                EntryKind::Attempt(a) => {
                    if a.turn != turn_seen + 1 {
                        return Err(place(
                            "an attempt record that does not belong to the turn in progress",
                        ));
                    }
                }
                EntryKind::Governed { turn, .. } => {
                    if *turn != turn_seen + 1 {
                        return Err(place(
                            "a governed point that does not belong to the turn in progress",
                        ));
                    }
                }
                EntryKind::Served { turn, .. } | EntryKind::Sealed { turn, .. } => {
                    if *turn != turn_seen + 1 {
                        return Err(place(
                            "a served request id that does not belong to the turn in progress",
                        ));
                    }
                }
                EntryKind::Turn(t) => {
                    if t.turn != turn_seen + 1 {
                        return Err(place("a turn receipt that is not the next turn"));
                    }
                    turn_seen = t.turn;
                    for call in &t.calls {
                        if let Disposition::Restated { reset, .. } = call.disposition {
                            if reset != resets_seen || restated_seen == resets_seen {
                                return Err(place(
                                    "a readback that is not the first readback of the latest reset",
                                ));
                            }
                            restated_seen = reset;
                        }
                    }
                }
                EntryKind::Reset(b) => {
                    if b.turn != turn_seen + 1 {
                        return Err(place(
                            "a reset that does not belong to the turn in progress",
                        ));
                    }
                    if b.number != resets_seen + 1 {
                        return Err(place("a reset that is not the next reset"));
                    }
                    let after_turn_start = matches!(
                        log.entries.last().map(|e| &e.body.kind),
                        Some(EntryKind::Input {
                            turn,
                            point: InputPoint::TurnStart,
                            ..
                        }) if *turn == b.turn
                    );
                    if !after_turn_start {
                        return Err(place(
                            "a reset that does not follow the turn-start reading of its turn",
                        ));
                    }
                    resets_seen = b.number;
                }
                EntryKind::Handed(h) => {
                    let after_its_reset = matches!(
                        log.entries.last().map(|e| &e.body.kind),
                        Some(EntryKind::Reset(b)) if b.number == h.reset
                    );
                    if !after_its_reset {
                        return Err(place(
                            "a handed entry that does not directly follow the reset of its number",
                        ));
                    }
                    if h.entries != index as u64 - 1 {
                        return Err(place(
                            "a handed entry's graph is not of the entries before its reset",
                        ));
                    }
                }
                EntryKind::Archive { turn, index, .. } => {
                    if *turn != turn_seen + 1 {
                        return Err(place(
                            "an archive step that does not belong to the turn in progress",
                        ));
                    }
                    if *index != archives_seen + 1 {
                        return Err(place("an archive step that is not the next archive"));
                    }
                    archives_seen = *index;
                }
                EntryKind::UserTurn(u) => {
                    // Packet HAR-TURN: turn 1 directly after `Open`; every
                    // later one in the turn in progress, numbered in order.
                    let in_place = if u.index == 1 {
                        index == 1
                    } else {
                        u.after_turn == turn_seen + 1
                    };
                    if !in_place || u.index != user_turns_seen + 1 {
                        return Err(place(
                            "a user turn entry that is not the next user turn, or not in its place (turn 1 directly after Open, a later one in the turn in progress)",
                        ));
                    }
                    user_turns_seen = u.index;
                }
                EntryKind::TextYield(y) => {
                    // Packet HAR-YIELD: in the turn in progress, for the
                    // user turn received last, once per model turn.
                    if y.turn != turn_seen + 1
                        || y.user_turn != user_turns_seen
                        || text_yield_seen == Some(y.turn)
                    {
                        return Err(place(
                            "a text yield entry that is not in the turn in progress, does not answer the user turn received last, or is the second of its model turn",
                        ));
                    }
                    text_yield_seen = Some(y.turn);
                }
                // Packet COORD-1: redesigns numbered in order; each
                // direction of the bus counts its messages from 1 without
                // a gap.
                EntryKind::Redesign { number, .. } => {
                    if *number != redesigns_seen + 1 {
                        return Err(place("a redesign that is not the next redesign"));
                    }
                    redesigns_seen = *number;
                }
                EntryKind::Outbox { seq, .. } => {
                    if *seq != sent_seen + 1 {
                        return Err(place("an outbox entry that is not the next sent message"));
                    }
                    sent_seen = *seq;
                }
                EntryKind::Inbox { seq, .. } => {
                    if *seq != taken_seen + 1 {
                        return Err(place("an inbox entry that is not the next taken message"));
                    }
                    taken_seen = *seq;
                }
                EntryKind::Close { .. } => {}
            }
            if matches!(
                log.entries.last().map(|e| &e.body.kind),
                Some(EntryKind::Close { .. })
            ) {
                return Err(place("an entry after the Close"));
            }
            log.entries.push(LoopReceipt {
                body,
                digest: stored_digest,
            });
            pos = digest_at + 32;
        }
        if log.head() != expected_head {
            return Err(refuse(
                "the log's head is not the head the caller holds",
                format!(
                    "entries={}, found_head={}, expected_head={expected_head}",
                    log.entries.len(),
                    log.head()
                ),
            ));
        }
        Ok(log)
    }

    /// Writes the log to a new file and returns its head digest, which the
    /// caller must keep. Refuses if `path` exists.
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

    /// Reads a log file and verifies it with [`LoopLog::decode_verified`].
    /// Anything but a regular file is refused unread, and so is a file longer
    /// than the largest output an executor may keep
    /// ([`crate::MAX_OUTPUT_LIMIT`]).
    pub fn read_verified(path: &Path, expected_head: Digest32) -> Result<LoopLog, OmError> {
        let bytes = crate::files::read(path).map_err(|e| {
            refuse(
                "cannot read the log file",
                format!("path={}, error=\"{e}\"", path.display()),
            )
        })?;
        LoopLog::decode_verified(&bytes, expected_head)
    }
}
