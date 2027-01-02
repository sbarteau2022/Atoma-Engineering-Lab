//! The coordinator's chain: sealed, chained entries and their log file.
//!
//! Provenance: written in this repository 2026-12-22, packet COORD-2, from
//! evidence/review/coord-r22.txt (section 3.4). It mirrors the loop log of
//! `om_harness::agent::log` (whose framing helpers are private to that module);
//! no source file is carried.
//!
//! A [`CoordReceipt`] is a [`CoordEntryBody`] and the SHA-256 of its
//! encoding, with private fields and no public constructor. The coordinator
//! is the only minter (`CoordLog::mint` is private to the crate); the other
//! door is [`CoordLog::decode_verified`].
//!
//! # The log file, `om-coord-log` version 1
//!
//! ```text
//! log   = "om-coord-log" (12 bytes)  version:u16 (=1)  frame*
//! frame = body_len:u32 (<= 65536)  body  digest:32
//! ```
//!
//! `body` is `CoordEntryBody::encode()` and `digest` its SHA-256. The head is
//! the last frame's digest, or zero for a log with no frame.
//!
//! # The journal (finding H-01/H-03, 2026-12-23)
//!
//! A [`Journal`] is the same file written as the chain grows: the header is
//! written and synced (and the directory synced) when it is created, and
//! each entry's frame is appended and synced as it is minted, before the
//! coordinator acts on it. So the file on disk is always the chain up to the
//! last entry whose effect may have begun, and nothing the coordinator did
//! lives only in memory. A process that dies mid-append leaves at most one
//! torn frame at the end: [`Journal::recover`] keeps its bytes in a file
//! beside the journal, cuts it off and says so. A closed journal is a log
//! file this module's readers accept as it is.
//!
//! A torn end is only what one interrupted append leaves: the start of one
//! frame, a last frame of its stated length whose digest is wrong, or zeros
//! where one frame would be (a power loss can keep a file's new length and
//! lose its bytes), or a last frame whose first bytes are zeros up to a
//! boundary of [`SECTOR`] bytes of the file (a disk writes whole sectors,
//! and one of them may not have reached it). It is refused as damage, and
//! nothing is written, when a whole frame lies further on, and, zeros up to a
//! sector's end aside, when the length is one no entry can have or the rest is
//! a whole frame but for its length (finding COO-1).
//! What this cannot tell from a torn last frame: zeros from an entry's start
//! that swallow it and any number of whole entries after it, up to 64 KiB of
//! them. Only a disk that loses what it said was written leaves that. The
//! bytes cut off are kept, as always, and [`JournalRead::lost_entries`] says
//! when they are more than one entry's worth. A journal cut that far knows
//! less than was sent, and an agent that took the rest is then lost.
//!
//! The writer holds an exclusive lock on the open file until it is dropped or
//! its process dies, and [`Journal::recover`] takes it before it reads
//! (finding COO-2). [`CoordLog::read_so_far`] needs no lock: it only reads.
//!
//! # What a verified log holds
//!
//! `Open` first and only first; `Close` only last, its totals the counts of
//! `Sent` and `Took` entries; every agent named is one the `Open` entry
//! lists (but a `SeatRefused` for want of the agent names one it does not); per agent, the `Sent` sequence numbers run 1, 2, ... without a gap,
//! and so do the `Took` ones; per agent, every `Read` names the same run and
//! reads further than the one before; an `Asked` entry comes right after the
//! `Took` of the proposal it names, from the same agent; a `Lost` entry names
//! an agent once, and after it nothing is read, accepted or taken of that
//! agent, and only the seat sends to it. `Accept` epochs
//! count 1, 2, ..., its messages are taken in the order accepted, and no
//! read, accept, close or seat entry comes before the last is taken. Seat
//! acts count 1, 2, ...; a `Seat` entry is followed by a `Sent` to its agent. A
//! `Governed` entry is followed by the `Sent` of its nudge, and the nudges
//! not sent for the seat are all governed or all not. What this detects is
//! what the loop log detects: an edit, a truncation or a reordering relative
//! to a head the caller holds.

use om_harness::agent::LoopLog;
use om_harness::digest::sha256;
use om_harness::ir::harness_loop::bus::{
    CoordEntryBody, CoordKind, SeatRefusal, COORD_ENTRY_MAGIC,
};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

/// First bytes of a coordinator log file.
pub const COORD_LOG_MAGIC: &[u8; 12] = b"om-coord-log";
/// The coordinator log version this build writes and reads.
pub const COORD_LOG_VERSION: u16 = 1;
/// The longest entry body a frame may hold.
pub const MAX_COORD_ENTRY_BYTES: usize = 65_536;

pub(crate) fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.coord.log: {what} ({detail})"))
}

/// One sealed entry of the coordinator's chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoordReceipt {
    body: CoordEntryBody,
    digest: Digest32,
}

impl CoordReceipt {
    pub fn body(&self) -> &CoordEntryBody {
        &self.body
    }

    /// SHA-256 of the body's canonical encoding.
    pub fn digest(&self) -> Digest32 {
        self.digest
    }
}

/// The coordinator's chain. Obtained only from a coordinator or from
/// [`CoordLog::decode_verified`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CoordLog {
    entries: Vec<CoordReceipt>,
    order: Order,
}

/// The checks a log of entries in the order a coordinator makes them
/// passes, kept as it grows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Order {
    agents: Vec<Vec<u8>>,
    sent: BTreeMap<Vec<u8>, u32>,
    took: BTreeMap<Vec<u8>, u32>,
    reads: BTreeMap<Vec<u8>, (Digest32, u64)>,
    sent_total: u32,
    took_total: u32,
    closed: bool,
    /// Epochs accepted so far, and the messages of the open one not yet
    /// taken (finding H-02).
    epochs: u64,
    pending: std::collections::VecDeque<(Vec<u8>, Digest32)>,
    /// Packet GOV-5: the agent whose nudge a `Governed` entry just decided
    /// (the next entry must be that nudge's `Sent`), and how many nudges
    /// were sent governed and how many not: a chain is one or the other.
    governed: Option<Vec<u8>>,
    nudges: (u32, u32),
    /// Packet EDGE-4: the agent a `Seat` entry just named (the next entry
    /// must be a send to it), and the seat acts named so far.
    seat: Option<Vec<u8>>,
    seat_acts: u32,
    /// The agents named by a `Lost` entry.
    lost: BTreeSet<Vec<u8>>,
}

impl Order {
    fn admit(
        &mut self,
        index: usize,
        body: &CoordEntryBody,
        before: Option<&CoordEntryBody>,
    ) -> Result<(), OmError> {
        let out = |what: &str, detail: String| refuse(what, format!("entry={index}, {detail}"));
        if self.closed {
            return Err(out("an entry follows the close", String::new()));
        }
        let known = |agents: &[Vec<u8>], a: &[u8]| agents.iter().any(|x| x.as_slice() == a);
        let open_epoch = !self.pending.is_empty();
        if open_epoch
            && matches!(
                body.kind,
                CoordKind::Read { .. }
                    | CoordKind::Accept { .. }
                    | CoordKind::Close { .. }
                    | CoordKind::Seat { .. }
                    | CoordKind::SeatRefused { .. }
                    | CoordKind::Lost { .. }
            )
        {
            return Err(out(
                "an entry other than a take, a send or an asked comes inside an epoch",
                format!("left={}", self.pending.len()),
            ));
        }
        if let Some(g) = self.governed.take() {
            match &body.kind {
                CoordKind::Sent {
                    agent, body: 0x11, ..
                } if *agent == g => {}
                _ => {
                    return Err(out(
                        "a governed entry is not followed by the send of its nudge",
                        String::new(),
                    ))
                }
            }
        }
        let after_seat = self.seat.take();
        if let Some(a) = &after_seat {
            match &body.kind {
                CoordKind::Sent { agent, .. } if agent == a => {}
                _ => {
                    return Err(out(
                        "a seat entry is not followed by a send to its agent",
                        String::new(),
                    ))
                }
            }
        }
        let of_a_lost_agent = match &body.kind {
            CoordKind::Read { agent, .. }
            | CoordKind::Took { agent, .. }
            | CoordKind::Governed { agent, .. }
            | CoordKind::Lost { agent, .. } => self.lost.contains(agent),
            CoordKind::Accept { members, .. } => members.iter().any(|(a, _)| self.lost.contains(a)),
            CoordKind::Sent { agent, .. } => after_seat.is_none() && self.lost.contains(agent),
            _ => false,
        };
        if of_a_lost_agent {
            return Err(out(
                "an entry goes on with an agent that is not watched any more",
                String::new(),
            ));
        }
        // A seat's nudge is the person's, not the monitor's: it is counted
        // neither governed nor plain.
        if let (CoordKind::Sent { body: 0x11, .. }, None) = (&body.kind, &after_seat) {
            let governed = matches!(before.map(|b| &b.kind), Some(CoordKind::Governed { .. }));
            if governed {
                self.nudges.0 += 1;
            } else {
                self.nudges.1 += 1;
            }
            if self.nudges.0 > 0 && self.nudges.1 > 0 {
                return Err(out(
                    "a chain sends some nudges governed and some not",
                    format!("governed={}, plain={}", self.nudges.0, self.nudges.1),
                ));
            }
        }
        match &body.kind {
            CoordKind::Seat { agent, seq, .. } | CoordKind::SeatRefused { agent, seq, .. } => {
                // One refused for want of the agent names none the open did.
                let none = matches!(
                    body.kind,
                    CoordKind::SeatRefused {
                        why: SeatRefusal::NoAgent,
                        ..
                    }
                );
                if known(&self.agents, agent) == none {
                    return Err(out(
                        "a seat entry names an agent the open did not, or refuses one it did",
                        String::new(),
                    ));
                }
                if *seq != self.seat_acts + 1 {
                    return Err(out(
                        "a seat entry's act is not the seat's next",
                        format!("seq={seq}, expected={}", self.seat_acts + 1),
                    ));
                }
                self.seat_acts = *seq;
                if matches!(body.kind, CoordKind::Seat { .. }) {
                    self.seat = Some(agent.clone());
                }
            }
            CoordKind::Governed { agent, .. } => {
                if !known(&self.agents, agent) {
                    return Err(out(
                        "a governed entry names an agent the open did not",
                        String::new(),
                    ));
                }
                self.governed = Some(agent.clone());
            }
            CoordKind::Open { agents, .. } => {
                if index != 0 {
                    return Err(out("an open entry that is not the first", String::new()));
                }
                self.agents = agents.clone();
                return Ok(());
            }
            _ if index == 0 => {
                return Err(out("the first entry is not an open entry", String::new()));
            }
            CoordKind::Read {
                agent, run, upto, ..
            } => {
                if !known(&self.agents, agent) {
                    return Err(out("a read names an agent the open did not", String::new()));
                }
                if let Some((r, u)) = self.reads.get(agent) {
                    if r != run || upto <= u {
                        return Err(out(
                            "a read names another run or does not read further",
                            format!("upto={upto}, before={u}"),
                        ));
                    }
                }
                self.reads.insert(agent.clone(), (*run, *upto));
            }
            CoordKind::Sent { agent, seq, .. } | CoordKind::Took { agent, seq, .. } => {
                if !known(&self.agents, agent) {
                    return Err(out(
                        "a message entry names an agent the open did not",
                        String::new(),
                    ));
                }
                let sent = matches!(body.kind, CoordKind::Sent { .. });
                let counts = if sent { &mut self.sent } else { &mut self.took };
                let last = counts.entry(agent.clone()).or_insert(0);
                if *seq != *last + 1 {
                    return Err(out(
                        "a message sequence number is not the next",
                        format!("seq={seq}, expected={}", *last + 1),
                    ));
                }
                *last = *seq;
                if !sent {
                    if let (Some((a, m)), CoordKind::Took { message, .. }) =
                        (self.pending.front(), &body.kind)
                    {
                        if a != agent || m != message {
                            return Err(out(
                                "a take is not the next message its epoch accepted",
                                String::new(),
                            ));
                        }
                        self.pending.pop_front();
                    }
                }
                if sent {
                    self.sent_total += 1;
                } else {
                    self.took_total += 1;
                }
            }
            CoordKind::Asked {
                agent, proposal, ..
            } => match before.map(|b| &b.kind) {
                Some(CoordKind::Took {
                    agent: a,
                    message,
                    body: 0x01,
                    ..
                }) if a == agent && message == proposal => {}
                _ => {
                    return Err(out(
                        "an asked entry does not follow the take of its proposal",
                        String::new(),
                    ))
                }
            },
            CoordKind::Accept { epoch, members } => {
                if *epoch != self.epochs + 1 {
                    return Err(out(
                        "an accept entry's epoch is not the next",
                        format!("epoch={epoch}, expected={}", self.epochs + 1),
                    ));
                }
                if let Some((a, _)) = members.iter().find(|(a, _)| !known(&self.agents, a)) {
                    return Err(out(
                        "an accept entry names an agent the open did not",
                        format!("agent={}", String::from_utf8_lossy(a)),
                    ));
                }
                self.epochs = *epoch;
                self.pending = members.iter().cloned().collect();
            }
            CoordKind::Lost { agent, .. } => {
                if !known(&self.agents, agent) {
                    return Err(out(
                        "a lost entry names an agent the open did not",
                        String::new(),
                    ));
                }
                self.lost.insert(agent.clone());
            }
            CoordKind::Close { sent, took } => {
                if *sent != self.sent_total || *took != self.took_total {
                    return Err(out(
                        "the close's totals are not the counts of the chain",
                        format!(
                            "sent={sent}, took={took}, counted_sent={}, counted_took={}",
                            self.sent_total, self.took_total
                        ),
                    ));
                }
                self.closed = true;
            }
        }
        Ok(())
    }
}

pub(crate) fn header_bytes() -> Vec<u8> {
    let mut out = COORD_LOG_MAGIC.to_vec();
    out.extend_from_slice(&COORD_LOG_VERSION.to_le_bytes());
    out
}

fn frame_bytes(body: &[u8], digest: &Digest32) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 36);
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    out.extend_from_slice(&digest.0);
    out
}

impl CoordLog {
    /// Appends a receipt for `kind`, filling in `prev` and `seq`. Refuses a
    /// body the encoding refuses and an entry out of the order a verified
    /// log holds (module text). Only the coordinator calls this.
    pub(crate) fn mint(&mut self, kind: CoordKind) -> Result<usize, OmError> {
        let body = CoordEntryBody {
            prev: self.head(),
            seq: self.entries.len() as u64,
            kind,
        };
        let bytes = body.encode()?;
        if bytes.len() > MAX_COORD_ENTRY_BYTES {
            return Err(refuse(
                "an entry body is longer than the limit",
                format!("len={}, max={MAX_COORD_ENTRY_BYTES}", bytes.len()),
            ));
        }
        let digest = sha256(&bytes);
        let index = self.entries.len();
        self.order
            .admit(index, &body, self.entries.last().map(|e| &e.body))?;
        self.entries.push(CoordReceipt { body, digest });
        Ok(index)
    }

    /// The log's first `n` entries as a log of their own.
    pub fn beginning(&self, n: usize) -> Result<CoordLog, OmError> {
        let mut log = CoordLog::default();
        for e in self.entries.iter().take(n) {
            log.mint(e.body.kind.clone())?;
        }
        Ok(log)
    }

    pub fn entries(&self) -> &[CoordReceipt] {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The last entry's digest, or zero for a log with no entry.
    pub fn head(&self) -> Digest32 {
        self.entries.last().map_or(Digest32::ZERO, |e| e.digest)
    }

    /// True when the last entry is the close.
    pub fn closed(&self) -> bool {
        matches!(
            self.entries.last().map(|e| &e.body.kind),
            Some(CoordKind::Close { .. })
        )
    }

    /// Why `agent` is not watched any more, when a `Lost` entry says so.
    pub fn lost(&self, agent: &[u8]) -> Option<String> {
        self.entries.iter().find_map(|e| match &e.body.kind {
            CoordKind::Lost { agent: a, why } if a == agent => {
                Some(String::from_utf8_lossy(why).into_owned())
            }
            _ => None,
        })
    }

    /// How many entries of `agent`'s chain the coordinator read, and the
    /// digest of the last one.
    pub fn read_of(&self, agent: &[u8]) -> Option<(u64, Digest32)> {
        self.entries.iter().rev().find_map(|e| match &e.body.kind {
            CoordKind::Read {
                agent: a,
                upto,
                head,
                ..
            } if a == agent => Some((upto.saturating_add(1), *head)),
            _ => None,
        })
    }

    /// Whether what was read of `agent`'s tap goes as the log its run left,
    /// which ends at `head` and is read by `own`: to its end when its done
    /// message was taken, else as a beginning of it. An agent may outlive the
    /// coordinator that watched it.
    pub fn as_its_own<E>(
        &self,
        agent: &[u8],
        tap: &LoopLog,
        head: Digest32,
        own: impl FnOnce() -> Result<LoopLog, E>,
    ) -> Result<bool, E> {
        let done = |e: &CoordReceipt| matches!(&e.body.kind, CoordKind::Took { agent: a, body: 0x02, .. } if a == agent);
        if tap.head() == head || self.entries.iter().any(done) {
            return Ok(tap.head() == head);
        }
        let own = own()?;
        let there = own.entries().get(tap.len() - 1);
        Ok(there.is_some_and(|e| e.digest() == tap.head()))
    }

    /// The log file bytes. Every body was encoded when it was minted, so
    /// this cannot fail.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = header_bytes();
        for e in &self.entries {
            let body = e.body.encode().expect("a minted or verified body encodes");
            out.extend_from_slice(&frame_bytes(&body, &e.digest));
        }
        out
    }

    /// Reads a log back, accepting it only if it is well formed, every
    /// digest is its body's, the chain is unbroken, the entries are in an
    /// order a coordinator makes (module text), and the head is
    /// `expected_head`. Every refusal names the entry or the offset.
    pub fn decode_verified(bytes: &[u8], expected_head: Digest32) -> Result<CoordLog, OmError> {
        let (log, _) = CoordLog::parse(bytes, false)?;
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

    /// The entries of `bytes`, every check of [`CoordLog::decode_verified`]
    /// but the head's, and the length of the whole frames read. With
    /// `torn_tail`, an end that one interrupted append can leave (module
    /// text) ends the log there; every other fault is refused.
    fn parse(bytes: &[u8], torn_tail: bool) -> Result<(CoordLog, usize), OmError> {
        let header = COORD_LOG_MAGIC.len() + 2;
        if bytes.len() < header || &bytes[..COORD_LOG_MAGIC.len()] != COORD_LOG_MAGIC {
            return Err(refuse(
                "the input is not a coordinator log",
                format!("offset=0, len={}", bytes.len()),
            ));
        }
        let version = u16::from_le_bytes([
            bytes[COORD_LOG_MAGIC.len()],
            bytes[COORD_LOG_MAGIC.len() + 1],
        ]);
        if version != COORD_LOG_VERSION {
            return Err(refuse(
                "unknown coordinator log version",
                format!("offset={}, version={version}", COORD_LOG_MAGIC.len()),
            ));
        }
        let mut log = CoordLog::default();
        let mut pos = header;
        while pos < bytes.len() {
            let index = log.entries.len();
            let take = |from: usize, n: usize, field: &str| {
                from.checked_add(n)
                    .and_then(|end| bytes.get(from..end))
                    .ok_or_else(|| {
                        refuse(
                            "input ends inside a frame",
                            format!("offset={from}, entry={index}, field={field}"),
                        )
                    })
            };
            let frame = (|| {
                let len = take(pos, 4, "body length")?;
                let len = u32::from_le_bytes([len[0], len[1], len[2], len[3]]) as usize;
                if len > MAX_COORD_ENTRY_BYTES {
                    return Err(refuse(
                        "an entry body is longer than the limit",
                        format!("offset={pos}, entry={index}, len={len}"),
                    ));
                }
                let body_at = pos + 4;
                let body_bytes = take(body_at, len, "body")?;
                let stored = take(body_at + len, 32, "digest")?;
                let mut digest = [0u8; 32];
                digest.copy_from_slice(stored);
                let digest = Digest32(digest);
                let computed = sha256(body_bytes);
                if computed != digest {
                    return Err(refuse(
                        "an entry's digest is not the digest of its bytes",
                        format!("entry={index}, stored={digest}, computed={computed}"),
                    ));
                }
                Ok((body_at, len, body_bytes, digest))
            })();
            let (body_at, len, body_bytes, digest) = match frame {
                Ok(f) => f,
                Err(_) if torn_tail && torn_end(&bytes[pos..], pos) => break,
                Err(e) if torn_tail => {
                    return Err(refuse(
                        "the log is damaged, not cut short by an unfinished write",
                        format!("entry={index}, offset={pos}, cause=\"{e}\""),
                    ))
                }
                Err(e) => return Err(e),
            };
            if !body_bytes.starts_with(COORD_ENTRY_MAGIC) {
                return Err(refuse(
                    "a frame body is not a coordinator entry",
                    format!("entry={index}, offset={body_at}"),
                ));
            }
            let body = CoordEntryBody::decode(body_bytes).map_err(|cause| {
                refuse(
                    "an entry does not decode",
                    format!("entry={index}, offset={body_at}, cause=\"{cause}\""),
                )
            })?;
            if body.seq != index as u64 || body.prev != log.head() {
                return Err(refuse(
                    "an entry is out of its place in the chain",
                    format!("entry={index}, seq={}, prev={}", body.seq, body.prev),
                ));
            }
            log.order
                .admit(index, &body, log.entries.last().map(|e| &e.body))?;
            log.entries.push(CoordReceipt { body, digest });
            pos = body_at + len + 32;
        }
        Ok((log, pos))
    }

    /// Writes the log to a new file, synced with its folder, and returns its
    /// head. Refuses if `path` exists.
    pub fn write_new(&self, path: &Path) -> Result<Digest32, OmError> {
        let io = |what: &str, e: std::io::Error| {
            refuse(what, format!("path={}, error=\"{e}\"", path.display()))
        };
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| io("cannot create the coordinator log file", e))?;
        file.write_all(&self.encode())
            .and_then(|()| file.sync_all())
            .map_err(|e| io("cannot write the coordinator log file", e))?;
        sync_dir(path)?;
        Ok(self.head())
    }

    /// The whole entries of a log its coordinator may still be writing, each
    /// checked as [`CoordLog::decode_verified`] checks it; an entry that is
    /// not finished yet is left out, and damage is refused. No head is asked for: what was cut off
    /// the end is not seen here. The file is only read.
    pub fn read_so_far(path: &Path) -> Result<CoordLog, OmError> {
        let bytes = fs::read(path).map_err(|e| {
            refuse(
                "cannot read the coordinator log",
                format!("path={}, error=\"{e}\"", path.display()),
            )
        })?;
        if header_bytes().starts_with(&bytes) || torn_header(&bytes) {
            return Ok(CoordLog::default());
        }
        CoordLog::parse(&bytes, true).map(|(log, _)| log)
    }

    /// Reads a log file and verifies it with [`CoordLog::decode_verified`].
    pub fn read_verified(path: &Path, expected_head: Digest32) -> Result<CoordLog, OmError> {
        // A regular file of at most 4 GiB: a pipe here would hold its reader forever.
        let mut bytes = Vec::new();
        let read = om_harness::open_to_read(path, 1 << 32)
            .and_then(|file| file.take(1 << 32).read_to_end(&mut bytes));
        read.map_err(|e| {
            refuse(
                "cannot read the coordinator log file",
                format!("path={}, error=\"{e}\"", path.display()),
            )
        })?;
        CoordLog::decode_verified(&bytes, expected_head)
    }
}

/// The most bytes one append writes.
const MAX_FRAME_BYTES: usize = 4 + MAX_COORD_ENTRY_BYTES + 32;
/// The smallest part of a file a disk writes or does not write as a whole.
const SECTOR: usize = 512;

/// Whether a file of these bytes was cut short while its header was made: it
/// has a length and none of its bytes arrived. No entry can follow a header
/// that was not synced.
fn torn_header(bytes: &[u8]) -> bool {
    bytes.len() <= header_bytes().len() && bytes.iter().all(|b| *b == 0)
}

/// Whether `rest`, the bytes from the first frame that does not verify (at
/// `offset` of the file) to its end, is what one interrupted append can leave
/// (module text).
fn torn_end(rest: &[u8], offset: usize) -> bool {
    let Some(len) = stated_len(rest) else {
        return true;
    };
    // Zeros hold no entry that a cut could lose.
    if rest.len() <= MAX_FRAME_BYTES && rest.iter().all(|b| *b == 0) {
        return true;
    }
    if (1..rest.len()).any(|at| starts_whole_frame(&rest[at..])) {
        return false;
    }
    // The frame's first sectors never reached the disk, and later ones did.
    let zeros = rest.iter().take_while(|b| **b == 0).count();
    if (offset + zeros) / SECTOR > offset / SECTOR && rest.len() <= MAX_FRAME_BYTES {
        return true;
    }
    let whole_but_its_length = rest[4..]
        .split_last_chunk::<32>()
        .is_some_and(|(body, digest)| sha256(body).0 == *digest);
    !whole_but_its_length && len <= MAX_COORD_ENTRY_BYTES && 4 + len + 32 >= rest.len()
}

fn stated_len(frame: &[u8]) -> Option<usize> {
    let len = frame.first_chunk::<4>()?;
    Some(u32::from_le_bytes(*len) as usize)
}

fn starts_whole_frame(bytes: &[u8]) -> bool {
    let Some(len) = stated_len(bytes).filter(|len| *len <= MAX_COORD_ENTRY_BYTES) else {
        return false;
    };
    // The magic first: it spares a digest at nearly every offset.
    bytes[4..].starts_with(COORD_ENTRY_MAGIC)
        && bytes
            .get(4..4 + len + 32)
            .and_then(|b| b.split_last_chunk::<32>())
            .is_some_and(|(body, digest)| sha256(body).0 == *digest)
}

impl JournalRead {
    /// How many whole entries may lie in the bytes cut off, when those are
    /// more than the longest entry of this journal takes: not what one
    /// interrupted append usually leaves.
    pub fn lost_entries(&self) -> Option<usize> {
        let long = |e: &CoordReceipt| 36 + e.body.encode().map_or(0, |b| b.len());
        let sizes = || self.log.entries.iter().map(long);
        let (longest, shortest) = (sizes().max()?, sizes().min()?);
        (self.torn_bytes > longest).then_some(self.torn_bytes / shortest)
    }
}

/// What [`Journal::recover`] found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JournalRead {
    /// The whole entries on disk, every check of a log file passed.
    pub log: CoordLog,
    /// The bytes of a torn end, if any; the file was cut back to the last
    /// whole frame. With `no_header`, the bytes of the header that were there.
    pub torn_bytes: usize,
    /// The new file beside the journal that holds the bytes cut off it.
    pub torn_kept: Option<PathBuf>,
    /// True when the file held no whole header (the process died while
    /// creating it); the header was completed and the journal begins again.
    pub no_header: bool,
}

/// The coordinator's chain as it is written: the log file, appended and
/// synced one entry at a time (module text).
#[derive(Debug)]
pub struct Journal {
    path: PathBuf,
    file: File,
    written: usize,
    /// An append failed: how much of its frame is in the file is not known,
    /// so nothing may follow it.
    failed: bool,
    /// Test seam: the number of appends to do before the next one fails as
    /// a dead process's would (nothing of it reaches the file).
    #[cfg(test)]
    pub(crate) fail_after: Option<std::rc::Rc<std::cell::Cell<u32>>>,
}

fn sync_dir(path: &Path) -> Result<(), OmError> {
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty());
    let dir = dir.unwrap_or_else(|| Path::new("."));
    File::open(dir).and_then(|d| d.sync_all()).map_err(|e| {
        refuse(
            "cannot sync the directory of the coordinator journal",
            format!("dir={}, error=\"{e}\"", dir.display()),
        )
    })
}

impl Journal {
    /// Creates the journal at `path` (refused if it exists), locks it, writes
    /// and syncs the header and syncs the directory.
    pub fn create(path: &Path) -> Result<Journal, OmError> {
        let mut options = OpenOptions::new();
        options.create_new(true);
        let mut journal = Journal::hold(path, &mut options, "cannot create")?;
        journal.begin(0)?;
        Ok(journal)
    }

    /// Takes over a journal whose process may have died writing it: locks it
    /// (refused at once beside a live writer), reads the whole entries,
    /// verified as a log file is, and keeps and cuts off a torn end (module
    /// text). A journal with no whole header is begun again. Every other
    /// fault is refused with nothing written. The file that was locked and
    /// read is the one the returned journal appends to.
    pub fn recover(path: &Path) -> Result<(Journal, JournalRead), OmError> {
        let (journal, read, ()) = Journal::recover_with(path, |_| Ok(()))?;
        Ok((journal, read))
    }

    /// [`Journal::recover`], and what `look` finds beside the whole entries
    /// while the journal is held and not a byte of it is changed yet. An
    /// error of `look` leaves it as it was.
    pub fn recover_with<T>(
        path: &Path,
        look: impl FnOnce(&CoordLog) -> Result<T, OmError>,
    ) -> Result<(Journal, JournalRead, T), OmError> {
        let mut journal = Journal::hold(path, &mut OpenOptions::new(), "cannot open")?;
        let mut bytes = Vec::new();
        journal.file.read_to_end(&mut bytes).map_err(|e| {
            refuse(
                "cannot read the coordinator journal",
                format!("path={}, error=\"{e}\"", path.display()),
            )
        })?;
        let header = header_bytes();
        let cut_short = bytes.len() < header.len() && header.starts_with(&bytes);
        if cut_short || torn_header(&bytes) {
            let found = look(&CoordLog::default())?;
            let mut torn_kept = None;
            if !cut_short {
                torn_kept = Some(keep_torn(path, &bytes)?);
                journal.cut(0)?;
            }
            journal.begin(if cut_short { bytes.len() } else { 0 })?;
            let read = JournalRead {
                log: CoordLog::default(),
                torn_bytes: bytes.len(),
                torn_kept,
                no_header: true,
            };
            return Ok((journal, read, found));
        }
        let (log, good) = CoordLog::parse(&bytes, true)?;
        let found = look(&log)?;
        let torn = &bytes[good..];
        let mut torn_kept = None;
        if !torn.is_empty() {
            torn_kept = Some(keep_torn(path, torn)?);
            journal.cut(good)?;
        }
        journal.written = log.len();
        let read = JournalRead {
            log,
            torn_bytes: torn.len(),
            torn_kept,
            no_header: false,
        };
        Ok((journal, read, found))
    }

    /// Cuts the file back to `len` bytes and syncs it.
    fn cut(&mut self, len: usize) -> Result<(), OmError> {
        self.file
            .set_len(len as u64)
            .and_then(|()| self.file.sync_all())
            .map_err(|e| {
                refuse(
                    "cannot cut a torn frame off the coordinator journal",
                    format!("path={}, error=\"{e}\"", self.path.display()),
                )
            })
    }

    /// Opens the file to read and append, and locks it.
    fn hold(path: &Path, options: &mut OpenOptions, what: &str) -> Result<Journal, OmError> {
        let file = options.read(true).append(true).open(path).map_err(|e| {
            refuse(
                &format!("{what} the coordinator journal"),
                format!("path={}, error=\"{e}\"", path.display()),
            )
        })?;
        file.try_lock().map_err(|e| match e {
            TryLockError::WouldBlock => refuse(
                "the coordinator journal is held by a live coordinator",
                format!("path={}", path.display()),
            ),
            TryLockError::Error(e) => refuse(
                "cannot lock the coordinator journal",
                format!("path={}, error=\"{e}\"", path.display()),
            ),
        })?;
        Ok(Journal {
            path: path.to_path_buf(),
            file,
            written: 0,
            failed: false,
            #[cfg(test)]
            fail_after: None,
        })
    }

    /// Writes the header past its first `there` bytes, and syncs the file and
    /// its folder.
    fn begin(&mut self, there: usize) -> Result<(), OmError> {
        self.file
            .write_all(&header_bytes()[there..])
            .and_then(|()| self.file.sync_all())
            .map_err(|e| {
                refuse(
                    "cannot write the coordinator journal's header",
                    format!("path={}, error=\"{e}\"", self.path.display()),
                )
            })?;
        sync_dir(&self.path)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The entries on disk.
    pub fn written(&self) -> usize {
        self.written
    }

    /// Appends and syncs every entry of `log` past the ones written. The
    /// entries before must be the ones written (the caller's chain is the
    /// journal's). After an append that failed, every further one is refused.
    pub fn append(&mut self, log: &CoordLog) -> Result<(), OmError> {
        if self.failed {
            return Err(refuse(
                "an append to the coordinator journal failed before: it takes no more",
                format!("path={}, entries={}", self.path.display(), self.written),
            ));
        }
        for e in &log.entries()[self.written.min(log.len())..] {
            self.failed = true;
            #[cfg(test)]
            if let Some(left) = &self.fail_after {
                if left.get() == 0 {
                    return Err(refuse(
                        "test: the process died before this entry reached the journal",
                        format!("entry={}", e.body.seq),
                    ));
                }
                left.set(left.get() - 1);
            }
            let body = e.body.encode().expect("a minted body encodes");
            self.file
                .write_all(&frame_bytes(&body, &e.digest))
                .and_then(|()| self.file.sync_data())
                .map_err(|err| {
                    refuse(
                        "cannot append to the coordinator journal",
                        format!(
                            "path={}, entry={}, error=\"{err}\"",
                            self.path.display(),
                            e.body.seq
                        ),
                    )
                })?;
            self.written += 1;
            self.failed = false;
        }
        Ok(())
    }
}

impl Drop for Journal {
    /// Closing the file is not enough: a child process being started in
    /// another thread shares it, and its lock, until it runs its program.
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// Writes the bytes about to be cut off the journal to a new file beside it,
/// synced with its folder, and returns its path.
fn keep_torn(journal: &Path, torn: &[u8]) -> Result<PathBuf, OmError> {
    let mut n = 1u32;
    loop {
        let mut name = journal.as_os_str().to_owned();
        name.push(format!(".torn-{n}"));
        let path = PathBuf::from(name);
        let io = |e: std::io::Error| {
            refuse(
                "cannot keep the torn end of the coordinator journal",
                format!("path={}, error=\"{e}\"", path.display()),
            )
        };
        let opened = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path);
        let mut file = match opened {
            Err(e) if e.kind() == ErrorKind::AlreadyExists && n < u32::MAX => {
                n += 1;
                continue;
            }
            opened => opened.map_err(io)?,
        };
        file.write_all(torn)
            .and_then(|()| file.sync_all())
            .map_err(io)?;
        sync_dir(&path)?;
        return Ok(path);
    }
}

/// [`Journal::recover`] for a caller that only wants what was found: the
/// journal is let go again. Refused beside a live writer; a reader of a live
/// journal uses [`CoordLog::read_so_far`].
pub fn read_journal(path: &Path) -> Result<JournalRead, OmError> {
    Journal::recover(path).map(|(_, read)| read)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(n: u8) -> Digest32 {
        Digest32([n; 32])
    }

    fn sample() -> CoordLog {
        let mut log = CoordLog::default();
        for kind in [
            CoordKind::Open {
                policy: d(1),
                agents: vec![b"a".to_vec(), b"b".to_vec()],
            },
            CoordKind::Read {
                agent: b"a".to_vec(),
                run: d(2),
                upto: 3,
                head: d(3),
            },
            CoordKind::Sent {
                agent: b"a".to_vec(),
                message: d(4),
                body: 0x11,
                seq: 1,
            },
            CoordKind::Took {
                agent: b"a".to_vec(),
                message: d(5),
                body: 0x01,
                seq: 1,
            },
            CoordKind::Asked {
                agent: b"a".to_vec(),
                proposal: d(5),
                request: d(6),
                reply: Some(d(7)),
            },
            CoordKind::Sent {
                agent: b"a".to_vec(),
                message: d(8),
                body: 0x13,
                seq: 2,
            },
            CoordKind::Close { sent: 2, took: 1 },
        ] {
            log.mint(kind).unwrap();
        }
        log
    }

    #[test]
    fn a_log_round_trips_and_every_cut_or_edit_is_refused() {
        let log = sample();
        let bytes = log.encode();
        let back = CoordLog::decode_verified(&bytes, log.head()).unwrap();
        assert_eq!(back, log);
        assert!(back.closed());
        assert!(CoordLog::decode_verified(&bytes, d(9)).is_err());
        // A cut at a frame boundary is a shorter log with another head.
        for cut in COORD_LOG_MAGIC.len() + 2..bytes.len() {
            assert!(CoordLog::decode_verified(&bytes[..cut], log.head()).is_err());
        }
        for at in [20, 60, bytes.len() - 1] {
            let mut edited = bytes.clone();
            edited[at] ^= 1;
            assert!(CoordLog::decode_verified(&edited, log.head()).is_err());
        }
    }

    #[test]
    fn an_order_a_coordinator_never_makes_is_refused() {
        let open = CoordKind::Open {
            policy: d(1),
            agents: vec![b"a".to_vec()],
        };
        let sent = |seq| CoordKind::Sent {
            agent: b"a".to_vec(),
            message: d(4),
            body: 0x11,
            seq,
        };
        let refused = |agent: &[u8], seq, why| CoordKind::SeatRefused {
            agent: agent.to_vec(),
            act: d(7),
            seq,
            why,
        };
        let seat = CoordKind::Seat {
            agent: b"a".to_vec(),
            act: d(7),
            seq: 1,
        };
        let late = SeatRefusal::AgentNotOpen;
        let lost = |agent: &[u8]| CoordKind::lost(agent, "why");
        let cases: Vec<(Vec<CoordKind>, &str)> = vec![
            (
                vec![open.clone(), refused(b"a", 1, SeatRefusal::NoAgent)],
                "refuses one it did",
            ),
            (
                vec![open.clone(), refused(b"z", 1, late)],
                "the open did not",
            ),
            (
                vec![open.clone(), refused(b"a", 2, late)],
                "not the seat's next",
            ),
            // A refused act has its number, and nothing is sent for it.
            (
                vec![open.clone(), refused(b"a", 1, late), seat.clone()],
                "not the seat's next",
            ),
            (
                vec![open.clone(), seat.clone(), refused(b"a", 2, late)],
                "not followed by a send",
            ),
            (vec![sent(1)], "first entry"),
            (vec![open.clone(), open.clone()], "not the first"),
            (vec![open.clone(), sent(2)], "not the next"),
            (
                vec![
                    open.clone(),
                    CoordKind::Sent {
                        agent: b"z".to_vec(),
                        message: d(4),
                        body: 0x11,
                        seq: 1,
                    },
                ],
                "the open did not",
            ),
            (
                vec![open.clone(), sent(1), CoordKind::Close { sent: 2, took: 0 }],
                "totals",
            ),
            (
                vec![open.clone(), CoordKind::Close { sent: 0, took: 0 }, sent(1)],
                "follows the close",
            ),
            // An agent that is lost: known, once, and nothing after it.
            (vec![open.clone(), lost(b"z")], "the open did not"),
            (vec![open.clone(), lost(b"a"), lost(b"a")], "not watched"),
            (vec![open.clone(), lost(b"a"), sent(1)], "not watched"),
            (
                vec![
                    open.clone(),
                    lost(b"a"),
                    CoordKind::Read {
                        agent: b"a".to_vec(),
                        run: d(2),
                        upto: 3,
                        head: d(3),
                    },
                ],
                "not watched",
            ),
            (
                vec![
                    open.clone(),
                    lost(b"a"),
                    CoordKind::Accept {
                        epoch: 1,
                        members: vec![(b"a".to_vec(), d(5))],
                    },
                ],
                "not watched",
            ),
            (
                vec![open.clone(), seat.clone(), lost(b"a")],
                "not followed by a send",
            ),
            (
                vec![
                    open.clone(),
                    CoordKind::Accept {
                        epoch: 1,
                        members: vec![(b"a".to_vec(), d(5))],
                    },
                    lost(b"a"),
                ],
                "epoch",
            ),
            (
                vec![
                    open.clone(),
                    CoordKind::Asked {
                        agent: b"a".to_vec(),
                        proposal: d(5),
                        request: d(6),
                        reply: None,
                    },
                ],
                "asked entry",
            ),
            (
                vec![
                    open.clone(),
                    CoordKind::Read {
                        agent: b"a".to_vec(),
                        run: d(2),
                        upto: 3,
                        head: d(3),
                    },
                    CoordKind::Read {
                        agent: b"a".to_vec(),
                        run: d(2),
                        upto: 3,
                        head: d(3),
                    },
                ],
                "read further",
            ),
        ];
        for (kinds, words) in cases {
            // The minter refuses the last entry ...
            let mut log = CoordLog::default();
            let last = kinds.len() - 1;
            for (i, k) in kinds.iter().enumerate() {
                let minted = log.mint(k.clone());
                if i < last {
                    minted.unwrap();
                } else {
                    let e = minted.unwrap_err().to_string();
                    assert!(e.contains(words), "{e}");
                }
            }
            // ... and the reader refuses the same chain built by hand.
            let mut bytes = COORD_LOG_MAGIC.to_vec();
            bytes.extend_from_slice(&COORD_LOG_VERSION.to_le_bytes());
            let mut head = Digest32::ZERO;
            for (i, kind) in kinds.into_iter().enumerate() {
                let body = CoordEntryBody {
                    prev: head,
                    seq: i as u64,
                    kind,
                }
                .encode()
                .unwrap();
                head = sha256(&body);
                bytes.extend_from_slice(&frame_bytes(&body, &head));
            }
            let e = CoordLog::decode_verified(&bytes, head)
                .unwrap_err()
                .to_string();
            assert!(e.contains(words), "{e}");
        }
    }

    #[test]
    fn a_log_file_is_written_once_and_read_back() {
        let dir = std::env::temp_dir().join(format!("om-coord-log-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("coord.log");
        let _ = fs::remove_file(&path);
        let log = sample();
        let head = log.write_new(&path).unwrap();
        assert!(log.write_new(&path).is_err());
        assert_eq!(CoordLog::read_verified(&path, head).unwrap(), log);
        fs::remove_dir_all(&dir).ok();
    }
    /// What a reader beside the coordinator sees is every whole entry and
    /// nothing of one that is being written, and it changes no byte.
    #[test]
    fn a_log_that_is_being_written_is_read_so_far() {
        let d = std::env::temp_dir().join(format!("om-coord-so-far-{}", std::process::id()));
        fs::create_dir_all(&d).unwrap();
        let path = d.join("coord.log");
        assert!(CoordLog::read_so_far(&path).is_err());
        let log = sample();
        let bytes = log.encode();
        let mut seen = Vec::new();
        for cut in 0..=bytes.len() {
            fs::write(&path, &bytes[..cut]).unwrap();
            let got = CoordLog::read_so_far(&path).unwrap();
            assert_eq!(got.entries(), &log.entries()[..got.len()]);
            assert_eq!(fs::read(&path).unwrap(), &bytes[..cut]);
            seen.push(got.len());
        }
        assert!(seen.is_sorted() && seen.last() == Some(&log.len()));
        let mut edited = bytes.clone();
        edited[60] ^= 1;
        fs::write(&path, &edited).unwrap();
        assert!(CoordLog::read_so_far(&path).is_err());
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn a_journal_holds_each_entry_as_it_is_minted_and_drops_only_a_torn_tail() {
        let dir = std::env::temp_dir().join(format!("om-coord-journal-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("coord.log");
        let full = sample();
        let mut log = CoordLog::default();
        let mut j = Journal::create(&path).unwrap();
        assert!(Journal::create(&path).is_err());
        for (i, e) in full.entries().iter().enumerate() {
            log.mint(e.body().kind.clone()).unwrap();
            j.append(&log).unwrap();
            // On disk after each append: exactly the entries so far.
            assert_eq!(CoordLog::read_so_far(&path).unwrap().len(), i + 1);
        }
        drop(j);
        let r = read_journal(&path).unwrap();
        assert_eq!((r.log.len(), r.torn_bytes, r.no_header), (7, 0, false));
        assert_eq!(r.torn_kept, None);
        // A closed journal is a log file.
        assert_eq!(CoordLog::read_verified(&path, full.head()).unwrap(), full);
        let bytes = fs::read(&path).unwrap();
        // Every cut inside the last frame is a torn tail: dropped, the file
        // cut back, the six entries before kept.
        let six = full.entries()[5].digest();
        let last_start = CoordLog::decode_verified(&bytes, full.head())
            .map(|_| {
                let mut l = CoordLog::default();
                for e in &full.entries()[..6] {
                    l.mint(e.body().kind.clone()).unwrap();
                }
                l.encode().len()
            })
            .unwrap();
        for cut in last_start + 1..bytes.len() {
            fs::write(&path, &bytes[..cut]).unwrap();
            let r = read_journal(&path).unwrap();
            assert_eq!((r.log.len(), r.log.head()), (6, six), "cut={cut}");
            assert_eq!(r.torn_bytes, cut - last_start);
            assert_eq!(fs::read(&path).unwrap().len(), last_start);
        }
        // A last frame of whole length whose digest is wrong is torn too.
        let mut bad = bytes.clone();
        let n = bad.len();
        bad[n - 1] ^= 1;
        fs::write(&path, &bad).unwrap();
        assert_eq!(read_journal(&path).unwrap().log.len(), 6);
        // A fault before the last frame is refused, not dropped.
        let mut bad = bytes.clone();
        bad[20] ^= 1;
        fs::write(&path, &bad).unwrap();
        let e = read_journal(&path).unwrap_err().to_string();
        assert!(e.contains("entry=0"), "{e}");
        // A header cut short: the process died creating the file.
        fs::write(&path, &bytes[..5]).unwrap();
        let r = read_journal(&path).unwrap();
        assert!(r.no_header && r.log.is_empty());
        assert_eq!(fs::read(&path).unwrap(), header_bytes());
        // Bytes that are not a header at all are refused.
        fs::write(&path, b"nope").unwrap();
        assert!(read_journal(&path).is_err());
        // Reopened after a torn tail, appending goes on from the last whole
        // entry.
        fs::write(&path, &bytes[..bytes.len() - 3]).unwrap();
        let (mut j, r) = Journal::recover(&path).unwrap();
        let mut log = r.log;
        log.mint(full.entries()[6].body().kind.clone()).unwrap();
        j.append(&log).unwrap();
        assert_eq!(CoordLog::read_verified(&path, full.head()).unwrap(), full);
        fs::remove_dir_all(&dir).ok();
    }

    /// An empty folder of its own, and the path of a journal in it.
    fn place(tag: &str) -> (PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("om-coord-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("coord.log");
        (dir, path)
    }

    /// Where each frame of a whole log begins, and where the last one ends.
    fn frame_starts(bytes: &[u8]) -> Vec<usize> {
        let mut starts = vec![header_bytes().len()];
        while *starts.last().unwrap() < bytes.len() {
            let at = *starts.last().unwrap();
            starts.push(at + 4 + stated_len(&bytes[at..]).unwrap() + 32);
        }
        starts
    }

    /// Both doors refuse the file at `path`, and no byte and no file changes.
    fn refused_untouched(path: &Path, bytes: &[u8], what: &str) {
        fs::write(path, bytes).unwrap();
        assert!(read_journal(path).is_err(), "{what}");
        assert!(CoordLog::read_so_far(path).is_err(), "{what}");
        assert_eq!(fs::read(path).unwrap(), bytes, "{what}");
        assert_eq!(
            fs::read_dir(path.parent().unwrap()).unwrap().count(),
            1,
            "{what}"
        );
    }

    #[test]
    fn a_damaged_length_is_refused_and_nothing_is_cut() {
        let (dir, path) = place("length");
        let log = sample();
        let bytes = log.encode();
        let starts = frame_starts(&bytes);
        assert_eq!(starts.len(), log.len() + 1);
        let mut edits = 0;
        // The last whole frame too: whole but for its length.
        for (i, at) in starts[..log.len()].iter().enumerate() {
            for b in 0..4 {
                for x in [1u8, 0x10, 0x80] {
                    let mut bad = bytes.clone();
                    bad[at + b] ^= x;
                    refused_untouched(&path, &bad, &format!("frame={i}, byte={b}, xor={x}"));
                    edits += 1;
                }
            }
        }
        assert_eq!(edits, 12 * log.len());
        // A length no entry can have, with nothing whole after it.
        let mut bad = bytes[..starts[6]].to_vec();
        bad.extend_from_slice(&(MAX_COORD_ENTRY_BYTES as u32 + 1).to_le_bytes());
        refused_untouched(&path, &bad, "too long");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_journal_cut_at_any_byte_recovers_and_keeps_what_was_cut() {
        use std::os::unix::fs::PermissionsExt;
        let (dir, path) = place("cuts");
        let log = sample();
        let bytes = log.encode();
        let starts = frame_starts(&bytes);
        let mut kept = 0;
        for cut in 0..=bytes.len() {
            fs::write(&path, &bytes[..cut]).unwrap();
            let r = read_journal(&path).unwrap();
            let whole = starts.iter().filter(|s| **s <= cut).count().max(1) - 1;
            assert_eq!(r.log.entries(), &log.entries()[..whole], "cut={cut}");
            let end = starts[whole];
            assert_eq!(fs::read(&path).unwrap(), &bytes[..end], "cut={cut}");
            if cut > end {
                // Each in a file of its own: none is written over.
                kept += 1;
                let at = r.torn_kept.unwrap();
                assert_eq!(at, dir.join(format!("coord.log.torn-{kept}")));
                assert_eq!(fs::read(&at).unwrap(), &bytes[end..cut]);
                let mode = fs::metadata(&at).unwrap().permissions().mode();
                assert_eq!(mode & 0o777, 0o600);
            } else {
                assert_eq!(r.torn_kept, None);
            }
        }
        assert_eq!(kept, bytes.len() - starts[0] - log.len());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn zeros_of_at_most_one_append_are_a_torn_end() {
        let (dir, path) = place("zeros");
        let log = sample();
        let bytes = log.encode();
        for n in [1, 4, 36, 37, 500, MAX_FRAME_BYTES] {
            fs::write(&path, [&bytes[..], &vec![0; n]].concat()).unwrap();
            assert_eq!(CoordLog::read_so_far(&path).unwrap(), log);
            let r = read_journal(&path).unwrap();
            assert_eq!((r.log.len(), r.torn_bytes), (log.len(), n));
            assert_eq!(fs::read(&path).unwrap(), bytes);
            fs::remove_file(r.torn_kept.unwrap()).unwrap();
        }
        let more = [&bytes[..], &vec![0; MAX_FRAME_BYTES + 1]].concat();
        refused_untouched(&path, &more, "more zeros than one append writes");
        fs::remove_dir_all(dir).unwrap();
    }

    /// Review 1, finding 5: the first sectors of the last frame never reached
    /// the disk and the later ones did.
    /// Finding 4 of review 2: a hole over several synced entries is cut like
    /// a torn frame, and is told from one by its length.
    #[test]
    fn a_cut_of_more_than_the_longest_entry_is_counted() {
        let log = sample();
        let long = |e: &CoordReceipt| 36 + e.body.encode().unwrap().len();
        let sizes = log.entries.iter().map(long);
        let (most, least) = (sizes.clone().max().unwrap(), sizes.min().unwrap());
        for (torn_bytes, want) in [
            (0, None),
            (most, None),
            (most + 1, Some((most + 1) / least)),
            (10 * most, Some(10 * most / least)),
        ] {
            let read = JournalRead {
                log: log.clone(),
                torn_bytes,
                torn_kept: None,
                no_header: false,
            };
            assert_eq!(read.lost_entries(), want);
        }
    }

    #[test]
    fn a_hole_from_the_last_frames_start_to_a_sectors_end_is_a_torn_end() {
        let (dir, path) = place("hole");
        // Entries of about 5 and 1 sectors, with ends anywhere in one.
        let mut log = CoordLog::default();
        log.mint(CoordKind::Open {
            policy: d(1),
            agents: vec![b"a".to_vec(), b"b".to_vec()],
        })
        .unwrap();
        let mut taken = 0;
        for epoch in 1..=6u64 {
            let count = 1 + epoch as u32 * 9 % 40;
            let members = vec![(b"a".to_vec(), d(epoch as u8)); count as usize];
            log.mint(CoordKind::Accept { epoch, members }).unwrap();
            for seq in taken..taken + count {
                log.mint(CoordKind::Took {
                    agent: b"a".to_vec(),
                    message: d(epoch as u8),
                    body: 0x01,
                    seq: seq + 1,
                })
                .unwrap();
            }
            taken += count;
        }
        let bytes = log.encode();
        let starts = frame_starts(&bytes);
        let (mut torn, mut refused) = (0, 0);
        for (i, at) in starts.iter().enumerate() {
            let Some(&end) = starts.get(i + 1) else { break };
            for hole in (at + 1..end).step_by(29).chain(
                (at / SECTOR + 1..)
                    .map(|n| n * SECTOR)
                    .take_while(|h| *h < end),
            ) {
                let mut bad = bytes[..end].to_vec();
                bad[*at..hole].fill(0);
                let zeros = bad[*at..].iter().take_while(|b| **b == 0).count();
                let what = format!("frame={i}, at={at}, hole={hole}, end={end}");
                if (at + zeros) / SECTOR == at / SECTOR && at + zeros < end {
                    refused_untouched(&path, &bad, &what);
                    refused += 1;
                } else {
                    fs::write(&path, &bad).unwrap();
                    let r = read_journal(&path).unwrap();
                    assert_eq!(r.log.entries(), &log.entries()[..i], "{what}");
                    assert_eq!(fs::read(&path).unwrap(), &bytes[..*at], "{what}");
                    let kept = r.torn_kept.unwrap();
                    assert_eq!(fs::read(&kept).unwrap(), &bad[*at..], "{what}");
                    fs::remove_file(kept).unwrap();
                    torn += 1;
                }
                // The same hole with a whole frame after it is damage.
                if let Some(&later) = starts.get(i + 2) {
                    let mut bad = bytes[..later].to_vec();
                    bad[*at..hole].fill(0);
                    refused_untouched(&path, &bad, &what);
                }
            }
        }
        assert!(torn > 20 && refused > 50, "{torn} {refused}");
        // A header with a length and none of its bytes.
        for n in 1..=header_bytes().len() {
            fs::write(&path, vec![0; n]).unwrap();
            assert!(CoordLog::read_so_far(&path).unwrap().is_empty());
            let r = read_journal(&path).unwrap();
            assert!(r.no_header && r.torn_bytes == n);
            assert_eq!(fs::read(r.torn_kept.unwrap()).unwrap(), vec![0; n]);
            assert_eq!(fs::read(&path).unwrap(), header_bytes());
            fs::remove_dir_all(&dir).unwrap();
            fs::create_dir_all(&dir).unwrap();
        }
        refused_untouched(&path, &[0; 15], "more than a header");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_live_journal_is_held_and_a_header_is_completed_on_the_same_file() {
        let (dir, path) = place("held");
        let log = sample();
        fs::write(&path, &header_bytes()[..5]).unwrap();
        let (mut j, r) = Journal::recover(&path).unwrap();
        assert!(r.no_header);
        j.append(&log).unwrap();
        let bytes = fs::read(&path).unwrap();
        assert_eq!(bytes, log.encode());
        let e = Journal::recover(&path).unwrap_err().to_string();
        assert!(
            e.contains("live coordinator") && e.contains("coord.log"),
            "{e}"
        );
        assert_eq!(fs::read(&path).unwrap(), bytes);
        assert_eq!(CoordLog::read_so_far(&path).unwrap(), log);
        drop(j);
        assert_eq!(Journal::recover(&path).unwrap().1.log, log);
        fs::remove_dir_all(dir).unwrap();
    }

    const HOLD: &str = "OM_COORD_TEST_HOLD_JOURNAL";

    /// Not a check of its own: the other process of the test below, which
    /// runs it with the journal's path. It holds the journal, a frame half
    /// written, until it is killed or its parent is gone.
    #[test]
    fn hold_a_journal_for_another_process() {
        let Some(path) = std::env::var_os(HOLD) else {
            return;
        };
        let mut j = Journal::create(Path::new(&path)).unwrap();
        j.append(&sample()).unwrap();
        j.file.write_all(&[9, 0, 0, 0, 1, 2]).unwrap();
        println!("\nheld");
        let _ = std::io::stdin().read(&mut [0]);
    }

    #[test]
    fn a_journal_held_by_another_process_is_refused_until_that_process_is_killed() {
        use std::io::BufRead;
        use std::process::{Command, Stdio};
        let (dir, path) = place("two");
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "--nocapture"])
            .arg("log::tests::hold_a_journal_for_another_process")
            .env(HOLD, &path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut lines = std::io::BufReader::new(child.stdout.take().unwrap()).lines();
        assert!(lines.any(|l| l.unwrap() == "held"));
        let bytes = fs::read(&path).unwrap();
        let e = Journal::recover(&path).unwrap_err().to_string();
        assert!(e.contains("live coordinator"), "{e}");
        assert!(Journal::create(&path).is_err());
        assert_eq!(CoordLog::read_so_far(&path).unwrap(), sample());
        assert_eq!(fs::read(&path).unwrap(), bytes);
        // SIGKILL: nothing of the child's own runs after it.
        child.kill().unwrap();
        child.wait().unwrap();
        let (_, r) = Journal::recover(&path).unwrap();
        assert_eq!((r.log, r.torn_bytes), (sample(), 6));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_failed_append_closes_the_journal_for_good() {
        let (dir, path) = place("failed");
        let full = sample();
        let mut log = CoordLog::default();
        let mut j = Journal::create(&path).unwrap();
        log.mint(full.entries()[0].body().kind.clone()).unwrap();
        j.append(&log).unwrap();
        let bytes = fs::read(&path).unwrap();
        log.mint(full.entries()[1].body().kind.clone()).unwrap();
        // A file open only to read takes no write.
        let good = std::mem::replace(&mut j.file, File::open(&path).unwrap());
        let e = j.append(&log).unwrap_err().to_string();
        assert!(e.contains("cannot append"), "{e}");
        // The file could be written again; the journal does not.
        j.file = good;
        for _ in 0..2 {
            let e = j.append(&log).unwrap_err().to_string();
            assert!(e.contains("takes no more"), "{e}");
        }
        assert_eq!((fs::read(&path).unwrap(), j.written()), (bytes, 1));
        fs::remove_dir_all(dir).unwrap();
    }
}
