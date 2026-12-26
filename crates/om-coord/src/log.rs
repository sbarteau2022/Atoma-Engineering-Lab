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
//! torn frame at the end: [`read_journal`] drops it (and says so), and
//! refuses every other fault as [`CoordLog::decode_verified`] does. A closed
//! journal is a log file this module's readers accept as it is.
//!
//! # What a verified log holds
//!
//! `Open` first and only first; `Close` only last, its totals the counts of
//! `Sent` and `Took` entries; every agent named is one the `Open` entry
//! lists (but a `SeatRefused` for want of the agent names one it does not); per agent, the `Sent` sequence numbers run 1, 2, ... without a gap,
//! and so do the `Took` ones; per agent, every `Read` names the same run and
//! reads further than the one before; an `Asked` entry comes right after the
//! `Took` of the proposal it names, from the same agent. `Accept` epochs
//! count 1, 2, ..., its messages are taken in the order accepted, and no
//! read, accept, close or seat entry comes before the last is taken. Seat
//! acts count 1, 2, ...; a `Seat` entry is followed by a `Sent` to its agent. A
//! `Governed` entry is followed by the `Sent` of its nudge, and the nudges
//! not sent for the seat are all governed or all not. What this detects is
//! what the loop log detects: an edit, a truncation or a reordering relative
//! to a head the caller holds.

use om_harness::digest::sha256;
use om_harness::ir::harness_loop::bus::{
    CoordEntryBody, CoordKind, SeatRefusal, COORD_ENTRY_MAGIC,
};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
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

    /// The log file bytes. Every body was encoded when it was minted, so
    /// this cannot fail.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(COORD_LOG_MAGIC);
        out.extend_from_slice(&COORD_LOG_VERSION.to_le_bytes());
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
    /// `torn_tail`, a last frame that is cut short or whose digest is not
    /// its bytes' ends the log there instead of refusing it (a write the
    /// process did not finish); a fault before the last frame is refused.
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
                // Only a fault that reaches the end of the input is a torn
                // write: a whole frame after it means the fault is earlier.
                Err(_) if torn_tail && CoordLog::last_frame_from(bytes, pos) => break,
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

    /// True when the frame at `pos` is the last thing in `bytes`: its
    /// length field is cut short, or its stated end reaches or passes the
    /// end of the input.
    fn last_frame_from(bytes: &[u8], pos: usize) -> bool {
        match bytes.get(pos..pos + 4) {
            None => true,
            Some(l) => {
                let len = u32::from_le_bytes([l[0], l[1], l[2], l[3]]) as usize;
                len > MAX_COORD_ENTRY_BYTES || pos + 4 + len + 32 >= bytes.len()
            }
        }
    }

    /// Writes the log to a new file and returns its head. Refuses if `path`
    /// exists.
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
        Ok(self.head())
    }

    /// The whole entries of a log its coordinator may still be writing, each
    /// checked as [`CoordLog::decode_verified`] checks it; an entry that is
    /// not finished yet is left out. No head is asked for: what was cut off
    /// the end is not seen here. The file is only read.
    pub fn read_so_far(path: &Path) -> Result<CoordLog, OmError> {
        let bytes = fs::read(path).map_err(|e| {
            refuse(
                "cannot read the coordinator log",
                format!("path={}, error=\"{e}\"", path.display()),
            )
        })?;
        if bytes.len() < COORD_LOG_MAGIC.len() + 2 {
            return Ok(CoordLog::default());
        }
        CoordLog::parse(&bytes, true).map(|(log, _)| log)
    }

    /// Reads a log file and verifies it with [`CoordLog::decode_verified`].
    pub fn read_verified(path: &Path, expected_head: Digest32) -> Result<CoordLog, OmError> {
        let bytes = fs::read(path).map_err(|e| {
            refuse(
                "cannot read the coordinator log file",
                format!("path={}, error=\"{e}\"", path.display()),
            )
        })?;
        CoordLog::decode_verified(&bytes, expected_head)
    }
}

/// What [`read_journal`] found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JournalRead {
    /// The whole entries on disk, every check of a log file passed.
    pub log: CoordLog,
    /// The bytes of a torn last frame that were dropped, if any; the file
    /// was cut back to the last whole frame.
    pub torn_bytes: usize,
    /// True when the file held no whole header (the process died while
    /// creating it); it was removed.
    pub no_header: bool,
}

/// The coordinator's chain as it is written: the log file, appended and
/// synced one entry at a time (module text).
#[derive(Debug)]
pub struct Journal {
    path: PathBuf,
    file: File,
    written: usize,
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
    /// Creates the journal at `path` (refused if it exists), writes and
    /// syncs the header and syncs the directory.
    pub fn create(path: &Path) -> Result<Journal, OmError> {
        let io = |what: &str, e: std::io::Error| {
            refuse(what, format!("path={}, error=\"{e}\"", path.display()))
        };
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| io("cannot create the coordinator journal", e))?;
        let mut header = COORD_LOG_MAGIC.to_vec();
        header.extend_from_slice(&COORD_LOG_VERSION.to_le_bytes());
        file.write_all(&header)
            .and_then(|()| file.sync_all())
            .map_err(|e| io("cannot write the coordinator journal's header", e))?;
        sync_dir(path)?;
        Ok(Journal {
            path: path.to_path_buf(),
            file,
            written: 0,
            #[cfg(test)]
            fail_after: None,
        })
    }

    /// Opens a journal [`read_journal`] has read, to append after its
    /// `entries` whole entries.
    pub fn reopen(path: &Path, entries: usize) -> Result<Journal, OmError> {
        let file = OpenOptions::new().append(true).open(path).map_err(|e| {
            refuse(
                "cannot open the coordinator journal to append",
                format!("path={}, error=\"{e}\"", path.display()),
            )
        })?;
        Ok(Journal {
            path: path.to_path_buf(),
            file,
            written: entries,
            #[cfg(test)]
            fail_after: None,
        })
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
    /// journal's).
    pub fn append(&mut self, log: &CoordLog) -> Result<(), OmError> {
        for e in &log.entries()[self.written.min(log.len())..] {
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
        }
        Ok(())
    }
}

/// Reads a journal a process may have died writing: the whole entries,
/// verified as a log file is, with a torn last frame dropped and the file
/// cut back to the last whole frame (synced). A file with no whole header
/// is removed and read as no entry. Every other fault is refused, naming
/// the entry or offset.
pub fn read_journal(path: &Path) -> Result<JournalRead, OmError> {
    let bytes = fs::read(path).map_err(|e| {
        refuse(
            "cannot read the coordinator journal",
            format!("path={}, error=\"{e}\"", path.display()),
        )
    })?;
    let header = COORD_LOG_MAGIC.len() + 2;
    if bytes.len() < header {
        let mut whole = COORD_LOG_MAGIC.to_vec();
        whole.extend_from_slice(&COORD_LOG_VERSION.to_le_bytes());
        if !whole.starts_with(&bytes) {
            return Err(refuse(
                "the input is not a coordinator log",
                format!("path={}, offset=0, len={}", path.display(), bytes.len()),
            ));
        }
        fs::remove_file(path).map_err(|e| {
            refuse(
                "cannot remove a coordinator journal with no whole header",
                format!("path={}, error=\"{e}\"", path.display()),
            )
        })?;
        sync_dir(path)?;
        return Ok(JournalRead {
            log: CoordLog::default(),
            torn_bytes: bytes.len(),
            no_header: true,
        });
    }
    let (log, good) = CoordLog::parse(&bytes, true)?;
    let torn_bytes = bytes.len() - good;
    if torn_bytes > 0 {
        let io = |e: std::io::Error| {
            refuse(
                "cannot cut a torn frame off the coordinator journal",
                format!("path={}, error=\"{e}\"", path.display()),
            )
        };
        let f = OpenOptions::new().write(true).open(path).map_err(io)?;
        f.set_len(good as u64).map_err(io)?;
        f.sync_all().map_err(io)?;
    }
    Ok(JournalRead {
        log,
        torn_bytes,
        no_header: false,
    })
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
                vec![open.clone(), seat, refused(b"a", 2, late)],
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
            let r = read_journal(&path).unwrap();
            assert_eq!((r.log.len(), r.torn_bytes, r.no_header), (i + 1, 0, false));
        }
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
        assert!(r.no_header && r.log.is_empty() && !path.exists());
        // Bytes that are not a header at all are refused.
        fs::write(&path, b"nope").unwrap();
        assert!(read_journal(&path).is_err());
        // Reopened after a torn tail, appending goes on from the last whole
        // entry.
        fs::write(&path, &bytes[..bytes.len() - 3]).unwrap();
        let r = read_journal(&path).unwrap();
        let mut j = Journal::reopen(&path, r.log.len()).unwrap();
        let mut log = r.log;
        log.mint(full.entries()[6].body().kind.clone()).unwrap();
        j.append(&log).unwrap();
        assert_eq!(CoordLog::read_verified(&path, full.head()).unwrap(), full);
        fs::remove_dir_all(&dir).ok();
    }
}
