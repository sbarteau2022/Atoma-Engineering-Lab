//! The coordinator's chain: sealed, chained entries and their log file.
//!
//! Provenance: written in this repository 2026-12-22, packet COORD-2, from
//! evidence/review/coord-r22.txt (section 3.4). It mirrors the loop log of
//! `crate::agent::log` (whose framing helpers are private to that module);
//! no source file is carried.
//!
//! A [`CoordReceipt`] is a [`CoordEntryBody`] and the SHA-256 of its
//! encoding, with private fields and no public constructor. The coordinator
//! is the only minter ([`CoordLog::mint`] is private to the crate); the other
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
//! # What a verified log holds
//!
//! `Open` first and only first; `Close` only last, its totals the counts of
//! `Sent` and `Took` entries; every agent named is one the `Open` entry
//! lists; per agent, the `Sent` sequence numbers run 1, 2, ... without a gap,
//! and so do the `Took` ones; per agent, every `Read` names the same run and
//! reads further than the one before; an `Asked` entry comes right after the
//! `Took` of the proposal it names, from the same agent. What this detects is
//! what the loop log detects: an edit, a truncation or a reordering relative
//! to a head the caller holds.

use crate::digest::sha256;
use crate::ir::harness_loop::bus::{CoordEntryBody, CoordKind, COORD_ENTRY_MAGIC};
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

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
        match &body.kind {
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

    pub fn entries(&self) -> &[CoordReceipt] {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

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
        let cases: Vec<(Vec<CoordKind>, &str)> = vec![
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
}
