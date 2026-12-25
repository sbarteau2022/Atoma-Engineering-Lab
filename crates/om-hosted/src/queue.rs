//! The write path: the orchestrator's queue of library entries, a chained
//! file in the run folder that every send goes out from.
//!
//! Provenance: written in this repository (2026-12-20, packet LIB-H) for the
//! rules of step 5 of the R22 card `evidence/review/harness-r22.txt` section
//! 14a. No source file is carried.
//!
//! # The rules, and where each is held
//!
//! | rule (14a) | held by |
//! |---|---|
//! | only public-source research, with source, date read and receipt digest | [`ResearchEntry::new`] (the type and its screen) |
//! | a queued, chained record in the run folder first, sent from there | [`Queue::enqueue`] writes the record before anything is sent; [`Queue::send`] reads only the queue |
//! | what was sent can be shown | the exact body of every send is kept as `sent/<hex>.body`, named by its digest in the `sent` record |
//! | a failed send is retried, not lost | a `failed` record leaves the entry pending; the next [`Queue::send`] tries it again |
//! | checked against the library first, never submitted twice | the point id is a function of (source, text); `send` reads that id first and records `present` without writing when it is there; `enqueue` refuses an entry already in the queue |
//! | a changed source supersedes its old entry by reference | `send` lists every point of the same source and sends the new one with `supersedes` naming them; the old points are not touched |
//! | only the orchestrator writes | `enqueue` refuses any other role; `send` refuses a queue holding a record of another role |
//! | TLS only | [`crate::endpoint::Endpoint::parse`] |
//!
//! The role is what the caller declares (`--role`); nothing on this machine
//! authenticates it. A subagent's own run is given no library key by the
//! orchestrator: that, not this flag, is what keeps it from writing.
//!
//! # The file
//!
//! `DIR/queue.bin`: records, each as u32 LE length and bytes.
//!
//! ```text
//! record = "omwq" version:u16 (=1) seq:u64 prev:digest kind:u8 body
//! kind   = 0x01 queued  role:u8 (0x01 orchestrator, 0x02 agent) entry:len u32 + ResearchEntry::encode
//!        | 0x02 sent    entry:digest point:16 body:digest n:u32 supersedes:16*n
//!        | 0x03 present entry:digest point:16
//!        | 0x04 failed  entry:digest status:u16 (0 when no answer came)
//! ```
//!
//! `entry` in records 2 to 4 is the queued entry's content digest. A record's
//! digest is the SHA-256 of its bytes; `prev` is the digest of the one before
//! (zero for the first) and `seq` counts from 0. [`Queue::open`] checks the
//! whole chain and refuses a file whose chain breaks, naming the record; a
//! record of another version is refused naming both. A failed send records no
//! words (they are printed to standard error, scrubbed of the key), only the
//! status, so no server text and no key can enter the file.

use crate::entry::{hex, PointId, Reader, ResearchEntry};
use crate::library::Library;
use om_harness::sha256;
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::BTreeSet;
use std::io::Write;
use std::path::{Path, PathBuf};

pub const QUEUE_FILE: &str = "queue.bin";
pub const SENT_DIR: &str = "sent";
pub const QUEUE_MAGIC: &[u8; 4] = b"omwq";
pub const QUEUE_VERSION: u16 = 1;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("om-hosted queue: {what} ({detail})"))
}

/// Who asks to write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Orchestrator,
    Agent,
}

impl Role {
    pub fn parse(word: &str) -> Result<Role, OmError> {
        match word {
            "orchestrator" => Ok(Role::Orchestrator),
            "agent" => Ok(Role::Agent),
            _ => Err(OmError::Invalid(format!(
                "om-hosted queue: a role is `orchestrator` or `agent` (bytes={})",
                word.len()
            ))),
        }
    }
    fn byte(self) -> u8 {
        match self {
            Role::Orchestrator => 1,
            Role::Agent => 2,
        }
    }
    fn word(self) -> &'static str {
        match self {
            Role::Orchestrator => "orchestrator",
            Role::Agent => "agent",
        }
    }
}

/// One record's body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    Queued {
        role: Role,
        entry: ResearchEntry,
    },
    Sent {
        entry: Digest32,
        point: PointId,
        body: Digest32,
        supersedes: Vec<PointId>,
    },
    Present {
        entry: Digest32,
        point: PointId,
    },
    Failed {
        entry: Digest32,
        status: u16,
    },
}

/// One record of the chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    pub seq: u64,
    pub prev: Digest32,
    pub kind: Kind,
    pub digest: Digest32,
}

fn encode(seq: u64, prev: Digest32, kind: &Kind) -> Vec<u8> {
    let mut o = Vec::new();
    o.extend_from_slice(QUEUE_MAGIC);
    o.extend_from_slice(&QUEUE_VERSION.to_le_bytes());
    o.extend_from_slice(&seq.to_le_bytes());
    o.extend_from_slice(&prev.0);
    match kind {
        Kind::Queued { role, entry } => {
            o.push(1);
            o.push(role.byte());
            let e = entry.encode();
            o.extend_from_slice(&(e.len() as u32).to_le_bytes());
            o.extend_from_slice(&e);
        }
        Kind::Sent {
            entry,
            point,
            body,
            supersedes,
        } => {
            o.push(2);
            o.extend_from_slice(&entry.0);
            o.extend_from_slice(&point.0);
            o.extend_from_slice(&body.0);
            o.extend_from_slice(&(supersedes.len() as u32).to_le_bytes());
            for p in supersedes {
                o.extend_from_slice(&p.0);
            }
        }
        Kind::Present { entry, point } => {
            o.push(3);
            o.extend_from_slice(&entry.0);
            o.extend_from_slice(&point.0);
        }
        Kind::Failed { entry, status } => {
            o.push(4);
            o.extend_from_slice(&entry.0);
            o.extend_from_slice(&status.to_le_bytes());
        }
    }
    o
}

fn digest(r: &mut Reader<'_>) -> Result<Digest32, OmError> {
    let mut d = [0u8; 32];
    d.copy_from_slice(r.take(32)?);
    Ok(Digest32(d))
}

fn point(r: &mut Reader<'_>) -> Result<PointId, OmError> {
    let mut p = [0u8; 16];
    p.copy_from_slice(r.take(16)?);
    Ok(PointId(p))
}

fn decode(bytes: &[u8], at: usize) -> Result<Record, OmError> {
    let bad = |what: &str| refuse(what, format!("record={at}"));
    let mut r = Reader { b: bytes, at: 0 };
    if r.take(4)? != QUEUE_MAGIC {
        return Err(bad("a record is not a queue record"));
    }
    let v = u16::from_le_bytes(r.take(2)?.try_into().unwrap_or_default());
    if v != QUEUE_VERSION {
        return Err(refuse(
            "a record is of another version and is not read",
            format!("record={at}, found_version={v}, supported_version={QUEUE_VERSION}"),
        ));
    }
    let seq = u64::from_le_bytes(r.take(8)?.try_into().unwrap_or_default());
    let prev = digest(&mut r)?;
    let kind = match r.take(1)?[0] {
        1 => {
            let role = match r.take(1)?[0] {
                1 => Role::Orchestrator,
                2 => Role::Agent,
                _ => return Err(bad("a record's role is unknown")),
            };
            let n = r.u32()? as usize;
            let entry = ResearchEntry::decode(r.take(n)?)?;
            Kind::Queued { role, entry }
        }
        2 => {
            let entry = digest(&mut r)?;
            let p = point(&mut r)?;
            let body = digest(&mut r)?;
            let n = r.u32()?;
            let mut supersedes = Vec::new();
            for _ in 0..n {
                supersedes.push(point(&mut r)?);
            }
            Kind::Sent {
                entry,
                point: p,
                body,
                supersedes,
            }
        }
        3 => Kind::Present {
            entry: digest(&mut r)?,
            point: point(&mut r)?,
        },
        4 => Kind::Failed {
            entry: digest(&mut r)?,
            status: u16::from_le_bytes(r.take(2)?.try_into().unwrap_or_default()),
        },
        _ => return Err(bad("a record's kind is unknown")),
    };
    if r.at != bytes.len() {
        return Err(bad("bytes after a record"));
    }
    Ok(Record {
        seq,
        prev,
        kind,
        digest: sha256(bytes),
    })
}

/// The queue of one run folder.
#[derive(Debug)]
pub struct Queue {
    dir: PathBuf,
    records: Vec<Record>,
}

/// What a send did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SendReport {
    /// Each point written, with the older points of its source it supersedes.
    pub sent: Vec<(PointId, Vec<PointId>)>,
    /// Points the library already held; nothing was written for them.
    pub present: Vec<PointId>,
    /// Points that failed, with the error text. They stay pending.
    pub failed: Vec<(PointId, String)>,
    /// `true` when this send made the collection.
    pub collection_made: bool,
}

impl Queue {
    /// Opens the queue in `dir` (made when absent), checking its chain.
    pub fn open(dir: &Path) -> Result<Queue, OmError> {
        std::fs::create_dir_all(dir.join(SENT_DIR)).map_err(|e| {
            refuse(
                "cannot make the queue folder",
                format!("dir={}, error=\"{e}\"", dir.display()),
            )
        })?;
        let path = dir.join(QUEUE_FILE);
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => {
                return Err(refuse(
                    "cannot read the queue",
                    format!("path={}, error=\"{e}\"", path.display()),
                ))
            }
        };
        let mut records = Vec::new();
        let mut at = 0usize;
        let mut prev = Digest32::ZERO;
        while at < bytes.len() {
            let n = bytes
                .get(at..at + 4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap_or_default()) as usize)
                .ok_or_else(|| {
                    refuse(
                        "the queue ends inside a length",
                        format!("record={}", records.len()),
                    )
                })?;
            let body = bytes.get(at + 4..at + 4 + n).ok_or_else(|| {
                refuse(
                    "the queue ends inside a record",
                    format!("record={}", records.len()),
                )
            })?;
            let rec = decode(body, records.len())?;
            if rec.seq != records.len() as u64 || rec.prev != prev {
                return Err(refuse(
                    "the queue's chain is broken",
                    format!("record={}, seq={}", records.len(), rec.seq),
                ));
            }
            prev = rec.digest;
            records.push(rec);
            at += 4 + n;
        }
        Ok(Queue {
            dir: dir.to_path_buf(),
            records,
        })
    }

    pub fn records(&self) -> &[Record] {
        &self.records
    }

    /// The digest of the last record (zero for an empty queue).
    pub fn head(&self) -> Digest32 {
        self.records.last().map_or(Digest32::ZERO, |r| r.digest)
    }

    fn append(&mut self, kind: Kind) -> Result<Digest32, OmError> {
        let seq = self.records.len() as u64;
        let bytes = encode(seq, self.head(), &kind);
        let path = self.dir.join(QUEUE_FILE);
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| {
                refuse(
                    "cannot open the queue",
                    format!("path={}, error=\"{e}\"", path.display()),
                )
            })?;
        let mut framed = (bytes.len() as u32).to_le_bytes().to_vec();
        framed.extend_from_slice(&bytes);
        f.write_all(&framed)
            .and_then(|()| f.sync_data())
            .map_err(|e| {
                refuse(
                    "cannot append to the queue",
                    format!("path={}, error=\"{e}\"", path.display()),
                )
            })?;
        let rec = decode(&bytes, seq as usize)?;
        let d = rec.digest;
        self.records.push(rec);
        Ok(d)
    }

    /// Queues `entry`. Refused for a role other than the orchestrator, and
    /// for an entry (same source and text) already in the queue.
    pub fn enqueue(&mut self, role: Role, entry: ResearchEntry) -> Result<Digest32, OmError> {
        if role != Role::Orchestrator {
            return Err(refuse(
                "only the orchestrator writes to the library; an agent proposes entries in its returned slice",
                format!("role={}", role.word()),
            ));
        }
        let id = entry.point();
        if let Some(earlier) = self
            .records
            .iter()
            .find(|r| matches!(&r.kind, Kind::Queued { entry: e, .. } if e.point() == id))
        {
            return Err(refuse(
                "this entry (same source and text) is already queued and is not queued twice",
                format!("point={}, record={}", id.text(), earlier.seq),
            ));
        }
        self.append(Kind::Queued { role, entry })
    }

    /// Queued entries with no `sent` or `present` record yet, in order.
    pub fn pending(&self) -> Vec<(Role, ResearchEntry)> {
        let done: BTreeSet<Digest32> = self
            .records
            .iter()
            .filter_map(|r| match &r.kind {
                Kind::Sent { entry, .. } | Kind::Present { entry, .. } => Some(*entry),
                _ => None,
            })
            .collect();
        self.records
            .iter()
            .filter_map(|r| match &r.kind {
                Kind::Queued { role, entry } if !done.contains(&entry.content_digest()) => {
                    Some((*role, entry.clone()))
                }
                _ => None,
            })
            .collect()
    }

    /// The file the body of a send of digest `d` is kept in.
    pub fn body_path(&self, d: &Digest32) -> PathBuf {
        self.dir.join(SENT_DIR).join(format!("{}.body", hex(d)))
    }

    /// Sends every pending entry: checks the library first, writes what is
    /// not there with `supersedes` naming the older points of its source,
    /// records each outcome. A failure leaves the entry pending.
    pub fn send(&mut self, lib: &Library) -> Result<SendReport, OmError> {
        let pending = self.pending();
        if let Some((role, e)) = pending.iter().find(|(r, _)| *r != Role::Orchestrator) {
            return Err(refuse(
                "the queue holds an entry of a role other than the orchestrator and is not sent",
                format!("role={}, point={}", role.word(), e.point().text()),
            ));
        }
        let mut report = SendReport::default();
        if pending.is_empty() {
            return Ok(report);
        }
        report.collection_made = lib.ensure()?;
        for (_, entry) in pending {
            let id = entry.point();
            let content = entry.content_digest();
            let outcome = (|| -> Result<Option<Vec<PointId>>, OmError> {
                let there = lib.get(&[id])?;
                if there.iter().any(|h| h.point == id) {
                    return Ok(None);
                }
                let older: Vec<PointId> = lib
                    .by_source(entry.source())?
                    .into_iter()
                    .map(|h| h.point)
                    .filter(|p| *p != id)
                    .collect();
                let body = Library::upsert_body(&entry, &older);
                let body_digest = sha256(&body);
                let path = self.body_path(&body_digest);
                std::fs::write(&path, &body).map_err(|e| {
                    refuse(
                        "cannot keep the body to send",
                        format!("path={}, error=\"{e}\"", path.display()),
                    )
                })?;
                let sent = lib.upsert(&entry, &older)?;
                debug_assert_eq!(sent.body_digest, body_digest);
                Ok(Some(older))
            })();
            match outcome {
                Ok(None) => {
                    self.append(Kind::Present {
                        entry: content,
                        point: id,
                    })?;
                    report.present.push(id);
                }
                Ok(Some(older)) => {
                    let body = sha256(&Library::upsert_body(&entry, &older));
                    self.append(Kind::Sent {
                        entry: content,
                        point: id,
                        body,
                        supersedes: older.clone(),
                    })?;
                    report.sent.push((id, older));
                }
                Err(e) => {
                    let text = e.to_string();
                    let status = text
                        .split("status=")
                        .nth(1)
                        .and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next())
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0);
                    self.append(Kind::Failed {
                        entry: content,
                        status,
                    })?;
                    report
                        .failed
                        .push((id, crate::endpoint::scrub(lib.client().secret(), text)));
                }
            }
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("om-hosted-queue-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn entry(text: &str) -> ResearchEntry {
        ResearchEntry::new(
            "https://a.example/paper",
            "2026-12-20",
            Digest32([4; 32]),
            text,
            &[],
        )
        .unwrap()
    }

    #[test]
    fn the_queue_is_a_chain_that_survives_reopening() {
        let d = dir("chain");
        let mut q = Queue::open(&d).unwrap();
        q.enqueue(Role::Orchestrator, entry("first finding"))
            .unwrap();
        q.enqueue(Role::Orchestrator, entry("second finding"))
            .unwrap();
        let head = q.head();
        let q2 = Queue::open(&d).unwrap();
        assert_eq!(q2.head(), head);
        assert_eq!(q2.pending().len(), 2);
        assert_eq!(q2.records()[1].prev, q2.records()[0].digest);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn an_agent_cannot_queue_and_nothing_is_queued_twice() {
        let d = dir("role");
        let mut q = Queue::open(&d).unwrap();
        let why = q
            .enqueue(Role::Agent, entry("x finding"))
            .unwrap_err()
            .to_string();
        assert!(
            why.contains("only the orchestrator") && why.contains("role=agent"),
            "{why}"
        );
        assert!(q.records().is_empty());
        q.enqueue(Role::Orchestrator, entry("x finding")).unwrap();
        let again = ResearchEntry::new(
            "https://a.example/paper",
            "2026-12-21",
            Digest32([8; 32]),
            "x finding",
            &[],
        )
        .unwrap();
        let why = q
            .enqueue(Role::Orchestrator, again)
            .unwrap_err()
            .to_string();
        assert!(
            why.contains("already queued") && why.contains("record=0"),
            "{why}"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_planted_agent_record_stops_the_send() {
        let d = dir("planted");
        let mut q = Queue::open(&d).unwrap();
        // Written below the door `enqueue` keeps, as a hand-edited file would be.
        q.append(Kind::Queued {
            role: Role::Agent,
            entry: entry("y finding"),
        })
        .unwrap();
        let c = crate::http::Client::new(
            crate::endpoint::Endpoint::parse("http://127.0.0.1:9", "--url").unwrap(),
            None,
            std::time::Duration::from_millis(200),
            None,
        )
        .unwrap();
        let lib = Library::new(c, "research").unwrap();
        let why = q.send(&lib).unwrap_err().to_string();
        assert!(why.contains("role=agent"), "{why}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_broken_chain_or_another_version_is_refused() {
        let d = dir("broken");
        let mut q = Queue::open(&d).unwrap();
        q.enqueue(Role::Orchestrator, entry("one finding")).unwrap();
        q.enqueue(Role::Orchestrator, entry("two finding")).unwrap();
        let path = d.join(QUEUE_FILE);
        let good = std::fs::read(&path).unwrap();
        // Flip a byte of the first record's text: its digest changes, so the
        // second record's prev no longer matches.
        let mut bad = good.clone();
        let i = bad.windows(11).position(|w| w == b"one finding").unwrap();
        bad[i] = b'O';
        std::fs::write(&path, &bad).unwrap();
        let why = Queue::open(&d).unwrap_err().to_string();
        assert!(
            why.contains("chain is broken") && why.contains("record=1"),
            "{why}"
        );
        let mut old = good.clone();
        old[8] = 0; // version of record 0 (after the 4-byte length and magic)
        std::fs::write(&path, &old).unwrap();
        let why = Queue::open(&d).unwrap_err().to_string();
        assert!(
            why.contains("found_version=0") && why.contains("supported_version=1"),
            "{why}"
        );
        let mut cut = good;
        cut.truncate(cut.len() - 3);
        std::fs::write(&path, &cut).unwrap();
        assert!(Queue::open(&d)
            .unwrap_err()
            .to_string()
            .contains("ends inside"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_failed_send_leaves_the_entry_pending() {
        let d = dir("failed");
        let mut q = Queue::open(&d).unwrap();
        q.enqueue(Role::Orchestrator, entry("z finding")).unwrap();
        // A loopback port nothing listens on: the send fails at connect.
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        drop(l);
        let c = crate::http::Client::new(
            crate::endpoint::Endpoint::parse(&format!("http://127.0.0.1:{port}"), "--url").unwrap(),
            None,
            std::time::Duration::from_millis(500),
            None,
        )
        .unwrap();
        let lib = Library::new(c, "research").unwrap();
        assert!(
            q.send(&lib).is_err(),
            "the collection check cannot reach the server"
        );
        assert_eq!(q.pending().len(), 1);
        let _ = std::fs::remove_dir_all(&d);
    }
}
