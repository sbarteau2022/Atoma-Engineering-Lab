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
//! record of another version is refused naming both.
//!
//! The folder and its files are the account's alone. A writer
//! ([`Queue::open`]) holds a lock on the file until the queue is dropped, so
//! a second one is refused; [`Queue::read`] writes nothing. An end that one
//! interrupted append can leave (a length or a record that runs past the end
//! of the file, or zeros) is left out, and a writer cuts it off and keeps the
//! bytes beside; any other fault is damage and is refused. A failed send records no
//! words (they are printed to standard error, scrubbed of the key), only the
//! status, so no server text and no key can enter the file.

use crate::entry::{hex, point, PointId, ResearchEntry};
use crate::library::{Library, QueryError};
use crate::own::{cut, folder, hold, keep_bytes};
use om_harness::sha256;
use om_ir::digest::Digest32;
use om_ir::reader::Reader;
use om_ir::OmError;
use std::collections::BTreeSet;
use std::fs::File;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

pub const QUEUE_FILE: &str = "queue.bin";
const SENT_DIR: &str = "sent";
const QUEUE_MAGIC: &[u8; 4] = b"omwq";
const QUEUE_VERSION: u16 = 1;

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

fn decode(bytes: &[u8], at: usize) -> Result<Record, OmError> {
    let bad = |what: &str| refuse(what, format!("record={at}"));
    let mut r = Reader::new(bytes, 0, "om-hosted queue");
    if r.take(4, "magic")? != QUEUE_MAGIC {
        return Err(bad("a record is not a queue record"));
    }
    let v = r.u16("version")?;
    if v != QUEUE_VERSION {
        return Err(refuse(
            "a record is of another version and is not read",
            format!("record={at}, found_version={v}, supported_version={QUEUE_VERSION}"),
        ));
    }
    let seq = r.u64("seq")?;
    let prev = r.digest("prev")?;
    let kind = match r.u8("kind")? {
        1 => {
            let role = match r.u8("role")? {
                1 => Role::Orchestrator,
                2 => Role::Agent,
                _ => return Err(bad("a record's role is unknown")),
            };
            let n = r.u32("entry")? as usize;
            let entry = ResearchEntry::decode(r.take(n, "entry")?)?;
            Kind::Queued { role, entry }
        }
        2 => {
            let entry = r.digest("entry")?;
            let p = point(&mut r, "point")?;
            let body = r.digest("body")?;
            let n = r.u32("supersedes")?;
            let mut supersedes = Vec::new();
            for _ in 0..n {
                supersedes.push(point(&mut r, "supersedes")?);
            }
            Kind::Sent {
                entry,
                point: p,
                body,
                supersedes,
            }
        }
        3 => Kind::Present {
            entry: r.digest("entry")?,
            point: point(&mut r, "point")?,
        },
        4 => Kind::Failed {
            entry: r.digest("entry")?,
            status: r.u16("status")?,
        },
        _ => return Err(bad("a record's kind is unknown")),
    };
    r.finish("record")?;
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
    /// The locked file; none for a queue opened to be read, or after an
    /// append failed (how much of it is in the file is not known).
    file: Option<File>,
}

/// The record body of the frame at the start of `rest`, when it is all there.
fn frame(rest: &[u8]) -> Option<&[u8]> {
    let (len, after) = rest.split_first_chunk::<4>()?;
    after.get(..u32::from_le_bytes(*len) as usize)
}

/// Whether `rest`, which starts with a frame that is not all there, is what
/// one interrupted append can leave: no whole record is in it, neither after
/// its length nor further on.
fn unfinished(rest: &[u8]) -> bool {
    let whole = |b| frame(b).is_some_and(|body| decode(body, 0).is_ok());
    rest.get(4..).is_none_or(|body| decode(body, 0).is_err())
        && !(1..rest.len()).any(|at| whole(&rest[at..]))
}

/// Whether `rest` is the file's last frame at its full length and ends in
/// zeros, as a power cut leaves one whose bytes were not all on the disk.
/// Never of a frame of another version: that one is refused.
fn zeros_at_end(rest: &[u8]) -> bool {
    let ours = |v: [u8; 2]| v == [0; 2] || v == QUEUE_VERSION.to_le_bytes();
    frame(rest).is_some_and(|body| {
        4 + body.len() == rest.len()
            && body.ends_with(&[0])
            && body.get(4..6).is_none_or(|v| ours([v[0], v[1]]))
    })
}

/// Whether the entry a record queues has a zero in its text: none is queued so.
fn holds_zero(rec: &Record) -> bool {
    matches!(&rec.kind, Kind::Queued { entry, .. } if entry.text().contains('\0'))
}

/// The records of a queue file's bytes, and the length of the whole frames.
fn parse(bytes: &[u8]) -> Result<(Vec<Record>, usize), OmError> {
    let mut records: Vec<Record> = Vec::new();
    let mut at = 0usize;
    let mut prev = Digest32::ZERO;
    loop {
        // Nothing left, or only zeros.
        let rest = &bytes[at..];
        if rest.iter().all(|b| *b == 0) {
            break;
        }
        let Some(body) = frame(rest) else {
            if unfinished(rest) {
                break;
            }
            return Err(refuse(
                "the queue is damaged, not cut short by an unfinished write",
                format!("record={}", records.len()),
            ));
        };
        let rec = match decode(body, records.len()) {
            Ok(rec) if !(zeros_at_end(rest) && holds_zero(&rec)) => rec,
            Err(e) if !zeros_at_end(rest) => return Err(e),
            _ => break,
        };
        if rec.seq != records.len() as u64 || rec.prev != prev {
            return Err(refuse(
                "the queue's chain is broken",
                format!("record={}, seq={}", records.len(), rec.seq),
            ));
        }
        prev = rec.digest;
        records.push(rec);
        at += 4 + body.len();
    }
    Ok((records, at))
}

/// The queue file's bytes; empty when there is none.
fn contents(path: &Path) -> Result<Vec<u8>, OmError> {
    match std::fs::read(path) {
        Ok(b) => Ok(b),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(refuse(
            "cannot read the queue",
            format!("path={}, error=\"{e}\"", path.display()),
        )),
    }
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
    /// Opens the queue in `dir` (made when absent) to write it, and holds
    /// it until dropped.
    pub fn open(dir: &Path) -> Result<Queue, OmError> {
        let path = dir.join(QUEUE_FILE);
        let file = folder(dir)
            .and_then(|()| folder(&dir.join(SENT_DIR)))
            .and_then(|()| hold(&path))
            .map_err(|why| refuse("cannot hold the queue", why))?;
        let bytes = contents(&path)?;
        let (records, whole) = parse(&bytes)?;
        if whole < bytes.len() {
            cut(&file, &path, &bytes, whole)
                .map_err(|why| refuse("cannot cut an unfinished write", why))?;
        }
        Ok(Queue {
            dir: dir.to_path_buf(),
            records,
            file: Some(file),
        })
    }

    /// The queue in `dir` as it stands, to be read: nothing is made, locked
    /// or cut.
    pub fn read(dir: &Path) -> Result<Queue, OmError> {
        let (records, _) = parse(&contents(&dir.join(QUEUE_FILE))?)?;
        Ok(Queue {
            dir: dir.to_path_buf(),
            records,
            file: None,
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
        let mut framed = (bytes.len() as u32).to_le_bytes().to_vec();
        framed.extend_from_slice(&bytes);
        let Some(mut file) = self.file.take() else {
            return Err(refuse(
                "the queue is not open to be written",
                format!("dir={}", self.dir.display()),
            ));
        };
        file.write_all(&framed)
            .and_then(|()| file.sync_data())
            .map_err(|e| {
                refuse(
                    "cannot append to the queue",
                    format!("dir={}, error=\"{e}\"", self.dir.display()),
                )
            })?;
        self.file = Some(file);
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
            // What was written, or nothing when the library holds it already.
            let outcome = (|| -> Result<Option<(Vec<PointId>, Digest32)>, QueryError> {
                let there = lib.get(id)?;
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
                let digest = sha256(&body);
                let path = self.body_path(&digest);
                keep_bytes(&path, &body).map_err(|why| {
                    QueryError::not_asked(refuse(
                        "cannot keep the body to send",
                        format!("path={}, {why}", path.display()),
                    ))
                })?;
                lib.upsert(&body)?;
                Ok(Some((older, digest)))
            })();
            match outcome {
                Ok(None) => {
                    self.append(Kind::Present {
                        entry: content,
                        point: id,
                    })?;
                    report.present.push(id);
                }
                Ok(Some((older, body))) => {
                    self.append(Kind::Sent {
                        entry: content,
                        point: id,
                        body,
                        supersedes: older.clone(),
                    })?;
                    report.sent.push((id, older));
                }
                Err(e) => {
                    self.append(Kind::Failed {
                        entry: content,
                        status: e.status,
                    })?;
                    let why = e.error.to_string();
                    report
                        .failed
                        .push((id, crate::endpoint::scrub(lib.client().secret(), why)));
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

    /// Prediction A2: no single changed bit of a queue file is accepted with
    /// the same head.
    #[test]
    fn no_changed_bit_keeps_the_head() {
        let d = dir("bits");
        let path = d.join(QUEUE_FILE);
        let mut q = Queue::open(&d).unwrap();
        let e = entry("one finding");
        let (content, point) = (e.content_digest(), e.point());
        q.enqueue(Role::Orchestrator, e).unwrap();
        for kind in [
            Kind::Failed {
                entry: content,
                status: 503,
            },
            Kind::Sent {
                entry: content,
                point,
                body: Digest32([9; 32]),
                supersedes: vec![PointId([7; 16])],
            },
            Kind::Present {
                entry: content,
                point,
            },
        ] {
            q.append(kind).unwrap();
        }
        let head = q.head();
        drop(q);
        let good = std::fs::read(&path).unwrap();
        for bit in 0..good.len() * 8 {
            let mut bad = good.clone();
            bad[bit / 8] ^= 1 << (bit % 8);
            std::fs::write(&path, &bad).unwrap();
            if let Ok(q) = Queue::open(&d) {
                assert_ne!(q.head(), head, "bit={bit}");
            }
        }
        let _ = std::fs::remove_dir_all(&d);
    }
}
