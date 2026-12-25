//! Run seal (packet SEAL, ONE_MIND.md §8.4): one record that binds a harness
//! run to the server run records that served its model calls.
//!
//! Provenance: written in this repository (2026-12-24, packet SEAL). No
//! source file is carried.
//!
//! # What it binds
//!
//! A run made with `om-loop --seal` (the plan's sealed option, loop plan
//! version 21 or later) records, for every model attempt, a `Sealed` entry: the edge's request id and, when the
//! driver admitted the request, the server's record id and the driver's
//! ticket (`x-om-record`, `x-om-ticket`). The server's run directory holds
//! `record-id.bin` and `edge.log` (crates/om-server/src/edge_log.rs) beside
//! the run record. [`build`] reads both sides and joins every call by four
//! independent facts, each refused by name when it does not hold:
//!
//! 1. the record id names one of the server directories given;
//! 2. that directory's admission log has a frame for the ticket, and the
//!    frame's edge id is the request id the harness recorded;
//! 3. the frame's body digest is the SHA-256 of a request the harness's
//!    transcript kept, in transcript order (the bytes the harness sent are
//!    the bytes the server received);
//! 4. the frame's prompt digest is the digest of the prompt the scheduler's
//!    input log admitted under that ticket (the tokens the server tokenized
//!    are the tokens it ran).
//!
//! The seal then binds the core log's receipt of the request (its digest
//! chains every step that served it) when the run record closed it.
//!
//! # The times (packet TAP, version 2)
//!
//! Where a side has a `times.log` (`om_times`), the seal binds its head, so
//! an edited or cut one is a field that differs. The log must stand beside
//! what it is sealed with: a server's names the record's identity, a run's
//! names the plan, and the requests of a run's calls are the transcript's, in
//! order. A side that was not timed is sealed as absent.
//!
//! # What verifying means
//!
//! [`verify`] rebuilds the seal body from the two sides and compares it with
//! the stored body field by field, naming the first field that differs. The
//! loop side is replayed (`replay_loop` gives the same chain). Of the server
//! side, the core log and the input log are checked against the manifest's
//! heads (each chain is whole and ends where the manifest says) and
//! `edge.log` against its own chain; the other logs are not read. Recomputing
//! the engine's steps is `om-server verify`, which needs the model, and is
//! named, not done, here.
//!
//! # Authentication (from the security packet, 2026-12-24)
//!
//! The seal ends with a list of signatures: `auth_count:u8`, then per entry
//! `alg:u16 key_id:[u8;32] len:u32 bytes`. Each entry signs
//! SHA-256("om-seal-auth-v1" 0x00 alg key_id body_digest) ([`auth`], with
//! the algorithm numbers of ONE_MIND.md §8.4.48.1: ECDSA P-256 and P-384,
//! Ed25519, ML-DSA-65, HMAC-SHA-256). Every entry present is checked against
//! the keys the caller trusts, none is skipped. The caller states what it
//! requires ([`Requirement`]): a seal with no signature never satisfies a
//! caller that asked for one, so stripping the list is not an edit nobody
//! sees; and a requirement of two algorithms is two entries that both hold.
//!
//! # Completeness
//!
//! A chain that lost its newest entries still verifies. A closed run's
//! admission log is therefore checked against its input log, whose head the
//! manifest holds: one whole frame per admitted request, or
//! [`ServerRun::open`] refuses it. [`Verified::unclaimed`] counts the admitted
//! requests no call of the harness run names.
//!
//! # Stated limits
//!
//! - **Spans are bound, not checked against the body.** A request a server
//!   took as `SubmitTyped` (the typed-DAG prefix index, `--prefix dag`) joins
//!   its admission frame on its prompt like a plain `Submit`. Its spans are
//!   held by the input log, whose head the manifest holds, so a changed span
//!   is refused; nothing here rebuilds them from the request body.
//! - **An unclosed run may lack its last admissions.** A kill can fall between
//!   the scheduler's admission and the frame's sync, so the check above is for
//!   closed runs only: on an unclosed one a cut tail and a crash look alike.
//! - **A run whose admission log could not be written does not seal.** The
//!   server refuses that request's reply, but the input log still names it.
//! - **Who signs.** Unsigned, the seal detects an edit relative to a seal
//!   digest someone holds; it does not say who made it. Signed, it says which
//!   key vouched for the body, and only as far as the caller's trust in that
//!   key goes. The signer rebuilds the body from both sides before it signs
//!   (`om-seal sign`), so a key never vouches for a body it did not check.
//! - **Plain content digests.** Body and prompt digests are unkeyed SHA-256,
//!   guessable for a known prompt. Fine inside the client's own run
//!   directories; a seal that leaves that trust domain needs keyed digests
//!   first (as the history crossing rule says).
//! - **An unclosed run is sealed to its last checkpoint.** [`ServerRun::open`]
//!   refuses a directory without `manifest.bin` by name; a run that died
//!   (packet SYS, the system gate's crash leg) is opened with
//!   [`ServerRun::open_unclosed`], which reads its logs up to the last whole
//!   checkpoint (`om_drive::journal`) and stands that checkpoint's digest
//!   where a closed run's manifest digest goes, marked `unclosed`. A call
//!   whose admission lies past that checkpoint is refused by name: the
//!   record of it died with the server. Its replay is checked by
//!   `om-server verify-run --unclosed`, not here.

use om_core::{CoreLog, Entry};
use om_harness::agent::log::LoopLog;
use om_harness::ir::harness_loop::{EntryKind, LoopPlan};
use om_harness::{replay_loop, DirStore};
use om_ir::digest::{unhex, Digest32};
use om_ir::OmError;
use om_sched::{InputEvent, InputLog};
use om_server::edge_log::{
    body_digest, prompt_digest, read_edge_log, EdgeFrame, EdgeLog, RecordId,
};
use om_times::{Side, Times};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub mod auth;
pub use auth::{Signer, TrustedKey};

/// The seal file's first bytes.
pub const SEAL_MAGIC: &[u8; 8] = b"om-seal\0";
/// The one version this build reads and writes. Version 1 had no times.
pub const SEAL_VERSION: u16 = 2;
const BODY_DOMAIN: &[u8] = b"om-seal-body-v1";

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("seal: {what} ({detail})"))
}

fn sha(parts: &[&[u8]]) -> Digest32 {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p);
    }
    Digest32(h.finalize().into())
}

/// One server run directory, as the seal binds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SealedRecord {
    pub record: Digest32,
    pub identity: Digest32,
    pub activation: Digest32,
    /// The digest of `manifest.bin`, which names every log's head.
    pub manifest: Digest32,
    /// Packet SYS: the run did not close; `manifest` is the digest of its
    /// last whole checkpoint (`om_drive::journal::Checkpoint::digest`).
    pub unclosed: bool,
    pub edge_head: Digest32,
    pub edge_frames: u64,
    /// The head of its times log, when it was timed.
    pub times: Option<Digest32>,
}

/// Where a call was served, when the driver admitted it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServedAt {
    /// Index into [`SealBody::records`].
    pub record: u16,
    pub ticket: u64,
    /// The admission frame's digest.
    pub frame: Digest32,
    /// The transcript request (0-based, in file order) the frame's body is.
    pub transcript: u32,
    /// The core log's receipt of the request (its last attempt), when the
    /// run record closed it.
    pub core: Option<Digest32>,
}

/// One model attempt of the harness run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SealedCall {
    pub turn: u32,
    pub attempt: u32,
    pub request_id: Option<u64>,
    pub at: Option<ServedAt>,
}

/// What a seal says, without its signatures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SealBody {
    /// The plan digest the loop log's Open entry names.
    pub plan: Digest32,
    pub loop_head: Digest32,
    pub loop_entries: u64,
    /// The head of the run's times log, when it was timed.
    pub times: Option<Digest32>,
    pub records: Vec<SealedRecord>,
    pub calls: Vec<SealedCall>,
}

/// One signature entry of the list ([`auth`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthEntry {
    pub alg: u16,
    pub key_id: [u8; 32],
    pub bytes: Vec<u8>,
}

/// A seal as stored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Seal {
    pub body: SealBody,
    pub auth: Vec<AuthEntry>,
}

/// What the caller of [`verify`] requires of the signature list. Whatever
/// it requires, every entry present must hold under a key it trusts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Requirement {
    /// No signature is required.
    Unsigned,
    /// At least one signature that holds.
    Signed,
    /// For each algorithm number listed, at least one signature of it that
    /// holds: two algorithms is two entries that must both hold.
    All(Vec<u16>),
}

// ------------------------------------------------------------------ codec

/// The body as named fields, in their order: what is encoded, and what
/// [`verify`] compares to name the first difference.
fn fields(b: &SealBody) -> Vec<(String, Vec<u8>)> {
    let mut out = vec![
        ("plan".to_string(), b.plan.0.to_vec()),
        ("loop_head".to_string(), b.loop_head.0.to_vec()),
        (
            "loop_entries".to_string(),
            b.loop_entries.to_le_bytes().to_vec(),
        ),
        ("times".to_string(), opt_digest(b.times)),
        (
            "records".to_string(),
            (b.records.len() as u16).to_le_bytes().to_vec(),
        ),
    ];
    for (k, r) in b.records.iter().enumerate() {
        let n = |f: &str| format!("records[{k}].{f}");
        out.push((n("record"), r.record.0.to_vec()));
        out.push((n("identity"), r.identity.0.to_vec()));
        out.push((n("activation"), r.activation.0.to_vec()));
        out.push((n("manifest"), r.manifest.0.to_vec()));
        out.push((n("unclosed"), vec![if r.unclosed { 0x02 } else { 0x01 }]));
        out.push((n("edge_head"), r.edge_head.0.to_vec()));
        out.push((n("edge_frames"), r.edge_frames.to_le_bytes().to_vec()));
        out.push((n("times"), opt_digest(r.times)));
    }
    out.push((
        "calls".to_string(),
        (b.calls.len() as u32).to_le_bytes().to_vec(),
    ));
    for (k, c) in b.calls.iter().enumerate() {
        let n = |f: &str| format!("calls[{k}].{f}");
        out.push((n("turn"), c.turn.to_le_bytes().to_vec()));
        out.push((n("attempt"), c.attempt.to_le_bytes().to_vec()));
        out.push((n("request_id"), opt_u64(c.request_id)));
        match &c.at {
            None => out.push((n("at"), vec![0x01])),
            Some(a) => {
                out.push((n("at"), vec![0x02]));
                out.push((n("at.record"), a.record.to_le_bytes().to_vec()));
                out.push((n("at.ticket"), a.ticket.to_le_bytes().to_vec()));
                out.push((n("at.frame"), a.frame.0.to_vec()));
                out.push((n("at.transcript"), a.transcript.to_le_bytes().to_vec()));
                out.push((n("at.core"), opt_digest(a.core)));
            }
        }
    }
    out
}

fn opt_digest(v: Option<Digest32>) -> Vec<u8> {
    match v {
        None => vec![0x01],
        Some(d) => [&[0x02u8][..], &d.0].concat(),
    }
}

fn opt_u64(v: Option<u64>) -> Vec<u8> {
    match v {
        None => vec![0x01],
        Some(x) => [&[0x02u8][..], &x.to_le_bytes()].concat(),
    }
}

impl SealBody {
    pub fn encode(&self) -> Vec<u8> {
        fields(self).into_iter().flat_map(|(_, b)| b).collect()
    }

    /// SHA-256("om-seal-body-v1" 0x00 body): what a signature would sign.
    pub fn digest(&self) -> Digest32 {
        sha(&[BODY_DOMAIN, &[0], &self.encode()])
    }
}

impl Seal {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = SEAL_MAGIC.to_vec();
        out.extend_from_slice(&SEAL_VERSION.to_le_bytes());
        out.extend_from_slice(&self.body.encode());
        out.push(self.auth.len() as u8);
        for a in &self.auth {
            out.extend_from_slice(&a.alg.to_le_bytes());
            out.extend_from_slice(&a.key_id);
            out.extend_from_slice(&(a.bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(&a.bytes);
        }
        out
    }

    /// Reads a seal: exactly one form, every byte accounted for.
    pub fn decode(bytes: &[u8]) -> Result<Seal, OmError> {
        let mut r = Reader { bytes, at: 0 };
        if r.take(8, "magic")? != SEAL_MAGIC {
            return Err(refuse("not a seal file", "offset=0, field=magic"));
        }
        let version = r.u16("version")?;
        if version != SEAL_VERSION {
            return Err(refuse(
                "a seal version this build does not read",
                format!("offset=8, version={version}, known={SEAL_VERSION}"),
            ));
        }
        let plan = r.digest("plan")?;
        let loop_head = r.digest("loop_head")?;
        let loop_entries = r.u64("loop_entries")?;
        let times = r.opt_digest("times")?;
        let nrec = r.u16("records")?;
        let mut records = Vec::new();
        for _ in 0..nrec {
            records.push(SealedRecord {
                record: r.digest("record")?,
                identity: r.digest("identity")?,
                activation: r.digest("activation")?,
                manifest: r.digest("manifest")?,
                unclosed: r.tag("unclosed")?,
                edge_head: r.digest("edge_head")?,
                edge_frames: r.u64("edge_frames")?,
                times: r.opt_digest("times")?,
            });
        }
        let ncalls = r.u32("calls")?;
        let mut calls = Vec::new();
        for _ in 0..ncalls {
            let turn = r.u32("turn")?;
            let attempt = r.u32("attempt")?;
            let request_id = match r.tag("request_id")? {
                false => None,
                true => Some(r.u64("request_id")?),
            };
            let at = match r.tag("at")? {
                false => None,
                true => {
                    let record = r.u16("at.record")?;
                    if usize::from(record) >= records.len() {
                        return Err(refuse(
                            "a call names a record the seal does not hold",
                            format!(
                                "offset={}, record={record}, records={}",
                                r.at - 2,
                                records.len()
                            ),
                        ));
                    }
                    Some(ServedAt {
                        record,
                        ticket: r.u64("at.ticket")?,
                        frame: r.digest("at.frame")?,
                        transcript: r.u32("at.transcript")?,
                        core: r.opt_digest("at.core")?,
                    })
                }
            };
            calls.push(SealedCall {
                turn,
                attempt,
                request_id,
                at,
            });
        }
        let n = r.take(1, "auth_count")?[0];
        let mut auth = Vec::new();
        for _ in 0..n {
            let alg = r.u16("auth.alg")?;
            let mut key_id = [0u8; 32];
            key_id.copy_from_slice(r.take(32, "auth.key_id")?);
            let len = r.u32("auth.len")? as usize;
            auth.push(AuthEntry {
                alg,
                key_id,
                bytes: r.take(len, "auth.bytes")?.to_vec(),
            });
        }
        if r.at != bytes.len() {
            return Err(refuse(
                "bytes after the seal's end",
                format!("offset={}, trailing={}", r.at, bytes.len() - r.at),
            ));
        }
        Ok(Seal {
            body: SealBody {
                plan,
                loop_head,
                loop_entries,
                times,
                records,
                calls,
            },
            auth,
        })
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn opt_digest(&mut self, f: &str) -> Result<Option<Digest32>, OmError> {
        self.tag(f)?.then(|| self.digest(f)).transpose()
    }
    fn take(&mut self, n: usize, field: &str) -> Result<&'a [u8], OmError> {
        if self.bytes.len() - self.at < n {
            return Err(refuse(
                "the seal ends inside a field",
                format!(
                    "offset={}, field={field}, needed={n}, available={}",
                    self.at,
                    self.bytes.len() - self.at
                ),
            ));
        }
        let s = &self.bytes[self.at..self.at + n];
        self.at += n;
        Ok(s)
    }
    fn u16(&mut self, f: &str) -> Result<u16, OmError> {
        Ok(u16::from_le_bytes(
            self.take(2, f)?.try_into().unwrap_or([0; 2]),
        ))
    }
    fn u32(&mut self, f: &str) -> Result<u32, OmError> {
        Ok(u32::from_le_bytes(
            self.take(4, f)?.try_into().unwrap_or([0; 4]),
        ))
    }
    fn u64(&mut self, f: &str) -> Result<u64, OmError> {
        Ok(u64::from_le_bytes(
            self.take(8, f)?.try_into().unwrap_or([0; 8]),
        ))
    }
    fn digest(&mut self, f: &str) -> Result<Digest32, OmError> {
        let mut d = [0u8; 32];
        d.copy_from_slice(self.take(32, f)?);
        Ok(Digest32(d))
    }
    /// `0x01` absent, `0x02` present; anything else is refused.
    fn tag(&mut self, f: &str) -> Result<bool, OmError> {
        let at = self.at;
        match self.take(1, f)?[0] {
            0x01 => Ok(false),
            0x02 => Ok(true),
            t => Err(refuse(
                "an unknown presence tag",
                format!("offset={at}, field={f}, tag=0x{t:02x}"),
            )),
        }
    }
}

// ------------------------------------------------------------------ build

/// A server run directory, read and checked against its own manifest.
pub struct ServerRun {
    pub dir: PathBuf,
    pub id: RecordId,
    pub edge: EdgeLog,
    /// The run's manifest, or for an unclosed run its last checkpoint's.
    pub manifest: om_drive::RunManifest,
    /// Packet SYS: the last whole checkpoint of a run that did not close.
    pub unclosed: Option<om_drive::journal::Checkpoint>,
    pub core: CoreLog,
    pub inputs: InputLog,
    /// When it happened, when the run was timed.
    pub times: Option<Times>,
}

/// Reads the times log of `dir`, which must be `side`'s and stand beside
/// `beside`.
fn read_times(dir: &Path, side: Side, beside: Digest32) -> Result<Option<Times>, OmError> {
    let Some(t) = om_times::read(dir)? else {
        return Ok(None);
    };
    if t.side != side || t.beside != beside {
        return Err(refuse(
            "times.log stands beside another record",
            format!(
                "dir={}, side={:?}, wanted_side={side:?}, beside={}, wanted={beside}",
                dir.display(),
                t.side,
                t.beside
            ),
        ));
    }
    Ok(Some(t))
}

fn read(dir: &Path, name: &str) -> Result<Vec<u8>, OmError> {
    std::fs::read(dir.join(name)).map_err(|e| {
        refuse(
            "cannot read a file of a run directory",
            format!("path={}, error=\"{e}\"", dir.join(name).display()),
        )
    })
}

impl ServerRun {
    pub fn open(dir: &Path) -> Result<ServerRun, OmError> {
        use om_drive::run::{FILE_CORE, FILE_INPUTS, FILE_MANIFEST};
        if !dir.join(FILE_MANIFEST).is_file() {
            return Err(refuse(
                "the server run has no manifest: an open or dead run is checked with `om-server verify-run --unclosed`, not sealed",
                format!("dir={}", dir.display()),
            ));
        }
        let id = RecordId::read(dir)?;
        let edge = read_edge_log(dir)?;
        if edge.record != id.record {
            return Err(refuse(
                "edge.log names another record than record-id.bin",
                format!(
                    "dir={}, edge={}, record={}",
                    dir.display(),
                    edge.record,
                    id.record
                ),
            ));
        }
        let manifest = om_drive::RunManifest::decode(&read(dir, FILE_MANIFEST)?)?;
        if manifest.identity != id.identity {
            return Err(refuse(
                "record-id.bin names another identity than the run's manifest",
                format!(
                    "dir={}, record_id={}, manifest={}",
                    dir.display(),
                    id.identity,
                    manifest.identity
                ),
            ));
        }
        let core = CoreLog::decode_verified(&read(dir, FILE_CORE)?, manifest.heads.core)?;
        let inputs = InputLog::decode_verified(&read(dir, FILE_INPUTS)?, manifest.heads.input)?;
        check_admissions(dir, &edge, &inputs)?;
        let times = read_times(dir, Side::Server, id.identity)?;
        if let Some(t) = times.as_ref().filter(|t| !t.closed) {
            return Err(refuse(
                "the server run closed and its times log did not: frames were cut",
                format!(
                    "dir={}, frames={}, torn_bytes={}",
                    dir.display(),
                    t.frames.len(),
                    t.torn
                ),
            ));
        }
        Ok(ServerRun {
            dir: dir.to_path_buf(),
            id,
            edge,
            manifest,
            unclosed: None,
            core,
            inputs,
            times,
        })
    }

    /// Packet SYS. A server run that did not close (killed, or stopped on a
    /// fault): its logs read up to the last whole checkpoint, each chain
    /// checked against that checkpoint's heads. A closed run is refused: it
    /// is opened with [`ServerRun::open`].
    pub fn open_unclosed(dir: &Path) -> Result<ServerRun, OmError> {
        use om_drive::run::FILE_MANIFEST;
        if dir.join(FILE_MANIFEST).exists() {
            return Err(refuse(
                "the server run closed: seal it with its manifest (`ServerRun::open`)",
                format!("dir={}", dir.display()),
            ));
        }
        let id = RecordId::read(dir)?;
        let edge = read_edge_log(dir)?;
        if edge.record != id.record {
            return Err(refuse(
                "edge.log names another record than record-id.bin",
                format!(
                    "dir={}, edge={}, record={}",
                    dir.display(),
                    edge.record,
                    id.record
                ),
            ));
        }
        // Packet WAL-2: an unclosed run's frames live in the journal, which
        // rebuilds the five logs as they stood at its last whole checkpoint.
        let journal = om_drive::journal::read_journal(dir)?;
        let found = &journal.checkpoints;
        let Some(last) = found.all.last().copied() else {
            return Err(refuse(
                "the unclosed server run has no whole checkpoint",
                format!("dir={}, torn_bytes={}", dir.display(), found.torn_bytes),
            ));
        };
        let manifest = last.manifest;
        if manifest.identity != id.identity {
            return Err(refuse(
                "record-id.bin names another identity than the run's last checkpoint",
                format!(
                    "dir={}, record_id={}, checkpoint={}",
                    dir.display(),
                    id.identity,
                    manifest.identity
                ),
            ));
        }
        // The order of the journal's logs: inputs, decisions, core,
        // regulator, forward (om_drive::journal::LOG_FILES).
        let core = CoreLog::decode_verified_unclosed(&journal.logs[2], manifest.heads.core)?;
        let inputs = InputLog::decode_verified(&journal.logs[0], manifest.heads.input)?;
        Ok(ServerRun {
            times: read_times(dir, Side::Server, id.identity)?,
            dir: dir.to_path_buf(),
            id,
            edge,
            manifest,
            unclosed: Some(last),
            core,
            inputs,
        })
    }

    /// The digest the seal stands for this run's record: the manifest's, or
    /// for an unclosed run its last checkpoint's.
    pub fn record_digest(&self) -> Digest32 {
        match &self.unclosed {
            None => self.manifest.digest(),
            Some(c) => c.digest(),
        }
    }

    /// The prompt the scheduler admitted under `ticket`.
    fn admitted_prompt(&self, ticket: u64) -> Option<&[u32]> {
        self.inputs
            .receipts()
            .iter()
            .find_map(|r| submitted(&r.body().event).filter(|q| q.id == ticket))
            .map(|q| &q.prompt[..])
    }

    /// The core receipt of the last attempt of `ticket`, if closed.
    pub fn closed(&self, ticket: u64) -> Option<&om_core::receipt::RequestReceipt> {
        self.core.entries().iter().rev().find_map(|e| match e {
            Entry::Request(r)
                if r.body().request_id & om_drive::record::MAX_REQUEST_ID == ticket =>
            {
                Some(r)
            }
            _ => None,
        })
    }
}

/// The request of a submit input, plain or typed (`--prefix dag`, with spans):
/// both are admissions the edge recorded a frame for.
fn submitted(event: &InputEvent) -> Option<&om_sched::Request> {
    match event {
        InputEvent::Submit(q) | InputEvent::SubmitTyped { request: q, .. } => Some(q),
        _ => None,
    }
}

/// The admission log of a closed run against its input log, both ways. The
/// chain of `edge.log` cannot show that its newest frames are gone (what is
/// left still verifies), and nothing in the server's own record binds its
/// head; the input log's head is in the manifest and it names every request
/// the scheduler admitted. So a closed run holds one frame per admitted
/// request, whole and with the prompt the scheduler was given, or it does not
/// open.
fn check_admissions(dir: &Path, edge: &EdgeLog, inputs: &InputLog) -> Result<(), OmError> {
    if edge.torn > 0 {
        return Err(refuse(
            "the admission log of a closed run ends inside a frame: a clean stop leaves whole frames",
            format!("dir={}, torn_bytes={}", dir.display(), edge.torn),
        ));
    }
    let mut frames: BTreeMap<u64, &EdgeFrame> = edge.frames.iter().map(|f| (f.ticket, f)).collect();
    for r in inputs.receipts() {
        let Some(q) = submitted(&r.body().event) else {
            continue;
        };
        let Some(f) = frames.remove(&q.id) else {
            return Err(refuse(
                "the scheduler admitted a request the admission log does not hold: a frame was lost or cut",
                format!("dir={}, ticket={}", dir.display(), q.id),
            ));
        };
        if prompt_digest(&q.prompt) != f.prompt || q.prompt.len() as u32 != f.prompt_tokens {
            return Err(refuse(
                "the prompt the scheduler admitted is not the prompt the edge recorded",
                format!(
                    "dir={}, ticket={}, tokens={}, frame_tokens={}",
                    dir.display(),
                    q.id,
                    q.prompt.len(),
                    f.prompt_tokens
                ),
            ));
        }
    }
    if let Some((ticket, f)) = frames.pop_first() {
        return Err(refuse(
            "the admission log holds a request the scheduler never admitted",
            format!("dir={}, ticket={ticket}, frame={}", dir.display(), f.seq),
        ));
    }
    Ok(())
}

/// The request files of a harness run's transcript, in the order of their
/// numbers: a name has three digits up to call 999 and more from there. A
/// number that is missing or a name that has none is refused.
pub fn requests(dir: &Path) -> Result<Vec<PathBuf>, OmError> {
    let at = dir.join("transcript");
    let bad = |e: std::io::Error| {
        let detail = format!("path={}, error=\"{e}\"", at.display());
        refuse("cannot list the transcript", detail)
    };
    let mut found = BTreeMap::new();
    for e in std::fs::read_dir(&at).map_err(bad)? {
        let path = e.map_err(bad)?.path();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        if let Some(n) = name.strip_suffix("-request.json") {
            let n = n.parse().ok().filter(|k: &usize| format!("{k:03}") == n);
            let n = n.ok_or_else(|| {
                refuse(
                    "a request of the transcript has no number",
                    format!("path={}", path.display()),
                )
            })?;
            found.insert(n, path);
        }
    }
    if let Some((want, _)) = (1..).zip(found.keys()).find(|(want, n)| want != *n) {
        return Err(refuse(
            "a request of the transcript is missing",
            format!("path={}, number={want}", at.display()),
        ));
    }
    Ok(found.into_values().collect())
}

/// The times log of the harness run in `dir`, whose plan is `plan`. It must be
/// the one `run.txt` names, when that names one.
pub fn harness_times(dir: &Path, plan: Digest32) -> Result<Option<Times>, OmError> {
    let times = read_times(dir, Side::Harness, plan)?;
    let facts = om_harness::run_facts(dir)?;
    let said = facts.iter().find_map(|l| l.strip_prefix("times_head: "));
    let found = times.as_ref().map(|t| t.head.to_string());
    match said {
        Some(said) if found.as_deref() != Some(said) => Err(refuse(
            "times.log is not the one run.txt names: it was cut, changed or taken away",
            format!(
                "dir={}, said={said}, found={}",
                dir.display(),
                found.as_deref().unwrap_or("none")
            ),
        )),
        _ => Ok(times),
    }
}

/// A harness run directory (`om-loop --out`), with its log replayed.
pub struct LoopRun {
    pub dir: PathBuf,
    pub plan: LoopPlan,
    pub log: LoopLog,
    /// The transcript's request files, in order.
    pub transcript: Vec<PathBuf>,
    /// When its model calls happened, when the run was timed.
    pub times: Option<Times>,
}

impl LoopRun {
    pub fn open(dir: &Path) -> Result<LoopRun, OmError> {
        // Packet STEP: the calls before that turn were served to another
        // run, whose transcript and server record have them.
        if dir.join(om_harness::FILE_FROM).exists() {
            return Err(refuse(
                "the harness run was started from a turn of another run, and such a run cannot be sealed yet",
                format!("dir={}", dir.display()),
            ));
        }
        let plan = LoopPlan::decode(&read(dir, "plan.bin")?)?;
        if !plan.parts().policy.sealed {
            return Err(refuse(
                "the harness run's plan is not sealed: run it with `om-loop --seal`",
                format!("dir={}", dir.display()),
            ));
        }
        let head_text = String::from_utf8_lossy(&read(dir, "loop.head")?).to_string();
        let head = unhex(head_text.trim()).map(Digest32).ok_or_else(|| {
            refuse(
                "loop.head is not 64 lowercase hex digits",
                format!("dir={}", dir.display()),
            )
        })?;
        let log = LoopLog::read_verified(&dir.join("loop.log"), head)?;
        let store = DirStore::open_recorded(dir.join("store"))?;
        let again = replay_loop(&plan, &log, &store)?;
        if again.log.head() != head {
            return Err(refuse(
                "replaying the harness run gives another chain",
                format!("recorded={head}, replayed={}", again.log.head()),
            ));
        }
        let transcript = requests(dir)?;
        let times = harness_times(dir, sha(&[&plan.encode()]))?;
        if let Some(t) = times.as_ref().filter(|t| !t.closed) {
            return Err(refuse(
                "the harness run closed and its times log did not: frames were cut",
                format!(
                    "dir={}, frames={}, torn_bytes={}",
                    dir.display(),
                    t.frames.len(),
                    t.torn
                ),
            ));
        }
        Ok(LoopRun {
            times,
            dir: dir.to_path_buf(),
            plan,
            log,
            transcript,
        })
    }

    fn plan_digest(&self) -> Result<Digest32, OmError> {
        match self.log.entries().first().map(|e| &e.body().kind) {
            Some(EntryKind::Open { plan, .. }) => Ok(*plan),
            _ => Err(refuse(
                "the loop log does not open with an Open entry",
                "entry=0",
            )),
        }
    }
}

/// Joins a harness run to the server runs that served it (see the module
/// docs for the four facts) and returns the body a seal binds.
pub fn build(run: &LoopRun, servers: &[ServerRun]) -> Result<SealBody, OmError> {
    let records: Vec<SealedRecord> = servers
        .iter()
        .map(|s| SealedRecord {
            record: s.id.record,
            identity: s.id.identity,
            activation: s.id.activation,
            manifest: s.record_digest(),
            unclosed: s.unclosed.is_some(),
            edge_head: s.edge.head(),
            edge_frames: s.edge.frames.len() as u64,
            times: s.times.as_ref().map(|t| t.head),
        })
        .collect();
    for (k, r) in records.iter().enumerate() {
        if records[..k].iter().any(|o| o.record == r.record) {
            return Err(refuse(
                "the same server run is given twice",
                format!("record={}", r.record),
            ));
        }
    }
    let bodies: Vec<Digest32> = run
        .transcript
        .iter()
        .map(|p| std::fs::read(p).map(|b| body_digest(&b)))
        .collect::<Result<_, _>>()
        .map_err(|e| refuse("cannot read a transcript request", format!("error=\"{e}\"")))?;
    if let Some(t) = &run.times {
        // A call whose request could not be written has no exchange.
        let timed = t
            .calls()
            .map(|(_, c)| c.request)
            .filter(|d| *d != Digest32::ZERO);
        if !timed.eq(bodies.iter().copied()) {
            return Err(refuse(
                "the calls of times.log are not the transcript's requests, in order",
                format!(
                    "dir={}, calls={}, requests={}",
                    run.dir.display(),
                    t.calls().count(),
                    bodies.len()
                ),
            ));
        }
    }
    let mut next_transcript = 0usize;
    let mut calls = Vec::new();
    for e in run.log.entries() {
        let EntryKind::Sealed {
            turn,
            attempt,
            request_id,
            at,
        } = &e.body().kind
        else {
            continue;
        };
        let place = format!("turn={turn}, attempt={attempt}");
        let at = match at {
            None => None,
            Some((record, ticket)) => {
                let Some(k) = records.iter().position(|r| r.record == *record) else {
                    return Err(refuse(
                        "a call names a server record no given directory holds",
                        format!("{place}, record={record}"),
                    ));
                };
                let s = &servers[k];
                let frame: &EdgeFrame = s.edge.by_ticket(*ticket).ok_or_else(|| {
                    refuse(
                        "the server's admission log has no frame for the call's ticket",
                        format!("{place}, ticket={ticket}, dir={}", s.dir.display()),
                    )
                })?;
                if Some(frame.edge_id) != *request_id {
                    return Err(refuse(
                        "the call's request id is not the edge id the server admitted under its ticket",
                        format!("{place}, ticket={ticket}, recorded={request_id:?}, edge={}", frame.edge_id),
                    ));
                }
                let Some(i) = bodies[next_transcript..]
                    .iter()
                    .position(|b| *b == frame.body)
                else {
                    return Err(refuse(
                        "no later transcript request has the body the server received",
                        format!(
                            "{place}, ticket={ticket}, body={}, from={next_transcript}",
                            frame.body
                        ),
                    ));
                };
                let transcript = next_transcript + i;
                next_transcript = transcript + 1;
                let prompt = s.admitted_prompt(*ticket).ok_or_else(|| match &s.unclosed {
                    None => refuse(
                        "the server's input log admitted no request under the call's ticket",
                        format!("{place}, ticket={ticket}"),
                    ),
                    Some(c) => refuse(
                        "the call was admitted past the last checkpoint of an unclosed server run: its record died with the server",
                        format!("{place}, ticket={ticket}, dir={}, checkpoint={}", s.dir.display(), c.seq),
                    ),
                })?;
                if prompt_digest(prompt) != frame.prompt
                    || prompt.len() as u32 != frame.prompt_tokens
                {
                    return Err(refuse(
                        "the prompt the scheduler admitted is not the prompt the edge recorded",
                        format!(
                            "{place}, ticket={ticket}, tokens={}, frame_tokens={}",
                            prompt.len(),
                            frame.prompt_tokens
                        ),
                    ));
                }
                Some(ServedAt {
                    record: k as u16,
                    ticket: *ticket,
                    frame: frame.digest,
                    transcript: transcript as u32,
                    core: s
                        .closed(*ticket)
                        .map(|r| Entry::Request(r.clone()).digest()),
                })
            }
        };
        calls.push(SealedCall {
            turn: *turn,
            attempt: *attempt,
            request_id: *request_id,
            at,
        });
    }
    Ok(SealBody {
        plan: run.plan_digest()?,
        loop_head: run.log.head(),
        loop_entries: run.log.entries().len() as u64,
        times: run.times.as_ref().map(|t| t.head),
        records,
        calls,
    })
}

/// What [`verify`] checked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verified {
    pub body_digest: Digest32,
    pub calls: usize,
    pub served: usize,
    pub closed: usize,
    pub signatures: usize,
    /// Requests the given servers admitted that no call of this run names:
    /// another client's, or a call this run does not own up to. The seal
    /// cannot tell which, so it says how many.
    pub unclaimed: usize,
}

/// Checks a stored seal against both sides with no trusted key: every
/// signature it carries is refused as by a key the caller does not trust.
/// See [`verify_trusting`].
pub fn verify(
    seal_bytes: &[u8],
    run: &LoopRun,
    servers: &[ServerRun],
    required: Requirement,
) -> Result<Verified, OmError> {
    verify_trusting(seal_bytes, run, servers, required, &[])
}

/// Checks a stored seal against both sides: decodes it, checks every
/// signature against `trusted` and the list against `required`, rebuilds
/// the body and names the first field that differs.
pub fn verify_trusting(
    seal_bytes: &[u8],
    run: &LoopRun,
    servers: &[ServerRun],
    required: Requirement,
    trusted: &[TrustedKey],
) -> Result<Verified, OmError> {
    let seal = Seal::decode(seal_bytes)?;
    check_signatures(&seal, &required, trusted)?;
    check_body(&seal, run, servers)?;
    let claimed: BTreeSet<Digest32> = seal
        .body
        .calls
        .iter()
        .filter_map(|c| c.at.as_ref().map(|a| a.frame))
        .collect();
    let admitted: usize = servers.iter().map(|s| s.edge.frames.len()).sum();
    Ok(Verified {
        body_digest: seal.body.digest(),
        calls: seal.body.calls.len(),
        served: seal.body.calls.iter().filter(|c| c.at.is_some()).count(),
        closed: seal
            .body
            .calls
            .iter()
            .filter(|c| c.at.as_ref().is_some_and(|a| a.core.is_some()))
            .count(),
        signatures: seal.auth.len(),
        // Every claimed frame was found in one of these logs by the rebuild.
        unclaimed: admitted - claimed.len(),
    })
}

/// Every entry of the list against `trusted`, then the list against
/// `required`.
fn check_signatures(
    seal: &Seal,
    required: &Requirement,
    trusted: &[TrustedKey],
) -> Result<(), OmError> {
    let body = seal.body.digest();
    for a in &seal.auth {
        auth::check(a, body, trusted)?;
    }
    match required {
        Requirement::Unsigned => {}
        Requirement::Signed if seal.auth.is_empty() => {
            return Err(refuse(
                "a signed seal was required and this one carries no signature",
                "auth_count=0",
            ))
        }
        Requirement::Signed => {}
        Requirement::All(algs) => {
            if algs.is_empty() {
                return Err(refuse(
                    "a requirement that names no algorithm; say unsigned or signed",
                    "algs=0",
                ));
            }
            for alg in algs {
                auth::signature_len(*alg).ok_or_else(|| {
                    refuse(
                        "a requirement names an algorithm number that is not in the table",
                        format!("alg={alg}"),
                    )
                })?;
                if !seal.auth.iter().any(|a| a.alg == *alg) {
                    return Err(refuse(
                        "a signature of an algorithm the caller requires is missing",
                        format!(
                            "alg={alg} {}, entries={}",
                            auth::alg_name(*alg),
                            seal.auth.len()
                        ),
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Rebuilds the body from both sides and names the first field that differs
/// from the stored one.
fn check_body(seal: &Seal, run: &LoopRun, servers: &[ServerRun]) -> Result<(), OmError> {
    let rebuilt = build(run, servers)?;
    let stored = fields(&seal.body);
    let now = fields(&rebuilt);
    for (k, (name, bytes)) in stored.iter().enumerate() {
        match now.get(k) {
            Some((n2, b2)) if n2 == name && b2 == bytes => {}
            Some((n2, _)) => {
                return Err(refuse(
                    "the seal differs from what the two sides give",
                    format!("field={name}, rebuilt_field={n2}"),
                ))
            }
            None => {
                return Err(refuse(
                    "the seal holds more than the two sides give",
                    format!("field={name}"),
                ))
            }
        }
    }
    if let Some((name, _)) = now.get(stored.len()) {
        return Err(refuse(
            "the two sides give more than the seal holds",
            format!("field={name}"),
        ));
    }
    Ok(())
}

/// Adds `signer`'s signature to a stored seal, after rebuilding its body
/// from both sides: a key never vouches for a body it did not check. The
/// entries already there are kept as they are (they sign the same body).
/// Refuses a body that differs, a second entry by the same key, and a list
/// that would pass 255 entries. Returns the new seal's bytes.
pub fn sign(
    seal_bytes: &[u8],
    run: &LoopRun,
    servers: &[ServerRun],
    signer: &Signer,
) -> Result<Vec<u8>, OmError> {
    let mut seal = Seal::decode(seal_bytes)?;
    check_body(&seal, run, servers)?;
    if seal
        .auth
        .iter()
        .any(|a| a.alg == signer.alg && a.key_id == signer.key_id)
    {
        return Err(refuse(
            "this key has signed this seal already",
            format!(
                "alg={}, key_id={}",
                signer.alg,
                om_ir::digest::hex(&signer.key_id)
            ),
        ));
    }
    if seal.auth.len() >= usize::from(u8::MAX) {
        return Err(refuse(
            "the signature list is full",
            format!("entries={}", seal.auth.len()),
        ));
    }
    seal.auth.push(signer.sign(seal.body.digest())?);
    Ok(seal.encode())
}

/// The server side of each call of one turn: the core receipt's counts.
pub fn steps(body: &SealBody, servers: &[ServerRun], turn: u32) -> Vec<String> {
    let mut out = Vec::new();
    for c in body.calls.iter().filter(|c| c.turn == turn) {
        let line = match &c.at {
            None => format!(
                "turn={} attempt={} request_id={:?} served_at=none",
                c.turn, c.attempt, c.request_id
            ),
            Some(a) => {
                let s = &servers[usize::from(a.record)];
                match s.closed(a.ticket) {
                    None => format!(
                        "turn={} attempt={} ticket={} record={} closed=no",
                        c.turn, c.attempt, a.ticket, s.id.record
                    ),
                    Some(r) => {
                        let b = r.body();
                        format!(
                            "turn={} attempt={} ticket={} record={} prompt_tokens={} steps={} output_tokens={} stop={:?} receipt={}",
                            c.turn,
                            c.attempt,
                            a.ticket,
                            s.id.record,
                            b.prompt_tokens,
                            b.step_count,
                            b.output_tokens,
                            b.stop,
                            Entry::Request(r.clone()).digest()
                        )
                    }
                }
            }
        };
        out.push(line);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::requests;

    #[test]
    fn requests_are_in_the_order_of_their_numbers_past_999() {
        let dir = std::env::temp_dir().join(format!("om-seal-requests-{}", std::process::id()));
        let at = dir.join("transcript");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&at).unwrap();
        let name = |n: usize| at.join(format!("{n:03}-request.json"));
        for n in 1..=1002 {
            std::fs::write(name(n), "").unwrap();
        }
        std::fs::write(at.join("001-response.body"), "").unwrap();
        let want: Vec<_> = (1..=1002).map(name).collect();
        assert_eq!(requests(&dir).unwrap(), want);
        std::fs::remove_file(name(7)).unwrap();
        let e = requests(&dir).unwrap_err().to_string();
        assert!(e.contains("missing") && e.contains("number=7"), "{e}");
        std::fs::write(at.join("7-request.json"), "").unwrap();
        let e = requests(&dir).unwrap_err().to_string();
        assert!(e.contains("has no number"), "{e}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
