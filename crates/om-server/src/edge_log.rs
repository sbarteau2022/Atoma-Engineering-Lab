//! The server's half of the run seal: which run record a reply came from,
//! and which driver ticket each request the edge numbered became.
//!
//! Provenance: written in this repository (2026-12-24, packet SEAL,
//! ONE_MIND.md §8.4.45, from the design "Atoma architecture audit and five
//! signature implementations", task SEAL-3). The append-then-fsync framing is
//! the relay record's (`relay.rs`, `Record::append`) and the journal's
//! (`om_drive::journal`). No source file is carried.
//!
//! # Why the edge needs its own log
//!
//! The edge numbers every request it takes (`x-om-request-id`), including
//! those it refuses before the driver sees them, and the numbering starts
//! again at 1 in every process. The run record (`om_drive::run`) knows only
//! the driver's tickets. So a harness that kept the edge's number could not
//! say which record served a call, nor which request of that record it was.
//! Two files close that gap; both are written into the run directory beside
//! the run record and neither changes a byte of it:
//!
//! | File | Content |
//! |---|---|
//! | `record-id.bin` | the record's id: drawn once at start, so two runs never share one, even of the same plan on the same machine |
//! | `edge.log` | one frame per request the driver admitted: the edge's number, the driver's ticket, the sign-in decision that let it in, the digest of the HTTP body and of the prompt's tokens, chained |
//!
//! Every reply of a request the driver admitted carries `x-om-record` (the
//! id, hex) and `x-om-ticket` (the ticket), so the client can keep them.
//!
//! # Encodings
//!
//! Integers are little endian.
//!
//! ```text
//! record_id = "om-server-record-id" (19 bytes) version:u16 (=1)
//!             record:32 identity:32 activation:32 digest:32
//! record    = SHA-256( "om-server-record-v1" 0x00 || nonce:32 || identity || activation )
//! digest    = SHA-256( "om-server-record-id-digest-v1" 0x00 || every byte before it )
//!
//! edge_log  = header frame*
//! header    = "om-server-edge-log" (18 bytes) version:u16 (=2) record:32
//! frame     = seq:u64 (1, 2, ...) edge_id:u64 ticket:u64
//!             gate:u8 (1 none, 2 decided) decision_seq:u64 decision:32
//!             body:32 prompt:32 prompt_tokens:u32 prev:32 digest:32
//! prompt    = SHA-256( every prompt token as u32 )
//! prev      = the previous frame's digest; the record id for the first
//! digest    = SHA-256( "om-server-edge-frame-v2" 0x00 || every frame byte before it )
//! ```
//!
//! `decision_seq` and `decision` are the number and the digest of the frame
//! that let the request in, in the log of the server's gate (`--auth-log`).
//! That digest covers every decision before it, so whoever holds this log's
//! head also holds the gate's log up to the last request served: a cut or a
//! rewrite below that point no longer fits. A server without a gate writes
//! gate 1 and zeros, and one log holds one of the two kinds only.
//!
//! Version 1 (before 2026-12-25) named no decision. It is refused by its
//! number: no log of it was ever kept.
//!
//! The nonce is 32 bytes of the operating system's random source
//! (`om_private::random_32`); a host without
//! one refuses to start by name rather than invent an id. No key is derived
//! from the id: it names a record, it proves nothing.
//!
//! The record id and the ticket are one series for every caller, so a client
//! can count the requests of others between two of its own (as it already
//! could from `x-om-request-id`). That matters once the edge serves more
//! than one client identity.
//!
//! # What a reader concludes
//!
//! [`read_edge_log`] checks the header, the chain and the sequence numbers,
//! and that no ticket, no edge number and no decision occurs twice. A frame cut short is
//! the one a kill can leave (each frame is appended and synced before its
//! client sees a token): it is dropped and counted in [`EdgeLog::torn`].
//! Anything else wrong is refused with the frame's number.
//!
//! # Stated limits
//!
//! - **No key.** As for the run record: the chain detects an edit relative to
//!   a head someone holds ([`EdgeLog::head`], which the seal binds).
//! - **Only admitted requests.** A request the edge refused before the
//!   driver (a full queue, a body over a limit) has no ticket and no frame.
//! - **The cost.** One append and sync per batch of up to 64 ready admissions
//!   on a blocking worker. The bridge waits for durability before forwarding
//!   any token from the batch. A crash can leave a whole prefix and one
//!   incomplete frame. A batch is not an atomic unit of recovery.

use crate::auth::RouteClass;
use crate::engine::Asked;
use crate::record_file::{append_whole, read_regular, MAX_RECORD_BYTES};
use om_gate::verify::visit_frames;
use om_gate::{Principals, Role, Route, Verdict, Who};
use om_ir::digest::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Write;
use std::path::Path;

/// The record id's file in a run directory.
pub const FILE_RECORD_ID: &str = "record-id.bin";
/// The edge's admission log in a run directory.
pub const FILE_EDGE_LOG: &str = "edge.log";

const RECORD_ID_MAGIC: &[u8; 19] = b"om-server-record-id";
const RECORD_ID_VERSION: u16 = 1;
const RECORD_DOMAIN: &[u8] = b"om-server-record-v1";
const RECORD_ID_DIGEST_DOMAIN: &[u8] = b"om-server-record-id-digest-v1";
/// Bytes of `record-id.bin`.
pub const RECORD_ID_LEN: usize = 19 + 2 + 32 * 4;

const EDGE_MAGIC: &[u8; 18] = b"om-server-edge-log";
const EDGE_VERSION: u16 = 2;
const EDGE_FRAME_DOMAIN: &[u8] = b"om-server-edge-frame-v2";
/// The gate tag, the decision's number and its digest.
const GATED_LEN: usize = 1 + 8 + 32;
/// Where they stand in a frame: after `seq`, `edge_id` and `ticket`.
const GATED_AT: usize = 24;
/// Bytes of the edge log's header.
pub const EDGE_HEADER_LEN: usize = 18 + 2 + 32;
/// Bytes of one frame.
pub const EDGE_FRAME_LEN: usize = 8 * 3 + GATED_LEN + 32 * 2 + 4 + 32 * 2;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("server.edge_log: {what} ({detail})"))
}

fn sha(parts: &[&[u8]]) -> Digest32 {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p);
    }
    Digest32(h.finalize().into())
}

/// The digest of a prompt's tokens, as `edge.log` states it.
pub fn prompt_digest(tokens: &[u32]) -> Digest32 {
    let mut h = Sha256::new();
    for t in tokens {
        h.update(t.to_le_bytes());
    }
    Digest32(h.finalize().into())
}

/// The digest of an HTTP request body, as `edge.log` states it.
pub fn body_digest(body: &[u8]) -> Digest32 {
    sha(&[body])
}

/// A run record's id and what it was drawn beside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordId {
    /// The id itself: a digest over a random nonce and the two digests below
    /// (the module's "Encodings").
    pub record: Digest32,
    /// The combined identity digest the run stands for.
    pub identity: Digest32,
    /// The activation digest the run manifest binds.
    pub activation: Digest32,
}

impl RecordId {
    /// Draws a new id from 32 bytes of the operating system's random source.
    pub fn draw(identity: Digest32, activation: Digest32) -> Result<RecordId, OmError> {
        let nonce = om_private::random_32()
            .map_err(|why| refuse("no record id can be drawn", format!("error={why:?}")))?;
        Ok(RecordId::from_nonce(&nonce, identity, activation))
    }

    /// The id a nonce gives (tests and [`RecordId::draw`]).
    pub fn from_nonce(nonce: &[u8; 32], identity: Digest32, activation: Digest32) -> RecordId {
        RecordId {
            record: sha(&[RECORD_DOMAIN, &[0], nonce, &identity.0, &activation.0]),
            identity,
            activation,
        }
    }

    /// The bytes of `record-id.bin`.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(RECORD_ID_LEN);
        out.extend_from_slice(RECORD_ID_MAGIC);
        out.extend_from_slice(&RECORD_ID_VERSION.to_le_bytes());
        out.extend_from_slice(&self.record.0);
        out.extend_from_slice(&self.identity.0);
        out.extend_from_slice(&self.activation.0);
        let d = sha(&[RECORD_ID_DIGEST_DOMAIN, &[0], &out]);
        out.extend_from_slice(&d.0);
        out
    }

    /// Reads `record-id.bin`'s bytes. A wrong length, magic, version or
    /// digest is refused.
    pub fn decode(bytes: &[u8]) -> Result<RecordId, OmError> {
        if bytes.len() != RECORD_ID_LEN {
            return Err(refuse(
                "record-id.bin has the wrong length",
                format!("len={}, need={RECORD_ID_LEN}", bytes.len()),
            ));
        }
        if &bytes[..19] != RECORD_ID_MAGIC {
            return Err(refuse(
                "record-id.bin does not start with its magic",
                "offset=0",
            ));
        }
        let version = u16::from_le_bytes([bytes[19], bytes[20]]);
        if version != RECORD_ID_VERSION {
            return Err(refuse(
                "record-id.bin has an unknown version",
                format!("version={version}, supported={RECORD_ID_VERSION}"),
            ));
        }
        let body = RECORD_ID_LEN - 32;
        let d = sha(&[RECORD_ID_DIGEST_DOMAIN, &[0], &bytes[..body]]);
        if d.0[..] != bytes[body..] {
            return Err(refuse(
                "record-id.bin does not match its own digest",
                format!("offset={body}"),
            ));
        }
        let at = |k: usize| {
            Digest32(
                bytes[21 + 32 * k..53 + 32 * k]
                    .try_into()
                    .expect("32 bytes"),
            )
        };
        Ok(RecordId {
            record: at(0),
            identity: at(1),
            activation: at(2),
        })
    }

    /// Writes `record-id.bin` into `dir`, which must not hold one, and syncs it
    /// and its name. A write that fails leaves no file.
    pub fn write(&self, dir: &Path) -> Result<(), OmError> {
        let path = dir.join(FILE_RECORD_ID);
        om_private::write_new_own(&path, &self.encode()).map_err(|e| io(&path, "cannot write", &e))
    }

    /// Reads and checks `record-id.bin` of `dir`.
    pub fn read(dir: &Path) -> Result<RecordId, OmError> {
        let path = dir.join(FILE_RECORD_ID);
        let bytes =
            read_regular(&path, MAX_RECORD_BYTES).map_err(|e| io(&path, "cannot read", &e))?;
        RecordId::decode(&bytes)
    }
}

fn io(path: &Path, what: &str, e: &std::io::Error) -> OmError {
    refuse(
        &format!(
            "{what} {}",
            path.file_name().and_then(|n| n.to_str()).unwrap_or("?")
        ),
        format!("path={}, error=\"{e}\"", path.display()),
    )
}

/// What the server's gate had to do with a request it served.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gated {
    /// The server had no gate.
    NoGate,
    /// The gate's log holds the decision that let the request in, as frame
    /// `seq` with this digest.
    Decided { seq: u64, digest: Digest32 },
}

/// One admitted request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EdgeFrame {
    /// 1, 2, ... in the order the driver admitted the requests.
    pub seq: u64,
    /// The edge's number (`x-om-request-id`).
    pub edge_id: u64,
    /// The driver's ticket: the request id of the run record.
    pub ticket: u64,
    /// The sign-in decision that let it in.
    pub gated: Gated,
    /// SHA-256 of the HTTP request body as received.
    pub body: Digest32,
    /// [`prompt_digest`] of the tokens submitted.
    pub prompt: Digest32,
    pub prompt_tokens: u32,
    /// The previous frame's digest; the record id for the first.
    pub prev: Digest32,
    /// SHA-256, under the frame domain, of every frame byte before it.
    pub digest: Digest32,
}

fn frame_bytes(f: &EdgeFrame) -> Vec<u8> {
    let mut out = Vec::with_capacity(EDGE_FRAME_LEN);
    out.extend_from_slice(&f.seq.to_le_bytes());
    out.extend_from_slice(&f.edge_id.to_le_bytes());
    out.extend_from_slice(&f.ticket.to_le_bytes());
    let (tag, seq, digest) = match f.gated {
        Gated::NoGate => (1, 0, Digest32::ZERO),
        Gated::Decided { seq, digest } => (2, seq, digest),
    };
    out.push(tag);
    out.extend_from_slice(&u64::to_le_bytes(seq));
    out.extend_from_slice(&digest.0);
    out.extend_from_slice(&f.body.0);
    out.extend_from_slice(&f.prompt.0);
    out.extend_from_slice(&f.prompt_tokens.to_le_bytes());
    out.extend_from_slice(&f.prev.0);
    out
}

fn frame_digest(body: &[u8]) -> Digest32 {
    sha(&[EDGE_FRAME_DOMAIN, &[0], body])
}

/// Reads the [`GATED_LEN`] bytes of a frame.
fn gated_of(b: &[u8]) -> Result<Gated, &'static str> {
    let seq = u64::from_le_bytes(b[1..9].try_into().expect("8 bytes"));
    let digest = Digest32(b[9..41].try_into().expect("32 bytes"));
    match b[0] {
        1 if seq == 0 && digest == Digest32::ZERO => Ok(Gated::NoGate),
        1 => Err("an edge.log frame names a decision of a gate it says there was none of"),
        2 => Ok(Gated::Decided { seq, digest }),
        _ => Err("an edge.log frame has an unknown gate tag"),
    }
}

/// The edge log as it is written: open, appended one frame per admission.
pub struct EdgeWriter {
    file: File,
    next_seq: u64,
    prev: Digest32,
    path: std::path::PathBuf,
    /// Bytes of the header and the whole frames.
    end: u64,
    /// A frame was left part written: a frame after it could not be read.
    torn: bool,
}

impl EdgeWriter {
    /// Creates `edge.log` in `dir`, which must not hold one, with its header,
    /// synced.
    pub fn create(dir: &Path, record: Digest32) -> Result<EdgeWriter, OmError> {
        let path = dir.join(FILE_EDGE_LOG);
        let mut file = om_private::new_own(&path).map_err(|e| io(&path, "cannot create", &e))?;
        let mut header = Vec::with_capacity(EDGE_HEADER_LEN);
        header.extend_from_slice(EDGE_MAGIC);
        header.extend_from_slice(&EDGE_VERSION.to_le_bytes());
        header.extend_from_slice(&record.0);
        file.write_all(&header)
            .and_then(|()| file.sync_all())
            .map_err(|e| io(&path, "cannot write the header of", &e))?;
        Ok(EdgeWriter {
            file,
            next_seq: 1,
            prev: record,
            path,
            end: EDGE_HEADER_LEN as u64,
            torn: false,
        })
    }

    pub fn takes(&self) -> Result<(), OmError> {
        self.takes_n(1)
    }

    /// Bound the bridge's drain before any submission reaches the driver.
    pub(crate) fn batch_limit(&self) -> usize {
        if self.torn {
            return 0;
        }
        let room = MAX_RECORD_BYTES.saturating_sub(self.end) / EDGE_FRAME_LEN as u64;
        room.min(64) as usize
    }

    fn takes_n(&self, n: usize) -> Result<(), OmError> {
        let add = (n as u64).saturating_mul(EDGE_FRAME_LEN as u64);
        let why = if self.torn {
            "edge.log is left with a part of a frame and takes no more"
        } else if self.end.saturating_add(add) > MAX_RECORD_BYTES {
            "edge.log is at the most a record's file may be and takes no more"
        } else {
            return Ok(());
        };
        Err(refuse(why, format!("path={}", self.path.display())))
    }

    /// Appends one admission and syncs it.
    pub fn append(
        &mut self,
        edge_id: u64,
        ticket: u64,
        asked: Asked,
        prompt: &[u32],
    ) -> Result<EdgeFrame, OmError> {
        Ok(self
            .append_batch(&[(edge_id, ticket, asked, prompt)])?
            .expect("one"))
    }

    /// Appends a batch of admissions in one write and one `sync_data` (group
    /// commit). Returns the last appended frame (`None` if empty).
    pub fn append_batch<P: AsRef<[u32]>>(
        &mut self,
        entries: &[(u64, u64, Asked, P)],
    ) -> Result<Option<EdgeFrame>, OmError> {
        if entries.is_empty() {
            return Ok(None);
        }
        self.takes_n(entries.len())?;
        let mut bytes = Vec::with_capacity(entries.len() * EDGE_FRAME_LEN);
        let (mut seq, mut prev, first_seq, mut last) =
            (self.next_seq, self.prev, self.next_seq, None);
        for (edge_id, ticket, asked, prompt) in entries {
            let prompt = prompt.as_ref();
            let prompt_tokens = u32::try_from(prompt.len())
                .map_err(|_| refuse("a prompt has more than 2^32 tokens", prompt.len()))?;
            let mut f = EdgeFrame {
                seq,
                edge_id: *edge_id,
                ticket: *ticket,
                gated: asked.gated,
                body: asked.body,
                prompt: prompt_digest(prompt),
                prompt_tokens,
                prev,
                digest: Digest32::ZERO,
            };
            let start = bytes.len();
            bytes.extend_from_slice(&frame_bytes(&f));
            f.digest = frame_digest(&bytes[start..]);
            bytes.extend_from_slice(&f.digest.0);
            (prev, seq, last) = (f.digest, seq + 1, Some(f));
        }
        append_whole(&mut self.file, self.end, &bytes, || Ok(())).map_err(|e| {
            self.torn = e.left_torn;
            io(
                &self.path,
                &format!("cannot append frame {first_seq} to"),
                &e.why,
            )
        })?;
        (self.end, self.next_seq, self.prev) = (self.end + bytes.len() as u64, seq, prev);
        Ok(last)
    }
}

/// An edge log as read back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EdgeLog {
    pub record: Digest32,
    pub frames: Vec<EdgeFrame>,
    /// Bytes of a last frame cut short, dropped (0 when none).
    pub torn: usize,
}

impl EdgeLog {
    /// The last frame's digest; the record id when there is no frame.
    pub fn head(&self) -> Digest32 {
        self.frames.last().map_or(self.record, |f| f.digest)
    }
}

/// Reads an edge log's bytes (see the module's "What a reader concludes").
pub fn decode_edge_log(bytes: &[u8]) -> Result<EdgeLog, OmError> {
    if bytes.len() < EDGE_HEADER_LEN || &bytes[..18] != EDGE_MAGIC {
        return Err(refuse(
            "edge.log does not start with its header",
            "offset=0",
        ));
    }
    let version = u16::from_le_bytes([bytes[18], bytes[19]]);
    if version != EDGE_VERSION {
        return Err(refuse(
            "edge.log has an unknown version",
            format!("version={version}, supported={EDGE_VERSION}"),
        ));
    }
    let record = Digest32(bytes[20..52].try_into().expect("32 bytes"));
    let rest = &bytes[EDGE_HEADER_LEN..];
    let whole = rest.len() / EDGE_FRAME_LEN;
    let torn = rest.len() % EDGE_FRAME_LEN;
    let mut frames: Vec<EdgeFrame> = Vec::with_capacity(whole);
    let mut prev = record;
    let mut tickets = std::collections::BTreeSet::new();
    let mut edge_ids = std::collections::BTreeSet::new();
    let mut decisions = std::collections::BTreeSet::new();
    for k in 0..whole {
        let b = &rest[k * EDGE_FRAME_LEN..(k + 1) * EDGE_FRAME_LEN];
        let at = format!(
            "frame={}, offset={}",
            k + 1,
            EDGE_HEADER_LEN + k * EDGE_FRAME_LEN
        );
        // Its digest first: a changed byte is named as that, whatever field
        // it is in.
        let (stated, named) = b.split_at(EDGE_FRAME_LEN - 32);
        if frame_digest(stated).0 != *named {
            return Err(refuse("an edge.log frame does not match its digest", at));
        }
        let after = GATED_AT + GATED_LEN;
        let gated = gated_of(&b[GATED_AT..after]).map_err(|e| refuse(e, &at))?;
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().expect("8 bytes"));
        let d_at = |o: usize| Digest32(b[o..o + 32].try_into().expect("32 bytes"));
        let f = EdgeFrame {
            seq: u64_at(0),
            edge_id: u64_at(8),
            ticket: u64_at(16),
            gated,
            body: d_at(after),
            prompt: d_at(after + 32),
            prompt_tokens: u32::from_le_bytes(
                b[after + 64..after + 68].try_into().expect("4 bytes"),
            ),
            prev: d_at(after + 68),
            digest: d_at(after + 100),
        };
        if f.seq != k as u64 + 1 {
            return Err(refuse(
                "edge.log frames are out of sequence",
                format!("{at}, seq={}", f.seq),
            ));
        }
        if f.prev != prev {
            return Err(refuse("edge.log's chain is broken", at));
        }
        if !tickets.insert(f.ticket) {
            return Err(refuse(
                "edge.log names a ticket twice",
                format!("{at}, ticket={}", f.ticket),
            ));
        }
        if !edge_ids.insert(f.edge_id) {
            return Err(refuse(
                "edge.log names an edge number twice",
                format!("{at}, edge_id={}", f.edge_id),
            ));
        }
        if let Gated::Decided { seq, .. } = f.gated {
            if !decisions.insert(seq) {
                return Err(refuse(
                    "edge.log names a sign-in decision twice",
                    format!("{at}, decision={seq}"),
                ));
            }
        }
        let gate = |f: &EdgeFrame| matches!(f.gated, Gated::Decided { .. });
        if frames.last().is_some_and(|before| gate(before) != gate(&f)) {
            return Err(refuse(
                "edge.log is of a server that had a gate and had none",
                at,
            ));
        }
        prev = f.digest;
        frames.push(f);
    }
    Ok(EdgeLog {
        record,
        frames,
        torn,
    })
}

/// Whose requests a run served, by the decisions that let them in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Served {
    /// The run record's id.
    pub record: Digest32,
    /// Each principal's role and name and how many of its requests were
    /// served, by name. `None`: everyone, on a server that names nobody.
    pub by: Vec<(Option<(Role, String)>, u64)>,
}

/// Holds an edge log to the log of the server's gate: every request served
/// names a frame of `gate_log`, by number and digest, and that frame lets a
/// caller of this server in to a route that generates. `gate_log` is checked
/// whole ([`om_gate::verify::verify_frames`]) first.
///
/// A decision with no request behind it is no fault: the body can have been
/// refused, or the client can have left.
pub fn served_by(
    edge: &EdgeLog,
    gate_log: &[u8],
    given: Option<&Principals>,
) -> Result<Served, OmError> {
    let mut named = std::collections::BTreeMap::new();
    for f in &edge.frames {
        let at = format!("frame={}, ticket={}", f.seq, f.ticket);
        match f.gated {
            Gated::Decided { seq, digest } => named.insert(seq, (digest, at)),
            Gated::NoGate => {
                return Err(refuse(
                    "the run's server had no gate, so no sign-in log is of it",
                    at,
                ))
            }
        };
    }
    let mut found = Vec::new();
    let log = visit_frames(gate_log, given, |d, digest| {
        if let Some((want, at)) = named.remove(&d.seq) {
            found.push((d.clone(), digest == want, at));
        }
    })?;
    if let Some((seq, (_, at))) = named.pop_first() {
        return Err(refuse(
            "the sign-in log does not hold a decision that let a served request in: it was cut, \
             it lost its end in a crash, or it is another server's",
            format!("{at}, decision={seq}, decisions={}", log.frames),
        ));
    }
    let mut by = std::collections::BTreeMap::new();
    for (d, same, at) in found {
        let at = format!("{at}, decision={}", d.seq);
        if !same {
            return Err(refuse(
                "the sign-in log holds another decision under the number a served request names",
                at,
            ));
        }
        let of = Some(&log.policy.1).filter(|p| p.edge() == RouteClass::EDGE);
        if of.and_then(|p| p.class(d.route)) != Some(RouteClass::Generate.word()) {
            return Err(refuse(
                "the decision a served request names is for no route that generates",
                at,
            ));
        }
        let who = match d.verdict {
            Verdict::Admit(Who::Anonymous) => None,
            Verdict::Admit(Who::Principal(c)) => {
                let p = of.and_then(|p| p.principal(&c));
                p.map(|p| (p.name().to_string(), p.role()))
            }
            Verdict::Deny(_) => {
                return Err(refuse("the decision a served request names refused it", at))
            }
        };
        let (_, count) = match who {
            None => by.entry(None).or_insert((None, 0u64)),
            Some((name, role)) => by.entry(Some(name)).or_insert((Some(role), 0)),
        };
        *count += 1;
    }
    let tally = |(name, (role, count))| (Option::zip(role, name), count);
    Ok(Served {
        record: edge.record,
        by: by.into_iter().map(tally).collect(),
    })
}

/// Reads `edge.log` of `dir`.
pub fn read_edge_log(dir: &Path) -> Result<EdgeLog, OmError> {
    let path = dir.join(FILE_EDGE_LOG);
    let bytes = read_regular(&path, MAX_RECORD_BYTES).map_err(|e| io(&path, "cannot read", &e))?;
    decode_edge_log(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Tmp(std::path::PathBuf);
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn tmp(name: &str) -> Tmp {
        let p = std::env::temp_dir().join(format!("om-edge-log-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Tmp(p)
    }

    fn id() -> RecordId {
        RecordId::from_nonce(&[7; 32], Digest32([1; 32]), Digest32([2; 32]))
    }

    fn decided(seq: u64) -> Gated {
        let digest = Digest32([seq as u8 + 1; 32]);
        Gated::Decided { seq, digest }
    }

    fn asked(decision: u64, body: &[u8]) -> Asked {
        Asked {
            body: body_digest(body),
            gated: decided(decision),
        }
    }

    /// The bytes of a log of these frames, chained and digested as a forger
    /// with the format in hand would.
    fn forged(all: &[Gated]) -> Vec<u8> {
        let mut out = EDGE_MAGIC.to_vec();
        out.extend(EDGE_VERSION.to_le_bytes());
        out.extend(id().record.0);
        let mut prev = id().record;
        for (k, gated) in (1u64..).zip(all) {
            let body = frame_bytes(&EdgeFrame {
                seq: k,
                edge_id: k,
                ticket: k,
                gated: *gated,
                body: body_digest(b"x"),
                prompt: prompt_digest(&[1]),
                prompt_tokens: 1,
                prev,
                digest: Digest32::ZERO,
            });
            prev = frame_digest(&body);
            out.extend(body);
            out.extend(prev.0);
        }
        out
    }

    #[test]
    fn a_log_that_cannot_be_cut_back_takes_no_more_frames() {
        let d = tmp("stuck");
        let mut w = EdgeWriter::create(&d.0, Digest32::ZERO).unwrap();
        // A handle that can neither write nor cut.
        w.file = File::open(d.0.join(FILE_EDGE_LOG)).unwrap();
        assert!(w.append(1, 1, asked(1, b"a"), &[1]).is_err());
        let said = w.append(2, 2, asked(2, b"b"), &[1]).unwrap_err();
        assert!(said.to_string().contains("takes no more"), "{said}");
    }

    /// Every rule about the decision a frame names, on whole logs whose chain
    /// and digests hold.
    #[test]
    fn a_frame_says_which_decision_let_it_in_or_that_there_was_no_gate() {
        let said = |bytes: &[u8]| decode_edge_log(bytes).unwrap_err().to_string();
        let two = decode_edge_log(&forged(&[decided(7), decided(3)])).unwrap();
        assert_eq!(two.frames[1].gated, decided(3), "in any order");
        for (all, words) in [
            (&[decided(7), decided(7)][..], "a sign-in decision twice"),
            (&[decided(7), Gated::NoGate], "had a gate and had none"),
            (&[Gated::NoGate, decided(7)], "had a gate and had none"),
        ] {
            assert!(said(&forged(all)).contains(words), "{words}");
        }
        let mut first = forged(&[decided(7)]);
        first[18] = 1;
        assert!(said(&first).contains("unknown version"));
        // A log with no gate that names one anyway, and a tag nobody writes.
        let none = forged(&[Gated::NoGate]);
        let at = EDGE_HEADER_LEN + GATED_AT;
        for (offset, value, words) in [
            (0, 3, "unknown gate tag"),
            (0, 0, "unknown gate tag"),
            (1, 1, "a decision of a gate it says there was none of"),
            (40, 1, "a decision of a gate it says there was none of"),
        ] {
            let mut bad = none.clone();
            bad[at + offset] = value;
            let end = bad.len() - 32;
            let d = frame_digest(&bad[EDGE_HEADER_LEN..end]);
            bad[end..].copy_from_slice(&d.0);
            assert!(said(&bad).contains(words), "{offset} {value}");
        }
    }

    #[test]
    fn a_record_id_round_trips_and_a_flipped_byte_is_refused() {
        let r = id();
        let b = r.encode();
        assert_eq!(b.len(), RECORD_ID_LEN);
        assert_eq!(RecordId::decode(&b).unwrap(), r);
        for k in [0, 20, 40, RECORD_ID_LEN - 1] {
            let mut bad = b.clone();
            bad[k] ^= 1;
            assert!(RecordId::decode(&bad).is_err(), "byte {k}");
        }
        // Two nonces, two ids.
        let other = RecordId::from_nonce(&[8; 32], r.identity, r.activation);
        assert_ne!(other.record, r.record);
    }

    #[test]
    fn drawn_ids_differ() {
        let a = RecordId::draw(Digest32::ZERO, Digest32::ZERO).unwrap();
        let b = RecordId::draw(Digest32::ZERO, Digest32::ZERO).unwrap();
        assert_ne!(a.record, b.record);
    }

    #[test]
    fn an_edge_log_reads_back_and_a_torn_tail_is_dropped() {
        let d = tmp("round");
        let r = id();
        r.write(&d.0).unwrap();
        let mut w = EdgeWriter::create(&d.0, r.record).unwrap();
        let a = w.append(3, 1, asked(4, b"one"), &[1, 2, 3]).unwrap();
        let b = w.append(5, 2, asked(9, b"two"), &[4]).unwrap();
        assert_eq!(a.gated, decided(4));
        let log = read_edge_log(&d.0).unwrap();
        assert_eq!(log.record, r.record);
        assert_eq!(log.frames, vec![a, b]);
        assert_eq!(log.head(), b.digest);
        let ids: Vec<(u64, u64)> = log.frames.iter().map(|f| (f.edge_id, f.ticket)).collect();
        assert_eq!(ids, [(3, 1), (5, 2)]);
        assert_eq!(log.frames[0].prompt, prompt_digest(&[1, 2, 3]));
        assert_eq!(RecordId::read(&d.0).unwrap(), r);
        // A kill mid-append leaves a part of a frame: dropped, counted.
        let mut bytes = std::fs::read(d.0.join(FILE_EDGE_LOG)).unwrap();
        bytes.extend_from_slice(&[9; 40]);
        let cut = decode_edge_log(&bytes).unwrap();
        assert_eq!(cut.frames.len(), 2);
        assert_eq!(cut.torn, 40);
        // A second record id in the same directory is refused.
        assert!(r.write(&d.0).is_err());
    }

    #[test]
    fn every_edit_of_a_whole_frame_is_refused_by_name() {
        let d = tmp("edit");
        let mut w = EdgeWriter::create(&d.0, id().record).unwrap();
        w.append(1, 1, asked(0, b"a"), &[1]).unwrap();
        w.append(2, 2, asked(1, b"b"), &[2]).unwrap();
        let bytes = std::fs::read(d.0.join(FILE_EDGE_LOG)).unwrap();
        for k in EDGE_HEADER_LEN..bytes.len() {
            let mut bad = bytes.clone();
            bad[k] ^= 0x10;
            let e = decode_edge_log(&bad).unwrap_err().to_string();
            assert!(e.contains("edge.log"), "{k}: {e}");
        }
        // Swapping the tickets of the two frames, digests recomputed as a
        // forger would, still breaks the chain at frame 2.
        let mut swapped = bytes.clone();
        let f1 = EDGE_HEADER_LEN;
        let f2 = EDGE_HEADER_LEN + EDGE_FRAME_LEN;
        swapped[f1 + 16..f1 + 24].copy_from_slice(&2u64.to_le_bytes());
        swapped[f2 + 16..f2 + 24].copy_from_slice(&1u64.to_le_bytes());
        let d1 = frame_digest(&swapped[f1..f1 + EDGE_FRAME_LEN - 32]);
        swapped[f1 + EDGE_FRAME_LEN - 32..f1 + EDGE_FRAME_LEN].copy_from_slice(&d1.0);
        let e = decode_edge_log(&swapped).unwrap_err().to_string();
        assert!(e.contains("frame=2"), "{e}");
    }

    #[test]
    fn group_commit_preserves_the_chain_across_batches_and_a_torn_final_frame() {
        let d = tmp("group");
        let mut w = EdgeWriter::create(&d.0, id().record).unwrap();
        assert_eq!(w.batch_limit(), 64);
        let entries: Vec<_> = (1..=64).map(|i| (i, i, asked(i, b"x"), [1u32])).collect();
        assert!(w.append_batch(&entries[..0]).unwrap().is_none());
        assert_eq!(w.append_batch(&entries).unwrap().unwrap().seq, 64);
        w.append(65, 65, asked(65, b"x"), &[1]).unwrap();
        let bytes = std::fs::read(d.0.join(FILE_EDGE_LOG)).unwrap();
        assert_eq!(bytes, forged(&(1..=65).map(decided).collect::<Vec<_>>()));
        let cut = decode_edge_log(&bytes[..bytes.len() - 1]).unwrap();
        assert_eq!(cut.frames.len(), 64);
        assert_ne!(cut.torn, 0);
    }

    /// A frame that would pass the most a record's file may be is refused:
    /// the log would no longer be read.
    #[test]
    fn a_log_at_the_most_a_file_may_be_takes_no_more_frames() {
        let d = tmp("full");
        let mut w = EdgeWriter::create(&d.0, id().record).unwrap();
        w.end = MAX_RECORD_BYTES - EDGE_FRAME_LEN as u64;
        assert_eq!(w.batch_limit(), 1);
        assert!(w
            .append_batch(&[(1, 1, asked(1, b"x"), [1]), (2, 2, asked(2, b"x"), [1])])
            .is_err());
        assert_eq!(w.batch_limit(), 1);
        w.append(1, 1, asked(1, b"last"), &[1]).unwrap();
        assert_eq!(w.batch_limit(), 0);
        let said = w.append(2, 2, asked(2, b"over"), &[1]).unwrap_err();
        assert!(said.to_string().contains("takes no more"), "{said}");
    }
}
