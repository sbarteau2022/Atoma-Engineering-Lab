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
//! | `edge.log` | one frame per request the driver admitted: the edge's number, the driver's ticket, the digest of the HTTP body and of the prompt's tokens, chained |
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
//! header    = "om-server-edge-log" (18 bytes) version:u16 (=1) record:32
//! frame     = seq:u64 (1, 2, ...) edge_id:u64 ticket:u64
//!             body:32 prompt:32 prompt_tokens:u32 prev:32 digest:32
//! prompt    = SHA-256( every prompt token as u32 )
//! prev      = the previous frame's digest; the record id for the first
//! digest    = SHA-256( "om-server-edge-frame-v1" 0x00 || every frame byte before it )
//! ```
//!
//! The nonce is 32 bytes of the operating system's random source
//! (`/dev/urandom`, which must open as a character device); a host without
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
//! and that no ticket and no edge number occurs twice. A frame cut short is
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
//! - **The cost.** One append and one sync per admitted request, on the
//!   bridge task, before the request's first token can reach its client. Not
//!   measured.

use om_ir::digest::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
// Both files are this account's own (0600), as the security packet asks of
// a run directory's files.
use std::os::unix::fs::OpenOptionsExt;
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
const EDGE_VERSION: u16 = 1;
const EDGE_FRAME_DOMAIN: &[u8] = b"om-server-edge-frame-v1";
/// Bytes of the edge log's header.
pub const EDGE_HEADER_LEN: usize = 18 + 2 + 32;
/// Bytes of one frame.
pub const EDGE_FRAME_LEN: usize = 8 * 3 + 32 * 2 + 4 + 32 * 2;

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
    pub record: Digest32,
    /// The combined identity digest the run stands for.
    pub identity: Digest32,
    /// The activation digest the run manifest binds.
    pub activation: Digest32,
}

impl RecordId {
    /// Draws a new id from 32 bytes of the operating system's random source.
    pub fn draw(identity: Digest32, activation: Digest32) -> Result<RecordId, OmError> {
        use std::os::unix::fs::FileTypeExt;
        let mut nonce = [0u8; 32];
        let cannot = |e: std::io::Error| {
            refuse(
                "cannot read 32 bytes of /dev/urandom for the record id; none is invented",
                format!("error=\"{e}\""),
            )
        };
        let mut f = File::open("/dev/urandom").map_err(cannot)?;
        // A plain file planted at the path would give a chosen, repeatable id.
        let kind = f.metadata().map_err(cannot)?.file_type();
        if !kind.is_char_device() {
            return Err(refuse(
                "/dev/urandom is not a character device; the record id is not drawn from it",
                format!("file_type={kind:?}"),
            ));
        }
        f.read_exact(&mut nonce).map_err(cannot)?;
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

    /// Writes `record-id.bin` into `dir`, which must not hold one, and syncs it.
    pub fn write(&self, dir: &Path) -> Result<(), OmError> {
        let path = dir.join(FILE_RECORD_ID);
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .map_err(|e| io(&path, "cannot create", &e))?;
        f.write_all(&self.encode())
            .and_then(|()| f.sync_all())
            .map_err(|e| io(&path, "cannot write", &e))
    }

    /// Reads and checks `record-id.bin` of `dir`.
    pub fn read(dir: &Path) -> Result<RecordId, OmError> {
        let path = dir.join(FILE_RECORD_ID);
        let bytes = std::fs::read(&path).map_err(|e| io(&path, "cannot read", &e))?;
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

/// One admitted request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EdgeFrame {
    /// 1, 2, ... in the order the driver admitted the requests.
    pub seq: u64,
    /// The edge's number (`x-om-request-id`).
    pub edge_id: u64,
    /// The driver's ticket: the request id of the run record.
    pub ticket: u64,
    /// SHA-256 of the HTTP request body as received.
    pub body: Digest32,
    /// [`prompt_digest`] of the tokens submitted.
    pub prompt: Digest32,
    pub prompt_tokens: u32,
    pub prev: Digest32,
    pub digest: Digest32,
}

fn frame_bytes(f: &EdgeFrame) -> Vec<u8> {
    let mut out = Vec::with_capacity(EDGE_FRAME_LEN);
    out.extend_from_slice(&f.seq.to_le_bytes());
    out.extend_from_slice(&f.edge_id.to_le_bytes());
    out.extend_from_slice(&f.ticket.to_le_bytes());
    out.extend_from_slice(&f.body.0);
    out.extend_from_slice(&f.prompt.0);
    out.extend_from_slice(&f.prompt_tokens.to_le_bytes());
    out.extend_from_slice(&f.prev.0);
    out
}

fn frame_digest(body: &[u8]) -> Digest32 {
    sha(&[EDGE_FRAME_DOMAIN, &[0], body])
}

/// The edge log as it is written: open, appended one frame per admission.
pub struct EdgeWriter {
    file: File,
    next_seq: u64,
    prev: Digest32,
    path: std::path::PathBuf,
}

impl EdgeWriter {
    /// Creates `edge.log` in `dir`, which must not hold one, with its header,
    /// synced.
    pub fn create(dir: &Path, record: Digest32) -> Result<EdgeWriter, OmError> {
        let path = dir.join(FILE_EDGE_LOG);
        let mut file = OpenOptions::new()
            .append(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .map_err(|e| io(&path, "cannot create", &e))?;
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
        })
    }

    /// Appends one admission and syncs it. The frame is on disk when this
    /// returns `Ok`.
    pub fn append(
        &mut self,
        edge_id: u64,
        ticket: u64,
        body: Digest32,
        prompt: &[u32],
    ) -> Result<EdgeFrame, OmError> {
        let prompt_tokens = u32::try_from(prompt.len())
            .map_err(|_| refuse("a prompt has more than 2^32 tokens", prompt.len()))?;
        let mut f = EdgeFrame {
            seq: self.next_seq,
            edge_id,
            ticket,
            body,
            prompt: prompt_digest(prompt),
            prompt_tokens,
            prev: self.prev,
            digest: Digest32::ZERO,
        };
        let mut bytes = frame_bytes(&f);
        f.digest = frame_digest(&bytes);
        bytes.extend_from_slice(&f.digest.0);
        self.file
            .write_all(&bytes)
            .and_then(|()| self.file.sync_data())
            .map_err(|e| io(&self.path, &format!("cannot append frame {} to", f.seq), &e))?;
        self.next_seq += 1;
        self.prev = f.digest;
        Ok(f)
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

    /// The frame of a ticket.
    pub fn by_ticket(&self, ticket: u64) -> Option<&EdgeFrame> {
        self.frames.iter().find(|f| f.ticket == ticket)
    }

    /// The frame of an edge number.
    pub fn by_edge_id(&self, edge_id: u64) -> Option<&EdgeFrame> {
        self.frames.iter().find(|f| f.edge_id == edge_id)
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
    for k in 0..whole {
        let b = &rest[k * EDGE_FRAME_LEN..(k + 1) * EDGE_FRAME_LEN];
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().expect("8 bytes"));
        let d_at = |o: usize| Digest32(b[o..o + 32].try_into().expect("32 bytes"));
        let f = EdgeFrame {
            seq: u64_at(0),
            edge_id: u64_at(8),
            ticket: u64_at(16),
            body: d_at(24),
            prompt: d_at(56),
            prompt_tokens: u32::from_le_bytes(b[88..92].try_into().expect("4 bytes")),
            prev: d_at(92),
            digest: d_at(124),
        };
        let at = format!(
            "frame={}, offset={}",
            k + 1,
            EDGE_HEADER_LEN + k * EDGE_FRAME_LEN
        );
        if f.seq != k as u64 + 1 {
            return Err(refuse(
                "edge.log frames are out of sequence",
                format!("{at}, seq={}", f.seq),
            ));
        }
        if f.prev != prev {
            return Err(refuse("edge.log's chain is broken", at));
        }
        if frame_digest(&b[..EDGE_FRAME_LEN - 32]) != f.digest {
            return Err(refuse("an edge.log frame does not match its digest", at));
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
        prev = f.digest;
        frames.push(f);
    }
    Ok(EdgeLog {
        record,
        frames,
        torn,
    })
}

/// Reads `edge.log` of `dir`.
pub fn read_edge_log(dir: &Path) -> Result<EdgeLog, OmError> {
    let path = dir.join(FILE_EDGE_LOG);
    let bytes = std::fs::read(&path).map_err(|e| io(&path, "cannot read", &e))?;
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
        let a = w.append(3, 1, body_digest(b"one"), &[1, 2, 3]).unwrap();
        let b = w.append(5, 2, body_digest(b"two"), &[4]).unwrap();
        let log = read_edge_log(&d.0).unwrap();
        assert_eq!(log.record, r.record);
        assert_eq!(log.frames, vec![a, b]);
        assert_eq!(log.head(), b.digest);
        assert_eq!(log.by_edge_id(5).unwrap().ticket, 2);
        assert_eq!(log.by_ticket(1).unwrap().prompt, prompt_digest(&[1, 2, 3]));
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
        w.append(1, 1, body_digest(b"a"), &[1]).unwrap();
        w.append(2, 2, body_digest(b"b"), &[2]).unwrap();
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
}
