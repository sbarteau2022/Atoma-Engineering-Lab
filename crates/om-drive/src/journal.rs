//! A run written as it goes: every step's new log frames and a checkpoint
//! after them, appended to one file with one sync, so a run that faults or is
//! killed leaves a record that verifies up to its last checkpoint.
//!
//! Provenance: written in this repository (2026-12-23, packet WAL-1,
//! ONE_MIND.md §8.4.35, from audit finding B1 of
//! `/mnt/project-files/audit/master-todo-2026-12-23.md` server items 2, 3).
//! The append-then-fsync pattern is the relay record's (`om-server`
//! `relay.rs`, `Record::append`). Revision 2 (2026-12-24, packet WAL-2): the
//! frames go into the journal itself, a redo log as in SQLite's WAL or
//! PostgreSQL's, so a checkpoint costs one sync instead of up to six. No
//! source file is carried.
//!
//! # Files
//!
//! While the run is open its directory holds the files fixed at open (the
//! width seeds and the activation, when the run has them) and:
//!
//! | File | Content |
//! |---|---|
//! | `checkpoints.log` | the journal: the five log headers, then records, each the frames each log gained and a [`Checkpoint`]: one at open, one per step (or per `every` steps), one when the submits, cancels and ticks since the last come to about 1 MiB, and one at close |
//! | `fault.txt` | only in a run that stopped on a fault: the fault's text and the last checkpoint's digest |
//! | `times.log` | when requests and steps happened (`om_times`), no part of the record; it stays after close |
//!
//! The five log files of [`crate::run`] are written at close, from the
//! journal: each is its header and its frames, in order, so they are byte for
//! byte what [`crate::Driver::finish`] writes without a journal. Then comes
//! `manifest.bin`, and then the journal is removed. [`crate::verify_run`]
//! checks a closed journaled run as any other. A run with no `manifest.bin` is
//! **unclosed**: [`crate::run::verify_unclosed`] rebuilds its logs from the
//! journal up to the last whole checkpoint. A run that died between writing
//! `manifest.bin` and removing the journal is closed; the journal is left
//! over and unread.
//!
//! # Encoding
//!
//! ```text
//! journal    = "om-drive-journal" (16 bytes)  version:u16 (=2)
//!              5 x ( length:u32  header bytes )   (inputs, decisions, core,
//!                                                   regulator, forward)
//!              record*
//! record     = tails: 5 x u64 (bytes of each log's new frames)
//!              the frames, in the same order
//!              checkpoint
//! checkpoint = "om-drive-checkpoint" (19 bytes)  version:u16 (=1)
//!              seq:u64
//!              manifest: MANIFEST_LEN bytes (a RunManifest of the logs as they stand)
//!              lengths: 5 x u64 (bytes of each log, header included, at this checkpoint)
//!              prev:32 (the previous checkpoint's digest; zero for the first)
//!              digest:32
//! digest     = SHA-256( "om-drive-checkpoint-digest-v1" 0x00 || every byte before it )
//! ```
//!
//! A checkpoint's lengths must equal its log's header plus every tail so
//! far; the frames themselves are checked by the heads in its manifest when
//! the logs are rebuilt and decoded.
//!
//! # Write order and what a crash leaves
//!
//! A record is one write followed by one `fdatasync`; the next record is not
//! begun before that returns. So every whole record in the file reached the
//! disk, and a kill at any point leaves at most one torn record, which the
//! reader drops and counts; the file is left as it is. A power cut can also
//! leave the file grown past what reached the disk, so zeros to the end of
//! the file, however many, are part of that torn record. A record is not
//! taken for torn when a whole checkpoint that belongs after it stands
//! further on (the one that follows the last one read, or a later one at the
//! end of the file): that is damage, and it is refused. Revision 1 synced each log file before the
//! checkpoint that counted it (up to six syncs a step): the guarantee is the
//! same, the order is now within one file.
//!
//! # What stays in memory (packet MEM-5)
//!
//! A checkpoint takes the new frames out of the logs, which go on from their
//! counts and heads. So a run holds the record since its last checkpoint and
//! the checkpoints on their way to the disk, however long it runs. The
//! journal keeps the SHA-256 of what it wrote for each log, and the bytes the
//! close reads back must have it: a checkpoint's own digest does not cover
//! the frames before it. The close reads through the file the journal was
//! written with, so a file put in its place under the same name is not read.
//!
//! # Stated limits
//!
//! - **No key.** As for a closed run: the chain detects an edit relative to a
//!   digest someone holds. An unclosed run has no manifest digest a caller
//!   was handed, so [`crate::run::verify_unclosed`] checks that the record
//!   is consistent and replays; it cannot say the record is the one the
//!   server wrote. The server prints nothing per checkpoint.
//! - **What a checkpoint holds.** A checkpoint holds the record as it stood
//!   when the driver took it (see the table above); inputs applied after the
//!   last one (submits, cancels, a step the fault interrupted) are not in the
//!   verified prefix.
//! - **The cost.** Each checkpoint is one write and one sync, on the core
//!   log's writer thread, off the driver's thread. A writer that falls behind
//!   makes the driver wait (the writer's bounded queue). `every` checkpoints
//!   only every that many steps. The open run's frames are on disk once (in
//!   the journal); closing writes them again as the five logs and removes
//!   the journal.
//! - **Revision 1 journals are refused.** A `checkpoints.log` without the
//!   journal header is named as revision 1 and not read.

use crate::policy::refuse;
use crate::run::{RunManifest, FILE_CORE, FILE_DECISIONS, FILE_FORWARD, FILE_INPUTS};
use crate::run::{FILE_REGULATOR, MANIFEST_LEN};
use om_ir::digest::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{copy, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// The journal file (its name is revision 1's, which held checkpoints only).
pub const FILE_CHECKPOINTS: &str = "checkpoints.log";
/// The journal's first bytes.
pub const JOURNAL_MAGIC: &[u8; 16] = b"om-drive-journal";
pub const JOURNAL_VERSION: u16 = 2;
/// Bytes of a record before its frames: five tail lengths.
pub const RECORD_PREFIX_LEN: usize = 5 * 8;
/// The fault file of a run that stopped on a fault.
pub const FILE_FAULT: &str = "fault.txt";

pub const CHECKPOINT_MAGIC: &[u8; 19] = b"om-drive-checkpoint";
pub const CHECKPOINT_VERSION: u16 = 1;
const CHECKPOINT_DOMAIN: &[u8] = b"om-drive-checkpoint-digest-v1";
const CHECKPOINT_BODY: usize = 19 + 2 + 8 + MANIFEST_LEN + 5 * 8 + 32;
/// Bytes of one checkpoint.
pub const CHECKPOINT_LEN: usize = CHECKPOINT_BODY + 32;

/// The log files in checkpoint order.
pub const LOG_FILES: [&str; 5] = [
    FILE_INPUTS,
    FILE_DECISIONS,
    FILE_CORE,
    FILE_REGULATOR,
    FILE_FORWARD,
];

/// One checkpoint: where the run's logs stood after a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Checkpoint {
    /// 0 for the first.
    pub seq: u64,
    /// The manifest of the logs as they stood: their heads and counts.
    pub manifest: RunManifest,
    /// Bytes of each log file, in [`LOG_FILES`] order, at this checkpoint.
    pub lengths: [u64; 5],
    /// The digest of the checkpoint before, zero for the first.
    pub prev: Digest32,
}

fn checkpoint_digest(body: &[u8]) -> Digest32 {
    let mut h = Sha256::new();
    h.update(CHECKPOINT_DOMAIN);
    h.update([0u8]);
    h.update(body);
    Digest32(h.finalize().into())
}

impl Checkpoint {
    /// The canonical encoding, the digest last.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(CHECKPOINT_LEN);
        out.extend_from_slice(CHECKPOINT_MAGIC);
        out.extend_from_slice(&CHECKPOINT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.seq.to_le_bytes());
        out.extend_from_slice(&self.manifest.encode());
        for n in self.lengths {
            out.extend_from_slice(&n.to_le_bytes());
        }
        out.extend_from_slice(&self.prev.0);
        let d = checkpoint_digest(&out);
        out.extend_from_slice(&d.0);
        out
    }

    /// The checkpoint's own digest.
    pub fn digest(&self) -> Digest32 {
        let bytes = self.encode();
        let mut d = [0u8; 32];
        d.copy_from_slice(&bytes[CHECKPOINT_BODY..]);
        Digest32(d)
    }

    /// Reads one checkpoint of exactly [`CHECKPOINT_LEN`] bytes found at
    /// byte `offset` of the file, checking its own digest and its manifest's.
    pub fn decode(bytes: &[u8], offset: usize) -> Result<Checkpoint, OmError> {
        let site = "drive.checkpoint";
        if bytes.len() != CHECKPOINT_LEN {
            return Err(refuse(
                site,
                "a checkpoint is not the length of the encoding",
                format!(
                    "file={FILE_CHECKPOINTS}, offset={offset}, length={}, expected={CHECKPOINT_LEN}",
                    bytes.len()
                ),
            ));
        }
        if &bytes[..19] != CHECKPOINT_MAGIC {
            return Err(refuse(
                site,
                "the bytes are not a checkpoint",
                format!("file={FILE_CHECKPOINTS}, offset={offset}"),
            ));
        }
        let version = u16::from_le_bytes([bytes[19], bytes[20]]);
        if version != CHECKPOINT_VERSION {
            return Err(refuse(
                site,
                "the checkpoint is another version",
                format!(
                    "file={FILE_CHECKPOINTS}, offset={}, version={version}, expected={CHECKPOINT_VERSION}",
                    offset + 19
                ),
            ));
        }
        let computed = checkpoint_digest(&bytes[..CHECKPOINT_BODY]);
        if bytes[CHECKPOINT_BODY..] != computed.0 {
            return Err(refuse(
                site,
                "the checkpoint's own digest does not match its bytes",
                format!(
                    "file={FILE_CHECKPOINTS}, offset={}, computed={computed}",
                    offset + CHECKPOINT_BODY
                ),
            ));
        }
        let u64_at = |at: usize| {
            let mut b = [0u8; 8];
            b.copy_from_slice(&bytes[at..at + 8]);
            u64::from_le_bytes(b)
        };
        let seq = u64_at(21);
        let manifest = RunManifest::decode(&bytes[29..29 + MANIFEST_LEN]).map_err(|e| {
            refuse(
                site,
                "the checkpoint's manifest is not a manifest",
                format!(
                    "file={FILE_CHECKPOINTS}, offset={}, cause=\"{e}\"",
                    offset + 29
                ),
            )
        })?;
        let at = 29 + MANIFEST_LEN;
        let mut lengths = [0u64; 5];
        for (k, slot) in lengths.iter_mut().enumerate() {
            *slot = u64_at(at + 8 * k);
        }
        let mut prev = [0u8; 32];
        prev.copy_from_slice(&bytes[at + 40..at + 72]);
        Ok(Checkpoint {
            seq,
            manifest,
            lengths,
            prev: Digest32(prev),
        })
    }
}

/// What [`read_journal`] found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checkpoints {
    /// Every whole checkpoint, in order; they chain.
    pub all: Vec<Checkpoint>,
    /// Byte offset in the journal where each whole record starts, and where
    /// it ends (after its checkpoint); `ends[k]` is the journal cut at
    /// checkpoint `k`.
    pub starts: Vec<u64>,
    pub ends: Vec<u64>,
    /// Bytes after the last whole record: a record the run was writing when
    /// it stopped. Zero when it stopped between records.
    pub torn_bytes: usize,
}

/// What [`read_journal`] rebuilt: the checkpoints and the five logs, header
/// included, as they stood at the last whole checkpoint (headers alone when
/// there is none).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JournalRead {
    pub checkpoints: Checkpoints,
    /// In [`LOG_FILES`] order.
    pub logs: [Vec<u8>; 5],
}

/// Reads the journal's checkpoints. See [`read_journal`].
pub fn read_checkpoints(dir: &Path) -> Result<Checkpoints, OmError> {
    read_journal(dir).map(|j| j.checkpoints)
}

/// Reads `checkpoints.log` and rebuilds the logs it holds. A short last
/// record, or a last one whose checkpoint fails its own digest with nothing
/// but zeros after it, is a write the run did not finish: it is dropped and
/// counted. Anything wrong before it is refused by name: an edit, not a
/// crash. The checkpoints must chain,
/// their counts must not fall, and each checkpoint's lengths must be its
/// logs' bytes so far.
pub fn read_journal(dir: &Path) -> Result<JournalRead, OmError> {
    let site = "drive.checkpoint";
    let bytes = fs::read(dir.join(FILE_CHECKPOINTS)).map_err(|e| {
        refuse(
            site,
            "cannot read the journal",
            format!("file={FILE_CHECKPOINTS}, error=\"{e}\""),
        )
    })?;
    if bytes.len() < 18 || &bytes[..16] != JOURNAL_MAGIC {
        let v1 = bytes.len() >= 19 && &bytes[..19] == CHECKPOINT_MAGIC;
        return Err(refuse(
            site,
            if v1 {
                "the journal is revision 1 (checkpoints only, the frames in the log files); this build reads revision 2"
            } else {
                "the bytes are not a journal"
            },
            format!("file={FILE_CHECKPOINTS}, offset=0"),
        ));
    }
    let version = u16::from_le_bytes([bytes[16], bytes[17]]);
    if version != JOURNAL_VERSION {
        return Err(refuse(
            site,
            "the journal is another version",
            format!(
                "file={FILE_CHECKPOINTS}, offset=16, version={version}, expected={JOURNAL_VERSION}"
            ),
        ));
    }
    let u64_at = |at: usize| {
        let mut b = [0u8; 8];
        b.copy_from_slice(&bytes[at..at + 8]);
        u64::from_le_bytes(b)
    };
    // The headers were synced before the journal's directory entry: a short
    // one is not a crash.
    let mut at = 18usize;
    let mut logs: [Vec<u8>; 5] = Default::default();
    for (k, log) in logs.iter_mut().enumerate() {
        let short = || {
            refuse(
                site,
                "the journal's log headers are cut short",
                format!("file={FILE_CHECKPOINTS}, offset={at}, log={}", LOG_FILES[k]),
            )
        };
        let len_end = at
            .checked_add(4)
            .filter(|e| *e <= bytes.len())
            .ok_or_else(short)?;
        let len =
            u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as usize;
        let end = len_end
            .checked_add(len)
            .filter(|e| *e <= bytes.len())
            .ok_or_else(short)?;
        log.extend_from_slice(&bytes[len_end..end]);
        at = end;
    }
    let mut all: Vec<Checkpoint> = Vec::new();
    let (mut starts, mut ends) = (Vec::new(), Vec::new());
    let mut torn_bytes = 0usize;
    while at < bytes.len() {
        let rest = bytes.len() - at;
        if rest < RECORD_PREFIX_LEN {
            torn_bytes = rest;
            break;
        }
        let mut tails = [0usize; 5];
        let mut frames = 0usize;
        for (k, t) in tails.iter_mut().enumerate() {
            *t = usize::try_from(u64_at(at + 8 * k)).unwrap_or(usize::MAX);
            frames = frames.saturating_add(*t);
        }
        let need = RECORD_PREFIX_LEN
            .saturating_add(frames)
            .saturating_add(CHECKPOINT_LEN);
        if rest < need {
            torn_bytes = rest;
            break;
        }
        let cp_at = at + RECORD_PREFIX_LEN + frames;
        let c = match Checkpoint::decode(&bytes[cp_at..cp_at + CHECKPOINT_LEN], cp_at) {
            Ok(c) => c,
            // A last record whose checkpoint is wrong, with nothing or zeros
            // after it: the write was cut (a block that reached the disk only
            // in part, or a file grown before its bytes did).
            Err(_) if zeros(&bytes[at + need..]) => {
                torn_bytes = rest;
                break;
            }
            Err(e) => return Err(e),
        };
        let (want_seq, want_prev) = following(all.last());
        if c.seq != want_seq || c.prev != want_prev {
            return Err(refuse(
                site,
                "a checkpoint does not follow the one before it",
                format!(
                    "file={FILE_CHECKPOINTS}, offset={cp_at}, seq={}, expected_seq={want_seq}, prev={}, expected_prev={want_prev}",
                    c.seq, c.prev
                ),
            ));
        }
        if let Some(p) = all.last() {
            let (a, b) = (p.manifest.counts, c.manifest.counts);
            let pairs = [
                (a.inputs, b.inputs),
                (a.decisions, b.decisions),
                (a.core_entries, b.core_entries),
                (a.regulator_receipts, b.regulator_receipts),
                (a.forward_records, b.forward_records),
            ];
            if pairs.iter().any(|(x, y)| y < x) {
                return Err(refuse(
                    site,
                    "a checkpoint counts less than the one before it",
                    format!("file={FILE_CHECKPOINTS}, offset={cp_at}, seq={}", c.seq),
                ));
            }
        }
        let mut from = at + RECORD_PREFIX_LEN;
        for (k, log) in logs.iter_mut().enumerate() {
            log.extend_from_slice(&bytes[from..from + tails[k]]);
            from += tails[k];
            if log.len() as u64 != c.lengths[k] {
                return Err(refuse(
                    site,
                    "a checkpoint's length is not its log's bytes so far",
                    format!(
                        "file={FILE_CHECKPOINTS}, offset={cp_at}, seq={}, log={}, bytes={}, checkpoint={}",
                        c.seq,
                        LOG_FILES[k],
                        log.len(),
                        c.lengths[k]
                    ),
                ));
            }
        }
        starts.push(at as u64);
        at = cp_at + CHECKPOINT_LEN;
        ends.push(at as u64);
        all.push(c);
    }
    if torn_bytes > 0 {
        let (seq, prev) = following(all.last());
        if let Some(found) = whole_from(&bytes, at, seq, prev) {
            return Err(refuse(
                site,
                "a whole checkpoint stands after the bytes that read as a cut write",
                format!(
                    "file={FILE_CHECKPOINTS}, offset={found}, unread_from={at}, expected_seq={seq}"
                ),
            ));
        }
    }
    Ok(JournalRead {
        checkpoints: Checkpoints {
            all,
            starts,
            ends,
            torn_bytes,
        },
        logs,
    })
}

/// The count and the `prev` of the checkpoint that follows `last`.
fn following(last: Option<&Checkpoint>) -> (u64, Digest32) {
    last.map_or((0, Digest32::ZERO), |p| (p.seq + 1, p.digest()))
}

fn zeros(bytes: &[u8]) -> bool {
    bytes.iter().all(|b| *b == 0)
}

/// Where, at `from` or later, a whole checkpoint stands that a cut write
/// cannot leave behind: the one of count `seq` that chains from `prev`, or a
/// later one with nothing but zeros after it. A checkpoint inside the bytes
/// of a log (a request's salt is any bytes a caller likes) is neither.
fn whole_from(bytes: &[u8], from: usize, seq: u64, prev: Digest32) -> Option<usize> {
    let tail = bytes.get(from..)?;
    tail.windows(CHECKPOINT_LEN)
        .enumerate()
        .filter(|(_, w)| w.starts_with(CHECKPOINT_MAGIC))
        .find(|(k, w)| {
            Checkpoint::decode(w, from + k).is_ok_and(|c| {
                (c.seq == seq && c.prev == prev)
                    || (c.seq > seq && zeros(&tail[k + CHECKPOINT_LEN..]))
            })
        })
        .map(|(k, _)| from + k)
}

/// What the driver hands the writer for one checkpoint: the frames its four
/// logs gained since the last one, and the parts of the manifest it knows.
/// The writer adds the core log's frames and its head.
pub(crate) struct CheckpointParts {
    /// New frames of the inputs, decisions, regulator and forward logs.
    pub tails: [Vec<u8>; 4],
    /// Records in each of those logs after the tails.
    pub counts: [u64; 4],
    /// Heads of those logs after the tails.
    pub heads: [Digest32; 4],
    pub sched_policy: Digest32,
    pub regulator_policy: Digest32,
    pub regulator_mode: om_regulator::ir::regulator::Mode,
    pub ms_per_tick: u32,
    pub activation: Option<Digest32>,
}

/// The open journal of one run.
pub(crate) struct Journal {
    dir: PathBuf,
    /// Bytes of each log, header included, in [`LOG_FILES`] order.
    lengths: [u64; 5],
    /// SHA-256 over those bytes of each log.
    written: [Sha256; 5],
    file: File,
    /// Bytes of the file up to the end of its last whole record.
    end: u64,
    last: Option<Checkpoint>,
    /// The record being written, kept to reuse its allocation.
    buf: Vec<u8>,
}

fn io(path: &Path, what: &str, e: &std::io::Error) -> OmError {
    refuse(
        "drive.journal",
        what,
        format!("path={}, error=\"{e}\"", path.display()),
    )
}

/// One log file being written from the journal.
struct LogOut {
    path: PathBuf,
    file: BufWriter<File>,
    sha: Sha256,
    len: u64,
}

impl LogOut {
    /// Moves the next `n` bytes of the journal to this file.
    fn take(&mut self, from: &mut impl Read, n: u64) -> Result<(), OmError> {
        let mut piece = [0u8; 1 << 13];
        let mut left = n;
        while left > 0 {
            let want = usize::try_from(left).map_or(piece.len(), |l| l.min(piece.len()));
            let part = &mut piece[..want];
            from.read_exact(part)
                .map_err(|e| io(&self.path, "cannot read the log back from the journal", &e))?;
            self.sha.update(&*part);
            self.file
                .write_all(part)
                .map_err(|e| io(&self.path, "cannot write the file", &e))?;
            left -= want as u64;
            self.len += want as u64;
        }
        Ok(())
    }
}

/// Reads past `n` bytes, which must be there.
fn skip(from: &mut impl Read, n: u64) -> std::io::Result<()> {
    match copy(&mut from.take(n), &mut std::io::sink())? {
        m if m == n => Ok(()),
        _ => Err(std::io::ErrorKind::UnexpectedEof.into()),
    }
}

/// Makes the directory entries of new files durable.
fn sync_dir(dir: &Path) -> Result<(), OmError> {
    File::open(dir)
        .and_then(|d| d.sync_all())
        .map_err(|e| io(dir, "cannot sync the run directory", &e))
}

impl Journal {
    /// Creates the run's files in `dir`, which must be absent or empty: the
    /// files fixed at open (`extra`: the width seeds and the activation, when
    /// the run has them) and the journal with the five log headers (in
    /// [`LOG_FILES`] order).
    pub fn create(
        dir: &Path,
        headers: [Vec<u8>; 5],
        extra: &[(&str, Vec<u8>)],
    ) -> Result<Journal, OmError> {
        fs::create_dir_all(dir).map_err(|e| io(dir, "cannot create the run directory", &e))?;
        let mut entries =
            fs::read_dir(dir).map_err(|e| io(dir, "cannot read the run directory", &e))?;
        if entries.next().is_some() {
            return Err(refuse(
                "drive.journal",
                "the run directory is not empty; a run record is written once",
                format!("path={}", dir.display()),
            ));
        }
        for (name, bytes) in extra {
            let path = dir.join(name);
            om_private::write_new_own(&path, bytes)
                .map_err(|e| io(&path, "cannot write the file", &e))?;
        }
        let mut head = Vec::new();
        head.extend_from_slice(JOURNAL_MAGIC);
        head.extend_from_slice(&JOURNAL_VERSION.to_le_bytes());
        let mut lengths = [0u64; 5];
        let mut written: [Sha256; 5] = Default::default();
        for (k, header) in headers.iter().enumerate() {
            let len = u32::try_from(header.len()).map_err(|_| {
                refuse(
                    "drive.journal",
                    "a log header does not fit the journal's u32 length",
                    format!("log={}, bytes={}", LOG_FILES[k], header.len()),
                )
            })?;
            head.extend_from_slice(&len.to_le_bytes());
            head.extend_from_slice(header);
            lengths[k] = header.len() as u64;
            written[k].update(header);
        }
        let path = dir.join(FILE_CHECKPOINTS);
        om_private::write_new_own(&path, &head)
            .map_err(|e| io(&path, "cannot write the file", &e))?;
        // Read back at close, appended to until then.
        let file = OpenOptions::new()
            .read(true)
            .append(true)
            .open(&path)
            .map_err(|e| io(&path, "cannot open the file", &e))?;
        Ok(Journal {
            dir: dir.to_path_buf(),
            lengths,
            written,
            file,
            end: head.len() as u64,
            last: None,
            buf: Vec::new(),
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Appends one record: the frames each log gained (`tails`, in
    /// [`LOG_FILES`] order) and the checkpoint of `manifest` after them, in
    /// one write, then syncs it. Returns the checkpoint.
    pub fn checkpoint(
        &mut self,
        tails: [&[u8]; 5],
        manifest: RunManifest,
    ) -> Result<Checkpoint, OmError> {
        let mut lengths = self.lengths;
        for (k, tail) in tails.iter().enumerate() {
            lengths[k] += tail.len() as u64;
        }
        let c = Checkpoint {
            seq: self.last.map_or(0, |c| c.seq + 1),
            manifest,
            lengths,
            prev: self.last.map_or(Digest32::ZERO, |c| c.digest()),
        };
        self.buf.clear();
        for tail in tails {
            self.buf
                .extend_from_slice(&(tail.len() as u64).to_le_bytes());
        }
        for tail in tails {
            self.buf.extend_from_slice(tail);
        }
        self.buf.extend_from_slice(&c.encode());
        let path = self.dir.join(FILE_CHECKPOINTS);
        self.file
            .write_all(&self.buf)
            .and_then(|()| self.file.sync_data())
            .map_err(|e| io(&path, "cannot append the record", &e))?;
        for (sha, tail) in self.written.iter_mut().zip(tails) {
            sha.update(tail);
        }
        self.end += self.buf.len() as u64;
        self.lengths = lengths;
        self.last = Some(c);
        Ok(c)
    }

    /// Refuses a close on any manifest but the last checkpoint's: the logs
    /// written at close must be the ones the journal holds.
    pub fn check_close(&self, manifest: &RunManifest) -> Result<(), OmError> {
        if self.last.map(|c| c.manifest) != Some(*manifest) {
            return Err(refuse(
                "drive.journal",
                "the run is closed on a manifest that is not its last checkpoint's",
                format!("path={}", self.dir.display()),
            ));
        }
        Ok(())
    }

    /// Writes the five log files from the journal, one record at a time, and
    /// syncs them. Refuses, by name, bytes that are not the ones the journal
    /// wrote. Returns each file's length, in [`LOG_FILES`] order.
    pub fn write_logs(&mut self) -> Result<[u64; 5], OmError> {
        let path = self.dir.join(FILE_CHECKPOINTS);
        let unread = |e: std::io::Error| io(&path, "cannot read the journal back", &e);
        let mut outs = Vec::with_capacity(5);
        for name in LOG_FILES {
            let at = self.dir.join(name);
            let file =
                om_private::new_own(&at).map_err(|e| io(&at, "cannot create the file", &e))?;
            outs.push(LogOut {
                file: BufWriter::new(file),
                path: at,
                sha: Sha256::new(),
                len: 0,
            });
        }
        self.file.seek(SeekFrom::Start(0)).map_err(unread)?;
        let mut from = BufReader::with_capacity(1 << 16, &self.file).take(self.end);
        skip(&mut from, JOURNAL_MAGIC.len() as u64 + 2).map_err(unread)?;
        for out in &mut outs {
            let mut len = [0u8; 4];
            from.read_exact(&mut len).map_err(unread)?;
            out.take(&mut from, u64::from(u32::from_le_bytes(len)))?;
        }
        while from.limit() > 0 {
            let mut prefix = [0u8; RECORD_PREFIX_LEN];
            from.read_exact(&mut prefix).map_err(unread)?;
            for (k, out) in outs.iter_mut().enumerate() {
                let mut len = [0u8; 8];
                len.copy_from_slice(&prefix[8 * k..8 * k + 8]);
                out.take(&mut from, u64::from_le_bytes(len))?;
            }
            skip(&mut from, CHECKPOINT_LEN as u64).map_err(unread)?;
        }
        let mut lengths = [0u64; 5];
        for (k, out) in outs.into_iter().enumerate() {
            let read = Digest32(out.sha.finalize().into());
            let wrote = Digest32(self.written[k].clone().finalize().into());
            if out.len != self.lengths[k] || read != wrote {
                return Err(refuse(
                    "drive.journal",
                    "the journal does not read back as it was written",
                    format!(
                        "path={}, log={}, wrote={} bytes {wrote}, read={} bytes {read}",
                        path.display(),
                        LOG_FILES[k],
                        self.lengths[k],
                        out.len
                    ),
                ));
            }
            out.file
                .into_inner()
                .map_err(std::io::IntoInnerError::into_error)
                .and_then(|f| f.sync_all())
                .map_err(|e| io(&out.path, "cannot write the file", &e))?;
            lengths[k] = out.len;
        }
        Ok(lengths)
    }

    /// Removes the journal, after the five logs and `manifest.bin` are written
    /// and synced.
    pub fn retire(&self) -> Result<(), OmError> {
        let path = self.dir.join(FILE_CHECKPOINTS);
        fs::remove_file(&path).map_err(|e| io(&path, "cannot remove the journal", &e))?;
        sync_dir(&self.dir)
    }

    /// Writes `fault.txt`: the run stopped on `why`. The record is the logs
    /// up to the last checkpoint, which the file names.
    pub fn fault(&self, why: &str) -> Result<(), OmError> {
        let path = self.dir.join(FILE_FAULT);
        let text = format!(
            "fault: {why}\nlast_checkpoint: {}\ncheckpoint_seq: {}\n",
            self.last
                .map_or("none".to_string(), |c| c.digest().to_string()),
            self.last.map_or("none".to_string(), |c| c.seq.to_string()),
        );
        om_private::write_new_own(&path, text.as_bytes())
            .map_err(|e| io(&path, "cannot write the file", &e))
    }
}

/// Measurement seam (packet WAL-2): opens a journal in `dir` (absent or
/// empty) with `headers`, appends `n` records of `tails` each under
/// `manifest`, and returns the time the appends took, the open excluded.
/// The same function compiles against revision 1, which is how the cost of
/// both revisions is measured (`tests/journal_cost.rs`). Only under the
/// `test-seam` feature.
#[cfg(feature = "test-seam")]
#[doc(hidden)]
pub fn time_checkpoints(
    dir: &Path,
    headers: [Vec<u8>; 5],
    tails: [&[u8]; 5],
    manifest: RunManifest,
    n: u32,
) -> Result<std::time::Duration, OmError> {
    let mut j = Journal::create(dir, headers, &[])?;
    let start = std::time::Instant::now();
    for _ in 0..n {
        j.checkpoint(tails, manifest)?;
    }
    Ok(start.elapsed())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    /// The width seeds and the activation are closed like the logs.
    #[test]
    fn what_a_journal_is_opened_with_is_its_owner_s_alone() {
        let dir = std::env::temp_dir().join(format!("om-journal-extra-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let extra = [("activation", b"a".to_vec())];
        Journal::create(&dir, Default::default(), &extra).unwrap();
        for name in ["activation", FILE_CHECKPOINTS] {
            let mode = fs::metadata(dir.join(name)).unwrap().permissions().mode();
            assert_eq!(mode & 0o7777, 0o600, "{name}");
        }
        fs::remove_dir_all(&dir).unwrap();
    }
}
