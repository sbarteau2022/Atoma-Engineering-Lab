//! A run written as it goes: the logs appended to disk step by step, with a
//! checkpoint after each, so a run that faults or is killed leaves a record
//! that verifies up to its last checkpoint.
//!
//! Provenance: written in this repository (2026-12-23, packet WAL-1,
//! ONE_MIND.md §8.4.35, from audit finding B1 of
//! `/mnt/project-files/audit/master-todo-2026-12-23.md` server items 2, 3).
//! The append-then-fsync pattern is the relay record's (`om-server`
//! `relay.rs`, `Record::append`). No source file is carried.
//!
//! # Files
//!
//! A journaled run directory holds the five log files of [`crate::run`],
//! written from the start with their headers and grown by whole frames, plus:
//!
//! | File | Content |
//! |---|---|
//! | `checkpoints.log` | one [`Checkpoint`] per step (or per `every` steps), appended and fsynced after the frames it counts |
//! | `fault.txt` | only in a run that stopped on a fault: the fault's text and the last checkpoint's digest |
//! | `manifest.bin` | only in a run that closed: the same manifest [`crate::run`] writes |
//!
//! A closed journaled run is byte for byte the run [`crate::Driver::finish`]
//! writes without a journal, plus `checkpoints.log`, and [`crate::verify_run`]
//! checks it unchanged. A run with no `manifest.bin` is **unclosed**:
//! [`crate::run::verify_unclosed`] reads it.
//!
//! # A checkpoint's encoding
//!
//! ```text
//! checkpoint = "om-drive-checkpoint" (19 bytes)  version:u16 (=1)
//!              seq:u64
//!              manifest: MANIFEST_LEN bytes (a RunManifest of the logs as they stand)
//!              lengths: 5 x u64 (bytes of inputs, decisions, core, regulator,
//!                       forward log files at this checkpoint)
//!              prev:32 (the previous checkpoint's digest; zero for the first)
//!              digest:32
//! digest     = SHA-256( "om-drive-checkpoint-digest-v1" 0x00 || every byte before it )
//! ```
//!
//! # Write order and what a crash leaves
//!
//! A checkpoint is written after the frames it counts are on disk: each log
//! file's new frames are appended and fsynced, then the checkpoint is
//! appended and fsynced. So every whole checkpoint in the file counts only
//! bytes that reached the disk before it. A kill at any point leaves at most
//! one torn checkpoint (dropped by the reader) and log frames past the last
//! whole checkpoint (cut by the reader at the lengths it states).
//!
//! # Stated limits
//!
//! - **No key.** As for a closed run: the chain detects an edit relative to a
//!   digest someone holds. An unclosed run has no manifest digest a caller
//!   was handed, so [`crate::run::verify_unclosed`] checks that the record
//!   is consistent and replays; it cannot say the record is the one the
//!   server wrote. The server prints nothing per checkpoint.
//! - **What a checkpoint holds.** Checkpoints are taken at the end of a step
//!   the driver finished; inputs applied after the last one (submits,
//!   cancels, a step the fault interrupted) are not in the verified prefix.
//! - **The cost.** Each checkpoint is five appends, six fsyncs and one more
//!   write, on the core log's writer thread, off the driver's thread. A
//!   writer that falls behind makes the driver wait (the writer's bounded
//!   queue). `every` checkpoints only every that many steps.

use crate::policy::refuse;
use crate::run::{RunManifest, FILE_CORE, FILE_DECISIONS, FILE_FORWARD, FILE_INPUTS};
use crate::run::{FILE_MANIFEST, FILE_REGULATOR, MANIFEST_LEN};
use om_ir::digest::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

/// The checkpoint file.
pub const FILE_CHECKPOINTS: &str = "checkpoints.log";
/// The fault file of a run that stopped on a fault.
pub const FILE_FAULT: &str = "fault.txt";

pub const CHECKPOINT_MAGIC: &[u8; 19] = b"om-drive-checkpoint";
pub const CHECKPOINT_VERSION: u16 = 1;
const CHECKPOINT_DOMAIN: &[u8] = b"om-drive-checkpoint-digest-v1";
const CHECKPOINT_BODY: usize = 19 + 2 + 8 + MANIFEST_LEN + 5 * 8 + 32;
/// Bytes of one checkpoint.
pub const CHECKPOINT_LEN: usize = CHECKPOINT_BODY + 32;

/// The log files in checkpoint order.
pub(crate) const LOG_FILES: [&str; 5] = [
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

/// What [`read_checkpoints`] found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checkpoints {
    /// Every whole checkpoint, in order; they chain.
    pub all: Vec<Checkpoint>,
    /// Bytes after the last whole checkpoint: a checkpoint the run was
    /// writing when it stopped. Zero when it stopped between checkpoints.
    pub torn_bytes: usize,
}

/// Reads `checkpoints.log`. A short last checkpoint, or a last one whose own
/// digest fails, is a write the run did not finish: it is dropped and
/// counted. Anything wrong before it is refused by name: an edit, not a
/// crash. The checkpoints must chain and their counts and lengths must not
/// fall.
pub fn read_checkpoints(dir: &Path) -> Result<Checkpoints, OmError> {
    let site = "drive.checkpoint";
    let bytes = fs::read(dir.join(FILE_CHECKPOINTS)).map_err(|e| {
        refuse(
            site,
            "cannot read the checkpoints",
            format!("file={FILE_CHECKPOINTS}, error=\"{e}\""),
        )
    })?;
    let whole = bytes.len() / CHECKPOINT_LEN;
    let mut torn_bytes = bytes.len() % CHECKPOINT_LEN;
    let mut all: Vec<Checkpoint> = Vec::with_capacity(whole);
    for k in 0..whole {
        let at = k * CHECKPOINT_LEN;
        let c = match Checkpoint::decode(&bytes[at..at + CHECKPOINT_LEN], at) {
            Ok(c) => c,
            // A last checkpoint whose bytes are wrong and nothing after it:
            // the write was cut (a block that reached the disk only in part).
            Err(_) if k + 1 == whole && torn_bytes == 0 => {
                torn_bytes = CHECKPOINT_LEN;
                break;
            }
            Err(e) => return Err(e),
        };
        let (want_seq, want_prev) = match all.last() {
            None => (0, Digest32::ZERO),
            Some(p) => (p.seq + 1, p.digest()),
        };
        if c.seq != want_seq || c.prev != want_prev {
            return Err(refuse(
                site,
                "a checkpoint does not follow the one before it",
                format!(
                    "file={FILE_CHECKPOINTS}, offset={at}, seq={}, expected_seq={want_seq}, prev={}, expected_prev={want_prev}",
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
            let fell = pairs.iter().any(|(x, y)| y < x)
                || p.lengths.iter().zip(&c.lengths).any(|(x, y)| y < x);
            if fell {
                return Err(refuse(
                    site,
                    "a checkpoint counts less than the one before it",
                    format!("file={FILE_CHECKPOINTS}, offset={at}, seq={}", c.seq),
                ));
            }
        }
        all.push(c);
    }
    Ok(Checkpoints { all, torn_bytes })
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
    /// The five log files, in [`LOG_FILES`] order.
    files: Vec<File>,
    lengths: [u64; 5],
    checkpoints: File,
    last: Option<Checkpoint>,
}

fn io(path: &Path, what: &str, e: &std::io::Error) -> OmError {
    refuse(
        "drive.journal",
        what,
        format!("path={}, error=\"{e}\"", path.display()),
    )
}

fn create(path: &Path) -> Result<File, OmError> {
    OpenOptions::new()
        .append(true)
        .create_new(true)
        .open(path)
        .map_err(|e| io(path, "cannot create the file", &e))
}

/// Makes the directory entries of new files durable.
fn sync_dir(dir: &Path) -> Result<(), OmError> {
    File::open(dir)
        .and_then(|d| d.sync_all())
        .map_err(|e| io(dir, "cannot sync the run directory", &e))
}

impl Journal {
    /// Creates the run's files in `dir`, which must be absent or empty, with
    /// the five log headers (in [`LOG_FILES`] order) and the files fixed at
    /// open (`extra`: the width seeds and the activation, when the run has
    /// them).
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
        let mut files = Vec::with_capacity(5);
        let mut lengths = [0u64; 5];
        for (k, (name, header)) in LOG_FILES.iter().zip(headers).enumerate() {
            let path = dir.join(name);
            let mut f = create(&path)?;
            f.write_all(&header)
                .and_then(|()| f.sync_data())
                .map_err(|e| io(&path, "cannot write the file", &e))?;
            lengths[k] = header.len() as u64;
            files.push(f);
        }
        for (name, bytes) in extra {
            let path = dir.join(name);
            let mut f = create(&path)?;
            f.write_all(bytes)
                .and_then(|()| f.sync_all())
                .map_err(|e| io(&path, "cannot write the file", &e))?;
        }
        let checkpoints = create(&dir.join(FILE_CHECKPOINTS))?;
        sync_dir(dir)?;
        Ok(Journal {
            dir: dir.to_path_buf(),
            files,
            lengths,
            checkpoints,
            last: None,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Records in each log at the last checkpoint, in [`LOG_FILES`] order;
    /// zero before the first.
    pub fn counts(&self) -> [u64; 5] {
        self.last.map_or([0; 5], |c| {
            let n = c.manifest.counts;
            [
                n.inputs,
                n.decisions,
                n.core_entries,
                n.regulator_receipts,
                n.forward_records,
            ]
        })
    }

    pub fn last(&self) -> Option<Checkpoint> {
        self.last
    }

    /// Appends the frames each log gained (`tails`, in [`LOG_FILES`] order),
    /// fsyncs them, then appends and fsyncs the checkpoint of `manifest`.
    /// Returns the checkpoint.
    pub fn checkpoint(
        &mut self,
        tails: [&[u8]; 5],
        manifest: RunManifest,
    ) -> Result<Checkpoint, OmError> {
        for (k, tail) in tails.iter().enumerate() {
            if tail.is_empty() {
                continue;
            }
            let path = self.dir.join(LOG_FILES[k]);
            self.files[k]
                .write_all(tail)
                .and_then(|()| self.files[k].sync_data())
                .map_err(|e| io(&path, "cannot append to the log", &e))?;
            self.lengths[k] += tail.len() as u64;
        }
        let c = Checkpoint {
            seq: self.last.map_or(0, |c| c.seq + 1),
            manifest,
            lengths: self.lengths,
            prev: self.last.map_or(Digest32::ZERO, |c| c.digest()),
        };
        let path = self.dir.join(FILE_CHECKPOINTS);
        self.checkpoints
            .write_all(&c.encode())
            .and_then(|()| self.checkpoints.sync_data())
            .map_err(|e| io(&path, "cannot append the checkpoint", &e))?;
        self.last = Some(c);
        Ok(c)
    }

    /// Writes `manifest.bin`: the run is closed. The logs must already hold
    /// everything `manifest` counts (the last checkpoint is `manifest`'s).
    pub fn close(&self, manifest: &RunManifest) -> Result<(), OmError> {
        if self.last.map(|c| c.manifest) != Some(*manifest) {
            return Err(refuse(
                "drive.journal",
                "the run is closed on a manifest that is not its last checkpoint's",
                format!("path={}", self.dir.display()),
            ));
        }
        let path = self.dir.join(FILE_MANIFEST);
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| io(&path, "cannot create the file", &e))?;
        f.write_all(&manifest.encode())
            .and_then(|()| f.sync_all())
            .map_err(|e| io(&path, "cannot write the file", &e))?;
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
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| io(&path, "cannot create the file", &e))?;
        f.write_all(text.as_bytes())
            .and_then(|()| f.sync_all())
            .map_err(|e| io(&path, "cannot write the file", &e))?;
        sync_dir(&self.dir)
    }
}
