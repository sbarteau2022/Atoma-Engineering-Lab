//! The loop log made durable as the run makes it, and the recovery of a run
//! whose process died (packet LOOP-WAL).
//!
//! Provenance: written in this repository (2026-12-25) for an outside
//! review's finding that the loop's chain lived only in memory until the
//! run ended, so a process that died mid-run left no `loop.log`, not even
//! the `Intent` of the call it was making.
//!
//! # The journal, `loop.journal`
//!
//! The file is an `om-loop-log` version 1 log ([`om_harness::LoopLog`]),
//! written as it grows: the header when the run folder is set up, then one
//! frame per entry, appended and synced (`fdatasync`) in the loop's
//! [`JournalPort::append`], which the loop calls as it mints the entry and
//! before it acts on it or hands it to a coordinator's bus. So:
//!
//! - an `Intent` is on disk before its call is made;
//! - a process that dies leaves every entry it minted, at most the last one
//!   torn (a write cut short);
//! - a finished run's journal is byte for byte the `loop.log` the recorder
//!   wrote before this packet ([`FileJournal::finish`] checks it), and the
//!   recorder renames it to `loop.log` (or `loop.partial.log` for a run
//!   that ended in an error). Old runs replay as before.
//!
//! The file is made closed to every other account ([`om_private::new_own`]):
//! it holds what the request and reply entries point at, and every digest
//! the run made.
//!
//! # Recovery, `om-loop recover RUN`
//!
//! For a folder whose run did not end (no `run.txt`, no `loop.log`, no
//! `loop.partial.log`) and that holds `loop.journal`, [`recover`] first
//! takes the journal's exclusive lock, which the writer holds for the run's
//! life: a lock held elsewhere is a live run and is refused, and a failure
//! to lock is this process's own and is refused too, never read as a dead
//! run. It then keeps the whole frames: they must verify as a chain in the
//! order of a run, against their own last digest. Bytes after the last whole
//! frame are counted and not read only when they are what one interrupted
//! append leaves (the coordinator journal's rule, om-coord finding COO-1);
//! damage (a whole frame further on, a length no writer writes, a frame
//! whole but for its length) and a torn header are refused by name. A Close
//! already on disk is kept as it is and said; nothing is minted. It writes:
//!
//! - `loop.partial.log` and `loop.partial.head`: the whole frames, the
//!   bytes the journal held up to them, unchanged (the journal itself is
//!   left as it was found, torn tail and all);
//! - `run.txt`: `outcome: none (the process died)` and what was recovered,
//!   in the shape of a run that ended in an error, so the readers of an
//!   aborted run read it.
//!
//! # Intent persisted, response missing
//!
//! Calls run one at a time and their results are written in the turn's
//! receipt, at the turn's end. So the entries after the last `Turn`
//! receipt belong to the unfinished turn, and each `Intent` among them is a
//! call that was started. Recovery says, for that turn: the calls that were
//! started (by turn, call index, dispatch and argument digest), that the
//! workspace may hold the effects of every one of them, and that the last
//! one's completion is not known. It retries nothing and resumes nothing:
//! a run is continued from a turn only from a closed chain (`--from`), and
//! a call whose effect is unknown is a person's or the coordinator's to
//! judge, not the recorder's.
//!
//! # What this does not do
//!
//! - No secret key, and nothing outside the file holds the head while the
//!   run lives: a recovered chain is checked for its own consistency, not
//!   against a head someone kept. An edit that rewrites the chain from some
//!   entry to the end is not detected; it is the limit of any log read
//!   without its head.
//! - The transcript (`transcript/`) is still written at the run's end; a
//!   dead run has none. The request and reply bytes the chain points at are
//!   in `store/`, which syncs each object as it is written.
//! - One sync per entry. A turn mints a handful of entries; what that costs
//!   is measured by this crate's journal test, not assumed.

use om_harness::agent::header_bytes;
use om_harness::agent::MAX_ENTRY_BYTES;
use om_harness::ir::harness::Digest32;
use om_harness::ir::harness_loop::{EntryKind, LoopEntryBody, ENTRY_MAGIC};
use om_harness::{JournalPort, LoopLog, LoopReceipt};
use om_ir::OmError;
use std::fs::{File, TryLockError};
use std::io::Write;
use std::path::{Path, PathBuf};

/// The journal's name in a run folder.
pub const FILE_JOURNAL: &str = "loop.journal";

/// The longest journal [`recover`] reads.
pub const MAX_JOURNAL_BYTES: usize = om_harness::MAX_OUTPUT_LIMIT as usize;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("harness.loop.journal: {what} ({detail})"))
}

/// The loop log as a file that grows entry by entry.
#[derive(Debug)]
pub struct FileJournal {
    file: File,
    path: PathBuf,
    written: u64,
    head: Digest32,
}

impl FileJournal {
    /// Makes the journal at `path` (refused if anything stands there),
    /// closed to other accounts, writes and syncs the header, and syncs the
    /// folder so the name survives a crash too.
    pub fn create(path: &Path) -> Result<FileJournal, OmError> {
        let io = |what: &str, e: std::io::Error| {
            refuse(what, format!("path={}, error=\"{e}\"", path.display()))
        };
        let mut file = om_private::new_own(path).map_err(|e| io("cannot make the journal", e))?;
        // Held for the run's life, so `om-loop recover` cannot read a run
        // that is still going (the lock goes with the process).
        lock(&file, path)?;
        file.write_all(&header_bytes())
            .and_then(|()| file.sync_all())
            .map_err(|e| io("cannot write the journal's header", e))?;
        let dir = match path.parent() {
            Some(d) if !d.as_os_str().is_empty() => d,
            _ => Path::new("."),
        };
        File::open(dir)
            .and_then(|d| d.sync_all())
            .map_err(|e| io("cannot sync the folder of the journal", e))?;
        Ok(FileJournal {
            file,
            path: path.to_path_buf(),
            written: 0,
            head: Digest32::ZERO,
        })
    }

    /// Where it is.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Entries written.
    pub fn written(&self) -> u64 {
        self.written
    }

    /// Checks that the journal holds exactly `log` (the same entries, the
    /// same bytes) and syncs it once more. Returns the head. `at` is where
    /// the file is now: the run's folder may have been moved during the run
    /// (the recorder then reaches it by the way it holds, not by its name).
    /// The caller then renames the file; it is never rewritten.
    pub fn finish(self, log: &LoopLog, at: &Path) -> Result<Digest32, OmError> {
        if self.written != log.len() as u64 || self.head != log.head() {
            return Err(refuse(
                "the journal does not hold the run's log",
                format!(
                    "path={}, journal_entries={}, log_entries={}, journal_head={}, log_head={}",
                    self.path.display(),
                    self.written,
                    log.len(),
                    self.head,
                    log.head()
                ),
            ));
        }
        self.file.sync_all().map_err(|e| {
            refuse(
                "cannot sync the journal",
                format!("path={}, error=\"{e}\"", self.path.display()),
            )
        })?;
        let bytes = om_private::read_own(at, MAX_JOURNAL_BYTES)
            .map_err(|e| refuse("cannot read the journal back", e))?;
        if bytes != log.encode() {
            return Err(refuse(
                "the journal's bytes are not the log's bytes",
                format!("path={}, head={}", at.display(), log.head()),
            ));
        }
        Ok(self.head)
    }
}

impl JournalPort for FileJournal {
    fn append(&mut self, receipt: &LoopReceipt) -> Result<(), OmError> {
        let body = receipt.body();
        if body.seq != self.written || body.prev != self.head {
            return Err(refuse(
                "the journal was handed an entry out of chain order",
                format!(
                    "path={}, seq={}, expected_seq={}, prev={}, journal_head={}",
                    self.path.display(),
                    body.seq,
                    self.written,
                    body.prev,
                    self.head
                ),
            ));
        }
        self.file
            .write_all(&receipt.frame())
            .and_then(|()| self.file.sync_data())
            .map_err(|e| {
                refuse(
                    "cannot append an entry; the run stops before acting on it",
                    format!(
                        "path={}, seq={}, error=\"{e}\"",
                        self.path.display(),
                        body.seq
                    ),
                )
            })?;
        self.written += 1;
        self.head = receipt.digest();
        Ok(())
    }
}

/// What [`recover_bytes`] found.
#[derive(Debug)]
pub struct Recovered {
    /// The whole frames, verified.
    pub log: LoopLog,
    /// The journal's bytes up to and with the last whole frame.
    pub whole_len: usize,
    /// Bytes after the last whole frame: a write cut short.
    pub torn_bytes: usize,
}

/// Takes the journal's exclusive lock, or says why not. A lock held by
/// another process is a live run; any other failure is this process's own
/// and is not read as a dead run.
fn lock(file: &File, path: &Path) -> Result<(), OmError> {
    file.try_lock().map_err(|e| match e {
        TryLockError::WouldBlock => refuse(
            "the journal is held by a live run; there is nothing to recover while it runs",
            format!("path={}", path.display()),
        ),
        TryLockError::Error(e) => refuse(
            "cannot lock the journal",
            format!("path={}, error=\"{e}\"", path.display()),
        ),
    })
}

/// A disk writes whole sectors; one of a frame's may not have reached it.
const SECTOR: usize = 512;

/// The longest frame a writer writes: length, body and digest.
const MAX_FRAME_BYTES: usize = 4 + MAX_ENTRY_BYTES + 32;

fn stated_len(frame: &[u8]) -> Option<usize> {
    frame
        .first_chunk::<4>()
        .map(|l| u32::from_le_bytes(*l) as usize)
}

/// A whole frame of a loop entry starts at `bytes`: a length no writer
/// exceeds, the entry magic, and a digest that is its body's.
fn starts_whole_frame(bytes: &[u8]) -> bool {
    let Some(len) = stated_len(bytes).filter(|len| *len <= MAX_ENTRY_BYTES) else {
        return false;
    };
    bytes[4..].starts_with(ENTRY_MAGIC)
        && bytes
            .get(4..4 + len + 32)
            .and_then(|b| b.split_last_chunk::<32>())
            .is_some_and(|(body, digest)| om_harness::sha256(body).0 == *digest)
}

/// Whether `rest`, the bytes after the last whole frame at file offset
/// `offset`, are what one interrupted append leaves (the same rule as the
/// coordinator's journal, om-coord `log.rs`, finding COO-1): the start of a
/// frame, a last frame of its stated length whose digest is wrong, zeros
/// where a frame would be, or a frame whose first bytes are zeros up to a
/// sector's end. Damage otherwise: a whole frame further on, a length no
/// entry can have, or a frame whole but for its length.
fn torn_end(rest: &[u8], offset: usize) -> bool {
    let Some(len) = stated_len(rest) else {
        return true;
    };
    if rest.len() <= MAX_FRAME_BYTES && rest.iter().all(|b| *b == 0) {
        return true;
    }
    if (1..rest.len()).any(|at| starts_whole_frame(&rest[at..])) {
        return false;
    }
    let zeros = rest.iter().take_while(|b| **b == 0).count();
    if (offset + zeros) / SECTOR > offset / SECTOR && rest.len() <= MAX_FRAME_BYTES {
        return true;
    }
    let whole_but_its_length = rest[4..]
        .split_last_chunk::<32>()
        .is_some_and(|(body, digest)| om_harness::sha256(body).0 == *digest);
    !whole_but_its_length && len <= MAX_ENTRY_BYTES && 4 + len + 32 >= rest.len()
}

/// Keeps the whole frames of a journal's bytes and verifies them. What
/// follows the last whole frame is kept out only when it is what one
/// interrupted append leaves ([`torn_end`]); damage is refused by name.
pub fn recover_bytes(bytes: &[u8]) -> Result<Recovered, OmError> {
    let header = header_bytes().len();
    if bytes.len() < header {
        return Err(refuse(
            "the journal ends inside its header; nothing was recorded",
            format!("available={}", bytes.len()),
        ));
    }
    let mut pos = header;
    let mut head = Digest32::ZERO;
    while pos < bytes.len() {
        if !starts_whole_frame(&bytes[pos..]) {
            if torn_end(&bytes[pos..], pos) {
                break;
            }
            return Err(refuse(
                "the journal is damaged, not cut short by an unfinished write",
                format!("offset={pos}, rest={}", bytes.len() - pos),
            ));
        }
        let len = stated_len(&bytes[pos..]).unwrap_or(0);
        let end = pos + 4 + len + 32;
        let mut d = [0u8; 32];
        d.copy_from_slice(&bytes[pos + 4 + len..end]);
        head = Digest32(d);
        pos = end;
    }
    let log = LoopLog::decode_verified(&bytes[..pos], head)?;
    Ok(Recovered {
        log,
        whole_len: pos,
        torn_bytes: bytes.len() - pos,
    })
}

/// A call started in the unfinished turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Started {
    pub seq: u64,
    pub turn: u32,
    pub call: u32,
    pub dispatch: String,
    pub args: Digest32,
}

/// What a recovered chain says about where the run stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stopped {
    /// Turns that have a receipt.
    pub turns_with_a_receipt: u32,
    /// The kind of the last entry.
    pub last_kind: &'static str,
    /// The calls started after the last turn receipt, in order.
    pub started: Vec<Started>,
}

fn kind_name(kind: &EntryKind) -> &'static str {
    match kind {
        EntryKind::Open { .. } => "Open",
        EntryKind::Input { .. } => "Input",
        EntryKind::Intent { .. } => "Intent",
        EntryKind::Turn(_) => "Turn",
        EntryKind::Close { .. } => "Close",
        _ => "other",
    }
}

/// Reads where `log` stopped.
pub fn stopped(log: &LoopLog) -> Stopped {
    let mut turns = 0;
    let mut started = Vec::new();
    for r in log.entries() {
        let b: &LoopEntryBody = r.body();
        match &b.kind {
            EntryKind::Turn(t) => {
                turns = t.turn;
                started.clear();
            }
            EntryKind::Intent {
                turn,
                call,
                dispatch,
                args,
                ..
            } => started.push(Started {
                seq: b.seq,
                turn: *turn,
                call: *call,
                dispatch: format!("{dispatch:?}"),
                args: *args,
            }),
            _ => {}
        }
    }
    Stopped {
        turns_with_a_receipt: turns,
        last_kind: log
            .entries()
            .last()
            .map_or("none", |r| kind_name(&r.body().kind)),
        started,
    }
}

/// The first line of a recovered run's `run.txt`, by which `step`, `--from`
/// and `dispatch --from` know it and refuse it by name.
pub const RECOVERED_OUTCOME: &str =
    "outcome: none (the process died before the run ended; recovered from loop.journal)";

/// The lines `run.txt` and the command print for a recovered run.
pub fn recovered_lines(r: &Recovered, s: &Stopped) -> String {
    let mut t = String::new();
    t.push_str(RECOVERED_OUTCOME);
    t.push('\n');
    t.push_str(&format!(
        "turns_with_a_receipt: {}\n",
        s.turns_with_a_receipt
    ));
    t.push_str(&format!("entries_minted: {}\n", r.log.len()));
    t.push_str(&format!("journal_whole_bytes: {}\n", r.whole_len));
    t.push_str(&format!(
        "journal_torn_bytes: {} (a write cut short; not read)\n",
        r.torn_bytes
    ));
    t.push_str(&format!("last_entry: {}\n", s.last_kind));
    if s.last_kind == "Close" {
        // The run closed on disk and died before its files were written:
        // the Close is kept as it is, never minted again.
        t.push_str(&format!(
            "partial_log_head: {} (the run's Close entry is on disk; the process died before the run's files were written)\n",
            r.log.head()
        ));
    } else {
        t.push_str(&format!(
            "partial_log_head: {} (no closing entry; replay refuses it)\n",
            r.log.head()
        ));
    }
    if s.started.is_empty() {
        t.push_str("calls_in_flight: none (no call was started after the last turn receipt)\n");
    } else {
        t.push_str(&format!(
            "calls_in_flight: {} started in turn {} with no receipt; the workspace may hold the effects of every one, and whether the last finished is not known; nothing was retried\n",
            s.started.len(),
            s.started[0].turn
        ));
        for c in &s.started {
            t.push_str(&format!(
                "call_started: seq={} turn={} call={} dispatch={} args={}\n",
                c.seq, c.turn, c.call, c.dispatch, c.args
            ));
        }
    }
    t
}

/// The files whose presence says the run in a folder ended.
const ENDED: [&str; 3] = ["run.txt", "loop.log", "loop.partial.log"];

/// Recovers the run in `dir`: see the module documentation. Returns the
/// text written to `run.txt`. Nothing in the folder is changed or removed;
/// three files are added.
pub fn recover(dir: &Path) -> Result<String, String> {
    let ended = || {
        for name in ENDED {
            if std::fs::symlink_metadata(dir.join(name)).is_ok() {
                return Err(format!(
                    "{} holds {name}: the run there ended, so there is nothing to recover",
                    dir.display()
                ));
            }
        }
        Ok(())
    };
    ended()?;
    // The journal's lock before anything is read: a run that still holds it
    // is live. Then the ended files again, for a run that ended meanwhile.
    let journal = dir.join(FILE_JOURNAL);
    let held = om_private::open_to_read(&journal, MAX_JOURNAL_BYTES as u64)
        .map_err(|e| format!("cannot open {}: {e}", journal.display()))?;
    lock(&held, &journal).map_err(|e| e.to_string())?;
    ended()?;
    let bytes = om_private::read_own(&journal, MAX_JOURNAL_BYTES)
        .map_err(|e| format!("cannot read the journal: {e}"))?;
    let r = recover_bytes(&bytes).map_err(|e| e.to_string())?;
    let s = stopped(&r.log);
    let text = recovered_lines(&r, &s);
    let put = |name: &str, what: &[u8]| -> Result<(), String> {
        let path = dir.join(name);
        let mut f = om_private::new_own(&path)
            .map_err(|e| format!("cannot make {}: {e}", path.display()))?;
        f.write_all(what)
            .and_then(|()| f.sync_all())
            .map_err(|e| format!("cannot write {}: {e}", path.display()))
    };
    put("loop.partial.log", &bytes[..r.whole_len])?;
    put(
        "loop.partial.head",
        format!("{}\n", r.log.head()).as_bytes(),
    )?;
    put("run.txt", text.as_bytes())?;
    File::open(dir)
        .and_then(|d| d.sync_all())
        .map_err(|e| format!("cannot sync {}: {e}", dir.display()))?;
    Ok(text)
}
