//! Stage OFF (packet GDN-REPLAY, ONE_MIND.md §3.4.5.6): restore points off
//! the device.
//!
//! A recurrent checkpoint the scheduler evicts from the snapshot pool is
//! written here as a page file, `<dir>/<block hash hex>.snap`, holding the
//! pool's own bytes of the slot; a later prefix hit on that block reads it
//! back into a fresh slot instead of computing the prefix again. A SQLite
//! file beside them, `<dir>/index.sqlite`, holds only the index: the block
//! hash, the SHA-256 of the bytes, the path, the size, when the file was
//! written and when it was last restored, and how often.
//!
//! Packet MEM-1 (ONE_MIND.md §3.5.6): the folder belongs to one run. The
//! scheduler's lists of what is on disk start empty, so a file an earlier
//! run left is never asked for again, and it names no model or math it could
//! be checked against. Opening the store therefore takes the folder's lock,
//! so no two runs share it, and removes the earlier run's files. Everything
//! removed can be computed again from tokens.
//!
//! A restore point is the checkpoint at a block's end and the K/V pages of
//! its chain, because the scheduler runs short of pages long before
//! snapshot slots. An evicted page worth keeping is written here too, as
//! `<dir>/<block hash hex>.page`, indexed in its own table
//! (`restore_pages`, same columns).
//!
//! The write is not the step's. A spill hands the bytes to the store's writer
//! thread and returns; until the file is there the store keeps them in memory
//! and a restore takes them from there, so what a caller sees does not depend
//! on how far the writer is. At most [`UNWRITTEN_MOST`] bytes wait: a spill
//! beyond that waits for the writer. The first write that failed is refused by
//! name at the next call and at every call after it, none of which waits for
//! the writer; [`RestoreStore::close`] waits for the last file and returns the
//! error of a write no call came after. No file is synced, because none is read
//! after its run: a start removes them all.
//!
//! A restore from a file checks the bytes against the digest this store took when it
//! wrote them. A file that no longer holds them is refused by name: the
//! scheduler has already planned on the restore, so the run stops rather
//! than resume a sequence from bytes nobody computed.
//!
//! Packet MEM-2: a file goes when the scheduler drops its block from the disk
//! ([`RestoreStore::remove`]), which it does to stay within the budget the
//! driver measures ([`half_of_the_room`]). The index is of use to this run
//! only: a start makes it anew, SQLite does not wait for the disk when it
//! writes it, and its own size counts against the budget. It holds one row
//! for each file, so it is bounded as the files are.
//!
//! Provenance: written in this repository for stage OFF, 2026-12-21. The
//! SQLite crate is the one `om-telemetry` pins (`rusqlite` =0.44.0,
//! bundled, packet OBS-1).

use crate::policy::refuse;
use om_ir::digest::{hex, unhex};
use om_ir::OmError;
use om_sched::types::DiskFile;
use rusqlite::{params, Connection};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, VecDeque};
use std::fs::TryLockError;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{SystemTime, UNIX_EPOCH};

const SITE: &str = "drive.restore";

/// What a file holds: a block's recurrent checkpoint or its K/V page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Snapshot,
    Page,
}

impl Kind {
    const ALL: [Kind; 2] = [Kind::Snapshot, Kind::Page];

    fn ext(self) -> &'static str {
        match self {
            Kind::Snapshot => "snap",
            Kind::Page => "page",
        }
    }

    fn table(self) -> &'static str {
        match self {
            Kind::Snapshot => "restore_points",
            Kind::Page => "restore_pages",
        }
    }

    fn noun(self) -> &'static str {
        match self {
            Kind::Snapshot => "snapshot",
            Kind::Page => "page",
        }
    }
}

impl From<DiskFile> for Kind {
    fn from(f: DiskFile) -> Kind {
        match f {
            DiskFile::Snapshot => Kind::Snapshot,
            DiskFile::Page => Kind::Page,
        }
    }
}

/// Bytes left on the disk that holds a folder, however they are known.
pub type Room = Box<dyn FnMut(&Path) -> Result<u64, OmError>>;

/// Bytes the file system of `dir` still has for this user.
pub fn free_bytes(dir: &Path) -> Result<u64, OmError> {
    let s = rustix::fs::statvfs(dir).map_err(|e| {
        refuse(
            SITE,
            "cannot read how much room the disk has left",
            format!("{}: {e}", dir.display()),
        )
    })?;
    Ok(s.f_bavail.saturating_mul(s.f_frsize))
}

/// What the files of a folder may take that hold `held` bytes, beside an index
/// of `index` bytes, on a disk with `free` bytes left: with the index never
/// more than they leave free. In whole multiples of `unit`, so that a few
/// blocks written elsewhere on the disk are not a new budget.
pub fn half_of_the_room(held: u64, index: u64, free: u64, unit: u64) -> u64 {
    let half = held.saturating_add(index).saturating_add(free) / 2;
    let half = half.saturating_sub(index);
    half - half % unit.max(1)
}
/// The most bytes that wait in memory for the writer: about six checkpoints of
/// 20 MB. One spill is taken whatever its size.
pub const UNWRITTEN_MOST: u64 = 128 << 20;

type Key = (Kind, [u8; 32]);

/// One file for the writer thread.
struct Job {
    key: Key,
    path: PathBuf,
    bytes: Arc<Vec<u8>>,
}

/// The thread that writes files, in the order they were handed over.
struct Writer {
    /// None once the store is dropped: the thread ends after the last job.
    jobs: Option<Sender<Job>>,
    /// Each file's digest, or why it could not be written.
    done: Receiver<(Key, Result<[u8; 32], String>)>,
    thread: Option<JoinHandle<()>>,
}

impl Writer {
    fn start() -> Result<Writer, OmError> {
        let (jobs, todo) = channel::<Job>();
        let (say, done) = channel();
        let thread = std::thread::Builder::new()
            .name("om-restore-write".into())
            .spawn(move || {
                for job in todo {
                    let out = write_file(&job.path, &job.bytes)
                        .map(|()| digest_of(&job.bytes))
                        .map_err(|e| format!("{}: {e}", job.path.display()));
                    // The store may take the memory for its own again.
                    drop(job.bytes);
                    if say.send((job.key, out)).is_err() {
                        return;
                    }
                }
            })
            .map_err(|e| refuse(SITE, "cannot start the writer of restore points", e))?;
        Ok(Writer {
            jobs: Some(jobs),
            done,
            thread: Some(thread),
        })
    }
}

/// SHA-256 by the system's own code where one is bound, as pages and states
/// are digested (`om-core::digest`): `sha2` alone does not use an M1's
/// instructions for it.
fn digest_of(bytes: &[u8]) -> [u8; 32] {
    om_engine_sys::sha256::sha256_parts(&[bytes]).unwrap_or_else(|| Sha256::digest(bytes).into())
}

/// Under a temporary name and then renamed, so a file under its own name is
/// whole.
fn write_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let whole = || {
        let mut f = std::fs::File::create(&tmp)?;
        uncached(&f)?;
        f.write_all(bytes)?;
        drop(f);
        std::fs::rename(&tmp, path)
    };
    // What a full disk took of it is given back.
    whole().inspect_err(|_| drop(std::fs::remove_file(&tmp)))
}

/// The page files of one run's spilled checkpoints and pages, and their
/// index.
pub struct RestoreStore {
    dir: PathBuf,
    /// Held from open to drop: the folder has one run at a time.
    _lock: Locked,
    db: Connection,
    /// Kind and block hash to the SHA-256 and the length of the bytes
    /// spilled for it; no SHA-256 while they wait for the writer.
    files: BTreeMap<Key, (Option<[u8; 32]>, u64)>,
    /// The bytes of those files.
    held: u64,
    writer: Writer,
    /// What the writer has not said it wrote, and its bytes.
    waiting: BTreeMap<Key, Arc<Vec<u8>>>,
    unwritten: u64,
    /// The first write that failed, and whether a call has returned it. The
    /// store takes and gives nothing after it.
    failed: Option<String>,
    told: bool,
    /// The wall times of the last spills and restores ([`TIMES_KEPT`]).
    times: VecDeque<IoTime>,
    /// Files written and read, and bytes moved, since open.
    pub stats: RestoreStats,
}

/// How many wall times a store keeps: the last ones. They are a readout for a
/// measuring run, whose log has all of them when it did no more than these; a
/// server that runs for months keeps no more (the counts are in
/// [`RestoreStats`]). About 100 KB.
pub const TIMES_KEPT: usize = 4096;

/// One spill or restore as the driver timed it: for a spill, the read of the
/// slot from the engine and the hand-over to the writer, with the wait for it
/// when too much is unwritten; for a restore, the file's read and digest check and the write of the slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IoTime {
    pub spill: bool,
    /// What moved: a checkpoint (H-OFF-2 reads these) or a page.
    pub kind: Kind,
    pub nanos: u64,
}

/// What a store has done since it was opened.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RestoreStats {
    pub spilled: u64,
    pub spilled_bytes: u64,
    pub restored: u64,
    pub restored_bytes: u64,
    /// Revision 3: the same for pages (the four above count checkpoints).
    pub spilled_pages: u64,
    pub spilled_page_bytes: u64,
    pub restored_pages: u64,
    pub restored_page_bytes: u64,
    /// Files an earlier run left in the folder, removed at open, and their
    /// bytes.
    pub cleared: u64,
    pub cleared_bytes: u64,
    /// Packet MEM-2. Files the scheduler dropped (checkpoints and pages),
    /// their bytes, and the most the folder held after an input.
    pub dropped: u64,
    pub dropped_bytes: u64,
    pub peak_bytes: u64,
}

/// The folder's lock file. Dropping it unlocks first: a lock belongs to the
/// open file, not to this handle, so closing alone leaves it held for as
/// long as a child process started meanwhile has a copy.
struct Locked(std::fs::File);

impl Locked {
    fn take(dir: &Path) -> Result<Locked, OmError> {
        let path = dir.join("lock");
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .map_err(|e| {
                refuse(
                    SITE,
                    "cannot open the lock of the restore directory",
                    format!("{}: {e}", path.display()),
                )
            })?;
        match file.try_lock() {
            Ok(()) => Ok(Locked(file)),
            Err(TryLockError::WouldBlock) => Err(refuse(
                SITE,
                "the restore directory is in use by another run",
                dir.display(),
            )),
            Err(TryLockError::Error(e)) => Err(refuse(
                SITE,
                "cannot lock the restore directory",
                format!("{}: {e}", path.display()),
            )),
        }
    }
}

impl Drop for Locked {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

/// Whether this store writes files of that name: a block hash in lower-case
/// hex and one of its endings, then `.tmp` if a crash cut the write short.
fn is_ours(name: &str) -> bool {
    let name = name.strip_suffix(".tmp").unwrap_or(name);
    Kind::ALL.iter().any(|k| {
        name.strip_suffix(k.ext())
            .and_then(|n| n.strip_suffix('.'))
            .and_then(unhex::<32>)
            .is_some()
    })
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64)
}

fn sql(e: rusqlite::Error, what: &str) -> OmError {
    refuse(SITE, what, e)
}

/// Removes the files an earlier run's store left in `dir`: how many, and
/// their bytes.
fn clear(dir: &Path) -> Result<(u64, u64), OmError> {
    let bad = |what: &str, at: &Path, e: std::io::Error| {
        refuse(SITE, what, format!("{}: {e}", at.display()))
    };
    let list = |e| bad("cannot list the restore directory", dir, e);
    let (mut files, mut bytes) = (0, 0);
    for entry in std::fs::read_dir(dir).map_err(list)? {
        let entry = entry.map_err(list)?;
        if !entry.file_name().to_str().is_some_and(is_ours) {
            continue;
        }
        let path = entry.path();
        let gone = |e| bad("cannot remove an earlier run's restore point", &path, e);
        let len = entry.metadata().map_err(gone)?.len();
        std::fs::remove_file(&path).map_err(gone)?;
        files += 1;
        bytes += len;
    }
    Ok((files, bytes))
}

/// A removal, done also when there is nothing left to remove.
fn gone(removed: std::io::Result<()>) -> std::io::Result<()> {
    match removed {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        other => other,
    }
}

/// Removes the index an earlier run's store left in `dir`.
fn clear_index(dir: &Path) -> Result<(), OmError> {
    for name in ["index.sqlite", "index.sqlite-journal"] {
        let path = dir.join(name);
        gone(std::fs::remove_file(&path)).map_err(|e| {
            refuse(
                SITE,
                "cannot remove an earlier run's restore index",
                format!("{}: {e}", path.display()),
            )
        })?;
    }
    Ok(())
}

/// Removes what a run's store left in `dir`, which no later run reads, and
/// then the folder. A file that is not the store's stays, and the folder with
/// it. Refused while a run holds the folder; a folder that is not there is
/// done already.
pub fn remove_folder(dir: &Path) -> Result<(), OmError> {
    if !dir.exists() {
        return Ok(());
    }
    let lock = Locked::take(dir)?;
    clear(dir)?;
    clear_index(dir)?;
    let path = dir.join("lock");
    let failed = |e| {
        refuse(
            SITE,
            "cannot remove the restore directory",
            format!("{}: {e}", dir.display()),
        )
    };
    if std::fs::metadata(&path).map_err(failed)?.len() == 0 {
        std::fs::remove_file(&path).map_err(failed)?;
    }
    drop(lock);
    match std::fs::remove_dir(dir) {
        Err(e) if e.kind() == std::io::ErrorKind::DirectoryNotEmpty => Ok(()),
        other => other.map_err(failed),
    }
}

impl RestoreStore {
    /// Opens (creating it) the store in `dir`, empty: files an earlier run's
    /// store left are removed and counted, every other file stays. Refused by
    /// name while another run holds the folder.
    pub fn open(dir: &Path) -> Result<RestoreStore, OmError> {
        // What is spilled is computed from prompts: its owner's alone.
        om_private::keep(dir).map_err(|e| {
            refuse(
                SITE,
                "the restore directory cannot be its owner's alone",
                format!("{}: {e}", dir.display()),
            )
        })?;
        let lock = Locked::take(dir)?;
        let (cleared, cleared_bytes) = clear(dir)?;
        // The earlier run's index says nothing this run may use, and one that
        // a crash or a full disk damaged must not stop this start.
        clear_index(dir)?;
        let db = Connection::open(dir.join("index.sqlite"))
            .map_err(|e| sql(e, "cannot open the restore index"))?;
        for (name, value) in [("synchronous", "OFF"), ("journal_mode", "MEMORY")] {
            db.pragma_update(None, name, value)
                .map_err(|e| sql(e, "cannot open the restore index"))?;
        }
        for kind in Kind::ALL {
            db.execute_batch(&format!(
                "CREATE TABLE {} (
                     block_hash TEXT PRIMARY KEY,
                     sha256 TEXT NOT NULL,
                     path TEXT NOT NULL,
                     bytes INTEGER NOT NULL,
                     written_ms INTEGER NOT NULL,
                     restored_ms INTEGER,
                     restores INTEGER NOT NULL DEFAULT 0
                 );",
                kind.table()
            ))
            .map_err(|e| sql(e, "cannot create the restore index"))?;
        }
        Ok(RestoreStore {
            dir: dir.to_path_buf(),
            _lock: lock,
            db,
            files: BTreeMap::new(),
            held: 0,
            writer: Writer::start()?,
            waiting: BTreeMap::new(),
            unwritten: 0,
            failed: None,
            told: false,
            times: VecDeque::new(),
            stats: RestoreStats {
                cleared,
                cleared_bytes,
                ..RestoreStats::default()
            },
        })
    }

    /// The directory the page files are in.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn path_of(&self, kind: Kind, hash: &[u8; 32]) -> PathBuf {
        self.dir.join(format!("{}.{}", hex(hash), kind.ext()))
    }

    /// Takes the bytes of block `hash`'s checkpoint and indexes them; the
    /// writer thread writes the file.
    pub fn spill(&mut self, hash: &[u8; 32], bytes: impl Into<Vec<u8>>) -> Result<(), OmError> {
        self.spill_kind(Kind::Snapshot, hash, bytes.into())
    }

    /// Revision 3. Takes the bytes of block `hash`'s K/V page, as
    /// [`RestoreStore::spill`] does a checkpoint's.
    pub fn spill_page(
        &mut self,
        hash: &[u8; 32],
        bytes: impl Into<Vec<u8>>,
    ) -> Result<(), OmError> {
        self.spill_kind(Kind::Page, hash, bytes.into())
    }

    /// Keeps the first failure: what follows it is its consequence.
    fn fail(&mut self, e: OmError) {
        self.failed.get_or_insert(match e {
            OmError::Refused(why) => why,
            other => other.to_string(),
        });
    }

    /// The writer has ended: nothing that waits for it will be written.
    fn ended(&mut self) {
        self.waiting.clear();
        self.unwritten = 0;
        self.fail(refuse(
            SITE,
            "the writer of restore points ended early",
            self.dir.display(),
        ));
    }

    /// One answer of the writer. The bytes wait no longer, whatever it says.
    fn written(&mut self, key: Key, out: Result<[u8; 32], String>) {
        if let Some(bytes) = self.waiting.remove(&key) {
            self.unwritten -= bytes.len() as u64;
        }
        let digest = match out {
            Ok(d) => d,
            Err(e) => {
                if let Some((_, len)) = self.files.remove(&key) {
                    self.held -= len;
                }
                return self.fail(refuse(SITE, "cannot write a restore point", e));
            }
        };
        if let Some(file) = self.files.get_mut(&key) {
            file.0 = Some(digest);
        }
        let row = self.db.execute(
            &format!(
                "UPDATE {} SET sha256 = ?2 WHERE block_hash = ?1",
                key.0.table()
            ),
            params![hex(&key.1), hex(&digest)],
        );
        if let Err(e) = row {
            self.fail(sql(e, "cannot write the restore index"));
        }
    }

    /// Takes what the writer has said so far, and then waits for it as long
    /// as `more` says. After a failure it returns that one and never waits.
    fn settle(&mut self, more: impl Fn(&RestoreStore) -> bool) -> Result<(), OmError> {
        while self.failed.is_none() {
            let Ok((key, out)) = self.writer.done.try_recv() else {
                break;
            };
            self.written(key, out);
        }
        while self.failed.is_none() && more(self) {
            match self.writer.done.recv() {
                Ok((key, out)) => self.written(key, out),
                Err(_) => self.ended(),
            }
        }
        self.sound()
    }

    fn sound(&mut self) -> Result<(), OmError> {
        let Some(why) = &self.failed else {
            return Ok(());
        };
        self.told = true;
        Err(OmError::Refused(why.clone()))
    }

    /// Waits until every file is written.
    pub fn flush(&mut self) -> Result<(), OmError> {
        self.settle(|s| !s.waiting.is_empty())
    }

    /// Waits until every file is written, ends the writer, and returns the
    /// first write that failed. A run calls this at its end: a write no call
    /// came after is answered here and nowhere else.
    pub fn close(&mut self) -> Result<(), OmError> {
        let out = self.flush();
        self.end_writer();
        out
    }

    fn end_writer(&mut self) {
        self.writer.jobs = None;
        if let Some(t) = self.writer.thread.take() {
            // One that panicked left files unanswered: `settle` says so.
            let _ = t.join();
        }
    }

    /// The bytes that wait for the writer, by what it has said so far.
    pub fn unwritten_bytes(&self) -> u64 {
        self.unwritten
    }

    fn spill_kind(&mut self, kind: Kind, hash: &[u8; 32], bytes: Vec<u8>) -> Result<(), OmError> {
        let key = (kind, *hash);
        let len = bytes.len() as u64;
        self.settle(|s| {
            s.waiting.contains_key(&key)
                || (s.unwritten > 0 && s.unwritten.saturating_add(len) > UNWRITTEN_MOST)
        })?;
        let path = self.path_of(kind, hash);
        self.db
            .execute(
                &format!(
                    "INSERT INTO {} (block_hash, sha256, path, bytes, written_ms)
                     VALUES (?1, ?5, ?2, ?3, ?4)
                     ON CONFLICT(block_hash) DO UPDATE SET sha256 = ?5, path = ?2, bytes = ?3,
                         written_ms = ?4",
                    kind.table()
                ),
                params![
                    hex(hash),
                    path.display().to_string(),
                    len as i64,
                    now_ms(),
                    // As long as the digest that takes its place, or the index grows.
                    "0".repeat(64)
                ],
            )
            .map_err(|e| sql(e, "cannot write the restore index"))?;
        let bytes = Arc::new(bytes);
        self.waiting.insert(key, Arc::clone(&bytes));
        self.unwritten += len;
        let sent = self
            .writer
            .jobs
            .as_ref()
            .map(|j| j.send(Job { key, path, bytes }));
        if !matches!(sent, Some(Ok(()))) {
            self.ended();
            return self.sound();
        }
        let old = self.files.insert(key, (None, len));
        self.held = self.held - old.map_or(0, |o| o.1) + len;
        match kind {
            Kind::Snapshot => {
                self.stats.spilled += 1;
                self.stats.spilled_bytes += len;
            }
            Kind::Page => {
                self.stats.spilled_pages += 1;
                self.stats.spilled_page_bytes += len;
            }
        }
        Ok(())
    }

    /// The bytes spilled for block `hash`: from memory while they wait for
    /// the writer, else from the file, checked against their digest.
    /// Refused by name when the store wrote nothing for `hash`, when the
    /// file cannot be read, when it is not `len` bytes, or when its bytes
    /// are not the ones written.
    pub fn restore(&mut self, hash: &[u8; 32], len: usize) -> Result<Vec<u8>, OmError> {
        self.restore_kind(Kind::Snapshot, hash, len)
    }

    /// Revision 3. The page bytes written for block `hash`, checked as
    /// [`RestoreStore::restore`] checks a checkpoint's.
    pub fn restore_page(&mut self, hash: &[u8; 32], len: usize) -> Result<Vec<u8>, OmError> {
        self.restore_kind(Kind::Page, hash, len)
    }

    fn restore_kind(
        &mut self,
        kind: Kind,
        hash: &[u8; 32],
        len: usize,
    ) -> Result<Vec<u8>, OmError> {
        self.settle(|_| false)?;
        let key = hex(hash);
        let (want, _) = *self.files.get(&(kind, *hash)).ok_or_else(|| {
            refuse(
                SITE,
                "no restore point was written for this block",
                format!("block={key}, kind={}", kind.noun()),
            )
        })?;
        let waiting = self.waiting.get(&(kind, *hash)).cloned();
        let path = self.path_of(kind, hash);
        let read = || -> std::io::Result<Vec<u8>> {
            let mut f = std::fs::File::open(&path)?;
            uncached(&f)?;
            let mut out = Vec::with_capacity(len);
            f.read_to_end(&mut out)?;
            Ok(out)
        };
        let bytes = match &waiting {
            Some(b) => b.as_ref().clone(),
            None => read().map_err(|e| {
                refuse(
                    SITE,
                    "cannot read a restore point",
                    format!("{}: {e}", path.display()),
                )
            })?,
        };
        if bytes.len() != len {
            return Err(refuse(
                SITE,
                &format!("a restore point is not one {} long", kind.noun()),
                format!(
                    "block={key}, bytes={}, {}_bytes={len}",
                    bytes.len(),
                    kind.noun()
                ),
            ));
        }
        // Bytes that never left this process are the ones spilled.
        if waiting.is_none() {
            let got = digest_of(&bytes);
            if want != Some(got) {
                return Err(refuse(
                    SITE,
                    "a restore point's bytes are not the ones written",
                    format!(
                        "block={key}, written={}, read={}",
                        want.map_or("none".into(), |w| hex(&w)),
                        hex(&got)
                    ),
                ));
            }
        }
        self.db
            .execute(
                &format!(
                    "UPDATE {} SET restored_ms = ?2, restores = restores + 1
                     WHERE block_hash = ?1",
                    kind.table()
                ),
                params![key, now_ms()],
            )
            .map_err(|e| sql(e, "cannot write the restore index"))?;
        match kind {
            Kind::Snapshot => {
                self.stats.restored += 1;
                self.stats.restored_bytes += bytes.len() as u64;
            }
            Kind::Page => {
                self.stats.restored_pages += 1;
                self.stats.restored_page_bytes += bytes.len() as u64;
            }
        }
        Ok(bytes)
    }

    /// Packet MEM-2. Deletes the file written for block `hash`, and its row.
    /// Refused by name when this run wrote none: the folder is not asked what
    /// it holds, and nothing else in it is touched. A file somebody removed
    /// already is as gone as it was to be.
    pub fn remove(&mut self, kind: Kind, hash: &[u8; 32]) -> Result<(), OmError> {
        self.settle(|s| s.waiting.contains_key(&(kind, *hash)))?;
        let key = hex(hash);
        let (_, len) = self.files.remove(&(kind, *hash)).ok_or_else(|| {
            refuse(
                SITE,
                "no restore point was written for this block",
                format!("block={key}, kind={}", kind.noun()),
            )
        })?;
        let path = self.path_of(kind, hash);
        gone(std::fs::remove_file(&path)).map_err(|e| {
            refuse(
                SITE,
                "cannot remove a restore point",
                format!("{}: {e}", path.display()),
            )
        })?;
        self.db
            .execute(
                &format!("DELETE FROM {} WHERE block_hash = ?1", kind.table()),
                params![key],
            )
            .map_err(|e| sql(e, "cannot write the restore index"))?;
        self.held -= len;
        self.stats.dropped += 1;
        self.stats.dropped_bytes += len;
        Ok(())
    }

    /// The bytes of the files in the folder, with those still to be written.
    pub fn held_bytes(&self) -> u64 {
        self.held
    }

    /// Notes what the folder holds now that an input's work is done.
    pub(crate) fn settled(&mut self) {
        self.stats.peak_bytes = self.stats.peak_bytes.max(self.held);
    }

    /// The bytes of the index.
    pub fn index_bytes(&self) -> Result<u64, OmError> {
        let ask = |name| {
            self.db
                .pragma_query_value(None, name, |r| r.get::<_, i64>(0))
                .map_err(|e| sql(e, "cannot read the restore index"))
        };
        Ok(ask("page_count")? as u64 * ask("page_size")? as u64)
    }

    /// Notes the driver's wall time of one spill or restore. Measurement
    /// only: it never enters the run record.
    pub fn note_time(&mut self, t: IoTime) {
        if self.times.len() == TIMES_KEPT {
            self.times.pop_front();
        }
        self.times.push_back(t);
    }

    /// The driver's wall times of the last [`TIMES_KEPT`] spills and
    /// restores, in order (PR-OFF-1's H-OFF-2 reads the spills).
    pub fn times(&self) -> Vec<IoTime> {
        self.times.iter().copied().collect()
    }

    /// The index rows, for a readout: (block hash, sha256, bytes, restores).
    pub fn rows(&mut self) -> Result<Vec<(String, String, u64, u64)>, OmError> {
        self.flush()?;
        let mut q = self
            .db
            .prepare(
                "SELECT block_hash, sha256, bytes, restores FROM restore_points
                 ORDER BY block_hash",
            )
            .map_err(|e| sql(e, "cannot read the restore index"))?;
        let it = q
            .query_map([], |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get::<_, i64>(2)? as u64,
                    r.get::<_, i64>(3)? as u64,
                ))
            })
            .map_err(|e| sql(e, "cannot read the restore index"))?;
        it.collect::<Result<_, _>>()
            .map_err(|e| sql(e, "cannot read the restore index"))
    }
}

/// Every file handed over is written before the folder's lock goes: a later
/// store must find whole files to clear, not one being written. A failure no
/// call has returned (the run ended without [`RestoreStore::close`]) goes to
/// standard error, the only place left.
impl Drop for RestoreStore {
    fn drop(&mut self) {
        let told = self.told;
        if let (Err(e), false) = (self.close(), told) {
            eprintln!("om-drive: {e}");
        }
    }
}

/// Keeps a restore point's bytes out of the file cache, so a restore reads
/// the SSD and does not hold 20 MB of page cache per point (PR-OFF-1):
/// `F_NOCACHE` on macOS, nothing elsewhere.
fn uncached(f: &std::fs::File) -> std::io::Result<()> {
    om_engine_sys::file_cache::uncached(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp() -> PathBuf {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!("om-restore-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn a_spilled_checkpoint_comes_back_byte_for_byte_and_is_indexed() {
        let dir = tmp();
        let mut s = RestoreStore::open(&dir).unwrap();
        let bytes: Vec<u8> = (0..4096u32).map(|i| (i * 7 % 251) as u8).collect();
        s.spill(&[3; 32], bytes.clone()).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&dir).unwrap().permissions().mode();
            assert_eq!(mode & 0o7777, 0o700, "other accounts reach what is spilled");
        }
        assert_eq!(s.restore(&[3; 32], bytes.len()).unwrap(), bytes);
        let rows = s.rows().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0, hex(&[3; 32]));
        assert_eq!(rows[0].1, hex(&Sha256::digest(&bytes)));
        assert_eq!((rows[0].2, rows[0].3), (4096, 1));
        assert!(!dir.join(format!("{}.snap.tmp", hex(&[3; 32]))).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// What a caller sees does not depend on the writer: while it cannot get on,
    /// a restore has the bytes, a removal and a second spill of the block wait
    /// for the file, and no more than the limit is held in memory.
    #[test]
    fn what_waits_for_the_writer_is_restored_from_memory_and_is_bounded() {
        let dir = tmp();
        let mut s = RestoreStore::open(&dir).unwrap();
        let big = |i: u8| vec![i; (UNWRITTEN_MOST / 4) as usize];
        for i in 0..12u8 {
            s.spill(&[i; 32], big(i)).unwrap();
            assert!(s.unwritten_bytes() <= UNWRITTEN_MOST);
            assert_eq!(s.restore(&[i; 32], big(i).len()).unwrap(), big(i));
        }
        assert_eq!(s.held_bytes(), 3 * UNWRITTEN_MOST);
        s.spill(&[11; 32], big(77)).unwrap();
        assert_eq!(s.restore(&[11; 32], big(0).len()).unwrap(), big(77));
        s.remove(Kind::Snapshot, &[11; 32]).unwrap();
        assert!(!dir.join(format!("{}.snap", hex(&[11; 32]))).exists());
        s.flush().unwrap();
        assert_eq!((s.unwritten_bytes(), s.waiting.len()), (0, 0));
        // Now from the files.
        for i in 0..11u8 {
            assert_eq!(s.restore(&[i; 32], big(i).len()).unwrap(), big(i));
        }
        let rows = s.rows().unwrap();
        assert_eq!(rows.len(), 11);
        assert!(rows.iter().all(|r| r.1.len() == 64 && r.3 == 2), "{rows:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Runs `f` on a thread of its own: a call that waits for an answer that
    /// never comes fails the test instead of holding it.
    fn in_time(f: impl FnOnce() + Send + 'static) {
        let (say, done) = channel();
        let t = std::thread::spawn(move || {
            f();
            let _ = say.send(());
        });
        match done.recv_timeout(std::time::Duration::from_secs(60)) {
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!("a call never returned"),
            _ => t.join().unwrap(),
        }
    }

    /// A store in `dir` that cannot write the file of block `[1; 32]`: a
    /// folder has its name.
    fn blocked(dir: &Path) -> RestoreStore {
        let s = RestoreStore::open(dir).unwrap();
        std::fs::create_dir(dir.join(format!("{}.snap", hex(&[1; 32])))).unwrap();
        s
    }

    /// A writer held on the file of block `[9; 32]` until `release` is sent:
    /// its temporary name is a FIFO, which no write gets past until it is read.
    #[cfg(unix)]
    fn held(dir: &Path) -> (RestoreStore, Sender<()>, JoinHandle<()>) {
        let s = RestoreStore::open(dir).unwrap();
        let fifo = dir.join(format!("{}.snap.tmp", hex(&[9; 32])));
        let made = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap();
        assert!(made.success(), "mkfifo {}", fifo.display());
        let (release, go) = channel::<()>();
        let reader = std::thread::spawn(move || {
            let _ = go.recv();
            let mut sink = Vec::new();
            std::fs::File::open(&fifo)
                .unwrap()
                .read_to_end(&mut sink)
                .unwrap();
        });
        (s, release, reader)
    }

    /// Night review 2026-12-29 (PR 324): with the writer held, a second spill of a
    /// block whose file is still waiting waits for that file, so the count of what
    /// waits comes back to 0 and the block gives back its last bytes; and no spill
    /// takes more than the limit into memory. Both passed with the waits removed,
    /// because an unheld writer is done before the next call.
    #[cfg(unix)]
    #[test]
    fn a_held_writer_bounds_what_waits_and_a_respill_waits_for_its_file() {
        in_time(|| {
            let dir = tmp();
            let (mut s, release, reader) = held(&dir);
            s.spill(&[9; 32], [9u8; 64]).unwrap();
            s.spill(&[5; 32], vec![5u8; 4096]).unwrap();
            assert_eq!(s.unwritten_bytes(), 64 + 4096);
            let late = {
                let release = release.clone();
                std::thread::spawn(move || {
                    std::thread::sleep(std::time::Duration::from_millis(300));
                    let _ = release.send(());
                })
            };
            // Block [5; 32] waits behind [9; 32]: this spill must wait for it.
            s.spill(&[5; 32], vec![6u8; 4096]).unwrap();
            late.join().unwrap();
            reader.join().unwrap();
            s.flush().unwrap();
            assert_eq!((s.unwritten_bytes(), s.waiting.len()), (0, 0));
            assert_eq!(s.restore(&[5; 32], 4096).unwrap(), vec![6u8; 4096]);
            drop(s);
            let _ = std::fs::remove_dir_all(&dir);

            let dir = tmp();
            let (mut s, release, reader) = held(&dir);
            s.spill(&[9; 32], [9u8; 64]).unwrap();
            let quarter = (UNWRITTEN_MOST / 4) as usize;
            for i in 0..3u8 {
                s.spill(&[i; 32], vec![i; quarter]).unwrap();
            }
            let late = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(300));
                let _ = release.send(());
            });
            // A fourth quarter is past the limit while the writer is held.
            s.spill(&[3; 32], vec![3u8; quarter]).unwrap();
            assert!(
                s.unwritten_bytes() <= UNWRITTEN_MOST,
                "{}",
                s.unwritten_bytes()
            );
            late.join().unwrap();
            reader.join().unwrap();
            s.flush().unwrap();
            drop(s);
            let _ = std::fs::remove_dir_all(&dir);
        });
    }

    #[test]
    fn after_a_failed_write_every_call_returns_its_error_and_none_waits() {
        in_time(|| {
            let dir = tmp();
            let mut s = blocked(&dir);
            s.spill(&[1; 32], [1; 64]).unwrap();
            // The writer may have answered already, and then this call is the
            // first to return the failure (night review 2026-12-29: about one
            // run in eight under load).
            let second = s.spill(&[2; 32], [2; 32]);
            let first = s.flush().unwrap_err().to_string();
            if let Err(e) = second {
                assert_eq!(e.to_string(), first);
            }
            assert!(first.contains("cannot write a restore point"), "{first}");
            assert!(first.contains(&hex(&[1; 32])), "{first}");
            let again = [
                s.flush(),
                s.spill(&[1; 32], [1; 64]),
                s.spill(&[3; 32], vec![3; UNWRITTEN_MOST as usize]),
                s.restore(&[1; 32], 64).map(|_| ()),
                s.remove(Kind::Snapshot, &[1; 32]),
                s.rows().map(|_| ()),
                s.close(),
            ];
            for e in again {
                assert_eq!(e.unwrap_err().to_string(), first);
            }
            // The file that is not there is not counted, nor its bytes held.
            assert!(!s.waiting.contains_key(&(Kind::Snapshot, [1; 32])));
            assert!(s.held_bytes() <= 32 && s.unwritten_bytes() <= 32);
            assert!(!dir.join(format!("{}.snap.tmp", hex(&[1; 32]))).exists());
            let _ = std::fs::remove_dir_all(&dir);
        });
    }

    #[test]
    fn a_writer_that_ended_early_is_refused_and_not_waited_for() {
        in_time(|| {
            let dir = tmp();
            let mut s = RestoreStore::open(&dir).unwrap();
            s.writer.jobs = None;
            s.writer.thread.take().unwrap().join().unwrap();
            let first = s.spill(&[1; 32], [1; 64]).unwrap_err().to_string();
            assert!(first.contains("ended early"), "{first}");
            assert_eq!(s.flush().unwrap_err().to_string(), first);
            assert_eq!((s.unwritten_bytes(), s.waiting.len()), (0, 0));
            assert_eq!(s.close().unwrap_err().to_string(), first);
            let _ = std::fs::remove_dir_all(&dir);
        });
    }

    #[test]
    fn closing_waits_for_the_last_write_and_returns_its_error() {
        in_time(|| {
            let dir = tmp();
            let mut s = blocked(&dir);
            s.spill(&[2; 32], [2; 32]).unwrap();
            s.spill(&[1; 32], [1; 64]).unwrap();
            let e = s.close().unwrap_err().to_string();
            assert!(e.contains("cannot write a restore point"), "{e}");
            drop(s);
            let _ = std::fs::remove_dir_all(&dir);

            let mut s = RestoreStore::open(&dir).unwrap();
            s.spill(&[2; 32], [2; 32]).unwrap();
            s.close().unwrap();
            assert!(dir.join(format!("{}.snap", hex(&[2; 32]))).exists());
            // Closed is closed: nothing more is taken, and nothing waits.
            s.close().unwrap();
            let e = s.spill(&[3; 32], [3; 32]).unwrap_err().to_string();
            assert!(e.contains("ended early"), "{e}");
            let _ = std::fs::remove_dir_all(&dir);
        });
    }

    /// Packet MEM-2. A dropped file leaves the folder, the index and the
    /// count, once; its neighbour of the other kind stays; the same block may
    /// be written again; a file the store did not write is never touched.
    #[test]
    fn a_dropped_file_leaves_the_folder_the_index_and_the_count() {
        let dir = tmp();
        let mut s = RestoreStore::open(&dir).unwrap();
        s.spill(&[3; 32], [7; 512]).unwrap();
        s.spill_page(&[3; 32], [8; 100]).unwrap();
        s.settled();
        assert_eq!(s.held_bytes(), 612);
        s.remove(Kind::Snapshot, &[3; 32]).unwrap();
        s.settled();
        assert_eq!(s.held_bytes(), 100);
        assert_eq!(
            (s.stats.dropped, s.stats.dropped_bytes, s.stats.peak_bytes),
            (1, 512, 612)
        );
        assert!(!dir.join(format!("{}.snap", hex(&[3; 32]))).exists());
        assert!(s.rows().unwrap().is_empty());
        assert_eq!(s.restore_page(&[3; 32], 100).unwrap(), [8; 100]);
        let e = s.restore(&[3; 32], 512).unwrap_err().to_string();
        assert!(e.contains("no restore point was written"), "{e}");
        let stranger = dir.join(format!("{}.snap", hex(&[4; 32])));
        std::fs::write(&stranger, b"not ours").unwrap();
        for h in [[3; 32], [4; 32]] {
            let e = s.remove(Kind::Snapshot, &h).unwrap_err().to_string();
            assert!(e.contains("no restore point was written"), "{e}");
        }
        assert!(stranger.exists());
        s.spill(&[3; 32], [9; 256]).unwrap();
        s.spill(&[3; 32], [9; 128]).unwrap();
        assert_eq!(s.held_bytes(), 228, "a file written over counts once");
        // Somebody else's removal is no reason to stop; a file that is there
        // and cannot be removed is.
        s.flush().unwrap();
        let path = dir.join(format!("{}.snap", hex(&[3; 32])));
        std::fs::remove_file(&path).unwrap();
        s.remove(Kind::Snapshot, &[3; 32]).unwrap();
        assert_eq!(s.held_bytes(), 100);
        s.spill(&[3; 32], [9; 128]).unwrap();
        s.flush().unwrap();
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        let e = s.remove(Kind::Snapshot, &[3; 32]).unwrap_err().to_string();
        assert!(e.contains("cannot remove a restore point"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_folder_may_hold_half_of_what_it_and_the_free_space_make() {
        assert_eq!(half_of_the_room(0, 0, 1000, 1), 500);
        assert_eq!(half_of_the_room(500, 0, 500, 1), 500, "at the balance");
        assert_eq!(half_of_the_room(500, 0, 100, 1), 300, "a disk filled up");
        assert_eq!(half_of_the_room(400, 100, 500, 1), 400, "beside its index");
        assert_eq!(half_of_the_room(0, 100, 50, 1), 0, "the index is over");
        assert_eq!(half_of_the_room(0, 0, 1000, 64), 448);
        assert_eq!(half_of_the_room(0, 0, 60, 64), 0);
        assert_eq!(half_of_the_room(u64::MAX, 9, 9, 0), u64::MAX / 2 - 9);
        let e = free_bytes(Path::new("/no/such/folder"))
            .unwrap_err()
            .to_string();
        assert!(e.contains("cannot read how much room"), "{e}");
    }

    /// What `df` says a user may still write, to within what other programs
    /// write meanwhile.
    #[test]
    fn the_free_bytes_are_those_df_reports() {
        let dir = std::env::temp_dir();
        let df = std::process::Command::new("df")
            .args(["-k", "-P"])
            .arg(&dir)
            .output()
            .unwrap();
        let text = String::from_utf8(df.stdout).unwrap();
        let line = text.lines().last().unwrap();
        let kb: u64 = line.split_whitespace().nth(3).unwrap().parse().unwrap();
        let free = free_bytes(&dir).unwrap();
        assert!(
            free.abs_diff(kb * 1024) < 256 << 20,
            "{free} against {kb} KB"
        );
    }

    #[test]
    fn the_last_times_come_back_in_order_and_take_no_room_on_disk() {
        let dir = tmp();
        let mut s = RestoreStore::open(&dir).unwrap();
        let index = s.index_bytes().unwrap();
        assert_eq!(
            index,
            std::fs::metadata(dir.join("index.sqlite")).unwrap().len()
        );
        for nanos in 0..TIMES_KEPT as u64 + 3 {
            s.note_time(IoTime {
                kind: Kind::Page,
                spill: nanos % 2 == 0,
                nanos,
            });
        }
        let t = s.times();
        assert_eq!(t.len(), TIMES_KEPT);
        assert!(t.iter().map(|t| t.nanos).eq(3..TIMES_KEPT as u64 + 3));
        assert_eq!(s.index_bytes().unwrap(), index);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The index grows with the files at hand, not with the files written.
    #[test]
    fn the_index_stays_as_small_as_the_files_are_few() {
        let dir = tmp();
        let mut s = RestoreStore::open(&dir).unwrap();
        let name = |i: u32| -> [u8; 32] { Sha256::digest(i.to_le_bytes()).into() };
        let mut early = 0;
        for i in 0..4000u32 {
            s.spill_page(&name(i), [1; 8]).unwrap();
            if i >= 50 {
                s.remove(Kind::Page, &name(i - 50)).unwrap();
            }
            if i == 400 {
                early = s.index_bytes().unwrap();
            }
        }
        let end = s.index_bytes().unwrap();
        assert!(end <= early + early / 4, "{early} bytes, then {end}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_damaged_index_does_not_stop_a_start() {
        let dir = tmp();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("index.sqlite"), vec![7u8; 9000]).unwrap();
        std::fs::write(dir.join("index.sqlite-journal"), b"half").unwrap();
        let mut s = RestoreStore::open(&dir).unwrap();
        s.spill(&[1; 32], [1; 64]).unwrap();
        assert_eq!(s.rows().unwrap().len(), 1);
        drop(s);
        std::fs::remove_file(dir.join("index.sqlite")).unwrap();
        std::fs::create_dir(dir.join("index.sqlite")).unwrap();
        let e = RestoreStore::open(&dir).err().unwrap().to_string();
        assert!(e.contains("earlier run's restore index"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_changed_short_or_unknown_restore_point_is_refused_by_name() {
        let dir = tmp();
        let mut s = RestoreStore::open(&dir).unwrap();
        let bytes = vec![9u8; 512];
        s.spill(&[1; 32], bytes.clone()).unwrap();
        s.flush().unwrap();
        let e = s.restore(&[2; 32], 512).unwrap_err().to_string();
        assert!(e.contains("no restore point was written"), "{e}");
        let e = s.restore(&[1; 32], 1024).unwrap_err().to_string();
        assert!(e.contains("not one snapshot long"), "{e}");
        let mut changed = bytes.clone();
        changed[100] ^= 1;
        std::fs::write(dir.join(format!("{}.snap", hex(&[1; 32]))), &changed).unwrap();
        let e = s.restore(&[1; 32], 512).unwrap_err().to_string();
        assert!(e.contains("not the ones written"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_page_and_a_checkpoint_of_one_block_are_kept_apart() {
        let dir = tmp();
        let page: Vec<u8> = (0..2048u32).map(|i| (i * 13 % 241) as u8).collect();
        let snap = vec![7u8; 1024];
        {
            let mut s = RestoreStore::open(&dir).unwrap();
            s.spill_page(&[4; 32], page.clone()).unwrap();
            s.spill(&[4; 32], snap.clone()).unwrap();
            assert_eq!(s.restore_page(&[4; 32], page.len()).unwrap(), page);
            assert_eq!(s.restore(&[4; 32], snap.len()).unwrap(), snap);
            assert_eq!((s.stats.spilled, s.stats.spilled_pages), (1, 1));
            assert_eq!((s.stats.restored, s.stats.restored_pages), (1, 1));
            assert_eq!(
                (s.stats.spilled_bytes, s.stats.spilled_page_bytes),
                (1024, 2048)
            );
            let e = s
                .restore_page(&[5; 32], page.len())
                .unwrap_err()
                .to_string();
            assert!(e.contains("no restore point was written"), "{e}");
        }
        assert!(dir.join(format!("{}.page", hex(&[4; 32]))).exists());
        assert!(dir.join(format!("{}.snap", hex(&[4; 32]))).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_start_removes_an_earlier_runs_files_and_nothing_else() {
        let dir = tmp();
        {
            let mut s = RestoreStore::open(&dir).unwrap();
            assert_eq!((s.stats.cleared, s.stats.cleared_bytes), (0, 0));
            s.spill(&[1; 32], [1u8; 64]).unwrap();
            s.spill_page(&[2; 32], [2u8; 100]).unwrap();
        }
        // What a crash in the middle of a write leaves.
        for (kind, len) in [("snap", 7usize), ("page", 9)] {
            let cut = dir.join(format!("{}.{kind}.tmp", hex(&[3; 32])));
            std::fs::write(cut, vec![0u8; len]).unwrap();
        }
        let others = [
            format!("{}.snap", "AB".repeat(32)),
            "0707.snap".into(),
            format!("{}.txt", hex(&[4; 32])),
            format!("{}.tmp", hex(&[4; 32])),
            format!("{}snap", hex(&[4; 32])),
            "notes".into(),
        ];
        for name in &others {
            std::fs::write(dir.join(name), b"not ours").unwrap();
        }
        let mut s = RestoreStore::open(&dir).unwrap();
        assert_eq!((s.stats.cleared, s.stats.cleared_bytes), (4, 180));
        let mut left: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| n != "lock" && !n.starts_with("index.sqlite"))
            .collect();
        left.sort();
        let mut want = others.to_vec();
        want.sort();
        assert_eq!(left, want);
        // No row and no digest of the earlier run is left either.
        let rows = "SELECT (SELECT COUNT(*) FROM restore_points) + COUNT(*) FROM restore_pages";
        let rows: i64 = s.db.query_row(rows, [], |r| r.get(0)).unwrap();
        assert_eq!(rows, 0);
        for e in [s.restore(&[1; 32], 64), s.restore_page(&[2; 32], 100)] {
            let e = e.unwrap_err().to_string();
            assert!(e.contains("no restore point was written"), "{e}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn what_cannot_be_removed_refuses_the_start_and_the_lock_file_keeps_its_bytes() {
        let dir = tmp();
        std::fs::create_dir_all(dir.join(format!("{}.snap", hex(&[1; 32])))).unwrap();
        std::fs::write(dir.join("lock"), b"notes").unwrap();
        let e = RestoreStore::open(&dir).err().unwrap().to_string();
        assert!(e.contains("cannot remove an earlier run's"), "{e}");
        assert_eq!(std::fs::read(dir.join("lock")).unwrap(), b"notes");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Packet SSD-ON: the folder a server made by itself goes with its run.
    #[test]
    fn a_folder_is_removed_with_its_runs_files_and_no_one_elses() {
        let dir = tmp();
        remove_folder(&dir).unwrap();
        let fill = || {
            let mut s = RestoreStore::open(&dir).unwrap();
            s.spill(&[1; 32], [1; 64]).unwrap();
            s.spill_page(&[1; 32], [1; 64]).unwrap();
            s.close().unwrap();
            s
        };
        let held = fill();
        let e = remove_folder(&dir).unwrap_err().to_string();
        assert!(e.contains("in use by another run"), "{e}");
        assert!(dir.join(format!("{}.snap", hex(&[1; 32]))).exists());
        drop(held);
        remove_folder(&dir).unwrap();
        assert!(!dir.exists());
        // A file of somebody else's stays, and the folder with it.
        drop(fill());
        std::fs::write(dir.join("notes"), b"mine").unwrap();
        std::fs::write(dir.join("lock"), b"mine too").unwrap();
        remove_folder(&dir).unwrap();
        let mut left: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        assert_eq!(left, ["lock", "notes"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_folder_another_run_holds_is_refused_and_keeps_its_files() {
        let dir = tmp();
        let mut first = RestoreStore::open(&dir).unwrap();
        let before = now_ms();
        first.spill(&[1; 32], [1u8; 64]).unwrap();
        let at: i64 = first
            .db
            .query_row("SELECT written_ms FROM restore_points", [], |r| r.get(0))
            .unwrap();
        assert!(before > 1_767_225_600_000 && at >= before, "{at}");
        let e = RestoreStore::open(&dir).err().unwrap().to_string();
        assert!(e.contains("in use by another run"), "{e}");
        assert_eq!(first.restore(&[1; 32], 64).unwrap(), vec![1u8; 64]);
        // A child process started meanwhile holds the same open file.
        let childs = first._lock.0.try_clone().unwrap();
        drop(first);
        assert_eq!(RestoreStore::open(&dir).unwrap().stats.cleared, 1);
        drop(childs);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
