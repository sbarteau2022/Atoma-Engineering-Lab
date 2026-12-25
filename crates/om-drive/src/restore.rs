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
//! A restore checks the bytes against the digest this store took when it
//! wrote them. A file that no longer holds them is refused by name: the
//! scheduler has already planned on the restore, so the run stops rather
//! than resume a sequence from bytes nobody computed.
//!
//! Packet MEM-2: a file goes when the scheduler drops its block from the disk
//! ([`RestoreStore::remove`]), which it does to stay within the budget the
//! driver measures ([`half_of_the_room`]). The index is of use to this run
//! only, so SQLite does not wait for the disk when it writes it.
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
use std::collections::BTreeMap;
use std::fs::TryLockError;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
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

    fn code(self) -> i64 {
        match self {
            Kind::Snapshot => 0,
            Kind::Page => 1,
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

/// What a folder that holds `held` bytes on a disk with `free` bytes left may
/// hold: never more than it leaves free. In whole multiples of `unit`, so
/// that a few blocks written elsewhere on the disk are not a new budget.
pub fn half_of_the_room(held: u64, free: u64, unit: u64) -> u64 {
    let half = held.saturating_add(free) / 2;
    half - half % unit.max(1)
}

/// The page files of one run's spilled checkpoints and pages, and their
/// index.
pub struct RestoreStore {
    dir: PathBuf,
    /// Held from open to drop: the folder has one run at a time.
    _lock: Locked,
    db: Connection,
    /// Kind and block hash to the SHA-256 and the length of the bytes
    /// written for it.
    files: BTreeMap<(Kind, [u8; 32]), ([u8; 32], u64)>,
    /// The bytes of those files.
    held: u64,
    /// Files written and read, and bytes moved, since open.
    pub stats: RestoreStats,
}

/// One spill or restore as the driver timed it: for a spill, the read of the
/// slot from the engine and the file's write, sync and rename; for a restore,
/// the file's read and digest check and the write of the slot.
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

impl RestoreStore {
    /// Opens (creating it) the store in `dir`, empty: files an earlier run's
    /// store left are removed and counted, every other file stays. Refused by
    /// name while another run holds the folder.
    pub fn open(dir: &Path) -> Result<RestoreStore, OmError> {
        std::fs::create_dir_all(dir).map_err(|e| {
            refuse(
                SITE,
                "cannot create the restore directory",
                format!("{}: {e}", dir.display()),
            )
        })?;
        let lock = Locked::take(dir)?;
        let (cleared, cleared_bytes) = clear(dir)?;
        let db = Connection::open(dir.join("index.sqlite"))
            .map_err(|e| sql(e, "cannot open the restore index"))?;
        db.pragma_update(None, "synchronous", "OFF")
            .map_err(|e| sql(e, "cannot open the restore index"))?;
        for kind in Kind::ALL {
            db.execute_batch(&format!(
                "CREATE TABLE IF NOT EXISTS {0} (
                     block_hash TEXT PRIMARY KEY,
                     sha256 TEXT NOT NULL,
                     path TEXT NOT NULL,
                     bytes INTEGER NOT NULL,
                     written_ms INTEGER NOT NULL,
                     restored_ms INTEGER,
                     restores INTEGER NOT NULL DEFAULT 0
                 );
                 DELETE FROM {0};",
                kind.table()
            ))
            .map_err(|e| sql(e, "cannot create the restore index"))?;
        }
        db.execute_batch(
            "CREATE TABLE IF NOT EXISTS restore_times (
                 kind INTEGER NOT NULL,
                 spill INTEGER NOT NULL,
                 ns INTEGER NOT NULL
             );
             DELETE FROM restore_times;",
        )
        .map_err(|e| sql(e, "cannot create the restore index"))?;
        Ok(RestoreStore {
            dir: dir.to_path_buf(),
            _lock: lock,
            db,
            files: BTreeMap::new(),
            held: 0,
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

    /// Writes the bytes of block `hash`'s checkpoint and indexes them. The
    /// file is written under a temporary name, synced and then renamed, so
    /// a crash leaves either the whole file or none.
    pub fn spill(&mut self, hash: &[u8; 32], bytes: &[u8]) -> Result<(), OmError> {
        self.spill_kind(Kind::Snapshot, hash, bytes)
    }

    /// Revision 3. Writes the bytes of block `hash`'s K/V page, as
    /// [`RestoreStore::spill`] does a checkpoint's.
    pub fn spill_page(&mut self, hash: &[u8; 32], bytes: &[u8]) -> Result<(), OmError> {
        self.spill_kind(Kind::Page, hash, bytes)
    }

    fn spill_kind(&mut self, kind: Kind, hash: &[u8; 32], bytes: &[u8]) -> Result<(), OmError> {
        let path = self.path_of(kind, hash);
        let tmp = path.with_extension(format!("{}.tmp", kind.ext()));
        let write = || -> std::io::Result<()> {
            let mut f = std::fs::File::create(&tmp)?;
            uncached(&f)?;
            f.write_all(bytes)?;
            f.sync_all()?;
            std::fs::rename(&tmp, &path)
        };
        write().map_err(|e| {
            refuse(
                SITE,
                "cannot write a restore point",
                format!("{}: {e}", path.display()),
            )
        })?;
        let digest: [u8; 32] = Sha256::digest(bytes).into();
        self.db
            .execute(
                &format!(
                    "INSERT INTO {} (block_hash, sha256, path, bytes, written_ms)
                     VALUES (?1, ?2, ?3, ?4, ?5)
                     ON CONFLICT(block_hash) DO UPDATE SET sha256 = ?2, path = ?3, bytes = ?4,
                         written_ms = ?5",
                    kind.table()
                ),
                params![
                    hex(hash),
                    hex(&digest),
                    path.display().to_string(),
                    bytes.len() as i64,
                    now_ms()
                ],
            )
            .map_err(|e| sql(e, "cannot write the restore index"))?;
        let len = bytes.len() as u64;
        let old = self.files.insert((kind, *hash), (digest, len));
        self.held = self.held - old.map_or(0, |o| o.1) + len;
        match kind {
            Kind::Snapshot => {
                self.stats.spilled += 1;
                self.stats.spilled_bytes += bytes.len() as u64;
            }
            Kind::Page => {
                self.stats.spilled_pages += 1;
                self.stats.spilled_page_bytes += bytes.len() as u64;
            }
        }
        Ok(())
    }

    /// The bytes written for block `hash`, checked against their digest.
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
        let key = hex(hash);
        let (want, _) = *self.files.get(&(kind, *hash)).ok_or_else(|| {
            refuse(
                SITE,
                "no restore point was written for this block",
                format!("block={key}, kind={}", kind.noun()),
            )
        })?;
        let path = self.path_of(kind, hash);
        let read = || -> std::io::Result<Vec<u8>> {
            let mut f = std::fs::File::open(&path)?;
            uncached(&f)?;
            let mut out = Vec::with_capacity(len);
            f.read_to_end(&mut out)?;
            Ok(out)
        };
        let bytes = read().map_err(|e| {
            refuse(
                SITE,
                "cannot read a restore point",
                format!("{}: {e}", path.display()),
            )
        })?;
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
        let got: [u8; 32] = Sha256::digest(&bytes).into();
        if got != want {
            return Err(refuse(
                SITE,
                "a restore point's bytes are not the ones written",
                format!("block={key}, written={}, read={}", hex(&want), hex(&got)),
            ));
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
    /// it holds, and nothing else in it is touched.
    pub fn remove(&mut self, kind: Kind, hash: &[u8; 32]) -> Result<(), OmError> {
        let key = hex(hash);
        let (_, len) = self.files.remove(&(kind, *hash)).ok_or_else(|| {
            refuse(
                SITE,
                "no restore point was written for this block",
                format!("block={key}, kind={}", kind.noun()),
            )
        })?;
        let path = self.path_of(kind, hash);
        std::fs::remove_file(&path).map_err(|e| {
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

    /// The bytes of the files in the folder.
    pub fn held_bytes(&self) -> u64 {
        self.held
    }

    /// Notes what the folder holds now that an input's work is done.
    pub(crate) fn settled(&mut self) {
        self.stats.peak_bytes = self.stats.peak_bytes.max(self.held);
    }

    /// Notes the driver's wall time of one spill or restore. Measurement
    /// only: it stays in the index and never enters the run record.
    pub fn note_time(&mut self, t: IoTime) -> Result<(), OmError> {
        self.db
            .execute(
                "INSERT INTO restore_times (kind, spill, ns) VALUES (?1, ?2, ?3)",
                params![t.kind.code(), t.spill, t.nanos.min(i64::MAX as u64) as i64],
            )
            .map_err(|e| sql(e, "cannot write the restore index"))?;
        Ok(())
    }

    /// The driver's wall time of each spill and restore, in order (PR-OFF-1's
    /// H-OFF-2 reads the spills).
    pub fn times(&self) -> Result<Vec<IoTime>, OmError> {
        let bad = |e| sql(e, "cannot read the restore index");
        let mut q = self
            .db
            .prepare("SELECT kind, spill, ns FROM restore_times ORDER BY rowid")
            .map_err(bad)?;
        let it = q
            .query_map([], |r| {
                Ok(IoTime {
                    kind: if r.get::<_, i64>(0)? == Kind::Page.code() {
                        Kind::Page
                    } else {
                        Kind::Snapshot
                    },
                    spill: r.get(1)?,
                    nanos: r.get::<_, i64>(2)? as u64,
                })
            })
            .map_err(bad)?;
        it.collect::<Result<_, _>>().map_err(bad)
    }

    /// The index rows, for a readout: (block hash, sha256, bytes, restores).
    pub fn rows(&self) -> Result<Vec<(String, String, u64, u64)>, OmError> {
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
        s.spill(&[3; 32], &bytes).unwrap();
        assert_eq!(s.restore(&[3; 32], bytes.len()).unwrap(), bytes);
        let rows = s.rows().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0, hex(&[3; 32]));
        assert_eq!(rows[0].1, hex(&Sha256::digest(&bytes)));
        assert_eq!((rows[0].2, rows[0].3), (4096, 1));
        assert!(!dir.join(format!("{}.snap.tmp", hex(&[3; 32]))).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Packet MEM-2. A dropped file leaves the folder, the index and the
    /// count, once; its neighbour of the other kind stays; the same block may
    /// be written again; a file the store did not write is never touched.
    #[test]
    fn a_dropped_file_leaves_the_folder_the_index_and_the_count() {
        let dir = tmp();
        let mut s = RestoreStore::open(&dir).unwrap();
        s.spill(&[3; 32], &[7; 512]).unwrap();
        s.spill_page(&[3; 32], &[8; 100]).unwrap();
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
        s.spill(&[3; 32], &[9; 256]).unwrap();
        s.spill(&[3; 32], &[9; 128]).unwrap();
        assert_eq!(s.held_bytes(), 228, "a file written over counts once");
        std::fs::remove_file(dir.join(format!("{}.snap", hex(&[3; 32])))).unwrap();
        let e = s.remove(Kind::Snapshot, &[3; 32]).unwrap_err().to_string();
        assert!(e.contains("cannot remove a restore point"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_folder_may_hold_half_of_what_it_and_the_free_space_make() {
        assert_eq!(half_of_the_room(0, 1000, 1), 500);
        assert_eq!(
            half_of_the_room(500, 500, 1),
            500,
            "at the balance it stays"
        );
        assert_eq!(
            half_of_the_room(500, 100, 1),
            300,
            "another program filled the disk"
        );
        assert_eq!(half_of_the_room(0, 1000, 64), 448);
        assert_eq!(half_of_the_room(0, 60, 64), 0);
        assert_eq!(half_of_the_room(u64::MAX, 9, 0), u64::MAX / 2);
        let e = free_bytes(Path::new("/no/such/folder"))
            .unwrap_err()
            .to_string();
        assert!(e.contains("cannot read how much room"), "{e}");
    }

    #[test]
    fn the_times_come_back_in_order() {
        let dir = tmp();
        let mut s = RestoreStore::open(&dir).unwrap();
        let t = [
            (Kind::Page, true, 5),
            (Kind::Snapshot, false, u64::MAX),
            (Kind::Page, false, 0),
        ]
        .map(|(kind, spill, nanos)| IoTime { kind, spill, nanos });
        for x in t {
            s.note_time(x).unwrap();
        }
        let back: Vec<_> = s
            .times()
            .unwrap()
            .iter()
            .map(|x| (x.kind, x.spill, x.nanos))
            .collect();
        assert_eq!(
            back,
            [
                (Kind::Page, true, 5),
                (Kind::Snapshot, false, i64::MAX as u64),
                (Kind::Page, false, 0)
            ]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_changed_short_or_unknown_restore_point_is_refused_by_name() {
        let dir = tmp();
        let mut s = RestoreStore::open(&dir).unwrap();
        let bytes = vec![9u8; 512];
        s.spill(&[1; 32], &bytes).unwrap();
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
            s.spill_page(&[4; 32], &page).unwrap();
            s.spill(&[4; 32], &snap).unwrap();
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
            s.spill(&[1; 32], &[1u8; 64]).unwrap();
            s.spill_page(&[2; 32], &[2u8; 100]).unwrap();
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

    #[test]
    fn a_folder_another_run_holds_is_refused_and_keeps_its_files() {
        let dir = tmp();
        let mut first = RestoreStore::open(&dir).unwrap();
        let before = now_ms();
        first.spill(&[1; 32], &[1u8; 64]).unwrap();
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
