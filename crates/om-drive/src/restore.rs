//! Stage OFF (packet GDN-REPLAY, ONE_MIND.md §3.4.5.6): restore points off
//! the device.
//!
//! A recurrent checkpoint the scheduler evicts from the snapshot pool is
//! written here as a page file, `<dir>/<block hash hex>.snap`, holding the
//! pool's own bytes of the slot; a later prefix hit on that block reads it
//! back into a fresh slot instead of computing the prefix again. The files
//! are the authority. A SQLite file beside them, `<dir>/index.sqlite`, holds
//! only the index: the block hash, the SHA-256 of the bytes, the path, the
//! size, when the file was written and when it was last restored, and how
//! often. It is rebuilt from the files when it is opened, and a row whose
//! file is gone or whose bytes disagree with it is dropped there.
//!
//! Revision 3 (page runs, 2026-12-22): a restore point is the checkpoint at
//! a block's end AND the K/V pages of its chain. The M1 dry run at 6cd7de00
//! showed why: under the served sizing the scheduler runs short of pages
//! long before snapshot slots, and a page eviction threw the run and its
//! checkpoint away, so nothing was ever spilled. An evicted page worth
//! keeping is written here too, as `<dir>/<block hash hex>.page`, indexed
//! in its own table (`restore_pages`, same columns) so a block's page and
//! checkpoint never share a row.
//!
//! A restore checks the bytes against the digest this store took when it
//! wrote them. A file that no longer holds them is refused by name: the
//! scheduler has already planned on the restore, so the run stops rather
//! than resume a sequence from bytes nobody computed.
//!
//! Provenance: written in this repository for stage OFF, 2026-12-21. The
//! SQLite crate is the one `om-telemetry` pins (`rusqlite` =0.44.0,
//! bundled, packet OBS-1).

use crate::policy::refuse;
use om_ir::digest::{hex, unhex};
use om_ir::OmError;
use rusqlite::{params, Connection};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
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

    fn noun(self) -> &'static str {
        match self {
            Kind::Snapshot => "snapshot",
            Kind::Page => "page",
        }
    }
}

/// The page files of one run's spilled checkpoints and pages, and their
/// index.
pub struct RestoreStore {
    dir: PathBuf,
    db: Connection,
    /// Kind and block hash to the SHA-256 of the bytes written for it.
    digests: BTreeMap<(Kind, [u8; 32]), [u8; 32]>,
    /// Files written and read, and bytes moved, since open.
    pub stats: RestoreStats,
    /// The driver's wall time of each spill and restore, in order (PR-OFF-1's
    /// H-OFF-2 reads the spills). Measurement only: nothing here enters the
    /// run record, which stays deterministic.
    pub times: Vec<IoTime>,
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
    /// Index rows dropped at open because their file was gone or disagreed.
    pub dropped_rows: u64,
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64)
}

fn sql(e: rusqlite::Error, what: &str) -> OmError {
    refuse(SITE, what, e)
}

impl RestoreStore {
    /// Opens (creating it) the store in `dir`. Every `*.snap` file there is
    /// read and digested; the index keeps one row per file, and a row with
    /// no file, or whose digest the file's bytes do not have, is dropped.
    pub fn open(dir: &Path) -> Result<RestoreStore, OmError> {
        std::fs::create_dir_all(dir).map_err(|e| {
            refuse(
                SITE,
                "cannot create the restore directory",
                format!("{}: {e}", dir.display()),
            )
        })?;
        let db = Connection::open(dir.join("index.sqlite"))
            .map_err(|e| sql(e, "cannot open the restore index"))?;
        for kind in Kind::ALL {
            db.execute_batch(&format!(
                "CREATE TABLE IF NOT EXISTS {} (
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
        let mut store = RestoreStore {
            dir: dir.to_path_buf(),
            db,
            digests: BTreeMap::new(),
            stats: RestoreStats::default(),
            times: Vec::new(),
        };
        for kind in Kind::ALL {
            store.rebuild(kind)?;
        }
        Ok(store)
    }

    /// The directory the page files are in.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn path_of(&self, kind: Kind, hash: &[u8; 32]) -> PathBuf {
        self.dir.join(format!("{}.{}", hex(hash), kind.ext()))
    }

    /// The index of one kind from its files: the files decide, the rows
    /// follow.
    fn rebuild(&mut self, kind: Kind) -> Result<(), OmError> {
        let rows: Vec<(String, String)> = {
            let mut q = self
                .db
                .prepare(&format!("SELECT block_hash, sha256 FROM {}", kind.table()))
                .map_err(|e| sql(e, "cannot read the restore index"))?;
            let it = q
                .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
                .map_err(|e| sql(e, "cannot read the restore index"))?;
            it.collect::<Result<_, _>>()
                .map_err(|e| sql(e, "cannot read the restore index"))?
        };
        let mut indexed = BTreeMap::new();
        for (h, d) in rows {
            indexed.insert(h, d);
        }
        let entries = std::fs::read_dir(&self.dir).map_err(|e| {
            refuse(
                SITE,
                "cannot list the restore directory",
                format!("{}: {e}", self.dir.display()),
            )
        })?;
        for entry in entries {
            let path = entry
                .map_err(|e| refuse(SITE, "cannot list the restore directory", e))?
                .path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let Some(hash) = name
                .strip_suffix(kind.ext())
                .and_then(|n| n.strip_suffix('.'))
                .and_then(unhex)
            else {
                continue;
            };
            let bytes = std::fs::read(&path).map_err(|e| {
                refuse(
                    SITE,
                    "cannot read a restore point",
                    format!("{}: {e}", path.display()),
                )
            })?;
            let digest: [u8; 32] = Sha256::digest(&bytes).into();
            let key = hex(&hash);
            if indexed.remove(&key).is_some_and(|d| d != hex(&digest)) {
                // The file and its row disagree: the file decides.
                self.stats.dropped_rows += 1;
            }
            self.db
                .execute(
                    &format!(
                        "INSERT INTO {} (block_hash, sha256, path, bytes, written_ms)
                         VALUES (?1, ?2, ?3, ?4, ?5)
                         ON CONFLICT(block_hash) DO UPDATE SET sha256 = ?2, path = ?3, bytes = ?4",
                        kind.table()
                    ),
                    params![
                        key,
                        hex(&digest),
                        path.display().to_string(),
                        bytes.len() as i64,
                        now_ms()
                    ],
                )
                .map_err(|e| sql(e, "cannot write the restore index"))?;
            self.digests.insert((kind, hash), digest);
        }
        for gone in indexed.keys() {
            self.db
                .execute(
                    &format!("DELETE FROM {} WHERE block_hash = ?1", kind.table()),
                    params![gone],
                )
                .map_err(|e| sql(e, "cannot write the restore index"))?;
            self.stats.dropped_rows += 1;
        }
        Ok(())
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
        self.digests.insert((kind, *hash), digest);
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
        let want = *self.digests.get(&(kind, *hash)).ok_or_else(|| {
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
            assert_eq!(s.stats.spilled_page_bytes, 2048);
            let e = s
                .restore_page(&[5; 32], page.len())
                .unwrap_err()
                .to_string();
            assert!(e.contains("no restore point was written"), "{e}");
        }
        assert!(dir.join(format!("{}.page", hex(&[4; 32]))).exists());
        assert!(dir.join(format!("{}.snap", hex(&[4; 32]))).exists());
        // Reopened: both kinds are rebuilt from their own files.
        let mut s = RestoreStore::open(&dir).unwrap();
        assert_eq!(s.stats.dropped_rows, 0);
        assert_eq!(s.restore_page(&[4; 32], page.len()).unwrap(), page);
        assert_eq!(s.restore(&[4; 32], snap.len()).unwrap(), snap);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_file_named_in_upper_case_is_not_a_restore_point() {
        let dir = tmp();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(format!("{}.snap", "AB".repeat(32))), [1u8; 64]).unwrap();
        let s = RestoreStore::open(&dir).unwrap();
        assert_eq!(s.rows().unwrap().len(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_index_is_rebuilt_from_the_files() {
        let dir = tmp();
        {
            let mut s = RestoreStore::open(&dir).unwrap();
            s.spill(&[1; 32], &[1u8; 64]).unwrap();
            s.spill(&[2; 32], &[2u8; 64]).unwrap();
        }
        std::fs::remove_file(dir.join(format!("{}.snap", hex(&[2; 32])))).unwrap();
        std::fs::write(dir.join(format!("{}.snap", hex(&[1; 32]))), [5u8; 64]).unwrap();
        let mut s = RestoreStore::open(&dir).unwrap();
        assert_eq!(
            s.stats.dropped_rows, 2,
            "one row with no file, one that disagreed"
        );
        let rows = s.rows().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].1, hex(&Sha256::digest([5u8; 64])));
        // The file decides: its present bytes are what a restore gives.
        assert_eq!(s.restore(&[1; 32], 64).unwrap(), vec![5u8; 64]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
