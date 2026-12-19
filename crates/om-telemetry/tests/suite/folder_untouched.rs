//! H-OBS-3, the half this packet can prove: indexing and verifying change no
//! byte of a run folder, and add or remove no file in it. (The other half,
//! that a live run's head is equal with indexing on and off, needs the live
//! sink, which is not in this packet.)
//!
//! Provenance: written in this repository (packet OBS-1, 2026-12-18).

use super::kit::*;
use om_harness::sha256;
use om_ir::harness::Digest32;
use om_telemetry::{index, index_all, verify, Database};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Every file and directory under `root`: its path, its size, its
/// modification time, and the digest of its bytes.
fn snapshot(root: &Path) -> Vec<(PathBuf, u64, SystemTime, Option<Digest32>)> {
    fn walk(dir: &Path, out: &mut Vec<(PathBuf, u64, SystemTime, Option<Digest32>)>) {
        let mut entries: Vec<_> = fs::read_dir(dir).unwrap().map(|e| e.unwrap()).collect();
        entries.sort_by_key(|e| e.path());
        for e in entries {
            let meta = e.metadata().unwrap();
            if meta.is_dir() {
                out.push((e.path(), 0, meta.modified().unwrap(), None));
                walk(&e.path(), out);
            } else {
                let bytes = fs::read(e.path()).unwrap();
                out.push((
                    e.path(),
                    meta.len(),
                    meta.modified().unwrap(),
                    Some(sha256(&bytes)),
                ));
            }
        }
    }
    let mut out = Vec::new();
    walk(root, &mut out);
    out
}

#[test]
fn h_obs_3_indexing_and_verifying_leave_every_run_folder_as_it_was() {
    let root = TempDir::new("untouched");
    let folders = all_folders(root.path());
    let before: Vec<_> = folders.iter().map(|f| snapshot(f)).collect();
    assert!(before.iter().all(|s| s.len() > 4));

    // The database is outside every folder.
    let db_dir = TempDir::new("untouched-db");
    let db = db_dir.path().join("t.db");
    let refs: Vec<&Path> = folders.iter().map(PathBuf::as_path).collect();
    index_all(&refs, &db).unwrap();
    index_all(&refs, &db).unwrap();
    verify(&db, &refs).unwrap();
    Database::open(&db).unwrap().contents().unwrap();

    let after: Vec<_> = folders.iter().map(|f| snapshot(f)).collect();
    assert_eq!(
        before, after,
        "no file was added, removed, changed or touched"
    );
}

#[test]
fn h_obs_3_the_recorded_runs_in_the_repository_are_untouched_too() {
    let before: Vec<_> = recorded_runs().iter().map(|f| snapshot(f)).collect();
    let db_dir = TempDir::new("untouched-evidence");
    let db = db_dir.path().join("t.db");
    for f in recorded_runs() {
        index(&f, &db).unwrap();
    }
    let after: Vec<_> = recorded_runs().iter().map(|f| snapshot(f)).collect();
    assert_eq!(before, after);
}

#[test]
fn a_run_folder_that_cannot_be_written_to_indexes_all_the_same() {
    // Every file and directory read-only. (Running as root ignores the
    // permission bits, so the snapshot test above is the proof; this one
    // proves it where the bits are honoured.)
    let root = TempDir::new("readonly");
    let folder = echo_then_finish(root.path(), "ro");
    fn chmod(dir: &Path, file_mode: u32, dir_mode: u32) {
        for e in fs::read_dir(dir).unwrap() {
            let e = e.unwrap();
            if e.file_type().unwrap().is_dir() {
                chmod(&e.path(), file_mode, dir_mode);
            } else {
                fs::set_permissions(e.path(), fs::Permissions::from_mode(file_mode)).unwrap();
            }
        }
        fs::set_permissions(dir, fs::Permissions::from_mode(dir_mode)).unwrap();
    }
    chmod(&folder, 0o444, 0o555);
    let db_dir = TempDir::new("readonly-db");
    let db = db_dir.path().join("t.db");
    let result = index(&folder, &db).and_then(|_| verify(&db, &[folder.as_path()]));
    chmod(&folder, 0o644, 0o755);
    result.unwrap();
}

#[test]
fn a_chain_that_does_not_verify_creates_no_file() {
    let root = TempDir::new("no-file");
    let folder = echo_then_finish(root.path(), "bad");
    let log = folder.join("loop.log");
    let mut bytes = fs::read(&log).unwrap();
    let at = bytes.len() / 2;
    bytes[at] ^= 0x01;
    fs::write(&log, bytes).unwrap();
    let db_dir = TempDir::new("no-file-db");
    let db = db_dir.path().join("t.db");
    let err = index(&folder, &db).unwrap_err().to_string();
    assert!(
        err.starts_with("harness.loop.log:"),
        "the chain's own error, got {err}"
    );
    assert!(!db.exists(), "nothing was indexed, not even an empty file");
}
