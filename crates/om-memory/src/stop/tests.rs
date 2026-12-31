//! Provenance: written in this repository (2026-12-29, finding MEM-1). A stop
//! at any point of a write, of a migration or of the making of a directory,
//! by a real SIGKILL of a second process.
//!
//! The second process is this test binary running [`the_killed_process`] only.
//! Armed with a number, it waits for its end at that stop point, having left a
//! mark; the first process then kills it and opens what is left.

use crate::ledger::{Totals, LEDGER_FILE, NEXT_FILE};
use crate::{open, Entry, Identity, IDENTITY_FILE, SHARD_DIR};
use om_ir::digest::Digest32;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::{Duration, Instant};

/// Stop points still to pass; negative when the process is not armed.
static ARMED: AtomicI64 = AtomicI64::new(-1);

const DIR: &str = "OM_MEMORY_STOP_DIR";
const OP: &str = "OM_MEMORY_STOP_OP";
const AT: &str = "OM_MEMORY_STOP_AT";

pub(crate) fn point() {
    // Only the second process is ever armed, and it has one thread that writes.
    if ARMED.load(Ordering::SeqCst) < 0 || ARMED.fetch_sub(1, Ordering::SeqCst) != 0 {
        return;
    }
    let dir = PathBuf::from(std::env::var_os(DIR).expect("armed with a directory"));
    std::fs::write(mark(&dir), b"here").expect("the mark is written");
    // Until killed, or until a test takes the mark away to let it go on.
    while mark(&dir).exists() {
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// One test of this file at a time: a process started by one holds, between
/// its fork and its exec, a copy of every descriptor the others have open, and
/// with it the engine's lock on a directory they just closed.
fn alone() -> std::sync::MutexGuard<'static, ()> {
    static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ALONE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn mark(dir: &Path) -> PathBuf {
    dir.with_extension("mark")
}

fn done(dir: &Path) -> PathBuf {
    dir.with_extension("done")
}

fn digest(n: u64) -> Digest32 {
    let mut bytes = [0x5a; 32];
    bytes[..8].copy_from_slice(&n.to_be_bytes());
    Digest32(bytes)
}

/// Entry `i`, admitted by the receipt of its group of five.
fn entry(i: u64) -> Entry {
    Entry::new(
        format!("finding number{i} about kiln{} and glaze", i % 3),
        digest(1_000_000 + i / 5),
        vec![digest(i + 1)],
    )
    .unwrap()
}

/// The ledger of `ids`. No two words of these summaries share a token id, so
/// the terms made here are the stored ones.
fn totals(ids: impl IntoIterator<Item = u64>) -> Totals {
    let bm25 = crate::store::bm25_model().unwrap();
    ids.into_iter().fold(Totals::default(), |t, i| {
        let entry = entry(i);
        let terms = bm25.embed_document(entry.summary());
        t.with(crate::ledger::entry_digest(
            entry.content_digest(),
            &terms.indices,
            &terms.values,
        ))
    })
}

struct Temp(PathBuf);

impl Temp {
    fn new(label: &str) -> Temp {
        static NEXT: AtomicI64 = AtomicI64::new(0);
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        let path =
            std::env::temp_dir().join(format!("om-memory-stop-{}-{n}-{label}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Temp(path)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn filled(dir: &Path, ids: std::ops::Range<u64>) {
    let mut memory = open(dir).unwrap();
    for i in ids {
        memory.commit(&entry(i)).unwrap();
    }
}

/// A version 1 directory of `ids`: version 1 is version 2 without the ledger.
fn filled_v1(dir: &Path, ids: std::ops::Range<u64>) {
    filled(dir, ids);
    std::fs::remove_file(dir.join(LEDGER_FILE)).unwrap();
    std::fs::write(dir.join(IDENTITY_FILE), Identity::previous().encode()).unwrap();
}

/// The `k`-th write of the run that is killed at any moment, on a memory that
/// started with entries 0 to 9: two commits, then a withdrawal of the oldest
/// group. Returns what is held after it.
fn held_after(k: u64) -> Vec<u64> {
    let mut held: Vec<u64> = (0..10).collect();
    let mut next = 10;
    for step in 0..k {
        if step % 3 == 2 {
            let group = held[0] / 5;
            held.retain(|i| i / 5 != group);
        } else {
            held.push(next);
            next += 1;
        }
    }
    held
}

/// Not a test by itself: the process the tests of this file kill. Without the
/// variables it does nothing.
#[test]
fn the_killed_process() {
    let (Some(dir), Ok(op)) = (std::env::var_os(DIR), std::env::var(OP)) else {
        return;
    };
    let dir = PathBuf::from(dir);
    if op == "second" {
        let e = open(&dir).unwrap_err().to_string();
        assert!(e.contains("another process"), "{e}");
        return;
    }
    let at: i64 = std::env::var(AT).map_or(-1, |v| v.parse().unwrap());
    if op == "make" || op == "migrate" {
        ARMED.store(at, Ordering::SeqCst);
        drop(open(&dir).unwrap());
    } else {
        let mut memory = open(&dir).unwrap();
        ARMED.store(at, Ordering::SeqCst);
        match op.as_str() {
            "commit" => {
                memory.commit(&entry(100)).unwrap();
            }
            "withdraw" => {
                memory.withdraw(entry(5).receipt()).unwrap();
            }
            "run" => {
                let mut k = 0;
                loop {
                    let (before, after) = (held_after(k), held_after(k + 1));
                    if after.len() > before.len() {
                        memory.commit(&entry(after[after.len() - 1])).unwrap();
                    } else {
                        memory.withdraw(entry(before[0]).receipt()).unwrap();
                    }
                    // Renamed into place, so a kill never leaves half a number.
                    let part = dir.with_extension("part");
                    std::fs::write(&part, format!("{}", k + 1)).unwrap();
                    std::fs::rename(&part, done(&dir)).unwrap();
                    k += 1;
                }
            }
            other => panic!("no such operation: {other}"),
        }
    }
    ARMED.store(-1, Ordering::SeqCst);
}

fn start(dir: &Path, op: &str, at: Option<i64>) -> Child {
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args(["--exact", "stop::tests::the_killed_process"])
        .env(DIR, dir)
        .env(OP, op)
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Some(at) = at {
        command.env(AT, at.to_string());
    }
    command.spawn().unwrap()
}

/// Runs `op` on `dir` and kills it at stop point `at`; false when the
/// operation has fewer points and ended by itself.
fn killed_at(dir: &Path, op: &str, at: i64) -> bool {
    let _ = std::fs::remove_file(mark(dir));
    let mut child = start(dir, op, Some(at));
    let started = Instant::now();
    loop {
        if mark(dir).exists() {
            child.kill().unwrap();
            child.wait().unwrap();
            std::fs::remove_file(mark(dir)).unwrap();
            return true;
        }
        if let Some(status) = child.try_wait().unwrap() {
            assert!(status.success(), "{op} at {at}: {status}");
            return false;
        }
        assert!(started.elapsed() < Duration::from_secs(120), "{op} at {at}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Opens `dir` twice (the first open settles what the stop left) and says what
/// it holds, which must be `before` or `after`, whole.
fn holds(dir: &Path, before: &[u64], after: &[u64], what: &str) -> bool {
    let mut found = Vec::new();
    for _ in 0..2 {
        let memory = open(dir).unwrap_or_else(|e| panic!("{what}: {e:?}"));
        let count = memory.verify().unwrap_or_else(|e| panic!("{what}: {e:?}"));
        let recorded = crate::ledger::read(memory_dir(dir).as_path(), LEDGER_FILE, "t")
            .unwrap()
            .unwrap();
        let is_after = recorded == totals(after.iter().copied());
        assert!(
            is_after || recorded == totals(before.iter().copied()),
            "{what}: neither wholly in nor wholly out ({count} entries)"
        );
        assert_eq!(count as u64, recorded.count, "{what}");
        assert!(!dir.join(NEXT_FILE).exists(), "{what}");
        found.push(is_after);
    }
    assert_eq!(found[0], found[1], "{what}");
    found[0]
}

fn memory_dir(dir: &Path) -> PathBuf {
    dir.canonicalize().unwrap()
}

/// Kills `op` at every stop point in turn, each time on a fresh directory, and
/// returns for each whether the write was in.
fn at_every_point(op: &str, prepare: impl Fn(&Path), before: &[u64], after: &[u64]) -> Vec<bool> {
    let mut was_in = Vec::new();
    for at in 0.. {
        let temp = Temp::new(op);
        let dir = temp.0.join("memory");
        prepare(&dir);
        let killed = killed_at(&dir, op, at);
        let is_after = holds(&dir, before, after, &format!("{op} killed at point {at}"));
        // A write can be made again after any stop.
        let mut memory = open(&dir).unwrap();
        memory.commit(&entry(200)).unwrap();
        memory.verify().unwrap();
        if !killed {
            assert!(is_after, "{op}: it ran to its end");
            return was_in;
        }
        was_in.push(is_after);
    }
    unreachable!()
}

/// Out before the engine has the batch, in from then on, at every point.
fn out_then_in(was_in: &[bool], points: usize) {
    assert_eq!(was_in.len(), points, "{was_in:?}");
    let first_in = was_in.iter().position(|&x| x).unwrap();
    assert!(was_in[first_in..].iter().all(|&x| x), "{was_in:?}");
    // Before the write, the temporary file, the rename and the folder's sync.
    assert_eq!(first_in, 4, "{was_in:?}");
}

#[test]
fn a_commit_killed_at_any_point_is_wholly_in_or_wholly_out() {
    let _alone = alone();
    let before: Vec<u64> = (0..12).collect();
    let after: Vec<u64> = (0..12).chain([100]).collect();
    let was_in = at_every_point("commit", |d| filled(d, 0..12), &before, &after);
    out_then_in(&was_in, 8);
}

#[test]
fn a_withdrawal_killed_at_any_point_is_wholly_in_or_wholly_out() {
    let _alone = alone();
    let before: Vec<u64> = (0..12).collect();
    let after: Vec<u64> = (0..5).chain(10..12).collect();
    let was_in = at_every_point("withdraw", |d| filled(d, 0..12), &before, &after);
    out_then_in(&was_in, 8);
}

#[test]
fn a_migration_killed_at_any_point_is_done_again_and_loses_nothing() {
    let _alone = alone();
    let all: Vec<u64> = (0..12).collect();
    for at in 0.. {
        let temp = Temp::new("migrate");
        let dir = temp.0.join("memory");
        filled_v1(&dir, 0..12);
        if !killed_at(&dir, "migrate", at) {
            assert!(at >= 6, "only {at} points");
            break;
        }
        let memory = open(&dir).unwrap_or_else(|e| panic!("point {at}: {e:?}"));
        // Version 2 is said last, so only a stop after it leaves nothing to say.
        assert!(matches!(memory.migrated(), None | Some(12)), "point {at}");
        drop(memory);
        holds(&dir, &all, &all, &format!("migration killed at point {at}"));
    }
}

#[test]
fn a_directory_whose_making_was_killed_opens_empty() {
    let _alone = alone();
    for at in 0.. {
        let temp = Temp::new("make");
        let dir = temp.0.join("memory");
        if !killed_at(&dir, "make", at) {
            assert!(at >= 4, "only {at} points");
            assert!(dir.join(SHARD_DIR).is_dir());
            break;
        }
        holds(&dir, &[], &[], &format!("making killed at point {at}"));
    }
}

/// A directory has one owner: a second process is refused by name, and one
/// that arrives while the first is still making the directory cannot lead it
/// to write an empty ledger over entries.
#[test]
fn a_second_process_is_refused_while_the_first_holds_the_directory() {
    let _alone = alone();
    let temp = Temp::new("two");
    let dir = temp.0.join("memory");
    let mut first = start(&dir, "make", Some(0));
    let started = Instant::now();
    while !mark(&dir).exists() {
        assert!(started.elapsed() < Duration::from_secs(120));
        std::thread::sleep(Duration::from_millis(5));
    }
    // This process, while the other is paused inside its first open.
    let meanwhile = open(&dir).map(|mut m| m.commit(&entry(1)).map(drop));
    std::fs::remove_file(mark(&dir)).unwrap();
    let first = first.wait().unwrap();
    let memory = open(&dir).unwrap_or_else(|e| panic!("the directory is lost: {e:?}"));
    let e = meanwhile.expect_err("two processes opened it").to_string();
    assert!(e.contains("another process"), "{e}");
    assert!(first.success(), "{first}");
    // The other way round: this process holds it.
    assert!(start(&dir, "second", None).wait().unwrap().success());
    drop(memory);
}

/// Kills that fall anywhere, inside the engine's own writes too.
#[test]
fn a_run_killed_at_any_moment_leaves_whole_writes() {
    let _alone = alone();
    let temp = Temp::new("run");
    let template = temp.0.join("template");
    filled(&template, 0..10);
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    for round in 0..12 {
        let case = Temp::new("moment");
        let dir = case.0.join("memory");
        filled(&dir, 0..10);
        let mut child = start(&dir, "run", None);
        let started = Instant::now();
        while !done(&dir).exists() {
            assert!(started.elapsed() < Duration::from_secs(120));
            std::thread::sleep(Duration::from_millis(1));
        }
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        std::thread::sleep(Duration::from_micros(seed % 150_000));
        assert!(
            child.try_wait().unwrap().is_none(),
            "the run ended by itself"
        );
        child.kill().unwrap();
        child.wait().unwrap();
        // The count is written after a write returns.
        let said: u64 = std::fs::read_to_string(done(&dir))
            .unwrap()
            .parse()
            .unwrap();
        let memory = open(&dir).unwrap_or_else(|e| panic!("round {round}: {e:?}"));
        memory.verify().unwrap();
        drop(memory);
        let recorded = crate::ledger::read(&memory_dir(&dir), LEDGER_FILE, "t")
            .unwrap()
            .unwrap();
        // The write that had not said so yet is wholly in or wholly out.
        assert!(
            recorded == totals(held_after(said)) || recorded == totals(held_after(said + 1)),
            "round {round}: said {said}, found {recorded:?}"
        );
    }
}
