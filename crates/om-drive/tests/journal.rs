//! Packet WAL-1 (ONE_MIND.md §8.4.35): a run written as it goes. A journaled
//! run that closes verifies as any run does; one that faults, or stops with
//! no word, verifies up to its last whole checkpoint; every checkpoint of a
//! run is a point it can be cut at and still verify; torn writes past the
//! last checkpoint are dropped, and an edit before it is refused by name.
//!
//! The engine is the CPU reference executor: these tests prove the record,
//! not a model's numbers or the cost of the fsyncs.
//!
//! Provenance: written in this repository.

mod common;
use common::*;
use om_drive::journal::{
    read_checkpoints, read_journal, Checkpoint, CHECKPOINT_LEN, FILE_CHECKPOINTS, FILE_FAULT,
    RECORD_PREFIX_LEN,
};
use om_drive::run::{verify_unclosed, FILE_INPUTS, FILE_MANIFEST};
use om_drive::{verify_run, DriveError, Driver, ShutdownMode};
use om_regulator::ir::regulator::Mode;
use std::fs;
use std::io::Write;
use std::path::Path;

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for e in fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        fs::copy(e.path(), to.join(e.file_name())).unwrap();
    }
}

/// The files of a run hold prompt token ids: each is its owner's alone.
fn closed_to_others(run: &Path) -> usize {
    use std::os::unix::fs::PermissionsExt;
    let mut files = 0;
    for e in fs::read_dir(run).unwrap() {
        let e = e.unwrap();
        let mode = e.metadata().unwrap().permissions().mode() & 0o7777;
        assert_eq!(mode, 0o600, "{}", e.path().display());
        files += 1;
    }
    files
}

fn append(path: &Path, bytes: &[u8]) {
    fs::OpenOptions::new()
        .append(true)
        .open(path)
        .unwrap()
        .write_all(bytes)
        .unwrap();
}

/// Four running, pages to spare: once the prompts are in, most steps are
/// decodes the scheduler plans ahead at depth 2 (async_depth2.rs's shape), so
/// most checkpoints have a plan in flight.
fn ahead_shape() -> Shape {
    Shape {
        pages: 48,
        max_running: 4,
        max_seqs_per_step: 4,
        token_budget: 32,
        prefill_chunk: 16,
        max_waiting: 64,
        prefix_cache: true,
    }
}

/// Opens a journaled driver at `depth` and submits the first `n` requests of
/// the workload.
fn journaled(f: &Fixture, depth: u32, dir: &Path, n: usize) -> Driver {
    let mut cfg = drive_config(f, ahead_shape(), Mode::Shadow);
    cfg.pipeline_depth = depth;
    let mut d = Driver::open(cfg, &f.spec, f.identity.clone()).unwrap();
    d.attach_journal(dir, 1).unwrap();
    for r in workload().into_iter().take(n) {
        d.submit(r).unwrap();
    }
    d
}

/// Waits until the log writer has written every checkpoint queued so far: it
/// answers for its log in the order it was asked. The answer itself is a
/// refusal, since the checkpoints took the log's entries.
fn written(d: &Driver) {
    let e = d.core_log().map(|_| ()).unwrap_err();
    assert!(e.to_string().contains("is not whole"), "{e}");
}

#[test]
fn a_journaled_run_that_closes_verifies_and_its_last_checkpoint_is_its_manifest() {
    for (recurrent, depth) in [(false, 2), (false, 1), (true, 1)] {
        let f = Fixture::new(recurrent);
        let dir = Dir::new("wal-closed");
        let run = dir.file("run");
        let mut d = journaled(&f, depth, &run, 8);
        d.run_until_idle().unwrap();
        d.shutdown(ShutdownMode::Drain).unwrap();
        // The open run before it closes: only the journal and the files
        // fixed at open; no log file is written before the close.
        assert!(run.join(FILE_CHECKPOINTS).is_file());
        assert!(!run.join(FILE_INPUTS).exists());
        let open_copy = dir.file("open");
        written(&d);
        assert!(closed_to_others(&run) >= 2, "the journal and the times log");
        copy_dir(&run, &open_copy);
        let rec = d.finish(&run).unwrap();
        assert!(closed_to_others(&rec.dir) >= 6);
        let v = verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
        assert!(v.plans_rerun > 0);
        // Closed: the journal is gone and the files are the ones a run
        // without a journal writes.
        assert!(!run.join(FILE_CHECKPOINTS).exists());
        let plain = dir.file("plain");
        let mut p = Driver::open(
            {
                let mut c = drive_config(&f, ahead_shape(), Mode::Shadow);
                c.pipeline_depth = depth;
                c
            },
            &f.spec,
            f.identity.clone(),
        )
        .unwrap();
        for r in workload().into_iter().take(8) {
            p.submit(r).unwrap();
        }
        p.run_until_idle().unwrap();
        p.shutdown(ShutdownMode::Drain).unwrap();
        p.finish(&plain).unwrap();
        assert!(closed_to_others(&plain) >= 6);
        let names = |d: &Path| {
            let mut n: Vec<_> = fs::read_dir(d)
                .unwrap()
                .map(|e| e.unwrap().file_name())
                .collect();
            n.sort();
            n
        };
        let mut with_times = names(&plain);
        with_times.push(om_times::FILE_TIMES.into());
        with_times.sort();
        assert_eq!(names(&run), with_times);
        // A closed run is verified with its digest, not as unclosed.
        let e = verify_unclosed(&run, &f.spec, None).unwrap_err();
        assert!(e.to_string().contains("the run closed"), "{e}");
        // The journal as it stood before the close is an unclosed run whose
        // logs are a prefix of the closed run's.
        let cps = read_checkpoints(&open_copy).unwrap();
        assert_eq!(cps.torn_bytes, 0);
        let u = verify_unclosed(&open_copy, &f.spec, None).unwrap();
        assert_eq!(u.fault, None);
        let j = read_journal(&open_copy).unwrap();
        for (k, file) in om_drive::journal::LOG_FILES.iter().enumerate() {
            let closed = fs::read(run.join(file)).unwrap();
            assert!(closed.starts_with(&j.logs[k]), "{file}");
            assert!(u.checkpoint.lengths[k] <= rec.bytes[k]);
        }
    }
}

#[test]
fn a_run_cut_at_any_checkpoint_verifies_up_to_it() {
    // Depth 2: a checkpoint often has a plan in flight; recurrent: request
    // receipts come late and steps of open requests are in the core log.
    for (recurrent, depth) in [(false, 2), (true, 1)] {
        let f = Fixture::new(recurrent);
        let dir = Dir::new("wal-cut");
        let run = dir.file("run");
        let mut d = journaled(&f, depth, &run, 0);
        // Short prompts, long replies: decode steps (async_depth2.rs's set,
        // with one seeded request).
        for r in [
            request(1, prompt(1, 9), 14),
            seeded(2, prompt(2, 13), 11, 77),
            request(3, prompt(3, 6), 17),
            request(4, prompt(4, 11), 9),
        ] {
            d.submit(r).unwrap();
        }
        d.run_until_idle().unwrap();
        if depth == 2 {
            assert!(d.stats().ahead_planned > 10, "{:?}", d.stats());
        }
        d.shutdown(ShutdownMode::Drain).unwrap();
        // The journal before the close (the close removes it).
        let open_run = dir.file("open");
        copy_dir(&run, &open_run);
        let rec = d.finish(&run).unwrap();
        let cps = read_checkpoints(&open_run).unwrap();
        assert!(cps.all.len() > 10, "checkpoints={}", cps.all.len());
        let bytes = fs::read(open_run.join(FILE_CHECKPOINTS)).unwrap();
        for k in 0..cps.all.len() {
            let cut = dir.file(&format!("cut{k}"));
            copy_dir(&open_run, &cut);
            let end = cps.ends[k] as usize;
            fs::write(cut.join(FILE_CHECKPOINTS), &bytes[..end]).unwrap();
            let u = verify_unclosed(&cut, &f.spec, None)
                .unwrap_or_else(|e| panic!("checkpoint {k} of {}: {e}", cps.all.len()));
            assert_eq!(u.checkpoint, cps.all[k]);
            assert_eq!(u.verified.inputs as u64, cps.all[k].manifest.counts.inputs);
            assert_eq!(u.torn_checkpoint_bytes, 0);
            fs::remove_dir_all(&cut).unwrap();
        }
        // The last checkpoint before the close counts no more than the run.
        let last = cps.all.last().unwrap().manifest.counts;
        assert!(last.inputs <= rec.manifest.counts.inputs);
        assert!(last.core_entries <= rec.manifest.counts.core_entries);
    }
}

#[test]
fn a_fault_keeps_the_record_up_to_the_last_checkpoint_and_names_the_fault() {
    use om_ir::q32::Q32_31;
    use om_regulator::ir::regulator::Weights;
    let f = Fixture::new(false);
    let mut cfg = drive_config(&f, Shape::small(), Mode::Shadow);
    // As in isolation.rs: a weight no cost can be multiplied by makes the
    // regulator refuse its first decision with two options, which stops the
    // driver by design. Not a model of anything.
    cfg.regulator = om_drive::regulator_policy(
        Mode::Shadow,
        3,
        Weights::new(Q32_31::ZERO, Q32_31::ZERO, Q32_31::ZERO, Q32_31(i64::MAX)).unwrap(),
    )
    .unwrap();
    let dir = Dir::new("wal-fault");
    let run = dir.file("run");
    let mut d = Driver::open(cfg, &f.spec, f.identity.clone()).unwrap();
    d.attach_journal(&run, 1).unwrap();
    for r in workload().into_iter().take(8) {
        d.submit(r).unwrap();
    }
    let mut fault = None;
    let mut steps = 0;
    for _ in 0..200 {
        match d.step() {
            Ok(_) => steps += 1,
            Err(e) => {
                fault = Some(e);
                break;
            }
        }
    }
    let Some(DriveError::Fault { why }) = fault else {
        panic!("no fault: {fault:?}")
    };
    assert!(why.contains("overflows"), "{why}");
    assert!(
        !why.contains("the run record"),
        "the record was marked: {why}"
    );
    // The run cannot be closed, and nothing closed it.
    assert!(d.finish(&run).is_err());
    assert!(!run.join(FILE_MANIFEST).exists());
    let text = fs::read_to_string(run.join(FILE_FAULT)).unwrap();
    closed_to_others(&run);
    assert!(text.contains("overflows"), "{text}");
    let u = verify_unclosed(&run, &f.spec, None).unwrap();
    assert!(u.fault.as_deref().unwrap().contains("overflows"));
    assert!(
        text.contains(&u.checkpoint_digest.to_string()),
        "fault.txt names the checkpoint verified: {text}"
    );
    // One checkpoint at the Open and one per step that ran.
    assert_eq!(u.checkpoints, steps + 1);
    assert!(u.verified.inputs > 1);
}

#[test]
fn a_run_that_stops_with_no_word_verifies_and_torn_writes_past_the_checkpoint_are_dropped() {
    let f = Fixture::new(false);
    let dir = Dir::new("wal-kill");
    let run = dir.file("run");
    let mut d = journaled(&f, 2, &run, 8);
    for _ in 0..9 {
        d.step().unwrap();
    }
    // Ends with no shutdown and no finish, as a killed process would; the
    // writer's queue is drained by the drop, so the files are at a
    // checkpoint (the process-kill case is om-server's test).
    drop(d);
    let clean = verify_unclosed(&run, &f.spec, None).unwrap();
    assert_eq!(clean.fault, None);
    assert_eq!(clean.checkpoints, 10);
    // Half a record: its tail lengths and part of its frames.
    let mut half = Vec::new();
    for n in [5u64, 0, 40, 0, 0] {
        half.extend_from_slice(&n.to_le_bytes());
    }
    half.extend_from_slice(&[9u8; 30]);
    append(&run.join(FILE_CHECKPOINTS), &half);
    let torn = verify_unclosed(&run, &f.spec, None).unwrap();
    assert_eq!(torn.torn_checkpoint_bytes, half.len());
    assert_eq!(torn.checkpoint, clean.checkpoint);
    // A whole last record whose checkpoint is garbage: a block that reached
    // the disk in part. Dropped too.
    let cps = read_checkpoints(&run).unwrap();
    let mut bytes = fs::read(run.join(FILE_CHECKPOINTS)).unwrap();
    bytes.truncate(*cps.ends.last().unwrap() as usize);
    let mut garbage = vec![0u8; RECORD_PREFIX_LEN];
    garbage.extend(vec![3u8; CHECKPOINT_LEN]);
    bytes.extend_from_slice(&garbage);
    fs::write(run.join(FILE_CHECKPOINTS), &bytes).unwrap();
    let t2 = verify_unclosed(&run, &f.spec, None).unwrap();
    assert_eq!(t2.torn_checkpoint_bytes, garbage.len());
    assert_eq!(t2.checkpoint, clean.checkpoint);
}

#[test]
fn an_edit_before_the_last_checkpoint_is_refused_by_name() {
    let f = Fixture::new(false);
    let dir = Dir::new("wal-edit");
    let run = dir.file("run");
    let mut d = journaled(&f, 2, &run, 6);
    for _ in 0..8 {
        d.step().unwrap();
    }
    drop(d);
    verify_unclosed(&run, &f.spec, None).unwrap();

    let cps = read_checkpoints(&run).unwrap();
    let journal = fs::read(run.join(FILE_CHECKPOINTS)).unwrap();
    let u64_at = |at: usize| u64::from_le_bytes(journal[at..at + 8].try_into().unwrap());

    // A tail length that no longer adds up to its checkpoint's.
    let a = dir.file("short");
    copy_dir(&run, &a);
    let mut j = journal.clone();
    let start = cps.starts[1] as usize;
    let k = (0..5).find(|k| u64_at(start + 8 * k) > 0).unwrap();
    let n = u64_at(start + 8 * k) - 1;
    j[start + 8 * k..start + 8 * k + 8].copy_from_slice(&n.to_le_bytes());
    fs::write(a.join(FILE_CHECKPOINTS), &j).unwrap();
    let e = verify_unclosed(&a, &f.spec, None).unwrap_err().to_string();
    assert!(e.contains("drive.checkpoint"), "{e}");

    // A byte of an earlier checkpoint.
    let b = dir.file("cp");
    copy_dir(&run, &b);
    let mut j = journal.clone();
    j[cps.ends[1] as usize - CHECKPOINT_LEN + 40] ^= 1;
    fs::write(b.join(FILE_CHECKPOINTS), &j).unwrap();
    let e = verify_unclosed(&b, &f.spec, None).unwrap_err().to_string();
    assert!(e.contains("drive.checkpoint"), "{e}");

    // A byte inside a frame a checkpoint counts: the inputs log's first
    // frames, in the first record that has some.
    let c = dir.file("frame");
    copy_dir(&run, &c);
    let mut j = journal.clone();
    let start = (0..cps.starts.len())
        .map(|r| cps.starts[r] as usize)
        .find(|s| u64_at(*s) > 0)
        .unwrap();
    j[start + RECORD_PREFIX_LEN] ^= 1;
    fs::write(c.join(FILE_CHECKPOINTS), &j).unwrap();
    let e = verify_unclosed(&c, &f.spec, None).unwrap_err().to_string();
    assert!(e.contains(FILE_INPUTS), "{e}");

    // No checkpoint at all: the headers and nothing after.
    let g = dir.file("none");
    copy_dir(&run, &g);
    fs::write(g.join(FILE_CHECKPOINTS), &journal[..cps.starts[0] as usize]).unwrap();
    let e = verify_unclosed(&g, &f.spec, None).unwrap_err().to_string();
    assert!(e.contains("no whole checkpoint"), "{e}");

    // Not a journal, and a revision 1 file, are refused by name.
    let h = dir.file("v1");
    copy_dir(&run, &h);
    fs::write(h.join(FILE_CHECKPOINTS), [0u8; 10]).unwrap();
    let e = verify_unclosed(&h, &f.spec, None).unwrap_err().to_string();
    assert!(e.contains("not a journal"), "{e}");
    // Its magic and version alone are a journal, with its headers cut.
    fs::write(h.join(FILE_CHECKPOINTS), &journal[..18]).unwrap();
    let e = verify_unclosed(&h, &f.spec, None).unwrap_err().to_string();
    assert!(e.contains("log headers are cut short"), "{e}");
    fs::write(
        h.join(FILE_CHECKPOINTS),
        &journal[cps.ends[0] as usize - CHECKPOINT_LEN..cps.ends[0] as usize],
    )
    .unwrap();
    let e = verify_unclosed(&h, &f.spec, None).unwrap_err().to_string();
    assert!(e.contains("revision 1"), "{e}");
}

#[test]
fn a_journal_is_refused_late_twice_on_a_used_directory_or_at_zero() {
    let f = Fixture::new(false);
    let dir = Dir::new("wal-refuse");
    let mut d = open(&f, Shape::small(), Mode::Shadow);
    assert!(d.attach_journal(&dir.file("z"), 0).is_err());
    fs::create_dir_all(dir.file("used")).unwrap();
    fs::write(dir.file("used").join("x"), b"x").unwrap();
    let e = d
        .attach_journal(&dir.file("used"), 1)
        .unwrap_err()
        .to_string();
    assert!(e.contains("not empty"), "{e}");
    d.attach_journal(&dir.file("a"), 1).unwrap();
    assert!(d.attach_journal(&dir.file("b"), 1).is_err());
    let mut late = open(&f, Shape::small(), Mode::Shadow);
    late.submit(request(1, prompt(1, 5), 2)).unwrap();
    assert!(late.attach_journal(&dir.file("c"), 1).is_err());
    // A journaled run closes only in its own directory.
    d.run_until_idle().unwrap();
    d.shutdown(ShutdownMode::Drain).unwrap();
    let e = d.finish(&dir.file("elsewhere")).unwrap_err().to_string();
    assert!(e.contains("its own directory"), "{e}");
}

fn submit_spec(seed: u32, len: u32, max_new: u32) -> om_drive::SubmitSpec {
    om_drive::SubmitSpec {
        prompt: prompt(seed, len),
        max_new_tokens: max_new,
        sampling: om_sched::types::RequestSampling::Greedy,
        stop_tokens: Vec::new(),
        cache_salt: Vec::new(),
        deadline: None,
        spans: None,
        lane: om_sched::types::Lane::interactive(),
    }
}

/// Audit B1 items 2 and 5: the service thread keeps the error that stopped
/// the driver (it was dropped, and the shutdown then said only "could not
/// settle"), any handle can read it without a message (what the server's
/// health check answers from), and the record up to the fault verifies.
#[test]
fn a_service_that_faults_says_why_and_leaves_a_record_that_verifies() {
    use om_ir::q32::Q32_31;
    use om_regulator::ir::regulator::Weights;
    let f = Fixture::new(false);
    let mut cfg = drive_config(&f, Shape::small(), Mode::Shadow);
    cfg.regulator = om_drive::regulator_policy(
        Mode::Shadow,
        3,
        Weights::new(Q32_31::ZERO, Q32_31::ZERO, Q32_31::ZERO, Q32_31(i64::MAX)).unwrap(),
    )
    .unwrap();
    let dir = Dir::new("wal-service");
    let run = dir.file("run");
    let svc = om_drive::Service::spawn_with(
        cfg,
        f.spec.clone(),
        f.identity.clone(),
        16,
        om_drive::SpawnOptions {
            restore: None,
            journal: Some((run.clone(), 1)),
            memory: None,
        },
    )
    .unwrap();
    let h = svc.handle();
    assert_eq!(h.stopped_why(), None, "a fresh service runs");
    // The driver stops at the regulator's first decision with two options:
    // later submissions find it gone, by name.
    let mut streams = Vec::new();
    for i in 1..=6 {
        match h.submit(submit_spec(i, 5 + i, 40)) {
            Ok(s) => streams.push(s),
            Err(e) => assert_eq!(e, om_drive::SubmitError::Closed),
        }
    }
    // A request that ran alone before the next arrived may finish: the
    // fault needs two requests to choose between. Every other one ends with
    // the fault's text.
    let mut stopped = 0;
    for s in streams {
        match s.collect().1 {
            om_drive::Outcome::DriverStopped { why } => {
                assert!(why.contains("overflows"), "{why}");
                stopped += 1;
            }
            om_drive::Outcome::Completed(_) => {}
        }
    }
    assert!(stopped > 0, "no request met the fault");
    // The thread has ended, or is ending: the cause is set before it returns.
    let why = (0..2000)
        .find_map(|_| {
            let w = h.stopped_why();
            if w.is_none() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            w
        })
        .expect("the handle never saw the driver stop");
    assert!(why.contains("overflows"), "{why}");
    let e = svc
        .shutdown(ShutdownMode::Drain, Some(&run))
        .expect_err("a faulted run is not closed");
    let e = e.to_string();
    assert!(
        e.contains("the driver stopped on a fault")
            && e.contains("overflows")
            && e.contains(&format!("unclosed run record in {}", run.display())),
        "{e}"
    );
    assert!(!run.join(FILE_MANIFEST).exists());
    let u = verify_unclosed(&run, &f.spec, None).unwrap();
    assert!(u.fault.as_deref().unwrap().contains("overflows"));
    assert!(u.verified.inputs > 1);
}

/// The env variable that makes the test below its own child process.
const CHILD: &str = "OM_DRIVE_WAL_KILL_CHILD";

/// Packet WAL-1's acceptance: a process killed with SIGKILL mid-run (no
/// drop, no flush, no word) leaves a record on disk that verifies up to its
/// last whole checkpoint. The child is this test binary run again on this
/// one test; it serves requests forever through a journaled service.
#[test]
fn a_process_killed_mid_run_leaves_a_record_that_verifies_up_to_its_last_checkpoint() {
    if let Some(run) = std::env::var_os(CHILD) {
        // The child: serve until killed. The fixture is rebuilt from the
        // same bytes, so the parent's spec is this one's.
        let f = Fixture::new(false);
        let svc = om_drive::Service::spawn_with(
            drive_config(&f, ahead_shape(), Mode::Shadow),
            f.spec.clone(),
            f.identity.clone(),
            64,
            om_drive::SpawnOptions {
                restore: None,
                journal: Some((run.into(), 1)),
                memory: None,
            },
        )
        .unwrap();
        let h = svc.handle();
        let mut seed = 0u32;
        loop {
            seed = seed.wrapping_add(1);
            let s = h.submit(submit_spec(seed % 200, 4 + seed % 13, 3 + seed % 9));
            if let Ok(s) = s {
                if seed.is_multiple_of(4) {
                    s.collect();
                }
            }
        }
    }
    let f = Fixture::new(false);
    let dir = Dir::new("wal-sigkill");
    let run = dir.file("run");
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "a_process_killed_mid_run_leaves_a_record_that_verifies_up_to_its_last_checkpoint",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD, &run)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    // Kill it once it has written some checkpoints, mid-step as it falls.
    let start = std::time::Instant::now();
    loop {
        // Read while the child writes: a torn last record is dropped.
        let len = read_checkpoints(&run).map_or(0, |c| c.all.len());
        if len >= 40 {
            break;
        }
        if let Some(status) = child.try_wait().unwrap() {
            panic!("the child ended by itself: {status}");
        }
        assert!(
            start.elapsed() < std::time::Duration::from_secs(120),
            "the child wrote {len} checkpoints in 120 s"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    child.kill().unwrap(); // SIGKILL on Unix
    let status = child.wait().unwrap();
    assert!(!status.success(), "{status}");
    assert!(!run.join(FILE_MANIFEST).exists());
    assert!(!run.join(FILE_FAULT).exists(), "a kill leaves no word");
    let u = verify_unclosed(&run, &f.spec, None).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(u.fault, None);
    assert!(u.checkpoints >= 40, "checkpoints={}", u.checkpoints);
    assert!(u.verified.inputs > 10, "inputs={}", u.verified.inputs);
    eprintln!(
        "killed: checkpoints={} torn_checkpoint_bytes={} inputs={} plans_rerun={}",
        u.checkpoints, u.torn_checkpoint_bytes, u.verified.inputs, u.verified.plans_rerun
    );
}

/// Packet MEM-5, from its independent review: refused submits and cancels are
/// entries of the record too, and no step need follow them. They leave memory
/// for the journal by their size, and the run closes and verifies.
#[test]
fn refused_requests_leave_memory_though_no_step_runs() {
    let f = Fixture::new(false);
    let dir = Dir::new("wal-idle");
    let run = dir.file("run");
    let mut d = journaled(&f, 1, &run, 0);
    let file = run.join(FILE_CHECKPOINTS);
    let opened = fs::metadata(&file).unwrap().len();
    // Longer than the pool: 40,000 ids, 160 KB an entry.
    for id in 1..=7 {
        let e = d.submit(request(id, vec![1; 40_000], 4)).unwrap_err();
        assert!(matches!(e, om_drive::DriveError::Refused(_)), "{e}");
    }
    // No step ran, so the core log is whole; asking waits for the writer.
    let settle = |d: &Driver| assert!(d.core_log().is_ok());
    let read = || read_checkpoints(&run).unwrap().starts.len();
    settle(&d);
    assert_eq!(read(), 2, "one at the start, one for the first megabyte");
    assert!(fs::metadata(&file).unwrap().len() > opened + (1 << 20));
    assert!(d.input_log().is_err(), "the entries left");
    for _ in 0..2 * (1 << 20) / 512 {
        d.cancel(99).unwrap_err();
    }
    settle(&d);
    assert_eq!(read(), 4);
    d.submit(request(8, prompt(3, 9), 4)).unwrap();
    d.run_until_idle().unwrap();
    d.shutdown(ShutdownMode::Drain).unwrap();
    let rec = d.finish(&run).unwrap();
    verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
}

/// Packet MEM-5. After a checkpoint the logs hold nothing of what it took, so
/// asking the driver for one is refused by name, not answered with a part.
#[test]
fn a_log_whose_entries_left_for_the_journal_is_refused_not_given_in_part() {
    let f = Fixture::new(false);
    let dir = Dir::new("wal-left");
    let mut d = journaled(&f, 1, &dir.file("run"), 2);
    d.step().unwrap();
    for e in [
        d.input_log().map(|_| ()).unwrap_err(),
        d.decision_log().map(|_| ()).unwrap_err(),
        d.core_log().map(|_| ()).unwrap_err(),
        d.regulator_log().map(|_| ()).unwrap_err(),
    ] {
        assert!(e.to_string().contains("is not whole"), "{e}");
    }
}

/// Packet MEM-5. The close writes the logs from the journal, so what it reads
/// back must be what the journal wrote: a byte changed in the file under it,
/// in each log's frames, in a length and in a header, and a file cut short,
/// are refused by name and no manifest is written.
#[test]
fn a_journal_changed_before_the_close_is_refused_by_name() {
    let f = Fixture::new(false);
    let dir = Dir::new("wal-changed");
    let ready = |name: &str| {
        let run = dir.file(name);
        let mut d = journaled(&f, 1, &run, 3);
        d.run_until_idle().unwrap();
        d.shutdown(ShutdownMode::Drain).unwrap();
        written(&d);
        (d, run)
    };
    // Each place is one byte of the first record that has frames of that log.
    for (k, log) in om_drive::journal::LOG_FILES.iter().enumerate() {
        let (d, run) = ready(log);
        let path = run.join(FILE_CHECKPOINTS);
        let cps = read_checkpoints(&run).unwrap();
        let bytes = fs::read(&path).unwrap();
        let len = |s: usize, j: usize| {
            u64::from_le_bytes(bytes[s + 8 * j..s + 8 * j + 8].try_into().unwrap()) as usize
        };
        let start = cps
            .starts
            .iter()
            .map(|s| *s as usize)
            .find(|s| len(*s, k) > 0)
            .unwrap();
        let at = start + RECORD_PREFIX_LEN + (0..k).map(|j| len(start, j)).sum::<usize>();
        put(&path, at, bytes[at] ^ 1);
        let e = d.finish(&run).unwrap_err().to_string();
        assert!(e.contains("does not read back") && e.contains(log), "{e}");
        assert!(!run.join(FILE_MANIFEST).exists());
        assert!(path.exists(), "the journal stays for the reader");
    }
    let (d, run) = ready("header");
    put(&run.join(FILE_CHECKPOINTS), 24, 0xff);
    let e = d.finish(&run).unwrap_err().to_string();
    assert!(e.contains("drive.journal"), "{e}");
    assert!(!run.join(FILE_MANIFEST).exists());

    // The highest byte of a tail's length: the read ends at the file's end.
    let (d, run) = ready("length");
    let at = read_checkpoints(&run).unwrap().starts[1] as usize + 7;
    put(&run.join(FILE_CHECKPOINTS), at, 0x7f);
    let e = d.finish(&run).unwrap_err().to_string();
    assert!(e.contains("cannot read the log back"), "{e}");
    assert!(!run.join(FILE_MANIFEST).exists());

    let (d, run) = ready("cut");
    let file = fs::OpenOptions::new()
        .write(true)
        .open(run.join(FILE_CHECKPOINTS))
        .unwrap();
    file.set_len(file.metadata().unwrap().len() / 2).unwrap();
    let e = d.finish(&run).unwrap_err().to_string();
    assert!(e.contains("back"), "{e}");
    assert!(!run.join(FILE_MANIFEST).exists());

    // Another file under the journal's name is not the one the close reads.
    let (d, run) = ready("swapped");
    let path = run.join(FILE_CHECKPOINTS);
    fs::rename(&path, dir.file("moved")).unwrap();
    fs::write(&path, b"another file").unwrap();
    let rec = d.finish(&run).unwrap();
    verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
}

/// Writes one byte of `path` in place.
fn put(path: &Path, at: usize, byte: u8) {
    use std::io::{Seek, SeekFrom};
    let mut f = fs::OpenOptions::new().write(true).open(path).unwrap();
    f.seek(SeekFrom::Start(at as u64)).unwrap();
    f.write_all(&[byte]).unwrap();
}

/// Packet TAP. The times log has every admission, every step and every end of
/// the run it stands beside, once, and the run verifies without it.
#[test]
fn a_journaled_run_is_timed_beside_its_record() {
    use om_times::{Side, What};
    use std::collections::BTreeMap;
    for depth in [1, 2] {
        let f = Fixture::new(false);
        let dir = Dir::new("tap-run");
        let run = dir.file("run");
        let mut d = journaled(&f, depth, &run, 8);
        let pools = d.core().config().clone();
        let (mut staged, mut held, mut most_pages) = (Vec::new(), 0usize, 0u32);
        let mut plans = Vec::new();
        while !d.core().is_idle() {
            plans.extend(d.step().unwrap().plan_id);
        }
        d.shutdown(ShutdownMode::Drain).unwrap();
        let mut produced: BTreeMap<u64, u32> = BTreeMap::new();
        for (r, _) in d.take_produced() {
            *produced.entry(r).or_default() += 1;
        }
        let rec = d.finish(&run).unwrap();

        let t = om_times::read(&run).unwrap().unwrap();
        assert!(t.closed && t.torn == 0);
        assert_eq!((t.side, t.beside), (Side::Server, f.identity.digest()));
        let (mut admitted, mut ended, mut steps) = (Vec::new(), Vec::new(), Vec::new());
        let mut got: BTreeMap<u64, u32> = BTreeMap::new();
        let mut first: BTreeMap<u64, u64> = BTreeMap::new();
        for frame in &t.frames {
            match &frame.what {
                What::Admitted { ticket } => {
                    first.insert(*ticket, frame.at);
                    admitted.push(*ticket);
                }
                What::Step {
                    plan,
                    status,
                    engine,
                    tokens,
                } => {
                    steps.push(*plan);
                    let e = engine.unwrap();
                    assert_eq!(*status, 0);
                    assert!(e.submit <= e.start && e.start <= e.exec_end && e.exec_end <= e.done);
                    for (ticket, n) in tokens {
                        assert!(frame.at >= first[ticket] && !ended.contains(ticket));
                        *got.entry(*ticket).or_default() += n;
                    }
                }
                What::Ended { ticket } => ended.push(*ticket),
                // Packet STEP-LEDGER: a step's stages, then what is held.
                What::Stages { plan, stages } => {
                    assert_eq!(steps.len(), staged.len() + 1, "one stages frame a step");
                    assert_eq!(steps.last(), Some(plan));
                    assert!(stages.wait > 0 && stages.record > 0 && stages.apply > 0);
                    assert!(stages.each().iter().sum::<u64>() <= frame.at);
                    staged.push(*plan);
                }
                What::Memory(h) => {
                    held += 1;
                    assert_eq!(
                        held,
                        staged.len(),
                        "one memory frame after each stages frame"
                    );
                    assert_eq!(
                        (h.pages, h.states),
                        (pools.page_count, pools.snapshot_count)
                    );
                    assert!(h.pages_used <= h.pages && h.states_used <= h.states);
                    most_pages = most_pages.max(h.pages_used);
                }
                What::Closed => {}
                What::Call(_) => panic!("a server writes no call"),
            }
        }
        assert_eq!((staged.len(), held), (steps.len(), steps.len()));
        assert!(most_pages > 0, "a run that prefilled held a page");
        assert_eq!(staged, steps);
        assert!(steps.len() > 8);
        assert_eq!(steps, plans);
        assert_eq!(got, produced);
        assert_eq!(admitted.len(), 8);
        ended.sort_unstable();
        admitted.sort_unstable();
        assert_eq!(ended, admitted);

        fs::remove_file(run.join(om_times::FILE_TIMES)).unwrap();
        verify_run(&run, rec.digest, &f.spec, None).unwrap();

        // PR-STEP-LEDGER L3: a run that keeps no times log (no journal, so
        // no clock is read) decides the same and computes the same: its
        // decisions and its forward records are the same bytes. The three
        // other logs hold the engine's measured time of each step, so no
        // two runs write the same bytes of them; they are as long.
        let mut cfg = drive_config(&f, ahead_shape(), Mode::Shadow);
        cfg.pipeline_depth = depth;
        let mut bare = Driver::open(cfg, &f.spec, f.identity.clone()).unwrap();
        for r in workload().into_iter().take(8) {
            bare.submit(r).unwrap();
        }
        while !bare.core().is_idle() {
            bare.step().unwrap();
        }
        bare.shutdown(ShutdownMode::Drain).unwrap();
        bare.take_produced();
        let plain = dir.file(&format!("bare-{depth}"));
        bare.finish(&plain).unwrap();
        for file in om_drive::journal::LOG_FILES {
            let (x, y) = (
                fs::read(run.join(file)).unwrap(),
                fs::read(plain.join(file)).unwrap(),
            );
            assert_eq!(x.len(), y.len(), "{file}");
            if [om_drive::run::FILE_DECISIONS, om_drive::run::FILE_FORWARD].contains(&file) {
                assert!(x == y, "{file}");
            }
        }
    }
}

/// Packet TAP. A run that can no longer be timed stops at its next step and
/// says why; its record up to there still verifies.
#[test]
fn a_run_that_cannot_be_timed_stops_by_name() {
    let f = Fixture::new(false);
    let dir = Dir::new("tap-broken");
    let run = dir.file("run");
    let mut d = journaled(&f, 1, &run, 3);
    d.step().unwrap();
    d.break_times().unwrap();
    let e = d.step().unwrap_err().to_string();
    assert!(e.contains("times: the log is closed"), "{e}");
    assert_eq!(e.matches("times:").count(), 1, "{e}");
    assert!(d.step().is_err());
    assert_eq!(d.take_ended().len(), 3);
    let u = verify_unclosed(&run, &f.spec, None).unwrap();
    assert!(u.fault.unwrap().contains("times: the log is closed"));
}

/// Packet STEP-LEDGER (PR-STEP-LEDGER L1, L2). One, two and four requests
/// decode 220 tokens each at depth 1 with a journal, so the times log holds
/// over 200 decode steps at each width. With `OM_LEDGER_KEEP` set, each run's
/// folder is kept under it for `om-report times`. The test holds each step's
/// stages to the time the log itself gives the step.
#[test]
fn a_long_decode_leaves_a_ledger_of_every_step() {
    use om_times::What;
    for streams in [1u64, 2, 4] {
        let f = Fixture::new(false);
        let dir = Dir::new("ledger");
        let run = dir.file("run");
        let mut cfg = drive_config(
            &f,
            Shape {
                pages: 400,
                ..ahead_shape()
            },
            Mode::Shadow,
        );
        cfg.pipeline_depth = 1;
        let mut d = Driver::open(cfg, &f.spec, f.identity.clone()).unwrap();
        d.attach_journal(&run, 1).unwrap();
        for id in 1..=streams {
            d.submit(request(id, prompt(id as u32, 12), 220)).unwrap();
        }
        d.run_until_idle().unwrap();
        d.shutdown(ShutdownMode::Drain).unwrap();
        d.finish(&run).unwrap();
        let t = om_times::read(&run).unwrap().unwrap();
        let (mut before, mut step_at, mut full) = (None, None, 0u32);
        for frame in &t.frames {
            match &frame.what {
                What::Step { tokens, .. } => {
                    step_at = Some((frame.at, before.replace(frame.at), tokens.len()));
                }
                What::Stages { stages, .. } => {
                    let (at, last, rows) = step_at.take().unwrap();
                    // The stages are parts of the time from the step before
                    // to this frame: they cannot sum to more.
                    if let Some(last) = last {
                        assert!(stages.each().iter().sum::<u64>() <= frame.at - last);
                        assert!(frame.at >= at);
                        full += u32::from(rows as u64 == streams);
                    }
                }
                _ => {}
            }
        }
        assert!(full >= 200, "{streams} streams: {full} decode steps");
        if let Some(keep) = std::env::var_os("OM_LEDGER_KEEP") {
            let to = Path::new(&keep).join(format!("streams-{streams}"));
            let _ = fs::remove_dir_all(&to);
            copy_dir(&run, &to);
        }
    }
}

/// Writes a new file at `path`. Rewriting one in place makes some file
/// systems flush it each time.
fn replace(path: &Path, bytes: &[u8]) {
    fs::remove_file(path).unwrap();
    fs::write(path, bytes).unwrap();
}

/// A journal of a few checkpoints, killed, and small enough to damage at
/// every byte.
fn small_journal(f: &Fixture, dir: &Dir) -> std::path::PathBuf {
    let run = dir.file("run");
    let mut d = journaled(f, 1, &run, 0);
    d.submit(request(1, prompt(1, 5), 3)).unwrap();
    d.run_until_idle().unwrap();
    drop(d);
    run
}

/// Packet WAL-1. A file can grow before its bytes reach the disk, so what a
/// lost write leaves may be zeros of any length, after a whole record or
/// after any part of one.
#[test]
fn zeros_to_the_end_of_the_journal_are_a_write_that_did_not_finish() {
    let f = Fixture::new(false);
    let dir = Dir::new("wal-zeros");
    let run = small_journal(&f, &dir);
    let path = run.join(FILE_CHECKPOINTS);
    let whole = fs::read(&path).unwrap();
    let cps = read_checkpoints(&run).unwrap();
    assert!(cps.all.len() > 3, "checkpoints={}", cps.all.len());
    let first = cps.ends[0] as usize;
    for cut in first..=whole.len() {
        let kept = cps.ends.iter().filter(|e| **e as usize <= cut).count();
        for zeros in [1, CHECKPOINT_LEN, 2 * CHECKPOINT_LEN, 4096, 8192] {
            let mut bytes = whole[..cut].to_vec();
            bytes.resize(cut + zeros, 0);
            replace(&path, &bytes);
            let got =
                read_checkpoints(&run).unwrap_or_else(|e| panic!("cut={cut}, zeros={zeros}: {e}"));
            // The zeros can stand in for the bytes cut off a last digest
            // that ends in zeros.
            assert!(got.all.len() >= kept, "cut={cut}, zeros={zeros}");
            assert_eq!(got.all[..kept], cps.all[..kept]);
            let end = got.ends[got.all.len() - 1] as usize;
            assert_eq!(
                got.torn_bytes,
                bytes.len() - end,
                "cut={cut}, zeros={zeros}"
            );
        }
    }
    fs::write(&path, [&whole[..], &[0; 4096]].concat()).unwrap();
    let u = verify_unclosed(&run, &f.spec, None).unwrap();
    assert_eq!(u.checkpoints, cps.all.len());
    assert_eq!(u.torn_checkpoint_bytes, 4096);
}

/// A torn write can only be the last record. A journal cut anywhere reads as
/// the records before the cut; one with a byte changed before the last
/// record is never read as a shorter run.
#[test]
fn every_cut_and_flipped_byte_of_a_journal_is_never_read_as_a_shorter_run() {
    let f = Fixture::new(false);
    let dir = Dir::new("wal-damage");
    let run = small_journal(&f, &dir);
    let path = run.join(FILE_CHECKPOINTS);
    let whole = fs::read(&path).unwrap();
    let cps = read_checkpoints(&run).unwrap();
    let count = cps.all.len();
    for cut in cps.ends[0] as usize..=whole.len() {
        replace(&path, &whole[..cut]);
        let got = read_checkpoints(&run).unwrap_or_else(|e| panic!("cut={cut}: {e}"));
        let kept = cps.ends.iter().filter(|e| **e as usize <= cut).count();
        assert_eq!(got.all, cps.all[..kept], "cut={cut}");
        assert_eq!(got.torn_bytes, cut - cps.ends[kept - 1] as usize);
    }
    let last = cps.starts[count - 1] as usize;
    let mut wrong = Vec::new();
    for at in 0..whole.len() {
        for x in [0x01, 0x80, 0xff] {
            let mut bytes = whole.clone();
            bytes[at] ^= x;
            replace(&path, &bytes);
            let got = read_checkpoints(&run).map(|c| c.all.len());
            if at < last {
                // Refused, or nothing lost and then the run is refused.
                if got.is_ok_and(|n| {
                    n < count || (x == 0xff && verify_unclosed(&run, &f.spec, None).is_ok())
                }) {
                    wrong.push((at, x));
                }
            } else {
                // The last record, however damaged, is dropped and counted.
                // One mask is replayed: the replays are what take the time.
                let dropped = x != 0xff
                    || verify_unclosed(&run, &f.spec, None).is_ok_and(|u| {
                        u.checkpoints == count - 1 && u.torn_checkpoint_bytes == bytes.len() - last
                    });
                if got.ok() != Some(count - 1) || !dropped {
                    wrong.push((at, x));
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} damaged journals read as a torn write, the first (byte, mask, checkpoints of {count}): {:?}",
        wrong.len(),
        &wrong[..wrong.len().min(5)]
    );
}

/// A manifest a kill left in part (by the writer before it wrote under
/// another name) does not make the run a closed one.
#[test]
fn a_part_manifest_beside_the_journal_leaves_the_run_unclosed() {
    let f = Fixture::new(false);
    let dir = Dir::new("wal-part-manifest");
    let run = small_journal(&f, &dir);
    let want = verify_unclosed(&run, &f.spec, None).unwrap();
    for name in [FILE_MANIFEST, "manifest.bin.part"] {
        for bytes in [&b""[..], &b"om-drive-run-manifest"[..], &[0; 389][..]] {
            let _ = fs::remove_file(run.join(FILE_MANIFEST));
            fs::write(run.join(name), bytes).unwrap();
            let got = verify_unclosed(&run, &f.spec, None)
                .unwrap_or_else(|e| panic!("{name}, {} bytes: {e}", bytes.len()));
            assert_eq!(got, want);
        }
    }
}

/// The manifest takes its name only once it is whole: the directory sees it
/// renamed in, never created and then filled.
#[cfg(target_os = "linux")]
#[test]
fn the_manifest_is_renamed_to_its_name_and_never_written_under_it() {
    use rustix::fs::inotify::{self, CreateFlags, ReadFlags, WatchFlags};
    let f = Fixture::new(false);
    let dir = Dir::new("wal-rename");
    for journal in [true, false] {
        let run = dir.file(if journal { "journaled" } else { "plain" });
        fs::create_dir_all(&run).unwrap();
        let watch = inotify::init(CreateFlags::NONBLOCK).unwrap();
        inotify::add_watch(&watch, &run, WatchFlags::CREATE | WatchFlags::MOVED_TO).unwrap();
        let mut d = open(&f, Shape::small(), Mode::Shadow);
        if journal {
            d.attach_journal(&run, 1).unwrap();
        }
        d.submit(request(1, prompt(1, 5), 3)).unwrap();
        d.run_until_idle().unwrap();
        d.finish(&run).unwrap();
        let mut buf = [std::mem::MaybeUninit::uninit(); 4096];
        let mut events = inotify::Reader::new(&watch, &mut buf);
        let mut seen = Vec::new();
        while let Ok(e) = events.next() {
            if e.file_name()
                .is_some_and(|n| n.to_bytes() == FILE_MANIFEST.as_bytes())
            {
                seen.push(e.events());
            }
        }
        assert_eq!(seen, [ReadFlags::MOVED_TO], "journal={journal}");
        assert!(!run.join("manifest.bin.part").exists());
    }
}

/// A record whose checkpoint is whole but whose frames did not all reach the
/// disk is a write that did not finish.
#[test]
fn a_last_record_with_a_lost_block_of_frames_is_dropped() {
    let f = Fixture::new(false);
    let dir = Dir::new("wal-lost-block");
    let run = small_journal(&f, &dir);
    let path = run.join(FILE_CHECKPOINTS);
    let mut bytes = fs::read(&path).unwrap();
    let cps = read_checkpoints(&run).unwrap();
    let count = cps.all.len();
    let start = cps.starts[count - 1] as usize + RECORD_PREFIX_LEN;
    let end = cps.ends[count - 1] as usize - CHECKPOINT_LEN;
    assert!(end > start, "the last record holds frames");
    bytes[start..end].fill(0);
    replace(&path, &bytes);
    let got = verify_unclosed(&run, &f.spec, None).unwrap();
    assert_eq!(got.checkpoints, count - 1);
    assert_eq!(
        got.torn_checkpoint_bytes,
        bytes.len() - cps.starts[count - 1] as usize
    );
}

/// A record that was begun after a damaged one shows the damaged one was not
/// the last, though the later one was cut.
#[test]
fn a_damaged_record_with_a_cut_one_after_it_is_refused() {
    let f = Fixture::new(false);
    let dir = Dir::new("wal-damaged-then-cut");
    let run = small_journal(&f, &dir);
    let path = run.join(FILE_CHECKPOINTS);
    let whole = fs::read(&path).unwrap();
    let cps = read_checkpoints(&run).unwrap();
    let count = cps.all.len();
    // The checkpoint of the last record but one, and its first tail length.
    let cp = cps.ends[count - 2] as usize - 1;
    let tail = cps.starts[count - 2] as usize + 1;
    for at in [cp, tail] {
        for keep in [1, 45, CHECKPOINT_LEN] {
            let mut bytes = whole[..cps.starts[count - 1] as usize + keep].to_vec();
            bytes[at] ^= 0xff;
            replace(&path, &bytes);
            read_checkpoints(&run)
                .map(|c| c.all.len())
                .expect_err(&format!("at={at}, keep={keep}"));
        }
    }
}

/// A request's salt is any bytes its sender likes, a checkpoint of their own
/// making among them.
#[test]
fn a_checkpoint_inside_a_request_s_salt_does_not_make_a_cut_run_unreadable() {
    let f = Fixture::new(false);
    let dir = Dir::new("wal-salt");
    let run = dir.file("run");
    let mut d = journaled(&f, 1, &run, 0);
    d.submit(request(1, prompt(1, 5), 3)).unwrap();
    d.run_until_idle().unwrap();
    written(&d);
    let before = read_checkpoints(&run).unwrap();
    let mut made = before.all[0];
    made.seq = 1000;
    let salt = made.encode();
    let mut r = request(2, prompt(2, 5), 3);
    r.cache_salt = salt.clone();
    d.submit(r).unwrap();
    d.run_until_idle().unwrap();
    drop(d);
    let path = run.join(FILE_CHECKPOINTS);
    let whole = fs::read(&path).unwrap();
    let at = whole.windows(salt.len()).position(|w| w == salt).unwrap();
    for zeros in [0, 4096] {
        let mut bytes = whole[..at + salt.len()].to_vec();
        bytes.resize(bytes.len() + zeros, 0);
        replace(&path, &bytes);
        let got =
            verify_unclosed(&run, &f.spec, None).unwrap_or_else(|e| panic!("zeros={zeros}: {e}"));
        assert_eq!(got.checkpoints, before.all.len(), "zeros={zeros}");
    }
}

/// A pipe where a file of the run should be is refused, not waited on.
#[cfg(unix)]
#[test]
fn a_pipe_in_a_run_directory_is_refused_and_not_waited_on() {
    let f = Fixture::new(false);
    let dir = Dir::new("wal-pipe");
    for name in [FILE_CHECKPOINTS, FILE_FAULT] {
        let run = dir.file(name);
        let mut d = journaled(&f, 1, &run, 0);
        d.submit(request(1, prompt(1, 5), 3)).unwrap();
        d.run_until_idle().unwrap();
        drop(d);
        let _ = fs::remove_file(run.join(name));
        let made = std::process::Command::new("mkfifo")
            .arg(run.join(name))
            .status()
            .unwrap();
        assert!(made.success());
        let (tx, rx) = std::sync::mpsc::channel();
        let spec = f.spec.clone();
        let at = run.clone();
        std::thread::spawn(move || tx.send(verify_unclosed(&at, &spec, None).map(|_| ())));
        let got = rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .unwrap_or_else(|e| panic!("{name}: the read waits ({e})"));
        let e = got.unwrap_err().to_string();
        assert!(e.contains("not a regular file"), "{name}: {e}");
    }
}

/// A whole checkpoint that does not chain from the one before it, or that
/// counts less, is refused by name, each field on its own.
#[test]
fn a_whole_checkpoint_that_does_not_follow_the_one_before_is_refused() {
    let f = Fixture::new(false);
    let dir = Dir::new("wal-follows");
    let run = small_journal(&f, &dir);
    let path = run.join(FILE_CHECKPOINTS);
    let whole = fs::read(&path).unwrap();
    let cps = read_checkpoints(&run).unwrap();
    let (last, before) = (cps.all[cps.all.len() - 1], cps.all[cps.all.len() - 2]);
    type Edit = fn(&mut Checkpoint, &Checkpoint);
    let table: [(&str, Edit); 7] = [
        ("does not follow", |c, _| c.seq += 1),
        ("does not follow", |c, _| c.prev.0[0] ^= 1),
        ("counts less", |c, p| {
            c.manifest.counts.inputs = p.manifest.counts.inputs - 1
        }),
        ("counts less", |c, p| {
            c.manifest.counts.decisions = p.manifest.counts.decisions - 1
        }),
        ("counts less", |c, p| {
            c.manifest.counts.core_entries = p.manifest.counts.core_entries - 1
        }),
        ("counts less", |c, p| {
            c.manifest.counts.regulator_receipts = p.manifest.counts.regulator_receipts - 1
        }),
        ("counts less", |c, p| {
            c.manifest.counts.forward_records = p.manifest.counts.forward_records - 1
        }),
    ];
    let mut tried = 0;
    for (n, (want, edit)) in table.iter().enumerate() {
        // A count the record before has none of cannot be less.
        let c = before.manifest.counts;
        let held = [
            c.inputs,
            c.decisions,
            c.core_entries,
            c.regulator_receipts,
            c.forward_records,
        ];
        if n >= 2 && held[n - 2] == 0 {
            continue;
        }
        let mut cp = last;
        edit(&mut cp, &before);
        let mut bytes = whole[..whole.len() - CHECKPOINT_LEN].to_vec();
        bytes.extend_from_slice(&cp.encode());
        replace(&path, &bytes);
        let e = read_checkpoints(&run).unwrap_err().to_string();
        assert!(e.contains(want), "row {n}: {e}");
        tried += 1;
    }
    assert_eq!(tried, table.len(), "every count has something to lose");
}
