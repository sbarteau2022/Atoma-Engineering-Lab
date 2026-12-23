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
use om_drive::journal::{read_checkpoints, CHECKPOINT_LEN, FILE_CHECKPOINTS, FILE_FAULT};
use om_drive::run::{verify_unclosed, FILE_CORE, FILE_INPUTS, FILE_MANIFEST};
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

#[test]
fn a_journaled_run_that_closes_verifies_and_its_last_checkpoint_is_its_manifest() {
    for (recurrent, depth) in [(false, 2), (false, 1), (true, 1)] {
        let f = Fixture::new(recurrent);
        let dir = Dir::new("wal-closed");
        let run = dir.file("run");
        let mut d = journaled(&f, depth, &run, 8);
        d.run_until_idle().unwrap();
        d.shutdown(ShutdownMode::Drain).unwrap();
        let rec = d.finish(&run).unwrap();
        let v = verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
        assert!(v.plans_rerun > 0);
        let cps = read_checkpoints(&run).unwrap();
        assert_eq!(cps.torn_bytes, 0);
        let last = cps.all.last().unwrap();
        assert_eq!(
            last.manifest, rec.manifest,
            "the last checkpoint is the manifest"
        );
        // Each file is exactly what the manifest counts.
        for (k, n) in rec.bytes[..5].iter().enumerate() {
            assert_eq!(last.lengths[k], *n);
        }
        // A closed run is verified with its digest, not as unclosed.
        let e = verify_unclosed(&run, &f.spec, None).unwrap_err();
        assert!(e.to_string().contains("the run closed"), "{e}");
        // The same files without the manifest are an unclosed run whose last
        // checkpoint is the whole run.
        let cut = dir.file("cut");
        copy_dir(&run, &cut);
        fs::remove_file(cut.join(FILE_MANIFEST)).unwrap();
        let u = verify_unclosed(&cut, &f.spec, None).unwrap();
        assert_eq!(u.verified.manifest, rec.manifest);
        assert_eq!(u.bytes_past_checkpoint, [0; 5]);
        assert_eq!(u.fault, None);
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
        let rec = d.finish(&run).unwrap();
        let cps = read_checkpoints(&run).unwrap().all;
        assert!(cps.len() > 10, "checkpoints={}", cps.len());
        for k in 0..cps.len() {
            let cut = dir.file(&format!("cut{k}"));
            copy_dir(&run, &cut);
            fs::remove_file(cut.join(FILE_MANIFEST)).unwrap();
            let bytes = fs::read(cut.join(FILE_CHECKPOINTS)).unwrap();
            fs::write(
                cut.join(FILE_CHECKPOINTS),
                &bytes[..(k + 1) * CHECKPOINT_LEN],
            )
            .unwrap();
            let u = verify_unclosed(&cut, &f.spec, None)
                .unwrap_or_else(|e| panic!("checkpoint {k} of {}: {e}", cps.len()));
            assert_eq!(u.checkpoint, cps[k]);
            assert_eq!(u.verified.inputs as u64, cps[k].manifest.counts.inputs);
            // Frames past the cut are there and are not verified.
            if k + 1 < cps.len() && cps[k + 1].lengths != cps[k].lengths {
                assert!(u.bytes_past_checkpoint.iter().any(|n| *n > 0));
            }
            fs::remove_dir_all(&cut).unwrap();
        }
        assert_eq!(cps.last().unwrap().manifest, rec.manifest);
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
    // Half a checkpoint, and frames past it in two logs.
    append(&run.join(FILE_CHECKPOINTS), &vec![7u8; CHECKPOINT_LEN / 2]);
    append(&run.join(FILE_INPUTS), &[1, 2, 3, 4, 5]);
    append(&run.join(FILE_CORE), &[9u8; 40]);
    let torn = verify_unclosed(&run, &f.spec, None).unwrap();
    assert_eq!(torn.torn_checkpoint_bytes, CHECKPOINT_LEN / 2);
    assert_eq!(torn.checkpoint, clean.checkpoint);
    assert_eq!(torn.bytes_past_checkpoint[0], 5);
    assert_eq!(torn.bytes_past_checkpoint[2], 40);
    // A whole last checkpoint that is garbage: a block that reached the disk
    // in part. Dropped too.
    let cps = fs::read(run.join(FILE_CHECKPOINTS)).unwrap();
    let whole = cps.len() / CHECKPOINT_LEN * CHECKPOINT_LEN;
    let mut garbage = cps[..whole].to_vec();
    garbage.extend(vec![3u8; CHECKPOINT_LEN]);
    fs::write(run.join(FILE_CHECKPOINTS), &garbage).unwrap();
    let t2 = verify_unclosed(&run, &f.spec, None).unwrap();
    assert_eq!(t2.torn_checkpoint_bytes, CHECKPOINT_LEN);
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

    // A log cut below its checkpoint.
    let a = dir.file("short");
    copy_dir(&run, &a);
    let core = fs::read(a.join(FILE_CORE)).unwrap();
    fs::write(a.join(FILE_CORE), &core[..core.len() - 1]).unwrap();
    let e = verify_unclosed(&a, &f.spec, None).unwrap_err().to_string();
    assert!(e.contains("fewer bytes than its last checkpoint"), "{e}");

    // A byte of an earlier checkpoint.
    let b = dir.file("cp");
    copy_dir(&run, &b);
    let mut cps = fs::read(b.join(FILE_CHECKPOINTS)).unwrap();
    cps[CHECKPOINT_LEN + 40] ^= 1;
    fs::write(b.join(FILE_CHECKPOINTS), &cps).unwrap();
    let e = verify_unclosed(&b, &f.spec, None).unwrap_err().to_string();
    assert!(e.contains("drive.checkpoint"), "{e}");

    // A byte inside a log frame the checkpoint counts.
    let c = dir.file("frame");
    copy_dir(&run, &c);
    let mut inputs = fs::read(c.join(FILE_INPUTS)).unwrap();
    let at = inputs.len() / 2;
    inputs[at] ^= 1;
    fs::write(c.join(FILE_INPUTS), &inputs).unwrap();
    let e = verify_unclosed(&c, &f.spec, None).unwrap_err().to_string();
    assert!(e.contains(FILE_INPUTS), "{e}");

    // No checkpoint at all.
    let g = dir.file("none");
    copy_dir(&run, &g);
    fs::write(g.join(FILE_CHECKPOINTS), [0u8; 10]).unwrap();
    let e = verify_unclosed(&g, &f.spec, None).unwrap_err().to_string();
    assert!(e.contains("no whole checkpoint"), "{e}");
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
            other => panic!("neither finished nor stopped by the fault: {other:?}"),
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
    let want = 40 * CHECKPOINT_LEN as u64;
    let start = std::time::Instant::now();
    loop {
        let len = fs::metadata(run.join(FILE_CHECKPOINTS)).map_or(0, |m| m.len());
        if len >= want {
            break;
        }
        if let Some(status) = child.try_wait().unwrap() {
            panic!("the child ended by itself: {status}");
        }
        assert!(
            start.elapsed() < std::time::Duration::from_secs(120),
            "the child wrote {len} bytes of checkpoints in 120 s"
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
        "killed: checkpoints={} torn_checkpoint_bytes={} bytes_past={:?} inputs={} plans_rerun={}",
        u.checkpoints,
        u.torn_checkpoint_bytes,
        u.bytes_past_checkpoint,
        u.verified.inputs,
        u.verified.plans_rerun
    );
}
