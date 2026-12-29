//! Stage OFF (packet GDN-REPLAY, ONE_MIND.md §3.4.5.6) on the reference
//! engine: an evicted recurrent checkpoint is spilled to a page file, a
//! later prefix hit restores it, the run answers what the run without spill
//! answers, and its record replays.
//!
//! Provenance: written in this repository for stage OFF, 2026-12-21. The
//! engine is the reference executor of the test fixture (a small recurrent
//! model); nothing here is a measurement.

mod common;
use common::*;
use om_drive::{verify_run, Driver, StepKind};
use om_regulator::ir::regulator::Mode;
use om_sched::types::Request;

/// Four slots: request 1 alone holds two and caches checkpoints in the other
/// two; requests 2 and 3 together need all four, so their admission evicts
/// every checkpoint request 1 left.
fn shape_cfg(f: &Fixture, depth: u32, spill: bool) -> om_drive::DriveConfig {
    pressure_cfg(f, depth, spill, Pressure::Slots)
}

/// Which pool runs out first when requests 2 and 3 are admitted.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Pressure {
    /// Four snapshot slots, pages to spare: a checkpoint is evicted alone.
    Slots,
    /// Stage OFF revision 3: 14 pages and 16 slots, the M1's served order
    /// (40 pages, 44 slots at 6cd7de00): request 1's cached pages are
    /// evicted, and their checkpoints with them.
    Pages,
}

fn pressure_cfg(f: &Fixture, depth: u32, spill: bool, p: Pressure) -> om_drive::DriveConfig {
    let shape = Shape {
        max_running: 2,
        max_seqs_per_step: 2,
        pages: if p == Pressure::Pages {
            14
        } else {
            Shape::small().pages
        },
        ..Shape::small()
    };
    let mut cfg = drive_config(f, shape, Mode::Shadow);
    cfg.pipeline_depth = depth;
    cfg.sched.snapshot_count = if p == Pressure::Pages { 16 } else { 4 };
    cfg.sched.spill_snapshots = spill;
    cfg
}

fn to_idle(d: &mut Driver) {
    while !d.core().is_idle() {
        let r = d.step().unwrap();
        d.check_conservation().unwrap();
        assert!(d.failures().is_empty(), "{:?}", d.failures());
        if let StepKind::NoPlan(_) = r.kind {
            panic!("stalled: {r:?}");
        }
    }
}

struct Phases {
    tokens: std::collections::BTreeMap<u64, Vec<u32>>,
    hit_4: u32,
    stats: om_sched::types::SchedStats,
    store: Option<om_drive::restore::RestoreStats>,
    record: om_drive::RunRecord,
    _dirs: (Dir, Dir),
}

/// Request 1 alone, then 2 and 3 together (their admission evicts 1's
/// checkpoints), then 1's prompt again as request 4.
fn phases(f: &Fixture, depth: u32, spill: bool, name: &str) -> Phases {
    phases_under(f, depth, spill, name, Pressure::Slots)
}

fn phases_under(f: &Fixture, depth: u32, spill: bool, name: &str, p: Pressure) -> Phases {
    let mut d = Driver::open(
        pressure_cfg(f, depth, spill, p),
        &f.spec,
        f.identity.clone(),
    )
    .unwrap();
    let store = Dir::new(&format!("{name}-restore"));
    if spill {
        d.attach_restore_points(&store.file("points")).unwrap();
    }
    let p1 = prompt(3, 17);
    let batches: [Vec<Request>; 3] = [
        vec![request(1, p1.clone(), 6)],
        vec![request(2, prompt(5, 17), 6), request(3, prompt(7, 17), 6)],
        vec![request(4, p1, 6)],
    ];
    for b in batches {
        for r in b {
            d.submit(r).unwrap();
        }
        to_idle(&mut d);
    }
    let ended = d.take_ended();
    let hit_4 = ended
        .iter()
        .find_map(|e| match &e.outcome {
            om_drive::Outcome::Completed(c) if e.request == 4 => Some(c.prefix_hit_tokens),
            _ => None,
        })
        .unwrap();
    let tokens = tokens_of(&ended);
    let stats = d.core().stats();
    let store_stats = d.restore_stats();
    let run = Dir::new(name);
    let record = d.finish(&run.file("run")).unwrap();
    Phases {
        tokens,
        hit_4,
        stats,
        store: store_stats,
        record,
        _dirs: (store, run),
    }
}

/// Stage OFF revision 3, the cloud tier of PR-OFF-1b's H-OFF-0: with pages
/// running out before snapshot slots, request 1's cached pages are evicted
/// with their checkpoints; with spill on, both go to the store, request 4
/// restores the run (pages and checkpoint) for a prefix hit, its tokens are
/// the no-spill run's, and the record replays.
#[test]
fn under_page_pressure_a_spilled_run_and_its_checkpoint_come_back_for_a_hit() {
    let f = Fixture::new(true);
    for depth in [1, 2] {
        let off = phases_under(
            &f,
            depth,
            false,
            &format!("pages-off-{depth}"),
            Pressure::Pages,
        );
        let on = phases_under(
            &f,
            depth,
            true,
            &format!("pages-on-{depth}"),
            Pressure::Pages,
        );
        assert!(
            off.stats.evicted_pages > 0,
            "depth {depth}: no page evicted: {:?}",
            off.stats
        );
        assert!(on.stats.spilled_pages > 0, "depth {depth}: {:?}", on.stats);
        assert!(
            on.stats.spilled_snapshots > 0,
            "depth {depth}: {:?}",
            on.stats
        );
        assert!(on.stats.restored_pages > 0, "depth {depth}: {:?}", on.stats);
        assert_eq!(
            on.stats.restored_snapshots, 1,
            "depth {depth}: {:?}",
            on.stats
        );
        // Without spill request 4 resumes from whatever shallower start stayed
        // resident; with it, from the deeper restored run.
        assert!(
            on.hit_4 > off.hit_4,
            "depth {depth}: {} vs {}",
            on.hit_4,
            off.hit_4
        );
        let store = on.store.unwrap();
        assert_eq!(store.spilled_pages, on.stats.spilled_pages);
        assert_eq!(store.restored_pages, on.stats.restored_pages);
        assert_eq!(on.tokens, off.tokens, "depth {depth}");
        let v = verify_run(&on.record.dir, on.record.digest, &f.spec, None).unwrap();
        assert!(v.plans_rerun > 0);
    }
}

#[test]
fn a_spilled_checkpoint_is_restored_for_a_later_hit_and_the_run_replays() {
    let f = Fixture::new(true);
    for depth in [1, 2] {
        let off = phases(&f, depth, false, &format!("restore-off-{depth}"));
        let on = phases(&f, depth, true, &format!("restore-on-{depth}"));
        assert!(
            off.stats.evicted_snapshots > 0,
            "depth {depth}: the script evicts nothing"
        );
        assert_eq!(
            off.hit_4, 0,
            "depth {depth}: without spill request 4 has no checkpoint"
        );
        assert!(
            on.stats.spilled_snapshots > 0,
            "depth {depth}: {:?}",
            on.stats
        );
        assert_eq!(
            on.stats.restored_snapshots, 1,
            "depth {depth}: {:?}",
            on.stats
        );
        assert!(
            on.hit_4 > 0,
            "depth {depth}: request 4 recomputed its prefix"
        );
        let store = on.store.unwrap();
        assert_eq!(store.spilled, on.stats.spilled_snapshots);
        assert_eq!(store.restored, 1);
        // Resumed from restored bytes, the run answers what recomputing did.
        assert_eq!(on.tokens, off.tokens, "depth {depth}");
        // The record replays: the replay spills and restores into a store
        // of its own and every step's result reproduces.
        let v = verify_run(&on.record.dir, on.record.digest, &f.spec, None).unwrap();
        assert!(v.plans_rerun > 0);
    }
}

#[test]
fn a_spilling_run_without_a_store_stops_at_its_first_eviction_by_name() {
    let f = Fixture::new(true);
    let mut d = Driver::open(shape_cfg(&f, 1, true), &f.spec, f.identity.clone()).unwrap();
    d.submit(request(1, prompt(3, 17), 6)).unwrap();
    to_idle(&mut d);
    d.submit(request(2, prompt(5, 17), 6)).unwrap();
    d.submit(request(3, prompt(7, 17), 6)).unwrap();
    let mut err = None;
    for _ in 0..100 {
        match d.step() {
            Ok(_) => {}
            Err(e) => {
                err = Some(e.to_string());
                break;
            }
        }
    }
    let e = err.expect("no eviction stopped the driver");
    assert!(e.contains("no restore store is attached"), "{e}");
}

#[test]
fn restore_points_are_refused_on_a_run_that_does_not_spill() {
    let f = Fixture::new(true);
    let mut d = Driver::open(shape_cfg(&f, 1, false), &f.spec, f.identity.clone()).unwrap();
    let dir = Dir::new("restore-refused");
    let e = d
        .attach_restore_points(&dir.file("points"))
        .unwrap_err()
        .to_string();
    assert!(e.contains("does not spill"), "{e}");
}

fn submit_spec(p: Vec<u32>) -> om_drive::SubmitSpec {
    om_drive::SubmitSpec {
        prompt: p,
        max_new_tokens: 6,
        sampling: om_sched::types::RequestSampling::Greedy,
        stop_tokens: Vec::new(),
        cache_salt: Vec::new(),
        deadline: None,
        spans: None,
        lane: om_sched::types::Lane::interactive(),
    }
}

/// The served path: the service the server starts (`--restore-points`)
/// attaches the store on its own thread, the same three phases spill and
/// restore through it, the files land in the directory with their index, and
/// the record replays.
#[test]
fn the_service_attaches_restore_points_and_serves_the_same_tokens() {
    let f = Fixture::new(true);
    let off = phases(&f, 1, false, "restore-svc-off");
    let on = phases(&f, 1, true, "restore-svc-on");
    let store = Dir::new("restore-svc-points");
    let points = store.file("points");
    let svc = om_drive::Service::spawn_with_restore(
        shape_cfg(&f, 1, true),
        f.spec.clone(),
        f.identity.clone(),
        8,
        Some(points.clone()),
    )
    .unwrap();
    let h = svc.handle();
    let p1 = prompt(3, 17);
    let mut tokens = std::collections::BTreeMap::new();
    let mut hits = std::collections::BTreeMap::new();
    for batch in [
        vec![p1.clone()],
        vec![prompt(5, 17), prompt(7, 17)],
        vec![p1],
    ] {
        let streams: Vec<_> = batch
            .into_iter()
            .map(|p| h.submit(submit_spec(p)).unwrap())
            .collect();
        for s in streams {
            let ticket = s.ticket();
            let (t, outcome) = s.collect();
            let om_drive::Outcome::Completed(c) = &outcome else {
                panic!("{ticket}: {outcome:?}");
            };
            hits.insert(ticket, c.prefix_hit_tokens);
            tokens.insert(ticket, t);
        }
    }
    assert_eq!(tokens, off.tokens);
    let run = Dir::new("restore-svc-run");
    let end = svc
        .shutdown(om_drive::ShutdownMode::Drain, Some(&run.file("run")))
        .unwrap();
    // Request 4 resumed from the restored checkpoint, where without spill
    // it had none.
    assert_eq!(off.hit_4, 0);
    assert!(hits[&4] > 0, "{hits:?}");
    let files = std::fs::read_dir(&points)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "snap"))
        .count();
    // The service decides what the driver run decided: one file per spill.
    assert_eq!(files as u64, on.stats.spilled_snapshots);
    assert!(points.join("index.sqlite").exists());
    // The shutdown hands back what the store did and the wall time of each
    // spill and restore (PR-OFF-1's runner reads them from om-server's log).
    let (st, times) = end.restore.clone().expect("restore points were attached");
    assert_eq!(st.spilled, on.stats.spilled_snapshots);
    assert_eq!(st.restored, 1);
    assert_eq!(times.iter().filter(|t| t.spill).count() as u64, st.spilled);
    assert_eq!(times.iter().filter(|t| !t.spill).count(), 1);
    assert!(times.iter().all(|t| t.nanos > 0));
    let rec = end.record.expect("a run was written");
    verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
    // The decision log, verified against the manifest, names the same work:
    // the spills, the one restore (for request 4) and request 4's prefix hit.
    let (log, digest) = om_drive::ledger::read_decision_log(&rec.dir).unwrap();
    assert_eq!(digest, rec.digest);
    use om_sched::Decision;
    let ds: Vec<&Decision> = log.receipts().iter().map(|r| &r.body().decision).collect();
    let spilled = ds
        .iter()
        .filter(|d| matches!(d, Decision::SnapshotSpilled { .. }))
        .count();
    assert_eq!(spilled as u64, st.spilled);
    let restored: Vec<u64> = ds
        .iter()
        .filter_map(|d| match d {
            Decision::SnapshotRestored { request, .. } => Some(*request),
            _ => None,
        })
        .collect();
    assert_eq!(restored, vec![4]);
    let hit4 = ds.iter().find_map(|d| match d {
        Decision::Admitted {
            request: 4,
            hit_tokens,
            ..
        } => Some(*hit_tokens),
        _ => None,
    });
    assert_eq!(hit4, Some(hits[&4]));
}

#[test]
fn the_service_refuses_restore_points_on_a_run_that_does_not_spill() {
    let f = Fixture::new(true);
    let store = Dir::new("restore-svc-refused");
    let Err(e) = om_drive::Service::spawn_with_restore(
        shape_cfg(&f, 1, false),
        f.spec.clone(),
        f.identity.clone(),
        8,
        Some(store.file("points")),
    ) else {
        panic!("a run that does not spill took restore points");
    };
    assert!(e.to_string().contains("does not spill"), "{e}");
}

/// The last write of a run fails and no call to the store comes after it: the
/// end of the run says so. The record is written all the same, and replays.
#[test]
fn a_last_write_that_fails_is_returned_at_the_end_of_the_run() {
    let f = Fixture::new(true);
    // `finish`, of a run in which the file of `block` cannot be written.
    let run = |dir: &Dir, block: Option<String>| {
        let points = dir.file("points");
        let mut d = Driver::open(shape_cfg(&f, 1, true), &f.spec, f.identity.clone()).unwrap();
        d.attach_restore_points(&points).unwrap();
        if let Some(name) = block {
            std::fs::create_dir(points.join(name)).unwrap();
        }
        d.submit(request(1, prompt(3, 17), 6)).unwrap();
        to_idle(&mut d);
        d.submit(request(2, prompt(5, 17), 6)).unwrap();
        d.submit(request(3, prompt(7, 17), 6)).unwrap();
        to_idle(&mut d);
        d.finish(&dir.file("run"))
    };
    let last = |dir: &Dir| {
        let (log, digest) = om_drive::ledger::read_decision_log(&dir.file("run")).unwrap();
        let hash = log
            .receipts()
            .iter()
            .rev()
            .find_map(|r| match &r.body().decision {
                om_sched::Decision::SnapshotSpilled { hash, .. } => Some(om_ir::digest::hex(hash)),
                _ => None,
            });
        (hash.expect("nothing was spilled"), digest)
    };
    let sound = Dir::new("restore-late-sound");
    run(&sound, None).unwrap();
    let (hash, _) = last(&sound);

    let failed = Dir::new("restore-late-failed");
    let e = run(&failed, Some(format!("{hash}.snap"))).unwrap_err();
    let e = e.to_string();
    assert!(e.contains("cannot write a restore point"), "{e}");
    assert!(e.contains(&hash) && e.contains("run=\"written in"), "{e}");
    let (same, digest) = last(&failed);
    assert_eq!(same, hash);
    verify_run(&failed.file("run"), digest, &f.spec, None).unwrap();

    // A service that writes no record says so too.
    let dir = Dir::new("restore-late-service");
    let points = dir.file("points");
    let svc = om_drive::Service::spawn_with_restore(
        shape_cfg(&f, 1, true),
        f.spec.clone(),
        f.identity.clone(),
        8,
        Some(points.clone()),
    )
    .unwrap();
    std::fs::create_dir(points.join(format!("{hash}.snap"))).unwrap();
    let h = svc.handle();
    h.submit(submit_spec(prompt(3, 17))).unwrap().collect();
    let two = [5, 7].map(|i| h.submit(submit_spec(prompt(i, 17))).unwrap());
    for s in two {
        s.collect();
    }
    let e = svc.shutdown(om_drive::ShutdownMode::Drain, None);
    let e = e.unwrap_err().to_string();
    assert!(e.contains("cannot write a restore point"), "{e}");
}

/// Twelve prompts of 17 tokens, asked twice over, one at a time.
fn rounds(f: &Fixture, depth: u32, name: &str, room: Option<om_drive::restore::Room>) -> Rounds {
    let cfg = pressure_cfg(f, depth, room.is_some(), Pressure::Pages);
    let mut d = Driver::open(cfg, &f.spec, f.identity.clone()).unwrap();
    let dir = Dir::new(name);
    let points = dir.file("points");
    if let Some(room) = room {
        d.attach_restore_points(&points).unwrap();
        d.set_disk_room(room);
    }
    let mut folder = Vec::new();
    for id in 1..=24u64 {
        let p = prompt(3 + 2 * ((id as u32 - 1) % 12), 17);
        d.submit(request(id, p, 6)).unwrap();
        while !d.core().is_idle() {
            let r = d.step().unwrap();
            assert!(!matches!(r.kind, StepKind::NoPlan(_)), "stalled: {r:?}");
            if points.exists() {
                // The writer may be behind; the folder never holds more.
                assert!(bytes_in(&points) <= d.core().disk_bytes(), "request {id}");
                d.flush_restore_points().unwrap();
                let files = bytes_in(&points);
                assert_eq!(files, d.core().disk_bytes(), "request {id}");
                folder.push(files);
            }
        }
    }
    let tokens = tokens_of(&d.take_ended());
    let (stats, store) = (d.core().stats(), d.restore_stats());
    let record = d.finish(&dir.file("run")).unwrap();
    Rounds {
        tokens,
        stats,
        store,
        folder,
        record,
        _dir: dir,
    }
}

struct Rounds {
    tokens: std::collections::BTreeMap<u64, Vec<u32>>,
    stats: om_sched::types::SchedStats,
    store: Option<om_drive::restore::RestoreStats>,
    /// The bytes of the restore points in the folder after each step.
    folder: Vec<u64>,
    record: om_drive::RunRecord,
    _dir: Dir,
}

fn bytes_in(dir: &std::path::Path) -> u64 {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap())
        .filter(|e| {
            let n = e.file_name().into_string().unwrap();
            n.ends_with(".snap") || n.ends_with(".page")
        })
        .map(|e| e.metadata().unwrap().len())
        .sum()
}

/// Packet MEM-2, predictions B1 and B2: the disk loses nine tenths of its
/// room in the middle of a run. The folder is within the new budget at once,
/// no token changes, and the record replays, though the disk of the replay
/// has another size.
#[test]
fn a_disk_that_shrinks_to_a_tenth_in_mid_run_changes_no_token_and_replays() {
    let f = Fixture::new(true);
    for depth in [1, 2] {
        let name = |s: &str| format!("disk-{s}-{depth}");
        let off = rounds(&f, depth, &name("off"), None);
        let all = rounds(&f, depth, &name("all"), Some(Box::new(|_| Ok(1 << 40))));
        let store = all.store.unwrap();
        let whole = *all.folder.iter().max().unwrap();
        assert_eq!(store.peak_bytes, whole);
        assert!(all.stats.restored_snapshots > 0, "{:?}", all.stats);

        // The folder and the free bytes make up a disk that holds `size`.
        let calls = std::rc::Rc::new(std::cell::Cell::new(0u32));
        let seen = calls.clone();
        let half = all.stats.spilled_snapshots as u32 / 2;
        let cut = rounds(
            &f,
            depth,
            &name("cut"),
            Some(Box::new(move |dir| {
                seen.set(seen.get() + 1);
                let size = 2 * if seen.get() < half { whole } else { whole / 10 };
                Ok(size.saturating_sub(bytes_in(dir)))
            })),
        );
        assert!(calls.get() > half, "the disk never shrank");
        let store = cut.store.unwrap();
        assert!(cut.stats.dropped_snapshots > 0 && cut.stats.dropped_pages > 0);
        assert_eq!(
            store.dropped,
            cut.stats.dropped_snapshots + cut.stats.dropped_pages
        );
        assert!(store.peak_bytes > whole / 10, "{store:?}");
        let last = *cut.folder.last().unwrap();
        assert!(last <= whole / 10, "{last} of {whole}");
        assert_eq!(off.tokens, all.tokens, "depth {depth}");
        assert_eq!(off.tokens, cut.tokens, "depth {depth}");
        verify_run(&cut.record.dir, cut.record.digest, &f.spec, None).unwrap();
    }
}

/// Packet MEM-2, prediction B5, on a real small disk. Not part of the suite,
/// since it needs one: `mount -t tmpfs -o size=2m tmpfs DIR`, then
/// `OM_SMALL_DISK=DIR cargo test -p om-drive --test restore_points -- --ignored`.
/// Told that there is always room, which is what the store assumed before the
/// budget, the run stops on a full disk; measuring it, it goes on.
#[test]
#[ignore = "needs a small file system in OM_SMALL_DISK"]
fn a_full_disk_stops_a_run_without_a_budget_and_not_one_with() {
    let disk = std::path::PathBuf::from(std::env::var("OM_SMALL_DISK").unwrap());
    let f = Fixture::new(true);
    let run = |measured: bool| {
        let points = disk.join(if measured { "with" } else { "without" });
        let cfg = pressure_cfg(&f, 1, true, Pressure::Pages);
        let mut d = Driver::open(cfg, &f.spec, f.identity.clone()).unwrap();
        d.attach_restore_points(&points).unwrap();
        if !measured {
            d.set_disk_room(Box::new(|_| Ok(1 << 40)));
        }
        let (mut stopped, mut served) = (None, 0);
        'all: for id in 1..=6000u64 {
            let p: Vec<u32> = (0..17u64)
                .map(|i| 1 + ((id * 31 + i * i * (id % 13 + 1) + id / 7) % 200) as u32)
                .collect();
            d.submit(request(id, p, 6)).unwrap();
            while !d.core().is_idle() {
                if let Err(e) = d.step() {
                    stopped = Some(e.to_string());
                    break 'all;
                }
            }
            served = id;
        }
        let store = d.restore_stats().unwrap();
        println!(
            "MEM-2 B5 measured={measured}: served {served}, peak {} bytes, dropped {}, stopped: {stopped:?}",
            store.peak_bytes, store.dropped
        );
        drop(d);
        std::fs::remove_dir_all(&points).unwrap();
        (served, stopped)
    };
    let (served, stopped) = run(false);
    assert!(
        stopped.is_some() && served < 6000,
        "the disk was not small enough"
    );
    assert_eq!(run(true), (6000, None));
}

/// Packet MEM-2 with MEM-5: a journaled run that spills all the time holds no
/// more memory at its end than after a tenth of it, its folder being bounded.
/// `cargo test --release -p om-drive --test restore_points -- --ignored
/// --nocapture a_run_that_spills`.
#[test]
#[ignore = "a measurement, about a minute"]
fn a_run_that_spills_holds_its_memory() {
    let resident = || {
        let pages = std::fs::read_to_string("/proc/self/statm").unwrap();
        pages.split(' ').nth(1).unwrap().parse::<f64>().unwrap() * 4096.0 / 1e6
    };
    let f = Fixture::new(true);
    let dir = Dir::new("restore-memory");
    let cfg = pressure_cfg(&f, 1, true, Pressure::Pages);
    let mut d = Driver::open(cfg, &f.spec, f.identity.clone()).unwrap();
    d.attach_journal(&dir.file("run"), 1).unwrap();
    d.attach_restore_points(&dir.file("points")).unwrap();
    d.set_disk_room(Box::new(|_| Ok(1 << 20)));
    let (mut first, mut id) = (0.0, 0u64);
    for mark in [4_000, 10_000, 20_000, 40_000] {
        while d.stats().steps < mark {
            id += 1;
            let p: Vec<u32> = (0..17u64)
                .map(|i| 1 + ((id * 31 + i * i * (id % 13 + 1) + id / 7) % 200) as u32)
                .collect();
            d.submit(request(id, p, 6)).unwrap();
            d.run_until_idle().unwrap();
            d.take_ended();
            d.take_produced();
        }
        let now = resident();
        if first == 0.0 {
            first = now;
        }
        let store = d.restore_stats().unwrap();
        println!(
            "{mark} steps, {id} requests: resident {now:.2} MB, {:+.2}% on the first mark, folder at most {} bytes, {} files dropped",
            (now / first - 1.0) * 100.0,
            store.peak_bytes,
            store.dropped
        );
    }
}

/// The budgets a run was told, in order.
fn budgets(d: &Driver) -> Vec<u64> {
    let log = d.input_log().unwrap();
    log.receipts()
        .iter()
        .filter_map(|r| match r.body().event {
            om_sched::InputEvent::DiskBudget { bytes, .. } => Some(bytes),
            _ => None,
        })
        .collect()
}

/// Packet MEM-2, rule 4: the files and their index may take half of a disk
/// that holds nothing else, however many of them are there already. The
/// budget falls when the disk loses room and rises when it gets room again.
#[test]
fn the_budget_is_half_the_disk_and_moves_both_ways() {
    let f = Fixture::new(true);
    let dir = Dir::new("budget-moves");
    let points = dir.file("points");
    let cfg = pressure_cfg(&f, 1, true, Pressure::Pages);
    let mut d = Driver::open(cfg, &f.spec, f.identity.clone()).unwrap();
    d.attach_restore_points(&points).unwrap();
    let size = std::rc::Rc::new(std::cell::Cell::new(1u64 << 18));
    let now = size.clone();
    d.set_disk_room(Box::new(move |dir| {
        let index = std::fs::metadata(dir.join("index.sqlite")).unwrap().len();
        Ok(now.get().saturating_sub(bytes_in(dir) + index))
    }));
    let mut id = 0;
    let mut told = 0;
    for bytes in [1u64 << 18, 1 << 17, 1 << 18] {
        size.set(bytes);
        for _ in 0..60 {
            id += 1;
            let p = (0..17u64)
                .map(|i| 1 + ((id * 31 + i * i * (id % 13 + 1) + id / 7) % 200) as u32)
                .collect();
            d.submit(request(id, p, 6)).unwrap();
            d.run_until_idle().unwrap();
        }
        let all = budgets(&d);
        let last = *all.last().unwrap();
        let index = std::fs::metadata(points.join("index.sqlite"))
            .unwrap()
            .len();
        let caps = d.engine_mut().caps();
        let unit = caps.page_bytes + caps.snapshot_bytes;
        let half = bytes / 2 - index;
        // Told again on a rise only once a file was dropped for the last one.
        assert!(last <= half && last + 2 * unit > half, "{all:?} of {half}");
        assert!(all.len() > told, "{all:?}");
        // And on a fall, of which the growing index makes a few.
        assert!(all.len() < told + 16, "a new budget for nothing: {all:?}");
        told = all.len();
        assert!(d.restore_stats().unwrap().dropped > 0);
    }
}

/// With nothing said about the disk, the driver asks the file system.
#[test]
fn a_run_asks_the_file_system_how_much_room_there_is() {
    let f = Fixture::new(true);
    let dir = Dir::new("budget-asked");
    let points = dir.file("points");
    let cfg = pressure_cfg(&f, 1, true, Pressure::Pages);
    let mut d = Driver::open(cfg, &f.spec, f.identity.clone()).unwrap();
    d.attach_restore_points(&points).unwrap();
    d.submit(request(1, prompt(3, 17), 2)).unwrap();
    d.run_until_idle().unwrap();
    let free = om_drive::restore::free_bytes(&points).unwrap();
    let told = budgets(&d)[0];
    assert!(told.abs_diff(free / 2) < 256 << 20, "{told} of {free}");
}
