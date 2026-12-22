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
use om_ir::regulator::Mode;
use om_sched::types::Request;

/// Four slots: request 1 alone holds two and caches checkpoints in the other
/// two; requests 2 and 3 together need all four, so their admission evicts
/// every checkpoint request 1 left.
fn shape_cfg(f: &Fixture, depth: u32, spill: bool) -> om_drive::DriveConfig {
    let shape = Shape {
        max_running: 2,
        max_seqs_per_step: 2,
        ..Shape::small()
    };
    let mut cfg = drive_config(f, shape, Mode::Shadow);
    cfg.pipeline_depth = depth;
    cfg.sched.snapshot_count = 4;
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
    let mut d = Driver::open(shape_cfg(f, depth, spill), &f.spec, f.identity.clone()).unwrap();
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
        let v = verify_run(&on.record.dir, on.record.digest, &f.spec).unwrap();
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
    verify_run(&rec.dir, rec.digest, &f.spec).unwrap();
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
