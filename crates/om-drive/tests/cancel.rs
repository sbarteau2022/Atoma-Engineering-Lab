//! Cancel, deadline by tick, and backpressure, with the pool accounting
//! checked after every step and every cancel.
//!
//! Provenance: written in this repository (first added in commit b9b5552,
//! 2026-12-13, "om-drive: the scheduler driver, with the regulator in shadow
//! and one set of four logs").

mod common;
use common::*;
use om_core::ir::StopReason;
use om_drive::{DriveError, Driver, Outcome};
use om_regulator::ir::regulator::Mode;
use om_sched::types::FinishReason;
use om_sched::RefusalKind;
use std::collections::BTreeMap;

fn one_at_a_time() -> Shape {
    Shape {
        pages: 16,
        max_running: 1,
        max_seqs_per_step: 1,
        token_budget: 16,
        prefill_chunk: 8,
        max_waiting: 64,
        prefix_cache: true,
    }
}

fn outcome_map(d: &mut Driver) -> BTreeMap<u64, Outcome> {
    d.take_ended()
        .into_iter()
        .map(|e| (e.request, e.outcome))
        .collect()
}

fn completion(o: &Outcome) -> &om_sched::Completion {
    match o {
        Outcome::Completed(c) => c,
        other => panic!("{other:?}"),
    }
}

fn all_pages_back(d: &Driver) {
    d.check_conservation().unwrap();
    assert!(d.core().is_idle());
    assert_eq!(d.core().held_page_count(), 0, "no page is held");
    assert_eq!(
        d.core().reclaimable_pages(),
        d.core().pool_pages(),
        "every page is free or cached unreferenced"
    );
}

#[test]
fn a_queued_request_cancels_without_touching_the_pool() {
    let f = Fixture::new(false);
    let mut d = open(&f, one_at_a_time(), Mode::Shadow);
    for id in 1..=3u64 {
        d.submit(request(id, prompt(id as u32, 10), 4)).unwrap();
    }
    d.step().unwrap();
    d.check_conservation().unwrap();
    assert_eq!(d.core().running_ids(), vec![1]);
    assert_eq!(d.core().waiting_ids(), vec![2, 3]);
    let free = d.core().free_page_count();
    d.cancel(3).unwrap();
    d.check_conservation().unwrap();
    assert_eq!(
        d.core().free_page_count(),
        free,
        "a queued request held nothing"
    );
    assert_eq!(d.core().waiting_ids(), vec![2]);
    let ended = outcome_map(&mut d);
    let c = completion(&ended[&3]);
    assert_eq!(
        (c.reason, c.tokens.len(), c.steps),
        (FinishReason::Cancelled, 0, 0)
    );
    // The same request cannot be cancelled twice, and an unknown one not at all.
    for id in [3u64, 99] {
        match d.cancel(id) {
            Err(DriveError::Refused(r)) => assert_eq!(r.kind, RefusalKind::UnknownRequest),
            other => panic!("{other:?}"),
        }
    }
    run_checked(&mut d).unwrap();
    let rest = outcome_map(&mut d);
    assert_eq!(rest.keys().copied().collect::<Vec<_>>(), vec![1, 2]);
    assert!(rest
        .values()
        .all(|o| matches!(completion(o).reason, FinishReason::Length)));
    all_pages_back(&d);
    let dir = Dir::new("cancel-queued");
    let rec = d.finish(&dir.file("run")).unwrap();
    om_drive::verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
}

#[test]
fn a_running_request_cancels_and_its_pages_return_at_once() {
    let f = Fixture::new(false);
    let mut d = open(&f, one_at_a_time(), Mode::Shadow);
    d.submit(request(1, prompt(1, 20), 10)).unwrap();
    d.submit(request(2, prompt(2, 6), 3)).unwrap();
    for _ in 0..4 {
        d.step().unwrap();
        d.check_conservation().unwrap();
    }
    assert_eq!(d.core().running_ids(), vec![1]);
    assert!(d.core().held_page_count() > 0);
    d.cancel(1).unwrap();
    d.check_conservation().unwrap();
    assert_eq!(
        d.core().held_page_count(),
        0,
        "cancel gave the pages back before the next step"
    );
    let ended = outcome_map(&mut d);
    let c = completion(&ended[&1]);
    assert_eq!(c.reason, FinishReason::Cancelled);
    assert!(c.steps >= 3, "{c:?}");
    run_checked(&mut d).unwrap();
    let rest = outcome_map(&mut d);
    assert_eq!(completion(&rest[&2]).reason, FinishReason::Length);
    all_pages_back(&d);
    let dir = Dir::new("cancel-running");
    let rec = d.finish(&dir.file("run")).unwrap();
    om_drive::verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
    // The core log closed the cancelled attempt as cancelled.
    let l = read_logs(&rec);
    assert!(l.core.entries().iter().any(
        |e| matches!(e, om_core::Entry::Request(r) if r.body().request_id == 1 && r.body().stop == StopReason::Cancelled)
    ));
}

#[test]
fn cancels_scattered_through_a_workload_never_break_the_accounting() {
    let f = Fixture::new(false);
    let mut shape = Shape::small();
    shape.pages = 20;
    let mut d = open(&f, shape, Mode::Shadow);
    for r in workload() {
        d.submit(r).unwrap();
    }
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut cancelled = 0;
    while !d.core().is_idle() {
        d.step().unwrap();
        d.check_conservation().unwrap();
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        if (seed >> 33).is_multiple_of(3) {
            let live: Vec<u64> = d.live().iter().copied().collect();
            if let Some(&id) = live.get(((seed >> 40) as usize) % live.len().max(1)) {
                d.cancel(id).unwrap();
                d.check_conservation().unwrap();
                cancelled += 1;
            }
        }
    }
    assert!(cancelled >= 3, "cancelled {cancelled}");
    let ended = outcome_map(&mut d);
    assert_eq!(ended.len(), 14, "exactly one outcome per request");
    let n_cancelled = ended
        .values()
        .filter(|o| completion(o).reason == FinishReason::Cancelled)
        .count();
    assert_eq!(n_cancelled, cancelled);
    all_pages_back(&d);
    let dir = Dir::new("cancel-scatter");
    let rec = d.finish(&dir.file("run")).unwrap();
    om_drive::verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
}

#[test]
fn a_deadline_is_a_tick_and_ends_the_request_typed() {
    let f = Fixture::new(false);
    let mut d = open(&f, one_at_a_time(), Mode::Shadow);
    let mut a = request(1, prompt(1, 12), 20);
    a.deadline = Some(5);
    let mut b = request(2, prompt(2, 8), 4);
    b.deadline = Some(3);
    d.submit(a).unwrap();
    d.submit(b).unwrap();
    d.submit(request(3, prompt(3, 6), 3)).unwrap();
    // Not after the current tick: refused at submit, typed.
    d.tick(2).unwrap();
    let mut late = request(4, prompt(4, 4), 2);
    late.deadline = Some(2);
    match d.submit(late) {
        Err(DriveError::Refused(r)) => assert_eq!(r.kind, RefusalKind::DeadlinePassed),
        other => panic!("{other:?}"),
    }
    match d.tick(1) {
        Err(DriveError::Refused(r)) => assert_eq!(r.kind, RefusalKind::TickRegressed),
        other => panic!("{other:?}"),
    }
    d.step().unwrap();
    d.step().unwrap();
    d.check_conservation().unwrap();
    assert!(
        outcome_map(&mut d).is_empty(),
        "nothing has expired at tick 2"
    );
    // Tick 3: the queued request 2 expires without ever having run.
    d.tick(3).unwrap();
    let ended = outcome_map(&mut d);
    let c = completion(&ended[&2]);
    assert_eq!((c.reason, c.steps), (FinishReason::Deadline, 0));
    // Tick 5: the running request 1 expires with the tokens it had.
    d.step().unwrap();
    d.tick(5).unwrap();
    d.check_conservation().unwrap();
    let ended = outcome_map(&mut d);
    let c = completion(&ended[&1]);
    assert_eq!(c.reason, FinishReason::Deadline);
    assert!(c.steps >= 1);
    run_checked(&mut d).unwrap();
    let rest = outcome_map(&mut d);
    assert_eq!(completion(&rest[&3]).reason, FinishReason::Length);
    all_pages_back(&d);
    let dir = Dir::new("deadline");
    let rec = d.finish(&dir.file("run")).unwrap();
    om_drive::verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
    let l = read_logs(&rec);
    assert!(l.core.entries().iter().any(
        |e| matches!(e, om_core::Entry::Request(r) if r.body().request_id == 1 && r.body().stop == StopReason::Time)
    ));
}

#[test]
fn a_full_queue_is_a_typed_refusal_and_room_returns_when_work_moves() {
    let f = Fixture::new(false);
    let mut shape = one_at_a_time();
    shape.max_waiting = 2;
    let mut d = open(&f, shape, Mode::Shadow);
    d.submit(request(1, prompt(1, 8), 3)).unwrap();
    d.submit(request(2, prompt(2, 8), 3)).unwrap();
    match d.submit(request(3, prompt(3, 8), 3)) {
        Err(DriveError::Refused(r)) => {
            assert_eq!(r.kind, RefusalKind::QueueFull);
            assert_eq!(r.detail[..2], [2, 2], "waiting and max_waiting");
        }
        other => panic!("{other:?}"),
    }
    d.step().unwrap(); // request 1 is admitted: the queue has room again
    d.submit(request(3, prompt(3, 8), 3)).unwrap();
    run_checked(&mut d).unwrap();
    assert_eq!(outcome_map(&mut d).len(), 3);
    assert_eq!(d.stats().refused, 1);
    all_pages_back(&d);
}
