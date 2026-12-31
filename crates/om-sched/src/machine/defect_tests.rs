//! Tests of the audited defects (`evidence/intake/scheduler/AUDIT.txt`,
//! findings F1..F24) that this crate fixes at the core level. Each test is
//! named for its finding and asserts the opposite of what the source did: the
//! source behaviour each one contradicts is stated in its comment, with the
//! source line the audit gives. The source is not run here; where the audit
//! reproduced a defect (its "run P1" and so on) the test is the same scenario
//! against this core.
//!
//! Provenance: written in this repository (2026-12-13, record IR-A-SCHED-01,
//! ONE_MIND.md §4.6), against `evidence/intake/scheduler/AUDIT.txt`. No test
//! is carried from the source; its ported tests are in `source_tests.rs`.
//!
//! The scripted engine is input data, not evidence about any engine.

use super::session::{unexpected, InputCode};
use super::support::*;
use super::*;
use crate::abi::{RT_INTERNAL, RT_OUT_OF_PAGES, RT_UNSUPPORTED};

fn two_requests(k: SchedulerConfig) -> Session {
    let mut c = session(k);
    c.submit(req(1, vec![1, 2, 3], 4)).unwrap();
    c.submit(req(2, vec![4, 5, 6], 4)).unwrap();
    c
}

fn last_refusal(c: &Session) -> Refusal {
    match decisions(c).last() {
        Some(Decision::Refused { refusal }) => *refusal,
        other => panic!("last decision is not a refusal: {other:?}"),
    }
}

// ------------------------------------------------------------------- F1, F3

// F1: the source ended the whole driver task on any error. In the core an
// ordinary refusal is a value, changes nothing, and never stops planning.
#[test]
fn f1_refusals_do_not_stop_the_core() {
    let mut c = session(cfg(false, false));
    c.submit(req(1, vec![1, 2, 3], 3)).unwrap();
    let p = c.next_step().unwrap().unwrap();
    c.tick(5).unwrap();
    let before = fingerprint(&c.core);
    for i in 0..40u64 {
        let junk = match i % 7 {
            0 => c.submit(req(1, vec![1], 1)).unwrap_err(),
            1 => c.submit(req(i + 10, vec![], 1)).unwrap_err(),
            2 => c.cancel(999).unwrap_err(),
            3 => c.tick(4).unwrap_err(),
            4 => c
                .complete_step(StepResult::from_answers(77, &scripted_answers(&p)))
                .unwrap_err(),
            5 => c.fail_step(77, RT_INTERNAL).unwrap_err(),
            _ => c.fail_step(p.plan_id(), RT_OK).unwrap_err(),
        };
        assert!(!junk.is_fault(), "{junk}");
        assert_eq!(
            fingerprint(&c.core),
            before,
            "refusal {i} changed state: {junk}"
        );
        assert_eq!(last_refusal(&c).kind, junk.kind);
    }
    assert!(c.fault().is_none());
    c.complete_step(result_of(&p, &scripted_answers(&p)))
        .unwrap();
    let (done, _) = run(&mut c, scripted_answers);
    assert_eq!(done[0].reason, FinishReason::Length);
}

// F3 (core part): a per-sequence engine status finishes only that sequence,
// through the real result path, and the next plan is made.
#[test]
fn f3_engine_status_finishes_only_that_sequence_and_planning_continues() {
    let mut c = two_requests(cfg(false, false));
    let p = c.next_step().unwrap().unwrap();
    let mut a = scripted_answers(&p);
    a[1].1 = RT_OUT_OF_PAGES; // the engine refuses sequence 2 only
    let done = c.complete_step(result_of(&p, &a)).unwrap();
    assert_eq!(done.len(), 1);
    assert_eq!(done[0].id, 2);
    assert_eq!(done[0].reason, FinishReason::Engine(RT_OUT_OF_PAGES));
    assert_eq!(c.running_ids(), vec![1]);
    c.check_conservation().unwrap();
    let p2 = c.next_step().unwrap().expect("the core can still plan");
    assert_eq!(p2.seq_ids(), vec![1]);
    c.complete_step(result_of(&p2, &scripted_answers(&p2)))
        .unwrap();
    let (rest, _) = run(&mut c, scripted_answers);
    assert_eq!(rest[0].id, 1);
    assert_eq!(rest[0].reason, FinishReason::Length);
    assert_eq!(c.free_page_count(), 32);
}

// F3 (core part): a failure of the whole step finishes the sequences of that
// plan with a typed reason, and the core goes on with the requests that were
// not in it.
#[test]
fn f3_failed_step_finishes_only_its_sequences_and_the_core_goes_on() {
    let mut k = cfg(false, false);
    k.max_running = 2;
    let mut c = two_requests(k);
    c.submit(req(3, vec![7, 8, 9], 2)).unwrap();
    let p = c.next_step().unwrap().unwrap();
    assert_eq!(p.seq_ids(), vec![1, 2], "request 3 waits for a slot");
    assert_eq!(
        c.fail_step(p.plan_id() + 5, RT_INTERNAL).unwrap_err().kind,
        RefusalKind::PlanIdMismatch
    );
    assert_eq!(
        c.fail_step(p.plan_id(), RT_OK).unwrap_err().kind,
        RefusalKind::StepStatusOk
    );
    let done = c.fail_step(p.plan_id(), RT_INTERNAL).unwrap();
    let reasons: Vec<_> = done.iter().map(|d| (d.id, d.reason)).collect();
    assert_eq!(
        reasons,
        vec![
            (1, FinishReason::StepFailed(RT_INTERNAL)),
            (2, FinishReason::StepFailed(RT_INTERNAL))
        ]
    );
    assert_eq!(c.free_page_count(), 32);
    assert_eq!(c.last_completed, Some(p.plan_id()));
    // The step is over: failing it again is refused by name.
    assert_eq!(
        c.fail_step(p.plan_id(), RT_INTERNAL).unwrap_err().kind,
        RefusalKind::PlanAlreadyCompleted
    );
    let (rest, _) = run(&mut c, scripted_answers);
    assert_eq!(rest.len(), 1);
    assert_eq!((rest[0].id, rest[0].reason), (3, FinishReason::Length));
}

// ----------------------------------------------------------------------- F2

// F2: the source accepted `prompt 8, max_new 100` on a 16-position pool and
// failed the whole core after ten steps (audit run P1). Here it is refused at
// submit, by name, and changes nothing.
#[test]
fn f2_request_that_cannot_fit_the_pool_is_refused_at_submit() {
    let mut k = cfg(false, false);
    k.page_count = 4; // 16 positions
    let mut c = session(k);
    let before = fingerprint(&c.core);
    let e = c.submit(req(1, (1..=8).collect(), 100)).unwrap_err();
    // 8 + 100 - 1 = 107 positions = 27 pages of 4, pool 4.
    assert_eq!(e, Refusal::new(RefusalKind::ExceedsPool, 1, [27, 4, 4]));
    assert_eq!(fingerprint(&c.core), before);
    assert_eq!(c.stats().rejected, 1);
    assert!(c.is_idle());
    assert_eq!(last_refusal(&c), e);
}

// The bound is exact: the last token is never fed back, so prompt 8 and
// max_new 9 hold 16 positions and fit 4 pages of 4; one more token does not.
// The request that fits runs to its length on that pool.
#[test]
fn f2_the_bound_is_exact_and_a_request_at_the_bound_completes() {
    let mut k = cfg(false, false);
    k.page_count = 4;
    let mut c = session(k);
    let e = c.submit(req(1, (1..=8).collect(), 10)).unwrap_err();
    assert_eq!(e, Refusal::new(RefusalKind::ExceedsPool, 1, [5, 4, 4]));
    c.submit(req(1, (1..=8).collect(), 9)).unwrap();
    let (done, _) = run(&mut c, scripted_answers);
    assert_eq!(done.len(), 1);
    assert_eq!(
        (done[0].reason, done[0].tokens.len()),
        (FinishReason::Length, 9)
    );
    assert_eq!(c.free_page_count(), 4);
    assert!(c.fault().is_none());
}

// F2, the defensive path: if the pool does shrink under a request (here the
// test removes pages from the core's pool, keeping the accounting
// consistent, which no input can do), the request ends with its own typed
// reason and no other request, and not the core, is affected.
#[test]
fn f2_pool_exhausted_ends_only_that_request_and_the_core_keeps_planning() {
    let mut k = cfg(false, false);
    k.page_count = 4;
    let mut c = session(k);
    c.submit(req(1, (1..=8).collect(), 9)).unwrap();
    step(&mut c); // 6 prompt tokens, 2 pages
                  // The pool loses its two free pages.
    c.core.free_pages.clear();
    c.core.all_pages = 2;
    c.core.check_conservation().unwrap();
    step(&mut c); // the last 2 prompt tokens fit the 2 pages held
    let before_planning = c.stats().steps;
    assert!(
        c.next_step().unwrap().is_none(),
        "a decode token needs a third page: the request ends, nothing is planned"
    );
    let stray = c.take_stray_completions();
    assert_eq!(stray.len(), 1);
    assert_eq!(
        (stray[0].id, stray[0].reason),
        (1, FinishReason::PoolExhausted)
    );
    assert_eq!(stray[0].tokens.len(), 1, "the token it had generated");
    assert_eq!(c.stats().steps, before_planning);
    assert!(c.fault().is_none(), "the core is not faulted");
    c.check_conservation().unwrap();
    assert_eq!(c.free_page_count(), 2);
    // The core still serves a request that fits what is left.
    c.submit(req(2, vec![1, 2, 3, 4], 2)).unwrap();
    let (done, _) = run(&mut c, scripted_answers);
    assert_eq!((done[0].id, done[0].reason), (2, FinishReason::Length));
    let finished = decisions(&c)
        .into_iter()
        .filter(|d| {
            matches!(
                d,
                Decision::Finished {
                    reason: FinishReason::PoolExhausted,
                    ..
                }
            )
        })
        .count();
    assert_eq!(finished, 1, "the end is a decision record");
}

// ----------------------------------------------------------------------- F4

fn damaged(c: &mut Session) -> (StepPlan, Vec<(&'static str, StepResult, RefusalKind)>) {
    let p = c.next_step().unwrap().unwrap();
    assert_eq!(p.seq_ids(), vec![1, 2]);
    let good = result_of(&p, &scripted_answers(&p));
    let mut out: Vec<(&'static str, StepResult, RefusalKind)> = Vec::new();
    let mut r = good.clone();
    r.tokens[1] = 512; // vocab_size
    out.push((
        "token not below vocab",
        r,
        RefusalKind::ResultTokenOutOfVocab,
    ));
    let mut r = good.clone();
    r.seqs[0].token_count = 2;
    r.tokens.push(5);
    out.push(("two tokens for one sequence", r, RefusalKind::ResultTokens));
    let mut r = good.clone();
    r.seqs[0].accepted_drafts = 1;
    out.push(("an accepted draft", r, RefusalKind::ResultTokens));
    let mut r = good.clone();
    r.seqs[1].seq_id = 1;
    out.push(("duplicate row", r, RefusalKind::ResultSetMismatch));
    let mut r = good.clone();
    r.seqs.push(r.seqs[0]);
    out.push((
        "a row twice, every sequence still covered",
        r,
        RefusalKind::ResultSetMismatch,
    ));
    let mut r = good.clone();
    r.seqs.pop();
    out.push(("missing row", r, RefusalKind::ResultSetMismatch));
    let mut r = good.clone();
    r.seqs[1].seq_id = 99;
    out.push((
        "row for a sequence not in the plan",
        r,
        RefusalKind::ResultSetMismatch,
    ));
    let mut r = good.clone();
    r.seqs[1].token_offset = 9;
    out.push((
        "row outside the token buffer",
        r,
        RefusalKind::ResultTokensOutside,
    ));
    let mut r = good.clone();
    r.seqs[1].status = RT_UNSUPPORTED;
    out.push((
        "failing row, plan status OK",
        r,
        RefusalKind::StatusInconsistent,
    ));
    let mut r = good.clone();
    r.status = RT_UNSUPPORTED;
    out.push((
        "plan status failing, every row OK",
        r,
        RefusalKind::StatusInconsistent,
    ));
    let mut r = good.clone();
    r.seqs[0].status = RT_OUT_OF_PAGES;
    r.seqs[1].status = RT_UNSUPPORTED;
    r.status = RT_UNSUPPORTED; // the first failing row is sequence 1's
    out.push((
        "plan status is not the first failing row's",
        r,
        RefusalKind::StatusInconsistent,
    ));
    let mut r = good;
    r.plan_id += 1;
    out.push(("another plan's id", r, RefusalKind::PlanIdMismatch));
    (p, out)
}

// F4: the source's `complete_step` could fail after advancing `computed` and
// clearing the step in flight, leaving a core that could not plan (audit run
// P2; scheduler.rs:1485, 1515, 1555-1561). Here every invalid result is
// refused before anything changes, and the right result still applies.
#[test]
fn f4_an_invalid_result_changes_nothing_and_the_right_one_still_applies() {
    let mut c = two_requests(cfg(false, false));
    let (p, bad) = damaged(&mut c);
    let before = fingerprint(&c.core);
    for (what, result, kind) in bad {
        let e = c.complete_step(result).unwrap_err();
        assert_eq!(e.kind, kind, "{what}: {e}");
        assert_eq!(fingerprint(&c.core), before, "{what}: changed state");
        assert!(c.has_in_flight(), "{what}");
        assert_eq!(last_refusal(&c).kind, kind, "{what}");
    }
    assert!(
        c.next_step().unwrap().is_none(),
        "still the same step in flight"
    );
    c.complete_step(result_of(&p, &scripted_answers(&p)))
        .unwrap();
    let (done, _) = run(&mut c, scripted_answers);
    assert_eq!(done.len(), 2);
    assert!(done.iter().all(|d| d.reason == FinishReason::Length));
    assert_eq!(c.free_page_count(), 32);
    assert!(c.fault().is_none());
}

// F4, the engine's refusal of a sequence is data, not a defect: a failing row
// with a token buffer that is empty or garbage is accepted as a refusal of
// that sequence, because the row says it has no token to give.
#[test]
fn f4_a_failing_row_needs_no_valid_token() {
    let mut c = two_requests(cfg(false, false));
    let p = c.next_step().unwrap().unwrap();
    let mut r = result_of(&p, &scripted_answers(&p));
    r.seqs[1].status = RT_UNSUPPORTED;
    r.seqs[1].token_count = 0;
    r.seqs[1].token_offset = 77; // names nothing
    r.status = RT_UNSUPPORTED;
    let done = c.complete_step(r).unwrap();
    assert_eq!(done[0].reason, FinishReason::Engine(RT_UNSUPPORTED));
}

// ----------------------------------------------------------------------- F7

// F7: the source set `last_plan_id` before it checked the result, so a
// receipt was accepted for a plan whose results had been rejected (audit run
// P3; scheduler.rs:1493 against 1495-1500). Here it is set after success
// only.
#[test]
fn f7_last_completed_is_set_only_after_the_result_is_accepted() {
    let mut c = two_requests(cfg(false, false));
    let (p, bad) = damaged(&mut c);
    assert_eq!(c.last_completed, None);
    for (_, result, _) in bad {
        let plan_id = result.plan_id;
        assert!(c.complete_step(result).is_err());
        assert_eq!(c.last_completed, None, "a rejected result set a receipt");
        // The id the rejected result named must not read as completed.
        assert_ne!(
            c.complete_step(StepResult::from_answers(plan_id, &[]))
                .unwrap_err()
                .kind,
            RefusalKind::PlanAlreadyCompleted
        );
    }
    c.complete_step(result_of(&p, &scripted_answers(&p)))
        .unwrap();
    assert_eq!(c.last_completed, Some(p.plan_id()));
    assert_eq!(
        c.complete_step(result_of(&p, &scripted_answers(&p)))
            .unwrap_err()
            .kind,
        RefusalKind::PlanAlreadyCompleted,
        "now it is completed"
    );
    assert_eq!(
        c.complete_step(StepResult::from_answers(p.plan_id() + 40, &[]))
            .unwrap_err()
            .kind,
        RefusalKind::NoStepInFlight
    );
}

// ----------------------------------------------------------------------- F5

// F5: a running request could not be cancelled and held its pages until it
// finished (audit run P5). Cancel of a request that is running but not in the
// step in flight releases at once, with a typed reason.
#[test]
fn f5_cancel_running_releases_pages_and_finishes_with_a_typed_reason() {
    let mut c = session(cfg(false, false));
    c.submit(req(1, (1..=10).collect(), 8)).unwrap();
    step(&mut c);
    assert!(c.held_page_count() > 0);
    let done = c.cancel(1).unwrap();
    assert_eq!(done.len(), 1);
    assert_eq!((done[0].id, done[0].reason), (1, FinishReason::Cancelled));
    assert_eq!(c.held_page_count(), 0);
    assert_eq!(c.free_page_count(), 32);
    assert!(c.is_idle());
    c.check_conservation().unwrap();
    assert_eq!(c.stats().cancelled, 1);
    let kinds: Vec<_> = decisions(&c)
        .into_iter()
        .filter_map(|d| match d {
            Decision::Cancelling { state, release, .. } => Some((state, release)),
            _ => None,
        })
        .collect();
    assert_eq!(kinds, vec![(CancelState::Running, Release::Now)]);
}

// F5: a request in the step in flight cannot be torn out of it; it is marked,
// its pages stay until the step boundary, and the step's result for it is not
// applied.
#[test]
fn f5_cancel_in_flight_releases_at_the_step_boundary() {
    let mut c = session(cfg(false, false));
    c.submit(req(1, vec![1, 2, 3], 5)).unwrap();
    c.submit(req(2, vec![4, 5, 6], 5)).unwrap();
    let p = c.next_step().unwrap().unwrap();
    let held = c.held_page_count();
    assert!(held >= 2);
    let early = c.cancel(1).unwrap();
    assert!(early.is_empty(), "nothing is released while the step runs");
    assert_eq!(c.held_page_count(), held);
    assert!(c.has_in_flight());
    assert_eq!(
        c.cancel(1).unwrap_err().kind,
        RefusalKind::AlreadyCancelling
    );
    let done = c
        .complete_step(result_of(&p, &scripted_answers(&p)))
        .unwrap();
    assert_eq!(done.len(), 1);
    assert_eq!((done[0].id, done[0].reason), (1, FinishReason::Cancelled));
    assert!(
        done[0].tokens.is_empty(),
        "the step's token for it was not applied"
    );
    assert_eq!(c.running_ids(), vec![2]);
    c.check_conservation().unwrap();
    let (rest, _) = run(&mut c, scripted_answers);
    assert_eq!((rest[0].id, rest[0].reason), (2, FinishReason::Length));
    assert_eq!(c.free_page_count(), 32);
    let kinds: Vec<_> = decisions(&c)
        .into_iter()
        .filter_map(|d| match d {
            Decision::Cancelling { state, release, .. } => Some((state, release)),
            _ => None,
        })
        .collect();
    assert_eq!(
        kinds,
        vec![(CancelState::InFlight, Release::AtStepBoundary)]
    );
}

// A cancelled request that is in a step which then fails is cancelled, not
// failed: the caller's reason wins.
#[test]
fn f5_cancel_in_flight_then_failed_step_is_still_cancelled() {
    let mut c = two_requests(cfg(false, false));
    let p = c.next_step().unwrap().unwrap();
    c.cancel(2).unwrap();
    let done = c.fail_step(p.plan_id(), RT_INTERNAL).unwrap();
    let r: Vec<_> = done.iter().map(|d| (d.id, d.reason)).collect();
    assert_eq!(
        r,
        vec![
            (1, FinishReason::StepFailed(RT_INTERNAL)),
            (2, FinishReason::Cancelled)
        ]
    );
    assert_eq!(c.free_page_count(), 32);
}

// F5: waiting requests, including one the core put back by preemption, and
// requests nobody knows.
#[test]
fn f5_cancel_waiting_and_unknown() {
    let mut k = cfg(false, false);
    k.max_running = 1;
    let mut c = session(k);
    c.submit(req(1, vec![1, 2, 3], 2)).unwrap();
    c.submit(req(2, vec![4, 5, 6], 2)).unwrap();
    step(&mut c);
    assert_eq!(c.waiting_ids(), vec![2]);
    let done = c.cancel(2).unwrap();
    assert_eq!(
        (done[0].id, done[0].reason, done[0].steps),
        (2, FinishReason::Cancelled, 0)
    );
    assert_eq!(c.cancel(2).unwrap_err().kind, RefusalKind::UnknownRequest);
    assert_eq!(c.cancel(77).unwrap_err().kind, RefusalKind::UnknownRequest);
    let (rest, _) = run(&mut c, scripted_answers);
    assert_eq!(rest[0].id, 1);
}

// Cancel does not disturb the others: request 2 gets the tokens it would
// have got had request 1 never existed (the scripted engine's answer depends
// only on the sequence id and position).
#[test]
fn f5_cancel_leaves_other_requests_unchanged() {
    let mut alone = session(cfg(false, true));
    alone.submit(req(2, (50..=62).collect(), 6)).unwrap();
    let (want, _) = run(&mut alone, scripted_answers);

    let mut c = session(cfg(false, true));
    c.submit(req(1, (1..=30).collect(), 6)).unwrap();
    c.submit(req(2, (50..=62).collect(), 6)).unwrap();
    step(&mut c);
    let mut done = c.cancel(1).unwrap();
    let (rest, _) = run(&mut c, scripted_answers);
    done.extend(rest);
    let two = done.iter().find(|d| d.id == 2).unwrap();
    assert_eq!(two.tokens, want[0].tokens);
    c.check_conservation().unwrap();
}

// ----------------------------------------------------------------------- F6

// F6: the source's waiting queue was unbounded and nothing pushed back.
#[test]
fn f6_a_full_queue_refuses_with_typed_backpressure() {
    let mut k = cfg(false, false);
    k.max_waiting = 2;
    let mut c = session(k);
    c.submit(req(1, vec![1], 1)).unwrap();
    c.submit(req(2, vec![2], 1)).unwrap();
    let e = c.submit(req(3, vec![3], 1)).unwrap_err();
    assert_eq!(e, Refusal::new(RefusalKind::QueueFull, 3, [2, 2, 0]));
    assert_eq!(c.waiting_ids(), vec![1, 2]);
    step(&mut c); // admits both: the queue empties
    c.submit(req(3, vec![3], 1)).unwrap();
    run(&mut c, scripted_answers);
    assert_eq!(c.stats().finished, 3);
}

// F6: a deadline is a tick the caller passes in; it is not read from a
// clock. A waiting request past it finishes without ever running.
#[test]
fn f6_deadline_finishes_a_waiting_request() {
    let mut c = session(cfg(false, false));
    let mut r = req(1, vec![1, 2, 3], 3);
    r.deadline = Some(5);
    c.submit(r).unwrap();
    c.submit(req(2, vec![4, 5, 6], 3)).unwrap();
    assert!(c.tick(4).unwrap().is_empty());
    let done = c.tick(5).unwrap();
    assert_eq!(done.len(), 1);
    assert_eq!(
        (done[0].id, done[0].reason, done[0].steps),
        (1, FinishReason::Deadline, 0)
    );
    assert_eq!(c.waiting_ids(), vec![2]);
    assert_eq!(c.now(), 5);
    let (rest, _) = run(&mut c, scripted_answers);
    assert_eq!(rest[0].id, 2);
    let ticks: Vec<_> = decisions(&c)
        .into_iter()
        .filter_map(|d| match d {
            Decision::Ticked { now, expired } => Some((now, expired)),
            _ => None,
        })
        .collect();
    assert_eq!(ticks, vec![(4, 0), (5, 1)]);
}

#[test]
fn f6_deadline_finishes_a_running_request_and_releases_its_pages() {
    let mut c = session(cfg(false, false));
    let mut r = req(1, (1..=10).collect(), 8);
    r.deadline = Some(10);
    c.submit(r).unwrap();
    step(&mut c);
    assert!(c.held_page_count() > 0);
    let done = c.tick(10).unwrap();
    assert_eq!((done[0].id, done[0].reason), (1, FinishReason::Deadline));
    assert_eq!(done[0].tokens.len(), 0);
    assert_eq!(c.free_page_count(), 32);
    c.check_conservation().unwrap();
}

#[test]
fn f6_deadline_in_flight_finishes_at_the_step_boundary() {
    let mut c = session(cfg(false, false));
    let mut r = req(1, vec![1, 2, 3], 8);
    r.deadline = Some(10);
    c.submit(r).unwrap();
    let p = c.next_step().unwrap().unwrap();
    assert!(c.tick(11).unwrap().is_empty());
    assert!(c.held_page_count() > 0);
    let done = c
        .complete_step(result_of(&p, &scripted_answers(&p)))
        .unwrap();
    assert_eq!((done[0].id, done[0].reason), (1, FinishReason::Deadline));
    assert!(done[0].tokens.is_empty());
    assert_eq!(c.free_page_count(), 32);
    // It is finished once: a later tick finds nothing.
    assert!(c.tick(12).unwrap().is_empty());
    assert_eq!(c.stats().cancelled, 1);
}

#[test]
fn f6_time_is_an_input_and_may_not_run_backwards() {
    let mut c = session(cfg(false, false));
    c.tick(7).unwrap();
    let before = fingerprint(&c.core);
    let e = c.tick(6).unwrap_err();
    assert_eq!(e, Refusal::new(RefusalKind::TickRegressed, 0, [6, 7, 0]));
    assert_eq!(fingerprint(&c.core), before);
    assert_eq!(c.now(), 7);
    assert!(c.tick(7).unwrap().is_empty(), "equal is not backwards");
    let mut late = req(1, vec![1], 1);
    late.deadline = Some(7);
    assert_eq!(
        c.submit(late).unwrap_err(),
        Refusal::new(RefusalKind::DeadlinePassed, 1, [7, 7, 0])
    );
    let mut ok = req(1, vec![1], 1);
    ok.deadline = Some(8);
    c.submit(ok).unwrap();
}

// ---------------------------------------------------------------------- F12

// F12: the source skipped unusable victims silently, stopped without saying
// why, and counted a dropped Host placement even for a victim that was then
// refused. Here each round is one record with an outcome per victim and the
// reason the round ended.
#[test]
fn f12_each_eviction_round_is_a_typed_record() {
    let mut k = cfg(false, true);
    k.page_count = 6;
    let mut c = session(k);
    c.submit(req(1, (1..=17).collect(), 1)).unwrap();
    run(&mut c, scripted_answers);
    c.submit(req(2, (100..=120).collect(), 1)).unwrap();
    run(&mut c, scripted_answers);
    let rounds: Vec<_> = decisions(&c)
        .into_iter()
        .filter_map(|d| match d {
            Decision::Evicted {
                need,
                candidates,
                victims,
                stop,
            } => Some((need, candidates, victims, stop)),
            _ => None,
        })
        .collect();
    assert!(!rounds.is_empty());
    let mut evicted = 0;
    for (need, candidates, victims, stop) in &rounds {
        assert!(*candidates >= 1 && *need >= 1);
        for v in victims {
            assert_eq!(v.requested, Placement::Host, "LRU asks for a host tier");
            assert!(!v.honoured, "this core has no host tier");
            assert_eq!(v.outcome, VictimOutcome::Evicted);
            evicted += 1;
        }
        assert!(matches!(stop, EvictStop::Satisfied | EvictStop::More));
    }
    assert_eq!(evicted, 4);
    assert_eq!(c.stats().evicted_pages, 4);
    assert_eq!(c.stats().host_placements_dropped, 4);
}

// The policy may name a candidate twice. The second answer is recorded as a
// duplicate, is not counted as a dropped placement, and the round says it
// asked for more.
#[test]
fn f12_a_duplicate_victim_is_recorded_and_not_counted() {
    let mut k = cfg(false, true);
    k.page_count = 6;
    let mut c = session_with(k, Box::new(Double(Bad::EvictDuplicate)));
    c.submit(req(1, vec![1, 2, 3, 4, 5], 1)).unwrap();
    c.submit(req(2, vec![9, 9, 9, 9, 8], 1)).unwrap();
    run(&mut c, scripted_answers);
    assert_eq!(
        c.core.blocks_info.len(),
        2,
        "two one-block chains, two leaf candidates"
    );
    let before = c.stats().host_placements_dropped;
    c.core.evict_pages(2, 0).unwrap();
    let round = c
        .core
        .pending
        .iter()
        .find_map(|d| match d {
            Decision::Evicted { victims, stop, .. } => Some((victims.clone(), *stop)),
            _ => None,
        })
        .unwrap();
    let outcomes: Vec<_> = round.0.iter().map(|v| v.outcome).collect();
    assert_eq!(
        outcomes,
        vec![VictimOutcome::Evicted, VictimOutcome::Duplicate]
    );
    assert_eq!(round.1, EvictStop::More, "one page is still wanted");
    assert_eq!(
        c.stats().host_placements_dropped - before,
        c.stats().evicted_pages,
        "only the evicted victim counts"
    );
    assert!(!round.0[1].honoured);
}

// --------------------------------------------------------- policy interface

type Workload = fn(&mut Session);

fn policy_fault(bad: Bad, workload: impl FnOnce(&mut Session)) -> (Session, Refusal) {
    let mut k = cfg(false, true);
    k.page_count = 8;
    let mut c = session_with(k, Box::new(Double(bad)));
    workload(&mut c);
    for _ in 0..200 {
        match c.next_step() {
            Err(e) => return (c, e),
            Ok(Some(p)) => {
                c.complete_step(result_of(&p, &scripted_answers(&p)))
                    .unwrap();
            }
            Ok(None) => break,
        }
    }
    panic!("no fault came");
}

fn pressure(c: &mut Session) {
    for (id, base) in [(1u64, 1u32), (2, 20), (3, 40)] {
        c.submit(req(id, (base..base + 10).collect(), 10)).unwrap();
    }
}

fn evicting(c: &mut Session) {
    c.submit(req(1, (1..=17).collect(), 1)).unwrap();
    let (_, _) = run(c, scripted_answers);
    c.submit(req(2, (100..=120).collect(), 1)).unwrap();
}

#[test]
fn a_policy_answer_outside_its_options_latches_a_typed_fault() {
    let cases: [(Bad, Workload, u64); 8] = [
        (Bad::EvictOutOfRange, evicting, POINT_EVICT),
        (Bad::EvictTooMany, evicting, POINT_EVICT),
        (
            Bad::TakeZero,
            |c| c.submit(req(1, vec![1, 2], 2)).unwrap(),
            POINT_TAKE,
        ),
        (
            Bad::TakeMoreThanPending,
            |c| c.submit(req(1, vec![1, 2], 2)).unwrap(),
            POINT_TAKE,
        ),
        (
            Bad::TakeOverBudget,
            |c| c.submit(req(1, (1..=17).collect(), 1)).unwrap(),
            POINT_TAKE,
        ),
        (Bad::PreemptOutOfRange, pressure, POINT_PREEMPT),
        (Bad::ShrinkPastFits, pressure, POINT_SHRINK),
        (Bad::ShrinkZero, pressure, POINT_SHRINK),
    ];
    for (bad, workload, point) in cases {
        let (mut c, e) = policy_fault(bad, workload);
        assert_eq!(e.kind, RefusalKind::PolicyAnswer, "{bad:?}");
        assert_eq!(e.detail[0], point, "{bad:?}");
        assert_eq!(c.fault(), Some(e));
        // Every later input is refused as faulted, and the cause stays readable.
        let again = c.submit(req(9, vec![1], 1)).unwrap_err();
        assert_eq!(again.kind, RefusalKind::Faulted, "{bad:?}");
        assert_eq!(again.detail[0], u64::from(RefusalKind::PolicyAnswer.code()));
        assert_eq!(c.next_step().unwrap_err().kind, RefusalKind::Faulted);
        let all = decisions(&c);
        let faults = all
            .iter()
            .filter(|d| matches!(d, Decision::Faulted { .. }))
            .count();
        assert_eq!(faults, 1, "{bad:?}: the fault is recorded once");
        let after: Vec<_> = all
            .iter()
            .filter_map(|d| match d {
                Decision::Refused { refusal } if refusal.kind == RefusalKind::Faulted => Some(()),
                _ => None,
            })
            .collect();
        assert_eq!(
            after.len(),
            2,
            "{bad:?}: and the two inputs after it are refused as faulted"
        );
        // A fault is a record like any other: it replays.
        crate::replay::verify(c.input_log(), c.decision_log(), Box::new(Double(bad))).unwrap();
    }
}

// A policy may hold a request that would fit; it may not admit one that does
// not fit, because the core cannot honour that.
#[test]
fn a_policy_may_hold_but_cannot_admit_what_does_not_fit() {
    let mut c = session_with(cfg(false, false), Box::new(Double(Bad::HoldAlways)));
    c.submit(req(1, vec![1, 2, 3], 2)).unwrap();
    assert!(c.next_step().unwrap().is_none());
    assert_eq!(c.waiting_ids(), vec![1]);
    assert!(decisions(&c)
        .iter()
        .any(|d| matches!(d, Decision::Held { request: 1, .. })));

    let mut k = cfg(false, false);
    k.page_count = 3;
    let mut c = session_with(k, Box::new(Double(Bad::AdmitAlways)));
    c.submit(req(1, (1..=12).collect(), 1)).unwrap();
    c.submit(req(2, (1..=8).collect(), 1)).unwrap();
    let p = c.next_step().unwrap().unwrap();
    assert_eq!(
        p.seq_ids(),
        vec![1],
        "request 2 does not fit: held although the policy said admit"
    );
    assert!(c.fault().is_none());
}

// ---------------------------------------------------------------------- F17

#[test]
fn f17_configurations_the_source_accepted_are_refused() {
    let open = |mut f: Box<dyn FnMut(&mut SchedulerConfig)>| {
        let mut k = cfg(false, false);
        f(&mut k);
        let (pages, snaps) = pool(&k);
        Session::open(k, pages, snaps, Box::new(crate::policy::FcfsLazyLru))
            .err()
            .map(|e| e.kind)
    };
    assert_eq!(open(Box::new(|_| {})), None);
    assert_eq!(
        open(Box::new(|k| {
            k.max_running = 4;
            k.max_seqs_per_step = 2;
        })),
        Some(RefusalKind::ConfigLimits),
        "later-admitted sequences would starve behind the per-step cap"
    );
    assert_eq!(
        open(Box::new(|k| k.max_seqs_per_step = 257)),
        Some(RefusalKind::ConfigLimits)
    );
    assert_eq!(
        open(Box::new(|k| k.max_running = 0)),
        Some(RefusalKind::ConfigLimits)
    );
    assert_eq!(
        open(Box::new(|k| k.token_budget = (1 << 20) + 1)),
        Some(RefusalKind::ConfigBudget)
    );
    assert_eq!(
        open(Box::new(|k| k.token_budget = 0)),
        Some(RefusalKind::ConfigBudget)
    );
    assert_eq!(
        open(Box::new(|k| k.prefill_chunk = 0)),
        Some(RefusalKind::ConfigBudget)
    );
    assert_eq!(
        open(Box::new(|k| k.vocab_size = 0)),
        Some(RefusalKind::ConfigBudget)
    );
    assert_eq!(
        open(Box::new(|k| k.page_tokens = 3)),
        Some(RefusalKind::ConfigPageTokens)
    );
    assert_eq!(
        open(Box::new(|k| k.page_tokens = 0)),
        Some(RefusalKind::ConfigPageTokens)
    );
    assert_eq!(
        open(Box::new(|k| k.max_waiting = 0)),
        Some(RefusalKind::ConfigQueue)
    );
    assert_eq!(
        open(Box::new(|k| {
            k.has_recurrent = true;
            k.snapshot_count = 1;
        })),
        Some(RefusalKind::ConfigRecurrentSnapshots)
    );
    // A pool that does not match the configuration.
    let k = cfg(false, false);
    let (mut pages, snaps) = pool(&k);
    pages[1] = pages[0];
    assert_eq!(
        Session::open(
            k.clone(),
            pages,
            snaps.clone(),
            Box::new(crate::policy::FcfsLazyLru)
        )
        .err()
        .map(|e| e.kind),
        Some(RefusalKind::ConfigPool),
        "duplicate page"
    );
    let (mut pages, snaps) = pool(&k);
    pages[0].generation = 0;
    assert_eq!(
        Session::open(
            k.clone(),
            pages,
            snaps,
            Box::new(crate::policy::FcfsLazyLru)
        )
        .err()
        .map(|e| e.kind),
        Some(RefusalKind::ConfigPool),
        "dead generation"
    );
    let (mut pages, snaps) = pool(&k);
    pages[0].index = 32;
    assert_eq!(
        Session::open(k, pages, snaps, Box::new(crate::policy::FcfsLazyLru))
            .err()
            .map(|e| e.kind),
        Some(RefusalKind::ConfigPool),
        "page outside the engine pool"
    );
}

#[test]
fn a_second_open_and_a_zero_id_are_refused() {
    let mut c = session(cfg(false, false));
    let (pages, snaps) = pool(&cfg(false, false));
    let e = match c.apply(InputEvent::Open {
        config: cfg(false, false),
        pages,
        snapshots: snaps,
    }) {
        Output::Refused(r) => r,
        other => panic!("{other:?}"),
    };
    assert_eq!(e.kind, RefusalKind::AlreadyOpen);
    assert_eq!(
        c.submit(req(0, vec![1], 1)).unwrap_err().kind,
        RefusalKind::ZeroId
    );
}

// ------------------------------------------------------------------ F14, F19

// F14: the thrash count is recorded (the guard is not built; see the report).
#[test]
fn f14_preemptions_are_counted_per_request_in_the_decision_record() {
    let mut k = cfg(false, false);
    k.page_count = 8;
    let mut c = session(k);
    pressure(&mut c);
    run(&mut c, scripted_answers);
    let counts: Vec<u32> = decisions(&c)
        .into_iter()
        .filter_map(|d| match d {
            Decision::Preempted { times, .. } => Some(times),
            _ => None,
        })
        .collect();
    assert_eq!(counts.len() as u64, c.stats().preemptions);
    assert!(counts.contains(&1));
    assert!(
        c.core.times_preempted.is_empty(),
        "forgotten when the request finishes"
    );
}

// F8 (stated limit): no structure of the core keeps an entry for a request
// that has finished. After many requests, only the pool-bounded structures
// hold anything.
#[test]
fn f8_nothing_grows_with_the_requests_served() {
    let mut k = cfg(false, true);
    k.page_count = 16;
    let mut c = session(k);
    for id in 1..=300u64 {
        let base = (id as u32 * 7) % 400 + 1;
        c.submit(req(id, (base..base + 9).collect(), 2)).unwrap();
        if id % 3 == 0 {
            run(&mut c, scripted_answers);
        }
    }
    run(&mut c, scripted_answers);
    assert!(c.core.orig_prompt_len.is_empty());
    assert!(c.core.generated_offset.is_empty());
    assert!(c.core.times_preempted.is_empty());
    assert!(c.core.requeued.is_empty());
    assert!(c.core.waiting_chains.is_empty());
    assert!(c.core.blocks_info.len() <= 16, "bounded by the pool");
    assert!(c.core.blocks.cached().count() <= 16);
    assert!(c.core.snap_cache.len() <= 8);
}

// ------------------------------------------------- carried rules, end to end

// The eviction rule (source `LruPolicy`, `policy.rs:100-115`) seen through
// the core: of two cached blocks, the one that was used less recently goes.
#[test]
fn lru_evicts_the_block_that_was_used_least_recently() {
    let mut k = cfg(false, true);
    k.page_count = 6;
    let mut c = session(k);
    c.submit(req(1, vec![1, 2, 3, 4, 5], 1)).unwrap(); // block X = [1,2,3,4]
    run(&mut c, scripted_answers);
    c.submit(req(2, vec![9, 9, 9, 9, 8], 1)).unwrap(); // block Y = [9,9,9,9]
    run(&mut c, scripted_answers);
    // A request that hits X makes X the more recently used.
    c.submit(req(3, vec![1, 2, 3, 4, 7], 1)).unwrap();
    let (done, _) = run(&mut c, scripted_answers);
    assert_eq!(done[0].prefix_hit_tokens, 4);
    let hash_of = |c: &Session, first: u32| {
        c.cached_blocks()
            .into_iter()
            .find(|b| b.tokens[0] == first)
            .map(|b| b.hash)
    };
    let (x, y) = (hash_of(&c, 1).unwrap(), hash_of(&c, 9).unwrap());
    c.core.evict_pages(1, 0).unwrap();
    assert!(hash_of(&c, 1) == Some(x), "the block just used stays");
    assert!(
        hash_of(&c, 9).is_none(),
        "the block nobody touched went: {y:?}"
    );
    c.check_conservation().unwrap();
}

// The preemption rule (source `scheduler.rs:1303`): the page-short sequence
// preempts the most recently admitted other sequence.
#[test]
fn preemption_takes_the_most_recently_admitted_other_sequence() {
    let mut k = cfg(false, false);
    k.page_count = 8;
    let mut c = session(k);
    pressure(&mut c);
    run(&mut c, scripted_answers);
    let first = decisions(&c)
        .into_iter()
        .find_map(|d| match d {
            Decision::Preempted {
                victim, for_seq, ..
            } => Some((victim, for_seq)),
            _ => None,
        })
        .expect("the pool is small enough to force a preemption");
    // Requests 1, 2, 3 were admitted in that order and none had finished.
    let expected = if first.1 == 3 { 2 } else { 3 };
    assert_eq!(first.0, expected, "victim {} for {}", first.0, first.1);
}

// A policy that names more victims than it was asked for, every one a valid
// candidate, is refused: the core evicts what it asked for and nothing else.
#[test]
fn a_policy_may_not_name_more_victims_than_were_asked() {
    let mut k = cfg(false, true);
    k.page_count = 6;
    let mut c = session_with(k, Box::new(Double(Bad::EvictTooMany)));
    c.submit(req(1, vec![1, 2, 3, 4, 5], 1)).unwrap();
    c.submit(req(2, vec![9, 9, 9, 9, 8], 1)).unwrap();
    run(&mut c, scripted_answers);
    assert_eq!(c.cached_blocks().len(), 2, "two leaf candidates");
    let e = c.core.evict_pages(1, 0).unwrap_err();
    assert_eq!(e.kind, RefusalKind::PolicyAnswer);
    assert_eq!(e.detail, [POINT_EVICT, 2, 1], "two answers for one wanted");
    assert_eq!(c.cached_blocks().len(), 2, "nothing was evicted");
}

// Leaf-first eviction (source `evict_pages`, `scheduler.rs:807-896`): a block
// whose child is still cached is never a candidate, so a cached prefix is
// never left with a hole in it. This replaces the source's
// `m6_deterministic_and_leaf_first_under_pressure`, which needs the M6 flag.
#[test]
fn eviction_is_leaf_first_and_never_orphans_a_block() {
    let mut k = cfg(false, true);
    k.page_count = 8;
    let mut c = session(k);
    c.submit(req(1, (1..=13).collect(), 2)).unwrap();
    run(&mut c, scripted_answers);
    let depth_tokens =
        |c: &Session| -> Vec<u32> { c.cached_blocks().iter().map(|b| b.tokens[0]).collect() };
    assert_eq!(
        depth_tokens(&c),
        vec![1, 5, 9],
        "three blocks, parents first"
    );
    for expected in [vec![1, 5], vec![1], vec![]] {
        c.core.evict_pages(1, 0).unwrap();
        assert_eq!(depth_tokens(&c), expected, "the deepest block goes first");
        let parents = c.core.blocks_info.values().filter_map(|b| b.parent);
        assert!(parents
            .into_iter()
            .all(|p| c.core.blocks.page_of(&p).is_some()));
        c.check_conservation().unwrap();
    }
    assert_eq!(c.stats().evicted_pages, 3);
}

// ---------------------------------------------------------------------- F18

// F18: the source's wrappers turned answers they did not expect into success
// or into a reason of no name. A session method that meets an output its input
// never gets reports it as a typed invariant that names the input and the
// output; it does not call it success. The core never produces such a pair
// (every arm is exercised by the real flows of the other tests), so the pairing
// is tested on the function that names it, over every output the core has.
#[test]
fn f18_an_output_an_input_never_gets_is_a_typed_invariant_naming_both() {
    let mut c = session(cfg(false, false));
    c.submit(req(1, vec![1, 2, 3], 2)).unwrap();
    let plan = step(&mut c);
    let one = Refusal::of(RefusalKind::QueueFull);
    let outputs = [
        Output::Opened,
        Output::Queued,
        Output::Refused(one),
        Output::Cancelled { finished: vec![] },
        Output::Ticked { finished: vec![] },
        Output::Plan {
            plan,
            finished: vec![],
        },
        Output::NoPlan {
            reason: NoPlanReason::Idle,
            finished: vec![],
        },
        Output::Stepped { finished: vec![] },
        Output::StepFailed { finished: vec![] },
    ];
    let mut codes = BTreeSet::new();
    for o in &outputs {
        assert!(
            codes.insert(o.code()),
            "two outputs share code {}",
            o.code()
        );
        let r = unexpected(InputCode::Cancel, o);
        assert_eq!(r.kind, RefusalKind::Invariant);
        assert!(r.is_fault(), "an unexpected output is a bug, not an input");
        assert_eq!(
            r.detail,
            [
                InvariantSite::UnexpectedOutput.code(),
                InputCode::Cancel as u64,
                o.code()
            ]
        );
    }
    assert_eq!(codes.len(), 9);
    assert_eq!(
        unexpected(InputCode::Cancel, &Output::Queued).to_string(),
        "sched.invariant: an internal invariant broke (site=unexpected-output, a=2, b=2)"
    );
    assert_eq!(
        InvariantSite::from_code(InvariantSite::UnexpectedOutput.code()),
        Some(InvariantSite::UnexpectedOutput)
    );
}

/// Two generations of one slot are one piece of memory: a pool that lists a
/// slot twice opened, and the first step to use both latched a fault.
#[test]
fn a_pool_that_lists_a_slot_twice_is_refused_at_open() {
    let k = cfg(true, true);
    let (pages, snaps) = pool(&k);
    let open = |pages: &[PageRef], snaps: &[SnapRef]| {
        Session::open(
            k.clone(),
            pages.to_vec(),
            snaps.to_vec(),
            Box::new(crate::policy::FcfsLazyLru),
        )
        .err()
        .map(|e| e.kind)
    };
    assert_eq!(open(&pages, &snaps), None);
    let mut two = pages.clone();
    two[1] = PageRef {
        index: two[0].index,
        generation: two[0].generation + 1,
    };
    assert_eq!(open(&two, &snaps), Some(RefusalKind::ConfigPool));
    let mut two = snaps.clone();
    two[1] = SnapRef {
        index: two[0].index,
        generation: two[0].generation + 1,
    };
    assert_eq!(open(&pages, &two), Some(RefusalKind::ConfigPool));
}

#[test]
fn shuffled_rows_are_matched_by_identity_and_give_the_same_state() {
    let mut a = two_requests(cfg(false, false));
    let mut b = two_requests(cfg(false, false));
    let pa = a.next_step().unwrap().unwrap();
    let pb = b.next_step().unwrap().unwrap();
    let ra = result_of(&pa, &scripted_answers(&pa));
    let mut rb = result_of(&pb, &scripted_answers(&pb));
    rb.seqs.swap(0, 1);
    assert_eq!(a.complete_step(ra).unwrap(), b.complete_step(rb).unwrap());
    assert_eq!(fingerprint(&a.core), fingerprint(&b.core));
}
