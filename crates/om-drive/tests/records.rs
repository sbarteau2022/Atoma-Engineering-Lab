//! What a run records, per decision (scheduler intake audit F10): the
//! engine's receipt and timings for every step, the refusal of an input as a
//! decision, and the holds, cancels and finishes that a counter would only
//! have counted. The core's own coverage of every decision kind is in
//! `om-sched` (`real_runs_reach_the_decision_kinds_they_can`); these tests
//! are about what the driver does with them.
//!
//! Provenance: written in this repository (first added in commit 438815f,
//! 2026-12-13, "Scheduler driver: close F6, F10 and F18 with tests, and stop
//! dropping reasons").

mod common;
use common::*;
use om_core::ir::{NotReportedReason, Reported};
use om_drive::DriveError;
use om_regulator::ir::regulator::Mode;
use om_sched::record::{CancelState, Decision, InputEvent};
use om_sched::types::FinishReason;
use om_sched::RefusalKind;
use std::collections::BTreeMap;

fn busy() -> Shape {
    let mut s = Shape::small();
    s.pages = 20;
    s
}

#[test]
fn every_plan_leaves_its_engine_receipt_and_timings_in_two_chained_logs() {
    let f = Fixture::new(false);
    let run = run_workload(&f, busy(), Mode::Shadow, "rec-steps");
    let l = read_logs(&run.record);

    // The scheduler's input log holds the engine's answer to every plan,
    // receipt and both timings included.
    let mut answers = BTreeMap::new();
    let mut failed = 0;
    for r in l.inputs.receipts() {
        match &r.body().event {
            InputEvent::StepResult(s) => {
                answers.insert(s.plan_id, s.clone());
            }
            InputEvent::StepFailed { .. } => failed += 1,
            _ => {}
        }
    }
    let planned = l
        .decisions
        .receipts()
        .iter()
        .filter(|r| matches!(r.body().decision, Decision::Planned { .. }))
        .count();
    assert!(planned > 20, "a workload of steps: {planned}");
    assert_eq!(
        planned,
        answers.len() + failed,
        "every plan has its outcome in the input log"
    );

    // The persistent core's log holds, per sequence the engine answered, the
    // same receipt and the same measured encode time, and says why it has no
    // GPU time.
    let mut per_plan = BTreeMap::<u64, usize>::new();
    for e in l.core.entries() {
        let om_core::Entry::Step(s) = e else { continue };
        let a = &answers[&s.body().plan_id];
        assert_ne!(a.receipt_sha256, [0; 32], "the engine's receipt is nonzero");
        assert_eq!(s.body().engine_receipt.0, a.receipt_sha256);
        assert_eq!(s.measured().encode_ns, a.encode_ns);
        // The reference executor reports 0 for a CPU executor ("not a
        // timing"); the core log names that, it does not write a zero.
        assert_eq!(a.gpu_ns, 0);
        assert!(matches!(
            s.measured().gpu_ns,
            Reported::NotReported(NotReportedReason::NoGpuTimer)
        ));
        *per_plan.entry(s.body().plan_id).or_default() += 1;
    }
    for (plan, a) in &answers {
        let ok = a.seqs.iter().filter(|q| q.status == 0).count();
        assert_eq!(per_plan.get(plan).copied().unwrap_or(0), ok, "plan {plan}");
    }
}

#[test]
fn a_refused_input_is_a_decision_before_it_is_an_error() {
    let f = Fixture::new(false);
    let mut shape = Shape::small();
    shape.max_waiting = 1;
    let mut d = open(&f, shape, Mode::Shadow);
    d.submit(request(1, prompt(1, 8), 3)).unwrap();
    let last = |d: &om_drive::Driver| match &d
        .decision_log()
        .unwrap()
        .receipts()
        .last()
        .unwrap()
        .body()
        .decision
    {
        Decision::Refused { refusal } => *refusal,
        other => panic!("{other:?}"),
    };

    // The queue is full.
    let Err(DriveError::Refused(full)) = d.submit(request(2, prompt(2, 8), 3)) else {
        panic!()
    };
    assert_eq!(full.kind, RefusalKind::QueueFull);
    assert_eq!(last(&d), full, "the refusal the caller got is the record");
    // A duplicate id, a past deadline, an empty prompt.
    d.step().unwrap();
    let Err(DriveError::Refused(dup)) = d.submit(request(1, prompt(1, 8), 3)) else {
        panic!()
    };
    assert_eq!(dup.kind, RefusalKind::DuplicateId);
    assert_eq!(last(&d), dup);
    d.tick(5).unwrap();
    let mut late = request(3, prompt(3, 8), 3);
    late.deadline = Some(5);
    let Err(DriveError::Refused(past)) = d.submit(late) else {
        panic!()
    };
    assert_eq!(past.kind, RefusalKind::DeadlinePassed);
    assert_eq!(last(&d), past);
    let Err(DriveError::Refused(empty)) = d.submit(request(4, Vec::new(), 3)) else {
        panic!()
    };
    assert_eq!(empty.kind, RefusalKind::EmptyPrompt);
    assert_eq!(last(&d), empty);
    // A refusal of a cancel and of a tick is a record as well.
    let Err(DriveError::Refused(unknown)) = d.cancel(77) else {
        panic!()
    };
    assert_eq!(unknown.kind, RefusalKind::UnknownRequest);
    assert_eq!(last(&d), unknown);
    let Err(DriveError::Refused(back)) = d.tick(4) else {
        panic!()
    };
    assert_eq!(back.kind, RefusalKind::TickRegressed);
    assert_eq!(last(&d), back);

    // Every refused input is also an input of the log, so a replay meets it.
    let refusals = d
        .decision_log()
        .unwrap()
        .receipts()
        .iter()
        .filter(|r| matches!(r.body().decision, Decision::Refused { .. }))
        .count();
    assert_eq!(refusals, 6);
    assert_eq!(d.stats().refused, 4, "four refused submits");
    run_checked(&mut d).unwrap();
    let dir = Dir::new("rec-refused");
    let rec = d.finish(&dir.file("run")).unwrap();
    om_drive::verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
}

#[test]
fn a_hold_a_cancel_and_a_finish_are_records_with_their_reasons() {
    let f = Fixture::new(false);
    let mut shape = Shape::small();
    shape.pages = 6;
    shape.prefill_chunk = 24;
    shape.token_budget = 32;
    let mut d = open(&f, shape, Mode::Shadow);
    // Request 1's first chunk takes 5 of the 6 pages; request 2's first chunk
    // needs 5 and cannot be admitted behind it.
    d.submit(request(1, prompt(1, 20), 4)).unwrap();
    d.submit(request(2, prompt(2, 20), 4)).unwrap();
    d.step().unwrap();
    d.cancel(2).unwrap();
    run_checked(&mut d).unwrap();
    let decisions: Vec<Decision> = d
        .decision_log()
        .unwrap()
        .receipts()
        .iter()
        .map(|r| r.body().decision.clone())
        .collect();
    let held = decisions.iter().find_map(|x| match x {
        Decision::Held {
            request,
            pages_needed,
            pages_free,
            ..
        } if *request == 2 => Some((*pages_needed, *pages_free)),
        _ => None,
    });
    let (needed, free) = held.expect("the head-of-line hold is a record");
    assert!(needed > free, "held for what was short: {needed} > {free}");
    let cancelling = decisions.iter().find_map(|x| match x {
        Decision::Cancelling { request, state, .. } if *request == 2 => Some(*state),
        _ => None,
    });
    assert_eq!(cancelling, Some(CancelState::Waiting));
    let reasons: BTreeMap<u64, FinishReason> = decisions
        .iter()
        .filter_map(|x| match x {
            Decision::Finished {
                request, reason, ..
            } => Some((*request, *reason)),
            _ => None,
        })
        .collect();
    assert_eq!(reasons[&1], FinishReason::Length);
    assert_eq!(reasons[&2], FinishReason::Cancelled);
}

/// Under teacher forcing the request's tokens are the forced ones, whatever
/// the engine sampled, and the run verifies.
#[test]
fn a_forced_request_generates_its_forced_reply() {
    let f = Fixture::new(false);
    let mut d = open_serial(&f, Shape::small(), Mode::Shadow);
    let reply = vec![3, 1, 4, 1, 5];
    let mut r = request(1, prompt(1, 9), 5);
    r.sampling = om_sched::types::RequestSampling::Forced(reply.clone());
    d.submit(r).unwrap();
    run_checked(&mut d).unwrap();
    assert_eq!(tokens_of(&d.take_ended())[&1], reply);
    let dir = Dir::new("rec-forced");
    let rec = d.finish(&dir.file("run")).unwrap();
    om_drive::verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
}

/// A run that plans a step ahead digests no page the serial run does not, and
/// reuses what it digested before.
#[test]
fn a_step_planned_ahead_reuses_the_digests_of_the_steps_before_it() {
    let f = Fixture::new(false);
    let counts = [1u32, 2].map(|depth| {
        let s = Shape::small();
        let mut d = om_drive::Driver::open(
            config(
                &f,
                s,
                Mode::Shadow,
                om_drive::SchedPolicy::FcfsLazyLru,
                depth,
            ),
            &f.spec,
            f.identity.clone(),
        )
        .unwrap();
        d.submit(request(1, prompt(1, 40), 20)).unwrap();
        run_checked(&mut d).unwrap();
        d.page_digest_counts()
    });
    for (hashed, reused) in counts {
        assert!(reused > 0, "hashed={hashed}, reused={reused}");
    }
}

#[test]
fn a_policy_is_read_back_from_the_name_it_states() {
    for policy in om_drive::SchedPolicy::ALL {
        assert_eq!(
            om_drive::SchedPolicy::from_name(policy.name()),
            Some(policy)
        );
    }
    assert_eq!(om_drive::SchedPolicy::from_name("fcfs"), None);
}

/// Ledger parameters are equal when every one of the five is.
#[test]
fn ledger_parameters_differ_when_any_one_of_them_does() {
    use om_drive::ledger::LedgerParams;
    let p = LedgerParams {
        rho: 0.1,
        drive: 0.02,
        threshold: 5.0,
        octave: 0.7,
        amplitude: 1.0,
    };
    assert_eq!(p, p);
    let others = [
        LedgerParams { rho: 0.2, ..p },
        LedgerParams { drive: 0.03, ..p },
        LedgerParams {
            threshold: 6.0,
            ..p
        },
        LedgerParams { octave: 0.8, ..p },
        LedgerParams {
            amplitude: 2.0,
            ..p
        },
    ];
    for other in others {
        assert_ne!(p, other);
    }
}
