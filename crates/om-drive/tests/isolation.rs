//! Failure isolation (audit F1, F3): what one request's failure does to the
//! others, on the real reference engine where the engine can be made to fail,
//! and by construction where it cannot.
//!
//! Provenance: written in this repository (first added in commit b9b5552,
//! 2026-12-13, "om-drive: the scheduler driver, with the regulator in shadow
//! and one set of four logs").

mod common;
use common::*;
use om_drive::{DriveError, Driver, Outcome, StepKind};
use om_engine_sys::engine::PageId;
use om_regulator::ir::regulator::Mode;
use om_sched::abi::{PageRef, SnapRef, StepPlan, RT_INVALID_ARGUMENT, RT_OK, RT_STALE_REF};
use om_sched::record::{Decision, InputEvent};
use om_sched::types::FinishReason;
use om_sched::{Output, RefusalKind};
use std::collections::{BTreeMap, BTreeSet};

fn serial_shape() -> Shape {
    Shape {
        pages: 24,
        max_running: 1,
        max_seqs_per_step: 1,
        token_budget: 16,
        prefill_chunk: 8,
        max_waiting: 64,
        prefix_cache: false,
    }
}

fn batch_shape() -> Shape {
    Shape {
        pages: 24,
        max_running: 3,
        max_seqs_per_step: 3,
        token_budget: 16,
        prefill_chunk: 8,
        max_waiting: 64,
        prefix_cache: false,
    }
}

/// Request 1 is the long one (13 pages); the others stay below 8 pages.
fn serial_requests() -> Vec<om_sched::types::Request> {
    let mut v = vec![request(1, prompt(1, 40), 12)];
    for (id, len, new) in [
        (2u64, 5u32, 4u32),
        (3, 14, 6),
        (4, 9, 5),
        (5, 20, 8),
        (6, 3, 3),
    ] {
        v.push(request(id, prompt(id as u32 + 20, len), new));
    }
    v
}

fn finish_all(d: &mut Driver) -> BTreeMap<u64, Outcome> {
    loop {
        if d.core().is_idle() {
            break;
        }
        let r = d.step().unwrap();
        d.check_conservation().unwrap();
        assert!(!matches!(r.kind, StepKind::NoPlan(_)), "{r:?}");
    }
    d.take_ended()
        .into_iter()
        .map(|e| (e.request, e.outcome))
        .collect()
}

/// The pages the decision log granted to each request, and the pages of each
/// plan's sequences.
struct Trace {
    granted: BTreeMap<u64, Vec<PageRef>>,
    plans: BTreeMap<u64, Vec<u64>>,
    failed_plans: Vec<(u64, i32)>,
}

fn trace(d: &Driver) -> Trace {
    let mut t = Trace {
        granted: BTreeMap::new(),
        plans: BTreeMap::new(),
        failed_plans: Vec::new(),
    };
    for r in d.decision_log().unwrap().receipts() {
        match &r.body().decision {
            Decision::Granted { seq, pages } => t
                .granted
                .entry(*seq)
                .or_default()
                .extend(pages.iter().copied()),
            Decision::Planned {
                plan_id, entries, ..
            } => {
                t.plans
                    .insert(*plan_id, entries.iter().map(|e| e.seq_id).collect());
            }
            Decision::StepFailed {
                plan_id, status, ..
            } => t.failed_plans.push((*plan_id, *status)),
            _ => {}
        }
    }
    t
}

fn poison(d: &mut Driver, victim: u64) -> PageRef {
    let t = trace(d);
    let page = *t.granted[&victim].last().expect("the victim holds a page");
    d.engine_mut()
        .free_pages(&[PageId {
            index: page.index,
            generation: page.generation,
        }])
        .unwrap();
    page
}

#[test]
fn a_whole_step_the_engine_refuses_ends_that_plans_sequence_alone() {
    let f = Fixture::new(false);
    // Undisturbed.
    let mut base = open(&f, serial_shape(), Mode::Shadow);
    for r in serial_requests() {
        base.submit(r).unwrap();
    }
    let baseline = finish_all(&mut base);
    assert_eq!(baseline.len(), 6);

    // The same run with a page of request 1 freed behind the scheduler's back
    // (the owner-approved fault injection: a real broken state).
    let mut d = open(&f, serial_shape(), Mode::Shadow);
    for r in serial_requests() {
        d.submit(r).unwrap();
    }
    for _ in 0..8 {
        d.step().unwrap();
    }
    assert_eq!(d.core().running_ids(), vec![1]);
    let page = poison(&mut d, 1);
    let outcomes = finish_all(&mut d);

    assert_eq!(outcomes.len(), 6, "exactly one completion each");
    let Outcome::Completed(c1) = &outcomes[&1] else {
        panic!("{:?}", outcomes[&1])
    };
    assert_eq!(
        c1.reason,
        FinishReason::StepFailed(RT_STALE_REF),
        "typed engine status"
    );
    assert!(c1.tokens.len() < 12, "it ended early");
    for id in 2..=6u64 {
        let (Outcome::Completed(a), Outcome::Completed(b)) = (&outcomes[&id], &baseline[&id])
        else {
            panic!()
        };
        assert_eq!(a.reason, b.reason, "request {id}");
        assert_eq!(
            a.tokens, b.tokens,
            "request {id} equals the undisturbed run"
        );
    }
    // The decision log says the same: one failed plan, with request 1 alone in it.
    let t = trace(&d);
    assert_eq!(t.failed_plans.len(), 1, "{:?}", t.failed_plans);
    assert_eq!(t.plans[&t.failed_plans[0].0], vec![1]);
    assert_eq!(t.failed_plans[0].1, RT_STALE_REF);
    assert!(
        d.last_failure().unwrap().contains("stale"),
        "{:?}",
        d.last_failure()
    );
    assert_eq!(d.stats().steps_failed, 1);
    println!(
        "poisoned page {page:?}; failure text: {}",
        d.last_failure().unwrap()
    );

    // The run, failure included, is a run that verifies: the failed step is
    // applied as logged, everything else is run again.
    let dir = Dir::new("iso-serial");
    let rec = d.finish(&dir.file("run")).unwrap();
    let v = om_drive::verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
    assert_eq!(v.plans_failed_as_logged, 1);
    // The regulator wrote a Skip with EngineError for the refused step.
    let l = read_logs(&rec);
    let errors = l
        .regulator
        .receipts()
        .iter()
        .filter(|r| matches!(&r.body().event, om_regulator::ir::regulator::EventBody::Skip(s) if s.why == om_regulator::ir::regulator::SkipReason::EngineError))
        .count();
    assert_eq!(errors, 1);
    // And the core log closed request 1 with a refusal and recorded no step for it.
    let stops: Vec<_> = l
        .core
        .entries()
        .iter()
        .filter_map(|e| match e {
            om_core::Entry::Request(r) if r.body().request_id & ((1 << 48) - 1) == 1 => {
                Some(r.body().stop)
            }
            _ => None,
        })
        .collect();
    assert_eq!(stops, vec![om_core::ir::StopReason::Refusal]);
}

#[test]
fn in_a_batch_the_failed_plan_ends_exactly_its_sequences_and_nothing_else_fails_without_cause() {
    let f = Fixture::new(false);
    // Three long requests that fill the pool, then six short ones that need
    // only its first pages.
    let mut reqs: Vec<_> = (1..=3u64)
        .map(|id| request(id, prompt(id as u32 + 50, 24), 4))
        .collect();
    reqs.extend((4..=9u64).map(|id| request(id, prompt(id as u32 + 50, 5), 3)));
    let mut base = open(&f, batch_shape(), Mode::Shadow);
    for r in &reqs {
        base.submit(r.clone()).unwrap();
    }
    let baseline = finish_all(&mut base);

    let mut d = open(&f, batch_shape(), Mode::Shadow);
    for r in &reqs {
        d.submit(r.clone()).unwrap();
    }
    // Run until the long requests hold pages far up the pool, then free the
    // highest page one of them holds.
    let (victim, page) = loop {
        d.step().unwrap();
        let t = trace(&d);
        let running = d.core().running_ids();
        let top = running
            .iter()
            .flat_map(|r| {
                t.granted
                    .get(r)
                    .into_iter()
                    .flatten()
                    .map(move |p| (*r, *p))
            })
            .max_by_key(|(_, p)| p.index);
        if let Some((r, p)) = top {
            if p.index >= 18 {
                break (r, p);
            }
        }
        assert!(d.stats().steps < 40, "the pool never filled");
    };
    poison(&mut d, victim);
    let outcomes = finish_all(&mut d);
    assert_eq!(outcomes.len(), 9, "exactly one completion each");

    let t = trace(&d);
    assert!(!t.failed_plans.is_empty());
    let mates: BTreeSet<u64> = t
        .failed_plans
        .iter()
        .flat_map(|(p, _)| t.plans[p].iter().copied())
        .collect();
    let mut failed = BTreeSet::new();
    for (id, o) in &outcomes {
        let Outcome::Completed(c) = o else {
            panic!("{o:?}")
        };
        match c.reason {
            FinishReason::StepFailed(s) => {
                assert_eq!(s, RT_STALE_REF);
                failed.insert(*id);
            }
            _ => {
                let Outcome::Completed(b) = &baseline[id] else {
                    panic!()
                };
                assert_eq!(
                    c.tokens, b.tokens,
                    "request {id} equals the undisturbed run"
                );
                assert_eq!(c.reason, b.reason);
            }
        }
    }
    // Exactly the sequences of the failed plans failed...
    assert_eq!(
        failed, mates,
        "the failed set is the failed plans' sequences"
    );
    // ...every failed plan had a sequence that held the broken page...
    for (p, _) in &t.failed_plans {
        assert!(
            t.plans[p].iter().any(|s| t.granted[s].contains(&page)),
            "plan {p} has no holder of {page:?}"
        );
    }
    assert!(failed.contains(&victim));
    // ...and the requests that never held it and shared no plan with a holder
    // finished as in the undisturbed run (checked above, request by request).
    assert!(
        failed.len() <= 3,
        "at most the sequences of one batch: {failed:?}"
    );
    assert!(
        outcomes.len() - failed.len() >= 6,
        "survivors: {}",
        outcomes.len() - failed.len()
    );
    println!(
        "batch: victim={victim} page={page:?} failed={failed:?} failed_plans={:?} survivors={}",
        t.failed_plans,
        outcomes.len() - failed.len()
    );
    let dir = Dir::new("iso-batch");
    let rec = d.finish(&dir.file("run")).unwrap();
    let v = om_drive::verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
    assert_eq!(v.plans_failed_as_logged, t.failed_plans.len());
}

#[test]
fn a_request_the_scheduler_refuses_mid_run_ends_alone_and_changes_nothing() {
    let f = Fixture::new(false);
    let mut base = open(&f, batch_shape(), Mode::Shadow);
    for r in workload().into_iter().take(6) {
        base.submit(r).unwrap();
    }
    let baseline = finish_all(&mut base);

    let mut d = open(&f, batch_shape(), Mode::Shadow);
    for r in workload().into_iter().take(6) {
        d.submit(r).unwrap();
    }
    let mut refusals = Vec::new();
    for round in 0.. {
        if d.core().is_idle() {
            break;
        }
        d.step().unwrap();
        d.check_conservation().unwrap();
        if d.live().is_empty() {
            break;
        }
        // Bad requests between steps.
        let live = *d.live().iter().next().expect("a request is live");
        let bad = [
            request(live, prompt(1, 4), 3),           // a live id
            request(900 + round, vec![], 3),          // empty prompt
            request(950 + round, vec![999], 3),       // token out of vocabulary
            request(980 + round, prompt(3, 4), 0),    // zero budget
            request(990 + round, prompt(3, 4000), 3), // cannot fit the pool
        ];
        for r in bad {
            match d.submit(r) {
                Err(DriveError::Refused(r)) => refusals.push(r.kind),
                other => panic!("{other:?}"),
            }
        }
        assert!(matches!(
            d.submit(request(1 << 48, prompt(1, 4), 3)),
            Err(DriveError::IdTooLarge { .. })
        ));
    }
    assert!(refusals.contains(&RefusalKind::EmptyPrompt));
    assert!(refusals.contains(&RefusalKind::TokenOutOfVocab));
    assert!(refusals.contains(&RefusalKind::ZeroMaxNew));
    assert!(refusals.contains(&RefusalKind::ExceedsPool));
    assert!(refusals.contains(&RefusalKind::DuplicateId));
    let outcomes: BTreeMap<_, _> = d
        .take_ended()
        .into_iter()
        .map(|e| (e.request, e.outcome))
        .collect();
    assert_eq!(
        outcomes.len(),
        6,
        "refused requests have no outcome: the call's Err is their one answer"
    );
    for (id, o) in &baseline {
        let (Outcome::Completed(a), Outcome::Completed(b)) = (&outcomes[id], o) else {
            panic!()
        };
        assert_eq!(a.tokens, b.tokens, "request {id}");
        assert_eq!(a.reason, b.reason);
    }
    assert_eq!(d.stats().refused as usize, refusals.len());
    // Refusals are inputs: they are in the log, and the log replays.
    let dir = Dir::new("iso-refused");
    let rec = d.finish(&dir.file("run")).unwrap();
    om_drive::verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
}

#[test]
fn a_fault_stops_the_driver_and_every_live_request_gets_exactly_one_typed_outcome() {
    use om_ir::q32::Q32_31;
    use om_regulator::ir::regulator::Weights;
    let f = Fixture::new(false);
    let mut cfg = drive_config(&f, batch_shape(), Mode::Shadow);
    // A weight no cost can be multiplied by: the regulator refuses the first
    // decision with two options. (Not a model of anything: a way to make the
    // regulator fail, which stops the driver by design.)
    cfg.regulator = om_drive::regulator_policy(
        Mode::Shadow,
        3,
        Weights::new(Q32_31::ZERO, Q32_31::ZERO, Q32_31::ZERO, Q32_31(i64::MAX)).unwrap(),
    )
    .unwrap();
    let mut d = Driver::open(cfg, &f.spec, f.identity.clone()).unwrap();
    let mut submitted = BTreeSet::new();
    for r in workload().into_iter().take(8) {
        submitted.insert(r.id);
        d.submit(r).unwrap();
    }
    let mut fault = None;
    for _ in 0..200 {
        match d.step() {
            Ok(_) => {}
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
    let ended = d.take_ended();
    let mut seen = BTreeSet::new();
    for e in &ended {
        assert!(seen.insert(e.request), "request {} ended twice", e.request);
    }
    assert_eq!(seen, submitted, "every request has exactly one outcome");
    assert!(
        ended
            .iter()
            .any(|e| matches!(e.outcome, Outcome::DriverStopped { .. })),
        "some were stopped"
    );
    // Every call after the fault is refused, typed.
    assert!(matches!(
        d.submit(request(77, prompt(1, 4), 3)),
        Err(DriveError::Stopped { .. })
    ));
    assert!(matches!(d.step(), Err(DriveError::Stopped { .. })));
    assert!(matches!(d.cancel(1), Err(DriveError::Stopped { .. })));
    assert!(
        d.finish(&Dir::new("iso-fault").file("run")).is_err(),
        "a faulted run writes nothing"
    );
}

// ------------------------------------------------ the mapping, by construction

fn pool(cfg: &om_sched::SchedulerConfig) -> (Vec<PageRef>, Vec<SnapRef>) {
    (
        (0..cfg.page_count)
            .map(|i| PageRef {
                index: i,
                generation: 1,
            })
            .collect(),
        (0..cfg.snapshot_count)
            .map(|i| SnapRef {
                index: i,
                generation: 1,
            })
            .collect(),
    )
}

/// The per-sequence path of the mapping, on a report built by hand. The
/// reference engine cannot produce it (the scheduler validates every sequence
/// as the engine does), so this is evidence about the mapping and the core,
/// not about an engine.
#[test]
fn a_sequence_status_stays_that_sequences_and_ends_only_it() {
    let f = Fixture::new(false);
    let cfg = sched_config(&f, batch_shape());
    let (pages, snaps) = pool(&cfg);
    let (mut s, _) =
        om_sched::SchedulerCore::open(cfg, pages, snaps, Box::new(om_sched::FcfsLazyLru)).unwrap();
    for id in 1..=3u64 {
        s.apply(InputEvent::Submit(request(id, prompt(id as u32, 5), 4)));
    }
    let Output::Plan { plan, .. } = s.apply(InputEvent::RequestStep).output else {
        panic!("no plan")
    };
    assert_eq!(plan.seqs().len(), 3);
    let report = |statuses: [i32; 3]| om_engine_sys::engine::StepReport {
        plan_id: plan.plan_id(),
        status: statuses.iter().copied().find(|s| *s != 0).unwrap_or(0),
        failure: String::new(),
        seqs: plan
            .seqs()
            .iter()
            .zip(statuses)
            .map(|(p, st)| om_engine_sys::engine::SeqReport {
                seq_id: p.seq_id,
                status: st,
                tokens: if st == 0 { vec![7] } else { vec![] },
                accepted_drafts: 0,
                snapshot_out: None,
            })
            .collect(),
        logits: vec![],
        receipt_sha256: [3; 32],
        capture: None,
        tops: vec![],
        encode_ns: 0,
        gpu_ns: 0,
        timeline: om_engine_sys::engine::Timeline {
            submit_ns: 0,
            start_ns: 0,
            exec_end_ns: 0,
            done_ns: 0,
        },
    };
    let result = om_drive::map::step_result(&plan, &report([0, RT_INVALID_ARGUMENT, 0])).unwrap();
    assert_eq!(result.status, RT_INVALID_ARGUMENT);
    assert_eq!(
        result.seqs.iter().map(|r| r.status).collect::<Vec<_>>(),
        vec![RT_OK, RT_INVALID_ARGUMENT, RT_OK]
    );
    let Output::Stepped { finished, .. } = s.apply(InputEvent::StepResult(result)).output else {
        panic!("not stepped")
    };
    assert_eq!(finished.len(), 1, "one request ends");
    assert_eq!(finished[0].id, 2);
    assert_eq!(
        finished[0].reason,
        FinishReason::Engine(RT_INVALID_ARGUMENT)
    );
    let mut running = s.running_ids();
    running.sort_unstable();
    assert_eq!(running, vec![1, 3], "the others go on");
    s.check_conservation().unwrap();
    // A plan status that is not the first failing sequence's is refused.
    let mut wrong = report([0, RT_INVALID_ARGUMENT, 0]);
    wrong.status = 0;
    assert!(om_drive::map::step_result(&plan, &wrong)
        .unwrap_err()
        .to_string()
        .contains("first failing"));
    // A report for another plan, and a failing sequence with tokens, are refused.
    let mut other = report([0, 0, 0]);
    other.plan_id += 1;
    assert!(om_drive::map::step_result(&plan, &other).is_err());
    let mut tokens = report([0, RT_INVALID_ARGUMENT, 0]);
    tokens.seqs[1].tokens = vec![1];
    assert!(om_drive::map::step_result(&plan, &tokens).is_err());
}

#[test]
fn the_plan_mapping_refuses_what_the_binding_has_no_field_for() {
    use om_sched::abi::{PlanLimits, Sampling, SeqStep};
    use om_sched::determinism::Mode as DetMode;
    let limits = PlanLimits {
        page_tokens: 4,
        page_count: 8,
        snapshot_count: 0,
        vocab_size: 260,
        has_recurrent: false,
    };
    let seq = |emit: bool, sample: Sampling| SeqStep {
        seq_id: 5,
        tokens: vec![1, 2, 3],
        context_len: 0,
        pages: vec![PageRef {
            index: 0,
            generation: 1,
        }],
        snapshot_in: None,
        snapshot_out: None,
        sample,
        drafts: vec![],
        emit_logits: emit,
        embed_spans: vec![],
    };
    let ok = StepPlan::build(
        1,
        DetMode::Deterministic,
        vec![seq(false, Sampling::Greedy)],
        &limits,
    )
    .unwrap();
    let e = om_drive::map::engine_plan(&ok).unwrap();
    assert_eq!(e.seqs[0].tokens, vec![1, 2, 3]);
    assert!(!e.seqs[0].emit_logits);
    let seeded = Sampling::Seeded {
        seed: 9,
        temperature: 0.5,
        top_p: 0.9,
        top_k: 3,
    };
    let p = StepPlan::build(1, DetMode::Deterministic, vec![seq(true, seeded)], &limits).unwrap();
    let e = om_drive::map::engine_plan(&p).unwrap();
    assert!(e.seqs[0].emit_logits);
    assert_eq!(
        e.seqs[0].sample,
        om_engine_sys::engine::Sample::Seeded {
            seed: 9,
            temperature: 0.5,
            top_p: 0.9,
            top_k: 3
        }
    );
    let fast = StepPlan::build(
        1,
        DetMode::Fast,
        vec![seq(false, Sampling::Greedy)],
        &limits,
    )
    .unwrap();
    let e = om_drive::map::engine_plan(&fast).unwrap_err().to_string();
    assert!(e.contains("deterministic") && e.contains("mode=2"), "{e}");
    let mut drafted = seq(false, Sampling::Greedy);
    drafted.drafts = vec![4];
    let p = StepPlan::build(1, DetMode::Deterministic, vec![drafted], &limits).unwrap();
    assert!(
        om_drive::map::engine_plan(&p).is_err(),
        "drafts have no field in the binding"
    );
}
