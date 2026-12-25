//! Packet ASYNC-1 (ONE_MIND.md §3.4.1.1): the driver at pipeline depth 2 on
//! the CPU reference engine. The scheduler plans the next step while the
//! engine runs one; each planned-ahead sequence takes its query token from
//! the step before it inside the engine (`RT_SEQ_RELAY`); the recorder reads
//! pages from the engine's step captures.
//!
//! What is held here, against the same requests at depth 1: every request's
//! tokens and finish reason; the core log, step for step (engine receipts,
//! context and appended page digests), when no request ends on a stop
//! token; `verify_run` on the depth-2 run. A configuration that can never
//! plan a step ahead (a recurrent layer, the typed index, the draft lane) is
//! served one step in flight, without step capture, and its run is the
//! depth-1 run (packet F3-CAPTURE). Nothing here is a timing: the overlap's
//! worth is measured on the M1 (packet ASYNC-M1).
//!
//! Provenance: written in this repository.

mod common;
use common::*;
use om_core::replay::compare;
use om_drive::{
    verify_run, DraftLane, DraftLength, Driver, EngineSpec, Outcome, ServedDepth, ShutdownMode,
};
use om_regulator::ir::regulator::Mode;
use om_sched::types::{FinishReason, Request};
use om_sched::{InputEvent, NoAhead, PrefixIndex};
use std::collections::BTreeMap;

/// Four running at once, pages to spare: once the prompts are in, every
/// step is a decode the scheduler can plan ahead.
fn shape() -> Shape {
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

fn reqs() -> Vec<Request> {
    vec![
        request(1, prompt(1, 9), 14),
        seeded(2, prompt(2, 13), 11, 77),
        request(3, prompt(3, 6), 17),
        seeded(4, prompt(4, 11), 9, 5),
    ]
}

struct Ran {
    run: Run,
    ended: BTreeMap<u64, (Vec<u32>, FinishReason)>,
    /// Packet F3-CAPTURE: the depth served and whether the engine captured.
    served: ServedDepth,
    capture: bool,
    /// The engine pool's steps in flight, as the engine reports them: the
    /// depth served, an engine pool of one ticket when one is served.
    pool: u32,
}

fn drive(f: &Fixture, depth: u32, name: &str, reqs: Vec<Request>) -> Ran {
    drive_on(f, &f.spec, Config::Plain, depth, name, reqs)
}

/// What a run turns on beside the fixture's model (packet F3-CAPTURE).
#[derive(Clone, Copy, Debug)]
enum Config {
    Plain,
    /// The typed (DAG) prefix index.
    Dag,
    /// The draft lane (`spec` must carry it).
    Lane,
}

fn drive_on(
    f: &Fixture,
    spec: &EngineSpec,
    config: Config,
    depth: u32,
    name: &str,
    reqs: Vec<Request>,
) -> Ran {
    let mut cfg = drive_config(f, shape(), Mode::Shadow);
    cfg.pipeline_depth = depth;
    match config {
        Config::Plain => {}
        Config::Dag => cfg.sched.prefix_index = PrefixIndex::Dag,
        // Two regulator entries per running sequence: the pooled key's and
        // the lane's.
        Config::Lane => {
            cfg.regulator = om_drive::lane_regulator_policy(
                Mode::Shadow,
                2 * shape().max_running,
                om_drive::unit_weights().unwrap(),
            )
            .unwrap()
        }
    }
    let mut d = Driver::open(cfg, spec, f.identity.clone()).unwrap();
    let served = d.served_depth();
    let capture = d.step_capture();
    let pool = d.engine_mut().caps().max_in_flight;
    for r in reqs {
        d.submit(r).unwrap();
    }
    let run = finish_run(d, name);
    let ended = run
        .ended
        .iter()
        .map(|e| match &e.outcome {
            Outcome::Completed(c) => (e.request, (c.tokens.clone(), c.reason)),
            other => panic!("request {} did not complete: {other:?}", e.request),
        })
        .collect();
    Ran {
        run,
        ended,
        served,
        capture,
        pool,
    }
}

fn finish_run(mut d: Driver, name: &str) -> Run {
    let mut steps = 0;
    while !d.core().is_idle() {
        let r = d.step().unwrap();
        d.check_conservation().unwrap();
        if let om_drive::StepKind::NoPlan(_) = r.kind {
            panic!("stalled: {r:?}");
        }
        steps += 1;
    }
    let ended = d.take_ended();
    let stats = d.core().stats();
    let drive = d.stats();
    let inputs = d.input_log().unwrap().encode();
    let decisions = d.decision_log().unwrap().encode();
    let regulator_receipts = d.regulator_log().unwrap().unwrap().receipts().len();
    let dir = Dir::new(name);
    let record = d.finish(&dir.file("run")).unwrap();
    Run {
        ended,
        steps,
        stats,
        drive,
        inputs,
        decisions,
        regulator_receipts,
        record,
        dir,
    }
}

// The same requests at depth 1 and depth 2: the same tokens and reasons, the
// same core log (every step's engine receipt and page digests), and the
// depth-2 run verifies.
#[test]
fn depth_two_gives_the_depth_one_run() {
    let f = Fixture::new(false);
    let one = drive(&f, 1, "async-d1", reqs());
    let two = drive(&f, 2, "async-d2", reqs());
    // Packet F3-CAPTURE: a configuration that may plan ahead is served the
    // depth asked, and only two steps in flight turn the step capture on.
    for (ran, depth) in [(&one, 1), (&two, 2)] {
        assert_eq!(
            ran.served,
            ServedDepth {
                asked: depth,
                depth,
                no_ahead: None
            }
        );
        assert_eq!(ran.capture, depth == 2);
        assert_eq!(ran.pool, depth, "the engine pool holds the depth served");
    }
    assert_eq!(one.ended, two.ended);
    assert_eq!(one.run.steps, two.run.steps);
    assert_eq!(one.run.drive.ahead_planned, 0);
    assert!(
        two.run.drive.ahead_planned * 2 > two.run.steps,
        "most steps were planned ahead: {:?}",
        two.run.drive
    );
    assert_eq!(two.run.stats.ahead_steps, two.run.drive.ahead_planned);
    assert_eq!(two.run.stats.late_finishes, 0);
    let a = read_logs(&one.run.record).core;
    let b = read_logs(&two.run.record).core;
    let report = compare(&a, &b).unwrap();
    assert_eq!(
        report.first_difference, None,
        "the depth-2 core log is not the depth-1 one"
    );
    let v = verify_run(&two.run.record.dir, two.run.record.digest, &f.spec, None).unwrap();
    assert_eq!(v.plans_rerun as u64, two.run.steps);
    assert_eq!(v.served, two.served);
    let v1 = verify_run(&one.run.record.dir, one.run.record.digest, &f.spec, None).unwrap();
    assert_eq!(v1.plans_rerun as u64, one.run.steps);
    assert_eq!(v1.served, one.served);
}

// A request that ends on a stop token while it is already in the step
// planned ahead finishes one step late: the same tokens and reason as at
// depth 1, the token of the extra step dropped from every record, and the
// run verifies. Its core log differs only by that extra step's engine
// receipt, so it is not compared here.
#[test]
fn a_stop_token_is_seen_one_step_late() {
    let f = Fixture::new(false);
    let free = drive(&f, 1, "async-stop-free", reqs());
    // Stop request 1 at its 5th token and request 2 at its 3rd.
    let stop_at = |id: u64, k: usize| free.ended[&id].0[k];
    let mut with_stops = reqs();
    with_stops[0].stop_tokens = vec![stop_at(1, 4)];
    with_stops[1].stop_tokens = vec![stop_at(2, 2)];
    let one = drive(&f, 1, "async-stop-d1", with_stops.clone());
    let two = drive(&f, 2, "async-stop-d2", with_stops);
    assert_eq!(one.ended, two.ended);
    assert_eq!(two.ended[&1].1, FinishReason::Stop);
    assert_eq!(two.ended[&2].1, FinishReason::Stop);
    assert!(two.run.stats.late_finishes >= 1, "{:?}", two.run.stats);
    let v = verify_run(&two.run.record.dir, two.run.record.digest, &f.spec, None).unwrap();
    assert_eq!(v.plans_rerun as u64, two.run.steps);
}

// A cancel while two steps are in flight ends the request once, after the
// last of them; the others are untouched and the run verifies.
#[test]
fn a_cancel_between_steps_with_two_in_flight() {
    let f = Fixture::new(false);
    let one = drive(&f, 1, "async-cancel-ref", reqs());
    let mut cfg = drive_config(&f, shape(), Mode::Shadow);
    cfg.pipeline_depth = 2;
    let mut d = Driver::open(cfg, &f.spec, f.identity.clone()).unwrap();
    for r in reqs() {
        d.submit(r).unwrap();
    }
    // Step until a step ahead is in flight with request 3 in it.
    let mut guard = 0;
    while d.stats().ahead_planned < 3 {
        d.step().unwrap();
        guard += 1;
        assert!(guard < 100);
    }
    assert!(d.core().in_flight_count() == 1);
    d.cancel(3).unwrap();
    assert!(
        d.core().running_ids().contains(&3),
        "a request in flight is not finished before its step"
    );
    let run = finish_run(d, "async-cancel-d2");
    let mut cancelled = 0;
    for e in &run.ended {
        match &e.outcome {
            Outcome::Completed(c) if c.id == 3 => {
                assert_eq!(c.reason, FinishReason::Cancelled);
                cancelled += 1;
            }
            Outcome::Completed(c) => assert_eq!(
                (c.tokens.clone(), c.reason),
                one.ended[&c.id],
                "request {}",
                c.id
            ),
            other => panic!("{other:?}"),
        }
    }
    assert_eq!(cancelled, 1);
    let v = verify_run(&run.record.dir, run.record.digest, &f.spec, None).unwrap();
    assert_eq!(v.plans_rerun as u64, run.drive.steps);
}

// Review finding 1 (`evidence/review/async-depth2-R15.txt`): at depth 2 a
// request can be finishing between calls (cancelled with its step in flight,
// or a stop seen one step late). A shutdown that cancels every live request
// leaves that one to end as decided, and the run is written and verifies.
#[test]
fn a_cancel_shutdown_leaves_a_finishing_request_to_its_end() {
    let f = Fixture::new(false);
    let free = drive(&f, 1, "async-shut-free", reqs());
    let open = |reqs: Vec<Request>| {
        let mut cfg = drive_config(&f, shape(), Mode::Shadow);
        cfg.pipeline_depth = 2;
        let mut d = Driver::open(cfg, &f.spec, f.identity.clone()).unwrap();
        for r in reqs {
            d.submit(r).unwrap();
        }
        d
    };
    let shut = |mut d: Driver, id: u64, why: FinishReason, name: &str| {
        assert!(d.core().is_doomed(id), "request {id} is finishing");
        d.shutdown(ShutdownMode::Cancel).unwrap();
        let ended = d.take_ended();
        assert_eq!(ended.len(), 4, "every request ends once");
        for e in &ended {
            let Outcome::Completed(c) = &e.outcome else {
                panic!("{e:?}")
            };
            if c.id == id {
                assert_eq!(c.reason, why, "request {id}");
            } else {
                assert_eq!(c.reason, FinishReason::Cancelled, "request {}", c.id);
            }
        }
        let dir = Dir::new(name);
        let rec = d.finish(&dir.file("run")).unwrap();
        verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
    };
    // A cancel with its step in flight.
    let mut d = open(reqs());
    while d.stats().ahead_planned < 2 {
        d.step().unwrap();
    }
    assert_eq!(d.core().in_flight_count(), 1);
    d.cancel(3).unwrap();
    shut(d, 3, FinishReason::Cancelled, "async-shut-cancel");
    // A stop seen one step late.
    let mut with_stop = reqs();
    with_stop[0].stop_tokens = vec![free.ended[&1].0[4]];
    let mut d = open(with_stop);
    let mut guard = 0;
    while !d.core().is_doomed(1) {
        d.step().unwrap();
        guard += 1;
        assert!(guard < 100, "no late stop");
    }
    shut(d, 1, FinishReason::Stop, "async-shut-stop");
}

// More requests than may run at once: the scheduler declines to plan ahead
// while a request waits for admission (its admission depends on the step in
// flight) and the run still gives the depth-1 tokens and core log.
#[test]
fn waiting_requests_fall_back_to_depth_one_steps() {
    let f = Fixture::new(false);
    let many: Vec<Request> = workload().into_iter().take(8).collect();
    let one = drive(&f, 1, "async-many-d1", many.clone());
    let two = drive(&f, 2, "async-many-d2", many);
    assert_eq!(one.ended, two.ended);
    assert!(two.run.drive.ahead_declined > 0, "{:?}", two.run.drive);
    let report = compare(
        &read_logs(&one.run.record).core,
        &read_logs(&two.run.record).core,
    )
    .unwrap();
    assert_eq!(report.first_difference, None);
    verify_run(&two.run.record.dir, two.run.record.digest, &f.spec, None).unwrap();
}

// Packet F3-CAPTURE. A configuration the scheduler can never plan a step
// ahead for, asked for two steps in flight, is served one and says why: the
// engine does not capture, the driver never asks for a step ahead, and the
// run is the depth-1 run: the same tokens and reasons, the same events in
// the input log, the same decision log byte for byte, the same core log;
// its replay names the same reason. Before this packet such a run copied
// every page and snapshot each step wrote, logged one declined request for
// a step ahead per step (so its input log was not the depth-1 run's and its
// replay ran at depth 2), and recorded from captures, where the page digest
// check reads nothing.
fn served_one_step(recurrent: bool, config: Config, why: NoAhead, name: &str) {
    let f = Fixture::new(recurrent);
    let spec = match config {
        Config::Lane => EngineSpec {
            draft: Some(DraftLane {
                length: DraftLength::MatchLength,
                source: om_drive::DraftSource::Session,
                efe_beta: None,
            }),
            ..f.spec.clone()
        },
        _ => f.spec.clone(),
    };
    let one = drive_on(&f, &spec, config, 1, &format!("{name}-d1"), reqs());
    let two = drive_on(&f, &spec, config, 2, &format!("{name}-d2"), reqs());
    for (ran, asked) in [(&one, 1), (&two, 2)] {
        assert_eq!(
            ran.served,
            ServedDepth {
                asked,
                depth: 1,
                no_ahead: Some(why)
            },
            "{name}"
        );
        assert!(
            !ran.capture,
            "{name}: no step capture at one step in flight"
        );
        // Review N2: the engine is built for the depth served, not asked
        // (`build_engine`), the draft lane included.
        assert_eq!(ran.pool, 1, "{name}: an engine pool of one ticket");
        assert_eq!(ran.run.drive.ahead_planned, 0, "{name}");
        assert_eq!(ran.run.drive.ahead_declined, 0, "{name}: never asked");
    }
    assert_eq!(one.ended, two.ended, "{name}");
    // The input logs differ only in the engine's measured times, which a
    // step result carries as inputs: the same events, and none asks ahead.
    let (a, b) = (read_logs(&one.run.record), read_logs(&two.run.record));
    let events = |l: &om_sched::InputLog| -> Vec<String> {
        l.receipts()
            .iter()
            .map(|r| match &r.body().event {
                InputEvent::StepResult(x) => format!("StepResult({})", x.plan_id),
                e => format!("{e:?}"),
            })
            .collect()
    };
    assert_eq!(events(&a.inputs), events(&b.inputs), "{name}: input events");
    assert!(
        !b.inputs
            .receipts()
            .iter()
            .any(|r| matches!(r.body().event, InputEvent::RequestStepAhead)),
        "{name}: a request for a step ahead was logged"
    );
    assert_eq!(one.run.decisions, two.run.decisions, "{name}: decision log");
    let report = compare(&a.core, &b.core).unwrap();
    assert_eq!(report.first_difference, None, "{name}");
    let v = verify_run(&two.run.record.dir, two.run.record.digest, &spec, None).unwrap();
    assert_eq!(
        v.served,
        ServedDepth {
            asked: 1,
            depth: 1,
            no_ahead: Some(why)
        },
        "{name}: the replay names the reason"
    );
}

#[test]
fn a_recurrent_model_asked_for_depth_two_is_served_one_and_says_why() {
    served_one_step(true, Config::Plain, NoAhead::RecurrentLayers, "f3-rec");
}

#[test]
fn the_typed_index_asked_for_depth_two_is_served_one_and_says_why() {
    served_one_step(false, Config::Dag, NoAhead::TypedIndex, "f3-dag");
}

#[test]
fn the_draft_lane_asked_for_depth_two_is_served_one_and_says_why() {
    served_one_step(false, Config::Lane, NoAhead::DraftLane, "f3-lane");
}

// The configuration refuses a depth the scheduler cannot hold.
#[test]
fn a_depth_outside_one_and_two_is_refused() {
    let f = Fixture::new(false);
    for depth in [0, 3] {
        let mut cfg = drive_config(&f, shape(), Mode::Shadow);
        cfg.pipeline_depth = depth;
        let e = match Driver::open(cfg, &f.spec, f.identity.clone()) {
            Ok(_) => panic!("depth {depth} opened"),
            Err(e) => e.to_string(),
        };
        assert!(e.contains("pipeline_depth must be 1 or 2"), "{e}");
    }
}
