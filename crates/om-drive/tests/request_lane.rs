//! Packet SC-3: a request's lane (class, agent, workflow) through the driver.
//! Mixed lanes are recorded with each submit, a run replays from its input
//! log to the same decisions byte for byte (`verify_run`), and the core does
//! not act on the lane yet: the same workload in one lane makes the same
//! decisions and tokens, and only its input log differs.
//!
//! Provenance: written in this repository (2026-12-19, packet SC-3). Not to be
//! confused with `tests/lane.rs`, the draft lane of packet B1-LANE.

mod common;
use common::*;
use om_drive::verify_run;
use om_regulator::ir::regulator::Mode;
use om_sched::record::InputEvent;
use om_sched::types::{Lane, LaneClass, Request};
use std::num::NonZeroU64;

/// The workload with mixed lanes: every third request background, agents 1
/// to 3 of workflow 77, and some with no agent or no workflow.
fn mixed() -> Vec<Request> {
    workload()
        .into_iter()
        .map(|mut r| {
            r.lane = Lane {
                class: if r.id % 3 == 0 {
                    LaneClass::BACKGROUND
                } else if r.id % 5 == 0 {
                    LaneClass::from_rank(6).unwrap()
                } else {
                    LaneClass::INTERACTIVE
                },
                agent: NonZeroU64::new(r.id % 4),
                workflow: if r.id % 2 == 0 {
                    NonZeroU64::new(77)
                } else {
                    None
                },
            };
            r
        })
        .collect()
}

fn submitted_lanes(inputs: &om_sched::InputLog) -> Vec<(u64, Lane)> {
    inputs
        .receipts()
        .iter()
        .filter_map(|r| match &r.body().event {
            InputEvent::Submit(q) | InputEvent::SubmitTyped { request: q, .. } => {
                Some((q.id, q.lane))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn mixed_lanes_are_recorded_and_a_run_replays_to_the_same_decisions() {
    let f = Fixture::new(false);
    let a = run_requests(&f, Shape::small(), Mode::Shadow, "sc3-mixed-a", mixed());
    let b = run_requests(&f, Shape::small(), Mode::Shadow, "sc3-mixed-b", mixed());
    // Each run replays from its own input log: `verify_run` feeds the logged
    // inputs, lanes included, through a fresh pipeline and requires the
    // decision log it makes to equal the one on disk byte for byte. (Two live
    // runs' input logs are not compared: a step result carries the engine's
    // measured times.)
    for run in [&a, &b] {
        let v = verify_run(&run.record.dir, run.record.digest, &f.spec, None).unwrap();
        assert_eq!(v.plans_rerun as u64, run.steps);
        assert_eq!(v.inputs as u64, run.record.manifest.counts.inputs);
    }
    assert_eq!(a.decisions, b.decisions, "the same lanes decide the same");
    assert_eq!(tokens_of(&a.ended), tokens_of(&b.ended));
    // Every submit carries the lane it was sent in, read back from the file
    // against the head the manifest binds.
    let logs = read_logs(&a.record);
    let want: Vec<(u64, Lane)> = mixed().iter().map(|r| (r.id, r.lane)).collect();
    assert_eq!(submitted_lanes(&logs.inputs), want);
    assert!(want.iter().any(|(_, l)| l.class == LaneClass::BACKGROUND));
    assert!(want.iter().any(|(_, l)| l.class.rank() == 6));
    assert!(want.iter().any(|(_, l)| l.agent.is_none()));
}

#[test]
fn the_core_does_not_act_on_the_lane_yet() {
    let f = Fixture::new(false);
    let mixed_run = run_requests(&f, Shape::small(), Mode::Shadow, "sc3-act-a", mixed());
    let plain = run_requests(&f, Shape::small(), Mode::Shadow, "sc3-act-b", workload());
    // The lane is in the input receipts, so the input logs differ ...
    assert_ne!(mixed_run.inputs, plain.inputs);
    // ... and nothing the core decided or produced does. When packets SC-1
    // and SC-2 read the lane, this half is what they change on purpose.
    assert_eq!(mixed_run.decisions, plain.decisions);
    assert_eq!(tokens_of(&mixed_run.ended), tokens_of(&plain.ended));
    assert_eq!(mixed_run.steps, plain.steps);
}
