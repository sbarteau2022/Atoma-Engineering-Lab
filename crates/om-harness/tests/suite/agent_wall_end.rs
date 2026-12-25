//! Packet HAR-WALL-END: plan version 18, whose live policy reads the run
//! control before a model failure closes the run. The wall reached during
//! the last allowed model attempt closes the run `TimeBudget` with its
//! summary turn, as it does on an earlier attempt; a cancel read there
//! closes it `Cancelled`; with time left the run closes `ModelFailed` as
//! before. The same script under a version 17 plan is the run of before,
//! to the byte.
//!
//! Provenance: written in this repository (2026-12-21). No code from other
//! repositories. The failures and replies are a hand-built protocol case
//! (see `agent_kit`) and the clock is the test's; the tool port is
//! `agent_live::FixedTools`, whose answers do not depend on the machine, so
//! a chain head written here is the same on every machine. Every run is a
//! real run of the loop and every replay a real replay.

use super::agent_held::turns;
use super::agent_kit::replays;
use super::agent_kit::*;
use super::agent_live::run_fixed;
use om_harness::agent::sitrep::{self, facts};
use om_harness::ir::harness_loop::{
    EntryKind, InputPoint, LivePolicy, LoopEntryBody, LoopOutcome, LoopPlan, LoopPlanParts,
    ModelFailureKind, ModelReply, SummaryLabel, ToolTarget, TurnPolicy, TurnSource,
    MIN_MODEL_CALL_MILLIS,
};
use om_harness::{LoopLog, LoopRun, ModelError};
use om_ir::digest::Digest32;

const GRACE: u64 = 2_000;

/// The suite's parts as a session with no finish tool under the live
/// policy, three attempts a call; `read_before_end` makes the plan version
/// 18, and without it the same parts are the version 17 plan of before.
fn session(read_before_end: bool) -> LoopPlanParts {
    let mut p = parts();
    p.tools
        .retain(|t| !matches!(t.target, ToolTarget::Finish) && t.offer.name != b"shell");
    p.retry.max_attempts = 3;
    p.policy.prefix_stable = true;
    p.policy.turns = Some(TurnPolicy {
        source: TurnSource::Listed(vec![b"second message".to_vec()]),
        text_yields: true,
        later_tools: Vec::new(),
        no_finish: true,
    });
    p.policy.live = Some(LivePolicy {
        summary_grace_millis: GRACE,
        read_before_end,
    });
    p
}

fn failure(kind: ModelFailureKind) -> Result<ModelReply, ModelError> {
    Err(ModelError::new(kind, "hand-built failure"))
}

fn inputs(run: &LoopRun) -> Vec<(InputPoint, u64)> {
    run.log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            EntryKind::Input {
                point,
                elapsed_millis,
                ..
            } => Some((*point, *elapsed_millis)),
            _ => None,
        })
        .collect()
}

/// The facts verify, and the run replays to the same chain.
fn sound(rig: &mut Rig, plan: &LoopPlan, run: &LoopRun) {
    let f = facts(&run.log, plan, &rig.store).unwrap_or_else(|e| panic!("no facts: {e}"));
    sitrep::verify(&f, &run.log, plan, &rig.store).unwrap();
    replays(rig, plan, run);
    misses_every_file(rig, plan, run);
}

/// The live finding (F-H5): two rate limits, then the third and last
/// attempt times out at the wall. The script, and the clock's readings in
/// order: turn start, before wait 1, after wait 1, before wait 2, after
/// wait 2, and (version 18 only) the reading before the end and the summary
/// turn's start.
fn the_wall_on_the_last_attempt() -> (HandBuilt, Clock) {
    (
        HandBuilt::new(vec![
            failure(ModelFailureKind::RateLimited),
            failure(ModelFailureKind::RateLimited),
            failure(ModelFailureKind::TimedOut),
            Ok(say("here is where I got to")),
        ]),
        Clock::at(&[0, 100, 200, 300, 59_000, 60_700, 60_700]),
    )
}

/// Version 18: the wall reached during the last allowed attempt closes the
/// run `TimeBudget`. The reading before the end is recorded, the failed
/// attempts are the turn's failures, the summary turn is made with the
/// plan's grace, and the run replays to the same chain.
#[test]
fn the_wall_on_the_last_attempt_closes_the_run_at_the_wall_with_its_summary() {
    let pl = plan(session(true));
    assert_eq!(&pl.encode()[12..14], &[18, 0]);
    let (mut model, mut clock) = the_wall_on_the_last_attempt();
    let mut rig = Rig::new("wall-end-last");
    let run = run_fixed(&mut rig, &pl, &mut model, &mut clock);
    assert_eq!(run.outcome, LoopOutcome::TimeBudget);
    assert_eq!(
        run.summary,
        Some((
            SummaryLabel::TimeSummary,
            b"here is where I got to".to_vec()
        ))
    );
    // 60 000 left, 59 800 left: the model-call limit. 1 000 left: 1 000.
    // Then the summary call: the grace.
    assert_eq!(
        model.walls,
        vec![5_000, 5_000, MIN_MODEL_CALL_MILLIS, GRACE]
    );
    assert_eq!(clock.pauses, vec![100, 200]);
    assert_eq!(
        inputs(&run),
        vec![
            (InputPoint::TurnStart, 0),
            (InputPoint::BeforeWait(1), 100),
            (InputPoint::AfterWait(1), 200),
            (InputPoint::BeforeWait(2), 300),
            (InputPoint::AfterWait(2), 59_000),
            (InputPoint::BeforeEnd(3), 60_700),
            (InputPoint::TurnStart, 60_700),
        ]
    );
    let t = turns(&run);
    assert_eq!(t.len(), 2, "the interrupted turn and the summary turn");
    assert_eq!(
        t[0].failures,
        vec![
            ModelFailureKind::RateLimited,
            ModelFailureKind::RateLimited,
            ModelFailureKind::TimedOut
        ]
    );
    assert!(t[0].reply.is_none());
    assert!(t[1].failures.is_empty() && t[1].reply.is_some());
    sound(&mut rig, &pl, &run);
}

/// The same script and clock under the version 17 plan (the opt-out) is
/// the run of before: `ModelFailed(TimedOut)`, no summary turn, no reading
/// before the end. The plan digest and the chain head below are the ones
/// the loop at commit `c6a974b` (before this packet) gave for these parts,
/// this script and this clock, taken by running that build on 2026-12-21:
/// the plan's bytes and the run's chain did not move.
#[test]
fn the_same_script_under_a_version_17_plan_is_the_run_of_before_to_the_byte() {
    let pl = plan(session(false));
    assert_eq!(&pl.encode()[12..14], &[17, 0]);
    let (mut model, mut clock) = the_wall_on_the_last_attempt();
    let mut rig = Rig::new("wall-end-before");
    let run = run_fixed(&mut rig, &pl, &mut model, &mut clock);
    assert_eq!(
        run.outcome,
        LoopOutcome::ModelFailed(ModelFailureKind::TimedOut)
    );
    assert_eq!(run.summary, None);
    assert_eq!(model.walls, vec![5_000, 5_000, MIN_MODEL_CALL_MILLIS]);
    assert_eq!(
        inputs(&run),
        vec![
            (InputPoint::TurnStart, 0),
            (InputPoint::BeforeWait(1), 100),
            (InputPoint::AfterWait(1), 200),
            (InputPoint::BeforeWait(2), 300),
            (InputPoint::AfterWait(2), 59_000),
        ]
    );
    assert_eq!(turns(&run).len(), 1);
    assert_eq!(
        om_harness::sha256(&pl.encode()).to_string(),
        PLAN_17_BEFORE,
        "the version 17 plan's bytes moved"
    );
    assert_eq!(
        run.log.head().to_string(),
        HEAD_17_BEFORE,
        "the version 17 run's chain moved"
    );
    sound(&mut rig, &pl, &run);
}

/// SHA-256 of the version 17 plan of [`session`]`(false)`, as the build at
/// `c6a974b` encoded it.
const PLAN_17_BEFORE: &str = "d0b05a9ab7474ecfc0b748047e5e279382dd456a3a760b654df87e427f03c958";
/// The chain head of [`the_wall_on_the_last_attempt`] under that plan, as
/// the loop at `c6a974b` minted it.
const HEAD_17_BEFORE: &str = "0199b0d4703633223d25cfb9f58b3dfca7824fa2aa547f3c15bfbea850a76eae";

/// Version 18 with time left: the attempts are spent on rate limits and the
/// wall is not reached, so the run closes `ModelFailed(RateLimited)` as
/// before; the reading before the end is recorded and changes nothing.
#[test]
fn spent_attempts_with_time_left_still_close_the_run_model_failed() {
    let pl = plan(session(true));
    let mut model = HandBuilt::new(vec![
        failure(ModelFailureKind::RateLimited),
        failure(ModelFailureKind::RateLimited),
        failure(ModelFailureKind::RateLimited),
    ]);
    // One millisecond short of the wall at the reading before the end.
    let mut clock = Clock::at(&[0, 100, 200, 300, 400, 59_999]);
    let mut rig = Rig::new("wall-end-time-left");
    let run = run_fixed(&mut rig, &pl, &mut model, &mut clock);
    assert_eq!(
        run.outcome,
        LoopOutcome::ModelFailed(ModelFailureKind::RateLimited)
    );
    assert_eq!(run.summary, None);
    assert_eq!(model.requests.len(), 3, "no summary call");
    assert_eq!(
        inputs(&run).last(),
        Some(&(InputPoint::BeforeEnd(3), 59_999))
    );
    assert_eq!(clock.reads, 6);
    let t = turns(&run);
    assert_eq!(t.len(), 1);
    assert_eq!(t[0].failures, vec![ModelFailureKind::RateLimited; 3]);
    sound(&mut rig, &pl, &run);
}

/// Version 18: a failure that is not retryable is read the same way on its
/// first attempt. With the wall passed the run closes `TimeBudget` (the
/// wall exactly reached counts as passed); with a cancel read it closes
/// `Cancelled` and no further call is made; with time left it closes
/// `ModelFailed` with its kind.
#[test]
fn a_failure_that_is_not_retryable_is_read_before_it_closes_the_run() {
    let pl = plan(session(true));

    // The wall, exactly reached.
    let mut model = HandBuilt::new(vec![failure(ModelFailureKind::BadRequest), Ok(say("sum"))]);
    let mut clock = Clock::at(&[0, 60_000]);
    let mut rig = Rig::new("wall-end-bad-request-wall");
    let run = run_fixed(&mut rig, &pl, &mut model, &mut clock);
    assert_eq!(run.outcome, LoopOutcome::TimeBudget);
    assert_eq!(
        run.summary,
        Some((SummaryLabel::TimeSummary, b"sum".to_vec()))
    );
    assert_eq!(
        inputs(&run),
        vec![
            (InputPoint::TurnStart, 0),
            (InputPoint::BeforeEnd(1), 60_000),
            (InputPoint::TurnStart, 60_000),
        ]
    );
    assert_eq!(turns(&run)[0].failures, vec![ModelFailureKind::BadRequest]);
    assert_eq!(clock.pauses, Vec::<u64>::new());
    sound(&mut rig, &pl, &run);

    // A cancel, with time left: read 2 is the reading before the end.
    let mut model = HandBuilt::new(vec![failure(ModelFailureKind::Auth)]);
    let mut clock = Clock::ticking(5);
    clock.cancel_from_read = Some(2);
    let mut rig = Rig::new("wall-end-cancel");
    let run = run_fixed(&mut rig, &pl, &mut model, &mut clock);
    assert_eq!(run.outcome, LoopOutcome::Cancelled);
    assert_eq!(model.requests.len(), 1);
    // The next turn's start is read, and the cancel closes the run there.
    assert_eq!(
        inputs(&run),
        vec![
            (InputPoint::TurnStart, 5),
            (InputPoint::BeforeEnd(1), 10),
            (InputPoint::TurnStart, 15),
        ]
    );
    assert_eq!(turns(&run).len(), 1);
    sound(&mut rig, &pl, &run);

    // A cancel on the last retryable attempt.
    let (mut model, _) = the_wall_on_the_last_attempt();
    let mut clock = Clock::ticking(5);
    clock.cancel_from_read = Some(6);
    let mut rig = Rig::new("wall-end-cancel-last");
    let run = run_fixed(&mut rig, &pl, &mut model, &mut clock);
    assert_eq!(run.outcome, LoopOutcome::Cancelled);
    assert_eq!(model.requests.len(), 3);
    assert_eq!(inputs(&run)[5], (InputPoint::BeforeEnd(3), 30));
    sound(&mut rig, &pl, &run);

    // Time left and no cancel: the failure closes the run.
    let mut model = HandBuilt::new(vec![failure(ModelFailureKind::BadRequest)]);
    let mut clock = Clock::at(&[0, 59_999]);
    let mut rig = Rig::new("wall-end-bad-request-left");
    let run = run_fixed(&mut rig, &pl, &mut model, &mut clock);
    assert_eq!(
        run.outcome,
        LoopOutcome::ModelFailed(ModelFailureKind::BadRequest)
    );
    assert_eq!(
        inputs(&run),
        vec![
            (InputPoint::TurnStart, 0),
            (InputPoint::BeforeEnd(1), 59_999)
        ]
    );
    sound(&mut rig, &pl, &run);
}

/// Version 18: the summary call after the wall is not bound by the run and
/// has no reading before its end. A summary call that fails leaves the run
/// `TimeBudget` with no summary and reads the control no further.
#[test]
fn the_summary_call_has_no_reading_before_its_end() {
    let pl = plan(session(true));
    let mut model = HandBuilt::new(vec![
        failure(ModelFailureKind::BadRequest),
        failure(ModelFailureKind::TimedOut),
    ]);
    let mut clock = Clock::at(&[0, 60_000, 70_000]);
    let mut rig = Rig::new("wall-end-summary");
    let run = run_fixed(&mut rig, &pl, &mut model, &mut clock);
    assert_eq!(run.outcome, LoopOutcome::TimeBudget);
    assert_eq!(model.walls, vec![5_000, GRACE]);
    // The third reading is the summary turn's start; the failed summary
    // call is followed by none.
    assert_eq!(
        inputs(&run),
        vec![
            (InputPoint::TurnStart, 0),
            (InputPoint::BeforeEnd(1), 60_000),
            (InputPoint::TurnStart, 70_000),
        ]
    );
    assert_eq!(clock.reads, 3);
    assert_eq!(run.summary, None);
    sound(&mut rig, &pl, &run);
}

/// Version 18 beside the hook readings: the reading after the model
/// attempt comes first and decides nothing; the reading before the end
/// follows it and is the one acted on.
#[test]
fn the_reading_before_the_end_follows_the_hook_reading_of_the_attempt() {
    let mut p = session(true);
    p.policy.hooks = true;
    let pl = plan(p);
    let mut model = HandBuilt::new(vec![failure(ModelFailureKind::BadRequest), Ok(say("sum"))]);
    let mut clock = Clock::at(&[0, 59_000, 60_000, 60_000, 60_500]);
    let mut rig = Rig::new("wall-end-hooks");
    let run = run_fixed(&mut rig, &pl, &mut model, &mut clock);
    assert_eq!(run.outcome, LoopOutcome::TimeBudget);
    assert_eq!(
        inputs(&run),
        vec![
            (InputPoint::TurnStart, 0),
            (InputPoint::AfterModel(1), 59_000),
            (InputPoint::BeforeEnd(1), 60_000),
            (InputPoint::TurnStart, 60_000),
            (InputPoint::AfterModel(1), 60_500),
        ]
    );
    sound(&mut rig, &pl, &run);
}

/// A reading before the end in the chain of a version 17 plan (the run of
/// before with one such reading written in after its last reading, and the
/// chain rewritten so that it verifies) is refused by the reader of the
/// record, by name: the reading is of version 18 plans only.
#[test]
fn a_reading_before_the_end_under_a_plan_that_does_not_ask_for_it_is_refused() {
    let pl = plan(session(false));
    let (mut model, mut clock) = the_wall_on_the_last_attempt();
    let mut rig = Rig::new("wall-end-refused");
    let run = run_fixed(&mut rig, &pl, &mut model, &mut clock);
    facts(&run.log, &pl, &rig.store).unwrap();

    // The log's frames: a 13-byte header, then for each entry its length,
    // its body and its digest.
    let bytes = run.log.encode();
    let mut bodies = Vec::new();
    let mut at = 13;
    while at < bytes.len() {
        let len = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        bodies.push(LoopEntryBody::decode(&bytes[at + 4..at + 4 + len], 0).unwrap());
        at += 4 + len + 32;
    }
    let last = bodies
        .iter()
        .rposition(|b| matches!(b.kind, EntryKind::Input { .. }))
        .unwrap();
    let mut extra = bodies[last].clone();
    if let EntryKind::Input { point, .. } = &mut extra.kind {
        *point = InputPoint::BeforeEnd(3);
    }
    bodies.insert(last + 1, extra);
    let mut out = bytes[..13].to_vec();
    let mut prev = Digest32::ZERO;
    for (i, body) in bodies.iter_mut().enumerate() {
        body.prev = prev;
        body.seq = i as u64;
        let enc = body.encode();
        prev = om_harness::sha256(&enc);
        out.extend_from_slice(&(enc.len() as u32).to_le_bytes());
        out.extend_from_slice(&enc);
        out.extend_from_slice(&prev.0);
    }
    let forged = LoopLog::decode_verified(&out, prev).unwrap();
    let e = facts(&forged, &pl, &rig.store).unwrap_err().to_string();
    assert!(
        e.contains("a reading before a model failure closes the run under a plan whose live policy does not ask for it"),
        "{e}"
    );
}
