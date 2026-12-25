//! The checker after `finish` (packet PH-2, ONE_MIND.md §8.4.8; contract C19,
//! C41). A plan that names no verifier keeps today's stop. A plan that names
//! one makes `finish` a request: a failing check is shown to the model, is
//! not `Disposition::Finished`, and the loop continues; replay of that run
//! is the same bytes.
//!
//! Provenance: packet PH-2. The replies are a hand-built protocol case (see
//! `agent_kit`). The verifier answers are typed values written in the test.

use super::agent_kit::*;
use om_harness::ir::harness_loop::{Disposition, FinishVerifier, LoopOutcome};
use om_harness::{
    replay_loop, run_loop, run_loop_verified, sha256, EnginePort, VerifierPort, VerifyAnswer,
};
use om_ir::OmError;
use std::collections::VecDeque;

struct Scripted {
    answers: VecDeque<VerifyAnswer>,
}

impl VerifierPort for Scripted {
    fn verify(&mut self, name: &[u8], _summary: &[u8]) -> Result<VerifyAnswer, OmError> {
        assert_eq!(name, b"engineering_verify");
        self.answers
            .pop_front()
            .ok_or_else(|| OmError::Refused("the scripted verifier was asked again".to_string()))
    }
}

fn verified_plan() -> om_harness::ir::harness_loop::LoopPlan {
    let mut p = parts();
    p.verifier = Some(FinishVerifier {
        name: b"engineering_verify".to_vec(),
    });
    plan(p)
}

#[test]
fn a_plan_without_a_verifier_stays_version_1() {
    let bytes = plan(parts()).encode();
    assert_eq!(&bytes[12..14], &[1, 0]);
}

#[test]
fn a_failing_finish_continues_is_receipted_and_replays() {
    let findings = b"box_overlap: pump|header".to_vec();
    let pass = b"verifier-pass".to_vec();
    let mut rig = Rig::new("ph2-finish");
    let plan = verified_plan();
    assert_eq!(&plan.encode()[12..14], &[3, 0]);
    let mut model = HandBuilt::replies(vec![
        calling(vec![finish("c1", "not yet")]),
        calling(vec![finish("c2", "done")]),
    ]);
    let mut clock = Clock::ticking(10);
    let mut tools = EnginePort::new(&rig.engine);
    let mut verifier = Scripted {
        answers: VecDeque::from([
            VerifyAnswer::Fail(findings.clone()),
            VerifyAnswer::Pass(pass.clone()),
        ]),
    };
    let run = run_loop_verified(
        &plan,
        &mut model,
        &mut tools,
        &mut clock,
        &mut rig.store,
        &mut verifier,
    )
    .unwrap();
    assert_eq!(run.outcome, LoopOutcome::Finished);
    assert_eq!(run.turns, 2);
    assert_eq!(model.shown("c1"), "box_overlap: pump|header");
    let t0 = &turns_of(&run)[0].calls[0].disposition;
    let Disposition::FinishRefused { findings: digest } = t0 else {
        panic!("a failing finish was accepted: {t0:?}");
    };
    assert_eq!(*digest, sha256(&findings));
    assert!(!matches!(t0, Disposition::Finished { .. }));
    let t1 = &turns_of(&run)[1].calls[0].disposition;
    let Disposition::Finished {
        summary,
        pass: Some(pass_digest),
    } = t1
    else {
        panic!("a passing finish did not end as Finished: {t1:?}");
    };
    assert_eq!(*summary, sha256(b"done"));
    assert_eq!(*pass_digest, sha256(&pass));

    let again = replay_loop(&plan, &run.log, &rig.store).unwrap();
    misses_every_file(&rig, &plan, &run);
    assert_eq!(again.log.encode(), run.log.encode());
    assert_eq!(again.outcome, run.outcome);
}

#[test]
fn a_verified_plan_does_not_open_without_the_port() {
    let mut rig = Rig::new("ph2-no-port");
    let plan = verified_plan();
    let mut model = HandBuilt::replies(vec![calling(vec![finish("c1", "x")])]);
    let mut clock = Clock::ticking(10);
    let mut tools = EnginePort::new(&rig.engine);
    let err = run_loop(&plan, &mut model, &mut tools, &mut clock, &mut rig.store).unwrap_err();
    assert!(err.to_string().contains("no verifier port"), "{err}");
}

fn turns_of(run: &om_harness::LoopRun) -> Vec<&om_harness::ir::harness_loop::TurnBody> {
    run.log
        .entries()
        .iter()
        .filter_map(|e| match &e.body().kind {
            om_harness::ir::harness_loop::EntryKind::Turn(t) => Some(t),
            _ => None,
        })
        .collect()
}
