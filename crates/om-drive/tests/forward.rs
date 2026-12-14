//! The forward-pass decision in the run record: the option count, both
//! answers, and the check that `verify_run` refuses an altered one.

mod common;
use common::*;
use om_drive::policy::{classify_forward, option_set_digest, ForwardClass};
use om_drive::record::{ForwardLog, ForwardRecord};
use om_drive::run::FILE_FORWARD;
use om_drive::verify_run;
use om_ir::harness::Digest32;
use om_ir::regulator::{Mode, PlanAction};
use om_ir::HoleId;
use om_sched::record::InputEvent;
use std::fs;

fn shadow(name: &str) -> (Fixture, Run) {
    let f = Fixture::new(false);
    let run = run_requests(
        &f,
        Shape::small(),
        Mode::Shadow,
        name,
        workload().into_iter().take(3).collect(),
    );
    (f, run)
}

fn log_of(run: &Run) -> ForwardLog {
    let bytes = fs::read(run.record.dir.join(FILE_FORWARD)).unwrap();
    ForwardLog::decode_verified(&bytes, run.record.manifest.heads.forward).unwrap()
}

fn sequences_logged(run: &Run) -> usize {
    let inputs = fs::read(run.record.dir.join(om_drive::run::FILE_INPUTS)).unwrap();
    let log =
        om_sched::InputLog::decode_verified(&inputs, run.record.manifest.heads.input).unwrap();
    log.receipts()
        .iter()
        .map(|r| match &r.body().event {
            InputEvent::StepResult(s) => s.seqs.len(),
            _ => 0,
        })
        .sum()
}

fn draft(draft_len: u8) -> PlanAction {
    PlanAction::Speculate {
        draft_len,
        lanes: 0,
    }
}

#[test]
fn the_option_set_digest_is_independent_of_order() {
    let a = [draft(0), draft(4), draft(2)];
    let b = [draft(2), draft(0), draft(4)];
    assert_eq!(option_set_digest(&a), option_set_digest(&b));
    assert_ne!(
        option_set_digest(&a),
        option_set_digest(&[draft(0), draft(4)])
    );
}

#[test]
fn one_option_is_recorded_by_count_and_is_not_a_choice() {
    let class = classify_forward(Mode::Shadow, &[draft(0)]).unwrap();
    let ForwardClass::NoChoice { count, .. } = class else {
        panic!("one option was treated as a choice: {class:?}");
    };
    assert_eq!(count, 1);
}

#[test]
fn acting_on_a_speculation_option_is_refused() {
    let err = classify_forward(Mode::Acting, &[draft(0), draft(3)])
        .unwrap_err()
        .to_string();
    assert!(err.contains("acting"), "{err}");
    assert!(
        !err.contains("draft_len"),
        "the refusal names an option to run: {err}"
    );
    // A run in Acting still finishes: with the shipped registry there is no
    // option to act on, and none is executed.
    let f = Fixture::new(false);
    let run = run_requests(
        &f,
        Shape::small(),
        Mode::Acting,
        "forward-acting",
        workload().into_iter().take(2).collect(),
    );
    let v = verify_run(&run.record.dir, run.record.digest, &f.spec).unwrap();
    assert_eq!(v.plans_rerun as u64, run.steps);
    let log = log_of(&run);
    assert_eq!(log.mode(), Mode::Acting);
    assert!(log.records().iter().all(|r| r.taken_answer.is_none()));
}

#[test]
fn off_records_no_decision_and_says_off() {
    let f = Fixture::new(false);
    let run = run_requests(
        &f,
        Shape::small(),
        Mode::Off,
        "forward-off",
        workload().into_iter().take(2).collect(),
    );
    assert_eq!(run.record.manifest.regulator_mode, Mode::Off);
    let log = log_of(&run);
    assert_eq!(log.mode(), Mode::Off);
    assert!(log.is_empty(), "off wrote {} decisions", log.len());
    assert_eq!(run.record.manifest.counts.forward_records, 0);
    verify_run(&run.record.dir, run.record.digest, &f.spec).unwrap();
}

#[test]
fn a_shadow_run_stores_the_option_count_and_does_not_pretend_a_choice() {
    let (f, run) = shadow("forward-count");
    let log = log_of(&run);
    assert_eq!(log.mode(), Mode::Shadow);
    let recs = log.records();
    assert_eq!(recs.len(), sequences_logged(&run));
    assert!(!recs.is_empty());
    // The shipped registry's two oracle rows do not cover embed, so the
    // enumerator refuses the default step. The count is 0, not a pretended 1,
    // and neither answer is an index.
    for r in &recs {
        assert!(!r.enumerated, "{r:?}");
        assert_eq!(r.option_count, 0, "{r:?}");
        assert_eq!(r.option_digest, Digest32::ZERO, "{r:?}");
        assert!(r.regulator_answer.is_none(), "{r:?}");
        assert!(r.taken_answer.is_none(), "{r:?}");
        assert_eq!(r.hole, Some(HoleId::Kernel01), "{r:?}");
    }
    verify_run(&run.record.dir, run.record.digest, &f.spec).unwrap();
}

fn forged(f: &Fixture, run: &Run, edit: impl FnOnce(&mut ForwardRecord)) -> String {
    let log = log_of(run);
    let mut recs = log.records();
    edit(&mut recs[0]);
    let forged = ForwardLog::from_records(log.mode(), recs);
    let scratch = Dir::new("forward-forge");
    let work = scratch.file("run");
    fs::create_dir_all(&work).unwrap();
    for name in [
        om_drive::run::FILE_INPUTS,
        om_drive::run::FILE_DECISIONS,
        om_drive::run::FILE_CORE,
        om_drive::run::FILE_REGULATOR,
        FILE_FORWARD,
        om_drive::run::FILE_MANIFEST,
    ] {
        fs::copy(run.record.dir.join(name), work.join(name)).unwrap();
    }
    fs::write(work.join(FILE_FORWARD), forged.encode()).unwrap();
    let mut manifest = run.record.manifest;
    manifest.heads.forward = forged.head();
    fs::write(work.join(om_drive::run::FILE_MANIFEST), manifest.encode()).unwrap();
    verify_run(&work, manifest.digest(), &f.spec)
        .unwrap_err()
        .to_string()
}

#[test]
fn verify_run_refuses_an_altered_option_digest() {
    let (f, run) = shadow("forward-digest");
    let err = forged(&f, &run, |r| r.option_digest = Digest32([9; 32]));
    assert!(
        err.contains(FILE_FORWARD) && err.contains("option digest"),
        "{err}"
    );
}

#[test]
fn verify_run_refuses_an_altered_regulator_answer() {
    let (f, run) = shadow("forward-regulator");
    let err = forged(&f, &run, |r| r.regulator_answer = Some(0));
    assert!(
        err.contains(FILE_FORWARD) && err.contains("regulator answer"),
        "{err}"
    );
}

#[test]
fn verify_run_refuses_an_altered_taken_answer() {
    let (f, run) = shadow("forward-taken");
    let err = forged(&f, &run, |r| r.taken_answer = Some(0));
    assert!(
        err.contains(FILE_FORWARD) && err.contains("taken answer"),
        "{err}"
    );
}
