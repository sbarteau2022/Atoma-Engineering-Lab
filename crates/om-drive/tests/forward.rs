//! The forward-pass decision in the run record: option classes, probe
//! and model-facts refusals with their causes, prefill separation, the
//! `H-KERNEL-01` status on `Registry::shipped()`, and the check that
//! `verify_run` / `verify_run_with` refuses each altered field.
//!
//! Provenance: written in this repository (first added in commit 75fa154,
//! 2026-12-14, "P7-03: record the forward-pass option set beside the default,
//! in Shadow").

mod common;
use common::*;
use om_drive::policy::{classify_forward, option_set_digest, ForwardClass};
use om_drive::record::{
    ForwardLog, ForwardRecord, ForwardRecordClass, CAUSE_TOO_LONG, FORWARD_MAGIC, MAX_CAUSE_BYTES,
};
use om_drive::run::{
    run_with_env, verify_run_with, EnvRun, ForwardEnv, FILE_CORE, FILE_DECISIONS, FILE_FORWARD,
    FILE_INPUTS, FILE_MANIFEST, FILE_REGULATOR,
};
use om_drive::{verify_run, DriveConfig};
use om_engine_ir::fact::Fact;
use om_engine_ir::ids::Phase;
use om_engine_ir::model::Dtype;
use om_engine_ir::substrate::Backend;
use om_intel::kernels::{needs, Machine, Registry};
use om_intel::resolve::Purpose;
use om_intel::speculation::{speculation_options, Candidate, Pass, Refusal};
use om_ir::digest::Digest32;
use om_ir::{HoleId, OmError};
use om_regulator::ir::regulator::{Mode, PlanAction, VictimRule};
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

fn log_of_dir(dir: &std::path::Path, head: Digest32) -> ForwardLog {
    let bytes = fs::read(dir.join(FILE_FORWARD)).unwrap();
    ForwardLog::decode_verified(&bytes, head).unwrap()
}

fn sequences_logged(run: &Run) -> usize {
    let inputs = fs::read(run.record.dir.join(FILE_INPUTS)).unwrap();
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

fn expected_shipped_hole() -> Option<HoleId> {
    match om_engine_sys::describe_accelerator() {
        Ok(_) => Some(HoleId::Kernel01),
        Err(OmError::Hole { id, .. }) => Some(id),
        Err(_) => None,
    }
}

fn shipped_env_no_accel() -> ForwardEnv {
    let mut env = ForwardEnv::shipped().expect("shipped ForwardEnv");
    // Platform reported no device ("none"), distinct from H-ACCEL-01 ("not looked"),
    // so enumeration reaches `needs` and `speculation_options` on `Registry::shipped()`.
    env.accelerator = Ok(None);
    env
}

fn run_env(
    f: &Fixture,
    shape: Shape,
    mode: Mode,
    name: &str,
    reqs: Vec<om_sched::types::Request>,
    env: &ForwardEnv,
) -> (Dir, EnvRun) {
    let dir = Dir::new(name);
    let run = run_with_env(
        drive_config(f, shape, mode),
        &f.spec,
        f.identity.clone(),
        reqs,
        env,
        &dir.file("run"),
    )
    .unwrap();
    (dir, run)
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
    let class = classify_forward(Mode::Shadow, Backend::Reference, &[draft(0)]).unwrap();
    let ForwardClass::NoChoice { count, .. } = class else {
        panic!("one option was treated as a choice: {class:?}");
    };
    assert_eq!(count, 1);
}

#[test]
fn acting_on_a_speculation_option_is_refused_where_the_executor_has_no_proof() {
    // The reference executor verifies drafts row by row and rolls back
    // bitwise, so a draft length up to 16 is lossless there by construction
    // and Acting may ask. MLX has no such proof: the same choice is refused.
    let class = classify_forward(Mode::Acting, Backend::Reference, &[draft(0), draft(3)]).unwrap();
    assert!(
        matches!(class, ForwardClass::Ask { count: 2, .. }),
        "reference acting on lossless drafts must ask: {class:?}"
    );
    let err = classify_forward(Mode::Acting, Backend::Mlx, &[draft(0), draft(3)])
        .unwrap_err()
        .to_string();
    assert!(err.contains("acting"), "{err}");
    assert!(
        err.contains("option=1") && err.contains("field=draft") && err.contains("U-1/G-INF-3"),
        "the refusal names the option, its field and the hole: {err}"
    );
    assert!(
        !err.contains("draft_len"),
        "the refusal names an action to run: {err}"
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
    let v = verify_run(&run.record.dir, run.record.digest, &f.spec, None).unwrap();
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
    verify_run(&run.record.dir, run.record.digest, &f.spec, None).unwrap();
}

#[test]
fn a_shadow_run_stores_the_option_count_and_does_not_pretend_a_choice() {
    let (f, run) = shadow("forward-count");
    let log = log_of(&run);
    assert_eq!(log.mode(), Mode::Shadow);
    let recs = log.records();
    assert_eq!(recs.len(), sequences_logged(&run));
    assert!(!recs.is_empty());
    let l = read_logs(&run.record);
    let step_phases: Vec<Phase> = l
        .core
        .entries()
        .iter()
        .filter_map(|e| match e {
            om_core::Entry::Step(s) => Some(s.body().phase),
            _ => None,
        })
        .collect();
    assert_eq!(recs.len(), step_phases.len());
    let expected_hole = expected_shipped_hole();
    let mut prefill_seen = 0usize;
    let mut decode_seen = 0usize;
    for (r, phase) in recs.iter().zip(step_phases) {
        assert!(!r.enumerated, "{r:?}");
        assert_eq!(r.option_count, 0, "{r:?}");
        assert_eq!(r.option_digest, Digest32::ZERO, "{r:?}");
        assert!(r.regulator_answer.is_none(), "{r:?}");
        assert!(r.taken_answer.is_none(), "{r:?}");
        match phase {
            Phase::PrefillChunk => {
                prefill_seen += 1;
                assert_eq!(r.class, ForwardRecordClass::Prefill, "{r:?}");
                assert!(r.hole.is_none(), "{r:?}");
                assert!(r.cause.is_none(), "{r:?}");
            }
            Phase::Decode => {
                decode_seen += 1;
                assert_eq!(r.class, ForwardRecordClass::Refused, "{r:?}");
                assert_eq!(r.hole, expected_hole, "{r:?}");
                assert!(r.cause.as_ref().is_some_and(|c| !c.is_empty()), "{r:?}");
            }
            Phase::Verify => panic!("unexpected verify phase in oracle run"),
        }
    }
    assert!(prefill_seen > 0 && decode_seen > 0);
    verify_run(&run.record.dir, run.record.digest, &f.spec, None).unwrap();
}

#[test]
fn seventeen_options_are_classified_and_recorded_as_too_many_to_ask() {
    let actions: Vec<PlanAction> = (0..=16u8).map(draft).collect();
    let class = classify_forward(Mode::Shadow, Backend::Reference, &actions).unwrap();
    let ForwardClass::TooManyToAsk { count, digest } = class else {
        panic!("17 options must be TooManyToAsk, not NoChoice: {class:?}");
    };
    assert_eq!(count, 17);
    assert_ne!(digest, Digest32::ZERO);

    // Acting on 17 options: lossless on the reference executor but too many
    // to ask; refused on MLX, which has no proof for any non-default draft.
    let class = classify_forward(Mode::Acting, Backend::Reference, &actions).unwrap();
    assert!(
        matches!(class, ForwardClass::TooManyToAsk { count: 17, .. }),
        "{class:?}"
    );
    let err = classify_forward(Mode::Acting, Backend::Mlx, &actions)
        .unwrap_err()
        .to_string();
    assert!(err.contains("acting"), "{err}");

    // The log format preserves TooManyToAsk with its count and digest and
    // absent answers / hole / cause (policy::tests covers speculation_choice
    // directly with a live Regulator).
    let rec = ForwardRecord {
        plan_id: 1,
        seq_id: 1,
        class: ForwardRecordClass::TooManyToAsk,
        enumerated: true,
        option_count: count,
        option_digest: digest,
        regulator_answer: None,
        taken_answer: None,
        hole: None,
        cause: None,
    };
    let log = ForwardLog::from_records(Mode::Shadow, vec![rec.clone()]).unwrap();
    let decoded = ForwardLog::decode_verified(&log.encode(), log.head()).unwrap();
    assert_eq!(decoded.records(), vec![rec]);
}

#[test]
fn probe_and_model_facts_failures_go_into_the_record_with_their_cause() {
    let f = Fixture::new(false);
    // max_new=3: 1 prefill step (emits token 1) + 2 decode steps.
    let reqs = vec![request(1, prompt(1, 5), 3)];
    let base = shipped_env_no_accel();
    assert!(
        base.substrate.is_ok(),
        "describe() must succeed to isolate downstream failures: {:?}",
        base.substrate
    );

    // 1. Failure of `describe` goes into the record with its cause.
    let mut bad_sub = base.clone();
    bad_sub.substrate = Err(OmError::Refused("substrate probe unavailable".into()));
    let (_d1, r1) = run_env(
        &f,
        Shape::small(),
        Mode::Shadow,
        "forward-bad-sub",
        reqs.clone(),
        &bad_sub,
    );
    let recs1 = log_of_dir(&r1.record.dir, r1.record.manifest.heads.forward).records();
    let dec1: Vec<_> = recs1
        .iter()
        .filter(|r| r.class == ForwardRecordClass::Refused)
        .collect();
    assert_eq!(dec1.len(), 2);
    for r in dec1 {
        assert!(!r.enumerated);
        assert_eq!(r.option_count, 0);
        assert_eq!(r.hole, None);
        assert!(
            r.cause
                .as_deref()
                .is_some_and(|c| c.contains("substrate probe unavailable")),
            "{r:?}"
        );
    }
    verify_run_with(&r1.record.dir, r1.record.digest, &f.spec, &bad_sub).unwrap();

    // 2. Accelerator probe "not looked" (H-ACCEL-01) is NOT recorded as "none":
    // it goes into the record with H-ACCEL-01 and its cause.
    let mut not_looked = base.clone();
    not_looked.accelerator = Err(OmError::hole(HoleId::Accel01));
    let (_d2, r2) = run_env(
        &f,
        Shape::small(),
        Mode::Shadow,
        "forward-not-looked",
        reqs.clone(),
        &not_looked,
    );
    let recs2 = log_of_dir(&r2.record.dir, r2.record.manifest.heads.forward).records();
    let dec2: Vec<_> = recs2
        .iter()
        .filter(|r| r.class == ForwardRecordClass::Refused)
        .collect();
    assert_eq!(dec2.len(), 2);
    for r in dec2 {
        assert_eq!(r.hole, Some(HoleId::Accel01));
        assert!(
            r.cause.as_deref().is_some_and(|c| c.contains("H-ACCEL-01")),
            "{r:?}"
        );
    }
    verify_run_with(&r2.record.dir, r2.record.digest, &f.spec, &not_looked).unwrap();

    // 3. Failure of `model_facts` on a real model with dtype=None (Identity
    // marks checkpoint_dtype NotApplicable) goes into the record with its cause.
    let dir_no_dtype = Dir::new("forward-no-dtype");
    let mut inputs_no_dtype = Inputs::new(&dir_no_dtype);
    inputs_no_dtype.model = dense_model();
    inputs_no_dtype.model.dtype = None;
    inputs_no_dtype.elements.state = Fact::NotApplicable;
    let id_no_dtype = inputs_no_dtype.attach().unwrap();
    let spec_no_dtype = om_drive::EngineSpec {
        model: inputs_no_dtype.model.clone(),
        kv_dtype: Dtype::F32,
        executor: om_drive::Executor::Reference,
        kernels: None,
        draft: None,
    };
    let env_derive_needs = shipped_env_no_accel();
    let run_dir = Dir::new("forward-no-dtype-run");
    let r3 = run_with_env(
        DriveConfig {
            sched: om_sched::types::SchedulerConfig {
                prompt_end_states: false,
                piece_tokens: None,
                resume_value: false,
                byte_budget: None,
                page_tokens: 4,
                page_count: 24,
                snapshot_count: 0,
                vocab_size: 260,
                has_recurrent: false,
                mode: om_sched::determinism::Mode::Deterministic,
                max_running: 3,
                max_seqs_per_step: 3,
                token_budget: 16,
                prefill_chunk: 8,
                prefix_cache: true,
                max_waiting: 64,
                spill_snapshots: false,
                prefix_index: om_sched::PrefixIndex::Pages,
                checkpoint_stride: None,
            },
            regulator: om_drive::regulator_policy(
                Mode::Shadow,
                3,
                om_drive::unit_weights().unwrap(),
            )
            .unwrap(),
            ms_per_tick: 10,
            pipeline_depth: 1,
            length_history: om_drive::LengthHistory::Withheld,
            sched_policy: om_drive::SchedPolicy::FcfsLazyLru,
            step_cost: om_drive::StepCost::Reported,
            width_seeds: None,
            activation: None,
        },
        &spec_no_dtype,
        id_no_dtype,
        reqs.clone(),
        &env_derive_needs,
        &run_dir.file("run"),
    )
    .unwrap();
    let recs3 = log_of_dir(&r3.record.dir, r3.record.manifest.heads.forward).records();
    let dec3: Vec<_> = recs3
        .iter()
        .filter(|r| r.class == ForwardRecordClass::Refused)
        .collect();
    assert_eq!(dec3.len(), 2);
    for r in dec3 {
        assert_eq!(r.hole, None);
        assert!(
            r.cause
                .as_deref()
                .is_some_and(|c| c.contains("not applicable")),
            "{r:?}"
        );
    }
    verify_run_with(
        &r3.record.dir,
        r3.record.digest,
        &spec_no_dtype,
        &env_derive_needs,
    )
    .unwrap();

    // 4. Needs failure (PositionNotStated -> H-DISCOVER-01) goes into the record with its cause.
    let mut bad_needs = base.clone();
    let mut unstated_model = f.spec.model.facts();
    unstated_model.layers[0].position = Fact::Unknown;
    let needs_err = needs(&unstated_model).unwrap_err();
    bad_needs.needs = Some(Err((needs_err.hole(), needs_err.to_string())));
    let (_d4, r4) = run_env(
        &f,
        Shape::small(),
        Mode::Shadow,
        "forward-bad-needs",
        reqs.clone(),
        &bad_needs,
    );
    let recs4 = log_of_dir(&r4.record.dir, r4.record.manifest.heads.forward).records();
    let dec4: Vec<_> = recs4
        .iter()
        .filter(|r| r.class == ForwardRecordClass::Refused)
        .collect();
    assert_eq!(dec4.len(), 2);
    for r in dec4 {
        assert_eq!(r.hole, Some(HoleId::Discover01));
        assert!(
            r.cause
                .as_deref()
                .is_some_and(|c| c.contains("H-DISCOVER-01")),
            "{r:?}"
        );
    }
    verify_run_with(&r4.record.dir, r4.record.digest, &f.spec, &bad_needs).unwrap();

    // 5. With probes Ok and Registry::shipped(), speculation_options refuses
    // with H-KERNEL-01 and its real cause.
    let (_d5, r5) = run_env(
        &f,
        Shape::small(),
        Mode::Shadow,
        "forward-shipped-kernel01",
        reqs,
        &base,
    );
    let recs5 = log_of_dir(&r5.record.dir, r5.record.manifest.heads.forward).records();
    let dec5: Vec<_> = recs5
        .iter()
        .filter(|r| r.class == ForwardRecordClass::Refused)
        .collect();
    assert_eq!(dec5.len(), 2);
    for r in dec5 {
        assert_eq!(r.hole, Some(HoleId::Kernel01));
        assert!(
            r.cause
                .as_deref()
                .is_some_and(|c| c.contains("H-KERNEL-01")),
            "{r:?}"
        );
    }
    verify_run_with(&r5.record.dir, r5.record.digest, &f.spec, &base).unwrap();
}

#[test]
fn prefill_steps_are_not_enumerated_as_decode_steps() {
    // Prompt of 9 tokens with prefill_chunk = 8 yields two prefill chunks
    // (8 tokens, then 1 token, which emits token 1) followed by 2 decode
    // steps (max_new = 3). Even the 1-token final prefill chunk must NOT be
    // enumerated as a decode step; decode steps reach the enumerator and
    // record H-KERNEL-01 on Registry::shipped().
    let f = Fixture::new(false);
    let env = shipped_env_no_accel();
    let reqs = vec![request(1, prompt(7, 9), 3)];
    let (_dir, run) = run_env(
        &f,
        Shape::small(),
        Mode::Shadow,
        "forward-prefill",
        reqs,
        &env,
    );
    let log = log_of_dir(&run.record.dir, run.record.manifest.heads.forward);
    let recs = log.records();
    let l = read_logs(&run.record);
    let phases: Vec<(Phase, usize)> = l
        .core
        .entries()
        .iter()
        .filter_map(|e| match e {
            om_core::Entry::Step(s) => Some((s.body().phase, s.body().input_tokens.len())),
            _ => None,
        })
        .collect();
    assert_eq!(
        phases,
        vec![
            (Phase::PrefillChunk, 8),
            (Phase::PrefillChunk, 1),
            (Phase::Decode, 1),
            (Phase::Decode, 1),
        ]
    );
    assert_eq!(recs.len(), 4);
    for r in &recs[..2] {
        assert_eq!(r.class, ForwardRecordClass::Prefill, "{r:?}");
        assert!(!r.enumerated, "{r:?}");
        assert_eq!(r.option_count, 0, "{r:?}");
        assert_eq!(r.option_digest, Digest32::ZERO, "{r:?}");
        assert!(r.regulator_answer.is_none(), "{r:?}");
        assert!(r.taken_answer.is_none(), "{r:?}");
        assert!(r.hole.is_none(), "{r:?}");
        assert!(r.cause.is_none(), "{r:?}");
    }
    for r in &recs[2..] {
        assert_eq!(r.class, ForwardRecordClass::Refused, "{r:?}");
        assert!(!r.enumerated, "{r:?}");
        assert_eq!(r.hole, Some(HoleId::Kernel01), "{r:?}");
        assert!(
            r.cause
                .as_deref()
                .is_some_and(|c| c.contains("H-KERNEL-01")),
            "{r:?}"
        );
    }
    verify_run_with(&run.record.dir, run.record.digest, &f.spec, &env).unwrap();
}

#[test]
fn shipped_registry_blocks_verify_consultation_on_h_kernel_01_and_off_equals_shadow_bit_for_bit() {
    // 1. Directly query Registry::shipped() (the real registered kernels in
    // native/): no registered kernel covers Phase::Verify or all model
    // operations today (H-KERNEL-01), so speculation_options cannot offer >= 2
    // verify options and a full driver run reaching multi-option regulator
    // consultation is blocked on H-KERNEL-01 rather than faked.
    let f = Fixture::new(false);
    let registry = Registry::shipped().unwrap();
    let substrate = om_engine_sys::describe().unwrap();
    let model_needs = needs(&f.spec.model.facts()).unwrap();
    let candidates: Vec<Candidate> = (1..=16u8)
        .map(|draft_len| Candidate {
            draft_len,
            lanes: 0,
        })
        .collect();
    let err = speculation_options(
        &registry,
        &Machine {
            substrate: &substrate,
            accelerator: None,
        },
        &model_needs,
        &Pass {
            purpose: Purpose::Verify,
            context_tokens: 10,
            other_rows: 0,
            other_context_tokens: 0,
        },
        &candidates,
    )
    .unwrap_err();
    assert!(matches!(err, Refusal::CannotStep(_)), "{err:?}");
    assert_eq!(err.hole(), Some(HoleId::Kernel01), "{err}");

    // 2. Through a full multi-request driver run on Registry::shipped(),
    // Off and Shadow produce the exact same executed plans, decision logs,
    // engine answers, and completions bit for bit, and replay cleanly.
    let env = shipped_env_no_accel();
    let reqs = vec![
        request(1, prompt(11, 10), 4),
        request(2, prompt(22, 6), 3),
        request(3, prompt(33, 5), 2),
    ];
    let (_d_off, off) = run_env(
        &f,
        Shape::small(),
        Mode::Off,
        "forward-shipped-off",
        reqs.clone(),
        &env,
    );
    let (_d_sh, shadow) = run_env(
        &f,
        Shape::small(),
        Mode::Shadow,
        "forward-shipped-shadow",
        reqs,
        &env,
    );

    assert!(!off.executed_plans.is_empty());
    assert_eq!(off.executed_plans, shadow.executed_plans);
    assert_eq!(
        fs::read(off.record.dir.join(FILE_DECISIONS)).unwrap(),
        fs::read(shadow.record.dir.join(FILE_DECISIONS)).unwrap(),
    );
    let engine_answers = |dir: &std::path::Path,
                          head: Digest32|
     -> Vec<(u64, Vec<u32>, [u8; 32])> {
        let bytes = fs::read(dir.join(FILE_INPUTS)).unwrap();
        let log = om_sched::InputLog::decode_verified(&bytes, head).unwrap();
        log.receipts()
            .iter()
            .filter_map(|r| match &r.body().event {
                InputEvent::StepResult(s) => Some((s.plan_id, s.tokens.clone(), s.receipt_sha256)),
                _ => None,
            })
            .collect()
    };
    assert_eq!(
        engine_answers(&off.record.dir, off.record.manifest.heads.input),
        engine_answers(&shadow.record.dir, shadow.record.manifest.heads.input),
    );
    assert_eq!(off.completions, shadow.completions);

    let off_log = log_of_dir(&off.record.dir, off.record.manifest.heads.forward);
    assert_eq!(off_log.mode(), Mode::Off);
    assert!(off_log.is_empty());

    let sh_log = log_of_dir(&shadow.record.dir, shadow.record.manifest.heads.forward);
    assert_eq!(sh_log.mode(), Mode::Shadow);
    assert!(sh_log
        .records()
        .iter()
        .any(|r| r.class == ForwardRecordClass::Refused && r.hole == Some(HoleId::Kernel01)));

    verify_run(&off.record.dir, off.record.digest, &f.spec, None).unwrap();
    verify_run_with(&off.record.dir, off.record.digest, &f.spec, &env).unwrap();
    let verified =
        verify_run_with(&shadow.record.dir, shadow.record.digest, &f.spec, &env).unwrap();
    assert_eq!(verified.forward_records, sh_log.len());
}

fn forged_dir(
    f: &Fixture,
    record: &om_drive::RunRecord,
    env: Option<&ForwardEnv>,
    index: usize,
    edit: impl FnOnce(&mut ForwardRecord),
) -> String {
    let log = log_of_dir(&record.dir, record.manifest.heads.forward);
    let mut recs = log.records();
    edit(&mut recs[index]);
    let forged = ForwardLog::from_records(log.mode(), recs).unwrap();
    let scratch = Dir::new("forward-forge");
    let work = scratch.file("run");
    fs::create_dir_all(&work).unwrap();
    for name in [
        FILE_INPUTS,
        FILE_DECISIONS,
        FILE_CORE,
        FILE_REGULATOR,
        FILE_FORWARD,
        FILE_MANIFEST,
    ] {
        fs::copy(record.dir.join(name), work.join(name)).unwrap();
    }
    fs::write(work.join(FILE_FORWARD), forged.encode()).unwrap();
    let mut manifest = record.manifest;
    manifest.heads.forward = forged.head();
    fs::write(work.join(FILE_MANIFEST), manifest.encode()).unwrap();
    let res = match env {
        Some(e) => verify_run_with(&work, manifest.digest(), &f.spec, e),
        None => verify_run(&work, manifest.digest(), &f.spec, None),
    };
    res.unwrap_err().to_string()
}

fn forged(f: &Fixture, run: &Run, edit: impl FnOnce(&mut ForwardRecord)) -> String {
    forged_dir(f, &run.record, None, 0, edit)
}

#[test]
fn verify_run_refuses_an_altered_class() {
    let (f, run) = shadow("forward-class");
    let err = forged(&f, &run, |r| r.class = ForwardRecordClass::NoChoice);
    assert!(err.contains(FILE_FORWARD) && err.contains("class"), "{err}");
}

#[test]
fn verify_run_refuses_an_altered_enumerated() {
    let (f, run) = shadow("forward-enum");
    let err = forged(&f, &run, |r| r.enumerated = true);
    assert!(
        err.contains(FILE_FORWARD) && err.contains("enumeration"),
        "{err}"
    );
}

#[test]
fn verify_run_refuses_an_altered_option_count() {
    let (f, run) = shadow("forward-count-alter");
    let err = forged(&f, &run, |r| r.option_count = 3);
    assert!(
        err.contains(FILE_FORWARD) && err.contains("option count"),
        "{err}"
    );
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

#[test]
fn verify_run_refuses_an_altered_hole() {
    let (f, run) = shadow("forward-hole");
    let err = forged(&f, &run, |r| r.hole = Some(HoleId::Engine01));
    assert!(err.contains(FILE_FORWARD) && err.contains("hole"), "{err}");
}

#[test]
fn verify_run_refuses_an_altered_cause() {
    let (f, run) = shadow("forward-cause");
    let err = forged(&f, &run, |r| r.cause = Some("forged cause".into()));
    assert!(err.contains(FILE_FORWARD) && err.contains("cause"), "{err}");
}

#[test]
fn forward_log_refuses_version_1() {
    let mut v1_header = Vec::with_capacity(19);
    v1_header.extend_from_slice(FORWARD_MAGIC);
    v1_header.extend_from_slice(&1u16.to_le_bytes());
    v1_header.push(2); // Mode::Shadow
    let err = ForwardLog::decode_verified(&v1_header, Digest32::ZERO)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("another version") && err.contains("version=1"),
        "{err}"
    );
}

#[test]
fn verify_run_refuses_altered_fields_on_refused_records() {
    let f = Fixture::new(false);
    let env = shipped_env_no_accel();
    let reqs = vec![request(1, prompt(1, 5), 3)];
    let (_d, run) = run_env(
        &f,
        Shape::small(),
        Mode::Shadow,
        "forward-forge-refused-kernel",
        reqs.clone(),
        &env,
    );
    let recs = log_of_dir(&run.record.dir, run.record.manifest.heads.forward).records();
    let ref_idx = recs
        .iter()
        .position(|r| r.class == ForwardRecordClass::Refused)
        .expect("at least one Refused record");
    for (needle, edit) in [
        (
            "class",
            Box::new(|r: &mut ForwardRecord| r.class = ForwardRecordClass::TooManyToAsk)
                as Box<dyn FnOnce(&mut ForwardRecord)>,
        ),
        (
            "enumeration",
            Box::new(|r: &mut ForwardRecord| r.enumerated = true),
        ),
        (
            "option count",
            Box::new(|r: &mut ForwardRecord| r.option_count = 2),
        ),
        (
            "option digest",
            Box::new(|r: &mut ForwardRecord| r.option_digest = Digest32([7; 32])),
        ),
        (
            "regulator answer",
            Box::new(|r: &mut ForwardRecord| r.regulator_answer = Some(0)),
        ),
        (
            "taken answer",
            Box::new(|r: &mut ForwardRecord| r.taken_answer = Some(0)),
        ),
        (
            "hole",
            Box::new(|r: &mut ForwardRecord| r.hole = Some(HoleId::Accel01)),
        ),
        (
            "cause",
            Box::new(|r: &mut ForwardRecord| r.cause = Some("altered cause".into())),
        ),
    ] {
        let err = forged_dir(&f, &run.record, Some(&env), ref_idx, edit);
        assert!(err.contains(FILE_FORWARD) && err.contains(needle), "{err}");
    }

    // Also verify H-ACCEL-01 Refused records refuse altered cause and hole.
    let mut bad_accel = env;
    bad_accel.accelerator = Err(OmError::hole(HoleId::Accel01));
    let (_d2, run2) = run_env(
        &f,
        Shape::small(),
        Mode::Shadow,
        "forward-forge-refused-accel",
        reqs,
        &bad_accel,
    );
    let recs2 = log_of_dir(&run2.record.dir, run2.record.manifest.heads.forward).records();
    let ref_idx2 = recs2
        .iter()
        .position(|r| r.class == ForwardRecordClass::Refused)
        .expect("at least one Refused record");
    let e_cause = forged_dir(&f, &run2.record, Some(&bad_accel), ref_idx2, |r| {
        r.cause = Some("altered cause".into());
    });
    assert!(
        e_cause.contains(FILE_FORWARD) && e_cause.contains("cause"),
        "{e_cause}"
    );
    let e_hole = forged_dir(&f, &run2.record, Some(&bad_accel), ref_idx2, |r| {
        r.hole = Some(HoleId::Kernel01);
    });
    assert!(
        e_hole.contains(FILE_FORWARD) && e_hole.contains("hole"),
        "{e_hole}"
    );
}

fn refused_with_cause(cause: String) -> ForwardRecord {
    ForwardRecord {
        plan_id: 7,
        seq_id: 3,
        class: ForwardRecordClass::Refused,
        enumerated: false,
        option_count: 0,
        option_digest: Digest32::ZERO,
        regulator_answer: None,
        taken_answer: None,
        hole: None,
        cause: Some(cause),
    }
}

#[test]
fn a_cause_over_the_limit_is_refused_by_name_and_never_shortened() {
    // At the limit the cause is kept whole, byte for byte, through a round trip.
    let at_limit = refused_with_cause("x".repeat(MAX_CAUSE_BYTES));
    let log = ForwardLog::from_records(Mode::Shadow, vec![at_limit.clone()]).unwrap();
    let decoded = ForwardLog::decode_verified(&log.encode(), log.head()).unwrap();
    assert_eq!(decoded.records(), vec![at_limit]);

    // One byte over is refused with the named text, the record and its length.
    let over = refused_with_cause("x".repeat(MAX_CAUSE_BYTES + 1));
    let err = ForwardLog::from_records(Mode::Shadow, vec![over])
        .unwrap_err()
        .to_string();
    assert!(err.contains("drive.forward: "), "{err}");
    assert!(err.contains(CAUSE_TOO_LONG), "{err}");
    assert!(
        err.contains("plan_id=7") && err.contains("seq_id=3"),
        "{err}"
    );
    assert!(
        err.contains(&format!("length={}", MAX_CAUSE_BYTES + 1))
            && err.contains(&format!("max={MAX_CAUSE_BYTES}")),
        "{err}"
    );

    // A multi-byte character that straddles the limit is refused too, not cut
    // at a character boundary: 2 bytes each, one more than fits.
    let wide = refused_with_cause("é".repeat(MAX_CAUSE_BYTES / 2 + 1));
    assert!(wide.cause.as_ref().unwrap().len() > MAX_CAUSE_BYTES);
    ForwardLog::from_records(Mode::Shadow, vec![wide]).unwrap_err();

    // A refused record leaves nothing behind: a good record first, a bad one
    // second, and the whole call is refused (no log with a cut record exists).
    let good = refused_with_cause("short".into());
    let bad = refused_with_cause("y".repeat(MAX_CAUSE_BYTES + 1));
    assert!(ForwardLog::from_records(Mode::Shadow, vec![good, bad]).is_err());
}

#[test]
fn a_probe_failure_text_over_the_limit_refuses_the_run_instead_of_being_cut() {
    let f = Fixture::new(false);
    let mut env = shipped_env_no_accel();
    let long = "z".repeat(MAX_CAUSE_BYTES + 1);
    env.substrate = Err(OmError::Refused(long));
    let dir = Dir::new("forward-long-cause");
    let err = run_with_env(
        drive_config(&f, Shape::small(), Mode::Shadow),
        &f.spec,
        f.identity.clone(),
        vec![request(1, prompt(1, 5), 3)],
        &env,
        &dir.file("run"),
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("drive.forward") && err.contains(CAUSE_TOO_LONG),
        "{err}"
    );
    assert!(err.contains("max=16384"), "{err}");
}

/// Receipts name an option set by this digest, so each action's bytes stay
/// what they were when a stored receipt was written, every kind of action.
#[test]
fn an_option_set_of_every_action_keeps_its_digest() {
    let digest = option_set_digest(&[
        PlanAction::Admit { requests: 0x0102 },
        PlanAction::StepBudget {
            tokens: 0x0304_0506,
        },
        PlanAction::Pages {
            keep: 0x0708_090a,
            spill: 0x0b0c_0d0e,
        },
        PlanAction::Speculate {
            draft_len: 0x0f,
            lanes: 0x10,
        },
        PlanAction::Evict {
            rule: VictimRule::ReuseOrder,
            count: 0x1112_1314,
        },
        PlanAction::Reset { reset: true },
        PlanAction::Recall { count: 0x1516 },
        PlanAction::Nudge { nudge: false },
        PlanAction::Trigger { permille: 0x0317 },
    ]);
    assert_eq!(
        digest.to_string(),
        "e71c7ec7755d56d3d9a117684fd9f592bf1e8145838d441d96319c91656af53a"
    );
}
