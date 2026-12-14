//! The forward-pass decision in the run record: option classes, probe
//! and model-facts refusals with their causes, prefill separation, real
//! regulator consultation in Shadow, and the check that `verify_run` refuses
//! each altered field.

mod common;
use common::*;
use om_drive::policy::{classify_forward, option_set_digest, ForwardClass};
use om_drive::record::{ForwardLog, ForwardRecord, ForwardRecordClass, FORWARD_MAGIC};
use om_drive::run::{
    run_with_env, verify_run_with, EnvRun, ForwardEnv, FILE_CORE, FILE_DECISIONS, FILE_FORWARD,
    FILE_INPUTS, FILE_MANIFEST, FILE_REGULATOR,
};
use om_drive::{verify_run, DriveConfig};
use om_intel::kernels::{needs, Entry, Need, Registry};
use om_intel::{KernelClass, SubstrateClass};
use om_ir::core::{Fact, Phase};
use om_ir::harness::Digest32;
use om_ir::kernel::{
    ContextSpan, Device, Family, KernelVariant, Operation, RowInvariance, RowSpan, WeightAccept,
};
use om_ir::model::{Dtype, WeightFormat};
use om_ir::regulator::{DecisionPoint, EventBody, Mode, PlanAction};
use om_ir::substrate::{Arch, Backend, Os};
use om_ir::{HoleId, OmError};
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

const LINUX_X86_64: SubstrateClass = SubstrateClass {
    os: Os::Linux,
    arch: Arch::X86_64,
};
const MACOS_ARM64: SubstrateClass = SubstrateClass {
    os: Os::Macos,
    arch: Arch::Arm64,
};
const TEST_PARITY: &str = "none: test-only kernel entry in om-drive/tests/forward.rs";
const TEST_ROW_INV: &str = "none: test-only row-invariance claim in om-drive/tests/forward.rs";
const MATRICES: &[Operation] = &[
    Operation::Embed,
    Operation::Linear,
    Operation::MoeRoute,
    Operation::MoeExperts,
    Operation::Head,
];

const fn test_entry(
    variant: KernelVariant,
    family: Family,
    operations: &'static [Operation],
    phases: &'static [Phase],
    rows: RowSpan,
    weights: WeightAccept,
) -> Entry {
    Entry {
        variant,
        family,
        class: KernelClass::Oracle,
        backend: Backend::Reference,
        device: Device::Cpu,
        operations,
        phases,
        rows,
        context: ContextSpan::ANY,
        weights,
        elements: &[Dtype::F32],
        row_invariance: RowInvariance::Proven {
            evidence: TEST_ROW_INV,
        },
        certified: &[(LINUX_X86_64, TEST_PARITY), (MACOS_ARM64, TEST_PARITY)],
        costs: &[],
    }
}

// Covers verify up to 4 rows (for a single decode sequence: default + drafts 1..=3 = 4 options).
const VERIFY_4_ENTRIES: &[Entry] = &[
    test_entry(
        KernelVariant::ReferenceAttention,
        Family::Own,
        &[
            Operation::Position,
            Operation::AttentionPaged,
            Operation::AttentionSliding,
            Operation::GatedDeltaUpdate,
            Operation::Mamba2Update,
        ],
        Phase::ALL,
        RowSpan::ANY,
        WeightAccept::ReadsNone,
    ),
    test_entry(
        KernelVariant::ReferenceAttention,
        Family::Own,
        &[Operation::Norm],
        Phase::ALL,
        RowSpan::ANY,
        WeightAccept::Dense(&[Dtype::F32]),
    ),
    test_entry(
        KernelVariant::ReferenceAttention,
        Family::Own,
        MATRICES,
        &[Phase::PrefillChunk, Phase::Decode],
        RowSpan::ANY,
        WeightAccept::Dense(&[Dtype::F32]),
    ),
    test_entry(
        KernelVariant::ReferencePosition,
        Family::EqualTo {
            variant: KernelVariant::ReferenceAttention,
            evidence: TEST_ROW_INV,
        },
        MATRICES,
        &[Phase::Verify],
        RowSpan { min: 1, max: 4 },
        WeightAccept::Dense(&[Dtype::F32]),
    ),
];

// Covers verify up to 32 rows (for a single decode sequence: default + drafts 1..=16 = 17 options).
const VERIFY_32_ENTRIES: &[Entry] = &[
    VERIFY_4_ENTRIES[0],
    VERIFY_4_ENTRIES[1],
    VERIFY_4_ENTRIES[2],
    test_entry(
        KernelVariant::ReferencePosition,
        Family::EqualTo {
            variant: KernelVariant::ReferenceAttention,
            evidence: TEST_ROW_INV,
        },
        MATRICES,
        &[Phase::Verify],
        RowSpan { min: 1, max: 32 },
        WeightAccept::Dense(&[Dtype::F32]),
    ),
];

fn test_needs_for(f: &Fixture) -> Vec<Need> {
    let mut model = f.spec.model.facts();
    model.numerics.weights = Fact::Known(WeightFormat::Dense(Dtype::F32));
    let mut all = needs(&model).unwrap();
    for n in &mut all {
        if n.operation == Operation::Norm {
            n.weights = Fact::Known(WeightFormat::Dense(Dtype::F32));
        }
    }
    all
}

fn env_with_entries(f: &Fixture, entries: &'static [Entry]) -> ForwardEnv {
    ForwardEnv {
        registry: Registry::new(entries).unwrap(),
        substrate: om_engine_sys::describe(),
        // Platform reported no device ("none"), distinct from H-ACCEL-01 ("not looked").
        accelerator: Ok(None),
        needs: Some(Ok(test_needs_for(f))),
    }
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
    verify_run(&run.record.dir, run.record.digest, &f.spec).unwrap();
}

#[test]
fn seventeen_options_are_classified_and_recorded_as_too_many_to_ask() {
    let actions: Vec<PlanAction> = (0..=16u8).map(draft).collect();
    let class = classify_forward(Mode::Shadow, &actions).unwrap();
    let ForwardClass::TooManyToAsk { count, digest } = class else {
        panic!("17 options must be TooManyToAsk, not NoChoice: {class:?}");
    };
    assert_eq!(count, 17);
    assert_ne!(digest, Digest32::ZERO);

    // Acting on 17 options is still refused.
    let err = classify_forward(Mode::Acting, &actions)
        .unwrap_err()
        .to_string();
    assert!(err.contains("acting"), "{err}");

    // Whole driver run with a registry covering 1..=32 verify rows: the
    // enumerator produces 17 options (16 drafts + default) on decode steps.
    let f = Fixture::new(false);
    let env = env_with_entries(&f, VERIFY_32_ENTRIES);
    // max_new=4: final prefill emits token 1, then 3 decode steps emit tokens 2..=4.
    let reqs = vec![request(1, prompt(1, 6), 4)];
    let mut shape = Shape::small();
    shape.max_running = 1;
    shape.max_seqs_per_step = 1;
    let (_dir, run) = run_env(&f, shape, Mode::Shadow, "forward-17", reqs.clone(), &env);
    let log = log_of_dir(&run.record.dir, run.record.manifest.heads.forward);
    let recs = log.records();
    let too_many: Vec<&ForwardRecord> = recs
        .iter()
        .filter(|r| r.class == ForwardRecordClass::TooManyToAsk)
        .collect();
    assert_eq!(too_many.len(), 3, "3 decode steps: {recs:?}");
    for r in too_many {
        assert!(r.enumerated);
        assert_eq!(r.option_count, 17);
        assert_eq!(r.option_digest, digest);
        assert!(r.regulator_answer.is_none());
        assert!(r.taken_answer.is_none());
        assert!(r.hole.is_none());
        assert!(r.cause.is_none());
    }
    // No Speculation decision reached the regulator because 17 > MAX_OPTIONS.
    let l = read_logs(&run.record);
    assert!(
        !l.regulator
            .receipts()
            .iter()
            .any(|r| matches!(&r.body().event, EventBody::Decide(b) if b.decision().point() == DecisionPoint::Speculation)),
        "17 options cannot fit Decision"
    );
    verify_run_with(&run.record.dir, run.record.digest, &f.spec, &env).unwrap();

    // Acting in the 17-option run is refused before the engine runs.
    let acting_dir = Dir::new("forward-17-acting");
    let err = run_with_env(
        drive_config(&f, shape, Mode::Acting),
        &f.spec,
        f.identity.clone(),
        reqs,
        &env,
        &acting_dir.file("run"),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("acting"), "{err}");
}

#[test]
fn probe_and_model_facts_failures_go_into_the_record_with_their_cause() {
    let f = Fixture::new(false);
    // max_new=3: 1 prefill step (emits token 1) + 2 decode steps.
    let reqs = vec![request(1, prompt(1, 5), 3)];
    let base = env_with_entries(&f, VERIFY_4_ENTRIES);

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
    };
    let env_derive_needs = ForwardEnv {
        registry: Registry::new(VERIFY_4_ENTRIES).unwrap(),
        substrate: om_engine_sys::describe(),
        accelerator: Ok(None),
        needs: None,
    };
    let run_dir = Dir::new("forward-no-dtype-run");
    let r3 = run_with_env(
        DriveConfig {
            sched: om_sched::types::SchedulerConfig {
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
                persist: false,
            },
            regulator: om_drive::regulator_policy(
                Mode::Shadow,
                3,
                om_drive::unit_weights().unwrap(),
            )
            .unwrap(),
            ms_per_tick: 10,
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
    let mut bad_needs = base;
    let mut unstated_model = f.spec.model.facts();
    unstated_model.layers[0].position = Fact::Unknown;
    let needs_err = needs(&unstated_model).unwrap_err();
    bad_needs.needs = Some(Err((needs_err.hole(), needs_err.to_string())));
    let (_d4, r4) = run_env(
        &f,
        Shape::small(),
        Mode::Shadow,
        "forward-bad-needs",
        reqs,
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
}

#[test]
fn prefill_steps_are_not_enumerated_as_decode_steps() {
    // Prompt of 9 tokens with prefill_chunk = 8 yields two prefill chunks
    // (8 tokens, then 1 token, which emits token 1) followed by 2 decode
    // steps (max_new = 3). Even the 1-token final prefill chunk must NOT be
    // enumerated as a decode step, even when the registry covers
    // speculation options.
    let f = Fixture::new(false);
    let env = env_with_entries(&f, VERIFY_4_ENTRIES);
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
        assert_eq!(r.class, ForwardRecordClass::Ask, "{r:?}");
        assert!(r.enumerated, "{r:?}");
        assert_eq!(r.option_count, 4, "{r:?}");
    }
    verify_run_with(&run.record.dir, run.record.digest, &f.spec, &env).unwrap();
}

#[test]
fn regulator_is_consulted_on_multiple_options_and_off_equals_shadow_bit_for_bit() {
    let f = Fixture::new(false);
    let env = env_with_entries(&f, VERIFY_4_ENTRIES);
    let reqs = vec![
        request(1, prompt(11, 10), 4),
        request(2, prompt(22, 6), 3),
        request(3, prompt(33, 5), 2),
    ];
    let (_d_off, off) = run_env(
        &f,
        Shape::small(),
        Mode::Off,
        "forward-consult-off",
        reqs.clone(),
        &env,
    );
    let (_d_sh, shadow) = run_env(
        &f,
        Shape::small(),
        Mode::Shadow,
        "forward-consult-shadow",
        reqs.clone(),
        &env,
    );

    // Off and Shadow execute the exact same plans bit for bit, write the exact
    // same scheduler decision log, and get the exact same engine tokens and
    // receipts (StepResult::encode_ns is wall-clock timing outside G-DET).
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

    // Off writes no forward decisions.
    let off_log = log_of_dir(&off.record.dir, off.record.manifest.heads.forward);
    assert_eq!(off_log.mode(), Mode::Off);
    assert!(off_log.is_empty());

    // Shadow really consults the regulator on >= 2 options for every decode step.
    let sh_log = log_of_dir(&shadow.record.dir, shadow.record.manifest.heads.forward);
    assert_eq!(sh_log.mode(), Mode::Shadow);
    let asks: Vec<_> = sh_log
        .records()
        .iter()
        .filter(|r| r.class == ForwardRecordClass::Ask)
        .cloned()
        .collect();
    assert!(!asks.is_empty());
    for r in &asks {
        assert!(r.enumerated);
        assert!((2..=4).contains(&r.option_count), "{r:?}");
        assert_ne!(r.option_digest, Digest32::ZERO);
        // No benefit term exists on drafts, so the regulator proposes the default (0).
        assert_eq!(r.regulator_answer, Some(0), "{r:?}");
        assert_eq!(r.taken_answer, Some(0), "{r:?}");
        assert!(r.hole.is_none());
        assert!(r.cause.is_none());
    }

    let lshadow = read_logs(&shadow.record);
    let spec_decides: Vec<_> = lshadow
        .regulator
        .receipts()
        .iter()
        .filter_map(|r| match &r.body().event {
            EventBody::Decide(b) if b.decision().point() == DecisionPoint::Speculation => Some(b),
            _ => None,
        })
        .collect();
    assert_eq!(spec_decides.len(), asks.len());
    for b in spec_decides {
        assert!(b.decision().options().len() >= 2);
        assert_eq!(b.verdict().chosen(), 0);
        assert_eq!(b.verdict().proposed(), Some(0));
    }

    // Both replay cleanly through verify_run / verify_run_with.
    verify_run(&off.record.dir, off.record.digest, &f.spec).unwrap();
    verify_run_with(&off.record.dir, off.record.digest, &f.spec, &env).unwrap();
    let verified =
        verify_run_with(&shadow.record.dir, shadow.record.digest, &f.spec, &env).unwrap();
    assert_eq!(verified.forward_records, sh_log.len());

    // verify_run with the shipped registry refuses the custom-env Shadow run
    // (does not trust forward.log without re-running enumeration).
    assert!(verify_run(&shadow.record.dir, shadow.record.digest, &f.spec).is_err());

    // Acting with >= 2 options stays refused before the engine runs.
    let acting_dir = Dir::new("forward-consult-acting");
    let err = run_with_env(
        drive_config(&f, Shape::small(), Mode::Acting),
        &f.spec,
        f.identity.clone(),
        reqs,
        &env,
        &acting_dir.file("run"),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("acting"), "{err}");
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
    let forged = ForwardLog::from_records(log.mode(), recs);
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
        None => verify_run(&work, manifest.digest(), &f.spec),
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
fn verify_run_refuses_altered_fields_on_consulted_and_refused_records() {
    let f = Fixture::new(false);
    let env = env_with_entries(&f, VERIFY_4_ENTRIES);
    let reqs = vec![request(1, prompt(1, 5), 3)];
    let (_d, run) = run_env(
        &f,
        Shape::small(),
        Mode::Shadow,
        "forward-forge-ask",
        reqs.clone(),
        &env,
    );
    let recs = log_of_dir(&run.record.dir, run.record.manifest.heads.forward).records();
    let ask_idx = recs
        .iter()
        .position(|r| r.class == ForwardRecordClass::Ask)
        .expect("at least one Ask record");
    let e_reg = forged_dir(&f, &run.record, Some(&env), ask_idx, |r| {
        r.regulator_answer = Some(1);
    });
    assert!(
        e_reg.contains(FILE_FORWARD) && e_reg.contains("regulator answer"),
        "{e_reg}"
    );
    let e_taken = forged_dir(&f, &run.record, Some(&env), ask_idx, |r| {
        r.taken_answer = Some(1);
    });
    assert!(
        e_taken.contains(FILE_FORWARD) && e_taken.contains("taken answer"),
        "{e_taken}"
    );
    let e_cls = forged_dir(&f, &run.record, Some(&env), ask_idx, |r| {
        r.class = ForwardRecordClass::TooManyToAsk;
    });
    assert!(
        e_cls.contains(FILE_FORWARD) && e_cls.contains("class"),
        "{e_cls}"
    );

    // Refused decode record: altering cause or hole from its real value is refused.
    let mut bad_accel = env;
    bad_accel.accelerator = Err(OmError::hole(HoleId::Accel01));
    let (_d2, run2) = run_env(
        &f,
        Shape::small(),
        Mode::Shadow,
        "forward-forge-refused",
        reqs,
        &bad_accel,
    );
    let recs2 = log_of_dir(&run2.record.dir, run2.record.manifest.heads.forward).records();
    let ref_idx = recs2
        .iter()
        .position(|r| r.class == ForwardRecordClass::Refused)
        .expect("at least one Refused record");
    let e_cause = forged_dir(&f, &run2.record, Some(&bad_accel), ref_idx, |r| {
        r.cause = Some("altered cause".into());
    });
    assert!(
        e_cause.contains(FILE_FORWARD) && e_cause.contains("cause"),
        "{e_cause}"
    );
    let e_hole = forged_dir(&f, &run2.record, Some(&bad_accel), ref_idx, |r| {
        r.hole = Some(HoleId::Kernel01);
    });
    assert!(
        e_hole.contains(FILE_FORWARD) && e_hole.contains("hole"),
        "{e_hole}"
    );
}
