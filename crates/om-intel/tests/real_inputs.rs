//! AtomaIntelligence on real inputs (ONE_MIND.md §3.4.4, §0.4).
//!
//! Machines: the two hardware records this repository has measured.
//! Models: five architectures from real checkpoint configs
//! (`Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`, `src/rt/testdata/*.json`).
//! Their facts are typed by hand in `real_models/mod.rs`, and model discovery
//! is tested to read exactly those facts from the same configurations
//! (`crates/om-discover/tests/real_configs.rs`). No model in this file is
//! made up. Two machine records are, and each is marked where it is built:
//! the substrate class nobody has certified, and a two-core machine for the
//! thread floor.
//!
//! Provenance: written in this repository (first added in commit 671919f,
//! 2026-12-12, "Add AtomaIntelligence: resolve machine and model into an
//! activation").

use om_engine_ir::fact::Fact;
use om_engine_ir::model::{Dtype, LayerKind};
use om_engine_ir::substrate::{Arch, Substrate};
use om_intel::kernels::Machine;
use om_intel::{
    device_budget, fit, page_bytes, per_sequence_bytes, resolve, reuse_checkpoints, select_kernels,
    size_memory, thread_plan, DeviceBudget, Evidence, KernelClass, KernelSetId, Note, Operator,
    Purpose, RuleId, Storage, Style, PAGE_TOKENS,
};
use om_ir::{HoleId, OmError};

const GIB: u64 = 1 << 30;

/// What the CPU reference keeps in its pools.
const ORACLE: Storage = Storage {
    kv: Some(Dtype::F32),
    state: Some(Dtype::F32),
};
/// What the served MLX kernels keep in theirs.
const SERVED: Storage = Storage {
    kv: Some(Dtype::Bf16),
    state: Some(Dtype::F32),
};

// ---------------------------------------------------------------- machines

fn on(substrate: &Substrate) -> Machine<'_> {
    Machine {
        substrate,
        accelerator: None,
    }
}

// ------------------------------------------------------------------ models

mod real_models;
use real_models::{cloud_x86, gemma4_e4b, m1, muse_glimmer, nemotron_h, qwen36, qwq_32b};

/// Resident weights of the 4-bit Qwen3.6-35B-A3B checkpoint as the source
/// states them: 18.63 GiB (`docs/RT_COMPLETION_PLAN.md`).
const QWEN36_WEIGHTS: u64 = 20_003_810_181;

fn verify(context_tokens: u32, budget: u64, reserve: u64) -> Operator {
    Operator {
        purpose: Purpose::Verify,
        context_tokens,
        device_budget_bytes: Some(budget),
        working_reserve_bytes: Some(reserve),
        weights_bytes: None,
        max_running: None,
        prefix_reuse: true,
        checkpoint_stride: None,
        states_outside_pool: 0,
    }
}

fn refused(r: Result<impl std::fmt::Debug, OmError>) -> String {
    match r {
        Err(OmError::Refused(text)) => text,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

// ------------------------------------------------------- style (rule AI-A1)

#[test]
fn every_real_architecture_is_valid_and_classified() {
    let cases = [
        (qwen36(), "global attention + gated-delta, sparse MoE"),
        (nemotron_h(), "global attention + mamba2, sparse MoE"),
        (
            gemma4_e4b(),
            "global attention + sliding attention, dense feed-forward",
        ),
        (
            muse_glimmer(),
            "global attention + sliding attention, dense feed-forward",
        ),
        (qwq_32b(), "global attention, dense feed-forward"),
    ];
    for (model, expect) in cases {
        model.validate().unwrap();
        assert_eq!(Style::of(&model).to_string(), expect);
    }
    assert_eq!(nemotron_h().count(LayerKind::Mamba2), 23);
    assert_eq!(nemotron_h().count(LayerKind::FullAttention), 6);
    assert_eq!(nemotron_h().count(LayerKind::MlpOnly), 23);
}

// --------------------------------------------- sizing (rules AI-M1 to AI-M4)

#[test]
fn kv_bytes_per_token_match_the_source_for_qwen36() {
    // Source: "10 attention layers x 2 x 2 heads x 256 dims x 2 B = 20,480 B/token".
    let m = qwen36();
    assert_eq!(m.kv_elems_per_token() * Dtype::Bf16.bytes(), 20_480);
    assert_eq!(page_bytes(&m, Dtype::Bf16), PAGE_TOKENS as u64 * 20_480);
    // Source: about 31.5 MiB of gated-delta state per sequence. Exactly:
    assert_eq!(
        m.state_elems_per_sequence() * Dtype::Bf16.bytes(),
        32_931_840
    );
}

#[test]
fn kv_per_token_of_the_other_real_models() {
    // Gemma 4 E4B: 24 layers own pages (20 sliding, 4 global); 18 read them.
    assert_eq!(gemma4_e4b().kv_elems_per_token(), 28_672);
    assert_eq!(muse_glimmer().kv_elems_per_token(), 26_624);
    assert_eq!(qwq_32b().kv_elems_per_token(), 131_072);
    assert_eq!(nemotron_h().kv_elems_per_token(), 3_072);
    assert_eq!(nemotron_h().state_elems_per_sequence(), 12_482_560);
}

#[test]
fn the_capacity_rule_reproduces_the_source_envelope_and_corrects_it_by_one() {
    // Source (`evidence/rt-m6/HEADROOM_R2.md`, `docs/RT_COMPLETION_PLAN.md` B-6):
    // budget 16,535,624,089 B for K/V and state, bf16, and "23 sequences at
    // 32k, 6 at 128k, 3 at 262k", charging one state per sequence.
    let usable = 16_535_624_089;
    let m = qwen36();
    let page = page_bytes(&m, Dtype::Bf16);
    let snap = m.state_elems_per_sequence() * Dtype::Bf16.bytes();
    let sequences =
        |context, snapshots| fit(usable, per_sequence_bytes(context, page, snap, snapshots));
    assert_eq!(
        [
            sequences(32_768, 1),
            sequences(131_072, 1),
            sequences(262_144, 1)
        ],
        [23, 6, 3]
    );
    // The plan validator forbids a step's output snapshot from aliasing an
    // input, so a stepping sequence holds two. Rule AI-M4 charges two:
    assert_eq!(
        [
            sequences(32_768, 2),
            sequences(131_072, 2),
            sequences(262_144, 2)
        ],
        [22, 6, 3]
    );
}

// ----------------------------------------------------------- full resolves

#[test]
fn the_m1_resolves_a_verify_plan_for_qwen36_with_every_value_ruled() {
    // This test states the stride: 256 pages. 32,768 tokens is 8 strides of
    // 256*16, so the prompt ends on a boundary and there is no extra slab.
    let mut op = verify(32_768, 8 * GIB, GIB);
    op.checkpoint_stride = Some(256);
    let a = resolve(&m1(), &qwen36(), &op).unwrap();

    assert_eq!(a.class.to_string(), "macos/arm64");
    assert_eq!(a.kernels.set, KernelSetId::ReferenceOracle);
    assert_eq!(a.kernels.class, KernelClass::Oracle);
    assert_eq!(a.kernels.storage, ORACLE);
    assert_eq!(a.kernels.receipts, ["R-003"]);
    assert_eq!(
        a.kernels.bindings,
        vec![
            (LayerKind::FullAttention, KernelSetId::ReferenceOracle),
            (LayerKind::GatedDelta, KernelSetId::ReferenceOracle),
        ]
    );
    assert_eq!(a.threads.edge_threads, 6);

    let m = &a.memory;
    assert_eq!(
        m.page_bytes, 655_360,
        "16 tokens x 10 layers x 2 x 2 x 256 x 4 B"
    );
    assert_eq!(m.snapshot_bytes, 65_863_680, "30 layers x 548,864 x 4 B");
    assert_eq!(m.usable_bytes, 7 * GIB);
    let reuse = reuse_checkpoints(32_768, 256, PAGE_TOKENS);
    assert_eq!(
        reuse, 8,
        "one per stride boundary, prompt ends on a boundary"
    );
    assert_eq!(m.reuse_checkpoints, reuse);
    assert_eq!(m.in_flight_snapshots, 2);
    assert_eq!(m.checkpoint_stride, 256);
    assert_eq!(m.snapshot_bytes_per_stride, m.snapshot_bytes);
    assert_eq!(
        m.per_sequence_bytes,
        2_048 * 655_360 + (2 + reuse) * 65_863_680
    );
    assert_eq!(
        (m.max_running, m.max_running_evidence),
        (3, Evidence::Derived)
    );
    assert_eq!(m.max_seqs_per_step, 3);
    assert_eq!(m.snapshot_count, (2 + reuse as u32) * m.max_running);
    assert_eq!(m.snapshot_count, 30);
    assert_eq!(m.page_count, 8_453);
    assert_eq!(m.logits_bytes, 3 * 248_320 * 4);
    // The pool the plan describes fits the budget it was given.
    let held = m.page_count as u64 * m.page_bytes + m.snapshot_count as u64 * m.snapshot_bytes;
    assert!(held <= m.usable_bytes && m.usable_bytes - held < m.page_bytes);
    // It holds every running sequence at full context.
    assert!(m.page_count as u64 >= m.max_running as u64 * 2_048);

    assert_eq!(
        a.notes,
        vec![Note::StorageDiffers {
            model: Dtype::Bf16,
            stored: ORACLE
        },]
    );

    // Every rule of the table shows up on some value, except the two
    // tokenizer rules: they are resolved from a checkpoint's vocabulary by
    // `tokenizer_plan`, not from the model description this plan is built on,
    // and must not appear here. AI-S2 (packet SV-1) keys parity receipts by
    // (backend, arch id) and is read by `cert_key`; no plan value comes from
    // it until selection moves from AI-S1 onto it, so it is exempt too. AI-M0
    // is the device budget: this plan is the oracle's, whose budget is the
    // operator's statement.
    let values = a.values();
    for rule in RuleId::ALL {
        let exempt = matches!(rule, RuleId::X1 | RuleId::X2 | RuleId::S2 | RuleId::M0);
        assert_eq!(
            values.iter().any(|v| v.rule == *rule),
            !exempt,
            "{rule}: value present in the plan"
        );
    }
    assert_eq!(values[14].to_string(), "page_count=8453 [AI-P2 derived]");
    assert!(
        values
            .iter()
            .any(|v| v.to_string() == "snapshot_bytes_per_stride=65863680 [AI-P3 derived]"),
        "snapshot memory per stride is in the plan"
    );
    assert_eq!(values[7].to_string(), "page_tokens=16 [AI-P1 inherited]");

    assert_eq!(
        resolve(&m1(), &qwen36(), &op).unwrap(),
        a,
        "resolving is pure"
    );
}

#[test]
fn an_operator_who_asks_for_fewer_sequences_gets_them_and_the_rest_becomes_pages() {
    let mut op = verify(32_768, 8 * GIB, GIB);
    op.checkpoint_stride = Some(256);
    op.max_running = Some(2);
    let m = resolve(&m1(), &qwen36(), &op).unwrap().memory;
    assert_eq!(
        (m.max_running, m.max_running_evidence),
        (2, Evidence::Declared)
    );
    assert_eq!(m.snapshot_count, 20);
    assert_eq!(m.page_count, 9_458);

    op.max_running = Some(6);
    assert_eq!(
        refused(resolve(&m1(), &qwen36(), &op)),
        "intel.memory: max_running does not fit (asked=6, fits=3, usable_bytes=7516192768, \
         per_sequence_bytes=2000814080)"
    );
}

/// Packet RES, ONE_MIND.md 8.4.25: states the executor keeps as arrays take
/// budget from the pool and take no snapshot slot.
#[test]
fn states_kept_outside_the_pool_are_counted_for_each_sequence() {
    let mut op = verify(32_768, 8 * GIB, GIB);
    op.checkpoint_stride = Some(256);
    op.max_running = Some(2);
    let pool_only = resolve(&m1(), &qwen36(), &op).unwrap().memory;
    op.states_outside_pool = 3;
    let m = resolve(&m1(), &qwen36(), &op).unwrap().memory;
    assert_eq!(
        m.per_sequence_bytes,
        pool_only.per_sequence_bytes + 3 * 65_863_680
    );
    assert_eq!(m.snapshot_count, pool_only.snapshot_count);
    let held =
        m.page_count as u64 * m.page_bytes + (m.snapshot_count as u64 + 3 * 2) * m.snapshot_bytes;
    assert!(held <= m.usable_bytes && m.usable_bytes - held < m.page_bytes);
}

#[test]
fn a_sliding_model_reports_the_kv_it_keeps_past_the_window() {
    let a = resolve(
        &cloud_x86(),
        &gemma4_e4b(),
        &verify(32_768, 16_868_585_472, GIB),
    )
    .unwrap();
    assert_eq!(a.class.to_string(), "linux/x86_64");
    assert_eq!(a.kernels.receipts, ["R-001"]);
    assert_eq!(a.threads.edge_threads, 2);
    assert_eq!(
        a.memory.snapshot_count, 0,
        "no recurrent layer, no snapshots"
    );
    assert_eq!(a.memory.page_bytes, 1_835_008);
    assert_eq!(a.memory.max_running, 4);
    assert_eq!(a.memory.page_count, 8_607);
    assert_eq!(
        a.notes,
        vec![
            Note::StorageDiffers {
                model: Dtype::Bf16,
                stored: ORACLE
            },
            // 20 page-owning sliding layers x 2 x 2 x 256 x 4 B x (32,768 - 512) tokens.
            Note::SlidingKvRetained {
                layers: 20,
                dead_bytes_per_sequence: 2_642_411_520,
                dead_per_mille: 703,
            },
        ]
    );
    // Inside the window nothing is past it.
    let short = resolve(
        &cloud_x86(),
        &gemma4_e4b(),
        &verify(512, 16_868_585_472, GIB),
    )
    .unwrap();
    assert!(!short
        .notes
        .iter()
        .any(|n| matches!(n, Note::SlidingKvRetained { .. })));
}

/// Each limit is the last value that passes: the page table a plan may carry,
/// the sequences that fit, and a reserve that is the logits buffer alone.
#[test]
fn a_plan_at_exactly_a_limit_is_taken_and_one_past_it_is_refused() {
    let (m, model) = (cloud_x86(), gemma4_e4b());
    // 2^22 pages of 16 tokens (`kMaxBlockTableLen`), in a budget for one such
    // sequence.
    let longest = 1u32 << 26;
    let one = per_sequence_bytes(longest, 1_835_008, 0, 0);
    let plan = resolve(&m, &model, &verify(longest, GIB + one, GIB)).unwrap();
    assert_eq!(
        (plan.memory.max_running, plan.memory.page_count),
        (1, 1 << 22)
    );
    let text = refused(resolve(&m, &model, &verify(longest + 1, 2 * one, GIB)));
    assert!(text.contains("pages=4194305, max_pages=4194304"), "{text}");

    // Four sequences fit (the test above).
    let mut op = verify(32_768, 16_868_585_472, GIB);
    op.max_running = Some(4);
    assert_eq!(resolve(&m, &model, &op).unwrap().memory.max_running, 4);
    op.max_running = Some(5);
    let text = refused(resolve(&m, &model, &op));
    assert!(text.contains("asked=5, fits=4"), "{text}");

    // Three rows of logits over 248,320 tokens, 4 bytes each.
    let logits = 3 * 248_320 * 4;
    let mut op = verify(32_768, 7 * GIB + logits, logits);
    op.checkpoint_stride = Some(256);
    let plan = resolve(&m1(), &qwen36(), &op).unwrap();
    assert_eq!(plan.memory.logits_bytes, logits);
}

/// A pool the model has nothing for needs no stated type and takes no bytes.
#[test]
fn a_pool_the_model_does_not_keep_needs_no_stated_type() {
    let mut recurrent = qwen36();
    recurrent.layers.retain(|l| l.kind == LayerKind::GatedDelta);
    let mut op = verify(8_192, 8 * GIB, GIB);
    op.checkpoint_stride = Some(256);
    let plan = size_memory(&recurrent, Storage { kv: None, ..ORACLE }, &op).unwrap();
    assert_eq!((plan.page_bytes, plan.page_count), (0, 0));
    assert!(plan.snapshot_bytes > 0);
    let no_state = Storage {
        state: None,
        ..ORACLE
    };
    let plan = size_memory(&qwq_32b(), no_state, &verify(8_192, 8 * GIB, GIB)).unwrap();
    assert_eq!((plan.snapshot_bytes, plan.snapshot_count), (0, 0));
    assert!(plan.page_bytes > 0);
}

/// A model stated in the type the kernels store loses and gains nothing.
#[test]
fn a_model_stated_in_the_stored_type_gets_no_note_about_it() {
    let mut model = qwq_32b();
    for (dtype, notes) in [(Dtype::F32, 0), (Dtype::Bf16, 1)] {
        model.dtype = Some(dtype);
        let plan = resolve(&m1(), &model, &verify(1_024, 8 * GIB, GIB)).unwrap();
        assert_eq!(plan.notes.len(), notes, "{:?}", plan.notes);
    }
}

/// What the operator reads for each note names what the plan carries.
#[test]
fn every_note_says_what_it_is_about() {
    for (note, says) in [
        (
            Note::StorageDiffers {
                model: Dtype::Bf16,
                stored: ORACLE,
            },
            "the model is bf16 and this kernel set stores f32",
        ),
        (
            Note::ModelDtypeUnstated { stored: SERVED },
            "states no element type: this kernel set stores kv:bf16 state:f32",
        ),
        (
            Note::SlidingKvRetained {
                layers: 20,
                dead_bytes_per_sequence: 2_642_411_520,
                dead_per_mille: 703,
            },
            "20 sliding layers hold 2642411520 bytes per sequence more than a window behind its \
             head, which that sequence never reads again (70.3% of its K/V)",
        ),
        (Note::NoBudgetMargin, "no margin below the device budget"),
        (
            Note::BufferLimitUnreported,
            "the device reports no largest buffer",
        ),
    ] {
        let text = note.to_string();
        assert!(text.contains(says), "{text}");
    }
}

#[test]
fn a_mamba_hybrid_is_sized_from_its_state_and_its_few_attention_layers() {
    let mut op = verify(32_768, 16_868_585_472, GIB);
    op.checkpoint_stride = Some(256);
    let a = resolve(&cloud_x86(), &nemotron_h(), &op).unwrap();
    assert_eq!(
        a.kernels.bindings.iter().map(|b| b.0).collect::<Vec<_>>(),
        vec![
            LayerKind::FullAttention,
            LayerKind::Mamba2,
            LayerKind::MlpOnly
        ]
    );
    assert_eq!(a.memory.page_bytes, 16 * 3_072 * 4);
    assert_eq!(a.memory.snapshot_bytes, 12_482_560 * 4);
    let reuse = reuse_checkpoints(32_768, 256, PAGE_TOKENS);
    assert_eq!(a.memory.reuse_checkpoints, reuse);
    assert_eq!(a.memory.snapshot_bytes_per_stride, a.memory.snapshot_bytes);
    assert_eq!(
        a.memory.snapshot_count,
        (2 + reuse as u32) * a.memory.max_running
    );
}

/// AIN-1: pages and state are sized each in its own element type. The model
/// is Qwen3.5-0.8B as ledger row R-008 recorded it: 6 full-attention layers of
/// 2 K/V heads of 256, 18 gated-delta layers of 5,050,368 state elements in
/// all. The budget is the working set of the M1 (R-006).
#[test]
fn pages_and_state_are_sized_each_in_its_own_type() {
    let mut model = qwen36();
    let of = |kind| *model.layers.iter().find(|l| l.kind == kind).unwrap();
    let mut attention = of(LayerKind::FullAttention);
    (attention.kv_heads, attention.head_dim) = (2, 256);
    let mut delta = of(LayerKind::GatedDelta);
    delta.state_elems = 5_050_368 / 18;
    model.layers = (0..24)
        .map(|i| if i % 4 == 3 { attention } else { delta })
        .collect();
    let op = Operator {
        purpose: Purpose::Serve,
        context_tokens: 8192,
        device_budget_bytes: Some(5_726_633_984),
        working_reserve_bytes: Some(GIB),
        weights_bytes: Some(1_001_071_296),
        max_running: None,
        // One checkpoint at the end of the context, the in-flight pair and
        // two states kept as arrays: five states for each sequence.
        prefix_reuse: true,
        checkpoint_stride: Some(512),
        states_outside_pool: 2,
    };
    let served = size_memory(&model, SERVED, &op).unwrap();
    assert_eq!(served.page_bytes * u64::from(64 / PAGE_TOKENS), 786_432);
    assert_eq!(served.snapshot_bytes, 20_201_472);
    assert_eq!(served.max_running, 18);
    // One type for both, as it was sized before.
    let before = size_memory(&model, ORACLE, &op).unwrap();
    assert_eq!(before.page_bytes, 2 * served.page_bytes);
    assert_eq!(before.snapshot_bytes, served.snapshot_bytes);
    assert_eq!(before.max_running, 12);
    // The two fields are not one: swapped, both figures move.
    let swapped = Storage {
        kv: SERVED.state,
        state: SERVED.kv,
    };
    let swapped = size_memory(&model, swapped, &op).unwrap();
    assert_eq!(swapped.page_bytes, 2 * served.page_bytes);
    assert_eq!(swapped.snapshot_bytes, served.snapshot_bytes / 2);
    // A pool the model keeps and no kernel states a type for is refused.
    for (storage, field) in [
        (Storage { kv: None, ..SERVED }, "storage.kv=none"),
        (
            Storage {
                state: None,
                ..SERVED
            },
            "storage.state=none",
        ),
    ] {
        let text = refused(size_memory(&model, storage, &op));
        assert!(
            text.starts_with("intel.memory: AI-K3: the model keeps") && text.contains(field),
            "{text}"
        );
    }
    // A model without the pool asks for no type.
    let no_state = Storage {
        state: None,
        ..SERVED
    };
    let plan = size_memory(&qwq_32b(), no_state, &op).unwrap();
    assert_eq!(plan.snapshot_bytes, 0);
}

// ------------------------------------------------- refusals and holes, loud

#[test]
fn serving_on_a_machine_with_no_device_is_the_kernel_hole() {
    for machine in [m1(), cloud_x86()] {
        assert_eq!(
            select_kernels(&on(&machine), &Ok(None), &qwen36(), Purpose::Serve),
            Err(OmError::hole(HoleId::Kernel01))
        );
    }
}

#[test]
fn the_m1_cannot_hold_the_35b_checkpoint_and_says_so_with_the_numbers() {
    // Sizing on its own, in the model's bf16, as a serving kernel would store it.
    let op = Operator {
        purpose: Purpose::Serve,
        context_tokens: 32_768,
        device_budget_bytes: Some(m1().memory_bytes),
        working_reserve_bytes: Some(GIB),
        weights_bytes: Some(QWEN36_WEIGHTS),
        max_running: None,
        prefix_reuse: true,
        checkpoint_stride: None,
        states_outside_pool: 0,
    };
    assert_eq!(
        refused(size_memory(&qwen36(), SERVED, &op)),
        "intel.memory: the model does not fit the device budget (device_budget_bytes=8589934592, \
         weights_bytes=20003810181, working_reserve_bytes=1073741824)"
    );
}

#[test]
fn resolve_refuses_a_serving_statement() {
    let mut op = verify(32_768, 8 * GIB, GIB);
    op.purpose = Purpose::Serve;
    op.weights_bytes = Some(QWEN36_WEIGHTS);
    assert_eq!(
        refused(resolve(&m1(), &qwen36(), &op)),
        "intel.resolve: resolves verify plans only; a serving plan is the server's"
    );
}

/// Rule AI-M0 on the working set the M1 reported (R-006).
#[test]
fn the_device_budget_is_the_working_set_or_the_operators_lower_number() {
    const SET: u64 = 5_726_633_984;
    let budget = |bytes, evidence| Ok(DeviceBudget { bytes, evidence });
    assert_eq!(
        device_budget(Some(SET), None),
        budget(SET, Evidence::Probed)
    );
    assert_eq!(
        device_budget(Some(SET), Some(SET)),
        budget(SET, Evidence::Declared)
    );
    assert_eq!(
        device_budget(Some(SET), Some(GIB)),
        budget(GIB, Evidence::Declared)
    );
    assert_eq!(
        refused(device_budget(Some(SET), Some(SET + 1))),
        "intel.budget: the stated device budget is above the working set the device reports \
         (stated=5726633985, working_set_bytes=5726633984)"
    );
    assert_eq!(
        device_budget(None, Some(GIB)),
        budget(GIB, Evidence::Declared)
    );
    assert_eq!(
        device_budget(None, None),
        Err(OmError::hole(HoleId::Accel01))
    );
}

#[test]
fn an_input_nobody_supplied_is_the_hole_that_would_supply_it() {
    let model = qwen36();
    let mut op = verify(32_768, 8 * GIB, GIB);
    op.device_budget_bytes = None;
    assert_eq!(
        resolve(&m1(), &model, &op),
        Err(OmError::hole(HoleId::Accel01))
    );

    let mut op = verify(32_768, 8 * GIB, GIB);
    op.working_reserve_bytes = None;
    assert_eq!(
        resolve(&m1(), &model, &op),
        Err(OmError::hole(HoleId::Calib01))
    );

    let mut op = verify(32_768, 8 * GIB, GIB);
    op.purpose = Purpose::Serve;
    assert_eq!(
        size_memory(&model, SERVED, &op),
        Err(OmError::hole(HoleId::Discover01)),
        "serving needs the checkpoint's resident bytes"
    );
}

/// `size_memory` is public and so are the fields of the facts: counts that
/// 64 bits hold as 0 bytes a token never reach a plan.
#[test]
fn facts_nobody_validated_are_refused_before_they_are_sized() {
    let mut model = qwq_32b();
    for l in &mut model.layers[..2] {
        (l.kv_heads, l.head_dim) = (1 << 31, 1 << 31);
        l.q_heads = Fact::Unknown;
        l.position = Fact::Unknown;
    }
    let text = refused(size_memory(&model, SERVED, &verify(32_768, 8 * GIB, GIB)));
    assert!(
        text.starts_with("model.layers: K/V elements per token are"),
        "{text}"
    );
}

/// AIN-10: with prefix reuse off no reuse checkpoint is kept, so none is
/// counted and no stride is asked for; one that is stated is refused.
#[test]
fn a_plan_without_prefix_reuse_counts_no_reuse_checkpoint() {
    let mut op = verify(32_768, 8 * GIB, GIB);
    op.checkpoint_stride = Some(256);
    let with = size_memory(&qwen36(), ORACLE, &op).unwrap();
    op.prefix_reuse = false;
    assert_eq!(
        refused(size_memory(&qwen36(), ORACLE, &op)),
        "intel.memory: a checkpoint stride does nothing with prefix reuse off \
         (prefix_reuse=false, checkpoint_stride=256)"
    );
    op.checkpoint_stride = None;
    let m = size_memory(&qwen36(), ORACLE, &op).unwrap();
    assert_eq!((m.in_flight_snapshots, m.reuse_checkpoints), (2, 0));
    assert_eq!((m.checkpoint_stride, m.snapshot_bytes_per_stride), (0, 0));
    assert_eq!(m.snapshot_count, 2 * m.max_running);
    assert!(!m.prefix_cache && with.prefix_cache);
    assert_eq!(
        with.per_sequence_bytes - m.per_sequence_bytes,
        with.reuse_checkpoints * m.snapshot_bytes
    );
}

#[test]
fn a_recurrent_model_without_a_checkpoint_stride_is_refused_by_name() {
    let op = verify(32_768, 8 * GIB, GIB);
    assert_eq!(
        refused(size_memory(&qwen36(), ORACLE, &op)),
        "checkpoint stride is absent"
    );
    let mut zero = op;
    zero.checkpoint_stride = Some(0);
    assert_eq!(
        refused(size_memory(&qwen36(), ORACLE, &zero)),
        "checkpoint stride is zero"
    );
    // 40 tokens, stride 2 pages (32 tokens): one stride boundary plus one for the rest.
    assert_eq!(reuse_checkpoints(40, 2, PAGE_TOKENS), 2);
    // Shorter than one stride: no boundary fits, one slab is planned all the same.
    assert_eq!(reuse_checkpoints(16, 4, PAGE_TOKENS), 1);
    assert_eq!(reuse_checkpoints(64, 4, PAGE_TOKENS), 1);
}

#[test]
fn contradictions_and_impossible_sizes_are_refused_with_their_values() {
    let model = qwen36();

    let mut op = verify(32_768, 8 * GIB, GIB);
    op.weights_bytes = Some(QWEN36_WEIGHTS);
    assert_eq!(
        refused(resolve(&m1(), &model, &op)),
        "intel.memory: the oracle loads no weights, so verifying takes layer facts only \
         (weights_bytes=20003810181)"
    );

    let mut tight = verify(32_768, 2 * GIB, GIB);
    tight.checkpoint_stride = Some(256);
    assert_eq!(
        refused(resolve(&m1(), &model, &tight)),
        "intel.memory: not one sequence of this context fits (usable_bytes=1073741824, \
         per_sequence_bytes=2000814080, context_tokens=32768)"
    );

    // Three sequences (the count the stride derives) over a 248,320-token
    // vocabulary need 2,979,840 B of logits. The reserve is smaller.
    let mut logits = verify(32_768, 7 * GIB + 2_000_000, 2_000_000);
    logits.checkpoint_stride = Some(256);
    assert_eq!(
        refused(resolve(&m1(), &model, &logits)),
        "intel.memory: the working reserve is smaller than the logits buffer alone \
         (working_reserve_bytes=2000000, logits_bytes=2979840, max_seqs_per_step=3, \
         vocab_size=248320)"
    );

    assert_eq!(
        refused(resolve(&m1(), &model, &verify(0, 8 * GIB, GIB))),
        "intel.memory: context_tokens is zero"
    );
    let text = refused(resolve(&m1(), &model, &verify(u32::MAX, 8 * GIB, GIB)));
    assert!(
        text.starts_with("intel.memory: one sequence would name more pages"),
        "{text}"
    );
}

#[test]
fn a_substrate_class_with_no_parity_receipt_gets_no_kernel() {
    // Not a measured machine. Linux on arm64 has never run the parity script,
    // so nothing may be selected for it.
    let mut uncertified = cloud_x86();
    uncertified.arch = Arch::Arm64;
    assert_eq!(
        refused(resolve(
            &uncertified,
            &qwen36(),
            &verify(32_768, 8 * GIB, GIB)
        )),
        "intel.kernels: no oracle kernel set is eligible (reference-oracle: it holds no parity \
         receipt for substrate class linux/arm64)"
    );
}

#[test]
fn threads_follow_the_core_count_and_never_reach_zero() {
    assert_eq!(thread_plan(&m1()).edge_threads, 6);
    assert_eq!(thread_plan(&cloud_x86()).edge_threads, 2);
    // Not a measured machine: the floor of the rule needs two cores or fewer.
    let mut two = cloud_x86();
    two.logical_cores = 2;
    assert_eq!(thread_plan(&two).edge_threads, 1);
}

/// The planned engine thread count is the inline mode's, which is the one the
/// engine header states as mode 0.
#[test]
fn the_plan_counts_one_engine_thread_for_the_engines_default_mode() {
    assert_eq!(thread_plan(&m1()).engine_threads, 1);
    let header = include_str!("../../../native/rt/rt_abi.h");
    assert!(header.contains("#define RT_COMPLETION_INLINE 0u"));
}

#[test]
fn explicit_units_cannot_make_pages_or_state_free() {
    let mut op = verify(4096, 8 * GIB, GIB);
    op.checkpoint_stride = Some(256);
    let oversized = om_intel::PoolUnits {
        page_bytes: u64::MAX,
        snapshot_bytes: 1,
    };
    assert!(refused(size_memory(&qwen36(), oversized, &op)).contains("overflows u64"));
    for (page_bytes, snapshot_bytes, field) in [
        (0, 0, "page_bytes"),
        (0, 128, "page_bytes"),
        (128, 0, "snapshot_bytes"),
    ] {
        let units = om_intel::PoolUnits {
            page_bytes,
            snapshot_bytes,
        };
        assert!(refused(size_memory(&qwen36(), units, &op)).contains(field));
    }
}

#[test]
fn every_capacity_witness_replays_against_real_models() {
    use om_intel::capacity::{compare, Request};
    for model in [
        qwen36(),
        nemotron_h(),
        muse_glimmer(),
        gemma4_e4b(),
        qwq_32b(),
    ] {
        for context in [4095, 4096, 4097, 32768] {
            let mut op = verify(context, 8 * GIB, GIB);
            op.checkpoint_stride = Some(256);
            let plan = |trial: Request| {
                let test = Operator {
                    context_tokens: trial.context,
                    max_running: trial.width,
                    ..op
                };
                resolve(&m1(), &model, &test)
                    .ok()
                    .map(|a| a.memory.max_running)
            };
            for width in [None, Some(1), Some(1024)] {
                let request = Request { context, width };
                let rows = compare(request, plan(request), Some(1), plan);
                assert!(!rows.is_empty());
                for row in rows {
                    assert_eq!(plan(row.accepted), Some(row.running));
                    if let Some(next) = row.refused {
                        assert_eq!(plan(next), None);
                        let here = row.accepted;
                        assert!(
                            (next.context == here.context + 1 && next.width == here.width)
                                || (next.context == here.context
                                    && next.width == here.width.map(|n| n + 1))
                        );
                    }
                }
            }
        }
    }
}
