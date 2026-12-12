//! AtomaIntelligence on real inputs (ONE_MIND.md §3.4.4, §0.4).
//!
//! Machines: the two hardware records this repository has measured.
//! Models: five architectures whose layer facts the source engine reads from
//! real checkpoint configs (`Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`,
//! `src/rt/testdata/*.json`, asserted in `src/rt/discover.rs`). The facts are
//! INHERITED: they are typed in here by hand until model discovery is ported
//! (hole `H-DISCOVER-01`). No model in this file is made up. Two machine
//! records are, and each is marked where it is built: the substrate class
//! nobody has certified, and a two-core machine for the thread floor.

use om_intel::{
    fit, page_bytes, per_sequence_bytes, resolve, select_kernels, size_memory, thread_plan,
    Evidence, KernelClass, KernelSetId, Note, Operator, Purpose, RuleId, Style, PAGE_TOKENS,
};
use om_ir::model::{Dtype, FfnKind, LayerFacts, LayerKind, ModelFacts};
use om_ir::substrate::{Arch, Backend, Backends, Os, Substrate};
use om_ir::{HoleId, OmError};

const GIB: u64 = 1 << 30;

// ---------------------------------------------------------------- machines

/// The owner's M1, as the probe printed it on 2026-12-12 (§9 R-003).
fn m1() -> Substrate {
    Substrate {
        os: Os::Macos,
        arch: Arch::Arm64,
        logical_cores: 8,
        perf_cores: Some(4),
        memory_bytes: 8_589_934_592,
        page_bytes: 16_384,
        backends: Backends::of(&[Backend::Reference]),
        cpu_name: Some("Apple M1".into()),
    }
}

/// The cloud sandbox of §9 R-001, as the probe printed it on 2026-12-12.
fn cloud_x86() -> Substrate {
    Substrate {
        os: Os::Linux,
        arch: Arch::X86_64,
        logical_cores: 4,
        perf_cores: None,
        memory_bytes: 16_868_585_472,
        page_bytes: 4_096,
        backends: Backends::of(&[Backend::Reference]),
        cpu_name: Some("Intel(R) Xeon(R) Processor @ 2.30GHz".into()),
    }
}

// ------------------------------------------------------------------ models

/// Qwen3.6-35B-A3B (`qwen3_6_moe_text_config.json`): 40 layers, every fourth
/// is global attention (2 K/V heads of 256), the rest gated-delta with
/// 548,864 state elements each; every feed-forward is a sparse MoE; bf16.
fn qwen36() -> ModelFacts {
    let layers = (0..40)
        .map(|i| {
            if (i + 1) % 4 == 0 {
                LayerFacts::full_attention(FfnKind::Moe, 2, 256)
            } else {
                LayerFacts::gated_delta(FfnKind::Moe, 548_864)
            }
        })
        .collect();
    ModelFacts {
        layers,
        vocab_size: 248_320,
        dtype: Dtype::Bf16,
    }
}

/// Resident weights of the 4-bit Qwen3.6-35B-A3B checkpoint as the source
/// states them: 18.63 GiB (`docs/RT_COMPLETION_PLAN.md`).
const QWEN36_WEIGHTS: u64 = 20_003_810_181;

/// Nemotron-H 30B (`nemotron_h_30b_a3b.json`): Mamba2 layers (542,720 state
/// elements), six NoPE attention layers (2 K/V heads of 128) and MoE-only
/// layers, in the config's own pattern string.
fn nemotron_h() -> ModelFacts {
    let layers = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
        .chars()
        .map(|c| match c {
            'M' => LayerFacts::mamba2(FfnKind::None, 542_720),
            '*' => LayerFacts::full_attention(FfnKind::None, 2, 128),
            'E' => LayerFacts::mlp_only(FfnKind::Moe),
            other => panic!("unexpected pattern character {other}"),
        })
        .collect();
    ModelFacts {
        layers,
        vocab_size: 131_072,
        dtype: Dtype::Bf16,
    }
}

/// Gemma 4 E4B (`gemma4_e4b.json`): 42 layers in the pattern five sliding
/// (window 512, 2 K/V heads of 256) then one global (2 K/V heads of 512);
/// the last 18 layers read the pages of the last earlier layer of their kind.
fn gemma4_e4b() -> ModelFacts {
    let first_shared = 42 - 18;
    let kind_at = |i: usize| (i + 1).is_multiple_of(6);
    let mut layers: Vec<LayerFacts> = Vec::new();
    for i in 0..42 {
        let global = kind_at(i);
        let own = if global {
            LayerFacts::full_attention(FfnKind::Dense, 2, 512)
        } else {
            LayerFacts::sliding_attention(FfnKind::Dense, 2, 256, 512)
        };
        if i < first_shared {
            layers.push(own);
        } else {
            let source = (0..first_shared)
                .rev()
                .find(|j| kind_at(*j) == global)
                .expect("both kinds occur among the first 24 layers");
            layers.push(own.reading(source as u32));
        }
    }
    ModelFacts {
        layers,
        vocab_size: 262_144,
        dtype: Dtype::Bf16,
    }
}

/// Muse Glimmer (`muse_glimmer.json`): 52 layers, three sliding (window
/// 2,048) then one global, all with 2 K/V heads of 128.
fn muse_glimmer() -> ModelFacts {
    let layers = (0..52)
        .map(|i| {
            if (i + 1) % 4 == 0 {
                LayerFacts::full_attention(FfnKind::Dense, 2, 128)
            } else {
                LayerFacts::sliding_attention(FfnKind::Dense, 2, 128, 2_048)
            }
        })
        .collect();
    ModelFacts {
        layers,
        vocab_size: 202_048,
        dtype: Dtype::Bf16,
    }
}

/// QwQ-32B (`qwq_32b_qwen2.json`): 64 global-attention layers, 8 K/V heads
/// of 128.
fn qwq_32b() -> ModelFacts {
    ModelFacts {
        layers: vec![LayerFacts::full_attention(FfnKind::Dense, 8, 128); 64],
        vocab_size: 152_064,
        dtype: Dtype::Bf16,
    }
}

fn verify(context_tokens: u32, budget: u64, reserve: u64) -> Operator {
    Operator {
        purpose: Purpose::Verify,
        context_tokens,
        device_budget_bytes: Some(budget),
        working_reserve_bytes: Some(reserve),
        weights_bytes: None,
        max_running: None,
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
    let op = verify(32_768, 8 * GIB, GIB);
    let a = resolve(&m1(), &qwen36(), &op).unwrap();

    assert_eq!(a.class.to_string(), "macos/arm64");
    assert_eq!(a.kernels.set, KernelSetId::ReferenceOracle);
    assert_eq!(a.kernels.class, KernelClass::Oracle);
    assert_eq!(a.kernels.storage, Dtype::F32);
    assert_eq!(a.kernels.receipt, "R-003");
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
    assert_eq!(m.per_sequence_bytes, 2_048 * 655_360 + 2 * 65_863_680);
    assert_eq!(
        (m.max_running, m.max_running_evidence),
        (5, Evidence::Derived)
    );
    assert_eq!(m.max_seqs_per_step, 5);
    assert_eq!(m.snapshot_count, 10);
    assert_eq!(m.page_count, 10_463);
    assert_eq!(m.logits_bytes, 5 * 248_320 * 4);
    // The pool the plan describes fits the budget it was given.
    let held = m.page_count as u64 * m.page_bytes + m.snapshot_count as u64 * m.snapshot_bytes;
    assert!(held <= m.usable_bytes && m.usable_bytes - held < m.page_bytes);
    // It holds every running sequence at full context.
    assert!(m.page_count as u64 >= m.max_running as u64 * 2_048);

    assert_eq!(
        a.notes,
        vec![
            Note::StorageDiffers {
                model: Dtype::Bf16,
                stored: Dtype::F32
            },
            Note::NoRestorePoints,
        ]
    );

    // Every rule of the table shows up on some value.
    let values = a.values();
    for rule in RuleId::ALL {
        assert!(
            values.iter().any(|v| v.rule == *rule),
            "{rule} produced no value"
        );
    }
    assert_eq!(values[13].to_string(), "page_count=10463 [AI-P2 derived]");
    assert_eq!(values[6].to_string(), "page_tokens=16 [AI-P1 inherited]");

    assert_eq!(
        resolve(&m1(), &qwen36(), &op).unwrap(),
        a,
        "resolving is pure"
    );
}

#[test]
fn an_operator_who_asks_for_fewer_sequences_gets_them_and_the_rest_becomes_pages() {
    let mut op = verify(32_768, 8 * GIB, GIB);
    op.max_running = Some(2);
    let m = resolve(&m1(), &qwen36(), &op).unwrap().memory;
    assert_eq!(
        (m.max_running, m.max_running_evidence),
        (2, Evidence::Declared)
    );
    assert_eq!(m.snapshot_count, 4);
    assert_eq!(m.page_count, 11_066);

    op.max_running = Some(6);
    assert_eq!(
        refused(resolve(&m1(), &qwen36(), &op)),
        "intel.memory: max_running does not fit (asked=6, fits=5, usable_bytes=7516192768, \
         per_sequence_bytes=1473904640)"
    );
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
    assert_eq!(a.kernels.receipt, "R-001");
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
                stored: Dtype::F32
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

#[test]
fn a_mamba_hybrid_is_sized_from_its_state_and_its_few_attention_layers() {
    let a = resolve(
        &cloud_x86(),
        &nemotron_h(),
        &verify(32_768, 16_868_585_472, GIB),
    )
    .unwrap();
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
    assert_eq!(a.memory.snapshot_count, 2 * a.memory.max_running);
}

// ------------------------------------------------- refusals and holes, loud

#[test]
fn serving_is_a_hole_on_every_machine_because_no_throughput_kernel_is_registered() {
    for machine in [m1(), cloud_x86()] {
        let mut op = verify(32_768, 8 * GIB, GIB);
        op.purpose = Purpose::Serve;
        op.weights_bytes = Some(QWEN36_WEIGHTS);
        assert_eq!(
            resolve(&machine, &qwen36(), &op),
            Err(OmError::hole(HoleId::Kernel01))
        );
        assert_eq!(
            select_kernels(&machine, &qwen36(), Purpose::Serve),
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
    };
    assert_eq!(
        refused(size_memory(&qwen36(), Dtype::Bf16, &op)),
        "intel.memory: the model does not fit the device budget (device_budget_bytes=8589934592, \
         weights_bytes=20003810181, working_reserve_bytes=1073741824)"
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
        size_memory(&model, Dtype::Bf16, &op),
        Err(OmError::hole(HoleId::Discover01)),
        "serving needs the checkpoint's resident bytes"
    );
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

    assert_eq!(
        refused(resolve(&m1(), &model, &verify(32_768, 2 * GIB, GIB))),
        "intel.memory: not one sequence of this context fits (usable_bytes=1073741824, \
         per_sequence_bytes=1473904640, context_tokens=32768)"
    );

    // The logits of five sequences over a 248,320-token vocabulary need 4,966,400 B.
    assert_eq!(
        refused(resolve(
            &m1(),
            &model,
            &verify(32_768, 7 * GIB + 4_000_000, 4_000_000)
        )),
        "intel.memory: the working reserve is smaller than the logits buffer alone \
         (working_reserve_bytes=4000000, logits_bytes=4966400, max_seqs_per_step=5, \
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
