//! The kernel network on the five real architectures model discovery reads
//! from the configuration extracts in `crates/om-discover/testdata`
//! (`Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`, architecture fields only):
//! what each needs (K-R7), what this build holds for it, and which
//! speculation options may reach the regulator.
//!
//! Provenance: written in this repository (first added in commit df65d19,
//! 2026-12-13, "Kernel network: typed operations and bands, one pure
//! selection rule, and the speculation enumerator").

use om_discover::from_config_json;
use om_engine_ir::fact::Fact;
use om_engine_ir::ids::Phase;
use om_engine_ir::kernel::{
    Band, Capability, ContextSpan, DequantForm, Device, Family, KernelVariant, KindSet, Operation,
    RowInvariance, RowSpan, WeightAccept,
};
use om_engine_ir::model::{Dtype, FfnKind, LayerKind, ModelFacts, WeightFormat};
use om_engine_ir::substrate::{
    Accelerator, AcceleratorArch, AcceleratorKind, Arch, ArchId, Backend, Backends, Os, Substrate,
};
use om_intel::kernels::{
    bind, bind_bands, bound_storage, choices, coverage, needs, select, Ask, Cost, Entry, Machine,
    Need, NeedsRefusal, Registry, Unfit, VARIANTS,
};
use om_intel::speculation::{speculation_options, Candidate, Pass, Refusal, Why};
use om_intel::{
    select_kernels, KernelClass, KernelPlan, KernelSetId, Purpose, Storage, SubstrateClass,
};
use om_ir::q32::Q32_31;
use om_regulator::ir::regulator::{Decision, DecisionPoint, PlanAction, PlanCost, PlanOption};
mod real_models;
use om_ir::{HoleId, OmError};
use real_models::{cloud_x86, m1};

const EXTRACTS: [(&str, &str); 5] = [
    (
        "qwen36",
        include_str!("../../om-discover/testdata/qwen3_6_moe_text_config.json"),
    ),
    (
        "nemotron",
        include_str!("../../om-discover/testdata/nemotron_h_30b_a3b.json"),
    ),
    (
        "gemma4",
        include_str!("../../om-discover/testdata/gemma4_e4b.json"),
    ),
    (
        "muse",
        include_str!("../../om-discover/testdata/muse_glimmer.json"),
    ),
    (
        "qwq",
        include_str!("../../om-discover/testdata/qwq_32b_qwen2.json"),
    ),
];

fn on(substrate: &Substrate) -> Machine<'_> {
    Machine {
        substrate,
        accelerator: None,
    }
}

fn shipped() -> Registry<'static> {
    Registry::shipped().unwrap()
}

fn facts(name: &str) -> ModelFacts {
    let json = EXTRACTS
        .iter()
        .find(|(n, _)| *n == name)
        .unwrap_or_else(|| panic!("no extract named {name}"))
        .1;
    from_config_json(json)
        .unwrap_or_else(|e| panic!("{e}"))
        .facts()
}

/// (operation, layers that need it, needed once more by the model).
fn shape(model: &ModelFacts) -> Vec<(Operation, usize, bool)> {
    needs(model)
        .unwrap()
        .into_iter()
        .map(|n| (n.operation, n.layers.len(), n.model_level))
        .collect()
}

#[test]
fn each_real_architecture_needs_the_operations_its_layers_state() {
    use Operation::*;
    // Qwen3.6-35B-A3B: 30 gated-delta and 10 full-attention layers, each
    // with a sparse feed-forward part.
    assert_eq!(
        shape(&facts("qwen36")),
        vec![
            (Embed, 0, true),
            (Norm, 40, true),
            (Linear, 40, false),
            (Position, 10, false),
            (AttentionPaged, 10, false),
            (GatedDeltaUpdate, 30, false),
            (MoeRoute, 40, false),
            (MoeExperts, 40, false),
            (Head, 0, true),
            (Activation, 40, false),
            (Sample, 0, true),
        ]
    );
    // Nemotron-H: Mamba2 and position-free attention blocks with no
    // feed-forward of their own (29 `linear`), and 23 feed-forward-only
    // blocks that are sparse.
    assert_eq!(
        shape(&facts("nemotron")),
        vec![
            (Embed, 0, true),
            (Norm, 52, true),
            (Linear, 29, false),
            (AttentionPaged, 6, false),
            (Mamba2Update, 23, false),
            (MoeRoute, 23, false),
            (MoeExperts, 23, false),
            (Head, 0, true),
            (Activation, 23, false),
            (Sample, 0, true),
        ]
    );
    // Gemma 4 E4B: 35 sliding and 7 global attention layers, all rotary.
    assert_eq!(
        shape(&facts("gemma4")),
        vec![
            (Embed, 0, true),
            (Norm, 42, true),
            (Linear, 42, false),
            (Position, 42, false),
            (AttentionPaged, 7, false),
            (AttentionSliding, 35, false),
            (Head, 0, true),
            (Activation, 42, false),
            (Sample, 0, true),
        ]
    );
    // Muse Glimmer: its 13 global layers state no rotation.
    assert_eq!(
        shape(&facts("muse")),
        vec![
            (Embed, 0, true),
            (Norm, 52, true),
            (Linear, 52, false),
            (Position, 39, false),
            (AttentionPaged, 13, false),
            (AttentionSliding, 39, false),
            (Head, 0, true),
            (Activation, 52, false),
            (Sample, 0, true),
        ]
    );
    // QwQ-32B: a plain dense transformer.
    assert_eq!(
        shape(&facts("qwq")),
        vec![
            (Embed, 0, true),
            (Norm, 64, true),
            (Linear, 64, false),
            (Position, 64, false),
            (AttentionPaged, 64, false),
            (Head, 0, true),
            (Activation, 64, false),
            (Sample, 0, true),
        ]
    );
}

#[test]
fn needs_name_the_layers_in_ascending_order_and_each_layer_once_per_operation() {
    for (name, _) in EXTRACTS {
        let model = facts(name);
        for need in needs(&model).unwrap() {
            assert!(
                need.layers.windows(2).all(|w| w[0] < w[1]),
                "{name} {}",
                need.operation
            );
            assert!(need
                .layers
                .iter()
                .all(|l| usize::from(*l) < model.layers.len()));
        }
    }
}

#[test]
fn an_attention_layer_with_no_stated_position_scheme_is_refused_by_layer() {
    let mut model = facts("qwq");
    model.layers[5].position = Fact::Unknown;
    let e = needs(&model).unwrap_err();
    assert_eq!(e, NeedsRefusal::PositionNotStated { layer: 5 });
    assert_eq!(e.hole(), Some(HoleId::Discover01));
    assert_eq!(
        e.to_string(),
        "intel.kernel.needs: layer 5 does not state its position scheme, so whether it needs \
         the position transform is not known (H-DISCOVER-01)"
    );
}

/// A weight format stated for these tests: affine, 8 bits, groups of 64,
/// float16 scales and biases. The extracts have no weight file, so discovery
/// reads no format from them.
const Q8: WeightFormat = WeightFormat::Affine {
    bits: 8,
    group_size: 64,
    scale: Dtype::F16,
    bias: Dtype::F16,
};

#[test]
fn each_need_carries_the_format_the_facts_state_for_its_own_kind_of_tensor() {
    for (name, _) in EXTRACTS {
        // As read from the extract: no weight file, so nothing is stated for
        // any operation that reads weights.
        let mut model = facts(name);
        assert_eq!(model.numerics.weights, Fact::Unknown, "{name}");
        for need in needs(&model).unwrap() {
            let expected = if need.operation.reads_weights() {
                Fact::Unknown
            } else {
                Fact::NotApplicable
            };
            assert_eq!(need.weights, expected, "{name} {}", need.operation);
        }
        // With a checkpoint-wide format stated, the weight matrices carry it
        // and a normalisation still carries none: its weights are vectors an
        // affine checkpoint keeps unquantized, in a type no fact holds.
        for stated in [Q8, WeightFormat::Dense(Dtype::Bf16)] {
            model.numerics.weights = Fact::Known(stated);
            for need in needs(&model).unwrap() {
                let expected = match need.operation {
                    Operation::Norm => Fact::Unknown,
                    o if o.reads_weights() => Fact::Known(stated),
                    _ => Fact::NotApplicable,
                };
                assert_eq!(need.weights, expected, "{name} {}", need.operation);
            }
        }
    }
}

#[test]
fn a_norm_kernel_is_not_chosen_while_the_facts_state_no_format_for_norm_weights() {
    // A stand-in NO BUILD SHIPS: an entry that would read dense float16
    // normalisation weights. With the checkpoint stated affine, the
    // checkpoint's format is not put on the norm (which would set the entry
    // aside for reading another format); the answer is that the fact is
    // missing, and the hole is discovery's.
    let substrate = cloud_x86();
    let mut model = facts("qwq");
    model.numerics.weights = Fact::Known(Q8);
    let norm = needs(&model)
        .unwrap()
        .into_iter()
        .find(|n| n.operation == Operation::Norm)
        .unwrap();
    let entries = [Entry {
        operations: &[Operation::Norm],
        weights: WeightAccept::Dense(&[Dtype::F16]),
        stores: Storage::NONE,
        ..STAND
    }];
    let registry = Registry::new(&entries).unwrap();
    let band = Band::of(Phase::Decode, 1, 8192).unwrap();
    let covered = coverage(
        &registry,
        &on(&substrate),
        std::slice::from_ref(&norm),
        Purpose::Verify,
        band,
    );
    let missing = covered[0].answer.as_ref().unwrap_err();
    assert_eq!(
        missing.set_aside,
        vec![(KernelVariant::ReferenceAttention, Unfit::WeightsUnknown)]
    );
    assert_eq!(missing.hole(), HoleId::Discover01);
    // Stated, the same entry is chosen.
    let stated = Need {
        weights: Fact::Known(WeightFormat::Dense(Dtype::F16)),
        ..norm
    };
    let covered = coverage(&registry, &on(&substrate), &[stated], Purpose::Verify, band);
    assert!(covered[0].answer.is_ok());
}

#[test]
fn this_build_holds_attention_and_position_for_every_architecture_and_nothing_else() {
    let held = [
        (Operation::Position, KernelVariant::ReferencePosition),
        (Operation::AttentionPaged, KernelVariant::ReferenceAttention),
        (
            Operation::AttentionSliding,
            KernelVariant::ReferenceAttention,
        ),
    ];
    for substrate in [cloud_x86(), m1()] {
        for (name, _) in EXTRACTS {
            let model = facts(name);
            for (phase, rows) in [(Phase::Decode, 1), (Phase::PrefillChunk, 512)] {
                let band = Band::of(phase, rows, 32_768).unwrap();
                let rows = coverage(
                    &shipped(),
                    &on(&substrate),
                    &needs(&model).unwrap(),
                    Purpose::Verify,
                    band,
                );
                assert!(!rows.is_empty());
                for c in rows {
                    let expected = held
                        .iter()
                        .find(|(o, _)| *o == c.need.operation)
                        .map(|(_, v)| *v);
                    match (&c.answer, expected) {
                        (Ok(entry), Some(e)) => assert_eq!(entry.variant, e, "{name}"),
                        (Err(n), None) => {
                            assert_eq!(n.hole(), HoleId::Kernel01, "{name}");
                            // Only the served MLX kernels, which are not the
                            // oracle, are registered for it.
                            assert!(n.set_aside.iter().all(|(_, why)| matches!(
                                why,
                                Unfit::Class {
                                    is: KernelClass::Throughput,
                                    wanted: KernelClass::Oracle
                                }
                            )));
                            assert_eq!(n.band, band);
                        }
                        other => panic!("{name} {}: {other:?}", c.need.operation),
                    }
                }
            }
        }
    }
}

#[test]
fn no_real_architecture_binds_and_the_refusal_names_the_first_missing_operation() {
    let substrate = cloud_x86();
    let band = Band::of(Phase::Decode, 1, 8192).unwrap();
    for (name, _) in EXTRACTS {
        let e = bind(
            &shipped(),
            &on(&substrate),
            &needs(&facts(name)).unwrap(),
            Purpose::Verify,
            band,
        )
        .unwrap_err();
        // The typed refusal: the operation, the band and the hole, not text.
        assert_eq!(e.operation, Operation::Embed, "{name}");
        assert_eq!(e.band, band);
        assert_eq!(e.hole(), HoleId::Kernel01);
        assert!(e.unranked.is_empty());
        assert_eq!(
            e.to_string(),
            "intel.kernel: no oracle variant for embed in band [decode rows=1 \
             context=4097..=8192 id=0x604d] (hole=H-KERNEL-01, mlx-embed: it is of class \
             throughput, and the purpose needs class oracle)",
            "{name}"
        );
    }
}

#[test]
fn a_substrate_class_with_no_parity_receipt_holds_nothing() {
    // Linux on arm64: the parity script has never run there.
    let mut substrate = cloud_x86();
    substrate.arch = Arch::Arm64;
    let band = Band::of(Phase::Decode, 1, 8192).unwrap();
    let rows = coverage(
        &shipped(),
        &on(&substrate),
        &needs(&facts("qwq")).unwrap(),
        Purpose::Verify,
        band,
    );
    assert!(rows.iter().all(|c| c.answer.is_err()));
    let attention = rows
        .iter()
        .find(|c| c.need.operation == Operation::AttentionPaged)
        .unwrap();
    assert_eq!(
        attention.answer.as_ref().unwrap_err().to_string(),
        "intel.kernel: no oracle variant for attention_paged in band [decode rows=1 \
         context=4097..=8192 id=0x604d] (hole=H-KERNEL-01, reference-attention: it holds no \
         parity receipt for substrate class linux/arm64; mlx-sdpa: it is of class throughput, \
         and the purpose needs class oracle; rt-paged-sdpa: it is of class throughput, and the \
         purpose needs class oracle)"
    );
    // mlx-sdpa and rt-paged-sdpa are two entries each; set aside for one
    // reason, each is named once.
    let none = attention.answer.as_ref().unwrap_err();
    for (i, pair) in none.set_aside.iter().enumerate() {
        assert!(
            !none.set_aside[i + 1..].contains(pair),
            "named twice: {pair:?}"
        );
    }
}

// ------------------------------------------------------------ speculation

fn alone(context_tokens: u32) -> Pass {
    Pass {
        purpose: Purpose::Verify,
        context_tokens,
        other_rows: 0,
        other_context_tokens: 0,
    }
}

fn drafts(lens: impl IntoIterator<Item = u8>) -> Vec<Candidate> {
    lens.into_iter()
        .map(|draft_len| Candidate {
            draft_len,
            lanes: 0,
        })
        .collect()
}

#[test]
fn on_the_shipped_registry_no_real_model_can_step_so_there_is_nothing_to_offer() {
    let substrate = cloud_x86();
    for (name, _) in EXTRACTS {
        let e = speculation_options(
            &shipped(),
            &on(&substrate),
            &needs(&facts(name)).unwrap(),
            &alone(1000),
            &drafts(1..=16),
        )
        .unwrap_err();
        // The typed refusal: the default step itself (one decode row at a
        // context of 1001) has an operation with no variant, and the hole is
        // carried as an id, not as text.
        let Refusal::CannotStep(missing) = &e else {
            panic!("{name}: {e:?}");
        };
        assert_eq!(missing.operation, Operation::Embed);
        assert_eq!(missing.band, Band::of(Phase::Decode, 1, 1001).unwrap());
        assert_eq!(e.hole(), Some(HoleId::Kernel01), "{name}");
        assert_eq!(
            e.to_string(),
            "intel.kernel: no oracle variant for embed in band [decode rows=1 \
             context=513..=1024 id=0x604a] (hole=H-KERNEL-01, mlx-embed: it is of class \
             throughput, and the purpose needs class oracle)",
            "{name}"
        );
    }
}

// NO BUILD SHIPS what follows. The shipped registry holds no oracle weight
// kernel and no oracle verify kernel, so for `Purpose::Verify` it cannot reach
// any outcome of the enumerator but "cannot step". The
// entries below are made for the tests of the enumerator's rule. They
// describe no kernel, hold no parity receipt and are shown row-invariant by
// no test, and each of their strings says so, so that a refusal printed from
// them cannot be read as a claim about ledger rows R-001 or R-003. They
// borrow the two variant ids there are, because the ids are a closed set of
// the kernels in `native/`. No result is drawn from them beyond "the
// enumerator offers exactly what its four conditions allow".

const NO_PARITY_RUN: &str = "none: a test stand-in, no parity run";
const NO_TEST: &str = "none: a test stand-in, shown by no test";

const STAND: Entry = Entry {
    variant: KernelVariant::ReferenceAttention,
    family: Family::Own,
    class: KernelClass::Oracle,
    backend: Backend::Reference,
    device: Device::Cpu,
    capability: Capability::None,
    operations: &[Operation::AttentionPaged, Operation::AttentionSliding],
    layer_kinds: KindSet::ALL,
    phases: Phase::ALL,
    rows: RowSpan::ANY,
    context: ContextSpan::ANY,
    weights: WeightAccept::ReadsNone,
    form: None,
    element: Dtype::F32,
    stores: Storage {
        kv: Some(Dtype::F32),
        state: None,
    },
    row_invariance: RowInvariance::Proven { evidence: NO_TEST },
    certified: &[
        (
            SubstrateClass {
                os: Os::Linux,
                arch: Arch::X86_64,
            },
            NO_PARITY_RUN,
        ),
        (
            SubstrateClass {
                os: Os::Macos,
                arch: Arch::Arm64,
            },
            NO_PARITY_RUN,
        ),
    ],
    costs: &[],
};

const MATRICES: &[Operation] = &[
    Operation::Embed,
    Operation::Linear,
    Operation::MoeRoute,
    Operation::MoeExperts,
    Operation::Head,
];

/// The positions of [`stand_in`]'s entries.
const WEIGHTLESS: usize = 0;
const NORM: usize = 1;
const DECODE: usize = 2;
const VERIFY: usize = 3;

/// Four entries standing for a complete kernel set:
///
/// - `WEIGHTLESS`: every operation that reads no weights, in every phase;
/// - `NORM`: the normalisation, reading dense float16 weights, in every phase;
/// - `DECODE`: the weight matrices in prefill and decode;
/// - `VERIFY`: the weight matrices in the verify phase, up to `verify_rows`.
///
/// The first three carry the attention reference's id and the last the
/// position reference's, stated bit-equal to the first's family.
fn stand_in(verify_rows: u32) -> Vec<Entry> {
    let matrices = Entry {
        operations: MATRICES,
        weights: WeightAccept::Affine {
            bits: 8,
            group_size: 64,
            scale: Dtype::F16,
            bias: Dtype::F16,
        },
        form: Some(DequantForm::Factored),
        stores: Storage::NONE,
        ..STAND
    };
    vec![
        Entry {
            operations: &[
                Operation::Position,
                Operation::AttentionPaged,
                Operation::AttentionSliding,
                Operation::GatedDeltaUpdate,
                Operation::Mamba2Update,
                Operation::Activation,
                Operation::Sample,
            ],
            stores: Storage {
                kv: Some(Dtype::F32),
                state: Some(Dtype::F32),
            },
            ..STAND
        },
        Entry {
            operations: &[Operation::Norm],
            weights: WeightAccept::Dense(&[Dtype::F16]),
            stores: Storage::NONE,
            ..STAND
        },
        Entry {
            phases: &[Phase::PrefillChunk, Phase::Decode],
            ..matrices
        },
        Entry {
            variant: KernelVariant::ReferencePosition,
            family: Family::EqualTo {
                variant: KernelVariant::ReferenceAttention,
                evidence: NO_TEST,
            },
            phases: &[Phase::Verify],
            rows: RowSpan {
                min: 1,
                max: verify_rows,
            },
            ..matrices
        },
    ]
}

/// The needs of a real architecture with a format stated for every kind of
/// tensor: `Q8` for the weight matrices, and dense float16 for the
/// normalisation weights, which no fact carries today (the test above) and
/// which is put on the need here by hand, as a later discovery would.
fn stored(name: &str) -> Vec<Need> {
    let mut model = facts(name);
    model.numerics.weights = Fact::Known(Q8);
    let mut all = needs(&model).unwrap();
    for need in &mut all {
        if need.operation == Operation::Norm {
            assert_eq!(need.weights, Fact::Unknown);
            need.weights = Fact::Known(WeightFormat::Dense(Dtype::F16));
        }
    }
    all
}

fn offered_drafts(
    entries: &[Entry],
    needs: &[Need],
    pass: &Pass,
    lens: impl IntoIterator<Item = u8>,
) -> (Vec<u8>, Vec<(u8, Why)>) {
    let substrate = cloud_x86();
    let registry = Registry::new(entries).unwrap();
    let got = speculation_options(&registry, &on(&substrate), needs, pass, &drafts(lens)).unwrap();
    (
        got.offered.iter().map(|o| o.candidate.draft_len).collect(),
        got.withheld
            .into_iter()
            .map(|w| (w.candidate.draft_len, w.why))
            .collect(),
    )
}

#[test]
fn the_enumerator_offers_exactly_the_draft_lengths_whose_band_is_covered() {
    let substrate = cloud_x86();
    let needs = stored("qwen36");
    let entries = stand_in(8);
    let registry = Registry::new(&entries).unwrap();
    // Alone: a draft of L is a verify pass of 1 + L rows; the stand-in
    // serves verify up to 8 rows, so L = 1..=7 are offered and 8.. are not.
    let got = speculation_options(
        &registry,
        &on(&substrate),
        &needs,
        &alone(1000),
        &drafts(1..=16),
    )
    .unwrap();
    let offered: Vec<u8> = got.offered.iter().map(|o| o.candidate.draft_len).collect();
    assert_eq!(offered, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(got.offered[0].candidate, Candidate::NONE);
    assert_eq!(got.offered[0].band.phase(), Phase::Decode);
    for o in &got.offered[1..] {
        assert_eq!(o.band.phase(), Phase::Verify);
        let rows = 1 + u32::from(o.candidate.draft_len);
        assert_eq!(o.band.rows().range(), (rows, rows));
    }
    let withheld: Vec<u8> = got.withheld.iter().map(|w| w.candidate.draft_len).collect();
    assert_eq!(withheld, (8..=16).collect::<Vec<u8>>());
    let Why::NoVariant { band, missing } = &got.withheld[0].why else {
        panic!("{:?}", got.withheld[0].why);
    };
    assert_eq!(band.rows().range(), (9, 9));
    assert_eq!(missing.operation, Operation::Embed);
    assert_eq!(missing.hole(), HoleId::Kernel01);
    assert_eq!(
        got.withheld[0].why.to_string(),
        "intel.kernel: no oracle variant for embed in band [verify rows=9 context=513..=1024 \
         id=0x724a] (hole=H-KERNEL-01, reference-attention: it does not run in the verify phase; \
         reference-position: it serves rows 1..=8, which do not hold the band's rows)"
    );
    // Four other rows in the plan: the pass is 4 + 1 + L rows, so only
    // L = 1..=3 still fit the same 8 rows.
    let shared = Pass {
        other_rows: 4,
        other_context_tokens: 200,
        ..alone(1000)
    };
    let got =
        speculation_options(&registry, &on(&substrate), &needs, &shared, &drafts(1..=16)).unwrap();
    let offered: Vec<u8> = got.offered.iter().map(|o| o.candidate.draft_len).collect();
    assert_eq!(offered, vec![0, 1, 2, 3]);
    assert_eq!(got.offered[0].band.rows().range(), (5, 5));
}

#[test]
fn the_band_context_is_the_longest_any_sequence_of_the_pass_reaches() {
    let substrate = cloud_x86();
    let needs = stored("qwq");
    let entries = stand_in(32);
    let registry = Registry::new(&entries).unwrap();
    let shared = Pass {
        other_rows: 1,
        other_context_tokens: 40_000,
        ..alone(1000)
    };
    let got =
        speculation_options(&registry, &on(&substrate), &needs, &shared, &drafts([4])).unwrap();
    assert_eq!(got.offered.len(), 2);
    for o in &got.offered {
        assert_eq!(o.band.context().range(), (32_769, 65_536));
    }
    // Alone at 1020 tokens: no draft ends at 1021 (octave to 1024); a draft
    // of 4 ends at 1025, in the next octave.
    let got = speculation_options(
        &registry,
        &on(&substrate),
        &needs,
        &alone(1020),
        &drafts([4]),
    )
    .unwrap();
    assert_eq!(got.offered[0].band.context().range(), (513, 1024));
    assert_eq!(got.offered[1].band.context().range(), (1025, 2048));
}

#[test]
fn a_verify_pass_wider_than_32_rows_is_offered_only_when_shown_row_invariant() {
    // The reviewer's first counterexample. The weight matrices' verify
    // variant is shown row-invariant up to 32 rows and not shown above. The
    // list passes the registry check.
    let needs = stored("qwen36");
    let mut entries = stand_in(32);
    entries.push(Entry {
        rows: RowSpan { min: 33, max: 64 },
        row_invariance: RowInvariance::NotShown,
        ..entries[VERIFY]
    });
    // Thirty other rows: a draft of 1 is a verify pass of 32 rows, a draft
    // of 2 one of 33, a draft of 3 one of 34.
    let pass = Pass {
        other_rows: 30,
        other_context_tokens: 100,
        ..alone(100)
    };
    let (offered, withheld) = offered_drafts(&entries, &needs, &pass, [1, 2, 3]);
    assert_eq!(offered, vec![0, 1]);
    assert_eq!(withheld.len(), 2);
    for (draft_len, why) in &withheld {
        let Why::NoVariant { band, missing } = why else {
            panic!("draft {draft_len}: {why:?}");
        };
        assert_eq!(band.phase(), Phase::Verify);
        assert_eq!(band.rows().range(), (33, 64));
        assert!(
            missing
                .set_aside
                .contains(&(KernelVariant::ReferencePosition, Unfit::NotRowInvariant)),
            "{missing}"
        );
    }
    // Shown row-invariant at that width, the same drafts are offered.
    let wide = entries.len() - 1;
    entries[wide].row_invariance = RowInvariance::Proven { evidence: NO_TEST };
    let (offered, withheld) = offered_drafts(&entries, &needs, &pass, [1, 2, 3]);
    assert_eq!(offered, vec![0, 1, 2, 3]);
    assert!(withheld.is_empty());
}

#[test]
fn a_draft_is_withheld_when_the_decode_steps_it_stands_for_are_not_row_invariant() {
    // Forty other rows: the decode pass has 41 rows, above the 32 K-R2 binds,
    // so a variant not shown row-invariant may run the default step. A
    // verify pass cannot then be shown to equal those decode steps.
    let needs = stored("gemma4");
    let mut entries = stand_in(u32::MAX);
    entries[DECODE].row_invariance = RowInvariance::NotShown;
    let pass = Pass {
        other_rows: 40,
        other_context_tokens: 100,
        ..alone(100)
    };
    let (offered, withheld) = offered_drafts(&entries, &needs, &pass, [1, 2]);
    assert_eq!(offered, vec![0], "the default step itself runs");
    let decode_band = Band::of(Phase::Decode, 41, 101).unwrap();
    for (draft_len, why) in &withheld {
        assert_eq!(
            *why,
            Why::NotRowInvariant {
                band: decode_band,
                operation: Operation::Embed,
                variant: KernelVariant::ReferenceAttention,
            },
            "draft {draft_len}"
        );
    }
    assert_eq!(withheld.len(), 2);
    assert_eq!(
        withheld[0].1.to_string(),
        "embed is computed by reference-attention in band [decode rows=33..=64 context=65..=128 \
         id=0x6847], which is not shown to be row-invariant, so the verify pass is not shown to \
         equal the decode steps it stands for (K-R2)"
    );
    // The same set shown row-invariant offers both.
    entries[DECODE].row_invariance = RowInvariance::Proven { evidence: NO_TEST };
    let (offered, withheld) = offered_drafts(&entries, &needs, &pass, [1, 2]);
    assert_eq!(offered, vec![0, 1, 2]);
    assert!(withheld.is_empty());
}

#[test]
fn a_draft_is_withheld_when_decode_and_verify_variants_are_of_two_families() {
    // The reviewer's second counterexample: the weight matrices are computed
    // by one variant in decode and by another in verify, each row-invariant,
    // and nothing says the two give the same bits. The list passes the
    // registry check.
    let needs = stored("qwen36");
    let mut entries = stand_in(32);
    entries[VERIFY].family = Family::Own;
    assert_eq!(
        entries[DECODE].family_name(),
        KernelVariant::ReferenceAttention
    );
    assert_eq!(
        entries[VERIFY].family_name(),
        KernelVariant::ReferencePosition
    );
    let (offered, withheld) = offered_drafts(&entries, &needs, &alone(1000), [2, 5]);
    assert_eq!(offered, vec![0]);
    assert_eq!(
        withheld[0].1,
        Why::FamiliesDiffer {
            operation: Operation::Embed,
            decode_band: Band::of(Phase::Decode, 1, 1001).unwrap(),
            decode: KernelVariant::ReferenceAttention,
            decode_family: KernelVariant::ReferenceAttention,
            verify_band: Band::of(Phase::Verify, 3, 1003).unwrap(),
            verify: KernelVariant::ReferencePosition,
            verify_family: KernelVariant::ReferencePosition,
        }
    );
    assert_eq!(withheld.len(), 2);
    assert_eq!(
        withheld[0].1.to_string(),
        "embed is computed by reference-attention (family reference-attention) in band [decode \
         rows=1 context=513..=1024 id=0x604a] and by reference-position (family \
         reference-position) in band [verify rows=3 context=513..=1024 id=0x70ca], and two \
         families are not shown to give the same bits (K-R2)"
    );
    // Stated bit-equal to the decode variant's family, with evidence named,
    // the same drafts are offered: `stand_in` as it is built.
    let (offered, withheld) = offered_drafts(&stand_in(32), &needs, &alone(1000), [2, 5]);
    assert_eq!(offered, vec![0, 2, 5]);
    assert!(withheld.is_empty());
}

#[test]
fn every_decode_step_a_draft_stands_for_is_compared_also_past_a_context_octave() {
    // At 1020 tokens a draft of 3 stands for decode steps ending at 1021 to
    // 1024, one octave; a draft of 4 adds a step ending at 1025, the next
    // octave, where another variant computes the weight matrices.
    let needs = stored("qwq");
    let mut entries = stand_in(32);
    entries[VERIFY] = Entry {
        variant: KernelVariant::ReferenceAttention,
        family: Family::Own,
        ..entries[VERIFY]
    };
    entries[DECODE].context = ContextSpan { min: 0, max: 1024 };
    let far = Entry {
        variant: KernelVariant::ReferencePosition,
        context: ContextSpan {
            min: 1025,
            max: u32::MAX,
        },
        ..entries[DECODE]
    };
    entries.push(far);
    let (offered, withheld) = offered_drafts(&entries, &needs, &alone(1020), [3, 4]);
    assert_eq!(offered, vec![0, 3]);
    assert_eq!(
        withheld,
        vec![(
            4,
            Why::FamiliesDiffer {
                operation: Operation::Embed,
                decode_band: Band::of(Phase::Decode, 1, 1025).unwrap(),
                decode: KernelVariant::ReferencePosition,
                decode_family: KernelVariant::ReferencePosition,
                verify_band: Band::of(Phase::Verify, 5, 1025).unwrap(),
                verify: KernelVariant::ReferenceAttention,
                verify_family: KernelVariant::ReferenceAttention,
            }
        )]
    );
    // With no variant at all for the later decode step, the draft is
    // withheld for that: the steps it stands for cannot all be computed.
    entries.pop();
    let (offered, withheld) = offered_drafts(&entries, &needs, &alone(1020), [3, 4]);
    assert_eq!(offered, vec![0, 3]);
    let (draft_len, Why::NoVariant { band, missing }) = &withheld[0] else {
        panic!("{withheld:?}");
    };
    assert_eq!(*draft_len, 4);
    assert_eq!(*band, Band::of(Phase::Decode, 1, 1025).unwrap());
    assert_eq!(missing.operation, Operation::Embed);
    assert!(
        withheld[0]
            .1
            .to_string()
            .starts_with("a decode step the draft stands for cannot be computed: intel.kernel: no"),
        "{}",
        withheld[0].1
    );
}

/// The decode steps a draft of L stands for end at 1 to 1 + L tokens past the
/// context: none ends at or before the context itself, and the first is named
/// first.
#[test]
fn a_draft_stands_for_no_decode_step_before_the_pass_it_replaces() {
    let needs = stored("qwq");
    // From 1024 tokens the steps end in the octave from 1025, which this set
    // serves; it has no decode variant for a step that ends at 1024 or before.
    let mut entries = stand_in(32);
    entries[DECODE].context = ContextSpan {
        min: 1025,
        max: u32::MAX,
    };
    let (offered, withheld) = offered_drafts(&entries, &needs, &alone(1024), 1..=16);
    assert_eq!(offered, (0..=16).collect::<Vec<u8>>(), "{withheld:?}");
    // An empty context takes the largest draft too.
    entries[DECODE].context = ContextSpan::ANY;
    let (offered, _) = offered_drafts(&entries, &needs, &alone(0), [16]);
    assert_eq!(offered, [0, 16]);
}

#[test]
fn a_weight_kernel_not_shown_row_invariant_makes_every_step_a_refusal() {
    // K-R2 binds the default decode row too, so with such a set the sequence
    // cannot step and the enumerator answers the refusal, not an empty offer.
    let substrate = cloud_x86();
    let mut entries = stand_in(32);
    entries[DECODE].row_invariance = RowInvariance::NotShown;
    let e = speculation_options(
        &Registry::new(&entries).unwrap(),
        &on(&substrate),
        &stored("gemma4"),
        &alone(100),
        &drafts(1..=4),
    )
    .unwrap_err();
    let Refusal::CannotStep(missing) = &e else {
        panic!("{e:?}");
    };
    assert_eq!(missing.operation, Operation::Embed);
    assert_eq!(missing.band, Band::of(Phase::Decode, 1, 101).unwrap());
    // The decode entry for the wrong reason named, and the verify entry
    // because this is not a verify pass.
    assert_eq!(
        missing.set_aside,
        vec![
            (KernelVariant::ReferenceAttention, Unfit::NotRowInvariant),
            (
                KernelVariant::ReferencePosition,
                Unfit::Phase(Phase::Decode)
            ),
        ]
    );
    assert_eq!(e.hole(), Some(HoleId::Kernel01));
}

#[test]
fn a_candidate_with_lanes_is_withheld_because_nothing_defines_its_rows() {
    let substrate = cloud_x86();
    let candidates = [
        Candidate {
            draft_len: 2,
            lanes: 1,
        },
        Candidate {
            draft_len: 2,
            lanes: 0,
        },
        Candidate {
            draft_len: 0,
            lanes: 4,
        },
    ];
    let entries = stand_in(32);
    let got = speculation_options(
        &Registry::new(&entries).unwrap(),
        &on(&substrate),
        &stored("nemotron"),
        &alone(100),
        &candidates,
    )
    .unwrap();
    assert_eq!(
        got.offered.iter().map(|o| o.candidate).collect::<Vec<_>>(),
        vec![Candidate::NONE, candidates[1]]
    );
    assert_eq!(got.withheld.len(), 2);
    for w in &got.withheld {
        assert_eq!(w.why, Why::LanesUndefined);
    }
    assert_eq!(
        got.withheld[0].why.to_string(),
        "it asks for lanes, and the model facts state no multi-token-prediction head and the \
         step plan has no field for a lane, so its rows are not defined"
    );
}

#[test]
fn malformed_candidate_lists_are_refused_by_what_is_wrong() {
    let substrate = cloud_x86();
    let needs = stored("qwq");
    let entries = stand_in(32);
    let registry = Registry::new(&entries).unwrap();
    let ask = |pass: &Pass, candidates: &[Candidate]| -> Refusal {
        let e =
            speculation_options(&registry, &on(&substrate), &needs, pass, candidates).unwrap_err();
        // None of these is a hole: the caller's list or pass is wrong.
        assert_eq!(e.hole(), None, "{e}");
        e
    };
    let here = alone(100);
    // The regulator's limit is 16 of each; 16 is inside it and 17 is not,
    // for draft tokens and for lanes separately.
    let e = ask(&here, &drafts([16, 17]));
    assert_eq!(
        e,
        Refusal::AboveLimit {
            index: 1,
            candidate: Candidate {
                draft_len: 17,
                lanes: 0
            }
        }
    );
    assert_eq!(
        e.to_string(),
        "intel.speculation: a candidate is above 16 draft tokens or 16 lanes (candidate=1, \
         draft_len=17, lanes=0)"
    );
    let lanes = |lanes| Candidate {
        draft_len: 1,
        lanes,
    };
    assert_eq!(
        ask(&here, &[lanes(16), lanes(17)]).to_string(),
        "intel.speculation: a candidate is above 16 draft tokens or 16 lanes (candidate=1, \
         draft_len=1, lanes=17)"
    );
    let e = ask(&here, &[Candidate::NONE]);
    assert_eq!(e, Refusal::DefaultGiven { index: 0 });
    assert_eq!(
        e.to_string(),
        "intel.speculation: the default is among the candidates; it is always evaluated and is \
         not passed (candidate=0, draft_len=0, lanes=0)"
    );
    assert_eq!(
        ask(&here, &drafts([3, 5, 3])).to_string(),
        "intel.speculation: a candidate is given twice (candidate=2, draft_len=3, lanes=0)"
    );
    // A pass that already holds every row 32 bits can count.
    let full = Pass {
        other_rows: u32::MAX,
        ..here
    };
    let e = ask(&full, &drafts([1]));
    assert_eq!(
        e,
        Refusal::RowsOverflow {
            pass: full,
            draft_len: 0
        }
    );
    assert_eq!(
        e.to_string(),
        "intel.speculation: the rows of the pass do not fit 32 bits (context_tokens=100, \
         other_rows=4294967295, draft_len=0)"
    );
    // The default step fits and the draft's rows do not.
    let nearly = Pass {
        other_rows: u32::MAX - 2,
        ..here
    };
    assert_eq!(
        ask(&nearly, &drafts([2])),
        Refusal::RowsOverflow {
            pass: nearly,
            draft_len: 2
        }
    );
    // The same for the context: the default step ends inside 32 bits and
    // the draft does not.
    let long = Pass {
        context_tokens: u32::MAX - 2,
        ..here
    };
    let e = ask(&long, &drafts([2]));
    assert_eq!(
        e,
        Refusal::ContextOverflow {
            pass: long,
            draft_len: 2
        }
    );
    assert_eq!(
        e.to_string(),
        "intel.speculation: the context after the step does not fit 32 bits \
         (context_tokens=4294967293, other_rows=0, draft_len=2)"
    );
}

#[test]
fn the_offered_actions_form_a_decision_whose_default_is_the_step_with_no_draft() {
    let substrate = cloud_x86();
    let entries = stand_in(8);
    let got = speculation_options(
        &Registry::new(&entries).unwrap(),
        &on(&substrate),
        &stored("qwen36"),
        &alone(1000),
        &drafts([2, 12, 4]),
    )
    .unwrap();
    let actions = got.actions();
    assert_eq!(
        actions,
        vec![
            PlanAction::Speculate {
                draft_len: 0,
                lanes: 0
            },
            PlanAction::Speculate {
                draft_len: 2,
                lanes: 0
            },
            PlanAction::Speculate {
                draft_len: 4,
                lanes: 0
            },
        ]
    );
    // The cost terms are the caller's measurements. Zeros here only build
    // the type; they rank nothing in this test.
    let cost = PlanCost {
        expected_tokens: 0,
        expected_micros: 0,
        pages: 0,
        predicted_error: Q32_31::ZERO,
        info_gain: None,
        expected_accepted: None,
    };
    let options: Vec<PlanOption> = actions
        .iter()
        .map(|a| PlanOption::new(*a, cost).unwrap())
        .collect();
    let decision = Decision::new(DecisionPoint::Speculation, &options, 0).unwrap();
    assert_eq!(decision.options().len(), 3);
    assert_eq!(decision.default_index(), 0);
    // The withheld length is in no option: no verdict can return it.
    assert!(decision.options().iter().all(|o| o.action()
        != PlanAction::Speculate {
            draft_len: 12,
            lanes: 0
        }));
}

#[test]
fn the_enumerator_gives_the_same_answer_for_any_order_of_the_registry() {
    let substrate = cloud_x86();
    let needs = stored("qwen36");
    let base = stand_in(8);
    let answer = |entries: &[Entry]| {
        speculation_options(
            &Registry::new(entries).unwrap(),
            &on(&substrate),
            &needs,
            &alone(1000),
            &drafts(1..=16),
        )
        .unwrap()
    };
    let expected = answer(&base);
    assert_eq!(expected.offered.len(), 8);
    // Every ordering of the four entries.
    let mut orders = Vec::new();
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..4 {
                for d in 0..4 {
                    let order = [a, b, c, d];
                    let mut seen = order;
                    seen.sort_unstable();
                    if seen == [0, 1, 2, 3] {
                        orders.push(order);
                    }
                }
            }
        }
    }
    assert_eq!(orders.len(), 24);
    for order in orders {
        let shuffled: Vec<Entry> = order.iter().map(|i| base[*i]).collect();
        assert_eq!(answer(&shuffled), expected, "{order:?}");
    }
    // And the single-operation rule under it.
    let a = Ask {
        operation: Operation::Linear,
        band: Band::of(Phase::Verify, 4, 1000).unwrap(),
        purpose: Purpose::Verify,
        layer_kinds: KindSet::NONE,
        weights: Fact::Known(Q8),
    };
    let registry = Registry::new(&base).unwrap();
    assert_eq!(
        select(&registry, &on(&substrate), &a).unwrap().variant,
        KernelVariant::ReferencePosition
    );
    assert_eq!(base[WEIGHTLESS].variant, base[NORM].variant);
}

#[test]
fn the_shipped_entries_are_not_the_stand_ins_and_carry_the_real_ledger_rows() {
    // The stand-ins above name no ledger row; the shipped entries name the
    // rows their parity runs are recorded in.
    for e in VARIANTS {
        let rows: Vec<&str> = e.certified.iter().map(|(_, row)| *row).collect();
        let expected: &[&str] = match e.variant {
            KernelVariant::ReferenceAttention | KernelVariant::ReferencePosition => {
                &["R-001", "R-003"]
            }
            // The joint pass of several rows exists from R-036's pin
            // (`d2c3cec`) on: R-030, R-033 and R-034 never ran it (card
            // K-LIN-3 §9), nor a verify pass.
            KernelVariant::RtQmvRows => &["R-036"],
            _ if e.phases == [Phase::Verify] => &["R-036"],
            // A one-sequence served step under load ran them too: R-033.
            KernelVariant::RtPagedSdpa | KernelVariant::MlxArgmax => &["R-030", "R-033", "R-034"],
            _ => &["R-030", "R-034"],
        };
        assert_eq!(rows, expected, "{}", e.variant);
    }
    for e in stand_in(8) {
        assert!(e.certified.iter().all(|(_, row)| *row == NO_PARITY_RUN));
        assert_eq!(
            e.row_invariance,
            RowInvariance::Proven { evidence: NO_TEST }
        );
    }
}

/// Review B2-NET N2: the dequantization form of every shipped entry, pinned.
/// The registry's checks hold the form's rules (a quantized reader states
/// one, one variant one form, `EqualTo` across forms refused) but not which
/// form an entry states, so a relabelled form would still check and bind.
/// Each form is the one its entry's comment reads from the kernel it names:
/// the embedding's `mx::dequantize` per weight (K-LIN-1); MLX's `qmv`
/// factored (K-LIN-2), and `rt_qmv_rows` as it (K-LIN-3); the per-matrix
/// dispatch of 2 to 16 rows by matrix, no one form (AUDIT §3); `qmm` and
/// `qmm_splitk` per weight (K-LIN-4). Nothing else reads quantized weights.
#[test]
fn the_shipped_entries_state_the_dequantization_form_of_the_kernels_they_name() {
    for e in VARIANTS {
        let expected = match e.variant {
            KernelVariant::MlxEmbed | KernelVariant::MlxQmm => Some(DequantForm::PerWeight),
            KernelVariant::MlxQmv | KernelVariant::RtQmvRows => Some(DequantForm::Factored),
            KernelVariant::MlxQmatmulDispatch => Some(DequantForm::ByMatrix),
            _ => None,
        };
        assert_eq!(e.form, expected, "{}", e.variant);
    }
}

// ------------------------------------------------- the served MLX kernels

/// The M1 of R-003 with the `mlx` feature compiled in. No ledger row printed
/// this record with both backends; the CPU half is R-003's, the
/// accelerator half R-006's.
fn m1_mlx() -> Substrate {
    Substrate {
        backends: Backends::of(&[Backend::Reference, Backend::Mlx]),
        ..m1()
    }
}

/// The accelerator record of R-006.
fn m1_metal() -> Accelerator {
    Accelerator {
        kind: AcceleratorKind::Metal,
        unified_memory: true,
        working_set_bytes: Some(5_726_633_984),
        max_buffer_bytes: Some(4_294_967_296),
        name: Some("Apple M1".into()),
    }
}

/// A test input, not a checkpoint's facts: the Qwen3.6 extract's layers
/// (gated-delta and full attention, rotary) with each sparse feed-forward
/// made dense, as both proven checkpoints are (`om-server/src/mlx.rs`), and
/// the weights stated as 4-bit affine, group 64, bfloat16 scales and biases.
fn dense_hybrid() -> ModelFacts {
    let mut model = facts("qwen36");
    for l in &mut model.layers {
        l.ffn = FfnKind::Dense;
        l.experts = Fact::NotApplicable;
    }
    model.numerics.weights = Fact::Known(WeightFormat::Affine {
        bits: 4,
        group_size: 64,
        scale: Dtype::Bf16,
        bias: Dtype::Bf16,
    });
    model
}

/// The arch record a device stated under `id`, or one that stated none.
fn arch(kind: AcceleratorKind, id: Option<&str>) -> Result<Option<AcceleratorArch>, OmError> {
    let id = id.map(|t| ArchId::new(t).unwrap());
    AcceleratorArch::from_masks(kind, id, 0, 0, 0, 0, None).map(Some)
}

/// The cloud container of R-052 with the MLX CPU build, as
/// `rt_accel_mlx.cpp` stated its device there (`OM_MLX_DEVICE=cpu`).
fn cloud_mlx_cpu() -> (Substrate, Accelerator) {
    (
        Substrate {
            backends: Backends::of(&[Backend::Reference, Backend::Mlx]),
            ..cloud_x86()
        },
        Accelerator {
            kind: AcceleratorKind::MlxCpu,
            unified_memory: true,
            working_set_bytes: Some(13_494_815_948),
            max_buffer_bytes: None,
            name: Some("Intel(R) Xeon(R) Processor @ 2.80GHz".into()),
        },
    )
}

fn serve_on(
    substrate: &Substrate,
    accelerator: &Accelerator,
    arch: &Result<Option<AcceleratorArch>, OmError>,
    model: &ModelFacts,
) -> Result<KernelPlan, OmError> {
    let machine = Machine {
        substrate,
        accelerator: Some(accelerator),
    };
    select_kernels(&machine, arch, model, Purpose::Serve)
}

#[test]
fn serving_selects_the_network_set_on_each_certified_device() {
    let cases = [(
        m1_mlx(),
        m1_metal(),
        "applegpu_g13g",
        &["R-030", "R-036"][..],
    )];
    let model = dense_hybrid();
    for (substrate, accelerator, id, receipts) in cases {
        let record = arch(accelerator.kind, Some(id));
        let a = serve_on(&substrate, &accelerator, &record, &model).unwrap();
        assert_eq!(a.set, KernelSetId::MlxNetwork, "{id}");
        assert_eq!(a.class, KernelClass::Throughput);
        // Two types, each in its own field: pages in bfloat16, state in
        // float32.
        assert_eq!(
            a.storage,
            Storage {
                kv: Some(Dtype::Bf16),
                state: Some(Dtype::F32),
            }
        );
        assert_eq!(a.receipts, receipts, "{id}");
        assert_eq!(
            a.bindings,
            vec![
                (LayerKind::FullAttention, KernelSetId::MlxNetwork),
                (LayerKind::GatedDelta, KernelSetId::MlxNetwork),
            ]
        );
    }
    // R-052 (PR-MLX-3 on the MLX CPU build) failed: the registry holds no
    // entry on the MLX CPU device and its key no receipt, so serving there
    // is refused by name.
    let (cpu_substrate, cpu) = cloud_mlx_cpu();
    let record = arch(cpu.kind, Some("mlx-cpu:x86_64"));
    let e = serve_on(&cpu_substrate, &cpu, &record, &model).unwrap_err();
    assert!(e.to_string().contains("H-KERNEL-01"), "{e}");
}

#[test]
fn a_device_no_certifying_row_was_read_on_is_refused_by_its_arch_id() {
    let model = dense_hybrid();
    // Same substrate class as the M1, another GPU.
    let m3 = arch(AcceleratorKind::Metal, Some("applegpu_g15s"));
    let e = serve_on(&m1_mlx(), &m1_metal(), &m3, &model).unwrap_err();
    assert_eq!(
        e.to_string(),
        "kernel set mlx-network: no parity receipt for mlx@applegpu_g15s (receipts: \
         mlx@applegpu_g13g R-030, mlx@applegpu_g13g R-036)"
    );
    // A device that states no arch id gives no key.
    let unstated = arch(AcceleratorKind::Metal, None);
    let e = serve_on(&m1_mlx(), &m1_metal(), &unstated, &model).unwrap_err();
    assert!(e.to_string().contains("did not report one"), "{e}");
    // The probe's own refusal is passed on.
    let e = serve_on(
        &m1_mlx(),
        &m1_metal(),
        &Err(OmError::hole(HoleId::Accel01)),
        &model,
    );
    assert_eq!(e, Err(OmError::hole(HoleId::Accel01)));
}

#[test]
fn serving_refuses_with_the_networks_own_refusal() {
    let record = arch(AcceleratorKind::Metal, Some("applegpu_g13g"));
    // Qwen3.6 is sparse, and no variant routes experts.
    let mut sparse = facts("qwen36");
    sparse.numerics.weights = dense_hybrid().numerics.weights;
    let e = serve_on(&m1_mlx(), &m1_metal(), &record, &sparse).unwrap_err();
    assert!(
        e.to_string().contains(
            "intel.kernels: H-KERNEL-01: intel.kernel: no throughput variant for moe_route in band"
        ),
        "{e}"
    );
    let mut unstated = dense_hybrid();
    unstated.numerics.weights = Fact::Unknown;
    let e = serve_on(&m1_mlx(), &m1_metal(), &record, &unstated).unwrap_err();
    assert!(
        e.to_string().contains("intel.kernels: H-DISCOVER-01: "),
        "{e}"
    );
}

/// AIN-4: the bound kernels keep K/V pages in bfloat16, which does not hold
/// every float16 or float32 value. A model that states one of those is
/// refused; one that states bfloat16, or nothing, is bound.
#[test]
fn serving_refuses_a_model_whose_stated_type_no_bound_kernel_stores() {
    let record = arch(AcceleratorKind::Metal, Some("applegpu_g13g"));
    let bind = |dtype| {
        let mut model = dense_hybrid();
        model.dtype = dtype;
        serve_on(&m1_mlx(), &m1_metal(), &record, &model)
    };
    for stated in [Dtype::F16, Dtype::F32] {
        assert_eq!(
            bind(Some(stated)).unwrap_err().to_string(),
            format!(
                "intel.kernels: AI-K3: the model states {name} (dtype) and the bound kernels \
                 store its K/V pages in bf16, which does not hold every {name} value",
                name = stated.name()
            )
        );
    }
    for stated in [Some(Dtype::Bf16), None] {
        assert!(bind(stated).is_ok(), "{stated:?}");
    }
}

/// Two bound kernels that keep one pool in two element types have no one page
/// size: refused, naming both.
#[test]
fn two_bound_kernels_that_store_one_pool_in_two_types_are_refused() {
    let mut entries = VARIANTS.to_vec();
    let paged = entries
        .iter_mut()
        .find(|e| e.variant == KernelVariant::RtPagedSdpa && e.phases == [Phase::Decode])
        .unwrap();
    paged.stores.kv = Some(Dtype::F16);
    let registry = Registry::new(&entries).unwrap();
    let (substrate, metal) = (m1_mlx(), m1_metal());
    let machine = Machine {
        substrate: &substrate,
        accelerator: Some(&metal),
    };
    let model = dense_hybrid();
    let bound = bind_bands(
        &registry,
        &machine,
        &needs(&model).unwrap(),
        Purpose::Serve,
        &om_intel::served_bands(64),
    )
    .unwrap();
    let e = bound_storage(&model, &bound).unwrap_err().to_string();
    assert!(
        e.starts_with("intel.kernels: AI-K3: two bound kernels store the K/V pages in two")
            && e.contains("rt-paged-sdpa=f16")
            && e.contains("mlx-sdpa=bf16"),
        "{e}"
    );
}

/// An entry states the element type of what its operations keep, and of
/// nothing else.
#[test]
fn an_entry_that_keeps_a_pool_must_state_its_type_and_no_other() {
    for (variant, stores, pool) in [
        (KernelVariant::MlxSdpa, Storage::NONE, "K/V pages"),
        (
            KernelVariant::MlxGatedDelta,
            Storage::NONE,
            "recurrent state",
        ),
        (
            KernelVariant::MlxQmm,
            Storage {
                kv: Some(Dtype::Bf16),
                state: None,
            },
            "K/V pages",
        ),
    ] {
        let mut entries = VARIANTS.to_vec();
        for e in entries.iter_mut().filter(|e| e.variant == variant) {
            e.stores = stores;
        }
        assert_eq!(
            Registry::new(&entries).unwrap_err().to_string(),
            format!(
                "intel.kernel.registry: an entry's stated store of {pool} disagrees with the \
                 operations it lists (variant={variant})"
            )
        );
    }
}

/// What `rt_mlx_model_executor.cpp` runs under the served settings, stated
/// from its code and independently of the registry:
///
/// - `linear` gives a prefill chunk's L rows to `mx::quantized_matmul`
///   (`:878`), which MLX 0.32.5 dispatches per matrix by L
///   (`evidence/intake/qmv-rows/AUDIT.txt` §3): L = 1 is `qmv_fast`; from 2
///   to 16 rows a matrix may go to `qmv_fast`, `qmv_mma` or `qmm` by its
///   shape (`qmv_mma` takes up to 16 rows, `quantized.cpp` 2226-2229); from
///   17 every matrix goes to `qmm` or `qmm_splitk`.
/// - Two or more decode rows go to `linear_rows` (`rt_qmv_rows`).
/// - The head reads only the last row of a single-sequence pass
///   (`:1378`, `:1384`), so one row; in a joint decode pass, `linear_rows`.
/// - `paged_step` is one query row with a context before it (a context of
///   at least two after the step), on every decode row and on a one-token
///   prefill chunk that follows another.
/// - A verify pass (`build_verify`) gives its rows to `linear_rows`, the head's
///   among them, and each row's read to `rt::paged_sdpa`.
/// - `swiglu` is MLX's compiled one under `Math::Library`, the served default.
///   `--math pinned`, `exact` and `fixed` run kernels the registry does not
///   name.
fn executor_runs(op: Operation, phase: Phase, rows: u32, context_after: u32) -> KernelVariant {
    use KernelVariant::*;
    match op {
        Operation::Embed => MlxEmbed,
        Operation::Norm => MlxRmsNorm,
        Operation::Linear | Operation::Head if rows == 1 => MlxQmv,
        Operation::Linear | Operation::Head if phase != Phase::PrefillChunk => RtQmvRows,
        Operation::Head => MlxQmv,
        Operation::Linear if rows <= 16 => MlxQmatmulDispatch,
        Operation::Linear => MlxQmm,
        Operation::Position => MlxRope,
        Operation::AttentionPaged if phase != Phase::PrefillChunk => RtPagedSdpa,
        Operation::AttentionPaged if rows == 1 && context_after >= 2 => RtPagedSdpa,
        Operation::AttentionPaged => MlxSdpa,
        Operation::GatedDeltaUpdate => MlxGatedDelta,
        Operation::Activation => MlxSwiglu,
        Operation::Sample => MlxArgmax,
        other => panic!("the executor runs no {other}"),
    }
}

#[test]
fn every_served_band_selects_the_one_kernel_the_executor_runs_with_no_cost() {
    let substrate = m1_mlx();
    let metal = m1_metal();
    let machine = Machine {
        substrate: &substrate,
        accelerator: Some(&metal),
    };
    let model_needs = needs(&dense_hybrid()).unwrap();
    let mut probed = 0;
    let grid = [
        (
            Phase::PrefillChunk,
            &[1u32, 2, 3, 8, 13, 16, 17, 31, 32, 33, 63, 64][..],
        ),
        (Phase::Decode, &[1u32, 2, 3, 4, 8, 9, 16, 32, 33, 100][..]),
        (Phase::Verify, &om_intel::VERIFY_ROWS[..]),
    ];
    for (phase, rows_list) in grid {
        for &rows in rows_list {
            for context in [1u32, 2, 3, 64, 65, 1000, 8192, 262_144] {
                // A decode step follows a prompt: two tokens at least after it.
                // So does a verify pass, whose rows are all behind it.
                if context < rows
                    || (phase == Phase::Decode && context < 2)
                    || (phase == Phase::Verify && context <= rows)
                {
                    continue;
                }
                let band = Band::of(phase, rows, context).unwrap();
                for need in &model_needs {
                    let got = select(
                        &shipped(),
                        &machine,
                        &Ask {
                            operation: need.operation,
                            band,
                            purpose: Purpose::Serve,
                            layer_kinds: need.kinds,
                            weights: need.weights,
                        },
                    )
                    .unwrap_or_else(|e| panic!("{e}"));
                    let (lo, hi) = band.context().range();
                    // The band's whole octave is one answer: its ends agree.
                    assert_eq!(
                        executor_runs(need.operation, phase, rows, lo.max(1)),
                        executor_runs(need.operation, phase, rows, hi)
                    );
                    assert_eq!(
                        got.variant,
                        executor_runs(need.operation, phase, rows, context),
                        "{} {band}",
                        need.operation
                    );
                    // No cost is measured: the one fit was chosen without one.
                    assert!(got.costs.is_empty());
                    probed += 1;
                }
            }
        }
    }
    assert_eq!(probed, 1260);
}

#[test]
fn serving_binds_every_band_or_names_what_is_missing() {
    let substrate = m1_mlx();
    let metal = m1_metal();
    let machine = Machine {
        substrate: &substrate,
        accelerator: Some(&metal),
    };
    let bands = [
        Band::of(Phase::PrefillChunk, 64, 64).unwrap(),
        Band::of(Phase::Decode, 3, 9000).unwrap(),
    ];
    let bound = bind_bands(
        &shipped(),
        &machine,
        &needs(&dense_hybrid()).unwrap(),
        Purpose::Serve,
        &bands,
    )
    .unwrap();
    assert_eq!(bound.len(), 2);
    assert!(bound[1]
        .1
        .iter()
        .any(|(o, e)| *o == Operation::Linear && e.variant == KernelVariant::RtQmvRows));

    // The real Qwen3.6 has sparse feed-forward parts: no served kernel
    // routes experts, and the refusal names the operation and the band.
    let mut moe = facts("qwen36");
    moe.numerics.weights = dense_hybrid().numerics.weights;
    let e = bind_bands(
        &shipped(),
        &machine,
        &needs(&moe).unwrap(),
        Purpose::Serve,
        &bands,
    )
    .unwrap_err();
    assert_eq!(e.operation, Operation::MoeRoute);
    assert_eq!(e.band, bands[0]);
    assert_eq!(e.hole(), HoleId::Kernel01);
    assert_eq!(
        e.to_string(),
        "intel.kernel: no throughput variant for moe_route in band [prefill rows=33..=64 \
         context=33..=64 id=0x5846] (hole=H-KERNEL-01, registered for the operation: none)"
    );

    // A layer kind the executor does not implement is named.
    let mut plain = dense_hybrid();
    plain.layers[0].kind = LayerKind::MlpOnly;
    let e = bind_bands(
        &shipped(),
        &machine,
        &needs(&plain).unwrap(),
        Purpose::Serve,
        &bands,
    )
    .unwrap_err();
    assert_eq!(e.operation, Operation::Norm);
    assert_eq!(
        e.set_aside,
        vec![
            // A verify pass has an entry of its own.
            (KernelVariant::MlxRmsNorm, Unfit::Phase(Phase::PrefillChunk)),
            (
                KernelVariant::MlxRmsNorm,
                Unfit::LayerKinds {
                    missing: KindSet::of(&[LayerKind::MlpOnly])
                }
            )
        ]
    );
    assert!(e
        .to_string()
        .contains("mlx-rms-norm: it does not serve the operation in layer kinds mlp_only"));
}

#[test]
fn the_served_kernels_need_the_device_its_shared_memory_and_a_format_they_read() {
    let substrate = m1_mlx();
    let model_needs = needs(&dense_hybrid()).unwrap();
    let band = Band::of(Phase::Decode, 1, 100).unwrap();
    let ask = |op: Operation| {
        let need = model_needs.iter().find(|n| n.operation == op).unwrap();
        Ask {
            operation: op,
            band,
            purpose: Purpose::Serve,
            layer_kinds: need.kinds,
            weights: need.weights,
        }
    };
    // No accelerator in the record.
    let e = select(&shipped(), &on(&substrate), &ask(Operation::Linear)).unwrap_err();
    assert!(e
        .set_aside
        .iter()
        .all(|(_, why)| *why == Unfit::NoDevice(Device::Accelerator(AcceleratorKind::Metal))));
    // A device that does not share memory with the host: the attention
    // kernels read pages the host wrote, so they are refused by name.
    let mut discrete = m1_metal();
    discrete.unified_memory = false;
    let machine = Machine {
        substrate: &substrate,
        accelerator: Some(&discrete),
    };
    let e = select(&shipped(), &machine, &ask(Operation::AttentionPaged)).unwrap_err();
    assert!(e.set_aside.contains(&(
        KernelVariant::RtPagedSdpa,
        Unfit::Capability(Capability::UnifiedMemory)
    )));
    assert!(e.to_string().contains(
        "rt-paged-sdpa: it needs device capability unified_memory and the hardware record does \
         not state it"
    ));
    assert!(select(&shipped(), &machine, &ask(Operation::Linear)).is_ok());
    // A format no served kernel reads: 6-bit.
    let metal = m1_metal();
    let machine = Machine {
        substrate: &substrate,
        accelerator: Some(&metal),
    };
    let mut six = ask(Operation::Linear);
    six.weights = Fact::Known(WeightFormat::Affine {
        bits: 6,
        group_size: 64,
        scale: Dtype::Bf16,
        bias: Dtype::Bf16,
    });
    let e = select(&shipped(), &machine, &six).unwrap_err();
    assert!(e
        .set_aside
        .contains(&(KernelVariant::MlxQmv, Unfit::Weights)));
    // The norm's format is not stated by discovery; the served norm reads
    // it because the executor checks it at load, and only then.
    let norm = ask(Operation::Norm);
    assert_eq!(norm.weights, Fact::Unknown);
    assert_eq!(
        select(&shipped(), &machine, &norm).unwrap().variant,
        KernelVariant::MlxRmsNorm
    );
    let mut quantized_norm = norm;
    quantized_norm.weights = dense_hybrid().numerics.weights;
    let e = select(&shipped(), &machine, &quantized_norm).unwrap_err();
    assert_eq!(
        e.set_aside,
        vec![
            (KernelVariant::MlxRmsNorm, Unfit::Phase(Phase::Decode)),
            (KernelVariant::MlxRmsNorm, Unfit::Weights)
        ]
    );
}

/// The join of SV-8: the registry names the lossless alternatives of a site,
/// the calibration store seeds their costs, and the in-motion controller is
/// keyed by the same operation, band and variant ids
/// (`evidence/review/kernel-policy-R15.txt`).
mod in_motion {
    use super::*;
    use om_intel::{
        in_motion, lossless_receipt, CalibrationRecord, CalibrationStore, DeviceFingerprint,
        EngineDigest, WeightsDigest, REGISTRY_MISMATCH,
    };
    use om_regulator::ir::regulator::{
        Bases, Calibration, Mode, Policy, PolicyVersion, ThrottleRule, Weights,
    };
    use om_regulator::selection::{ExplorationShare, InitialRule, LosslessReceipt, Reason, Tuning};

    /// The store key's computed parts, of a planted build.
    fn measured_on() -> (DeviceFingerprint, EngineDigest) {
        (
            DeviceFingerprint::of(&m1_mlx(), None).unwrap(),
            EngineDigest::of(&[("native/rt/a.cpp", b"int a;")]).unwrap(),
        )
    }

    fn policy() -> Policy {
        let weights = Weights::new(Q32_31(1 << 20), Q32_31(0), Q32_31(0), Q32_31(0)).unwrap();
        Policy::new(
            PolicyVersion(1),
            Bases::new(4, 2).unwrap(),
            Mode::Shadow,
            ThrottleRule::StrainedBand,
            128,
            Calibration::Uncalibrated {
                value: Q32_31(1 << 30),
            },
            Calibration::Uncalibrated { value: weights },
        )
        .unwrap()
    }

    /// The shipped entries and one more: `mlx-qmv` for a decode pass of two
    /// or more rows, each row given to it alone. That is what the executor
    /// runs when its joint pass is off (`rows_` false,
    /// `rt_mlx_model_executor.cpp`), and `rt-qmv-rows` is registered as
    /// bit-equal to it row for row (R-036). The shipped registry leaves it
    /// out because nothing ranks the two; this is the registry a build with
    /// a switch between them would ship.
    fn with_rows_alone() -> Vec<Entry> {
        let mut entries = VARIANTS.to_vec();
        let joint = *entries
            .iter()
            .find(|e| e.variant == KernelVariant::RtQmvRows)
            .unwrap();
        let alone = *entries
            .iter()
            .find(|e| {
                e.variant == KernelVariant::MlxQmv && e.operations.contains(&Operation::Linear)
            })
            .unwrap();
        entries.push(Entry {
            phases: joint.phases,
            rows: joint.rows,
            ..alone
        });
        entries
    }

    fn linear_ask(model: &ModelFacts, band: Band) -> Ask {
        let need = needs(model)
            .unwrap()
            .into_iter()
            .find(|n| n.operation == Operation::Linear)
            .unwrap();
        Ask {
            operation: Operation::Linear,
            band,
            purpose: Purpose::Serve,
            layer_kinds: need.kinds,
            weights: need.weights,
        }
    }

    #[test]
    fn the_shipped_registry_offers_one_variant_per_served_site_so_nothing_is_chosen_in_motion() {
        let (substrate, metal) = (m1_mlx(), m1_metal());
        let machine = Machine {
            substrate: &substrate,
            accelerator: Some(&metal),
        };
        let model = dense_hybrid();
        let mut sites = 0;
        for (phase, rows) in [
            (Phase::PrefillChunk, 1u32),
            (Phase::PrefillChunk, 13),
            (Phase::PrefillChunk, 64),
            (Phase::Decode, 1),
            (Phase::Decode, 4),
            (Phase::Decode, 16),
        ] {
            let band = Band::of(phase, rows, 8192).unwrap();
            for need in needs(&model).unwrap() {
                let ask = Ask {
                    operation: need.operation,
                    band,
                    purpose: Purpose::Serve,
                    layer_kinds: need.kinds,
                    weights: need.weights,
                };
                let got = choices(&shipped(), &machine, &ask).unwrap_or_else(|e| panic!("{e}"));
                assert_eq!(got.entries.len(), 1, "{} {band}", need.operation);
                assert_eq!(
                    got.entries[0].variant,
                    select(&shipped(), &machine, &ask).unwrap().variant
                );
                sites += 1;
            }
        }
        assert!(sites >= 6 * 8, "{sites}");
    }

    #[test]
    fn two_unranked_variants_of_one_family_are_the_controllers_candidates() {
        let entries = with_rows_alone();
        let registry = Registry::new(&entries).unwrap();
        let (substrate, metal) = (m1_mlx(), m1_metal());
        let machine = Machine {
            substrate: &substrate,
            accelerator: Some(&metal),
        };
        let band = Band::of(Phase::Decode, 4, 1024).unwrap();
        let ask = linear_ask(&dense_hybrid(), band);

        // The static rule refuses: two fits, no measured cost.
        let refusal = select(&registry, &machine, &ask).unwrap_err();
        assert_eq!(refusal.hole(), HoleId::Calib01);
        assert_eq!(
            refusal.unranked,
            vec![KernelVariant::MlxQmv, KernelVariant::RtQmvRows]
        );
        // Both are of one family, so they are alternatives, not a refusal.
        let got = choices(&registry, &machine, &ask).unwrap();
        assert_eq!(got.family, KernelVariant::MlxQmv);
        let variants: Vec<KernelVariant> = got.entries.iter().map(|e| e.variant).collect();
        assert_eq!(
            variants,
            vec![KernelVariant::MlxQmv, KernelVariant::RtQmvRows]
        );

        // With no store there is no seed, and the header says how the first
        // choice was made: by the lower id, named.
        let bare = in_motion(&got, None).unwrap();
        assert_eq!(bare.seeds_from, None);
        assert!(bare.candidates.iter().all(|c| c.seed_cost.is_none()));
        let tuning = Tuning::new(ExplorationShare::new(20).unwrap(), 50, 8, 64, 8).unwrap();
        let unseeded = bare.controller(&policy(), tuning, 1).unwrap();
        assert_eq!(unseeded.chosen(), KernelVariant::MlxQmv.id());
        assert_eq!(
            unseeded.ledger().header().initial_rule,
            InitialRule::NoSeedByLowerId
        );

        // One of the two has a record in the store (a planted cost).
        let mut store = CalibrationStore::new(
            measured_on().0,
            measured_on().1,
            WeightsDigest([2; 32]),
            &registry,
        );
        store
            .insert(
                &registry,
                CalibrationRecord {
                    operation: Operation::Linear,
                    band,
                    variant: KernelVariant::RtQmvRows,
                    ns_per_row: 700,
                    samples: 8,
                    at_step: 0,
                },
            )
            .unwrap();
        let joined = in_motion(&got, Some(&store)).unwrap();
        // The site and the candidates are the registry's own ids, in id
        // order, each with the marker its entry gives it and the store's
        // cost for it at this site.
        assert_eq!(joined.site.operation, Operation::Linear.id());
        assert_eq!(joined.site.band, band.id());
        let seen: Vec<_> = joined
            .candidates
            .iter()
            .map(|c| (c.variant, c.receipt, c.seed_cost))
            .collect();
        assert_eq!(
            seen,
            vec![
                (
                    KernelVariant::MlxQmv.id(),
                    LosslessReceipt::FamilyDefinition,
                    None
                ),
                (
                    KernelVariant::RtQmvRows.id(),
                    LosslessReceipt::FamilyEqualRows,
                    Some(700)
                ),
            ]
        );
        for e in &got.entries {
            let c = joined
                .candidates
                .iter()
                .find(|c| c.variant == e.variant.id())
                .unwrap();
            assert_eq!(c.receipt, lossless_receipt(e.family));
        }
        // Whatever order the alternatives come in.
        let mut reversed = got.clone();
        reversed.entries.reverse();
        assert_eq!(in_motion(&reversed, Some(&store)).unwrap(), joined);
        // The seeds are tied to the store they came from.
        assert_eq!(joined.seeds_from, Some(store.key().digest()));

        let mut controller = joined.controller(&policy(), tuning, 1).unwrap();
        assert_eq!(
            controller.ledger().header().seeds_from,
            Some(store.key().digest())
        );
        assert_eq!(
            controller.ledger().header().initial_rule,
            InitialRule::LowestSeed
        );
        // The seeded variant is chosen; the one with no record is run first.
        assert_eq!(controller.chosen(), KernelVariant::RtQmvRows.id());
        let first = controller.decide(0).unwrap();
        assert_eq!(
            (first.variant, first.reason),
            (KernelVariant::MlxQmv.id(), Reason::Unmeasured)
        );
        // The receipt names the site and the variant by the registry's ids.
        let receipt = controller.record(2_100).unwrap();
        let body = receipt.body();
        assert_eq!(
            Operation::from_id(body.site.operation),
            Some(Operation::Linear)
        );
        assert_eq!(Band::from_id(body.site.band).unwrap(), band);
        assert_eq!(
            KernelVariant::from_id(body.ran),
            Some(KernelVariant::MlxQmv)
        );

        // A store with a record for neither candidate at this site seeds
        // nothing, so nothing is said to come from it.
        let empty = CalibrationStore::new(
            measured_on().0,
            measured_on().1,
            WeightsDigest([2; 32]),
            &registry,
        );
        assert_eq!(in_motion(&got, Some(&empty)).unwrap().seeds_from, None);
    }

    #[test]
    fn the_join_refuses_what_it_states() {
        let entries = with_rows_alone();
        let registry = Registry::new(&entries).unwrap();
        let (substrate, metal) = (m1_mlx(), m1_metal());
        let machine = Machine {
            substrate: &substrate,
            accelerator: Some(&metal),
        };
        let band = Band::of(Phase::Decode, 4, 1024).unwrap();
        let ask = linear_ask(&dense_hybrid(), band);
        let got = choices(&registry, &machine, &ask).unwrap();
        let refused = |c: &om_intel::kernels::Choices<'_>, s: Option<&CalibrationStore>| {
            in_motion(c, s).unwrap_err().to_string()
        };

        // A store filed under the shipped registry, not the one read.
        let other = CalibrationStore::new(
            measured_on().0,
            measured_on().1,
            WeightsDigest([2; 32]),
            &shipped(),
        );
        let e = refused(&got, Some(&other));
        assert!(e.contains(REGISTRY_MISMATCH), "{e}");
        assert!(e.contains("operation=linear"), "{e}");

        // No alternative.
        let mut none = got.clone();
        none.entries.clear();
        assert!(refused(&none, None).contains("no alternative"));

        // An alternative of another family than the one stated.
        let rope = shipped()
            .entries()
            .iter()
            .find(|e| e.variant == KernelVariant::MlxRope)
            .unwrap();
        let mut mixed = got.clone();
        mixed.entries.push(rope);
        let e = refused(&mixed, None);
        assert!(e.contains("an alternative of another family"), "{e}");
        assert!(e.contains("variant=mlx-rope"), "{e}");

        // An alternative not shown row invariant, in a band that needs it.
        assert!(band.needs_row_invariance());
        let mut not_shown = *got.entries[1];
        not_shown.row_invariance = RowInvariance::NotShown;
        let mut weak = got.clone();
        weak.entries[1] = &not_shown;
        let e = refused(&weak, None);
        assert!(e.contains("not shown row invariant"), "{e}");
    }

    #[test]
    fn unranked_variants_of_two_families_stay_refused() {
        // A registry whose per-matrix dispatch entry also spans the prefill
        // pieces `mlx-qmm` serves: two fits of two families (their bits may
        // differ), so no cost measured in motion may choose between them.
        let mut entries = VARIANTS.to_vec();
        let qmm = *entries
            .iter()
            .find(|e| e.variant == KernelVariant::MlxQmm)
            .unwrap();
        let dispatch = *entries
            .iter()
            .find(|e| e.variant == KernelVariant::MlxQmatmulDispatch)
            .unwrap();
        assert_ne!(qmm.family_name(), dispatch.family_name());
        entries.push(Entry {
            rows: qmm.rows,
            ..dispatch
        });
        let registry = Registry::new(&entries).unwrap();
        let (substrate, metal) = (m1_mlx(), m1_metal());
        let machine = Machine {
            substrate: &substrate,
            accelerator: Some(&metal),
        };
        let ask = linear_ask(
            &dense_hybrid(),
            Band::of(Phase::PrefillChunk, 64, 8192).unwrap(),
        );
        let refusal = choices(&registry, &machine, &ask).unwrap_err();
        assert_eq!(refusal.hole(), HoleId::Calib01);
        assert_eq!(
            refusal.unranked,
            vec![KernelVariant::MlxQmm, KernelVariant::MlxQmatmulDispatch]
        );

        // With a cost on each (planted here, no measurement) the static rule
        // ranks them, and the alternatives are the winner's family alone.
        let planted = |ns_per_row: u64| -> &'static [Cost] {
            Box::leak(Box::new([Cost {
                class: SubstrateClass {
                    os: Os::Macos,
                    arch: Arch::Arm64,
                },
                phase: Phase::PrefillChunk,
                rows: qmm.rows,
                context: qmm.context,
                ns_per_row,
                bytes_per_row: 1,
                ledger: "planted in this test",
            }]))
        };
        let last = entries.len() - 1;
        entries[last].costs = planted(800);
        let at = entries
            .iter()
            .position(|e| e.variant == KernelVariant::MlxQmm)
            .unwrap();
        entries[at].costs = planted(900);
        // An exact tie between the two families is as unranked as no cost
        // at all: it stays the refusal, in either order of the entries, and
        // no id breaks it.
        entries[last].costs = planted(900);
        entries[at].costs = planted(900);
        for reversed in [false, true] {
            let mut tied = entries.clone();
            if reversed {
                tied.reverse();
            }
            let registry = Registry::new(&tied).unwrap();
            let refusal = choices(&registry, &machine, &ask).unwrap_err();
            assert_eq!(refusal.hole(), HoleId::Calib01);
            assert!(refusal.unranked.is_empty(), "{refusal}");
            assert_eq!(
                refusal.tied,
                vec![KernelVariant::MlxQmm, KernelVariant::MlxQmatmulDispatch]
            );
        }
        entries[last].costs = planted(800);
        let registry = Registry::new(&entries).unwrap();
        let got = choices(&registry, &machine, &ask).unwrap();
        assert_eq!(got.family, KernelVariant::MlxQmatmulDispatch);
        assert_eq!(got.entries.len(), 1);
        assert_eq!(got.entries[0].variant, KernelVariant::MlxQmatmulDispatch);
    }
}
