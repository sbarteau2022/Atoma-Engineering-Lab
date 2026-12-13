//! The kernel network on the five real architectures model discovery reads
//! from the configuration extracts in `crates/om-discover/testdata`
//! (`Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`, architecture fields only):
//! what each needs (K-R7), what this build holds for it, and which
//! speculation options may reach the regulator.

use om_discover::from_config_json;
use om_intel::kernels::{bind, coverage, needs, select, Ask, Entry, Machine, VARIANTS};
use om_intel::speculation::{speculation_options, Candidate, Pass, Why};
use om_intel::Purpose;
use om_ir::core::{Fact, Phase};
use om_ir::kernel::{
    Band, ContextSpan, KernelVariant, Operation, RowInvariance, RowSpan, WeightAccept,
};
use om_ir::model::{Dtype, ModelFacts, WeightFormat};
use om_ir::regulator::{Decision, DecisionPoint, PlanAction, PlanCost, PlanOption, Q32_31};
use om_ir::substrate::{Arch, Backend, Backends, Os, Substrate};
use om_ir::{HoleId, OmError};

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

/// The owner's M1 of §9 R-003.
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

fn on(substrate: &Substrate) -> Machine<'_> {
    Machine {
        substrate,
        accelerator: None,
    }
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
    assert_eq!(
        needs(&model).unwrap_err().to_string(),
        "intel.kernel.needs: layer 5 does not state its position scheme, so whether it needs \
         the position transform is not known (H-DISCOVER-01)"
    );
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
                let rows =
                    coverage(VARIANTS, &on(&substrate), &model, Purpose::Verify, band).unwrap();
                assert!(!rows.is_empty());
                for c in rows {
                    let expected = held
                        .iter()
                        .find(|(o, _)| *o == c.need.operation)
                        .map(|(_, v)| *v);
                    match (&c.answer, expected) {
                        (Ok(v), Some(e)) => assert_eq!(*v, e, "{name}"),
                        (Err(n), None) => {
                            assert_eq!(n.hole(), HoleId::Kernel01, "{name}");
                            assert!(n.set_aside.is_empty());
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
            VARIANTS,
            &on(&substrate),
            &facts(name),
            Purpose::Verify,
            band,
        )
        .unwrap_err();
        assert_eq!(
            e.to_string(),
            "intel.kernel: no oracle variant for embed in band [decode rows=1 \
             context=4097..=8192 id=0x204d] (hole=H-KERNEL-01, registered for the operation: \
             none)",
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
        VARIANTS,
        &on(&substrate),
        &facts("qwq"),
        Purpose::Verify,
        band,
    )
    .unwrap();
    assert!(rows.iter().all(|c| c.answer.is_err()));
    let attention = rows
        .iter()
        .find(|c| c.need.operation == Operation::AttentionPaged)
        .unwrap();
    assert_eq!(
        attention.answer.as_ref().unwrap_err().to_string(),
        "intel.kernel: no oracle variant for attention_paged in band [decode rows=1 \
         context=4097..=8192 id=0x204d] (hole=H-KERNEL-01, reference-attention: it holds no \
         parity receipt for substrate class linux/arm64)"
    );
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
            VARIANTS,
            &on(&substrate),
            &facts(name),
            &alone(1000),
            &drafts(1..=16),
        )
        .unwrap_err();
        // The default step itself (one decode row at a context of 1001).
        assert_eq!(
            e.to_string(),
            "intel.kernel: no oracle variant for embed in band [decode rows=1 \
             context=513..=1024 id=0x204a] (hole=H-KERNEL-01, registered for the operation: none)",
            "{name}"
        );
    }
}

/// A registry NO BUILD SHIPS, made to exercise the enumerator's outcomes,
/// which the shipped registry cannot reach because it holds no weight
/// kernel. Two entries stand for a complete kernel set: one for every
/// operation that reads no weights and one for every operation that does.
/// They borrow the two variant ids there are. `verify_rows` is the widest
/// verify pass the weight entry serves; `invariant` is its row-invariance.
/// Nothing here describes a kernel that exists, and no result is drawn from
/// it beyond "the enumerator offers exactly what the registry covers".
fn stand_in(verify_rows: u32, invariant: bool) -> Vec<Entry> {
    const PROVEN: RowInvariance = RowInvariance::Proven {
        evidence: "none: a stand-in for the enumerator's test",
    };
    let weightless = Entry {
        operations: &[
            Operation::Position,
            Operation::AttentionPaged,
            Operation::AttentionSliding,
            Operation::GatedDeltaUpdate,
            Operation::Mamba2Update,
        ],
        phases: Phase::ALL,
        ..VARIANTS[0]
    };
    let reads = Entry {
        variant: KernelVariant::ReferencePosition,
        operations: &[
            Operation::Embed,
            Operation::Norm,
            Operation::Linear,
            Operation::MoeRoute,
            Operation::MoeExperts,
            Operation::Head,
        ],
        weights: WeightAccept::Affine {
            bits: 8,
            group_size: 64,
        },
        row_invariance: if invariant {
            PROVEN
        } else {
            RowInvariance::NotShown
        },
        ..VARIANTS[0]
    };
    vec![
        weightless,
        Entry {
            phases: &[Phase::PrefillChunk, Phase::Decode],
            ..reads
        },
        // The same weight entry again for the verify phase, up to a width.
        Entry {
            variant: KernelVariant::ReferencePosition,
            phases: &[Phase::Verify],
            rows: RowSpan {
                min: 1,
                max: verify_rows,
            },
            context: ContextSpan::ANY,
            ..reads
        },
    ]
}

/// A real architecture with the weight format Qwen3.5-0.8B's 8-bit build
/// states (affine, 8 bits, groups of 64), which the extracts, having no
/// weight file, leave unknown.
fn stored_8bit(name: &str) -> ModelFacts {
    let mut model = facts(name);
    model.numerics.weights = Fact::Known(WeightFormat::Affine {
        bits: 8,
        group_size: 64,
        scale: Dtype::F16,
        bias: Dtype::F16,
    });
    model
}

#[test]
fn the_enumerator_offers_exactly_the_draft_lengths_whose_band_is_covered() {
    let substrate = cloud_x86();
    let model = stored_8bit("qwen36");
    om_intel::kernels::check(&stand_in(8, true)).unwrap();
    // Alone: a draft of L is a verify pass of 1 + L rows; the stand-in
    // serves verify up to 8 rows, so L = 1..=7 are offered and 8.. are not.
    let got = speculation_options(
        &stand_in(8, true),
        &on(&substrate),
        &model,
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
    assert_eq!(
        got.withheld[0].why.to_string(),
        "intel.kernel: no oracle variant for embed in band [verify rows=9 context=513..=1024 \
         id=0x324a] (hole=H-KERNEL-01, reference-position: it does not run in the verify phase; \
         reference-position: it serves rows 1..=8, which do not hold the band's rows)"
    );
    // Four other rows in the plan: the pass is 4 + 1 + L rows, so only
    // L = 1..=3 still fit the same 8 rows.
    let shared = Pass {
        other_rows: 4,
        other_context_tokens: 200,
        ..alone(1000)
    };
    let got = speculation_options(
        &stand_in(8, true),
        &on(&substrate),
        &model,
        &shared,
        &drafts(1..=16),
    )
    .unwrap();
    let offered: Vec<u8> = got.offered.iter().map(|o| o.candidate.draft_len).collect();
    assert_eq!(offered, vec![0, 1, 2, 3]);
    assert_eq!(got.offered[0].band.rows().range(), (5, 5));
}

#[test]
fn the_band_context_is_the_longest_any_sequence_of_the_pass_reaches() {
    let substrate = cloud_x86();
    let model = stored_8bit("qwq");
    let shared = Pass {
        other_rows: 1,
        other_context_tokens: 40_000,
        ..alone(1000)
    };
    let got = speculation_options(
        &stand_in(32, true),
        &on(&substrate),
        &model,
        &shared,
        &drafts([4]),
    )
    .unwrap();
    for o in &got.offered {
        assert_eq!(o.band.context().range(), (32_769, 65_536));
    }
    // Alone at 1020 tokens: no draft ends at 1021 (octave to 1024); a draft
    // of 4 ends at 1025, in the next octave.
    let got = speculation_options(
        &stand_in(32, true),
        &on(&substrate),
        &model,
        &alone(1020),
        &drafts([4]),
    )
    .unwrap();
    assert_eq!(got.offered[0].band.context().range(), (513, 1024));
    assert_eq!(got.offered[1].band.context().range(), (1025, 2048));
}

#[test]
fn a_weight_kernel_not_shown_row_invariant_makes_every_step_a_refusal() {
    // K-R2 binds the default decode row too, so with such a set the sequence
    // cannot step and the enumerator answers the refusal, not an empty offer.
    let substrate = cloud_x86();
    let e = speculation_options(
        &stand_in(32, false),
        &on(&substrate),
        &stored_8bit("gemma4"),
        &alone(100),
        &drafts(1..=4),
    )
    .unwrap_err();
    assert!(
        e.to_string().contains(
            "it is not shown to be row-invariant, which a decode or verify pass of at most 32 \
             rows requires (K-R2)"
        ),
        "{e}"
    );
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
    let got = speculation_options(
        &stand_in(32, true),
        &on(&substrate),
        &stored_8bit("nemotron"),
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
    let model = stored_8bit("qwq");
    let ask = |candidates: &[Candidate]| -> String {
        match speculation_options(
            &stand_in(32, true),
            &on(&substrate),
            &model,
            &alone(100),
            candidates,
        ) {
            Err(OmError::Refused(text)) => text,
            other => panic!("expected a refusal, got {other:?}"),
        }
    };
    assert_eq!(
        ask(&drafts([17])),
        "intel.speculation: a candidate is above 16 draft tokens or 16 lanes (candidate=0, \
         draft_len=17, lanes=0)"
    );
    assert_eq!(
        ask(&[Candidate::NONE]),
        "intel.speculation: the default is among the candidates; it is always evaluated and is \
         not passed (candidate=0, draft_len=0, lanes=0)"
    );
    assert_eq!(
        ask(&drafts([3, 5, 3])),
        "intel.speculation: a candidate is given twice (candidate=2, draft_len=3, lanes=0)"
    );
    let full = Pass {
        other_rows: u32::MAX,
        ..alone(100)
    };
    let e = speculation_options(
        &stand_in(32, true),
        &on(&substrate),
        &model,
        &full,
        &drafts([1]),
    )
    .unwrap_err();
    assert_eq!(
        e.to_string(),
        "intel.speculation: the rows of the pass do not fit 32 bits (context_tokens=100, \
         other_rows=4294967295, draft_len=0)"
    );
}

#[test]
fn the_offered_actions_form_a_decision_whose_default_is_the_step_with_no_draft() {
    let substrate = cloud_x86();
    let got = speculation_options(
        &stand_in(8, true),
        &on(&substrate),
        &stored_8bit("qwen36"),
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
    let model = stored_8bit("qwen36");
    let base = stand_in(8, true);
    let expected = speculation_options(
        &base,
        &on(&substrate),
        &model,
        &alone(1000),
        &drafts(1..=16),
    )
    .unwrap();
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let shuffled: Vec<Entry> = order.iter().map(|i| base[*i]).collect();
        let got = speculation_options(
            &shuffled,
            &on(&substrate),
            &model,
            &alone(1000),
            &drafts(1..=16),
        )
        .unwrap();
        assert_eq!(got, expected, "{order:?}");
    }
    // And the single-operation rule under it.
    let a = Ask {
        operation: Operation::Linear,
        band: Band::of(Phase::Verify, 4, 1000).unwrap(),
        purpose: Purpose::Verify,
        weights: model.numerics.weights,
    };
    assert_eq!(
        select(&base, &on(&substrate), &a).unwrap().variant,
        KernelVariant::ReferencePosition
    );
}
