//! Model discovery on the six real checkpoint configurations in `testdata/`
//! (`Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`, architecture fields only,
//! unchanged; `testdata/MANIFEST.sha256`).
//!
//! The numbers asserted are the source's own (`src/rt/discover.rs` tests),
//! restated on the typed description, plus what the typed description adds:
//! where each rotary parameter came from, which facts came from reference
//! code, whether the family is listed, and an element type that is absent
//! when the configuration states none.
//!
//! Provenance: written in this repository (first added in commit 8208df2,
//! 2026-12-13, "Rebuild model discovery in the workspace (intake
//! IR-A-ADAPT-01, stage I7)").

#[path = "../../om-intel/tests/real_models/mod.rs"]
mod real_models;

use om_discover::{family_of, from_config_json};
use om_ir::model::{
    Attention, Convention, Dtype, FamilyStatus, FfnKind, LayerDescription, LayerKind, Mixer,
    ModelDescription, Origin, Position, RopeKind, RopeLayout, RopeOrigin, RotaryPairs, Span,
};

const QWEN36: &str = include_str!("../testdata/qwen3_6_moe_text_config.json");
const NEMOTRON_H: &str = include_str!("../testdata/nemotron_h_30b_a3b.json");
const GEMMA4: &str = include_str!("../testdata/gemma4_e4b.json");
const MUSE: &str = include_str!("../testdata/muse_glimmer.json");
const QWQ: &str = include_str!("../testdata/qwq_32b_qwen2.json");
const BGE_M3: &str = include_str!("../testdata/bge_m3_encoder.json");

/// What the architecture-only extracts leave to the family's named numeric
/// rules (`om-discover/src/family.rs`, `NUMERIC_FAMILIES`): none of them
/// states `rms_norm_eps`, `final_logit_softcapping` or `tie_word_embeddings`.
const NUMERIC_RULES_NO_EXPERTS: [Convention; 3] = [
    Convention::NormEpsFamilyDefault,
    Convention::LogitSoftcapFamilyDefault,
    Convention::TiedEmbeddingsFamilyDefault,
];

fn read(json: &str) -> ModelDescription {
    from_config_json(json).unwrap_or_else(|e| panic!("{e}"))
}

fn attention(l: &LayerDescription) -> Attention {
    match l.mixer {
        Mixer::Attention(a) => a,
        other => panic!("expected attention, got {other:?}"),
    }
}

fn half_split(dims: u32, freq_dims: u32, partner_offset: u32) -> RotaryPairs {
    RotaryPairs {
        dims,
        freq_dims,
        layout: RopeLayout::HalfSplit { partner_offset },
    }
}

#[test]
fn qwen3_6_is_a_gated_delta_hybrid_with_sparse_experts() {
    let m = read(QWEN36);
    assert_eq!(
        (m.layers.len(), m.hidden_size, m.vocab_size),
        (40, 2_048, 248_320)
    );
    for (i, l) in m.layers.iter().enumerate() {
        assert_eq!(l.ffn, FfnKind::Moe, "layer {i}");
        if (i + 1) % 4 == 0 {
            // A quarter of 256 is 64 rotated dimensions, half-split over them.
            assert_eq!(
                attention(l),
                Attention {
                    span: Span::Global,
                    q_heads: 16,
                    kv_heads: 2,
                    head_dim: 256,
                    scale: 1.0 / 16.0,
                    position: Position::Rope {
                        kind: RopeKind::Default,
                        fraction: 0.25,
                        pairs: half_split(64, 64, 32),
                        theta: 1e7,
                        origin: RopeOrigin {
                            scheme: Origin::Stated,
                            theta: Origin::Stated,
                            fraction: Origin::Stated,
                        },
                    },
                    kv_source: None,
                },
                "layer {i}"
            );
        } else {
            // 32*128*128 + 3*(2*16*128 + 32*128) = 548,864 elements.
            assert_eq!(
                l.mixer,
                Mixer::GatedDelta {
                    state_elems: 548_864
                },
                "layer {i}"
            );
        }
    }
    assert_eq!(m.state_elems_per_sequence(), 30 * 548_864);
    assert_eq!(m.dtype, Some(Dtype::Bf16));
    assert_eq!(m.family, FamilyStatus::Listed);
    // The layer geometry needs no reference code. The extract states no
    // epsilon, cap or tying, so the family's named rules supply them (the
    // number of experts per token is stated: `num_experts_per_tok` = 8).
    assert_eq!(m.conventions, NUMERIC_RULES_NO_EXPERTS);
}

#[test]
fn nemotron_h_is_a_mamba2_hybrid_with_position_free_attention() {
    let m = read(NEMOTRON_H);
    let pattern = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
    assert_eq!(
        (m.layers.len(), m.hidden_size, m.vocab_size),
        (pattern.len(), 2_688, 131_072)
    );
    for (l, block) in m.layers.iter().zip(pattern.chars()) {
        match block {
            // 64*64*128 + 3*(64*64 + 2*8*128) = 524,288 + 18,432 = 542,720 elements.
            'M' => assert_eq!(
                *l,
                LayerDescription {
                    mixer: Mixer::Mamba2 {
                        state_elems: 542_720
                    },
                    ffn: FfnKind::None
                }
            ),
            '*' => {
                let a = attention(l);
                assert_eq!(
                    (a.span, a.q_heads, a.kv_heads, a.head_dim),
                    (Span::Global, 32, 2, 128)
                );
                assert_eq!(
                    a.position,
                    Position::None,
                    "the family's attention has no rotation"
                );
                assert_eq!(a.scale, (1.0 / 128f64.sqrt()) as f32);
                assert_eq!(l.ffn, FfnKind::None);
            }
            'E' => assert_eq!(
                *l,
                LayerDescription {
                    mixer: Mixer::None,
                    ffn: FfnKind::Moe
                }
            ),
            other => unreachable!("{other}"),
        }
    }
    assert_eq!(m.state_elems_per_sequence(), 23 * 542_720);
    assert_eq!(m.dtype, Some(Dtype::Bf16));
    assert_eq!(m.family, FamilyStatus::Listed);
    assert_eq!(
        m.conventions,
        [
            Convention::PositionFreeAttention,
            Convention::NormEpsFamilyDefault,
            Convention::LogitSoftcapFamilyDefault,
            Convention::TiedEmbeddingsFamilyDefault,
            // `num_experts_per_tok` is absent from the extract.
            Convention::ExpertsPerTokenFamilyDefault,
        ]
    );
}

#[test]
fn gemma4_has_per_layer_geometry_shared_pages_and_proportional_rotation() {
    let m = read(GEMMA4);
    assert_eq!(
        (m.layers.len(), m.hidden_size, m.vocab_size),
        (42, 2_560, 262_144)
    );
    let first_shared = 42 - 18;
    for (i, l) in m.layers.iter().enumerate() {
        let a = attention(l);
        assert_eq!(l.ffn, FfnKind::Dense);
        assert_eq!(a.scale, 1.0, "the family's fixed scale");
        if l.kind() == LayerKind::FullAttention {
            assert_eq!((a.q_heads, a.kv_heads, a.head_dim), (8, 2, 512));
            // Proportional: a quarter of 512 is 128 rotated dimensions, pairs
            // (i, i + 256), exponent over the whole head.
            assert_eq!(
                a.position,
                Position::Rope {
                    kind: RopeKind::Proportional,
                    fraction: 0.25,
                    pairs: half_split(128, 512, 256),
                    theta: 1e6,
                    origin: RopeOrigin {
                        scheme: Origin::Stated,
                        theta: Origin::Stated,
                        fraction: Origin::Stated,
                    },
                }
            );
        } else {
            assert_eq!(a.span, Span::Sliding { window: 512 });
            assert_eq!((a.q_heads, a.kv_heads, a.head_dim), (8, 2, 256));
            assert_eq!(
                a.position,
                Position::Rope {
                    kind: RopeKind::Default,
                    fraction: 1.0,
                    pairs: half_split(256, 256, 128),
                    theta: 1e4,
                    origin: RopeOrigin {
                        scheme: Origin::Stated,
                        theta: Origin::Stated,
                        // The sliding entry states no fraction: every dimension rotates.
                        fraction: Origin::ReferenceDefault,
                    },
                }
            );
        }
        if i < first_shared {
            assert_eq!(a.kv_source, None);
        } else {
            let source = a.kv_source.expect("a shared layer reads an earlier one") as usize;
            assert!(source < first_shared);
            assert_eq!(m.layers[source].kind(), l.kind());
            assert_eq!(attention(&m.layers[source]).kv_source, None);
            assert!(
                (source + 1..first_shared).all(|j| m.layers[j].kind() != l.kind()),
                "the last earlier layer of the same kind"
            );
        }
    }
    assert!(!m.has_recurrent());
    assert_eq!(m.dtype, Some(Dtype::Bf16), "stated under the key `dtype`");
    assert_eq!(m.family, FamilyStatus::Listed);
    assert_eq!(
        m.conventions,
        [
            [Convention::UnitAttentionScale].as_slice(),
            NUMERIC_RULES_NO_EXPERTS.as_slice()
        ]
        .concat()
    );
}

#[test]
fn muse_glimmer_has_position_free_global_layers_a_stated_query_scale_and_no_stated_dtype() {
    let m = read(MUSE);
    assert_eq!(
        (m.layers.len(), m.hidden_size, m.vocab_size),
        (52, 6_656, 202_048)
    );
    for l in &m.layers {
        let a = attention(l);
        assert_eq!((a.q_heads, a.kv_heads, a.head_dim), (32, 2, 128));
        // The configuration states qk_scale_factor; the reference default
        // (3.87) applies only when it is absent.
        assert_eq!(a.scale, (43.78405189107103 / 128f64.sqrt()) as f32);
        match a.span {
            Span::Global => assert_eq!(a.position, Position::None),
            Span::Sliding { window } => {
                assert_eq!(window, 2_048);
                assert_eq!(
                    a.position,
                    Position::Rope {
                        kind: RopeKind::Default,
                        fraction: 1.0,
                        pairs: half_split(128, 128, 64),
                        theta: 500_000.0,
                        origin: RopeOrigin {
                            scheme: Origin::ReferenceDefault,
                            theta: Origin::Stated,
                            fraction: Origin::ReferenceDefault,
                        },
                    }
                );
            }
        }
    }
    // The source described this model as float32. Its configuration states
    // no element type at all (audit finding D5).
    assert_eq!(m.dtype, None);
    assert_eq!(m.family, FamilyStatus::Listed);
    assert_eq!(
        m.conventions,
        [
            [Convention::QueryScale {
                factor: Origin::Stated
            }]
            .as_slice(),
            NUMERIC_RULES_NO_EXPERTS.as_slice()
        ]
        .concat()
    );
}

#[test]
fn qwq_is_a_dense_stack_whose_family_is_not_listed() {
    let m = read(QWQ);
    assert_eq!(
        (m.layers.len(), m.hidden_size, m.vocab_size),
        (64, 5_120, 152_064)
    );
    for l in &m.layers {
        assert_eq!(l.ffn, FfnKind::Dense);
        assert_eq!(
            attention(l),
            Attention {
                span: Span::Global, // `use_sliding_window` is false
                q_heads: 40,
                kv_heads: 8,
                head_dim: 128, // 5,120 / 40: not stated
                scale: (1.0 / 128f64.sqrt()) as f32,
                position: Position::Rope {
                    kind: RopeKind::Default,
                    fraction: 1.0,
                    pairs: half_split(128, 128, 64),
                    theta: 1e6,
                    origin: RopeOrigin {
                        scheme: Origin::ReferenceDefault,
                        theta: Origin::Stated,
                        fraction: Origin::ReferenceDefault,
                    },
                },
                kv_source: None,
            }
        );
    }
    assert_eq!(m.dtype, Some(Dtype::Bf16));
    assert_eq!(m.family, FamilyStatus::Unlisted);
    // The configuration states no head_dim; the description says so.
    assert_eq!(
        m.conventions,
        [
            [Convention::HeadDimFromHiddenSize].as_slice(),
            NUMERIC_RULES_NO_EXPERTS.as_slice()
        ]
        .concat()
    );
}

#[test]
fn an_encoder_is_refused() {
    assert_eq!(
        from_config_json(BGE_M3).unwrap_err().to_string(),
        "discover.architectures: not a causal language model (an encoder or an embedding head) \
         (architectures=[\"XLMRobertaModel\"], accepted_endings=ForCausalLM|ForConditionalGeneration)"
    );
}

#[test]
fn discovery_reads_exactly_the_facts_the_resolver_is_tested_on() {
    for (json, by_hand, name) in [
        (QWEN36, real_models::qwen36(), "qwen3.6"),
        (NEMOTRON_H, real_models::nemotron_h(), "nemotron-h"),
        (GEMMA4, real_models::gemma4_e4b(), "gemma4"),
        (MUSE, real_models::muse_glimmer(), "muse glimmer"),
        (QWQ, real_models::qwq_32b(), "qwq"),
    ] {
        assert_eq!(read(json).facts(), by_hand, "{name}");
    }
}

#[test]
fn the_family_note_names_the_type_and_where_its_entry_was_read() {
    let gemma = family_of(GEMMA4).unwrap();
    assert_eq!(gemma.model_type, "gemma4_text");
    assert_eq!(gemma.status, FamilyStatus::Listed);
    assert!(gemma.read_from.unwrap().contains("gemma4_text.py"));

    let qwen = family_of(QWEN36).unwrap();
    assert_eq!(
        (qwen.model_type.as_str(), qwen.status),
        ("qwen3_5_moe_text", FamilyStatus::Listed)
    );
    assert!(qwen
        .read_from
        .unwrap()
        .contains("no description-side convention"));

    let qwq = family_of(QWQ).unwrap();
    assert_eq!(
        (qwq.model_type.as_str(), qwq.status, qwq.read_from),
        ("qwen2", FamilyStatus::Unlisted, None)
    );
}
