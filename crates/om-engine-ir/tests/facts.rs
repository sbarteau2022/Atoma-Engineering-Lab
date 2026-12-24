//! The rules `ModelFacts::validate` holds a model's facts to, each at its edge.
//!
//! Provenance: written in this repository, 2026-12-24; the older tests stood
//! in `src/model.rs`.

use om_engine_ir::fact::Fact;
use om_engine_ir::model::{
    Dtype, ExpertGeometry, F32Bits, FfnKind, LayerFacts, LayerKind, LogitSoftcap, ModelFacts,
    ModelNumerics, PositionFacts, RopeFacts, RopeKind, RopeLayout, RotaryPairs,
};

fn one(layer: LayerFacts) -> ModelFacts {
    ModelFacts {
        layers: vec![layer],
        vocab_size: 1000,
        dtype: Some(Dtype::F32),
        hidden_size: 64,
        numerics: ModelNumerics::UNKNOWN,
    }
}

#[test]
fn a_sliding_layer_without_a_window_is_refused_with_its_values() {
    let e = one(LayerFacts::sliding_attention(FfnKind::Dense, 2, 256, 0))
        .validate()
        .unwrap_err();
    assert_eq!(
        e.to_string(),
        "model.layers[0]: a window belongs to sliding attention only (kind=sliding_attention, \
         ffn=dense, kv_heads=2, head_dim=256, window=0, state_elems=0)"
    );
}

#[test]
fn a_layer_that_reads_pages_must_name_an_earlier_owner_of_the_same_shape() {
    let owner = LayerFacts::full_attention(FfnKind::Dense, 2, 256);
    let mut m = one(owner);
    m.layers.push(owner.reading(0));
    assert!(m.validate().is_ok());
    assert_eq!(m.kv_elems_per_token(), 2 * 2 * 256, "the reader adds none");

    m.layers[1] = LayerFacts::full_attention(FfnKind::Dense, 2, 512).reading(0);
    let e = m.validate().unwrap_err().to_string();
    assert!(e.starts_with("model.layers[1]: kv_source must be"), "{e}");
    m.layers[1] = owner.reading(1);
    assert!(m.validate().is_err(), "a layer cannot read itself");
    // One page slot is written for one kind and one window.
    let sliding = |w| LayerFacts::sliding_attention(FfnKind::Dense, 2, 256, w);
    for (first, reader, ok) in [
        (sliding(512), sliding(512), true),
        (sliding(512), sliding(1024), false),
        (sliding(1024), sliding(512), false),
        (
            LayerFacts::full_attention(FfnKind::Dense, 4, 256),
            owner,
            false,
        ),
        (sliding(512), owner, false),
        (owner, sliding(512), false),
    ] {
        m.layers = vec![first, reader.reading(0)];
        assert_eq!(m.validate().is_ok(), ok, "{first:?} {reader:?}");
    }
    m.layers = vec![owner, owner.reading(0), owner.reading(1)];
    assert!(m.validate().is_err(), "a reader owns no pages to read");
}

fn f32b(x: f32) -> F32Bits {
    F32Bits::from_bits(x.to_bits())
}

fn rope(fraction: f32, theta: f32) -> PositionFacts {
    PositionFacts::Rope(RopeFacts {
        kind: RopeKind::Default,
        fraction: f32b(fraction),
        pairs: RotaryPairs {
            dims: 8,
            freq_dims: 8,
            layout: RopeLayout::HalfSplit { partner_offset: 4 },
        },
        theta: f32b(theta),
    })
}

fn attn() -> LayerFacts {
    LayerFacts::full_attention(FfnKind::Dense, 2, 8).with_attention(4, f32b(0.5), rope(1.0, 1e4))
}

#[test]
fn the_numeric_facts_of_a_layer_obey_their_rules() {
    assert!(one(attn()).validate().is_ok());
    let cases: Vec<(&str, ModelFacts, &str)> = vec![
        (
            "query heads not a multiple of K/V heads",
            one(
                LayerFacts::full_attention(FfnKind::Dense, 2, 8).with_attention(
                    3,
                    f32b(0.5),
                    rope(1.0, 1e4),
                ),
            ),
            "query heads must be a positive multiple of K/V heads",
        ),
        (
            "zero query heads",
            one(
                LayerFacts::full_attention(FfnKind::Dense, 2, 8).with_attention(
                    0,
                    f32b(0.5),
                    rope(1.0, 1e4),
                ),
            ),
            "query heads must be a positive multiple of K/V heads",
        ),
        (
            "scale of zero",
            one(
                LayerFacts::full_attention(FfnKind::Dense, 2, 8).with_attention(
                    4,
                    f32b(0.0),
                    rope(1.0, 1e4),
                ),
            ),
            "the attention scale must be above zero",
        ),
        (
            "scale NaN",
            one(
                LayerFacts::full_attention(FfnKind::Dense, 2, 8).with_attention(
                    4,
                    f32b(f32::NAN),
                    rope(1.0, 1e4),
                ),
            ),
            "the attention scale not a finite number",
        ),
        (
            "rotated share above one",
            one(
                LayerFacts::full_attention(FfnKind::Dense, 2, 8).with_attention(
                    4,
                    f32b(0.5),
                    rope(1.5, 1e4),
                ),
            ),
            "the rotated share is above 1",
        ),
        (
            "rotary base of infinity",
            one(
                LayerFacts::full_attention(FfnKind::Dense, 2, 8).with_attention(
                    4,
                    f32b(0.5),
                    rope(1.0, f32::INFINITY),
                ),
            ),
            "the rotary base not a finite number",
        ),
        (
            "a rotary pair layout that does not fit the head",
            one(
                LayerFacts::full_attention(FfnKind::Dense, 2, 8).with_attention(
                    4,
                    f32b(0.5),
                    PositionFacts::Rope(RopeFacts {
                        kind: RopeKind::Default,
                        fraction: f32b(1.0),
                        pairs: RotaryPairs {
                            dims: 16,
                            freq_dims: 16,
                            layout: RopeLayout::Interleaved,
                        },
                        theta: f32b(1e4),
                    }),
                ),
            ),
            "the rotated pairs do not fit inside the head",
        ),
        (
            "no experts on a sparse layer is a hole, not an absence",
            {
                let mut l = LayerFacts::gated_delta(FfnKind::Moe, 64);
                l.experts = Fact::NotApplicable;
                one(l)
            },
            "a sparse feed-forward part has experts, stated or unknown",
        ),
        (
            "experts on a dense layer",
            one(LayerFacts::gated_delta(FfnKind::Dense, 64)
                .with_experts(ExpertGeometry { count: 4, top_k: 2 })),
            "a feed-forward part that is not sparse has no experts",
        ),
        (
            "zero experts",
            one(LayerFacts::gated_delta(FfnKind::Moe, 64)
                .with_experts(ExpertGeometry { count: 0, top_k: 0 })),
            "the experts are not a valid top-k selection",
        ),
        (
            "more experts per token than experts",
            one(LayerFacts::gated_delta(FfnKind::Moe, 64)
                .with_experts(ExpertGeometry { count: 4, top_k: 5 })),
            "the experts are not a valid top-k selection",
        ),
        (
            "zero experts per token",
            one(LayerFacts::gated_delta(FfnKind::Moe, 64)
                .with_experts(ExpertGeometry { count: 4, top_k: 0 })),
            "the experts are not a valid top-k selection",
        ),
        (
            "attention facts on a recurrent layer",
            one(LayerFacts::gated_delta(FfnKind::Dense, 64).with_attention(
                4,
                f32b(0.5),
                PositionFacts::None,
            )),
            "a layer without attention has no q_heads",
        ),
    ];
    for (name, mut facts, want) in cases {
        for at in 0..2 {
            let e = facts.validate().unwrap_err().to_string();
            assert!(e.contains(want), "{name}: {e}");
            assert!(e.starts_with(&format!("model.layers[{at}]")), "{name}: {e}");
            // Then behind a layer that is right.
            facts.layers.insert(0, attn());
        }
    }
    for top_k in [1, 4] {
        let experts = ExpertGeometry { count: 4, top_k };
        one(LayerFacts::gated_delta(FfnKind::Moe, 64).with_experts(experts))
            .validate()
            .unwrap();
    }
    // A zero hidden size and a bad epsilon are refused at the model.
    let mut m = one(attn());
    m.hidden_size = 0;
    assert!(m
        .validate()
        .unwrap_err()
        .to_string()
        .contains("hidden_size"));
    let mut m = one(attn());
    m.numerics.norm_eps = Fact::Known(f32b(0.0));
    assert!(m
        .validate()
        .unwrap_err()
        .to_string()
        .contains("model.norm_eps"));
    let mut m = one(attn());
    m.numerics.logit_softcap = Fact::Known(LogitSoftcap::Tanh(f32b(-1.0)));
    assert!(m
        .validate()
        .unwrap_err()
        .to_string()
        .contains("model.logit_softcap"));
}

/// The bound on either count (`MAX_ELEMS` in `model.rs`).
const MAX_ELEMS: u64 = 1 << 30;

fn refusal(m: &ModelFacts) -> String {
    m.validate().unwrap_err().to_string()
}

#[test]
fn counts_a_byte_size_could_wrap_on_are_refused_by_name() {
    let kv = |heads, dim| LayerFacts::full_attention(FfnKind::Dense, heads, dim);
    let state = |n| LayerFacts::gated_delta(FfnKind::Dense, n);
    let many = |layers: &[LayerFacts]| ModelFacts {
        layers: layers.to_vec(),
        ..one(layers[0])
    };
    // 2^64 elements a token in all, which 64 bits would hold as 0.
    let wide = many(&[kv(1 << 31, 1 << 31); 2]);
    assert_eq!(wide.kv_elems_per_token(), u64::MAX);
    let deep = many(&[state(1 << 63); 2]);
    assert_eq!(deep.state_elems_per_sequence(), u64::MAX);
    // Each count is accepted at the bound and refused one layer above it.
    let kv_at = many(&[kv(1 << 15, 1 << 14), state(MAX_ELEMS)]);
    assert_eq!(kv_at.kv_elems_per_token(), MAX_ELEMS);
    kv_at.validate().unwrap();
    let kv_over = many(&[kv(1 << 15, 1 << 14), kv(1, 1)]);
    let state_over = many(&[state(MAX_ELEMS), state(1)]);
    for (m, what) in [
        (wide, "K/V elements per token"),
        (kv_over, "K/V elements per token"),
        (deep, "state elements per sequence"),
        (state_over, "state elements per sequence"),
    ] {
        let e = refusal(&m);
        assert!(e.starts_with(&format!("model.layers: {what} are")), "{e}");
    }
}

/// `q_heads * head_dim` that wraps 32 bits to the width the checkpoint has
/// passed the MLX executor's shape check (2026-12-24).
#[test]
fn query_heads_wider_than_the_engine_can_size_are_refused() {
    let wide = |q| {
        let l = LayerFacts::full_attention(FfnKind::Dense, 2, 8);
        l.with_attention(q, f32b(0.5), PositionFacts::None)
    };
    one(wide(1 << 26)).validate().unwrap();
    let mut reader = one(attn());
    reader.layers.push(wide(4 + (1 << 29)).reading(0));
    for m in [
        one(wide((1 << 26) + 2)),
        one(wide(4 + (1 << 29))),
        one(wide(4 + (1 << 31))),
        reader,
    ] {
        let e = refusal(&m);
        assert!(e.contains("the query heads are wider than"), "{e}");
    }
}

#[test]
fn a_field_that_belongs_to_another_kind_of_layer_is_refused() {
    let attention = LayerFacts::full_attention(FfnKind::Dense, 2, 8);
    let recurrent = LayerFacts::gated_delta(FfnKind::Dense, 64);
    let bare = LayerFacts::mlp_only(FfnKind::Dense);
    type Set = (&'static str, fn(&mut LayerFacts));
    let set: [Set; 5] = [
        ("kv_heads", |l| l.kv_heads = 1),
        ("head_dim", |l| l.head_dim = 1),
        ("window", |l| l.window = 1),
        ("kv_source", |l| l.kv_source = Some(0)),
        ("state_elems", |l| l.state_elems = 1),
    ];
    for (layer, fields, want) in [
        (recurrent, &set[..4], "a recurrent layer has no attention"),
        (bare, &set[..], "a mixer-less layer has no mixer fields"),
        (attention, &set[2..3], "a window belongs to sliding"),
        (attention, &set[4..], "attention carries no recurrent state"),
    ] {
        for (field, change) in fields {
            let mut m = one(attention);
            m.layers.push(layer);
            m.validate().unwrap();
            change(&mut m.layers[1]);
            let e = refusal(&m);
            assert!(e.contains(want), "{field}: {e}");
        }
    }
    for (heads, dim) in [(0, 8), (2, 0)] {
        let e = refusal(&one(LayerFacts::full_attention(FfnKind::Dense, heads, dim)));
        assert!(e.contains("attention needs kv_heads and head_dim"), "{e}");
    }
}

#[test]
fn the_model_counts_are_over_every_layer() {
    let m = ModelFacts {
        layers: vec![
            LayerFacts::full_attention(FfnKind::Dense, 2, 8),
            LayerFacts::gated_delta(FfnKind::Dense, 64),
            LayerFacts::mamba2(FfnKind::None, 32),
            LayerFacts::mamba2(FfnKind::None, 32),
        ],
        ..one(attn())
    };
    assert_eq!(m.state_elems_per_sequence(), 128);
    assert_eq!(m.count(LayerKind::Mamba2), 2);
    assert_eq!(m.count(LayerKind::MlpOnly), 0);
    assert!(m.has_recurrent() && !one(attn()).has_recurrent());
}

#[test]
fn an_element_type_has_its_width_and_its_name() {
    let stated = [Dtype::F32, Dtype::Bf16, Dtype::F16].map(|d| (d.bytes(), d.name()));
    assert_eq!(stated, [(4, "f32"), (2, "bf16"), (2, "f16")]);
}

#[test]
fn a_model_with_no_mixer_is_refused() {
    let e = one(LayerFacts::mlp_only(FfnKind::Moe))
        .validate()
        .unwrap_err();
    assert_eq!(
        e.to_string(),
        "model.layers: no layer has a mixer (attention or recurrence)"
    );
}
