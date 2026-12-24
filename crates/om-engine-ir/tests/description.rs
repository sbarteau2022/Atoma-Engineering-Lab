//! The rules `ModelDescription::validate` holds a description to, and the view
//! its facts give.
//!
//! Provenance: written in this repository, 2026-12-24; the older tests stood
//! in `src/model/description.rs`.

use om_engine_ir::fact::Fact;
use om_engine_ir::model::{
    Attention, ExpertGeometry, F32Bits, FamilyStatus, FfnKind, Injection, InjectionSite,
    LayerDescription, LayerFacts, LayerKind, Mixer, ModelDescription, ModelNumerics, Origin,
    Position, PositionFacts, RopeFacts, RopeKind, RopeLayout, RopeOrigin, RotaryPairs, Span, Tppe,
    TppeArm, TppeRadialLaw,
};

fn rope(dims: u32, partner_offset: u32) -> Position {
    Position::Rope {
        kind: RopeKind::Default,
        pairs: RotaryPairs {
            dims,
            freq_dims: dims,
            layout: RopeLayout::HalfSplit { partner_offset },
        },
        theta: 10_000.0,
        fraction: 1.0,
        origin: RopeOrigin {
            scheme: Origin::ReferenceDefault,
            theta: Origin::Stated,
            fraction: Origin::ReferenceDefault,
        },
    }
}

fn attention(position: Position) -> LayerDescription {
    LayerDescription {
        mixer: Mixer::Attention(Attention {
            span: Span::Global,
            q_heads: 8,
            kv_heads: 2,
            head_dim: 64,
            scale: 0.125,
            position,
            kv_source: None,
        }),
        ffn: FfnKind::Dense,
    }
}

fn model(layers: Vec<LayerDescription>) -> ModelDescription {
    ModelDescription {
        layers,
        hidden_size: 512,
        vocab_size: 1000,
        dtype: None,
        family: FamilyStatus::Unlisted,
        conventions: Vec::new(),
        tppe: None,
        injections: Vec::new(),
        feature_levels: 0,
        numerics: ModelNumerics::UNKNOWN,
        experts: Fact::Unknown,
    }
}

const TPPE: Tppe = Tppe {
    arm: TppeArm::MultiscaleSpiralV3,
    radial_law: TppeRadialLaw::LinearLogV1,
    omega_fast: 0.1,
    omega_slow: 0.05,
    coupling_fast: 0.3,
    coupling_slow: 0.15,
    drive_fast: 0.0,
    drive_slow: 0.0,
    radial_start: 0.0,
    radial_span: 0.01,
    radial_gain: 0.05,
    multiscale_base: 1e4,
};

#[test]
fn the_facts_view_keeps_what_sizing_reads_and_drops_the_rest() {
    let sliding = LayerDescription {
        mixer: Mixer::Attention(Attention {
            span: Span::Sliding { window: 512 },
            q_heads: 8,
            kv_heads: 2,
            head_dim: 64,
            scale: 1.0,
            position: Position::None,
            kv_source: None,
        }),
        ffn: FfnKind::Dense,
    };
    let recurrent = LayerDescription {
        mixer: Mixer::GatedDelta { state_elems: 448 },
        ffn: FfnKind::Moe,
    };
    let m = model(vec![attention(rope(64, 32)), sliding, recurrent]);
    m.validate().unwrap();
    let f = m.facts();
    // Sizing reads these (the constructors state no more than that).
    let sized: Vec<(LayerKind, u32, u32, u32, u64)> = f
        .layers
        .iter()
        .map(|l| (l.kind, l.kv_heads, l.head_dim, l.window, l.state_elems))
        .collect();
    assert_eq!(
        sized,
        vec![
            (LayerKind::FullAttention, 2, 64, 0, 0),
            (LayerKind::SlidingAttention, 2, 64, 512, 0),
            (LayerKind::GatedDelta, 0, 0, 0, 448),
        ]
    );
    // The identity record reads the rest: the description states it for
    // an attention layer, and the facts of a recurrent layer have none.
    assert_eq!(
        f.layers[0],
        LayerFacts::full_attention(FfnKind::Dense, 2, 64).with_attention(
            8,
            F32Bits::from_bits(0.125f32.to_bits()),
            PositionFacts::Rope(RopeFacts {
                kind: RopeKind::Default,
                fraction: F32Bits::from_bits(1.0f32.to_bits()),
                pairs: RotaryPairs {
                    dims: 64,
                    freq_dims: 64,
                    layout: RopeLayout::HalfSplit { partner_offset: 32 },
                },
                theta: F32Bits::from_bits(10_000.0f32.to_bits()),
            })
        )
    );
    assert_eq!(
        f.layers[1],
        LayerFacts::sliding_attention(FfnKind::Dense, 2, 64, 512).with_attention(
            8,
            F32Bits::from_bits(1.0f32.to_bits()),
            PositionFacts::None
        )
    );
    // A sparse feed-forward part has experts the model has not stated.
    assert_eq!(f.layers[2], LayerFacts::gated_delta(FfnKind::Moe, 448));
    assert_eq!(f.layers[2].experts, Fact::Unknown);
    assert_eq!(f.hidden_size, 512);
    assert_eq!(f.numerics, ModelNumerics::UNKNOWN);
    assert_eq!(f.dtype, None, "an unstated element type stays unstated");
    assert_eq!(m.state_elems_per_sequence(), 448);
    assert!(m.has_recurrent());
}

#[test]
fn rotated_pairs_that_do_not_fit_the_head_are_refused_with_their_values() {
    let e = model(vec![attention(rope(64, 48))]).validate().unwrap_err();
    assert_eq!(
        e.to_string(),
        "model.layers[0]: the rotated pairs do not fit inside the head (rope_dims=64, \
         rope_freq_dims=64, layout=half-split, partner_offset=48, head_dim=64)"
    );
    let e = model(vec![attention(rope(6, 2))]).validate().unwrap_err();
    assert!(e.to_string().contains("do not fit"), "{e}");
    let e = model(vec![attention(rope(7, 32))]).validate().unwrap_err();
    assert!(e.to_string().contains("must be even and above zero"), "{e}");
}

#[test]
fn the_phase_encoder_replaces_rotation_only_where_rotation_was() {
    let base = model(vec![attention(rope(64, 32)), attention(Position::None)]);
    let switched = base.with_tppe(TPPE);
    switched.validate().unwrap();
    let positions: Vec<Position> = switched
        .layers
        .iter()
        .map(|l| match l.mixer {
            Mixer::Attention(a) => a.position,
            _ => unreachable!("both layers are attention"),
        })
        .collect();
    assert!(
        matches!(positions[0], Position::Tppe { pairs } if pairs.dims == 64),
        "{positions:?}"
    );
    assert_eq!(positions[1], Position::None);

    // Parameters with no layer using them, and the reverse, are refused.
    let mut stray = base.clone();
    stray.tppe = Some(TPPE);
    assert_eq!(
        stray.validate().unwrap_err().to_string(),
        "model.tppe: parameters are required exactly when a layer uses the phase encoder \
         (layer_uses_it=false, parameters_present=true)"
    );
    let mut missing = switched;
    missing.tppe = None;
    assert!(missing.validate().is_err());
}

#[test]
fn head_counts_that_do_not_divide_are_refused() {
    let mut m = model(vec![attention(Position::None)]);
    if let Mixer::Attention(a) = &mut m.layers[0].mixer {
        a.kv_heads = 3;
    }
    assert_eq!(
        m.validate().unwrap_err().to_string(),
        "model.layers[0]: query heads must be a positive multiple of K/V heads (q_heads=8, \
         kv_heads=3)"
    );
}

/// Every rule on a number of an attention layer, at its edges: what the
/// facts check must hold for the description, whose floats become bits.
#[test]
fn a_number_of_an_attention_layer_is_checked_at_every_edge() {
    const MIN: f32 = f32::from_bits(1); // the smallest subnormal
    const ABOVE_ONE: f32 = f32::from_bits(0x3f80_0001);
    let with = |change: &dyn Fn(&mut Attention)| {
        let mut m = model(vec![attention(rope(64, 32))]);
        if let Mixer::Attention(a) = &mut m.layers[0].mixer {
            change(a);
        }
        m.validate()
    };
    let floats = |x: f32| {
        [
            with(&|a| a.scale = x),
            with(&|a| {
                if let Position::Rope { theta, .. } = &mut a.position {
                    *theta = x;
                }
            }),
            with(&|a| {
                if let Position::Rope { fraction, .. } = &mut a.position {
                    *fraction = x;
                }
            }),
        ]
        .map(|r| r.is_ok())
    };
    for x in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(floats(x), [false; 3], "{x}");
    }
    for x in [0.0, -0.0, -MIN, -1.0] {
        assert_eq!(floats(x), [false; 3], "{x}");
    }
    for x in [MIN, f32::MIN_POSITIVE, 1.0] {
        assert_eq!(floats(x), [true; 3], "{x}");
    }
    for x in [ABOVE_ONE, f32::MAX] {
        assert_eq!(floats(x), [true, true, false], "{x}");
    }
    for (q, kv, ok) in [(8, 8, true), (0, 2, false), (7, 2, false), (8, 0, false)] {
        let r = with(&|a| (a.q_heads, a.kv_heads) = (q, kv));
        assert_eq!(r.is_ok(), ok, "{q} {kv}: {r:?}");
    }
    // The pairs, under rotation and under the phase encoder, whose pairs
    // the facts do not carry.
    let split = |partner_offset| RopeLayout::HalfSplit { partner_offset };
    for (dims, freq_dims, layout, ok) in [
        (64, 64, split(32), true),
        (62, 1, split(33), true),
        (64, 64, split(33), false),
        (64, 64, split(31), false),
        (64, 64, split(u32::MAX), false),
        (0, 64, split(32), false),
        (63, 64, split(32), false),
        (64, 0, split(32), false),
        (64, 64, RopeLayout::Interleaved, true),
        (66, 64, RopeLayout::Interleaved, false),
    ] {
        let want = RotaryPairs {
            dims,
            freq_dims,
            layout,
        };
        // Behind a layer that is right.
        let mut m = model(vec![attention(rope(64, 32)); 2]);
        if let Mixer::Attention(Attention {
            position: Position::Rope { pairs, .. },
            ..
        }) = &mut m.layers[1].mixer
        {
            *pairs = want;
        }
        assert_eq!(m.validate().is_ok(), ok, "{want:?}");
        assert_eq!(m.with_tppe(TPPE).validate().is_ok(), ok, "{want:?}");
    }
}

#[test]
fn what_the_facts_do_not_carry_is_checked_on_the_description() {
    let experts = Fact::Known(ExpertGeometry { count: 4, top_k: 2 });
    let ffn = |ffn, experts| {
        let mut m = model(vec![attention(Position::None)]);
        m.layers[0].ffn = ffn;
        m.experts = experts;
        m.validate().map_err(|e| e.to_string())
    };
    for (kind, stated, ok) in [
        (FfnKind::Moe, experts, true),
        (FfnKind::Moe, Fact::Unknown, true),
        (FfnKind::Moe, Fact::NotApplicable, false),
        (FfnKind::Dense, Fact::NotApplicable, true),
        (FfnKind::Dense, Fact::Unknown, true),
        (FfnKind::Dense, experts, false),
    ] {
        let r = ffn(kind, stated);
        assert_eq!(r.is_ok(), ok, "{kind:?} {stated:?}: {r:?}");
        assert!(ok || r.unwrap_err().starts_with("model.experts: "));
    }
    for (site, level, ok) in [
        (InjectionSite::Input, 1, true),
        (InjectionSite::AfterLayer(0), 0, true),
        (InjectionSite::Input, 2, false),
        (InjectionSite::AfterLayer(1), 0, false),
    ] {
        let mut m = model(vec![attention(Position::None)]);
        m.feature_levels = 2;
        m.injections = vec![Injection { site, level }];
        assert_eq!(m.validate().is_ok(), ok, "{site:?} {level}");
    }
    assert!(!model(vec![attention(Position::None)]).has_recurrent());
}
