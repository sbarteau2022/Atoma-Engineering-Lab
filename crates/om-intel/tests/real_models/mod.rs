//! The five real architectures the resolver is tested on, as model facts.
//!
//! Each is typed by hand from a real checkpoint configuration
//! (`crates/om-discover/testdata/*.json`, from
//! `Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`). They are not trusted on
//! their own: `crates/om-discover/tests/real_configs.rs` mounts this file and
//! asserts that model discovery reads exactly these facts from the same
//! configurations. No model here is made up.

#![allow(dead_code)] // each test crate that mounts this file uses its own subset

use om_ir::model::{Dtype, FfnKind, LayerFacts, ModelFacts};

/// Qwen3.6-35B-A3B (`qwen3_6_moe_text_config.json`): 40 layers, every fourth
/// is global attention (2 K/V heads of 256), the rest gated-delta with
/// 548,864 state elements each; every feed-forward is a sparse MoE; bf16.
pub fn qwen36() -> ModelFacts {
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
        dtype: Some(Dtype::Bf16),
    }
}

/// Nemotron-H 30B (`nemotron_h_30b_a3b.json`): Mamba2 layers (542,720 state
/// elements), six NoPE attention layers (2 K/V heads of 128) and MoE-only
/// layers, in the config's own pattern string.
pub fn nemotron_h() -> ModelFacts {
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
        dtype: Some(Dtype::Bf16),
    }
}

/// Gemma 4 E4B (`gemma4_e4b.json`): 42 layers in the pattern five sliding
/// (window 512, 2 K/V heads of 256) then one global (2 K/V heads of 512);
/// the last 18 layers read the pages of the last earlier layer of their kind.
pub fn gemma4_e4b() -> ModelFacts {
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
        dtype: Some(Dtype::Bf16),
    }
}

/// Muse Glimmer (`muse_glimmer.json`): 52 layers, three sliding (window
/// 2,048) then one global, all with 2 K/V heads of 128. Its configuration
/// states no element type.
pub fn muse_glimmer() -> ModelFacts {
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
        dtype: None,
    }
}

/// QwQ-32B (`qwq_32b_qwen2.json`): 64 global-attention layers, 8 K/V heads
/// of 128.
pub fn qwq_32b() -> ModelFacts {
    ModelFacts {
        layers: vec![LayerFacts::full_attention(FfnKind::Dense, 8, 128); 64],
        vocab_size: 152_064,
        dtype: Some(Dtype::Bf16),
    }
}
