//! The five real architectures the resolver is tested on, as model facts.
//!
//! Each is typed by hand from a real checkpoint configuration
//! (`crates/om-discover/testdata/*.json`, from
//! `Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`). They are not trusted on
//! their own: `crates/om-discover/tests/real_configs.rs` mounts this file and
//! asserts that model discovery reads exactly these facts from the same
//! configurations. No model here is made up.
//!
//! The numeric facts (hidden size, epsilon, cap, tying, rotary, experts,
//! per-layer heads, scale and position) are typed by hand too, as exact
//! single-precision bit patterns worked out outside the program under test
//! (`python3 struct.pack('<f', x)`), each beside the configuration key it was
//! read from. Where the key is absent from these architecture-only extracts,
//! the value is the family's named rule (`om-discover/src/family.rs`,
//! `NUMERIC_FAMILIES`, which cites the upstream class attribute), and the
//! comment says so: those are not facts about the real checkpoint's own file.
//! The weight format is `Unknown`: only a weight file's header states it.
//!
//! Provenance: written in this repository (first added in commit 8208df2,
//! 2026-12-13, "Rebuild model discovery in the workspace (intake
//! IR-A-ADAPT-01, stage I7)").

#![allow(dead_code)] // each test crate that mounts this file uses its own subset

use om_engine_ir::fact::Fact;
use om_engine_ir::model::{
    Dtype, ExpertGeometry, F32Bits, FfnKind, LayerFacts, LogitSoftcap, ModelFacts, ModelNumerics,
    PositionFacts, RopeFacts, RopeKind, RopeLayout, RopeScaling, RotaryPairs,
};
use om_engine_ir::substrate::{Arch, Backend, Backends, Os, Substrate};

/// An `f32` by its bit pattern.
pub const fn f(bits: u32) -> F32Bits {
    F32Bits::from_bits(bits)
}

const ONE: u32 = 0x3f80_0000; // 1.0
const EPS_1E6: u32 = 0x3586_37bd; // 1e-6
const EPS_1E5: u32 = 0x3727_c5ac; // 1e-5
const SCALE_HEAD_128: u32 = 0x3db5_04f3; // 1 / sqrt(128)

pub fn half_split(dims: u32, freq_dims: u32, partner_offset: u32) -> RotaryPairs {
    RotaryPairs {
        dims,
        freq_dims,
        layout: RopeLayout::HalfSplit { partner_offset },
    }
}

fn rope(kind: RopeKind, fraction: u32, pairs: RotaryPairs, theta: u32) -> PositionFacts {
    PositionFacts::Rope(RopeFacts {
        kind,
        fraction: f(fraction),
        pairs,
        theta: f(theta),
    })
}

/// The model-level numeric facts a configuration and its family's rules
/// state; the weight format stays `Unknown` (no weight file).
fn numerics(eps: u32, softcap: LogitSoftcap, tied: bool) -> ModelNumerics {
    ModelNumerics {
        norm_eps: Fact::Known(f(eps)),
        logit_softcap: Fact::Known(softcap),
        tied_embeddings: Fact::Known(tied),
        rope_scaling: Fact::Known(RopeScaling::None),
        weights: Fact::Unknown,
    }
}

/// Qwen3.6-35B-A3B (`qwen3_6_moe_text_config.json`): 40 layers, every fourth
/// is global attention (2 K/V heads of 256), the rest gated-delta with
/// 548,864 state elements each; every feed-forward is a sparse MoE; bf16.
pub fn qwen36() -> ModelFacts {
    // text_config.num_experts = 256, num_experts_per_tok = 8.
    let experts = ExpertGeometry {
        count: 256,
        top_k: 8,
    };
    let layers = (0..40)
        .map(|i| {
            if (i + 1) % 4 == 0 {
                // num_attention_heads = 16; head_dim = 256 gives the scale
                // 256^-0.5 = 1/16 (no family scale). rope_parameters:
                // type "default", partial_rotary_factor 0.25 (-> 64 of 256
                // rotated, half-split), rope_theta 10000000.
                LayerFacts::full_attention(FfnKind::Moe, 2, 256)
                    .with_attention(
                        16,
                        f(0x3d80_0000), // 1/16
                        rope(
                            RopeKind::Default,
                            0x3e80_0000,
                            half_split(64, 64, 32),
                            0x4b18_9680,
                        ),
                    )
                    .with_experts(experts)
            } else {
                LayerFacts::gated_delta(FfnKind::Moe, 548_864).with_experts(experts)
            }
        })
        .collect();
    ModelFacts {
        layers,
        vocab_size: 248_320,
        dtype: Some(Dtype::Bf16),
        // text_config.hidden_size = 2048.
        hidden_size: 2_048,
        // rms_norm_eps, final_logit_softcapping and tie_word_embeddings are
        // absent from the extract: family rule qwen3_5_moe_text (1e-6, no cap,
        // false). rope_parameters.type "default": no scaling.
        numerics: numerics(EPS_1E6, LogitSoftcap::Absent, false),
    }
}

/// Nemotron-H 30B (`nemotron_h_30b_a3b.json`): Mamba2 layers (542,720 state
/// elements), six NoPE attention layers (2 K/V heads of 128) and MoE-only
/// layers, in the config's own pattern string.
pub fn nemotron_h() -> ModelFacts {
    // n_routed_experts = 128; num_experts_per_tok is absent: family rule
    // nemotron_h (2). Not a fact about the real 30B-A3B file.
    let experts = ExpertGeometry {
        count: 128,
        top_k: 2,
    };
    let layers = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
        .chars()
        .map(|c| match c {
            'M' => LayerFacts::mamba2(FfnKind::None, 542_720),
            // num_attention_heads = 32, head_dim = 128: scale 128^-0.5; the
            // family's attention has no rotation (no_rope: Position::None).
            '*' => LayerFacts::full_attention(FfnKind::None, 2, 128).with_attention(
                32,
                f(SCALE_HEAD_128),
                PositionFacts::None,
            ),
            'E' => LayerFacts::mlp_only(FfnKind::Moe).with_experts(experts),
            other => panic!("unexpected pattern character {other}"),
        })
        .collect();
    ModelFacts {
        layers,
        vocab_size: 131_072,
        dtype: Some(Dtype::Bf16),
        // hidden_size = 2688.
        hidden_size: 2_688,
        // `layer_norm_epsilon` (the family's own key) is absent: family rule
        // nemotron_h (1e-5); no cap; tie_word_embeddings absent: false.
        numerics: numerics(EPS_1E5, LogitSoftcap::Absent, false),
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
        // num_attention_heads = 8; the family's fixed attention scale is 1.0.
        let own = if global {
            // global_head_dim = 512; rope_parameters.full_attention: type
            // "proportional", partial_rotary_factor 0.25, rope_theta 1000000.0
            // (128 of 512 rotated, pairs (i, i + 256)).
            LayerFacts::full_attention(FfnKind::Dense, 2, 512).with_attention(
                8,
                f(ONE),
                rope(
                    RopeKind::Proportional,
                    0x3e80_0000,
                    half_split(128, 512, 256),
                    0x4974_2400,
                ),
            )
        } else {
            // head_dim = 256; rope_parameters.sliding_attention: type
            // "default", rope_theta 10000.0, no fraction (all 256 rotate).
            LayerFacts::sliding_attention(FfnKind::Dense, 2, 256, 512).with_attention(
                8,
                f(ONE),
                rope(
                    RopeKind::Default,
                    ONE,
                    half_split(256, 256, 128),
                    0x461c_4000,
                ),
            )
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
        // text_config.hidden_size = 2560.
        hidden_size: 2_560,
        // rms_norm_eps absent: family rule gemma4_text (1e-6);
        // final_logit_softcapping absent: the rule's None (no cap);
        // tie_word_embeddings absent: the rule's True. num_experts is null:
        // no expert layer.
        numerics: numerics(EPS_1E6, LogitSoftcap::Absent, true),
    }
}

/// Muse Glimmer (`muse_glimmer.json`): 52 layers, three sliding (window
/// 2,048) then one global, all with 2 K/V heads of 128. Its configuration
/// states no element type.
pub fn muse_glimmer() -> ModelFacts {
    let layers = (0..52)
        .map(|i| {
            // num_attention_heads = 32; qk_scale_factor = 43.78405189107103
            // over sqrt(head_dim = 128): 3.87000...
            let scale = f(0x4077_ae14);
            if (i + 1) % 4 == 0 {
                // no_rope_layers = 1 at the global layers: no rotation.
                LayerFacts::full_attention(FfnKind::Dense, 2, 128).with_attention(
                    32,
                    scale,
                    PositionFacts::None,
                )
            } else {
                // rope_theta = 500000.0, no fraction, no type: every one of
                // the 128 dimensions rotates.
                LayerFacts::sliding_attention(FfnKind::Dense, 2, 128, 2_048).with_attention(
                    32,
                    scale,
                    rope(
                        RopeKind::Default,
                        ONE,
                        half_split(128, 128, 64),
                        0x48f4_2400,
                    ),
                )
            }
        })
        .collect();
    ModelFacts {
        layers,
        vocab_size: 202_048,
        dtype: None,
        // hidden_size = 6656.
        hidden_size: 6_656,
        // rms_norm_eps absent: family rule muse_glimmer (1e-5);
        // final_logit_softcapping absent: the rule's 20.0; tying: false.
        numerics: numerics(EPS_1E5, LogitSoftcap::Tanh(f(0x41a0_0000)), false),
    }
}

/// QwQ-32B (`qwq_32b_qwen2.json`): 64 global-attention layers, 8 K/V heads
/// of 128.
pub fn qwq_32b() -> ModelFacts {
    // num_attention_heads = 40, hidden_size 5120 / 40 = head_dim 128 (not
    // stated); rope_theta = 1000000.0, no type, no fraction.
    let layer = LayerFacts::full_attention(FfnKind::Dense, 8, 128).with_attention(
        40,
        f(SCALE_HEAD_128),
        rope(
            RopeKind::Default,
            ONE,
            half_split(128, 128, 64),
            0x4974_2400,
        ),
    );
    ModelFacts {
        layers: vec![layer; 64],
        vocab_size: 152_064,
        dtype: Some(Dtype::Bf16),
        // hidden_size = 5120.
        hidden_size: 5_120,
        // rms_norm_eps absent from the extract: family rule qwen2 (1e-6).
        // The real QwQ-32B file is believed to state 1e-5; this extract does
        // not, so what is asserted is the rule, not the checkpoint.
        numerics: numerics(EPS_1E6, LogitSoftcap::Absent, false),
    }
}

/// The owner's M1 of §9 R-003, as the probe printed it on 2026-12-12.
pub fn m1() -> Substrate {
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
pub fn cloud_x86() -> Substrate {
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
