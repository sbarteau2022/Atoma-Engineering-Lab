//! The facts the identity needs, read from the real checkpoint
//! configurations in `testdata/` and compared with values written here by
//! hand from the configuration text, each beside the key it was read from.
//!
//! The five extracts are `Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`,
//! architecture fields only. None of them states `rms_norm_eps` (or
//! `layer_norm_epsilon`), `tie_word_embeddings` or `final_logit_softcapping`,
//! and only Qwen3.6 states `num_experts_per_tok`. A value the expectation
//! below calls "rule" is therefore what the family's named rule in
//! `om-discover/src/family.rs` (`NUMERIC_FAMILIES`, which cites the upstream
//! class attribute) gives for the absent key. It is a fact about the family's
//! reference class, **not** about the real checkpoint, whose own
//! `config.json` is not in this repository.
//!
//! Every float is an exact `f32` bit pattern worked out outside this program
//! (`python3 struct.pack('<f', x)`), never `x as f32` of the code under test.
//!
//! Provenance: written in this repository (first added in commit 5235e16,
//! 2026-12-13, "Carry numeric, geometry and element-type facts from real
//! files into the model identity").

use om_discover::from_config_json;
use om_ir::core::Fact::{self, Known, NotApplicable, Unknown};
use om_ir::model::{
    Convention, Dtype, ExpertGeometry, F32Bits, FfnKind, LayerFacts, LayerKind, LogitSoftcap,
    ModelDescription, ModelFacts, PositionFacts, RopeFacts, RopeKind, RopeLayout, RopeScaling,
    RotaryPairs,
};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

const QWEN36: &str = include_str!("../testdata/qwen3_6_moe_text_config.json");
const NEMOTRON_H: &str = include_str!("../testdata/nemotron_h_30b_a3b.json");
const GEMMA4: &str = include_str!("../testdata/gemma4_e4b.json");
const MUSE: &str = include_str!("../testdata/muse_glimmer.json");
const QWQ: &str = include_str!("../testdata/qwq_32b_qwen2.json");

const EXTRACTS: [(&str, &str); 5] = [
    ("qwen36", QWEN36),
    ("nemotron", NEMOTRON_H),
    ("gemma4", GEMMA4),
    ("muse", MUSE),
    ("qwq", QWQ),
];

fn read(json: &str) -> ModelDescription {
    from_config_json(json).unwrap_or_else(|e| panic!("{e}"))
}

fn refusal(json: &str) -> String {
    match from_config_json(json) {
        Ok(_) => panic!("accepted"),
        Err(e) => e.to_string(),
    }
}

fn bits(b: u32) -> F32Bits {
    F32Bits::from_bits(b)
}

const ONE: u32 = 0x3f80_0000; // 1.0
const QUARTER: u32 = 0x3e80_0000; // 0.25
const EPS_1E6: u32 = 0x3586_37bd; // 1e-6
const EPS_1E5: u32 = 0x3727_c5ac; // 1e-5
const SCALE_128: u32 = 0x3db5_04f3; // 128^-0.5

fn half_split(dims: u32, freq_dims: u32, partner_offset: u32) -> RotaryPairs {
    RotaryPairs {
        dims,
        freq_dims,
        layout: RopeLayout::HalfSplit { partner_offset },
    }
}

fn rope(kind: RopeKind, fraction: u32, pairs: RotaryPairs, theta: u32) -> Fact<PositionFacts> {
    Known(PositionFacts::Rope(RopeFacts {
        kind,
        fraction: bits(fraction),
        pairs,
        theta: bits(theta),
    }))
}

/// What one layer's facts must be, field by field.
struct Want {
    kind: LayerKind,
    ffn: FfnKind,
    kv_heads: u32,
    head_dim: u32,
    window: u32,
    kv_source: Option<u32>,
    state_elems: u64,
    q_heads: Fact<u32>,
    attn_scale: Fact<F32Bits>,
    position: Fact<PositionFacts>,
    experts: Fact<ExpertGeometry>,
}

fn check_layer(model: &str, i: usize, got: &LayerFacts, want: &Want) {
    let at = |what: &str| format!("{model} layer {i} {what}");
    assert_eq!(got.kind, want.kind, "{}", at("kind"));
    assert_eq!(got.ffn, want.ffn, "{}", at("ffn"));
    assert_eq!(got.kv_heads, want.kv_heads, "{}", at("kv_heads"));
    assert_eq!(got.head_dim, want.head_dim, "{}", at("head_dim"));
    assert_eq!(got.window, want.window, "{}", at("window"));
    assert_eq!(got.kv_source, want.kv_source, "{}", at("kv_source"));
    assert_eq!(got.state_elems, want.state_elems, "{}", at("state_elems"));
    assert_eq!(got.q_heads, want.q_heads, "{}", at("q_heads"));
    assert_eq!(got.attn_scale, want.attn_scale, "{}", at("attn_scale"));
    assert_eq!(got.position, want.position, "{}", at("position"));
    assert_eq!(got.experts, want.experts, "{}", at("experts"));
}

/// What the model-level facts must be.
struct Model {
    hidden: u32,
    vocab: u32,
    dtype: Option<Dtype>,
    eps: u32,
    cap: LogitSoftcap,
    tied: bool,
}

fn model_level(model: &str, f: &ModelFacts, want: Model) {
    assert_eq!(f.hidden_size, want.hidden, "{model} hidden_size");
    assert_eq!(f.vocab_size, want.vocab, "{model} vocab_size");
    assert_eq!(f.dtype, want.dtype, "{model} dtype");
    assert_eq!(
        f.numerics.norm_eps,
        Known(bits(want.eps)),
        "{model} norm_eps"
    );
    assert_eq!(
        f.numerics.logit_softcap,
        Known(want.cap),
        "{model} logit_softcap"
    );
    assert_eq!(f.numerics.tied_embeddings, Known(want.tied), "{model} tied");
    assert_eq!(
        f.numerics.rope_scaling,
        Known(RopeScaling::None),
        "{model} rope_scaling"
    );
    // Only a weight file's header can state this.
    assert_eq!(f.numerics.weights, Unknown, "{model} weights");
}

#[test]
fn qwen3_6_facts_are_the_ones_its_configuration_states() {
    let d = read(QWEN36);
    let f = d.facts();
    model_level(
        "qwen36",
        &f,
        Model {
            hidden: 2_048,             // text_config "hidden_size": 2048
            vocab: 248_320,            // text_config "vocab_size": 248320
            dtype: Some(Dtype::Bf16),  // "torch_dtype": "bfloat16"
            eps: EPS_1E6, // absent: rule qwen3_5_moe_text, `rms_norm_eps: float = 1e-6`
            cap: LogitSoftcap::Absent, // absent: the class has no final_logit_softcapping
            tied: false,  // absent: rule `tie_word_embeddings: bool = False`
        },
    );
    assert_eq!(f.layers.len(), 40, "text_config \"num_hidden_layers\": 40");
    // text_config "num_experts": 256 and "num_experts_per_tok": 8
    let experts = Known(ExpertGeometry {
        count: 256,
        top_k: 8,
    });
    for (i, l) in f.layers.iter().enumerate() {
        let want = if (i + 1).is_multiple_of(4) {
            // "layer_types"[3] = "full_attention"
            Want {
                kind: LayerKind::FullAttention,
                ffn: FfnKind::Moe, // "num_experts": 256
                kv_heads: 2,       // "num_key_value_heads": 2
                head_dim: 256,     // "head_dim": 256
                window: 0,         // no "sliding_window"
                kv_source: None,
                state_elems: 0,
                q_heads: Known(16),                   // "num_attention_heads": 16
                attn_scale: Known(bits(0x3d80_0000)), // 256^-0.5 = 1/16
                // "rope_parameters": {"type": "default",
                //   "partial_rotary_factor": 0.25, "rope_theta": 10000000}:
                // a quarter of 256 = 64 rotated dimensions, half-split
                position: rope(
                    RopeKind::Default,
                    QUARTER,
                    half_split(64, 64, 32),
                    0x4b18_9680,
                ),
                experts,
            }
        } else {
            // "layer_types"[i] = "linear_attention"
            Want {
                kind: LayerKind::GatedDelta,
                ffn: FfnKind::Moe,
                kv_heads: 0,
                head_dim: 0,
                window: 0,
                kv_source: None,
                // "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                // "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                // "linear_conv_kernel_dim": 4:
                // 32*128*128 + 3 * (2*16*128 + 32*128) = 548,864
                state_elems: 548_864,
                q_heads: NotApplicable,
                attn_scale: NotApplicable,
                position: NotApplicable,
                experts,
            }
        };
        check_layer("qwen36", i, l, &want);
    }
    // Which of these came from a rule and not from the file.
    assert_eq!(
        d.conventions,
        [
            Convention::NormEpsFamilyDefault,
            Convention::LogitSoftcapFamilyDefault,
            Convention::TiedEmbeddingsFamilyDefault,
        ]
    );
}

#[test]
fn nemotron_h_facts_are_the_ones_its_configuration_states() {
    let d = read(NEMOTRON_H);
    let f = d.facts();
    model_level(
        "nemotron",
        &f,
        Model {
            hidden: 2_688,             // "hidden_size": 2688
            vocab: 131_072,            // "vocab_size": 131072
            dtype: Some(Dtype::Bf16),  // "torch_dtype": "bfloat16"
            eps: EPS_1E5, // absent: rule nemotron_h, `layer_norm_epsilon: float = 1e-5`
            cap: LogitSoftcap::Absent, // absent: the class has no final_logit_softcapping
            tied: false,  // absent: rule `tie_word_embeddings: bool = False`
        },
    );
    // "hybrid_override_pattern": one block per layer
    let pattern = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
    assert_eq!(f.layers.len(), pattern.len(), "\"num_hidden_layers\": 52");
    for (i, (l, block)) in f.layers.iter().zip(pattern.chars()).enumerate() {
        let want = match block {
            // M: Mamba2. "mamba_num_heads": 64, "mamba_head_dim": 64,
            // "ssm_state_size": 128, "n_groups": 8, "conv_kernel": 4:
            // 64*64*128 + 3 * (64*64 + 2*8*128) = 542,720
            'M' => Want {
                kind: LayerKind::Mamba2,
                ffn: FfnKind::None,
                kv_heads: 0,
                head_dim: 0,
                window: 0,
                kv_source: None,
                state_elems: 542_720,
                q_heads: NotApplicable,
                attn_scale: NotApplicable,
                position: NotApplicable,
                experts: NotApplicable,
            },
            // *: attention, "num_attention_heads": 32, "num_key_value_heads": 2,
            // "head_dim": 128; the family's attention has no rotation
            '*' => Want {
                kind: LayerKind::FullAttention,
                ffn: FfnKind::None,
                kv_heads: 2,
                head_dim: 128,
                window: 0, // "sliding_window": null
                kv_source: None,
                state_elems: 0,
                q_heads: Known(32),
                attn_scale: Known(bits(SCALE_128)), // 128^-0.5
                position: Known(PositionFacts::None),
                experts: NotApplicable,
            },
            // E: sparse feed-forward only. "n_routed_experts": 128;
            // "num_experts_per_tok" is absent: rule nemotron_h, `= 2`
            'E' => Want {
                kind: LayerKind::MlpOnly,
                ffn: FfnKind::Moe,
                kv_heads: 0,
                head_dim: 0,
                window: 0,
                kv_source: None,
                state_elems: 0,
                q_heads: NotApplicable,
                attn_scale: NotApplicable,
                position: NotApplicable,
                experts: Known(ExpertGeometry {
                    count: 128,
                    top_k: 2,
                }),
            },
            other => unreachable!("{other}"),
        };
        check_layer("nemotron", i, l, &want);
    }
    assert_eq!(
        d.conventions,
        [
            Convention::PositionFreeAttention,
            Convention::NormEpsFamilyDefault,
            Convention::LogitSoftcapFamilyDefault,
            Convention::TiedEmbeddingsFamilyDefault,
            Convention::ExpertsPerTokenFamilyDefault,
        ]
    );
}

#[test]
fn gemma4_facts_are_the_ones_its_configuration_states() {
    let d = read(GEMMA4);
    let f = d.facts();
    model_level(
        "gemma4",
        &f,
        Model {
            hidden: 2_560,             // text_config "hidden_size": 2560
            vocab: 262_144,            // text_config "vocab_size": 262144
            dtype: Some(Dtype::Bf16),  // "dtype": "bfloat16"
            eps: EPS_1E6,              // absent: rule gemma4_text, `rms_norm_eps: float = 1e-6`
            cap: LogitSoftcap::Absent, // absent: rule `final_logit_softcapping: float | None = None`
            tied: true,                // absent: rule `tie_word_embeddings: bool = True`
        },
    );
    assert_eq!(f.layers.len(), 42, "text_config \"num_hidden_layers\": 42");
    let first_shared = 42 - 18; // "num_kv_shared_layers": 18
    let global = |i: usize| (i + 1).is_multiple_of(6); // "layer_types": 5 sliding, 1 full
    for (i, l) in f.layers.iter().enumerate() {
        let mut want = if global(i) {
            Want {
                kind: LayerKind::FullAttention,
                ffn: FfnKind::Dense, // "num_experts": null
                kv_heads: 2,         // "num_key_value_heads": 2
                head_dim: 512,       // "global_head_dim": 512
                window: 0,
                kv_source: None,
                state_elems: 0,
                q_heads: Known(8),            // "num_attention_heads": 8
                attn_scale: Known(bits(ONE)), // the family's fixed scale
                // "rope_parameters"."full_attention": {"rope_type":
                // "proportional", "partial_rotary_factor": 0.25,
                // "rope_theta": 1000000.0}: 128 of 512 dimensions rotate,
                // pairs (i, i + 256), exponent over the whole head
                position: rope(
                    RopeKind::Proportional,
                    QUARTER,
                    half_split(128, 512, 256),
                    0x4974_2400,
                ),
                experts: NotApplicable,
            }
        } else {
            Want {
                kind: LayerKind::SlidingAttention,
                ffn: FfnKind::Dense,
                kv_heads: 2,
                head_dim: 256, // "head_dim": 256
                window: 512,   // "sliding_window": 512
                kv_source: None,
                state_elems: 0,
                q_heads: Known(8),
                attn_scale: Known(bits(ONE)),
                // "rope_parameters"."sliding_attention": {"rope_type":
                // "default", "rope_theta": 10000.0}; no fraction: all 256
                // dimensions rotate
                position: rope(
                    RopeKind::Default,
                    ONE,
                    half_split(256, 256, 128),
                    0x461c_4000,
                ),
                experts: NotApplicable,
            }
        };
        if i >= first_shared {
            // The last earlier layer of the same type.
            want.kv_source = Some(
                (0..first_shared)
                    .rev()
                    .find(|j| global(*j) == global(i))
                    .unwrap() as u32,
            );
        }
        check_layer("gemma4", i, l, &want);
    }
    assert_eq!(
        d.conventions,
        [
            Convention::UnitAttentionScale,
            Convention::NormEpsFamilyDefault,
            Convention::LogitSoftcapFamilyDefault,
            Convention::TiedEmbeddingsFamilyDefault,
        ]
    );
}

#[test]
fn muse_glimmer_facts_are_the_ones_its_configuration_states() {
    let d = read(MUSE);
    let f = d.facts();
    model_level(
        "muse",
        &f,
        Model {
            hidden: 6_656,  // "hidden_size": 6656
            vocab: 202_048, // "vocab_size": 202048
            dtype: None,    // no "torch_dtype" or "dtype"
            eps: EPS_1E5,   // absent: rule muse_glimmer, `rms_norm_eps: float = 1e-5`
            // absent: rule `final_logit_softcapping: float = 20.0`
            cap: LogitSoftcap::Tanh(bits(0x41a0_0000)),
            tied: false, // absent: rule `tie_word_embeddings: bool = False`
        },
    );
    assert_eq!(f.layers.len(), 52, "\"num_hidden_layers\": 52");
    for (i, l) in f.layers.iter().enumerate() {
        // "no_rope_layers"[3] = 0, and every fourth after it: no rotation
        // there ("layer_types" has "full_attention" at the same places).
        let want = if (i + 1).is_multiple_of(4) {
            Want {
                kind: LayerKind::FullAttention,
                ffn: FfnKind::Dense,
                kv_heads: 2,   // "num_key_value_heads": 2
                head_dim: 128, // "head_dim": 128
                window: 0,
                kv_source: None,
                state_elems: 0,
                q_heads: Known(32), // "num_attention_heads": 32
                // "qk_scale_factor": 43.78405189107103 / sqrt(128)
                attn_scale: Known(bits(0x4077_ae14)),
                position: Known(PositionFacts::None),
                experts: NotApplicable,
            }
        } else {
            Want {
                kind: LayerKind::SlidingAttention,
                ffn: FfnKind::Dense,
                kv_heads: 2,
                head_dim: 128,
                window: 2_048, // "sliding_window": 2048
                kv_source: None,
                state_elems: 0,
                q_heads: Known(32),
                attn_scale: Known(bits(0x4077_ae14)),
                // "rope_theta": 500000.0, no type, no fraction
                position: rope(
                    RopeKind::Default,
                    ONE,
                    half_split(128, 128, 64),
                    0x48f4_2400,
                ),
                experts: NotApplicable,
            }
        };
        check_layer("muse", i, l, &want);
    }
    assert_eq!(
        d.conventions,
        [
            Convention::QueryScale {
                factor: om_ir::model::Origin::Stated
            },
            Convention::NormEpsFamilyDefault,
            Convention::LogitSoftcapFamilyDefault,
            Convention::TiedEmbeddingsFamilyDefault,
        ]
    );
}

#[test]
fn qwq_facts_are_the_ones_its_configuration_states() {
    let d = read(QWQ);
    let f = d.facts();
    model_level(
        "qwq",
        &f,
        Model {
            hidden: 5_120,            // "hidden_size": 5120
            vocab: 152_064,           // "vocab_size": 152064
            dtype: Some(Dtype::Bf16), // "torch_dtype": "bfloat16"
            // absent: rule qwen2, `rms_norm_eps: float = 1e-6`. The real QwQ-32B
            // file is believed to state 1e-5; the extract does not, so this is
            // the rule's value and not the checkpoint's.
            eps: EPS_1E6,
            cap: LogitSoftcap::Absent, // the qwen2 class has no final_logit_softcapping
            tied: false,               // absent: rule `tie_word_embeddings: bool = False`
        },
    );
    assert_eq!(f.layers.len(), 64, "\"num_hidden_layers\": 64");
    for (i, l) in f.layers.iter().enumerate() {
        let want = Want {
            kind: LayerKind::FullAttention, // "use_sliding_window": false
            ffn: FfnKind::Dense,
            kv_heads: 8,   // "num_key_value_heads": 8
            head_dim: 128, // not stated: 5120 / 40
            window: 0,
            kv_source: None,
            state_elems: 0,
            q_heads: Known(40), // "num_attention_heads": 40
            attn_scale: Known(bits(SCALE_128)),
            // "rope_theta": 1000000.0; no type, no fraction
            position: rope(
                RopeKind::Default,
                ONE,
                half_split(128, 128, 64),
                0x4974_2400,
            ),
            experts: NotApplicable,
        };
        check_layer("qwq", i, l, &want);
    }
    assert_eq!(
        d.conventions,
        [
            Convention::HeadDimFromHiddenSize,
            Convention::NormEpsFamilyDefault,
            Convention::LogitSoftcapFamilyDefault,
            Convention::TiedEmbeddingsFamilyDefault,
        ]
    );
}

// ---------------------------------------------------------------------------
// Each key of each extract, removed in turn.
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum Outcome {
    /// Refused, `discover.<field>:` naming this field. Usually the removed key
    /// itself; otherwise the first thing its absence breaks.
    Refuses(&'static str),
    /// Read, and equal to the unmodified reading.
    Same,
    /// Read, and exactly these top-level fields of the description differ.
    Changes(&'static [&'static str]),
}

/// One row per key (a dotted path) of each extract. The test walks the keys
/// of the extract itself, so a key added to an extract without a row here, or
/// a row left behind for a key that is gone, fails.
const KEYS: &[(&str, &str, Outcome)] = &[
    ("qwen36", "architectures", Outcome::Refuses("architectures")),
    // the text configuration's own model_type (qwen3_5_moe_text) names the family; the root's is the fallback
    ("qwen36", "model_type", Outcome::Same),
    (
        "qwen36",
        "text_config",
        Outcome::Refuses("num_hidden_layers"),
    ),
    // layer_types states the type of every layer; the interval is read only where layer_types is absent
    (
        "qwen36",
        "text_config.full_attention_interval",
        Outcome::Same,
    ),
    (
        "qwen36",
        "text_config.head_dim",
        Outcome::Refuses("rope_parameters.mrope_section"),
    ),
    (
        "qwen36",
        "text_config.hidden_size",
        Outcome::Refuses("hidden_size"),
    ),
    // full_attention_interval = 4 gives the same pattern, so the layers are unchanged
    ("qwen36", "text_config.layer_types", Outcome::Same),
    (
        "qwen36",
        "text_config.linear_conv_kernel_dim",
        Outcome::Refuses("linear_conv_kernel_dim"),
    ),
    (
        "qwen36",
        "text_config.linear_key_head_dim",
        Outcome::Refuses("linear_key_head_dim"),
    ),
    (
        "qwen36",
        "text_config.linear_num_key_heads",
        Outcome::Refuses("linear_num_key_heads"),
    ),
    (
        "qwen36",
        "text_config.linear_num_value_heads",
        Outcome::Refuses("linear_num_value_heads"),
    ),
    (
        "qwen36",
        "text_config.linear_value_head_dim",
        Outcome::Refuses("linear_value_head_dim"),
    ),
    // not a field of any record: no identity field carries the context length
    (
        "qwen36",
        "text_config.max_position_embeddings",
        Outcome::Same,
    ),
    // the root model_type (qwen3_5_moe) is listed under the same numeric rule and the same description rule
    ("qwen36", "text_config.model_type", Outcome::Same),
    (
        "qwen36",
        "text_config.num_attention_heads",
        Outcome::Refuses("num_attention_heads"),
    ),
    (
        "qwen36",
        "text_config.num_experts",
        Outcome::Refuses("num_experts"),
    ),
    // the family rule qwen3_5_moe_text supplies 8, the stated value: facts equal, the convention is recorded
    (
        "qwen36",
        "text_config.num_experts_per_tok",
        Outcome::Changes(&["conventions"]),
    ),
    (
        "qwen36",
        "text_config.num_hidden_layers",
        Outcome::Refuses("num_hidden_layers"),
    ),
    // absent, it reads as the query heads (16) and says so as the KvHeadsFromQueryHeads convention (audit D16)
    (
        "qwen36",
        "text_config.num_key_value_heads",
        Outcome::Changes(&["layers", "conventions"]),
    ),
    // rope_parameters.partial_rotary_factor states the same 0.25 and is read first
    ("qwen36", "text_config.partial_rotary_factor", Outcome::Same),
    // without the object the base falls to the reference default 10000 (Origin::ReferenceDefault, review finding open) and the flat partial_rotary_factor applies
    (
        "qwen36",
        "text_config.rope_parameters",
        Outcome::Changes(&["layers"]),
    ),
    // UNMODELLED: no record field carries the interleaved multi-axis layout, so the key is read by nothing
    (
        "qwen36",
        "text_config.rope_parameters.mrope_interleaved",
        Outcome::Same,
    ),
    // only checked to sum to half the rotated dimensions; no record field carries the sections
    (
        "qwen36",
        "text_config.rope_parameters.mrope_section",
        Outcome::Same,
    ),
    // the flat text_config.partial_rotary_factor states the same 0.25
    (
        "qwen36",
        "text_config.rope_parameters.partial_rotary_factor",
        Outcome::Same,
    ),
    // absent, the base is the reference default 10000 (Origin::ReferenceDefault, uncited: review finding open)
    (
        "qwen36",
        "text_config.rope_parameters.rope_theta",
        Outcome::Changes(&["layers"]),
    ),
    // absent, the scheme is the default one and says so in the layer origin (Stated becomes ReferenceDefault)
    (
        "qwen36",
        "text_config.rope_parameters.type",
        Outcome::Changes(&["layers"]),
    ),
    // the root torch_dtype states the same bfloat16
    ("qwen36", "text_config.torch_dtype", Outcome::Same),
    (
        "qwen36",
        "text_config.vocab_size",
        Outcome::Refuses("vocab_size"),
    ),
    // the text configuration's torch_dtype states the same bfloat16
    ("qwen36", "torch_dtype", Outcome::Same),
    (
        "nemotron",
        "architectures",
        Outcome::Refuses("architectures"),
    ),
    ("nemotron", "conv_kernel", Outcome::Refuses("conv_kernel")),
    // absent, it is hidden_size / query heads (2688 / 32 = 84) as the HeadDimFromHiddenSize convention
    (
        "nemotron",
        "head_dim",
        Outcome::Changes(&["layers", "conventions"]),
    ),
    ("nemotron", "hidden_size", Outcome::Refuses("hidden_size")),
    // KNOWN GAP: without the pattern the 52 layers read as plain attention layers; no refusal (outside the numeric facts)
    (
        "nemotron",
        "hybrid_override_pattern",
        Outcome::Changes(&["layers"]),
    ),
    (
        "nemotron",
        "mamba_head_dim",
        Outcome::Refuses("mamba_head_dim"),
    ),
    (
        "nemotron",
        "mamba_num_heads",
        Outcome::Refuses("mamba_num_heads"),
    ),
    // not a field of any record
    ("nemotron", "max_position_embeddings", Outcome::Same),
    ("nemotron", "model_type", Outcome::Refuses("model_type")),
    ("nemotron", "n_groups", Outcome::Refuses("n_groups")),
    // the expert count is the hole: the layers stay sparse and their experts fact is Unknown, which an identity refuses
    (
        "nemotron",
        "n_routed_experts",
        Outcome::Changes(&["experts"]),
    ),
    (
        "nemotron",
        "num_attention_heads",
        Outcome::Refuses("num_attention_heads"),
    ),
    (
        "nemotron",
        "num_hidden_layers",
        Outcome::Refuses("num_hidden_layers"),
    ),
    // absent, it reads as the query heads (32) as the KvHeadsFromQueryHeads convention (audit D16)
    (
        "nemotron",
        "num_key_value_heads",
        Outcome::Changes(&["layers", "conventions"]),
    ),
    // the family's attention has no rotation, so no layer reads it
    ("nemotron", "partial_rotary_factor", Outcome::Same),
    // the family's attention has no rotation, so no layer reads it
    ("nemotron", "rope_theta", Outcome::Same),
    // null in the extract already: absent and null read alike
    ("nemotron", "sliding_window", Outcome::Same),
    (
        "nemotron",
        "ssm_state_size",
        Outcome::Refuses("ssm_state_size"),
    ),
    // the element type becomes not stated (Option::None); nothing is assumed in its place
    ("nemotron", "torch_dtype", Outcome::Changes(&["dtype"])),
    ("nemotron", "vocab_size", Outcome::Refuses("vocab_size")),
    ("gemma4", "architectures", Outcome::Refuses("architectures")),
    // the text configuration's dtype states the same bfloat16
    ("gemma4", "dtype", Outcome::Same),
    // the text configuration's model_type (gemma4_text) names the family
    ("gemma4", "model_type", Outcome::Same),
    (
        "gemma4",
        "text_config",
        Outcome::Refuses("num_hidden_layers"),
    ),
    // false in the extract; the build refuses true elsewhere, and absent reads as false
    ("gemma4", "text_config.attention_k_eq_v", Outcome::Same),
    // the root dtype states the same bfloat16
    ("gemma4", "text_config.dtype", Outcome::Same),
    // absent, global layers take head_dim (256, not 512)
    (
        "gemma4",
        "text_config.global_head_dim",
        Outcome::Changes(&["layers"]),
    ),
    // absent, it is hidden_size / query heads (2560 / 8 = 320) as the HeadDimFromHiddenSize convention
    (
        "gemma4",
        "text_config.head_dim",
        Outcome::Changes(&["layers", "conventions"]),
    ),
    (
        "gemma4",
        "text_config.hidden_size",
        Outcome::Refuses("hidden_size"),
    ),
    (
        "gemma4",
        "text_config.layer_types",
        Outcome::Refuses("sliding_window"),
    ),
    // not a field of any record
    (
        "gemma4",
        "text_config.max_position_embeddings",
        Outcome::Same,
    ),
    // the root model_type (gemma4) is listed under the same rules
    ("gemma4", "text_config.model_type", Outcome::Same),
    (
        "gemma4",
        "text_config.num_attention_heads",
        Outcome::Refuses("num_attention_heads"),
    ),
    // null in the extract already: absent and null read alike (a dense variant)
    ("gemma4", "text_config.num_experts", Outcome::Same),
    // null in the extract already
    (
        "gemma4",
        "text_config.num_global_key_value_heads",
        Outcome::Same,
    ),
    (
        "gemma4",
        "text_config.num_hidden_layers",
        Outcome::Refuses("num_hidden_layers"),
    ),
    // absent, it reads as the query heads (8) as the KvHeadsFromQueryHeads convention
    (
        "gemma4",
        "text_config.num_key_value_heads",
        Outcome::Changes(&["layers", "conventions"]),
    ),
    // absent, no layer shares pages: the kv_source of the last 18 layers disappears
    (
        "gemma4",
        "text_config.num_kv_shared_layers",
        Outcome::Changes(&["layers"]),
    ),
    (
        "gemma4",
        "text_config.rope_parameters",
        Outcome::Refuses("position"),
    ),
    (
        "gemma4",
        "text_config.rope_parameters.full_attention",
        Outcome::Refuses("position"),
    ),
    // absent, the proportional rotation takes fraction 1 (origin ReferenceDefault)
    (
        "gemma4",
        "text_config.rope_parameters.full_attention.partial_rotary_factor",
        Outcome::Changes(&["layers"]),
    ),
    // absent, the base is the reference default 10000 (uncited, review finding open)
    (
        "gemma4",
        "text_config.rope_parameters.full_attention.rope_theta",
        Outcome::Changes(&["layers"]),
    ),
    // absent, the rotation is the default kind, not proportional (origin ReferenceDefault)
    (
        "gemma4",
        "text_config.rope_parameters.full_attention.rope_type",
        Outcome::Changes(&["layers"]),
    ),
    (
        "gemma4",
        "text_config.rope_parameters.sliding_attention",
        Outcome::Refuses("position"),
    ),
    // absent, the base is the reference default 10000, which happens to be the stated value (origin changes)
    (
        "gemma4",
        "text_config.rope_parameters.sliding_attention.rope_theta",
        Outcome::Changes(&["layers"]),
    ),
    // absent, the scheme is the default one (origin ReferenceDefault)
    (
        "gemma4",
        "text_config.rope_parameters.sliding_attention.rope_type",
        Outcome::Changes(&["layers"]),
    ),
    (
        "gemma4",
        "text_config.sliding_window",
        Outcome::Refuses("sliding_window"),
    ),
    (
        "gemma4",
        "text_config.vocab_size",
        Outcome::Refuses("vocab_size"),
    ),
    ("muse", "architectures", Outcome::Refuses("architectures")),
    // absent, it is hidden_size / query heads (6656 / 32 = 208) as the HeadDimFromHiddenSize convention
    (
        "muse",
        "head_dim",
        Outcome::Changes(&["layers", "conventions"]),
    ),
    ("muse", "hidden_size", Outcome::Refuses("hidden_size")),
    ("muse", "layer_types", Outcome::Refuses("sliding_window")),
    // not a field of any record
    ("muse", "max_position_embeddings", Outcome::Same),
    ("muse", "model_type", Outcome::Refuses("model_type")),
    // absent, every layer rotates: the global layers lose their NoPE
    ("muse", "no_rope_layers", Outcome::Changes(&["layers"])),
    (
        "muse",
        "num_attention_heads",
        Outcome::Refuses("num_attention_heads"),
    ),
    (
        "muse",
        "num_hidden_layers",
        Outcome::Refuses("num_hidden_layers"),
    ),
    // absent, it reads as the query heads (32) as the KvHeadsFromQueryHeads convention
    (
        "muse",
        "num_key_value_heads",
        Outcome::Changes(&["layers", "conventions"]),
    ),
    // absent, the family's reference default 3.87 applies (QueryScale convention, origin ReferenceDefault)
    (
        "muse",
        "qk_scale_factor",
        Outcome::Changes(&["layers", "conventions"]),
    ),
    ("muse", "rope_theta", Outcome::Refuses("position")),
    ("muse", "sliding_window", Outcome::Refuses("sliding_window")),
    ("muse", "vocab_size", Outcome::Refuses("vocab_size")),
    ("qwq", "architectures", Outcome::Refuses("architectures")),
    ("qwq", "hidden_size", Outcome::Refuses("hidden_size")),
    // not a field of any record
    ("qwq", "max_position_embeddings", Outcome::Same),
    ("qwq", "model_type", Outcome::Refuses("model_type")),
    (
        "qwq",
        "num_attention_heads",
        Outcome::Refuses("num_attention_heads"),
    ),
    (
        "qwq",
        "num_hidden_layers",
        Outcome::Refuses("num_hidden_layers"),
    ),
    // absent, it reads as the query heads (40) as the KvHeadsFromQueryHeads convention
    (
        "qwq",
        "num_key_value_heads",
        Outcome::Changes(&["layers", "conventions"]),
    ),
    ("qwq", "rope_theta", Outcome::Refuses("position")),
    // use_sliding_window is false: the window is not read
    ("qwq", "sliding_window", Outcome::Same),
    // the element type becomes not stated (Option::None); nothing is assumed in its place
    ("qwq", "torch_dtype", Outcome::Changes(&["dtype"])),
    (
        "qwq",
        "use_sliding_window",
        Outcome::Refuses("sliding_window"),
    ),
    ("qwq", "vocab_size", Outcome::Refuses("vocab_size")),
];

fn key_paths(v: &Value, prefix: &mut Vec<String>, out: &mut BTreeSet<String>) {
    if let Value::Object(m) = v {
        for (k, x) in m {
            prefix.push(k.clone());
            out.insert(prefix.join("."));
            key_paths(x, prefix, out);
            prefix.pop();
        }
    }
}

/// `json` with the key at `path` removed (`None`) or set.
fn edited(json: &str, path: &str, value: Option<Value>) -> String {
    let mut v: Value = serde_json::from_str(json).unwrap();
    let parts: Vec<&str> = path.split('.').collect();
    let mut cur = &mut v;
    for p in &parts[..parts.len() - 1] {
        cur = cur.get_mut(*p).unwrap_or_else(|| panic!("{path}"));
    }
    let last = parts[parts.len() - 1];
    match value {
        None => {
            cur.as_object_mut().unwrap().remove(last);
        }
        Some(x) => {
            cur.as_object_mut().unwrap().insert(last.to_string(), x);
        }
    }
    v.to_string()
}

fn changed_fields(a: &ModelDescription, b: &ModelDescription) -> Vec<&'static str> {
    let mut out = Vec::new();
    if a.layers != b.layers {
        out.push("layers");
    }
    if a.hidden_size != b.hidden_size {
        out.push("hidden_size");
    }
    if a.vocab_size != b.vocab_size {
        out.push("vocab_size");
    }
    if a.dtype != b.dtype {
        out.push("dtype");
    }
    if a.family != b.family {
        out.push("family");
    }
    if a.conventions != b.conventions {
        out.push("conventions");
    }
    if a.numerics != b.numerics {
        out.push("numerics");
    }
    if a.experts != b.experts {
        out.push("experts");
    }
    out
}

#[test]
fn every_key_of_every_real_extract_has_a_stated_outcome_when_removed() {
    let mut required = 0;
    for (model, json) in EXTRACTS {
        let base = read(json);
        let v: Value = serde_json::from_str(json).unwrap();
        let mut found = BTreeSet::new();
        key_paths(&v, &mut Vec::new(), &mut found);

        let rows: BTreeMap<&str, &Outcome> = KEYS
            .iter()
            .filter(|(m, _, _)| m == &model)
            .map(|(_, p, o)| (*p, o))
            .collect();
        assert_eq!(
            KEYS.iter().filter(|(m, _, _)| m == &model).count(),
            rows.len(),
            "{model}: a key has two rows"
        );
        let listed: BTreeSet<String> = rows.keys().map(|p| p.to_string()).collect();
        assert_eq!(
            found, listed,
            "{model}: the extract's keys and the table's rows differ; every key needs a row"
        );

        for (path, outcome) in &rows {
            let mutated = edited(json, path, None);
            let got = from_config_json(&mutated);
            match (outcome, got) {
                (Outcome::Refuses(field), Err(e)) => {
                    let text = e.to_string();
                    assert!(
                        text.starts_with(&format!("discover.{field}:")),
                        "{model} {path}: refused, but not naming {field}: {text}"
                    );
                    if path.ends_with(field) {
                        required += 1;
                    }
                }
                (Outcome::Same, Ok(d)) => {
                    assert_eq!(d, base, "{model} {path}: expected no change");
                }
                (Outcome::Changes(fields), Ok(d)) => {
                    assert_eq!(
                        &changed_fields(&base, &d),
                        fields,
                        "{model} {path}: the fields that changed"
                    );
                }
                (outcome, got) => panic!(
                    "{model} {path}: expected {outcome:?}, got {:?}",
                    got.map(|_| "a reading")
                ),
            }
        }
    }
    // Not a bound on correctness: a guard that the table is exercising the
    // "required key removed, refused naming it" rows and not only the others.
    assert!(required >= 30, "{required}");
}

#[test]
fn removing_the_expert_count_of_a_sparse_class_is_refused_not_read_as_dense() {
    // Row ("qwen36", "text_config.num_experts") above, spelled out: without
    // the count the 40 sparse layers would be 40 dense ones.
    let text = refusal(&edited(QWEN36, "text_config.num_experts", None));
    assert!(
        text.starts_with(
            "discover.num_experts: the family's configuration class is a sparse-expert class"
        ),
        "{text}"
    );
    assert!(text.contains("model_type=qwen3_5_moe_text"), "{text}");
}

// ---------------------------------------------------------------------------
// The numeric keys the extracts leave out: stated, then removed.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Numeric {
    Eps(u32),
    Cap(LogitSoftcap),
    Tied(bool),
    TopK(u32),
}

fn numeric(d: &ModelDescription, which: &Numeric) -> Numeric {
    match which {
        Numeric::Eps(_) => match d.numerics.norm_eps {
            Known(e) => Numeric::Eps(e.bits()),
            other => panic!("{other:?}"),
        },
        Numeric::Cap(_) => match d.numerics.logit_softcap {
            Known(c) => Numeric::Cap(c),
            other => panic!("{other:?}"),
        },
        Numeric::Tied(_) => match d.numerics.tied_embeddings {
            Known(t) => Numeric::Tied(t),
            other => panic!("{other:?}"),
        },
        Numeric::TopK(_) => match d.experts {
            Known(e) => Numeric::TopK(e.top_k),
            other => panic!("{other:?}"),
        },
    }
}

struct Stated {
    model: &'static str,
    json: &'static str,
    /// The object that holds the key, as a dotted path; "" is the root.
    at: &'static str,
    key: &'static str,
    value: &'static str,
    /// What the file's number gives.
    stated: Numeric,
    /// What its absence gives: the family's named rule.
    rule: Numeric,
    convention: Convention,
}

fn stated_keys() -> Vec<Stated> {
    use Numeric::*;
    let tanh = |b| Cap(LogitSoftcap::Tanh(bits(b)));
    vec![
        Stated {
            model: "qwen36",
            json: QWEN36,
            at: "text_config",
            key: "rms_norm_eps",
            value: "1.5e-6",
            stated: Eps(0x35c9_539c),
            rule: Eps(EPS_1E6),
            convention: Convention::NormEpsFamilyDefault,
        },
        Stated {
            model: "qwen36",
            json: QWEN36,
            at: "text_config",
            key: "tie_word_embeddings",
            value: "true",
            stated: Tied(true),
            rule: Tied(false),
            convention: Convention::TiedEmbeddingsFamilyDefault,
        },
        Stated {
            model: "qwen36",
            json: QWEN36,
            at: "text_config",
            key: "num_experts_per_tok",
            value: "4",
            stated: TopK(4),
            rule: TopK(8),
            convention: Convention::ExpertsPerTokenFamilyDefault,
        },
        Stated {
            model: "nemotron",
            json: NEMOTRON_H,
            at: "",
            key: "layer_norm_epsilon",
            value: "2e-5",
            stated: Eps(0x37a7_c5ac),
            rule: Eps(EPS_1E5),
            convention: Convention::NormEpsFamilyDefault,
        },
        Stated {
            model: "nemotron",
            json: NEMOTRON_H,
            at: "",
            key: "tie_word_embeddings",
            value: "true",
            stated: Tied(true),
            rule: Tied(false),
            convention: Convention::TiedEmbeddingsFamilyDefault,
        },
        Stated {
            model: "nemotron",
            json: NEMOTRON_H,
            at: "",
            key: "num_experts_per_tok",
            value: "6",
            stated: TopK(6),
            rule: TopK(2),
            convention: Convention::ExpertsPerTokenFamilyDefault,
        },
        Stated {
            model: "gemma4",
            json: GEMMA4,
            at: "text_config",
            key: "rms_norm_eps",
            value: "1e-5",
            stated: Eps(EPS_1E5),
            rule: Eps(EPS_1E6),
            convention: Convention::NormEpsFamilyDefault,
        },
        Stated {
            model: "gemma4",
            json: GEMMA4,
            at: "text_config",
            key: "tie_word_embeddings",
            value: "false",
            stated: Tied(false),
            rule: Tied(true),
            convention: Convention::TiedEmbeddingsFamilyDefault,
        },
        Stated {
            model: "gemma4",
            json: GEMMA4,
            at: "text_config",
            key: "final_logit_softcapping",
            value: "30.0",
            stated: tanh(0x41f0_0000),
            rule: Cap(LogitSoftcap::Absent),
            convention: Convention::LogitSoftcapFamilyDefault,
        },
        Stated {
            model: "muse",
            json: MUSE,
            at: "",
            key: "rms_norm_eps",
            value: "1e-6",
            stated: Eps(EPS_1E6),
            rule: Eps(EPS_1E5),
            convention: Convention::NormEpsFamilyDefault,
        },
        Stated {
            model: "muse",
            json: MUSE,
            at: "",
            key: "tie_word_embeddings",
            value: "true",
            stated: Tied(true),
            rule: Tied(false),
            convention: Convention::TiedEmbeddingsFamilyDefault,
        },
        Stated {
            model: "muse",
            json: MUSE,
            at: "",
            key: "final_logit_softcapping",
            value: "30.0",
            stated: tanh(0x41f0_0000),
            rule: tanh(0x41a0_0000),
            convention: Convention::LogitSoftcapFamilyDefault,
        },
        Stated {
            model: "qwq",
            json: QWQ,
            at: "",
            key: "rms_norm_eps",
            value: "1e-5",
            stated: Eps(EPS_1E5),
            rule: Eps(EPS_1E6),
            convention: Convention::NormEpsFamilyDefault,
        },
        Stated {
            model: "qwq",
            json: QWQ,
            at: "",
            key: "tie_word_embeddings",
            value: "false",
            stated: Tied(false),
            rule: Tied(false),
            convention: Convention::TiedEmbeddingsFamilyDefault,
        },
    ]
}

fn path(s: &Stated) -> String {
    if s.at.is_empty() {
        s.key.to_string()
    } else {
        format!("{}.{}", s.at, s.key)
    }
}

#[test]
fn a_stated_numeric_key_is_read_and_its_absence_is_the_named_rule() {
    for s in stated_keys() {
        let value: Value = serde_json::from_str(s.value).unwrap();
        let with = edited(s.json, &path(&s), Some(value));
        let d_with = read(&with);
        let d_without = read(&edited(&with, &path(&s), None));
        let name = format!("{} {}", s.model, s.key);
        assert_eq!(numeric(&d_with, &s.stated), s.stated, "{name}: stated");
        assert_eq!(numeric(&d_without, &s.rule), s.rule, "{name}: rule");
        assert!(!d_with.conventions.contains(&s.convention), "{name}");
        assert!(d_without.conventions.contains(&s.convention), "{name}");
        // Nothing else moves: the layers and every other numeric are the same.
        assert_eq!(d_with.layers, d_without.layers, "{name}: layers");
    }
}

#[test]
fn a_stated_number_that_is_out_of_its_domain_or_of_the_wrong_type_is_refused_naming_the_key() {
    // (model json, key path, JSON value, expected refusal text start)
    let cases: &[(&str, &str, &str, &str)] = &[
        (QWEN36, "text_config.rms_norm_eps", "\"1e-6\"", "discover.rms_norm_eps: must be a number"),
        (QWEN36, "text_config.rms_norm_eps", "0", "discover.rms_norm_eps: must be above zero"),
        (QWEN36, "text_config.rms_norm_eps", "-1e-6", "discover.rms_norm_eps: must be above zero"),
        (QWEN36, "text_config.rms_norm_eps", "1e-50", "discover.rms_norm_eps: rounds to zero in single precision"),
        (QWEN36, "text_config.rms_norm_eps", "1e39", "discover.rms_norm_eps: above the largest single-precision number"),
        (QWEN36, "text_config.tie_word_embeddings", "\"false\"", "discover.tie_word_embeddings: must be true or false"),
        (QWEN36, "text_config.tie_word_embeddings", "0", "discover.tie_word_embeddings: must be true or false"),
        // The qwen3_5 classes have no cap: a stated one would be ignored by
        // the reference, so it is refused rather than recorded.
        (QWEN36, "text_config.final_logit_softcapping", "30.0", "discover.final_logit_softcapping: the family's reference code applies no logit soft cap"),
        (QWEN36, "text_config.num_experts_per_tok", "0", "discover.num_experts_per_tok: the experts chosen per token must be between 1 and the expert count"),
        (QWEN36, "text_config.num_experts_per_tok", "257", "discover.num_experts_per_tok: the experts chosen per token must be between 1 and the expert count"),
        (QWEN36, "text_config.num_experts_per_tok", "\"8\"", "discover.num_experts_per_tok: must be a non-negative integer"),
        (QWEN36, "text_config.rope_parameters.type", "\"yarn\"", "discover.rope_parameters.type: a rotary variant this build cannot represent"),
        (QWEN36, "text_config.rope_parameters.type", "\"linear\"", "discover.rope_parameters.type: a rotary variant this build cannot represent"),
        (QWEN36, "text_config.rope_parameters.partial_rotary_factor", "0", "discover.partial_rotary_factor: must be above 0 and at most 1"),
        (QWEN36, "text_config.rope_parameters.partial_rotary_factor", "1.5", "discover.partial_rotary_factor: must be above 0 and at most 1"),
        (QWEN36, "text_config.rope_parameters.rope_theta", "0", "discover.rope_theta: must be finite and above zero"),
        (QWEN36, "text_config.rope_parameters.rope_theta", "-5", "discover.rope_theta: must be finite and above zero"),
        (GEMMA4, "text_config.rope_parameters.full_attention.rope_type", "\"longrope\"", "discover.rope_parameters.full_attention.rope_type: a rotary variant this build cannot represent"),
        // Where no attention layer rotates (nemotron_h's has none) the layer
        // reader never looks at the object; the numeric reader still does,
        // so a scaling extension cannot hide there.
        (NEMOTRON_H, "rope_scaling", "{\"rope_type\": \"yarn\", \"factor\": 2.0}", "discover.rope_scaling.rope_type: a rotary scaling extension this build cannot represent"),
        (GEMMA4, "text_config.final_logit_softcapping", "0", "discover.final_logit_softcapping: must be above zero"),
        (MUSE, "final_logit_softcapping", "-1.0", "discover.final_logit_softcapping: must be above zero"),
        (MUSE, "rms_norm_eps", "true", "discover.rms_norm_eps: must be a number"),
        // The family's own key: `rms_norm_eps` is not nemotron_h's.
        (NEMOTRON_H, "layer_norm_epsilon", "[1e-5]", "discover.layer_norm_epsilon: must be a number"),
    ];
    for (json, path, value, want) in cases {
        let v: Value = serde_json::from_str(value).unwrap();
        let text = refusal(&edited(json, path, Some(v)));
        assert!(text.starts_with(want), "{path}={value}: {text}");
    }
}

#[test]
fn a_key_of_another_family_is_not_the_key_the_family_reads() {
    // nemotron_h reads `layer_norm_epsilon`; `rms_norm_eps` is nobody's key
    // there, so stating it changes nothing.
    let base = read(NEMOTRON_H);
    let with = edited(NEMOTRON_H, "rms_norm_eps", Some(serde_json::json!(3e-3)));
    assert_eq!(read(&with), base);
}

#[test]
fn a_family_with_no_rule_has_no_default_for_an_absent_key() {
    // The same QwQ text under a model type the table does not list.
    let unlisted = edited(QWQ, "model_type", Some(serde_json::json!("llama")));
    let d = read(&unlisted);
    assert_eq!(d.numerics.norm_eps, Unknown);
    assert_eq!(d.numerics.logit_softcap, Unknown);
    assert_eq!(d.numerics.tied_embeddings, Unknown);
    assert_eq!(d.numerics.rope_scaling, Known(RopeScaling::None));
    assert!(d.conventions.iter().all(|c| !matches!(
        c,
        Convention::NormEpsFamilyDefault
            | Convention::LogitSoftcapFamilyDefault
            | Convention::TiedEmbeddingsFamilyDefault
    )));
    // Stated, each is a fact.
    let stated = edited(&unlisted, "rms_norm_eps", Some(serde_json::json!(1e-5)));
    let stated = edited(
        &stated,
        "tie_word_embeddings",
        Some(serde_json::json!(false)),
    );
    let stated = edited(
        &stated,
        "final_logit_softcapping",
        Some(serde_json::json!(30.0)),
    );
    let d = read(&stated);
    assert_eq!(d.numerics.norm_eps, Known(bits(EPS_1E5)));
    assert_eq!(d.numerics.tied_embeddings, Known(false));
    assert_eq!(
        d.numerics.logit_softcap,
        Known(LogitSoftcap::Tanh(bits(0x41f0_0000)))
    );

    // Experts of an unlisted family: the count is stated, the number per
    // token has no default.
    let moe = edited(
        QWEN36,
        "text_config.model_type",
        Some(serde_json::json!("foo_moe_text")),
    );
    let moe = edited(&moe, "model_type", Some(serde_json::json!("foo_moe")));
    assert_eq!(
        read(&moe).experts,
        Known(ExpertGeometry {
            count: 256,
            top_k: 8
        }),
        "stated"
    );
    let moe = edited(&moe, "text_config.num_experts_per_tok", None);
    assert_eq!(read(&moe).experts, Unknown, "no rule, no default");
}

// ---------------------------------------------------------------------------
// Rule F32-1 through the parser.
// ---------------------------------------------------------------------------

#[test]
fn spellings_of_one_number_are_one_record_and_two_numbers_are_two() {
    let base = edited(
        QWEN36,
        "text_config.rms_norm_eps",
        Some(serde_json::json!(1e-6)),
    );
    let want = read(&base);
    assert_eq!(want.numerics.norm_eps, Known(bits(EPS_1E6)));
    // The decimal text is placed into the document verbatim, so each
    // spelling reaches the parser as written.
    let spelled = |text: &str| {
        let marker = "\"__eps__\"";
        let doc = edited(
            QWEN36,
            "text_config.rms_norm_eps",
            Some(serde_json::json!("__eps__")),
        );
        read(&doc.replace(marker, text))
    };
    for text in [
        "1e-6",
        "0.000001",
        "1.0E-06",
        "10e-7",
        "0.0000010",
        "1E-6",
        "1e-06",
        "0.00000100000000000000000001",
        // not one f32 apart from 1e-6
        "1.0000000001e-6",
    ] {
        let d = spelled(text);
        assert_eq!(d.numerics.norm_eps, Known(bits(EPS_1E6)), "{text}");
        assert_eq!(d, want, "{text}: the whole reading");
    }
    // Different numbers: different records.
    for (text, b) in [("1.00001e-6", 0x3586_3815), ("1.1e-6", 0x3593_a3b6)] {
        let d = spelled(text);
        assert_eq!(d.numerics.norm_eps, Known(bits(b)), "{text}");
        assert_ne!(d, want, "{text}");
    }
    // The rule is the f64 nearest the text, then the f32 nearest that: a
    // decimal just above the midpoint of 1.0 and the next f32 is read as the
    // f64 midpoint and then ties to even, which is what Python's float() and
    // numpy float32() give. Reading the text straight to f32 would give
    // 0x3f800001.
    let d = spelled("1.00000005960464478");
    assert_eq!(d.numerics.norm_eps, Known(bits(ONE)));
    // The f64 step needs the correctly rounded text-to-f64 conversion
    // (serde_json's `float_roundtrip`): 53794.919921875 is exactly halfway
    // between two f32s, and a reader that is one f64 ulp off lands on the
    // other side (0x475222eb). The tie goes to the even neighbour,
    // 0x475222ec, as `struct.pack('<f', float(text))` gives.
    for text in [
        "5.3794919921875e4",
        "53794.919921875",
        "5.3794919921875000000000e+04",
    ] {
        let d = spelled(text);
        assert_eq!(d.numerics.norm_eps, Known(bits(0x4752_22ec)), "{text}");
    }
}

// ---------------------------------------------------------------------------
// The three rotary kinds are read from the stated type, one each.
// ---------------------------------------------------------------------------

#[test]
fn each_stated_rotary_type_is_read_as_its_own_kind_and_nothing_else_moves() {
    // QWEN36 states "rope_parameters": {"type": "default", ...}. Setting the
    // same key to "mrope" must change the kind of the full-attention layers
    // (layers 3, 7, ...) and nothing else about the reading: the section
    // list the extract states sums to half the rotated dimensions either way.
    let key = "text_config.rope_parameters.type";
    let default = read(&edited(QWEN36, key, Some(serde_json::json!("default"))));
    let mrope = read(&edited(QWEN36, key, Some(serde_json::json!("mrope"))));
    assert_eq!(default, read(QWEN36), "the extract states \"default\"");
    let kind = |d: &ModelDescription, layer: usize| match d.facts().layers[layer].position {
        Known(PositionFacts::Rope(r)) => r.kind,
        other => panic!("layer {layer}: {other:?}"),
    };
    for layer in [3, 7, 11] {
        assert_eq!(kind(&default, layer), RopeKind::Default, "layer {layer}");
        assert_eq!(kind(&mrope, layer), RopeKind::MRope, "layer {layer}");
    }
    // Only the kind differs: the same pairs, base and fraction.
    let (a, b) = (default.facts(), mrope.facts());
    for layer in [3usize, 7, 11] {
        let (Known(PositionFacts::Rope(x)), Known(PositionFacts::Rope(y))) =
            (a.layers[layer].position, b.layers[layer].position)
        else {
            panic!("rope")
        };
        assert_eq!(
            (x.pairs, x.theta, x.fraction),
            (y.pairs, y.theta, y.fraction)
        );
    }
    // GEMMA4 states "proportional" for its full-attention layers.
    let g = read(GEMMA4);
    assert!(g.facts().layers.iter().any(|l| matches!(
        l.position,
        Known(PositionFacts::Rope(r)) if r.kind == RopeKind::Proportional
    )));
}
