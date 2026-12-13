//! The inputs both sides are run on.
//!
//! `real/`: the six real checkpoint configurations of the source's test
//! data, unchanged. `st/`: every other input the source's own tests use
//! (`discover.rs`, `mod tests`), restated here; the source labels its base
//! case and the edits of it "synthetic edge cases". `probe/`: the inputs of
//! the audit probes (`harness/tests/audit_probes.rs`) and of the four
//! findings added while rebuilding (D21 to D24). None of the `st/` or
//! `probe/` inputs is presented as a real model's configuration.

use serde_json::{json, Value};

pub const QWEN36: &str = include_str!("../src/rt/testdata/qwen3_6_moe_text_config.json");
pub const NEMOTRON_H: &str = include_str!("../src/rt/testdata/nemotron_h_30b_a3b.json");
pub const GEMMA4: &str = include_str!("../src/rt/testdata/gemma4_e4b.json");
pub const MUSE: &str = include_str!("../src/rt/testdata/muse_glimmer.json");
pub const QWQ: &str = include_str!("../src/rt/testdata/qwq_32b_qwen2.json");
pub const BGE_M3: &str = include_str!("../src/rt/testdata/bge_m3_encoder.json");

pub struct Case {
    pub id: &'static str,
    pub json: String,
}

/// The source tests' base case, copied.
fn base() -> Value {
    json!({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 4, "hidden_size": 64, "vocab_size": 1000,
        "num_attention_heads": 8, "num_key_value_heads": 2, "rope_theta": 500000.0,
        "torch_dtype": "float16"
    })
}

fn edit(json: &str, f: impl FnOnce(&mut Value)) -> String {
    let mut v: Value = serde_json::from_str(json).unwrap();
    f(&mut v);
    v.to_string()
}

fn with(f: impl FnOnce(&mut Value)) -> String {
    let mut v = base();
    f(&mut v);
    v.to_string()
}

/// The source tests' quantized Qwen configuration (`qwen_quantized`), copied.
pub fn qwen_quantized(f: impl FnOnce(&mut Value)) -> String {
    edit(QWEN36, |v| {
        v["quantization"] = json!({
            "group_size": 64, "bits": 4, "mode": "affine",
            "language_model.model.layers.1.mlp.gate": {"group_size": 64, "bits": 8},
            "language_model.model.layers.0.mlp.gate": {"group_size": 64, "bits": 8}
        });
        f(v);
    })
}

pub fn config_cases() -> Vec<Case> {
    let case = |id, json: String| Case { id, json };
    let most = json!(u32::MAX);
    vec![
        case("real/qwen3_6_moe", QWEN36.into()),
        case("real/nemotron_h_30b_a3b", NEMOTRON_H.into()),
        case("real/gemma4_e4b", GEMMA4.into()),
        case("real/muse_glimmer", MUSE.into()),
        case("real/qwq_32b", QWQ.into()),
        case("real/bge_m3_encoder", BGE_M3.into()),
        // The source's own tests.
        case("st/base", with(|_| {})),
        case(
            "st/rope_traditional",
            with(|v| v["rope_traditional"] = json!(true)),
        ),
        case(
            "st/interval_and_mlp_only_layers",
            with(|v| {
                v["full_attention_interval"] = json!(2);
                v["linear_num_key_heads"] = json!(2);
                v["linear_num_value_heads"] = json!(4);
                v["linear_key_head_dim"] = json!(8);
                v["linear_value_head_dim"] = json!(8);
                v["linear_conv_kernel_dim"] = json!(4);
                v["num_experts"] = json!(8);
                v["mlp_only_layers"] = json!([0]);
            }),
        ),
        case(
            "st/layer_types_unknown",
            with(|v| {
                v["layer_types"] = json!([
                    "full_attention",
                    "mamba",
                    "full_attention",
                    "full_attention"
                ])
            }),
        ),
        case(
            "st/rope_scaling_llama3",
            with(|v| v["rope_scaling"] = json!({"rope_type": "llama3", "factor": 8.0})),
        ),
        case(
            "st/sliding_window_without_pattern",
            with(|v| v["sliding_window"] = json!(128)),
        ),
        case(
            "st/attention_k_eq_v",
            with(|v| v["attention_k_eq_v"] = json!(true)),
        ),
        case("st/d_state", with(|v| v["d_state"] = json!(16))),
        case(
            "st/kv_heads_3",
            with(|v| v["num_key_value_heads"] = json!(3)),
        ),
        case(
            "st/no_architectures",
            with(|v| {
                v.as_object_mut().unwrap().remove("architectures");
            }),
        ),
        case(
            "st/hybrid_unknown_block",
            with(|v| v["hybrid_override_pattern"] = json!("M*-Z")),
        ),
        case(
            "st/hybrid_mamba_without_geometry",
            with(|v| v["hybrid_override_pattern"] = json!("M*-E")),
        ),
        case(
            "st/proportional_with_factor",
            with(|v| {
                v["rope_parameters"] = json!({"rope_type": "proportional", "partial_rotary_factor": 0.5, "factor": 2.0})
            }),
        ),
        case(
            "st/mrope_section_11_11_11",
            edit(QWEN36, |v| {
                v["text_config"]["rope_parameters"]["mrope_section"] = json!([11, 11, 11])
            }),
        ),
        case("st/qwen_quantized", qwen_quantized(|_| {})),
        // The audit probes.
        case(
            "probe/d1_expert_count_as_string",
            with(|v| v["num_experts"] = json!("8")),
        ),
        case(
            "probe/d2_mlp_only_layers_as_string",
            with(|v| {
                v["num_experts"] = json!(8);
                v["mlp_only_layers"] = json!("0");
            }),
        ),
        case(
            "probe/d2_mlp_only_layer_past_the_end",
            with(|v| {
                v["num_experts"] = json!(8);
                v["mlp_only_layers"] = json!([9]);
            }),
        ),
        case(
            "probe/d3_block_list_as_string",
            with(|v| v["layers_block_type"] = json!("mamba")),
        ),
        case(
            "probe/d4_k_eq_v_as_string",
            with(|v| v["attention_k_eq_v"] = json!("true")),
        ),
        case(
            "probe/d4_encoder_decoder_as_number",
            with(|v| v["is_encoder_decoder"] = json!(1)),
        ),
        case(
            "probe/d5_no_element_type",
            with(|v| {
                v.as_object_mut().unwrap().remove("torch_dtype");
            }),
        ),
        case(
            "probe/d5_element_type_as_number",
            with(|v| v["torch_dtype"] = json!(5)),
        ),
        case(
            "probe/d6_rope_type_as_number",
            with(|v| v["rope_scaling"] = json!({"rope_type": 7})),
        ),
        case(
            "probe/d7_no_rope_layers_float_zero",
            with(|v| v["no_rope_layers"] = json!([0.0, 0.0, 0.0, 0.0])),
        ),
        case(
            "probe/d7_no_rope_layers_string_zero",
            with(|v| v["no_rope_layers"] = json!(["0", "0", "0", "0"])),
        ),
        case(
            "probe/d7_no_rope_layers_null",
            with(|v| v["no_rope_layers"] = json!([null, null, null, null])),
        ),
        case("probe/d8_head_dim_zero", with(|v| v["head_dim"] = json!(0))),
        case(
            "probe/d9_learned_positions",
            json!({
                "architectures": ["OPTForCausalLM"], "model_type": "opt",
                "num_hidden_layers": 12, "hidden_size": 768, "vocab_size": 50272,
                "num_attention_heads": 12, "max_position_embeddings": 2048
            })
            .to_string(),
        ),
        case(
            "probe/d9_rotary_pct",
            with(|v| {
                v.as_object_mut().unwrap().remove("rope_theta");
                v["rotary_pct"] = json!(0.25);
                v["rotary_emb_base"] = json!(10000);
            }),
        ),
        case("probe/d9_alibi", with(|v| v["alibi"] = json!(true))),
        // Found while rebuilding.
        case(
            "probe/d21_no_model_type",
            edit(QWQ, |v| {
                v.as_object_mut().unwrap().remove("model_type");
            }),
        ),
        case(
            "probe/d22_layer_rope_theta_differs",
            edit(QWQ, |v| {
                let mut theta = vec![json!(1_000_000.0); 64];
                theta[63] = json!(10_000.0);
                v["layer_rope_theta"] = json!(theta);
            }),
        ),
        case(
            "probe/d22_layer_rope_theta_zero",
            edit(QWQ, |v| {
                let mut theta = vec![json!(1_000_000.0); 64];
                theta[0] = json!(0.0);
                v["layer_rope_theta"] = json!(theta);
            }),
        ),
        case(
            "probe/d23_gated_delta_state_overflow",
            edit(QWEN36, |v| {
                let t = &mut v["text_config"];
                t["linear_num_value_heads"] = most.clone();
                t["linear_key_head_dim"] = most.clone();
                t["linear_value_head_dim"] = most.clone();
            }),
        ),
        case(
            "probe/d23_mamba2_state_overflow",
            edit(NEMOTRON_H, |v| {
                v["mamba_num_heads"] = json!(4_294_967_288u32);
                v["mamba_head_dim"] = most.clone();
                v["ssm_state_size"] = most.clone();
            }),
        ),
    ]
}

pub struct WeightsCase {
    pub id: &'static str,
    pub json: String,
    pub names: Vec<String>,
    pub shards: usize,
}

fn names(prefix: &str) -> Vec<String> {
    vec![
        format!("{prefix}model.layers.0.input_layernorm.weight"),
        format!("{prefix}model.embed_tokens.weight"),
    ]
}

pub fn weights_cases() -> Vec<WeightsCase> {
    let case = |id, json: String, names: Vec<String>, shards| WeightsCase {
        id,
        json,
        names,
        shards,
    };
    vec![
        case(
            "st/weights_qwen_language_model_prefix",
            qwen_quantized(|_| {}),
            names("language_model."),
            1,
        ),
        case(
            "st/weights_qwen_no_prefix",
            qwen_quantized(|_| {}),
            names(""),
            1,
        ),
        case(
            "st/weights_mode_nvfp4",
            qwen_quantized(|v| v["quantization"]["mode"] = json!("nvfp4")),
            names(""),
            1,
        ),
        case(
            "st/weights_unquantized",
            qwen_quantized(|v| {
                v.as_object_mut().unwrap().remove("quantization");
            }),
            names(""),
            1,
        ),
        case(
            "st/weights_llama",
            qwen_quantized(|v| {
                v["model_type"] = json!("llama");
                v["text_config"]["model_type"] = json!("llama");
            }),
            names(""),
            1,
        ),
        case(
            "st/weights_vision_names",
            qwen_quantized(|_| {}),
            vec!["vision.x".into()],
            1,
        ),
        case(
            "st/weights_mlp_only_layers",
            qwen_quantized(|v| v["text_config"]["mlp_only_layers"] = json!([3])),
            names(""),
            1,
        ),
        case(
            "st/weights_qwen3_next",
            qwen_quantized(|v| {
                v["model_type"] = json!("qwen3_next");
                v["text_config"]["model_type"] = json!("qwen3_next");
            }),
            names(""),
            1,
        ),
        case("st/weights_no_shards", qwen_quantized(|_| {}), names(""), 0),
        case(
            "probe/d10_weight_geometry_missing",
            edit(QWEN36, |v| {
                v["quantization"] = json!({"group_size": 64, "bits": 4, "mode": "affine"});
                let tc = v["text_config"].as_object_mut().unwrap();
                tc.remove("num_experts_per_tok");
                tc.remove("linear_conv_kernel_dim");
            }),
            vec!["model.layers.0.input_layernorm.weight".into()],
            1,
        ),
    ]
}
