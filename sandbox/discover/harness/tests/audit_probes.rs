//! Intake IR-A-ADAPT-01, stage I2: audit probes (ours, not source files).
//!
//! Each test demonstrates one audit finding on the source exactly as found:
//! it passes when the source shows the behaviour the finding describes. The
//! inputs are edge cases built for the audit, in the manner of the source's
//! own "synthetic edge cases"; none is presented as a real model's config.
//! The same inputs are regression inputs for the refactor, where the wanted
//! behaviour is the opposite one (crates/om-discover/tests).

use sandbox_discover_harness::abi;
use sandbox_discover_harness::discover::{from_config_json, weights_from_config};
use serde_json::{json, Value};
use std::path::PathBuf;

/// The source's own base case (`discover.rs` tests, `base()`), copied.
fn base() -> Value {
    json!({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 4, "hidden_size": 64, "vocab_size": 1000,
        "num_attention_heads": 8, "num_key_value_heads": 2, "rope_theta": 500000.0,
        "torch_dtype": "float16"
    })
}

fn with(edit: impl FnOnce(&mut Value)) -> String {
    let mut v = base();
    edit(&mut v);
    v.to_string()
}

#[test]
fn d1_a_mistyped_expert_count_is_read_as_no_experts() {
    let m = from_config_json(&with(|v| v["num_experts"] = json!("8"))).expect("accepted");
    assert!(m.layers.iter().all(|l| l.mlp_kind == abi::RT_MLP_DENSE));
}

#[test]
fn d2_bad_mlp_only_layers_are_dropped_without_a_word() {
    // Not an array: ignored, every layer MoE.
    let m = from_config_json(&with(|v| {
        v["num_experts"] = json!(8);
        v["mlp_only_layers"] = json!("0");
    }))
    .expect("accepted");
    assert!(m.layers.iter().all(|l| l.mlp_kind == abi::RT_MLP_MOE));
    // An index past the last layer: accepted.
    let m = from_config_json(&with(|v| {
        v["num_experts"] = json!(8);
        v["mlp_only_layers"] = json!([9]);
    }))
    .expect("accepted");
    assert!(m.layers.iter().all(|l| l.mlp_kind == abi::RT_MLP_MOE));
}

#[test]
fn d3_a_mistyped_block_list_falls_back_to_all_full_attention() {
    let m = from_config_json(&with(|v| v["layers_block_type"] = json!("mamba"))).expect("accepted");
    assert!(m.layers.iter().all(|l| l.kind == abi::RT_LAYER_FULL_ATTENTION));
}

#[test]
fn d4_mistyped_flags_are_read_as_absent() {
    // The source refuses `attention_k_eq_v: true`; the string "true" passes.
    from_config_json(&with(|v| v["attention_k_eq_v"] = json!("true"))).expect("accepted");
    // The source refuses `is_encoder_decoder: true`; the number 1 passes.
    from_config_json(&with(|v| v["is_encoder_decoder"] = json!(1))).expect("accepted");
}

#[test]
fn d5_a_missing_or_mistyped_element_type_becomes_float32() {
    let m = from_config_json(&with(|v| {
        v.as_object_mut().unwrap().remove("torch_dtype");
    }))
    .expect("accepted");
    assert_eq!(m.dtype, abi::RT_DTYPE_F32);
    let m = from_config_json(&with(|v| v["torch_dtype"] = json!(5))).expect("accepted");
    assert_eq!(m.dtype, abi::RT_DTYPE_F32);
    // A real config in the source's own test data states none and is read
    // as float32: Muse Glimmer.
    let m = from_config_json(include_str!("../../src/rt/testdata/muse_glimmer.json")).unwrap();
    assert_eq!(m.dtype, abi::RT_DTYPE_F32);
}

#[test]
fn d6_a_mistyped_rope_type_becomes_default_rope() {
    let m = from_config_json(&with(|v| v["rope_scaling"] = json!({"rope_type": 7}))).expect("accepted");
    assert!(m.layers.iter().all(|l| l.position_scheme == abi::RT_POS_ROPE));
}

#[test]
fn d7_position_free_markers_of_another_type_are_read_as_rotate() {
    for zero in [json!(0.0), json!("0"), Value::Null] {
        let m = from_config_json(&with(|v| v["no_rope_layers"] = json!([zero, zero, zero, zero])))
            .expect("accepted");
        assert!(m.layers.iter().all(|l| l.position_scheme == abi::RT_POS_ROPE), "{zero}");
    }
}

#[test]
fn d8_a_zero_head_dim_is_reported_as_a_head_count_problem() {
    let e = from_config_json(&with(|v| v["head_dim"] = json!(0))).expect_err("refused");
    assert!(e.0.contains("num_attention_heads 8 must be a positive multiple of num_key_value_heads 2"), "{e}");
}

#[test]
fn d13_a_decoder_with_no_rotary_field_is_given_rope() {
    // Field names as a learned-position decoder config carries them. No
    // rotary field is present; the source answers RoPE with theta 10000.
    let learned = json!({
        "architectures": ["OPTForCausalLM"], "model_type": "opt",
        "num_hidden_layers": 12, "hidden_size": 768, "vocab_size": 50272,
        "num_attention_heads": 12, "max_position_embeddings": 2048
    });
    let m = from_config_json(&learned.to_string()).expect("accepted");
    assert!(m.layers.iter().all(|l| l.position_scheme == abi::RT_POS_ROPE && l.rope_theta == 10000.0));
    // A partial-rotary config in another family's field names: the source
    // does not read `rotary_pct` and rotates every dimension.
    let m = from_config_json(&with(|v| {
        v.as_object_mut().unwrap().remove("rope_theta");
        v["rotary_pct"] = json!(0.25);
        v["rotary_emb_base"] = json!(10000);
    }))
    .expect("accepted");
    assert!(m.layers.iter().all(|l| l.rope_dims == l.head_dim));
    // An ALiBi marker is not read either.
    let m = from_config_json(&with(|v| v["alibi"] = json!(true))).expect("accepted");
    assert!(m.layers.iter().all(|l| l.position_scheme == abi::RT_POS_ROPE));
}

#[test]
fn d16_missing_weight_geometry_becomes_zero() {
    let mut v: Value =
        serde_json::from_str(include_str!("../../src/rt/testdata/qwen3_6_moe_text_config.json")).unwrap();
    v["quantization"] = json!({"group_size": 64, "bits": 4, "mode": "affine"});
    let tc = v["text_config"].as_object_mut().unwrap();
    tc.remove("num_experts_per_tok");
    tc.remove("linear_conv_kernel_dim");
    let names = vec!["model.layers.0.input_layernorm.weight".to_string()];
    let w = weights_from_config(&v.to_string(), &names, vec![PathBuf::from("/a")]).expect("accepted");
    assert_eq!((w.moe_top_k, w.gd_conv_kernel), (0, 0));
    assert!(w.moe_experts > 0, "a MoE model with top-k 0 was accepted");
}

#[test]
fn d19_a_checkpoint_path_with_a_nul_becomes_no_checkpoint() {
    let mut m = from_config_json(&base().to_string()).unwrap();
    m.weights_manifest = Some(PathBuf::from("/tmp/ck\0pt"));
    assert!(m.to_raw().raw().weights_manifest.is_null());
}
