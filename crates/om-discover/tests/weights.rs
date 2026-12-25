//! The weights descriptor from a configuration and tensor names.
//!
//! The configuration is the real Qwen3.6 hybrid mixture-of-experts extract
//! in `testdata/`. That extract holds architecture fields only, so as it
//! stands it is refused as unquantized, which is the first test. Every other
//! test adds the quantization block of the source's own test
//! (`src/rt/discover.rs`, `qwen_quantized`) and says so: it is not presented
//! as the block of a real checkpoint, and no real one is in the repository.
//! The tensor names are the two the source's test passes, plus (packet MC-1)
//! one gated-delta conv1d tensor in the layout `mlx_lm` writes, because the
//! weight conventions are read from the stored shapes.
//!
//! Provenance: written in this repository (first added in commit 8208df2,
//! 2026-12-13, "Rebuild model discovery in the workspace (intake
//! IR-A-ADAPT-01, stage I7)").

use om_discover::{from_config_json, weights_from_config, TensorShape};
use om_engine_ir::model::{Mixer, Supplied};
use om_engine_sys::weights::{
    Activation, ConvLayout, GatedDeltaConventions, GatedDeltaGeometry, MoeGeometry, NormOffsets,
    QuantRule, TensorNaming, WeightConventions, WeightsDesc,
};
use serde_json::{json, Value};
use std::path::PathBuf;

const QWEN36: &str = include_str!("../testdata/qwen3_6_moe_text_config.json");

/// The extract's conv1d channels: 2 * key_heads * key_dim + value_heads *
/// value_dim = 2 * 16 * 128 + 32 * 128.
const CONV_CHANNELS: u64 = 8192;

fn tensor(name: String, shape: &[u64]) -> TensorShape {
    (name, shape.to_vec())
}

/// The source test's two names, without a conv1d tensor.
fn plain(prefix: &str) -> Vec<TensorShape> {
    vec![
        tensor(
            format!("{prefix}model.layers.0.input_layernorm.weight"),
            &[2048],
        ),
        tensor(format!("{prefix}model.embed_tokens.weight"), &[248320, 256]),
    ]
}

/// `plain` and one conv1d tensor of the given shape.
fn with_conv(prefix: &str, shape: &[u64]) -> Vec<TensorShape> {
    let mut t = plain(prefix);
    t.push(tensor(
        format!("{prefix}model.layers.0.linear_attn.conv1d.weight"),
        shape,
    ));
    t
}

/// The layout `mlx_lm` writes (`[channels, kernel, 1]`).
fn names(prefix: &str) -> Vec<TensorShape> {
    with_conv(prefix, &[CONV_CHANNELS, 4, 1])
}

/// The real configuration with the source test's quantization block, then `edit`.
fn quantized(edit: impl FnOnce(&mut Value)) -> String {
    let mut v: Value = serde_json::from_str(QWEN36).unwrap();
    v["quantization"] = json!({
        "group_size": 64, "bits": 4, "mode": "affine",
        "language_model.model.layers.1.mlp.gate": {"group_size": 64, "bits": 8},
        "language_model.model.layers.0.mlp.gate": {"group_size": 64, "bits": 8}
    });
    edit(&mut v);
    v.to_string()
}

fn shard() -> Vec<PathBuf> {
    vec![PathBuf::from("/x/a.safetensors")]
}

fn read(json: &str, prefix: &str) -> WeightsDesc {
    read_with(json, &names(prefix))
}

fn read_with(json: &str, tensors: &[TensorShape]) -> WeightsDesc {
    weights_from_config(json, tensors, shard()).unwrap_or_else(|e| panic!("{e}"))
}

fn refusal(json: &str, tensors: &[TensorShape], shards: Vec<PathBuf>) -> String {
    match weights_from_config(json, tensors, shards) {
        Ok(w) => panic!("accepted, with prefix {:?}", w.prefix),
        Err(e) => e.to_string(),
    }
}

fn remove(v: &mut Value, section: &str, key: &str) {
    v[section].as_object_mut().unwrap().remove(key);
}

#[test]
fn the_real_extract_states_no_quantization_and_is_refused() {
    assert_eq!(
        refusal(QWEN36, &names("language_model."), shard()),
        "discover.quantization: unquantized checkpoints are not readable: this slice needs \
         affine-quantized linears (looked_for=quantization|quantization_config, looked_in=root)"
    );
}

#[test]
fn the_descriptor_carries_every_value_and_where_it_came_from() {
    let w = read(&quantized(|_| {}), "language_model.");
    let rule = |layer: u32| QuantRule {
        module: format!("language_model.model.layers.{layer}.mlp.gate"),
        group_size: 64,
        bits: 8,
    };
    assert_eq!(
        w,
        WeightsDesc {
            naming: TensorNaming::SafetensorsV1,
            shards: shard(),
            prefix: "language_model.".into(),
            quant_group_size: 64,
            quant_bits: 4,
            // Sorted by module path, whatever the order in the file.
            quant_rules: vec![rule(0), rule(1)],
            // The extract states none of these four: each is the reference's.
            norm_eps: Supplied::reference_default(1e-6),
            attn_output_gate: Supplied::reference_default(true),
            attn_qk_norm: Supplied::reference_default(true),
            tie_embeddings: Supplied::reference_default(false),
            moe: Some(MoeGeometry {
                experts: 256,
                top_k: 8,
                // Not in the extract, so not filled in.
                intermediate: None,
                shared_intermediate: None,
                norm_topk_prob: Supplied::reference_default(true),
            }),
            gated_delta: Some(GatedDeltaGeometry {
                key_heads: 16,
                value_heads: 32,
                key_dim: 128,
                value_dim: 128,
                conv_kernel: 4,
            }),
            conventions: WeightConventions {
                ffn_activation: Activation::Silu,
                // Stored as `mlx_lm` writes them: nothing is added at load.
                norm_offsets: NormOffsets::default(),
                gated_delta: Some(GatedDeltaConventions {
                    l2_eps: 1e-6,
                    conv_activation: Activation::Silu,
                    gate_activation: Activation::Silu,
                    conv_layout: ConvLayout::ChannelKernel,
                }),
                source: w.conventions.source.clone(),
            },
        }
    );
    assert!(
        w.conventions.source.starts_with("mlx-lm 0.32.2")
            && w.conventions
                .source
                .contains("models/qwen3_5.py (sha256 851449fd")
            && w.conventions
                .source
                .ends_with("reference sanitize applies: false"),
        "{}",
        w.conventions.source
    );
}

#[test]
fn the_gated_delta_geometry_gives_the_state_size_discovery_computed() {
    let json = quantized(|_| {});
    let g = read(&json, "language_model.").gated_delta.unwrap();
    let elems = u64::from(g.value_heads * g.value_dim * g.key_dim)
        + (u64::from(g.conv_kernel) - 1)
            * u64::from(2 * g.key_heads * g.key_dim + g.value_heads * g.value_dim);
    let model = from_config_json(&json).unwrap();
    let recurrent: Vec<u64> = model
        .layers
        .iter()
        .filter_map(|l| match l.mixer {
            Mixer::GatedDelta { state_elems } => Some(state_elems),
            _ => None,
        })
        .collect();
    assert_eq!(recurrent.len(), 30);
    assert!(
        recurrent.iter().all(|&e| e == elems),
        "{elems} {recurrent:?}"
    );
}

#[test]
fn the_header_s_rules_stop_a_descriptor_the_engine_could_not_load() {
    let json = quantized(|_| {});
    let model = from_config_json(&json).unwrap();
    // The extract does not state the width of an expert. Discovery does not
    // invent it, and the check for the attach path says what is missing.
    assert_eq!(
        read(&json, "language_model.")
            .check_against(&model)
            .unwrap_err()
            .to_string(),
        "weights.moe.intermediate: the model has mixture-of-experts layers and the checkpoint \
         does not state the width of an expert (moe_intermediate_size=not stated, moe_layers=40)"
    );
    // With a width stated (an edit, not this checkpoint's value) it passes
    // and the C form holds the counts and owns its text.
    let stated = quantized(|v| v["text_config"]["moe_intermediate_size"] = json!(512));
    let w = read(&stated, "language_model.");
    assert_eq!(w.moe.unwrap().intermediate, Some(512));
    w.check_against(&model).unwrap();
    let raw = w.to_raw().unwrap();
    let moved = raw;
    assert_eq!(moved.raw().shard_count, 1);
    assert_eq!(moved.raw().quant_rule_count, 2);
    assert_eq!(moved.raw().moe_experts, 256);
    assert_eq!(moved.raw().moe_intermediate, 512);
    assert!(moved.texts().any(|t| t == b"language_model."));
}

#[test]
fn the_original_hugging_face_naming_is_refused_by_its_name() {
    let names = [
        "lm_head.weight",
        "model.language_model.layers.0.input_layernorm.weight",
    ];
    assert_eq!(
        refusal(
            &quantized(|_| {}),
            &names.map(|n| tensor(n.into(), &[1])),
            shard()
        ),
        "discover.tensor_names: the names follow the original Hugging Face naming \
         \"model.language_model.\", which the engine cannot form; a conversion by mlx_lm renames \
         them (tensor=\"model.language_model.layers.0.input_layernorm.weight\", \
         readable=language_model.model.|model.layers.)"
    );
}

#[test]
fn the_prefix_comes_from_the_tensor_names() {
    assert_eq!(read(&quantized(|_| {}), "").prefix, "");
    assert_eq!(
        refusal(
            &quantized(|_| {}),
            &[tensor("vision.x".into(), &[1])],
            shard()
        ),
        "discover.tensor_names: the names follow neither \"language_model.model.\" nor \
         \"model.layers.\" (names=1, first=\"vision.x\")"
    );
    assert_eq!(
        refusal(
            &quantized(|_| {}),
            &[tensor("model.layers.1.input_layernorm.weight".into(), &[1])],
            shard()
        ),
        "discover.tensor_names: the tensor every checkpoint of this naming has is missing \
         (looked_for=model.layers.0.input_layernorm.weight, names=1)"
    );
    assert_eq!(
        refusal(&quantized(|_| {}), &names(""), vec![]),
        "discover.shards: no .safetensors shards (shards=0)"
    );
}

#[test]
fn a_family_or_layout_this_build_cannot_read_is_refused() {
    assert_eq!(
        refusal(
            &quantized(|v| {
                v["model_type"] = json!("llama");
                v["text_config"]["model_type"] = json!("llama");
            }),
            &names(""),
            shard()
        ),
        "discover.model_type: no real-weight tensor naming is known for this family \
         (text_config.model_type=\"llama\", model_type=\"llama\", \
         known=qwen3_next|qwen3_5|qwen3_5_text|qwen3_5_moe|qwen3_5_moe_text)"
    );
    assert_eq!(
        refusal(
            &quantized(|v| v["text_config"]["mlp_only_layers"] = json!([3])),
            &names(""),
            shard()
        ),
        "discover.mlp_only_layers: dense layers between mixture-of-experts layers are not \
         readable (mlp_only_layers=[3])"
    );
    assert_eq!(
        refusal(
            &quantized(|v| v["text_config"]["decoder_sparse_step"] = json!(2)),
            &names(""),
            shard()
        ),
        "discover.decoder_sparse_step: dense layers between mixture-of-experts layers are not \
         readable (decoder_sparse_step=2)"
    );
}

#[test]
fn quantization_is_read_strictly() {
    assert_eq!(
        refusal(
            &quantized(|v| v["quantization"]["mode"] = json!("nvfp4")),
            &names(""),
            shard()
        ),
        "discover.quantization.mode: a quantization mode this build cannot read (mode=\"nvfp4\", \
         known=affine)"
    );
    assert_eq!(
        refusal(
            &quantized(|v| v["quantization"]["bits"] = json!("4")),
            &names(""),
            shard()
        ),
        "discover.quantization.bits: must be a non-negative integer that fits 32 bits (got=\"4\")"
    );
    assert_eq!(
        refusal(
            &quantized(|v| remove(v, "quantization", "group_size")),
            &names(""),
            shard()
        ),
        "discover.quantization.group_size: required, and the configuration does not state it \
         (looked_in=quantization)"
    );
    assert_eq!(
        refusal(
            &quantized(|v| {
                v["quantization"]["language_model.model.layers.0.mlp.gate"]["mode"] = json!("mxfp4")
            }),
            &names(""),
            shard()
        ),
        "discover.quantization[\"language_model.model.layers.0.mlp.gate\"].mode: a quantization \
         mode this build cannot read (mode=\"mxfp4\", known=affine)"
    );
    assert_eq!(
        refusal(
            &quantized(|v| v["quantization"] = json!(4)),
            &names(""),
            shard()
        ),
        "discover.quantization: must be an object (got=4)"
    );
    // `quantization_config` is read when `quantization` is absent, and a rule
    // takes the checkpoint-wide value for what it does not state.
    let w = read(
        &quantized(|v| {
            let block = v.as_object_mut().unwrap().remove("quantization").unwrap();
            v["quantization_config"] = block;
            remove(
                &mut v["quantization_config"],
                "language_model.model.layers.0.mlp.gate",
                "group_size",
            );
        }),
        "",
    );
    assert_eq!((w.quant_group_size, w.quant_bits), (64, 4));
    assert_eq!(
        (w.quant_rules[0].group_size, w.quant_rules[0].bits),
        (64, 8)
    );
}

#[test]
fn d10_geometry_stated_in_part_is_refused_and_never_written_as_zero() {
    assert_eq!(
        refusal(
            &quantized(|v| remove(v, "text_config", "num_experts_per_tok")),
            &names(""),
            shard()
        ),
        "discover.num_experts_per_tok: the checkpoint states experts and not how many are chosen \
         per token (num_experts=256)"
    );
    assert_eq!(
        refusal(
            &quantized(|v| remove(v, "text_config", "linear_conv_kernel_dim")),
            &names(""),
            shard()
        ),
        "discover.linear_conv_kernel_dim: the checkpoint states part of the gated-delta geometry \
         and not this value \
         (stated=linear_num_key_heads|linear_num_value_heads|linear_key_head_dim|linear_value_head_dim)"
    );
    assert_eq!(
        refusal(
            &quantized(|v| v["text_config"]["num_experts"] = json!("256")),
            &names(""),
            shard()
        ),
        "discover.num_experts: must be a non-negative integer that fits 32 bits (got=\"256\")"
    );
    // A checkpoint that states no experts and no gated-delta value has
    // neither geometry (and so holds no conv1d tensor).
    let w = read_with(
        &quantized(|v| {
            for key in [
                "num_experts",
                "num_experts_per_tok",
                "linear_num_key_heads",
                "linear_num_value_heads",
                "linear_key_head_dim",
                "linear_value_head_dim",
                "linear_conv_kernel_dim",
            ] {
                remove(v, "text_config", key);
            }
        }),
        &plain(""),
    );
    assert_eq!((w.moe, w.gated_delta), (None, None));
    assert_eq!(w.conventions.gated_delta, None);
}

#[test]
fn a_stated_value_is_marked_stated_and_the_reference_default_follows_the_family() {
    let w = read(
        &quantized(|v| {
            v["text_config"]["norm_topk_prob"] = json!(false);
            v["text_config"]["rms_norm_eps"] = json!(1e-5);
            v["text_config"]["attn_output_gate"] = json!(false);
            v["tie_word_embeddings"] = json!(true);
        }),
        "",
    );
    assert_eq!(w.moe.unwrap().norm_topk_prob, Supplied::stated(false));
    assert_eq!(w.norm_eps, Supplied::stated(1e-5));
    assert_eq!(w.attn_output_gate, Supplied::stated(false));
    assert_eq!(w.tie_embeddings, Supplied::stated(true));
    // Never a configuration field, so never stated.
    assert_eq!(w.attn_qk_norm, Supplied::reference_default(true));
    // The source: "mlx-lm defaults differ by family: qwen3_5* True, qwen3_next False".
    let next = read(
        &quantized(|v| {
            v["model_type"] = json!("qwen3_next");
            v["text_config"]["model_type"] = json!("qwen3_next");
        }),
        "",
    );
    assert_eq!(
        next.moe.unwrap().norm_topk_prob,
        Supplied::reference_default(false)
    );
}

// ---------------------------------------------------------------------------
// Packet MC-1: the weight conventions come from the family's cited reference
// code and the stored shapes, never from a literal in the executor.

fn next(v: &mut Value) {
    v["model_type"] = json!("qwen3_next");
    v["text_config"]["model_type"] = json!("qwen3_next");
}

const ALL_ONE: NormOffsets = NormOffsets {
    input: 1.0,
    post_attention: 1.0,
    final_norm: 1.0,
    q: 1.0,
    k: 1.0,
    gated: 0.0,
};

#[test]
fn an_unsanitized_qwen3_5_checkpoint_states_the_moved_axes_and_the_zero_centred_norms() {
    let w = read_with(&quantized(|_| {}), &with_conv("", &[CONV_CHANNELS, 1, 4]));
    let c = &w.conventions;
    assert_eq!(
        c.gated_delta.unwrap().conv_layout,
        ConvLayout::ChannelOneKernel
    );
    // qwen3_5.py sanitize lines 350-372: input, post-attention, final, q and
    // k take +1; the gated-delta output norm is not among its norm_keys.
    assert_eq!(c.norm_offsets, ALL_ONE);
    assert!(
        c.source.ends_with("reference sanitize applies: true"),
        "{}",
        c.source
    );
    // The engine's own check passes it.
    let model = from_config_json(&quantized(|v| {
        v["text_config"]["moe_intermediate_size"] = json!(512)
    }))
    .unwrap();
    let mut stated = w.clone();
    stated.moe.as_mut().unwrap().intermediate = Some(512);
    stated.check_against(&model).unwrap();
    let raw = stated.to_raw().unwrap();
    assert_eq!(raw.conventions().gd_conv_layout, 2);
    assert_eq!(
        raw.conventions().norm_offset,
        [1.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    );
    assert_eq!(raw.conventions().gd_l2_eps, 1e-6);
}

#[test]
fn conv_shapes_the_reference_would_not_read_are_refused() {
    let json = quantized(|_| {});
    assert_eq!(
        refusal(&json, &plain(""), shard()),
        "discover.tensor_names: the configuration states gated-delta layers and no conv1d tensor \
         is present, so the stored conv layout cannot be read (looked_for=*conv1d.weight, \
         tensors=2)"
    );
    assert_eq!(
        refusal(&json, &with_conv("", &[CONV_CHANNELS, 3, 1]), shard()),
        "discover.tensor_shapes: a conv1d tensor is neither [channels, kernel, 1] nor [channels, \
         1, kernel] for the stated kernel (tensor=model.layers.0.linear_attn.conv1d.weight, \
         shape=[8192, 3, 1], linear_conv_kernel_dim=4)"
    );
    assert_eq!(
        refusal(&json, &with_conv("", &[CONV_CHANNELS, 4]), shard()),
        "discover.tensor_shapes: a conv1d tensor is neither [channels, kernel, 1] nor [channels, \
         1, kernel] for the stated kernel (tensor=model.layers.0.linear_attn.conv1d.weight, \
         shape=[8192, 4], linear_conv_kernel_dim=4)"
    );
    let mut mixed = names("");
    mixed.push(tensor(
        "model.layers.1.linear_attn.conv1d.weight".into(),
        &[CONV_CHANNELS, 1, 4],
    ));
    assert_eq!(
        refusal(&json, &mixed, shard()),
        "discover.tensor_shapes: the conv1d tensors are stored in two layouts \
         (model.layers.0.linear_attn.conv1d.weight=channel_kernel, \
         model.layers.1.linear_attn.conv1d.weight=channel_one_kernel)"
    );
    let no_gd = quantized(|v| {
        for key in [
            "linear_num_key_heads",
            "linear_num_value_heads",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_conv_kernel_dim",
        ] {
            remove(v, "text_config", key);
        }
    });
    assert_eq!(
        refusal(&no_gd, &names(""), shard()),
        "discover.tensor_names: a conv1d tensor in a checkpoint whose configuration states no \
         gated-delta geometry (tensor=model.layers.0.linear_attn.conv1d.weight)"
    );
}

#[test]
fn a_stated_activation_must_be_the_one_the_reference_runs() {
    let silu = read(
        &quantized(|v| v["text_config"]["hidden_act"] = json!("silu")),
        "",
    );
    assert_eq!(silu.conventions.ffn_activation, Activation::Silu);
    let e = refusal(
        &quantized(|v| v["text_config"]["hidden_act"] = json!("gelu")),
        &names(""),
        shard(),
    );
    assert!(
        e.starts_with(
            "discover.hidden_act: the configuration names an activation its family's reference \
             does not use (the reference fixes it in code) (hidden_act=\"gelu\", \
             reference=\"silu\", read_from=models/qwen3_5.py"
        ),
        "{e}"
    );
}

#[test]
fn qwen3_next_sanitizes_only_a_checkpoint_with_unstacked_experts() {
    let json = quantized(next);
    // Stored as mlx_lm writes it: read as stored.
    let stored = read(&json, "");
    assert_eq!(stored.conventions.norm_offsets, NormOffsets::default());
    // The reference returns the weights unchanged without
    // mlp.experts.0.up_proj, so a [C, 1, K] conv1d would reach it unmoved.
    let e = refusal(&json, &with_conv("", &[CONV_CHANNELS, 1, 4]), shard());
    assert!(
        e.starts_with(
            "discover.tensor_shapes: the conv1d tensors are in the unsanitized layout, and the \
             family's reference would not rewrite them for this checkpoint \
             (tensor=model.layers.0.linear_attn.conv1d.weight, read_from=models/qwen3_next.py"
        ),
        "{e}"
    );
    // With unstacked experts it sanitizes: axes moved, norms +1.
    let mut unstacked = with_conv("", &[CONV_CHANNELS, 1, 4]);
    unstacked.push(tensor(
        "model.layers.0.mlp.experts.0.up_proj.weight".into(),
        &[512, 2048],
    ));
    let w = read_with(&json, &unstacked);
    assert_eq!(w.conventions.norm_offsets, ALL_ONE);
    assert_eq!(
        w.conventions.gated_delta.unwrap().conv_layout,
        ConvLayout::ChannelOneKernel
    );
    // Unstacked experts with sanitized conv1d: the norms still take +1.
    let mut sanitized = names("");
    sanitized.push(tensor(
        "model.layers.0.mlp.experts.0.up_proj.weight".into(),
        &[512, 2048],
    ));
    assert_eq!(
        read_with(&json, &sanitized).conventions.norm_offsets,
        ALL_ONE
    );
}

#[test]
fn qwen3_next_tests_the_raw_key_for_unstacked_experts_as_its_reference_does() {
    // R15 (mc1-R15.txt finding 1, planted fault F1): `Model.sanitize` tests
    // the raw checkpoint key. Under a `language_model.` prefix the key does
    // not start with `model.layers.`, so the reference returns the weights
    // unchanged and a [C, 1, K] conv1d reaches it unmoved: refused here too.
    let json = quantized(next);
    let mut prefixed = with_conv("language_model.", &[CONV_CHANNELS, 1, 4]);
    prefixed.push(tensor(
        "language_model.model.layers.0.mlp.experts.0.up_proj.weight".into(),
        &[512, 2048],
    ));
    let e = refusal(&json, &prefixed, shard());
    assert!(
        e.contains("the conv1d tensors are in the unsanitized layout"),
        "{e}"
    );
    // Stored sanitized under the same prefix: read as stored, no +1.
    let mut stored = names("language_model.");
    stored.push(tensor(
        "language_model.model.layers.0.mlp.experts.0.up_proj.weight".into(),
        &[512, 2048],
    ));
    assert_eq!(
        read_with(&json, &stored).conventions.norm_offsets,
        NormOffsets::default()
    );
}

#[test]
fn the_conventions_family_follows_the_root_model_type() {
    // R15 (mc1-R15.txt findings 2 and 3): mlx-lm picks its module by the
    // root model_type and has none for a bare `*_text` type.
    let e = refusal(
        &quantized(|v| v["model_type"] = json!("qwen3_5_text")),
        &names("language_model."),
        shard(),
    );
    assert!(
        e.starts_with("discover.model_type: mlx-lm has no module for this root model_type"),
        "{e}"
    );
    let e = refusal(
        &quantized(|v| v["text_config"]["model_type"] = json!("qwen3_next")),
        &names("language_model."),
        shard(),
    );
    assert!(
        e.starts_with(
            "discover.model_type: text_config.model_type is not the one paired with the root \
             model_type"
        ),
        "{e}"
    );
}
