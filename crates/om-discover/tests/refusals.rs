//! What model discovery refuses, with the whole message.
//!
//! Every input is one of the real configurations in `testdata/` with one
//! field edited, removed or added, so each test shows one rule. None of the
//! edited inputs is presented as a real model's configuration. The findings
//! named (D1 to D24) are those of `evidence/intake/discover/AUDIT.txt`: on
//! the same kind of input the source answered with a description and no
//! error.
//!
//! Provenance: written in this repository (first added in commit 8208df2,
//! 2026-12-13, "Rebuild model discovery in the workspace (intake
//! IR-A-ADAPT-01, stage I7)").

use om_discover::from_config_json;
use om_engine_ir::model::{Convention, FfnKind, Mixer, Position};
use serde_json::{json, Value};

const QWEN36: &str = include_str!("../testdata/qwen3_6_moe_text_config.json");
const NEMOTRON_H: &str = include_str!("../testdata/nemotron_h_30b_a3b.json");
const GEMMA4: &str = include_str!("../testdata/gemma4_e4b.json");
const QWQ: &str = include_str!("../testdata/qwq_32b_qwen2.json");
const MUSE: &str = include_str!("../testdata/muse_glimmer.json");

/// The real configuration `json` after `edit`.
fn edited(json: &str, edit: impl FnOnce(&mut Value)) -> String {
    let mut v: Value = serde_json::from_str(json).unwrap();
    edit(&mut v);
    v.to_string()
}

fn refusal(json: &str, edit: impl FnOnce(&mut Value)) -> String {
    match from_config_json(&edited(json, edit)) {
        Ok(m) => panic!("accepted, with {} layers", m.layers.len()),
        Err(e) => e.to_string(),
    }
}

/// The refusal of the same model under a type whose reference nobody has read,
/// so that no key is another family's.
fn unlisted_refusal(edit: impl FnOnce(&mut Value)) -> String {
    refusal(QWQ, |v| {
        v["model_type"] = json!("unlisted");
        edit(v);
    })
}

fn remove(v: &mut Value, key: &str) {
    v.as_object_mut().unwrap().remove(key);
}

#[test]
fn d1_a_mistyped_expert_count_is_refused() {
    assert_eq!(
        unlisted_refusal(|v| v["num_experts"] = json!("8")),
        "discover.num_experts: must be a non-negative integer that fits 32 bits (got=\"8\")"
    );
}

#[test]
fn d2_a_bad_dense_layer_list_is_refused() {
    assert_eq!(
        unlisted_refusal(|v| {
            v["num_experts"] = json!(8);
            v["mlp_only_layers"] = json!("0");
        }),
        "discover.mlp_only_layers: must be an array (got=\"0\")"
    );
    assert_eq!(
        unlisted_refusal(|v| {
            v["num_experts"] = json!(8);
            v["mlp_only_layers"] = json!([64]);
        }),
        "discover.mlp_only_layers[0]: names a layer the model does not have (layer=64, \
         num_hidden_layers=64)"
    );
}

#[test]
fn d3_a_mistyped_block_list_is_refused_and_never_becomes_full_attention() {
    assert_eq!(
        unlisted_refusal(|v| v["layers_block_type"] = json!("mamba")),
        "discover.layers_block_type: must be an array (got=\"mamba\")"
    );
    assert_eq!(
        refusal(NEMOTRON_H, |v| v["hybrid_override_pattern"] =
            json!(["M", 3])),
        "discover.hybrid_override_pattern[1]: must be a string (got=3)"
    );
    assert_eq!(
        refusal(NEMOTRON_H, |v| v["hybrid_override_pattern"] = json!(7)),
        "discover.hybrid_override_pattern: must be a string or an array (got=7)"
    );
}

#[test]
fn d4_a_mistyped_flag_is_refused() {
    assert_eq!(
        refusal(QWQ, |v| v["attention_k_eq_v"] = json!("true")),
        "discover.attention_k_eq_v: must be true or false (got=\"true\")"
    );
    assert_eq!(
        refusal(QWQ, |v| v["is_encoder_decoder"] = json!(1)),
        "discover.is_encoder_decoder: must be true or false (got=1)"
    );
    assert_eq!(
        refusal(QWQ, |v| v["use_sliding_window"] = json!("false")),
        "discover.use_sliding_window: must be true or false (got=\"false\")"
    );
    assert_eq!(
        unlisted_refusal(|v| v["rope_traditional"] = json!(0)),
        "discover.rope_traditional: must be true or false (got=0)"
    );
}

#[test]
fn d5_an_element_type_is_stated_known_or_absent_and_never_assumed() {
    assert_eq!(
        refusal(QWQ, |v| v["torch_dtype"] = json!(5)),
        "discover.torch_dtype: must be a string (got=5)"
    );
    assert_eq!(
        refusal(QWQ, |v| v["torch_dtype"] = json!("float64")),
        "discover.torch_dtype: an element type this build does not know \
         (torch_dtype=\"float64\", known=bfloat16|float16|float32)"
    );
    let unstated = from_config_json(&edited(QWQ, |v| remove(v, "torch_dtype"))).unwrap();
    assert_eq!(unstated.dtype, None, "the source answered float32");
}

#[test]
fn d6_a_mistyped_rotary_variant_is_refused() {
    assert_eq!(
        refusal(QWQ, |v| v["rope_scaling"] = json!({"rope_type": 7})),
        "discover.rope_scaling.rope_type: must be a string (got=7)"
    );
    assert_eq!(
        refusal(QWQ, |v| v["rope_scaling"] = json!("linear")),
        "discover.rope_scaling: must be an object (got=\"linear\")"
    );
}

#[test]
fn d7_a_position_free_marker_is_0_1_true_or_false() {
    for (marker, shown) in [(json!(0.0), "0.0"), (json!("0"), "\"0\""), (json!(2), "2")] {
        assert_eq!(
            unlisted_refusal(|v| v["no_rope_layers"] = json!(vec![marker; 64])),
            format!("discover.no_rope_layers[0]: must be 0, 1, true or false (got={shown})")
        );
    }
    assert_eq!(
        unlisted_refusal(|v| v["no_rope_layers"] = json!([1, 1, 1])),
        "discover.no_rope_layers: has a different number of entries than num_hidden_layers \
         (entries=3, num_hidden_layers=64)"
    );
    // The two spellings the convention has are both read.
    let mut marks = vec![json!(1); 64];
    marks[0] = json!(0);
    marks[1] = json!(false);
    marks[2] = json!(true);
    // No family whose reference was read has the marker and this pattern.
    let m = from_config_json(&edited(QWQ, |v| {
        v["model_type"] = json!("unlisted");
        v["no_rope_layers"] = json!(marks);
    }))
    .unwrap();
    let free: Vec<bool> = m
        .layers
        .iter()
        .map(|l| matches!(l.mixer, Mixer::Attention(a) if a.position == Position::None))
        .collect();
    assert_eq!(&free[..4], [true, true, false, false]);
    assert!(free[4..].iter().all(|f| !f));
}

#[test]
fn d8_each_geometry_fault_names_its_own_field() {
    assert_eq!(
        refusal(QWQ, |v| v["head_dim"] = json!(0)),
        "discover.head_dim: must be above zero for an attention layer (head_dim=0, layer=0)"
    );
    assert_eq!(
        refusal(QWQ, |v| v["num_key_value_heads"] = json!(0)),
        "discover.num_key_value_heads: must be above zero for an attention layer \
         (num_key_value_heads=0, layer=0)"
    );
    assert_eq!(
        refusal(QWQ, |v| v["num_key_value_heads"] = json!(3)),
        "discover.num_attention_heads: must be a positive multiple of num_key_value_heads \
         (num_attention_heads=40, num_key_value_heads=3, layer=0)"
    );
    assert_eq!(
        refusal(GEMMA4, |v| v["text_config"]["global_head_dim"] = json!(0)),
        "discover.global_head_dim: must be above zero for an attention layer \
         (global_head_dim=0, layer=5)"
    );
    assert_eq!(
        refusal(QWQ, |v| v["num_attention_heads"] = json!(48)),
        "discover.head_dim: not stated, and hidden_size is not divisible by \
         num_attention_heads (hidden_size=5120, num_attention_heads=48)"
    );
}

#[test]
fn d9_a_position_scheme_is_never_invented() {
    // No rotary field at all: the source answered rotation with base 10000.
    assert_eq!(
        refusal(QWQ, |v| remove(v, "rope_theta")),
        "discover.position: an attention layer has no stated rotary field, so its position \
         scheme is not known (layer=0, layer_type=full_attention, \
         looked_for=rope_parameters|rope_scaling|rope_theta|partial_rotary_factor)"
    );
    // Fields of other position schemes are refused by name.
    assert_eq!(
        refusal(QWQ, |v| v["rotary_pct"] = json!(0.25)),
        "discover.rotary_pct: partial rotation under another family's field name is not read; \
         the names read are partial_rotary_factor and rope_theta (rotary_pct=0.25)"
    );
    assert_eq!(
        refusal(QWQ, |v| v["rotary_emb_base"] = json!(10000)),
        "discover.rotary_emb_base: a rotary base under another family's field name is not \
         read; the names read are rope_theta and partial_rotary_factor (rotary_emb_base=10000)"
    );
    assert_eq!(
        refusal(QWQ, |v| v["alibi"] = json!(true)),
        "discover.alibi: attention-bias positions are not representable (alibi=true)"
    );
    // A keyed table with no entry for a layer type the model has.
    assert_eq!(
        refusal(GEMMA4, |v| remove(
            &mut v["text_config"]["rope_parameters"],
            "sliding_attention"
        )),
        "discover.position: an attention layer has no stated rotary field, so its position \
         scheme is not known (layer=0, layer_type=sliding_attention, \
         looked_for=rope_parameters|rope_scaling|rope_theta|partial_rotary_factor)"
    );
}

#[test]
fn d21_a_configuration_that_names_no_family_is_refused() {
    assert_eq!(
        refusal(QWQ, |v| remove(v, "model_type")),
        "discover.model_type: required to look up what the family's reference code adds, and \
         the configuration does not state it (looked_in=text_config,root)"
    );
}

#[test]
fn d22_a_per_layer_rotary_base_is_position_free_at_zero_and_otherwise_must_agree() {
    let mut theta = vec![json!(1_000_000.0); 64];
    theta[63] = json!(10_000.0);
    assert_eq!(
        unlisted_refusal(|v| v["layer_rope_theta"] = json!(theta)),
        "discover.layer_rope_theta[63]: a per-layer rotary base that differs from the base the \
         other fields give is not read (layer_rope_theta=10000, rope_theta=1000000)"
    );
    let mut theta = vec![json!(1_000_000.0); 64];
    theta[0] = json!(0.0);
    let unlisted = |v: &mut Value| v["model_type"] = json!("unlisted");
    let m = from_config_json(&edited(QWQ, |v| {
        unlisted(v);
        v["layer_rope_theta"] = json!(theta);
    }))
    .unwrap();
    let plain = from_config_json(&edited(QWQ, unlisted)).unwrap();
    assert!(matches!(m.layers[0].mixer, Mixer::Attention(a) if a.position == Position::None));
    assert_eq!(m.layers[1..], plain.layers[1..]);
}

#[test]
fn d23_a_state_size_that_does_not_fit_is_refused() {
    let most = json!(u32::MAX);
    assert_eq!(
        refusal(QWEN36, |v| {
            let t = &mut v["text_config"];
            t["linear_num_value_heads"] = most.clone();
            t["linear_key_head_dim"] = most.clone();
            t["linear_value_head_dim"] = most.clone();
        }),
        "discover.linear_num_value_heads: the gated-delta state size does not fit 64 bits \
         (linear_num_key_heads=16, linear_num_value_heads=4294967295, \
         linear_key_head_dim=4294967295, linear_value_head_dim=4294967295, \
         linear_conv_kernel_dim=4)"
    );
    assert_eq!(
        refusal(NEMOTRON_H, |v| {
            v["mamba_num_heads"] = json!(4_294_967_288u32);
            v["mamba_head_dim"] = most.clone();
            v["ssm_state_size"] = most.clone();
        }),
        "discover.mamba_num_heads: the Mamba2 state size does not fit 64 bits \
         (mamba_num_heads=4294967288, mamba_head_dim=4294967295, ssm_state_size=4294967295, \
         n_groups=8, conv_kernel=4)"
    );
}

#[test]
fn the_layer_pattern_is_refused_where_it_is_unknown_short_or_ambiguous() {
    assert_eq!(
        refusal(GEMMA4, |v| v["text_config"]["layer_types"][1] =
            json!("mamba")),
        "discover.layer_types[1]: not a known layer type (value=\"mamba\", \
         known=full_attention|sliding_attention|linear_attention)"
    );
    assert_eq!(
        refusal(GEMMA4, |v| {
            v["text_config"]["layer_types"]
                .as_array_mut()
                .unwrap()
                .pop();
        }),
        "discover.layer_types: describes a different number of layers than num_hidden_layers \
         (entries=41, num_hidden_layers=42)"
    );
    assert_eq!(
        refusal(NEMOTRON_H, |v| {
            let p = v["hybrid_override_pattern"]
                .as_str()
                .unwrap()
                .replacen('*', "Z", 1);
            v["hybrid_override_pattern"] = json!(p);
        }),
        "discover.hybrid_override_pattern[5]: not a known block (value=\"Z\", \
         known=*|attention|full_attention|M|mamba|conv|-|mlp|E|moe)"
    );
    // QwQ states a window and switches it off. Without the switch, which
    // layers slide is unknown.
    assert_eq!(
        refusal(QWQ, |v| remove(v, "use_sliding_window")),
        "discover.sliding_window: a window is stated without an explicit per-layer pattern, so \
         which layers slide is unknown (sliding_window=32768, looked_for=layer_types)"
    );
    assert_eq!(
        refusal(QWQ, |v| v["use_sliding_window"] = json!(true)),
        "discover.use_sliding_window: a sliding window without per-layer layer_types is not \
         representable (use_sliding_window=true, looked_for=layer_types)"
    );
    assert_eq!(
        refusal(GEMMA4, |v| v["text_config"]["sliding_window"] = json!(0)),
        "discover.sliding_window: a layer is sliding attention and no window above zero is \
         stated (layer=0, sliding_window=0)"
    );
    assert_eq!(
        refusal(GEMMA4, |v| v["text_config"]["num_kv_shared_layers"] =
            json!(42)),
        "discover.num_kv_shared_layers: must be below num_hidden_layers \
         (num_kv_shared_layers=42, num_hidden_layers=42)"
    );
}

#[test]
fn rotary_parameters_are_refused_where_they_cannot_be_represented() {
    assert_eq!(
        refusal(GEMMA4, |v| {
            v["text_config"]["rope_parameters"]["full_attention"]["rope_type"] = json!("llama3");
        }),
        "discover.rope_parameters.full_attention.rope_type: a rotary variant this build cannot \
         represent (rope_type=\"llama3\", known=default|mrope|proportional, layer=5)"
    );
    assert_eq!(
        refusal(GEMMA4, |v| {
            v["text_config"]["rope_parameters"]["full_attention"]["factor"] = json!(2.0);
        }),
        "discover.rope_parameters.full_attention.factor: proportional rotation with a \
         frequency factor other than 1 is not representable (factor=2, layer=5)"
    );
    assert_eq!(
        refusal(QWEN36, |v| {
            v["text_config"]["rope_parameters"]["mrope_section"] = json!([11, 11, 11]);
        }),
        "discover.rope_parameters.mrope_section: the sections must sum to half the rotated \
         dimensions (sum=33, rope_dims/2=32, layer=3)"
    );
    assert_eq!(
        refusal(QWEN36, |v| {
            v["text_config"]["rope_parameters"]["partial_rotary_factor"] = json!(0.26);
        }),
        "discover.partial_rotary_factor: the rotated dimensions, round(head_dim * \
         partial_rotary_factor), must be even and above zero (head_dim=256, \
         partial_rotary_factor=0.26, rope_dims=67, layer=3)"
    );
    assert_eq!(
        refusal(QWQ, |v| v["rope_theta"] = json!(0)),
        "discover.rope_theta: must be finite and above zero (rope_theta=0, layer=0)"
    );
}

#[test]
fn what_the_engine_cannot_represent_is_refused_by_name() {
    assert_eq!(
        refusal(QWQ, |v| remove(v, "architectures")),
        "discover.architectures: required to confirm a causal decoder, and the configuration \
         names none (looked_in=root)"
    );
    assert_eq!(
        refusal(QWQ, |v| v["attention_k_eq_v"] = json!(true)),
        "discover.attention_k_eq_v: keys reused as values are not representable \
         (attention_k_eq_v=true)"
    );
    assert_eq!(
        refusal(NEMOTRON_H, |v| v["d_state"] = json!(16)),
        "discover.d_state: an SSM layout other than Mamba2 as in Nemotron-H is not \
         representable (d_state=16)"
    );
    assert_eq!(
        refusal(NEMOTRON_H, |v| remove(v, "mamba_num_heads")),
        "discover.mamba_num_heads: Mamba2 layers are present and this value is not stated \
         (looked_in=text_config,root)"
    );
    assert_eq!(
        refusal(NEMOTRON_H, |v| v["n_groups"] = json!(7)),
        "discover.n_groups: must be above zero and divide mamba_num_heads (n_groups=7, \
         mamba_num_heads=64)"
    );
    assert_eq!(
        refusal(QWEN36, |v| remove(
            &mut v["text_config"],
            "linear_conv_kernel_dim"
        )),
        "discover.linear_conv_kernel_dim: linear-attention layers are present and this value \
         is not stated (looked_in=text_config,root)"
    );
}

#[test]
fn the_shape_of_the_file_itself_is_checked() {
    assert_eq!(
        refusal(QWQ, |v| remove(v, "num_hidden_layers")),
        "discover.num_hidden_layers: required, and the configuration does not state it \
         (looked_in=text_config,root)"
    );
    assert_eq!(
        refusal(QWQ, |v| v["num_hidden_layers"] = json!(70_000)),
        "discover.num_hidden_layers: must be at least 1 and at most this build's limit \
         (num_hidden_layers=70000, limit=65536)"
    );
    assert_eq!(
        refusal(QWQ, |v| v["text_config"] = json!("x")),
        "discover.text_config: must be an object (got=\"x\")"
    );
    assert_eq!(
        from_config_json("[1, 2]").unwrap_err().to_string(),
        "discover.config: must be a JSON object (got=[1,2])"
    );
    let e = from_config_json("{\"architectures\": ")
        .unwrap_err()
        .to_string();
    assert!(
        e.starts_with("discover.config: not valid JSON (error=\"EOF while parsing"),
        "{e}"
    );
    // A long value is cut in the message.
    let e = refusal(GEMMA4, |v| {
        let types = v["text_config"]["layer_types"].clone();
        v["text_config"]["layers_block_type"] = json!({ "wrapped": types });
    });
    assert!(
        e.starts_with("discover.layers_block_type: must be an array (got={\"wrapped\":[")
            && e.ends_with("... [832 bytes])"),
        "{e}"
    );
}

#[test]
fn a_long_value_is_cut_before_the_character_that_crosses_the_limit() {
    // The text of the value is a quote, 94 letters and then characters of
    // three bytes, the first of which starts at byte 95 and ends at 98.
    let long = format!("{}\u{20ac}\u{20ac}", "a".repeat(94));
    assert_eq!(
        unlisted_refusal(|v| v["num_experts"] = json!(long)),
        format!(
            "discover.num_experts: must be a non-negative integer that fits 32 bits \
             (got=\"{}... [102 bytes])",
            "a".repeat(94)
        )
    );
}

/// Nemotron-H with another layer pattern under `field`.
fn nemotron_with(field: &str, pattern: Value) -> impl FnOnce(&mut Value) + '_ {
    move |v| {
        remove(v, "hybrid_override_pattern");
        v["num_hidden_layers"] = json!(match &pattern {
            Value::String(s) => s.len(),
            other => other.as_array().unwrap().len(),
        });
        v[field] = pattern;
    }
}

#[test]
fn each_block_of_a_hybrid_pattern_is_its_own_layer_under_either_field() {
    let kinds = |field: &str, pattern: Value| -> Vec<(char, FfnKind)> {
        let m = from_config_json(&edited(NEMOTRON_H, nemotron_with(field, pattern))).unwrap();
        m.layers
            .iter()
            .map(|l| {
                let mixer = match &l.mixer {
                    Mixer::Attention(_) => 'A',
                    Mixer::Mamba2 { .. } => 'M',
                    Mixer::None => '-',
                    other => panic!("{other:?}"),
                };
                (mixer, l.ffn)
            })
            .collect()
    };
    let want = [
        ('M', FfnKind::None),
        ('-', FfnKind::Dense),
        ('A', FfnKind::None),
        ('-', FfnKind::Moe),
    ];
    assert_eq!(kinds("hybrid_override_pattern", json!("M-*E")), want);
    let names = json!(["mamba", "mlp", "attention", "moe"]);
    assert_eq!(kinds("layers_block_type", names), want);
}

#[test]
fn a_model_without_attention_needs_no_attention_field_and_reports_no_attention_convention() {
    let m = from_config_json(&edited(NEMOTRON_H, |v| {
        nemotron_with("hybrid_override_pattern", json!("MEM"))(v);
        // No listed family, whose reference defaults would be asked for.
        v["model_type"] = json!("only_recurrent");
        for key in [
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "partial_rotary_factor",
            "rope_theta",
        ] {
            remove(v, key);
        }
    }))
    .unwrap();
    assert!(!m
        .layers
        .iter()
        .any(|l| matches!(l.mixer, Mixer::Attention(_))));
    assert!(!m.conventions.iter().any(|c| matches!(
        c,
        Convention::PositionFreeAttention
            | Convention::KvHeadsFromQueryHeads
            | Convention::HeadDimFromHiddenSize
    )));
}

#[test]
fn a_marker_of_position_free_layers_is_not_read_where_no_layer_rotates() {
    let e = refusal(NEMOTRON_H, |v| v["no_rope_layers"] = json!([1]));
    assert!(
        e.starts_with("discover.no_rope_layers: is stated and nothing here reads it"),
        "{e}"
    );
}

#[test]
fn the_layer_count_and_the_two_widths_have_their_limits() {
    let m = from_config_json(&edited(QWQ, |v| v["num_hidden_layers"] = json!(65_536))).unwrap();
    assert_eq!(m.layers.len(), 65_536);
    assert_eq!(
        refusal(QWQ, |v| v["num_hidden_layers"] = json!(65_537)),
        "discover.num_hidden_layers: must be at least 1 and at most this build's limit \
         (num_hidden_layers=65537, limit=65536)"
    );
    for (key, hidden, vocab) in [("hidden_size", 0, 152_064), ("vocab_size", 5120, 0)] {
        assert_eq!(
            refusal(QWQ, |v| v[key] = json!(0)),
            format!(
                "discover.hidden_size: hidden_size and vocab_size must be at least 1 \
                 (hidden_size={hidden}, vocab_size={vocab})"
            )
        );
    }
}

#[test]
fn proportional_rotation_needs_an_even_head_and_an_even_rotated_part() {
    for (head_dim, fraction, dims) in [(512, 0.001, 0), (512, 0.01, 5), (513, 0.25, 128)] {
        assert_eq!(
            refusal(GEMMA4, |v| {
                let text = &mut v["text_config"];
                text["global_head_dim"] = json!(head_dim);
                text["rope_parameters"]["full_attention"]["partial_rotary_factor"] =
                    json!(fraction);
            }),
            format!(
                "discover.partial_rotary_factor: the rotated dimensions of proportional rotation, \
                 int(head_dim * partial_rotary_factor), and head_dim must be even and above zero \
                 (head_dim={head_dim}, partial_rotary_factor={fraction}, rope_dims={dims}, \
                 layer=5)"
            )
        );
    }
}

#[test]
fn a_query_scale_of_zero_or_below_is_refused() {
    for scale in ["0", "-1"] {
        assert_eq!(
            refusal(MUSE, |v| v["qk_scale_factor"] =
                serde_json::from_str(scale).unwrap()),
            format!(
                "discover.qk_scale_factor: the query scale must be finite and above zero \
                 (qk_scale_factor={scale})"
            )
        );
    }
}

#[test]
fn rotary_parameters_keyed_by_one_layer_type_are_read_for_it() {
    let flat = from_config_json(QWQ).unwrap();
    let keyed = from_config_json(&edited(QWQ, |v| {
        remove(v, "rope_theta");
        v["rope_parameters"] = json!({ "full_attention": { "rope_theta": 1_000_000.0 } });
    }))
    .unwrap();
    assert_eq!(keyed, flat);
}
