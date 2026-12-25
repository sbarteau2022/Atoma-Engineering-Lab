//! The closed list of configuration keys: what a description refuses because
//! nobody reads it, and what it refuses because a listed family's reference
//! fills an absent key with something else than this reader would.
//!
//! The inputs are the real configurations of `testdata/`, whole or with the
//! edit the test names.
//!
//! Provenance: written in this repository (packets DIS-2 and DIS-10,
//! `evidence/crate-audit/om-discover/PREREG-FIX.txt`).

use om_discover::{from_config_json, weights_from_config};
use serde_json::{json, Value};

const QWEN36: &str = include_str!("../testdata/qwen3_6_moe_text_config.json");
const NEMOTRON_H: &str = include_str!("../testdata/nemotron_h_30b_a3b.json");
const GEMMA4: &str = include_str!("../testdata/gemma4_e4b.json");
const MUSE: &str = include_str!("../testdata/muse_glimmer.json");
const QWQ: &str = include_str!("../testdata/qwq_32b_qwen2.json");
const GLM: &str = include_str!("../testdata/glm_5_2.json");

fn edited(json: &str, edit: impl FnOnce(&mut Value)) -> String {
    let mut v: Value = serde_json::from_str(json).unwrap();
    edit(&mut v);
    v.to_string()
}

fn set<'a>(path: &'a str, value: Value) -> impl FnOnce(&mut Value) + 'a {
    move |v| {
        let (parent, key) = path.rsplit_once('/').unwrap();
        v.pointer_mut(parent).unwrap()[key] = value;
    }
}

fn refusal(json: &str) -> String {
    from_config_json(json)
        .map(|m| m.layers.len())
        .expect_err("described")
        .to_string()
}

#[track_caller]
fn starts(got: &str, want: &str) {
    assert!(got.starts_with(want), "{got}\nwanted {want}");
}

const NOT_READ: &str = "is stated and nothing here reads it, so what it changes is not known";

#[test]
fn glm_5_2_is_refused_naming_its_latent_attention_and_its_sparse_index() {
    let text = refusal(GLM);
    starts(
        &text,
        &format!("discover.ep_size: {NOT_READ} (ep_size=1, all_such=ep_size|"),
    );
    let named: Vec<&str> = text.split(['=', '|', ')']).collect();
    for key in [
        "q_lora_rank",
        "kv_lora_rank",
        "index_topk",
        "first_k_dense_replace",
    ] {
        assert!(named.contains(&key), "{key}: {text}");
    }
    // What the description could say of it is not among them.
    for key in [
        "num_hidden_layers",
        "rope_parameters",
        "pretraining_tp",
        "index_topk_pattern",
    ] {
        assert!(!named.contains(&key), "{key}: {text}");
    }
}

#[test]
fn a_key_nobody_reads_is_refused_wherever_it_stands() {
    for (json, path, field) in [
        (QWQ, "/mystery", "mystery"),
        (QWEN36, "/text_config/mystery", "mystery"),
        (QWEN36, "/mystery", "mystery"),
        // A key the reader knows, beside the object the reference looks in.
        (QWEN36, "/rms_norm_eps", "rms_norm_eps"),
        (
            QWEN36,
            "/text_config/rope_parameters/beta_fast",
            "rope_parameters.beta_fast",
        ),
        (
            GEMMA4,
            "/text_config/rope_parameters/full_attention/beta_fast",
            "rope_parameters.full_attention.beta_fast",
        ),
        // Read for other models, and not for these.
        (QWQ, "/linear_num_key_heads", "linear_num_key_heads"),
        (QWQ, "/qk_scale_factor", "qk_scale_factor"),
        (
            QWQ,
            "/shared_expert_intermediate_size",
            "shared_expert_intermediate_size",
        ),
        (QWQ, "/attn_output_gate", "attn_output_gate"),
        (
            GEMMA4,
            "/text_config/num_global_key_value_heads",
            "num_global_key_value_heads",
        ),
        // Read from the root only.
        (QWEN36, "/text_config/quantization", "quantization"),
        (QWEN36, "/text_config/vision_config", "vision_config"),
    ] {
        let key = path.rsplit_once('/').unwrap().1;
        assert_eq!(
            refusal(&edited(json, set(path, json!(7)))),
            format!("discover.{field}: {NOT_READ} ({key}=7, all_such={key})"),
        );
        // Null states nothing.
        let null = edited(json, set(path, Value::Null));
        assert_eq!(
            from_config_json(&null).unwrap(),
            from_config_json(json).unwrap(),
            "{path}"
        );
    }
}

#[test]
fn a_rotary_block_for_a_layer_type_nobody_knows_is_refused() {
    let path = "/text_config/rope_parameters/chunked_attention";
    assert_eq!(
        refusal(&edited(GEMMA4, set(path, json!({"rope_theta": 5})))),
        format!(
            "discover.rope_parameters.chunked_attention: {NOT_READ} \
             (chunked_attention={{\"rope_theta\":5}}, all_such=chunked_attention)"
        ),
    );
}

#[test]
fn a_key_that_may_be_left_alone_changes_nothing() {
    for (json, path, value) in [
        (QWQ, "/attention_dropout", json!(0.1)),
        (QWQ, "/max_window_layers", json!(3)),
        (QWQ, "/attention_bias", json!(false)),
        (QWQ, "/pretraining_tp", json!(1)),
        (QWQ, "/pretraining_tp", json!(1.0)),
        (QWQ, "/hidden_act", json!("silu")),
        (QWQ, "/vision_config", json!({})),
        (QWEN36, "/vision_config", json!({})),
        (QWEN36, "/use_cache", json!(true)),
        (QWEN36, "/image_token_id", json!(5)),
        (QWEN36, "/language_model_only", json!(false)),
        (
            QWEN36,
            "/text_config/shared_expert_intermediate_size",
            json!(512),
        ),
        (QWEN36, "/text_config/attn_output_gate", json!(true)),
        (QWEN36, "/text_config/output_gate_type", json!("swish")),
        (NEMOTRON_H, "/rope_theta", json!(5)),
    ] {
        let with = edited(json, set(path, value));
        assert_eq!(
            from_config_json(&with).unwrap(),
            from_config_json(json).unwrap(),
            "{path}"
        );
    }
}

#[test]
fn a_key_with_one_representable_value_is_refused_with_another() {
    for (json, path, value, only) in [
        (QWQ, "/attention_bias", json!(true), "False"),
        (QWQ, "/mlp_bias", json!(true), "False"),
        (QWQ, "/mlp_bias", json!(0), "False"),
        (QWQ, "/use_mrope", json!(true), "False"),
        (QWQ, "/rope_interleaved", json!(true), "False"),
        (QWQ, "/pretraining_tp", json!(2), "One"),
        (QWQ, "/decoder_sparse_step", json!(2), "One"),
        (QWQ, "/hidden_act", json!("gelu"), "Text(\"silu\")"),
        (QWEN36, "/language_model_only", json!(true), "False"),
        (
            QWEN36,
            "/text_config/output_gate_type",
            json!("sigmoid"),
            "Text(\"swish\")",
        ),
    ] {
        let key = path.rsplit_once('/').unwrap().1;
        starts(
            &refusal(&edited(json, set(path, value.clone()))),
            &format!("discover.{key}: has a value the description cannot represent ({key}={value}, representable={only}, reason="),
        );
    }
}

/// The keys the list leaves to the weights descriptor are read there.
#[test]
fn what_is_left_to_the_weights_descriptor_is_read_by_it() {
    let tensors = [
        (
            "language_model.model.layers.0.input_layernorm.weight".to_string(),
            vec![2048],
        ),
        (
            "language_model.model.layers.0.linear_attn.conv1d.weight".to_string(),
            vec![8192, 4, 1],
        ),
    ];
    let base = edited(QWEN36, |v| {
        v["quantization"] = json!({"group_size": 64, "bits": 4})
    });
    let read = |json: &str| weights_from_config(json, &tensors, vec!["model.safetensors".into()]);
    read(&base).unwrap();
    for key in [
        "attn_output_gate",
        "norm_topk_prob",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "hidden_act",
        "decoder_sparse_step",
    ] {
        let path = format!("/text_config/{key}");
        let text = read(&edited(&base, set(&path, json!([]))))
            .unwrap_err()
            .to_string();
        starts(&text, &format!("discover.{key}: must be "));
    }
}

#[test]
fn two_statements_of_one_fact_must_agree() {
    let second = "a second name of the same fact";
    let two =
        |json: &str, edit: fn(&mut Value), want: &str| starts(&refusal(&edited(json, edit)), want);
    two(QWQ, |v| v["dtype"] = json!("float16"),
        &format!("discover.dtype: states another value than torch_dtype, {second} (dtype=\"float16\", torch_dtype=\"bfloat16\")"));
    two(
        QWEN36,
        |v| {
            v["model_type"] = json!("unlisted");
            v["text_config"]["model_type"] = json!("unlisted");
            v["text_config"]["n_routed_experts"] = json!(8);
        },
        &format!("discover.n_routed_experts: states another value than num_experts, {second}"),
    );
    two(
        QWQ,
        |v| {
            v["rope_parameters"] = json!({"rope_type": "default"});
            v["rope_scaling"] = json!({"rope_type": "mrope"});
        },
        &format!("discover.rope_scaling: states another value than rope_parameters, {second}"),
    );
    two(
        QWQ,
        |v| {
            v["quantization"] = json!({"group_size": 64, "bits": 4});
            v["quantization_config"] = json!({"group_size": 64, "bits": 8});
        },
        &format!("discover.quantization_config: states another value than quantization, {second}"),
    );
    two(QWQ, |v| v["rope_parameters"] = json!({"rope_theta": 5}),
        "discover.rope_theta: rope_parameters states another value than the key beside it (rope_parameters.rope_theta=5, rope_theta=1000000.0)");
    two(QWEN36, |v| v["torch_dtype"] = json!("float16"),
        "discover.torch_dtype: the root object and text_config state two values (root=\"float16\", text_config=\"bfloat16\")");
    two(QWEN36, |v| v["hidden_size"] = json!(8),
        "discover.hidden_size: the root object and text_config state two values (root=8, text_config=2048)");
    two(QWEN36, |v| v["text_config"]["full_attention_interval"] = json!(5),
        "discover.full_attention_interval: states another layer pattern than layer_types (layer=3, full_attention_interval=linear_attention, layer_types=full_attention)");
    two(MUSE, |v| v["use_sliding_window"] = json!(false),
        "discover.use_sliding_window: the window is switched off and the layer pattern has sliding layers");

    // The same said twice is one statement.
    let twice = |json: &str, edit: fn(&mut Value)| {
        let with = from_config_json(&edited(json, edit)).unwrap();
        assert_eq!(with.layers, from_config_json(json).unwrap().layers);
    };
    twice(QWQ, |v| v["dtype"] = v["torch_dtype"].clone());
    twice(QWEN36, |v| v["hidden_size"] = json!(2048));
    twice(QWQ, |v| {
        v["rope_parameters"] = json!({"rope_theta": 1000000})
    });
    twice(QWEN36, |v| {
        let block = json!({"group_size": 64, "bits": 4});
        v["quantization"] = block.clone();
        v["quantization_config"] = block.clone();
        v["text_config"]["quantization"] = block;
    });
}

/// The keys whose silence would be read as something the family's reference
/// does not do. The rows of the families with an extract are in
/// `real_facts.rs`, where every key of every extract is removed in turn.
#[test]
fn a_silent_default_of_the_family_is_refused() {
    let typed = |t: &'static str| {
        edited(QWQ, |v| {
            v["model_type"] = json!(t);
            v["sliding_window"] = Value::Null;
            v["head_dim"] = json!(128);
        })
    };
    for (family, key, reference) in [
        ("mistral", "sliding_window", "4096"),
        ("mistral", "num_key_value_heads", "8"),
        ("qwen3", "num_key_value_heads", "32"),
        ("qwen3", "head_dim", "128"),
        ("qwen3_moe", "num_key_value_heads", "4"),
    ] {
        let json = edited(&typed(family), |v| {
            v["num_experts"] = json!(0);
            v.as_object_mut().unwrap().remove(key);
        });
        starts(
            &refusal(&json),
            &format!("discover.{key}: not stated, and the family's reference code gives it a value this reader would not (looked_for={key}, reference={reference}, read_from=configuration_{family}.py line "),
        );
    }
    starts(
        &refusal(&typed("qwen3_moe")),
        "discover.num_experts: not stated",
    );
    // A family with no such default says nothing, and null is what the
    // reference reads as this reader does.
    let plain = edited(&typed("llama"), |v| {
        for key in ["head_dim", "num_key_value_heads", "sliding_window"] {
            v.as_object_mut().unwrap().remove(key);
        }
    });
    from_config_json(&plain).unwrap();
    from_config_json(&typed("mistral")).unwrap();

    let without = |keys: &'static [&'static str]| {
        refusal(&edited(QWEN36, |v| {
            let text = v["text_config"].as_object_mut().unwrap();
            for key in keys {
                text.remove(*key);
                text["rope_parameters"]
                    .as_object_mut()
                    .unwrap()
                    .remove(*key);
            }
        }))
    };
    starts(
        &without(&["layer_types", "full_attention_interval"]),
        "discover.layer_types: not stated, and the family's reference code gives it a value this reader would not (looked_for=layer_types|full_attention_interval, reference=full attention every 4th layer,",
    );
    starts(
        &without(&["partial_rotary_factor", "mrope_section"]),
        "discover.partial_rotary_factor: not stated, and the family's reference code gives it a value this reader would not (looked_for=partial_rotary_factor, reference=0.25,",
    );
}

/// One line a row of the table and not taken from it, so that a row that is
/// lost is noticed. Null is absent, except in the rows that say otherwise.
#[test]
fn every_row_of_the_silent_defaults_refuses_absent_and_null() {
    let qwen35 = [
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen3_next",
    ];
    let mut rows: Vec<(&str, &str, &[&str], bool)> = vec![
        (QWQ, "mistral", &["sliding_window"], true),
        (QWQ, "mistral", &["num_key_value_heads"], true),
        (QWQ, "qwen2", &["num_key_value_heads"], true),
        (QWQ, "qwen3", &["num_key_value_heads"], true),
        (QWQ, "qwen3", &["head_dim"], false),
        (QWQ, "qwen3_moe", &["num_key_value_heads"], false),
        (QWQ, "qwen3_moe", &["num_experts"], false),
        (GEMMA4, "gemma4_text", &["num_key_value_heads"], false),
        (GEMMA4, "gemma4_text", &["head_dim"], false),
        (GEMMA4, "gemma4_text", &["global_head_dim"], false),
        (GEMMA4, "gemma4_text", &["layer_types"], false),
        (NEMOTRON_H, "nemotron_h", &["num_key_value_heads"], false),
        (NEMOTRON_H, "nemotron_h", &["head_dim"], false),
        (
            NEMOTRON_H,
            "nemotron_h",
            &["hybrid_override_pattern", "layers_block_type"],
            false,
        ),
        (MUSE, "muse_glimmer_text", &["num_key_value_heads"], false),
        (MUSE, "muse_glimmer_text", &["head_dim"], false),
        (MUSE, "muse_glimmer_text", &["layer_types"], false),
        (
            MUSE,
            "muse_glimmer_text",
            &["no_rope_layers", "layer_rope_theta"],
            false,
        ),
        (QWEN36, "qwen3_next", &["norm_topk_prob"], false),
    ];
    for t in qwen35 {
        rows.push((QWEN36, t, &["num_key_value_heads"], false));
        rows.push((QWEN36, t, &["head_dim"], false));
        rows.push((QWEN36, t, &["partial_rotary_factor"], false));
        rows.push((
            QWEN36,
            t,
            &["layer_types", "full_attention_interval"],
            false,
        ));
    }
    for (json, family, keys, null_is_ours) in rows {
        let with = |null: bool| {
            edited(json, |v| {
                v["model_type"] = json!(family);
                let nested = v.get("text_config").is_some();
                let text = if nested { &mut v["text_config"] } else { v };
                text["model_type"] = json!(family);
                if keys == ["layer_types"] {
                    // Stated, it is refused sooner: nothing says who slides.
                    text["sliding_window"] = Value::Null;
                }
                if json == QWQ {
                    text["sliding_window"] = Value::Null;
                    text["head_dim"] = json!(128);
                    text["num_experts"] = json!(0);
                }
                if keys == ["head_dim"] && json == QWEN36 {
                    text["rope_parameters"]["mrope_section"] = Value::Null;
                }
                for key in keys {
                    let text = if *key == "partial_rotary_factor" {
                        text["rope_parameters"]["mrope_section"] = Value::Null;
                        text[*key] = Value::Null; // stated beside the block too
                        &mut text["rope_parameters"]
                    } else {
                        &mut *text
                    };
                    text.as_object_mut().unwrap().remove(*key);
                    if null {
                        text[*key] = Value::Null;
                    }
                }
            })
        };
        let want = format!(
            "discover.{}: not stated, and the family's reference code",
            keys[0]
        );
        starts(&refusal(&with(false)), &want);
        if null_is_ours {
            from_config_json(&with(true)).unwrap();
        } else {
            starts(&refusal(&with(true)), &want);
        }
    }
}

/// DIS-14: what one family reads is not applied to another.
#[test]
fn a_key_of_another_family_is_refused_unless_it_asks_for_nothing() {
    let typed = |t: &'static str, edits: Value| {
        edited(QWQ, |v| {
            v["model_type"] = json!(t);
            v["head_dim"] = json!(128);
            v["num_experts"] = json!(0);
            v["sliding_window"] = Value::Null;
            v["use_sliding_window"] = Value::Null;
            for (k, value) in edits.as_object().unwrap() {
                v[k] = value.clone();
            }
        })
    };
    let slides = json!(vec!["sliding_attention"; 64]);
    let full = json!(vec!["full_attention"; 64]);
    let another = "belongs to another family";
    for (t, edits, key, what) in [
        (
            "llama",
            json!({"partial_rotary_factor": 0.5}),
            "partial_rotary_factor",
            another,
        ),
        (
            "llama",
            json!({"rope_theta": null, "rope_parameters": {"rope_theta": 1e4, "partial_rotary_factor": 0.5}}),
            "partial_rotary_factor",
            another,
        ),
        (
            "llama",
            json!({"global_head_dim": 64}),
            "global_head_dim",
            another,
        ),
        (
            "qwen2",
            json!({"num_kv_shared_layers": 2}),
            "num_kv_shared_layers",
            another,
        ),
        (
            "llama",
            json!({"num_local_experts": 8, "num_experts": null}),
            "num_local_experts",
            another,
        ),
        (
            "qwen3",
            json!({"mlp_only_layers": [3]}),
            "mlp_only_layers",
            another,
        ),
        (
            "llama",
            json!({"layer_types": slides, "sliding_window": 9}),
            "sliding_window",
            "the layer pattern has sliding layers, and transformers has none",
        ),
        (
            "qwen3",
            json!({"layer_types": slides, "sliding_window": 9}),
            "sliding_window",
            "the layer pattern has sliding layers and use_sliding_window is not",
        ),
        (
            "qwen2",
            json!({"layer_types": slides, "sliding_window": 9}),
            "sliding_window",
            "the layer pattern has sliding layers and use_sliding_window is not",
        ),
        (
            "mistral",
            json!({"layer_types": full, "sliding_window": 9}),
            "sliding_window",
            "the layer pattern has full-attention layers, and transformers slides",
        ),
        (
            "qwen3_moe",
            json!({"layer_types": full, "sliding_window": 9, "use_sliding_window": true}),
            "sliding_window",
            "the layer pattern has full-attention layers, and transformers slides",
        ),
    ] {
        starts(
            &refusal(&typed(t, edits)),
            &format!("discover.{key}: {what}"),
        );
    }
    for (t, edits) in [
        (
            "llama",
            json!({"partial_rotary_factor": 1.0, "num_kv_shared_layers": 0, "mlp_only_layers": []}),
        ),
        (
            "mistral",
            json!({"layer_types": slides, "sliding_window": 9}),
        ),
        (
            "qwen3",
            json!({"layer_types": slides, "sliding_window": 9, "use_sliding_window": true}),
        ),
        (
            "qwen3_moe",
            json!({"layer_types": full, "sliding_window": 9}),
        ),
        (
            "qwen3_moe",
            json!({"use_qk_norm": true, "qkv_bias": false, "shared_expert_intermediate_size": 0}),
        ),
        (
            "llama",
            json!({"is_decoder": false, "temperature": 0.7, "unsloth_version": "2025.1.8"}),
        ),
    ] {
        from_config_json(&typed(t, edits.clone())).unwrap_or_else(|e| panic!("{t} {edits}: {e}"));
    }
}

/// DIS-19 and DIS-21: the table of foreign keys, written once more, so that an
/// entry that is lost is noticed. The family may be named at the root or in
/// the text configuration; false is no statement.
#[test]
fn every_foreign_key_is_refused_in_every_family_that_does_not_read_it() {
    let qwen35 = ["qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"];
    let plain = ["llama", "mistral", "qwen2", "qwen3", "qwen3_moe"];
    let dense = &plain[..4];
    let weights = [&qwen35[..], &["qwen3_next"]].concat();
    let both = [&plain[..], &weights].concat();
    for (key, types) in [
        ("global_head_dim", &both[..]),
        ("num_kv_shared_layers", &both),
        ("no_rope_layers", &both),
        ("layer_rope_theta", &both),
        ("hybrid_override_pattern", &both),
        ("layers_block_type", &both),
        ("n_routed_experts", &both),
        ("rope_traditional", &both),
        ("full_attention_interval", &plain),
        ("final_logit_softcapping", &plain),
        ("num_experts", dense),
        ("num_experts_per_tok", dense),
        ("num_local_experts", &[dense, &weights].concat()),
        ("mlp_only_layers", &[dense, &qwen35].concat()),
    ] {
        for t in types {
            let want = format!("discover.{key}: belongs to another family");
            for (root, text) in [(*t, "unlisted"), ("unlisted", *t)] {
                let json = edited(QWQ, |v| {
                    v["model_type"] = json!(text);
                    v[key] = json!(7);
                    *v = json!({
                        "model_type": root,
                        "architectures": v["architectures"].take(),
                        "text_config": v.take()
                    });
                });
                starts(&refusal(&json), &want);
            }
        }
    }
    from_config_json(&edited(QWQ, |v| v["rope_traditional"] = json!(false))).unwrap();
}

/// DIS-15: the keys that change nothing here, written once more: a key that is
/// lost from the table would refuse models for no reason, and a value with a
/// meaning would pass if its row lost it.
#[test]
fn a_key_that_changes_nothing_is_accepted_and_only_with_the_value_that_does_not() {
    let of = |t: &'static str, key: &str, value: Value| {
        let base = if t.starts_with("qwen3_") && t != "qwen3_moe" {
            QWEN36
        } else {
            QWQ
        };
        edited(base, |v| {
            v["model_type"] = json!(t);
            if v.get("text_config").is_some() {
                v["text_config"]["model_type"] = json!(t);
                let experts = !t.starts_with("qwen3_5") || t.contains("moe");
                v["text_config"]["norm_topk_prob"] =
                    if experts { json!(true) } else { Value::Null };
                v["text_config"][key] = value;
            } else {
                v["head_dim"] = json!(128);
                v["num_experts"] = if t == "qwen3_moe" {
                    json!(8)
                } else {
                    Value::Null
                };
                v["num_experts_per_tok"] = if t == "qwen3_moe" {
                    json!(2)
                } else {
                    Value::Null
                };
                v["sliding_window"] = Value::Null;
                v["use_sliding_window"] = Value::Null;
                v[key] = value;
            }
        })
    };
    let anywhere = ["qwen2", "qwen3_5_moe_text"];
    let weights = [
        "qwen3_next",
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
    ];
    let moe = ["qwen3_moe", "qwen3_next", "qwen3_5_moe", "qwen3_5_moe_text"];
    let both = ["qwen3", "qwen3_moe"];
    for key in [
        "_name_or_path",
        "transformers_version",
        "transformers.js_config",
        "unsloth_fixed",
        "unsloth_version",
        "is_llama_config",
        "model_name",
        "library_name",
        "mlx-sanitized",
        "_attn_implementation_autoset",
        "attention_dropout",
        "initializer_range",
        "router_aux_loss_coef",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "use_cache",
        "output_router_logits",
        "do_sample",
        "temperature",
        "top_k",
        "top_p",
        "generation_config",
        "is_decoder",
        "max_position_embeddings",
        "max_window_layers",
        "intermediate_size",
        "moe_intermediate_size",
    ] {
        for t in anywhere {
            from_config_json(&of(t, key, json!(5))).unwrap_or_else(|e| panic!("{t} {key}: {e}"));
        }
    }
    for (key, types, value) in [
        ("norm_topk_prob", &moe[..], json!(true)),
        ("shared_expert_intermediate_size", &moe[1..], json!(5)),
        ("mtp_num_hidden_layers", &weights, json!(5)),
        ("mtp_use_dedicated_embeddings", &weights, json!(true)),
        ("mamba_ssm_dtype", &weights, json!("float32")),
    ] {
        for t in types {
            from_config_json(&of(t, key, value.clone()))
                .unwrap_or_else(|e| panic!("{t} {key}: {e}"));
        }
    }
    for (key, types, value, other) in [
        ("hidden_act", &anywhere[..], json!("silu"), json!("gelu")),
        ("attention_bias", &anywhere, json!(false), json!(true)),
        ("mlp_bias", &anywhere, json!(false), json!(true)),
        ("use_mrope", &anywhere, json!(false), json!(true)),
        ("rope_interleaved", &anywhere, json!(false), json!(true)),
        ("pretraining_tp", &anywhere, json!(1), json!(2)),
        ("decoder_sparse_step", &anywhere, json!(1), json!(2)),
        (
            "shared_expert_intermediate_size",
            &moe[..1],
            json!(0),
            json!(5),
        ),
        ("qkv_bias", &both, json!(false), json!(true)),
        ("use_grouped_mm", &both, json!(false), json!(true)),
        ("use_qk_norm", &both, json!(true), json!(false)),
        ("attn_output_gate", &weights, json!(true), json!(false)),
        ("output_gate_type", &weights, json!("swish"), json!("tanh")),
    ] {
        for t in types {
            from_config_json(&of(t, key, value.clone()))
                .unwrap_or_else(|e| panic!("{t} {key}: {e}"));
            starts(
                &refusal(&of(t, key, other.clone())),
                &format!("discover.{key}: has a value the description cannot represent"),
            );
        }
    }
}

/// DIS-19: kinds of layer the family has not, and a window of zero.
#[test]
fn a_layer_the_family_does_not_have_is_refused() {
    let qwen = |t: &'static str, edit: &dyn Fn(&mut Value)| {
        edited(QWEN36, |v| {
            v["model_type"] = json!(t);
            v["text_config"]["model_type"] = json!(t);
            edit(&mut v["text_config"]);
        })
    };
    let plain = |t: &'static str| {
        refusal(&qwen(t, &|v| {
            for key in [
                "num_experts",
                "num_experts_per_tok",
                "full_attention_interval",
            ] {
                v[key] = Value::Null;
            }
            v["sliding_window"] = Value::Null;
        }))
    };
    for t in ["llama", "mistral", "qwen2", "qwen3"] {
        starts(
            &plain(t),
            "discover.layer_types: belongs to another family: every layer of this one is attention",
        );
    }
    for t in [
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen3_next",
    ] {
        let slid = qwen(t, &|v| {
            v["layer_types"][3] = json!("sliding_attention");
            v["full_attention_interval"] = Value::Null;
            v["sliding_window"] = json!(64);
            v["norm_topk_prob"] = json!(true);
        });
        starts(
            &refusal(&slid),
            "discover.sliding_window: the layer pattern has sliding layers, and transformers has none",
        );
    }
    for t in ["mistral", "qwen3_moe"] {
        let zero = edited(QWQ, |v| {
            v["model_type"] = json!(t);
            v["head_dim"] = json!(128);
            v["num_experts"] = json!(0);
            v["sliding_window"] = json!(0);
            v["layer_types"] = json!(vec!["full_attention"; 64]);
            v["use_sliding_window"] = json!(true);
        });
        starts(
            &refusal(&zero),
            "discover.sliding_window: the layer pattern has full-attention layers, and transformers slides",
        );
    }
}

/// DIS-19: a base beside a block keyed by layer type is one of its bases.
#[test]
fn a_rotary_base_beside_a_keyed_block_is_one_of_the_blocks() {
    let keyed = |beside: f64| {
        edited(QWQ, |v| {
            v["model_type"] = json!("unlisted");
            v["rope_theta"] = json!(beside);
            v["rope_parameters"] = json!({"full_attention": {"rope_theta": 5e5}, "sliding_attention": {"rope_theta": 1e4}});
        })
    };
    from_config_json(&keyed(5e5)).unwrap();
    starts(
        &refusal(&keyed(7e5)),
        "discover.rope_theta: no layer type of rope_parameters states the value of the key beside it",
    );
}

/// DIS-13: the reference reads the computation's keys in `text_config` only.
#[test]
fn a_key_of_the_computation_at_the_root_alone_is_refused() {
    for key in [
        "rope_theta",
        "norm_topk_prob",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
    ] {
        let json = edited(QWEN36, |v| {
            v["text_config"].as_object_mut().unwrap().remove(key);
            v[key] = json!(1);
        });
        starts(&refusal(&json), &format!("discover.{key}: {NOT_READ}"));
    }
    for (json, path, value) in [
        (
            QWEN36,
            "/architectures",
            json!(["Qwen3_5MoeForConditionalGeneration"]),
        ),
        (QWEN36, "/temperature", json!(0.6)),
        (QWEN36, "/tie_word_embeddings", json!(false)),
    ] {
        from_config_json(&edited(json, set(path, value))).unwrap();
    }
    // The same key in the nested object must say the same.
    let nested = edited(QWEN36, |v| {
        v["text_config"]["architectures"] = json!(["SomethingElse"])
    });
    starts(
        &refusal(&nested),
        &format!("discover.architectures: {NOT_READ}"),
    );
    let other_family = edited(QWQ, |v| v["mamba_ssm_dtype"] = json!("float32"));
    starts(
        &refusal(&other_family),
        &format!("discover.mamba_ssm_dtype: {NOT_READ}"),
    );
}

/// DIS-16 and DIS-17: a section list is three long, and the two names of the
/// rotary variant agree, but for the pair that means one thing on text.
#[test]
fn a_rotary_block_has_three_sections_and_one_variant() {
    let block = |b: Value| edited(QWQ, |v| v["rope_scaling"] = b);
    starts(
        &refusal(&block(
            json!({"type": "mrope", "mrope_section": [8, 8, 8, 8]}),
        )),
        "discover.rope_scaling.mrope_section: needs the three position components",
    );
    starts(
        &refusal(&block(json!({"type": "mrope", "mrope_section": [32, 32]}))),
        "discover.rope_scaling.mrope_section: needs the three position components",
    );
    starts(
        &refusal(&block(
            json!({"rope_type": "default", "type": "proportional"}),
        )),
        "discover.rope_scaling.type: states another variant than rope_type",
    );
    from_config_json(&block(json!({"rope_type": "default", "type": "mrope"}))).unwrap();
}

#[test]
fn an_absent_rotary_base_is_refused_because_the_references_differ_on_it() {
    assert_eq!(
        refusal(&edited(QWQ, |v| {
            v.as_object_mut().unwrap().remove("rope_theta");
            v["rope_parameters"] = json!({"rope_type": "default"});
        })),
        "discover.rope_theta: a rotary field is stated and the base is not; the reference codes \
         disagree on its default (layer=0, transformers=10000, mlx_lm=10000|100000|1000000)"
    );
}

#[test]
fn gpt_2_is_refused_for_its_name_and_not_called_an_encoder() {
    let text = refusal(&edited(QWQ, |v| {
        v["architectures"] = json!(["GPT2LMHeadModel"])
    }));
    starts(&text, "discover.architectures: no name has an ending this build reads as a causal decoder, so whether the model is one is not known (architectures=[\"GPT2LMHeadModel\"]");
    assert!(!text.contains("encoder or"), "{text}");
}
