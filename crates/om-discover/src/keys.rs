//! The closed list of configuration keys: every key a configuration states
//! is read by this crate, or is in [`UNREAD`] with the reason why its value
//! may be left alone. Any other key is refused by name.
//!
//! Why: GLM-5.2 states `q_lora_rank`, `kv_lora_rank` and `index_topk`, and was
//! described as plain full attention because nobody looked at them
//! (`evidence/crate-audit/om-discover/RESULTS.txt`, A5).
//!
//! "Read" is not a list. [`Cfg::get`] records the keys it is asked for, and
//! this check runs after the whole description is built, so a key counts as
//! read exactly when this configuration's description asked for it. A key the
//! reader knows and did not need (`rms_norm_eps` beside the
//! `layer_norm_epsilon` a family reads, a state size no layer has) is refused
//! too: its writer meant something by it. A null value states nothing.
//!
//! The reasons were read on 2026-12-25 in the configuration and modelling
//! files of transformers 5.27.1 and mlx-lm 0.32.2 for the types llama,
//! mistral, qwen2, qwen3, qwen3_moe, qwen3_next, qwen3_5 and qwen3_5_moe.
//!
//! Provenance: written in this repository (packet DIS-2,
//! `evidence/crate-audit/om-discover/PREREG-FIX.txt`).

use crate::cfg::{as_object, present, refuse, show, Cfg, Obj};
use crate::family::WEIGHTS_FAMILY_TYPES;
use crate::towers::TOWER_KEYS;
use om_ir::OmError;
use serde_json::Value;

/// Keys that are stated and not read by the description.
struct Unread {
    keys: &'static [&'static str],
    /// The model types the reason holds for; empty for every type.
    model_types: &'static [&'static str],
    /// The one value that means what the description says without the key.
    /// `None`: no value changes what the description says.
    only: Option<Only>,
    why: &'static str,
}

#[derive(Clone, Copy, Debug)]
enum Only {
    True,
    False,
    One,
    Text(&'static str),
}

impl Only {
    fn is(self, v: &Value) -> bool {
        match self {
            Only::True => v.as_bool() == Some(true),
            Only::False => v.as_bool() == Some(false),
            Only::One => v.as_f64() == Some(1.0),
            Only::Text(t) => v.as_str() == Some(t),
        }
    }
}

const ANY: &[&str] = &[];

#[rustfmt::skip] // one group a row, so the table reads as a table
const UNREAD: &[Unread] = &[
    Unread { keys: &["_name_or_path", "transformers_version", "transformers.js_config", "unsloth_fixed", "is_llama_config"],
        model_types: ANY, only: None, why: "a note on where the file comes from; no reference model reads it" },
    Unread { keys: &["attention_dropout", "initializer_range", "router_aux_loss_coef"],
        model_types: ANY, only: None, why: "training only" },
    Unread { keys: &["bos_token_id", "eos_token_id", "pad_token_id", "use_cache", "output_router_logits"],
        model_types: ANY, only: None, why: "what a caller feeds, stops at, keeps or is handed; not how a token is computed" },
    Unread { keys: &["max_position_embeddings"],
        model_types: ANY, only: None, why: "a length limit; it enters the frequencies of scaled rotary variants only, which are refused" },
    Unread { keys: &["max_window_layers"],
        model_types: ANY, only: None, why: "read only when use_sliding_window is true and layer_types is not stated, which is refused" },
    Unread { keys: &["intermediate_size", "moe_intermediate_size"],
        model_types: ANY, only: None, why: "a width the shapes of the weight tensors state; the description has no field for it" },
    Unread { keys: &["hidden_act"],
        model_types: ANY, only: Some(Only::Text("silu")), why: "the description has no field for the activation; every engine here computes silu" },
    Unread { keys: &["attention_bias", "mlp_bias"],
        model_types: ANY, only: Some(Only::False), why: "bias vectors are not represented" },
    Unread { keys: &["use_mrope", "rope_interleaved"],
        model_types: ANY, only: Some(Only::False), why: "no reference model reads it; true would claim another rotation" },
    Unread { keys: &["pretraining_tp"],
        model_types: ANY, only: Some(Only::One), why: "above 1 the linear layers were computed in slices" },
    Unread { keys: &["decoder_sparse_step"],
        model_types: ANY, only: Some(Only::One), why: "above 1 some feed-forward layers are dense" },
    Unread { keys: &["norm_topk_prob"],
        model_types: &["qwen3_moe", "qwen3_next", "qwen3_5_moe", "qwen3_5_moe_text"], only: None,
        why: "read by the weights descriptor, without which no engine loads the model; the description has no field for it" },
    Unread { keys: &["shared_expert_intermediate_size"],
        model_types: &["qwen3_next", "qwen3_5_moe", "qwen3_5_moe_text"], only: None,
        why: "a width: these families always have the one shared expert" },
    Unread { keys: &["attn_output_gate"],
        model_types: WEIGHTS_FAMILY_TYPES, only: Some(Only::True), why: "no reference reads it: the gate is always there" },
    Unread { keys: &["output_gate_type"],
        model_types: WEIGHTS_FAMILY_TYPES, only: Some(Only::Text("swish")), why: "swish is silu, which the family's reference fixes in code" },
    Unread { keys: &["mtp_num_hidden_layers", "mtp_use_dedicated_embeddings", "mamba_ssm_dtype"],
        model_types: WEIGHTS_FAMILY_TYPES, only: None, why: "about a draft head beside the model, or read by neither reference" },
    Unread { keys: &["rope_theta", "partial_rotary_factor"],
        model_types: &["nemotron_h"], only: None, why: "the family's attention has no rotation" },
];

/// Keys of the root object about the towers beside the text model.
#[rustfmt::skip]
const UNREAD_ROOT: &[Unread] = &[
    Unread { keys: TOWER_KEYS,
        model_types: ANY, only: None, why: "a model beside the text one, read by `towers`" },
    Unread { keys: &["image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"],
        model_types: ANY, only: None, why: "where a tower's output goes; no request here has any" },
    Unread { keys: &["language_model_only"],
        model_types: ANY, only: Some(Only::False), why: "no reference reads it; true would claim that the towers are absent" },
];

/// Keys read from the root object only.
const ROOT_ONLY: &[&str] = &["architectures", "quantization", "quantization_config"];

/// Keys of a nested configuration that the root may state alone. Any other
/// key belongs in `text_config`, where the reference looks for it.
const ROOT_MAY_STATE: &[&str] = &["model_type", "tie_word_embeddings", "torch_dtype", "dtype"];

/// Keys of a rotary parameter object: read by `describe::rotary`.
const ROPE_READ: &[&str] = &[
    "rope_type",
    "type",
    "rope_theta",
    "partial_rotary_factor",
    "mrope_section",
    "factor",
];
/// Which dimensions belong to which position component. On text the three
/// components are equal, so the order changes nothing.
const ROPE_UNREAD: &[&str] = &["mrope_interleaved"];
const ROPE_LAYER_TYPES: &[&str] = &["full_attention", "sliding_attention", "linear_attention"];

fn stated(obj: &Obj) -> impl Iterator<Item = (&str, &Value)> {
    obj.iter()
        .filter(|(_, v)| !v.is_null())
        .map(|(k, v)| (k.as_str(), v))
}

/// Whether `tables` list the key for these model types. A listed key with a
/// value it may not have is refused.
fn listed(
    tables: &[&[Unread]],
    types: [Option<&str>; 2],
    key: &str,
    value: &Value,
) -> Result<bool, OmError> {
    let applies = |u: &&Unread| {
        u.keys.contains(&key)
            && (u.model_types.is_empty()
                || types.iter().flatten().any(|t| u.model_types.contains(t)))
    };
    let Some(entry) = tables.iter().flat_map(|t| t.iter()).find(applies) else {
        return Ok(false);
    };
    match entry.only {
        Some(only) if !only.is(value) => Err(refuse(
            key,
            "has a value the description cannot represent",
            format!(
                "{key}={}, representable={only:?}, reason={:?}",
                show(value),
                entry.why
            ),
        )),
        _ => Ok(true),
    }
}

fn unknown(prefix: &str, obj: &Obj, keys: &[&str]) -> Result<(), OmError> {
    let Some(first) = keys.first() else {
        return Ok(());
    };
    Err(refuse(
        &format!("{prefix}{first}"),
        "is stated and nothing here reads it, so what it changes is not known",
        format!(
            "{first}={}, all_such={}",
            show(&obj[*first]),
            keys.join("|")
        ),
    ))
}

/// Refuses a configuration that states a key the description neither read
/// nor may leave alone. Runs after everything else has read `c`.
pub(crate) fn closed(
    c: &Cfg,
    text_type: Option<&str>,
    root_type: Option<&str>,
) -> Result<(), OmError> {
    let types = [text_type, root_type];
    let nested = !std::ptr::eq(c.root, c.text);
    let asked = c.asked.borrow();
    let text_tables: &[&[Unread]] = if nested {
        &[UNREAD]
    } else {
        &[UNREAD, UNREAD_ROOT]
    };
    let mut left = Vec::new();
    for (key, value) in stated(c.text) {
        let read = if ROOT_ONLY.contains(&key) {
            present(c.root, key) == Some(value)
        } else {
            asked.contains(key)
        };
        if !(read || listed(text_tables, types, key, value)?) {
            left.push(key);
        }
    }
    unknown("", c.text, &left)?;

    if nested {
        for (key, value) in stated(c.root) {
            if key == "text_config"
                || ROOT_ONLY.contains(&key)
                || listed(&[UNREAD, UNREAD_ROOT], types, key, value)?
            {
                continue;
            }
            match present(c.text, key) {
                None if !ROOT_MAY_STATE.contains(&key) => left.push(key),
                Some(own) if own != value && key != "model_type" => {
                    return Err(refuse(
                        key,
                        "the root object and text_config state two values",
                        format!("root={}, text_config={}", show(value), show(own)),
                    ))
                }
                _ => {}
            }
        }
        unknown("", c.root, &left)?;
    }
    if let (Some(a), Some(b)) = (
        present(c.root, "quantization"),
        present(c.root, "quantization_config"),
    ) {
        if a != b {
            return Err(refuse(
                "quantization_config",
                "states another value than quantization, a second name of the same fact",
                format!("quantization_config={}, quantization={}", show(b), show(a)),
            ));
        }
    }
    for key in ["rope_parameters", "rope_scaling"] {
        let Some(v) = present(c.text, key) else {
            continue;
        };
        let params = as_object(key, v)?;
        rope_closed(key, params)?;
        // A block keyed by layer type holds neither number itself.
        for number in ["rope_theta", "partial_rotary_factor"] {
            let (inside, beside) = (present(params, number), present(c.text, number));
            if let (Some(a), Some(b)) = (inside, beside) {
                if a.as_f64() != b.as_f64() {
                    return Err(refuse(
                        number,
                        &format!("{key} states another value than the key beside it"),
                        format!("{key}.{number}={a}, {number}={b}"),
                    ));
                }
            }
        }
    }
    Ok(())
}

/// The same for a rotary parameter object, flat or keyed by layer type.
fn rope_closed(name: &str, params: &Obj) -> Result<(), OmError> {
    let keyed = params.contains_key("full_attention") || params.contains_key("sliding_attention");
    let known = |k: &str| {
        if keyed {
            ROPE_LAYER_TYPES.contains(&k)
        } else {
            ROPE_READ.contains(&k) || ROPE_UNREAD.contains(&k)
        }
    };
    let left: Vec<&str> = stated(params)
        .map(|(k, _)| k)
        .filter(|k| !known(k))
        .collect();
    unknown(&format!("{name}."), params, &left)?;
    if keyed {
        for (layer_type, v) in stated(params) {
            let name = format!("{name}.{layer_type}");
            rope_closed(&name, as_object(&name, v)?)?;
        }
    }
    Ok(())
}
