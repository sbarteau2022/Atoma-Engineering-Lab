//! The closed list of configuration keys: every key a configuration states
//! is read by this crate, or is in [`NOTES`], [`UNREAD`] or [`UNREAD_ROOT`]
//! with the reason why its value may be left alone. Any other key is refused by name.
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
//! mistral, qwen2, qwen3, qwen3_moe, qwen3_next, qwen3_5 and qwen3_5_moe. For
//! another type a row for every type says what the key means in those; the
//! description marks such a model as unlisted ([`FamilyNote`]), and no engine
//! here loads it.
//!
//! [`foreign`] and [`foreign_layers`] are the other direction: a key this reader reads for one family
//! and that the reference of the family named does not read.
//!
//! [`FamilyNote`]: crate::FamilyNote
//!
//! Provenance: written in this repository (packets DIS-2 and DIS-13 to DIS-15,
//! `evidence/crate-audit/om-discover/PREREG-FIX.txt`).

use crate::cfg::{as_object, present, refuse, show, Cfg, Obj};
use crate::family::WEIGHTS_FAMILY_TYPES;
use crate::towers::TOWER_KEYS;
use om_engine_ir::model::{Attention, LayerDescription, Mixer, Position, Span};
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
    Zero,
    One,
    Text(&'static str),
}

impl Only {
    fn is(self, v: &Value) -> bool {
        match self {
            Only::True => v.as_bool() == Some(true),
            Only::False => v.as_bool() == Some(false),
            Only::Zero => v.as_f64() == Some(0.0),
            Only::One => v.as_f64() == Some(1.0),
            Only::Text(t) => v.as_str() == Some(t),
        }
    }
}

const ANY: &[&str] = &[];

/// Keys about the file, its training or its caller: they may stand anywhere.
#[rustfmt::skip] // one group a row, so the table reads as a table
const NOTES: &[Unread] = &[
    Unread { keys: &["_name_or_path", "transformers_version", "transformers.js_config", "unsloth_fixed", "unsloth_version",
        "is_llama_config", "model_name", "library_name", "mlx-sanitized", "_attn_implementation_autoset"],
        model_types: ANY, only: None, why: "a note on where the file comes from; no reference model reads it" },
    Unread { keys: &["attention_dropout", "initializer_range", "router_aux_loss_coef"],
        model_types: ANY, only: None, why: "training only" },
    Unread { keys: &["bos_token_id", "eos_token_id", "pad_token_id", "use_cache", "output_router_logits"],
        model_types: ANY, only: None, why: "what a caller feeds, stops at, keeps or is handed; not how a token is computed" },
    Unread { keys: &["do_sample", "temperature", "top_k", "top_p", "generation_config"],
        model_types: ANY, only: None, why: "how a caller picks a token; a request here states its own" },
    Unread { keys: &["is_decoder"],
        model_types: ANY, only: None, why: "false is the reference's default for a causal decoder too; the architecture's name says which it is" },
];

#[rustfmt::skip]
const UNREAD: &[Unread] = &[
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
        model_types: &["qwen3_moe"], only: Some(Only::Zero), why: "the family has no shared expert" },
    Unread { keys: &["qkv_bias", "use_grouped_mm"],
        model_types: &["qwen3", "qwen3_moe"], only: Some(Only::False), why: "no reference reads it; true would claim biases, or another product" },
    Unread { keys: &["use_qk_norm"],
        model_types: &["qwen3", "qwen3_moe"], only: Some(Only::True), why: "no reference reads it: the family always normalizes both" },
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

/// The types with one kind of attention, rotated over the whole head.
const PLAIN: &[&str] = &["llama", "mistral", "qwen2", "qwen3", "qwen3_moe"];
/// Of those, the ones that slide only when `use_sliding_window` is true, which
/// is false when it is not stated (`configuration_qwen3.py`, `__post_init__`).
const SLIDE_BY_SWITCH: &[&str] = &["qwen2", "qwen3", "qwen3_moe"];
/// The ones whose window, once in force, is every layer's whatever
/// `layer_types` says (`modeling_mistral.py` line 355, `modeling_qwen3_moe.py`
/// line 473). mlx-lm goes by `layer_types` for mistral.
const SLIDE_WHOLE: &[&str] = &["mistral", "qwen3_moe"];

/// Keys this reader reads and the reference of these types does not.
#[rustfmt::skip]
const FOREIGN: &[(&[&str], &[&str])] = &[
    // `rope_traditional`: only mlx-lm's llama and qwen2 read it; transformers rotates one way.
    (PLAIN, &["global_head_dim", "num_kv_shared_layers", "no_rope_layers", "layer_rope_theta", "hybrid_override_pattern",
        "layers_block_type", "full_attention_interval", "n_routed_experts", "rope_traditional", "final_logit_softcapping"]),
    (&["llama", "mistral", "qwen2", "qwen3"], &["num_experts", "num_local_experts", "num_experts_per_tok", "mlp_only_layers"]),
    (WEIGHTS_FAMILY_TYPES, &["global_head_dim", "num_kv_shared_layers", "no_rope_layers", "layer_rope_theta",
        "hybrid_override_pattern", "layers_block_type", "n_routed_experts", "num_local_experts", "rope_traditional"]),
    // Every layer has experts (`modeling_qwen3_5_moe.py` line 1046).
    (&["qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"], &["mlp_only_layers"]),
];

fn named_in(named: [Option<&str>; 2], types: &[&str]) -> bool {
    named.iter().flatten().any(|t| types.contains(t))
}

/// Refuses a key that this reader would apply and that the named family's
/// reference does not read. Zero, false and an empty list ask for nothing.
/// `named` is the model type of the text configuration, then the root's.
pub(crate) fn foreign(c: &Cfg, named: [Option<&str>; 2]) -> Result<(), OmError> {
    let nothing = |v: &Value| {
        v.as_f64() == Some(0.0)
            || v == &Value::Bool(false)
            || v.as_array().is_some_and(Vec::is_empty)
    };
    for (types, keys) in FOREIGN {
        for key in keys.iter().filter(|_| named_in(named, types)) {
            if let Some(v) = c.get(key).filter(|v| !nothing(v)) {
                return Err(refuse(
                    key,
                    "belongs to another family: the reference code of this one does not read it",
                    format!("{key}={}, model_type={}", show(v), named[0].unwrap_or("")),
                ));
            }
        }
    }
    Ok(())
}

/// The same for what the layers came out as: kinds of layer the family has
/// not, a rotated part of the head, a window that holds elsewhere.
pub(crate) fn foreign_layers(
    c: &Cfg,
    named: [Option<&str>; 2],
    layers: &[LayerDescription],
) -> Result<(), OmError> {
    let is = |types: &[&str]| named_in(named, types);
    let named = named[0].unwrap_or("");
    let other = layers
        .iter()
        .position(|l| !matches!(l.mixer, Mixer::Attention(_)));
    if let Some(layer) = other.filter(|_| is(PLAIN)) {
        return Err(refuse(
            "layer_types",
            "belongs to another family: every layer of this one is attention",
            format!("layer={layer}, model_type={named}"),
        ));
    }
    let attentions = || {
        layers.iter().filter_map(|l| match &l.mixer {
            Mixer::Attention(a) => Some(a),
            _ => None,
        })
    };
    let part = attentions().find_map(|a| match a.position {
        Position::Rope { fraction, .. } if fraction != 1.0 => Some(fraction),
        _ => None,
    });
    if let Some(fraction) = part.filter(|_| is(PLAIN)) {
        return Err(refuse(
            "partial_rotary_factor",
            "belongs to another family: the reference code of this one rotates the whole head",
            format!("partial_rotary_factor={fraction}, model_type={named}"),
        ));
    }
    let slides = |a: &Attention| matches!(a.span, Span::Sliding { .. });
    let on = c.bool_opt("use_sliding_window")? == Some(true);
    let window = c.u32_opt("sliding_window")?;
    let wrong = if attentions().any(slides) {
        if is(&["llama"]) || is(WEIGHTS_FAMILY_TYPES) {
            Some("the layer pattern has sliding layers, and transformers has none in this family")
        } else if is(SLIDE_BY_SWITCH) && !on {
            Some(
                "the layer pattern has sliding layers and use_sliding_window is not stated as true",
            )
        } else {
            None
        }
    } else {
        None
    };
    // The reference asks whether the window is stated, not whether it is zero.
    let in_force = window.is_some() && (on || !is(SLIDE_BY_SWITCH));
    let wrong = wrong.or_else(|| {
        (is(SLIDE_WHOLE) && in_force && !attentions().all(slides)).then_some(
            "the layer pattern has full-attention layers, and transformers slides every layer of \
             this family",
        )
    });
    wrong.map_or(Ok(()), |what| {
        Err(refuse(
            "sliding_window",
            what,
            format!("sliding_window={window:?}, model_type={named}"),
        ))
    })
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
        &[NOTES, UNREAD]
    } else {
        &[NOTES, UNREAD, UNREAD_ROOT]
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
                || listed(&[NOTES, UNREAD_ROOT], types, key, value)?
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
        // A block keyed by layer type holds neither number itself; one that
        // stands beside it has to be the base of one of its layer types.
        let bases = || {
            params
                .values()
                .filter_map(|v| v.as_object()?.get("rope_theta"))
        };
        if let Some(beside) = present(c.text, "rope_theta") {
            if bases().next().is_some() && !bases().any(|b| b.as_f64() == beside.as_f64()) {
                return Err(refuse(
                    "rope_theta",
                    &format!("no layer type of {key} states the value of the key beside it"),
                    format!("rope_theta={beside}"),
                ));
            }
        }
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
