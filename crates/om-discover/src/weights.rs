//! The weights descriptor of a checkpoint, from its configuration, its
//! tensor names and its weight files.
//!
//! Provenance: rebuilt from `weights_from_config` and `discover_weights` in
//! `sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`,
//! `src/rt/discover.rs`; intake record IR-A-ADAPT-01 (ONE_MIND.md §4.6).
//! The order of the checks is the source's.
//!
//! What changed from the source (audit findings D10, D12, D14): a value of
//! the wrong type is refused instead of read as absent; a checkpoint that
//! states experts must state how many are chosen per token, and one that
//! states any gated-delta value must state all five (the source wrote zero);
//! every value the configuration did not state carries that fact; a
//! directory read error is reported instead of dropped.

use crate::cfg::{as_object, as_str, as_u32, parse, present, refuse, show, Cfg, Obj};
use crate::checkpoint::{read_text, weight_files};
use crate::family::{weights_defaults, WEIGHTS_FAMILY_TYPES};
use crate::safetensors::read_header;
use om_engine_sys::weights::{
    GatedDeltaGeometry, MoeGeometry, QuantRule, TensorNaming, WeightsDesc,
};
use om_ir::model::Supplied;
use om_ir::OmError;
use std::path::{Path, PathBuf};

fn affine(field: &str, obj: &Obj) -> Result<(), OmError> {
    match present(obj, "mode") {
        None => Ok(()),
        Some(v) => match as_str(&format!("{field}.mode"), v)? {
            "affine" => Ok(()),
            other => Err(refuse(
                &format!("{field}.mode"),
                "a quantization mode this build cannot read",
                format!("mode={other:?}, known=affine"),
            )),
        },
    }
}

fn supplied<T>(stated: Option<T>, reference: T) -> Supplied<T> {
    match stated {
        Some(value) => Supplied::stated(value),
        None => Supplied::reference_default(reference),
    }
}

/// Build the weights descriptor from `config.json` text, the checkpoint's
/// tensor names and its weight-file paths. No file is read.
pub fn weights_from_config(
    config_json: &str,
    tensor_names: &[String],
    shards: Vec<PathBuf>,
) -> Result<WeightsDesc, OmError> {
    let root = parse(config_json)?;
    let c = Cfg::of(&root)?;
    let model_type = c.str_opt("model_type")?;
    let root_type = present(c.root, "model_type")
        .map(|v| as_str("model_type", v))
        .transpose()?;
    let known = |t: Option<&str>| t.is_some_and(|t| WEIGHTS_FAMILY_TYPES.contains(&t));
    let stated = |t: Option<&str>| t.map_or("not stated".to_string(), |t| format!("{t:?}"));
    if !known(model_type) && !known(root_type) {
        return Err(refuse(
            "model_type",
            "no real-weight tensor naming is known for this family",
            format!(
                "text_config.model_type={}, model_type={}, known={}",
                stated(model_type),
                stated(root_type),
                WEIGHTS_FAMILY_TYPES.join("|")
            ),
        ));
    }
    if let Some(step) = c.u32_opt("decoder_sparse_step")? {
        if step != 1 {
            return Err(refuse(
                "decoder_sparse_step",
                "dense layers between mixture-of-experts layers are not readable",
                format!("decoder_sparse_step={step}"),
            ));
        }
    }
    if let Some(v) = c.get("mlp_only_layers") {
        if !crate::cfg::as_array("mlp_only_layers", v)?.is_empty() {
            return Err(refuse(
                "mlp_only_layers",
                "dense layers between mixture-of-experts layers are not readable",
                format!("mlp_only_layers={}", show(v)),
            ));
        }
    }
    let prefix = if tensor_names
        .iter()
        .any(|n| n.starts_with("language_model.model."))
    {
        "language_model."
    } else if tensor_names.iter().any(|n| n.starts_with("model.layers.")) {
        ""
    } else {
        return Err(refuse(
            "tensor_names",
            "the names follow neither \"language_model.model.\" nor \"model.layers.\"",
            format!(
                "names={}, first={:?}",
                tensor_names.len(),
                tensor_names.first().map_or("", String::as_str)
            ),
        ));
    };
    let probe = format!("{prefix}model.layers.0.input_layernorm.weight");
    if !tensor_names.contains(&probe) {
        return Err(refuse(
            "tensor_names",
            "the tensor every checkpoint of this naming has is missing",
            format!("looked_for={probe}, names={}", tensor_names.len()),
        ));
    }
    if shards.is_empty() {
        return Err(refuse("shards", "no .safetensors shards", "shards=0"));
    }

    let (q_key, q_value) =
        match present(c.root, "quantization") {
            Some(v) => ("quantization", v),
            None => match present(c.root, "quantization_config") {
                Some(v) => ("quantization_config", v),
                None => return Err(refuse(
                    "quantization",
                    "unquantized checkpoints are not readable: this slice needs affine-quantized \
                     linears",
                    "looked_for=quantization|quantization_config, looked_in=root",
                )),
            },
        };
    let q = as_object(q_key, q_value)?;
    affine(q_key, q)?;
    let required = |key: &str| -> Result<u32, OmError> {
        let field = format!("{q_key}.{key}");
        match present(q, key) {
            Some(v) => as_u32(&field, v),
            None => Err(refuse(
                &field,
                "required, and the configuration does not state it",
                format!("looked_in={q_key}"),
            )),
        }
    };
    let group_size = required("group_size")?;
    let bits = required("bits")?;
    let mut quant_rules = Vec::new();
    for (module, v) in q {
        let Some(rule) = v.as_object() else {
            continue;
        };
        let field = format!("{q_key}[{module:?}]");
        affine(&field, rule)?;
        let own = |key: &str, default: u32| -> Result<u32, OmError> {
            present(rule, key).map_or(Ok(default), |v| as_u32(&format!("{field}.{key}"), v))
        };
        quant_rules.push(QuantRule {
            module: module.clone(),
            group_size: own("group_size", group_size)?,
            bits: own("bits", bits)?,
        });
    }
    quant_rules.sort_by(|a, b| a.module.cmp(&b.module));

    let defaults = weights_defaults(model_type, root_type);
    let moe = match c.u32_opt("num_experts")? {
        Some(experts) if experts > 0 => {
            let Some(top_k) = c.u32_opt("num_experts_per_tok")? else {
                return Err(refuse(
                    "num_experts_per_tok",
                    "the checkpoint states experts and not how many are chosen per token",
                    format!("num_experts={experts}"),
                ));
            };
            Some(MoeGeometry {
                experts,
                top_k,
                intermediate: c.u32_opt("moe_intermediate_size")?,
                shared_intermediate: c.u32_opt("shared_expert_intermediate_size")?,
                norm_topk_prob: supplied(c.bool_opt("norm_topk_prob")?, defaults.norm_topk_prob),
            })
        }
        _ => None,
    };
    const GATED_DELTA_KEYS: [&str; 5] = [
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
    ];
    let mut stated = [None; 5];
    for (slot, key) in stated.iter_mut().zip(GATED_DELTA_KEYS) {
        *slot = c.u32_opt(key)?;
    }
    let gated_delta = if stated.iter().all(Option::is_none) {
        None
    } else {
        let mut values = [0u32; 5];
        for ((value, slot), key) in values.iter_mut().zip(stated).zip(GATED_DELTA_KEYS) {
            *value = slot.ok_or_else(|| {
                let present: Vec<&str> = GATED_DELTA_KEYS
                    .iter()
                    .zip(stated)
                    .filter_map(|(k, s)| s.map(|_| *k))
                    .collect();
                refuse(
                    key,
                    "the checkpoint states part of the gated-delta geometry and not this value",
                    format!("stated={}", present.join("|")),
                )
            })?;
        }
        Some(GatedDeltaGeometry {
            key_heads: values[0],
            value_heads: values[1],
            key_dim: values[2],
            value_dim: values[3],
            conv_kernel: values[4],
        })
    };

    Ok(WeightsDesc {
        naming: TensorNaming::SafetensorsV1,
        shards,
        prefix: prefix.to_string(),
        quant_group_size: group_size,
        quant_bits: bits,
        quant_rules,
        norm_eps: supplied(
            c.f64_opt("rms_norm_eps")?.map(|eps| eps as f32),
            defaults.norm_eps,
        ),
        attn_output_gate: supplied(c.bool_opt("attn_output_gate")?, defaults.attn_output_gate),
        attn_qk_norm: Supplied::reference_default(defaults.attn_qk_norm),
        moe,
        gated_delta,
        tie_embeddings: supplied(c.bool_opt("tie_word_embeddings")?, defaults.tie_embeddings),
    })
}

/// Read `config.json` and the tensor names of a checkpoint directory (from
/// `model.safetensors.index.json` when it exists, else from every weight
/// file's header) and build the weights descriptor.
pub fn discover_weights(dir: &Path) -> Result<WeightsDesc, OmError> {
    let (_, config) = read_text(&dir.join("config.json"))?;
    let index_path = dir.join("model.safetensors.index.json");
    let (names, files): (Vec<String>, Vec<String>) = if index_path.is_file() {
        let (_, text) = read_text(&index_path)?;
        let index = serde_json::from_str::<serde_json::Value>(&text).map_err(|e| {
            refuse(
                "index",
                "not valid JSON",
                format!("path={}, error=\"{e}\"", index_path.display()),
            )
        })?;
        let map = index
            .as_object()
            .and_then(|o| present(o, "weight_map"))
            .ok_or_else(|| {
                refuse(
                    "index.weight_map",
                    "required, and the index does not state it",
                    format!("path={}", index_path.display()),
                )
            })?;
        let map = as_object("index.weight_map", map)?;
        let mut files = Vec::with_capacity(map.len());
        for (tensor, file) in map {
            files.push(as_str(&format!("index.weight_map[{tensor:?}]"), file)?.to_string());
        }
        files.sort();
        files.dedup();
        (map.keys().cloned().collect(), files)
    } else {
        let files: Vec<String> = weight_files(dir)?
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        let mut names = Vec::new();
        for file in &files {
            names.extend(
                read_header(&dir.join(file))?
                    .tensors
                    .into_iter()
                    .map(|t| t.name),
            );
        }
        (names, files)
    };
    let mut shards = Vec::with_capacity(files.len());
    for file in files {
        if file.contains('/') || file.contains("..") {
            return Err(refuse(
                "index.weight_map",
                "a weight file's name leaves the checkpoint directory",
                format!("file={file:?}"),
            ));
        }
        let path = dir.join(&file);
        if !path.is_file() {
            return Err(refuse(
                "index.weight_map",
                "a weight file the index names is missing",
                format!("path={}", path.display()),
            ));
        }
        shards.push(path);
    }
    weights_from_config(&config, &names, shards)
}
