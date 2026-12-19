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
use crate::family::{
    convention_family, weights_defaults, ConventionFamily, NormRole, SanitizeWhen,
    CONVENTIONS_READ_FROM, CONVENTION_FAMILIES, WEIGHTS_FAMILY_TYPES,
};
use crate::safetensors::read_header;
use om_engine_sys::weights::{
    Activation, ConvLayout, GatedDeltaConventions, GatedDeltaGeometry, MoeGeometry, NormOffsets,
    QuantRule, TensorNaming, WeightConventions, WeightsDesc,
};
use om_ir::model::Supplied;
use om_ir::OmError;
use std::path::{Path, PathBuf};

/// The mode rule is one rule, kept with the quantization reader
/// ([`crate::numerics::quant_mode`]); here only whether it is accepted counts.
fn affine(field: &str, obj: &Obj) -> Result<(), OmError> {
    crate::numerics::quant_mode(field, obj).map(|_| ())
}

fn supplied<T>(stated: Option<T>, reference: T) -> Supplied<T> {
    match stated {
        Some(value) => Supplied::stated(value),
        None => Supplied::reference_default(reference),
    }
}

/// One tensor of a checkpoint: its name and its stored shape (from the
/// safetensors header).
pub type TensorShape = (String, Vec<u64>);

fn activation(field: &str, name: &str, family: &ConventionFamily) -> Result<Activation, OmError> {
    match name {
        "silu" => Ok(Activation::Silu),
        other => Err(refuse(
            field,
            "the family's reference uses an activation this runtime has no code for",
            format!("activation={other:?}, read_from={}", family.read_from),
        )),
    }
}

/// The weight conventions of a checkpoint (packet MC-1): what the reference
/// code of its family does to the stored tensors and computes with, formed
/// from the family's cited entry and the tensors' stored shapes. Nothing
/// here is a guess: a checkpoint whose shapes the reference would not read
/// is refused.
fn conventions(
    c: &Cfg<'_>,
    family: &ConventionFamily,
    tensors: &[TensorShape],
    gated_delta: Option<&GatedDeltaGeometry>,
    attn_qk_norm: bool,
) -> Result<WeightConventions, OmError> {
    let ffn_activation = activation("hidden_act", family.ffn_activation, family)?;
    if let Some(stated) = c.str_opt("hidden_act")? {
        if stated != family.ffn_activation {
            return Err(refuse(
                "hidden_act",
                "the configuration names an activation its family's reference does not use \
                 (the reference fixes it in code)",
                format!(
                    "hidden_act={stated:?}, reference={:?}, read_from={}",
                    family.ffn_activation, family.read_from
                ),
            ));
        }
    }
    let conv: Vec<(&String, &Vec<u64>)> = tensors
        .iter()
        .filter(|(name, _)| name.contains("conv1d.weight"))
        .map(|(name, shape)| (name, shape))
        .collect();
    // The reference's own test, per tensor: `v.shape[-1] != 1` means the
    // axes are still to be moved.
    let unsanitized = |shape: &Vec<u64>| shape.last().is_some_and(|&last| last != 1);
    let sanitizes = match family.sanitize {
        SanitizeWhen::AnyConv1dUnsanitized => conv.iter().any(|(_, shape)| unsanitized(shape)),
        // The reference tests the RAW checkpoint key (qwen3_next.py
        // `Model.sanitize`), before any prefix is stripped (R15 finding 1).
        SanitizeWhen::UnstackedExperts => tensors.iter().any(|(name, _)| {
            name.starts_with("model.layers.") && name.ends_with(".mlp.experts.0.up_proj.weight")
        }),
    };
    let gated_delta = match gated_delta {
        None => {
            if let Some((name, _)) = conv.first() {
                return Err(refuse(
                    "tensor_names",
                    "a conv1d tensor in a checkpoint whose configuration states no gated-delta \
                     geometry",
                    format!("tensor={name}"),
                ));
            }
            None
        }
        Some(g) => {
            let Some((first, _)) = conv.first() else {
                return Err(refuse(
                    "tensor_names",
                    "the configuration states gated-delta layers and no conv1d tensor is \
                     present, so the stored conv layout cannot be read",
                    format!("looked_for=*conv1d.weight, tensors={}", tensors.len()),
                ));
            };
            let mut layout = None;
            for (name, shape) in &conv {
                let k = u64::from(g.conv_kernel);
                let this = match shape.as_slice() {
                    [_, kk, 1] if *kk == k => ConvLayout::ChannelKernel,
                    [_, 1, kk] if *kk == k => ConvLayout::ChannelOneKernel,
                    _ => {
                        return Err(refuse(
                            "tensor_shapes",
                            "a conv1d tensor is neither [channels, kernel, 1] nor \
                             [channels, 1, kernel] for the stated kernel",
                            format!("tensor={name}, shape={shape:?}, linear_conv_kernel_dim={k}"),
                        ))
                    }
                };
                match layout {
                    None => layout = Some((this, *name)),
                    Some((seen, seen_name)) if seen != this => {
                        return Err(refuse(
                            "tensor_shapes",
                            "the conv1d tensors are stored in two layouts",
                            format!("{seen_name}={}, {name}={}", seen.name(), this.name()),
                        ))
                    }
                    Some(_) => {}
                }
            }
            let conv_layout = layout.map_or(ConvLayout::ChannelKernel, |(l, _)| l);
            if conv_layout == ConvLayout::ChannelOneKernel && !sanitizes {
                return Err(refuse(
                    "tensor_shapes",
                    "the conv1d tensors are in the unsanitized layout, and the family's \
                     reference would not rewrite them for this checkpoint",
                    format!("tensor={first}, read_from={}", family.read_from),
                ));
            }
            Some(GatedDeltaConventions {
                l2_eps: family.gd_l2_eps,
                conv_activation: activation(
                    "conventions.gd_conv_activation",
                    family.gd_conv_activation,
                    family,
                )?,
                gate_activation: activation(
                    "conventions.gd_gate_activation",
                    family.gd_gate_activation,
                    family,
                )?,
                conv_layout,
            })
        }
    };
    let mut norm_offsets = NormOffsets::default();
    if sanitizes {
        for role in family.zero_centred {
            match role {
                NormRole::Input => norm_offsets.input = 1.0,
                NormRole::PostAttention => norm_offsets.post_attention = 1.0,
                NormRole::Final => norm_offsets.final_norm = 1.0,
                NormRole::Q if attn_qk_norm => norm_offsets.q = 1.0,
                NormRole::K if attn_qk_norm => norm_offsets.k = 1.0,
                NormRole::Q | NormRole::K => {}
            }
        }
    }
    Ok(WeightConventions {
        ffn_activation,
        norm_offsets,
        gated_delta,
        source: format!(
            "{CONVENTIONS_READ_FROM}; {}; reference sanitize applies: {sanitizes}",
            family.read_from
        ),
    })
}

/// Build the weights descriptor from `config.json` text, the checkpoint's
/// tensors (names and stored shapes) and its weight-file paths. No file is
/// read.
pub fn weights_from_config(
    config_json: &str,
    tensors: &[TensorShape],
    shards: Vec<PathBuf>,
) -> Result<WeightsDesc, OmError> {
    let tensor_names: Vec<String> = tensors.iter().map(|(name, _)| name.clone()).collect();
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

    let family = convention_family(model_type, root_type).map_err(|why| {
        refuse(
            "model_type",
            why,
            format!(
                "text_config.model_type={model_type:?}, model_type={root_type:?}, roots={:?}",
                CONVENTION_FAMILIES
                    .iter()
                    .flat_map(|f| f.model_types.iter().map(|(r, t)| format!("{r}/{t}")))
                    .collect::<Vec<_>>()
            ),
        )
    })?;
    let attn_qk_norm = Supplied::reference_default(defaults.attn_qk_norm);
    let conventions = conventions(
        &c,
        family,
        tensors,
        gated_delta.as_ref(),
        attn_qk_norm.value,
    )?;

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
        attn_qk_norm,
        moe,
        gated_delta,
        tie_embeddings: supplied(c.bool_opt("tie_word_embeddings")?, defaults.tie_embeddings),
        conventions,
    })
}

/// Read `config.json` and the tensors of a checkpoint directory and build the
/// weights descriptor. The shard list comes from
/// `model.safetensors.index.json` when it exists, else from the directory;
/// the tensor names and stored shapes always come from the shards' headers
/// (packet MC-1: the weight conventions are read from the shapes), and an
/// index that names a tensor its shard does not hold, or misses one a shard
/// holds, is refused.
/// Refuse weight conventions that are not the ones the checkpoint folder
/// states (packet MC-1). The folder is read again through
/// [`discover_weights`]; the first convention that differs is named with
/// both values. A descriptor edited after discovery (an offset planted on one
/// norm role, MC-1-M1 step 3) stops here, before any weight is loaded.
pub fn check_conventions(dir: &Path, handed: &WeightConventions) -> Result<(), OmError> {
    let stated = discover_weights(dir)?;
    match handed.first_difference(&stated.conventions) {
        None => Ok(()),
        Some((field, handed, found)) => Err(refuse(
            "conventions",
            "the weight conventions handed over are not the ones the checkpoint states",
            format!(
                "convention={field}, handed={handed}, checkpoint={found}, dir={}",
                dir.display()
            ),
        )),
    }
}

pub fn discover_weights(dir: &Path) -> Result<WeightsDesc, OmError> {
    let (_, config) = read_text(&dir.join("config.json"))?;
    let index_path = dir.join("model.safetensors.index.json");
    let (index, files): (Option<Vec<(String, String)>>, Vec<String>) = if index_path.is_file() {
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
        let mut entries = Vec::with_capacity(map.len());
        for (tensor, file) in map {
            let file = as_str(&format!("index.weight_map[{tensor:?}]"), file)?.to_string();
            entries.push((tensor.clone(), file));
        }
        let mut files: Vec<String> = entries.iter().map(|(_, f)| f.clone()).collect();
        files.sort();
        files.dedup();
        (Some(entries), files)
    } else {
        let files: Vec<String> = weight_files(dir)?
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        (None, files)
    };
    let mut shards = Vec::with_capacity(files.len());
    let mut tensors: Vec<TensorShape> = Vec::new();
    let mut held: Vec<(String, String)> = Vec::new();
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
        for t in read_header(&path)?.tensors {
            held.push((t.name.clone(), file.clone()));
            tensors.push((t.name, t.shape));
        }
        shards.push(path);
    }
    if let Some(mut index) = index {
        index.sort();
        held.sort();
        if index != held {
            let named = index.iter().find(|e| held.binary_search(e).is_err());
            let unnamed = held.iter().find(|e| index.binary_search(e).is_err());
            return Err(refuse(
                "index.weight_map",
                "the index and the shard headers disagree on which tensor is in which file",
                format!(
                    "path={}, indexed_not_held={:?}, held_not_indexed={:?}",
                    index_path.display(),
                    named,
                    unnamed
                ),
            ));
        }
    }
    weights_from_config(&config, &tensors, shards)
}
