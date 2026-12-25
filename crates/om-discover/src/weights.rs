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

use crate::cfg::{as_str, not_stated, parse, present, refuse, show, Cfg};
use crate::checkpoint::Checkpoint;
use crate::family::{
    convention_family, numeric_family, weights_defaults, ConventionFamily, NormRole, SanitizeWhen,
    CONVENTIONS_READ_FROM, CONVENTION_FAMILIES, WEIGHTS_FAMILY_TYPES,
};
use crate::numerics::{norm_eps, read_quantization, ModuleQuant};
use om_engine_ir::model::Supplied;
use om_engine_sys::weights::{
    Activation, ConvLayout, GatedDeltaConventions, GatedDeltaGeometry, MoeGeometry, NormOffsets,
    QuantRule, TensorNaming, WeightConventions, WeightsDesc,
};
use om_ir::OmError;
use std::path::PathBuf;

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
    tensors: &[(&str, &[u64])],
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
    let conv: Vec<(&str, &[u64])> = tensors
        .iter()
        .filter(|(name, _)| name.contains("conv1d.weight"))
        .copied()
        .collect();
    // The reference's own test, per tensor: `v.shape[-1] != 1` means the
    // axes are still to be moved.
    let unsanitized = |shape: &[u64]| shape.last().is_some_and(|&last| last != 1);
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
                let this = match *shape {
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
    let tensors: Vec<(&str, &[u64])> = tensors.iter().map(|(n, s)| (&**n, &**s)).collect();
    descriptor(&Cfg::of(&parse("config", config_json)?)?, &tensors, shards)
}

fn descriptor(
    c: &Cfg,
    tensors: &[(&str, &[u64])],
    shards: Vec<PathBuf>,
) -> Result<WeightsDesc, OmError> {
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
    let named = |start: &str| tensors.iter().any(|(n, _)| n.starts_with(start));
    let prefix = if named("language_model.model.") {
        "language_model."
    } else if named("model.layers.") {
        ""
    } else if let Some((name, _)) = tensors
        .iter()
        .find(|(n, _)| n.starts_with("model.language_model."))
    {
        // The executor forms every name as `<prefix>model.layers.<i>.` and
        // `<prefix>lm_head` (`rt_mlx_model_executor.cpp`), and no prefix makes
        // those from `model.language_model.layers.<i>.`.
        return Err(refuse(
            "tensor_names",
            "the names follow the original Hugging Face naming \"model.language_model.\", which \
             the engine cannot form; a conversion by mlx_lm renames them",
            format!("tensor={name:?}, readable=language_model.model.|model.layers."),
        ));
    } else {
        return Err(refuse(
            "tensor_names",
            "the names follow neither \"language_model.model.\" nor \"model.layers.\"",
            format!(
                "names={}, first={:?}",
                tensors.len(),
                tensors.first().map_or("", |(name, _)| name)
            ),
        ));
    };
    let probe = format!("{prefix}model.layers.0.input_layernorm.weight");
    if !tensors.iter().any(|(name, _)| *name == probe) {
        return Err(refuse(
            "tensor_names",
            "the tensor every checkpoint of this naming has is missing",
            format!("looked_for={probe}, names={}", tensors.len()),
        ));
    }
    if shards.is_empty() {
        return Err(refuse("shards", "no .safetensors shards", "shards=0"));
    }

    let Some(q) = read_quantization(c)? else {
        return Err(refuse(
            "quantization",
            "unquantized checkpoints are not readable: this slice needs affine-quantized linears",
            "looked_for=quantization|quantization_config, looked_in=root",
        ));
    };
    // A module stated as not quantized has no rule. The executor asks every
    // matrix it reads for its scales and refuses one without, by name.
    let quant_rules = q
        .modules
        .iter()
        .filter_map(|(module, m)| match *m {
            ModuleQuant::Unquantized => None,
            ModuleQuant::Format { bits, group_size } => Some(QuantRule {
                module: module.clone(),
                group_size,
                bits,
            }),
        })
        .collect();

    let defaults = weights_defaults(model_type, root_type);
    let norm_eps = norm_eps(c, numeric_family(model_type, root_type))?
        .ok_or_else(|| not_stated("rms_norm_eps"))?;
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
    let conventions = conventions(c, family, tensors, gated_delta.as_ref(), attn_qk_norm.value)?;

    Ok(WeightsDesc {
        naming: TensorNaming::SafetensorsV1,
        shards,
        prefix: prefix.to_string(),
        quant_group_size: q.group_size,
        quant_bits: q.bits,
        quant_rules,
        norm_eps: Supplied {
            value: norm_eps.value.value(),
            origin: norm_eps.origin,
        },
        attn_output_gate: supplied(c.bool_opt("attn_output_gate")?, defaults.attn_output_gate),
        attn_qk_norm,
        moe,
        gated_delta,
        tie_embeddings: supplied(c.bool_opt("tie_word_embeddings")?, defaults.tie_embeddings),
        conventions,
    })
}

impl Checkpoint {
    /// The weights descriptor of this checkpoint, from the same reading as
    /// the rest of it. Refused where the files hold nothing the engine can
    /// load: no weight file, no quantization, a family with no known naming.
    pub fn weights(&self) -> Result<WeightsDesc, OmError> {
        let tensors: Vec<(&str, &[u64])> = self
            .shards
            .iter()
            .flat_map(|s| s.header.tensors.iter().map(|t| (&*t.name, &*t.shape)))
            .collect();
        let shards = self.shards.iter().map(|s| self.dir.join(&s.name)).collect();
        descriptor(&Cfg::of(&self.config)?, &tensors, shards)
    }
}
