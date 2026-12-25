//! The model-level numeric facts: normalisation epsilon, logit soft cap,
//! tied embeddings, rotary scaling, experts per token, and the weight format
//! (hole `H-DISCOVER-01`; ONE_MIND.md §3.4.5, item 2).
//!
//! Provenance: ours. The source (`src/rt/discover.rs @ e2ef7dc524`) read
//! `rms_norm_eps` and `tie_word_embeddings` for its weights descriptor only,
//! with silent defaults; nothing else here has a source.
//!
//! Every fact has exactly one of four origins, and a fact with none is
//! `Unknown`, which an identity refuses naming the file and key:
//!
//! 1. **Stated**: the configuration has the key. A key of the wrong type or
//!    outside its domain is refused (`discover.<key>: ...`).
//! 2. **A named family rule** ([`crate::family::NUMERIC_FAMILIES`]): the key
//!    is absent, the family is in the table, and the table cites the upstream
//!    class attribute whose default applies. Recorded as a `Convention` in
//!    the description. A family not in the table has no rule: its absent
//!    keys are `Unknown`.
//! 3. **The weight files' headers**, for what only they give: the scale and
//!    bias element types of a quantized checkpoint, the element type of an
//!    unquantized one, and whether the output head is a tensor of its own
//!    (`tie_word_embeddings`, when the configuration does not state it).
//!    Without a weight file these are `Unknown`.
//! 4. **The format itself**: an absent quantization `mode` is `affine`.
//!
//! Rule F32-1 (`om_engine_ir::model::F32Bits`) turns every float into its record
//! value.

use crate::cfg::{as_object, as_u32, f32_bits, present, refuse, show, Cfg, Obj};
use crate::family::{
    numeric_family, NumericFamily, SoftcapDefault, SoftcapRule, QUANTIZATION_DEFAULT_MODE,
};
use crate::safetensors::Tensor;
use om_engine_ir::fact::Fact;
use om_engine_ir::model::{
    Convention, Dtype, ExpertGeometry, F32Bits, LogitSoftcap, ModelDescription, ModelNumerics,
    Origin, RopeScaling, Supplied, WeightFormat,
};
use om_ir::OmError;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

/// The scheme of the digest of the modules that state their own
/// quantization, written out in [`overrides_digest`].
pub const QUANT_OVERRIDES_SCHEME: &str = "om-quant-overrides-v1";

/// The rotary variants this build can represent: every one is "no scaling
/// extension". A variant that scales (`linear`, `yarn`, `llama3`, `longrope`,
/// `dynamic`) is not on the list, and a configuration that states one is
/// refused wherever it appears, even where no attention layer would read it.
const UNSCALED_ROPE: &[&str] = &["default", "mrope", "proportional"];

/// What the configuration says about quantization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Quantization {
    /// `quantization` or `quantization_config`.
    pub key: &'static str,
    pub bits: u32,
    pub group_size: u32,
    /// No `mode` was stated and the format's own default was taken.
    pub mode_defaulted: bool,
    /// Every module the block names, with what it says about it.
    pub modules: BTreeMap<String, ModuleQuant>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ModuleQuant {
    /// `false`: the module is not quantized.
    Unquantized,
    /// `true` (the block's format) or an object (its own bits or group).
    Format { bits: u32, group_size: u32 },
}

pub(crate) struct ConfigNumerics {
    pub numerics: ModelNumerics,
    pub experts: Fact<ExpertGeometry>,
    pub conventions: Vec<Convention>,
    pub quantization: Option<Quantization>,
}

/// The mode of a quantization block or of one module's entry. Absent is the
/// format's default (returned as `true`: it was defaulted); any value but
/// `affine` is refused, naming the field.
fn quant_mode(field: &str, obj: &Obj) -> Result<bool, OmError> {
    match present(obj, "mode") {
        None => Ok(true),
        Some(v) => match crate::cfg::as_str(&format!("{field}.mode"), v)? {
            QUANTIZATION_DEFAULT_MODE => Ok(false),
            other => Err(refuse(
                &format!("{field}.mode"),
                "a quantization mode this build cannot read",
                format!("mode={other:?}, known=affine"),
            )),
        },
    }
}

fn required(q_key: &str, q: &Obj, key: &str) -> Result<u32, OmError> {
    let field = format!("{q_key}.{key}");
    match present(q, key) {
        Some(v) => as_u32(&field, v),
        None => Err(refuse(
            &field,
            "required, and the configuration does not state it",
            format!("looked_in={q_key}"),
        )),
    }
}

/// The quantization block of a configuration, strictly: every key is read or
/// refused by name.
pub(crate) fn read_quantization(c: &Cfg) -> Result<Option<Quantization>, OmError> {
    let (key, value) = match present(c.root, "quantization") {
        Some(v) => ("quantization", v),
        None => match present(c.root, "quantization_config") {
            Some(v) => ("quantization_config", v),
            None => return Ok(None),
        },
    };
    let q = as_object(key, value)?;
    if let Some(method) = present(q, "quant_method") {
        return Err(refuse(
            &format!("{key}.quant_method"),
            "a quantization method other than the affine blocks of mlx-lm is not readable",
            format!("quant_method={}", show(method)),
        ));
    }
    let mode_defaulted = quant_mode(key, q)?;
    let bits = required(key, q, "bits")?;
    let group_size = required(key, q, "group_size")?;
    let mut modules = BTreeMap::new();
    for (module, v) in q {
        if ["bits", "group_size", "mode"].contains(&module.as_str()) {
            continue;
        }
        let field = format!("{key}[{module:?}]");
        let entry = match v {
            Value::Bool(false) => ModuleQuant::Unquantized,
            Value::Bool(true) => ModuleQuant::Format { bits, group_size },
            Value::Object(rule) => {
                for k in rule.keys() {
                    if !["bits", "group_size", "mode"].contains(&k.as_str()) {
                        return Err(refuse(
                            &format!("{field}.{k}"),
                            "a quantization key this build cannot read",
                            format!("{k}={}", show(&rule[k])),
                        ));
                    }
                }
                quant_mode(&field, rule)?;
                let own = |k: &str, default: u32| -> Result<u32, OmError> {
                    present(rule, k).map_or(Ok(default), |v| as_u32(&format!("{field}.{k}"), v))
                };
                ModuleQuant::Format {
                    bits: own("bits", bits)?,
                    group_size: own("group_size", group_size)?,
                }
            }
            other => {
                return Err(refuse(
                    &field,
                    "must be an object, true or false",
                    format!("got={}", show(other)),
                ))
            }
        };
        modules.insert(module.clone(), entry);
    }
    Ok(Some(Quantization {
        key,
        bits,
        group_size,
        mode_defaulted,
        modules,
    }))
}

/// Every rotary parameter object the configuration holds, flat or keyed by
/// layer type, with the name it was found under.
fn rope_objects<'a>(c: &Cfg<'a>) -> Result<Vec<(String, &'a Obj)>, OmError> {
    let mut out = Vec::new();
    for key in ["rope_parameters", "rope_scaling"] {
        let Some(v) = c.get(key) else { continue };
        let params = as_object(key, v)?;
        let keyed =
            params.contains_key("full_attention") || params.contains_key("sliding_attention");
        if keyed {
            for (layer_type, v) in params {
                if v.is_null() {
                    continue;
                }
                let name = format!("{key}.{layer_type}");
                out.push((name.clone(), as_object(&name, v)?));
            }
        } else {
            out.push((key.to_string(), params));
        }
    }
    Ok(out)
}

/// `rope_scaling` is `None` exactly when no rotary parameter object states
/// a scaling variant.
fn rope_scaling(c: &Cfg) -> Result<Fact<RopeScaling>, OmError> {
    for (name, obj) in rope_objects(c)? {
        for key in ["rope_type", "type"] {
            if let Some(v) = present(obj, key) {
                let t = crate::cfg::as_str(&format!("{name}.{key}"), v)?;
                if !UNSCALED_ROPE.contains(&t) {
                    return Err(refuse(
                        &format!("{name}.{key}"),
                        "a rotary scaling extension this build cannot represent",
                        format!("{key}={t:?}, known={}", UNSCALED_ROPE.join("|")),
                    ));
                }
            }
        }
    }
    Ok(Fact::Known(RopeScaling::None))
}

fn softcap(
    c: &Cfg,
    family: Option<&NumericFamily>,
    conventions: &mut Vec<Convention>,
) -> Result<Fact<LogitSoftcap>, OmError> {
    const KEY: &str = "final_logit_softcapping";
    let stated = c.f64_opt(KEY)?;
    let Some(family) = family else {
        return Ok(match stated {
            Some(x) => Fact::Known(LogitSoftcap::Tanh(f32_bits(KEY, x)?)),
            None => Fact::Unknown,
        });
    };
    match (family.softcap, stated) {
        (SoftcapRule::NotApplied, Some(x)) => Err(refuse(
            KEY,
            "the family's reference code applies no logit soft cap and the configuration states \
             one, which the reference would ignore",
            format!("{KEY}={x}, family_read_from={}", family.read_from),
        )),
        (SoftcapRule::NotApplied, None) => {
            conventions.push(Convention::LogitSoftcapFamilyDefault);
            Ok(Fact::Known(LogitSoftcap::Absent))
        }
        (SoftcapRule::Optional(_), Some(x)) => {
            Ok(Fact::Known(LogitSoftcap::Tanh(f32_bits(KEY, x)?)))
        }
        (SoftcapRule::Optional(default), None) => {
            conventions.push(Convention::LogitSoftcapFamilyDefault);
            Ok(Fact::Known(match default {
                SoftcapDefault::Absent => LogitSoftcap::Absent,
                SoftcapDefault::Cap(x) => LogitSoftcap::Tanh(f32_bits(KEY, x)?),
            }))
        }
    }
}

fn experts(
    c: &Cfg,
    family: Option<&NumericFamily>,
    moe_layers: usize,
    count: u32,
    conventions: &mut Vec<Convention>,
) -> Result<Fact<ExpertGeometry>, OmError> {
    if moe_layers == 0 {
        return Ok(Fact::NotApplicable);
    }
    let key = family.map_or("num_experts_per_tok", |f| f.top_k_key);
    let top_k = match c.u32_opt(key)? {
        Some(k) => Some(k),
        None => match family.and_then(|f| f.top_k_default) {
            Some(k) => {
                conventions.push(Convention::ExpertsPerTokenFamilyDefault);
                Some(k)
            }
            None => None,
        },
    };
    let (Some(top_k), true) = (top_k, count > 0) else {
        return Ok(Fact::Unknown);
    };
    if top_k == 0 || top_k > count {
        return Err(refuse(
            key,
            "the experts chosen per token must be between 1 and the expert count",
            format!("{key}={top_k}, experts={count}"),
        ));
    }
    Ok(Fact::Known(ExpertGeometry { count, top_k }))
}

/// The normalisation epsilon, for the description and the weights descriptor:
/// the configuration's, else the family's; `None` for a family with no rule.
pub(crate) fn norm_eps(
    c: &Cfg,
    family: Option<&NumericFamily>,
) -> Result<Option<Supplied<F32Bits>>, OmError> {
    let key = family.map_or("rms_norm_eps", |f| f.norm_eps_key);
    if let Some(x) = c.f64_opt(key)? {
        return f32_bits(key, x).map(|x| Some(Supplied::stated(x)));
    }
    family
        .map(|f| f32_bits(key, f.norm_eps_default).map(Supplied::reference_default))
        .transpose()
}

/// What the configuration (and, for an absent key, the family's named rule)
/// states.
pub(crate) fn from_config(
    c: &Cfg,
    text_type: Option<&str>,
    root_type: Option<&str>,
    moe_layers: usize,
    expert_count: u32,
) -> Result<ConfigNumerics, OmError> {
    let family = numeric_family(text_type, root_type);
    let mut conventions = Vec::new();

    let norm_eps = norm_eps(c, family)?;
    if norm_eps.is_some_and(|e| e.origin == Origin::ReferenceDefault) {
        conventions.push(Convention::NormEpsFamilyDefault);
    }
    let norm_eps = norm_eps.map_or(Fact::Unknown, |e| Fact::Known(e.value));
    let logit_softcap = softcap(c, family, &mut conventions)?;
    let tied_embeddings = match c.bool_opt("tie_word_embeddings")? {
        Some(t) => Fact::Known(t),
        None => match family {
            Some(f) => {
                conventions.push(Convention::TiedEmbeddingsFamilyDefault);
                Fact::Known(f.tie_default)
            }
            None => Fact::Unknown,
        },
    };
    let rope_scaling = rope_scaling(c)?;
    let experts = experts(c, family, moe_layers, expert_count, &mut conventions)?;
    let quantization = read_quantization(c)?;
    if quantization.as_ref().is_some_and(|q| q.mode_defaulted) {
        conventions.push(Convention::QuantizationModeFormatDefault);
    }
    Ok(ConfigNumerics {
        numerics: ModelNumerics {
            norm_eps,
            logit_softcap,
            tied_embeddings,
            rope_scaling,
            // Only the weight files complete this.
            weights: Fact::Unknown,
        },
        experts,
        conventions,
        quantization,
    })
}

// ---------------------------------------------------------------------------
// What only the weight files' headers give.
// ---------------------------------------------------------------------------

fn dtype_of(name: &str) -> Option<Dtype> {
    match name {
        "F32" => Some(Dtype::F32),
        "BF16" => Some(Dtype::Bf16),
        "F16" => Some(Dtype::F16),
        _ => None,
    }
}

fn weights_refusal(field: &str, what: &str, detail: impl std::fmt::Display) -> OmError {
    refuse(field, what, detail)
}

/// The digest of the modules whose quantization differs from the block's:
/// `om-quant-overrides-v1`. The preimage is, with every integer a
/// little-endian `u64` and every text length-prefixed (`u64`) then its
/// bytes: the scheme text, the number of modules, and per module in byte
/// order of name: the name, its bits, its group size.
pub fn overrides_digest(overrides: &BTreeMap<String, (u32, u32)>) -> [u8; 32] {
    let mut h = Sha256::new();
    let text = |h: &mut Sha256, s: &str| {
        h.update((s.len() as u64).to_le_bytes());
        h.update(s.as_bytes());
    };
    text(&mut h, QUANT_OVERRIDES_SCHEME);
    h.update((overrides.len() as u64).to_le_bytes());
    for (name, (bits, group)) in overrides {
        text(&mut h, name);
        h.update(u64::from(*bits).to_le_bytes());
        h.update(u64::from(*group).to_le_bytes());
    }
    h.finalize().into()
}

fn is_head(name: &str) -> bool {
    name == "lm_head.weight" || name.ends_with(".lm_head.weight")
}

/// The weight format the headers and the quantization block give together.
fn weight_format(
    q: Option<&Quantization>,
    tensors: &BTreeMap<&str, &Tensor>,
) -> Result<Fact<WeightFormat>, OmError> {
    let Some(q) = q else {
        // Unquantized: every weight matrix in one element type.
        if let Some(name) = tensors.keys().find(|n| n.ends_with(".scales")) {
            return Err(weights_refusal(
                "quantization",
                "the weight files hold quantization scales and the configuration states no \
                 quantization",
                format!("tensor={name:?}, looked_for=quantization|quantization_config"),
            ));
        }
        let mut found: Option<(Dtype, &str)> = None;
        for (name, t) in tensors {
            if t.shape.len() < 2 {
                continue;
            }
            let Some(d) = dtype_of(&t.dtype) else {
                return Err(weights_refusal(
                    "safetensors.dtype",
                    "a weight matrix of an element type this build cannot record",
                    format!("tensor={name:?}, dtype={}, known=F32|BF16|F16", t.dtype),
                ));
            };
            match found {
                None => found = Some((d, name)),
                Some((first, first_name)) if first != d => {
                    return Err(weights_refusal(
                        "safetensors.dtype",
                        "the weight matrices are not all one element type",
                        format!(
                            "tensor={name:?}, dtype={}, first_tensor={first_name:?}, \
                             first_dtype={}",
                            d.name(),
                            first.name()
                        ),
                    ));
                }
                Some(_) => {}
            }
        }
        // No matrix at all (a file of vectors): nothing to say.
        return Ok(found.map_or(Fact::Unknown, |(d, _)| Fact::Known(WeightFormat::Dense(d))));
    };

    let base = (q.bits, q.group_size);
    let mut scale: Option<(Dtype, &str)> = None;
    let mut bias: Option<(Dtype, &str)> = None;
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut overrides: BTreeMap<String, (u32, u32)> = BTreeMap::new();
    let field = |what: &str| format!("{}.{what}", q.key);
    let module_field = |module: &str| format!("{}[{module:?}]", q.key);
    for (name, scales) in tensors {
        let Some(module) = name.strip_suffix(".scales") else {
            continue;
        };
        seen.insert(module);
        let wname = format!("{module}.weight");
        let bname = format!("{module}.biases");
        let Some(weight) = tensors.get(wname.as_str()) else {
            return Err(weights_refusal(
                "safetensors.tensors",
                "a quantized module has scales and no weight tensor",
                format!("tensor={name:?}, missing={wname:?}"),
            ));
        };
        let Some(biases) = tensors.get(bname.as_str()) else {
            return Err(weights_refusal(
                "safetensors.tensors",
                "an affine quantized module has scales and no biases tensor",
                format!("tensor={name:?}, missing={bname:?}"),
            ));
        };
        if weight.dtype != "U32" {
            return Err(weights_refusal(
                "safetensors.dtype",
                "a quantized weight must be packed in U32 words",
                format!("tensor={wname:?}, dtype={}", weight.dtype),
            ));
        }
        for (what, t, slot) in [
            ("scales", scales, &mut scale),
            ("biases", biases, &mut bias),
        ] {
            let Some(d) = dtype_of(&t.dtype) else {
                return Err(weights_refusal(
                    "safetensors.dtype",
                    &format!("quantization {what} of an element type this build cannot record"),
                    format!("tensor={:?}, dtype={}, known=F32|BF16|F16", t.name, t.dtype),
                ));
            };
            match *slot {
                None => *slot = Some((d, &t.name)),
                Some((first, first_name)) if first != d => {
                    return Err(weights_refusal(
                        "safetensors.dtype",
                        &format!("the quantization {what} are not all one element type"),
                        format!(
                            "tensor={:?}, dtype={}, first_tensor={first_name:?}, first_dtype={}",
                            t.name,
                            d.name(),
                            first.name()
                        ),
                    ));
                }
                Some(_) => {}
            }
        }
        let (bits, group) = match q.modules.get(module) {
            Some(ModuleQuant::Format { bits, group_size }) => (*bits, *group_size),
            Some(ModuleQuant::Unquantized) => {
                return Err(weights_refusal(
                    &module_field(module),
                    "the configuration says the module is not quantized and the weight files \
                     hold its scales",
                    format!("tensor={name:?}"),
                ))
            }
            None => base,
        };
        // The packed row of `bits`-bit values over `group`-sized groups: a row
        // of `scales.last` groups is `scales.last * group` values, packed into
        // 32-bit words at `bits` each.
        let shape_ok = weight.shape.len() >= 2
            && weight.shape.len() == scales.shape.len()
            && scales.shape == biases.shape
            && weight.shape[..weight.shape.len() - 1] == scales.shape[..scales.shape.len() - 1]
            && u128::from(*weight.shape.last().unwrap_or(&0)) * 32
                == u128::from(*scales.shape.last().unwrap_or(&0))
                    * u128::from(group)
                    * u128::from(bits);
        if !shape_ok {
            return Err(weights_refusal(
                "safetensors.shape",
                "the tensor shapes of a quantized module do not agree with the bits and group \
                 size the configuration states for it",
                format!(
                    "module={module:?}, bits={bits}, group_size={group}, weight_shape={:?}, \
                     scales_shape={:?}, biases_shape={:?}",
                    weight.shape, scales.shape, biases.shape
                ),
            ));
        }
        if (bits, group) != base {
            overrides.insert(module.to_string(), (bits, group));
        }
    }
    if seen.is_empty() {
        return Err(weights_refusal(
            "quantization",
            "the configuration states quantization and no weight tensor has scales",
            format!("key={}, tensors={}", q.key, tensors.len()),
        ));
    }
    for module in q.modules.keys() {
        if !seen.contains(module.as_str()) && !matches!(q.modules[module], ModuleQuant::Unquantized)
        {
            return Err(weights_refusal(
                &module_field(module),
                "the configuration names a quantized module and no weight tensor of it has scales",
                format!("module={module:?}"),
            ));
        }
    }
    for (name, t) in tensors {
        if t.dtype == "U32" {
            if let Some(module) = name.strip_suffix(".weight") {
                if !seen.contains(module) {
                    return Err(weights_refusal(
                        "safetensors.tensors",
                        "a packed U32 weight has no scales tensor",
                        format!("tensor={name:?}"),
                    ));
                }
            }
        }
    }
    let bits = u8::try_from(q.bits).map_err(|_| {
        weights_refusal(
            &field("bits"),
            "bits do not fit one byte",
            format!("bits={}", q.bits),
        )
    })?;
    // `seen` is not empty, so both slots were filled.
    let (Some((scale, _)), Some((bias, _))) = (scale, bias) else {
        return Ok(Fact::Unknown);
    };
    Ok(Fact::Known(if overrides.is_empty() {
        WeightFormat::Affine {
            bits,
            group_size: q.group_size,
            scale,
            bias,
        }
    } else {
        WeightFormat::AffineOverridden {
            bits,
            group_size: q.group_size,
            scale,
            bias,
            overrides: overrides_digest(&overrides),
        }
    }))
}

/// Completes `description` with what the weight files' headers give: the
/// weight format, and the tying of the embeddings when the configuration
/// does not state it. With no tensor at all nothing is added and both stay as
/// the configuration left them (`Unknown` for the weight format).
///
/// Precedence for tying: the configuration, then the headers (a checkpoint
/// with no `lm_head.weight` tensor has no output head of its own), then the
/// family's named rule. A configuration that states `false` for a checkpoint
/// with no head tensor is refused: the loader would find no head.
pub(crate) fn apply_headers(
    description: &mut ModelDescription,
    stated_tie: Option<bool>,
    quantization: Option<&Quantization>,
    tensors: &[&Tensor],
) -> Result<(), OmError> {
    if tensors.is_empty() {
        return Ok(());
    }
    let mut by_name: BTreeMap<&str, &Tensor> = BTreeMap::new();
    for t in tensors {
        if by_name.insert(t.name.as_str(), t).is_some() {
            return Err(weights_refusal(
                "safetensors.tensors",
                "a tensor name occurs in two weight files",
                format!("tensor={:?}", t.name),
            ));
        }
    }
    description.numerics.weights = weight_format(quantization, &by_name)?;
    let has_head = by_name.keys().any(|n| is_head(n));
    match stated_tie {
        Some(false) if !has_head => {
            return Err(weights_refusal(
                "tie_word_embeddings",
                "the configuration states a separate output head and the weight files hold none",
                "tie_word_embeddings=false, lm_head_tensor=absent",
            ))
        }
        Some(_) => {}
        None => {
            description.numerics.tied_embeddings = Fact::Known(!has_head);
            description
                .conventions
                .retain(|c| *c != Convention::TiedEmbeddingsFamilyDefault);
            description
                .conventions
                .push(Convention::TiedEmbeddingsFromWeightNames);
        }
    }
    Ok(())
}
