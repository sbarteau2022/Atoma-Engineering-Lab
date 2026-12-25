//! Checkpoint configuration to typed model description.
//!
//! Provenance: rebuilt from `from_config_json` and its helpers in
//! `sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`,
//! `src/rt/discover.rs`; intake record IR-A-ADAPT-01 (ONE_MIND.md §4.6).
//! The order of the checks, the layer-pattern precedence, the geometry rules,
//! the rotary arithmetic and the two state-size formulas are the source's.
//! Every difference is a finding of `evidence/intake/discover/AUDIT.txt` and
//! is listed with its number in `evidence/intake/discover/parity/DIVERGENCES.txt`.
//!
//! Discovery is by feature, not by model name: it reads the layer pattern,
//! per-layer geometry, cross-layer K/V sharing, per-layer-type rotary
//! parameters, position-free markers and recurrent state sizes. What it
//! cannot represent exactly it refuses with the field named. It never falls
//! back to "every layer is full attention".
//!
//! Exactness note (the source's): M-RoPE on text-only input is plain RoPE,
//! because all three position components equal the token position, so every
//! frequency rotates by the same angle whichever section it belongs to. The
//! sections must tile half the rotated dimensions; that is checked.

use crate::cfg::{
    as_array, as_bool, as_f64, as_object, as_str, as_u32, f32_bits, parse, present, refuse, show,
    Cfg, Obj,
};
use crate::family::{description_family, silent_defaults_of, DescriptionFamily};
use om_engine_ir::model::{
    Attention, Convention, Dtype, FamilyStatus, FfnKind, LayerDescription, Mixer, ModelDescription,
    Origin, Position, RopeKind, RopeLayout, RopeOrigin, RotaryPairs, Span,
};
use om_ir::OmError;
use serde_json::Value;

/// A layer count above this is read as a damaged configuration. DESIGNED: it
/// is not a property of any model, it keeps a wrong number from becoming an
/// allocation.
const MAX_LAYERS: u32 = 65_536;

/// What discovery knows about the family a configuration names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FamilyNote {
    /// The configuration's `model_type` (the text configuration's when it
    /// has one, else the root's).
    pub model_type: String,
    pub status: FamilyStatus,
    /// Where the family's entry was read, for a listed family.
    pub read_from: Option<&'static str>,
}

pub(crate) struct Described {
    pub description: ModelDescription,
    pub family: FamilyNote,
    /// What the configuration says about quantization, for the weight
    /// headers to be read against.
    pub quantization: Option<crate::numerics::Quantization>,
    /// `tie_word_embeddings` as the configuration states it.
    pub stated_tie: Option<bool>,
}

// ---------------------------------------------------------------------------
// Layer pattern.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Block {
    Full,
    Sliding,
    GatedDelta,
    Mamba2,
    MlpDense,
    MlpMoe,
}

impl Block {
    /// The name `layer_types` and keyed `rope_parameters` use.
    const fn type_name(self) -> &'static str {
        match self {
            Block::Full => "full_attention",
            Block::Sliding => "sliding_attention",
            Block::GatedDelta => "linear_attention",
            Block::Mamba2 => "mamba",
            Block::MlpDense => "mlp",
            Block::MlpMoe => "moe",
        }
    }

    const fn is_attention(self) -> bool {
        matches!(self, Block::Full | Block::Sliding)
    }
}

const HYBRID_BLOCKS: &str = "*|attention|full_attention|M|mamba|conv|-|mlp|E|moe";

/// Nemotron-H block characters and names (the source: nemotron_h.py
/// `_block_type_to_char`).
fn hybrid_block(name: &str) -> Option<Block> {
    match name {
        "*" | "attention" | "full_attention" => Some(Block::Full),
        "M" | "mamba" | "conv" => Some(Block::Mamba2),
        "-" | "mlp" => Some(Block::MlpDense),
        "E" | "moe" => Some(Block::MlpMoe),
        _ => None,
    }
}

fn hybrid_blocks(field: &str, names: &[&str]) -> Result<Vec<Block>, OmError> {
    names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            hybrid_block(name).ok_or_else(|| {
                refuse(
                    &format!("{field}[{i}]"),
                    "not a known block",
                    format!("value={name:?}, known={HYBRID_BLOCKS}"),
                )
            })
        })
        .collect()
}

fn strings<'a>(field: &str, items: &'a [Value]) -> Result<Vec<&'a str>, OmError> {
    items
        .iter()
        .enumerate()
        .map(|(i, v)| as_str(&format!("{field}[{i}]"), v))
        .collect()
}

/// Every field that states a layer pattern, in the order they are read.
const PATTERN_FIELDS: &str =
    "hybrid_override_pattern|layers_block_type|layer_types|full_attention_interval";

/// The layer pattern one field states, or `None` when it is absent.
fn stated_pattern(c: &Cfg, field: &str, n: usize) -> Result<Option<Vec<Block>>, OmError> {
    let Some(v) = c.get(field) else {
        return Ok(None);
    };
    let blocks = match field {
        "hybrid_override_pattern" => match v {
            Value::String(s) => {
                let names: Vec<String> = s.chars().map(String::from).collect();
                let names: Vec<&str> = names.iter().map(String::as_str).collect();
                hybrid_blocks(field, &names)?
            }
            Value::Array(items) => hybrid_blocks(field, &strings(field, items)?)?,
            other => {
                return Err(refuse(
                    field,
                    "must be a string or an array",
                    format!("got={}", show(other)),
                ))
            }
        },
        "layers_block_type" => hybrid_blocks(field, &strings(field, as_array(field, v)?)?)?,
        "full_attention_interval" => {
            let interval = as_u32(field, v)? as usize;
            if interval == 0 {
                return Err(refuse(
                    field,
                    "must be at least 1",
                    "full_attention_interval=0",
                ));
            }
            (1..=n)
                .map(|i| {
                    if i % interval == 0 {
                        Block::Full
                    } else {
                        Block::GatedDelta
                    }
                })
                .collect()
        }
        _ => {
            let mut blocks = Vec::new();
            for (i, name) in strings(field, as_array(field, v)?)?.into_iter().enumerate() {
                blocks.push(match name {
                    "full_attention" => Block::Full,
                    "sliding_attention" => Block::Sliding,
                    "linear_attention" => Block::GatedDelta,
                    other => {
                        let known = "full_attention|sliding_attention|linear_attention";
                        return Err(refuse(
                            &format!("{field}[{i}]"),
                            "not a known layer type",
                            format!("value={other:?}, known={known}"),
                        ));
                    }
                });
            }
            blocks
        }
    };
    if blocks.len() != n {
        return Err(refuse(
            field,
            "describes a different number of layers than num_hidden_layers",
            format!("entries={}, num_hidden_layers={n}", blocks.len()),
        ));
    }
    Ok(Some(blocks))
}

/// The layer pattern: what the fields of [`PATTERN_FIELDS`] state, which
/// must be one pattern (transformers builds the layers from `layer_types`
/// and mlx-lm from `full_attention_interval`, so two that differ are two
/// models). With none stated the stack is uniform full attention, which is
/// refused when a sliding window is configured.
fn pattern(c: &Cfg, n: usize) -> Result<Vec<Block>, OmError> {
    let mut found: Option<(&str, Vec<Block>)> = None;
    for field in PATTERN_FIELDS.split('|') {
        let Some(blocks) = stated_pattern(c, field, n)? else {
            continue;
        };
        match &found {
            None => found = Some((field, blocks)),
            Some((first, of_first)) => {
                if let Some(i) = (0..n).find(|&i| of_first[i] != blocks[i]) {
                    return Err(refuse(
                        field,
                        &format!("states another layer pattern than {first}"),
                        format!(
                            "layer={i}, {field}={}, {first}={}",
                            blocks[i].type_name(),
                            of_first[i].type_name()
                        ),
                    ));
                }
            }
        }
    }
    let slides = c.bool_opt("use_sliding_window")?;
    if let Some((field, blocks)) = found {
        if slides == Some(false) && blocks.contains(&Block::Sliding) {
            return Err(refuse(
                "use_sliding_window",
                "the window is switched off and the layer pattern has sliding layers",
                format!("use_sliding_window=false, pattern={field}"),
            ));
        }
        return Ok(blocks);
    }
    // No explicit pattern: only a uniform full-attention stack is unambiguous.
    let window = c.u32_opt("sliding_window")?.unwrap_or(0);
    if window > 0 && slides != Some(false) {
        return Err(refuse(
            "sliding_window",
            "a window is stated without an explicit per-layer pattern, so which layers slide is \
             unknown",
            format!("sliding_window={window}, looked_for=layer_types"),
        ));
    }
    Ok(vec![Block::Full; n])
}

// ---------------------------------------------------------------------------
// Rotary position.
// ---------------------------------------------------------------------------

/// The rotary parameters that apply to one layer type, with the name they
/// were found under: `rope_parameters[type]` when keyed by layer type, else
/// the flat `rope_parameters` or `rope_scaling` (two names of one fact).
fn rope_params_for<'a>(
    block: Block,
    stated: Option<(&'static str, &'a Value)>,
) -> Result<Option<(String, &'a Obj)>, OmError> {
    let Some((key, v)) = stated else {
        return Ok(None);
    };
    let params = as_object(key, v)?;
    if !(params.contains_key("full_attention") || params.contains_key("sliding_attention")) {
        return Ok(Some((key.to_string(), params)));
    }
    let name = format!("{key}.{}", block.type_name());
    present(params, block.type_name())
        .map(|v| Ok((name.clone(), as_object(&name, v)?)))
        .transpose()
}

/// The one fact several keys name: the first that is stated. Another of them
/// that states something else is refused, because which one a reference
/// reads differs.
fn one_of<'a>(
    c: &Cfg<'a>,
    keys: &[&'static str],
) -> Result<Option<(&'static str, &'a Value)>, OmError> {
    let mut stated = keys.iter().filter_map(|k| c.get(k).map(|v| (*k, v)));
    let Some((first, value)) = stated.next() else {
        return Ok(None);
    };
    match stated.find(|(_, v)| *v != value) {
        None => Ok(Some((first, value))),
        Some((other, v)) => Err(refuse(
            other,
            &format!("states another value than {first}, a second name of the same fact"),
            format!("{other}={}, {first}={}", show(v), show(value)),
        )),
    }
}

fn number_in(name: &str, obj: &Obj, key: &str) -> Result<Option<f64>, OmError> {
    present(obj, key)
        .map(|v| as_f64(&format!("{name}.{key}"), v))
        .transpose()
}

/// The rotary scheme of attention layer `index`, and the base it uses.
/// `stated` is the rotary object of the configuration and its name.
fn rotary(
    c: &Cfg,
    stated: Option<(&'static str, &Value)>,
    block: Block,
    index: usize,
    head_dim: u32,
) -> Result<(Position, f64), OmError> {
    let params = rope_params_for(block, stated)?;
    let (name, obj) = match &params {
        Some((name, obj)) => (name.as_str(), Some(*obj)),
        None => ("", None),
    };
    // Stated in the block, or beside it (`keys::closed` refuses a flat block
    // that disagrees with what stands beside it).
    let number = |key: &str| -> Result<Option<f64>, OmError> {
        let beside = c.f64_opt(key)?;
        let inside = obj.map(|o| number_in(name, o, key)).transpose()?.flatten();
        Ok(inside.or(beside))
    };
    let theta = number("rope_theta")?;
    let stated_fraction = number("partial_rotary_factor")?;
    if obj.is_none() && theta.is_none() && stated_fraction.is_none() {
        return Err(refuse(
            "position",
            "an attention layer has no stated rotary field, so its position scheme is not known",
            format!(
                "layer={index}, layer_type={}, looked_for=rope_parameters|rope_scaling|rope_theta|\
                 partial_rotary_factor",
                block.type_name()
            ),
        ));
    }

    if let Some((a, b)) = obj.and_then(|o| Some((present(o, "rope_type")?, present(o, "type")?))) {
        // On text `mrope` is `default` (all three positions are equal), and
        // transformers writes the pair when it converts the older name.
        let same = |v: &Value| v == "default" || v == "mrope";
        if a != b && !(same(a) && same(b)) {
            return Err(refuse(
                &format!("{name}.type"),
                "states another variant than rope_type, a second name of the same fact",
                format!("type={}, rope_type={}", show(b), show(a)),
            ));
        }
    }
    let stated_type = match obj {
        Some(o) => match present(o, "rope_type") {
            Some(v) => Some(("rope_type", as_str(&format!("{name}.rope_type"), v)?)),
            None => present(o, "type")
                .map(|v| as_str(&format!("{name}.type"), v).map(|s| ("type", s)))
                .transpose()?,
        },
        None => None,
    };
    let (type_key, rope_type) = stated_type.unwrap_or(("rope_type", "default"));

    let Some(theta) = theta else {
        // No one default exists: `RotaryEmbeddingConfigMixin.default_theta` is
        // 10,000 (transformers @ 70d0fc7446415764ff5161cdc45bfe3d8a7995a2,
        // modeling_rope_utils.py line 777, sha256 5b3fbc516d1448db9d8b4bc0539377e07729b4c9c2fd58a1a7dde2a54284bcca),
        // and for the same absent key mlx-lm 0.32.2 has 100,000 in
        // models/qwen3_5.py (line 67) and 1,000,000 in models/qwen2.py (line 27).
        return Err(refuse(
            "rope_theta",
            "a rotary field is stated and the base is not; the reference codes disagree on its \
             default",
            format!("layer={index}, transformers=10000, mlx_lm=10000|100000|1000000"),
        ));
    };
    // A JSON number is never infinite: `parse` refuses 1e999.
    if theta <= 0.0 {
        return Err(refuse(
            "rope_theta",
            "must be finite and above zero",
            format!("rope_theta={theta}, layer={index}"),
        ));
    }

    let fraction = stated_fraction.unwrap_or(1.0);
    if !(fraction > 0.0 && fraction <= 1.0) {
        return Err(refuse(
            "partial_rotary_factor",
            "must be above 0 and at most 1",
            format!("partial_rotary_factor={fraction}, layer={index}"),
        ));
    }

    let interleaved = c.bool_opt("rope_traditional")? == Some(true);
    let pairs = match rope_type {
        "default" | "mrope" => {
            let dims = (f64::from(head_dim) * fraction).round() as u32;
            if dims == 0 || !dims.is_multiple_of(2) {
                return Err(refuse(
                    "partial_rotary_factor",
                    "the rotated dimensions, round(head_dim * partial_rotary_factor), must be \
                     even and above zero",
                    format!(
                        "head_dim={head_dim}, partial_rotary_factor={fraction}, rope_dims={dims}, \
                         layer={index}"
                    ),
                ));
            }
            RotaryPairs {
                dims,
                freq_dims: dims,
                layout: if interleaved {
                    RopeLayout::Interleaved
                } else {
                    RopeLayout::HalfSplit {
                        partner_offset: dims / 2,
                    }
                },
            }
        }
        "proportional" => {
            // The source, from mlx-lm rope_utils.py ProportionalRoPE:
            // rotated_dims = int(dims * prf); freqs = factor * base ** (arange(0,
            // rotated, 2) / dims) over the full head; pairs (i, i + dims / 2).
            if interleaved {
                return Err(refuse(
                    "rope_traditional",
                    "interleaved pairs with proportional rotation are not representable",
                    format!("rope_traditional=true, layer={index}"),
                ));
            }
            let dims = (f64::from(head_dim) * fraction) as u32;
            if dims == 0 || !dims.is_multiple_of(2) || !head_dim.is_multiple_of(2) {
                return Err(refuse(
                    "partial_rotary_factor",
                    "the rotated dimensions of proportional rotation, int(head_dim * \
                     partial_rotary_factor), and head_dim must be even and above zero",
                    format!(
                        "head_dim={head_dim}, partial_rotary_factor={fraction}, rope_dims={dims}, \
                         layer={index}"
                    ),
                ));
            }
            RotaryPairs {
                dims,
                freq_dims: head_dim,
                layout: RopeLayout::HalfSplit {
                    partner_offset: head_dim / 2,
                },
            }
        }
        other => {
            return Err(refuse(
                &format!("{name}.{type_key}"),
                "a rotary variant this build cannot represent",
                format!("{type_key}={other:?}, known=default|mrope|proportional, layer={index}"),
            ));
        }
    };
    let factor = obj
        .map(|o| number_in(name, o, "factor"))
        .transpose()?
        .flatten();
    if let Some(factor) = factor.filter(|f| *f != 1.0) {
        return Err(refuse(
            &format!("{name}.factor"),
            &format!(
                "{rope_type} rotation with a frequency factor other than 1 is not representable"
            ),
            format!("factor={factor}, layer={index}"),
        ));
    }
    if let Some(section) = obj.and_then(|o| present(o, "mrope_section")) {
        let field = format!("{name}.mrope_section");
        let section = as_array(&field, section)?;
        if section.len() != 3 {
            return Err(refuse(
                &field,
                "needs the three position components: time, height and width",
                format!("entries={}, layer={index}", section.len()),
            ));
        }
        let mut total: u64 = 0;
        for (i, v) in section.iter().enumerate() {
            let part = v.as_u64().ok_or_else(|| {
                refuse(
                    &format!("{field}[{i}]"),
                    "must be a non-negative integer",
                    format!("got={}", show(v)),
                )
            })?;
            total = total.saturating_add(part);
        }
        if total != u64::from(pairs.dims / 2) {
            return Err(refuse(
                &field,
                "the sections must sum to half the rotated dimensions",
                format!("sum={total}, rope_dims/2={}, layer={index}", pairs.dims / 2),
            ));
        }
    }
    let origin = |stated: bool| {
        if stated {
            Origin::Stated
        } else {
            Origin::ReferenceDefault
        }
    };
    let kind = match rope_type {
        "mrope" => RopeKind::MRope,
        "proportional" => RopeKind::Proportional,
        // "default": stated or not (`origin.scheme` says which).
        _ => RopeKind::Default,
    };
    Ok((
        Position::Rope {
            kind,
            pairs,
            theta: f32_bits("rope_theta", theta)?.value(),
            fraction: f32_bits("partial_rotary_factor", fraction)?.value(),
            origin: RopeOrigin {
                scheme: origin(stated_type.is_some()),
                fraction: origin(stated_fraction.is_some()),
            },
        },
        theta,
    ))
}

/// The configuration's own per-layer markers of position-free attention.
enum Markers {
    None,
    /// `no_rope_layers`: `true` where the layer is position-free.
    Free(Vec<bool>),
    /// `layer_rope_theta`: a rotary base per layer, 0 where position-free.
    Theta(Vec<f64>),
}

fn markers(c: &Cfg, n: usize) -> Result<Markers, OmError> {
    let same_length = |field: &str, len: usize| -> Result<(), OmError> {
        if len != n {
            return Err(refuse(
                field,
                "has a different number of entries than num_hidden_layers",
                format!("entries={len}, num_hidden_layers={n}"),
            ));
        }
        Ok(())
    };
    if let Some(v) = c.get("no_rope_layers") {
        let field = "no_rope_layers";
        let items = as_array(field, v)?;
        same_length(field, items.len())?;
        let mut free = Vec::with_capacity(n);
        for (i, item) in items.iter().enumerate() {
            // The convention the source names (SmolLM3, Llama 4, Muse): 1 rotates.
            free.push(match (item.as_u64(), item.as_bool()) {
                (Some(0), _) | (_, Some(false)) => true,
                (Some(1), _) | (_, Some(true)) => false,
                _ => {
                    return Err(refuse(
                        &format!("{field}[{i}]"),
                        "must be 0, 1, true or false",
                        format!("got={}", show(item)),
                    ))
                }
            });
        }
        return Ok(Markers::Free(free));
    }
    if let Some(v) = c.get("layer_rope_theta") {
        let field = "layer_rope_theta";
        let items = as_array(field, v)?;
        same_length(field, items.len())?;
        let mut theta = Vec::with_capacity(n);
        for (i, item) in items.iter().enumerate() {
            theta.push(as_f64(&format!("{field}[{i}]"), item)?);
        }
        return Ok(Markers::Theta(theta));
    }
    Ok(Markers::None)
}

// ---------------------------------------------------------------------------
// Recurrent state sizes, in elements.
// ---------------------------------------------------------------------------

fn needed(c: &Cfg, key: &str, layers: &str) -> Result<u64, OmError> {
    c.u32_opt(key)?.map(u64::from).ok_or_else(|| {
        refuse(
            key,
            &format!("{layers} layers are present and this value is not stated"),
            "looked_in=text_config,root",
        )
    })
}

fn product(a: u64, b: u64) -> Option<u64> {
    a.checked_mul(b)
}

/// Gated delta: the recurrent matrix `Hv * Dk * Dv` plus the convolution
/// history `(K - 1) * (2 * Hk * Dk + Hv * Dv)`.
fn gated_delta_elems(c: &Cfg) -> Result<u64, OmError> {
    let layers = "linear-attention";
    let hk = needed(c, "linear_num_key_heads", layers)?;
    let hv = needed(c, "linear_num_value_heads", layers)?;
    let dk = needed(c, "linear_key_head_dim", layers)?;
    let dv = needed(c, "linear_value_head_dim", layers)?;
    let k = needed(c, "linear_conv_kernel_dim", layers)?;
    if k == 0 {
        return Err(refuse(
            "linear_conv_kernel_dim",
            "must be at least 1",
            "linear_conv_kernel_dim=0",
        ));
    }
    let size = || -> Option<u64> {
        let matrix = product(product(hv, dk)?, dv)?;
        let history = product(k - 1, product(2 * hk, dk)?.checked_add(product(hv, dv)?)?)?;
        matrix.checked_add(history)
    };
    size().ok_or_else(|| {
        refuse(
            "linear_num_value_heads",
            "the gated-delta state size does not fit 64 bits",
            format!(
                "linear_num_key_heads={hk}, linear_num_value_heads={hv}, linear_key_head_dim={dk}, \
                 linear_value_head_dim={dv}, linear_conv_kernel_dim={k}"
            ),
        )
    })
}

/// Mamba2 (the source: nemotron_h.py `NemotronHMamba2Mixer`): the state
/// `H * P * N` plus the convolution history `(K - 1) * (H * P + 2 * G * N)`.
fn mamba2_elems(c: &Cfg) -> Result<u64, OmError> {
    let layers = "Mamba2";
    let h = needed(c, "mamba_num_heads", layers)?;
    let p = needed(c, "mamba_head_dim", layers)?;
    let n = needed(c, "ssm_state_size", layers)?;
    let g = needed(c, "n_groups", layers)?;
    let k = needed(c, "conv_kernel", layers)?;
    if k == 0 {
        return Err(refuse("conv_kernel", "must be at least 1", "conv_kernel=0"));
    }
    if g == 0 || !h.is_multiple_of(g) {
        return Err(refuse(
            "n_groups",
            "must be above zero and divide mamba_num_heads",
            format!("n_groups={g}, mamba_num_heads={h}"),
        ));
    }
    let size = || -> Option<u64> {
        let state = product(product(h, p)?, n)?;
        let history = product(k - 1, product(h, p)?.checked_add(product(2 * g, n)?)?)?;
        state.checked_add(history)
    };
    size().ok_or_else(|| {
        refuse(
            "mamba_num_heads",
            "the Mamba2 state size does not fit 64 bits",
            format!(
                "mamba_num_heads={h}, mamba_head_dim={p}, ssm_state_size={n}, n_groups={g}, \
                 conv_kernel={k}"
            ),
        )
    })
}

// ---------------------------------------------------------------------------
// What cannot be represented.
// ---------------------------------------------------------------------------

/// Fields of position schemes this build does not read. Their presence is
/// refused by name: the source ignored them and described the model as
/// rotary (audit finding D9). The list is the audit's and is not complete.
const OTHER_POSITION_FIELDS: &[(&str, &str)] = &[
    (
        "rotary_pct",
        "partial rotation under another family's field name is not read; the names read are \
         partial_rotary_factor and rope_theta",
    ),
    (
        "rotary_emb_base",
        "a rotary base under another family's field name is not read; the names read are \
         rope_theta and partial_rotary_factor",
    ),
];

fn reject_unrepresentable(c: &Cfg) -> Result<(), OmError> {
    let archs: Vec<&str> = match present(c.root, "architectures") {
        Some(v) => strings("architectures", as_array("architectures", v)?)?,
        None => Vec::new(),
    };
    if archs.is_empty() {
        return Err(refuse(
            "architectures",
            "required to confirm a causal decoder, and the configuration names none",
            "looked_in=root",
        ));
    }
    if !archs
        .iter()
        .any(|a| a.ends_with("ForCausalLM") || a.ends_with("ForConditionalGeneration"))
    {
        return Err(refuse(
            "architectures",
            "no name has an ending this build reads as a causal decoder, so whether the model is \
             one is not known",
            format!(
                "architectures={archs:?}, accepted_endings=ForCausalLM|ForConditionalGeneration"
            ),
        ));
    }
    if c.bool_opt("is_encoder_decoder")? == Some(true) {
        return Err(refuse(
            "is_encoder_decoder",
            "an encoder-decoder model is not representable",
            "is_encoder_decoder=true",
        ));
    }
    if c.bool_opt("attention_k_eq_v")? == Some(true) {
        return Err(refuse(
            "attention_k_eq_v",
            "keys reused as values are not representable",
            "attention_k_eq_v=true",
        ));
    }
    for key in ["mamba_d_state", "state_size", "d_state", "mamba_expand"] {
        if let Some(v) = c.get(key) {
            return Err(refuse(
                key,
                "an SSM layout other than Mamba2 as in Nemotron-H is not representable",
                format!("{key}={}", show(v)),
            ));
        }
    }
    if c.bool_opt("use_sliding_window")? == Some(true) && c.get("layer_types").is_none() {
        return Err(refuse(
            "use_sliding_window",
            "a sliding window without per-layer layer_types is not representable",
            "use_sliding_window=true, looked_for=layer_types",
        ));
    }
    for (key, why) in OTHER_POSITION_FIELDS {
        if let Some(v) = c.get(key) {
            return Err(refuse(key, why, format!("{key}={}", show(v))));
        }
    }
    if let Some(v) = c.get("alibi") {
        if as_bool("alibi", v)? {
            return Err(refuse(
                "alibi",
                "attention-bias positions are not representable",
                "alibi=true",
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Discovery.
// ---------------------------------------------------------------------------

fn positive(key: &str, value: u32, index: usize) -> Result<(), OmError> {
    if value == 0 {
        return Err(refuse(
            key,
            "must be above zero for an attention layer",
            format!("{key}=0, layer={index}"),
        ));
    }
    Ok(())
}

/// Resolved attention geometry for a configuration.
struct AttentionGeometry {
    q_heads: u32,
    stated_kv_heads: Option<u32>,
    kv_heads: u32,
    stated_head_dim: Option<u32>,
    head_dim: u32,
    global_head_dim: Option<u32>,
    window: u32,
    q_scale: f64,
    q_scale_origin: Option<(&'static str, Origin)>,
}

// Attention geometry.
fn attention_geometry(
    c: &Cfg,
    family: Option<&DescriptionFamily>,
    has_attention: bool,
    hidden_size: u32,
) -> Result<AttentionGeometry, OmError> {
    let q_heads = if has_attention {
        c.u32_req("num_attention_heads")?
    } else {
        0
    };
    let stated_kv_heads = c.u32_opt("num_key_value_heads")?;
    let kv_heads = stated_kv_heads.unwrap_or(q_heads);
    let stated_head_dim = c.u32_opt("head_dim")?;
    let head_dim = match stated_head_dim {
        Some(d) => d,
        None if has_attention => {
            if q_heads == 0 || !hidden_size.is_multiple_of(q_heads) {
                return Err(refuse(
                    "head_dim",
                    "not stated, and hidden_size is not divisible by num_attention_heads",
                    format!("hidden_size={hidden_size}, num_attention_heads={q_heads}"),
                ));
            }
            hidden_size / q_heads
        }
        None => 0,
    };
    let global_head_dim = c.u32_opt("global_head_dim")?;
    let window = c.u32_opt("sliding_window")?.unwrap_or(0);
    let (q_scale, q_scale_origin) = match family.and_then(|f| f.q_scale_field) {
        Some((field, default)) => match c.f64_opt(field)? {
            // A JSON number is never infinite: `parse` refuses 1e999.
            Some(stated) if stated <= 0.0 => {
                return Err(refuse(
                    field,
                    "the query scale must be finite and above zero",
                    format!("{field}={stated}"),
                ))
            }
            Some(stated) => (stated, Some((field, Origin::Stated))),
            None => (default, Some((field, Origin::ReferenceDefault))),
        },
        None => (1.0, None),
    };
    Ok(AttentionGeometry {
        q_heads,
        stated_kv_heads,
        kv_heads,
        stated_head_dim,
        head_dim,
        global_head_dim,
        window,
        q_scale,
        q_scale_origin,
    })
}

// Feed-forward kinds.
fn feed_forward_setup(
    c: &Cfg,
    n: usize,
    model_type: Option<&str>,
    root_type: Option<&str>,
    named_type: &str,
) -> Result<(u32, Vec<bool>, bool), OmError> {
    let n_experts = one_of(c, &["num_experts", "num_local_experts", "n_routed_experts"])?
        .map_or(Ok(0), |(key, v)| as_u32(key, v))?;
    if n_experts == 0
        && crate::family::numeric_family(model_type, root_type).is_some_and(|f| f.always_moe)
    {
        return Err(refuse(
            "num_experts",
            "the family's configuration class is a sparse-expert class and the configuration \
             states no expert count, which would read every feed-forward layer as dense",
            format!(
                "model_type={named_type}, looked_for=num_experts|num_local_experts|n_routed_experts"
            ),
        ));
    }
    let mut mlp_only = vec![false; n];
    if let Some(v) = c.get("mlp_only_layers") {
        let field = "mlp_only_layers";
        for (i, item) in as_array(field, v)?.iter().enumerate() {
            let layer = as_u32(&format!("{field}[{i}]"), item)? as usize;
            if layer >= n {
                return Err(refuse(
                    &format!("{field}[{i}]"),
                    "names a layer the model does not have",
                    format!("layer={layer}, num_hidden_layers={n}"),
                ));
            }
            mlp_only[layer] = true;
        }
    }
    let hybrid = c.get("hybrid_override_pattern").is_some() || c.get("layers_block_type").is_some();
    Ok((n_experts, mlp_only, hybrid))
}

// Cross-layer K/V sharing (the source: gemma4_text.py `previous_kvs`): the
// last M layers read the K/V of the last earlier layer of the same type.
fn first_shared_layer(c: &Cfg, n: usize) -> Result<usize, OmError> {
    let shared = c.u32_opt("num_kv_shared_layers")?.unwrap_or(0) as usize;
    if shared >= n {
        return Err(refuse(
            "num_kv_shared_layers",
            "must be below num_hidden_layers",
            format!("num_kv_shared_layers={shared}, num_hidden_layers={n}"),
        ));
    }
    Ok(n - shared)
}

#[allow(clippy::too_many_arguments)]
fn build_layers(
    c: &Cfg,
    blocks: &[Block],
    n: usize,
    geom: &AttentionGeometry,
    family: Option<&DescriptionFamily>,
    attention_nope: bool,
    marks: &Markers,
    first_shared: usize,
    hybrid: bool,
    n_experts: u32,
    mlp_only: &[bool],
) -> Result<Vec<LayerDescription>, OmError> {
    let mut gated_delta: Option<u64> = None;
    let mut mamba2: Option<u64> = None;
    let mut rope = None;
    // Each state size is one number per model; it is computed when the first
    // layer of its kind is met, so a model without such layers never reads
    // the fields.
    let mut layers = Vec::with_capacity(n);
    for (i, &block) in blocks.iter().enumerate() {
        // Of a block with a mixer; the two feed-forward blocks have their own.
        let ffn = if hybrid {
            FfnKind::None
        } else if n_experts > 0 && !mlp_only[i] {
            FfnKind::Moe
        } else {
            FfnKind::Dense
        };
        let layer = match block {
            Block::Full | Block::Sliding => {
                let span = if block == Block::Sliding {
                    if geom.window == 0 {
                        return Err(refuse(
                            "sliding_window",
                            "a layer is sliding attention and no window above zero is stated",
                            format!("layer={i}, sliding_window={}", geom.window),
                        ));
                    }
                    Span::Sliding {
                        window: geom.window,
                    }
                } else {
                    Span::Global
                };
                let (dim_key, layer_dim) = if block == Block::Full {
                    (
                        geom.global_head_dim
                            .map_or("head_dim", |_| "global_head_dim"),
                        geom.global_head_dim.unwrap_or(geom.head_dim),
                    )
                } else {
                    ("head_dim", geom.head_dim)
                };
                positive("num_attention_heads", geom.q_heads, i)?;
                positive("num_key_value_heads", geom.kv_heads, i)?;
                positive(dim_key, layer_dim, i)?;
                if !geom.q_heads.is_multiple_of(geom.kv_heads) {
                    return Err(refuse(
                        "num_attention_heads",
                        "must be a positive multiple of num_key_value_heads",
                        format!(
                            "num_attention_heads={}, num_key_value_heads={}, layer={i}",
                            geom.q_heads, geom.kv_heads
                        ),
                    ));
                }
                let scale = match family.and_then(|f| f.attn_scale) {
                    Some(fixed) => fixed,
                    None => (geom.q_scale / f64::from(layer_dim).sqrt()) as f32,
                };
                let marked_free = match marks {
                    Markers::None => false,
                    Markers::Free(free) => free[i],
                    Markers::Theta(theta) => theta[i] == 0.0,
                };
                let position = if attention_nope || marked_free {
                    Position::None
                } else {
                    let (position, theta) = {
                        // Looked up and compared once, not once a layer.
                        let stated = match rope {
                            Some(found) => found,
                            None => one_of(c, &["rope_parameters", "rope_scaling"])?,
                        };
                        rope = Some(stated);
                        rotary(c, stated, block, i, layer_dim)?
                    };
                    if let Markers::Theta(per_layer) = marks {
                        if per_layer[i] != theta {
                            return Err(refuse(
                                &format!("layer_rope_theta[{i}]"),
                                "a per-layer rotary base that differs from the base the other \
                                 fields give is not read",
                                format!("layer_rope_theta={}, rope_theta={theta}", per_layer[i]),
                            ));
                        }
                    }
                    position
                };
                let kv_source = if i >= first_shared {
                    let source = (0..first_shared)
                        .rev()
                        .find(|&j| blocks[j] == block)
                        .ok_or_else(|| {
                            refuse(
                                "num_kv_shared_layers",
                                "a layer shares K/V and no earlier layer of its type owns any",
                                format!(
                                    "layer={i}, layer_type={}, first_shared_layer={first_shared}",
                                    block.type_name()
                                ),
                            )
                        })?;
                    Some(source as u32)
                } else {
                    None
                };
                LayerDescription {
                    mixer: Mixer::Attention(Attention {
                        span,
                        q_heads: geom.q_heads,
                        kv_heads: geom.kv_heads,
                        head_dim: layer_dim,
                        scale,
                        position,
                        kv_source,
                    }),
                    ffn,
                }
            }
            Block::GatedDelta => {
                let state_elems = match gated_delta {
                    Some(elems) => elems,
                    None => *gated_delta.insert(gated_delta_elems(c)?),
                };
                LayerDescription {
                    mixer: Mixer::GatedDelta { state_elems },
                    ffn,
                }
            }
            Block::Mamba2 => {
                let state_elems = match mamba2 {
                    Some(elems) => elems,
                    None => *mamba2.insert(mamba2_elems(c)?),
                };
                LayerDescription {
                    mixer: Mixer::Mamba2 { state_elems },
                    ffn,
                }
            }
            Block::MlpDense => LayerDescription {
                mixer: Mixer::None,
                ffn: FfnKind::Dense,
            },
            Block::MlpMoe => LayerDescription {
                mixer: Mixer::None,
                ffn: FfnKind::Moe,
            },
        };
        layers.push(layer);
    }
    Ok(layers)
}

fn read_dtype(c: &Cfg) -> Result<Option<Dtype>, OmError> {
    let Some((key, v)) = one_of(c, &["torch_dtype", "dtype"])? else {
        return Ok(None);
    };
    match as_str(key, v)? {
        "bfloat16" => Ok(Some(Dtype::Bf16)),
        "float16" => Ok(Some(Dtype::F16)),
        "float32" => Ok(Some(Dtype::F32)),
        other => Err(refuse(
            key,
            "an element type this build does not know",
            format!("{key}={other:?}, known=bfloat16|float16|float32"),
        )),
    }
}

/// Refuses a listed family's configuration that leaves out a key whose
/// default in the reference is not what this reader takes for an absent key.
fn silent_defaults(
    c: &Cfg,
    text_type: Option<&str>,
    root_type: Option<&str>,
    layers: &[LayerDescription],
) -> Result<(), OmError> {
    let absent = |key: &str, null_is_ours: bool| {
        [c.text, c.root]
            .iter()
            .all(|o| o.get(key).is_none_or(|v| v.is_null() && !null_is_ours))
    };
    // The rotated fraction may be stated in any rotary block, so it is asked
    // of the layers that were read.
    let whole_head = layers.iter().any(|l| {
        matches!(l.mixer, Mixer::Attention(Attention { position: Position::Rope { origin, .. }, .. })
            if origin.fraction == Origin::ReferenceDefault)
    });
    for d in silent_defaults_of(text_type, root_type) {
        let unstated = if d.keys == ["partial_rotary_factor"] {
            whole_head
        } else {
            d.keys.iter().all(|k| absent(k, d.null_is_ours))
        };
        if unstated {
            return Err(refuse(
                d.keys[0],
                "not stated, and the family's reference code gives it a value this reader would \
                 not",
                format!(
                    "looked_for={}, reference={}, read_from={}",
                    d.keys.join("|"),
                    d.reference,
                    d.read_from
                ),
            ));
        }
    }
    Ok(())
}

pub(crate) fn describe(root: &Value) -> Result<Described, OmError> {
    let c = Cfg::of(root)?;
    reject_unrepresentable(&c)?;

    // The text configuration's model type first (gemma4_text), then the root's.
    let model_type = c.str_opt("model_type")?;
    let root_type = present(c.root, "model_type")
        .map(|v| as_str("model_type", v))
        .transpose()?;
    let Some(named_type) = model_type else {
        return Err(refuse(
            "model_type",
            "required to look up what the family's reference code adds, and the configuration \
             does not state it",
            "looked_in=text_config,root",
        ));
    };
    let named = [model_type, root_type];
    crate::keys::foreign(&c, named)?;
    let family = description_family(model_type, root_type);
    let family_note = FamilyNote {
        model_type: named_type.to_string(),
        status: if family.is_some() {
            FamilyStatus::Listed
        } else {
            FamilyStatus::Unlisted
        },
        read_from: family.map(|f| f.read_from),
    };

    let n_layers = c.u32_req("num_hidden_layers")?;
    if n_layers == 0 || n_layers > MAX_LAYERS {
        return Err(refuse(
            "num_hidden_layers",
            "must be at least 1 and at most this build's limit",
            format!("num_hidden_layers={n_layers}, limit={MAX_LAYERS}"),
        ));
    }
    let n = n_layers as usize;
    let hidden_size = c.u32_req("hidden_size")?;
    let vocab_size = c.u32_req("vocab_size")?;
    if hidden_size == 0 || vocab_size == 0 {
        return Err(refuse(
            "hidden_size",
            "hidden_size and vocab_size must be at least 1",
            format!("hidden_size={hidden_size}, vocab_size={vocab_size}"),
        ));
    }
    let blocks = pattern(&c, n)?;
    let has_attention = blocks.iter().any(|b| b.is_attention());

    let geom = attention_geometry(&c, family, has_attention, hidden_size)?;
    let (n_experts, mlp_only, hybrid) =
        feed_forward_setup(&c, n, model_type, root_type, named_type)?;
    let first_shared = first_shared_layer(&c, n)?;

    let attention_nope = family.is_some_and(|f| f.attention_nope);
    let marks = if has_attention && !attention_nope {
        markers(&c, n)?
    } else {
        Markers::None
    };

    let layers = build_layers(
        &c,
        &blocks,
        n,
        &geom,
        family,
        attention_nope,
        &marks,
        first_shared,
        hybrid,
        n_experts,
        &mlp_only,
    )?;

    let dtype = read_dtype(&c)?;

    let mut conventions = Vec::new();
    if has_attention {
        if let Some(f) = family {
            if f.attn_scale.is_some() {
                conventions.push(Convention::UnitAttentionScale);
            }
            if f.attention_nope {
                conventions.push(Convention::PositionFreeAttention);
            }
            if let Some((_, factor)) = geom.q_scale_origin {
                conventions.push(Convention::QueryScale { factor });
            }
        }
        if geom.stated_kv_heads.is_none() {
            conventions.push(Convention::KvHeadsFromQueryHeads);
        }
        if geom.stated_head_dim.is_none() {
            conventions.push(Convention::HeadDimFromHiddenSize);
        }
    }

    let moe_layers = layers.iter().filter(|l| l.ffn == FfnKind::Moe).count();
    let stated = crate::numerics::from_config(&c, model_type, root_type, moe_layers, n_experts)?;
    conventions.extend(stated.conventions);

    silent_defaults(&c, model_type, root_type, &layers)?;
    crate::keys::foreign_layers(&c, named, &layers)?;
    crate::keys::closed(&c, model_type, root_type)?;

    let description = ModelDescription {
        layers,
        hidden_size,
        vocab_size,
        dtype,
        family: family_note.status,
        conventions,
        tppe: None,
        injections: Vec::new(),
        feature_levels: 0,
        numerics: stated.numerics,
        experts: stated.experts,
    };
    description.validate()?;
    Ok(Described {
        description,
        family: family_note,
        quantization: stated.quantization,
        stated_tie: c.bool_opt("tie_word_embeddings")?,
    })
}

/// Read a checkpoint configuration (`config.json` text) into the typed
/// description.
pub fn from_config_json(json: &str) -> Result<ModelDescription, OmError> {
    describe(&parse("config", json)?).map(|d| d.description)
}

/// What discovery knows about the family a configuration names.
pub fn family_of(json: &str) -> Result<FamilyNote, OmError> {
    describe(&parse("config", json)?).map(|d| d.family)
}
