//! Checkpoint config -> `ModelDesc` (ABI v2, per-layer geometry).
//! Evidence label: COMPONENT-TESTED against real configs on the owner's
//! machine; PROPOSED for real-model execution (no MLX executor yet).
//! Design: docs/RT_ABI_V2_DESIGN.md.
//!
//! Discovery is by **feature**, not by model name: it reads layer patterns
//! (`layer_types`, `hybrid_override_pattern`, `layers_block_type`,
//! `full_attention_interval`), per-layer geometry (`global_head_dim`,
//! `num_global_key_value_heads`), cross-layer KV sharing
//! (`num_kv_shared_layers`), per-layer-type RoPE (`rope_parameters` keyed by
//! layer type, `default` / `mrope` / `proportional`), NoPE
//! (`no_rope_layers`, `layer_rope_theta`), gated-delta and Mamba2 state
//! sizes. Anything it cannot represent exactly is refused with the feature
//! named; it never falls back to "every layer is full attention".
//!
//! A few facts live only in reference *model code*, never in the config.
//! They are collected in [`family_convention`] with the source each one was
//! read from (mlx-lm 0.32.3, installed with vllm-metal 0.33.0, 2026-11-18).
//!
//! Exactness notes:
//! - M-RoPE for text-only input is plain RoPE: all three position components
//!   equal the token position, so every frequency rotates by the same angle
//!   whichever section it belongs to (mlx-lm `initialize_rope` maps `mrope`
//!   to `nn.RoPE`). Sections must tile `rope_dims / 2`; that is checked.
//! - Executor-level transforms (q/k norms, logit soft-capping, per-layer
//!   input embeddings) are not geometry and are not part of the ABI.

use super::abi;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::ffi::CString;
use std::fmt;
use std::path::{Path, PathBuf};

/// Model descriptor in Rust form; mirrors `rt_model_desc` (ABI v3).
#[derive(Clone, Debug, PartialEq)]
pub struct ModelDesc {
    pub layers: Vec<abi::rt_layer_desc>,
    pub hidden_size: u32,
    pub vocab_size: u32,
    /// Per sequence: sum of `layers[i].state_bytes`.
    pub recurrent_state_bytes: u64,
    pub dtype: u32,
    /// Shared TPPE configuration, required iff a layer uses `RT_POS_TPPE`.
    pub tppe: Option<abi::rt_tppe_desc>,
    /// Checkpoint directory; `None` for the reference executor.
    pub weights_manifest: Option<PathBuf>,
    /// Manifest fingerprint (see [`discover`]); zero when there is no checkpoint.
    pub weights_sha256: [u8; 32],
    /// Per-layer continuous feature injection table (ABI v3; empty for text-only).
    pub injections: Vec<abi::rt_injection>,
    /// Number of feature levels referenced by `injections` (0 for text-only).
    pub feature_levels: u32,
}

/// Discovery failure with a human-readable reason.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoverError(pub String);

impl fmt::Display for DiscoverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "model discovery: {}", self.0)
    }
}

impl std::error::Error for DiscoverError {}

fn err<T>(message: impl Into<String>) -> Result<T, DiscoverError> {
    Err(DiscoverError(message.into()))
}

fn unsupported<T>(what: impl fmt::Display) -> Result<T, DiscoverError> {
    err(format!("unsupported: {what}"))
}

/// Owns the storage an `rt_model_desc` points into (layer array, manifest
/// path, TPPE desc, injection table). The pointers target heap buffers, so
/// moving this value does not invalidate them; it must outlive any engine.
pub struct RawModelDesc {
    _layers: Vec<abi::rt_layer_desc>,
    _injections: Vec<abi::rt_injection>,
    _manifest: Option<CString>,
    _tppe: Option<Box<abi::rt_tppe_desc>>,
    desc: abi::rt_model_desc,
}

// SAFETY: the raw pointers in `desc` point only into `_layers`, `_injections`,
// `_manifest` and `_tppe`, which this value owns and never mutates.
unsafe impl Send for RawModelDesc {}
// SAFETY: as above; shared access is read-only.
unsafe impl Sync for RawModelDesc {}

impl RawModelDesc {
    /// The descriptor; its pointers borrow `self`.
    pub fn raw(&self) -> &abi::rt_model_desc {
        &self.desc
    }
}

impl ModelDesc {
    /// Build the C descriptor. A manifest path containing an interior NUL
    /// (impossible on Unix filesystems) is passed as NULL.
    pub fn to_raw(&self) -> RawModelDesc {
        let layers = self.layers.clone();
        let injections = self.injections.clone();
        let manifest = self
            .weights_manifest
            .as_ref()
            .and_then(|p| CString::new(p.to_string_lossy().into_owned()).ok());
        let tppe = self.tppe.map(Box::new);
        let desc = abi::rt_model_desc {
            abi_version: abi::RT_ABI_VERSION,
            layer_count: layers.len() as u32,
            layers: if layers.is_empty() {
                std::ptr::null()
            } else {
                layers.as_ptr()
            },
            hidden_size: self.hidden_size,
            vocab_size: self.vocab_size,
            recurrent_state_bytes: self.recurrent_state_bytes,
            dtype: self.dtype,
            reserved0: 0,
            weights_manifest: manifest.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
            tppe: tppe.as_deref().map_or(std::ptr::null(), |t| t as *const _),
            weights_sha256: self.weights_sha256,
            injections: if injections.is_empty() {
                std::ptr::null()
            } else {
                injections.as_ptr()
            },
            injection_count: injections.len() as u32,
            feature_levels: self.feature_levels,
        };
        RawModelDesc {
            _layers: layers,
            _injections: injections,
            _manifest: manifest,
            _tppe: tppe,
            desc,
        }
    }

    /// True when any layer keeps recurrent state (needs snapshots).
    pub fn has_recurrent(&self) -> bool {
        self.layers.iter().any(|l| l.state_bytes > 0)
    }

    /// A/B helper: the same geometry with every RoPE layer switched to TPPE
    /// over the same rotary pairs (docs/RT_ROPE_TPPE_AB_PREREGISTRATION.md).
    pub fn with_tppe(&self, tppe: abi::rt_tppe_desc) -> ModelDesc {
        let mut m = self.clone();
        for l in &mut m.layers {
            if l.position_scheme == abi::RT_POS_ROPE {
                l.position_scheme = abi::RT_POS_TPPE;
                l.rope_theta = 0.0;
            }
        }
        m.tppe = Some(tppe);
        m
    }
}

/// The TPPE arm B of the RoPE/TPPE A/B: frozen recurrence (spec §2), zero
/// drives, `linear_log_v1` with start 0 / span 0.01 (tppe.rs test
/// constants), radial gain 0.05 and multiscale base 1e4 (tppe_pages.py).
pub fn frozen_tppe_arm_b() -> abi::rt_tppe_desc {
    abi::rt_tppe_desc {
        arm: abi::RT_TPPE_MULTISCALE_SPIRAL_V3,
        radial_law: abi::RT_TPPE_LINEAR_LOG_V1,
        omega_fast: 0.1,
        omega_slow: 0.05,
        coupling_fast: 0.3,
        coupling_slow: 0.15,
        drive_fast: 0.0,
        drive_slow: 0.0,
        radial_start: 0.0,
        radial_span: 0.01,
        radial_gain: 0.05,
        multiscale_base: 1e4,
    }
}

// ---------------------------------------------------------------------------
// Facts that live only in reference model code.
// ---------------------------------------------------------------------------

/// Per-family conventions not expressed in `config.json`. Each entry names the
/// mlx-lm 0.32.3 source it was read from. Families without an entry use the
/// config alone and the standard defaults (scale 1/sqrt(head_dim), RoPE on
/// every attention layer unless the config marks NoPE).
#[derive(Clone, Copy, Debug, Default)]
struct Convention {
    /// Fixed attention scale (replaces 1/sqrt(head_dim)).
    attn_scale: Option<f32>,
    /// Attention layers carry no positional rotation at all.
    attention_nope: bool,
    /// Multiply the attention scale by this config field (q scaled after a
    /// scaleless norm), with the reference code's default when it is absent.
    q_scale_field: Option<(&'static str, f64)>,
}

impl Convention {
    fn is_default(&self) -> bool {
        self.attn_scale.is_none() && !self.attention_nope && self.q_scale_field.is_none()
    }
}

fn family_convention(model_type: &str) -> Convention {
    match model_type {
        // gemma4_text.py `Attention.__init__`: `self.scale = 1.0` (q/k RMS-normed).
        "gemma4" | "gemma4_text" => Convention {
            attn_scale: Some(1.0),
            ..Default::default()
        },
        // nemotron_h.py `NemotronHAttention`: no rope module; sdpa on raw q/k.
        "nemotron_h" => Convention {
            attention_nope: true,
            ..Default::default()
        },
        // muse_glimmer.py: `q = rms_norm(q) * qk_scale_factor` (ModelArgs default
        // 3.87), then sdpa with `scale = head_dim ** -0.5`.
        "muse_glimmer" => Convention {
            q_scale_field: Some(("qk_scale_factor", 3.87)),
            ..Default::default()
        },
        _ => Convention::default(),
    }
}

// ---------------------------------------------------------------------------
// JSON field helpers. `Cfg` reads the text config first, then the root (mlx
// merges `text_config` over the root the same way).
// ---------------------------------------------------------------------------

struct Cfg<'a> {
    root: &'a Value,
    tc: &'a Value,
}

impl<'a> Cfg<'a> {
    fn get(&self, key: &str) -> Option<&'a Value> {
        match self.tc.get(key) {
            Some(Value::Null) | None => match self.root.get(key) {
                Some(Value::Null) => None,
                v => v,
            },
            v => v,
        }
    }
    fn u32_opt(&self, key: &str) -> Result<Option<u32>, DiscoverError> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => match v.as_u64() {
                Some(n) if n <= u32::MAX as u64 => Ok(Some(n as u32)),
                _ => err(format!(
                    "\"{key}\" must be a non-negative integer that fits u32, got {v}"
                )),
            },
        }
    }
    fn u32_req(&self, key: &str) -> Result<u32, DiscoverError> {
        self.u32_opt(key)?
            .ok_or_else(|| DiscoverError(format!("missing required field \"{key}\"")))
    }
    fn f64_opt(&self, key: &str) -> Result<Option<f64>, DiscoverError> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v
                .as_f64()
                .map(Some)
                .ok_or_else(|| DiscoverError(format!("\"{key}\" must be a number, got {v}"))),
        }
    }
    fn bool_opt(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(Value::as_bool)
    }
    fn str_opt(&self, key: &str) -> Option<&'a str> {
        self.get(key).and_then(Value::as_str)
    }
}

fn f64_in(obj: &Value, key: &str) -> Result<Option<f64>, DiscoverError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| DiscoverError(format!("\"{key}\" must be a number, got {v}"))),
    }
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
    fn type_name(self) -> &'static str {
        match self {
            Block::Full => "full_attention",
            Block::Sliding => "sliding_attention",
            Block::GatedDelta => "linear_attention",
            Block::Mamba2 => "mamba",
            Block::MlpDense => "mlp",
            Block::MlpMoe => "moe",
        }
    }
}

/// Nemotron-H style block characters / names (nemotron_h.py `_block_type_to_char`).
fn hybrid_block(c: &str) -> Option<Block> {
    match c {
        "*" | "attention" | "full_attention" => Some(Block::Full),
        "M" | "mamba" | "conv" => Some(Block::Mamba2),
        "-" | "mlp" => Some(Block::MlpDense),
        "E" | "moe" => Some(Block::MlpMoe),
        _ => None,
    }
}

fn pattern(c: &Cfg, n: usize) -> Result<Vec<Block>, DiscoverError> {
    let check_len = |v: Vec<Block>, what: &str| -> Result<Vec<Block>, DiscoverError> {
        if v.len() != n {
            return err(format!(
                "\"{what}\" describes {} layers but num_hidden_layers is {n}",
                v.len()
            ));
        }
        Ok(v)
    };
    if let Some(p) = c.get("hybrid_override_pattern") {
        let items: Vec<String> = match p {
            Value::String(s) => s.chars().map(|ch| ch.to_string()).collect(),
            Value::Array(a) => a
                .iter()
                .map(|x| x.as_str().unwrap_or("?").to_string())
                .collect(),
            _ => return err("\"hybrid_override_pattern\" must be a string or array"),
        };
        let mut out = Vec::with_capacity(items.len());
        for (i, s) in items.iter().enumerate() {
            out.push(hybrid_block(s).ok_or_else(|| {
                DiscoverError(format!(
                    "hybrid_override_pattern[{i}] = {s:?} is not a known block"
                ))
            })?);
        }
        return check_len(out, "hybrid_override_pattern");
    }
    if let Some(Value::Array(items)) = c.get("layers_block_type") {
        let mut out = Vec::with_capacity(items.len());
        for (i, it) in items.iter().enumerate() {
            let s = it.as_str().unwrap_or("?");
            out.push(hybrid_block(s).ok_or_else(|| {
                DiscoverError(format!(
                    "layers_block_type[{i}] = {s:?} is not a known block"
                ))
            })?);
        }
        return check_len(out, "layers_block_type");
    }
    if let Some(v) = c.get("layer_types") {
        let items = v
            .as_array()
            .ok_or_else(|| DiscoverError("\"layer_types\" must be an array".into()))?;
        let mut out = Vec::with_capacity(items.len());
        for (i, it) in items.iter().enumerate() {
            let s = it
                .as_str()
                .ok_or_else(|| DiscoverError(format!("layer_types[{i}] must be a string")))?;
            out.push(match s {
                "full_attention" => Block::Full,
                "sliding_attention" => Block::Sliding,
                "linear_attention" => Block::GatedDelta,
                other => {
                    return err(format!(
                        "layer_types[{i}] = \"{other}\" is not a known layer type"
                    ))
                }
            });
        }
        return check_len(out, "layer_types");
    }
    if let Some(interval) = c.u32_opt("full_attention_interval")? {
        if interval == 0 {
            return err("\"full_attention_interval\" must be >= 1");
        }
        return Ok((0..n)
            .map(|i| {
                if (i + 1) % interval as usize == 0 {
                    Block::Full
                } else {
                    Block::GatedDelta
                }
            })
            .collect());
    }
    // No explicit pattern: only a uniform full-attention stack is unambiguous.
    let window = c.u32_opt("sliding_window")?.unwrap_or(0);
    if window > 0 && c.bool_opt("use_sliding_window") != Some(false) {
        return unsupported("sliding_window without an explicit per-layer pattern (layer_types)");
    }
    Ok(vec![Block::Full; n])
}

// ---------------------------------------------------------------------------
// Per-layer RoPE.
// ---------------------------------------------------------------------------

/// RoPE parameters that apply to one layer type: `rope_parameters[type]` when
/// keyed by layer type, else the flat `rope_parameters` / `rope_scaling`.
fn rope_params_for<'a>(c: &Cfg<'a>, block: Block) -> Option<&'a Value> {
    for key in ["rope_parameters", "rope_scaling"] {
        if let Some(rp) = c.get(key).filter(|v| v.is_object()) {
            if rp.get("full_attention").is_some() || rp.get("sliding_attention").is_some() {
                return rp.get(block.type_name());
            }
            return Some(rp);
        }
    }
    None
}

fn set_rope(
    l: &mut abi::rt_layer_desc,
    c: &Cfg,
    block: Block,
    index: usize,
) -> Result<(), DiscoverError> {
    let rp = rope_params_for(c, block);
    let rope_type = rp
        .and_then(|p| p.get("rope_type").or_else(|| p.get("type")))
        .and_then(Value::as_str)
        .unwrap_or("default");
    let theta = match rp.map(|p| f64_in(p, "rope_theta")).transpose()?.flatten() {
        Some(t) => t,
        None => c.f64_opt("rope_theta")?.unwrap_or(10000.0),
    };
    if !(theta.is_finite() && theta > 0.0) {
        return err(format!(
            "layer {index}: rope_theta {theta} must be finite and > 0"
        ));
    }
    let factor = match rp
        .map(|p| f64_in(p, "partial_rotary_factor"))
        .transpose()?
        .flatten()
    {
        Some(f) => f,
        None => c.f64_opt("partial_rotary_factor")?.unwrap_or(1.0),
    };
    if !(factor > 0.0 && factor <= 1.0) {
        return err(format!(
            "layer {index}: partial_rotary_factor {factor} must be in (0, 1]"
        ));
    }
    let hd = l.head_dim;
    let interleaved = c.bool_opt("rope_traditional") == Some(true);
    match rope_type {
        "default" | "mrope" => {
            let dims = (hd as f64 * factor).round() as u32;
            if dims == 0 || !dims.is_multiple_of(2) {
                return err(format!(
                    "layer {index}: rope_dims = round(head_dim {hd} * partial_rotary_factor {factor}) = {dims} must be even and > 0"
                ));
            }
            l.rope_dims = dims;
            l.rope_freq_dims = dims;
            if interleaved {
                l.rope_layout = abi::RT_ROPE_INTERLEAVED;
                l.rope_split = 0;
            } else {
                l.rope_layout = abi::RT_ROPE_HALF_SPLIT;
                l.rope_split = dims / 2;
            }
            if let Some(section) = rp.and_then(|p| p.get("mrope_section")) {
                let parts = section
                    .as_array()
                    .ok_or_else(|| DiscoverError("mrope_section must be an array".into()))?;
                let mut total: u64 = 0;
                for (i, v) in parts.iter().enumerate() {
                    total = total.saturating_add(v.as_u64().ok_or_else(|| {
                        DiscoverError(format!("mrope_section[{i}] must be a non-negative integer"))
                    })?);
                }
                if total != u64::from(dims / 2) {
                    return err(format!(
                        "sum(mrope_section) = {total} must equal rope_dims / 2 = {}",
                        dims / 2
                    ));
                }
            }
        }
        "proportional" => {
            // mlx-lm rope_utils.py ProportionalRoPE: rotated_dims = int(dims * prf),
            // freqs = factor * base ** (arange(0, rotated, 2) / dims) over the full
            // head_dim, pairs (i, i + dims/2) (non-traditional).
            let scale = rp
                .map(|p| f64_in(p, "factor"))
                .transpose()?
                .flatten()
                .unwrap_or(1.0);
            if scale != 1.0 {
                return unsupported(format!(
                    "layer {index}: proportional RoPE factor {scale} != 1"
                ));
            }
            if interleaved {
                return unsupported(format!("layer {index}: traditional proportional RoPE"));
            }
            let dims = (hd as f64 * factor) as u32;
            if dims == 0 || !dims.is_multiple_of(2) || !hd.is_multiple_of(2) {
                return err(format!(
                    "layer {index}: proportional rotated dims {dims} must be even and > 0"
                ));
            }
            l.rope_dims = dims;
            l.rope_split = hd / 2;
            l.rope_freq_dims = hd;
            l.rope_layout = abi::RT_ROPE_HALF_SPLIT;
        }
        other => return unsupported(format!("RoPE scaling type \"{other}\"")),
    }
    l.position_scheme = abi::RT_POS_ROPE;
    l.rope_theta = theta as f32;
    Ok(())
}

/// NoPE markers: `no_rope_layers[i] == 0` (SmolLM3 / Llama 4 / Muse
/// convention: 1 = rotate) or `layer_rope_theta[i] == 0`.
fn layer_is_nope(c: &Cfg, i: usize) -> Result<bool, DiscoverError> {
    if let Some(v) = c.get("no_rope_layers") {
        let a = v
            .as_array()
            .ok_or_else(|| DiscoverError("\"no_rope_layers\" must be an array".into()))?;
        let f = a
            .get(i)
            .ok_or_else(|| DiscoverError(format!("no_rope_layers has no entry for layer {i}")))?;
        return Ok(f.as_u64() == Some(0) || f.as_bool() == Some(false));
    }
    if let Some(v) = c.get("layer_rope_theta") {
        let a = v
            .as_array()
            .ok_or_else(|| DiscoverError("\"layer_rope_theta\" must be an array".into()))?;
        let t = a.get(i).and_then(Value::as_f64).ok_or_else(|| {
            DiscoverError(format!(
                "layer_rope_theta has no numeric entry for layer {i}"
            ))
        })?;
        return Ok(t == 0.0);
    }
    Ok(false)
}

// ---------------------------------------------------------------------------
// Recurrent state sizes (f32 state, bytes).
// ---------------------------------------------------------------------------

/// Gated delta: recurrent matrix `Hv * Dk * Dv` plus conv history
/// `(K - 1) * (2 * Hk * Dk + Hv * Dv)`.
fn gated_delta_bytes(c: &Cfg) -> Result<u64, DiscoverError> {
    let need = |key: &str| -> Result<u64, DiscoverError> {
        c.u32_opt(key)?.map(u64::from).ok_or_else(|| {
            DiscoverError(format!(
                "linear-attention layers present but \"{key}\" is missing"
            ))
        })
    };
    let (hk, hv, dk, dv, k) = (
        need("linear_num_key_heads")?,
        need("linear_num_value_heads")?,
        need("linear_key_head_dim")?,
        need("linear_value_head_dim")?,
        need("linear_conv_kernel_dim")?,
    );
    if k == 0 {
        return err("\"linear_conv_kernel_dim\" must be >= 1");
    }
    Ok((hv * dk * dv + (k - 1) * (2 * hk * dk + hv * dv)) * 4)
}

/// Mamba2 (nemotron_h.py `NemotronHMamba2Mixer`): SSM state `H * P * N` plus
/// conv history `(K - 1) * conv_dim`, `conv_dim = H * P + 2 * G * N`.
fn mamba2_bytes(c: &Cfg) -> Result<u64, DiscoverError> {
    let need = |key: &str| -> Result<u64, DiscoverError> {
        c.u32_opt(key)?
            .map(u64::from)
            .ok_or_else(|| DiscoverError(format!("Mamba2 layers present but \"{key}\" is missing")))
    };
    let (h, p, n, g, k) = (
        need("mamba_num_heads")?,
        need("mamba_head_dim")?,
        need("ssm_state_size")?,
        need("n_groups")?,
        need("conv_kernel")?,
    );
    if k == 0 || g == 0 || h % g != 0 {
        return err("Mamba2: conv_kernel >= 1 and n_groups dividing mamba_num_heads required");
    }
    Ok((h * p * n + (k - 1) * (h * p + 2 * g * n)) * 4)
}

// ---------------------------------------------------------------------------
// Discovery.
// ---------------------------------------------------------------------------

/// Refuse configs that use a mechanism ABI v2 cannot represent.
fn reject_unrepresentable(c: &Cfg) -> Result<(), DiscoverError> {
    let archs: Vec<&str> = c
        .root
        .get("architectures")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    if archs.is_empty() {
        return err("\"architectures\" is required to confirm a causal decoder");
    }
    if !archs
        .iter()
        .any(|a| a.ends_with("ForCausalLM") || a.ends_with("ForConditionalGeneration"))
    {
        return unsupported(format!(
            "{archs:?} is not a causal language model (encoder or embedding head)"
        ));
    }
    if c.bool_opt("is_decoder") == Some(false) || c.bool_opt("is_encoder_decoder") == Some(true) {
        return unsupported("encoder or encoder-decoder model");
    }
    if c.bool_opt("attention_k_eq_v") == Some(true) {
        return unsupported("attention_k_eq_v (keys reused as values)");
    }
    for key in ["mamba_d_state", "state_size", "d_state", "mamba_expand"] {
        if c.get(key).is_some() {
            return unsupported(format!(
                "SSM layout other than Mamba2 as in Nemotron-H ({key})"
            ));
        }
    }
    if c.bool_opt("use_sliding_window") == Some(true) && c.get("layer_types").is_none() {
        return unsupported("use_sliding_window without per-layer layer_types");
    }
    Ok(())
}

/// Parse a checkpoint `config.json`. `weights_manifest` is `None` and
/// `weights_sha256` is zero; [`discover`] fills both.
pub fn from_config_json(json: &str) -> Result<ModelDesc, DiscoverError> {
    let root: Value =
        serde_json::from_str(json).map_err(|e| DiscoverError(format!("invalid JSON: {e}")))?;
    if !root.is_object() {
        return err("config must be a JSON object");
    }
    let tc: &Value = match root.get("text_config") {
        Some(v) if v.is_object() => v,
        Some(_) => return err("\"text_config\" must be an object"),
        None => &root,
    };
    let c = Cfg { root: &root, tc };
    reject_unrepresentable(&c)?;
    // Text-config model_type first (e.g. gemma4_text), then the root's.
    let model_type = c.str_opt("model_type").unwrap_or("");
    let root_type = c
        .root
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or("");
    let mut conv = family_convention(model_type);
    if conv.is_default() {
        conv = family_convention(root_type);
    }

    let n_layers = c.u32_req("num_hidden_layers")?;
    if n_layers == 0 {
        return err("\"num_hidden_layers\" must be >= 1");
    }
    let n = n_layers as usize;
    let hidden_size = c.u32_req("hidden_size")?;
    let vocab_size = c.u32_req("vocab_size")?;
    if hidden_size == 0 || vocab_size == 0 {
        return err("\"hidden_size\" and \"vocab_size\" must be >= 1");
    }
    let blocks = pattern(&c, n)?;
    let has_attention = blocks
        .iter()
        .any(|b| matches!(b, Block::Full | Block::Sliding));

    // Attention geometry.
    let q_heads = if has_attention {
        c.u32_req("num_attention_heads")?
    } else {
        0
    };
    let kv_heads = c.u32_opt("num_key_value_heads")?.unwrap_or(q_heads);
    let global_kv = c.u32_opt("num_global_key_value_heads")?;
    let head_dim = match c.u32_opt("head_dim")? {
        Some(d) => d,
        None if has_attention => {
            if q_heads == 0 || !hidden_size.is_multiple_of(q_heads) {
                return err(format!(
                    "hidden_size {hidden_size} is not divisible by num_attention_heads {q_heads}"
                ));
            }
            hidden_size / q_heads
        }
        None => 0,
    };
    let global_head_dim = c.u32_opt("global_head_dim")?;
    let window = c.u32_opt("sliding_window")?.unwrap_or(0);
    let q_scale = match conv.q_scale_field {
        Some((field, default)) => c.f64_opt(field)?.unwrap_or(default),
        None => 1.0,
    };
    if !(q_scale.is_finite() && q_scale > 0.0) {
        return err(format!(
            "attention q scale {q_scale} must be finite and > 0"
        ));
    }

    // MLP kinds.
    let n_experts = ["num_experts", "num_local_experts", "n_routed_experts"]
        .iter()
        .find_map(|k| c.u32_opt(k).ok().flatten())
        .unwrap_or(0);
    let mlp_only: Vec<u64> = c
        .get("mlp_only_layers")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_u64).collect())
        .unwrap_or_default();
    let hybrid = c.get("hybrid_override_pattern").is_some() || c.get("layers_block_type").is_some();
    let mixer_mlp = |i: usize| -> u32 {
        if hybrid {
            abi::RT_MLP_NONE // Nemotron-H blocks are mixer-only or MLP-only
        } else if n_experts > 0 && !mlp_only.contains(&(i as u64)) {
            abi::RT_MLP_MOE
        } else {
            abi::RT_MLP_DENSE
        }
    };

    // Cross-layer KV sharing (gemma4_text.py `previous_kvs`): the last M layers
    // reuse the KV of the last earlier layer with the same layer type.
    let shared = c.u32_opt("num_kv_shared_layers")?.unwrap_or(0) as usize;
    if shared >= n && shared > 0 {
        return err(format!(
            "num_kv_shared_layers {shared} must be < num_hidden_layers {n}"
        ));
    }
    let first_shared = n - shared;

    let mut layers = Vec::with_capacity(n);
    let mut state_total: u64 = 0;
    for (i, &block) in blocks.iter().enumerate() {
        let mut l = abi::rt_layer_desc {
            mlp_kind: mixer_mlp(i),
            ..Default::default()
        };
        match block {
            Block::Full | Block::Sliding => {
                l.kind = if block == Block::Sliding {
                    abi::RT_LAYER_SLIDING_ATTENTION
                } else {
                    abi::RT_LAYER_FULL_ATTENTION
                };
                if block == Block::Sliding {
                    if window == 0 {
                        return err(format!(
                            "layer {i} is sliding_attention but \"sliding_window\" is missing or 0"
                        ));
                    }
                    l.window = window;
                }
                l.q_heads = q_heads;
                l.kv_heads = if block == Block::Full {
                    global_kv.unwrap_or(kv_heads)
                } else {
                    kv_heads
                };
                l.head_dim = if block == Block::Full {
                    global_head_dim.unwrap_or(head_dim)
                } else {
                    head_dim
                };
                if l.q_heads == 0
                    || l.kv_heads == 0
                    || l.head_dim == 0
                    || !l.q_heads.is_multiple_of(l.kv_heads)
                {
                    return err(format!(
                        "layer {i}: num_attention_heads {} must be a positive multiple of num_key_value_heads {}",
                        l.q_heads, l.kv_heads
                    ));
                }
                l.attn_scale = match conv.attn_scale {
                    Some(s) => s,
                    None => (q_scale / (l.head_dim as f64).sqrt()) as f32,
                };
                if !(conv.attention_nope || layer_is_nope(&c, i)?) {
                    set_rope(&mut l, &c, block, i)?;
                }
                if i >= first_shared {
                    let src = (0..first_shared)
                        .rev()
                        .find(|&j| blocks[j] == block)
                        .ok_or_else(|| {
                            DiscoverError(format!(
                                "layer {i} shares KV but no earlier {} layer exists",
                                block.type_name()
                            ))
                        })?;
                    l.kv_source = src as i32;
                }
            }
            Block::GatedDelta => {
                l.kind = abi::RT_LAYER_GATED_DELTA;
                l.state_bytes = gated_delta_bytes(&c)?;
            }
            Block::Mamba2 => {
                l.kind = abi::RT_LAYER_MAMBA2;
                l.state_bytes = mamba2_bytes(&c)?;
            }
            Block::MlpDense | Block::MlpMoe => {
                l.kind = abi::RT_LAYER_MLP_ONLY;
                l.mlp_kind = if block == Block::MlpMoe {
                    abi::RT_MLP_MOE
                } else {
                    abi::RT_MLP_DENSE
                };
            }
        }
        state_total = state_total
            .checked_add(l.state_bytes)
            .ok_or_else(|| DiscoverError("recurrent state size overflows u64".into()))?;
        layers.push(l);
    }

    let dtype = match c.str_opt("torch_dtype").or_else(|| c.str_opt("dtype")) {
        Some("bfloat16") => abi::RT_DTYPE_BF16,
        Some("float16") => abi::RT_DTYPE_F16,
        Some("float32") | None => abi::RT_DTYPE_F32,
        Some(other) => return err(format!("unsupported dtype \"{other}\"")),
    };

    Ok(ModelDesc {
        layers,
        hidden_size,
        vocab_size,
        recurrent_state_bytes: state_total,
        dtype,
        tppe: None,
        weights_manifest: None,
        weights_sha256: [0u8; 32],
        injections: Vec::new(),
        feature_levels: 0,
    })
}

/// Discover a checkpoint directory: parse `dir/config.json`, set
/// `weights_manifest = Some(dir)`, and compute `weights_sha256`.
///
/// `weights_sha256` is a **manifest fingerprint, not a content hash of the
/// weights**: SHA-256 over the `config.json` bytes, then, for each
/// `*.safetensors` file in `dir` sorted by file name, the name's UTF-8 bytes,
/// a `0u8` separator and the file size as a little-endian `u64`. It detects
/// renamed, added, removed or resized shards and config edits; it does not
/// detect same-size in-place byte changes. Use [`discover_identified`] for the
/// full content identity.
pub fn discover(checkpoint_dir: &Path) -> Result<ModelDesc, DiscoverError> {
    let config_path = checkpoint_dir.join("config.json");
    let config_bytes = std::fs::read(&config_path)
        .map_err(|e| DiscoverError(format!("read {}: {e}", config_path.display())))?;
    let config_str = std::str::from_utf8(&config_bytes)
        .map_err(|e| DiscoverError(format!("{} is not UTF-8: {e}", config_path.display())))?;
    let mut model = from_config_json(config_str)?;

    let entries = std::fs::read_dir(checkpoint_dir)
        .map_err(|e| DiscoverError(format!("list {}: {e}", checkpoint_dir.display())))?;
    let mut shards: Vec<(String, u64)> = Vec::new();
    for entry in entries {
        let entry =
            entry.map_err(|e| DiscoverError(format!("list {}: {e}", checkpoint_dir.display())))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.ends_with(".safetensors") {
            continue;
        }
        let meta = entry
            .metadata()
            .map_err(|e| DiscoverError(format!("stat {name}: {e}")))?;
        if meta.is_file() {
            shards.push((name, meta.len()));
        }
    }
    shards.sort();

    let mut hasher = Sha256::new();
    hasher.update(&config_bytes);
    for (name, size) in &shards {
        hasher.update(name.as_bytes());
        hasher.update([0u8]);
        hasher.update(size.to_le_bytes());
    }
    model.weights_sha256 = hasher.finalize().into();
    model.weights_manifest = Some(checkpoint_dir.to_path_buf());
    Ok(model)
}

/// Decode a 64-character hex SHA-256 identity.
pub fn identity_bytes(hex: &str) -> Result<[u8; 32], DiscoverError> {
    let bytes = hex.as_bytes();
    if bytes.len() != 64 {
        return err(format!(
            "identity must be 64 hex characters, got {}",
            bytes.len()
        ));
    }
    let nibble = |c: u8| -> Result<u8, DiscoverError> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => err(format!("identity contains non-hex byte {c:#04x}")),
        }
    };
    let mut out = [0u8; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = (nibble(bytes[2 * i])? << 4) | nibble(bytes[2 * i + 1])?;
    }
    Ok(out)
}

/// Tiny model for the reference executor: `[attention, attention, gated
/// delta, attention]`, dense; hidden 32, vocab 512, 4 query / 2 KV heads of
/// dim 8, RoPE theta 10000 over 8 dims (interleaved pairs, as ABI v1), 256
/// state bytes, f32, no manifest.
pub fn reference_test_model() -> ModelDesc {
    let attn = abi::rt_layer_desc {
        kind: abi::RT_LAYER_FULL_ATTENTION,
        mlp_kind: abi::RT_MLP_DENSE,
        position_scheme: abi::RT_POS_ROPE,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 8,
        rope_dims: 8,
        rope_split: 0,
        rope_freq_dims: 8,
        rope_layout: abi::RT_ROPE_INTERLEAVED,
        kv_source: -1,
        rope_theta: 10000.0,
        attn_scale: 1.0 / 8f32.sqrt(),
        ..Default::default()
    };
    let rec = abi::rt_layer_desc {
        kind: abi::RT_LAYER_GATED_DELTA,
        mlp_kind: abi::RT_MLP_DENSE,
        state_bytes: 256,
        ..Default::default()
    };
    ModelDesc {
        layers: vec![attn, attn, rec, attn],
        hidden_size: 32,
        vocab_size: 512,
        recurrent_state_bytes: 256,
        dtype: abi::RT_DTYPE_F32,
        tppe: None,
        weights_manifest: None,
        weights_sha256: [0u8; 32],
        injections: Vec::new(),
        feature_levels: 0,
    }
}

// ---------------------------------------------------------------------------
// Real-weight descriptor (`rt_weights_desc`; docs/RT_MOE_E2E_DESIGN.md).
// ---------------------------------------------------------------------------

/// Per-module quantization override (`rt_quant_rule`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantRule {
    pub module: String,
    pub group_size: u32,
    pub bits: u32,
}

/// Rust form of `rt_weights_desc`.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightsDesc {
    pub tensor_naming: u32,
    pub shards: Vec<PathBuf>,
    pub prefix: String,
    pub quant_group_size: u32,
    pub quant_bits: u32,
    /// Sorted by module path.
    pub quant_rules: Vec<QuantRule>,
    pub norm_eps: f32,
    pub attn_output_gate: bool,
    pub attn_qk_norm: bool,
    pub moe_experts: u32,
    pub moe_top_k: u32,
    pub moe_intermediate: u32,
    pub moe_shared_intermediate: u32,
    pub moe_norm_topk_prob: bool,
    pub gd_key_heads: u32,
    pub gd_value_heads: u32,
    pub gd_key_dim: u32,
    pub gd_value_dim: u32,
    pub gd_conv_kernel: u32,
    pub tie_embeddings: bool,
}

/// Owned C form of a [`WeightsDesc`]. `raw()` points into heap buffers owned
/// here; moving this value does not move them.
pub struct RawWeightsDesc {
    _strings: Vec<CString>,
    _shards: Vec<*const std::os::raw::c_char>,
    _rules: Vec<abi::rt_quant_rule>,
    desc: abi::rt_weights_desc,
}

impl RawWeightsDesc {
    pub fn raw(&self) -> &abi::rt_weights_desc {
        &self.desc
    }
}

fn cstring(s: &str) -> Result<CString, DiscoverError> {
    CString::new(s).map_err(|_| DiscoverError(format!("string contains NUL: {s:?}")))
}

impl WeightsDesc {
    pub fn to_raw(&self) -> Result<RawWeightsDesc, DiscoverError> {
        let mut strings = Vec::new();
        let mut shards = Vec::new();
        for p in &self.shards {
            let s = cstring(&p.to_string_lossy())?;
            shards.push(s.as_ptr());
            strings.push(s);
        }
        let mut rules = Vec::new();
        for r in &self.quant_rules {
            let s = cstring(&r.module)?;
            rules.push(abi::rt_quant_rule {
                module: s.as_ptr(),
                group_size: r.group_size,
                bits: r.bits,
            });
            strings.push(s);
        }
        let prefix = cstring(&self.prefix)?;
        let prefix_ptr = prefix.as_ptr();
        strings.push(prefix);
        let desc = abi::rt_weights_desc {
            abi_version: abi::RT_ABI_VERSION,
            tensor_naming: self.tensor_naming,
            shard_count: shards.len() as u32,
            quant_rule_count: rules.len() as u32,
            shards: shards.as_ptr(),
            quant_rules: if rules.is_empty() {
                std::ptr::null()
            } else {
                rules.as_ptr()
            },
            prefix: prefix_ptr,
            quant_group_size: self.quant_group_size,
            quant_bits: self.quant_bits,
            norm_eps: self.norm_eps,
            attn_output_gate: self.attn_output_gate as u32,
            attn_qk_norm: self.attn_qk_norm as u32,
            moe_experts: self.moe_experts,
            moe_top_k: self.moe_top_k,
            moe_intermediate: self.moe_intermediate,
            moe_shared_intermediate: self.moe_shared_intermediate,
            moe_norm_topk_prob: self.moe_norm_topk_prob as u32,
            gd_key_heads: self.gd_key_heads,
            gd_value_heads: self.gd_value_heads,
            gd_key_dim: self.gd_key_dim,
            gd_value_dim: self.gd_value_dim,
            gd_conv_kernel: self.gd_conv_kernel,
            tie_embeddings: self.tie_embeddings as u32,
        };
        Ok(RawWeightsDesc {
            _strings: strings,
            _shards: shards,
            _rules: rules,
            desc,
        })
    }
}

/// model_types whose tensors follow mlx-lm `qwen3_next` / `qwen3_5` naming.
const QWEN3_NEXT_TYPES: &[&str] = &[
    "qwen3_next",
    "qwen3_5",
    "qwen3_5_text",
    "qwen3_5_moe",
    "qwen3_5_moe_text",
];

/// Build the weights descriptor from `config.json` text, the checkpoint's
/// tensor names and its shard paths. Pure (no file IO); see [`discover_weights`].
pub fn weights_from_config(
    config_json: &str,
    tensor_names: &[String],
    shards: Vec<PathBuf>,
) -> Result<WeightsDesc, DiscoverError> {
    let root: Value = serde_json::from_str(config_json)
        .map_err(|e| DiscoverError(format!("invalid JSON: {e}")))?;
    let tc: &Value = match root.get("text_config") {
        Some(v) if v.is_object() => v,
        Some(_) => return err("\"text_config\" must be an object"),
        None => &root,
    };
    let c = Cfg { root: &root, tc };
    let model_type = c.str_opt("model_type").unwrap_or("");
    let root_type = root.get("model_type").and_then(Value::as_str).unwrap_or("");
    if !QWEN3_NEXT_TYPES.contains(&model_type) && !QWEN3_NEXT_TYPES.contains(&root_type) {
        return unsupported(format!(
            "real-weight tensor naming for model_type {model_type:?} / {root_type:?}"
        ));
    }
    if c.u32_opt("decoder_sparse_step")?.is_some_and(|s| s != 1) {
        return unsupported("decoder_sparse_step != 1 (dense layers between MoE layers)");
    }
    if c.get("mlp_only_layers")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty())
    {
        return unsupported("mlp_only_layers (dense layers between MoE layers)");
    }
    let prefix = if tensor_names
        .iter()
        .any(|n| n.starts_with("language_model.model."))
    {
        "language_model."
    } else if tensor_names.iter().any(|n| n.starts_with("model.layers.")) {
        ""
    } else {
        return err("tensor names follow neither \"language_model.model.\" nor \"model.\"");
    };
    let probe = format!("{prefix}model.layers.0.input_layernorm.weight");
    if !tensor_names.contains(&probe) {
        return err(format!("tensor {probe} not found"));
    }
    if shards.is_empty() {
        return err("no .safetensors shards");
    }

    let q = match root
        .get("quantization")
        .or_else(|| root.get("quantization_config"))
    {
        Some(Value::Object(m)) => m,
        _ => {
            return unsupported(
                "unquantized checkpoints (this slice needs affine-quantized linears)",
            )
        }
    };
    let mode_ok = |v: &Value| {
        v.get("mode")
            .and_then(Value::as_str)
            .is_none_or(|m| m == "affine")
    };
    if !mode_ok(&Value::Object(q.clone())) {
        return unsupported(format!("quantization mode {:?}", q.get("mode")));
    }
    let u32_of = |v: Option<&Value>, what: &str| -> Result<u32, DiscoverError> {
        v.and_then(Value::as_u64)
            .filter(|n| *n <= u32::MAX as u64)
            .map(|n| n as u32)
            .ok_or_else(|| DiscoverError(format!("quantization: \"{what}\" missing or invalid")))
    };
    let group = u32_of(q.get("group_size"), "group_size")?;
    let bits = u32_of(q.get("bits"), "bits")?;
    let mut rules = Vec::new();
    for (module, v) in q {
        if !v.is_object() {
            continue;
        }
        if !mode_ok(v) {
            return unsupported(format!("quantization mode {:?} on {module}", v.get("mode")));
        }
        let g = match v.get("group_size") {
            Some(x) => u32_of(Some(x), "group_size")?,
            None => group,
        };
        let b = match v.get("bits") {
            Some(x) => u32_of(Some(x), "bits")?,
            None => bits,
        };
        rules.push(QuantRule {
            module: module.clone(),
            group_size: g,
            bits: b,
        });
    }
    rules.sort_by(|a, b| a.module.cmp(&b.module));

    let opt = |key: &str| c.u32_opt(key).map(|v| v.unwrap_or(0));
    Ok(WeightsDesc {
        tensor_naming: abi::RT_TENSORS_SAFETENSORS_V1,
        shards,
        prefix: prefix.to_string(),
        quant_group_size: group,
        quant_bits: bits,
        quant_rules: rules,
        norm_eps: c.f64_opt("rms_norm_eps")?.unwrap_or(1e-6) as f32,
        attn_output_gate: c.bool_opt("attn_output_gate").unwrap_or(true),
        attn_qk_norm: true,
        moe_experts: opt("num_experts")?,
        moe_top_k: opt("num_experts_per_tok")?,
        moe_intermediate: opt("moe_intermediate_size")?,
        moe_shared_intermediate: opt("shared_expert_intermediate_size")?,
        // mlx-lm defaults differ by family: qwen3_5* True, qwen3_next False.
        moe_norm_topk_prob: c
            .bool_opt("norm_topk_prob")
            .unwrap_or(model_type != "qwen3_next" && root_type != "qwen3_next"),
        gd_key_heads: opt("linear_num_key_heads")?,
        gd_value_heads: opt("linear_num_value_heads")?,
        gd_key_dim: opt("linear_key_head_dim")?,
        gd_value_dim: opt("linear_value_head_dim")?,
        gd_conv_kernel: opt("linear_conv_kernel_dim")?,
        tie_embeddings: c.bool_opt("tie_word_embeddings").unwrap_or(false),
    })
}

/// Tensor names in one safetensors file, from its header only.
fn safetensors_names(path: &Path) -> Result<Vec<String>, DiscoverError> {
    use std::io::Read;
    let io = |e: std::io::Error| DiscoverError(format!("read {}: {e}", path.display()));
    let mut f = std::fs::File::open(path).map_err(io)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len).map_err(io)?;
    let n = u64::from_le_bytes(len);
    if n > 256 << 20 {
        return err(format!(
            "{}: safetensors header of {n} bytes",
            path.display()
        ));
    }
    let mut header = vec![0u8; n as usize];
    f.read_exact(&mut header).map_err(io)?;
    let v: Value = serde_json::from_slice(&header)
        .map_err(|e| DiscoverError(format!("{}: header: {e}", path.display())))?;
    Ok(v.as_object()
        .map(|m| m.keys().filter(|k| *k != "__metadata__").cloned().collect())
        .unwrap_or_default())
}

/// Read `config.json` and `model.safetensors.index.json` (or every shard
/// header when there is no index) and build the weights descriptor.
pub fn discover_weights(checkpoint_dir: &Path) -> Result<WeightsDesc, DiscoverError> {
    let read = |p: &Path| {
        std::fs::read_to_string(p).map_err(|e| DiscoverError(format!("read {}: {e}", p.display())))
    };
    let config = read(&checkpoint_dir.join("config.json"))?;
    let index_path = checkpoint_dir.join("model.safetensors.index.json");
    let (names, files): (Vec<String>, Vec<String>) = if index_path.is_file() {
        let index: Value = serde_json::from_str(&read(&index_path)?)
            .map_err(|e| DiscoverError(format!("{}: {e}", index_path.display())))?;
        let map = index
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| DiscoverError(format!("{}: no weight_map", index_path.display())))?;
        let mut files: Vec<String> = map
            .values()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect();
        files.sort();
        files.dedup();
        (map.keys().cloned().collect(), files)
    } else {
        let mut files = Vec::new();
        let entries = std::fs::read_dir(checkpoint_dir)
            .map_err(|e| DiscoverError(format!("list {}: {e}", checkpoint_dir.display())))?;
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.ends_with(".safetensors") {
                files.push(name);
            }
        }
        files.sort();
        let mut names = Vec::new();
        for f in &files {
            names.extend(safetensors_names(&checkpoint_dir.join(f))?);
        }
        (names, files)
    };
    let mut shards = Vec::new();
    for f in files {
        if f.contains('/') || f.contains("..") {
            return err(format!("shard name {f:?} leaves the checkpoint directory"));
        }
        let p = checkpoint_dir.join(&f);
        if !p.is_file() {
            return err(format!("shard {} is missing", p.display()));
        }
        shards.push(p);
    }
    weights_from_config(&config, &names, shards)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(path_json: &str) -> ModelDesc {
        from_config_json(path_json).unwrap_or_else(|e| panic!("{e}"))
    }

    fn rejects(json: &str, needle: &str) {
        match from_config_json(json) {
            Ok(m) => panic!(
                "accepted ({} layers) but should be rejected for {needle}",
                m.layers.len()
            ),
            Err(e) => assert!(e.0.contains(needle), "wrong reason: {}", e.0),
        }
    }

    fn kinds(m: &ModelDesc) -> Vec<u32> {
        m.layers.iter().map(|l| l.kind).collect()
    }

    // ---- real configs from the owner's machine (architecture fields only) ----

    #[test]
    fn qwen3_6_moe_hybrid() {
        let m = parse(include_str!("testdata/qwen3_6_moe_text_config.json"));
        assert_eq!(m.layers.len(), 40);
        for (i, l) in m.layers.iter().enumerate() {
            if (i + 1) % 4 == 0 {
                assert_eq!(l.kind, abi::RT_LAYER_FULL_ATTENTION, "layer {i}");
                assert_eq!((l.q_heads, l.kv_heads, l.head_dim), (16, 2, 256));
                assert_eq!(l.position_scheme, abi::RT_POS_ROPE);
                // partial 0.25 of 256 = 64 rotated dims, Qwen half-split over them
                assert_eq!((l.rope_dims, l.rope_split, l.rope_freq_dims), (64, 32, 64));
                assert_eq!(l.rope_layout, abi::RT_ROPE_HALF_SPLIT);
                assert_eq!(l.rope_theta, 1e7);
                assert!((l.attn_scale - 1.0 / 16.0).abs() < 1e-7);
            } else {
                assert_eq!(l.kind, abi::RT_LAYER_GATED_DELTA, "layer {i}");
                // per layer: 32*128*128 + 3*(2*16*128 + 32*128) floats = 548864 -> bytes
                assert_eq!(l.state_bytes, 548_864 * 4);
            }
            assert_eq!(l.mlp_kind, abi::RT_MLP_MOE);
            assert_eq!(l.kv_source, -1);
        }
        assert_eq!(m.recurrent_state_bytes, 30 * 548_864 * 4);
        assert_eq!(m.dtype, abi::RT_DTYPE_BF16);
    }

    #[test]
    fn nemotron_h_hybrid_mamba2() {
        let m = parse(include_str!("testdata/nemotron_h_30b_a3b.json"));
        let pat = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
        assert_eq!(m.layers.len(), pat.len());
        // Mamba2 state: 64*64*128 + 3*(64*64 + 2*8*128) = 524288 + 18432 = 542720 floats
        for (l, ch) in m.layers.iter().zip(pat.chars()) {
            match ch {
                'M' => {
                    assert_eq!(l.kind, abi::RT_LAYER_MAMBA2);
                    assert_eq!(l.state_bytes, 542_720 * 4);
                    assert_eq!(l.mlp_kind, abi::RT_MLP_NONE);
                }
                '*' => {
                    assert_eq!(l.kind, abi::RT_LAYER_FULL_ATTENTION);
                    assert_eq!((l.q_heads, l.kv_heads, l.head_dim), (32, 2, 128));
                    assert_eq!(
                        l.position_scheme,
                        abi::RT_POS_NONE,
                        "Nemotron-H attention is NoPE"
                    );
                    assert_eq!(l.mlp_kind, abi::RT_MLP_NONE);
                }
                'E' => {
                    assert_eq!(l.kind, abi::RT_LAYER_MLP_ONLY);
                    assert_eq!(l.mlp_kind, abi::RT_MLP_MOE);
                }
                _ => unreachable!(),
            }
        }
        let mamba = pat.chars().filter(|&c| c == 'M').count() as u64;
        assert_eq!(m.recurrent_state_bytes, mamba * 542_720 * 4);
    }

    #[test]
    fn gemma4_per_layer_geometry_kv_sharing_and_proportional_rope() {
        let m = parse(include_str!("testdata/gemma4_e4b.json"));
        assert_eq!(m.layers.len(), 42);
        let first_shared = 42 - 18;
        for (i, l) in m.layers.iter().enumerate() {
            assert_eq!(l.attn_scale, 1.0, "gemma4 convention: scale 1.0");
            if l.kind == abi::RT_LAYER_FULL_ATTENTION {
                assert_eq!((l.q_heads, l.kv_heads, l.head_dim), (8, 2, 512));
                // proportional: 0.25 * 512 = 128 rotated dims, pairs (i, i+256), exponent over 512
                assert_eq!(
                    (l.rope_dims, l.rope_split, l.rope_freq_dims),
                    (128, 256, 512)
                );
                assert_eq!(l.rope_theta, 1e6);
            } else {
                assert_eq!(l.kind, abi::RT_LAYER_SLIDING_ATTENTION);
                assert_eq!(
                    (l.q_heads, l.kv_heads, l.head_dim, l.window),
                    (8, 2, 256, 512)
                );
                assert_eq!(
                    (l.rope_dims, l.rope_split, l.rope_freq_dims),
                    (256, 128, 256)
                );
                assert_eq!(l.rope_theta, 1e4);
            }
            if i < first_shared {
                assert_eq!(l.kv_source, -1);
            } else {
                let src = l.kv_source as usize;
                assert!(
                    src < first_shared
                        && m.layers[src].kind == l.kind
                        && m.layers[src].kv_source == -1
                );
                assert!(
                    (src + 1..first_shared).all(|j| m.layers[j].kind != l.kind),
                    "last earlier of same type"
                );
            }
        }
        assert!(!m.has_recurrent());
    }

    #[test]
    fn muse_glimmer_nope_global_layers_and_q_scale() {
        let m = parse(include_str!("testdata/muse_glimmer.json"));
        assert_eq!(m.layers.len(), 52);
        for l in &m.layers {
            assert_eq!((l.q_heads, l.kv_heads, l.head_dim), (32, 2, 128));
            // config qk_scale_factor 43.784... (the code default 3.87 applies only when absent)
            assert!((l.attn_scale as f64 - 43.78405189107103 / 128f64.sqrt()).abs() < 1e-5);
            if l.kind == abi::RT_LAYER_FULL_ATTENTION {
                assert_eq!(l.position_scheme, abi::RT_POS_NONE);
            } else {
                assert_eq!(l.kind, abi::RT_LAYER_SLIDING_ATTENTION);
                assert_eq!(l.window, 2048);
                assert_eq!(l.position_scheme, abi::RT_POS_ROPE);
                assert_eq!(l.rope_theta, 500000.0);
            }
        }
    }

    #[test]
    fn qwq_dense_qwen2_disabled_sliding_window() {
        let m = parse(include_str!("testdata/qwq_32b_qwen2.json"));
        assert_eq!(m.layers.len(), 64);
        assert!(m
            .layers
            .iter()
            .all(|l| l.kind == abi::RT_LAYER_FULL_ATTENTION && l.window == 0));
        assert_eq!(
            (
                m.layers[0].q_heads,
                m.layers[0].kv_heads,
                m.layers[0].head_dim
            ),
            (40, 8, 128)
        );
    }

    #[test]
    fn encoder_is_rejected() {
        rejects(
            include_str!("testdata/bge_m3_encoder.json"),
            "not a causal language model",
        );
    }

    // ---- synthetic edge cases ----

    fn base() -> Value {
        serde_json::json!({
            "architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "num_hidden_layers": 4, "hidden_size": 64, "vocab_size": 1000,
            "num_attention_heads": 8, "num_key_value_heads": 2, "rope_theta": 500000.0,
            "torch_dtype": "float16"
        })
    }

    #[test]
    fn dense_defaults() {
        let m = parse(&base().to_string());
        let l = m.layers[0];
        assert_eq!((l.q_heads, l.kv_heads, l.head_dim), (8, 2, 8));
        assert_eq!(
            (l.rope_dims, l.rope_split, l.rope_freq_dims, l.rope_layout),
            (8, 4, 8, abi::RT_ROPE_HALF_SPLIT)
        );
        assert_eq!(m.dtype, abi::RT_DTYPE_F16);
        let mut v = base();
        v["rope_traditional"] = serde_json::json!(true);
        let l = parse(&v.to_string()).layers[0];
        assert_eq!((l.rope_split, l.rope_layout), (0, abi::RT_ROPE_INTERLEAVED));
    }

    #[test]
    fn interval_fallback_and_mlp_only_layers() {
        let mut v = base();
        v["full_attention_interval"] = serde_json::json!(2);
        v["linear_num_key_heads"] = serde_json::json!(2);
        v["linear_num_value_heads"] = serde_json::json!(4);
        v["linear_key_head_dim"] = serde_json::json!(8);
        v["linear_value_head_dim"] = serde_json::json!(8);
        v["linear_conv_kernel_dim"] = serde_json::json!(4);
        v["num_experts"] = serde_json::json!(8);
        v["mlp_only_layers"] = serde_json::json!([0]);
        let m = parse(&v.to_string());
        assert_eq!(kinds(&m), vec![2, 1, 2, 1]);
        assert_eq!(m.layers[0].mlp_kind, abi::RT_MLP_DENSE);
        assert_eq!(m.layers[1].mlp_kind, abi::RT_MLP_MOE);
        // 4*8*8 + 3*(2*2*8 + 4*8) = 256 + 192 = 448 floats
        assert_eq!(m.layers[0].state_bytes, 448 * 4);
    }

    #[test]
    fn refusals_name_the_feature() {
        let mut v = base();
        v["layer_types"] = serde_json::json!([
            "full_attention",
            "mamba",
            "full_attention",
            "full_attention"
        ]);
        rejects(&v.to_string(), "not a known layer type");
        let mut v = base();
        v["rope_scaling"] = serde_json::json!({"rope_type": "llama3", "factor": 8.0});
        rejects(&v.to_string(), "llama3");
        let mut v = base();
        v["sliding_window"] = serde_json::json!(128);
        rejects(&v.to_string(), "without an explicit per-layer pattern");
        let mut v = base();
        v["attention_k_eq_v"] = serde_json::json!(true);
        rejects(&v.to_string(), "attention_k_eq_v");
        let mut v = base();
        v["d_state"] = serde_json::json!(16);
        rejects(&v.to_string(), "SSM layout");
        let mut v = base();
        v["num_key_value_heads"] = serde_json::json!(3);
        rejects(&v.to_string(), "multiple of num_key_value_heads");
        let mut v = base();
        v.as_object_mut().unwrap().remove("architectures");
        rejects(&v.to_string(), "architectures");
        let mut v = base();
        v["hybrid_override_pattern"] = serde_json::json!("M*-Z");
        rejects(&v.to_string(), "not a known block");
        let mut v = base();
        v["hybrid_override_pattern"] = serde_json::json!("M*-E");
        rejects(&v.to_string(), "mamba_num_heads");
        let mut v = base();
        v["rope_parameters"] = serde_json::json!({"rope_type": "proportional", "partial_rotary_factor": 0.5, "factor": 2.0});
        rejects(&v.to_string(), "factor");
    }

    fn qwen_names(prefix: &str) -> Vec<String> {
        vec![
            format!("{prefix}model.layers.0.input_layernorm.weight"),
            format!("{prefix}model.embed_tokens.weight"),
        ]
    }

    fn qwen_quantized(mutate: impl FnOnce(&mut Value)) -> String {
        let mut v: Value =
            serde_json::from_str(include_str!("testdata/qwen3_6_moe_text_config.json")).unwrap();
        v["quantization"] = serde_json::json!({
            "group_size": 64, "bits": 4, "mode": "affine",
            "language_model.model.layers.1.mlp.gate": {"group_size": 64, "bits": 8},
            "language_model.model.layers.0.mlp.gate": {"group_size": 64, "bits": 8}
        });
        mutate(&mut v);
        v.to_string()
    }

    #[test]
    fn weights_from_qwen3_6_moe_config() {
        let w = weights_from_config(
            &qwen_quantized(|_| {}),
            &qwen_names("language_model."),
            vec![PathBuf::from("/x/a.safetensors")],
        )
        .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(w.tensor_naming, abi::RT_TENSORS_SAFETENSORS_V1);
        assert_eq!(w.prefix, "language_model.");
        assert_eq!((w.quant_group_size, w.quant_bits), (64, 4));
        let modules: Vec<&str> = w.quant_rules.iter().map(|r| r.module.as_str()).collect();
        assert_eq!(
            modules,
            [
                "language_model.model.layers.0.mlp.gate",
                "language_model.model.layers.1.mlp.gate"
            ],
            "sorted"
        );
        assert!(w.quant_rules.iter().all(|r| r.bits == 8));
        assert!(w.moe_experts > 0 && w.moe_top_k > 0 && w.moe_top_k <= w.moe_experts);
        assert!(
            w.gd_key_heads > 0 && w.gd_value_heads % w.gd_key_heads == 0 && w.gd_conv_kernel >= 2
        );
        assert!(w.attn_output_gate && w.attn_qk_norm && w.moe_norm_topk_prob);
        // The gated-delta geometry must reproduce discovery's state_bytes.
        let m = from_config_json(&qwen_quantized(|_| {})).unwrap();
        let floats = (w.gd_value_heads * w.gd_value_dim * w.gd_key_dim) as u64
            + (w.gd_conv_kernel as u64 - 1)
                * (2 * w.gd_key_heads * w.gd_key_dim + w.gd_value_heads * w.gd_value_dim) as u64;
        for l in m
            .layers
            .iter()
            .filter(|l| l.kind == abi::RT_LAYER_GATED_DELTA)
        {
            assert_eq!(l.state_bytes, floats * 4);
        }
        let raw = w.to_raw().unwrap();
        let moved = raw; // heap pointers survive a move
        assert_eq!(moved.raw().shard_count, 1);
        assert_eq!(moved.raw().quant_rule_count, 2);
        // SAFETY: points into `moved`'s owned CStrings.
        let prefix = unsafe { std::ffi::CStr::from_ptr(moved.raw().prefix) };
        assert_eq!(prefix.to_str().unwrap(), "language_model.");
    }

    #[test]
    fn weights_prefix_detection_and_refusals() {
        let ok = weights_from_config(
            &qwen_quantized(|_| {}),
            &qwen_names(""),
            vec![PathBuf::from("/a")],
        )
        .unwrap();
        assert_eq!(ok.prefix, "");
        let refuse = |json: String, names: Vec<String>, needle: &str| match weights_from_config(
            &json,
            &names,
            vec![PathBuf::from("/a")],
        ) {
            Ok(_) => panic!("accepted; expected refusal for {needle}"),
            Err(e) => assert!(e.0.contains(needle), "wrong reason: {}", e.0),
        };
        refuse(
            qwen_quantized(|v| v["quantization"]["mode"] = "nvfp4".into()),
            qwen_names(""),
            "quantization mode",
        );
        refuse(
            qwen_quantized(|v| {
                v.as_object_mut().unwrap().remove("quantization");
            }),
            qwen_names(""),
            "unquantized",
        );
        refuse(
            qwen_quantized(|v| {
                v["model_type"] = "llama".into();
                v["text_config"]["model_type"] = "llama".into();
            }),
            qwen_names(""),
            "tensor naming",
        );
        refuse(qwen_quantized(|_| {}), vec!["vision.x".into()], "neither");
        refuse(
            qwen_quantized(|v| v["text_config"]["mlp_only_layers"] = serde_json::json!([3])),
            qwen_names(""),
            "mlp_only_layers",
        );
        // qwen3_next without the key: mlx-lm's default is False.
        let next = weights_from_config(
            &qwen_quantized(|v| {
                v["model_type"] = "qwen3_next".into();
                v["text_config"]["model_type"] = "qwen3_next".into();
                v["text_config"]
                    .as_object_mut()
                    .unwrap()
                    .remove("norm_topk_prob");
            }),
            &qwen_names(""),
            vec![PathBuf::from("/a")],
        )
        .unwrap();
        assert!(!next.moe_norm_topk_prob);
        match weights_from_config(&qwen_quantized(|_| {}), &qwen_names(""), vec![]) {
            Err(e) => assert!(e.0.contains("no .safetensors")),
            Ok(_) => panic!("accepted without shards"),
        }
    }

    #[test]
    fn mrope_sections_checked() {
        let mut v: Value =
            serde_json::from_str(include_str!("testdata/qwen3_6_moe_text_config.json")).unwrap();
        v["text_config"]["rope_parameters"]["mrope_section"] = serde_json::json!([11, 11, 11]);
        rejects(&v.to_string(), "mrope_section");
    }

    #[test]
    fn with_tppe_switches_rope_layers_only() {
        let m = parse(include_str!("testdata/muse_glimmer.json")).with_tppe(frozen_tppe_arm_b());
        for l in &m.layers {
            match l.kind {
                abi::RT_LAYER_FULL_ATTENTION => assert_eq!(l.position_scheme, abi::RT_POS_NONE),
                _ => assert_eq!(l.position_scheme, abi::RT_POS_TPPE),
            }
        }
        assert!(m.tppe.is_some());
        let raw = m.to_raw();
        assert!(!raw.raw().tppe.is_null());
    }

    #[test]
    fn to_raw_points_into_owned_storage() {
        let mut m = reference_test_model();
        m.weights_manifest = Some(PathBuf::from("/tmp/ckpt"));
        let raw = m.to_raw();
        let moved = raw; // moving must not invalidate heap pointers
        let d = moved.raw();
        assert_eq!(d.abi_version, abi::RT_ABI_VERSION);
        assert_eq!(d.layer_count, 4);
        assert!(d.tppe.is_null());
        // SAFETY: `layers` points at 4 descriptors owned by `moved`.
        let l = unsafe { std::slice::from_raw_parts(d.layers, 4) };
        assert_eq!(l[2].kind, abi::RT_LAYER_GATED_DELTA);
        // SAFETY: `weights_manifest` is a NUL-terminated CString owned by `moved`.
        let p = unsafe { std::ffi::CStr::from_ptr(d.weights_manifest) };
        assert_eq!(p.to_str().unwrap(), "/tmp/ckpt");
    }

    #[test]
    fn identity_bytes_round_trip_and_rejects() {
        let hex = "509cc92543203798f2db08b6fb6cbb38a80942fc0437ae81a3ef9ff27720915b";
        let b = identity_bytes(hex).unwrap();
        assert_eq!((b[0], b[31]), (0x50, 0x5b));
        let back: String = b.iter().map(|x| format!("{x:02x}")).collect();
        assert_eq!(back, hex);
        assert_eq!(identity_bytes(&hex.to_uppercase()).unwrap(), b);
        assert!(identity_bytes(&hex[..62]).is_err());
        assert!(identity_bytes(&format!("{}zz", &hex[..62])).is_err());
    }
}
