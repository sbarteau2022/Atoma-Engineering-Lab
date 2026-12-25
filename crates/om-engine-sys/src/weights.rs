//! The weights descriptor: what a real-weight executor needs beyond the
//! layer geometry (`rt_weights_desc`), and its C form.
//!
//! Provenance: rebuilt from `WeightsDesc`, `QuantRule` and `RawWeightsDesc`
//! in `sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`,
//! `src/rt/discover.rs`; intake record IR-A-ADAPT-01 (ONE_MIND.md §4.6).
//!
//! Its rules (audit findings D10, D14):
//!
//! - Geometry that belongs to a layer kind exists only when the checkpoint
//!   has it ([`MoeGeometry`], [`GatedDeltaGeometry`]).
//! - Every value the checkpoint did not state carries that fact
//!   ([`Supplied`]).
//! - The header's own rules ("every geometry field > 0 when the
//!   corresponding layer kind / mlp kind is present", the allowed
//!   quantization widths) are checked against the model here
//!   ([`WeightsDesc::check_against`]).

use crate::abi;
use crate::raw::{c_text, path_bytes};
use om_engine_ir::model::{FfnKind, LayerKind, ModelDescription, Supplied};
use om_ir::OmError;
use std::ffi::{c_char, CString};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

/// A checkpoint file as it stood when discovery opened it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileSeen {
    pub path: PathBuf,
    pub bytes: u64,
    /// Change time in seconds and nanoseconds, inode, device. A program can
    /// set a file's modification time, not its change time, which a write or, on
    /// the usual Linux file systems, a rename moves on. A write through a shared
    /// mapping moves it only when the kernel writes the page back, so a process
    /// that already holds the file open for writing can go unseen.
    stamp: (i64, i64, u64, u64),
}

impl FileSeen {
    pub fn of(path: &Path, m: &std::fs::Metadata) -> FileSeen {
        FileSeen {
            path: path.to_path_buf(),
            bytes: m.len(),
            stamp: (m.ctime(), m.ctime_nsec(), m.ino(), m.dev()),
        }
    }

    /// Refuses when the path no longer leads to the file that was read.
    pub fn check_unchanged(&self) -> Result<(), OmError> {
        let now = std::fs::metadata(&self.path).map(|m| FileSeen::of(&self.path, &m));
        if now.as_ref().is_ok_and(|now| now == self) {
            return Ok(());
        }
        Err(OmError::Refused(format!(
            "engine.files: a file of the checkpoint changed after it was read (read={self:?}, found={now:?})"
        )))
    }
}

/// How tensors are named inside the shards (`RT_TENSORS_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum TensorNaming {
    /// The standard safetensors hybrid-MoE layout described in `rt_abi.h`.
    SafetensorsV1 = abi::RT_TENSORS_SAFETENSORS_V1,
}

/// A per-module quantization override (`rt_quant_rule`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantRule {
    /// Full module path without `.weight`.
    pub module: String,
    pub group_size: u32,
    pub bits: u32,
}

/// Sparse mixture-of-experts geometry. Present exactly when the checkpoint
/// states an expert count above zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeGeometry {
    pub experts: u32,
    pub top_k: u32,
    /// Width of one expert. `None`: the configuration does not state it.
    pub intermediate: Option<u32>,
    /// Width of the shared expert. `None`: the configuration states none,
    /// which the header writes as 0, "no shared expert".
    pub shared_intermediate: Option<u32>,
    pub norm_topk_prob: Supplied<bool>,
}

/// Gated-delta layer geometry. Present exactly when the checkpoint states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatedDeltaGeometry {
    pub key_heads: u32,
    pub value_heads: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    pub conv_kernel: u32,
}

/// An elementwise activation (`RT_ACT_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Activation {
    /// `x * sigmoid(x)`.
    Silu = abi::RT_ACT_SILU,
}

impl Activation {
    pub const fn name(self) -> &'static str {
        match self {
            Activation::Silu => "silu",
        }
    }
}

/// How a gated-delta `conv1d.weight` is stored (`RT_CONV_LAYOUT_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ConvLayout {
    /// `[channels, kernel, 1]`, read as stored.
    ChannelKernel = abi::RT_CONV_LAYOUT_CHANNEL_KERNEL,
    /// `[channels, 1, kernel]`, the axes moved at load.
    ChannelOneKernel = abi::RT_CONV_LAYOUT_CHANNEL_ONE_KERNEL,
}

impl ConvLayout {
    pub const fn name(self) -> &'static str {
        match self {
            ConvLayout::ChannelKernel => "channel_kernel",
            ConvLayout::ChannelOneKernel => "channel_one_kernel",
        }
    }
}

/// What is added (in float32, once at load) to the stored weight of each
/// norm role (`rt_weight_conventions.norm_offset`). A family that stores a
/// norm zero-centred takes `1` on that role while its checkpoint is in the
/// reference's unsanitized layout.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct NormOffsets {
    pub input: f32,
    pub post_attention: f32,
    pub final_norm: f32,
    pub q: f32,
    pub k: f32,
    pub gated: f32,
}

impl NormOffsets {
    /// In `RT_NORM_ROLE_*` order.
    pub const fn as_array(&self) -> [f32; abi::RT_NORM_ROLE_COUNT] {
        [
            self.input,
            self.post_attention,
            self.final_norm,
            self.q,
            self.k,
            self.gated,
        ]
    }

    /// Role names in `RT_NORM_ROLE_*` order.
    pub const ROLES: [&'static str; abi::RT_NORM_ROLE_COUNT] =
        ["input", "post_attention", "final", "q", "k", "gated"];
}

/// The gated-delta part of the conventions. Present exactly when the
/// checkpoint has gated-delta layers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatedDeltaConventions {
    /// Added to `sum(x^2)` of the q and k L2 norm.
    pub l2_eps: f32,
    /// After the conv1d.
    pub conv_activation: Activation,
    /// `f` in `norm(o) * f(z)` of the output.
    pub gate_activation: Activation,
    pub conv_layout: ConvLayout,
}

/// Facts of a family's reference code that the configuration does not carry
/// (packet MC-1). Formed by discovery; `source` names where each came from, for the attach report.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightConventions {
    /// `f` in `down(f(gate(x)) * up(x))`.
    pub ffn_activation: Activation,
    pub norm_offsets: NormOffsets,
    pub gated_delta: Option<GatedDeltaConventions>,
    pub source: String,
}

impl WeightConventions {
    /// The first convention (in `rt_weight_conventions` order) on which
    /// `self` and `other` disagree, as `(field, self's value, other's value)`.
    /// `source` is provenance text, not a convention, and is not compared.
    /// Offsets compare by their bits, so `0` and `-0` differ.
    pub fn first_difference(&self, other: &Self) -> Option<(String, String, String)> {
        if self.ffn_activation != other.ffn_activation {
            return Some((
                "ffn_activation".into(),
                self.ffn_activation.name().into(),
                other.ffn_activation.name().into(),
            ));
        }
        let (a, b) = (self.norm_offsets.as_array(), other.norm_offsets.as_array());
        for (role, (x, y)) in NormOffsets::ROLES.iter().zip(a.iter().zip(b.iter())) {
            if x.to_bits() != y.to_bits() {
                return Some((
                    format!("norm_offset[{role}]"),
                    format!("{x}"),
                    format!("{y}"),
                ));
            }
        }
        let gd = |g: &Option<GatedDeltaConventions>| match g {
            None => vec![("gated_delta", "absent".to_string())],
            Some(g) => vec![
                ("gd_l2_eps", format!("{}", g.l2_eps)),
                ("gd_conv_activation", g.conv_activation.name().to_string()),
                ("gd_gate_activation", g.gate_activation.name().to_string()),
                ("gd_conv_layout", g.conv_layout.name().to_string()),
            ],
        };
        let (a, b) = (gd(&self.gated_delta), gd(&other.gated_delta));
        if a.len() != b.len() {
            let present = |g: &Option<GatedDeltaConventions>| {
                if g.is_some() { "present" } else { "absent" }.to_string()
            };
            return Some((
                "gated_delta".into(),
                present(&self.gated_delta),
                present(&other.gated_delta),
            ));
        }
        for ((field, x), (_, y)) in a.into_iter().zip(b) {
            if x != y {
                return Some((field.into(), x, y));
            }
        }
        None
    }
}

/// The typed form of `rt_weights_desc`.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightsDesc {
    pub naming: TensorNaming,
    /// Absolute shard paths, in name order.
    pub shards: Vec<PathBuf>,
    /// Tensor-name prefix, for example `language_model.`.
    pub prefix: String,
    /// Quantization of every module without a rule of its own.
    pub quant_group_size: u32,
    pub quant_bits: u32,
    /// Sorted by module path.
    pub quant_rules: Vec<QuantRule>,
    pub norm_eps: Supplied<f32>,
    /// `q_proj` also yields a per-head sigmoid gate.
    pub attn_output_gate: Supplied<bool>,
    /// RMS norm on q and k per head.
    pub attn_qk_norm: Supplied<bool>,
    pub moe: Option<MoeGeometry>,
    pub gated_delta: Option<GatedDeltaGeometry>,
    pub tie_embeddings: Supplied<bool>,
    /// Packet MC-1: passed beside the descriptor (`rt_weight_conventions`).
    pub conventions: WeightConventions,
}

/// `rt_abi.h`: "quant bits in {2,3,4,5,6,8}, group in {32,64,128}".
const QUANT_BITS: &[u32] = &[2, 3, 4, 5, 6, 8];
const QUANT_GROUPS: &[u32] = &[32, 64, 128];

fn check_quant(site: &str, group_size: u32, bits: u32) -> Result<(), OmError> {
    if !QUANT_BITS.contains(&bits) || !QUANT_GROUPS.contains(&group_size) {
        return Err(OmError::Refused(format!(
            "weights.{site}: the engine reads affine quantization of 2, 3, 4, 5, 6 or 8 bits in \
             groups of 32, 64 or 128 (bits={bits}, group_size={group_size})"
        )));
    }
    Ok(())
}

impl WeightsDesc {
    /// The header's rules for this descriptor, for the model it is to be
    /// attached with. To be called before [`WeightsDesc::to_raw`] on the
    /// attach path.
    pub fn check_against(&self, model: &ModelDescription) -> Result<(), OmError> {
        if self.shards.is_empty() {
            return Err(OmError::Refused(
                "weights.shards: no weight file to load (shards=0)".into(),
            ));
        }
        check_quant("quant", self.quant_group_size, self.quant_bits)?;
        for r in &self.quant_rules {
            check_quant(&format!("quant_rules[{}]", r.module), r.group_size, r.bits)?;
        }
        let moe_layers = model
            .layers
            .iter()
            .filter(|l| l.ffn == FfnKind::Moe)
            .count();
        if moe_layers > 0 {
            let Some(moe) = &self.moe else {
                return Err(OmError::Refused(format!(
                    "weights.moe: the model has mixture-of-experts layers and the checkpoint \
                     states no expert geometry (moe_layers={moe_layers})"
                )));
            };
            if !(1..=moe.experts).contains(&moe.top_k) {
                return Err(OmError::Refused(format!(
                    "weights.moe: the experts chosen per token must be between 1 and the expert \
                     count (experts={}, top_k={})",
                    moe.experts, moe.top_k
                )));
            }
            if matches!(moe.intermediate, None | Some(0)) {
                return Err(OmError::Refused(format!(
                    "weights.moe.intermediate: the model has mixture-of-experts layers and the \
                     checkpoint does not state the width of an expert \
                     (moe_intermediate_size={}, moe_layers={moe_layers})",
                    moe.intermediate.map_or("not stated", |_| "0")
                )));
            }
        }
        let gd_layers = model
            .layers
            .iter()
            .filter(|l| l.kind() == LayerKind::GatedDelta)
            .count();
        if gd_layers > 0 {
            let Some(g) = &self.gated_delta else {
                return Err(OmError::Refused(format!(
                    "weights.gated_delta: the model has gated-delta layers and the checkpoint \
                     states no geometry for them (gated_delta_layers={gd_layers})"
                )));
            };
            if [
                g.key_heads,
                g.value_heads,
                g.key_dim,
                g.value_dim,
                g.conv_kernel,
            ]
            .contains(&0)
            {
                return Err(OmError::Refused(format!(
                    "weights.gated_delta: every geometry value must be above zero \
                     (key_heads={}, value_heads={}, key_dim={}, value_dim={}, conv_kernel={})",
                    g.key_heads, g.value_heads, g.key_dim, g.value_dim, g.conv_kernel
                )));
            }
        }
        self.check_conventions()
    }

    /// The conventions' own rules (packet MC-1; the engine checks the same,
    /// `rt_abi.h`): the gated-delta part exists exactly when the geometry
    /// does, its epsilon is positive and finite, every offset is finite, and
    /// a role the checkpoint has no tensor for takes no offset.
    fn check_conventions(&self) -> Result<(), OmError> {
        let c = &self.conventions;
        match (&self.gated_delta, &c.gated_delta) {
            (Some(_), None) => {
                return Err(OmError::Refused(format!(
                    "weights.conventions.gated_delta: the checkpoint has gated-delta geometry \
                     and no conventions for it (source={})",
                    c.source
                )))
            }
            (None, Some(_)) => {
                return Err(OmError::Refused(format!(
                    "weights.conventions.gated_delta: conventions for gated-delta layers the \
                     checkpoint does not have (source={})",
                    c.source
                )))
            }
            (Some(_), Some(g)) if !(g.l2_eps.is_finite() && g.l2_eps > 0.0) => {
                return Err(OmError::Refused(format!(
                    "weights.conventions.gated_delta.l2_eps: not a positive finite number \
                     (l2_eps={}, source={})",
                    g.l2_eps, c.source
                )))
            }
            _ => {}
        }
        for (role, offset) in NormOffsets::ROLES.iter().zip(c.norm_offsets.as_array()) {
            if !offset.is_finite() {
                return Err(OmError::Refused(format!(
                    "weights.conventions.norm_offsets: not a finite number (role={role}, \
                     offset={offset}, source={})",
                    c.source
                )));
            }
        }
        let absent = [
            ("gated", self.gated_delta.is_none(), c.norm_offsets.gated),
            ("q", !self.attn_qk_norm.value, c.norm_offsets.q),
            ("k", !self.attn_qk_norm.value, c.norm_offsets.k),
        ];
        for (role, missing, offset) in absent {
            if missing && offset != 0.0 {
                return Err(OmError::Refused(format!(
                    "weights.conventions.norm_offsets: the checkpoint has no tensor of this role, \
                     so its offset must be 0 (role={role}, offset={offset}, source={})",
                    c.source
                )));
            }
        }
        Ok(())
    }

    /// Build the C form. Geometry of a layer kind the checkpoint does not
    /// have is written as zero, which is how the header spells "absent".
    pub fn to_raw(&self) -> Result<RawWeights, OmError> {
        let mut strings = Vec::with_capacity(self.shards.len() + self.quant_rules.len() + 1);
        let mut shards: Vec<*const c_char> = Vec::with_capacity(self.shards.len());
        for (i, path) in self.shards.iter().enumerate() {
            let s = path_bytes(&format!("weights.shards[{i}]"), path)?;
            shards.push(s.as_ptr());
            strings.push(s);
        }
        let mut rules = Vec::with_capacity(self.quant_rules.len());
        for (i, r) in self.quant_rules.iter().enumerate() {
            let s = c_text(
                &format!("weights.quant_rules[{i}].module"),
                r.module.clone().into_bytes(),
            )?;
            rules.push(abi::rt_quant_rule {
                module: s.as_ptr(),
                group_size: r.group_size,
                bits: r.bits,
            });
            strings.push(s);
        }
        let prefix = c_text("weights.prefix", self.prefix.clone().into_bytes())?;
        let prefix_ptr = prefix.as_ptr();
        strings.push(prefix);
        let count = |what: &str, n: usize| -> Result<u32, OmError> {
            u32::try_from(n).map_err(|_| {
                OmError::Refused(format!(
                    "weights.{what}: the count does not fit the header's 32-bit field (count={n})"
                ))
            })
        };
        let moe = self.moe.as_ref();
        let gd = self.gated_delta.as_ref();
        let desc = abi::rt_weights_desc {
            abi_version: abi::RT_ABI_VERSION,
            tensor_naming: self.naming as u32,
            shard_count: count("shard_count", shards.len())?,
            quant_rule_count: count("quant_rule_count", rules.len())?,
            shards: if shards.is_empty() {
                std::ptr::null()
            } else {
                shards.as_ptr()
            },
            quant_rules: if rules.is_empty() {
                std::ptr::null()
            } else {
                rules.as_ptr()
            },
            prefix: prefix_ptr,
            quant_group_size: self.quant_group_size,
            quant_bits: self.quant_bits,
            norm_eps: self.norm_eps.value,
            attn_output_gate: u32::from(self.attn_output_gate.value),
            attn_qk_norm: u32::from(self.attn_qk_norm.value),
            moe_experts: moe.map_or(0, |m| m.experts),
            moe_top_k: moe.map_or(0, |m| m.top_k),
            moe_intermediate: moe.and_then(|m| m.intermediate).unwrap_or(0),
            moe_shared_intermediate: moe.and_then(|m| m.shared_intermediate).unwrap_or(0),
            moe_norm_topk_prob: moe.map_or(0, |m| u32::from(m.norm_topk_prob.value)),
            gd_key_heads: gd.map_or(0, |g| g.key_heads),
            gd_value_heads: gd.map_or(0, |g| g.value_heads),
            gd_key_dim: gd.map_or(0, |g| g.key_dim),
            gd_value_dim: gd.map_or(0, |g| g.value_dim),
            gd_conv_kernel: gd.map_or(0, |g| g.conv_kernel),
            tie_embeddings: u32::from(self.tie_embeddings.value),
        };
        let c = &self.conventions;
        let cgd = c.gated_delta.as_ref();
        let conventions = abi::rt_weight_conventions {
            abi_version: abi::RT_ABI_VERSION,
            ffn_activation: c.ffn_activation as u32,
            gd_conv_activation: cgd.map_or(0, |g| g.conv_activation as u32),
            gd_gate_activation: cgd.map_or(0, |g| g.gate_activation as u32),
            gd_conv_layout: cgd.map_or(0, |g| g.conv_layout as u32),
            gd_l2_eps: cgd.map_or(0.0, |g| g.l2_eps),
            norm_offset: c.norm_offsets.as_array(),
        };
        Ok(RawWeights {
            strings,
            shards,
            rules,
            desc,
            conventions,
        })
    }
}

/// Owns everything an `rt_weights_desc` points at. The pointers target heap
/// buffers, so moving this value leaves them valid.
#[derive(Debug)]
pub struct RawWeights {
    strings: Vec<CString>,
    shards: Vec<*const c_char>,
    rules: Vec<abi::rt_quant_rule>,
    desc: abi::rt_weights_desc,
    conventions: abi::rt_weight_conventions,
}

impl RawWeights {
    /// The descriptor. Its pointers borrow `self`.
    pub fn raw(&self) -> &abi::rt_weights_desc {
        &self.desc
    }

    /// The weight conventions (packet MC-1). Holds no pointer.
    pub fn conventions(&self) -> &abi::rt_weight_conventions {
        &self.conventions
    }

    /// The texts the descriptor points at, in order: every shard path, every
    /// rule's module, then the prefix.
    pub fn texts(&self) -> impl Iterator<Item = &[u8]> {
        self.strings.iter().map(|c| c.to_bytes())
    }

    /// The rule array `raw().quant_rules` points at.
    pub fn rules(&self) -> &[abi::rt_quant_rule] {
        &self.rules
    }

    /// How many shard paths `raw().shards` points at.
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gd() -> GatedDeltaConventions {
        GatedDeltaConventions {
            l2_eps: 1e-6,
            conv_activation: Activation::Silu,
            gate_activation: Activation::Silu,
            conv_layout: ConvLayout::ChannelKernel,
        }
    }

    #[test]
    fn the_first_convention_that_differs_is_named_with_both_values() {
        let a = WeightConventions {
            ffn_activation: Activation::Silu,
            norm_offsets: NormOffsets::default(),
            gated_delta: Some(gd()),
            source: "a".into(),
        };
        let mut b = a.clone();
        b.source = "b".into();
        assert_eq!(a.first_difference(&b), None);
        b.norm_offsets.k = 1.0;
        b.norm_offsets.gated = 1.0;
        assert_eq!(
            a.first_difference(&b),
            Some(("norm_offset[k]".into(), "0".into(), "1".into()))
        );
        let mut c = a.clone();
        c.norm_offsets.input = -0.0;
        assert_eq!(
            a.first_difference(&c),
            Some(("norm_offset[input]".into(), "0".into(), "-0".into()))
        );
        let mut d = a.clone();
        d.gated_delta.as_mut().unwrap().l2_eps = 1e-5;
        assert_eq!(
            a.first_difference(&d),
            Some(("gd_l2_eps".into(), "0.000001".into(), "0.00001".into()))
        );
        d.gated_delta = None;
        assert_eq!(
            a.first_difference(&d),
            Some(("gated_delta".into(), "present".into(), "absent".into()))
        );
    }
    use om_engine_ir::fact::Fact;
    use om_engine_ir::model::{FamilyStatus, LayerDescription, Mixer, ModelNumerics};

    fn desc() -> WeightsDesc {
        WeightsDesc {
            naming: TensorNaming::SafetensorsV1,
            shards: vec![PathBuf::from("/ckpt/a.safetensors")],
            prefix: "language_model.".into(),
            quant_group_size: 64,
            quant_bits: 4,
            quant_rules: vec![QuantRule {
                module: "language_model.model.layers.0.mlp.gate".into(),
                group_size: 64,
                bits: 8,
            }],
            norm_eps: Supplied::reference_default(1e-6),
            attn_output_gate: Supplied::reference_default(true),
            attn_qk_norm: Supplied::reference_default(true),
            moe: Some(MoeGeometry {
                experts: 256,
                top_k: 8,
                intermediate: Some(512),
                shared_intermediate: None,
                norm_topk_prob: Supplied::stated(true),
            }),
            gated_delta: Some(GatedDeltaGeometry {
                key_heads: 16,
                value_heads: 32,
                key_dim: 128,
                value_dim: 128,
                conv_kernel: 4,
            }),
            tie_embeddings: Supplied::stated(false),
            conventions: WeightConventions {
                ffn_activation: Activation::Silu,
                norm_offsets: NormOffsets {
                    input: 1.0,
                    post_attention: 1.0,
                    final_norm: 1.0,
                    q: 1.0,
                    k: 1.0,
                    gated: 0.0,
                },
                gated_delta: Some(GatedDeltaConventions {
                    l2_eps: 1e-6,
                    conv_activation: Activation::Silu,
                    gate_activation: Activation::Silu,
                    conv_layout: ConvLayout::ChannelOneKernel,
                }),
                source: "test".into(),
            },
        }
    }

    /// One gated-delta layer with a mixture-of-experts feed-forward.
    fn hybrid_moe() -> ModelDescription {
        ModelDescription {
            layers: vec![LayerDescription {
                mixer: Mixer::GatedDelta { state_elems: 448 },
                ffn: FfnKind::Moe,
            }],
            hidden_size: 64,
            vocab_size: 1000,
            dtype: None,
            family: FamilyStatus::Unlisted,
            conventions: Vec::new(),
            tppe: None,
            injections: Vec::new(),
            feature_levels: 0,
            numerics: ModelNumerics::UNKNOWN,
            experts: Fact::Unknown,
        }
    }

    #[test]
    fn the_c_form_carries_every_value_and_owns_its_text() {
        let raw = desc().to_raw().unwrap();
        let moved = raw; // heap buffers survive a move
        let d = moved.raw();
        assert_eq!((d.abi_version, d.tensor_naming), (4, 1));
        assert_eq!((d.shard_count, d.quant_rule_count), (1, 1));
        assert_eq!(
            (d.quant_group_size, d.quant_bits, d.norm_eps),
            (64, 4, 1e-6)
        );
        assert_eq!(
            (d.attn_output_gate, d.attn_qk_norm, d.tie_embeddings),
            (1, 1, 0)
        );
        assert_eq!(
            (
                d.moe_experts,
                d.moe_top_k,
                d.moe_intermediate,
                d.moe_shared_intermediate,
                d.moe_norm_topk_prob
            ),
            (256, 8, 512, 0, 1)
        );
        assert_eq!(
            (
                d.gd_key_heads,
                d.gd_value_heads,
                d.gd_key_dim,
                d.gd_value_dim,
                d.gd_conv_kernel
            ),
            (16, 32, 128, 128, 4)
        );
        let texts: Vec<&[u8]> = moved.texts().collect();
        assert_eq!(
            texts,
            [
                &b"/ckpt/a.safetensors"[..],
                b"language_model.model.layers.0.mlp.gate",
                b"language_model."
            ]
        );
        assert_eq!(d.quant_rules, moved.rules().as_ptr());
        assert_eq!(
            (moved.rules()[0].group_size, moved.rules()[0].bits),
            (64, 8)
        );
        assert_eq!(moved.shard_count(), 1);
        assert!(!d.shards.is_null() && !d.prefix.is_null());
        let c = moved.conventions();
        assert_eq!(
            (
                c.abi_version,
                c.ffn_activation,
                c.gd_conv_activation,
                c.gd_gate_activation,
                c.gd_conv_layout,
                c.gd_l2_eps
            ),
            (4, 1, 1, 1, 2, 1e-6)
        );
        assert_eq!(c.norm_offset, [1.0, 1.0, 1.0, 1.0, 1.0, 0.0]);
    }

    #[test]
    fn the_conventions_rules_are_checked_with_the_descriptor() {
        let model = hybrid_moe();
        let refused = |w: WeightsDesc| w.check_against(&model).unwrap_err().to_string();

        let mut w = desc();
        w.conventions.gated_delta = None;
        assert_eq!(
            refused(w),
            "weights.conventions.gated_delta: the checkpoint has gated-delta geometry and no \
             conventions for it (source=test)"
        );
        for eps in [0.0, -1e-6, f32::NAN, f32::INFINITY] {
            let mut w = desc();
            w.conventions.gated_delta.as_mut().unwrap().l2_eps = eps;
            assert_eq!(
                refused(w),
                format!(
                    "weights.conventions.gated_delta.l2_eps: not a positive finite number \
                     (l2_eps={eps}, source=test)"
                )
            );
        }
        let mut w = desc();
        w.conventions.norm_offsets.final_norm = f32::NAN;
        assert_eq!(
            refused(w),
            "weights.conventions.norm_offsets: not a finite number (role=final, offset=NaN, \
             source=test)"
        );
        let mut w = desc();
        w.attn_qk_norm = Supplied::stated(false);
        assert_eq!(
            refused(w),
            "weights.conventions.norm_offsets: the checkpoint has no tensor of this role, so its \
             offset must be 0 (role=q, offset=1, source=test)"
        );
        let mut w = desc();
        w.conventions.norm_offsets.gated = 1.0;
        w.gated_delta = None;
        w.conventions.gated_delta = None;
        // A model with no gated-delta layer, so only the conventions speak.
        let mut ffn_only = hybrid_moe();
        ffn_only.layers[0].mixer = Mixer::None;
        let e = w.check_against(&ffn_only).map_err(|e| e.to_string());
        assert_eq!(
            e,
            Err(
                "weights.conventions.norm_offsets: the checkpoint has no tensor of this role, so \
                 its offset must be 0 (role=gated, offset=1, source=test)"
                    .to_string()
            )
        );
        // R15 (mc1-R15.txt, F4): conventions for gated-delta layers the
        // checkpoint does not have.
        let mut w = desc();
        w.gated_delta = None;
        assert_eq!(
            w.check_against(&ffn_only).map_err(|e| e.to_string()),
            Err(
                "weights.conventions.gated_delta: conventions for gated-delta layers the \
                 checkpoint does not have (source=test)"
                    .to_string()
            )
        );
        // R15 (F6): role k, not only q, is held to the absent rule.
        let mut w = desc();
        w.attn_qk_norm = Supplied::stated(false);
        w.conventions.norm_offsets.q = 0.0;
        assert_eq!(
            refused(w),
            "weights.conventions.norm_offsets: the checkpoint has no tensor of this role, so its \
             offset must be 0 (role=k, offset=1, source=test)"
        );
    }

    #[test]
    fn geometry_the_checkpoint_does_not_have_is_zero_in_the_c_form() {
        let mut w = desc();
        w.moe = None;
        w.gated_delta = None;
        w.conventions.gated_delta = None;
        w.quant_rules.clear();
        let raw = w.to_raw().unwrap();
        let d = raw.raw();
        assert_eq!(
            (
                d.moe_experts,
                d.moe_top_k,
                d.moe_intermediate,
                d.moe_norm_topk_prob
            ),
            (0, 0, 0, 0)
        );
        assert_eq!((d.gd_key_heads, d.gd_conv_kernel), (0, 0));
        assert!(d.quant_rules.is_null());
        let c = raw.conventions();
        assert_eq!(
            (
                c.gd_conv_activation,
                c.gd_gate_activation,
                c.gd_conv_layout,
                c.gd_l2_eps
            ),
            (0, 0, 0, 0.0)
        );
    }

    #[test]
    fn the_header_s_rules_are_checked_against_the_model() {
        let model = hybrid_moe();
        desc().check_against(&model).unwrap();

        // A dense model needs no expert geometry.
        let mut dense = hybrid_moe();
        dense.layers[0].ffn = FfnKind::Dense;
        let mut w = desc();
        w.moe = None;
        w.check_against(&dense).unwrap();

        let mut w = desc();
        w.moe.as_mut().unwrap().intermediate = None;
        assert_eq!(
            w.check_against(&model).unwrap_err().to_string(),
            "weights.moe.intermediate: the model has mixture-of-experts layers and the \
             checkpoint does not state the width of an expert (moe_intermediate_size=not stated, \
             moe_layers=1)"
        );

        let mut w = desc();
        w.moe.as_mut().unwrap().top_k = 300;
        assert_eq!(
            w.check_against(&model).unwrap_err().to_string(),
            "weights.moe: the experts chosen per token must be between 1 and the expert count \
             (experts=256, top_k=300)"
        );

        // Every token may go to every expert; to none it may not.
        let mut w = desc();
        w.moe.as_mut().unwrap().top_k = 256;
        w.check_against(&model).unwrap();
        w.moe.as_mut().unwrap().top_k = 0;
        w.check_against(&model).unwrap_err();

        let mut w = desc();
        w.gated_delta.as_mut().unwrap().conv_kernel = 0;
        assert_eq!(
            w.check_against(&model).unwrap_err().to_string(),
            "weights.gated_delta: every geometry value must be above zero (key_heads=16, \
             value_heads=32, key_dim=128, value_dim=128, conv_kernel=0)"
        );

        let mut w = desc();
        w.gated_delta = None;
        assert_eq!(
            w.check_against(&model).unwrap_err().to_string(),
            "weights.gated_delta: the model has gated-delta layers and the checkpoint states no \
             geometry for them (gated_delta_layers=1)"
        );

        let mut w = desc();
        w.quant_rules[0].bits = 7;
        assert_eq!(
            w.check_against(&model).unwrap_err().to_string(),
            "weights.quant_rules[language_model.model.layers.0.mlp.gate]: the engine reads \
             affine quantization of 2, 3, 4, 5, 6 or 8 bits in groups of 32, 64 or 128 (bits=7, \
             group_size=64)"
        );

        let mut w = desc();
        w.shards.clear();
        assert_eq!(
            w.check_against(&model).unwrap_err().to_string(),
            "weights.shards: no weight file to load (shards=0)"
        );
    }

    #[test]
    fn text_with_a_nul_is_refused() {
        let mut w = desc();
        w.prefix = "language\0model.".into();
        assert_eq!(
            w.to_raw().unwrap_err().to_string(),
            "weights.prefix: the text contains a NUL byte, which would end it early in C \
             (nul_at_byte=8)"
        );
    }
}
