//! Model facts: what selection and sizing read from a model (ONE_MIND.md §3.4.4).
//!
//! Provenance: written in this repository (AtomaIntelligence, 2026-12-12,
//! ONE_MIND.md §3.4.4). No source file is carried.
//!
//! These mirror the fields of `rt_layer_desc` and `rt_model_desc`
//! (`native/rt/rt_abi.h`) that decide memory and kernel choice. They are the
//! view [`ModelDescription::facts`] gives of a full description, which model
//! discovery (`om-discover`) reads from a checkpoint. Position schemes and
//! RoPE geometry are in the description and also here, as the facts an
//! identity record states (`numerics`). Of them, selection reads only whether
//! a layer states a scheme and whether it is rotary (`om_intel::kernels`);
//! no rule reads the geometry yet. [`ModelFacts`] is the one typed view both
//! selection and the identity record are built from, so the record can be
//! made from the view alone and a fact the view lacks is `Unknown` and not
//! defaulted (hole `H-DISCOVER-01`).

use crate::fact::Fact;
use om_ir::OmError;

mod description;
mod numerics;

pub use description::{
    Attention, Convention, FamilyStatus, Injection, InjectionSite, LayerDescription, Mixer,
    ModelDescription, Origin, Position, RopeLayout, RopeOrigin, RotaryPairs, Span, Supplied, Tppe,
    TppeArm, TppeRadialLaw,
};
pub use numerics::{
    ExpertGeometry, F32Bits, F32Refusal, LogitSoftcap, ModelNumerics, PositionFacts, RopeFacts,
    RopeKind, RopeScaling, WeightFormat,
};

listed! {
    /// The mixer of one layer (`RT_LAYER_*`). The number is its bit in a
    /// [`KindSet`](crate::kernel::KindSet), not the ABI's.
    LayerKind {
        FullAttention = 1, "full_attention";
        SlidingAttention = 2, "sliding_attention";
        /// Gated-delta linear recurrence: per-sequence state, no K/V pages.
        GatedDelta = 4, "gated_delta";
        /// Selective state-space layer: per-sequence state, no K/V pages.
        Mamba2 = 8, "mamba2";
        /// No mixer, feed-forward only.
        MlpOnly = 16, "mlp_only";
    }
}

impl LayerKind {
    pub const fn is_attention(self) -> bool {
        matches!(self, LayerKind::FullAttention | LayerKind::SlidingAttention)
    }

    pub const fn is_recurrent(self) -> bool {
        matches!(self, LayerKind::GatedDelta | LayerKind::Mamba2)
    }
}

/// The feed-forward part of one layer (`RT_MLP_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FfnKind {
    /// Mixer-only block.
    None,
    Dense,
    /// Sparse mixture of experts.
    Moe,
}

impl FfnKind {
    pub const fn name(self) -> &'static str {
        match self {
            FfnKind::None => "none",
            FfnKind::Dense => "dense",
            FfnKind::Moe => "moe",
        }
    }
}

/// Element type of a tensor: K/V pages, recurrent state, stored weights
/// (`RT_DTYPE_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Dtype {
    F32,
    Bf16,
    F16,
}

impl Dtype {
    pub const fn bytes(self) -> u64 {
        match self {
            Dtype::F32 => 4,
            Dtype::Bf16 | Dtype::F16 => 2,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Dtype::F32 => "f32",
            Dtype::Bf16 => "bf16",
            Dtype::F16 => "f16",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerFacts {
    pub kind: LayerKind,
    pub ffn: FfnKind,
    /// Attention kinds only, else 0.
    pub kv_heads: u32,
    /// Attention kinds only, else 0.
    pub head_dim: u32,
    /// Sliding attention only: window in tokens. Else 0.
    pub window: u32,
    /// An earlier attention layer of the same kind, window and K/V shape,
    /// that owns its pages: this layer reads those and writes none.
    pub kv_source: Option<u32>,
    /// Recurrent kinds only: state elements per sequence. Else 0.
    pub state_elems: u64,
    /// Query heads. `Unknown` or `Known` on an attention layer;
    /// `NotApplicable` on any other.
    pub q_heads: Fact<u32>,
    /// The factor applied to `q . k` before the softmax. As `q_heads`.
    pub attn_scale: Fact<F32Bits>,
    /// The position scheme. As `q_heads`; `Unknown` also for a layer that
    /// uses the toroidal phase encoder.
    pub position: Fact<PositionFacts>,
    /// Experts. `Unknown` or `Known` on a layer with a sparse feed-forward
    /// part; `NotApplicable` on any other.
    pub experts: Fact<ExpertGeometry>,
}

/// The facts a layer constructor cannot state, by what the layer is:
/// unknown where the layer has the part, not applicable where it has not.
const fn open(
    attention: bool,
    ffn: FfnKind,
) -> (
    Fact<u32>,
    Fact<F32Bits>,
    Fact<PositionFacts>,
    Fact<ExpertGeometry>,
) {
    let experts = match ffn {
        FfnKind::Moe => Fact::Unknown,
        _ => Fact::NotApplicable,
    };
    if attention {
        (Fact::Unknown, Fact::Unknown, Fact::Unknown, experts)
    } else {
        (
            Fact::NotApplicable,
            Fact::NotApplicable,
            Fact::NotApplicable,
            experts,
        )
    }
}

impl LayerFacts {
    /// A global-attention layer. Its query heads, scale and position are
    /// `Unknown` until [`LayerFacts::with_attention`] states them, and its
    /// experts until [`LayerFacts::with_experts`] does.
    pub const fn full_attention(ffn: FfnKind, kv_heads: u32, head_dim: u32) -> Self {
        let (q_heads, attn_scale, position, experts) = open(true, ffn);
        Self {
            kind: LayerKind::FullAttention,
            ffn,
            kv_heads,
            head_dim,
            window: 0,
            kv_source: None,
            state_elems: 0,
            q_heads,
            attn_scale,
            position,
            experts,
        }
    }

    pub const fn sliding_attention(
        ffn: FfnKind,
        kv_heads: u32,
        head_dim: u32,
        window: u32,
    ) -> Self {
        let (q_heads, attn_scale, position, experts) = open(true, ffn);
        Self {
            kind: LayerKind::SlidingAttention,
            ffn,
            kv_heads,
            head_dim,
            window,
            kv_source: None,
            state_elems: 0,
            q_heads,
            attn_scale,
            position,
            experts,
        }
    }

    pub const fn gated_delta(ffn: FfnKind, state_elems: u64) -> Self {
        Self::recurrent(LayerKind::GatedDelta, ffn, state_elems)
    }

    pub const fn mamba2(ffn: FfnKind, state_elems: u64) -> Self {
        Self::recurrent(LayerKind::Mamba2, ffn, state_elems)
    }

    const fn recurrent(kind: LayerKind, ffn: FfnKind, state_elems: u64) -> Self {
        let (q_heads, attn_scale, position, experts) = open(false, ffn);
        Self {
            kind,
            ffn,
            kv_heads: 0,
            head_dim: 0,
            window: 0,
            kv_source: None,
            state_elems,
            q_heads,
            attn_scale,
            position,
            experts,
        }
    }

    pub const fn mlp_only(ffn: FfnKind) -> Self {
        Self::recurrent(LayerKind::MlpOnly, ffn, 0)
    }

    /// States an attention layer's query heads, scale and position scheme.
    pub const fn with_attention(
        mut self,
        q_heads: u32,
        attn_scale: F32Bits,
        position: PositionFacts,
    ) -> Self {
        self.q_heads = Fact::Known(q_heads);
        self.attn_scale = Fact::Known(attn_scale);
        self.position = Fact::Known(position);
        self
    }

    /// States the experts of a layer with a sparse feed-forward part.
    pub const fn with_experts(mut self, experts: ExpertGeometry) -> Self {
        self.experts = Fact::Known(experts);
        self
    }

    /// This attention layer reads the pages of layer `source` and writes none.
    pub const fn reading(mut self, source: u32) -> Self {
        self.kv_source = Some(source);
        self
    }

    /// K and V elements this layer adds to a page per token: zero for a
    /// layer that reads another layer's pages or has no attention. Saturates.
    pub const fn kv_elems_per_token(&self) -> u64 {
        if self.kind.is_attention() && self.kv_source.is_none() {
            (self.kv_heads as u64 * self.head_dim as u64).saturating_mul(2)
        } else {
            0
        }
    }
}

/// The most K/V elements a token, and the most state elements a sequence, may
/// add over all layers. The widest products downstream take one of the two
/// times a 32-bit count (context tokens in `om-intel`'s notes, snapshots in
/// the engine's store) times at most 4 bytes: 2^30 * 2^32 * 2^2 = 2^64, and a
/// 32-bit count is below 2^32, so none wraps. The engine's fixed-point page
/// has at most 4 * page_tokens elements for each K/V element, page_tokens at
/// most 2^31: 2^63. The widest real models here have at most 2^17 and 2^24.
const MAX_ELEMS: u64 = 1 << 30;

/// The most elements the query heads of one layer may have together. The MLX
/// executor sizes `q_proj` in 32-bit signed numbers and doubles it for a gate,
/// so a wider layer could wrap to the size the checkpoint has. K alone is
/// bounded the same by [`MAX_ELEMS`], which counts K and V.
const MAX_QUERY_ELEMS: u64 = 1 << 29;

/// What selection, sizing and the identity record read of a whole model; the
/// view [`ModelDescription::facts`] gives. [`ModelFacts::validate`] states
/// what is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelFacts {
    pub layers: Vec<LayerFacts>,
    pub vocab_size: u32,
    /// The element type the checkpoint's configuration states. `None`: it
    /// states none, and nothing is assumed in its place.
    pub dtype: Option<Dtype>,
    /// The width of the residual stream (`hidden_size`). Always stated: a
    /// configuration without it is not read.
    pub hidden_size: u32,
    /// The model-level numeric facts: normalisation epsilon, logit cap,
    /// tying, rotary scaling, experts, weight format.
    pub numerics: ModelNumerics,
}

fn bad(i: usize, l: &LayerFacts, what: &str) -> OmError {
    OmError::Refused(format!(
        "model.layers[{i}]: {what} (kind={}, ffn={}, kv_heads={}, head_dim={}, window={}, state_elems={})",
        l.kind.name(),
        l.ffn.name(),
        l.kv_heads,
        l.head_dim,
        l.window,
        l.state_elems
    ))
}

fn refuse_fact(site: &str, what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("{site}: {what} ({detail})"))
}

fn check_float(site: &str, what: &str, v: F32Bits) -> Result<(), OmError> {
    v.check().map_err(|why| {
        refuse_fact(
            site,
            &format!("{what} {}", why.reason()),
            format!("{what}={v}"),
        )
    })
}

impl ModelNumerics {
    /// The rules every stated numeric fact obeys on its own.
    pub fn validate(&self) -> Result<(), OmError> {
        if let Fact::Known(v) = self.norm_eps {
            check_float("model.norm_eps", "the epsilon", v)?;
        }
        if let Fact::Known(LogitSoftcap::Tanh(v)) = self.logit_softcap {
            check_float("model.logit_softcap", "the cap", v)?;
        }
        Ok(())
    }
}

impl LayerFacts {
    /// The rules of the attention, position and expert facts of one layer.
    fn validate_numerics(&self, i: usize) -> Result<(), OmError> {
        let site = format!("model.layers[{i}]");
        if self.kind.is_attention() {
            for (name, na) in [
                ("q_heads", self.q_heads.is_not_applicable()),
                ("attn_scale", self.attn_scale.is_not_applicable()),
                ("position", self.position.is_not_applicable()),
            ] {
                if na {
                    return Err(bad(
                        i,
                        self,
                        &format!(
                            "an attention layer's {name} is stated or unknown, not inapplicable"
                        ),
                    ));
                }
            }
            if let Fact::Known(q) = self.q_heads {
                if q == 0 || self.kv_heads == 0 || !q.is_multiple_of(self.kv_heads) {
                    return Err(refuse_fact(
                        &site,
                        "query heads must be a positive multiple of K/V heads",
                        format!("q_heads={q}, kv_heads={}", self.kv_heads),
                    ));
                }
            }
            if let Fact::Known(v) = self.attn_scale {
                check_float(&site, "the attention scale", v)?;
            }
            if let Fact::Known(PositionFacts::Rope(r)) = self.position {
                check_float(&site, "the rotary base", r.theta)?;
                check_float(&site, "the rotated share", r.fraction)?;
                if r.fraction.value() > 1.0 {
                    return Err(refuse_fact(
                        &site,
                        "the rotated share is above 1",
                        format!("fraction={}", r.fraction),
                    ));
                }
                description::check_pairs(i, self.head_dim, &r.pairs)?;
            }
        } else {
            for (name, na) in [
                ("q_heads", self.q_heads.is_not_applicable()),
                ("attn_scale", self.attn_scale.is_not_applicable()),
                ("position", self.position.is_not_applicable()),
            ] {
                if !na {
                    return Err(bad(
                        i,
                        self,
                        &format!("a layer without attention has no {name}"),
                    ));
                }
            }
        }
        match (self.ffn, self.experts) {
            (FfnKind::Moe, Fact::NotApplicable) => {
                return Err(bad(
                    i,
                    self,
                    "a sparse feed-forward part has experts, stated or unknown",
                ))
            }
            (FfnKind::Dense | FfnKind::None, Fact::Known(_) | Fact::Unknown) => {
                return Err(bad(
                    i,
                    self,
                    "a feed-forward part that is not sparse has no experts",
                ))
            }
            (_, Fact::Known(e)) if e.count == 0 || e.top_k == 0 || e.top_k > e.count => {
                return Err(refuse_fact(
                    &site,
                    "the experts are not a valid top-k selection",
                    format!("count={}, top_k={}", e.count, e.top_k),
                ))
            }
            _ => {}
        }
        Ok(())
    }
}

impl ModelFacts {
    /// The structural rules of `rt_layer_desc` for the fields carried here,
    /// and two the header leaves out: a reader of another layer's pages has
    /// its kind and window, and no count is wide enough to wrap downstream.
    pub fn validate(&self) -> Result<(), OmError> {
        if self.layers.is_empty() {
            return Err(OmError::Refused("model.layers: empty".into()));
        }
        if self.vocab_size == 0 {
            return Err(OmError::Refused("model.vocab_size: zero".into()));
        }
        if self.hidden_size == 0 {
            return Err(OmError::Refused("model.hidden_size: zero".into()));
        }
        self.numerics.validate()?;
        for (i, l) in self.layers.iter().enumerate() {
            l.validate_numerics(i)?;
            match l.kind {
                LayerKind::FullAttention | LayerKind::SlidingAttention => {
                    if l.kv_heads == 0 || l.head_dim == 0 {
                        return Err(bad(i, l, "attention needs kv_heads and head_dim"));
                    }
                    if let Fact::Known(q) = l.q_heads {
                        if q as u64 * l.head_dim as u64 > MAX_QUERY_ELEMS {
                            return Err(OmError::Refused(format!(
                                "model.layers[{i}]: the query heads are wider than the engine \
                                 can size (q_heads={q}, head_dim={}, max={MAX_QUERY_ELEMS})",
                                l.head_dim
                            )));
                        }
                    }
                    if (l.kind == LayerKind::SlidingAttention) != (l.window > 0) {
                        return Err(bad(i, l, "a window belongs to sliding attention only"));
                    }
                    if l.state_elems != 0 {
                        return Err(bad(i, l, "attention carries no recurrent state"));
                    }
                    if let Some(src) = l.kv_source {
                        let ok = self.layers.get(src as usize).is_some_and(|s| {
                            (src as usize) < i
                                && s.kv_source.is_none()
                                && (s.kind, s.window) == (l.kind, l.window)
                                && (s.kv_heads, s.head_dim) == (l.kv_heads, l.head_dim)
                        });
                        if !ok {
                            return Err(OmError::Refused(format!(
                                "model.layers[{i}]: kv_source must be an earlier attention layer \
                                 that owns its pages and has the same kind, window and geometry \
                                 (kv_source={src})"
                            )));
                        }
                    }
                }
                LayerKind::GatedDelta | LayerKind::Mamba2 => {
                    if l.state_elems == 0 {
                        return Err(bad(i, l, "a recurrent layer needs state"));
                    }
                    if l.kv_heads != 0 || l.head_dim != 0 || l.window != 0 || l.kv_source.is_some()
                    {
                        return Err(bad(i, l, "a recurrent layer has no attention fields"));
                    }
                }
                LayerKind::MlpOnly => {
                    if l.ffn == FfnKind::None {
                        return Err(bad(i, l, "a mixer-less layer needs a feed-forward part"));
                    }
                    if l.kv_heads != 0
                        || l.head_dim != 0
                        || l.window != 0
                        || l.state_elems != 0
                        || l.kv_source.is_some()
                    {
                        return Err(bad(i, l, "a mixer-less layer has no mixer fields"));
                    }
                }
            }
        }
        if !self.layers.iter().any(|l| l.kind != LayerKind::MlpOnly) {
            return Err(OmError::Refused(
                "model.layers: no layer has a mixer (attention or recurrence)".into(),
            ));
        }
        for (what, elems) in [
            ("K/V elements per token", self.kv_elems_per_token()),
            (
                "state elements per sequence",
                self.state_elems_per_sequence(),
            ),
        ] {
            if elems > MAX_ELEMS {
                return Err(OmError::Refused(format!(
                    "model.layers: {what} are more than a byte count can be sized from \
                     (elements={elems}, max={MAX_ELEMS})"
                )));
            }
        }
        Ok(())
    }

    /// K and V elements one token adds across every layer that owns pages.
    /// Saturates; [`ModelFacts::validate`] bounds it.
    pub fn kv_elems_per_token(&self) -> u64 {
        self.layers
            .iter()
            .fold(0, |sum: u64, l| sum.saturating_add(l.kv_elems_per_token()))
    }

    /// Recurrent-state elements one sequence holds across every layer.
    /// Saturates; [`ModelFacts::validate`] bounds it.
    pub fn state_elems_per_sequence(&self) -> u64 {
        self.layers
            .iter()
            .fold(0, |sum: u64, l| sum.saturating_add(l.state_elems))
    }

    pub fn has_recurrent(&self) -> bool {
        self.layers.iter().any(|l| l.kind.is_recurrent())
    }

    pub fn count(&self, kind: LayerKind) -> usize {
        self.layers.iter().filter(|l| l.kind == kind).count()
    }
}
