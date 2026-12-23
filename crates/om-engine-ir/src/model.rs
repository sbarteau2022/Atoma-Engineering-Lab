//! Model facts: what selection and sizing read from a model (ONE_MIND.md §3.4.4).
//!
//! Provenance: written in this repository (AtomaIntelligence, 2026-12-12,
//! ONE_MIND.md §3.4.4). The fields mirror `rt_layer_desc` and `rt_model_desc`
//! of `native/rt/rt_abi.h` as typed data. No source file is carried.
//!
//! These mirror the fields of `rt_layer_desc` and `rt_model_desc` (ABI v3,
//! `native/rt/rt_abi.h`) that decide memory and kernel choice. They are the
//! view [`ModelDescription::facts`] gives of a full description, which model
//! discovery (`om-discover`) reads from a checkpoint. Position schemes and
//! RoPE geometry are in the description and also here, as the facts an
//! identity record states (`numerics`), though no selection rule reads them
//! yet: [`ModelFacts`] is the one typed view both selection and the identity
//! record are built from, so the record can be made from the view alone and
//! a fact the view lacks is `Unknown` and not defaulted (hole
//! `H-DISCOVER-01`).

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

/// The mixer of one layer (`RT_LAYER_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LayerKind {
    FullAttention,
    SlidingAttention,
    /// Gated-delta linear recurrence: per-sequence state, no K/V pages.
    GatedDelta,
    /// Selective state-space layer: per-sequence state, no K/V pages.
    Mamba2,
    /// No mixer, feed-forward only.
    MlpOnly,
}

impl LayerKind {
    pub const ALL: &'static [LayerKind] = &[
        LayerKind::FullAttention,
        LayerKind::SlidingAttention,
        LayerKind::GatedDelta,
        LayerKind::Mamba2,
        LayerKind::MlpOnly,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            LayerKind::FullAttention => "full_attention",
            LayerKind::SlidingAttention => "sliding_attention",
            LayerKind::GatedDelta => "gated_delta",
            LayerKind::Mamba2 => "mamba2",
            LayerKind::MlpOnly => "mlp_only",
        }
    }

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

/// Element type of K/V pages and recurrent state (`RT_DTYPE_*`).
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
    /// An earlier attention layer whose pages this layer reads; it then
    /// writes none of its own.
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
    /// layer that reads another layer's pages or has no attention.
    pub const fn kv_elems_per_token(&self) -> u64 {
        if self.kind.is_attention() && self.kv_source.is_none() {
            2 * self.kv_heads as u64 * self.head_dim as u64
        } else {
            0
        }
    }
}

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
    /// The structural rules of `rt_layer_desc`, for the fields carried here.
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
                    if (l.kind == LayerKind::SlidingAttention) != (l.window > 0) {
                        return Err(bad(i, l, "a window belongs to sliding attention only"));
                    }
                    if l.state_elems != 0 {
                        return Err(bad(i, l, "attention carries no recurrent state"));
                    }
                    if let Some(src) = l.kv_source {
                        let ok = self.layers.get(src as usize).is_some_and(|s| {
                            (src as usize) < i
                                && s.kind.is_attention()
                                && s.kv_source.is_none()
                                && s.kv_heads == l.kv_heads
                                && s.head_dim == l.head_dim
                        });
                        if !ok {
                            return Err(OmError::Refused(format!(
                                "model.layers[{i}]: kv_source must be an earlier attention layer \
                                 that owns its pages and has the same geometry (kv_source={src})"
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
        Ok(())
    }

    /// K and V elements one token adds across every layer that owns pages.
    pub fn kv_elems_per_token(&self) -> u64 {
        self.layers.iter().map(LayerFacts::kv_elems_per_token).sum()
    }

    /// Recurrent-state elements one sequence holds across every layer.
    pub fn state_elems_per_sequence(&self) -> u64 {
        self.layers.iter().map(|l| l.state_elems).sum()
    }

    pub fn has_recurrent(&self) -> bool {
        self.layers.iter().any(|l| l.kind.is_recurrent())
    }

    pub fn count(&self, kind: LayerKind) -> usize {
        self.layers.iter().filter(|l| l.kind == kind).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one(layer: LayerFacts) -> ModelFacts {
        ModelFacts {
            layers: vec![layer],
            vocab_size: 1000,
            dtype: Some(Dtype::F32),
            hidden_size: 64,
            numerics: ModelNumerics::UNKNOWN,
        }
    }

    #[test]
    fn a_sliding_layer_without_a_window_is_refused_with_its_values() {
        let e = one(LayerFacts::sliding_attention(FfnKind::Dense, 2, 256, 0))
            .validate()
            .unwrap_err();
        assert_eq!(
            e.to_string(),
            "model.layers[0]: a window belongs to sliding attention only (kind=sliding_attention, \
             ffn=dense, kv_heads=2, head_dim=256, window=0, state_elems=0)"
        );
    }

    #[test]
    fn a_layer_that_reads_pages_must_name_an_earlier_owner_of_the_same_shape() {
        let owner = LayerFacts::full_attention(FfnKind::Dense, 2, 256);
        let mut m = one(owner);
        m.layers.push(owner.reading(0));
        assert!(m.validate().is_ok());
        assert_eq!(m.kv_elems_per_token(), 2 * 2 * 256, "the reader adds none");

        m.layers[1] = LayerFacts::full_attention(FfnKind::Dense, 2, 512).reading(0);
        let e = m.validate().unwrap_err().to_string();
        assert!(e.starts_with("model.layers[1]: kv_source must be"), "{e}");
        m.layers[1] = owner.reading(1);
        assert!(m.validate().is_err(), "a layer cannot read itself");
    }

    fn f32b(x: f32) -> F32Bits {
        F32Bits::from_bits(x.to_bits())
    }

    fn rope(fraction: f32, theta: f32) -> PositionFacts {
        PositionFacts::Rope(RopeFacts {
            kind: RopeKind::Default,
            fraction: f32b(fraction),
            pairs: RotaryPairs {
                dims: 8,
                freq_dims: 8,
                layout: RopeLayout::HalfSplit { partner_offset: 4 },
            },
            theta: f32b(theta),
        })
    }

    fn attn() -> LayerFacts {
        LayerFacts::full_attention(FfnKind::Dense, 2, 8).with_attention(
            4,
            f32b(0.5),
            rope(1.0, 1e4),
        )
    }

    #[test]
    fn the_numeric_facts_of_a_layer_obey_their_rules() {
        assert!(one(attn()).validate().is_ok());
        let cases: Vec<(&str, ModelFacts, &str)> = vec![
            (
                "query heads not a multiple of K/V heads",
                one(
                    LayerFacts::full_attention(FfnKind::Dense, 2, 8).with_attention(
                        3,
                        f32b(0.5),
                        rope(1.0, 1e4),
                    ),
                ),
                "query heads must be a positive multiple of K/V heads",
            ),
            (
                "zero query heads",
                one(
                    LayerFacts::full_attention(FfnKind::Dense, 2, 8).with_attention(
                        0,
                        f32b(0.5),
                        rope(1.0, 1e4),
                    ),
                ),
                "query heads must be a positive multiple of K/V heads",
            ),
            (
                "scale of zero",
                one(
                    LayerFacts::full_attention(FfnKind::Dense, 2, 8).with_attention(
                        4,
                        f32b(0.0),
                        rope(1.0, 1e4),
                    ),
                ),
                "the attention scale must be above zero",
            ),
            (
                "scale NaN",
                one(
                    LayerFacts::full_attention(FfnKind::Dense, 2, 8).with_attention(
                        4,
                        f32b(f32::NAN),
                        rope(1.0, 1e4),
                    ),
                ),
                "the attention scale not a finite number",
            ),
            (
                "rotated share above one",
                one(
                    LayerFacts::full_attention(FfnKind::Dense, 2, 8).with_attention(
                        4,
                        f32b(0.5),
                        rope(1.5, 1e4),
                    ),
                ),
                "the rotated share is above 1",
            ),
            (
                "rotary base of infinity",
                one(
                    LayerFacts::full_attention(FfnKind::Dense, 2, 8).with_attention(
                        4,
                        f32b(0.5),
                        rope(1.0, f32::INFINITY),
                    ),
                ),
                "the rotary base not a finite number",
            ),
            (
                "a rotary pair layout that does not fit the head",
                one(
                    LayerFacts::full_attention(FfnKind::Dense, 2, 8).with_attention(
                        4,
                        f32b(0.5),
                        PositionFacts::Rope(RopeFacts {
                            kind: RopeKind::Default,
                            fraction: f32b(1.0),
                            pairs: RotaryPairs {
                                dims: 16,
                                freq_dims: 16,
                                layout: RopeLayout::Interleaved,
                            },
                            theta: f32b(1e4),
                        }),
                    ),
                ),
                "model.layers[0]",
            ),
            (
                "no experts on a sparse layer is a hole, not an absence",
                {
                    let mut l = LayerFacts::gated_delta(FfnKind::Moe, 64);
                    l.experts = Fact::NotApplicable;
                    one(l)
                },
                "a sparse feed-forward part has experts, stated or unknown",
            ),
            (
                "experts on a dense layer",
                one(LayerFacts::gated_delta(FfnKind::Dense, 64)
                    .with_experts(ExpertGeometry { count: 4, top_k: 2 })),
                "a feed-forward part that is not sparse has no experts",
            ),
            (
                "more experts per token than experts",
                one(LayerFacts::gated_delta(FfnKind::Moe, 64)
                    .with_experts(ExpertGeometry { count: 4, top_k: 5 })),
                "the experts are not a valid top-k selection",
            ),
            (
                "zero experts per token",
                one(LayerFacts::gated_delta(FfnKind::Moe, 64)
                    .with_experts(ExpertGeometry { count: 4, top_k: 0 })),
                "the experts are not a valid top-k selection",
            ),
            (
                "attention facts on a recurrent layer",
                one(LayerFacts::gated_delta(FfnKind::Dense, 64).with_attention(
                    4,
                    f32b(0.5),
                    PositionFacts::None,
                )),
                "a layer without attention has no q_heads",
            ),
        ];
        for (name, facts, want) in cases {
            let e = facts.validate().unwrap_err().to_string();
            assert!(e.contains(want), "{name}: {e}");
        }
        // A zero hidden size and a bad epsilon are refused at the model.
        let mut m = one(attn());
        m.hidden_size = 0;
        assert!(m
            .validate()
            .unwrap_err()
            .to_string()
            .contains("hidden_size"));
        let mut m = one(attn());
        m.numerics.norm_eps = Fact::Known(f32b(0.0));
        assert!(m
            .validate()
            .unwrap_err()
            .to_string()
            .contains("model.norm_eps"));
        let mut m = one(attn());
        m.numerics.logit_softcap = Fact::Known(LogitSoftcap::Tanh(f32b(-1.0)));
        assert!(m
            .validate()
            .unwrap_err()
            .to_string()
            .contains("model.logit_softcap"));
    }

    #[test]
    fn a_model_with_no_mixer_is_refused() {
        let e = one(LayerFacts::mlp_only(FfnKind::Moe))
            .validate()
            .unwrap_err();
        assert_eq!(
            e.to_string(),
            "model.layers: no layer has a mixer (attention or recurrence)"
        );
    }
}
