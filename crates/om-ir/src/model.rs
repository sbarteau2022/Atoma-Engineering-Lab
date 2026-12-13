//! Model facts: what selection and sizing read from a model (ONE_MIND.md §3.4.4).
//!
//! These mirror the fields of `rt_layer_desc` and `rt_model_desc` (ABI v3,
//! `native/rt/rt_abi.h`) that decide memory and kernel choice. They are the
//! view [`ModelDescription::facts`] gives of a full description, which model
//! discovery (`om-discover`) reads from a checkpoint. Position schemes and
//! RoPE geometry are in the description and not here because no selection
//! rule reads them yet.

use crate::OmError;

mod description;

pub use description::{
    Attention, Convention, FamilyStatus, Injection, InjectionSite, LayerDescription, Mixer,
    ModelDescription, Origin, Position, RopeLayout, RopeOrigin, RotaryPairs, Span, Supplied, Tppe,
    TppeArm, TppeRadialLaw,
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
}

impl LayerFacts {
    pub const fn full_attention(ffn: FfnKind, kv_heads: u32, head_dim: u32) -> Self {
        Self {
            kind: LayerKind::FullAttention,
            ffn,
            kv_heads,
            head_dim,
            window: 0,
            kv_source: None,
            state_elems: 0,
        }
    }

    pub const fn sliding_attention(
        ffn: FfnKind,
        kv_heads: u32,
        head_dim: u32,
        window: u32,
    ) -> Self {
        Self {
            kind: LayerKind::SlidingAttention,
            ffn,
            kv_heads,
            head_dim,
            window,
            kv_source: None,
            state_elems: 0,
        }
    }

    pub const fn gated_delta(ffn: FfnKind, state_elems: u64) -> Self {
        Self::recurrent(LayerKind::GatedDelta, ffn, state_elems)
    }

    pub const fn mamba2(ffn: FfnKind, state_elems: u64) -> Self {
        Self::recurrent(LayerKind::Mamba2, ffn, state_elems)
    }

    const fn recurrent(kind: LayerKind, ffn: FfnKind, state_elems: u64) -> Self {
        Self {
            kind,
            ffn,
            kv_heads: 0,
            head_dim: 0,
            window: 0,
            kv_source: None,
            state_elems,
        }
    }

    pub const fn mlp_only(ffn: FfnKind) -> Self {
        Self::recurrent(LayerKind::MlpOnly, ffn, 0)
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

impl ModelFacts {
    /// The structural rules of `rt_layer_desc`, for the fields carried here.
    pub fn validate(&self) -> Result<(), OmError> {
        if self.layers.is_empty() {
            return Err(OmError::Refused("model.layers: empty".into()));
        }
        if self.vocab_size == 0 {
            return Err(OmError::Refused("model.vocab_size: zero".into()));
        }
        for (i, l) in self.layers.iter().enumerate() {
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
