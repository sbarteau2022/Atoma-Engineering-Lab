//! The typed description of a model: what its checkpoint says each layer is
//! (ONE_MIND.md §3.3, §3.4.4).
//!
//! Provenance: rebuilt from `ModelDesc` in
//! `sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`,
//! `src/rt/discover.rs`; intake record IR-A-ADAPT-01 (ONE_MIND.md §4.6).
//!
//! The source carried the C descriptor's own structs: raw `u32` kinds, a
//! signed layer index, zeros for "does not apply". Here every kind is an enum
//! and a field exists only on the layer kind it belongs to. Model discovery
//! (`om-discover`) is the only producer. The C form is built from this in
//! `om-engine-sys`. Selection reads the smaller [`ModelFacts`] view.
//!
//! Two things the source did not record are recorded here:
//!
//! - whether each rotary parameter was stated by the checkpoint or supplied
//!   from the reference default ([`Origin`]);
//! - which facts came from a model family's reference code and not from the
//!   checkpoint at all ([`Convention`]).
//!
//! Sizes are in elements. Bytes belong to whoever stores them.

use super::numerics::layer_experts;
use super::{
    Dtype, ExpertGeometry, F32Bits, FfnKind, LayerFacts, LayerKind, ModelFacts, ModelNumerics,
    PositionFacts, RopeFacts, RopeKind,
};
use crate::fact::Fact;
use om_ir::OmError;

/// Where a parameter came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Origin {
    /// Stated in the checkpoint's own configuration.
    Stated,
    /// Not stated. The value is the reference implementation's own: a
    /// default of its configuration, or a fact of its code.
    ReferenceDefault,
}

/// A value together with where it came from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Supplied<T> {
    pub value: T,
    pub origin: Origin,
}

impl<T> Supplied<T> {
    pub const fn stated(value: T) -> Self {
        Self {
            value,
            origin: Origin::Stated,
        }
    }

    pub const fn reference_default(value: T) -> Self {
        Self {
            value,
            origin: Origin::ReferenceDefault,
        }
    }
}

/// How the two halves of a rotated pair are laid out in a head
/// (`RT_ROPE_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RopeLayout {
    /// Pair `i` is `(i, i + partner_offset)`.
    HalfSplit { partner_offset: u32 },
    /// Pair `i` is `(2i, 2i + 1)`.
    Interleaved,
}

/// Which dimensions of a head rotate, and over what frequency range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RotaryPairs {
    /// Rotated dimensions (even).
    pub dims: u32,
    /// The angle of pair `i` is `position * theta^(-2i / freq_dims)`.
    pub freq_dims: u32,
    pub layout: RopeLayout,
}

/// Where each rotary parameter of a layer came from. The base is always stated:
/// the reference codes disagree on its default, so discovery refuses its absence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RopeOrigin {
    /// The rotary variant (`rope_type`).
    pub scheme: Origin,
    /// The rotated share of a head (`partial_rotary_factor`).
    pub fraction: Origin,
}

/// The position scheme of one attention layer (`RT_POS_*`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Position {
    /// No positional rotation.
    None,
    Rope {
        /// The variant the configuration states (`rope_type`), or `Default`
        /// where it states none (`origin.scheme` says which).
        kind: RopeKind,
        pairs: RotaryPairs,
        theta: f32,
        /// The rotated share of a head (`partial_rotary_factor`); 1 where
        /// the configuration states none (`origin.fraction` says which).
        fraction: f32,
        origin: RopeOrigin,
    },
    /// The toroidal phase encoder over the same pairs; its parameters are
    /// shared by the model ([`ModelDescription::tppe`]).
    Tppe { pairs: RotaryPairs },
}

/// How far back an attention layer reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Span {
    Global,
    Sliding { window: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Attention {
    pub span: Span,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    /// The factor applied to `q . k` before the softmax.
    pub scale: f32,
    pub position: Position,
    /// An earlier attention layer of the same kind, window and K/V shape,
    /// that owns its pages: this layer reads those and writes none.
    pub kv_source: Option<u32>,
}

/// The sequence mixer of one layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mixer {
    Attention(Attention),
    /// Gated-delta linear recurrence: state elements per sequence.
    GatedDelta {
        state_elems: u64,
    },
    /// Selective state-space layer: state elements per sequence.
    Mamba2 {
        state_elems: u64,
    },
    /// Feed-forward only.
    None,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerDescription {
    pub mixer: Mixer,
    pub ffn: FfnKind,
}

impl LayerDescription {
    pub const fn kind(&self) -> LayerKind {
        match self.mixer {
            Mixer::Attention(a) => match a.span {
                Span::Global => LayerKind::FullAttention,
                Span::Sliding { .. } => LayerKind::SlidingAttention,
            },
            Mixer::GatedDelta { .. } => LayerKind::GatedDelta,
            Mixer::Mamba2 { .. } => LayerKind::Mamba2,
            Mixer::None => LayerKind::MlpOnly,
        }
    }

    /// Recurrent-state elements this layer holds per sequence.
    pub const fn state_elems(&self) -> u64 {
        match self.mixer {
            Mixer::GatedDelta { state_elems } | Mixer::Mamba2 { state_elems } => state_elems,
            Mixer::Attention(_) | Mixer::None => 0,
        }
    }

    /// The view selection, sizing and the identity record read. The experts
    /// are the model's, so they are filled in by
    /// [`ModelDescription::facts`]; here a sparse feed-forward part has
    /// `Unknown` ones.
    pub fn facts(&self) -> LayerFacts {
        let kind = self.kind();
        let experts = layer_experts(self.ffn, Fact::Unknown);
        match self.mixer {
            Mixer::Attention(a) => LayerFacts {
                kind,
                ffn: self.ffn,
                kv_heads: a.kv_heads,
                head_dim: a.head_dim,
                window: match a.span {
                    Span::Global => 0,
                    Span::Sliding { window } => window,
                },
                kv_source: a.kv_source,
                state_elems: 0,
                q_heads: Fact::Known(a.q_heads),
                attn_scale: Fact::Known(F32Bits::from_bits(a.scale.to_bits())),
                position: match a.position {
                    Position::None => Fact::Known(PositionFacts::None),
                    Position::Rope {
                        kind,
                        pairs,
                        theta,
                        fraction,
                        ..
                    } => Fact::Known(PositionFacts::Rope(RopeFacts {
                        kind,
                        fraction: F32Bits::from_bits(fraction.to_bits()),
                        pairs,
                        theta: F32Bits::from_bits(theta.to_bits()),
                    })),
                    // Parameters shared by the model that no record carries.
                    Position::Tppe { .. } => Fact::Unknown,
                },
                experts,
            },
            Mixer::GatedDelta { state_elems } => LayerFacts::gated_delta(self.ffn, state_elems),
            Mixer::Mamba2 { state_elems } => LayerFacts::mamba2(self.ffn, state_elems),
            Mixer::None => LayerFacts::mlp_only(self.ffn),
        }
    }
}

/// A fact the checkpoint configuration does not state and that was taken from
/// somewhere else: a model family's reference code, the weight files' tensor
/// names, or the quantization format's own default. Each variant says which.
/// What comes from a family's reference code is INHERITED from the source
/// (`om-discover`'s family table names the reference file where the source
/// did); none of it has been re-verified in this repository.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Convention {
    /// The attention scale is 1, not `1 / sqrt(head_dim)`.
    UnitAttentionScale,
    /// Attention layers apply no positional rotation.
    PositionFreeAttention,
    /// Queries are multiplied by a factor after a scaleless norm. `Stated`
    /// when the checkpoint gives the factor, `ReferenceDefault` when the
    /// reference code's own default was used.
    QueryScale { factor: Origin },
    /// `num_key_value_heads` is not stated; the number of query heads was
    /// used, as the reference configuration defines it (audit D16).
    KvHeadsFromQueryHeads,
    /// `head_dim` is not stated; `hidden_size / num_attention_heads` was
    /// used, as the reference configuration defines it (audit D16).
    HeadDimFromHiddenSize,
    /// The normalisation epsilon is not stated; the family's reference
    /// configuration class defines a default, and a named rule of
    /// `om-discover`'s family table applied it.
    NormEpsFamilyDefault,
    /// As above, for the logit soft cap (the default may be "no cap").
    LogitSoftcapFamilyDefault,
    /// As above, for `tie_word_embeddings`.
    TiedEmbeddingsFamilyDefault,
    /// As above, for the experts chosen per token.
    ExpertsPerTokenFamilyDefault,
    /// `tie_word_embeddings` is not stated and the family has no rule for
    /// it: the weight files' tensor names say it (no `lm_head.weight`
    /// tensor, tied).
    TiedEmbeddingsFromWeightNames,
    /// The quantization block states no `mode`; the format's own default,
    /// `affine`, applies (mlx-lm `load_model`: `quantization.get("mode",
    /// "affine")`).
    QuantizationModeFormatDefault,
}

impl Convention {
    pub const fn name(self) -> &'static str {
        match self {
            Convention::UnitAttentionScale => "unit-attention-scale",
            Convention::PositionFreeAttention => "position-free-attention",
            Convention::QueryScale {
                factor: Origin::Stated,
            } => "query-scale(stated)",
            Convention::QueryScale {
                factor: Origin::ReferenceDefault,
            } => "query-scale(reference-default)",
            Convention::KvHeadsFromQueryHeads => "kv-heads=query-heads(reference-default)",
            Convention::HeadDimFromHiddenSize => {
                "head-dim=hidden-size/query-heads(reference-default)"
            }
            Convention::NormEpsFamilyDefault => "norm-eps(reference-default)",
            Convention::LogitSoftcapFamilyDefault => "logit-softcap(reference-default)",
            Convention::TiedEmbeddingsFamilyDefault => "tied-embeddings(reference-default)",
            Convention::ExpertsPerTokenFamilyDefault => "experts-per-token(reference-default)",
            Convention::TiedEmbeddingsFromWeightNames => "tied-embeddings(from weight file names)",
            Convention::QuantizationModeFormatDefault => "quantization-mode=affine(format default)",
        }
    }
}

/// Whether discovery's family table has an entry for the model's family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FamilyStatus {
    /// The table has an entry: what the family's reference code adds to the
    /// configuration is in [`ModelDescription::conventions`] (possibly
    /// nothing).
    Listed,
    /// No entry. The description is the configuration plus the standard
    /// decoder defaults, and nothing is known about what the family's
    /// reference code adds. A stage that executes the model can refuse on
    /// this.
    Unlisted,
}

/// `RT_TPPE_*` arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TppeArm {
    MultiscaleSpiralV3,
    TwoAngleV2,
}

/// `RT_TPPE_*` radial law.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TppeRadialLaw {
    LinearLogV1,
    LogV1,
}

/// The toroidal phase encoder's parameters (`rt_tppe_desc`), shared by every
/// layer whose position scheme is [`Position::Tppe`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tppe {
    pub arm: TppeArm,
    pub radial_law: TppeRadialLaw,
    pub omega_fast: f64,
    pub omega_slow: f64,
    pub coupling_fast: f64,
    pub coupling_slow: f64,
    pub drive_fast: f64,
    pub drive_slow: f64,
    pub radial_start: f64,
    pub radial_span: f64,
    pub radial_gain: f64,
    pub multiscale_base: f64,
}

/// Where a continuous feature level enters the stack (`RT_INJECT_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InjectionSite {
    Input,
    AfterLayer(u32),
}

/// One row of the feature injection table (`rt_injection`, ABI v3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Injection {
    pub site: InjectionSite,
    pub level: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelDescription {
    pub layers: Vec<LayerDescription>,
    pub hidden_size: u32,
    pub vocab_size: u32,
    /// The element type the checkpoint's configuration states. `None`: it
    /// states none. Nothing is assumed in its place.
    pub dtype: Option<Dtype>,
    pub family: FamilyStatus,
    /// Facts in this description that came from reference code.
    pub conventions: Vec<Convention>,
    /// Required exactly when a layer uses [`Position::Tppe`].
    pub tppe: Option<Tppe>,
    /// Empty for a text-only model.
    pub injections: Vec<Injection>,
    /// Feature levels the injections may name; 0 for a text-only model.
    pub feature_levels: u32,
    /// The model-level numeric facts the checkpoint's files state.
    pub numerics: ModelNumerics,
    /// The experts of every layer with a sparse feed-forward part. Read when
    /// a layer has one: `Unknown` or `Known`, never `NotApplicable`. Ignored
    /// when none does, and then refused if `Known`.
    pub experts: Fact<ExpertGeometry>,
}

fn refuse(i: usize, what: &str, detail: String) -> OmError {
    OmError::Refused(format!("model.layers[{i}]: {what} ({detail})"))
}

pub(super) fn check_pairs(i: usize, head_dim: u32, p: &RotaryPairs) -> Result<(), OmError> {
    let detail = || {
        let (layout, offset) = match p.layout {
            RopeLayout::HalfSplit { partner_offset } => ("half-split", partner_offset),
            RopeLayout::Interleaved => ("interleaved", 0),
        };
        format!(
            "rope_dims={}, rope_freq_dims={}, layout={layout}, partner_offset={offset}, head_dim={head_dim}",
            p.dims, p.freq_dims
        )
    };
    if p.dims == 0 || !p.dims.is_multiple_of(2) {
        return Err(refuse(
            i,
            "rotated dimensions must be even and above zero",
            detail(),
        ));
    }
    if p.freq_dims == 0 {
        return Err(refuse(
            i,
            "the frequency range of a rotation must be above zero",
            detail(),
        ));
    }
    let fits = match p.layout {
        RopeLayout::HalfSplit { partner_offset } => {
            partner_offset >= p.dims / 2
                && u64::from(partner_offset) + u64::from(p.dims / 2) <= u64::from(head_dim)
        }
        RopeLayout::Interleaved => p.dims <= head_dim,
    };
    if !fits {
        return Err(refuse(
            i,
            "the rotated pairs do not fit inside the head",
            detail(),
        ));
    }
    Ok(())
}

impl ModelDescription {
    /// The view selection and sizing read (ONE_MIND.md §3.4.4).
    pub fn facts(&self) -> ModelFacts {
        ModelFacts {
            layers: self
                .layers
                .iter()
                .map(|l| {
                    let mut facts = l.facts();
                    facts.experts = layer_experts(l.ffn, self.experts);
                    facts
                })
                .collect(),
            vocab_size: self.vocab_size,
            dtype: self.dtype,
            hidden_size: self.hidden_size,
            numerics: self.numerics,
        }
    }

    /// Recurrent-state elements one sequence holds across every layer.
    pub fn state_elems_per_sequence(&self) -> u64 {
        self.layers.iter().map(LayerDescription::state_elems).sum()
    }

    pub fn has_recurrent(&self) -> bool {
        self.layers.iter().any(|l| l.kind().is_recurrent())
    }

    /// The same model with every rotary layer switched to the toroidal phase
    /// encoder over the same pairs. Layers without rotation stay without.
    pub fn with_tppe(&self, tppe: Tppe) -> ModelDescription {
        let mut out = self.clone();
        for l in &mut out.layers {
            if let Mixer::Attention(a) = &mut l.mixer {
                if let Position::Rope { pairs, .. } = a.position {
                    a.position = Position::Tppe { pairs };
                }
            }
        }
        out.tppe = Some(tppe);
        out
    }

    /// The structural rules of `rt_layer_desc` and `rt_model_desc`
    /// (`native/rt/rt_abi.h`), stated on the typed form: what
    /// [`ModelFacts::validate`] checks, and the parts the facts do not carry.
    pub fn validate(&self) -> Result<(), OmError> {
        let sparse = self.layers.iter().filter(|l| l.ffn == FfnKind::Moe).count();
        match self.experts {
            Fact::NotApplicable if sparse > 0 => {
                return Err(OmError::Refused(format!(
                    "model.experts: layers have a sparse feed-forward part and the experts are \
                     marked not applicable (sparse_layers={sparse})"
                )))
            }
            Fact::Known(e) if sparse == 0 => {
                return Err(OmError::Refused(format!(
                    "model.experts: experts are stated and no layer has a sparse feed-forward \
                     part (count={}, top_k={})",
                    e.count, e.top_k
                )))
            }
            _ => {}
        }
        self.facts().validate()?;
        let mut uses_tppe = false;
        for (i, l) in self.layers.iter().enumerate() {
            if let Mixer::Attention(Attention {
                position: Position::Tppe { pairs },
                head_dim,
                ..
            }) = &l.mixer
            {
                check_pairs(i, *head_dim, pairs)?;
                uses_tppe = true;
            }
        }
        if uses_tppe != self.tppe.is_some() {
            return Err(OmError::Refused(format!(
                "model.tppe: parameters are required exactly when a layer uses the phase encoder \
                 (layer_uses_it={uses_tppe}, parameters_present={})",
                self.tppe.is_some()
            )));
        }
        for (j, inj) in self.injections.iter().enumerate() {
            let layer_ok = match inj.site {
                InjectionSite::Input => true,
                InjectionSite::AfterLayer(layer) => (layer as usize) < self.layers.len(),
            };
            if !layer_ok || inj.level >= self.feature_levels {
                return Err(OmError::Refused(format!(
                    "model.injections[{j}]: names a layer or a feature level the model does not \
                     have (site={:?}, level={}, layers={}, feature_levels={})",
                    inj.site,
                    inj.level,
                    self.layers.len(),
                    self.feature_levels
                )));
            }
        }
        Ok(())
    }
}
