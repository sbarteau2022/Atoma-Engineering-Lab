//! The layer geometry of an identity record: its fields, its canonical
//! encoding and the reader of that encoding.
//!
//! Provenance: ours, split out of `ir.rs` on 2026-12-27.
//! `ir.rs` was written against section 10 of
//! `evidence/intake/hypercore/AUDIT.txt` and findings H1, H2, H3, H8; no code
//! was carried over from the CoreLM source.

use super::read::{dtype_tag, fact_bytes, read_dtype, read_fact, refuse, Reader};
use super::{ExpertGeometry, RopeScaling, CORE_VERSION, GEOMETRY_MAGIC, MAX_LAYERS};
use om_engine_ir::fact::Fact;
use om_engine_ir::model::{
    Dtype, F32Bits, FfnKind, LayerKind, LogitSoftcap, ModelDescription, ModelFacts, PositionFacts,
    RopeKind, RopeLayout,
};
use om_ir::{HoleId, OmError};
use std::fmt;

/// How the two halves of a rotated pair are laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairLayout {
    HalfSplit { partner_offset: u32 },
    Interleaved,
}

/// Which dimensions of a head rotate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairsGeometry {
    pub dims: u32,
    pub freq_dims: u32,
    pub layout: PairLayout,
}

/// The position scheme of one attention layer as far as the record states it.
/// The toroidal phase encoder has parameters shared by the model that this
/// record does not carry, so a layer that uses it stays [`Fact::Unknown`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PositionGeometry {
    None,
    /// `theta_bits` are the bits of the `f32` base, `fraction_bits` those of
    /// the rotated share of a head (rule F32-1 of `om_engine_ir::model`).
    Rope {
        kind: RopeKind,
        pairs: PairsGeometry,
        theta_bits: u32,
        fraction_bits: u32,
    },
}

/// Everything that decides the numbers of one layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerGeometry {
    pub kind: LayerKind,
    pub ffn: FfnKind,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub window: u32,
    pub kv_source: Option<u32>,
    pub state_elems: u64,
    pub q_heads: Fact<u32>,
    /// Bits of the `f32` factor applied to `q . k`.
    pub attn_scale: Fact<u32>,
    pub position: Fact<PositionGeometry>,
    pub experts: Fact<ExpertGeometry>,
}

/// The layer geometry of audit section 10(b), as a typed record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub layers: Vec<LayerGeometry>,
    pub vocab_size: u32,
    /// The element type the checkpoint's configuration states.
    pub checkpoint_dtype: Fact<Dtype>,
    pub hidden_size: Fact<u32>,
    /// Bits of the `f32` normalisation epsilon.
    pub norm_eps: Fact<u32>,
    /// The tanh cap on the logits, or the statement that there is none.
    pub logit_softcap: Fact<LogitSoftcap>,
    pub tied_embeddings: Fact<bool>,
    pub rope_scaling: Fact<RopeScaling>,
}

named_fields! {
    /// A field of the geometry, for refusals and for `IdentityRecord::diff`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum LayerField {
        Kind => "kind",
        Ffn => "ffn",
        KvHeads => "kv_heads",
        HeadDim => "head_dim",
        Window => "window",
        KvSource => "kv_source",
        StateElems => "state_elems",
        QHeads => "q_heads",
        AttnScale => "attn_scale",
        Position => "position",
        Experts => "experts",
    }
}

/// One field of the geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeometryField {
    LayerCount,
    VocabSize,
    CheckpointDtype,
    HiddenSize,
    NormEps,
    LogitSoftcap,
    TiedEmbeddings,
    RopeScaling,
    Layer(usize, LayerField),
}

impl GeometryField {
    /// The model-level fields, in the order the encoding writes them. The
    /// layers follow.
    pub const MODEL: &'static [GeometryField] = &[
        GeometryField::LayerCount,
        GeometryField::VocabSize,
        GeometryField::CheckpointDtype,
        GeometryField::HiddenSize,
        GeometryField::NormEps,
        GeometryField::LogitSoftcap,
        GeometryField::TiedEmbeddings,
        GeometryField::RopeScaling,
    ];
}

impl fmt::Display for GeometryField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GeometryField::LayerCount => f.write_str("layer_count"),
            GeometryField::VocabSize => f.write_str("vocab_size"),
            GeometryField::CheckpointDtype => f.write_str("checkpoint_dtype"),
            GeometryField::HiddenSize => f.write_str("hidden_size"),
            GeometryField::NormEps => f.write_str("norm_eps"),
            GeometryField::LogitSoftcap => f.write_str("logit_softcap"),
            GeometryField::TiedEmbeddings => f.write_str("tied_embeddings"),
            GeometryField::RopeScaling => f.write_str("rope_scaling"),
            GeometryField::Layer(i, field) => write!(f, "layers[{i}].{}", field.name()),
        }
    }
}

impl GeometryField {
    /// Which file and key supply the field, said where an unknown one is
    /// refused so that the refusal names what to read. The keys are
    /// `config.json`'s (or `om-discover`'s family table, which may name the
    /// family's own key); the weight files are the checkpoint's
    /// `*.safetensors`.
    pub const fn supplied_by(self) -> &'static str {
        match self {
            GeometryField::LayerCount => "config.json num_hidden_layers",
            GeometryField::VocabSize => "config.json vocab_size",
            GeometryField::CheckpointDtype => "config.json torch_dtype or dtype",
            GeometryField::HiddenSize => "config.json hidden_size",
            GeometryField::NormEps => {
                "config.json rms_norm_eps (or the family's own key), else the family table"
            }
            GeometryField::LogitSoftcap => {
                "config.json final_logit_softcapping, else the family table"
            }
            GeometryField::TiedEmbeddings => {
                "config.json tie_word_embeddings, else the family table, else the weight files' \
                 tensor names"
            }
            GeometryField::RopeScaling => "config.json rope_parameters or rope_scaling",
            GeometryField::Layer(_, field) => match field {
                LayerField::QHeads => "config.json num_attention_heads",
                LayerField::AttnScale => "config.json head_dim and the family's query scale",
                LayerField::Position => {
                    "config.json rope_parameters, rope_theta, partial_rotary_factor"
                }
                LayerField::Experts => {
                    "config.json num_experts (or its family alias) and num_experts_per_tok (or \
                     the family's own key), else the family table"
                }
                LayerField::Kind
                | LayerField::Ffn
                | LayerField::KvHeads
                | LayerField::HeadDim
                | LayerField::Window
                | LayerField::KvSource
                | LayerField::StateElems => "config.json layer pattern and head fields",
            },
        }
    }
}

fn pairs_geometry(pairs: &om_engine_ir::model::RotaryPairs) -> PairsGeometry {
    PairsGeometry {
        dims: pairs.dims,
        freq_dims: pairs.freq_dims,
        layout: match pairs.layout {
            RopeLayout::HalfSplit { partner_offset } => PairLayout::HalfSplit { partner_offset },
            RopeLayout::Interleaved => PairLayout::Interleaved,
        },
    }
}

fn layer_geometry(facts: &om_engine_ir::model::LayerFacts) -> LayerGeometry {
    LayerGeometry {
        kind: facts.kind,
        ffn: facts.ffn,
        kv_heads: facts.kv_heads,
        head_dim: facts.head_dim,
        window: facts.window,
        kv_source: facts.kv_source,
        state_elems: facts.state_elems,
        q_heads: facts.q_heads,
        attn_scale: map_fact(facts.attn_scale, F32Bits::bits),
        position: map_fact(facts.position, |p| match p {
            PositionFacts::None => PositionGeometry::None,
            PositionFacts::Rope(r) => PositionGeometry::Rope {
                kind: r.kind,
                pairs: pairs_geometry(&r.pairs),
                theta_bits: r.theta.bits(),
                fraction_bits: r.fraction.bits(),
            },
        }),
        experts: facts.experts,
    }
}

fn map_fact<T, U>(fact: Fact<T>, f: impl FnOnce(T) -> U) -> Fact<U> {
    match fact {
        Fact::Known(v) => Fact::Known(f(v)),
        Fact::NotApplicable => Fact::NotApplicable,
        Fact::Unknown => Fact::Unknown,
    }
}

impl Geometry {
    /// The geometry the typed [`ModelFacts`] state: every field of the
    /// record is a field of the facts, so a field the facts do not state
    /// (`Fact::Unknown`) is unknown here, and an unknown field makes an
    /// identity refuse. Nothing is defaulted.
    pub fn from_facts(facts: &ModelFacts) -> Geometry {
        let n = &facts.numerics;
        Geometry {
            layers: facts.layers.iter().map(layer_geometry).collect(),
            vocab_size: facts.vocab_size,
            checkpoint_dtype: facts.dtype.map_or(Fact::Unknown, Fact::Known),
            hidden_size: Fact::Known(facts.hidden_size),
            norm_eps: map_fact(n.norm_eps, F32Bits::bits),
            logit_softcap: n.logit_softcap,
            tied_embeddings: n.tied_embeddings,
            rope_scaling: n.rope_scaling,
        }
    }

    /// The geometry the full description states: the geometry of its facts.
    /// A description with feature injections is refused: what they inject
    /// changes the numbers and the record has no field for it.
    pub fn from_description(model: &ModelDescription) -> Result<Geometry, OmError> {
        if !model.injections.is_empty() || model.feature_levels != 0 {
            return Err(OmError::Refused(format!(
                "core.geometry: feature injections change the numbers and the identity record \
                 has no field for them (injections={}, feature_levels={})",
                model.injections.len(),
                model.feature_levels
            )));
        }
        Ok(Geometry::from_facts(&model.facts()))
    }

    /// Every field with its canonical bytes, in encoding order. The first
    /// field that is [`Fact::Unknown`] is the error.
    pub fn fields(&self) -> Result<Vec<(GeometryField, Vec<u8>)>, GeometryField> {
        self.build(false)
    }

    fn build(&self, keyed: bool) -> Result<Vec<(GeometryField, Vec<u8>)>, GeometryField> {
        let mut out: Vec<(GeometryField, Vec<u8>)> = Vec::new();
        self.build_model_fields(keyed, &mut out)?;
        for (i, layer) in self.layers.iter().enumerate() {
            Self::build_layer_fields(layer, i, keyed, &mut out)?;
        }
        Ok(out)
    }

    fn build_model_fields(
        &self,
        keyed: bool,
        out: &mut Vec<(GeometryField, Vec<u8>)>,
    ) -> Result<(), GeometryField> {
        let Geometry {
            layers,
            vocab_size,
            checkpoint_dtype,
            hidden_size,
            norm_eps,
            logit_softcap,
            tied_embeddings,
            rope_scaling,
        } = self;
        out.push((
            GeometryField::LayerCount,
            (layers.len() as u32).to_le_bytes().to_vec(),
        ));
        out.push((GeometryField::VocabSize, vocab_size.to_le_bytes().to_vec()));
        let mut model_fact = |field: GeometryField, bytes: Option<Vec<u8>>| match bytes {
            Some(b) => {
                out.push((field, b));
                Ok(())
            }
            None => Err(field),
        };
        model_fact(
            GeometryField::CheckpointDtype,
            fact_bytes(checkpoint_dtype, keyed, |o, d| o.push(dtype_tag(*d))),
        )?;
        model_fact(
            GeometryField::HiddenSize,
            fact_bytes(hidden_size, keyed, |o, v| {
                o.extend_from_slice(&v.to_le_bytes())
            }),
        )?;
        model_fact(
            GeometryField::NormEps,
            fact_bytes(norm_eps, keyed, |o, v| {
                o.extend_from_slice(&v.to_le_bytes())
            }),
        )?;
        model_fact(
            GeometryField::LogitSoftcap,
            fact_bytes(logit_softcap, keyed, |o, v| match v {
                LogitSoftcap::Absent => o.push(0x01),
                LogitSoftcap::Tanh(cap) => {
                    o.push(0x02);
                    o.extend_from_slice(&cap.bits().to_le_bytes());
                }
            }),
        )?;
        model_fact(
            GeometryField::TiedEmbeddings,
            fact_bytes(tied_embeddings, keyed, |o, v| o.push(u8::from(*v))),
        )?;
        model_fact(
            GeometryField::RopeScaling,
            fact_bytes(rope_scaling, keyed, |o, s| {
                o.push(match s {
                    RopeScaling::None => 0x01,
                })
            }),
        )?;
        Ok(())
    }

    fn build_layer_fields(
        layer: &LayerGeometry,
        index: usize,
        keyed: bool,
        out: &mut Vec<(GeometryField, Vec<u8>)>,
    ) -> Result<(), GeometryField> {
        let LayerGeometry {
            kind,
            ffn,
            kv_heads,
            head_dim,
            window,
            kv_source,
            state_elems,
            q_heads,
            attn_scale,
            position,
            experts,
        } = layer;
        let at = |f: LayerField| GeometryField::Layer(index, f);
        out.push((at(LayerField::Kind), vec![layer_kind_tag(*kind)]));
        out.push((at(LayerField::Ffn), vec![ffn_tag(*ffn)]));
        out.push((at(LayerField::KvHeads), kv_heads.to_le_bytes().to_vec()));
        out.push((at(LayerField::HeadDim), head_dim.to_le_bytes().to_vec()));
        out.push((at(LayerField::Window), window.to_le_bytes().to_vec()));
        let mut source = Vec::new();
        match kv_source {
            None => source.push(0x00),
            Some(s) => {
                source.push(0x01);
                source.extend_from_slice(&s.to_le_bytes());
            }
        }
        out.push((at(LayerField::KvSource), source));
        out.push((
            at(LayerField::StateElems),
            state_elems.to_le_bytes().to_vec(),
        ));
        let mut layer_fact = |f: LayerField, bytes: Option<Vec<u8>>| match bytes {
            Some(b) => {
                out.push((at(f), b));
                Ok(())
            }
            None => Err(at(f)),
        };
        layer_fact(
            LayerField::QHeads,
            fact_bytes(q_heads, keyed, |o, v| o.extend_from_slice(&v.to_le_bytes())),
        )?;
        layer_fact(
            LayerField::AttnScale,
            fact_bytes(attn_scale, keyed, |o, v| {
                o.extend_from_slice(&v.to_le_bytes())
            }),
        )?;
        layer_fact(
            LayerField::Position,
            fact_bytes(position, keyed, |o, p| match p {
                PositionGeometry::None => o.push(0x01),
                PositionGeometry::Rope {
                    kind,
                    pairs,
                    theta_bits,
                    fraction_bits,
                } => {
                    o.push(0x02);
                    o.push(rope_kind_tag(*kind));
                    o.extend_from_slice(&pairs.dims.to_le_bytes());
                    o.extend_from_slice(&pairs.freq_dims.to_le_bytes());
                    match pairs.layout {
                        PairLayout::HalfSplit { partner_offset } => {
                            o.push(0x01);
                            o.extend_from_slice(&partner_offset.to_le_bytes());
                        }
                        PairLayout::Interleaved => o.push(0x02),
                    }
                    o.extend_from_slice(&theta_bits.to_le_bytes());
                    o.extend_from_slice(&fraction_bits.to_le_bytes());
                }
            }),
        )?;
        layer_fact(
            LayerField::Experts,
            fact_bytes(experts, keyed, |o, e| {
                o.extend_from_slice(&e.count.to_le_bytes());
                o.extend_from_slice(&e.top_k.to_le_bytes());
            }),
        )?;
        Ok(())
    }

    /// The first field that is [`Fact::Unknown`], in encoding order.
    pub(crate) fn first_unknown(&self) -> Option<GeometryField> {
        self.fields().err()
    }

    /// The canonical encoding (the `geometry` production above). Refuses a
    /// geometry with an unknown field, naming it.
    pub fn encode(&self) -> Result<Vec<u8>, OmError> {
        let fields = self.fields().map_err(|field| {
            refuse(
                "core.geometry",
                "a geometry with an unknown field has no encoding",
                format!("field={field}, hole={}", HoleId::Discover01),
            )
        })?;
        let mut out = Vec::new();
        out.extend_from_slice(GEOMETRY_MAGIC);
        out.extend_from_slice(&CORE_VERSION.to_le_bytes());
        for (_, bytes) in fields {
            out.extend_from_slice(&bytes);
        }
        Ok(out)
    }

    /// The first field in which the two geometries differ, or `None`. A
    /// different layer count is reported alone. An unknown field compares as
    /// its own state, so two incomplete geometries can be compared.
    pub fn first_difference(&self, other: &Geometry) -> Option<GeometryField> {
        if self.layers.len() != other.layers.len() {
            return Some(GeometryField::LayerCount);
        }
        let keyed = |g: &Geometry| {
            g.build(true)
                .expect("a keyed encoding has no unknown field")
        };
        keyed(self)
            .into_iter()
            .zip(keyed(other))
            .find(|(a, b)| a.1 != b.1)
            .map(|(a, _)| a.0)
    }

    /// Reads a geometry back.
    pub fn decode(bytes: &[u8], base: usize) -> Result<Geometry, OmError> {
        let mut r = Reader::new(bytes, base);
        r.header(GEOMETRY_MAGIC, "geometry")?;
        let at = r.at();
        let count = r.u32("layer count")?;
        r.limit(at, "layer count", u64::from(count), 1, MAX_LAYERS)?;
        if count == 0 {
            return Err(r.refuse_at(at, "a layer count of zero", "count=0, min=1"));
        }
        let vocab_size = r.u32("vocab size")?;
        let checkpoint_dtype = read_fact(&mut r, "checkpoint dtype", read_dtype)?;
        let hidden_size = read_fact(&mut r, "hidden size", |r, f| r.u32(f))?;
        let norm_eps = read_fact(&mut r, "norm epsilon", |r, f| r.u32(f))?;
        let logit_softcap = read_fact(&mut r, "logit soft cap", |r, f| {
            let at = r.at();
            match r.u8(f)? {
                0x01 => Ok(LogitSoftcap::Absent),
                0x02 => Ok(LogitSoftcap::Tanh(F32Bits::from_bits(
                    r.u32("logit soft cap")?,
                ))),
                tag => Err(r.unknown_tag(f, at, tag)),
            }
        })?;
        let tied_embeddings = read_fact(&mut r, "tied embeddings", |r, f| {
            let at = r.at();
            match r.u8(f)? {
                0 => Ok(false),
                1 => Ok(true),
                tag => Err(r.unknown_tag(f, at, tag)),
            }
        })?;
        let rope_scaling = read_fact(&mut r, "rope scaling", |r, f| {
            let at = r.at();
            match r.u8(f)? {
                0x01 => Ok(RopeScaling::None),
                tag => Err(r.unknown_tag(f, at, tag)),
            }
        })?;
        let mut layers = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let at = r.at();
            let kind = match r.u8("layer kind")? {
                1 => LayerKind::FullAttention,
                2 => LayerKind::SlidingAttention,
                3 => LayerKind::GatedDelta,
                4 => LayerKind::Mamba2,
                5 => LayerKind::MlpOnly,
                tag => return Err(r.unknown_tag("layer kind", at, tag)),
            };
            let at = r.at();
            let ffn = match r.u8("ffn kind")? {
                1 => FfnKind::None,
                2 => FfnKind::Dense,
                3 => FfnKind::Moe,
                tag => return Err(r.unknown_tag("ffn kind", at, tag)),
            };
            let kv_heads = r.u32("kv heads")?;
            let head_dim = r.u32("head dim")?;
            let window = r.u32("window")?;
            let at = r.at();
            let kv_source = match r.u8("kv source")? {
                0 => None,
                1 => Some(r.u32("kv source layer")?),
                tag => return Err(r.unknown_tag("kv source", at, tag)),
            };
            let state_elems = r.u64("state elems")?;
            let q_heads = read_fact(&mut r, "q heads", |r, f| r.u32(f))?;
            let attn_scale = read_fact(&mut r, "attention scale", |r, f| r.u32(f))?;
            let position = read_fact(&mut r, "position scheme", read_position)?;
            let experts = read_fact(&mut r, "experts", |r, f| {
                Ok(ExpertGeometry {
                    count: r.u32(f)?,
                    top_k: r.u32(f)?,
                })
            })?;
            layers.push(LayerGeometry {
                kind,
                ffn,
                kv_heads,
                head_dim,
                window,
                kv_source,
                state_elems,
                q_heads,
                attn_scale,
                position,
                experts,
            });
        }
        r.finish("geometry")?;
        Ok(Geometry {
            layers,
            vocab_size,
            checkpoint_dtype,
            hidden_size,
            norm_eps,
            logit_softcap,
            tied_embeddings,
            rope_scaling,
        })
    }
}

fn read_position(r: &mut Reader<'_>, field: &str) -> Result<PositionGeometry, OmError> {
    let at = r.at();
    match r.u8(field)? {
        0x01 => Ok(PositionGeometry::None),
        0x02 => {
            let at = r.at();
            let kind = match r.u8("rope kind")? {
                0x01 => RopeKind::Default,
                0x02 => RopeKind::MRope,
                0x03 => RopeKind::Proportional,
                tag => return Err(r.unknown_tag("rope kind", at, tag)),
            };
            let dims = r.u32("rope dims")?;
            let freq_dims = r.u32("rope frequency dims")?;
            let at = r.at();
            let layout = match r.u8("rope layout")? {
                0x01 => PairLayout::HalfSplit {
                    partner_offset: r.u32("rope partner offset")?,
                },
                0x02 => PairLayout::Interleaved,
                tag => return Err(r.unknown_tag("rope layout", at, tag)),
            };
            let theta_bits = r.u32("rope theta")?;
            let fraction_bits = r.u32("rope rotated share")?;
            Ok(PositionGeometry::Rope {
                kind,
                pairs: PairsGeometry {
                    dims,
                    freq_dims,
                    layout,
                },
                theta_bits,
                fraction_bits,
            })
        }
        tag => Err(r.unknown_tag(field, at, tag)),
    }
}

const fn rope_kind_tag(k: RopeKind) -> u8 {
    match k {
        RopeKind::Default => 0x01,
        RopeKind::MRope => 0x02,
        RopeKind::Proportional => 0x03,
    }
}

const fn layer_kind_tag(k: LayerKind) -> u8 {
    match k {
        LayerKind::FullAttention => 1,
        LayerKind::SlidingAttention => 2,
        LayerKind::GatedDelta => 3,
        LayerKind::Mamba2 => 4,
        LayerKind::MlpOnly => 5,
    }
}

const fn ffn_tag(k: FfnKind) -> u8 {
    match k {
        FfnKind::None => 1,
        FfnKind::Dense => 2,
        FfnKind::Moe => 3,
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::ir::read::tests::message;
    use om_engine_ir::model::{
        Attention, FamilyStatus, LayerDescription, Mixer, ModelNumerics, Origin, Position,
        RopeOrigin, RotaryPairs, Span,
    };

    pub(in crate::ir) fn cap(v: f32) -> Fact<LogitSoftcap> {
        Fact::Known(LogitSoftcap::Tanh(F32Bits::from_bits(v.to_bits())))
    }

    fn pairs() -> PairsGeometry {
        PairsGeometry {
            dims: 8,
            freq_dims: 8,
            layout: PairLayout::Interleaved,
        }
    }

    fn attention_layer(ffn: FfnKind) -> LayerGeometry {
        LayerGeometry {
            kind: LayerKind::FullAttention,
            ffn,
            kv_heads: 2,
            head_dim: 8,
            window: 0,
            kv_source: None,
            state_elems: 0,
            q_heads: Fact::Known(4),
            attn_scale: Fact::Known(0.35f32.to_bits()),
            position: Fact::Known(PositionGeometry::Rope {
                kind: RopeKind::Default,
                pairs: pairs(),
                theta_bits: 10000.0f32.to_bits(),
                fraction_bits: 1.0f32.to_bits(),
            }),
            experts: if ffn == FfnKind::Moe {
                Fact::Known(ExpertGeometry { count: 8, top_k: 2 })
            } else {
                Fact::NotApplicable
            },
        }
    }

    fn recurrent_layer() -> LayerGeometry {
        LayerGeometry {
            kind: LayerKind::GatedDelta,
            ffn: FfnKind::Dense,
            kv_heads: 0,
            head_dim: 0,
            window: 0,
            kv_source: None,
            state_elems: 64,
            q_heads: Fact::NotApplicable,
            attn_scale: Fact::NotApplicable,
            position: Fact::NotApplicable,
            experts: Fact::NotApplicable,
        }
    }

    pub(in crate::ir) fn geometry() -> Geometry {
        Geometry {
            layers: vec![
                attention_layer(FfnKind::Dense),
                recurrent_layer(),
                attention_layer(FfnKind::Moe),
            ],
            vocab_size: 260,
            checkpoint_dtype: Fact::Known(Dtype::Bf16),
            hidden_size: Fact::Known(32),
            norm_eps: Fact::Known(1e-6f32.to_bits()),
            logit_softcap: cap(30.0),
            tied_embeddings: Fact::Known(true),
            rope_scaling: Fact::Known(RopeScaling::None),
        }
    }

    pub(in crate::ir) fn description() -> ModelDescription {
        let attn = |kv_source| LayerDescription {
            mixer: Mixer::Attention(Attention {
                span: Span::Global,
                q_heads: 4,
                kv_heads: 2,
                head_dim: 8,
                scale: 0.5,
                position: Position::Rope {
                    kind: RopeKind::Default,
                    pairs: RotaryPairs {
                        dims: 8,
                        freq_dims: 8,
                        layout: RopeLayout::Interleaved,
                    },
                    theta: 10000.0,
                    fraction: 1.0,
                    origin: RopeOrigin {
                        scheme: Origin::Stated,
                        fraction: Origin::Stated,
                    },
                },
                kv_source,
            }),
            ffn: FfnKind::Moe,
        };
        ModelDescription {
            layers: vec![
                attn(None),
                LayerDescription {
                    mixer: Mixer::GatedDelta { state_elems: 64 },
                    ffn: FfnKind::Dense,
                },
            ],
            hidden_size: 32,
            vocab_size: 260,
            dtype: Some(Dtype::Bf16),
            family: FamilyStatus::Unlisted,
            conventions: vec![],
            tppe: None,
            injections: vec![],
            feature_levels: 0,
            numerics: ModelNumerics::UNKNOWN,
            experts: Fact::Unknown,
        }
    }

    /// The same description with every model-level numeric fact stated, as
    /// `om-discover` states them for a checkpoint whose files give them.
    pub(in crate::ir) fn stated_description() -> ModelDescription {
        let mut d = description();
        d.numerics = ModelNumerics {
            norm_eps: Fact::Known(F32Bits::from_bits(1e-6f32.to_bits())),
            logit_softcap: Fact::Known(LogitSoftcap::Absent),
            tied_embeddings: Fact::Known(true),
            rope_scaling: Fact::Known(RopeScaling::None),
            weights: Fact::Unknown,
        };
        d.experts = Fact::Known(ExpertGeometry { count: 8, top_k: 2 });
        d
    }

    /// The fields of audit 10(b) that a description leaves unknown when it
    /// states none of the model-level numeric facts, found by asking the
    /// geometry built from its facts one question at a time. Hidden size,
    /// and per attention layer the query heads, scale and position, are
    /// stated by every description: they are not on this list any more.
    #[test]
    fn facts_leave_exactly_these_geometry_fields_unknown() {
        let facts = description().facts();
        let mut g = Geometry::from_facts(&facts);
        let mut unknown = Vec::new();
        while let Some(field) = g.first_unknown() {
            unknown.push(field.to_string());
            match field {
                GeometryField::HiddenSize => g.hidden_size = Fact::NotApplicable,
                GeometryField::NormEps => g.norm_eps = Fact::NotApplicable,
                GeometryField::LogitSoftcap => g.logit_softcap = Fact::NotApplicable,
                GeometryField::TiedEmbeddings => g.tied_embeddings = Fact::NotApplicable,
                GeometryField::RopeScaling => g.rope_scaling = Fact::NotApplicable,
                GeometryField::Layer(i, LayerField::QHeads) => {
                    g.layers[i].q_heads = Fact::NotApplicable
                }
                GeometryField::Layer(i, LayerField::AttnScale) => {
                    g.layers[i].attn_scale = Fact::NotApplicable
                }
                GeometryField::Layer(i, LayerField::Position) => {
                    g.layers[i].position = Fact::NotApplicable
                }
                GeometryField::Layer(i, LayerField::Experts) => {
                    g.layers[i].experts = Fact::NotApplicable
                }
                other => panic!("a field the facts do state is unknown: {other}"),
            }
        }
        assert_eq!(
            unknown,
            [
                "norm_eps",
                "logit_softcap",
                "tied_embeddings",
                "rope_scaling",
                "layers[0].experts",
            ]
        );
        // What the facts do state is known.
        assert_eq!(g.checkpoint_dtype, Fact::Known(Dtype::Bf16));
        assert_eq!(g.hidden_size, Fact::Known(32));
        // A description that states every model-level fact leaves none.
        let stated = Geometry::from_facts(&stated_description().facts());
        assert_eq!(stated.first_unknown(), None);
    }

    #[test]
    fn the_description_states_what_the_facts_state_and_nothing_more() {
        let g = Geometry::from_description(&description()).unwrap();
        assert_eq!(g.hidden_size, Fact::Known(32));
        assert_eq!(g.layers[0].q_heads, Fact::Known(4));
        assert_eq!(g.layers[0].attn_scale, Fact::Known(0.5f32.to_bits()));
        assert_eq!(g.layers[1].q_heads, Fact::NotApplicable);
        // Not stated by this description: they stay unknown, not defaulted.
        assert_eq!(g.norm_eps, Fact::Unknown);
        assert_eq!(g.layers[0].experts, Fact::Unknown);
        assert_eq!(g.layers[1].experts, Fact::NotApplicable);
        // Stated by the description that states them.
        let g = Geometry::from_description(&stated_description()).unwrap();
        assert_eq!(g.norm_eps, Fact::Known(1e-6f32.to_bits()));
        assert_eq!(g.logit_softcap, Fact::Known(LogitSoftcap::Absent));
        assert_eq!(
            g.layers[0].experts,
            Fact::Known(ExpertGeometry { count: 8, top_k: 2 })
        );
        let mut d = description();
        d.feature_levels = 1;
        assert!(message(Geometry::from_description(&d)).contains("feature injections"));
    }

    #[test]
    fn a_geometry_round_trips_and_its_encoding_is_canonical() {
        let g = geometry();
        let bytes = g.encode().unwrap();
        assert_eq!(&bytes[..16], GEOMETRY_MAGIC);
        assert_eq!(&bytes[16..18], &CORE_VERSION.to_le_bytes());
        assert_eq!(&bytes[18..22], &3u32.to_le_bytes(), "layer count");
        assert_eq!(&bytes[22..26], &260u32.to_le_bytes(), "vocab size");
        let back = Geometry::decode(&bytes, 0).unwrap();
        assert_eq!(back, g);
        assert_eq!(back.encode().unwrap(), bytes);
    }

    #[test]
    fn a_geometry_cut_anywhere_or_with_a_byte_added_is_refused_with_an_offset() {
        let bytes = geometry().encode().unwrap();
        for len in 0..bytes.len() {
            let m = message(Geometry::decode(&bytes[..len], 100));
            assert!(
                m.starts_with("core.decode:") && m.contains("offset="),
                "{len}: {m}"
            );
        }
        let mut more = bytes.clone();
        more.push(0);
        let m = message(Geometry::decode(&more, 0));
        assert!(m.contains(&format!("offset={}", bytes.len())), "{m}");
    }

    #[test]
    fn a_geometry_with_a_wrong_header_or_tag_is_refused_where_it_is() {
        let bytes = geometry().encode().unwrap();
        let mut wrong = bytes.clone();
        wrong[0] ^= 1;
        assert!(message(Geometry::decode(&wrong, 0)).contains("offset=0"));
        let mut version = bytes.clone();
        version[16] = 2;
        let m = message(Geometry::decode(&version, 0));
        assert!(m.contains("offset=16") && m.contains("version"), "{m}");
        // The tag of checkpoint_dtype: 0x01 known | 0x02 not applicable.
        let mut tag = bytes.clone();
        tag[26] = 0x00;
        let m = message(Geometry::decode(&tag, 0));
        assert!(m.contains("offset=26") && m.contains("tag=0x00"), "{m}");
        tag[26] = 0x03;
        assert!(message(Geometry::decode(&tag, 0)).contains("tag=0x03"));
        // Zero layers and too many layers.
        let mut zero = bytes.clone();
        zero[18..22].copy_from_slice(&0u32.to_le_bytes());
        assert!(message(Geometry::decode(&zero, 0)).contains("offset=18"));
        let mut many = bytes.clone();
        many[18..22].copy_from_slice(&u32::MAX.to_le_bytes());
        let m = message(Geometry::decode(&many, 0));
        assert!(
            m.contains("offset=18") && m.contains("count=4294967295"),
            "{m}"
        );
    }

    #[test]
    fn an_unknown_has_no_byte_in_a_geometry_and_the_decoder_never_makes_one() {
        let bytes = geometry().encode().unwrap();
        assert!(Geometry::decode(&bytes, 0)
            .unwrap()
            .first_unknown()
            .is_none());
        // tag 0x03 is what a keyed comparison uses internally; it is never
        // accepted as input
        let mut b = bytes;
        b[26] = 0x03;
        assert!(Geometry::decode(&b, 0).is_err());
    }

    #[test]
    fn the_three_rotary_kinds_have_three_tags_and_a_cap_is_not_no_cap() {
        let mut tags = Vec::new();
        for kind in RopeKind::ALL {
            let mut g = geometry();
            if let Fact::Known(PositionGeometry::Rope { kind: k, .. }) = &mut g.layers[0].position {
                *k = *kind;
            }
            let bytes = g.encode().unwrap();
            assert_eq!(Geometry::decode(&bytes, 0).unwrap(), g);
            // Pinned: writer and reader agree on any numbering, records on this one.
            assert_eq!(rope_kind_tag(*kind), tags.len() as u8 + 1);
            tags.push(bytes);
        }
        assert_eq!(tags.len(), 3);
        for i in 0..tags.len() {
            for j in i + 1..tags.len() {
                assert_ne!(tags[i], tags[j]);
            }
        }
        // "no cap" and a cap of any value are different records; so are two caps.
        let mut absent = geometry();
        absent.logit_softcap = Fact::Known(LogitSoftcap::Absent);
        assert_ne!(absent.encode().unwrap(), geometry().encode().unwrap());
        // An absent cap is the tag alone; a cap is the tag and its four bytes.
        let (a, c) = (absent.encode().unwrap(), geometry().encode().unwrap());
        assert_eq!(c.len(), a.len() + 4);
        assert_eq!(Geometry::decode(&a, 0).unwrap(), absent);
        assert_eq!(Geometry::decode(&c, 0).unwrap(), geometry());
        let mut other = geometry();
        other.logit_softcap = cap(31.0);
        assert_ne!(other.encode().unwrap(), geometry().encode().unwrap());
    }
}
