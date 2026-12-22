//! Typed records of the persistent model core: the identity record and the
//! step and request receipt bodies (ONE_MIND.md §3.4.5, "The persistent core
//! with receipts: specification"; packet P2-37).
//!
//! Plain data and its canonical byte encoding. Nothing here hashes: `om-ir`
//! has no SHA-256, so it only defines the bytes that `om-core` hashes.
//! Identifiers are fixed-size digests and closed enums. No `String` is an
//! identity, and no JSON is read or written.
//!
//! Provenance: ours, written against section 10 of
//! `evidence/intake/hypercore/AUDIT.txt` and findings H1, H2, H3, H8. The
//! CoreLM source persisted nothing, bound no identity to a page and minted no
//! step receipt; no code was carried over.
//!
//! # The identity record
//!
//! An [`IdentityRecord`] is what a page, a snapshot or a replay is valid for:
//! the weights digest, the tokenizer (vocabulary digest and template digest),
//! the layer [`Geometry`] and its digest, the [`ElementTypes`], the
//! [`NumericProfile`] and the [`AdapterDigest`]. [`IdentityRecord::diff`]
//! names the first component that differs, and for the geometry the field.
//!
//! ## Unknown is not a default
//!
//! Each geometry field is a [`Fact`]: `Known(value)`, `NotApplicable` or
//! `Unknown`. [`Geometry::from_facts`] states every field the typed
//! [`ModelFacts`] state (hidden size, norm epsilon, logit soft cap, tying,
//! rotary scaling, and per layer the query heads, attention scale, position
//! scheme and experts) and leaves `Unknown` exactly the ones the facts leave
//! `Unknown`: `om-discover` leaves a fact `Unknown` when no file states it
//! and no named family rule supplies it, or when only a weight file can
//! (the weights' scale and bias types; tying, when neither the
//! configuration nor the family says). An `Unknown` anywhere makes
//! [`IdentityRecord::new`] refuse, naming the field, the file and key that
//! supply it, and hole `H-DISCOVER-01`. No field has a default value.
//! `NotApplicable` is derived from a layer's kind where that is a fact (a
//! recurrent layer has no query heads), and for the fields of a model that
//! has no such part it is accepted only under the one kernel family that
//! has none: the CPU reference executor, whose numbers are a hash and not a
//! transformer (`native/rt/rt_reference_executor.cpp`, header). "No logit
//! cap" is not `NotApplicable`: it is the value [`LogitSoftcap::Absent`], so
//! a real kernel family can be attached with it.
//!
//! # What is checked when
//!
//! A [`GeometryField`] path names every field. [`IdentityRecord`], like
//! `Plan` in the harness IR, has private fields: the only ways to get one are
//! [`IdentityRecord::new`] and [`IdentityRecord::decode`], and both apply the
//! same rules.
//!
//! A refusal has the shape `<site>: <what is wrong> (<key>=<value>, ...)`.
//! Decoding names the byte offset (`core.decode: ... (offset=57, ...)`).
//!
//! # The receipt bodies
//!
//! A step body and a request body are each split in two. The *deterministic*
//! part ([`StepDeterministic`], [`RequestDeterministic`]) is encoded, hashed
//! and chained; replay must reproduce it. The *measured* part
//! ([`StepMeasured`], [`RequestMeasured`]) holds durations; it has its own
//! encoding and is never in the digest preimage. A field the engine cannot
//! supply is [`Reported::NotReported`] with a [`NotReportedReason`]: it is
//! encoded and hashed as exactly that, never as zero.
//!
//! Each deterministic type lists its fields once, in `fields()`, by
//! destructuring the struct without `..`: adding a field breaks the build
//! there until the field has a name in the field enum and an encoding.
//!
//! # The canonical encodings
//!
//! Integers are fixed width and little-endian. A `bytes` field is a `u32`
//! length and then that many bytes. A list is a `u32` count (or a `u16` count
//! where the specification says `u16`) and then its elements. A `digest` is
//! 32 raw bytes. Every enum is one tag byte and tag 0 is never used. Offsets
//! are those the decoder reports, counted from the first byte of the input.
//!
//! ```text
//! fact<T>      = 0x01 T | 0x02            (known | not applicable; unknown has no encoding)
//! reported<T>  = 0x01 T | 0x02 reason:u8  (value | not reported)
//!
//! geometry     = "om-core-geometry" (16)  version:u16 (=1)
//!                layer_count:u32 (1 ..= 4096)  vocab_size:u32
//!                checkpoint_dtype:fact<dtype>  hidden_size:fact<u32>
//!                norm_eps:fact<u32 bits>  logit_softcap:fact<softcap>
//!                tied_embeddings:fact<u8 0|1>  rope_scaling:fact<scaling:u8>
//!                layer*
//! softcap      = 0x01 absent | 0x02 cap:u32 bits
//! layer        = kind:u8 ffn:u8 kv_heads:u32 head_dim:u32 window:u32
//!                kv_source:u8 (0 none | 1 then u32)  state_elems:u64
//!                q_heads:fact<u32>  attn_scale:fact<u32 bits>
//!                position:fact<position>  experts:fact<count:u32 top_k:u32>
//! position     = 0x01 none | 0x02 kind:u8 (1 default | 2 mrope | 3 proportional)
//!                pairs theta:u32 bits fraction:u32 bits
//! pairs        = dims:u32 freq_dims:u32 (0x01 half-split offset:u32 | 0x02 interleaved)
//! elements     = kv state activation accumulation:fact<dtype>  weights:fact<weights>
//! weights      = 0x01 dense dtype | 0x02 affine bits:u8 group:u32 scale:dtype bias:dtype
//!              | 0x03 affine-overridden bits:u8 group:u32 scale:dtype bias:dtype overrides:digest
//! profile      = kernel_family:u8  math_class:u8
//! adapter      = 0x01 none | 0x02 digest
//!
//! identity     = "om-core-identity" (16)  version:u16 (=1)
//!                weights:digest vocabulary:digest template:digest geometry_digest:digest
//!                geometry:bytes  elements  profile  adapter
//!
//! step         = "om-core-step" (12)  version:u16 (=1 | =2)
//!                identity:digest request_id:u64 step_index:u32 phase:u8
//!                position_start:u32  rows:u16 (1 ..= 65535) input_token:u32*
//!                output:(0x01 | 0x02 token:u32)*rows  sampling
//!                plan_id:u64 engine_receipt:digest  band:reported<u16>
//!                [version 2 only: kernels:reported<count:u32 (1 ..= 65536) kernel*>]
//!                launches:reported<count:u32 (<= 65536) launch*>
//!                weight_bytes_read:reported<u64>
//!                pages_read:page_refs  pages_appended:page_refs
//!                state_after:reported<(0x01 | 0x02 digest)>
//!                logits:reported<digest>  store_calls compiles graph_builds:reported<u32>
//!                refusal:(0x01 | 0x02 hole:bytes operation:(0x01 | 0x02 u16))  prev:digest
//! launch       = operation:u16 variant:u16 layer:u16 rows:u16 bytes_read:u64 bytes_written:u64
//! kernel       = operation:u16 variant:u16 bytes_read:reported<u64>
//!
//! A step is written as version 1, without the kernels field, exactly when
//! its kernels are not reported for want of a kernel registry; otherwise as
//! version 2 with it. So a step of a build or run that binds no kernels has
//! the bytes, digest and chain it had before the field existed, and a
//! version 2 step that says "no kernel registry" is refused as not
//! canonical.
//! page_refs    = count:u32 (<= 65536) (id:u64 digest)*
//! sampling     = 0x01 tie:u8 | 0x02 seed:u64 temperature:u32 bits top_p:u32 bits top_k:u32 tie:u8
//!
//! step_time    = "om-core-step-time" (17)  version:u16 (=1)
//!                wall_ns:u64 encode_ns:u64 gpu_ns:reported<u64>
//!                launch_times:reported<count:u32 (gpu_ns:u64 encode_ns:u64)*>
//!
//! request      = "om-core-request" (15)  version:u16 (=1)
//!                identity:digest request_id:u64 request_digest:digest prompt_tokens:u32
//!                sampling token_budget:u32 time_budget_ms:u32
//!                pages_restored:page_refs pages_published:page_refs
//!                snapshots_restored:digests snapshots_published:digests
//!                step_count:u32 first_step:digest last_step:digest
//!                output_digest:digest output_tokens:u32 stop:u8
//!                weight_bytes kv_bytes:reported<u64>  store_calls compiles graph_builds:reported<u32>
//!                refusals:count:u32 (<= 65536) refusal*  previous_request:digest
//! digests      = count:u32 (<= 65536) digest*
//! request_time = "om-core-request-time" (20)  version:u16 (=1)  total_wall_ns:u64
//! ```
//!
//! Every float of a record is the bit pattern of an `f32` made by rule F32-1
//! (`om_ir::model::F32Bits`): the nearest `f64` to the text, then the nearest
//! `f32`, positive and finite, so two spellings of one number are one record.
//!
//! `decode(encode(x)) == x` and `encode(decode(b)) == b` for every accepted
//! `b`. The first bytes carry the kind and version, so a step and a request
//! can never share a digest.

use crate::harness::Digest32;
use crate::model::{
    Dtype, F32Bits, FfnKind, LayerKind, LogitSoftcap, ModelDescription, ModelFacts, PositionFacts,
    RopeKind, RopeLayout,
};
pub use crate::model::{ExpertGeometry, RopeScaling, WeightFormat};
use crate::{HoleId, OmError};
use std::fmt;

/// First bytes of a geometry encoding.
pub const GEOMETRY_MAGIC: &[u8; 16] = b"om-core-geometry";
/// First bytes of an identity record encoding.
pub const IDENTITY_MAGIC: &[u8; 16] = b"om-core-identity";
/// First bytes of a step body encoding.
pub const STEP_MAGIC: &[u8; 12] = b"om-core-step";
/// First bytes of a step's measured part.
pub const STEP_TIME_MAGIC: &[u8; 17] = b"om-core-step-time";
/// First bytes of a request body encoding.
pub const REQUEST_MAGIC: &[u8; 15] = b"om-core-request";
/// First bytes of a request's measured part.
pub const REQUEST_TIME_MAGIC: &[u8; 20] = b"om-core-request-time";
/// The encoding version of every record in this module.
pub const CORE_VERSION: u16 = 1;
/// The step encoding version that carries the kernels chosen for the step
/// (K-R3). Written only for a step whose kernels are anything but "no
/// kernel registry"; see the grammar above.
pub const STEP_KERNELS_VERSION: u16 = 2;

/// Most layers a geometry may hold.
pub const MAX_LAYERS: usize = 4096;
/// Most rows (tokens) one step may carry.
pub const MAX_ROWS: usize = u16::MAX as usize;
/// Longest page-reference, snapshot, launch or refusal list in one record.
pub const MAX_LIST: usize = 1 << 16;

// ------------------------------------------------------------------- facts

/// A value of the record, or the statement that there is none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fact<T> {
    Known(T),
    /// The part this field describes does not exist for this model or this
    /// kernel family.
    NotApplicable,
    /// Not stated by what the record was built from. A record with an unknown
    /// field cannot be built for an attach ([`IdentityRecord::new`]).
    Unknown,
}

impl<T> Fact<T> {
    pub const fn is_unknown(&self) -> bool {
        matches!(self, Fact::Unknown)
    }
    pub const fn is_known(&self) -> bool {
        matches!(self, Fact::Known(_))
    }
    pub const fn is_not_applicable(&self) -> bool {
        matches!(self, Fact::NotApplicable)
    }
}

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
    /// the rotated share of a head (rule F32-1 of `om_ir::model`).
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

/// A field of the geometry, for refusals and for [`IdentityRecord::diff`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerField {
    Kind,
    Ffn,
    KvHeads,
    HeadDim,
    Window,
    KvSource,
    StateElems,
    QHeads,
    AttnScale,
    Position,
    Experts,
}

impl LayerField {
    /// In the order the encoding writes them.
    pub const ALL: &'static [LayerField] = &[
        LayerField::Kind,
        LayerField::Ffn,
        LayerField::KvHeads,
        LayerField::HeadDim,
        LayerField::Window,
        LayerField::KvSource,
        LayerField::StateElems,
        LayerField::QHeads,
        LayerField::AttnScale,
        LayerField::Position,
        LayerField::Experts,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            LayerField::Kind => "kind",
            LayerField::Ffn => "ffn",
            LayerField::KvHeads => "kv_heads",
            LayerField::HeadDim => "head_dim",
            LayerField::Window => "window",
            LayerField::KvSource => "kv_source",
            LayerField::StateElems => "state_elems",
            LayerField::QHeads => "q_heads",
            LayerField::AttnScale => "attn_scale",
            LayerField::Position => "position",
            LayerField::Experts => "experts",
        }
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

fn pairs_geometry(pairs: &crate::model::RotaryPairs) -> PairsGeometry {
    PairsGeometry {
        dims: pairs.dims,
        freq_dims: pairs.freq_dims,
        layout: match pairs.layout {
            RopeLayout::HalfSplit { partner_offset } => PairLayout::HalfSplit { partner_offset },
            RopeLayout::Interleaved => PairLayout::Interleaved,
        },
    }
}

fn layer_geometry(facts: &crate::model::LayerFacts) -> LayerGeometry {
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
    pub fn first_unknown(&self) -> Option<GeometryField> {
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

fn read_dtype(r: &mut Reader<'_>, field: &str) -> Result<Dtype, OmError> {
    let at = r.at();
    match r.u8(field)? {
        1 => Ok(Dtype::F32),
        2 => Ok(Dtype::Bf16),
        3 => Ok(Dtype::F16),
        tag => Err(r.unknown_tag(field, at, tag)),
    }
}

const fn dtype_tag(d: Dtype) -> u8 {
    match d {
        Dtype::F32 => 1,
        Dtype::Bf16 => 2,
        Dtype::F16 => 3,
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

/// The bytes of a fact. An unknown fact has no encoding: `None`, unless
/// `keyed`, which gives it the byte 0x03 so that two records can be compared
/// before either is complete. Keyed bytes are never written to a log.
fn fact_bytes<T>(
    fact: &Fact<T>,
    keyed: bool,
    put: impl FnOnce(&mut Vec<u8>, &T),
) -> Option<Vec<u8>> {
    match fact {
        Fact::Known(v) => {
            let mut out = vec![0x01];
            put(&mut out, v);
            Some(out)
        }
        Fact::NotApplicable => Some(vec![0x02]),
        Fact::Unknown => keyed.then(|| vec![0x03]),
    }
}

fn read_fact<'a, T>(
    r: &mut Reader<'a>,
    field: &str,
    read: impl FnOnce(&mut Reader<'a>, &str) -> Result<T, OmError>,
) -> Result<Fact<T>, OmError> {
    let at = r.at();
    match r.u8(field)? {
        0x01 => Ok(Fact::Known(read(r, field)?)),
        0x02 => Ok(Fact::NotApplicable),
        tag => Err(r.unknown_tag(field, at, tag)),
    }
}

// ---------------------------------------------------- element types, profile

/// The element types a page or a replay is valid for (audit 10(b), "Element
/// type").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElementTypes {
    /// K/V pages. Not applicable to a model with no attention layer.
    pub kv: Fact<Dtype>,
    /// Recurrent state. Not applicable to a model with no recurrent layer.
    pub state: Fact<Dtype>,
    pub activation: Fact<Dtype>,
    pub accumulation: Fact<Dtype>,
    pub weights: Fact<WeightFormat>,
}

/// What the kernel set computes in. These are not facts of a checkpoint: no
/// file states them, the executor that runs the model chooses them
/// (ONE_MIND.md §3.4.4, rule AI-K3: pages and state are stored in the chosen
/// set's element type).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelTypes {
    /// K/V pages and recurrent state.
    pub store: Dtype,
    pub activation: Dtype,
    pub accumulation: Dtype,
}

impl ElementTypes {
    /// The element types of a model run by a kernel set: K/V and state in
    /// the set's store type, only where the model has the part; the weight
    /// format as the model's facts state it (`Unknown` when no weight file
    /// has been read).
    pub fn for_model(facts: &ModelFacts, kernels: KernelTypes) -> ElementTypes {
        let attention = facts.layers.iter().any(|l| l.kind.is_attention());
        let recurrent = facts.layers.iter().any(|l| l.kind.is_recurrent());
        let part = |has: bool| {
            if has {
                Fact::Known(kernels.store)
            } else {
                Fact::NotApplicable
            }
        };
        ElementTypes {
            kv: part(attention),
            state: part(recurrent),
            activation: Fact::Known(kernels.activation),
            accumulation: Fact::Known(kernels.accumulation),
            weights: facts.numerics.weights,
        }
    }

    /// Nothing stated.
    pub const UNKNOWN: ElementTypes = ElementTypes {
        kv: Fact::Unknown,
        state: Fact::Unknown,
        activation: Fact::Unknown,
        accumulation: Fact::Unknown,
        weights: Fact::Unknown,
    };
}

/// A field of [`ElementTypes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElementField {
    Kv,
    State,
    Activation,
    Accumulation,
    Weights,
}

impl ElementField {
    pub const ALL: &'static [ElementField] = &[
        ElementField::Kv,
        ElementField::State,
        ElementField::Activation,
        ElementField::Accumulation,
        ElementField::Weights,
    ];

    /// Which input supplies the field, said where an unknown one is
    /// refused. The kernel set chooses the first four; only the weight
    /// files' headers give the weights' scale and bias types.
    pub const fn supplied_by(self) -> &'static str {
        match self {
            ElementField::Kv | ElementField::State => {
                "the kernel set (ElementTypes::for_model, store type)"
            }
            ElementField::Activation | ElementField::Accumulation => {
                "the kernel set (ElementTypes::for_model, math types)"
            }
            ElementField::Weights => {
                "config.json quantization and the weight files' tensor headers \
                 (*.scales and *.biases element types)"
            }
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            ElementField::Kv => "kv",
            ElementField::State => "state",
            ElementField::Activation => "activation",
            ElementField::Accumulation => "accumulation",
            ElementField::Weights => "weights",
        }
    }
}

impl ElementTypes {
    /// Every field with its canonical bytes, in encoding order; the first
    /// unknown one is the error.
    pub fn fields(&self) -> Result<Vec<(ElementField, Vec<u8>)>, ElementField> {
        self.build(false)
    }

    fn build(&self, keyed: bool) -> Result<Vec<(ElementField, Vec<u8>)>, ElementField> {
        let ElementTypes {
            kv,
            state,
            activation,
            accumulation,
            weights,
        } = self;
        let dtype = |o: &mut Vec<u8>, d: &Dtype| o.push(dtype_tag(*d));
        Ok(vec![
            (
                ElementField::Kv,
                fact_bytes(kv, keyed, dtype).ok_or(ElementField::Kv)?,
            ),
            (
                ElementField::State,
                fact_bytes(state, keyed, dtype).ok_or(ElementField::State)?,
            ),
            (
                ElementField::Activation,
                fact_bytes(activation, keyed, dtype).ok_or(ElementField::Activation)?,
            ),
            (
                ElementField::Accumulation,
                fact_bytes(accumulation, keyed, dtype).ok_or(ElementField::Accumulation)?,
            ),
            (
                ElementField::Weights,
                fact_bytes(weights, keyed, |o, w| match w {
                    WeightFormat::Dense(d) => {
                        o.push(0x01);
                        o.push(dtype_tag(*d));
                    }
                    WeightFormat::Affine {
                        bits,
                        group_size,
                        scale,
                        bias,
                    } => {
                        o.push(0x02);
                        o.push(*bits);
                        o.extend_from_slice(&group_size.to_le_bytes());
                        o.push(dtype_tag(*scale));
                        o.push(dtype_tag(*bias));
                    }
                    WeightFormat::AffineOverridden {
                        bits,
                        group_size,
                        scale,
                        bias,
                        overrides,
                    } => {
                        o.push(0x03);
                        o.push(*bits);
                        o.extend_from_slice(&group_size.to_le_bytes());
                        o.push(dtype_tag(*scale));
                        o.push(dtype_tag(*bias));
                        o.extend_from_slice(overrides);
                    }
                })
                .ok_or(ElementField::Weights)?,
            ),
        ])
    }

    /// The `elements` production. An unknown field has no encoding.
    pub fn encode(&self) -> Result<Vec<u8>, ElementField> {
        let mut out = Vec::new();
        for (_, bytes) in self.fields()? {
            out.extend_from_slice(&bytes);
        }
        Ok(out)
    }

    fn decode_from(r: &mut Reader<'_>) -> Result<ElementTypes, OmError> {
        let kv = read_fact(r, "kv element type", read_dtype)?;
        let state = read_fact(r, "state element type", read_dtype)?;
        let activation = read_fact(r, "activation element type", read_dtype)?;
        let accumulation = read_fact(r, "accumulation element type", read_dtype)?;
        let weights = read_fact(r, "weight format", |r, f| {
            let at = r.at();
            match r.u8(f)? {
                0x01 => Ok(WeightFormat::Dense(read_dtype(r, "weight dtype")?)),
                0x02 => Ok(WeightFormat::Affine {
                    bits: r.u8("weight bits")?,
                    group_size: r.u32("weight group size")?,
                    scale: read_dtype(r, "scale dtype")?,
                    bias: read_dtype(r, "bias dtype")?,
                }),
                0x03 => Ok(WeightFormat::AffineOverridden {
                    bits: r.u8("weight bits")?,
                    group_size: r.u32("weight group size")?,
                    scale: read_dtype(r, "scale dtype")?,
                    bias: read_dtype(r, "bias dtype")?,
                    overrides: r.digest("weight overrides digest")?.0,
                }),
                tag => Err(r.unknown_tag(f, at, tag)),
            }
        })?;
        Ok(ElementTypes {
            kv,
            state,
            activation,
            accumulation,
            weights,
        })
    }

    /// The first field in which the two differ.
    pub fn first_difference(&self, other: &ElementTypes) -> Option<ElementField> {
        let keyed = |e: &ElementTypes| {
            e.build(true)
                .expect("a keyed encoding has no unknown field")
        };
        keyed(self)
            .into_iter()
            .zip(keyed(other))
            .find(|(a, b)| a.1 != b.1)
            .map(|(a, _)| a.0)
    }
}

/// Which family of kernels computed the numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KernelFamily {
    /// The CPU reference executor of `native/rt` (`RT_EXECUTOR_REFERENCE`):
    /// a hash-generated toy model, the oracle for scheduling, paging and
    /// receipts. It is not a language model.
    CpuReference,
    /// The generic MLX path, a named kernel set that is chosen and never
    /// fallen into (K-R6).
    MlxGeneric,
}

impl KernelFamily {
    pub const ALL: &'static [KernelFamily] =
        &[KernelFamily::CpuReference, KernelFamily::MlxGeneric];

    pub const fn name(self) -> &'static str {
        match self {
            KernelFamily::CpuReference => "cpu_reference",
            KernelFamily::MlxGeneric => "mlx_generic",
        }
    }
}

/// How the arithmetic of a kernel family is done. Bit-exact replay holds only
/// inside one class (audit H18).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MathClass {
    /// Plain loops in a fixed order over the platform's own math library:
    /// exact within one platform, not promised across libraries.
    PlainLoopPlatformLibm,
    /// MLX's lazily built graph and its own reductions.
    MlxLazyGraph,
}

impl MathClass {
    pub const ALL: &'static [MathClass] =
        &[MathClass::PlainLoopPlatformLibm, MathClass::MlxLazyGraph];

    pub const fn name(self) -> &'static str {
        match self {
            MathClass::PlainLoopPlatformLibm => "plain_loop_platform_libm",
            MathClass::MlxLazyGraph => "mlx_lazy_graph",
        }
    }
}

/// The numeric profile: a page written under one profile and read under
/// another is another identity, never a conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NumericProfile {
    pub kernel_family: KernelFamily,
    pub math_class: MathClass,
}

impl NumericProfile {
    /// The two tag bytes of the `profile` production.
    pub fn encode(&self) -> [u8; 2] {
        [
            match self.kernel_family {
                KernelFamily::CpuReference => 0x01,
                KernelFamily::MlxGeneric => 0x02,
            },
            match self.math_class {
                MathClass::PlainLoopPlatformLibm => 0x01,
                MathClass::MlxLazyGraph => 0x02,
            },
        ]
    }
}

/// The adapter attached to the weights. `None` is the fixed value for no
/// adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterDigest {
    None,
    Present(Digest32),
}

impl AdapterDigest {
    /// The fixed value meaning "no adapter".
    pub const NONE: AdapterDigest = AdapterDigest::None;

    /// The `adapter` production.
    pub fn encode(&self) -> Vec<u8> {
        match self {
            AdapterDigest::None => vec![0x01],
            AdapterDigest::Present(d) => {
                let mut out = vec![0x02];
                out.extend_from_slice(&d.0);
                out
            }
        }
    }
}

// ------------------------------------------------------------------ identity

/// A component of the identity, for [`IdentityRecord::diff`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Component {
    Weights,
    Vocabulary,
    Template,
    Geometry(GeometryField),
    /// The geometry fields agree and the stored digests do not: the record
    /// is inconsistent with itself.
    GeometryDigest,
    Elements(ElementField),
    KernelFamily,
    MathClass,
    Adapter,
}

impl fmt::Display for Component {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Component::Weights => f.write_str("weights"),
            Component::Vocabulary => f.write_str("tokenizer.vocabulary"),
            Component::Template => f.write_str("tokenizer.template"),
            Component::Geometry(field) => write!(f, "geometry.{field}"),
            Component::GeometryDigest => f.write_str("geometry_digest"),
            Component::Elements(field) => write!(f, "element_types.{}", field.name()),
            Component::KernelFamily => f.write_str("numeric_profile.kernel_family"),
            Component::MathClass => f.write_str("numeric_profile.math_class"),
            Component::Adapter => f.write_str("adapter"),
        }
    }
}

/// What an identity record is built from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdentityParts {
    /// `om-weights-digest-v1` of the checkpoint.
    pub weights: Digest32,
    /// The vocabulary's own digest (`om-vocab-digest-v1`).
    pub vocabulary: Digest32,
    /// The digest of the chat template's source text.
    pub template: Digest32,
    pub geometry: Geometry,
    /// The digest of `geometry.encode()`; `om-core` computes it.
    pub geometry_digest: Digest32,
    pub elements: ElementTypes,
    pub profile: NumericProfile,
    pub adapter: AdapterDigest,
}

/// The record a page, a snapshot or a replay is valid for. Private fields:
/// [`IdentityRecord::new`] and [`IdentityRecord::decode`] apply the same
/// rules.
///
/// A struct literal is refused by the compiler:
///
/// ```compile_fail,E0451
/// use om_ir::core::{IdentityParts, IdentityRecord};
/// fn unchecked(parts: IdentityParts) -> IdentityRecord {
///     IdentityRecord { parts }
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdentityRecord {
    parts: IdentityParts,
}

fn refuse(site: &str, what: &str, detail: impl fmt::Display) -> OmError {
    OmError::Refused(format!("{site}: {what} ({detail})"))
}

impl IdentityRecord {
    /// Checks the rules of the module documentation and keeps the parts.
    pub fn new(parts: IdentityParts) -> Result<IdentityRecord, OmError> {
        parts.check()?;
        Ok(IdentityRecord { parts })
    }

    pub fn parts(&self) -> &IdentityParts {
        &self.parts
    }

    /// The canonical encoding (the `identity` production above).
    pub fn encode(&self) -> Vec<u8> {
        let p = &self.parts;
        // The rules in `new` guarantee both encodings exist.
        let geometry = p
            .geometry
            .encode()
            .expect("a checked identity record has a complete geometry");
        let mut out = Vec::new();
        out.extend_from_slice(IDENTITY_MAGIC);
        out.extend_from_slice(&CORE_VERSION.to_le_bytes());
        out.extend_from_slice(&p.weights.0);
        out.extend_from_slice(&p.vocabulary.0);
        out.extend_from_slice(&p.template.0);
        out.extend_from_slice(&p.geometry_digest.0);
        out.extend_from_slice(&(geometry.len() as u32).to_le_bytes());
        out.extend_from_slice(&geometry);
        out.extend_from_slice(
            &p.elements
                .encode()
                .expect("a checked identity record has complete element types"),
        );
        out.extend_from_slice(&p.profile.encode());
        out.extend_from_slice(&p.adapter.encode());
        out
    }

    /// Reads a record back and applies the rules of [`IdentityRecord::new`].
    pub fn decode(bytes: &[u8], base: usize) -> Result<IdentityRecord, OmError> {
        let mut r = Reader::new(bytes, base);
        r.header(IDENTITY_MAGIC, "identity record")?;
        let weights = r.digest("weights digest")?;
        let vocabulary = r.digest("vocabulary digest")?;
        let template = r.digest("template digest")?;
        let geometry_digest = r.digest("geometry digest")?;
        let len = r.u32("geometry length")? as usize;
        let geometry_at = r.at();
        let geometry_bytes = r.take(len, "geometry")?;
        let geometry = Geometry::decode(geometry_bytes, geometry_at)?;
        let elements = ElementTypes::decode_from(&mut r)?;
        let at = r.at();
        let kernel_family = match r.u8("kernel family")? {
            0x01 => KernelFamily::CpuReference,
            0x02 => KernelFamily::MlxGeneric,
            tag => return Err(r.unknown_tag("kernel family", at, tag)),
        };
        let at = r.at();
        let math_class = match r.u8("math class")? {
            0x01 => MathClass::PlainLoopPlatformLibm,
            0x02 => MathClass::MlxLazyGraph,
            tag => return Err(r.unknown_tag("math class", at, tag)),
        };
        let at = r.at();
        let adapter = match r.u8("adapter")? {
            0x01 => AdapterDigest::None,
            0x02 => AdapterDigest::Present(r.digest("adapter digest")?),
            tag => return Err(r.unknown_tag("adapter", at, tag)),
        };
        r.finish("identity record")?;
        IdentityRecord::new(IdentityParts {
            weights,
            vocabulary,
            template,
            geometry,
            geometry_digest,
            elements,
            profile: NumericProfile {
                kernel_family,
                math_class,
            },
            adapter,
        })
    }

    /// The first component in which the two records differ, in the order
    /// weights, vocabulary, template, geometry (naming the field), geometry
    /// digest, element types (naming the field), kernel family, math class,
    /// adapter. `None` when they are equal.
    pub fn diff(&self, other: &IdentityRecord) -> Option<Component> {
        let (a, b) = (&self.parts, &other.parts);
        if a.weights != b.weights {
            return Some(Component::Weights);
        }
        if a.vocabulary != b.vocabulary {
            return Some(Component::Vocabulary);
        }
        if a.template != b.template {
            return Some(Component::Template);
        }
        if let Some(field) = a.geometry.first_difference(&b.geometry) {
            return Some(Component::Geometry(field));
        }
        if a.geometry_digest != b.geometry_digest {
            return Some(Component::GeometryDigest);
        }
        if let Some(field) = a.elements.first_difference(&b.elements) {
            return Some(Component::Elements(field));
        }
        if a.profile.kernel_family != b.profile.kernel_family {
            return Some(Component::KernelFamily);
        }
        if a.profile.math_class != b.profile.math_class {
            return Some(Component::MathClass);
        }
        if a.adapter != b.adapter {
            return Some(Component::Adapter);
        }
        None
    }
}

fn hole_detail(field: impl fmt::Display, supplied_by: &str) -> String {
    format!(
        "field={field}, hole={}, supplied_by={supplied_by}",
        HoleId::Discover01
    )
}

impl IdentityParts {
    /// The rules of the module documentation: no unknown field, and every
    /// `NotApplicable` one allowed. The stored geometry digest is not
    /// checked here; `om-core` recomputes it.
    pub fn check(&self) -> Result<(), OmError> {
        check_complete(self)
    }
}

/// The rules of the module documentation.
fn check_complete(p: &IdentityParts) -> Result<(), OmError> {
    let site = "core.identity";
    let reference = p.profile.kernel_family == KernelFamily::CpuReference;
    let g = &p.geometry;
    check_geometry_basics(g, site)?;
    check_model_level_fields(g, p.profile.kernel_family, site)?;
    check_layers(g, reference, site)?;
    check_elements(p, site)?;
    Ok(())
}

fn check_geometry_basics(g: &Geometry, site: &str) -> Result<(), OmError> {
    if g.layers.is_empty() || g.layers.len() > MAX_LAYERS {
        return Err(refuse(
            site,
            "the layer count is outside its limits",
            format!("layers={}, max={MAX_LAYERS}", g.layers.len()),
        ));
    }
    if g.vocab_size == 0 {
        return Err(refuse(site, "the vocabulary size is zero", "vocab_size=0"));
    }
    if let Some(field) = g.first_unknown() {
        return Err(refuse(
            site,
            "a geometry field the model facts cannot state is unknown",
            hole_detail(format_args!("geometry.{field}"), field.supplied_by()),
        ));
    }
    Ok(())
}

fn check_model_level_fields(
    g: &Geometry,
    kernel_family: KernelFamily,
    site: &str,
) -> Result<(), OmError> {
    let reference = kernel_family == KernelFamily::CpuReference;
    // A model-level field that does not exist is accepted only for the one
    // kernel family whose numbers are not a transformer's.
    let model_level: [(&str, bool); 6] = [
        ("checkpoint_dtype", g.checkpoint_dtype.is_not_applicable()),
        ("hidden_size", g.hidden_size.is_not_applicable()),
        ("norm_eps", g.norm_eps.is_not_applicable()),
        ("logit_softcap", g.logit_softcap.is_not_applicable()),
        ("tied_embeddings", g.tied_embeddings.is_not_applicable()),
        ("rope_scaling", g.rope_scaling.is_not_applicable()),
    ];
    if !reference {
        if let Some((name, _)) = model_level.iter().find(|(_, na)| *na) {
            return Err(refuse(
                site,
                "a model-level field is not applicable, which only the CPU reference executor may state",
                format!("field=geometry.{name}, kernel_family={}", kernel_family.name()),
            ));
        }
    }
    Ok(())
}

fn check_layers(g: &Geometry, reference: bool, site: &str) -> Result<(), OmError> {
    for (i, l) in g.layers.iter().enumerate() {
        check_layer(i, l, reference, site)?;
    }
    Ok(())
}

fn check_layer(
    index: usize,
    layer: &LayerGeometry,
    reference: bool,
    site: &str,
) -> Result<(), OmError> {
    let attention = layer.kind.is_attention();
    let per_layer: [(LayerField, bool, bool); 3] = [
        (
            LayerField::QHeads,
            layer.q_heads.is_known(),
            layer.q_heads.is_not_applicable(),
        ),
        (
            LayerField::AttnScale,
            layer.attn_scale.is_known(),
            layer.attn_scale.is_not_applicable(),
        ),
        (
            LayerField::Position,
            layer.position.is_known(),
            layer.position.is_not_applicable(),
        ),
    ];
    for (field, known, na) in per_layer {
        let ok = if attention { known } else { na };
        if !ok {
            return Err(refuse(
                site,
                if attention {
                    "an attention layer must state this field"
                } else {
                    "a layer without attention has no value for this field"
                },
                format!(
                    "field=geometry.layers[{index}].{}, kind={}",
                    field.name(),
                    kind_name(layer.kind)
                ),
            ));
        }
    }
    let moe = layer.ffn == FfnKind::Moe;
    let experts_ok = if moe {
        layer.experts.is_known() || (reference && layer.experts.is_not_applicable())
    } else {
        layer.experts.is_not_applicable()
    };
    if !experts_ok {
        return Err(refuse(
            site,
            if moe {
                "a mixture-of-experts layer must state its experts"
            } else {
                "a layer without a mixture of experts has none to state"
            },
            format!(
                "field=geometry.layers[{index}].experts, ffn={}",
                layer.ffn.name()
            ),
        ));
    }
    if let Fact::Known(e) = layer.experts {
        if e.count == 0 || e.top_k == 0 || e.top_k > e.count {
            return Err(refuse(
                site,
                "the experts are not a valid top-k selection",
                format!("layer={index}, count={}, top_k={}", e.count, e.top_k),
            ));
        }
    }
    Ok(())
}

fn check_elements(p: &IdentityParts, site: &str) -> Result<(), OmError> {
    let e = &p.elements;
    let g = &p.geometry;
    if let Err(field) = e.fields() {
        return Err(refuse(
            site,
            "an element type is unknown",
            hole_detail(
                format_args!("element_types.{}", field.name()),
                field.supplied_by(),
            ),
        ));
    }
    let attention = g.layers.iter().any(|l| l.kind.is_attention());
    let recurrent = g.layers.iter().any(|l| l.kind.is_recurrent());
    for (field, stated, needed) in [
        (ElementField::Kv, e.kv.is_known(), attention),
        (ElementField::State, e.state.is_known(), recurrent),
    ] {
        if stated != needed {
            return Err(refuse(
                site,
                "an element type is stated for a part the model lacks, or missing for a part it has",
                format!("field=element_types.{}, stated={stated}, model_has_it={needed}", field.name()),
            ));
        }
    }
    for (field, na) in [
        (ElementField::Activation, e.activation.is_not_applicable()),
        (
            ElementField::Accumulation,
            e.accumulation.is_not_applicable(),
        ),
        (ElementField::Weights, e.weights.is_not_applicable()),
    ] {
        if na {
            return Err(refuse(
                site,
                "an element type is not applicable, which no model may state",
                format!("field=element_types.{}", field.name()),
            ));
        }
    }
    if let Fact::Known(
        WeightFormat::Affine {
            bits, group_size, ..
        }
        | WeightFormat::AffineOverridden {
            bits, group_size, ..
        },
    ) = e.weights
    {
        if bits == 0 || bits > 8 || group_size == 0 {
            return Err(refuse(
                site,
                "the quantisation is not a valid affine format",
                format!("bits={bits}, group_size={group_size}"),
            ));
        }
    }
    Ok(())
}

fn kind_name(k: LayerKind) -> &'static str {
    k.name()
}

// ----------------------------------------------------------------- reported

/// Why the engine did not supply a field. Each is a statement about what the
/// engine has, not a failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NotReportedReason {
    /// There is no kernel registry, so there is no band and no variant id.
    NoKernelRegistry,
    /// The executor counts no bytes read or written per kernel launch.
    NoPerKernelCounters,
    /// The executor counts no compiles and no graph builds.
    NoBuildCounters,
    /// Nothing counts calls to a store.
    NoStoreCounter,
    /// The ABI returns the final row's logits only, and this step has more
    /// than one row.
    OnlyFinalRowLogits,
    /// The executor runs on the CPU and has no GPU timer.
    NoGpuTimer,
    /// The executor counts no K/V bytes read.
    NoKvByteCounter,
    /// The step did not ask the engine for its logits.
    LogitsNotRequested,
}

impl NotReportedReason {
    pub const ALL: &'static [NotReportedReason] = &[
        NotReportedReason::NoKernelRegistry,
        NotReportedReason::NoPerKernelCounters,
        NotReportedReason::NoBuildCounters,
        NotReportedReason::NoStoreCounter,
        NotReportedReason::OnlyFinalRowLogits,
        NotReportedReason::NoGpuTimer,
        NotReportedReason::NoKvByteCounter,
        NotReportedReason::LogitsNotRequested,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            NotReportedReason::NoKernelRegistry => "no_kernel_registry",
            NotReportedReason::NoPerKernelCounters => "no_per_kernel_counters",
            NotReportedReason::NoBuildCounters => "no_build_counters",
            NotReportedReason::NoStoreCounter => "no_store_counter",
            NotReportedReason::OnlyFinalRowLogits => "only_final_row_logits",
            NotReportedReason::NoGpuTimer => "no_gpu_timer",
            NotReportedReason::NoKvByteCounter => "no_kv_byte_counter",
            NotReportedReason::LogitsNotRequested => "logits_not_requested",
        }
    }

    const fn tag(self) -> u8 {
        match self {
            NotReportedReason::NoKernelRegistry => 1,
            NotReportedReason::NoPerKernelCounters => 2,
            NotReportedReason::NoBuildCounters => 3,
            NotReportedReason::NoStoreCounter => 4,
            NotReportedReason::OnlyFinalRowLogits => 5,
            NotReportedReason::NoGpuTimer => 6,
            NotReportedReason::NoKvByteCounter => 7,
            NotReportedReason::LogitsNotRequested => 8,
        }
    }

    fn from_tag(tag: u8) -> Option<NotReportedReason> {
        NotReportedReason::ALL
            .iter()
            .copied()
            .find(|r| r.tag() == tag)
    }
}

/// A value the engine supplied, or the reason it did not. Never a zero in
/// place of a missing number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reported<T> {
    Value(T),
    NotReported(NotReportedReason),
}

impl<T> Reported<T> {
    pub const fn is_reported(&self) -> bool {
        matches!(self, Reported::Value(_))
    }
}

fn put_reported<T>(out: &mut Vec<u8>, r: &Reported<T>, put: impl FnOnce(&mut Vec<u8>, &T)) {
    match r {
        Reported::Value(v) => {
            out.push(0x01);
            put(out, v);
        }
        Reported::NotReported(reason) => {
            out.push(0x02);
            out.push(reason.tag());
        }
    }
}

fn read_reported<'a, T>(
    r: &mut Reader<'a>,
    field: &str,
    read: impl FnOnce(&mut Reader<'a>) -> Result<T, OmError>,
) -> Result<Reported<T>, OmError> {
    let at = r.at();
    match r.u8(field)? {
        0x01 => Ok(Reported::Value(read(r)?)),
        0x02 => {
            let at = r.at();
            let tag = r.u8("not-reported reason")?;
            NotReportedReason::from_tag(tag)
                .map(Reported::NotReported)
                .ok_or_else(|| r.unknown_tag("not-reported reason", at, tag))
        }
        tag => Err(r.unknown_tag(field, at, tag)),
    }
}

// ------------------------------------------------------------------- receipts

/// What kind of pass a step is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Phase {
    PrefillChunk,
    Decode,
    Verify,
}

impl Phase {
    pub const ALL: &'static [Phase] = &[Phase::PrefillChunk, Phase::Decode, Phase::Verify];
}

/// Which token wins when two logits are equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TieRule {
    /// The lowest token id (greedy: the first maximum; seeded: the order by
    /// logit descending, then index ascending).
    LowestTokenId,
}

/// The rule that turned logits into a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingRule {
    Greedy {
        tie: TieRule,
    },
    /// Bits of the `f32` parameters, so the rule has one byte string.
    Seeded {
        seed: u64,
        temperature_bits: u32,
        top_p_bits: u32,
        top_k: u32,
        tie: TieRule,
    },
}

impl SamplingRule {
    pub const GREEDY: SamplingRule = SamplingRule::Greedy {
        tie: TieRule::LowestTokenId,
    };

    /// A seeded rule; the temperature must be finite and above zero and
    /// `top_p` in `(0, 1]`.
    pub fn seeded(seed: u64, temperature: f32, top_p: f32, top_k: u32) -> Result<Self, OmError> {
        let rule = SamplingRule::Seeded {
            seed,
            temperature_bits: temperature.to_bits(),
            top_p_bits: top_p.to_bits(),
            top_k,
            tie: TieRule::LowestTokenId,
        };
        rule.check()?;
        Ok(rule)
    }

    /// A seeded rule needs a finite temperature above zero and `0 < top_p <= 1`.
    pub fn check(&self) -> Result<(), OmError> {
        if let SamplingRule::Seeded {
            temperature_bits,
            top_p_bits,
            ..
        } = self
        {
            let (t, p) = (
                f32::from_bits(*temperature_bits),
                f32::from_bits(*top_p_bits),
            );
            if !(t.is_finite() && t > 0.0) || !(p > 0.0 && p <= 1.0) {
                return Err(refuse(
                    "core.sampling",
                    "a seeded rule needs a finite temperature above zero and 0 < top_p <= 1",
                    format!("temperature={t}, top_p={p}"),
                ));
            }
        }
        Ok(())
    }

    fn put(&self, out: &mut Vec<u8>) {
        match self {
            SamplingRule::Greedy { tie } => {
                out.push(0x01);
                out.push(tie_tag(*tie));
            }
            SamplingRule::Seeded {
                seed,
                temperature_bits,
                top_p_bits,
                top_k,
                tie,
            } => {
                out.push(0x02);
                out.extend_from_slice(&seed.to_le_bytes());
                out.extend_from_slice(&temperature_bits.to_le_bytes());
                out.extend_from_slice(&top_p_bits.to_le_bytes());
                out.extend_from_slice(&top_k.to_le_bytes());
                out.push(tie_tag(*tie));
            }
        }
    }

    fn read(r: &mut Reader<'_>) -> Result<SamplingRule, OmError> {
        let at = r.at();
        let rule = match r.u8("sampling rule")? {
            0x01 => SamplingRule::Greedy { tie: read_tie(r)? },
            0x02 => SamplingRule::Seeded {
                seed: r.u64("seed")?,
                temperature_bits: r.u32("temperature")?,
                top_p_bits: r.u32("top_p")?,
                top_k: r.u32("top_k")?,
                tie: read_tie(r)?,
            },
            tag => return Err(r.unknown_tag("sampling rule", at, tag)),
        };
        rule.check()
            .map_err(|e| r.refuse_at(at, "an invalid sampling rule", e))?;
        Ok(rule)
    }

    /// The bytes of the rule (the `sampling` production above).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.put(&mut out);
        out
    }
}

const fn tie_tag(t: TieRule) -> u8 {
    match t {
        TieRule::LowestTokenId => 0x01,
    }
}

fn read_tie(r: &mut Reader<'_>) -> Result<TieRule, OmError> {
    let at = r.at();
    match r.u8("tie rule")? {
        0x01 => Ok(TieRule::LowestTokenId),
        tag => Err(r.unknown_tag("tie rule", at, tag)),
    }
}

/// What a row of a step produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowOutput {
    /// The row's output is not used (a prompt row whose successor is known).
    Unused,
    Token(u32),
}

/// A kernel operation of the registry (`om_ir::kernel`, packet P2-34).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OperationId(pub u16);
/// A kernel variant of the registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VariantId(pub u16);
/// The row band and context band chosen for a step (K-R3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BandId(pub u16);

/// One kernel launch of a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Launch {
    pub operation: OperationId,
    pub variant: VariantId,
    pub layer: u16,
    pub rows: u16,
    /// Weight and scale bytes this launch read (K-R8).
    pub bytes_read: u64,
    pub bytes_written: u64,
}

/// The variant chosen for one operation of a step (K-R3), and the bytes it
/// read (K-R8).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelChoice {
    pub operation: OperationId,
    pub variant: VariantId,
    /// Weight, K/V and state bytes the kernel read over the step, summed over
    /// its launches, when the executor counts them; the reason when it does
    /// not.
    pub bytes_read: Reported<u64>,
}

/// A page (or snapshot) the step touched: where it is and what it held. The
/// digest is the tagged digest of `om-core`, whose preimage contains the
/// identity digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageRef {
    pub id: u64,
    pub digest: Digest32,
}

/// A step the core refused before running it (K-R6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepRefusal {
    pub hole: HoleId,
    pub operation: Option<OperationId>,
}

/// Why a request ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StopReason {
    EndToken,
    Budget,
    Time,
    Refusal,
    /// The caller cancelled the request (added for the scheduler driver: a
    /// cancel is neither a budget, a time limit nor a refusal).
    Cancelled,
    /// The scheduler took the request's pages back to run another sequence
    /// and put it in the queue to be recomputed from its prompt and the
    /// tokens it had produced. The receipts of the recompute are another
    /// request in the log (its prompt holds those tokens).
    Preempted,
}

impl StopReason {
    pub const ALL: &'static [StopReason] = &[
        StopReason::EndToken,
        StopReason::Budget,
        StopReason::Time,
        StopReason::Refusal,
        StopReason::Cancelled,
        StopReason::Preempted,
    ];

    const fn tag(self) -> u8 {
        match self {
            StopReason::EndToken => 1,
            StopReason::Budget => 2,
            StopReason::Time => 3,
            StopReason::Refusal => 4,
            StopReason::Cancelled => 5,
            StopReason::Preempted => 6,
        }
    }
}

const fn phase_tag(p: Phase) -> u8 {
    match p {
        Phase::PrefillChunk => 1,
        Phase::Decode => 2,
        Phase::Verify => 3,
    }
}

// ---------------------------------------------------------------- step body

/// A field of the deterministic part of a step, in encoding order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StepField {
    Identity,
    RequestId,
    StepIndex,
    Phase,
    PositionStart,
    InputTokens,
    Outputs,
    Sampling,
    PlanId,
    EngineReceipt,
    Band,
    Kernels,
    Launches,
    WeightBytesRead,
    PagesRead,
    PagesAppended,
    StateAfter,
    Logits,
    StoreCalls,
    Compiles,
    GraphBuilds,
    Refusal,
    Prev,
}

impl StepField {
    pub const ALL: &'static [StepField] = &[
        StepField::Identity,
        StepField::RequestId,
        StepField::StepIndex,
        StepField::Phase,
        StepField::PositionStart,
        StepField::InputTokens,
        StepField::Outputs,
        StepField::Sampling,
        StepField::PlanId,
        StepField::EngineReceipt,
        StepField::Band,
        StepField::Kernels,
        StepField::Launches,
        StepField::WeightBytesRead,
        StepField::PagesRead,
        StepField::PagesAppended,
        StepField::StateAfter,
        StepField::Logits,
        StepField::StoreCalls,
        StepField::Compiles,
        StepField::GraphBuilds,
        StepField::Refusal,
        StepField::Prev,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            StepField::Identity => "identity",
            StepField::RequestId => "request_id",
            StepField::StepIndex => "step_index",
            StepField::Phase => "phase",
            StepField::PositionStart => "position_start",
            StepField::InputTokens => "input_tokens",
            StepField::Outputs => "outputs",
            StepField::Sampling => "sampling",
            StepField::PlanId => "plan_id",
            StepField::EngineReceipt => "engine_receipt",
            StepField::Band => "band",
            StepField::Kernels => "kernels",
            StepField::Launches => "launches",
            StepField::WeightBytesRead => "weight_bytes_read",
            StepField::PagesRead => "pages_read",
            StepField::PagesAppended => "pages_appended",
            StepField::StateAfter => "state_after",
            StepField::Logits => "logits",
            StepField::StoreCalls => "store_calls",
            StepField::Compiles => "compiles",
            StepField::GraphBuilds => "graph_builds",
            StepField::Refusal => "refusal",
            StepField::Prev => "prev",
        }
    }
}

impl fmt::Display for StepField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The deterministic part of one step receipt: what is hashed, chained and
/// reproduced by replay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepDeterministic {
    /// The combined identity digest of the core that ran the step.
    pub identity: Digest32,
    /// The request this step belongs to, assigned by the engine side.
    pub request_id: u64,
    /// Count of earlier steps of this request.
    pub step_index: u32,
    pub phase: Phase,
    /// The token position of row 0.
    pub position_start: u32,
    /// The token ids as given, one per row.
    pub input_tokens: Vec<u32>,
    /// What each row produced; as many as input rows.
    pub outputs: Vec<RowOutput>,
    pub sampling: SamplingRule,
    /// The engine's identity for the plan this step ran in (`plan_id` of the
    /// ABI step plan).
    pub plan_id: u64,
    /// The engine's own receipt for that plan (`receipt_sha256` of the ABI
    /// step result), which binds its weights fingerprint, the plan bytes and
    /// the outputs.
    pub engine_receipt: Digest32,
    pub band: Reported<BandId>,
    /// The variant chosen for each operation the step ran, by ascending
    /// operation id, chosen for `band` (K-R3). Not reported, for want of a
    /// kernel registry, when the run binds no kernels; such a step is
    /// encoded as version 1.
    pub kernels: Reported<Vec<KernelChoice>>,
    pub launches: Reported<Vec<Launch>>,
    /// The sum of `bytes_read` over the launches.
    pub weight_bytes_read: Reported<u64>,
    /// Pages attention read, as they were before the step.
    pub pages_read: Vec<PageRef>,
    /// Pages the step wrote, as they were after it.
    pub pages_appended: Vec<PageRef>,
    /// The digest of the recurrent state after the step; `None` for a model
    /// with no recurrent state.
    pub state_after: Reported<Option<Digest32>>,
    /// The digest over the final logits of every row.
    pub logits: Reported<Digest32>,
    pub store_calls: Reported<u32>,
    pub compiles: Reported<u32>,
    pub graph_builds: Reported<u32>,
    pub refusal: Option<StepRefusal>,
    /// The digest of the previous step of this request, or the request's
    /// opening digest for step 0.
    pub prev: Digest32,
}

fn put_pages(out: &mut Vec<u8>, pages: &[PageRef]) {
    out.extend_from_slice(&(pages.len() as u32).to_le_bytes());
    for p in pages {
        out.extend_from_slice(&p.id.to_le_bytes());
        out.extend_from_slice(&p.digest.0);
    }
}

fn read_pages(r: &mut Reader<'_>, field: &str) -> Result<Vec<PageRef>, OmError> {
    let at = r.at();
    let count = r.u32(field)?;
    r.limit(at, field, u64::from(count), 40, MAX_LIST)?;
    let mut out = Vec::with_capacity(count as usize);
    for _ in 0..count {
        out.push(PageRef {
            id: r.u64("page id")?,
            digest: r.digest("page digest")?,
        });
    }
    Ok(out)
}

fn put_digests(out: &mut Vec<u8>, digests: &[Digest32]) {
    out.extend_from_slice(&(digests.len() as u32).to_le_bytes());
    for d in digests {
        out.extend_from_slice(&d.0);
    }
}

fn read_digests(r: &mut Reader<'_>, field: &str) -> Result<Vec<Digest32>, OmError> {
    let at = r.at();
    let count = r.u32(field)?;
    r.limit(at, field, u64::from(count), 32, MAX_LIST)?;
    let mut out = Vec::with_capacity(count as usize);
    for _ in 0..count {
        out.push(r.digest("digest")?);
    }
    Ok(out)
}

fn put_refusal(out: &mut Vec<u8>, refusal: &StepRefusal) {
    out.push(0x02);
    let code = refusal.hole.code().as_bytes();
    out.push(code.len() as u8);
    out.extend_from_slice(code);
    match refusal.operation {
        None => out.push(0x01),
        Some(op) => {
            out.push(0x02);
            out.extend_from_slice(&op.0.to_le_bytes());
        }
    }
}

fn read_refusal(r: &mut Reader<'_>) -> Result<StepRefusal, OmError> {
    let at = r.at();
    let len = r.u8("hole code length")? as usize;
    let code = r.take(len, "hole code")?;
    let hole = HoleId::ALL
        .iter()
        .copied()
        .find(|h| h.code().as_bytes() == code)
        .ok_or_else(|| {
            r.refuse_at(
                at,
                "an unknown hole id",
                format!("code={}", String::from_utf8_lossy(code)),
            )
        })?;
    let at = r.at();
    let operation = match r.u8("refusal operation")? {
        0x01 => None,
        0x02 => Some(OperationId(r.u16("operation id")?)),
        tag => return Err(r.unknown_tag("refusal operation", at, tag)),
    };
    Ok(StepRefusal { hole, operation })
}

impl StepDeterministic {
    /// Every deterministic field with its canonical bytes, in encoding order.
    /// The struct is destructured without `..`: a field added to it does not
    /// compile until it is listed here.
    pub fn fields(&self) -> Vec<(StepField, Vec<u8>)> {
        let StepDeterministic {
            identity,
            request_id,
            step_index,
            phase,
            position_start,
            input_tokens,
            outputs,
            sampling,
            plan_id,
            engine_receipt,
            band,
            kernels,
            launches,
            weight_bytes_read,
            pages_read,
            pages_appended,
            state_after,
            logits,
            store_calls,
            compiles,
            graph_builds,
            refusal,
            prev,
        } = self;
        vec![
            (StepField::Identity, identity.0.to_vec()),
            (StepField::RequestId, request_id.to_le_bytes().to_vec()),
            (StepField::StepIndex, step_index.to_le_bytes().to_vec()),
            (StepField::Phase, vec![phase_tag(*phase)]),
            (
                StepField::PositionStart,
                position_start.to_le_bytes().to_vec(),
            ),
            (
                StepField::InputTokens,
                Self::input_tokens_bytes(input_tokens),
            ),
            (StepField::Outputs, Self::outputs_bytes(outputs)),
            (StepField::Sampling, Self::sampling_bytes(sampling)),
            (StepField::PlanId, plan_id.to_le_bytes().to_vec()),
            (StepField::EngineReceipt, engine_receipt.0.to_vec()),
            (StepField::Band, Self::band_bytes(band)),
            (
                StepField::Kernels,
                Self::kernels_bytes(kernels, self.is_version_1()),
            ),
            (StepField::Launches, Self::launches_bytes(launches)),
            (
                StepField::WeightBytesRead,
                Self::weight_bytes_read_bytes(weight_bytes_read),
            ),
            (StepField::PagesRead, Self::pages_bytes(pages_read)),
            (StepField::PagesAppended, Self::pages_bytes(pages_appended)),
            (StepField::StateAfter, Self::state_after_bytes(state_after)),
            (StepField::Logits, Self::logits_bytes(logits)),
            (StepField::StoreCalls, Self::counter_bytes(store_calls)),
            (StepField::Compiles, Self::counter_bytes(compiles)),
            (StepField::GraphBuilds, Self::counter_bytes(graph_builds)),
            (StepField::Refusal, Self::refusal_bytes(refusal)),
            (StepField::Prev, prev.0.to_vec()),
        ]
    }

    fn input_tokens_bytes(input_tokens: &[u32]) -> Vec<u8> {
        let mut input = Vec::new();
        input.extend_from_slice(&(input_tokens.len() as u16).to_le_bytes());
        for t in input_tokens {
            input.extend_from_slice(&t.to_le_bytes());
        }
        input
    }

    fn outputs_bytes(outputs: &[RowOutput]) -> Vec<u8> {
        let mut out_bytes = Vec::new();
        for o in outputs {
            match o {
                RowOutput::Unused => out_bytes.push(0x01),
                RowOutput::Token(t) => {
                    out_bytes.push(0x02);
                    out_bytes.extend_from_slice(&t.to_le_bytes());
                }
            }
        }
        out_bytes
    }

    fn sampling_bytes(sampling: &SamplingRule) -> Vec<u8> {
        let mut sampling_bytes = Vec::new();
        sampling.put(&mut sampling_bytes);
        sampling_bytes
    }

    fn band_bytes(band: &Reported<BandId>) -> Vec<u8> {
        let mut band_bytes = Vec::new();
        put_reported(&mut band_bytes, band, |o, b| {
            o.extend_from_slice(&b.0.to_le_bytes())
        });
        band_bytes
    }

    fn kernels_bytes(kernels: &Reported<Vec<KernelChoice>>, is_version_1: bool) -> Vec<u8> {
        let mut kernel_bytes = Vec::new();
        // Empty for a version 1 step: the field is not in its encoding.
        if !is_version_1 {
            put_reported(&mut kernel_bytes, kernels, |o, list| {
                o.extend_from_slice(&(list.len() as u32).to_le_bytes());
                for k in list {
                    o.extend_from_slice(&k.operation.0.to_le_bytes());
                    o.extend_from_slice(&k.variant.0.to_le_bytes());
                    put_reported(o, &k.bytes_read, |o, v| {
                        o.extend_from_slice(&v.to_le_bytes())
                    });
                }
            });
        }
        kernel_bytes
    }

    fn launches_bytes(launches: &Reported<Vec<Launch>>) -> Vec<u8> {
        let mut launch_bytes = Vec::new();
        put_reported(&mut launch_bytes, launches, |o, list| {
            o.extend_from_slice(&(list.len() as u32).to_le_bytes());
            for l in list {
                o.extend_from_slice(&l.operation.0.to_le_bytes());
                o.extend_from_slice(&l.variant.0.to_le_bytes());
                o.extend_from_slice(&l.layer.to_le_bytes());
                o.extend_from_slice(&l.rows.to_le_bytes());
                o.extend_from_slice(&l.bytes_read.to_le_bytes());
                o.extend_from_slice(&l.bytes_written.to_le_bytes());
            }
        });
        launch_bytes
    }

    fn weight_bytes_read_bytes(weight_bytes_read: &Reported<u64>) -> Vec<u8> {
        let mut weight_bytes = Vec::new();
        put_reported(&mut weight_bytes, weight_bytes_read, |o, v| {
            o.extend_from_slice(&v.to_le_bytes())
        });
        weight_bytes
    }

    fn pages_bytes(pages: &[PageRef]) -> Vec<u8> {
        let mut bytes = Vec::new();
        put_pages(&mut bytes, pages);
        bytes
    }

    fn state_after_bytes(state_after: &Reported<Option<Digest32>>) -> Vec<u8> {
        let mut state_bytes = Vec::new();
        put_reported(&mut state_bytes, state_after, |o, s| match s {
            None => o.push(0x01),
            Some(d) => {
                o.push(0x02);
                o.extend_from_slice(&d.0);
            }
        });
        state_bytes
    }

    fn logits_bytes(logits: &Reported<Digest32>) -> Vec<u8> {
        let mut logits_bytes = Vec::new();
        put_reported(&mut logits_bytes, logits, |o, d| o.extend_from_slice(&d.0));
        logits_bytes
    }

    fn counter_bytes(r: &Reported<u32>) -> Vec<u8> {
        let mut b = Vec::new();
        put_reported(&mut b, r, |o, v| o.extend_from_slice(&v.to_le_bytes()));
        b
    }

    fn refusal_bytes(refusal: &Option<StepRefusal>) -> Vec<u8> {
        let mut refusal_bytes = Vec::new();
        match refusal {
            None => refusal_bytes.push(0x01),
            Some(r) => put_refusal(&mut refusal_bytes, r),
        }
        refusal_bytes
    }

    /// Whether the step is written as version 1: its kernels are not
    /// reported for want of a kernel registry.
    pub fn is_version_1(&self) -> bool {
        self.kernels == Reported::NotReported(NotReportedReason::NoKernelRegistry)
    }

    /// The encoding version this step is written as.
    pub fn version(&self) -> u16 {
        if self.is_version_1() {
            CORE_VERSION
        } else {
            STEP_KERNELS_VERSION
        }
    }

    /// The fields in which two steps differ, in encoding order.
    pub fn differing_fields(&self, other: &StepDeterministic) -> Vec<StepField> {
        self.fields()
            .into_iter()
            .zip(other.fields())
            .filter(|(a, b)| a.1 != b.1)
            .map(|(a, _)| a.0)
            .collect()
    }

    /// The rules every step obeys; the log applies them and the decoder
    /// applies them.
    pub fn check(&self) -> Result<(), StepFault> {
        let rows = self.input_tokens.len();
        if rows == 0 || rows > MAX_ROWS {
            return Err(StepFault::Rows { rows });
        }
        if self.outputs.len() != rows {
            return Err(StepFault::OutputsNotRows {
                rows,
                outputs: self.outputs.len(),
            });
        }
        if self.refusal.is_some()
            && self
                .outputs
                .iter()
                .any(|o| matches!(o, RowOutput::Token(_)))
        {
            return Err(StepFault::RefusedStepProduced);
        }
        self.sampling.check().map_err(|_| StepFault::Sampling)?;
        for (field, len) in [
            (StepField::PagesRead, self.pages_read.len()),
            (StepField::PagesAppended, self.pages_appended.len()),
        ] {
            if len > MAX_LIST {
                return Err(StepFault::ListTooLong { field, len });
            }
        }
        if let Reported::Value(list) = &self.kernels {
            if !self.band.is_reported() {
                return Err(StepFault::KernelsWithoutBand);
            }
            if list.is_empty() {
                return Err(StepFault::KernelsEmpty);
            }
            if list.len() > MAX_LIST {
                return Err(StepFault::ListTooLong {
                    field: StepField::Kernels,
                    len: list.len(),
                });
            }
            if let Some(i) = (1..list.len()).find(|&i| list[i - 1].operation >= list[i].operation) {
                return Err(StepFault::KernelsNotAscending {
                    index: i,
                    previous: list[i - 1].operation,
                    operation: list[i].operation,
                });
            }
        }
        match (&self.launches, &self.weight_bytes_read) {
            (Reported::Value(list), Reported::Value(total)) => {
                if list.len() > MAX_LIST {
                    return Err(StepFault::ListTooLong {
                        field: StepField::Launches,
                        len: list.len(),
                    });
                }
                let sum = list
                    .iter()
                    .try_fold(0u64, |acc, l| acc.checked_add(l.bytes_read));
                if sum != Some(*total) {
                    return Err(StepFault::TotalNotSum { total: *total, sum });
                }
            }
            (Reported::NotReported(_), Reported::NotReported(_)) => {}
            _ => return Err(StepFault::TotalAndLaunchesDisagree),
        }
        Ok(())
    }

    /// The canonical encoding (the `step` production above).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(STEP_MAGIC);
        out.extend_from_slice(&self.version().to_le_bytes());
        for (_, bytes) in self.fields() {
            out.extend_from_slice(&bytes);
        }
        out
    }

    /// Reads a step back and applies [`StepDeterministic::check`].
    pub fn decode(bytes: &[u8], base: usize) -> Result<StepDeterministic, OmError> {
        let mut r = Reader::new(bytes, base);
        let version = r.header_of(STEP_MAGIC, "step", &[CORE_VERSION, STEP_KERNELS_VERSION])?;
        let identity = r.digest("identity digest")?;
        let request_id = r.u64("request id")?;
        let step_index = r.u32("step index")?;
        let at = r.at();
        let phase = match r.u8("phase")? {
            1 => Phase::PrefillChunk,
            2 => Phase::Decode,
            3 => Phase::Verify,
            tag => return Err(r.unknown_tag("phase", at, tag)),
        };
        let position_start = r.u32("position start")?;
        let at = r.at();
        let rows = r.u16("rows")? as usize;
        if rows == 0 {
            return Err(r.refuse_at(at, "a step needs at least one row", "rows=0"));
        }
        let mut input_tokens = Vec::with_capacity(rows.min(r.remaining() / 4));
        for _ in 0..rows {
            input_tokens.push(r.u32("input token")?);
        }
        let mut outputs = Vec::with_capacity(rows.min(r.remaining()));
        for _ in 0..rows {
            let at = r.at();
            outputs.push(match r.u8("row output")? {
                0x01 => RowOutput::Unused,
                0x02 => RowOutput::Token(r.u32("output token")?),
                tag => return Err(r.unknown_tag("row output", at, tag)),
            });
        }
        let sampling = SamplingRule::read(&mut r)?;
        let plan_id = r.u64("plan id")?;
        let engine_receipt = r.digest("engine receipt")?;
        let band = read_reported(&mut r, "band", |r| Ok(BandId(r.u16("band id")?)))?;
        let kernels = if version == CORE_VERSION {
            Reported::NotReported(NotReportedReason::NoKernelRegistry)
        } else {
            let at = r.at();
            let kernels = read_reported(&mut r, "kernels", |r| {
                let at = r.at();
                let count = r.u32("kernel count")?;
                r.limit(at, "kernel count", u64::from(count), 6, MAX_LIST)?;
                let mut list = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    list.push(KernelChoice {
                        operation: OperationId(r.u16("operation id")?),
                        variant: VariantId(r.u16("variant id")?),
                        bytes_read: read_reported(r, "kernel bytes read", |r| {
                            r.u64("kernel bytes read")
                        })?,
                    });
                }
                Ok(list)
            })?;
            if kernels == Reported::NotReported(NotReportedReason::NoKernelRegistry) {
                return Err(r.refuse_at(
                    at,
                    "a version 2 step states no kernel registry, which version 1 encodes",
                    format!("version={version}"),
                ));
            }
            kernels
        };
        let launches = read_reported(&mut r, "launches", |r| {
            let at = r.at();
            let count = r.u32("launch count")?;
            r.limit(at, "launch count", u64::from(count), 24, MAX_LIST)?;
            let mut list = Vec::with_capacity(count as usize);
            for _ in 0..count {
                list.push(Launch {
                    operation: OperationId(r.u16("operation id")?),
                    variant: VariantId(r.u16("variant id")?),
                    layer: r.u16("launch layer")?,
                    rows: r.u16("launch rows")?,
                    bytes_read: r.u64("bytes read")?,
                    bytes_written: r.u64("bytes written")?,
                });
            }
            Ok(list)
        })?;
        let weight_bytes_read =
            read_reported(&mut r, "weight bytes read", |r| r.u64("weight bytes read"))?;
        let pages_read = read_pages(&mut r, "pages read count")?;
        let pages_appended = read_pages(&mut r, "pages appended count")?;
        let state_after = read_reported(&mut r, "state digest", |r| {
            let at = r.at();
            match r.u8("state presence")? {
                0x01 => Ok(None),
                0x02 => Ok(Some(r.digest("state digest")?)),
                tag => Err(r.unknown_tag("state presence", at, tag)),
            }
        })?;
        let logits = read_reported(&mut r, "logits digest", |r| r.digest("logits digest"))?;
        let store_calls = read_reported(&mut r, "store calls", |r| r.u32("store calls"))?;
        let compiles = read_reported(&mut r, "compiles", |r| r.u32("compiles"))?;
        let graph_builds = read_reported(&mut r, "graph builds", |r| r.u32("graph builds"))?;
        let at = r.at();
        let refusal = match r.u8("refusal")? {
            0x01 => None,
            0x02 => Some(read_refusal(&mut r)?),
            tag => return Err(r.unknown_tag("refusal", at, tag)),
        };
        let prev = r.digest("previous digest")?;
        r.finish("step")?;
        let body = StepDeterministic {
            identity,
            request_id,
            step_index,
            phase,
            position_start,
            input_tokens,
            outputs,
            sampling,
            plan_id,
            engine_receipt,
            band,
            kernels,
            launches,
            weight_bytes_read,
            pages_read,
            pages_appended,
            state_after,
            logits,
            store_calls,
            compiles,
            graph_builds,
            refusal,
            prev,
        };
        body.check().map_err(|f| {
            refuse(
                "core.decode",
                f.what(),
                format!("offset={base}, {}", f.detail()),
            )
        })?;
        Ok(body)
    }
}

/// A rule a step broke.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepFault {
    Rows {
        rows: usize,
    },
    OutputsNotRows {
        rows: usize,
        outputs: usize,
    },
    RefusedStepProduced,
    Sampling,
    ListTooLong {
        field: StepField,
        len: usize,
    },
    TotalNotSum {
        total: u64,
        sum: Option<u64>,
    },
    TotalAndLaunchesDisagree,
    /// Kernels are reported and the band they were chosen for is not.
    KernelsWithoutBand,
    /// Kernels are reported as an empty list.
    KernelsEmpty,
    /// The kernels are not one per operation by ascending operation id.
    KernelsNotAscending {
        index: usize,
        previous: OperationId,
        operation: OperationId,
    },
}

impl StepFault {
    pub fn what(&self) -> &'static str {
        match self {
            StepFault::Rows { .. } => "a step needs between 1 and 65535 rows",
            StepFault::OutputsNotRows { .. } => "a step needs one output entry per row",
            StepFault::RefusedStepProduced => "a refused step produced a token",
            StepFault::Sampling => "the sampling rule is not valid",
            StepFault::ListTooLong { .. } => "a list is longer than the limit",
            StepFault::TotalNotSum { .. } => {
                "the weight bytes read are not the sum over the launches"
            }
            StepFault::TotalAndLaunchesDisagree => {
                "the launches and their total must both be reported or both not"
            }
            StepFault::KernelsWithoutBand => {
                "kernels are reported without the band they were chosen for"
            }
            StepFault::KernelsEmpty => "kernels are reported as an empty list",
            StepFault::KernelsNotAscending { .. } => {
                "the kernels are not one per operation by ascending operation id"
            }
        }
    }

    pub fn detail(&self) -> String {
        match self {
            StepFault::Rows { rows } => format!("rows={rows}, max={MAX_ROWS}"),
            StepFault::OutputsNotRows { rows, outputs } => {
                format!("rows={rows}, outputs={outputs}")
            }
            StepFault::RefusedStepProduced => "refusal=set".to_string(),
            StepFault::Sampling => "sampling=invalid".to_string(),
            StepFault::ListTooLong { field, len } => {
                format!("field={field}, len={len}, max={MAX_LIST}")
            }
            StepFault::TotalNotSum { total, sum } => match sum {
                Some(s) => format!("total={total}, sum={s}"),
                None => format!("total={total}, sum=overflow"),
            },
            StepFault::TotalAndLaunchesDisagree => "launches/total=mixed".to_string(),
            StepFault::KernelsWithoutBand => "kernels=reported, band=not_reported".to_string(),
            StepFault::KernelsEmpty => "kernels=0".to_string(),
            StepFault::KernelsNotAscending {
                index,
                previous,
                operation,
            } => format!(
                "index={index}, previous_operation={}, operation={}",
                previous.0, operation.0
            ),
        }
    }
}

impl fmt::Display for StepFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.what(), self.detail())
    }
}

/// A field of the measured part of a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StepMeasuredField {
    WallNs,
    EncodeNs,
    GpuNs,
    LaunchTimes,
}

impl StepMeasuredField {
    pub const ALL: &'static [StepMeasuredField] = &[
        StepMeasuredField::WallNs,
        StepMeasuredField::EncodeNs,
        StepMeasuredField::GpuNs,
        StepMeasuredField::LaunchTimes,
    ];
}

/// The time of one kernel launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchTime {
    pub gpu_ns: u64,
    pub encode_ns: u64,
}

/// The measured part of a step: durations, recorded beside the step and never
/// in its digest preimage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepMeasured {
    /// Submit to done on the engine's clock.
    pub wall_ns: u64,
    /// The executor's own wall time for the step.
    pub encode_ns: u64,
    pub gpu_ns: Reported<u64>,
    pub launch_times: Reported<Vec<LaunchTime>>,
}

impl StepMeasured {
    /// Every measured field with its canonical bytes, in encoding order.
    pub fn fields(&self) -> Vec<(StepMeasuredField, Vec<u8>)> {
        let StepMeasured {
            wall_ns,
            encode_ns,
            gpu_ns,
            launch_times,
        } = self;
        let mut gpu = Vec::new();
        put_reported(&mut gpu, gpu_ns, |o, v| {
            o.extend_from_slice(&v.to_le_bytes())
        });
        let mut launches = Vec::new();
        put_reported(&mut launches, launch_times, |o, list| {
            o.extend_from_slice(&(list.len() as u32).to_le_bytes());
            for t in list {
                o.extend_from_slice(&t.gpu_ns.to_le_bytes());
                o.extend_from_slice(&t.encode_ns.to_le_bytes());
            }
        });
        vec![
            (StepMeasuredField::WallNs, wall_ns.to_le_bytes().to_vec()),
            (
                StepMeasuredField::EncodeNs,
                encode_ns.to_le_bytes().to_vec(),
            ),
            (StepMeasuredField::GpuNs, gpu),
            (StepMeasuredField::LaunchTimes, launches),
        ]
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(STEP_TIME_MAGIC);
        out.extend_from_slice(&CORE_VERSION.to_le_bytes());
        for (_, bytes) in self.fields() {
            out.extend_from_slice(&bytes);
        }
        out
    }

    pub fn decode(bytes: &[u8], base: usize) -> Result<StepMeasured, OmError> {
        let mut r = Reader::new(bytes, base);
        r.header(STEP_TIME_MAGIC, "step time")?;
        let wall_ns = r.u64("wall ns")?;
        let encode_ns = r.u64("encode ns")?;
        let gpu_ns = read_reported(&mut r, "gpu ns", |r| r.u64("gpu ns"))?;
        let launch_times = read_reported(&mut r, "launch times", |r| {
            let at = r.at();
            let count = r.u32("launch time count")?;
            r.limit(at, "launch time count", u64::from(count), 16, MAX_LIST)?;
            let mut list = Vec::with_capacity(count as usize);
            for _ in 0..count {
                list.push(LaunchTime {
                    gpu_ns: r.u64("launch gpu ns")?,
                    encode_ns: r.u64("launch encode ns")?,
                });
            }
            Ok(list)
        })?;
        r.finish("step time")?;
        Ok(StepMeasured {
            wall_ns,
            encode_ns,
            gpu_ns,
            launch_times,
        })
    }
}

// ------------------------------------------------------------- request body

/// A field of the deterministic part of a request, in encoding order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RequestField {
    Identity,
    RequestId,
    RequestDigest,
    PromptTokens,
    Sampling,
    TokenBudget,
    TimeBudgetMs,
    PagesRestored,
    PagesPublished,
    SnapshotsRestored,
    SnapshotsPublished,
    StepCount,
    FirstStep,
    LastStep,
    OutputDigest,
    OutputTokens,
    Stop,
    WeightBytesRead,
    KvBytesRead,
    StoreCalls,
    Compiles,
    GraphBuilds,
    Refusals,
    PreviousRequest,
}

impl RequestField {
    pub const ALL: &'static [RequestField] = &[
        RequestField::Identity,
        RequestField::RequestId,
        RequestField::RequestDigest,
        RequestField::PromptTokens,
        RequestField::Sampling,
        RequestField::TokenBudget,
        RequestField::TimeBudgetMs,
        RequestField::PagesRestored,
        RequestField::PagesPublished,
        RequestField::SnapshotsRestored,
        RequestField::SnapshotsPublished,
        RequestField::StepCount,
        RequestField::FirstStep,
        RequestField::LastStep,
        RequestField::OutputDigest,
        RequestField::OutputTokens,
        RequestField::Stop,
        RequestField::WeightBytesRead,
        RequestField::KvBytesRead,
        RequestField::StoreCalls,
        RequestField::Compiles,
        RequestField::GraphBuilds,
        RequestField::Refusals,
        RequestField::PreviousRequest,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            RequestField::Identity => "identity",
            RequestField::RequestId => "request_id",
            RequestField::RequestDigest => "request_digest",
            RequestField::PromptTokens => "prompt_tokens",
            RequestField::Sampling => "sampling",
            RequestField::TokenBudget => "token_budget",
            RequestField::TimeBudgetMs => "time_budget_ms",
            RequestField::PagesRestored => "pages_restored",
            RequestField::PagesPublished => "pages_published",
            RequestField::SnapshotsRestored => "snapshots_restored",
            RequestField::SnapshotsPublished => "snapshots_published",
            RequestField::StepCount => "step_count",
            RequestField::FirstStep => "first_step",
            RequestField::LastStep => "last_step",
            RequestField::OutputDigest => "output_digest",
            RequestField::OutputTokens => "output_tokens",
            RequestField::Stop => "stop",
            RequestField::WeightBytesRead => "weight_bytes_read",
            RequestField::KvBytesRead => "kv_bytes_read",
            RequestField::StoreCalls => "store_calls",
            RequestField::Compiles => "compiles",
            RequestField::GraphBuilds => "graph_builds",
            RequestField::Refusals => "refusals",
            RequestField::PreviousRequest => "previous_request",
        }
    }
}

impl fmt::Display for RequestField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The deterministic part of one request receipt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestDeterministic {
    pub identity: Digest32,
    pub request_id: u64,
    /// The opening digest: over the identity, prompt ids, sampling rule,
    /// limits and the pages and snapshots restored. Step 0 links to it.
    pub request_digest: Digest32,
    pub prompt_tokens: u32,
    pub sampling: SamplingRule,
    pub token_budget: u32,
    pub time_budget_ms: u32,
    pub pages_restored: Vec<PageRef>,
    /// The write-behind set.
    pub pages_published: Vec<PageRef>,
    pub snapshots_restored: Vec<Digest32>,
    pub snapshots_published: Vec<Digest32>,
    pub step_count: u32,
    /// All zero for a request with no step.
    pub first_step: Digest32,
    pub last_step: Digest32,
    pub output_digest: Digest32,
    pub output_tokens: u32,
    pub stop: StopReason,
    pub weight_bytes_read: Reported<u64>,
    pub kv_bytes_read: Reported<u64>,
    pub store_calls: Reported<u32>,
    pub compiles: Reported<u32>,
    pub graph_builds: Reported<u32>,
    pub refusals: Vec<StepRefusal>,
    /// The digest of the request receipt before this one in the session, zero
    /// for the first.
    pub previous_request: Digest32,
}

impl RequestDeterministic {
    /// Every deterministic field with its canonical bytes, in encoding
    /// order, from a destructuring without `..`.
    pub fn fields(&self) -> Vec<(RequestField, Vec<u8>)> {
        let RequestDeterministic {
            identity,
            request_id,
            request_digest,
            prompt_tokens,
            sampling,
            token_budget,
            time_budget_ms,
            pages_restored,
            pages_published,
            snapshots_restored,
            snapshots_published,
            step_count,
            first_step,
            last_step,
            output_digest,
            output_tokens,
            stop,
            weight_bytes_read,
            kv_bytes_read,
            store_calls,
            compiles,
            graph_builds,
            refusals,
            previous_request,
        } = self;
        let mut sampling_bytes = Vec::new();
        sampling.put(&mut sampling_bytes);
        let mut restored = Vec::new();
        put_pages(&mut restored, pages_restored);
        let mut published = Vec::new();
        put_pages(&mut published, pages_published);
        let mut snaps_in = Vec::new();
        put_digests(&mut snaps_in, snapshots_restored);
        let mut snaps_out = Vec::new();
        put_digests(&mut snaps_out, snapshots_published);
        let wide = |r: &Reported<u64>| {
            let mut b = Vec::new();
            put_reported(&mut b, r, |o, v| o.extend_from_slice(&v.to_le_bytes()));
            b
        };
        let narrow = |r: &Reported<u32>| {
            let mut b = Vec::new();
            put_reported(&mut b, r, |o, v| o.extend_from_slice(&v.to_le_bytes()));
            b
        };
        let mut refusal_bytes = Vec::new();
        refusal_bytes.extend_from_slice(&(refusals.len() as u32).to_le_bytes());
        for r in refusals {
            put_refusal(&mut refusal_bytes, r);
        }
        vec![
            (RequestField::Identity, identity.0.to_vec()),
            (RequestField::RequestId, request_id.to_le_bytes().to_vec()),
            (RequestField::RequestDigest, request_digest.0.to_vec()),
            (
                RequestField::PromptTokens,
                prompt_tokens.to_le_bytes().to_vec(),
            ),
            (RequestField::Sampling, sampling_bytes),
            (
                RequestField::TokenBudget,
                token_budget.to_le_bytes().to_vec(),
            ),
            (
                RequestField::TimeBudgetMs,
                time_budget_ms.to_le_bytes().to_vec(),
            ),
            (RequestField::PagesRestored, restored),
            (RequestField::PagesPublished, published),
            (RequestField::SnapshotsRestored, snaps_in),
            (RequestField::SnapshotsPublished, snaps_out),
            (RequestField::StepCount, step_count.to_le_bytes().to_vec()),
            (RequestField::FirstStep, first_step.0.to_vec()),
            (RequestField::LastStep, last_step.0.to_vec()),
            (RequestField::OutputDigest, output_digest.0.to_vec()),
            (
                RequestField::OutputTokens,
                output_tokens.to_le_bytes().to_vec(),
            ),
            (RequestField::Stop, vec![stop.tag()]),
            (RequestField::WeightBytesRead, wide(weight_bytes_read)),
            (RequestField::KvBytesRead, wide(kv_bytes_read)),
            (RequestField::StoreCalls, narrow(store_calls)),
            (RequestField::Compiles, narrow(compiles)),
            (RequestField::GraphBuilds, narrow(graph_builds)),
            (RequestField::Refusals, refusal_bytes),
            (RequestField::PreviousRequest, previous_request.0.to_vec()),
        ]
    }

    /// The fields in which two requests differ, in encoding order.
    pub fn differing_fields(&self, other: &RequestDeterministic) -> Vec<RequestField> {
        self.fields()
            .into_iter()
            .zip(other.fields())
            .filter(|(a, b)| a.1 != b.1)
            .map(|(a, _)| a.0)
            .collect()
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(REQUEST_MAGIC);
        out.extend_from_slice(&CORE_VERSION.to_le_bytes());
        for (_, bytes) in self.fields() {
            out.extend_from_slice(&bytes);
        }
        out
    }

    pub fn decode(bytes: &[u8], base: usize) -> Result<RequestDeterministic, OmError> {
        let mut r = Reader::new(bytes, base);
        r.header(REQUEST_MAGIC, "request")?;
        let identity = r.digest("identity digest")?;
        let request_id = r.u64("request id")?;
        let request_digest = r.digest("request digest")?;
        let prompt_tokens = r.u32("prompt tokens")?;
        let sampling = SamplingRule::read(&mut r)?;
        let token_budget = r.u32("token budget")?;
        let time_budget_ms = r.u32("time budget")?;
        let pages_restored = read_pages(&mut r, "pages restored count")?;
        let pages_published = read_pages(&mut r, "pages published count")?;
        let snapshots_restored = read_digests(&mut r, "snapshots restored count")?;
        let snapshots_published = read_digests(&mut r, "snapshots published count")?;
        let step_count = r.u32("step count")?;
        let first_step = r.digest("first step digest")?;
        let last_step = r.digest("last step digest")?;
        let output_digest = r.digest("output digest")?;
        let output_tokens = r.u32("output tokens")?;
        let at = r.at();
        let stop = match r.u8("stop reason")? {
            1 => StopReason::EndToken,
            2 => StopReason::Budget,
            3 => StopReason::Time,
            4 => StopReason::Refusal,
            5 => StopReason::Cancelled,
            6 => StopReason::Preempted,
            tag => return Err(r.unknown_tag("stop reason", at, tag)),
        };
        let weight_bytes_read =
            read_reported(&mut r, "weight bytes read", |r| r.u64("weight bytes read"))?;
        let kv_bytes_read = read_reported(&mut r, "kv bytes read", |r| r.u64("kv bytes read"))?;
        let store_calls = read_reported(&mut r, "store calls", |r| r.u32("store calls"))?;
        let compiles = read_reported(&mut r, "compiles", |r| r.u32("compiles"))?;
        let graph_builds = read_reported(&mut r, "graph builds", |r| r.u32("graph builds"))?;
        let at = r.at();
        let count = r.u32("refusal count")?;
        r.limit(at, "refusal count", u64::from(count), 2, MAX_LIST)?;
        let mut refusals = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let at = r.at();
            match r.u8("refusal")? {
                0x02 => refusals.push(read_refusal(&mut r)?),
                tag => return Err(r.unknown_tag("refusal", at, tag)),
            }
        }
        let previous_request = r.digest("previous request digest")?;
        r.finish("request")?;
        Ok(RequestDeterministic {
            identity,
            request_id,
            request_digest,
            prompt_tokens,
            sampling,
            token_budget,
            time_budget_ms,
            pages_restored,
            pages_published,
            snapshots_restored,
            snapshots_published,
            step_count,
            first_step,
            last_step,
            output_digest,
            output_tokens,
            stop,
            weight_bytes_read,
            kv_bytes_read,
            store_calls,
            compiles,
            graph_builds,
            refusals,
            previous_request,
        })
    }
}

/// A field of the measured part of a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RequestMeasuredField {
    TotalWallNs,
}

impl RequestMeasuredField {
    pub const ALL: &'static [RequestMeasuredField] = &[RequestMeasuredField::TotalWallNs];
}

/// The measured part of a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestMeasured {
    pub total_wall_ns: u64,
}

impl RequestMeasured {
    pub fn fields(&self) -> Vec<(RequestMeasuredField, Vec<u8>)> {
        let RequestMeasured { total_wall_ns } = self;
        vec![(
            RequestMeasuredField::TotalWallNs,
            total_wall_ns.to_le_bytes().to_vec(),
        )]
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(REQUEST_TIME_MAGIC);
        out.extend_from_slice(&CORE_VERSION.to_le_bytes());
        for (_, bytes) in self.fields() {
            out.extend_from_slice(&bytes);
        }
        out
    }

    pub fn decode(bytes: &[u8], base: usize) -> Result<RequestMeasured, OmError> {
        let mut r = Reader::new(bytes, base);
        r.header(REQUEST_TIME_MAGIC, "request time")?;
        let total_wall_ns = r.u64("total wall ns")?;
        r.finish("request time")?;
        Ok(RequestMeasured { total_wall_ns })
    }
}

// --------------------------------------------------------------------- read

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    base: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], base: usize) -> Self {
        Reader {
            bytes,
            pos: 0,
            base,
        }
    }

    fn at(&self) -> usize {
        self.base + self.pos
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    fn refuse_at(&self, offset: usize, what: &str, detail: impl fmt::Display) -> OmError {
        refuse("core.decode", what, format!("offset={offset}, {detail}"))
    }

    fn unknown_tag(&self, field: &str, offset: usize, tag: u8) -> OmError {
        self.refuse_at(
            offset,
            &format!("unknown {field} tag"),
            format!("tag={tag:#04x}"),
        )
    }

    /// Refuses a count above `max` or whose elements (each at least
    /// `min_bytes`) cannot fit in what is left, before anything is allocated.
    fn limit(
        &self,
        offset: usize,
        field: &str,
        count: u64,
        min_bytes: u64,
        max: usize,
    ) -> Result<(), OmError> {
        if count > max as u64 {
            return Err(self.refuse_at(
                offset,
                &format!("a {field} above the limit"),
                format!("count={count}, max={max}"),
            ));
        }
        let need = count.saturating_mul(min_bytes);
        if need > self.remaining() as u64 {
            return Err(self.refuse_at(
                offset,
                &format!("a {field} larger than the input that follows"),
                format!(
                    "count={count}, needed={need}, available={}",
                    self.remaining()
                ),
            ));
        }
        Ok(())
    }

    fn take(&mut self, n: usize, field: &str) -> Result<&'a [u8], OmError> {
        let available = self.bytes.len() - self.pos;
        match self
            .pos
            .checked_add(n)
            .and_then(|end| self.bytes.get(self.pos..end))
        {
            Some(slice) => {
                self.pos += n;
                Ok(slice)
            }
            None => Err(self.refuse_at(
                self.at(),
                "input ends inside a field",
                format!("field={field}, needed={n}, available={available}"),
            )),
        }
    }

    fn u8(&mut self, field: &str) -> Result<u8, OmError> {
        Ok(self.take(1, field)?[0])
    }

    fn u16(&mut self, field: &str) -> Result<u16, OmError> {
        let b = self.take(2, field)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self, field: &str) -> Result<u32, OmError> {
        let b = self.take(4, field)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self, field: &str) -> Result<u64, OmError> {
        let b = self.take(8, field)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_le_bytes(a))
    }

    fn digest(&mut self, field: &str) -> Result<Digest32, OmError> {
        let b = self.take(32, field)?;
        let mut a = [0u8; 32];
        a.copy_from_slice(b);
        Ok(Digest32(a))
    }

    fn header(&mut self, magic: &'static [u8], kind: &str) -> Result<(), OmError> {
        self.header_of(magic, kind, &[CORE_VERSION]).map(drop)
    }

    /// The header of a record that is read in any of `versions`; returns
    /// the version found.
    fn header_of(
        &mut self,
        magic: &'static [u8],
        kind: &str,
        versions: &[u16],
    ) -> Result<u16, OmError> {
        let at = self.at();
        if self.take(magic.len(), "kind tag")? != magic {
            return Err(self.refuse_at(
                at,
                &format!("the input is not a {kind} encoding"),
                format!("expected={}", String::from_utf8_lossy(magic)),
            ));
        }
        let at = self.at();
        let found = self.u16("version")?;
        if !versions.contains(&found) {
            let supported: Vec<String> = versions.iter().map(|v| v.to_string()).collect();
            return Err(self.refuse_at(
                at,
                &format!("unknown {kind} encoding version"),
                format!("version={found}, supported={}", supported.join("|")),
            ));
        }
        Ok(found)
    }

    fn finish(&self, kind: &str) -> Result<(), OmError> {
        let extra = self.bytes.len() - self.pos;
        if extra == 0 {
            Ok(())
        } else {
            Err(self.refuse_at(
                self.at(),
                &format!("bytes follow the end of the {kind}"),
                format!("extra={extra}"),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        Attention, FamilyStatus, LayerDescription, Mixer, ModelNumerics, Origin, Position,
        RopeOrigin, RotaryPairs, Span,
    };

    fn cap(v: f32) -> Fact<LogitSoftcap> {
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

    fn geometry() -> Geometry {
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

    fn elements() -> ElementTypes {
        ElementTypes {
            kv: Fact::Known(Dtype::Bf16),
            state: Fact::Known(Dtype::F32),
            activation: Fact::Known(Dtype::Bf16),
            accumulation: Fact::Known(Dtype::F32),
            weights: Fact::Known(WeightFormat::Affine {
                bits: 4,
                group_size: 64,
                scale: Dtype::F16,
                bias: Dtype::F16,
            }),
        }
    }

    /// A complete, valid set of parts under the one non-reference profile.
    fn parts() -> IdentityParts {
        IdentityParts {
            weights: Digest32([1; 32]),
            vocabulary: Digest32([2; 32]),
            template: Digest32([3; 32]),
            geometry: geometry(),
            geometry_digest: Digest32([4; 32]),
            elements: elements(),
            profile: NumericProfile {
                kernel_family: KernelFamily::MlxGeneric,
                math_class: MathClass::MlxLazyGraph,
            },
            adapter: AdapterDigest::NONE,
        }
    }

    fn record() -> IdentityRecord {
        IdentityRecord::new(parts()).unwrap()
    }

    fn message(r: Result<impl fmt::Debug, OmError>) -> String {
        match r {
            Err(OmError::Refused(m)) => m,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    // -------------------------------------------------- the geometry holes

    fn description() -> ModelDescription {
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
                        theta: Origin::Stated,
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
    fn stated_description() -> ModelDescription {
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
    fn an_unknown_field_makes_the_record_refuse_and_has_no_encoding() {
        let g = Geometry::from_facts(&description().facts());
        let m = message(g.encode());
        assert!(
            m.contains("field=norm_eps") && m.contains("H-DISCOVER-01"),
            "{m}"
        );
        let mut p = parts();
        p.geometry = g;
        let m = message(IdentityRecord::new(p));
        assert!(
            m.starts_with("core.identity:")
                && m.contains("field=geometry.norm_eps")
                && m.contains("hole=H-DISCOVER-01")
                && m.contains("supplied_by=config.json rms_norm_eps"),
            "{m}"
        );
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
    fn the_record_rules_each_refuse_with_the_field_named() {
        type Edit = fn(&mut IdentityParts);
        let cases: [(&str, Edit, &str); 11] = [
            (
                "an unknown element type",
                |p| p.elements.accumulation = Fact::Unknown,
                "field=element_types.accumulation",
            ),
            (
                "a K/V type for a model with attention but none stated",
                |p| p.elements.kv = Fact::NotApplicable,
                "field=element_types.kv",
            ),
            (
                "a state type for a model with no recurrence",
                |p| {
                    p.geometry.layers.remove(1);
                },
                "field=element_types.state",
            ),
            (
                "not applicable at model level under a real kernel family",
                |p| p.geometry.norm_eps = Fact::NotApplicable,
                "which only the CPU reference executor may state",
            ),
            (
                "an attention layer with no query heads",
                |p| p.geometry.layers[0].q_heads = Fact::NotApplicable,
                "field=geometry.layers[0].q_heads",
            ),
            (
                "a recurrent layer with query heads",
                |p| p.geometry.layers[1].q_heads = Fact::Known(4),
                "field=geometry.layers[1].q_heads",
            ),
            (
                "a mixture of experts layer with unknown experts",
                |p| p.geometry.layers[2].experts = Fact::Unknown,
                "geometry.layers[2].experts",
            ),
            (
                "experts on a dense layer",
                |p| {
                    p.geometry.layers[0].experts =
                        Fact::Known(ExpertGeometry { count: 4, top_k: 1 })
                },
                "field=geometry.layers[0].experts",
            ),
            (
                "top-k above the expert count",
                |p| {
                    p.geometry.layers[2].experts =
                        Fact::Known(ExpertGeometry { count: 2, top_k: 3 })
                },
                "count=2, top_k=3",
            ),
            ("no layers", |p| p.geometry.layers.clear(), "layers=0"),
            (
                "weights not applicable",
                |p| p.elements.weights = Fact::NotApplicable,
                "weights",
            ),
        ];
        for (name, edit, expect) in cases {
            let mut p = parts();
            edit(&mut p);
            let m = message(IdentityRecord::new(p));
            assert!(m.starts_with("core.identity:"), "{name}: {m}");
            assert!(m.contains(expect), "{name}: {m}");
        }
        // The same model-level field is fine under the reference family.
        let mut p = parts();
        p.profile.kernel_family = KernelFamily::CpuReference;
        p.geometry.norm_eps = Fact::NotApplicable;
        IdentityRecord::new(p).unwrap();
    }

    // ----------------------------------------------------- identity diff

    /// Every component of the record, each changed alone to another valid
    /// value. `diff` must name exactly it, and decode must keep it.
    #[test]
    fn diff_names_every_component_and_every_geometry_field() {
        type Edit = fn(&mut IdentityParts);
        let cases: Vec<(String, Edit)> = vec![
            ("weights".into(), |p| p.weights = Digest32([9; 32])),
            ("tokenizer.vocabulary".into(), |p| {
                p.vocabulary = Digest32([9; 32])
            }),
            ("tokenizer.template".into(), |p| {
                p.template = Digest32([9; 32])
            }),
            ("geometry_digest".into(), |p| {
                p.geometry_digest = Digest32([9; 32])
            }),
            ("geometry.layer_count".into(), |p| {
                let l = p.geometry.layers[0];
                p.geometry.layers.push(l)
            }),
            ("geometry.vocab_size".into(), |p| p.geometry.vocab_size += 1),
            ("geometry.checkpoint_dtype".into(), |p| {
                p.geometry.checkpoint_dtype = Fact::Known(Dtype::F16)
            }),
            ("geometry.hidden_size".into(), |p| {
                p.geometry.hidden_size = Fact::Known(64)
            }),
            ("geometry.norm_eps".into(), |p| {
                p.geometry.norm_eps = Fact::Known(1e-5f32.to_bits())
            }),
            ("geometry.logit_softcap".into(), |p| {
                p.geometry.logit_softcap = cap(50.0)
            }),
            ("geometry.tied_embeddings".into(), |p| {
                p.geometry.tied_embeddings = Fact::Known(false)
            }),
            ("geometry.layers[0].kind".into(), |p| {
                p.geometry.layers[0].kind = LayerKind::SlidingAttention
            }),
            ("geometry.layers[0].ffn".into(), |p| {
                p.geometry.layers[0].ffn = FfnKind::None
            }),
            ("geometry.layers[0].kv_heads".into(), |p| {
                p.geometry.layers[0].kv_heads = 1
            }),
            ("geometry.layers[0].head_dim".into(), |p| {
                p.geometry.layers[0].head_dim = 16
            }),
            ("geometry.layers[0].window".into(), |p| {
                p.geometry.layers[0].window = 16
            }),
            ("geometry.layers[2].kv_source".into(), |p| {
                p.geometry.layers[2].kv_source = Some(0)
            }),
            ("geometry.layers[1].state_elems".into(), |p| {
                p.geometry.layers[1].state_elems = 128
            }),
            ("geometry.layers[0].q_heads".into(), |p| {
                p.geometry.layers[0].q_heads = Fact::Known(8)
            }),
            ("geometry.layers[0].attn_scale".into(), |p| {
                p.geometry.layers[0].attn_scale = Fact::Known(1.0f32.to_bits())
            }),
            ("geometry.layers[0].position".into(), |p| {
                p.geometry.layers[0].position = Fact::Known(PositionGeometry::None)
            }),
            ("geometry.layers[2].experts".into(), |p| {
                p.geometry.layers[2].experts = Fact::Known(ExpertGeometry {
                    count: 16,
                    top_k: 2,
                })
            }),
            ("element_types.kv".into(), |p| {
                p.elements.kv = Fact::Known(Dtype::F16)
            }),
            ("element_types.state".into(), |p| {
                p.elements.state = Fact::Known(Dtype::Bf16)
            }),
            ("element_types.activation".into(), |p| {
                p.elements.activation = Fact::Known(Dtype::F32)
            }),
            ("element_types.accumulation".into(), |p| {
                p.elements.accumulation = Fact::Known(Dtype::F16)
            }),
            ("element_types.weights".into(), |p| {
                p.elements.weights = Fact::Known(WeightFormat::Dense(Dtype::Bf16))
            }),
            ("numeric_profile.kernel_family".into(), |p| {
                p.profile.kernel_family = KernelFamily::CpuReference
            }),
            ("numeric_profile.math_class".into(), |p| {
                p.profile.math_class = MathClass::PlainLoopPlatformLibm
            }),
            ("adapter".into(), |p| {
                p.adapter = AdapterDigest::Present(Digest32([7; 32]))
            }),
        ];
        // The rope scaling has one value, so it differs from "not stated" only
        // under the reference family; it is the one case done after the table.
        let covered = cases.len() + 1;
        let base = record();
        for (name, edit) in cases {
            let mut p = parts();
            edit(&mut p);
            let changed = match IdentityRecord::new(p.clone()) {
                Ok(r) => r,
                Err(e) => panic!("{name}: the edited parts are not a valid record: {e}"),
            };
            let named = base.diff(&changed).map(|c| c.to_string());
            assert_eq!(named.as_deref(), Some(name.as_str()), "{name}");
            assert_eq!(
                changed.diff(&base).map(|c| c.to_string()),
                Some(name.clone())
            );
            let again = IdentityRecord::decode(&changed.encode(), 0).unwrap();
            assert_eq!(again, changed, "{name}");
        }
        assert_eq!(base.diff(&record()), None);

        // geometry.rope_scaling, under the reference family
        let mut a = parts();
        a.profile = NumericProfile {
            kernel_family: KernelFamily::CpuReference,
            math_class: MathClass::MlxLazyGraph,
        };
        let mut b = a.clone();
        b.geometry.rope_scaling = Fact::NotApplicable;
        let (a, b) = (
            IdentityRecord::new(a).unwrap(),
            IdentityRecord::new(b).unwrap(),
        );
        assert_eq!(a.diff(&b).unwrap().to_string(), "geometry.rope_scaling");

        // The table covers every field there is: model fields + layer fields +
        // element fields, 4 digests, 2 profile fields, adapter.
        let expected = 4
            + GeometryField::MODEL.len()
            + LayerField::ALL.len()
            + ElementField::ALL.len()
            + 2
            + 1;
        assert_eq!(covered, expected, "a component was added without a case");
    }

    // ------------------------------------------------ encoding of geometry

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

    // -------------------------------------------------- the receipt bodies

    pub(super) fn step() -> StepDeterministic {
        StepDeterministic {
            identity: Digest32([1; 32]),
            request_id: 7,
            step_index: 3,
            phase: Phase::Decode,
            position_start: 20,
            input_tokens: vec![42],
            outputs: vec![RowOutput::Token(43)],
            sampling: SamplingRule::GREEDY,
            plan_id: 99,
            engine_receipt: Digest32([2; 32]),
            band: Reported::Value(BandId(5)),
            kernels: Reported::NotReported(NotReportedReason::NoKernelRegistry),
            launches: Reported::Value(vec![
                Launch {
                    operation: OperationId(1),
                    variant: VariantId(2),
                    layer: 3,
                    rows: 1,
                    bytes_read: 1000,
                    bytes_written: 10,
                },
                Launch {
                    operation: OperationId(4),
                    variant: VariantId(5),
                    layer: 6,
                    rows: 1,
                    bytes_read: 24,
                    bytes_written: 12,
                },
            ]),
            weight_bytes_read: Reported::Value(1024),
            pages_read: vec![PageRef {
                id: 11,
                digest: Digest32([3; 32]),
            }],
            pages_appended: vec![PageRef {
                id: 12,
                digest: Digest32([4; 32]),
            }],
            state_after: Reported::Value(Some(Digest32([5; 32]))),
            logits: Reported::Value(Digest32([6; 32])),
            store_calls: Reported::Value(0),
            compiles: Reported::Value(0),
            graph_builds: Reported::Value(0),
            refusal: None,
            prev: Digest32([8; 32]),
        }
    }

    #[test]
    fn a_step_body_has_the_documented_bytes() {
        let bytes = step().encode();
        assert_eq!(&bytes[..12], STEP_MAGIC);
        assert_eq!(&bytes[12..14], &CORE_VERSION.to_le_bytes());
        assert_eq!(&bytes[14..46], &[1u8; 32], "identity");
        assert_eq!(&bytes[46..54], &7u64.to_le_bytes(), "request id");
        assert_eq!(&bytes[54..58], &3u32.to_le_bytes(), "step index");
        assert_eq!(bytes[58], 2, "phase decode");
        assert_eq!(&bytes[59..63], &20u32.to_le_bytes(), "position start");
        assert_eq!(&bytes[63..65], &1u16.to_le_bytes(), "rows");
        assert_eq!(&bytes[65..69], &42u32.to_le_bytes(), "input token");
        assert_eq!(&bytes[69..74], &[0x02, 43, 0, 0, 0], "output: token 43");
        assert_eq!(&bytes[74..76], &[0x01, 0x01], "greedy, lowest token id");
        assert_eq!(&bytes[76..84], &99u64.to_le_bytes(), "plan id");
        assert_eq!(&bytes[84..116], &[2u8; 32], "engine receipt");
        assert_eq!(&bytes[116..119], &[0x01, 5, 0], "band reported");
        assert_eq!(bytes[bytes.len() - 32..], [8u8; 32], "prev is last");
        let back = StepDeterministic::decode(&bytes, 0).unwrap();
        assert_eq!(back, step());
        assert_eq!(back.encode(), bytes);
    }

    fn chosen() -> Vec<KernelChoice> {
        vec![
            KernelChoice {
                operation: OperationId(3),
                variant: VariantId(5),
                bytes_read: Reported::NotReported(NotReportedReason::NoPerKernelCounters),
            },
            KernelChoice {
                operation: OperationId(5),
                variant: VariantId(9),
                bytes_read: Reported::Value(4096),
            },
        ]
    }

    #[test]
    fn a_step_with_no_kernel_registry_is_version_1_and_carries_no_kernels_field() {
        let s = step();
        assert!(s.is_version_1());
        let bytes = s.encode();
        assert_eq!(&bytes[12..14], &1u16.to_le_bytes());
        // The launches follow the band directly, as before the field existed.
        assert_eq!(bytes[119], 0x01, "launches reported");
        let kernels = s
            .fields()
            .into_iter()
            .find(|(f, _)| *f == StepField::Kernels)
            .unwrap();
        assert!(kernels.1.is_empty());
    }

    #[test]
    fn a_step_naming_its_kernels_is_version_2_and_round_trips() {
        let mut s = step();
        s.kernels = Reported::Value(chosen());
        let bytes = s.encode();
        assert_eq!(&bytes[12..14], &STEP_KERNELS_VERSION.to_le_bytes());
        assert_eq!(&bytes[116..119], &[0x01, 5, 0], "band reported");
        assert_eq!(&bytes[119..124], &[0x01, 2, 0, 0, 0], "two kernels");
        assert_eq!(&bytes[124..128], &[3, 0, 5, 0], "linear, variant 5");
        assert_eq!(
            &bytes[128..130],
            &[0x02, NotReportedReason::NoPerKernelCounters.tag()],
            "bytes not counted"
        );
        assert_eq!(&bytes[130..134], &[5, 0, 9, 0], "attention, variant 9");
        assert_eq!(bytes[134], 0x01);
        assert_eq!(&bytes[135..143], &4096u64.to_le_bytes());
        let back = StepDeterministic::decode(&bytes, 0).unwrap();
        assert_eq!(back, s);
        assert_eq!(back.encode(), bytes);
        assert_eq!(s.differing_fields(&step()), vec![StepField::Kernels]);
        // Another reason for not reporting is version 2 too.
        let mut other = step();
        other.kernels = Reported::NotReported(NotReportedReason::NoPerKernelCounters);
        let bytes = other.encode();
        assert_eq!(&bytes[12..14], &STEP_KERNELS_VERSION.to_le_bytes());
        assert_eq!(StepDeterministic::decode(&bytes, 0).unwrap(), other);
    }

    #[test]
    fn a_version_2_step_stating_no_kernel_registry_is_refused_as_not_canonical() {
        let mut s = step();
        s.kernels = Reported::NotReported(NotReportedReason::NoPerKernelCounters);
        let mut bytes = s.encode();
        assert_eq!(bytes[120], NotReportedReason::NoPerKernelCounters.tag());
        bytes[120] = NotReportedReason::NoKernelRegistry.tag();
        let err = StepDeterministic::decode(&bytes, 0)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("a version 2 step states no kernel registry"),
            "{err}"
        );
        assert!(err.contains("version=2"), "{err}");
        // An unknown version is refused naming both it reads.
        let mut bytes = step().encode();
        bytes[12] = 3;
        let err = StepDeterministic::decode(&bytes, 0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("version=3, supported=1|2"), "{err}");
    }

    #[test]
    fn kernels_need_their_band_one_per_operation_ascending_and_at_least_one() {
        let mut s = step();
        s.kernels = Reported::Value(chosen());
        s.band = Reported::NotReported(NotReportedReason::NoKernelRegistry);
        assert_eq!(s.check(), Err(StepFault::KernelsWithoutBand));
        let err = StepDeterministic::decode(&s.encode(), 0)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("kernels are reported without the band"),
            "{err}"
        );

        let mut s = step();
        s.kernels = Reported::Value(Vec::new());
        assert_eq!(s.check(), Err(StepFault::KernelsEmpty));

        let mut s = step();
        let mut list = chosen();
        list.reverse();
        s.kernels = Reported::Value(list);
        assert_eq!(
            s.check(),
            Err(StepFault::KernelsNotAscending {
                index: 1,
                previous: OperationId(5),
                operation: OperationId(3),
            })
        );
        let err = StepDeterministic::decode(&s.encode(), 0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("previous_operation=5, operation=3"), "{err}");

        let mut s = step();
        let mut list = chosen();
        list[1].operation = OperationId(3);
        s.kernels = Reported::Value(list);
        assert!(matches!(
            s.check(),
            Err(StepFault::KernelsNotAscending { index: 1, .. })
        ));
    }

    #[test]
    fn a_not_reported_field_is_two_bytes_and_never_zero() {
        let mut s = step();
        s.band = Reported::NotReported(NotReportedReason::NoKernelRegistry);
        s.launches = Reported::NotReported(NotReportedReason::NoPerKernelCounters);
        s.weight_bytes_read = Reported::NotReported(NotReportedReason::NoPerKernelCounters);
        let bytes = s.encode();
        assert_eq!(
            &bytes[116..118],
            &[0x02, NotReportedReason::NoKernelRegistry.tag()]
        );
        let back = StepDeterministic::decode(&bytes, 0).unwrap();
        assert_eq!(
            back.band,
            Reported::NotReported(NotReportedReason::NoKernelRegistry)
        );
        // A reported zero and a not-reported value are different bytes.
        let mut zero = step();
        zero.band = Reported::Value(BandId(0));
        assert_ne!(zero.encode(), bytes);
        assert_ne!(s.fields()[10].1, zero.fields()[10].1);
    }

    #[test]
    fn a_step_body_cut_anywhere_is_refused_with_an_offset() {
        let bytes = step().encode();
        for len in 0..bytes.len() {
            let m = message(StepDeterministic::decode(&bytes[..len], 1000));
            assert!(
                m.starts_with("core.decode:") && m.contains("offset="),
                "{len}: {m}"
            );
        }
        let mut more = bytes.clone();
        more.push(0);
        assert!(message(StepDeterministic::decode(&more, 0))
            .contains(&format!("offset={}", bytes.len())));
    }

    #[test]
    fn a_step_body_with_a_bad_tag_or_count_is_refused_where_it_is() {
        let bytes = step().encode();
        let mut b = bytes.clone();
        b[58] = 0;
        let m = message(StepDeterministic::decode(&b, 0));
        assert!(
            m.contains("offset=58") && m.contains("phase") && m.contains("tag=0x00"),
            "{m}"
        );
        b[58] = 4;
        assert!(message(StepDeterministic::decode(&b, 0)).contains("offset=58"));
        // rows = 0
        let mut z = bytes.clone();
        z[63..65].copy_from_slice(&0u16.to_le_bytes());
        assert!(message(StepDeterministic::decode(&z, 0)).contains("offset=63"));
        // the output tag byte
        let mut o = bytes.clone();
        o[69] = 0x00;
        let m = message(StepDeterministic::decode(&o, 0));
        assert!(m.contains("offset=69"), "{m}");
        // a page count that cannot fit in what follows is refused before any
        // allocation, naming the offset of the count
        let mut s = step();
        s.pages_read[0].id = 0xAAAA_BBBB_CCCC_DDDD;
        let bytes = s.encode();
        let at = bytes
            .windows(8)
            .position(|w| w == 0xAAAA_BBBB_CCCC_DDDDu64.to_le_bytes())
            .unwrap()
            - 4;
        let mut huge = bytes.clone();
        huge[at..at + 4].copy_from_slice(&60_000u32.to_le_bytes());
        let m = message(StepDeterministic::decode(&huge, 0));
        assert!(
            m.contains(&format!("offset={at}")) && m.contains("larger than the input"),
            "{m}"
        );
        huge[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        let m = message(StepDeterministic::decode(&huge, 0));
        assert!(
            m.contains(&format!("offset={at}")) && m.contains("above the limit"),
            "{m}"
        );
    }

    #[test]
    fn a_step_that_breaks_a_rule_is_refused_by_check_and_by_decode() {
        let mut s = step();
        s.outputs.push(RowOutput::Unused);
        assert!(matches!(
            s.check(),
            Err(StepFault::OutputsNotRows {
                rows: 1,
                outputs: 2
            })
        ));
        let mut s = step();
        s.weight_bytes_read = Reported::Value(5);
        assert!(matches!(
            s.check(),
            Err(StepFault::TotalNotSum {
                total: 5,
                sum: Some(1024)
            })
        ));
        let mut s = step();
        s.weight_bytes_read = Reported::NotReported(NotReportedReason::NoPerKernelCounters);
        assert!(matches!(
            s.check(),
            Err(StepFault::TotalAndLaunchesDisagree)
        ));
        let mut s = step();
        s.refusal = Some(StepRefusal {
            hole: HoleId::Kernel01,
            operation: Some(OperationId(3)),
        });
        assert!(matches!(s.check(), Err(StepFault::RefusedStepProduced)));
        s.outputs = vec![RowOutput::Unused];
        s.check().unwrap();
        let back = StepDeterministic::decode(&s.encode(), 0).unwrap();
        assert_eq!(back, s);
        // decode applies the same rules
        let mut bad = step();
        bad.weight_bytes_read = Reported::Value(5);
        let m = message(StepDeterministic::decode(&bad.encode(), 40));
        assert!(m.contains("offset=40") && m.contains("not the sum"), "{m}");
    }

    #[test]
    fn a_measured_part_has_its_own_encoding_and_round_trips() {
        let m = StepMeasured {
            wall_ns: 10,
            encode_ns: 9,
            gpu_ns: Reported::NotReported(NotReportedReason::NoGpuTimer),
            launch_times: Reported::Value(vec![LaunchTime {
                gpu_ns: 3,
                encode_ns: 4,
            }]),
        };
        let bytes = m.encode();
        assert_eq!(&bytes[..17], STEP_TIME_MAGIC);
        // The two kinds of bytes are never read as one another.
        assert!(StepDeterministic::decode(&bytes, 0).is_err());
        assert!(StepMeasured::decode(&step().encode(), 0).is_err());
        assert_eq!(StepMeasured::decode(&bytes, 0).unwrap(), m);
        for len in 0..bytes.len() {
            assert!(StepMeasured::decode(&bytes[..len], 0).is_err(), "{len}");
        }
        let r = RequestMeasured { total_wall_ns: 123 };
        let rb = r.encode();
        assert_eq!(&rb[..20], REQUEST_TIME_MAGIC);
        assert_eq!(RequestMeasured::decode(&rb, 0).unwrap(), r);
        for len in 0..rb.len() {
            assert!(RequestMeasured::decode(&rb[..len], 0).is_err(), "{len}");
        }
    }

    pub(super) fn request() -> RequestDeterministic {
        RequestDeterministic {
            identity: Digest32([1; 32]),
            request_id: 7,
            request_digest: Digest32([2; 32]),
            prompt_tokens: 9,
            sampling: SamplingRule::seeded(5, 0.7, 0.9, 40).unwrap(),
            token_budget: 100,
            time_budget_ms: 60_000,
            pages_restored: vec![PageRef {
                id: 1,
                digest: Digest32([3; 32]),
            }],
            pages_published: vec![PageRef {
                id: 2,
                digest: Digest32([4; 32]),
            }],
            snapshots_restored: vec![Digest32([5; 32])],
            snapshots_published: vec![Digest32([6; 32]), Digest32([7; 32])],
            step_count: 12,
            first_step: Digest32([8; 32]),
            last_step: Digest32([9; 32]),
            output_digest: Digest32([10; 32]),
            output_tokens: 11,
            stop: StopReason::EndToken,
            weight_bytes_read: Reported::Value(1 << 40),
            kv_bytes_read: Reported::NotReported(NotReportedReason::NoKvByteCounter),
            store_calls: Reported::Value(2),
            compiles: Reported::Value(0),
            graph_builds: Reported::Value(1),
            refusals: vec![StepRefusal {
                hole: HoleId::Kernel01,
                operation: None,
            }],
            previous_request: Digest32([11; 32]),
        }
    }

    #[test]
    fn a_request_body_round_trips_and_is_refused_cut_anywhere() {
        let r = request();
        let bytes = r.encode();
        assert_eq!(&bytes[..15], REQUEST_MAGIC);
        assert_eq!(RequestDeterministic::decode(&bytes, 0).unwrap(), r);
        assert_eq!(
            RequestDeterministic::decode(&bytes, 0).unwrap().encode(),
            bytes
        );
        for len in 0..bytes.len() {
            let m = message(RequestDeterministic::decode(&bytes[..len], 5));
            assert!(m.contains("offset="), "{len}: {m}");
        }
        let mut more = bytes.clone();
        more.push(1);
        assert!(RequestDeterministic::decode(&more, 0).is_err());
    }

    #[test]
    fn a_seeded_rule_needs_a_finite_temperature_and_a_valid_top_p() {
        for (t, p) in [
            (0.0, 0.5),
            (-1.0, 0.5),
            (f32::NAN, 0.5),
            (f32::INFINITY, 0.5),
            (1.0, 0.0),
            (1.0, 1.5),
            (1.0, f32::NAN),
        ] {
            let m = message(SamplingRule::seeded(1, t, p, 0));
            assert!(m.contains("core.sampling"), "{t} {p}: {m}");
        }
        SamplingRule::seeded(1, 1.0, 1.0, 0).unwrap();
        // Greedy ignores the parameters and has one byte string.
        assert_eq!(SamplingRule::GREEDY.encode(), vec![0x01, 0x01]);
    }

    // ----------------------------------------------- the numeric facts

    fn position_of(p: &IdentityParts, layer: usize) -> (RopeKind, u32, u32) {
        match p.geometry.layers[layer].position {
            Fact::Known(PositionGeometry::Rope {
                kind,
                theta_bits,
                fraction_bits,
                ..
            }) => (kind, theta_bits, fraction_bits),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_rotary_kind_and_fraction_and_base_each_change_the_record_alone() {
        let base = record();
        let (kind, theta, fraction) = position_of(&parts(), 0);
        assert_eq!(kind, RopeKind::Default);
        for (name, edit) in [
            (
                "kind",
                (|p: &mut IdentityParts, k, _t, _f| {
                    if let Fact::Known(PositionGeometry::Rope { kind, .. }) =
                        &mut p.geometry.layers[0].position
                    {
                        *kind = k
                    }
                }) as fn(&mut IdentityParts, RopeKind, u32, u32),
            ),
            ("theta", |p, _k, t, _f| {
                if let Fact::Known(PositionGeometry::Rope { theta_bits, .. }) =
                    &mut p.geometry.layers[0].position
                {
                    *theta_bits = t
                }
            }),
            ("fraction", |p, _k, _t, f| {
                if let Fact::Known(PositionGeometry::Rope { fraction_bits, .. }) =
                    &mut p.geometry.layers[0].position
                {
                    *fraction_bits = f
                }
            }),
        ] {
            let mut p = parts();
            edit(
                &mut p,
                RopeKind::Proportional,
                theta ^ 1,
                (0.5f32).to_bits(),
            );
            assert_ne!(position_of(&p, 0), (kind, theta, fraction), "{name}");
            let changed = IdentityRecord::new(p).unwrap();
            assert_eq!(
                base.diff(&changed).unwrap().to_string(),
                "geometry.layers[0].position",
                "{name}"
            );
            assert_ne!(base.encode(), changed.encode(), "{name}");
            assert_eq!(
                IdentityRecord::decode(&changed.encode(), 0).unwrap(),
                changed
            );
        }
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

    #[test]
    fn an_overridden_weight_format_is_its_own_record_and_its_digest_is_a_field() {
        let overridden = |digest: u8| {
            Fact::Known(WeightFormat::AffineOverridden {
                bits: 4,
                group_size: 64,
                scale: Dtype::F16,
                bias: Dtype::F16,
                overrides: [digest; 32],
            })
        };
        let with = |w| {
            let mut p = parts();
            p.elements.weights = w;
            IdentityRecord::new(p).unwrap()
        };
        let plain = record();
        let a = with(overridden(1));
        let b = with(overridden(2));
        for (x, y) in [(&plain, &a), (&a, &b)] {
            assert_eq!(x.diff(y).unwrap().to_string(), "element_types.weights");
            assert_ne!(x.encode(), y.encode());
        }
        assert_eq!(IdentityRecord::decode(&a.encode(), 0).unwrap(), a);
        // Out-of-range bits are refused on the overridden form too.
        let mut p = parts();
        p.elements.weights = Fact::Known(WeightFormat::AffineOverridden {
            bits: 0,
            group_size: 64,
            scale: Dtype::F16,
            bias: Dtype::F16,
            overrides: [1; 32],
        });
        assert!(message(IdentityRecord::new(p))
            .contains("the quantisation is not a valid affine format"));
    }

    #[test]
    fn element_types_for_a_model_follow_its_layers_and_the_kernel_set() {
        let kernels = KernelTypes {
            store: Dtype::F16,
            activation: Dtype::Bf16,
            accumulation: Dtype::F32,
        };
        let mixed = description().facts();
        let e = ElementTypes::for_model(&mixed, kernels);
        assert_eq!(
            (e.kv, e.state, e.activation, e.accumulation),
            (
                Fact::Known(Dtype::F16),
                Fact::Known(Dtype::F16),
                Fact::Known(Dtype::Bf16),
                Fact::Known(Dtype::F32)
            )
        );
        // The weight format is the weight files' fact: unknown until read.
        assert_eq!(e.weights, Fact::Unknown);
        let mut stated = mixed.clone();
        stated.numerics.weights = Fact::Known(WeightFormat::Dense(Dtype::Bf16));
        assert_eq!(
            ElementTypes::for_model(&stated, kernels).weights,
            Fact::Known(WeightFormat::Dense(Dtype::Bf16))
        );
        // No attention layer, no K/V pages; no recurrent layer, no state.
        let mut only_recurrent = mixed.clone();
        only_recurrent.layers.retain(|l| l.kind.is_recurrent());
        let e = ElementTypes::for_model(&only_recurrent, kernels);
        assert_eq!(
            (e.kv, e.state),
            (Fact::NotApplicable, Fact::Known(Dtype::F16))
        );
        let mut only_attention = mixed;
        only_attention.layers.retain(|l| l.kind.is_attention());
        let e = ElementTypes::for_model(&only_attention, kernels);
        assert_eq!(
            (e.kv, e.state),
            (Fact::Known(Dtype::F16), Fact::NotApplicable)
        );
    }

    #[test]
    fn every_closed_enum_has_distinct_nonzero_tags() {
        let reasons: Vec<u8> = NotReportedReason::ALL.iter().map(|r| r.tag()).collect();
        let mut sorted = reasons.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), reasons.len());
        assert!(reasons.iter().all(|t| *t != 0));
        let phases: Vec<u8> = Phase::ALL.iter().map(|p| phase_tag(*p)).collect();
        assert_eq!(phases, [1, 2, 3]);
        let stops: Vec<u8> = StopReason::ALL.iter().map(|s| s.tag()).collect();
        assert_eq!(stops, [1, 2, 3, 4, 5, 6]);
        // step fields and request fields are listed once each
        let step_names: Vec<&str> = step().fields().iter().map(|f| f.0.name()).collect();
        let all: Vec<&str> = StepField::ALL.iter().map(|f| f.name()).collect();
        assert_eq!(step_names, all);
        let req_names: Vec<&str> = request().fields().iter().map(|f| f.0.name()).collect();
        let all: Vec<&str> = RequestField::ALL.iter().map(|f| f.name()).collect();
        assert_eq!(req_names, all);
    }
}
