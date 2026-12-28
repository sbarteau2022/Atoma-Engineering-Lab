//! The identity record: element types, numeric profile, adapter, the record
//! itself, its rules and its difference from another.
//!
//! Provenance: ours, split out of `ir.rs` on 2026-12-27.
//! `ir.rs` was written against section 10 of
//! `evidence/intake/hypercore/AUDIT.txt` and findings H1, H2, H3, H8; no code
//! was carried over from the CoreLM source.

use super::read::{dtype_tag, fact_bytes, read_dtype, read_fact, refuse, Reader};
use super::{
    Geometry, GeometryField, LayerField, LayerGeometry, WeightFormat, CORE_VERSION, IDENTITY_MAGIC,
    MAX_LAYERS,
};
use om_engine_ir::fact::Fact;
use om_engine_ir::model::{Dtype, FfnKind, ModelFacts};
use om_ir::digest::Digest32;
use om_ir::{HoleId, OmError};
use std::fmt;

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

named_fields! {
    /// A field of [`ElementTypes`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum ElementField {
        Kv => "kv",
        State => "state",
        Activation => "activation",
        Accumulation => "accumulation",
        Weights => "weights",
    }
}

impl ElementField {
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
/// use om_core::ir::{IdentityParts, IdentityRecord};
/// fn unchecked(parts: IdentityParts) -> IdentityRecord {
///     IdentityRecord { parts }
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdentityRecord {
    parts: IdentityParts,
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
        let lends = |s: &LayerGeometry| s.kind.is_attention() && s.kv_source.is_none();
        if let Some(source) = l.kv_source {
            if !l.kind.is_attention() || !g.layers[..i].get(source as usize).is_some_and(lends) {
                return Err(refuse(
                    site,
                    "only an attention layer shares K/V, and with an earlier attention layer that has its own",
                    format!(
                        "field=geometry.layers[{i}].kv_source, kind={}, kv_source={source}",
                        l.kind.name()
                    ),
                ));
            }
        }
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
                    layer.kind.name()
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

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::ir::geometry::tests::{cap, description, geometry};
    use crate::ir::read::tests::message;
    use crate::ir::{ExpertGeometry, PositionGeometry};
    use om_engine_ir::model::{LayerKind, RopeKind};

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

    fn affine(bits: u8, group_size: u32) -> Fact<WeightFormat> {
        Fact::Known(WeightFormat::Affine {
            bits,
            group_size,
            scale: Dtype::F16,
            bias: Dtype::F16,
        })
    }

    fn experts(count: u32, top_k: u32) -> Fact<ExpertGeometry> {
        Fact::Known(ExpertGeometry { count, top_k })
    }

    #[test]
    fn the_record_rules_take_what_stands_on_their_limits() {
        type Edit = fn(&mut IdentityParts);
        let cases: [(&str, Edit); 4] = [
            ("the most layers", |p| {
                let one = p.geometry.layers[2];
                p.geometry.layers.resize(MAX_LAYERS, one);
            }),
            ("every expert chosen", |p| {
                p.geometry.layers[2].experts = experts(2, 2)
            }),
            ("eight bits", |p| p.elements.weights = affine(8, 1)),
            ("the reference executor's experts", |p| {
                p.profile.kernel_family = KernelFamily::CpuReference;
                p.geometry.layers[2].experts = Fact::NotApplicable;
            }),
        ];
        for (name, edit) in cases {
            let mut p = parts();
            edit(&mut p);
            IdentityRecord::new(p).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }

    #[test]
    fn the_record_rules_each_refuse_with_the_field_named() {
        type Edit = fn(&mut IdentityParts);
        let cases: &[(&str, Edit, &str)] = &[
            (
                "an unknown element type",
                |p| p.elements.accumulation = Fact::Unknown,
                "field=element_types.accumulation, hole=H-DISCOVER-01, \
                 supplied_by=the kernel set (ElementTypes::for_model, math types)",
            ),
            (
                "an unknown K/V type",
                |p| p.elements.kv = Fact::Unknown,
                "supplied_by=the kernel set (ElementTypes::for_model, store type)",
            ),
            (
                "an unknown weight format",
                |p| p.elements.weights = Fact::Unknown,
                "supplied_by=config.json quantization",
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
            (
                "K/V shared with the layer itself",
                |p| p.geometry.layers[2].kv_source = Some(2),
                "field=geometry.layers[2].kv_source",
            ),
            (
                "K/V of a layer without attention",
                |p| p.geometry.layers[2].kv_source = Some(1),
                "field=geometry.layers[2].kv_source",
            ),
            (
                "K/V of a layer that has none of its own",
                |p| {
                    p.geometry.layers[1] = p.geometry.layers[0];
                    p.geometry.layers[1].kv_source = Some(0);
                    p.geometry.layers[2].kv_source = Some(1);
                },
                "field=geometry.layers[2].kv_source",
            ),
            (
                "K/V shared by a layer that has none",
                |p| p.geometry.layers[1].kv_source = Some(0),
                "field=geometry.layers[1].kv_source",
            ),
            ("no layers", |p| p.geometry.layers.clear(), "layers=0"),
            (
                "one layer too many",
                |p| {
                    let one = p.geometry.layers[0];
                    p.geometry.layers.resize(MAX_LAYERS + 1, one);
                },
                "layers=4097, max=4096",
            ),
            (
                "experts not applicable under a real kernel family",
                |p| p.geometry.layers[2].experts = Fact::NotApplicable,
                "field=geometry.layers[2].experts",
            ),
            (
                "no expert",
                |p| p.geometry.layers[2].experts = experts(0, 0),
                "count=0, top_k=0",
            ),
            (
                "none of the experts",
                |p| p.geometry.layers[2].experts = experts(2, 0),
                "count=2, top_k=0",
            ),
            (
                "weights of no bit",
                |p| p.elements.weights = affine(0, 64),
                "bits=0, group_size=64",
            ),
            (
                "weights of nine bits",
                |p| p.elements.weights = affine(9, 64),
                "bits=9, group_size=64",
            ),
            (
                "weights in groups of none",
                |p| p.elements.weights = affine(8, 0),
                "bits=8, group_size=0",
            ),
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
}
