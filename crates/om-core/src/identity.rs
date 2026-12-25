//! The identity of an attached model, computed from bytes, never accepted from
//! a caller (audit findings H1 to H3, H5, H7; ONE_MIND.md §3.4.5).
//!
//! Provenance: written in this repository (packet P2-37, specification
//! ONE_MIND.md §3.4.5). No code is carried from the CoreLM source (record
//! IR-A-CORE-01, audit `evidence/intake/hypercore/AUDIT.txt`).
//!
//! [`Identity`] has private fields and no constructor that takes a digest.
//! [`Identity::attach`] builds the record from the typed inputs and hashes it;
//! [`Identity::decode`] reads a record from a log, recomputes the geometry
//! digest and the combined digest and refuses a record that disagrees with
//! its own stored geometry digest. There is no function that takes a combined
//! digest, and none that returns a record with a digest it did not compute.
//!
//! What the inputs are:
//!
//! - the weights digest: the bytes `om_discover::Checkpoint::weights_digest`
//!   returned (`om-weights-digest-v1`, over every tensor);
//! - the tokenizer: [`Vocabulary::digest`] (`om-vocab-digest-v1`) and
//!   [`Template::source_digest`] (SHA-256 of the template text);
//! - the geometry: [`Geometry::from_facts`] or [`Geometry::from_description`]
//!   of the model, which carries every fact the checkpoint's files state,
//!   merged with what the caller states ([`GeometryExtras`]);
//! - the element types ([`ElementTypes::for_model`] builds them from the
//!   model and the kernel set), the numeric profile and the adapter.
//!
//! Anything the typed inputs do not state is `Unknown` and the attach is
//! refused (`core.identity: ... hole=H-DISCOVER-01`).

use crate::digest::{
    geometry_digest, identity_digest, page_content_digest, page_digest, state_content_digest,
    state_digest, StateScheme,
};
use crate::ir::{
    AdapterDigest, Component, ElementTypes, Geometry, IdentityParts, IdentityRecord, KernelFamily,
    NumericProfile, RopeScaling,
};
use om_engine_ir::fact::Fact;
use om_engine_ir::model::{F32Bits, LogitSoftcap};
use om_engine_ir::model::{ModelDescription, ModelFacts};
use om_ir::digest::Digest32;
use om_ir::text::{Template, Vocabulary};
use om_ir::OmError;

/// The typed model the geometry is derived from.
#[derive(Clone, Copy, Debug)]
pub enum ModelSource<'a> {
    /// What selection reads. Selection's own constructors leave the query
    /// heads, the attention scale and the position schemes `Unknown`, so an
    /// attach from facts built there is refused; facts built by discovery
    /// (`ModelDescription::facts`) state them.
    Facts(&'a ModelFacts),
    /// The full description discovery builds.
    Description(&'a ModelDescription),
}

/// What the caller states about the model-level numeric facts, beside what
/// the model's own files state.
///
/// The files state the facts now ([`om_engine_ir::model::ModelNumerics`], read by
/// `om-discover` from `config.json`, the family's named rules and the weight
/// files' headers), so an attach with [`GeometryExtras::UNKNOWN`] takes every
/// one of them from the model. What a caller can still do, each in the open
/// and in the record:
///
/// - state nothing (`Unknown`): the model's fact is used, `Unknown` or not;
/// - state `NotApplicable`: the executor has no such part (the CPU reference
///   executor, [`GeometryExtras::REFERENCE_EXECUTOR`]), whatever the files say;
/// - state a value: it fills a fact the files leave `Unknown`, and it must
///   equal the files' value where they state one. A disagreement is refused
///   naming the field and both values, never resolved by taking one.
///
/// It no longer supplies any value the files can give.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeometryExtras {
    pub norm_eps: Fact<F32Bits>,
    pub logit_softcap: Fact<LogitSoftcap>,
    pub tied_embeddings: Fact<bool>,
    pub rope_scaling: Fact<RopeScaling>,
}

impl GeometryExtras {
    /// Nothing stated: every fact is the model's.
    pub const UNKNOWN: GeometryExtras = GeometryExtras {
        norm_eps: Fact::Unknown,
        logit_softcap: Fact::Unknown,
        tied_embeddings: Fact::Unknown,
        rope_scaling: Fact::Unknown,
    };

    /// What the CPU reference executor lacks: it has no normalisation, no
    /// logit cap, no output head to tie and no rotary scaling extension (its
    /// numbers are hashes, `native/rt/rt_reference_executor.cpp`, header).
    /// An attach under any other kernel family refuses these.
    pub const REFERENCE_EXECUTOR: GeometryExtras = GeometryExtras {
        norm_eps: Fact::NotApplicable,
        logit_softcap: Fact::NotApplicable,
        tied_embeddings: Fact::NotApplicable,
        rope_scaling: Fact::NotApplicable,
    };
}

/// The model's fact and the caller's statement of it, merged by the rule on
/// [`GeometryExtras`]. `show` writes a value for a refusal.
fn merge<T: Copy + PartialEq>(
    field: &str,
    model: Fact<T>,
    caller: Fact<T>,
    show: impl Fn(&T) -> String,
) -> Result<Fact<T>, OmError> {
    let say = |f: &Fact<T>| match f {
        Fact::Known(v) => show(v),
        Fact::NotApplicable => "not applicable".to_string(),
        Fact::Unknown => "unknown".to_string(),
    };
    match (model, caller) {
        (_, Fact::Unknown) => Ok(model),
        (_, Fact::NotApplicable) => Ok(Fact::NotApplicable),
        (Fact::Unknown, known) => Ok(known),
        (Fact::Known(a), Fact::Known(b)) if a == b => Ok(model),
        (model, caller) => Err(refuse(
            "the caller and the model's files state different values",
            format!(
                "field={field}, model={}, caller={}",
                say(&model),
                say(&caller)
            ),
        )),
    }
}

/// Everything an attach reads.
#[derive(Clone, Copy, Debug)]
pub struct Attach<'a> {
    /// The result of the weights digest function (`om-weights-digest-v1`).
    pub weights_digest: [u8; 32],
    pub vocabulary: &'a Vocabulary,
    pub template: &'a Template,
    pub model: ModelSource<'a>,
    pub extras: GeometryExtras,
    pub elements: ElementTypes,
    pub profile: NumericProfile,
    pub adapter: AdapterDigest,
}

/// The identity of an attached model: the record and the digest computed from
/// it.
///
/// There is no constructor that takes a digest:
///
/// ```compile_fail,E0451
/// use om_core::Identity;
/// use om_core::ir::IdentityRecord;
/// use om_ir::digest::Digest32;
/// fn forge(record: IdentityRecord, digest: Digest32) -> Identity {
///     Identity { record, digest }
/// }
/// ```
///
/// ```compile_fail,E0599
/// use om_core::Identity;
/// use om_ir::digest::Digest32;
/// fn forge(digest: Digest32) -> Identity {
///     Identity::from_digest(digest)
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Identity {
    record: IdentityRecord,
    digest: Digest32,
}

/// A page's identity and content digests. The page digest the receipts carry
/// is [`PageTag::digest`], whose preimage contains the identity digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageTag {
    pub identity: Digest32,
    pub content: Digest32,
}

impl PageTag {
    /// The digest receipts carry for this page.
    pub fn digest(&self) -> Digest32 {
        page_digest(self.identity, self.content)
    }
}

/// A recurrent-state snapshot's identity and content digests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateTag {
    pub identity: Digest32,
    /// How `content` was computed.
    pub scheme: StateScheme,
    pub content: Digest32,
}

impl StateTag {
    /// The identity digest and the content digest hashed together
    /// (`om-core-state-v1`).
    pub fn digest(&self) -> Digest32 {
        state_digest(self.identity, self.content)
    }
}

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("core.identity: {what} ({detail})"))
}

impl Identity {
    /// Computes the record from the typed inputs and hashes it.
    ///
    /// Refuses, naming the cause: a model that breaks its own structural
    /// rules; a vocabulary with an id the model cannot embed; a caller's
    /// statement that differs from the model's; and an unknown field, or a
    /// `NotApplicable` one that the rules of [`IdentityRecord::new`] do not
    /// allow.
    pub fn attach(input: Attach<'_>) -> Result<Identity, OmError> {
        let (facts, mut geometry) = match input.model {
            ModelSource::Facts(f) => (f.clone(), Geometry::from_facts(f)),
            ModelSource::Description(d) => (d.facts(), Geometry::from_description(d)?),
        };
        facts.validate()?;
        let ids = input.vocabulary.id_count();
        if ids as u64 > u64::from(facts.vocab_size) {
            return Err(refuse(
                "the vocabulary has an id the model cannot embed",
                format!(
                    "vocabulary_ids={ids}, model_vocab_size={}",
                    facts.vocab_size
                ),
            ));
        }
        let x = input.extras;
        // The record carries the bits of the epsilon.
        geometry.norm_eps = merge(
            "geometry.norm_eps",
            geometry.norm_eps,
            match x.norm_eps {
                Fact::Known(e) => Fact::Known(e.bits()),
                Fact::NotApplicable => Fact::NotApplicable,
                Fact::Unknown => Fact::Unknown,
            },
            |bits| F32Bits::from_bits(*bits).to_string(),
        )?;
        geometry.logit_softcap = merge(
            "geometry.logit_softcap",
            geometry.logit_softcap,
            x.logit_softcap,
            |c| format!("{c:?}"),
        )?;
        geometry.tied_embeddings = merge(
            "geometry.tied_embeddings",
            geometry.tied_embeddings,
            x.tied_embeddings,
            |t| t.to_string(),
        )?;
        geometry.rope_scaling = merge(
            "geometry.rope_scaling",
            geometry.rope_scaling,
            x.rope_scaling,
            |r| format!("{r:?}"),
        )?;
        // The weight format is the weight files' fact, held by the model;
        // the caller's statement is merged the same way.
        let mut elements = input.elements;
        elements.weights = merge(
            "element_types.weights",
            facts.numerics.weights,
            elements.weights,
            |w| format!("{w:?}"),
        )?;
        // The reference executor has no checkpoint, so a configuration that
        // states no element type has nothing to be unknown about.
        if input.profile.kernel_family == KernelFamily::CpuReference
            && geometry.checkpoint_dtype.is_unknown()
        {
            geometry.checkpoint_dtype = Fact::NotApplicable;
        }
        let mut parts = IdentityParts {
            weights: Digest32(input.weights_digest),
            vocabulary: Digest32(*input.vocabulary.digest()),
            template: Digest32(*input.template.source_digest()),
            geometry,
            // Replaced below, once the rules have shown the geometry is
            // complete and so has an encoding to hash.
            geometry_digest: Digest32::ZERO,
            elements,
            profile: input.profile,
            adapter: input.adapter,
        };
        parts.check()?;
        parts.geometry_digest = geometry_digest(&parts.geometry)?;
        let record = IdentityRecord::new(parts)?;
        let digest = identity_digest(&record);
        Ok(Identity { record, digest })
    }

    /// Reads a record (as written by [`Identity::encode`]) and recomputes both
    /// digests. A stored geometry digest that is not the digest of the stored
    /// geometry is refused.
    pub fn decode(bytes: &[u8], base: usize) -> Result<Identity, OmError> {
        let record = IdentityRecord::decode(bytes, base)?;
        let computed = geometry_digest(&record.parts().geometry)?;
        if computed != record.parts().geometry_digest {
            return Err(refuse(
                "the stored geometry digest is not the digest of the stored geometry",
                format!(
                    "offset={base}, stored={}, computed={computed}",
                    record.parts().geometry_digest
                ),
            ));
        }
        let digest = identity_digest(&record);
        Ok(Identity { record, digest })
    }

    /// The canonical bytes of the record.
    pub fn encode(&self) -> Vec<u8> {
        self.record.encode()
    }

    pub fn record(&self) -> &IdentityRecord {
        &self.record
    }

    /// The combined digest.
    pub fn digest(&self) -> Digest32 {
        self.digest
    }

    /// Refuses unless `other` is this identity, naming the first component
    /// that differs.
    pub fn check(&self, other: &Identity) -> Result<(), OmError> {
        if self.digest == other.digest {
            return Ok(());
        }
        let component = self.record.diff(&other.record).map_or_else(
            || "none (the combined digests differ)".to_string(),
            |c: Component| c.to_string(),
        );
        Err(refuse(
            "another identity",
            format!(
                "component={component}, attached={}, found={}",
                self.digest, other.digest
            ),
        ))
    }

    /// The tag of a page's bytes under this identity.
    pub fn tag_page(&self, bytes: &[u8]) -> PageTag {
        PageTag {
            identity: self.digest,
            content: page_content_digest(bytes),
        }
    }

    /// Checks, at hydration, that `bytes` is the page `tag` says and that the
    /// tag is this identity's. Returns the page digest receipts carry.
    pub fn verify_page(&self, tag: &PageTag, bytes: &[u8]) -> Result<Digest32, OmError> {
        if tag.identity != self.digest {
            return Err(refuse(
                "a page belongs to another identity",
                format!("page_identity={}, attached={}", tag.identity, self.digest),
            ));
        }
        let content = page_content_digest(bytes);
        if content != tag.content {
            return Err(refuse(
                "a page's bytes are not the bytes its tag names",
                format!(
                    "tag_content={}, computed={content}, len={}",
                    tag.content,
                    bytes.len()
                ),
            ));
        }
        Ok(tag.digest())
    }

    /// The tag of a recurrent-state snapshot's bytes under this identity, by
    /// the scheme new logs use.
    pub fn tag_state(&self, bytes: &[u8]) -> StateTag {
        self.tag_state_parts(StateScheme::default(), &[bytes])
    }

    /// The tag of a snapshot given as consecutive pieces, by `scheme`.
    pub fn tag_state_parts(&self, scheme: StateScheme, parts: &[&[u8]]) -> StateTag {
        StateTag {
            identity: self.digest,
            scheme,
            content: state_content_digest(scheme, parts),
        }
    }

    /// As [`Identity::verify_page`], for a snapshot.
    pub fn verify_state(&self, tag: &StateTag, bytes: &[u8]) -> Result<Digest32, OmError> {
        if tag.identity != self.digest {
            return Err(refuse(
                "a snapshot belongs to another identity",
                format!(
                    "snapshot_identity={}, attached={}",
                    tag.identity, self.digest
                ),
            ));
        }
        let content = state_content_digest(tag.scheme, &[bytes]);
        if content != tag.content {
            return Err(refuse(
                "a snapshot's bytes are not the bytes its tag names",
                format!(
                    "tag_content={}, computed={content}, len={}",
                    tag.content,
                    bytes.len()
                ),
            ));
        }
        Ok(tag.digest())
    }
}
