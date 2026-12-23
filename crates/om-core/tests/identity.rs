//! The identity is computed from bytes and typed inputs; nothing accepts a
//! combined digest; a different component is named.
//!
//! Provenance: written in this repository (first added in commit 2451105,
//! 2026-12-13, "P2-37: identity record, sealed step and request receipts,
//! chained log, replay, engine binding").

mod common;

use common::*;
use om_core::ir::{KernelFamily, MathClass};
use om_core::{Attach, GeometryExtras, Identity, ModelSource, PageTag};
use om_engine_ir::fact::Fact;
use om_engine_ir::model::{Dtype, FfnKind, LayerFacts, ModelFacts, ModelNumerics};
use om_ir::digest::Digest32;

fn err(r: Result<Identity, om_ir::OmError>) -> String {
    r.unwrap_err().to_string()
}

#[test]
fn an_attach_from_the_typed_facts_alone_is_refused_naming_the_first_hole() {
    let dir = Dir::new("facts-only");
    let inputs = Inputs::new(&dir);
    // Facts as selection builds them, from the layer shapes alone: the query
    // heads, the attention scale and the position scheme are not stated.
    let selection = ModelFacts {
        layers: vec![
            LayerFacts::full_attention(FfnKind::Dense, 2, 8),
            LayerFacts::gated_delta(FfnKind::Dense, 64),
        ],
        vocab_size: 260,
        dtype: Some(Dtype::F32),
        hidden_size: 32,
        numerics: ModelNumerics::UNKNOWN,
    };
    let attach = |facts: &ModelFacts, extras: GeometryExtras| {
        Identity::attach(Attach {
            weights_digest: inputs.weights,
            vocabulary: &inputs.vocabulary,
            template: &inputs.template,
            model: ModelSource::Facts(facts),
            extras,
            elements: inputs.elements,
            profile: inputs.profile,
            adapter: inputs.adapter,
        })
    };
    let m = err(attach(&selection, GeometryExtras::REFERENCE_EXECUTOR));
    assert!(
        m.starts_with("core.identity:")
            && m.contains("field=geometry.layers[0].q_heads")
            && m.contains("hole=H-DISCOVER-01"),
        "{m}"
    );
    // The facts of a discovered description state them: the same attach is
    // accepted, and is the attach of the description itself.
    let from_description = attach(&inputs.model.facts(), GeometryExtras::REFERENCE_EXECUTOR)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(from_description, inputs.attach().unwrap());

    // With nothing stated about the model-level fields either, the first
    // refusal is still a named field and the same hole.
    let m = err(Identity::attach(Attach {
        weights_digest: inputs.weights,
        vocabulary: &inputs.vocabulary,
        template: &inputs.template,
        model: ModelSource::Description(&inputs.model),
        extras: GeometryExtras::UNKNOWN,
        elements: inputs.elements,
        profile: inputs.profile,
        adapter: inputs.adapter,
    }));
    assert!(
        m.contains("field=geometry.norm_eps") && m.contains("H-DISCOVER-01"),
        "{m}"
    );
}

#[test]
fn a_real_attach_is_stable_and_its_record_round_trips() {
    let dir = Dir::new("attach");
    let inputs = Inputs::new(&dir);
    let a = inputs.attach().unwrap();
    let b = inputs.attach().unwrap();
    assert_eq!(a.digest(), b.digest());
    a.check(&b).unwrap();
    let bytes = a.encode();
    assert_eq!(&bytes[..16], b"om-core-identity");
    let back = Identity::decode(&bytes, 0).unwrap();
    assert_eq!(back, a);
    assert_eq!(back.digest(), a.digest());
    // The weights digest in the record is the one om-discover computed from
    // the files, byte for byte.
    assert_eq!(a.record().parts().weights.0, inputs.weights);
    assert_eq!(a.record().parts().vocabulary.0, *inputs.vocabulary.digest());
    assert_eq!(
        a.record().parts().template.0,
        *inputs.template.source_digest()
    );
}

#[test]
fn a_stored_geometry_digest_that_is_not_the_stored_geometry_s_is_refused() {
    let dir = Dir::new("geometry-digest");
    let inputs = Inputs::new(&dir);
    let bytes = inputs.attach().unwrap().encode();
    // magic 16, version 2, weights, vocabulary, template: 96 bytes, then the
    // geometry digest.
    let at = 16 + 2 + 96;
    let mut bad = bytes.clone();
    bad[at] ^= 1;
    let m = Identity::decode(&bad, 1000).unwrap_err().to_string();
    assert!(
        m.contains("the stored geometry digest is not the digest of the stored geometry")
            && m.contains("offset=1000"),
        "{m}"
    );
    // A flipped weights byte decodes (it is a different identity), a flipped
    // geometry byte is a different geometry; neither is "the same record".
    let mut weights = bytes.clone();
    weights[18] ^= 1;
    let other = Identity::decode(&weights, 0).unwrap();
    assert_ne!(other.digest(), inputs.attach().unwrap().digest());
}

#[test]
fn another_component_is_named_by_check() {
    let dir = Dir::new("check");
    let inputs = Inputs::new(&dir);
    let base = inputs.attach().unwrap();

    type Edit = fn(&mut Inputs, &Dir);
    let cases: Vec<(&str, Edit)> = vec![
        ("weights", |i, d| i.weights = weights_digest(d, 9)),
        ("tokenizer.vocabulary", |i, _| {
            i.vocabulary = vocabulary_with(b"<y>")
        }),
        ("tokenizer.template", |i, _| {
            i.template = other_template([5; 32])
        }),
        ("geometry.hidden_size", |i, _| i.model.hidden_size = 64),
        ("geometry.vocab_size", |i, _| i.model.vocab_size = 261),
        ("element_types.kv", |i, _| {
            i.elements.kv = Fact::Known(Dtype::F16)
        }),
        ("element_types.accumulation", |i, _| {
            i.elements.accumulation = Fact::Known(Dtype::F16)
        }),
        ("numeric_profile.math_class", |i, _| {
            i.profile.math_class = MathClass::MlxLazyGraph
        }),
        ("adapter", |i, _| {
            i.adapter = om_core::ir::AdapterDigest::Present(Digest32([1; 32]))
        }),
    ];
    for (component, edit) in cases {
        let mut i = Inputs::new(&dir);
        edit(&mut i, &dir);
        let other = i.attach().unwrap();
        let e = base.check(&other).unwrap_err().to_string();
        assert!(
            e.starts_with("core.identity: another identity")
                && e.contains(&format!("component={component},")),
            "{component}: {e}"
        );
        assert_ne!(base.digest(), other.digest(), "{component}");
    }
    base.check(&inputs.attach().unwrap()).unwrap();
}

#[test]
fn a_vocabulary_the_model_cannot_embed_is_refused() {
    let dir = Dir::new("vocab-size");
    let mut inputs = Inputs::new(&dir);
    inputs.model.vocab_size = 259; // the vocabulary has 260 ids
    let m = err(inputs.attach());
    assert!(
        m.contains("vocabulary_ids=260") && m.contains("model_vocab_size=259"),
        "{m}"
    );
}

#[test]
fn not_applicable_at_model_level_is_only_for_the_reference_kernel_family() {
    let dir = Dir::new("na");
    let mut inputs = Inputs::new(&dir);
    inputs.profile.kernel_family = KernelFamily::MlxGeneric;
    inputs.profile.math_class = MathClass::MlxLazyGraph;
    let m = err(inputs.attach());
    assert!(
        m.contains("only the CPU reference executor may state"),
        "{m}"
    );
}

#[test]
fn a_page_belongs_to_the_identity_it_was_written_under() {
    let dir = Dir::new("pages");
    let inputs = Inputs::new(&dir);
    let id = inputs.attach().unwrap();
    let mut other_inputs = Inputs::new(&dir);
    other_inputs.weights = weights_digest(&dir, 5);
    let other = other_inputs.attach().unwrap();
    let bytes = [3u8; 256];

    let tag = id.tag_page(&bytes);
    let digest = id.verify_page(&tag, &bytes).unwrap();
    assert_eq!(digest, tag.digest());
    // The same bytes under another identity are another page (finding H2).
    assert_ne!(other.tag_page(&bytes).digest(), tag.digest());
    assert_eq!(other.tag_page(&bytes).content, tag.content);
    // A page tagged by another identity is refused at hydration.
    let m = other.verify_page(&tag, &bytes).unwrap_err().to_string();
    assert!(m.contains("a page belongs to another identity"), "{m}");
    // Other bytes under the right tag are refused.
    let mut flipped = bytes;
    flipped[100] ^= 1;
    let m = id.verify_page(&tag, &flipped).unwrap_err().to_string();
    assert!(
        m.contains("a page's bytes are not the bytes its tag names"),
        "{m}"
    );
    // A tag forged with the right content digest and a wrong identity
    // digest is refused.
    let forged = PageTag {
        identity: Digest32([0; 32]),
        content: tag.content,
    };
    assert!(id.verify_page(&forged, &bytes).is_err());
    // States are separate from pages: the same bytes as a snapshot do not
    // give a page digest.
    let state = id.tag_state(&bytes);
    assert_ne!(state.digest(), tag.digest());
    id.verify_state(&state, &bytes).unwrap();
    assert!(other.verify_state(&state, &bytes).is_err());
}
