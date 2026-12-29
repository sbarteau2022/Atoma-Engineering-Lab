//! The identity is computed from bytes and typed inputs; nothing accepts a
//! combined digest; a different component is named.
//!
//! Provenance: written in this repository (first added in commit 2451105,
//! 2026-12-13, "P2-37: identity record, sealed step and request receipts,
//! chained log, replay, engine binding").

mod common;

use common::*;
use om_core::ir::{
    AdapterDigest, KernelFamily, MathClass, NumericProfile, RopeScaling, WeightFormat,
};
use om_core::{Attach, GeometryExtras, Identity, ModelSource};
use om_engine_ir::fact::Fact;
use om_engine_ir::model::{
    Dtype, F32Bits, FfnKind, LayerFacts, LogitSoftcap, ModelDescription, ModelFacts, ModelNumerics,
};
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
            i.adapter = AdapterDigest::Present(Digest32([1; 32]))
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
    let state = |id: &om_core::Identity| id.tag_state_parts(Default::default(), &[&bytes]);

    // The same bytes under another identity are another page (finding H2),
    // and another snapshot.
    assert_ne!(other.tag_page(&bytes), id.tag_page(&bytes));
    assert_ne!(state(&other), state(&id));
    // States are separate from pages: the same bytes as a snapshot do not
    // give a page digest.
    assert_ne!(state(&id), id.tag_page(&bytes));
    // Nor do they as what a step added to one.
    let added = |id: &om_core::Identity| id.tag_state_update(&[&bytes]);
    assert_ne!(added(&other), added(&id));
    assert!(added(&id) != state(&id) && added(&id) != id.tag_page(&bytes));
}

/// The inputs of an attach for the MLX executor: the model states every
/// numeric fact itself and the caller states nothing.
fn mlx_inputs(dir: &Dir) -> Inputs {
    let mut inputs = Inputs::new(dir);
    inputs.profile = NumericProfile {
        kernel_family: KernelFamily::MlxGeneric,
        math_class: MathClass::MlxLazyGraph,
    };
    inputs.model.numerics = ModelNumerics {
        norm_eps: Fact::Known(F32Bits::positive(1e-6).unwrap()),
        logit_softcap: Fact::Known(LogitSoftcap::Absent),
        tied_embeddings: Fact::Known(false),
        rope_scaling: Fact::Known(RopeScaling::None),
        weights: Fact::Known(WeightFormat::Dense(Dtype::F32)),
    };
    inputs
}

fn attach_stating(inputs: &Inputs, extras: GeometryExtras) -> Identity {
    Identity::attach(Attach {
        weights_digest: inputs.weights,
        vocabulary: &inputs.vocabulary,
        template: &inputs.template,
        model: ModelSource::Description(&inputs.model),
        extras,
        elements: inputs.elements,
        profile: inputs.profile,
        adapter: inputs.adapter,
    })
    .unwrap_or_else(|e| panic!("{e}"))
}

fn mlx_refusal(identity: &Identity, model: &ModelDescription) -> String {
    identity.check_mlx(model).unwrap_err().to_string()
}

#[test]
fn the_mlx_engine_takes_the_identity_of_the_checkpoint_it_loads() {
    let dir = Dir::new("mlx-same");
    let inputs = mlx_inputs(&dir);
    attach_stating(&inputs, GeometryExtras::UNKNOWN)
        .check_mlx(&inputs.model)
        .unwrap();
}

#[test]
fn the_mlx_engine_refuses_an_identity_with_an_adapter() {
    let dir = Dir::new("mlx-adapter");
    let mut inputs = mlx_inputs(&dir);
    inputs.adapter = AdapterDigest::Present(Digest32([1; 32]));
    let m = mlx_refusal(
        &attach_stating(&inputs, GeometryExtras::UNKNOWN),
        &inputs.model,
    );
    assert!(
        m.starts_with("core.mlx: the identity names an adapter")
            && m.contains(&format!("attached={}", Digest32([1; 32])))
            && m.contains("engine=none"),
        "{m}"
    );
}

#[test]
fn the_mlx_engine_refuses_another_numeric_profile() {
    let dir = Dir::new("mlx-profile");
    let reference = Inputs::new(&dir);
    let m = mlx_refusal(&reference.attach().unwrap(), &reference.model);
    assert!(
        m.starts_with("core.mlx: the identity's numeric profile")
            && m.contains("cpu_reference")
            && m.contains("mlx_generic"),
        "{m}"
    );
    // Each half of the profile counts alone.
    let mut inputs = mlx_inputs(&dir);
    inputs.profile.kernel_family = KernelFamily::CpuReference;
    let m = mlx_refusal(
        &attach_stating(&inputs, GeometryExtras::UNKNOWN),
        &inputs.model,
    );
    assert!(m.contains("cpu_reference/mlx_lazy_graph"), "{m}");
    let mut inputs = mlx_inputs(&dir);
    inputs.profile.math_class = MathClass::PlainLoopPlatformLibm;
    let m = mlx_refusal(
        &attach_stating(&inputs, GeometryExtras::UNKNOWN),
        &inputs.model,
    );
    assert!(
        m.contains("plain_loop_platform_libm") && m.contains("mlx_lazy_graph"),
        "{m}"
    );
}

#[test]
fn the_mlx_engine_refuses_a_checkpoint_that_states_another_model_level_fact() {
    let dir = Dir::new("mlx-facts");
    let inputs = mlx_inputs(&dir);
    let identity = attach_stating(&inputs, GeometryExtras::UNKNOWN);
    type Edit = fn(&mut ModelDescription);
    let cases: [(&str, &str, &str, Edit); 9] = [
        ("norm epsilon", "0.000001", "0.00001", |m| {
            m.numerics.norm_eps = Fact::Known(F32Bits::positive(1e-5).unwrap())
        }),
        ("logit softcap", "Absent", "Tanh", |m| {
            m.numerics.logit_softcap =
                Fact::Known(LogitSoftcap::Tanh(F32Bits::positive(30.0).unwrap()))
        }),
        ("tied embeddings", "false", "true", |m| {
            m.numerics.tied_embeddings = Fact::Known(true)
        }),
        ("rope scaling", "None", "not applicable", |m| {
            m.numerics.rope_scaling = Fact::NotApplicable
        }),
        ("element type", "F32", "F16", |m| m.dtype = Some(Dtype::F16)),
        ("element type", "F32", "unknown", |m| m.dtype = None),
        // The weights digest does not cover the format: that is in config.json.
        ("weight format", "Dense(F32)", "Dense(F16)", |m| {
            m.numerics.weights = Fact::Known(WeightFormat::Dense(Dtype::F16))
        }),
        ("hidden size", "32", "64", |m| m.hidden_size = 64),
        ("vocabulary size", "260", "261", |m| m.vocab_size = 261),
    ];
    for (name, attached, found, edit) in cases {
        let mut model = inputs.model.clone();
        edit(&mut model);
        let m = mlx_refusal(&identity, &model);
        assert!(
            m.starts_with(&format!(
                "core.mlx: the checkpoint's {name} is not the identity's"
            )) && m.contains(&format!("attached={attached}"))
                && m.contains(&format!("found={found}")),
            "{name}: {m}"
        );
    }
    let mut shorter = inputs.model.clone();
    shorter.layers.pop();
    let m = mlx_refusal(&identity, &shorter);
    assert!(
        m.contains("layer count") && m.contains("attached=4") && m.contains("found=3"),
        "{m}"
    );
}

/// The caller may fill a hole, never overrule the files.
#[test]
fn a_caller_that_contradicts_the_files_is_refused_naming_both_values() {
    let dir = Dir::new("contradicts");
    let mut inputs = Inputs::new(&dir);
    inputs.model.numerics.tied_embeddings = Fact::Known(true);
    let attach = |tied| {
        Identity::attach(Attach {
            weights_digest: inputs.weights,
            vocabulary: &inputs.vocabulary,
            template: &inputs.template,
            model: ModelSource::Description(&inputs.model),
            extras: GeometryExtras {
                tied_embeddings: Fact::Known(tied),
                ..GeometryExtras::REFERENCE_EXECUTOR
            },
            elements: inputs.elements,
            profile: inputs.profile,
            adapter: inputs.adapter,
        })
    };
    attach(true).unwrap();
    let m = err(attach(false));
    assert!(
        m.contains("state different values")
            && m.contains("field=geometry.tied_embeddings, model=true, caller=false"),
        "{m}"
    );
}

/// A configuration that states no element type: the reference executor has no
/// checkpoint to state one for; MLX loads one, so there it is a hole.
#[test]
fn only_the_reference_executor_does_without_a_stated_element_type() {
    let dir = Dir::new("no-dtype");
    for (inputs, extras, hole) in [
        (Inputs::new(&dir), GeometryExtras::REFERENCE_EXECUTOR, false),
        (mlx_inputs(&dir), GeometryExtras::UNKNOWN, true),
    ] {
        let mut facts = inputs.model.facts();
        facts.dtype = None;
        let r = Identity::attach(Attach {
            weights_digest: inputs.weights,
            vocabulary: &inputs.vocabulary,
            template: &inputs.template,
            model: ModelSource::Facts(&facts),
            extras,
            elements: inputs.elements,
            profile: inputs.profile,
            adapter: inputs.adapter,
        });
        if hole {
            let m = err(r);
            assert!(m.contains("field=geometry.checkpoint_dtype"), "{m}");
        } else {
            r.unwrap();
        }
    }
}

/// The executor computes from the checkpoint, so what a caller stated where
/// the checkpoint is silent is not what it computes.
#[test]
fn the_mlx_engine_takes_no_caller_s_word_for_a_silent_checkpoint() {
    let dir = Dir::new("mlx-unknown");
    let mut inputs = mlx_inputs(&dir);
    inputs.model.numerics.norm_eps = Fact::Unknown;
    let identity = attach_stating(
        &inputs,
        GeometryExtras {
            norm_eps: Fact::Known(F32Bits::positive(0.5).unwrap()),
            ..GeometryExtras::UNKNOWN
        },
    );
    let m = mlx_refusal(&identity, &inputs.model);
    assert!(
        m.contains("norm epsilon") && m.contains("found=unknown"),
        "{m}"
    );
}
