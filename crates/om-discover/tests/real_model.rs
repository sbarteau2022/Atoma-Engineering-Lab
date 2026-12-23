//! An identity built from a model folder's own files: the real Qwen3.6
//! configuration extract, a weight file's header, and (where the files are
//! on the machine) the real Qwen3.5 tokenizer folder.
//!
//! What is real and what is not, since it decides what these tests prove:
//!
//! - the configuration is the real extract in `testdata/`; it is
//!   architecture fields only (no `rms_norm_eps`, `tie_word_embeddings` or
//!   `final_logit_softcapping`), so those three come from the family's named
//!   rules;
//! - the tokenizer is the real Qwen3.5-0.8B folder when `OM_TOKENIZER_DIR`
//!   names it (tests marked ignored), else the small byte-level vocabulary of
//!   `common`;
//! - **no real weight file is available here**. Where a test needs one it
//!   writes a few hundred bytes in the safetensors layout with the names,
//!   element types and shapes `mlx-lm` writes for an affine-quantized
//!   module. That is a case of the format, not a checkpoint; the
//!   weights digest it gives is the digest of those bytes.
//!
//! The ignored tests need `OM_TOKENIZER_DIR` (a folder holding
//! `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja`, branch
//! `fixtures/qwen35-tokenizer`) and are run with `--include-ignored`.
//!
//! Provenance: written in this repository (first added in commit 5235e16,
//! 2026-12-13, "Carry numeric, geometry and element-type facts from real
//! files into the model identity", as `crates/om-core/tests/real_model.rs`;
//! moved to this crate by packet K-8 so that `om-core` holds no `serde_json`).

// The fixtures are the ones `om-core`'s own tests use; this file is here
// because it builds JSON, which only an edge crate may (ONE_MIND.md §3.2).
#[path = "../../om-core/tests/common/mod.rs"]
mod common;

use common::Dir;
use om_core::ir::{
    AdapterDigest, ElementTypes, KernelFamily, KernelTypes, MathClass, NumericProfile,
};
use om_core::{Attach, GeometryExtras, Identity, ModelSource};
use om_discover::{discover, Checkpoint};
use om_engine_ir::fact::Fact;
use om_engine_ir::model::{Dtype, F32Bits, LogitSoftcap, WeightFormat};
use om_ir::text::{Template, Vocabulary};
use om_ir::OmError;
use serde_json::{json, Map, Value};
use std::fs;
use std::path::PathBuf;

const QWEN36: &str = include_str!("../testdata/qwen3_6_moe_text_config.json");
const GEMMA4: &str = include_str!("../testdata/gemma4_e4b.json");
const MUSE: &str = include_str!("../testdata/muse_glimmer.json");

/// A real kernel family: the executor computes and stores what these say,
/// and `NotApplicable` is not accepted for any model-level fact under it.
const PROFILE: NumericProfile = NumericProfile {
    kernel_family: KernelFamily::MlxGeneric,
    math_class: MathClass::MlxLazyGraph,
};

const KERNELS: KernelTypes = KernelTypes {
    store: Dtype::Bf16,
    activation: Dtype::Bf16,
    accumulation: Dtype::F32,
};

/// The weight format the hand-written header below states.
const QUANTIZED: WeightFormat = WeightFormat::Affine {
    bits: 4,
    group_size: 64,
    scale: Dtype::Bf16,
    bias: Dtype::Bf16,
};

fn edited(json: &str, path: &str, value: Option<Value>) -> String {
    let mut v: Value = serde_json::from_str(json).unwrap();
    let parts: Vec<&str> = path.split('.').collect();
    let mut cur = &mut v;
    for p in &parts[..parts.len() - 1] {
        cur = cur.get_mut(*p).unwrap();
    }
    let last = parts[parts.len() - 1];
    match value {
        None => {
            cur.as_object_mut().unwrap().remove(last);
        }
        Some(x) => {
            cur.as_object_mut().unwrap().insert(last.to_string(), x);
        }
    }
    v.to_string()
}

/// A checkpoint folder: `config.json`, and optionally one weight file of
/// quantized tensors in the safetensors layout (see the module text).
fn folder(dir: &Dir, config: &str, quantized_weights: bool) -> PathBuf {
    fs::write(dir.file("config.json"), config).unwrap();
    if quantized_weights {
        let tensors: [(&str, &str, [u64; 2]); 3] = [
            ("language_model.model.embed_tokens.weight", "U32", [4, 8]),
            ("language_model.model.embed_tokens.scales", "BF16", [4, 1]),
            ("language_model.model.embed_tokens.biases", "BF16", [4, 1]),
        ];
        let mut header = Map::new();
        let mut at = 0u64;
        for (name, dtype, shape) in tensors {
            let elem = if dtype == "U32" { 4 } else { 2 };
            let bytes = shape.iter().product::<u64>() * elem;
            header.insert(
                name.to_string(),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [at, at + bytes]}),
            );
            at += bytes;
        }
        let text = Value::Object(header).to_string();
        let mut file = (text.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(text.as_bytes());
        file.resize(file.len() + at as usize, 0x5a);
        fs::write(dir.file("model.safetensors"), file).unwrap();
    }
    dir.0.clone()
}

fn quantized(config: &str) -> String {
    edited(
        config,
        "quantization",
        Some(json!({"group_size": 64, "bits": 4})),
    )
}

struct Tokenizer {
    vocabulary: Vocabulary,
    template: Template,
}

fn small_vocabulary_tokenizer() -> Tokenizer {
    Tokenizer {
        vocabulary: common::vocabulary(),
        template: common::template(),
    }
}

fn real_tokenizer() -> Tokenizer {
    let dir = std::env::var_os("OM_TOKENIZER_DIR")
        .map(PathBuf::from)
        .expect(
            "OM_TOKENIZER_DIR is not set: point it at a folder holding tokenizer.json, \
         tokenizer_config.json and chat_template.jinja of Qwen3.5-0.8B",
        );
    Tokenizer {
        vocabulary: om_discover::vocabulary(&dir).unwrap_or_else(|e| panic!("{e}")),
        template: om_discover::template(&dir).unwrap_or_else(|e| panic!("{e}")),
    }
}

/// Attach what discovery read, the way a caller with no statement of its own
/// does: the facts are the model's, the element types are the kernel set's.
fn attach(
    ck: &Checkpoint,
    tok: &Tokenizer,
    weights_digest: [u8; 32],
    extras: GeometryExtras,
    elements: Option<ElementTypes>,
) -> Result<Identity, OmError> {
    let facts = ck.description.facts();
    Identity::attach(Attach {
        weights_digest,
        vocabulary: &tok.vocabulary,
        template: &tok.template,
        model: ModelSource::Description(&ck.description),
        extras,
        elements: elements.unwrap_or_else(|| ElementTypes::for_model(&facts, KERNELS)),
        profile: PROFILE,
        adapter: AdapterDigest::NONE,
    })
}

fn refusal(r: Result<Identity, OmError>) -> String {
    match r {
        Ok(_) => panic!("accepted"),
        Err(e) => e.to_string(),
    }
}

// ---------------------------------------------------------------------------
// Without a weight file.
// ---------------------------------------------------------------------------

fn without_weights(tok: &Tokenizer, name: &str) {
    let dir = Dir::new(name);
    let ck = discover(&folder(&dir, &quantized(QWEN36), false)).unwrap();
    assert!(ck.shards.is_empty());
    // The digest of weights that are not there cannot be computed; this
    // value stands in for it, and no check reads it before the refusal below.
    let stand_in = [0u8; 32];

    let text = refusal(attach(&ck, tok, stand_in, GeometryExtras::UNKNOWN, None));
    // Exactly one fact is missing, and it is the weight format: the first
    // refusal names it, with the hole and what would supply it.
    assert!(
        text.starts_with("core.identity:")
            && text.contains("field=element_types.weights")
            && text.contains("hole=H-DISCOVER-01")
            && text.contains(
                "supplied_by=config.json quantization and the weight files' tensor headers"
            ),
        "{text}"
    );

    // "Exactly": stating that one fact is the whole difference between this
    // refusal and an identity. Nothing else was unknown.
    let facts = ck.description.facts();
    let mut elements = ElementTypes::for_model(&facts, KERNELS);
    assert_eq!(elements.weights, Fact::Unknown);
    elements.weights = Fact::Known(QUANTIZED);
    let identity = attach(&ck, tok, stand_in, GeometryExtras::UNKNOWN, Some(elements))
        .unwrap_or_else(|e| panic!("{e}"));
    let g = &identity.record().parts().geometry;
    assert_eq!(g.hidden_size, Fact::Known(2_048));
    // The caller's statement of the weight format is a statement in the open:
    // it is in the record as stated.
    assert_eq!(
        identity.record().parts().elements.weights,
        Fact::Known(QUANTIZED)
    );
}

#[test]
fn a_real_config_without_weights_is_refused_naming_exactly_the_weight_format() {
    without_weights(
        &small_vocabulary_tokenizer(),
        "no-weights-small-vocabulary-tokenizer",
    );
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn the_real_tokenizer_and_a_real_config_without_weights_are_refused_naming_exactly_the_weight_format(
) {
    without_weights(&real_tokenizer(), "no-weights-real-tokenizer");
}

// ---------------------------------------------------------------------------
// With a weight file's header.
// ---------------------------------------------------------------------------

fn with_weights(tok: &Tokenizer, name: &str) {
    let dir = Dir::new(name);
    let ck = discover(&folder(&dir, &quantized(QWEN36), true)).unwrap();
    assert_eq!(ck.description.numerics.weights, Fact::Known(QUANTIZED));
    let weights = ck.weights_digest().unwrap();

    let identity =
        attach(&ck, tok, weights, GeometryExtras::UNKNOWN, None).unwrap_or_else(|e| panic!("{e}"));
    let p = identity.record().parts();
    assert_eq!(p.weights.0, weights);
    assert_eq!(p.elements.weights, Fact::Known(QUANTIZED));
    // Every geometry field is stated: no `NotApplicable` at model level under
    // a real kernel family, and the facts are the files' and the rules'.
    let g = &p.geometry;
    assert_eq!(g.norm_eps, Fact::Known(0x3586_37bd)); // family rule, 1e-6
    assert_eq!(g.logit_softcap, Fact::Known(LogitSoftcap::Absent));
    assert_eq!(g.tied_embeddings, Fact::Known(true)); // headers: no lm_head.weight
    assert_eq!(g.layers.len(), 40);
    // The record round-trips through its canonical bytes.
    let back = Identity::decode(&identity.encode(), 0).unwrap();
    assert_eq!(back, identity);
    // And a second attach of the same files is the same identity.
    let again = attach(&ck, tok, weights, GeometryExtras::UNKNOWN, None).unwrap();
    assert_eq!(again.digest(), identity.digest());
}

#[test]
fn a_real_config_and_a_quantized_header_attach_end_to_end() {
    with_weights(
        &small_vocabulary_tokenizer(),
        "weights-small-vocabulary-tokenizer",
    );
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn the_real_tokenizer_and_a_real_config_and_a_quantized_header_attach_end_to_end() {
    with_weights(&real_tokenizer(), "weights-real-tokenizer");
}

// ---------------------------------------------------------------------------
// One fact changed, one field named.
// ---------------------------------------------------------------------------

fn identity_of(config: &str, name: &str, tok: &Tokenizer) -> Identity {
    let dir = Dir::new(name);
    let ck = discover(&folder(&dir, config, false)).unwrap_or_else(|e| panic!("{e}"));
    let mut elements = ElementTypes::for_model(&ck.description.facts(), KERNELS);
    // The weight format is not what these cases vary: it is stated, equally
    // in each, by the caller.
    elements.weights = Fact::Known(QUANTIZED);
    attach(&ck, tok, [7u8; 32], GeometryExtras::UNKNOWN, Some(elements))
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

#[test]
fn two_configs_that_differ_in_one_fact_have_different_geometry_digests_and_diff_names_the_field() {
    let tok = small_vocabulary_tokenizer();
    // (name, base config, key path, new value, the component diff names)
    let cases: Vec<(&str, &str, &str, Option<Value>, &str)> = vec![
        (
            "eps",
            QWEN36,
            "text_config.rms_norm_eps",
            Some(json!(1e-5)),
            "geometry.norm_eps",
        ),
        (
            "tie",
            QWEN36,
            "text_config.tie_word_embeddings",
            Some(json!(true)),
            "geometry.tied_embeddings",
        ),
        (
            "experts-per-token",
            QWEN36,
            "text_config.num_experts_per_tok",
            Some(json!(4)),
            "geometry.layers[0].experts",
        ),
        (
            "expert-count",
            QWEN36,
            "text_config.num_experts",
            Some(json!(128)),
            "geometry.layers[0].experts",
        ),
        (
            "hidden",
            QWEN36,
            "text_config.hidden_size",
            Some(json!(2_064)),
            "geometry.hidden_size",
        ),
        (
            "rope-base",
            QWEN36,
            "text_config.rope_parameters.rope_theta",
            Some(json!(5_000_000.0)),
            "geometry.layers[3].position",
        ),
        (
            "rope-type",
            QWEN36,
            "text_config.rope_parameters.type",
            Some(json!("mrope")),
            "geometry.layers[3].position",
        ),
        (
            "q-heads",
            QWEN36,
            "text_config.num_attention_heads",
            Some(json!(32)),
            "geometry.layers[3].q_heads",
        ),
        (
            "gemma-fraction",
            GEMMA4,
            "text_config.rope_parameters.full_attention.partial_rotary_factor",
            Some(json!(0.5)),
            "geometry.layers[5].position",
        ),
        (
            "gemma-rope-kind",
            GEMMA4,
            "text_config.rope_parameters.full_attention.rope_type",
            Some(json!("default")),
            "geometry.layers[5].position",
        ),
        (
            "softcap",
            MUSE,
            "final_logit_softcapping",
            Some(json!(30.0)),
            "geometry.logit_softcap",
        ),
        (
            "softcap-stated-as-the-rule",
            MUSE,
            "final_logit_softcapping",
            Some(json!(20.0)),
            "",
        ),
    ];
    for (name, config, path, value, want) in cases {
        // The Muse extract states no element type at all, and an identity
        // refuses that by name (`geometry.checkpoint_dtype`, see
        // `a_configuration_that_states_no_element_type_is_refused_by_name`);
        // here it is stated, equally in both, so that the field varied is
        // the only difference.
        let config = &edited(config, "torch_dtype", Some(json!("bfloat16")));
        let base = identity_of(config, &format!("base-{name}"), &tok);
        let other = identity_of(&edited(config, path, value), &format!("var-{name}"), &tok);
        if want.is_empty() {
            // The same number stated where the rule would give it: the same
            // record. (What differs is only a convention note in the
            // description, which no record carries.)
            assert_eq!(base.digest(), other.digest(), "{name}");
            continue;
        }
        assert_ne!(base.digest(), other.digest(), "{name}: identity digest");
        assert_ne!(
            base.record().parts().geometry_digest,
            other.record().parts().geometry_digest,
            "{name}: geometry digest"
        );
        assert_eq!(
            base.record().diff(other.record()).map(|c| c.to_string()),
            Some(want.to_string()),
            "{name}"
        );
        let text = base.check(&other).unwrap_err().to_string();
        assert!(
            text.contains(&format!("component={want}")),
            "{name}: {text}"
        );
    }
}

#[test]
fn two_spellings_of_one_epsilon_are_one_identity() {
    let tok = small_vocabulary_tokenizer();
    let with = |text: &str| {
        let doc = edited(QWEN36, "text_config.rms_norm_eps", Some(json!("__eps__")));
        identity_of(&doc.replace("\"__eps__\"", text), "spelling", &tok)
    };
    let a = with("1e-6");
    for text in ["0.000001", "1.0E-06", "10e-7"] {
        assert_eq!(with(text).digest(), a.digest(), "{text}");
    }
    assert_ne!(with("1.1e-6").digest(), a.digest());
}

// ---------------------------------------------------------------------------
// The caller's statement beside the model's.
// ---------------------------------------------------------------------------

#[test]
fn a_caller_statement_fills_a_hole_agrees_with_a_fact_or_is_refused() {
    let tok = small_vocabulary_tokenizer();
    let dir = Dir::new("extras");
    // An unlisted family: no rule, so the epsilon is a hole the files leave.
    let config = edited(
        QWEN36,
        "text_config.model_type",
        Some(json!("foo_moe_text")),
    );
    let config = edited(&config, "model_type", Some(json!("foo_moe")));
    let ck = discover(&folder(&dir, &quantized(&config), true)).unwrap();
    assert_eq!(ck.description.numerics.norm_eps, Fact::Unknown);
    let weights = ck.weights_digest().unwrap();

    // Nothing stated: refused, naming the field and the file key.
    let text = refusal(attach(&ck, &tok, weights, GeometryExtras::UNKNOWN, None));
    assert!(
        text.contains("field=geometry.norm_eps")
            && text.contains("supplied_by=config.json rms_norm_eps"),
        "{text}"
    );

    // A caller that states it fills the hole, in the open.
    let eps = Fact::Known(F32Bits::from_bits(0x3586_37bd));
    let stated = GeometryExtras {
        norm_eps: eps,
        logit_softcap: Fact::Known(LogitSoftcap::Absent),
        tied_embeddings: Fact::Unknown, // from the headers: no lm_head.weight
        rope_scaling: Fact::Unknown,
    };
    let id = attach(&ck, &tok, weights, stated, None).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        id.record().parts().geometry.norm_eps,
        Fact::Known(0x3586_37bd)
    );

    // Over a fact the files state, the same value agrees...
    let dir2 = Dir::new("extras2");
    let ck2 = discover(&folder(&dir2, &quantized(QWEN36), true)).unwrap();
    let w2 = ck2.weights_digest().unwrap();
    let same = GeometryExtras {
        norm_eps: eps,
        ..GeometryExtras::UNKNOWN
    };
    attach(&ck2, &tok, w2, same, None).unwrap();
    // ...and another value is refused, naming both.
    let other = GeometryExtras {
        norm_eps: Fact::Known(F32Bits::from_bits(0x3727_c5ac)),
        ..GeometryExtras::UNKNOWN
    };
    let text = refusal(attach(&ck2, &tok, w2, other, None));
    assert!(
        text.contains("the caller and the model's files state different values")
            && text.contains("field=geometry.norm_eps")
            && text.contains("model=0.000001 (bits 0x358637bd)")
            && text.contains("caller=0.00001 (bits 0x3727c5ac)"),
        "{text}"
    );

    // `NotApplicable` is the reference executor's; a real kernel family
    // refuses it.
    let reference = GeometryExtras::REFERENCE_EXECUTOR;
    let text = refusal(attach(&ck2, &tok, w2, reference, None));
    assert!(text.contains("geometry.norm_eps"), "{text}");
}

#[test]
fn a_configuration_that_states_no_element_type_is_refused_by_name() {
    let tok = small_vocabulary_tokenizer();
    let dir = Dir::new("muse-dtype");
    let ck = discover(&folder(&dir, MUSE, false)).unwrap();
    assert_eq!(ck.description.dtype, None);
    let mut elements = ElementTypes::for_model(&ck.description.facts(), KERNELS);
    elements.weights = Fact::Known(QUANTIZED);
    let text = refusal(attach(
        &ck,
        &tok,
        [7u8; 32],
        GeometryExtras::UNKNOWN,
        Some(elements),
    ));
    assert!(
        text.contains("field=geometry.checkpoint_dtype")
            && text.contains("supplied_by=config.json torch_dtype or dtype"),
        "{text}"
    );
}
