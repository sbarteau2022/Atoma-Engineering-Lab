//! Rules that read model facts, on the facts model discovery reads from the
//! real configuration extracts in `crates/om-discover/testdata`
//! (`Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`, architecture fields only).
//!
//! AI-K1: a kernel is handed each attention layer's query heads, attention
//! scale and position scheme (`rt_layer_desc`), and the ABI has no value for
//! "unknown". A layer that does not state one is a refusal that names the
//! layer and the fact. The other new facts (epsilon, logit cap, tying, rotary
//! scaling, experts, weight format) are not handed to a kernel by ABI v3 and
//! decide nothing in AI-K1: the second test pins that, so a rule cannot start
//! reading them by accident.
//!
//! Provenance: written in this repository (first added in commit c386186,
//! 2026-12-13, "om-intel: kernel eligibility reads the facts a kernel is
//! handed").

use om_discover::from_config_json;
use om_intel::kernels::Machine;
use om_intel::{resolve, select_kernels, Operator, Purpose};
use om_ir::core::Fact;
use om_ir::model::{Dtype, ModelFacts, WeightFormat};
use om_ir::substrate::{Arch, Backend, Backends, Os, Substrate};
use om_ir::OmError;

const EXTRACTS: [(&str, &str); 5] = [
    (
        "qwen36",
        include_str!("../../om-discover/testdata/qwen3_6_moe_text_config.json"),
    ),
    (
        "nemotron",
        include_str!("../../om-discover/testdata/nemotron_h_30b_a3b.json"),
    ),
    (
        "gemma4",
        include_str!("../../om-discover/testdata/gemma4_e4b.json"),
    ),
    (
        "muse",
        include_str!("../../om-discover/testdata/muse_glimmer.json"),
    ),
    (
        "qwq",
        include_str!("../../om-discover/testdata/qwq_32b_qwen2.json"),
    ),
];

/// The cloud sandbox of §9 R-001, as the probe printed it on 2026-12-12.
fn cloud_x86() -> Substrate {
    Substrate {
        os: Os::Linux,
        arch: Arch::X86_64,
        logical_cores: 4,
        perf_cores: None,
        memory_bytes: 16_868_585_472,
        page_bytes: 4_096,
        backends: Backends::of(&[Backend::Reference]),
        cpu_name: Some("Intel(R) Xeon(R) Processor @ 2.30GHz".into()),
    }
}

fn on(substrate: &Substrate) -> Machine<'_> {
    Machine {
        substrate,
        accelerator: None,
    }
}

fn facts_of(json: &str) -> ModelFacts {
    from_config_json(json)
        .unwrap_or_else(|e| panic!("{e}"))
        .facts()
}

fn refusal(r: Result<impl std::fmt::Debug, OmError>) -> String {
    match r {
        Err(OmError::Refused(text)) => text,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn every_real_architecture_states_what_a_kernel_is_handed_and_is_eligible() {
    for (name, json) in EXTRACTS {
        let facts = facts_of(json);
        let attention = facts
            .layers
            .iter()
            .filter(|l| l.kind.is_attention())
            .count();
        assert!(attention > 0, "{name}");
        select_kernels(&on(&cloud_x86()), &Ok(None), &facts, Purpose::Verify)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

#[test]
fn an_attention_layer_that_leaves_one_of_the_three_open_is_refused_naming_layer_and_fact() {
    for (name, json) in EXTRACTS {
        let base = facts_of(json);
        let first = base
            .layers
            .iter()
            .position(|l| l.kind.is_attention())
            .unwrap();
        let last = base
            .layers
            .iter()
            .rposition(|l| l.kind.is_attention())
            .unwrap();
        for layer in [first, last] {
            for fact in ["query heads", "attention scale", "position scheme"] {
                let mut facts = base.clone();
                match fact {
                    "query heads" => facts.layers[layer].q_heads = Fact::Unknown,
                    "attention scale" => facts.layers[layer].attn_scale = Fact::Unknown,
                    _ => facts.layers[layer].position = Fact::Unknown,
                }
                let text = refusal(select_kernels(
                    &on(&cloud_x86()),
                    &Ok(None),
                    &facts,
                    Purpose::Verify,
                ));
                assert_eq!(
                    text,
                    format!(
                        "intel.kernels: no oracle kernel set is eligible (reference-oracle: \
                         layer {layer} does not state its {fact}, which the kernel is handed \
                         and the ABI cannot leave open (H-DISCOVER-01))"
                    ),
                    "{name}"
                );
                // The whole resolution stops there, before any memory is sized.
                let op = Operator {
                    purpose: Purpose::Verify,
                    context_tokens: 4096,
                    device_budget_bytes: Some(8 << 30),
                    working_reserve_bytes: Some(1 << 30),
                    weights_bytes: None,
                    max_running: None,
                    checkpoint_stride: None,
                    states_outside_pool: 0,
                };
                assert_eq!(
                    refusal(resolve(&on(&cloud_x86()), &Ok(None), &facts, &op)),
                    text,
                    "{name}"
                );
            }
        }
    }
}

#[test]
fn the_first_open_layer_is_the_one_named_and_a_layer_without_attention_is_never_asked() {
    // Qwen3.6: layers 3, 7, 11, ... are global attention, the rest gated-delta
    // (no query heads, scale or position at all).
    let mut facts = facts_of(EXTRACTS[0].1);
    assert!(facts.layers[0].q_heads.is_not_applicable());
    facts.layers[11].q_heads = Fact::Unknown;
    facts.layers[7].attn_scale = Fact::Unknown;
    let text = refusal(select_kernels(
        &on(&cloud_x86()),
        &Ok(None),
        &facts,
        Purpose::Verify,
    ));
    assert!(
        text.contains("layer 7 does not state its attention scale"),
        "{text}"
    );
}

#[test]
fn facts_a_kernel_is_not_handed_decide_nothing_in_kernel_eligibility() {
    for (name, json) in EXTRACTS {
        let mut facts = facts_of(json);
        facts.numerics.norm_eps = Fact::Unknown;
        facts.numerics.logit_softcap = Fact::Unknown;
        facts.numerics.tied_embeddings = Fact::Unknown;
        facts.numerics.rope_scaling = Fact::Unknown;
        facts.numerics.weights = Fact::Unknown;
        for l in &mut facts.layers {
            if !l.experts.is_not_applicable() {
                l.experts = Fact::Unknown;
            }
        }
        let a = select_kernels(&on(&cloud_x86()), &Ok(None), &facts, Purpose::Verify)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        // Stating them changes nothing either.
        facts.numerics.weights = Fact::Known(WeightFormat::Dense(Dtype::Bf16));
        assert_eq!(
            select_kernels(&on(&cloud_x86()), &Ok(None), &facts, Purpose::Verify).unwrap(),
            a,
            "{name}"
        );
    }
}

#[test]
fn a_fact_marked_not_applicable_on_an_attention_layer_is_not_a_stated_fact() {
    // Validation refuses such a layer; the selection does not rely on it.
    let mut facts = facts_of(EXTRACTS[4].1);
    facts.layers[0].q_heads = Fact::NotApplicable;
    let text = refusal(select_kernels(
        &on(&cloud_x86()),
        &Ok(None),
        &facts,
        Purpose::Verify,
    ));
    assert!(
        text.contains("layer 0 does not state its query heads"),
        "{text}"
    );
}
