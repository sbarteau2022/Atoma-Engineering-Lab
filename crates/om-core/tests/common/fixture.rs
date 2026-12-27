//! The checkpoint fixture om-core, om-drive and om-discover's tests share:
//! a tiny checkpoint directory on disk (a real `config.json` and a real
//! safetensors file, read back by `om_discover`), a small byte-level
//! vocabulary, the template the build knows, the `hgdn_dense` model
//! description of `native/rt/tests/rt_step_driver.h` the reference executor
//! is driven with, and the inputs of an attach. The reference executor is a
//! stand-in: nothing here is a trained model. Each crate's
//! `tests/common/mod.rs` includes this file and adds its own fixtures.
//!
//! Provenance: written in this repository (first added in commit 2451105,
//! 2026-12-13; one copy each in om-core and om-drive until 2026-12-27).
#![allow(dead_code)]

use om_core::ir::{
    AdapterDigest, ElementTypes, KernelFamily, MathClass, NumericProfile, WeightFormat,
};
use om_core::{Attach, GeometryExtras, Identity, ModelSource};
use om_engine_ir::fact::Fact;
use om_engine_ir::model::{
    Attention, Dtype, FamilyStatus, FfnKind, LayerDescription, Mixer, ModelDescription,
    ModelNumerics, Origin, Position, RopeKind, RopeLayout, RopeOrigin, RotaryPairs, Span,
};
use om_ir::text::{
    AddedToken, Merge, ModelKind, NormalizerStep, PreTokenizerStep, SplitPattern, Template,
    TemplateParts, Vocabulary, VocabularyParts,
};
use std::fs;
use std::path::PathBuf;

const CONFIG: &str = include_str!("../../../om-discover/testdata/qwen3_6_moe_text_config.json");

/// A directory under cargo's scratch space, removed when dropped.
pub struct Dir(pub PathBuf);

impl Dir {
    pub fn new(name: &str) -> Dir {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let path = option_env!("CARGO_TARGET_TMPDIR")
            // Unset for a crate's unit tests (om-drive's `src/writer.rs`).
            .map_or_else(std::env::temp_dir, PathBuf::from)
            .join(format!(
                "{}-{name}-{}-{n}",
                env!("CARGO_PKG_NAME"),
                std::process::id()
            ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Dir(path)
    }

    pub fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// One safetensors file with a single F32 tensor of `data`.
fn safetensors(name: &str, data: &[u8]) -> Vec<u8> {
    let header = format!(
        "{{\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[0,{}]}}}}",
        data.len() / 4,
        data.len()
    );
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(data);
    out
}

/// The weights digest `om_discover` computes for a checkpoint directory
/// holding a real `config.json` and one safetensors file whose only tensor
/// holds `seed` as its bytes.
pub fn weights_digest(dir: &Dir, seed: u8) -> [u8; 32] {
    fs::write(dir.file("config.json"), CONFIG).unwrap();
    let data: Vec<u8> = (0..16u8)
        .map(|i| i.wrapping_mul(7).wrapping_add(seed))
        .collect();
    fs::write(
        dir.file("model.safetensors"),
        safetensors("w.weight", &data),
    )
    .unwrap();
    om_discover::discover(&dir.0)
        .unwrap()
        .weights_digest()
        .unwrap()
}

/// Byte-level vocabulary: every byte is a piece, "ab" 256, "abc" 257, "aa"
/// 258, and "<x>" is the special token 259.
pub fn vocabulary() -> Vocabulary {
    vocabulary_with(b"<x>")
}

/// The same vocabulary with another content for the added token.
pub fn vocabulary_with(added: &[u8]) -> Vocabulary {
    let mut piece_bytes: Vec<u8> = (0..=255u8).collect();
    let mut piece_ends: Vec<u32> = (1..=256).collect();
    for piece in [&b"ab"[..], b"abc", b"aa"] {
        piece_bytes.extend_from_slice(piece);
        piece_ends.push(piece_bytes.len() as u32);
    }
    let (a, b, c) = (u32::from(b'a'), u32::from(b'b'), u32::from(b'c'));
    let parts = VocabularyParts {
        piece_bytes,
        piece_ends,
        merges: vec![
            Merge {
                first: a,
                second: b,
                merged: 256,
            },
            Merge {
                first: 256,
                second: c,
                merged: 257,
            },
            Merge {
                first: a,
                second: a,
                merged: 258,
            },
        ],
        normalizer: vec![NormalizerStep::Nfc],
        pre_tokenizer: vec![
            PreTokenizerStep::SplitIsolated(SplitPattern::ContractionWordDigitPunctSpace),
            PreTokenizerStep::ByteLevel,
        ],
        model: ModelKind::BytePairOverBytes,
        added: vec![AddedToken {
            id: 259,
            content: added.to_vec(),
            special: true,
        }],
        bos: None,
        eos: Some(259),
        pad: None,
    };
    let digest = om_discover::vocab_digest(&parts);
    Vocabulary::new(parts, digest).unwrap()
}

/// The template this build knows (a real chat template's typed form).
pub fn template() -> Template {
    om_discover::template_for_digest(&om_discover::QWEN35_CHAT_TEMPLATE_SHA256).unwrap()
}

/// The same layouts under another source digest: a different template.
pub fn other_template(digest: [u8; 32]) -> Template {
    let t = template();
    Template::new(TemplateParts {
        source_digest: digest,
        system: t.system().clone(),
        user: t.user().clone(),
        assistant: t.assistant().clone(),
        assistant_after_query: t.assistant_after_query().clone(),
        generation_prompt: t.generation_prompt().clone(),
        reasoning_open: t.reasoning_open().to_string(),
        reasoning_close: t.reasoning_close().to_string(),
        response_open: t.response_open().to_string(),
        response_close: t.response_close().to_string(),
        tools: t.tools().cloned(),
    })
    .unwrap()
}

pub fn attention() -> LayerDescription {
    LayerDescription {
        mixer: Mixer::Attention(Attention {
            span: Span::Global,
            q_heads: 4,
            kv_heads: 2,
            head_dim: 8,
            scale: 1.0 / (8.0f32).sqrt(),
            position: Position::Rope {
                kind: RopeKind::Default,
                fraction: 1.0,
                pairs: RotaryPairs {
                    dims: 8,
                    freq_dims: 8,
                    layout: RopeLayout::Interleaved,
                },
                theta: 10000.0,
                origin: RopeOrigin {
                    scheme: Origin::Stated,
                    fraction: Origin::Stated,
                },
            },
            kv_source: None,
        }),
        ffn: FfnKind::Dense,
    }
}

/// Dense attention with a gated-delta recurrence in the middle: the
/// `hgdn_dense` shape of `rt_step_driver.h`, vocabulary 260.
pub fn model() -> ModelDescription {
    ModelDescription {
        layers: vec![
            attention(),
            attention(),
            LayerDescription {
                mixer: Mixer::GatedDelta { state_elems: 64 },
                ffn: FfnKind::Dense,
            },
            attention(),
        ],
        hidden_size: 32,
        vocab_size: 260,
        dtype: Some(Dtype::F32),
        family: FamilyStatus::Unlisted,
        conventions: vec![],
        tppe: None,
        injections: vec![],
        feature_levels: 0,
        // The reference executor's numbers are hashes: it states none of the
        // checkpoint's numeric facts (`GeometryExtras::REFERENCE_EXECUTOR`).
        numerics: ModelNumerics::UNKNOWN,
        experts: Fact::NotApplicable,
    }
}

pub fn elements() -> ElementTypes {
    ElementTypes {
        kv: Fact::Known(Dtype::F32),
        state: Fact::Known(Dtype::F32),
        activation: Fact::Known(Dtype::F32),
        accumulation: Fact::Known(Dtype::F32),
        weights: Fact::Known(WeightFormat::Dense(Dtype::F32)),
    }
}

pub const REFERENCE_PROFILE: NumericProfile = NumericProfile {
    kernel_family: KernelFamily::CpuReference,
    math_class: MathClass::PlainLoopPlatformLibm,
};

/// Everything an attach reads, owned.
pub struct Inputs {
    pub weights: [u8; 32],
    pub vocabulary: Vocabulary,
    pub template: Template,
    pub model: ModelDescription,
    pub elements: ElementTypes,
    pub profile: NumericProfile,
    pub adapter: AdapterDigest,
}

impl Inputs {
    pub fn new(dir: &Dir) -> Inputs {
        Inputs {
            weights: weights_digest(dir, 1),
            vocabulary: vocabulary(),
            template: template(),
            model: model(),
            elements: elements(),
            profile: REFERENCE_PROFILE,
            adapter: AdapterDigest::NONE,
        }
    }

    pub fn attach(&self) -> Result<Identity, om_ir::OmError> {
        Identity::attach(Attach {
            weights_digest: self.weights,
            vocabulary: &self.vocabulary,
            template: &self.template,
            model: ModelSource::Description(&self.model),
            extras: GeometryExtras::REFERENCE_EXECUTOR,
            elements: self.elements,
            profile: self.profile,
            adapter: self.adapter,
        })
    }
}
