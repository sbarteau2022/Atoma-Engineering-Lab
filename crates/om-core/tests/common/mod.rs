//! Fixtures shared by the integration tests: a tiny checkpoint directory on
//! disk (a real `config.json` and a real safetensors file, read back by
//! `om_discover`), a small byte-level vocabulary, the template the build
//! knows, and the model description of the shape the reference executor is
//! driven with (`native/rt/tests/rt_step_driver.h`, `hgdn_dense`).
//!
//! Provenance: written in this repository (first added in commit 2451105,
//! 2026-12-13, "P2-37: identity record, sealed step and request receipts,
//! chained log, replay, engine binding").
#![allow(dead_code)]

use om_core::{Attach, GeometryExtras, Identity, ModelSource, RequestClose, StepDraft};
use om_ir::core::{
    AdapterDigest, BandId, ElementTypes, Fact, KernelFamily, Launch, MathClass, NotReportedReason,
    NumericProfile, OperationId, PageRef, Phase, Reported, RowOutput, StepMeasured, VariantId,
    WeightFormat,
};
use om_ir::harness::Digest32;
use om_ir::model::{
    Attention, Dtype, FamilyStatus, FfnKind, LayerDescription, Mixer, ModelDescription,
    ModelNumerics, Origin, Position, RopeKind, RopeLayout, RopeOrigin, RotaryPairs, Span,
};
use om_ir::text::{
    AddedToken, Merge, ModelKind, NormalizerStep, PreTokenizerStep, SplitPattern, Template,
    TemplateParts, Vocabulary, VocabularyParts,
};
use std::fs;
use std::path::{Path, PathBuf};

const CONFIG: &str = include_str!("../../../om-discover/testdata/qwen3_6_moe_text_config.json");

/// A directory under cargo's scratch space, removed when dropped.
pub struct Dir(pub PathBuf);

impl Dir {
    pub fn new(name: &str) -> Dir {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("om-core-{name}-{}-{n}", std::process::id()));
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

fn attention() -> LayerDescription {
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
                    theta: Origin::Stated,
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

// ------------------------------------------------- plain-data step fixtures

pub fn launch(bytes_read: u64) -> Launch {
    Launch {
        operation: OperationId(1),
        variant: VariantId(2),
        layer: 3,
        rows: 1,
        bytes_read,
        bytes_written: 8,
    }
}

/// A decode step whose every counter is reported. The values are plain
/// data for exercising the log's rules; they claim nothing about an engine.
pub fn draft(position_start: u32, token: u32, out: u32) -> StepDraft {
    StepDraft {
        phase: Phase::Decode,
        position_start,
        input_tokens: vec![token],
        outputs: vec![RowOutput::Token(out)],
        plan_id: u64::from(position_start) + 1,
        engine_receipt: Digest32([position_start as u8 + 1; 32]),
        band: Reported::Value(BandId(1)),
        launches: Reported::Value(vec![launch(100), launch(28)]),
        weight_bytes_read: Reported::Value(128),
        pages_read: vec![PageRef {
            id: 1,
            digest: Digest32([7; 32]),
        }],
        pages_appended: vec![PageRef {
            id: 2,
            digest: Digest32([8; 32]),
        }],
        state_after: Reported::Value(Some(Digest32([9; 32]))),
        logits: Reported::Value(Digest32([10; 32])),
        store_calls: Reported::Value(0),
        compiles: Reported::Value(0),
        graph_builds: Reported::Value(0),
        refusal: None,
    }
}

pub fn measured(wall: u64) -> StepMeasured {
    StepMeasured {
        wall_ns: wall,
        encode_ns: wall / 2,
        gpu_ns: Reported::Value(wall / 3),
        launch_times: Reported::Value(vec![
            om_ir::core::LaunchTime {
                gpu_ns: 1,
                encode_ns: 2,
            },
            om_ir::core::LaunchTime {
                gpu_ns: 3,
                encode_ns: 4,
            },
        ]),
    }
}

pub fn close(stop: om_ir::core::StopReason) -> RequestClose {
    RequestClose {
        stop,
        pages_published: vec![PageRef {
            id: 2,
            digest: Digest32([8; 32]),
        }],
        snapshots_published: vec![Digest32([9; 32])],
        kv_bytes_read: Reported::NotReported(NotReportedReason::NoKvByteCounter),
    }
}

// ------------------------------------------------- the log file, by hand

use sha2::{Digest, Sha256};

pub struct Frame {
    pub kind: u8,
    pub body: Vec<u8>,
    pub digest: [u8; 32],
    pub measured: Vec<u8>,
}

/// Splits a log file the way `log.rs` documents it.
pub fn split(bytes: &[u8]) -> (Vec<u8>, Vec<Frame>) {
    let identity_len = u32::from_le_bytes(bytes[13..17].try_into().unwrap()) as usize;
    let header_end = 17 + identity_len;
    let mut at = header_end;
    let mut frames = Vec::new();
    while at < bytes.len() {
        let kind = bytes[at];
        let body_len = u32::from_le_bytes(bytes[at + 1..at + 5].try_into().unwrap()) as usize;
        let body = bytes[at + 5..at + 5 + body_len].to_vec();
        let mut p = at + 5 + body_len;
        let digest: [u8; 32] = bytes[p..p + 32].try_into().unwrap();
        p += 32;
        let measured_len = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
        let measured = bytes[p + 4..p + 4 + measured_len].to_vec();
        p += 4 + measured_len + 32;
        frames.push(Frame {
            kind,
            body,
            digest,
            measured,
        });
        at = p;
    }
    (bytes[..header_end].to_vec(), frames)
}

pub fn tagged(scheme: &str) -> Sha256 {
    let mut h = Sha256::new();
    h.update(scheme.as_bytes());
    h.update([0u8]);
    h
}

/// The file bytes and head of `frames` under `header`, links recomputed by an
/// independent statement of the documented scheme: what a forger who knows the
/// scheme can do.
pub fn reassemble(header: &[u8], identity: Digest32, frames: &[Frame]) -> (Vec<u8>, Digest32) {
    let mut h = tagged("om-core-log-start-v1");
    h.update(identity.0);
    let mut link: [u8; 32] = h.finalize().into();
    let mut out = header.to_vec();
    for f in frames {
        let mut h = tagged("om-core-log-link-v1");
        h.update(link);
        h.update([f.kind]);
        h.update(f.digest);
        h.update((f.measured.len() as u32).to_le_bytes());
        h.update(&f.measured);
        link = h.finalize().into();
        out.push(f.kind);
        out.extend_from_slice(&(f.body.len() as u32).to_le_bytes());
        out.extend_from_slice(&f.body);
        out.extend_from_slice(&f.digest);
        out.extend_from_slice(&(f.measured.len() as u32).to_le_bytes());
        out.extend_from_slice(&f.measured);
        out.extend_from_slice(&link);
    }
    (out, Digest32(link))
}

pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// A frame whose digest is the SHA-256 of its body, as the writer makes it.
pub fn frame(kind: u8, body: Vec<u8>, measured: Vec<u8>) -> Frame {
    Frame {
        kind,
        digest: sha256(&body),
        body,
        measured,
    }
}
