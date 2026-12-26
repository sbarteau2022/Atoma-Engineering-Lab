//! Fixtures shared by the integration tests: a tiny checkpoint directory on
//! disk (a real `config.json` and a real safetensors file, read back by
//! `om_discover`), a small byte-level vocabulary, the template the build
//! knows, and two model descriptions of the shapes the reference executor is
//! driven with: dense attention only, and the `hgdn_dense` shape of
//! `native/rt/tests/rt_step_driver.h` with a gated-delta recurrence. The
//! reference executor is a stand-in: nothing here is a trained model.
//!
//! Provenance: written in this repository (first added in commit b9b5552,
//! 2026-12-13, "om-drive: the scheduler driver, with the regulator in shadow
//! and one set of four logs").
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
            // Unset for the unit tests of `src/writer.rs`, which use this file.
            .map_or_else(std::env::temp_dir, PathBuf::from)
            .join(format!("om-drive-{name}-{}-{n}", std::process::id()));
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

/// Dense attention only: no recurrent layer, so no snapshots, and a prefill
/// chunk is any length the policy takes.
pub fn dense_model() -> ModelDescription {
    ModelDescription {
        layers: vec![attention(), attention(), attention()],
        hidden_size: 32,
        vocab_size: 260,
        dtype: Some(Dtype::F32),
        family: FamilyStatus::Unlisted,
        conventions: vec![],
        tppe: None,
        injections: vec![],
        feature_levels: 0,
        numerics: ModelNumerics::UNKNOWN,
        experts: Fact::NotApplicable,
    }
}

// ------------------------------------------------------------ the driver

use om_drive::{
    regulator_policy, unit_weights, DriveConfig, DriveError, Driver, Ended, EngineSpec, Outcome,
    SchedPolicy,
};
use om_regulator::ir::regulator::Mode;
use om_sched::abi::PageRef;
use om_sched::determinism::Mode as DetMode;
use om_sched::record::Decision;
use om_sched::types::{LaneClass, Request, RequestSampling, SchedulerConfig};

/// A model, an identity attached to it, and the engine spec of the run.
pub struct Fixture {
    pub identity: Identity,
    pub spec: EngineSpec,
    pub recurrent: bool,
    _dir: Dir,
}

impl Fixture {
    pub fn new(recurrent: bool) -> Fixture {
        let dir = Dir::new(if recurrent { "hgdn" } else { "dense" });
        let mut inputs = Inputs::new(&dir);
        if !recurrent {
            inputs.model = dense_model();
            inputs.elements.state = Fact::NotApplicable;
        }
        let identity = inputs.attach().unwrap();
        Fixture {
            identity,
            spec: EngineSpec {
                model: inputs.model.clone(),
                kv_dtype: Dtype::F32,
                executor: om_drive::Executor::Reference,
                kernels: None,
                draft: None,
            },
            recurrent,
            _dir: dir,
        }
    }
}

/// Knobs of a scheduler configuration the tests turn.
#[derive(Clone, Copy)]
pub struct Shape {
    pub pages: u32,
    pub max_running: u32,
    pub max_seqs_per_step: u32,
    pub token_budget: u32,
    pub prefill_chunk: u32,
    pub max_waiting: u32,
    pub prefix_cache: bool,
}

impl Shape {
    /// Small pool, 3 running, a token budget that batches prefills.
    pub fn small() -> Shape {
        Shape {
            pages: 24,
            max_running: 3,
            max_seqs_per_step: 3,
            token_budget: 16,
            prefill_chunk: 8,
            max_waiting: 64,
            prefix_cache: true,
        }
    }
}

/// 32 pages of 4 tokens, six running, budget 16, chunk 8, no prefix cache.
pub fn mixed_shape() -> Shape {
    Shape {
        pages: 32,
        max_running: 6,
        max_seqs_per_step: 6,
        token_budget: 16,
        prefill_chunk: 8,
        max_waiting: 64,
        prefix_cache: false,
    }
}

/// 24 pages, two running, prefix cache on: the three system prompts hold 12
/// pages and one round's one-off prompts 12 more before their replies, so
/// every round evicts.
///
/// The pool H-SC-1b is run at: 24 pages, two running, prefix cache on. A
/// request here holds at most 7 pages and the cache fills within the first
/// round, so every later admission evicts.
pub fn trace_shape() -> Shape {
    Shape {
        pages: 24,
        max_running: 2,
        max_seqs_per_step: 2,
        token_budget: 16,
        prefill_chunk: 8,
        max_waiting: 64,
        prefix_cache: true,
    }
}

/// P1's shape: 4-token pages, three running, token budget 16, prefill chunk
/// 8, no prefix cache.
pub fn p1_shape(pages: u32) -> Shape {
    Shape {
        pages,
        max_running: 3,
        max_seqs_per_step: 3,
        token_budget: 16,
        prefill_chunk: 8,
        max_waiting: 64,
        prefix_cache: false,
    }
}

pub fn sched_config(f: &Fixture, s: Shape) -> SchedulerConfig {
    SchedulerConfig {
        prompt_end_states: false,
        piece_tokens: None,
        page_tokens: 4,
        page_count: s.pages,
        snapshot_count: if f.recurrent { 16 } else { 0 },
        vocab_size: 260,
        has_recurrent: f.recurrent,
        mode: DetMode::Deterministic,
        max_running: s.max_running,
        max_seqs_per_step: s.max_seqs_per_step,
        token_budget: s.token_budget,
        prefill_chunk: s.prefill_chunk,
        prefix_cache: s.prefix_cache,
        max_waiting: s.max_waiting,
        persist: false,
        spill_snapshots: false,
        // The recurrent fixture states stride 1 page. A dense model states none.
        prefix_index: om_sched::PrefixIndex::Pages,
        checkpoint_stride: if f.recurrent { Some(1) } else { None },
    }
}

pub fn drive_config(f: &Fixture, s: Shape, mode: Mode) -> DriveConfig {
    DriveConfig {
        sched: sched_config(f, s),
        regulator: regulator_policy(mode, s.max_running, unit_weights().unwrap()).unwrap(),
        ms_per_tick: 10,
        // Packet ASYNC-1: the driver's default, two steps in flight.
        pipeline_depth: 2,
        length_history: om_drive::LengthHistory::Withheld,
        sched_policy: om_drive::SchedPolicy::FcfsLazyLru,
        step_cost: om_drive::StepCost::Reported,
        width_seeds: None,
        activation: None,
    }
}

pub fn open(f: &Fixture, s: Shape, mode: Mode) -> Driver {
    Driver::open(drive_config(f, s, mode), &f.spec, f.identity.clone()).unwrap()
}

pub fn config(f: &Fixture, s: Shape, mode: Mode, policy: SchedPolicy, depth: u32) -> DriveConfig {
    DriveConfig {
        sched_policy: policy,
        pipeline_depth: depth,
        ..drive_config(f, s, mode)
    }
}

/// As [`drive_config`] at pipeline depth 1 (packet ASYNC-1): for a test that
/// reads or writes engine pages between steps, which a step in flight holds
/// pinned at depth 2, or that tests the depth-1 live page reads.
pub fn drive_config_serial(f: &Fixture, s: Shape, mode: Mode) -> DriveConfig {
    DriveConfig {
        pipeline_depth: 1,
        ..drive_config(f, s, mode)
    }
}

/// As [`open`] at pipeline depth 1 (see [`drive_config_serial`]).
pub fn open_serial(f: &Fixture, s: Shape, mode: Mode) -> Driver {
    Driver::open(drive_config_serial(f, s, mode), &f.spec, f.identity.clone()).unwrap()
}

/// Deterministic prompt tokens: inputs to the engine, not results.
pub fn prompt(seed: u32, len: u32) -> Vec<u32> {
    (0..len).map(|i| (i * 37 + seed * 11 + 5) % 260).collect()
}

/// A greedy request.
pub fn request(id: u64, prompt: Vec<u32>, max_new: u32) -> Request {
    Request {
        id,
        prompt,
        max_new_tokens: max_new,
        sampling: RequestSampling::Greedy,
        stop_tokens: Vec::new(),
        cache_salt: Vec::new(),
        deadline: None,
        lane: om_sched::types::Lane::interactive(),
    }
}

/// Marks a request as background lane.
pub fn background(mut r: Request) -> Request {
    r.lane.class = LaneClass::BACKGROUND;
    r
}

/// P1's requests, long first: one long (prompt 60, 24 new) and five short
/// (prompt 12, 12 new).
pub fn p1_long_first() -> Vec<Request> {
    std::iter::once(request(1, prompt(1, 60), 24))
        .chain((2..=6).map(|id| request(id, prompt(id as u32, 12), 12)))
        .collect()
}

/// A seeded request.
pub fn seeded(id: u64, prompt: Vec<u32>, max_new: u32, seed: u64) -> Request {
    Request {
        sampling: RequestSampling::Seeded {
            seed,
            temperature: 0.8,
            top_p: 0.9,
            top_k: 40,
        },
        ..request(id, prompt, max_new)
    }
}

/// Background load: eight background requests (prompt 24, 8 new: 8 pages
/// each at their end) at step 0, more than the pool holds at once. At step
/// 6 one interactive request (prompt 8, 4 new: 3 pages) arrives behind
/// them. With `load` false the background is absent.
pub fn mixed(load: bool) -> Vec<(u64, Request)> {
    let mut out = Vec::new();
    if load {
        for id in 1..=8u64 {
            out.push((0, background(request(id, prompt(id as u32, 24), 8))));
        }
    }
    out.push((6, request(20, prompt(20, 8), 4)));
    out
}

/// Runs to idle, checking the pool accounting after every step.
pub fn run_checked(d: &mut Driver) -> Result<(), DriveError> {
    loop {
        if d.core().is_idle() {
            return Ok(());
        }
        let r = d.step()?;
        d.check_conservation().unwrap();
        if let om_drive::StepKind::NoPlan(_) = r.kind {
            return Ok(());
        }
    }
}

/// The tokens of every request that completed, by id.
pub fn tokens_of(ended: &[Ended]) -> std::collections::BTreeMap<u64, Vec<u32>> {
    ended
        .iter()
        .map(|e| match &e.outcome {
            Outcome::Completed(c) => (e.request, c.tokens.clone()),
            other => panic!("request {} did not complete: {other:?}", e.request),
        })
        .collect()
}

// -------------------------------------------------------------- workloads

/// Fourteen requests of mixed lengths: four share a 16-token prefix (prefix
/// hits), the rest do not, and prompt plus budget runs from 7 to 52 tokens.
pub fn workload() -> Vec<Request> {
    let shared = prompt(99, 16);
    let mut out = Vec::new();
    let spec: [(u32, u32); 14] = [
        (40, 12),
        (3, 4),
        (27, 8),
        (33, 12),
        (9, 6),
        (20, 5),
        (14, 9),
        (5, 3),
        (40, 10),
        (27, 12),
        (9, 4),
        (33, 7),
        (20, 12),
        (14, 6),
    ];
    for (i, (len, max_new)) in spec.into_iter().enumerate() {
        let id = i as u64 + 1;
        let p = if matches!(id, 3 | 6 | 9 | 12) {
            let mut p = shared.clone();
            p.extend(prompt(id as u32, len.saturating_sub(16).max(1)));
            p
        } else {
            prompt(id as u32, len)
        };
        let mut r = request(id, p, max_new);
        if id.is_multiple_of(5) {
            r.sampling = RequestSampling::Seeded {
                seed: 1000 + id,
                temperature: 0.8,
                top_p: 0.9,
                top_k: 40,
            };
        }
        out.push(r);
    }
    out
}

/// A run of a workload to the end, written to a directory.
pub struct Run {
    pub ended: Vec<Ended>,
    pub steps: u64,
    pub stats: om_sched::types::SchedStats,
    pub drive: om_drive::DriveStats,
    pub inputs: Vec<u8>,
    pub decisions: Vec<u8>,
    pub regulator_receipts: usize,
    pub record: om_drive::RunRecord,
    pub dir: Dir,
}

pub fn run_workload(f: &Fixture, shape: Shape, mode: Mode, name: &str) -> Run {
    run_requests(f, shape, mode, name, workload())
}

pub fn run_requests(f: &Fixture, shape: Shape, mode: Mode, name: &str, reqs: Vec<Request>) -> Run {
    let mut d = open(f, shape, mode);
    for r in reqs {
        d.submit(r).unwrap();
    }
    let mut steps = 0;
    loop {
        if d.core().is_idle() {
            break;
        }
        let r = d.step().unwrap();
        d.check_conservation().unwrap();
        if let om_drive::StepKind::NoPlan(_) = r.kind {
            panic!("stalled: {r:?}");
        }
        steps += 1;
    }
    let ended = d.take_ended();
    let stats = d.core().stats();
    let drive = d.stats();
    let inputs = d.input_log().unwrap().encode();
    let decisions = d.decision_log().unwrap().encode();
    let regulator_receipts = d.regulator_log().unwrap().unwrap().receipts().len();
    let dir = Dir::new(name);
    let record = d.finish(&dir.file("run")).unwrap();
    Run {
        ended,
        steps,
        stats,
        drive,
        inputs,
        decisions,
        regulator_receipts,
        record,
        dir,
    }
}

// ---------------------------------------------------------- reading a run

use om_core::CoreLog;
use om_regulator::RegulatorLog;
use om_sched::{DecisionLog, InputLog};

pub struct Logs {
    pub inputs: InputLog,
    pub decisions: DecisionLog,
    pub core: CoreLog,
    pub regulator: RegulatorLog,
}

/// Reads a written run back, each log against the head the manifest binds.
pub fn read_logs(rec: &om_drive::RunRecord) -> Logs {
    let rd = |f: &str| fs::read(rec.dir.join(f)).unwrap();
    Logs {
        inputs: InputLog::decode_verified(
            &rd(om_drive::run::FILE_INPUTS),
            rec.manifest.heads.input,
        )
        .unwrap(),
        decisions: DecisionLog::decode_verified(
            &rd(om_drive::run::FILE_DECISIONS),
            rec.manifest.heads.decision,
        )
        .unwrap(),
        core: CoreLog::decode_verified(&rd(om_drive::run::FILE_CORE), rec.manifest.heads.core)
            .unwrap(),
        regulator: RegulatorLog::decode_verified(
            &rd(om_drive::run::FILE_REGULATOR),
            rec.manifest.heads.regulator,
        )
        .unwrap(),
    }
}

/// The pages the decision log granted to `seq`, in grant order.
pub fn granted(d: &Driver, seq: u64) -> Vec<PageRef> {
    d.decision_log()
        .unwrap()
        .receipts()
        .iter()
        .filter_map(|r| match &r.body().decision {
            Decision::Granted { seq: s, pages } if *s == seq => Some(pages.clone()),
            _ => None,
        })
        .flatten()
        .collect()
}
