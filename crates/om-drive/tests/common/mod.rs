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

use om_core::Identity;
use om_engine_ir::fact::Fact;
use om_engine_ir::model::{Dtype, FamilyStatus, ModelDescription, ModelNumerics};
use std::fs;

// The checkpoint fixture this crate shares with om-drive and om-discover.
#[path = "../../../om-core/tests/common/fixture.rs"]
mod fixture;
pub use fixture::*;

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
        resume_value: false,
        byte_budget: None,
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
