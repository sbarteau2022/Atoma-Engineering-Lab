//! Packet RES, ONE_MIND.md 8.4.25, through the driver on the real weights
//! (`mlx` feature): the run record made from states kept as arrays, digested
//! by the log writer from leases, with the next pass enqueued ahead, is the
//! record made from pool rows and copies with neither.
//!
//! `OM_MLX_MODEL_8BIT` and `OM_MLX_MODEL_4BIT` name the two Qwen3.5-0.8B
//! folders. With a variable unset its test prints `not run` and checks
//! nothing. No kernels are bound, so this runs off Metal too, where the
//! server's own attach is refused until PORT-1.
//!
//! Provenance: written in this repository (2026-12-22, packet RES).
#![cfg(feature = "mlx")]

use om_core::{Attach, GeometryExtras, Identity, ModelSource};
use om_drive::{
    regulator_policy, unit_weights, DriveConfig, Driver, EngineSpec, Executor, MlxSource, Outcome,
};
use om_engine_sys::engine::{
    AttnRead, MlxSettings, MoePath, StateCounts, TestArm, PAGED_DECODE_BUILT,
};
use om_ir::core::{
    AdapterDigest, ElementTypes, Fact, KernelFamily, KernelTypes, MathClass, NumericProfile,
    Reported,
};
use om_ir::harness::Digest32;
use om_ir::model::Dtype;
use om_ir::regulator::Mode;
use om_sched::types::{Lane, Request, RequestSampling, SchedulerConfig};
use std::path::{Path, PathBuf};

const PAGE: u32 = 16;
/// (tokens of the prompt, new tokens). The third is submitted once the first
/// has four tokens and cancelled when it has two of its own.
const REQUESTS: [(usize, u32); 3] = [(14, 9), (13, 6), (5, 9)];

fn passage(at: usize, n: usize) -> Vec<u32> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/m1/mlx3/held-out/held-c.u32");
    let raw = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    raw.as_chunks::<4>().0[at..at + n]
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

fn attach(dir: &Path) -> (EngineSpec, Identity) {
    let checkpoint = om_discover::discover(dir).unwrap();
    let weights_digest = checkpoint.weights_digest().unwrap();
    let kernels = KernelTypes {
        store: Dtype::Bf16,
        activation: Dtype::Bf16,
        accumulation: Dtype::F32,
    };
    // The pages are bfloat16, the recurrent state float32, as the server's
    // attach states them.
    let mut elements = ElementTypes::for_model(&checkpoint.description.facts(), kernels);
    elements.state = Fact::Known(Dtype::F32);
    let identity = Identity::attach(Attach {
        weights_digest,
        vocabulary: &om_discover::vocabulary(dir).unwrap(),
        template: &om_discover::template(dir).unwrap(),
        model: ModelSource::Description(&checkpoint.description),
        extras: GeometryExtras::UNKNOWN,
        elements,
        profile: NumericProfile {
            kernel_family: KernelFamily::MlxGeneric,
            math_class: MathClass::MlxLazyGraph,
        },
        adapter: AdapterDigest::NONE,
    })
    .unwrap();
    let spec = EngineSpec {
        model: checkpoint.description.clone(),
        kv_dtype: Dtype::Bf16,
        executor: Executor::Mlx(Box::new(MlxSource {
            dir: checkpoint.dir.clone(),
            weights: om_discover::discover_weights(dir).unwrap(),
            weights_digest,
            kernel_answer: None,
            settings: MlxSettings {
                attn_read: if PAGED_DECODE_BUILT {
                    AttnRead::PagedDecode
                } else {
                    AttnRead::GatherSdpa
                },
                moe_path: MoePath::DecodeFast,
                profile: false,
                test_arm: TestArm::Off,
                ignored_prefixes: vec!["vision_tower.".to_string()],
            },
            overlap: false,
            state_residency: false,
            cache_limit_bytes: None,
        })),
        kernels: None,
        draft: None,
    };
    (spec, identity)
}

/// Each step's two digests.
type Receipts = Vec<(Digest32, Digest32)>;

struct Record {
    /// By request: its tokens, and every step's receipt and state digest.
    requests: Vec<(Vec<u32>, Receipts)>,
    decisions: Vec<u8>,
    states: StateCounts,
    /// Steps computed ahead and used; rows that ran in passes of several.
    ahead: u64,
    rows: u64,
}

fn run(spec: &EngineSpec, identity: &Identity, on: bool) -> Record {
    let mut spec = spec.clone();
    let Executor::Mlx(source) = &mut spec.executor else {
        unreachable!()
    };
    (source.overlap, source.state_residency) = (on, on);
    let sched = SchedulerConfig {
        page_tokens: PAGE,
        page_count: 9,
        snapshot_count: 12,
        vocab_size: spec.model.vocab_size,
        has_recurrent: true,
        mode: om_sched::determinism::Mode::Deterministic,
        max_running: 3,
        max_seqs_per_step: 3,
        token_budget: 3 * PAGE,
        prefill_chunk: PAGE,
        prefix_cache: false,
        max_waiting: 4,
        persist: false,
        prefix_index: om_sched::PrefixIndex::Pages,
        checkpoint_stride: Some(3),
    };
    let cfg = DriveConfig {
        regulator: regulator_policy(Mode::Off, sched.max_running, unit_weights().unwrap()).unwrap(),
        sched,
        ms_per_tick: 1,
        pipeline_depth: 1,
        length_history: om_drive::LengthHistory::Withheld,
        sched_policy: om_drive::SchedPolicy::FcfsLazyLru,
        step_cost: om_drive::StepCost::Reported,
    };
    let mut driver = Driver::open(cfg, &spec, identity.clone()).unwrap();
    let request = |i: usize| Request {
        id: i as u64 + 1,
        prompt: passage(i * 200, REQUESTS[i].0),
        max_new_tokens: REQUESTS[i].1,
        sampling: RequestSampling::Greedy,
        stop_tokens: Vec::new(),
        cache_salt: Vec::new(),
        deadline: None,
        lane: Lane::interactive(),
    };
    driver.submit(request(0)).unwrap();
    driver.submit(request(1)).unwrap();
    let mut tokens = vec![Vec::new(); REQUESTS.len()];
    let (mut third, mut cancelled) = (false, false);
    while !driver.core().is_idle() {
        driver.step().unwrap();
        for (id, token) in driver.take_produced() {
            tokens[id as usize - 1].push(token);
        }
        if !third && tokens[0].len() == 4 {
            driver.submit(request(2)).unwrap();
            third = true;
        }
        if !cancelled && tokens[2].len() == 2 {
            driver.cancel(3).unwrap();
            cancelled = true;
        }
    }
    driver.run_until_idle().unwrap();
    assert!(third && cancelled);
    let ended = driver.take_ended();
    assert_eq!(ended.len(), REQUESTS.len());
    for e in &ended {
        assert!(
            matches!(e.outcome, Outcome::Completed(_)),
            "{:?}",
            e.outcome
        );
    }
    driver.check_conservation().unwrap();
    let log = driver.core_log().unwrap();
    let steps = |i: usize| {
        log.steps_of(i as u64 + 1)
            .map(|s| match s.body().state_after {
                Reported::Value(Some(state)) => (s.digest(), state),
                ref other => panic!("a step without its state's digest: {other:?}"),
            })
            .collect()
    };
    let requests = tokens
        .iter()
        .enumerate()
        .map(|(i, t)| (t.clone(), steps(i)))
        .collect();
    let decisions = driver.decision_log().encode();
    let engine = driver.engine_mut();
    Record {
        requests,
        decisions,
        states: engine.state_counts().unwrap(),
        ahead: engine.overlap_stats().unwrap().used,
        rows: engine.rows_in_one_pass().unwrap().1,
    }
}

fn the_records_agree(variable: &str) {
    let Some(dir) = std::env::var_os(variable).map(PathBuf::from) else {
        println!("not run ({variable} unset)");
        return;
    };
    let (spec, identity) = attach(&dir);
    let off = run(&spec, &identity, false);
    let on = run(&spec, &identity, true);
    let steps: u64 = off.requests.iter().map(|(_, s)| s.len() as u64).sum();
    println!(
        "{variable}: steps={steps} rows={} ahead={} {:?}",
        on.rows, on.ahead, on.states
    );
    for (i, (a, b)) in off.requests.iter().zip(&on.requests).enumerate() {
        assert!(!a.1.is_empty());
        assert_eq!(a.0, b.0, "request {}: tokens", i + 1);
        assert_eq!(a.1, b.1, "request {}: receipts, states", i + 1);
    }
    assert!(off.decisions == on.decisions, "the decision logs differ");
    assert_eq!((off.states, off.ahead), (StateCounts::default(), 0));
    // The other side did what it is named for: every state of the record came
    // from a lease, and passes of several sequences were computed ahead.
    assert_eq!(on.states.leased, steps, "{:?}", on.states);
    assert!(on.states.settled < on.states.kept, "{:?}", on.states);
    assert!(on.rows > 0 && off.rows == on.rows && on.ahead > 0);
}

#[test]
fn the_8bit_record_is_the_same_from_leases_and_steps_ahead() {
    the_records_agree("OM_MLX_MODEL_8BIT");
}

#[test]
fn the_4bit_record_is_the_same_from_leases_and_steps_ahead() {
    the_records_agree("OM_MLX_MODEL_4BIT");
}
