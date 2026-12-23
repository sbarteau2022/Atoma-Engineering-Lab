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
    AttnRead, Math, MlxSettings, MoePath, StateCounts, TestArm, PAGED_DECODE_BUILT,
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
    let weights = om_discover::discover_weights(dir).unwrap();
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
            stated_conventions: weights.conventions.clone(),
            weights,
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
                math: Math::Library,
                ignored_prefixes: vec!["vision_tower.".to_string()],
            },
            overlap: false,
            step_program: Default::default(),
            math: Default::default(),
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

fn open(
    spec: &EngineSpec,
    identity: &Identity,
    (overlap, residency): (bool, bool),
    page_count: u32,
    snapshot_count: u32,
    max_running: u32,
) -> Driver {
    let mut spec = spec.clone();
    let Executor::Mlx(source) = &mut spec.executor else {
        unreachable!()
    };
    (source.overlap, source.state_residency) = (overlap, residency);
    let sched = SchedulerConfig {
        page_tokens: PAGE,
        page_count,
        snapshot_count,
        vocab_size: spec.model.vocab_size,
        has_recurrent: true,
        mode: om_sched::determinism::Mode::Deterministic,
        max_running,
        max_seqs_per_step: max_running,
        token_budget: max_running * PAGE,
        prefill_chunk: PAGE,
        prefix_cache: false,
        spill_snapshots: false,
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
    Driver::open(cfg, &spec, identity.clone()).unwrap()
}

fn request(i: usize, prompt: Vec<u32>, max_new_tokens: u32) -> Request {
    Request {
        id: i as u64 + 1,
        prompt,
        max_new_tokens,
        sampling: RequestSampling::Greedy,
        stop_tokens: Vec::new(),
        cache_salt: Vec::new(),
        deadline: None,
        lane: Lane::interactive(),
    }
}

fn run(spec: &EngineSpec, identity: &Identity, on: bool) -> Record {
    let mut driver = open(spec, identity, (on, on), 9, 12, 3);
    let request = |i: usize| request(i, passage(i * 200, REQUESTS[i].0), REQUESTS[i].1);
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

/// The driver's step at `streams` sequences: the median and the mean time, in
/// milliseconds, of the steps in which every one of them gives a token, and
/// the median of the engine's own part of it (submit to done, from the
/// receipts). What the driver's step has beyond the engine's is the record:
/// mostly the wait for the digests of the states.
fn step_time(
    spec: &EngineSpec,
    identity: &Identity,
    arm: (bool, bool),
    streams: usize,
) -> (f64, f64, f64, Vec<Vec<u32>>) {
    const PROMPT: usize = 112;
    const NEW: u32 = 96;
    let n = streams as u32;
    let pages = (PROMPT as u32 + NEW).div_ceil(PAGE);
    let mut driver = open(spec, identity, arm, n * pages, 6 * n, n);
    for i in 0..streams {
        let at = i * 128;
        driver.submit(request(i, passage(at, PROMPT), NEW)).unwrap();
    }
    let mut tokens = vec![Vec::new(); streams];
    let mut ms = Vec::new();
    while !driver.core().is_idle() {
        let clock = std::time::Instant::now();
        driver.step().unwrap();
        let took = clock.elapsed().as_secs_f64() * 1e3;
        let produced = driver.take_produced();
        if produced.len() == streams {
            ms.push(took);
        }
        for (id, token) in produced {
            tokens[id as usize - 1].push(token);
        }
    }
    driver.run_until_idle().unwrap();
    let log = driver.core_log().unwrap();
    let mut engine: Vec<f64> = log
        .steps_of(1)
        .skip(PROMPT.div_ceil(PAGE as usize) + 16)
        .map(|s| s.measured().wall_ns as f64 / 1e6)
        .collect();
    engine.sort_by(f64::total_cmp);
    // The first steps fill the log writer's queue and warm the caches.
    let mut steady = ms.split_off(16);
    let mean = steady.iter().sum::<f64>() / steady.len() as f64;
    steady.sort_by(f64::total_cmp);
    (
        steady[steady.len() / 2],
        mean,
        engine[engine.len() / 2],
        tokens,
    )
}

/// The least time, in milliseconds, SHA-256 takes over `n` states of `bytes`
/// each, one thread a state, as the log writer digests them. A floor of the
/// step with the record written, whatever the GPU does.
fn digest_time(identity: &Identity, bytes: usize, n: usize) -> f64 {
    let states: Vec<Vec<u8>> = (0..n)
        .map(|i| (0..bytes).map(|b| (b * 31 + i) as u8).collect())
        .collect();
    let once = || {
        let clock = std::time::Instant::now();
        std::thread::scope(|s| {
            for state in &states {
                s.spawn(|| std::hint::black_box(identity.tag_state(state).digest()));
            }
        });
        clock.elapsed().as_secs_f64() * 1e3
    };
    (0..5).map(|_| once()).fold(f64::INFINITY, f64::min)
}

/// A diagnostic, not a gate and not a result: ms a step on the machine it runs
/// on, with the run record written, for packet RES off, its states alone, and
/// its states with the pass ahead. Each arm runs twice, in the order A B C C B
/// A. Read it on a GPU; the CPU build's times say nothing about one.
#[test]
#[ignore = "prints times"]
fn step_rate() {
    for variable in ["OM_MLX_MODEL_8BIT", "OM_MLX_MODEL_4BIT"] {
        let Some(dir) = std::env::var_os(variable).map(PathBuf::from) else {
            println!("not run ({variable} unset)");
            continue;
        };
        let (spec, identity) = attach(&dir);
        let bytes = open(&spec, &identity, (false, false), 9, 12, 1)
            .engine_mut()
            .caps()
            .snapshot_bytes as usize;
        for n in [1, 4] {
            println!(
                "{variable} sha256 of {n} states of {bytes} bytes, a thread each: {:.2} ms",
                digest_time(&identity, bytes, n)
            );
        }
        for streams in [4, 1] {
            let mut first = None;
            let (off, states, both) = ((false, false), (false, true), (true, true));
            for arm in [off, states, both, both, states, off] {
                let (median, mean, engine, tokens) = step_time(&spec, &identity, arm, streams);
                println!(
                    "{variable} streams={streams} overlap={} residency={} \
                     median_ms={median:.2} mean_ms={mean:.2} engine_ms={engine:.2}",
                    arm.0, arm.1
                );
                assert_eq!(first.get_or_insert_with(|| tokens.clone()), &tokens);
            }
        }
    }
}

/// Our side of probe SHARE off Metal (ONE_MIND.md 8.4.28), where the server
/// does not attach: the driver on the prompts of `OM_STEP_PROMPTS` (a line
/// each, token ids), the first alone and then all at once, `OM_STEP_NEW` tokens
/// each. One line a stream, in the form of scripts/bench/inf1_client.py, for scripts/bench/rows_share.py.
/// The other side is scripts/bench/rows_share_inproc.py.
#[test]
#[ignore = "prints times"]
fn step_stream() {
    let new: u32 = std::env::var("OM_STEP_NEW").map_or(128, |n| n.parse().unwrap());
    println!(); // the harness leaves its own line open
    let path = std::env::var_os("OM_STEP_PROMPTS").expect("OM_STEP_PROMPTS names the prompts");
    let prompts: Vec<Vec<u32>> = std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| l.split(' ').map(|t| t.parse().unwrap()).collect())
        .collect();
    let dir = PathBuf::from(std::env::var_os("OM_STEP_MODEL").expect("OM_STEP_MODEL"));
    let (spec, identity) = attach(&dir);
    for streams in [1, prompts.len()] {
        let n = streams as u32;
        let longest = prompts.iter().map(Vec::len).max().unwrap() as u32;
        let pages = n * (longest + new).div_ceil(PAGE);
        let mut driver = open(&spec, &identity, (true, true), pages, 6 * n, n);
        for (i, p) in prompts[..streams].iter().enumerate() {
            driver.submit(request(i, p.clone(), new)).unwrap();
        }
        let start = std::time::Instant::now();
        let mut out = vec![(Vec::new(), Vec::new()); streams];
        while !driver.core().is_idle() {
            driver.step().unwrap();
            let at = start.elapsed().as_nanos();
            for (id, token) in driver.take_produced() {
                out[id as usize - 1].0.push(token);
                out[id as usize - 1].1.push(at);
            }
        }
        driver.run_until_idle().unwrap();
        for (i, (tokens, at)) in out.iter().enumerate() {
            println!(
                "{{\"label\": \"{streams}\", \"stream\": {i}, \"status\": 200, \"done\": true, \
                 \"text\": \"{tokens:?}\", \"chunk_ns\": {at:?}}}"
            );
        }
    }
}
