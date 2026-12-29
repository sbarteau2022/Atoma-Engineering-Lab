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

mod mlx_fixture;
use mlx_fixture::{attach, held};

use om_core::ir::Reported;
use om_core::{CoreLog, Entry, Identity, StepReceipt};
use om_drive::activation::logged_entries;
use om_drive::width::WidthSeeds;
use om_drive::{
    lane_regulator_policy, regulator_policy, unit_weights, Activation, ActivationEntry, DraftLane,
    DraftLength, DraftSource, DriveConfig, Driver, EngineSpec, Executor, MemoryWatch, Outcome,
    PlannedMemory, Service, ShutdownMode, SpawnOptions, SubmitSpec,
};
use om_engine_sys::engine::{Math, StateCounts};
use om_ir::digest::Digest32;
use om_ir::text::{Span, SpanKind};
use om_regulator::ir::regulator::Mode;
use om_sched::types::{Lane, Request, RequestSampling, SchedulerConfig};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const PAGE: u32 = 16;
/// (tokens of the prompt, new tokens). The third is submitted once the first
/// has four tokens and cancelled when it has two of its own.
const REQUESTS: [(usize, u32); 3] = [(14, 9), (13, 6), (5, 9)];

fn passage(at: usize, n: usize) -> Vec<u32> {
    held("held-c.u32", at, n)
}

/// The step receipts of one request, in order.
fn steps_of(log: &CoreLog, request_id: u64) -> impl Iterator<Item = &StepReceipt> {
    log.entries().iter().filter_map(move |e| match e {
        Entry::Step(s) if s.body().request_id == request_id => Some(s),
        _ => None,
    })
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
    let sched = sched(&spec, PAGE, page_count, snapshot_count, max_running);
    Driver::open(config(sched), &spec, identity.clone()).unwrap()
}

fn sched(
    spec: &EngineSpec,
    page_tokens: u32,
    page_count: u32,
    snapshot_count: u32,
    max_running: u32,
) -> SchedulerConfig {
    SchedulerConfig {
        prompt_end_states: false,
        piece_tokens: None,
        resume_value: false,
        byte_budget: None,
        page_tokens,
        page_count,
        snapshot_count,
        vocab_size: spec.model.vocab_size,
        has_recurrent: true,
        mode: om_sched::determinism::Mode::Deterministic,
        max_running,
        max_seqs_per_step: max_running,
        token_budget: max_running * page_tokens,
        prefill_chunk: page_tokens,
        prefix_cache: false,
        spill_snapshots: false,
        max_waiting: 8,
        prefix_index: om_sched::PrefixIndex::Pages,
        checkpoint_stride: Some(3),
    }
}

fn config(sched: SchedulerConfig) -> DriveConfig {
    DriveConfig {
        regulator: regulator_policy(Mode::Off, sched.max_running, unit_weights().unwrap()).unwrap(),
        sched,
        ms_per_tick: 1,
        pipeline_depth: 1,
        length_history: om_drive::LengthHistory::Withheld,
        sched_policy: om_drive::SchedPolicy::FcfsLazyLru,
        step_cost: om_drive::StepCost::Reported,
        width_seeds: None,
        activation: None,
    }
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
        steps_of(&log, i as u64 + 1)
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
    let decisions = driver.decision_log().unwrap().encode();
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
    let mut engine: Vec<f64> = steps_of(&log, 1)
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
                s.spawn(|| {
                    std::hint::black_box(identity.tag_state_parts(Default::default(), &[state]))
                });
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

/// One run of [`width_sway`]: eight requests at once with `max_running`
/// sequences admitted, as the server's defaults run them (pages of 64 tokens,
/// states kept, the pass ahead). Returns tokens a second over the run, the
/// median wait for a first token in ms, the median rate of a stream once it
/// has started, the tokens, and the step costs by width that the run's own
/// record holds.
fn sway_run(
    spec: &EngineSpec,
    identity: &Identity,
    max_running: u32,
    seeds: Option<Option<WidthSeeds>>,
) -> (f64, f64, f64, Vec<Vec<u32>>, BTreeMap<u32, u64>) {
    const STREAMS: usize = 8;
    const PROMPT: usize = 112;
    const NEW: u32 = 96;
    const SERVED_PAGE: u32 = 64;
    let mut spec = spec.clone();
    let Executor::Mlx(source) = &mut spec.executor else {
        unreachable!()
    };
    (source.overlap, source.state_residency) = (true, true);
    let pages = max_running * (PROMPT as u32 + NEW).div_ceil(SERVED_PAGE);
    let mut cfg = config(sched(
        &spec,
        SERVED_PAGE,
        pages,
        6 * max_running,
        max_running,
    ));
    if let Some(seeds) = seeds {
        cfg.sched_policy = om_drive::SchedPolicy::FcfsLaneWidth;
        cfg.width_seeds = seeds;
    }
    let mut driver = Driver::open(cfg, &spec, identity.clone()).unwrap();
    let clock = std::time::Instant::now();
    for i in 0..STREAMS {
        let prompt = held("held-d.u32", i * 128, PROMPT);
        driver.submit(request(i, prompt, NEW)).unwrap();
    }
    let mut tokens = vec![Vec::new(); STREAMS];
    let mut seen = [(0.0, 0.0); STREAMS];
    while !driver.core().is_idle() {
        driver.step().unwrap();
        let now = clock.elapsed().as_secs_f64();
        for (id, token) in driver.take_produced() {
            let i = id as usize - 1;
            if tokens[i].is_empty() {
                seen[i].0 = now;
            }
            seen[i].1 = now;
            tokens[i].push(token);
        }
    }
    let total = tokens.iter().map(Vec::len).sum::<usize>() as f64 / clock.elapsed().as_secs_f64();
    driver.run_until_idle().unwrap();
    let dir = std::env::temp_dir().join(format!("om-width-sway-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let record = driver.finish(&dir).unwrap();
    let costs = om_drive::run::width_costs(&record.dir, &record.manifest)
        .unwrap()
        .iter()
        .map(|c| (c.rows, c.mean_ns_per_row))
        .collect();
    std::fs::remove_dir_all(&dir).unwrap();
    let rate = |i: usize| (tokens[i].len() - 1) as f64 / (seen[i].1 - seen[i].0);
    let first = median((0..STREAMS).map(|i| seen[i].0 * 1e3).collect());
    let stream = median((0..STREAMS).map(rate).collect());
    (total, first, stream, tokens, costs)
}

fn median(mut of: Vec<f64>) -> f64 {
    of.sort_by(f64::total_cmp);
    (of[(of.len() - 1) / 2] + of[of.len() / 2]) / 2.0
}

/// EXPLORATORY, no margin and no verdict (ONE_MIND.md PR-AI-1): how far
/// throughput moves with the width the scheduler is given, each round as a
/// percentage of width 4, which is what the server resolves for these
/// checkpoints. `again` is width 4 a second time: what it reads is noise.
/// `learned` is width 8 under the width policy, each round started from what
/// the round before measured. It drives the engine and not the server, so it
/// runs on a device whose kernels the server does not certify, and says
/// nothing of their correctness beyond the texts being equal.
#[test]
#[ignore = "prints times"]
fn width_sway() {
    const ROUNDS: usize = 3;
    const ARMS: [(&str, u32); 5] = [
        ("w4", 4),
        ("again", 4),
        ("w2", 2),
        ("w8", 8),
        ("learned", 8),
    ];
    for variable in ["OM_MLX_MODEL_8BIT", "OM_MLX_MODEL_4BIT"] {
        let Some(dir) = std::env::var_os(variable).map(PathBuf::from) else {
            println!("not run ({variable} unset)");
            continue;
        };
        let (spec, identity) = attach(&dir);
        // The first run warms the device's kernels and is not read.
        let (.., text, _) = sway_run(&spec, &identity, 4, None);
        let mut learned: Option<WidthSeeds> = None;
        let mut rates = vec![Vec::new(); ARMS.len()];
        let mut other_text = Vec::new();
        for round in 0..ROUNDS {
            for turn in 0..ARMS.len() {
                let arm = (turn + round) % ARMS.len();
                let (name, width) = ARMS[arm];
                let seeds = (name == "learned").then(|| learned.clone());
                let (total, first, stream, tokens, costs) =
                    sway_run(&spec, &identity, width, seeds);
                println!(
                    "{variable} round={round} arm={name} max_running={width} tok_s={total:.3} \
                     ttft_ms={first:.0} stream_tok_s={stream:.3} ns_per_row={costs:?}"
                );
                rates[arm].push(total);
                if tokens != text {
                    other_text.push(format!("{name} round {round}"));
                }
                if name == "learned" && !costs.is_empty() {
                    learned = Some(WidthSeeds {
                        source: Digest32([0; 32]),
                        costs,
                    });
                }
            }
        }
        for (arm, (name, _)) in ARMS.iter().enumerate().skip(1) {
            let against: Vec<String> = (0..ROUNDS)
                .map(|r| format!("{:+.1}%", 100.0 * (rates[arm][r] / rates[0][r] - 1.0)))
                .collect();
            println!(
                "{variable} SWAY {name} against w4 by round: {}",
                against.join(" ")
            );
        }
        assert!(other_text.is_empty(), "other text: {other_text:?}");
    }
}

/// Our side of probe SHARE off Metal (ONE_MIND.md 8.4.28), where the server
/// does not attach: the driver on the prompts of `OM_STEP_PROMPTS` (a line
/// each, token ids), `OM_STEP_STREAMS` of them at once (1 and then all, unless
/// given), `OM_STEP_NEW` tokens each. A prompt is read in pieces of one page of
/// `OM_STEP_PAGE` tokens, the server's 64 unless given. One line a stream, in
/// the form of scripts/bench/inf1_client.py, for scripts/bench/rows_share.py.
/// The other side is scripts/bench/rows_share_inproc.py.
///
/// Packet STEP-LEDGER: with `OM_STEP_RUN_DIR` each width is a journaled run
/// in `streams-<n>` under it, a checkpoint every step as the server's
/// default, so that its `times.log` holds every step's stages and the bytes
/// MLX held (`om-report times`).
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
    let page: u32 = std::env::var("OM_STEP_PAGE").map_or(64, |n| n.parse().unwrap());
    let runs: Vec<usize> = std::env::var("OM_STEP_STREAMS").map_or_else(
        |_| vec![1, prompts.len()],
        |v| v.split(' ').map(|n| n.parse().unwrap()).collect(),
    );
    let (mut spec, identity) = attach(&dir);
    let Executor::Mlx(source) = &mut spec.executor else {
        unreachable!()
    };
    // Packet PR-PASS-M1: `OM_STEP_OVERLAP=0` runs no step ahead, so the engine
    // call is the whole pass; `OM_STEP_PROFILE` asks for the engine's own line
    // of each pass.
    let ahead = std::env::var("OM_STEP_OVERLAP").map_or(true, |v| v != "0");
    (source.overlap, source.state_residency) = (ahead, true);
    source.settings.profile = std::env::var_os("OM_STEP_PROFILE").is_some();
    eprintln!(
        "OM_STEP overlap={} profile={}",
        u8::from(ahead),
        u8::from(source.settings.profile)
    );
    for streams in runs {
        let n = streams as u32;
        let longest = prompts.iter().map(Vec::len).max().unwrap() as u32;
        let pages = n * (longest + new).div_ceil(page);
        let sched = sched(&spec, page, pages, 6 * n, n);
        let mut driver = Driver::open(config(sched), &spec, identity.clone()).unwrap();
        let run = std::env::var_os("OM_STEP_RUN_DIR")
            .map(|d| PathBuf::from(d).join(format!("streams-{streams}")));
        if let Some(run) = &run {
            driver.attach_journal(run, 1).unwrap();
        }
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
        if let Some(run) = &run {
            driver.shutdown(om_drive::ShutdownMode::Drain).unwrap();
            driver.finish(run).unwrap();
        }
    }
}

/// Packet PR-AHEAD-DROP (evidence/metal4/ahead-drop/PREREG.txt): what of the
/// work run ahead is thrown away when streams do not start and end together.
/// `OM_STAGGER_GAP` driver steps lie between two arrivals (0: all at once),
/// each of `OM_STAGGER_STREAMS` streams takes `OM_STEP_NEW` tokens, and
/// `OM_STAGGER_CANCEL=n` cancels the second stream when it has n tokens.
/// Prints the engine's counts; they are of plans, so any device gives them.
#[test]
#[ignore = "prints counts"]
fn step_stagger() {
    let var = |name: &str, or: u32| std::env::var(name).map_or(or, |n| n.parse().unwrap());
    let (new, gap) = (var("OM_STEP_NEW", 64), var("OM_STAGGER_GAP", 0) as usize);
    let (streams, cancel) = (
        var("OM_STAGGER_STREAMS", 8) as usize,
        var("OM_STAGGER_CANCEL", 0),
    );
    let dir = PathBuf::from(std::env::var_os("OM_STEP_MODEL").expect("OM_STEP_MODEL"));
    let (mut spec, identity) = attach(&dir);
    let Executor::Mlx(source) = &mut spec.executor else {
        unreachable!()
    };
    let ahead = std::env::var("OM_STEP_OVERLAP").map_or(true, |v| v != "0");
    (source.overlap, source.state_residency) = (ahead, true);
    let (page, prompt, n) = (64, 70, streams as u32);
    let pages = n * (prompt as u32 + new).div_ceil(page);
    let mut driver =
        Driver::open(config(sched(&spec, page, pages, 6 * n, n)), &spec, identity).unwrap();
    let (mut steps, mut sent, mut cancelled) = (0, 0, false);
    let mut tokens = vec![0u32; streams];
    let start = std::time::Instant::now();
    while sent < streams || !driver.core().is_idle() {
        while sent < streams && steps >= sent * gap {
            let ids = passage(sent * 55, prompt);
            driver.submit(request(sent, ids, new)).unwrap();
            sent += 1;
        }
        driver.step().unwrap();
        steps += 1;
        for (id, _) in driver.take_produced() {
            tokens[id as usize - 1] += 1;
        }
        if cancel > 0 && !cancelled && tokens[1] == cancel {
            driver.cancel(2).unwrap();
            cancelled = true;
        }
    }
    driver.run_until_idle().unwrap();
    let wall_ms = start.elapsed().as_millis();
    assert_eq!(cancel > 0, cancelled, "the cancel the run asked for");
    let o = driver.overlap().unwrap();
    let (passes, rows) = driver.engine_mut().rows_in_one_pass().unwrap();
    assert!(!o.held, "a step outlived the run: {o:?}");
    println!(
        "\nSTAGGER streams={streams} gap={gap} new={new} cancel={cancel} overlap={} steps={steps} \
         tokens={} passes={passes} rows={rows} enqueued={} used={} dropped={} wall_ms={wall_ms}",
        u8::from(o.on),
        tokens.iter().sum::<u32>(),
        o.enqueued,
        o.used,
        o.dropped
    );
}

/// The spec with the draft lane `OM_STEP_DRAFT` names, `off`, `lookup`,
/// `counted:N=C,...,after=C` in hundredths of a plain step or `counted`, whose
/// prices the driver measures when it opens and states (packet DRAFT-ON), or
/// `default`, the same as a server has it unasked, and the regulator as the
/// server starts it (`--regulator shadow`).
fn drafting(spec: &EngineSpec, sched: SchedulerConfig, lane: &str) -> (EngineSpec, DriveConfig) {
    let (mut spec, mut config, weights) = (spec.clone(), config(sched), unit_weights().unwrap());
    let source = match lane.strip_prefix("counted:") {
        Some(stated) => DraftSource::Counted(stated.parse().unwrap()),
        None if lane == "counted" => DraftSource::CountedAtOpen(None),
        None if lane == "default" => DraftLane::counted_where_cheap().source,
        None => DraftSource::Session,
    };
    let running = config.sched.max_running;
    config.regulator = if lane == "off" {
        regulator_policy(Mode::Shadow, running, weights).unwrap()
    } else {
        spec.draft = Some(DraftLane {
            length: DraftLength::MatchLength,
            source,
            efe_beta: None,
        });
        lane_regulator_policy(Mode::Shadow, 2 * running, weights).unwrap()
    };
    if ["counted", "default"].contains(&lane) {
        let logged = logged_entries(&config.sched, Mode::Shadow, config.sched_policy, None);
        let logged = logged.into_iter().filter_map(|(n, v)| Some((n, v?)));
        let entries = logged.map(|(n, v)| ActivationEntry::new(n, v, "test"));
        config.activation = Some(Activation::new(vec![], entries.collect()).unwrap());
        config.pipeline_depth = 1;
    }
    (spec, config)
}

/// Verify passes, drafts, accepted drafts.
fn drafts(driver: &Driver) -> (u64, u64, u64) {
    let tables = driver.lane_tables().unwrap_or_default();
    let rows = tables.cost.values();
    rows.fold((0, 0, 0), |a, r| {
        (a.0 + r.passes, a.1 + r.drafted, a.2 + r.accepted)
    })
}

/// Packet DRAFT-ON (evidence/metal4/draft-on/PREREG-3.txt; DRAFT-M1 and the
/// first run named one lane): the prompts of `OM_STEP_PROMPTS`,
/// `OM_STEP_STREAMS` at once (1 unless given), each until a token of
/// `OM_STEP_STOP` or `OM_STEP_NEW` tokens, under each lane `OM_STEP_DRAFT`
/// names, a driver a lane (`drafting`). The lanes answer a group in turn, and
/// the next group in the turned order, so that a machine whose speed drifts
/// does so for all. A line of how each driver opened, one a prompt with times
/// from its submission, and one of totals a lane, each with the lane's place
/// in `OM_STEP_DRAFT`, for scripts/bench/draft_read.py.
#[test]
#[ignore = "prints times"]
fn draft_stream() {
    let var = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name}"));
    let ids = |l: &str| -> Vec<u32> { l.split(' ').map(|t| t.parse().unwrap()).collect() };
    println!(); // the harness leaves its own line open
    let text = std::fs::read_to_string(var("OM_STEP_PROMPTS")).unwrap();
    let prompts: Vec<Vec<u32>> = text.lines().map(ids).collect();
    let (new, stop): (u32, _) = (
        var("OM_STEP_NEW").parse().unwrap(),
        ids(&var("OM_STEP_STOP")),
    );
    let (mut spec, identity) = attach(&PathBuf::from(var("OM_STEP_MODEL")));
    let Executor::Mlx(source) = &mut spec.executor else {
        unreachable!()
    };
    (source.overlap, source.state_residency) = (true, true);
    let streams: usize = std::env::var("OM_STEP_STREAMS").map_or(1, |n| n.parse().unwrap());
    // The server's page.
    let (n, longest) = (streams as u32, prompts.iter().map(Vec::len).max().unwrap());
    let pages = n * (longest as u32 + new).div_ceil(64);
    let mut lanes: Vec<(usize, Driver)> = Vec::new();
    for (at, lane) in var("OM_STEP_DRAFT").split(' ').enumerate() {
        let (spec, config) = drafting(&spec, sched(&spec, 64, pages, 6 * n, n), lane);
        let start = std::time::Instant::now();
        let driver = Driver::open(config, &spec, identity.clone()).unwrap();
        let said = driver.activation().and_then(|a| a.get("draft"));
        println!(
            "{{\"lane\": {at}, \"open_ns\": {}, \"draft\": {:?}, \"source\": {:?}}}",
            start.elapsed().as_nanos(),
            said.map_or("", |e| &e.value),
            said.map_or("", |e| &e.source)
        );
        lanes.push((at, driver));
    }
    for (group, asked) in prompts.chunks(streams).enumerate() {
        for (lane, driver) in &mut lanes {
            let (before, start) = (driver.stats().steps, std::time::Instant::now());
            for (i, prompt) in asked.iter().enumerate() {
                let mut request = request(group * streams + i, prompt.clone(), new);
                request.stop_tokens.clone_from(&stop);
                driver.submit(request).unwrap();
            }
            let mut out = vec![(Vec::new(), Vec::new()); asked.len()];
            while !driver.core().is_idle() {
                driver.step().unwrap();
                let now = start.elapsed().as_nanos();
                for (id, token) in driver.take_produced() {
                    let (tokens, at) = &mut out[(id as usize - 1) % streams];
                    tokens.push(token);
                    at.push(now);
                }
            }
            driver.run_until_idle().unwrap();
            let steps = driver.stats().steps - before;
            for (i, (tokens, at)) in out.iter().enumerate() {
                println!(
                    "{{\"lane\": {lane}, \"prompt\": {}, \"tokens\": {tokens:?}, \"at_ns\": {at:?}, \"steps\": {steps}}}",
                    group * streams + i
                );
            }
        }
        lanes.reverse();
    }
    for (lane, driver) in &lanes {
        let (passes, drafted, accepted) = drafts(driver);
        println!("{{\"lane\": {lane}, \"passes\": {passes}, \"drafted\": {drafted}, \"accepted\": {accepted}}}");
    }
}

/// Packet DRAFT-M1: with the real weights `lane` changes no token, and after
/// every step the recurrent state is the one plain steps leave at that
/// position. `ahead`: with the next step enqueued behind each. Returns the
/// steps the lane's run took from there.
fn a_lane_changes_nothing(lane: &str, ahead: bool) -> Option<u64> {
    let Some(dir) = std::env::var_os("OM_MLX_MODEL_4BIT").map(PathBuf::from) else {
        println!("not run (OM_MLX_MODEL_4BIT unset)");
        return None;
    };
    let (mut spec, identity) = attach(&dir);
    let Executor::Mlx(source) = &mut spec.executor else {
        unreachable!()
    };
    (source.overlap, source.state_residency) = (ahead, ahead);
    // A text that repeats, asked twice, so that some drafts are right.
    let said = [passage(0, 12), passage(0, 12), passage(0, 6)].concat();
    let run = |lane: &str| {
        let clock = std::time::Instant::now();
        let (spec, config) = drafting(&spec, sched(&spec, PAGE, 6, 6, 1), lane);
        let mut driver = Driver::open(config, &spec, identity.clone()).unwrap();
        let mut tokens = Vec::new();
        for i in 0..2 {
            driver.submit(request(i, said.clone(), 16)).unwrap();
            driver.run_until_idle().unwrap();
            tokens.push(driver.take_produced().into_iter().map(|p| p.1).collect());
        }
        let log = driver.core_log().unwrap();
        // By where the next step of the request begins.
        let mut states: BTreeMap<(u64, u32), Digest32> = BTreeMap::new();
        for id in 1..=2 {
            let steps: Vec<_> = steps_of(&log, id).map(StepReceipt::body).collect();
            for pair in steps.windows(2) {
                let Reported::Value(Some(state)) = pair[0].state_after else {
                    panic!("a step without its state's digest");
                };
                states.insert((id, pair[1].position_start), state);
            }
        }
        let (drafts, used) = (drafts(&driver), driver.overlap().unwrap().used);
        if let Some(said) = driver.activation().and_then(|a| a.get("draft")) {
            println!("{lane}: {} ({})", said.value, said.source);
        }
        println!(
            "{lane}: ahead={used} (passes, drafted, accepted)={drafts:?} in {:?}",
            clock.elapsed()
        );
        (tokens, states, drafts, used)
    };
    let (tokens, states, none, plain): (Vec<Vec<u32>>, _, _, _) = run("off");
    assert_eq!(plain > 0, ahead);
    let (got, after, drafts, used) = run(lane);
    assert_eq!(got, tokens);
    assert!(after.iter().all(|(at, state)| states[at] == *state));
    assert_eq!(none, (0, 0, 0));
    // At prices of its own the lane may find that no pass pays here.
    assert!(lane == "counted" || (after.len() < states.len() && drafts.2 > 0));
    Some(used)
}

#[test]
fn the_lookup_lane_changes_no_token_and_no_state_of_the_4bit_model() {
    // It drafts wherever the text repeats, so that few steps follow a plain one.
    a_lane_changes_nothing("lookup", true);
}

#[test]
fn the_counted_lane_changes_no_token_and_no_state_of_the_4bit_model() {
    let used = a_lane_changes_nothing("counted:7=260,3=180,1=127,after=0", false);
    assert!(used.is_none_or(|n| n == 0));
}

#[test]
fn the_counted_lane_at_prices_it_measured_changes_nothing_of_the_4bit_model() {
    a_lane_changes_nothing("counted", true);
}

#[test]
fn the_counted_lane_beside_steps_ahead_changes_nothing_of_the_4bit_model() {
    let used = a_lane_changes_nothing("counted:7=260,3=180,1=127,after=36", true);
    assert!(used.is_none_or(|n| n > 0));
}

/// Packet PIECE-SERVE: how long the streams already replying wait while a
/// prompt is read beside them, by the length of its pieces. The first three
/// lines of `OM_STEP_PROMPTS`, cut to 128 ids, reply; once each has 16 tokens
/// the last line arrives whole. `OM_WAIT_PIECES` names the lengths (64 is one
/// page a piece, the plan before pieces). One pass is not read, then
/// `OM_WAIT_ROUNDS` in order and in reverse by turns. The scheduler's plan is
/// the server's: pages of 64, the budget one piece and a row for each other
/// stream, the prompt one span, the step overlapped.
#[test]
#[ignore = "prints times"]
fn piece_wait() {
    const PAGE: u32 = 64;
    const NEW: u32 = 160;
    let path = std::env::var_os("OM_STEP_PROMPTS").expect("OM_STEP_PROMPTS names the prompts");
    let mut prompts: Vec<Vec<u32>> = std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| l.split(' ').map(|t| t.parse().unwrap()).collect())
        .collect();
    let late = prompts.pop().unwrap();
    prompts.truncate(3);
    assert_eq!(prompts.len(), 3, "three prompts and the one that arrives");
    let pieces: Vec<u32> = std::env::var("OM_WAIT_PIECES").map_or(vec![64, 256, 512], |v| {
        v.split(' ').map(|n| n.parse().unwrap()).collect()
    });
    let rounds: usize = std::env::var("OM_WAIT_ROUNDS").map_or(4, |n| n.parse().unwrap());
    let dir = PathBuf::from(std::env::var_os("OM_STEP_MODEL").expect("OM_STEP_MODEL"));
    let (mut spec, identity) = attach(&dir);
    let Executor::Mlx(source) = &mut spec.executor else {
        unreachable!()
    };
    (source.overlap, source.state_residency) = (true, true);
    let pages = 4 * (late.len() as u32 + NEW).div_ceil(PAGE);
    // For each length: first token, median and longest gap while the prompt
    // is read, the time those streams lost, and the median gap before it.
    let mut seen: BTreeMap<u32, [Vec<f64>; 5]> = BTreeMap::new();
    let mut texts: BTreeMap<u32, Vec<Vec<u32>>> = BTreeMap::new();
    println!();
    for round in 0..=rounds {
        let mut order = pieces.clone();
        if round % 2 == 0 {
            order.reverse();
        }
        for piece in order {
            let mut plan = sched(&spec, PAGE, pages, 24, 4);
            if piece > PAGE {
                plan.piece_tokens = Some(piece);
                plan.token_budget = plan.token_budget.max(piece + 3);
            }
            let typed = plan.piece_tokens.is_some();
            let mut driver = Driver::open(config(plan), &spec, identity.clone()).unwrap();
            let submit = |driver: &mut Driver, i: usize, ids: Vec<u32>, new: u32| {
                let end = ids.len() as u32;
                let request = request(i, ids, new);
                if typed {
                    let span = Span {
                        kind: SpanKind::Span,
                        start: 0,
                        end,
                    };
                    driver.submit_typed(request, vec![span]).unwrap();
                } else {
                    driver.submit(request).unwrap();
                }
            };
            for (i, p) in prompts.iter().enumerate() {
                submit(&mut driver, i, p[..128].to_vec(), NEW);
            }
            let start = std::time::Instant::now();
            let mut out = vec![(Vec::new(), Vec::new()); 4];
            let mut arrived = None;
            while !driver.core().is_idle() {
                if arrived.is_none() && out[..3].iter().all(|(t, _)| t.len() >= 16) {
                    submit(&mut driver, 3, late.clone(), 16);
                    arrived = Some(start.elapsed().as_secs_f64() * 1e3);
                }
                driver.step().unwrap();
                let at = start.elapsed().as_secs_f64() * 1e3;
                for (id, token) in driver.take_produced() {
                    out[id as usize - 1].0.push(token);
                    out[id as usize - 1].1.push(at);
                }
            }
            driver.run_until_idle().unwrap();
            let arrived = arrived.expect("the late prompt arrived");
            let first = out[3].1[0];
            let gaps = |from: f64, to: f64| -> Vec<f64> {
                out[..3]
                    .iter()
                    .flat_map(|(_, at)| at.windows(2))
                    .filter(|w| w[1] > from && w[1] <= to)
                    .map(|w| w[1] - w[0])
                    .collect()
            };
            let (before, during) = (median(gaps(out[2].1[4], arrived)), gaps(arrived, first));
            assert!(
                out[..3].iter().all(|(_, at)| *at.last().unwrap() > first),
                "a stream ended before the late prompt was read"
            );
            let lost = (during.iter().sum::<f64>() - before * during.len() as f64) / 3.0;
            let most = during.iter().copied().fold(0.0, f64::max);
            let got = [first - arrived, median(during), most, lost, before];
            println!("WAIT round={round} piece={piece} {got:.1?}");
            if round > 0 {
                let row = seen.entry(piece).or_default();
                for (to, v) in row.iter_mut().zip(got) {
                    to.push(v);
                }
            }
            let text: Vec<Vec<u32>> = out.into_iter().map(|(t, _)| t).collect();
            let had = texts.entry(piece).or_insert_with(|| text.clone());
            assert_eq!(*had, text, "piece {piece}: other tokens in another round");
        }
    }
    for (piece, row) in seen {
        let [first, mid, most, lost, before] = row.map(median);
        let same = |i: usize| texts[&piece][i] == texts[&pieces[0]][i];
        println!(
            "WAIT-SUMMARY prompt={} piece={piece} first_token_ms={first:.1} gap_before_ms={before:.1} \
             gap_during_ms={mid:.1} longest_gap_ms={most:.1} lost_a_stream_ms={lost:.1} \
             replying_same={} late_same={}",
            late.len(),
            (0..3).all(same),
            same(3)
        );
    }
}

/// As long as the driver's own thread works before the pass of a prompt taken
/// back (PR-RESTORE-PARTS): nothing runs on the GPU meanwhile.
const PAUSE: std::time::Duration = std::time::Duration::from_millis(1200);

/// What the machine does with memory, for the log.
fn memory(when: &str) {
    if let Ok(out) = std::process::Command::new("vm_stat").output() {
        let text = String::from_utf8_lossy(&out.stdout);
        let line: Vec<&str> = text.lines().skip(1).collect();
        eprintln!("VM {when} {}", line.join(" "));
    }
}

/// PR-RESTORE-PARTS (evidence/metal4/restore-parts/PREREG.txt), PR-REUSE-M1's test: what a prompt read
/// before costs when it comes again with 16 ids more. Arms, a fresh driver
/// each: `read256` reads it whole in pieces of 256 (main's default); `kept`
/// has its pages and state in memory; `ssd` had them spilled and takes them
/// back; `ssd-idle` does so once the writer has nothing left to write. The
/// plan is the one the server makes for `--prefix dag --checkpoint-stride 1
/// --max-running 2`.
#[test]
#[ignore = "prints times"]
fn reuse_and_restore() {
    const PAGE: u32 = 64;
    const NEW: u32 = 16;
    const ARMS: [&str; 4] = ["kept", "kept-store", "ssd", "ssd-store"];
    let raw = std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../evidence/m1/paged-sdpa/token_ids_32784.u32"),
    )
    .unwrap();
    let ids: Vec<u32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let rounds: usize = std::env::var("OM_REUSE_ROUNDS").map_or(8, |n| n.parse().unwrap());
    let lengths: Vec<usize> = std::env::var("OM_REUSE_LENGTHS")
        .map_or(vec![128, 512, 1024, 2048], |v| {
            v.split(' ').map(|n| n.parse().unwrap()).collect()
        });
    let only = std::env::var("OM_REUSE_ARMS").ok();
    let dir = PathBuf::from(std::env::var_os("OM_STEP_MODEL").expect("OM_STEP_MODEL"));
    let (mut spec, identity) = attach(&dir);
    let Executor::Mlx(source) = &mut spec.executor else {
        unreachable!()
    };
    (source.overlap, source.state_residency) = (true, true);
    source.settings.profile = true;
    let scratch = std::env::temp_dir().join(format!("om-reuse-{}", std::process::id()));
    println!();
    for length in lengths {
        let load = length.max(1024);
        let context = (load + 256) as u32;
        let context_pages = context.div_ceil(PAGE);
        let mut texts: BTreeMap<&str, Vec<u32>> = BTreeMap::new();
        for round in 0..=rounds {
            let mut order: Vec<&str> = ARMS
                .into_iter()
                .filter(|a| only.as_ref().is_none_or(|o| o.split(' ').any(|n| n == *a)))
                .collect();
            let arms = order.len();
            order.rotate_left(round % arms);
            if round % 2 == 1 {
                order.reverse();
            }
            for arm in order {
                let _ = std::fs::remove_dir_all(&scratch);
                std::fs::create_dir_all(&scratch).unwrap();
                let reuse = !arm.starts_with("read");
                let mut plan = sched(&spec, PAGE, 2 * context_pages, 2 * (2 + context_pages), 2);
                if reuse {
                    plan.prefix_cache = true;
                    plan.prefix_index = om_sched::PrefixIndex::Dag;
                    plan.checkpoint_stride = Some(1);
                    plan.spill_snapshots = arm.starts_with("ssd");
                } else {
                    plan.snapshot_count = 4;
                    plan.checkpoint_stride = Some(context_pages);
                }
                if arm == "read256" {
                    plan.piece_tokens = Some(256);
                    plan.token_budget = 257;
                }
                // The way before OWN-STATE, for the arms named so: the engine looks for this file.
                let way = PathBuf::from(std::env::var_os("OM_PROBE_STATE_FROM_STORE").unwrap());
                let _ = std::fs::remove_file(&way);
                if arm.ends_with("-store") {
                    std::fs::write(&way, "").unwrap();
                }
                let mut driver = Driver::open(config(plan), &spec, identity.clone()).unwrap();
                if arm.starts_with("ssd") {
                    driver
                        .attach_restore_points(&scratch.join("points"))
                        .unwrap();
                }
                let typed = true;
                let submit = |driver: &mut Driver, i: usize, ids: &[u32], new: u32| {
                    if !typed {
                        return driver.submit(request(i, ids.to_vec(), new)).unwrap();
                    }
                    // As a chat comes back: what was read before, then the new turn.
                    let old = if i >= 5 { length } else { ids.len() };
                    let spans = [(0, old), (old, ids.len())]
                        .into_iter()
                        .filter(|(from, to)| from < to)
                        .map(|(from, to)| Span {
                            kind: SpanKind::Span,
                            start: from as u32,
                            end: to as u32,
                        })
                        .collect();
                    driver
                        .submit_typed(request(i, ids.to_vec(), new), spans)
                        .unwrap();
                };
                let idle = |driver: &mut Driver| {
                    while !driver.core().is_idle() {
                        driver.step().unwrap();
                    }
                    driver.run_until_idle().unwrap();
                    driver.take_produced();
                };
                submit(&mut driver, 0, &ids[..length], 1);
                idle(&mut driver);
                let clock = std::time::Instant::now();
                if arm.starts_with("ssd") {
                    for i in 0..4 {
                        let at = 8192 + i * 4096;
                        submit(&mut driver, 1 + i, &ids[at..at + load], 1);
                    }
                    idle(&mut driver);
                }
                let load_ms = clock.elapsed().as_secs_f64() * 1e3;
                memory("before");
                let before = driver.core().stats();
                let unwritten = driver.restore_unwritten();
                om_drive::parts::take();
                eprintln!("ASK length={length} round={round} arm={arm} what=first");
                let clock = std::time::Instant::now();
                submit(&mut driver, 5, &ids[..length + 16], NEW);
                let (mut tokens, mut first) = (Vec::new(), 0.0);
                let (mut parts, mut at_first) = (BTreeMap::new(), before);
                while !driver.core().is_idle() {
                    driver.step().unwrap();
                    for (id, token) in driver.take_produced() {
                        assert_eq!(id, 6);
                        if tokens.is_empty() {
                            first = clock.elapsed().as_secs_f64() * 1e3;
                            parts = om_drive::parts::take();
                            at_first = driver.core().stats();
                        }
                        tokens.push(token);
                    }
                }
                driver.run_until_idle().unwrap();
                eprintln!("DONE");
                memory("after");
                // The same prompt a second time, in memory now: at once, and after the
                // writer has nothing left and nothing has run for a while.
                for (i, what) in [(6, "again"), (7, "again-pause")] {
                    if i == 7 {
                        driver.flush_restore_points().unwrap();
                        std::thread::sleep(PAUSE);
                    }
                    om_drive::parts::take();
                    eprintln!("ASK length={length} round={round} arm={arm} what={what}");
                    let clock = std::time::Instant::now();
                    submit(&mut driver, i, &ids[..length + 16], NEW);
                    let mut first = None;
                    while !driver.core().is_idle() {
                        driver.step().unwrap();
                        for (_, token) in driver.take_produced() {
                            if first.is_none() {
                                assert_eq!(token, tokens[0]);
                                let parts = om_drive::parts::take();
                                let wait = parts.get("wait").map_or(0.0, |p| p.0 as f64 / 1e6);
                                first = Some((clock.elapsed().as_secs_f64() * 1e3, wait));
                            }
                        }
                    }
                    driver.run_until_idle().unwrap();
                    eprintln!("DONE");
                    let (ms, wait) = first.unwrap();
                    println!("WAIT length={length} round={round} arm={arm} what={what} first_ms={ms:.1} wait={wait:.2}");
                }
                driver.check_conservation().unwrap();
                let hit = driver
                    .take_ended()
                    .iter()
                    .find_map(|e| match &e.outcome {
                        Outcome::Completed(c) if e.request == 6 => Some(c.prefix_hit_tokens),
                        _ => None,
                    })
                    .expect("the prompt that came again was answered");
                let after = driver.core().stats();
                let (mut spill, mut back, mut disk) = (0.0, 0.0, 0);
                if let Some(times) = driver.restore_times() {
                    for t in times {
                        let ms = t.nanos as f64 / 1e6;
                        if t.spill {
                            spill += ms;
                        } else {
                            back += ms;
                        }
                    }
                    disk = driver.restore_stats().unwrap().peak_bytes;
                }
                println!(
                    "REUSE length={length} round={round} arm={arm} first_ms={first:.1} hit={hit} \
                     load_ms={load_ms:.1} evicted_pages={} evicted_states={} spilled_pages={} \
                     spilled_states={} restored_pages={} restored_states={} spill_ms={spill:.1} \
                     restore_ms={back:.1} disk={disk}",
                    before.evicted_pages,
                    before.evicted_snapshots,
                    before.spilled_pages,
                    before.spilled_snapshots,
                    after.restored_pages,
                    after.restored_snapshots,
                );
                if arm.starts_with("ssd") && round == 0 {
                    let record = driver.finish(&scratch.join("run")).unwrap();
                    let v = om_drive::verify_run(&record.dir, record.digest, &spec, None);
                    println!("REPLAY length={length} {:?}", v.map(|v| v.plans_rerun));
                }
                let parts: Vec<String> = parts
                    .iter()
                    .map(|(name, (ns, n))| format!("{name}={:.2}/{n}", *ns as f64 / 1e6))
                    .collect();
                println!(
                    "PARTS length={length} round={round} arm={arm} first_ms={first:.1} \
                     unwritten={unwritten} spilled_before_first={} {}",
                    at_first.spilled_snapshots - before.spilled_snapshots,
                    parts.join(" ")
                );
                let had = texts.entry(arm).or_insert_with(|| tokens.clone());
                if *had != tokens {
                    println!("OTHER-TOKENS length={length} round={round} arm={arm} {tokens:?}");
                }
            }
        }
        for arm in ARMS.into_iter().filter(|a| texts.contains_key(a)) {
            println!(
                "TOKENS length={length} arm={arm} as_read256={:?} {:?}",
                texts.get("read256").map(|t| *t == texts[arm]),
                texts[arm]
            );
        }
    }
    let _ = std::fs::remove_dir_all(&scratch);
    println!("REUSE-END");
}

/// What a load holds and what each pass takes (A1 to A4 of
/// evidence/crate-audit/om-intel/PREREG.txt). `OM_PLAN_LOAD` is
/// `streams,prompt tokens,new tokens`; pages and chunks are the server's 64
/// tokens. One load a process: MLX has one allocator and Linux one high mark.
#[test]
#[ignore = "prints memory and times"]
fn plan_cost() {
    const PAGE: u32 = 64;
    let load = std::env::var("OM_PLAN_LOAD").expect("OM_PLAN_LOAD=streams,prompt,new");
    let [streams, prompt, new] = load
        .split(',')
        .map(|n| n.parse::<u32>().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .expect("three numbers");
    let resident = |key: &str| -> u64 {
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        let line = status.lines().find(|l| l.starts_with(key)).unwrap();
        line.split_whitespace()
            .nth(1)
            .unwrap()
            .parse::<u64>()
            .unwrap()
            * 1024
    };
    let dir = PathBuf::from(std::env::var_os("OM_STEP_MODEL").expect("OM_STEP_MODEL"));
    let (spec, identity) = attach(&dir);
    let before = resident("VmRSS:");
    let mut spec = spec;
    let Executor::Mlx(source) = &mut spec.executor else {
        unreachable!()
    };
    (source.overlap, source.state_residency) = (true, true);
    let (pages, snapshots) = (streams * (prompt + new).div_ceil(PAGE), 2 * streams);
    let mut driver = Driver::open(
        config(sched(&spec, PAGE, pages, snapshots, streams)),
        &spec,
        identity,
    )
    .unwrap();
    let opened = driver.engine_mut().memory().unwrap();
    let (page_bytes, snapshot_bytes) = {
        let caps = driver.engine_mut().caps();
        (caps.page_bytes, caps.snapshot_bytes)
    };
    let text = held("held-c.u32", 0, 512);
    for i in 0..streams as usize {
        let ids = text.iter().copied().cycle().skip(200 * i);
        driver
            .submit(request(i, ids.take(prompt as usize).collect(), new))
            .unwrap();
    }
    let (mut steps, mut produced, mut kept) = (Vec::new(), Vec::new(), 0);
    while !driver.core().is_idle() {
        let start = std::time::Instant::now();
        driver.step().unwrap();
        steps.push(start.elapsed().as_nanos());
        produced.push(driver.take_produced().len());
        let m = driver.engine_mut().memory().unwrap();
        kept = kept.max(m.active_bytes + m.cache_bytes);
    }
    let end = driver.engine_mut().memory().unwrap();
    println!(
        "\nPLAN {{\"load\": \"{load}\", \"pages\": {pages}, \"snapshots\": {snapshots}, \
         \"page_bytes\": {page_bytes}, \"snapshot_bytes\": {snapshot_bytes}, \
         \"rss_before\": {before}, \"rss_high\": {}, \"opened\": \"{opened:?}\", \"end\": \"{end:?}\", \
         \"active_and_cache_most\": {kept}, \"step_ns\": {steps:?}, \"produced\": {produced:?}}}",
        resident("VmHWM:")
    );
}

/// Packet AIN-8 on the engine it is for: a service given a memory plan
/// reports what MLX's allocator showed, its replies are those of one given
/// none, and a reading costs under 1% of the shortest step. No reserve is
/// planned, so the need passes it and is said on stderr.
#[test]
fn the_8bit_run_reports_the_working_memory_it_needed() {
    let Some(dir) = std::env::var_os("OM_MLX_MODEL_8BIT") else {
        println!("not run: OM_MLX_MODEL_8BIT is unset");
        return;
    };
    let (mut spec, identity) = attach(Path::new(&dir));
    let Executor::Mlx(source) = &mut spec.executor else {
        unreachable!()
    };
    (source.overlap, source.state_residency) = (true, true);
    let config = || config(sched(&spec, PAGE, 2, 2, 1));
    let mut driver = Driver::open(config(), &spec, identity.clone()).unwrap();
    let caps = driver.engine_mut().caps();
    let (page_pool_bytes, snapshot_store_bytes) = (2 * caps.page_bytes, 2 * caps.snapshot_bytes);
    let opened = driver.engine_mut().memory().unwrap().active_bytes;
    let mut shortest = std::time::Duration::MAX;
    driver.submit(request(0, passage(0, 5), 6)).unwrap();
    while !driver.core().is_idle() {
        let start = std::time::Instant::now();
        driver.step().unwrap();
        shortest = shortest.min(start.elapsed());
    }
    let plan = PlannedMemory {
        weights_bytes: opened - page_pool_bytes - snapshot_store_bytes,
        page_pool_bytes,
        snapshot_store_bytes,
        states_outside_pool_bytes: 3 * caps.snapshot_bytes,
        working_reserve_bytes: 0,
    };
    let watch = MemoryWatch::new(PlannedMemory {
        working_reserve_bytes: u64::MAX,
        ..plan
    });
    const READINGS: u32 = 100_000;
    let start = std::time::Instant::now();
    for _ in 0..READINGS {
        watch.read(driver.engine_mut().memory());
    }
    let each = start.elapsed() / READINGS;
    println!("a reading {each:?}, the shortest step {shortest:?}");
    assert!(each * 100 < shortest);
    drop(driver);

    let serve = |memory| {
        let options = SpawnOptions {
            memory,
            ..Default::default()
        };
        let service =
            Service::spawn_with(config(), spec.clone(), identity.clone(), 4, options).unwrap();
        let handle = service.handle();
        let mut stream = handle
            .submit(SubmitSpec {
                prompt: passage(0, 5),
                max_new_tokens: 6,
                sampling: RequestSampling::Greedy,
                stop_tokens: Vec::new(),
                cache_salt: Vec::new(),
                deadline: None,
                spans: None,
                lane: Lane::interactive(),
            })
            .unwrap();
        let reply: Vec<u32> = std::iter::from_fn(|| stream.next_token()).collect();
        service.shutdown(ShutdownMode::Drain, None).unwrap();
        (reply, handle.memory().map(|m| m.report()))
    };
    let (plain, none) = serve(None);
    let (watched, report) = serve(Some(plan));
    assert_eq!(none, None);
    assert_eq!((plain.len(), &watched), (6, &plain));
    let seen = report.unwrap().seen.unwrap();
    let need = plan.need(seen.peak_active_bytes);
    println!("needed {need} bytes, {seen:?}");
    assert!(seen.peak_active_bytes > opened);
    assert!(plan.passes_reserve(need), "{need}");
}

/// Packet AIN-11, on the engine it is for: the pools a real open allocates in
/// each math, which are the bytes om-server plans with
/// (`each_math_is_planned_with_the_pools_the_engine_allocates`), and a plan
/// of the float pools refused by an engine opened in fixed point.
#[test]
fn the_8bit_engine_reports_the_pools_of_each_math() {
    let Some(dir) = std::env::var_os("OM_MLX_MODEL_8BIT") else {
        println!("not run: OM_MLX_MODEL_8BIT is unset");
        return;
    };
    const FLOAT: (u64, u64) = (786_432, 20_201_472);
    const FIXED: (u64, u64) = (1_579_008, 39_077_208);
    let (spec, identity) = attach(Path::new(&dir));
    let open = |math, (page, state): (u64, u64)| {
        let mut spec = spec.clone();
        let Executor::Mlx(source) = &mut spec.executor else {
            unreachable!()
        };
        source.math = math;
        let options = SpawnOptions {
            memory: Some(PlannedMemory {
                weights_bytes: 0,
                page_pool_bytes: 3 * page,
                snapshot_store_bytes: 2 * state,
                states_outside_pool_bytes: 0,
                working_reserve_bytes: u64::MAX,
            }),
            ..Default::default()
        };
        let config = config(sched(&spec, 64, 3, 2, 1));
        Service::spawn_with(config, spec, identity.clone(), 4, options)
    };
    for (math, pools) in [
        (Math::Library, FLOAT),
        (Math::Pinned, FLOAT),
        (Math::Exact, FLOAT),
        (Math::Fixed, FIXED),
    ] {
        let service = open(math, pools).unwrap_or_else(|e| panic!("{math:?}: {e}"));
        service.shutdown(ShutdownMode::Drain, None).unwrap();
    }
    for (math, wrong) in [
        (Math::Fixed, FLOAT),
        (Math::Fixed, (FIXED.0, FLOAT.1)),
        (Math::Library, FIXED),
    ] {
        let Err(e) = open(math, wrong) else {
            panic!("{math:?} was served with a plan of {wrong:?}");
        };
        println!("{math:?} planned as {wrong:?}: {e}");
        assert!(e.to_string().contains("drive.open: the memory plan"), "{e}");
    }
}
