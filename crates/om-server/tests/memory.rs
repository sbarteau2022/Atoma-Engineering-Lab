//! Packet MEM-1's gate, on real weights (`mlx` feature; ONE_MIND.md §8.4.22):
//! the freed buffers MLX keeps stay inside the reserve the memory plan states,
//! and bounding them changes no bit of any reply.
//!
//! `OM_MLX_MODEL_8BIT` and `OM_MLX_MODEL_4BIT` name the two Qwen3.5-0.8B
//! folders of R-030. With a variable unset its test prints `not run` and
//! checks nothing.
//!
//! The same plans run on an engine with MLX's default and then on engines with
//! a stated bound (1 GiB, 256 MiB, 64 MiB). `om_server::mlx::start` states none
//! yet: that waits on H-MEM-1. After every step MLX's allocator is
//! read (`Engine::memory`). MLX has one allocator per process, so the tests of
//! this file hold one lock and no engine outlives its run.
//!
//! Provenance: written in this repository (2026-12-19, packet MEM-1).

#[path = "common/device.rs"]
mod device;

use om_drive::{regulator_policy, unit_weights, DriveConfig, Driver, Executor};
use om_engine_sys::engine::{MemoryStats, PageId, Sample, SeqPlan, SnapshotId, StepPlan};
use om_regulator::ir::regulator::Mode;
use om_server::mlx::{attach_checkpoint, plan_sourced, MlxConfig};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Prompt lengths, none a multiple of another's pages: every piece a sequence
/// is fed in then meets a context length, and so buffer sizes, of its own.
const PROMPTS: [usize; 4] = [257, 1030, 2049, 3001];
/// Those and four more: as many sequences as the server runs by default. The
/// steps here hold one sequence each, so no pass is 8 wide.
const PROMPTS_AT_8: [usize; 8] = [257, 1030, 2049, 3001, 513, 1537, 2561, 769];
const DECODE: usize = 48;
const CONTEXT: u32 = 3072;

static ONE_ALLOCATOR: Mutex<()> = Mutex::new(());

/// `n` tokens of the committed PR-MLX-3 texts, repeated as needed.
fn passage(at: usize, n: usize) -> Vec<u32> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/m1/mlx3/held-out");
    let mut all = Vec::new();
    for name in ["held-c.u32", "held-d.u32"] {
        let path = dir.join(name);
        let raw = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        all.extend(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b)),
        );
    }
    all.into_iter().cycle().skip(at).take(n).collect()
}

/// What one run left: every token and logit, and the allocator after each step.
struct Ran {
    tokens: Vec<u32>,
    logits: Vec<u32>,
    memory: Vec<MemoryStats>,
    /// Nanoseconds each step took. Printed, never asserted: a time is read
    /// only from a sitting that met the machine's gates.
    step_ns: Vec<u128>,
}

fn run(dir: &Path, limit: Option<u64>, prompts: &[usize]) -> Ran {
    let mut attached = attach_checkpoint(dir).unwrap();
    let Executor::Mlx(source) = &mut attached.spec.executor else {
        panic!("not the MLX executor")
    };
    source.cache_limit_bytes = limit;
    let cfg = MlxConfig {
        context_tokens: CONTEXT,
        max_running: Some(prompts.len() as u32),
        ..MlxConfig::default()
    };
    let facts = attached.spec.model.facts();
    let sched = plan_sourced(
        &facts,
        &attached.facts,
        attached.weights_bytes,
        Some(&device::stated(8 << 30)),
        &cfg,
    )
    .unwrap()
    .sched;
    let page = sched.page_tokens;
    let drive = DriveConfig {
        regulator: regulator_policy(Mode::Off, sched.max_running, unit_weights().unwrap()).unwrap(),
        sched,
        ms_per_tick: 1,
        pipeline_depth: 1,
        length_history: om_drive::LengthHistory::Withheld,
        sched_policy: om_drive::SchedPolicy::FcfsLazyLru,
        step_cost: om_drive::StepCost::Reported,
        width_seeds: None,
        activation: None,
    };
    let mut driver = Driver::open(drive, &attached.spec, attached.identity.clone()).unwrap();
    let per = CONTEXT.div_ceil(page);
    let (mut tokens, mut logits, mut memory, mut step_ns) = (vec![], vec![], vec![], vec![]);
    let mut plans = 0;
    for (i, &n) in prompts.iter().enumerate() {
        let (mut next, mut context, mut step, mut replied) = (passage(20 * i, n), 0u32, 0u32, 0);
        while replied < DECODE {
            let take = next.len().min(page as usize);
            let fed: Vec<u32> = next.drain(..take).collect();
            let last = next.is_empty();
            // The driver allocates both pools once, so every slot is of generation 1.
            let snap = |s: u32| SnapshotId {
                index: 2 * i as u32 + s % 2,
                generation: 1,
            };
            plans += 1;
            let started = std::time::Instant::now();
            let out = driver
                .engine_mut()
                .run(&StepPlan {
                    plan_id: plans,
                    seqs: vec![SeqPlan {
                        seq_id: 1 + i as u64,
                        context_len: context,
                        tokens: fed,
                        pages: (0..(context + take as u32).div_ceil(page))
                            .map(|p| PageId {
                                index: i as u32 * per + p,
                                generation: 1,
                            })
                            .collect(),
                        snapshot_in: (context > 0).then(|| snap(step + 1)),
                        snapshot_out: Some(snap(step)),
                        sample: Sample::Greedy,
                        emit_logits: last,
                    }],
                })
                .unwrap();
            step_ns.push(started.elapsed().as_nanos());
            assert_eq!((out.seqs[0].status, out.seqs[0].tokens.len()), (0, 1));
            context += take as u32;
            step += 1;
            if last {
                let token = out.seqs[0].tokens[0];
                tokens.push(token);
                logits.extend(out.logits.iter().map(|v| v.to_bits()));
                next.push(token);
                replied += 1;
            }
            memory.push(driver.engine_mut().memory().unwrap());
        }
    }
    Ran {
        tokens,
        logits,
        memory,
        step_ns,
    }
}

fn report(what: &str, ran: &Ran) -> u64 {
    let most = |f: fn(&MemoryStats) -> u64| ran.memory.iter().map(f).max().unwrap();
    let mib = |b: u64| b as f64 / (1 << 20) as f64;
    let (first, last) = (ran.memory[0], ran.memory[ran.memory.len() - 1]);
    println!(
        "{what}: steps={} active first={:.1} last={:.1} MiB, cache first={:.1} last={:.1} most={:.1} MiB, \
         active+cache most={:.1} MiB, limit={:?}",
        ran.memory.len(),
        mib(first.active_bytes),
        mib(last.active_bytes),
        mib(first.cache_bytes),
        mib(last.cache_bytes),
        mib(most(|m| m.cache_bytes)),
        mib(most(|m| m.active_bytes + m.cache_bytes)),
        last.cache_limit_bytes
    );
    let mut ns = ran.step_ns.clone();
    ns.sort_unstable();
    println!(
        "{what}: median step {:.2} ms (not a timed sitting)",
        ns[ns.len() / 2] as f64 / 1e6
    );
    most(|m| m.cache_bytes)
}

fn the_cache_stays_inside_the_reserve(variable: &str, prompts: &[usize]) {
    let Some(dir) = std::env::var_os(variable).map(PathBuf::from) else {
        println!("not run ({variable} unset)");
        return;
    };
    let _one = ONE_ALLOCATOR.lock().unwrap_or_else(|e| e.into_inner());
    let open = run(&dir, None, prompts);
    report(&format!("{variable} default"), &open);
    for limit in [1u64 << 30, 256 << 20, 64 << 20] {
        let bounded = run(&dir, Some(limit), prompts);
        let most = report(&format!("{variable} limit {} MiB", limit >> 20), &bounded);
        assert!(bounded
            .memory
            .iter()
            .all(|m| m.cache_limit_bytes == Some(limit)));
        assert_eq!(bounded.tokens, open.tokens, "{variable}: a token changed");
        assert!(
            bounded.logits == open.logits,
            "{variable}: a logit's bits changed"
        );
        println!(
            "{variable} limit {} MiB: most/limit={:.3}",
            limit >> 20,
            most as f64 / limit as f64
        );
    }
}

#[test]
fn the_8bit_checkpoint_keeps_its_cache_inside_the_reserve() {
    the_cache_stays_inside_the_reserve("OM_MLX_MODEL_8BIT", &PROMPTS);
}

#[test]
fn the_4bit_checkpoint_keeps_its_cache_inside_the_reserve() {
    the_cache_stays_inside_the_reserve("OM_MLX_MODEL_4BIT", &PROMPTS);
}

#[test]
fn at_8_sequences_the_8bit_checkpoint_keeps_its_cache_inside_the_reserve() {
    the_cache_stays_inside_the_reserve("OM_MLX_MODEL_8BIT", &PROMPTS_AT_8);
}

#[test]
fn at_8_sequences_the_4bit_checkpoint_keeps_its_cache_inside_the_reserve() {
    the_cache_stays_inside_the_reserve("OM_MLX_MODEL_4BIT", &PROMPTS_AT_8);
}
