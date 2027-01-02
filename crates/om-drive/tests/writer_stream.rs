//! Issue 348: one arm of the paired writer benchmark, on the real weights
//! (`mlx` feature). A measurement, not a check: ignored, run by
//! `scripts/bench/writer_pairs.py`, which reads its lines.
//!
//! Requests come in closed waves of `OM_WRITER_WIDTH`, journaled with a
//! checkpoint at every step. The clock runs from the first submission until
//! the closed run is on the disk: the writer's drain, the last sync and the
//! five logs are inside it. A wave nobody times runs first, in a run of its
//! own, so that both arms start with their kernels built.
//!
//! For a separate diagnostic, OM_WRITER_BOUNDARY=on, guard or off sets overlap
//! and records cumulative overlap counters after every step. These lines
//! add work inside the measurement. Leave it unset for the writer gate.
//!
//! Provenance: written in this repository.
#![cfg(feature = "mlx")]

mod mlx_fixture;
use mlx_fixture::{attach, held};

use om_core::CoreLog;
use om_drive::{regulator_policy, unit_weights, DriveConfig, Driver, EngineSpec};
use om_drive::{Executor, ShutdownMode};
use om_ir::digest::Digest32;
use om_regulator::ir::regulator::Mode;
use om_sched::types::{Lane, Request, RequestSampling, SchedulerConfig};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::time::Instant;

const PAGE: u32 = 64;

fn var(name: &str, or: u32) -> u32 {
    std::env::var(name).map_or(or, |v| v.parse().unwrap())
}

fn config(spec: &EngineSpec, width: u32, pages: u32) -> DriveConfig {
    let sched = SchedulerConfig {
        prompt_end_states: false,
        piece_tokens: None,
        resume_value: false,
        byte_budget: None,
        page_tokens: PAGE,
        page_count: pages,
        snapshot_count: 6 * width,
        vocab_size: spec.model.vocab_size,
        has_recurrent: true,
        mode: om_sched::determinism::Mode::Deterministic,
        max_running: width,
        max_seqs_per_step: width,
        token_budget: width * PAGE,
        prefill_chunk: PAGE,
        prefix_cache: false,
        spill_snapshots: false,
        max_waiting: 8,
        prefix_index: om_sched::PrefixIndex::Pages,
        checkpoint_stride: Some(3),
    };
    DriveConfig {
        regulator: regulator_policy(Mode::Off, width, unit_weights().unwrap()).unwrap(),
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

/// Serves `waves` waves into `run`; prints when `say`.
fn serve(
    mut driver: Driver,
    width: u32,
    waves: u32,
    prompt: u32,
    new: u32,
    run: &Path,
    say: bool,
) -> Digest32 {
    let trace = say && std::env::var_os("OM_WRITER_BOUNDARY").is_some();
    let startup = std::env::var("OM_WRITER_PREFILL").unwrap_or_default();
    match startup.as_str() {
        "pipeline" => driver.enable_prefill_pipeline().unwrap(),
        "" | "serial" => {}
        _ => panic!("unknown prefill arm"),
    }
    let watch = driver.hypercore().watch();
    let arm = std::env::var("OM_WRITER_OBSERVER").unwrap_or_default();
    match arm.as_str() {
        "disabled" => driver.disable_observation_for_test(),
        "mirror" => watch.track_routes(),
        "" => {}
        _ => panic!("unknown observer arm"),
    }
    driver.attach_journal(run, 1).unwrap();
    let mut tokens = Sha256::new();
    let mut delivered = 0u64;
    let start = Instant::now();
    let now = || start.elapsed().as_nanos();
    let mut lines = Vec::new();
    for wave in 0..waves {
        let mut waiting = Vec::new();
        for i in 0..width {
            let id = u64::from(wave * width + i) + 1;
            // Eight prompts, the same in every wave and at both widths.
            let ids = held("held-c.u32", (i % 8) as usize * 55, prompt as usize);
            waiting.push((id, now()));
            driver
                .submit(Request {
                    id,
                    prompt: ids,
                    max_new_tokens: new,
                    sampling: RequestSampling::Greedy,
                    stop_tokens: Vec::new(),
                    cache_salt: Vec::new(),
                    deadline: None,
                    lane: Lane::interactive(),
                })
                .unwrap();
        }
        let mut step = 0;
        while !driver.core().is_idle() {
            driver.step().unwrap();
            let (at, handoff, got) = (now(), driver.handoff_ns(), driver.take_produced());
            if trace {
                let o = driver.overlap().unwrap();
                lines.push(format!(
                    "BOUNDARY wave={wave} step={step} on={} held={} enqueued={} used={} dropped={}",
                    o.on, o.held, o.enqueued, o.used, o.dropped
                ));
                step += 1;
            }
            for (id, token) in &got {
                tokens.update(id.to_le_bytes());
                tokens.update(token.to_le_bytes());
                if let Some(k) = waiting.iter().position(|(w, _)| w == id) {
                    lines.push(format!("TTFT wave={wave} id={id} ns={}", at - waiting[k].1));
                    waiting.swap_remove(k);
                }
            }
            delivered += got.len() as u64;
            lines.push(format!(
                "STEP wave={wave} at_ns={at} tokens={} handoff_ns={handoff}",
                got.len()
            ));
        }
        assert!(waiting.is_empty(), "a request of wave {wave} got no token");
    }
    let pipelined = (!startup.is_empty()).then(|| driver.prefill_pipelined().unwrap());
    driver.shutdown(ShutdownMode::Drain).unwrap();
    let closed = driver.finish(run).unwrap();
    let wall = now();
    if let Some(count) = pipelined.filter(|_| say) {
        let times = om_times::read(run).unwrap().unwrap();
        let mut peak = None;
        let mut step = 0;
        for frame in &times.frames {
            match &frame.what {
                om_times::What::Memory(held) => peak = peak.max(held.peak),
                om_times::What::Stages { stages: s, .. } => {
                    println!(
                        "COST step={step} wait={} record={} journal={}",
                        s.wait, s.record, s.journal
                    );
                    step += 1;
                }
                _ => {}
            }
        }
        println!(
            "PREFILL arm={startup} pipelined={count} peak={}",
            peak.unwrap_or(0)
        );
    }
    if say && !arm.is_empty() {
        let routes = watch.history().len();
        assert_eq!(routes > 0, arm == "mirror");
        println!("OBSERVER arm={arm} routes={routes}");
    }
    // Off the clock. A receipt's own digest leaves its times out; the log's
    // head covers them, so it differs between any two runs.
    let core = std::fs::read(run.join(om_drive::run::FILE_CORE)).unwrap();
    let core = CoreLog::decode_verified(&core, closed.manifest.heads.core).unwrap();
    let mut receipts = Sha256::new();
    for entry in core.entries() {
        receipts.update(entry.digest().0);
    }
    if say {
        for line in lines {
            println!("{line}");
        }
        println!(
            "DONE width={width} waves={waves} completions={} tokens={delivered} wall_ns={wall} tokens_sha256={:x} receipts={} receipts_sha256={:x} manifest={}",
            waves * width,
            tokens.finalize(),
            core.entries().len(),
            receipts.finalize(),
            closed.digest,
        );
    }
    closed.digest
}

#[test]
#[ignore = "one arm of a measurement: scripts/bench/writer_pairs.py runs it"]
fn writer_stream() {
    let dir = PathBuf::from(std::env::var_os("OM_WRITER_MODEL").expect("OM_WRITER_MODEL"));
    let run = PathBuf::from(std::env::var_os("OM_WRITER_RUN").expect("OM_WRITER_RUN"));
    let (width, prompt, new) = (
        var("OM_WRITER_WIDTH", 8),
        var("OM_WRITER_PROMPT", 64),
        var("OM_WRITER_NEW", 64),
    );
    let waves = var("OM_WRITER_COMPLETIONS", 128).div_ceil(width);
    println!();
    let (mut spec, identity) = attach(&dir);
    let Executor::Mlx(source) = &mut spec.executor else {
        unreachable!()
    };
    source.overlap = match std::env::var("OM_WRITER_BOUNDARY").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("on" | "guard") => true,
        Ok("off") => false,
        _ => panic!("OM_WRITER_BOUNDARY must be on, guard or off"),
    };
    source.state_residency = true;
    let pages = width * (prompt + new).div_ceil(PAGE) + width;
    // Keep the pool identical as the diagnostic crosses position 128.
    let pages = if std::env::var_os("OM_WRITER_BOUNDARY").is_some() {
        pages.max(4 * width)
    } else {
        pages
    };
    let open = || {
        let mut driver =
            Driver::open(config(&spec, width, pages), &spec, identity.clone()).unwrap();
        if std::env::var("OM_WRITER_BOUNDARY").as_deref() == Ok("guard") {
            driver.enable_terminal_guard().unwrap();
        }
        driver
    };
    serve(
        open(),
        width,
        1,
        prompt,
        new.min(16),
        &run.join("warm"),
        false,
    );
    let timed = run.join("timed");
    let digest = serve(open(), width, waves, prompt, new, &timed, true);
    // Off the clock and off by default: the run is computed again and compared.
    if var("OM_WRITER_VERIFY", 0) == 1 {
        om_drive::verify_run(&timed, digest, &spec, None).unwrap();
        println!("VERIFIED manifest={digest}");
    }
}
