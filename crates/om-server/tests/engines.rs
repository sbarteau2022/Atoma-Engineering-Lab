//! Engines made while another one steps, on real weights (`mlx` feature;
//! finding F1 of `evidence/review/om-dag-2b-R15.txt`).
//!
//! `OM_MLX_MODEL_4BIT` names the 4-bit Qwen3.5-0.8B folder of R-030. With it
//! unset the test prints `not run` and checks nothing.
//!
//! One driver, overlapped step on, answers the same request again and again
//! on its own thread while this thread makes engines and drops them. Every
//! reply must be the one the driver gave before any other engine existed.
//! MLX keeps the streams of all engines in one map, and a stream made during
//! a step could end a reply early with `RT_INTERNAL`. Making more engines
//! than the process has streams also shows that a dropped engine gives its
//! stream back.
//!
//! Provenance: written in this repository (2026-12-17).

use om_drive::{
    regulator_policy, unit_weights, DriveConfig, Driver, EngineSpec, Executor, Outcome,
};
use om_ir::regulator::Mode;
use om_sched::types::{FinishReason, Request, RequestSampling, SchedulerConfig};
use om_server::mlx::{attach_checkpoint, plan, MlxConfig};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;

/// Engines made beside the working one: past `kMaxExecutors` (16) of
/// `rt_mlx_model_executor.cpp`, and past the sizes at which MLX's map grows.
const ENGINES: usize = 60;
const NEW_TOKENS: u32 = 12;

/// The first 70 tokens of a committed PR-MLX-3 text.
fn prompt() -> Vec<u32> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/m1/mlx3/held-out/held-c.u32");
    let raw = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    raw.as_chunks::<4>().0[..70]
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

fn open(spec: &EngineSpec, identity: &om_core::Identity, sched: &SchedulerConfig) -> Driver {
    let cfg = DriveConfig {
        sched: sched.clone(),
        regulator: regulator_policy(Mode::Off, sched.max_running, unit_weights().unwrap()).unwrap(),
        ms_per_tick: 1,
    };
    Driver::open(cfg, spec, identity.clone()).unwrap()
}

fn reply(d: &mut Driver, id: u64) -> (Vec<u32>, FinishReason) {
    d.submit(Request {
        id,
        prompt: prompt(),
        max_new_tokens: NEW_TOKENS,
        sampling: RequestSampling::Greedy,
        stop_tokens: Vec::new(),
        cache_salt: Vec::new(),
        deadline: None,
    })
    .unwrap();
    d.run_until_idle().unwrap();
    let ended = d.take_ended();
    assert_eq!(ended.len(), 1);
    let Outcome::Completed(c) = &ended[0].outcome else {
        panic!("{:?}", ended[0].outcome);
    };
    (c.tokens.clone(), c.reason)
}

#[test]
fn an_engine_made_while_another_steps_ends_no_reply() {
    let Some(dir) = std::env::var_os("OM_MLX_MODEL_4BIT").map(PathBuf::from) else {
        println!("not run (OM_MLX_MODEL_4BIT unset)");
        return;
    };
    let mut attached = attach_checkpoint(&dir).unwrap();
    let Executor::Mlx(source) = &mut attached.spec.executor else {
        panic!("the checkpoint is served by the MLX executor");
    };
    source.overlap = true;
    let (spec, identity) = (&attached.spec, &attached.identity);
    let cfg = MlxConfig {
        context_tokens: 128,
        max_running: Some(2),
        ..MlxConfig::default()
    };
    let sched = plan(
        &spec.model.facts(),
        attached.weights_bytes,
        Some(8 << 30),
        &cfg,
    )
    .unwrap();

    let stop = AtomicBool::new(false);
    std::thread::scope(|s| {
        let (ready_tx, ready) = channel();
        let (stop, sched) = (&stop, &sched);
        let working = s.spawn(move || {
            let mut d = open(spec, identity, sched);
            let alone = reply(&mut d, 1);
            assert_eq!(alone.1, FinishReason::Length);
            assert_eq!(alone.0.len(), NEW_TOKENS as usize);
            ready_tx.send(()).unwrap();
            let mut replies = 0u64;
            while !stop.load(Ordering::Relaxed) {
                replies += 1;
                let now = reply(&mut d, 1 + replies);
                assert_eq!(now, alone, "reply {replies} beside other engines");
            }
            let o = d.overlap().unwrap();
            assert!(o.on && o.used > 0, "{o:?}");
            replies
        });
        let mut made = 0;
        if ready.recv().is_ok() {
            while made < ENGINES && !working.is_finished() {
                drop(open(spec, identity, sched));
                made += 1;
            }
        }
        stop.store(true, Ordering::Relaxed);
        match working.join() {
            Ok(replies) => {
                println!("{replies} replies beside {made} engines made, all equal");
                assert_eq!(made, ENGINES);
                assert!(replies > 0);
            }
            Err(cause) => {
                println!("the working engine failed after {made} engines made");
                std::panic::resume_unwind(cause);
            }
        }
    });
}
