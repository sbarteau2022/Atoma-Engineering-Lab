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
use om_server::mlx::{attach_checkpoint, plan, Attached, MlxConfig};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;

/// Engines made beside the working one: past `kMaxExecutors` (16) of
/// `rt_mlx_model_executor.cpp`, and past the sizes at which MLX's map grows.
const ENGINES: usize = 120;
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

/// The checkpoint with the overlapped step on, and a small plan for it.
fn served(dir: &Path) -> (Attached, SchedulerConfig) {
    let mut attached = attach_checkpoint(dir).unwrap();
    let Executor::Mlx(source) = &mut attached.spec.executor else {
        panic!("the checkpoint is served by the MLX executor");
    };
    source.overlap = true;
    let cfg = MlxConfig {
        context_tokens: 128,
        max_running: Some(2),
        ..MlxConfig::default()
    };
    let sched = plan(
        &attached.spec.model.facts(),
        attached.weights_bytes,
        Some(8 << 30),
        &cfg,
    )
    .unwrap();
    (attached, sched)
}

/// Ends the working thread's loop, also when this thread panics.
struct Stop<'a>(&'a AtomicBool);

impl Drop for Stop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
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

/// The test above needs a stream made at the wrong moment, so it can miss the
/// fault. This one cannot: the engine's sources make such a stream at one
/// place, the pool filled before the first lease.
#[test]
fn the_engine_makes_its_streams_at_one_place() {
    let rt = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native/rt");
    let mut made = Vec::new();
    let mut files = 0;
    for entry in std::fs::read_dir(&rt).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap().to_owned();
        if ![".cpp", ".h", ".mm"].iter().any(|e| name.ends_with(e)) {
            continue;
        }
        files += 1;
        for line in std::fs::read_to_string(&path).unwrap().lines() {
            let code = line.split("//").next().unwrap();
            if ["new_stream(", "new_thread_unsafe_stream("]
                .iter()
                .any(|call| code.contains(call))
            {
                made.push(format!("{name}: {}", code.trim()));
            }
        }
    }
    assert!(files > 20, "{files} files read in {}", rt.display());
    assert_eq!(
        made,
        ["rt_mlx_model_executor.cpp: free.push_back(mx::new_thread_unsafe_stream(mx::Device(mx::Device::gpu)));"]
    );
}

#[test]
fn an_engine_made_while_another_steps_ends_no_reply() {
    let Some(dir) = std::env::var_os("OM_MLX_MODEL_4BIT").map(PathBuf::from) else {
        println!("not run (OM_MLX_MODEL_4BIT unset)");
        return;
    };
    let (attached, sched) = served(&dir);
    let (spec, identity) = (&attached.spec, &attached.identity);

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
                let why = d.last_failure().map(str::to_owned);
                if let FinishReason::Engine(status) = now.1 {
                    // Finding B3 of the same review: the status alone does
                    // not say what went wrong.
                    let why = why.expect("a failed sequence keeps the engine's words");
                    panic!("reply {replies} ended with engine status {status}: {why}");
                }
                assert_eq!(now, alone, "reply {replies} beside other engines");
                assert_eq!(why, None, "reply {replies}");
            }
            let o = d.overlap().unwrap();
            assert!(o.on && o.used > 0, "{o:?}");
            replies
        });
        let mut made = 0;
        {
            let _stop = Stop(stop);
            if ready.recv().is_ok() {
                while made < ENGINES && !working.is_finished() {
                    drop(open(spec, identity, sched));
                    made += 1;
                }
            }
        }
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
