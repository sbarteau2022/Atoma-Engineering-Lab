//! Finding F2 of `evidence/review/t-a-R15.txt`, on real weights (`mlx`
//! feature; ONE_MIND.md §8.4.12, packet T-A): an acting regulator on the MLX
//! engine refuses a scheduler decision with two options, by name.
//!
//! `OM_MLX_MODEL_4BIT` names the Qwen3.5-0.8B folder of R-030. With it unset
//! the test prints `not run` and checks nothing.
//!
//! The decision is a real one: a second request arrives while the first is
//! generating, so admission has two options (admit it, or hold it). On the
//! served executor only the default is in the lossless set. The gate's own
//! unit test is in `om-drive/tests/acting.rs`; this one fails if a decision
//! point of the driver goes around the gate, or if the driver does not know
//! which executor it opened.
//!
//! Provenance: written in this repository (2026-12-16, with packet S-7b).

#[path = "common/device.rs"]
mod device;

use om_drive::{regulator_policy, unit_weights, DriveConfig, Driver, Outcome};
use om_ir::regulator::Mode;
use om_sched::types::{Request, RequestSampling};
use om_server::mlx::{attach_checkpoint, plan_sourced, MlxConfig};
use std::path::{Path, PathBuf};

/// `n` tokens of a committed PR-MLX-3 text.
fn passage(at: usize, n: usize) -> Vec<u32> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/m1/mlx3/held-out/held-c.u32");
    let raw = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    raw.as_chunks::<4>().0[at..at + n]
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

fn request(id: u64, prompt: Vec<u32>) -> Request {
    Request {
        id,
        prompt,
        max_new_tokens: 8,
        sampling: RequestSampling::Greedy,
        stop_tokens: Vec::new(),
        cache_salt: Vec::new(),
        deadline: None,
        lane: om_sched::types::Lane::interactive(),
    }
}

#[test]
fn acting_on_the_mlx_engine_refuses_a_two_option_admission_by_name() {
    let Some(dir) = std::env::var_os("OM_MLX_MODEL_4BIT").map(PathBuf::from) else {
        println!("not run (OM_MLX_MODEL_4BIT unset)");
        return;
    };
    let attached = attach_checkpoint(&dir).unwrap();
    let cfg = MlxConfig {
        context_tokens: 128,
        max_running: Some(2),
        ..MlxConfig::default()
    };
    let sched = plan_sourced(
        &attached.spec.model.facts(),
        &attached.facts,
        attached.weights_bytes,
        Some(&device::stated(8 << 30)),
        &cfg,
    )
    .unwrap()
    .sched;
    let open = |mode| {
        let cfg = DriveConfig {
            regulator: regulator_policy(mode, sched.max_running, unit_weights().unwrap()).unwrap(),
            sched: sched.clone(),
            ms_per_tick: 1,
            pipeline_depth: 1,
            length_history: om_drive::LengthHistory::Withheld,
            sched_policy: om_drive::SchedPolicy::FcfsLazyLru,
            step_cost: om_drive::StepCost::Reported,
            width_seeds: None,
            activation: None,
        };
        let mut d = Driver::open(cfg, &attached.spec, attached.identity.clone()).unwrap();
        // Alone, the first request offers no choice, and Acting serves it.
        d.submit(request(1, passage(0, 20))).unwrap();
        while d.stats().tokens_out < 2 {
            d.step().unwrap();
        }
        d
    };

    let mut d = open(Mode::Acting);
    let steps = d.stats().steps;
    let said = d
        .submit(request(2, passage(100, 20)))
        .map(drop)
        .and_then(|()| d.step().map(drop))
        .unwrap_err()
        .to_string();
    for part in [
        "drive.acting: ",
        "point=Admission",
        "option=1",
        "executor=mlx",
    ] {
        assert!(said.contains(part), "no {part:?} in: {said}");
    }
    assert_eq!(d.stats().steps, steps, "no step ran after the refusal");
    println!("{said}");

    // Shadow meets the same decision, keeps the default and serves both.
    let mut d = open(Mode::Shadow);
    d.submit(request(2, passage(100, 20))).unwrap();
    d.run_until_idle().unwrap();
    let ended = d.take_ended();
    assert_eq!(ended.len(), 2);
    for e in &ended {
        let Outcome::Completed(c) = &e.outcome else {
            panic!("{:?}", e.outcome);
        };
        assert_eq!(c.tokens.len(), 8);
    }
}
