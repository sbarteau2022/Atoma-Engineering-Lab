//! Packet MC-1, MC-1-M1 step 3, on real weights (`mlx` feature; ONE_MIND.md
//! §8.4.19): an offset planted on one norm role after discovery is refused
//! when the engine is opened, naming the convention and both values. At
//! `d10255b` the M1 found it refused only by `H-KERNEL-PIN-01`, which names
//! neither the offset nor the role.
//!
//! `OM_MLX_MODEL_8BIT` and `OM_MLX_MODEL_4BIT` name the two Qwen3.5-0.8B
//! folders of R-030. With a variable unset its test prints `not run` and
//! checks nothing.
//!
//! Provenance: written in this repository (2026-12-19, packet MC-1).

use om_drive::{regulator_policy, unit_weights, DriveConfig, Driver, Executor};
use om_regulator::ir::regulator::Mode;
use om_server::mlx::{attach_checkpoint, plan_sourced, MlxConfig};
use std::path::PathBuf;

#[path = "common/device.rs"]
mod device;

fn planted_gated_offset_is_refused(variable: &str) {
    let Some(dir) = std::env::var_os(variable).map(PathBuf::from) else {
        println!("not run ({variable} unset)");
        return;
    };
    let mut attached = attach_checkpoint(&dir).unwrap();
    let cfg = MlxConfig {
        context_tokens: 256,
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
    let drive = || DriveConfig {
        regulator: regulator_policy(Mode::Off, sched.max_running, unit_weights().unwrap()).unwrap(),
        sched: sched.clone(),
        ms_per_tick: 1,
        pipeline_depth: 1,
        length_history: om_drive::LengthHistory::Withheld,
        sched_policy: om_drive::SchedPolicy::FcfsLazyLru,
        step_cost: om_drive::StepCost::Reported,
        width_seeds: None,
        activation: None,
    };
    // As discovered, the engine opens.
    if let Err(e) = Driver::open(drive(), &attached.spec, attached.identity.clone()) {
        panic!("{e}");
    }
    let Executor::Mlx(source) = &mut attached.spec.executor else {
        panic!("attach_checkpoint gave another executor");
    };
    assert_eq!(source.weights.conventions.norm_offsets.gated, 0.0);
    source.weights.conventions.norm_offsets.gated = 1.0;
    let said = match Driver::open(drive(), &attached.spec, attached.identity.clone()) {
        Ok(_) => panic!("a planted gated offset was accepted"),
        Err(e) => e.to_string(),
    };
    assert!(
        said.starts_with(
            "core.mlx: the weight conventions handed to the engine are not the ones discovery \
             stated"
        ) && said.contains("convention=norm_offset[gated], handed=1, stated=0")
            && !said.contains("H-KERNEL-PIN-01"),
        "{said}"
    );
}

#[test]
fn a_planted_gated_offset_is_refused_by_name_on_the_8bit_checkpoint() {
    planted_gated_offset_is_refused("OM_MLX_MODEL_8BIT");
}

#[test]
fn a_planted_gated_offset_is_refused_by_name_on_the_4bit_checkpoint() {
    planted_gated_offset_is_refused("OM_MLX_MODEL_4BIT");
}
