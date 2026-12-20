//! MC-1-M1 steps 2 and 3 (ONE_MIND.md, packet MC-1): open the engine on a PROVEN checkpoint; the scratch executor
//! writes its resident norm, conv1d, A_log and dt_bias weights to $MC1_DUMP. Usage: mc1-chk <dir> [plant-gated]
#[allow(unused_mut)]
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut at = om_server::mlx::attach_checkpoint(std::path::Path::new(&a[1])).unwrap();
    let cfg = om_server::mlx::MlxConfig { context_tokens: 256, max_running: Some(2), ..Default::default() };
    let sched = om_server::mlx::plan(&at.spec.model.facts(), &at.facts, at.weights_bytes, Some(8 << 30), &cfg).unwrap();
    #[cfg(feature = "pr")]
    if let om_drive::Executor::Mlx(m) = &mut at.spec.executor {
        println!("discovered: {:?}", m.weights.conventions);
        if a.get(2).is_some() { m.weights.conventions.norm_offsets.gated = 1.0; println!("planted: gated offset 1"); }
    }
    let c = om_drive::DriveConfig {
        regulator: om_drive::regulator_policy(om_ir::regulator::Mode::Off, sched.max_running, om_drive::unit_weights().unwrap()).unwrap(),
        sched, ms_per_tick: 1, pipeline_depth: 1,
        #[cfg(feature = "lh")]
        length_history: om_drive::LengthHistory::Withheld,
    };
    match om_drive::Driver::open(c, &at.spec, at.identity.clone()) {
        Ok(_) => println!("engine OPENED"),
        Err(e) => println!("engine REFUSED: {e}"),
    }
}
