//! Provenance: written in this repository for the HyperCore overhead audit.
mod common;
use common::*;
use om_regulator::ir::regulator::Mode;
use std::time::Instant;

#[test]
#[ignore = "timing experiment on the CPU reference executor"]
fn full_step_ablation() {
    let fixture = Fixture::new(false);
    let mut oracle = None;
    for block in 0..9 {
        for mode in [false, true, true, false] {
            let mut d = open_serial(&fixture, Shape::small(), Mode::Shadow);
            let watch = d.hypercore().watch();
            if mode {
                watch.track_routes();
            } else {
                d.disable_observation_for_test();
            }
            let mut times = Vec::with_capacity(2048);
            for id in 1..=12 {
                d.submit(request(id, prompt(id as u32, 9), 64)).unwrap();
                while !d.core().is_idle() {
                    let t = Instant::now();
                    let step = d.step().unwrap();
                    let elapsed = t.elapsed().as_nanos();
                    assert!(step.plan_id.is_some());
                    times.push(elapsed);
                }
            }
            assert_eq!(!watch.history().is_empty(), mode);
            let tokens = d.take_produced();
            assert_eq!(tokens.len(), 12 * 64);
            assert_eq!(oracle.get_or_insert_with(|| tokens.clone()), &tokens);
            times.sort_unstable();
            println!(
                "STEP_AB {block} {mode} {} {} {}",
                times.len(),
                times.iter().sum::<u128>(),
                times[(times.len() - 1) * 99 / 100]
            );
        }
    }
}
