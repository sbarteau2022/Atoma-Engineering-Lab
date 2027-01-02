//! Provenance: written here. Private graph tests moved from src/hypercore.rs.

use super::*;

fn feed(core: &mut HyperCore, width: u32, context: u32, gap: u64, count: usize) {
    for _ in 0..count {
        core.observe(
            Some(Shape { width, context }),
            Sample {
                gap,
                wait: gap,
                ..Sample::default()
            },
        );
    }
}
#[test]
fn whole_path_history_is_bounded_local_and_expires() {
    let mut c = HyperCore::new(Digest32([1; 32]), None);
    feed(&mut c, 4, 700, 400, 130);
    feed(&mut c, 8, 900, 960, 130);
    assert_eq!(c.watch.read().unwrap().advice, Advice::InspectWait);
    feed(&mut c, 8, 900, 960, 16);
    assert_eq!(c.watch.read().unwrap().advice, Advice::CompareWidth(4));
    feed(&mut c, 8, 1025, 960, 146);
    assert_eq!(c.watch.read().unwrap().advice, Advice::InspectWait);
    feed(&mut c, 9, 900, 4, 1);
    assert!(c.watch.read().is_none());
    for _ in 0..=STALE {
        c.observe(None, Sample::default());
    }
    assert_eq!(c.routes().count(), 0);
    // An expired node starts again from its first sample.
    feed(&mut c, 8, 900, 960, 3);
    let s = c.watch.read().unwrap();
    assert_eq!((s.samples, s.observations), (1, 1));
    feed(&mut c, 8, 900, 960, 143);
    assert_eq!(c.watch.read().unwrap().advice, Advice::InspectWait);
    assert_eq!(c.watch.read().unwrap().samples, WINDOW);
}

#[test]
fn the_two_samples_at_a_boundary_are_left_out_and_a_short_window_has_no_p99() {
    let mut c = HyperCore::new(Digest32([1; 32]), None);
    for gap in [999, 5000, 100] {
        c.observe(
            Some(Shape {
                width: 2,
                context: 900,
            }),
            Sample {
                gap,
                ..Sample::default()
            },
        );
    }
    let s = c.watch.read().unwrap();
    assert_eq!((s.samples, s.mean_token_ns, s.p99_gap_ns), (1, 50, 0));
}

#[test]
fn writer_pressure_and_wait_are_separate_and_a_short_spike_is_not_a_switch() {
    let mut c = HyperCore::new(Digest32([1; 32]), None);
    for _ in 0..130 {
        c.observe(
            Some(Shape {
                width: 8,
                context: 900,
            }),
            Sample {
                gap: 100,
                wait: 10,
                record: 80,
                handoff: 60,
                checkpoint: 8,
                executor: Some(7),
            },
        );
    }
    let snapshot = c.watch.read().unwrap();
    assert_eq!(snapshot.advice, Advice::InspectWriter);
    assert_eq!(snapshot.handoff_ns, 60);
    assert_eq!(snapshot.executor_ns, Some(7));
    feed(&mut c, 8, 900, 10000, 1);
    feed(&mut c, 8, 900, 100, 15);
    assert!(!c.watch.read().unwrap().slowdown);
    feed(&mut c, 8, 900, 140, 32);
    let s = c.watch.read().unwrap();
    assert!(s.slowdown && !s.probe_qmv_twins);
    feed(&mut c, 8, 900, 100, 16);
    assert!(!c.watch.read().unwrap().slowdown);
}

#[test]
fn suggest_a_twin_experiment_only_for_a_bound_supported_shape() {
    use om_core::ir::{NotReportedReason, Reported};
    use om_engine_ir::kernel::{KernelVariant, Operation};
    let band = Band::of(Phase::Decode, 4, 900).unwrap();
    let kernels = StepKernels {
        binding: om_core::KernelBinding::new(vec![(
            band.id(),
            vec![KernelChoice {
                operation: Operation::Linear.id(),
                variant: KernelVariant::RtQmvRows.id(),
                bytes_read: Reported::NotReported(NotReportedReason::NoPerKernelCounters),
            }],
        )])
        .unwrap(),
        rule: PassRule::Rows { max: 8 },
    };
    for bits in [None, Some(4), Some(8)] {
        let mut c = HyperCore::new(Digest32([0; 32]), Some(kernels.clone()));
        c.metal_bits = bits;
        feed(&mut c, 4, 900, 100, 130);
        // Steady timing nominates nothing.
        assert!(!c.watch.read().unwrap().probe_qmv_twins);
        feed(&mut c, 4, 900, 130, 32);
        assert_eq!(c.watch.read().unwrap().probe_qmv_twins, bits == Some(4));
        feed(&mut c, 4, 1025, 130, 2);
        assert!(c.watch.read().is_none());
    }
    // A slowdown that the recorder explains is not a kernel question.
    let mut c = HyperCore::new(Digest32([0; 32]), Some(kernels));
    c.metal_bits = Some(4);
    for (gap, count) in [(100, 130), (130, 32)] {
        for _ in 0..count {
            c.observe(
                Some(Shape {
                    width: 4,
                    context: 900,
                }),
                Sample {
                    gap,
                    wait: 1,
                    record: gap,
                    ..Sample::default()
                },
            );
        }
    }
    let s = c.watch.read().unwrap();
    assert!(s.slowdown && s.advice == Advice::InspectRecord && !s.probe_qmv_twins);
}
