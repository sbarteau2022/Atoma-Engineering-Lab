// Provenance: written in this repository for HyperCore, 2027-01-02.
use super::*;

#[test]
#[ignore = "requires M1 trace on stdin and an optimized build"]
fn observation_cost() {
    use std::{hint::black_box, time::Instant};
    let mut last = 0;
    let gaps: Vec<_> = std::io::stdin()
        .lines()
        .map_while(Result::ok)
        .filter_map(|l| {
            l.strip_prefix("STEP wave=0 at_ns=")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        })
        .map(|t| {
            let gap = t - last;
            last = t;
            gap
        })
        .skip(2)
        .collect();
    assert!(gaps.len() > 16);
    let shape = Some(Shape {
        width: 4,
        context: 900,
    });
    let mut c = HyperCore::new(Digest32([1; 32]), None);
    c.watch.track_routes();
    for i in 0..22 {
        let start = Instant::now();
        for gap in gaps.iter().cycle().take(500_000) {
            let sample = black_box(Sample {
                gap: *gap,
                wait: *gap,
                ..Sample::default()
            });
            if i % 2 == 0 {
                black_box((shape, sample));
            } else {
                black_box(&mut c).observe(shape, sample);
            }
        }
        println!(
            "block {i} ps/step {}",
            start.elapsed().as_nanos() * 1000 / 500_000
        );
    }
    black_box(c);
}

#[test]
fn invalidation_survives_a_busy_reader_and_history_never_blocks_publish() {
    let mut c = HyperCore::new(Digest32::ZERO, None);
    let watch = c.watch();
    watch.track_routes();
    let shape = Some(Shape {
        width: 1,
        context: 1,
    });
    let sample = Sample {
        gap: 100,
        ..Sample::default()
    };
    for _ in 0..3 {
        c.observe(shape, sample);
    }
    assert!(watch.read().is_some());
    let busy = watch.0.latest.lock().unwrap();
    c.observe(None, sample);
    drop(busy);
    assert!(watch.read().is_none());
    let held = watch.0.history.get().unwrap()[0].lock().unwrap();
    for _ in 0..17 {
        c.observe(shape, sample);
    }
    assert_eq!(watch.read().unwrap().observations, 16);
    drop(held);
    assert_eq!(watch.history()[0].observations, 1);
    for _ in 0..16 {
        c.observe(shape, sample);
    }
    assert_eq!(watch.history()[0].observations, 32);
}

#[test]
fn rolling_estimates_match_sorted_reference_after_eviction() {
    let mut node = Node::new();
    let band = Band::of(Phase::Decode, 4, 100).unwrap();
    let mut reference = Slowdown::default();
    let mut seq = Vec::new();
    for i in 1..=8192_u64 {
        let gap = match i % 11 {
            0 => u64::MAX,
            1..=4 => 77,
            _ => i * i % 997 + 1,
        };
        seq.push(gap);
        node.push(
            i,
            Sample {
                gap,
                ..Sample::default()
            },
        );
        if i != 1 && i % 16 != 0 {
            continue;
        }
        let s = node.measure(4, band, 0);
        let mut all = seq[seq.len().saturating_sub(128)..].to_vec();
        assert_eq!(
            s.mean_token_ns,
            (all.iter().map(|g| u128::from(*g)).sum::<u128>() / all.len() as u128 / 4) as u64
        );
        if all.len() == 128 {
            let (before, recent) = all.split_at_mut(112);
            before.sort_unstable();
            recent.sort_unstable();
            assert_eq!(s.slowdown, reference.update(before[56], recent[8]));
            all.sort_unstable();
            assert_eq!(s.p99_gap_ns, all[125]);
        } else {
            assert_eq!(s.p99_gap_ns, 0);
        }
    }
}

#[test]
fn departures_break_same_width_runs_and_age_other_routes() {
    let mut core = HyperCore::new(Digest32::ZERO, None);
    let shape = Some(Shape {
        width: 1,
        context: 900,
    });
    let sample = Sample {
        gap: 10,
        ..Sample::default()
    };
    for _ in 0..3 {
        core.observe(shape, sample);
    }
    core.depart(shape);
    assert_eq!(core.watch.read().unwrap().mean_token_ns, 10);
    for _ in 0..2 {
        core.observe(
            shape,
            Sample {
                gap: 9999,
                ..sample
            },
        );
    }
    assert!(core.watch.read().is_none());
    for _ in 0..15 {
        core.observe(shape, sample);
    }
    assert_eq!(core.watch.read().unwrap().mean_token_ns, 10);
    core.depart(Some(Shape {
        width: 2,
        context: 900,
    }));
    assert!(core.watch.read().is_none());
    for _ in 0..STALE {
        core.depart(None);
    }
    assert_eq!(core.routes().count(), 0);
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
