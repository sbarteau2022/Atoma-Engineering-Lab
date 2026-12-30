//! The sample, the set on disk and the decision rule of PR-DECOUPLE-1 stage
//! (a). The rows and scores here are made up to reach each branch; no number
//! in this file is a measurement.
//!
//! Provenance: written in this repository (2026-12-29, packet T-6); no source
//! counterpart.

use om_ffread::capture::window;
use om_ffread::score::{
    percentile, random_units, relative, verdict, void_at, Layer, Score, FULL_STOP,
};
use om_ffread::set::{key, to_bf16, Sample, Set, Writer};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("om-ffread-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn the_sample_is_the_smallest_keys_whatever_the_order() {
    let all: Vec<(u64, u64)> = (0..7).flat_map(|w| (0..9).map(move |s| (w, s))).collect();
    let mut sorted = all.clone();
    sorted.sort_by_key(|(w, s)| key(5, *w, *s));
    let mut expected = sorted[..20].to_vec();
    expected.sort_unstable();
    for order in [all.clone(), all.iter().rev().copied().collect()] {
        let mut sample = Sample::new(5, 20).unwrap();
        let mut held = BTreeMap::new();
        for (w, s) in order {
            if let Some(slot) = sample.offer(w, s) {
                held.insert(slot, (w, s));
            }
        }
        assert_eq!(sample.seen, 63);
        let got = sample.finish().unwrap();
        // The slot of a kept candidate holds that candidate's rows still.
        assert!(got.iter().all(|(w, s, slot)| held[slot] == (*w, *s)));
        let got: Vec<_> = got.iter().map(|(w, s, _)| (*w, *s)).collect();
        assert_eq!(got, expected);
    }
    let mut short = Sample::new(5, 3).unwrap();
    short.offer(0, 0);
    assert!(short.finish().unwrap_err().contains("fewer candidates"));
}

#[test]
fn a_set_reads_back_and_an_edited_one_is_refused() {
    let dir = folder("set");
    let row = |w: u64, s: u64, l: usize| [w as f32, s as f32 + 0.5, -(l as f32)];
    let writer = Writer::create(&dir, 2, 3).unwrap();
    let mut sample = Sample::new(1, 4).unwrap();
    let mut tokens = BTreeMap::new();
    for (w, s) in (0..5).flat_map(|w| (0..2).map(move |s| (w, s))) {
        if let Some(slot) = sample.offer(w, s) {
            tokens.insert((w, s), 9);
            let rows: Vec<_> = (0..2).map(|l| (row(w, s, l), row(s, w, l))).collect();
            let rows = rows.iter().map(|(a, b)| (&a[..], &b[..]));
            writer.put(slot, rows).unwrap();
        }
    }
    writer
        .finish(&dir, "weights ab\nfirst 0\ncount 5\n", sample, &tokens)
        .unwrap();
    let index = std::fs::read_to_string(dir.join("index.txt")).unwrap();
    let set = Set::open(std::slice::from_ref(&dir), 4).unwrap();
    for (at, line) in index.lines().enumerate() {
        let f: Vec<u64> = line.split(' ').map(|v| v.parse().unwrap()).collect();
        for l in 0..2 {
            let (a, b) = set.row(l, at).unwrap();
            assert_eq!(a, row(f[0], f[1], l).map(f64::from));
            assert_eq!(b, row(f[1], f[0], l).map(f64::from));
        }
    }
    assert!(Set::open(std::slice::from_ref(&dir), 5)
        .unwrap_err()
        .contains("another number"));
    let twice = [dir.clone(), dir.clone()];
    assert!(Set::open(&twice, 8).unwrap_err().contains("share windows"));
    let file = dir.join("outputs.bf16");
    let mut bytes = std::fs::read(&file).unwrap();
    bytes[7] ^= 1;
    std::fs::write(&file, bytes).unwrap();
    assert!(Set::open(std::slice::from_ref(&dir), 4)
        .unwrap_err()
        .contains("outputs.bf16"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_value_bf16_does_not_hold_is_refused() {
    assert_eq!(to_bf16(&[1.5, -0.0]).unwrap(), [0xc0, 0x3f, 0x00, 0x80]);
    assert!(to_bf16(&[0.1]).is_err());
    assert!(to_bf16(&[f32::INFINITY]).is_err());
}

#[test]
fn the_percentile_is_the_nearest_rank() {
    let v: Vec<f64> = (1..=10_000).rev().map(f64::from).collect();
    assert_eq!(percentile(&v, 95).unwrap(), 9500.0);
    assert_eq!(percentile(&v, 50).unwrap(), 5000.0);
    assert_eq!(percentile(&[3.0, 1.0, 2.0], 50).unwrap(), 2.0);
    assert!(percentile(&[], 50).is_err());
    assert!(percentile(&[f64::NAN], 50).is_err());
}

#[test]
fn windows_and_random_units_are_fixed_by_their_arguments() {
    let ids: Vec<u32> = (0..11).collect();
    assert_eq!(window(&ids, 4, 2, 0).unwrap(), [0, 1, 2, 3]);
    assert_eq!(window(&ids, 4, 2, 1).unwrap(), [5, 6, 7, 8]);
    assert_eq!(window(&ids, 3, 3, 2).unwrap(), [7, 8, 9]);
    assert!(window(&ids, 4, 3, 0).is_err());
    assert!(window(&ids, 4, 2, 2).is_err());
    let a = random_units(7, 3, 100, 10);
    assert_eq!(a, random_units(7, 3, 100, 10));
    assert!(a.windows(2).all(|w| w[0] < w[1]) && a[9] < 100);
    assert_ne!(a, random_units(7, 4, 100, 10));
    assert_ne!(a, random_units(8, 3, 100, 10));
    assert_eq!(relative(&[3.0, 4.0], &[3.0, 0.0]).unwrap(), 4.0 / 3.0);
    assert!(relative(&[1.0], &[0.0]).is_err());
}

fn layer(gate: [f64; 3], random: f64, fewer_bits: f64) -> Layer {
    let s = |p95: f64, bytes: u64| Score {
        median: 0.0,
        p95,
        bytes,
    };
    Layer {
        full: s(0.005, 1200),
        fewer_bits: s(fewer_bits, 600),
        gate: gate
            .iter()
            .zip([800, 600, 500])
            .map(|(p, b)| s(*p, b))
            .collect(),
        random: vec![s(random, 100); 3],
    }
}

#[test]
fn a_layer_takes_its_cheapest_width_within_the_bound() {
    // The bound holds with equality; the narrowest width that meets it wins.
    assert_eq!(layer([0.01, 0.10, 0.11], 0.9, 0.9).passes_at(), Some(1));
    assert_eq!(layer([0.101, 0.2, 0.3], 0.9, 0.0).passes_at(), None);
    // A read that does not beat the random control does not pass.
    assert_eq!(layer([0.05, 0.05, 0.05], 0.05, 0.9).passes_at(), None);
    // Nor does one that saves no bytes.
    let mut dear = layer([0.05, 0.2, 0.3], 0.9, 0.9);
    dear.gate[0].bytes = 1200;
    assert_eq!(dear.passes_at(), None);
    // Fewer bits are no worse only on both counts.
    assert!(layer([0.01, 0.10, 0.11], 0.9, 0.10).dominated(1));
    assert!(!layer([0.01, 0.10, 0.11], 0.9, 0.11).dominated(1));
    assert!(!layer([0.01, 0.10, 0.09], 0.9, 0.0).dominated(2));
}

#[test]
fn one_passing_layer_passes_the_teacher_and_none_kills_it() {
    let (yes, no) = (layer([0.01, 0.2, 0.3], 0.9, 0.9), layer([0.2; 3], 0.9, 0.9));
    let text = verdict(&[no.clone(), yes]);
    assert!(text.contains("verdict layer 0 NO GAIN\nverdict layer 1 PASS K=1792"));
    assert!(text.ends_with(
        "stage-a PASS layers_passed 1 of 2 fewer_bits_no_worse 0 bytes_saved_a_token 400\n"
    ));
    assert!(verdict(&[no]).contains("stage-a NO GAIN layers_passed 0 of 1"));
}

#[test]
fn the_full_control_voids_the_stage_only_over_its_stop() {
    let s = |p95: f64| Score {
        median: 0.0,
        p95,
        bytes: 1200,
    };
    // At the stop the control stands; just over it, at any layer, the stage is void.
    assert_eq!(void_at(&[s(0.005), s(FULL_STOP)]), None);
    assert_eq!(void_at(&[s(0.005), s(0.0201), s(0.5)]), Some(1));
    assert_eq!(void_at(&[]), None);
}
