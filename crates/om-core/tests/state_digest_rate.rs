//! How long the run record's per-step state work takes on this machine
//! (throughput gap assessment 2026-12-22, packet RECORD-COST-M1).
//!
//! Every recurrent step, the driver copies the sequence's snapshot into a
//! fresh `vec![0u8; n]` (om-engine-sys `Engine::read_snapshot`) and the log
//! writer digests it (`state_content_digest`, both schemes timed here, one
//! state alone and four at once on four threads). On
//! Qwen3.5-0.8B a snapshot is about 20 MB, so 4 streams move 80 MB through
//! both every step. This prints the two rates; it asserts nothing and is
//! ignored by default:
//!
//! `cargo test -p om-core --release --test state_digest_rate -- --ignored --nocapture`
//!
//! Provenance: written in this repository (2026-12-22). No source counterpart.

use om_core::digest::{state_content_digest, StateScheme, STATE_LEAF_BYTES};
use om_engine_sys::sha256_lanes;
use std::hint::black_box;
use std::time::Instant;

const SNAPSHOT_BYTES: usize = 20 * 1024 * 1024;
const ROUNDS: usize = 20;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[test]
#[ignore]
fn state_digest_rate() {
    let src: Vec<u8> = (0..SNAPSHOT_BYTES)
        .map(|i| ((i * 2654435761usize) >> 13) as u8)
        .collect();
    let mut copy_fresh = Vec::new();
    let mut copy_reused = Vec::new();
    let mut reused = vec![0u8; SNAPSHOT_BYTES];
    for _ in 0..ROUNDS {
        // As read_snapshot does today: a zeroed allocation, then the copy.
        let t = Instant::now();
        let mut out = vec![0u8; SNAPSHOT_BYTES];
        out.copy_from_slice(&src);
        black_box(&out);
        copy_fresh.push(t.elapsed().as_secs_f64() * 1e3);
        drop(out);
        // Into a buffer that is already mapped.
        let t = Instant::now();
        reused.copy_from_slice(&src);
        black_box(&reused);
        copy_reused.push(t.elapsed().as_secs_f64() * 1e3);
    }
    println!(
        "RECORD_COST snapshot_bytes={SNAPSHOT_BYTES} lanes={:?} copy_fresh_ms={:.3} copy_reused_ms={:.3}",
        sha256_lanes::lanes(),
        median(copy_fresh),
        median(copy_reused)
    );
    for scheme in [StateScheme::Whole, StateScheme::Leaves] {
        for at_once in [1, 4] {
            let times = (0..ROUNDS)
                .map(|_| {
                    let t = Instant::now();
                    std::thread::scope(|s| {
                        for _ in 0..at_once {
                            s.spawn(|| black_box(state_content_digest(scheme, &[&src])));
                        }
                    });
                    t.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            println!(
                "RECORD_COST scheme={scheme:?} at_once={at_once} digest_ms={:.2}",
                median(times)
            );
        }
    }
    // The leaves alone at every width this processor has, also where `lanes`
    // picks its SHA instructions: what a host without them would take.
    let (leaves, _) = src.as_chunks::<STATE_LEAF_BYTES>();
    let leaves: Vec<&[u8]> = leaves.iter().map(|l| &l[..]).collect();
    for n in sha256_lanes::widths() {
        for at_once in [1, 4] {
            let times = (0..ROUNDS)
                .map(|_| {
                    let t = Instant::now();
                    std::thread::scope(|s| {
                        for _ in 0..at_once {
                            s.spawn(|| black_box(sha256_lanes::sha256_each(n, &leaves).unwrap()));
                        }
                    });
                    t.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            println!(
                "RECORD_COST lanes={n} at_once={at_once} leaves_ms={:.2}",
                median(times)
            );
        }
    }
}
