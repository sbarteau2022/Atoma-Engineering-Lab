//! How long the run record's per-step state work takes on this machine
//! (throughput gap assessment 2026-12-22, packet RECORD-COST-M1).
//!
//! Every recurrent step, the driver copies the sequence's snapshot into a
//! fresh `vec![0u8; n]` (om-engine-sys `Engine::read_snapshot`) and the log
//! writer's one thread digests it (`state_content_digest`, SHA-256). On
//! Qwen3.5-0.8B a snapshot is about 20 MB, so 4 streams move 80 MB through
//! both every step. This prints the two rates; it asserts nothing and is
//! ignored by default:
//!
//! `cargo test -p om-core --release --test state_digest_rate -- --ignored --nocapture`
//!
//! Provenance: written in this repository (2026-12-22). No source counterpart.

use om_core::digest::state_content_digest;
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
    let mut digest = Vec::new();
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
        let t = Instant::now();
        black_box(state_content_digest(&src));
        digest.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let (f, r, d) = (median(copy_fresh), median(copy_reused), median(digest));
    let gb = SNAPSHOT_BYTES as f64 / 1e9;
    println!(
        "RECORD_COST snapshot_bytes={SNAPSHOT_BYTES} copy_fresh_ms={f:.3} copy_reused_ms={r:.3} \
         digest_ms={d:.3} digest_gb_s={:.2} per_step_4_streams: copy_ms={:.2} digest_ms={:.2}",
        gb / (d / 1e3),
        4.0 * f,
        4.0 * d
    );
}
