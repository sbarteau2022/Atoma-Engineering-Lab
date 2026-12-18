//! A measurement, not a gate: how many rows per second indexing writes. It
//! asserts nothing about speed (no bound was preregistered); it prints the
//! numbers and checks only that what was written is what the folders say.
//!
//! `cargo test -p om-telemetry --release --test suite throughput -- --nocapture`
//! prints them. `OM_TELEMETRY_BENCH_RUNS` sets how many run folders (default
//! 100; each is a real loop run with a real process call).
//!
//! Provenance: written in this repository (packet OBS-1, 2026-12-18).

use super::kit::*;
use om_telemetry::{index_all, project_folder, verify};
use std::path::Path;
use std::time::Instant;

#[test]
fn indexing_rate_in_rows_per_second() {
    let runs: usize = std::env::var("OM_TELEMETRY_BENCH_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(100);
    let root = TempDir::new("throughput");
    let mut folders = Vec::new();
    for i in 0..runs {
        let scenario = if i % 2 == 0 {
            echo_then_finish(root.path(), &format!("r{i}"))
        } else {
            retries_and_refusals(root.path(), &format!("r{i}"))
        };
        folders.push(scenario);
    }
    // Each folder is its own run: both scenarios call a process, and the
    // process executor's identity names its working directory.
    let refs: Vec<&Path> = folders.iter().map(|p| p.as_path()).collect();

    let t = Instant::now();
    let mut rows = 0usize;
    for f in &refs {
        rows += project_folder(f).unwrap().row_count();
    }
    let project = t.elapsed();

    let db = root.path().join("t.db");
    let t = Instant::now();
    let done = index_all(&refs, &db).unwrap();
    let total = t.elapsed();
    let written: usize = done.iter().filter(|d| d.written).map(|d| d.rows).sum();
    let distinct = done.iter().filter(|d| d.written).count();

    let t = Instant::now();
    let proved = verify(&db, &refs).unwrap();
    let verifying = t.elapsed();

    let rate = |n: usize, d: std::time::Duration| n as f64 / d.as_secs_f64();
    println!(
        "om-telemetry throughput: {runs} folders, {distinct} distinct runs, {written} rows written ({rows} rows projected from all folders)"
    );
    println!(
        "  project (verify chain + rows, no file): {:.3} s, {:.0} rows/s",
        project.as_secs_f64(),
        rate(rows, project)
    );
    println!(
        "  index_all (verify chain + rows + one transaction per run, first time): {:.3} s, {:.0} rows/s of rows written",
        total.as_secs_f64(),
        rate(written, total)
    );
    println!(
        "  verify (project every folder again + read the file + compare): {:.3} s, {:.0} rows/s",
        verifying.as_secs_f64(),
        rate(proved.rows, verifying)
    );
    assert_eq!(proved.runs, distinct);
}
