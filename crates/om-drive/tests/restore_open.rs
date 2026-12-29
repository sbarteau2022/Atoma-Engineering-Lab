//! Packet MEM-1: what a start costs when the folder of restore points holds
//! an earlier run's checkpoints (evidence/memory-audit/PREREG-MEM-1.txt).
//!
//! Provenance: written in this repository, 2026-12-25.

use om_drive::restore::RestoreStore;
use std::time::Instant;

/// `cargo test --release -p om-drive --test restore_open -- --ignored --nocapture`
#[test]
#[ignore = "a measurement: writes 650 MB"]
fn what_a_start_costs_with_an_earlier_runs_checkpoints() {
    const STATE: usize = 20_201_472;
    const FILES: u8 = 32;
    let dir = std::env::temp_dir().join(format!("om-restore-open-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let empty = Instant::now();
    let mut s = RestoreStore::open(&dir).unwrap();
    println!("start with an empty folder: {:?}", empty.elapsed());
    let mut bytes = vec![0u8; STATE];
    for i in 0..FILES {
        bytes.fill(i);
        s.spill(&[i; 32], bytes.clone()).unwrap();
    }
    drop(s);
    let held = Instant::now();
    let s = RestoreStore::open(&dir).unwrap();
    println!("start with {FILES} checkpoints: {:?}", held.elapsed());
    drop(s);
    let left: u64 = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".snap"))
        .map(|e| e.metadata().unwrap().len())
        .sum();
    println!("bytes of checkpoints left: {left}");
    let _ = std::fs::remove_dir_all(&dir);
}
