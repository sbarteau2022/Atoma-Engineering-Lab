//! What this machine's energy counters read over a few seconds, through the
//! same recorder `om-loop` starts (packet ENERGY-1). Run where a counter is
//! wanted (a Kaggle T4, GitHub's hosted machines):
//! `cargo run --release -p om-energy --example energy_check -- SECONDS`.
//!
//! Provenance: written in this repository (2026-12-28, packet ENERGY-1). No
//! source file is carried.
use om_energy::{Probe, Recorder};
use std::time::Duration;

fn main() {
    let secs: u64 = std::env::args()
        .nth(1)
        .map(|s| s.parse().expect("SECONDS is a whole number"))
        .unwrap_or(6);
    let probe = Probe::machine();
    let (sources, missing) = probe.discover();
    for s in &sources {
        println!("source: {:?} {} (range {} uJ)", s.kind, s.name, s.range);
    }
    for m in &missing {
        println!("missing: {m}");
    }
    let dir = std::env::temp_dir().join(format!("energy-check-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch folder");
    let r = Recorder::start(
        &dir,
        om_ir::digest::Digest32([0; 32]),
        probe,
        Duration::from_secs(1),
    )
    .expect("the recorder starts");
    std::thread::sleep(Duration::from_secs(secs));
    let head = r.stop().expect("the recorder closes");
    let e = om_energy::read(&dir)
        .expect("the log reads")
        .expect("a log");
    println!(
        "head: {head:?}, window: {:?} ns, closed: {}",
        e.window(),
        e.closed
    );
    for (i, s) in e.sources.iter().enumerate() {
        println!("used: {} {:?} uJ", s.name, e.used(i));
    }
    println!("total: {:?} uJ", e.total());
}
