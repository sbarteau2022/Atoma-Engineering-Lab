//! MIND-G6: what the embedded mind costs (ONE_MIND.md §3.5.4). Measured, no
//! bound preregistered. Ignored by default; run by hand in release:
//!
//! `cargo test -p om-mind --features surreal --release --test cost -- --ignored --nocapture g6_cost_at_2079`
//! and then the same with `g6_cost_at_100000`: one size a process, since the
//! memory high-water mark is the process's.
//!
//! Prints, for 2,079 atoms (the source's largest mind) and 100,000 atoms: the
//! time to mint them (batches of 1,000, a trajectory per batch), the time to
//! open the mind again (load and check every bucket, build the view), the
//! resident memory high-water mark of the process, and the size on disk.
//!
//! Provenance: written in this repository (packet MIND-1, 2026-12-22) for
//! MIND-G6 of ONE_MIND.md §3.5.4.

#![cfg(feature = "surreal")]

use om_ir::harness::Digest32;
use om_mind::{Address, AtomClass, Mind, MindConfig, MintAtom};
use std::time::Instant;

fn vm_hwm_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse().ok())
        })
        .unwrap_or(0)
}

fn du(path: &std::path::Path) -> u64 {
    let mut total = 0;
    if let Ok(rd) = std::fs::read_dir(path) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                total += du(&p);
            } else if let Ok(m) = e.metadata() {
                total += m.len();
            }
        }
    }
    total
}

fn measure(n: usize) {
    let dir = std::env::temp_dir().join(format!("om-mind-cost-{n}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cfg = MindConfig {
        dir: dir.clone(),
        home: None,
    };
    let t = Instant::now();
    {
        let (mut m, _) = Mind::open(&cfg).unwrap();
        let mut made = 0usize;
        let mut batch_no = 0u32;
        while made < n {
            let k = (n - made).min(1000);
            let atoms: Vec<MintAtom> = (0..k)
                .map(|i| MintAtom {
                    class: AtomClass::Hidden,
                    payload: format!("cost-{n}-{}", made + i).into_bytes(),
                    address: Address::UNPLACED,
                })
                .collect();
            let mut run = [0u8; 32];
            run[..4].copy_from_slice(&batch_no.to_le_bytes());
            m.mint(Digest32(run), Digest32([7; 32]), &atoms, true)
                .unwrap();
            made += k;
            batch_no += 1;
        }
    }
    let mint_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let (m, rep) = Mind::open(&cfg).unwrap();
    let open_s = t.elapsed().as_secs_f64();
    assert_eq!(rep.atoms, n);
    assert!(rep.refused.is_empty());
    println!(
        "MIND-G6 atoms={n} mint_s={mint_s:.2} open_s={open_s:.3} buckets_read={} \
         vm_hwm_mib={:.1} store_mib={:.1} blobs_mib={:.1} digest={}",
        rep.buckets_read,
        vm_hwm_kib() as f64 / 1024.0,
        du(&dir.join("store")) as f64 / 1_048_576.0,
        du(&dir.join("blobs")) as f64 / 1_048_576.0,
        rep.digest
    );
    drop(m);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "MIND-G6 measurement; run by hand in release"]
fn g6_cost_at_2079_atoms() {
    measure(2079);
}

#[test]
#[ignore = "MIND-G6 measurement; run by hand in release"]
fn g6_cost_at_100000_atoms() {
    measure(100_000);
}
