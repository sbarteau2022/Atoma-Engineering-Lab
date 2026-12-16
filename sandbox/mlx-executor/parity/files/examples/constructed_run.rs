//! Writes a run directory in the layout of a run of ours from CONSTRUCTED
//! logits, through the same `free_run`, `joint_run` and `Run` the runner
//! uses. No engine and no model is involved, and nothing it writes is a
//! result: it exists so `../test_mlx2_runner.py` can hand the files to the
//! judge's own reader (`read_ours` of scripts/verify/pr_mlx2.py).
//!
//! Provenance: ours, written for review part 6 of
//! evidence/review/mlx-executor-R15.txt.
//!
//! Usage: constructed_run <cases file> <out dir> <label> <setting> <vocab>

use sandbox_mlx_executor_parity_files::{
    free_run, joint_run, read_cases, Answer, Head, Run, JOINT,
};
use std::path::Path;

/// Logits of a constructed sequence: they depend on every id fed so far, so a
/// loop that feeds anything but its own chosen token writes other rows.
fn constructed(history: &[u32], vocab: usize) -> Answer {
    let h = history
        .iter()
        .fold(17u64, |h, &t| h.wrapping_mul(31).wrapping_add(t as u64 + 1));
    let rows: Vec<f32> = (0..vocab as u64)
        .map(|id| ((h.wrapping_add(id * 7919)) % 97) as f32 * 0.25 - 12.0)
        .collect();
    let max = rows.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let token = rows.iter().position(|&v| v == max).unwrap() as u32;
    (rows, token)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 6 {
        eprintln!("usage: constructed_run <cases file> <out dir> <label> <setting> <vocab>");
        std::process::exit(2);
    }
    let fail = |e: String| -> ! {
        eprintln!("constructed_run: {e}");
        std::process::exit(2)
    };
    let bytes = std::fs::read(&a[1]).unwrap_or_else(|e| fail(e.to_string()));
    let (criterion, cases, sha) = read_cases(&bytes).unwrap_or_else(|e| fail(e));
    let vocab: usize = a[5].parse().unwrap_or_else(|_| fail("vocab".into()));
    let none: Vec<String> = Vec::new();
    let head = Head {
        criterion,
        label: &a[3],
        weights_digest: &"ab".repeat(32),
        setting: &a[4],
        commit: &"cd".repeat(20),
        cases_sha256: &sha,
        vocab,
        arch: "constructed",
        ignored_prefixes: &none,
        moe_path: "decode-fast",
        page_tokens: 64,
    };
    let mut run = Run::new(Path::new(&a[2]), &head, false).unwrap_or_else(|e| fail(e));
    for case in &cases {
        let mut hist: Vec<u32> = Vec::new();
        let (rows, fed) = free_run(case, vocab, |t| {
            hist.extend_from_slice(t);
            Ok(constructed(&hist, vocab))
        })
        .unwrap_or_else(|e| fail(e));
        run.case(&case.name, &rows, &fed)
            .unwrap_or_else(|e| fail(e));
    }
    let find = |n: &str| cases.iter().find(|c| c.name == n).unwrap();
    let mut hist = [Vec::new(), Vec::new()];
    let both = joint_run(find(JOINT[0]), find(JOINT[1]), vocab, |t| {
        hist[0].extend_from_slice(t[0]);
        hist[1].extend_from_slice(t[1]);
        Ok([constructed(&hist[0], vocab), constructed(&hist[1], vocab)])
    })
    .unwrap_or_else(|e| fail(e));
    for (name, (rows, _)) in JOINT.iter().zip(&both) {
        run.joint(name, rows).unwrap_or_else(|e| fail(e));
    }
    let (path, same) = run.finish().unwrap_or_else(|e| fail(e));
    println!(
        "constructed_run: {} cases, wrote {} {same:?}",
        cases.len(),
        path.display()
    );
}
