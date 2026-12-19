//! Provenance: written in this repository (packet MEM-1, 2026-12-18). Reports
//! the latency of `commit` and `recall` on a real shard at 1,000 and 20,000
//! entries. It prints lines of the form `latency n=... commit_ms ... recall_ms
//! ...` and asserts no time bound: none was preregistered, and a bound chosen
//! after seeing the numbers would be a fitted one. It asserts only that every
//! recall returned between one and k hits and that the answer digest of
//! a repeated query did not change. Numbers depend on build profile and
//! machine; run with `--release --nocapture` to read them.
#![cfg(feature = "edge")]

mod common;

use common::{corpus_query, corpus_text, digest_of, rss_kb, TempDir};
use om_memory::{open, Entry};
use std::time::Instant;

fn entry(i: u64) -> Entry {
    Entry::new(
        corpus_text(i),
        digest_of("receipt", i / 50),
        vec![digest_of("source", i)],
    )
    .unwrap()
}

fn percentile(sorted_us: &[u128], p: f64) -> u128 {
    let at = ((sorted_us.len() as f64 - 1.0) * p).round() as usize;
    sorted_us[at]
}

fn summary(label: &str, mut us: Vec<u128>) -> String {
    us.sort_unstable();
    let mean = us.iter().sum::<u128>() as f64 / us.len() as f64;
    format!(
        "{label}_us mean={mean:.0} p50={} p99={} max={}",
        percentile(&us, 0.5),
        percentile(&us, 0.99),
        us[us.len() - 1]
    )
}

fn measure(n: u64) {
    let dir = TempDir::new(&format!("latency-{n}"));
    let mut memory = open(dir.path()).unwrap();
    let rss_before = rss_kb();
    let mut commit_us = Vec::with_capacity(n as usize);
    let total = Instant::now();
    for i in 0..n {
        let e = entry(i);
        let t = Instant::now();
        memory.commit(&e).unwrap();
        commit_us.push(t.elapsed().as_micros());
    }
    let fill_ms = total.elapsed().as_millis();
    let rss_filled = rss_kb();

    // One flush after the fill, then 100 commits each followed by a flush:
    // what a commit costs when it must be durable at once (the engine writes
    // its log without syncing until `flush` or drop).
    let t = Instant::now();
    memory.flush().unwrap();
    let flush_after_fill_us = t.elapsed().as_micros();
    let mut durable_us = Vec::new();
    for i in n..n + 100 {
        let e = entry(i);
        let t = Instant::now();
        memory.commit(&e).unwrap();
        memory.flush().unwrap();
        durable_us.push(t.elapsed().as_micros());
    }

    let queries = 200u64;
    let mut recall_us = Vec::with_capacity(queries as usize);
    let mut digests = Vec::new();
    for q in 0..queries {
        let text = corpus_query(q * 5 % n);
        let t = Instant::now();
        let answer = memory.recall(&text, 8).unwrap();
        recall_us.push(t.elapsed().as_micros());
        // A BM25 query returns only the points that share a term with it, so
        // fewer than k is a valid answer; none is not, since a query's words
        // come from a stored entry.
        assert!(
            (1..=8).contains(&answer.hits().len()),
            "query {q}: {} hits",
            answer.hits().len()
        );
        digests.push(answer.digest());
    }
    let rss_recalled = rss_kb();

    // A second pass over the same questions gives the same answers.
    for q in 0..queries {
        let text = corpus_query(q * 5 % n);
        assert_eq!(
            memory.recall(&text, 8).unwrap().digest(),
            digests[q as usize]
        );
    }

    let t = Instant::now();
    let optimized = memory.optimize().unwrap();
    let optimize_ms = t.elapsed().as_millis();
    let mut recall_opt_us = Vec::with_capacity(queries as usize);
    let mut same_after_optimize = 0u64;
    for q in 0..queries {
        let text = corpus_query(q * 5 % n);
        let t = Instant::now();
        let answer = memory.recall(&text, 8).unwrap();
        recall_opt_us.push(t.elapsed().as_micros());
        if answer.digest() == digests[q as usize] {
            same_after_optimize += 1;
        }
    }
    let rss_optimized = rss_kb();

    println!(
        "latency n={n} fill_ms={fill_ms} {}",
        summary("commit", commit_us)
    );
    println!(
        "latency n={n} flush_after_fill_us={flush_after_fill_us} {}",
        summary("commit_then_flush_x100", durable_us)
    );
    println!("latency n={n} {}", summary("recall_k8", recall_us));
    println!(
        "latency n={n} optimize(changed={optimized})_ms={optimize_ms} {} answer_digest_same_as_before_optimize={same_after_optimize}/{queries}",
        summary("recall_k8_after_optimize", recall_opt_us)
    );
    println!(
        "latency n={n} rss_kb before={rss_before} filled={rss_filled} recalled={rss_recalled} optimized={rss_optimized}"
    );
}

#[test]
fn latency_at_1000_entries() {
    measure(1_000);
}

/// 20,000 single commits take minutes in a debug build; run it on its own:
/// `cargo test -p om-memory --features edge --release --test latency -- --ignored --nocapture`.
#[test]
#[ignore = "long in a debug build; run by hand in release (see above)"]
fn latency_at_20000_entries() {
    measure(20_000);
}
