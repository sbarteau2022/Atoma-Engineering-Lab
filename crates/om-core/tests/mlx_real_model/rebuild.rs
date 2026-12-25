//! Memory audit, predictions M1 to M5 (evidence/memory-audit/PREREG.txt): the
//! recurrent state and the pages rebuilt from an earlier state and the tokens
//! between, against the ones the first run left, byte for byte.
//!
//! With `OM_STATE_DUMP` naming a folder, the pages and states of the first run
//! are written there for `scripts/bench/state_bytes.py`.
//!
//! Provenance: written in this repository (2026-12-25, memory audit).

use super::{mlx_engine, real, served_read, settings, Real};
use om_engine_sys::engine::{
    Engine, Math, PageId, PoolConfig, Sample, SeqPlan, SnapshotId, StepPlan,
};
use std::path::{Path, PathBuf};

/// A page small enough for fixed-point math on a processor, one core of which
/// takes seconds a token.
const PAGE: usize = 16;

fn text(name: &str, len: usize) -> Vec<u32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../evidence/m1/mlx3/held-out")
        .join(name);
    let raw = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let ids: Vec<u32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .take(len)
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    assert_eq!(ids.len(), len, "{name}");
    ids
}

fn open(real: &Real, math: Math, pages: usize) -> Engine {
    let mut settings = settings(served_read());
    settings.math = math;
    let pool = PoolConfig {
        page_tokens: PAGE as u32,
        page_count: pages as u32,
        snapshot_count: 3,
        max_in_flight: 1,
    };
    mlx_engine(&real.identity, real.checkpoint(), &settings, pool).unwrap_or_else(|e| panic!("{e}"))
}

/// Runs `ids[from..]` in chunks of `chunk`, starting from `state`, and gives
/// the state after every chunk that ends on a page edge.
fn feed(
    engine: &mut Engine,
    ids: &[u32],
    (from, chunk): (usize, usize),
    pages: &[PageId],
    snaps: &[SnapshotId],
    state: Option<&[u8]>,
) -> Vec<(usize, Vec<u8>)> {
    let mut left = Vec::new();
    let mut held = state.map(|bytes| {
        engine.write_snapshot(snaps[0], bytes).unwrap();
        snaps[0]
    });
    let mut at = from;
    for (n, tokens) in ids[from..].chunks(chunk).enumerate() {
        let out = snaps[1 + n % 2];
        let end = at + tokens.len();
        engine
            .run(&StepPlan {
                plan_id: (from * 10_000 + chunk * 100_000 + n) as u64 + 1,
                seqs: vec![SeqPlan {
                    seq_id: 1,
                    context_len: at as u32,
                    tokens: tokens.to_vec(),
                    pages: pages[..end.div_ceil(PAGE)].to_vec(),
                    snapshot_in: held,
                    snapshot_out: Some(out),
                    sample: Sample::Greedy,
                    emit_logits: false,
                }],
            })
            .unwrap_or_else(|e| panic!("{e}"));
        (held, at) = (Some(out), end);
        if at.is_multiple_of(PAGE) {
            left.push((at, engine.read_snapshot(out).unwrap()));
        }
    }
    left
}

/// Bytes that differ, of the state and of the pages the rebuild wrote.
#[derive(Debug, PartialEq)]
struct Differ {
    state: usize,
    pages: usize,
}

/// The first run of `ids` in chunks of a page, then each of `runs` again: from
/// the start, with nothing kept but the tokens, or from the state at a page
/// edge and the pages before it, in chunks of the given size.
fn rebuild(
    real: &Real,
    math: Math,
    name: &str,
    len: usize,
    runs: &[(usize, usize)],
) -> Vec<Differ> {
    let ids = text(name, len);
    let count = len / PAGE;
    let mut engine = open(real, math, 2 * count);
    let pages = engine.alloc_pages(count as u32).unwrap();
    let again = engine.alloc_pages(count as u32).unwrap();
    let snaps = engine.alloc_snapshots(3).unwrap();
    let clock = std::time::Instant::now();
    let states = feed(&mut engine, &ids, (0, PAGE), &pages, &snaps, None);
    println!(
        "{math:?} {name}: {len} tokens, {:.1} s",
        clock.elapsed().as_secs_f64()
    );
    let first: Vec<Vec<u8>> = pages
        .iter()
        .map(|p| engine.read_page(*p).unwrap())
        .collect();
    if let Some(dir) = std::env::var_os("OM_STATE_DUMP").map(PathBuf::from) {
        let stem = format!("{}-{math:?}", name.trim_end_matches(".u32"));
        for (i, bytes) in first.iter().enumerate() {
            std::fs::write(dir.join(format!("{stem}-page-{i:03}.bin")), bytes).unwrap();
        }
        for (at, bytes) in &states {
            std::fs::write(dir.join(format!("{stem}-state-{at:05}.bin")), bytes).unwrap();
        }
    }
    let differ = |a: &[u8], b: &[u8]| {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).filter(|(x, y)| x != y).count()
    };
    let mut found = Vec::new();
    for &(from, chunk) in runs {
        assert!(from.is_multiple_of(PAGE));
        let kept = from / PAGE;
        let table = [&pages[..kept], &again[kept..]].concat();
        let state = kept.checked_sub(1).map(|i| {
            assert_eq!(states[i].0, from);
            states[i].1.as_slice()
        });
        let clock = std::time::Instant::now();
        let got = feed(&mut engine, &ids, (from, chunk), &table, &snaps, state);
        let took = clock.elapsed().as_secs_f64();
        let state = differ(&got.last().unwrap().1, &states.last().unwrap().1);
        let pages = again[kept..]
            .iter()
            .zip(&first[kept..])
            .map(|(p, f)| differ(&engine.read_page(*p).unwrap(), f))
            .sum();
        println!(
            "{math:?} {name}: again from token {from} in chunks of {chunk}, {took:.1} s: \
             {state} of {} state bytes and {pages} of {} page bytes differ",
            states[0].1.len(),
            first[0].len() * (count - kept)
        );
        found.push(Differ { state, pages });
    }
    found
}

const SAME: Differ = Differ { state: 0, pages: 0 };

/// Under fixed-point math a state is its tokens: whatever the chunks, the
/// bytes are the first run's, so a state in between need not be kept.
#[test]
fn a_fixed_point_state_is_rebuilt_to_the_byte_in_any_chunks() {
    let Some(real) = real("OM_MLX_MODEL_8BIT") else {
        return;
    };
    let found = rebuild(
        &real,
        Math::Fixed,
        "held-c.u32",
        32,
        &[(16, 16), (16, 5), (0, 5), (0, 32)],
    );
    assert_eq!(found, [SAME, SAME, SAME, SAME]);
}

/// Under library math the same chunks give the same bytes. Other chunks are
/// printed and not asserted: MLX does not promise either answer.
#[test]
fn a_float_state_is_rebuilt_to_the_byte_in_the_same_chunks() {
    let Some(real) = real("OM_MLX_MODEL_8BIT") else {
        return;
    };
    let found = rebuild(
        &real,
        Math::Library,
        "held-c.u32",
        128,
        &[(64, 16), (64, 5), (64, 1), (0, 5)],
    );
    assert_eq!(found[0], SAME);
}

/// The first run of a whole text, for `OM_STATE_DUMP`.
#[test]
#[ignore = "writes hundreds of megabytes"]
fn dump() {
    let real = real("OM_MLX_MODEL_8BIT").expect("OM_MLX_MODEL_8BIT");
    let var = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name}"));
    let math = match var("OM_STATE_MATH").as_str() {
        "library" => Math::Library,
        "fixed" => Math::Fixed,
        other => panic!("OM_STATE_MATH={other}"),
    };
    let len = var("OM_STATE_TOKENS").parse().unwrap();
    rebuild(&real, math, &var("OM_STATE_TEXT"), len, &[(len / 2, PAGE)]);
}
