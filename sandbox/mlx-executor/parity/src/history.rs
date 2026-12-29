//! Fourth mode, for packet S-2 (ONE_MIND.md 8.4.7): does what an engine ran
//! before, or the pool slots it hands out, change the bits of a sequence?
//! It judges nothing. Provenance: ours, written for packet S-2, 2026-12-15.
//!
//! Usage: parity history <checkpoint dir> <weights digest hex>
//!        <gather-sdpa|paged-decode> <ignored prefix> <item ...>
//! An item is `<ids.u32>:<steps>` (the whole file as one step, then greedy
//! tokens one at a time), or `hold:<pages>:<snapshots>`, which takes slots and
//! keeps them, so that later items get other ones.
//!
//! stdout: the engine's known answer (the value `om_server::mlx::PROVEN` pins),
//! then per step of each item: the token, an FNV-1a hash of the logits' bits
//! and one of the recurrent state's bytes after the step.

use crate::{hex, stop, Runner};
use om_discover::discover;
use om_engine_sys::engine::{AttnRead, Engine, MlxSettings, MoePath, PoolConfig, TestArm};
use std::path::Path;

const PAGES: u32 = 64;
const SNAPSHOTS: u32 = 8;

fn fnv(bytes: impl Iterator<Item = u8>) -> u64 {
    bytes.fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn or_stop<T, E: std::fmt::Display>(r: Result<T, E>) -> T {
    r.unwrap_or_else(|e| stop(&e.to_string()))
}

pub fn main(args: &[String]) -> ! {
    if args.len() < 5 {
        stop("usage: parity history <checkpoint dir> <digest> <gather-sdpa|paged-decode> <ignored prefix> <item ...>");
    }
    let dir = Path::new(&args[0]);
    let attn_read = match args[2].as_str() {
        "gather-sdpa" => AttnRead::GatherSdpa,
        "paged-decode" => AttnRead::PagedDecode,
        other => stop(&format!("unknown attention read (got={other})")),
    };
    let ck = or_stop(discover(dir));
    let weights = or_stop(ck.weights());
    let digest = or_stop(ck.weights_digest());
    if hex(&digest) != args[1] {
        stop(&format!(
            "the checkpoint is not the one named (weights_digest={})",
            hex(&digest)
        ));
    }
    let settings = MlxSettings {
        attn_read,
        moe_path: MoePath::DecodeFast,
        profile: false,
        test_arm: TestArm::Off,
        recurrence: Default::default(),
        math: om_engine_sys::engine::Math::Library,
        ignored_prefixes: vec![args[3].clone()],
    };
    let pool = PoolConfig {
        page_tokens: crate::PAGE_TOKENS,
        page_count: PAGES,
        snapshot_count: SNAPSHOTS,
        max_in_flight: 1,
    };
    let engine = or_stop(Engine::mlx(
        &ck.description,
        &weights,
        &settings,
        dir,
        digest,
        pool,
    ));
    println!("kernel answer {}", hex(&or_stop(engine.kernel_answer())));
    let mut run = Runner {
        engine,
        vocab: ck.description.vocab_size as usize,
        plan_id: 0,
        seq_id: 0,
    };
    for (n, item) in args[4..].iter().enumerate() {
        let words: Vec<&str> = item.split(':').collect();
        let count = |w: &str| -> usize {
            w.parse()
                .unwrap_or_else(|_| stop(&format!("not a count ({w})")))
        };
        match words[..] {
            ["hold", pages, snaps] => {
                let p = or_stop(run.engine.alloc_pages(count(pages) as u32));
                let s = or_stop(run.engine.alloc_snapshots(count(snaps) as u32));
                println!("item {n} holds {} pages, {} snapshots", p.len(), s.len());
            }
            [file, steps] => {
                let raw = or_stop(std::fs::read(file));
                let (words, []) = raw.as_chunks::<4>() else {
                    stop(&format!("the ids file is not whole u32 words ({file})"))
                };
                let mut next: Vec<u32> = words.iter().map(|b| u32::from_le_bytes(*b)).collect();
                if next.is_empty() {
                    stop(&format!("the ids file is empty ({file})"));
                }
                let name = Path::new(file)
                    .file_stem()
                    .map_or(file.to_string(), |s| s.to_string_lossy().into_owned());
                let mut seq = run.new_seq(next.len() + count(steps));
                println!(
                    "item {n} {name}: first page {}, snapshots {} {}",
                    seq.pages[0].index, seq.snaps[0].index, seq.snaps[1].index
                );
                for step in 0..=count(steps) {
                    let (logits, token) = or_stop(run.step(&mut seq, &next));
                    let state = or_stop(run.engine.read_snapshot(seq.snaps[seq.flip]));
                    println!(
                        "item {n} {name} step {step} token {token} logits {:016x} state {:016x}",
                        fnv(logits.iter().flat_map(|v| v.to_le_bytes())),
                        fnv(state.into_iter())
                    );
                    next = vec![token];
                }
                seq.free(&mut run.engine);
            }
            _ => stop(&format!(
                "an item is <ids.u32>:<steps> or hold:<pages>:<snapshots> (got={item})"
            )),
        }
    }
    std::process::exit(0)
}
