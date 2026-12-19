//! Provenance: written in this repository, 2026-12-18, for the R22 card
//! `evidence/review/harness-r22.txt` (section 10). Not part of the workspace
//! and not a benchmark: it shows that qdrant-edge 0.9.0 runs in process with
//! no server, keeps its data across a drop and a reload, and answers one query
//! the same way each time. Vectors come from a fixed integer recurrence, so a
//! run is reproducible. Usage: `cargo run --release -- DIR`.
use qdrant_edge::*;
use serde_json::json;
use std::path::Path;
use std::time::Instant;

const NAME: &str = "v";
const DIM: usize = 64;
const N: u64 = 20_000;

fn vector(i: u64) -> Vec<f32> {
    // splitmix64, mapped to [-1, 1)
    let mut s = i.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..DIM)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49FB_1331_11EB);
            z ^= z >> 31;
            ((z >> 40) as f32) / ((1u64 << 23) as f32) - 1.0
        })
        .collect()
}

fn rss_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse().ok()))
        })
        .unwrap_or(0)
}

fn ask(shard: &EdgeShard, q: u64) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let hits = shard.query(
        QueryRequestBuilder::new(8)
            .query(ScoringQuery::Vector(QueryEnum::Nearest(NamedQuery {
                query: vector(q).into(),
                using: Some(NAME.to_string()),
            })))
            .with_payload(WithPayloadInterface::Bool(false))
            .build(),
    )?;
    Ok(hits
        .iter()
        .map(|h| format!("{:?}:{:08x}", h.id, h.score.to_bits()))
        .collect())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).expect("shard directory");
    let dir = Path::new(&dir);
    if dir.exists() {
        std::fs::remove_dir_all(dir)?;
    }
    std::fs::create_dir_all(dir)?;
    println!("rss_start_kb {}", rss_kb());

    let config = EdgeConfigBuilder::new()
        .payload_memory(Memory::Cold)
        .vector(
            NAME,
            EdgeVectorParamsBuilder::new(DIM, Distance::Cosine)
                .memory(Memory::Cold)
                .build(),
        )
        .build();
    let shard = EdgeShard::new(dir, config)?;

    let t = Instant::now();
    for chunk in (0..N).collect::<Vec<_>>().chunks(1000) {
        let points: Vec<PointStructPersisted> = chunk
            .iter()
            .map(|&i| {
                PointStruct::new(
                    i,
                    Vectors::new_named([(NAME, vector(i))]),
                    json!({ "n": i }),
                )
                .into()
            })
            .collect();
        shard.update(UpdateOperation::PointOperation(
            PointOperations::UpsertPoints(PointInsertOperations::PointsList(points)),
        ))?;
    }
    println!("upsert_{}_ms {}", N, t.elapsed().as_millis());
    println!("rss_after_upsert_kb {}", rss_kb());

    let first = ask(&shard, N + 7)?;
    let again = ask(&shard, N + 7)?;
    println!("query_same_twice {}", first == again);
    // point 123 queried with its own vector must come back first
    let own = ask(&shard, 123)?;
    println!(
        "self_is_top1 {}",
        own.first().is_some_and(|h| h.starts_with("NumId(123)"))
    );

    let t = Instant::now();
    for q in 0..200u64 {
        ask(&shard, N + 100 + q)?;
    }
    println!("query_200_ms {}", t.elapsed().as_millis());

    drop(shard); // Rust has no close(): the shard flushes when dropped
    let shard = EdgeShard::load(dir, None)?;
    let after = ask(&shard, N + 7)?;
    println!("same_after_reload {}", first == after);
    println!("rss_after_reload_kb {}", rss_kb());
    println!("top8 {}", first.join(" "));
    Ok(())
}
