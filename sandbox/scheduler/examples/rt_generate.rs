//! End-to-end text generation through the rt v2 stack on real weights:
//! tokenizer (model boundary only) -> discovery -> `Engine::create_weighted`
//! -> scheduler driver (paging, prefix cache, recurrent snapshots) -> text.
//!
//! Evidence label: PROPOSED until the gates in docs/RT_MOE_E2E_DESIGN.md pass.
//! Timings printed here are LIVE-MEASURED single runs, not benchmarks.
//!
//! Run:
//!   cargo run --release --features "rt-engine rt-mlx" --example rt_generate -- \
//!     ~/models/Qwen3.6Cyber [--max-new N] [--concurrent] [--no-stop] [--chat] "prompt" ["prompt" ...]

use rust_server::rt::determinism::Mode;
use rust_server::rt::discover::{discover, discover_weights};
use rust_server::rt::engine::{Engine, ExecutorKind, PoolConfig};
use rust_server::rt::policy::LruPolicy;
use rust_server::rt::scheduler::driver::spawn;
use rust_server::rt::scheduler::{Request, RequestSampling, SchedulerConfig};
use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

const PAGE_TOKENS: u32 = 16;
const PAGE_COUNT: u32 = 1024; // 16K tokens of K/V
const SNAPSHOT_COUNT: u32 = 24;

struct Args {
    dir: PathBuf,
    max_new: u32,
    concurrent: bool,
    stop: bool,
    chat: bool,
    prompts: Vec<String>,
}

fn parse_args() -> Result<Args, Box<dyn Error>> {
    let mut it = std::env::args().skip(1);
    let dir = it.next().ok_or("usage: rt_generate <checkpoint_dir> [--max-new N] [--concurrent] [--no-stop] [--chat] prompt...")?;
    let mut a = Args { dir: PathBuf::from(dir), max_new: 64, concurrent: false, stop: true, chat: false, prompts: vec![] };
    while let Some(s) = it.next() {
        match s.as_str() {
            "--max-new" => a.max_new = it.next().ok_or("--max-new needs a value")?.parse()?,
            "--concurrent" => a.concurrent = true,
            "--no-stop" => a.stop = false,
            "--chat" => a.chat = true,
            _ => a.prompts.push(s),
        }
    }
    if a.prompts.is_empty() {
        return Err("give at least one prompt".into());
    }
    a.dir = a.dir.canonicalize()?;
    Ok(a)
}

async fn run() -> Result<(), Box<dyn Error>> {
    let args = parse_args()?;
    let t_load = Instant::now();
    let model = discover(&args.dir)?;
    let weights = discover_weights(&args.dir)?;
    let pool = PoolConfig {
        page_tokens: PAGE_TOKENS,
        page_count: PAGE_COUNT,
        host_page_count: 0,
        snapshot_count: SNAPSHOT_COUNT,
        max_in_flight: 2,
        executor: ExecutorKind::Mlx,
    };
    let engine = Arc::new(Engine::create_weighted(&model, &weights, &pool)?);
    let caps = *engine.caps();
    eprintln!(
        "loaded {} in {:.1}s: {} layers ({} attention, {} recurrent), page {} KiB, snapshot {} MiB",
        args.dir.display(),
        t_load.elapsed().as_secs_f64(),
        caps.layer_count,
        caps.attention_layers,
        caps.recurrent_layers,
        caps.page_bytes / 1024,
        caps.snapshot_bytes >> 20
    );

    let tok = tokenizers::Tokenizer::from_file(args.dir.join("tokenizer.json")).map_err(|e| format!("tokenizer: {e}"))?;
    let mut stop_tokens = Vec::new();
    if args.stop {
        for t in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = tok.token_to_id(t) {
                stop_tokens.push(id);
            }
        }
    }
    let cfg = SchedulerConfig {
        page_tokens: PAGE_TOKENS,
        page_count: PAGE_COUNT,
        snapshot_count: SNAPSHOT_COUNT,
        vocab_size: model.vocab_size,
        has_recurrent: model.has_recurrent(),
        mode: Mode::Deterministic,
        max_running: 4,
        max_seqs_per_step: 4,
        token_budget: 512,
        prefill_chunk: 512,
        prefix_cache: true,
    };
    let (handle, task) = spawn(engine, cfg, Box::new(LruPolicy::new()))?;

    let mut reqs = Vec::new();
    for (i, p) in args.prompts.iter().enumerate() {
        let text = if args.chat {
            format!("<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n")
        } else {
            p.clone()
        };
        let ids = tok.encode(text.as_str(), false).map_err(|e| format!("encode: {e}"))?.get_ids().to_vec();
        reqs.push(Request {
            id: i as u64 + 1,
            prompt: ids,
            max_new_tokens: args.max_new,
            sampling: RequestSampling::Greedy,
            stop_tokens: stop_tokens.clone(),
            cache_salt: Vec::new(),
        });
    }

    let t_gen = Instant::now();
    let completions = if args.concurrent {
        let futs = reqs.into_iter().map(|r| {
            let h = handle.clone();
            async move { h.generate(r).await }
        });
        futures_join_all(futs).await
    } else {
        let mut v = Vec::new();
        for r in reqs {
            v.push(handle.generate(r).await);
        }
        v
    };
    let wall = t_gen.elapsed().as_secs_f64();
    drop(handle);
    let stats = task.await??;

    let mut generated = 0usize;
    for (p, c) in args.prompts.iter().zip(completions) {
        let c = c?;
        generated += c.tokens.len();
        let text = tok.decode(&c.tokens, false).map_err(|e| format!("decode: {e}"))?;
        println!("=== prompt: {p}\n{text}\n--- {} tokens, {:?}, prefix hit {} tokens, {} steps", c.tokens.len(), c.reason, c.prefix_hit_tokens, c.steps);
    }
    eprintln!(
        "wall {:.2}s, {} generated tokens ({:.2} tok/s overall); prefill {} / decode {} tokens, {} steps",
        wall,
        generated,
        generated as f64 / wall,
        stats.prefill_tokens,
        stats.decode_tokens,
        stats.steps
    );
    Ok(())
}

/// Minimal join_all on tokio tasks (no extra dependency).
async fn futures_join_all<F, T>(futs: impl Iterator<Item = F>) -> Vec<T>
where
    F: std::future::Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    let handles: Vec<_> = futs.map(tokio::spawn).collect();
    let mut out = Vec::new();
    for h in handles {
        out.push(h.await.expect("task panicked"));
    }
    out
}

#[tokio::main]
async fn main() {
    if let Err(e) = run().await {
        eprintln!("rt_generate: {e}");
        std::process::exit(1);
    }
}
