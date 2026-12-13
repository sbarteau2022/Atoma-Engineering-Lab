//! Smoke run of the rt engine on the C++ reference executor.
//! Evidence label: PROPOSED. Checks that the pipeline runs end to end; it
//! measures nothing and says nothing about speed.
//!
//! Two sequences: one prefill step, then 8 greedy decode steps. Prints each
//! step's tokens and receipt (hex). Exits non-zero on any error.
//!
//! Run: `cargo run --example rt_reference_smoke --features rt-engine`

use rust_server::rt::abi;
use rust_server::rt::determinism::Mode;
use rust_server::rt::discover::reference_test_model;
use rust_server::rt::engine::{Engine, ExecutorKind, PoolConfig};
use rust_server::rt::pages::pages_needed;
use rust_server::rt::plan::{PlanLimits, Sampling, SeqStep, StepPlan};
use std::error::Error;

const DECODE_STEPS: u64 = 8;

struct Seq {
    id: u64,
    context: u32,
    pages: Vec<abi::rt_page_ref>,
    snaps: [abi::rt_snapshot_ref; 2],
    cur: Option<usize>,
    next: Vec<u32>,
}

impl Seq {
    fn out_slot(&self) -> usize {
        self.cur.map_or(0, |i| 1 - i)
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

async fn smoke() -> Result<(), Box<dyn Error>> {
    let model = reference_test_model();
    let pool = PoolConfig {
        page_tokens: 4,
        page_count: 64,
        host_page_count: 8,
        snapshot_count: 8,
        max_in_flight: 2,
        executor: ExecutorKind::Reference,
    };
    let engine = Engine::create(&model, &pool)?;
    let caps = *engine.caps();
    println!(
        "engine: layers {} (attention {}, recurrent {}), page_tokens {}, pages {}, snapshots {}",
        caps.layer_count,
        caps.attention_layers,
        caps.recurrent_layers,
        caps.page_tokens,
        caps.page_count,
        caps.snapshot_count
    );
    let limits = PlanLimits {
        page_tokens: caps.page_tokens,
        page_count: caps.page_count,
        snapshot_count: caps.snapshot_count,
        vocab_size: model.vocab_size,
        has_recurrent: model.has_recurrent(),
    };

    let prompts: [Vec<u32>; 2] = [vec![11, 22, 33, 44, 55], vec![101, 202, 303, 404, 505, 6, 7, 8, 9]];
    let mut seqs = Vec::new();
    for (i, p) in prompts.iter().enumerate() {
        let s = engine.alloc_snapshots(2)?;
        seqs.push(Seq {
            id: i as u64 + 1,
            context: 0,
            pages: Vec::new(),
            snaps: [s[0], s[1]],
            cur: None,
            next: p.clone(),
        });
    }

    for step in 0..=DECODE_STEPS {
        let mut steps = Vec::with_capacity(seqs.len());
        for s in seqs.iter_mut() {
            let q = s.next.len() as u32;
            let need = pages_needed(s.context, q, caps.page_tokens) as usize;
            if need > s.pages.len() {
                let extra = engine.alloc_pages((need - s.pages.len()) as u32)?;
                s.pages.extend(extra);
            }
            steps.push(SeqStep {
                seq_id: s.id,
                tokens: s.next.clone(),
                context_len: s.context,
                pages: s.pages.clone(),
                snapshot_in: s.cur.map(|i| s.snaps[i]),
                snapshot_out: Some(s.snaps[s.out_slot()]),
                sample: Sampling::Greedy,
                drafts: Vec::new(),
                emit_logits: false,
                embed_spans: Vec::new(),
            });
        }
        let plan = StepPlan::build(step + 1, Mode::Deterministic, steps, &limits)?;
        let out = engine.run(&plan).await?;

        let label = if step == 0 { "prefill".to_string() } else { format!("decode {step}") };
        let mut line = format!("step {:>2} {:<9}", step, label);
        for s in seqs.iter_mut() {
            let o = out
                .seqs
                .iter()
                .find(|o| o.seq_id == s.id)
                .ok_or_else(|| format!("no result for seq {}", s.id))?;
            if o.status != abi::RT_OK {
                return Err(format!("seq {} failed with status {}", s.id, o.status).into());
            }
            let slot = s.out_slot();
            s.snaps[slot] = o.snapshot_out;
            s.cur = Some(slot);
            s.context += s.next.len() as u32;
            s.next = o.tokens.clone();
            line.push_str(&format!(" seq{}={:?}", s.id, o.tokens));
        }
        println!("{line} receipt={}", hex(&out.receipt));
    }

    let stats = engine.stats()?;
    println!(
        "stats: submitted {}, completed {}, rejected {}, in_flight {}, pages_used {}",
        stats.submitted, stats.completed, stats.rejected, stats.in_flight, stats.pages_used
    );
    Ok(())
}

#[tokio::main]
async fn main() {
    if let Err(e) = smoke().await {
        eprintln!("rt_reference_smoke: {e}");
        std::process::exit(1);
    }
}
