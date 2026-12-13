//! Frozen gates of docs/RT_MOE_E2E_DESIGN.md section 4: arm M1 (rt engine,
//! real-weight MLX executor) against reference R1 (judges/rt_moe_reference.py).
//!
//!   rt_moe_gates tokenize <ckpt>  -> evidence/rt-moe-e2e/prompts.json (ids are then fixed)
//!   rt_moe_gates run <ckpt>       -> evidence/rt-moe-e2e/judge.json (needs r1/ from the judge)
//!
//! Engines are created one at a time (each holds the full checkpoint).
//! Timings are report-only, LIVE-MEASURED single runs.

use rust_server::rt::abi;
use rust_server::rt::determinism::Mode;
use rust_server::rt::discover::{discover, discover_weights, ModelDesc, WeightsDesc};
use rust_server::rt::engine::{Engine, ExecutorKind, PoolConfig};
use rust_server::rt::pages::pages_needed;
use rust_server::rt::plan::{PlanLimits, Sampling, SeqStep, StepPlan};
use rust_server::rt::policy::LruPolicy;
use rust_server::rt::scheduler::driver::spawn;
use rust_server::rt::scheduler::{Completion, Request, RequestSampling, SchedulerConfig};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

type Res<T> = Result<T, Box<dyn Error>>;

const EV: &str = "evidence/rt-moe-e2e";
const PAGE_TOKENS: u32 = 16;
const P2: &str = "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n";
const P3: &str = "Explain in one sentence why the sky is blue.";
const P4: &str = "Rust's ownership model gives every value a single owner. When the owner goes out of scope the value is dropped, and borrowing lets other code read or mutate it for a bounded lifetime without taking ownership. The borrow checker enforces these rules at compile time, which removes whole classes of memory errors such as use-after-free and data races, at the cost of a steeper learning curve for programmers coming from garbage-collected languages.";
const P9: &str = "The mitochondria is the powerhouse of the cell.";
const P10: &str = "fn factorial(n: u64) -> u64 { if n <= 1 { 1 } else { n * factorial(n-1) } }";
const P11: &str = "Explain the theory of relativity in one paragraph.";
const P12: &str = "2, 4, 8, 16, 32, 64, 128, 256, 512, 1024.";
const P13: &str = "Translate to Spanish: Good morning, how are you?";
const P14: &str = "Write a haiku about the ocean.";
const P15: &str = "What is 7 times 8? What is 12 times 12?";
const P16: &str = "Rust prevents data races at compile time.";

const SUMMARIZE: &str = "\n\nSummarize the above.";

/// The frozen prompt texts (section 4 table), in order.
fn prompt_texts() -> Vec<(&'static str, String)> {
    vec![
        ("P1", "The capital of France is".to_string()),
        ("P2", P2.to_string()),
        ("P3", P3.to_string()),
        ("P4", P4.to_string()),
        ("P5", format!("{P4}\n\n{P2}\n\n{P4}\n\n{P3}")),
        ("P6", "1, 2, 3, 4, 5,".to_string()),
        ("P7", "Bonjour, je m'appelle Claude. 日本語も少し話せます。".to_string()),
        ("P8", "<|im_start|>user\nWrite a haiku about autumn.<|im_end|>\n<|im_start|>assistant\n".to_string()),
    ]
}

fn prompt_texts_a1() -> Vec<(&'static str, String)> {
    vec![
        ("P9", P9.to_string()),
        ("P10", P10.to_string()),
        ("P11", P11.to_string()),
        ("P12", P12.to_string()),
        ("P13", P13.to_string()),
        ("P14", P14.to_string()),
        ("P15", P15.to_string()),
        ("P16", P16.to_string()),
    ]
}

fn ids_sha256(all: &[Vec<u32>]) -> String {
    let mut h = Sha256::new();
    for ids in all {
        h.update((ids.len() as u64).to_le_bytes());
        for t in ids {
            h.update(t.to_le_bytes());
        }
    }
    hex(&h.finalize())
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn tokenizer(dir: &Path) -> Res<tokenizers::Tokenizer> {
    Ok(tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| format!("tokenizer: {e}"))?)
}

fn encode(tok: &tokenizers::Tokenizer, text: &str) -> Res<Vec<u32>> {
    Ok(tok.encode(text, false).map_err(|e| format!("encode: {e}"))?.get_ids().to_vec())
}

fn tokenize(dir: &Path) -> Res<()> {
    let tok = tokenizer(dir)?;
    let mut entries = Vec::new();
    let mut all = Vec::new();
    for (id, text) in prompt_texts() {
        let ids = encode(&tok, &text)?;
        entries.push(json!({"id": id, "text": text, "ids": ids}));
        all.push(ids);
    }
    let sha = ids_sha256(&all);
    let path = Path::new(EV).join("prompts.json");
    if path.exists() {
        let old: Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
        if old["ids_sha256"] != json!(sha) {
            return Err(format!("{} exists with different ids; the ids are frozen", path.display()).into());
        }
        println!("prompts.json unchanged ({sha})");
        return Ok(());
    }
    std::fs::create_dir_all(EV)?;
    let doc = json!({"tokenizer": dir.join("tokenizer.json"), "add_special_tokens": false, "ids_sha256": sha, "prompts": entries});
    std::fs::write(&path, serde_json::to_string_pretty(&doc)? + "\n")?;
    println!("wrote {} ({sha})", path.display());
    Ok(())
}

fn nrmse(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut r) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        let e = f64::from(*x) - f64::from(*y);
        d += e * e;
        r += f64::from(*y) * f64::from(*y);
    }
    (d / r.max(1e-30)).sqrt()
}

/// Lowest index on ties (the executor's greedy rule).
fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best as u32
}

fn read_f32(path: &Path) -> Res<Vec<f32>> {
    let b = std::fs::read(path)?;
    if b.len() % 4 != 0 {
        return Err(format!("{}: not a float32 file", path.display()).into());
    }
    Ok(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

// ---- direct engine plans ------------------------------------------------

fn direct_pool() -> PoolConfig {
    PoolConfig { page_tokens: PAGE_TOKENS, page_count: 256, host_page_count: 0, snapshot_count: 8, max_in_flight: 2, executor: ExecutorKind::Mlx }
}

fn load(model: &ModelDesc, weights: &WeightsDesc, pool: &PoolConfig) -> Res<(Engine, f64)> {
    let t = Instant::now();
    let e = Engine::create_weighted(model, weights, pool)?;
    Ok((e, t.elapsed().as_secs_f64()))
}

struct Seq {
    id: u64,
    ctx: u32,
    pages: Vec<abi::rt_page_ref>,
    snaps: [abi::rt_snapshot_ref; 2],
    cur: Option<usize>,
}

struct Direct<'a> {
    e: &'a Engine,
    limits: PlanLimits,
    plan_id: u64,
}

struct StepResult {
    tokens: Vec<Vec<u32>>,
    logits: Vec<Option<Vec<f32>>>,
    receipt: [u8; 32],
}

impl<'a> Direct<'a> {
    fn new(e: &'a Engine, model: &ModelDesc) -> Self {
        let c = e.caps();
        let limits = PlanLimits {
            page_tokens: c.page_tokens,
            page_count: c.page_count,
            snapshot_count: c.snapshot_count,
            vocab_size: model.vocab_size,
            has_recurrent: model.has_recurrent(),
        };
        Direct { e, limits, plan_id: 0 }
    }

    fn open(&self, id: u64) -> Res<Seq> {
        let s = self.e.alloc_snapshots(2)?;
        Ok(Seq { id, ctx: 0, pages: Vec::new(), snaps: [s[0], s[1]], cur: None })
    }

    fn close(&self, s: Seq) -> Res<()> {
        self.e.free_pages(&s.pages)?;
        self.e.free_snapshots(&s.snaps)?;
        Ok(())
    }

    /// One plan: `work[i]` query tokens for `seqs[i]`.
    async fn step(&mut self, seqs: &mut [&mut Seq], work: &[Vec<u32>], emit: bool) -> Res<StepResult> {
        let mut steps = Vec::new();
        for (s, toks) in seqs.iter_mut().zip(work) {
            let need = pages_needed(s.ctx, toks.len() as u32, PAGE_TOKENS) as usize;
            if need > s.pages.len() {
                let extra = self.e.alloc_pages((need - s.pages.len()) as u32)?;
                s.pages.extend(extra);
            }
            let out = s.cur.map_or(0, |i| 1 - i);
            steps.push(SeqStep {
                seq_id: s.id,
                tokens: toks.clone(),
                context_len: s.ctx,
                pages: s.pages.clone(),
                snapshot_in: s.cur.map(|i| s.snaps[i]),
                snapshot_out: Some(s.snaps[out]),
                sample: Sampling::Greedy,
                drafts: Vec::new(),
                emit_logits: emit,
                embed_spans: Vec::new(),
            });
        }
        self.plan_id += 1;
        let plan = StepPlan::build(self.plan_id, Mode::Deterministic, steps, &self.limits).map_err(|e| format!("{e:?}"))?;
        let out = self.e.run(&plan).await?;
        let mut res = StepResult { tokens: Vec::new(), logits: Vec::new(), receipt: out.receipt };
        for (s, toks) in seqs.iter_mut().zip(work) {
            let o = out.seqs.iter().find(|o| o.seq_id == s.id).ok_or("missing seq result")?;
            if o.status != abi::RT_OK {
                return Err(format!("seq {} status {}", s.id, o.status).into());
            }
            let slot = s.cur.map_or(0, |i| 1 - i);
            s.snaps[slot] = o.snapshot_out;
            s.cur = Some(slot);
            s.ctx += toks.len() as u32;
            res.tokens.push(o.tokens.clone());
            res.logits.push(o.logits.clone());
        }
        Ok(res)
    }

    /// Prefill `ids` in the given chunk sizes; logits of the last chunk.
    async fn chunked(&mut self, id: u64, ids: &[u32], chunks: &[usize]) -> Res<(Vec<f32>, f64)> {
        let mut s = self.open(id)?;
        let mut at = 0;
        let mut last = None;
        let t = Instant::now();
        for (k, &n) in chunks.iter().enumerate() {
            let emit = k + 1 == chunks.len();
            let r = self.step(&mut [&mut s], &[ids[at..at + n].to_vec()], emit).await?;
            at += n;
            last = r.logits.into_iter().next().flatten();
        }
        let secs = t.elapsed().as_secs_f64();
        self.close(s)?;
        if at != ids.len() {
            return Err("chunks do not cover the prompt".into());
        }
        Ok((last.ok_or("no logits")?, secs))
    }
}

/// G3 trace: P1 and P5 in the same plans, prefill + 16 greedy decode steps.
struct G3Trace {
    tokens: Vec<Vec<Vec<u32>>>,
    receipts: Vec<String>,
    final_logits: Vec<Vec<f32>>,
    decode_secs: f64,
}

async fn g3_trace(e: &Engine, model: &ModelDesc, p1: &[u32], p5: &[u32]) -> Res<G3Trace> {
    let mut d = Direct::new(e, model);
    let mut a = d.open(101)?;
    let mut b = d.open(105)?;
    let mut work = vec![p1.to_vec(), p5.to_vec()];
    let mut tr = G3Trace { tokens: Vec::new(), receipts: Vec::new(), final_logits: Vec::new(), decode_secs: 0.0 };
    for step in 0..=16 {
        let emit = step == 16;
        let t = Instant::now();
        let r = d.step(&mut [&mut a, &mut b], &work, emit).await?;
        if step > 0 {
            tr.decode_secs += t.elapsed().as_secs_f64();
        }
        tr.receipts.push(hex(&r.receipt));
        work = r.tokens.clone();
        tr.tokens.push(r.tokens);
        if emit {
            tr.final_logits = r.logits.into_iter().map(|l| l.unwrap_or_default()).collect();
        }
    }
    d.close(a)?;
    d.close(b)?;
    Ok(tr)
}

// ---- driver (full scheduler) ---------------------------------------------

fn driver_cfg(model: &ModelDesc) -> (PoolConfig, SchedulerConfig) {
    let pool = PoolConfig { page_tokens: PAGE_TOKENS, page_count: 1024, host_page_count: 0, snapshot_count: 24, max_in_flight: 2, executor: ExecutorKind::Mlx };
    let cfg = SchedulerConfig {
        page_tokens: PAGE_TOKENS,
        page_count: 1024,
        snapshot_count: 24,
        vocab_size: model.vocab_size,
        has_recurrent: model.has_recurrent(),
        mode: Mode::Deterministic,
        max_running: 4,
        max_seqs_per_step: 4,
        token_budget: 512,
        prefill_chunk: 512,
        prefix_cache: true,
    };
    (pool, cfg)
}

fn greedy(id: u64, prompt: &[u32], n: u32) -> Request {
    Request { id, prompt: prompt.to_vec(), max_new_tokens: n, sampling: RequestSampling::Greedy, stop_tokens: vec![], cache_salt: vec![] }
}

fn first_divergence(a: &[u32], b: &[u32]) -> Option<usize> {
    (0..a.len().max(b.len())).find(|&i| a.get(i) != b.get(i))
}

fn status_of<T>(r: Result<T, rust_server::rt::engine::EngineError>) -> (i32, String) {
    match r {
        Ok(_) => (abi::RT_OK, "created".into()),
        Err(e) => (e.status, e.message),
    }
}

async fn run(dir: &Path) -> Res<()> {
    let ev = PathBuf::from(EV);
    let prompts: Value = serde_json::from_str(&std::fs::read_to_string(ev.join("prompts.json"))?)?;
    let ids: Vec<(String, Vec<u32>)> = prompts["prompts"]
        .as_array()
        .ok_or("prompts.json: no prompts")?
        .iter()
        .map(|p| (p["id"].as_str().unwrap_or("").to_string(), serde_json::from_value(p["ids"].clone()).unwrap_or_default()))
        .collect();
    let all: Vec<Vec<u32>> = ids.iter().map(|(_, v)| v.clone()).collect();
    if json!(ids_sha256(&all)) != prompts["ids_sha256"] {
        return Err("prompts.json ids do not match their recorded SHA-256".into());
    }
    let r1: Value = serde_json::from_str(&std::fs::read_to_string(ev.join("r1/reference.json"))?)?;
    if r1["prompts_sha256"] != prompts["ids_sha256"] {
        return Err("R1 was run on different prompt ids".into());
    }
    let by_id = |id: &str| -> Res<&Vec<u32>> { Ok(&ids.iter().find(|(k, _)| k == id).ok_or("unknown prompt")?.1) };
    let model = discover(dir)?;
    let weights = discover_weights(dir)?;
    let mut report = serde_json::Map::new();
    let mut gates = serde_json::Map::new();

    // E1: G3 first (fresh allocation sequence), then G1a and G2.
    let (e1, load1) = load(&model, &weights, &direct_pool())?;
    report.insert("load_seconds_e1".into(), json!(load1));
    let g3a = g3_trace(&e1, &model, by_id("P1")?, by_id("P5")?).await?;
    let mut g1a = Vec::new();
    let mut g1a_pass = true;
    let mut prefill = Vec::new();
    let mut p5_logits = Vec::new();
    {
        let mut d = Direct::new(&e1, &model);
        for (k, (id, p)) in ids.iter().enumerate() {
            let (lg, secs) = d.chunked(200 + k as u64, p, &[p.len()]).await?;
            let rf = read_f32(&ev.join(format!("r1/{id}.logits.f32")))?;
            if rf.len() != lg.len() {
                return Err(format!("{id}: R1 logits length {} != {}", rf.len(), lg.len()).into());
            }
            let (e, a, b) = (nrmse(&lg, &rf), argmax(&lg), argmax(&rf));
            let pass = e <= 2e-3 && a == b;
            g1a_pass &= pass;
            g1a.push(json!({"id": id, "len": p.len(), "nrmse": e, "top1_m1": a, "top1_r1": b, "pass": pass}));
            prefill.push(json!({"id": id, "tokens": p.len(), "seconds": secs, "tok_per_s": p.len() as f64 / secs}));
            if id == "P5" {
                p5_logits = lg;
            }
        }
        gates.insert("G1a".into(), json!({"pass": g1a_pass, "threshold_nrmse": 2e-3, "prompts": g1a}));
        let p5 = by_id("P5")?.clone();
        let n = p5.len();
        let mut sevens = vec![7usize; n / 7];
        if n % 7 != 0 {
            sevens.push(n % 7);
        }
        let mut tail = vec![n - 8];
        tail.extend(std::iter::repeat_n(1usize, 8));
        let (lb, _) = d.chunked(301, &p5, &sevens).await?;
        let (lc, _) = d.chunked(302, &p5, &tail).await?;
        let (eb, ec) = (nrmse(&lb, &p5_logits), nrmse(&lc, &p5_logits));
        let t = argmax(&p5_logits);
        let g2 = eb <= 1e-3 && ec <= 1e-3 && argmax(&lb) == t && argmax(&lc) == t;
        gates.insert("G2".into(), json!({"pass": g2, "threshold_nrmse": 1e-3, "chunk7_nrmse": eb, "tail8_nrmse": ec,
            "top1": [t, argmax(&lb), argmax(&lc)]}));
    }
    report.insert("prefill_one_shot".into(), json!(prefill));
    report.insert("decode_g3_tok_per_s".into(), json!(32.0 / g3a.decode_secs));
    drop(e1);

    // E2: G3 again on a fresh engine.
    let (e2, load2) = load(&model, &weights, &direct_pool())?;
    report.insert("load_seconds_e2".into(), json!(load2));
    let g3b = g3_trace(&e2, &model, by_id("P1")?, by_id("P5")?).await?;
    drop(e2);
    let logits_equal = g3a.final_logits.len() == g3b.final_logits.len()
        && g3a.final_logits.iter().zip(&g3b.final_logits).all(|(x, y)| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()));
    let g3 = g3a.tokens == g3b.tokens && g3a.receipts == g3b.receipts && logits_equal;
    gates.insert("G3".into(), json!({"pass": g3, "tokens_equal": g3a.tokens == g3b.tokens,
        "receipts_equal": g3a.receipts == g3b.receipts, "final_logits_bitwise_equal": logits_equal,
        "receipts": g3a.receipts, "tokens": g3a.tokens}));

    // E3 + driver D1: G1b, G4, G5 (warm).
    let tok = tokenizer(dir)?;
    let p5s = encode(&tok, &format!("{P4}\n\n{P2}\n\n{P4}\n\n{P3}{SUMMARIZE}"))?;
    let (pool, cfg) = driver_cfg(&model);
    let (e3, load3) = load(&model, &weights, &pool)?;
    report.insert("load_seconds_e3".into(), json!(load3));
    let (h, task) = spawn(Arc::new(e3), cfg.clone(), Box::new(LruPolicy::new()))?;
    let mut next_id = 1u64;
    let mut gen = |p: &[u32], n: u32| {
        next_id += 1;
        greedy(next_id, p, n)
    };
    let r1res = r1["results"].as_array().ok_or("R1 results missing")?.clone();
    let mut g1b = Vec::new();
    let (mut near_ties, mut g1b_hard_fail) = (0, false);
    let t = Instant::now();
    for (id, p) in &ids {
        let c: Completion = h.generate(gen(p, 32)).await?;
        let r = r1res.iter().find(|x| x["id"] == json!(id)).ok_or("R1 result missing")?;
        let want: Vec<u32> = serde_json::from_value(r["greedy_tokens"].clone())?;
        let margins: Vec<f64> = serde_json::from_value(r["greedy_top2_margins"].clone())?;
        let div = first_divergence(&c.tokens, &want);
        let verdict = match div {
            None => "identical".to_string(),
            Some(i) if margins.get(i).is_some_and(|m| *m < 1e-2) => {
                near_ties += 1;
                format!("near-tie at {i} (R1 margin {:.3e})", margins[i])
            }
            Some(i) => {
                g1b_hard_fail = true;
                format!("diverged at {i} (R1 margin {:.3e})", margins.get(i).copied().unwrap_or(f64::NAN))
            }
        };
        g1b.push(json!({"id": id, "m1": c.tokens, "r1": want, "verdict": verdict, "prefix_hit_tokens": c.prefix_hit_tokens}));
    }
    report.insert("g1b_driver_seconds".into(), json!(t.elapsed().as_secs_f64()));
    gates.insert("G1b".into(), json!({"pass": !g1b_hard_fail && near_ties <= 1, "near_ties": near_ties, "prompts": g1b}));

    let mut alone = Vec::new();
    for id in ["P1", "P3", "P6"] {
        alone.push(h.generate(gen(by_id(id)?, 24)).await?.tokens);
    }
    let futs: Vec<_> = ["P1", "P3", "P6"]
        .iter()
        .map(|id| {
            let h = h.clone();
            let req = gen(by_id(id).expect("prompt"), 24);
            tokio::spawn(async move { h.generate(req).await })
        })
        .collect();
    let mut together = Vec::new();
    for f in futs {
        together.push(f.await??.tokens);
    }
    gates.insert("G4".into(), json!({"pass": alone == together, "alone": alone, "concurrent": together}));

    let _ = h.generate(gen(by_id("P5")?, 24)).await?;
    let warm = h.generate(gen(&p5s, 24)).await?;
    drop(h);
    let stats = task.await??;
    report.insert("driver_stats".into(), json!({"steps": stats.steps, "prefill_tokens": stats.prefill_tokens,
        "decode_tokens": stats.decode_tokens, "prefix_hit_tokens": stats.prefix_hit_tokens}));

    // E4 + fresh driver D2: the cold run for G5.
    let (e4, _) = load(&model, &weights, &pool)?;
    let (h2, task2) = spawn(Arc::new(e4), cfg, Box::new(LruPolicy::new()))?;
    let cold = h2.generate(greedy(1, &p5s, 24)).await?;
    drop(h2);
    task2.await??;
    let g5 = warm.prefix_hit_tokens >= PAGE_TOKENS && warm.tokens == cold.tokens;
    gates.insert("G5".into(), json!({"pass": g5, "warm_prefix_hit_tokens": warm.prefix_hit_tokens,
        "warm": warm.tokens, "cold": cold.tokens, "prompt_ids": p5s}));

    // G6: fail-closed creation (the no-rt-mlx build is the cargo test
    // rt::tests::engine_tests::weighted_engine_unsupported_without_rt_mlx).
    let mut g6 = Vec::new();
    let mut dense = model.clone();
    for l in &mut dense.layers {
        l.mlp_kind = abi::RT_MLP_DENSE;
    }
    let (st, msg) = status_of(Engine::create_weighted(&dense, &weights, &direct_pool()));
    g6.push(json!({"case": "dense MLP", "status": st, "message": msg, "pass": st == abi::RT_UNSUPPORTED}));
    let mut w = weights.clone();
    w.shards[0] = dir.join("missing.safetensors");
    let (st, msg) = status_of(Engine::create_weighted(&model, &w, &direct_pool()));
    g6.push(json!({"case": "missing shard", "status": st, "message": msg,
        "pass": st == abi::RT_INVALID_ARGUMENT && msg.contains("missing.safetensors")}));
    let mut w = weights.clone();
    w.shards.truncate(1);
    let (st, msg) = status_of(Engine::create_weighted(&model, &w, &direct_pool()));
    g6.push(json!({"case": "missing tensor", "status": st, "message": msg,
        "pass": st == abi::RT_INVALID_ARGUMENT && msg.contains("missing tensor")}));
    let mut w = weights.clone();
    w.moe_experts -= 1;
    let (st, msg) = status_of(Engine::create_weighted(&model, &w, &direct_pool()));
    g6.push(json!({"case": "wrong expert count", "status": st, "message": msg,
        "pass": st == abi::RT_INVALID_ARGUMENT && msg.contains("has shape")}));
    let g6_pass = g6.iter().all(|c| c["pass"] == json!(true));
    gates.insert("G6".into(), json!({"pass": g6_pass, "cases": g6}));

    // A1: calibrated bound on P9-P16 (PROPOSED, owner decision).
    // Uses prompt_texts_a1() and R1 logits from r1/.
    // Calibrated bound: NRMSE(M1,R1) <= 2 * max(chunk7_nrmse, r1k_nrmse).
    // chunk7_nrmse is 0 (no chunking effect in R1).
    // r1k_nrmse requires R1 with gated-delta kernel swapped (not yet computed).
    // Using a generous placeholder threshold until R1k data is available.
    let (e_a1, _) = load(&model, &weights, &direct_pool())?;
    let mut d_a1 = Direct::new(&e_a1, &model);
    let mut a1 = Vec::new();
    let mut a1_pass = true;
    for (id, text) in prompt_texts_a1() {
        let ids = encode(&tok, &text)?;
        let (lg, _) = d_a1.chunked(2000 + a1.len() as u64, &ids, &[ids.len()]).await?;
        let r1_path = ev.join("r1").join(format!("{}.logits.f32", id));
        if r1_path.exists() {
            let r1l = read_f32(&r1_path)?;
            let nrmse = nrmse(&lg, &r1l);
            let top1_m1 = argmax(&lg);
            let top1_r1 = argmax(&r1l);
            // Placeholder threshold: 0.7 (generous, until calibrated bound is computed)
            let pass = nrmse <= 0.7 && top1_m1 == top1_r1;
            if !pass { a1_pass = false; }
            a1.push(json!({"id": id, "nrmse": nrmse, "top1_m1": top1_m1, "top1_r1": top1_r1, "pass": pass}));
        } else {
            a1.push(json!({"id": id, "error": "R1 logits missing", "pass": false}));
            a1_pass = false;
        }
    }
    gates.insert("A1".into(), json!({"pass": a1_pass, "threshold_nrmse": 0.7, "note": "placeholder threshold until R1k variability computed", "prompts": a1}));

    let all_pass = gates.values().all(|g| g["pass"] == json!(true));
    let judge = json!({
        "arm": "M1", "reference": {"id": "R1", "mlx_lm": r1["mlx_lm"], "mlx": r1["mlx"]},
        "checkpoint": dir, "weights_manifest_sha256": hex(&model.weights_sha256),
        "prompts_sha256": prompts["ids_sha256"], "freeze": serde_json::from_str::<Value>(&std::fs::read_to_string(ev.join("FREEZE.json"))?)?,
        "gates": gates, "report_only": report,
        "verdict": if all_pass { "G1a-G6 PASS (G7 suites run separately)" } else { "FAIL" },
    });
    std::fs::write(ev.join("judge.json"), serde_json::to_string_pretty(&judge)? + "\n")?;
    for (k, g) in judge["gates"].as_object().ok_or("gates")? {
        println!("{k}: {}", if g["pass"] == json!(true) { "PASS" } else { "FAIL" });
    }
    println!("verdict: {}", judge["verdict"]);
    Ok(())
}

/// Diagnostic (not a gate): write M1 one-shot last-position logits for every
/// frozen prompt to evidence/rt-moe-e2e/m1/<id>.logits.f32 for offline
/// root-cause comparison (failure ledger F1).
async fn dump(dir: &Path) -> Res<()> {
    let ev = PathBuf::from(EV);
    let prompts: Value = serde_json::from_str(&std::fs::read_to_string(ev.join("prompts.json"))?)?;
    let model = discover(dir)?;
    let weights = discover_weights(dir)?;
    let (e, _) = load(&model, &weights, &direct_pool())?;
    let mut d = Direct::new(&e, &model);
    std::fs::create_dir_all(ev.join("m1"))?;
    for (k, p) in prompts["prompts"].as_array().ok_or("no prompts")?.iter().enumerate() {
        let id = p["id"].as_str().ok_or("id")?;
        let ids: Vec<u32> = serde_json::from_value(p["ids"].clone())?;
        let (lg, _) = d.chunked(900 + k as u64, &ids, &[ids.len()]).await?;
        let bytes: Vec<u8> = lg.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(ev.join(format!("m1/{id}.logits.f32")), bytes)?;
        println!("{id}: {} logits", lg.len());
    }
    Ok(())
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    let r = match (args.get(1).map(String::as_str), args.get(2)) {
        (Some("tokenize"), Some(d)) => tokenize(Path::new(d)),
        (Some("run"), Some(d)) => run(Path::new(d)).await,
        (Some("dump"), Some(d)) => dump(Path::new(d)).await,
        _ => Err("usage: rt_moe_gates (tokenize|run|dump) <checkpoint_dir>".into()),
    };
    if let Err(e) = r {
        eprintln!("rt_moe_gates: {e}");
        std::process::exit(1);
    }
}
