//! Harness for track B1 (SSD KV tier), docs/RT_B1_SSD_KV_TIER.md. Gates are driven by scripts/frontier/b1_gates.sh.
//!
//!   rt_b1_gates eid <ckpt>      prompt decoded after restoring its prefix from the SSD tier == from scratch
//!   rt_b1_gates corrupt <ckpt>  a flipped byte in a page file is rejected, the block recomputed, the run succeeds
//!   rt_b1_gates restore <ckpt>  restore(32k prefix) vs recompute prefill(32k): prints `ratio=<restore/recompute>`
//!   rt_b1_gates sched <ckpt>    end-to-end through the real scheduler driver: persist (SsdSink) -> fresh engine ->
//!                               SSD prefix hit via Persistence.restore -> decode; logits sha256 == recompute
//!
//! Direct-engine plans (no scheduler), 16-token pages, 2048-token prefill chunks, logits sha256 per step.
//!   rt_b1_gates bench <ckpt>    dev aid: restore the 32k prefix of an existing store with several worker counts
//! Store root: $RT_B1_STORE, else <tmp>/rt-b1-gates/<mode>, outside the repository tree so gate runs never change
//! the files the frontier loop hashes (wiped at start of each gate; never inside iCloud folders).
#[path = "common/direct.rs"]
mod direct;

use direct::{hex, Direct, Res, Seq};
use rust_server::rt::discover::{discover, discover_weights, ModelDesc};
use rust_server::rt::engine::{Engine, ExecutorKind, PoolConfig};
use rust_server::rt::determinism::Mode;
use rust_server::rt::policy::LruPolicy;
use rust_server::rt::scheduler::driver::{spawn_full, BlockRecord, PersistSink, Persistence, StateRecord};
use rust_server::rt::scheduler::{Request, RequestSampling, SchedulerConfig};
use rust_server::rt::store::kv_tier::KvTierConfig;
use rust_server::rt::store::receipts::ReceiptLog;
use rust_server::rt::store::ssd::{chain_hashes, check_root, log_restore, PrefixReport, SsdSink, SsdTier};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const PT: usize = 16;
const CHUNK: usize = 2048;
const SALT: &[u8] = b"rt-b1-gate";
const DECODE: usize = 16;
const SNAPS: u32 = 40; // scheduler snapshot slots: the hybrid scheduler snapshots every block, so the SSD hit depth is bounded by this

fn engine(dir: &Path, pages: usize) -> Res<(Engine, ModelDesc)> {
    engine_s(dir, pages, 4)
}

fn engine_s(dir: &Path, pages: usize, snaps: u32) -> Res<(Engine, ModelDesc)> {
    let model = discover(dir)?;
    let weights = discover_weights(dir)?;
    let pool = PoolConfig {
        page_tokens: PT as u32,
        page_count: pages as u32,
        host_page_count: 0,
        snapshot_count: snaps,
        max_in_flight: 2,
        executor: ExecutorKind::Mlx,
    };
    let e = Engine::create_weighted(&model, &weights, &pool)?;
    Ok((e, model))
}

fn prompt(id: &str) -> Res<Vec<u32>> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string("evidence/rt-s1/prompts_long.json")?)?;
    let e = v["prompts"].as_array().ok_or("prompts")?.iter().find(|x| x["id"] == json!(id)).ok_or("prompt id")?;
    Ok(serde_json::from_value(e["ids"].clone())?)
}

fn store_root(mode: &str) -> Res<PathBuf> {
    if let Some(p) = std::env::var_os("RT_B1_STORE") {
        return Ok(PathBuf::from(p));
    }
    let root = std::env::temp_dir().join("rt-b1-gates").join(mode);
    check_root(&root)?;
    Ok(root)
}

fn fresh_root(mode: &str) -> Res<PathBuf> {
    let root = store_root(mode)?;
    if root.exists() {
        if !root.to_string_lossy().contains("rt-b1-gates") && std::env::var_os("RT_B1_STORE").is_none() {
            return Err(format!("refusing to wipe {}", root.display()).into());
        }
        std::fs::remove_dir_all(&root)?;
    }
    Ok(root)
}

fn tier_cfg(e: &Engine, model: &ModelDesc) -> Res<KvTierConfig> {
    Ok(KvTierConfig::from_engine(e, model, "rt-b1", "qwen3.6cyber")?)
}

fn sha_logits(l: &Option<Vec<f32>>) -> String {
    let bytes: Vec<u8> = l.as_deref().unwrap_or(&[]).iter().flat_map(|x| x.to_le_bytes()).collect();
    hex(&Sha256::digest(&bytes))
}

type Trace = Vec<(Vec<u32>, String)>;

/// Chunked prefill of `ids[start..]` then `decode` greedy steps. Returns per-step (tokens, logits sha256)
/// starting with the final prefill step. With `keep_states`, the recurrent snapshot at every chunk end is
/// returned as (end token, state).
async fn drive(d: &mut Direct<'_>, s: &mut Seq, ids: &[u32], start: usize, decode: usize, keep_states: bool, emit_final: bool)
    -> Res<(Trace, Vec<(usize, Vec<f32>)>)> {
    let e = d.e;
    let mut tr: Trace = Vec::new();
    let mut states = Vec::new();
    let mut next: Vec<u32> = Vec::new();
    let chunks: Vec<Vec<u32>> = ids[start..].chunks(CHUNK).map(|c| c.to_vec()).collect();
    let n = chunks.len();
    for (ci, c) in chunks.into_iter().enumerate() {
        let last = ci + 1 == n;
        let r = d.step(&mut [&mut *s], &[c], last && emit_final).await?;
        if keep_states {
            let cur = s.snaps[s.cur.ok_or("no snapshot after step")?];
            states.push((s.ctx as usize, e.read_snapshot(cur)?));
        }
        if last {
            if emit_final {
                tr.push((r.tokens[0].clone(), sha_logits(&r.logits[0])));
            }
            next = r.tokens[0].clone();
        }
    }
    for _ in 0..decode {
        let r = d.step(&mut [&mut *s], &[next.clone()], true).await?;
        tr.push((r.tokens[0].clone(), sha_logits(&r.logits[0])));
        next = r.tokens[0].clone();
    }
    Ok((tr, states))
}

/// Write-behind persist (through the real SsdSink) of every full block of `s` plus the given snapshots.
fn persist(e: &Engine, tier: &Arc<SsdTier>, s: &Seq, ids: &[u32], states: Vec<(usize, Vec<f32>)>) -> Res<(u64, u64)> {
    let hashes = chain_hashes(ids, SALT, PT);
    let mut sink = SsdSink::start(tier.clone(), Some(tier_receipts(tier)?))?;
    for (i, h) in hashes.iter().enumerate() {
        sink.block(BlockRecord {
            hash: *h,
            parent: if i == 0 { None } else { Some(hashes[i - 1]) },
            block_index: i as u32,
            tokens: ids[i * PT..(i + 1) * PT].to_vec(),
            salt: SALT.to_vec(),
            page: e.read_page(s.pages[i])?,
            node: None,
        });
    }
    for (end, st) in states {
        sink.state(StateRecord { hash: hashes[end / PT - 1], state: st });
    }
    let st = sink.finish();
    if st.failures != 0 {
        return Err(format!("sink failures: {}", st.failures).into());
    }
    Ok((st.blocks_written, st.states_written))
}

fn tier_receipts(tier: &SsdTier) -> Res<PathBuf> {
    let p = tier.store().block_path(&[0u8; 32]).parent().ok_or("store dir")?.join("receipts.sqlite");
    Ok(p)
}

/// Restore the prompt's prefix into freshly allocated pages and a snapshot slot: file read, digest
/// verification, f32 -> bf16 write into the pool, snapshot write. Returns a sequence positioned at the cut.
fn restore_into(e: &Engine, d: &Direct<'_>, tier: &SsdTier, ids: &[u32], id: u64) -> Res<(Seq, PrefixReport)> {
    let n = ids.len() / PT;
    let pages = e.alloc_pages(n as u32)?;
    let states: Mutex<BTreeMap<usize, Vec<f32>>> = Mutex::new(BTreeMap::new());
    let rep = tier.restore_prefix(ids, SALT, |i, b| {
        e.write_page(pages[i], &b.page).map_err(|x| x.to_string())?;
        if let Some(st) = b.state {
            states.lock().map_err(|_| "poisoned".to_string())?.insert(i, st);
        }
        Ok(())
    })?;
    let u = rep.usable_blocks;
    if u < n {
        e.free_pages(&pages[u..])?;
    }
    let mut s = d.open(id)?;
    s.pages = pages[..u].to_vec();
    if u > 0 {
        let st = states.into_inner().map_err(|_| "poisoned")?.remove(&(u - 1)).ok_or("no snapshot at the cut block")?;
        e.write_snapshot(s.snaps[0], &st)?;
        s.cur = Some(0);
        s.ctx = (u * PT) as u32;
    }
    Ok((s, rep))
}

fn log_receipt(tier: &SsdTier, ids: &[u32], rep: &PrefixReport) -> Res<()> {
    let log = ReceiptLog::open(&tier_receipts(tier)?)?;
    log_restore(&log, ids, SALT, PT, rep)?;
    Ok(())
}

fn report_json(r: &PrefixReport) -> Value {
    json!({"offered": r.blocks_offered, "verified": r.blocks_verified, "usable": r.usable_blocks,
           "rejected": r.rejected.iter().map(|(i, w)| json!({"block": i, "why": w})).collect::<Vec<_>>(),
           "bytes_read": r.bytes_read, "ms": r.elapsed.as_secs_f64() * 1e3})
}

fn first_div(a: &Trace, b: &Trace) -> Value {
    if a.len() != b.len() {
        return json!("length");
    }
    a.iter().zip(b).position(|(x, y)| x != y).map_or(Value::Null, |i| json!(i))
}

/// Scratch arm: compute from nothing, persist the prefix (pages + chunk-boundary snapshots) through the sink.
async fn scratch_arm(dir: &Path, mode: &str, ids: &[u32]) -> Res<(Trace, PathBuf)> {
    let (e, model) = engine(dir, (ids.len() + DECODE + 64) / PT + 8)?;
    let root = fresh_root(mode)?;
    let tier = Arc::new(SsdTier::open(&root, tier_cfg(&e, &model)?)?);
    let mut d = Direct::new(&e, &model);
    let mut s = d.open(7001)?;
    let (tr, states) = drive(&mut d, &mut s, ids, 0, DECODE, true, true).await?;
    let (nb, ns) = persist(&e, &tier, &s, ids, states)?;
    eprintln!("scratch: persisted {nb} blocks + {ns} snapshots to {}", root.display());
    d.close(s)?;
    Ok((tr, root))
}

async fn eid(dir: &Path) -> Res<()> {
    let all = prompt("LC8k")?;
    let ids = &all[..8192];
    let (scratch, root) = scratch_arm(dir, "eid", ids).await?; // engine dropped here
    let (e, model) = engine(dir, (ids.len() + DECODE + 64) / PT + 8)?; // fresh engine: no state carried over
    let tier = SsdTier::open(&root, tier_cfg(&e, &model)?)?.with_nocache(true);
    let mut d = Direct::new(&e, &model);
    let cut = 6144; // restore the first 3 chunks, recompute the last one
    let (mut s, rep) = restore_into(&e, &d, &tier, &ids[..cut], 7002)?;
    if rep.usable_blocks * PT != cut {
        return Err(format!("expected {cut} restorable tokens, got {}", rep.usable_blocks * PT).into());
    }
    log_receipt(&tier, &ids[..cut], &rep)?;
    let (restored, _) = drive(&mut d, &mut s, ids, cut, DECODE, false, true).await?;
    let div = first_div(&scratch, &restored);
    let pass = div.is_null() && scratch.len() == DECODE + 1 && rep.rejected.is_empty();
    println!("{}", json!({"gate": "eid", "pass": pass, "steps": scratch.len(), "first_divergence": div,
                          "restored_tokens": cut, "restore": report_json(&rep),
                          "scratch_sha256": scratch.iter().map(|x| x.1.clone()).collect::<Vec<_>>(),
                          "label": "LIVE-MEASURED"}));
    if pass { Ok(()) } else { Err("E-ID failed".into()) }
}

async fn corrupt(dir: &Path) -> Res<()> {
    let all = prompt("LC8k")?;
    let ids = &all[..6144];
    let (scratch, root) = scratch_arm(dir, "corrupt", ids).await?;
    let victim = 130usize;
    let (e, model) = engine(dir, (ids.len() + DECODE + 64) / PT + 8)?;
    let tier = SsdTier::open(&root, tier_cfg(&e, &model)?)?.with_nocache(true);
    let hashes = chain_hashes(ids, SALT, PT);
    let path = tier.store().block_path(&hashes[victim]);
    let mut raw = std::fs::read(&path)?;
    let at = raw.len() / 2; // inside the f32 page data: the FlatBuffers structure still verifies
    raw[at] ^= 0x01;
    std::fs::write(&path, raw)?;
    let mut d = Direct::new(&e, &model);
    let (mut s, rep) = restore_into(&e, &d, &tier, ids, 7003)?;
    log_receipt(&tier, ids, &rep)?;
    let rejected_by_digest = rep.rejected.iter().any(|(i, w)| *i == victim && w.contains("page_digest mismatch"));
    let cut_ok = rep.blocks_verified == victim && rep.usable_blocks * PT == CHUNK; // snapshot boundary at 2048
    let ran = drive(&mut d, &mut s, ids, rep.usable_blocks * PT, DECODE, false, true).await;
    let (restored, run_ok) = match ran {
        Ok((t, _)) => (t, true),
        Err(e) => {
            eprintln!("run failed: {e}");
            (Vec::new(), false)
        }
    };
    let div = first_div(&scratch, &restored);
    let pass = rejected_by_digest && cut_ok && run_ok && div.is_null();
    println!("{}", json!({"gate": "corrupt", "pass": pass, "flipped_block": victim, "flipped_offset": at,
                          "rejected_by_digest": rejected_by_digest, "prefix_cut_ok": cut_ok, "run_ok": run_ok,
                          "first_divergence": div, "restore": report_json(&rep), "label": "LIVE-MEASURED"}));
    if pass { Ok(()) } else { Err("corrupt gate failed".into()) }
}

async fn restore(dir: &Path) -> Res<()> {
    let ids = prompt("LC32k")?;
    let n = ids.len() / PT;
    let (e, model) = engine(dir, 2 * n + 2 * (CHUNK / PT) + 64)?;
    let root = fresh_root("restore")?;
    let cfg = tier_cfg(&e, &model)?;
    let tier = Arc::new(SsdTier::open(&root, cfg.clone())?);
    let mut d = Direct::new(&e, &model);
    // Warm-up (untimed): Metal kernel compilation, allocator, on a throwaway sequence.
    {
        let mut w = d.open(7100)?;
        drive(&mut d, &mut w, &ids[..CHUNK], 0, 0, false, false).await?;
        d.close(w)?;
    }
    // Recompute: 16 chunked prefill steps for the 32k prompt (no logits), timed.
    let mut s = d.open(7101)?;
    let t0 = Instant::now();
    for c in ids.chunks(CHUNK) {
        d.step(&mut [&mut s], &[c.to_vec()], false).await?;
    }
    let recompute_ms_incl = t0.elapsed().as_secs_f64() * 1e3;
    // Persist (untimed, through the real write-behind sink): all 2048 blocks and the boundary snapshot.
    let cur = s.snaps[s.cur.ok_or("snapshot")?];
    let states = vec![(s.ctx as usize, e.read_snapshot(cur)?)];
    let (nb, ns) = persist(&e, &tier, &s, &ids, states)?;
    eprintln!("persisted {nb} blocks + {ns} snapshots");
    // Restore (timed): cold reads (F_NOCACHE), then warm reads.
    let cold = SsdTier::open(&root, cfg.clone())?.with_nocache(true);
    let warm = SsdTier::open(&root, cfg)?;
    let t1 = Instant::now();
    let (rs, rep) = restore_into(&e, &d, &cold, &ids, 7102)?;
    let restore_ms = t1.elapsed().as_secs_f64() * 1e3;
    // Integrity (untimed): every restored page is bit-identical to the computed one.
    let mut equal = rep.usable_blocks == n;
    for i in 0..rs.pages.len().min(n) {
        if equal && e.read_page(rs.pages[i])?.iter().map(|x| x.to_bits()).ne(e.read_page(s.pages[i])?.iter().map(|x| x.to_bits())) {
            equal = false;
        }
    }
    d.close(rs)?;
    let t2 = Instant::now();
    let (rs2, rep2) = restore_into(&e, &d, &warm, &ids, 7103)?;
    let restore_warm_ms = t2.elapsed().as_secs_f64() * 1e3;
    d.close(rs2)?;
    d.close(s)?;
    let ratio = restore_ms / recompute_ms_incl;
    let ratio_warm = restore_warm_ms / recompute_ms_incl;
    println!("{}", json!({"gate": "restore", "tokens": ids.len(), "blocks": n, "recompute_ms": recompute_ms_incl,
                          "restore_cold_ms": restore_ms, "restore_warm_ms": restore_warm_ms,
                          "bytes_read": rep.bytes_read, "bytes_per_s": rep.bytes_read as f64 / (restore_ms / 1e3),
                          "bit_identical_to_computed": equal, "usable_blocks": [rep.usable_blocks, rep2.usable_blocks],
                          "label": "LIVE-MEASURED, F_NOCACHE reads (page-cache residency not controlled)"}));
    println!("ratio_warm={ratio_warm:.5}");
    println!("ratio={ratio:.5}");
    if !equal || rep2.usable_blocks != n {
        return Err("restored pages differ from computed pages".into());
    }
    Ok(())
}

/// Dev aid: restore the 32k prefix from an existing store (RT_B1_STORE, default the restore gate's) with
/// several worker counts, no recompute. Prints one line per run.
async fn bench(dir: &Path) -> Res<()> {
    let ids = prompt("LC32k")?;
    let n = ids.len() / PT;
    let (e, model) = engine(dir, n + CHUNK / PT + 64)?;
    let root = store_root("restore")?;
    let cfg = tier_cfg(&e, &model)?;
    let d = Direct::new(&e, &model);
    for workers in [4usize, 8, 12, 16, 8] {
        for nocache in [true, false] {
            let tier = SsdTier::open(&root, cfg.clone())?.with_nocache(nocache).with_workers(workers);
            let t = Instant::now();
            let (s, rep) = restore_into(&e, &d, &tier, &ids, 7200)?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            println!("workers={workers} nocache={nocache} ms={ms:.1} usable={}", rep.usable_blocks);
            d.close(s)?;
        }
    }
    Ok(())
}

/// End-to-end through the real scheduler: run 1 recomputes and persists (write-behind SsdSink via
/// Persistence), run 2 is a fresh engine whose prefix is loaded from the SSD tier through
/// Persistence.restore (adopt_block -> trie -> pages), then decodes. Final-row logits sha256 per step must match.
async fn sched(dir: &Path) -> Res<()> {
    let all = prompt("LC8k")?;
    let ids: Vec<u32> = all[..6200].to_vec(); // 6144 = 3 chunks + a 56-token tail
    let pages = 2 * (ids.len() + DECODE + 64) / PT + 16;
    let root = fresh_root("sched")?;
    let mk = |model: &ModelDesc| SchedulerConfig {
        page_tokens: PT as u32,
        page_count: pages as u32,
        snapshot_count: SNAPS,
        vocab_size: model.vocab_size,
        has_recurrent: model.has_recurrent(),
        mode: Mode::Deterministic,
        max_running: 2,
        max_seqs_per_step: 2,
        token_budget: CHUNK as u32,
        prefill_chunk: CHUNK as u32,
        prefix_cache: true,
    };
    let req = || Request {
        id: 1,
        prompt: ids.clone(),
        max_new_tokens: DECODE as u32,
        sampling: RequestSampling::Greedy,
        stop_tokens: vec![],
        cache_salt: SALT.to_vec(),
    };
    type Taps = Arc<Mutex<Vec<String>>>;
    let tap = |t: &Taps| -> rust_server::rt::scheduler::driver::LogitsTap {
        let t = t.clone();
        Box::new(move |_id, l| t.lock().expect("tap").push(sha_logits(&Some(l.to_vec()))))
    };
    // Run 1: recompute, persistence on.
    let t1: Taps = Arc::new(Mutex::new(Vec::new()));
    let (c1, stats1) = {
        let (e, model) = engine_s(dir, pages, SNAPS)?;
        let e = Arc::new(e);
        let tier = Arc::new(SsdTier::open(&root, tier_cfg(&e, &model)?)?);
        let sink = SsdSink::start(tier.clone(), Some(tier_receipts(&tier)?))?;
        let p = Persistence { restore: Vec::new(), sink: Box::new(sink) };
        let (h, task, _) = spawn_full(e.clone(), mk(&model), Box::new(LruPolicy::new()), Some(p), Some(tap(&t1)))?;
        let c = h.generate(req()).await?;
        drop(h);
        task.await??;
        (c, tier.stats())
    };
    // Run 2: fresh engine (nothing resident), prefix from the SSD tier.
    let t2: Taps = Arc::new(Mutex::new(Vec::new()));
    let (e, model) = engine_s(dir, pages, SNAPS)?;
    let e = Arc::new(e);
    let tier = Arc::new(SsdTier::open(&root, tier_cfg(&e, &model)?)?.with_nocache(true));
    let (blocks, rep) = tier.load_prefix(&ids, SALT)?;
    log_receipt(&tier, &ids, &rep)?;
    let usable = rep.usable_blocks;
    let sink = SsdSink::start(tier.clone(), Some(tier_receipts(&tier)?))?;
    let p = Persistence { restore: blocks, sink: Box::new(sink) };
    let (h, task, rr) = spawn_full(e.clone(), mk(&model), Box::new(LruPolicy::new()), Some(p), Some(tap(&t2)))?;
    let c2 = h.generate(req()).await?;
    drop(h);
    task.await??;
    let (l1, l2) = (t1.lock().expect("t1").clone(), t2.lock().expect("t2").clone());
    let tail_equal = l2.len() <= l1.len() && !l2.is_empty() && l1[l1.len() - l2.len()..] == l2[..];
    let pass = c1.tokens == c2.tokens
        && c1.prefix_hit_tokens == 0
        && usable > 0
        && c2.prefix_hit_tokens as usize == usable * PT
        && rr.adopted as usize == usable
        && rep.rejected.is_empty()
        && tail_equal
        && l2.len() >= DECODE; // suffix prefill steps + (DECODE - 1) decode steps
    println!("{}", json!({"gate": "sched", "pass": pass, "tokens_equal": c1.tokens == c2.tokens,
                          "prefix_hit_tokens": [c1.prefix_hit_tokens, c2.prefix_hit_tokens], "usable_blocks": usable,
                          "adopted": rr.adopted, "with_state": rr.with_state, "refused": rr.refused,
                          "steps": [l1.len(), l2.len()], "logits_tail_equal": tail_equal,
                          "logits_sha256_restored": l2, "ssd_bytes": stats1.total_bytes, "restore": report_json(&rep),
                          "label": "LIVE-MEASURED"}));
    if pass { Ok(()) } else { Err("sched gate failed".into()) }
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    let r = match (args.get(1).map(String::as_str), args.get(2)) {
        (Some("eid"), Some(d)) => eid(Path::new(d)).await,
        (Some("corrupt"), Some(d)) => corrupt(Path::new(d)).await,
        (Some("restore"), Some(d)) => restore(Path::new(d)).await,
        (Some("bench"), Some(d)) => bench(Path::new(d)).await,
        (Some("sched"), Some(d)) => sched(Path::new(d)).await,
        _ => Err("usage: rt_b1_gates (eid|corrupt|restore|sched|bench) <ckpt>".into()),
    };
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
