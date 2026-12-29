//! Packet PIECE-SERVE (ONE_MIND.md §8.4.76, `evidence/metal4/piece-serve/
//! PREREG.txt`), on real weights (`mlx` feature): prompts read in pieces of up
//! to 512 tokens through the driver. The cut, the step budget and the stride
//! are what `om-server --piece-tokens` plans (`om_server::mlx::plan_sourced`).
//! Under the typed index this test also gives states up by value
//! (`resume_value`, MEM-8) in a store of 2 + pages/8 states a sequence, which
//! no server plan does: it was the plan of this packet's own switch,
//! withdrawn 2026-12-28 for `--piece-tokens`
//! (`evidence/metal4/piece-serve/RESULTS.txt` says what that leaves owed).
//! `OM_PIECE_BY_VALUE=0` runs Part B on the served plan's own two fields
//! instead (packet PIECE-256): no state given up by value, and
//! `--checkpoint-stride 1`, a state at every page edge in a store of 2 + pages
//! states a sequence, for three sequences of 2,688 tokens (see `SHORT_CONTEXT_PAGES`).
//! The server's own attach is refused off the real M1, so this goes through
//! the driver, as `mlx_residency.rs` does.
//!
//! `OM_STEP_MODEL` names a Qwen3.5-0.8B folder and `OM_STEP_PROMPTS` a file of
//! prompts, a line each of token ids, six of 2,600 ids or more
//! (`scripts/bench/rows_share_inproc.py --prompts`). Both tests print and are
//! run by hand or by `.github/workflows/piece-serve.yml`.
//!
//! Provenance: written in this repository (2026-12-28, packet PIECE-SERVE).
#![cfg(feature = "mlx")]

mod mlx_fixture;
use mlx_fixture::attach;

use om_core::Identity;
use om_drive::{
    regulator_policy, unit_weights, DriveConfig, Driver, EngineSpec, Executor, Outcome,
    PlannedMemory,
};
use om_engine_sys::engine::PageId;
use om_ir::text::{Span, SpanKind};
use om_regulator::ir::regulator::Mode;
use om_sched::types::{Lane, Request, RequestSampling, SchedulerConfig};
use om_sched::PrefixIndex;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

/// The page of both proven checkpoints (`om_server::mlx::PROVEN`).
const PAGE: u32 = 64;
/// `--context 4096`, in pages.
const CONTEXT_PAGES: u32 = 4096 / PAGE;
/// `--context 2688`, in pages: the least that holds the longest request here
/// (2,650 ids and 16 new). A state at every page edge of 4,096 tokens is a
/// store of 5.3 GB for four sequences, over the largest buffer of the runner's
/// GPU (3.76 GB; run 52351932560); at 2,688 and three sequences it is 2.7 GB.
const SHORT_CONTEXT_PAGES: u32 = 2688 / PAGE;
/// New tokens of a judged reply, as G-DAG-1.
const NEW: u32 = 16;

fn prompts() -> Vec<Vec<u32>> {
    let path = std::env::var_os("OM_STEP_PROMPTS").expect("OM_STEP_PROMPTS names the prompts");
    let all: Vec<Vec<u32>> = std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| l.split(' ').map(|t| t.parse().unwrap()).collect())
        .collect();
    assert!(
        all.len() >= 6 && all.iter().all(|p| p.len() >= 2600),
        "six prompts of 2,600 ids or more are needed (lengths={:?})",
        all.iter().map(Vec::len).collect::<Vec<_>>()
    );
    all
}

fn model() -> (EngineSpec, Identity) {
    let dir = PathBuf::from(std::env::var_os("OM_STEP_MODEL").expect("OM_STEP_MODEL"));
    let (mut spec, identity) = attach(&dir);
    let Executor::Mlx(source) = &mut spec.executor else {
        unreachable!()
    };
    // The server's defaults.
    (source.overlap, source.state_residency) = (true, true);
    (spec, identity)
}

/// What the server plans for `--context <64 * pages> --max-running <n>` and, with a
/// stride, `--prefix dag --checkpoint-stride <stride>`; with a piece,
/// `--piece-tokens <piece>` (with `resume_value`, see the file's head).
fn planned(
    spec: &EngineSpec,
    (max_running, context_pages): (u32, u32),
    stride: Option<u32>,
    piece: Option<u32>,
) -> SchedulerConfig {
    let by_value = piece.is_some()
        && stride.is_some()
        && std::env::var("OM_PIECE_BY_VALUE").map_or(true, |v| v != "0");
    let batch = max_running * PAGE;
    SchedulerConfig {
        prompt_end_states: false,
        piece_tokens: piece,
        resume_value: by_value,
        byte_budget: None,
        page_tokens: PAGE,
        page_count: max_running * context_pages,
        snapshot_count: max_running * (2 + stride.map_or(0, |s| context_pages.div_ceil(s))),
        vocab_size: spec.model.vocab_size,
        has_recurrent: true,
        mode: om_sched::determinism::Mode::Deterministic,
        max_running,
        max_seqs_per_step: max_running,
        token_budget: piece.map_or(batch, |p| batch.max(p + max_running - 1)),
        prefill_chunk: PAGE,
        prefix_cache: stride.is_some(),
        spill_snapshots: false,
        max_waiting: 128,
        prefix_index: if stride.is_some() {
            PrefixIndex::Dag
        } else {
            PrefixIndex::Pages
        },
        checkpoint_stride: Some(match (by_value, stride) {
            (true, _) => 1,
            (false, Some(s)) => s,
            (false, None) => context_pages,
        }),
    }
}

fn open(spec: &EngineSpec, identity: &Identity, sched: SchedulerConfig) -> Driver {
    let cfg = DriveConfig {
        regulator: regulator_policy(Mode::Off, sched.max_running, unit_weights().unwrap()).unwrap(),
        sched,
        ms_per_tick: 1,
        pipeline_depth: 1,
        length_history: om_drive::LengthHistory::Withheld,
        sched_policy: om_drive::SchedPolicy::FcfsLazyLru,
        step_cost: om_drive::StepCost::Reported,
        width_seeds: None,
        activation: None,
    };
    Driver::open(cfg, spec, identity.clone()).unwrap()
}

fn request(id: u64, prompt: Vec<u32>, max_new_tokens: u32) -> Request {
    Request {
        id,
        prompt,
        max_new_tokens,
        sampling: RequestSampling::Greedy,
        stop_tokens: Vec::new(),
        cache_salt: Vec::new(),
        deadline: None,
        lane: Lane::interactive(),
    }
}

/// The spans of a prompt: a system turn, a document and a user turn, of the
/// lengths given.
fn spans(parts: [usize; 3]) -> Vec<Span> {
    let kinds = [SpanKind::System, SpanKind::Document, SpanKind::UserTurn];
    let mut at = 0u32;
    kinds
        .into_iter()
        .zip(parts)
        .map(|(kind, n)| {
            let s = Span {
                kind,
                start: at,
                end: at + n as u32,
            };
            at = s.end;
            s
        })
        .collect()
}

/// Runs to idle; `(ids, prefix hit tokens)` by request, and the most ids a
/// step of two sequences or more read.
fn finish(d: &mut Driver) -> (BTreeMap<u64, (Vec<u32>, u32)>, u32) {
    let mut together = 0;
    while !d.core().is_idle() {
        let r = d.step().unwrap();
        d.check_conservation().unwrap();
        assert!(
            !matches!(r.kind, om_drive::StepKind::NoPlan(_)),
            "work waits and nothing was planned: {r:?}"
        );
        if r.sequences >= 2 {
            together = together.max(r.tokens_in);
        }
    }
    let ended = d
        .take_ended()
        .into_iter()
        .map(|e| match e.outcome {
            Outcome::Completed(c) => (e.request, (c.tokens, c.prefix_hit_tokens)),
            other => panic!("request {}: {other:?}", e.request),
        })
        .collect();
    (ended, together)
}

/// The bytes of every block the driver's cache holds, by block hash.
fn cached_bytes(d: &mut Driver) -> BTreeMap<[u8; 32], Vec<u8>> {
    let blocks: Vec<([u8; 32], PageId)> = d
        .core()
        .cached_blocks()
        .into_iter()
        .map(|b| {
            (
                b.hash,
                PageId {
                    index: b.page.index,
                    generation: b.page.generation,
                },
            )
        })
        .collect();
    blocks
        .into_iter()
        .map(|(hash, page)| (hash, d.engine_mut().read_page(page).unwrap()))
        .collect()
}

/// Part B of the preregistration: three prompts read together in pieces of
/// `OM_PIECE` (512 unless given), then three that reuse their first two
/// spans; each reply and every block equal to the request alone on a fresh
/// driver.
#[test]
#[ignore = "needs a checkpoint and prompts; prints what it judged"]
fn long_pieces_together_and_reused_give_the_reply_alone() {
    let piece: u32 = std::env::var("OM_PIECE").map_or(512, |n| n.parse().unwrap());
    println!();
    let texts = prompts();
    let (spec, identity) = model();
    // The served plan's own fields keep a state at every page edge.
    let served_fields = std::env::var("OM_PIECE_BY_VALUE").is_ok_and(|v| v == "0");
    let sched = planned(
        &spec,
        // The three prompts of a wave together, either way.
        if served_fields {
            (3, SHORT_CONTEXT_PAGES)
        } else {
            (4, CONTEXT_PAGES)
        },
        Some(if served_fields { 1 } else { 8 }),
        Some(piece),
    );
    println!(
        "piece {piece}: resume_value={} checkpoint_stride={:?} states={}",
        sched.resume_value, sched.checkpoint_stride, sched.snapshot_count
    );
    // (request, ids, spans, the reuse it must have).
    let mut wave: Vec<(u64, Vec<u32>, Vec<Span>, u32)> = Vec::new();
    for (i, len) in [1300usize, 2000, 2600].into_iter().enumerate() {
        let shared = len - 100;
        let first = spans([len * 3 / 10, shared - len * 3 / 10, 100]);
        wave.push((i as u64 + 1, texts[i][..len].to_vec(), first, 0));
        let ids: Vec<u32> = texts[i][..shared]
            .iter()
            .chain(&texts[3 + i][..150])
            .copied()
            .collect();
        let second = spans([len * 3 / 10, shared - len * 3 / 10, 150]);
        // The last page edge inside the document span, which both hold.
        let reuse = shared as u32 / PAGE * PAGE;
        wave.push((i as u64 + 4, ids, second, reuse));
    }
    wave.sort_by_key(|w| w.0);

    let mut served = open(&spec, &identity, sched.clone());
    let mut replies = BTreeMap::new();
    for part in wave.chunks(3) {
        for (id, ids, sp, _) in part {
            served
                .submit_typed(request(*id, ids.clone(), NEW), sp.clone())
                .unwrap();
        }
        let (ended, together) = finish(&mut served);
        // The plan's step budget holds one piece and a decode row of every
        // other sequence: prompts take turns, and a piece runs beside rows
        // of the sequences that decode.
        // The second wave resumes at its reuse point: what is left of a
        // prompt there may hold no whole piece (run 52216372110: 448 and 256
        // ids at most), so the line is the first wave's.
        assert!(
            together > piece || part[0].0 > 3,
            "requests {}..: no step read a whole piece beside another sequence ({together} ids at most)",
            part[0].0
        );
        for (id, _, _, reuse) in part {
            let (tokens, hit) = ended[id].clone();
            assert_eq!(hit, *reuse, "request {id}: the reuse point");
            replies.insert(*id, tokens);
        }
        println!(
            "piece {piece}: requests {}.. ran together, {together} ids in one step of several at most",
            part[0].0
        );
    }
    // One driver open at a time: the served pages are read and it is dropped.
    let theirs = cached_bytes(&mut served);
    drop(served);
    let (mut judged, mut pages) = (0, 0);
    for (id, ids, sp, reuse) in wave {
        let mut alone = open(&spec, &identity, sched.clone());
        alone.submit_typed(request(id, ids, NEW), sp).unwrap();
        let (ended, _) = finish(&mut alone);
        let (fresh, fresh_hit) = ended[&id].clone();
        assert_eq!(fresh_hit, 0, "request {id}: nothing to reuse alone");
        assert_eq!(replies[&id], fresh, "request {id}: ids");
        let mine = cached_bytes(&mut alone);
        assert!(
            !mine.is_empty(),
            "request {id}: the fresh cache holds blocks"
        );
        for (hash, bytes) in &mine {
            let other = theirs
                .get(hash)
                .unwrap_or_else(|| panic!("request {id}: a block the served cache lacks"));
            assert!(bytes == other, "request {id}: the page of a block differs");
        }
        println!(
            "piece {piece}: request {id}: reuse {reuse}, {NEW} ids equal, {} pages equal",
            mine.len()
        );
        judged += 1;
        pages += mine.len();
    }
    println!("piece {piece}: PASS, {judged} requests, {pages} pages byte-equal");
}

/// Part W of the preregistration: stream X decodes; when it has 8 tokens a
/// prompt Y of 2,048 ids arrives. One line: what X waited, when Y's first
/// token came, and the bytes MLX held at most beside the parts a plan
/// counts. `OM_PIECE` is 64 (the plan served today), 256 or 512. One arm a
/// process: MLX has one allocator and one high mark.
#[test]
#[ignore = "needs a checkpoint and prompts; prints times and bytes"]
fn the_wait_of_another_stream_and_the_working_memory() {
    let piece: u32 = std::env::var("OM_PIECE").map_or(512, |n| n.parse().unwrap());
    println!();
    let texts = prompts();
    let (spec, identity) = model();
    let sched = planned(
        &spec,
        (2, CONTEXT_PAGES),
        None,
        (piece != PAGE).then_some(piece),
    );
    let mut d = open(&spec, &identity, sched);
    let caps = d.engine_mut().caps();
    let opened = d.engine_mut().memory().unwrap().active_bytes;
    let page_pool_bytes = u64::from(caps.page_count) * caps.page_bytes;
    let snapshot_store_bytes = u64::from(caps.snapshot_count) * caps.snapshot_bytes;
    let plan = PlannedMemory {
        weights_bytes: opened - page_pool_bytes - snapshot_store_bytes,
        page_pool_bytes,
        snapshot_store_bytes,
        // Two sequences, each its last two states and one a step ahead.
        states_outside_pool_bytes: 2 * 3 * caps.snapshot_bytes,
        working_reserve_bytes: 1 << 30,
    };
    d.submit(request(1, texts[0][..64].to_vec(), 96)).unwrap();
    // Times of each stream's tokens, in ns; Y's arrival is `arrived`.
    let (mut x, mut y) = (Vec::new(), Vec::new());
    let start = Instant::now();
    let mut arrived = None;
    let mut peak = 0;
    while !d.core().is_idle() {
        d.step().unwrap();
        let at = start.elapsed().as_nanos();
        for (id, _) in d.take_produced() {
            if id == 1 { &mut x } else { &mut y }.push(at);
        }
        peak = peak.max(d.engine_mut().memory().unwrap().peak_active_bytes);
        if arrived.is_none() && x.len() >= 8 {
            d.submit(request(2, texts[1][..2048].to_vec(), NEW))
                .unwrap();
            arrived = Some(start.elapsed().as_nanos());
        }
    }
    let arrived = arrived.expect("Y arrived");
    assert_eq!((x.len(), y.len()), (96, NEW as usize));
    let ms = |ns: u128| ns as f64 / 1e6;
    // X's waits between two tokens from the last before Y arrived to the
    // first after Y's first token.
    let waits: Vec<f64> = x
        .windows(2)
        .filter(|w| w[1] > arrived && w[0] < y[0])
        .map(|w| ms(w[1] - w[0]))
        .collect();
    let longest = waits.iter().copied().fold(0.0, f64::max);
    let mut alone: Vec<f64> = x
        .windows(2)
        .filter(|w| w[1] <= arrived)
        .map(|w| ms(w[1] - w[0]))
        .collect();
    alone.sort_by(f64::total_cmp);
    let ended = d.take_ended();
    let tokens = |id: u64| match &ended.iter().find(|e| e.request == id).unwrap().outcome {
        Outcome::Completed(c) => c.tokens.clone(),
        other => panic!("request {id}: {other:?}"),
    };
    let need = plan.need(peak);
    println!(
        "{{\"piece\": {piece}, \"x_longest_wait_ms\": {longest:.1}, \"x_tokens_while_y_read\": {}, \
         \"x_step_alone_median_ms\": {:.1}, \"y_first_ms\": {:.1}, \"y_last_ms\": {:.1}, \
         \"x_last_ms\": {:.1}, \"opened_bytes\": {opened}, \"peak_active_bytes\": {peak}, \
         \"need_bytes\": {need}, \"within_reserve\": {}, \"x\": {:?}, \"y\": {:?}}}",
        waits.len(),
        alone[alone.len() / 2],
        ms(y[0] - arrived),
        ms(y[y.len() - 1] - arrived),
        ms(x[x.len() - 1] - arrived),
        !plan.passes_reserve(need),
        tokens(1),
        tokens(2),
    );
}
