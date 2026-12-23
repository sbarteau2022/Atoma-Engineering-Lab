//! Gate G-DAG-1 (ONE_MIND.md §3.5.2), on real weights (`mlx` feature): a
//! reply served with state that another request's prefill wrote equals the
//! same request computed from nothing, byte for byte.
//!
//! `OM_MLX_MODEL_8BIT` and `OM_MLX_MODEL_4BIT` name the two Qwen3.5-0.8B
//! folders of R-030. With a variable unset its test prints `not run` and
//! checks nothing.
//!
//! For every PR-MLX-3 case (`evidence/m1/mlx3/cases-mlx3.txt`, digest pinned)
//! long enough to hold a page before its last id, and for each way the reused
//! part can end, two drivers run on the scheduler the server would plan under
//! `--prefix dag --checkpoint-stride 1`:
//!
//! - **served**: request A, whose first span is the case's first `a` ids and
//!   whose second is another text, runs to its end; then request B, the same
//!   first span followed by the rest of the case, reuses what A's prefill
//!   wrote. B must reuse exactly the first span's last page edge.
//! - **fresh**: B alone on a new driver, reusing nothing.
//!
//! Judged: B's 16 greedy ids, and every byte of every K/V page the fresh
//! driver's cache holds for B (prompt and decoded pages), against the page the
//! served driver's cache holds under the same block hash; for blocks before
//! the reuse point that is A's page, the one B read. Attention layers follow
//! the recurrent ones, so a recurrent state that differed at the reuse point
//! would show in every K/V page after it. Logits are not on the served path;
//! a step's logits are a function of the pages and state it reads.
//!
//! Ways the reuse ends: after a span of each kind the chat template writes
//! (system, user turn, assistant turn, tool result), at a page edge that is
//! the span's end; and once at a page edge inside a system span that ends 20
//! ids later; and once where A's system span parts from B's 9 ids past a page
//! edge inside it (B's span runs to its last id but one), where the reuse is
//! that page edge. A case whose ids do not reach past one page is listed with
//! `no page to reuse` and decides nothing.
//!
//! **Live sequences and strides** (packet B1-DAG, review N2 of DAG-2b: the
//! gate above covers stride 1 and one live sequence). For each checkpoint
//! stride of 1, 2 and 4 pages (a model with no recurrent layer takes no stride
//! and runs once), on a plan for [`LIVE`] running sequences: request A runs
//! alone as above (first span: the case's ids to the deepest page edge before
//! its last id); then four requests run together on the same driver:
//! - **B**, the case, with A's first span;
//! - **B2**, A's first span parting from the case 9 ids past the page edge
//!   before the deepest one (a shared start inside a span; with one page
//!   before the deepest edge, B2 reuses nothing);
//! - **B3**, A's first span and another user turn;
//! - **C**, an unrelated text that shares less than a page with anything.
//!
//! Judged as above, each against the request alone on a fresh driver: the
//! reuse point (the page-edge reuse rounded down to a multiple of the stride
//! in pages, where the checkpoints are), 16 greedy ids, and every page of the
//! fresh cache byte-equal to the served cache's page under the same hash. The
//! served pages are read to host memory and that driver dropped before the
//! fresh ones open, so one driver of this part is open at a time, and the two
//! checkpoints' runs of this part take turns ([`ONE_WIDE`]). The steps that
//! ran with 4, 3 and 2 sequences are counted; one step of 4 is required. C
//! reuses nothing: if C alone differs, the cause is the batch, not reuse.
//!
//! Provenance: written in this repository (2026-12-16, packet DAG-2b; live
//! sequences and strides 2026-12-18, packet B1-DAG).

#[path = "common/device.rs"]
mod device;

use om_drive::{regulator_policy, unit_weights, DriveConfig, Driver, Outcome};
use om_engine_sys::engine::PageId;
use om_ir::text::{Span, SpanKind};
use om_regulator::ir::regulator::Mode;
use om_sched::types::{Request, RequestSampling, SchedulerConfig};
use om_server::backend::PrefixChoice;
use om_server::mlx::{attach_checkpoint, plan_sourced, Attached, MlxConfig};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const CASES: &str = "evidence/m1/mlx3/cases-mlx3.txt";
const CASES_SHA256: &str = "ca8c13dfc811e56450ef5043e36aaaf6daceb88e76204c7a62a786d7b9ceb864";
const NEW: u32 = 16;
/// Positions one request may take: the longest case (1,024 ids) and its 16
/// new ids fit. The live part plans [`LIVE`] sequences under it at stride 1.
const CONTEXT: u32 = 1088;
/// Sequences running at once in the live part (packet B1-DAG).
const LIVE: u32 = 4;
/// The live parts of the 8-bit and the 4-bit test take turns: a plan for
/// [`LIVE`] sequences at stride 1 holds, for each, a recurrent state per page
/// of [`CONTEXT`] and two more.
static ONE_WIDE: Mutex<()> = Mutex::new(());
/// Ids of request A's second span: the start of a committed text no case
/// starts with.
const OTHER: &str = "evidence/m1/mlx3/held-out/held-c.u32";

fn repo(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

/// `(name, ids)` of every case, from the pinned file.
fn cases() -> Vec<(String, Vec<u32>)> {
    let raw = std::fs::read(repo(CASES)).unwrap();
    use sha2::Digest;
    let digest = sha2::Sha256::digest(&raw);
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(hex, CASES_SHA256, "{CASES} is not the pinned file");
    let text = String::from_utf8(raw).unwrap();
    let mut out = Vec::new();
    let mut name = None;
    for line in text.lines() {
        if let Some(n) = line.strip_prefix("case ") {
            name = Some(n.to_string());
        } else if let Some(rest) = line.strip_prefix("ids ") {
            let mut it = rest.split(' ').map(|v| v.parse::<u32>().unwrap());
            let n = it.next().unwrap() as usize;
            let ids: Vec<u32> = it.collect();
            assert_eq!(ids.len(), n);
            out.push((name.take().unwrap(), ids));
        }
    }
    assert_eq!(out.len(), 13, "PR-MLX-3 has 13 cases");
    out
}

fn other(n: usize) -> Vec<u32> {
    let raw = std::fs::read(repo(OTHER)).unwrap();
    raw.as_chunks::<4>().0[..n]
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

fn spans(parts: &[(SpanKind, usize)]) -> Vec<Span> {
    let mut at = 0u32;
    parts
        .iter()
        .map(|&(kind, n)| {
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

fn request(id: u64, prompt: Vec<u32>) -> Request {
    Request {
        id,
        prompt,
        max_new_tokens: NEW,
        sampling: RequestSampling::Greedy,
        stop_tokens: Vec::new(),
        cache_salt: Vec::new(),
        deadline: None,
        lane: om_sched::types::Lane::interactive(),
    }
}

fn open(attached: &Attached, sched: &SchedulerConfig) -> Driver {
    let cfg = DriveConfig {
        regulator: regulator_policy(Mode::Off, sched.max_running, unit_weights().unwrap()).unwrap(),
        sched: sched.clone(),
        ms_per_tick: 1,
        pipeline_depth: 1,
        length_history: om_drive::LengthHistory::Withheld,
        sched_policy: om_drive::SchedPolicy::FcfsLazyLru,
        step_cost: om_drive::StepCost::Reported,
        width_seeds: None,
        activation: None,
    };
    Driver::open(cfg, &attached.spec, attached.identity.clone()).unwrap()
}

/// Runs to idle; `(ids, prefix hit tokens)` of request `id`.
fn finish(d: &mut Driver, id: u64) -> (Vec<u32>, u32) {
    while !d.core().is_idle() {
        let r = d.step().unwrap();
        d.check_conservation().unwrap();
        assert!(
            !matches!(r.kind, om_drive::StepKind::NoPlan(_)),
            "work waits and nothing was planned: {r:?}"
        );
    }
    let ended = d.take_ended();
    let e = ended.iter().find(|e| e.request == id).unwrap();
    match &e.outcome {
        Outcome::Completed(c) => (c.tokens.clone(), c.prefix_hit_tokens),
        other => panic!("request {id}: {other:?}"),
    }
}

/// Block hash to page, for every block the driver's cache holds.
fn cached(d: &Driver) -> BTreeMap<[u8; 32], PageId> {
    d.core()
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
        .collect()
}

/// One way the reuse ends: the first span's kind, its length, and the page
/// edge the reuse must reach.
struct Way {
    label: String,
    kind: SpanKind,
    first: usize,
    reuse: usize,
    /// Where A's first span stops matching B's, when it does: A carries
    /// other ids from there to the span's end, so only the shared start of
    /// the span is reusable, cut at the chunk edge before it.
    parts_at: Option<usize>,
}

/// `page`: the attached page size (`MlxFacts::page_tokens`, packet B1-FACTS).
fn ways(len: usize, page: usize) -> Vec<Way> {
    // The deepest page edge that leaves at least one id of the case after it.
    let edge = (len - 1) / page * page;
    if edge == 0 {
        return Vec::new();
    }
    let mut v: Vec<Way> = [
        SpanKind::System,
        SpanKind::UserTurn,
        SpanKind::AssistantTurn,
        SpanKind::ToolResult,
    ]
    .into_iter()
    .map(|kind| Way {
        label: format!("after {}", kind.name()),
        kind,
        first: edge,
        reuse: edge,
        parts_at: None,
    })
    .collect();
    // Inside a span: the page edge before the span's end. The span ends 20
    // ids past the last edge that still leaves the case an id after it.
    let inner = (len - 21) / page * page;
    if len > 21 && inner > 0 {
        v.push(Way {
            label: "inside system".into(),
            kind: SpanKind::System,
            first: inner + 20,
            reuse: inner,
            parts_at: None,
        });
    }
    // Parting inside a span (owner 2026-12-17: reuse must not need the same
    // question asked the same way). Both first spans run to the case's last id
    // but one; A's parts from B's 9 ids past a page edge. On the recurrent
    // model the chunk is one page, so the reuse is that page edge.
    if len > 12 {
        let part = (len - 12) / page * page;
        if part > 0 {
            v.push(Way {
                label: "parting inside system".into(),
                kind: SpanKind::System,
                first: len - 1,
                reuse: part,
                parts_at: Some(part + 9),
            });
        }
    }
    v
}

fn gate(variable: &str) {
    let Some(dir) = std::env::var_os(variable).map(PathBuf::from) else {
        println!("not run ({variable} unset)");
        return;
    };
    let attached = attach_checkpoint(&dir).unwrap();
    let cfg = MlxConfig {
        context_tokens: CONTEXT,
        max_running: Some(2),
        prefix: PrefixChoice::Dag,
        checkpoint_stride: Some(1),
        ..MlxConfig::default()
    };
    let sched = plan_sourced(
        &attached.spec.model.facts(),
        &attached.facts,
        attached.weights_bytes,
        Some(&device::stated(8 << 30)),
        &cfg,
    )
    .unwrap()
    .sched;
    let tail = other(8);
    let (mut judged, mut pages) = (0, 0);
    for (name, ids) in cases() {
        let w = ways(ids.len(), sched.page_tokens as usize);
        if w.is_empty() {
            println!("{variable} {name}: no page to reuse (ids={})", ids.len());
            continue;
        }
        for way in w {
            let rest = ids.len() - way.first;
            let a_first: Vec<u32> = match way.parts_at {
                None => ids[..way.first].to_vec(),
                Some(d) => {
                    let filler = other(way.first - d);
                    assert_ne!(filler[0], ids[d], "{name}: the filler must part at {d}");
                    ids[..d].iter().chain(&filler).copied().collect()
                }
            };
            let a_prompt: Vec<u32> = a_first.iter().chain(&tail).copied().collect();
            let a_spans = spans(&[(way.kind, way.first), (SpanKind::UserTurn, tail.len())]);
            let b_spans = spans(&[(way.kind, way.first), (SpanKind::UserTurn, rest)]);

            let mut served = open(&attached, &sched);
            served.submit_typed(request(1, a_prompt), a_spans).unwrap();
            let (_, a_hit) = finish(&mut served, 1);
            served
                .submit_typed(request(2, ids.clone()), b_spans.clone())
                .unwrap();
            let (with_reuse, hit) = finish(&mut served, 2);

            let mut fresh = open(&attached, &sched);
            fresh
                .submit_typed(request(2, ids.clone()), b_spans)
                .unwrap();
            let (alone, fresh_hit) = finish(&mut fresh, 2);

            let at = format!("{variable} {name} {}", way.label);
            assert_eq!((a_hit, fresh_hit), (0, 0), "{at}: nothing to reuse there");
            assert_eq!(hit as usize, way.reuse, "{at}: the reuse point");
            assert_eq!(with_reuse, alone, "{at}: ids");
            let (mine, theirs) = (cached(&fresh), cached(&served));
            let mut compared = 0;
            for (hash, page) in &mine {
                let other = theirs
                    .get(hash)
                    .unwrap_or_else(|| panic!("{at}: a block of B the served cache lacks"));
                assert!(
                    fresh.engine_mut().read_page(*page).unwrap()
                        == served.engine_mut().read_page(*other).unwrap(),
                    "{at}: the page of a block differs"
                );
                compared += 1;
            }
            // Every full page of the prompt and of the decoded ids but the
            // last, which is never fed back (as on the reference engine,
            // `om-drive/tests/dag.rs`).
            let fed = ids.len() + NEW as usize - 1;
            assert_eq!(
                compared,
                fed / sched.page_tokens as usize,
                "{at}: pages compared"
            );
            println!("{at}: reuse {hit}, {NEW} ids equal, {compared} pages equal");
            judged += 1;
            pages += compared;
        }
    }
    println!("{variable}: G-DAG-1 PASS, {judged} reuses, {pages} pages byte-equal");
}

/// The reuse a lookup can give at `edge` (a page edge) when a checkpoint is
/// kept every `stride` pages of `page` ids: the deepest multiple of the
/// stride at or below.
fn at_checkpoint(edge: usize, stride: Option<u32>, page: usize) -> usize {
    match stride {
        Some(s) => {
            let every = s as usize * page;
            edge / every * every
        }
        None => edge,
    }
}

/// Ids shared from the start.
fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Runs to idle, counting the steps by how many sequences they ran;
/// `(ids, prefix hit tokens)` of every request that ended.
fn finish_all(d: &mut Driver, widths: &mut BTreeMap<u32, u32>) -> BTreeMap<u64, (Vec<u32>, u32)> {
    while !d.core().is_idle() {
        let r = d.step().unwrap();
        d.check_conservation().unwrap();
        assert!(
            !matches!(r.kind, om_drive::StepKind::NoPlan(_)),
            "work waits and nothing was planned: {r:?}"
        );
        if r.sequences > 0 {
            *widths.entry(r.sequences).or_default() += 1;
        }
    }
    d.take_ended()
        .into_iter()
        .map(|e| match e.outcome {
            Outcome::Completed(c) => (e.request, (c.tokens, c.prefix_hit_tokens)),
            other => panic!("request {}: {other:?}", e.request),
        })
        .collect()
}

/// One request of the live batch: its spans, and the reuse it must get.
struct Live {
    label: &'static str,
    id: u64,
    prompt: Vec<u32>,
    spans: Vec<Span>,
    reuse: usize,
}

fn gate_live(variable: &str) {
    let Some(dir) = std::env::var_os(variable).map(PathBuf::from) else {
        println!("not run ({variable} unset)");
        return;
    };
    let _turn = ONE_WIDE.lock().unwrap_or_else(|e| e.into_inner());
    let attached = attach_checkpoint(&dir).unwrap();
    let facts = attached.spec.model.facts();
    let strides: Vec<Option<u32>> = if facts.has_recurrent() {
        vec![Some(1), Some(2), Some(4)]
    } else {
        vec![None]
    };
    let tail = other(8);
    let tail_b3 = other(16)[8..].to_vec();
    let (mut judged, mut pages) = (0, 0);
    let mut widths: BTreeMap<u32, u32> = BTreeMap::new();
    for stride in strides {
        let cfg = MlxConfig {
            context_tokens: CONTEXT,
            max_running: Some(LIVE),
            prefix: PrefixChoice::Dag,
            checkpoint_stride: stride,
            ..MlxConfig::default()
        };
        let sched = plan_sourced(
            &facts,
            &attached.facts,
            attached.weights_bytes,
            Some(&device::stated(8 << 30)),
            &cfg,
        )
        .unwrap()
        .sched;
        // The attached page size (`MlxFacts::page_tokens`, packet B1-FACTS).
        let page = sched.page_tokens as usize;
        for (name, ids) in cases() {
            let len = ids.len();
            let first = (len - 1) / page * page;
            if first == 0 {
                println!("{variable} {name} stride={stride:?}: no page to reuse (ids={len})");
                continue;
            }
            let at = |what: &str| format!("{variable} {name} stride={stride:?} {what}");
            let rest = len - first;
            // B2 parts from the case 9 ids past the page edge before `first`.
            let part = first - page + 9;
            let filler = other(first - part);
            assert_ne!(filler[0], ids[part], "{}: the filler must part", at("B2"));
            let b2: Vec<u32> = ids[..part]
                .iter()
                .chain(&filler)
                .chain(&ids[first..])
                .copied()
                .collect();
            let b3: Vec<u32> = ids[..first].iter().chain(&tail_b3).copied().collect();
            let c: Vec<u32> = other(len.min(512)).into_iter().rev().collect();
            for (what, text) in [("C and the case", &ids), ("C and B2", &b2)] {
                assert!(lcp(&c, text) < page, "{}: shares a page", at(what));
            }
            let batch = [
                Live {
                    label: "B",
                    id: 2,
                    prompt: ids.clone(),
                    spans: spans(&[(SpanKind::System, first), (SpanKind::UserTurn, rest)]),
                    reuse: at_checkpoint(first, stride, page),
                },
                Live {
                    label: "B2",
                    id: 3,
                    prompt: b2,
                    spans: spans(&[(SpanKind::System, first), (SpanKind::UserTurn, rest)]),
                    reuse: at_checkpoint(first - page, stride, page),
                },
                Live {
                    label: "B3",
                    id: 4,
                    prompt: b3,
                    spans: spans(&[
                        (SpanKind::System, first),
                        (SpanKind::UserTurn, tail_b3.len()),
                    ]),
                    reuse: at_checkpoint(first, stride, page),
                },
                Live {
                    label: "C",
                    id: 5,
                    spans: spans(&[(SpanKind::System, c.len())]),
                    prompt: c,
                    reuse: 0,
                },
            ];

            let served_pages = {
                let mut served = open(&attached, &sched);
                let a_prompt: Vec<u32> = ids[..first].iter().chain(&tail).copied().collect();
                let a_spans = spans(&[(SpanKind::System, first), (SpanKind::UserTurn, tail.len())]);
                served.submit_typed(request(1, a_prompt), a_spans).unwrap();
                let (_, a_hit) = finish(&mut served, 1);
                assert_eq!(a_hit, 0, "{}: nothing to reuse", at("A"));
                for r in &batch {
                    served
                        .submit_typed(request(r.id, r.prompt.clone()), r.spans.clone())
                        .unwrap();
                }
                let mut w = BTreeMap::new();
                let ended = finish_all(&mut served, &mut w);
                assert!(
                    w.contains_key(&LIVE),
                    "{}: no step ran {LIVE} sequences ({w:?})",
                    at("batch")
                );
                for (k, v) in w {
                    *widths.entry(k).or_default() += v;
                }
                let bytes: BTreeMap<[u8; 32], Vec<u8>> = cached(&served)
                    .into_iter()
                    .map(|(h, p)| (h, served.engine_mut().read_page(p).unwrap()))
                    .collect();
                (ended, bytes)
            };
            let (ended, theirs) = served_pages;
            for r in &batch {
                let who = at(r.label);
                let (with_reuse, hit) = ended
                    .get(&r.id)
                    .unwrap_or_else(|| panic!("{who}: did not end"));
                let mut fresh = open(&attached, &sched);
                fresh
                    .submit_typed(request(r.id, r.prompt.clone()), r.spans.clone())
                    .unwrap();
                let (alone, fresh_hit) = finish(&mut fresh, r.id);
                assert_eq!(fresh_hit, 0, "{who}: nothing to reuse alone");
                assert_eq!(*hit as usize, r.reuse, "{who}: the reuse point");
                assert_eq!(*with_reuse, alone, "{who}: ids");
                let mut compared = 0;
                for (hash, p) in cached(&fresh) {
                    let other = theirs
                        .get(&hash)
                        .unwrap_or_else(|| panic!("{who}: a block the served cache lacks"));
                    assert!(
                        fresh.engine_mut().read_page(p).unwrap() == *other,
                        "{who}: the page of a block differs"
                    );
                    compared += 1;
                }
                let fed = r.prompt.len() + NEW as usize - 1;
                assert_eq!(compared, fed / page, "{who}: pages compared");
                println!("{who}: reuse {hit}, {NEW} ids equal, {compared} pages equal");
                judged += 1;
                pages += compared;
            }
        }
    }
    println!(
        "{variable}: G-DAG-1 live sequences and strides PASS, {judged} requests, {pages} pages byte-equal, steps by sequences run {widths:?}"
    );
}

#[test]
fn at_8bit_a_reply_with_reused_state_is_the_reply_from_nothing() {
    gate("OM_MLX_MODEL_8BIT");
}

#[test]
fn at_4bit_a_reply_with_reused_state_is_the_reply_from_nothing() {
    gate("OM_MLX_MODEL_4BIT");
}

#[test]
fn at_8bit_live_sequences_and_strides_reuse_exactly() {
    gate_live("OM_MLX_MODEL_8BIT");
}

#[test]
fn at_4bit_live_sequences_and_strides_reuse_exactly() {
    gate_live("OM_MLX_MODEL_4BIT");
}
