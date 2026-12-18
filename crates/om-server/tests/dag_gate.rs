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
//! Provenance: written in this repository (2026-12-16, packet DAG-2b).

use om_drive::{regulator_policy, unit_weights, DriveConfig, Driver, Outcome};
use om_engine_sys::engine::PageId;
use om_ir::regulator::Mode;
use om_ir::text::{Span, SpanKind};
use om_sched::types::{Request, RequestSampling, SchedulerConfig};
use om_server::backend::PrefixChoice;
use om_server::mlx::{attach_checkpoint, plan, Attached, MlxConfig};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const CASES: &str = "evidence/m1/mlx3/cases-mlx3.txt";
const CASES_SHA256: &str = "ca8c13dfc811e56450ef5043e36aaaf6daceb88e76204c7a62a786d7b9ceb864";
const NEW: u32 = 16;
const CONTEXT: u32 = 1088;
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
    }
}

fn open(attached: &Attached, sched: &SchedulerConfig) -> Driver {
    let cfg = DriveConfig {
        regulator: regulator_policy(Mode::Off, sched.max_running, unit_weights().unwrap()).unwrap(),
        sched: sched.clone(),
        ms_per_tick: 1,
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
    let sched = plan(
        &attached.spec.model.facts(),
        &attached.facts,
        attached.weights_bytes,
        Some(8 << 30),
        &cfg,
    )
    .unwrap();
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

#[test]
fn at_8bit_a_reply_with_reused_state_is_the_reply_from_nothing() {
    gate("OM_MLX_MODEL_8BIT");
}

#[test]
fn at_4bit_a_reply_with_reused_state_is_the_reply_from_nothing() {
    gate("OM_MLX_MODEL_4BIT");
}
