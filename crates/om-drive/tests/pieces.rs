//! Packet PIECE-SERVE (ONE_MIND.md §8.4.76): prompts read in pieces longer
//! than a page (`SchedulerConfig::piece_tokens`), through the driver, on the
//! reference executor and the recurrent fixture. What PIECE-PARITY left
//! uncovered, in small: several sequences reading long pieces in one step,
//! and reuse of what another request's pieces wrote. Judged as G-DAG-1
//! judges: a reply served beside others, or with reuse, equals the same
//! request alone on a fresh driver under the same plan, and every block the
//! fresh cache holds is byte-equal to the served cache's page under the same
//! hash. The bits on real weights are PR-MLX-3's to judge, on Metal.
//!
//! The plan: the typed index, a state wherever a piece ends, and states
//! given up by what resumes from them (packet MEM-8), so a few slots serve
//! it. No server plan turns that last on: `om-server --piece-tokens` under
//! the typed index asks a state at every page edge instead.
//!
//! Provenance: written in this repository (2026-12-28, packet PIECE-SERVE).

mod common;
use common::*;
use om_drive::{verify_run, Driver, Outcome};
use om_engine_sys::engine::PageId;
use om_ir::text::{Span, SpanKind};
use om_regulator::ir::regulator::Mode;
use om_sched::PrefixIndex;
use std::collections::BTreeMap;

/// Ids a page of the fixture.
const PAGE: u32 = 4;
/// Ids a piece: four pages.
const PIECE: u32 = 16;

type Typed = (Vec<u32>, Vec<Span>);

fn open(f: &Fixture, piece: Option<u32>) -> Driver {
    let shape = Shape {
        pages: 96,
        // A piece of each of the three sequences in one step.
        token_budget: 3 * PIECE,
        ..Shape::small()
    };
    let mut cfg = drive_config(f, shape, Mode::Shadow);
    cfg.sched.prefix_index = PrefixIndex::Dag;
    cfg.sched.piece_tokens = piece;
    cfg.sched.resume_value = true;
    Driver::open(cfg, &f.spec, f.identity.clone()).unwrap()
}

fn typed(parts: &[(SpanKind, Vec<u32>)]) -> Typed {
    let (mut ids, mut spans) = (Vec::new(), Vec::new());
    for (kind, part) in parts {
        let start = ids.len() as u32;
        ids.extend_from_slice(part);
        spans.push(Span {
            kind: *kind,
            start,
            end: ids.len() as u32,
        });
    }
    (ids, spans)
}

/// Runs to idle; `(tokens, prefix hit tokens)` of every request that ended.
fn finish(d: &mut Driver) -> BTreeMap<u64, (Vec<u32>, u32)> {
    run_checked(d).unwrap();
    d.take_ended()
        .into_iter()
        .map(|e| match e.outcome {
            Outcome::Completed(c) => (e.request, (c.tokens, c.prefix_hit_tokens)),
            other => panic!("request {} did not complete: {other:?}", e.request),
        })
        .collect()
}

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

/// Every block the fresh cache holds is byte-equal to the served cache's
/// page under the same hash; `blocks` is how many the fresh cache must hold.
fn same_pages(alone: &mut Driver, served: &mut Driver, blocks: usize, label: &str) {
    let (mine, theirs) = (cached(alone), cached(served));
    assert_eq!(mine.len(), blocks, "{label}: blocks the fresh cache holds");
    for (hash, page) in &mine {
        let other = theirs
            .get(hash)
            .unwrap_or_else(|| panic!("{label}: a block the served cache lacks"));
        assert!(
            alone.engine_mut().read_page(*page).unwrap()
                == served.engine_mut().read_page(*other).unwrap(),
            "{label}: the page of a block differs"
        );
    }
}

/// Where the pieces of a prompt end: every multiple of the piece, and the
/// last page edge inside every span.
fn cuts(spans: &[Span]) -> Vec<u32> {
    let len = spans.last().map_or(0, |s| s.end);
    let mut v: Vec<u32> = (1..=len / PIECE).map(|k| k * PIECE).collect();
    v.extend(spans.iter().map(|s| s.end / PAGE * PAGE).filter(|e| *e > 0));
    v.sort_unstable();
    v.dedup();
    v
}

/// Three prompts of 70 to 78 ids read together, four and a half pieces each:
/// every reply equals the reply alone, and every block of the prompt is
/// byte-equal. Then three more that share the first two spans reuse them to
/// the last cut inside, read their rest in pieces beside each other, and
/// again equal the reply alone.
#[test]
fn several_sequences_read_long_pieces_together_and_reuse_them() {
    let f = Fixture::new(true);
    let shared = vec![
        (SpanKind::System, prompt(3, 10)),
        (SpanKind::Document, prompt(7, 39)),
    ];
    let with_user = |id: u64| {
        let mut parts = shared.clone();
        parts.push((
            SpanKind::UserTurn,
            prompt(17 + id as u32, 21 + 4 * (id as u32 % 3)),
        ));
        typed(&parts)
    };
    let mut served = open(&f, Some(PIECE));
    let mut replies = BTreeMap::new();
    // The shared spans end at 49: the cuts are 8 (the system span's last
    // page edge), 16, 32 and 48, and the reuse is 48.
    for (first, want_hit) in [(1u64, 0u32), (4, 48)] {
        let wave: Vec<(u64, Typed)> = (first..first + 3).map(|id| (id, with_user(id))).collect();
        for (id, (ids, spans)) in &wave {
            served
                .submit_typed(request(*id, ids.clone(), 6), spans.clone())
                .unwrap();
        }
        let (mut widest, mut longest) = (0, 0);
        while !served.core().is_idle() {
            let r = served.step().unwrap();
            served.check_conservation().unwrap();
            assert!(
                !matches!(r.kind, om_drive::StepKind::NoPlan(_)),
                "work waits and nothing was planned: {r:?}"
            );
            widest = widest.max(r.sequences);
            if r.sequences == 3 {
                longest = longest.max(r.tokens_in);
            }
        }
        assert_eq!(widest, 3, "requests {first}.. ran together");
        // The first wave reads three whole pieces in one step; the second
        // resumes at 48 and reads what is left of each prompt together.
        assert!(
            longest > PIECE + 2,
            "requests {first}..: no step read long pieces of several sequences ({longest} ids at most)"
        );
        let ended = finish(&mut served);
        for (id, p) in wave {
            let (tokens, hit) = ended[&id].clone();
            assert_eq!(hit, want_hit, "request {id}");
            replies.insert(id, (p, tokens));
        }
    }
    for (id, ((ids, spans), tokens)) in replies {
        let mut alone = open(&f, Some(PIECE));
        alone
            .submit_typed(request(id, ids.clone(), 6), spans.clone())
            .unwrap();
        let (fresh, fresh_hit) = finish(&mut alone)[&id].clone();
        assert_eq!(fresh_hit, 0, "request {id}");
        assert_eq!(
            tokens, fresh,
            "request {id}: the reply served beside others"
        );
        // The cache holds the pages of whole pieces: up to the last cut.
        let last = *cuts(&spans).last().unwrap();
        same_pages(
            &mut alone,
            &mut served,
            (last / PAGE) as usize,
            &format!("request {id}"),
        );
    }
}

/// A prompt that parts from an earlier one inside a span resumes at the last
/// cut both share, a piece end and not the page edge before the parting, and
/// replies as it does alone.
#[test]
fn a_prompt_parting_inside_a_span_resumes_at_the_last_shared_cut() {
    let f = Fixture::new(true);
    let doc = prompt(7, 60);
    let mut other = doc.clone();
    for t in &mut other[41..] {
        *t = (*t + 1) % 260;
    }
    let first = typed(&[
        (SpanKind::Document, doc),
        (SpanKind::UserTurn, prompt(11, 5)),
    ]);
    let second = typed(&[
        (SpanKind::Document, other),
        (SpanKind::UserTurn, prompt(11, 5)),
    ]);
    let mut served = open(&f, Some(PIECE));
    served
        .submit_typed(request(1, first.0, 6), first.1)
        .unwrap();
    finish(&mut served);
    served
        .submit_typed(request(2, second.0.clone(), 6), second.1.clone())
        .unwrap();
    let (with_reuse, hit) = finish(&mut served)[&2].clone();
    // 41 ids are shared: the page edge before is 40, the cut before is 32.
    assert_eq!(hit, 32);

    let mut alone = open(&f, Some(PIECE));
    alone
        .submit_typed(request(2, second.0, 6), second.1.clone())
        .unwrap();
    let (fresh, fresh_hit) = finish(&mut alone)[&2].clone();
    assert_eq!(fresh_hit, 0);
    assert_eq!(with_reuse, fresh, "the reply with reuse");
    let last = *cuts(&second.1).last().unwrap();
    same_pages(&mut alone, &mut served, (last / PAGE) as usize, "request 2");
}

/// Owner's check, 2026-12-28: a run read in pieces is replayed from its
/// record alone, at each piece length. The record holds the piece (the
/// scheduler's Open), so the replay cuts every prompt where the run did:
/// every plan is built again and run on a fresh engine, and one plan or page
/// that differed would refuse. Two lengths, one twice the other, as 256 and
/// 512 are; the cuts they give are not the same, so one length's replay is
/// not the other's by accident.
#[test]
fn a_run_read_in_pieces_is_replayed_from_its_record_at_each_length() {
    let f = Fixture::new(true);
    let shared = vec![
        (SpanKind::System, prompt(3, 10)),
        (SpanKind::Document, prompt(7, 39)),
    ];
    let mut read = BTreeMap::new();
    for piece in [PIECE / 2, PIECE] {
        let mut d = open(&f, Some(piece));
        let (mut steps, mut lengths) = (0usize, Vec::new());
        // Two waves, so the second resumes at a cut the first wrote.
        for first in [1u64, 4] {
            for id in first..first + 3 {
                let mut parts = shared.clone();
                parts.push((
                    SpanKind::UserTurn,
                    prompt(17 + id as u32, 21 + 4 * (id as u32 % 3)),
                ));
                let (ids, spans) = typed(&parts);
                d.submit_typed(request(id, ids, 6), spans).unwrap();
            }
            while !d.core().is_idle() {
                let r = d.step().unwrap();
                d.check_conservation().unwrap();
                steps += 1;
                lengths.push((r.sequences, r.tokens_in));
            }
            let ended = finish(&mut d);
            assert_eq!(ended.len(), 3, "piece {piece}, requests {first}..");
            let hits: Vec<u32> = ended.values().map(|(_, hit)| *hit).collect();
            assert_eq!(
                hits.iter().all(|h| *h > 0),
                first == 4,
                "piece {piece}: {hits:?}"
            );
        }
        let dir = Dir::new(&format!("pieces-replay-{piece}"));
        let record = d.finish(&dir.file("run")).unwrap();
        let v = verify_run(&record.dir, record.digest, &f.spec, None).unwrap();
        assert_eq!(v.plans_rerun, steps, "piece {piece}");
        assert_eq!(v.plans_failed_as_logged, 0, "piece {piece}");
        let logs = read_logs(&record);
        let om_sched::InputEvent::Open { config, .. } = &logs.inputs.receipts()[0].body().event
        else {
            panic!("piece {piece}: the record does not open with the plan");
        };
        assert_eq!(
            config.piece_tokens,
            Some(piece),
            "the record names its piece"
        );
        read.insert(piece, lengths);
    }
    assert_ne!(
        read[&(PIECE / 2)],
        read[&PIECE],
        "the two lengths cut the prompts alike"
    );
}
