//! Packet DAG-2b (ONE_MIND.md §3.5.2): typed submits through the driver, on
//! the reference executor. G-DAG-1 in small: a request served with state that
//! an earlier request's prefill wrote gets the same tokens as the same request
//! run alone on a fresh driver, for a reuse that ends after each span kind,
//! on the dense and the recurrent fixture. The gate itself (logits and ids of
//! PR-MLX-3's cases at 8 and 4 bits) runs on the M1.
//!
//! Provenance: written in this repository (2026-12-16, packet DAG-2b).

mod common;
use common::*;
use om_drive::{DriveError, Driver, Outcome};
use om_engine_sys::engine::PageId;
use om_ir::text::{Span, SpanKind};
use om_regulator::ir::regulator::Mode;
use om_sched::{PrefixIndex, RefusalKind};
use std::collections::BTreeMap;

fn open_index(f: &Fixture, index: PrefixIndex) -> Driver {
    let mut cfg = drive_config(f, Shape::small(), Mode::Shadow);
    cfg.sched.prefix_index = index;
    Driver::open(cfg, &f.spec, f.identity.clone()).unwrap()
}

/// Ids and spans laid end to end: each part is a kind and its ids.
fn typed(parts: &[(SpanKind, Vec<u32>)]) -> (Vec<u32>, Vec<Span>) {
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

/// Runs to idle and returns `(tokens, prefix hit tokens)` of request `id`.
fn finish(d: &mut Driver, id: u64) -> (Vec<u32>, u32) {
    run_checked(d).unwrap();
    let ended = d.take_ended();
    let e = ended
        .iter()
        .find(|e| e.request == id)
        .unwrap_or_else(|| panic!("request {id} did not end: {ended:?}"));
    match &e.outcome {
        Outcome::Completed(c) => (c.tokens.clone(), c.prefix_hit_tokens),
        other => panic!("request {id} did not complete: {other:?}"),
    }
}

fn submit(d: &mut Driver, id: u64, (ids, spans): (Vec<u32>, Vec<Span>), max_new: u32) {
    d.submit_typed(request(id, ids, max_new), spans).unwrap();
}

/// The second prompt shares its first spans with the first prompt; the
/// shared part ends after a span of `last`. Its reply with reuse must equal
/// its reply alone, and the reuse must have happened.
fn reuse_ends_after(f: &Fixture, last: SpanKind, shared_len: u32) {
    let shared = vec![
        (SpanKind::System, prompt(3, 8)),
        (last, prompt(7, shared_len)),
    ];
    let mut first = shared.clone();
    first.push((SpanKind::UserTurn, prompt(11, 6)));
    first.push((SpanKind::AssistantTurn, prompt(13, 3)));
    let mut second = shared;
    second.push((SpanKind::UserTurn, prompt(17, 9)));
    second.push((SpanKind::AssistantTurn, prompt(13, 3)));

    let mut served = open_index(f, PrefixIndex::Dag);
    submit(&mut served, 1, typed(&first), 6);
    finish(&mut served, 1);
    submit(&mut served, 2, typed(&second), 6);
    let (with_reuse, hit) = finish(&mut served, 2);

    let mut alone = open_index(f, PrefixIndex::Dag);
    submit(&mut alone, 2, typed(&second), 6);
    let (fresh, fresh_hit) = finish(&mut alone, 2);

    let kind = last.name();
    assert_eq!(fresh_hit, 0, "{kind}: a fresh driver has nothing to reuse");
    // Reuse takes the shared spans to their last page edge (4 ids a page;
    // a page edge inside a span is a planned cut), and no further.
    assert_eq!(hit, (8 + shared_len) / 4 * 4, "{kind}");
    assert_eq!(
        with_reuse, fresh,
        "{kind}: the reply with reuse differs from the reply alone (hit={hit}, recurrent={})",
        f.recurrent
    );
    same_pages(
        &mut alone,
        &mut served,
        second.iter().map(|p| p.1.len()).sum(),
        chunk_of(f.recurrent),
        kind,
    );
}

/// The planned chunk of the fixture: 8 ids dense, one page of 4 recurrent.
fn chunk_of(recurrent: bool) -> usize {
    if recurrent {
        4
    } else {
        8
    }
}

/// As gate G-DAG-1 judges on the M1: every block the fresh cache holds for
/// the request is byte-equal to the page the served cache holds under the
/// same hash (for the reused blocks, the first request's page). In the cache
/// are the pages of 4 that whole planned chunks of the `len` prompt ids fill,
/// and none that decoding wrote (packet MEM-7).
fn same_pages(alone: &mut Driver, served: &mut Driver, len: usize, chunk: usize, label: &str) {
    let pages = |d: &Driver| -> BTreeMap<[u8; 32], PageId> {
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
    };
    let (mine, theirs) = (pages(alone), pages(served));
    assert_eq!(
        mine.len(),
        len / chunk * chunk / 4,
        "{label}: blocks the fresh cache holds"
    );
    for (hash, page) in &mine {
        let other = theirs.get(hash).expect("the served cache holds the block");
        assert_eq!(
            alone.engine_mut().read_page(*page).unwrap(),
            served.engine_mut().read_page(*other).unwrap(),
            "{label}: a page differs"
        );
    }
}

#[test]
fn reuse_after_each_span_kind_gives_the_reply_alone() {
    for recurrent in [false, true] {
        let f = Fixture::new(recurrent);
        for last in [
            SpanKind::System,
            SpanKind::ToolSchema,
            SpanKind::Document,
            SpanKind::UserTurn,
            SpanKind::AssistantTurn,
            SpanKind::ToolCall,
            SpanKind::ToolResult,
            SpanKind::Code,
            SpanKind::MediaRef,
            SpanKind::Span,
        ] {
            // On a page edge, and three ids past one.
            reuse_ends_after(&f, last, 8);
            reuse_ends_after(&f, last, 11);
        }
    }
}

/// The same ids under another span kind are another path: nothing is reused,
/// and the reply is still the reply alone.
#[test]
fn the_same_ids_under_another_kind_are_not_reused() {
    for recurrent in [false, true] {
        let f = Fixture::new(recurrent);
        let body = prompt(5, 16);
        let first = typed(&[
            (SpanKind::Document, body.clone()),
            (SpanKind::UserTurn, prompt(9, 5)),
        ]);
        let second = typed(&[(SpanKind::Code, body), (SpanKind::UserTurn, prompt(9, 5))]);
        assert_eq!(first.0, second.0, "the ids are the same");
        let mut served = open_index(&f, PrefixIndex::Dag);
        submit(&mut served, 1, first, 4);
        finish(&mut served, 1);
        submit(&mut served, 2, second.clone(), 4);
        let (tokens, hit) = finish(&mut served, 2);
        assert_eq!(hit, 0, "recurrent={recurrent}");
        let mut alone = open_index(&f, PrefixIndex::Dag);
        submit(&mut alone, 2, second, 4);
        assert_eq!(tokens, finish(&mut alone, 2).0);
    }
}

/// An untyped submit under the DAG is one `Span` span over the whole prompt.
/// The same prompt again is reused up to the last page edge before its last
/// id; a prompt that only starts with it reuses its longest shared start to
/// the last chunk edge inside it (owner 2026-12-17: a span reused whole or
/// not at all made the token route reuse only an identical prompt).
#[test]
fn an_untyped_submit_under_the_dag_is_one_span() {
    for recurrent in [false, true] {
        let f = Fixture::new(recurrent);
        let ids = prompt(21, 20);
        let mut longer = ids.clone();
        longer.extend(prompt(23, 7));
        let mut served = open_index(&f, PrefixIndex::Dag);
        served.submit(request(1, ids.clone(), 4)).unwrap();
        finish(&mut served, 1);
        served.submit(request(2, ids.clone(), 4)).unwrap();
        let (again, hit) = finish(&mut served, 2);
        assert_eq!(hit, 16, "recurrent={recurrent}");
        let mut alone = open_index(&f, PrefixIndex::Dag);
        alone.submit(request(2, ids, 4)).unwrap();
        assert_eq!(again, finish(&mut alone, 2).0);
        // 20 ids shared: reused to the last chunk edge inside them, 16 for
        // the dense model's chunk of 8, 20 for the recurrent model's chunk of
        // one page.
        served.submit(request(3, longer.clone(), 4)).unwrap();
        let (tokens, hit) = finish(&mut served, 3);
        assert_eq!(
            hit,
            if recurrent { 20 } else { 16 },
            "recurrent={recurrent}"
        );
        let mut alone = open_index(&f, PrefixIndex::Dag);
        alone.submit(request(3, longer.clone(), 4)).unwrap();
        assert_eq!(tokens, finish(&mut alone, 3).0, "recurrent={recurrent}");
        same_pages(
            &mut alone,
            &mut served,
            longer.len(),
            chunk_of(recurrent),
            "untyped",
        );
    }
}

/// Packet DAG-2b (owner 2026-12-17): a document that differs from a stored
/// one at a single id reuses the stored state up to the last chunk edge at or
/// before that id, not nothing. The reply equals the reply alone and every
/// page is byte-equal, dense and recurrent, for a change early, in the
/// middle, and at the last id of the document.
#[test]
fn a_changed_document_reuses_its_longest_shared_start() {
    for recurrent in [false, true] {
        let f = Fixture::new(recurrent);
        let doc = prompt(31, 30);
        // System 0..8, document 8..38, user turn after it.
        // The chunk is 8 ids for the dense model and one page (4) for the
        // recurrent one; reuse ends at the last chunk edge at or before `at`.
        let chunk = chunk_of(recurrent);
        for at in [9usize, 21, 37] {
            let want = (at / chunk * chunk) as u32;
            let mut other = doc.clone();
            other[at - 8] ^= 1;
            let first = typed(&[
                (SpanKind::System, prompt(3, 8)),
                (SpanKind::Document, doc.clone()),
                (SpanKind::UserTurn, prompt(11, 5)),
            ]);
            let second = typed(&[
                (SpanKind::System, prompt(3, 8)),
                (SpanKind::Document, other),
                (SpanKind::UserTurn, prompt(17, 6)),
            ]);
            let label = format!("changed at {at}, recurrent={recurrent}");
            let len = second.0.len();
            let mut served = open_index(&f, PrefixIndex::Dag);
            submit(&mut served, 1, first, 4);
            finish(&mut served, 1);
            submit(&mut served, 2, second.clone(), 4);
            let (with_reuse, hit) = finish(&mut served, 2);
            let mut alone = open_index(&f, PrefixIndex::Dag);
            submit(&mut alone, 2, second, 4);
            let (fresh, _) = finish(&mut alone, 2);
            assert_eq!(hit, want, "{label}");
            assert_eq!(with_reuse, fresh, "{label}");
            same_pages(&mut alone, &mut served, len, chunk, &label);
        }
    }
}

fn refused(r: Result<(), DriveError>) -> RefusalKind {
    match r {
        Err(DriveError::Refused(r)) => r.kind,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn typed_submits_are_refused_by_name_where_they_mean_nothing() {
    let f = Fixture::new(false);
    let (ids, spans) = typed(&[
        (SpanKind::System, prompt(1, 6)),
        (SpanKind::UserTurn, prompt(2, 5)),
    ]);
    let mut pages = open_index(&f, PrefixIndex::Pages);
    assert_eq!(
        refused(pages.submit_typed(request(1, ids.clone(), 2), spans.clone())),
        RefusalKind::TypedNeedsDag
    );
    let mut dag = open_index(&f, PrefixIndex::Dag);
    let mut short = spans.clone();
    short.pop();
    assert_eq!(
        refused(dag.submit_typed(request(1, ids.clone(), 2), short)),
        RefusalKind::SpansNotTiled
    );
    // A refused submit leaves nothing behind: the same id is then accepted.
    dag.submit_typed(request(1, ids, 2), spans).unwrap();
    finish(&mut dag, 1);
}

/// A prompt's ids and the typed spans that tile them.
type Typed = (Vec<u32>, Vec<Span>);

/// Review B1-DAG F5: several live sequences under the DAG index, on the
/// reference engine. Three requests that share a system and a document run
/// together from the start, so all three prefill the shared ids at once and
/// none can reuse (one page per hash is kept and listed, the others' are
/// not). Then three more that share them run together, each reusing the
/// kept pages while the other two read them in the same steps. Every reply
/// equals the reply alone, and every page each fresh run fills is
/// byte-equal to the page the served cache holds under the same hash.
#[test]
fn several_live_sequences_reuse_pages_byte_equal_to_a_fresh_prefill() {
    for recurrent in [false, true] {
        let f = Fixture::new(recurrent);
        let shared = vec![
            (SpanKind::System, prompt(3, 8)),
            (SpanKind::Document, prompt(7, 16)),
        ];
        let with_user = |user: Vec<u32>| {
            let mut parts = shared.clone();
            parts.push((SpanKind::UserTurn, user));
            typed(&parts)
        };
        let shape = Shape {
            pages: 64,
            ..Shape::small()
        };
        let open = || {
            let mut cfg = drive_config(&f, shape, Mode::Shadow);
            cfg.sched.prefix_index = PrefixIndex::Dag;
            Driver::open(cfg, &f.spec, f.identity.clone()).unwrap()
        };
        let mut served = open();
        let mut replies = BTreeMap::new();
        // (first id, the hit each of the three must have): together from an
        // empty cache, none; then, system and document reused, 24 ids, a
        // page edge and a cut of both chunk plans (8 ids dense, one page of
        // 4 recurrent).
        for (first, want_hit) in [(1u64, 0u32), (4, 24)] {
            let wave: Vec<(u64, Typed)> = (0..3u32)
                .map(|k| {
                    let id = first + u64::from(k);
                    (id, with_user(prompt(17 + id as u32, 4 + k)))
                })
                .collect();
            for (id, p) in &wave {
                submit(&mut served, *id, p.clone(), 6);
            }
            // Step by hand: the three must be live in one step at least.
            let mut widest = 0;
            while !served.core().is_idle() {
                let r = served.step().unwrap();
                served.check_conservation().unwrap();
                widest = widest.max(r.sequences);
                if let om_drive::StepKind::NoPlan(_) = r.kind {
                    break;
                }
            }
            assert_eq!(
                widest, 3,
                "recurrent={recurrent}: requests {first}.. ran together"
            );
            let ended = served.take_ended();
            for (id, p) in wave {
                let label = format!("request {id}, recurrent={recurrent}");
                let e = ended.iter().find(|e| e.request == id).unwrap();
                let Outcome::Completed(c) = &e.outcome else {
                    panic!("{label} did not complete: {:?}", e.outcome);
                };
                assert_eq!(c.prefix_hit_tokens, want_hit, "{label}");
                replies.insert(id, (p, c.tokens.clone()));
            }
        }
        for (id, (p, tokens)) in replies {
            let label = format!("request {id}, recurrent={recurrent}");
            let mut alone = open();
            submit(&mut alone, id, p.clone(), 6);
            let (fresh, fresh_hit) = finish(&mut alone, id);
            assert_eq!(fresh_hit, 0, "{label}");
            assert_eq!(tokens, fresh, "{label}: the reply served beside others");
            same_pages(
                &mut alone,
                &mut served,
                p.0.len(),
                chunk_of(recurrent),
                &label,
            );
        }
    }
}
