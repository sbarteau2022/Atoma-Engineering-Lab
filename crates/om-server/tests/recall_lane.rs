//! `om-server --engine reference --draft recall`, end to end over loopback
//! sockets (packet TORUS-RECALL, `evidence/review/toroidal-recall-r22.txt`):
//! requests go through HTTP, the edge, the driver with lane R on (the
//! toroidal recall store), the regulator's binding and the CPU reference
//! executor's exact verify. Every request's tokens are the ones the driver
//! makes without the lane, the lane's proposals are of kind Recall, and the
//! record verifies only with the same store and rule.
//!
//! The reference executor loads no weights; no token here is a model's.
//!
//! Provenance: written in this repository, 2026-12-19, packet TORUS-RECALL.

mod common;

use common::*;
use hyper::{StatusCode, Version};
use om_drive::{DraftLane, DraftLength, DraftSource, EngineSpec, LaneTables, RecallLane};
use om_regulator::ir::chance::Price;
use om_regulator::ir::proposal::{ProposalKind, ProposalVerdict};
use om_regulator::ir::regulator::EventBody;
use om_regulator::RegulatorLog;
use om_sched::InputLog;
use om_server::atom_store;
use om_server::reference::ReferenceConfig;
use om_torus::recall_store::{Pieces, Rule, Store, CARD_PARAMS};
use std::sync::Arc;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_served_recall_lane_answers_the_tokens_of_a_run_without_it_and_its_record_verifies() {
    let plain = ReferenceConfig::default();
    // The store holds earlier sessions: each prompt and the reply the driver
    // gave it without any lane (found with a server that never serves).
    let probe = start("recall-probe", Options::default()).await;
    let reqs: Vec<(Vec<u32>, u32)> = vec![
        (prompt(3, 21), 24),
        (prompt(8, 17), 30),
        (prompt(5, 9), 20),
        (prompt(11, 33), 28),
    ];
    let sessions: Vec<Vec<u32>> = reqs
        .iter()
        .map(|(p, n)| {
            let want = oracle(&probe.spec, &probe.identity, &plain, p, *n, &[]).0;
            p.iter().chain(&want).copied().collect()
        })
        .collect();
    let _ = probe.shutdown().await;
    let plain_store = Arc::new(Store::build(CARD_PARAMS, &sessions).unwrap());
    // A more recent copy is wrong on the second reply token. Its first
    // token matches, so it wins the first lookup even after prefill.
    let mut rivals = sessions.clone();
    let mut wrong = sessions[0].clone();
    wrong[reqs[0].0.len() + 1] ^= 1;
    rivals.push(wrong);
    let competing = Arc::new(Store::build(CARD_PARAMS, &rivals).unwrap());
    let plain_other = Arc::new(Store::build(CARD_PARAMS, &sessions[..2]).unwrap());
    // Rule scope needs a byte table. The reference executor has no tokenizer:
    // a Rust-shaped table over its ids stands in for one (test data).
    const PIECES: [&[u8]; 10] = [
        b"fn f() ", b"{ ", b"} ", b"x", b"(", b") ", b"; ", b"match ", b"impl T ", b"y",
    ];
    let ids = 1 + *sessions.iter().flatten().max().unwrap() as usize;
    let table = || Pieces::from_fn(ids, |id| Some(PIECES[id as usize % PIECES.len()])).unwrap();
    let names: Vec<_> = (0..sessions.len()).map(|i| [i as u8 + 1; 32]).collect();
    let scoped_store =
        Arc::new(Store::build_named(CARD_PARAMS, &sessions, table(), names.clone()).unwrap());
    let scoped_other =
        Arc::new(Store::build_with_pieces(CARD_PARAMS, &sessions[..2], table()).unwrap());
    let prices = [(3, 216), (1, 163)].map(|(length, hundredths)| Price { length, hundredths });
    for (rule, length, pools) in [
        (Rule::Freq, DraftLength::MatchLength, None),
        (Rule::Freq, DraftLength::MatchLength, Some(prices.to_vec())),
        (Rule::Torus, DraftLength::MatchLength, None),
        (Rule::Recent, DraftLength::Fixed(3), None),
        (Rule::Scope, DraftLength::MatchLength, None),
    ] {
        let (store, other) = if rule == Rule::Scope {
            (&scoped_store, &scoped_other)
        } else if rule == Rule::Recent {
            (&competing, &plain_other)
        } else {
            (&plain_store, &plain_other)
        };
        let lane = DraftLane {
            length,
            source: DraftSource::Recall(RecallLane {
                store: Arc::clone(store),
                rule,
                pools: pools.clone(),
            }),
            efe_beta: None,
        };
        let srv = start(
            "recall-lane",
            Options {
                reference: ReferenceConfig {
                    draft: Some(lane.clone()),
                    ..ReferenceConfig::default()
                },
                ..Options::default()
            },
        )
        .await;
        let mut replies = Vec::new();
        for (i, (p, n)) in reqs.iter().enumerate() {
            let stream = i % 2 == 1;
            let a = post_json(
                Version::HTTP_11,
                srv.addr,
                "/v1/generate",
                &generate_body(p, *n, stream),
            )
            .await;
            assert_eq!(
                a.status,
                StatusCode::OK,
                "{rule:?} request {i}: {:?}",
                a.body
            );
            let got = if stream {
                streamed_tokens(&parse_sse(&a.body))
            } else {
                tokens_of(&a.json())
            };
            let want = oracle(&srv.spec, &srv.identity, &plain, p, *n, &[]).0;
            assert_eq!(got, want, "{rule:?} request {i}");
            replies.push(got);
        }
        let (end, dir, spec) = srv.shutdown().await;
        let rec = end.record.unwrap();
        let rd = |f: &str| std::fs::read(rec.dir.join(f)).unwrap();
        let reg = RegulatorLog::decode_verified(
            &rd(om_drive::run::FILE_REGULATOR),
            rec.manifest.heads.regulator,
        )
        .unwrap();
        let inputs =
            InputLog::decode_verified(&rd(om_drive::run::FILE_INPUTS), rec.manifest.heads.input)
                .unwrap();
        let admitted = reg
            .receipts()
            .iter()
            .filter(|r| {
                matches!(&r.body().event,
                    EventBody::Propose(b) if b.verdict == ProposalVerdict::Admitted)
            })
            .count();
        assert!(admitted > 0, "{rule:?}: no recall proposal was admitted");
        // Each admitted draft is traced to the stream of the store it came
        // from, given one reply for each request and no other count. A scope
        // read cannot be traced from the record.
        if rule != Rule::Scope {
            let read = |r: &[Vec<u32>]| atom_store::sources(&rec.dir, store, rule, r);
            assert_eq!(read(&replies).unwrap().len(), admitted, "{rule:?}");
            let e = read(&replies[1..]).unwrap_err();
            assert!(
                e.ends_with("submitted 4 requests and 3 replies were given"),
                "{e}"
            );
        }
        // Every proposal of the run is lane R's, of kind Recall.
        let key = om_regulator::proposal::lane_key(om_drive::lane::RECALL_LANE);
        for r in reg.receipts() {
            if let EventBody::Propose(b) = &r.body().event {
                assert_eq!(b.key, key, "{rule:?}");
                assert_eq!(b.header.fields().kind, ProposalKind::Recall, "{rule:?}");
            }
        }
        let tables = LaneTables::rebuild(&reg, &inputs).unwrap();
        let passes: u64 = tables.cost.values().map(|c| c.passes).sum();
        let accepted: u64 = tables.cost.values().map(|c| c.accepted).sum();
        assert_eq!(passes, admitted as u64, "{rule:?}");
        assert!(
            accepted > 0,
            "{rule:?}: no recalled token survived the verify"
        );
        // The record verifies only with the lane, store and rule it was served with.
        let served = EngineSpec {
            draft: Some(lane.clone()),
            ..spec.clone()
        };
        let v = verify(&dir.0, rec.digest, &served).unwrap();
        assert!(v.plans_rerun > 0);
        let audit = v.recall_audit.as_ref().unwrap();
        assert_eq!(audit.store.0, store.digest());
        assert_eq!(audit.passes.len(), admitted);
        for pass in &audit.passes {
            if let Some((alternative, matched)) = pass.without {
                assert_ne!(pass.stream, alternative);
                assert!(matched <= pass.drafted.min(pass.accepted + 1));
            }
        }
        if rule != Rule::Scope {
            let sources = atom_store::sources(&rec.dir, store, rule, &replies).unwrap();
            for (p, s) in audit.passes.iter().zip(sources) {
                assert_eq!(
                    (p.seq, p.prefix_len, p.drafted),
                    (s.seq, s.prefix_len, s.drafted)
                );
                assert_eq!(Some(p.stream), store.stream_of(s.from));
            }
        }
        if rule == Rule::Recent {
            assert!(
                audit
                    .passes
                    .iter()
                    .any(|p| p.stream == sessions.len() as u32
                        && matches!(p.without,Some((0,n)) if n>p.accepted)),
                "{audit:?}"
            );
            assert!(audit.streams[&(sessions.len() as u32)].hurt > 0);
        }
        let rows = audit.ranked();
        assert_eq!(
            rows.iter().map(|(_, r)| r.belief.steps()).sum::<u64>(),
            passes
        );
        assert_eq!(rows.iter().map(|(_, r)| r.accepted).sum::<u64>(), accepted);
        for (stream, r) in rows {
            assert!((stream as usize) < store.streams());
            assert_eq!(
                r.atom.map(|a| a.0),
                (rule == Rule::Scope).then(|| names[stream as usize])
            );
            assert_eq!(r.belief.steps(), r.helped + r.hurt + r.tied + r.alone);
        }
        assert!(
            verify(&dir.0, rec.digest, &spec).is_err(),
            "{rule:?}: no lane"
        );
        let another_store = EngineSpec {
            draft: Some(DraftLane {
                length,
                source: DraftSource::Recall(RecallLane {
                    store: Arc::clone(other),
                    rule,
                    pools: pools.clone(),
                }),
                efe_beta: None,
            }),
            ..spec.clone()
        };
        let e = verify(&dir.0, rec.digest, &another_store)
            .unwrap_err()
            .to_string();
        assert!(e.contains("scheduler policy"), "{rule:?}: {e}");
        let another_rule = EngineSpec {
            draft: Some(DraftLane {
                length,
                source: DraftSource::Recall(RecallLane {
                    store: Arc::clone(store),
                    rule: if rule == Rule::Flat {
                        Rule::Freq
                    } else {
                        Rule::Flat
                    },
                    pools: None,
                }),
                efe_beta: None,
            }),
            ..spec.clone()
        };
        assert!(verify(&dir.0, rec.digest, &another_rule).is_err());
        // Packet POOLS: the record holds what the pools said and what came of
        // it, and does not verify as a run without them.
        let chances = |r: &&om_regulator::Receipt| matches!(r.body().event, EventBody::Chance(_));
        let settled = |r: &&om_regulator::Receipt| matches!(r.body().event, EventBody::Settled(_));
        let counts = (
            reg.receipts().iter().filter(chances).count(),
            reg.receipts().iter().filter(settled).count(),
        );
        assert_eq!(counts.0 > 0, pools.is_some(), "{rule:?}: {counts:?}");
        // Every reply ended by its length, so every chance is settled.
        assert_eq!(counts.0, counts.1);
        if pools.is_some() {
            let without = EngineSpec {
                draft: Some(DraftLane {
                    length,
                    source: DraftSource::Recall(RecallLane {
                        store: Arc::clone(store),
                        rule,
                        pools: None,
                    }),
                    efe_beta: None,
                }),
                ..spec.clone()
            };
            let e = verify(&dir.0, rec.digest, &without)
                .unwrap_err()
                .to_string();
            assert!(e.contains("scheduler policy"), "{e}");
        }
        if rule == Rule::Scope {
            // The same streams without the byte table are another store.
            let untabled = EngineSpec {
                draft: Some(DraftLane {
                    length,
                    source: DraftSource::Recall(RecallLane {
                        store: Arc::clone(&plain_store),
                        rule,
                        pools: None,
                    }),
                    efe_beta: None,
                }),
                ..spec.clone()
            };
            assert!(verify(&dir.0, rec.digest, &untabled).is_err());
        }
        let session = EngineSpec {
            draft: Some(DraftLane {
                length,
                source: DraftSource::Session,
                efe_beta: None,
            }),
            ..spec
        };
        assert!(verify(&dir.0, rec.digest, &session).is_err());
    }
}

#[test]
fn the_proposal_kind_of_lane_r_is_recall() {
    assert_eq!(ProposalKind::Recall.tag(), 0x03);
    assert_eq!(ProposalKind::from_tag(0x03), Some(ProposalKind::Recall));
}
