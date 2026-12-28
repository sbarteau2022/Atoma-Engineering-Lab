//! `om-server --engine reference --draft lookup`, and `--draft counted`
//! (packet SPEC-D8), end to end over loopback
//! sockets (packet B1-LANE, ONE_MIND.md §8.4.15): requests go through HTTP,
//! the edge, the bridge, the scheduler driver with the draft lane on, and the
//! CPU reference executor's exact verify, and every request's tokens are the
//! ones the driver makes for it without the lane.
//!
//! The reference executor loads no weights. Every token here is the
//! reference executor's, and none is a model's output.
//!
//! Provenance: written in this repository (2026-12-18, packet B1-LANE).

mod common;

use common::*;
use hyper::{StatusCode, Version};
use om_drive::{CountedLane, DraftLane, DraftLength, DraftSource, EngineSpec, LaneTables};
use om_regulator::ir::chance::Price;
use om_regulator::ir::proposal::ProposalVerdict;
use om_regulator::ir::regulator::EventBody;
use om_regulator::RegulatorLog;
use om_sched::InputLog;
use om_server::reference::ReferenceConfig;

/// A prompt that repeats a block, so the lane has something to match.
fn looping(seed: u32, block: u32, times: u32) -> Vec<u32> {
    let b = prompt(seed, block);
    (0..times).flat_map(|_| b.clone()).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_served_lane_run_answers_the_tokens_of_a_run_without_it_and_its_record_verifies() {
    // Packet J-10e: the third run states β, so every admitted proposal is a
    // version-2 speculation decision, recorded in Shadow and replayed.
    let one = om_ir::q32::Q32_31::ONE;
    // Packet SPEC-D8: the fourth counts every repeat and what the model ranked
    // next, at made-up prices.
    let price = |length, hundredths| Price { length, hundredths };
    let counted = CountedLane {
        prices: vec![price(3, 180), price(1, 127)],
        after: 0,
    };
    for (length, source, efe_beta) in [
        (DraftLength::MatchLength, DraftSource::Session, None),
        (DraftLength::Fixed(3), DraftSource::Session, None),
        (DraftLength::MatchLength, DraftSource::Session, Some(one)),
        (
            DraftLength::MatchLength,
            DraftSource::Counted(counted),
            None,
        ),
    ] {
        let lane = DraftLane {
            length,
            source,
            efe_beta,
        };
        let cfg = ReferenceConfig {
            draft: Some(lane.clone()),
            ..ReferenceConfig::default()
        };
        // The oracle is the driver with the lane off.
        let plain = ReferenceConfig::default();
        let srv = start(
            "lane",
            Options {
                reference: cfg.clone(),
                ..Options::default()
            },
        )
        .await;
        // Packet F3-CAPTURE (review N3): the lane never plans a step ahead, so
        // the reference default of two steps is served as one, and
        // `GET /v1/engine` says so with the lane's reason.
        let info = send(Version::HTTP_11, get(srv.addr, "/v1/engine"))
            .await
            .json();
        assert_eq!(info["engine"]["pipeline_depth"], 1, "{lane:?}");
        assert_eq!(info["engine"]["pipeline_depth_asked"], 2, "{lane:?}");
        assert_eq!(info["engine"]["no_step_ahead"], "draft_lane", "{lane:?}");
        let reqs: Vec<(Vec<u32>, u32)> = vec![
            (looping(3, 5, 4), 24),
            (looping(8, 7, 3), 30),
            (prompt(5, 9), 20),
            (looping(11, 3, 6), 28),
            (looping(2, 4, 4), 12),
            (looping(6, 6, 3), 18),
        ];
        // One at a time first (a plan of one sequence is the one the lane
        // drafts for), then all at once.
        let mut answers = Vec::new();
        for (i, (p, n)) in reqs.iter().enumerate() {
            let a = post_json(
                Version::HTTP_11,
                srv.addr,
                "/v1/generate",
                &generate_body(p, *n, i % 2 == 1),
            )
            .await;
            answers.push((i, i % 2 == 1, a));
        }
        let mut jobs = Vec::new();
        for (i, (p, n)) in reqs.iter().cloned().enumerate() {
            let addr = srv.addr;
            jobs.push(tokio::spawn(async move {
                let a = post_json(
                    Version::HTTP_2,
                    addr,
                    "/v1/generate",
                    &generate_body(&p, n, false),
                )
                .await;
                (i, false, a)
            }));
        }
        for j in jobs {
            answers.push(j.await.unwrap());
        }
        for (i, stream, a) in &answers {
            assert_eq!(
                a.status,
                StatusCode::OK,
                "{lane:?} request {i}: {:?}",
                a.body
            );
            let got = if *stream {
                streamed_tokens(&parse_sse(&a.body))
            } else {
                tokens_of(&a.json())
            };
            let (p, n) = &reqs[*i];
            let want = oracle(&srv.spec, &srv.identity, &plain, p, *n, &[]).0;
            assert_eq!(&got, &want, "{lane:?} request {i}");
        }
        let (end, dir, spec) = srv.shutdown().await;
        let rec = end.record.unwrap();
        // The served run's readout: the governor series and the ledger fed
        // by the surprise retired, from the written run alone, the same
        // twice; a ledger with a parameter out of range is refused.
        let readout = |ledger: &str| {
            std::process::Command::new(env!("CARGO_BIN_EXE_om-server"))
                .arg("readout")
                .arg("--run-dir")
                .arg(&rec.dir)
                .args(["--ledger", ledger])
                .output()
                .unwrap()
        };
        let a = readout("0.1,0.02,5,0.7,1");
        assert!(a.status.success(), "{}", String::from_utf8_lossy(&a.stderr));
        let text = String::from_utf8(a.stdout.clone()).unwrap();
        assert!(
            text.starts_with(&format!("manifest={}\n", rec.digest)),
            "{text}"
        );
        assert!(text.contains("\nfeed_digest="), "{text}");
        assert!(
            text.lines()
                .filter(|l| l.starts_with("ledger seq="))
                .count()
                > 0,
            "{text}"
        );
        assert_eq!(readout("0.1,0.02,5,0.7,1").stdout, a.stdout);
        let bad = readout("1.5,0.02,5,0.7,1");
        assert!(!bad.status.success());
        assert!(
            String::from_utf8_lossy(&bad.stderr)
                .contains("drive.ledger: the ledger refused its parameters"),
            "{}",
            String::from_utf8_lossy(&bad.stderr)
        );
        let rd = |f: &str| std::fs::read(rec.dir.join(f)).unwrap();
        let reg = RegulatorLog::decode_verified(
            &rd(om_drive::run::FILE_REGULATOR),
            rec.manifest.heads.regulator,
        )
        .unwrap();
        let inputs =
            InputLog::decode_verified(&rd(om_drive::run::FILE_INPUTS), rec.manifest.heads.input)
                .unwrap();
        // The lane ran through the server: proposals were admitted, and the
        // tables rebuilt from the written record hold their verify passes.
        let admitted = reg
            .receipts()
            .iter()
            .filter(|r| {
                matches!(&r.body().event,
                    EventBody::Propose(b) if b.verdict == ProposalVerdict::Admitted)
            })
            .count();
        assert!(admitted > 0, "{lane:?}: no proposal was admitted");
        let objective = reg
            .receipts()
            .iter()
            .filter(|r| {
                matches!(&r.body().event,
                    EventBody::Decide(b) if b.decision().beta().is_some())
            })
            .count();
        match efe_beta {
            None => assert_eq!(objective, 0, "{lane:?}"),
            Some(_) => assert_eq!(
                objective, admitted,
                "every admitted proposal is a version-2 decision"
            ),
        }
        let tables = LaneTables::rebuild(&reg, &inputs).unwrap();
        let passes: u64 = tables.cost.values().map(|c| c.passes).sum();
        let accepted: u64 = tables.cost.values().map(|c| c.accepted).sum();
        assert_eq!(passes, admitted as u64, "{lane:?}");
        assert!(accepted > 0, "{lane:?}: no draft survived");
        // The record verifies only with the lane it was served with.
        let served = EngineSpec {
            draft: Some(lane),
            ..spec.clone()
        };
        let v = verify(&dir.0, rec.digest, &served).unwrap();
        assert!(v.plans_rerun > 0);
        assert!(verify(&dir.0, rec.digest, &spec).is_err());
    }
}

/// Packet DRAFT-ON: what `--engine mlx` serves unasked, on the reference
/// engine. The server says what it measured, its tokens are the ones without
/// the lane, and the record verifies with nothing stated beside it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lane_whose_prices_the_server_measured_is_stated_and_verifies_from_the_record() {
    let srv = start(
        "lane-open",
        Options {
            reference: ReferenceConfig {
                draft: Some(DraftLane::counted_at_open()),
                pipeline_depth: 1,
                ..ReferenceConfig::default()
            },
            ..Options::default()
        },
    )
    .await;
    let engine = send(Version::HTTP_11, get(srv.addr, "/v1/engine"))
        .await
        .json()["engine"]
        .clone();
    let said = engine["draft"].as_str().unwrap().to_owned();
    let source = engine["draft_source"].as_str().unwrap();
    assert!(
        said.starts_with("counted ") && source.starts_with("measured") || said == "off",
        "{said} ({source})"
    );
    let plain = ReferenceConfig::default();
    for (p, n) in [(looping(3, 5, 4), 24), (prompt(5, 9), 20)] {
        let body = generate_body(&p, n, false);
        let a = post_json(Version::HTTP_11, srv.addr, "/v1/generate", &body).await;
        assert_eq!(a.status, StatusCode::OK, "{:?}", a.body);
        let want = oracle(&srv.spec, &srv.identity, &plain, &p, n, &[]).0;
        assert_eq!(tokens_of(&a.json()), want);
    }
    let (end, dir, spec) = srv.shutdown().await;
    let rec = end.record.unwrap();
    // The digest the server showed is the one the record binds.
    let bound = rec.manifest.activation.unwrap().to_string();
    assert_eq!(engine["activation_digest"], bound);
    let stated = EngineSpec {
        draft: Some(DraftLane::counted_at_open()),
        ..spec.clone()
    };
    assert!(verify(&dir.0, rec.digest, &stated).unwrap().plans_rerun > 0);
    if said != "off" {
        assert!(verify(&dir.0, rec.digest, &spec).is_err());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_backend_refuses_a_lane_it_cannot_run_by_name() {
    let checkpoint = checkpoint("lane-refuse", 260);
    let (identity, spec) = attached(&checkpoint);
    let run_dir = Dir::new("lane-refuse-run");
    std::fs::remove_dir_all(&run_dir.0).unwrap();
    let Err(e) = om_server::reference::start(
        identity,
        spec,
        ReferenceConfig {
            draft: Some(DraftLane {
                length: DraftLength::Fixed(17),
                source: DraftSource::Session,
                efe_beta: None,
            }),
            ..ReferenceConfig::default()
        },
        &run_dir.0,
    ) else {
        panic!("a draft length of 17 starts");
    };
    let e = e.to_string();
    assert!(
        e.contains("drive.lane") && e.contains("draft_len=17"),
        "{e}"
    );
}

/// The served text path stops a request at the vocabulary's end-of-sequence
/// id (`TextEdge`), and every turn of this template opens with that id. A
/// chat history whose assistant turns are every single-byte character puts
/// "a : c ; <eos>" in the prompt for each c; when the first token the engine
/// answers is one of them, the lane's continuation is "; <eos>". The draft
/// must stop before the end-of-sequence id (R15 review, B1), and the reply
/// must be the one the server gives without the lane.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_served_chat_whose_history_the_lane_would_copy_an_end_of_sequence_from_completes() {
    let edge = text_edge();
    let eos = 259u32;
    let plain = ReferenceConfig::default();
    let srv = start(
        "lane-eos",
        Options {
            reference: ReferenceConfig {
                draft: Some(DraftLane {
                    length: DraftLength::MatchLength,
                    source: DraftSource::Session,
                    efe_beta: None,
                }),
                ..ReferenceConfig::default()
            },
            ..Options::default()
        },
    )
    .await;
    // Find a last question under which the engine's first token is one of
    // the history's characters, followed there by "; <eos>" (the engine is a
    // deterministic function of the plan, and its first token follows the
    // prompt's last tokens; the search is over inputs).
    let body_of = |nonce: u32| {
        let mut messages = vec![serde_json::json!({"role": "system", "content": "s"})];
        for c in (0u8..0x80).map(char::from) {
            messages.push(serde_json::json!({"role": "user", "content": "q"}));
            messages.push(serde_json::json!({"role": "assistant", "content": c.to_string()}));
        }
        messages.push(serde_json::json!({"role": "user", "content": format!("q{nonce}")}));
        serde_json::json!({"messages": messages, "temperature": 0, "max_tokens": 8}).to_string()
    };
    let found = (0..64).find_map(|nonce| {
        let body = body_of(nonce);
        let prepared = edge
            .prepare(
                om_server::TextRoute::ChatCompletions,
                body.as_bytes(),
                1 << 20,
                64,
            )
            .unwrap();
        let ids = prepared.request.prompt_tokens.clone();
        assert_eq!(prepared.request.stop_tokens, vec![eos]);
        let want = oracle(&srv.spec, &srv.identity, &plain, &ids, 8, &[eos]).0;
        let (l2, l1) = (ids[ids.len() - 2], ids[ids.len() - 1]);
        let y0 = *want.first()?;
        let copies = ids
            .windows(5)
            .any(|w| w[..3] == [l2, l1, y0] && w[4] == eos);
        copies.then_some((body, want))
    });
    let (body, want) = found.expect(
        "no last question in 0..64 makes the lane's continuation hold the end-of-sequence id",
    );
    let a = post_json(Version::HTTP_11, srv.addr, "/v1/chat/completions", &body).await;
    assert_eq!(a.status, StatusCode::OK, "{:?}", a.body);
    assert_eq!(tokens_of(&a.json()), want);
    // The record's folder lives as long as `_dir`.
    let (end, _dir, _) = srv.shutdown().await;
    let rec = end.record.unwrap();
    let rd = |f: &str| std::fs::read(rec.dir.join(f)).unwrap();
    let reg = RegulatorLog::decode_verified(
        &rd(om_drive::run::FILE_REGULATOR),
        rec.manifest.heads.regulator,
    )
    .unwrap();
    let admitted = reg
        .receipts()
        .iter()
        .filter(|r| {
            matches!(&r.body().event,
                EventBody::Propose(b) if b.verdict == ProposalVerdict::Admitted)
        })
        .count();
    assert!(admitted > 0, "the lane never drafted");
}
