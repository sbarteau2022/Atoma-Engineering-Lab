//! `om-server --engine reference --draft lookup`, end to end over loopback
//! sockets (packet B1-LANE, ONE_MIND.md §8.4.15): requests go through HTTP,
//! the edge, the bridge, the scheduler driver with draft lane S on, and the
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
use om_drive::{DraftLane, DraftLength, EngineSpec, LaneTables};
use om_ir::proposal::ProposalVerdict;
use om_ir::regulator::EventBody;
use om_regulator::RegulatorLog;
use om_sched::InputLog;
use om_server::reference::ReferenceConfig;

/// A prompt that repeats a block, so the lane has something to match.
fn looping(seed: u32, block: u32, times: u32) -> Vec<u32> {
    let b = prompt(seed, block);
    (0..times).flat_map(|_| b.clone()).collect()
}

fn tokens_of(j: &serde_json::Value) -> Vec<u32> {
    j["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_u64().unwrap() as u32)
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_served_lane_run_answers_the_tokens_of_a_run_without_it_and_its_record_verifies() {
    for length in [DraftLength::MatchLength, DraftLength::Fixed(3)] {
        let lane = DraftLane { length };
        let cfg = ReferenceConfig {
            draft: Some(lane),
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
                "{length:?} request {i}: {:?}",
                a.body
            );
            let got = if *stream {
                streamed_tokens(&parse_sse(&a.body))
            } else {
                tokens_of(&a.json())
            };
            let (p, n) = &reqs[*i];
            let want = oracle(&srv.spec, &srv.identity, &plain, p, *n, &[]).0;
            assert_eq!(&got, &want, "{length:?} request {i}");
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
        assert!(admitted > 0, "{length:?}: no proposal was admitted");
        let tables = LaneTables::rebuild(&reg, &inputs).unwrap();
        let passes: u64 = tables.cost.values().map(|c| c.passes).sum();
        let accepted: u64 = tables.cost.values().map(|c| c.accepted).sum();
        assert_eq!(passes, admitted as u64, "{length:?}");
        assert!(accepted > 0, "{length:?}: no draft survived");
        // The record verifies only with the lane it was served with.
        let served = EngineSpec {
            draft: Some(lane),
            ..spec.clone()
        };
        let v = om_drive::verify_run(&dir.0, rec.digest, &served).unwrap();
        assert!(v.plans_rerun > 0);
        assert!(om_drive::verify_run(&dir.0, rec.digest, &spec).is_err());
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
