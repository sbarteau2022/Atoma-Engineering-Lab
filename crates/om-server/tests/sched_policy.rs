//! Packet SC-7 (G-WIRE): the scheduler policies reach the served path.
//! `om-server --engine reference --sched-policy P`, end to end over loopback
//! sockets: interactive and background requests over `/v1/generate` with
//! the `lane` member, every reply the tokens the driver makes for it, and
//! the written run record naming the policy by digest and verifying through
//! `verify_run`.
//!
//! The reference executor loads no weights. Every token here is the
//! reference executor's, and none is a model's output.
//!
//! Provenance: written in this repository (2026-12-19, packet SC-7).

mod common;

use common::*;
use hyper::{StatusCode, Version};
use om_drive::SchedPolicy;
use om_server::reference::ReferenceConfig;

fn body(prompt: &[u32], max_new: u32, class: u8) -> String {
    serde_json::json!({
        "prompt_tokens": prompt,
        "max_new_tokens": max_new,
        "lane": {"class": class},
    })
    .to_string()
}

fn tokens_of(j: &serde_json::Value) -> Vec<u32> {
    j["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_u64().unwrap() as u32)
        .collect()
}

/// The policy's digest as the record names it under the server's regulator
/// (shadow: the plain policy's digest).
fn digest_of(p: SchedPolicy) -> om_ir::harness::Digest32 {
    match p {
        SchedPolicy::FcfsLazyLru => om_sched::policy::policy_digest(&om_sched::FcfsLazyLru),
        SchedPolicy::FcfsReuse => om_sched::policy::policy_digest(&om_sched::policy::FcfsReuse),
        SchedPolicy::FcfsLane => om_sched::policy::policy_digest(&om_sched::FcfsLane),
        SchedPolicy::FcfsLaneWidth => om_sched::policy::policy_digest_of(
            om_drive::width::WIDTH_POLICY_NAME,
            om_drive::width::WIDTH_POLICY_VERSION,
            &om_drive::width::width_rules(om_sched::Policy::rules(&om_sched::FcfsLane), None),
            None,
        ),
    }
}

/// Background requests (class 1) that fill the running set, then one
/// interactive request (class 0) behind them, all at once: under every
/// policy each reply is the driver's tokens for it, `GET /v1/engine` names
/// the policy, and the record names it by digest and verifies. The default
/// is the policy every run before the flag took.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_served_run_under_each_policy_answers_and_its_record_verifies() {
    let plain = ReferenceConfig::default();
    let background: Vec<(Vec<u32>, u32)> = (0..5u32).map(|i| (prompt(10 + i, 24), 12)).collect();
    let interactive = (prompt(40, 8), 6);
    for p in [
        SchedPolicy::FcfsLazyLru,
        SchedPolicy::FcfsLane,
        SchedPolicy::FcfsLaneWidth,
    ] {
        let cfg = ReferenceConfig {
            sched_policy: p,
            max_running: 2,
            ..ReferenceConfig::default()
        };
        let srv = start(
            &format!("sched-{}", p.name().replace('+', "-")),
            Options {
                reference: cfg,
                ..Options::default()
            },
        )
        .await;
        let info = send(Version::HTTP_11, get(srv.addr, "/v1/engine"))
            .await
            .json();
        assert_eq!(info["engine"]["sched_policy"], p.name());
        let mut jobs = Vec::new();
        for (i, (pr, n)) in background.iter().cloned().enumerate() {
            let addr = srv.addr;
            jobs.push(tokio::spawn(async move {
                let a = post_json(Version::HTTP_2, addr, "/v1/generate", &body(&pr, n, 1)).await;
                (i, a)
            }));
        }
        {
            let addr = srv.addr;
            let (pr, n) = interactive.clone();
            jobs.push(tokio::spawn(async move {
                let a = post_json(Version::HTTP_2, addr, "/v1/generate", &body(&pr, n, 0)).await;
                (usize::MAX, a)
            }));
        }
        for j in jobs {
            let (i, a) = j.await.unwrap();
            assert_eq!(
                a.status,
                StatusCode::OK,
                "{} request {i}: {:?}",
                p.name(),
                a.body
            );
            let (pr, n) = if i == usize::MAX {
                &interactive
            } else {
                &background[i]
            };
            let want = oracle(&srv.spec, &srv.identity, &plain, pr, *n, &[]).0;
            assert_eq!(tokens_of(&a.json()), want, "{} request {i}", p.name());
        }
        let (end, dir, spec) = srv.shutdown().await;
        let rec = end.record.unwrap();
        assert_eq!(rec.manifest.sched_policy, digest_of(p), "{}", p.name());
        om_drive::verify_run(&dir.0, rec.digest, &spec)
            .unwrap_or_else(|e| panic!("{}: {e}", p.name()));
    }
}

/// Packet INT-4: the backend seeds its run from the width-cost file, and a
/// written run is merged into it. The second run verifies with the file gone.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_served_run_starts_from_the_widths_an_earlier_one_measured() {
    let store = Dir::new("widths-store");
    let file = store.file("widths");
    let serve_once = |name: &'static str| {
        let file = file.clone();
        async move {
            let cfg = ReferenceConfig {
                sched_policy: SchedPolicy::FcfsLaneWidth,
                width_costs: Some(file),
                ..ReferenceConfig::default()
            };
            let srv = start(
                name,
                Options {
                    reference: cfg,
                    ..Options::default()
                },
            )
            .await;
            let a = post_json(
                Version::HTTP_2,
                srv.addr,
                "/v1/generate",
                &body(&prompt(7, 16), 12, 0),
            )
            .await;
            assert_eq!(a.status, StatusCode::OK, "{:?}", a.body);
            let widths = srv.backend.as_ref().unwrap().width_file().unwrap();
            let (end, dir, spec) = srv.shutdown().await;
            let rec = end.record.unwrap();
            assert!(widths.merge_run(&rec).unwrap() > 0);
            (rec, dir, spec)
        }
    };
    let (_, first, _) = serve_once("widths-first").await;
    assert!(!first.file(om_drive::run::FILE_WIDTH_SEEDS).exists());
    let left = std::fs::read(&file).unwrap();
    let (rec, second, spec) = serve_once("widths-second").await;
    let given = std::fs::read(second.file(om_drive::run::FILE_WIDTH_SEEDS)).unwrap();
    let given = om_drive::width::WidthSeeds::decode(&given).unwrap();
    assert!(!given.costs.is_empty());
    assert_ne!(
        rec.manifest.sched_policy,
        digest_of(SchedPolicy::FcfsLaneWidth)
    );
    assert_ne!(std::fs::read(&file).unwrap(), left, "nothing was merged");
    std::fs::remove_file(&file).unwrap();
    om_drive::verify_run(&second.0, rec.digest, &spec).unwrap();
}
