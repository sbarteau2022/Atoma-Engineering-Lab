//! Packet SC-7 (G-WIRE): the scheduler policies reach the served path.
//! `om-server --engine reference --sched-policy P`, end to end over loopback
//! sockets: interactive and background requests over `/v1/generate` with
//! the `lane` member, every reply the tokens the driver makes for it, and
//! the written run record naming the policy by digest and verifying through
//! `verify_run`. Packet PB-1: the background requests share a system prefix
//! on a pool too small to keep every one's own tail, so every policy's
//! eviction rule is asked, and the scheduler's counters at shutdown show it.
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

/// The policy's digest as the record names it under the server's regulator
/// (shadow: the plain policy's digest).
fn digest_of(p: SchedPolicy) -> om_ir::digest::Digest32 {
    match p {
        SchedPolicy::FcfsLazyLru => om_sched::policy::policy_digest(&om_sched::FcfsLazyLru),
        SchedPolicy::FcfsReuse => om_sched::policy::policy_digest(&om_sched::policy::FcfsReuse),
        SchedPolicy::FcfsLane => om_sched::policy::policy_digest(&om_sched::FcfsLane),
        SchedPolicy::FcfsPrefixDepth => {
            om_sched::policy::policy_digest(&om_sched::policy::FcfsPrefixDepth)
        }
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
///
/// Packet PB-1: ten background requests share a 48-token system prefix
/// (three pages of 16) and each adds 16 tokens of its own. On 12 pages with
/// two running, the prefix and ten cached tails (13 pages) do not fit, so
/// every policy evicts; the replies are still the driver's tokens for each
/// request alone, whatever was evicted.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_served_run_under_each_policy_answers_and_its_record_verifies() {
    let plain = ReferenceConfig::default();
    let system = prompt(9, 48);
    let background: Vec<(Vec<u32>, u32)> = (0..10u32)
        .map(|i| {
            let mut p = system.clone();
            p.extend(prompt(10 + i, 16));
            (p, 12)
        })
        .collect();
    let interactive = (prompt(40, 8), 6);
    for p in [
        SchedPolicy::FcfsLazyLru,
        SchedPolicy::FcfsReuse,
        SchedPolicy::FcfsLane,
        SchedPolicy::FcfsLaneWidth,
        SchedPolicy::FcfsPrefixDepth,
    ] {
        let cfg = ReferenceConfig {
            sched_policy: p,
            max_running: 2,
            pages: 12,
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
        // Packet PB-1: the eviction rule was asked, and the counters agree.
        let s = end.sched;
        assert!(s.evicted_pages > 0, "{}: no eviction: {s:?}", p.name());
        assert!(
            s.prefix_hit_tokens > 0,
            "{}: no prefix hit: {s:?}",
            p.name()
        );
        assert!(
            s.evicted_hit_pages <= s.evicted_pages,
            "{}: {s:?}",
            p.name()
        );
        let rec = end.record.unwrap();
        assert_eq!(rec.manifest.sched_policy, digest_of(p), "{}", p.name());
        verify(&dir.0, rec.digest, &spec).unwrap_or_else(|e| panic!("{}: {e}", p.name()));
    }
}

/// One run of the width policy over the file, serving `requests` requests
/// one at a time (so every step holds one row), written and not yet merged.
async fn served_widths(
    name: &str,
    file: &std::path::Path,
    requests: u32,
) -> (
    om_server::width_store::WidthFile,
    om_drive::RunRecord,
    Dir,
    om_drive::EngineSpec,
) {
    let cfg = ReferenceConfig {
        sched_policy: SchedPolicy::FcfsLaneWidth,
        width_costs: Some(file.to_path_buf()),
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
    for _ in 0..requests {
        let a = post_json(
            Version::HTTP_2,
            srv.addr,
            "/v1/generate",
            &body(&prompt(7, 16), 12, 0),
        )
        .await;
        assert_eq!(a.status, StatusCode::OK, "{:?}", a.body);
    }
    let widths = srv.backend.as_ref().unwrap().width_file().unwrap();
    let (end, dir, spec) = srv.shutdown().await;
    (widths, end.record.unwrap(), dir, spec)
}

/// Packet INT-4: the backend seeds its run from the width-cost file, and a
/// written run is merged into it. The second run verifies with the file gone.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_served_run_starts_from_the_widths_an_earlier_one_measured() {
    let store = Dir::new("widths-store");
    let file = store.file("widths");
    let (widths, rec, first, _) = served_widths("widths-first", &file, 1).await;
    assert!(widths.merge_run(&rec).unwrap() > 0);
    assert!(!first.file(om_drive::run::FILE_WIDTH_SEEDS).exists());
    let left = std::fs::read(&file).unwrap();
    let (widths, rec, second, spec) = served_widths("widths-second", &file, 1).await;
    assert!(widths.merge_run(&rec).unwrap() > 0);
    let given = std::fs::read(second.file(om_drive::run::FILE_WIDTH_SEEDS)).unwrap();
    let given = om_drive::width::WidthSeeds::decode(&given).unwrap();
    assert!(!given.costs.is_empty());
    assert_ne!(
        rec.manifest.sched_policy,
        digest_of(SchedPolicy::FcfsLaneWidth)
    );
    assert_ne!(std::fs::read(&file).unwrap(), left, "nothing was merged");
    std::fs::remove_file(&file).unwrap();
    verify(&second.0, rec.digest, &spec).unwrap();
}

/// A merge weighs the run against the stored history, keeps the widths the
/// run did not measure, and a run that measured nothing writes no file.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn merging_a_run_keeps_what_it_did_not_measure() {
    use om_intel::{CalibrationStore, DeviceFingerprint, EngineDigest, WeightsDigest, WidthRecord};
    let store = Dir::new("widths-merge");
    let file = store.file("widths");

    let (widths, rec, _dir, _) = served_widths("widths-idle", &file, 0).await;
    assert_eq!(widths.merge_run(&rec).unwrap(), 0);
    assert!(!file.exists(), "a run that measured nothing wrote a file");

    let (identity, _) = attached(&checkpoint("widths-key", 260));
    let fingerprint = DeviceFingerprint::of(&om_engine_sys::describe().unwrap(), None).unwrap();
    let engine = EngineDigest::of(om_engine_sys::ENGINE_BUILD).unwrap();
    let model = WeightsDigest(identity.record().parts().weights.0);
    let registry = om_intel::kernels::Registry::shipped().unwrap();
    let mut held = CalibrationStore::new(fingerprint, engine, model, &registry);
    // A cost no reference step comes near, over more steps than count.
    const OLD: u64 = 1_000_000_000_000;
    let unmeasured = WidthRecord {
        width: 4,
        ns_per_row: 777,
        samples: 5,
    };
    held.insert_width(WidthRecord {
        width: 1,
        ns_per_row: OLD,
        samples: 1_000,
    })
    .unwrap();
    held.insert_width(unmeasured).unwrap();
    std::fs::write(&file, held.encode()).unwrap();

    let (widths, rec, _dir, _) = served_widths("widths-merge-run", &file, 1).await;
    let run = om_drive::run::width_costs(&rec.dir, &rec.manifest).unwrap();
    assert_eq!(run.len(), 1);
    assert_eq!((run[0].rows, widths.merge_run(&rec).unwrap()), (1, 1));
    let bytes = std::fs::read(&file).unwrap();
    let after =
        CalibrationStore::decode_for(&bytes, fingerprint, engine, model, &registry).unwrap();
    let after: Vec<WidthRecord> = after.widths().copied().collect();
    let n = u128::from(run[0].count);
    let sum = u128::from(OLD) * 64 + u128::from(run[0].mean_ns_per_row) * n;
    let merged = WidthRecord {
        width: 1,
        ns_per_row: (sum / (64 + n)) as u64,
        samples: 64,
    };
    assert_eq!(after, [merged, unmeasured]);
}
