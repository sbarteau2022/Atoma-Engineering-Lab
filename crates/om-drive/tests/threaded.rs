//! The thread front: clients on four threads, one driver thread, one ordered
//! ingress. Every test runs under a watchdog (`WATCHDOG`, three minutes). The
//! watchdog catches deadlocks; it is not a speed bound, because the full
//! workspace suite runs these tests beside every other test binary.
//!
//! Provenance: written in this repository (first added in commit b9b5552,
//! 2026-12-13, "om-drive: the scheduler driver, with the regulator in shadow
//! and one set of four logs").

mod common;
use common::*;
use om_drive::{
    DriveError, Outcome, Service, ServiceHandle, ShutdownMode, SubmitError, SubmitSpec, TokenStream,
};
use om_regulator::ir::regulator::Mode;
use om_sched::record::{Decision, InputEvent};
use om_sched::types::{FinishReason, RequestSampling};
use om_sched::{FcfsLazyLru, RefusalKind};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::mpsc;
use std::time::Duration;

/// How long a test body may run before it is called a deadlock. The whole
/// twenty-round test took 46 to 55 s on a loaded box, so a 60 s bound per test
/// sat too close to a slow but correct run.
const WATCHDOG: Duration = Duration::from_secs(180);

/// Runs `body` on a thread and fails the test if it takes longer than
/// `WATCHDOG` (a deadlock would otherwise hang the suite).
fn under_watchdog<T: Send + 'static>(name: &str, body: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    let h = std::thread::Builder::new()
        .name(name.to_string())
        .spawn(move || {
            let _ = tx.send(body());
        })
        .unwrap();
    match rx.recv_timeout(WATCHDOG) {
        Ok(v) => {
            h.join().unwrap();
            v
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("{name}: no result within {WATCHDOG:?} (a deadlock?)")
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            h.join().unwrap();
            panic!("{name}: the body panicked")
        }
    }
}

fn spec(seed: u32, len: u32, max_new: u32) -> SubmitSpec {
    SubmitSpec {
        prompt: prompt(seed, len),
        max_new_tokens: max_new,
        sampling: if seed.is_multiple_of(6) {
            RequestSampling::Seeded {
                seed: 500 + u64::from(seed),
                temperature: 0.8,
                top_p: 0.9,
                top_k: 40,
            }
        } else {
            RequestSampling::Greedy
        },
        stop_tokens: Vec::new(),
        cache_salt: Vec::new(),
        deadline: None,
        spans: None,
        // Packet SC-3: mixed lanes, so the replay checks below cover them.
        lane: om_sched::types::Lane {
            class: if seed.is_multiple_of(3) {
                om_sched::types::LaneClass::BACKGROUND
            } else {
                om_sched::types::LaneClass::INTERACTIVE
            },
            agent: std::num::NonZeroU64::new(u64::from(seed % 4)),
            workflow: std::num::NonZeroU64::new(7),
        },
    }
}

fn big() -> Shape {
    Shape {
        pages: 48,
        max_running: 4,
        max_seqs_per_step: 4,
        token_budget: 32,
        prefill_chunk: 8,
        max_waiting: 256,
        prefix_cache: true,
    }
}

fn service(f: &Fixture, shape: Shape, ingress: usize) -> Service {
    Service::spawn(
        drive_config(f, shape, Mode::Shadow),
        f.spec.clone(),
        f.identity.clone(),
        ingress,
    )
    .unwrap()
}

/// What a client saw of one request.
#[derive(Debug)]
enum Saw {
    /// Streamed tokens, the outcome.
    Whole(Vec<u32>, Outcome),
    /// The stream was dropped after at most one token.
    Dropped,
}

fn client(h: ServiceHandle, base: u32, n: u32) -> Vec<(u64, Saw)> {
    let mut streams: Vec<(u64, TokenStream, bool)> = Vec::new();
    for i in 0..n {
        let seed = base * 1000 + i;
        let s = spec(seed, 3 + (seed * 7) % 22, 2 + (seed * 3) % 7);
        let stream = loop {
            match h.submit(s.clone()) {
                Ok(t) => break t,
                Err(SubmitError::IngressFull) => std::thread::yield_now(),
                Err(e) => panic!("client {base}: {e}"),
            }
        };
        streams.push((stream.ticket(), stream, i % 9 == 4));
    }
    let mut out = Vec::new();
    for (ticket, mut stream, drop_early) in streams {
        if drop_early {
            // Take at most one token, then walk away.
            let _ = stream.next_token();
            drop(stream);
            out.push((ticket, Saw::Dropped));
        } else {
            let (tokens, outcome) = stream.collect();
            out.push((ticket, Saw::Whole(tokens, outcome)));
        }
    }
    out
}

struct Round {
    accepted: usize,
    dropped: usize,
    cancels_in_log: usize,
}

fn one_round(f: &Fixture, round: usize, with_verify_run: bool) -> Round {
    let svc = service(f, big(), 8);
    let handles: Vec<_> = (0..4)
        .map(|c| {
            let h = svc.handle();
            std::thread::spawn(move || client(h, c as u32 + 1, 50))
        })
        .collect();
    let per_client: Vec<Vec<(u64, Saw)>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    let tickets_of: Vec<Vec<u64>> = per_client
        .iter()
        .map(|v| v.iter().map(|(t, _)| *t).collect())
        .collect();
    let seen: Vec<(u64, Saw)> = per_client.into_iter().flatten().collect();
    let dir = Dir::new(&format!("thr-{round}"));
    let end = svc
        .shutdown(ShutdownMode::Drain, Some(&dir.file("run")))
        .unwrap();
    let rec = end.record.expect("a run was written");

    // Every ticket is distinct and every request answered once.
    let tickets: BTreeSet<u64> = seen.iter().map(|(t, _)| *t).collect();
    assert_eq!(seen.len(), 200);
    assert_eq!(tickets.len(), 200);
    assert_eq!(end.stats.submitted, 200);
    assert_eq!(
        end.stats.ended, 200,
        "exactly one outcome per accepted request"
    );
    let mut dropped = 0;
    for (ticket, saw) in &seen {
        match saw {
            Saw::Whole(tokens, Outcome::Completed(c)) => {
                assert_eq!(c.id, *ticket);
                assert!(
                    matches!(c.reason, FinishReason::Length | FinishReason::Stop),
                    "{c:?}"
                );
                assert_eq!(
                    &c.tokens, tokens,
                    "the stream carried the completion's tokens"
                );
            }
            Saw::Whole(_, other) => panic!("request {ticket}: {other:?}"),
            Saw::Dropped => dropped += 1,
        }
    }

    // The logs.
    let l = read_logs(&rec);
    let mut finished: BTreeMap<u64, u32> = BTreeMap::new();
    for r in l.decisions.receipts() {
        if let Decision::Finished { request, .. } = &r.body().decision {
            *finished.entry(*request).or_default() += 1;
        }
    }
    assert_eq!(finished.len(), 200);
    assert!(
        finished.values().all(|n| *n == 1),
        "one Finished per request"
    );
    assert_eq!(finished.keys().copied().collect::<BTreeSet<_>>(), tickets);

    // The input log is the ingress order: each client's tickets (increasing in
    // time, each acked before the next) are in order in the log.
    let mut position: BTreeMap<u64, usize> = BTreeMap::new();
    let mut cancels = 0;
    for (i, r) in l.inputs.receipts().iter().enumerate() {
        match &r.body().event {
            InputEvent::Submit(req) => {
                position.insert(req.id, i);
            }
            InputEvent::Cancel { .. } => cancels += 1,
            _ => {}
        }
    }
    assert_eq!(position.len(), 200);
    // Each client submitted its 50 requests in order, each acked before the
    // next, so its tickets (in submit order) must sit at increasing positions
    // of the input log: ingress order is log order.
    for (c, ts) in tickets_of.iter().enumerate() {
        assert_eq!(ts.len(), 50, "client {c}");
        let at: Vec<usize> = ts.iter().map(|t| position[t]).collect();
        assert!(
            at.windows(2).all(|w| w[0] < w[1]),
            "client {c}: submit order is log order: {at:?}"
        );
    }

    // The input log replays to the same decision log.
    om_sched::replay::verify(&l.inputs, &l.decisions, Box::new(FcfsLazyLru)).unwrap();
    if with_verify_run {
        om_drive::verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
    }
    Round {
        accepted: 200,
        dropped,
        cancels_in_log: cancels,
    }
}

#[test]
fn four_clients_two_hundred_requests_exactly_one_outcome_each_twenty_times() {
    let f = std::sync::Arc::new(Fixture::new(false));
    let mut cancels = 0;
    let mut dropped = 0;
    let t = std::time::Instant::now();
    for round in 0..20 {
        let f = f.clone();
        let r = under_watchdog("round", move || {
            // Fixture holds an Identity, Send; the round runs on its own thread.
            one_round(&f, round, round % 5 == 0)
        });
        assert_eq!(r.accepted, 200);
        assert!(
            r.cancels_in_log <= r.dropped,
            "a cancel in the log per dropped stream at most"
        );
        cancels += r.cancels_in_log;
        dropped += r.dropped;
    }
    println!("20 rounds of 4 clients x 50 requests in {:?}: dropped streams={dropped}, cancels in the logs={cancels}", t.elapsed());
    assert!(dropped >= 20 * 20);
    assert!(cancels > 0, "dropped streams cancelled");
}

/// One attempt at the dropped-stream case. `Some(true)` when the drop raced
/// ahead of the driver and a Cancel was logged; `Some(false)` when the driver
/// finished all 100 tokens first (then the drop owes no Cancel). Either way the
/// run is checked whole.
fn drop_once(f: &Fixture, attempt: usize) -> bool {
    let mut shape = big();
    shape.pages = 64;
    let svc = service(f, shape, 4);
    let h = svc.handle();
    let mut stream = h.submit(spec(7, 8, 100)).unwrap();
    let ticket = stream.ticket();
    assert!(stream.next_token().is_some());
    drop(stream);
    let dir = Dir::new(&format!("thr-drop-{attempt}"));
    let end = svc
        .shutdown(ShutdownMode::Drain, Some(&dir.file("run")))
        .unwrap();
    assert_eq!(end.stats.submitted, 1);
    assert_eq!(end.stats.ended, 1, "one outcome, cancelled or not");
    let rec = end.record.unwrap();
    let l = read_logs(&rec);
    let events: Vec<_> = l
        .inputs
        .receipts()
        .iter()
        .map(|r| r.body().event.clone())
        .collect();
    let submit = events
        .iter()
        .position(|e| matches!(e, InputEvent::Submit(r) if r.id == ticket))
        .expect("the submit is in the input log");
    let cancels: Vec<usize> = events
        .iter()
        .enumerate()
        .filter(|(_, e)| matches!(e, InputEvent::Cancel { request } if *request == ticket))
        .map(|(i, _)| i)
        .collect();
    assert!(
        cancels.len() <= 1,
        "a dropped stream sends one Cancel at most"
    );
    let reason = l
        .decisions
        .receipts()
        .iter()
        .find_map(|r| match &r.body().decision {
            Decision::Finished {
                request, reason, ..
            } if *request == ticket => Some(*reason),
            _ => None,
        });
    // The input log replays and the pages went back, in both cases.
    om_drive::verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
    match cancels.first() {
        Some(&cancel) => {
            assert!(submit < cancel, "the cancel follows the submit it answers");
            // The Cancel reached the scheduler either before the request ended
            // (it ends Cancelled) or after it ran out (the scheduler refuses it
            // as unknown and the request ended by Length).
            match reason {
                Some(FinishReason::Cancelled) => true,
                Some(FinishReason::Length) => false,
                other => panic!("attempt {attempt}: {other:?}"),
            }
        }
        None => {
            assert_eq!(
                reason,
                Some(FinishReason::Length),
                "attempt {attempt}: no Cancel was sent, so the request ran to its length"
            );
            false
        }
    }
}

// Under load the driver can finish all 100 tokens before the client's drop
// runs, and then no Cancel is owed: the test used to unwrap the Cancel's
// position and failed. Each attempt now checks whichever case happened, and the
// test asks that the cancel path be seen within a bounded number of attempts.
#[test]
fn a_dropped_stream_sends_a_cancel_down_the_same_ingress() {
    let f = Fixture::new(false);
    let attempts = under_watchdog("drop", move || {
        for attempt in 0..25 {
            if drop_once(&f, attempt) {
                return attempt + 1;
            }
        }
        panic!("no dropped stream raced ahead of its driver in 25 attempts");
    });
    println!("dropped-stream cancel seen on attempt {attempts}");
}

#[test]
fn cancel_shutdown_settles_every_live_stream_and_closes_the_door() {
    let f = Fixture::new(false);
    under_watchdog("shutdown", move || {
        let svc = service(&f, big(), 4);
        let h = svc.handle();
        let streams: Vec<_> = (0..12)
            .map(|i| h.submit(spec(i + 1, 10, 80)).unwrap())
            .collect();
        let dir = Dir::new("thr-cancel");
        let end = svc
            .shutdown(ShutdownMode::Cancel, Some(&dir.file("run")))
            .unwrap();
        assert_eq!(end.stats.submitted, 12);
        assert_eq!(end.stats.ended, 12);
        for s in streams {
            let (_, outcome) = s.collect();
            let Outcome::Completed(c) = outcome else {
                panic!("{outcome:?}")
            };
            assert_eq!(c.reason, FinishReason::Cancelled);
        }
        // The door is closed, typed.
        assert_eq!(h.submit(spec(99, 4, 2)).err(), Some(SubmitError::Closed));
        assert_eq!(h.tick(5).err(), Some(SubmitError::Closed));
        om_drive::verify_run(
            &end.record.as_ref().unwrap().dir,
            end.record.as_ref().unwrap().digest,
            &f.spec,
            None,
        )
        .unwrap();
    });
}

#[test]
fn a_service_dropped_without_shutdown_joins_its_thread_and_frees_its_clients() {
    let f = Fixture::new(false);
    under_watchdog("drop-service", move || {
        let svc = service(&f, big(), 4);
        let h = svc.handle();
        let streams: Vec<_> = (0..6)
            .map(|i| h.submit(spec(i + 1, 10, 80)).unwrap())
            .collect();
        drop(svc); // joins
        for s in streams {
            let (_, outcome) = s.collect();
            assert!(
                matches!(
                    outcome,
                    Outcome::Completed(_) | Outcome::DriverStopped { .. }
                ),
                "{outcome:?}"
            );
        }
        assert_eq!(h.submit(spec(1, 4, 2)).err(), Some(SubmitError::Closed));
    });
}

// Under full-suite load the six clients could spend all their attempts on a
// one-slot ingress the driver thread had no CPU to drain, and the scheduler's
// queue bound was never reached (QueueFull = 0, seen once). The clients now
// yield on IngressFull, as a real client would, and keep submitting until both
// refusals have been seen or a deadline passes. Every refusal is still checked
// for its type, and the stats must balance.
#[test]
fn backpressure_is_typed_at_the_ingress_and_at_the_queue() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    let f = Fixture::new(false);
    let (full, queue_full, accepted) = under_watchdog("backpressure", move || {
        let mut shape = big();
        shape.max_waiting = 4;
        let svc = service(&f, shape, 1);
        let seen_full = Arc::new(AtomicUsize::new(0));
        let seen_queue_full = Arc::new(AtomicUsize::new(0));
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        let threads: Vec<_> = (0..6u32)
            .map(|c| {
                let h = svc.handle();
                let (seen_full, seen_queue_full) = (seen_full.clone(), seen_queue_full.clone());
                std::thread::spawn(move || {
                    let mut kept = Vec::new();
                    let mut i = 0u32;
                    while seen_full.load(Ordering::SeqCst) == 0
                        || seen_queue_full.load(Ordering::SeqCst) == 0
                    {
                        assert!(
                            std::time::Instant::now() < deadline,
                            "client {c}: both refusals not seen within 60 s \
                             (IngressFull={}, QueueFull={})",
                            seen_full.load(Ordering::SeqCst),
                            seen_queue_full.load(Ordering::SeqCst)
                        );
                        i += 1;
                        match h.submit(spec(c * 100_000 + i, 24, 12)) {
                            Ok(s) => kept.push(s),
                            Err(SubmitError::IngressFull) => {
                                seen_full.fetch_add(1, Ordering::SeqCst);
                                std::thread::yield_now();
                            }
                            Err(SubmitError::Rejected(DriveError::Refused(r))) => {
                                assert_eq!(r.kind, RefusalKind::QueueFull, "{r:?}");
                                seen_queue_full.fetch_add(1, Ordering::SeqCst);
                            }
                            Err(e) => panic!("client {c}: {e}"),
                        }
                    }
                    kept
                })
            })
            .collect();
        let mut kept = Vec::new();
        for t in threads {
            kept.extend(t.join().unwrap());
        }
        let accepted = kept.len();
        drop(kept); // every stream cancels
        let end = svc.shutdown(ShutdownMode::Cancel, None).unwrap();
        assert_eq!(end.stats.submitted as usize, accepted);
        assert_eq!(end.stats.ended as usize, accepted);
        (
            seen_full.load(Ordering::SeqCst),
            seen_queue_full.load(Ordering::SeqCst),
            accepted,
        )
    });
    println!("backpressure: IngressFull={full} QueueFull={queue_full} accepted={accepted}");
    assert!(full > 0, "the one-slot ingress was full at least once");
    assert!(
        queue_full > 0,
        "the scheduler's queue bound refused at least once"
    );
}

// Audit F18: a cancel by ticket used to be sent and forgotten, so a ticket
// that was not live was refused in the decision log and nowhere the caller
// could see. The handle now waits for the scheduler's answer.
#[test]
fn a_cancel_by_ticket_gets_the_schedulers_answer_and_its_refusal() {
    let f = Fixture::new(false);
    under_watchdog("cancel-answer", move || {
        let svc = service(&f, big(), 4);
        let h = svc.handle();
        let live = h.submit(spec(1, 10, 120)).unwrap();
        let ticket = live.ticket();
        assert_eq!(h.cancel(ticket), Ok(()));
        let (_, outcome) = live.collect();
        let Outcome::Completed(c) = outcome else {
            panic!("{outcome:?}")
        };
        assert_eq!(c.reason, FinishReason::Cancelled);
        // The request has ended: the same ticket, and one never issued, are the
        // scheduler's typed refusal.
        for gone in [ticket, 9_999] {
            match h.cancel(gone) {
                Err(SubmitError::Rejected(DriveError::Refused(r))) => {
                    assert_eq!(r.kind, RefusalKind::UnknownRequest);
                    assert_eq!(r.request, gone);
                }
                other => panic!("{other:?}"),
            }
        }
        let dir = Dir::new("thr-cancel-answer");
        let end = svc
            .shutdown(ShutdownMode::Drain, Some(&dir.file("run")))
            .unwrap();
        // Both refusals are records as well.
        let l = read_logs(end.record.as_ref().unwrap());
        let refused = l
            .decisions
            .receipts()
            .iter()
            .filter(|r| {
                matches!(&r.body().decision, Decision::Refused { refusal }
                    if refusal.kind == RefusalKind::UnknownRequest)
            })
            .count();
        assert_eq!(refused, 2);
        assert_eq!(h.cancel(ticket), Err(SubmitError::Closed));
    });
}

// Audit F6: "no deadline or timeout anywhere". Through the thread front a
// request's deadline is a tick the client passes in on the ordered ingress; a
// request past it ends typed, one that is already past it is refused.
#[test]
fn a_deadline_is_a_tick_through_the_front_and_ends_the_request_typed() {
    let f = Fixture::new(false);
    under_watchdog("deadline", move || {
        let svc = service(&f, big(), 4);
        let h = svc.handle();
        let mut slow = spec(2, 10, 120);
        slow.deadline = Some(10);
        let stream = h.submit(slow).unwrap();
        let mut unbounded = spec(3, 10, 4);
        unbounded.deadline = None;
        let other = h.submit(unbounded).unwrap();
        h.tick(9).unwrap();
        h.tick(10).unwrap();
        let (_, outcome) = stream.collect();
        let Outcome::Completed(c) = outcome else {
            panic!("{outcome:?}")
        };
        assert_eq!(c.reason, FinishReason::Deadline);
        assert!(c.tokens.len() < 120, "it ended early");
        // A request with no deadline is not touched by the clock.
        let (_, outcome) = other.collect();
        let Outcome::Completed(c) = outcome else {
            panic!("{outcome:?}")
        };
        assert_eq!(c.reason, FinishReason::Length);
        // Time does not run backwards, and a deadline at or before now is refused.
        match h.tick(3) {
            Err(SubmitError::Rejected(DriveError::Refused(r))) => {
                assert_eq!(r.kind, RefusalKind::TickRegressed)
            }
            other => panic!("{other:?}"),
        }
        let mut late = spec(4, 6, 2);
        late.deadline = Some(10);
        match h.submit(late).err() {
            Some(SubmitError::Rejected(DriveError::Refused(r))) => {
                assert_eq!(r.kind, RefusalKind::DeadlinePassed)
            }
            other => panic!("{other:?}"),
        }
        svc.shutdown(ShutdownMode::Drain, None).unwrap();
    });
}

/// A plan of the pools `f`'s engine allocates in this shape.
fn planned(f: &Fixture, shape: Shape) -> om_drive::PlannedMemory {
    let cfg = drive_config(f, shape, Mode::Shadow);
    let mut driver = om_drive::Driver::open(cfg, &f.spec, f.identity.clone()).unwrap();
    let caps = driver.engine_mut().caps();
    om_drive::PlannedMemory {
        weights_bytes: 1,
        page_pool_bytes: caps.page_bytes * u64::from(caps.page_count),
        snapshot_store_bytes: caps.snapshot_bytes * u64::from(caps.snapshot_count),
        states_outside_pool_bytes: 1,
        working_reserve_bytes: 1,
    }
}

/// Packet AIN-11, the second layer. An engine whose pools are not the size
/// the plan divided the device by is not served, and both sizes are named.
#[test]
fn an_engine_with_other_pools_than_planned_is_refused() {
    under_watchdog("planned-pools", || {
        let f = Fixture::new(true);
        let plan = planned(&f, big());
        assert!(plan.page_pool_bytes > 0 && plan.snapshot_store_bytes > 0);
        let open = |memory| {
            Service::spawn_with(
                drive_config(&f, big(), Mode::Shadow),
                f.spec.clone(),
                f.identity.clone(),
                16,
                om_drive::SpawnOptions {
                    memory: Some(memory),
                    ..Default::default()
                },
            )
        };
        let served = open(plan).unwrap();
        assert_eq!(served.handle().memory().unwrap().readings(), 1);
        served.shutdown(ShutdownMode::Drain, None).unwrap();
        let mut pages = plan;
        pages.page_pool_bytes += 1;
        let mut states = plan;
        states.snapshot_store_bytes /= 2;
        for (wrong, pool, stated, engine) in [
            (
                pages,
                "page_pool",
                pages.page_pool_bytes,
                plan.page_pool_bytes,
            ),
            (
                states,
                "snapshot_store",
                states.snapshot_store_bytes,
                plan.snapshot_store_bytes,
            ),
        ] {
            let Err(e) = open(wrong) else {
                panic!("served a {pool} of another size");
            };
            let e = e.to_string();
            let both = format!("(pool={pool}, planned_bytes={stated}, engine_bytes={engine},");
            assert!(e.contains(&both), "{e}");
        }
    });
}

/// Packet AIN-8. What the watch has to say reaches the process's stderr once.
/// The run is made in a process of its own, whose stderr is read here.
#[test]
fn what_the_memory_watch_says_reaches_stderr() {
    const CHILD: &str = "OM_DRIVE_TEST_MEMORY_WATCH_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let f = Fixture::new(false);
        let svc = Service::spawn_with(
            drive_config(&f, big(), Mode::Shadow),
            f.spec.clone(),
            f.identity.clone(),
            16,
            om_drive::SpawnOptions {
                memory: Some(planned(&f, big())),
                ..Default::default()
            },
        )
        .unwrap();
        svc.shutdown(ShutdownMode::Drain, None).unwrap();
        // The line is written on a thread of its own: the parent ends this
        // process once it has it.
        std::thread::sleep(WATCHDOG);
        return;
    }
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "what_the_memory_watch_says_reaches_stderr",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let stderr = child.stderr.take().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        use std::io::BufRead as _;
        for line in std::io::BufReader::new(stderr)
            .lines()
            .map_while(Result::ok)
        {
            if line.starts_with("drive.memory: ") {
                let _ = tx.send(line);
            }
        }
    });
    let said = rx.recv_timeout(std::time::Duration::from_secs(30));
    let _ = child.kill();
    child.wait().unwrap();
    let said = said.expect("nothing was said");
    assert!(said.contains("(UNSUPPORTED)"), "{said}");
    assert!(rx.recv().is_err(), "said twice");
}

/// Packet AIN-8. A service given a memory plan reads its engine after each
/// step. The reference engine does not allocate through MLX and says so: that
/// stands in the report in the place of a figure, and no reply changes.
#[test]
fn the_memory_watch_changes_no_reply_and_names_an_engine_it_cannot_read() {
    under_watchdog("memory-watch", || {
        let plan = planned(&Fixture::new(false), big());
        let serve = |memory| {
            let f = Fixture::new(false);
            let svc = Service::spawn_with(
                drive_config(&f, big(), Mode::Shadow),
                f.spec.clone(),
                f.identity.clone(),
                16,
                om_drive::SpawnOptions {
                    memory,
                    ..Default::default()
                },
            )
            .unwrap();
            let h = svc.handle();
            let replies: Vec<_> = (1..=4)
                .map(|i| h.submit(spec(i, 9 + i, 6)).unwrap())
                .map(|mut s| {
                    (
                        std::iter::from_fn(|| s.next_token()).collect::<Vec<_>>(),
                        s.outcome(),
                    )
                })
                .collect();
            let watch = h.memory();
            let end = svc.shutdown(ShutdownMode::Drain, None).unwrap();
            if let Some(watch) = &watch {
                // One at open, one a step, one at shutdown.
                assert!(end.stats.steps > 1);
                assert_eq!(watch.readings(), 2 + end.stats.steps);
            }
            (replies, watch.map(|m| m.report().seen))
        };
        let (plain, none) = serve(None);
        let (watched, seen) = serve(Some(plan));
        assert_eq!(none, None);
        let why = seen.unwrap().unwrap_err();
        assert!(why.contains("(UNSUPPORTED)"), "{why}");
        assert_eq!(watched, plain);
        assert!(plain.iter().all(|r| r.0.len() == 6));
    });
}

/// A token stream read as an iterator and as a future gives the request's
/// tokens, the ones a stream collected whole gives.
#[test]
fn a_stream_read_one_token_at_a_time_gives_what_collecting_it_gives() {
    let f = Fixture::new(false);
    let service = Service::spawn(
        drive_config(&f, Shape::small(), Mode::Shadow),
        f.spec.clone(),
        f.identity.clone(),
        4,
    )
    .unwrap();
    let handle = service.handle();
    let ask = || {
        handle
            .submit(om_drive::SubmitSpec {
                prompt: prompt(1, 9),
                max_new_tokens: 5,
                sampling: om_sched::types::RequestSampling::Greedy,
                stop_tokens: Vec::new(),
                cache_salt: Vec::new(),
                deadline: None,
                spans: None,
                lane: om_sched::types::Lane::interactive(),
            })
            .unwrap()
    };
    let (whole, _) = ask().collect();
    assert_eq!(whole.len(), 5);
    assert_eq!(Iterator::collect::<Vec<u32>>(ask()), whole);
    let mut stream = ask();
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    let mut got = Vec::new();
    loop {
        let next = std::future::Future::poll(std::pin::pin!(stream.recv()), &mut cx);
        match next {
            std::task::Poll::Ready(Some(t)) => got.push(t),
            std::task::Poll::Ready(None) => break,
            std::task::Poll::Pending => std::thread::yield_now(),
        }
    }
    assert_eq!(got, whole);
    service.shutdown(ShutdownMode::Drain, None).unwrap();
}
