//! The thread front: clients on four threads, one driver thread, one ordered
//! ingress. Every test runs under a 60 second watchdog.
//!
//! Provenance: written in this repository (first added in commit b9b5552,
//! 2026-12-13, "om-drive: the scheduler driver, with the regulator in shadow
//! and one set of four logs").

mod common;
use common::*;
use om_drive::{
    DriveError, Outcome, Service, ServiceHandle, ShutdownMode, SubmitError, SubmitSpec, TokenStream,
};
use om_ir::regulator::Mode;
use om_sched::record::{Decision, InputEvent};
use om_sched::types::{FinishReason, RequestSampling};
use om_sched::{FcfsLazyLru, RefusalKind};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::mpsc;
use std::time::Duration;

/// Runs `body` on a thread and fails the test if it takes over a minute (a
/// deadlock would otherwise hang the suite).
fn within_a_minute<T: Send + 'static>(name: &str, body: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    let h = std::thread::Builder::new()
        .name(name.to_string())
        .spawn(move || {
            let _ = tx.send(body());
        })
        .unwrap();
    match rx.recv_timeout(Duration::from_secs(60)) {
        Ok(v) => {
            h.join().unwrap();
            v
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("{name}: no result within 60 s (a deadlock?)")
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
        om_drive::verify_run(&rec.dir, rec.digest, &f.spec).unwrap();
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
        let r = within_a_minute("round", move || {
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

#[test]
fn a_dropped_stream_sends_a_cancel_down_the_same_ingress() {
    let f = Fixture::new(false);
    within_a_minute("drop", move || {
        let mut shape = big();
        shape.pages = 64;
        let svc = service(&f, shape, 4);
        let h = svc.handle();
        let mut stream = h.submit(spec(7, 8, 100)).unwrap();
        let ticket = stream.ticket();
        assert!(stream.next_token().is_some());
        drop(stream);
        let dir = Dir::new("thr-drop");
        let end = svc
            .shutdown(ShutdownMode::Drain, Some(&dir.file("run")))
            .unwrap();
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
            .unwrap();
        let cancel = events
            .iter()
            .position(|e| matches!(e, InputEvent::Cancel { request } if *request == ticket))
            .unwrap();
        assert!(submit < cancel, "the cancel follows the submit it answers");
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
        assert_eq!(reason, Some(FinishReason::Cancelled));
        // It never ran to its 100 tokens, and its pages went back.
        om_drive::verify_run(&rec.dir, rec.digest, &f.spec).unwrap();
    });
}

#[test]
fn cancel_shutdown_settles_every_live_stream_and_closes_the_door() {
    let f = Fixture::new(false);
    within_a_minute("shutdown", move || {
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
        )
        .unwrap();
    });
}

#[test]
fn a_service_dropped_without_shutdown_joins_its_thread_and_frees_its_clients() {
    let f = Fixture::new(false);
    within_a_minute("drop-service", move || {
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

#[test]
fn backpressure_is_typed_at_the_ingress_and_at_the_queue() {
    let f = Fixture::new(false);
    let (full, queue_full, accepted) = within_a_minute("backpressure", move || {
        let mut shape = big();
        shape.max_waiting = 4;
        let svc = service(&f, shape, 1);
        let threads: Vec<_> = (0..6u32)
            .map(|c| {
                let h = svc.handle();
                std::thread::spawn(move || {
                    let (mut full, mut queue_full, mut kept) = (0usize, 0usize, Vec::new());
                    for i in 0..60u32 {
                        match h.submit(spec(c * 100 + i + 1, 24, 12)) {
                            Ok(s) => kept.push(s),
                            Err(SubmitError::IngressFull) => full += 1,
                            Err(SubmitError::Rejected(DriveError::Refused(r))) => {
                                assert_eq!(r.kind, RefusalKind::QueueFull);
                                queue_full += 1;
                            }
                            Err(e) => panic!("{e}"),
                        }
                    }
                    (full, queue_full, kept)
                })
            })
            .collect();
        let (mut full, mut queue_full, mut kept) = (0, 0, Vec::new());
        for t in threads {
            let (a, b, k) = t.join().unwrap();
            full += a;
            queue_full += b;
            kept.extend(k);
        }
        let accepted = kept.len();
        drop(kept); // every stream cancels
        let end = svc.shutdown(ShutdownMode::Cancel, None).unwrap();
        assert_eq!(end.stats.submitted as usize, accepted);
        assert_eq!(end.stats.ended as usize, accepted);
        (full, queue_full, accepted)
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
    within_a_minute("cancel-answer", move || {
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
    within_a_minute("deadline", move || {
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
