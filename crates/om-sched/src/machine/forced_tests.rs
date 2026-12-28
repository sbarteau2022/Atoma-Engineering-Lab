//! Packet SYS-1 (RELAY-2, ONE_MIND.md §8.4.50): teacher forcing.
//!
//! Provenance: written in this repository (2026-12-24). The engine is the
//! scripted engine of [`super::support`]: input data for a pure state
//! machine, not evidence about any engine. Its token is never the forced
//! one (the forced reply is chosen above the scripted range), so a test that
//! sees a forced token in a plan or a completion saw the core commit it.

use super::support::*;
use super::*;
use crate::replay::verify;

/// A forced reply the scripted engine never returns (it answers 1..=500).
fn reply(n: u32) -> Vec<u32> {
    (0..n).map(|k| 501 + k).collect()
}

fn forced(id: u64, prompt: Vec<u32>, tokens: Vec<u32>) -> Request {
    Request {
        max_new_tokens: tokens.len() as u32,
        sampling: RequestSampling::Forced(tokens),
        ..req(id, prompt, 1)
    }
}

// The completion is the forced reply, and every step after the first feeds
// the forced token back, never the engine's.
#[test]
fn a_forced_request_commits_the_forced_reply_and_feeds_it_back() {
    let mut s = session(cfg(false, true));
    let want = reply(7);
    s.submit(forced(1, vec![10, 11, 12, 13, 14], want.clone()))
        .unwrap();
    s.submit(req(2, vec![20, 21, 22], 5)).unwrap();
    let mut fed: Vec<u32> = Vec::new();
    let (done, _) = run(&mut s, |plan| {
        for (i, q) in plan.seqs().iter().enumerate() {
            if q.seq_id == 1 && q.context_len >= 5 {
                let lo = plan.cu_seqlens()[i] as usize;
                fed.push(plan.tokens()[lo]);
            }
        }
        scripted_answers(plan)
    });
    let one = done.iter().find(|c| c.id == 1).unwrap();
    assert_eq!(one.tokens, want);
    assert_eq!(one.reason, FinishReason::Length);
    // Positions 5.. are fed the forced tokens but the last (never fed back).
    assert_eq!(fed, want[..want.len() - 1].to_vec());
    // The request beside it is untouched: the scripted engine's tokens.
    let two = done.iter().find(|c| c.id == 2).unwrap();
    assert!(two.tokens.iter().all(|&t| (1..=500).contains(&t)));
}

// The submit is in the input log with its forced reply, and a replay of the
// log makes the same decisions.
#[test]
fn the_input_log_holds_the_forced_reply_and_replays() {
    let mut s = session(cfg(false, true));
    s.submit(forced(3, vec![1, 2, 3, 4], reply(4))).unwrap();
    let _ = run(&mut s, scripted_answers);
    let bytes = s.input_log().encode();
    let back = crate::log::InputLog::decode_verified(&bytes, s.input_log().head()).unwrap();
    assert_eq!(back.encode(), bytes);
    let has = back.receipts().iter().any(|r| {
        matches!(&r.body().event, crate::record::InputEvent::Submit(q)
            if q.sampling == RequestSampling::Forced(reply(4)))
    });
    assert!(has, "the forced submit is not in the input log");
    verify(
        s.input_log(),
        s.decision_log(),
        Box::new(crate::policy::FcfsLazyLru),
    )
    .unwrap();
}

// A forced reply whose length is not max_new_tokens, that holds a token
// outside the vocabulary, or a stop token before its end, is refused by name.
#[test]
fn a_malformed_forced_reply_is_refused() {
    let mut s = session(cfg(false, true));
    let mut short = forced(4, vec![1, 2], reply(3));
    short.max_new_tokens = 4;
    let e = s.submit(short).unwrap_err();
    assert_eq!(e.kind, RefusalKind::ForcedReply);
    assert_eq!(e.detail, [3, 4, 0]);
    let e = s.submit(forced(5, vec![1, 2], vec![7, 512])).unwrap_err();
    assert_eq!(e.kind, RefusalKind::ForcedReply);
    assert_eq!(e.detail[2], 512);
    let mut stop_early = forced(6, vec![1, 2], vec![9, 8, 9]);
    stop_early.stop_tokens = vec![9];
    let e = s.submit(stop_early).unwrap_err();
    assert_eq!(e.kind, RefusalKind::ForcedReply);
    // A stop token as the last forced token is the reply's own end.
    let mut stop_last = forced(7, vec![1, 2], vec![8, 8, 9]);
    stop_last.stop_tokens = vec![9];
    s.submit(stop_last).unwrap();
}

// No step of a forced request is planned ahead: the engine would feed its
// own token back where the forced one belongs.
// The same request greedy is planned ahead (the control), so the count of
// zero is the forcing's doing and not the configuration's.
#[test]
fn a_forced_request_is_never_planned_ahead() {
    let aheads = |r: Request| {
        let mut s = session(cfg(false, true));
        s.submit(r).unwrap();
        let mut queue: VecDeque<StepPlan> = VecDeque::new();
        let mut ahead = 0;
        for _ in 0..200 {
            if queue.is_empty() {
                match s.next_step().unwrap() {
                    Some(p) => queue.push_back(p),
                    None => break,
                }
            }
            if queue.len() == 1 {
                if let Some(p) = s.next_step_ahead().unwrap() {
                    ahead += 1;
                    queue.push_back(p);
                }
            }
            let p = queue.pop_front().unwrap();
            let a = scripted_answers(&p);
            s.complete_step(result_of(&p, &a)).unwrap();
        }
        assert!(s.is_idle());
        ahead
    };
    let control = Request {
        sampling: RequestSampling::Greedy,
        ..forced(8, vec![1, 2, 3], reply(6))
    };
    assert!(aheads(control) > 0, "the control is never planned ahead");
    assert_eq!(aheads(forced(8, vec![1, 2, 3], reply(6))), 0);
}

// A preemption puts the request back with what it has generated in its
// prompt; the forced reply goes on from there, not from its first token.
#[test]
fn a_preempted_forced_request_goes_on_where_its_reply_stood() {
    let mut c = cfg(false, true);
    c.page_count = 6;
    let mut s = session(c);
    let want = [reply(10), reply(10)];
    s.submit(forced(1, vec![10, 11, 12, 13, 14], want[0].clone()))
        .unwrap();
    s.submit(forced(2, vec![20, 21, 22, 23, 24], want[1].clone()))
        .unwrap();
    let (done, _) = run(&mut s, scripted_answers);
    assert!(s.core().stats().preemptions > 0, "nothing was preempted");
    assert_eq!(done.len(), 2);
    for d in &done {
        assert_eq!(d.tokens, reply(10), "request {}", d.id);
    }
}
