//! The admission rule over logs the scheduler and the edge's own writer made.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-seal).

use super::*;
use om_ir::lane::Lane;
use om_sched::abi::{PageRef, SnapRef};
use om_sched::determinism::Mode;
use om_sched::log::{sha256, Body, DecisionBody};
use om_sched::policy::FcfsLazyLru;
use om_sched::{
    Applied, PrefixIndex, Refusal, RefusalKind, Request, RequestSampling, SchedulerConfig,
    SchedulerCore,
};
use om_server::edge_log::{read_edge_log, EdgeWriter, Gated};
use om_server::engine::Asked;

struct Logs {
    core: SchedulerCore,
    inputs: InputLog,
    decisions: DecisionLog,
}

impl Logs {
    fn keep(&mut self, a: Applied) {
        self.inputs.push(a.input).unwrap();
        for d in a.decisions {
            self.decisions.push(d).unwrap();
        }
    }

    fn new() -> Logs {
        let cfg = SchedulerConfig {
            page_tokens: 4,
            page_count: 32,
            snapshot_count: 8,
            vocab_size: 512,
            has_recurrent: false,
            mode: Mode::Deterministic,
            max_running: 4,
            max_seqs_per_step: 8,
            token_budget: 16,
            prefill_chunk: 6,
            piece_tokens: None,
            prefix_cache: false,
            max_waiting: 64,
            spill_snapshots: false,
            checkpoint_stride: None,
            prompt_end_states: false,
            prefix_index: PrefixIndex::Pages,
            resume_value: false,
            byte_budget: None,
        };
        let pages = (0..32).map(|index| PageRef {
            index,
            generation: 1,
        });
        let snaps = (0..8).map(|index| SnapRef {
            index,
            generation: 1,
        });
        let (core, opened) =
            SchedulerCore::open(cfg, pages.collect(), snaps.collect(), Box::new(FcfsLazyLru))
                .unwrap();
        let mut logs = Logs {
            core,
            inputs: InputLog::new(),
            decisions: DecisionLog::new(),
        };
        logs.keep(opened);
        logs
    }

    fn submit(&mut self, id: u64, prompt: &[u32]) {
        let applied = self.core.apply(InputEvent::Submit(Request {
            id,
            prompt: prompt.to_vec(),
            max_new_tokens: 1,
            sampling: RequestSampling::Greedy,
            stop_tokens: Vec::new(),
            cache_salt: Vec::new(),
            deadline: None,
            lane: Lane::interactive(),
        }));
        self.keep(applied);
    }
}

/// An edge log with one frame for each `(ticket, prompt)`.
fn edge(name: &str, frames: &[(u64, &[u32])]) -> (PathBuf, EdgeLog) {
    let dir =
        std::env::temp_dir().join(format!("om-seal-admissions-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let mut w = EdgeWriter::create(&dir, Digest32([7; 32])).unwrap();
    for (k, (ticket, prompt)) in frames.iter().enumerate() {
        let asked = Asked {
            body: Digest32([1; 32]),
            gated: Gated::NoGate,
        };
        w.append(k as u64 + 1, *ticket, asked, prompt).unwrap();
    }
    let log = read_edge_log(&dir).unwrap();
    (dir, log)
}

fn check(name: &str, logs: &Logs, frames: &[(u64, &[u32])], closed: bool) -> Result<usize, String> {
    check_served(name, logs, frames, &[], closed)
}

fn check_served(
    name: &str,
    logs: &Logs,
    frames: &[(u64, &[u32])],
    served: &[u64],
    closed: bool,
) -> Result<usize, String> {
    let (dir, edge) = edge(name, frames);
    let served = served.iter().copied();
    let r = admissions(&dir, &edge, &logs.inputs, &logs.decisions, served, closed);
    std::fs::remove_dir_all(&dir).unwrap();
    r.map(|a| a.len()).map_err(|e| e.to_string())
}

#[test]
fn a_submit_the_scheduler_refused_has_no_frame_and_the_run_still_opens() {
    let mut logs = Logs::new();
    logs.submit(1, &[1, 2, 3]);
    // Token 9999 is outside the vocabulary: refused.
    logs.submit(2, &[9999]);
    assert!(logs
        .decisions
        .receipts()
        .iter()
        .any(|r| matches!(r.body().decision, Decision::Refused { .. })));
    assert_eq!(check("refused", &logs, &[(1, &[1, 2, 3])], true), Ok(1));
}

#[test]
fn an_admitted_request_and_its_frame_go_together() {
    let mut logs = Logs::new();
    logs.submit(1, &[1, 2, 3]);
    logs.submit(2, &[4]);
    let both: &[(u64, &[u32])] = &[(1, &[1, 2, 3]), (2, &[4])];
    assert_eq!(check("both", &logs, both, true), Ok(2));

    let lost = check("lost", &logs, &both[..1], true).unwrap_err();
    assert!(lost.contains("a frame was lost or cut"), "{lost}");
    assert_eq!(check("lost-open", &logs, &both[..1], false), Ok(2));

    let extra: &[(u64, &[u32])] = &[(1, &[1, 2, 3]), (2, &[4]), (3, &[5])];
    let never = check("extra", &logs, extra, true).unwrap_err();
    assert!(never.contains("never admitted"), "{never}");

    for closed in [true, false] {
        let other: &[(u64, &[u32])] = &[(1, &[1, 2, 3]), (2, &[5])];
        let e = check("other", &logs, other, closed).unwrap_err();
        assert!(e.contains("is not the prompt the edge recorded"), "{e}");
    }
}

/// The scheduler frees a ticket with its request, so a log can admit it again.
#[test]
fn a_ticket_admitted_twice_is_refused_by_name() {
    let mut logs = Logs::new();
    logs.submit(1, &[1, 2, 3]);
    let cancelled = logs.core.apply(InputEvent::Cancel { request: 1 });
    logs.keep(cancelled);
    logs.submit(1, &[1, 2, 3]);
    let said = check("twice", &logs, &[(1, &[1, 2, 3])], true).unwrap_err();
    assert!(said.contains("two requests under one ticket"), "{said}");
}

/// Whoever can write the decision log cannot pass a request that was taken
/// off as one that was refused.
#[test]
fn a_refusal_added_for_a_request_that_was_taken_hides_nothing() {
    let mut logs = Logs::new();
    logs.submit(1, &[1, 2, 3]);
    let of = |logs: &Logs, taken: bool| {
        logs.decisions
            .receipts()
            .iter()
            .map(|r| r.body().clone())
            .filter(|b| taken || !matches!(b.decision, Decision::Queued { .. }))
            .collect::<Vec<_>>()
    };
    let queued = of(&logs, true)
        .into_iter()
        .find(|b| matches!(b.decision, Decision::Queued { .. }))
        .unwrap();
    for taken in [true, false] {
        let mut bodies = of(&logs, taken);
        let refusal = Refusal::new(RefusalKind::QueueFull, 1, [1, 1, 0]);
        bodies.push(DecisionBody {
            decision: Decision::Refused { refusal },
            ..queued.clone()
        });
        let (mut bytes, mut head) = (DecisionLog::encode_header(), DecisionLog::new().head());
        for (seq, mut body) in bodies.into_iter().enumerate() {
            (body.seq, body.prev) = (seq as u64, head);
            let body = body.encode();
            head = sha256(&body);
            bytes.extend((body.len() as u32).to_le_bytes());
            bytes.extend(&body);
            bytes.extend(head.0);
        }
        let decisions = DecisionLog::decode_verified(&bytes, head).unwrap();
        let forged = Logs {
            core: Logs::new().core,
            inputs: InputLog::decode_verified(&logs.inputs.encode(), logs.inputs.head()).unwrap(),
            decisions,
        };
        let said = check_served("hidden", &forged, &[], &[1], true).unwrap_err();
        let why = if taken {
            "a frame was lost or cut"
        } else {
            "served a request the scheduler never took"
        };
        assert!(said.contains(why), "{said}");
    }
}
