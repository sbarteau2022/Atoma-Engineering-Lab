//! The engine's answers as the scheduler reads them, and the drafts a plan may
//! carry.
//!
//! Provenance: written in this repository (2026-12-29, planted faults of the
//! om-drive audit).

use om_drive::map::{classify, engine_plan_with_drafts, step_result, AdmittedDrafts, Failed};
use om_engine_sys::engine::{EngineRefusal, RunFailure, SeqReport, StepReport, Timeline};
use om_sched::abi::{
    PageRef, PlanLimits, Sampling, SeqStep, StepPlan, RT_INVALID_ARGUMENT, RT_OK, RT_STALE_REF,
};
use om_sched::determinism::Mode;

/// A plan of `n` decode rows, each with `drafts`.
fn plan(n: u64, drafts: &[u32]) -> StepPlan {
    let limits = PlanLimits {
        page_tokens: 16,
        page_count: 8,
        snapshot_count: 0,
        vocab_size: 260,
        has_recurrent: false,
    };
    let seqs = (0..n)
        .map(|i| SeqStep {
            seq_id: i + 1,
            tokens: vec![7],
            context_len: 1,
            pages: vec![PageRef {
                index: i as u32,
                generation: 1,
            }],
            snapshot_in: None,
            snapshot_out: None,
            sample: Sampling::Greedy,
            drafts: drafts.to_vec(),
            emit_logits: false,
            embed_spans: vec![],
        })
        .collect();
    StepPlan::build(1, Mode::Deterministic, seqs, &limits).unwrap()
}

#[test]
fn drafts_run_only_as_their_own_sequence_s_admitted_tokens() {
    let p = plan(1, &[5, 6]);
    let table: [(u64, &[u32], bool); 4] = [
        (1, &[5, 6], true),
        (2, &[5, 6], false),
        (1, &[5, 8], false),
        (1, &[5], false),
    ];
    for (seq_id, tokens, taken) in table {
        let got = engine_plan_with_drafts(&p, Some(AdmittedDrafts { seq_id, tokens }));
        match got {
            Ok((_, drafts)) => assert!(taken && drafts == tokens, "seq={seq_id} {tokens:?}"),
            Err(e) => assert!(
                !taken && e.to_string().contains("not the ones the draft lane"),
                "seq={seq_id} {tokens:?}: {e}"
            ),
        }
    }
}

/// The step's status is the first failing sequence's, in plan order.
#[test]
fn a_step_s_status_is_its_first_failing_sequence_s() {
    let table: [([i32; 3], i32); 4] = [
        ([RT_OK, RT_OK, RT_OK], RT_OK),
        ([RT_OK, RT_STALE_REF, RT_OK], RT_STALE_REF),
        ([RT_STALE_REF, RT_INVALID_ARGUMENT, RT_OK], RT_STALE_REF),
        (
            [RT_OK, RT_INVALID_ARGUMENT, RT_STALE_REF],
            RT_INVALID_ARGUMENT,
        ),
    ];
    for (rows, want) in table {
        let report = StepReport {
            plan_id: 1,
            status: want,
            failure: String::new(),
            seqs: rows
                .iter()
                .enumerate()
                .map(|(i, &status)| SeqReport {
                    seq_id: i as u64 + 1,
                    status,
                    tokens: if status == RT_OK { vec![7] } else { vec![] },
                    accepted_drafts: 0,
                    snapshot_out: None,
                })
                .collect(),
            logits: vec![],
            receipt_sha256: [0; 32],
            capture: None,
            tops: vec![],
            encode_ns: 0,
            gpu_ns: 0,
            timeline: Timeline {
                submit_ns: 0,
                start_ns: 0,
                exec_end_ns: 0,
                done_ns: 0,
            },
        };
        assert_eq!(step_result(&plan(3, &[]), &report).unwrap().status, want);
        let mut broken = report.clone();
        broken.seqs[1].accepted_drafts = 1;
        assert!(step_result(&plan(3, &[]), &broken).is_err());
        if want == RT_OK {
            broken.seqs.truncate(1);
            let p = plan(1, &[5, 6]);
            broken.seqs[0].accepted_drafts = 1;
            broken.seqs[0].tokens = vec![5, 7];
            step_result(&p, &broken).unwrap();
            broken.seqs[0].tokens[0] = 6;
            assert!(step_result(&p, &broken).is_err());
            broken.seqs[0].tokens.clear();
            assert!(step_result(&p, &broken).is_err());
        }
    }
}

/// Only a refusal that names a status ends the step alone.
#[test]
fn a_refusal_without_a_status_breaks_the_contract() {
    for (status, step) in [(RT_STALE_REF, true), (RT_OK, false)] {
        let failure = RunFailure::Engine(EngineRefusal {
            site: "submit",
            status,
            message: "refused".into(),
        });
        assert_eq!(
            matches!(classify(&failure), Failed::Step { .. }),
            step,
            "status={status}"
        );
    }
}
