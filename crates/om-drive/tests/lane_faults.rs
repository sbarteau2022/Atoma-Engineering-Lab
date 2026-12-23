//! Packet B1-LANE (ONE_MIND.md §8.4.15): planted faults at the binding's two
//! draft checks, on the reference CPU engine.
//!
//! - `map::engine_plan_with_drafts` passes a plan's drafts to the engine only
//!   when they are the draft lane's admitted proposal: one sequence, that
//!   sequence, exactly those tokens. Each other case is refused by name.
//!
//! The recorder's two draft refusals are planted in `src/lane.rs`
//! (`record_faults`), where the crate-private recorder is reachable.
//!
//! Provenance: written in this repository (2026-12-18, packet B1-LANE). No
//! source file is carried.

mod common;

use common::*;
use om_drive::map::{engine_plan, engine_plan_with_drafts, AdmittedDrafts};
use om_engine_ir::model::Dtype;
use om_engine_sys::engine::{Engine, PageId, PoolConfig};
use om_sched::abi::{PageRef, PlanLimits, Sampling, SeqStep, StepPlan};
use om_sched::determinism::Mode as DetMode;

const PT: u32 = 4;
const PAGES: u32 = 8;
const VOCAB: u32 = 260;

fn limits() -> PlanLimits {
    PlanLimits {
        page_tokens: PT,
        page_count: PAGES,
        snapshot_count: 0,
        vocab_size: VOCAB,
        has_recurrent: false,
    }
}

fn step(
    seq_id: u64,
    tokens: Vec<u32>,
    context: u32,
    pages: &[PageId],
    drafts: Vec<u32>,
) -> SeqStep {
    let rows = context + tokens.len() as u32 + drafts.len() as u32;
    SeqStep {
        seq_id,
        tokens,
        context_len: context,
        pages: pages[..rows.div_ceil(PT) as usize]
            .iter()
            .map(|p| PageRef {
                index: p.index,
                generation: p.generation,
            })
            .collect(),
        snapshot_in: None,
        snapshot_out: None,
        sample: Sampling::Greedy,
        drafts,
        emit_logits: false,
        embed_spans: Vec::new(),
    }
}

fn plan(plan_id: u64, seqs: Vec<SeqStep>) -> StepPlan {
    StepPlan::build(plan_id, DetMode::Deterministic, seqs, &limits()).unwrap()
}

#[test]
fn a_plans_drafts_reach_the_engine_only_as_the_admitted_proposal() {
    let f = Fixture::new(false);
    let mut engine = Engine::reference(
        &f.spec.model,
        Dtype::F32,
        f.identity.record().parts().weights.0,
        PoolConfig {
            page_tokens: PT,
            page_count: PAGES,
            snapshot_count: 0,
            max_in_flight: 1,
        },
    )
    .unwrap();
    let pages = engine.alloc_pages(PAGES).unwrap();
    let drafts = vec![7, 8];
    let one = plan(1, vec![step(1, vec![5], 6, &pages[..4], drafts.clone())]);
    let admitted = |seq_id, tokens| Some(AdmittedDrafts { seq_id, tokens });

    // The admitted proposal passes, with its drafts.
    let (_, d) = engine_plan_with_drafts(&one, admitted(1, &drafts)).unwrap();
    assert_eq!(d, drafts);
    // Drafts with no admitted proposal, or into the plain mapping, are the
    // plan field the binding has no field for.
    for e in [
        engine_plan_with_drafts(&one, None).unwrap_err(),
        engine_plan(&one).unwrap_err(),
    ] {
        let e = e.to_string();
        assert!(
            e.starts_with("drive.map:")
                && e.contains("the plan has drafts")
                && e.contains("drafts=2"),
            "{e}"
        );
    }
    // Another sequence's proposal, or other tokens.
    for (seq, tokens) in [(2u64, &drafts[..]), (1, &[7, 9][..]), (1, &[7][..])] {
        let e = engine_plan_with_drafts(&one, admitted(seq, tokens))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(
                "the plan's drafts are not the ones the draft lane's admitted proposal made"
            ) && e.contains(&format!("admitted_seq_id={seq}"))
                && e.contains(&format!("admitted={}", tokens.len())),
            "{e}"
        );
    }
    // A plan of two sequences.
    let two = plan(
        2,
        vec![
            step(1, vec![5], 6, &pages[..4], drafts.clone()),
            step(2, vec![1, 2, 3], 0, &pages[4..], Vec::new()),
        ],
    );
    let e = engine_plan_with_drafts(&two, admitted(1, &drafts))
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("drafts are verified for a plan of one sequence only") && e.contains("seqs=2"),
        "{e}"
    );
}
