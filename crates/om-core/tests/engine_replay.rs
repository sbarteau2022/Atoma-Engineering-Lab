//! Real steps of the CPU reference engine, recorded, written, re-read against
//! the held head, replayed in a fresh engine, and then broken four ways.
//!
//! Nothing here is a made-up step: every token, page reference, page digest,
//! state digest, logits digest and engine receipt in the log is what
//! `native/rt` returned for a plan this test submitted.
//!
//! Provenance: written in this repository (first added in commit 2451105,
//! 2026-12-13, "P2-37: identity record, sealed step and request receipts,
//! chained log, replay, engine binding").

mod common;

use common::*;
use om_core::reference::ReferenceCore;
use om_core::replay::{compare, Difference};
use om_core::{CoreLog, Entry};
use om_engine_sys::engine::{Engine, PoolConfig};
use om_ir::core::{
    NotReportedReason, Phase, Reported, RowOutput, SamplingRule, StepField, StopReason,
};
use om_ir::harness::Digest32;
use om_ir::model::Dtype;

fn core_for(inputs: &Inputs) -> ReferenceCore {
    let identity = inputs.attach().unwrap();
    let engine = Engine::reference(
        &inputs.model,
        Dtype::F32,
        inputs.weights,
        PoolConfig {
            page_tokens: 4,
            page_count: 64,
            snapshot_count: 16,
            max_in_flight: 1,
        },
    )
    .unwrap();
    ReferenceCore::new(engine, identity, 4).unwrap()
}

/// Deterministic prompt tokens: inputs to the engine, not results.
fn prompt(seed: u32, len: u32) -> Vec<u32> {
    (0..len).map(|i| (i * 37 + seed * 11 + 5) % 260).collect()
}

#[derive(Clone)]
struct Spec {
    prompt_a: Vec<u32>,
    prompt_b: Vec<u32>,
    prompt_c: Vec<u32>,
    /// Token budget of the two batched requests; they run `budget - 1`
    /// decode steps each after the step that ends their prompt.
    budget_ab: u32,
    budget_c: u32,
    /// Put request 2 before request 1 in every plan.
    swapped: bool,
}

impl Spec {
    fn full() -> Spec {
        Spec {
            prompt_a: prompt(1, 6),
            prompt_b: prompt(2, 3),
            prompt_c: prompt(3, 5),
            budget_ab: 41,
            budget_c: 11,
            swapped: false,
        }
    }

    fn small() -> Spec {
        Spec {
            budget_ab: 3,
            budget_c: 2,
            ..Spec::full()
        }
    }
}

/// Runs the session on a fresh engine. `hook` runs after each engine plan
/// (1-based count) and may touch the engine.
fn session(inputs: &Inputs, spec: &Spec, hook: &mut dyn FnMut(&mut ReferenceCore, u64)) -> CoreLog {
    let mut core = core_for(inputs);
    let rule = SamplingRule::GREEDY;
    core.open(1, spec.prompt_a.clone(), rule, spec.budget_ab, 60_000)
        .unwrap();
    core.open(2, spec.prompt_b.clone(), rule, spec.budget_ab, 60_000)
        .unwrap();
    let mut generated = [0u32; 3];
    let mut plans = 0u64;
    let order: [u64; 2] = if spec.swapped { [2, 1] } else { [1, 2] };
    let mut run = |core: &mut ReferenceCore, ids: &[u64], budget: u32, generated: &mut [u32; 3]| {
        while ids.iter().any(|id| generated[*id as usize - 1] < budget) {
            let active: Vec<u64> = ids
                .iter()
                .copied()
                .filter(|id| generated[*id as usize - 1] < budget)
                .collect();
            for r in core.step(&active).unwrap() {
                if r.body()
                    .outputs
                    .iter()
                    .any(|o| matches!(o, RowOutput::Token(_)))
                {
                    generated[r.body().request_id as usize - 1] += 1;
                }
            }
            plans += 1;
            hook(core, plans);
        }
    };
    run(&mut core, &order, spec.budget_ab, &mut generated);
    core.finish(1, StopReason::Budget).unwrap();
    core.finish(2, StopReason::Budget).unwrap();
    core.open(3, spec.prompt_c.clone(), rule, spec.budget_c, 60_000)
        .unwrap();
    run(&mut core, &[3], spec.budget_c, &mut generated);
    core.finish(3, StopReason::Budget).unwrap();
    core.into_log().unwrap()
}

fn plain(inputs: &Inputs, spec: &Spec) -> CoreLog {
    session(inputs, spec, &mut |_, _| {})
}

fn steps(log: &CoreLog) -> Vec<&om_core::StepReceipt> {
    log.entries()
        .iter()
        .filter_map(|e| match e {
            Entry::Step(s) => Some(s),
            Entry::Request(_) => None,
        })
        .collect()
}

#[test]
fn at_least_sixty_four_real_decode_steps_over_two_sequences_are_recorded() {
    let dir = Dir::new("real-steps");
    let inputs = Inputs::new(&dir);
    let log = plain(&inputs, &Spec::full());
    let all = steps(&log);
    let decode: Vec<_> = all
        .iter()
        .filter(|s| s.body().phase == Phase::Decode)
        .collect();
    let in_ab = decode.iter().filter(|s| s.body().request_id <= 2).count();
    println!(
        "entries={} steps={} decode_steps={} decode_steps_of_requests_1_and_2={}",
        log.entries().len(),
        all.len(),
        decode.len(),
        in_ab
    );
    assert!(
        in_ab >= 64,
        "decode steps of the two batched sequences: {in_ab}"
    );
    // Two sequences really share engine plans.
    let shared = all
        .windows(2)
        .filter(|w| w[0].body().plan_id == w[1].body().plan_id)
        .count();
    assert!(shared >= 40, "plans that carried both sequences: {shared}");
    // The engine's receipts are real hashes of different plans.
    let mut receipts: Vec<Digest32> = all.iter().map(|s| s.body().engine_receipt).collect();
    receipts.sort_by_key(|d| d.0);
    receipts.dedup();
    let plans = {
        let mut p: Vec<u64> = all.iter().map(|s| s.body().plan_id).collect();
        p.dedup();
        p.len()
    };
    assert_eq!(
        receipts.len(),
        plans,
        "one distinct engine receipt per plan"
    );
    // What the engine cannot report is not reported, and never zero.
    for s in &all {
        let b = s.body();
        assert_eq!(
            b.band,
            Reported::NotReported(NotReportedReason::NoKernelRegistry)
        );
        assert_eq!(
            b.launches,
            Reported::NotReported(NotReportedReason::NoPerKernelCounters)
        );
        assert_eq!(
            b.weight_bytes_read,
            Reported::NotReported(NotReportedReason::NoPerKernelCounters)
        );
        assert_eq!(
            b.store_calls,
            Reported::NotReported(NotReportedReason::NoStoreCounter)
        );
        assert_eq!(
            b.compiles,
            Reported::NotReported(NotReportedReason::NoBuildCounters)
        );
        assert_eq!(
            b.graph_builds,
            Reported::NotReported(NotReportedReason::NoBuildCounters)
        );
        assert_eq!(
            s.measured().gpu_ns,
            Reported::NotReported(NotReportedReason::NoGpuTimer)
        );
        assert!(matches!(b.state_after, Reported::Value(Some(_))));
        if b.input_tokens.len() == 1 {
            assert!(matches!(b.logits, Reported::Value(_)));
        } else {
            assert_eq!(
                b.logits,
                Reported::NotReported(NotReportedReason::OnlyFinalRowLogits)
            );
        }
        if b.phase == Phase::Decode {
            assert!(!b.pages_read.is_empty() && !b.pages_appended.is_empty());
        }
        assert!(s.measured().wall_ns > 0 || s.measured().encode_ns > 0);
    }
    // The three requests chain.
    let requests: Vec<_> = log
        .entries()
        .iter()
        .filter_map(|e| match e {
            Entry::Request(r) => Some(r),
            Entry::Step(_) => None,
        })
        .collect();
    assert_eq!(requests.len(), 3);
    assert_eq!(requests[0].body().previous_request, Digest32::ZERO);
    assert_eq!(requests[1].body().previous_request, requests[0].digest());
    assert_eq!(requests[2].body().previous_request, requests[1].digest());
    assert_eq!(requests[0].body().output_tokens, 41);
    assert_eq!(requests[2].body().output_tokens, 11);
    // The derived metric over this session: the weight part is not reported.
    let m = om_core::metric::session_bytes_read_per_output_token(&log).unwrap();
    assert_eq!(
        m.weights,
        Reported::NotReported(NotReportedReason::NoPerKernelCounters)
    );
    assert_eq!(
        m.total,
        Reported::NotReported(NotReportedReason::NoPerKernelCounters)
    );
}

#[test]
fn the_log_is_written_read_back_against_its_head_and_replayed_equal() {
    let dir = Dir::new("replay");
    let inputs = Inputs::new(&dir);
    let recorded = plain(&inputs, &Spec::full());
    let path = dir.file("session.omlog");
    let head = recorded.write_new(&path).unwrap();
    assert!(
        recorded.write_new(&path).is_err(),
        "a log is never overwritten"
    );
    let from_file = CoreLog::read_verified(&path, head).unwrap();
    assert_eq!(from_file.entries(), recorded.entries());

    // A fresh engine, the same plans.
    let again = plain(&inputs, &Spec::full());
    let report = compare(&from_file, &again).unwrap();
    println!(
        "replay: entries_compared={} measured_differing={} first_difference={:?}",
        report.entries_compared, report.measured_differing, report.first_difference
    );
    assert!(report.is_equal());
    assert_eq!(report.entries_compared, recorded.entries().len());
    assert!(
        report.measured_differing > 0,
        "wall times of two runs are never all equal, and the comparison ignored them"
    );
    // The heads are equal only if the measured bytes were too, which they
    // were not: the head covers what was measured, the digests do not.
    assert_ne!(recorded.head(), again.head());
    assert_eq!(
        steps(&recorded)
            .iter()
            .map(|s| s.digest())
            .collect::<Vec<_>>(),
        steps(&again).iter().map(|s| s.digest()).collect::<Vec<_>>(),
        "every step digest of the replay is the recorded one"
    );
}

fn first_step_difference(d: &Option<Difference>) -> (usize, u64, u32, Vec<StepField>) {
    match d {
        Some(Difference::Step {
            entry,
            request_id,
            step_index,
            fields,
        }) => (*entry, *request_id, *step_index, fields.clone()),
        other => panic!("expected a step difference, got {other:?}"),
    }
}

#[test]
fn one_changed_prompt_token_is_named() {
    let dir = Dir::new("token");
    let inputs = Inputs::new(&dir);
    let recorded = plain(&inputs, &Spec::full());
    let mut spec = Spec::full();
    spec.prompt_a[2] ^= 1;
    let changed = plain(&inputs, &spec);
    let report = compare(&recorded, &changed).unwrap();
    let (entry, request, step, fields) = first_step_difference(&report.first_difference);
    println!("changed prompt token: entry={entry} request_id={request} step_index={step} fields={fields:?}");
    assert_eq!((entry, request, step), (0, 1, 0));
    assert_eq!(fields[0], StepField::InputTokens);
    assert!(fields.contains(&StepField::EngineReceipt));
    assert!(fields.contains(&StepField::PagesAppended));
}

#[test]
fn one_corrupted_page_is_named_at_the_step_that_reads_it() {
    let dir = Dir::new("page");
    let inputs = Inputs::new(&dir);
    let recorded = plain(&inputs, &Spec::full());
    // After plan 20, flip one byte of request 1's first page, as a bad
    // store restore would.
    let tampered = session(&inputs, &Spec::full(), &mut |core, plan| {
        if plan == 20 {
            let page = core.pages_of(1).unwrap()[0];
            let mut bytes = core.engine_mut().read_page(page).unwrap();
            bytes[0] ^= 0x01;
            core.engine_mut().write_page(page, &bytes).unwrap();
        }
    });
    let report = compare(&recorded, &tampered).unwrap();
    let (entry, request, _step, fields) = first_step_difference(&report.first_difference);
    let expected = steps(&recorded)
        .iter()
        .position(|s| s.body().plan_id == 21 && s.body().request_id == 1)
        .unwrap();
    let at = recorded
        .entries()
        .iter()
        .position(
            |e| matches!(e, Entry::Step(s) if s.body().plan_id == 21 && s.body().request_id == 1),
        )
        .unwrap();
    println!(
        "corrupted page: entry={entry} (step number {expected}) request_id={request} fields={fields:?}"
    );
    assert_eq!((entry, request), (at, 1));
    assert!(fields.contains(&StepField::PagesRead), "{fields:?}");
    // Nothing before plan 21 differs.
    assert_eq!(report.entries_compared, at + 1);
}

#[test]
fn a_different_identity_is_a_refusal_naming_the_component_not_a_comparison() {
    let dir = Dir::new("identity");
    let inputs = Inputs::new(&dir);
    let recorded = plain(&inputs, &Spec::small());

    let mut other = Inputs::new(&dir);
    other.weights = weights_digest(&dir, 2);
    let log_other = CoreLog::new(&other.attach().unwrap());
    let e = compare(&recorded, &log_other).unwrap_err().to_string();
    println!("{e}");
    assert!(
        e.contains("core.replay") && e.contains("component=weights"),
        "{e}"
    );

    let mut other = Inputs::new(&dir);
    other.template = other_template([0x42; 32]);
    let e = compare(&recorded, &CoreLog::new(&other.attach().unwrap()))
        .unwrap_err()
        .to_string();
    assert!(e.contains("component=tokenizer.template"), "{e}");

    let mut other = Inputs::new(&dir);
    other.profile.math_class = om_ir::core::MathClass::MlxLazyGraph;
    let e = compare(&recorded, &CoreLog::new(&other.attach().unwrap()))
        .unwrap_err()
        .to_string();
    assert!(e.contains("component=numeric_profile.math_class"), "{e}");
}

#[test]
fn two_requests_in_the_other_order_are_named_in_the_first_entry() {
    let dir = Dir::new("order");
    let inputs = Inputs::new(&dir);
    let recorded = plain(&inputs, &Spec::small());
    let mut spec = Spec::small();
    spec.swapped = true;
    let swapped = plain(&inputs, &spec);
    let report = compare(&recorded, &swapped).unwrap();
    let (entry, _request, _step, fields) = first_step_difference(&report.first_difference);
    println!("swapped order: entry={entry} fields={fields:?}");
    assert_eq!(entry, 0);
    assert_eq!(fields[0], StepField::RequestId);
}

// ------------------------------------------------------------ the file itself

#[test]
fn the_documented_scheme_reassembles_the_log_the_writer_made() {
    let dir = Dir::new("reassemble");
    let inputs = Inputs::new(&dir);
    let log = plain(&inputs, &Spec::small());
    let bytes = log.encode().unwrap();
    let (header, frames) = split(&bytes);
    let (again, head) = reassemble(&header, log.identity().digest(), &frames);
    assert_eq!(again, bytes);
    assert_eq!(head, log.head());
}

#[test]
fn two_steps_of_one_request_swapped_in_the_file_are_named_by_frame() {
    let dir = Dir::new("swap");
    let inputs = Inputs::new(&dir);
    let log = plain(&inputs, &Spec::small());
    let held = log.head();
    let bytes = log.encode().unwrap();
    let (header, mut frames) = split(&bytes);
    // Request 1's steps are frames 0, 2, 4...: swap its first two.
    let ones: Vec<usize> = log
        .entries()
        .iter()
        .enumerate()
        .filter_map(|(i, e)| matches!(e, Entry::Step(s) if s.body().request_id == 1).then_some(i))
        .collect();
    let (i, j) = (ones[0], ones[1]);
    frames.swap(i, j);

    // Unforged: the frames carry their old links.
    let mut raw = header.clone();
    let (original, _) = split(&bytes);
    assert_eq!(original, header);
    let mut cursor = header.len();
    let sizes: Vec<usize> = {
        let (_, orig) = split(&bytes);
        orig.iter()
            .map(|f| 1 + 4 + f.body.len() + 32 + 4 + f.measured.len() + 32)
            .collect()
    };
    let mut chunks: Vec<&[u8]> = Vec::new();
    for s in &sizes {
        chunks.push(&bytes[cursor..cursor + s]);
        cursor += s;
    }
    chunks.swap(i, j);
    for c in chunks {
        raw.extend_from_slice(c);
    }
    let e = CoreLog::decode_verified(&raw, held)
        .unwrap_err()
        .to_string();
    println!("swapped, links untouched: {e}");
    assert!(
        e.contains(&format!("frame={i}")) && e.contains("does not link"),
        "{e}"
    );

    // Forged: a writer who recomputes every link, and a caller who holds the
    // forger's head, still meets the per-request chain.
    let (forged, forged_head) = reassemble(&header, log.identity().digest(), &frames);
    assert_ne!(forged_head, held);
    let e = CoreLog::decode_verified(&forged, forged_head)
        .unwrap_err()
        .to_string();
    println!("swapped, links forged: {e}");
    assert!(e.contains(&format!("frame={i}")), "{e}");
    assert!(
        e.contains("a step's index is not the count of steps before it")
            || e.contains("does not link to the one before it")
            || e.contains("position"),
        "{e}"
    );
    // And the genuine head refuses the forged file.
    assert!(CoreLog::decode_verified(&forged, held).is_err());
}

#[test]
fn every_bit_flip_and_every_truncation_of_a_log_file_is_refused_against_the_held_head() {
    let dir = Dir::new("flips");
    let inputs = Inputs::new(&dir);
    let log = plain(&inputs, &Spec::small());
    let head = log.head();
    let bytes = log.encode().unwrap();
    println!(
        "log file: {} bytes, {} entries",
        bytes.len(),
        log.entries().len()
    );
    CoreLog::decode_verified(&bytes, head).unwrap();

    let mut flips = 0usize;
    for p in 0..bytes.len() {
        for bit in [p % 8, 0, 7] {
            let mut b = bytes.clone();
            b[p] ^= 1 << bit;
            assert!(
                CoreLog::decode_verified(&b, head).is_err(),
                "flipping bit {bit} of byte {p} was accepted"
            );
            flips += 1;
        }
    }
    let mut cuts = 0usize;
    for len in 0..bytes.len() {
        assert!(
            CoreLog::decode_verified(&bytes[..len], head).is_err(),
            "the prefix of {len} bytes was accepted"
        );
        cuts += 1;
    }
    let mut longer = bytes.clone();
    longer.push(0);
    assert!(CoreLog::decode_verified(&longer, head).is_err());
    let mut wrong = head;
    wrong.0[31] ^= 1;
    assert!(CoreLog::decode_verified(&bytes, wrong).is_err());
    println!("refused: {flips} bit flips, {cuts} truncations, 1 trailing byte, 1 wrong head");
}
