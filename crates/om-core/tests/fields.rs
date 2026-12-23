//! Every deterministic field of a step or request receipt changes its digest
//! and no measured field does.
//!
//! The mutators below are `match`es over the field enums with no wildcard arm,
//! so a field added to `StepField`, `RequestField` or a measured enum breaks
//! this file's build until it has a mutator; and each table is also checked
//! against the full list (`ALL`) and against the order of `fields()`, so a
//! field that is in the struct but not in the enum fails the first test.
//!
//! Provenance: written in this repository (first added in commit 2451105,
//! 2026-12-13, "P2-37: identity record, sealed step and request receipts,
//! chained log, replay, engine binding").

mod common;

use common::*;
use om_core::digest::{request_receipt_digest, step_digest};
use om_core::ir::{
    KernelChoice, Launch, LaunchTime, NotReportedReason, PageRef, Reported, RequestDeterministic,
    RequestField, RequestMeasured, RequestMeasuredField, RowOutput, SamplingRule,
    StepDeterministic, StepField, StepMeasured, StepMeasuredField, StepRefusal, StopReason,
};
use om_core::{CoreLog, Entry, RequestOpen};
use om_engine_ir::ids::{BandId, OperationId, Phase, VariantId};
use om_ir::digest::Digest32;
use om_ir::HoleId;

fn step() -> StepDeterministic {
    StepDeterministic {
        identity: Digest32([1; 32]),
        request_id: 7,
        step_index: 3,
        phase: Phase::Decode,
        position_start: 20,
        input_tokens: vec![42],
        outputs: vec![RowOutput::Token(43)],
        sampling: SamplingRule::GREEDY,
        plan_id: 99,
        engine_receipt: Digest32([2; 32]),
        band: Reported::Value(BandId(5)),
        kernels: Reported::NotReported(NotReportedReason::NoKernelRegistry),
        launches: Reported::Value(vec![launch(1000), launch(24)]),
        weight_bytes_read: Reported::Value(1024),
        pages_read: vec![PageRef {
            id: 11,
            digest: Digest32([3; 32]),
        }],
        pages_appended: vec![PageRef {
            id: 12,
            digest: Digest32([4; 32]),
        }],
        state_after: Reported::Value(Some(Digest32([5; 32]))),
        logits: Reported::Value(Digest32([6; 32])),
        store_calls: Reported::Value(0),
        compiles: Reported::Value(0),
        graph_builds: Reported::Value(0),
        refusal: None,
        prev: Digest32([8; 32]),
    }
}

/// One edit per field, and no wildcard: a new field must be added here.
fn mutate_step(field: StepField, s: &mut StepDeterministic) {
    match field {
        StepField::Identity => s.identity = Digest32([9; 32]),
        StepField::RequestId => s.request_id += 1,
        StepField::StepIndex => s.step_index += 1,
        StepField::Phase => s.phase = Phase::Verify,
        StepField::PositionStart => s.position_start += 1,
        StepField::InputTokens => s.input_tokens[0] += 1,
        StepField::Outputs => s.outputs[0] = RowOutput::Token(44),
        StepField::Sampling => s.sampling = SamplingRule::seeded(1, 1.0, 1.0, 0).unwrap(),
        StepField::PlanId => s.plan_id += 1,
        StepField::EngineReceipt => s.engine_receipt = Digest32([9; 32]),
        StepField::Band => s.band = Reported::Value(BandId(6)),
        StepField::Kernels => {
            s.kernels = Reported::Value(vec![KernelChoice {
                operation: OperationId(3),
                variant: VariantId(5),
                bytes_read: Reported::NotReported(NotReportedReason::NoPerKernelCounters),
            }])
        }
        StepField::Launches => {
            s.launches = Reported::Value(vec![Launch {
                operation: OperationId(9),
                variant: VariantId(9),
                layer: 9,
                rows: 1,
                bytes_read: 1,
                bytes_written: 1,
            }])
        }
        StepField::WeightBytesRead => s.weight_bytes_read = Reported::Value(1025),
        StepField::PagesRead => s.pages_read[0].digest = Digest32([9; 32]),
        StepField::PagesAppended => s.pages_appended[0].id += 1,
        StepField::StateAfter => s.state_after = Reported::Value(None),
        StepField::Logits => s.logits = Reported::Value(Digest32([9; 32])),
        StepField::StoreCalls => s.store_calls = Reported::Value(1),
        StepField::Compiles => s.compiles = Reported::Value(1),
        StepField::GraphBuilds => s.graph_builds = Reported::Value(1),
        StepField::Refusal => {
            s.refusal = Some(StepRefusal {
                hole: HoleId::Kernel01,
                operation: None,
            })
        }
        StepField::Prev => s.prev = Digest32([9; 32]),
    }
}

#[test]
fn every_deterministic_step_field_changes_the_digest_alone() {
    let base = step();
    let names: Vec<StepField> = base.fields().iter().map(|f| f.0).collect();
    assert_eq!(
        names,
        StepField::ALL,
        "fields() and ALL list the same fields in the same order"
    );
    let mut seen = Vec::new();
    for &field in StepField::ALL {
        let mut changed = step();
        mutate_step(field, &mut changed);
        assert_eq!(
            base.differing_fields(&changed),
            vec![field],
            "mutating {field} must change exactly {field}"
        );
        assert_ne!(step_digest(&base), step_digest(&changed), "{field}");
        seen.push(field);
    }
    assert_eq!(seen.len(), StepField::ALL.len());
    assert_eq!(
        seen.len(),
        23,
        "the step receipt of the specification has 22 deterministic fields, and the kernels \
         chosen for the step (K-R3)"
    );
}

#[test]
fn a_reported_zero_and_a_missing_value_have_different_digests() {
    let mut zero = step();
    zero.store_calls = Reported::Value(0);
    let mut missing = step();
    missing.store_calls = Reported::NotReported(NotReportedReason::NoStoreCounter);
    assert_ne!(step_digest(&zero), step_digest(&missing));
    let mut other = step();
    other.store_calls = Reported::NotReported(NotReportedReason::NoBuildCounters);
    assert_ne!(
        step_digest(&missing),
        step_digest(&other),
        "the reason is part of the digest"
    );
}

fn request() -> RequestDeterministic {
    RequestDeterministic {
        identity: Digest32([1; 32]),
        request_id: 7,
        request_digest: Digest32([2; 32]),
        prompt_tokens: 9,
        sampling: SamplingRule::GREEDY,
        token_budget: 100,
        time_budget_ms: 60_000,
        pages_restored: vec![PageRef {
            id: 1,
            digest: Digest32([3; 32]),
        }],
        pages_published: vec![PageRef {
            id: 2,
            digest: Digest32([4; 32]),
        }],
        snapshots_restored: vec![Digest32([5; 32])],
        snapshots_published: vec![Digest32([6; 32])],
        step_count: 12,
        first_step: Digest32([8; 32]),
        last_step: Digest32([9; 32]),
        output_digest: Digest32([10; 32]),
        output_tokens: 11,
        stop: StopReason::EndToken,
        weight_bytes_read: Reported::Value(1 << 40),
        kv_bytes_read: Reported::Value(1 << 20),
        store_calls: Reported::Value(2),
        compiles: Reported::Value(0),
        graph_builds: Reported::Value(1),
        refusals: vec![],
        previous_request: Digest32([11; 32]),
    }
}

fn mutate_request(field: RequestField, r: &mut RequestDeterministic) {
    match field {
        RequestField::Identity => r.identity = Digest32([9; 32]),
        RequestField::RequestId => r.request_id += 1,
        RequestField::RequestDigest => r.request_digest = Digest32([9; 32]),
        RequestField::PromptTokens => r.prompt_tokens += 1,
        RequestField::Sampling => r.sampling = SamplingRule::seeded(1, 1.0, 1.0, 0).unwrap(),
        RequestField::TokenBudget => r.token_budget += 1,
        RequestField::TimeBudgetMs => r.time_budget_ms += 1,
        RequestField::PagesRestored => r.pages_restored[0].id += 1,
        RequestField::PagesPublished => r.pages_published[0].digest = Digest32([9; 32]),
        RequestField::SnapshotsRestored => r.snapshots_restored[0] = Digest32([9; 32]),
        RequestField::SnapshotsPublished => r.snapshots_published.push(Digest32([9; 32])),
        RequestField::StepCount => r.step_count += 1,
        RequestField::FirstStep => r.first_step = Digest32([9; 32]),
        RequestField::LastStep => r.last_step = Digest32([8; 32]),
        RequestField::OutputDigest => r.output_digest = Digest32([9; 32]),
        RequestField::OutputTokens => r.output_tokens += 1,
        RequestField::Stop => r.stop = StopReason::Budget,
        RequestField::WeightBytesRead => r.weight_bytes_read = Reported::Value(1),
        RequestField::KvBytesRead => {
            r.kv_bytes_read = Reported::NotReported(NotReportedReason::NoKvByteCounter)
        }
        RequestField::StoreCalls => r.store_calls = Reported::Value(3),
        RequestField::Compiles => r.compiles = Reported::Value(1),
        RequestField::GraphBuilds => r.graph_builds = Reported::Value(2),
        RequestField::Refusals => r.refusals.push(StepRefusal {
            hole: HoleId::Kernel01,
            operation: Some(OperationId(1)),
        }),
        RequestField::PreviousRequest => r.previous_request = Digest32([9; 32]),
    }
}

#[test]
fn every_deterministic_request_field_changes_the_digest_alone() {
    let base = request();
    let names: Vec<RequestField> = base.fields().iter().map(|f| f.0).collect();
    assert_eq!(names, RequestField::ALL);
    for &field in RequestField::ALL {
        let mut changed = request();
        mutate_request(field, &mut changed);
        assert_eq!(base.differing_fields(&changed), vec![field], "{field}");
        assert_ne!(
            request_receipt_digest(&base),
            request_receipt_digest(&changed),
            "{field}"
        );
    }
    assert_eq!(RequestField::ALL.len(), 24);
}

fn mutate_step_measured(field: StepMeasuredField, m: &mut StepMeasured) {
    match field {
        StepMeasuredField::WallNs => m.wall_ns += 1,
        StepMeasuredField::EncodeNs => m.encode_ns += 1,
        StepMeasuredField::GpuNs => m.gpu_ns = Reported::NotReported(NotReportedReason::NoGpuTimer),
        StepMeasuredField::LaunchTimes => {
            m.launch_times = Reported::Value(vec![
                LaunchTime {
                    gpu_ns: 9,
                    encode_ns: 9,
                },
                LaunchTime {
                    gpu_ns: 8,
                    encode_ns: 8,
                },
            ])
        }
    }
}

fn mutate_request_measured(field: RequestMeasuredField, m: &mut RequestMeasured) {
    match field {
        RequestMeasuredField::TotalWallNs => m.total_wall_ns += 1,
    }
}

/// A log of one request of one step, built from plain-data drafts.
fn one_step_log(
    inputs: &Inputs,
    step_measured: StepMeasured,
    request_measured: RequestMeasured,
) -> CoreLog {
    let identity = inputs.attach().unwrap();
    let mut log = CoreLog::new(&identity);
    log.begin(RequestOpen {
        request_id: 1,
        prompt: vec![1, 2],
        sampling: SamplingRule::GREEDY,
        token_budget: 5,
        time_budget_ms: 1000,
        pages_restored: vec![],
        snapshots_restored: vec![],
    })
    .unwrap();
    let mut d = draft(0, 2, 3);
    d.launches = Reported::Value(vec![launch(100), launch(28)]);
    log.record_step(1, d, step_measured).unwrap();
    log.finish(1, close(StopReason::Budget), request_measured)
        .unwrap();
    log
}

#[test]
fn no_measured_field_changes_a_digest_though_each_changes_the_log_link() {
    let dir = Dir::new("measured-fields");
    let inputs = Inputs::new(&dir);
    let base = one_step_log(&inputs, measured(90), RequestMeasured { total_wall_ns: 5 });
    assert_eq!(StepMeasuredField::ALL.len(), 4);
    assert_eq!(base.entries()[0].digest(), base.entries()[0].digest());
    for &field in StepMeasuredField::ALL {
        let mut m = measured(90);
        mutate_step_measured(field, &mut m);
        assert_ne!(m, measured(90), "{field:?} was not changed");
        let log = one_step_log(&inputs, m, RequestMeasured { total_wall_ns: 5 });
        let (a, b) = (&base.entries()[0], &log.entries()[0]);
        assert_eq!(
            a.digest(),
            b.digest(),
            "{field:?} must not reach the step digest"
        );
        assert_ne!(a.link(), b.link(), "{field:?} is covered by the log link");
        // the request receipt's digest is unchanged too, and the replay
        // comparison sees equal logs
        assert_eq!(base.entries()[1].digest(), log.entries()[1].digest());
        let report = om_core::replay::compare(&base, &log).unwrap();
        assert!(
            report.is_equal() && report.measured_differing == 1,
            "{field:?}"
        );
    }
    for &field in RequestMeasuredField::ALL {
        let mut m = RequestMeasured { total_wall_ns: 5 };
        mutate_request_measured(field, &mut m);
        let log = one_step_log(&inputs, measured(90), m);
        let (a, b) = (&base.entries()[1], &log.entries()[1]);
        assert_eq!(a.digest(), b.digest(), "{field:?}");
        assert_ne!(a.link(), b.link(), "{field:?}");
        assert!(om_core::replay::compare(&base, &log).unwrap().is_equal());
    }
    // And the digest of a step is a function of its body alone: the step in
    // the log has the digest of its body.
    let Entry::Step(s) = &base.entries()[0] else {
        panic!()
    };
    assert_eq!(s.digest(), step_digest(s.body()));
}
