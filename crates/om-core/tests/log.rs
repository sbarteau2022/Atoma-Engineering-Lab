//! The log's rules, on plain-data steps (no engine): what it derives, what it
//! refuses when recording, and what it refuses when reading a file whose
//! frames have been forged with every digest and link recomputed.
//!
//! Provenance: written in this repository (first added in commit 2451105,
//! 2026-12-13, "P2-37: identity record, sealed step and request receipts,
//! chained log, replay, engine binding").

mod common;

use common::*;
use om_core::digest::{outputs_digest, request_open_digest};
use om_core::ir::{
    NotReportedReason, Reported, RequestField, RequestMeasured, RowOutput, SamplingRule,
    StateProof, StepField, StopReason,
};
use om_core::replay::{compare, Difference};
use om_core::{CoreLog, Entry, EntryKind, RequestOpen};
use om_ir::digest::Digest32;

fn open(id: u64, budget: u32) -> RequestOpen {
    RequestOpen {
        request_id: id,
        prompt: vec![1, 2, 3],
        sampling: SamplingRule::GREEDY,
        token_budget: budget,
        time_budget_ms: 1000,
        pages_restored: vec![],
        snapshots_restored: vec![],
    }
}

fn log() -> CoreLog {
    let dir = Dir::new("log-identity");
    CoreLog::new(&Inputs::new(&dir).attach().unwrap())
}

fn refused<T: std::fmt::Debug>(r: Result<T, om_ir::OmError>) -> String {
    r.unwrap_err().to_string()
}

/// Request 1 with three steps and request 2 with one, as plain data.
fn two_requests() -> CoreLog {
    let mut l = log();
    l.begin(open(1, 10)).unwrap();
    for (i, (tok, out)) in [(3u32, 4u32), (4, 5), (5, 6)].iter().enumerate() {
        l.record_step(1, draft(i as u32, *tok, *out), measured(10 + i as u64))
            .unwrap();
    }
    l.finish(
        1,
        close(StopReason::Budget),
        RequestMeasured { total_wall_ns: 99 },
    )
    .unwrap();
    l.begin(open(2, 10)).unwrap();
    l.record_step(2, draft(0, 7, 8), measured(5)).unwrap();
    l.finish(
        2,
        close(StopReason::EndToken),
        RequestMeasured { total_wall_ns: 7 },
    )
    .unwrap();
    l
}

#[test]
fn a_request_receipt_is_derived_from_its_steps_and_chains_to_the_one_before() {
    let l = two_requests();
    assert_eq!(
        l.entries().iter().map(Entry::kind).collect::<Vec<_>>(),
        [
            EntryKind::Step,
            EntryKind::Step,
            EntryKind::Step,
            EntryKind::Request,
            EntryKind::Step,
            EntryKind::Request
        ]
    );
    let r1 = request(&l, 1);
    let steps = steps_of(&l, 1);
    let b = r1.body();
    assert_eq!(b.step_count, 3);
    assert_eq!(b.first_step, steps[0].digest());
    assert_eq!(b.last_step, steps[2].digest());
    assert_eq!(b.output_tokens, 3);
    assert_eq!(b.output_digest, outputs_digest(&[4, 5, 6]));
    assert_eq!(b.weight_bytes_read, Reported::Value(3 * 128));
    assert_eq!(b.store_calls, Reported::Value(0));
    assert_eq!(b.previous_request, Digest32::ZERO);
    assert_eq!(request(&l, 2).body().previous_request, r1.digest());
    // The first step links to the request's opening digest; the rest to the
    // step before.
    let opening = request_open_digest(l.identity().digest(), &open(1, 10));
    assert_eq!(steps[0].body().prev, opening);
    assert_eq!(b.request_digest, opening);
    assert_eq!(steps[1].body().prev, steps[0].digest());
    assert_eq!(steps[2].body().prev, steps[1].digest());
    assert_eq!(steps[1].body().step_index, 1);
    // The sampling rule is the request's, filled in by the log.
    assert!(steps
        .iter()
        .all(|s| s.body().sampling == SamplingRule::GREEDY));
    // Each frame's link covers the one before: the head is the last link.
    assert_eq!(l.head(), l.entries().last().unwrap().link());
    let mut links: Vec<Digest32> = l.entries().iter().map(Entry::link).collect();
    links.dedup();
    assert_eq!(links.len(), l.entries().len());
}

#[test]
fn the_log_round_trips_through_bytes_and_a_file_against_its_head() {
    let l = two_requests();
    let bytes = l.encode().unwrap();
    let back = CoreLog::decode_verified(&bytes, l.head()).unwrap();
    assert_eq!(back.entries(), l.entries());
    assert_eq!(back.head(), l.head());
    assert_eq!(back.encode().unwrap(), bytes);
    let dir = Dir::new("log-file");
    let path = dir.file("a.omlog");
    let head = l.write_new(&path).unwrap();
    assert_eq!(head, l.head());
    let m = refused(l.write_new(&path));
    assert!(m.contains("cannot create the log file"), "{m}");
    let file = std::fs::read(&path).unwrap();
    assert_eq!(
        CoreLog::decode_verified(&file, head).unwrap().entries(),
        l.entries()
    );
    let m = refused(CoreLog::decode_verified(&file, Digest32([0; 32])));
    assert!(m.contains("not the head the caller holds"), "{m}");
    // An empty log is a log.
    let empty = log();
    let b = empty.encode().unwrap();
    assert_eq!(
        CoreLog::decode_verified(&b, empty.head())
            .unwrap()
            .entries()
            .len(),
        0
    );
}

#[test]
fn recording_refuses_what_breaks_a_rule_and_changes_nothing() {
    let mut l = log();
    let m = refused(l.record_step(1, draft(0, 1, 2), measured(1)));
    assert!(m.contains("a step for a request that is not open"), "{m}");
    l.begin(open(1, 3)).unwrap();
    assert!(refused(l.begin(open(1, 3))).contains("already in this log"));
    let mut bad = open(9, 3);
    bad.sampling = SamplingRule::Seeded {
        seed: 1,
        temperature_bits: 0f32.to_bits(),
        top_p_bits: 1f32.to_bits(),
        top_k: 0,
        tie: om_core::ir::TieRule::LowestTokenId,
    };
    assert!(refused(l.begin(bad)).contains("core.sampling"));

    l.record_step(1, draft(0, 3, 4), measured(1)).unwrap();
    let (head, entries) = (l.head(), l.entries().len());
    let unchanged = |l: &CoreLog| assert_eq!((l.head(), l.entries().len()), (head, entries));

    // a gap in positions
    let m = refused(l.record_step(1, draft(5, 4, 5), measured(1)));
    assert!(
        m.contains("a step's position is not where the step before it ended"),
        "{m}"
    );
    unchanged(&l);
    // a step that produces a token though refused
    let mut d = draft(1, 4, 5);
    d.refusal = Some(om_core::ir::StepRefusal {
        hole: om_ir::HoleId::Kernel01,
        operation: None,
    });
    let m = refused(l.record_step(1, d, measured(1)));
    assert!(m.contains("a refused step produced a token"), "{m}");
    unchanged(&l);
    // launch times for another number of launches
    let mut t = measured(1);
    t.launch_times = Reported::Value(vec![]);
    let m = refused(l.record_step(1, draft(1, 4, 5), t));
    assert!(
        m.contains("a time for a different number of launches"),
        "{m}"
    );
    unchanged(&l);
    // launch times with no launches
    let mut d = draft(1, 4, 5);
    d.launches = Reported::NotReported(NotReportedReason::NoPerKernelCounters);
    d.weight_bytes_read = Reported::NotReported(NotReportedReason::NoPerKernelCounters);
    let m = refused(l.record_step(1, d, measured(1)));
    assert!(m.contains("launch times and no launches"), "{m}");
    unchanged(&l);
    // a total that is not the sum of its launches
    let mut d = draft(1, 4, 5);
    d.weight_bytes_read = Reported::Value(1);
    let m = refused(l.record_step(1, d, measured(1)));
    assert!(m.contains("not the sum over the launches"), "{m}");
    unchanged(&l);
    // a log with an open request is not written
    let m = refused(l.encode());
    assert!(m.contains("a request is still open"), "{m}");
    // too many tokens for the budget (3): two more outputs make 3, a fourth
    // is refused when the request is finished
    l.record_step(1, draft(1, 4, 5), measured(1)).unwrap();
    l.record_step(1, draft(2, 5, 6), measured(1)).unwrap();
    l.record_step(1, draft(3, 6, 7), measured(1)).unwrap();
    let m = refused(l.finish(
        1,
        close(StopReason::Budget),
        RequestMeasured { total_wall_ns: 1 },
    ));
    assert!(
        m.contains("more tokens than its budget") && m.contains("output_tokens=4"),
        "{m}"
    );
    assert!(refused(l.finish(
        2,
        close(StopReason::Budget),
        RequestMeasured { total_wall_ns: 1 }
    ))
    .contains("not open"));
}

#[test]
fn a_counter_the_engine_did_not_report_makes_the_request_total_not_reported() {
    let mut l = log();
    l.begin(open(1, 10)).unwrap();
    l.record_step(1, draft(0, 1, 2), measured(1)).unwrap();
    let mut d = draft(1, 2, 3);
    d.launches = Reported::NotReported(NotReportedReason::NoPerKernelCounters);
    d.weight_bytes_read = Reported::NotReported(NotReportedReason::NoPerKernelCounters);
    d.store_calls = Reported::NotReported(NotReportedReason::NoStoreCounter);
    let mut t = measured(1);
    t.launch_times = Reported::NotReported(NotReportedReason::NoPerKernelCounters);
    l.record_step(1, d, t).unwrap();
    l.record_step(1, draft(2, 3, 4), measured(1)).unwrap();
    l.finish(
        1,
        close(StopReason::Budget),
        RequestMeasured { total_wall_ns: 1 },
    )
    .unwrap();
    let b = request(&l, 1).body();
    // not 256, and not zero: once a step did not report, the sum is unknown
    assert_eq!(
        b.weight_bytes_read,
        Reported::NotReported(NotReportedReason::NoPerKernelCounters)
    );
    assert_eq!(
        b.store_calls,
        Reported::NotReported(NotReportedReason::NoStoreCounter)
    );
    assert_eq!(b.compiles, Reported::Value(0));
    let again = CoreLog::decode_verified(&l.encode().unwrap(), l.head()).unwrap();
    assert_eq!(again.entries(), l.entries());
}

#[test]
fn a_prefill_chunk_with_no_output_derives_no_token() {
    let mut l = log();
    l.begin(open(1, 5)).unwrap();
    let mut d = draft(0, 1, 0);
    d.phase = om_engine_ir::ids::Phase::PrefillChunk;
    d.input_tokens = vec![1, 2, 3];
    d.outputs = vec![RowOutput::Unused, RowOutput::Unused, RowOutput::Unused];
    d.logits = Reported::NotReported(NotReportedReason::OnlyFinalRowLogits);
    l.record_step(1, d, measured(1)).unwrap();
    let mut d = draft(3, 9, 10);
    d.plan_id = 77;
    l.record_step(1, d, measured(1)).unwrap();
    l.finish(
        1,
        close(StopReason::Budget),
        RequestMeasured { total_wall_ns: 1 },
    )
    .unwrap();
    let b = request(&l, 1).body();
    assert_eq!(b.output_tokens, 1);
    assert_eq!(b.output_digest, outputs_digest(&[10]));
    assert_eq!(b.step_count, 2);
}

// -------------------------------------------------------- reading forged files

fn forge_and_read(l: &CoreLog, edit: impl FnOnce(&mut Vec<Frame>)) -> Result<CoreLog, String> {
    let bytes = l.encode().unwrap();
    let (header, mut frames) = split(&bytes);
    edit(&mut frames);
    let (forged, head) = reassemble(&header, l.identity().digest(), &frames);
    CoreLog::decode_verified(&forged, head).map_err(|e| e.to_string())
}

#[test]
fn an_unforged_reassembly_reads_back() {
    let l = two_requests();
    forge_and_read(&l, |_| {}).unwrap();
}

#[test]
fn a_forged_request_receipt_that_is_not_what_its_steps_derive_is_refused_naming_the_field() {
    let l = two_requests();
    // output_tokens is a u32 at a place the receipt documents; find it by
    // decoding the body, editing the typed value, re-encoding.
    let m = forge_and_read(&l, |frames| {
        let mut body = om_core::ir::RequestDeterministic::decode(&frames[3].body, 0).unwrap();
        body.output_tokens = 2;
        frames[3] = frame(0x02, body.encode(), frames[3].measured.clone());
    })
    .unwrap_err();
    println!("{m}");
    assert!(
        m.contains("a request receipt is not what its steps derive")
            && m.contains("field=output_tokens")
            && m.contains("frame=3"),
        "{m}"
    );
    // a request that claims another step count
    let m = forge_and_read(&l, |frames| {
        let mut body = om_core::ir::RequestDeterministic::decode(&frames[3].body, 0).unwrap();
        body.step_count = 4;
        frames[3] = frame(0x02, body.encode(), frames[3].measured.clone());
    })
    .unwrap_err();
    assert!(m.contains("field=step_count"), "{m}");
    // a request that links to the wrong previous request
    let m = forge_and_read(&l, |frames| {
        let mut body = om_core::ir::RequestDeterministic::decode(&frames[5].body, 0).unwrap();
        body.previous_request = Digest32([1; 32]);
        frames[5] = frame(0x02, body.encode(), frames[5].measured.clone());
    })
    .unwrap_err();
    assert!(
        m.contains("field=previous_request") && m.contains("frame=5"),
        "{m}"
    );
    // a request that claims more tokens than its budget
    let m = forge_and_read(&l, |frames| {
        let mut body = om_core::ir::RequestDeterministic::decode(&frames[3].body, 0).unwrap();
        body.token_budget = 1;
        frames[3] = frame(0x02, body.encode(), frames[3].measured.clone());
    })
    .unwrap_err();
    assert!(m.contains("more tokens than its budget"), "{m}");
    // a request whose opening digest is not the one step 0 links to
    let m = forge_and_read(&l, |frames| {
        let mut body = om_core::ir::RequestDeterministic::decode(&frames[3].body, 0).unwrap();
        body.request_digest = Digest32([3; 32]);
        frames[3] = frame(0x02, body.encode(), frames[3].measured.clone());
    })
    .unwrap_err();
    assert!(m.contains("opening digest"), "{m}");
    // every field of the request that the steps derive is checked: the
    // derived ones, by name
    for (field, edit) in [
        (
            RequestField::FirstStep,
            (|b: &mut om_core::ir::RequestDeterministic| b.first_step = Digest32([4; 32]))
                as fn(&mut om_core::ir::RequestDeterministic),
        ),
        (RequestField::LastStep, |b| b.last_step = Digest32([4; 32])),
        (RequestField::OutputDigest, |b| {
            b.output_digest = Digest32([4; 32])
        }),
        (RequestField::WeightBytesRead, |b| {
            b.weight_bytes_read = Reported::Value(1)
        }),
        (RequestField::StoreCalls, |b| {
            b.store_calls = Reported::Value(1)
        }),
        (RequestField::Compiles, |b| b.compiles = Reported::Value(1)),
        (RequestField::GraphBuilds, |b| {
            b.graph_builds = Reported::Value(1)
        }),
        (RequestField::Identity, |b| b.identity = Digest32([4; 32])),
    ] {
        let m = forge_and_read(&l, |frames| {
            let mut body = om_core::ir::RequestDeterministic::decode(&frames[3].body, 0).unwrap();
            edit(&mut body);
            frames[3] = frame(0x02, body.encode(), frames[3].measured.clone());
        })
        .unwrap_err();
        assert!(
            m.contains(&format!("field={}", field.name())) || field == RequestField::Identity,
            "{field}: {m}"
        );
        if field == RequestField::Identity {
            assert!(m.contains("a request belongs to another identity"), "{m}");
        }
    }
}

#[test]
fn forged_steps_are_refused_by_the_rule_they_break() {
    let l = two_requests();
    let step_body = |frames: &Vec<Frame>, i: usize| {
        om_core::ir::StepDeterministic::decode(&frames[i].body, 0).unwrap()
    };
    // another identity
    let m = forge_and_read(&l, |f| {
        let mut b = step_body(f, 0);
        b.identity = Digest32([1; 32]);
        f[0] = frame(0x01, b.encode(), f[0].measured.clone());
    })
    .unwrap_err();
    assert!(
        m.contains("a step belongs to another identity") && m.contains("frame=0"),
        "{m}"
    );
    // a step index that skips
    let m = forge_and_read(&l, |f| {
        let mut b = step_body(f, 1);
        b.step_index = 2;
        f[1] = frame(0x01, b.encode(), f[1].measured.clone());
    })
    .unwrap_err();
    assert!(
        m.contains("a step's index is not the count of steps before it") && m.contains("frame=1"),
        "{m}"
    );
    // a link to something other than the step before
    let m = forge_and_read(&l, |f| {
        let mut b = step_body(f, 2);
        b.prev = Digest32([2; 32]);
        f[2] = frame(0x01, b.encode(), f[2].measured.clone());
    })
    .unwrap_err();
    assert!(
        m.contains("does not link to the one before it") && m.contains("frame=2"),
        "{m}"
    );
    // a position that is not where the step before ended
    let m = forge_and_read(&l, |f| {
        let mut b = step_body(f, 1);
        b.position_start = 9;
        f[1] = frame(0x01, b.encode(), f[1].measured.clone());
    })
    .unwrap_err();
    assert!(
        m.contains("a step's position is not where the step before it ended"),
        "{m}"
    );
    // a sampling rule other than the request's
    let m = forge_and_read(&l, |f| {
        let mut b = step_body(f, 1);
        b.sampling = SamplingRule::seeded(1, 1.0, 1.0, 0).unwrap();
        f[1] = frame(0x01, b.encode(), f[1].measured.clone());
    })
    .unwrap_err();
    assert!(
        m.contains("a step's sampling rule is not its request's"),
        "{m}"
    );
    // the first step of a request whose request receipt states another
    // opening digest is caught at the receipt (above); a first step that
    // carries step index 1 is caught here
    let m = forge_and_read(&l, |f| {
        let mut b = step_body(f, 4);
        b.step_index = 1;
        f[4] = frame(0x01, b.encode(), f[4].measured.clone());
    })
    .unwrap_err();
    assert!(
        m.contains("a step's index is not the count of steps before it"),
        "{m}"
    );
    // launch times that do not match the launches
    let m = forge_and_read(&l, |f| {
        let mut t = om_core::ir::StepMeasured::decode(&f[0].measured, 0).unwrap();
        t.launch_times = Reported::Value(vec![]);
        f[0] = frame(0x01, f[0].body.clone(), t.encode());
    })
    .unwrap_err();
    assert!(
        m.contains("a time for a different number of launches"),
        "{m}"
    );
}

#[test]
fn forged_frame_structure_is_refused() {
    let l = two_requests();
    // a request with steps and no receipt
    let m = forge_and_read(&l, |f| {
        f.pop();
    })
    .unwrap_err();
    assert!(
        m.contains("a request has steps and no request receipt") && m.contains("request_id=2"),
        "{m}"
    );
    // a step after its request's receipt
    let m = forge_and_read(&l, |f| {
        let again = frame(0x01, f[0].body.clone(), f[0].measured.clone());
        f.insert(4, again);
    })
    .unwrap_err();
    assert!(
        m.contains("a step follows the receipt of its request"),
        "{m}"
    );
    // two receipts for one request
    let m = forge_and_read(&l, |f| {
        let again = frame(0x02, f[3].body.clone(), f[3].measured.clone());
        f.push(again);
    })
    .unwrap_err();
    assert!(m.contains("a request has two receipts"), "{m}");
    // an unknown kind of frame
    let m = forge_and_read(&l, |f| {
        f[0] = frame(0x07, f[0].body.clone(), f[0].measured.clone());
    })
    .unwrap_err();
    assert!(
        m.contains("unknown frame kind") && m.contains("kind=0x07"),
        "{m}"
    );
    // a body that is not a step
    let m = forge_and_read(&l, |f| {
        f[0] = frame(0x01, vec![1, 2, 3], vec![]);
    })
    .unwrap_err();
    assert!(
        m.contains("a step body is malformed") && m.contains("frame=0"),
        "{m}"
    );
    let m = forge_and_read(&l, |f| {
        f[3] = frame(0x02, f[3].body.clone(), vec![0, 0]);
    })
    .unwrap_err();
    assert!(m.contains("a request's measured part is malformed"), "{m}");
    // a frame length above the limit is refused before it is read
    let bytes = l.encode().unwrap();
    let (header, _) = split(&bytes);
    let mut huge = bytes.clone();
    huge[header.len() + 1..header.len() + 5].copy_from_slice(&u32::MAX.to_le_bytes());
    let m = CoreLog::decode_verified(&huge, l.head())
        .unwrap_err()
        .to_string();
    assert!(
        m.contains("a frame part is longer than the limit") && m.contains("frame=0"),
        "{m}"
    );
    // a file cut inside a frame, and inside the header, names where
    let cut_at = |n: usize| {
        CoreLog::decode_verified(&bytes[..n], l.head())
            .unwrap_err()
            .to_string()
    };
    let m = cut_at(header.len() + 6);
    let body = format!("offset={}", header.len() + 5);
    assert!(
        m.contains("frame=0") && m.contains("field=body,") && m.contains(&body),
        "{m}"
    );
    let m = cut_at(12);
    assert!(
        m.contains("header") && m.contains("version") && m.contains("offset=11"),
        "{m}"
    );
    // not a log, and another version
    let m = CoreLog::decode_verified(b"not a log at all", l.head())
        .unwrap_err()
        .to_string();
    assert!(
        m.contains("the input is not a core log") && m.contains("offset=0"),
        "{m}"
    );
    let mut v = bytes.clone();
    v[11] = 4;
    let m = CoreLog::decode_verified(&v, l.head())
        .unwrap_err()
        .to_string();
    assert!(
        m.contains("unknown log version") && m.contains("offset=11"),
        "{m}"
    );
}

#[test]
fn a_digest_that_is_not_the_digest_of_its_body_is_named_by_frame() {
    let l = two_requests();
    let bytes = l.encode().unwrap();
    let (header, frames) = split(&bytes);
    let mut at = header.len();
    for (i, f) in frames.iter().enumerate() {
        let digest_at = at + 1 + 4 + f.body.len();
        let mut b = bytes.clone();
        b[digest_at] ^= 0x10;
        let m = CoreLog::decode_verified(&b, l.head())
            .unwrap_err()
            .to_string();
        assert!(
            m.contains("a receipt's digest is not the digest of its bytes")
                && m.contains(&format!("frame={i},")),
            "{i}: {m}"
        );
        at += 1 + 4 + f.body.len() + 32 + 4 + f.measured.len() + 32;
    }
}

// ------------------------------------------------------------------- replay

#[test]
fn replay_names_a_kind_a_length_and_a_request_difference() {
    let a = two_requests();
    let report = compare(&a, &a).unwrap();
    assert!(
        report.first_difference.is_none()
            && report.entries_compared == 6
            && report.measured_differing == 0
    );

    // a log that ends early
    let mut shorter = log();
    shorter.begin(open(1, 10)).unwrap();
    for (i, (tok, out)) in [(3u32, 4u32), (4, 5), (5, 6)].iter().enumerate() {
        shorter
            .record_step(1, draft(i as u32, *tok, *out), measured(1))
            .unwrap();
    }
    shorter
        .finish(
            1,
            close(StopReason::Budget),
            RequestMeasured { total_wall_ns: 1 },
        )
        .unwrap();
    let r = compare(&a, &shorter).unwrap();
    assert_eq!(
        r.first_difference,
        Some(Difference::Length {
            recorded: 6,
            recomputed: 4
        })
    );
    assert_eq!(r.entries_compared, 4);
    let r = compare(&shorter, &a).unwrap();
    assert_eq!(
        r.first_difference,
        Some(Difference::Length {
            recorded: 4,
            recomputed: 6
        })
    );

    // a step where the other log has a request receipt
    let mut early = log();
    early.begin(open(1, 10)).unwrap();
    early.record_step(1, draft(0, 3, 4), measured(1)).unwrap();
    early
        .finish(
            1,
            close(StopReason::Budget),
            RequestMeasured { total_wall_ns: 1 },
        )
        .unwrap();
    let r = compare(&a, &early).unwrap();
    assert_eq!(
        r.first_difference,
        Some(Difference::Kind {
            entry: 1,
            recorded: EntryKind::Step,
            recomputed: EntryKind::Request
        })
    );

    // the same steps, a different stop reason: the request receipt differs in
    // exactly that field
    let mut other = log();
    other.begin(open(1, 10)).unwrap();
    for (i, (tok, out)) in [(3u32, 4u32), (4, 5), (5, 6)].iter().enumerate() {
        other
            .record_step(1, draft(i as u32, *tok, *out), measured(1))
            .unwrap();
    }
    other
        .finish(
            1,
            close(StopReason::Time),
            RequestMeasured { total_wall_ns: 1 },
        )
        .unwrap();
    let r = compare(&a, &other).unwrap();
    match r.first_difference {
        Some(Difference::Request {
            entry,
            request_id,
            fields,
        }) => {
            assert_eq!((entry, request_id), (3, 1));
            assert_eq!(fields, vec![RequestField::Stop]);
        }
        d => panic!("{d:?}"),
    }
    // and a differing output token is a step difference in `outputs` first
    let mut tok = log();
    tok.begin(open(1, 10)).unwrap();
    tok.record_step(1, draft(0, 3, 4), measured(1)).unwrap();
    tok.record_step(1, draft(1, 4, 99), measured(1)).unwrap();
    let r = compare(&a, &{
        tok.record_step(1, draft(2, 5, 6), measured(1)).unwrap();
        tok.finish(
            1,
            close(StopReason::Budget),
            RequestMeasured { total_wall_ns: 1 },
        )
        .unwrap();
        tok
    })
    .unwrap();
    match r.first_difference {
        Some(Difference::Step {
            entry,
            step_index,
            fields,
            ..
        }) => {
            assert_eq!((entry, step_index), (1, 1));
            assert_eq!(fields[0], StepField::Outputs);
        }
        d => panic!("{d:?}"),
    }
}

/// A difference reads the same in every report, and what was measured counts
/// for steps and receipts alike without being a difference.
#[test]
fn a_difference_is_said_in_words_and_measured_times_are_counted() {
    let one = |stop, out, wall| {
        let mut l = log();
        l.begin(open(1, 10)).unwrap();
        l.record_step(1, draft(0, 3, 4), measured(wall)).unwrap();
        l.record_step(1, draft(1, 4, out), measured(1)).unwrap();
        l.finish(
            1,
            close(stop),
            RequestMeasured {
                total_wall_ns: wall,
            },
        )
        .unwrap();
        l
    };
    let a = one(StopReason::Budget, 5, 1);
    let r = compare(&a, &one(StopReason::Budget, 5, 2)).unwrap();
    assert_eq!((r.entries_compared, r.measured_differing), (3, 2));
    assert!(r.first_difference.is_none());

    let r = compare(&a, &one(StopReason::Time, 6, 1)).unwrap();
    assert_eq!(r.entries_compared, 2);
    let mut step = draft(1, 4, 6);
    step.plan_id += 1;
    let mut l = log();
    l.begin(open(1, 10)).unwrap();
    l.record_step(1, draft(0, 3, 4), measured(1)).unwrap();
    l.record_step(1, step, measured(1)).unwrap();
    let said = |a: &CoreLog, b: &CoreLog| {
        let r = compare(a, b).unwrap();
        r.first_difference.unwrap().to_string()
    };
    assert_eq!(
        said(&a, &l),
        "entry=1 request_id=1 step_index=1: field=outputs (differing=outputs+plan_id)"
    );
    assert_eq!(
        said(&a, &one(StopReason::Time, 5, 1)),
        "entry=2 request_id=1: field=stop (differing=stop)"
    );
    assert_eq!(
        said(&a, &two_requests()),
        "entry=2: recorded Request, recomputed Step"
    );
    assert_eq!(said(&a, &log()), "recorded has 3 entries, recomputed has 0");
}

/// Every list and the budget hold as many as their limit and not one more,
/// when recorded and when read back; a request may close with no step.
#[test]
fn a_request_holds_what_its_limits_say_and_not_one_more() {
    use om_core::ir::{PageRef, MAX_LIST};
    let page = PageRef {
        id: 1,
        digest: Digest32([7; 32]),
    };
    let wall = || RequestMeasured { total_wall_ns: 1 };
    let over = [(MAX_LIST + 1, 0, "pages"), (0, MAX_LIST + 1, "snapshots")];
    let mut l = log();
    for (pages, snapshots, field) in over {
        let mut o = open(1, 1);
        o.pages_restored = vec![page; pages];
        o.snapshots_restored = vec![Digest32([9; 32]); snapshots];
        let m = refused(l.begin(o));
        assert!(
            m.contains(&format!("field={field}_restored, len=65537")),
            "{m}"
        );
    }
    let mut o = open(1, 1);
    o.pages_restored = vec![page; MAX_LIST];
    o.snapshots_restored = vec![Digest32([9; 32]); MAX_LIST];
    l.begin(o).unwrap();
    l.record_step(1, draft(0, 3, 4), measured(1)).unwrap();
    for (pages, snapshots, field) in over {
        let mut c = close(StopReason::Budget);
        c.pages_published = vec![page; pages];
        c.snapshots_published = vec![Digest32([9; 32]); snapshots];
        let m = refused(l.finish(1, c, wall()).map(|r| r.body().step_count));
        assert!(
            m.contains(&format!("field={field}_published, len=65537")),
            "{m}"
        );
    }
    let mut c = close(StopReason::Budget);
    c.pages_published = vec![page; MAX_LIST];
    c.snapshots_published = vec![Digest32([9; 32]); MAX_LIST];
    // One token of a budget of one.
    l.finish(1, c, wall()).unwrap();
    l.begin(open(2, 1)).unwrap();
    l.finish(2, close(StopReason::Cancelled), wall()).unwrap();
    let back = CoreLog::decode_verified(&l.encode().unwrap(), l.head()).unwrap();
    assert_eq!(back.entries(), l.entries());
}

/// A part of exactly the limit is read (here: found missing), one byte more
/// is refused by its length.
#[test]
fn a_frame_part_is_held_to_the_limit_and_not_below_it() {
    use om_core::log::MAX_FRAME_BYTES;
    for (len, over) in [(MAX_FRAME_BYTES, false), (MAX_FRAME_BYTES + 1, true)] {
        let mut b = log().encode_header();
        b.push(1);
        b.extend((len as u32).to_le_bytes());
        let m = refused(CoreLog::decode_verified(&b, Digest32::ZERO));
        assert_eq!(m.contains("longer than the limit"), over, "{m}");
    }
}

/// The logs of versions 1 and 2, whose steps state whole states, are still
/// written and read, state no state at the end of a request, take no step that
/// states what it added, and are not compared with this version's.
#[test]
fn a_log_of_an_earlier_version_reads_back_as_one() {
    use om_core::StateScheme;
    let dir = Dir::new("log-earlier");
    let identity = Inputs::new(&dir).attach().unwrap();
    for (version, states) in [(1, StateScheme::Whole), (2, StateScheme::Leaves)] {
        let mut old = CoreLog::with_states(&identity, states);
        old.begin(open(1, 10)).unwrap();
        old.record_step(1, draft(0, 3, 4), measured(1)).unwrap();
        let head = old.head();
        let m = refused(old.record_step(1, added(1, 7), measured(1)));
        assert!(m.contains("in a log of whole states"), "{m}");
        let mut stated = close(StopReason::Budget);
        stated.state_at_end = Some(Digest32([9; 32]));
        let m = refused(old.finish(1, stated, END));
        assert!(m.contains("is not its last step's"), "{m}");
        let mut stated = close(StopReason::Budget);
        stated.page_at_end = Some(Digest32([9; 32]));
        let m = refused(old.finish(1, stated, END));
        assert!(m.contains("no step added a row to"), "{m}");
        assert_eq!(old.head(), head, "a refusal changes nothing");
        let end = old.finish(1, close(StopReason::Budget), END).unwrap();
        assert_eq!(end.body().state_at_end, None);

        let bytes = old.encode().unwrap();
        assert_eq!(bytes[11], version);
        let back = CoreLog::decode_verified(&bytes, old.head()).unwrap();
        assert_eq!(back.states(), states);
        let m = refused(compare(&back, &CoreLog::new(&identity)));
        assert!(m.contains("digest their states differently"), "{m}");
        for (what, edit) in [
            ("in a log of whole states", 0),
            ("is not its last step's", 1),
            ("no step added a row to", 2),
        ] {
            let m = forge_and_read(&old, |frames| forge_state(frames, edit)).unwrap_err();
            assert!(m.contains(what), "{m}");
        }
    }
}

const END: RequestMeasured = RequestMeasured { total_wall_ns: 1 };

/// A step that states only what it added to the state.
fn added(position: u32, d: u8) -> om_core::StepDraft {
    let mut s = draft(position, 3 + position, 4 + position);
    s.state_after = Reported::Value(Some(StateProof::Added(Digest32([d; 32]))));
    s
}

/// Frame 0, a step, states what it added; or frame 1, its request, a state
/// (1) or a page (2) at its end. The links between the frames are made again.
fn forge_state(frames: &mut [Frame], which: usize) {
    use om_core::ir::{RequestDeterministic, StepDeterministic};
    if which == 0 {
        let mut step = StepDeterministic::decode(&frames[0].body, 0).unwrap();
        step.state_after = Reported::Value(Some(StateProof::Added(Digest32([1; 32]))));
        frames[0] = frame(0x01, step.encode(), frames[0].measured.clone());
    } else {
        let mut end = RequestDeterministic::decode(&frames[1].body, 0).unwrap();
        let forged = Some(Digest32([1; 32]));
        if which == 1 {
            end.state_at_end = forged;
        } else {
            end.page_at_end = forged;
        }
        frames[1] = frame(0x02, end.encode(), frames[1].measured.clone());
    }
}

/// A step may state what it added to the state; the receipt of its request then
/// states the whole state after the last step, on writing and on reading.
#[test]
fn a_request_ends_with_the_whole_state_its_steps_added_to() {
    let whole = Digest32([20; 32]);
    let ends = |last: om_core::StepDraft, stated: Option<Digest32>| {
        let mut l = log();
        l.begin(open(1, 10)).unwrap();
        l.record_step(1, draft(0, 3, 4), measured(1)).unwrap();
        l.record_step(1, last, measured(1)).unwrap();
        let mut c = close(StopReason::Budget);
        c.state_at_end = stated;
        l.finish(1, c, END).map(drop)?;
        Ok::<_, om_ir::OmError>(l)
    };
    let end = |l: &CoreLog| request(l, 1).body().state_at_end;

    let l = ends(added(1, 7), Some(whole)).unwrap();
    assert_eq!(end(&l), Some(whole));
    let bytes = l.encode().unwrap();
    assert_eq!(bytes[11], 3);
    let back = CoreLog::decode_verified(&bytes, l.head()).unwrap();
    assert_eq!(back.entries(), l.entries());
    // A replay that added the same and ended in another state is told apart at
    // the end, one that added something else at its step.
    let other = ends(added(1, 7), Some(Digest32([21; 32]))).unwrap();
    match compare(&l, &other).unwrap().first_difference {
        Some(Difference::Request {
            entry: 2, fields, ..
        }) => {
            assert_eq!(fields, [RequestField::StateAtEnd])
        }
        d => panic!("{d:?}"),
    }
    let other = ends(added(1, 8), Some(whole)).unwrap();
    match compare(&l, &other).unwrap().first_difference {
        Some(Difference::Step {
            entry: 1, fields, ..
        }) => {
            assert_eq!(fields, [StepField::StateAfter])
        }
        d => panic!("{d:?}"),
    }

    let m = refused(ends(added(1, 7), None));
    assert!(m.contains("states no state at its end"), "{m}");
    let forged = |edit: fn(&mut om_core::ir::RequestDeterministic)| {
        forge_and_read(&l, |frames| {
            let mut body = om_core::ir::RequestDeterministic::decode(&frames[2].body, 0).unwrap();
            edit(&mut body);
            frames[2] = frame(0x02, body.encode(), frames[2].measured.clone());
        })
    };
    let m = forged(|b| b.state_at_end = None).unwrap_err();
    assert!(m.contains("states no state at its end"), "{m}");

    // A last step that states the whole state is the state at the end.
    let l = ends(draft(1, 4, 5), None).unwrap();
    assert_eq!(end(&l), Some(Digest32([9; 32])));
    assert!(ends(draft(1, 4, 5), Some(Digest32([9; 32]))).is_ok());
    let m = refused(ends(draft(1, 4, 5), Some(whole)));
    assert!(m.contains("is not its last step's"), "{m}");
    for (stated, what) in [
        (None, "field=state_at_end"),
        (Some(whole), "is not its last step's"),
    ] {
        let m = forge_and_read(&l, |frames| {
            let mut body = om_core::ir::RequestDeterministic::decode(&frames[2].body, 0).unwrap();
            body.state_at_end = stated;
            frames[2] = frame(0x02, body.encode(), frames[2].measured.clone());
        })
        .unwrap_err();
        assert!(m.contains(what), "{m}");
    }

    // A last step with no state has none at the end, whatever came before.
    let mut none = draft(1, 4, 5);
    none.state_after = Reported::Value(None);
    assert_eq!(end(&ends(none.clone(), None).unwrap()), None);
    let m = refused(ends(none, Some(whole)));
    assert!(m.contains("is not its last step's"), "{m}");
}

/// The page at a request's end is a field of its own, with the state or
/// without, and of a request that has steps.
#[test]
fn a_request_states_the_page_it_ends_in() {
    let page = Some(Digest32([30; 32]));
    let ends = |stated: Option<Digest32>, state: Option<StateProof>| {
        let mut l = log();
        l.begin(open(1, 10)).unwrap();
        let mut step = draft(0, 3, 4);
        step.state_after = Reported::Value(state);
        l.record_step(1, step, measured(1)).unwrap();
        let mut c = close(StopReason::Budget);
        c.page_at_end = stated;
        l.finish(1, c, END).unwrap();
        l
    };
    for state in [None, Some(StateProof::Whole(Digest32([9; 32])))] {
        let l = ends(page, state);
        let bytes = l.encode().unwrap();
        let back = CoreLog::decode_verified(&bytes, l.head()).unwrap();
        assert_eq!(back.entries(), l.entries());
        assert_eq!(request(&back, 1).body().page_at_end, page);
        match compare(&l, &ends(None, state)).unwrap().first_difference {
            Some(Difference::Request { fields, .. }) => {
                assert_eq!(fields, [RequestField::PageAtEnd])
            }
            d => panic!("{d:?}"),
        }
    }
    let mut l = log();
    l.begin(open(1, 10)).unwrap();
    let mut c = close(StopReason::Cancelled);
    c.page_at_end = page;
    let m = refused(l.finish(1, c, END));
    assert!(m.contains("no step added a row to"), "{m}");
}

// ------------------------------------------------- kernels bound per band (K-R3)

mod kernels {
    use super::*;
    use om_core::ir::KernelChoice;
    use om_core::KernelBinding;
    use om_engine_ir::ids::{BandId, OperationId, Phase, VariantId};
    use om_engine_ir::kernel::{Band, KernelVariant, Operation};

    fn band(rows: u32, context: u32) -> BandId {
        Band::of(Phase::Decode, rows, context).unwrap().id()
    }

    fn choice(o: Operation, v: KernelVariant) -> KernelChoice {
        KernelChoice {
            operation: o.id(),
            variant: v.id(),
            bytes_read: Reported::NotReported(NotReportedReason::NoPerKernelCounters),
        }
    }

    /// Plain data for the log's rules: which variant is bound where claims
    /// nothing about a machine.
    pub(super) fn binding() -> KernelBinding {
        KernelBinding::new(vec![(
            band(1, 3),
            vec![
                choice(Operation::Linear, KernelVariant::MlxQmv),
                choice(Operation::AttentionPaged, KernelVariant::RtPagedSdpa),
            ],
        )])
        .unwrap()
    }

    fn in_band(position: u32, token: u32, out: u32) -> om_core::StepDraft {
        let mut d = draft(position, token, out);
        d.band = Reported::Value(band(1, 3));
        d
    }

    #[test]
    fn a_bound_log_writes_the_kernels_of_each_steps_band_and_reads_them_back() {
        let mut l = log();
        l.bind_kernels(binding()).unwrap();
        l.begin(open(1, 10)).unwrap();
        l.record_step(1, in_band(0, 3, 4), measured(1)).unwrap();
        l.record_step(1, in_band(1, 4, 5), measured(2)).unwrap();
        let steps: Vec<_> = steps_of(&l, 1).into_iter().cloned().collect();
        for s in &steps {
            assert_eq!(
                s.body().kernels,
                Reported::Value(binding().get(band(1, 3)).unwrap().to_vec())
            );
            assert_eq!(s.body().version(), om_core::ir::STEP_KERNELS_VERSION);
        }
        l.finish(
            1,
            close(StopReason::Budget),
            RequestMeasured { total_wall_ns: 3 },
        )
        .unwrap();
        let bytes = l.encode().unwrap();
        let back = CoreLog::decode_verified(&bytes, l.head()).unwrap();
        assert_eq!(back.entries(), l.entries());
        // The same steps unbound are version 1 and differ in that field alone.
        let mut plain = log();
        plain.begin(open(1, 10)).unwrap();
        plain.record_step(1, in_band(0, 3, 4), measured(1)).unwrap();
        let a = steps_of(&plain, 1)[0].body().clone();
        assert!(a.is_version_1());
        assert_eq!(
            steps[0].body().differing_fields(&a),
            vec![StepField::Kernels]
        );
    }

    #[test]
    fn a_bound_log_refuses_a_step_with_no_band_or_in_a_band_it_did_not_bind() {
        let mut l = log();
        l.bind_kernels(binding()).unwrap();
        l.begin(open(1, 10)).unwrap();
        let mut d = in_band(0, 3, 4);
        d.band = Reported::NotReported(NotReportedReason::NoKernelRegistry);
        let m = refused(l.record_step(1, d, measured(1)));
        assert!(
            m.contains("a step of a run that bound kernels states no band")
                && m.contains("band=no_kernel_registry"),
            "{m}"
        );
        let mut d = in_band(0, 3, 4);
        d.band = Reported::Value(band(2, 3));
        let m = refused(l.record_step(1, d, measured(1)));
        assert!(
            m.contains("a step in a band the run bound no kernels for")
                && m.contains(&format!("band={:#06x}", band(2, 3).0)),
            "{m}"
        );
        assert_eq!(steps_of(&l, 1).len(), 0, "nothing was recorded");
    }

    #[test]
    fn kernels_are_bound_once_and_before_anything_is_recorded() {
        let mut l = log();
        l.bind_kernels(binding()).unwrap();
        let m = refused(l.bind_kernels(binding()));
        assert!(m.contains("kernels are bound twice"), "{m}");
        let mut l = log();
        l.begin(open(1, 10)).unwrap();
        let m = refused(l.bind_kernels(binding()));
        assert!(
            m.contains("kernels are bound after the log began") && m.contains("open=1"),
            "{m}"
        );
        assert!(l.kernels().is_none());
    }

    #[test]
    fn a_binding_is_refused_by_what_is_wrong_with_it() {
        let one = |b: BandId, list: Vec<KernelChoice>| refused(KernelBinding::new(vec![(b, list)]));
        assert!(refused(KernelBinding::new(vec![])).contains("a kernel binding with no band"));
        let m = one(
            BandId(1),
            vec![choice(Operation::Linear, KernelVariant::MlxEmbed)],
        );
        assert!(m.contains("a band id that is not a band"), "{m}");
        let m = one(band(1, 3), vec![]);
        assert!(m.contains("a band with no kernel"), "{m}");
        let mut bad = choice(Operation::Linear, KernelVariant::MlxEmbed);
        bad.operation = OperationId(0);
        assert!(one(band(1, 3), vec![bad]).contains("an unknown operation id"));
        let mut bad = choice(Operation::Linear, KernelVariant::MlxEmbed);
        bad.variant = VariantId(0);
        assert!(one(band(1, 3), vec![bad]).contains("an unknown variant id"));
        let m = one(
            band(1, 3),
            vec![
                choice(Operation::Linear, KernelVariant::MlxQmv),
                choice(Operation::Linear, KernelVariant::RtQmvRows),
            ],
        );
        assert!(m.contains("operations not strictly ascending"), "{m}");
        let list = vec![choice(Operation::Linear, KernelVariant::MlxQmv)];
        let m = refused(KernelBinding::new(vec![
            (band(1, 3), list.clone()),
            (band(1, 3), list),
        ]));
        assert!(m.contains("a band given twice"), "{m}");
    }

    #[test]
    fn a_forged_log_mixing_steps_that_name_kernels_with_steps_that_do_not_is_refused() {
        let mut l = log();
        l.bind_kernels(binding()).unwrap();
        assert_eq!(l.kernels(), Some(&binding()));
        l.begin(open(1, 10)).unwrap();
        l.record_step(1, in_band(0, 3, 4), measured(1)).unwrap();
        l.record_step(1, in_band(1, 4, 5), measured(2)).unwrap();
        l.finish(
            1,
            close(StopReason::Budget),
            RequestMeasured { total_wall_ns: 3 },
        )
        .unwrap();
        let m = forge_and_read(&l, |f| {
            let mut b = om_core::ir::StepDeterministic::decode(&f[0].body, 0).unwrap();
            b.kernels = Reported::NotReported(NotReportedReason::NoKernelRegistry);
            f[0] = frame(0x01, b.encode(), f[0].measured.clone());
        })
        .unwrap_err();
        assert!(
            m.contains("a log mixes steps that name their kernels with steps that do not")
                && m.contains("frame=1")
                && m.contains("step_version=2"),
            "{m}"
        );
    }
}

/// Packet MEM-5. The two requests recorded into a log that gives its entries
/// away after each one: the pieces are the file of a log that kept them, the
/// rules hold across the gap, and the log is refused as a file of its own.
#[test]
fn a_log_that_gives_its_frames_away_writes_the_same_file() {
    let whole = two_requests();
    let mut l = log();
    let mut file = l.encode_header();
    let take = |l: &mut CoreLog, file: &mut Vec<u8>| {
        file.extend(l.take_frames());
        assert!(l.entries().is_empty());
    };
    l.begin(open(1, 10)).unwrap();
    for (i, (tok, out)) in [(3u32, 4u32), (4, 5), (5, 6)].iter().enumerate() {
        l.record_step(1, draft(i as u32, *tok, *out), measured(10 + i as u64))
            .unwrap();
        // One given away or held is an entry of the chain all the same.
        assert_eq!(l.entry_count(), i + 1);
        take(&mut l, &mut file);
        assert_eq!(l.entry_count(), i + 1);
    }
    l.finish(
        1,
        close(StopReason::Budget),
        RequestMeasured { total_wall_ns: 99 },
    )
    .unwrap();
    take(&mut l, &mut file);
    // A closed id stays closed when its receipt is gone.
    refused(l.begin(open(1, 10)));
    l.begin(open(2, 10)).unwrap();
    l.record_step(2, draft(0, 7, 8), measured(5)).unwrap();
    l.finish(
        2,
        close(StopReason::EndToken),
        RequestMeasured { total_wall_ns: 7 },
    )
    .unwrap();
    take(&mut l, &mut file);
    assert!(l.take_frames().is_empty());
    assert_eq!(file, whole.encode().unwrap());
    assert_eq!((l.entry_count(), l.head()), (6, whole.head()));
    let e = refused(l.encode());
    assert!(e.contains("not whole") && e.contains("taken=6"), "{e}");
    // It began, though it holds nothing.
    let e = refused(l.bind_kernels(kernels::binding()));
    assert!(
        e.contains("after the log began") && e.contains("entries=6"),
        "{e}"
    );
    assert!(whole.whole().is_ok());
}

/// Whichever bit it is: the head, the identity, a digest, a time.
#[test]
fn no_log_with_one_bit_changed_is_accepted() {
    let l = two_requests();
    let mut bytes = l.encode().unwrap();
    for bit in 0..bytes.len() * 8 {
        bytes[bit / 8] ^= 1 << (bit % 8);
        let read = CoreLog::decode_verified(&bytes, l.head());
        assert!(read.is_err(), "bit {bit} changed, and the log was accepted");
        bytes[bit / 8] ^= 1 << (bit % 8);
    }
    CoreLog::decode_verified(&bytes, l.head()).unwrap();
}

/// A log that gave its entries away holds only a part of the run, so it is
/// not compared: two different runs would read as equal.
#[test]
fn a_log_that_gave_entries_away_is_not_compared() {
    let whole = two_requests();
    let mut gone = two_requests();
    gone.take_frames();
    let mut other = log();
    other.begin(open(1, 10)).unwrap();
    other.record_step(1, draft(0, 3, 99), measured(1)).unwrap();
    other.take_frames();
    for (a, b, which) in [
        (&gone, &other, "log=recorded"),
        (&gone, &whole, "log=recorded"),
        (&whole, &gone, "log=recomputed"),
    ] {
        let m = refused(compare(a, b));
        assert!(m.contains("not whole") && m.contains(which), "{m}");
    }
}

/// The receipt's list of refusals has the limit its reader holds it to.
#[test]
fn a_request_holds_no_more_refusals_than_its_receipt_is_read_with() {
    use om_core::ir::MAX_LIST;
    let mut l = log();
    l.begin(open(1, 10)).unwrap();
    let refusal = |i: usize| {
        let mut d = draft(0, 3, 0);
        d.position_start = i as u32;
        d.outputs = vec![RowOutput::Unused];
        d.refusal = Some(om_core::ir::StepRefusal {
            hole: om_ir::HoleId::Kernel01,
            operation: None,
        });
        d
    };
    for i in 0..MAX_LIST {
        l.record_step(1, refusal(i), measured(1)).unwrap();
    }
    let (head, entries) = (l.head(), l.entries().len());
    let m = refused(
        l.record_step(1, refusal(MAX_LIST), measured(1))
            .map(|s| s.body().step_index),
    );
    assert!(
        m.contains("more refused steps than a receipt holds") && m.contains("step_index=65536"),
        "{m}"
    );
    assert_eq!((l.head(), l.entries().len()), (head, entries));
    // A step that refused nothing still has its place.
    let mut last = draft(0, 3, 4);
    last.position_start = MAX_LIST as u32;
    l.record_step(1, last, measured(1)).unwrap();
    // What was taken in is sealed and read back.
    l.finish(
        1,
        close(StopReason::Refusal),
        RequestMeasured { total_wall_ns: 1 },
    )
    .unwrap();
    CoreLog::decode_verified(&l.encode().unwrap(), l.head()).unwrap();
}

/// A log read from bytes is a record that was read: its kernels and the
/// inputs of its open requests are not in it, so nothing is recorded into it.
#[test]
fn a_log_read_back_is_not_recorded_into() {
    let mut l = log();
    let empty = CoreLog::decode_verified(&l.encode().unwrap(), l.head()).unwrap();
    l.begin(open(1, 10)).unwrap();
    l.record_step(1, draft(0, 3, 4), measured(1)).unwrap();
    let mut file = l.encode_header();
    file.extend(l.take_frames());
    let unclosed = CoreLog::decode_verified_unclosed(&file, l.head()).unwrap();
    for mut back in [empty, unclosed] {
        let (head, entries) = (back.head(), back.entries().len());
        for (call, m) in [
            ("begin", refused(back.begin(open(2, 10)))),
            (
                "record_step",
                refused(
                    back.record_step(1, draft(1, 4, 5), measured(1))
                        .map(|s| s.body().step_index),
                ),
            ),
            (
                "finish",
                refused(
                    back.finish(
                        1,
                        close(StopReason::Budget),
                        RequestMeasured { total_wall_ns: 1 },
                    )
                    .map(|r| r.body().step_count),
                ),
            ),
            (
                "bind_kernels",
                refused(back.bind_kernels(kernels::binding())),
            ),
        ] {
            assert!(
                m.contains("a log read back is not recorded into")
                    && m.contains(&format!("call={call}")),
                "{call}: {m}"
            );
        }
        assert_eq!((back.head(), back.entries().len()), (head, entries));
    }
}

#[cfg(unix)]
#[test]
fn a_log_file_is_closed_to_other_accounts() {
    use std::os::unix::fs::PermissionsExt;
    let dir = Dir::new("log-mode");
    let path = dir.file("a.omlog");
    two_requests().write_new(&path).unwrap();
    let mode = std::fs::metadata(&path).unwrap().permissions().mode();
    assert_eq!(mode & 0o7777, 0o600);
}

/// The kernel stops the write part of the way: this test runs itself again
/// with the signal for the file size limit ignored, and the child lowers its
/// own limit once the log stands in memory (`prlimit`, of util-linux).
#[cfg(target_os = "linux")]
#[test]
fn a_log_write_that_fails_leaves_nothing_and_the_next_try_writes_it() {
    const PATH: &str = "OM_CORE_PART_WRITE";
    if let Some(path) = std::env::var_os(PATH) {
        let path = std::path::PathBuf::from(path);
        let l = two_requests();
        let lowered = std::process::Command::new("prlimit")
            .arg(format!("--pid={}", std::process::id()))
            .arg("--fsize=100")
            .status()
            .unwrap();
        assert!(lowered.success(), "{lowered}");
        let m = refused(l.write_new(&path));
        assert!(m.contains("cannot write the log file"), "{m}");
        assert!(m.contains("File too large"), "{m}");
        return;
    }
    let dir = Dir::new("log-part");
    let path = dir.file("a.omlog");
    let out = std::process::Command::new("sh")
        .args(["-c", "trap '' XFSZ; exec \"$0\" \"$@\""])
        .arg(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "a_log_write_that_fails_leaves_nothing_and_the_next_try_writes_it",
        ])
        .env(PATH, &path)
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && said.contains("1 passed"), "{said}");
    assert!(!path.exists(), "a part file stayed");
    let l = two_requests();
    assert_eq!(l.write_new(&path).unwrap(), l.head());
}
