//! The engine binding against the real `native/rt` engine (CPU reference
//! executor): what a step returns, and what the engine refuses, in its own
//! words.
//!
//! Provenance: written in this repository (first added in commit 2451105,
//! 2026-12-13, "P2-37: identity record, sealed step and request receipts,
//! chained log, replay, engine binding").

use om_engine_ir::fact::Fact;
use om_engine_ir::model::{
    Attention, Dtype, FamilyStatus, FfnKind, LayerDescription, Mixer, ModelDescription,
    ModelNumerics, Origin, Position, RopeKind, RopeLayout, RopeOrigin, RotaryPairs, Span,
};
use om_engine_sys::engine::{Engine, PageId, PoolConfig, Sample, SeqPlan, StepPlan, StepProgram};

fn attention() -> LayerDescription {
    LayerDescription {
        mixer: Mixer::Attention(Attention {
            span: Span::Global,
            q_heads: 4,
            kv_heads: 2,
            head_dim: 8,
            scale: 1.0 / (8.0f32).sqrt(),
            position: Position::Rope {
                kind: RopeKind::Default,
                fraction: 1.0,
                pairs: RotaryPairs {
                    dims: 8,
                    freq_dims: 8,
                    layout: RopeLayout::Interleaved,
                },
                theta: 10000.0,
                origin: RopeOrigin {
                    scheme: Origin::Stated,
                    theta: Origin::Stated,
                    fraction: Origin::Stated,
                },
            },
            kv_source: None,
        }),
        ffn: FfnKind::Dense,
    }
}

fn model(recurrent: bool) -> ModelDescription {
    let mut layers = vec![attention(), attention()];
    if recurrent {
        layers.push(LayerDescription {
            mixer: Mixer::GatedDelta { state_elems: 64 },
            ffn: FfnKind::Dense,
        });
    }
    layers.push(attention());
    ModelDescription {
        layers,
        hidden_size: 32,
        vocab_size: 256,
        dtype: Some(Dtype::F32),
        family: FamilyStatus::Unlisted,
        conventions: vec![],
        tppe: None,
        injections: vec![],
        feature_levels: 0,
        numerics: ModelNumerics::UNKNOWN,
        experts: Fact::NotApplicable,
    }
}

fn pool() -> PoolConfig {
    PoolConfig {
        page_tokens: 4,
        page_count: 8,
        snapshot_count: 4,
        max_in_flight: 1,
    }
}

fn engine(recurrent: bool) -> Engine {
    Engine::reference(&model(recurrent), Dtype::F32, [7; 32], pool()).unwrap()
}

fn prefill(e: &mut Engine, sample: Sample) -> (StepPlan, Vec<PageId>) {
    let pages = e.alloc_pages(2).unwrap();
    let snap = e.alloc_snapshots(1).unwrap()[0];
    let plan = StepPlan {
        plan_id: 5,
        seqs: vec![SeqPlan {
            seq_id: 1,
            context_len: 0,
            tokens: vec![1, 2, 3, 4, 5],
            pages: pages.clone(),
            snapshot_in: None,
            snapshot_out: Some(snap),
            sample,
            emit_logits: true,
        }],
    };
    (plan, pages)
}

#[test]
fn caps_are_what_the_header_computes() {
    let e = engine(true);
    let c = e.caps();
    assert_eq!(
        (c.layer_count, c.attention_layers, c.recurrent_layers),
        (4, 3, 1)
    );
    assert_eq!((c.page_tokens, c.page_count, c.snapshot_count), (4, 8, 4));
    assert_eq!(c.max_in_flight, 1, "the pool's max_in_flight, read back");
    for n in [2, 3] {
        let pool = PoolConfig {
            max_in_flight: n,
            ..pool()
        };
        let e = Engine::reference(&model(true), Dtype::F32, [7; 32], pool).unwrap();
        assert_eq!(e.caps().max_in_flight, n);
    }
    // three attention layers, K and V, 4 tokens, 2 kv heads, head dim 8, f32
    assert_eq!(c.page_bytes, 3 * 2 * 4 * 2 * 8 * 4);
    assert_eq!(c.snapshot_bytes, 256);
    assert_eq!((c.page_dtype, c.snapshot_dtype), (Dtype::F32, Dtype::F32));
    assert_eq!(e.vocab(), 256);
}

/// The reference executor hashes tokens and has no hidden state: it says so,
/// and the engine runs the plain step afterwards.
#[test]
fn a_tapped_step_is_refused_by_name_without_a_hidden_state() {
    let mut e = engine(true);
    let (mut plan, _) = prefill(&mut e, Sample::Greedy);
    let (report, hidden) = e.run_tapped(&plan).unwrap_or_else(|_| panic!("submit"));
    assert_ne!(report.status, 0);
    assert!(
        report
            .failure
            .contains("it has no hidden state to return (emit_logits 2)"),
        "{}",
        report.failure
    );
    assert!(hidden.is_empty() && report.logits.is_empty());
    assert_eq!(e.run(&plan).unwrap().logits.len(), 256);
    plan.seqs[0].emit_logits = false;
    assert!(e.run_tapped(&plan).is_err());
}

#[test]
fn a_step_returns_a_token_logits_a_receipt_and_changes_the_pages() {
    let mut e = engine(true);
    let (plan, pages) = prefill(&mut e, Sample::Greedy);
    let before = e.read_page(pages[0]).unwrap();
    let out = e.run(&plan).unwrap();
    assert_eq!(out.plan_id, 5);
    assert_eq!(out.seqs.len(), 1);
    assert_eq!(out.seqs[0].tokens.len(), 1);
    assert!(out.seqs[0].tokens[0] < 256);
    assert_eq!(out.seqs[0].snapshot_out, plan.seqs[0].snapshot_out);
    assert_eq!(out.logits.len(), 256);
    // greedy: the token is the lowest index among the maxima of the logits
    let max = out.logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let first_max = out.logits.iter().position(|v| *v == max).unwrap();
    assert_eq!(out.seqs[0].tokens[0] as usize, first_max);
    assert_ne!(out.receipt_sha256, [0u8; 32]);
    assert!(out.timeline.submit_ns <= out.timeline.start_ns);
    assert!(out.timeline.start_ns <= out.timeline.exec_end_ns);
    assert!(out.timeline.exec_end_ns <= out.timeline.done_ns);
    let after = e.read_page(pages[0]).unwrap();
    assert_ne!(before, after, "the step wrote the first page");
    assert_eq!(after.len() as u64, e.caps().page_bytes);
    let state = e.read_snapshot(plan.seqs[0].snapshot_out.unwrap()).unwrap();
    assert_eq!(state.len(), 256);
    assert!(state.iter().any(|b| *b != 0));
}

#[test]
fn two_engines_given_the_same_plan_return_the_same_bytes() {
    let run = |sample| {
        let mut e = engine(true);
        let (plan, pages) = prefill(&mut e, sample);
        let out = e.run(&plan).unwrap();
        let page = e.read_page(pages[1]).unwrap();
        (
            out.seqs[0].tokens.clone(),
            out.receipt_sha256,
            out.logits,
            page,
        )
    };
    assert_eq!(run(Sample::Greedy), run(Sample::Greedy));
    let seeded = Sample::Seeded {
        seed: 7,
        temperature: 0.8,
        top_p: 0.9,
        top_k: 20,
    };
    assert_eq!(run(seeded), run(seeded));
    // another weights fingerprint is another receipt
    let mut other = Engine::reference(&model(true), Dtype::F32, [8; 32], pool()).unwrap();
    let (plan, _) = prefill(&mut other, Sample::Greedy);
    let r = other.run(&plan).unwrap().receipt_sha256;
    assert_ne!(r, run(Sample::Greedy).1);
}

#[test]
fn the_engine_s_refusals_come_back_in_its_own_words() {
    let mut e = engine(true);
    // too few pages for the plan
    let (mut plan, _) = prefill(&mut e, Sample::Greedy);
    plan.seqs[0].pages.pop();
    let m = e.run(&plan).unwrap_err().to_string();
    println!("{m}");
    assert!(m.starts_with("engine.submit: the engine refused"), "{m}");
    assert!(
        m.contains("status=1 (INVALID_ARGUMENT)") && m.contains("message=\""),
        "{m}"
    );

    // a stale page
    let mut e = engine(false);
    let pages = e.alloc_pages(1).unwrap();
    e.free_pages(&pages).unwrap();
    let m = e.read_page(pages[0]).unwrap_err().to_string();
    assert!(m.contains("status=2 (STALE_REF)"), "{m}");
    assert!(e.free_pages(&pages).is_err(), "a page is not freed twice");

    // a page write of the wrong size
    let page = e.alloc_pages(1).unwrap()[0];
    let m = e.write_page(page, &[0u8; 5]).unwrap_err().to_string();
    assert!(
        m.contains("engine.page_write") && m.contains("INVALID_ARGUMENT"),
        "{m}"
    );
    let bytes = e.read_page(page).unwrap();
    e.write_page(page, &bytes).unwrap();

    // an exhausted pool
    let m = e.alloc_pages(100).unwrap_err().to_string();
    assert!(m.contains("status=3 (OUT_OF_PAGES)"), "{m}");

    // a model with no recurrence has snapshots of no bytes
    assert_eq!(e.caps().snapshot_bytes, 0);
}

#[test]
fn a_pool_the_header_forbids_is_refused_at_create() {
    let mut p = pool();
    p.page_tokens = 3;
    let m = Engine::reference(&model(false), Dtype::F32, [0; 32], p)
        .err()
        .unwrap()
        .to_string();
    assert!(m.starts_with("engine.create: the engine refused"), "{m}");
    assert!(m.contains("page_tokens"), "{m}");
}

#[test]
fn page_ids_pack_the_generation_above_the_index() {
    let mut e = engine(false);
    let a = e.alloc_pages(1).unwrap()[0];
    assert_eq!(a.packed() & 0xFFFF_FFFF, u64::from(a.index));
    assert_eq!(a.packed() >> 32, u64::from(a.generation));
    assert!(a.generation >= 1);
    e.free_pages(&[a]).unwrap();
    let b = e.alloc_pages(1).unwrap()[0];
    assert_ne!(
        a.packed(),
        b.packed(),
        "a reused slot has another generation"
    );
}

#[test]
fn run_detailed_keeps_every_status_and_run_is_built_on_it() {
    use om_engine_sys::engine::RunFailure;
    // The same plan on two engines: `run` and `run_detailed` agree on every
    // value that both return.
    let mut a = engine(true);
    let (plan_a, _) = prefill(&mut a, Sample::Greedy);
    let outcome = a.run(&plan_a).unwrap();
    let mut b = engine(true);
    let (plan_b, _) = prefill(&mut b, Sample::Greedy);
    let report = b.run_detailed(&plan_b).unwrap();
    assert_eq!(report.status, 0);
    assert_eq!(report.failure, "");
    assert_eq!(report.plan_id, outcome.plan_id);
    assert_eq!(report.receipt_sha256, outcome.receipt_sha256);
    assert_eq!(report.logits, outcome.logits);
    assert_eq!(report.seqs.len(), 1);
    assert_eq!(report.seqs[0].status, 0);
    assert_eq!(report.seqs[0].tokens, outcome.seqs[0].tokens);
    assert_eq!(report.seqs[0].snapshot_out, outcome.seqs[0].snapshot_out);
    assert_eq!(
        report.seqs[0].accepted_drafts, 0,
        "no draft can be planned, so none is accepted"
    );

    // A plan the engine's validator refuses is an engine refusal with its
    // status code, not a text to parse.
    let mut e = engine(true);
    let (mut plan, _) = prefill(&mut e, Sample::Greedy);
    plan.seqs[0].pages.pop();
    match e.run_detailed(&plan).unwrap_err() {
        RunFailure::Engine(r) => {
            assert_eq!(r.site, "submit");
            assert_eq!(r.status, 1, "RT_INVALID_ARGUMENT");
            assert!(!r.message.is_empty());
        }
        other => panic!("expected an engine refusal, got {other}"),
    }

    // A page freed behind the plan's back is a stale reference.
    let mut e = engine(true);
    let (plan, pages) = prefill(&mut e, Sample::Greedy);
    e.free_pages(&pages[1..]).unwrap();
    match e.run_detailed(&plan).unwrap_err() {
        RunFailure::Engine(r) => {
            assert_eq!(r.site, "submit");
            assert_eq!(r.status, 2, "RT_STALE_REF");
            assert!(r.message.contains("stale page"), "{}", r.message);
        }
        other => panic!("expected an engine refusal, got {other}"),
    }
    // `run` reports the same refusal as text.
    let m = e.run(&plan).unwrap_err().to_string();
    assert!(m.contains("status=2 (STALE_REF)"), "{m}");
}

/// Packet SV-7b: the switch goes through the wrapper, changes nothing the step
/// returns, and is fixed once a step has been submitted.
#[test]
fn the_content_check_changes_no_output_and_is_fixed_at_the_first_step() {
    let mut off = engine(true);
    let mut on = engine(true);
    on.set_content_check(true).unwrap();
    let (plan_off, _) = prefill(&mut off, Sample::Greedy);
    let (plan_on, _) = prefill(&mut on, Sample::Greedy);
    let (a, b) = (off.run(&plan_off).unwrap(), on.run(&plan_on).unwrap());
    assert_eq!(a.seqs[0].tokens, b.seqs[0].tokens);
    assert_eq!(a.receipt_sha256, b.receipt_sha256);
    let m = on.set_content_check(false).unwrap_err().to_string();
    assert!(m.contains("BUSY"), "{m}");
}

/// Packet S-7b. The reference executor has no overlapped step: turning it on
/// is refused, turning it off and ending a sequence are not, and it counts
/// nothing.
#[test]
fn the_reference_executor_refuses_the_overlapped_step() {
    let mut e = engine(true);
    let m = e.set_overlap(true).unwrap_err().to_string();
    assert!(
        m.contains("UNSUPPORTED") && m.contains("no overlapped step"),
        "{m}"
    );
    e.set_overlap(false).unwrap();
    let (plan, _) = prefill(&mut e, Sample::Greedy);
    e.run(&plan).unwrap();
    e.end_sequence(plan.seqs[0].seq_id).unwrap();
    e.end_sequence(u64::MAX).unwrap();
    assert_eq!(e.overlap_stats().unwrap(), Default::default());
    let m = e.set_overlap(false).unwrap_err().to_string();
    assert!(m.contains("BUSY"), "{m}");
}

/// Packet T-S1a. The reference executor has no step program: turning it on
/// is refused by name, turning it off is not, it counts nothing, and the
/// setting is fixed once a plan has been submitted.
#[test]
fn the_reference_executor_refuses_the_step_program() {
    let mut e = engine(true);
    let m = e
        .set_step_program(StepProgram::Compiled)
        .unwrap_err()
        .to_string();
    assert!(
        m.contains("UNSUPPORTED") && m.contains("no step program"),
        "{m}"
    );
    e.set_step_program(StepProgram::Off).unwrap();
    let (plan, _) = prefill(&mut e, Sample::Greedy);
    e.run(&plan).unwrap();
    assert_eq!(e.step_program_stats().unwrap(), Default::default());
    let m = e
        .set_step_program(StepProgram::Off)
        .unwrap_err()
        .to_string();
    assert!(m.contains("BUSY"), "{m}");
}

/// Packet GDN-REPLAY: the reference executor has no verify pass, so it takes
/// `Keep` (which changes nothing) and refuses `Replay` by name; the engine
/// reports the mode it holds and no replays.
#[test]
fn the_gdn_verify_mode_is_kept_and_replay_is_refused_without_a_verify_pass() {
    use om_engine_sys::engine::GdnVerify;
    let mut e = engine(true);
    let st = e.gdn_verify_stats().expect("stats");
    assert_eq!(
        (st.mode, st.replays, st.replayed_rows),
        (GdnVerify::Keep, 0, 0)
    );
    e.set_gdn_verify(GdnVerify::Keep).expect("keep");
    let err = e.set_gdn_verify(GdnVerify::Replay).unwrap_err().to_string();
    assert!(
        err.contains("set_gdn_verify") && err.contains("no verify pass to replay"),
        "{err}"
    );
    assert_eq!(e.gdn_verify_stats().expect("stats").mode, GdnVerify::Keep);
}
