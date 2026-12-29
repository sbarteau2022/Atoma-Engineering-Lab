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
use om_engine_sys::engine::{
    Engine, PageId, PoolConfig, Sample, SeqPlan, SeqTops, StepPlan, StepProgram, TOP_IDS, TOP_LAST,
};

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
    let mut bytes = e.read_page(page).unwrap();
    bytes[0] ^= 1;
    e.write_page(page, &bytes).unwrap();
    assert_eq!(e.read_page(page).unwrap(), bytes);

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

/// One decode row after `from`, the step that left the sequence's state.
fn decode(
    e: &mut Engine,
    from: &StepPlan,
    context_len: u32,
    token: u32,
    pages: &[PageId],
) -> StepPlan {
    let mut plan = from.clone();
    plan.plan_id += 1;
    let s = &mut plan.seqs[0];
    s.context_len = context_len;
    s.tokens = vec![token];
    s.pages = pages.to_vec();
    s.snapshot_in = s.snapshot_out;
    s.snapshot_out = Some(e.alloc_snapshots(1).unwrap()[0]);
    plan
}

/// Packet ASYNC-1: two steps in flight, the second fed the first's token by
/// the engine. Each report carries what its own step left behind.
#[test]
fn a_relayed_step_is_the_step_with_the_token_and_each_capture_is_its_own() {
    let mut e = Engine::reference(
        &model(true),
        Dtype::F32,
        [7; 32],
        PoolConfig {
            max_in_flight: 2,
            ..pool()
        },
    )
    .unwrap();
    assert!(!e.capture());
    e.set_capture(true).unwrap();
    assert!(e.capture());
    let (first, pages) = prefill(&mut e, Sample::Greedy);
    let second = decode(&mut e, &first, 5, 0, &pages);
    let [s0, s1] = [&first, &second].map(|p| p.seqs[0].snapshot_out.unwrap());
    let a = e.submit(&first, &[], &[]).unwrap();
    let b = e.submit(&second, &[], &[1]).unwrap();
    assert_eq!((a.plan_id(), b.plan_id()), (5, 6));
    let (a, b) = (e.collect(a).unwrap(), e.collect(b).unwrap());

    let (ca, cb) = (a.capture.unwrap(), b.capture.unwrap());
    assert_eq!((ca.pages.len(), ca.snapshots.len()), (2, 1));
    assert_eq!((cb.pages.len(), cb.snapshots.len()), (1, 1));
    assert_eq!(cb.page(pages[0]), None, "the second step did not write it");
    assert_eq!(cb.snapshot(s0), None);
    let now = e.read_page(pages[1]).unwrap();
    assert_eq!(cb.page(pages[1]), Some(&now[..]));
    assert_ne!(ca.page(pages[1]), Some(&now[..]), "as the first left it");
    assert_eq!(ca.page(pages[0]), Some(&e.read_page(pages[0]).unwrap()[..]));
    assert_eq!(cb.snapshot(s1), Some(&e.read_snapshot(s1).unwrap()[..]));
    assert_eq!(ca.snapshot(s0), Some(&e.read_snapshot(s0).unwrap()[..]));
    // Packet STATE-ADD: a prompt does not say what it added, one token does.
    assert_eq!((ca.update(s0), cb.update(s0)), (None, None));
    assert!(e.lease_update(s0).unwrap().is_none());
    let mut added = e.lease_update(s1).unwrap().unwrap();
    assert_eq!(cb.update(s1), Some(&added.parts().unwrap().concat()[..]));

    // The same two steps, the token carried by the caller.
    let mut solo = engine(true);
    let (first, pages) = prefill(&mut solo, Sample::Greedy);
    let token = solo.run(&first).unwrap().seqs[0].tokens[0];
    let next = decode(&mut solo, &first, 5, token, &pages);
    let out = solo.run(&next).unwrap();
    assert_eq!(b.logits, out.logits);
    assert_eq!(b.seqs[0].tokens, out.seqs[0].tokens);
}

#[test]
fn a_relay_or_drafts_the_plan_cannot_carry_are_refused_by_name() {
    let mut e = engine(true);
    let (first, pages) = prefill(&mut e, Sample::Greedy);
    let relayed = decode(&mut e, &first, 5, 0, &pages);
    let real = decode(&mut e, &first, 5, 9, &pages);
    let mut two = relayed.clone();
    two.seqs.push(relayed.seqs[0].clone());
    two.seqs[1].seq_id = 2;
    let placeholder = "must have the one placeholder token 0 and no drafts";
    for (plan, drafts, relay, want) in [
        (&relayed, &[][..], &[1, 1][..], "is named twice"),
        (&relayed, &[], &[3], "is not in the plan"),
        (&real, &[], &[1], placeholder),
        (&relayed, &[4], &[1], placeholder),
        (&two, &[4], &[], "drafts belong to a plan of one sequence"),
    ] {
        let m = e.submit(plan, drafts, relay).unwrap_err().to_string();
        assert!(m.starts_with("engine.submit: ") && m.contains(want), "{m}");
    }
}

/// Packet U-1: the accepted drafts and one more, with a row of logits for the
/// query and for each draft, the rejected one's included.
#[test]
fn drafts_are_accepted_while_they_are_the_solo_steps_tokens() {
    let mut solo = engine(true);
    let (mut plan, pages) = prefill(&mut solo, Sample::Greedy);
    let mut tokens = vec![solo.run(&plan).unwrap().seqs[0].tokens[0]];
    let mut logits = Vec::new();
    for at in 5..8 {
        plan = decode(&mut solo, &plan, at, *tokens.last().unwrap(), &pages);
        let out = solo.run(&plan).unwrap();
        tokens.push(out.seqs[0].tokens[0]);
        logits.extend(out.logits);
    }

    let mut e = engine(true);
    let (first, mut pages) = prefill(&mut e, Sample::Greedy);
    e.run(&first).unwrap();
    pages.extend(e.alloc_pages(1).unwrap());
    let plan = decode(&mut e, &first, 5, tokens[0], &pages);
    let wrong = (tokens[3] + 1) % 256;
    let drafts = [tokens[1], tokens[2], wrong];
    let report = e.run_drafted(&plan, &drafts).unwrap();
    assert_eq!(report.seqs[0].tokens, tokens[1..]);
    assert_eq!(report.seqs[0].accepted_drafts, 2);
    assert_eq!(report.logits.len(), 4 * 256);
    assert_eq!(report.logits[..3 * 256], logits);
}

/// Packet DRAFT-M1: with ranks on a step returns, for every token it gives,
/// the eight best of the row it was picked from, in the order a stable sort of
/// that row's logits has, and of the last row the 64 best and how unlikely;
/// the step itself is the one without. A seeded sequence has none.
#[test]
fn the_ranks_are_a_stable_sort_of_each_kept_row_and_change_nothing() {
    let run = |ranks: bool| {
        let mut e = engine(true);
        e.set_tops(ranks).unwrap();
        let (first, pages) = prefill(&mut e, Sample::Greedy);
        let one = e.run_detailed(&first).unwrap();
        let mut plan = decode(&mut e, &first, 5, one.seqs[0].tokens[0], &pages);
        let guess = e.run(&plan).unwrap().seqs[0].tokens[0];
        // The same position again, the token it gave drafted and a wrong one after it.
        let two = e.run_drafted(&plan, &[guess, (guess + 1) % 256]).unwrap();
        plan.seqs[0].sample = Sample::Seeded {
            seed: 1,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
        };
        let three = e.run_detailed(&plan).unwrap();
        (one, two, three)
    };
    let (one, two, three) = run(true);
    let (a, b, c) = run(false);
    for (on, off) in [(&one, &a), (&two, &b), (&three, &c)] {
        assert_eq!((&on.seqs, &on.logits), (&off.seqs, &off.logits));
        assert_eq!(on.receipt_sha256, off.receipt_sha256);
        assert!(off.tops.is_empty());
    }
    assert_eq!(three.tops, [SeqTops::default()]);
    assert!(two.seqs[0].tokens.len() >= 2, "a draft was accepted");
    for r in [&one, &two] {
        let t = &r.tops[0];
        assert_eq!(t.rows.len(), r.seqs[0].tokens.len());
        let mut last = Vec::new();
        for (row, ranks) in r.logits.chunks(256).zip(&t.rows) {
            let mut order: Vec<u32> = (0..256).collect();
            order.sort_by(|x, y| row[*y as usize].total_cmp(&row[*x as usize]));
            assert_eq!(ranks[..], order[..TOP_IDS]);
            let sum: f64 = row.iter().map(|v| f64::from(*v).exp()).sum();
            let odds = |t: &u32| {
                let p = f64::from(row[*t as usize]).exp() / sum;
                (*t, (-p.ln() * 1000.0).round() as u32)
            };
            last = order[..TOP_LAST].iter().map(odds).collect();
        }
        assert_eq!(t.last, last);
    }
}

/// Packets DRAFT-M1 and DRAFT-ON: ranks, and holding the step ahead back,
/// change between steps and not during one; the second is a no-op where
/// nothing is enqueued ahead.
#[test]
fn ranks_and_the_step_ahead_are_changed_between_steps_only() {
    let mut e = engine(true);
    e.hold_ahead(true).unwrap();
    let (plan, pages) = prefill(&mut e, Sample::Greedy);
    let pending = e.submit(&plan, &[], &[]).unwrap();
    let busy = |r: Result<(), om_ir::OmError>| {
        let m = r.unwrap_err().to_string();
        assert!(m.contains("BUSY"), "{m}");
    };
    busy(e.set_tops(true));
    busy(e.hold_ahead(false));
    let first = e.collect(pending).unwrap();
    assert!(first.tops.is_empty());
    e.hold_ahead(false).unwrap();
    let next = decode(&mut e, &plan, 5, first.seqs[0].tokens[0], &pages);
    for on in [true, false, true] {
        e.set_tops(on).unwrap();
        let tops = e.run_detailed(&next).unwrap().tops;
        assert_eq!(tops.len(), usize::from(on));
        assert!(tops.iter().all(|t| t.rows.len() == 1));
    }
}

/// Packet STATE-ADD. A step of one token changes one row of its page, and the
/// engine hands out that row, live or out of a copy.
#[test]
fn a_step_of_one_token_changes_the_row_the_engine_hands_out_and_no_other() {
    let mut e = engine(true);
    let (mut first, pages) = prefill(&mut e, Sample::Greedy);
    first.seqs[0].tokens.pop();
    first.seqs[0].tokens.pop();
    first.seqs[0].pages.pop();
    let held = first.seqs[0].tokens.len() as u32;
    e.run(&first).unwrap();
    let before = e.read_page(pages[0]).unwrap();
    let second = decode(&mut e, &first, held, 9, &pages[..1]);
    e.run(&second).unwrap();
    let after = e.read_page(pages[0]).unwrap();
    assert_ne!(before, after);
    let per_page = e.caps().page_tokens;
    for row in 0..per_page {
        let new = e.page_row(pages[0], None, row).unwrap();
        assert_eq!(new.len() as u64, e.page_row_bytes());
        assert_eq!(new, e.page_row(pages[0], Some(&after), row).unwrap());
        let old = e.page_row(pages[0], Some(&before), row).unwrap();
        assert_eq!(old != new, row == held, "row {row}");
    }
    e.page_row(pages[0], None, per_page).unwrap_err();
    let short = e.page_row(pages[0], Some(&after[1..]), 0).unwrap_err();
    assert!(short.to_string().contains("not one page"), "{short}");
}

/// A cached digest of a page holds while its stamp does, so every call that
/// may write a page moves that page's stamp, and a step moves no other's.
#[test]
fn a_page_s_stamp_moves_with_every_write_and_with_no_other_page_s() {
    let mut e = engine(true);
    let (mut first, mut pages) = prefill(&mut e, Sample::Greedy);
    first.seqs[0].tokens.pop();
    first.seqs[0].pages.pop();
    pages.extend(e.alloc_pages(1).unwrap());
    let stamps = |e: &Engine| -> Vec<u64> {
        let of = |p: &PageId| e.page_write_stamp(*p).unwrap();
        pages.iter().map(of).collect()
    };
    // Which of the three pages moved since `last`.
    let mut last = stamps(&e);
    let mut moved = |e: &Engine| {
        let now = stamps(e);
        let which: Vec<usize> = (0..3).filter(|i| now[*i] != last[*i]).collect();
        last = now;
        which
    };
    e.run(&first).unwrap();
    assert_eq!(moved(&e), [0]);
    let second = decode(&mut e, &first, 4, 9, &pages[..2]);
    e.run(&second).unwrap();
    assert_eq!(moved(&e), [1], "a full page is not written again");
    let plan = decode(&mut e, &second, 5, 9, &pages);
    e.run_drafted(&plan, &[1, 2, 3]).unwrap();
    assert_eq!(moved(&e), [1, 2], "the drafts' rows count");
    e.write_page(pages[0], &[1]).unwrap_err();
    assert_eq!(moved(&e), [0], "a refused write counts");
    e.free_pages(&pages[2..]).unwrap();
    assert_eq!(moved(&e), [2]);
    e.alloc_pages(1).unwrap();
    assert_eq!(moved(&e), [2]);
    e.read_page(pages[0]).unwrap();
    assert_eq!(moved(&e), [0usize; 0]);
    let beyond = PageId {
        index: 8,
        generation: 1,
    };
    assert_eq!(e.page_write_stamp(beyond), None);
}

#[test]
fn a_snapshot_is_written_whole_read_back_and_gone_once_freed() {
    let mut e = engine(true);
    let snap = e.alloc_snapshots(1).unwrap()[0];
    let bytes: Vec<u8> = (0..=255).collect();
    e.write_snapshot(snap, &bytes).unwrap();
    assert_eq!(e.read_snapshot(snap).unwrap(), bytes);
    let m = e.write_snapshot(snap, &bytes[1..]).unwrap_err().to_string();
    assert!(m.contains("INVALID_ARGUMENT"), "{m}");
    assert!(e.lease_snapshot(snap).unwrap().is_none(), "a pool row");
    assert!(e.lease_update(snap).unwrap().is_none(), "no step wrote it");
    e.free_snapshots(&[snap]).unwrap();
    for m in [
        e.read_snapshot(snap).map(drop),
        e.lease_snapshot(snap).map(drop),
        e.lease_update(snap).map(drop),
        e.free_snapshots(&[snap]),
    ] {
        let m = m.unwrap_err().to_string();
        assert!(m.contains("STALE_REF"), "{m}");
    }
}

/// The switches and counts of the MLX executor: this one says it lacks them,
/// and what the engine itself keeps is fixed at the first step.
#[test]
fn what_the_reference_executor_lacks_is_refused_and_settings_end_with_a_step() {
    use om_engine_sys::engine::Math;
    let mut e = engine(true);
    let refused = |r: Result<(), om_ir::OmError>, status: &str| {
        let m = r.unwrap_err().to_string();
        assert!(m.contains(&format!("({status})")), "{m}");
    };
    refused(e.set_math(Math::Pinned), "UNSUPPORTED");
    refused(e.set_math(Math::Fixed), "INVALID_ARGUMENT");
    refused(e.set_cache_limit(1), "UNSUPPORTED");
    refused(e.set_cache_limit(0), "INVALID_ARGUMENT");
    refused(e.memory().map(drop), "UNSUPPORTED");
    refused(e.kernel_answer().map(drop), "UNSUPPORTED");
    e.set_math(Math::Library).unwrap();
    e.set_state_residency(true).unwrap();
    let (plan, _) = prefill(&mut e, Sample::Greedy);
    e.run(&plan).unwrap();
    assert_eq!(e.math_stats().unwrap(), Default::default());
    assert_eq!(e.rows_in_one_pass().unwrap(), (0, 0));
    assert_eq!(e.passes_joined().unwrap(), 0);
    e.state_counts().unwrap();
    refused(e.set_math(Math::Library), "BUSY");
    refused(e.set_state_residency(false), "BUSY");
    refused(e.set_capture(true), "BUSY");
    assert!(!e.capture(), "a refused switch did not turn");
}
