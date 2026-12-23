//! Packet B1-LANE: drafts through the core. A policy with a draft rule is
//! asked for drafts only for a step of one greedy decode sequence; the plan
//! carries them and the pages their rows fall on; a result's accepted drafts
//! become generated tokens; every wrong answer, of the policy or of the
//! result, is refused by name.
//!
//! The "engine" here is the scripted one of `support.rs` extended to verify:
//! row j of a step is the scripted token at position `context_len + j`, and a
//! draft is accepted while it equals the row before it. That is the exact
//! greedy verify of U-1 stated over the scripted tokens, so a drafted run
//! must produce the tokens of the run without drafts.
//!
//! Provenance: written in this repository (2026-12-18, packet B1-LANE). No
//! source file is carried.

use super::support::*;
use super::*;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// How the test policy drafts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Drafter {
    /// The scripted engine's own next tokens, `cap` of them: all accepted.
    Oracle,
    /// The scripted tokens with the second one changed: one accepted.
    SecondWrong,
    /// One more than the cap.
    OverCap,
    /// A token at the vocabulary size.
    OutOfVocab,
    /// The request's stop token.
    StopToken,
}

struct DraftPolicy {
    how: Drafter,
    asked: Rc<Cell<u32>>,
}

const STOP: u32 = 511;

fn next_tokens(seq_id: u64, from: u64, n: u32) -> Vec<u32> {
    (0..u64::from(n))
        .map(|j| scripted_token(seq_id, from + j))
        .collect()
}

impl crate::policy::Policy for DraftPolicy {
    fn id(&self) -> crate::policy::PolicyId {
        crate::policy::FcfsLazyLru.id()
    }
    fn rules(&self) -> &'static str {
        crate::policy::FcfsLazyLru.rules()
    }
    fn admission(&self, v: &AdmissionView) -> Admission {
        crate::policy::FcfsLazyLru.admission(v)
    }
    fn evict(&self, v: &EvictionView<'_>) -> Vec<crate::policy::Victim> {
        crate::policy::FcfsLazyLru.evict(v)
    }
    fn take(&self, v: &SeqView) -> Take {
        crate::policy::FcfsLazyLru.take(v)
    }
    fn preempt(&self, v: &PreemptView<'_>) -> Option<usize> {
        crate::policy::FcfsLazyLru.preempt(v)
    }
    fn draft_rules(&self) -> Option<String> {
        Some("test drafter".to_string())
    }
    fn draft(&self, v: &DraftView<'_>) -> Vec<u32> {
        self.asked.set(self.asked.get() + 1);
        // The query token sits at position len - 1; its row predicts the
        // token at position len, the scripted token of the step ending at
        // len - 1, and so on.
        let at = v.tokens.len() as u64 - 1;
        match self.how {
            Drafter::Oracle => next_tokens(v.seq_id, at, v.cap),
            Drafter::SecondWrong => {
                let mut d = next_tokens(v.seq_id, at, v.cap);
                if d.len() >= 2 {
                    d[1] = if d[1] == 1 { 2 } else { 1 };
                }
                d
            }
            Drafter::OverCap => vec![1; v.cap as usize + 1],
            Drafter::OutOfVocab => vec![512],
            Drafter::StopToken => vec![STOP],
        }
    }
}

fn drafting(c: SchedulerConfig, how: Drafter) -> Session {
    counted(c, how).0
}

/// The scripted verify: for each sequence, rows `0..=D`; row j is the
/// scripted token at `context_len + query_len - 1 + j`; drafts are accepted
/// while each equals the row before it.
fn verify_answers(plan: &StepPlan) -> Vec<(u64, i32, Vec<u32>)> {
    plan.seqs()
        .iter()
        .map(|s| {
            let drafts = &plan.draft_tokens()
                [s.draft_offset as usize..(s.draft_offset + s.draft_count) as usize];
            let first = u64::from(s.context_len + s.query_len - 1);
            let mut out = vec![scripted_token(s.seq_id, first)];
            for (j, &d) in drafts.iter().enumerate() {
                if d != out[j] {
                    break;
                }
                out.push(scripted_token(s.seq_id, first + j as u64 + 1));
            }
            (s.seq_id, RT_OK, out)
        })
        .collect()
}

fn tokens_by_id(done: &[Completion]) -> BTreeMap<u64, (Vec<u32>, FinishReason)> {
    done.iter()
        .map(|c| (c.id, (c.tokens.clone(), c.reason)))
        .collect()
}

fn one_seq(recurrent: bool, prefix: bool) -> SchedulerConfig {
    SchedulerConfig {
        max_seqs_per_step: 1,
        max_running: 1,
        ..cfg(recurrent, prefix)
    }
}

#[test]
fn a_drafted_run_produces_the_tokens_of_the_run_without_drafts() {
    for (recurrent, prefix) in [(false, false), (false, true), (true, true)] {
        for how in [Drafter::Oracle, Drafter::SecondWrong] {
            let c = one_seq(recurrent, prefix);
            let work = |s: &mut Session| {
                s.submit(req(1, vec![3, 1, 4, 1, 5], 23)).unwrap();
                s.submit(req(2, vec![9, 2, 6], 17)).unwrap();
                let mut r = req(3, vec![5, 3, 5, 8, 9, 7, 9], 30);
                r.stop_tokens = vec![STOP];
                s.submit(r).unwrap();
            };
            let mut plain = session(c.clone());
            work(&mut plain);
            let (want, plain_steps) = run(&mut plain, scripted_answers);
            let mut drafted = drafting(c, how);
            work(&mut drafted);
            let (got, drafted_steps) = run(&mut drafted, verify_answers);
            assert_eq!(
                tokens_by_id(&got),
                tokens_by_id(&want),
                "recurrent={recurrent}, prefix={prefix}, {how:?}"
            );
            assert!(
                drafted_steps.len() < plain_steps.len(),
                "{how:?}: drafts that are accepted take fewer steps ({} vs {})",
                drafted_steps.len(),
                plain_steps.len()
            );
            assert_eq!(drafted.held_page_count(), 0);
        }
    }
}

fn counted(c: SchedulerConfig, how: Drafter) -> (Session, Rc<Cell<u32>>) {
    let asked = Rc::new(Cell::new(0));
    let s = session_with(
        c,
        Box::new(DraftPolicy {
            how,
            asked: asked.clone(),
        }),
    );
    (s, asked)
}

#[test]
fn drafts_are_asked_only_for_one_greedy_decode_sequence() {
    // Two sequences in every step: never asked.
    let (mut s, asked) = counted(cfg(false, false), Drafter::Oracle);
    s.submit(req(1, vec![1, 2, 3], 4)).unwrap();
    s.submit(req(2, vec![4, 5, 6], 4)).unwrap();
    let (done, _) = run(&mut s, verify_answers);
    assert_eq!(done.len(), 2);
    assert_eq!(asked.get(), 0, "a step of two sequences is never drafted");
    // Seeded sampling: never asked.
    let (mut s, asked) = counted(one_seq(false, false), Drafter::Oracle);
    let mut r = req(1, vec![1, 2, 3], 6);
    r.sampling = RequestSampling::Seeded {
        seed: 7,
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
    };
    s.submit(r).unwrap();
    run(&mut s, scripted_answers);
    assert_eq!(asked.get(), 0, "a seeded sequence is never drafted");
    // One greedy decode sequence: asked, never for the prefill, and never
    // when the request has one token left to generate.
    let (mut s, asked) = counted(one_seq(false, false), Drafter::Oracle);
    s.submit(req(1, vec![1, 2, 3], 2)).unwrap();
    let p = s.next_step().unwrap().unwrap();
    assert!(p.draft_tokens().is_empty(), "the prefill carries no drafts");
    s.complete_step(result_of(&p, &verify_answers(&p))).unwrap();
    let p = s.next_step().unwrap().unwrap();
    assert!(p.draft_tokens().is_empty(), "the last token is not drafted");
    assert_eq!(asked.get(), 0);
}

#[test]
fn the_cap_is_the_abi_maximum_and_what_the_request_may_still_generate() {
    let (mut s, _) = counted(one_seq(false, false), Drafter::Oracle);
    s.submit(req(1, vec![1, 2, 3], 40)).unwrap();
    step(&mut s);
    let p = s.next_step().unwrap().unwrap();
    assert_eq!(p.draft_tokens().len(), MAX_DRAFTS);
    let sp = &p.seqs()[0];
    // The plan names the pages of every row, drafts included.
    let rows = sp.context_len + sp.query_len + sp.draft_count;
    assert_eq!(sp.block_count, rows.div_ceil(4));
    s.complete_step(result_of(&p, &verify_answers(&p))).unwrap();

    let (mut s, _) = counted(one_seq(false, false), Drafter::Oracle);
    s.submit(req(1, vec![1, 2, 3], 5)).unwrap();
    step(&mut s);
    let p = s.next_step().unwrap().unwrap();
    // One generated, the step's own token is the second: three more at most.
    assert_eq!(p.draft_tokens().len(), 3);
}

fn draft_fault(how: Drafter) -> Refusal {
    let (mut s, _) = counted(one_seq(false, false), how);
    let mut r = req(1, vec![1, 2, 3], 10);
    r.stop_tokens = vec![STOP];
    s.submit(r).unwrap();
    step(&mut s);
    let e = s.next_step().unwrap_err();
    assert_eq!(
        s.fault(),
        Some(e),
        "{how:?}: a wrong draft answer latches the core"
    );
    assert_eq!(s.next_step().unwrap_err().kind, RefusalKind::Faulted);
    e
}

#[test]
fn a_wrong_draft_answer_is_refused_by_name() {
    let e = draft_fault(Drafter::OverCap);
    assert_eq!(
        (e.kind, e.request, e.detail),
        (RefusalKind::DraftAnswer, 1, [9, 8, 0])
    );
    let e = draft_fault(Drafter::OutOfVocab);
    assert_eq!((e.kind, e.detail), (RefusalKind::DraftAnswer, [1, 8, 512]));
    let e = draft_fault(Drafter::StopToken);
    assert_eq!(
        (e.kind, e.detail),
        (RefusalKind::DraftAnswer, [1, 8, u64::from(STOP)])
    );
    let text = e.to_string();
    assert!(
        text.starts_with("sched.policy: a policy's drafts"),
        "{text}"
    );
    assert!(text.contains("token=511"), "{text}");
}

#[test]
fn a_result_whose_accepted_drafts_are_not_the_planned_ones_is_refused() {
    let (mut s, _) = counted(one_seq(false, false), Drafter::Oracle);
    s.submit(req(1, vec![1, 2, 3], 10)).unwrap();
    step(&mut s);
    let p = s.next_step().unwrap().unwrap();
    let d = p.draft_tokens().len();
    assert_eq!(d, 8);
    let good = verify_answers(&p);
    assert_eq!(
        good[0].2.len(),
        d + 1,
        "the oracle's drafts are all accepted"
    );
    let before = fingerprint(s.core());
    // A changed accepted draft.
    let mut bad = good.clone();
    bad[0].2[2] ^= 1;
    let e = s.complete_step(result_of(&p, &bad)).unwrap_err();
    assert_eq!((e.kind, e.detail), (RefusalKind::ResultDrafts, [8, 8, 2]));
    // More accepted than planned.
    let mut bad = good.clone();
    bad[0].2.push(7);
    let e = s.complete_step(result_of(&p, &bad)).unwrap_err();
    assert_eq!((e.kind, e.detail), (RefusalKind::ResultDrafts, [9, 8, 0]));
    // A count that does not match the tokens.
    let mut r = result_of(&p, &good);
    r.seqs[0].accepted_drafts = 3;
    let e = s.complete_step(r).unwrap_err();
    assert_eq!((e.kind, e.detail), (RefusalKind::ResultTokens, [9, 3, 0]));
    assert_eq!(
        fingerprint(s.core()),
        before,
        "a refused result changes nothing"
    );
    // A partial acceptance applies: the core holds the accepted drafts and
    // the next plan starts after them.
    let mut part = good.clone();
    part[0].2.truncate(4);
    s.complete_step(result_of(&p, &part)).unwrap();
    let next = s.next_step().unwrap().unwrap();
    let sp = &next.seqs()[0];
    assert_eq!(sp.context_len, p.seqs()[0].context_len + 4);
    assert_eq!(next.tokens(), &[part[0].2[3]]);
}

/// Each time the draft rule was asked: the sequence and its stop tokens.
type Seen = Rc<std::cell::RefCell<Vec<(u64, Vec<u32>)>>>;

/// A drafting policy that leaves sequence 1 out of every decode step and
/// keeps what the core showed it each time it was asked for drafts.
struct SkipsTheFirst {
    seen: Seen,
}

impl crate::policy::Policy for SkipsTheFirst {
    fn id(&self) -> crate::policy::PolicyId {
        crate::policy::FcfsLazyLru.id()
    }
    fn rules(&self) -> &'static str {
        crate::policy::FcfsLazyLru.rules()
    }
    fn admission(&self, v: &AdmissionView) -> Admission {
        crate::policy::FcfsLazyLru.admission(v)
    }
    fn evict(&self, v: &EvictionView<'_>) -> Vec<crate::policy::Victim> {
        crate::policy::FcfsLazyLru.evict(v)
    }
    fn take(&self, v: &SeqView) -> Take {
        if v.seq_id == 1 && v.phase == crate::policy::Phase::Decode {
            return Take::Skip;
        }
        crate::policy::FcfsLazyLru.take(v)
    }
    fn preempt(&self, v: &PreemptView<'_>) -> Option<usize> {
        crate::policy::FcfsLazyLru.preempt(v)
    }
    fn draft_rules(&self) -> Option<String> {
        Some("test drafter: records the view, drafts nothing".to_string())
    }
    fn draft(&self, v: &DraftView<'_>) -> Vec<u32> {
        self.seen
            .borrow_mut()
            .push((v.seq_id, v.stop_tokens.to_vec()));
        Vec::new()
    }
}

/// R15 of B1-LANE, N2: the draft rule is shown the stop tokens of the
/// sequence it drafts for, which need not be the first running one. Here the
/// policy declines sequence 1 (the first running) in decode, so the one
/// sequence of the step is sequence 2, whose stop set is not sequence 1's.
#[test]
fn the_draft_view_carries_the_stop_tokens_of_the_drafted_sequence_not_the_first_running() {
    let seen: Seen = Rc::default();
    let mut s = session_with(
        cfg(false, false),
        Box::new(SkipsTheFirst { seen: seen.clone() }),
    );
    let mut a = req(1, vec![1, 2, 3], 10);
    a.stop_tokens = vec![STOP];
    s.submit(a).unwrap();
    let mut b = req(2, vec![4, 5, 6], 10);
    b.stop_tokens = vec![500, 501];
    s.submit(b).unwrap();
    // The prefill of both: two sequences, never drafted.
    let p = s.next_step().unwrap().unwrap();
    assert_eq!(p.seqs().len(), 2);
    s.complete_step(result_of(&p, &verify_answers(&p))).unwrap();
    assert!(seen.borrow().is_empty());
    // A decode step of sequence 2 alone, sequence 1 still running first.
    let p = s.next_step().unwrap().unwrap();
    assert_eq!(p.seqs().len(), 1);
    assert_eq!(p.seqs()[0].seq_id, 2);
    assert_eq!(s.core().running_ids(), vec![1, 2]);
    assert_eq!(*seen.borrow(), vec![(2, vec![500, 501])]);
}

/// A policy that records, at every ask, whether the chain the view carries
/// is the chain of the view's tokens before the query token.
struct WatchesTheChain {
    /// (tokens, chain entries, whether the chain is the recomputed one).
    seen: Rc<RefCell<Vec<(usize, usize, bool)>>>,
}

impl crate::policy::Policy for WatchesTheChain {
    fn id(&self) -> crate::policy::PolicyId {
        crate::policy::FcfsLazyLru.id()
    }
    fn rules(&self) -> &'static str {
        crate::policy::FcfsLazyLru.rules()
    }
    fn admission(&self, v: &AdmissionView) -> Admission {
        crate::policy::FcfsLazyLru.admission(v)
    }
    fn evict(&self, v: &EvictionView<'_>) -> Vec<crate::policy::Victim> {
        crate::policy::FcfsLazyLru.evict(v)
    }
    fn take(&self, v: &SeqView) -> Take {
        crate::policy::FcfsLazyLru.take(v)
    }
    fn preempt(&self, v: &PreemptView<'_>) -> Option<usize> {
        crate::policy::FcfsLazyLru.preempt(v)
    }
    fn draft_rules(&self) -> Option<String> {
        Some("test drafter: checks the chain, drafts the scripted tokens".to_string())
    }
    fn draft(&self, v: &DraftView<'_>) -> Vec<u32> {
        let pt = v.page_tokens as usize;
        let mut want: Vec<BlockHash> = Vec::new();
        for block in v.tokens[..v.tokens.len() - 1].chunks_exact(pt) {
            let h = BlockManager::chain_hash(want.last(), block, v.salt);
            want.push(h);
        }
        self.seen
            .borrow_mut()
            .push((v.tokens.len(), v.chain.len(), v.chain == &want[..]));
        // Draft on every other ask, so both a drafted and a plain step
        // precede an ask.
        if v.steps.is_multiple_of(2) {
            next_tokens(v.seq_id, v.tokens.len() as u64 - 1, v.cap.min(3))
        } else {
            Vec::new()
        }
    }
}

/// LANE-LINEAR H-3: at every ask the view's chain is the chain hash of every
/// full page before the query token, none missing, so a draft rule hashes
/// and compares at most the tokens after it. Dense and recurrent, with and
/// without the prefix cache (the second request repeats the first's prompt,
/// so its pages are cache hits), with a salted request; and (R15 F5) with
/// several sequences running, with a pool small enough to preempt, under the
/// typed DAG index, with persist, and at checkpoint stride 2.
#[test]
fn the_draft_view_carries_the_chain_of_every_full_page_before_the_query_token() {
    let mut cases: Vec<(String, SchedulerConfig)> = Vec::new();
    for (recurrent, prefix) in [(false, false), (false, true), (true, false), (true, true)] {
        let name = format!("recurrent={recurrent}, prefix={prefix}");
        cases.push((format!("one sequence, {name}"), one_seq(recurrent, prefix)));
        cases.push((format!("four running, {name}"), cfg(recurrent, prefix)));
        cases.push((
            format!("pool of 12 pages, {name}"),
            SchedulerConfig {
                page_count: 12,
                max_running: 3,
                ..cfg(recurrent, prefix)
            },
        ));
    }
    for recurrent in [false, true] {
        cases.push((
            format!("typed DAG index, recurrent={recurrent}"),
            SchedulerConfig {
                prefix_index: crate::types::PrefixIndex::Dag,
                ..one_seq(recurrent, true)
            },
        ));
        cases.push((
            format!("typed DAG index, pool of 12 pages, recurrent={recurrent}"),
            SchedulerConfig {
                prefix_index: crate::types::PrefixIndex::Dag,
                page_count: 12,
                max_running: 3,
                ..cfg(recurrent, true)
            },
        ));
        cases.push((
            format!("persist, recurrent={recurrent}"),
            SchedulerConfig {
                persist: true,
                spill_snapshots: false,
                ..one_seq(recurrent, true)
            },
        ));
    }
    cases.push((
        "checkpoint stride 2".to_string(),
        SchedulerConfig {
            checkpoint_stride: Some(2),
            ..one_seq(true, true)
        },
    ));
    let mut asks_with_five_pages = 0;
    for (name, c) in cases {
        let seen: Rc<RefCell<Vec<(usize, usize, bool)>>> = Rc::default();
        let pt = c.page_tokens as usize;
        let (cache, alone) = (c.prefix_cache, c.max_running == 1);
        let mut s = session_with(c, Box::new(WatchesTheChain { seen: seen.clone() }));
        let prompt: Vec<u32> = (0..3 * pt as u32 + 1).map(|i| 1 + i % 9).collect();
        let lens = [4 * pt as u32 + 3, 2 * pt as u32, 2 * pt as u32 + 1];
        s.submit(req(1, prompt.clone(), lens[0])).unwrap();
        s.submit(req(2, prompt.clone(), lens[1])).unwrap();
        let mut salted = req(3, prompt.clone(), lens[2]);
        salted.cache_salt = b"tenant".to_vec();
        s.submit(salted).unwrap();
        let (done, _) = run(&mut s, verify_answers);
        assert_eq!(done.len(), 3, "{name}");
        // With several running, a step of one sequence (the only kind the
        // rule is asked about) may not occur. A fourth request, submitted
        // once the others are done, runs alone: every configuration asks.
        let lens = [lens[0], lens[1], lens[2], 6 * pt as u32];
        s.submit(req(4, prompt.clone(), lens[3])).unwrap();
        let (done, _) = run(&mut s, verify_answers);
        assert_eq!(done.len(), 1, "{name}");
        let seen = seen.borrow();
        assert!(seen.iter().any(|x| x.1 > 0), "{name}: no ask with a chain");
        for &(tokens, entries, same) in seen.iter() {
            let what = format!("{name}, tokens={tokens}");
            assert!(same, "{what}: the chain is not the chain of the tokens");
            assert_eq!(entries, (tokens - 1) / pt, "{what}: entries");
            assert!(tokens - entries * pt <= pt, "{what}: tail");
        }
        asks_with_five_pages += seen.iter().filter(|x| x.1 >= 5).count();
        // What keeping the chain costs the core: nothing with the prefix
        // cache on (the view carries `hashes`); with it off, one page hash
        // per full page, never a page twice while a sequence keeps its pages.
        let hashed = s.core().draft_chain_pages_hashed();
        if cache {
            assert_eq!(hashed, 0, "{name}");
        } else {
            let needed = seen.iter().any(|x| x.1 > 0);
            assert_eq!(hashed > 0, needed, "{name}");
            if alone {
                let pages: u64 = lens
                    .iter()
                    .map(|&l| (prompt.len() as u64 + u64::from(l)) / pt as u64)
                    .sum();
                assert!(
                    hashed <= pages,
                    "{name}: {hashed} page hashes for {pages} pages"
                );
            }
        }
    }
    assert!(asks_with_five_pages > 20);
}

#[test]
fn a_drafting_policy_has_its_own_digest_and_the_default_keeps_its_own() {
    let drafting = DraftPolicy {
        how: Drafter::Oracle,
        asked: Rc::new(Cell::new(0)),
    };
    assert_ne!(
        policy_digest(&drafting),
        policy_digest(&crate::policy::FcfsLazyLru)
    );
}

/// Packet INT-7. A plan's drafts are in the decision log before its
/// `Planned` (tag 26), and a measured verify pass is filed under kind Verify
/// at its rows, the query token and the drafts, apart from decode steps.
#[test]
fn a_verify_pass_is_logged_with_its_drafts_and_its_cost_filed_under_its_rows() {
    use crate::policy::{RowCost, RowKind};
    let (mut s, _) = counted(one_seq(false, false), Drafter::Oracle);
    s.submit(req(1, vec![1, 2, 3], 5)).unwrap();
    // The prompt, then a verify pass of the query token and 3 drafts.
    let mut drafts = Vec::new();
    for encode_ns in [3_000, 4_004] {
        let p = s.next_step().unwrap().unwrap();
        drafts.push(p.draft_tokens().len() as u32);
        let mut r = result_of(&p, &verify_answers(&p));
        r.encode_ns = encode_ns;
        s.complete_step(r).unwrap();
    }
    assert_eq!(drafts, [0, 3]);
    let logged = decisions(&s);
    let at = logged
        .iter()
        .position(|d| matches!(d, Decision::Drafted { .. }))
        .unwrap();
    assert_eq!(logged[at], Decision::Drafted { seq: 1, drafts: 3 });
    let planned = |d: &&Decision| matches!(d, Decision::Planned { .. });
    assert_eq!(logged[..at].iter().filter(planned).count(), 1);
    assert!(logged[at..].iter().any(|d| planned(&d)));
    assert_eq!(
        logged
            .iter()
            .filter(|d| matches!(d, Decision::Drafted { .. }))
            .count(),
        1
    );
    let cost = |kind, rows, mean_ns_per_row| RowCost {
        kind,
        rows,
        count: 1,
        mean_ns_per_row,
    };
    assert_eq!(
        s.core().row_costs(),
        vec![
            cost(RowKind::Prompt, 1, 3_000),
            cost(RowKind::Verify, 4, 1_001),
        ]
    );
}
