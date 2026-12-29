//! Packet B1-LANE (ONE_MIND.md §8.4.15): the draft lane on the reference CPU
//! engine, through the scheduler, the regulator and the driver.
//!
//! - A run with the lane gives every request the tokens of the run without
//!   it, byte for byte, on the dense model and on the model with a
//!   gated-delta layer, with drafts both accepted and rejected (the counts
//!   are asserted, so a lane that never drafts or never misses fails here).
//!   The recorder re-reads every reused page digest in these runs
//!   (`set_page_digest_check`), the only check of the drafts term of the
//!   binding's write range.
//! - The engine's verify is exact: one verify pass with drafts equals the
//!   solo steps it stands for, in tokens, in the page bytes it keeps, in the
//!   recurrent state it hands on, and rejected rows are restored bit for bit.
//! - The survival and cost tables rebuilt from the run's written logs equal
//!   the live ones, and `verify_run` replays a drafted run.
//! - The band the forward enumerator names for a decode row that shares its
//!   pass with a longer context is the longer context's band; for a verify
//!   step, the band of its pass of `1 + D` rows (review B1-LANE F5).
//!
//! Provenance: written in this repository (2026-12-18, packet B1-LANE). No
//! source file is carried.

mod common;

use common::*;
use om_drive::activation::logged_entries;
use om_drive::lane::{prefix_digest, COUNTED_LANE};
use om_drive::{
    Activation, ActivationEntry, CountedLane, DraftLane, DraftLength, DraftSource, Driver,
    EngineSpec, LaneTables, RecallLane,
};
use om_engine_ir::model::Dtype;
use om_engine_sys::engine::{
    Engine, PageId, PoolConfig, Sample, SeqPlan, SeqTops, SnapshotId, StepPlan, StepReport,
};
use om_regulator::balance::Pools;
use om_regulator::counted::{Counted, Lengths, HISTORY};
use om_regulator::ir::chance::{Held as Kind, Price};
use om_regulator::ir::proposal::{ProposalKind, ProposalVerdict};
use om_regulator::ir::regulator::{EventBody, Mode};
use om_regulator::proposal::lane_key;
use om_sched::types::Request;
use om_torus::recall_store::{Rule, Store, Verdict, CARD_PARAMS};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

fn lane_spec(f: &Fixture, length: DraftLength) -> EngineSpec {
    EngineSpec {
        draft: Some(DraftLane {
            length,
            source: DraftSource::Session,
            efe_beta: None,
        }),
        ..f.spec.clone()
    }
}

/// The fixtures' configuration with room in the regulator for two keys per
/// running sequence (the pooled key and the lane's).
fn lane_config(f: &Fixture, s: Shape, mode: Mode) -> om_drive::DriveConfig {
    let mut c = drive_config(f, s, mode);
    c.regulator =
        om_drive::lane_regulator_policy(mode, 2 * s.max_running, om_drive::unit_weights().unwrap())
            .unwrap();
    c
}

/// A prompt that repeats a block, so the lane has something to match.
fn looping(seed: u32, block: u32, times: u32) -> Vec<u32> {
    let b = prompt(seed, block);
    (0..times).flat_map(|_| b.clone()).collect()
}

fn reqs() -> Vec<Request> {
    vec![
        request(1, looping(3, 5, 4), 24),
        request(2, looping(8, 7, 3), 30),
        request(3, prompt(5, 9), 20),
        request(4, looping(11, 3, 6), 28),
        seeded(5, looping(2, 4, 4), 12, 77),
    ]
}

fn one_at_a_time() -> Shape {
    Shape {
        max_seqs_per_step: 1,
        max_running: 1,
        ..Shape::small()
    }
}

fn drive(
    f: &Fixture,
    s: Shape,
    spec: &EngineSpec,
    reqs: &[Request],
) -> (Driver, BTreeMap<u64, Vec<u32>>) {
    drive_in(Mode::Shadow, f, s, spec, reqs)
}

fn drive_in(
    mode: Mode,
    f: &Fixture,
    s: Shape,
    spec: &EngineSpec,
    reqs: &[Request],
) -> (Driver, BTreeMap<u64, Vec<u32>>) {
    let mut d = Driver::open(lane_config(f, s, mode), spec, f.identity.clone()).unwrap();
    // The digest check reads pages live, so it checks nothing while the
    // engine captures steps (two in flight). The lane never plans a step
    // ahead and is served one (packet F3-CAPTURE); under ASYNC-1's depth 2
    // its runs captured, and mutant R6 of the B1-LANE review survived.
    if spec.draft.is_some() {
        assert!(!d.step_capture(), "the digest check reads live pages");
    }
    d.set_page_digest_check(true);
    for r in reqs {
        d.submit(r.clone()).unwrap();
    }
    run_checked(&mut d).unwrap();
    let ended = d.take_ended();
    (d, tokens_of(&ended))
}

fn totals(t: &LaneTables) -> (u64, u64, u64) {
    t.cost.values().fold((0, 0, 0), |a, r| {
        (a.0 + r.passes, a.1 + r.drafted, a.2 + r.accepted)
    })
}

fn lane_tokens_equal(recurrent: bool) {
    let f = Fixture::new(recurrent);
    let mut drafted_all = 0;
    let mut accepted_all = 0;
    for shape in [one_at_a_time(), Shape::small()] {
        let (_, plain) = drive(&f, shape, &f.spec, &reqs());
        for length in [
            DraftLength::Fixed(1),
            DraftLength::Fixed(4),
            DraftLength::MatchLength,
        ] {
            let (d, got) = drive(&f, shape, &lane_spec(&f, length), &reqs());
            assert_eq!(
                got, plain,
                "recurrent={recurrent}, {length:?}, width={}",
                shape.max_seqs_per_step
            );
            let t = d.lane_tables().unwrap();
            let (passes, drafted, accepted) = totals(&t);
            assert!(passes > 0, "{length:?}: the lane never drafted");
            if length == DraftLength::Fixed(1) {
                assert_eq!(drafted, passes, "one draft a pass");
            }
            // Every proposal the lane made was admitted (nothing in a live
            // run is stale), and each was verified once.
            let reg = d.regulator_log().unwrap().unwrap();
            let verdicts: Vec<ProposalVerdict> = reg
                .receipts()
                .iter()
                .filter_map(|r| match &r.body().event {
                    EventBody::Propose(b) => Some(b.verdict),
                    _ => None,
                })
                .collect();
            assert_eq!(verdicts.len() as u64, passes);
            assert!(verdicts.iter().all(|v| *v == ProposalVerdict::Admitted));
            drafted_all += drafted;
            accepted_all += accepted;
        }
    }
    assert!(accepted_all > 0, "no draft was ever accepted");
    assert!(accepted_all < drafted_all, "no draft was ever rejected");
}

#[test]
fn a_dense_run_with_the_lane_gives_the_tokens_of_the_run_without() {
    lane_tokens_equal(false);
}

#[test]
fn a_gated_delta_run_with_the_lane_gives_the_tokens_of_the_run_without() {
    lane_tokens_equal(true);
}

/// The R15 review's construction (B1): whatever the first token y0 is,
/// "... 200 201 y0" occurred before and was followed by "203 204", and 204
/// is the request's stop token. The lane must not draft it.
#[test]
fn a_stop_token_the_lane_would_copy_is_cut_from_the_draft_and_the_run_completes() {
    let f = Fixture::new(false);
    let mut p = prompt(7, 6);
    for y in 0..260 {
        p.extend([200, 201, y, 203, 204]);
    }
    p.extend([200, 201]);
    let req = Request {
        stop_tokens: vec![204],
        ..request(1, p, 8)
    };
    let shape = Shape {
        pages: 400,
        token_budget: 64,
        prefill_chunk: 64,
        ..one_at_a_time()
    };
    let (_, plain) = drive(&f, shape, &f.spec, std::slice::from_ref(&req));
    let (d, got) = drive(
        &f,
        shape,
        &lane_spec(&f, DraftLength::MatchLength),
        std::slice::from_ref(&req),
    );
    assert_eq!(got, plain);
    // The lane drafted (the stop token cut "203 204" to "203"), and no
    // step failed: the core refuses a draft holding a stop token as a
    // policy fault and latches it, which `drive` would have unwrapped.
    let (passes, _, _) = totals(&d.lane_tables().unwrap());
    assert!(passes > 0, "the lane never drafted");
    assert!(d.last_failure().is_none());
}

/// Accepted and rejected draft rows land on pages that an earlier request
/// wrote and the recorder digested (a small pool, no prefix cache, one
/// sequence at a time), with the digest check on: a write-stamp range of the
/// binding without the drafts (R15 mutant R6) leaves a stale digest that the
/// check refuses by name.
#[test]
fn draft_rows_on_recycled_pages_keep_every_reused_digest_true() {
    for recurrent in [false, true] {
        let f = Fixture::new(recurrent);
        let shape = Shape {
            pages: 16,
            prefix_cache: false,
            ..one_at_a_time()
        };
        let (_, plain) = drive(&f, shape, &f.spec, &reqs());
        for length in [DraftLength::MatchLength, DraftLength::Fixed(4)] {
            let (d, got) = drive(&f, shape, &lane_spec(&f, length), &reqs());
            assert_eq!(got, plain, "recurrent={recurrent}, {length:?}");
            let (passes, drafted, accepted) = totals(&d.lane_tables().unwrap());
            assert!(passes > 0 && accepted < drafted, "{length:?}");
            let (hashed, reused) = d.page_digest_counts();
            assert!(hashed > 0 && reused > 0, "{length:?}: {hashed} {reused}");
        }
    }
}

#[test]
fn the_tables_rebuilt_from_the_written_logs_equal_the_live_ones_and_the_run_replays() {
    for recurrent in [false, true] {
        let f = Fixture::new(recurrent);
        let spec = lane_spec(&f, DraftLength::MatchLength);
        let (d, _) = drive(&f, Shape::small(), &spec, &reqs());
        let live = d.lane_tables().unwrap();
        assert!(totals(&live).0 > 0);
        let from_driver =
            LaneTables::rebuild(&d.regulator_log().unwrap().unwrap(), d.input_log().unwrap())
                .unwrap();
        assert_eq!(from_driver, live);
        let dir = Dir::new(if recurrent { "lane-hgdn" } else { "lane-dense" });
        let rec = d.finish(&dir.file("run")).unwrap();
        let logs = read_logs(&rec);
        assert_eq!(
            LaneTables::rebuild(&logs.regulator, &logs.inputs).unwrap(),
            live
        );
        om_drive::verify_run(&rec.dir, rec.digest, &spec, None).unwrap();
        // The readout: the governor series and the ledger feed are read from
        // the written log alone, and the same log gives the same feed.
        let (log, manifest) = om_drive::ledger::read_regulator_log(&rec.dir).unwrap();
        assert_eq!(manifest, rec.digest);
        let series = om_drive::ledger::holding_series(&log).unwrap();
        assert!(series.iter().any(|r| r.drafted > 0), "{series:?}");
        let params = om_drive::ledger::LedgerParams {
            rho: 0.1,
            drive: 0.02,
            threshold: 5.0,
            octave: 0.7,
            amplitude: 1.0,
        };
        let fed = om_drive::ledger::feed_log(&log, params).unwrap();
        assert!(!fed.is_empty());
        // So short a run states no surprise a ratio is made of: all are held.
        assert!(fed.iter().all(|s| s.ratio_steps() == 0));
        assert_eq!(
            fed.iter().map(|s| s.receipts.len()).sum::<usize>(),
            series.len(),
            "every observation steps its stream's ledger once"
        );
        let again = om_drive::ledger::feed_log(&log, params).unwrap();
        assert_eq!(
            om_drive::ledger::feed_digest(&again),
            om_drive::ledger::feed_digest(&fed)
        );
        let e =
            om_drive::ledger::feed_log(&log, om_drive::ledger::LedgerParams { rho: 1.5, ..params })
                .unwrap_err()
                .to_string();
        assert!(
            e.starts_with("drive.ledger: the ledger refused its parameters"),
            "{e}"
        );
        // Replayed without the lane, or with another length, the scheduler's
        // policy is another one: refused, naming both digests.
        let logged = rec.manifest.sched_policy.to_string();
        for (other, named) in [
            (f.spec.clone(), "replay_draft=none"),
            (
                lane_spec(&f, DraftLength::Fixed(4)),
                "replay_draft=Fixed(4)",
            ),
        ] {
            let e = om_drive::verify_run(&rec.dir, rec.digest, &other, None)
                .unwrap_err()
                .to_string();
            assert!(
                e.starts_with("drive.verify: the replay's scheduler policy is not the one the run was made under")
                    && e.contains(&format!("logged={logged}, replay="))
                    && !e.contains(&format!("replay={logged}"))
                    && e.contains(named),
                "{e}"
            );
        }
    }
}

/// Packet POOLS. The store holds each request's text as it will be, and a copy
/// whose reply is wrong at every fifth token, so offers are right and wrong.
/// Shadow plans the drafts of the run without pools; Acting plans the length
/// the pools take, and the tokens are the same in all of them. What was told
/// to the regulator is what the replies say. Each run replays from its record.
#[test]
fn the_pools_decide_the_length_in_acting_and_change_no_token() {
    let f = Fixture::new(true);
    // Pages to spare, so the free ones never cut a draft (`DraftView::cap`):
    // the count by hand below does not follow them.
    let shape = Shape {
        pages: 64,
        prefix_cache: false,
        ..one_at_a_time()
    };
    // A page is 4 tokens, so the last step of each prompt feeds one token, as
    // the steps after it do, and the lane is asked from there on.
    let reqs: Vec<Request> = (0..6)
        .map(|i| request(i + 1, prompt(3 + i as u32, 9 + 4 * (i as u32 % 3)), 30))
        .collect();
    let (_, plain) = drive(&f, shape, &f.spec, &reqs);
    let texts: BTreeMap<u64, Vec<u32>> = reqs
        .iter()
        .map(|r| (r.id, [r.prompt.clone(), plain[&r.id].clone()].concat()))
        .collect();
    let wrong = |r: &Request| {
        let mut t = texts[&r.id].clone();
        t.iter_mut()
            .skip(r.prompt.len())
            .step_by(5)
            .for_each(|t| *t = 250 - *t % 7);
        t
    };
    let sessions: Vec<Vec<u32>> = reqs
        .iter()
        .map(|r| {
            if r.id % 2 == 0 {
                wrong(r)
            } else {
                texts[&r.id].clone()
            }
        })
        .collect();
    let store = Arc::new(Store::build(CARD_PARAMS, &sessions).unwrap());
    let spec = |pools: Option<Vec<Price>>| EngineSpec {
        draft: Some(DraftLane {
            length: DraftLength::MatchLength,
            source: DraftSource::Recall(RecallLane {
                store: Arc::clone(&store),
                rule: Rule::Freq,
                pools,
            }),
            efe_beta: None,
        }),
        ..f.spec.clone()
    };
    let prices = [(3, 216), (1, 163)].map(|(length, hundredths)| Price { length, hundredths });
    let with = spec(Some(prices.to_vec()));
    let drafts = |d: &Driver| -> Vec<(u64, u32, u8)> {
        let log = d.regulator_log().unwrap().unwrap();
        let admitted = |r: &om_regulator::Receipt| match &r.body().event {
            EventBody::Propose(b) => {
                assert_eq!(b.verdict, ProposalVerdict::Admitted);
                Some((b.seq.0, b.header.fields().prefix_len, b.header.len()))
            }
            _ => None,
        };
        log.receipts().iter().filter_map(admitted).collect()
    };
    let (without, got) = drive(&f, shape, &spec(None), &reqs);
    assert_eq!(got, plain);
    let mut chosen = Vec::new();
    for mode in [Mode::Shadow, Mode::Acting] {
        let (d, got) = drive_in(mode, &f, shape, &with, &reqs);
        assert_eq!(got, plain, "{mode:?}");
        if mode == Mode::Shadow {
            assert_eq!(drafts(&d), drafts(&without));
        }
        let live = d.lane_tables().unwrap();
        let log = d.regulator_log().unwrap().unwrap();
        // The run again by hand: where the store has an offer, how much of it
        // is drafted, and, once its tokens exist, how many were right.
        let (mut asked, mut told) = (Vec::new(), Vec::new());
        let mut pools = Pools::default();
        for r in &reqs {
            let text = &texts[&r.id];
            let mut p = r.prompt.len();
            let mut waiting = VecDeque::new();
            while p < text.len() || !waiting.is_empty() {
                let due = |w: &(usize, Kind, usize, u8)| w.0 <= p.min(text.len());
                while let Some((_, held, fit, right)) = waiting.pop_front_if(|w| due(w)) {
                    pools.take(held, &prices[fit..], right);
                    told.push((r.id, right));
                }
                let (verdict, behind) = store.read_freq(&text[..p.min(text.len())], None);
                // The reply's last token is never drafted: a step gives one.
                let left = text.len().saturating_sub(p + 1);
                let offer = match verdict {
                    Verdict::Recall { tokens, .. } => tokens[..tokens.len().min(left)].to_vec(),
                    _ => Vec::new(),
                };
                let same = offer.iter().zip(text.get(p..).unwrap_or(&[]));
                let right = same.take_while(|(a, b)| a == b).count();
                let mut length = 0;
                if !offer.is_empty() {
                    let b = behind.unwrap();
                    let held = Kind::of(b.longest, b.voters, b.agree);
                    let fit = usize::from(offer.len() < 3);
                    let says = pools.says(held, &prices[fit..]).1;
                    length = match mode {
                        Mode::Acting if says[0] > 0 && says[0] >= says[1] => [3, 1][fit],
                        Mode::Acting if says[1] > 0 => 1,
                        Mode::Acting => 0,
                        _ => offer.len(),
                    };
                    asked.push((r.id, length as u8));
                    let most = [3, 1][fit];
                    let seen = (right + 1).min(most);
                    waiting.push_back((
                        (p + seen).min(text.len()),
                        held,
                        fit,
                        right.min(most) as u8,
                    ));
                }
                p += 1 + right.min(length);
            }
        }
        let events = |pick: fn(&EventBody) -> Option<(u64, u8)>| -> Vec<(u64, u8)> {
            let all = log.receipts().iter();
            all.filter_map(|r| pick(&r.body().event)).collect()
        };
        let chances = events(|e| match e {
            EventBody::Chance(c) => Some((c.seq().0, c.chosen())),
            _ => None,
        });
        assert_eq!(chances, asked, "{mode:?}");
        let settled = events(|e| match e {
            EventBody::Settled(s) => Some((s.seq().0, s.right())),
            _ => None,
        });
        assert_eq!(settled, told, "{mode:?}");
        let taken: Vec<u8> = chances.iter().map(|c| c.1).collect();
        assert_eq!(
            LaneTables::rebuild(&log, d.input_log().unwrap()).unwrap(),
            live
        );
        let drafts = drafts(&d);
        let dir = Dir::new(&format!("lane-pools-{mode:?}"));
        let rec = d.finish(&dir.file("run")).unwrap();
        om_drive::verify_run(&rec.dir, rec.digest, &with, None).unwrap();
        let e = om_drive::verify_run(&rec.dir, rec.digest, &spec(None), None);
        assert!(e.unwrap_err().to_string().contains("scheduler policy"));
        attributed(&read_logs(&rec), &store, &sessions, &reqs, &plain, &drafts);
        chosen.push(taken);
    }
    // Replies that end at a stop token, inside a right offer and inside a
    // wrong one: no chance is left open.
    let stopped: Vec<Request> = reqs[..2]
        .iter()
        .map(|r| Request {
            stop_tokens: vec![plain[&r.id][9]],
            ..r.clone()
        })
        .collect();
    for mode in [Mode::Shadow, Mode::Acting] {
        let (d, got) = drive_in(mode, &f, shape, &with, &stopped);
        assert!(got.values().all(|t| t.len() <= 10), "{got:?}");
        let log = d.regulator_log().unwrap().unwrap();
        let of = |pick: fn(&EventBody) -> Option<u64>| -> Vec<u64> {
            let all = log.receipts().iter();
            all.filter_map(|r| pick(&r.body().event)).collect()
        };
        let chances = of(|e| match e {
            EventBody::Chance(c) => Some(c.seq().0),
            _ => None,
        });
        assert!(chances.contains(&1) && chances.contains(&2), "{chances:?}");
        let settled = of(|e| match e {
            EventBody::Settled(s) => Some(s.seq().0),
            _ => None,
        });
        assert_eq!(settled, chances, "{mode:?}");
    }
    // Acting drafted nothing at some chances and each length at others.
    for length in [0, 1, 3] {
        assert!(
            chosen[1].contains(&length),
            "never {length}: {:?}",
            chosen[1]
        );
    }
    assert!(chosen[0].iter().any(|l| *l > 3), "Shadow drafts the offer");
    let e = Driver::open(lane_config(&f, shape, Mode::Off), &with, f.identity.clone());
    let e = e.err().unwrap().to_string();
    assert!(
        e.starts_with("drive.lane: the draft pools need the regulator"),
        "{e}"
    );
}

/// What the model ranked for every token of `text` past `prompt`, from solo
/// steps.
fn ranks(f: &Fixture, text: &[u32], prompt: usize) -> Vec<SeqTops> {
    let mut b = bench(f, (text.len() as u32).div_ceil(PT));
    b.engine.set_tops(true).unwrap();
    let mut out = Vec::new();
    for (n, p) in (prompt..text.len()).enumerate() {
        let (context, tokens) = match n {
            0 => (0, text[..p].to_vec()),
            _ => (p as u32 - 1, vec![text[p - 1]]),
        };
        let r = b.report(context, tokens, &[], n);
        assert_eq!(r.seqs[0].tokens, [text[p]], "solo at {p}");
        out.push(r.tops[0].clone());
    }
    out
}

/// Packet SPEC-D8. The counted lane, off the served path and on it: the run's
/// tokens are those of the run without it, every draft it plans is the one the
/// rule alone makes from the replies and the ranks of solo steps, and the run
/// replays from its record.
#[test]
fn the_counted_lane_drafts_what_its_rule_says_and_changes_no_token() {
    let prices = [(7, 230), (3, 160), (1, 115)];
    let prices = prices.map(|(length, hundredths)| Price { length, hundredths });
    // Without the prefix cache: a request admitted onto its last prompt token
    // is not the regulator's yet, and the lane is not asked there.
    let shape = Shape {
        pages: 64,
        prefix_cache: false,
        ..one_at_a_time()
    };
    for (recurrent, after) in [(false, 0), (true, 36)] {
        let f = Fixture::new(recurrent);
        let spec = EngineSpec {
            draft: Some(DraftLane {
                length: DraftLength::MatchLength,
                source: DraftSource::Counted(CountedLane {
                    prices: prices.to_vec(),
                    after,
                }),
                efe_beta: None,
            }),
            ..f.spec.clone()
        };
        // Prompts one past a page, so the lane is asked from their end on;
        // the third repeats the first, and the fourth names a salt.
        let mut reqs: Vec<Request> = [(3, 9), (4, 17), (3, 9), (3, 9), (5, 9), (3, 9)]
            .iter()
            .zip(1..)
            .map(|(&(seed, n), id)| request(id, prompt(seed, n), 40))
            .collect();
        reqs[3].cache_salt = b"mine".to_vec();
        reqs[4].stop_tokens = vec![0];
        let (_, plain) = drive(&f, shape, &f.spec, &reqs);
        let (d, got) = drive(&f, shape, &spec, &reqs);
        assert_eq!(got, plain, "recurrent={recurrent}");

        let mut rule = Counted::new(&prices, after, Lengths::Priced, HISTORY).unwrap();
        let mut by_hand = Vec::new();
        let mut held = 0;
        for r in &reqs {
            let text = [r.prompt.clone(), plain[&r.id].clone()].concat();
            let ranks = ranks(&f, &text, r.prompt.len());
            rule.pay(0, 0);
            rule.open(r.id, &r.prompt, !r.cache_salt.is_empty());
            let mut p = r.prompt.len();
            while p < text.len() {
                let cap = (r.prompt.len() + 40 - p - 1).min(16);
                let draft = match cap {
                    0 => Default::default(),
                    _ => rule.draft(r.id, cap, &r.stop_tokens),
                };
                held += u32::from(draft.hold);
                let n = draft.tokens.len();
                let same = draft.tokens.iter().zip(&text[p..]);
                let end = p + 1 + same.take_while(|(a, b)| a == b).count();
                if n > 0 {
                    by_hand.push((r.id, p as u32, n as u8, end as u32 - p as u32 - 1));
                }
                let at = p - r.prompt.len();
                let rows: Vec<_> = ranks[at..at + end - p].iter().map(|t| t.rows[0]).collect();
                rule.pay(n, end - p);
                rule.take(
                    r.id,
                    text[p - 1],
                    &text[p..end],
                    &rows,
                    &ranks[at + end - p - 1].last,
                );
                p = end;
            }
            rule.close(r.id);
        }
        let log = d.regulator_log().unwrap().unwrap();
        let mut planned: Vec<(u64, u32, u8, u32)> = Vec::new();
        let key = lane_key(COUNTED_LANE);
        for r in log.receipts() {
            match &r.body().event {
                EventBody::Propose(b) => {
                    let fields = b.header.fields();
                    assert_eq!((b.key, fields.kind), (key, ProposalKind::Counted));
                    assert_eq!(b.verdict, ProposalVerdict::Admitted);
                    planned.push((b.seq.0, fields.prefix_len, b.header.len(), 0));
                }
                EventBody::Observe(o) if o.key == key => {
                    planned.last_mut().unwrap().3 = u32::from(o.source.counts().1);
                }
                _ => {}
            }
        }
        assert_eq!(planned, by_hand, "recurrent={recurrent}");
        let (passes, drafted, accepted) = totals(&d.lane_tables().unwrap());
        assert!(passes > 0 && accepted > 0 && accepted < drafted);
        assert_eq!(held > 0, after > 0, "held={held}");

        let dir = Dir::new(&format!("lane-counted-{recurrent}"));
        let rec = d.finish(&dir.file("run")).unwrap();
        om_drive::verify_run(&rec.dir, rec.digest, &spec, None).unwrap();
        let e = om_drive::verify_run(&rec.dir, rec.digest, &f.spec, None);
        assert!(e.unwrap_err().to_string().contains("scheduler policy"));
    }
}

/// Packet DRAFT-ON. Beside other replies the counted lane drafts nothing and
/// its steps are not ranked, before and after it drafts and they are: the
/// run's tokens are those of the run without it, and it replays.
#[test]
fn the_counted_lane_beside_other_replies_changes_no_token() {
    let prices = [(7, 230), (3, 160), (1, 115)];
    let prices = prices.map(|(length, hundredths)| Price { length, hundredths });
    let shape = Shape {
        pages: 64,
        prefix_cache: false,
        ..Shape::small()
    };
    let f = Fixture::new(true);
    let spec = EngineSpec {
        draft: Some(DraftLane {
            source: DraftSource::Counted(CountedLane {
                prices: prices.to_vec(),
                after: 36,
            }),
            ..DraftLane::counted_at_open()
        }),
        ..f.spec.clone()
    };
    // Asked twice alone, thrice at once, one reply ending last, and once more.
    let groups = [&[40][..], &[40], &[40, 12, 8], &[40]];
    let (_, plain) = drive(&f, shape, &f.spec, &[request(1, prompt(3, 9), 40)]);
    let config = lane_config(&f, shape, Mode::Shadow);
    let mut d = Driver::open(config, &spec, f.identity.clone()).unwrap();
    d.set_page_digest_check(true);
    let (mut beside, mut passes, mut id) = (0, Vec::new(), 0);
    for group in groups {
        for new in group {
            id += 1;
            d.submit(request(id, prompt(3, 9), *new)).unwrap();
        }
        while !d.core().is_idle() {
            d.step().unwrap();
            let wrote: BTreeSet<u64> = d.take_produced().into_iter().map(|p| p.0).collect();
            let ranked = d.engine_mut().ranks();
            assert!(wrote.len() < 2 || !ranked, "{wrote:?}");
            assert!(wrote.len() != 1 || group.len() > 1 || ranked);
            beside += u32::from(wrote.len() > 1);
        }
        d.run_until_idle().unwrap();
        for (r, tokens) in tokens_of(&d.take_ended()) {
            assert_eq!(tokens, plain[&1][..tokens.len()], "request {r}");
        }
        passes.push(totals(&d.lane_tables().unwrap()).0);
    }
    assert!(
        beside > 0 && passes[1] > 0 && passes[3] > passes[2],
        "{beside}, {passes:?}"
    );
    let dir = Dir::new("lane-counted-beside");
    let rec = d.finish(&dir.file("run")).unwrap();
    om_drive::verify_run(&rec.dir, rec.digest, &spec, None).unwrap();
}

/// Packet DRAFT-ON. The lane that measures its own prices: the run's tokens
/// are those of the run without it, its activation states the prices (or
/// `off`), and the run replays from its record alone, by a spec that names no
/// price, in pools that the measurement left as a replay finds them.
#[test]
fn the_counted_lane_measures_its_prices_when_it_opens_and_the_record_states_them() {
    let at_open = |f: &Fixture| EngineSpec {
        draft: Some(DraftLane::counted_at_open()),
        ..f.spec.clone()
    };
    // What a server states: every value the logs also hold, then `more`.
    let stated = |mut c: om_drive::DriveConfig, more: Vec<ActivationEntry>| {
        let logged = logged_entries(&c.sched, c.regulator.mode(), c.sched_policy, None);
        let logged = logged.into_iter().filter_map(|(n, v)| Some((n, v?)));
        let entries = logged.map(|(n, v)| ActivationEntry::new(n, v, "test"));
        c.activation = Some(Activation::new(vec![], entries.chain(more).collect()).unwrap());
        c.pipeline_depth = 1;
        c
    };
    let config = |f: &Fixture, shape| stated(lane_config(f, shape, Mode::Shadow), Vec::new());
    let small = Shape {
        pages: 20,
        ..one_at_a_time()
    };
    let big = Shape { pages: 64, ..small };
    let cases = [
        (false, big, None),
        (true, big, None),
        (true, small, None),
        (true, big, Some(0)),
    ];
    for (recurrent, shape, dear) in cases {
        let (f, at) = (Fixture::new(recurrent), (recurrent, shape.pages, dear));
        let (_, plain) = drive(&f, shape, &f.spec, &reqs());
        let mut spec = at_open(&f);
        spec.draft.as_mut().unwrap().source = DraftSource::CountedAtOpen(dear);
        let mut d = Driver::open(config(&f, shape), &spec, f.identity.clone()).unwrap();
        d.set_page_digest_check(true);
        let said = d.activation().unwrap().get("draft").unwrap().clone();
        let lane = d.lane_tables().is_some();
        assert_eq!(d.engine_mut().ranks(), lane, "{at:?}");
        println!("{at:?}: {} ({})", said.value, said.source);
        if shape.pages < 21 {
            assert_eq!(said.value, "off", "{at:?}");
            assert!(said.source.starts_with("not measured"), "{}", said.source);
        } else if dear.is_some() {
            assert_eq!(said.value, "off", "{at:?}");
            // On a slow machine no pass may be worth its price in any case.
            let why = ["costs more than 0", "no pass costs less"];
            assert!(why.iter().any(|w| said.source.contains(w)), "{said:?}");
        } else {
            assert!(said.source.starts_with("measured when"), "{}", said.source);
            let prices = said.value.strip_prefix("counted ");
            let prices = prices.and_then(|p| p.strip_suffix(" MatchLength"));
            assert_eq!(prices.is_some(), lane, "{said:?}");
            if let Some(p) = prices {
                assert_eq!(p.parse::<CountedLane>().unwrap().to_string(), p);
            }
        }
        for r in reqs() {
            d.submit(r).unwrap();
        }
        run_checked(&mut d).unwrap();
        assert_eq!(tokens_of(&d.take_ended()), plain, "{at:?}");
        let dir = Dir::new(&format!(
            "lane-at-open-{recurrent}-{}-{dear:?}",
            shape.pages
        ));
        let rec = d.finish(&dir.file("run")).unwrap();
        om_drive::verify_run(&rec.dir, rec.digest, &at_open(&f), Some(&[])).unwrap();
        let e = om_drive::verify_run(&rec.dir, rec.digest, &f.spec, Some(&[]));
        assert_eq!(e.is_err(), lane, "{at:?}");
    }
    // A run that could not say its prices, or would hold two steps in flight
    // without the lane.
    let f = Fixture::new(false);
    for bad in [
        om_drive::DriveConfig {
            activation: None,
            ..config(&f, big)
        },
        om_drive::DriveConfig {
            pipeline_depth: 2,
            ..config(&f, big)
        },
    ] {
        let e = Driver::open(bad, &at_open(&f), f.identity.clone());
        let e = e.err().unwrap().to_string();
        assert!(e.contains("measures its prices with one step"), "{e}");
    }
    // A run of another lane says which flags its replay needs.
    for (value, want) in [
        ("lookup MatchLength", "draft flags"),
        ("counted x MatchLength", "after=36"),
    ] {
        let entry = ActivationEntry::new("draft", value, "--draft");
        let c = stated(lane_config(&f, big, Mode::Shadow), vec![entry]);
        let mut d = Driver::open(c, &f.spec, f.identity.clone()).unwrap();
        d.submit(request(1, prompt(3, 9), 4)).unwrap();
        run_checked(&mut d).unwrap();
        let dir = Dir::new(&format!("lane-at-open-{}", &value[..7]));
        let rec = d.finish(&dir.file("run")).unwrap();
        let e = om_drive::verify_run(&rec.dir, rec.digest, &at_open(&f), Some(&[]));
        let e = e.unwrap_err().to_string();
        assert!(e.contains(want), "{e}");
    }
}

#[test]
fn a_lane_the_configuration_cannot_hold_is_refused_by_name() {
    let f = Fixture::new(false);
    let spec = lane_spec(&f, DraftLength::MatchLength);
    // The regulator sized for one key per sequence.
    let e = Driver::open(
        drive_config(&f, Shape::small(), Mode::Shadow),
        &spec,
        f.identity.clone(),
    )
    .err()
    .unwrap()
    .to_string();
    assert!(e.starts_with("drive.lane:"), "{e}");
    assert!(e.contains("max_entries=3, max_running=3, need=6"), "{e}");
    // Room for both keys, but a base draft cap of 1: every throttled lane
    // draft would be cut to one token, so the lane is refused by name.
    let mut small_base = drive_config(&f, Shape::small(), Mode::Shadow);
    small_base.regulator =
        om_drive::regulator_policy(Mode::Shadow, 6, om_drive::unit_weights().unwrap()).unwrap();
    let e = Driver::open(small_base, &spec, f.identity.clone())
        .err()
        .unwrap()
        .to_string();
    assert!(
        e.starts_with("drive.lane:") && e.contains("l_base=1, max_drafts=16"),
        "{e}"
    );
    // At and either side of the threshold (night review 2026-12-21): a base
    // one under the lane's longest draft is refused by name, the base of
    // exactly MAX_DRAFTS opens.
    let policy_with_base = |l_base: u8| {
        use om_ir::q32::Q32_31;
        use om_regulator::ir::regulator::{
            Bases, Calibration, Policy, PolicyVersion, ThrottleRule,
        };
        Policy::new(
            PolicyVersion(1),
            Bases::new(l_base, 1).unwrap(),
            Mode::Shadow,
            ThrottleRule::Proportional,
            6,
            Calibration::Uncalibrated {
                value: Q32_31::HALF,
            },
            Calibration::Uncalibrated {
                value: om_drive::unit_weights().unwrap(),
            },
        )
        .unwrap()
    };
    let max = om_regulator::ir::regulator::MAX_DRAFTS;
    let mut under = drive_config(&f, Shape::small(), Mode::Shadow);
    under.regulator = policy_with_base(max - 1);
    let e = Driver::open(under, &spec, f.identity.clone())
        .err()
        .unwrap()
        .to_string();
    assert!(
        e.starts_with("drive.lane:")
            && e.contains(&format!("l_base={}, max_drafts={max}", max - 1)),
        "{e}"
    );
    let mut at = drive_config(&f, Shape::small(), Mode::Shadow);
    at.regulator = policy_with_base(max);
    assert!(
        Driver::open(at, &spec, f.identity.clone()).is_ok(),
        "a base of exactly MAX_DRAFTS must open the lane"
    );
    for n in [0u8, 17] {
        let e = Driver::open(
            lane_config(&f, Shape::small(), Mode::Shadow),
            &lane_spec(&f, DraftLength::Fixed(n)),
            f.identity.clone(),
        )
        .err()
        .unwrap()
        .to_string();
        assert!(e.contains(&format!("draft_len={n}")), "{e}");
    }
}

// ------------------------------------------------- exact verify, U-1, oracle

struct Bench {
    engine: Engine,
    pages: Vec<PageId>,
    snaps: Vec<SnapshotId>,
}

const PT: u32 = 4;

fn bench(f: &Fixture, pages: u32) -> Bench {
    let mut engine = Engine::reference(
        &f.spec.model,
        Dtype::F32,
        f.identity.record().parts().weights.0,
        PoolConfig {
            page_tokens: PT,
            page_count: pages,
            snapshot_count: if f.recurrent { 4 } else { 0 },
            max_in_flight: 1,
        },
    )
    .unwrap();
    let pages = engine.alloc_pages(pages).unwrap();
    let snaps = if f.recurrent {
        engine.alloc_snapshots(4).unwrap()
    } else {
        Vec::new()
    };
    Bench {
        engine,
        pages,
        snaps,
    }
}

impl Bench {
    /// One step of `tokens` after `context`; the snapshots alternate.
    fn step(
        &mut self,
        context: u32,
        tokens: Vec<u32>,
        drafts: &[u32],
        n: usize,
    ) -> (Vec<u32>, u32) {
        let r = self.report(context, tokens, drafts, n);
        (r.seqs[0].tokens.clone(), r.seqs[0].accepted_drafts)
    }

    fn report(&mut self, context: u32, tokens: Vec<u32>, drafts: &[u32], n: usize) -> StepReport {
        let rows = context + tokens.len() as u32 + drafts.len() as u32;
        let snap = |i: usize| self.snaps.get(i % 2).copied();
        let plan = StepPlan {
            plan_id: n as u64 + 1,
            seqs: vec![SeqPlan {
                seq_id: 1,
                context_len: context,
                tokens,
                pages: self.pages[..rows.div_ceil(PT) as usize].to_vec(),
                snapshot_in: if n == 0 { None } else { snap(n + 1) },
                snapshot_out: snap(n),
                sample: Sample::Greedy,
                emit_logits: false,
            }],
        };
        self.engine.run_drafted(&plan, drafts).unwrap()
    }

    fn bytes(&mut self) -> Held {
        let pages = self
            .pages
            .clone()
            .into_iter()
            .map(|p| self.engine.read_page(p).unwrap())
            .collect();
        let s0 = self
            .snaps
            .first()
            .map(|&s| self.engine.read_snapshot(s).unwrap());
        let s1 = self
            .snaps
            .get(1)
            .map(|&s| self.engine.read_snapshot(s).unwrap());
        (pages, s0, s1)
    }
}

/// Every page's bytes, then the two recurrent snapshots' (when the model has
/// recurrent layers).
type Held = (Vec<Vec<u8>>, Option<Vec<u8>>, Option<Vec<u8>>);

fn exact_verify(recurrent: bool) {
    let f = Fixture::new(recurrent);
    let prompt = prompt(4, 6);
    // Solo: the prompt, then six decode steps.
    let mut solo = bench(&f, 8);
    let (t, _) = solo.step(0, prompt.clone(), &[], 0);
    let mut ys = vec![t[0]];
    let mut after = Vec::new();
    for n in 1..=6usize {
        let ctx = (prompt.len() + n - 1) as u32;
        let (t, _) = solo.step(ctx, vec![*ys.last().unwrap()], &[], n);
        ys.push(t[0]);
        after.push(solo.bytes());
    }
    // ys[0] is the prompt's token, ys[k] the k-th decode step's.
    for accept in 0..=5usize {
        let mut drafted = bench(&f, 8);
        drafted.step(0, prompt.clone(), &[], 0);
        let before = drafted.bytes();
        // Five drafts: the solo run's next tokens, the one after `accept`
        // changed so that it is rejected.
        let mut drafts: Vec<u32> = ys[1..6].to_vec();
        if accept < drafts.len() {
            drafts[accept] = (drafts[accept] + 1) % 260;
        }
        let (tokens, a) = drafted.step(prompt.len() as u32, vec![ys[0]], &drafts, 1);
        assert_eq!(a as usize, accept, "recurrent={recurrent}");
        assert_eq!(
            tokens,
            ys[1..=accept + 1],
            "recurrent={recurrent}, accept={accept}"
        );
        // The verify pass kept the rows of 1 + accept solo steps, bit for
        // bit, and restored the rejected rows to what they held before it:
        // the solo run never wrote them, so every page equals the solo run's
        // after step 1 + accept.
        let (pages, s0, s1) = drafted.bytes();
        let (want_pages, want_s0, want_s1) = &after[accept];
        for (i, (got, want)) in pages.iter().zip(want_pages).enumerate() {
            assert_eq!(
                got, want,
                "recurrent={recurrent}, page {i}, accept={accept}"
            );
        }
        if recurrent {
            // The pass read snapshot 0 (the prompt's state) and wrote
            // snapshot 1: the state after the last kept row, which the solo
            // run's step 1 + accept wrote to snapshot (1 + accept) % 2.
            assert_eq!(s0, before.1, "the input state is untouched");
            let solo_state = if (accept + 1) % 2 == 0 {
                want_s0
            } else {
                want_s1
            };
            assert_eq!(&s1, solo_state, "recurrent state, accept={accept}");
        }
    }
}

#[test]
fn a_dense_verify_pass_equals_its_solo_steps_bit_for_bit() {
    exact_verify(false);
}

#[test]
fn a_gated_delta_verify_pass_equals_its_solo_steps_bit_for_bit() {
    exact_verify(true);
}

#[test]
fn the_prefix_digest_is_the_page_chain_hash() {
    // A whole page's digest is the scheduler's own block hash.
    let t = [1u32, 2, 3, 4];
    assert_eq!(
        prefix_digest(&t, 4, b"").0,
        om_sched::pages::BlockManager::chain_hash(None, &t, b"")
    );
}

// ------------------------------------------- the band of a shared decode pass

/// The forward enumerator's band for a decode row is read from its pass
/// (`pipeline.rs` `pass_of`): the rows of every sequence in the plan and the
/// longest context any of them reaches. A drafted plan holds one sequence
/// (the core asks for drafts only then), so in a lane run a decode row
/// shares its pass with longer contexts exactly in the plans that carry no
/// drafts. On the shipped registry the default band has no kernel
/// (H-KERNEL-01), and the refusal names the band: here it must be the band
/// of the longest context in the pass, not of the row's own.
///
/// A drafted step's record names the band of its verify pass of `1 + D`
/// rows at the context after all of them, the band the recorder names for
/// the step (review B1-LANE F5), and never the band of a one-row decode.
#[test]
fn a_decode_row_sharing_a_pass_with_a_longer_context_is_banded_by_it() {
    use om_drive::record::{ForwardLog, ForwardRecordClass};
    use om_drive::run::{run_with_env, ForwardEnv, FILE_FORWARD};
    use om_engine_ir::ids::Phase;
    use om_engine_ir::kernel::Band;
    use std::num::NonZeroU32;

    let f = Fixture::new(false);
    let spec = lane_spec(&f, DraftLength::MatchLength);
    let mut env = ForwardEnv::shipped().unwrap();
    // No device, as opposed to "not looked": enumeration reaches the bands.
    env.accelerator = Ok(None);
    let dir = Dir::new("lane-band");
    let run = run_with_env(
        lane_config(&f, Shape::small(), Mode::Shadow),
        &spec,
        f.identity.clone(),
        vec![
            request(1, looping(3, 3, 2), 14),
            request(2, prompt(9, 60), 2),
        ],
        &env,
        &dir.file("run"),
    )
    .unwrap();
    let plans: BTreeMap<u64, om_sched::record::StepPlanParts> = run
        .executed_plans
        .iter()
        .map(|b| {
            let p = om_sched::abi::StepPlan::decode(b).unwrap();
            (p.plan_id, p)
        })
        .collect();
    let bytes = std::fs::read(run.record.dir.join(FILE_FORWARD)).unwrap();
    let log = ForwardLog::decode_verified(&bytes, run.record.manifest.heads.forward).unwrap();
    let mut shared = 0;
    let mut drafted = 0;
    for r in log.records() {
        if r.class == ForwardRecordClass::Prefill {
            continue;
        }
        assert_eq!(r.class, ForwardRecordClass::Refused, "{r:?}");
        let p = &plans[&r.plan_id];
        let own = p.seqs.iter().find(|s| s.seq_id == r.seq_id).unwrap();
        let others: Vec<_> = p.seqs.iter().filter(|s| s.seq_id != r.seq_id).collect();
        let rows: u32 = 1 + others.iter().map(|s| s.query_len).sum::<u32>();
        let other_context = others
            .iter()
            .map(|s| s.context_len + s.query_len)
            .max()
            .unwrap_or(0);
        let mine = own.context_len + 1;
        let band = Band::of_rows(
            Phase::Decode,
            NonZeroU32::new(rows).unwrap(),
            mine.max(other_context),
        );
        let alone = Band::of_rows(Phase::Decode, NonZeroU32::new(rows).unwrap(), mine);
        let cause = r.cause.as_deref().unwrap();
        if !p.draft_tokens.is_empty() {
            drafted += 1;
            assert!(others.is_empty(), "a drafted plan holds one sequence");
            let d = p.draft_tokens.len() as u32;
            assert_eq!(own.draft_count, d);
            let verify = Band::of(Phase::Verify, 1 + d, own.context_len + 1 + d).unwrap();
            assert!(
                cause.contains(&verify.to_string()),
                "{verify} not in {cause}"
            );
            assert!(!cause.contains(&band.to_string()), "{cause}");
            continue;
        }
        assert!(cause.contains(&band.to_string()), "{band} not in {cause}");
        if band != alone {
            shared += 1;
            assert!(!cause.contains(&alone.to_string()), "{cause}");
        }
    }
    assert!(
        shared > 0,
        "no decode row shared a pass with a longer context"
    );
    assert!(drafted > 0, "the lane drafted nothing in this run");
}

/// A verify step whose band binds is recorded as the one action its plan
/// carries, `Speculate { draft_len: D }`, and the regulator is not asked:
/// the lane chose the drafts before the step was planned (review B1-LANE
/// F5). The registry here is the reference executor's own entries, each
/// stated for the verify phase too, and the needs are the two operations
/// they cover, so that the verify band binds; it is a probe of the record,
/// not a claim about any kernel.
#[test]
fn a_verify_step_whose_band_binds_is_recorded_as_the_one_action_its_plan_carries() {
    use om_drive::policy::option_set_digest;
    use om_drive::record::{ForwardLog, ForwardRecordClass};
    use om_drive::run::{run_with_env, verify_run_with, ForwardEnv, FILE_FORWARD};
    use om_engine_ir::ids::Phase;
    use om_engine_ir::kernel::Operation;
    use om_engine_ir::substrate::Backend;
    use om_intel::kernels::{needs, Entry, Registry, VARIANTS};
    use om_regulator::ir::regulator::PlanAction;

    let f = Fixture::new(false);
    let spec = lane_spec(&f, DraftLength::Fixed(2));
    let entries: Vec<Entry> = VARIANTS
        .iter()
        .filter(|e| e.backend == Backend::Reference)
        .map(|e| Entry {
            phases: &[Phase::PrefillChunk, Phase::Decode, Phase::Verify],
            ..*e
        })
        .collect();
    let covered = [Operation::Position, Operation::AttentionPaged];
    let mut env = ForwardEnv::shipped().unwrap();
    env.registry = Registry::new(Box::leak(entries.into_boxed_slice())).unwrap();
    env.accelerator = Ok(None);
    env.needs = Some(Ok(needs(&f.spec.model.facts())
        .unwrap()
        .into_iter()
        .filter(|n| covered.contains(&n.operation))
        .collect()));
    let dir = Dir::new("lane-verify-record");
    let run = run_with_env(
        lane_config(&f, one_at_a_time(), Mode::Shadow),
        &spec,
        f.identity.clone(),
        reqs(),
        &env,
        &dir.file("run"),
    )
    .unwrap();
    let plans: BTreeMap<u64, om_sched::record::StepPlanParts> = run
        .executed_plans
        .iter()
        .map(|b| {
            let p = om_sched::abi::StepPlan::decode(b).unwrap();
            (p.plan_id, p)
        })
        .collect();
    let bytes = std::fs::read(run.record.dir.join(FILE_FORWARD)).unwrap();
    let log = ForwardLog::decode_verified(&bytes, run.record.manifest.heads.forward).unwrap();
    let mut drafted = 0;
    for r in log.records() {
        let p = &plans[&r.plan_id];
        if p.draft_tokens.is_empty() {
            continue;
        }
        drafted += 1;
        let draft_len = p.draft_tokens.len() as u8;
        let one = [PlanAction::Speculate {
            draft_len,
            lanes: 0,
        }];
        assert_eq!(r.class, ForwardRecordClass::NoChoice, "{r:?}");
        assert!(r.enumerated, "{r:?}");
        assert_eq!(r.option_count, 1, "{r:?}");
        assert_eq!(r.option_digest, option_set_digest(&one), "{r:?}");
        assert_eq!((r.regulator_answer, r.taken_answer), (None, None), "{r:?}");
        assert_eq!((r.hole, r.cause.as_deref()), (None, None), "{r:?}");
    }
    assert!(drafted > 0, "the lane drafted nothing in this run");
    verify_run_with(&run.record.dir, run.record.digest, &spec, &env).unwrap();
}

/// Packet INT-7. What a drafted run's steps cost is read from its written
/// logs by kind and rows, equals what the core held, and files the verify
/// passes apart from decode and prompt steps; one call reads a cost, and a
/// kind and row count that no step was measured at is refused by name.
#[test]
fn a_drafted_runs_costs_by_kind_are_read_from_its_logs_and_equal_the_cores() {
    use om_drive::run::{row_cost, row_costs};
    use om_sched::policy::RowKind;
    let f = Fixture::new(false);
    let spec = lane_spec(&f, DraftLength::MatchLength);
    let (d, _) = drive(&f, one_at_a_time(), &spec, &reqs());
    let held = d.core().row_costs();
    let dir = Dir::new("lane-row-costs");
    let rec = d.finish(&dir.file("run")).unwrap();
    let read = row_costs(&rec.dir, &rec.manifest).unwrap();
    assert_eq!(read, held);
    for kind in [RowKind::Decode, RowKind::Prompt, RowKind::Verify] {
        assert!(read.iter().any(|c| c.kind == kind), "{kind:?}: {read:?}");
    }
    let verify = read.iter().find(|c| c.kind == RowKind::Verify).unwrap();
    assert!(verify.rows >= 2, "a verify pass holds a draft: {verify:?}");
    assert_eq!(
        row_cost(&read, RowKind::Verify, verify.rows).unwrap(),
        (verify.mean_ns_per_row, verify.count)
    );
    let e = row_cost(&read, RowKind::Verify, 99)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("drive.row_cost") && e.contains("kind=Verify, rows=99") && e.contains("Verify:"),
        "{e}"
    );
    // The width's costs are the decode steps and no others.
    let widths = om_drive::run::width_costs(&rec.dir, &rec.manifest).unwrap();
    let decode: Vec<(u32, u64)> = read
        .iter()
        .filter(|c| c.kind == RowKind::Decode)
        .map(|c| (c.rows, c.count))
        .collect();
    assert_eq!(
        widths.iter().map(|c| (c.rows, c.count)).collect::<Vec<_>>(),
        decode
    );
}

/// Every admitted recall draft of a written run is attributed to a stream of
/// the store, and a reply, a store or a rule that is not the run's is refused
/// by what is wrong with it.
fn attributed(
    logs: &Logs,
    store: &Store,
    sessions: &[Vec<u32>],
    reqs: &[Request],
    replies: &BTreeMap<u64, Vec<u32>>,
    drafts: &[(u64, u32, u8)],
) {
    use om_drive::recall_source::recall_sources;
    let ask = |store: &Store, rule: Rule, replies: &BTreeMap<u64, Vec<u32>>| {
        recall_sources(&logs.regulator, &logs.inputs, store, rule, replies)
            .map_err(|e| e.to_string())
    };
    let found = ask(store, Rule::Freq, replies).unwrap();
    let said: Vec<_> = found
        .iter()
        .map(|s| (s.seq, s.prefix_len, s.drafted))
        .collect();
    assert!(!said.is_empty());
    assert_eq!(said, drafts);
    // The last draft of one request, and the reply cut to the context it was
    // drafted at, then one token short of it.
    let last = found.iter().rev().find(|s| s.seq == found[0].seq).unwrap();
    let prompt = reqs.iter().find(|r| r.id == last.seq).unwrap().prompt.len();
    let cut = |by: usize| {
        let mut r = replies.clone();
        r.get_mut(&last.seq)
            .unwrap()
            .truncate(last.prefix_len as usize - prompt - by);
        ask(store, Rule::Freq, &r)
    };
    assert_eq!(cut(0).unwrap(), found);
    assert!(cut(1).unwrap_err().contains("context is longer"));
    let mut altered = replies.clone();
    altered.get_mut(&last.seq).unwrap()[0] ^= 1;
    let mut lacking = replies.clone();
    lacking.remove(&last.seq);
    let other = Store::build(CARD_PARAMS, &sessions[..1]).unwrap();
    // A store that recalls something else after the first draft's context.
    let first = &found[0];
    let asked = &reqs.iter().find(|r| r.id == first.seq).unwrap().prompt;
    let mut elsewhere: Vec<u32> = asked.iter().chain(&replies[&first.seq]).copied().collect();
    elsewhere.truncate(first.prefix_len as usize);
    elsewhere.extend([7_777; 16]);
    let elsewhere = Store::build(CARD_PARAMS, &[elsewhere]).unwrap();
    let table = [
        (ask(store, Rule::Scope, replies), "a scope read's cursor"),
        (
            ask(store, Rule::Freq, &altered),
            "not the context the receipt binds",
        ),
        (ask(store, Rule::Freq, &lacking), "no generated tokens"),
        (
            ask(&other, Rule::Freq, replies),
            "store or rule than the run's",
        ),
        (
            ask(&elsewhere, Rule::Freq, replies),
            "the store's read is not the draft",
        ),
    ];
    for (got, want) in table {
        let e = got.unwrap_err();
        assert!(e.contains(want), "{want}: {e}");
    }
}

/// What a draft lane may be: each rule alone, at its boundary.
#[test]
fn a_draft_lane_is_refused_by_each_of_its_rules_alone() {
    use om_ir::q32::Q32_31;
    let store = Arc::new(Store::build(CARD_PARAMS, &[vec![1, 2, 3, 4, 5, 6]]).unwrap());
    let prices = |n: u8| {
        vec![Price {
            length: n,
            hundredths: 100 + 50 * u32::from(n),
        }]
    };
    let recall = |rule, pools| {
        DraftSource::Recall(RecallLane {
            store: Arc::clone(&store),
            rule,
            pools,
        })
    };
    let counted = || {
        DraftSource::Counted(CountedLane {
            prices: prices(3),
            after: 0,
        })
    };
    let pools = |n| recall(Rule::Freq, Some(prices(n)));
    use DraftLength::{Fixed, MatchLength};
    let (none, zero, less) = (None, Some(Q32_31::ZERO), Some(Q32_31(-1)));
    let table = [
        (MatchLength, counted(), none, true),
        (Fixed(3), counted(), none, false),
        (MatchLength, counted(), zero, false),
        (Fixed(3), pools(3), none, true),
        (Fixed(3), pools(4), none, false),
        (MatchLength, pools(3), none, true),
        (MatchLength, pools(3), zero, false),
        (
            MatchLength,
            recall(Rule::Scope, Some(prices(3))),
            none,
            false,
        ),
        (MatchLength, DraftSource::Session, zero, true),
        (MatchLength, DraftSource::Session, less, false),
        (Fixed(1), DraftSource::Session, none, true),
        (Fixed(16), DraftSource::Session, none, true),
        (Fixed(0), DraftSource::Session, none, false),
        (Fixed(17), DraftSource::Session, none, false),
    ];
    // What a server drafts with unasked has a price above which it does not.
    let cheap = DraftLane::counted_where_cheap().source;
    assert!(matches!(cheap, DraftSource::CountedAtOpen(Some(_))));
    for (n, (length, source, efe_beta, taken)) in table.into_iter().enumerate() {
        let lane = DraftLane {
            length,
            source,
            efe_beta,
        };
        assert_eq!(lane.check().is_ok(), taken, "row {n}: {:?}", lane.check());
    }
}
