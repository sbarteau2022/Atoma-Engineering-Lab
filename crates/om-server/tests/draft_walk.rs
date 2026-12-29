//! `om-server relay-draft` (PR-CIRC-2): the walk on made-up token streams,
//! and the whole command's read on the committed live sessions.
//!
//! Provenance: written in this repository, 2026-12-26.

mod common;

use om_server::draft_walk::{ended, longer, report, self_offers, store_offers, walk, Offer};
use om_torus::recall_store::{Pieces, Store, CARD_PARAMS};
use std::path::Path;

fn store(streams: &[Vec<u32>]) -> Store {
    let pieces = Pieces::from_fn(300, |id| {
        Some(if id < 256 { &[7u8][..] } else { &[8u8][..] })
    })
    .unwrap();
    let names = (0..streams.len()).map(|i| [i as u8 + 1; 32]).collect();
    Store::build_named(CARD_PARAMS, streams, pieces, names).unwrap()
}

fn offers(accepted: &[u32]) -> Vec<Offer> {
    accepted
        .iter()
        .map(|&a| Offer {
            drafted: a,
            accepted: a,
            from: None,
        })
        .collect()
}

#[test]
fn a_walk_moves_on_by_the_accepted_tokens_plus_one() {
    // Positions 0, 3, 4: the offer at 1 is never asked for.
    let w = walk(&offers(&[2, 9, 0, 0, 1, 0]));
    assert_eq!((w.steps, w.accepted), (3, 3));
    assert_eq!((w.drafts, w.drafted), (2, 3));
    assert_eq!(w.hits, [0, 4]);
    // An offer that reaches the reply's end ends the walk.
    assert_eq!(walk(&offers(&[3, 0, 0])).steps, 1);
    assert_eq!(walk(&[]).steps, 0);
    // Nothing drafted: a step a token.
    assert_eq!(walk(&offers(&[0; 5])).steps, 5);
}

#[test]
fn both_takes_the_longer_offer_at_each_position() {
    let both = longer(&offers(&[1, 0, 4]), &offers(&[2, 0, 3]));
    assert_eq!(
        both.iter().map(|o| o.accepted).collect::<Vec<_>>(),
        [2, 0, 4]
    );
    // On a tie the first drafter's offer stands, with what it drafted.
    let first = [Offer {
        drafted: 5,
        ..offers(&[1])[0]
    }];
    assert_eq!(longer(&first, &offers(&[1])), first);
}

#[test]
fn a_store_drafts_the_text_it_holds_and_not_past_the_first_difference() {
    let s = store(&[(100..120).collect()]);
    let prompt = [1, 2, 100, 101, 102];
    // The reply follows the stream for two tokens, then leaves it.
    let o = store_offers(&s, &prompt, &[103, 104, 9, 9], &[]);
    assert_eq!(o[0].accepted, 2);
    assert!(o[0].drafted > 2);
    assert_eq!(o[0].from.and_then(|p| s.name_of(p)), Some([1; 32]));
    // After 104, 9 the last three tokens are nowhere in the store.
    assert_eq!(o[3], Offer::default());
}

#[test]
fn the_requests_own_text_drafts_and_no_later_token_is_seen() {
    let prompt = [5, 6, 7, 8, 9, 1, 5, 6, 7];
    let o = self_offers(&prompt, &[8, 9, 1, 2], &[]);
    assert_eq!((o[0].drafted, o[0].accepted), (3, 3));
    // What an offer says at a position does not change with the reply after
    // it, except how much of it is accepted.
    let p = self_offers(&prompt, &[8, 4, 4, 4], &[]);
    assert_eq!((p[0].drafted, p[0].accepted), (3, 1));
}

#[test]
fn a_reply_ends_with_its_stop_token_and_no_draft_holds_one() {
    assert_eq!(ended(&[1, 2, 259, 3], &[259]), [1, 2, 259]);
    assert_eq!(ended(&[1, 2], &[259]), [1, 2]);
    let s = store(&[vec![5, 6, 7, 8, 259, 9, 10]]);
    let o = store_offers(&s, &[5, 6, 7], &[8, 259], &[259]);
    assert_eq!((o[0].drafted, o[0].accepted), (1, 1));
    let o = self_offers(&[5, 6, 7, 8, 259, 5, 6, 7], &[8, 259], &[259]);
    assert_eq!((o[0].drafted, o[0].accepted), (1, 1));
}

/// The tests' template answers with other marks (`<x>A:`) than it prompts with
/// (`<x>a:`), as a template does that prompts with an empty reasoning.
#[test]
fn a_reply_with_reasoning_is_forced_after_a_prompt_that_leaves_it_open() {
    let text = common::text_edge();
    let request =
        br#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0}"#;
    let reply =
        |r: &str| serde_json::json!({"role":"assistant","content":"yo","reasoning_content":r});
    let f = text.forced_reply(request, &reply("hm")).unwrap();
    let ids = |s: &str| text.program().ingress(s.as_bytes()).unwrap().ids;
    assert!(f.prompt.ends_with(&ids("A:")));
    assert_eq!(f.reply, ids("hm|yo;"));
    for blank in ["", " \n"] {
        let e = text.forced_reply(request, &reply(blank)).unwrap_err();
        let e = e.to_string();
        assert!(e.contains("cannot be forced"), "{e}");
        // The first token that differs is the one that opens the answer.
        let first = format!("first_difference={}", f.prompt.len() - 2);
        assert!(e.contains(&first), "{e}");
    }
}

/// The live sessions of 2026-12-19, not the sessions PR-CIRC-2 reads.
#[test]
fn every_exchange_of_a_record_is_walked_or_skipped_with_its_reason() {
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/review/relay-live/records");
    let mut dirs = vec![root];
    let mut record = None;
    while let Some(d) = dirs.pop() {
        if d.join("relay.log").is_file() {
            record = Some(d);
            break;
        }
        dirs.extend(
            std::fs::read_dir(&d)
                .unwrap()
                .map(|e| e.unwrap().path())
                .filter(|p| p.is_dir()),
        );
    }
    let record = record.expect("a committed record");
    let text = common::text_edge();
    let bytes: Vec<u32> = (0..64).map(|i| 32 + i).collect();
    let stores = [("a".to_string(), store(&[bytes]))];
    let out = report(&record, &text, &stores).unwrap();
    assert_eq!(out, report(&record, &text, &stores).unwrap());
    let n = |head: &str| out.lines().filter(|l| l.starts_with(head)).count();
    let all = om_server::relay::verify(&record).unwrap().exchanges.len();
    assert_eq!(n("exchange ") + n("skip "), all, "{out}");
    assert_eq!(n("self "), n("exchange "));
    assert_eq!(n("both "), n("exchange "));
}
