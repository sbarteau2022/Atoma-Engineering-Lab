//! Tests of the toroidal recall store (`src/recall_store.rs`).
//! Provenance: written in this repository, 2026-12-19, packet TORUS-RECALL.

use om_torus::recall_store::{
    address, Chain, Params, Pieces, Refuse, Rule, Store, Verdict, CARD_PARAMS, MAX_DRAFT,
    SCOPE_VOTERS,
};
use sha2::{Digest, Sha256};

fn store(streams: &[&[u32]]) -> Store {
    let s: Vec<Vec<u32>> = streams.iter().map(|x| x.to_vec()).collect();
    Store::build(CARD_PARAMS, &s).unwrap()
}

#[test]
fn encode_decode_round_trips_and_keeps_the_digest() {
    let s = store(&[&[1, 2, 3, 4, 5], &[9, 9, 9], &[]]);
    let bytes = s.encode();
    let d = Store::decode(&bytes).unwrap();
    assert_eq!(d.digest(), s.digest());
    assert_eq!(d.streams(), 3);
    assert_eq!(d.stream_tokens(0), &[1, 2, 3, 4, 5]);
    assert_eq!(s.digest(), <[u8; 32]>::from(Sha256::digest(&bytes)));
    // One token different: another digest.
    assert_ne!(
        store(&[&[1, 2, 3, 4, 6], &[9, 9, 9], &[]]).digest(),
        s.digest()
    );
}

#[test]
fn malformed_bytes_are_refused_by_name() {
    let bytes = store(&[&[1, 2, 3, 4]]).encode();
    let mut bad = bytes.clone();
    bad[0] = b'X';
    assert_eq!(
        Store::decode(&bad).unwrap_err(),
        Refuse::Format("magic".into())
    );
    let mut v4 = bytes.clone();
    v4[8] = 4;
    assert_eq!(
        Store::decode(&v4).unwrap_err(),
        Refuse::Format("version 4".into())
    );
    // B20: the message names every version this build reads.
    assert_eq!(
        Store::decode(&v4).unwrap_err().to_string(),
        "not a recall store of version 1, 2 or 3: version 4"
    );
    // Version 3 (packet CIRC-3) promises a byte table and then the stream
    // names: without them, refused.
    let mut v3 = bytes.clone();
    v3[8] = 3;
    assert!(matches!(Store::decode(&v3), Err(Refuse::Format(s)) if s.starts_with("truncated")));
    // Version 2 promises a byte table after the streams: without one, refused.
    let mut v2 = bytes.clone();
    v2[8] = 2;
    assert!(matches!(Store::decode(&v2), Err(Refuse::Format(s)) if s.starts_with("truncated")));
    assert!(
        matches!(Store::decode(&bytes[..bytes.len() - 1]), Err(Refuse::Format(s)) if s.starts_with("truncated"))
    );
    let mut long = bytes.clone();
    long.push(0);
    assert_eq!(
        Store::decode(&long).unwrap_err(),
        Refuse::Format("1 trailing bytes".into())
    );
    for (field, p) in [
        (
            "dims",
            Params {
                dims: 0,
                ..CARD_PARAMS
            },
        ),
        (
            "dims",
            Params {
                dims: 17,
                ..CARD_PARAMS
            },
        ),
        (
            "window",
            Params {
                window: 33,
                ..CARD_PARAMS
            },
        ),
        (
            "degree",
            Params {
                degree: 0,
                ..CARD_PARAMS
            },
        ),
        (
            "cap",
            Params {
                cap: 0,
                ..CARD_PARAMS
            },
        ),
    ] {
        assert_eq!(Store::build(p, &[]).unwrap_err(), Refuse::Param(field));
    }
}

#[test]
fn recent_takes_the_longest_match_then_the_most_recent() {
    // Stream 0 matches 4 tokens and continues 50; stream 1 matches 3 (more
    // recent) and continues 60; stream 2 matches 4 (most recent) and continues 70.
    let s = store(&[
        &[8, 1, 2, 3, 50, 51],
        &[9, 1, 2, 3, 60],
        &[8, 1, 2, 3, 70, 71, 72],
    ]);
    let v = s.read(&[5, 8, 1, 2, 3], Rule::Recent, None);
    assert_eq!(
        v,
        Verdict::Recall {
            tokens: vec![70, 71, 72],
            from: 14
        }
    );
    // As many tokens as the match is long: the match is 4, the stream has 3.
    // Leaving stream 2 out, stream 0 wins on length over the more recent stream 1.
    let v = s.read(&[5, 8, 1, 2, 3], Rule::Recent, Some(2));
    assert_eq!(
        v,
        Verdict::Recall {
            tokens: vec![50, 51],
            from: 3
        }
    );
}

#[test]
fn miss_hold_and_the_half_share_rule() {
    let s = store(&[&[1, 2, 3, 10], &[1, 2, 3, 11], &[1, 2, 3, 12]]);
    // Nothing shares the last three tokens.
    assert_eq!(s.read(&[4, 5, 6], Rule::Flat, None), Verdict::Miss);
    // Too short a context.
    assert_eq!(s.read(&[2, 3], Rule::Torus, None), Verdict::Miss);
    // Three voters on three tokens: no token holds half.
    for r in [Rule::Flat, Rule::Freq, Rule::Torus] {
        assert_eq!(s.read(&[1, 2, 3], r, None), Verdict::Hold, "{r:?}");
    }
    // Two of three: the majority token, from its most recent voter.
    let s = store(&[&[1, 2, 3, 10, 20], &[1, 2, 3, 11], &[1, 2, 3, 10, 21]]);
    assert_eq!(
        s.read(&[1, 2, 3], Rule::Flat, None),
        // 10 holds 2/3; then 20 against 21 is exactly half, the tie goes to
        // the most recent voter (stream 2).
        Verdict::Recall {
            tokens: vec![10, 21],
            from: 11
        }
    );
    // A candidate with nothing after it is not a candidate.
    let s = store(&[&[1, 2, 3]]);
    assert_eq!(s.read(&[1, 2, 3], Rule::Recent, None), Verdict::Miss);
}

#[test]
fn drafts_stop_at_the_cap_and_at_the_end_of_the_stream() {
    let long: Vec<u32> = (0..100).collect();
    let s = Store::build(CARD_PARAMS, std::slice::from_ref(&long)).unwrap();
    for r in Rule::ALL {
        match s.read(&long[..40], r, None) {
            // Not this stream: it is the only one and the context is its
            // own; asked as another session, it recalls itself.
            Verdict::Recall { tokens, .. } => {
                assert!(tokens.len() <= MAX_DRAFT, "{r:?}");
                assert_eq!(tokens[0], 40, "{r:?}");
            }
            v => panic!("{r:?}: {v:?}"),
        }
    }
    let v = s.read(&long[..98], Rule::Flat, None);
    assert_eq!(
        v,
        Verdict::Recall {
            tokens: vec![98, 99],
            from: 97
        }
    );
    assert_eq!(s.read(&long[..40], Rule::Torus, Some(0)), Verdict::Miss);
}

#[test]
fn the_torus_weights_the_candidate_that_agrees_further_back() {
    // Two candidates share the last three tokens. The older one also agrees
    // on the four tokens before them; the newer one does not. Flat ties and
    // goes to the newer; the torus gives the older more weight.
    let s = store(&[&[7, 7, 7, 7, 1, 2, 3, 40], &[5, 6, 8, 9, 1, 2, 3, 41]]);
    let ctx = [7, 7, 7, 7, 1, 2, 3];
    assert_eq!(
        s.read(&ctx, Rule::Flat, None),
        Verdict::Recall {
            tokens: vec![41],
            from: 14
        }
    );
    assert_eq!(
        s.read(&ctx, Rule::Torus, None),
        Verdict::Recall {
            tokens: vec![40],
            from: 6
        }
    );
    let mut q = vec![0u32; 8];
    address(&CARD_PARAMS, &ctx, &mut q);
    // The address of an identical context scores the most: dims * one,
    // less the table's half-bucket offset.
    assert!(s.score(&q, 6) > s.score(&q, 14));
    assert!(s.score(&q, 6) <= 8 * (1i64 << 31));
}

#[test]
fn scores_and_addresses_are_pinned_integers() {
    // Every quantity is an integer, so these digests must be equal on every
    // machine (Linux x86_64 and the M1).
    let a: Vec<u32> = (0..300u32).map(|i| (i * 7919) % 211).collect();
    let s = Store::build(CARD_PARAMS, std::slice::from_ref(&a)).unwrap();
    let mut h = Sha256::new();
    let mut q = vec![0u32; 8];
    for k in 3..a.len() {
        address(&CARD_PARAMS, &a[..k], &mut q);
        for w in &q {
            h.update(w.to_le_bytes());
        }
        for p in (0..a.len()).step_by(37) {
            h.update(s.score(&q, p).to_le_bytes());
        }
    }
    let got = hex::encode(h.finalize());
    assert_eq!(got, PINNED, "address/score digest moved");
}

const PINNED: &str = "70bb68c1815665f2574872f174ee3a73b2f23c5a35a1ab870b77202fb4a0729e";

#[test]
fn the_chain_binds_every_field() {
    let s = store(&[&[1, 2, 3, 4], &[1, 2, 3, 5]]);
    let v = s.read(&[1, 2, 3], Rule::Recent, None);
    let base = {
        let mut c = Chain::default();
        c.record(&s, Rule::Recent, &[1, 2, 3], &v)
    };
    let mut c = Chain::default();
    assert_ne!(c.record(&s, Rule::Freq, &[1, 2, 3], &v), base);
    let mut c2 = Chain::default();
    assert_ne!(c2.record(&s, Rule::Recent, &[0, 1, 2, 3], &v), base);
    let mut c3 = Chain::default();
    assert_ne!(
        c3.record(&s, Rule::Recent, &[1, 2, 3], &Verdict::Hold),
        base
    );
    let other = store(&[&[1, 2, 3, 4], &[1, 2, 3, 6]]);
    let mut c4 = Chain::default();
    assert_ne!(c4.record(&other, Rule::Recent, &[1, 2, 3], &v), base);
    // Chained: the same read twice gives two digests, the second from the first.
    let mut c5 = Chain::default();
    let d1 = c5.record(&s, Rule::Recent, &[1, 2, 3], &v);
    let d2 = c5.record(&s, Rule::Recent, &[1, 2, 3], &v);
    assert_eq!(d1, base);
    assert_ne!(d1, d2);
    assert_eq!(c5.head(), d2);
    assert_eq!(c5.count(), 2);
}

// ---- The scope key (card part 7, TORUS-REL) ----

/// A byte table for ids 0..10: Rust-shaped pieces, so streams of ids are
/// streams of source text the scope tracker can type.
const PIECES: [&[u8]; 10] = [
    b"fn f() ", // 0
    b"{ ",      // 1
    b"} ",      // 2
    b"x",       // 3
    b"(",       // 4
    b") ",      // 5
    b"; ",      // 6
    b"match ",  // 7
    b"impl T ", // 8
    b"y",       // 9
];

fn pieces() -> Pieces {
    Pieces::from_fn(PIECES.len(), |id| PIECES.get(id as usize).copied()).unwrap()
}

fn scoped(streams: &[&[u32]]) -> Store {
    let s: Vec<Vec<u32>> = streams.iter().map(|x| x.to_vec()).collect();
    Store::build_with_pieces(CARD_PARAMS, &s, pieces()).unwrap()
}

#[test]
fn a_byte_table_round_trips_is_bound_into_the_digest_and_leaves_old_digests_alone() {
    let plain = store(&[&[1, 2, 3, 4, 5]]);
    let with = scoped(&[&[1, 2, 3, 4, 5]]);
    assert_ne!(plain.digest(), with.digest());
    let bytes = with.encode();
    assert_eq!(&bytes[8..12], &2u32.to_le_bytes());
    let d = Store::decode(&bytes).unwrap();
    assert_eq!(d.digest(), with.digest());
    assert_eq!(d.pieces(), Some(&pieces()));
    assert_eq!(d.pieces().unwrap().get(7), Some(&b"match "[..]));
    // A store without a table is still written as version 1.
    assert_eq!(&plain.encode()[8..12], &1u32.to_le_bytes());
    // An id the tokenizer has no bytes for is refused by number.
    assert_eq!(
        Pieces::from_fn(11, |id| PIECES.get(id as usize).copied()).unwrap_err(),
        Refuse::Input("no bytes for id 10".into())
    );
    // B20: a build whose inputs do not fit is not called a bad store file.
    assert_eq!(
        Refuse::Input("no bytes for id 10".into()).to_string(),
        "recall store inputs do not fit: no bytes for id 10"
    );
}

#[test]
fn scope_reads_as_freq_where_the_exact_key_hits() {
    let s = scoped(&[&[0, 1, 3, 4, 5, 6, 2], &[0, 1, 3, 4, 9, 6, 2]]);
    for ctx in [&[0u32, 1, 3][..], &[0, 1, 3, 4][..], &[1, 3, 4][..]] {
        assert_eq!(
            s.read(ctx, Rule::Scope, None),
            s.read(ctx, Rule::Freq, None)
        );
    }
}

#[test]
fn where_the_exact_key_misses_the_nearest_scope_votes() {
    // Stored: three contexts that end in token 3 ("x") inside a call in a
    // fn body, each followed by 5 (")"); and, inside a match block in an
    // impl, six followed by 9 ("y") and one by 1 ("{"). A flat vote of these
    // ten would take 9 (6 of 10).
    let s = scoped(&[
        &[0, 1, 9, 4, 3, 5, 6, 9, 4, 3, 5, 6, 9, 4, 3, 5, 6, 2],
        &[8, 1, 7, 3, 1, 3, 9, 3, 9, 3, 9, 3, 9, 3, 9, 3, 9, 2, 2],
    ]);
    // Asked inside a call in a fn body, with no three-token match stored
    // (fn f() { x ; x( x): the contexts nearest by scope carry the vote.
    let ctx = [0, 1, 3, 6, 3, 4, 3];
    assert!(s.candidates(&ctx, None).is_empty());
    assert_eq!(s.read(&ctx, Rule::Freq, None), Verdict::Miss);
    match s.read(&ctx, Rule::Scope, None) {
        Verdict::Recall { tokens, .. } => assert_eq!(tokens[0], 5),
        v => panic!("scope fallback gave {v:?}"),
    }
    // Asked inside a match block in an impl (impl T { match y { x): 9.
    let ctx = [8, 1, 7, 9, 1, 3];
    assert!(s.candidates(&ctx, None).is_empty());
    match s.read(&ctx, Rule::Scope, None) {
        Verdict::Recall { tokens, .. } => assert_eq!(tokens[0], 9),
        v => panic!("scope fallback gave {v:?}"),
    }
    // A last token never stored (id 10, outside the table too): a miss.
    assert_eq!(s.read(&[0, 1, 10], Rule::Scope, None), Verdict::Miss);
    // Excluding the only stream that holds token 3: a miss too.
    let one = scoped(&[&[0, 1, 9, 4, 3, 5, 6, 2]]);
    assert_eq!(
        one.read(&[0, 1, 3, 6, 3, 4, 3], Rule::Scope, Some(0)),
        Verdict::Miss
    );
    assert!(matches!(
        one.read(&[0, 1, 3, 6, 3, 4, 3], Rule::Scope, None),
        Verdict::Recall { .. }
    ));
    // On a store without a byte table, scope reads as freq.
    let plain = store(&[&[0, 1, 9, 4, 3, 5, 6, 2]]);
    assert_eq!(
        plain.read(&[0, 1, 3, 6, 3, 4, 3], Rule::Scope, None),
        plain.read(&[0, 1, 3, 6, 3, 4, 3], Rule::Freq, None)
    );
    assert_eq!(SCOPE_VOTERS, 16);
}

#[test]
fn a_kept_cursor_reads_as_a_fresh_one_and_restarts_when_the_context_does_not_extend() {
    let s = scoped(&[
        &[0, 1, 3, 4, 3, 5, 6, 2],
        &[8, 1, 7, 3, 1, 3, 9, 2, 2],
        &[0, 1, 9, 4, 3, 5, 6, 3, 6, 2],
    ]);
    let ctx: Vec<u32> = vec![8, 1, 0, 1, 3, 6, 3, 4, 3, 5, 6, 7, 3, 1, 3, 9, 2, 2, 3];
    let mut cur = s.scope_cursor();
    for p in 1..=ctx.len() {
        cur.advance(&s, &ctx[..p]);
        assert_eq!(cur.fed(), p);
        assert_eq!(
            s.read_scoped(&ctx[..p], &cur, None),
            s.read(&ctx[..p], Rule::Scope, None),
            "at {p}"
        );
    }
    // A context that does not extend the one fed: the cursor restarts.
    let other: Vec<u32> = vec![0, 1, 7, 3, 1, 3];
    cur.advance(&s, &other);
    assert_eq!(cur.fed(), other.len());
    assert_eq!(
        s.read_scoped(&other, &cur, None),
        s.read(&other, Rule::Scope, None)
    );
}

/// Audit of 2026-12-19: the cursor once compared only the length and the last
/// fed token, so a context that differed earlier kept the old tracker state
/// and addressed another scope than a fresh read.
#[test]
fn a_context_that_differs_before_its_last_fed_token_restarts_the_cursor() {
    let s = scoped(&[&[0, 1, 3, 4, 3, 5, 6, 2]]);
    // Same length, same last token, another scope before it: `(` against `y`.
    let first: Vec<u32> = vec![4, 3];
    let second: Vec<u32> = vec![9, 3];
    let mut kept = s.scope_cursor();
    kept.advance(&s, &first);
    kept.advance(&s, &second);
    let mut fresh = s.scope_cursor();
    fresh.advance(&s, &second);
    assert_eq!(format!("{kept:?}"), format!("{fresh:?}"));
    // And a longer context that keeps the old last token in place.
    let longer: Vec<u32> = vec![9, 3, 6];
    let mut kept = s.scope_cursor();
    kept.advance(&s, &first);
    kept.advance(&s, &longer);
    let mut fresh = s.scope_cursor();
    fresh.advance(&s, &longer);
    assert_eq!(format!("{kept:?}"), format!("{fresh:?}"));
}

#[test]
fn a_stream_id_outside_the_byte_table_is_refused_by_number() {
    let e = Store::build_with_pieces(CARD_PARAMS, &[vec![1, 2, 99, 3]], pieces()).unwrap_err();
    assert!(e.to_string().contains("token id 99"), "{e}");
}

/// Packet CIRC-3: a named store carries one name per stream (the atom each
/// stream was read from); the names round-trip and are bound into the
/// digest; a read that recalls names the stream it recalled from, and that
/// name is bound into the read's receipt; a wrong count of names is refused.
#[test]
fn a_named_store_names_the_atom_each_recalled_draft_came_from() {
    let streams: Vec<Vec<u32>> = vec![vec![7, 3, 1, 9, 2], vec![8, 4, 3, 5, 6]];
    let names = vec![[0xa1u8; 32], [0xb2u8; 32]];
    let named = Store::build_named(CARD_PARAMS, &streams, pieces(), names.clone()).unwrap();
    let unnamed = Store::build_with_pieces(CARD_PARAMS, &streams, pieces()).unwrap();
    assert_ne!(named.digest(), unnamed.digest());
    assert_eq!(unnamed.names(), None);
    let back = Store::decode(&named.encode()).unwrap();
    assert_eq!(back.digest(), named.digest());
    assert_eq!(back.names(), Some(names.as_slice()));
    let other = Store::build_named(
        CARD_PARAMS,
        &streams,
        pieces(),
        vec![[0xa1; 32], [0xb3; 32]],
    )
    .unwrap();
    assert_ne!(other.digest(), named.digest());

    // The second stream holds 4 3 5 6: the context 8 4 3 recalls 5 6 from it.
    let ctx = [8, 4, 3];
    let v = named.read(&ctx, Rule::Recent, None);
    let Verdict::Recall { tokens, from } = &v else {
        panic!("no recall: {v:?}");
    };
    assert_eq!(tokens, &[5, 6]);
    assert_eq!(named.name_of(*from), Some(names[1]));
    assert_eq!(unnamed.name_of(*from), None);
    // The receipt binds the name: recomputed by hand, with the name last.
    let mut c = Chain::default();
    let got = c.record(&named, Rule::Recent, &ctx, &v);
    let by_hand = |name: Option<[u8; 32]>| {
        let mut h = Sha256::new();
        h.update(b"om-torus-recall-store 1");
        h.update([0u8; 32]);
        h.update(0u64.to_le_bytes());
        h.update(named.digest());
        h.update([Rule::Recent.tag(), v.tag()]);
        h.update((ctx.len() as u64).to_le_bytes());
        for t in ctx {
            h.update(t.to_le_bytes());
        }
        h.update(from.to_le_bytes());
        h.update((tokens.len() as u32).to_le_bytes());
        for t in tokens {
            h.update(t.to_le_bytes());
        }
        if let Some(n) = name {
            h.update(n);
        }
        let d: [u8; 32] = h.finalize().into();
        d
    };
    assert_eq!(got, by_hand(Some(names[1])));
    assert_ne!(got, by_hand(None));

    let e = Store::build_named(CARD_PARAMS, &streams, pieces(), vec![[1; 32]]).unwrap_err();
    assert!(
        matches!(e, Refuse::Input(ref m) if m.contains("1 names for 2 streams")),
        "{e:?}"
    );
    // A decoded file whose name list is cut short is refused.
    let mut bytes = named.encode();
    bytes.truncate(bytes.len() - 1);
    assert!(Store::decode(&bytes).is_err());
}

#[test]
fn what_stands_behind_an_offer_is_the_longest_matches_and_their_votes() {
    // "1 2 3" occurs four times; twice after a 9, as the context has it.
    let streams = vec![
        vec![9, 1, 2, 3, 4, 5],
        vec![9, 1, 2, 3, 4, 6],
        vec![8, 1, 2, 3, 7],
        vec![7, 1, 2, 3, 7],
    ];
    let s = Store::build(CARD_PARAMS, &streams).unwrap();
    let behind = |ctx: &[u32], exclude| {
        let (verdict, behind) = s.read_freq(ctx, exclude);
        assert_eq!(verdict, s.read(ctx, Rule::Freq, exclude));
        assert_eq!(behind.is_some(), matches!(verdict, Verdict::Recall { .. }));
        behind.map(|b| (b.longest, b.voters, b.agree))
    };
    assert_eq!(behind(&[9, 1, 2, 3], None), Some((4, 2, 2)));
    assert_eq!(behind(&[9, 1, 2, 3], Some(1)), Some((4, 1, 1)));
    // No nine before: all four are as long, and split.
    assert_eq!(behind(&[5, 1, 2, 3], None), Some((3, 4, 2)));
    assert_eq!(behind(&[5, 5, 5], None), None);
}
