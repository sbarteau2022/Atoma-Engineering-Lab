//! Tests of the toroidal recall store (`src/recall_store.rs`).
//! Provenance: written in this repository, 2026-12-19, packet TORUS-RECALL.

use om_torus::recall_store::{
    address, Chain, Params, Refuse, Rule, Store, Verdict, CARD_PARAMS, MAX_DRAFT,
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
    let mut v2 = bytes.clone();
    v2[8] = 2;
    assert_eq!(
        Store::decode(&v2).unwrap_err(),
        Refuse::Format("version 2".into())
    );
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
