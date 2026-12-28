//! The seal's signature list (packet SEAL, signatures), entry by entry: each
//! algorithm of ONE_MIND.md §8.4.48.1 signs and checks with a key made here,
//! at the table's length, and every edit or mismatch is refused by name.
//! The whole seal with its two sides is in `tests/seal.rs`.
//!
//! Provenance: written in this repository (packet SEAL, 2026-12-24).

use super::*;

const SIGNATURE_ALGS: [u16; 4] = [
    ALG_ECDSA_P256_SHA256,
    ALG_ED25519,
    ALG_ML_DSA_65,
    ALG_ECDSA_P384_SHA384,
];

fn body(n: u8) -> Digest32 {
    Digest32([n; 32])
}

fn refused<T: std::fmt::Debug>(r: Result<T, om_ir::OmError>) -> String {
    r.expect_err("refused").to_string()
}

#[test]
fn each_algorithm_signs_at_the_tables_length_and_its_signature_holds_only_where_it_was_made() {
    assert_eq!(
        [1, 2, 3, 4, 16].map(|a| algorithm(a).ok().map(|x| x.signature_len)),
        [Some(64), Some(64), Some(3309), Some(96), Some(32)]
    );
    for alg in SIGNATURE_ALGS {
        let (private, public) = keygen(alg).unwrap();
        let signer = Signer::load(alg, &private, None).unwrap();
        let trusted = TrustedKey::public(alg, &public).unwrap();
        assert_eq!(signer.key_id, trusted.key_id, "alg {alg}");
        let e = signer.sign(body(1)).unwrap();
        assert_eq!((e.alg, e.key_id), (alg, signer.key_id));
        assert_eq!(
            Some(e.bytes.len()),
            algorithm(alg).ok().map(|x| x.signature_len),
            "alg {alg}"
        );
        check(&e, body(1), std::slice::from_ref(&trusted)).unwrap();

        // Another body, a flipped byte, another key of the same algorithm.
        let m = refused(check(&e, body(2), std::slice::from_ref(&trusted)));
        assert!(m.contains("does not hold"), "alg {alg}: {m}");
        let mut flipped = e.clone();
        flipped.bytes[7] ^= 1;
        let m = refused(check(&flipped, body(1), std::slice::from_ref(&trusted)));
        assert!(m.contains("does not hold"), "alg {alg}: {m}");
        let (_, other) = keygen(alg).unwrap();
        let other = TrustedKey::public(alg, &other).unwrap();
        let m = refused(check(&e, body(1), &[other]));
        assert!(m.contains("does not trust"), "alg {alg}: {m}");
        // The entry moved to another algorithm number is not trusted there,
        // and its length is checked before any key.
        let mut moved = e.clone();
        moved.alg = if alg == ALG_ED25519 {
            ALG_ECDSA_P256_SHA256
        } else {
            ALG_ED25519
        };
        let m = refused(check(&moved, body(1), std::slice::from_ref(&trusted)));
        assert!(
            m.contains("does not trust") || m.contains("another length"),
            "alg {alg}: {m}"
        );
        // A cut signature.
        let mut cut = e.clone();
        cut.bytes.pop();
        let m = refused(check(&cut, body(1), std::slice::from_ref(&trusted)));
        assert!(m.contains("another length"), "alg {alg}: {m}");
    }
}

#[test]
fn ecdsa_signs_afresh_each_time_and_both_hold() {
    let (private, public) = keygen(ALG_ECDSA_P384_SHA384).unwrap();
    let s = Signer::load(ALG_ECDSA_P384_SHA384, &private, None).unwrap();
    let t = [TrustedKey::public(ALG_ECDSA_P384_SHA384, &public).unwrap()];
    let (a, b) = (s.sign(body(3)).unwrap(), s.sign(body(3)).unwrap());
    assert_ne!(a.bytes, b.bytes, "ECDSA draws a fresh nonce");
    check(&a, body(3), &t).unwrap();
    check(&b, body(3), &t).unwrap();
}

#[test]
fn an_hmac_entry_is_keyed_by_a_name_and_never_by_its_secret() {
    let (secret, public) = keygen(ALG_HMAC_SHA256).unwrap();
    assert!(public.is_empty());
    assert_eq!(secret.len(), 32);
    let s = Signer::load(ALG_HMAC_SHA256, &secret, Some("client-a")).unwrap();
    let t = TrustedKey::hmac("client-a", &secret).unwrap();
    assert_eq!(s.key_id, t.key_id);
    let e = s.sign(body(4)).unwrap();
    assert_eq!(e.bytes.len(), 32);
    // Deterministic: the same key, name and body give the same entry.
    assert_eq!(e, s.sign(body(4)).unwrap());
    check(&e, body(4), std::slice::from_ref(&t)).unwrap();
    let m = refused(check(
        &e,
        body(4),
        &[TrustedKey::hmac("client-b", &secret).unwrap()],
    ));
    assert!(m.contains("does not trust"), "{m}");
    let mut other = secret.clone();
    other[0] ^= 1;
    let m = refused(check(
        &e,
        body(4),
        &[TrustedKey::hmac("client-a", &other).unwrap()],
    ));
    assert!(m.contains("does not hold"), "{m}");
    // The secret is never printed.
    assert!(!format!("{t:?}").contains(&hex(&secret)));
    // A short secret, a missing or empty name, a name on a public key.
    let m = refused(Signer::load(ALG_HMAC_SHA256, &secret[..31], Some("a")));
    assert!(m.contains("shorter than the hash's output"), "{m}");
    let m = refused(Signer::load(ALG_HMAC_SHA256, &secret, None));
    assert!(m.contains("needs a name"), "{m}");
    let m = refused(TrustedKey::hmac("", &secret));
    assert!(m.contains("needs a name"), "{m}");
    let (ed, _) = keygen(ALG_ED25519).unwrap();
    let m = refused(Signer::load(ALG_ED25519, &ed, Some("a")));
    assert!(m.contains("for HMAC only"), "{m}");
    let m = refused(TrustedKey::public(ALG_HMAC_SHA256, &secret));
    assert!(m.contains("shared secret"), "{m}");
}

#[test]
fn numbers_outside_the_table_and_keys_of_another_algorithm_are_refused() {
    for alg in [0u16, 5, 7, 15, 17, u16::MAX] {
        let m = refused(keygen(alg));
        assert!(m.contains("not in §8.4.48.1's table"), "{alg}: {m}");
        let m = refused(TrustedKey::public(alg, &[1; 32]));
        assert!(m.contains("not in §8.4.48.1's table"), "{alg}: {m}");
        let e = AuthEntry {
            alg,
            key_id: [0; 32],
            bytes: vec![0; 64],
        };
        let m = refused(check(&e, body(1), &[]));
        assert!(m.contains("not in §8.4.48.1's table"), "{alg}: {m}");
    }
    // A PKCS#8 key loaded as another algorithm.
    let (ed, ed_pub) = keygen(ALG_ED25519).unwrap();
    let (p256, p256_pub) = keygen(ALG_ECDSA_P256_SHA256).unwrap();
    for (alg, doc) in [
        (ALG_ECDSA_P256_SHA256, &ed),
        (ALG_ECDSA_P384_SHA384, &p256),
        (ALG_ML_DSA_65, &ed),
        (ALG_ED25519, &p256),
    ] {
        let m = refused(Signer::load(alg, doc, None));
        assert!(
            m.contains("not a PKCS#8 key of its algorithm"),
            "{alg}: {m}"
        );
    }
    // A public key of another algorithm.
    let m = refused(TrustedKey::public(ALG_ECDSA_P256_SHA256, &ed_pub));
    assert!(m.contains("does not parse"), "{m}");
    let m = refused(TrustedKey::public(ALG_ML_DSA_65, &p256_pub));
    assert!(m.contains("does not parse"), "{m}");
}

#[test]
fn the_message_binds_the_algorithm_the_key_and_the_body() {
    let m = message(2, &[1; 32], body(1));
    assert_ne!(m, message(3, &[1; 32], body(1)));
    assert_ne!(m, message(2, &[2; 32], body(1)));
    assert_ne!(m, message(2, &[1; 32], body(2)));
    // SHA-256("om-seal-auth-v1" 0x00 alg:u16le key_id body), recomputed.
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"om-seal-auth-v1");
    h.update([0u8]);
    h.update(2u16.to_le_bytes());
    h.update([1u8; 32]);
    h.update([1u8; 32]);
    assert_eq!(m, <[u8; 32]>::from(h.finalize()));
}

#[test]
fn a_key_is_shown_by_number_name_and_id_and_a_secret_is_overwritten() {
    let names = [1, 2, 3, 4, 16].map(|a| alg_name(a).unwrap());
    let table = [
        "ECDSA P-256 SHA-256",
        "Ed25519",
        "ML-DSA-65",
        "ECDSA P-384 SHA-384",
        "HMAC-SHA-256",
    ];
    assert_eq!(names, table);

    let mut secret = [0x5a; 40];
    let trusted = TrustedKey::hmac("team", &secret).unwrap();
    let signer = Signer::load(ALG_HMAC_SHA256, &secret, Some("team")).unwrap();
    let id = hex(&trusted.key_id);
    for (shown, what) in [
        (format!("{trusted:?}"), "TrustedKey"),
        (format!("{signer:?}"), "Signer"),
    ] {
        assert_eq!(shown, format!("{what}(alg=16 HMAC-SHA-256, key_id={id})"));
    }
    wipe(&mut secret);
    assert_eq!(secret, [0; 40]);
}
