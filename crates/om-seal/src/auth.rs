//! The seal's signature list (packet SEAL, signatures): who vouches for a
//! seal body, by the algorithm numbers of ONE_MIND.md §8.4.48.1 (the
//! security packet's study of the Atlas paper's cryptography, 2026-12-24).
//!
//! Provenance: written in this repository, 2026-12-24. The primitives are
//! aws-lc-rs 1.20.0 (`signature`, `hmac`, `rand`), the version already in
//! the lock. No source file is carried.
//!
//! | `alg` | Algorithm | signature bytes | `key_id` |
//! |---|---|---|---|
//! | 1 | ECDSA P-256 with SHA-256, fixed form | 64 | SHA-256 of the public key |
//! | 2 | Ed25519 | 64 | SHA-256 of the public key |
//! | 3 | ML-DSA-65 (FIPS 204) | 3,309 | SHA-256 of the public key |
//! | 4 | ECDSA P-384 with SHA-384, fixed form | 96 | SHA-256 of the public key |
//! | 16 | HMAC-SHA-256 | 32 | SHA-256 of a name for the key, never of the key |
//!
//! 0 is no algorithm and is refused; so is every number not in the table.
//! The public key bytes are the library's own encoding: the uncompressed
//! point for ECDSA, the 32 raw bytes for Ed25519, the raw 1,952 bytes for
//! ML-DSA-65. Each entry signs [`message`], SHA-256 of
//! `"om-seal-auth-v1" 0x00 alg:u16le key_id body_digest`, so a signature
//! cannot be moved to another algorithm, key or body.
//!
//! A requirement of two algorithms is two entries that must both hold
//! ([`crate::Requirement::All`]); there is no composite number. Every entry
//! present is checked, none is skipped: an entry by a key the caller does not
//! trust is refused, not ignored.
//!
//! Keys. A private key is a PKCS#8 document (an HMAC key, 32 bytes or more of
//! secret) read from a file the signer names; it is never written into a run
//! folder or read from the environment (§8.4.48.1: a signing key lives in
//! another process). [`keygen`] makes one for a test or for an operator who
//! has none.
//!
//! Stated limits. This is the default build of aws-lc (`aws-lc-sys`), not a
//! validated module: no FIPS claim is made, and none could be for Ed25519 or
//! ML-DSA-65 here. HMAC proves only that a holder of the shared key wrote the
//! entry; it says nothing a holder of that key could not forge.

use aws_lc_rs::rand::SecureRandom;
use aws_lc_rs::signature::{
    EcdsaKeyPair, Ed25519KeyPair, KeyPair, PqdsaKeyPair, UnparsedPublicKey,
    ECDSA_P256_SHA256_FIXED, ECDSA_P256_SHA256_FIXED_SIGNING, ECDSA_P384_SHA384_FIXED,
    ECDSA_P384_SHA384_FIXED_SIGNING, ED25519, ML_DSA_65, ML_DSA_65_SIGNING,
};
use om_ir::digest::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};

use crate::AuthEntry;

pub const ALG_ECDSA_P256_SHA256: u16 = 1;
pub const ALG_ED25519: u16 = 2;
pub const ALG_ML_DSA_65: u16 = 3;
pub const ALG_ECDSA_P384_SHA384: u16 = 4;
pub const ALG_HMAC_SHA256: u16 = 16;

const MESSAGE_DOMAIN: &[u8] = b"om-seal-auth-v1";
/// The fewest bytes of an HMAC key: the hash's output (RFC 2104 section 3).
pub const HMAC_MIN_KEY: usize = 32;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("seal.auth: {what} ({detail})"))
}

/// The signature length of a known algorithm; `None` for any other number.
pub fn signature_len(alg: u16) -> Option<usize> {
    match alg {
        ALG_ECDSA_P256_SHA256 | ALG_ED25519 => Some(64),
        ALG_ML_DSA_65 => Some(3309),
        ALG_ECDSA_P384_SHA384 => Some(96),
        ALG_HMAC_SHA256 => Some(32),
        _ => None,
    }
}

/// The algorithm's name as §8.4.48.1 gives it.
pub fn alg_name(alg: u16) -> &'static str {
    match alg {
        ALG_ECDSA_P256_SHA256 => "ECDSA P-256 SHA-256",
        ALG_ED25519 => "Ed25519",
        ALG_ML_DSA_65 => "ML-DSA-65",
        ALG_ECDSA_P384_SHA384 => "ECDSA P-384 SHA-384",
        ALG_HMAC_SHA256 => "HMAC-SHA-256",
        _ => "unknown",
    }
}

fn known(alg: u16) -> Result<usize, OmError> {
    signature_len(alg).ok_or_else(|| {
        refuse(
            "an algorithm number that is not in §8.4.48.1's table; none is skipped",
            format!("alg={alg}"),
        )
    })
}

fn sha256(parts: &[&[u8]]) -> [u8; 32] {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p);
    }
    h.finalize().into()
}

/// What an entry signs: SHA-256(`"om-seal-auth-v1"` 0x00 alg:u16le key_id
/// body_digest).
pub fn message(alg: u16, key_id: &[u8; 32], body: Digest32) -> [u8; 32] {
    sha256(&[MESSAGE_DOMAIN, &[0], &alg.to_le_bytes(), key_id, &body.0])
}

/// The `key_id` of a public key: SHA-256 of its bytes.
pub fn public_key_id(public: &[u8]) -> [u8; 32] {
    sha256(&[public])
}

/// The `key_id` of an HMAC key: SHA-256 of its name. Refuses an empty name.
pub fn hmac_key_id(name: &str) -> Result<[u8; 32], OmError> {
    if name.is_empty() {
        return Err(refuse(
            "an HMAC key needs a name; its id is the name's digest",
            "name=\"\"",
        ));
    }
    Ok(sha256(&[name.as_bytes()]))
}

/// A key a verifier trusts: a public key, or an HMAC key with its name.
#[derive(Clone, PartialEq, Eq)]
pub struct TrustedKey {
    pub alg: u16,
    pub key_id: [u8; 32],
    key: Vec<u8>,
}

impl std::fmt::Debug for TrustedKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // An HMAC key is a secret: its bytes are never printed.
        write!(
            f,
            "TrustedKey(alg={} {}, key_id={})",
            self.alg,
            alg_name(self.alg),
            om_ir::digest::hex(&self.key_id)
        )
    }
}

impl TrustedKey {
    /// A public key of a signature algorithm (1 to 4). Refuses HMAC (use
    /// [`TrustedKey::hmac`]), an unknown number and a key the algorithm
    /// cannot parse.
    pub fn public(alg: u16, public: &[u8]) -> Result<TrustedKey, OmError> {
        known(alg)?;
        if alg == ALG_HMAC_SHA256 {
            return Err(refuse(
                "an HMAC key is a shared secret, trusted by name with its bytes",
                "alg=16",
            ));
        }
        // A key that does not parse is refused here, not at the first check.
        let parsed = match alg {
            ALG_ECDSA_P256_SHA256 => UnparsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, public)
                .parse()
                .is_ok(),
            ALG_ECDSA_P384_SHA384 => UnparsedPublicKey::new(&ECDSA_P384_SHA384_FIXED, public)
                .parse()
                .is_ok(),
            ALG_ED25519 => UnparsedPublicKey::new(&ED25519, public).parse().is_ok(),
            _ => UnparsedPublicKey::new(&ML_DSA_65, public).parse().is_ok(),
        };
        if !parsed {
            return Err(refuse(
                "the public key does not parse for its algorithm",
                format!("alg={alg} {}, bytes={}", alg_name(alg), public.len()),
            ));
        }
        Ok(TrustedKey {
            alg,
            key_id: public_key_id(public),
            key: public.to_vec(),
        })
    }

    /// An HMAC-SHA-256 key and its name. Refuses a key shorter than
    /// [`HMAC_MIN_KEY`] and an empty name.
    pub fn hmac(name: &str, secret: &[u8]) -> Result<TrustedKey, OmError> {
        check_hmac_len(secret)?;
        Ok(TrustedKey {
            alg: ALG_HMAC_SHA256,
            key_id: hmac_key_id(name)?,
            key: secret.to_vec(),
        })
    }
}

fn check_hmac_len(secret: &[u8]) -> Result<(), OmError> {
    if secret.len() < HMAC_MIN_KEY {
        return Err(refuse(
            "an HMAC key shorter than the hash's output",
            format!("bytes={}, fewest={HMAC_MIN_KEY}", secret.len()),
        ));
    }
    Ok(())
}

enum Inner {
    Ecdsa(EcdsaKeyPair),
    Ed25519(Ed25519KeyPair),
    MlDsa(PqdsaKeyPair),
    Hmac(aws_lc_rs::hmac::Key),
}

/// A private key loaded to sign: its algorithm, its `key_id` and the key.
pub struct Signer {
    pub alg: u16,
    pub key_id: [u8; 32],
    inner: Inner,
}

impl std::fmt::Debug for Signer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Signer(alg={} {}, key_id={})",
            self.alg,
            alg_name(self.alg),
            om_ir::digest::hex(&self.key_id)
        )
    }
}

impl Signer {
    /// Loads a private key: a PKCS#8 document for algorithms 1 to 4, the
    /// secret bytes for 16 (with `name`, which only 16 takes). Refuses an
    /// unknown number, a document that is not a key of that algorithm, a
    /// short HMAC key, and a name given or missing where it does not belong.
    pub fn load(alg: u16, private: &[u8], name: Option<&str>) -> Result<Signer, OmError> {
        known(alg)?;
        let rejected = |e: aws_lc_rs::error::KeyRejected| {
            refuse(
                "the private key is not a PKCS#8 key of its algorithm",
                format!("alg={alg} {}, why={e}", alg_name(alg)),
            )
        };
        if alg != ALG_HMAC_SHA256 && name.is_some() {
            return Err(refuse(
                "a key name is for HMAC only; a public key's id is its digest",
                format!("alg={alg}"),
            ));
        }
        let (inner, public): (Inner, Vec<u8>) = match alg {
            ALG_ECDSA_P256_SHA256 => {
                let k = EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, private)
                    .map_err(rejected)?;
                let p = k.public_key().as_ref().to_vec();
                (Inner::Ecdsa(k), p)
            }
            ALG_ECDSA_P384_SHA384 => {
                let k = EcdsaKeyPair::from_pkcs8(&ECDSA_P384_SHA384_FIXED_SIGNING, private)
                    .map_err(rejected)?;
                let p = k.public_key().as_ref().to_vec();
                (Inner::Ecdsa(k), p)
            }
            ALG_ED25519 => {
                let k = Ed25519KeyPair::from_pkcs8(private).map_err(rejected)?;
                let p = k.public_key().as_ref().to_vec();
                (Inner::Ed25519(k), p)
            }
            ALG_ML_DSA_65 => {
                let k = PqdsaKeyPair::from_pkcs8(&ML_DSA_65_SIGNING, private).map_err(rejected)?;
                let p = k.public_key().as_ref().to_vec();
                (Inner::MlDsa(k), p)
            }
            _ => {
                let name = name.ok_or_else(|| {
                    refuse(
                        "an HMAC key needs a name; its id is the name's digest",
                        "name=none",
                    )
                })?;
                check_hmac_len(private)?;
                let key_id = hmac_key_id(name)?;
                return Ok(Signer {
                    alg,
                    key_id,
                    inner: Inner::Hmac(aws_lc_rs::hmac::Key::new(
                        aws_lc_rs::hmac::HMAC_SHA256,
                        private,
                    )),
                });
            }
        };
        Ok(Signer {
            alg,
            key_id: public_key_id(&public),
            inner,
        })
    }

    /// The entry that signs `body`.
    pub fn sign(&self, body: Digest32) -> Result<AuthEntry, OmError> {
        let m = message(self.alg, &self.key_id, body);
        let failed = |_| refuse("the library could not sign", format!("alg={}", self.alg));
        let bytes = match &self.inner {
            Inner::Ecdsa(k) => k
                .sign(&aws_lc_rs::rand::SystemRandom::new(), &m)
                .map_err(failed)?
                .as_ref()
                .to_vec(),
            Inner::Ed25519(k) => k.sign(&m).as_ref().to_vec(),
            Inner::MlDsa(k) => {
                let mut sig = vec![0u8; 3309];
                let n = k.sign(&m, &mut sig).map_err(failed)?;
                sig.truncate(n);
                sig
            }
            Inner::Hmac(k) => aws_lc_rs::hmac::sign(k, &m).as_ref().to_vec(),
        };
        let want = known(self.alg)?;
        if bytes.len() != want {
            return Err(refuse(
                "the library's signature is not the table's length",
                format!("alg={}, bytes={}, table={want}", self.alg, bytes.len()),
            ));
        }
        Ok(AuthEntry {
            alg: self.alg,
            key_id: self.key_id,
            bytes,
        })
    }
}

/// A new private key of `alg`, and what a verifier trusts it by: the public
/// key's bytes for 1 to 4, nothing for HMAC (the secret itself is shared).
pub fn keygen(alg: u16) -> Result<(Vec<u8>, Vec<u8>), OmError> {
    known(alg)?;
    let failed = |_| refuse("the library could not make a key", format!("alg={alg}"));
    let rng = aws_lc_rs::rand::SystemRandom::new();
    let private = match alg {
        ALG_ECDSA_P256_SHA256 => {
            EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, &rng)
                .map_err(failed)?
                .as_ref()
                .to_vec()
        }
        ALG_ECDSA_P384_SHA384 => {
            EcdsaKeyPair::generate_pkcs8(&ECDSA_P384_SHA384_FIXED_SIGNING, &rng)
                .map_err(failed)?
                .as_ref()
                .to_vec()
        }
        ALG_ED25519 => Ed25519KeyPair::generate_pkcs8(&rng)
            .map_err(failed)?
            .as_ref()
            .to_vec(),
        ALG_ML_DSA_65 => PqdsaKeyPair::generate(&ML_DSA_65_SIGNING)
            .map_err(failed)?
            .to_pkcs8v1()
            .map_err(failed)?
            .as_ref()
            .to_vec(),
        _ => {
            let mut k = vec![0u8; HMAC_MIN_KEY];
            rng.fill(&mut k).map_err(failed)?;
            return Ok((k, Vec::new()));
        }
    };
    let public = match alg {
        ALG_ECDSA_P256_SHA256 => {
            EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, &private)
                .map(|k| k.public_key().as_ref().to_vec())
        }
        ALG_ECDSA_P384_SHA384 => {
            EcdsaKeyPair::from_pkcs8(&ECDSA_P384_SHA384_FIXED_SIGNING, &private)
                .map(|k| k.public_key().as_ref().to_vec())
        }
        ALG_ED25519 => {
            Ed25519KeyPair::from_pkcs8(&private).map(|k| k.public_key().as_ref().to_vec())
        }
        _ => PqdsaKeyPair::from_pkcs8(&ML_DSA_65_SIGNING, &private)
            .map(|k| k.public_key().as_ref().to_vec()),
    }
    .map_err(|e| {
        refuse(
            "a key just made does not load",
            format!("alg={alg}, why={e}"),
        )
    })?;
    Ok((private, public))
}

/// Checks one entry over `body` against the keys the caller trusts. Refuses
/// an unknown number, a length that is not the table's, a key the caller
/// does not trust (by algorithm and id), and a signature that does not hold.
pub fn check(entry: &AuthEntry, body: Digest32, trusted: &[TrustedKey]) -> Result<(), OmError> {
    let want = known(entry.alg)?;
    let id = om_ir::digest::hex(&entry.key_id);
    if entry.bytes.len() != want {
        return Err(refuse(
            "a signature of another length than its algorithm's",
            format!(
                "alg={} {}, bytes={}, table={want}",
                entry.alg,
                alg_name(entry.alg),
                entry.bytes.len()
            ),
        ));
    }
    let key = trusted
        .iter()
        .find(|k| k.alg == entry.alg && k.key_id == entry.key_id)
        .ok_or_else(|| {
            refuse(
                "a signature by a key the caller does not trust; none is skipped",
                format!("alg={} {}, key_id={id}", entry.alg, alg_name(entry.alg)),
            )
        })?;
    let m = message(entry.alg, &entry.key_id, body);
    let held = match entry.alg {
        ALG_ECDSA_P256_SHA256 => UnparsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, &key.key)
            .verify(&m, &entry.bytes)
            .is_ok(),
        ALG_ECDSA_P384_SHA384 => UnparsedPublicKey::new(&ECDSA_P384_SHA384_FIXED, &key.key)
            .verify(&m, &entry.bytes)
            .is_ok(),
        ALG_ED25519 => UnparsedPublicKey::new(&ED25519, &key.key)
            .verify(&m, &entry.bytes)
            .is_ok(),
        ALG_ML_DSA_65 => UnparsedPublicKey::new(&ML_DSA_65, &key.key)
            .verify(&m, &entry.bytes)
            .is_ok(),
        _ => aws_lc_rs::hmac::verify(
            &aws_lc_rs::hmac::Key::new(aws_lc_rs::hmac::HMAC_SHA256, &key.key),
            &m,
            &entry.bytes,
        )
        .is_ok(),
    };
    if !held {
        return Err(refuse(
            "a signature that does not hold over this seal's body",
            format!("alg={} {}, key_id={id}", entry.alg, alg_name(entry.alg)),
        ));
    }
    Ok(())
}
