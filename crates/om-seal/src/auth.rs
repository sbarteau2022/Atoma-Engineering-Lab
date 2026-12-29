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
    EcdsaKeyPair, EcdsaSigningAlgorithm, Ed25519KeyPair, KeyPair, PqdsaKeyPair, UnparsedPublicKey,
    VerificationAlgorithm, ECDSA_P256_SHA256_FIXED, ECDSA_P256_SHA256_FIXED_SIGNING,
    ECDSA_P384_SHA384_FIXED, ECDSA_P384_SHA384_FIXED_SIGNING, ED25519, ML_DSA_65,
    ML_DSA_65_SIGNING,
};
use om_ir::digest::{hex, Digest32};
use om_ir::OmError;

use crate::{sha, AuthEntry};

pub const ALG_ECDSA_P256_SHA256: u16 = 1;
pub const ALG_ED25519: u16 = 2;
pub const ALG_ML_DSA_65: u16 = 3;
pub const ALG_ECDSA_P384_SHA384: u16 = 4;
pub const ALG_HMAC_SHA256: u16 = 16;

const MESSAGE_DOMAIN: &[u8] = b"om-seal-auth-v1";
/// The fewest bytes of an HMAC key: the hash's output (RFC 2104 section 3).
const HMAC_MIN_KEY: usize = 32;

fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("seal.auth: {what} ({detail})"))
}

/// What an algorithm number is made of.
enum Primitive {
    Ecdsa(
        &'static dyn VerificationAlgorithm,
        &'static EcdsaSigningAlgorithm,
    ),
    Ed25519,
    MlDsa65,
    Hmac,
}

impl Primitive {
    /// What checks a public key's signature; `None` for HMAC.
    fn verification(&self) -> Option<&'static dyn VerificationAlgorithm> {
        match self {
            Primitive::Ecdsa(v, _) => Some(*v),
            Primitive::Ed25519 => Some(&ED25519),
            Primitive::MlDsa65 => Some(&ML_DSA_65),
            Primitive::Hmac => None,
        }
    }
}

struct Algorithm {
    number: u16,
    /// As §8.4.48.1 gives it.
    name: &'static str,
    signature_len: usize,
    primitive: Primitive,
}

/// The table of §8.4.48.1: a number that is not here is no algorithm.
static ALGORITHMS: [Algorithm; 5] = [
    Algorithm {
        number: ALG_ECDSA_P256_SHA256,
        name: "ECDSA P-256 SHA-256",
        signature_len: 64,
        primitive: Primitive::Ecdsa(&ECDSA_P256_SHA256_FIXED, &ECDSA_P256_SHA256_FIXED_SIGNING),
    },
    Algorithm {
        number: ALG_ED25519,
        name: "Ed25519",
        signature_len: 64,
        primitive: Primitive::Ed25519,
    },
    Algorithm {
        number: ALG_ML_DSA_65,
        name: "ML-DSA-65",
        signature_len: 3309,
        primitive: Primitive::MlDsa65,
    },
    Algorithm {
        number: ALG_ECDSA_P384_SHA384,
        name: "ECDSA P-384 SHA-384",
        signature_len: 96,
        primitive: Primitive::Ecdsa(&ECDSA_P384_SHA384_FIXED, &ECDSA_P384_SHA384_FIXED_SIGNING),
    },
    Algorithm {
        number: ALG_HMAC_SHA256,
        name: "HMAC-SHA-256",
        signature_len: 32,
        primitive: Primitive::Hmac,
    },
];

fn algorithm(alg: u16) -> Result<&'static Algorithm, OmError> {
    ALGORITHMS.iter().find(|a| a.number == alg).ok_or_else(|| {
        refuse(
            "an algorithm number that is not in §8.4.48.1's table; none is skipped",
            format!("alg={alg}"),
        )
    })
}

/// The algorithm's name; a number outside the table is refused.
pub fn alg_name(alg: u16) -> Result<&'static str, OmError> {
    algorithm(alg).map(|a| a.name)
}

/// Overwrites a secret the program holds. Copies the library made of it are
/// the library's.
pub fn wipe(secret: &mut [u8]) {
    secret.fill(0);
    // The bytes are read after the fill, so it is not optimised away.
    std::hint::black_box(secret);
}

/// What an entry signs: SHA-256(`"om-seal-auth-v1"` 0x00 alg:u16le key_id
/// body_digest).
fn message(alg: u16, key_id: &[u8; 32], body: Digest32) -> [u8; 32] {
    sha(&[MESSAGE_DOMAIN, &[0], &alg.to_le_bytes(), key_id, &body.0]).0
}

/// The `key_id` of a public key: SHA-256 of its bytes.
pub fn public_key_id(public: &[u8]) -> [u8; 32] {
    sha(&[public]).0
}

/// The `key_id` of an HMAC key: SHA-256 of its name. Refuses an empty name.
fn hmac_key_id(name: &str) -> Result<[u8; 32], OmError> {
    if name.is_empty() {
        return Err(refuse(
            "an HMAC key needs a name; its id is the name's digest",
            "name=\"\"",
        ));
    }
    Ok(sha(&[name.as_bytes()]).0)
}

/// A key a verifier trusts: a public key, or an HMAC key with its name.
#[derive(Clone, PartialEq, Eq)]
pub struct TrustedKey {
    pub alg: u16,
    pub key_id: [u8; 32],
    key: Vec<u8>,
}

/// A key's number, name and id, never its bytes: an HMAC key is a secret.
fn debug_key(
    f: &mut std::fmt::Formatter<'_>,
    what: &str,
    alg: u16,
    key_id: &[u8; 32],
) -> std::fmt::Result {
    let name = alg_name(alg).map_err(|_| std::fmt::Error)?;
    write!(f, "{what}(alg={alg} {name}, key_id={})", hex(key_id))
}

impl std::fmt::Debug for TrustedKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        debug_key(f, "TrustedKey", self.alg, &self.key_id)
    }
}

impl Drop for TrustedKey {
    fn drop(&mut self) {
        wipe(&mut self.key);
    }
}

impl TrustedKey {
    /// A public key of a signature algorithm (1 to 4). Refuses HMAC (use
    /// [`TrustedKey::hmac`]), an unknown number and a key the algorithm
    /// cannot parse.
    pub fn public(alg: u16, public: &[u8]) -> Result<TrustedKey, OmError> {
        let a = algorithm(alg)?;
        let Some(verification) = a.primitive.verification() else {
            return Err(refuse(
                "an HMAC key is a shared secret, trusted by name with its bytes",
                "alg=16",
            ));
        };
        // A key that does not parse is refused here, not at the first check.
        if UnparsedPublicKey::new(verification, public)
            .parse()
            .is_err()
        {
            return Err(refuse(
                "the public key does not parse for its algorithm",
                format!("alg={alg} {}, bytes={}", a.name, public.len()),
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

impl Inner {
    /// The public key's bytes; none for HMAC.
    fn public(&self) -> &[u8] {
        match self {
            Inner::Ecdsa(k) => k.public_key().as_ref(),
            Inner::Ed25519(k) => k.public_key().as_ref(),
            Inner::MlDsa(k) => k.public_key().as_ref(),
            Inner::Hmac(_) => &[],
        }
    }
}

/// A private key loaded to sign: its algorithm, its `key_id` and the key.
pub struct Signer {
    pub alg: u16,
    pub key_id: [u8; 32],
    inner: Inner,
}

impl std::fmt::Debug for Signer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        debug_key(f, "Signer", self.alg, &self.key_id)
    }
}

impl Signer {
    /// Loads a private key: a PKCS#8 document for algorithms 1 to 4, the
    /// secret bytes for 16 (with `name`, which only 16 takes). Refuses an
    /// unknown number, a document that is not a key of that algorithm, a
    /// short HMAC key, and a name given or missing where it does not belong.
    pub fn load(alg: u16, private: &[u8], name: Option<&str>) -> Result<Signer, OmError> {
        let a = algorithm(alg)?;
        let rejected = |e: aws_lc_rs::error::KeyRejected| {
            refuse(
                "the private key is not a PKCS#8 key of its algorithm",
                format!("alg={alg} {}, why={e}", a.name),
            )
        };
        if !matches!(a.primitive, Primitive::Hmac) && name.is_some() {
            return Err(refuse(
                "a key name is for HMAC only; a public key's id is its digest",
                format!("alg={alg}"),
            ));
        }
        let inner = match a.primitive {
            Primitive::Ecdsa(_, signing) => {
                Inner::Ecdsa(EcdsaKeyPair::from_pkcs8(signing, private).map_err(rejected)?)
            }
            Primitive::Ed25519 => {
                Inner::Ed25519(Ed25519KeyPair::from_pkcs8(private).map_err(rejected)?)
            }
            Primitive::MlDsa65 => Inner::MlDsa(
                PqdsaKeyPair::from_pkcs8(&ML_DSA_65_SIGNING, private).map_err(rejected)?,
            ),
            Primitive::Hmac => {
                let name = name.ok_or_else(|| {
                    refuse(
                        "an HMAC key needs a name; its id is the name's digest",
                        "name=none",
                    )
                })?;
                check_hmac_len(private)?;
                return Ok(Signer {
                    alg,
                    key_id: hmac_key_id(name)?,
                    inner: Inner::Hmac(aws_lc_rs::hmac::Key::new(
                        aws_lc_rs::hmac::HMAC_SHA256,
                        private,
                    )),
                });
            }
        };
        Ok(Signer {
            alg,
            key_id: public_key_id(inner.public()),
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
                let mut sig = vec![0u8; algorithm(self.alg)?.signature_len];
                let n = k.sign(&m, &mut sig).map_err(failed)?;
                sig.truncate(n);
                sig
            }
            Inner::Hmac(k) => aws_lc_rs::hmac::sign(k, &m).as_ref().to_vec(),
        };
        let want = algorithm(self.alg)?.signature_len;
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
    let a = algorithm(alg)?;
    let failed = |_| refuse("the library could not make a key", format!("alg={alg}"));
    let rng = aws_lc_rs::rand::SystemRandom::new();
    let private = match a.primitive {
        Primitive::Ecdsa(_, signing) => EcdsaKeyPair::generate_pkcs8(signing, &rng)
            .map_err(failed)?
            .as_ref()
            .to_vec(),
        Primitive::Ed25519 => Ed25519KeyPair::generate_pkcs8(&rng)
            .map_err(failed)?
            .as_ref()
            .to_vec(),
        Primitive::MlDsa65 => PqdsaKeyPair::generate(&ML_DSA_65_SIGNING)
            .map_err(failed)?
            .to_pkcs8v1()
            .map_err(failed)?
            .as_ref()
            .to_vec(),
        Primitive::Hmac => {
            let mut k = vec![0u8; HMAC_MIN_KEY];
            rng.fill(&mut k).map_err(failed)?;
            return Ok((k, Vec::new()));
        }
    };
    let public = Signer::load(alg, &private, None)?.inner.public().to_vec();
    Ok((private, public))
}

/// Checks one entry over `body` against the keys the caller trusts. Refuses
/// an unknown number, a length that is not the table's, a key the caller
/// does not trust (by algorithm and id), and a signature that does not hold.
pub(crate) fn check(
    entry: &AuthEntry,
    body: Digest32,
    trusted: &[TrustedKey],
) -> Result<(), OmError> {
    let a = algorithm(entry.alg)?;
    let (alg, name) = (entry.alg, a.name);
    let id = hex(&entry.key_id);
    if entry.bytes.len() != a.signature_len {
        return Err(refuse(
            "a signature of another length than its algorithm's",
            format!(
                "alg={alg} {name}, bytes={}, table={}",
                entry.bytes.len(),
                a.signature_len
            ),
        ));
    }
    let key = trusted
        .iter()
        .find(|k| k.alg == alg && k.key_id == entry.key_id)
        .ok_or_else(|| {
            refuse(
                "a signature by a key the caller does not trust; none is skipped",
                format!("alg={alg} {name}, key_id={id}"),
            )
        })?;
    let m = message(alg, &entry.key_id, body);
    let held = match a.primitive.verification() {
        Some(v) => UnparsedPublicKey::new(v, &key.key)
            .verify(&m, &entry.bytes)
            .is_ok(),
        None => aws_lc_rs::hmac::verify(
            &aws_lc_rs::hmac::Key::new(aws_lc_rs::hmac::HMAC_SHA256, &key.key),
            &m,
            &entry.bytes,
        )
        .is_ok(),
    };
    if !held {
        return Err(refuse(
            "a signature that does not hold over this seal's body",
            format!("alg={alg} {name}, key_id={id}"),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
