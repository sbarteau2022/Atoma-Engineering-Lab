//! The digests of the harness, all SHA-256.
//!
//! Provenance: written in this repository (packet P5-05, ONE_MIND.md §3.6).
//! The research-grade harness
//! (`sbarteau2022/MetaSuperIntelligenceLabs-GlobalHack-A-thon-SoloDevTrack`
//! at `3a2ceca9f1`, record IR-C-HAR-01, audit
//! `evidence/intake/harness/AUDIT.txt`) met neither G-HAR-1 nor G-HAR-2, and
//! no code of it is carried.
//!
//! `om-ir` defines the bytes; this module hashes them.
//!
//! - **Plan digest**: SHA-256 of `Plan::encode()`. The encoding starts with
//!   `om-harness-plan` and its version, so a plan digest names the scheme.
//! - **Receipt digest**: SHA-256 of `ReceiptBody::encode()`, which starts with
//!   `om-harness-receipt` and its version.
//! - **Judge definition digest**, scheme `om-harness-judge-v1`: SHA-256 of
//!   [`JUDGE_DIGEST_SCHEME`], one 0x00 byte, then `JudgeKind::encode()`.
//! - **Output digest**: SHA-256 of the output bytes, nothing added. For a tool
//!   call the output bytes are the result bytes the executor received.
//! - **Tool identity** and **argument digest**: see [`crate::tool`].

use crate::ir::harness::{Digest32, JudgeKind, Plan};
use sha2::{Digest, Sha256};

/// Hashed first in a judge definition digest; it names the scheme.
pub const JUDGE_DIGEST_SCHEME: &str = "om-harness-judge-v1";

/// SHA-256 of `bytes`.
pub fn sha256(bytes: &[u8]) -> Digest32 {
    Digest32(Sha256::digest(bytes).into())
}

/// The bytes of one log frame: `body_len:u32` (little-endian), then `body`,
/// then the 32-byte `digest`.
pub(crate) fn frame_bytes(body: &[u8], digest: &Digest32) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 36);
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    out.extend_from_slice(&digest.0);
    out
}

/// The digest of an argument vector as the loop computes it: the count,
/// then each argument as `u32` length and bytes.
pub fn argv_digest(argv: &[Vec<u8>]) -> Digest32 {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(argv.len() as u32).to_le_bytes());
    for a in argv {
        bytes.extend_from_slice(&(a.len() as u32).to_le_bytes());
        bytes.extend_from_slice(a);
    }
    sha256(&bytes)
}

/// The digest of a plan's canonical encoding.
pub fn plan_digest(plan: &Plan) -> Digest32 {
    sha256(&plan.encode())
}

/// The digest of a judge's definition, parameters included.
pub fn judge_digest(judge: &JudgeKind) -> Digest32 {
    let mut hasher = Sha256::new();
    hasher.update(JUDGE_DIGEST_SCHEME.as_bytes());
    hasher.update([0u8]);
    hasher.update(judge.encode());
    Digest32(hasher.finalize().into())
}

/// The digest of the empty output: what a receipt records when nothing ran.
pub fn empty_output_digest() -> Digest32 {
    sha256(&[])
}
