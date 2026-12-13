//! The digests of the persistent core, all SHA-256, each under its own
//! domain string so that no two kinds of digest can collide.
//!
//! `om-ir` defines the bytes; this module hashes them. Every preimage starts
//! with the scheme tag and one 0x00 byte. Integers are little-endian.
//!
//! | Digest | Scheme | Preimage after the tag and 0x00 |
//! |---|---|---|
//! | geometry | `om-core-geometry-digest-v1` | the canonical geometry bytes |
//! | identity | `om-core-identity-digest-v1` | `weights`, `vocabulary`, `template`, `geometry digest`, canonical geometry bytes, element types, profile, adapter, each as `u64 length` then bytes |
//! | page content | `om-core-page-content-v1` | `u64 length`, the page bytes |
//! | page | `om-core-page-v1` | identity digest, page content digest |
//! | state content | `om-core-state-content-v1` | `u64 length`, the snapshot bytes |
//! | state | `om-core-state-v1` | identity digest, state content digest |
//! | logits | `om-core-logits-v1` | `u32 rows`, `u32 vocab`, every logit of every row as its `f32` bits |
//! | request (opening) | `om-core-request-open-v1` | identity digest, `u64 id`, sampling rule bytes, `u32` token budget, `u32` time budget, `u32` prompt length and ids, restored pages, restored snapshots |
//! | outputs | `om-core-outputs-v1` | `u32 count` and the output token ids |
//! | step | none | the step's canonical encoding, which starts `om-core-step` |
//! | request receipt | none | the request's canonical encoding, which starts `om-core-request` |
//! | log link | `om-core-log-link-v1` | previous link, frame kind, digest, `u32` length and bytes of the measured part |
//! | log start | `om-core-log-start-v1` | identity digest |
//!
//! The page digest is what the receipts carry. Its preimage contains the
//! identity digest, so the same bytes under another identity are a different
//! page (audit finding H2: the source's cache digest proved the numbers were
//! the same, not that they belonged to the model about to read them).

use om_ir::core::Geometry;
use om_ir::core::{IdentityRecord, PageRef, RequestDeterministic, SamplingRule, StepDeterministic};
use om_ir::harness::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};

pub const GEOMETRY_DIGEST_SCHEME: &str = "om-core-geometry-digest-v1";
pub const IDENTITY_DIGEST_SCHEME: &str = "om-core-identity-digest-v1";
pub const PAGE_CONTENT_SCHEME: &str = "om-core-page-content-v1";
pub const PAGE_SCHEME: &str = "om-core-page-v1";
pub const STATE_CONTENT_SCHEME: &str = "om-core-state-content-v1";
pub const STATE_SCHEME: &str = "om-core-state-v1";
pub const LOGITS_SCHEME: &str = "om-core-logits-v1";
pub const REQUEST_OPEN_SCHEME: &str = "om-core-request-open-v1";
pub const OUTPUTS_SCHEME: &str = "om-core-outputs-v1";
pub const LOG_LINK_SCHEME: &str = "om-core-log-link-v1";
pub const LOG_START_SCHEME: &str = "om-core-log-start-v1";

/// SHA-256 of `bytes`, nothing added.
pub fn sha256(bytes: &[u8]) -> Digest32 {
    Digest32(Sha256::digest(bytes).into())
}

fn tagged(scheme: &str) -> Sha256 {
    let mut h = Sha256::new();
    h.update(scheme.as_bytes());
    h.update([0u8]);
    h
}

fn put_bytes(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

fn finish(h: Sha256) -> Digest32 {
    Digest32(h.finalize().into())
}

/// The digest of a geometry's canonical encoding. Refuses a geometry with an
/// unknown field, which has none.
pub fn geometry_digest(geometry: &Geometry) -> Result<Digest32, OmError> {
    let bytes = geometry.encode()?;
    let mut h = tagged(GEOMETRY_DIGEST_SCHEME);
    h.update(&bytes);
    Ok(finish(h))
}

/// The combined identity digest of a checked record.
pub fn identity_digest(record: &IdentityRecord) -> Digest32 {
    let p = record.parts();
    let geometry = p
        .geometry
        .encode()
        .expect("a checked identity record has a complete geometry");
    let elements = p
        .elements
        .encode()
        .expect("a checked identity record has complete element types");
    let mut h = tagged(IDENTITY_DIGEST_SCHEME);
    put_bytes(&mut h, &p.weights.0);
    put_bytes(&mut h, &p.vocabulary.0);
    put_bytes(&mut h, &p.template.0);
    put_bytes(&mut h, &p.geometry_digest.0);
    put_bytes(&mut h, &geometry);
    put_bytes(&mut h, &elements);
    put_bytes(&mut h, &p.profile.encode());
    put_bytes(&mut h, &p.adapter.encode());
    finish(h)
}

/// The digest of a page's bytes alone.
pub fn page_content_digest(bytes: &[u8]) -> Digest32 {
    let mut h = tagged(PAGE_CONTENT_SCHEME);
    put_bytes(&mut h, bytes);
    finish(h)
}

/// The digest of a recurrent-state snapshot's bytes alone.
pub fn state_content_digest(bytes: &[u8]) -> Digest32 {
    let mut h = tagged(STATE_CONTENT_SCHEME);
    put_bytes(&mut h, bytes);
    finish(h)
}

pub(crate) fn page_digest(identity: Digest32, content: Digest32) -> Digest32 {
    let mut h = tagged(PAGE_SCHEME);
    h.update(identity.0);
    h.update(content.0);
    finish(h)
}

pub(crate) fn state_digest(identity: Digest32, content: Digest32) -> Digest32 {
    let mut h = tagged(STATE_SCHEME);
    h.update(identity.0);
    h.update(content.0);
    finish(h)
}

/// The digest over the logits of every row: `rows * vocab` floats, row after
/// row, hashed as their bits. Refuses a slice of any other length.
pub fn logits_digest(rows: u32, vocab: u32, logits: &[f32]) -> Result<Digest32, OmError> {
    let expected = u64::from(rows) * u64::from(vocab);
    if rows == 0 || vocab == 0 || logits.len() as u64 != expected {
        return Err(OmError::Refused(format!(
            "core.logits: the logits are not rows x vocab floats (rows={rows}, vocab={vocab}, \
             expected={expected}, got={})",
            logits.len()
        )));
    }
    let mut h = tagged(LOGITS_SCHEME);
    h.update(rows.to_le_bytes());
    h.update(vocab.to_le_bytes());
    for v in logits {
        h.update(v.to_bits().to_le_bytes());
    }
    Ok(finish(h))
}

/// What a request is opened with. Its digest is step 0's `prev`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestOpen {
    /// Assigned by the engine side; unique in one log.
    pub request_id: u64,
    pub prompt: Vec<u32>,
    pub sampling: SamplingRule,
    pub token_budget: u32,
    pub time_budget_ms: u32,
    /// Pages brought back from the store, each verified against the identity
    /// before first use (`Identity::verify_page`).
    pub pages_restored: Vec<PageRef>,
    pub snapshots_restored: Vec<Digest32>,
}

/// The opening digest of a request under an identity.
pub fn request_open_digest(identity: Digest32, open: &RequestOpen) -> Digest32 {
    let mut h = tagged(REQUEST_OPEN_SCHEME);
    h.update(identity.0);
    h.update(open.request_id.to_le_bytes());
    h.update(open.sampling.encode());
    h.update(open.token_budget.to_le_bytes());
    h.update(open.time_budget_ms.to_le_bytes());
    h.update((open.prompt.len() as u32).to_le_bytes());
    for t in &open.prompt {
        h.update(t.to_le_bytes());
    }
    h.update((open.pages_restored.len() as u32).to_le_bytes());
    for p in &open.pages_restored {
        h.update(p.id.to_le_bytes());
        h.update(p.digest.0);
    }
    h.update((open.snapshots_restored.len() as u32).to_le_bytes());
    for s in &open.snapshots_restored {
        h.update(s.0);
    }
    finish(h)
}

/// The digest of a request's output token ids.
pub fn outputs_digest(tokens: &[u32]) -> Digest32 {
    let mut h = tagged(OUTPUTS_SCHEME);
    h.update((tokens.len() as u32).to_le_bytes());
    for t in tokens {
        h.update(t.to_le_bytes());
    }
    finish(h)
}

/// The digest of a step: SHA-256 of its deterministic canonical encoding. The
/// measured part is not an input.
pub fn step_digest(step: &StepDeterministic) -> Digest32 {
    sha256(&step.encode())
}

/// The digest of a request receipt: SHA-256 of its deterministic canonical
/// encoding.
pub fn request_receipt_digest(request: &RequestDeterministic) -> Digest32 {
    sha256(&request.encode())
}

/// The first link of a log, from its identity.
pub(crate) fn log_start(identity: Digest32) -> Digest32 {
    let mut h = tagged(LOG_START_SCHEME);
    h.update(identity.0);
    finish(h)
}

/// A frame's link: it covers the receipt digest and the measured bytes, so a
/// stored time cannot be edited unnoticed even though the receipt digest does
/// not cover it.
pub(crate) fn log_link(prev: Digest32, kind: u8, digest: Digest32, measured: &[u8]) -> Digest32 {
    let mut h = tagged(LOG_LINK_SCHEME);
    h.update(prev.0);
    h.update([kind]);
    h.update(digest.0);
    h.update((measured.len() as u32).to_le_bytes());
    h.update(measured);
    finish(h)
}
