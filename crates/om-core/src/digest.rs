//! The digests of the persistent core, all SHA-256, each under its own
//! domain string so that no two kinds of digest can collide.
//!
//! Provenance: written in this repository (packet P2-37, specification
//! ONE_MIND.md §3.4.5). No code is carried from the CoreLM source (record
//! IR-A-CORE-01, audit `evidence/intake/hypercore/AUDIT.txt`).
//!
//! [`crate::ir`] defines the bytes; this module hashes them. Every preimage
//! but those of the step and the request receipt starts with the scheme tag
//! and one 0x00 byte. Integers are little-endian.
//!
//! | Digest | Scheme | Preimage after the tag and 0x00 |
//! |---|---|---|
//! | geometry | `om-core-geometry-digest-v1` | the canonical geometry bytes |
//! | identity | `om-core-identity-digest-v1` | `weights`, `vocabulary`, `template`, `geometry digest`, canonical geometry bytes, element types, profile, adapter, each as `u64 length` then bytes |
//! | page content | `om-core-page-content-v1` | `u64 length`, the page bytes |
//! | page | `om-core-page-v1` | identity digest, page content digest |
//! | page row | `om-core-page-row-v1` | identity digest, the digest of the page before the row, `u32 row`, page content digest of the row's bytes |
//! | state content, version 1 | `om-core-state-content-v1` | `u64 length`, the snapshot bytes |
//! | state content, version 2 | `om-core-state-content-v2` | `u64 length`, then the SHA-256 of every 4096 bytes of the snapshot in order, the last of what is left |
//! | state update | `om-core-state-update-v1` | `u64 length`, then the bytes the step added to the state |
//! | state | `om-core-state-v1` | identity digest, state content digest or state update digest |
//! | request (opening) | `om-core-request-open-v1` | identity digest, `u64 id`, sampling rule bytes, `u32` token budget, `u32` time budget, `u32` prompt length and ids, `u32` count of restored pages and each id and digest, `u32` count of restored snapshots and each digest |
//! | outputs | `om-core-outputs-v1` | `u32 count` and the output token ids |
//! | step | none | the step's canonical encoding, which starts `om-core-step` |
//! | request receipt | none | the request's canonical encoding, which starts `om-core-request` |
//! | log link | `om-core-log-link-v1` | previous link, frame kind, digest, `u32` length and bytes of the measured part |
//! | log start | `om-core-log-start-v1`, `-v2` and `-v3` for logs of versions 2 and 3 | identity digest |
//!
//! The page digest is what the receipts carry. Its preimage contains the
//! identity digest, so the same bytes under another identity are a different
//! page (audit finding H2: the source's cache digest proved the numbers were
//! the same, not that they belonged to the model about to read them).
//!
//! # Two state content digests
//!
//! Version 1 hashes a snapshot as one message, which no processor can split.
//! Without SHA instructions that was 206 of the 240 ms of a four-stream decode
//! step on the Kaggle T4 host (`evidence/kaggle/res-run5`). Version 2 hashes
//! leaves of 4096 bytes, which can be hashed side by side, and then the leaf
//! digests; it covers every byte and the length as version 1 does. Leaves
//! carry no tag of their own: the tree has one level and the root's preimage
//! starts with its tag and the length, which fixes the number of leaves. A log
//! says which version its states were digested with ([`StateScheme`]), and a
//! replay digests with the version of the log it is compared to.
//!
//! # What a step added, and the whole state at the end
//!
//! A log of version 3 digests a whole state as version 2 does, but a step
//! whose engine says what it added to the state is proven by that alone
//! ([`crate::ir::StateProof::Added`]): on a hybrid model some hundreds of
//! kilobytes against tens of megabytes. The state itself is then digested once,
//! at the end of its request, into the request receipt. A replay that differs
//! in an added part is found at its step; a state that went wrong in any other
//! way is found at the end of its request and not at the step where it did
//! (Stewart's decision, 2026-12-29).
//!
//! Pages are proven the same way there. A step that kept one row, neither the
//! first nor the last of its page, states a page row digest: over the digest
//! `pages_read` states for that page and the row's bytes, so the receipt itself
//! says from what. The step that fills a page states the whole page's digest,
//! and the request receipt that of a last page left part full
//! ([`RequestDeterministic::page_at_end`]).

use crate::ir::Geometry;
use crate::ir::{IdentityRecord, PageRef, RequestDeterministic, SamplingRule, StepDeterministic};
use om_engine_sys::sha256_lanes;
use om_ir::digest::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::borrow::Cow;

pub const GEOMETRY_DIGEST_SCHEME: &str = "om-core-geometry-digest-v1";
pub const IDENTITY_DIGEST_SCHEME: &str = "om-core-identity-digest-v1";
pub const PAGE_CONTENT_SCHEME: &str = "om-core-page-content-v1";
pub const PAGE_SCHEME: &str = "om-core-page-v1";
/// A page after one row was added to it.
pub const PAGE_ROW_SCHEME: &str = "om-core-page-row-v1";
pub const STATE_CONTENT_SCHEME: &str = "om-core-state-content-v1";
pub const STATE_CONTENT_SCHEME_V2: &str = "om-core-state-content-v2";
/// Bytes of a snapshot under one leaf digest of version 2.
pub const STATE_LEAF_BYTES: usize = 4096;
/// What one step added to a recurrent state.
pub const STATE_UPDATE_SCHEME: &str = "om-core-state-update-v1";
pub const STATE_SCHEME: &str = "om-core-state-v1";
pub const REQUEST_OPEN_SCHEME: &str = "om-core-request-open-v1";
pub const OUTPUTS_SCHEME: &str = "om-core-outputs-v1";
pub const LOG_LINK_SCHEME: &str = "om-core-log-link-v1";
pub const LOG_START_SCHEME: &str = "om-core-log-start-v1";
pub const LOG_START_SCHEME_V2: &str = "om-core-log-start-v2";
pub const LOG_START_SCHEME_V3: &str = "om-core-log-start-v3";

/// How a snapshot's bytes are digested. The log's version names it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StateScheme {
    /// One SHA-256 over the whole snapshot: logs of version 1.
    Whole,
    /// SHA-256 over the digests of 4096-byte leaves: logs of version 2.
    Leaves,
    /// What a step added where the engine says so, the whole state by leaves
    /// where it does not and at the end of the request: logs of version 3.
    #[default]
    Added,
}

/// SHA-256 of `bytes`, nothing added.
pub fn sha256(bytes: &[u8]) -> Digest32 {
    Digest32(Sha256::digest(bytes).into())
}

/// A SHA-256 already fed `scheme` and one 0x00 byte.
pub fn tagged(scheme: &str) -> Sha256 {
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

/// `scheme`, 0x00, `u64 length`, `bytes`: the preimage [`tagged`] and
/// [`put_bytes`] write, hashed by the system's SHA-256 where one is bound.
/// Pages and states are the only large buffers digested while serving.
/// `parts` end to end are the bytes; where they are cut does not count.
fn content_digest(scheme: &str, parts: &[&[u8]]) -> Digest32 {
    let length = length_of(parts);
    let mut all: Vec<&[u8]> = vec![scheme.as_bytes(), &[0], &length];
    all.extend(parts);
    if let Some(d) = om_engine_sys::sha256::sha256_parts(&all) {
        return Digest32(d);
    }
    content_digest_portable(scheme, parts)
}

fn length_of(parts: &[&[u8]]) -> [u8; 8] {
    parts
        .iter()
        .map(|p| p.len() as u64)
        .sum::<u64>()
        .to_le_bytes()
}

fn content_digest_portable(scheme: &str, parts: &[&[u8]]) -> Digest32 {
    let mut h = tagged(scheme);
    h.update(length_of(parts));
    for part in parts {
        h.update(part);
    }
    finish(h)
}

/// The digest of a page's bytes alone.
pub fn page_content_digest(bytes: &[u8]) -> Digest32 {
    content_digest(PAGE_CONTENT_SCHEME, &[bytes])
}

/// The digest of a recurrent-state snapshot's bytes alone. `parts` end to end
/// are the snapshot; where they are cut does not count.
pub fn state_content_digest(scheme: StateScheme, parts: &[&[u8]]) -> Digest32 {
    match scheme {
        StateScheme::Whole => content_digest(STATE_CONTENT_SCHEME, parts),
        StateScheme::Leaves | StateScheme::Added => {
            let mut h = tagged(STATE_CONTENT_SCHEME_V2);
            h.update(length_of(parts));
            for leaf in leaf_digests(&leaves(parts), sha256_lanes::lanes()) {
                h.update(leaf);
            }
            finish(h)
        }
    }
}

/// The digest of what one step added to a recurrent state. `parts` end to end
/// are the bytes, in the one order the model's geometry fixes.
pub fn state_update_digest(parts: &[&[u8]]) -> Digest32 {
    content_digest(STATE_UPDATE_SCHEME, parts)
}

/// The snapshot cut every [`STATE_LEAF_BYTES`]. A leaf is copied only where it
/// lies across two parts.
fn leaves<'a>(parts: &[&'a [u8]]) -> Vec<Cow<'a, [u8]>> {
    let mut out: Vec<Cow<'a, [u8]>> = Vec::new();
    for part in parts {
        let mut rest: &'a [u8] = part;
        if let Some(open) = out.last_mut().filter(|l| l.len() < STATE_LEAF_BYTES) {
            let (head, tail) = rest.split_at(rest.len().min(STATE_LEAF_BYTES - open.len()));
            if !head.is_empty() {
                open.to_mut().extend_from_slice(head);
            }
            rest = tail;
        }
        out.extend(rest.chunks(STATE_LEAF_BYTES).map(Cow::Borrowed));
    }
    out
}

/// The SHA-256 of every leaf, `lanes` at a time where the processor hashes
/// several at once faster than one after the other.
fn leaf_digests(leaves: &[Cow<'_, [u8]>], lanes: Option<usize>) -> Vec<[u8; 32]> {
    let mut out = Vec::with_capacity(leaves.len());
    if let Some(n) = lanes {
        for group in leaves.chunks_exact(n) {
            let group: Vec<&[u8]> = group.iter().map(|l| &l[..]).collect();
            // `None` is the group that ends in a short last leaf.
            match sha256_lanes::sha256_each(n, &group) {
                Some(digests) => out.extend(digests),
                None => break,
            }
        }
    }
    let done = out.len();
    out.extend(leaves[done..].iter().map(|leaf| {
        om_engine_sys::sha256::sha256_parts(&[leaf]).unwrap_or_else(|| Sha256::digest(leaf).into())
    }));
    out
}

pub(crate) fn page_digest(identity: Digest32, content: Digest32) -> Digest32 {
    let mut h = tagged(PAGE_SCHEME);
    h.update(identity.0);
    h.update(content.0);
    finish(h)
}

/// The digest of a page to whose digest `before` a step added row `row`, of
/// content digest `content`.
pub(crate) fn page_row_digest(
    identity: Digest32,
    before: Digest32,
    row: u32,
    content: Digest32,
) -> Digest32 {
    let mut h = tagged(PAGE_ROW_SCHEME);
    h.update(identity.0);
    h.update(before.0);
    h.update(row.to_le_bytes());
    h.update(content.0);
    finish(h)
}

pub(crate) fn state_digest(identity: Digest32, content: Digest32) -> Digest32 {
    let mut h = tagged(STATE_SCHEME);
    h.update(identity.0);
    h.update(content.0);
    finish(h)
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
    /// Pages brought back from disk. No recorder fills this: `om-drive`
    /// restores after the open is written, so a receipt names no restore.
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
pub(crate) fn log_start(states: StateScheme, identity: Digest32) -> Digest32 {
    let mut h = tagged(match states {
        StateScheme::Whole => LOG_START_SCHEME,
        StateScheme::Leaves => LOG_START_SCHEME_V2,
        StateScheme::Added => LOG_START_SCHEME_V3,
    });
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

#[cfg(test)]
mod tests {
    //! The digests no caller outside the crate can reach, held to the same
    //! standard as the public ones in `tests/digests.rs`: every bit of every
    //! input, the boundaries between inputs, and a known answer computed by a
    //! separate program from the layout in the module documentation
    //! (`H(tag(scheme) + identity + content)`, and for the link
    //! `H(tag(scheme) + prev + kind + digest + u32(len) + measured)`).
    use super::*;
    use std::collections::HashSet;

    fn hex(d: Digest32) -> String {
        d.0.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Every length across two SHA-256 blocks, and one of a state's size.
    #[test]
    fn the_system_hash_and_the_portable_one_agree() {
        let bytes: Vec<u8> = (0..3_000_001u32).map(|i| ((i * 31) >> 3) as u8).collect();
        for n in (0..=130).chain([bytes.len()]) {
            for scheme in [
                PAGE_CONTENT_SCHEME,
                STATE_CONTENT_SCHEME,
                STATE_UPDATE_SCHEME,
            ] {
                assert_eq!(
                    content_digest(scheme, &[&bytes[..n]]),
                    content_digest_portable(scheme, &[&bytes[..n]]),
                    "{scheme}, {n} bytes"
                );
                // The preimage in one buffer, as any reader rebuilds it.
                let mut whole = tagged(scheme);
                put_bytes(&mut whole, &bytes[..n]);
                let whole = finish(whole);
                assert_eq!(content_digest(scheme, &[&bytes[..n]]), whole);
                let (a, b) = bytes[..n].split_at(n / 3);
                assert_eq!(content_digest(scheme, &[a, &[], b]), whole, "{n} cut");
                assert_eq!(content_digest_portable(scheme, &[a, &[], b]), whole);
            }
        }
    }

    fn ascending(from: u8) -> Digest32 {
        let mut b = [0u8; 32];
        for (i, x) in b.iter_mut().enumerate() {
            *x = from.wrapping_add(i as u8);
        }
        Digest32(b)
    }

    fn flipped(d: Digest32, bit: usize) -> Digest32 {
        let mut b = d.0;
        b[bit / 8] ^= 1 << (bit % 8);
        Digest32(b)
    }

    fn distinct(what: &str, base: Digest32, others: &[Digest32]) {
        let mut seen: HashSet<[u8; 32]> = HashSet::new();
        seen.insert(base.0);
        for (i, d) in others.iter().enumerate() {
            assert!(seen.insert(d.0), "{what}: variant {i} repeats a digest");
        }
    }

    #[test]
    fn page_and_state_digests_depend_on_every_bit_of_both_inputs() {
        for f in [page_digest, state_digest] {
            let (id, content) = (ascending(0), ascending(32));
            let base = f(id, content);
            let mut variants = Vec::new();
            for bit in 0..256 {
                variants.push(f(flipped(id, bit), content));
                variants.push(f(id, flipped(content, bit)));
            }
            // the two inputs exchanged
            variants.push(f(content, id));
            distinct("page or state digest", base, &variants);
        }
        assert_ne!(
            page_digest(ascending(0), ascending(32)),
            state_digest(ascending(0), ascending(32))
        );
    }

    #[test]
    fn a_page_row_digest_depends_on_every_bit_of_its_inputs() {
        let of =
            |[id, before, content]: [Digest32; 3], row| page_row_digest(id, before, row, content);
        let base = [ascending(0), ascending(32), ascending(64)];
        let mut variants: Vec<Digest32> = (0..32).map(|b| of(base, 5 ^ (1 << b))).collect();
        for i in 0..3 {
            for bit in 0..256 {
                let mut of_one = base;
                of_one[i] = flipped(of_one[i], bit);
                variants.push(of(of_one, 5));
            }
        }
        variants.push(of([base[1], base[0], base[2]], 5));
        variants.push(of([base[0], base[2], base[1]], 5));
        variants.push(page_digest(base[0], base[2]));
        distinct("page row", of(base, 5), &variants);
    }

    #[test]
    fn log_start_depends_on_every_bit_of_the_identity_and_on_the_version() {
        let id = ascending(0);
        let others = [StateScheme::Whole, StateScheme::Leaves];
        let now = StateScheme::Added;
        let mut variants: Vec<Digest32> = others.map(|v| log_start(v, id)).to_vec();
        for v in others.into_iter().chain([now]) {
            variants.extend((0..256).map(|b| log_start(v, flipped(id, b))));
        }
        distinct("log start", log_start(now, id), &variants);
    }

    /// Whatever the processor hashes side by side, the digests are the same:
    /// every width it has, one at a time, and every place the parts are cut.
    #[test]
    fn leaf_digests_do_not_depend_on_the_lanes_or_the_cuts() {
        let bytes: Vec<u8> = (0..40 * 4096 + 77u32)
            .map(|i| ((i * 31) >> 3) as u8)
            .collect();
        let sizes = [
            0,
            1,
            4095,
            4096,
            4097,
            8 * 4096,
            16 * 4096,
            17 * 4096 + 5,
            32 * 4096 - 1,
        ];
        for n in sizes.into_iter().chain([bytes.len()]) {
            let whole = &bytes[..n];
            let plain: Vec<[u8; 32]> = whole
                .chunks(4096)
                .map(|l| Sha256::digest(l).into())
                .collect();
            let ways = sha256_lanes::widths().into_iter().map(Some).chain([None]);
            for lanes in ways {
                assert_eq!(
                    leaf_digests(&leaves(&[whole]), lanes),
                    plain,
                    "{n}, {lanes:?}"
                );
                for cut in [0, 1, 4096, 5000, n / 2, n].map(|c| c.min(n)) {
                    let (a, b) = whole.split_at(cut);
                    let (c, d) = b.split_at(b.len() / 3);
                    let cut_up = leaves(&[a, &[], c, d]);
                    assert_eq!(leaf_digests(&cut_up, lanes), plain, "{n}, {lanes:?}, {cut}");
                }
            }
        }
    }

    #[test]
    fn log_link_depends_on_every_bit_of_every_input() {
        let (prev, digest) = (ascending(0), ascending(32));
        let measured: Vec<u8> = b"measured\x01\x02".to_vec();
        let base = log_link(prev, 7, digest, &measured);
        let mut variants = Vec::new();
        for bit in 0..256 {
            variants.push(log_link(flipped(prev, bit), 7, digest, &measured));
            variants.push(log_link(prev, 7, flipped(digest, bit), &measured));
        }
        for bit in 0..8 {
            variants.push(log_link(prev, 7 ^ (1 << bit), digest, &measured));
        }
        for bit in 0..measured.len() * 8 {
            let mut m = measured.clone();
            m[bit / 8] ^= 1 << (bit % 8);
            variants.push(log_link(prev, 7, digest, &m));
        }
        // the measured part cut short, lengthened, emptied
        for n in 0..measured.len() {
            variants.push(log_link(prev, 7, digest, &measured[..n]));
        }
        for extra in [0u8, 1] {
            let mut m = measured.clone();
            m.push(extra);
            variants.push(log_link(prev, 7, digest, &m));
        }
        // the two digests exchanged
        variants.push(log_link(digest, 7, prev, &measured));
        distinct("log link", base, &variants);
    }

    /// Two variable-length inputs in a row: the bytes are the same, the cut is
    /// not.
    #[test]
    fn a_length_prefix_separates_one_input_from_the_next() {
        let hash = |parts: &[&[u8]]| {
            let mut h = tagged("test-scheme");
            for p in parts {
                put_bytes(&mut h, p);
            }
            finish(h)
        };
        let base = hash(&[b"ab", b"c"]);
        distinct(
            "put_bytes",
            base,
            &[
                hash(&[b"a", b"bc"]),
                hash(&[b"abc", b""]),
                hash(&[b"", b"abc"]),
                hash(&[b"abc"]),
                hash(&[b"c", b"ab"]),
                hash(&[b"ab", b"c", b""]),
            ],
        );
    }

    #[test]
    fn the_unreachable_digests_match_an_independent_statement_of_the_layout() {
        assert_eq!(
            hex(page_digest(ascending(0), ascending(32))),
            "0c3d1a3e4bab3a245bbd731dc2d3d5a8009051a5017e4e54612f674788ac368a"
        );
        assert_eq!(
            hex(state_digest(ascending(0), ascending(32))),
            "79545b16592d80b8eede203c58ca617df30d906fdd727f9cef429a5f271ebd9c"
        );
        assert_eq!(
            hex(log_start(StateScheme::Whole, ascending(0))),
            "6e8dbef61facd0db404ca1adf3edb3f1bc2a78edc71f8e6d1d4b105855bdcaf0"
        );
        assert_eq!(
            hex(log_start(StateScheme::Leaves, ascending(0))),
            "e494f1a82026054d8a62ed0c829535adbf36704d7e49e7e7f457aed25d157433"
        );
        assert_eq!(
            hex(log_start(StateScheme::Added, ascending(0))),
            "508205ac57fefdc33d815fe8756cee4f936a037fa7138f1c2e1f895eebec60fe"
        );
        assert_eq!(
            hex(log_link(
                ascending(0),
                7,
                ascending(32),
                b"measured\x01\x02"
            )),
            "38267aa2acc7186c7b18fa8e8d31ad0b490de563e08196ed89dd57e0877e1101"
        );
    }
}
