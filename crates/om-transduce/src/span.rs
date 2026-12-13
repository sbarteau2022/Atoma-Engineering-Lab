//! Span identity: the source's chain.
//!
//! `SpanId = SHA-256( parent || "rt-node-v1" || kind || len(salt) || salt || ids )` where
//!
//! - `parent` is 32 bytes: the identity of the span before this one in the
//!   same text, or 32 zero bytes for the first span;
//! - `"rt-node-v1"` is those ten ASCII bytes;
//! - `kind` is [`SpanKind::index`] as a `u32`, little endian;
//! - `len(salt)` is the salt's length as a `u64`, little endian;
//! - `salt` is the caller's bytes (a tenant or model key; empty if none);
//! - `ids` is each id of the span as a `u32`, little endian.
//!
//! Provenance: `node_hash` in `Rust-TS-Tokio-Inference-Engine`
//! `src/rt/ctx_trie.rs` lines 95 to 106, and the chain in `insert_path`
//! lines 276 to 308, at commit 023d4c98d6e1af65950601e0bea88a432ca6e1db. The
//! design document `docs/RT_CONTEXT_TRIE_DESIGN.md` L1 writes the identity
//! without the salt's length; the code has it (and so does the comment on
//! line 7 of that file), and the code is followed.
//!
//! `om-ir` has no hash function, so the identity is computed here, where
//! `sha2` already is.

use om_ir::text::{Span, SpanId, SpanKind, TokenId};
use sha2::{Digest, Sha256};

/// The tag that is hashed between the parent and the kind.
pub const SPAN_IDENTITY_TAG: &[u8; 10] = b"rt-node-v1";

/// The identity of one span of `ids` under `parent`.
pub fn span_identity(
    parent: Option<&SpanId>,
    kind: SpanKind,
    salt: &[u8],
    ids: &[TokenId],
) -> SpanId {
    let mut h = Sha256::new();
    h.update(parent.map_or([0u8; 32], |p| p.0));
    h.update(SPAN_IDENTITY_TAG);
    h.update(kind.index().to_le_bytes());
    h.update((salt.len() as u64).to_le_bytes());
    h.update(salt);
    for id in ids {
        h.update(id.to_le_bytes());
    }
    SpanId(h.finalize().into())
}

/// The identities of `spans` over `ids`, each chained to the one before it.
/// The spans must lie inside `ids` (they do when they tile them).
pub fn span_identities(spans: &[Span], ids: &[TokenId], salt: &[u8]) -> Vec<SpanId> {
    let mut out: Vec<SpanId> = Vec::with_capacity(spans.len());
    for s in spans {
        let id = span_identity(
            out.last(),
            s.kind,
            salt,
            &ids[s.start as usize..s.end as usize],
        );
        out.push(id);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_identity_changes_with_the_kind_the_parent_the_salt_and_the_ids() {
        let base = span_identity(None, SpanKind::UserTurn, b"", &[1, 2, 3]);
        assert_eq!(
            base,
            span_identity(None, SpanKind::UserTurn, b"", &[1, 2, 3])
        );
        assert_ne!(
            base,
            span_identity(None, SpanKind::AssistantTurn, b"", &[1, 2, 3])
        );
        assert_ne!(
            base,
            span_identity(Some(&base), SpanKind::UserTurn, b"", &[1, 2, 3])
        );
        assert_ne!(
            base,
            span_identity(None, SpanKind::UserTurn, b"s", &[1, 2, 3])
        );
        assert_ne!(
            base,
            span_identity(None, SpanKind::UserTurn, b"", &[1, 2, 4])
        );
    }

    #[test]
    fn a_salt_cannot_be_moved_into_the_ids_because_its_length_is_hashed() {
        // Salt [1,0,0,0] with no ids hashes the same four bytes as no salt with the id 1,
        // except for the length field.
        let a = span_identity(None, SpanKind::Span, &[1, 0, 0, 0], &[]);
        let b = span_identity(None, SpanKind::Span, &[], &[1]);
        assert_ne!(a, b);
    }

    #[test]
    fn identities_are_chained_in_order_and_depend_on_every_span_before() {
        let spans = [
            Span {
                kind: SpanKind::System,
                start: 0,
                end: 2,
            },
            Span {
                kind: SpanKind::UserTurn,
                start: 2,
                end: 3,
            },
        ];
        let ids = [7, 8, 9];
        let chain = span_identities(&spans, &ids, b"");
        assert_eq!(
            chain[0],
            span_identity(None, SpanKind::System, b"", &[7, 8])
        );
        assert_eq!(
            chain[1],
            span_identity(Some(&chain[0]), SpanKind::UserTurn, b"", &[9])
        );
        let other = span_identities(&spans, &[6, 8, 9], b"");
        assert_ne!(other[0], chain[0]);
        assert_ne!(
            other[1], chain[1],
            "a change in an earlier span changes the later identity"
        );
    }
}
