//! The one prefill chunk plan: cut at every span start, then every `chunk`
//! ids inside a span.
//!
//! Float prefill is not invariant under the chunk plan: feeding the same
//! prompt in pieces of 64 instead of whole changed 5 of 13 greedy replies at
//! 8 bits (S-2b, review `evidence/review/s2b-R15.txt`). So stored state can
//! stand in for a fresh prefill only if both used the same cuts. Under this
//! plan the cuts inside a prompt's first `k` spans are a function of those
//! `k` spans alone, whatever follows; a node's end is always a cut.
//!
//! Provenance: written in this repository (§3.5.2).

use om_ir::text::{check_tiling, Span};
use om_ir::OmError;

/// The end of every prefill chunk of a prompt tiled by `spans` over
/// `id_count` ids, in order. Refuses a chunk of 0 and spans that do not tile
/// the prompt.
pub fn chunk_ends(spans: &[Span], id_count: usize, chunk: u32) -> Result<Vec<u32>, OmError> {
    if chunk == 0 {
        return Err(OmError::Refused(
            "dag.chunk_ends: the chunk length is 0 (chunk=0)".to_string(),
        ));
    }
    check_tiling(spans, id_count)?;
    let mut ends = Vec::new();
    for s in spans {
        let mut at = s.start;
        while s.end - at > chunk {
            at += chunk;
            ends.push(at);
        }
        ends.push(s.end);
    }
    Ok(ends)
}

#[cfg(test)]
mod tests {
    use super::*;
    use om_ir::text::SpanKind;

    fn span(kind: SpanKind, start: u32, end: u32) -> Span {
        Span { kind, start, end }
    }

    #[test]
    fn cuts_fall_at_every_span_start_and_every_chunk_inside() {
        let spans = [
            span(SpanKind::System, 0, 5),
            span(SpanKind::UserTurn, 5, 9),
            span(SpanKind::AssistantTurn, 9, 10),
        ];
        assert_eq!(chunk_ends(&spans, 10, 2).unwrap(), vec![2, 4, 5, 7, 9, 10]);
        assert_eq!(chunk_ends(&spans, 10, 64).unwrap(), vec![5, 9, 10]);
        assert_eq!(
            chunk_ends(&spans, 10, 1).unwrap(),
            (1..=10).collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_zero_chunk_and_a_bad_tiling_are_refused() {
        let spans = [span(SpanKind::Span, 0, 4)];
        assert!(chunk_ends(&spans, 4, 0).is_err());
        assert!(chunk_ends(&spans, 5, 2).is_err());
        assert!(chunk_ends(&[span(SpanKind::Span, 1, 4)], 4, 2).is_err());
    }
}
