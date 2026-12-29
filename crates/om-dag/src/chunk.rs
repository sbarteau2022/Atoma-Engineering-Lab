//! The one prefill chunk plan: a cut at every multiple of `chunk`, and nowhere
//! else ([`next_cut`]), or also at the last page edge inside every span
//! ([`next_turn_cut`]). It is the plan the scheduler follows with no prefix
//! cache too.
//!
//! Float prefill is not invariant under the chunk plan: feeding the same
//! prompt in pieces of 64 instead of whole changed 5 of 13 greedy replies at
//! 8 bits (S-2b, review `evidence/review/s2b-R15.txt`). So stored state can
//! stand in for a fresh prefill only if both used the same cuts. A cut here
//! depends on its position alone: not on the prompt, its spans or the load.
//!
//! Until packet dag-equal-cuts (2026-12-17) every span end was a cut too. No
//! reuse ever ended at one that was not also a page edge, and
//! the extra cuts made a request's greedy reply under the DAG differ from its
//! reply without it (3 of 7 requests at 4 bits, `evidence/m1/dag/cuts`).
//!
//! The second plan (PR-PIECE-PLAN, 2026-12-26) cuts near span ends again, for
//! long chunks: a state kept only every 512 ids is far behind a turn's end. The
//! two faults above do not return. Its cuts are page edges, so a reuse ends at
//! them, and the scheduler follows it with the prefix cache and without. A
//! page's bytes then depend on where its piece ends as well as on its ids, so
//! the scheduler names a page by both.
//!
//! Provenance: written in this repository (§3.5.2).

use om_ir::text::Span;

/// The end of the prefill chunk that starts at `at`, for a sequence of
/// `total` ids. `chunk` is above 0 (the scheduler refuses 0 when it opens).
pub fn next_cut(at: u32, total: u32, chunk: u32) -> u32 {
    (at / chunk + 1).saturating_mul(chunk).min(total)
}

/// The last page edge inside each of `spans`, in order: where the second plan
/// cuts besides the multiples of the chunk.
pub fn turn_edges(spans: &[Span], page: u32) -> Vec<u32> {
    let edge = |s: &Span| Some(s.end / page * page).filter(|&e| e > s.start);
    spans.iter().filter_map(edge).collect()
}

/// [`next_cut`] with the cuts at `edges` ([`turn_edges`]) as well.
pub fn next_turn_cut(at: u32, total: u32, chunk: u32, edges: &[u32]) -> u32 {
    let cut = next_cut(at, total, chunk);
    let edge = edges.get(edges.partition_point(|&e| e <= at));
    edge.map_or(cut, |&e| e.min(cut))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_fall_at_every_multiple_of_the_chunk_and_at_the_end() {
        let ends = |total, chunk| {
            let (mut at, mut ends) = (0, Vec::new());
            while at < total {
                at = next_cut(at, total, chunk);
                ends.push(at);
            }
            ends
        };
        assert_eq!(ends(10, 4), [4, 8, 10]);
        assert_eq!(ends(8, 4), [4, 8]);
        assert_eq!(ends(3, 64), [3]);
        assert_eq!(ends(3, 1), [1, 2, 3]);
        assert_eq!(next_cut(5, 20, 4), 8, "from inside a chunk: its end");
        assert_eq!(next_cut(u32::MAX - 1, u32::MAX, 64), u32::MAX);
    }

    #[test]
    fn the_second_plan_also_cuts_at_the_last_page_edge_in_each_span() {
        let mut start = 0;
        let spans = [10, 11, 30, 33].map(|end| {
            let s = Span {
                kind: om_ir::text::SpanKind::UserTurn,
                start,
                end,
            };
            start = end;
            s
        });
        // 10..11 holds no page edge of 4; 33 ends inside a page.
        let edges = turn_edges(&spans, 4);
        assert_eq!(edges, [8, 28, 32]);
        let (mut at, mut ends) = (0, Vec::new());
        while at < 33 {
            at = next_turn_cut(at, 33, 16, &edges);
            ends.push(at);
        }
        assert_eq!(ends, [8, 16, 28, 32, 33]);
        assert_eq!(next_turn_cut(40, 60, 16, &edges), 48, "past the last");
        assert_eq!(next_turn_cut(5, 7, 16, &edges), 7, "the end comes first");
    }
}
