//! The one prefill chunk plan: a cut at every multiple of `chunk`, and nowhere
//! else. It is the plan the scheduler follows with no prefix cache.
//!
//! Float prefill is not invariant under the chunk plan: feeding the same
//! prompt in pieces of 64 instead of whole changed 5 of 13 greedy replies at
//! 8 bits (S-2b, review `evidence/review/s2b-R15.txt`). So stored state can
//! stand in for a fresh prefill only if both used the same cuts. A cut here
//! depends on its position alone: not on the prompt, its spans or the load.
//!
//! Until packet dag-equal-cuts (2026-12-17) every span end was a cut too. No
//! reuse ever ended there unless it was also a multiple of `chunk`'s page, and
//! the extra cuts made a request's greedy reply under the DAG differ from its
//! reply without it (2 of 4 requests at 4 bits, `evidence/m1/dag/cuts`).
//!
//! Provenance: written in this repository (§3.5.2).

/// The end of the prefill chunk that starts at `at`, for a sequence of
/// `total` ids. `chunk` is above 0 ([`crate::Dag::new`] refuses 0).
pub fn next_cut(at: u32, total: u32, chunk: u32) -> u32 {
    (at / chunk + 1).saturating_mul(chunk).min(total)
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
}
