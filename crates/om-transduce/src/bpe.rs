//! Byte-pair encoding of one word.
//!
//! Provenance: written in this repository (packets P2-29 and P2-30,
//! ONE_MIND.md §3.4.6). The source repository has no tokenizer in Rust
//! (§8.4.1, packet P2-23); the parity reference is
//! `sandbox/tokenizer/reference/`, not a dependency. No source file is
//! carried.
//!
//! The order is the reference's: of all adjacent pairs that have a merge, the
//! one with the lowest rank is merged first, and of equal ranks the leftmost.
//! One occurrence is merged at a time, and the pairs it creates with its
//! neighbours join the queue.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use om_ir::text::TokenId;

use crate::program::{TransducerProgram, NO_ID};

const NONE: u32 = u32::MAX;

/// Buffers kept between words so that a long text allocates once.
#[derive(Default)]
pub(crate) struct Scratch {
    id: Vec<TokenId>,
    prev: Vec<u32>,
    next: Vec<u32>,
    queue: BinaryHeap<Reverse<(u32, u32, TokenId)>>,
}

/// Appends the ids of `word` to `out`. Returns the offset within `word` of a
/// byte that is not a piece of the vocabulary, if there is one.
pub(crate) fn encode_word(
    p: &TransducerProgram,
    word: &[u8],
    s: &mut Scratch,
    out: &mut Vec<TokenId>,
) -> Result<(), usize> {
    s.id.clear();
    for (at, &b) in word.iter().enumerate() {
        let id = p.byte_id[b as usize];
        if id == NO_ID {
            return Err(at);
        }
        s.id.push(id);
    }
    let n = s.id.len();
    if n == 1 {
        out.push(s.id[0]);
        return Ok(());
    }
    s.prev.clear();
    s.next.clear();
    s.queue.clear();
    for i in 0..n as u32 {
        s.prev.push(if i == 0 { NONE } else { i - 1 });
        s.next.push(if i + 1 == n as u32 { NONE } else { i + 1 });
    }
    for i in 0..n - 1 {
        if let Some((rank, merged)) = p.merge(s.id[i], s.id[i + 1]) {
            s.queue.push(Reverse((rank, i as u32, merged)));
        }
    }
    while let Some(Reverse((rank, at, merged))) = s.queue.pop() {
        let i = at as usize;
        // A position that was merged away keeps NO_ID; an entry whose pair has
        // changed since it was queued no longer names this merge.
        let right = s.next[i];
        if s.id[i] == NO_ID || right == NONE {
            continue;
        }
        let r = right as usize;
        if p.merge(s.id[i], s.id[r]) != Some((rank, merged)) {
            continue;
        }
        s.id[i] = merged;
        s.id[r] = NO_ID;
        let after = s.next[r];
        s.next[i] = after;
        if after != NONE {
            s.prev[after as usize] = at;
            if let Some((rank, merged)) = p.merge(merged, s.id[after as usize]) {
                s.queue.push(Reverse((rank, at, merged)));
            }
        }
        let before = s.prev[i];
        if before != NONE {
            if let Some((rank, merged)) = p.merge(s.id[before as usize], merged) {
                s.queue.push(Reverse((rank, before, merged)));
            }
        }
    }
    let mut i = 0u32;
    while i != NONE {
        out.push(s.id[i as usize]);
        i = s.next[i as usize];
    }
    Ok(())
}
