//! Eviction order. Lower is evicted first.
//!
//! - `Lru` is arm H0 of PR-MEM-1: the least recently used leaf first.
//! - `Value` is arm R1, rule v1: `V = P(reuse | kind) x C(recompute)`, where
//!   `P = (reused_k + 1) / (seen_k + 2)` counts, for the node's kind, the
//!   nodes reused at least once over the nodes inserted (Laplace's rule, no
//!   constant chosen by us), and `C` is the node's id count (the prefill a
//!   leaf's loss costs; its parent stays). Compared exactly by cross
//!   multiplication in `u128`. A decode-written node is worth 0: its state
//!   is never reused as it stands (§3.5.2 rule 2), so it goes first. Recency,
//!   then identity, only break ties.
//!
//! Provenance: written in this repository from ONE_MIND.md §3.5 (the value
//! formula and "recency only as a tie-break") and PR-MEM-1 (the arm names).

use crate::dag::{Node, Writer};
use std::cmp::Ordering;

/// An eviction policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Lru,
    Value,
}

impl Policy {
    pub(crate) fn order(self, a: &Node, b: &Node, seen: &[u64], reused: &[u64]) -> Ordering {
        let recency = a.last_use.cmp(&b.last_use).then(a.id.cmp(&b.id));
        match self {
            Policy::Lru => recency,
            Policy::Value => {
                let (ka, kb) = (a.kind.index() as usize, b.kind.index() as usize);
                let worth = |n: &Node| u128::from(n.writer == Writer::Prefill);
                let lhs = worth(a)
                    * u128::from(reused[ka] + 1)
                    * u128::from(a.end - a.start)
                    * u128::from(seen[kb] + 2);
                let rhs = worth(b)
                    * u128::from(reused[kb] + 1)
                    * u128::from(b.end - b.start)
                    * u128::from(seen[ka] + 2);
                lhs.cmp(&rhs).then(recency)
            }
        }
    }
}
