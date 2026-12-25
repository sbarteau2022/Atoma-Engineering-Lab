//! A set of request ids that costs by its gaps, not by its size.
//!
//! Provenance: written in this repository (2026-12-25, packet MEM-5). No
//! source file is carried.
//!
//! A log refuses a request id it has closed, so it must know every one for as
//! long as it is written. Ids that count up share one range. A gap stays for
//! good (a refused request, a request that was never preempted among the
//! second attempts), so 64 neighbours with a gap among them share one word:
//! the set grows by at most 16 bytes of content for 64 ids, never by more
//! than that for one.

use std::collections::BTreeMap;

/// Ids in groups of 64.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct IdSet {
    /// Groups whose ids are all in, as closed ranges, no two of which touch:
    /// first group to last group.
    full: BTreeMap<u64, u64>,
    /// The other groups that have an id: which of the 64 are in.
    some: BTreeMap<u64, u64>,
}

impl IdSet {
    pub fn contains(&self, id: u64) -> bool {
        let (group, bit) = (id / 64, 1u64 << (id % 64));
        self.some.get(&group).is_some_and(|w| w & bit != 0) || self.is_full(group)
    }

    fn is_full(&self, group: u64) -> bool {
        self.full
            .range(..=group)
            .next_back()
            .is_some_and(|(_, last)| *last >= group)
    }

    /// Adds `id`; nothing changes when it is already in.
    pub fn insert(&mut self, id: u64) {
        let group = id / 64;
        if self.is_full(group) {
            return;
        }
        let word = self.some.entry(group).or_default();
        *word |= 1 << (id % 64);
        if *word != u64::MAX {
            return;
        }
        self.some.remove(&group);
        // The group is in no range, and a group is below 2^58.
        let last = self.full.remove(&(group + 1)).unwrap_or(group);
        if let Some((_, end)) = self.full.range_mut(..group).next_back() {
            if *end + 1 == group {
                *end = last;
                return;
            }
        }
        self.full.insert(group, last);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Against the plain set: whole groups and single ids, in any order, at
    /// both ends of the range and in the middle.
    #[test]
    fn it_holds_what_a_plain_set_holds_in_touching_free_ranges() {
        let groups = [0, 1, 2, 5, 6, u64::MAX / 64 - 1, u64::MAX / 64];
        let mut x = 1u64;
        for _ in 0..500 {
            let (mut set, mut plain) = (IdSet::default(), BTreeSet::new());
            for _ in 0..12 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let first = groups[(x % groups.len() as u64) as usize] * 64;
                // All but one, that one, or a few of the group.
                let hole = x >> 40 & 63;
                for k in (0..64).filter(|k| match x >> 32 & 3 {
                    0 => *k != hole,
                    1 => *k == hole,
                    2 => true,
                    _ => x >> k & 1 == 1,
                }) {
                    set.insert(first + k);
                    plain.insert(first + k);
                }
                for g in groups.iter().chain(&[3, 4, 7]) {
                    for id in (0..64).map(|k| g * 64 + k) {
                        assert_eq!(set.contains(id), plain.contains(&id), "{id}");
                    }
                }
                let r: Vec<_> = set.full.iter().collect();
                assert!(r.iter().all(|(a, b)| a <= b));
                assert!(r.windows(2).all(|w| w[0].1 + 1 < *w[1].0), "{r:?}");
                for (g, w) in &set.some {
                    assert!(*w != 0 && *w != u64::MAX && !set.is_full(*g));
                }
            }
        }
    }

    #[test]
    fn ids_that_count_up_and_close_out_of_order_are_one_range() {
        let mut set = IdSet::default();
        for k in 0..1_024u64 {
            for id in [4 * k + 3, 4 * k, 4 * k + 2, 4 * k + 1] {
                set.insert(id);
            }
        }
        assert_eq!((set.full.len(), set.some.len()), (1, 0));
    }

    /// The independent review of MEM-5: with one id in three missing, as when
    /// requests are refused or only some are preempted, a range for each gap
    /// was over the packet's line. Now 64 ids share an entry.
    #[test]
    fn ids_with_gaps_cost_one_entry_for_64() {
        let mut set = IdSet::default();
        for id in (0..64_000u64).filter(|id| id % 3 != 0) {
            set.insert(id);
            set.insert(1 << 48 | id);
        }
        assert_eq!((set.full.len(), set.some.len()), (0, 2_000));
    }
}
