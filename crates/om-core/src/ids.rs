//! A set of request ids that costs by its gaps, not by its size.
//!
//! Provenance: written in this repository (2026-12-25, packet MEM-5). No
//! source file is carried.
//!
//! A log refuses a request id it has closed, so it must know every one for as
//! long as it is written. Ids that count up share one range.

use std::collections::BTreeMap;

/// The ids as closed ranges, no two of which touch: first id to last id.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct IdSet {
    ranges: BTreeMap<u64, u64>,
}

impl IdSet {
    pub fn contains(&self, id: u64) -> bool {
        self.ranges
            .range(..=id)
            .next_back()
            .is_some_and(|(_, last)| *last >= id)
    }

    /// Adds `id`; nothing changes when it is already in.
    pub fn insert(&mut self, id: u64) {
        if self.contains(id) {
            return;
        }
        // `id` is in no range, so a range after it starts past it and one
        // before it ends short of it: neither sum below can pass the ends.
        let last = match id.checked_add(1).and_then(|n| self.ranges.remove(&n)) {
            Some(last) => last,
            None => id,
        };
        if let Some((_, end)) = self.ranges.range_mut(..id).next_back() {
            if *end + 1 == id {
                *end = last;
                return;
            }
        }
        self.ranges.insert(id, last);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Against the plain set, for every order of a few ids at both ends of
    /// the range and in the middle.
    #[test]
    fn it_holds_what_a_plain_set_holds_in_touching_free_ranges() {
        let ids = [0, 1, 2, 7, 8, 9, 11, u64::MAX - 1, u64::MAX];
        let mut x = 1u64;
        for _ in 0..5_000 {
            let (mut set, mut plain) = (IdSet::default(), BTreeSet::new());
            for _ in 0..12 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let id = ids[(x % ids.len() as u64) as usize];
                set.insert(id);
                plain.insert(id);
                for probe in ids.iter().chain(&[3, 6, 10, 12, u64::MAX - 2]) {
                    assert_eq!(set.contains(*probe), plain.contains(probe), "{plain:?}");
                }
                let r: Vec<_> = set.ranges.iter().collect();
                assert!(r.iter().all(|(a, b)| a <= b));
                assert!(r.windows(2).all(|w| w[0].1 + 1 < *w[1].0), "{r:?}");
            }
        }
    }

    #[test]
    fn ids_that_count_up_and_close_out_of_order_are_one_range() {
        let mut set = IdSet::default();
        for k in 0..1_000u64 {
            for id in [4 * k + 3, 4 * k, 4 * k + 2, 4 * k + 1] {
                set.insert(id);
            }
        }
        assert_eq!(set.ranges.len(), 1);
    }
}
