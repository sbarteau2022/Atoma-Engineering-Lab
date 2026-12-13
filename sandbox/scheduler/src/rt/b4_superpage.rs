//! B4 item (c): superpage handout and band governor. Pure: no clocks, no I/O.
//!
//! Contract (AMENDMENTS A1b / A2): the block table keeps one entry per base page P0.
//! A superpage S = 2^k * P0 is an allocator property only: the allocator prefers a
//! run of 2^k contiguous free base pages. Mixed tables (fallback base pages after
//! fragmentation, a partial tail run) are valid. Existing table entries never move.

use std::collections::BTreeSet;

/// Lowest maximal run of consecutive free indices with at least `len` members.
/// Returns its first `len` indices, or `None` when no such run exists.
/// `indices` must be ascending; duplicates are skipped.
pub fn lowest_run<I: IntoIterator<Item = u32>>(indices: I, len: u32) -> Option<Vec<u32>> {
    let len = len.max(1) as usize;
    let mut run: Vec<u32> = Vec::new();
    for i in indices {
        match run.last() {
            Some(&last) if i == last => continue,
            Some(&last) if i == last + 1 => run.push(i),
            _ => {
                run.clear();
                run.push(i);
            }
        }
        if run.len() == len {
            return Some(run);
        }
    }
    None
}

/// Number of maximal free runs of length at least `min_len` (fragmentation measure).
pub fn free_runs_at_least(free: &BTreeSet<u32>, min_len: u32) -> usize {
    let mut count = 0;
    let mut len = 0u32;
    let mut prev: Option<u32> = None;
    for &i in free {
        len = match prev {
            Some(p) if i == p + 1 => len + 1,
            _ => 1,
        };
        prev = Some(i);
        if len == min_len.max(1) {
            count += 1;
        }
    }
    count
}

/// Plan `need` base pages for a sequence with superpage length 2^k (in base pages).
/// Takes the lowest free run of `min(2^k, remaining)` pages when one exists; otherwise
/// takes the lowest free page and counts a fallback. Returns (pages, fallbacks).
pub fn plan_pages(free: &mut BTreeSet<u32>, need: usize, k: u32) -> (Vec<u32>, u32) {
    let mut out = Vec::with_capacity(need);
    let mut fallbacks = 0u32;
    while out.len() < need {
        let want = (1usize << k).min(need - out.len()) as u32;
        match lowest_run(free.iter().copied(), want) {
            Some(run) => {
                for &i in &run {
                    free.remove(&i);
                }
                out.extend(run);
            }
            None => {
                fallbacks += 1;
                let i = *free.iter().next().expect("caller checks capacity");
                free.remove(&i);
                out.push(i);
            }
        }
    }
    (out, fallbacks)
}

/// Block table: one entry per base page P0 (token block), in sequence order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SuperpageTable {
    pages: Vec<u32>,
}

impl SuperpageTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append entries (a resize keeps every existing entry in place).
    pub fn extend(&mut self, pages: &[u32]) {
        self.pages.extend_from_slice(pages);
    }

    pub fn len(&self) -> usize {
        self.pages.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    pub fn pages(&self) -> &[u32] {
        &self.pages
    }

    /// P0 walk: the base page and in-page offset holding `token`, for P0 = `p0` tokens.
    pub fn resolve(&self, token: u32, p0: u32) -> Option<(u32, u32)> {
        let block = (token / p0.max(1)) as usize;
        self.pages.get(block).map(|&page| (page, token % p0.max(1)))
    }
}

/// Band governor over superpage exponents k in [k_min, k_max].
///
/// Receipts are step costs. Every `window_n` receipts close a window with its mean cost.
/// The band is best k +- 1, where best k is the k of the lowest window mean seen.
/// Leaving the band for `m_required` consecutive windows moves k one step toward the
/// band; a move starts a cooldown of `cooldown_windows` windows. A fallback (no run for
/// a request) moves k one step down at the next window close, then cool-down.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuperpageGovernor {
    k: u32,
    k_min: u32,
    k_max: u32,
    window_n: u32,
    m_required: u32,
    cooldown_windows: u32,
    seen: u32,
    sum: u64,
    best: Option<(u64, u32)>,
    out_streak: u32,
    cooldown: u32,
    frag: bool,
}

impl SuperpageGovernor {
    pub fn new(k_min: u32, k_max: u32, k_init: u32, window_n: u32, m_required: u32, cooldown_windows: u32) -> Self {
        let k_max = k_max.max(k_min);
        Self {
            k: k_init.clamp(k_min, k_max),
            k_min,
            k_max,
            window_n: window_n.max(1),
            m_required: m_required.max(1),
            cooldown_windows,
            seen: 0,
            sum: 0,
            best: None,
            out_streak: 0,
            cooldown: 0,
            frag: false,
        }
    }

    /// Current superpage exponent: a superpage is 2^k base pages.
    pub fn k(&self) -> u32 {
        self.k
    }

    /// Record one step receipt (its cost).
    pub fn observe(&mut self, cost: u64) {
        self.sum = self.sum.saturating_add(cost);
        self.seen += 1;
        if self.seen == self.window_n {
            let mean = self.sum / u64::from(self.window_n);
            self.seen = 0;
            self.sum = 0;
            self.close_window(mean);
        }
    }

    /// Base pages could not supply a run in this window: the next window close moves k
    /// one step down (no jump), then a cool-down. The caller's per-allocation base-page
    /// fallback is unchanged.
    pub fn fragmented(&mut self) {
        self.frag = true;
    }

    fn close_window(&mut self, mean: u64) {
        match self.best {
            Some((m, _)) if mean >= m => {}
            _ => self.best = Some((mean, self.k)),
        }
        if self.frag {
            self.frag = false;
            self.out_streak = 0;
            if self.k > self.k_min {
                self.k -= 1;
            }
            self.cooldown = self.cooldown_windows;
            return;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            self.out_streak = 0;
            return;
        }
        let best_k = self.best.map_or(self.k, |(_, bk)| bk);
        let lo = best_k.saturating_sub(1).max(self.k_min);
        let hi = (best_k + 1).min(self.k_max);
        if self.k < lo || self.k > hi {
            self.out_streak += 1;
        } else {
            self.out_streak = 0;
        }
        if self.out_streak >= self.m_required {
            self.k = if self.k < lo { self.k + 1 } else { self.k - 1 };
            self.out_streak = 0;
            self.cooldown = self.cooldown_windows;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(v: &[u32]) -> BTreeSet<u32> {
        v.iter().copied().collect()
    }

    #[test]
    fn b4_superpage_mixed_table_after_fragmentation_fallback() {
        // Free pages {0, 2, 3, 5}: no run of 4 and no run of 3 exist, so the first
        // blocks fall back to base pages; the final single page is a run of 1.
        let mut free = set(&[0, 2, 3, 5]);
        let (pages, fallbacks) = plan_pages(&mut free, 4, 2);
        assert_eq!(pages, vec![0, 2, 3, 5]);
        assert_eq!(fallbacks, 3);
        assert!(free.is_empty());
        let mut table = SuperpageTable::new();
        table.extend(&pages);
        assert_eq!(table.len(), 4, "one entry per P0 block, mixed or not");
    }

    #[test]
    fn b4_superpage_partial_tail_superpage() {
        // 9 contiguous free pages, k = 2 (runs of 4), 5 blocks needed: one full run
        // of 4, then a partial tail run of 1 (no fallback).
        let mut free = set(&(0..9).collect::<Vec<u32>>());
        let (pages, fallbacks) = plan_pages(&mut free, 5, 2);
        assert_eq!(pages, vec![0, 1, 2, 3, 4]);
        assert_eq!(fallbacks, 0);
        assert_eq!(free.len(), 4);
    }

    #[test]
    fn b4_superpage_resize_mid_sequence_keeps_old_pages() {
        let mut free = set(&(0..16).collect::<Vec<u32>>());
        let (first, _) = plan_pages(&mut free, 3, 1);
        let mut table = SuperpageTable::new();
        table.extend(&first);
        let before = table.pages().to_vec();
        // Grow mid-sequence with a larger superpage: old entries are untouched.
        let (more, _) = plan_pages(&mut free, 6, 3);
        table.extend(&more);
        assert_eq!(&table.pages()[..before.len()], before.as_slice());
        assert_eq!(table.len(), 9);
        assert_eq!(more, vec![3, 4, 5, 6, 7, 8], "lowest free run of 8 is used, capped by need");
    }

    #[test]
    fn b4_superpage_p0_table_walk_for_any_k() {
        let p0 = 4u32;
        for k in 0..=4u32 {
            let mut free = set(&(0..64).collect::<Vec<u32>>());
            let (pages, _) = plan_pages(&mut free, 10, k);
            let mut table = SuperpageTable::new();
            table.extend(&pages);
            for token in 0..(10 * p0) {
                let (page, off) = table.resolve(token, p0).expect("token inside table");
                assert_eq!(page, pages[(token / p0) as usize], "k = {k}");
                assert_eq!(off, token % p0, "k = {k}");
            }
            assert!(table.resolve(10 * p0, p0).is_none(), "k = {k}");
        }
    }

    #[test]
    fn b4_superpage_governor_one_step_down_on_fragmentation_with_cooldown() {
        // Best window at k = 2. Fragmentation in a window moves k one step down at its close.
        let mut g = SuperpageGovernor::new(0, 4, 2, 1, 2, 1);
        g.observe(100);
        assert_eq!(g.k(), 2);
        g.fragmented();
        assert_eq!(g.k(), 2, "no jump at the fallback itself");
        g.observe(100);
        assert_eq!(g.k(), 1, "one step down at window close");
        let mut seq = Vec::new();
        for _ in 0..3 {
            g.observe(100);
            seq.push(g.k());
        }
        // Cool-down window, then in band (best 2, band [1, 3]): k stays.
        assert_eq!(seq, vec![1, 1, 1]);
    }

    #[test]
    fn b4_superpage_governor_measured_receipts_drive_band() {
        // Best measured window at k = 2 (band [1, 3]). Two fragmented windows step down
        // twice; then m = 2 out-of-band windows step back up one step.
        let mut g = SuperpageGovernor::new(0, 4, 2, 1, 2, 0);
        g.observe(90);
        g.fragmented();
        g.observe(120);
        assert_eq!(g.k(), 1);
        g.fragmented();
        g.observe(120);
        assert_eq!(g.k(), 0);
        g.observe(120);
        assert_eq!(g.k(), 0, "first out-of-band window");
        g.observe(120);
        assert_eq!(g.k(), 1, "second out-of-band window moves one step up");
    }

    #[test]
    fn b4_superpage_governor_respects_cap() {
        let mut g = SuperpageGovernor::new(0, 3, 3, 1, 1, 0);
        for c in (0..20).rev() {
            g.observe(1000 + c);
            assert!(g.k() <= 3);
        }
        assert_eq!(g.k(), 3);
    }

    #[test]
    fn b4_superpage_lowest_run_and_fragmentation_count() {
        assert_eq!(lowest_run([0u32, 1, 4, 5, 6].into_iter(), 3), Some(vec![4, 5, 6]));
        assert_eq!(lowest_run([0u32, 2, 4].into_iter(), 2), None);
        assert_eq!(free_runs_at_least(&set(&[0, 1, 4, 5, 6, 9]), 2), 2);
    }
}
