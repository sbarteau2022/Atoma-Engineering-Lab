//! Packet MEM-2 (ONE_MIND.md §3.5.6, rules 4 and 5): the restore points on
//! disk have a budget that moves, and what is dropped is a recorded decision.
//!
//! The driver says how many bytes the folder may hold
//! ([`InputEvent::DiskBudget`](crate::InputEvent::DiskBudget)), once before
//! the first spill and again whenever the disk changes. Over the budget the
//! core drops the checkpoint with the lowest priority, and with it every page
//! file no other checkpoint on disk needs, until it is under. The priority is
//! GreedyDual-Size's (Cao and Irani, 1997): `clock + cost / size`, where the
//! cost is the tokens to compute again without the checkpoint, the size is
//! the bytes its going would free, and the clock is the priority of the last
//! one dropped, so an entry nobody asks for ages without a time constant. It
//! is worked out when the checkpoint reaches the disk and each time a request
//! resumes from it, in whole numbers.
//!
//! A run without a budget keeps every file, and decides and records exactly
//! what it did before this packet.
//!
//! Provenance: written in this repository for packet MEM-2, 2026-12-25; the
//! rule from Cao and Irani, "Cost-Aware WWW Proxy Caching Algorithms" (1997).

use super::*;
use crate::types::DiskFile;

/// One token over one byte. A checkpoint of a gigabyte that saves one token
/// still counts for something.
const UNIT: u128 = 1 << 40;

/// Priority, then the order of arrival, then the hash: no two are equal.
type Rank = (u128, u64, BlockHash);

#[derive(Clone, Copy)]
struct Limit {
    bytes: u64,
    page_bytes: u64,
    snapshot_bytes: u64,
}

/// The budget and the order in which checkpoints leave the disk.
#[derive(Default)]
pub(super) struct DiskBudget {
    limit: Option<Limit>,
    clock: u128,
    arrivals: u64,
    ranks: BTreeSet<Rank>,
    rank_of: BTreeMap<BlockHash, Rank>,
    /// The rule this one is measured against: the longest unused goes first.
    #[cfg(test)]
    pub(super) oldest_first: bool,
}

impl DiskBudget {
    fn unrank(&mut self, h: &BlockHash) -> Option<Rank> {
        let r = self.rank_of.remove(h)?;
        self.ranks.remove(&r);
        Some(r)
    }
}

impl SchedulerCore {
    /// The folder may hold `bytes`. Taken only by a run that spills, first
    /// before its first spill (what is on disk is known from then on), and
    /// always with the same two sizes.
    pub(super) fn handle_disk_budget(
        &mut self,
        bytes: u64,
        page_bytes: u64,
        snapshot_bytes: u64,
    ) -> Result<Output, Refusal> {
        let known = self
            .disk
            .limit
            .is_none_or(|l| (l.page_bytes, l.snapshot_bytes) == (page_bytes, snapshot_bytes));
        let in_time = self.disk.limit.is_some()
            || (self.spill_pending.is_empty()
                && self.page_spill_pending.is_empty()
                && self.stats.spilled_snapshots == 0
                && self.stats.spilled_pages == 0);
        if !self.cfg.spill_snapshots || !known || !in_time || page_bytes == 0 || snapshot_bytes == 0
        {
            return Err(Refusal::new(
                RefusalKind::DiskBudget,
                0,
                [bytes, page_bytes, snapshot_bytes],
            ));
        }
        self.disk.limit = Some(Limit {
            bytes,
            page_bytes,
            snapshot_bytes,
        });
        if let Some(t) = self.typed.as_mut() {
            t.pages_on_disk(self.spilled_pages.len());
        }
        Ok(Output::DiskBudget)
    }

    /// Bytes on disk and on their way there, as the budget counts them.
    pub fn disk_bytes(&self) -> u64 {
        let Some(l) = self.disk.limit else { return 0 };
        let pages = (self.spilled_pages.len() + self.page_spill_pending.len()) as u64;
        let snaps = (self.spilled.len() + self.spill_pending.len()) as u64;
        pages
            .saturating_mul(l.page_bytes)
            .saturating_add(snaps.saturating_mul(l.snapshot_bytes))
    }

    /// Drops checkpoints until the folder is within its budget. What is on
    /// its way to the disk is never dropped: its confirm comes back here.
    pub(super) fn fit_disk(&mut self) {
        let Some(l) = self.disk.limit else { return };
        while self.disk_bytes() > l.bytes {
            if let Some(rank) = self.disk.ranks.first().copied() {
                self.disk.clock = rank.0;
                self.drop_disk_snapshot(&rank.2);
                continue;
            }
            // Only pages that cached blocks need are left.
            let Some(h) = self.spilled_pages.keys().next().copied() else {
                return;
            };
            self.drop_page(h);
        }
    }

    /// A checkpoint reached the disk, or a request resumed from it.
    pub(super) fn rank_on_disk(&mut self, h: &BlockHash) {
        let Some(l) = self.disk.limit else { return };
        if !self.spilled.contains(h) {
            return;
        }
        let at = match self.disk.unrank(h) {
            Some(r) => r.1,
            None => {
                self.disk.arrivals += 1;
                self.disk.arrivals
            }
        };
        // Up the chain to the next checkpoint: those tokens are computed
        // again without this one, and the page files met before another
        // checkpoint needs them go with it.
        let (mut blocks, mut alone, mut freed) = (0u64, true, l.snapshot_bytes);
        let (mut next, mut below) = (Some(*h), 0);
        while let Some(b) = next {
            if b != *h && (self.has_checkpoint(&b, true) || self.spill_pending.contains_key(&b)) {
                break;
            }
            // `below` is the child this walk came from, if its page is on
            // disk; any other child on disk keeps the page.
            alone &= self.spilled_children.get(&b).copied().unwrap_or(0) == below
                && !self.cached_children.contains_key(&b);
            blocks += 1;
            let on_disk = self.on_disk(&b).is_some();
            if alone && on_disk {
                freed = freed.saturating_add(l.page_bytes);
            }
            below = u32::from(on_disk);
            next = match (self.blocks_info.get(&b), self.on_disk(&b)) {
                (Some(i), _) => i.parent,
                (None, Some(d)) => d.parent,
                // The chain is broken here (a sequence cached this block's
                // child from a copy of its own after the block was evicted).
                // No request can resume from `h` as things are: first out.
                (None, None) => {
                    blocks = 0;
                    None
                }
            };
        }
        #[cfg(test)]
        if self.disk.oldest_first {
            self.disk.arrivals += 1;
            let rank = (0, self.disk.arrivals, *h);
            self.disk.ranks.insert(rank);
            self.disk.rank_of.insert(*h, rank);
            return;
        }
        let tokens = u128::from(blocks) * u128::from(self.cfg.page_tokens);
        let rank = (
            self.disk
                .clock
                .saturating_add(tokens * UNIT / u128::from(freed)),
            at,
            *h,
        );
        self.disk.ranks.insert(rank);
        self.disk.rank_of.insert(*h, rank);
    }

    /// The page of `h` on disk or on its way there.
    fn on_disk(&self, h: &BlockHash) -> Option<&SpilledBlock> {
        self.spilled_pages
            .get(h)
            .or_else(|| self.page_spill_pending.get(h))
    }

    /// The checkpoint file of `h` goes, and the page files only it needed.
    pub(super) fn drop_disk_snapshot(&mut self, h: &BlockHash) {
        if self.disk.limit.is_none() || !self.spilled.remove(h) {
            return;
        }
        self.disk.unrank(h);
        self.drop_file(*h, DiskFile::Snapshot);
        self.drop_unneeded_pages(Some(*h));
    }

    /// The page file of `h` goes whatever needs it: its block was computed
    /// again or adopted, so its bytes are another writer's.
    pub(super) fn drop_stale_page(&mut self, h: &BlockHash, parent: Option<BlockHash>) {
        if self.disk.limit.is_none() {
            return;
        }
        self.count_page_off_disk(parent);
        self.drop_file(*h, DiskFile::Page);
        self.drop_unneeded_pages(parent);
    }

    /// From `at` up its chain, drops each page file that no checkpoint on
    /// disk, or on its way there, and no cached block needs any more. A page still in the cache
    /// is written again if it is evicted while it belongs to a restore point.
    pub(super) fn drop_unneeded_pages(&mut self, mut at: Option<BlockHash>) {
        if self.disk.limit.is_none() {
            return;
        }
        while let Some(h) = at {
            if self.spilled.contains(&h)
                || self.spill_pending.contains_key(&h)
                || self.spilled_children.contains_key(&h)
                || self.cached_children.contains_key(&h)
            {
                return;
            }
            at = self.drop_page(h);
        }
    }

    /// The page file of `h` goes, if there is one. Answers its parent.
    fn drop_page(&mut self, h: BlockHash) -> Option<BlockHash> {
        let b = self.spilled_pages.remove(&h)?;
        self.count_page_off_disk(b.parent);
        if !self.hash_page.contains_key(&h) {
            if let Some(t) = self.typed.as_mut() {
                t.forget(&h);
            }
        }
        self.drop_file(h, DiskFile::Page);
        b.parent
    }

    fn count_page_off_disk(&mut self, parent: Option<BlockHash>) {
        if let Some(t) = self.typed.as_mut() {
            t.pages_on_disk(self.spilled_pages.len());
        }
        let Some(p) = parent else { return };
        if let Some(n) = self.spilled_children.get_mut(&p) {
            *n -= 1;
            if *n == 0 {
                self.spilled_children.remove(&p);
            }
        }
    }

    pub(super) fn drop_file(&mut self, hash: BlockHash, file: DiskFile) {
        match file {
            DiskFile::Snapshot => self.stats.dropped_snapshots += 1,
            DiskFile::Page => self.stats.dropped_pages += 1,
        }
        self.io.push(IoAction::DropSpilled { hash, file });
        self.pending.push(Decision::SpilledDropped { hash, file });
    }

    pub(super) fn has_disk_budget(&self) -> bool {
        self.disk.limit.is_some()
    }

    /// Every page file is needed, every checkpoint on disk is ranked, the
    /// counts of children are the children's, and nothing but what is in flight is over the budget.
    #[cfg(test)]
    pub(super) fn check_disk(&self) {
        let Some(l) = self.disk.limit else { return };
        let mut children: BTreeMap<BlockHash, u32> = BTreeMap::new();
        for b in self
            .spilled_pages
            .values()
            .chain(self.page_spill_pending.values())
        {
            if let Some(p) = b.parent {
                *children.entry(p).or_default() += 1;
            }
        }
        assert_eq!(children, self.spilled_children, "children on disk");
        let mut cached: BTreeMap<BlockHash, u32> = BTreeMap::new();
        for p in self.blocks_info.values().filter_map(|b| b.parent) {
            *cached.entry(p).or_default() += 1;
        }
        assert_eq!(cached, self.cached_children, "cached children");
        for h in self.spilled_pages.keys() {
            assert!(
                self.spilled.contains(h)
                    || self.spill_pending.contains_key(h)
                    || children.contains_key(h)
                    || self.cached_children.contains_key(h),
                "a page file nothing needs"
            );
        }
        for h in &self.spilled {
            assert!(self.disk.rank_of.contains_key(h), "an unranked checkpoint");
        }
        assert_eq!(self.disk.rank_of.len(), self.spilled.len());
        assert_eq!(self.disk.ranks.len(), self.spilled.len());
        assert!(
            self.disk_bytes() <= l.bytes
                || (self.spilled.is_empty() && self.spilled_pages.is_empty()),
            "over the budget with a file to drop"
        );
    }
}
