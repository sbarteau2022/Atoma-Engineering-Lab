//! Packet MEM-2 (ONE_MIND.md §3.5.6, rules 4 and 5): the restore points on
//! disk have a budget that moves, and what is dropped is a recorded decision.
//!
//! The driver says how many bytes the folder may hold
//! ([`InputEvent::DiskBudget`](crate::InputEvent::DiskBudget)), once before
//! the first spill and again whenever the disk changes. Over the budget the
//! core drops the checkpoint that reached the disk or was last resumed from
//! the longest ago, and with it every page file nothing else needs, until it
//! is under. Dropping by cost for each byte (GreedyDual-Size) was built and
//! measured first and lost at the budget fixed beforehand
//! (`evidence/memory-audit/mem2-b3.txt`), so it is not here.
//!
//! A budget that cannot hold one checkpoint and one page writes nothing at
//! all: each file would be dropped by the input that confirms it.
//!
//! A run without a budget keeps every file, and what a driver recorded before
//! this packet replays as it was recorded. (A driver confirms each spill
//! before its next input. For a caller that confirms later, one thing differs
//! without a budget too: a file whose block was computed again meanwhile is
//! not listed. No recorded run has one.)
//!
//! Provenance: written in this repository for packet MEM-2, 2026-12-25.

use super::*;
use crate::types::DiskFile;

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
    uses: u64,
    /// Checkpoints on disk by their last use, and the last use of each.
    by_use: BTreeMap<u64, BlockHash>,
    used: BTreeMap<BlockHash, u64>,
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
            if let Some(h) = self.disk.by_use.values().next().copied() {
                self.drop_disk_snapshot(&h);
                continue;
            }
            // Only pages that cached blocks need are left.
            let Some(h) = self.spilled_pages.keys().next().copied() else {
                return;
            };
            let parent = self.drop_page(h);
            self.drop_unneeded_pages(parent);
        }
    }

    /// A checkpoint reached the disk, or a request resumed from it.
    pub(super) fn used_on_disk(&mut self, h: &BlockHash) {
        if self.disk.limit.is_none() || !self.spilled.contains(h) {
            return;
        }
        self.disk.uses += 1;
        if let Some(old) = self.disk.used.insert(*h, self.disk.uses) {
            self.disk.by_use.remove(&old);
        }
        self.disk.by_use.insert(self.disk.uses, *h);
    }

    /// The checkpoint file of `h` goes, and the page files only it needed.
    pub(super) fn drop_disk_snapshot(&mut self, h: &BlockHash) {
        if self.disk.limit.is_none() || !self.spilled.remove(h) {
            return;
        }
        if let Some(at) = self.disk.used.remove(h) {
            self.disk.by_use.remove(&at);
        }
        self.drop_file(*h, DiskFile::Snapshot);
        self.drop_unneeded_pages(Some(*h));
    }

    /// The page file of `h` goes whatever needs it: its block was computed
    /// again, so its bytes are another writer's.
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
        if self.blocks.page_of(&h).is_none() {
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

    /// Whether the disk may hold a restore point at all.
    pub(super) fn disk_takes_one(&self) -> bool {
        self.disk
            .limit
            .is_none_or(|l| l.bytes >= l.page_bytes.saturating_add(l.snapshot_bytes))
    }

    pub(super) fn has_disk_budget(&self) -> bool {
        self.disk.limit.is_some()
    }

    /// Every page file is needed, every checkpoint on disk has its place in the order, the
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
        if let Some(t) = self.typed.as_ref() {
            t.check_pages_on_disk(self.spilled_pages.len());
        }
        for h in self.spilled_pages.keys() {
            assert!(
                self.spilled.contains(h)
                    || self.spill_pending.contains_key(h)
                    || children.contains_key(h)
                    || self.cached_children.contains_key(h),
                "a page file nothing needs"
            );
        }
        let order: BTreeMap<BlockHash, u64> =
            self.disk.by_use.iter().map(|(at, h)| (*h, *at)).collect();
        assert_eq!(order, self.disk.used, "one place in the order each");
        assert!(
            order.keys().eq(self.spilled.iter()),
            "the order is the disk's"
        );
        assert!(
            self.disk_bytes() <= l.bytes
                || (self.spilled.is_empty() && self.spilled_pages.is_empty()),
            "over the budget with a file to drop"
        );
    }
}

impl SchedulerCore {
    /// Block `h` was computed again: what is on its way to the disk
    /// for it is another writer's. Answers whether its page was.
    pub(super) fn outdate_pending(&mut self, h: &BlockHash, snapshot: bool) -> bool {
        if snapshot {
            if let Some(stale) = self.spill_pending.get_mut(h) {
                *stale = true;
            }
        }
        match self.page_spill_pending.get_mut(h) {
            Some(b) => {
                b.stale = true;
                true
            }
            None => false,
        }
    }

    /// Stage OFF. The driver confirms the evicted checkpoint of block `hash`
    /// is on disk; from now on a lookup counts it as a hit. Only a spill
    /// this core asked for and has not yet been told of is accepted.
    pub(super) fn handle_spilled(&mut self, hash: BlockHash) -> Result<Output, Refusal> {
        let Some(stale) = self.spill_pending.remove(&hash) else {
            return Err(Refusal::of(RefusalKind::SpillNotPending));
        };
        if stale {
            // A checkpoint for this block was written again while the spill
            // was in flight, and may be gone from its slot since: the file
            // is the earlier writer's (see `handle_page_spilled`).
            if self.has_disk_budget() {
                self.drop_file(hash, DiskFile::Snapshot);
                self.drop_unneeded_pages(Some(hash));
            }
            return Ok(Output::Spilled);
        }
        self.spilled.insert(hash);
        self.stats.spilled_snapshots += 1;
        self.pending.push(Decision::SnapshotSpilled { hash });
        self.used_on_disk(&hash);
        Ok(Output::Spilled)
    }

    /// Stage OFF, page runs. The driver confirms the evicted page of block
    /// `hash` is on disk; from now on a lookup's chain may run through it.
    pub(super) fn handle_page_spilled(&mut self, hash: BlockHash) -> Result<Output, Refusal> {
        let Some(b) = self.page_spill_pending.remove(&hash) else {
            return Err(Refusal::of(RefusalKind::PageSpillNotPending));
        };
        if b.stale {
            // Computed again and registered while the spill was in flight:
            // what the driver wrote is the earlier writer's. Not listed as
            // on disk, so a later eviction spills the page over it. (Seeds
            // 1800 and 2964 of the page-run fuzz: such a block evicted again
            // before the confirm was listed with the earlier writer's bytes.)
            if self.blocks.page_of(&hash).is_none() {
                if let Some(t) = self.typed.as_mut() {
                    t.forget(&hash);
                }
            }
            self.drop_stale_page(&hash, b.parent);
            return Ok(Output::PageSpilled);
        }
        self.spilled_pages.insert(hash, b);
        if let Some(t) = self.typed.as_mut() {
            t.page_on_disk();
        }
        self.stats.spilled_pages += 1;
        self.pending.push(Decision::PageSpilled { hash });
        self.drop_unneeded_pages(Some(hash));
        Ok(Output::PageSpilled)
    }
}
