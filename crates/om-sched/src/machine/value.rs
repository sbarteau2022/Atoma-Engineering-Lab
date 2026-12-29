//! Packet MEM-8 (ONE_MIND.md §3.5.6, evidence/memory-audit/PREREG-MEM-8.txt):
//! which recurrent state is given up first, and one budget of bytes over the
//! pages and the states.
//!
//! Provenance: written in this repository; no outside code. The thinning by
//! gap is the idea of binomial checkpointing (Griewank 1992), applied here to
//! the states of a prefix cache.

use super::*;
use crate::ByteBudget;

impl SchedulerCore {
    /// Under `resume_value`, of the leaves offered for eviction only those no
    /// prompt can resume from, while there is one: a leaf has no cached block
    /// below it, so with no state at it, in a slot or on disk, and no page of
    /// a child on disk, a recurrent model's prompt that reaches it resumes
    /// above it and computes it again.
    pub(super) fn unresumable_first(&self, candidates: Vec<PageMeta>) -> Vec<PageMeta> {
        if !self.cfg.resume_value {
            return candidates;
        }
        let dead: Vec<PageMeta> = candidates
            .iter()
            .filter(|m| self.unresumable(&m.hash))
            .copied()
            .collect();
        if dead.is_empty() {
            candidates
        } else {
            dead
        }
    }

    fn unresumable(&self, h: &BlockHash) -> bool {
        !self.has_checkpoint(h, true)
            && !self.spill_pending.contains_key(h)
            && self.spilled_children.get(h).is_none_or(|&n| n == 0)
    }

    /// Up to `need` idle cached states in the order they are given up, never
    /// `keep`; with `covered_only`, none that ends a chain. A state is
    /// covered when a cached state lies below it on some chain; its gap is
    /// the pages from the nearest cached state above it (or from the start)
    /// to it. A covered state costs a prompt that parts from the chain just
    /// below it that gap computed again and nothing else, so the covered one
    /// of the least gap goes first, ties to the oldest use, then the hash.
    /// With no idle covered state, the idle one of the oldest use goes: the
    /// end of a chain no request stands on. Giving one up closes its gap into
    /// those below it, so the next choice counts it.
    pub(super) fn states_given_up(
        &self,
        need: usize,
        keep: Option<&BlockHash>,
        covered_only: bool,
    ) -> Vec<BlockHash> {
        // For each cached state: the cached state above it and its gap.
        let mut above: BTreeMap<BlockHash, (Option<BlockHash>, u64)> = BTreeMap::new();
        let mut below: BTreeMap<BlockHash, Vec<BlockHash>> = BTreeMap::new();
        for h in self.snap_cache.keys() {
            let mut gap = 1u64;
            let mut at = self.blocks_info.get(h).and_then(|b| b.parent);
            let up = loop {
                match at {
                    Some(p) if self.snap_cache.contains_key(&p) => break Some(p),
                    Some(p) => {
                        gap += 1;
                        at = self.blocks_info.get(&p).and_then(|b| b.parent);
                    }
                    None => break None,
                }
            };
            above.insert(*h, (up, gap));
            if let Some(up) = up {
                below.entry(up).or_default().push(*h);
            }
        }
        let idle = |h: &BlockHash| {
            self.snap_cache.get(h).is_some_and(|c| c.users == 0)
                && Some(h) != keep
                && Some(h) != self.hit_state.as_ref()
        };
        let used = |h: &BlockHash| self.snap_cache.get(h).map_or(0, |c| c.last_access);
        let mut out = Vec::with_capacity(need);
        while out.len() < need {
            let covered = above
                .iter()
                .filter(|(h, _)| idle(h) && below.get(*h).is_some_and(|b| !b.is_empty()))
                .map(|(h, (_, gap))| (*gap, used(h), *h))
                .min();
            let ends = || {
                let all = above.keys().filter(|h| idle(h));
                all.map(|h| (0, used(h), *h))
                    .min()
                    .filter(|_| !covered_only)
            };
            let Some((_, _, h)) = covered.or_else(ends) else {
                break;
            };
            let (up, gap) = above.remove(&h).unwrap_or((None, 0));
            let under = below.remove(&h).unwrap_or_default();
            for u in &under {
                if let Some(a) = above.get_mut(u) {
                    *a = (up, a.1 + gap);
                }
            }
            if let Some(up) = up {
                let list = below.entry(up).or_default();
                list.retain(|x| *x != h);
                list.extend(under);
            }
            out.push(h);
        }
        out
    }

    /// The bytes of the budget not in use, or `None` with no budget.
    pub(super) fn bytes_left(&self) -> Option<(ByteBudget, u64)> {
        let b = self.cfg.byte_budget?;
        let pages = (self.all_pages - self.held_pages.len()) as u64;
        let states = (self.all_snaps - self.held_snaps.len()) as u64;
        let used = pages * b.page_bytes + states * b.state_bytes;
        Some((b, b.bytes.saturating_sub(used)))
    }

    /// The pages one request alone can hold: the pool, or under a budget
    /// what its bytes hold beside three states of every running sequence
    /// (its own two and the cached one it resumed from).
    pub(super) fn most_pages(&self) -> u64 {
        let all = self.all_pages as u64;
        match self.cfg.byte_budget {
            None => all,
            Some(b) => {
                let states = 3 * u64::from(self.cfg.max_running) * b.state_bytes;
                all.min(b.bytes.saturating_sub(states) / b.page_bytes)
            }
        }
    }

    /// Under a budget, takes pages and slots out of use at open until what
    /// is left fits it: every slot but two for each running sequence, then
    /// pages from the top.
    pub(super) fn hold_back_at_open(&mut self) {
        let Some(b) = self.cfg.byte_budget else {
            return;
        };
        let keep = 2 * self.cfg.max_running as usize;
        while self.free_snaps.len() > keep {
            if let Some(s) = self.free_snaps.pop_last() {
                self.held_snaps.insert(s);
            }
        }
        let states = self.free_snaps.len() as u64 * b.state_bytes;
        let pages = (b.bytes.saturating_sub(states) / b.page_bytes) as usize;
        while self.free_pages.len() > pages {
            if let Some(p) = self.free_pages.pop_last() {
                self.held_pages.insert(p);
            }
        }
    }

    /// The free slots kept as slots under a budget: two for each sequence
    /// that may still start. A running one holds its own two.
    fn slots_kept(&self) -> usize {
        2 * (self.cfg.max_running as usize).saturating_sub(self.running.len())
    }

    /// Under a budget, up to `need` more free pages without evicting a page
    /// a prompt can resume from; returns how many. In order: bytes not in
    /// use; a free slot beyond those kept, given back for its bytes; and,
    /// while no leaf waits that nothing can resume from, an idle covered
    /// state, given up for the pages its bytes hold. With `last_resort`, for
    /// a request that runs alone and would end without a page, any idle
    /// state goes, so that the request has every page `most_pages` counts.
    pub(super) fn pages_from_bytes(
        &mut self,
        need: usize,
        last_resort: bool,
    ) -> Result<usize, Refusal> {
        let mut got = 0;
        while got < need {
            let Some((b, left)) = self.bytes_left() else {
                break;
            };
            if left >= b.page_bytes {
                let Some(p) = self.held_pages.pop_first() else {
                    break;
                };
                self.free_pages.insert(p);
                got += 1;
                continue;
            }
            if self.free_snaps.len() > self.slots_kept() {
                if let Some(s) = self.free_snaps.pop_last() {
                    self.held_snaps.insert(s);
                    continue;
                }
            }
            let leaf_to_drop = self.blocks.evictable().into_iter().any(|(h, _)| {
                h.is_some_and(|h| {
                    self.blocks_info.get(&h).is_none_or(|b| b.children == 0) && self.unresumable(&h)
                })
            });
            if leaf_to_drop && !last_resort {
                break;
            }
            let victims = self.states_given_up(1, None, !last_resort);
            if victims.is_empty() {
                break;
            }
            self.drop_states(1, victims)?;
            // Its slot goes out of use: the bytes are pages from here on.
            if let Some(s) = self.free_snaps.pop_last() {
                self.held_snaps.insert(s);
            }
        }
        Ok(got)
    }

    /// Under a budget, up to `need` more free slots from bytes not in use and
    /// from free pages given back for their bytes; returns how many.
    pub(super) fn slots_from_bytes(&mut self, need: usize) -> usize {
        let mut got = 0;
        while got < need && !self.held_snaps.is_empty() {
            let Some((b, left)) = self.bytes_left() else {
                break;
            };
            if left >= b.state_bytes {
                if let Some(s) = self.held_snaps.pop_first() {
                    self.free_snaps.insert(s);
                    got += 1;
                }
                continue;
            }
            let Some(p) = self.free_pages.pop_last() else {
                break;
            };
            self.held_pages.insert(p);
        }
        got
    }

    /// Takes the named states out of the cache and frees their slots; one
    /// decision record.
    pub(super) fn drop_states(
        &mut self,
        need: usize,
        victims: Vec<BlockHash>,
    ) -> Result<(), Refusal> {
        let mut evicted = Vec::new();
        for h in victims {
            let c = self
                .snap_cache
                .remove(&h)
                .ok_or_else(|| inv(InvariantSite::CachedSnapshot, 0, 0))?;
            self.free_snaps.insert(skey(c.snap));
            self.stats.evicted_snapshots += 1;
            if self.cfg.spill_snapshots
                && self.disk_takes_one()
                && !self.spilled.contains(&h)
                && !self.spill_pending.contains_key(&h)
            {
                // Stage OFF. The slot is free from here on, so the driver
                // copies it out before any step this input planned runs.
                self.disk.asked = true;
                self.spill_pending.insert(h, false);
                self.io.push(IoAction::SpillSnapshot {
                    hash: h,
                    snap: c.snap,
                });
            }
            evicted.push(h);
        }
        self.pending.push(Decision::SnapshotsEvicted {
            need: need as u32,
            evicted,
        });
        Ok(())
    }
}
