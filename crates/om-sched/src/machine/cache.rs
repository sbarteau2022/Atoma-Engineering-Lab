//! The prefix cache and the pools: lookup, pages and checkpoints given out and
//! taken back, eviction.
//!
//! Provenance: see [`crate::machine`].

use super::*;

impl SchedulerCore {
    /// Longest usable cached prefix for `req`: block hashes, pages, snapshot.
    /// `from_disk`: whether a checkpoint on disk may end the hit (stage OFF;
    /// restoring one takes a slot more, see `try_admit`). `chain` holds the
    /// hashes of the prompt's first blocks found so far (`waiting_chains`).
    pub(super) fn lookup(
        &self,
        req: &Request,
        from_disk: bool,
        chain: &mut Vec<BlockHash>,
    ) -> Result<Hit, Fault> {
        if !self.cfg.prefix_cache {
            return Ok((Vec::new(), Vec::new(), HitSnap::None));
        }
        if let Some(t) = &self.typed {
            // Packet DAG-2: by span path, at a planned cut, never past the
            // prompt less one id.
            let recurrent = self.cfg.has_recurrent;
            let hit = t
                .lookup(
                    req.id,
                    &req.prompt,
                    &req.cache_salt,
                    |h, p| self.blocks.page_of(h) == Some(*p) || self.on_disk_only(h),
                    |h| !recurrent || self.has_checkpoint(h, from_disk),
                )
                .map_err(|e| Fault {
                    refusal: inv(InvariantSite::Dag, req.id, 2),
                    cause: Some(e.to_string()),
                })?;
            // The DAG names blocks by span identity; the pages are keyed by
            // the token chain. Every reused block must be the chain of this
            // prompt, or the index has listed a block it does not own.
            let pt = self.cfg.page_tokens as usize;
            let mut parent: Option<&BlockHash> = None;
            for (i, h) in hit.hashes.iter().enumerate() {
                let ids = &req.prompt[i * pt..(i + 1) * pt];
                let salt = t.block_salt(req.id, i as u32, &req.cache_salt);
                if BlockManager::chain_hash(parent, ids, &salt) != *h {
                    return Err(inv(InvariantSite::Dag, req.id, 6).into());
                }
                parent = Some(h);
            }
            let pages = hit.hashes.iter().map(|h| self.blocks.page_of(h)).collect();
            let snap = if recurrent {
                hit.hashes
                    .last()
                    .map_or(HitSnap::None, |h| self.checkpoint(h, from_disk))
            } else {
                HitSnap::None
            };
            return Ok((hit.hashes, pages, snap));
        }
        let pt = self.cfg.page_tokens as usize;
        // At least one prompt token must remain to compute (the step samples).
        let max_blocks = req.prompt.len().saturating_sub(1) / pt;
        let mut hits: Vec<(BlockHash, Option<PageRef>)> = Vec::new();
        // Stage OFF, page runs: past the last cached block the chain goes on
        // through blocks whose pages are on disk only.
        let mut disk = false;
        for (b, ids) in req.prompt.chunks_exact(pt).take(max_blocks).enumerate() {
            if chain.len() == b {
                chain.push(BlockManager::chain_hash(chain.last(), ids, &req.cache_salt));
            }
            let h = chain[b];
            match self.blocks.page_of(&h) {
                Some(p) if !disk => hits.push((h, Some(p))),
                None if self.on_disk_only(&h) => {
                    disk = true;
                    hits.push((h, None));
                }
                _ => break,
            }
        }
        let mut snap = HitSnap::None;
        if self.cfg.has_recurrent {
            // Packet SV-2, ONE_MIND.md §8.4.9. The recurrent group's hit is
            // its deepest stored checkpoint. The page group's hit is the
            // matched prefix. Across groups the hit is the minimum, and a
            // group with no checkpoint contributes 0.
            let mut deepest: Option<u32> = None;
            for (i, (h, _)) in hits.iter().enumerate() {
                if self.has_checkpoint(h, from_disk) {
                    deepest = Some((i as u32) + 1);
                }
            }
            let hit_pages = crate::pages::prefix_hit_pages(&[Some(hits.len() as u32), deepest]);
            hits.truncate(hit_pages as usize);
            snap = hits
                .last()
                .map_or(HitSnap::None, |(h, _)| self.checkpoint(h, from_disk));
        }
        let hashes = hits.iter().map(|(h, _)| *h).collect();
        let pages = hits.iter().map(|(_, p)| *p).collect();
        Ok((hashes, pages, snap))
    }

    /// Stage OFF, page runs. Whether block `h`'s page is on disk and not in
    /// the cache: a hit on it writes it back into a fresh page.
    pub(super) fn on_disk_only(&self, h: &BlockHash) -> bool {
        self.spilled_pages.contains_key(h) && self.blocks.page_of(h).is_none()
    }

    /// Stage OFF, page runs. Block `h`, on disk only, comes back into a
    /// fresh page for `request`'s admission: cached as `register_full_blocks`
    /// caches a computed block (acquired, as a hit page is), relisted in the
    /// typed index, and its bytes asked for ([`IoAction::RestorePage`]).
    pub(super) fn restore_page(&mut self, request: u64, h: BlockHash) -> Result<PageRef, Refusal> {
        let b = self
            .spilled_pages
            .get(&h)
            .cloned()
            .ok_or_else(|| inv(InvariantSite::BlockBookkeeping, request, 8))?;
        if b.parent.is_some_and(|p| self.blocks.page_of(&p).is_none()) {
            // The chain is restored parent first; a parent not cached here
            // is a lookup that skipped a block.
            return Err(inv(InvariantSite::BlockBookkeeping, request, 9));
        }
        let page = self.pop_page()?;
        self.cache_block(h, page, b.parent, b.tokens, b.salt, b.prefix_depth);
        self.blocks.acquire(page);
        self.forget_evicted(&h, false);
        if let Some(m) = self.meta.get_mut(&pkey(page)) {
            m.hits = 1;
        }
        if let Some(t) = self.typed.as_mut() {
            t.relist(&h, page);
        }
        self.stats.restored_pages += 1;
        self.io.push(IoAction::RestorePage { hash: h, page });
        self.pending.push(Decision::PageRestored {
            request,
            hash: h,
            page,
        });
        Ok(page)
    }

    /// Whether block `h` has a checkpoint a hit can resume from: in a slot,
    /// or (stage OFF) on disk.
    pub(super) fn has_checkpoint(&self, h: &BlockHash, from_disk: bool) -> bool {
        self.checkpoint(h, from_disk) != HitSnap::None
    }

    /// Where block `h`'s checkpoint is; a slot is preferred to the disk.
    pub(super) fn checkpoint(&self, h: &BlockHash, from_disk: bool) -> HitSnap {
        match self.snap_cache.get(h) {
            Some(c) => HitSnap::Resident(c.snap),
            None if from_disk && self.spilled.contains(h) => HitSnap::Spilled,
            None => HitSnap::None,
        }
    }

    pub(super) fn pop_page(&mut self) -> Result<PageRef, Refusal> {
        let (index, generation) = self
            .free_pages
            .pop_first()
            .ok_or_else(|| inv(InvariantSite::FreePage, self.free_pages.len() as u64, 0))?;
        Ok(PageRef { index, generation })
    }

    pub(super) fn pop_snap(&mut self) -> Result<SnapRef, Refusal> {
        let (index, generation) = self
            .free_snaps
            .pop_first()
            .ok_or_else(|| inv(InvariantSite::FreeSnapshot, self.free_snaps.len() as u64, 0))?;
        Ok(SnapRef { index, generation })
    }

    pub(super) fn release_cached_snap(&mut self, snap: SnapRef) {
        if let Some(c) = self.snap_cache.values_mut().find(|c| c.snap == snap) {
            c.users = c.users.saturating_sub(1);
            return;
        }
        if let Some(c) = self.prompt_ends.values_mut().find(|c| c.snap == snap) {
            c.users = c.users.saturating_sub(1);
        }
    }

    /// Hands `running[idx]` `missing` free pages.
    pub(super) fn grant_pages(&mut self, idx: usize, missing: usize) -> Result<(), Refusal> {
        if missing == 0 {
            return Ok(());
        }
        let pages = (0..missing)
            .map(|_| self.pop_page())
            .collect::<Result<Vec<_>, _>>()?;
        let seq = &mut self.running[idx];
        seq.pages.extend_from_slice(&pages);
        self.pending.push(Decision::Granted {
            seq: seq.req.id,
            pages,
        });
        Ok(())
    }

    /// Gives back the pages and snapshots of a sequence that no longer runs:
    /// a cached page or checkpoint loses a user, the others are free.
    pub(super) fn release_holdings(&mut self, seq: &Seq) -> Result<(), Refusal> {
        for s in &seq.own_snaps {
            self.free_snaps.insert(skey(*s));
        }
        // Before the pages: a checkpoint in use may not leave with its page.
        if let Some(cur) = seq.snap {
            if !seq.own_snaps.contains(&cur) {
                self.release_cached_snap(cur);
            }
        }
        for &p in &seq.pages {
            if self.blocks.hash_of(p).is_some() {
                self.blocks.release(p);
            } else {
                self.free_pages.insert(pkey(p));
                self.drop_prompt_ends_for_page(p)?;
            }
        }
        Ok(())
    }

    /// Packet SV-2, ONE_MIND.md §8.4.9. A page run takes its checkpoint with it.
    pub(super) fn drop_prompt_ends_for_page(&mut self, page: PageRef) -> Result<(), Refusal> {
        let keys: Vec<BlockHash> = self
            .prompt_ends
            .iter()
            .filter(|(_, c)| c.page == page)
            .map(|(h, _)| *h)
            .collect();
        for h in keys {
            let c = self
                .prompt_ends
                .remove(&h)
                .ok_or_else(|| inv(InvariantSite::CachedSnapshot, 0, 0))?;
            if c.users != 0 {
                return Err(inv(
                    InvariantSite::CachedSnapshot,
                    u64::from(c.snap.index),
                    u64::from(c.users),
                ));
            }
            self.free_snaps.insert(skey(c.snap));
            self.stats.evicted_snapshots += 1;
        }
        Ok(())
    }

    /// Puts a full block into the prefix cache on `page`, last used now.
    pub(super) fn cache_block(
        &mut self,
        hash: BlockHash,
        page: PageRef,
        parent: Option<BlockHash>,
        tokens: Vec<u32>,
        salt: Vec<u8>,
        prefix_depth: u32,
    ) {
        if let Some(p) = parent {
            *self.cached_children.entry(p).or_default() += 1;
            if let Some(pi) = self.blocks_info.get_mut(&p) {
                pi.children += 1;
            }
        }
        self.blocks_info.insert(
            hash,
            BlockInfo {
                parent,
                tokens,
                salt,
                children: 0,
            },
        );
        self.blocks.register_full_block(hash, page);
        self.meta.insert(
            pkey(page),
            PageMeta {
                page,
                hash,
                last_access: self.tick,
                hits: 0,
                prefix_depth,
            },
        );
    }

    /// Evicts until `pages` pages are free or nothing idle is left.
    pub(super) fn free_up(&mut self, pages: usize, class: u8) -> Result<(), Refusal> {
        self.evict_pages(pages.saturating_sub(self.free_pages.len()), class)
    }

    /// Evicts up to `need` refcount-0 cached leaf blocks through the policy. A
    /// parent becomes a candidate once its last cached child is gone. Each
    /// round is one decision record with an outcome per victim, and why the
    /// round ended (finding F12).
    pub(super) fn evict_pages(&mut self, need: usize, class: u8) -> Result<(), Refusal> {
        // Packet MEM-8: under a budget, what costs no resumable page first,
        // and after the leaves the bytes of the slots they gave back.
        let want = self.free_pages.len() + need;
        let first = self.pages_from_bytes(need, false)?;
        self.evict_leaves(need - first, class)?;
        if self.cfg.byte_budget.is_some() && self.free_pages.len() < want {
            self.pages_from_bytes(want - self.free_pages.len(), false)?;
        }
        Ok(())
    }

    fn evict_leaves(&mut self, need: usize, class: u8) -> Result<(), Refusal> {
        let mut left = need;
        while left > 0 {
            let candidates: Vec<PageMeta> = self
                .blocks
                .evictable()
                .into_iter()
                .filter(|(h, _)| {
                    h.and_then(|h| self.blocks_info.get(&h))
                        .is_none_or(|b| b.children == 0)
                })
                .filter_map(|(_, p)| self.meta.get(&pkey(p)).copied())
                .collect();
            let candidates = self.unresumable_first(candidates);
            if candidates.is_empty() {
                self.pending.push(Decision::Evicted {
                    need: left as u32,
                    candidates: 0,
                    victims: Vec::new(),
                    stop: EvictStop::NoCandidates,
                });
                break;
            }
            let ask = left.min(candidates.len());
            let victims = self.policy.evict(&EvictionView {
                need: ask as u32,
                candidates: &candidates,
                now: self.tick,
                page_tokens: self.cfg.page_tokens,
                calibration: &self.calibration,
                class,
            });
            if victims.len() > ask {
                return Err(Refusal::new(
                    RefusalKind::PolicyAnswer,
                    0,
                    [POINT_EVICT, victims.len() as u64, ask as u64],
                ));
            }
            let mut taken: BTreeSet<usize> = BTreeSet::new();
            let mut records = Vec::with_capacity(victims.len());
            let mut evicted = 0usize;
            for v in victims {
                let Some(meta) = candidates.get(v.candidate).copied() else {
                    return Err(Refusal::new(
                        RefusalKind::PolicyAnswer,
                        0,
                        [POINT_EVICT, v.candidate as u64, candidates.len() as u64],
                    ));
                };
                let honoured = v.placement == Placement::Drop;
                if !taken.insert(v.candidate) {
                    records.push(VictimRecord {
                        page: meta.page,
                        hash: meta.hash,
                        requested: v.placement,
                        honoured: false,
                        outcome: VictimOutcome::Duplicate,
                    });
                    continue;
                }
                self.evict_one(meta)?;
                if v.placement == Placement::Host {
                    self.stats.host_placements_dropped += 1;
                }
                records.push(VictimRecord {
                    page: meta.page,
                    hash: meta.hash,
                    requested: v.placement,
                    honoured,
                    outcome: VictimOutcome::Evicted,
                });
                evicted += 1;
            }
            let remaining = left - evicted.min(left);
            let stop = if evicted == 0 {
                EvictStop::NoUsableVictim
            } else if remaining == 0 {
                EvictStop::Satisfied
            } else {
                EvictStop::More
            };
            self.pending.push(Decision::Evicted {
                need: left as u32,
                candidates: candidates.len() as u32,
                victims: records,
                stop,
            });
            if evicted == 0 {
                break;
            }
            left = remaining;
        }
        Ok(())
    }

    /// Evicts up to `need` idle blocks that have cached children, the deepest
    /// first, for a request that runs alone and would end without a page.
    /// Packet MEM-2 found the case: a request that cannot resume from a
    /// cached run (no checkpoint in it) computes its own copy, and the blocks
    /// it adds become children of the cached run. They are in use, so no
    /// block of that run was ever a leaf, and the run stayed until the
    /// request had ended for want of a page. A child whose parent is gone is
    /// not found by a lookup and leaves as any other block does.
    pub(super) fn evict_under_children(&mut self, need: usize) -> Result<(), Refusal> {
        let mut idle: Vec<PageMeta> = self
            .blocks
            .evictable()
            .into_iter()
            .filter_map(|(_, p)| self.meta.get(&pkey(p)).copied())
            .collect();
        idle.sort_by_key(|m| (std::cmp::Reverse(m.prefix_depth), pkey(m.page)));
        let candidates = idle.len();
        idle.truncate(need);
        let mut victims = Vec::with_capacity(idle.len());
        for meta in idle {
            self.evict_one(meta)?;
            victims.push(VictimRecord {
                page: meta.page,
                hash: meta.hash,
                requested: Placement::Drop,
                honoured: true,
                outcome: VictimOutcome::Evicted,
            });
        }
        if !victims.is_empty() {
            self.pending.push(Decision::Evicted {
                need: need as u32,
                candidates: candidates as u32,
                stop: if victims.len() == need {
                    EvictStop::Satisfied
                } else {
                    EvictStop::NoUsableVictim
                },
                victims,
            });
        }
        Ok(())
    }

    /// Stage OFF, page runs (ONE_MIND.md §3.4.5.6 revision 3): a block whose
    /// page belongs to a restore point (it has a checkpoint, or a child's page
    /// went to disk) is spilled, page and checkpoint, instead of thrown away,
    /// and the typed index keeps listing it.
    pub(super) fn evict_one(&mut self, meta: PageMeta) -> Result<(), Refusal> {
        let k = pkey(meta.page);
        let hash = self
            .blocks
            .hash_of(meta.page)
            .ok_or_else(|| inv(InvariantSite::BlockBookkeeping, u64::from(k.0), 0))?;
        let info = self.blocks_info.remove(&hash);
        let spill = self.cfg.spill_snapshots
            && self.disk_takes_one()
            && info.is_some()
            && (self.spilled_pages.contains_key(&hash)
                || self.snap_cache.contains_key(&hash)
                || self.spilled.contains(&hash)
                || self.spill_pending.contains_key(&hash)
                || self.spilled_children.contains_key(&hash));
        self.disk.asked |= spill;
        if !spill {
            if let Some(t) = self.typed.as_mut() {
                t.forget(&hash);
            }
        }
        self.meta.remove(&k);
        self.blocks.forget(meta.page);
        if let Some(pi) = info
            .as_ref()
            .and_then(|i| i.parent)
            .and_then(|p| self.blocks_info.get_mut(&p))
        {
            pi.children = pi.children.saturating_sub(1);
        }
        let parent = info.as_ref().and_then(|i| i.parent);
        if let Some(n) = parent.and_then(|p| self.cached_children.get_mut(&p)) {
            *n -= 1;
            if *n == 0 {
                parent.map(|p| self.cached_children.remove(&p));
            }
        }
        if let Some(c) = self.snap_cache.remove(&hash) {
            if c.users != 0 {
                return Err(inv(
                    InvariantSite::CachedSnapshot,
                    u64::from(c.snap.index),
                    u64::from(c.users),
                ));
            }
            self.free_snaps.insert(skey(c.snap));
            self.stats.evicted_snapshots += 1;
            let worth = self
                .written_below
                .get(&hash)
                .is_none_or(|&d| d >= self.spill_gap)
                || self.spilled_children.get(&hash).is_some_and(|&n| n >= 2);
            if spill
                && !worth
                && !self.spilled.contains(&hash)
                && !self.spill_pending.contains_key(&hash)
            {
                self.states_not_written += 1;
            } else if spill
                && !self.spilled.contains(&hash)
                && !self.spill_pending.contains_key(&hash)
            {
                self.spill_pending.insert(hash, false);
                self.io.push(IoAction::SpillSnapshot { hash, snap: c.snap });
            }
        }
        if let (true, Some(p)) = (spill, parent) {
            let here = self.spilled.contains(&hash) || self.spill_pending.contains_key(&hash);
            let far = if here {
                Some(1)
            } else {
                self.written_below.get(&hash).map(|d| d.saturating_add(1))
            };
            if let Some(far) = far {
                let d = self.written_below.entry(p).or_insert(far);
                *d = far.min(*d);
            }
        }
        if let (true, Some(info)) = (spill, info) {
            if !self.spilled_pages.contains_key(&hash)
                && !self.page_spill_pending.contains_key(&hash)
            {
                // The page is free from here on: the driver copies it out
                // before any step this input planned runs.
                if let Some(p) = info.parent {
                    *self.spilled_children.entry(p).or_insert(0) += 1;
                }
                self.page_spill_pending.insert(
                    hash,
                    SpilledBlock {
                        parent: info.parent,
                        tokens: info.tokens,
                        salt: info.salt,
                        prefix_depth: meta.prefix_depth,
                        stale: false,
                    },
                );
                self.io.push(IoAction::SpillPage {
                    hash,
                    page: meta.page,
                });
            }
        }
        self.drop_unneeded_pages(parent);
        // Packet SV-2, ONE_MIND.md §8.4.9. The page's prompt-end checkpoint goes with it.
        self.drop_prompt_ends_for_page(meta.page)?;
        self.free_pages.insert(k);
        self.stats.evicted_pages += 1;
        self.remember_evicted(meta);
        Ok(())
    }

    /// Remembers an evicted block, forgetting the oldest beyond `page_count`.
    /// Packet SC-1b: with it, its calibration cell and the calibrated
    /// probability read before it is counted; a block pushed out of the memory
    /// settles as not asked again.
    pub(super) fn remember_evicted(&mut self, meta: PageMeta) {
        let hash = meta.hash;
        if let Some(old) = self.evicted_hashes.remove(&hash) {
            // Not reached: a block cached again is forgotten first. Were it
            // reached, the block came back, so it was asked again.
            if let Some(e) = self.evicted_order.remove(&old) {
                self.settle(e, true);
            }
        }
        let at = self.evicted_next;
        self.evicted_next += 1;
        let e = Evicted {
            hash,
            buckets: buckets_of(&meta, self.tick),
            predicted: calibrated_probability(&self.calibration, &meta, self.tick),
            laplace: reuse_probability(&meta, self.tick),
        };
        self.evicted_order.insert(at, e);
        self.evicted_hashes.insert(hash, at);
        while self.evicted_order.len() > self.cfg.page_count as usize {
            if let Some((_, e)) = self.evicted_order.pop_first() {
                self.evicted_hashes.remove(&e.hash);
                self.settle(e, false);
            }
        }
    }

    /// Counts one settled eviction in the calibration and reports it to the
    /// policy.
    pub(super) fn settle(&mut self, e: Evicted, asked_again: bool) {
        self.calibration.settle(e.buckets, asked_again);
        self.policy.settled(&Settled {
            hash: e.hash,
            buckets: e.buckets,
            predicted: e.predicted,
            laplace: e.laplace,
            asked_again,
        });
    }

    /// A block enters the cache again: if it was evicted and is still
    /// remembered, it is forgotten and settles as asked again, and when
    /// `counted` (it was computed again) it is counted as one that was.
    pub(super) fn forget_evicted(&mut self, hash: &BlockHash, counted: bool) {
        if let Some(at) = self.evicted_hashes.remove(hash) {
            if let Some(e) = self.evicted_order.remove(&at) {
                self.settle(e, true);
            }
            if counted {
                self.stats.evicted_reasked_blocks += 1;
            }
        }
    }

    /// The calibration counts settled so far.
    pub fn calibration(&self) -> &ReuseCalibration {
        &self.calibration
    }

    /// Evicts unused cached boundary snapshots (oldest first, ties by hash),
    /// never `keep`. Prompt-end checkpoints are not candidates.
    pub(super) fn evict_snapshots(
        &mut self,
        need: usize,
        keep: Option<&BlockHash>,
    ) -> Result<(), Refusal> {
        // Packet MEM-8: under a budget, bytes not in use come first.
        let need = need - self.slots_from_bytes(need);
        if need == 0 {
            return Ok(());
        }
        let victims: Vec<BlockHash> = if self.cfg.resume_value {
            self.states_given_up(need, keep, false)
        } else {
            let mut idle: Vec<(u64, BlockHash)> = self
                .snap_cache
                .iter()
                .filter(|(h, c)| c.users == 0 && Some(*h) != keep)
                .map(|(h, c)| (c.last_access, *h))
                .collect();
            idle.sort();
            idle.into_iter().take(need).map(|(_, h)| h).collect()
        };
        self.drop_states(need, victims)
    }
}
