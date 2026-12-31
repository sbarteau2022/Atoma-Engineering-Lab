//! Which waiting request runs next, and which running one makes room.
//!
//! Provenance: see [`crate::machine`].

use super::*;

impl SchedulerCore {
    /// FCFS admission with lazy per-block assignment (no `max_new_tokens`
    /// reservation). Under a policy without an admission order only the front
    /// request is asked and a hold ends the pass (the source's head of line).
    /// Packet SC-2: under a policy with an order ([`Policy::admission_order`]),
    /// the requests it names are asked in its order, a hold moves on to the
    /// next, and the order is asked again after every admission.
    pub(super) fn admit(&mut self) -> Result<(), Refusal> {
        let mut committed_pages = 0usize;
        let mut held: BTreeSet<u64> = BTreeSet::new();
        // Packet SC-7: a request a sequence was preempted for has that
        // sequence's slot, whatever the width. Under a width below what runs
        // (a lowered width preempts nobody), one preemption does not bring
        // the running set under the width, and without this the request
        // would be offered a victim again and again until it did.
        let mut slot_of: Option<u64> = None;
        loop {
            if self.waiting.is_empty() {
                break;
            }
            let over = self.running.len() >= self.width as usize;
            let entries: Vec<WaitingEntry> = self
                .waiting
                .iter()
                .map(|r| WaitingEntry {
                    request: r.id,
                    class: r.lane.class.rank(),
                    requeued: self.requeued.contains(&r.id),
                    overtaken: self.overtaken.get(&r.id).copied().unwrap_or(0),
                })
                .collect();
            let order = self.policy.admission_order(&WaitingView {
                waiting: &entries,
                running: self.running.len() as u32,
                max_running: self.cfg.max_running,
            });
            let Some(order) = order else {
                // Head of line: the front only, a hold ends the pass.
                if over || !self.try_admit(0, &mut committed_pages)? {
                    break;
                }
                continue;
            };
            let mut seen = BTreeSet::new();
            for &i in &order {
                if order.len() > MAX_ADMISSION_WINDOW || i >= entries.len() || !seen.insert(i) {
                    return Err(Refusal::new(
                        RefusalKind::PolicyAnswer,
                        entries.first().map_or(0, |e| e.request),
                        [POINT_ORDER, i as u64, entries.len() as u64],
                    ));
                }
            }
            let Some(&pick) = order.iter().find(|&&i| !held.contains(&entries[i].request)) else {
                break;
            };
            let full = over && slot_of != Some(entries[pick].request);
            if !full && self.try_admit(pick, &mut committed_pages)? {
                slot_of = None;
                continue;
            }
            // Packet SC-2b: not admitted (no slot, or held); the policy may
            // preempt a running sequence for it, and then it is asked again.
            // Packet SC-7: the victim's slot is the request's; a further
            // victim for it is for pages (the view says the slot is free).
            if self.admission_preempt(entries[pick], !full)? {
                if over {
                    slot_of = Some(entries[pick].request);
                }
                continue;
            }
            if full {
                break;
            }
            held.insert(entries[pick].request);
        }
        Ok(())
    }

    /// Asks the policy whether to preempt a running sequence for the waiting
    /// request `w`, and preempts it if so; answers whether it did.
    pub(super) fn admission_preempt(
        &mut self,
        w: WaitingEntry,
        slot_free: bool,
    ) -> Result<bool, Refusal> {
        let candidates: Vec<RunView> = self.running.iter().map(|s| self.run_view(s)).collect();
        let Some(pick) = self.policy.admission_preempt(&AdmissionPreemptView {
            waiting: w,
            candidates: &candidates,
            slot_free,
        }) else {
            return Ok(false);
        };
        let Some(victim) = candidates.get(pick) else {
            return Err(Refusal::new(
                RefusalKind::PolicyAnswer,
                w.request,
                [POINT_ADMIT_PREEMPT, pick as u64, candidates.len() as u64],
            ));
        };
        if self.keeps(victim) {
            return Ok(false);
        }
        self.preempt(pick, w.request)?;
        Ok(true)
    }

    /// Whether the policy's victim stays ([`KEEP_AFTER`]): it is the kept
    /// request, or becomes it here.
    pub(super) fn keeps(&mut self, victim: &RunView) -> bool {
        if self.kept.is_none() && victim.times_preempted >= KEEP_AFTER {
            self.kept = Some(victim.seq_id);
        }
        self.kept == Some(victim.seq_id)
    }

    /// One running sequence as the preemption rules read it.
    pub(super) fn run_view(&self, s: &Seq) -> RunView {
        RunView {
            seq_id: s.req.id,
            pages_held: s.pages.len() as u32,
            generated: s.generated,
            times_preempted: self.times_preempted.get(&s.req.id).copied().unwrap_or(0),
            computed: s.computed,
            steps: s.steps,
            class: s.req.lane.class.rank(),
        }
    }

    /// The running sequences' ids in the order the policy offers them the
    /// step's budget: its take order, else admission order.
    pub(super) fn take_order(&self) -> Result<Vec<u64>, Refusal> {
        let mut order = self.policy_take_order()?;
        // The kept request goes first (a stable sort), so no other one's
        // tokens or rows hold it back.
        if let Some(kept) = self.kept {
            if let Some(pos) = order.iter().position(|&id| id == kept) {
                order[..=pos].rotate_right(1);
            }
        }
        Ok(order)
    }

    pub(super) fn policy_take_order(&self) -> Result<Vec<u64>, Refusal> {
        let entries: Vec<TakeEntry> = self
            .running
            .iter()
            .map(|s| TakeEntry {
                seq_id: s.req.id,
                class: s.req.lane.class.rank(),
            })
            .collect();
        let Some(order) = self.policy.take_order(&TakeOrderView { running: &entries }) else {
            return Ok(entries.iter().map(|e| e.seq_id).collect());
        };
        // A permutation: every index once, in range.
        let fault = |i: usize| {
            Refusal::new(
                RefusalKind::PolicyAnswer,
                entries.first().map_or(0, |e| e.seq_id),
                [POINT_TAKE_ORDER, i as u64, entries.len() as u64],
            )
        };
        if order.len() != entries.len() {
            return Err(fault(order.len()));
        }
        let mut seen = vec![false; entries.len()];
        for &i in &order {
            if i >= entries.len() || seen[i] {
                return Err(fault(i));
            }
            seen[i] = true;
        }
        Ok(order.iter().map(|&i| entries[i].seq_id).collect())
    }

    /// Asks the policy about `waiting[idx]` and admits it if it fits and
    /// the policy admits it; answers whether it was admitted. A hold is
    /// recorded. An admission at `idx > 0` (packet SC-2) is recorded with
    /// its index and counts one overtake for each request ahead of it.
    /// Evicts until the pages and the slots an admission needs are free, as
    /// far as eviction can.
    fn make_room(
        &mut self,
        pages: usize,
        snaps: usize,
        class: u8,
        keep: Option<&BlockHash>,
    ) -> Result<(), Refusal> {
        if self.free_pages.len() < pages {
            self.evict_pages(pages - self.free_pages.len(), class)?;
        }
        if self.free_snaps.len() < snaps {
            self.evict_snapshots(snaps - self.free_snaps.len(), keep)?;
        }
        Ok(())
    }

    pub(super) fn try_admit(
        &mut self,
        idx: usize,
        committed_pages: &mut usize,
    ) -> Result<bool, Refusal> {
        let pt = self.cfg.page_tokens;
        let Some(front) = self.waiting.get(idx) else {
            return Err(inv(InvariantSite::RunningLookup, idx as u64, 7));
        };
        let mut chain = self.waiting_chains.remove(&front.id).unwrap_or_default();
        let mut found = self.lookup(front, true, &mut chain);
        if let Ok((_, _, HitSnap::Spilled)) = &found {
            // Stage OFF. Restoring a checkpoint takes a third slot. When the
            // free slots and the idle cached checkpoints cannot give it,
            // the request would be held for ever (prompt-end checkpoints
            // are not evicted for it; found by the page-run fuzz), so the
            // hit ends at a checkpoint in a slot instead.
            let idle = self.snap_cache.values().filter(|c| c.users == 0).count();
            if self.free_snaps.len() + idle < 3 {
                found = self.lookup(front, false, &mut chain);
            }
        }
        let (hashes, hit_slots, hit_snap) = match found {
            Ok(hit) => hit,
            Err(f) => {
                self.cause = f.cause;
                return Err(f.refusal);
            }
        };
        let (request, prompt_len) = (front.id, front.prompt.len() as u32);
        let class = front.lane.class.rank();
        let was_requeued = self.requeued.contains(&request);
        // Stage OFF, page runs: the resident pages of the hit, and how many
        // of its blocks come back from disk into fresh pages.
        let hit_pages: Vec<PageRef> = hit_slots.iter().flatten().copied().collect();
        let restored_pages = hit_slots.len() - hit_pages.len();
        let hit_tokens = (hit_slots.len() as u32) * pt;
        let first_q = match self.planned_cut(request, hit_tokens, prompt_len) {
            Some(cut) => cut - hit_tokens,
            None => (prompt_len - hit_tokens).min(eff_chunk(&self.cfg)).max(1),
        };
        let need_pages =
            ((hit_tokens + first_q).div_ceil(pt) as usize).saturating_sub(hit_pages.len());
        debug_assert!(need_pages >= restored_pages);
        // Stage OFF: a hit on a spilled checkpoint takes one slot more, the
        // one its bytes are written back into.
        let restore = hit_snap == HitSnap::Spilled && !hit_slots.is_empty();
        let need_snaps = if self.cfg.has_recurrent {
            2 + usize::from(restore)
        } else {
            0
        };
        for &p in &hit_pages {
            self.blocks.acquire(p);
        }
        let total_need_pages = *committed_pages + need_pages;
        let keep = if matches!(hit_snap, HitSnap::Resident(_)) {
            hashes.last().copied()
        } else {
            None
        };
        // Packet MEM-8: under a budget, making room for pages may give a
        // state up, and never the one this request resumes from.
        self.hit_state = keep;
        let made = self.make_room(total_need_pages, need_snaps, class, keep.as_ref());
        self.hit_state = None;
        made?;
        let view = AdmissionView {
            request,
            pages_needed: total_need_pages as u32,
            pages_free: self.free_pages.len() as u32,
            snapshots_needed: need_snaps as u32,
            snapshots_free: self.free_snaps.len() as u32,
            hit_tokens,
            running: self.running.len() as u32,
            max_running: self.cfg.max_running,
            class,
            position: idx as u32,
            requeued: was_requeued,
            prompt_pages: (*committed_pages
                + (prompt_len.div_ceil(pt) as usize).saturating_sub(hit_slots.len())
                + restored_pages) as u32,
        };
        let short = self.free_pages.len() < total_need_pages || self.free_snaps.len() < need_snaps;
        // The policy may hold a request that fits. It may not admit one
        // that does not fit: the core cannot honour that, so it holds.
        if short || self.policy.admission(&view) == Admission::Hold {
            for &p in &hit_pages {
                self.blocks.release(p);
            }
            self.pending.push(Decision::Held {
                request,
                pages_needed: view.pages_needed,
                pages_free: view.pages_free,
                snapshots_needed: view.snapshots_needed,
                snapshots_free: view.snapshots_free,
            });
            if !chain.is_empty() {
                self.waiting_chains.insert(request, chain);
            }
            return Ok(false);
        }
        *committed_pages += need_pages;
        let Some(req) = self.waiting.remove(idx) else {
            return Err(inv(InvariantSite::RunningLookup, request, 1));
        };
        self.requeued.remove(&req.id);
        self.overtaken.remove(&req.id);
        if idx > 0 {
            // Packet SC-2: admitted ahead of `idx` waiting requests.
            for w in self.waiting.iter().take(idx) {
                *self.overtaken.entry(w.id).or_insert(0) += 1;
            }
            self.pending.push(Decision::AdmittedAhead {
                request,
                index: idx as u32,
                class,
            });
        }
        let mut own_snaps = Vec::with_capacity(2);
        for _ in 0..need_snaps - usize::from(restore) {
            own_snaps.push(self.pop_snap()?);
        }
        self.tick += 1;
        for &p in &hit_pages {
            if let Some(m) = self.meta.get_mut(&pkey(p)) {
                m.hits += 1;
                m.last_access = self.tick;
            }
        }
        // Stage OFF, page runs. Each block of the hit that is on disk only
        // comes back into a fresh page, cached as if this request had just
        // computed it; the driver writes its bytes before the step this
        // input plans runs. In chain order, so a parent is cached first.
        let mut hit_pages = Vec::with_capacity(hit_slots.len());
        for (h, slot) in hashes.iter().zip(&hit_slots) {
            let page = match slot {
                Some(p) => *p,
                None => self.restore_page(request, *h)?,
            };
            hit_pages.push(page);
        }
        // Those pages are taken now, not granted later: no longer owed.
        *committed_pages -= restored_pages;
        if restore {
            // Stage OFF. The checkpoint comes back into a fresh slot, cached
            // as if this request's prefix had just computed it; the driver
            // writes its bytes before the step this input plans runs.
            let h = *hashes
                .last()
                .ok_or_else(|| inv(InvariantSite::CachedSnapshot, request, 4))?;
            let page = *hit_pages
                .last()
                .ok_or_else(|| inv(InvariantSite::CachedSnapshot, request, 5))?;
            let slot = self.pop_snap()?;
            self.snap_cache.insert(
                h,
                CachedSnap {
                    snap: slot,
                    users: 0,
                    last_access: self.tick,
                    page,
                },
            );
            self.stats.restored_snapshots += 1;
            self.io.push(IoAction::RestoreSnapshot {
                hash: h,
                snap: slot,
            });
            self.pending.push(Decision::SnapshotRestored {
                request,
                hash: h,
                snap: slot,
            });
        }
        let snap = if self.cfg.has_recurrent && !hit_pages.is_empty() {
            let h = hashes
                .last()
                .ok_or_else(|| inv(InvariantSite::CachedSnapshot, request, 2))?;
            let c = self
                .snap_cache
                .get_mut(h)
                .ok_or_else(|| inv(InvariantSite::CachedSnapshot, request, 3))?;
            c.users += 1;
            c.last_access = self.tick;
            Some(c.snap)
        } else {
            None
        };
        if let Some(t) = self.typed.as_mut() {
            t.record_reuse(request, hit_tokens)
                .map_err(|_| inv(InvariantSite::Dag, request, 4))?;
        }
        if let Some(h) = hashes.last() {
            // Packet MEM-2: a request resumed from it, so its file stays longer.
            self.used_on_disk(h);
        }
        self.stats.admitted += 1;
        self.stats.prefix_hit_tokens += u64::from(hit_tokens);
        self.pending.push(Decision::Admitted {
            request,
            requeued: was_requeued,
            hit_tokens,
            hit_blocks: hit_pages.len() as u32,
            pages_needed: view.pages_needed,
            pages_free: view.pages_free,
            snapshots_needed: view.snapshots_needed,
            snapshots_free: view.snapshots_free,
        });
        self.running.push(Seq {
            tokens: req.prompt.clone(),
            req,
            computed: hit_tokens,
            pages: hit_pages,
            hashes,
            draft_chain: Vec::new(),
            snap,
            own_snaps,
            generated: 0,
            prefix_hit: hit_tokens,
            steps: 0,
            doomed: None,
        });
        Ok(true)
    }

    /// Preempts `running[idx]` by recompute: releases its pages and snapshots
    /// and requeues it at the front of `waiting` with all tokens generated so
    /// far.
    pub(super) fn preempt(&mut self, idx: usize, for_seq: u64) -> Result<(), Refusal> {
        let seq = self.running.remove(idx);
        let id = seq.req.id;
        let pages_freed = seq.pages.len() as u32;
        self.release_holdings(&seq)?;
        let off = self
            .generated_offset
            .get_mut(&id)
            .ok_or_else(|| inv(InvariantSite::RequestMaps, id, 1))?;
        *off += seq.generated;
        let times = {
            let t = self.times_preempted.entry(id).or_insert(0);
            *t += 1;
            *t
        };
        let remaining = seq.req.max_new_tokens.saturating_sub(seq.generated).max(1);
        self.requeued.insert(id);
        self.stats.preempted_tokens += u64::from(seq.computed);
        self.pending.push(Decision::Preempted {
            victim: id,
            for_seq,
            pages_freed,
            snapshots_freed: seq.own_snaps.len() as u32,
            generated: seq.generated,
            times,
        });
        self.waiting.push_front(Request {
            id,
            prompt: seq.tokens,
            max_new_tokens: remaining,
            sampling: seq.req.sampling,
            stop_tokens: seq.req.stop_tokens,
            cache_salt: seq.req.cache_salt,
            deadline: seq.req.deadline,
            lane: seq.req.lane,
        });
        self.stats.preemptions += 1;
        Ok(())
    }
}
