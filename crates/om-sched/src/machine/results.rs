//! The engine's result for a step, and how a request ends.
//!
//! Provenance: see [`crate::machine`].

use super::*;

impl SchedulerCore {
    /// Registers every block of `running[idx]` that became full. Returns
    /// whether the last of them was registered to this sequence's page (`false`
    /// when none became full; it ends at `computed` only if `computed` is a
    /// page edge), and how many blocks were registered.
    pub(super) fn register_full_blocks(&mut self, idx: usize) -> Result<(bool, u32), Refusal> {
        let pt = self.cfg.page_tokens as usize;
        let mut last_registered_here = false;
        let mut count = 0u32;
        loop {
            let seq = &self.running[idx];
            let b = seq.hashes.len();
            if (b + 1) * pt > seq.computed as usize {
                break;
            }
            let block = seq
                .tokens
                .get(b * pt..(b + 1) * pt)
                .ok_or_else(|| inv(InvariantSite::BlockBookkeeping, seq.req.id, 1))?;
            let salt = match &self.typed {
                Some(t) => t.block_salt(seq.req.id, b as u32, &seq.req.cache_salt),
                None => Cow::Borrowed(&seq.req.cache_salt[..]),
            };
            let h = BlockManager::chain_hash(seq.hashes.last(), block, &salt);
            let page = *seq
                .pages
                .get(b)
                .ok_or_else(|| inv(InvariantSite::BlockBookkeeping, seq.req.id, 2))?;
            // Packet MEM-7: under the typed index only a page it lists is kept.
            let (id, computed) = (seq.req.id, seq.computed);
            let read = match &self.typed {
                Some(t) if self.cfg.prefix_index == PrefixIndex::Dag => {
                    t.lists(id, b as u32, computed)
                }
                _ => true,
            };
            let ok =
                read && self.blocks.page_of(&h).is_none() && self.blocks.hash_of(page).is_none();
            if ok {
                let parent = seq.hashes.last().copied();
                let tokens = block.to_vec();
                let salt = salt.into_owned();
                self.tick += 1;
                self.cache_block(h, page, parent, tokens, salt, b as u32);
                self.blocks.acquire(page);
                self.forget_evicted(&h, true);
                count += 1;
            }
            last_registered_here = ok;
            if ok {
                // Stage OFF: computed again rather than restored. What is on
                // disk for `h`, page and checkpoint, may be another writer's
                // (the page-run fuzz found pages and checkpoints written by
                // decode steps, which the writer rule
                // keeps out of the typed index), so both are dropped, the
                // listing of the spilled page gives way to this one, and a
                // later eviction spills what this writer computed.
                // Packet MEM-2: under a budget both files are deleted too.
                let on_disk = self.spilled_pages.remove(&h).is_some();
                // A spill still waiting for its confirm keeps its listing too
                // (`evict_one` skips `forget` when it spills); it is marked,
                // and its confirm lists nothing.
                if on_disk | self.outdate_pending(&h, true) {
                    if let Some(t) = self.typed.as_mut() {
                        t.forget(&h);
                    }
                }
                if on_disk {
                    self.drop_stale_page(&h, self.running[idx].hashes.last().copied());
                }
                self.drop_disk_snapshot(&h);
                self.spilled.remove(&h);
            }
            if let Some(t) = self.typed.as_mut() {
                t.note_block(id, b as u32, h, page, ok, computed)
                    .map_err(|_| inv(InvariantSite::Dag, id, 7))?;
            }
            self.running[idx].hashes.push(h);
        }
        Ok((last_registered_here, count))
    }

    /// Releases everything `running[idx]` holds and produces its completion.
    pub(super) fn finish(
        &mut self,
        idx: usize,
        reason: FinishReason,
    ) -> Result<Completion, Refusal> {
        let seq = self.running.remove(idx);
        let id = seq.req.id;
        let orig_len = self.forget_request(id)?;
        self.release_holdings(&seq)?;
        self.stats.finished += 1;
        let tokens = seq
            .tokens
            .get(orig_len..)
            .ok_or_else(|| inv(InvariantSite::RequestMaps, id, 4))?
            .to_vec();
        self.pending.push(Decision::Finished {
            request: id,
            reason,
            generated: tokens.len() as u32,
            steps: seq.steps,
            pages_released: seq.pages.len() as u32,
            snapshots_released: seq.own_snaps.len() as u32,
        });
        if matches!(reason, FinishReason::Cancelled | FinishReason::Deadline) {
            self.stats.cancelled += u64::from(seq.doomed.is_none());
        }
        Ok(Completion {
            id,
            tokens,
            reason,
            prefix_hit_tokens: seq.prefix_hit,
            steps: seq.steps,
        })
    }

    /// Drops what is kept by id for a request that ends, and returns the
    /// length of the prompt it came with.
    pub(super) fn forget_request(&mut self, id: u64) -> Result<usize, Refusal> {
        self.requeued.remove(&id);
        self.overtaken.remove(&id);
        self.waiting_chains.remove(&id);
        self.edges.remove(&id);
        self.generated_offset.remove(&id);
        self.times_preempted.remove(&id);
        if self.kept == Some(id) {
            self.kept = None;
        }
        if let Some(t) = self.typed.as_mut() {
            t.remove(id);
        }
        self.orig_prompt_len
            .remove(&id)
            .ok_or_else(|| inv(InvariantSite::RequestMaps, id, 3))
    }

    /// Finishes `waiting[pos]` (a queued or a preempted request) without
    /// running it.
    pub(super) fn finish_waiting(
        &mut self,
        pos: usize,
        reason: FinishReason,
    ) -> Result<Completion, Refusal> {
        let req = self
            .waiting
            .remove(pos)
            .ok_or_else(|| inv(InvariantSite::RunningLookup, pos as u64, 6))?;
        let id = req.id;
        let orig_len = self.forget_request(id)?;
        let tokens = req
            .prompt
            .get(orig_len..)
            .ok_or_else(|| inv(InvariantSite::RequestMaps, id, 6))?
            .to_vec();
        self.stats.finished += 1;
        self.stats.cancelled += 1;
        self.pending.push(Decision::Finished {
            request: id,
            reason,
            generated: tokens.len() as u32,
            steps: 0,
            pages_released: 0,
            snapshots_released: 0,
        });
        Ok(Completion {
            id,
            tokens,
            reason,
            prefix_hit_tokens: 0,
            steps: 0,
        })
    }

    /// The step in flight must be `plan_id`, or the refusal names why not.
    pub(super) fn check_in_flight(&self, plan_id: u64) -> Result<&InFlight, Refusal> {
        match self.in_flight.front() {
            None => Err(if self.last_completed == Some(plan_id) {
                Refusal::new(RefusalKind::PlanAlreadyCompleted, 0, [plan_id, 0, 0])
            } else {
                Refusal::new(RefusalKind::NoStepInFlight, 0, [plan_id, 0, 0])
            }),
            Some(f) if f.plan_id != plan_id => Err(if self.last_completed == Some(plan_id) {
                Refusal::new(RefusalKind::PlanAlreadyCompleted, 0, [plan_id, 0, 0])
            } else {
                Refusal::new(RefusalKind::PlanIdMismatch, 0, [plan_id, f.plan_id, 0])
            }),
            Some(f) => Ok(f),
        }
    }

    /// Validates a whole result set against the step in flight without
    /// changing anything (finding F4). Source `complete_step`, 1484-1500, and
    /// the checks that the source made while applying (1555-1560), moved in
    /// front of the first change.
    pub(super) fn validate_result(&self, result: &StepResult) -> Result<(), Refusal> {
        let flight = self.check_in_flight(result.plan_id)?;
        let mut by_id: BTreeMap<u64, &SeqResult> = BTreeMap::new();
        for row in &result.seqs {
            if by_id.insert(row.seq_id, row).is_some() {
                return Err(Refusal::new(
                    RefusalKind::ResultSetMismatch,
                    0,
                    [
                        result.seqs.len() as u64,
                        flight.entries.len() as u64,
                        row.seq_id,
                    ],
                ));
            }
        }
        if by_id.len() != flight.entries.len() {
            return Err(Refusal::new(
                RefusalKind::ResultSetMismatch,
                0,
                [result.seqs.len() as u64, flight.entries.len() as u64, 0],
            ));
        }
        let mut expected_status = RT_OK;
        for e in &flight.entries {
            let Some(row) = by_id.get(&e.seq_id) else {
                return Err(Refusal::new(
                    RefusalKind::ResultSetMismatch,
                    0,
                    [
                        result.seqs.len() as u64,
                        flight.entries.len() as u64,
                        e.seq_id,
                    ],
                ));
            };
            if row.status != RT_OK {
                if expected_status == RT_OK {
                    expected_status = row.status;
                }
                continue;
            }
            let Some(tokens) = result.tokens_of(row) else {
                return Err(Refusal::new(
                    RefusalKind::ResultTokensOutside,
                    e.seq_id,
                    [
                        u64::from(row.token_offset),
                        u64::from(row.token_count),
                        result.tokens.len() as u64,
                    ],
                ));
            };
            let accepted = row.accepted_drafts as usize;
            if tokens.len() != accepted + 1 {
                return Err(Refusal::new(
                    RefusalKind::ResultTokens,
                    e.seq_id,
                    [
                        u64::from(row.token_count),
                        u64::from(row.accepted_drafts),
                        0,
                    ],
                ));
            }
            // Packet B1-LANE: the tokens a verify pass returns before its own
            // are the drafts it accepted, in order.
            if accepted > e.drafts.len() {
                return Err(Refusal::new(
                    RefusalKind::ResultDrafts,
                    e.seq_id,
                    [accepted as u64, e.drafts.len() as u64, 0],
                ));
            }
            if let Some(j) = (0..accepted).find(|&j| tokens[j] != e.drafts[j]) {
                return Err(Refusal::new(
                    RefusalKind::ResultDrafts,
                    e.seq_id,
                    [accepted as u64, e.drafts.len() as u64, j as u64],
                ));
            }
            let last = tokens[accepted];
            if last >= self.cfg.vocab_size {
                return Err(Refusal::new(
                    RefusalKind::ResultTokenOutOfVocab,
                    e.seq_id,
                    [u64::from(last), u64::from(self.cfg.vocab_size), 0],
                ));
            }
        }
        if result.status != expected_status {
            return Err(Refusal::new(
                RefusalKind::StatusInconsistent,
                0,
                [
                    result.status as u32 as u64,
                    expected_status as u32 as u64,
                    0,
                ],
            ));
        }
        Ok(())
    }

    pub(super) fn handle_step_result(&mut self, result: StepResult) -> Result<Output, Refusal> {
        self.validate_result(&result)?;
        let Some(flight) = self.in_flight.pop_front() else {
            return Err(inv(InvariantSite::RunningLookup, result.plan_id, 7));
        };
        self.observe_width(&flight, &result);
        let by_id: BTreeMap<u64, &SeqResult> = result.seqs.iter().map(|r| (r.seq_id, r)).collect();
        let mut done = Vec::new();
        let mut abnormal = false;
        let (mut tokens_out, mut blocks_cached, mut snapshots_cached) = (0u32, 0u32, 0u32);
        for e in &flight.entries {
            let idx = self
                .running
                .iter()
                .position(|s| s.req.id == e.seq_id)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, e.seq_id, 8))?;
            let row = by_id
                .get(&e.seq_id)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, e.seq_id, 9))?;
            let later = self.is_in_flight(e.seq_id);
            if let Some(reason) = self.running[idx].doomed {
                if !later {
                    done.push(self.finish(idx, reason)?);
                    abnormal = true;
                }
                continue;
            }
            if row.status != RT_OK {
                if later {
                    self.running[idx].doomed = Some(FinishReason::Engine(row.status));
                    self.stats.late_finishes += 1;
                } else {
                    done.push(self.finish(idx, FinishReason::Engine(row.status))?);
                    abnormal = true;
                }
                continue;
            }
            let row_tokens = result
                .tokens_of(row)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, e.seq_id, 10))?;
            let accepted = row.accepted_drafts as usize;
            let token = *row_tokens
                .get(accepted)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, e.seq_id, 10))?;
            {
                let seq = &mut self.running[idx];
                if seq.generated == 0 {
                    self.stats.prefill_tokens += u64::from(e.query_len);
                } else {
                    self.stats.decode_tokens += u64::from(e.query_len);
                }
                // Packet B1-LANE: accepted drafts are generated tokens whose
                // K/V this step wrote; the step's own token stays pending.
                seq.tokens.extend_from_slice(&row_tokens[..accepted]);
                seq.generated += accepted as u32;
                seq.computed += e.query_len + accepted as u32;
                seq.steps += 1;
                tokens_out += accepted as u32;
            }
            if let Some(out) = e.out {
                if let Some(p) = self.running[idx].snap {
                    if !self.running[idx].own_snaps.contains(&p) {
                        self.release_cached_snap(p);
                    }
                }
                self.running[idx].snap = Some(out);
            }
            if self.cfg.prefix_cache {
                let (boundary_registered, n) = self.register_full_blocks(idx)?;
                blocks_cached += n;
                if let Some(t) = self.typed.as_mut() {
                    let s = &self.running[idx];
                    t.progress(e.seq_id, s.computed, &s.tokens, &s.req.cache_salt)
                        .map_err(|_| inv(InvariantSite::Dag, e.seq_id, 5))?;
                }
                let seq = &self.running[idx];
                let at_boundary = seq.computed.is_multiple_of(self.cfg.page_tokens)
                    && seq.hashes.len() as u32 * self.cfg.page_tokens == seq.computed;
                let stride = self.cfg.checkpoint_stride.unwrap_or(0);
                let depth = seq.hashes.len() as u32;
                // Packet SV-2, ONE_MIND.md §8.4.9. A checkpoint every `stride`
                // pages, not every page. Stride 1 is the source tests' choice.
                let at_stride = stride > 0 && depth > 0 && depth.is_multiple_of(stride);
                let edge =
                    self.cfg.has_recurrent && boundary_registered && at_boundary && at_stride;
                if edge && self.cfg.resume_value && self.free_snaps.is_empty() {
                    // Packet MEM-8: this edge is where the prompt's next turn
                    // resumes, so an older state gives its slot up for it.
                    self.evict_snapshots(1, None)?;
                }
                let seq = &self.running[idx];
                if edge && !self.free_snaps.is_empty() {
                    // Align mode: keep this boundary state for future prefix hits.
                    let h = *seq
                        .hashes
                        .last()
                        .ok_or_else(|| inv(InvariantSite::BlockBookkeeping, e.seq_id, 3))?;
                    let cur = seq
                        .snap
                        .ok_or_else(|| inv(InvariantSite::OwnedSnapshot, e.seq_id, 2))?;
                    let fresh = self.pop_snap()?;
                    let page = *self.running[idx]
                        .pages
                        .get(self.running[idx].hashes.len().saturating_sub(1))
                        .ok_or_else(|| inv(InvariantSite::BlockBookkeeping, e.seq_id, 4))?;
                    let slot = self.running[idx]
                        .own_snaps
                        .iter()
                        .position(|s| *s == cur)
                        .ok_or_else(|| inv(InvariantSite::OwnedSnapshot, e.seq_id, 3))?;
                    self.running[idx].own_snaps[slot] = fresh;
                    self.tick += 1;
                    // Stage OFF: a checkpoint on disk for `h` is another
                    // writer's (its pages were computed again here, so the
                    // writer rule may not hold for it); this one replaces it
                    // and is the one a later eviction spills.
                    self.drop_disk_snapshot(&h);
                    self.spilled.remove(&h);
                    if let Some(stale) = self.spill_pending.get_mut(&h) {
                        *stale = true;
                    }
                    self.snap_cache.insert(
                        h,
                        CachedSnap {
                            snap: cur,
                            users: 1,
                            last_access: self.tick,
                            page,
                        },
                    );
                    self.stats.cached_snapshots += 1;
                    snapshots_cached += 1;
                }
                // Packet SV-2, ONE_MIND.md §8.4.9. LMCache unfull chunk: if the
                // prompt length is not a multiple of the stride, also keep a
                // checkpoint at the prompt end. A rule, not a tuned constant.
                // When the prompt ends on a stride boundary, `unfull` is false
                // and the boundary checkpoint above is the only one.
                // Packet MEM-6: only to replay a record made before it. No
                // lookup ever read these states.
                let stride = self.cfg.checkpoint_stride.unwrap_or(0);
                let page_tokens = self.cfg.page_tokens;
                let chunk = stride.saturating_mul(page_tokens);
                let prompt_len = self.orig_prompt_len.get(&e.seq_id).copied().unwrap_or(0) as u32;
                let unfull = self.cfg.prompt_end_states
                    && self.cfg.has_recurrent
                    && chunk > 0
                    && !prompt_len.is_multiple_of(chunk);
                if unfull && self.running[idx].computed == prompt_len && !self.free_snaps.is_empty()
                {
                    let page_i = (prompt_len as usize).saturating_sub(1) / page_tokens as usize;
                    let page = self.running[idx].pages.get(page_i).copied();
                    let salt = self.running[idx].req.cache_salt.clone();
                    let prompt_tokens = self.running[idx].tokens.clone();
                    let cur = self.running[idx].snap;
                    if let (Some(page), Some(cur)) = (page, cur) {
                        if prompt_tokens.len() >= prompt_len as usize
                            && self.running[idx].own_snaps.contains(&cur)
                        {
                            let key = prompt_end_key(&prompt_tokens[..prompt_len as usize], &salt);
                            if !self.prompt_ends.contains_key(&key) {
                                let fresh = self.pop_snap()?;
                                let slot =
                                    self.running[idx].own_snaps.iter().position(|s| *s == cur);
                                if let Some(slot) = slot {
                                    self.running[idx].own_snaps[slot] = fresh;
                                    self.tick += 1;
                                    self.prompt_ends.insert(
                                        key,
                                        CachedSnap {
                                            snap: cur,
                                            users: 1,
                                            last_access: self.tick,
                                            page,
                                        },
                                    );
                                    self.stats.cached_snapshots += 1;
                                    snapshots_cached += 1;
                                } else {
                                    self.free_snaps.insert(skey(fresh));
                                }
                            }
                        }
                    }
                }
            }
            let seq = &mut self.running[idx];
            if seq.pending() == 0 {
                // Packet SYS-1: under teacher forcing the committed token is
                // the forced one at this index; the engine's stays in its
                // step receipt. A preemption moved what was generated before
                // it into the prompt, so the reply goes on after that.
                let token = match seq.req.sampling.forced() {
                    Some(f) => *self
                        .generated_offset
                        .get(&e.seq_id)
                        .and_then(|before| f.get((before + seq.generated) as usize))
                        .ok_or_else(|| inv(InvariantSite::RunningLookup, e.seq_id, 15))?,
                    None => token,
                };
                tokens_out += 1;
                seq.tokens.push(token);
                seq.generated += 1;
                let reason = if seq.req.stop_tokens.contains(&token) {
                    Some(FinishReason::Stop)
                } else if seq.generated >= seq.req.max_new_tokens {
                    Some(FinishReason::Length)
                } else {
                    None
                };
                if let Some(reason) = reason {
                    if later {
                        seq.doomed = Some(reason);
                        self.stats.late_finishes += 1;
                    } else {
                        done.push(self.finish(idx, reason)?);
                    }
                }
            }
        }
        self.last_completed = Some(flight.plan_id);
        self.pending.push(Decision::StepApplied {
            plan_id: flight.plan_id,
            sequences: flight.entries.len() as u32,
            tokens_out,
            blocks_cached,
            snapshots_cached,
            finished: done.len() as u32,
        });
        if abnormal {
            self.check_conservation()?;
        }
        Ok(Output::Stepped { finished: done })
    }

    pub(super) fn handle_step_failed(
        &mut self,
        plan_id: u64,
        status: i32,
    ) -> Result<Output, Refusal> {
        self.check_in_flight(plan_id)?;
        if status == RT_OK {
            return Err(Refusal::new(RefusalKind::StepStatusOk, 0, [plan_id, 0, 0]));
        }
        let Some(flight) = self.in_flight.pop_front() else {
            return Err(inv(InvariantSite::RunningLookup, plan_id, 11));
        };
        let mut done = Vec::new();
        for e in &flight.entries {
            let idx = self
                .running
                .iter()
                .position(|s| s.req.id == e.seq_id)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, e.seq_id, 12))?;
            let reason = self.running[idx]
                .doomed
                .unwrap_or(FinishReason::StepFailed(status));
            if self.is_in_flight(e.seq_id) {
                if self.running[idx].doomed.is_none() {
                    self.running[idx].doomed = Some(reason);
                    self.stats.late_finishes += 1;
                }
            } else {
                done.push(self.finish(idx, reason)?);
            }
        }
        self.last_completed = Some(plan_id);
        self.pending.push(Decision::StepFailed {
            plan_id,
            status,
            sequences: flight.entries.len() as u32,
        });
        self.check_conservation()?;
        Ok(Output::StepFailed { finished: done })
    }
}
