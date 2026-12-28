//! One step plan from the running requests, at depth 1 and one step ahead.
//!
//! Provenance: see [`crate::machine`].

use super::*;

impl SchedulerCore {
    pub(super) fn sampling_of(&self, seq: &Seq) -> Result<Sampling, Refusal> {
        self.sampling_at(seq, seq.generated)
    }

    /// The sampling of the token a sequence generates after `generated`
    /// tokens (a step ahead samples one past what is applied).
    pub(super) fn sampling_at(&self, seq: &Seq, generated: u32) -> Result<Sampling, Refusal> {
        let id = seq.req.id;
        let off = self
            .generated_offset
            .get(&id)
            .copied()
            .ok_or_else(|| inv(InvariantSite::RequestMaps, id, 2))?;
        let gen_idx = off + generated;
        Ok(match seq.req.sampling {
            // Packet SYS-1: the engine samples greedily; the core commits the
            // forced token in its place when the result comes back.
            RequestSampling::Greedy | RequestSampling::Forced(_) => Sampling::Greedy,
            RequestSampling::Seeded {
                seed,
                temperature,
                top_p,
                top_k,
            } => Sampling::Seeded {
                seed: derive_seed(seed, id, u64::from(gen_idx)),
                temperature,
                top_p,
                top_k,
            },
        })
    }

    /// Packets SC-4 and INT-7. Records one measured step, the result's
    /// `encode_ns` (a logged input) over the rows of its plan, under the
    /// plan's kind, and a decode step for the width rule as well.
    pub(super) fn observe_width(&mut self, flight: &InFlight, result: &StepResult) {
        let sequences = flight.entries.len();
        if sequences == 0 || result.encode_ns == 0 {
            return;
        }
        let drafts: usize = flight.entries.iter().map(|e| e.drafts.len()).sum();
        let kind = RowKind::of(flight.entries.iter().map(|e| e.query_len), drafts as u32);
        let rows = kind.rows(sequences as u32, drafts as u32) as usize;
        let ns_per_row = (result.encode_ns / rows as u64).max(1);
        let c = self.step_costs.entry((kind, rows as u32)).or_default();
        c.0 += 1;
        c.1 += u128::from(ns_per_row);
        // The width rule reads decode steps and no others (packet INT-7).
        if kind != RowKind::Decode || rows > self.width_costs.len() {
            return;
        }
        let c = &mut self.width_costs[rows - 1];
        c.0 += 1;
        c.1 += u128::from(ns_per_row);
        if self.width_new.len() >= MAX_WIDTH_OBSERVED {
            self.width_new.remove(0);
        }
        self.width_new.push(WidthObservation {
            plan_width: flight.width,
            rows: rows as u32,
            ns_per_row,
        });
    }

    /// Asks the policy for the width and records an answer.
    pub(super) fn ask_width(&mut self) -> Result<(), Refusal> {
        let table: Vec<WidthCost> = self
            .width_costs
            .iter()
            .enumerate()
            .filter(|(_, c)| c.0 > 0)
            .map(|(i, c)| WidthCost {
                rows: i as u32 + 1,
                count: c.0,
                mean_ns_per_row: u64::try_from(c.1 / u128::from(c.0)).unwrap_or(u64::MAX),
            })
            .collect();
        let observed = std::mem::take(&mut self.width_new);
        let answer = self.policy.width(&WidthView {
            max_running: self.cfg.max_running,
            running: self.running.len() as u32,
            waiting: self.waiting.len() as u32,
            table: &table,
            observed: &observed,
        });
        if let Some(w) = answer {
            if w == 0 || w > self.cfg.max_running {
                return Err(Refusal::new(
                    RefusalKind::PolicyAnswer,
                    0,
                    [POINT_WIDTH, u64::from(w), u64::from(self.cfg.max_running)],
                ));
            }
            self.width = w;
            self.pending.push(Decision::Width { width: w });
        }
        Ok(())
    }

    pub(super) fn handle_request_step(&mut self) -> Result<Output, Refusal> {
        if !self.in_flight.is_empty() {
            self.pending.push(Decision::NoPlan {
                reason: NoPlanReason::InFlight,
            });
            return Ok(Output::NoPlan {
                reason: NoPlanReason::InFlight,
                finished: Vec::new(),
            });
        }
        self.ask_width()?;
        self.admit()?;
        let mut plan = self.build_step()?;
        if plan.is_none() && self.running.is_empty() && !self.waiting.is_empty() {
            // The step preempted the last running request for want of pages
            // and so planned nothing, though the pages it freed may now admit
            // the head of the queue. Admit once more rather than answer
            // Stalled: a caller takes Stalled with work waiting as a fault
            // (review om-dag-2a-R15, re-review). Once only, so it ends.
            self.admit()?;
            plan = self.build_step()?;
        }
        let finished = std::mem::take(&mut self.finished);
        Ok(match plan {
            Some(plan) => Output::Plan { plan, finished },
            None => {
                let reason = if self.waiting.is_empty() && self.running.is_empty() {
                    NoPlanReason::Idle
                } else {
                    NoPlanReason::Stalled
                };
                self.pending.push(Decision::NoPlan { reason });
                Output::NoPlan { reason, finished }
            }
        })
    }

    /// Source `next_step`, 1233-1380: decode sequences first, then prefill
    /// sequences, each in admission order (packet SC-2b: in the policy's
    /// take order when it states one), within the token budget and the
    /// per-step sequence cap, with pages assigned lazily.
    pub(super) fn build_step(&mut self) -> Result<Option<StepPlan>, Refusal> {
        let pt = self.cfg.page_tokens;
        let align = self.cfg.has_recurrent && self.cfg.prefix_cache;
        let cap = u64::from(self.cfg.token_budget);
        let mut budget = cap;
        let mut chosen: Vec<(u64, u32, u64)> = Vec::new();
        // Packet SC-4: a width below max_running caps the step's rows too.
        let seq_cap = if self.width < self.cfg.max_running {
            self.cfg.max_seqs_per_step.min(self.width) as usize
        } else {
            self.cfg.max_seqs_per_step as usize
        };
        // Packet SC-7: under a width below what runs, the rows go to the
        // first `seq_cap` sequences of the take order, whichever phase they
        // are in (decode before prefill among them); otherwise every decode
        // would take a row before an interactive request's prefill.
        let rows_for: Option<BTreeSet<u64>> = if (self.width as usize) < self.running.len() {
            Some(self.take_order()?.into_iter().take(seq_cap).collect())
        } else {
            None
        };
        let kept_prefills = self
            .running
            .iter()
            .any(|s| Some(s.req.id) == self.kept && s.pending() != 1);
        for phase_decode in [!kept_prefills, kept_prefills] {
            let order = self.take_order()?;
            for seq_id in order {
                if chosen.len() >= seq_cap || budget == 0 {
                    break;
                }
                if rows_for.as_ref().is_some_and(|r| !r.contains(&seq_id)) {
                    continue;
                }
                let Some(mut i) = self.running.iter().position(|s| s.req.id == seq_id) else {
                    continue; // preempted earlier in this step
                };
                let pending = self.running[i].pending();
                if (pending == 1) != phase_decode {
                    continue;
                }
                let view = SeqView {
                    seq_id,
                    phase: if phase_decode {
                        Phase::Decode
                    } else {
                        Phase::Prefill
                    },
                    pending,
                    computed: self.running[i].computed,
                    page_tokens: pt,
                    prefill_chunk: self.cfg.prefill_chunk,
                    recurrent: self.cfg.has_recurrent,
                    align,
                    budget_left: budget,
                    first: chosen.is_empty(),
                    cut: if phase_decode {
                        None
                    } else {
                        let s = &self.running[i];
                        self.planned_cut(seq_id, s.computed, s.tokens.len() as u32)
                            .map(|c| c - s.computed)
                    },
                };
                let mut q = match self.policy.take(&view) {
                    Take::Skip => {
                        self.pending.push(Decision::Skipped {
                            seq: seq_id,
                            reason: SkipReason::Declined,
                        });
                        continue;
                    }
                    Take::Query(q) => q,
                };
                if q == 0
                    || q > pending
                    || (phase_decode && q != 1)
                    || view.cut.is_some_and(|c| q != c)
                {
                    return Err(Refusal::new(
                        RefusalKind::PolicyAnswer,
                        seq_id,
                        [POINT_TAKE, u64::from(q), u64::from(pending)],
                    ));
                }
                let mut cost = u64::from(q);
                if !chosen.is_empty() && cost > budget {
                    self.pending.push(Decision::Skipped {
                        seq: seq_id,
                        reason: SkipReason::OverBudget,
                    });
                    continue;
                }
                let need = (self.running[i].computed + q).div_ceil(pt) as usize;
                let mut missing = need.saturating_sub(self.running[i].pages.len());
                let class = self.running[i].req.lane.class.rank();
                if self.free_pages.len() < missing {
                    self.evict_pages(missing - self.free_pages.len(), class)?;
                    // Packet SC-1: a prefill still short of pages may take a
                    // smaller piece that fits instead of preempting.
                    if self.free_pages.len() < missing
                        && !phase_decode
                        && view.cut.is_none()
                        && !self.cfg.has_recurrent
                    {
                        let held = self.running[i].pages.len() as u64;
                        let room = (held + self.free_pages.len() as u64) * u64::from(pt);
                        let fits = room
                            .saturating_sub(u64::from(self.running[i].computed))
                            .min(u64::from(q) - 1) as u32;
                        if fits >= 1 {
                            let shrink = ShrinkView {
                                seq_id,
                                asked: q,
                                fits,
                                pending,
                            };
                            if let Some(s) = self.policy.shrink(&shrink) {
                                if s == 0 || s > fits {
                                    return Err(Refusal::new(
                                        RefusalKind::PolicyAnswer,
                                        seq_id,
                                        [POINT_SHRINK, u64::from(s), u64::from(fits)],
                                    ));
                                }
                                q = s;
                                cost = u64::from(q);
                                let need = (self.running[i].computed + q).div_ceil(pt) as usize;
                                missing = need.saturating_sub(self.running[i].pages.len());
                            }
                        }
                    }
                    while self.free_pages.len() < missing {
                        let candidates: Vec<RunView> = self
                            .running
                            .iter()
                            .filter(|s| s.req.id != seq_id && Some(s.req.id) != self.kept)
                            .map(|s| self.run_view(s))
                            .collect();
                        let grower = self.run_view(&self.running[i]);
                        let answer = self.policy.preempt(&PreemptView {
                            growing: seq_id,
                            candidates: &candidates,
                            grower,
                            step_empty: chosen.is_empty(),
                        });
                        let Some(pick) = answer else {
                            break;
                        };
                        let Some(victim) = candidates.get(pick) else {
                            return Err(Refusal::new(
                                RefusalKind::PolicyAnswer,
                                seq_id,
                                [POINT_PREEMPT, pick as u64, candidates.len() as u64],
                            ));
                        };
                        let victim_id = victim.seq_id;
                        if self.kept.is_none() && victim.times_preempted >= KEEP_AFTER {
                            self.kept = Some(victim_id);
                            continue;
                        }
                        let v_idx = self
                            .running
                            .iter()
                            .position(|s| s.req.id == victim_id)
                            .ok_or_else(|| inv(InvariantSite::RunningLookup, victim_id, 2))?;
                        if let Some(pos) = chosen.iter().position(|&(id, _, _)| id == victim_id) {
                            let (_, _, refunded) = chosen.remove(pos);
                            budget = budget.saturating_add(refunded);
                        }
                        self.preempt(v_idx, seq_id)?;
                        i = self
                            .running
                            .iter()
                            .position(|s| s.req.id == seq_id)
                            .ok_or_else(|| inv(InvariantSite::RunningLookup, seq_id, 3))?;
                        if self.free_pages.len() < missing {
                            self.evict_pages(missing - self.free_pages.len(), class)?;
                        }
                    }
                }
                if self.free_pages.len() < missing && chosen.is_empty() && self.running.len() == 1 {
                    self.evict_under_children(missing - self.free_pages.len())?;
                    if self.free_pages.len() < missing {
                        // Packet MEM-8: the bytes of the states nobody uses.
                        self.pages_from_bytes(missing - self.free_pages.len(), true)?;
                    }
                }
                if self.free_pages.len() < missing {
                    if chosen.is_empty() && self.running.len() == 1 {
                        // Finding F2: the source returned an error for the
                        // whole core here. The submit bound makes this
                        // unreachable, since idle pages with children go
                        // too; were it reached, only this request ends.
                        let done = self.finish(i, FinishReason::PoolExhausted)?;
                        self.finished.push(done);
                        self.check_conservation()?;
                    } else {
                        self.pending.push(Decision::Skipped {
                            seq: seq_id,
                            reason: SkipReason::PagesShort,
                        });
                    }
                    continue;
                }
                self.grant_pages(i, missing)?;
                chosen.push((seq_id, q, cost));
                budget = budget.saturating_sub(cost);
            }
        }
        if chosen.is_empty() {
            return Ok(None);
        }
        let limit = if chosen.len() >= seq_cap {
            PlanLimit::SeqCap
        } else if budget == 0 {
            PlanLimit::TokenBudget
        } else {
            PlanLimit::Runnable
        };
        // Packet SYS-1: a forced request takes no drafts; an accepted draft
        // would be committed as the engine's token, not the forced one.
        let forced_only = chosen.len() == 1
            && self
                .running
                .iter()
                .any(|s| s.req.id == chosen[0].0 && s.req.sampling.forced().is_some());
        let drafts = if self.policy.draft_rules().is_some() && chosen.len() == 1 && !forced_only {
            self.ask_drafts(chosen[0].0, chosen[0].1)?
        } else {
            Vec::new()
        };
        let mut steps = Vec::with_capacity(chosen.len());
        let mut entries = Vec::with_capacity(chosen.len());
        for &(seq_id, q, _) in &chosen {
            let i = self
                .running
                .iter()
                .position(|s| s.req.id == seq_id)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, seq_id, 4))?;
            let sample = self.sampling_of(&self.running[i])?;
            let seq = &self.running[i];
            let out = if self.cfg.has_recurrent {
                Some(
                    *seq.own_snaps
                        .iter()
                        .find(|s| Some(**s) != seq.snap)
                        .ok_or_else(|| inv(InvariantSite::OwnedSnapshot, seq_id, 1))?,
                )
            } else {
                None
            };
            let start = seq.computed as usize;
            let query = seq
                .tokens
                .get(start..start + q as usize)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, seq_id, 5))?
                .to_vec();
            // A sequence may hold pages past this step's rows: the draft pages
            // of an earlier step whose drafts were not all accepted. The plan
            // names exactly the pages its rows fall on.
            let need = (seq.computed + q + drafts.len() as u32).div_ceil(pt) as usize;
            let pages = seq
                .pages
                .get(..need)
                .ok_or_else(|| inv(InvariantSite::PagesConservation, seq_id, need as u64))?
                .to_vec();
            steps.push(SeqStep {
                seq_id,
                tokens: query,
                context_len: seq.computed,
                pages,
                snapshot_in: if self.cfg.has_recurrent {
                    seq.snap
                } else {
                    None
                },
                snapshot_out: out,
                sample,
                drafts: drafts.clone(),
                emit_logits: false,
                embed_spans: Vec::new(),
            });
            entries.push(InFlightEntry {
                seq_id,
                query_len: q,
                out,
                drafts: drafts.clone(),
            });
        }
        let tokens = chosen.iter().map(|c| c.1).sum();
        self.launch(steps, entries, &[], tokens, limit).map(Some)
    }

    /// Packs the rows of a step into its plan, records it and puts it in
    /// flight. `relay` names the rows whose input is the engine's own last
    /// token (a step ahead).
    pub(super) fn launch(
        &mut self,
        steps: Vec<SeqStep>,
        entries: Vec<InFlightEntry>,
        relay: &[u64],
        tokens: u32,
        limit: PlanLimit,
    ) -> Result<StepPlan, Refusal> {
        let limits = PlanLimits {
            page_tokens: self.cfg.page_tokens,
            page_count: self.cfg.page_count,
            snapshot_count: self.cfg.snapshot_count,
            vocab_size: self.cfg.vocab_size,
            has_recurrent: self.cfg.has_recurrent,
        };
        let plan_id = self.next_plan_id;
        let plan = StepPlan::build(plan_id, self.cfg.mode, steps, &limits)
            .and_then(|p| p.with_relay(relay))
            .map_err(|e| {
                inv(
                    InvariantSite::PlanInvalid,
                    e.seq.map_or(u64::MAX, |s| s as u64),
                    plan_id,
                )
            })?
            .in_version(self.plan_version);
        self.next_plan_id += 1;
        self.stats.steps += 1;
        self.pending.push(Decision::Planned {
            plan_id,
            entries: entries
                .iter()
                .map(|e| PlanEntry {
                    seq_id: e.seq_id,
                    query_len: e.query_len,
                })
                .collect(),
            token_budget: self.cfg.token_budget,
            tokens,
            limit,
            digest: sha256(&plan.encode()),
        });
        self.in_flight.push_back(InFlight {
            plan_id,
            entries,
            width: self.width,
        });
        Ok(plan)
    }

    /// See the module documentation.
    pub(super) fn handle_request_step_ahead(&mut self) -> Result<Output, Refusal> {
        let plan = match self.in_flight.len() {
            0 => Err(NoPlanReason::NothingInFlight),
            1 => self.build_ahead()?.ok_or(NoPlanReason::AheadUnsafe),
            _ => Err(NoPlanReason::InFlight),
        };
        Ok(match plan {
            Ok(plan) => Output::Plan {
                plan,
                finished: Vec::new(),
            },
            Err(reason) => {
                self.pending.push(Decision::NoPlan { reason });
                Output::NoPlan {
                    reason,
                    finished: Vec::new(),
                }
            }
        })
    }

    /// The step after the one in flight, or `None` where that step's result
    /// could change it. Rows are in admission order and the policy is asked
    /// only [`Policy::take`] (see the module documentation). Every check runs
    /// before the policy is asked anything.
    pub(super) fn build_ahead(&mut self) -> Result<Option<StepPlan>, Refusal> {
        let pt = self.cfg.page_tokens;
        let Some(flight) = self.in_flight.front() else {
            return Ok(None);
        };
        if self.never_ahead().is_some()
            || !self.waiting.is_empty()
            || flight.entries.len() != self.running.len()
        {
            return Ok(None);
        }
        // (seq_id, context after the step in flight, pages it needs)
        let mut next: Vec<(u64, u32, usize)> = Vec::with_capacity(self.running.len());
        let mut short = 0usize;
        for seq in &self.running {
            let id = seq.req.id;
            let Some(e) = flight.entries.iter().find(|e| e.seq_id == id) else {
                return Ok(None);
            };
            // Packet SYS-1: a step ahead would feed the engine's own token
            // back, where a forced request's next input is the forced one.
            if seq.doomed.is_some()
                || seq.req.sampling.forced().is_some()
                || !e.drafts.is_empty()
                || seq.pending() != e.query_len
                || seq.generated + 1 >= seq.req.max_new_tokens
            {
                return Ok(None);
            }
            let ctx = seq.computed + e.query_len;
            let need = (ctx + 1).div_ceil(pt) as usize;
            short += need.saturating_sub(seq.pages.len());
            next.push((id, ctx, need));
        }
        if short > self.free_pages.len() {
            return Ok(None);
        }
        // The decode phase of `build_step`, after the result: every sequence
        // decodes one token, in admission order.
        let cap = u64::from(self.cfg.token_budget);
        let mut budget = cap;
        let mut chosen: Vec<(u64, u32, usize)> = Vec::new();
        for &(seq_id, ctx, need) in &next {
            if chosen.len() >= self.cfg.max_seqs_per_step as usize || budget == 0 {
                break;
            }
            let view = SeqView {
                seq_id,
                phase: Phase::Decode,
                pending: 1,
                computed: ctx,
                page_tokens: pt,
                prefill_chunk: self.cfg.prefill_chunk,
                recurrent: false,
                align: false,
                budget_left: budget,
                first: chosen.is_empty(),
                cut: None,
            };
            match self.policy.take(&view) {
                Take::Skip => {
                    self.pending.push(Decision::Skipped {
                        seq: seq_id,
                        reason: SkipReason::Declined,
                    });
                    continue;
                }
                Take::Query(1) => {}
                Take::Query(q) => {
                    return Err(Refusal::new(
                        RefusalKind::PolicyAnswer,
                        seq_id,
                        [POINT_TAKE, u64::from(q), 1],
                    ));
                }
            }
            let i = self
                .running
                .iter()
                .position(|s| s.req.id == seq_id)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, seq_id, 13))?;
            let missing = need.saturating_sub(self.running[i].pages.len());
            self.grant_pages(i, missing)?;
            chosen.push((seq_id, ctx, need));
            budget -= 1;
        }
        if chosen.is_empty() {
            return Ok(None);
        }
        let limit = if chosen.len() >= self.cfg.max_seqs_per_step as usize {
            PlanLimit::SeqCap
        } else if budget == 0 {
            PlanLimit::TokenBudget
        } else {
            PlanLimit::Runnable
        };
        let mut steps = Vec::with_capacity(chosen.len());
        let mut entries = Vec::with_capacity(chosen.len());
        for &(seq_id, ctx, need) in &chosen {
            let i = self
                .running
                .iter()
                .position(|s| s.req.id == seq_id)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, seq_id, 14))?;
            let seq = &self.running[i];
            let sample = self.sampling_at(seq, seq.generated + 1)?;
            let pages = seq
                .pages
                .get(..need)
                .ok_or_else(|| inv(InvariantSite::PagesConservation, seq_id, need as u64))?
                .to_vec();
            steps.push(SeqStep {
                seq_id,
                tokens: vec![0],
                context_len: ctx,
                pages,
                snapshot_in: None,
                snapshot_out: None,
                sample,
                drafts: Vec::new(),
                emit_logits: false,
                embed_spans: Vec::new(),
            });
            entries.push(InFlightEntry {
                seq_id,
                query_len: 1,
                out: None,
                drafts: Vec::new(),
            });
        }
        let relay: Vec<u64> = chosen.iter().map(|c| c.0).collect();
        let plan = self.launch(steps, entries, &relay, relay.len() as u32, limit)?;
        self.stats.ahead_steps += 1;
        Ok(Some(plan))
    }

    /// Asks the policy's draft rule for the one sequence of a step and grants
    /// the pages the drafts' rows fall on. Asks only for a decode of one query
    /// token after a context with greedy sampling (the shape whose verify is
    /// exact, U-1). The cap is the ABI maximum, what the request may still
    /// generate after the step's own token, and what the held and free pages
    /// hold, so drafts never evict or preempt.
    pub(super) fn ask_drafts(&mut self, seq_id: u64, q: u32) -> Result<Vec<u32>, Refusal> {
        let pt = self.cfg.page_tokens;
        let i = self
            .running
            .iter()
            .position(|s| s.req.id == seq_id)
            .ok_or_else(|| inv(InvariantSite::RunningLookup, seq_id, 11))?;
        let seq = &self.running[i];
        if q != 1
            || seq.pending() != 1
            || seq.computed == 0
            || seq.req.sampling != RequestSampling::Greedy
        {
            return Ok(Vec::new());
        }
        let by_len = seq
            .req
            .max_new_tokens
            .saturating_sub(seq.generated)
            .saturating_sub(1);
        let room = (seq.pages.len() + self.free_pages.len()) as u64 * u64::from(pt);
        let by_pages = room.saturating_sub(u64::from(seq.computed) + 1);
        let cap = (MAX_DRAFTS as u64).min(u64::from(by_len)).min(by_pages) as u32;
        if cap == 0 {
            return Ok(Vec::new());
        }
        if !self.cfg.prefix_cache {
            let seq = &mut self.running[i];
            let full = (seq.computed / pt) as usize;
            seq.draft_chain.truncate(full);
            for b in seq.draft_chain.len()..full {
                let block = seq
                    .tokens
                    .get(b * pt as usize..(b + 1) * pt as usize)
                    .ok_or_else(|| inv(InvariantSite::BlockBookkeeping, seq_id, 5))?;
                let h =
                    BlockManager::chain_hash(seq.draft_chain.last(), block, &seq.req.cache_salt);
                seq.draft_chain.push(h);
                #[cfg(test)]
                {
                    self.draft_chain_hashed += 1;
                }
            }
        }
        let seq = &self.running[i];
        let chain: &[BlockHash] = if self.cfg.prefix_cache {
            &seq.hashes
        } else {
            &seq.draft_chain
        };
        let view = DraftView {
            seq_id,
            tokens: &seq.tokens,
            chain,
            salt: &seq.req.cache_salt,
            stop_tokens: &seq.req.stop_tokens,
            page_tokens: pt,
            steps: seq.steps,
            cap,
        };
        let drafts = self.policy.draft(&view);
        if drafts.len() as u64 > u64::from(cap) {
            return Err(Refusal::new(
                RefusalKind::DraftAnswer,
                seq_id,
                [drafts.len() as u64, u64::from(cap), 0],
            ));
        }
        if let Some(&bad) = drafts
            .iter()
            .find(|&&t| t >= self.cfg.vocab_size || seq.req.stop_tokens.contains(&t))
        {
            return Err(Refusal::new(
                RefusalKind::DraftAnswer,
                seq_id,
                [drafts.len() as u64, u64::from(cap), u64::from(bad)],
            ));
        }
        let need = (seq.computed + 1 + drafts.len() as u32).div_ceil(pt) as usize;
        let missing = need.saturating_sub(seq.pages.len());
        self.grant_pages(i, missing)?;
        if !drafts.is_empty() {
            self.pending.push(Decision::Drafted {
                seq: seq_id,
                drafts: drafts.len() as u32,
            });
        }
        Ok(drafts)
    }
}
