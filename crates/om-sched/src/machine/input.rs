//! A request comes in, is cancelled, or meets its deadline.
//!
//! Provenance: see [`crate::machine`].

use super::*;

impl SchedulerCore {
    /// Every check runs before the first change, so a refusal leaves the core
    /// as it was but for the rejected count.
    pub(super) fn handle_submit(
        &mut self,
        req: Request,
        spans: Option<Vec<Span>>,
    ) -> Result<Output, Refusal> {
        match self
            .check_submit(&req)
            .and_then(|()| self.check_spans(&req, spans.as_deref()))
        {
            Ok(()) => {}
            Err(r) => {
                self.stats.rejected += 1;
                return Err(r);
            }
        }
        if let Some(t) = self.typed.as_mut() {
            let spans = spans.unwrap_or_else(|| typed::TypedIndex::raw_span(req.prompt.len()));
            t.add(req.id, spans, &req.prompt, &req.cache_salt)
                .map_err(|_| inv(InvariantSite::Dag, req.id, 1))?;
        } else if self.cfg.piece_tokens.is_some() {
            let whole = typed::TypedIndex::raw_span(req.prompt.len());
            let edges = turn_edges(spans.as_ref().unwrap_or(&whole), self.cfg.page_tokens);
            self.edges.insert(req.id, edges);
        }
        let position = self.waiting.len() as u32;
        let (prompt_len, max_new, id) = (req.prompt.len() as u32, req.max_new_tokens, req.id);
        self.orig_prompt_len.insert(id, req.prompt.len());
        self.generated_offset.insert(id, 0);
        self.waiting.push_back(req);
        self.pending.push(Decision::Queued {
            request: id,
            position,
            prompt_len,
            max_new,
        });
        Ok(Output::Queued)
    }

    /// The end of the planned piece that starts at `at`, for a request whose
    /// tokens are `total` long. `None`: no plan, the policy sizes the piece.
    pub(super) fn planned_cut(&self, id: u64, at: u32, total: u32) -> Option<u32> {
        if let Some(t) = &self.typed {
            return t.next_cut(id, at, total);
        }
        let edges = self.edges.get(&id)?;
        Some(next_turn_cut(at, total, eff_chunk(&self.cfg), edges))
    }

    /// A typed submit needs the typed index or pieces that end where spans end,
    /// and its spans must tile the prompt.
    pub(super) fn check_spans(&self, req: &Request, spans: Option<&[Span]>) -> Result<(), Refusal> {
        let Some(spans) = spans else {
            return Ok(());
        };
        if self.typed.is_none() && self.cfg.piece_tokens.is_none() {
            return Err(Refusal::new(RefusalKind::TypedNeedsDag, req.id, [0; 3]));
        }
        if !typed::TypedIndex::tiles(spans, req.prompt.len()) {
            return Err(Refusal::new(
                RefusalKind::SpansNotTiled,
                req.id,
                [spans.len() as u64, req.prompt.len() as u64, 0],
            ));
        }
        Ok(())
    }

    pub(super) fn check_submit(&self, req: &Request) -> Result<(), Refusal> {
        let id = req.id;
        let r = |kind: RefusalKind, detail: [u64; 3]| Refusal::new(kind, id, detail);
        if id == 0 {
            return Err(Refusal::of(RefusalKind::ZeroId));
        }
        if req.prompt.is_empty() {
            return Err(r(RefusalKind::EmptyPrompt, [0; 3]));
        }
        if req.max_new_tokens == 0 {
            return Err(r(RefusalKind::ZeroMaxNew, [0; 3]));
        }
        for (field, len, max) in [
            (1u64, req.prompt.len(), MAX_PROMPT_TOKENS),
            (2, req.stop_tokens.len(), MAX_STOP_TOKENS),
            (3, req.cache_salt.len(), MAX_SALT_BYTES),
        ] {
            if len > max {
                return Err(r(
                    RefusalKind::FieldTooLong,
                    [field, len as u64, max as u64],
                ));
            }
        }
        if let Some(&t) = req.prompt.iter().find(|&&t| t >= self.cfg.vocab_size) {
            return Err(r(
                RefusalKind::TokenOutOfVocab,
                [u64::from(t), u64::from(self.cfg.vocab_size), 0],
            ));
        }
        if req.prompt.len() as u64 + u64::from(req.max_new_tokens) > u64::from(u32::MAX) {
            return Err(r(
                RefusalKind::PositionsOverflow,
                [req.prompt.len() as u64, u64::from(req.max_new_tokens), 0],
            ));
        }
        if let RequestSampling::Seeded {
            temperature, top_p, ..
        } = req.sampling
        {
            if !(temperature.is_finite() && temperature > 0.0 && top_p > 0.0 && top_p <= 1.0) {
                return Err(r(RefusalKind::BadSampling, [0; 3]));
            }
        }
        // Packet SYS-1: a forced reply is the whole generation, so it ends on
        // its own length, never on a stop token met before its end.
        if let Some(forced) = req.sampling.forced() {
            let n = forced.len() as u64;
            if n != u64::from(req.max_new_tokens) {
                return Err(r(
                    RefusalKind::ForcedReply,
                    [n, u64::from(req.max_new_tokens), 0],
                ));
            }
            let last = forced.len().saturating_sub(1);
            for (i, &t) in forced.iter().enumerate() {
                if t >= self.cfg.vocab_size || (i < last && req.stop_tokens.contains(&t)) {
                    return Err(r(
                        RefusalKind::ForcedReply,
                        [n, u64::from(req.max_new_tokens), u64::from(t)],
                    ));
                }
            }
        }
        // Finding F2. The positions a request ever holds in the cache are its
        // prompt and every generated token but the last, which is never fed
        // back. Pages for that many positions must fit the pool, or the
        // request could take the whole pool and still need more.
        let positions = req.prompt.len() as u64 + u64::from(req.max_new_tokens) - 1;
        let need_pages = positions.div_ceil(u64::from(self.cfg.page_tokens));
        if need_pages > self.all_pages as u64 {
            return Err(r(
                RefusalKind::ExceedsPool,
                [
                    need_pages,
                    self.all_pages as u64,
                    u64::from(self.cfg.page_tokens),
                ],
            ));
        }
        if self.waiting.iter().any(|w| w.id == id) || self.running.iter().any(|s| s.req.id == id) {
            return Err(r(RefusalKind::DuplicateId, [0; 3]));
        }
        if self.waiting.len() >= self.cfg.max_waiting as usize {
            return Err(r(
                RefusalKind::QueueFull,
                [
                    self.waiting.len() as u64,
                    u64::from(self.cfg.max_waiting),
                    0,
                ],
            ));
        }
        if let Some(d) = req.deadline {
            if d <= self.now {
                return Err(r(RefusalKind::DeadlinePassed, [d, self.now, 0]));
            }
        }
        Ok(())
    }

    pub(super) fn handle_cancel(&mut self, id: u64) -> Result<Output, Refusal> {
        let mut finished = Vec::new();
        if let Some(pos) = self.waiting.iter().position(|r| r.id == id) {
            self.pending.push(Decision::Cancelling {
                request: id,
                state: CancelState::Waiting,
                release: Release::Now,
            });
            finished.push(self.finish_waiting(pos, FinishReason::Cancelled)?);
        } else if let Some(idx) = self.running.iter().position(|s| s.req.id == id) {
            if self.running[idx].doomed.is_some() {
                return Err(Refusal::new(RefusalKind::AlreadyCancelling, id, [0; 3]));
            }
            if self.is_in_flight(id) {
                self.pending.push(Decision::Cancelling {
                    request: id,
                    state: CancelState::InFlight,
                    release: Release::AtStepBoundary,
                });
                self.running[idx].doomed = Some(FinishReason::Cancelled);
                self.stats.cancelled += 1;
            } else {
                self.pending.push(Decision::Cancelling {
                    request: id,
                    state: CancelState::Running,
                    release: Release::Now,
                });
                finished.push(self.finish(idx, FinishReason::Cancelled)?);
            }
        } else {
            return Err(Refusal::new(RefusalKind::UnknownRequest, id, [0; 3]));
        }
        self.check_conservation()?;
        Ok(Output::Cancelled { finished })
    }

    pub(super) fn is_in_flight(&self, id: u64) -> bool {
        self.in_flight
            .iter()
            .any(|f| f.entries.iter().any(|e| e.seq_id == id))
    }

    pub(super) fn handle_tick(&mut self, now: u64) -> Result<Output, Refusal> {
        if now < self.now {
            return Err(Refusal::new(
                RefusalKind::TickRegressed,
                0,
                [now, self.now, 0],
            ));
        }
        self.now = now;
        let due = |r: &Request| r.deadline.is_some_and(|d| d <= now);
        let waiting_due: Vec<u64> = self
            .waiting
            .iter()
            .filter(|r| due(r))
            .map(|r| r.id)
            .collect();
        let running_due: Vec<u64> = self
            .running
            .iter()
            .filter(|s| due(&s.req) && s.doomed.is_none())
            .map(|s| s.req.id)
            .collect();
        let expired = (waiting_due.len() + running_due.len()) as u32;
        let mut finished = Vec::new();
        for id in waiting_due {
            let pos = self
                .waiting
                .iter()
                .position(|r| r.id == id)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, id, 0))?;
            self.pending.push(Decision::Cancelling {
                request: id,
                state: CancelState::Waiting,
                release: Release::Now,
            });
            finished.push(self.finish_waiting(pos, FinishReason::Deadline)?);
        }
        for id in running_due {
            let idx = self
                .running
                .iter()
                .position(|s| s.req.id == id)
                .ok_or_else(|| inv(InvariantSite::RunningLookup, id, 0))?;
            if self.is_in_flight(id) {
                self.pending.push(Decision::Cancelling {
                    request: id,
                    state: CancelState::InFlight,
                    release: Release::AtStepBoundary,
                });
                self.running[idx].doomed = Some(FinishReason::Deadline);
                self.stats.cancelled += 1;
            } else {
                self.pending.push(Decision::Cancelling {
                    request: id,
                    state: CancelState::Running,
                    release: Release::Now,
                });
                finished.push(self.finish(idx, FinishReason::Deadline)?);
            }
        }
        self.pending.push(Decision::Ticked { now, expired });
        if expired > 0 {
            self.check_conservation()?;
        }
        Ok(Output::Ticked { finished })
    }
}
